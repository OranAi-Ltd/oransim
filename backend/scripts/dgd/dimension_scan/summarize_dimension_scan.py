"""Summarize sealed one-day scores and reproduce the Reference paired bootstrap."""

import csv
import json
import os
from pathlib import Path

import numpy as np
from main_experiments import common, summarize
from model_experiments import run

OUT = Path(os.environ.get("DIMENSION_OUTPUT_BASE", common.BASE / "outputs/dgd/results/dimensions"))
OLD = run.OUT
SEP = common.OUT


def read(path):
    return json.loads(path.read_text())


def tsv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def one(rows, **criteria):
    found = [r for r in rows if all(r.get(k) == str(v) for k, v in criteria.items())]
    if len(found) != 1:
        raise ValueError(f"expected one row for {criteria}, got {len(found)}")
    return found[0]


def equal(a, b):
    if not np.isclose(float(a), float(b), rtol=1e-10, atol=1e-11):
        raise ValueError(f"archived summary differs: {a} != {b}")


def main():
    protocol = read(OUT / "protocol.json")
    seal = read(OUT / "selection-seal.json")
    if not (OUT / "score-complete.json").exists():
        raise ValueError("new test scoring incomplete")
    sep_protocol = read(SEP / "protocol.json")
    for name, digest in sep_protocol["input_sha256"].items():
        if "/kuairand/" in name and common.digest(common.BASE / name) != digest:
            raise ValueError("training input changed: " + name)
    old_rows = tsv(OLD / "metrics.tsv")
    sep_rows = tsv(SEP / "metrics.tsv")
    sep_selections = tsv(SEP / "selections.tsv")
    grouped = {}
    validation = {}
    checks = []
    for window in ("standard", "random"):
        key = "kuairand/" + window
        for model, suite in [("d2_gaussian", "A4"), ("d2_discrete", "A4-discrete")]:
            old_jobs = [j for j in run.jobs(suite) if j["key"] == key and j["dimensions"] == 2]
            new_jobs = [j for j in protocol["jobs"] if j["key"] == key and j["suite"] == suite]
            scores, vals = {}, {}
            for job in old_jobs + new_jobs:
                base = OLD if job["seed"] in common.SEEDS[:3] else OUT
                s = read(base / "selections" / (job["id"] + ".json"))
                p = base / "scores" / (job["id"] + ".json")
                score = read(p)
                selection_hash = common.digest(base / "selections" / (job["id"] + ".json"))
                if score["selection_sha256"] != selection_hash:
                    raise ValueError("score selection mismatch: " + job["id"])
                if score["protocol_sha256"] != common.digest(base / "protocol.json"):
                    raise ValueError("score protocol mismatch: " + job["id"])
                if base == OUT and seal["new"][job["id"]]["selections"] != selection_hash:
                    raise ValueError("new selection seal mismatch: " + job["id"])
                if base == OLD and (
                    seal["old"][job["id"]]["score"] != common.digest(p)
                    or seal["old"][job["id"]]["selections"] != selection_hash
                ):
                    raise ValueError("reused score or selection changed: " + job["id"])
                scores[job["seed"]] = score["horizons"]["1"]
                vals[job["seed"]] = s["validation_objective"]
            if set(scores) != set(common.SEEDS):
                raise ValueError("incomplete seeds")
            archived = one(
                old_rows,
                suite=suite,
                key=key,
                model=old_jobs[0]["model"],
                horizon=1,
                metric="joint_nll",
                dimensions=2,
            )
            old_values = json.loads(archived["seed_values"])
            for seed in common.SEEDS[:3]:
                equal(old_values[str(seed)], scores[seed]["metrics"]["joint_nll"])
                checks.append(
                    dict(
                        job=next(j["id"] for j in old_jobs if j["seed"] == seed),
                        score_sha256=seal["old"][
                            next(j["id"] for j in old_jobs if j["seed"] == seed)
                        ]["score"],
                        metric=scores[seed]["metrics"]["joint_nll"],
                        validation=vals[seed],
                    )
                )
            equal(
                archived["mean"],
                np.mean([scores[x]["metrics"]["joint_nll"] for x in common.SEEDS[:3]]),
            )
            equal(
                archived["sd"],
                np.std([scores[x]["metrics"]["joint_nll"] for x in common.SEEDS[:3]], ddof=1),
            )
            grouped[(window, model)], validation[(window, model)] = scores, vals
        for model, name in [("d1_gaussian", "joint_gaussian"), ("d1_discrete", "joint_discrete")]:
            scores, vals = {}, {}
            for seed in common.SEEDS:
                job_id = f"C2C4__kuairand_{window}__{name}__{seed}"
                selection_path = SEP / "selections" / f"{job_id}.json"
                selection = read(selection_path)
                score = read(SEP / "scores" / f"{job_id}.json")
                if score["selection_sha256"] != common.digest(selection_path) or score[
                    "protocol_sha256"
                ] != common.digest(SEP / "protocol.json"):
                    raise ValueError("Reference provenance mismatch: " + job_id)
                equal(
                    one(sep_selections, id=job_id)["validation"], selection["validation_objective"]
                )
                scores[seed], vals[seed] = score["horizons"]["1"], selection["validation_objective"]
            row = one(
                sep_rows, experiment="C2C4", key=key, model=name, horizon=1, metric="joint_nll"
            )
            values = [scores[s]["metrics"]["joint_nll"] for s in common.SEEDS]
            equal(row["mean"], np.mean(values))
            equal(row["sd"], np.std(values, ddof=1))
            grouped[(window, model)], validation[(window, model)] = scores, vals
    results, intervals = [], []
    for (window, model), scores in grouped.items():
        values = [scores[s]["metrics"]["joint_nll"] for s in common.SEEDS]
        results.append(
            dict(
                window=window,
                model=model,
                n=len(values),
                test_mean=float(np.mean(values)),
                test_sd=float(np.std(values, ddof=1)),
                validation_mean=float(np.mean(list(validation[(window, model)].values()))),
            )
        )
    for window in ("standard", "random"):
        for a, b in [
            ("d2_gaussian", "d2_discrete"),
            ("d2_gaussian", "d1_gaussian"),
            ("d2_discrete", "d1_discrete"),
        ]:
            interval = summarize.paired_interval(
                grouped[(window, a)], grouped[(window, b)], "joint_nll", 3
            )
            interval.update(window=window, left=a, right=b, difference="left minus right")
            intervals.append(interval)
    common.write_json(
        OUT / "summary.json", dict(results=results, intervals=intervals, reused_checks=checks)
    )
    print(json.dumps(dict(results=results, intervals=intervals), indent=2))


if __name__ == "__main__":
    main()
