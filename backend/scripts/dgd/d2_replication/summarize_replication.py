"""Check provenance and compute paired seed/calendar and pooled intervals."""

import csv
import json
import os
from pathlib import Path

import numpy as np
import run_replication as experiment
from main_experiments import common, summarize
from model_experiments import run, statistics

OUT = Path(os.environ.get("D2_OUTPUT_BASE", common.BASE / "outputs/dgd/results/replication"))
SEEDS = common.SEEDS[:5]
PAIRS = [("d2_gaussian", "d2_discrete")]


def read(path):
    return json.loads(path.read_text())


def tsv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def one(rows, **filters):
    found = [r for r in rows if all(r.get(k) == str(v) for k, v in filters.items())]
    if len(found) != 1:
        raise ValueError(f"expected one row {filters}, got {len(found)}")
    return found[0]


def equal(a, b):
    if not np.isclose(float(a), float(b), rtol=1e-9, atol=1e-10):
        raise ValueError(f"archived summary differs: {a} != {b}")


def main():
    protocol, seal = read(OUT / "protocol.json"), read(OUT / "selection-seal.json")
    if not (OUT / "score-complete.json").exists() or experiment.verify_old() != protocol["old"]:
        raise ValueError("incomplete scores or changed old records")
    if seal["protocol_sha256"] != common.digest(OUT / "protocol.json"):
        raise ValueError("changed protocol")
    jobs = protocol["jobs"]
    grouped, validation, fits, checks = {}, {}, {}, []
    slots = [(f"bucket{b}", "kuairand/standard", {"bucket": b}) for b in range(2, 7)]
    slots += [
        (f"retail{year}_shift{offset}", f"retail/{year}", ({"offset": offset} if offset else {}))
        for year in (2010, 2011)
        for offset in (14, 28)
    ]
    old_rows = tsv(run.OUT / "metrics.tsv")
    sep_rows = tsv(common.OUT / "metrics.tsv")
    sep_selections = tsv(common.OUT / "selections.tsv")
    for slot, key, extra in slots:
        labels = ("d1_gaussian", "d1_discrete")
        if "bucket" in extra:
            labels += ("d2_gaussian", "d2_discrete")
        for label in labels:
            score_by_seed, val_by_seed, epochs = {}, {}, {}
            for seed in SEEDS:
                reuse = label.startswith("d1_") and (not extra or seed in SEEDS[:3])
                model = "joint_gaussian" if label == "d1_gaussian" else "joint_discrete"
                if reuse and not extra:
                    base = common.OUT
                    name = f'C2C4__{key.replace("/", "_")}__{model}__{seed}'
                elif reuse:
                    base = run.OUT
                    suite = "A3" if "bucket" in extra else "A7"
                    candidate = [
                        j
                        for j in run.jobs(suite)
                        if j["key"] == key
                        and j["model"] == model
                        and j["seed"] == seed
                        and all(j.get(k) == v for k, v in extra.items())
                    ]
                    if len(candidate) != 1:
                        raise ValueError("old job mismatch")
                    name = candidate[0]["id"]
                else:
                    base = OUT
                    candidate = [
                        j
                        for j in jobs
                        if j["key"] == key
                        and j["label"] == label
                        and j["seed"] == seed
                        and all(j.get(k) == v for k, v in extra.items())
                        and all(k in extra or k not in j for k in ("bucket", "offset"))
                    ]
                    if len(candidate) != 1:
                        raise ValueError(f"new job mismatch {slot} {label} {seed}: {candidate}")
                    name = candidate[0]["id"]
                sp, pp = base / "selections" / (name + ".json"), base / "scores" / (name + ".json")
                selected, score = read(sp), read(pp)
                if score["selection_sha256"] != common.digest(sp) or score[
                    "protocol_sha256"
                ] != common.digest(base / "protocol.json"):
                    raise ValueError("score provenance differs: " + name)
                if base == OUT and seal["jobs"][name]["selection"] != common.digest(sp):
                    raise ValueError("selection changed: " + name)
                if base != OUT and protocol["old"][name] != {
                    "selection": common.digest(sp),
                    "score": common.digest(pp),
                }:
                    raise ValueError("reused record changed: " + name)
                if base == common.OUT:
                    equal(
                        one(sep_selections, id=name)["validation"], selected["validation_objective"]
                    )
                score_by_seed[seed] = score["horizons"]["1"]
                val_by_seed[seed] = selected["validation_objective"]
                epochs[seed] = {
                    "epochs": selected["epochs"],
                    "hit_epoch_cap": selected["hit_epoch_cap"],
                    "reused": reuse,
                }
                if reuse:
                    checks.append(
                        {"id": name, "score": common.digest(pp), "selection": common.digest(sp)}
                    )
            grouped[(slot, label)], validation[(slot, label)], fits[(slot, label)] = (
                score_by_seed,
                val_by_seed,
                epochs,
            )
            if label.startswith("d1_") and extra:
                suite = "A3" if "bucket" in extra else "A7"
                criteria = dict(
                    suite=suite, key=key, model=model, horizon=1, metric="joint_nll", **extra
                )
                row = one(old_rows, **criteria)
                old_values = json.loads(row["seed_values"])
                for s in SEEDS[:3]:
                    equal(old_values[str(s)], score_by_seed[s]["metrics"]["joint_nll"])
                equal(
                    row["mean"],
                    np.mean([score_by_seed[s]["metrics"]["joint_nll"] for s in SEEDS[:3]]),
                )
                equal(
                    row["sd"],
                    np.std([score_by_seed[s]["metrics"]["joint_nll"] for s in SEEDS[:3]], ddof=1),
                )
            if label.startswith("d1_") and not extra:
                row = one(
                    sep_rows, experiment="C2C4", key=key, model=model, horizon=1, metric="joint_nll"
                )
                all_values = [
                    read(
                        common.OUT / "scores" / f'C2C4__{key.replace("/", "_")}__{model}__{s}.json'
                    )["horizons"]["1"]["metrics"]["joint_nll"]
                    for s in common.SEEDS
                ]
                equal(row["mean"], np.mean(all_values))
                equal(row["sd"], np.std(all_values, ddof=1))
    results, intervals, choices = [], [], []
    for slot, key, extra in slots:
        labels = ("d1_gaussian", "d1_discrete")
        if "bucket" in extra:
            labels += ("d2_gaussian", "d2_discrete")
        for label in labels:
            scores, vals = grouped[(slot, label)], validation[(slot, label)]
            values = [scores[s]["metrics"]["joint_nll"] for s in SEEDS]
            results.append(
                dict(
                    slot=slot,
                    key=key,
                    extra=extra,
                    model=label,
                    n=5,
                    test_mean=float(np.mean(values)),
                    test_sd=float(np.std(values, ddof=1)),
                    validation_mean=float(np.mean(list(vals.values()))),
                    fits=fits[(slot, label)],
                )
            )
        choice = min([r for r in results if r["slot"] == slot], key=lambda r: r["validation_mean"])
        choices.append(
            {k: choice[k] for k in ("slot", "model", "validation_mean", "test_mean", "test_sd")}
        )
        for left, right in PAIRS if "bucket" in extra else ():
            item = summarize.paired_interval(
                grouped[(slot, left)],
                grouped[(slot, right)],
                "joint_nll",
                3 if "bucket" in slot else 7,
            )
            item["difference"] = "left minus right"
            intervals.append(dict(slot=slot, left=left, right=right, **item))
    pooled = []
    for left, right in PAIRS:
        for kind in ("bucket",):
            members = [slot for slot, _, _ in slots if slot.startswith(kind)]
            lhs = {slot: grouped[(slot, left)] for slot in members}
            rhs = {slot: grouped[(slot, right)] for slot in members}
            stat = statistics.bucket_interval(lhs, rhs, "joint_nll")
            pooled.append(dict(kind=kind, left=left, right=right, **stat))
    common.write_json(
        OUT / "summary.json",
        dict(
            results=results,
            intervals=intervals,
            pooled=pooled,
            choices=choices,
            reused_checks=checks,
        ),
    )
    print(
        json.dumps(
            dict(results=results, intervals=intervals, pooled=pooled, choices=choices), indent=2
        )
    )


if __name__ == "__main__":
    main()
