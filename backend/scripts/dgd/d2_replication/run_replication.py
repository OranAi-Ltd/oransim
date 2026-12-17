"""Fit and seal new models before scoring, reusing the frozen A3/A7 data builders."""

import os

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from main_experiments import common
from model_experiments import datasets, run

OUT = Path(os.environ.get("D2_OUTPUT_BASE", common.BASE / "outputs/dgd/results/replication"))
PRIVATE = Path(
    os.environ.get("D2_PRIVATE_BASE", common.BASE / "outputs/dgd/runtime/d2-replication")
)
OLD = run.OUT
SEEDS = common.SEEDS[:5]


def jobs():
    result = []
    slots = [("kuairand/standard", {"bucket": b}) for b in range(2, 7)]
    slots += [
        (f"retail/{y}", ({"offset": o} if o else {})) for y in (2010, 2011) for o in (0, 14, 28)
    ]
    for key, extra in slots:
        for label, model, config in [
            ("d2_gaussian", "joint_gaussian", {"dimensions": 2, "quadrature": 7}),
            ("d2_discrete", "matched_discrete_d2", {"dimensions": 2, "components": 4}),
            ("d1_gaussian", "joint_gaussian", {}),
            ("d1_discrete", "joint_discrete", {}),
        ]:
            if not extra or ("offset" in extra and label.startswith("d2_")):
                continue
            for seed in SEEDS:
                # Original Retail results contain all five; A3 and A7 contain three.
                if label.startswith("d1_") and (not extra or seed in SEEDS[:3]):
                    continue
                suffix = "_".join(f"{k}{v}" for k, v in extra.items()) or "original"
                result.append(
                    dict(
                        id=f'replication__{key.replace("/", "_")}__{suffix}__{label}__{seed}',
                        suite="replication",
                        key=key,
                        model=model,
                        label=label,
                        seed=seed,
                        **extra,
                        **config,
                    )
                )
    return result


def initialize_worker():
    run.OUT, run.PRIVATE = OUT, PRIVATE
    run.initialize_worker()


def verify_old():
    checked = {}
    for suite in ("A3", "A7"):
        seal = json.loads((OLD / f"{suite}-selection-seal.json").read_text())
        for job in run.jobs(suite):
            if job["model"] not in ("joint_gaussian", "joint_discrete") or (
                suite == "A3" and job["key"] != "kuairand/standard"
            ):
                continue
            sel = OLD / "selections" / (job["id"] + ".json")
            cp = run.PRIVATE / "checkpoints" / (job["id"] + ".pt")
            sc = OLD / "scores" / (job["id"] + ".json")
            selected, scored = json.loads(sel.read_text()), json.loads(sc.read_text())
            if (
                selected["policy"] != common.POLICY
                or selected["model_sources"] != run.model_sources(job)
                or common.digest(sel) != seal["jobs"][job["id"]]["selections"]
                or common.digest(cp) != seal["jobs"][job["id"]]["checkpoint"]
                or selected["snapshot_sha256"] != common.digest(cp)
                or scored["selection_sha256"] != common.digest(sel)
                or scored["protocol_sha256"] != common.digest(OLD / "protocol.json")
            ):
                raise ValueError("A3/A7 provenance differs: " + job["id"])
            checked[job["id"]] = {"selection": common.digest(sel), "score": common.digest(sc)}
    sep = common.OUT
    protocol = json.loads((sep / "protocol.json").read_text())
    for name, digest in protocol["input_sha256"].items():
        if "/retail/" in name and common.digest(common.BASE / name) != digest:
            raise ValueError("Reference input differs: " + name)
    seal = json.loads((sep / "core-selection-seal.json").read_text())
    for year in (2010, 2011):
        for model in ("joint_gaussian", "joint_discrete"):
            for seed in SEEDS:
                name = f"C2C4__retail_{year}__{model}__{seed}"
                sel, sc = sep / "selections" / (name + ".json"), sep / "scores" / (name + ".json")
                cp = common.PRIVATE / "checkpoints" / (name + ".pt")
                selection, score = json.loads(sel.read_text()), json.loads(sc.read_text())
                if (
                    common.digest(sel) != seal["jobs"][name]["selection_sha256"]
                    or common.digest(cp) != seal["jobs"][name]["checkpoint_sha256"]
                    or selection["snapshot_sha256"] != common.digest(cp)
                    or score["selection_sha256"] != common.digest(sel)
                    or score["protocol_sha256"] != common.digest(sep / "protocol.json")
                ):
                    raise ValueError("Reference provenance differs: " + name)
                checked[name] = {"selection": common.digest(sel), "score": common.digest(sc)}
    return checked


def main(phase):
    all_jobs = jobs()
    old = verify_old()
    protocol = OUT / "protocol.json"
    if not protocol.exists():
        common.write_json(
            protocol,
            dict(
                created_utc=run.now(),
                policy=common.POLICY,
                seeds=SEEDS,
                jobs=all_jobs,
                old=old,
                a3_a7_protocol_sha256=common.digest(OLD / "protocol.json"),
                sep_protocol_sha256=common.digest(common.OUT / "protocol.json"),
                workers=2,
                uncertainty=dict(
                    resamples=5000, seed=20260926, bucket_block_days=3, retail_block_days=7
                ),
                selection="Seal validation selections before scoring test data.",
            ),
        )
    stored = json.loads(protocol.read_text())
    if stored["jobs"] != all_jobs or stored["old"] != old:
        raise ValueError("Protocol or reused results changed")
    seal = OUT / "selection-seal.json"
    if phase == "score":
        frozen = json.loads(seal.read_text())
        if frozen["protocol_sha256"] != common.digest(protocol):
            raise ValueError("protocol changed")
        for j in all_jobs:
            for k, p in [
                ("checkpoint", PRIVATE / "checkpoints" / (j["id"] + ".pt")),
                ("selection", OUT / "selections" / (j["id"] + ".json")),
            ]:
                if frozen["jobs"][j["id"]][k] != common.digest(p):
                    raise ValueError("sealed fit changed: " + j["id"])
    # Build shared aggregate caches once before workers can read or write them.
    for bucket in range(2, 7):
        datasets.load_bucket(bucket, "standard")
    for year in (2010, 2011):
        for offset in (14, 28):
            datasets.load_rolling(year, offset)
    pending = [
        j
        for j in all_jobs
        if not (OUT / ("selections" if phase == "fit" else "scores") / (j["id"] + ".json")).exists()
    ]
    start = time.perf_counter()
    print(
        json.dumps(
            dict(
                event="start", phase=phase, total=len(all_jobs), pending=len(pending), utc=run.now()
            )
        ),
        flush=True,
    )
    with ProcessPoolExecutor(
        max_workers=2, mp_context=mp.get_context("spawn"), initializer=initialize_worker
    ) as pool:
        futures = {pool.submit(run.worker, j, phase): j for j in pending}
        for future in as_completed(futures):
            print(json.dumps(dict(event="complete", phase=phase, **future.result())), flush=True)
    if phase == "fit":
        frozen = {}
        for j in all_jobs:
            cp, sel = PRIVATE / "checkpoints" / (j["id"] + ".pt"), OUT / "selections" / (
                j["id"] + ".json"
            )
            record = json.loads(sel.read_text())
            if record["snapshot_sha256"] != common.digest(cp) or record[
                "model_sources"
            ] != run.model_sources(j):
                raise ValueError("fit source or checkpoint differs: " + j["id"])
            frozen[j["id"]] = {"checkpoint": common.digest(cp), "selection": common.digest(sel)}
        common.write_json(
            seal, dict(utc=run.now(), protocol_sha256=common.digest(protocol), jobs=frozen)
        )
    common.write_json(
        OUT / (phase + "-complete.json"),
        dict(utc=run.now(), jobs=len(all_jobs), seconds=time.perf_counter() - start),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["fit", "score"])
    main(parser.parse_args().phase)
