"""Extend sealed  A4 d=2 fits, preserving its training and scoring code."""

from __future__ import annotations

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
from model_experiments import run

OUT = Path(os.environ.get("DIMENSION_OUTPUT_BASE", common.BASE / "outputs/dgd/results/dimensions"))
OLD = run.OUT
OLD_PRIVATE = run.PRIVATE
PRIVATE = Path(
    os.environ.get("DIMENSION_PRIVATE_BASE", common.BASE / "outputs/dgd/runtime/a4-10seed")
)


def jobs():
    result = []
    for suite in ("A4", "A4-discrete"):
        for old in run.jobs(suite):
            if old["dimensions"] != 2:
                continue
            for seed in common.SEEDS[3:]:
                if old["seed"] != common.SEEDS[0]:
                    continue
                job = dict(old, seed=seed)
                job["id"] = old["id"].replace(str(old["seed"]), str(seed))
                result.append(job)
    return result


def initialize_worker():
    run.OUT, run.PRIVATE = OUT, PRIVATE
    run.initialize_worker()


def validate_old():
    family = json.loads((OLD / "A4-family-selection-seal.json").read_text())
    checked = {}
    for suite in ("A4", "A4-discrete"):
        seal_path = OLD / (suite + "-selection-seal.json")
        if common.digest(seal_path) != family["suites"][suite]:
            raise RuntimeError("old family seal mismatch")
        seal = json.loads(seal_path.read_text())
        for job in run.jobs(suite):
            if job["dimensions"] != 2:
                continue
            selection = OLD / "selections" / (job["id"] + ".json")
            checkpoint = OLD_PRIVATE / "checkpoints" / (job["id"] + ".pt")
            score = OLD / "scores" / (job["id"] + ".json")
            record, scored = json.loads(selection.read_text()), json.loads(score.read_text())
            hashes = {
                k: common.digest(p)
                for k, p in [("checkpoint", checkpoint), ("selections", selection)]
            }
            if (
                hashes != seal["jobs"][job["id"]]
                or hashes["checkpoint"] != record["snapshot_sha256"]
            ):
                raise RuntimeError("old selection or checkpoint seal mismatch: " + job["id"])
            if record["policy"] != common.POLICY or record["model_sources"] != run.model_sources(
                job
            ):
                raise RuntimeError("old policy or model source differs: " + job["id"])
            if scored["selection_sha256"] != hashes["selections"] or scored[
                "protocol_sha256"
            ] != common.digest(OLD / "protocol.json"):
                raise RuntimeError("old score provenance mismatch: " + job["id"])
            checked[job["id"]] = dict(**hashes, score=common.digest(score))
    return checked


def main(phase):
    all_jobs = jobs()
    old = validate_old()
    protocol = OUT / "protocol.json"
    if not protocol.exists():
        common.write_json(
            protocol,
            dict(
                policy=common.POLICY,
                seeds=common.SEEDS,
                jobs=all_jobs,
                previous_protocol_sha256=common.digest(OLD / "protocol.json"),
                selection="All 28 new selections and 12 reused selections sealed before any new test score.",
                uncertainty=dict(resamples=5000, seed=20260926, calendar_block_days=3),
                workers=3,
            ),
        )
    if json.loads(protocol.read_text())["jobs"] != all_jobs:
        raise RuntimeError("jobs differ from protocol")
    seal = OUT / "selection-seal.json"
    if phase == "score":
        frozen = json.loads(seal.read_text())
        if frozen["old"] != old or frozen["protocol_sha256"] != common.digest(protocol):
            raise RuntimeError("selection seal changed")
        for j in all_jobs:
            for kind in ("checkpoint", "selections"):
                p = (
                    PRIVATE / "checkpoints" / (j["id"] + ".pt")
                    if kind == "checkpoint"
                    else OUT / kind / (j["id"] + ".json")
                )
                if common.digest(p) != frozen["new"][j["id"]][kind]:
                    raise RuntimeError("new selection seal changed: " + j["id"])
    pending = []
    for j in all_jobs:
        p = OUT / ("selections" if phase == "fit" else "scores") / (j["id"] + ".json")
        if not p.exists():
            pending.append(j)
    start = time.perf_counter()
    print(
        json.dumps(dict(event="start", phase=phase, jobs=len(pending), workers=3, utc=run.now())),
        flush=True,
    )
    with ProcessPoolExecutor(
        max_workers=3, mp_context=mp.get_context("spawn"), initializer=initialize_worker
    ) as pool:
        futures = {pool.submit(run.worker, j, phase): j for j in pending}
        for f in as_completed(futures):
            print(json.dumps(dict(event="complete", phase=phase, **f.result())), flush=True)
    if phase == "fit":
        new = {}
        for j in all_jobs:
            cp = PRIVATE / "checkpoints" / (j["id"] + ".pt")
            sel = OUT / "selections" / (j["id"] + ".json")
            record = json.loads(sel.read_text())
            if record["model_sources"] != run.model_sources(j) or record[
                "snapshot_sha256"
            ] != common.digest(cp):
                raise RuntimeError("new checkpoint/source mismatch: " + j["id"])
            new[j["id"]] = dict(checkpoint=common.digest(cp), selections=common.digest(sel))
        common.write_json(
            seal, dict(utc=run.now(), protocol_sha256=common.digest(protocol), old=old, new=new)
        )
    common.write_json(
        OUT / (phase + "-complete.json"),
        dict(utc=run.now(), jobs=len(all_jobs), seconds=time.perf_counter() - start),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["fit", "score"])
    main(parser.parse_args().phase)
