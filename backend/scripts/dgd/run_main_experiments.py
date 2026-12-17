#!/usr/bin/env python3
"""Experiment calculations."""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse
import json
import multiprocessing as mp
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from main_experiments import common

BASE, OUT, PRIVATE = common.BASE, common.OUT, common.PRIVATE


def now():
    return datetime.now(timezone.utc).isoformat()


def core_jobs():
    jobs = []
    for key in common.SLOTS:
        models = [
            "joint_gaussian",
            "fixed_gaussian",
            "joint_discrete",
            "no_dynamics",
            "direct",
            "gru",
            "projected_gru",
        ]
        if key.startswith("kuairand"):
            models += ["separated"]
        for model in [*models, "deepar_joint", "deepar_nb"]:
            for seed in common.SEEDS:
                jobs.append(
                    dict(
                        id=f"C2C4__{key.replace('/', '_')}__{model}__{seed}",
                        experiment="C2C4",
                        key=key,
                        model=model,
                        seed=seed,
                        components=2,
                        quadrature=7,
                        widths=[8, 16, 32, 64],
                        lrs=[0.003, 0.01],
                    )
                )
    return jobs


def source_hashes():
    paths = [Path(__file__), *sorted((Path(__file__).parent / "main_experiments").glob("*.py"))]
    paths = [p for p in paths if p.name != "summarize.py"]
    paths += [
        BASE / "backend" / p
        for p in (
            "oransim/research/dgd/world_model/differentiable_market.py",
            "oransim/research/dgd/world_model/population_comparisons.py",
            "oransim/research/dgd/world_model/population_gru_projection.py",
            "oransim/research/dgd/world_model/market_choice_learning.py",
            "scripts/dgd/evaluate_population_deepar.py",
            "scripts/dgd/evaluate_population_behavior.py",
            "scripts/dgd/population_common.py",
            "scripts/dgd/train_differentiable_market.py",
            "scripts/dgd/choice_data.py",
        )
    ]
    return {str(p.relative_to(BASE)): common.digest(p) for p in paths}


def initialize():
    from main_experiments import controlled, diagnostics

    if (OUT / "protocol.json").exists():
        verify_protocol()
        return
    OUT.mkdir(parents=True, exist_ok=True)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    jobs = core_jobs()
    sensitivity = [
        job
        for job in diagnostics.sensitivity_jobs()
        if job["experiment"] != "C7" or job["key"] == "kuairand/standard"
    ]
    for job in sensitivity:
        identity = job.get("order") in (
            None,
            list(range(7 if job["key"].startswith("kuairand") else 3)),
        )
        if identity and job.get("components", 2) == 2 and job.get("quadrature", 7) == 7:
            job["reuse_job"] = (
                f"C2C4__{job['key'].replace('/', '_')}__joint_gaussian__{job['seed']}"
            )
    jobs += sensitivity
    for job in controlled.controlled_jobs():
        if (
            job["task"] == "dynamics"
            and job["model"] in {"projected_gru", "deepar_joint"}
            or job["task"] == "choice"
            and job["model"] == "joint_discrete"
        ):
            continue
        job["experiment"] = "C5"
        jobs.append(job)
    ids = [job["id"] for job in jobs]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate experiment job identifiers")
    common.write_json(OUT / "jobs.json", jobs)
    common.write_json(
        OUT / "resource-jobs.json",
        [
            job
            for job in diagnostics.resource_jobs()
            if job["operation"] == "fit"
            or job["kind"] == "synthetic"
            and job["operation"] == "forward_backward"
        ],
    )
    inputs = {}
    for key, rel in common.SLOTS.items():
        path = common.INPUT / rel
        for p in (path, path.with_name("20260915-joint_gaussian-train.json")):
            inputs[str(p.relative_to(BASE))] = common.digest(p)
    protocol = dict(
        version=1,
        created_utc=now(),
        seeds=common.SEEDS,
        policy=common.POLICY,
        early_stopping="Every epoch remains eligible; patience begins at max(best_epoch,100); stop after 60 unimproved epochs after that point; cap 600 for every learned model.",
        real_model_objective="Original daily mark NLL + .05 cell count NLL + .15 expected-feedback loss; original parameter-normalized .001 regularizer; Adam .025. DeepAR preserves original likelihood/regularizer and validates widths x learning rates.",
        selection="Train and validation only. All fits in each sealed suite finish and checkpoint hashes are frozen before any suite test scoring. No test-driven candidate additions.",
        checkpoint="New random parameters; original snapshots provide only immutable warm-up buffers/configuration. Train-only feature scaling.",
        horizons=[1, 3, 7],
        forecast_samples=2048,
        history=dict(
            methods=common.behavior.BASELINES,
            tau=[1, 10, 100],
            half_life=[1, 3, 7],
            selection="validation event-weighted joint NLL",
        ),
        uncertainty=dict(
            resamples=5000,
            seed=20260926,
            calendar_block={"kuairand": 3, "retail": 7},
            estimands="paired training-seed differences and conditional calendar-block intervals reported separately; finite-window exploratory intervals; deterministic histories are not ten independent models",
        ),
        controlled=controlled.controlled_protocol(),
        source_sha256=source_hashes(),
        input_sha256=inputs,
        jobs_sha256=common.digest(OUT / "jobs.json"),
        resource_jobs_sha256=common.digest(OUT / "resource-jobs.json"),
        environment=dict(
            python=sys.version,
            torch=torch.__version__,
            numpy=np.__version__,
            platform=platform.platform(),
            logical_cpus=os.cpu_count(),
            threads_per_worker=1,
            dtype="float64",
        ),
    )
    common.write_json(OUT / "protocol.json", protocol)
    (OUT / "protocol.sha256").write_text(common.digest(OUT / "protocol.json") + "\n")
    print(
        json.dumps(
            dict(
                event="protocol_sealed",
                sha256=common.digest(OUT / "protocol.json"),
                jobs=len(jobs),
                utc=now(),
            )
        ),
        flush=True,
    )


def verify_protocol():
    protocol = json.loads((OUT / "protocol.json").read_text())
    expected = (OUT / "protocol.sha256").read_text().strip()
    if common.digest(OUT / "protocol.json") != expected:
        raise RuntimeError("protocol hash changed")
    for name, value in protocol["source_sha256"].items():
        if common.digest(BASE / name) != value:
            raise RuntimeError(f"frozen source changed: {name}")
    for name, value in protocol["input_sha256"].items():
        if common.digest(BASE / name) != value:
            raise RuntimeError(f"frozen input changed: {name}")
    if common.digest(OUT / "jobs.json") != protocol["jobs_sha256"]:
        raise RuntimeError("jobs changed")
    if common.digest(OUT / "resource-jobs.json") != protocol["resource_jobs_sha256"]:
        raise RuntimeError("resource jobs changed")
    return protocol


def checkpoint(job):
    return PRIVATE / "checkpoints" / f"{job['id']}.pt"


def selected_path(job):
    return OUT / "selections" / f"{job['id']}.json"


def score_path(job):
    return OUT / "scores" / f"{job['id']}.json"


def worker(job, phase):
    torch.set_num_threads(1)
    started = time.perf_counter()
    if phase == "fit":
        if job["experiment"] == "C5":
            from main_experiments.controlled import fit_controlled

            result = fit_controlled(job, common.POLICY, checkpoint(job))
        elif job["model"].startswith("deepar"):
            from main_experiments.baselines import fit_baseline

            result = fit_baseline(job, common.load_real(job["key"]), common.POLICY, checkpoint(job))
        else:
            result = common.fit_real_job(job, common.POLICY, checkpoint(job))
        result.update(
            job=job,
            completed_utc=now(),
            protocol_sha256=common.digest(OUT / "protocol.json"),
            worker_elapsed_seconds=time.perf_counter() - started,
        )
        common.write_json(selected_path(job), result)
        return dict(
            id=job["id"],
            seconds=result["worker_elapsed_seconds"],
            selected_epoch=result.get("selected_epoch"),
        )
    selection = json.loads(selected_path(job).read_text())
    if (
        selection.get("snapshot_sha256")
        and common.digest(checkpoint(job)) != selection["snapshot_sha256"]
    ):
        raise RuntimeError("selected checkpoint hash mismatch")
    if job["experiment"] == "C5":
        from main_experiments.controlled import score_controlled

        result = score_controlled(job, selection, checkpoint(job))
    elif job["model"].startswith("deepar"):
        from main_experiments.baselines import score_baseline

        result = score_baseline(job, common.load_real(job["key"]), selection, checkpoint(job))
    else:
        result = common.score_real_job(job, selection, checkpoint(job))
    result.update(
        job=job,
        completed_utc=now(),
        score_seconds=time.perf_counter() - started,
        selection_sha256=common.digest(selected_path(job)),
        protocol_sha256=common.digest(OUT / "protocol.json"),
    )
    common.write_json(score_path(job), result)
    return dict(id=job["id"], seconds=result["score_seconds"])


def run_pool(jobs, phase, workers, suite):
    verify_protocol()
    remaining = []
    for job in jobs:
        if job.get("reuse_job"):
            continue
        target = selected_path(job) if phase == "fit" else score_path(job)
        if target.exists():
            record = json.loads(target.read_text())
            if record.get("protocol_sha256") != common.digest(OUT / "protocol.json"):
                raise RuntimeError(f"record belongs to another protocol: {target}")
            if (
                phase == "fit"
                and record.get("snapshot_sha256")
                and common.digest(checkpoint(job)) != record["snapshot_sha256"]
            ):
                raise RuntimeError(f"stale checkpoint: {job['id']}")
        else:
            remaining.append(job)
    started = time.perf_counter()
    print(
        json.dumps(
            dict(
                event="phase_start",
                suite=suite,
                phase=phase,
                remaining=len(remaining),
                workers=workers,
                utc=now(),
            )
        ),
        flush=True,
    )
    failures = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        futures = {pool.submit(worker, job, phase): job for job in remaining}
        for count, future in enumerate(as_completed(futures), 1):
            job = futures[future]
            try:
                result = future.result()
                print(
                    json.dumps(
                        dict(
                            event="job_complete",
                            suite=suite,
                            phase=phase,
                            done=count,
                            total=len(remaining),
                            **result,
                        )
                    ),
                    flush=True,
                )
            except Exception as error:
                import traceback

                record = dict(
                    job=job,
                    phase=phase,
                    error=repr(error),
                    traceback=traceback.format_exc(),
                    utc=now(),
                )
                failures.append(record)
                common.write_json(OUT / "errors" / f"{phase}-{job['id']}.json", record)
                print(
                    json.dumps(dict(event="job_failed", id=job["id"], error=repr(error))),
                    flush=True,
                )
    if failures:
        raise RuntimeError(
            f"{len(failures)} {suite}/{phase} jobs failed; inspect errors and preserve completed jobs"
        )
    if phase == "fit":
        manifest = {
            j["id"]: dict(
                selection_sha256=common.digest(selected_path(j)),
                checkpoint_sha256=common.digest(checkpoint(j)),
            )
            for j in jobs
            if not j.get("reuse_job")
        }
        histories = (
            {
                str(p.relative_to(OUT)): common.digest(p)
                for p in (OUT / "history-selections").glob("*.json")
            }
            if suite == "core"
            else {}
        )
        common.write_json(
            OUT / f"{suite}-selection-seal.json",
            dict(
                sealed_utc=now(),
                jobs=manifest,
                history_selections=histories,
                protocol_sha256=common.digest(OUT / "protocol.json"),
            ),
        )
    else:
        for job in jobs:
            if job.get("reuse_job"):
                src = OUT / "scores" / f"{job['reuse_job']}.json"
                result = json.loads(src.read_text())
                result.update(
                    job=job, reused_from=job["reuse_job"], source_score_sha256=common.digest(src)
                )
                common.write_json(score_path(job), result)
    common.write_json(
        OUT / f"{suite}-{phase}-complete.json",
        dict(
            utc=now(),
            jobs=len(jobs),
            elapsed_seconds=time.perf_counter() - started,
            resumed=len(jobs) - len(remaining),
        ),
    )


def verify_selection_seal(suite):
    seal = json.loads((OUT / f"{suite}-selection-seal.json").read_text())
    for name, value in seal.get("history_selections", {}).items():
        if common.digest(OUT / name) != value:
            raise RuntimeError("history baseline selection changed after seal")
    for job_id, hashes in seal["jobs"].items():
        if common.digest(OUT / "selections" / f"{job_id}.json") != hashes["selection_sha256"]:
            raise RuntimeError("selection changed after seal")
        if common.digest(PRIVATE / "checkpoints" / f"{job_id}.pt") != hashes["checkpoint_sha256"]:
            raise RuntimeError("checkpoint changed after seal")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase",
        choices=[
            "init",
            "resources",
            "core-fit",
            "core-score",
            "supplement-fit",
            "supplement-score",
            "summarize",
            "all",
        ],
        default="all",
    )
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(1)
    initialize()
    if args.phase == "init":
        return
    jobs = json.loads((OUT / "jobs.json").read_text())
    core = [j for j in jobs if j["experiment"] == "C2C4"]
    supplement = [j for j in jobs if j["experiment"] != "C2C4"]
    if args.phase in ("resources", "all"):
        from main_experiments.diagnostics import run_resource_job

        verify_protocol()
        for job in json.loads((OUT / "resource-jobs.json").read_text()):
            path = OUT / "resources" / f"{job['id']}.json"
            if path.exists():
                continue
            result = run_resource_job(job)
            result["protocol_sha256"] = common.digest(OUT / "protocol.json")
            common.write_json(path, result)
            print(json.dumps(dict(event="resource_complete", id=job["id"])), flush=True)
    if args.phase in ("core-fit", "all"):
        for key in common.SLOTS:
            common.write_json(
                OUT / "history-selections" / f"{key.replace('/', '_')}.json",
                common.select_history(key),
            )
        run_pool(core, "fit", args.workers, "core")
    if args.phase in ("core-score", "all"):
        verify_selection_seal("core")
        run_pool(core, "score", args.workers, "core")
        for key in common.SLOTS:
            selected = json.loads(
                (OUT / "history-selections" / f"{key.replace('/', '_')}.json").read_text()
            )
            common.write_json(
                OUT / "history" / f"{key.replace('/', '_')}.json",
                common.score_history(key, selected),
            )
    if args.phase in ("supplement-fit", "all"):
        run_pool(supplement, "fit", args.workers, "supplement")
    if args.phase in ("supplement-score", "all"):
        verify_selection_seal("supplement")
        run_pool(supplement, "score", args.workers, "supplement")
    if args.phase in ("summarize", "all"):
        from main_experiments.summarize import summarize

        summarize(OUT)
        common.write_json(
            OUT / "complete.json",
            dict(jobs=len(jobs), utc=now(), protocol_sha256=common.digest(OUT / "protocol.json")),
        )


if __name__ == "__main__":
    main()
