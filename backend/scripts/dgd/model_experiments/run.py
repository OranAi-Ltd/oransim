"""Run sealed training suites. Invoke with PYTHONPATH=backend:backend/scripts."""

from __future__ import annotations

import os

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import json
import multiprocessing as mp
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import torch
from main_experiments import common

from . import variants

OUT = common.BASE / "outputs/dgd/results/training"
PRIVATE = common.BASE / "outputs/dgd/runtime/study"
ORDER = ["A1", "A6-separated", "A4", "A4-discrete", "A4-sobol64", "A3", "A5", "A7", "A6-seasonal"]


def now():
    return datetime.now(timezone.utc).isoformat()


def jobs(suite):
    result = []

    def add(key, model, seed, **extra):
        suffix = "__".join(f"{k}-{v}" for k, v in extra.items())
        result.append(
            dict(
                id=f'{suite}__{key.replace("/", "_")}__{model}__{seed}__{suffix}',
                suite=suite,
                key=key,
                model=model,
                seed=seed,
                **extra,
            )
        )

    keys = list(common.SLOTS)
    if suite == "A1":
        for key in keys:
            for channel in ("remove_response_state", "remove_arrival_error_state"):
                for seed in common.SEEDS:
                    add(key, "joint_gaussian", seed, channel=channel)
    elif suite == "A6-separated":
        for key in keys:
            if key.startswith("retail"):
                for seed in common.SEEDS:
                    add(key, "separated", seed)
    elif suite == "A4":
        for key in keys:
            if key.startswith("kuairand"):
                for seed in common.SEEDS[:3]:
                    add(key, "joint_gaussian", seed, dimensions=2, quadrature=7)
    elif suite == "A5":
        for key in keys:
            for learn in (False, True):
                for alpha in (0.05, 0.2, 1.0):
                    if not learn and (alpha != 1.0 or not key.startswith("kuairand/")):
                        continue
                    for seed in common.SEEDS[:3]:
                        add(key, "joint_gaussian", seed, alpha=alpha, learn_dispersion=learn)
    elif suite == "A4-discrete":
        for key in keys:
            if key.startswith("kuairand"):
                for seed in common.SEEDS[:3]:
                    add(key, "matched_discrete_d2", seed, dimensions=2, components=4)
    elif suite == "A4-sobol64":
        for key in keys:
            if key.startswith("kuairand"):
                for seed in common.SEEDS[:3]:
                    add(key, "joint_gaussian", seed, dimensions=3, quadrature=64)
    elif suite == "A3":
        for bucket in range(2, 7):
            for window in ("standard", "random"):
                for model in (
                    "joint_gaussian",
                    "fixed_gaussian",
                    "joint_discrete",
                    "separated",
                    "no_dynamics",
                    "deepar_joint",
                    "gru",
                    "projected_gru",
                ):
                    for seed in common.SEEDS[:3]:
                        add(f"kuairand/{window}", model, seed, bucket=bucket)
    elif suite == "A7":
        for year in (2010, 2011):
            for offset in (14, 28):
                for model in (
                    "joint_gaussian",
                    "fixed_gaussian",
                    "joint_discrete",
                    "no_dynamics",
                    "deepar_joint",
                ):
                    for seed in common.SEEDS[:3]:
                        add(f"retail/{year}", model, seed, offset=offset)
    else:
        raise ValueError(suite)
    return result


def load_data(job):
    if "bucket" in job:
        from .datasets import load_bucket

        return load_bucket(job["bucket"], job["key"].split("/")[1])
    if "offset" in job:
        from .datasets import load_rolling

        return load_rolling(int(job["key"].split("/")[1]), job["offset"])
    return common.load_real(job["key"])


def path(job, kind):
    return (
        PRIVATE / "checkpoints" / (job["id"] + ".pt")
        if kind == "checkpoint"
        else OUT / kind / (job["id"] + ".json")
    )


def model_sources(job):
    files = [
        Path(variants.__file__),
        Path(common.__file__),
        common.BASE / "backend/scripts/dgd/feedback_channels.py",
        common.BASE / "backend/oransim/research/dgd/world_model/differentiable_market.py",
        common.BASE / "backend/oransim/research/dgd/world_model/population_comparisons.py",
        common.BASE / "backend/oransim/research/dgd/world_model/population_gru_projection.py",
    ]
    if job["model"].startswith("deepar"):
        files += [
            common.BASE / "backend/scripts/dgd/evaluate_population_deepar.py",
            common.BASE / "backend/scripts/dgd/main_experiments/baselines.py",
        ]

    if "bucket" in job or "offset" in job:
        files += [Path(__file__).with_name("datasets.py")]
    if job["model"] == "matched_discrete_d2":
        files += [Path(__file__).with_name("representation.py")]
    return {str(p.relative_to(common.BASE)): common.digest(p) for p in files}


def initialize_worker():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def worker(job, phase):
    start = time.perf_counter()
    data, checkpoint = load_data(job), path(job, "checkpoint")
    if phase == "fit":

        if job["model"].startswith("deepar"):
            from main_experiments.baselines import fit_baseline as fit
        elif job["model"] == "matched_discrete_d2":
            from .representation import fit
        else:
            fit = variants.fit
        fit_cpu_start = time.process_time()
        result = fit(job, data, common.POLICY, checkpoint)
        result["train_cpu_seconds"] = time.process_time() - fit_cpu_start
        result.update(
            job=job, model_sources=model_sources(job), policy=common.POLICY, completed_utc=now()
        )
        common.write_json(path(job, "selections"), result)
    else:
        selection = json.loads(path(job, "selections").read_text())
        if common.digest(checkpoint) != selection["snapshot_sha256"]:
            raise RuntimeError("checkpoint changed after selection")
        if selection["model_sources"] != model_sources(job):
            raise RuntimeError("fitting sources changed after selection")

        if job["model"].startswith("deepar"):
            from main_experiments.baselines import score_baseline

            from .score_memory import chunked_scoring

            with chunked_scoring():
                result = score_baseline(job, data, selection, checkpoint)
        else:
            from .statistics import score_market

            if job["model"] == "matched_discrete_d2":
                from .representation import restore
            else:
                restore = variants.restore
            model, state = restore(job, data, checkpoint)
            result = score_market(model, data, state, dispersion=selection["dispersion"])
        if job["model"].startswith("deepar"):
            result["scoring_sources"] = {
                "score_memory.py": common.digest(Path(__file__).with_name("score_memory.py"))
            }
        result.update(
            job=job,
            completed_utc=now(),
            selection_sha256=common.digest(path(job, "selections")),
            protocol_sha256=common.digest(OUT / "protocol.json"),
        )
        common.write_json(path(job, "scores"), result)
    return dict(id=job["id"], seconds=time.perf_counter() - start, pid=os.getpid())


def initialize():
    OUT.mkdir(parents=True, exist_ok=True)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    if (OUT / "protocol.json").exists():
        return
    protocol = dict(
        created_utc=now(),
        previous_protocol_sha256=common.digest(common.OUT / "protocol.json"),
        policy=common.POLICY,
        seeds=common.SEEDS,
        small_suite_seeds=common.SEEDS[:3],
        horizons=[1, 3, 7],
        forecast_samples=2048,
        selection="Train/validation only; all selected fits of each suite sealed before its test scoring.",
        checkpoint="All parameters initialized afresh. Only immutable warm-up buffers reused.",
        uncertainty=dict(
            resamples=5000,
            seed=20260926,
            calendar_blocks={"kuairand": 3, "retail": 7},
            intervals=["seed", "calendar", "crossed"],
            bucket_resampling="A3: buckets are an additional outer paired sampling level.",
        ),
        A1="Same post-transition zero clamping as frozen channel intervention, throughout training and replay. common also enters behavior logits.",
        A3=dict(
            buckets=[2, 3, 4, 5, 6],
            models=[
                "joint_gaussian",
                "fixed_gaussian",
                "joint_discrete",
                "separated",
                "no_dynamics",
                "deepar_joint",
                "gru",
                "projected_gru",
            ],
            deepar="Training-mean count scaling.",
        ),
        A4=dict(
            components=2,
            dimensions=[2, 3],
            nodes_per_component={"2": 49, "3": 64},
            matched_discrete_d2=dict(
                components=4,
                effective_distribution_parameters_per_cohort=11,
                initialization="Four equiprobable sign combinations matching Gaussian mean and full covariance.",
            ),
        ),
        A5=dict(
            alpha=[0.05, 0.2, 1.0],
            dispersion=["fixed 50", "global softplus parameter initialized 50"],
            learned_dispersion_regularization="No dispersion L2 penalty; original regularizer and parameter normalization otherwise retained.",
        ),
        A6="Retail separated ten seeds; weekly naive and training-only weekday-factor EWMA combined with three historical joint distributions.",
        A7=dict(
            offset_days=[14, 28],
            split_lengths=[31, 59, 14, 17],
            deepar="Training-mean count scaling",
        ),
        order=ORDER,
        resource_limit=dict(max_workers=5, threads=1, initial_workers=3),
        jobs={suite: jobs(suite) for suite in ORDER if suite != "A6-seasonal"},
    )
    common.write_json(OUT / "protocol.json", protocol)
    (OUT / "protocol.sha256").write_text(common.digest(OUT / "protocol.json") + "\n")


def run(suite, phase, workers):
    initialize()
    all_jobs = jobs(suite)
    seal_path = OUT / (suite + "-selection-seal.json")
    if phase == "score":
        if suite in ("A4", "A4-discrete"):
            family = json.loads((OUT / "A4-family-selection-seal.json").read_text())
            for member, digest in family["suites"].items():
                if common.digest(OUT / (member + "-selection-seal.json")) != digest:
                    raise RuntimeError("A4 family selection changed")
        seal = json.loads(seal_path.read_text())
        if set(seal["jobs"]) != {j["id"] for j in all_jobs}:
            raise RuntimeError("suite selection is incomplete")
        for job in all_jobs:
            for kind in ("checkpoint", "selections"):
                if common.digest(path(job, kind)) != seal["jobs"][job["id"]][kind]:
                    raise RuntimeError("selection seal changed")
    remaining = []
    for job in all_jobs:
        record_path = path(job, "selections" if phase == "fit" else "scores")
        if record_path.exists():
            record = json.loads(record_path.read_text())
            if phase == "fit" and (
                record["model_sources"] != model_sources(job)
                or record["snapshot_sha256"] != common.digest(path(job, "checkpoint"))
            ):
                raise RuntimeError("existing fit belongs to changed source/checkpoint")
        else:
            remaining.append(job)
    start, failures = time.perf_counter(), []
    print(
        json.dumps(
            dict(
                event="start",
                suite=suite,
                phase=phase,
                jobs=len(remaining),
                workers=workers,
                pid=os.getpid(),
                utc=now(),
            )
        ),
        flush=True,
    )
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=mp.get_context("spawn"), initializer=initialize_worker
    ) as pool:
        pending = {pool.submit(worker, j, phase): j for j in remaining}
        for future in as_completed(pending):
            job = pending[future]
            try:
                print(
                    json.dumps(dict(event="complete", phase=phase, **future.result())), flush=True
                )
            except Exception as error:
                item = dict(job=job, error=repr(error), traceback=traceback.format_exc())
                common.write_json(OUT / "errors" / (phase + "-" + job["id"] + ".json"), item)
                failures.append(item)
                print(json.dumps(dict(event="error", id=job["id"], error=repr(error))), flush=True)
    if failures:
        raise RuntimeError(f"{len(failures)} failed jobs")
    if phase == "fit":
        common.write_json(
            seal_path,
            dict(
                sealed_utc=now(),
                protocol_sha256=common.digest(OUT / "protocol.json"),
                jobs={
                    j["id"]: {k: common.digest(path(j, k)) for k in ("checkpoint", "selections")}
                    for j in all_jobs
                },
            ),
        )
    common.write_json(
        OUT / (suite + "-" + phase + "-complete.json"),
        dict(utc=now(), jobs=len(all_jobs), seconds=time.perf_counter() - start),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=ORDER[:-1])
    parser.add_argument("phase", choices=["fit", "score"])
    parser.add_argument("--workers", type=int, default=3, choices=range(1, 6))
    args = parser.parse_args()
    run(args.suite, args.phase, args.workers)
