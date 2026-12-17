#!/usr/bin/env python3
"""C5 recurrence-channel split. Selection and scoring are separate commands."""

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from types import MethodType

import numpy as np
import torch
from feedback_channels import channel_transition
from main_experiments import common, controlled, summarize

BASE = common.BASE
OUT = Path(os.environ.get("RECURRENCE_OUTPUT_BASE", BASE / "outputs/dgd/results/controlled-split"))
OLD = Path(os.environ.get("RECURRENCE_REVIEW_BASE", common.OUT))
PRIVATE = Path(os.environ.get("RECURRENCE_REVIEW_CHECKPOINTS", common.PRIVATE / "checkpoints"))
NEW_CHECKPOINTS = Path(
    os.environ.get(
        "RECURRENCE_CHECKPOINTS", BASE / "outputs/dgd/runtime/recurrence-split/checkpoints"
    )
)

MODES = ("remove_response_state", "remove_arrival_error_state")
METRICS = ("joint_kl", "marginal_probability_mae", "oracle_arrival_mae", "arrival_mae")
PAIRS = [(a, b) for a in MODES for b in ("dgd", "no_dynamics")]
POLICY = common.POLICY
ORIGINAL_BUILDER = controlled._dynamic_model


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def model_for(job):
    if job["variant"] in MODES:
        model = ORIGINAL_BUILDER({**job, "variant": "dgd"})
        model.transition = MethodType(channel_transition(job["variant"]), model)
        return model
    return ORIGINAL_BUILDER(job)


def job(seed, variant):
    return dict(
        id=f"controlled/dynamics/{seed}/{variant}",
        task="dynamics",
        experiment="C5",
        model=variant,
        teacher="dynamic",
        variant=variant,
        seed=seed,
    )


def sel(seed, variant):
    return OUT / "selections" / str(seed) / f"{variant}.json"


def ckpt(seed, variant):
    return NEW_CHECKPOINTS / str(seed) / f"{variant}.pt"


def score(seed, variant):
    return OUT / "scores" / str(seed) / f"{variant}.json"


def verify_old():
    protocol = json.loads((OLD / "protocol.json").read_text())
    assert protocol["policy"] == POLICY
    assert sha(OLD / "protocol.json") == (OLD / "protocol.sha256").read_text().strip()
    for name, digest in protocol["source_sha256"].items():
        assert sha(BASE / name) == digest, f"C5 source changed: {name}"
    assert sha(OLD / "jobs.json") == protocol["jobs_sha256"]
    seal = json.loads((OLD / "supplement-selection-seal.json").read_text())["jobs"]
    result = {}
    for seed in common.SEEDS:
        for variant in ("dgd", "no_dynamics"):
            ident = f"controlled/dynamics/{seed}/{variant}"
            selection_path = OLD / "selections" / f"{ident}.json"
            checkpoint_path = PRIVATE / f"{ident}.pt"
            score_path = OLD / "scores" / f"{ident}.json"
            s = json.loads(selection_path.read_text())
            hashes = seal[ident]
            assert sha(selection_path) == hashes["selection_sha256"]
            assert sha(checkpoint_path) == hashes["checkpoint_sha256"] == s["snapshot_sha256"]
            previous = json.loads(score_path.read_text())
            assert previous["selection_sha256"] == hashes["selection_sha256"]
            assert previous["protocol_sha256"] == sha(OLD / "protocol.json")
            split, _, _ = controlled.dynamics_data(seed)
            assert controlled._observations_digest(split) == s["train_validation_sha256"]
            result[ident] = {
                **hashes,
                "score_sha256": sha(score_path),
                "train_validation_sha256": s["train_validation_sha256"],
            }
    return result


def preflight():
    assert list(common.SEEDS) == list(controlled.SEEDS)
    assert dict(epochs=600, warmup_epochs=100, patience=60, min_delta=1e-7, clip=10.0) == POLICY
    split, _, _ = controlled.dynamics_data(common.SEEDS[0])
    for variant in MODES:
        model = model_for(job(common.SEEDS[0], variant))
        state = model.initial_state()
        for day in split["train"][:3]:
            output = model(day.batch, state)
            state = model.transition(state, day.batch, output, day.patterns)
        disabled = ("shift", "memory", "fatigue") if variant == MODES[0] else ("common", "supply")
        assert all(torch.count_nonzero(getattr(state, name)) == 0 for name in disabled)
        loss, _ = model.day_loss(split["train"][3], state)
        (loss["joint_nll"] + 0.05 * loss["count_nll"]).backward()
        assert any(p.grad is not None and torch.any(p.grad != 0) for p in model.parameters())


def fit_one(item):
    seed, variant = item
    torch.set_num_threads(1)
    controlled._dynamic_model = model_for
    result = controlled.fit_controlled(job(seed, variant), POLICY, ckpt(seed, variant))
    result["job"] = job(seed, variant)
    write(sel(seed, variant), result)
    print(
        json.dumps(
            {
                "event": "fit",
                "seed": seed,
                "variant": variant,
                "epochs": result["epochs"],
                "seconds": result["train_seconds"],
            }
        ),
        flush=True,
    )


def fit():
    preflight()
    prior = verify_old()
    write(OUT / "reuse-verification.json", prior)
    write(
        OUT / "protocol.json",
        {
            "seeds": common.SEEDS,
            "policy": POLICY,
            "channels": list(MODES),
            "source_c5_protocol_sha256": sha(OLD / "protocol.json"),
            "channel_source_sha256": sha(BASE / "backend/scripts/dgd/feedback_channels.py"),
            "script_sha256": sha(__file__),
            "worker_limit": 2,
            "test_scoring": "Only after all 20 selections and checkpoints are sealed.",
            "bootstrap": {"resamples": 5000, "seed": 20260926, "circular_block_days": 3},
        },
    )
    items = [(seed, variant) for seed in common.SEEDS for variant in MODES]
    started = time.time()
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(fit_one, items))
    seal = {}
    for seed, variant in items:
        s = json.loads(sel(seed, variant).read_text())
        assert sha(ckpt(seed, variant)) == s["snapshot_sha256"]
        assert (
            s["train_validation_sha256"]
            == prior[f"controlled/dynamics/{seed}/dgd"]["train_validation_sha256"]
        )
        seal[f"{seed}/{variant}"] = {
            "selection_sha256": sha(sel(seed, variant)),
            "checkpoint_sha256": sha(ckpt(seed, variant)),
        }
    write(
        OUT / "selection-seal.json",
        {
            "sealed_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": time.time() - started,
            "protocol_sha256": sha(OUT / "protocol.json"),
            "jobs": seal,
        },
    )


def sealed():
    seal = json.loads((OUT / "selection-seal.json").read_text())
    assert seal["protocol_sha256"] == sha(OUT / "protocol.json")
    assert json.loads((OUT / "protocol.json").read_text())["script_sha256"] == sha(__file__)
    assert len(seal["jobs"]) == 20
    for seed in common.SEEDS:
        for variant in MODES:
            s = seal["jobs"][f"{seed}/{variant}"]
            assert sha(sel(seed, variant)) == s["selection_sha256"]
            assert sha(ckpt(seed, variant)) == s["checkpoint_sha256"]
    return seal


def daily(result):
    observed = np.asarray(result["observed_patterns"]).sum(-1)
    predicted_arrivals = np.asarray(result["predicted_arrivals"])
    return {
        "joint_kl": np.asarray(result["unit_joint_kl"]).mean(axis=1),
        "marginal_probability_mae": np.asarray(result["marginal_absolute_error"]).mean(axis=(1, 2)),
        "oracle_arrival_mae": np.abs(
            predicted_arrivals - np.asarray(result["oracle_arrivals"])
        ).mean(axis=1),
        "arrival_mae": np.abs(predicted_arrivals.sum(axis=1) - observed.sum(axis=1)),
    }


def scoring():
    sealed()
    verify_old()
    controlled._dynamic_model = model_for
    for seed in common.SEEDS:
        for variant in MODES:
            selection = json.loads(sel(seed, variant).read_text())
            result = controlled.score_controlled(job(seed, variant), selection, ckpt(seed, variant))
            write(score(seed, variant), result)
    summarize_scores()


def summarize_scores():
    all_results = {}
    for seed in common.SEEDS:
        for variant in ("dgd", "no_dynamics", *MODES):
            if variant in MODES:
                result = json.loads(score(seed, variant).read_text())
            else:
                ident = f"controlled/dynamics/{seed}/{variant}"
                result = json.loads((OLD / "scores" / f"{ident}.json").read_text())
            values = daily(result)
            for metric in METRICS[:3]:
                assert np.isclose(np.mean(values[metric]), result[metric], rtol=1e-10, atol=1e-12)
            assert len(result["dates"]) == 12
            all_results[(seed, variant)] = (result, values)
    summary = {}
    for variant in ("dgd", "no_dynamics", *MODES):
        summary[variant] = {}
        for metric in METRICS:
            vals = {
                str(seed): float(all_results[seed, variant][1][metric].mean())
                for seed in common.SEEDS
            }
            a = np.array(list(vals.values()))
            summary[variant][metric] = {
                "mean": float(a.mean()),
                "sample_sd": float(a.std(ddof=1)),
                "median": float(np.median(a)),
                "by_seed": vals,
            }
    intervals = {}
    for left, right in PAIRS:
        intervals[f"{left} - {right}"] = {}
        for metric in METRICS:
            mappings = []
            for variant in (left, right):
                runs = {}
                for seed in common.SEEDS:
                    result, values = all_results[seed, variant]
                    arr = values[metric]
                    runs[seed] = {
                        "metrics": {"arrival_mae": float(arr.mean())},
                        "daily": [
                            {
                                "origin": date,
                                "target": date,
                                "events": 1.0,
                                "arrival_abs_error": float(val),
                            }
                            for date, val in zip(result["dates"], arr, strict=False)
                        ],
                    }
                mappings.append(runs)
            interval = summarize.paired_interval(*mappings, metric="arrival_mae", block_length=3)
            diffs = np.array(list(interval["paired_seed_differences"].values()))
            interval.update(
                metric=metric,
                difference=f"{left} - {right}",
                left_wins=int((diffs < 0).sum()),
                right_wins=int((diffs > 0).sum()),
                ties=int((diffs == 0).sum()),
            )
            intervals[f"{left} - {right}"][metric] = interval
    write(OUT / "summary.json", summary)
    write(OUT / "paired-intervals.json", intervals)
    print(json.dumps({"event": "scoring_complete", "cells": len(all_results)}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["fit", "score", "summarize"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    if any(
        os.environ.get(k) != "1"
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    ):
        raise RuntimeError("Numerical library threads must be set to 1")
    {"fit": fit, "score": scoring, "summarize": summarize_scores}[args.phase]()
