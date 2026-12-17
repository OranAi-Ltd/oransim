#!/usr/bin/env python3
"""Aggregate the frozen supplementary experiments; audit numerical integration.

This script never fits models or selects hyperparameters. Intervals resample
calendar dates of fixed fitted models and are exploratory, unadjusted intervals.
"""

import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

BASE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(BASE / "backend"))
from oransim.research.dgd.world_model.differentiable_market import MarketDay, score_days
from oransim.research.dgd.world_model.population_comparisons import load_comparison

OUT = BASE / "outputs/dgd/results/data-preparation"
PRIVATE = BASE / "outputs/dgd/runtime/data-preparation/kuairand"
SEEDS = (20260915, 20260916, 20260917)


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def describe(values):
    return {
        "mean": float(np.mean(values)),
        "seed_sd": float(np.std(values, ddof=1)),
        "seeds": [float(v) for v in values],
    }


def model_summary(runs):
    summary = {
        key: describe([r["test"][key] for r in runs])
        for key in ("joint_nll", "count_nll", "exposure_mae", "exposure_rmse")
    }
    summary.update(
        allocated_trainable=[r["allocated_trainable"] for r in runs],
        train_seconds=[r["train_seconds"] for r in runs],
        selected_epochs=[r["selected_epoch"] for r in runs],
        horizons={},
    )
    for h in (1, 3, 7):
        rows = [[d for d in r["multi_step"] if d["horizon"] == h] for r in runs]
        origins = [(d["origin"], d["target"]) for d in rows[0]]
        assert all([(d["origin"], d["target"]) for d in r] == origins for r in rows)
        summary["horizons"][str(h)] = {
            "origins": len(origins),
            "exposure_mae": describe(
                [np.mean([abs(d["predicted_exposures"] - d["exposures"]) for d in r]) for r in rows]
            ),
            "joint_nll": describe(
                [
                    np.average([d["joint_nll"] for d in r], weights=[d["events"] for d in r])
                    for r in rows
                ]
            ),
        }
    return summary


def paired(a, b, block=3):
    dates = [r["date"] for r in a[0]["daily"]]
    assert all([d["date"] for d in r["daily"]] == dates for r in a + b)
    weights = np.array([r["events"] for r in a[0]["daily"]])
    assert all([d["events"] for d in r["daily"]] == weights.tolist() for r in a + b)
    delta = np.mean([[d["joint_nll"] for d in r["daily"]] for r in a], axis=0) - np.mean(
        [[d["joint_nll"] for d in r["daily"]] for r in b], axis=0
    )
    mae_delta = np.mean(
        [[abs(d["predicted_exposures"] - d["exposures"]) for d in r["daily"]] for r in a], axis=0
    ) - np.mean(
        [[abs(d["predicted_exposures"] - d["exposures"]) for d in r["daily"]] for r in b], axis=0
    )
    rng = np.random.default_rng(20260918)
    samples = []
    for _ in range(5000):
        starts = rng.integers(0, len(dates), int(np.ceil(len(dates) / block)))
        index = np.concatenate([(s + np.arange(block)) % len(dates) for s in starts])[: len(dates)]
        if weights[index].sum() > 0:
            samples.append(
                [np.average(delta[index], weights=weights[index]), mae_delta[index].mean()]
            )
    interval = np.quantile(samples, [0.025, 0.975], axis=0)
    return {
        "days": len(dates),
        "block_days": block,
        "resamples": 5000,
        "seed_joint_nll_differences": [
            x["test"]["joint_nll"] - y["test"]["joint_nll"] for x, y in zip(a, b, strict=False)
        ],
        "joint_nll_difference": float(np.average(delta, weights=weights)),
        "joint_nll_95_interval": interval[:, 0].tolist(),
        "exposure_mae_difference": float(mae_delta.mean()),
        "exposure_mae_95_interval": interval[:, 1].tolist(),
    }


def audit_kuairand(values, quadrature):
    protocol = read(OUT / "kuairand/protocol.json")
    for name, sha in protocol["source_sha256"].items():
        assert hashlib.sha256((BASE / name).read_bytes()).hexdigest() == sha, name
    audit = {"source_hashes_match": True, "snapshots": [], "quadrature": []}
    for policy, data in values.items():
        for regime, value in data["regimes"].items():
            raw = read(PRIVATE / policy / regime / "records.json")
            split = {k: [MarketDay.from_dict(d) for d in rows] for k, rows in raw.items()}
            for key, result in value["runs"].items():
                train_path = PRIVATE / policy / regime / f"{key}-train.json"
                model, state, _ = load_comparison(train_path)
                assert state.day == len(split["train"])
                final_path = train_path.with_name(f"{key}-final.json")
                _, final, _ = load_comparison(final_path)
                assert final.day == sum(map(len, split.values()))
                for path in (train_path, final_path):
                    assert path.stat().st_mode & 0o777 == 0o600
                    audit["snapshots"].append(
                        {
                            "path": str(path.relative_to(BASE)),
                            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        }
                    )
                if quadrature and model.config.family == "gaussian":
                    high = type(model)(replace(model.config, quadrature=25))
                    high.load_state_dict(
                        {
                            k: v
                            for k, v in model.state_dict().items()
                            if k not in ("nodes", "node_weights")
                        },
                        strict=False,
                    )
                    _, high_state = score_days(high, split["train"] + split["validation"])
                    rows, _ = score_days(high, split["test"], high_state)
                    nll = float(
                        np.average(
                            [r["joint_nll"] for r in rows], weights=[r["events"] for r in rows]
                        )
                    )
                    audit["quadrature"].append(
                        {
                            "policy": policy,
                            "regime": regime,
                            "model": key,
                            "high_order_test_nll": nll,
                            "delta": nll - result["test"]["joint_nll"],
                            "high_order_exposure_mae": float(
                                np.mean(
                                    [abs(r["predicted_exposures"] - r["exposures"]) for r in rows]
                                )
                            ),
                            "max_absolute_daily_prediction_change": float(
                                max(
                                    abs(a["predicted_exposures"] - b["predicted_exposures"])
                                    for a, b in zip(rows, result["daily"], strict=False)
                                )
                            ),
                        }
                    )
    return audit


if __name__ == "__main__":
    torch.set_num_threads(1)
    audit = audit_kuairand(read(OUT / "kuairand/results.json"), quadrature=True)
    write(OUT / "kuairand/artifact-audit.json", audit)
