#!/usr/bin/env python3
"""Summarize fixed retail runs and paired calendar-block uncertainty."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

BASE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(BASE / "backend"))
from oransim.research.dgd.world_model.differentiable_market import (
    DifferentiableMarket,
    MarketDay,
    score_days,
)

VARIANTS = ("fixed_gaussian", "joint_gaussian", "joint_discrete", "direct", "no_dynamics")


def describe(values):
    return {"mean": float(np.mean(values)), "seed_sd": float(np.std(values, ddof=1))}


def block_indices(n, rng, block=7):
    starts = rng.integers(0, n, size=int(np.ceil(n / block)))
    return np.concatenate([(s + np.arange(block)) % n for s in starts])[:n]


def paired(window, candidate, resamples=5000):
    runs = window["runs"]
    gaussians = [v["daily"] for k, v in runs.items() if k.endswith("-joint_gaussian")]
    others = [v["daily"] for k, v in runs.items() if k.endswith("-" + candidate)]
    if len(gaussians) != 3 or len(others) != 3:
        raise ValueError("three completed paired seed fits required")
    days = [d["date"] for d in gaussians[0]]
    assert all([d["date"] for d in r] == days for r in gaussians + others)
    events = np.array([d["events"] for d in gaussians[0]], dtype=float)
    joint_delta = np.mean([[d["joint_nll"] for d in r] for r in gaussians], 0) - np.mean(
        [[d["joint_nll"] for d in r] for r in others], 0
    )
    mae_delta = np.mean(
        [[abs(d["predicted_exposures"] - d["exposures"]) for d in r] for r in gaussians], 0
    ) - np.mean([[abs(d["predicted_exposures"] - d["exposures"]) for d in r] for r in others], 0)
    rng = np.random.default_rng(20260918)
    samples = []
    for _ in range(resamples):
        index = block_indices(len(events), rng)
        if events[index].sum() > 0:
            samples.append(
                [np.average(joint_delta[index], weights=events[index]), mae_delta[index].mean()]
            )
    interval = np.quantile(samples, [0.025, 0.975], axis=0)
    return {
        "difference": "joint_gaussian minus " + candidate,
        "days": len(days),
        "block_length": 7,
        "joint_nll_difference": float(np.average(joint_delta, weights=events)),
        "joint_nll_95_interval": interval[:, 0].tolist(),
        "transaction_mae_difference": float(mae_delta.mean()),
        "transaction_mae_95_interval": interval[:, 1].tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results", type=Path, default=BASE / "outputs/dgd/results/data-preparation/retail"
    )
    parser.add_argument(
        "--private", type=Path, default=BASE / "outputs/dgd/runtime/data-preparation/retail"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    values = json.loads((args.results / "results.json").read_text())
    protocol = json.loads((args.results / "protocol.json").read_text())
    for name, sha in protocol["source_sha256"].items():
        if hashlib.sha256((BASE / name).read_bytes()).hexdigest() != sha:
            raise ValueError(f"protocol source changed: {name}")
    audit = {"source_hashes_match": True, "snapshots": [], "quadrature": []}
    for window, data in values.items():
        records = json.loads((args.private / window / "records.json").read_text())
        split = {k: [MarketDay.from_dict(d) for d in rows] for k, rows in records.items()}
        for path in sorted((args.private / window).glob("*-train.json")):
            model, state, metadata, simulation = DifferentiableMarket.load(path)
            if (
                simulation
                or state.day != len(split["train"])
                or path.stat().st_mode & 0o777 != 0o600
            ):
                raise ValueError("invalid real training snapshot")
            final_path = path.with_name(path.name.replace("-train.json", "-final.json"))
            _, final, _, final_simulation = DifferentiableMarket.load(final_path)
            if (
                final_simulation
                or final.day != sum(len(x) for x in split.values())
                or final_path.stat().st_mode & 0o777 != 0o600
            ):
                raise ValueError("invalid final snapshot")
            for p in (path, final_path):
                audit["snapshots"].append(
                    {
                        "path": str(p.relative_to(BASE)),
                        "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                    }
                )
            if model.config.family == "gaussian":
                high = DifferentiableMarket(replace(model.config, quadrature=25))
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
                score = float(
                    np.average([r["joint_nll"] for r in rows], weights=[r["events"] for r in rows])
                )
                run = data["runs"][path.name.removesuffix("-train.json")]
                audit["quadrature"].append(
                    {
                        "window": window,
                        "model": path.name.removesuffix("-train.json"),
                        "high_order_test_nll": score,
                        "delta": score - run["test"]["joint_nll"],
                        "high_order_transaction_mae": float(
                            np.mean([abs(r["predicted_exposures"] - r["exposures"]) for r in rows])
                        ),
                        "max_absolute_daily_prediction_change": float(
                            max(
                                abs(a["predicted_exposures"] - b["predicted_exposures"])
                                for a, b in zip(rows, run["daily"], strict=False)
                            )
                        ),
                        "maximum_standard_deviation": float(model.cholesky().detach().abs().max()),
                    }
                )
    (args.results / "artifact-audit.json").write_text(
        json.dumps(audit, indent=2, allow_nan=False) + "\n"
    )
    summary = {
        "metric_scope": {
            "joint_nll": "invoice-weighted joint basket-pattern NLL conditional on observed positive transaction",
            "count": "retained positive merchandise invoices per calendar day",
            "seed_sd": "training-seed standard deviation within one fixed test window",
            "interval": "paired circular moving-calendar-block percentile interval, 7-day blocks, 5000 resamples; fixed fitted models; unadjusted exploratory intervals; only 17 test days per window",
        },
        "windows": {},
    }
    for window, data in values.items():
        if len(data["runs"]) != 15:
            raise ValueError("all five variants and three seeds must finish")
        out = {"data": data["data"], "models": {}, "baselines": {}, "paired_comparisons": {}}
        for variant in VARIANTS:
            runs = [v for k, v in data["runs"].items() if k.endswith("-" + variant)]
            out["models"][variant] = {
                metric: describe([r["test"][metric] for r in runs])
                for metric in ("joint_nll", "count_nll", "transaction_mae", "transaction_rmse")
            }
            out["models"][variant]["selected_epochs"] = [r["selected_epoch"] for r in runs]
            out["models"][variant]["train_seconds"] = [r["train_seconds"] for r in runs]
            out["models"][variant]["horizons"] = {}
            for h in (1, 3, 7):
                horizon_rows = [[d for d in r["multi_step"] if d["horizon"] == h] for r in runs]
                out["models"][variant]["horizons"][str(h)] = {
                    "origins": len(horizon_rows[0]),
                    "transaction_mae": describe(
                        [
                            np.mean(
                                [abs(d["predicted_transactions"] - d["transactions"]) for d in rows]
                            )
                            for rows in horizon_rows
                        ]
                    ),
                    "joint_nll": describe(
                        [
                            np.average(
                                [d["joint_nll"] for d in rows], weights=[d["events"] for d in rows]
                            )
                            for rows in horizon_rows
                        ]
                    ),
                }
        for h in (1, 3, 7):
            rows = [d for d in data["baselines"] if d["horizon"] == h]
            out["baselines"][str(h)] = {
                name: float(np.mean([abs(d[name] - d["transactions"]) for d in rows]))
                for name in ("last", "weekly")
            }
        for variant in ("fixed_gaussian", "joint_discrete", "direct", "no_dynamics"):
            out["paired_comparisons"][variant] = paired(data, variant)
        out["validation_selected"] = {
            str(seed): json.loads((args.results / window / f"{seed}-selection.json").read_text())[
                "selected"
            ]
            for seed in protocol["seeds"]
        }
        summary["windows"][window] = out
    (args.results / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
