"""Independently reconstruct the paired summaries from persisted daily scores."""

import json

import numpy as np
import run

run.sealed()
summary = json.loads((run.OUT / "summary.json").read_text())
intervals = json.loads((run.OUT / "paired-intervals.json").read_text())
scores = {}
for seed in run.common.SEEDS:
    for model in ("dgd", "no_dynamics", *run.MODES):
        path = (
            run.score(seed, model)
            if model in run.MODES
            else run.OLD / "scores" / f"controlled/dynamics/{seed}/{model}.json"
        )
        result = json.loads(path.read_text())
        scores[seed, model] = result
        baseline = scores[seed, "dgd"]
        for field in ("oracle", "oracle_arrivals", "observed_patterns", "dates"):
            assert result[field] == baseline[field], (seed, model, field)


def vals(result, metric):
    if metric == "joint_kl":
        return np.mean(result["unit_joint_kl"], axis=1)
    if metric == "marginal_probability_mae":
        return np.mean(result["marginal_absolute_error"], axis=(1, 2))
    arrivals = np.array(result["predicted_arrivals"])
    if metric == "oracle_arrival_mae":
        return np.mean(np.abs(arrivals - np.array(result["oracle_arrivals"])), axis=1)
    return np.abs(arrivals.sum(axis=1) - np.array(result["observed_patterns"]).sum(axis=(1, 2)))


for model in ("dgd", "no_dynamics", *run.MODES):
    for metric in run.METRICS:
        a = np.array([vals(scores[s, model], metric).mean() for s in run.common.SEEDS])
        saved = summary[model][metric]
        np.testing.assert_allclose(
            a, [saved["by_seed"][str(s)] for s in run.common.SEEDS], rtol=1e-12
        )
        np.testing.assert_allclose(
            [a.mean(), a.std(ddof=1), np.median(a)],
            [saved["mean"], saved["sample_sd"], saved["median"]],
            rtol=1e-12,
        )
for left, right in run.PAIRS:
    for metric in run.METRICS:
        delta = np.stack(
            [
                vals(scores[s, left], metric) - vals(scores[s, right], metric)
                for s in run.common.SEEDS
            ]
        )
        rng = np.random.default_rng(20260926)
        seeds = rng.integers(10, size=(5000, 10))
        starts = rng.integers(12, size=(5000, 4))
        days = ((starts[:, :, None] + np.arange(3)) % 12).reshape(5000, 12)
        draws = delta[seeds[:, :, None], days[:, None, :]].mean(axis=(1, 2))
        saved = intervals[f"{left} - {right}"][metric]
        np.testing.assert_allclose(
            np.quantile(draws, [0.025, 0.975]),
            [saved["crossed_seed_calendar_95"]["low"], saved["crossed_seed_calendar_95"]["high"]],
            atol=1e-12,
        )
        np.testing.assert_allclose(delta.mean(), saved["mean_difference"], atol=1e-12)
        per_seed = delta.mean(1)
        assert (saved["left_wins"], saved["right_wins"], saved["ties"]) == (
            int((per_seed < 0).sum()),
            int((per_seed > 0).sum()),
            int((per_seed == 0).sum()),
        )
run.write(
    run.OUT / "verification.json",
    {
        "cells": len(scores),
        "metrics": len(run.METRICS),
        "paired_intervals": len(run.PAIRS) * len(run.METRICS),
        "same_generated_observations_and_oracle": True,
        "summary_reconstructed": True,
        "crossed_intervals_reconstructed": True,
    },
)
print("Verified 40 cells, 16 crossed intervals and paired observations.")
