"""Replay C5 scores from the frozen checkpoints, after this suite is sealed."""

import json
import time

import numpy as np
import run
import torch

torch.set_num_threads(1)
run.sealed()
run.verify_old()
start = time.perf_counter()
checked = {}
for seed in run.common.SEEDS:
    for variant in ("dgd", "no_dynamics"):
        ident = f"controlled/dynamics/{seed}/{variant}"
        selection = json.loads((run.OLD / "selections" / f"{ident}.json").read_text())
        saved = json.loads((run.OLD / "scores" / f"{ident}.json").read_text())
        replay = run.controlled.score_controlled(
            run.job(seed, variant), selection, run.PRIVATE / f"{ident}.pt"
        )
        max_error = 0.0
        for field in (
            "unit_joint_kl",
            "oracle",
            "predicted",
            "oracle_arrivals",
            "predicted_arrivals",
            "observed_patterns",
            "marginal_absolute_error",
            "action_absolute_error",
            "joint_kl",
            "marginal_probability_mae",
            "behavioral_count_mae",
            "oracle_arrival_mae",
        ):
            expected, actual = np.asarray(saved[field]), np.asarray(replay[field])
            assert expected.shape == actual.shape
            assert np.allclose(expected, actual, rtol=1e-9, atol=1e-10), (ident, field)
            max_error = max(max_error, float(np.max(np.abs(expected - actual))))
        assert saved["dates"] == replay["dates"]
        checked[ident] = {"max_absolute_difference": max_error}
run.write(
    run.OUT / "reuse-replay.json",
    {"cells": checked, "elapsed_seconds": time.perf_counter() - start},
)
print(f"C5 replay verified: {len(checked)} cells", flush=True)
