"""Compare the first four days of the rollout with observed RedNote medians.

The observed curves come from a private note snapshot and are not distributed.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiments/prelaunch/results"


def exponential(days, reference, rate):
    if rate == 0:
        return np.asarray(days, dtype=float) / reference
    return -np.expm1(-rate * np.asarray(days)) / -np.expm1(-rate * reference)


def errors(predicted, target):
    delta = np.asarray(predicted) - np.asarray(target)
    return {
        "sse": float(np.dot(delta, delta)),
        "rmse": float(np.sqrt(np.mean(delta**2))),
        "mae": float(np.mean(np.abs(delta))),
        "max_abs_residual": float(np.max(np.abs(delta))),
    }


def fit_rate(days, reference, target):
    grid = np.r_[0.0, np.logspace(-8, 2, 1001)]

    def objective(rate):
        return float(np.sum((exponential(days, reference, rate) - target) ** 2))

    idx = int(np.argmin([objective(x) for x in grid]))
    candidates = [0.0, 100.0, float(grid[idx])]
    if 0 < idx < len(grid) - 1:
        best = minimize_scalar(
            objective,
            bounds=(grid[idx - 1], grid[idx + 1]),
            method="bounded",
            options={"xatol": 1e-12},
        )
        candidates.append(float(best.x))
    rate = min(candidates, key=objective)
    return {
        "lambda_per_day": rate,
        "boundary_solution": rate in (0.0, 100.0),
        **errors(exponential(days, reference, rate), target),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mechanisms", type=Path, default=RESULTS / "mechanisms")
    parser.add_argument(
        "--observed",
        type=Path,
        required=True,
        help="JSON with D_ref and per-KPI daily medians from the private note snapshot",
    )
    args = parser.parse_args()
    observed = json.loads(args.observed.read_text())
    days = np.arange(1, observed["D_ref"] + 1)
    import pandas as pd

    metadata = pd.read_csv(args.mechanisms / "propagation_metrics.csv")
    selected = (metadata["scenario"] == "s0") & (metadata["matrix"] == "structured")
    with np.load(args.mechanisms / "segment_trajectories.npz", allow_pickle=False) as archive:
        total = archive["channels"].tolist().index("total")
        mass = archive["trajectories"][selected, total].sum(axis=1)
    cumulative = np.cumsum(mass[:, : len(days)], axis=1)
    simulated = (cumulative / cumulative[:, -1:]).mean(axis=0)
    paid = exponential(days, len(days), 0.4)
    for outcome, values in observed["kpis"].items():
        medians = [point["median"] for point in values["points"]]
        print(
            outcome,
            fit_rate(days, len(days), medians)["lambda_per_day"],
            errors(paid, medians)["rmse"],
            errors(simulated, medians)["rmse"],
        )


if __name__ == "__main__":
    main()
