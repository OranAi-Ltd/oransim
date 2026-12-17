"""Analyze frozen mechanism runs, including paired action-by-mechanism contrasts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "outputs/prelaunch/mechanisms"
ORDER = ["sl", "s0", "sc", "sk", "st", "sb", "scb", "stb"]


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def analyze(out):
    frame = pd.read_csv(out / "rollouts.csv")
    groups = pd.read_csv(out / "propagation_metrics.csv")
    means = pd.read_csv(out / "mechanism_means.csv")
    group_means = pd.read_csv(out / "propagation_means.csv")
    sensitivity = pd.read_csv(out / "sensitivity_means.csv")
    trajectories = np.load(out / "segment_trajectories.npz")["trajectories"]
    cached_path = ROOT / "experiments/prelaunch/results/campaign/scenario_results.json"
    cached = json.loads(cached_path.read_text())
    errors, relative_errors = [], []
    primary_runs = frame[(frame.population_seed == 2027) & (frame.variant == "full")]
    for scenario, rows in cached["seed_rollouts"].items():
        if scenario not in primary_runs.scenario.unique():
            continue
        for old in rows:
            actual = primary_runs[
                (primary_runs.scenario == scenario) & (primary_runs.seed == old["seed"])
            ]
            if len(actual):
                error = abs(float(actual.iloc[0].M14) - old["total_response_mass_14d"])
                errors.append(error)
                relative_errors.append(error / old["total_response_mass_14d"])
    bootstrap = np.random.default_rng(20260926)
    interactions = []
    action_pairs = [("sc", "s0"), ("sk", "s0"), ("sb", "s0"), ("st", "s0"), ("stb", "sb")]
    for pop, part in frame.groupby("population_seed", sort=True):
        seeds = sorted(part.seed.unique())
        draws = bootstrap.integers(0, len(seeds), (10000, len(seeds)))
        for candidate, baseline in action_pairs:
            for variant in ("uniform_exposure", "mean_feature_response"):
                for metric in ("M14", "initial_response_per_person"):
                    values = {}
                    for v in ("full", variant):
                        table = (
                            part[part.variant == v]
                            .pivot(index="seed", columns="scenario", values=metric)
                            .loc[seeds]
                        )
                        values[v] = (table[candidate] - table[baseline]).to_numpy()
                    delta = values["full"] - values[variant]
                    samples = delta[draws].mean(axis=1)
                    interactions.append(
                        {
                            "population_seed": pop,
                            "action_contrast": candidate + "-" + baseline,
                            "mechanism_contrast": "full-minus-" + variant,
                            "metric": metric,
                            "full_action_effect": float(values["full"].mean()),
                            "ablated_action_effect": float(values[variant].mean()),
                            "difference_in_action_effect": float(delta.mean()),
                            "ci95_low": float(np.quantile(samples, 0.025)),
                            "ci95_high": float(np.quantile(samples, 0.975)),
                        }
                    )
    pd.DataFrame(interactions).to_csv(out / "action_mechanism_interactions.csv", index=False)
    ranking_rows = []
    for setting, values in sensitivity.groupby("setting", sort=False):
        by_scenario = values.set_index("scenario")
        for objective, metric in (
            ("response_mass", "M14"),
            ("response_per_cny", "response_per_cny"),
        ):
            ranking = sorted(by_scenario.index, key=lambda s: (-by_scenario.loc[s, metric], s))
            ranking_rows.append(
                {
                    "setting": setting,
                    "objective": objective,
                    "selected": ranking[0],
                    "ranking": ">".join(ranking),
                }
            )
        ranking = sorted(
            by_scenario.index,
            key=lambda s: (
                -cached["scenario_predictions"][s]["coll"]["point"],
                -by_scenario.loc[s, "M14"],
                s,
            ),
        )
        ranking_rows.append(
            {
                "setting": setting,
                "objective": "collect_first",
                "selected": ranking[0],
                "ranking": ">".join(ranking),
            }
        )
    ranking_frame = pd.DataFrame(ranking_rows)
    ranking_frame.to_csv(out / "sensitivity_rankings.csv", index=False)
    # Daily segment shares and timing retain the three synthetic populations separately.
    daily_rows, centroid_rows = [], []
    for key, ids in groups.groupby(
        ["population_seed", "scenario", "matrix"], sort=True
    ).groups.items():
        pop, scenario, matrix = key
        arr = trajectories[np.asarray(list(ids))]
        for segment in range(60):
            organic = arr[:, 1, segment, :]
            totals = organic.sum(axis=1)
            centers = np.divide(
                (organic * np.arange(1, 15)).sum(axis=1),
                totals,
                out=np.full(len(totals), np.nan),
                where=totals > 0,
            )
            centroid_rows.append(
                {
                    "population_seed": pop,
                    "scenario": scenario,
                    "matrix": matrix,
                    "segment": segment,
                    "organic_time_centroid_day": (
                        float(np.nanmean(centers)) if np.isfinite(centers).any() else None
                    ),
                }
            )
            for d in range(14):
                daily_rows.append(
                    {
                        "population_seed": pop,
                        "scenario": scenario,
                        "matrix": matrix,
                        "segment": segment,
                        "day": d + 1,
                        "mean_organic_share": float(arr[:, 2, segment, d].mean()),
                    }
                )
    pd.DataFrame(daily_rows).to_csv(out / "segment_daily_share_means.csv", index=False)
    pd.DataFrame(centroid_rows).to_csv(out / "segment_time_centroids.csv", index=False)
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42})
    primary = means[means.population_seed == 2027]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for variant, label, marker in (
        ("full", "Full", "o"),
        ("uniform_exposure", "Uniform exposure", "s"),
        ("mean_feature_response", "Mean-feature response", "^"),
    ):
        values = primary[primary.variant == variant].set_index("scenario").loc[ORDER]
        axes[0].plot(ORDER, values.initial_response_per_person, marker=marker, ms=4, label=label)
    axes[0].set(ylabel="Initial response mass\nper reached individual", xlabel="Scenario")
    axes[0].legend(fontsize=8)
    for scenario, marker in (("s0", "o"), ("st", "x")):
        values = group_means[
            (group_means.population_seed == 2027) & (group_means.scenario == scenario)
        ]
        values = values.set_index("matrix").loc[
            ["structured", "within_segment", "uniform_cross_group"]
        ]
        axes[1].plot(
            ["Structured", "Within segment", "Uniform cross"],
            values.target_organic_share,
            marker=marker,
            ms=6,
            label=scenario,
            linestyle="-" if scenario == "s0" else "--",
        )
    axes[1].set(
        ylabel="Organic response share\nin original target groups", xlabel="Propagation matrix"
    )
    axes[1].legend()
    for suffix in ("png", "pdf"):
        fig.savefig(out / ("mechanism_comparison." + suffix), dpi=180, bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    setting_order = list(json.loads((out / "protocol.json").read_text())["sensitivity"])
    for scenario in ("sb", "scb"):
        values = (
            sensitivity[sensitivity.scenario == scenario].set_index("setting").loc[setting_order]
        )
        ax.plot(setting_order, values.M14_ratio_to_s0, "o-", label=scenario)
    ax.axhline(2, color="gray", ls="--", lw=1)
    ax.set(ylabel="Response mass\nrelative to baseline")
    ax.tick_params(axis="x", rotation=55)
    ax.legend()
    for suffix in ("png", "pdf"):
        fig.savefig(out / ("parameter_sensitivity." + suffix), dpi=180, bbox_inches="tight")
    plt.close(fig)
    inputs = [
        out / name
        for name in (
            "rollouts.csv",
            "propagation_metrics.csv",
            "segment_trajectories.npz",
            "protocol.json",
        )
    ]
    manifest = {
        "analysis_script_sha256": file_hash(Path(__file__)),
        "input_sha256": {p.name: file_hash(p) for p in inputs},
        "cached_case_sha256": file_hash(cached_path),
        "cached_comparison_rows": len(errors),
        "max_abs_cached_M14_difference": max(errors),
        "max_relative_cached_M14_difference": max(relative_errors),
        "output_sha256": {
            p.name: file_hash(p)
            for p in sorted(out.iterdir())
            if p.is_file() and p.name != "analysis_manifest.json"
        },
    }
    (out / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        json.dumps(
            {
                "cached_rows": len(errors),
                "cached_max_difference": max(errors),
                "action_interactions": len(interactions),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    analyze(parser.parse_args().out_dir)
