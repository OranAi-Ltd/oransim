"""Controlled exposure/response/propagation ablations of the actual OranSim rollout.

CPU-only, offline. Produces independent research artifacts; never changes the
paper, existing results, production parameters, or note-prediction checkpoints.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_oransim_campaign_case_study as case
from oransim.research.prelaunch.agents.statistical import StatisticalAgents
from oransim.research.prelaunch.data.creatives import make_creative
from oransim.research.prelaunch.data.platforms import PLATFORMS
from oransim.research.prelaunch.data.population import generate_population
from oransim.research.prelaunch.diffusion.hawkes import N_SEG, HawkesSimulator
from oransim.research.prelaunch.world_model.model import (
    AudienceFilter,
    ImpressionResult,
    PlatformWorldModel,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "outputs/prelaunch/mechanisms"
VARIANTS = ("full", "uniform_exposure", "mean_feature_response")
SENSITIVITY = {
    "default": {},
    "beta_0.6": {"beta": 0.6},
    "beta_1.2": {"beta": 1.2},
    "r_0.2": {"branching": 0.2},
    "r_0.5": {"branching": 0.5},
    "target_1.5": {"target_boost": 1.5},
    "target_2.5": {"target_boost": 2.5},
    "exploration_0.325": {"exploration": 0.325},
    "exploration_0.975": {"exploration": 0.975},
    "response_slopes_0.8": {"response_scale": 0.8},
    "response_slopes_1.2": {"response_scale": 1.2},
}


def configurations(spec):
    configs = case.scenario_configs(spec)
    configs["sl"] = {**configs["s0"], "budget_cny": 20000}
    configs["st"] = {**configs["s0"], "neutral_target": True}
    configs["stb"] = {**configs["sb"], "neutral_target": True}
    return configs


def creative_for(spec, config):
    item = spec["creatives"][config["creative_variant"]]
    return make_creative(
        config["creative_variant"],
        item["caption"],
        duration_sec=float(item["duration_sec"]),
        visual_style=item["visual_style"],
        music_mood=item["music_mood"],
        has_celeb=False,
        aigc_score=0.0,
        target_audience_hint="synthetic skincare audience",
    )


def audience_for(spec, config, target_boost=None):
    if config.get("neutral_target"):
        return None
    item = spec["audience"]
    return AudienceFilter(
        age_buckets=list(item["age_buckets"]),
        gender=int(item["gender"]),
        city_tiers=list(item["city_tiers"]),
        boost_strength=float(target_boost or item["boost_strength"]),
    )


def uniform_impression(wm, creative, platform, kol, audience, full, seed):
    """Use nested uniform sets while preserving selected people's actual features."""
    all_people = wm.simulate_impression(
        creative,
        platform,
        (wm.pop.N + 1) * PLATFORMS[platform].cpm_cny / 1000,
        audience_filter=audience,
        kol=kol,
        rng_seed=seed,
    )
    ids = np.random.default_rng(seed + 91000).permutation(wm.pop.N)[: len(full.agent_idx)]
    features = {}
    for key, values in all_people.score_breakdown.items():
        by_id = np.empty(wm.pop.N, dtype=values.dtype)
        by_id[all_people.agent_idx] = values
        features[key] = by_id[ids]
    weight = np.empty(wm.pop.N, dtype=np.float32)
    weight[all_people.agent_idx] = all_people.weight
    selected_weight = weight[ids]
    selected_weight = selected_weight / (selected_weight.max() + 1e-8)
    return ImpressionResult(ids, selected_weight, full.total_impressions, platform, features)


def mean_feature_outcome(pop, impression, creative, kol, noise, seed, response_scale=1.0):
    """Run production response on means of its engineered click/engage features."""
    ids = impression.agent_idx
    sub = pop.slice(ids)
    sub.bigfive = np.broadcast_to(sub.bigfive.mean(axis=0), sub.bigfive.shape)
    # The response consumes clipped absolute state, so average after that transform.
    sub.state[:, 0] = np.clip(np.abs(sub.state[:, 0]), 0, 1).mean()
    local = replace(
        impression,
        agent_idx=np.arange(len(ids)),
        score_breakdown={
            key: np.full_like(value, value.mean())
            for key, value in impression.score_breakdown.items()
        },
    )
    agents = StatisticalAgents(sub)
    agents.W_CLICK = agents.W_CLICK * response_scale
    agents.W_ENGAGE = agents.W_ENGAGE * response_scale
    outcome = agents.simulate(local, creative, kol=kol, fixed_noise=noise[ids], rng_seed=seed)
    return replace(outcome, agent_idx=ids)


def run_one(spec, config, seed, pop, wm, variant="full", params=None):
    params = params or {}
    creative = creative_for(spec, config)
    kol = case.make_kol(config["kol_tier"], spec)
    audience = audience_for(spec, config, params.get("target_boost"))
    weight = spec["population"]["represented_population"] / pop.N
    platform = spec["platform"]
    original_cfg = PLATFORMS[platform]
    try:
        if "exploration" in params:
            PLATFORMS[platform] = replace(original_cfg, algo_diversity=params["exploration"])
        full = wm.simulate_impression(
            creative,
            platform,
            config["budget_cny"] / weight,
            audience_filter=audience,
            kol=kol,
            rng_seed=seed,
        )
        impression = (
            uniform_impression(wm, creative, platform, kol, audience, full, seed)
            if variant == "uniform_exposure"
            else full
        )
    finally:
        PLATFORMS[platform] = original_cfg
    noise = np.random.default_rng(seed + 71000).normal(0, 1, pop.N).astype(np.float32)
    if variant == "mean_feature_response":
        outcome = mean_feature_outcome(pop, impression, creative, kol, noise, seed)
    else:
        agents = StatisticalAgents(pop)
        agents.W_CLICK = agents.W_CLICK * params.get("response_scale", 1.0)
        agents.W_ENGAGE = agents.W_ENGAGE * params.get("response_scale", 1.0)
        outcome = agents.simulate(
            impression, creative, kol=kol, fixed_noise=noise[impression.agent_idx], rng_seed=seed
        )
    hawkes = HawkesSimulator(
        pop, beta=params.get("beta", 0.9), branching=params.get("branching", 0.35)
    )
    trajectory = hawkes.simulate(impression, outcome, days=14)
    ids = impression.agent_idx
    segs = hawkes._seg_cache[ids]
    initial = np.bincount(
        segs, weights=outcome.click_prob + 0.5 * outcome.engage_prob, minlength=N_SEG
    )
    overlap = len(np.intersect1d(ids, full.agent_idx))
    target = (
        (np.isin(pop.age_idx[ids], spec["audience"]["age_buckets"]))
        | (pop.gender_idx[ids] == spec["audience"]["gender"])
        | np.isin(pop.city_idx[ids], spec["audience"]["city_tiers"])
    )
    total = float(trajectory.total_curve.sum() * weight)
    row = {
        "seed": seed,
        "sample_reach": len(ids),
        "budget_cny": config["budget_cny"],
        "mean_content_match": float(impression.score_breakdown["content"].mean()),
        "mean_engage_prob": float(outcome.engage_prob.mean()),
        "initial_response_per_person": float(initial.sum() / len(ids)),
        "target_audience_share": float(target.mean()),
        "selected_jaccard_vs_full": overlap / (2 * len(ids) - overlap),
        "M14": total,
        "response_per_represented_reach": total / (len(ids) * weight),
        "response_per_cny": total / config["budget_cny"],
    }
    return row, (impression, outcome, trajectory, initial)


def propagation_comparisons(pop, spec, impression, outcome):
    hawkes = HawkesSimulator(pop)
    structured = hawkes.A.copy()
    uniform = np.repeat(((1 - np.diag(structured)) / (N_SEG - 1))[:, None], N_SEG, axis=1)
    np.fill_diagonal(uniform, np.diag(structured))
    # Match float32 scatter-add used by production, including its accumulation order.
    initial = np.zeros(N_SEG, dtype=np.float32)
    np.add.at(
        initial,
        hawkes._seg_cache[impression.agent_idx],
        outcome.click_prob + 0.5 * outcome.engage_prob,
    )
    schedule = np.exp(-0.4 * np.arange(14))
    schedule /= schedule.sum()
    paid = initial[:, None] * schedule[None, :]
    targets = np.array(
        [
            (
                g // 10 in spec["audience"]["age_buckets"]
                or (g // 5) % 2 == spec["audience"]["gender"]
                or g % 5 in spec["audience"]["city_tiers"]
            )
            for g in range(N_SEG)
        ]
    )
    rows, arrays = [], []
    reference_share = None
    reference_total = None
    for name, matrix in (
        ("structured", structured),
        ("within_segment", np.eye(N_SEG)),
        ("uniform_cross_group", uniform),
    ):
        hawkes.A = matrix.astype(np.float32)
        traj = hawkes.simulate(impression, outcome, days=14)
        organic = traj.seg_curves.astype(float) - paid
        # Numerical subtraction can produce tiny negatives; retain magnitude in diagnostics.
        negative_min = float(organic.min())
        organic = np.maximum(organic, 0)
        organic_totals = organic.sum(axis=0)
        share = np.divide(
            organic,
            organic_totals[None, :],
            out=np.zeros_like(organic),
            where=organic_totals[None, :] > 0,
        )
        if reference_share is None:
            reference_share = share
            reference_total = float(traj.total_curve.sum())
        total = float(traj.total_curve.sum())
        centroid = np.divide(
            (organic * np.arange(1, 15)).sum(axis=1),
            organic.sum(axis=1),
            out=np.full(N_SEG, np.nan),
            where=organic.sum(axis=1) > 0,
        )
        rows.append(
            {
                "matrix": name,
                "mean_daily_tv_vs_structured": float(
                    np.abs(share - reference_share).sum(axis=0).mean() / 2
                ),
                "target_organic_share": float(organic[targets].sum() / organic.sum()),
                "total_mass_relative_difference": (total - reference_total) / reference_total,
                "negative_organic_roundoff_min": negative_min,
                "row_sum_max_error": float(np.abs(hawkes.A.sum(axis=1) - 1).max()),
                "group_centroid_min": float(np.nanmin(centroid)),
                "group_centroid_max": float(np.nanmax(centroid)),
            }
        )
        arrays.append(np.stack([traj.seg_curves.astype(float), organic, share]))
    return rows, arrays


def population_job(payload):
    spec, pop_seed, seeds, sample_size = payload
    started = time.perf_counter()
    pop = generate_population(N=sample_size, seed=pop_seed)
    wm = PlatformWorldModel(pop)
    configs = configurations(spec)
    rows, group_rows, group_arrays, sensitivity_rows = [], [], [], []
    for seed in seeds:
        for scenario, config in configs.items():
            for variant in VARIANTS:
                row, internals = run_one(spec, config, seed, pop, wm, variant)
                rows.append(
                    {"population_seed": pop_seed, "scenario": scenario, "variant": variant, **row}
                )
                if variant == "full" and scenario in ("s0", "st"):
                    gr, ga = propagation_comparisons(pop, spec, *internals[:2])
                    for item, array in zip(gr, ga, strict=False):
                        group_rows.append(
                            {
                                "population_seed": pop_seed,
                                "scenario": scenario,
                                "seed": seed,
                                **item,
                            }
                        )
                        group_arrays.append(array)
        if pop_seed == 2027:
            for setting, params in SENSITIVITY.items():
                for scenario in ("s0", "sc", "sb", "sk", "scb"):
                    if setting == "default":
                        row = next(
                            x
                            for x in reversed(rows)
                            if x["scenario"] == scenario
                            and x["variant"] == "full"
                            and x["seed"] == seed
                        )
                    else:
                        row, _ = run_one(spec, configs[scenario], seed, pop, wm, params=params)
                    sensitivity_rows.append(
                        {
                            **row,
                            "population_seed": pop_seed,
                            "scenario": scenario,
                            "setting": setting,
                        }
                    )
    return {
        "rows": rows,
        "group_rows": group_rows,
        "group_arrays": group_arrays,
        "sensitivity_rows": sensitivity_rows,
        "population_seed": pop_seed,
        "population_hash": case.population_hash(pop),
        "duration_seconds": time.perf_counter() - started,
    }


def paired_summary(frame):
    rng = np.random.default_rng(20260926)
    rows = []
    metrics = ("M14", "initial_response_per_person", "mean_engage_prob", "response_per_cny")
    for pop_seed, part in frame.groupby("population_seed", sort=True):
        seed_ids = sorted(part.seed.unique())
        indices = rng.integers(0, len(seed_ids), (10000, len(seed_ids)))
        for scenario in part.scenario.unique():
            for variant in ("uniform_exposure", "mean_feature_response"):
                full = (
                    part[(part.scenario == scenario) & (part.variant == "full")]
                    .set_index("seed")
                    .loc[seed_ids]
                )
                other = (
                    part[(part.scenario == scenario) & (part.variant == variant)]
                    .set_index("seed")
                    .loc[seed_ids]
                )
                for metric in metrics:
                    delta = full[metric].to_numpy() - other[metric].to_numpy()
                    draws = delta[indices].mean(axis=1)
                    rows.append(
                        {
                            "population_seed": pop_seed,
                            "scenario": scenario,
                            "contrast": "full-minus-" + variant,
                            "metric": metric,
                            "mean_difference": float(delta.mean()),
                            "percent_of_other_mean": float(
                                100 * delta.mean() / other[metric].mean()
                            ),
                            "ci95_low": float(np.quantile(draws, 0.025)),
                            "ci95_high": float(np.quantile(draws, 0.975)),
                        }
                    )
    return pd.DataFrame(rows)


def summarize(out, results):
    frame = pd.DataFrame([x for r in results for x in r["rows"]])
    groups = pd.DataFrame([x for r in results for x in r["group_rows"]])
    sensitivity = pd.DataFrame([x for r in results for x in r["sensitivity_rows"]])
    frame.to_csv(out / "rollouts.csv", index=False)
    groups.to_csv(out / "propagation_metrics.csv", index=False)
    sensitivity.to_csv(out / "sensitivity_rollouts.csv", index=False)
    arrays = np.stack([x for r in results for x in r["group_arrays"]])
    np.savez_compressed(
        out / "segment_trajectories.npz",
        trajectories=arrays,
        channels=np.array(["total", "organic", "organic_share"]),
        days=np.arange(1, 15),
    )
    means = (
        frame.groupby(["population_seed", "scenario", "variant"])
        .mean(numeric_only=True)
        .reset_index()
    )
    means.to_csv(out / "mechanism_means.csv", index=False)
    paired = paired_summary(frame)
    paired.to_csv(out / "mechanism_paired_contrasts.csv", index=False)
    group_means = (
        groups.groupby(["population_seed", "scenario", "matrix"])
        .mean(numeric_only=True)
        .reset_index()
    )
    group_means.to_csv(out / "propagation_means.csv", index=False)
    sens = sensitivity.groupby(["setting", "scenario"]).mean(numeric_only=True).reset_index()
    baseline = sens[sens.scenario == "s0"].set_index("setting").M14
    sens["M14_ratio_to_s0"] = sens.M14 / sens.setting.map(baseline)
    sens.to_csv(out / "sensitivity_means.csv", index=False)
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "ps.fonttype": 42})
    primary = means[means.population_seed == 2027]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    order = ["sl", "s0", "sc", "sk", "st", "sb", "scb", "stb"]
    for i, variant in enumerate(VARIANTS):
        p = primary[primary.variant == variant].set_index("scenario").loc[order]
        axes[0].plot(
            order, p.initial_response_per_person, "o-", label=variant.replace("_", " "), ms=4
        )
    axes[0].set(ylabel="Initial response mass per reached individual", xlabel="Scenario")
    axes[0].legend(fontsize=8)
    for scenario in ("s0", "st"):
        p = group_means[(group_means.population_seed == 2027) & (group_means.scenario == scenario)]
        p = p.set_index("matrix").loc[["structured", "within_segment", "uniform_cross_group"]]
        axes[1].plot(
            ["Structured", "Within segment", "Uniform cross"],
            p.target_organic_share,
            "o-",
            label=scenario,
        )
    axes[1].set(
        ylabel="Organic response share in original target groups", xlabel="Propagation matrix"
    )
    axes[1].legend()
    for suffix in ("pdf", "png"):
        fig.savefig(out / ("mechanism_comparison." + suffix), dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 3.6), constrained_layout=True)
    for scenario in ("sb", "scb"):
        p = sens[sens.scenario == scenario].set_index("setting").loc[list(SENSITIVITY)]
        ax.plot(list(SENSITIVITY), p.M14_ratio_to_s0, "o-", label=scenario)
    ax.axhline(2, color="gray", ls="--", lw=1)
    ax.set(ylabel="Response mass / baseline response mass")
    ax.tick_params(axis="x", rotation=55)
    ax.legend()
    for suffix in ("pdf", "png"):
        fig.savefig(out / ("parameter_sensitivity." + suffix), dpi=180)
    plt.close(fig)
    return frame, paired, group_means, sens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--sample-size", type=int, default=100000)
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--population-seeds", nargs="+", type=int, default=[2027, 2028, 2029])
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    spec = json.loads(case.DEFAULT_SPEC.read_text())
    source_paths = [
        Path(__file__),
        case.DEFAULT_SPEC,
        ROOT / "backend/scripts/run_oransim_campaign_case_study.py",
        ROOT / "backend/oransim/research/prelaunch/agents/statistical.py",
        ROOT / "backend/oransim/research/prelaunch/world_model/model.py",
        ROOT / "backend/oransim/research/prelaunch/diffusion/hawkes.py",
        ROOT / "backend/oransim/research/prelaunch/data/population.py",
        ROOT / "backend/oransim/research/prelaunch/data/creatives.py",
        ROOT / "backend/oransim/research/prelaunch/data/platforms.py",
    ]
    protocol = {
        "experiment": "OranSim controlled mechanisms and local parameter sensitivity",
        "population_seeds": args.population_seeds,
        "sample_size": args.sample_size,
        "noise_seeds": list(range(args.seeds)),
        "scenarios": configurations(spec),
        "variants": VARIANTS,
        "sensitivity": SENSITIVITY,
        "sensitivity_population": 2027,
        "bootstrap_samples": 10000,
        "paired_interval_unit": "noise seed within each fixed synthetic population",
        "target_definition": "original age OR gender OR city filter, fixed for all scenarios",
        "sensitivity_interpretation": "one-factor local stress tests; ranges are not fitted confidence regions",
        "propagation_interpretation": "fixed initial segment vector; row-normalized matrices preserve total mass",
        "representation": "existing synthetic hashed content/creator and generated population interests",
        "parameters_learned": False,
        "real_campaign_accuracy_measured": False,
        "workers": args.workers,
        "cpu_count": os.cpu_count(),
        "thread_environment": {
            key: os.environ.get(key)
            for key in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            )
        },
        "command": sys.argv,
        "source_sha256": {str(p.relative_to(ROOT)): case.sha256_file(p) for p in source_paths},
    }
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False) + "\n")
    started = time.perf_counter()
    jobs = [
        (spec, seed, list(range(args.seeds)), args.sample_size) for seed in args.population_seeds
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(population_job, jobs))
    frame, paired, group_means, sens = summarize(out, results)
    timing = {
        "wall_seconds": time.perf_counter() - started,
        "population_jobs": [
            {key: r[key] for key in ("population_seed", "population_hash", "duration_seconds")}
            for r in results
        ],
        "mechanism_runs": len(frame),
        "propagation_runs": sum(len(r["group_rows"]) for r in results),
        "sensitivity_records": sum(len(r["sensitivity_rows"]) for r in results),
        "reused_default_sensitivity_records": (
            args.seeds * 5 if 2027 in args.population_seeds else 0
        ),
    }
    (out / "run_summary.json").write_text(json.dumps(timing, indent=2) + "\n")
    print(json.dumps(timing, indent=2), flush=True)


if __name__ == "__main__":
    main()
