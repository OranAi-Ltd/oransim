"""Compare analytic aggregate baselines and retain synthetic segment summaries."""

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import run_oransim_mechanism_ablation as mech
from oransim.research.prelaunch.data.platforms import PLATFORMS
from oransim.research.prelaunch.data.population import PLATFORM_NAMES
from run_oransim_campaign_case_study import DEFAULT_PREDICTIONS, sha256_file
from run_oransim_campaign_case_study import DEFAULT_SPEC as SPEC

ROOT = Path(__file__).resolve().parents[2]
FROZEN = ROOT / "experiments/prelaunch/results/mechanisms"
SCENARIOS = ("s0", "sc", "sb", "sk", "scb")


def analytic_response():
    dt, r, beta, L = 0.25, 0.35, 0.9, 56
    g = np.exp(-beta * dt) + r * dt
    days = np.exp(-0.4 * np.arange(14))
    q = np.repeat(days / days.sum() / 4, 4)
    factor = np.sum(q * (1 + r * dt * (1 - g ** np.arange(L - 1, -1, -1)) / (1 - g)))
    # Closed-form convolution, independent of the 60 x 60 influence matrix.
    delay = np.arange(L)[:, None] - np.arange(L)[None, :]
    kernel = np.where(delay > 0, r * dt * g ** np.maximum(delay - 1, 0), 0.0) + np.eye(L)
    daily = (kernel @ q).reshape(14, 4).sum(axis=1)
    np.testing.assert_allclose(daily.sum(), factor, rtol=1e-13)
    return float(factor), daily / factor


def marginals(pop, weights):
    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()
    age6 = np.bincount(pop.age_idx, weights=weights, minlength=6)
    return {
        "gender": np.bincount(pop.gender_idx, weights=weights, minlength=2),
        "age6": age6,
        "age4": np.r_[age6[:3], age6[3:].sum()],
        "city": np.bincount(pop.city_idx, weights=weights, minlength=5),
    }


def platform_weights(pop):
    cfg = PLATFORMS["xhs"]
    skew = np.ones(pop.N, dtype=np.float32)
    for key, mask in [
        ("female_boost", pop.gender_idx == 0),
        ("male_boost", pop.gender_idx == 1),
        ("tier1_boost", pop.city_idx <= 1),
        ("tier3_boost", pop.city_idx >= 2),
        ("young_boost", pop.age_idx <= 2),
        ("senior_boost", pop.age_idx >= 4),
    ]:
        skew *= np.where(mask, cfg.audience_skew[key], 1.0).astype(np.float32)
    return (pop.platform_activity[:, PLATFORM_NAMES.index("xhs")] * skew).astype(float)


def ranking(values):
    ordered = sorted(values, key=lambda s: -values[s])
    groups = []
    for s in ordered:
        if groups and np.isclose(values[s], values[groups[-1][0]], rtol=1e-10, atol=1e-10):
            groups[-1].append(s)
        else:
            groups.append([s])
    return ">".join("=".join(sorted(g)) for g in groups)


def main():
    started = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mechanisms", type=Path, default=FROZEN)
    parser.add_argument(
        "--out-dir", type=Path, default=ROOT / "outputs/prelaunch/simulator-baselines"
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    spec = json.loads(SPEC.read_text())
    configs = mech.configurations(spec)
    old = pd.read_csv(args.mechanisms / "rollouts.csv")
    old = old[(old.variant == "full") & old.scenario.isin(SCENARIOS)].copy()
    assert len(old) == 450 and not old.duplicated(["population_seed", "scenario", "seed"]).any()
    lookup = old.set_index(["population_seed", "scenario", "seed"])
    trajectory_lookup = pd.read_csv(args.mechanisms / "propagation_metrics.csv")
    old_trajectories = np.load(args.mechanisms / "segment_trajectories.npz")["trajectories"]
    hashes = {
        v["population_seed"]: v["population_hash"]
        for v in json.loads((args.mechanisms / "run_summary.json").read_text())["population_jobs"]
    }
    factor, analytic_daily = analytic_response()
    rows, distribution_rows, daily_rows, timing_rows, tv_rows, marginal_rows = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    check_errors = []
    for ps in [2027, 2028, 2029]:
        pop = mech.generate_population(N=100000, seed=ps)
        assert mech.case.population_hash(pop) == hashes[ps], "population drift"
        wm = mech.PlatformWorldModel(pop)
        agents = mech.StatisticalAgents(pop)
        hawkes = mech.HawkesSimulator(pop)
        all_share = np.bincount(hawkes._seg_cache, minlength=60) / pop.N
        view_values = {
            "a_full": marginals(pop, np.ones(pop.N)),
            "b_xhs_weighted": marginals(pop, platform_weights(pop)),
        }
        s0_views = []
        sums = {
            s: {
                "selected": np.zeros(60),
                "cumulative": np.zeros(60),
                "daily": np.zeros((60, 14)),
                "daily_mass": np.zeros((60, 14)),
            }
            for s in SCENARIOS
        }
        base = lookup.loc[(ps, "s0")].M14.mean()
        for seed in range(30):
            noise = np.random.default_rng(seed + 71000).normal(0, 1, pop.N).astype(np.float32)
            all_means = {}
            for s in SCENARIOS:
                config = configs[s]
                creative = mech.creative_for(spec, config)
                kol = mech.case.make_kol(config["kol_tier"], spec)
                audience = mech.audience_for(spec, config)
                impression = wm.simulate_impression(
                    creative,
                    "xhs",
                    config["budget_cny"] / 20,
                    audience_filter=audience,
                    kol=kol,
                    rng_seed=seed,
                )
                idx = impression.agent_idx
                outcome = agents.simulate(
                    impression, creative, kol=kol, fixed_noise=noise[idx], rng_seed=seed
                )
                initial = (outcome.click_prob + 0.5 * outcome.engage_prob).astype(float).sum()
                ref = lookup.loc[(ps, s, seed)]
                np.testing.assert_allclose(
                    initial, len(idx) * ref.initial_response_per_person, rtol=1e-5
                )
                if s == "s0":
                    mask = (
                        (trajectory_lookup.population_seed == ps)
                        & (trajectory_lookup.scenario == s)
                        & (trajectory_lookup.seed == seed)
                        & (trajectory_lookup.matrix == "structured")
                    )
                    row_id = trajectory_lookup.index[mask]
                    assert len(row_id) == 1
                    curves = old_trajectories[row_id[0], 0].astype(float)
                    w = np.zeros(pop.N)
                    w[idx] = 1
                    s0_views.append(marginals(pop, w))
                else:
                    curves = hawkes.simulate(impression, outcome, days=14).seg_curves.astype(float)
                reproduced = curves.sum() * 20
                check_errors.append(abs(reproduced - ref.M14) / ref.M14)
                np.testing.assert_allclose(reproduced, ref.M14, rtol=1e-5)
                key = (config["creative_variant"], config["kol_tier"])
                if key not in all_means:
                    # Full population selection supplies the exact production features.
                    # Order is immaterial because noise is indexed by individual ID.
                    ai = wm.simulate_impression(
                        creative,
                        "xhs",
                        (pop.N + 1) * 48 / 1000,
                        audience_filter=audience,
                        kol=kol,
                        rng_seed=seed,
                    )
                    ao = agents.simulate(
                        ai, creative, kol=kol, fixed_noise=noise[ai.agent_idx], rng_seed=seed
                    )
                    assert len(ai.agent_idx) == pop.N
                    all_means[key] = float(
                        (ao.click_prob + 0.5 * ao.engage_prob).astype(float).mean()
                    )
                predictions = {
                    "R0": base * len(idx) / lookup.loc[(ps, "s0", seed)].sample_reach,
                    "R1": 20 * len(idx) * ref.initial_response_per_person * factor,
                    "R2": 20 * len(idx) * all_means[key] * factor,
                }
                rows.append(
                    {
                        "population_seed": ps,
                        "scenario": s,
                        "seed": seed,
                        "K": len(idx),
                        "budget_cny": config["budget_cny"],
                        "full_M14": ref.M14,
                        **predictions,
                        "selected_initial_mean": ref.initial_response_per_person,
                        "all_initial_mean": all_means[key],
                    }
                )
                selected = np.bincount(hawkes._seg_cache[idx], minlength=60) / len(idx)
                cumulative = curves.sum(axis=1) / curves.sum()
                daily = curves / curves.sum(axis=0, keepdims=True)
                day_share = curves.sum(axis=0) / curves.sum()
                for name, p in [
                    ("selected", selected),
                    ("population", all_share),
                    ("cumulative", cumulative),
                ]:
                    tv = abs(daily - p[:, None]).sum(axis=0) / 2
                    for d, v in enumerate(tv):
                        tv_rows.append(
                            {
                                "population_seed": ps,
                                "scenario": s,
                                "seed": seed,
                                "day": d + 1,
                                "reference": name,
                                "tv": v,
                            }
                        )
                timing_rows.append(
                    {
                        "population_seed": ps,
                        "scenario": s,
                        "seed": seed,
                        "centroid_day": float(day_share @ np.arange(1, 15)),
                        "first_two_days_share": float(day_share[:2].sum()),
                        "selected_vs_cumulative_tv": float(abs(selected - cumulative).sum() / 2),
                        "population_vs_cumulative_tv": float(abs(all_share - cumulative).sum() / 2),
                        "selected_vs_population_tv": float(abs(selected - all_share).sum() / 2),
                        "daily_shape_max_abs_vs_analytic": float(
                            abs(day_share - analytic_daily).max()
                        ),
                    }
                )
                for name, val in [
                    ("selected", selected),
                    ("cumulative", cumulative),
                    ("daily", daily),
                    ("daily_mass", curves * 20),
                ]:
                    sums[s][name] += val / 30
        view_values["c_s0_selected"] = {
            dim: np.mean([v[dim] for v in s0_views], axis=0) for dim in s0_views[0]
        }
        for view, dims in view_values.items():
            for dim, vals in dims.items():
                assert np.isclose(vals.sum(), 1.0)
                for i, v in enumerate(vals):
                    marginal_rows.append(
                        {
                            "population_seed": ps,
                            "view": view,
                            "dimension": dim,
                            "category": i,
                            "share": v,
                        }
                    )
        for s, data in sums.items():
            for seg in range(60):
                distribution_rows.append(
                    {
                        "population_seed": ps,
                        "scenario": s,
                        "segment": seg,
                        "population_share": all_share[seg],
                        "selected_share": data["selected"][seg],
                        "cumulative_response_share": data["cumulative"][seg],
                    }
                )
                for d in range(14):
                    daily_rows.append(
                        {
                            "population_seed": ps,
                            "scenario": s,
                            "segment": seg,
                            "day": d + 1,
                            "mean_response_share": data["daily"][seg, d],
                            "mean_response_mass": data["daily_mass"][seg, d],
                        }
                    )
        print(
            json.dumps(
                {
                    "population_seed": ps,
                    "completed_seeds": 30,
                    "elapsed_s": time.perf_counter() - t0,
                }
            ),
            flush=True,
        )
    save_results(
        args.out_dir,
        rows,
        distribution_rows,
        daily_rows,
        timing_rows,
        tv_rows,
        marginal_rows,
        factor,
        analytic_daily,
        check_errors,
        started,
        t0,
    )


def save_results(
    out,
    rows,
    distribution_rows,
    daily_rows,
    timing_rows,
    tv_rows,
    marginal_rows,
    factor,
    analytic_daily,
    check_errors,
    started,
    t0,
):
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "simulator_per_seed.csv", index=False)
    means = (
        frame.groupby(["population_seed", "scenario"], sort=False)
        .mean(numeric_only=True)
        .reset_index()
    )
    errors = []
    for _, r in means.iterrows():
        for model in ["R0", "R1", "R2"]:
            e = (r[model] - r.full_M14) / r.full_M14
            errors.append(
                {
                    "population_seed": int(r.population_seed),
                    "scenario": r.scenario,
                    "model": model,
                    "full_M14": r.full_M14,
                    "predicted_M14": r[model],
                    "relative_error": e,
                    "absolute_relative_error": abs(e),
                    "K": int(r.K),
                    "budget_cny": int(r.budget_cny),
                }
            )
    pd.DataFrame(errors).to_csv(out / "baseline_errors.csv", index=False)
    ranks = []
    predictions = json.loads(DEFAULT_PREDICTIONS.read_text())
    choices = []
    for ps, part in means.groupby("population_seed"):
        tab = part.set_index("scenario")
        for objective in ["M14", "M14_per_cny"]:
            values = {
                model: {
                    s: float(
                        tab.loc[s, model]
                        / (tab.loc[s, "budget_cny"] if objective == "M14_per_cny" else 1)
                    )
                    for s in SCENARIOS
                }
                for model in ["full_M14", "R0", "R1", "R2"]
            }
            truth = ranking(values["full_M14"])
            for model, v in values.items():
                result = ranking(v)
                ranks.append(
                    {
                        "population_seed": int(ps),
                        "objective": objective,
                        "model": model,
                        "ranking": result,
                        "top_tie_set": result.split(">")[0],
                        "same_full_ranking": result == truth,
                        "same_top_set": result.split(">")[0] == truth.split(">")[0],
                    }
                )
        only = sorted(
            SCENARIOS, key=lambda s: (-predictions[s]["coll"]["point"], -tab.loc[s, "budget_cny"])
        )
        paper = sorted(
            SCENARIOS, key=lambda s: (-predictions[s]["coll"]["point"], -tab.loc[s, "full_M14"])
        )
        choices.append(
            {
                "population_seed": int(ps),
                "prediction_budget_ranking": ">".join(only),
                "paper_ranking": ">".join(paper),
                "same_ranking": only == paper,
                "prediction_budget_selected": only[0],
                "paper_selected": paper[0],
            }
        )
    pd.DataFrame(ranks).to_csv(out / "rankings.csv", index=False)
    pd.DataFrame(choices).to_csv(out / "collection_choices.csv", index=False)
    pd.DataFrame(
        [
            {
                "scenario": s,
                "predicted_collects": predictions[s]["coll"]["point"],
                "budget_cny": int(means[means.scenario == s].iloc[0].budget_cny),
            }
            for s in SCENARIOS
        ]
    ).to_csv(out / "collection_predictions.csv", index=False)
    pd.DataFrame(distribution_rows).to_csv(out / "segment_distributions.csv", index=False)
    pd.DataFrame(daily_rows).to_csv(out / "segment_daily_means.csv", index=False)
    pd.DataFrame(timing_rows).to_csv(out / "timing_per_seed.csv", index=False)
    pd.DataFrame(timing_rows).groupby(["population_seed", "scenario"]).mean(numeric_only=True).drop(
        columns="seed"
    ).reset_index().to_csv(out / "timing_summary.csv", index=False)
    tv = pd.DataFrame(tv_rows)
    tv.groupby(["population_seed", "scenario", "reference", "day"]).tv.mean().reset_index().to_csv(
        out / "segment_daily_tv.csv", index=False
    )
    tv.groupby(["population_seed", "scenario", "reference"]).tv.agg(
        ["mean", "min", "max"]
    ).reset_index().to_csv(out / "segment_tv_summary.csv", index=False)
    pd.DataFrame(marginal_rows).to_csv(out / "synthetic_marginals.csv", index=False)
    summary = {
        "started_at_utc": started,
        "ended_at_utc": datetime.now(timezone.utc).isoformat(),
        "wall_seconds": time.perf_counter() - t0,
        "source_records_reused": 450,
        "s0_segment_trajectories_reused": 90,
        "missing_segment_trajectories_recomputed": 360,
        "population_count": 3,
        "seeds_per_population": 30,
        "analytic_factor": factor,
        "analytic_day_shares": analytic_daily.tolist(),
        "max_relative_reproduced_total_difference": max(check_errors),
        "max_daily_shape_difference": float(
            pd.DataFrame(timing_rows).daily_shape_max_abs_vs_analytic.max()
        ),
        "source_sha256": sha256_file(Path(__file__)),
    }
    (out / "simulator_run.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
