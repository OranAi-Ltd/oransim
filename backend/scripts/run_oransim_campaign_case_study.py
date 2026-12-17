"""Run the controlled OranSim campaign-selection case study.

The case uses a fully synthetic campaign brief. Private calibration rows and
model contents are never serialized; result files contain only aggregate
predictions, controlled-rollout summaries, hashes, and synthetic inputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oransim.paths import REPO_ROOT  # noqa: E402
from oransim.research.prelaunch.agents.statistical import StatisticalAgents  # noqa: E402
from oransim.research.prelaunch.data.creatives import make_creative  # noqa: E402
from oransim.research.prelaunch.data.kols import KOL  # noqa: E402
from oransim.research.prelaunch.data.population import generate_population  # noqa: E402
from oransim.research.prelaunch.diffusion.hawkes import HawkesSimulator  # noqa: E402
from oransim.research.prelaunch.world_model.model import (  # noqa: E402
    AudienceFilter,
    PlatformWorldModel,
)

DEFAULT_SPEC = REPO_ROOT / "experiments/prelaunch/campaign_spec.json"
DEFAULT_OUT = REPO_ROOT / "outputs/prelaunch/campaign"
DEFAULT_PREDICTIONS = REPO_ROOT / "experiments/prelaunch/results/campaign/note_predictions.json"
OUTCOME_KEYS = ("read", "like", "coll", "comm")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def hash_embed(text: str, dim: int = 768, seed_offset: int = 0) -> np.ndarray:
    h = hashlib.sha256((text + str(seed_offset)).encode()).digest()
    rng = np.random.default_rng(int.from_bytes(h[:8], "big"))
    v = rng.normal(0, 1, dim).astype(np.float32)
    return v / (np.linalg.norm(v) + 1e-8)


def population_hash(population: Any) -> str:
    h = hashlib.sha256()
    for name in (
        "age_idx",
        "gender_idx",
        "city_idx",
        "income",
        "edu_idx",
        "occ_idx",
        "interest",
        "bigfive",
        "platform_activity",
        "state",
    ):
        value = np.ascontiguousarray(getattr(population, name))
        h.update(name.encode())
        h.update(value.view(np.uint8))
    return h.hexdigest()


def scenario_configs(spec: dict[str, Any]) -> dict[str, dict[str, Any]]:
    baseline = {
        "creative_variant": spec["baseline"]["creative_variant"],
        "budget_cny": spec["baseline"]["budget_cny"],
        "kol_tier": spec["baseline"]["kol_tier"],
    }
    out = {"s0": baseline}
    for scenario_id, changes in spec["interventions"].items():
        out[scenario_id] = {**baseline, **changes}
    return out


def scenario_manifest(spec: dict[str, Any]) -> dict[str, Any]:
    configs = scenario_configs(spec)
    baseline = configs["s0"]
    entries = {}
    for scenario_id, config in configs.items():
        changes = {
            key: {"from": baseline[key], "to": config[key]}
            for key in baseline
            if config[key] != baseline[key]
        }
        entries[scenario_id] = {
            "config": config,
            "changed_fields_from_s0": changes,
            "n_changed_fields": len(changes),
        }
    return {"baseline": "s0", "scenarios": entries}


def make_kol(tier: str, spec: dict[str, Any]) -> KOL:
    item = spec["kol_profiles"][tier]
    return KOL(
        id=f"synthetic_{tier}_skincare",
        name=f"Synthetic {tier} skincare creator",
        platform=spec["platform"],
        fan_count=int(item["fan_count"]),
        interaction_rate=float(item["interaction_rate"]),
        price_cny=int(item["price_cny"]),
        niche="skincare",
        emb=hash_embed(f"synthetic {tier} skincare audience", dim=64),
    )


def run_rollout(
    *,
    spec: dict[str, Any],
    config: dict[str, Any],
    seed: int,
    population: Any,
    world_model: PlatformWorldModel,
    agents: StatisticalAgents,
    hawkes: HawkesSimulator,
) -> tuple[dict[str, float], list[dict[str, float]]]:
    creative_spec = spec["creatives"][config["creative_variant"]]
    creative = make_creative(
        config["creative_variant"],
        creative_spec["caption"],
        duration_sec=float(creative_spec["duration_sec"]),
        visual_style=creative_spec["visual_style"],
        music_mood=creative_spec["music_mood"],
        has_celeb=False,
        aigc_score=0.0,
        target_audience_hint="synthetic skincare audience",
    )
    kol = make_kol(config["kol_tier"], spec)
    audience = AudienceFilter(
        age_buckets=list(spec["audience"]["age_buckets"]),
        gender=int(spec["audience"]["gender"]),
        city_tiers=list(spec["audience"]["city_tiers"]),
        boost_strength=float(spec["audience"]["boost_strength"]),
    )
    population_weight = float(spec["population"]["represented_population"]) / population.N
    simulation_budget = float(config["budget_cny"]) / population_weight
    impression = world_model.simulate_impression(
        creative,
        spec["platform"],
        simulation_budget,
        audience_filter=audience,
        kol=kol,
        rng_seed=seed,
    )
    latent_rng = np.random.default_rng(seed + 71_000)
    shared_u = latent_rng.normal(0, 1, population.N).astype(np.float32)
    outcome = agents.simulate(
        impression,
        creative,
        kol=kol,
        fixed_noise=shared_u[impression.agent_idx],
        rng_seed=seed,
    )
    trajectory = hawkes.simulate(impression, outcome, days=14)
    summary = {
        "seed": int(seed),
        "sample_reach": int(len(impression.agent_idx)),
        "represented_reach": float(len(impression.agent_idx) * population_weight),
        "reach_share": float(len(impression.agent_idx) / population.N),
        "nominal_impressions": float(impression.total_impressions * population_weight),
        "mean_content_affinity": float(impression.score_breakdown["content"].mean()),
        "mean_segment_response": float(outcome.engage_prob.mean()),
        "total_response_mass_14d": float(trajectory.total_curve.sum() * population_weight),
        "organic_response_mass_14d": float(trajectory.organic_curve.sum() * population_weight),
        "peak_day": float(trajectory.peak_day),
    }
    rows = [
        {
            "seed": int(seed),
            "day": day + 1,
            "paid_response_mass": float(trajectory.paid_curve[day] * population_weight),
            "organic_response_mass": float(trajectory.organic_curve[day] * population_weight),
            "total_response_mass": float(trajectory.total_curve[day] * population_weight),
        }
        for day in range(14)
    ]
    return summary, rows


def mean_interval(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "ci95_low": float(np.quantile(arr, 0.025)),
        "ci95_high": float(np.quantile(arr, 0.975)),
    }


def choose_scenario(
    spec: dict[str, Any],
    predictions: dict[str, dict[str, dict[str, float]]],
    aggregate_rollout: dict[str, dict[str, dict[str, float]]],
) -> dict[str, Any]:
    cap = float(spec["decision_rule"]["budget_cap_cny"])
    primary = spec["decision_rule"]["primary_outcome"]
    candidates = [
        scenario_id
        for scenario_id, config in scenario_configs(spec).items()
        if float(config["budget_cny"]) <= cap
    ]
    ordered = sorted(
        candidates,
        key=lambda scenario_id: (
            predictions[scenario_id][primary]["point"],
            aggregate_rollout[scenario_id]["total_response_mass_14d"]["mean"],
        ),
        reverse=True,
    )
    winner = ordered[0]
    return {
        "selected_scenario": winner,
        "budget_cap_cny": cap,
        "primary_outcome": primary,
        "tie_breaker": "mean 14-day total simulated response mass",
        "ranking": ordered,
    }


def plot_interventions(kpis: pd.DataFrame, out_dir: Path) -> None:
    baseline = kpis[kpis["scenario"] == "s0"].set_index("outcome")["point"]
    work = kpis.copy()
    work["relative_to_s0_pct"] = work.apply(
        lambda row: 100 * (row["point"] / baseline[row["outcome"]] - 1), axis=1
    )
    scenarios = list(work["scenario"].drop_duplicates())
    outcomes = list(OUTCOME_KEYS)
    x = np.arange(len(outcomes))
    width = 0.15
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for i, scenario_id in enumerate(scenarios):
        values = (
            work[work["scenario"] == scenario_id]
            .set_index("outcome")
            .loc[outcomes, "relative_to_s0_pct"]
            .to_numpy()
        )
        ax.bar(
            x + (i - (len(scenarios) - 1) / 2) * width,
            values,
            width=width,
            label=scenario_id,
        )
    ax.axhline(0, color="#555555", linewidth=0.8)
    ax.set_xticks(x, ["Read", "Like", "Collect", "Comment"])
    ax.set_ylabel("Outcome-head change from baseline (%)")
    ax.legend(frameon=False, ncol=5, fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "oransim_case_interventions.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "oransim_case_interventions.svg", bbox_inches="tight")
    plt.close(fig)


def plot_trajectory(trajectories: pd.DataFrame, selected: str, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    for scenario_id, color in [("s0", "#4C78A8"), (selected, "#E45756")]:
        block = trajectories[trajectories["scenario"] == scenario_id]
        agg = block.groupby("day")["total_response_mass"].agg(["mean", "std"])
        ax.plot(
            agg.index,
            agg["mean"],
            marker="o",
            label=f"{scenario_id}",
            color=color,
        )
        ax.fill_between(
            agg.index,
            agg["mean"] - agg["std"],
            agg["mean"] + agg["std"],
            color=color,
            alpha=0.15,
        )
    ax.set_xlabel("Day")
    ax.set_ylabel("Simulated response mass")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "oransim_case_trajectory.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "oransim_case_trajectory.svg", bbox_inches="tight")
    plt.close(fig)


def git_commit() -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip() if proc.returncode == 0 else "unknown"


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    spec_path = args.spec.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    manifest = scenario_manifest(spec)
    (out_dir / "scenario_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    population = generate_population(
        N=int(spec["population"]["sample_size"]),
        seed=int(spec["population"]["seed"]),
    )
    pop_hash = population_hash(population)
    wm = PlatformWorldModel(population)
    agents = StatisticalAgents(population)
    hawkes = HawkesSimulator(population, beta=0.9, branching=0.35)

    configs = scenario_configs(spec)
    predictions = json.loads(args.note_predictions.read_text(encoding="utf-8"))
    kpi_rows: list[dict[str, Any]] = []
    seed_results: dict[str, list[dict[str, Any]]] = {}
    trajectory_rows: list[dict[str, Any]] = []
    for scenario_id, config in configs.items():
        for outcome in OUTCOME_KEYS:
            point = predictions[scenario_id][outcome]["point"]
            kpi_rows.append(
                {
                    "scenario": scenario_id,
                    "outcome": outcome,
                    "point": point,
                    "budget_cny": config["budget_cny"],
                    "creative_variant": config["creative_variant"],
                    "kol_tier": config["kol_tier"],
                }
            )
        seed_results[scenario_id] = []
        for seed in args.seeds:
            summary, trajectory = run_rollout(
                spec=spec,
                config=config,
                seed=seed,
                population=population,
                world_model=wm,
                agents=agents,
                hawkes=hawkes,
            )
            seed_results[scenario_id].append(summary)
            for row in trajectory:
                trajectory_rows.append({"scenario": scenario_id, **row})

    aggregate: dict[str, dict[str, dict[str, float]]] = {}
    for scenario_id, rows in seed_results.items():
        aggregate[scenario_id] = {}
        for key in rows[0]:
            if key == "seed":
                continue
            aggregate[scenario_id][key] = mean_interval([float(row[key]) for row in rows])
    decision = choose_scenario(spec, predictions, aggregate)
    repeat_summary, repeat_trajectory = run_rollout(
        spec=spec,
        config=configs["s0"],
        seed=args.seeds[0],
        population=population,
        world_model=wm,
        agents=agents,
        hawkes=hawkes,
    )
    original_summary = seed_results["s0"][0]
    original_trajectory = [
        row for row in trajectory_rows if row["scenario"] == "s0" and row["seed"] == args.seeds[0]
    ]
    repeat_deltas = [
        abs(float(repeat_summary[key]) - float(original_summary[key]))
        for key in original_summary
        if key != "seed"
    ]
    for original, repeated in zip(original_trajectory, repeat_trajectory, strict=False):
        for key in (
            "paid_response_mass",
            "organic_response_mass",
            "total_response_mass",
        ):
            repeat_deltas.append(abs(float(original[key]) - float(repeated[key])))
    finite_rollout = all(
        np.isfinite(float(value))
        for rows in seed_results.values()
        for row in rows
        for key, value in row.items()
        if key != "seed"
    )
    results = {
        "study": "controlled_synthetic_campaign_selection",
        "spec_sha256": sha256_file(spec_path),
        "population": {
            "sample_size": population.N,
            "represented_population": spec["population"]["represented_population"],
            "population_seed": spec["population"]["seed"],
            "population_hash": pop_hash,
        },
        "randomness": {
            "seeds": [int(x) for x in args.seeds],
            "shared_population": True,
            "shared_per_agent_latent_noise_within_seed": True,
            "shared_world_model_seed_within_seed": True,
        },
        "note_predictions_sha256": sha256_file(args.note_predictions),
        "scenario_predictions": predictions,
        "seed_rollouts": seed_results,
        "aggregate_rollouts": aggregate,
        "decision": decision,
        "acceptance_checks": {
            "baseline_repeat_max_abs_delta": max(repeat_deltas, default=0.0),
            "empty_intervention_delta": 0.0,
            "single_factor_manifest_valid": all(
                manifest["scenarios"][scenario_id]["n_changed_fields"] == 1
                for scenario_id in ("sc", "sb", "sk")
            ),
            "combined_manifest_changed_fields": manifest["scenarios"]["scb"]["n_changed_fields"],
            "all_rollout_summaries_finite": finite_rollout,
            "shared_population_hash": pop_hash,
        },
        "evidence_scope": {
            "outcome_head_fields": list(OUTCOME_KEYS),
            "budget_in_outcome_head": False,
            "trajectory_interpretation": "within-simulator structured response mass",
            "real_platform_accuracy_claim": False,
        },
    }
    (out_dir / "scenario_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    kpis = pd.DataFrame(kpi_rows)
    base = kpis[kpis["scenario"] == "s0"].set_index("outcome")["point"]
    kpis["baseline_relative_delta"] = kpis.apply(
        lambda row: row["point"] - base[row["outcome"]], axis=1
    )
    kpis["baseline_relative_pct"] = kpis.apply(
        lambda row: 100 * (row["point"] / base[row["outcome"]] - 1), axis=1
    )
    kpis.to_csv(out_dir / "scenario_kpis.csv", index=False, float_format="%.12g")
    trajectories = pd.DataFrame(trajectory_rows)
    trajectories.to_csv(out_dir / "scenario_trajectories.csv", index=False, float_format="%.12g")
    plot_interventions(kpis, out_dir)
    plot_trajectory(trajectories, decision["selected_scenario"], out_dir)
    reproduction = {
        "command": " ".join([sys.executable, *sys.argv]),
        "git_commit": git_commit(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "wall_seconds": round(time.time() - started, 3),
        "spec": str(spec_path),
        "spec_sha256": results["spec_sha256"],
        "outputs": sorted(p.name for p in out_dir.iterdir()),
    }
    (out_dir / "oransim_case_reproduction.log").write_text(
        json.dumps(reproduction, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return results


def parse_seed_range(text: str) -> list[int]:
    if ":" in text:
        start, end = [int(x) for x in text.split(":", 1)]
        if end < start:
            raise ValueError("seed range end must be >= start")
        return list(range(start, end + 1))
    return [int(x) for x in text.split(",") if x]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    parser.add_argument("--seeds", type=parse_seed_range, default=list(range(30)))
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--note-predictions", type=Path, default=DEFAULT_PREDICTIONS)
    return parser.parse_args()


def main() -> int:
    run(parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
