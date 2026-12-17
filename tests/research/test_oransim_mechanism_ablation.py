"""Scientific controls for the offline OranSim mechanism experiments."""

from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "backend/scripts/run_oransim_mechanism_ablation.py"
SPEC = importlib.util.spec_from_file_location("oransim_mechanism_ablation_tested", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


@pytest.fixture
def campaign():
    return json.loads(MODULE.case.DEFAULT_SPEC.read_text())


@pytest.fixture
def population():
    return MODULE.generate_population(N=1200, seed=2027)


@pytest.mark.parametrize("scenario", ["s0", "sc", "sb", "sk", "scb"])
def test_full_matches_existing_campaign_rollout(campaign, population, scenario):
    """The new experiment's control remains the actual evaluated simulator."""
    wm = MODULE.PlatformWorldModel(population)
    config = MODULE.configurations(campaign)[scenario]
    original, original_daily = MODULE.case.run_rollout(
        spec=campaign,
        config=config,
        seed=7,
        population=population,
        world_model=wm,
        agents=MODULE.StatisticalAgents(population),
        hawkes=MODULE.HawkesSimulator(population),
    )
    actual, (_, outcome, trajectory, _) = MODULE.run_one(campaign, config, 7, population, wm)
    assert actual["sample_reach"] == original["sample_reach"]
    assert actual["M14"] == original["total_response_mass_14d"]
    assert actual["mean_engage_prob"] == original["mean_segment_response"]
    population_weight = campaign["population"]["represented_population"] / population.N
    np.testing.assert_allclose(
        trajectory.total_curve.astype(float) * population_weight,
        [day["total_response_mass"] for day in original_daily],
        rtol=1e-7,
    )
    noise = np.random.default_rng(71007).normal(0, 1, population.N).astype(np.float32)
    np.testing.assert_array_equal(outcome.u_noise, noise[outcome.agent_idx])


def test_uniform_preserves_person_features_and_nested_budget_sets(
    campaign, population, monkeypatch
):
    wm = MODULE.PlatformWorldModel(population)
    configs = MODULE.configurations(campaign)
    original_simulate = wm.simulate_impression

    def scrambled_impression(*args, **kwargs):
        result = original_simulate(*args, **kwargs)
        order = np.arange(len(result.agent_idx) - 1, -1, -1)
        return replace(
            result,
            agent_idx=result.agent_idx[order],
            weight=result.weight[order],
            score_breakdown={k: v[order] for k, v in result.score_breakdown.items()},
        )

    # Force the all-population response into a non-ID order to expose alignment errors.
    monkeypatch.setattr(wm, "simulate_impression", scrambled_impression)
    chosen = []
    for scenario in ("sl", "s0", "sb"):
        config = configs[scenario]
        creative = MODULE.creative_for(campaign, config)
        kol = MODULE.case.make_kol(config["kol_tier"], campaign)
        _, (impression, _, _, _) = MODULE.run_one(
            campaign, config, 7, population, wm, "uniform_exposure"
        )
        ids = impression.agent_idx
        chosen.append(ids)
        np.testing.assert_allclose(
            impression.score_breakdown["content"],
            (population.interest[ids] @ creative.content_emb + 1) / 2,
            rtol=2e-6,
        )
        platform_column = wm.platform_idx[campaign["platform"]]
        np.testing.assert_array_equal(
            impression.score_breakdown["platform_activity"],
            population.platform_activity[ids, platform_column],
        )
        target = (
            np.isin(population.age_idx[ids], campaign["audience"]["age_buckets"])
            | (population.gender_idx[ids] == campaign["audience"]["gender"])
            | np.isin(population.city_idx[ids], campaign["audience"]["city_tiers"])
        )
        boost = campaign["audience"]["boost_strength"]
        np.testing.assert_array_equal(
            impression.score_breakdown["audience_filter"], np.where(target, boost, 1 / boost)
        )
        from oransim.research.prelaunch.data.fan_profile import fan_weight_vector

        expected_kol = 1 + 0.5 * np.clip(population.interest[ids] @ kol.emb, 0, 1)
        expected_kol *= fan_weight_vector(population, kol.niche)[ids]
        np.testing.assert_allclose(impression.score_breakdown["kol_boost"], expected_kol, rtol=2e-6)
    np.testing.assert_array_equal(chosen[0], chosen[1][: len(chosen[0])])
    np.testing.assert_array_equal(chosen[1], chosen[2][: len(chosen[1])])
    assert MODULE.audience_for(campaign, configs["st"]) is None
    np.testing.assert_array_equal(wm._audience_score(None), np.ones(population.N))


def test_mean_response_averages_engineered_features_and_keeps_noise(campaign):
    pop = MODULE.generate_population(N=8, seed=42)
    ids = np.array([7, 2, 6, 1])
    pop.state[ids, 0] = np.array([-2.0, -0.4, 0.6, 3.0])
    features = {
        "content": np.array([0.2, 0.4, 0.8, 0.6], dtype=np.float32),
        "platform_activity": np.array([0.1, 0.7, 0.2, 0.9], dtype=np.float32),
        "audience_filter": np.array([0.5, 2.0, 2.0, 0.5], dtype=np.float32),
        "kol_boost": np.array([1.0, 1.2, 1.3, 1.1], dtype=np.float32),
    }
    impression = MODULE.ImpressionResult(ids, np.ones(4), 4.0, "xhs", features)
    config = MODULE.configurations(campaign)["s0"]
    creative = MODULE.creative_for(campaign, config)
    kol = MODULE.case.make_kol(config["kol_tier"], campaign)
    noise = np.linspace(-1, 1, pop.N).astype(np.float32)
    old_state, old_bigfive = pop.state.copy(), pop.bigfive.copy()
    transformed_fatigue = np.clip(np.abs(pop.state[ids, 0]), 0, 1).mean()
    assert transformed_fatigue != np.clip(np.abs(pop.state[ids, 0].mean()), 0, 1)
    openness = pop.bigfive[ids, 0].mean()
    neuroticism = pop.bigfive[ids, 4].mean()
    means = [
        features[key].mean()
        for key in ("content", "platform_activity", "audience_filter", "kol_boost")
    ]
    click_features = np.array([*means, transformed_fatigue, openness, 0.0])
    engage_features = np.array([*means, neuroticism, openness])

    def sigmoid(x):
        return 1 / (1 + np.exp(-x))

    expected_click = sigmoid(
        click_features @ MODULE.StatisticalAgents.W_CLICK - 1.2 + 0.7 * noise[ids]
    )
    expected_engage = expected_click * sigmoid(
        engage_features @ MODULE.StatisticalAgents.W_ENGAGE - 1.5 + 0.5 * noise[ids]
    )
    outcome = MODULE.mean_feature_outcome(pop, impression, creative, kol, noise, seed=4)
    np.testing.assert_allclose(outcome.click_prob, expected_click, rtol=2e-6)
    np.testing.assert_allclose(outcome.engage_prob, expected_engage, rtol=2e-6)
    np.testing.assert_array_equal(outcome.agent_idx, ids)
    np.testing.assert_array_equal(outcome.u_noise, noise[ids])
    np.testing.assert_array_equal(pop.state, old_state)
    np.testing.assert_array_equal(pop.bigfive, old_bigfive)


@pytest.mark.parametrize("scenario", ["s0", "st"])
def test_propagation_conserves_total_and_recovers_organic(campaign, population, scenario):
    wm = MODULE.PlatformWorldModel(population)
    _, (impression, outcome, production, _) = MODULE.run_one(
        campaign, MODULE.configurations(campaign)[scenario], 7, population, wm
    )
    rows, arrays = MODULE.propagation_comparisons(population, campaign, impression, outcome)
    for row, channels in zip(rows, arrays, strict=False):
        assert row["row_sum_max_error"] <= 4 * np.finfo(np.float32).eps
        assert abs(row["total_mass_relative_difference"]) < 2e-6
        np.testing.assert_allclose(channels[0].sum(axis=0), production.total_curve, rtol=2e-6)
        np.testing.assert_allclose(channels[1].sum(axis=0), production.organic_curve, rtol=2e-6)
        np.testing.assert_allclose(channels[2].sum(axis=0), np.ones(14), rtol=2e-6)
    # With identity influence and a common schedule every group's organic share
    # stays equal to its initial-response share at every day.
    hawkes = MODULE.HawkesSimulator(population)
    initial = np.zeros(MODULE.N_SEG, dtype=np.float32)
    np.add.at(
        initial,
        hawkes._seg_cache[impression.agent_idx],
        outcome.click_prob + 0.5 * outcome.engage_prob,
    )
    expected = np.repeat((initial.astype(float) / initial.sum())[:, None], 14, axis=1)
    np.testing.assert_allclose(arrays[1][2], expected, rtol=2e-5, atol=2e-8)
