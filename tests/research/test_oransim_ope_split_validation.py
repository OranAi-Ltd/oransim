from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "ope_split", ROOT / "backend/scripts/run_oransim_ope_split_validation.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_split_keeps_tied_timestamps_together():
    frame = pd.DataFrame({"time": [1, 1, 2, 2, 2, 3]})
    train, test = MODULE.chronological_split(frame, "time", False)
    assert train.time.max() < test.time.min()
    assert len(train) + len(test) == len(frame)


def test_policy_catalog_and_reward_fit_ignore_future_outcomes():
    catalog = np.arange(11)
    train = pd.DataFrame({"action": np.arange(10), "position": 0, "reward": 1.0})
    policy, top = MODULE.construct_policy(train, catalog)
    model = MODULE.fit_rewards(train, catalog, np.array([0]))
    # The catalog includes a genuinely unobserved action. Its policy support and
    # reward fallback must be determined entirely by pre-evaluation information.
    assert top == list(range(10))
    assert policy[10] == pytest.approx(0.1 / 11)
    assert policy.sum() == pytest.approx(1.0)
    assert model[0, 10] == pytest.approx(1.0)


def test_estimators_match_known_value_and_cluster_bootstrap_units():
    # Uniform logger and target: two repeated-row users have fixed aggregate
    # rewards. This verifies row-weighted estimation when cluster sizes differ.
    test = pd.DataFrame(
        {
            "action": [0, 1, 0],
            "position": [1, 2, 1],
            "propensity": [0.5] * 3,
            "reward": [0.0, 1.0, 1.0],
            "user_id": [1, 1, 2],
        }
    )
    result = MODULE.evaluate(
        test,
        np.array([0, 1]),
        np.array([1, 2]),
        np.array([0.5, 0.5]),
        np.array([[0.2, 0.2], [0.7, 0.7]]),
        100,
        "user_id",
        1000,
        2027,
    )
    for metric in ("ips", "snips", "dr", "switch_dr"):
        assert result["metrics"][metric]["estimate"] == pytest.approx(2 / 3)
    assert result["metrics"]["weight_mean"]["estimate"] == pytest.approx(1)
    assert result["metrics"]["ess"]["estimate"] == pytest.approx(3)
    assert result["metrics"]["snips"]["ci95_low"] == pytest.approx(0.5)
    assert result["metrics"]["snips"]["ci95_high"] == pytest.approx(1)
    assert result["bootstrap"]["clusters"] == 2


def test_model_uses_recorded_position_for_direct_method():
    test = pd.DataFrame(
        {
            "action": [0, 1],
            "position": [1, 2],
            "propensity": [0.5, 0.5],
            "reward": [0.1, 0.8],
            "user_id": [1, 2],
        }
    )
    q = np.array([[0.1, 0.2], [0.7, 0.8]])
    result = MODULE.evaluate(
        test, np.array([0, 1]), np.array([1, 2]), np.array([0.8, 0.2]), q, 5, "user_id", 20, 2027
    )
    assert result["metrics"]["direct_method"]["estimate"] == pytest.approx((0.12 + 0.72) / 2)
    assert result["metrics"]["dr"]["estimate"] == pytest.approx(0.42)


def test_unknown_action_is_rejected_instead_of_changing_catalog():
    frame = pd.DataFrame(
        {"action": [3], "position": [0], "propensity": [0.5], "reward": [1.0], "user_id": [1]}
    )
    with pytest.raises(ValueError, match="outside prespecified catalog"):
        MODULE.evaluate(
            frame,
            np.array([0, 1]),
            np.array([0]),
            np.array([0.5, 0.5]),
            np.zeros((1, 2)),
            5,
            "user_id",
            20,
            1,
        )
