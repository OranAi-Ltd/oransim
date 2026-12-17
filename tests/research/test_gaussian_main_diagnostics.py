"""Behavior identity and measurement isolation checks for main experiments."""

import sys
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend/scripts/dgd"))
from main_experiments import diagnostics as d


@dataclass
class Data:
    key: str
    raw: dict
    split: dict
    config: object
    base_log_intensity: np.ndarray
    reference_rates: np.ndarray


def fixture(key):
    h, start = (7, 5) if key.startswith("kuairand/") else (3, 8)
    config = d.MarketConfig(2, 1, start + h, heads=tuple(f"b{i}" for i in range(h)))
    batch = d.MarketBatch.create(
        [0, 1], [0, 0], np.arange(2 * (start + h)).reshape(2, -1), [30.0, 40.0]
    )
    day = d.MarketDay(
        "2026-01-01",
        batch,
        torch.arange(2 * 2**h, dtype=d.DTYPE).reshape(2, -1),
        batch,
        torch.tensor([[i % 2 for i in range(h)], [(i + 1) % 2 for i in range(h)]], dtype=d.DTYPE),
    )
    raw = {name: [day.to_dict()] for name in ("train", "validation", "test")}
    return Data(
        key,
        raw,
        {name: [d.MarketDay.from_dict(x) for x in rows] for name, rows in raw.items()},
        config,
        np.zeros((1, 2)),
        np.arange(2 * h).reshape(2, h) / (2 * h),
    )


@pytest.mark.parametrize("key", ["kuairand/standard", "retail/2010"])
def test_permutation_identity_and_roundtrip_preserve_behavior_meaning(key):
    data = fixture(key)
    h = len(data.config.heads)
    identity = d.permute_data(data, range(h))
    assert identity.raw == data.raw
    np.testing.assert_array_equal(identity.reference_rates, data.reference_rates)
    order = tuple(np.roll(np.arange(h), 2).tolist())
    permuted = d.permute_data(data, order)
    restored = d.permute_data(permuted, np.argsort(order))
    assert restored.raw == data.raw
    assert restored.config == data.config
    np.testing.assert_array_equal(restored.reference_rates, data.reference_rates)
    assert permuted.config.heads == tuple(data.config.heads[i] for i in order)
    bits = torch.tensor(list(product((0.0, 1.0), repeat=h)), dtype=d.DTYPE)
    original_day, new_day = data.split["train"][0], permuted.split["train"][0]
    torch.testing.assert_close(new_day.patterns.sum(-1), original_day.patterns.sum(-1))
    torch.testing.assert_close(new_day.patterns @ bits, (original_day.patterns @ bits)[:, order])
    torch.testing.assert_close(
        d.restore_joint_order(new_day.patterns, order), original_day.patterns
    )
    np.testing.assert_array_equal(
        d.restore_joint_order(new_day.patterns.numpy(), order), original_day.patterns.numpy()
    )
    torch.testing.assert_close(new_day.event_outcomes, original_day.event_outcomes[:, order])
    start = 5 if key.startswith("kuairand/") else 8
    torch.testing.assert_close(
        new_day.batch.features[:, :start], original_day.batch.features[:, :start]
    )
    torch.testing.assert_close(
        new_day.batch.features[:, start:], original_day.batch.features[:, start:][:, order]
    )
    assert data.raw == fixture(key).raw  # Transformation does not mutate input.


def test_order_validation_and_sensitivity_scope():
    with pytest.raises(ValueError, match="permute every"):
        d.permute_data(fixture("retail/2010"), [0, 0, 2])
    jobs = d.sensitivity_jobs()
    assert jobs == d.sensitivity_jobs()
    assert len({j["id"] for j in jobs}) == len(jobs)
    c6 = [j for j in jobs if j["experiment"] == "C6"]
    c7 = [j for j in jobs if j["experiment"] == "C7"]
    assert len(c6) == (2 * 5 + 2 * 6) * 3
    assert len(c7) == 4 * 4 * 3 * 3
    assert sum(j["reuse_core"] for j in c6) == 6
    assert sum(j["reuse_core"] for j in c7) == 12
    for key in d.KEYS:
        orders = {tuple(j["order"]) for j in c6 if j["key"] == key}
        if key.startswith("kuairand/"):
            assert len(orders) == 5 and tuple(range(7)) not in orders
        else:
            assert len(orders) == 6


def test_resource_grid_isolates_factors_and_child_process_is_single_threaded():
    jobs = d.resource_jobs()
    assert len({j["id"] for j in jobs}) == len(jobs)
    fits = [j for j in jobs if j["operation"] == "fit"]
    assert len(fits) == 12
    assert all(j["repeats"] == 1 and j["warmup"] == 0 and j["seed"] == 20260915 for j in fits)
    synthetic = [j for j in jobs if j["kind"] == "synthetic"]
    assert len(synthetic) == 24
    assert all(j["heads"] == 7 or j["quadrature"] == 7 for j in synthetic)
    job = dict(
        next(j for j in synthetic if j["heads"] == 2 and j["operation"] == "forward_backward"),
        cells=2,
        days=2,
        repeats=1,
        warmup=0,
    )
    result = d.run_resource_job(job)
    assert result["environment"]["torch_threads"] == 1
    assert result["environment"]["torch_interop_threads"] == 1
    assert result["environment"]["thread_environment"]["OPENBLAS_NUM_THREADS"] == "1"
    assert result["finite_output"] and len(result["seconds"]) == 1
    assert result["median_seconds"] > 0
    assert result["rss_peak_bytes"] >= result["rss_peak_after_build_bytes"] > 0
    assert result["dimensions"]["actual_nodes_per_component"] == 7


def test_fixed_baseline_resource_fit_uses_validation_and_does_not_save_checkpoint(monkeypatch):
    from main_experiments import baselines

    raw = fixture("retail/2010").raw
    raw["validation"][0]["date"] = "2026-01-02"
    for records in raw.values():
        for row in records:
            row["event_batch"] = row["event_outcomes"] = None
    tensors = baselines._selection_tensors(raw)
    model = baselines._model(tensors, 8, True)
    model.setup(tensors["train"]["x"], tensors["train"]["y"])
    monkeypatch.setattr(
        torch, "save", lambda *a, **kw: pytest.fail("resource fit wrote a checkpoint")
    )
    result = d._fit_deepar_resource(
        model,
        tensors,
        {
            "policy": {
                "epochs": 2,
                "warmup_epochs": 1,
                "patience": 1,
                "min_delta": 1e-7,
                "clip": 10.0,
            },
            "learning_rate": 0.01,
        },
    )
    assert result["epochs"] == 2
    assert 1 <= result["selected_epoch"] <= 2
    assert np.isfinite(result["validation_objective"])
