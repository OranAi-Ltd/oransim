"""Controlled teacher fidelity, likelihood equivalence and selection isolation."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

SCRIPTS = Path(__file__).resolve().parents[2] / "backend/scripts/dgd"
sys.path.insert(0, str(SCRIPTS))
from main_experiments import controlled as c
from oransim.research.dgd.world_model.market_choice_learning import choice_loss

POLICY = dict(epochs=3, warmup_epochs=1, patience=2, min_delta=1e-7, clip=10.0)


def job(task, variant, family="gaussian"):
    return dict(task=task, variant=variant, teacher=family, seed=20260915)


@pytest.mark.parametrize("variant", c.CHOICE_MODELS)
def test_batched_choice_preserves_original_probabilities_loss_and_gradients(variant):
    torch.set_num_threads(1)
    data, _ = c.choice_data("gaussian", 20260915)
    records = data["train"][:3]
    model = c._choice_model(job("choice", variant))
    if isinstance(model, c.DirectChoiceMLP):
        model.configure(records)
    tensor_data = c._choice_tensors(records)
    expected_q = torch.stack(
        [
            model.choice(row["attributes"], row["population"], row["prices"])["demand"] / 4000.0
            for row in records
        ]
    )
    torch.testing.assert_close(
        c._choice_probabilities(model, tensor_data), expected_q, rtol=1e-12, atol=1e-14
    )
    expected_loss = torch.stack([choice_loss(model, row) for row in records]).mean()
    found_loss = c._choice_nll(model, tensor_data)
    torch.testing.assert_close(found_loss, expected_loss, rtol=1e-12, atol=1e-14)
    parameters = [p for p in model.parameters() if p.requires_grad]
    expected_gradients = torch.autograd.grad(expected_loss, parameters, allow_unused=True)
    found_gradients = torch.autograd.grad(found_loss, parameters, allow_unused=True)
    for expected, found in zip(expected_gradients, found_gradients, strict=False):
        if expected is None:
            assert found is None
        else:
            torch.testing.assert_close(found, expected, rtol=1e-11, atol=1e-13)


def test_teacher_records_are_prefix_stable_and_all_jobs_have_distinct_ids():
    torch.set_num_threads(1)
    training, absent, _ = c.dynamics_data(20260915)
    full, oracle, arrival_oracle = c.dynamics_data(20260915, include_test=True)
    assert len(training["train"]) == 20 and len(training["validation"]) == 8
    assert not training["test"] and absent.size == 0
    assert oracle.shape == (12, 4, 4) and arrival_oracle.shape == (12, 4)
    assert c._observations_digest(training) == c._observations_digest(full)
    np.testing.assert_allclose(oracle.sum(-1), 1.0, atol=1e-12)
    for family in ("gaussian", "discrete"):
        selected, no_oracle = c.choice_data(family, 20260915)
        scored, choice_oracle = c.choice_data(family, 20260915, include_test=True)
        assert no_oracle is None and not selected["test"]
        assert c._observations_digest(selected) == c._observations_digest(scored)
        assert choice_oracle.shape == (40, 4)
    jobs = c.controlled_jobs()
    assert len(jobs) == len({row["id"] for row in jobs}) == 170
    assert {row["experiment"] for row in jobs} == {"C5"}


@pytest.mark.parametrize("variant", c.CHOICE_MODELS)
def test_choice_selection_never_generates_test_and_checkpoint_restores_validation(
    tmp_path, monkeypatch, variant
):
    torch.set_num_threads(1)
    original = c.choice_data
    requests = []

    def record(family, seed, *, include_test=False):
        requests.append(include_test)
        return original(family, seed, include_test=include_test)

    monkeypatch.setattr(c, "choice_data", record)
    candidate = job("choice", variant)
    path = tmp_path / "choice.pt"
    selected = c.fit_controlled(candidate, POLICY, path)
    assert requests == [False]
    payload = torch.load(path, weights_only=True)
    model = c._choice_model(candidate)
    model.load_state_dict(payload["weights"])
    split, _ = original("gaussian", candidate["seed"])
    restored = float(c._choice_nll(model, c._choice_tensors(split["validation"])).detach())
    assert restored == pytest.approx(selected["validation"], abs=1e-12)
    scored = c.score_controlled(candidate, selected, path)
    assert requests == [False, True]
    assert np.isfinite(scored["joint_kl"]) and np.isfinite(scored["high_order"]["joint_kl"])
    assert np.asarray(scored["predicted"]).shape == (40, 4)


@pytest.mark.parametrize("variant", c.DYNAMIC_MODELS)
def test_dynamic_candidates_share_observations_and_support_deferred_scoring(
    tmp_path, monkeypatch, variant
):
    torch.set_num_threads(1)
    original = c.dynamics_data
    requests = []

    def record(seed, *, include_test=False):
        requests.append(include_test)
        return original(seed, include_test=include_test)

    monkeypatch.setattr(c, "dynamics_data", record)
    candidate = job("dynamics", variant, "dynamic")
    path = tmp_path / f"{variant}.pt"
    selected = c.fit_controlled(candidate, POLICY, path)
    assert requests == [False]
    scored = c.score_controlled(candidate, selected, path)
    assert requests == [False, True]
    assert np.isfinite(scored["joint_kl"]) and np.isfinite(scored["marginal_probability_mae"])
    assert np.asarray(scored["predicted"]).shape == (12, 4, 4)
    assert len(scored["dates"]) == 12
    np.testing.assert_allclose(np.asarray(scored["predicted"]).sum(-1), 1.0, atol=1e-10)


def test_dynamic_test_outcomes_update_only_subsequent_predictions(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    candidate = job("dynamics", "dgd", "dynamic")
    path = tmp_path / "dgd.pt"
    selection = c.fit_controlled(candidate, POLICY, path)
    before = c.score_controlled(candidate, selection, path)
    original = c.dynamics_data

    def changed(seed, *, include_test=False):
        split, oracle, arrivals = original(seed, include_test=include_test)
        if include_test:
            split["test"][0].patterns *= 4
        return split, oracle, arrivals

    monkeypatch.setattr(c, "dynamics_data", changed)
    after = c.score_controlled(candidate, selection, path)
    np.testing.assert_array_equal(before["predicted"][0], after["predicted"][0])
    np.testing.assert_array_equal(before["predicted_arrivals"][0], after["predicted_arrivals"][0])
    assert not np.array_equal(before["predicted_arrivals"][1], after["predicted_arrivals"][1])
