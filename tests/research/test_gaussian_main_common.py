"""Selection semantics and equivalence to the existing research training loop."""

import sys
from copy import deepcopy
from pathlib import Path

import torch

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE / "backend/scripts/dgd"))
from main_experiments import controlled
from main_experiments.common import EarlyStopping, RealData, build_market, fit_market_uniform
from oransim.research.dgd.world_model.differentiable_market import fit_market


def test_warmup_delays_stopping_without_excluding_early_checkpoint():
    stop = EarlyStopping(dict(warmup_epochs=5, patience=3, min_delta=1e-7))
    for epoch, value in enumerate([1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0], 1):
        _, ended = stop.observe(epoch, value)
        assert ended == (epoch == 8)
    assert stop.best_epoch == 1
    stop = EarlyStopping(dict(warmup_epochs=5, patience=3, min_delta=1e-7))
    for epoch, value in enumerate([1.0, 2.0, 2.0, 2.0, 2.0, 0.5, 0.6, 0.6, 0.6], 1):
        _, ended = stop.observe(epoch, value)
        assert ended == (epoch == 9)
    assert stop.best_epoch == 6


def test_training_matches_original_objective_and_gradients_for_same_stop():
    torch.set_num_threads(1)
    teacher = controlled.dynamics_teacher()
    split, _, _ = controlled.dynamics_data(20260915)
    data = RealData(
        "synthetic",
        {k: [day.to_dict() for day in days] for k, days in split.items()},
        split,
        teacher.config,
        teacher.base_log_intensity.detach().numpy().copy(),
        teacher.reference_rates.detach().numpy().copy(),
    )
    model = build_market(data, 20260915)
    original = deepcopy(model)
    train = data.split["train"][:2]
    validation = data.split["train"][2:3]
    a, fit_a = fit_market(
        original, train, validation, epochs=2, patience=20, multi_step_weight=0.15
    )
    b, fit_b = fit_market_uniform(
        model,
        train,
        validation,
        dict(epochs=2, warmup_epochs=0, patience=20, min_delta=1e-7, clip=10.0),
    )
    assert fit_a["selected_epoch"] == fit_b["selected_epoch"]
    assert fit_a["trace"] == fit_b["trace"]
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, original.state_dict()[key], rtol=0, atol=0)
    torch.testing.assert_close(a.shift, b.shift, rtol=0, atol=0)
