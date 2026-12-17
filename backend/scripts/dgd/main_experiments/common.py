"""Shared data, selection and scoring contracts; original experiments stay frozen."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import date
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

BASE = Path(__file__).resolve().parents[4]
SCRIPTS = BASE / "backend/scripts/dgd"
for path in (BASE / "backend", SCRIPTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import evaluate_population_behavior as behavior
from oransim.research.dgd.world_model.differentiable_market import (
    DTYPE,
    DifferentiableMarket,
    MarketConfig,
    MarketDay,
    MarketState,
    score_days,
)
from oransim.research.dgd.world_model.population_comparisons import (
    GRUMarket,
    SeparatedAggregationMarket,
)
from oransim.research.dgd.world_model.population_gru_projection import ProjectedGRUMarket
from population_common import SLOTS

RUN_NAME = "main"
OUT = BASE / "outputs/dgd/results" / RUN_NAME
PRIVATE = BASE / "outputs/dgd/runtime" / RUN_NAME
INPUT = BASE / "outputs/dgd/runtime/data-preparation"
SEEDS = list(range(20260915, 20260925))
POLICY = dict(epochs=600, warmup_epochs=100, patience=60, min_delta=1e-7, clip=10.0)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value, private=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    if private:
        temporary.chmod(0o600)
    temporary.replace(path)


@dataclass
class RealData:
    key: str
    raw: dict
    split: dict
    config: MarketConfig
    base_log_intensity: np.ndarray
    reference_rates: np.ndarray


@lru_cache(maxsize=4)
def load_real(key):
    records = INPUT / SLOTS[key]
    raw = json.loads(records.read_text())
    snapshot = records.with_name("20260915-joint_gaussian-train.json")
    saved = json.loads(snapshot.read_text())
    cfg = saved["config"]
    cfg["heads"] = tuple(cfg["heads"])
    cfg["history_feature_indices"] = tuple(cfg["history_feature_indices"])
    # Only immutable warm-up buffers and the shape/configuration are reused.
    # All fitted parameters, scalers and dynamic states are discarded.
    parameters = saved["parameters"]
    split = {s: [MarketDay.from_dict(d) for d in days] for s, days in raw.items()}
    if any(d.event_batch is not None for days in split.values() for d in days):
        raise ValueError("The real-data suite consumes aggregate observations only")
    return RealData(
        key,
        raw,
        split,
        MarketConfig(**cfg),
        np.asarray(parameters["base_log_intensity"]),
        np.asarray(parameters["reference_rates"]),
    )


class EarlyStopping:
    """Epochs remain eligible from epoch 1; patience starts after warm-up.

    This extends the opportunity to optimize without forcing a later checkpoint.
    """

    def __init__(self, policy):
        self.policy = policy
        self.best_value = float("inf")
        self.best_epoch = 0

    def observe(self, epoch, value):
        if not np.isfinite(value):
            raise RuntimeError("nonfinite validation objective")
        improved = value < self.best_value - self.policy.get("min_delta", 1e-7)
        if improved:
            self.best_value, self.best_epoch = float(value), int(epoch)
        stop = epoch - max(self.best_epoch, self.policy["warmup_epochs"]) >= self.policy["patience"]
        return improved, stop


def build_market(data, seed, variant="joint_gaussian", components=2, quadrature=7):
    cfg = replace(
        data.config,
        seed=int(seed),
        family="gaussian",
        components=components,
        dimensions=1,
        quadrature=quadrature,
        learn_population=True,
        dynamic=True,
    )
    if variant in ("fixed_gaussian", "fixed_no_dynamics"):
        cfg = replace(cfg, learn_population=False)
    if variant in ("no_dynamics", "fixed_no_dynamics"):
        cfg = replace(cfg, dynamic=False)
    if variant == "joint_discrete":
        cfg = replace(cfg, family="discrete", components=3)
    if variant == "direct":
        cfg = replace(cfg, family="point", components=1, learn_population=False)
    if variant in ("gru", "projected_gru"):
        cfg = replace(cfg, family="point", components=1, dimensions=4, learn_population=False)
    cls = {
        "gru": GRUMarket,
        "projected_gru": ProjectedGRUMarket,
        "separated": SeparatedAggregationMarket,
    }.get(variant, DifferentiableMarket)
    model = cls(cfg)
    reference = DifferentiableMarket(
        replace(
            data.config,
            seed=int(seed),
            family="gaussian",
            dimensions=1,
            components=2,
            quadrature=quadrature,
            learn_population=True,
            dynamic=True,
        )
    )
    ref_params = dict(reference.named_parameters())
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if (
                name not in ("mixture_logits", "means", "raw_cholesky")
                and name in ref_params
                and parameter.shape == ref_params[name].shape
            ):
                parameter.copy_(ref_params[name])
        model.base_log_intensity.copy_(torch.as_tensor(data.base_log_intensity, dtype=DTYPE))
        model.reference_rates.copy_(torch.as_tensor(data.reference_rates, dtype=DTYPE))
        model.behavior_bias.copy_(torch.logit(model.reference_rates.clamp(1e-5, 1 - 1e-5)))
        if variant == "joint_discrete":
            pi = reference.mixture_logits.softmax(-1)
            mean = (pi[:, :, None] * reference.means).sum(1)
            variance = (
                pi[:, :, None]
                * (
                    reference.cholesky().square().sum(-1)
                    + (reference.means - mean[:, None, :]).square()
                )
            ).sum(1)
            model.means.copy_(
                mean[:, None, :]
                + torch.sqrt(1.5 * variance)[:, None, :]
                * torch.tensor([-1.0, 0.0, 1.0], dtype=DTYPE)[None, :, None]
            )
            model.prior_means.copy_(model.means)
    return model


def fit_market_uniform(
    model,
    train,
    validation,
    policy,
    learning_rate=0.025,
    regularization=0.001,
    count_weight=0.05,
    multi_step_weight=0.15,
):
    """Original full-sequence objective, with a shared warm-up/patience rule."""
    dates = [date.fromisoformat(d.date) for d in [*train, *validation]]
    if not train or any((b - a).days != 1 for a, b in zip(dates, dates[1:], strict=False)):
        raise ValueError("consecutive disjoint train/validation days required")
    model.configure_features(train)
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=learning_rate
    )
    stopper = EarlyStopping(policy)
    best_weights, trace = None, []
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    start = time.perf_counter()
    for epoch in range(1, policy["epochs"] + 1):
        optimizer.zero_grad()
        state = model.initial_state()
        loss = state.common
        for i, day in enumerate(train):
            parts, out = model.day_loss(day, state)
            loss = loss + parts["joint_nll"] + count_weight * parts["count_nll"]
            if multi_step_weight and i + 1 < len(train):
                forecast_state = model.transition(state, day.batch, out)
                future_batch = model.future_batch(train[i + 1].batch, day.batch)
                future, _ = model.loss(future_batch, train[i + 1].patterns, forecast_state)
                loss = loss + multi_step_weight * (
                    future["joint_nll"] + count_weight * future["count_nll"]
                )
            state = model.transition(state, day.batch, out, day.patterns)
        loss = loss / len(train) + regularization * model.regularizer() / max(1, count)
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite training objective")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), policy.get("clip", 10.0))
        if not torch.isfinite(norm):
            raise RuntimeError("nonfinite training gradients")
        optimizer.step()
        _, train_end = score_days(model, train)
        rows, _ = score_days(model, validation or train, train_end if validation else None)
        value = float(np.mean([r["joint_nll"] + count_weight * r["count_nll"] for r in rows]))
        trace.append(
            dict(epoch=epoch, train_objective=float(loss.detach()), validation_objective=value)
        )
        improved, stop = stopper.observe(epoch, value)
        if improved:
            best_weights = deepcopy(model.state_dict())
        if stop:
            break
    model.load_state_dict(best_weights)
    _, state = score_days(model, train)
    return state, dict(
        epochs=len(trace),
        selected_epoch=stopper.best_epoch,
        validation_objective=stopper.best_value,
        trace=trace,
        hit_epoch_cap=len(trace) == policy["epochs"],
        train_seconds=time.perf_counter() - start,
    )


def pack_predictions(data, y, q, arrivals, indices, h):
    """Canonical cells; indices are origins, labels refer to origin+h-1."""
    y, arrivals = np.asarray(y), np.asarray(arrivals)
    prepared = behavior.prepare(data.raw)
    outcomes = prepared["outcomes"]
    n = y.sum(-1)
    actual_n = n.sum(1)
    error_n = arrivals.sum(1) - actual_n
    if q is None:
        metrics = dict(
            arrival_mae=float(np.abs(error_n).mean()),
            arrival_rmse=float(np.sqrt((error_n**2).mean())),
        )
        q = None
    else:
        q = np.asarray(q)
        metrics = behavior.score(y, q, arrivals, outcomes, prepared["groups"])["metrics"]
        metrics["arrival_rmse"] = float(np.sqrt((error_n**2).mean()))
    daily = []
    for j, origin in enumerate(indices):
        row = dict(
            origin=data.raw["test"][origin]["date"],
            target=data.raw["test"][origin + h - 1]["date"],
            horizon=h,
            events=float(actual_n[j]),
            observed_arrivals=float(actual_n[j]),
            predicted_arrivals=float(arrivals[j].sum()),
            arrival_abs_error=float(abs(error_n[j])),
        )
        if q is not None:
            actual = (y[j] @ outcomes).sum(0)
            marginal = q[j] @ outcomes
            predicted = (arrivals[j, :, None] * marginal).sum(0)
            conditional = (n[j, :, None] * marginal).sum(0)
            row.update(
                joint_nll=float(-(y[j] * np.log(q[j].clip(1e-300))).sum() / max(1.0, actual_n[j])),
                action_abs_error=float(np.abs(predicted - actual).mean()),
                conditional_action_abs_error=float(np.abs(conditional - actual).mean()),
                observed_actions=actual.tolist(),
                predicted_actions=predicted.tolist(),
                conditional_predicted_actions=conditional.tolist(),
            )
        daily.append(row)
    return dict(metrics=metrics, daily=daily)


@torch.no_grad()
def score_market(model, data, train_state=None):
    if train_state is None:
        _, train_state = score_days(model, data.split["train"])
    prepared = behavior.prepare(data.raw)
    forecasts = behavior.neural_forecasts(model, train_state, prepared)
    result = {}
    for h, pairs in forecasts.items():
        if not pairs:
            continue
        y = prepared["data"]["test"][h - 1 :]
        q = np.asarray([v[0] for v in pairs])
        arrivals = np.asarray([v[1] for v in pairs])
        result[str(h)] = pack_predictions(data, y, q, arrivals, list(range(len(pairs))), h)
    return dict(horizons=result)


def fit_real_job(job, policy, checkpoint):
    data = load_real(job["key"])
    if job.get("order"):
        from .diagnostics import permute_data

        data = permute_data(data, job["order"])
    model = build_market(
        data, job["seed"], job["model"], job.get("components", 2), job.get("quadrature", 7)
    )
    state, fit = fit_market_uniform(model, data.split["train"], data.split["validation"], policy)
    checkpoint = Path(checkpoint)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state_dict=model.state_dict(), train_state=state.to_dict()), checkpoint)
    checkpoint.chmod(0o600)
    return dict(
        **fit,
        parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        effective_parameters=model.parameter_counts(),
        snapshot_sha256=digest(checkpoint),
    )


def score_real_job(job, selection, checkpoint):
    data = load_real(job["key"])
    if job.get("order"):
        from .diagnostics import permute_data

        data = permute_data(data, job["order"])
    model = build_market(
        data, job["seed"], job["model"], job.get("components", 2), job.get("quadrature", 7)
    )
    saved = torch.load(checkpoint, weights_only=True)
    model.load_state_dict(saved["state_dict"])
    state = MarketState.from_dict(saved["train_state"])
    return score_market(model, data, state)


def select_history(key):
    data = load_real(key)
    return behavior.select_history(behavior.prepare(data.raw)["data"])


def score_history(key, selections):
    data = load_real(key)
    prepared = behavior.prepare(data.raw)
    results = {}
    for method, entry in selections.items():
        candidate = entry["selected"]
        forecasts = behavior.history_forecasts(
            prepared["data"], "test", method, candidate["tau"], candidate["half_life"]
        )
        results[method] = dict(horizons={})
        for h, pairs in forecasts.items():
            if pairs:
                results[method]["horizons"][str(h)] = pack_predictions(
                    data,
                    prepared["data"]["test"][h - 1 :],
                    np.asarray([p[0] for p in pairs]),
                    np.asarray([p[1] for p in pairs]),
                    list(range(len(pairs))),
                    h,
                )
    return results
