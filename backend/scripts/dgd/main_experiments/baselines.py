"""Validation-selected DeepAR adapters for the Reference 2026 main experiments.

The original DeepAR tensorization, objective, train-only normalization and sampled
forecast are reused. Fitting and scoring are separate entry points so the runner
can finish and freeze every candidate selection before computing test metrics.
"""

from __future__ import annotations

import hashlib
import sys
import time
from copy import deepcopy
from datetime import date, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import evaluate_population_deepar as ar

if TYPE_CHECKING:
    from .common import RealData


def _joint(job: dict) -> bool:
    if job["model"] not in ("deepar_joint", "deepar_nb"):
        raise ValueError(f"unsupported baseline: {job['model']}")
    return job["model"] == "deepar_joint"


def _model(tensors: dict, width: int, joint: bool) -> ar.DeepAR:
    train = tensors["train"]
    return ar.DeepAR(
        train["x"].shape[-1], int(np.log2(train["y"].shape[-1])), train["x"].shape[1], width, joint
    )


def _selection_tensors(raw: dict) -> dict:
    """Apply the original tensorization to train/validation without reading test.

    The original helper validates three nonempty calendar splits, so selection
    uses its ordering, feature transform and validation on these two splits.
    """
    tensors, canonical, dates = {}, None, []
    for split in ("train", "validation"):
        xs, ys, stamps = [], [], []
        if not raw[split]:
            raise ValueError(f"{split} split must be nonempty")
        for row in raw[split]:
            if row.get("event_batch") is not None or row.get("event_outcomes") is not None:
                raise ValueError("aggregate records required")
            batch = row["batch"]
            pairs = list(zip(batch["campaign"], batch["group"], strict=False))
            order = sorted(range(len(pairs)), key=pairs.__getitem__)
            keys = [pairs[i] for i in order]
            if canonical is None:
                canonical = keys
            if keys != canonical or len(set(keys)) != len(keys):
                raise ValueError("each date must contain the same unique cells")
            x = np.c_[batch["features"], np.log1p(batch["population"]), np.log1p(batch["effort"])][
                order
            ]
            y = np.asarray(row["patterns"])[order]
            if (
                y.ndim != 2
                or np.any(~np.isfinite(x))
                or np.any(~np.isfinite(y))
                or np.any(y < 0)
                or np.any(y != np.floor(y))
            ):
                raise ValueError("invalid features/counts")
            xs.append(x)
            ys.append(y)
            stamps.append(row["date"])
            dates.append(date.fromisoformat(row["date"]))
        tensors[split] = dict(
            x=torch.tensor(np.asarray(xs), dtype=ar.DTYPE),
            y=torch.tensor(np.asarray(ys), dtype=ar.DTYPE),
            dates=stamps,
        )
    if any(b - a != timedelta(days=1) for a, b in zip(dates, dates[1:], strict=False)):
        raise ValueError("splits must jointly form consecutive increasing calendar days")
    return tensors


def fit_baseline(job: dict, data: RealData, policy: dict, checkpoint: Path) -> dict:
    """Select width, learning rate and epoch using validation observations only."""
    from .common import EarlyStopping

    tensors = _selection_tensors(data.raw)
    train, validation = tensors["train"], tensors["validation"]
    joint = _joint(job)
    best_value, best_snapshot, selected = float("inf"), None, None
    candidates = []
    fit_start = time.perf_counter()
    for width in job.get("widths", [8, 16, 32, 64]):
        for lr in job.get("lrs", [0.003, 0.01]):
            torch.manual_seed(job["seed"])
            model = _model(tensors, width, joint)
            model.setup(train["x"], train["y"])
            parameters = [p for p in model.parameters() if p.requires_grad]
            parameter_count = sum(p.numel() for p in parameters)
            optimizer = torch.optim.Adam(parameters, lr=lr)
            stopper = EarlyStopping(policy)
            snapshot, trace = None, []
            candidate_start = time.perf_counter()
            for epoch in range(1, policy["epochs"] + 1):
                optimizer.zero_grad()
                loss, _, _ = ar.objective(model, train)
                regularizer = sum(p.square().sum() for p in parameters) / parameter_count
                (loss + ar.CONFIG["weight_decay"] * regularizer).backward()
                torch.nn.utils.clip_grad_norm_(parameters, policy["clip"], error_if_nonfinite=True)
                optimizer.step()
                with torch.no_grad():
                    _, state, previous = ar.objective(model, train)
                    valid, _, _ = ar.objective(model, validation, state, previous)
                    value = float(valid)
                if not np.isfinite(value):
                    raise RuntimeError(
                        f"nonfinite validation objective: {job}, width={width}, lr={lr}"
                    )
                improved, stop = stopper.observe(epoch, value)
                if improved:
                    snapshot = deepcopy(model.state_dict())
                trace.append(dict(epoch=epoch, train_loss=float(loss.detach()), validation=value))
                if stop:
                    break
            if snapshot is None:
                raise RuntimeError("no finite validation-selected checkpoint")
            candidate = dict(
                width=width,
                lr=lr,
                selected_epoch=stopper.best_epoch,
                epochs_run=epoch,
                validation=stopper.best_value,
                parameters=parameter_count,
                train_seconds=time.perf_counter() - candidate_start,
                trace=trace,
            )
            candidates.append(candidate)
            if stopper.best_value < best_value:
                best_value, best_snapshot = stopper.best_value, snapshot
                selected = {
                    k: v for k, v in candidate.items() if k not in ("trace", "train_seconds")
                }
    checkpoint = Path(checkpoint)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_snapshot, checkpoint)
    checkpoint.chmod(0o600)
    return dict(
        **selected,
        candidates=candidates,
        train_seconds=time.perf_counter() - fit_start,
        snapshot_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    )


@torch.no_grad()
def forecast_baseline(job: dict, data: RealData, selection: dict, checkpoint: Path) -> dict:
    """Return canonical endpoint arrays for observed and known-teacher scoring."""
    tensors = ar.tensorize(data.raw)
    model = _model(tensors, selection["width"], _joint(job))
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    _, state, previous = ar.objective(model, tensors["train"])
    _, state, previous = ar.objective(model, tensors["validation"], state, previous)
    calendar_features = job.get("calendar_features", 7 if data.key.startswith("retail") else 2)
    test = tensors["test"]
    horizons = tuple(job.get("horizons", (1, 3, 7)))
    if not horizons or any(not isinstance(h, int) or h < 1 for h in horizons):
        raise ValueError("forecast horizons must be positive integers")
    predictions = {h: [] for h in horizons}
    for origin in range(len(test["x"])):
        outputs = ar.forecast(
            model,
            test["x"][origin : origin + max(horizons)],
            previous,
            state,
            calendar_features,
            2048,
            job["seed"] + origin,
        )
        for horizon, rows in predictions.items():
            if horizon <= len(outputs):
                output = outputs[horizon - 1]
                rows.append(
                    (
                        origin,
                        output["mean"].numpy(),
                        None if output["logq"] is None else output["logq"].exp().numpy(),
                    )
                )
        # Incorporate this observed date only after all forecasts at this origin.
        _, _, state = model(test["x"][origin : origin + 1], previous[None], state)
        previous = test["y"][origin].sum(-1)
    results = {}
    for horizon, rows in predictions.items():
        if not rows:
            continue
        indices = [row[0] for row in rows]
        y = test["y"][np.asarray(indices) + horizon - 1].numpy()
        arrivals = np.asarray([row[1] for row in rows])
        results[str(horizon)] = dict(
            indices=indices,
            y=y,
            arrivals=arrivals,
            q=np.asarray([row[2] for row in rows]) if model.joint else None,
        )
    return results


def score_baseline(job: dict, data: RealData, selection: dict, checkpoint: Path) -> dict:
    """Replay the frozen checkpoint with pre-origin filtering and endpoint scores."""
    from .common import pack_predictions

    results = {}
    dates = [row["date"] for row in data.raw["test"]]
    for horizon_key, predictions in forecast_baseline(job, data, selection, checkpoint).items():
        horizon = int(horizon_key)
        y, q, arrivals, indices = (predictions[k] for k in ("y", "q", "arrivals", "indices"))
        if q is not None:
            results[horizon_key] = pack_predictions(data, y, q, arrivals, indices, horizon)
        else:
            observed = y.sum((1, 2))
            predicted = arrivals.sum(1)
            errors = predicted - observed
            daily = [
                dict(
                    origin=dates[origin],
                    target=dates[origin + horizon - 1],
                    events=float(observed[i]),
                    joint_nll=None,
                    arrival_abs_error=float(abs(errors[i])),
                    action_abs_error=None,
                    observed_arrivals=float(observed[i]),
                    predicted_arrivals=float(predicted[i]),
                )
                for i, origin in enumerate(indices)
            ]
            results[horizon_key] = dict(
                metrics=dict(
                    arrival_mae=float(np.abs(errors).mean()),
                    arrival_rmse=float(np.sqrt(np.mean(errors**2))),
                ),
                daily=daily,
            )
    return dict(horizons=results)
