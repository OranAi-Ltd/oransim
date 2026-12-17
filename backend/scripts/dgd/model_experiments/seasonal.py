"""Weekly arrivals combined with validation-selected historical joint marks.

weekly_naive reproduces the endpoint formula in
backend/scripts/dgd/evaluate_retail_aggregation.py:baselines (and the recurrence in
backend/scripts/dgd/population_common.py:baseline_paths), extended
cell by cell so that historical mark distributions yield behavior counts. Those
helpers also compute unrelated outputs, so the formula is reproduced here.

weekday_ewma estimates fixed multiplicative weekday factors from training only.
For each weekday/cell, one pseudo-day at that cell's training mean shrinks the
weekday average; the seven factors are normalized to mean one. Cells with no
training arrivals use factors one. The deseasonalized level follows an EWMA;
validation one-day total-arrival MAE selects half-life in {1,3,7} days. A training
period missing any weekday makes weekday_ewma inapplicable. weekly_naive needs
seven preceding observed calendar days at each origin, including validation.
"""

from __future__ import annotations

from datetime import date

import numpy as np
from main_experiments import common

from .statistics import pack_predictions

HORIZONS = (1, 3, 7)
COUNT_METHODS = ("weekly_naive", "weekday_ewma")
HISTORY_METHODS = ("training_history", "last_history", "ewma_history")


def _dates(data, split):
    return [date.fromisoformat(row["date"]) for row in data.raw[split]]


def _factors(data, prepared):
    counts = prepared["data"]["train"].sum(-1)
    weekdays = np.asarray([d.weekday() for d in _dates(data, "train")])
    missing = sorted(set(range(7)) - set(weekdays.tolist()))
    if missing:
        return None, missing
    means = counts.mean(0)
    factors = np.ones((7, counts.shape[1]))
    active = means > 0
    for weekday in range(7):
        matched = counts[weekdays == weekday]
        shrunk = (matched.sum(0) + means) / (len(matched) + 1)
        factors[weekday, active] = shrunk[active] / means[active]
    factors /= factors.mean(0, keepdims=True)
    return factors, []


def _counts(data, prepared, split, method, factors=None, half_life=None):
    past = list(prepared["data"]["train"].sum(-1))
    past_dates = _dates(data, "train")
    if split == "test":
        past += list(prepared["data"]["validation"].sum(-1))
        past_dates += _dates(data, "validation")
    target_dates = _dates(data, split)
    observed = prepared["data"][split].sum(-1)
    if method == "weekday_ewma":
        if factors is None or half_life is None:
            raise ValueError("seasonal factors and selected half-life required")
        decay = 0.5 ** (1 / half_life)
        level = past[0] / factors[past_dates[0].weekday()]
        for n, d in zip(past[1:], past_dates[1:], strict=False):
            level = decay * level + (1 - decay) * n / factors[d.weekday()]
    predictions, unavailable = {str(h): [] for h in HORIZONS}, []
    for origin, d in enumerate(target_dates):
        for h in HORIZONS:
            if origin + h > len(target_dates):
                continue
            if method == "weekly_naive":
                if len(past) < 7:
                    unavailable.append(
                        dict(
                            origin=d.isoformat(), horizon=h, reason="fewer than seven observed days"
                        )
                    )
                    continue
                n = np.asarray(past[-7 + (h - 1) % 7]).copy()
            elif method == "weekday_ewma":
                n = level * factors[target_dates[origin + h - 1].weekday()]
            else:
                raise ValueError(f"unknown count method {method}")
            predictions[str(h)].append((origin, n))
        # Release observed outcomes only after all forecasts at this origin.
        if method == "weekday_ewma":
            level = decay * level + (1 - decay) * observed[origin] / factors[d.weekday()]
        past.append(observed[origin])
    return predictions, unavailable


def select(data):
    """All choices depend on training and validation only."""
    prepared = common.behavior.prepare({s: data.raw[s] for s in ("train", "validation")})
    histories = common.behavior.select_history(prepared["data"])
    factors, missing = _factors(data, prepared)
    result = dict(
        histories=histories,
        count_methods={},
        factor_estimation="train-only weekday means, one train-mean pseudo-day, mean-one normalization",
        existing_weekly_sources=[
            "backend/scripts/dgd/evaluate_retail_aggregation.py:baselines",
            "backend/scripts/dgd/population_common.py:baseline_paths",
        ],
    )
    naive, unavailable = _counts(data, prepared, "validation", "weekly_naive")
    available = naive["1"]
    mae = (
        float(
            np.mean([abs(n.sum() - prepared["data"]["validation"][i].sum()) for i, n in available])
        )
        if available
        else None
    )
    result["count_methods"]["weekly_naive"] = dict(
        applicable=True,
        parameters={},
        validation_arrival_mae=mae,
        validation_origins=len(available),
        validation_unavailable=unavailable,
        selection="No fitted count parameter",
    )
    if missing:
        result["count_methods"]["weekday_ewma"] = dict(
            applicable=False,
            reason="Training period lacks weekday observations",
            missing_weekdays_monday_zero=missing,
        )
    else:
        candidates = []
        for half_life in (1.0, 3.0, 7.0):
            predictions, _ = _counts(
                data, prepared, "validation", "weekday_ewma", factors, half_life
            )
            mae = float(
                np.mean(
                    [
                        abs(n.sum() - prepared["data"]["validation"][i].sum())
                        for i, n in predictions["1"]
                    ]
                )
            )
            candidates.append(dict(half_life=half_life, validation_arrival_mae=mae))
        result["count_methods"]["weekday_ewma"] = dict(
            applicable=True,
            factors=factors.tolist(),
            selected=min(candidates, key=lambda x: x["validation_arrival_mae"]),
            candidates=candidates,
        )
    return result


def score(data, selection):
    """Return {count_method__history_method: full score/status} for six pairs."""
    prepared = common.behavior.prepare(data.raw)
    results = {}
    history = {}
    for method in HISTORY_METHODS:
        cfg = selection["histories"][method]["selected"]
        history[method] = common.behavior.history_forecasts(
            prepared["data"], "test", method, cfg["tau"], cfg["half_life"]
        )
    for count_method in COUNT_METHODS:
        cfg = selection["count_methods"][count_method]
        if not cfg["applicable"]:
            for method in HISTORY_METHODS:
                results[f"{count_method}__{method}"] = dict(
                    applicable=False, reason=cfg["reason"], horizons={}
                )
            continue
        predictions, unavailable = _counts(
            data,
            prepared,
            "test",
            count_method,
            np.asarray(cfg["factors"]) if "factors" in cfg else None,
            cfg.get("selected", {}).get("half_life"),
        )
        for method in HISTORY_METHODS:
            rows = {}
            for hkey, values in predictions.items():
                if not values:
                    continue
                h = int(hkey)
                indices = [i for i, _ in values]
                q = np.asarray([history[method][h][i][0] for i in indices])
                arrivals = np.asarray([n for _, n in values])
                y = prepared["data"]["test"][np.asarray(indices) + h - 1]
                rows[hkey] = pack_predictions(data, y, q, arrivals, indices, h)
            results[f"{count_method}__{method}"] = dict(
                horizons=rows,
                applicable=bool(rows),
                unavailable=unavailable,
                history_selection=selection["histories"][method]["selected"],
            )
    return results
