"""Extended sufficient statistics and paired finite-window uncertainty.

All existing scalar definitions are retained. In particular cohort-rate MAE is
an equal-cohort mean of each cohort's mean over its own positive-arrival dates;
it is not the mean of daily equal-cohort means. Day resampling recomputes those
within-cohort denominators. Count NB NLL is mean-cell NB2, with plug-in endpoint
means for h>1; it is not a marginal predictive-mixture NLL.
"""

from __future__ import annotations

import itertools

import numpy as np
import torch
from main_experiments import common
from main_experiments.summarize import paired_interval as original_interval
from scipy.special import gammaln

BASE_METRICS = ("joint_nll", "arrival_mae", "action_mae", "conditional_action_mae")
EXTENDED_METRICS = ("brier_macro", "group_rate_mae_pp", "pair_rate_mae_pp", "count_nb_nll")


def pack_predictions(data, y, q, arrivals, indices, h, dispersion=50.0):
    """Return the original score plus daily data sufficient for every new CI."""
    y, arrivals = np.asarray(y), np.asarray(arrivals)
    result = common.pack_predictions(data, y, q, arrivals, indices, h)
    n = y.sum(-1)
    r = np.asarray(dispersion, dtype=float)
    if np.any(~np.isfinite(r)) or np.any(r <= 0):
        raise ValueError("positive finite NB dispersion required")
    mu = np.maximum(arrivals, 1e-12)
    nb = (
        gammaln(r)
        + gammaln(n + 1)
        - gammaln(n + r)
        + r * np.log1p(mu / r)
        + n * (np.log(r + mu) - np.log(mu))
    )
    result["metrics"]["count_nb_nll"] = float(nb.mean())
    result["count_nb_nll_kind"] = (
        "conditional_NB_mean_cell" if h == 1 else "plug_in_NB_at_endpoint_mean_mean_cell"
    )
    for i, row in enumerate(result["daily"]):
        row["count_nb_nll"] = float(nb[i].mean())
    if q is None:
        return result
    q = np.asarray(q)
    prepared = common.behavior.prepare(data.raw)
    outcomes, groups = prepared["outcomes"], prepared["groups"]
    a, p = y @ outcomes, q @ outcomes
    total_n = n.sum(1)
    brier_numerator = (a * (1 - p) ** 2 + (n[..., None] - a) * p**2).sum((1, 2)) / outcomes.shape[1]
    pair_indices = list(itertools.combinations(range(outcomes.shape[1]), 2))
    pair_basis = np.stack([outcomes[:, i] * outcomes[:, j] for i, j in pair_indices], axis=1)
    pair_delta = (n[..., None] * (q @ pair_basis)).sum(1) - (y @ pair_basis).sum(1)
    group_ids = sorted(set(groups.tolist()))
    group_rates, group_valid = [], []
    for group in group_ids:
        cells = groups == group
        gn = n[:, cells].sum(1)
        ga = a[:, cells].sum(1)
        gp = (n[:, cells, None] * p[:, cells]).sum(1)
        group_rates.append(100 * np.abs(gp - ga).mean(1) / np.maximum(gn, 1))
        group_valid.append(gn > 0)
    group_rates, group_valid = np.stack(group_rates, 1), np.stack(group_valid, 1)
    for i, row in enumerate(result["daily"]):
        row.update(
            brier_macro=float(brier_numerator[i] / max(total_n[i], 1)),
            brier_numerator=float(brier_numerator[i]),
            group_rate_mae_pp_each=group_rates[i].tolist(),
            group_rate_valid=group_valid[i].tolist(),
            pair_rate_mae_pp=float(100 * np.abs(pair_delta[i]).mean() / max(total_n[i], 1)),
            pair_rate_mae_pp_each=(100 * np.abs(pair_delta[i]) / max(total_n[i], 1)).tolist(),
            rate_valid=bool(total_n[i] > 0),
        )
    result["group_ids"] = group_ids
    result["pair_indices"] = pair_indices
    # Independent scalar reconstruction catches an aggregation change here.
    for metric in EXTENDED_METRICS:
        check = float(_evaluate(result, metric, np.arange(len(y))[None, :])[0])
        if not np.isclose(check, result["metrics"][metric], rtol=1e-9, atol=1e-10):
            raise ValueError(f"daily sufficient statistics do not reconstruct {metric}")
    return result


@torch.no_grad()
def score_market(model, data, train_state=None, dispersion=None):
    """Replay train/validation and h=1/3/7 forecasts with extended statistics."""
    if train_state is None:
        _, train_state = common.score_days(model, data.split["train"])
    if dispersion is None:
        dispersion = model.config.dispersion
    if isinstance(dispersion, torch.Tensor):
        dispersion = dispersion.detach().cpu().numpy()
    prepared = common.behavior.prepare(data.raw)
    forecasts = common.behavior.neural_forecasts(model, train_state, prepared)
    result = {}
    for h, pairs in forecasts.items():
        if pairs:
            result[str(h)] = pack_predictions(
                data,
                prepared["data"]["test"][h - 1 :],
                np.asarray([v[0] for v in pairs]),
                np.asarray([v[1] for v in pairs]),
                list(range(len(pairs))),
                h,
                dispersion,
            )
    return {"horizons": result}


def _evaluate(score, metric, date_draws):
    rows = score["daily"]
    if metric == "group_rate_mae_pp":
        values = np.asarray([r["group_rate_mae_pp_each"] for r in rows])
        valid = np.asarray([r["group_rate_valid"] for r in rows], dtype=float)
        numerator = (values * valid)[date_draws].sum(1)
        denominator = valid[date_draws].sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return (numerator / denominator).mean(1)
    field = {
        "arrival_mae": "arrival_abs_error",
        "action_mae": "action_abs_error",
        "conditional_action_mae": "conditional_action_abs_error",
    }.get(metric, metric)
    values = np.asarray([r[field] for r in rows], dtype=float)
    if metric in ("joint_nll", "brier_macro"):
        weights = np.asarray([r["events"] for r in rows], dtype=float)
    elif metric == "pair_rate_mae_pp":
        weights = np.asarray([r["rate_valid"] for r in rows], dtype=float)
    else:
        weights = np.ones(len(rows))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (values * weights)[date_draws].sum(1) / weights[date_draws].sum(1)


def paired_interval(left, right, metric, block_length, resamples=5000, seed=20260926):
    """Paired left-minus-right intervals using the original circular blocks.

    Extended rate metrics reject date draws with no events for any cohort
    included in the estimand. Such draws cannot define the original rate MAE;
    exactly `resamples` valid draws are retained and attempts are reported.
    """
    if metric in BASE_METRICS:
        result = original_interval(left, right, metric, block_length, resamples, seed)
        result["difference"] = "left minus right"
        return result
    if metric not in EXTENDED_METRICS:
        raise ValueError(f"unsupported metric {metric}")
    if not left or set(left) != set(right):
        raise ValueError("identical nonempty paired seed sets required")
    seeds = sorted(left)
    reference = left[seeds[0]]["daily"]
    dates = [(r["origin"], r["target"]) for r in reference]
    events = [r["events"] for r in reference]
    if len(set(dates)) != len(dates):
        raise ValueError("unique origin/target pairs required")
    for s in seeds:
        for source in (left[s], right[s]):
            if [(r["origin"], r["target"]) for r in source["daily"]] != dates:
                raise ValueError("paired dates differ")
            if [r["events"] for r in source["daily"]] != events:
                raise ValueError("paired event counts differ")
            value = _evaluate(source, metric, np.arange(len(dates))[None, :])[0]
            if not np.isclose(value, source["metrics"][metric], rtol=1e-9, atol=1e-10):
                raise ValueError(f"daily statistics fail to reconstruct {metric}")
    per_seed = np.asarray([left[s]["metrics"][metric] - right[s]["metrics"][metric] for s in seeds])
    rng = np.random.default_rng(seed)
    ns, nd = len(seeds), len(dates)
    sample_seeds = rng.integers(ns, size=(resamples, ns))
    block = min(block_length, nd)
    accepted = []
    attempts = 0
    while sum(x.shape[1] for x in accepted) < resamples:
        remaining = resamples - sum(x.shape[1] for x in accepted)
        starts = rng.integers(nd, size=(remaining, (nd + block - 1) // block))
        draw_dates = ((starts[..., None] + np.arange(block)) % nd).reshape(remaining, -1)[:, :nd]
        delta = np.asarray(
            [
                _evaluate(left[s], metric, draw_dates) - _evaluate(right[s], metric, draw_dates)
                for s in seeds
            ]
        )
        valid = np.isfinite(delta).all(0)
        accepted.append(delta[:, valid])
        attempts += remaining
        if attempts > resamples * 100:
            raise ValueError("fewer than 1% of date resamples define this rate estimand")
    date_delta = np.concatenate(accepted, axis=1)[:, :resamples]
    seed_draws = per_seed[sample_seeds].mean(1)
    date_draws = date_delta.mean(0)
    crossed = date_delta[sample_seeds, np.arange(resamples)[:, None]].mean(1)

    def ci(values):
        lo, hi = np.quantile(values, [0.025, 0.975])
        return dict(
            low=float(lo), high=float(hi), degenerate=bool(np.isclose(lo, hi, rtol=0, atol=1e-14))
        )

    return dict(
        metric=metric,
        difference="left minus right",
        mean_difference=float(per_seed.mean()),
        paired_seed_differences={str(s): float(d) for s, d in zip(seeds, per_seed, strict=False)},
        n_seeds=ns,
        n_dates=nd,
        events=float(sum(events)),
        seed_bootstrap_95=ci(seed_draws),
        calendar_block_95=ci(date_draws),
        crossed_seed_calendar_95=ci(crossed),
        requested_block_days=block_length,
        effective_block_days=block,
        resamples=resamples,
        bootstrap_seed=seed,
        date_resampling_attempts=attempts,
        undefined_date_draws_rejected=attempts - resamples,
        weighting=(
            "equal groups, then each group own positive-arrival dates and equal heads"
            if metric == "group_rate_mae_pp"
            else (
                "event-weighted dates"
                if metric == "brier_macro"
                else (
                    "equal positive-arrival dates and pairs"
                    if metric == "pair_rate_mae_pp"
                    else "equal dates and cells"
                )
            )
        ),
        calendar_inference="Exploratory circular-block resampling within fixed test windows.",
    )


def scalar_summary(runs):
    """Summarize seed -> full score mappings without treating histories as fits."""
    result = {}
    horizons = sorted(set.intersection(*(set(run["horizons"]) for run in runs.values())), key=int)
    for h in horizons:
        rows = [run["horizons"][h]["metrics"] for run in runs.values()]
        result[h] = {}
        for metric, value in rows[0].items():
            if isinstance(value, (int, float)):
                values = np.asarray([row[metric] for row in rows], dtype=float)
                if not np.isfinite(values).all():
                    raise ValueError(f"nonfinite summary metric {metric}")
                result[h][metric] = dict(
                    mean=float(values.mean()),
                    sd=float(values.std(ddof=1)) if len(values) > 1 else None,
                    n=len(values),
                )
    return result


def bucket_interval(left, right, metric, block_length=3, resamples=5000, seed=20260926):
    """Extra bucket resampling for one KuaiRand window.

    Inputs are bucket -> seed -> horizon score. Buckets receive equal weight;
    seeds are paired within bucket. Every draw shares one calendar block sample
    across buckets, preserving common dates, and independently resamples paired
    training seeds within each sampled bucket. The two calendar windows should
    be reported separately rather than pretending they have the same dates.
    """
    buckets = sorted(left)
    if not buckets or set(buckets) != set(right):
        raise ValueError("identical nonempty bucket sets required")
    seeds = sorted(left[buckets[0]])
    if any(set(left[b]) != set(seeds) or set(right[b]) != set(seeds) for b in buckets):
        raise ValueError("identical paired seed sets required in every bucket")
    dates = [(r["origin"], r["target"]) for r in left[buckets[0]][seeds[0]]["daily"]]
    for b in buckets:
        for s in seeds:
            a, z = left[b][s], right[b][s]
            if any([(r["origin"], r["target"]) for r in v["daily"]] != dates for v in (a, z)):
                raise ValueError("bucket inference requires one shared calendar window")
            if [r["events"] for r in a["daily"]] != [r["events"] for r in z["daily"]]:
                raise ValueError("paired bucket event counts differ")
            for v in (a, z):
                rec = _evaluate(v, metric, np.arange(len(dates))[None, :])[0]
                if not np.isclose(rec, v["metrics"][metric], rtol=1e-9, atol=1e-10):
                    raise ValueError("bucket sufficient statistics fail scalar reconstruction")
    point = np.asarray(
        [
            [left[b][s]["metrics"][metric] - right[b][s]["metrics"][metric] for s in seeds]
            for b in buckets
        ]
    )
    rng = np.random.default_rng(seed)
    nb, ns, nd = len(buckets), len(seeds), len(dates)
    sampled_buckets = rng.integers(nb, size=(resamples, nb))
    sampled_seeds = rng.integers(ns, size=(resamples, nb, ns))
    block = min(block_length, nd)
    accepted, attempts = [], 0
    while sum(v.shape[-1] for v in accepted) < resamples:
        remaining = resamples - sum(v.shape[-1] for v in accepted)
        starts = rng.integers(nd, size=(remaining, (nd + block - 1) // block))
        selected_dates = ((starts[..., None] + np.arange(block)) % nd).reshape(remaining, -1)[
            :, :nd
        ]
        values = np.asarray(
            [
                [
                    _evaluate(left[b][s], metric, selected_dates)
                    - _evaluate(right[b][s], metric, selected_dates)
                    for s in seeds
                ]
                for b in buckets
            ]
        )
        valid = np.isfinite(values).all((0, 1))
        accepted.append(values[:, :, valid])
        attempts += remaining
        if attempts > 100 * resamples:
            raise ValueError("too few defined bucket-calendar rate samples")
    values = np.concatenate(accepted, axis=-1)[:, :, :resamples]
    point_per_bucket = point.mean(1)
    bucket_draws = point_per_bucket[sampled_buckets].mean(1)
    calendar_draws = values.mean((0, 1))
    seed_draws = point[np.arange(nb)[None, :, None], sampled_seeds].mean((1, 2))
    crossed_fixed = values[
        np.arange(nb)[None, :, None], sampled_seeds, np.arange(resamples)[:, None, None]
    ].mean((1, 2))
    crossed_buckets = values[
        sampled_buckets[:, :, None], sampled_seeds, np.arange(resamples)[:, None, None]
    ].mean((1, 2))

    def ci(a):
        lo, hi = np.quantile(a, [0.025, 0.975])
        return dict(low=float(lo), high=float(hi))

    return dict(
        metric=metric,
        difference="left minus right",
        mean_difference=float(point.mean()),
        n_buckets=nb,
        n_seeds_per_bucket=ns,
        n_dates=nd,
        buckets=buckets,
        per_bucket_mean_difference={
            str(b): float(v) for b, v in zip(buckets, point_per_bucket, strict=False)
        },
        seed_bootstrap_95=ci(seed_draws),
        calendar_block_95=ci(calendar_draws),
        crossed_seed_calendar_95=ci(crossed_fixed),
        bucket_bootstrap_95=ci(bucket_draws),
        crossed_bucket_seed_calendar_95=ci(crossed_buckets),
        resamples=resamples,
        bootstrap_seed=seed,
        block_days=block_length,
        effective_block_days=block,
        undefined_date_draws_rejected=attempts - resamples,
        estimand="Equal buckets, then equal training seeds; original metric weighting inside each fit.",
        calendar_dependence="One common circular-block date sample across all buckets.",
    )
