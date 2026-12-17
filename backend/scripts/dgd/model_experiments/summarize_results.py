"""Rebuild result tables and paired uncertainty from sealed score artifacts.

This module never fits or selects models. It reads only this run's score and
reference artifacts. Partial configurations remain visible with complete=False;
all intervals identify their actual paired seed count. Bucket inference is
emitted only when buckets 2--6 all have the three requested seeds. Retail
calendar windows with shifted starts are not pooled here.
"""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .statistics import BASE_METRICS, EXTENDED_METRICS, bucket_interval, paired_interval

CONFIG_FIELDS = (
    "channel",
    "scale_mode",
    "dimensions",
    "quadrature",
    "alpha",
    "learn_dispersion",
    "bucket",
    "offset",
    "components",
    "dispersion_mode",
    "dispersion_value",
    "initial_dispersion",
)
SEEDS = tuple(range(20260915, 20260925))
SMALL_SEEDS = SEEDS[:3]
HISTORIES = ("training_history", "last_history", "ewma_history")
ALL_METRICS = (*BASE_METRICS, *EXTENDED_METRICS)


def _json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _tsv(path, rows):
    columns = list(dict.fromkeys(k for row in rows for k in row))
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: (
                        json.dumps(v, ensure_ascii=False)
                        if isinstance(v, (dict, list, tuple))
                        else v
                    )
                    for k, v in row.items()
                }
            )
    temporary.replace(path)


def _descriptor(job, source):
    result = dict(
        suite="reference" if source == "references" else job.get("suite", "unknown"),
        key=job["key"],
        model=job["model"],
    )
    result.update({k: job[k] for k in CONFIG_FIELDS if k in job})
    return result


def _identity(descriptor):
    return json.dumps(descriptor, sort_keys=True, separators=(",", ":"))


def _read(out):
    groups, skipped = {}, []
    for source in ("scores", "references"):
        for path in sorted((out / source).glob("*.json")):
            record = json.loads(path.read_text())
            if "job" not in record or "horizons" not in record:
                skipped.append(str(path))
                continue
            job = record["job"]
            desc = _descriptor(job, source)
            key = _identity(desc)
            group = groups.setdefault(key, dict(descriptor=desc, runs={}, files={}))
            seed = int(job["seed"])
            if seed in group["runs"]:
                raise ValueError(f"duplicate score for configuration/seed: {path}")
            group["runs"][seed] = record
            group["files"][seed] = str(path.relative_to(out))
    return list(groups.values()), skipped


def _expected(group):
    d = group["descriptor"]
    if set(group["runs"]) == {0} or d["model"] in HISTORIES or d["suite"] == "A6-seasonal":
        return {0}
    return set(
        SMALL_SEEDS
        if d["suite"]
        in ("A3", "A4", "A4-discrete", "A4-sobol-replay", "A4-sobol64", "A5", "A5b", "A7")
        else SEEDS
    )


def _table(groups):
    metrics, pairs = [], []
    for group in groups:
        desc = group["descriptor"]
        horizons = sorted({h for run in group["runs"].values() for h in run["horizons"]}, key=int)
        for h in horizons:
            runs = {s: r["horizons"][h] for s, r in group["runs"].items() if h in r["horizons"]}
            names = sorted(set().union(*(r["metrics"] for r in runs.values())))
            for metric in names:
                samples = {
                    s: r["metrics"][metric]
                    for s, r in runs.items()
                    if isinstance(r["metrics"].get(metric), (float, int))
                    and not isinstance(r["metrics"].get(metric), bool)
                }
                if not samples:
                    continue
                values = np.asarray(list(samples.values()), dtype=float)
                if not np.isfinite(values).all():
                    raise ValueError(f"nonfinite score: {desc}/{h}/{metric}")
                metrics.append(
                    dict(
                        **desc,
                        horizon=int(h),
                        metric=metric,
                        mean=float(values.mean()),
                        sd=float(values.std(ddof=1)) if len(values) > 1 else None,
                        n=len(values),
                        deterministic=set(samples) == {0},
                        expected_n=len(_expected(group)),
                        complete=set(samples) == _expected(group),
                        seed_values={str(s): float(v) for s, v in samples.items()},
                        source_files=[group["files"][s] for s in samples],
                    )
                )
            with_pairs = {s: r for s, r in runs.items() if "pair_rate_mae_pp_each" in r["metrics"]}
            if not with_pairs:
                continue
            count = len(next(iter(with_pairs.values()))["metrics"]["pair_rate_mae_pp_each"])
            heads = int((1 + np.sqrt(1 + 8 * count)) / 2)
            labels = list(itertools.combinations(range(heads), 2))
            if len(labels) != count:
                raise ValueError("pair array length is not triangular")
            for index, (first, second) in enumerate(labels):
                samples = {
                    s: r["metrics"]["pair_rate_mae_pp_each"][index] for s, r in with_pairs.items()
                }
                values = np.asarray(list(samples.values()), dtype=float)
                if not np.isfinite(values).all():
                    raise ValueError("nonfinite pair score")
                pairs.append(
                    dict(
                        **desc,
                        horizon=int(h),
                        pair_index=index,
                        first_head=first,
                        second_head=second,
                        metric="pair_rate_mae_pp",
                        mean=float(values.mean()),
                        sd=float(values.std(ddof=1)) if len(values) > 1 else None,
                        n=len(values),
                        expected_n=len(_expected(group)),
                        complete=set(samples) == _expected(group),
                        seed_values=samples,
                        source_files=[group["files"][s] for s in samples],
                    )
                )
    return metrics, pairs


def _support(score, metric):
    if metric not in score["metrics"] or not score.get("daily"):
        return False
    fields = {
        "joint_nll": ["joint_nll", "events"],
        "arrival_mae": ["arrival_abs_error"],
        "action_mae": ["action_abs_error"],
        "conditional_action_mae": ["conditional_action_abs_error"],
        "brier_macro": ["brier_macro", "events"],
        "group_rate_mae_pp": ["group_rate_mae_pp_each", "group_rate_valid"],
        "pair_rate_mae_pp": ["pair_rate_mae_pp", "rate_valid"],
        "count_nb_nll": ["count_nb_nll"],
    }[metric]
    return all(
        all(field in row and row[field] is not None for field in fields) for row in score["daily"]
    )


def _paired_runs(left, right, requested=None):
    ls, rs = set(left["runs"]), set(right["runs"])
    if ls == {0} and rs == {0}:
        seeds = {0}
    elif ls == {0}:
        seeds = rs
    elif rs == {0}:
        seeds = ls
    else:
        seeds = ls & rs
    if requested is not None and seeds != {0}:
        seeds &= set(requested)
    return {s: (0 if ls == {0} else s, 0 if rs == {0} else s) for s in sorted(seeds)}


def _compare(left, right, suite, expected, omissions):
    paired = _paired_runs(left, right, expected)
    if not paired:
        omissions.append(
            dict(
                suite=suite,
                left=left["descriptor"],
                right=right["descriptor"],
                reason="no paired training seed",
            )
        )
        return []
    ld, rd = left["descriptor"], right["descriptor"]
    descriptor = dict(
        suite=suite,
        key=ld["key"],
        left_model=ld["model"],
        right_model=rd["model"],
        left_config=ld,
        right_config=rd,
    )
    descriptor.update({k: ld[k] for k in CONFIG_FIELDS if k in ld})
    identifier = hashlib.sha256(_identity(descriptor).encode()).hexdigest()[:16]
    horizon_keys = sorted(
        set().union(
            *(
                set(left["runs"][ls]["horizons"]) & set(right["runs"][rs]["horizons"])
                for ls, rs in paired.values()
            )
        ),
        key=int,
    )
    results = []
    for h in horizon_keys:
        present = {
            s: (ls, rs)
            for s, (ls, rs) in paired.items()
            if h in left["runs"][ls]["horizons"] and h in right["runs"][rs]["horizons"]
        }
        a = {s: left["runs"][ls]["horizons"][h] for s, (ls, rs) in present.items()}
        b = {s: right["runs"][rs]["horizons"][h] for s, (ls, rs) in present.items()}
        for metric in ALL_METRICS:
            if not all(_support(score, metric) for score in [*a.values(), *b.values()]):
                continue
            interval = paired_interval(a, b, metric, 7 if ld["key"].startswith("retail") else 3)
            expected_seeds = {0} if set(present) == {0} else set(expected)
            interval.update(
                **descriptor,
                comparison_id=identifier,
                horizon=int(h),
                deterministic_left=set(left["runs"]) == {0},
                deterministic_right=set(right["runs"]) == {0},
                expected_n=len(expected_seeds),
                complete=set(present) == expected_seeds,
                left_source_files=sorted({left["files"][ls] for ls, rs in present.values()}),
                right_source_files=sorted({right["files"][rs] for ls, rs in present.values()}),
            )
            results.append(interval)
    return results


def _comparisons(groups):
    references = {}
    actual = [g for g in groups if g["descriptor"]["suite"] != "reference"]
    omissions = []
    for group in groups:
        d = group["descriptor"]
        if d["suite"] == "reference":
            k = (d["key"], d["model"])
            if k in references:
                raise ValueError(f"multiple reference configurations for {k}")
            references[k] = group
    requested = []

    def ref_compare(group, model, suite, expected):
        key = (group["descriptor"]["key"], model)
        if key in references:
            requested.append((group, references[key], suite, expected))
        else:
            omissions.append(
                dict(
                    suite=suite,
                    left=group["descriptor"],
                    right_model=model,
                    reason="reference score not present",
                )
            )

    for group in actual:
        d = group["descriptor"]
        suite = d["suite"]
        if suite == "A1":
            ref_compare(group, "joint_gaussian", suite, SEEDS)
        elif suite == "A4":
            ref_compare(group, "joint_gaussian", suite, SMALL_SEEDS)
            ref_compare(group, "ewma_history", suite, SMALL_SEEDS)
            if d.get("dimensions") == 2:
                ref_compare(group, "joint_discrete", "A4-discrete", SMALL_SEEDS)
        elif suite == "A4-discrete":
            ref_compare(group, "joint_gaussian", suite, SMALL_SEEDS)
            ref_compare(group, "joint_discrete", suite, SMALL_SEEDS)
            gaussian = [
                g
                for g in actual
                if g["descriptor"]["suite"] == "A4"
                and g["descriptor"]["key"] == d["key"]
                and g["descriptor"]["model"] == "joint_gaussian"
                and g["descriptor"].get("dimensions") == 2
            ]
            if len(gaussian) > 1:
                raise ValueError(f'ambiguous d=2 Gaussian comparison for {d["key"]}')
            if gaussian:
                requested.append((group, gaussian[0], suite, SMALL_SEEDS))
            else:
                omissions.append(
                    dict(
                        suite=suite,
                        left=d,
                        right_model="joint_gaussian",
                        right_dimensions=2,
                        reason="d=2 Gaussian score not present",
                    )
                )
        elif suite in ("A4-sobol-replay", "A4-sobol64"):
            original = [
                g
                for g in actual
                if g["descriptor"]["suite"] == "A4"
                and g["descriptor"]["key"] == d["key"]
                and g["descriptor"]["model"] == "joint_gaussian"
                and g["descriptor"].get("dimensions") == 3
                and g["descriptor"].get("quadrature") == 9
            ]
            if len(original) > 1:
                raise ValueError(f'ambiguous d=3 Q=9 Gaussian comparison for {d["key"]}')
            if original:
                requested.append((group, original[0], suite, SMALL_SEEDS))
            else:
                omissions.append(
                    dict(
                        suite=suite,
                        left=d,
                        right_model="joint_gaussian",
                        right_dimensions=3,
                        right_quadrature=9,
                        reason="d=3 Q=9 Gaussian score not present",
                    )
                )
            if suite == "A4-sobol64":
                ref_compare(group, "joint_gaussian", suite, SMALL_SEEDS)
                ref_compare(group, "ewma_history", suite, SMALL_SEEDS)
        elif suite in ("A5", "A5b"):
            ref_compare(group, "joint_gaussian", suite, SMALL_SEEDS)
        elif suite == "A6-separated":
            ref_compare(group, "joint_gaussian", suite, SEEDS)
        elif suite == "A6-seasonal":
            ref_compare(group, "joint_gaussian", suite, SEEDS)
            history = next((m for m in HISTORIES if d["model"].endswith(m)), None)
            if history:
                ref_compare(group, history, suite, (0,))
    if any(g["descriptor"]["suite"] == "A1" for g in actual):
        for (key, model), group in references.items():
            if model == "no_dynamics":
                ref_compare(group, "joint_gaussian", "A1", SEEDS)
    # New datasets use their own fitted DGD and deterministic history scores.
    for suite, unit in (("A3", "bucket"), ("A7", "offset")):
        contexts = defaultdict(list)
        for group in actual:
            d = group["descriptor"]
            if d["suite"] == suite:
                contexts[(d["key"], d.get(unit))].append(group)
        for context, candidates in contexts.items():
            dgd = [g for g in candidates if g["descriptor"]["model"] == "joint_gaussian"]
            if len(dgd) > 1:
                raise ValueError(f"ambiguous DGD configuration at {suite}/{context}")
            if not dgd:
                omissions.append(dict(suite=suite, context=context, reason="DGD score not present"))
                continue
            for comparator in candidates:
                if comparator is not dgd[0]:
                    requested.append((dgd[0], comparator, suite, SMALL_SEEDS))
    results = []
    for left, right, suite, expected in requested:
        results.extend(_compare(left, right, suite, expected, omissions))
    return results, omissions


def _bucket_comparisons(groups, omissions):
    indexed = {}
    for group in groups:
        d = group["descriptor"]
        if d["suite"] == "A3":
            index = (d["key"], int(d["bucket"]), d["model"])
            if index in indexed:
                raise ValueError(f"multiple configurations at bucket comparison {index}")
            indexed[index] = group
    results = []
    for key in sorted({k for k, b, m in indexed}):
        models = sorted({m for k, b, m in indexed if k == key and m != "joint_gaussian"})
        for model in models:
            required = [(key, b, m) for b in range(2, 7) for m in ("joint_gaussian", model)]
            if any(x not in indexed for x in required):
                omissions.append(
                    dict(
                        suite="A3",
                        key=key,
                        right_model=model,
                        reason="bucket interval waits for all five buckets",
                    )
                )
                continue
            selected = {}
            complete = True
            for b in range(2, 7):
                left, right = indexed[key, b, "joint_gaussian"], indexed[key, b, model]
                paired = _paired_runs(left, right, SMALL_SEEDS)
                if set(paired) != set(SMALL_SEEDS):
                    complete = False
                    break
                selected[b] = (left, right, paired)
            if not complete:
                omissions.append(
                    dict(
                        suite="A3",
                        key=key,
                        right_model=model,
                        reason="bucket interval waits for three paired seeds per bucket",
                    )
                )
                continue
            horizons = sorted(
                set.intersection(
                    *(
                        set(group["runs"][s]["horizons"])
                        for left, right, paired in selected.values()
                        for ls, rs in paired.values()
                        for group, s in ((left, ls), (right, rs))
                    )
                ),
                key=int,
            )
            for h in horizons:
                a, b, afiles, bfiles = {}, {}, set(), set()
                for bucket, (left, right, paired) in selected.items():
                    a[bucket] = {
                        s: left["runs"][ls]["horizons"][h] for s, (ls, rs) in paired.items()
                    }
                    b[bucket] = {
                        s: right["runs"][rs]["horizons"][h] for s, (ls, rs) in paired.items()
                    }
                    afiles.update(left["files"][ls] for ls, rs in paired.values())
                    bfiles.update(right["files"][rs] for ls, rs in paired.values())
                for metric in ALL_METRICS:
                    if not all(
                        _support(v, metric)
                        for groupset in (a, b)
                        for byseed in groupset.values()
                        for v in byseed.values()
                    ):
                        continue
                    interval = bucket_interval(a, b, metric, 3)
                    interval.update(
                        suite="A3",
                        key=key,
                        horizon=int(h),
                        left_model="joint_gaussian",
                        right_model=model,
                        aggregation="five user buckets",
                        complete=True,
                        left_source_files=sorted(afiles),
                        right_source_files=sorted(bfiles),
                    )
                    results.append(interval)
    return results


def summarize(out=None):
    """Overwrite only generated summary files; safe to rerun after new suites."""
    if out is None:
        from .run import OUT

        out = OUT
    out = Path(out)
    groups, skipped = _read(out)
    metrics, pairs = _table(groups)
    intervals, omissions = _comparisons(groups)
    bucket_intervals = _bucket_comparisons(groups, omissions)
    _tsv(out / "metrics.tsv", metrics)
    _tsv(out / "pair-metrics.tsv", pairs)
    _tsv(out / "paired-intervals.tsv", intervals)
    _json(out / "paired-intervals.json", intervals)
    _tsv(out / "bucket-intervals.tsv", bucket_intervals)
    _json(out / "bucket-intervals.json", bucket_intervals)
    status = dict(
        utc=datetime.now(timezone.utc).isoformat(),
        configurations=len(groups),
        score_files=sum(len(g["runs"]) for g in groups),
        metric_rows=len(metrics),
        pair_rows=len(pairs),
        paired_interval_rows=len(intervals),
        bucket_interval_rows=len(bucket_intervals),
        partial_configurations=[
            dict(
                **g["descriptor"],
                available_seeds=sorted(g["runs"]),
                expected_seeds=sorted(_expected(g)),
            )
            for g in groups
            if set(g["runs"]) != _expected(g)
        ],
        missing_comparisons=omissions,
        skipped_non_score_json=skipped,
        uncertainty=dict(
            resamples=5000, seed=20260926, calendar_blocks={"kuairand": 3, "retail": 7}
        ),
        artifacts=[
            "metrics.tsv",
            "pair-metrics.tsv",
            "paired-intervals.tsv",
            "paired-intervals.json",
            "bucket-intervals.tsv",
            "bucket-intervals.json",
        ],
        no_retail_offset_pooling=True,
    )
    _json(out / "summary-status.json", status)
    return status


if __name__ == "__main__":
    print(json.dumps(summarize(), ensure_ascii=False))
