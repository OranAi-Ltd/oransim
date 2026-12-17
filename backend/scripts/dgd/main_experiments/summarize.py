"""Summaries and paired uncertainty for frozen Reference 2026 experiment scores.

Intervals describe the observed finite test windows and training seeds. Calendar
resampling does not create independent datasets or establish external validity.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

RESAMPLES = 5000
BOOTSTRAP_SEED = 20260926
DAILY_METRICS = {
    "joint_nll": "joint_nll",
    "arrival_mae": "arrival_abs_error",
    "action_mae": "action_abs_error",
    "conditional_action_mae": "conditional_action_abs_error",
}


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def _tsv(path, rows):
    if not rows:
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value) if isinstance(value, (dict, list)) else value
                    for key, value in row.items()
                }
            )


def _finite(value, context):
    if isinstance(value, dict):
        for key, child in value.items():
            _finite(child, f"{context}/{key}")
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _finite(child, f"{context}/{index}")
    elif isinstance(value, (int, float)) and not np.isfinite(value):
        raise ValueError(f"nonfinite value at {context}")


def _stats(values, deterministic=False):
    values = np.asarray(values, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("summary requires a nonempty finite sample")
    return dict(
        mean=float(values.mean()),
        sd=0.0 if deterministic else (float(values.std(ddof=1)) if len(values) > 1 else None),
        n=len(values),
    )


def _scalar_metrics(metrics):
    _finite(metrics, "metrics")
    return {
        key: value
        for key, value in metrics.items()
        if isinstance(value, (float, int)) and not isinstance(value, bool)
    }


def paired_interval(
    left: dict,
    right: dict,
    metric: str,
    block_length: int,
    resamples: int = RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    """Paired DGD-minus-comparator intervals from seed -> horizon score mappings.

    NLL is the event-weighted mean over sampled dates within each training seed;
    count MAE is the equal-date mean. All model comparisons retain the same dates,
    seeds and event counts. Resampling a deterministic comparator never creates
    new comparator runs: callers repeat its one fixed score for the DGD seeds.
    """
    if set(left) != set(right) or not left:
        raise ValueError("paired intervals require identical nonempty seed sets")
    seeds = sorted(left)
    field = DAILY_METRICS[metric]
    reference_dates, reference_events, differences = None, None, []
    for training_seed in seeds:
        first, second = left[training_seed], right[training_seed]
        date_pairs = [(row["origin"], row["target"]) for row in first["daily"]]
        other_dates = [(row["origin"], row["target"]) for row in second["daily"]]
        if not date_pairs or len(set(date_pairs)) != len(date_pairs) or date_pairs != other_dates:
            raise ValueError("paired daily rows must have identical unique origins and targets")
        if reference_dates is None:
            reference_dates = date_pairs
        if date_pairs != reference_dates:
            raise ValueError("calendar rows differ across seeds")
        events = np.asarray([row["events"] for row in first["daily"]], dtype=float)
        other_events = np.asarray([row["events"] for row in second["daily"]], dtype=float)
        if (
            not np.isfinite(events).all()
            or np.any(events < 0)
            or not np.array_equal(events, other_events)
        ):
            raise ValueError("paired event weights differ or are invalid")
        if reference_events is None:
            reference_events = events
        if not np.array_equal(events, reference_events):
            raise ValueError("event weights differ across seeds")
        a = np.asarray([row[field] for row in first["daily"]], dtype=float)
        b = np.asarray([row[field] for row in second["daily"]], dtype=float)
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("paired metric contains missing or nonfinite values")
        weights = events if metric == "joint_nll" else np.ones_like(events)
        if weights.sum() <= 0:
            raise ValueError("joint NLL requires positive test event count")
        for values, source in ((a, first), (b, second)):
            reconstructed = float(np.dot(values, weights) / weights.sum())
            if not np.isclose(reconstructed, source["metrics"][metric], rtol=1e-9, atol=1e-10):
                raise ValueError(f"daily rows do not reconstruct aggregate {metric}")
        differences.append(a - b)
    differences = np.asarray(differences)
    n_seeds, n_dates = differences.shape
    weights = reference_events if metric == "joint_nll" else np.ones(n_dates)
    per_seed = (differences * weights).sum(1) / weights.sum()
    observed = float(per_seed.mean())
    rng = np.random.default_rng(seed)
    sampled_seeds = rng.integers(n_seeds, size=(resamples, n_seeds))
    block = min(block_length, n_dates)
    starts = rng.integers(n_dates, size=(resamples, (n_dates + block - 1) // block))
    sampled_dates = ((starts[..., None] + np.arange(block)) % n_dates).reshape(resamples, -1)[
        :, :n_dates
    ]
    sampled_weights = weights[sampled_dates]
    denominators = sampled_weights.sum(1)
    if np.any(denominators <= 0):
        raise ValueError("bootstrap contains a date sample with zero events; NLL is undefined")
    seed_draws = per_seed[sampled_seeds].mean(1)
    daily_average = differences.mean(0)
    date_draws = (daily_average[sampled_dates] * sampled_weights).sum(1) / denominators
    joint_values = differences[sampled_seeds[:, :, None], sampled_dates[:, None, :]].mean(1)
    joint_draws = (joint_values * sampled_weights).sum(1) / denominators

    def interval(draws):
        lo, hi = np.quantile(draws, [0.025, 0.975])
        return dict(
            low=float(lo), high=float(hi), degenerate=bool(np.isclose(lo, hi, rtol=0, atol=1e-14))
        )

    return dict(
        metric=metric,
        difference="joint_gaussian minus comparator",
        mean_difference=observed,
        paired_seed_differences={str(s): float(d) for s, d in zip(seeds, per_seed, strict=False)},
        n_seeds=n_seeds,
        n_dates=n_dates,
        events=float(reference_events.sum()),
        seed_bootstrap_95=interval(seed_draws),
        calendar_block_95=interval(date_draws),
        crossed_seed_calendar_95=interval(joint_draws),
        requested_block_days=block_length,
        effective_block_days=block,
        resamples=resamples,
        bootstrap_seed=seed,
        single_origin=n_dates == 1,
        calendar_window_no_longer_than_block=n_dates <= block_length,
        calendar_inference="Exploratory resampling of this finite fixed test window; no independent dataset evidence.",
        weighting=(
            "event-weighted dates within each seed, then equal seeds"
            if metric == "joint_nll"
            else "equal forecast origins within each seed, then equal seeds"
        ),
    )


def _group_key(job):
    return (
        job["experiment"],
        job["key"],
        job["model"],
        job.get("components"),
        job.get("quadrature"),
        tuple(job.get("order") or ()),
    )


def summarize(out: Path) -> dict:
    """Experiment calculations."""
    out = Path(out)
    jobs = json.loads((out / "jobs.json").read_text())
    protocol_path = out / "protocol.json"
    epoch_cap = (
        json.loads(protocol_path.read_text()).get("policy", {}).get("epochs")
        if protocol_path.exists()
        else None
    )
    grouped, controlled_runs, selections, capacity = defaultdict(list), defaultdict(list), [], []
    missing, unsupported, resources = [], [], []
    core_runs = defaultdict(lambda: defaultdict(dict))
    for original_job in jobs:
        job = dict(original_job)
        if "key" not in job and job["experiment"] == "C5":
            job["key"] = f"controlled/{job['task']}/{job['teacher']}"
        score_path, selection_path = (
            out / "scores" / f"{job['id']}.json",
            out / "selections" / f"{job['id']}.json",
        )
        if score_path.exists():
            score = json.loads(score_path.read_text())
            _finite(score, job["id"])
            if "horizons" in score:
                grouped[_group_key(job)].append((job, score))
                if job["experiment"] == "C2C4":
                    core_runs[job["key"]][job["model"]][job["seed"]] = score
            elif job["experiment"] == "C5":
                controlled_runs[(job["key"], job["model"])].append((job, score))
            else:
                unsupported.append(job["id"])
        else:
            missing.append(job["id"])
        if selection_path.exists():
            selection = json.loads(selection_path.read_text())
            _finite(selection, f"selection/{job['id']}")
            row = dict(
                id=job["id"],
                experiment=job["experiment"],
                key=job["key"],
                model=job["model"],
                seed=job["seed"],
                components=job.get("components"),
                quadrature=job.get("quadrature"),
                order=job.get("order"),
                parameters=selection.get("parameters"),
                train_seconds=selection.get("train_seconds"),
                selected_epoch=selection.get("selected_epoch"),
                epochs_run=selection.get("epochs_run", selection.get("epochs")),
                validation=selection.get("validation", selection.get("validation_objective")),
                width=selection.get("width"),
                lr=selection.get("lr"),
                hit_epoch_cap=selection.get("hit_epoch_cap"),
            )
            if (
                row["hit_epoch_cap"] is None
                and epoch_cap is not None
                and row["epochs_run"] is not None
            ):
                row["hit_epoch_cap"] = row["epochs_run"] == epoch_cap
            selections.append(row)
            for candidate in selection.get("candidates", []):
                if candidate.get("width") is None:
                    continue
                capacity.append(
                    {
                        **{key: row[key] for key in ("id", "experiment", "key", "model", "seed")},
                        **{
                            key: candidate.get(key)
                            for key in (
                                "width",
                                "lr",
                                "parameters",
                                "validation",
                                "selected_epoch",
                                "epochs_run",
                                "train_seconds",
                            )
                        },
                    }
                )
    summary_rows, core, sensitivity = [], {}, {"C6": [], "C7": []}
    for group, entries in sorted(grouped.items(), key=lambda item: str(item[0])):
        experiment, key, model, components, quadrature, order = group
        horizons = set(entries[0][1]["horizons"])
        if any(set(score["horizons"]) != horizons for _, score in entries):
            raise ValueError(f"horizon coverage differs within {group}")
        for horizon in sorted(horizons, key=int):
            values = [
                _scalar_metrics(score["horizons"][horizon]["metrics"]) for _, score in entries
            ]
            if any(set(value) != set(values[0]) for value in values):
                raise ValueError(f"metric coverage differs within {group}")
            for metric in values[0]:
                stat = _stats([value[metric] for value in values])
                row = dict(
                    experiment=experiment,
                    key=key,
                    model=model,
                    components=components,
                    quadrature=quadrature,
                    order=list(order) or None,
                    horizon=int(horizon),
                    metric=metric,
                    **stat,
                )
                summary_rows.append(row)
                if experiment == "C2C4":
                    core.setdefault(key, {}).setdefault(model, {}).setdefault(horizon, {})[
                        metric
                    ] = stat
                elif experiment in sensitivity:
                    sensitivity[experiment].append(row)
    controlled = {}
    for (key, model), entries in sorted(controlled_runs.items()):
        values = []
        for job, score in entries:
            scalars = _scalar_metrics(score)
            scalars.update(
                {
                    f"high_order_{metric}": value
                    for metric, value in _scalar_metrics(score.get("high_order", {})).items()
                }
            )
            values.append(scalars)
        if any(set(value) != set(values[0]) for value in values):
            raise ValueError(f"controlled metric coverage differs within {key}/{model}")
        model_summary = controlled.setdefault(key, {}).setdefault(model, {})
        for metric in values[0]:
            stat = _stats([value[metric] for value in values])
            model_summary[metric] = stat
            summary_rows.append(
                dict(experiment="C5", key=key, model=model, horizon=0, metric=metric, **stat)
            )
    # The default-order reference uses the same seed subset as the permutations.
    # Its ten-seed core average would mix seed and ordering effects in the figure.
    sensitivity_reference = []
    for key in sorted({job["key"] for job in jobs if job["experiment"] == "C6"}):
        seeds = {job["seed"] for job in jobs if job["experiment"] == "C6" and job["key"] == key}
        runs = core_runs[key].get("joint_gaussian", {})
        if not seeds.issubset(runs):
            continue
        horizon_sets = [set(runs[seed]["horizons"]) for seed in seeds]
        if any(value != horizon_sets[0] for value in horizon_sets):
            raise ValueError("default order reference has inconsistent horizons")
        for horizon in sorted(horizon_sets[0], key=int):
            metrics = [
                _scalar_metrics(runs[seed]["horizons"][horizon]["metrics"])
                for seed in sorted(seeds)
            ]
            for metric in metrics[0]:
                row = dict(
                    experiment="C6_reference",
                    key=key,
                    model="joint_gaussian",
                    horizon=int(horizon),
                    metric=metric,
                    **_stats([value[metric] for value in metrics]),
                )
                sensitivity_reference.append(row)
                summary_rows.append(row)
    comparisons = []
    for key, models in sorted(core_runs.items()):
        history_path = out / "history" / f"{key.replace('/', '_')}.json"
        history = json.loads(history_path.read_text()) if history_path.exists() else {}
        _finite(history, f"history/{key}")
        for model, score in history.items():
            core.setdefault(key, {}).setdefault(model, {})
            for horizon, result in score["horizons"].items():
                core[key][model][horizon] = {
                    metric: {**_stats([value], deterministic=True), "deterministic": True}
                    for metric, value in _scalar_metrics(result["metrics"]).items()
                }
                for metric, stat in core[key][model][horizon].items():
                    summary_rows.append(
                        dict(
                            experiment="history",
                            key=key,
                            model=model,
                            horizon=int(horizon),
                            metric=metric,
                            **stat,
                        )
                    )
        if "joint_gaussian" not in models:
            continue
        dgd = models["joint_gaussian"]
        comparators = {
            model: (runs, False) for model, runs in models.items() if model != "joint_gaussian"
        }
        comparators.update(
            {model: ({seed: score for seed in dgd}, True) for model, score in history.items()}
        )
        for model, (runs, deterministic) in sorted(comparators.items()):
            if set(runs) != set(dgd):
                raise ValueError(f"incomplete paired seeds for {key}/{model}")
            horizons = set(next(iter(dgd.values()))["horizons"])
            for horizon in sorted(horizons, key=int):
                left = {seed: score["horizons"][horizon] for seed, score in dgd.items()}
                right = {seed: score["horizons"][horizon] for seed, score in runs.items()}
                shared_metrics = set(next(iter(left.values()))["metrics"]) & set(
                    next(iter(right.values()))["metrics"]
                )
                for metric in DAILY_METRICS:
                    if metric in shared_metrics:
                        interval = paired_interval(
                            left, right, metric, 7 if key.startswith("retail") else 3
                        )
                        comparisons.append(
                            dict(
                                key=key,
                                comparator=model,
                                horizon=int(horizon),
                                deterministic_comparator=deterministic,
                                **interval,
                            )
                        )
    for path in sorted((out / "resources").rglob("*.json")):
        resource = json.loads(path.read_text())
        _finite(resource, str(path))
        resources.append(resource)
    result = dict(
        core=core,
        controlled=controlled,
        metrics=summary_rows,
        sensitivity=sensitivity,
        sensitivity_reference=sensitivity_reference,
        selections=selections,
        resources=resources,
        completeness=dict(
            expected_jobs=len(jobs), missing_scores=missing, nonstandard_score_schemas=unsupported
        ),
        uncertainty="Real-data seed SD measures optimization variability; controlled-task seed SD also includes generated observation/context variation. Bootstrap intervals are exploratory for the fixed test windows.",
    )
    _write_json(out / "summary.json", result)
    _write_json(
        out / "paired-intervals.json",
        dict(
            resamples=RESAMPLES,
            seed=BOOTSTRAP_SEED,
            interpretation="Differences are DGD minus comparator.",
            comparisons=comparisons,
        ),
    )
    _tsv(out / "metrics.tsv", summary_rows)
    _tsv(out / "selections.tsv", selections)
    _tsv(out / "capacity-validation.tsv", capacity)
    _tsv(out / "sensitivity.tsv", sensitivity["C6"] + sensitivity["C7"] + sensitivity_reference)
    _tsv(out / "controlled-summary.tsv", [row for row in summary_rows if row["experiment"] == "C5"])
    _tsv(out / "paired-intervals.tsv", comparisons)
    _plots(out, summary_rows, selections, capacity, resources)
    return result


def _plots(out, rows, selections, capacity, resources):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "savefig.bbox": "tight",
        }
    )
    figure_dir = out / "figures"
    figure_dir.mkdir(exist_ok=True)

    def save(fig, name):
        for extension in ("png", "pdf"):
            fig.savefig(figure_dir / f"{name}.{extension}", dpi=180)
        plt.close(fig)

    panels = sorted({(row["key"], row["model"]) for row in capacity})
    if panels:
        fig, axes = plt.subplots(
            (len(panels) + 1) // 2, 2, figsize=(10, 2.7 * ((len(panels) + 1) // 2)), squeeze=False
        )
        for ax, (key, model) in zip(axes.flat, panels, strict=False):
            candidates = [row for row in capacity if (row["key"], row["model"]) == (key, model)]
            for lr in sorted({row["lr"] for row in candidates}):
                xs, ys, errors = [], [], []
                for width in sorted({row["width"] for row in candidates}):
                    chosen = [
                        row for row in candidates if row["lr"] == lr and row["width"] == width
                    ]
                    values = np.asarray([row["validation"] for row in chosen])
                    xs.append(chosen[0]["parameters"])
                    ys.append(values.mean())
                    errors.append(values.std(ddof=1) if len(values) > 1 else 0.0)
                ax.errorbar(xs, ys, yerr=errors, marker="o", capsize=2, label=f"lr={lr:g}")
            ax.set(
                xscale="log",
                xlabel="Trainable parameters",
                ylabel="Validation objective",
                title=f"{key}: {model}",
            )
            ax.legend(frameon=False)
        for ax in list(axes.flat)[len(panels) :]:
            ax.set_visible(False)
        fig.suptitle("DeepAR capacity and validation selection (mean ± seed SD)")
        fig.tight_layout()
        save(fig, "capacity-validation")
    costs = defaultdict(list)
    for row in selections:
        if (
            row["experiment"] == "C2C4"
            and row["parameters"] is not None
            and row["train_seconds"] is not None
        ):
            costs[(row["key"], row["model"])].append(row)
    cost_rows = []
    for (key, model), values in sorted(costs.items()):
        cost_rows.append(
            dict(
                key=key,
                model=model,
                n=len(values),
                parameters_mean=float(np.mean([row["parameters"] for row in values])),
                selection_seconds_mean=float(np.mean([row["train_seconds"] for row in values])),
                selection_seconds_sd=(
                    float(np.std([row["train_seconds"] for row in values], ddof=1))
                    if len(values) > 1
                    else None
                ),
                selected_epoch_mean=float(np.mean([row["selected_epoch"] for row in values])),
            )
        )
    _tsv(out / "parameter-cost.tsv", cost_rows)
    keys = sorted({row["key"] for row in cost_rows})
    if keys:
        fig, axes = plt.subplots(1, len(keys), figsize=(4 * len(keys), 3.8), squeeze=False)
        for ax, key in zip(axes.flat, keys, strict=False):
            for row in cost_rows:
                if row["key"] == key:
                    ax.scatter(row["parameters_mean"], row["selection_seconds_mean"], s=25)
                    ax.annotate(
                        row["model"],
                        (row["parameters_mean"], row["selection_seconds_mean"]),
                        fontsize=6,
                        xytext=(3, 3),
                        textcoords="offset points",
                    )
            ax.set(
                xscale="log",
                yscale="log",
                xlabel="Selected parameters (mean)",
                ylabel="Full selection wall time (s)",
                title=key,
            )
        fig.suptitle("Observed fitting cost; DeepAR includes its complete candidate grid")
        fig.tight_layout()
        save(fig, "parameter-cost")
    for experiment, name in [("C6", "behavior-order"), ("C7", "components-quadrature")]:
        selected = [
            row
            for row in rows
            if row["experiment"] == experiment
            and row["horizon"] == 1
            and row["metric"] == "joint_nll"
        ]
        keys = sorted({row["key"] for row in selected})
        if not keys:
            continue
        fig, axes = plt.subplots(1, len(keys), figsize=(4 * len(keys), 3.5), squeeze=False)
        for ax, key in zip(axes.flat, keys, strict=False):
            values = [row for row in selected if row["key"] == key]
            if experiment == "C6":
                values.sort(key=lambda row: str(row["order"]))
                ax.errorbar(
                    range(len(values)),
                    [row["mean"] for row in values],
                    yerr=[row["sd"] or 0 for row in values],
                    fmt="o",
                    capsize=3,
                )
                ax.set_xticks(
                    range(len(values)),
                    ["".join(map(str, row["order"])) for row in values],
                    rotation=55,
                    fontsize=7,
                )
                ax.set_xlabel("Behavior permutation (zero-based)")
            else:
                for quadrature in sorted({row["quadrature"] for row in values}):
                    chosen = sorted(
                        (row for row in values if row["quadrature"] == quadrature),
                        key=lambda row: row["components"],
                    )
                    ax.errorbar(
                        [row["components"] for row in chosen],
                        [row["mean"] for row in chosen],
                        yerr=[row["sd"] or 0 for row in chosen],
                        marker="o",
                        capsize=2,
                        label=f"Q={quadrature}",
                    )
                ax.set_xlabel("Mixture components K")
                ax.legend(frameon=False)
            reference = [
                row
                for row in rows
                if experiment == "C6"
                and row["experiment"] == "C6_reference"
                and row["key"] == key
                and row["model"] == "joint_gaussian"
                and row["horizon"] == 1
                and row["metric"] == "joint_nll"
            ]
            if reference:
                ax.axhline(reference[0]["mean"], color="0.5", linestyle="--", linewidth=1)
            ax.set(ylabel="Test joint NLL (mean ± seed SD)", title=key)
        fig.tight_layout()
        save(fig, name)
    controlled_rows = [
        row for row in rows if row["experiment"] == "C5" and row["metric"] == "joint_kl"
    ]
    keys = sorted({row["key"] for row in controlled_rows})
    if keys:
        fig, axes = plt.subplots(1, len(keys), figsize=(4.5 * len(keys), 4), squeeze=False)
        for ax, key in zip(axes.flat, keys, strict=False):
            values = sorted(
                (row for row in controlled_rows if row["key"] == key), key=lambda row: row["model"]
            )
            ax.bar(
                range(len(values)),
                [row["mean"] for row in values],
                yerr=[row["sd"] or 0 for row in values],
                capsize=3,
                color="#467a9f",
            )
            ax.set_xticks(
                range(len(values)),
                [row["model"] for row in values],
                rotation=50,
                ha="right",
                fontsize=7,
            )
            ax.set(ylabel="Oracle joint KL (mean ± seed SD)", title=key.replace("controlled/", ""))
        fig.suptitle("Known-teacher response predictions; independent controlled task fits")
        fig.tight_layout()
        save(fig, "controlled-oracle")
    synthetic = [row for row in resources if row.get("job", {}).get("kind") == "synthetic"]
    resource_rows = []
    for row in resources:
        job, dimensions = row["job"], row["dimensions"]
        resource_rows.append(
            dict(
                id=job["id"],
                key=job["key"],
                model=job["model"],
                operation=job["operation"],
                median_seconds=row["median_seconds"],
                peak_rss_mib=row["rss_peak_bytes"] / 2**20,
                allocated_trainable=row["allocated_trainable"],
                scope=row["scope"],
                fit_epochs=(row.get("fit") or {}).get("epochs"),
                fit_selected_epoch=(row.get("fit") or {}).get("selected_epoch"),
                fit_process_seconds=(row.get("fit") or {}).get("process_seconds"),
                fit_hit_epoch_cap=(row.get("fit") or {}).get("hit_epoch_cap"),
                **dimensions,
            )
        )
    _tsv(out / "resources.tsv", resource_rows)
    full_fits = [row for row in resource_rows if row["operation"] == "fit"]
    _tsv(out / "serial-fit-resources.tsv", full_fits)
    if full_fits:
        keys = sorted({row["key"] for row in full_fits})
        fig, axes = plt.subplots(2, len(keys), figsize=(3.5 * len(keys), 6), squeeze=False)
        for column, key in enumerate(keys):
            values = sorted(
                (row for row in full_fits if row["key"] == key), key=lambda row: row["model"]
            )
            for axis, metric, label in (
                (axes[0, column], "median_seconds", "Full fit wall time (s)"),
                (axes[1, column], "peak_rss_mib", "Process peak RSS (MiB)"),
            ):
                axis.bar(range(len(values)), [row[metric] for row in values], color="#467a9f")
                axis.set_xticks(
                    range(len(values)),
                    [row["model"] for row in values],
                    rotation=40,
                    ha="right",
                    fontsize=7,
                )
                axis.set(ylabel=label, title=key)
        fig.suptitle(
            "Serial complete fits at fixed architecture; RSS includes interpreter and libraries"
        )
        fig.tight_layout()
        save(fig, "serial-fit-resources")
    if synthetic:
        fig, axes = plt.subplots(2, 2, figsize=(9, 6.5))
        for column, sweep in enumerate(("heads", "quadrature")):
            for operation in sorted({row["job"]["operation"] for row in synthetic}):
                selected = sorted(
                    (
                        row
                        for row in synthetic
                        if sweep in row["job"].get("sweep", [])
                        and row["job"]["operation"] == operation
                    ),
                    key=lambda row: row["job"][sweep],
                )
                xs = [row["job"][sweep] for row in selected]
                axes[0, column].plot(
                    xs, [row["median_seconds"] for row in selected], marker="o", label=operation
                )
                axes[1, column].plot(
                    xs,
                    [row["rss_peak_bytes"] / 2**20 for row in selected],
                    marker="o",
                    label=operation,
                )
            axes[0, column].set(ylabel="Full sequence time (s)", yscale="log")
            axes[1, column].set(
                ylabel="Process peak RSS (MiB)",
                xlabel=(
                    "Binary behavior dimensions H" if sweep == "heads" else "Nodes per component Q"
                ),
            )
            axes[0, column].legend(frameon=False)
        fig.suptitle("Serial CPU architecture microbenchmarks; RSS includes Python and PyTorch")
        fig.tight_layout()
        save(fig, "resource-scaling")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    summarize(parser.parse_args().out)
