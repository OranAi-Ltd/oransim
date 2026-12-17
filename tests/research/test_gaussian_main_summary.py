"""Independent estimand checks for paired seed and calendar uncertainty."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend/scripts/dgd"))
from main_experiments.summarize import paired_interval, summarize


def score(nll, events, errors=None):
    errors = errors if errors is not None else list(np.arange(len(nll)) + 1.0)
    return dict(
        metrics=dict(
            joint_nll=float(np.dot(nll, events) / sum(events)), arrival_mae=float(np.mean(errors))
        ),
        daily=[
            dict(
                origin=f"2026-01-{index+1:02}",
                target=f"2026-01-{index+1:02}",
                events=float(events[index]),
                joint_nll=float(value),
                arrival_abs_error=float(errors[index]),
            )
            for index, value in enumerate(nll)
        ],
    )


def test_event_weighted_nll_and_equal_day_mae_are_distinct():
    first = {1: score([1.0, 3.0], [90, 10], [2.0, 4.0]), 2: score([2.0, 4.0], [90, 10], [4.0, 8.0])}
    second = {seed: score([0.0, 0.0], [90, 10], [0.0, 0.0]) for seed in first}
    nll = paired_interval(first, second, "joint_nll", 1, resamples=100)
    mae = paired_interval(first, second, "arrival_mae", 1, resamples=100)
    assert nll["mean_difference"] == pytest.approx(1.7)
    assert mae["mean_difference"] == pytest.approx(4.5)
    assert nll["paired_seed_differences"] == pytest.approx({"1": 1.2, "2": 2.2})
    assert nll == paired_interval(first, second, "joint_nll", 1, resamples=100)


def test_identical_models_and_single_origin_do_not_imply_calendar_evidence():
    runs = {1: score([1.0], [20]), 2: score([3.0], [20])}
    result = paired_interval(runs, runs, "joint_nll", 7, resamples=100)
    for name in ("seed_bootstrap_95", "calendar_block_95", "crossed_seed_calendar_95"):
        assert result[name] == dict(low=0.0, high=0.0, degenerate=True)
    assert result["single_origin"] and result["effective_block_days"] == 1
    with pytest.raises(ValueError, match="identical nonempty seed"):
        paired_interval(runs, {1: runs[1]}, "joint_nll", 1)
    changed = {1: score([1.0], [20]), 2: score([3.0], [21])}
    with pytest.raises(ValueError, match="weights differ"):
        paired_interval(runs, changed, "joint_nll", 1)


def test_summary_keeps_deterministic_history_as_one_run(tmp_path):
    jobs = []
    for model, offset in [("joint_gaussian", 0.0), ("gru", 1.0)]:
        for seed in (1, 2):
            job = dict(
                id=f"{model}/{seed}", experiment="C2C4", key="kuairand/tiny", model=model, seed=seed
            )
            jobs.append(job)
            path = tmp_path / "scores" / f"{job['id']}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(dict(horizons={"1": score([1.0 + offset, 2.0 + offset], [90, 10])}))
            )
    (tmp_path / "jobs.json").write_text(json.dumps(jobs))
    (tmp_path / "history").mkdir()
    (tmp_path / "history/kuairand_tiny.json").write_text(
        json.dumps(dict(training_history=dict(horizons={"1": score([1.0, 2.0], [90, 10])})))
    )
    result = summarize(tmp_path)
    stat = result["core"]["kuairand/tiny"]["training_history"]["1"]["joint_nll"]
    assert stat == dict(mean=1.1, sd=0.0, n=1, deterministic=True)
    paired = json.loads((tmp_path / "paired-intervals.json").read_text())["comparisons"]
    history = [
        row
        for row in paired
        if row["comparator"] == "training_history" and row["metric"] == "joint_nll"
    ][0]
    assert history["n_seeds"] == 2 and history["deterministic_comparator"]
    assert history["mean_difference"] == 0.0


def test_controlled_and_full_fit_resource_schemas_produce_artifacts(tmp_path):
    job = dict(
        id="controlled/choice/gaussian/1/direct_mlp",
        experiment="C5",
        task="choice",
        teacher="gaussian",
        model="direct_mlp",
        seed=1,
    )
    (tmp_path / "jobs.json").write_text(json.dumps([job]))
    path = tmp_path / "scores" / f"{job['id']}.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            dict(
                joint_kl=0.1,
                kl=0.1,
                share_mae=0.03,
                high_order=dict(joint_kl=0.11, share_mae=0.031),
                oracle=[[0.5, 0.5]],
            )
        )
    )
    resource = dict(
        job=dict(id="C1/real/tiny/gru/fit", key="tiny", model="gru", operation="fit", kind="real"),
        dimensions=dict(days=3, cells=2, heads=2),
        scope="Single complete fit.",
        median_seconds=2.0,
        rss_peak_bytes=300 * 2**20,
        allocated_trainable=15,
        fit=dict(epochs=160, selected_epoch=80, process_seconds=1.9, hit_epoch_cap=False),
    )
    (tmp_path / "resources").mkdir()
    (tmp_path / "resources/tiny.json").write_text(json.dumps(resource))
    result = summarize(tmp_path)
    assert (
        result["controlled"]["controlled/choice/gaussian"]["direct_mlp"]["high_order_joint_kl"][
            "mean"
        ]
        == 0.11
    )
    for artifact in (
        "controlled-summary.tsv",
        "serial-fit-resources.tsv",
        "figures/controlled-oracle.pdf",
        "figures/serial-fit-resources.png",
    ):
        assert (tmp_path / artifact).stat().st_size > 0
