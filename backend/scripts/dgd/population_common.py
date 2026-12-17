"""Data loading, cohort construction and record helpers shared by the DGD scripts."""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit

BASE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(BASE / "backend"))
from oransim.research.dgd.world_model.population_loop import (
    LoopConfig,
    PopulationWorldLoop,
    WorldAction,
)
from oransim.research.dgd.world_model.population_panel import PopulationWorldPanel

HEADS = ["is_click", "long_view", "is_like", "is_follow", "is_comment", "is_forward", "is_hate"]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def read_data(path, divisor):
    names = [
        "log_standard_4_08_to_4_21_pure.csv",
        "log_standard_4_22_to_5_08_pure.csv",
        "log_random_4_22_to_5_08_pure.csv",
    ]
    frames = []
    for name in names:
        frame = (
            pd.read_csv(
                path / name, usecols=["user_id", "video_id", "time_ms", "date", "tab", *HEADS]
            )
            .query("tab == 1")
            .copy()
        )
        chosen = {
            int(u)
            for u in frame.user_id.unique()
            if int.from_bytes(hashlib.sha256(str(int(u)).encode()).digest()[:8], "big") % divisor
            == 0
        }
        frame = frame[frame.user_id.isin(chosen)].copy()
        # Source date buckets overlap in absolute time. Derive a single monotone
        # calendar from event timestamps, so memory never consumes a future row.
        frame["date"] = (
            pd.to_datetime(frame.time_ms, unit="ms", utc=True)
            .dt.tz_convert("Asia/Shanghai")
            .dt.tz_localize(None)
            .dt.normalize()
        )
        frames.append(frame)
    metadata = pd.read_csv(
        path / "video_features_basic_pure.csv", usecols=["video_id", "au" "thor_id"]
    ).rename(columns={"au" "thor_id": "creator_id"})
    for i, frame in enumerate(frames):
        frames[i] = frame.merge(
            metadata, on="video_id", how="left", validate="many_to_one"
        ).sort_values(["date", "time_ms"], kind="stable")
    return frames


def initialize(frame, history, warmup_end, options):
    warmup = frame[frame.date <= warmup_end].copy()
    segments, _ = fit_segments(history)
    top = warmup.creator_id.value_counts().head(4).index.tolist()
    mapping = {creator: f"campaign_{i}" for i, creator in enumerate(top)}
    campaigns = [*mapping.values(), "campaign_other"]
    frame = frame.copy()
    frame["campaign"] = frame.creator_id.map(mapping).fillna("campaign_other")
    frame["group"] = frame.user_id.map(segments).fillna(8).astype(int)
    warmup = frame[frame.date <= warmup_end]
    users = segments.value_counts().reindex(range(9), fill_value=0).to_numpy(float) + 1
    q = users / users.sum()
    global_rate = (warmup[HEADS].sum().to_numpy() + 0.5) / (len(warmup) + 1)
    worlds = {}
    actions = {}
    for campaign in campaigns:
        local = warmup[warmup.campaign == campaign]
        nk = local.groupby("group").is_click.agg(["sum", "size"]).reindex(range(9), fill_value=0)
        rate = (nk["sum"].to_numpy() + 20 * global_rate[0]) / (nk["size"].to_numpy() + 20)
        counts = nk["size"].to_numpy() + 1
        mix = counts / counts.sum()
        cfg = LoopConfig(
            base_arrivals=max(1.0, float((local.date == warmup_end).sum())),
            population_size=float(users.sum()),
            novelty_decay=0,
            response_retention=0.99,
            response_process_variance=0.005,
            selection_process_variance=0.03,
            arrival_process_variance=0,
            recommendation_gain=0,
            fatigue_selection_gain=0,
            momentum_arrival_gain=0,
            social_gain=0,
            fatigue_gain=0,
            mixture_gain=0,
        )
        worlds[campaign] = PopulationWorldLoop(
            q,
            np.full((9, 2), 0.5),
            logit(rate)[:, None] + np.array([-0.4, 0.4]),
            np.full((9, 2), 0.1),
            cfg,
        )
        actions[campaign] = WorldAction(np.zeros(9), np.log(mix / q))
    panel = PopulationWorldPanel(worlds, HEADS, global_rate, **options)
    # Warmup is entirely before the first evaluated/training event. It supplies
    # population priors and persistent history, without double-filtering counts.
    for row in warmup.itertuples(index=False):
        panel.memory.observe(
            str(row.user_id),
            row.campaign,
            float(row.time_ms) / 1000,
            [getattr(row, h) for h in HEADS],
        )
        panel.users[str(row.user_id)] = int(row.group)
    panel.last_timestamp = float(
        (warmup_end + pd.Timedelta(days=1)).tz_localize("Asia/Shanghai").timestamp()
    )
    # KuaiRand log timestamps are checked rather than inferred from row position.
    after = frame[frame.date > warmup_end]
    if len(after) and after.time_ms.min() / 1000 < panel.last_timestamp:
        raise ValueError("date partition disagrees with event timestamps")
    return panel, actions, frame


def fit_segments(history: pd.DataFrame) -> tuple[pd.Series, dict]:
    """Fit fixed 4 response x 2 exposure quantiles on pre-intervention logs."""
    stats = history.groupby("user_id").is_click.agg(["sum", "size"])
    global_rate = (stats["sum"].sum() + 0.5) / (stats["size"].sum() + 1)
    rate = (stats["sum"] + 20 * global_rate) / (stats["size"] + 20)
    rate_edges = np.unique(np.quantile(rate, [0.25, 0.5, 0.75]))
    volume_edges = np.unique(np.quantile(stats["size"], [0.5]))
    labels = pd.Series(
        np.searchsorted(rate_edges, rate, side="right") * 2
        + np.searchsorted(volume_edges, stats["size"], side="right"),
        index=stats.index,
    )
    return labels, {
        "rate_quantile_edges": rate_edges.tolist(),
        "exposure_quantile_edges": volume_edges.tolist(),
        "training_users": len(stats),
        "known_groups": 8,
        "cold_start_group": 8,
        "smoothing_exposures": 20,
    }


def fit_log_trend(series, start, end):
    z = np.log1p(np.asarray(series, float))
    delta = np.diff(z)
    indices = np.arange(max(start, 2), end)
    x = np.column_stack([np.ones(len(indices)), delta[indices - 2]])
    y = delta[indices - 1]
    return np.linalg.solve(x.T @ x + np.diag([0.0, 1.0]), x.T @ y)


def baseline_paths(history, horizon, trend):
    history = list(np.asarray(history, float))
    if len(history) < 7:
        raise ValueError("seven observed days required for all matched baselines")
    seasonal = history.copy()
    linear = history.copy()
    for _ in range(horizon):
        seasonal.append(seasonal[-7])
        change = trend[0] + trend[1] * (np.log1p(linear[-1]) - np.log1p(linear[-2]))
        linear.append(float(np.expm1(np.clip(np.log1p(linear[-1]) + change, 0, 20))))
    return {
        "last_value": np.repeat(history[-1], horizon),
        "weekly_naive": np.array(seasonal[-horizon:]),
        "ridge_log_trend": np.array(linear[-horizon:]),
    }


SLOTS = {
    "kuairand/standard": "kuairand/standard/aggregate/records.json",
    "kuairand/random": "kuairand/random/aggregate/records.json",
    "retail/2010": "retail/2010/records.json",
    "retail/2011": "retail/2011/records.json",
}


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def extract_records(raw):
    result = {}
    ordered_dates = []
    for split in ["train", "validation", "test"]:
        values = []
        if not raw[split]:
            raise ValueError(f"{split} split must be nonempty")
        for record in raw[split]:
            patterns = np.asarray(record["patterns"], dtype=float)
            if (
                patterns.ndim != 2
                or np.any(~np.isfinite(patterns))
                or np.any(patterns < 0)
                or np.any(patterns != np.floor(patterns))
            ):
                raise ValueError("joint pattern counts must be finite nonnegative integers")
            stamp = date.fromisoformat(record["date"])
            ordered_dates.append(stamp)
            values.append({"date": stamp.isoformat(), "count": int(patterns.sum())})
        result[split] = values
    if any(
        b - a != timedelta(days=1) for a, b in zip(ordered_dates, ordered_dates[1:], strict=False)
    ):
        raise ValueError("splits must jointly form consecutive increasing calendar days")
    return result
