"""Build prespecified bucket and rolling-window aggregate records from local logs."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import evaluate_population_readiness as kuai
import evaluate_retail_aggregation as retail
import numpy as np
import pandas as pd
import train_differentiable_market as market
from main_experiments.common import BASE, RealData, write_json
from oransim.research.dgd.world_model.differentiable_market import MarketConfig, MarketDay

PRIVATE = BASE / "outputs/dgd/runtime/study/datasets"
KUAI_SOURCE = BASE / "data/kuairand/KuaiRand-Pure/data"
RETAIL_SOURCE = BASE / "data/retail/raw.parquet"
KUAI_NAMES = (
    "log_standard_4_08_to_4_21_pure.csv",
    "log_standard_4_22_to_5_08_pure.csv",
    "log_random_4_22_to_5_08_pure.csv",
    "video_features_basic_pure.csv",
)
CACHE_VERSION = 1


def _required(paths):
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Required source files missing: " + "; ".join(missing))


@lru_cache(maxsize=12)
def _source_digest(name):
    path = Path(name)
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def _sources(paths):
    _required(paths)
    return {str(path.relative_to(BASE)): _source_digest(str(path)) for path in paths}


def _pack(key, split, config, intensity, rates, info):
    raw = {part: [day.to_dict() for day in days] for part, days in split.items()}
    if any(day.event_batch is not None for days in split.values() for day in days):
        raise ValueError("Only aggregate records are permitted")
    return dict(
        cache_version=CACHE_VERSION,
        key=key,
        raw=raw,
        config=asdict(config),
        base_log_intensity=np.asarray(intensity).tolist(),
        reference_rates=np.asarray(rates).tolist(),
        metadata=info,
    )


def _unpack(saved):
    if saved["cache_version"] != CACHE_VERSION:
        raise ValueError("Dataset cache version differs")
    cfg = saved["config"].copy()
    cfg["heads"] = tuple(cfg["heads"])
    cfg["history_feature_indices"] = tuple(cfg["history_feature_indices"])
    raw = saved["raw"]
    split = {part: [MarketDay.from_dict(day) for day in days] for part, days in raw.items()}
    data = RealData(
        saved["key"],
        raw,
        split,
        MarketConfig(**cfg),
        np.asarray(saved["base_log_intensity"]),
        np.asarray(saved["reference_rates"]),
    )
    data.metadata = saved["metadata"]
    return data


def _get_cached(path, sources):
    if not path.exists():
        return None
    saved = json.loads(path.read_text())
    if saved["metadata"]["source_sha256"] != sources:
        raise ValueError(f"Source files changed since dataset cache was built: {path}")
    return _unpack(saved)


@lru_cache(maxsize=1)
def _bucket_frames(bucket):
    _required([KUAI_SOURCE / name for name in KUAI_NAMES])
    return kuai.read_bucket(KUAI_SOURCE, bucket)


def load_bucket(bucket, window):
    """Use the original cohort/campaign builder, then aggregate-only lag features."""
    bucket = int(bucket)
    if bucket not in (2, 3, 4, 5, 6) or window not in ("standard", "random"):
        raise ValueError("A3 fixes buckets 2–6 and standard/random windows")
    key = f"kuairand/{window}/bucket{bucket}"
    cache = PRIVATE / f"kuairand-bucket{bucket}-{window}.json"
    sources = _sources([KUAI_SOURCE / name for name in KUAI_NAMES])
    cached = _get_cached(cache, sources)
    if cached is not None:
        return cached
    frames = _bucket_frames(bucket)
    split, intensity, rates, info, _, _ = market.prepare(frames, window, False)
    split = kuai.aggregate_records(split, intensity, rates)
    config = market.make_model(20260915, "joint_gaussian", intensity, rates).config
    expected = (
        {"train": 9, "validation": 7, "test": 10}
        if window == "standard"
        else {"train": 4, "validation": 3, "test": 7}
    )
    if {part: len(days) for part, days in split.items()} != expected:
        raise ValueError(f"Unexpected source date coverage for {key}")
    info.update(
        bucket=bucket,
        modulus=64,
        source_sha256=sources,
        cohort_reference_sizes=info["population_mass"],
        cohort_user_sizes=[int(round(value)) - 1 for value in info["population_mass"]],
        observation_units=5,
        cohorts=9,
        construction="read_bucket -> train_differentiable_market.prepare -> aggregate_records",
    )
    saved = _pack(key, split, config, intensity, rates, info)
    write_json(cache, saved, private=True)
    return _unpack(saved)


@lru_cache(maxsize=1)
def _retail_invoices():
    _required([RETAIL_SOURCE])
    return retail.invoices(RETAIL_SOURCE)


def load_rolling(year, offset):
    """Move all split boundaries, recomputing groups and basket thresholds."""
    year, offset = str(year), int(offset)
    if year not in ("2010", "2011") or offset not in (14, 28):
        raise ValueError("A7 fixes years 2010/2011 and offsets 14/28 days")
    key = f"retail/{year}/shift{offset}"
    cache = PRIVATE / f"retail-{year}-shift{offset}.json"
    sources = _sources([RETAIL_SOURCE])
    cached = _get_cached(cache, sources)
    if cached is not None:
        return cached
    shifted = {
        field: str((pd.Timestamp(value) + pd.Timedelta(days=offset)).date())
        for field, value in retail.WINDOWS[year].items()
    }
    frame, audit = _retail_invoices()
    if frame.date.min() > pd.Timestamp(shifted["warmup_start"]) or frame.date.max() < pd.Timestamp(
        shifted["test_end"]
    ):
        raise ValueError(f"Raw Retail records do not cover the shifted window: {key}")
    # A new in-memory key leaves the source module and original window entries unchanged.
    window_key = f"{year}-shift{offset}"
    retail.WINDOWS[window_key] = shifted
    try:
        split, intensity, rates, info, warm_totals = retail.prepare(frame, window_key)
    finally:
        del retail.WINDOWS[window_key]
    if {part: len(days) for part, days in split.items()} != {
        "train": 59,
        "validation": 14,
        "test": 17,
    }:
        raise ValueError(f"Unexpected split lengths for {key}")
    if len(warm_totals) != 31:
        raise ValueError("Retail warm-up must contain 31 calendar days")
    config = retail.make_model(20260915, "joint_gaussian", intensity, rates).config
    info.update(
        year=year,
        offset_days=offset,
        source_sha256=sources,
        source_invoice_audit=audit,
        warmup_daily_arrivals=warm_totals,
        construction="invoices -> prepare with all date boundaries shifted",
    )
    saved = _pack(key, split, config, intensity, rates, info)
    write_json(cache, saved, private=True)
    return _unpack(saved)
