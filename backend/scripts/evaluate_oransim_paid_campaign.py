"""Evaluate cached test predictions with creative-cluster bootstrap."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

TARGETS = ["engaged_view", "likes", "video_watched_2s"]


def quant(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))] if len(x) else [None, None]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, required=True, help="Authorized private evaluation tables"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    d = pd.read_pickle(args.input / "creative_daily.pkl")
    tr = d[(d.date <= "2026-10-28") & d.caption.notna()].copy()
    a = tr.groupby("ad_id").spend.sum()
    a = a[a > 0]
    te = pd.read_pickle(args.input / "test_predictions.pkl")
    nids = len(te.ad_id.unique())
    ids = pd.Index(sorted(te.ad_id.unique()))
    index = ids.get_indexer(te.ad_id)
    rng = np.random.default_rng(42)
    draws = rng.multinomial(nids, np.full(nids, 1 / nids), size=2000)
    results = []
    for target in TARGETS:
        for model in ["L0", "L1", "P", "R", "R+P"]:
            pred = model + "_" + target
            for level, keys in [("creative", ["ad_id"]), ("adgroup_day", ["adgroup_id", "date"])]:
                # Each row contributes to one creative cluster and one evaluation group.
                group = pd.MultiIndex.from_frame(te[keys])
                unique = pd.MultiIndex.from_frame(te[keys].drop_duplicates().sort_values(keys))
                gi = unique.get_indexer(group)
                actual = np.zeros((nids, len(unique)))
                forecast = np.zeros_like(actual)
                incidence = np.zeros_like(actual)
                np.add.at(actual, (index, gi), te[target].to_numpy())
                np.add.at(forecast, (index, gi), te[pred].to_numpy())
                incidence[index, gi] = 1
                ba = draws @ actual
                bp = draws @ forecast
                observed = actual.sum(axis=0)
                predicted = forecast.sum(axis=0)
                present = (draws @ incidence) > 0
                err = np.abs(bp - ba)
                count = draws.sum(axis=1) if level == "creative" else present.sum(axis=1)
                bmae = np.divide(
                    err.sum(axis=1), count, out=np.full(len(count), np.nan), where=count > 0
                )
                btot = ba.sum(axis=1)
                bwape = np.divide(
                    err.sum(axis=1), btot, out=np.full(len(count), np.nan), where=btot > 0
                )
                bratio = np.divide(
                    bp.sum(axis=1), btot, out=np.full(len(count), np.nan), where=btot > 0
                )
                row = {
                    "target": target,
                    "model": model,
                    "level": level,
                    "groups": len(unique),
                    "actual_total": float(observed.sum()),
                    "predicted_total": float(predicted.sum()),
                    "mae": float(np.abs(predicted - observed).mean()),
                    "mae_ci95": quant(bmae),
                    "relative_absolute_error": float(
                        np.abs(predicted - observed).sum() / observed.sum()
                    ),
                    "relative_absolute_error_ci95": quant(bwape),
                    "total_ratio": float(predicted.sum() / observed.sum()),
                    "total_ratio_ci95": quant(bratio),
                }
                if level == "creative":
                    row["spearman"] = (
                        float(spearmanr(observed, predicted).statistic)
                        if np.std(predicted) > 0 and np.std(observed) > 0
                        else None
                    )
                    bs = []
                    for draw in draws:
                        sampled = np.repeat(np.arange(nids), draw)
                        if np.std(predicted[sampled]) and np.std(observed[sampled]):
                            bs.append(spearmanr(observed[sampled], predicted[sampled]).statistic)
                    row["spearman_ci95"] = quant(bs)
                results.append(row)
    # Market comparison requires at least two markets with positive spend in the test window.
    market = te.groupby("market")[["spend", *TARGETS]].sum()
    market = market[market.spend > 0]
    payload = {
        "sample": {
            "training_rows": len(tr),
            "training_creatives": len(a),
            "test_rows": len(te),
            "test_creatives": nids,
            "test_adgroup_days": int(te.groupby(["adgroup_id", "date"]).ngroups),
            "test_positive_spend_market_combinations": len(market),
            "bootstrap_replicates": len(draws),
        },
        "C1": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps(payload["sample"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
