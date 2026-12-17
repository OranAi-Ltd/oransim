"""Diagnose the KuaiRand random log's candidate pool behind the OPE mean-weight departure.

Uses the construction/evaluation split of run_oransim_ope_split_validation.py
(first half of recorded dates for construction; evaluation after the last
construction event) and asks whether per-video exposure counts in the random
log match uniform sampling from the 7,583-video catalog.

"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/kuairand/raw/KuaiRand-Pure/KuaiRand-Pure/data"
DEFAULT_OUT = ROOT / "outputs/prelaunch/kuairand-pool"
EPS, TOP_K = 0.1, 10


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def top_k(counts: np.ndarray, catalog: np.ndarray) -> np.ndarray:
    return np.lexsort((catalog, -counts))[:TOP_K]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--null-draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()
    tick = time.perf_counter()

    video_path = args.data / "video_features_basic_pure.csv"
    log_path = args.data / "log_random_4_22_to_5_08_pure.csv"
    videos = pd.read_csv(
        video_path, usecols=["video_id", "upload_dt", "visible_status", "video_type"]
    )
    catalog = np.sort(videos.video_id.to_numpy())
    K = len(catalog)
    log = pd.read_csv(
        log_path, usecols=["user_id", "video_id", "date", "time_ms", "is_rand", "tab"]
    )
    assert log.is_rand.eq(1).all() and K == 7583

    dates = np.sort(log.date.unique())
    cutoff = dates[len(dates) // 2]
    construction = log[log.date < cutoff]
    evaluation = log[log.date >= cutoff]
    strict = evaluation[evaluation.time_ms > construction.time_ms.max()]

    def per_video(frame):
        return frame.groupby("video_id").size().reindex(catalog, fill_value=0).to_numpy()

    full_c, cons_c, eval_c = per_video(log), per_video(construction), per_video(strict)

    # 1. Dispersion of per-video counts under uniform multinomial sampling.
    mean, var = full_c.mean(), full_c.var(ddof=1)
    chi2 = float(((full_c - mean) ** 2 / mean).sum())
    dispersion = {
        "rows": int(len(log)),
        "catalog": K,
        "videos_observed": int((full_c > 0).sum()),
        "mean_count": float(mean),
        "variance": float(var),
        "dispersion_index": float(var / mean),
        "uniform_expected_dispersion": 1 - 1 / K,
        "chi2": chi2,
        "chi2_df": K - 1,
        "chi2_p_upper": float(stats.chi2.sf(chi2, K - 1)),
        "rate_cv": float(np.sqrt(max(var - mean, 0)) / mean),
        "min_count": int(full_c.min()),
        "max_count": int(full_c.max()),
    }

    # 2. Persistence between construction and evaluation halves.
    persistence = {
        "construction_rows": int(len(construction)),
        "evaluation_rows": int(len(strict)),
        "pearson_r": float(stats.pearsonr(cons_c, eval_c)[0]),
        "spearman_rho": float(stats.spearmanr(cons_c, eval_c)[0]),
    }

    # 3. Top-10 selected on construction and their evaluation share.
    sel = top_k(cons_c, catalog)
    ratio = eval_c[sel].sum() / (len(strict) * TOP_K / K)
    implied_weight = EPS + (1 - EPS) * ratio
    top = {
        "greedy_ids": [int(x) for x in catalog[sel]],
        "construction_counts": [int(x) for x in cons_c[sel]],
        "evaluation_counts": [int(x) for x in eval_c[sel]],
        "evaluation_share_over_uniform": float(ratio),
        "implied_mean_weight": float(implied_weight),
        "construction_expected_per_video": float(len(construction) / K),
        "evaluation_expected_per_video": float(len(strict) / K),
    }

    # 4. Null: uniform sampling with the same row counts.
    rng = np.random.default_rng(args.seed)
    null_ratio, null_r = np.empty(args.null_draws), np.empty(args.null_draws)
    p = np.full(K, 1 / K)
    for b in range(args.null_draws):
        c = rng.multinomial(len(construction), p)
        e = rng.multinomial(len(strict), p)
        s = top_k(c, catalog)
        null_ratio[b] = e[s].sum() / (len(strict) * TOP_K / K)
        null_r[b] = np.corrcoef(c, e)[0, 1]
    null = {
        "draws": args.null_draws,
        "seed": args.seed,
        "mean_weight_null_mean": float(EPS + (1 - EPS) * null_ratio.mean()),
        "mean_weight_null_q025": float(EPS + (1 - EPS) * np.quantile(null_ratio, 0.025)),
        "mean_weight_null_q975": float(EPS + (1 - EPS) * np.quantile(null_ratio, 0.975)),
        "mean_weight_null_p_upper": float((EPS + (1 - EPS) * null_ratio >= implied_weight).mean()),
        "pearson_null_q975": float(np.quantile(null_r, 0.975)),
        "pearson_null_max": float(null_r.max()),
    }

    # 5. Candidate availability over time: upload dates and visibility.
    videos = videos.set_index("video_id").reindex(catalog)
    upload = pd.to_datetime(videos.upload_dt, errors="coerce")
    first_seen = log.groupby("video_id").date.min().reindex(catalog)
    log_start = pd.to_datetime(str(dates[0]), format="%Y%m%d")
    cutoff_day = pd.to_datetime(str(cutoff), format="%Y%m%d")
    late = (upload >= log_start).to_numpy()
    after_cut = (upload >= cutoff_day).to_numpy()
    by_upload = []
    for label, mask in (
        ("uploaded_before_log", ~late),
        ("uploaded_in_construction_half", late & ~after_cut),
        ("uploaded_in_evaluation_half", after_cut),
    ):
        by_upload.append(
            {
                "group": label,
                "videos": int(mask.sum()),
                "mean_construction_count": float(cons_c[mask].mean()) if mask.any() else None,
                "mean_evaluation_count": float(eval_c[mask].mean()) if mask.any() else None,
            }
        )
    by_visible = (
        pd.DataFrame(
            {
                "visible_status": videos.visible_status.to_numpy(),
                "full": full_c,
                "cons": cons_c,
                "eval": eval_c,
            }
        )
        .groupby("visible_status", dropna=False)
        .agg(
            videos=("full", "size"),
            mean_full=("full", "mean"),
            mean_cons=("cons", "mean"),
            mean_eval=("eval", "mean"),
        )
        .reset_index()
    )
    per_date = (
        log.groupby("date")
        .agg(rows=("video_id", "size"), distinct_videos=("video_id", "nunique"))
        .reset_index()
    )
    availability = {
        "upload_date_missing": int(upload.isna().sum()),
        "by_upload_period": by_upload,
        "by_visible_status": json.loads(by_visible.to_json(orient="records")),
        "zero_in_construction_positive_in_evaluation": int(((cons_c == 0) & (eval_c > 0)).sum()),
        "positive_in_construction_zero_in_evaluation": int(((cons_c > 0) & (eval_c == 0)).sum()),
        "per_date": json.loads(per_date.to_json(orient="records")),
        "top10_upload_dates": [str(d.date()) if pd.notna(d) else None for d in upload.iloc[sel]],
        "top10_first_seen": [int(x) for x in first_seen.iloc[sel]],
    }

    # 6. Time-varying pool: a video is in the pool from its first to its last logged date.
    first = log.groupby("video_id").date.min().reindex(catalog).to_numpy()
    last = log.groupby("video_id").date.max().reindex(catalog).to_numpy()
    in_pool = np.array([(first <= d) & (last >= d) for d in dates])  # dates x catalog
    pool_size = in_pool.sum(axis=1)
    top_in_pool = in_pool[:, sel].sum(axis=1)
    expected_w = K * ((1 - EPS) * top_in_pool / TOP_K + EPS * pool_size / K) / pool_size
    eval_rows_by_date = strict.groupby("date").size().reindex(dates, fill_value=0).to_numpy()
    stable = (first <= dates[1]) & (last == dates[-1])
    sel_s = top_k(np.where(stable, cons_c, -1), catalog)
    ratio_s = eval_c[sel_s].sum() / eval_c[stable].sum() / (TOP_K / stable.sum())
    rs = np.empty(args.null_draws)
    for b in range(args.null_draws):
        c = rng.multinomial(len(construction), p)
        e = rng.multinomial(len(strict), p)
        rs[b] = stats.spearmanr(c, e)[0]
    restricted = {
        "pool_definition": "first to last logged date of each video",
        "pool_size_by_date": {int(d): int(n) for d, n in zip(dates, pool_size, strict=False)},
        "videos_leaving_before_last_date": int((last < dates[-1]).sum()),
        "videos_entering_after_second_date": int((first > dates[1]).sum()),
        "pool_adjusted_expected_mean_weight": float(
            (expected_w * eval_rows_by_date).sum() / eval_rows_by_date.sum()
        ),
        "stable_videos": int(stable.sum()),
        "stable_dispersion_index": float(full_c[stable].var(ddof=1) / full_c[stable].mean()),
        "stable_pearson_r": float(stats.pearsonr(cons_c[stable], eval_c[stable])[0]),
        "stable_spearman_rho": float(stats.spearmanr(cons_c[stable], eval_c[stable])[0]),
        "stable_top10_share_over_uniform": float(ratio_s),
        "stable_implied_mean_weight": float(EPS + (1 - EPS) * ratio_s),
        "spearman_null_q975": float(np.quantile(rs, 0.975)),
    }
    # Observed weights with date-specific pool propensities 1/|pool_d| (diagnostic only).
    reward = pd.read_csv(log_path, usecols=["long_view"]).long_view.to_numpy()[strict.index]
    policy = np.full(K, EPS / K)
    policy[sel] += (1 - EPS) / TOP_K
    a = pd.Index(catalog).get_indexer(strict.video_id)
    d = pd.Index(dates).get_indexer(strict.date)
    # Overlap under the daily pool: target probability on videos outside each evaluation day's pool.
    mass_out = np.array([policy[~in_pool[i]].sum() for i in range(len(dates))])
    eval_days = np.unique(d)
    restricted["top10_in_pool_every_evaluation_date"] = bool(in_pool[eval_days][:, sel].all())
    restricted["target_mass_outside_day_pool_mean_over_evaluation_rows"] = float(mass_out[d].mean())
    restricted["target_mass_outside_day_pool_range_over_evaluation_dates"] = [
        float(mass_out[eval_days].min()),
        float(mass_out[eval_days].max()),
    ]
    for name, prop in (("catalog", np.full(len(strict), 1 / K)), ("date_pool", 1 / pool_size[d])):
        w = policy[a] / prop
        restricted[f"observed_mean_weight_{name}_propensity"] = float(w.mean())
        restricted[f"snips_{name}_propensity"] = float((w * reward).sum() / w.sum())

    payload = {
        "study": "kuairand_random_log_candidate_pool_v1",
        "split": {
            "cutoff_date": int(cutoff),
            "construction_dates": [int(dates[0]), int(dates[len(dates) // 2 - 1])],
            "evaluation_filter": "time_ms after last construction event",
        },
        "dispersion": dispersion,
        "persistence": persistence,
        "top10": top,
        "uniform_null": null,
        "availability": availability,
        "time_varying_pool": restricted,
        "sources": [
            {"path": p.name, "sha256": sha256(p)} for p in (video_path, log_path, Path(__file__))
        ],
        "execution": {
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": time.perf_counter() - tick,
        },
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: payload[k]
                for k in ("dispersion", "persistence", "top10", "uniform_null", "time_varying_pool")
            },
            indent=1,
        )
    )
    print(
        json.dumps(
            {k: v for k, v in availability.items() if k != "per_date"}, indent=1, ensure_ascii=False
        )
    )
    print(per_date.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
