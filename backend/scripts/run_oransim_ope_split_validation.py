"""Evaluate public OPE with frozen, disjoint policy-construction/evaluation sets.

This follow-up leaves the original baselines and manuscript artifacts unchanged.
See the output directory's protocol.md for the pre-result protocol.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import resource
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "outputs/prelaunch/ope"
METRICS = ("logging_mean", "ips", "snips", "dr", "switch_dr", "direct_method", "weight_mean", "ess")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def values_hash(values) -> str:
    return hashlib.sha256("\n".join(map(str, values)).encode()).hexdigest()


def chronological_split(
    frame: pd.DataFrame, time_col: str, by_dates: bool
) -> tuple[pd.DataFrame, pd.DataFrame]:
    ordered = (
        np.sort(frame[time_col].unique()) if by_dates else frame[time_col].sort_values().to_numpy()
    )
    if len(ordered) < 2:
        raise ValueError("chronological split needs at least two times")
    cutoff = ordered[len(ordered) // 2]
    train, test = (
        frame.loc[frame[time_col] < cutoff].copy(),
        frame.loc[frame[time_col] >= cutoff].copy(),
    )
    if train.empty or test.empty:
        raise ValueError("chronological split produced an empty partition")
    return train, test


def construct_policy(
    train: pd.DataFrame, catalog: np.ndarray, epsilon: float = 0.1, top_k: int = 10
) -> tuple[np.ndarray, list[int]]:
    if len(catalog) < top_k or len(np.unique(catalog)) != len(catalog):
        raise ValueError("catalog must be unique with at least top_k actions")
    counts = train.groupby("action").size().reindex(catalog, fill_value=0).to_numpy()
    if not train["action"].isin(catalog).all():
        raise ValueError("training actions outside fixed catalog")
    selected = np.lexsort((catalog, -counts))[:top_k]
    probabilities = np.full(len(catalog), epsilon / len(catalog))
    probabilities[selected] += (1.0 - epsilon) / top_k
    return probabilities, [int(x) for x in catalog[selected]]


def fit_rewards(
    train: pd.DataFrame, catalog: np.ndarray, positions: np.ndarray, alpha: float = 20.0
) -> np.ndarray:
    """Fit smoothed action-position means using construction rows only."""
    global_mean = float(train["reward"].mean())
    stats = train.groupby(["position", "action"])["reward"].agg(["sum", "count"])
    index = pd.MultiIndex.from_product([positions, catalog], names=["position", "action"])
    stats = stats.reindex(index, fill_value=0)
    return (
        (stats["sum"].to_numpy() + alpha * global_mean) / (stats["count"].to_numpy() + alpha)
    ).reshape(len(positions), len(catalog))


def metrics_from_sums(s: np.ndarray) -> np.ndarray:
    """Sufficient sums: n, w, w^2, wy, DR, SwitchDR, DM, y."""
    n, w, w2, wy, dr, switch, dm, reward = np.moveaxis(s, -1, 0)
    return np.stack(
        (reward / n, wy / n, wy / w, dr / n, switch / n, dm / n, w / n, w * w / w2), axis=-1
    )


def evaluate(
    test: pd.DataFrame,
    catalog: np.ndarray,
    positions: np.ndarray,
    policy: np.ndarray,
    rewards: np.ndarray,
    threshold: float,
    cluster: str,
    n_bootstrap: int,
    seed: int,
) -> dict:
    action = pd.Index(catalog).get_indexer(test["action"])
    position = pd.Index(positions).get_indexer(test["position"])
    if np.any(action < 0) or np.any(position < 0):
        raise ValueError("evaluation action/position outside prespecified catalog")
    propensity = test["propensity"].to_numpy(dtype=float)
    outcome = test["reward"].to_numpy(dtype=float)
    if not np.all(np.isfinite(propensity) & (propensity > 0) & (propensity <= 1)):
        raise ValueError("invalid logged propensity")
    weights = policy[action] / propensity
    model_logged = rewards[position, action]
    model_value = (rewards @ policy)[position]
    residual = weights * (outcome - model_logged)
    terms = np.column_stack(
        (
            np.ones(len(test)),
            weights,
            weights**2,
            weights * outcome,
            model_value + residual,
            model_value + np.where(weights <= threshold, residual, 0),
            model_value,
            outcome,
        )
    )
    group, labels = pd.factorize(test[cluster], sort=True)
    grouped = np.column_stack(
        [
            np.bincount(group, weights=terms[:, i], minlength=len(labels))
            for i in range(terms.shape[1])
        ]
    )
    sums = grouped.sum(axis=0)
    point = metrics_from_sums(sums)
    rng = np.random.default_rng(seed)
    bootstrap = np.empty((n_bootstrap, len(METRICS)))
    for b in range(n_bootstrap):
        selected = rng.integers(0, len(labels), size=len(labels))
        bootstrap[b] = metrics_from_sums(grouped[selected].sum(axis=0))
    metrics = {}
    for k, name in enumerate(METRICS):
        metrics[name] = {
            "estimate": float(point[k]),
            "ci95_low": float(np.quantile(bootstrap[:, k], 0.025)),
            "ci95_high": float(np.quantile(bootstrap[:, k], 0.975)),
            "bootstrap_se": float(bootstrap[:, k].std(ddof=1)),
        }
    return {
        "metrics": metrics,
        "rows": len(test),
        "observed_reward_sum": float(outcome.sum()),
        "bootstrap": {
            "replicates": n_bootstrap,
            "seed": seed,
            "cluster_column": cluster,
            "clusters": len(labels),
            "conditioning": "frozen construction data, target policy, fitted reward model, and logger propensities",
        },
        "diagnostics": {
            "weight_min": float(weights.min()),
            "weight_max": float(weights.max()),
            "propensity_min": float(propensity.min()),
            "propensity_max": float(propensity.max()),
            "catalog_actions_unobserved_in_evaluation": int(
                np.sum((policy > 0) & ~np.isin(catalog, test.action))
            ),
            "rows_residual_correction_switched_off": int((weights > threshold).sum()),
            "switch_threshold": threshold,
        },
    }


def split_description(frame: pd.DataFrame) -> dict:
    result = {
        "rows": len(frame),
        "reward_sum": float(frame.reward.sum()),
        "min_time": str(frame.time.min()),
        "max_time": str(frame.time.max()),
        "row_membership_sha256": values_hash(frame.row_id),
        "unique_actions": int(frame.action.nunique()),
        "positions": [int(x) for x in sorted(frame.position.unique())],
    }
    if "date" in frame:
        result.update(
            {
                "min_recorded_date": int(frame.date.min()),
                "max_recorded_date": int(frame.date.max()),
                "min_time_utc": str(pd.to_datetime(frame.time.min(), unit="ms", utc=True)),
                "max_time_utc": str(pd.to_datetime(frame.time.max(), unit="ms", utc=True)),
            }
        )
    return result


def run_pair(
    name: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
    catalog: np.ndarray,
    positions: np.ndarray,
    policy_train: pd.DataFrame,
    threshold: float,
    cluster: str,
    args: argparse.Namespace,
) -> dict:
    if np.intersect1d(train.row_id.to_numpy(), test.row_id.to_numpy()).size:
        raise ValueError("construction/evaluation row overlap")
    if np.intersect1d(policy_train.row_id.to_numpy(), test.row_id.to_numpy()).size:
        raise ValueError("policy-construction/evaluation row overlap")
    policy, greedy = construct_policy(policy_train, catalog)
    rewards = fit_rewards(train, catalog, positions)
    result = evaluate(
        test, catalog, positions, policy, rewards, threshold, cluster, args.bootstrap, args.seed
    )
    result.update(
        {
            "name": name,
            "construction": split_description(train),
            "evaluation": split_description(test),
            "policy": {
                "epsilon": 0.1,
                "top_k": 10,
                "greedy_raw_action_ids": greedy,
                "tie_break": "ascending raw action ID",
                "construction_rows": len(policy_train),
                "construction_membership_sha256": values_hash(policy_train.row_id),
                "probability_sum": float(policy.sum()),
                "catalog_size": len(catalog),
                "catalog_ids": [int(x) for x in catalog],
                "catalog_sha256": values_hash(catalog),
            },
            "reward_model": {
                "type": "construction-only action-position mean",
                "smoothing": 20.0,
                "unseen_cell_prediction": float(train.reward.mean()),
            },
        }
    )
    result["temporal_integrity"] = {
        "max_policy_construction_time": str(policy_train.time.max()),
        "evaluation_rows_at_or_before_last_construction": int(
            (test.time <= policy_train.time.max()).sum()
        ),
    }
    result["diagnostics"]["greedy_exposure_fraction"] = float(test.action.isin(greedy).mean())
    result["diagnostics"]["greedy_weight_mass_fraction"] = float(
        (test.loc[test.action.isin(greedy), "propensity"].rdiv(policy.max()).sum())
        / (
            pd.Series(policy, index=catalog).reindex(test.action).to_numpy()
            / test.propensity.to_numpy()
        ).sum()
    )
    print(
        f"{name}: train={len(train):,} test={len(test):,} SNIPS={result['metrics']['snips']['estimate']:.6f} mean_w={result['metrics']['weight_mean']['estimate']:.6f}",
        flush=True,
    )
    return result


def load_kuairand(path: Path, prefix: str) -> pd.DataFrame:
    raw = pd.read_csv(
        path, usecols=["user_id", "video_id", "date", "time_ms", "long_view", "is_rand", "tab"]
    )
    raw = raw.rename(columns={"video_id": "action", "long_view": "reward", "time_ms": "time"})
    raw["position"] = 0
    raw["row_id"] = [f"{prefix}:{i}" for i in range(len(raw))]
    return raw


def load_obd(path: Path, policy: str) -> pd.DataFrame:
    raw = pd.read_csv(
        path, usecols=["timestamp", "item_id", "position", "click", "propensity_score"]
    )
    raw = raw.rename(
        columns={
            "timestamp": "time",
            "item_id": "action",
            "click": "reward",
            "propensity_score": "propensity",
        }
    )
    raw["time"] = pd.to_datetime(raw.time, utc=True)
    raw["row_id"] = [f"obd-{policy}:{i}" for i in range(len(raw))]
    return raw


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--kuairand", type=Path, default=ROOT / "data/kuairand/raw/KuaiRand-Pure/KuaiRand-Pure/data"
    )
    parser.add_argument("--obd", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()
    if args.bootstrap < 2:
        parser.error("at least two bootstrap replicates required")
    started = datetime.now(timezone.utc).isoformat()
    tick = time.perf_counter()
    source_paths = [Path(__file__)]
    catalog_path = args.kuairand / "video_features_basic_pure.csv"
    catalog = np.sort(pd.read_csv(catalog_path, usecols=["video_id"]).video_id.to_numpy())
    if len(catalog) != 7583:
        raise ValueError("KuaiRand Pure candidate catalog must contain 7,583 videos")
    random_path = args.kuairand / "log_random_4_22_to_5_08_pure.csv"
    history_path = args.kuairand / "log_standard_4_08_to_4_21_pure.csv"
    source_paths += [catalog_path, random_path, history_path]
    random = load_kuairand(random_path, "kr-random")
    if not random.is_rand.eq(1).all():
        raise ValueError("random log contains non-random rows")
    random["propensity"] = 1.0 / len(catalog)
    train, test = chronological_split(random, "date", by_dates=True)
    experiments = [
        run_pair(
            "kuairand_random_temporal",
            train,
            test,
            catalog,
            np.array([0]),
            train,
            100,
            "user_id",
            args,
        )
    ]
    strict_test = test.loc[test.time > train.time.max()].copy()
    experiments.append(
        run_pair(
            "kuairand_random_strict_temporal",
            train,
            strict_test,
            catalog,
            np.array([0]),
            train,
            100,
            "user_id",
            args,
        )
    )
    history = load_kuairand(history_path, "kr-standard-history")
    if history.time.max() >= random.time.min():
        raise ValueError("historical construction overlaps random evaluation time")
    experiments.append(
        run_pair(
            "kuairand_historical_policy",
            history,
            random,
            catalog,
            np.array([0]),
            history,
            100,
            "user_id",
            args,
        )
    )
    del train, test, history, random
    obd = {}
    catalogs = []
    for logger in ("random", "bts"):
        path = args.obd / logger / "all/all.csv"
        cp = path.with_name("item_context.csv")
        source_paths += [path, cp]
        catalogs.append(np.sort(pd.read_csv(cp, usecols=["item_id"]).item_id.to_numpy()))
        obd[logger] = chronological_split(load_obd(path, logger), "time", by_dates=False)
    if not np.array_equal(*catalogs):
        raise ValueError("OBD raw item catalogs differ")
    common_train = pd.concat([obd[k][0] for k in ("random", "bts")], ignore_index=True)
    for logger in ("random", "bts"):
        train, test = obd[logger]
        experiments.append(
            run_pair(
                f"obd_{logger}_common_policy",
                train,
                test,
                catalogs[0],
                np.array([1, 2, 3]),
                common_train,
                5,
                "time",
                args,
            )
        )
        strict_test = test.loc[test.time > common_train.time.max()].copy()
        experiments.append(
            run_pair(
                f"obd_{logger}_strict_temporal",
                train,
                strict_test,
                catalogs[0],
                np.array([1, 2, 3]),
                common_train,
                5,
                "time",
                args,
            )
        )
    payload = {
        "study": "public_ope_independent_policy_construction_v1",
        "experiments": experiments,
        "sources": [
            {"path": str(p), "sha256": sha256(p), "bytes": p.stat().st_size} for p in source_paths
        ],
        "propensity_source_note": "KuaiRand 原论文 Section 3.2 说明随机插入时从 7,583 个候选视频均匀抽样，并筛除随机曝光不足 10 条的用户（https://jiawei-chen.github.io/paper/kuairand.pdf）。因此本实验沿用随机插入行条件下的 1/7583；原 CSV 没有逐行倾向概率。Pure 的序列历史不完整，行级样本已受用户筛选；当前复核不能从公开字段重建所有服务端候选资格与时间规则。官方 README：https://github.com/chongminggao/KuaiRand 。OBD 使用记录的 propensity_score 与原始 position，符合 https://github.com/st-tech/zr-obp/blob/master/obp/dataset/real.py 。",
        "execution": {
            "started_utc": started,
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": time.perf_counter() - tick,
            "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            "user_cpu_seconds": resource.getrusage(resource.RUSAGE_SELF).ru_utime,
            "system_cpu_seconds": resource.getrusage(resource.RUSAGE_SELF).ru_stime,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    rows = []
    for result in experiments:
        for metric, values in result["metrics"].items():
            rows.append(
                {
                    "experiment": result["name"],
                    "construction_rows": result["construction"]["rows"],
                    "evaluation_rows": result["evaluation"]["rows"],
                    "metric": metric,
                    **values,
                }
            )
    pd.DataFrame(rows).to_csv(args.out / "summary.csv", index=False)
    print(
        f"Completed {len(experiments)} experiments in {payload['execution']['elapsed_seconds']:.2f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
