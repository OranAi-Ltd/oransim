"""Execute the frozen protocol, retaining only aggregate results."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from features import load_features
from sklearn.model_selection import train_test_split

from models import coefficient_comparison, fitted_predict, manual_fit_predict, metrics

ROOT = Path(__file__).resolve().parents[3]
PROTOCOL = ROOT / "experiments/prelaunch/results/kuairand-response/protocol.json"

from verify import check


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1024 * 1024):
            h.update(block)
    return h.hexdigest()


def write_json(out, name, value):
    (out / name).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="KuaiRand-Pure CSV directory")
    parser.add_argument(
        "--out-dir", type=Path, default=ROOT / "outputs/prelaunch/kuairand-response"
    )
    args = parser.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(PROTOCOL.read_text())
    for key, filename in protocol["inputs"].items():
        if digest(args.data / filename) != protocol["input_sha256"][key]:
            raise ValueError(f"Unexpected KuaiRand-Pure file bytes: {filename}")
    write_json(out, "selfcheck.json", check())
    events, base, extra, count, click, joint, cold, no_history, audit = load_features(
        args.data, protocol
    )
    print("features ready", json.dumps(audit), flush=True)
    user_train, user_test = train_test_split(
        np.sort(events.user_id.unique()), test_size=0.2, random_state=42
    )
    user_test_mask = events.user_id.isin(user_test).to_numpy()
    time_test_mask = (events.date >= 20220506).to_numpy()
    split_masks = {"user_80_20": user_test_mask, "last_3_days": time_test_mask}
    metric_rows = []
    bin_rows = []
    cold_rows = []
    coefficient_rows = []
    split_info = {}
    fit_info = {}
    for split, test_mask in split_masks.items():
        train = np.flatnonzero(~test_mask)
        test = np.flatnonzero(test_mask)
        assert not np.intersect1d(train, test).size and len(train) + len(test) == len(events)
        overlapping_users = len(set(events.user_id.iloc[train]) & set(events.user_id.iloc[test]))
        if split == "user_80_20":
            assert overlapping_users == 0
        else:
            assert events.date.iloc[train].max() < events.date.iloc[test].min()
        nmax = int(count[train].max())
        base["fatigue"] = np.clip(np.log1p(count) / np.log1p(nmax), 0, 1) if nmax else 0.0
        split_info[split] = {
            "train_rows": len(train),
            "test_rows": len(test),
            "train_users": int(events.user_id.iloc[train].nunique()),
            "test_users": int(events.user_id.iloc[test].nunique()),
            "overlap_users": overlapping_users,
            "train_clicks": int(click[train].sum()),
            "test_clicks": int(click[test].sum()),
            "train_engages": int(joint[train].sum()),
            "test_engages": int(joint[test].sum()),
            "train_dates": [int(events.date.iloc[train].min()), int(events.date.iloc[train].max())],
            "test_dates": [int(events.date.iloc[test].min()), int(events.date.iloc[test].max())],
            "fatigue_train_max": nmax,
            "test_above_training_max": int((count[test] > nmax).sum()),
            "test_cos_zero_fraction": float(cold[test].mean()),
            "test_no_positive_tag_history_fraction": float(no_history[test].mean()),
            "train_membership_sha256": hashlib.sha256(train.astype("<i8").tobytes()).hexdigest(),
            "test_membership_sha256": hashlib.sha256(test.astype("<i8").tobytes()).hexdigest(),
        }
        fit_info[split] = {}
        for model in ["M0", "M0_prime", "M1", "M2"]:
            tick = time.perf_counter()
            if model in ["M0", "M0_prime"]:
                pc, pe, q, details = manual_fit_predict(
                    base, click, joint, train, test, protocol, model == "M0_prime"
                )
            else:
                pc, pe, q, details = fitted_predict(
                    base, extra, click, joint, train, test, protocol, model == "M2"
                )
            assert np.all(pe <= pc + 1e-14)
            details["elapsed_seconds"] = time.perf_counter() - tick
            fit_info[split][model] = details
            for target, y, p in [
                ("click", click[test], pc),
                ("engage", joint[test], pe),
                ("engage_conditional", joint[test][click[test] == 1], q[click[test] == 1]),
            ]:
                scores, bins = metrics(y, p)
                key = {"split": split, "model": model, "target": target}
                metric_rows.append({**key, **scores})
                bin_rows.extend([{**key, **b} for b in bins])
            if model in ["M0", "M1"]:
                for group, mask in [("cos_zero", cold[test]), ("cos_positive", ~cold[test])]:
                    for target, y, p in [("click", click[test], pc), ("engage", joint[test], pe)]:
                        scores, _ = metrics(y[mask], p[mask])
                        cold_rows.append(
                            {
                                "split": split,
                                "model": model,
                                "group": group,
                                "target": target,
                                "fraction": float(mask.mean()),
                                **scores,
                            }
                        )
            if model == "M1":
                coefficient_rows.extend(
                    [{"split": split, **row} for row in coefficient_comparison(details, protocol)]
                )
            print(split, model, "seconds", round(details["elapsed_seconds"], 2), flush=True)
            pd.DataFrame(metric_rows).to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(bin_rows).to_csv(out / "calibration_bins.csv", index=False)
    pd.DataFrame(cold_rows).to_csv(out / "cold_start_metrics.csv", index=False)
    pd.DataFrame(coefficient_rows).to_csv(out / "coefficients.csv", index=False)
    write_json(out, "audit.json", audit)
    write_json(out, "splits.json", split_info)
    write_json(out, "fits.json", fit_info)
    assert len(metric_rows) == 24 and len(coefficient_rows) == 26 and len(cold_rows) == 16
    validation = {
        "input_hashes_matched": True,
        "metrics_rows": len(metric_rows),
        "coefficient_rows": len(coefficient_rows),
        "cold_start_rows": len(cold_rows),
        "all_fits_converged": all(
            fit_info[s][m][h]["converged"]
            for s in split_info
            for m in ["M1", "M2"]
            for h in ["click", "engage_conditional"]
        ),
    }
    write_json(out, "validation.json", validation)


if __name__ == "__main__":
    main()
