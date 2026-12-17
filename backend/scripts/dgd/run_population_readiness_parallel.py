#!/usr/bin/env python3
"""Run the frozen readiness protocol with independent seed jobs on three CPUs."""

import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import torch

BASE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(BASE / "backend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_population_readiness import (
    MarketDay,
    aggregate_records,
    baselines,
    comparator,
    fit_market,
    load_comparison,
    multi_step,
    prepare,
    read_bucket,
    save_comparison,
    score_days,
    summarize,
    write,
)

OUT = BASE / "outputs/dgd/results/data-preparation/kuairand"
PRIVATE = BASE / "outputs/dgd/runtime/data-preparation/kuairand"


def run_job(policy, regime, seed, protocol, info, logintensity, rates):
    import numpy as np

    torch.set_num_threads(1)
    private = PRIVATE / policy / regime
    raw = json.loads((private / "records.json").read_text())
    split = {k: [MarketDay.from_dict(d) for d in v] for k, v in raw.items()}
    fitted = {}
    selected = {}
    for variant in protocol["regimes"][regime]:
        print(f"{policy} {regime} {seed} {variant}: fitting", flush=True)
        model = comparator(seed, variant, np.array(logintensity), np.array(rates))
        start = time.perf_counter()
        state, fit = fit_market(
            model,
            split["train"],
            split["validation"],
            epochs=protocol["epochs"],
            multi_step_weight=0.15,
            patience=protocol["patience"],
        )
        elapsed = time.perf_counter() - start
        save_comparison(
            model, private / f"{seed}-{variant}-train.json", state, {"last_date": info["train_end"]}
        )
        val, end = score_days(model, split["validation"], state)
        selected[variant] = {
            "fit": fit,
            "validation": summarize(val),
            "seconds": elapsed,
            "allocated_trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        }
        fitted[variant] = (model, end)
        print(
            f'{policy} {regime} {seed} {variant}: validation {summarize(val)["joint_nll"]:.6f}; {elapsed:.1f}s',
            flush=True,
        )
    winner = min(selected, key=lambda v: selected[v]["fit"]["validation_objective"])
    write(
        OUT / policy / regime / f"{seed}-selection.json",
        {"selected": winner, "candidates": selected},
    )
    result = {}
    for variant, (model, state) in fitted.items():
        rows, end = score_days(model, split["test"], state)
        result[f"{seed}-{variant}"] = {
            "test": summarize(rows),
            "daily": rows,
            "multi_step": multi_step(model, split, state),
            "train_seconds": selected[variant]["seconds"],
            "selected_epoch": selected[variant]["fit"]["selected_epoch"],
            "allocated_trainable": selected[variant]["allocated_trainable"],
        }
        path = private / f"{seed}-{variant}-final.json"
        save_comparison(model, path, end, {"last_date": info["test_end"]})
        restored, rs, _ = load_comparison(path)
        with torch.no_grad():
            torch.testing.assert_close(
                restored(split["test"][-1].batch, rs)["actions"],
                model(split["test"][-1].batch, end)["actions"],
            )
    write(OUT / policy / regime / f"{seed}-results.json", result)
    return policy, regime, result


def main():
    torch.set_num_threads(1)
    protocol = json.loads((OUT / "protocol.json").read_text())
    for name, sha in protocol["source_sha256"].items():
        assert hashlib.sha256((BASE / name).read_bytes()).hexdigest() == sha, name
    orchestration = {
        "workers": 3,
        "torch_threads_per_worker": 1,
        "job": "one policy/regime/seed; all variants selected before test",
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "protocol_sha256": hashlib.sha256((OUT / "protocol.json").read_bytes()).hexdigest(),
        "threads_per_fit": 1,
    }
    if (OUT / "orchestration.json").exists() and json.loads(
        (OUT / "orchestration.json").read_text()
    ) != orchestration:
        raise ValueError("changed orchestration")
    write(OUT / "orchestration.json", orchestration)
    raw = read_bucket(BASE / "data/kuairand/KuaiRand-Pure/data", protocol["bucket"])
    jobs = []
    results = {}
    for policy in ["standard", "random"]:
        event, intercept, rates, info, _, _ = prepare(raw, policy, event_history=True)
        aggregate = aggregate_records(event, intercept, rates)
        results[policy] = {"data": info, "regimes": {}}
        for regime, split in [("aggregate", aggregate), ("event", event)]:
            path = PRIVATE / policy / regime / "records.json"
            write(path, {k: [d.to_dict() for d in v] for k, v in split.items()})
            path.chmod(0o600)
            results[policy]["regimes"][regime] = {"runs": {}, "count_baselines": baselines(split)}
            for seed in protocol["seeds"]:
                jobs.append(
                    (policy, regime, seed, protocol, info, intercept.tolist(), rates.tolist())
                )
    with ProcessPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(run_job, *j) for j in jobs]
        for future in as_completed(futures):
            policy, regime, rows = future.result()
            results[policy]["regimes"][regime]["runs"].update(rows)
            write(OUT / "results.json", results)
    print("All 48 frozen-protocol fits complete.", flush=True)


if __name__ == "__main__":
    main()
