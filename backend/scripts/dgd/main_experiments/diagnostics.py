"""CPU resource measurements and prespecified DGD sensitivity experiments.

Resource measurements run in fresh, single-thread subprocesses. Microbenchmarks
measure initialized architectures; separate complete fits measure fitting cost
without testing or saving fitted models for predictive model selection.
"""

from __future__ import annotations

import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
from copy import deepcopy
from dataclasses import replace
from itertools import permutations, product
from pathlib import Path

BASE = Path(__file__).resolve().parents[4]
for _path in (BASE / "backend", BASE / "backend/scripts/dgd"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import numpy as np
import torch
from oransim.research.dgd.world_model.differentiable_market import (
    DTYPE,
    DifferentiableMarket,
    MarketBatch,
    MarketConfig,
    MarketDay,
)

KEYS = ("kuairand/standard", "kuairand/random", "retail/2010", "retail/2011")
SEEDS = (20260915, 20260916, 20260917)
FIT_PROTOCOL = {"epochs": 600, "warmup_epochs": 100, "patience": 60, "min_delta": 1e-7}


def _checked_order(order, heads):
    order = tuple(int(i) for i in order)
    if len(order) != heads or sorted(order) != list(range(heads)):
        raise ValueError("order must permute every behavior index exactly once")
    return order


def _pattern_mapping(order):
    """Return new pattern index for each original pattern index."""
    h = len(order)
    bits = np.asarray(list(product((0, 1), repeat=h)), dtype=np.int64)
    return bits[:, order] @ (2 ** np.arange(h - 1, -1, -1))


def restore_joint_order(values, order):
    """Map predictions in a permuted behavior order to original pattern order."""
    h = len(order)
    order = _checked_order(order, h)
    if values.shape[-1] != 2**h:
        raise ValueError("joint prediction width disagrees with behavior order")
    indices = _pattern_mapping(order)
    if isinstance(values, torch.Tensor):
        return values.index_select(-1, torch.as_tensor(indices, device=values.device))
    return np.take(values, indices, axis=-1)


def permute_data(data, order):
    """Permute heads, joint-pattern columns, behavior priors and lag features.

    New behavior i denotes original behavior order[i]. Rebuilding MarketDay
    objects from copied raw records keeps both consumers on the same ordering.
    The original input remains unchanged.
    """
    h = len(data.config.heads)
    order = _checked_order(order, h)
    if data.key.startswith("kuairand/"):
        feature_start = 5
    elif data.key.startswith("retail/"):
        feature_start = 8
    else:
        raise ValueError(f"unknown feature layout: {data.key}")
    if data.config.features != feature_start + h:
        raise ValueError("lag behavior feature layout changed")
    old_for_new = np.argsort(_pattern_mapping(order))
    raw = deepcopy(data.raw)

    def reorder_batch(batch):
        features = np.asarray(batch["features"])
        features[:, feature_start : feature_start + h] = features[
            :, feature_start + np.asarray(order)
        ]
        batch["features"] = features.tolist()

    for days in raw.values():
        for day in days:
            reorder_batch(day["batch"])
            day["patterns"] = np.asarray(day["patterns"])[:, old_for_new].tolist()
            if day.get("event_batch") is not None:
                reorder_batch(day["event_batch"])
            if day.get("event_outcomes") is not None:
                day["event_outcomes"] = np.asarray(day["event_outcomes"])[:, order].tolist()
    rates = data.reference_rates[..., list(order)]
    rates = rates.clone() if isinstance(rates, torch.Tensor) else np.array(rates, copy=True)
    return replace(
        data,
        raw=raw,
        split={name: [MarketDay.from_dict(day) for day in days] for name, days in raw.items()},
        config=replace(data.config, heads=tuple(data.config.heads[i] for i in order)),
        reference_rates=rates,
    )


def sensitivity_jobs():
    """C6 order sensitivity and C7 mixture/quadrature sensitivity fit specs.

    Identity Retail orders and C7 K=2,Q=7 carry explicit core reuse metadata;
    the dispatcher can point them to the first three C2 seed results.
    """
    rng = np.random.default_rng(20260926)
    kuai_orders = []
    while len(kuai_orders) < 5:
        order = tuple(int(i) for i in rng.permutation(7))
        if order != tuple(range(7)) and order not in kuai_orders:
            kuai_orders.append(order)
    jobs = []
    for key in KEYS:
        h = 7 if key.startswith("kuairand/") else 3
        orders = kuai_orders if h == 7 else list(permutations(range(3)))
        for order in orders:
            for seed in SEEDS:
                jobs.append(
                    {
                        "id": f"C6/{key}/order-{''.join(map(str, order))}/seed-{seed}",
                        "experiment": "C6",
                        "key": key,
                        "model": "joint_gaussian",
                        "seed": seed,
                        "components": 2,
                        "quadrature": 7,
                        "order": list(order),
                        "reuse_core": order == tuple(range(h)),
                        **FIT_PROTOCOL,
                    }
                )
        for k, q, seed in product(range(1, 5), (5, 7, 11), SEEDS):
            jobs.append(
                {
                    "id": f"C7/{key}/k-{k}-q-{q}/seed-{seed}",
                    "experiment": "C7",
                    "key": key,
                    "model": "joint_gaussian",
                    "seed": seed,
                    "components": k,
                    "quadrature": q,
                    "order": None,
                    "reuse_core": k == 2 and q == 7,
                    **FIT_PROTOCOL,
                }
            )
    return jobs


def resource_jobs():
    """One-factor H and Q sweeps plus actual task architecture benchmarks."""
    specifications = []
    for key, model in product(KEYS, ("joint_gaussian", "projected_gru", "deepar_joint")):
        specifications.append(
            {
                "key": key,
                "model": model,
                "kind": "real",
                "width": 16,
                "components": 2,
                "quadrature": 7,
                "id": f"C1/real/{key}/{model}",
            }
        )
    points = {(h, 7) for h in (2, 3, 4, 5, 6, 7, 8)} | {(7, q) for q in (3, 5, 7, 11, 17, 25)}
    for h, q in sorted(points):
        specifications.append(
            {
                "key": "synthetic",
                "model": "joint_gaussian",
                "kind": "synthetic",
                "heads": h,
                "quadrature": q,
                "components": 2,
                "dimensions": 1,
                "cells": 45,
                "days": 7,
                "features": 5,
                "sweep": [
                    name for name, active in (("heads", q == 7), ("quadrature", h == 7)) if active
                ],
                "id": f"C1/synthetic/h-{h}-q-{q}",
            }
        )
    jobs = [
        {
            **spec,
            "id": f"{spec['id']}/{operation}",
            "experiment": "C1",
            "seed": 20260926,
            "operation": operation,
            "repeats": 5,
            "warmup": 1,
        }
        for spec in specifications
        for operation in ("inference", "forward_backward")
    ]
    jobs.extend(
        {
            **spec,
            "id": f"{spec['id']}/fit",
            "experiment": "C1",
            "seed": 20260915,
            "operation": "fit",
            "repeats": 1,
            "warmup": 0,
            "learning_rate": 0.01 if spec["model"] == "deepar_joint" else 0.025,
            "policy": {**FIT_PROTOCOL, "clip": 10.0},
        }
        for spec in specifications
        if spec["kind"] == "real"
    )
    return jobs


def run_resource_job(job):
    """Execute a single benchmark in a new process; return its JSON result."""
    env = dict(os.environ)
    env.update(
        {
            name: "1"
            for name in (
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
            )
        }
    )
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    start = time.perf_counter()
    completed = subprocess.run(
        [sys.executable, "-B", str(Path(__file__).resolve()), "--resource-child"],
        input=json.dumps(job),
        capture_output=True,
        text=True,
        env=env,
        cwd=BASE,
        check=True,
    )
    result = json.loads(completed.stdout)
    result["subprocess_wall_seconds"] = time.perf_counter() - start
    if completed.stderr.strip():
        result["stderr"] = completed.stderr.strip()
    return result


def _rss_bytes():
    # ru_maxrss is KiB on Linux, bytes on macOS. This experiment host is Linux.
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def _synthetic(job):
    h, cells, days = job["heads"], job["cells"], job["days"]
    config = MarketConfig(
        groups=cells,
        campaigns=1,
        features=job["features"],
        heads=tuple(f"behavior_{i}" for i in range(h)),
        components=job["components"],
        dimensions=job["dimensions"],
        quadrature=job["quadrature"],
        seed=job["seed"],
    )
    model = DifferentiableMarket(config)
    rng = np.random.default_rng(job["seed"])
    # Keep the covariate sequence identical across H and Q settings.
    features = rng.normal(size=(days, cells, config.features))
    records = []
    for index in range(days):
        batch = MarketBatch.create(
            np.arange(cells), np.zeros(cells), features[index], np.full(cells, 100.0)
        )
        patterns = np.stack([rng.multinomial(30, np.full(2**h, 1 / 2**h)) for _ in range(cells)])
        records.append(
            MarketDay(f"2026-01-{index+1:02d}", batch, torch.tensor(patterns, dtype=DTYPE))
        )
    model.configure_features(records)
    return model, records


def _market_forward(model, days):
    state = model.initial_state()
    for day in days:
        out = model(day.batch, state)
        state = model.transition(state, day.batch, out, day.patterns)
    return out


def _market_objective(model, days):
    state = model.initial_state()
    loss = state.common
    for index, day in enumerate(days):
        parts, out = model.day_loss(day, state)
        loss = loss + parts["joint_nll"] + 0.05 * parts["count_nll"]
        if index + 1 < len(days):
            future_state = model.transition(state, day.batch, out)
            future_batch = model.future_batch(days[index + 1].batch, day.batch)
            future, _ = model.loss(future_batch, days[index + 1].patterns, future_state)
            loss = loss + 0.15 * (future["joint_nll"] + 0.05 * future["count_nll"])
        state = model.transition(state, day.batch, out, day.patterns)
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return loss / len(days) + 0.001 * model.regularizer() / max(1, count)


def _fit_deepar_resource(model, tensors, job):
    """One fixed-width/lr fit, with the baseline's objective and no checkpoint."""
    from evaluate_population_deepar import objective

    from main_experiments.common import EarlyStopping

    policy = job["policy"]
    parameters = [p for p in model.parameters() if p.requires_grad]
    count = sum(p.numel() for p in parameters)
    optimizer = torch.optim.Adam(parameters, lr=job["learning_rate"])
    stopper = EarlyStopping(policy)
    best_weights = None
    for epoch in range(1, policy["epochs"] + 1):
        optimizer.zero_grad()
        loss, _, _ = objective(model, tensors["train"])
        regularizer = sum(p.square().sum() for p in parameters) / count
        (loss + 0.001 * regularizer).backward()
        torch.nn.utils.clip_grad_norm_(parameters, policy["clip"], error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            _, state, previous = objective(model, tensors["train"])
            validation, _, _ = objective(model, tensors["validation"], state, previous)
        improved, stop = stopper.observe(epoch, float(validation))
        if improved:
            best_weights = deepcopy(model.state_dict())
        if stop:
            break
    model.load_state_dict(best_weights)
    return {
        "epochs": epoch,
        "selected_epoch": stopper.best_epoch,
        "validation_objective": stopper.best_value,
        "hit_epoch_cap": epoch == policy["epochs"],
    }


def _resource_child(job):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(job["seed"])
    import_rss = _rss_bytes()
    if job["kind"] == "synthetic":
        model, days = _synthetic(job)
    else:
        from main_experiments.common import build_market, load_real

        data = load_real(job["key"])
        days = data.split["train"]
        if job["model"] == "deepar_joint":
            from evaluate_population_deepar import DeepAR, objective, tensorize

            if job["operation"] == "fit":
                from main_experiments.baselines import _selection_tensors

                tensors = _selection_tensors(data.raw)
            else:
                tensors = tensorize(data.raw)
            tensor_data = tensors["train"]
            x, y = tensor_data["x"], tensor_data["y"]
            model = DeepAR(x.shape[-1], len(data.config.heads), x.shape[1], job["width"], True)
            model.setup(x, y)
            counts = y.sum(-1)
            lag = torch.cat((torch.zeros_like(counts[:1]), counts[:-1]))
        else:
            model = build_market(
                data,
                job["seed"],
                variant=job["model"],
                components=job["components"],
                quadrature=job["quadrature"],
            )
            model.configure_features(days)
    build_rss = _rss_bytes()
    model.eval()
    fit_summary = None

    if job["operation"] == "fit":
        model.train()
        wall_start, cpu_start = time.perf_counter(), time.process_time()
        if job["model"] == "deepar_joint":
            fit_summary = _fit_deepar_resource(model, tensors, job)
        else:
            from main_experiments.common import fit_market_uniform

            _, fit = fit_market_uniform(model, days, data.split["validation"], job["policy"])
            fit_summary = {
                key: fit[key]
                for key in ("epochs", "selected_epoch", "validation_objective", "hit_epoch_cap")
            }
        fit_summary.update(
            wall_seconds=time.perf_counter() - wall_start,
            process_seconds=time.process_time() - cpu_start,
            training_gradients="train split only",
            selection="validation only",
            test_evaluated=False,
            checkpoint_saved=False,
            eligible_for_predictive_selection=False,
            learning_rate=job["learning_rate"] if job["model"] == "deepar_joint" else 0.025,
        )

    def operation():
        if job["operation"] == "inference":
            with torch.inference_mode():
                if job["model"] == "deepar_joint":
                    distribution, logq, _ = model(x, lag)
                    return float(distribution.mean.sum() + logq.sum())
                return float(_market_forward(model, days)["exposures"].sum())
        if job["operation"] != "forward_backward":
            raise ValueError("unknown resource operation")
        model.zero_grad(set_to_none=True)
        if job["model"] == "deepar_joint":
            loss, _, _ = objective(model, tensor_data)
            parameters = [p for p in model.parameters() if p.requires_grad]
            loss = loss + 0.001 * sum(p.square().sum() for p in parameters) / sum(
                p.numel() for p in parameters
            )
        else:
            loss = _market_objective(model, days)
        loss.backward()
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite benchmark objective")
        return float(loss.detach())

    if fit_summary is None:
        for _ in range(job["warmup"]):
            operation()
        elapsed = []
        value = None
        for _ in range(job["repeats"]):
            start = time.perf_counter()
            value = operation()
            elapsed.append(time.perf_counter() - start)
    else:
        elapsed = [fit_summary["wall_seconds"]]
        value = fit_summary["validation_objective"]
    config = getattr(model, "config", None)
    dimensions = {
        "days": len(days),
        "cells": len(days[0].batch.group),
        "heads": int(np.log2(days[0].patterns.shape[-1])),
        "patterns": days[0].patterns.shape[-1],
        "features": days[0].batch.features.shape[-1],
    }
    if config is not None:
        dimensions.update(
            components=config.components,
            latent_dimensions=config.dimensions,
            actual_nodes_per_component=len(model.nodes),
        )
    else:
        dimensions["hidden_width"] = model.width
    return {
        "job": job,
        "scope": (
            "Single complete fit; fixed architecture and learning rate; training/validation only; no test scoring or saved checkpoint."
            if fit_summary
            else "Initialized architecture microbenchmark; no optimizer update or validation; CPU only."
        ),
        "fit": fit_summary,
        "sequence": (
            "Full train/validation sequences under the fixed fitting protocol."
            if fit_summary
            else "Full training sequence; observed feedback; forward inference."
        ),
        "backward_scope": (
            "Complete optimizer/validation/early-stopping loop."
            if fit_summary
            else "One full-sequence training objective and backward; no optimizer step, validation or early stopping."
        ),
        "seconds": elapsed,
        "median_seconds": statistics.median(elapsed),
        "median_seconds_per_day": None if fit_summary else statistics.median(elapsed) / len(days),
        "rss_peak_bytes": _rss_bytes(),
        "rss_peak_after_import_bytes": import_rss,
        "rss_peak_after_build_bytes": build_rss,
        "dimensions": dimensions,
        "allocated_trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "finite_output": bool(np.isfinite(value)),
        "output_checksum": value,
        "environment": {
            "torch": torch.__version__,
            "numpy": np.__version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "torch_threads": torch.get_num_threads(),
            "torch_interop_threads": torch.get_num_interop_threads(),
            "dtype": "float64",
            "pid": os.getpid(),
            "thread_environment": {
                name: os.environ.get(name)
                for name in (
                    "OMP_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS",
                )
            },
        },
    }


if __name__ == "__main__":
    if sys.argv[1:] != ["--resource-child"]:
        raise SystemExit(
            "Use resource_jobs() and run_resource_job(job) from the experiment runner."
        )
    print(json.dumps(_resource_child(json.load(sys.stdin)), allow_nan=False))
