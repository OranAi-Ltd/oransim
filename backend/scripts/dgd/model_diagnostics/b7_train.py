"""Single-worker B7 fitting; test data are inaccessible until the final seal."""

import argparse
import fcntl
import json
import os
import time
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from b7_common import (
    B7,
    CHECKPOINTS,
    build,
    data,
    digest_data,
    jobs,
    now,
    objective_parts,
    protocol,
    save_json,
    teacher_model,
)
from common import BASE, POLICY
from main_experiments import common as old
from main_experiments import controlled


def initialize():
    B7.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    p = B7 / "protocol.json"
    if p.exists():
        expected = (B7 / "protocol.sha256").read_text().split()[0]
        if old.digest(p) != expected:
            raise RuntimeError("B7 protocol changed")
    else:
        save_json(p, protocol())
        (B7 / "protocol.sha256").write_text(old.digest(p) + "  protocol.json\n")
    return old.digest(p)


def load_gate(stage):
    load = os.getloadavg()[0]
    if load > 12:
        raise RuntimeError(f"Host load {load:.2f} exceeds 12 at {stage}; retry when load is lower")


def atomic_torch(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.chmod(0o600)
    temporary.replace(path)


@torch.no_grad()
def diagnostic(model, split, reg, beta=0.15):
    from oransim.research.dgd.world_model.differentiable_market import score_days

    parts = objective_parts(model, split["train"], beta=beta)
    parts["regularizer_weighted"] = reg * parts["regularizer_normalized"]
    parts["total_train_objective"] = (
        parts["likelihood_weighted"] + parts["auxiliary_weighted"] + parts["regularizer_weighted"]
    )
    _, state = score_days(model, split["train"])
    rows, _ = score_days(model, split["validation"], state)
    parts["validation_joint"] = float(np.mean([r["joint_nll"] for r in rows]))
    parts["validation_count"] = float(np.mean([r["count_nll"] for r in rows]))
    parts["validation_objective"] = parts["validation_joint"] + 0.05 * parts["validation_count"]
    return parts


def gradients(model, split, reg, beta=0.15):
    values = objective_parts(model, split["train"], grad=True, beta=beta)
    parameters = [p for p in model.parameters() if p.requires_grad]
    vectors = {}
    for name, value in (
        ("likelihood", values["likelihood_weighted"]),
        ("auxiliary", values["auxiliary_weighted"]),
        ("regularizer", reg * values["regularizer_normalized"]),
    ):
        parts = torch.autograd.grad(value, parameters, retain_graph=True, allow_unused=True)
        vectors[name] = torch.cat(
            [
                (torch.zeros_like(p) if x is None else x).detach().flatten()
                for p, x in zip(parameters, parts, strict=False)
            ]
        )
    vectors["total"] = sum(vectors.values())
    result = {name + "_l2": float(v.norm()) for name, v in vectors.items()}
    den = vectors["likelihood"].norm() * vectors["auxiliary"].norm()
    result["likelihood_auxiliary_cosine"] = (
        float(vectors["likelihood"] @ vectors["auxiliary"] / den) if den else None
    )
    return result


def fit(job, split, sha, policy=POLICY, resume=True):
    from oransim.research.dgd.world_model.differentiable_market import score_days

    beta = job.get("multi_step_weight", 0.15)
    model = build(job, split["train"])
    initial = diagnostic(model, split, job["regularization"], beta)
    initial_gradient = (
        gradients(model, split, job["regularization"], beta)
        if job["initialization"] == "teacher"
        else None
    )
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=0.025)
    stopper = old.EarlyStopping(policy)
    best = None
    trace = []
    start_epoch = 1
    elapsed = 0.0
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    resume_path = CHECKPOINTS / "resume" / (job["id"] + ".pt")
    if resume and resume_path.exists():
        saved = torch.load(resume_path, weights_only=True, map_location="cpu")
        if saved["protocol_sha256"] != sha:
            raise RuntimeError("Resume protocol mismatch")
        model.load_state_dict(saved["current"])
        optimizer.load_state_dict(saved["optimizer"])
        best = saved["best"]
        trace = saved["trace"]
        start_epoch = saved["epoch"] + 1
        elapsed = saved["elapsed_seconds"]
        stopper.best_value = saved["best_value"]
        stopper.best_epoch = saved["best_epoch"]
    start = time.perf_counter()
    epoch = start_epoch - 1
    already_stopped = epoch - max(stopper.best_epoch, policy["warmup_epochs"]) >= policy["patience"]
    pending = () if already_stopped else range(start_epoch, policy["epochs"] + 1)
    for epoch in pending:
        optimizer.zero_grad()
        state = model.initial_state()
        loss = state.common
        for i, day in enumerate(split["train"]):
            parts, out = model.day_loss(day, state)
            loss = loss + parts["joint_nll"] + 0.05 * parts["count_nll"]
            if beta and i + 1 < len(split["train"]):
                future_state = model.transition(state, day.batch, out)
                future_batch = model.future_batch(split["train"][i + 1].batch, day.batch)
                future, _ = model.loss(future_batch, split["train"][i + 1].patterns, future_state)
                loss = loss + beta * (future["joint_nll"] + 0.05 * future["count_nll"])
            state = model.transition(state, day.batch, out, day.patterns)
        loss = loss / len(split["train"]) + job["regularization"] * model.regularizer() / max(
            1, count
        )
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite B7 training objective")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), policy["clip"])
        if not torch.isfinite(norm):
            raise RuntimeError("Nonfinite B7 gradient")
        optimizer.step()
        _, train_end = score_days(model, split["train"])
        rows, _ = score_days(model, split["validation"], train_end)
        value = float(np.mean([r["joint_nll"] + 0.05 * r["count_nll"] for r in rows]))
        trace.append(
            dict(
                epoch=epoch,
                train_objective=float(loss.detach()),
                validation_objective=value,
                gradient_norm=float(norm),
            )
        )
        improved, stop = stopper.observe(epoch, value)
        if improved:
            best = deepcopy(model.state_dict())
        if epoch % 25 == 0 or stop:
            status = dict(
                event="epoch",
                job=job["id"],
                epoch=epoch,
                best_epoch=stopper.best_epoch,
                validation=value,
                best_validation=stopper.best_value,
                elapsed_seconds=elapsed + time.perf_counter() - start,
                utc=now(),
                pid=os.getpid(),
            )
            print(json.dumps(status), flush=True)
            save_json(B7 / "progress" / (job["id"] + ".json"), status)
        if resume and (epoch % 50 == 0 or stop):
            atomic_torch(
                resume_path,
                dict(
                    current=model.state_dict(),
                    optimizer=optimizer.state_dict(),
                    best=best,
                    trace=trace,
                    epoch=epoch,
                    best_value=stopper.best_value,
                    best_epoch=stopper.best_epoch,
                    elapsed_seconds=elapsed + time.perf_counter() - start,
                    protocol_sha256=sha,
                ),
            )
        if stop:
            break
    model.load_state_dict(best)
    selected = diagnostic(model, split, job["regularization"], beta)
    result = dict(
        job=job,
        selected_epoch=stopper.best_epoch,
        epochs_run=epoch,
        selected_at_cap=stopper.best_epoch == policy["epochs"],
        hit_epoch_cap=epoch == policy["epochs"],
        validation=stopper.best_value,
        train_seconds=elapsed + time.perf_counter() - start,
        initial=initial,
        selected=selected,
        initial_gradient=initial_gradient,
        selected_gradient=gradients(model, split, job["regularization"], beta),
        trace=trace,
        parameters=count,
        protocol_sha256=sha,
        train_validation_sha256=digest_data(split),
    )
    return model, result, resume_path


def preflight(sha):
    # Only train/validation observations are generated in this phase.
    job = jobs()[0]
    split, _ = data(job)
    original, _, _ = controlled.dynamics_data(job["seed"], include_test=False)
    assert digest_data(split) == digest_data(original)
    max_teacher_error = 0.0
    for cells in (4, 16):
        task = dict(job, cells=cells, initialization="teacher")
        records, _ = data(task)
        model = build(task, records["train"])
        teacher = teacher_model(cells)
        a = model.initial_state()
        b = teacher.initial_state()
        with torch.no_grad():
            for day in records["train"] + records["validation"]:
                x = model(day.batch, a)
                y = teacher(day.batch, b)
                error = max(
                    float((x["joint_log_prob"] - y["joint_log_prob"]).abs().max()),
                    float((x["exposures"] - y["exposures"]).abs().max()),
                )
                max_teacher_error = max(max_teacher_error, error)
                a = model.transition(a, day.batch, x, day.patterns)
                b = teacher.transition(b, day.batch, y, day.patterns)
        assert max_teacher_error < 1e-9
    small = dict(train=split["train"][:2], validation=split["train"][2:3], test=[])
    policy = dict(POLICY, epochs=2, warmup_epochs=1, patience=2)
    expected = build(job, small["train"])
    _, old_result = old.fit_market_uniform(expected, small["train"], small["validation"], policy)
    actual, result, _ = fit(job, small, sha, policy, resume=False)
    error = max(
        float((actual.state_dict()[k] - v).abs().max()) for k, v in expected.state_dict().items()
    )
    assert error < 1e-12
    assert result["selected_epoch"] == old_result["selected_epoch"]
    save_json(
        B7 / "preflight.json",
        dict(
            passed=True,
            protocol_sha256=sha,
            teacher_initialization_max_output_error=max_teacher_error,
            original_two_epoch_fit_max_parameter_difference=error,
            training_prefix_matches_c5=True,
            test_data_generated=False,
            commands="b7_train.py --preflight",
            scope="Two-epoch fit equivalence check on three training-prefix days; not an experiment checkpoint.",
        ),
    )
    print(
        json.dumps(
            dict(event="preflight_passed", teacher_error=max_teacher_error, fit_error=error)
        ),
        flush=True,
    )


def run(sha):
    lock = (CHECKPOINTS / ".worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    save_json(
        B7 / "runner.json",
        dict(
            pid=os.getpid(),
            utc=now(),
            protocol_sha256=sha,
            tmpdir=os.environ.get("TMPDIR"),
            runner_source_sha256=old.digest(Path(__file__)),
        ),
    )
    if not (B7 / "preflight.json").exists():
        load_gate("preflight")
        preflight(sha)
    elif json.loads((B7 / "preflight.json").read_text())["protocol_sha256"] != sha:
        raise RuntimeError("Preflight protocol mismatch")
    manifest = {}
    for index, job in enumerate(jobs()):
        selection = B7 / "selections" / (job["id"] + ".json")
        checkpoint = CHECKPOINTS / (job["id"] + ".pt")
        if selection.exists():
            saved = json.loads(selection.read_text())
            if (
                saved["protocol_sha256"] != sha
                or old.digest(checkpoint) != saved["checkpoint_sha256"]
            ):
                raise RuntimeError("Completed fit changed")
        else:
            load_gate(job["id"])
            print(
                json.dumps(
                    dict(
                        event="fit_start",
                        job=job["id"],
                        index=index + 1,
                        total=len(jobs()),
                        utc=now(),
                        load1=os.getloadavg()[0],
                    )
                ),
                flush=True,
            )
            split, _ = data(job)
            model, saved, resume_path = fit(job, split, sha)
            atomic_torch(
                checkpoint,
                dict(
                    state_dict=model.state_dict(),
                    config=asdict(model.config),
                    job=job,
                    protocol_sha256=sha,
                    selected_epoch=saved["selected_epoch"],
                ),
            )
            saved["checkpoint_sha256"] = old.digest(checkpoint)
            save_json(selection, saved)
            if resume_path.exists():
                resume_path.unlink()
            print(
                json.dumps(
                    dict(
                        event="fit_finished",
                        job=job["id"],
                        selected_epoch=saved["selected_epoch"],
                        epochs_run=saved["epochs_run"],
                        seconds=saved["train_seconds"],
                        utc=now(),
                    )
                ),
                flush=True,
            )
        manifest[job["id"]] = dict(
            checkpoint_sha256=old.digest(checkpoint), selection_sha256=old.digest(selection)
        )
    seal = dict(
        sealed_utc=now(),
        protocol_sha256=sha,
        jobs=manifest,
        source_sha256={
            str(p.relative_to(BASE)): old.digest(p) for p in Path(__file__).parent.glob("b7*.py")
        },
        test_data_generated=False,
    )
    destination = B7 / "selection-seal.json"
    if destination.exists():
        existing = json.loads(destination.read_text())
        assert existing["protocol_sha256"] == sha and existing["jobs"] == manifest
    else:
        save_json(destination, seal)
    print(json.dumps(dict(event="all_fits_sealed", jobs=len(manifest), utc=now())), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--initialize", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    sha = initialize()
    print(json.dumps(dict(event="protocol", sha256=sha, pid=os.getpid())), flush=True)
    if args.preflight:
        load_gate("preflight")
        preflight(sha)
    elif not args.initialize:
        run(sha)
