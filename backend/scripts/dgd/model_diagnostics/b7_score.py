"""Score B7 only after every selected checkpoint has been sealed."""

import fcntl
import json
import os
from itertools import permutations
from pathlib import Path

import numpy as np
import torch
from b7_common import B7, CHECKPOINTS, build, data, digest_data, jobs, now, save_json, teacher_model
from b7_train import load_gate
from common import BASE, SEEDS
from distribution_math import distances, mixture, parameters
from main_experiments import common as old
from main_experiments import controlled
from oransim.research.dgd.world_model.differentiable_market import (
    DTYPE,
    DifferentiableMarket,
    MarketConfig,
)


def verify_seal():
    sha = (B7 / "protocol.sha256").read_text().split()[0]
    if old.digest(B7 / "protocol.json") != sha:
        raise RuntimeError("Protocol changed")
    protocol = json.loads((B7 / "protocol.json").read_text())
    if old.digest(BASE / protocol["teacher_source"]) != protocol["teacher_protocol_sha256"]:
        raise RuntimeError("Teacher protocol changed")
    for name, expected in protocol["original_source_sha256"].items():
        if old.digest(BASE / name) != expected:
            raise RuntimeError("Original C5 source changed")
    seal = json.loads((B7 / "selection-seal.json").read_text())
    if seal["protocol_sha256"] != sha or set(seal["jobs"]) != {j["id"] for j in jobs()}:
        raise RuntimeError("Incomplete selection seal")
    for job in jobs():
        record = seal["jobs"][job["id"]]
        if old.digest(CHECKPOINTS / (job["id"] + ".pt")) != record["checkpoint_sha256"]:
            raise RuntimeError("Checkpoint changed")
        if old.digest(B7 / "selections" / (job["id"] + ".json")) != record["selection_sha256"]:
            raise RuntimeError("Selection changed")
    return sha, seal


@torch.no_grad()
def predictions(model, split):
    state = model.initial_state()
    predicted = []
    for section in ("train", "validation", "test"):
        for day in split[section]:
            output = model(day.batch, state)
            if section == "test":
                predicted.append(output["joint_log_prob"].exp().numpy())
            state = model.transition(state, day.batch, output, day.patterns)
    return np.asarray(predicted)


def recovery(model, teacher):
    distributions = []
    components = []
    parameter_rows = []
    for group in range(model.config.groups):
        for tilted in (False, True):
            target = mixture(teacher, group, tilted)
            candidate = mixture(model, group, tilted)
            prefix = dict(group=group, distribution="P_E" if tilted else "P")
            distributions.append(dict(**prefix, **distances(target, candidate)))
            tp, tm, ts, tc = target
            cp, cm, cs, cc = candidate
            order = min(
                permutations(range(len(cp))),
                key=lambda perm: sum(
                    (cp[j] - tp[i]) ** 2 + (cm[j] - tm[i]) ** 2 + (cs[j] - ts[i]) ** 2
                    for i, j in enumerate(perm)
                ),
            )
            for i, j in enumerate(order):
                components.append(
                    dict(
                        **prefix,
                        teacher_component=i,
                        matched_component=j,
                        teacher_weight=float(tp[i]),
                        weight=float(cp[j]),
                        teacher_centered_mean=float(tm[i]),
                        centered_mean=float(cm[j]),
                        teacher_sd=float(ts[i]),
                        sd=float(cs[j]),
                        teacher_removed_center=tc,
                        removed_center=cc,
                        weight_abs_error=float(abs(cp[j] - tp[i])),
                        mean_abs_error=float(abs(cm[j] - tm[i])),
                        sd_abs_error=float(abs(cs[j] - ts[i])),
                    )
                )
    truths = parameters(teacher)
    for name, val in parameters(model).items():
        for idx in np.ndindex(val.shape):
            truth = float(truths[name][idx])
            value = float(val[idx])
            identifiable = name != "rho_f"
            parameter_rows.append(
                dict(
                    parameter=name,
                    index=",".join(map(str, idx)),
                    teacher=truth,
                    value=value,
                    abs_error=abs(value - truth) if identifiable else None,
                    identifiable=identifiable,
                )
            )
    return dict(distributions=distributions, components=components, parameters=parameter_rows)


def observed_loss(model, train):
    state = model.initial_state()
    loss = state.common
    for day in train:
        parts, out = model.day_loss(day, state)
        loss = loss + parts["joint_nll"] + 0.05 * parts["count_nll"]
        state = model.transition(state, day.batch, out, day.patterns)
    return loss / len(train)


def feedback_hessian(model, train):
    """Conditional observed-loss Hessian, three actual feedback coefficients."""
    params = [model.feedback, model.fatigue_feedback]
    loss = observed_loss(model, train)
    first = torch.autograd.grad(loss, params, create_graph=True)
    gradient = torch.cat([v.flatten() for v in first])
    rows = []
    for v in gradient:
        second = torch.autograd.grad(v, params, retain_graph=True, allow_unused=True)
        rows.append(
            torch.cat(
                [
                    (torch.zeros_like(p) if d is None else d).flatten()
                    for p, d in zip(params, second, strict=False)
                ]
            )
            .detach()
            .numpy()
        )
    hessian = np.asarray(rows)
    hessian = (hessian + hessian.T) / 2
    values, vectors = np.linalg.eigh(hessian)
    index = np.argmin(abs(values))
    direction = vectors[:, index]
    direction *= 1 if direction[np.argmax(abs(direction))] >= 0 else -1
    baseline = np.concatenate([p.detach().numpy().reshape(-1) for p in params])
    profiles = []
    with torch.no_grad():
        for step in (-0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2):
            point = baseline + step * direction
            params[0].copy_(torch.tensor(point[:2], dtype=DTYPE).reshape_as(params[0]))
            params[1].copy_(torch.tensor(point[2:], dtype=DTYPE).reshape_as(params[1]))
            value = float(observed_loss(model, train))
            profiles.append(dict(step=step, loss=value, delta=value - float(loss.detach())))
        params[0].copy_(torch.tensor(baseline[:2], dtype=DTYPE).reshape_as(params[0]))
        params[1].copy_(torch.tensor(baseline[2:], dtype=DTYPE).reshape_as(params[1]))
    return dict(
        coordinates=["B[0,0]", "B[1,0]", "b_f[0]"],
        baseline=baseline.tolist(),
        hessian=hessian.tolist(),
        eigenvalues=values.tolist(),
        smallest_absolute_eigenvalue=float(values[index]),
        direction=direction.tolist(),
        curvature_ratio=float(max(abs(values)) / max(min(abs(values)), 1e-300)),
        gradient=gradient.detach().numpy().tolist(),
        direction_gradient=float(gradient.detach().numpy() @ direction),
        profiles=profiles,
        interpretation="Conditional local observed-loss block; all other parameters fixed. Not the full information matrix or a proof of global identifiability.",
    )


def run():
    lock = (CHECKPOINTS / ".worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    sha, seal = verify_seal()
    save_json(
        B7 / "scoring-start.json",
        dict(
            utc=now(),
            pid=os.getpid(),
            protocol_sha256=sha,
            selection_seal_sha256=old.digest(B7 / "selection-seal.json"),
            all_fits_verified=True,
        ),
    )
    for job in jobs():
        target = B7 / "scores" / (job["id"] + ".json")
        if target.exists():
            existing = json.loads(target.read_text())
            if existing["checkpoint_sha256"] != seal["jobs"][job["id"]]["checkpoint_sha256"]:
                raise RuntimeError("Scored checkpoint changed")
            continue
        load_gate("score-" + job["id"])
        print(json.dumps(dict(event="score_start", job=job["id"], utc=now())), flush=True)
        split, oracle = data(job, include_test=True)
        selection = json.loads((B7 / "selections" / (job["id"] + ".json")).read_text())
        if digest_data(split) != selection["train_validation_sha256"]:
            raise RuntimeError("Training prefix changed at scoring")
        teacher = teacher_model(job["cells"])
        initial = build(job, split["train"])
        payload = torch.load(
            CHECKPOINTS / (job["id"] + ".pt"), weights_only=True, map_location="cpu"
        )
        assert payload["job"] == job and payload["protocol_sha256"] == selection["protocol_sha256"]
        fitted = DifferentiableMarket(MarketConfig(**payload["config"]))
        fitted.load_state_dict(payload["state_dict"])
        results = {}
        for stage, model in (("initial", initial), ("selected", fitted)):
            results[stage] = recovery(model, teacher)
            results[stage]["test"] = controlled._oracle_scores(oracle, predictions(model, split))
        hessian = feedback_hessian(fitted, split["train"]) if job["seed"] == SEEDS[0] else None
        save_json(
            target,
            dict(
                job=job,
                protocol_sha256=sha,
                job_protocol_sha256=selection["protocol_sha256"],
                checkpoint_sha256=seal["jobs"][job["id"]]["checkpoint_sha256"],
                scored_utc=now(),
                stages=results,
                feedback_hessian=hessian,
            ),
        )
        print(
            json.dumps(
                dict(
                    event="score_finished",
                    job=job["id"],
                    test_joint_kl=results["selected"]["test"]["joint_kl"],
                    utc=now(),
                )
            ),
            flush=True,
        )
    save_json(
        B7 / "scoring-complete.json",
        dict(
            utc=now(),
            jobs=len(jobs()),
            protocol_sha256=sha,
            selection_seal_sha256=old.digest(B7 / "selection-seal.json"),
            score_sha256={j["id"]: old.digest(B7 / "scores" / (j["id"] + ".json")) for j in jobs()},
            source_sha256={
                str(p.relative_to(BASE)): old.digest(p)
                for p in Path(__file__).parent.glob("b7*.py")
            },
        ),
    )


if __name__ == "__main__":
    run()
