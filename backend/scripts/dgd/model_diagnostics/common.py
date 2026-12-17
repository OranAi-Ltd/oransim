"""Frozen-checkpoint analysis utilities; no optimizer or source mutation."""

import os

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import csv
import json
import sys
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

BASE = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(BASE / "backend"), str(BASE / "backend/scripts/dgd")]
import torch
from main_experiments import common as old
from main_experiments import controlled
from oransim.research.dgd.world_model.differentiable_market import DTYPE
from oransim.research.dgd.world_model.population_comparisons import SeparatedAggregationMarket
from torch.nn import functional

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
OLD = BASE / "outputs/dgd/results/main"
OUT = BASE / "outputs/dgd/results/diagnostics"
PRIVATE = BASE / "outputs/dgd/runtime/main/checkpoints"
ROWS = list(csv.DictReader((OLD / "selections.tsv").open(), delimiter="\t"))
REAL = [r for r in ROWS if r["experiment"] == "C2C4" and r["model"] == "joint_gaussian"]
DYNAMIC = [r for r in ROWS if r["experiment"] == "C5" and r["model"] == "dgd"]


def write(name, value):
    old.write_json(OUT / name, value)


def table(name, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / name).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def path(row):
    return PRIVATE / (row["id"] + ".pt")


def load(row, q=None):
    if row["experiment"] == "C5":
        model = controlled._dynamic_model(dict(seed=int(row["seed"]), variant="dgd"))
        weights = torch.load(path(row), map_location="cpu", weights_only=True)["weights"]
    else:
        data = old.load_real(row["key"])
        model = old.build_market(data, int(row["seed"]))
        weights = torch.load(path(row), map_location="cpu", weights_only=True)["state_dict"]
    model.load_state_dict(weights)
    return requad(model, q) if q is not None else model


def requad(model, q, cls=None):
    target = (cls or type(model))(replace(model.config, quadrature=q))
    values = deepcopy(model.state_dict())
    values["nodes"], values["node_weights"] = target.nodes, target.node_weights
    target.load_state_dict(values)
    return target


def loading(model):
    first = torch.zeros(1, model.config.dimensions, dtype=DTYPE)
    first[0, 0] = 1.0
    return torch.cat((first, model.behavior_loading), 0)


def tilt(model):
    target = requad(model, model.config.quadrature, SeparatedAggregationMarket)
    with torch.no_grad():
        cov = model.cholesky() @ model.cholesky().transpose(-1, -2)
        gamma = model.intensity_loading
        logw = model.mixture_logits.log_softmax(-1)
        logs = model.means @ gamma + 0.5 * (gamma * (cov @ gamma)).sum(-1)
        logz = torch.logsumexp(logw + logs, -1)
        target.mixture_logits.copy_(logw + logs)
        target.means.copy_(model.means + cov @ gamma)
        newlogs = target.means @ gamma + 0.5 * (gamma * (cov @ gamma)).sum(-1)
        newz = torch.logsumexp(target.mixture_logits.log_softmax(-1) + newlogs, -1)
        target.intensity_bias.add_((logz - newz)[None, :])
    return target


def kernel(model, batch, state, clipped=True, separated=False):
    """Independent full-pattern readout, also exposing A and D for bounds."""
    g, c = batch.group, batch.campaign
    x = (batch.features - model.feature_center) / model.feature_scale
    u, logw = model.population_nodes(g, state)
    alpha = (
        model.base_log_intensity[c, g]
        + model.intensity_bias[c, g]
        + x @ model.intensity_features
        + state.common
        + state.supply[c]
    )
    lograte = alpha[:, None, None] + u @ model.intensity_loading
    used = lograte.clamp(-16, 10) if clipped else lograte
    node_rate = used.exp() * batch.effort[:, None, None]
    D = (logw.exp() * node_rate).sum((1, 2))
    base = (
        model.behavior_bias[g]
        + model.behavior_campaign[c]
        + x @ model.behavior_features.T
        + state.memory[g] @ model.memory_coefficients.T
        + state.fatigue[g, None] * model.fatigue_coefficients
        + state.common * model.environment_coefficients
    )
    logits = base[:, None, None, :] + u @ loading(model).T
    dep = model.outcomes @ torch.tril(model.dependencies, -1).T
    logits = logits[:, :, :, None, :] + dep[None, None, None, :, :]
    lp = (model.outcomes[None, None, None, :, :] * logits - functional.softplus(logits)).sum(-1)
    ew = (
        logw
        if separated
        else logw + used - torch.logsumexp((logw + used).flatten(1), 1)[:, None, None]
    )
    logp = torch.logsumexp((lp + ew[:, :, :, None]).flatten(1, 2), 1)
    p = logp.exp()
    n = batch.population * D
    return dict(
        q=p,
        A=D[:, None] * p,
        D=D,
        lograte=lograte,
        logw=logw,
        joint_log_prob=logp,
        exposures=n,
        marginals=p @ model.outcomes,
        actions=n[:, None] * (p @ model.outcomes),
    )


@torch.no_grad()
def warm(model, data):
    state = model.initial_state()
    for split in ("train", "validation"):
        for day in data.split[split]:
            out = model(day.batch, state)
            state = model.transition(state, day.batch, out, day.patterns)
    return state.detached()


def audit():
    OUT.mkdir(parents=True, exist_ok=True)
    if len(REAL) != 40 or len(DYNAMIC) != 10:
        raise RuntimeError("Expected 40 real and 10 C5 checkpoints")
    seals = {}
    for file in OLD.glob("*selection-seal.json"):
        seals.update(json.loads(file.read_text())["jobs"])
    manifest = []
    for row in REAL + DYNAMIC:
        p = path(row)
        if not p.exists():
            raise FileNotFoundError(p)
        digest = old.digest(p)
        if digest != seals[row["id"]]["checkpoint_sha256"]:
            raise RuntimeError(f"Checkpoint differs from sealed selection: {p}")
        manifest.append(
            dict(**row, checkpoint=str(p.relative_to(BASE)), sha256=digest, bytes=p.stat().st_size)
        )
    protocol = json.loads((OLD / "protocol.json").read_text())
    mismatches = []
    for p, digest in protocol["source_sha256"].items():
        if old.digest(BASE / p) != digest:
            mismatches.append(p)
    if mismatches:
        raise RuntimeError(f"09-26 source hash mismatch: {mismatches}")
    table("checkpoint-manifest.tsv", manifest)
    write(
        "input-audit.json",
        dict(
            checkpoints=len(manifest),
            sealed_checkpoint_hashes_match=True,
            source_hashes_match=True,
            selections_sha256=old.digest(OLD / "selections.tsv"),
            protocol_sha256=old.digest(OLD / "protocol.json"),
            source_sha256=protocol["source_sha256"],
            data_access="Only programmatic loading of KuaiRand/Retail aggregate records and initialization metadata; no raw data printed.",
        ),
    )


if __name__ == "__main__":
    audit()
    for key in old.SLOTS:
        data = old.load_real(key)
        print(
            key,
            data.config.heads,
            {s: (len(ds), len(ds[0].batch.group)) for s, ds in data.split.items()},
            flush=True,
        )
