"""New training variants; Reference implementations are imported read-only."""

from dataclasses import replace
from pathlib import Path
from types import MethodType

import numpy as np
import torch
from feedback_channels import channel_transition
from main_experiments import common
from torch import nn
from torch.nn import functional


class LearnedDispersionMarket(common.DifferentiableMarket):
    """One global positive NB size r, initialized at 50 and fitted with Adam."""

    def __init__(self, config):
        super().__init__(config)
        self.raw_dispersion = nn.Parameter(torch.tensor(np.log(np.expm1(50.0)), dtype=common.DTYPE))

    def dispersion(self):
        return functional.softplus(self.raw_dispersion) + 1e-8

    def loss(self, batch, patterns, state=None):
        parts, out = super().loss(batch, patterns, state)
        n = patterns.sum(-1)
        mean, r = out["exposures"].clamp_min(1e-12), self.dispersion()
        nb = (
            torch.lgamma(n + r)
            - torch.lgamma(n + 1)
            - torch.lgamma(r)
            + r * (torch.log(r) - torch.log(r + mean))
            + n * (torch.log(mean) - torch.log(r + mean))
        )
        parts["count_nll"] = -nb.mean()
        return parts, out

    def regularizer(self):
        # Like the existing unconstrained retention/dispersion parameters, r has no L2 prior.
        return super().regularizer() - self.raw_dispersion.square()


def build(job, data):
    base = common.build_market(data, job["seed"], job["model"])
    if job.get("dimensions", 1) != 1 or job.get("learn_dispersion"):
        cfg = replace(
            base.config, dimensions=job.get("dimensions", 1), quadrature=job.get("quadrature", 7)
        )
        cls = (
            LearnedDispersionMarket if job.get("learn_dispersion") else common.DifferentiableMarket
        )
        model = cls(cfg)
        with torch.no_grad():
            previous = base.state_dict()
            for name, value in model.state_dict().items():
                if name in previous and value.shape == previous[name].shape:
                    value.copy_(previous[name])
        base = model
    if job.get("channel"):
        base.transition = MethodType(channel_transition(job["channel"]), base)
    return base


def fit(job, data, policy, checkpoint):
    model = build(job, data)
    state, result = common.fit_market_uniform(
        model,
        data.split["train"],
        data.split["validation"],
        policy,
        count_weight=job.get("alpha", 0.05),
    )
    checkpoint = Path(checkpoint)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        dict(
            state_dict=model.state_dict(),
            train_state=state.to_dict(),
            config=model.config.__dict__,
            job=job,
        ),
        checkpoint,
    )
    checkpoint.chmod(0o600)
    result.update(
        snapshot_sha256=common.digest(checkpoint),
        parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        nodes_per_component=len(model.nodes),
        dispersion=(
            float(model.dispersion().detach())
            if job.get("learn_dispersion")
            else model.config.dispersion
        ),
    )
    return result


def restore(job, data, checkpoint):
    model = build(job, data)
    saved = torch.load(checkpoint, weights_only=True)
    model.load_state_dict(saved["state_dict"])
    return model, common.MarketState.from_dict(saved["train_state"])
