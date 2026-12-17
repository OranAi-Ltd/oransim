"""Four-point, two-dimensional discrete comparator with matched initial moments."""

from dataclasses import replace
from pathlib import Path

import torch
from main_experiments import common

from . import variants


def build(job, data):
    gaussian = variants.build(dict(job, model="joint_gaussian", dimensions=2, quadrature=7), data)
    cfg = replace(gaussian.config, family="discrete", components=4)
    model = common.DifferentiableMarket(cfg)
    with torch.no_grad():
        previous = gaussian.state_dict()
        for name, value in model.state_dict().items():
            if (
                name
                not in (
                    "means",
                    "prior_means",
                    "mixture_logits",
                    "raw_cholesky",
                    "nodes",
                    "node_weights",
                )
                and name in previous
                and value.shape == previous[name].shape
            ):
                value.copy_(previous[name])
        weights = gaussian.mixture_logits.softmax(-1)
        mean = (weights[..., None] * gaussian.means).sum(1)
        centered = gaussian.means - mean[:, None]
        chol = gaussian.cholesky()
        covariance = (
            weights[..., None, None]
            * (chol @ chol.transpose(-1, -2) + centered[..., None] * centered[..., None, :])
        ).sum(1)
        square = torch.tensor(
            [[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]], dtype=common.DTYPE
        )
        model.means.copy_(
            mean[:, None] + square @ torch.linalg.cholesky(covariance).transpose(-1, -2)
        )
        model.prior_means.copy_(model.means)
    return model


def fit(job, data, policy, checkpoint):
    model = build(job, data)
    state, result = common.fit_market_uniform(
        model, data.split["train"], data.split["validation"], policy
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
        nodes_per_component=1,
        components=4,
        dispersion=model.config.dispersion,
        effective_population_parameters_per_cohort=11,
        initialization="Four equiprobable sign combinations transformed by Cholesky of the Gaussian mixture total covariance; identical initial mean and covariance.",
    )
    return result


def restore(job, data, checkpoint):
    model = build(job, data)
    saved = torch.load(checkpoint, weights_only=True)
    model.load_state_dict(saved["state_dict"])
    return model, common.MarketState.from_dict(saved["train_state"])
