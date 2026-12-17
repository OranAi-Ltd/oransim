"""B7 sealed experiment definition and synthetic dynamics inputs."""

import hashlib
import json
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone

import numpy as np
import torch
from common import BASE, OLD, OUT
from main_experiments import common as old
from oransim.research.dgd.world_model.differentiable_market import (
    DTYPE,
    DifferentiableMarket,
    MarketBatch,
    MarketConfig,
    MarketDay,
    MarketRuntime,
)

B7 = OUT / "b7"
CHECKPOINTS = BASE / "outputs/dgd/runtime/study/frozen-b7"
POLICY = dict(epochs=1500, warmup_epochs=100, patience=60, min_delta=1e-7, clip=10.0)
SEEDS = list(range(20260915, 20260920))
TEACHER = json.loads((OLD / "protocol.json").read_text())["controlled"]["dynamics"]


def now():
    return datetime.now(timezone.utc).isoformat()


def save_json(path, value):
    old.write_json(path, value)


def jobs():
    result = []
    for train, cells in ((20, 4), (80, 4), (320, 4)):
        for seed in SEEDS:
            for initial in ("original", "far", "teacher"):
                result.append(
                    dict(
                        id=f"t{train}-c{cells}-{initial}-r0.001-s{seed}",
                        train_days=train,
                        cells=cells,
                        initialization=initial,
                        regularization=0.001,
                        seed=seed,
                    )
                )
    return result


def teacher_model(cells=4):
    config = MarketConfig(**TEACHER["teacher_config"])
    teacher = DifferentiableMarket(config)
    teacher.load_state_dict(
        {
            k: torch.tensor(v, dtype=teacher.state_dict()[k].dtype)
            for k, v in TEACHER["teacher_parameters"].items()
        }
    )
    if cells == 4:
        return teacher
    if cells != 16:
        raise ValueError(cells)
    expanded = DifferentiableMarket(replace(config, groups=4, campaigns=4))
    group_names = {
        "mixture_logits",
        "means",
        "raw_cholesky",
        "prior_means",
        "reference_rates",
        "behavior_bias",
    }
    campaign_names = {"behavior_campaign"}
    values = {}
    for name, target in expanded.state_dict().items():
        source = teacher.state_dict()[name]
        if name in group_names or name in campaign_names:
            source = source[torch.arange(4) % 2]
        elif name in ("base_log_intensity", "intensity_bias"):
            source = source[torch.arange(4) % 2][:, torch.arange(4) % 2]
        if source.shape != target.shape:
            raise ValueError((name, source.shape, target.shape))
        values[name] = source
    expanded.load_state_dict(values)
    return expanded


def data(job, include_test=False):
    teacher = teacher_model(job["cells"])
    truth = MarketRuntime(teacher).branch()
    train = job["train_days"]
    validation = train * 2 // 5
    test = train * 3 // 5
    rng = np.random.default_rng(job["seed"])
    days = []
    oracle = []
    g = teacher.config.groups
    c = teacher.config.campaigns
    groups = list(range(g)) * c
    campaigns = [j for j in range(c) for _ in range(g)]
    population = [1000.0 if i % 2 == 0 else 800.0 for i in groups]
    for t in range(train + validation + (test if include_test else 0)):
        batch = MarketBatch.create(
            groups, campaigns, rng.normal(0, 0.9, (len(groups), 2)), population
        )
        if include_test and t >= train + validation:
            with torch.no_grad():
                oracle.append(teacher(batch, truth.state)["joint_log_prob"].exp().numpy())
        patterns = truth.simulate(batch, job["seed"] + t)
        days.append(MarketDay(str(date(2020, 1, 1) + timedelta(days=t)), batch, patterns))
    return dict(
        train=days[:train],
        validation=days[train : train + validation],
        test=days[train + validation :],
    ), np.asarray(oracle)


def build(job, train):
    teacher = teacher_model(job["cells"])
    model = DifferentiableMarket(replace(teacher.config, seed=job["seed"]))
    model.configure_features(train)
    with torch.no_grad():
        if job["initialization"] == "far":
            rng = torch.Generator().manual_seed(job["seed"] + 710000)
            model.means.add_(2.0 * torch.randn(model.means.shape, generator=rng, dtype=DTYPE))
            sd = model.cholesky().diagonal(dim1=-2, dim2=-1)
            new_sd = sd * torch.exp(0.8 * torch.randn(sd.shape, generator=rng, dtype=DTYPE))
            model.raw_cholesky.diagonal(dim1=-2, dim2=-1).copy_(
                torch.log(torch.expm1(new_sd - 1e-4))
            )
            noise = 2.0 * torch.randn(model.mixture_logits.shape, generator=rng, dtype=DTYPE)
            model.mixture_logits.add_(noise - noise.mean(-1, keepdim=True))
        elif job["initialization"] == "teacher":
            source = dict(teacher.named_parameters())
            for name, p in model.named_parameters():
                p.copy_(source[name])
            # Preserve the C5 candidate buffers/regularizer parameterization.
            model.intensity_bias.add_(teacher.base_log_intensity - model.base_log_intensity)
            center = (model.feature_center - teacher.feature_center) / teacher.feature_scale
            scale = model.feature_scale / teacher.feature_scale
            model.intensity_bias.add_(teacher.intensity_features @ center)
            model.intensity_features.mul_(scale)
            model.behavior_bias.add_((teacher.behavior_features @ center)[None, :])
            model.behavior_features.mul_(scale[None, :])
        elif job["initialization"] != "original":
            raise ValueError(job["initialization"])
    return model


def objective_parts(model, train, grad=False, beta=0.15):
    state = model.initial_state()
    values = {
        k: state.common for k in ("current_joint", "current_count", "free_joint", "free_count")
    }
    for i, day in enumerate(train):
        parts, out = model.day_loss(day, state)
        values["current_joint"] = values["current_joint"] + parts["joint_nll"]
        values["current_count"] = values["current_count"] + parts["count_nll"]
        if i + 1 < len(train):
            future_state = model.transition(state, day.batch, out)
            future_batch = model.future_batch(train[i + 1].batch, day.batch)
            future, _ = model.loss(future_batch, train[i + 1].patterns, future_state)
            values["free_joint"] = values["free_joint"] + future["joint_nll"]
            values["free_count"] = values["free_count"] + future["count_nll"]
        state = model.transition(state, day.batch, out, day.patterns)
    values = {k: v / len(train) for k, v in values.items()}
    values["likelihood_weighted"] = values["current_joint"] + 0.05 * values["current_count"]
    values["auxiliary_weighted"] = beta * (values["free_joint"] + 0.05 * values["free_count"])
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    values["regularizer_raw"] = model.regularizer()
    values["regularizer_normalized"] = values["regularizer_raw"] / count
    return values if grad else {k: float(v.detach()) for k, v in values.items()}


def digest_data(split):
    return hashlib.sha256(
        json.dumps(
            {s: [d.to_dict() for d in split[s]] for s in ("train", "validation")},
            sort_keys=True,
            allow_nan=False,
        ).encode()
    ).hexdigest()


def protocol():
    return dict(
        version=1,
        created_utc=now(),
        jobs=jobs(),
        seeds=SEEDS,
        policy=POLICY,
        teacher_source=str((OLD / "protocol.json").relative_to(BASE)),
        teacher_protocol_sha256=old.digest(OLD / "protocol.json"),
        teacher_config=TEACHER["teacher_config"],
        teacher_parameters=TEACHER["teacher_parameters"],
        split_ratio=[20, 8, 12],
        features="Normal(0,.9), cells x 2 each day, numpy default_rng(seed); same prefix across larger time windows.",
        simulation="Unchanged C5 MarketRuntime.simulate, seed+t each day, NB dispersion80 and multinomial marks.",
        initialization=dict(
            original="Unchanged C5 constructor, train-only feature standardization.",
            far=dict(
                base="original",
                seed_offset=710000,
                mean_additive_sd=2.0,
                log_standard_deviation_additive_sd=0.8,
                mixture_logit_additive_sd=2.0,
                draws="Independent Gaussian perturbations; subtract within-group logit perturbation mean to remove common-logit redundancy. Fixed draws without rejection or redraw.",
            ),
            teacher="Copy teacher named parameters into the same candidate buffers, absorb teacher-vs-candidate base-intensity difference into trainable intensity_bias, and reexpress feature slopes/intercepts after train-only standardization. This preserves the complete teacher prediction function at initialization.",
        ),
        training=dict(
            learning_rate=0.025,
            count_weight=0.05,
            multi_step_weight=0.15,
            regularization_default=0.001,
            optimizer="Adam",
            gradient_clip=10.0,
            full_sequence_BPTT=True,
        ),
        regularizer="Unchanged implementation: quadratic main coefficients including means; Gaussian scale penalty anchored at fixed .45, not perturbed initialization. prior_means is unused by this regularizer.",
        selection="Same unregularized mean daily validation joint NLL+.05 count NLL. All 45 fits finish and selected checkpoint hashes are sealed before test data or oracle scoring is generated.",
        diagnostics="Initial and selected observed likelihood, expected-feedback auxiliary loss and raw/normalized/weighted regularizer; unclipped objective-component gradient norms at selected parameters and teacher initialization; centered P/P_E W2/TV and label matching and parameter errors for identifiable directions; test joint KL against teacher at same rolling one-day origin.",
        load_gate="One numeric worker, all BLAS/Torch threads1. Check 1-minute uptime load before each fit/scoring job; if above 12, stop and retry when load is lower. Active fit not interrupted solely by load.",
        original_source_sha256={
            str(p.relative_to(BASE)): old.digest(p)
            for p in (
                BASE / "backend/oransim/research/dgd/world_model/differentiable_market.py",
                BASE / "backend/scripts/dgd/main_experiments/common.py",
                BASE / "backend/scripts/dgd/main_experiments/controlled.py",
            )
        },
    )


def beta(job):
    return float(job.get("multi_step_weight", 0.15))
