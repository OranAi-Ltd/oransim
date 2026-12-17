"""Controlled comparators with validation-only selection and deferred test scoring.

The recurrent teacher and choice teachers reproduce the existing controlled
experiments. All candidates within a teacher/seed receive identical observations.
Choice models are independently fitted and do not reuse the recurrent model.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from copy import deepcopy
from dataclasses import asdict, replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import torch
from torch import nn

SCRIPTS = Path(__file__).resolve().parents[1]
BASE = SCRIPTS.parents[2]
for directory in (SCRIPTS, BASE / "backend"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import evaluate_population_behavior as behavior
from choice_data import records_for
from oransim.research.dgd.world_model.differentiable_market import (
    DTYPE,
    DifferentiableMarket,
    MarketBatch,
    MarketConfig,
    MarketDay,
    MarketRuntime,
    MarketState,
    score_days,
)
from oransim.research.dgd.world_model.population_gru_projection import ProjectedGRUMarket

SEEDS = list(range(20260915, 20260925))
DYNAMIC_MODELS = (
    "dgd",
    "no_dynamics",
    "projected_gru",
    "deepar_joint",
    "training_history",
    "last_history",
    "ewma_history",
)
CHOICE_MODELS = ("joint_gaussian", "fixed_gaussian", "joint_discrete", "point", "direct_mlp")
CHOICE_PARAMETERS = {
    "mixture_logits",
    "means",
    "raw_cholesky",
    "choice_features",
    "choice_interaction",
    "raw_price_sensitivity",
}


def dynamics_teacher() -> DifferentiableMarket:
    """Dynamic population model."""
    config = MarketConfig(2, 2, 2, ("click", "like"), quadrature=9, dispersion=80.0)
    teacher = DifferentiableMarket(config)
    with torch.no_grad():
        teacher.base_log_intensity.fill_(-0.7)
        teacher.behavior_bias.copy_(torch.tensor([[-2.0, -2.3], [-1.3, -1.8]], dtype=DTYPE))
        teacher.behavior_features.copy_(torch.tensor([[1.5, -0.2], [0.4, 0.6]], dtype=DTYPE))
        teacher.memory_coefficients.copy_(torch.tensor([[4.0, -0.2], [0.8, 0.5]], dtype=DTYPE))
        teacher.dependencies[1, 0] = 1.1
        teacher.feedback[0, 0] = 0.8
        teacher.raw_retention[0] = 1.3
        teacher.raw_retention[3] = 0.8
        teacher.intensity_features[0] = 0.2
    return teacher


def choice_teacher(family: str) -> DifferentiableMarket:
    """Two-dimensional choice generators."""
    if family not in ("gaussian", "discrete"):
        raise ValueError("choice teacher must be gaussian or discrete")
    config = MarketConfig(
        2, 1, 2, ("click", "like"), dimensions=2, quadrature=7, seed=20260912, family=family
    )
    teacher = DifferentiableMarket(config)
    with torch.no_grad():
        teacher.means.copy_(
            torch.tensor([[[-1.5, 0.6], [1.2, -0.4]], [[-0.8, -1.0], [1.8, 1.0]]], dtype=DTYPE)
        )
        teacher.mixture_logits.copy_(torch.tensor([[0.4, -0.4], [-0.3, 0.3]], dtype=DTYPE))
        teacher.choice_features.copy_(torch.tensor([0.5, -0.25], dtype=DTYPE))
        teacher.choice_interaction.copy_(torch.tensor([[1.1, 0.3], [-0.2, 0.9]], dtype=DTYPE))
        teacher.raw_price_sensitivity.copy_(torch.tensor([0.1, 0.2, -0.15], dtype=DTYPE))
    return teacher


def controlled_protocol() -> dict:
    dynamic = dynamics_teacher()
    return {
        "seeds": SEEDS,
        "selection": "Every checkpoint is selected on validation observations; all jobs finish selection before any test scoring.",
        "dynamics": {
            "models": list(DYNAMIC_MODELS),
            "split_days": [20, 8, 12],
            "teacher_source": "backend/scripts/dgd/main_experiments/controlled.py",
            "teacher_config": asdict(dynamic.config),
            "teacher_parameters": {k: v.tolist() for k, v in dynamic.state_dict().items()},
            "features": "Independent normal(0, .9) inputs, 4 cells x 2 features, known before each predicted date.",
            "population": [1000.0, 800.0, 1000.0, 800.0],
            "observation_noise": "Original NB arrival simulation and multinomial joint marks; seed+t per day.",
            "model_initialization": "Original candidate initialization; train-only feature standardization. Teacher parameters are never copied into candidates.",
            "training": {
                "learning_rate": 0.025,
                "regularization": 0.001,
                "count_weight": 0.05,
                "multi_step_weight": 0.15,
            },
            "projected_gru": {
                "dimensions": 4,
                "family": "point",
                "components": 1,
                "learn_population": False,
            },
            "deepar_joint": {"widths": [8, 16], "lrs": [0.01], "calendar_features": 2},
            "history": {
                "tau": [1.0, 10.0, 100.0],
                "half_life": [1.0, 3.0, 7.0],
                "selection": "Validation event-weighted joint NLL",
            },
            "test": "One-day forecasts at all 12 test origins, conditioned on strictly earlier observed counts; oracle probabilities use the teacher state at the same origin.",
        },
        "choice": {
            "teachers": ["gaussian", "discrete"],
            "models": list(CHOICE_MODELS),
            "teacher_source": "backend/scripts/dgd/choice_data.py",
            "teacher_parameters": {
                family: {k: v.tolist() for k, v in choice_teacher(family).state_dict().items()}
                for family in ("gaussian", "discrete")
            },
            "split_markets": [20, 8, 40],
            "split_seed_offsets": [0, 100, 200],
            "opportunities_per_market": 4000,
            "products": 3,
            "outside_option": True,
            "attributes": "2 independent standard normal features per product",
            "prices": "Independent Uniform(.1, 2.5) per product",
            "gaussian": {"components": 2, "dimensions": 2, "quadrature_per_dimension": 7},
            "discrete": {"components": 4, "dimensions": 2},
            "direct_mlp": {
                "inputs": ["attribute_1", "attribute_2", "price"],
                "layers": [3, 16, 1],
                "activation": "tanh",
                "shared_across_products": True,
                "outside_utility": 0.0,
                "normalization": "Train-only product input mean and population standard deviation",
            },
            "training": {
                "learning_rate": 0.03,
                "regularization": 0.0001,
                "clip": 10.0,
                "objective": "Mean per-market opportunity-normalized multinomial NLL",
            },
            "high_order_scoring": "Frozen Gaussian candidates and teachers additionally reevaluated at 25 nodes per dimension; this does not affect selection.",
            "scope": "Independently fitted choice task; oracle response predictions in fresh attribute/price contexts.",
        },
    }


def controlled_jobs() -> list[dict]:
    jobs = []
    for seed in SEEDS:
        for variant in DYNAMIC_MODELS:
            jobs.append(
                dict(
                    id=f"controlled/dynamics/{seed}/{variant}",
                    task="dynamics",
                    experiment="C5",
                    model=variant,
                    teacher="dynamic",
                    variant=variant,
                    seed=seed,
                )
            )
        for family in ("gaussian", "discrete"):
            for variant in CHOICE_MODELS:
                jobs.append(
                    dict(
                        id=f"controlled/choice/{family}/{seed}/{variant}",
                        task="choice",
                        experiment="C5",
                        model=variant,
                        teacher=family,
                        variant=variant,
                        seed=seed,
                    )
                )
    return jobs


def dynamics_data(seed: int, *, include_test: bool = False):
    """Test days and their oracle probabilities are generated only for scoring."""
    teacher = dynamics_teacher()
    truth = MarketRuntime(teacher).branch()
    rng = np.random.default_rng(seed)
    days, oracle, oracle_arrivals = [], [], []
    for t in range(40 if include_test else 28):
        batch = MarketBatch.create(
            [0, 1, 0, 1], [0, 0, 1, 1], rng.normal(0, 0.9, (4, 2)), [1000.0, 800.0, 1000.0, 800.0]
        )
        if include_test and t >= 28:
            with torch.no_grad():
                output = teacher(batch, truth.state)
                oracle.append(output["joint_log_prob"].exp().numpy())
                oracle_arrivals.append(output["exposures"].numpy())
        counts = truth.simulate(batch, seed + t)
        days.append(MarketDay(str(date(2020, 1, 1) + timedelta(days=t)), batch, counts))
    split = dict(train=days[:20], validation=days[20:28], test=days[28:])
    return split, np.asarray(oracle), np.asarray(oracle_arrivals)


def choice_data(family: str, seed: int, *, include_test: bool = False):
    teacher = choice_teacher(family)
    train, _ = records_for(teacher, seed, 20)
    validation, _ = records_for(teacher, seed + 100, 8)
    test, oracle = records_for(teacher, seed + 200, 40) if include_test else ([], None)
    return dict(train=train, validation=validation, test=test), oracle


class DirectChoiceMLP(nn.Module):
    """Shared product utility from its attributes and price, with an outside option."""

    def __init__(self, seed: int):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.utility = nn.Sequential(nn.Linear(3, 16), nn.Tanh(), nn.Linear(16, 1)).to(DTYPE)
        self.register_buffer("center", torch.zeros(3, dtype=DTYPE))
        self.register_buffer("scale", torch.ones(3, dtype=DTYPE))

    @staticmethod
    def inputs(attributes, prices):
        return torch.cat(
            (
                torch.as_tensor(attributes, dtype=DTYPE),
                torch.as_tensor(prices, dtype=DTYPE)[:, None],
            ),
            1,
        )

    def configure(self, train):
        x = torch.cat([self.inputs(row["attributes"], row["prices"]) for row in train])
        self.center.copy_(x.mean(0))
        self.scale.copy_(x.std(0, correction=0).clamp_min(1e-6))

    def choice(self, attributes, population, prices=None, available=None):
        x = self.inputs(attributes, prices)
        utility = self.utility((x - self.center) / self.scale).flatten()
        if available is not None:
            utility = utility.masked_fill(~torch.as_tensor(available, dtype=torch.bool), -torch.inf)
        q = torch.softmax(torch.cat((utility.new_zeros(1), utility)), 0)
        return {"demand": q * torch.as_tensor(population, dtype=DTYPE).sum()}


def _choice_model(job):
    variant = job["variant"]
    if variant == "direct_mlp":
        return DirectChoiceMLP(job["seed"])
    config = MarketConfig(2, 1, 2, ("click", "like"), dimensions=2, quadrature=7, seed=job["seed"])
    if variant == "fixed_gaussian":
        config = replace(config, learn_population=False)
    elif variant == "joint_discrete":
        config = replace(config, family="discrete", components=4)
    elif variant == "point":
        config = replace(config, family="point", components=1, learn_population=False)
    elif variant != "joint_gaussian":
        raise ValueError(f"Unknown choice variant: {variant}")
    return DifferentiableMarket(config)


def _dynamic_model(job):
    config = replace(dynamics_teacher().config, seed=job["seed"])
    if job["variant"] == "projected_gru":
        return ProjectedGRUMarket(
            replace(config, family="point", components=1, dimensions=4, learn_population=False)
        )
    if job["variant"] not in ("dgd", "no_dynamics"):
        raise ValueError(f"Unknown dynamic market variant: {job['variant']}")
    return DifferentiableMarket(replace(config, dynamic=job["variant"] == "dgd"))


def _save(checkpoint, payload):
    checkpoint = Path(checkpoint)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, checkpoint)
    checkpoint.chmod(0o600)


def _observations_digest(split):
    records = {
        key: [row.to_dict() if isinstance(row, MarketDay) else row for row in split[key]]
        for key in ("train", "validation")
    }
    return hashlib.sha256(json.dumps(records, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _dynamic_real_data(job, split):
    from .common import RealData

    config = replace(dynamics_teacher().config, seed=job["seed"])
    return RealData(
        key=f"controlled/dynamics/{job['seed']}",
        raw={key: [day.to_dict() for day in rows] for key, rows in split.items()},
        split=split,
        config=config,
        base_log_intensity=None,
        reference_rates=None,
    )


def _deepar_job(job):
    return dict(
        model="deepar_joint",
        seed=job["seed"],
        widths=[8, 16],
        lrs=[0.01],
        calendar_features=2,
        horizons=[1],
    )


def _choice_tensors(records):
    return {
        key: torch.tensor([row[key] for row in records], dtype=DTYPE)
        for key in ("attributes", "prices", "population", "counts")
    }


def _choice_probabilities(model, data):
    """Batch the existing choice integral across independent market contexts."""
    attributes, price, mass = data["attributes"], data["prices"], data["population"]
    if isinstance(model, DirectChoiceMLP):
        x = torch.cat((attributes, price[..., None]), -1)
        utility = model.utility((x - model.center) / model.scale).squeeze(-1)
        return torch.cat((utility.new_zeros((len(utility), 1)), utility), -1).softmax(-1)
    group = torch.arange(model.config.groups)
    nodes, logweights = model.population_nodes(group, model.initial_state())
    utility = (attributes @ model.choice_features)[:, None, None, None, :] + torch.einsum(
        "gkqd,mbd->mgkqb", nodes, attributes @ model.choice_interaction
    )
    sensitivity = torch.nn.functional.softplus(
        model.raw_price_sensitivity[0] + nodes @ model.raw_price_sensitivity[1:]
    )
    utility = utility - sensitivity[None, ..., None] * price[:, None, None, None, :]
    probabilities = torch.cat((torch.zeros_like(utility[..., :1]), utility), -1).softmax(-1)
    component = (probabilities * logweights.exp()[None, ..., None]).sum(3)
    return (component.sum(2) * mass[..., None]).sum(1) / mass.sum(1, keepdim=True)


def _choice_nll(model, data):
    probability = _choice_probabilities(model, data)
    return (
        -(data["counts"] * probability.clamp_min(1e-15).log())
        .sum(1)
        .div(data["counts"].sum(1))
        .mean()
    )


def _fit_choice(job, split, policy, checkpoint):
    from .common import EarlyStopping

    model = _choice_model(job)
    if isinstance(model, DirectChoiceMLP):
        model.configure(split["train"])
        parameters = list(model.parameters())
    else:
        parameters = [
            p
            for name, p in model.named_parameters()
            if name in CHOICE_PARAMETERS and p.requires_grad
        ]
    count = sum(p.numel() for p in parameters)
    train = _choice_tensors(split["train"])
    validation = _choice_tensors(split["validation"])
    optimizer = torch.optim.Adam(parameters, lr=0.03)
    stopper = EarlyStopping(policy)
    snapshot, trace = None, []
    for epoch in range(1, policy["epochs"] + 1):
        optimizer.zero_grad()
        loss = _choice_nll(model, train)
        penalty = sum(p.square().sum() for p in parameters) / count
        objective = loss + 1e-4 * penalty
        if not torch.isfinite(objective):
            raise RuntimeError("nonfinite controlled choice objective")
        objective.backward()
        torch.nn.utils.clip_grad_norm_(
            parameters, policy.get("clip", 10.0), error_if_nonfinite=True
        )
        optimizer.step()
        with torch.no_grad():
            value = float(_choice_nll(model, validation))
        improved, stop = stopper.observe(epoch, value)
        if improved:
            snapshot = deepcopy(model.state_dict())
        trace.append(dict(epoch=epoch, train_nll=float(loss.detach()), validation=value))
        if stop:
            break
    if snapshot is None:
        raise RuntimeError("No controlled choice checkpoint selected")
    _save(checkpoint, dict(weights=snapshot))
    return dict(
        selected_epoch=stopper.best_epoch,
        epochs_run=epoch,
        validation=stopper.best_value,
        parameters=count,
        trace=trace,
        hit_epoch_cap=epoch == policy["epochs"],
    )


def fit_controlled(job: dict, policy: dict, checkpoint: Path) -> dict:
    """Fit or select one method without computing any test metric."""
    start = time.perf_counter()
    if job["task"] == "choice":
        split, _ = choice_data(job["teacher"], job["seed"])
        selection = _fit_choice(job, split, policy, checkpoint)
    elif job["task"] == "dynamics":
        split, _, _ = dynamics_data(job["seed"])
        variant = job["variant"]
        if variant == "deepar_joint":
            from .baselines import fit_baseline

            selection = fit_baseline(
                _deepar_job(job), _dynamic_real_data(job, split), policy, checkpoint
            )
        elif variant in behavior.BASELINES:
            data = {
                key: np.asarray([day.patterns.numpy() for day in rows])
                for key, rows in split.items()
            }
            choice = behavior.select_history(data)[variant]
            selection = dict(
                selected=choice["selected"],
                candidates=choice["candidates"],
                validation=choice["selected"]["validation_nll"],
                parameters=0,
            )
            _save(checkpoint, dict(history_selection=choice["selected"]))
        else:
            from .common import fit_market_uniform

            model = _dynamic_model(job)
            state, report = fit_market_uniform(
                model,
                split["train"],
                split["validation"],
                policy,
                learning_rate=0.025,
                regularization=0.001,
                count_weight=0.05,
                multi_step_weight=0.15,
            )
            selection = dict(report)
            selection["parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
            _save(checkpoint, dict(weights=model.state_dict(), state=state.to_dict()))
    else:
        raise ValueError("Unknown controlled task")
    selection.update(
        train_seconds=time.perf_counter() - start,
        train_validation_sha256=_observations_digest(split),
        snapshot_sha256=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
    )
    return selection


def _oracle_scores(oracle, predicted):
    oracle = np.asarray(oracle)
    predicted = np.asarray(predicted)
    if oracle.shape != predicted.shape or not np.isfinite(predicted).all():
        raise ValueError("Invalid controlled probability predictions")
    if not np.allclose(predicted.sum(-1), 1.0, atol=1e-8):
        raise ValueError("Controlled probabilities do not sum to one")
    per_unit = (
        oracle * (np.log(np.maximum(oracle, 1e-15)) - np.log(np.maximum(predicted, 1e-15)))
    ).sum(-1)
    return dict(joint_kl=float(per_unit.mean()), unit_joint_kl=per_unit.tolist())


@torch.no_grad()
def score_controlled(job: dict, selection: dict, checkpoint: Path) -> dict:
    """Read the frozen selection and evaluate oracle probabilities on held-out data."""
    checkpoint = Path(checkpoint)
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != selection["snapshot_sha256"]:
        raise ValueError("Controlled checkpoint changed after validation selection")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if job["task"] == "choice":
        split, oracle = choice_data(job["teacher"], job["seed"], include_test=True)
        model = _choice_model(job)
        model.load_state_dict(payload["weights"])
        test_data = _choice_tensors(split["test"])
        predicted = _choice_probabilities(model, test_data).numpy()
        result = _oracle_scores(oracle, predicted)
        result.update(
            kl=result["joint_kl"],
            share_mae=float(np.abs(predicted - oracle).mean()),
            oracle=oracle.tolist(),
            predicted=predicted.tolist(),
            attributes=[row["attributes"] for row in split["test"]],
            prices=[row["prices"] for row in split["test"]],
        )
        teacher = choice_teacher(job["teacher"])

        def refined(original):
            if (
                not isinstance(original, DifferentiableMarket)
                or original.config.family != "gaussian"
            ):
                return original
            high = DifferentiableMarket(replace(original.config, quadrature=25))
            weights = dict(original.state_dict())
            weights.update(nodes=high.nodes, node_weights=high.node_weights)
            high.load_state_dict(weights)
            return high

        high_model, high_teacher = refined(model), refined(teacher)
        high_predicted = _choice_probabilities(high_model, test_data).numpy()
        high_oracle = _choice_probabilities(high_teacher, test_data).numpy()
        result["high_order"] = dict(
            **_oracle_scores(high_oracle, high_predicted),
            share_mae=float(np.abs(high_predicted - high_oracle).mean()),
            probability_change=float(np.abs(high_predicted - predicted).max()),
            oracle_probability_change=float(np.abs(high_oracle - oracle).max()),
            oracle=high_oracle.tolist(),
            predicted=high_predicted.tolist(),
        )
    else:
        split, oracle, oracle_arrivals = dynamics_data(job["seed"], include_test=True)
        variant = job["variant"]
        if variant == "deepar_joint":
            from .baselines import forecast_baseline

            rows = forecast_baseline(
                _deepar_job(job), _dynamic_real_data(job, split), selection, checkpoint
            )["1"]
            predicted, arrivals = rows["q"], rows["arrivals"]
        elif variant in behavior.BASELINES:
            data = {
                key: np.asarray([day.patterns.numpy() for day in rows])
                for key, rows in split.items()
            }
            selected = payload["history_selection"]
            rows = behavior.history_forecasts(
                data, "test", variant, selected["tau"], selected["half_life"]
            )[1]
            predicted = np.asarray([row[0] for row in rows])
            arrivals = np.asarray([row[1] for row in rows])
        else:
            model = _dynamic_model(job)
            model.load_state_dict(payload["weights"])
            state = MarketState.from_dict(payload["state"])
            _, state = score_days(model, split["validation"], state)
            predictions, arrival_predictions = [], []
            for day in split["test"]:
                output = model(day.batch, state)
                predictions.append(output["joint_log_prob"].exp().numpy())
                arrival_predictions.append(output["exposures"].numpy())
                state = model.transition(state, day.batch, output, day.patterns)
            predicted, arrivals = np.asarray(predictions), np.asarray(arrival_predictions)
        outcomes = dynamics_teacher().outcomes.numpy()
        result = _oracle_scores(oracle, predicted)
        marginal_error = np.abs(np.asarray(predicted) @ outcomes - oracle @ outcomes)
        y = np.asarray([day.patterns.numpy() for day in split["test"]])
        action_error = np.abs(
            (np.asarray(arrivals)[..., None] * (np.asarray(predicted) @ outcomes)).sum(1)
            - (y @ outcomes).sum(1)
        )
        result.update(
            marginal_probability_mae=float(marginal_error.mean()),
            behavioral_count_mae=float(action_error.mean()),
            oracle_arrival_mae=float(np.abs(np.asarray(arrivals) - oracle_arrivals).mean()),
            dates=[day.date for day in split["test"]],
            oracle=oracle.tolist(),
            predicted=np.asarray(predicted).tolist(),
            oracle_arrivals=oracle_arrivals.tolist(),
            predicted_arrivals=np.asarray(arrivals).tolist(),
            observed_patterns=y.tolist(),
            marginal_absolute_error=marginal_error.tolist(),
            action_absolute_error=action_error.tolist(),
        )
    if _observations_digest(split) != selection["train_validation_sha256"]:
        raise ValueError("Controlled train/validation observations changed after fitting")
    return result
