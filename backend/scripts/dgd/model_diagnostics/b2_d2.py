"""A4 d=2 checkpoint analysis."""

import fcntl
import json
import os

import numpy as np
import torch
from b7_common import CHECKPOINTS, now
from b7_train import load_gate
from common import BASE, OUT, loading, requad
from main_experiments import common as old
from oransim.research.dgd.world_model.differentiable_market import (
    DifferentiableMarket,
    MarketBatch,
    MarketConfig,
)

D2 = OUT / "b2-d2"
MANIFEST = OUT.parent / "training/A4-d2-checkpoints.json"
NOTIFICATION = "A4-d2"
QUADRATURE = (7, 15, 25, 35, 49, 61)


def covariance_correlation(covariance):
    sd = np.sqrt(np.maximum(np.diagonal(covariance, axis1=-2, axis2=-1), 0.0))
    return covariance / (sd[..., :, None] * sd[..., None, :])


def outcome_correlation(q, outcomes):
    means = q @ outcomes
    second = np.einsum("...p,ph,pj->...hj", q, outcomes, outcomes)
    sd = np.sqrt(means * (1 - means))
    return (second - means[..., :, None] * means[..., None, :]) / (
        sd[..., :, None] * sd[..., None, :]
    )


@torch.no_grad()
def analytic_latent(model):
    loadings = loading(model)
    cov = model.cholesky() @ model.cholesky().transpose(-1, -2)
    rows = []
    for distribution in ("P", "P_E"):
        means = model.means.clone()
        logweights = model.mixture_logits.log_softmax(-1)
        if distribution == "P_E":
            gamma = model.intensity_loading
            logweights = logweights + means @ gamma + 0.5 * ((cov @ gamma) * gamma).sum(-1)
            means += cov @ gamma
        pi = logweights.softmax(-1)
        center = (pi[:, :, None] * means).sum(1)
        delta = means - center[:, None, :]
        total = (pi[:, :, None, None] * (cov + delta[:, :, :, None] * delta[:, :, None, :])).sum(1)
        projected = torch.einsum("hd,gde,je->ghj", loadings, total, loadings).numpy()
        correlation = covariance_correlation(projected)
        for group in range(model.config.groups):
            rows.append(
                dict(
                    distribution=distribution,
                    group=group,
                    covariance=total[group].tolist(),
                    projected_covariance=projected[group].tolist(),
                    correlation=correlation[group].tolist(),
                )
            )
    return rows


@torch.no_grad()
def day_output(model, day, state, chunk_size=8):
    """Cell chunks bound memory at high tensor-product quadrature orders."""
    batch = day.batch
    pieces = []
    latent = []
    for start in range(0, len(batch.group), chunk_size):
        stop = start + chunk_size
        part = MarketBatch(
            batch.group[start:stop],
            batch.campaign[start:stop],
            batch.features[start:stop],
            batch.population[start:stop],
            batch.effort[start:stop],
        )
        output = model(part, state)
        pieces.append(output)
        u, logw = model.population_nodes(part.group, state)
        x = (part.features - model.feature_center) / model.feature_scale
        alpha = (
            model.base_log_intensity[part.campaign, part.group]
            + model.intensity_bias[part.campaign, part.group]
            + x @ model.intensity_features
            + state.common
            + state.supply[part.campaign]
        )
        lograte = (alpha[:, None, None] + u @ model.intensity_loading).clamp(-16, 10)
        weights = (logw + lograte).flatten(1).softmax(-1)
        u = u.flatten(1, 2)
        mean = (weights[:, :, None] * u).sum(1)
        delta = u - mean[:, None, :]
        covariance = torch.einsum("bn,bni,bnj->bij", weights, delta, delta)
        projected = torch.einsum(
            "hd,bde,je->bhj", loading(model), covariance, loading(model)
        ).numpy()
        latent.extend(covariance_correlation(projected))
    result = {
        name: torch.cat([p[name] for p in pieces], 0)
        for name in ("exposures", "actions", "joint_log_prob", "marginals")
    }
    return result, np.asarray(latent)


@torch.no_grad()
def evaluate(original, data, q):
    model = requad(original, q)
    state = model.initial_state()
    outcomes = model.outcomes.numpy()
    probabilities = []
    masses = []
    latent = []
    within = []
    contexts = []
    for section in ("train", "validation", "test"):
        for day in data.split[section]:
            output, lc = day_output(model, day, state)
            if section == "test":
                p = output["joint_log_prob"].exp().numpy()
                n = output["exposures"].numpy()
                bc = outcome_correlation(p, outcomes)
                probabilities.extend(p)
                masses.extend(n)
                latent.extend(lc)
                within.extend(bc)
                for cell in range(len(p)):
                    contexts.append(
                        dict(
                            date=day.date,
                            cell=cell,
                            expected_arrivals=float(n[cell]),
                            click_hate=float(bc[cell, 0, -1]),
                            latent_click_hate=float(lc[cell, 0, -1]),
                        )
                    )
            state = model.transition(state, day.batch, output, day.patterns)
    weights = np.asarray(masses)
    weights /= weights.sum()
    pooled = weights @ np.asarray(probabilities)
    return dict(
        quadrature_per_axis=q,
        nodes_per_component=q * q,
        pooled_q=pooled.tolist(),
        pooled_behavior_correlation=outcome_correlation(pooled, outcomes).tolist(),
        arrival_weighted_within_behavior_correlation=np.einsum(
            "b,bij->ij", weights, np.asarray(within)
        ).tolist(),
        arrival_weighted_within_latent_correlation=np.einsum(
            "b,bij->ij", weights, np.asarray(latent)
        ).tolist(),
        contexts=contexts,
    )


def manifest():
    value = json.loads(MANIFEST.read_text())
    family = BASE / value["family_seal"]
    assert old.digest(family) == value["family_sha256"]
    family_value = json.loads(family.read_text())
    suite = family.parent / "A4-selection-seal.json"
    assert old.digest(suite) == family_value["suites"]["A4"]
    sealed = json.loads(suite.read_text())
    assert len(value["checkpoints"]) == 6
    jobs = []
    for row in value["checkpoints"]:
        checkpoint = BASE / row["checkpoint"]
        selection = BASE / row["selection"]
        entry = sealed["jobs"][checkpoint.stem]
        assert old.digest(checkpoint) == row["sha256"] == entry["checkpoint"]
        assert old.digest(selection) == entry["selections"]
        selected = json.loads(selection.read_text())
        assert selected["snapshot_sha256"] == row["sha256"]
        assert selected["job"]["dimensions"] == 2 and selected["job"]["key"] in (
            "kuairand/standard",
            "kuairand/random",
        )
        jobs.append(selected["job"])
    assert len({j["id"] for j in jobs}) == 6
    assert all(
        sum(j["key"] == key for j in jobs) == 3 for key in ("kuairand/standard", "kuairand/random")
    )
    return value


def run():
    lock = (CHECKPOINTS / ".worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    D2.mkdir(exist_ok=True)
    old.write_json(D2 / "runner.json", dict(pid=os.getpid(), utc=now(), notification=NOTIFICATION))
    metadata = manifest()
    old.write_json(
        D2 / "protocol.json",
        dict(
            notification=NOTIFICATION,
            manifest_sha256=old.digest(MANIFEST),
            family_sha256=metadata["family_sha256"],
            quadrature_sequence=list(QUADRATURE),
            convergence="Successive pooled outcome and arrival-weighted within-context latent correlation matrices maxabs difference<1e-4; pooled-q TV<1e-5. Convergence is evaluated through Q=61.",
            samples_per_checkpoint=2000000,
            sampling="Multinomial pattern draws from the full context/arrival-weighted joint mark distribution; includes Bernoulli variability, lower-triangular dependencies, memory/fatigue intercepts.",
            state="Every model and quadrature order replays the same observed history through train/validation/test.",
            analytic="Per-cohort P and unclipped analyticP_E covariance, projected by lambda_h^T Cov(U)lambda_j.",
            contextual="Clipped arrival-weighted within-cell correlations are averaged by predicted contact counts. Pooled behavior correlation includes between-context mean differences; within-context behavior correlation also retained.",
            no_second_worker=True,
        ),
    )
    (D2 / "protocol.sha256").write_text(old.digest(D2 / "protocol.json") + "  protocol.json\n")
    for item in metadata["checkpoints"]:
        path = BASE / item["checkpoint"]
        target = D2 / (path.stem + ".json")
        if target.exists():
            assert json.loads(target.read_text())["checkpoint_sha256"] == item["sha256"]
            continue
        load_gate("B2-d2-" + path.stem)
        payload = torch.load(path, map_location="cpu", weights_only=True)
        job = payload["job"]
        assert (
            job["id"] == path.stem
            and job == json.loads((BASE / item["selection"]).read_text())["job"]
        )
        model = DifferentiableMarket(MarketConfig(**payload["config"]))
        model.load_state_dict(payload["state_dict"])
        data = old.load_real(job["key"])
        assert model.config.dimensions == 2 and len(model.config.heads) == 7
        assert tuple(model.config.heads) == tuple(data.config.heads)
        assert [h.removeprefix("is_") for h in model.config.heads] == [
            "click",
            "long_view",
            "like",
            "follow",
            "comment",
            "forward",
            "hate",
        ]
        day = data.split["train"][0]
        state = model.initial_state()
        with torch.no_grad():
            direct = model(day.batch, state)
            chunked, _ = day_output(model, day, state)
            mark_error = float((direct["joint_log_prob"] - chunked["joint_log_prob"]).abs().max())
            arrival_error = float(
                (
                    (direct["exposures"] - chunked["exposures"]).abs() / (1 + direct["exposures"])
                ).max()
            )
        assert mark_error < 1e-10 and arrival_error < 1e-12
        previous = None
        refinement = []
        converged = False
        quadrature_summaries = []
        for q in QUADRATURE:
            load_gate("B2-d2-" + path.stem + "-q" + str(q))
            print(
                json.dumps(dict(event="B2_d2_quadrature_start", id=job["id"], q=q, utc=now())),
                flush=True,
            )
            result = evaluate(model, data, q)
            quadrature_summaries.append({k: v for k, v in result.items() if k != "contexts"})
            if previous is not None:
                behavior = float(
                    np.max(
                        abs(
                            np.array(result["pooled_behavior_correlation"])
                            - np.array(previous["pooled_behavior_correlation"])
                        )
                    )
                )
                latent = float(
                    np.max(
                        abs(
                            np.array(result["arrival_weighted_within_latent_correlation"])
                            - np.array(previous["arrival_weighted_within_latent_correlation"])
                        )
                    )
                )
                tv = float(
                    np.sum(abs(np.array(result["pooled_q"]) - np.array(previous["pooled_q"]))) / 2
                )
                refinement.append(
                    dict(
                        previous=previous["quadrature_per_axis"],
                        current=q,
                        behavior_max_difference=behavior,
                        latent_max_difference=latent,
                        pooled_q_tv=tv,
                    )
                )
                converged = behavior < 1e-4 and latent < 1e-4 and tv < 1e-5
                if converged:
                    break
            previous = result
        rng = np.random.default_rng(int(job["seed"]) + 61106)
        samples = 2000000
        counts = rng.multinomial(samples, np.asarray(result["pooled_q"]))
        simulated = outcome_correlation(counts / samples, model.outcomes.numpy())
        psi = torch.tril(model.dependencies, -1).detach().numpy()
        l = loading(model).detach().numpy()
        record = dict(
            job=job,
            checkpoint=str(path.relative_to(BASE)),
            checkpoint_sha256=item["sha256"],
            notification=NOTIFICATION,
            heads=list(model.config.heads),
            loadings=l.tolist(),
            gamma=model.intensity_loading.detach().tolist(),
            psi_hate_from=psi[-1, :-1].tolist(),
            feedback_hate=model.feedback[-1].detach().tolist(),
            click_memory_hate=float(model.memory_coefficients[0, -1].detach()),
            next_click_logit_derivative=float(
                (
                    model.feedback[-1, 0]
                    + (1 - model.raw_retention.sigmoid()[3]) * model.memory_coefficients[0, -1]
                ).detach()
            ),
            analytic_latent=analytic_latent(model),
            integration=result,
            refinement=refinement,
            quadrature_summaries=quadrature_summaries,
            converged=converged,
            samples=samples,
            simulated_behavior_correlation=simulated.tolist(),
            simulated_pattern_counts=counts.tolist(),
            chunk_check=dict(
                max_log_probability_difference=mark_error,
                max_relative_arrival_difference=arrival_error,
            ),
            completed_utc=now(),
        )
        old.write_json(target, record)
        print(
            json.dumps(
                dict(event="B2_d2_complete", id=job["id"], q=q, converged=converged, utc=now())
            ),
            flush=True,
        )


if __name__ == "__main__":
    load_gate("B2-d2")
    run()
