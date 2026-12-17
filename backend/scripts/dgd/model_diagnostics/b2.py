"""Loadings and simulated individual mark correlations on held-out contexts."""

import numpy as np
import torch
from common import REAL, kernel, load, loading, requad, table, warm, write
from main_experiments import common as old


def correlation(q, outcomes):
    means = q @ outcomes
    joint = (q * outcomes[:, 0] * outcomes[:, -1]).sum(-1)
    return (joint - means[..., 0] * means[..., -1]) / np.sqrt(
        means[..., 0] * (1 - means[..., 0]) * means[..., -1] * (1 - means[..., -1])
    )


@torch.no_grad()
def analyze(row, model, data, samples=2000000):
    model = requad(model, 61 if model.config.dimensions == 1 else model.config.quadrature)
    l = loading(model).numpy()
    psi = torch.tril(model.dependencies, -1).numpy()
    values = dict(
        key=row["key"],
        seed=int(row["seed"]),
        checkpoint=row["id"],
        gamma=model.intensity_loading.tolist(),
        heads=list(model.config.heads),
        loading=l.tolist(),
        psi_negative=psi[-1, :-1].tolist(),
        click_memory_negative=float(model.memory_coefficients[0, -1]),
        negative_feedback=model.feedback[-1].tolist(),
        next_click_logit_derivative=float(
            model.feedback[-1, 0]
            + (1 - model.raw_retention.sigmoid()[3]) * model.memory_coefficients[0, -1]
        ),
    )
    contexts = []
    probs = []
    masses = []
    latent = []
    state = warm(model, data)
    for day in data.split["test"]:
        out = model(day.batch, state)
        q = out["joint_log_prob"].exp().numpy()
        n = out["exposures"].numpy()
        cor = correlation(q, model.outcomes.numpy())
        for i in range(len(q)):
            contexts.append(
                dict(
                    key=row["key"],
                    seed=int(row["seed"]),
                    date=day.date,
                    cell=i,
                    correlation=cor[i],
                    expected_arrivals=n[i],
                )
            )
        probs.extend(q)
        masses.extend(n)
        # Arrival-conditioned node covariance; this also supports future d=2 fits.
        u, logw = model.population_nodes(day.batch.group, state)
        ko = kernel(model, day.batch, state)
        ew = (logw + ko["lograte"].clamp(-16, 10)).flatten(1).softmax(-1)
        uv = u.flatten(1, 2)
        mean = (ew[:, :, None] * uv).sum(1)
        diff = uv - mean[:, None, :]
        cov = torch.einsum("bn,bni,bnj->bij", ew, diff, diff)
        projected = torch.einsum("hd,bde,je->bhj", loading(model), cov, loading(model))
        sd = projected.diagonal(dim1=-2, dim2=-1).sqrt()
        corr = projected / (sd[:, :, None] * sd[:, None, :])
        latent.extend(corr.numpy())
        state = model.transition(state, day.batch, out, day.patterns)
    weights = np.array(masses)
    weights /= weights.sum()
    qmix = weights @ np.array(probs)
    rng = np.random.default_rng(int(row["seed"]) + 61106)
    counts = rng.multinomial(samples, qmix)
    samples_q = counts / samples
    values.update(
        exact_pooled_individual_correlation=float(correlation(qmix, model.outcomes.numpy())),
        simulated_individual_correlation=float(correlation(samples_q, model.outcomes.numpy())),
        sample_count=samples,
        exact_context_correlation_mean=float(np.mean([r["correlation"] for r in contexts])),
        exact_context_correlation_min=float(min(r["correlation"] for r in contexts)),
        exact_context_correlation_max=float(max(r["correlation"] for r in contexts)),
        positive_contexts=int(sum(r["correlation"] > 0 for r in contexts)),
        context_count=len(contexts),
        simulated_click=int(counts @ model.outcomes.numpy()[:, 0]),
        simulated_negative=int(counts @ model.outcomes.numpy()[:, -1]),
        arrival_weighted_latent_correlation=(
            np.einsum("b,bij->ij", weights, np.array(latent))
        ).tolist(),
    )
    return values, contexts


def main():
    results = []
    contexts = []
    flat = []
    for row in REAL:
        if not row["key"].startswith("kuairand"):
            continue
        values, cr = analyze(row, load(row), old.load_real(row["key"]))
        results.append(values)
        contexts.extend(cr)
        flat.append({k: v for k, v in values.items() if not isinstance(v, list)})
        for h, name in enumerate(values["heads"]):
            flat[-1]["lambda_" + name] = values["loading"][h][0]
        flat[-1]["gamma"] = values["gamma"][0]
        for h, name in enumerate(values["heads"][:-1]):
            flat[-1]["psi_hate_from_" + name] = values["psi_negative"][h]
        flat[-1]["B_hate"] = values["negative_feedback"][0]
        print("B2", row["id"], flush=True)
    write("b2-loadings-and-simulation.json", results)
    table("b2-summary.tsv", flat)
    table("b2-context-correlations.tsv", contexts)
    write(
        "b2-protocol.json",
        dict(
            integration_nodes=61,
            samples_per_checkpoint=2000000,
            sampling="Multinomial draws from the full autoregressive mark distribution, pooled over test contexts proportional to predicted arrivals. Equivalent to context/latent/Bernoulli sampling; exact moments supplied as Monte Carlo check.",
            state="Observed feedback through train, validation and preceding test dates; actual same-day covariates, no same-day outcomes used before prediction.",
            psi_direction="is_click precedes is_hate: Psi[hate,click] describes same-event click-to-hate conditioning, not a causal effect of hate on click.",
            future_click="Derivative of next-day click logit with respect to current group negative-feedback rate, holding all other rates and arrival dose fixed.",
        ),
    )


if __name__ == "__main__":
    main()
