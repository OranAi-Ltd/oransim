"""Between-component reweighting and within-component arrival selection."""

import argparse
import json
from copy import deepcopy

import torch
from common import BASE, OLD, ROWS, kernel, loading, path, requad, table, write
from main_experiments import common as old
from torch.nn import functional


def mark_nodes(model, batch, state):
    g, c = batch.group, batch.campaign
    x = (batch.features - model.feature_center) / model.feature_scale
    u, logw = model.population_nodes(g, state)
    base = (
        model.behavior_bias[g]
        + model.behavior_campaign[c]
        + x @ model.behavior_features.T
        + state.memory[g] @ model.memory_coefficients.T
        + state.fatigue[g, None] * model.fatigue_coefficients
        + state.common * model.environment_coefficients
    )
    logits = base[:, None, None, :] + u @ loading(model).T
    logits = (
        logits[:, :, :, None, :]
        + (model.outcomes @ torch.tril(model.dependencies, -1).T)[None, None, None, :, :]
    )
    conditional = (
        (model.outcomes[None, None, None, :, :] * logits - functional.softplus(logits))
        .sum(-1)
        .exp()
    )
    alpha = (
        model.base_log_intensity[c, g]
        + model.intensity_bias[c, g]
        + x @ model.intensity_features
        + state.common
        + state.supply[c]
    )
    lograte = alpha[:, None, None] + u @ model.intensity_loading
    return u, logw, lograte, conditional


def tv(p, q):
    return 0.5 * (p - q).abs().sum(-1)


@torch.no_grad()
def analyze(row, family):
    data = old.load_real(row["key"])
    model = old.build_market(
        data, int(row["seed"]), row["model"], int(row["components"]), int(row["quadrature"])
    )
    checkpoint = path(row)
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    model.load_state_dict(saved["state_dict"])
    high = requad(model, 101)
    shifted = deepcopy(high)
    variance = (
        high.cholesky()[..., 0, 0].square()
        if family == "gaussian"
        else torch.zeros_like(high.means[..., 0])
    )
    gamma = high.intensity_loading[0]
    mu = high.means[..., 0]
    pi = high.mixture_logits.softmax(-1)
    tilted_pi = (
        high.mixture_logits.log_softmax(-1) + gamma * mu + 0.5 * gamma**2 * variance
    ).softmax(-1)
    shifted.means[..., 0].add_(variance * gamma)
    between = ((tilted_pi - pi) * mu).sum(-1)
    within = (tilted_pi * variance * gamma).sum(-1)
    total = between + within
    distribution = []
    behavior = []
    state = model.initial_state()
    for g in range(model.config.groups):
        absolute = between[g].abs() + within[g].abs()
        distribution.append(
            dict(
                key=row["key"],
                seed=int(row["seed"]),
                model=row["model"],
                checkpoint=row["id"],
                group=g,
                gamma=float(gamma),
                between=float(between[g]),
                within=float(within[g]),
                total=float(total[g]),
                between_abs_share=float(between[g].abs() / absolute) if absolute else None,
                within_abs_share=float(within[g].abs() / absolute) if absolute else None,
                between_signed_share=float(between[g] / total[g]) if total[g] else None,
                within_signed_share=float(within[g] / total[g]) if total[g] else None,
                population_mean=float((pi[g] * mu[g]).sum()),
                arrival_weighted_mean=float((tilted_pi[g] * (mu[g] + variance[g] * gamma)).sum()),
            )
        )
    for split, days in data.split.items():
        for day in days:
            native = model(day.batch, state)
            if split == "test":
                batch = day.batch
                g = batch.group
                u, lw, lr, p = mark_nodes(high, batch, state)
                ps = mark_nodes(shifted, batch, state)[3] if family == "gaussian" else p
                w = high.node_weights[None, None, :, None]
                nodep = (p * w).sum(2)
                nodeps = (ps * w).sum(2)
                q0 = (pi[g, :, None] * nodep).sum(1)
                q_between = (tilted_pi[g, :, None] * nodep).sum(1)
                q_within = (pi[g, :, None] * nodeps).sum(1)
                q_full = (tilted_pi[g, :, None] * nodeps).sum(1)
                ew = (lw + lr.clamp(-16, 10)).flatten(1).softmax(-1).reshape(lw.shape)
                eu = (lw + lr).flatten(1).softmax(-1).reshape(lw.shape)
                qc = (ew[:, :, :, None] * p).sum((1, 2))
                qu = (eu[:, :, :, None] * p).sum((1, 2))
                clip_pi = ew.sum(-1)
                clip_cond = ew / clip_pi[:, :, None]
                qc_between = (clip_pi[:, :, None] * nodep).sum(1)
                qc_within = (pi[g, :, None] * (clip_cond[:, :, :, None] * p).sum(2)).sum(1)
                base_mu = mu[g] + state.shift[g, 0, None]
                clipped_between = ((clip_pi - pi[g]) * base_mu).sum(-1)
                clipped_component_mean = (clip_cond * u[..., 0]).sum(-1)
                clipped_within = (clip_pi * (clipped_component_mean - base_mu)).sum(-1)
                clipped_total = (ew * u[..., 0]).sum((1, 2)) - (pi[g] * base_mu).sum(-1)
                assert float((clipped_total - clipped_between - clipped_within).abs().max()) < 1e-12
                reference = kernel(high, batch, state)
                assert float((qc - reference["q"]).abs().max()) < 2e-12
                for prob in (q0, q_between, q_within, q_full, qc):
                    assert float((prob.sum(-1) - 1).abs().max()) < 2e-12
                metrics = dict(
                    tv_full=tv(q_full, q0),
                    tv_between_only=tv(q_between, q0),
                    tv_within_only=tv(q_within, q0),
                    tv_full_clip=tv(qc, q0),
                    tv_between_only_clip=tv(qc_between, q0),
                    tv_within_only_clip=tv(qc_within, q0),
                    tv_analytic_vs_clipped=tv(q_full, qc),
                    tv_analytic_vs_unclipped_quadrature=tv(q_full, qu),
                    clipped_between=clipped_between,
                    clipped_within=clipped_within,
                    clipped_total=clipped_total,
                    clipped_between_difference=clipped_between - between[g],
                    clipped_within_difference=clipped_within - within[g],
                    clipped_total_difference=clipped_total - total[g],
                )
                for i in range(len(g)):
                    behavior.append(
                        dict(
                            key=row["key"],
                            seed=int(row["seed"]),
                            model=row["model"],
                            checkpoint=row["id"],
                            date=day.date,
                            cell=i,
                            group=int(g[i]),
                            expected_arrivals=float(reference["exposures"][i]),
                            **{name: float(value[i]) for name, value in metrics.items()},
                        )
                    )
            state = model.transition(state, day.batch, native, day.patterns)
    return distribution, behavior


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", choices=("gaussian",), default="gaussian")
    args = parser.parse_args()
    variant = "joint_gaussian" if args.family == "gaussian" else "joint_discrete"
    selected = [r for r in ROWS if r["experiment"] == "C2C4" and r["model"] == variant]
    assert len(selected) == 40
    seal = json.loads((OLD / "core-selection-seal.json").read_text())["jobs"]
    manifest = []
    distributions = []
    behaviors = []
    for row in selected:
        p = path(row)
        digest = old.digest(p)
        assert digest == seal[row["id"]]["checkpoint_sha256"]
        manifest.append(dict(**row, checkpoint=str(p.relative_to(BASE)), sha256=digest))
        a, b = analyze(row, args.family)
        distributions.extend(a)
        behaviors.extend(b)
        print("B6", row["id"], flush=True)
    table(f"b6-{args.family}-checkpoints.tsv", manifest)
    table(f"b6-{args.family}-mean-shifts.tsv", distributions)
    table(f"b6-{args.family}-behavior.tsv", behaviors)
    write(
        f"b6-{args.family}-protocol.json",
        dict(
            checkpoints=40,
            nodes=101 if args.family == "gaussian" else 1,
            states="Native-quadrature observed feedback; all partial readouts use the same original beginning-of-day state. Test contexts only.",
            analytic="Unclipped exponential tilting. Between=sum((tilted_pi-pi)*mu); within=sum(tilted_pi*variance*gamma). Discrete variances are exactly zero.",
            proportions="Signed share divides by total; absolute share divides by abs(between)+abs(within), so cancellation does not create misleading absolute percentages.",
            clipped="Actual clipped node weights factor into component masses and within-component node distributions. Partial readouts replace either of these factors; the within-component clipped distribution need not be Gaussian.",
            probability_metric="TV relative to the unweighted response distribution in the same context. The partial TVs are not an additive decomposition of total TV.",
        ),
    )


if __name__ == "__main__":
    main()
