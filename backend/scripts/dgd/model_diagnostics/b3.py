"""Clipping frequencies and analytic tilt on aggregate-trained models."""

import numpy as np
import torch
from common import REAL, kernel, load, table, tilt, write
from main_experiments import common as old
from scipy.special import ndtr


def tail_error(model, batch, state):
    """Exact E|exp(clip Z)-exp Z| for each Gaussian log-intensity."""
    g, c = batch.group, batch.campaign
    x = (batch.features - model.feature_center) / model.feature_scale
    gamma = model.intensity_loading
    m = (
        model.base_log_intensity[c, g]
        + model.intensity_bias[c, g]
        + x @ model.intensity_features
        + state.common
        + state.supply[c]
    )[:, None]
    m = m + (model.means[g] + state.shift[g, None, :]) @ gamma
    sd = (model.cholesky()[g].transpose(-1, -2) @ gamma).square().sum(-1).sqrt()
    m = m.numpy()
    sd = sd.numpy()
    moment = np.exp(m + 0.5 * sd**2)
    lo = np.exp(-16) * ndtr((-16 - m) / sd) - moment * ndtr((-16 - m - sd**2) / sd)
    hi = moment * ndtr((m + sd**2 - 10) / sd) - np.exp(10) * ndtr((m - 10) / sd)
    weights = model.mixture_logits[g].softmax(-1).numpy()
    return np.maximum(0, ((lo + hi) * weights).sum(-1) * batch.effort.numpy())


@torch.no_grad()
def clips(row):
    model = load(row)
    data = old.load_real(row["key"])
    state = model.initial_state()
    rows = []
    for split, days in data.split.items():
        total = lower = upper = cells = 0
        wl = wu = ql = qu = 0.0
        tail = 0.0
        for day in days:
            ko = kernel(model, day.batch, state)
            lr = ko["lograte"]
            low = lr <= -16
            high = lr >= 10
            total += lr.numel()
            lower += int(low.sum())
            upper += int(high.sum())
            cells += len(lr)
            w = ko["logw"].exp()
            wl += float((low * w).sum())
            wu += float((high * w).sum())
            ql += float((low * model.node_weights[None, None, :]).sum())
            qu += float((high * model.node_weights[None, None, :]).sum())
            tail = max(tail, float(tail_error(model, day.batch, state).max()))
            state = model.transition(state, day.batch, ko, day.patterns)
        rows.append(
            dict(
                key=row["key"],
                seed=int(row["seed"]),
                split=split,
                checkpoint=row["id"],
                Q=model.config.quadrature,
                node_count=total,
                cell_days=cells,
                lower_count=lower,
                upper_count=upper,
                lower_fraction=lower / total,
                upper_fraction=upper / total,
                lower_quadrature_fraction=ql / (cells * model.config.components),
                upper_quadrature_fraction=qu / (cells * model.config.components),
                lower_mixture_quadrature_fraction=wl / cells,
                upper_mixture_quadrature_fraction=wu / cells,
                max_exact_absolute_rate_tail_error=tail,
            )
        )
    return rows


@torch.no_grad()
def compare(row, Q):
    model = load(row, Q)
    transformed = tilt(model)
    data = old.load_real(row["key"])
    variants = [
        (model, True, False),
        (transformed, True, True),
        (model, False, False),
        (transformed, False, True),
    ]
    states = [m.initial_state() for m, _, _ in variants]
    totals = np.zeros(4)
    events = 0.0
    max_q = 0.0
    max_n = 0.0
    max_tail = 0.0
    source_error = 0.0
    for split, days in data.split.items():
        for day in days:
            outputs = [
                kernel(m, day.batch, s, clipped=clip, separated=sep)
                for (m, clip, sep), s in zip(variants, states, strict=False)
            ]
            if split == "test":
                totals += np.array(
                    [float(-(day.patterns * o["joint_log_prob"]).sum()) for o in outputs]
                )
                events += float(day.patterns.sum())
                max_q = max(max_q, float((outputs[0]["q"] - outputs[1]["q"]).abs().max()))
                max_n = max(
                    max_n, float((outputs[0]["exposures"] - outputs[1]["exposures"]).abs().max())
                )
                max_tail = max(
                    max_tail,
                    float(tail_error(model, day.batch, states[0]).max()),
                    float(tail_error(transformed, day.batch, states[1]).max()),
                )
            if split == "train" and day is days[0]:
                actual = model(day.batch, states[0])
                source_error = float(
                    (actual["joint_log_prob"] - outputs[0]["joint_log_prob"]).abs().max()
                )
                assert source_error < 1e-12
            states = [
                m.transition(s, day.batch, o, day.patterns)
                for (m, _, _), s, o in zip(variants, states, outputs, strict=False)
            ]
    nll = totals / events
    return dict(
        key=row["key"],
        seed=int(row["seed"]),
        checkpoint=row["id"],
        Q=Q,
        nll_joint_clipped=nll[0],
        nll_separated_clipped=nll[1],
        nll_joint_unclipped=nll[2],
        nll_separated_unclipped=nll[3],
        clipped_signed_difference=nll[1] - nll[0],
        unclipped_signed_difference=nll[3] - nll[2],
        joint_clipping_nll_difference=nll[0] - nll[2],
        separated_clipping_nll_difference=nll[1] - nll[3],
        max_probability_difference=max_q,
        max_arrival_difference=max_n,
        max_exact_absolute_rate_tail_error=max_tail,
        source_kernel_error=source_error,
    )


def main():
    cliprows = []
    tiltrows = []
    for row in REAL:
        cliprows.extend(clips(row))
        for Q in (7, 25, 61):
            tiltrows.append(compare(row, Q))
        table("b3-clipping.tsv", cliprows)
        table("b3-tilting.tsv", tiltrows)
        print("B3", row["id"], flush=True)
    write(
        "b3-protocol.json",
        dict(
            checkpoints=40,
            clipping_nodes="Selected native quadrature=7",
            raw_denominator="All (cell,day,component,node) tuples within each split.",
            weighted_denominators={
                "quadrature": "Each cell/component sums node weights to one; denominator cell_days*K.",
                "mixture_quadrature": "Each cell sums pi_k*w_i to one; denominator cell_days.",
            },
            scoring="Event-weighted test joint NLL; observed-feedback warmup from initial state through train, validation, and preceding test days for each parameterization and quadrature independently.",
            clipping_isolation="Also score both models without clipping, with their own observed-feedback paths; exact lognormal clipped-tail absolute-rate error supplied independently.",
        ),
    )


if __name__ == "__main__":
    main()
