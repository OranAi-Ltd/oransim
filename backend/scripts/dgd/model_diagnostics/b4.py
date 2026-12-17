"""Posterior error-bound checks and expected-feedback error propagation."""

import numpy as np
import torch
from common import REAL, kernel, load, loading, previous_q, previous_r, requad, table, warm, write
from main_experiments import common as old
from oransim.research.dgd.world_model.differentiable_market import MarketBatch

QS = (3, 5, 7, 9, 11, 15, 25)
REFERENCE_ORDERS = (61, 101, 161, 241, 361)


def first_cell(batch):
    return MarketBatch(
        *(getattr(batch, k)[:1] for k in ("group", "campaign", "features", "population", "effort"))
    )


def evaluate(model, batch, state):
    out = kernel(model, batch, state)
    params = [p for p in model.parameters() if p.requires_grad]

    def grad(v):
        parts = torch.autograd.grad(v, params, retain_graph=True, allow_unused=True)
        return np.concatenate(
            [
                (p.detach().numpy() * 0 if part is None else part.detach().numpy()).ravel()
                for p, part in zip(params, parts, strict=False)
            ]
        )

    gD = grad(out["D"][0])
    gq = np.stack([grad(v) for v in out["q"][0]])
    D = float(out["D"][0].detach())
    q = out["q"][0].detach().numpy()
    return dict(
        D=D,
        A=D * q,
        q=q,
        gD=gD,
        gq=gq,
        gA=D * gq + q[:, None] * gD,
        parameter_count=sum(p.numel() for p in params),
    )


def local_bounds(row):
    original = load(row)
    data = old.load_real(row["key"])
    # One common, detached warmup state; only local observation gradients vary.
    state = warm(requad(original, 241), data)
    batch = first_cell(data.split["test"][0].batch)
    previous = None
    convergence = []
    reference = None
    for Q in REFERENCE_ORDERS:
        current = evaluate(requad(original, Q), batch, state)
        if previous is not None:
            dp = float(np.max(abs(current["q"] - previous["q"])))
            dg = float(np.max(np.linalg.norm(current["gq"] - previous["gq"], axis=1)))
            dd = float(abs(current["D"] - previous["D"]))
            dgd = float(np.linalg.norm(current["gD"] - previous["gD"]))
            dga = float(np.max(np.linalg.norm(current["gA"] - previous["gA"], axis=1)))
            convergence.append(
                dict(
                    key=row["key"],
                    Q=Q,
                    previous_Q=previous_q,
                    max_probability_change=dp,
                    max_gradient_l2_change=dg,
                    denominator_change=dd,
                    denominator_gradient_l2_change=dgd,
                    numerator_gradient_max_l2_change=dga,
                )
            )
            if (
                dp <= 1e-10
                and dg <= 1e-9
                and dd <= 1e-10 * max(1, current["D"])
                and dgd <= 1e-9 * max(1, np.linalg.norm(current["gD"]))
                and dga <= 1e-9 * max(1, np.linalg.norm(current["gA"], axis=1).max())
            ):
                reference = current
                reference_q = Q
                break
        previous = current
    if reference is None:
        raise RuntimeError(f'Reference quadrature not converged: {row["id"]} {convergence[-1]}')
    constants = []
    summary = []
    freq = data.split["test"][0].patterns[0].numpy().copy()
    freq /= max(1, freq.sum())
    for Q in QS:
        current = evaluate(requad(original, Q), batch, state)
        ed = abs(current["D"] - reference["D"])
        ea = abs(current["A"] - reference["A"])
        den = reference["D"] - ed
        if den <= 0:
            raise RuntimeError("Probability-bound denominator nonpositive")
        e_gd = np.linalg.norm(current["gD"] - reference["gD"])
        e_ga = np.linalg.norm(current["gA"] - reference["gA"], axis=1)
        gd = np.linalg.norm(reference["gD"])
        gq = np.linalg.norm(reference["gq"], axis=1)
        dp = abs(current["q"] - reference["q"])
        dg = np.linalg.norm(current["gq"] - reference["gq"], axis=1)
        pb = (ea + ed) / den
        gb_orig = (e_ga + e_gd + pb * gd + gq * ed) / den
        cross = pb * e_gd / den
        gb_plus = gb_orig + cross
        gb_explicit = (e_ga + reference["q"] * e_gd + pb * e_gd + pb * gd + gq * ed) / den
        qmin = np.minimum(current["q"], reference["q"])
        lb = pb / qmin
        glb = gb_plus / qmin + gq * pb / qmin**2 + gb_plus * pb / qmin**2
        assert np.all(dp <= pb + 2e-14)
        assert np.all(dg <= gb_orig + 2e-13) and np.all(dg <= gb_explicit + 2e-13)
        g_log = current["gq"] / current["q"][:, None] - reference["gq"] / reference["q"][:, None]
        assert np.all(np.linalg.norm(g_log, axis=1) <= glb + 2e-12)
        for y in range(len(dp)):
            constants.append(
                dict(
                    key=row["key"],
                    seed=int(row["seed"]),
                    checkpoint=row["id"],
                    date=data.split["test"][0].date,
                    cell=0,
                    pattern=y,
                    Q=Q,
                    reference_Q=reference_q,
                    D=reference["D"],
                    d0=reference["D"],
                    epsilon_D=ed,
                    epsilon_A=ea[y],
                    epsilon_gradient_D=e_gd,
                    epsilon_gradient_A=e_ga[y],
                    G_D=gd,
                    G_q=gq[y],
                    q_min=qmin[y],
                    probability_error=dp[y],
                    probability_bound=pb[y],
                    gradient_l2_error=dg[y],
                    gradient_bound_original=gb_orig[y],
                    gradient_bound_explicit_cross=gb_explicit[y],
                    gradient_cross_term=cross[y],
                    gradient_bound_added_cross=gb_plus[y],
                    log_probability_bound=lb[y],
                    log_gradient_bound_added_cross=glb[y],
                )
            )
        pe = float(dp.max())
        ge = float(dg.max())
        nll_error = float(abs(freq @ (np.log(current["q"]) - np.log(reference["q"]))))
        grad_nll_error = float(np.linalg.norm(freq @ g_log))
        summary.append(
            dict(
                key=row["key"],
                seed=int(row["seed"]),
                checkpoint=row["id"],
                Q=Q,
                reference_Q=reference_q,
                parameter_count=reference["parameter_count"],
                probability_max_error=pe,
                probability_max_bound=float(pb.max()),
                probability_bound_error_ratio=float(pb.max() / pe) if pe else None,
                gradient_max_l2_error=ge,
                gradient_max_original_bound=float(gb_orig.max()),
                gradient_max_explicit_cross_bound=float(gb_explicit.max()),
                gradient_max_added_cross_bound=float(gb_plus.max()),
                gradient_bound_error_ratio=float(gb_plus.max() / ge) if ge else None,
                maximum_added_cross_term=float(cross.max()),
                nll_error=nll_error,
                nll_bound=float(freq @ lb),
                nll_gradient_error=grad_nll_error,
                nll_gradient_bound_added_cross=float(freq @ glb),
            )
        )
    return constants, summary, convergence


def reduced(state):
    return torch.cat([state.shift.flatten(), state.memory.flatten(), state.fatigue.flatten()])


def lipschitz(model):
    rho = model.raw_retention.sigmoid().detach().numpy()
    a = float(model.intensity_loading.detach().abs().sum())
    b = float(
        (
            loading(model).detach().abs().sum()
            + model.memory_coefficients.detach().abs().sum()
            + model.fatigue_coefficients.detach().abs().sum()
        )
        / 4
    )
    v = a + b
    B = float(model.feedback.detach().abs().sum(0).max())
    bf = float(model.fatigue_feedback.detach().abs().max())
    Lf = rho[2] + (1 - rho[2]) * a / np.e
    Lm = rho[3] + (1 - rho[3]) * v
    Ld = rho[0] + B * v + bf * Lf
    return dict(
        a=a,
        b=b,
        v=v,
        B_column_l1=B,
        bf_infinity=bf,
        L_f=Lf,
        L_m=Lm,
        L_delta=Ld,
        L=max(Lf, Lm, Ld),
        rho_delta=rho[0],
        rho_m=rho[3],
        rho_f=rho[2],
    )


@torch.no_grad()
def recursion():
    row = next(r for r in REAL if r["key"] == "kuairand/random" and int(r["seed"]) == 20260915)
    original = load(row)
    data = old.load_real(row["key"])
    constants = lipschitz(original)
    start = warm(requad(original, 241), data)
    batches = [
        original.future_batch(d.batch, data.split["test"][0].batch) for d in data.split["test"]
    ]
    # Convergence concerns both propagated states and probabilities at all cells.
    previous = None
    ref = None
    conv = []
    for R in REFERENCE_ORDERS:
        model = requad(original, R)
        s = start.detached()
        states = [s]
        outs = []
        for batch in batches:
            out = model(batch, s)
            outs.append(out)
            s = model.transition(s, batch, out)
            states.append(s)
        if previous is not None:
            dp = max(
                float((a["joint_log_prob"].exp() - b["joint_log_prob"].exp()).abs().max())
                for a, b in zip(outs, previous[1], strict=False)
            )
            ds = max(
                float((reduced(a) - reduced(b)).abs().max())
                for a, b in zip(states, previous[0], strict=False)
            )
            conv.append(
                dict(Q=R, previous_Q=previous_r, max_probability_change=dp, max_state_change=ds)
            )
            if dp <= 1e-9 and ds <= 1e-9:
                ref = model
                refstates = states
                refouts = outs
                break
        previous = (states, outs)
    if ref is None:
        raise RuntimeError(f"Recurrence reference failed convergence: {conv[-1]}")
    records = []
    for Q in QS:
        model = requad(original, Q)
        s = start.detached()
        bound = 0.0
        for t, batch in enumerate(batches):
            out = model(batch, s)
            next_low = model.transition(s, batch, out)
            high_at_low = ref(batch, s)
            next_high_at_low = ref.transition(s, batch, high_at_low)
            epsilon = float((reduced(next_low) - reduced(next_high_at_low)).abs().max())
            bound = constants["L"] * bound + epsilon
            actual = float((reduced(next_low) - reduced(refstates[t + 1])).abs().max())
            assert actual <= bound + 1e-12
            records.append(
                dict(
                    checkpoint=row["id"],
                    Q=Q,
                    reference_Q=ref.config.quadrature,
                    day=t + 1,
                    date=data.split["test"][t].date,
                    epsilon_state=epsilon,
                    state_bound=bound,
                    state_error=actual,
                    bound_error_ratio=bound / actual if actual else None,
                    probability_max_error=float(
                        (out["joint_log_prob"].exp() - refouts[t]["joint_log_prob"].exp())
                        .abs()
                        .max()
                    ),
                    common_error=float(abs(next_low.common - refstates[t + 1].common)),
                    supply_max_error=float((next_low.supply - refstates[t + 1].supply).abs().max()),
                )
            )
            s = next_low
    write(
        "b4-recursion-constants.json",
        dict(
            **constants,
            reference_Q=ref.config.quadrature,
            reference_convergence=conv,
            checkpoint=row["id"],
            norm="Infinity norm on (shift,memory,fatigue); common/supply start equal and expected innovations remain zero.",
            epsilon="Local discrepancy evaluated at the actually visited low-node state; global integration-error supremum not estimated.",
        ),
    )
    table("b4-recursion.tsv", records)


def main():
    constants = []
    summary = []
    convergence = []
    for row in REAL:
        if int(row["seed"]) != 20260915:
            continue
        a, b, c = local_bounds(row)
        constants.extend(a)
        summary.extend(b)
        convergence.extend(c)
        table("b4-local-constants.tsv", constants)
        table("b4-local-summary.tsv", summary)
        table("b4-reference-convergence.tsv", convergence)
        print("B4 local", row["key"], flush=True)
    recursion()
    write(
        "b4-protocol.json",
        dict(
            selected_seed=20260915,
            selection="All four windows, first test day and first cell, all binary patterns; fixed before numerical results.",
            reference_orders=list(REFERENCE_ORDERS),
            local_probability_tolerance=1e-10,
            local_gradient_l2_tolerance=1e-9,
            queries=list(QS),
            gradients="All allocated trainable model parameters; unused choice/transition parameters have zero local gradient. State detached after common Q=241 warmup; no BPTT through warmup.",
            bounds="Posterior inequalities relative to converged finite-node reference, not analytic error certificates for the exact Gaussian integral. Delta_q in bound replaced by its probability-error upper bound.",
            cross_term="Original bound is valid by qhat<=1. Also compute explicitly expanded cross-term bound, original-plus-cross bound, and conservative log-gradient bound including delta-gradient times delta-q.",
        ),
    )
    print("B4 complete", flush=True)


if __name__ == "__main__":
    main()
