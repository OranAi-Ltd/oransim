"""C5 parameter comparison after cohort translation and component matching."""

import numpy as np
from common import loading
from scipy.integrate import quad
from scipy.special import bases_legendre, ndtr


def mixture(model, group, tilted):
    p = model.mixture_logits[group].softmax(-1).detach().numpy()
    m = model.means[group, :, 0].detach().numpy().copy()
    s = model.cholesky()[group, :, 0, 0].detach().numpy()
    if tilted:
        gamma = float(model.intensity_loading.detach()[0])
        logs = np.log(p) + gamma * m + 0.5 * gamma**2 * s**2
        p = np.exp(logs - logs.max())
        p /= p.sum()
        m += s * s * gamma
    center = float(p @ m)
    return p, m - center, s, center


def cdf(x, mix):
    p, m, s, _ = mix
    return (ndtr((np.asarray(x)[..., None] - m) / s) * p).sum(-1)


def ppf(v, mix):
    _, m, s, _ = mix
    low = np.full_like(v, np.min(m - 12 * s))
    high = np.full_like(v, np.max(m + 12 * s))
    for _ in range(65):
        mid = (low + high) / 2
        mask = cdf(mid, mix) < v
        low = np.where(mask, mid, low)
        high = np.where(mask, high, mid)
    return (low + high) / 2


GRIDS = {n: bases_legendre(n) for n in (1024, 2048)}


def distances(a, b):
    def w2(n):
        x, w = GRIDS[n]
        return float(np.sqrt(np.sum(w * (ppf((x + 1) / 2, a) - ppf((x + 1) / 2, b)) ** 2) / 2))

    def density(x, mix):
        p, m, s, _ = mix
        return np.sum(p * np.exp(-0.5 * ((x - m) / s) ** 2) / s) / np.sqrt(2 * np.pi)

    tv, error = quad(
        lambda x: abs(density(x, a) - density(x, b)) / 2, -np.inf, np.inf, epsabs=1e-9, limit=300
    )
    w = w2(2048)
    return dict(w2=w, tv=tv, w2_refinement_delta=abs(w - w2(1024)), tv_quad_error=error)


def parameters(model):
    rho = model.raw_retention.sigmoid().detach().numpy()
    correction = model.raw_correction.sigmoid().detach().numpy()
    return dict(
        gamma=model.intensity_loading.detach().numpy(),
        lambda_=loading(model).detach().numpy(),
        B=model.feedback.detach().numpy(),
        b_f=model.fatigue_feedback.detach().numpy(),
        rho_m=np.array([rho[3]]),
        rho_f=np.array([rho[2]]),
        rho_delta=np.array([rho[0]]),
        rho_z=np.array([rho[1]]),
        kappa_z=np.array([correction[0]]),
    )
