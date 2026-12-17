"""Small fixed examples for the experiment's temporal and probability arithmetic."""

import time

import numpy as np
import pandas as pd
from features import INTERACTIONS, history_features, past_counts
from scipy.integrate import quad
from scipy.special import expit

from models import marginal, metrics


def check():
    started = time.perf_counter()
    counts = past_counts(
        np.array([0, 0, 0, 0, 0, 1]), np.array([0, 0, 86400000, 86400001, 172800001, 5])
    )
    np.testing.assert_array_equal(counts, [0, 0, 2, 1, 1, 0])
    videos = pd.DataFrame(
        {"video_id": [0, 1, 2, 3], "author_id": [10, 11, 10, -1], "tag": ["a,b", "b", "c", None]}
    )
    users = pd.DataFrame({"user_id": [0, 1]})
    history = pd.DataFrame(
        {"user_id": [0, 0, 1, 0], "video_id": [0, 1, 2, 0], **{k: [0] * 4 for k in INTERACTIONS}}
    )
    history["is_like"] = [1, 1, 0, 1]
    events = pd.DataFrame({"user_id": [0, 0, 0, 1, 0], "video_id": [0, 1, 2, 0, 3]})
    cos, author, cold, missing, ntags = history_features(history, events, users, videos)
    np.testing.assert_allclose(cos, [5 / np.sqrt(26), 3 / np.sqrt(13), 0, 0, 0])
    np.testing.assert_array_equal(author, [1, 1, 1, 1, 0])
    np.testing.assert_array_equal(cold, [False, False, False, True, False])
    np.testing.assert_array_equal(missing, [False, False, False, False, True])
    assert ntags == 3
    errors = []
    for c, e in [(-5, -6), (0, 0), (2, 1)]:
        pc, pe = marginal(np.array([c]), np.array([e]))

        def norm(z):
            return np.exp(-z * z / 2) / np.sqrt(2 * np.pi)

        cref = quad(lambda z, c=c: expit(c + 0.7 * z) * norm(z), -12, 12, epsabs=1e-12)[0]
        eref = quad(
            lambda z, c=c, e=e: expit(c + 0.7 * z) * expit(e + 0.5 * z) * norm(z),
            -12,
            12,
            epsabs=1e-12,
        )[0]
        errors.extend([abs(pc[0] - cref), abs(pe[0] - eref)])
        assert 0 < pe[0] < pc[0] < 1
    assert max(errors) < 1e-10
    pc, pe = marginal(np.array([0.0]), np.array([0.0]))
    assert pe[0] > 0.25  # Shared noise must not be integrated as independent factors.
    m, bins = metrics(np.array([0, 1]), np.array([0.25, 0.75]))
    assert (
        abs(m["ece_10"] - 0.25) < 1e-12
        and m["auc"] == 1
        and abs(m["log_loss"] + np.log(0.75)) < 1e-12
    )
    return {
        "status": "pass",
        "checks": [
            "24h left boundary and timestamp ties",
            "positive-history tag count cosine",
            "seen-author versus positive-history distinction",
            "missing tag and no-history cases",
            "shared-noise quadrature versus numerical integration",
            "joint probability <= click",
            "ECE/log loss/AUC known example",
        ],
        "quadrature_max_absolute_error": max(errors),
        "elapsed_seconds": time.perf_counter() - started,
    }
