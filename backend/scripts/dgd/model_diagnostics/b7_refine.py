"""Refine quantile integrals from saved mixture parameters; never refit or rescore tests."""

import fcntl
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from b7_common import B7, CHECKPOINTS, jobs, now, save_json
from b7_score import verify_seal
from b7_train import load_gate
from common import table
from distribution_math import cdf, ppf
from main_experiments import common as old
from scipy.special import bases_legendre

GRIDS = {}


def integrate(a, b):
    if all(np.array_equal(x, y) for x, y in zip(a[:3], b[:3], strict=False)):
        return dict(w2=0.0, refinement_delta=0.0, order=0, intervals=0, converged=True, history=[])
    locations = np.concatenate(
        [(m[:, None] + s[:, None] * np.arange(-12.0, 13.0)).ravel() for _, m, s, _ in (a, b)]
    )
    breaks = np.unique(
        np.clip(np.concatenate(([0.0, 1.0], cdf(locations, a), cdf(locations, b))), 0.0, 1.0)
    )
    half = np.diff(breaks) / 2
    middle = (breaks[1:] + breaks[:-1]) / 2
    history = []
    deltas = []
    previous = None
    for order in (16, 32, 64, 128, 256, 512, 1024, 2048):
        if order not in GRIDS:
            GRIDS[order] = bases_legendre(order)
        x, w = GRIDS[order]
        probability = (middle[:, None] + half[:, None] * x).ravel()
        probability = np.clip(probability, np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0))
        weight = (half[:, None] * w).ravel()
        value = float(np.sqrt(np.sum(weight * (ppf(probability, a) - ppf(probability, b)) ** 2)))
        delta = abs(value - previous) if previous is not None else None
        history.append(dict(order=order, nodes=len(probability), w2=value, delta=delta))
        if delta is not None:
            deltas.append(delta)
        if len(deltas) >= 2 and max(deltas[-2:]) <= 1e-8 * (1 + value):
            return dict(
                w2=value,
                refinement_delta=max(deltas[-2:]),
                order=order,
                intervals=len(half),
                converged=True,
                history=history,
            )
        previous = value
    raise RuntimeError("Piecewise quantile integration did not converge: " + str(history[-3:]))


def run():
    lock = (CHECKPOINTS / ".worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    save_json(
        B7 / "w2-refinement-runner.json",
        dict(pid=os.getpid(), started_utc=now(), tmpdir=os.environ.get("TMPDIR")),
    )
    verify_seal()
    complete = json.loads((B7 / "scoring-complete.json").read_text())
    cache = {}
    rows = []
    started = now()
    load_gate("W2-analytic-check")
    a = (np.array([0.5, 0.5]), np.zeros(2), np.ones(2), 0.0)
    b = (np.array([0.3, 0.7]), np.full(2, 0.4), np.full(2, 2.0), 0.0)
    analytic = integrate(a, b)
    expected = float(np.sqrt(0.4**2 + 1.0**2))
    assert abs(analytic["w2"] - expected) < 2e-8
    for job in jobs():
        load_gate("W2-refinement-" + job["id"])
        path = B7 / "scores" / (job["id"] + ".json")
        assert old.digest(path) == complete["score_sha256"][job["id"]]
        score = json.loads(path.read_text())
        for stage, values in score["stages"].items():
            for distribution in values["distributions"]:
                group = distribution["group"]
                kind = distribution["distribution"]
                components = sorted(
                    [
                        r
                        for r in values["components"]
                        if r["group"] == group and r["distribution"] == kind
                    ],
                    key=lambda r: r["teacher_component"],
                )
                a = tuple(
                    np.asarray([r[k] for r in components])
                    for k in ("teacher_weight", "teacher_centered_mean", "teacher_sd")
                ) + (0.0,)
                b = tuple(
                    np.asarray([r[k] for r in components])
                    for k in ("weight", "centered_mean", "sd")
                ) + (0.0,)
                key = hashlib.sha256(np.concatenate(a[:3] + b[:3]).tobytes()).hexdigest()
                if key not in cache:
                    cache[key] = integrate(a, b)
                result = cache[key]
                rows.append(
                    dict(
                        job=job["id"],
                        stage=stage,
                        group=group,
                        distribution=kind,
                        w2=result["w2"],
                        w2_refinement_delta=result["refinement_delta"],
                        w2_original_2048=distribution["w2"],
                        original_refinement_delta=distribution["w2_refinement_delta"],
                        change_from_original=result["w2"] - distribution["w2"],
                        order=result["order"],
                        intervals=result["intervals"],
                        converged=result["converged"],
                        cache_key=key,
                        score_sha256=old.digest(path),
                    )
                )
        print(json.dumps(dict(event="w2_refined", job=job["id"], utc=now())), flush=True)
    table("b7/w2-refinement.tsv", rows)
    save_json(
        B7 / "w2-refinement-checks.json",
        dict(
            passed=True,
            started_utc=started,
            completed_utc=now(),
            rows=len(rows),
            unique_pairs=len(cache),
            method="Gauss-Legendre quantile integral, subdivided at CDF values of component mean + j*sd, j=-12,...,12, under both mixtures.",
            criterion="Two consecutive order doublings change W2 by at most 1e-8*(1+W2); the reported refinement delta is their maximum.",
            original_scores_unchanged=True,
            original_scoring_complete_sha256=old.digest(B7 / "scoring-complete.json"),
            maximum_refinement_delta=max(r["w2_refinement_delta"] for r in rows),
            maximum_change_from_original=max(abs(r["change_from_original"]) for r in rows),
            maximum_original_refinement_delta=max(r["original_refinement_delta"] for r in rows),
            analytic_gaussian_check=dict(
                expected=expected,
                actual=analytic["w2"],
                absolute_error=abs(analytic["w2"] - expected),
            ),
            table_sha256=old.digest(B7 / "w2-refinement.tsv"),
            source_sha256=old.digest(Path(__file__)),
            histories=cache,
        ),
    )


if __name__ == "__main__":
    run()
