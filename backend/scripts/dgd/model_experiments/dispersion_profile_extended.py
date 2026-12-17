"""Frozen-checkpoint NB dispersion profiles; no optimization or model selection.

Each Reference full DGD checkpoint is replayed once from its initial state:
training observations initialize history, then validation and test predictions
are scored before their own observations update the state. Dispersion appears
only in the NB loss, so the same cached count/mean arrays serve every r. Static
source inspection and a small synthetic forward/state check verify this fact.

Output under A5-dispersion-profile/: profiles.tsv (seed/segment/r),
daily-profiles.tsv (same plus date/cells), summary.tsv (window/segment/r
mean/sd/n), optima.tsv (seed and window diagnostic grid minima),
paired-intervals.tsv/json (r minus 50), diagnostics.json, and per-checkpoint
profiles/*.json. The grid minima never replace or select prediction models.
"""

from __future__ import annotations

import ast
import inspect
import json
import time
from collections import defaultdict
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from main_experiments import common
from oransim.research.dgd.world_model.differentiable_market import MarketBatch
from scipy.special import digamma, gammaln

from .run import OUT, now
from .statistics import paired_interval
from .summarize_results import _tsv
from .variants import LearnedDispersionMarket

GRID = (1, 2, 3, 5, 10, 20, 50, 100, 200, 1000)
SEGMENTS = ("validation", "test")
OUTPUT = OUT / "A5-dispersion-profile-extended"
PROTOCOL = OUT / "A5b-profile-protocol.json"


def nb_nll(counts, means, r):
    """Same NB2 arithmetic and mean clipping used by statistics.pack_predictions."""
    n, mu = np.asarray(counts, dtype=float), np.maximum(np.asarray(means, dtype=float), 1e-12)
    return (
        gammaln(r)
        + gammaln(n + 1)
        - gammaln(n + r)
        + r * np.log1p(mu / r)
        + n * (np.log(r + mu) - np.log(mu))
    )


def nb_gradient(counts, means, r=50.0):
    n, mu = np.asarray(counts, dtype=float), np.maximum(np.asarray(means, dtype=float), 1e-12)
    return digamma(r) - digamma(n + r) + np.log1p(mu / r) + (n - mu) / (r + mu)


def autodiff_gradient(counts, means, r=50.0):
    n = torch.as_tensor(counts, dtype=torch.float64)
    mu = torch.as_tensor(means, dtype=torch.float64).clamp_min(1e-12)
    size = torch.tensor(float(r), dtype=torch.float64, requires_grad=True)
    loss = (
        torch.lgamma(size)
        + torch.lgamma(n + 1)
        - torch.lgamma(n + size)
        + size * torch.log1p(mu / size)
        + n * (torch.log(size + mu) - torch.log(mu))
    ).mean()
    return float(torch.autograd.grad(loss, size)[0])


def synthetic_checks():
    """No real checkpoint or dataset is loaded by this short single-thread check."""
    source = inspect.getsource(common.DifferentiableMarket)
    tree = ast.parse(source)
    accesses = []
    for method in tree.body[0].body:
        if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(
            isinstance(node, ast.Attribute) and node.attr == "dispersion"
            for node in ast.walk(method)
        ):
            accesses.append(method.name)
    if accesses != ["loss"]:
        raise AssertionError(f"Dispersion now enters other model methods: {accesses}")
    cfg = common.MarketConfig(groups=2, campaigns=1, features=2, heads=("a", "b"), quadrature=7)
    model = common.DifferentiableMarket(cfg)
    batch = MarketBatch.create([0, 1], [0, 0], [[0.2, -0.1], [0.1, 0.3]], [100.0, 80.0])
    patterns = torch.tensor([[17, 1, 2, 0], [25, 2, 0, 1]], dtype=torch.float64)
    state = model.initial_state()
    results = []
    with torch.no_grad():
        for r in (5.0, 1000.0):
            model.config = replace(cfg, dispersion=r)
            out = model(batch, state)
            after = model.transition(state, batch, out, patterns)
            results.append((out, after.to_dict()))
    assert all(
        torch.equal(results[0][0][name], results[1][0][name])
        for name in results[0][0]
        if isinstance(results[0][0][name], torch.Tensor)
    )
    assert results[0][1] == results[1][1]
    counts = np.asarray([[0.0, 1.0, 8.0], [30.0, 100.0, 1000.0]])
    means = np.asarray([[0.01, 2.0, 7.0], [35.0, 80.0, 900.0]])
    errors = []
    for r in GRID:
        analytic = float(nb_gradient(counts, means, r).mean())
        autodiff = autodiff_gradient(counts, means, r)
        step = r * 1e-4
        numerical = float(
            (nb_nll(counts, means, r + step).mean() - nb_nll(counts, means, r - step).mean())
            / (2 * step)
        )
        np.testing.assert_allclose(analytic, autodiff, rtol=1e-8, atol=1e-11)
        np.testing.assert_allclose(analytic, numerical, rtol=1e-5, atol=2e-9)
        errors.append(dict(r=r, analytic=analytic, autodiff=autodiff, central_difference=numerical))
    return dict(
        passed=True,
        dispersion_reads_in_model_methods=accesses,
        forward_bitwise_invariant=True,
        observed_transition_bitwise_invariant=True,
        synthetic_nb_derivatives=errors,
        real_checkpoints_scored=0,
    )


def _source_hashes():
    paths = [
        Path(__file__),
        Path(inspect.getfile(common.DifferentiableMarket)),
        Path(common.__file__),
        Path(inspect.getfile(LearnedDispersionMarket)),
        Path(inspect.getfile(paired_interval)),
    ]
    return {str(p.relative_to(common.BASE)): common.digest(p) for p in paths}


def verify_protocol():
    if not PROTOCOL.exists():
        raise RuntimeError("A5b-profile-protocol.json must be written before any profile scoring")
    protocol = json.loads(PROTOCOL.read_text())
    if protocol.get("source_sha256") != _source_hashes():
        raise RuntimeError("Profiling sources differ from the sealed supplemental protocol")
    parent_hash = common.digest(OUT / "protocol.json")
    expected = {
        "dispersion_grid": list(GRID),
        "seeds": common.SEEDS,
        "windows": list(common.SLOTS),
        "segments": list(SEGMENTS),
        "horizon": 1,
        "metric": "cell-mean NB2 NLL",
        "parent_protocol_sha256": parent_hash,
    }
    for name, value in expected.items():
        actual = protocol.get(name)
        equal = (
            set(actual) == set(value)
            if name == "windows" and isinstance(actual, list)
            else actual == value
        )
        if not equal:
            raise RuntimeError(f"Profile protocol field differs: {name}")
    if datetime.fromisoformat(protocol["created_utc"]).timestamp() > time.time() + 1:
        raise RuntimeError("Profile protocol creation time is in the future")
    manifest = protocol.get("checkpoint_manifest", [])
    wanted = {(key, seed) for key in common.SLOTS for seed in common.SEEDS}
    if len(manifest) != 40 or {(row["key"], row["seed"]) for row in manifest} != wanted:
        raise RuntimeError("Profile requires all 40 distinct full-DGD checkpoints")
    seal = json.loads((common.OUT / "core-selection-seal.json").read_text())
    # Seal every input before the first replay, not incrementally after scoring.
    for row in manifest:
        identifier = f'C2C4__{row["key"].replace("/","_")}__joint_gaussian__{row["seed"]}'
        expected_checkpoint = common.PRIVATE / "checkpoints" / (identifier + ".pt")
        checkpoint = common.BASE / row["checkpoint"]
        if checkpoint.resolve() != expected_checkpoint.resolve():
            raise RuntimeError("Unexpected source checkpoint path")
        digest = common.digest(checkpoint)
        if digest != row["sha256"] or digest != seal["jobs"][identifier]["checkpoint_sha256"]:
            raise RuntimeError(f"Frozen checkpoint changed: {identifier}")
        reference = OUT / "references" / (identifier + ".json")
        if not reference.exists():
            raise RuntimeError(f"Missing r=50 reference: {reference}")
        saved = json.loads(reference.read_text())
        if saved["checkpoint_sha256"] != digest:
            raise RuntimeError("Reference and profile checkpoints differ")
        if "count_nb_nll" not in saved["horizons"]["1"]["metrics"]:
            raise RuntimeError("Reference lacks mean-cell NB NLL")
    return protocol, common.digest(PROTOCOL), parent_hash


@torch.no_grad()
def replay_once(model, data):
    """One chronological observed-feedback pass; return only validation/test arrays."""
    pairs = list(
        zip(
            data.raw["train"][0]["batch"]["campaign"],
            data.raw["train"][0]["batch"]["group"],
            strict=False,
        )
    )
    order = np.asarray(sorted(range(len(pairs)), key=pairs.__getitem__))
    state = model.initial_state()
    cached = {segment: dict(dates=[], counts=[], means=[]) for segment in SEGMENTS}
    for segment in ("train", *SEGMENTS):
        for day in data.split[segment]:
            output = model(day.batch, state)
            if segment in cached:
                cached[segment]["dates"].append(day.date)
                cached[segment]["counts"].append(day.patterns.sum(-1).cpu().numpy()[order])
                cached[segment]["means"].append(output["exposures"].cpu().numpy()[order])
            state = model.transition(state, day.batch, output, day.patterns)
    for value in cached.values():
        value["counts"] = np.asarray(value["counts"])
        value["means"] = np.asarray(value["means"])
        if value["counts"].ndim != 2 or value["counts"].shape != value["means"].shape:
            raise RuntimeError("Fixed canonical cell grid required")
    return cached


def profile_cached(cached):
    """Compute all grid losses from fixed arrays; gradients concern fixed means."""
    segments, gradients = {}, []
    for segment in SEGMENTS:
        cache = cached[segment]
        n, mu = cache["counts"], cache["means"]
        scores = {}
        for r in GRID:
            losses = nb_nll(n, mu, r)
            daily = [
                dict(
                    origin=date,
                    target=date,
                    horizon=1,
                    events=float(n[i].sum()),
                    cells=int(n.shape[1]),
                    count_nb_nll=float(losses[i].mean()),
                )
                for i, date in enumerate(cache["dates"])
            ]
            scores[str(r)] = dict(metrics=dict(count_nb_nll=float(losses.mean())), daily=daily)
        derivative = float(nb_gradient(n, mu, 50.0).mean())
        autodiff = autodiff_gradient(n, mu, 50.0)
        np.testing.assert_allclose(derivative, autodiff, rtol=1e-8, atol=1e-11)
        gradients.append(
            dict(
                segment=segment,
                dnll_dr_at_50=derivative,
                autograd_dnll_dr_at_50=autodiff,
                absolute_difference=abs(derivative - autodiff),
            )
        )
        segments[segment] = scores
    return segments, gradients


def check_reference(record, reference):
    actual = record["segments"]["test"]["50"]
    expected = reference["horizons"]["1"]
    if actual["metrics"]["count_nb_nll"] != expected["metrics"]["count_nb_nll"]:
        raise RuntimeError("r=50 test NB NLL differs from the full-DGD reference")
    if len(actual["daily"]) != len(expected["daily"]):
        raise RuntimeError("Reference dates differ")
    for left, right in zip(actual["daily"], expected["daily"], strict=False):
        if (left["origin"], left["target"]) != (right["origin"], right["target"]):
            raise RuntimeError("Reference origin/target mismatch")
        if left["count_nb_nll"] != right["count_nb_nll"]:
            raise RuntimeError("r=50 daily NB NLL differs from the full-DGD reference")
    return dict(scalar_exact_match=True, daily_exact_matches=len(actual["daily"]))


def learned_diagnostics():
    """Read the fitted r/epoch records; do not infer optimization causes from the profile."""
    cfg = common.MarketConfig(groups=1, campaigns=1, features=1, heads=("a",))
    model = LearnedDispersionMarket(cfg)
    initial = float(model.dispersion().detach())
    derivative = float(torch.autograd.grad(model.dispersion(), model.raw_dispersion)[0])
    lr = inspect.signature(common.fit_market_uniform).parameters["learning_rate"].default
    parameterization = dict(
        raw_initialization=float(model.raw_dispersion.detach()),
        initial_dispersion=initial,
        dr_draw_at_initialization=derivative,
        adam_learning_rate=lr,
        nominal_step_as_fraction_of_initial_r=lr / initial,
        interpretation=[
            "Softplus has derivative approximately one at r=50; saturation is not an explanation here.",
            "The Adam learning rate 0.025 is only about 0.05 percent of the initial r per nominal unit-normalized raw-parameter step.",
            "Validation chooses a stored epoch; it may select the first epoch despite 160 completed training epochs.",
            "Adam normalizes gradients by running moments, so small raw likelihood gradients alone do not determine the step size.",
            "These frozen validation/test likelihood profiles do not identify a unique reason for the fitted dispersion range; joint parameter updates, gradient sign/moments and checkpoint selection remain involved.",
        ],
    )
    rows = []
    for path in sorted((OUT / "selections").glob("A5__*.json")):
        value = json.loads(path.read_text())
        job = value["job"]
        if not job.get("learn_dispersion"):
            continue
        rows.append(
            dict(
                key=job["key"],
                seed=job["seed"],
                alpha=job["alpha"],
                dispersion=value["dispersion"],
                selected_epoch=value["selected_epoch"],
                epochs=value["epochs"],
                source_file=str(path.relative_to(OUT)),
            )
        )
    expected = {
        (key, seed, alpha)
        for key in common.SLOTS
        for seed in common.SEEDS[:3]
        for alpha in (0.05, 0.2, 1.0)
    }
    if {(r["key"], r["seed"], r["alpha"]) for r in rows} != expected or len(rows) != len(expected):
        raise RuntimeError("All 36 learned-dispersion selections must be available for diagnostics")
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["key"], row["alpha"]].append(row)
    by_group = []
    for (key, alpha), values in sorted(grouped.items()):
        by_group.append(
            dict(
                key=key,
                alpha=alpha,
                n=len(values),
                dispersion_min=min(v["dispersion"] for v in values),
                dispersion_max=max(v["dispersion"] for v in values),
                selected_epoch_min=min(v["selected_epoch"] for v in values),
                selected_epoch_max=max(v["selected_epoch"] for v in values),
                epochs_run_min=min(v["epochs"] for v in values),
                epochs_run_max=max(v["epochs"] for v in values),
                source_files=[v["source_file"] for v in values],
            )
        )
    return parameterization, dict(count=len(rows), by_window_alpha=by_group, rows=rows)


def summarize_profiles(records):
    profile_rows, daily_rows, summary_rows, optima, intervals = [], [], [], [], []
    for record in records:
        key, seed = record["key"], record["seed"]
        for segment in SEGMENTS:
            scores = record["segments"][segment]
            for r in GRID:
                score = scores[str(r)]
                profile_rows.append(
                    dict(
                        key=key,
                        seed=seed,
                        segment=segment,
                        r=r,
                        count_nb_nll=score["metrics"]["count_nb_nll"],
                        checkpoint=record["checkpoint"],
                        checkpoint_sha256=record["checkpoint_sha256"],
                        reference_file=record["reference_file"],
                        source_file=record["source_file"],
                    )
                )
                daily_rows.extend(
                    dict(
                        key=key,
                        seed=seed,
                        segment=segment,
                        r=r,
                        date=row["origin"],
                        cells=row["cells"],
                        count_nb_nll=row["count_nb_nll"],
                    )
                    for row in score["daily"]
                )
            best = min(GRID, key=lambda r: scores[str(r)]["metrics"]["count_nb_nll"])
            minimum = scores[str(best)]["metrics"]["count_nb_nll"]
            at50 = scores["50"]["metrics"]["count_nb_nll"]
            optima.append(
                dict(
                    level="seed",
                    key=key,
                    seed=seed,
                    segment=segment,
                    best_r=best,
                    min_nll=minimum,
                    nll_at_50=at50,
                    nll50_minus_min=at50 - minimum,
                )
            )
    for key in common.SLOTS:
        selected = {r["seed"]: r for r in records if r["key"] == key}
        if set(selected) != set(common.SEEDS):
            raise RuntimeError("Incomplete ten-seed profile window")
        for segment in SEGMENTS:
            means = {}
            for r in GRID:
                scores = {s: v["segments"][segment][str(r)] for s, v in selected.items()}
                values = np.asarray([v["metrics"]["count_nb_nll"] for v in scores.values()])
                means[r] = float(values.mean())
                summary_rows.append(
                    dict(
                        key=key,
                        segment=segment,
                        r=r,
                        mean=means[r],
                        sd=float(values.std(ddof=1)),
                        n=len(values),
                    )
                )
                if r != 50:
                    reference = {s: v["segments"][segment]["50"] for s, v in selected.items()}
                    result = paired_interval(
                        scores, reference, "count_nb_nll", 7 if key.startswith("retail") else 3
                    )
                    result.update(
                        key=key,
                        segment=segment,
                        r=r,
                        reference_r=50,
                        difference="r minus 50",
                        source_files=[v["source_file"] for v in selected.values()],
                    )
                    intervals.append(result)
            best = min(GRID, key=means.get)
            optima.append(
                dict(
                    level="window",
                    key=key,
                    seed=None,
                    segment=segment,
                    best_r=best,
                    min_nll=means[best],
                    nll_at_50=means[50],
                    nll50_minus_min=means[50] - means[best],
                )
            )
    _tsv(OUTPUT / "profiles.tsv", profile_rows)
    _tsv(OUTPUT / "daily-profiles.tsv", daily_rows)
    _tsv(OUTPUT / "summary.tsv", summary_rows)
    _tsv(OUTPUT / "optima.tsv", optima)
    _tsv(OUTPUT / "paired-intervals.tsv", intervals)
    common.write_json(OUTPUT / "paired-intervals.json", intervals)
    return dict(
        profile_rows=len(profile_rows),
        daily_rows=len(daily_rows),
        summary_rows=len(summary_rows),
        optima_rows=len(optima),
        paired_intervals=len(intervals),
    )


def run_profile():
    """Execute the protocol only after all 40 source hashes have been checked."""
    torch.set_num_threads(1)
    started = time.perf_counter()
    protocol, protocol_hash, parent_hash = verify_protocol()
    sources = _source_hashes()
    checks = synthetic_checks()
    parameterization, learned = learned_diagnostics()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "protocol.sha256").write_text(protocol_hash + "\n")
    records = []
    replays = 0
    reused = 0
    for entry in sorted(protocol["checkpoint_manifest"], key=lambda r: (r["key"], r["seed"])):
        key, seed = entry["key"], entry["seed"]
        identifier = f'C2C4__{key.replace("/","_")}__joint_gaussian__{seed}'
        checkpoint = common.BASE / entry["checkpoint"]
        reference_path = OUT / "references" / (identifier + ".json")
        reference = json.loads(reference_path.read_text())
        target = OUTPUT / "profiles" / (key.replace("/", "_") + "__" + str(seed) + ".json")
        if target.exists():
            record = json.loads(target.read_text())
            if (
                record["protocol_sha256"] != protocol_hash
                or record["parent_protocol_sha256"] != parent_hash
                or record["checkpoint_sha256"] != entry["sha256"]
                or record["source_sha256"] != sources
                or record["reference_sha256"] != common.digest(reference_path)
            ):
                raise RuntimeError(f"Existing profile belongs to different inputs: {target}")
            reused += 1
        else:
            if common.digest(checkpoint) != entry["sha256"]:
                raise RuntimeError("Checkpoint changed before replay")
            data = common.load_real(key)
            model = common.build_market(data, seed, "joint_gaussian")
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model.load_state_dict(saved["state_dict"])
            model.eval()
            if type(model) is not common.DifferentiableMarket or model.config.dispersion != 50.0:
                raise RuntimeError("Only the frozen original full DGD with fixed r=50 is permitted")
            cached = replay_once(model, data)
            segments, gradients = profile_cached(cached)
            record = dict(
                key=key,
                seed=seed,
                checkpoint=entry["checkpoint"],
                checkpoint_sha256=entry["sha256"],
                reference_file=str(reference_path.relative_to(OUT)),
                reference_sha256=common.digest(reference_path),
                protocol_sha256=protocol_hash,
                parent_protocol_sha256=parent_hash,
                source_sha256=sources,
                source_file=str(target.relative_to(OUT)),
                segments=segments,
                gradients=[dict(key=key, seed=seed, **row) for row in gradients],
                completed_utc=now(),
            )
            record["r50_reference_check"] = check_reference(record, reference)
            common.write_json(target, record)
            replays += 1
        check_reference(record, reference)
        records.append(record)
        print(
            json.dumps(
                dict(
                    event="profile_checkpoint",
                    key=key,
                    seed=seed,
                    completed=len(records),
                    newly_replayed=replays,
                    reused=reused,
                )
            ),
            flush=True,
        )
    counts = summarize_profiles(records)
    diagnostics = dict(
        parameterization=parameterization,
        learned_selections=learned,
        gradients=[g for record in records for g in record["gradients"]],
        synthetic_checks=checks,
        source_sha256=sources,
        protocol_sha256=protocol_hash,
        parent_protocol_sha256=parent_hash,
        checkpoint_replays=40,
        replays_performed_this_invocation=replays,
        reused_checkpoint_profiles=reused,
        r50_reference_checks=[
            dict(key=r["key"], seed=r["seed"], **r["r50_reference_check"]) for r in records
        ],
        interpretation="Validation and test grid optima are fixed-parameter likelihood diagnostics. No fitted model, checkpoint, or reported prediction is selected or replaced using test profiles.",
    )
    common.write_json(OUTPUT / "diagnostics.json", diagnostics)
    if (
        common.digest(PROTOCOL) != protocol_hash
        or common.digest(OUT / "protocol.json") != parent_hash
    ):
        raise RuntimeError("Protocol changed during dispersion profiling")
    if _source_hashes() != sources:
        raise RuntimeError("Profiling source changed during execution")
    receipt = dict(
        utc=now(),
        protocol_sha256=protocol_hash,
        parent_protocol_sha256=parent_hash,
        checkpoints=40,
        dispersion_values=list(GRID),
        segments=list(SEGMENTS),
        replays_performed=replays,
        reused=reused,
        seconds=time.perf_counter() - started,
        r50_exact_matches=40,
        source_sha256=sources,
        **counts,
        output_directory=str(OUTPUT.relative_to(OUT)),
    )
    common.write_json(OUT / "A5b-profile-complete.json", receipt)
    return receipt


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-only", action="store_true")
    parser.add_argument("--check-output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.synthetic_only:
        result = synthetic_checks()
        if args.check_output:
            common.write_json(args.check_output, result)
        print(json.dumps(result))
    else:
        if args.check_output:
            parser.error("--check-output is only for --synthetic-only")
        print(json.dumps(run_profile()))
