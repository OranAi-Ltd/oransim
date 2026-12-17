"""Prepare reproducibility metadata from the current run, without fitting models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from main_experiments import common

from . import run


def write_once(path, value):
    """Allow retries only when the existing document describes the same inputs."""
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise RuntimeError(f"Existing metadata differs: {path}")
    else:
        common.write_json(path, value)


def write_hash(path):
    target = path.with_suffix(".sha256")
    digest = common.digest(path)
    if target.exists() and target.read_text().strip() != digest:
        raise RuntimeError(f"Existing metadata hash differs: {target}")
    if not target.exists():
        target.write_text(digest + "\n")


def checked_a4_seals():
    """Verify complete fit seals against this protocol, the selections and checkpoints."""
    protocol_hash = common.digest(run.OUT / "protocol.json")
    hashes = {}
    for suite in ("A4", "A4-discrete"):
        seal_path = run.OUT / (suite + "-selection-seal.json")
        seal = json.loads(seal_path.read_text())
        jobs = run.jobs(suite)
        if seal["protocol_sha256"] != protocol_hash or set(seal["jobs"]) != {j["id"] for j in jobs}:
            raise RuntimeError(f"Incomplete or mismatched {suite} seal")
        for job in jobs:
            paths = {kind: run.path(job, kind) for kind in ("checkpoint", "selections")}
            digests = {kind: common.digest(path) for kind, path in paths.items()}
            selection = json.loads(paths["selections"].read_text())
            if (
                digests != seal["jobs"][job["id"]]
                or selection["job"] != job
                or selection["snapshot_sha256"] != digests["checkpoint"]
                or selection["model_sources"] != run.model_sources(job)
            ):
                raise RuntimeError("Fit or source changed: " + job["id"])
        hashes[suite] = common.digest(seal_path)
    return hashes


def prepare_family():
    suites = checked_a4_seals()
    target = run.OUT / "A4-family-selection-seal.json"
    if target.exists():
        value = json.loads(target.read_text())
        if value["suites"] != suites:
            raise RuntimeError("Existing family seal differs from the current fits")
    else:
        common.write_json(target, dict(utc=run.now(), suites=suites))
    return target


def prepare_a4_manifest():
    family = prepare_family()
    selected = [job for job in run.jobs("A4") if job["dimensions"] == 2]
    if len(selected) != 6:
        raise RuntimeError("Expected six Gaussian d=2 checkpoints")
    rows = []
    for job in selected:
        checkpoint, selection = run.path(job, "checkpoint"), run.path(job, "selections")
        rows.append(
            dict(
                checkpoint=str(checkpoint.relative_to(common.BASE)),
                sha256=common.digest(checkpoint),
                selection=str(selection.relative_to(common.BASE)),
            )
        )
    value = dict(
        family_seal=str(family.relative_to(common.BASE)),
        family_sha256=common.digest(family),
        format="torch.load(weights_only=True): state_dict, train_state, config, job",
        checkpoints=rows,
    )
    target = run.OUT / "A4-d2-checkpoints.json"
    write_once(target, value)
    return target


def prepare_profile(extended=False):
    from . import dispersion_profile, dispersion_profile_extended

    profile = dispersion_profile_extended if extended else dispersion_profile
    target = profile.PROTOCOL
    existing = json.loads(target.read_text()) if target.exists() else {}
    seal = json.loads((common.OUT / "core-selection-seal.json").read_text())
    manifest = []
    for key in common.SLOTS:
        for seed in common.SEEDS:
            identifier = f'C2C4__{key.replace("/", "_")}__joint_gaussian__{seed}'
            checkpoint = common.PRIVATE / "checkpoints" / (identifier + ".pt")
            reference = run.OUT / "references" / (identifier + ".json")
            digest = common.digest(checkpoint)
            saved = json.loads(reference.read_text())
            if (
                seal["jobs"][identifier]["checkpoint_sha256"] != digest
                or saved["checkpoint_sha256"] != digest
                or "count_nb_nll" not in saved["horizons"]["1"]["metrics"]
            ):
                raise RuntimeError("Checkpoint or reference differs: " + identifier)
            manifest.append(
                dict(
                    key=key,
                    seed=seed,
                    checkpoint=str(checkpoint.relative_to(common.BASE)),
                    sha256=digest,
                    reference=str(reference.relative_to(run.OUT)),
                )
            )
    value = dict(
        created_utc=existing.get("created_utc", run.now()),
        parent_protocol_sha256=common.digest(run.OUT / "protocol.json"),
        dispersion_grid=list(profile.GRID),
        seeds=common.SEEDS,
        windows=list(common.SLOTS),
        segments=list(profile.SEGMENTS),
        horizon=1,
        metric="cell-mean NB2 NLL",
        replay="Fixed parameters and observed-feedback replay; dispersion affects likelihood only.",
        optimum="Grid minima are diagnostic; test values do not select a model.",
        uncertainty=dict(
            resamples=5000,
            seed=20260926,
            calendar_blocks={"kuairand": 3, "retail": 7},
            comparisons="each grid value minus 50",
            intervals=["seed", "calendar", "crossed"],
        ),
        checkpoint_manifest=manifest,
        source_sha256=profile._source_hashes(),
    )
    if extended:
        value["previous_profile_protocol_sha256"] = common.digest(dispersion_profile.PROTOCOL)
        value["A5b_validation_selection"] = "Fixed dispersion and initialization grid."
    write_once(target, value)
    write_hash(target)
    profile.verify_protocol()
    return target


def prepare_refit():
    from . import dispersion_profile_extended, dispersion_refit

    profile = dispersion_profile_extended.OUTPUT / "optima.tsv"
    settings = {
        "kuairand/standard": ([2, 3, 5], 3),
        "kuairand/random": ([2, 3, 5], 3),
        "retail/2010": ([10, 20, 50], 10),
        "retail/2011": ([10, 20, 50], 20),
    }
    oldseal = json.loads((common.OUT / "core-selection-seal.json").read_text())
    new, reused = [], []
    for key, (grid, initial) in settings.items():
        for seed in common.SEEDS[:3]:
            base = dict(suite="A5b", key=key, model="joint_gaussian", seed=seed, alpha=0.05)
            for mode, field, value in [("fixed", "dispersion_value", v) for v in grid]:
                job = dict(base, dispersion_mode=mode, **{field: value})
                job["id"] = (
                    f'A5b__{key.replace("/", "_")}__joint_gaussian__{seed}__dispersion_mode-{mode}__{field}-{value}'
                )
                if key.startswith("retail") and mode == "fixed" and value == 50:
                    identifier = f'C2C4__{key.replace("/", "_")}__joint_gaussian__{seed}'
                    checkpoint = common.PRIVATE / "checkpoints" / (identifier + ".pt")
                    reference = run.OUT / "references" / (identifier + ".json")
                    digest = common.digest(checkpoint)
                    saved = json.loads(reference.read_text())
                    if (
                        digest != oldseal["jobs"][identifier]["checkpoint_sha256"]
                        or saved["checkpoint_sha256"] != digest
                    ):
                        raise RuntimeError("Reference checkpoint changed: " + identifier)
                    job.update(
                        reference_file=str(reference.relative_to(run.OUT)),
                        reference_sha256=common.digest(reference),
                        checkpoint=str(checkpoint.relative_to(common.BASE)),
                        checkpoint_sha256=digest,
                    )
                    reused.append(job)
                else:
                    new.append(job)
    target = dispersion_refit.PROTOCOL
    existing = json.loads(target.read_text()) if target.exists() else {}
    value = dict(
        created_utc=existing.get("created_utc", run.now()),
        status="Fixed initialization grid.",
        parent_protocol_sha256=common.digest(run.OUT / "protocol.json"),
        extended_profile_protocol_sha256=common.digest(dispersion_profile_extended.PROTOCOL),
        selection_profile_file=str(profile.relative_to(run.OUT)),
        selection_profile_sha256=common.digest(profile),
        policy=common.POLICY,
        learning_rate=0.025,
        alpha=0.05,
        seeds=common.SEEDS[:3],
        window_settings={
            k: dict(fixed_values=v[0], initial_dispersion=float(v[1])) for k, v in settings.items()
        },
        selection="Seal all 30 new fits and six references before test scoring.",
        horizons=[1, 3, 7],
        source_sha256=dispersion_refit.source_hashes(),
        jobs=new,
        reused_jobs=reused,
    )
    write_once(target, value)
    write_hash(target)
    dispersion_refit.verify_protocol()
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "metadata", choices=("a4-family", "a4-manifest", "a5-profile", "a5b-profile", "a5b-refit")
    )
    args = parser.parse_args()
    target = {
        "a4-family": prepare_family,
        "a4-manifest": prepare_a4_manifest,
        "a5-profile": prepare_profile,
        "a5b-profile": lambda: prepare_profile(True),
        "a5b-refit": prepare_refit,
    }[args.metadata]()
    print(json.dumps(dict(path=str(target.relative_to(common.BASE)), sha256=common.digest(target))))


if __name__ == "__main__":
    main()
