"""A5b fixed/log-dispersion refits under a separate immutable protocol.

The protocol supplies 30 new fits and six Retail r=50 references. Selection
records and all checkpoint hashes are sealed together before any A5b test score.
A log-dispersion parameter shares Adam's 0.025 learning rate with every other
parameter and receives no L2 term. No existing implementation is modified.
"""

from __future__ import annotations

import os

for _thread_name in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_thread_name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import json
import multiprocessing as mp
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from main_experiments import common
from torch import nn

from . import run, statistics, variants

OUT, PRIVATE = run.OUT, run.PRIVATE
PROTOCOL = OUT / "A5b-protocol.json"
SEAL = OUT / "A5b-selection-seal.json"
POLICY = common.POLICY
SMALL_SEEDS = common.SEEDS[:3]


class LogDispersionMarket(common.DifferentiableMarket):
    """Positive global NB2 size r=exp(log_dispersion), without an r prior."""

    def __init__(self, config, initial_dispersion):
        super().__init__(config)
        if not np.isfinite(initial_dispersion) or initial_dispersion <= 0:
            raise ValueError("positive finite initial dispersion required")
        self.log_dispersion = nn.Parameter(
            torch.tensor(np.log(initial_dispersion), dtype=common.DTYPE)
        )

    def dispersion(self):
        return self.log_dispersion.exp()

    def loss(self, batch, patterns, state=None):
        parts, out = super().loss(batch, patterns, state)
        n = patterns.sum(-1)
        mean, r = out["exposures"].clamp_min(1e-12), self.dispersion()
        nb = (
            torch.lgamma(n + r)
            - torch.lgamma(n + 1)
            - torch.lgamma(r)
            + r * (torch.log(r) - torch.log(r + mean))
            + n * (torch.log(mean) - torch.log(r + mean))
        )
        parts["count_nll"] = -nb.mean()
        return parts, out

    def regularizer(self):
        # The inherited regularizer enumerates trainable parameters. Remove its
        # log-dispersion term while preserving every original coefficient term.
        return super().regularizer() - self.log_dispersion.square()


def build(job, data):
    base = variants.build(dict(seed=int(job["seed"]), model="joint_gaussian"), data)
    if job["dispersion_mode"] == "fixed":
        value = float(job["dispersion_value"])
        if not np.isfinite(value) or value <= 0:
            raise ValueError("invalid fixed dispersion")
        base.config = replace(base.config, dispersion=value)
        return base
    if job["dispersion_mode"] != "log":
        raise ValueError("dispersion_mode must be fixed or log")
    initial = float(job["initial_dispersion"])
    model = LogDispersionMarket(replace(base.config, dispersion=initial), initial)
    loaded = model.load_state_dict(base.state_dict(), strict=False)
    if loaded.missing_keys != ["log_dispersion"] or loaded.unexpected_keys:
        raise RuntimeError("Unexpected state transfer during log-dispersion initialization")
    return model


def selected_dispersion(model):
    return (
        float(model.dispersion().detach())
        if isinstance(model, LogDispersionMarket)
        else model.config.dispersion
    )


def fit(job, data, policy, checkpoint, learning_rate=0.025):
    model = build(job, data)
    state, result = common.fit_market_uniform(
        model,
        data.split["train"],
        data.split["validation"],
        policy,
        learning_rate=learning_rate,
        count_weight=job["alpha"],
    )
    checkpoint = Path(checkpoint)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        dict(
            state_dict=model.state_dict(),
            train_state=state.to_dict(),
            config=model.config.__dict__,
            job=job,
        ),
        checkpoint,
    )
    checkpoint.chmod(0o600)
    result.update(
        snapshot_sha256=common.digest(checkpoint),
        selected_dispersion=selected_dispersion(model),
        parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        nodes_per_component=len(model.nodes),
    )
    return result


def restore(job, data, checkpoint):
    model = build(job, data)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["job"] != job or saved["config"] != model.config.__dict__:
        raise RuntimeError("Checkpoint configuration/job differs from its protocol")
    model.load_state_dict(saved["state_dict"])
    return model, common.MarketState.from_dict(saved["train_state"])


def score(job, data, selection, checkpoint):
    model, state = restore(job, data, checkpoint)
    r = selected_dispersion(model)
    if r != selection["selected_dispersion"]:
        raise RuntimeError("Selected dispersion differs from checkpoint")
    return statistics.score_market(model, data, state, dispersion=r)


def source_hashes():
    """Call after copying this module into its final code directory."""
    paths = [
        Path(__file__),
        Path(variants.__file__),
        Path(common.__file__),
        Path(run.__file__),
        Path(statistics.__file__),
        common.BASE / "backend/oransim/research/dgd/world_model/differentiable_market.py",
        common.BASE / "backend/oransim/research/dgd/world_model/population_comparisons.py",
        common.BASE / "backend/oransim/research/dgd/world_model/population_gru_projection.py",
        common.BASE / "backend/scripts/dgd/feedback_channels.py",
        common.BASE / "backend/scripts/dgd/evaluate_population_behavior.py",
    ]
    return {str(path.relative_to(common.BASE)): common.digest(path) for path in paths}


def artifact(job, kind):
    if kind == "checkpoint":
        return (
            common.BASE / job["checkpoint"]
            if "reference_file" in job
            else PRIVATE / "checkpoints" / (job["id"] + ".pt")
        )
    return OUT / kind / (job["id"] + ".json")


def verify_protocol():
    if not PROTOCOL.exists():
        raise RuntimeError("A5b protocol must be written before fitting")
    protocol = json.loads(PROTOCOL.read_text())
    digest = common.digest(PROTOCOL)
    if protocol.get("parent_protocol_sha256") != common.digest(OUT / "protocol.json"):
        raise RuntimeError("A5b parent protocol differs")
    for field, expected in (
        ("policy", POLICY),
        ("learning_rate", 0.025),
        ("alpha", 0.05),
        ("seeds", SMALL_SEEDS),
    ):
        if protocol.get(field) != expected:
            raise RuntimeError(f"A5b protocol differs in {field}")
    if protocol.get("source_sha256") != source_hashes():
        raise RuntimeError("A5b code differs from sealed protocol sources")
    new, reused = protocol.get("jobs", []), protocol.get("reused_jobs", [])
    jobs = [*new, *reused]
    if len(new) != 30 or len(reused) != 6 or len({j["id"] for j in jobs}) != 36:
        raise RuntimeError("A5b requires 30 new jobs and six distinct reused jobs")
    expected = {(key, seed) for key in common.SLOTS for seed in SMALL_SEEDS}
    grouped = {key: [] for key in expected}
    for job in jobs:
        if (
            job.get("suite") != "A5b"
            or job.get("model") != "joint_gaussian"
            or job.get("alpha") != 0.05
        ):
            raise RuntimeError("Unexpected A5b model/objective")
        if not job["id"].startswith("A5b__") or Path(job["id"]).name != job["id"]:
            raise RuntimeError("Invalid A5b artifact identifier")
        key = (job["key"], job["seed"])
        if key not in grouped:
            raise RuntimeError("Unexpected A5b window or seed")
        grouped[key].append(job)
    for (key, seed), entries in grouped.items():
        fixed = [j for j in entries if j.get("dispersion_mode") == "fixed"]
        required_fixed = {2, 3, 5} if key.startswith("kuairand") else {10, 20, 50}
        if (
            len(entries) != 3
            or len(fixed) != 3
            or {j["dispersion_value"] for j in fixed} != required_fixed
        ):
            raise RuntimeError(f"Unexpected A5b dispersion grid/initialization for {key}/{seed}")
    oldseal = json.loads((common.OUT / "core-selection-seal.json").read_text())
    for job in new:
        if "reference_file" in job:
            raise RuntimeError("New fits must not contain a reuse reference")
    for job in reused:
        if not (
            job["key"].startswith("retail")
            and job["dispersion_mode"] == "fixed"
            and job["dispersion_value"] == 50
        ):
            raise RuntimeError("Only Retail fixed-r50 jobs may reuse references")
        identifier = f'C2C4__{job["key"].replace("/","_")}__joint_gaussian__{job["seed"]}'
        checkpoint = artifact(job, "checkpoint")
        expected_checkpoint = common.PRIVATE / "checkpoints" / (identifier + ".pt")
        if checkpoint.resolve() != expected_checkpoint.resolve():
            raise RuntimeError("Unexpected reused checkpoint")
        sha = common.digest(checkpoint)
        if (
            sha != job["checkpoint_sha256"]
            or sha != oldseal["jobs"][identifier]["checkpoint_sha256"]
        ):
            raise RuntimeError("Reused checkpoint changed")
        reference = OUT / job["reference_file"]
        if common.digest(reference) != job["reference_sha256"]:
            raise RuntimeError("Reused reference changed")
        record = json.loads(reference.read_text())
        if (
            record["checkpoint_sha256"] != sha
            or record["job"]["key"] != job["key"]
            or record["job"]["seed"] != job["seed"]
            or record["job"]["model"] != "joint_gaussian"
        ):
            raise RuntimeError("Reuse reference is not the required original full model")
    return protocol, digest


def _selection_metadata(job, protocol, protocol_hash):
    return dict(
        job=job,
        checkpoint=str(artifact(job, "checkpoint").relative_to(common.BASE)),
        policy=protocol["policy"],
        learning_rate=protocol["learning_rate"],
        source_sha256=protocol["source_sha256"],
        protocol_sha256=protocol_hash,
        parent_protocol_sha256=protocol["parent_protocol_sha256"],
        completed_utc=run.now(),
    )


def _verify_selection(job, protocol, protocol_hash):
    target = artifact(job, "selections")
    selection = json.loads(target.read_text())
    for name, expected in (
        ("job", job),
        ("protocol_sha256", protocol_hash),
        ("parent_protocol_sha256", protocol["parent_protocol_sha256"]),
        ("source_sha256", protocol["source_sha256"]),
        ("policy", protocol["policy"]),
    ):
        if selection.get(name) != expected:
            raise RuntimeError(f'A5b existing selection differs in {name}: {job["id"]}')
    if common.digest(artifact(job, "checkpoint")) != selection["snapshot_sha256"]:
        raise RuntimeError("A5b selected checkpoint changed")
    return selection


def _reuse_selection(job, protocol, protocol_hash):
    identifier = f'C2C4__{job["key"].replace("/","_")}__joint_gaussian__{job["seed"]}'
    old_path = common.OUT / "selections" / (identifier + ".json")
    old_seal = json.loads((common.OUT / "core-selection-seal.json").read_text())
    if common.digest(old_path) != old_seal["jobs"][identifier]["selection_sha256"]:
        raise RuntimeError("Reused validation selection differs from its Reference seal")
    old = json.loads(old_path.read_text())
    selection = {
        k: old[k] for k in ("epochs", "selected_epoch", "validation_objective", "hit_epoch_cap")
    }
    selection.update(
        _selection_metadata(job, protocol, protocol_hash),
        reused=True,
        selected_dispersion=50.0,
        snapshot_sha256=job["checkpoint_sha256"],
        reference_file=job["reference_file"],
        reference_sha256=job["reference_sha256"],
        source_selection_file=str(old_path.relative_to(common.BASE)),
        source_selection_sha256=common.digest(old_path),
    )
    common.write_json(artifact(job, "selections"), selection)


def _write_score(job, selection, result, protocol, protocol_hash, reused=False):
    result.update(
        job=job,
        selected_dispersion=selection["selected_dispersion"],
        reused=reused,
        selection_sha256=common.digest(artifact(job, "selections")),
        checkpoint_sha256=selection["snapshot_sha256"],
        source_sha256=protocol["source_sha256"],
        protocol_sha256=protocol_hash,
        parent_protocol_sha256=protocol["parent_protocol_sha256"],
        completed_utc=run.now(),
    )
    if reused:
        result.update(
            reference_file=job["reference_file"], reference_sha256=job["reference_sha256"]
        )
    common.write_json(artifact(job, "scores"), result)


def _worker(job, phase, expected_hash):
    protocol, protocol_hash = verify_protocol()
    if protocol_hash != expected_hash:
        raise RuntimeError("A5b protocol changed after dispatch")
    started = time.perf_counter()
    data = common.load_real(job["key"])
    checkpoint = artifact(job, "checkpoint")
    if phase == "fit":
        result = fit(job, data, protocol["policy"], checkpoint, protocol["learning_rate"])
        if source_hashes() != protocol["source_sha256"] or common.digest(PROTOCOL) != protocol_hash:
            raise RuntimeError("A5b fitting source/protocol changed")
        result.update(_selection_metadata(job, protocol, protocol_hash), reused=False)
        common.write_json(artifact(job, "selections"), result)
    else:
        selection = _verify_selection(job, protocol, protocol_hash)
        result = score(job, data, selection, checkpoint)
        if source_hashes() != protocol["source_sha256"] or common.digest(PROTOCOL) != protocol_hash:
            raise RuntimeError("A5b scoring source/protocol changed")
        _write_score(job, selection, result, protocol, protocol_hash)
    return dict(id=job["id"], pid=os.getpid(), seconds=time.perf_counter() - started)


def _manifest(protocol, protocol_hash):
    result = {}
    for job in [*protocol["jobs"], *protocol["reused_jobs"]]:
        selected = _verify_selection(job, protocol, protocol_hash)
        result[job["id"]] = dict(
            selection_sha256=common.digest(artifact(job, "selections")),
            checkpoint=str(artifact(job, "checkpoint").relative_to(common.BASE)),
            checkpoint_sha256=selected["snapshot_sha256"],
            reused=bool(selected["reused"]),
        )
    return result


def _verify_seal(protocol, protocol_hash):
    if not SEAL.exists():
        raise RuntimeError("All A5b fits must be sealed before any test score")
    seal = json.loads(SEAL.read_text())
    if (
        seal.get("protocol_sha256") != protocol_hash
        or seal.get("parent_protocol_sha256") != protocol["parent_protocol_sha256"]
        or seal.get("source_sha256") != protocol["source_sha256"]
        or seal.get("jobs") != _manifest(protocol, protocol_hash)
    ):
        raise RuntimeError("A5b complete selection seal differs from current artifacts")
    return seal


def _verify_existing_score(job, protocol, protocol_hash):
    selection = _verify_selection(job, protocol, protocol_hash)
    record = json.loads(artifact(job, "scores").read_text())
    expected = dict(
        job=job,
        protocol_sha256=protocol_hash,
        parent_protocol_sha256=protocol["parent_protocol_sha256"],
        source_sha256=protocol["source_sha256"],
        checkpoint_sha256=selection["snapshot_sha256"],
        selection_sha256=common.digest(artifact(job, "selections")),
    )
    if any(record.get(k) != v for k, v in expected.items()):
        raise RuntimeError("A5b existing score differs from sealed inputs")


def run_phase(phase, workers=3):
    if phase not in ("fit", "score") or workers not in range(1, 6):
        raise ValueError("invalid phase/worker count")
    protocol, protocol_hash = verify_protocol()
    started = time.perf_counter()
    if phase == "score":
        _verify_seal(protocol, protocol_hash)
        receipt = OUT / "A5b-fit-complete.json"
        if (
            not receipt.exists()
            or json.loads(receipt.read_text()).get("protocol_sha256") != protocol_hash
        ):
            raise RuntimeError("A5b fitting must finish before scoring")
    # Reference rows are logical cells in the same sealed suite; their existing
    # test metrics are copied only in the score phase, after all new fits finish.
    for job in protocol["reused_jobs"]:
        target = artifact(job, "selections" if phase == "fit" else "scores")
        if target.exists():
            if phase == "fit":
                _verify_selection(job, protocol, protocol_hash)
            else:
                _verify_existing_score(job, protocol, protocol_hash)
        elif phase == "fit":
            _reuse_selection(job, protocol, protocol_hash)
        else:
            selection = _verify_selection(job, protocol, protocol_hash)
            result = deepcopy(json.loads((OUT / job["reference_file"]).read_text()))
            _write_score(job, selection, result, protocol, protocol_hash, reused=True)
    remaining = []
    for job in protocol["jobs"]:
        target = artifact(job, "selections" if phase == "fit" else "scores")
        if target.exists():
            if phase == "fit":
                _verify_selection(job, protocol, protocol_hash)
            else:
                _verify_existing_score(job, protocol, protocol_hash)
        else:
            remaining.append(job)
    print(
        json.dumps(
            dict(
                event="start",
                suite="A5b",
                phase=phase,
                remaining=len(remaining),
                workers=workers,
                pid=os.getpid(),
                utc=run.now(),
            )
        ),
        flush=True,
    )
    failures = []
    if remaining:
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=mp.get_context("spawn"),
            initializer=run.initialize_worker,
        ) as pool:
            futures = {pool.submit(_worker, job, phase, protocol_hash): job for job in remaining}
            for future in as_completed(futures):
                job = futures[future]
                try:
                    print(
                        json.dumps(
                            dict(event="complete", suite="A5b", phase=phase, **future.result())
                        ),
                        flush=True,
                    )
                except Exception as error:
                    failure = dict(
                        job=job, phase=phase, error=repr(error), traceback=traceback.format_exc()
                    )
                    failures.append(failure)
                    common.write_json(OUT / "errors" / (phase + "-" + job["id"] + ".json"), failure)
                    print(
                        json.dumps(dict(event="error", id=job["id"], error=repr(error))), flush=True
                    )
    if failures:
        raise RuntimeError(f"{len(failures)} A5b jobs failed; completed artifacts are preserved")
    verify_protocol()
    if phase == "fit":
        manifest = _manifest(protocol, protocol_hash)
        if SEAL.exists():
            _verify_seal(protocol, protocol_hash)
        else:
            common.write_json(
                SEAL,
                dict(
                    sealed_utc=run.now(),
                    protocol_sha256=protocol_hash,
                    parent_protocol_sha256=protocol["parent_protocol_sha256"],
                    source_sha256=protocol["source_sha256"],
                    jobs=manifest,
                ),
            )
    else:
        for job in [*protocol["jobs"], *protocol["reused_jobs"]]:
            _verify_existing_score(job, protocol, protocol_hash)
    receipt_path = OUT / f"A5b-{phase}-complete.json"
    receipt = dict(
        utc=run.now(),
        protocol_sha256=protocol_hash,
        parent_protocol_sha256=protocol["parent_protocol_sha256"],
        source_sha256=protocol["source_sha256"],
        logical_jobs=36,
        reused=6,
        seconds=time.perf_counter() - started,
        executed_this_invocation=len(remaining),
        **({"new_fits": 30} if phase == "fit" else {"new_scores": 30}),
    )
    # Preserve original seal and completion timestamps when a finished phase is
    # invoked again; old scores must retain their original chronology evidence.
    if receipt_path.exists():
        old = json.loads(receipt_path.read_text())
        if old.get("protocol_sha256") != protocol_hash:
            raise RuntimeError("Existing completion belongs to a different protocol")
        return old
    common.write_json(receipt_path, receipt)
    return receipt


def synthetic_checks():
    """Check initialization and gradients without loading data or optimizing."""
    from oransim.research.dgd.world_model.differentiable_market import MarketBatch

    torch.set_num_threads(1)
    cfg = common.MarketConfig(groups=2, campaigns=1, features=2, heads=("a", "b"), quadrature=7)
    data = common.RealData(
        "synthetic", {}, {}, cfg, np.array([[-1.0, -1.3]]), np.array([[0.2, 0.1], [0.3, 0.2]])
    )
    job = dict(
        seed=20260915,
        model="joint_gaussian",
        alpha=0.05,
        dispersion_mode="fixed",
        dispersion_value=50.0,
    )
    base = common.build_market(data, job["seed"], "joint_gaussian")
    fixed = build(job, data)
    assert base.config == fixed.config
    assert all(
        torch.equal(value, fixed.state_dict()[name]) for name, value in base.state_dict().items()
    )
    batch = MarketBatch.create([0, 1], [0, 0], [[0.2, -0.1], [0.1, 0.3]], [100.0, 80.0])
    patterns = torch.tensor([[17, 1, 2, 0], [25, 2, 0, 1]], dtype=common.DTYPE)
    base_parts, base_out = base.loss(batch, patterns)
    fixed_parts, fixed_out = fixed.loss(batch, patterns)
    assert all(torch.equal(base_parts[k], fixed_parts[k]) for k in base_parts)
    for model, parts in ((base, base_parts), (fixed, fixed_parts)):
        count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        objective = (
            parts["joint_nll"] + 0.05 * parts["count_nll"] + 0.001 * model.regularizer() / count
        )
        objective.backward()
    base_parameters = dict(base.named_parameters())
    for name, p in fixed.named_parameters():
        reference = base_parameters[name]
        assert (p.grad is None and reference.grad is None) or torch.equal(p.grad, reference.grad)
    log_job = dict(
        seed=job["seed"],
        model="joint_gaussian",
        alpha=0.05,
        dispersion_mode="log",
        initial_dispersion=3.0,
    )
    learned = build(log_job, data)
    assert all(
        torch.equal(value, learned.state_dict()[name]) for name, value in base.state_dict().items()
    )
    assert learned.initial_state().to_dict() == base.initial_state().to_dict()
    parts, out = learned.loss(batch, patterns)
    assert all(
        torch.equal(base_out[name], out[name])
        for name in base_out
        if isinstance(base_out[name], torch.Tensor)
    )
    gradient = torch.autograd.grad(parts["count_nll"], learned.log_dispersion, retain_graph=True)[0]
    n = patterns.sum(-1)
    mu = out["exposures"].detach().clamp_min(1e-12)
    r = learned.dispersion().detach()
    expected = (
        r
        * (
            torch.digamma(r) - torch.digamma(n + r) + torch.log1p(mu / r) + (n - mu) / (r + mu)
        ).mean()
    )
    torch.testing.assert_close(gradient, expected, rtol=1e-10, atol=1e-12)
    regularizer_gradient = torch.autograd.grad(learned.regularizer(), learned.log_dispersion)[0]
    assert float(regularizer_gradient) == 0.0
    np.testing.assert_allclose(
        float(learned.regularizer().detach()),
        float(base.regularizer().detach()),
        rtol=1e-12,
        atol=1e-12,
    )
    return dict(
        passed=True,
        fixed_r50_state_dict_bitwise_equal=True,
        fixed_r50_losses_bitwise_equal=True,
        fixed_r50_all_parameter_gradients_bitwise_equal=True,
        log_model_original_state_dict_bitwise_equal=True,
        log_model_forward_bitwise_equal=True,
        log_model_initial_state_equal=True,
        log_initial_parameter=float(learned.log_dispersion.detach()),
        initial_dispersion=float(r),
        count_nll_gradient_wrt_log_r=float(gradient),
        analytic_chain_rule_gradient=float(expected),
        regularizer_gradient_wrt_log_r=float(regularizer_gradient),
        learning_rate=0.025,
        training_runs=0,
        real_checkpoints_loaded=0,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "score", "check"))
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=3)
    parser.add_argument("--check-output", type=Path)
    args = parser.parse_args()
    if args.phase == "check":
        result = synthetic_checks()
        if args.check_output:
            common.write_json(args.check_output, result)
        print(json.dumps(result))
    else:
        if args.check_output:
            parser.error("--check-output is only for check")
        print(json.dumps(run_phase(args.phase, args.workers)))
