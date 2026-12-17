"""Validate state-channel semantics, baseline identity and dispersion gradients."""

from types import MethodType

import torch
from feedback_channels import channel_transition
from main_experiments import common

from . import variants
from .run import OUT


def main():
    torch.set_num_threads(1)
    data = common.load_real("kuairand/standard")
    day = data.split["train"][0]
    job = dict(model="joint_gaussian", seed=20260915)
    base = common.build_market(data, job["seed"])
    wrapped = variants.build(job, data)
    for name, tensor in base.state_dict().items():
        assert torch.equal(tensor, wrapped.state_dict()[name]), name
    checks = ["unmodified_wrapper_initialization_exact"]
    for mode in ("remove_response_state", "remove_arrival_error_state"):
        reference = common.build_market(data, job["seed"])
        reference.transition = MethodType(channel_transition(mode), reference)
        model = variants.build(dict(job, channel=mode), data)
        state, expected = model.initial_state(), reference.initial_state()
        for current in data.split["train"][:3]:
            result = model(current.batch, state)
            state = model.transition(state, current.batch, result, current.patterns)
            expected = reference.transition(
                expected, current.batch, reference(current.batch, expected), current.patterns
            )
            for field in ("shift", "memory", "fatigue", "common", "supply"):
                assert torch.equal(getattr(state, field), getattr(expected, field))
        disabled = (
            ("shift", "memory", "fatigue")
            if mode == "remove_response_state"
            else ("common", "supply")
        )
        for field in disabled:
            assert torch.count_nonzero(getattr(state, field)) == 0
        parts, _ = model.day_loss(day, state)
        (parts["joint_nll"] + 0.05 * parts["count_nll"]).backward()
        assert any(p.grad is not None and torch.any(p.grad != 0) for p in model.parameters())
        checks.append(mode + "_matches_frozen_transition_and_trains")
    for dim, q, total in ((2, 7, 49), (3, 9, 9)):
        model = variants.build(dict(job, dimensions=dim, quadrature=q), data)
        assert tuple(model.nodes.shape) == (total, dim)
        assert bool(torch.all(model.node_weights > 0))
        assert torch.allclose(model.node_weights.sum(), torch.tensor(1.0, dtype=common.DTYPE))
        parts, _ = model.day_loss(day, model.initial_state())
        parts["joint_nll"].backward()
        assert model.means.grad is not None and torch.isfinite(model.means.grad).all()
        checks.append(f"d{dim}_nodes_and_population_gradient")
    learned = variants.build(dict(job, learn_dispersion=True), data)
    fixed_loss, _ = base.day_loss(day, base.initial_state())
    learned_loss, _ = learned.day_loss(day, learned.initial_state())
    assert torch.allclose(fixed_loss["count_nll"], learned_loss["count_nll"], rtol=1e-9, atol=1e-9)
    learned_loss["count_nll"].backward()
    assert torch.isfinite(learned.raw_dispersion.grad) and learned.raw_dispersion.grad.abs() > 0
    checks.append("learned_dispersion_initial_likelihood_and_gradient")
    common.write_json(
        OUT / "preflight.json", dict(passed=checks, count=len(checks), test_observations_used=False)
    )
    print(f"{len(checks)} preflight checks passed")


if __name__ == "__main__":
    main()
