"""Bounded-memory mark enumeration for already-fitted DeepAR scorers.

Only joint-mark forward calls under no_grad with a large replica-cell batch
use the replacement. Training and small calls invoke the original bound
forward. The full mark linear projection, LSTM, NB outputs and downstream
sample reduction are unchanged; only independent pattern calculations are
split into contiguous replica-cell chunks. No random operation is added.
"""

from contextlib import contextmanager
from types import MethodType

import torch
from torch.nn import functional


def _large_forward(model, x, previous, state, origin_scale, chunk_cells):
    copies = x.shape[1] // len(model.scale)
    mode = getattr(model, "scale_mode", None)
    if mode == "window":
        if origin_scale is None:
            raise ValueError("causal conditioning scale is required")
        scale = origin_scale
        lag_input = previous / scale
    else:
        scale = model.scale.repeat(copies)
        lag_input = previous.log1p() if mode == "log1p" else previous / scale
    ids = model.identity.repeat(copies, 1).expand(len(x), -1, -1)
    inputs = torch.cat(((x - model.center) / model.spread, ids, lag_input[..., None]), -1)
    hidden, state = model.lstm(inputs, state)
    raw = model.count(hidden)
    mu = (functional.softplus(raw[..., 0]) + 1e-8) * scale
    alpha = (functional.softplus(raw[..., 1]) + 1e-8) / scale.sqrt()
    distribution = torch.distributions.NegativeBinomial(
        total_count=1 / alpha, logits=(mu * alpha).log()
    )

    # Compute the projection once over the original shape: chunking this GEMM
    # could choose another kernel and change floating-point results.
    base = model.mark(hidden)
    dependency = model.outcomes @ torch.tril(model.dependencies, -1).T
    flattened = base.reshape(-1, base.shape[-1])
    logq = base.new_empty((len(flattened), len(model.outcomes)))
    for start in range(0, len(flattened), chunk_cells):
        logits = flattened[start : start + chunk_cells, None, :] + dependency
        logq[start : start + chunk_cells] = (
            model.outcomes * logits - functional.softplus(logits)
        ).sum(-1)
    return distribution, logq.reshape(*base.shape[:-1], len(model.outcomes)), state


def enable_chunked_scoring(model, chunk_cells=1024, minimum_cells=4096):
    """Install a forward wrapper on one scoring instance; no state_dict change.

    Supports original evaluate_population_deepar.DeepAR and ScaledDeepAR with
    scale_mode window/log1p. Call after checkpoint loading. No factory or module
    global is modified; the caller owns this model instance.
    """
    if not isinstance(chunk_cells, int) or chunk_cells < 1:
        raise ValueError("positive integer chunk size required")
    if not isinstance(minimum_cells, int) or minimum_cells < 1:
        raise ValueError("positive integer large-batch threshold required")
    if getattr(model, "scale_mode", None) not in (None, "window", "log1p"):
        raise ValueError("unsupported DeepAR scale mode")
    original = model.forward

    def forward(this, x, previous, state=None, **kwargs):
        if torch.is_grad_enabled() or not this.joint or x.shape[0] * x.shape[1] < minimum_cells:
            return original(x, previous, state, **kwargs)
        unexpected = set(kwargs) - {"origin_scale"}
        if unexpected or ("origin_scale" in kwargs and not hasattr(this, "scale_mode")):
            return original(x, previous, state, **kwargs)
        return _large_forward(this, x, previous, state, kwargs.get("origin_scale"), chunk_cells)

    model.forward = MethodType(forward, model)
    return model


@contextmanager
def chunked_scoring():
    """Wrap new scoring instances without changing frozen training modules."""
    import evaluate_population_deepar as ar

    original_init = ar.DeepAR.__init__

    def initialize(model, *args, **kwargs):
        original_init(model, *args, **kwargs)
        enable_chunked_scoring(model)

    ar.DeepAR.__init__ = initialize
    try:
        yield
    finally:
        ar.DeepAR.__init__ = original_init
