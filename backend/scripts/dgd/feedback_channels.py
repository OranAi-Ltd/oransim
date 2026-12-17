"""Feedback-state transition variants."""

from dataclasses import replace

import torch
from main_experiments import common


def channel_transition(mode):
    def transition(self, state, batch, output, patterns=None):
        result = common.DifferentiableMarket.transition(self, state, batch, output, patterns)
        changes = {}
        if mode in ("remove_arrival_error_state", "remove_both"):
            changes.update(
                common=torch.zeros_like(result.common), supply=torch.zeros_like(result.supply)
            )
        if mode in ("remove_response_state", "remove_both"):
            changes.update(
                **{
                    name: torch.zeros_like(getattr(result, name))
                    for name in ("shift", "fatigue", "memory")
                }
            )
        return replace(result, **changes)

    return transition
