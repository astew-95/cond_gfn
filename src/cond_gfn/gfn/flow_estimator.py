"""Read the normalizer at the empty state, as in the original implementation."""
import torch


def log_normalizer(policy, fields, couplings):
    empty = torch.zeros_like(fields)
    _, estimate = policy(fields, couplings, empty, empty)
    return estimate


def state_log_flow(policy, state, condition):
    # TODO: Add a separate state-flow head before enabling detailed balance.
    raise NotImplementedError("Intermediate state flows are not implemented.")
