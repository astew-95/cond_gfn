"""Only the fixed-order, unique-parent backward policy is implemented."""
import torch


def undo_last_log_prob(reference):
    """log PB = log(1) = 0, one value per trajectory or transition."""
    return torch.zeros_like(reference)
