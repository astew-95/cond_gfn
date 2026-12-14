"""Small output heads; factories preserve the original initialization order."""
from torch import nn


def site_policy_head(width):
    """Two logits per site: index 0 assigns -1, index 1 assigns +1."""
    return nn.Sequential(nn.Conv1d(width, width, 1), nn.GELU(), nn.Conv1d(width, 2, 1))


def partition_head(width):
    """A scalar log-normalizer estimate from pooled context features."""
    return nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1))
