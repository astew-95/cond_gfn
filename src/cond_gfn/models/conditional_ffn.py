"""The original parameter-matched, six-channel conditional MLP."""
import math
from torch import nn


class ConditionalMLP(nn.Module):
    def __init__(self, num_sites, hidden_width=128, second_width=128):
        super().__init__()
        self.sites = num_sites
        self.backbone = nn.Sequential(
            nn.Linear(6 * num_sites, hidden_width), nn.GELU(),
            nn.Linear(hidden_width, second_width), nn.GELU())
        self.policy = nn.Linear(second_width, 2 * num_sites)
        self.partition = nn.Linear(second_width, 1)

    def forward(self, features):
        hidden = self.backbone(features.flatten(1))
        logits = self.policy(hidden).reshape(-1, self.sites, 2)
        log_normalizer = self.partition(hidden).squeeze(-1) + self.sites * math.log(2)
        return logits, log_normalizer


def parameter_count(model):
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)

