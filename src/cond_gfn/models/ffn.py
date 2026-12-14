"""
Unconditional GFlowNet backbone for traditional GFlowNet Comparison -  partial spins and mask only.
"""
import math
import torch
from torch import nn

class FFN(nn.Module):
    def __init__(self, num_sites, hidden_width=128, second_width=128):
        super().__init__()
        self.sites = num_sites
        self.backbone = nn.Sequential(nn.Linear(2 * num_sites, hidden_width), nn.GELU(), nn.Linear(hidden_width, second_width), nn.GELU())
        self.policy = nn.Linear(second_width, 2 * num_sites)
        self.log_z = nn.Parameter(torch.tensor(num_sites * math.log(2)))

    def forward(self, features):
        # Encoder channels 2 and 3 are partial spins and known mask.
        # Ignore fields, couplings, and position channels.
        hidden = self.backbone(features[:, 2:4, :].flatten(1))
        logits = self.policy(hidden).reshape(-1, self.sites, 2)
        return logits, self.log_z.expand(features.shape[0])