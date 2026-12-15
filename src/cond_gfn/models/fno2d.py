"""2D FNO with the same flattened input/output interface as the existing FNO.

Use the config tag ``fno2d`` and the existing seven-channel grid-size encoder.
Inputs: [batch, in_channels, L**2]. Outputs: logits [batch, L**2, 2], log Z [batch].
The existing input channels are preserved, including their positional encoding.
Only the internal spatial operations change from 1D to 2D; no padding is used.
"""

import math
import torch
from torch import nn
from torch.nn import functional as functional
from cond_gfn.models.heads import partition_head


class SpectralConv2d(nn.Module):
    """Mix channels at retained 2D Fourier modes, safely clipping modes on small grids."""
    def __init__(self, width, modes=4):
        super().__init__()
        self.modes_x, self.modes_y = (modes, modes) if isinstance(modes, int) else modes
        if self.modes_x < 1 or self.modes_y < 1:
            raise ValueError("Fourier mode counts must be positive.")
        scale = 0.2 / math.sqrt(width)
        self.weight_positive = nn.Parameter(torch.randn(width, width, self.modes_x, self.modes_y, 2) * scale)
        self.weight_negative = nn.Parameter(torch.randn(width, width, self.modes_x, self.modes_y, 2) * scale)

    def forward(self, features):
        height, width = features.shape[-2:]
        spectrum = torch.fft.rfft2(features, dim=(-2, -1), norm="ortho")
        output = torch.zeros_like(spectrum)
        modes_y = min(self.modes_y, spectrum.shape[-1])

        # The height axis retains both signs; split it without overlapping rows.
        # On a 3x3 grid these counts are 2 and 1, rather than two overlapping blocks.
        positive_count = min(self.modes_x, (height + 1) // 2)
        negative_count = min(self.modes_x, height // 2)
        positive_weights = torch.view_as_complex(self.weight_positive.contiguous())
        negative_weights = torch.view_as_complex(self.weight_negative.contiguous())

        if positive_count:
            selected = spectrum[:, :, :positive_count, :modes_y]
            weights = positive_weights[:, :, :positive_count, :modes_y]
            output[:, :, :positive_count, :modes_y] = torch.einsum("bixy,ioxy->boxy", selected, weights)

        if negative_count:
            selected = spectrum[:, :, -negative_count:, :modes_y]
            weights = negative_weights[:, :, :negative_count, :modes_y]
            output[:, :, -negative_count:, :modes_y] = torch.einsum("bixy,ioxy->boxy", selected, weights)

        return torch.fft.irfft2(output, s=(height, width), dim=(-2, -1), norm="ortho")


class FNO2D(nn.Module):
    """Reshape flattened square lattices, apply 2D layers, and flatten action logits."""
    def __init__(self, width=24, modes=4, layers=2, in_channels=7, log_z_per_site=True):
        super().__init__()
        self.log_z_per_site = log_z_per_site
        self.lift = nn.Conv2d(in_channels, width, 1)
        self.spectral = nn.ModuleList([SpectralConv2d(width, modes) for _ in range(layers)])
        self.local = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(layers)])
        self.policy = nn.Sequential(nn.Conv2d(width, width, 1), nn.GELU(), nn.Conv2d(width, 2, 1))
        self.partition = partition_head(width)

    def forward(self, features):
        batch_size, channels, num_sites = features.shape
        grid_size = math.isqrt(num_sites)
        if grid_size ** 2 != num_sites:
            raise ValueError("FNO2D expects a square lattice flattened in row-major order.")

        grid = features.reshape(batch_size, channels, grid_size, grid_size)
        hidden = self.lift(grid)
        for spectral, local in zip(self.spectral, self.local):
            hidden = functional.gelu(spectral(hidden) + local(hidden))

        # [B, 2, L, L] -> [B, L**2, 2], preserving the physical row-major order.
        logits = self.policy(hidden).flatten(2).transpose(1, 2)
        correction = self.partition(hidden.mean(dim=(-2, -1))).squeeze(-1)
        log_z = num_sites * (math.log(2) + correction) if self.log_z_per_site else num_sites * math.log(2) + correction
        return logits, log_z
