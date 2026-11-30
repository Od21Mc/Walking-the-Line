"""A globally normalized, masked first projection for RW-defined supports."""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F


class MaskedLinear(nn.Module):
    """Affine projection with fixed, elementwise binary connectivity.

    ``mask`` has shape ``(walks, 4 * measurements)``. Trainable weights are
    stored densely, but zero-mask entries have zero forward contribution and
    receive zero gradients. This does not imply sparse-kernel acceleration.
    """

    def __init__(self, in_features: int, out_features: int, mask: torch.Tensor, initialize: bool = True):
        super().__init__()
        if mask.shape != (out_features, in_features):
            raise ValueError(f"Expected mask {(out_features, in_features)}, got {tuple(mask.shape)}")
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        self.register_buffer("mask", mask.float())
        if initialize:
            nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map ``(..., input_channels)`` to ``(..., walks)``."""
        return F.linear(x, self.weight * self.mask, self.bias)


class RWInEncoder(nn.Module):
    """Global LayerNorm, walk-masked projection, GELU and dropout.

    The projection has sparse *direct* connections. Global LayerNorm couples
    input coordinates, so the entire encoder is not functionally local to a
    walk's selected nodes.
    """

    def __init__(self, mask: torch.Tensor, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(mask.shape[1])
        self.rw = MaskedLinear(mask.shape[1], mask.shape[0], mask)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode ``(batch, steps, 4D)`` as ``(batch, steps, walks)``."""
        return self.drop(self.act(self.rw(self.norm(x))))
