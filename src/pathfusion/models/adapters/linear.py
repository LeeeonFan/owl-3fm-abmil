"""Per-FM tile projection: LayerNorm -> Linear -> GELU -> Dropout."""

from __future__ import annotations

import torch
from torch import nn

from pathfusion.registry import register


@register("adapter", "linear")
class LinearAdapter(nn.Module):
    def __init__(self, in_dim: int, dim: int = 256, dropout: float = 0.25) -> None:
        super().__init__()
        self.out_dim = dim
        self.net = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, dim), nn.GELU(), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
