"""Cox head: one log-hazard (risk) per patient."""

from __future__ import annotations

import torch
from torch import nn

from pathfusion.registry import register


@register("head", "cox")
class CoxHead(nn.Module):
    def __init__(self, in_dim: int, output_dim: int = 1, dropout: float = 0.0) -> None:
        super().__init__()
        if output_dim != 1:
            raise ValueError("cox head produces exactly one output")
        self.net = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_dim, 1))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)
