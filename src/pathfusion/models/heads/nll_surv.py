"""Discrete-time survival head: one hazard logit per time bin (task survival_nll)."""

from __future__ import annotations

import torch
from torch import nn

from pathfusion.registry import register


@register("head", "nll_surv")
class NLLSurvHead(nn.Module):
    def __init__(self, in_dim: int, output_dim: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        if output_dim < 2:
            raise ValueError("nll_surv head needs output_dim = number of time bins >= 2")
        self.net = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_dim, output_dim))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)
