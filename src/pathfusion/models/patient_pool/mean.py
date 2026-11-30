"""Slide -> patient pooling."""

from __future__ import annotations

import torch
from torch import nn

from pathfusion.registry import register


@register("patient_pool", "mean")
class MeanPatientPool(nn.Module):
    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.out_dim = in_dim

    def forward(self, slide_embeddings: torch.Tensor) -> torch.Tensor:  # (S, d) -> (d,)
        return slide_embeddings.mean(dim=0)
