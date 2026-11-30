"""Identity adapter: tile features go to the aggregator unchanged.

No projection, no normalisation, no parameters. With the mean aggregator and
the Cox head this gives the linear-probe baseline: mean of the frozen FM tile
features -> one linear layer (d + 1 trainable parameters per FM).
Fusions that need a common width across FMs (tile_moe, cross_attn) cannot use it.
"""

from __future__ import annotations

import torch
from torch import nn

from pathfusion.registry import register


@register("adapter", "identity")
class IdentityAdapter(nn.Module):
    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.out_dim = in_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x
