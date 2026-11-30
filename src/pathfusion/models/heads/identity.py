"""Identity head for fusion methods that already output predictions (late fusion)."""

from __future__ import annotations

import torch
from torch import nn

from pathfusion.registry import register


@register("head", "identity")
class IdentityHead(nn.Module):
    def __init__(self, in_dim: int, output_dim: int = 1) -> None:
        super().__init__()
        if in_dim != output_dim:
            raise ValueError(f"identity head needs in_dim == output_dim ({in_dim} != {output_dim})")

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return z
