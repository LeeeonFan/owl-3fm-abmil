"""Attention-based MIL (Ilse et al., ICML 2018), gated variant, and mean pooling."""

from __future__ import annotations

import torch
from torch import nn

from pathfusion.models.base import AggregatorOutput
from pathfusion.registry import register


@register("aggregator", "mean")
class MeanPool(nn.Module):
    """Non-learned lower bound: average of tile embeddings."""

    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.out_dim = in_dim

    def forward(self, h: torch.Tensor) -> AggregatorOutput:
        n = h.shape[0]
        return AggregatorOutput(embedding=h.mean(dim=0), tile_scores=h.new_full((n,), 1.0 / n))


@register("aggregator", "gated_abmil")
class GatedABMIL(nn.Module):
    """a_i = softmax_i( w^T (tanh(V h_i) * sigmoid(U h_i)) ),  z = sum_i a_i h_i."""

    def __init__(self, in_dim: int, hidden: int = 128, dropout: float = 0.25, entropy_weight: float = 0.0) -> None:
        """``entropy_weight`` > 0 adds AEM (Zhang et al., MICCAI 2025; github.com/dazhangyu123/AEM):
        loss += entropy_weight * sum_i a_i log a_i, i.e. maximizes attention entropy."""
        super().__init__()
        self.out_dim = in_dim
        self.entropy_weight = entropy_weight
        self.attn_v = nn.Sequential(nn.Linear(in_dim, hidden), nn.Tanh(), nn.Dropout(dropout))
        self.attn_u = nn.Sequential(nn.Linear(in_dim, hidden), nn.Sigmoid(), nn.Dropout(dropout))
        self.attn_w = nn.Linear(hidden, 1)

    def forward(self, h: torch.Tensor) -> AggregatorOutput:
        logits = self.attn_w(self.attn_v(h) * self.attn_u(h)).squeeze(-1).float()  # (N,)
        attn = torch.softmax(logits, dim=0)
        aux = None
        if self.entropy_weight > 0:
            aux = self.entropy_weight * (attn * torch.log_softmax(logits, dim=0)).sum()
        attn = attn.to(h.dtype)
        return AggregatorOutput(embedding=attn @ h, tile_scores=attn, aux_loss=aux)
