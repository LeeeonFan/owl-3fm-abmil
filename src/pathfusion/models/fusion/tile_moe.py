"""Tile-level mixture of experts over foundation models.

Each tile's per-FM representations h_{f,i} (after per-FM adapters to a common
width) are mixed with tile-specific weights from a router:

    g_i = softmax( router([h_{1,i}; ...; h_{F,i}]) / temperature )
    u_i = sum_f g_{f,i} h_{f,i}
    z   = Aggregator(u_1..N)

The routing weights g_{f,i} form one map per FM showing where the model relies
on which encoder. A balance penalty (KL of the mean routing to uniform) keeps
the router from collapsing onto one encoder, and during training a whole FM is
dropped for a slide with probability ``fm_dropout`` (modality dropout).
"""

from __future__ import annotations

from typing import Any, Dict, Mapping

import torch
from torch import nn

from pathfusion.models.base import FusionOutput
from pathfusion.models.fusion.concat import aggregator_branches, build_branch
from pathfusion.registry import register


@register("fusion", "tile_moe")
class TileMoEFusion(nn.Module):
    def __init__(
        self,
        fm_dims: Mapping[str, int],
        adapter: Mapping[str, Any],
        aggregator: Mapping[str, Any],
        router_hidden: int = 64,
        temperature: float = 1.0,
        balance_weight: float = 0.01,
        fm_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.fms = list(fm_dims)
        self.adapters = nn.ModuleDict({fm: build_branch("adapter", adapter, in_dim=d) for fm, d in fm_dims.items()})
        dims = {self.adapters[fm].out_dim for fm in self.fms}
        if len(dims) != 1:
            raise ValueError("tile_moe needs adapters with a common output width")
        d = dims.pop()
        n = len(self.fms)
        self.router = nn.Sequential(nn.Linear(n * d, router_hidden), nn.GELU(), nn.Linear(router_hidden, n))
        self.aggregator = build_branch("aggregator", aggregator, in_dim=d)
        self.temperature, self.balance_weight, self.fm_dropout = temperature, balance_weight, fm_dropout
        self.out_dim = self.aggregator.out_dim

    def forward(self, feats: Dict[str, torch.Tensor]) -> FusionOutput:
        h = {fm: self.adapters[fm](feats[fm]) for fm in self.fms}
        stacked = torch.stack([h[fm] for fm in self.fms], dim=1)          # (N, F, d)
        logits = self.router(stacked.flatten(1)) / self.temperature        # (N, F)
        if self.training and self.fm_dropout > 0 and len(self.fms) > 1:
            if torch.rand(()) < self.fm_dropout:
                drop = int(torch.randint(len(self.fms), ()))
                mask = torch.zeros_like(logits)
                mask[:, drop] = float("-inf")
                logits = logits + mask
        g = torch.softmax(logits.float(), dim=-1).to(stacked.dtype)        # (N, F)
        u = (g.unsqueeze(-1) * stacked).sum(dim=1)                         # (N, d)
        out = self.aggregator(u)

        mean_g = g.float().mean(dim=0)                                     # (F,)
        balance = (mean_g * torch.log(mean_g.clamp_min(1e-8) * len(self.fms))).sum()  # KL(mean_g || uniform)
        aux = self.balance_weight * balance
        if out.aux_loss is not None:
            aux = aux + out.aux_loss
        attn = out.tile_scores
        # slide-level FM weights: routing weights averaged with the tile attention
        fm_weights = (attn.unsqueeze(-1).float() * g.float()).sum(0) if attn is not None else mean_g
        fm_emb = ({fm: (attn.unsqueeze(-1) * h[fm]).sum(0) for fm in self.fms} if attn is not None
                  else {fm: h[fm].mean(0) for fm in self.fms})
        return FusionOutput(
            embedding=out.embedding,
            tile_scores={"all": attn} if attn is not None else {},
            routing={fm: g[:, k] for k, fm in enumerate(self.fms)},
            fm_weights=fm_weights, fm_embeddings=fm_emb, branch_inputs=h, aux_loss=aux,
            branch_outputs=aggregator_branches(out, "all"),
        )

