"""Slide-level token fusion: per-FM slide tokens interact in a small
transformer; a learned query then reads out the fused embedding with
attention weights over FMs (interpretable slide-level FM weights).

    z_f = Agg_f(A_f(x_f))                         one token per FM
    T   = TransformerEncoder([z_f + e_f]_f)       e_f: learned FM-type embedding
    z, w = Attention(query q, keys/values T)      w: weight per FM
"""

from __future__ import annotations

from typing import Any, Dict, Mapping

import torch
from torch import nn

from pathfusion.models.base import FusionOutput
from pathfusion.models.fusion.concat import PerFMBranches
from pathfusion.registry import register


@register("fusion", "cross_attn")
class CrossAttnFusion(nn.Module):
    def __init__(
        self,
        fm_dims: Mapping[str, int],
        adapter: Mapping[str, Any],
        aggregator: Mapping[str, Any],
        layers: int = 1,
        heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.branches = PerFMBranches(fm_dims, adapter, aggregator)
        self.fms = self.branches.fms
        dims = {self.branches.out_dim(fm) for fm in self.fms}
        if len(dims) != 1:
            raise ValueError("cross_attn needs branches with a common output width")
        d = dims.pop()
        self.type_embed = nn.Parameter(torch.zeros(len(self.fms), d))
        nn.init.normal_(self.type_embed, std=0.02)
        layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=dropout, batch_first=True,
                                           norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers) if layers > 0 else nn.Identity()
        self.query = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.normal_(self.query, std=0.02)
        self.readout = nn.MultiheadAttention(d, 1, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d)
        self.out_dim = d

    def forward(self, feats: Dict[str, torch.Tensor]) -> FusionOutput:
        adapted, emb, scores, aux = self.branches(feats)
        tokens = torch.stack([emb[fm] for fm in self.fms]).unsqueeze(0) + self.type_embed  # (1, F, d)
        tokens = self.encoder(tokens)
        z, w = self.readout(self.query, tokens, tokens, need_weights=True)                 # (1,1,d), (1,1,F)
        return FusionOutput(embedding=self.norm(z[0, 0]), tile_scores=scores, fm_weights=w[0, 0],
                            fm_embeddings=emb, branch_inputs=adapted, aux_loss=aux,
                            branch_outputs=dict(self.branches.last_branch_outputs))
