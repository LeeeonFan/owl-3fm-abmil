"""Early (tile-level) fusion: concatenate each tile's features from all FMs,
then one adapter and one aggregator. Every FM is LayerNorm-ed first so that
no encoder dominates the concatenation through its feature scale."""

from __future__ import annotations

from typing import Any, Dict, Mapping

import torch
from torch import nn

from pathfusion.models.base import FusionOutput
from pathfusion.models.fusion.concat import aggregator_branches, build_branch
from pathfusion.registry import register


@register("fusion", "early_concat")
class EarlyConcatFusion(nn.Module):
    def __init__(self, fm_dims: Mapping[str, int], adapter: Mapping[str, Any], aggregator: Mapping[str, Any]) -> None:
        super().__init__()
        self.fms = list(fm_dims)
        self.norms = nn.ModuleDict({fm: nn.LayerNorm(d) for fm, d in fm_dims.items()})
        self.adapter = build_branch("adapter", adapter, in_dim=sum(fm_dims.values()))
        self.aggregator = build_branch("aggregator", aggregator, in_dim=self.adapter.out_dim)
        self.out_dim = self.aggregator.out_dim

    def forward(self, feats: Dict[str, torch.Tensor]) -> FusionOutput:
        x = torch.cat([self.norms[fm](feats[fm]) for fm in self.fms], dim=-1)
        h = self.adapter(x)
        out = self.aggregator(h)
        scores = {"all": out.tile_scores} if out.tile_scores is not None else {}
        return FusionOutput(embedding=out.embedding, tile_scores=scores, branch_inputs={"all": h},
                            aux_loss=out.aux_loss, branch_outputs=aggregator_branches(out, "all"))
