"""Late (prediction-level) fusion: each FM is a full MIL model with its own
prediction head; predictions are combined.

    late_mean:     y = mean_f y_f
    late_learned:  y = sum_f a_f y_f,  a = softmax(alpha)   (global, learned)

The fused prediction is returned as the "embedding" and passed through an
identity head. Per-FM predictions are exposed as branch outputs so the
trainer can supervise every branch (train.branch_loss_weight).
"""

from __future__ import annotations

from typing import Any, Dict, Mapping

import torch
from torch import nn

from pathfusion.models.base import FusionOutput
from pathfusion.models.fusion.concat import PerFMBranches
from pathfusion.registry import register


class _LateFusion(nn.Module):
    learned = False

    def __init__(self, fm_dims: Mapping[str, int], adapter: Mapping[str, Any], aggregator: Mapping[str, Any],
                 output_dim: int = 1) -> None:
        super().__init__()
        self.branches = PerFMBranches(fm_dims, adapter, aggregator)
        self.fms = self.branches.fms
        self.heads = nn.ModuleDict({fm: nn.Linear(self.branches.out_dim(fm), output_dim) for fm in self.fms})
        self.alpha = nn.Parameter(torch.zeros(len(self.fms)), requires_grad=self.learned)
        self.out_dim = output_dim

    def forward(self, feats: Dict[str, torch.Tensor]) -> FusionOutput:
        adapted, emb, scores, aux = self.branches(feats)
        preds = {fm: self.heads[fm](emb[fm]) for fm in self.fms}
        w = torch.softmax(self.alpha, dim=0)
        fused = (torch.stack([preds[fm] for fm in self.fms]) * w.unsqueeze(-1)).sum(0)
        return FusionOutput(embedding=fused, tile_scores=scores, fm_weights=w, fm_embeddings=emb,
                            branch_outputs={**preds, **self.branches.last_branch_outputs},
                            branch_inputs=adapted, aux_loss=aux)


@register("fusion", "late_mean")
class LateMeanFusion(_LateFusion):
    learned = False


@register("fusion", "late_learned")
class LateLearnedFusion(_LateFusion):
    learned = True
