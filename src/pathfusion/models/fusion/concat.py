"""Intermediate (slide-level) fusion: each FM has its own adapter + aggregator,
slide embeddings are concatenated. With a single FM this is the plain
single-encoder MIL model."""

from __future__ import annotations

from typing import Any, Dict, Mapping

import torch
from torch import nn

from pathfusion.models.base import FusionOutput
from pathfusion.registry import get_registry, register


def build_branch(kind: str, cfg: Mapping[str, Any], **kwargs: Any) -> nn.Module:
    cfg = dict(cfg)
    name = cfg.pop("name")
    return get_registry(kind).build(name, **kwargs, **cfg)


class PerFMBranches(nn.Module):
    """One adapter + one aggregator per FM; shared by several fusion methods."""

    def __init__(self, fm_dims: Mapping[str, int], adapter: Mapping[str, Any], aggregator: Mapping[str, Any]) -> None:
        super().__init__()
        self.fms = list(fm_dims)
        self.adapters = nn.ModuleDict({fm: build_branch("adapter", adapter, in_dim=d) for fm, d in fm_dims.items()})
        self.aggregators = nn.ModuleDict(
            {fm: build_branch("aggregator", aggregator, in_dim=self.adapters[fm].out_dim) for fm in self.fms})

    def forward(self, feats: Dict[str, torch.Tensor]):
        adapted, embeddings, scores, aux = {}, {}, {}, []
        self.last_branch_outputs = {}
        for fm in self.fms:
            h = self.adapters[fm](feats[fm])
            adapted[fm] = h
            out = self.aggregators[fm](h)
            embeddings[fm] = out.embedding
            if out.tile_scores is not None:
                scores[fm] = out.tile_scores
            if out.aux_loss is not None:
                aux.append(out.aux_loss)
            self.last_branch_outputs.update(aggregator_branches(out, fm))
        return adapted, embeddings, scores, (torch.stack(aux).sum() if aux else None)

    def out_dim(self, fm: str) -> int:
        return self.aggregators[fm].out_dim


def aggregator_branches(out, prefix: str) -> Dict[str, torch.Tensor]:
    """Auxiliary per-branch predictions of an aggregator (e.g. ACMIL), keyed for the trainer."""
    if out.branch_outputs is None:
        return {}
    return {f"{prefix}:b{k}": out.branch_outputs[k] for k in range(out.branch_outputs.shape[0])}


@register("fusion", "concat")
class ConcatFusion(nn.Module):
    def __init__(self, fm_dims: Mapping[str, int], adapter: Mapping[str, Any], aggregator: Mapping[str, Any]) -> None:
        super().__init__()
        self.branches = PerFMBranches(fm_dims, adapter, aggregator)
        self.fms = self.branches.fms
        self.out_dim = sum(self.branches.out_dim(fm) for fm in self.fms)

    def forward(self, feats: Dict[str, torch.Tensor]) -> FusionOutput:
        adapted, emb, scores, aux = self.branches(feats)
        return FusionOutput(embedding=torch.cat([emb[fm] for fm in self.fms], dim=-1), tile_scores=scores,
                            fm_embeddings=emb, branch_inputs=adapted, aux_loss=aux,
                            branch_outputs=dict(self.branches.last_branch_outputs))
