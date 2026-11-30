"""Assemble a model from the ``model`` config section."""

from __future__ import annotations

import inspect
from typing import Any, Dict, List, Mapping, Optional

import torch
from torch import nn

from pathfusion.models.base import ModelOutput
from pathfusion.models.contrastive import FMContrastive
from pathfusion.registry import get_registry


def _mean_dicts(dicts: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    keys = set(dicts[0]) if dicts else set()
    for d in dicts[1:]:
        keys &= set(d)
    return {k: torch.stack([d[k] for d in dicts]).mean(0) for k in keys}


class FusionMILModel(nn.Module):
    """fusion (per slide) -> patient_pool (over slides) -> head.

    Optionally holds a cross-FM contrastive module; its loss is computed by the
    trainer over a group of patients (it needs other patients as negatives).
    """

    def __init__(self, fusion: nn.Module, patient_pool: nn.Module, head: nn.Module, fms: List[str],
                 contrastive: Optional[FMContrastive] = None) -> None:
        super().__init__()
        self.fms = fms
        self.fusion, self.patient_pool, self.head = fusion, patient_pool, head
        self.contrastive = contrastive

    def forward(self, slides: List[Dict[str, torch.Tensor]]) -> ModelOutput:
        slide_outputs = [self.fusion({fm: s[fm] for fm in self.fms}) for s in slides]
        z = self.patient_pool(torch.stack([o.embedding for o in slide_outputs]))
        aux = [o.aux_loss for o in slide_outputs if o.aux_loss is not None]
        return ModelOutput(
            outputs=self.head(z), slide_outputs=slide_outputs,
            aux_loss=torch.stack(aux).mean() if aux else None,
            fm_embeddings=_mean_dicts([o.fm_embeddings for o in slide_outputs]),
            branch_outputs=_mean_dicts([o.branch_outputs for o in slide_outputs]),
        )


def build_model(model_cfg: Mapping[str, Any], fm_dims: Mapping[str, int], output_dim: int) -> FusionMILModel:
    cfg = dict(model_cfg)
    fms = list(cfg["fms"])
    fusion_cfg = dict(cfg["fusion"])
    fusion_cls = get_registry("fusion").get(fusion_cfg.pop("name"))
    if "output_dim" in inspect.signature(fusion_cls.__init__).parameters:
        fusion_cfg["output_dim"] = output_dim
    fusion = fusion_cls(fm_dims={fm: fm_dims[fm] for fm in fms}, adapter=cfg["adapter"],
                        aggregator=cfg["aggregator"], **fusion_cfg)
    pool_cfg = dict(cfg["patient_pool"])
    pool = get_registry("patient_pool").build(pool_cfg.pop("name"), in_dim=fusion.out_dim, **pool_cfg)
    head_cfg = dict(cfg["head"])
    head = get_registry("head").build(head_cfg.pop("name"), in_dim=pool.out_dim, output_dim=output_dim, **head_cfg)

    contrastive = None
    ccfg = dict(cfg.get("contrastive") or {})
    if ccfg.get("enabled") and len(fms) > 1:
        was_training = fusion.training
        fusion.eval()
        with torch.no_grad():
            probe = fusion({fm: torch.zeros(2, fm_dims[fm]) for fm in fms})
        fusion.train(was_training)
        if not probe.fm_embeddings:
            raise ValueError(f"fusion '{cfg['fusion']['name']}' has no per-FM embeddings for contrastive alignment")
        contrastive = FMContrastive({fm: int(e.shape[-1]) for fm, e in probe.fm_embeddings.items()},
                                    dim=int(ccfg.get("dim", 128)), temperature=float(ccfg.get("temperature", 0.1)))
    return FusionMILModel(fusion, pool, head, fms, contrastive)
