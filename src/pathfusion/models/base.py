"""Shared output types of model components."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import torch


@dataclass
class AggregatorOutput:
    embedding: torch.Tensor                     # (d_out,)
    tile_scores: Optional[torch.Tensor] = None  # (N,) e.g. attention weights
    aux_loss: Optional[torch.Tensor] = None
    branch_outputs: Optional[torch.Tensor] = None  # (K, out_dim) auxiliary per-branch predictions (ACMIL)


@dataclass
class FusionOutput:
    embedding: torch.Tensor                                     # (d_out,) slide embedding (or prediction for late fusion)
    tile_scores: Dict[str, torch.Tensor] = field(default_factory=dict)    # attention per encoder (or "all"), (N,)
    routing: Dict[str, torch.Tensor] = field(default_factory=dict)        # per-tile FM weights (tile_moe), (N,)
    fm_weights: Optional[torch.Tensor] = None                   # (n_fm,) slide-level FM weights, if any
    fm_embeddings: Dict[str, torch.Tensor] = field(default_factory=dict)  # per-FM slide embedding (contrastive)
    branch_outputs: Dict[str, torch.Tensor] = field(default_factory=dict)  # per-FM predictions (late fusion)
    branch_inputs: Dict[str, torch.Tensor] = field(default_factory=dict)   # adapted tiles per FM
    aux_loss: Optional[torch.Tensor] = None                     # already weighted by the component


@dataclass
class ModelOutput:
    outputs: torch.Tensor                    # (output_dim,) head output for one patient
    slide_outputs: list                      # FusionOutput per slide
    aux_loss: Optional[torch.Tensor] = None
    fm_embeddings: Dict[str, torch.Tensor] = field(default_factory=dict)   # patient-level, mean over slides
    branch_outputs: Dict[str, torch.Tensor] = field(default_factory=dict)  # patient-level, mean over slides
