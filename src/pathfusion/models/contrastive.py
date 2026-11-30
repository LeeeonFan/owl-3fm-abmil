"""Cross-FM contrastive alignment (ELF-style, used here as an auxiliary loss).

For a batch of B patients, the slide embeddings of the same patient from two
different FMs are a positive pair; other patients in the batch are negatives.
Each FM has its own projection head; the loss is the symmetric InfoNCE
averaged over all FM pairs.
"""

from __future__ import annotations

from itertools import combinations
from typing import Dict, Mapping

import torch
import torch.nn.functional as F
from torch import nn


class FMContrastive(nn.Module):
    def __init__(self, fm_dims: Mapping[str, int], dim: int = 128, temperature: float = 0.1) -> None:
        super().__init__()
        self.temperature = temperature
        self.proj = nn.ModuleDict({
            fm: nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, dim)) for fm, d in fm_dims.items()})

    def forward(self, embeddings: Dict[str, torch.Tensor]) -> torch.Tensor:
        """``embeddings``: encoder -> (B, d) patient embeddings. Returns a scalar loss."""
        fms = [fm for fm in self.proj if fm in embeddings]
        if len(fms) < 2 or embeddings[fms[0]].shape[0] < 2:
            return next(iter(embeddings.values())).sum() * 0.0
        z = {fm: F.normalize(self.proj[fm](embeddings[fm].float()), dim=-1) for fm in fms}
        target = torch.arange(z[fms[0]].shape[0], device=z[fms[0]].device)
        losses = []
        for a, b in combinations(fms, 2):
            logits = z[a] @ z[b].T / self.temperature
            losses.append(0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)))
        return torch.stack(losses).mean()
