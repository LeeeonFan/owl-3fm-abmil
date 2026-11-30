"""Gradient x input attributions on tile features (Grad-CAM style, per tile).

For tile i of encoder f with input feature x_{f,i}, the attribution is
    a_{f,i} = < d target / d x_{f,i} , x_{f,i} >
i.e. the first-order contribution of that tile's features to the explained
scalar. It is signed (positive = pushes the target up, e.g. higher risk) and
sums over encoders to a per-tile total.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
from torch import nn


@dataclass
class TileAttribution:
    """Attributions for one slide."""

    per_fm: Dict[str, np.ndarray]                      # encoder -> (N,) signed
    attention: Dict[str, np.ndarray] = field(default_factory=dict)  # encoder -> (N,) if available
    target: float = 0.0                                # value of the explained scalar

    @property
    def total(self) -> np.ndarray:
        return np.sum(np.stack(list(self.per_fm.values())), axis=0)

    def fm_share(self) -> Dict[str, float]:
        """Share of absolute attribution mass carried by each encoder."""
        mass = {fm: float(np.abs(a).sum()) for fm, a in self.per_fm.items()}
        total = sum(mass.values()) or 1.0
        return {fm: m / total for fm, m in mass.items()}


def grad_x_input(
    model: nn.Module,
    slides: List[Dict[str, torch.Tensor]],
    target_fn: Callable[[torch.Tensor], torch.Tensor],
    fms: Optional[List[str]] = None,
) -> List[TileAttribution]:
    """Attributions for every slide of one patient.

    ``slides`` holds float tensors on the model's device; ``target_fn`` maps the
    model's head output to the scalar to explain (Task.attribution_target).
    The model is put in eval mode; its parameters are not modified.
    """
    model.eval()
    fms = fms or list(slides[0])
    inputs = [{fm: s[fm].detach().float().clone().requires_grad_(True) for fm in fms} for s in slides]
    out = model(inputs)
    target = target_fn(out.outputs)
    grads = torch.autograd.grad(target, [s[fm] for s in inputs for fm in fms], allow_unused=True)

    results, k = [], 0
    for s_in, s_out in zip(inputs, out.slide_outputs):
        per_fm = {}
        for fm in fms:
            g = grads[k]
            k += 1
            per_fm[fm] = (np.zeros(len(s_in[fm])) if g is None
                          else (g * s_in[fm]).sum(dim=-1).detach().cpu().numpy())
        attention = {fm: t.detach().float().cpu().numpy() for fm, t in (s_out.tile_scores or {}).items()}
        results.append(TileAttribution(per_fm=per_fm, attention=attention, target=float(target.detach())))
    return results
