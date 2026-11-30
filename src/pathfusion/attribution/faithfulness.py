"""Deletion test: remove the most-attributed tiles and compare with random removal.

Mirrors perturbation-based faithfulness evaluation: if an attribution is
faithful, removing the tiles it ranks highest changes the prediction more
than removing the same number of random tiles.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Sequence

import numpy as np
import torch
from torch import nn

from pathfusion.seeding import rng


@torch.inference_mode()
def _predict(model: nn.Module, slides: List[Dict[str, torch.Tensor]], target_fn) -> float:
    return float(target_fn(model(slides).outputs))


def deletion_test(
    model: nn.Module,
    slide: Dict[str, torch.Tensor],
    scores: np.ndarray,
    target_fn: Callable[[torch.Tensor], torch.Tensor],
    fractions: Sequence[float] = (0.05, 0.1, 0.2, 0.5),
    n_random: int = 5,
    seed: int = 0,
    key: str = "",
) -> Dict[str, float]:
    """Target change after deleting the top-``f`` tiles by ``scores`` vs random tiles.

    ``scores``: ranking score per tile (e.g. attribution toward higher risk).
    Returns base value, and for every fraction: delta_top, delta_random (mean),
    and gap = delta_random - delta_top (positive when the attribution identifies
    tiles that support the prediction better than chance).
    """
    model.eval()
    n = len(scores)
    base = _predict(model, [slide], target_fn)
    order = np.argsort(-np.asarray(scores), kind="stable")
    out: Dict[str, float] = {"base": base}
    for f in fractions:
        k = max(1, int(round(f * n)))
        if k >= n:
            continue
        keep_top = torch.as_tensor(np.sort(order[k:]))
        top = _predict(model, [{fm: x[keep_top] for fm, x in slide.items()}], target_fn) - base
        rand = []
        for r in range(n_random):
            drop = rng(seed, "deletion", key, f, r).choice(n, size=k, replace=False)
            keep = torch.as_tensor(np.setdiff1d(np.arange(n), drop))
            rand.append(_predict(model, [{fm: x[keep] for fm, x in slide.items()}], target_fn) - base)
        out[f"delta_top@{f:g}"] = top
        out[f"delta_random@{f:g}"] = float(np.mean(rand))
        out[f"gap@{f:g}"] = float(np.mean(rand) - top)
    return out
