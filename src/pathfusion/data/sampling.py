"""Tile subsets: deterministic evaluation budget and seeded training samples."""

from __future__ import annotations

import numpy as np

from pathfusion.seeding import rng


def budget_indices(coords: np.ndarray, budget: int | None) -> np.ndarray:
    """Spatially uniform, deterministic subset of at most ``budget`` tiles.

    Tiles are ordered in raster order (y, then x) and picked at evenly spaced
    positions, so coverage of the tissue stays even. No randomness involved.
    Returns sorted indices into ``coords``.
    """
    n = len(coords)
    if budget is None or n <= budget:
        return np.arange(n, dtype=np.int64)
    order = np.lexsort((coords[:, 0], coords[:, 1]))
    picks = np.unique(np.linspace(0, n - 1, budget).round().astype(np.int64))
    return np.sort(order[picks])


def epoch_sample(n: int, k: int | None, seed: int, epoch: int, patient_id: str) -> np.ndarray:
    """Seeded random subset of ``k`` out of ``n`` rows for one patient and epoch."""
    if k is None or n <= k:
        return np.arange(n, dtype=np.int64)
    return np.sort(rng(seed, "train_tiles", epoch, patient_id).choice(n, size=k, replace=False))
