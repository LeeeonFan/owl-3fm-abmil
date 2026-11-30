"""Run every encoder on every tile of a slide, reading each tile once."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np
import torch

from pathfusion.features.encoders.base import Encoder

_DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": None}
_STORE = {"fp16": np.float16, "bf16": np.float32, "fp32": np.float32}


@dataclass
class SlideTiming:
    n_tiles: int
    read_wait_s: float
    compute_s: float

    @property
    def total_s(self) -> float:
        return self.read_wait_s + self.compute_s

    @property
    def tiles_per_s(self) -> float:
        return self.n_tiles / self.total_s if self.total_s > 0 else 0.0

    @property
    def read_bound_frac(self) -> float:
        """Share of wall time spent waiting for tiles (1.0 = fully IO-bound)."""
        return self.read_wait_s / self.total_s if self.total_s > 0 else 0.0


@torch.inference_mode()
def extract_slide(
    encoders: Mapping[str, Encoder],
    batches: Iterable[Tuple[torch.Tensor, torch.Tensor]],
    n_tiles: int,
    device: torch.device,
    precision: str = "fp16",
) -> Tuple[Dict[str, np.ndarray], SlideTiming]:
    """Return {encoder: (n_tiles, D) array} in tile order, plus timing.

    ``batches`` yields (uint8 tiles, tile indices) in order, e.g. a
    non-shuffling DataLoader over a SlideTileDataset.
    """
    amp_dtype = _DTYPES[precision]
    use_amp = device.type == "cuda" and amp_dtype is not None
    outputs: Dict[str, List[torch.Tensor]] = {name: [] for name in encoders}
    seen = 0
    read_wait = compute = 0.0
    tick = time.perf_counter()
    for tiles, index in batches:
        got = time.perf_counter()
        read_wait += got - tick
        if int(index[0]) != seen:
            raise RuntimeError(f"tiles out of order: expected index {seen}, got {int(index[0])}")
        tiles = tiles.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype or torch.float32, enabled=use_amp):
            for name, encoder in encoders.items():
                outputs[name].append(encoder(tiles).float().cpu())
        seen += len(tiles)
        tick = time.perf_counter()
        compute += tick - got
    if seen != n_tiles:
        raise RuntimeError(f"expected {n_tiles} tiles, got {seen}")
    store = _STORE[precision]
    features = {}
    for name, encoder in encoders.items():
        stacked = torch.cat(outputs[name]) if outputs[name] else torch.zeros(0, encoder.embed_dim)
        if stacked.shape[1] != encoder.embed_dim:
            raise RuntimeError(f"{name}: got dim {stacked.shape[1]}, expected {encoder.embed_dim}")
        if not torch.isfinite(stacked).all():
            raise RuntimeError(f"{name}: non-finite features")
        features[name] = stacked.numpy().astype(store)
    return features, SlideTiming(n_tiles=seen, read_wait_s=read_wait, compute_s=compute)


def missing_encoders(paths: Mapping[str, "object"], overwrite: bool = False) -> List[str]:
    """Encoders whose output file for a slide does not exist yet."""
    from pathlib import Path

    return [name for name, path in paths.items() if overwrite or not Path(path).is_file()]
