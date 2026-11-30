"""Tile grid at a target resolution, filtered by region masks.

Coordinates are level-0 pixel positions of each tile's top-left corner. A tile
covers ``read_size`` level-0 pixels, later resized to ``tile_size`` pixels, so
its effective resolution is ``read_size * slide_mpp / tile_size``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Tuple

import numpy as np

from pathfusion.features.regions.base import RegionMask

# Keys of the tiling config that define the tiles (and hence the tiling id).
TILING_KEYS = ("target_mpp", "tile_size", "stride", "min_tissue_frac", "slide_mpp", "region")


@dataclass(frozen=True)
class GridSpec:
    slide_mpp: float
    target_mpp: float
    tile_size: int
    stride: int

    @property
    def scale(self) -> float:
        """Level-0 pixels per output pixel."""
        return self.target_mpp / self.slide_mpp

    @property
    def read_size(self) -> int:
        return int(round(self.tile_size * self.scale))

    @property
    def stride_level0(self) -> int:
        return int(round(self.stride * self.scale))

    @property
    def effective_mpp(self) -> float:
        return self.read_size * self.slide_mpp / self.tile_size


def tiling_id(tiling_cfg: Mapping[str, Any]) -> str:
    """Readable id plus a short hash of every tile-defining setting."""
    cfg = {k: tiling_cfg.get(k) for k in TILING_KEYS}
    region = cfg.get("region") or {}
    # The hash covers the region source and its non-path arguments, so moving
    # the data does not change the id while changing the mask definition does.
    region_key = {
        "source": region.get("source"),
        "args": {k: v for k, v in (region.get("args") or {}).items() if not k.endswith("_dir")},
    }
    blob = json.dumps({**cfg, "region": region_key}, sort_keys=True, default=str)
    digest = hashlib.sha256(blob.encode()).hexdigest()[:6]
    return (
        f"mpp{cfg['target_mpp']:g}_ps{cfg['tile_size']}_s{cfg['stride']}"
        f"_{region.get('source', 'none')}_t{int(round(100 * cfg['min_tissue_frac']))}_{digest}"
    )


def grid_coords(width: int, height: int, spec: GridSpec) -> np.ndarray:
    """All tile positions that fit entirely inside the slide, row-major. (N, 2) int64 [x, y]."""
    r, s = spec.read_size, spec.stride_level0
    if width < r or height < r:
        return np.zeros((0, 2), dtype=np.int64)
    xs = np.arange(0, width - r + 1, s, dtype=np.int64)
    ys = np.arange(0, height - r + 1, s, dtype=np.int64)
    gx, gy = np.meshgrid(xs, ys)
    return np.stack([gx.ravel(), gy.ravel()], axis=1)


def box_fractions(mask: np.ndarray, coords: np.ndarray, read_size: int, downsample: Tuple[float, float]) -> np.ndarray:
    """Fraction of True pixels of ``mask`` inside each tile footprint.

    Uses a summed-area table, so the cost is independent of the number of tiles.
    Tile boxes are mapped to mask pixels by rounding their edges.
    """
    if len(coords) == 0:
        return np.zeros(0, dtype=np.float32)
    h, w = mask.shape
    sat = np.zeros((h + 1, w + 1), dtype=np.int64 if mask.size >= 2**31 else np.int32)
    np.cumsum(mask, axis=0, out=sat[1:, 1:], dtype=sat.dtype)
    np.cumsum(sat[1:, 1:], axis=1, out=sat[1:, 1:])
    sx, sy = downsample
    x0 = np.clip(np.rint(coords[:, 0] / sx).astype(np.int64), 0, w)
    y0 = np.clip(np.rint(coords[:, 1] / sy).astype(np.int64), 0, h)
    x1 = np.clip(np.rint((coords[:, 0] + read_size) / sx).astype(np.int64), 0, w)
    y1 = np.clip(np.rint((coords[:, 1] + read_size) / sy).astype(np.int64), 0, h)
    inside = sat[y1, x1] - sat[y0, x1] - sat[y1, x0] + sat[y0, x0]
    area = np.maximum((x1 - x0) * (y1 - y0), 1)
    return (inside / area).astype(np.float32)


def tile_slide(
    width: int,
    height: int,
    spec: GridSpec,
    region: RegionMask,
    min_tissue_frac: float,
) -> Dict[str, np.ndarray]:
    """Tiles of one slide whose tissue fraction is at least ``min_tissue_frac``."""
    coords = grid_coords(width, height, spec)
    frac = box_fractions(region.foreground_mask(), coords, spec.read_size, region.downsample)
    keep = frac >= min_tissue_frac
    return {
        "coords": coords[keep].astype(np.int32),
        "tissue_frac": frac[keep].astype(np.float16),
        "n_grid": np.int64(len(coords)),
    }
