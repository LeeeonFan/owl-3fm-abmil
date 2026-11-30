"""Paint per-tile values onto a slide-aligned grid and write map TIFFs."""

from __future__ import annotations

import os
from typing import Optional, Tuple

import numpy as np


def paint_tiles(
    values: np.ndarray,
    coords: np.ndarray,
    read_size: int,
    out_shape: Tuple[int, int],
    downsample: Tuple[float, float],
    fill: float = np.nan,
) -> np.ndarray:
    """(H, W) float map at ``downsample`` x level 0; overlapping tiles are averaged.

    Pixels not covered by any tile get ``fill`` (NaN by default).
    """
    h, w = out_shape
    acc = np.zeros((h, w), dtype=np.float64)
    cnt = np.zeros((h, w), dtype=np.int32)
    sx, sy = downsample
    for v, (x, y) in zip(np.asarray(values, dtype=np.float64), np.asarray(coords)):
        x0, y0 = int(np.floor(x / sx)), int(np.floor(y / sy))
        x1, y1 = int(np.ceil((x + read_size) / sx)), int(np.ceil((y + read_size) / sy))
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
        if x1 > x0 and y1 > y0:
            acc[y0:y1, x0:x1] += v
            cnt[y0:y1, x0:x1] += 1
    out = np.full((h, w), fill, dtype=np.float64)
    covered = cnt > 0
    out[covered] = acc[covered] / cnt[covered]
    return out


def to_uint8(heat: np.ndarray, mode: str = "positive", clip_percentile: float = 99.0) -> np.ndarray:
    """Map a float heatmap to uint8.

    positive: max(v, 0) scaled to 1..255 (risk-increasing evidence), 0 = no tile
    absolute: |v| scaled to 1..255
    signed:   v scaled to 1..255 with 128 = 0, 0 = no tile
    """
    v = np.asarray(heat, dtype=np.float64)
    covered = np.isfinite(v)
    out = np.zeros(v.shape, dtype=np.uint8)
    if not covered.any():
        return out
    vals = v[covered]
    if mode == "positive":
        vals = np.clip(vals, 0, None)
    elif mode == "absolute":
        vals = np.abs(vals)
    elif mode != "signed":
        raise ValueError(f"unknown mode {mode}")
    if mode == "signed":
        scale = np.percentile(np.abs(vals), clip_percentile) or 1.0
        scaled = 128 + 127 * np.clip(vals / scale, -1, 1)
        out[covered] = np.clip(np.rint(scaled), 1, 255).astype(np.uint8)
    else:
        scale = np.percentile(vals, clip_percentile) or 1.0
        out[covered] = np.clip(np.rint(1 + 254 * np.clip(vals / scale, 0, 1)), 1, 255).astype(np.uint8)
    return out


def write_pyramid_tiff(
    path: str | os.PathLike,
    image: np.ndarray,
    mpp: float,
    levels: Optional[int] = None,
    tile: int = 256,
) -> None:
    """Tiled multi-resolution TIFF (2x per level) with resolution tags in microns."""
    import tifffile

    image = np.asarray(image)
    if levels is None:
        levels = 1
        while max(image.shape[:2]) // (2 ** levels) >= tile:
            levels += 1
    res = (1e4 / mpp, 1e4 / mpp)  # pixels per centimeter
    with tifffile.TiffWriter(path, bigtiff=image.nbytes > 2**31) as tif:
        tif.write(image, tile=(tile, tile), subifds=levels - 1, resolution=res,
                  resolutionunit="CENTIMETER", compression="zlib")
        level = image
        for i in range(1, levels):
            level = level[::2, ::2]
            tif.write(level, tile=(tile, tile), subfiletype=1,
                      resolution=(res[0] / 2 ** i, res[1] / 2 ** i), resolutionunit="CENTIMETER",
                      compression="zlib")
