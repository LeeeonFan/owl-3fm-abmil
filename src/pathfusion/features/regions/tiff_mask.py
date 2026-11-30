"""Per-slide mask stored as a (possibly pyramidal) TIFF next to the dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np

from pathfusion.data.manifest import SlideRecord
from pathfusion.features.regions.base import RegionMask, RegionSource
from pathfusion.registry import register


class RegionError(RuntimeError):
    pass


@register("region", "tiff_mask")
class TiffMaskSource(RegionSource):
    """Mask file ``<mask_dir>/<slide image stem><mask_suffix>``.

    The highest-resolution level is read. Its downsample relative to the slide
    is derived from the shapes and must be consistent in x and y.
    """

    tag = "tiffmask"

    def __init__(
        self,
        mask_dir: str,
        mask_suffix: str = ".tif",
        foreground: Optional[Sequence[int]] = None,
        max_aspect_mismatch: float = 0.01,
    ) -> None:
        self.mask_dir = Path(mask_dir)
        self.mask_suffix = mask_suffix
        self.foreground = list(foreground or [])
        self.max_aspect_mismatch = max_aspect_mismatch

    def path_for(self, slide: SlideRecord) -> Path:
        if slide.image_path is None:
            raise RegionError(f"{slide.slide_id}: no local image path")
        return self.mask_dir / f"{slide.image_path.stem}{self.mask_suffix}"

    def load(self, slide: SlideRecord, slide_size: Tuple[int, int]) -> RegionMask:
        return self.load_path(self.path_for(slide), slide_size, slide.slide_id)

    def load_path(self, path: Path, slide_size: Tuple[int, int], name: str = "") -> RegionMask:
        """Load an explicitly given mask file (e.g. an inference input)."""
        import tifffile

        path = Path(path)
        label = name or path.name
        if not path.is_file():
            raise RegionError(f"{label}: mask not found at {path}")
        labels = tifffile.imread(path, series=0, level=0)
        if labels.ndim == 3:  # (H, W, C): take the first channel
            labels = labels[..., 0]
        if labels.ndim != 2:
            raise RegionError(f"{label}: unexpected mask shape {labels.shape}")
        height, width = labels.shape
        sx, sy = slide_size[0] / width, slide_size[1] / height
        if abs(sx - sy) / max(sx, sy) > self.max_aspect_mismatch:
            raise RegionError(f"{label}: mask aspect does not match slide ({sx:.3f} vs {sy:.3f})")
        return RegionMask(labels=labels, downsample=(sx, sy), foreground=self.foreground)
