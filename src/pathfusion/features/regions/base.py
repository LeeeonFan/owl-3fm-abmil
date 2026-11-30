"""Region source interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, Sequence, Tuple

import numpy as np

from pathfusion.data.manifest import SlideRecord


@dataclass
class RegionMask:
    """A label map aligned to level 0 of a slide.

    labels:      (H, W) integer array at reduced resolution
    downsample:  (sx, sy) level-0 pixels per mask pixel along x and y
    foreground:  label values that count as usable tissue
    class_names: optional names of label values (for multi-class sources)
    """

    labels: np.ndarray
    downsample: Tuple[float, float]
    foreground: Sequence[int]
    class_names: Dict[int, str] = field(default_factory=dict)

    def foreground_mask(self) -> np.ndarray:
        if len(self.foreground) == 0:
            return self.labels > 0
        return np.isin(self.labels, np.asarray(self.foreground))


class RegionSource(ABC):
    #: short tag used in tiling ids
    tag: str = "region"

    @abstractmethod
    def load(self, slide: SlideRecord, slide_size: Tuple[int, int]) -> RegionMask:
        """Region mask for ``slide``; ``slide_size`` is the level-0 (width, height)."""
