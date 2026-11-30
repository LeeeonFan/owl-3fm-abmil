"""Read tiles of one slide at stored coordinates (for DataLoader workers)."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

_INTERPOLATION = {
    "bicubic": Image.Resampling.BICUBIC,
    "bilinear": Image.Resampling.BILINEAR,
    "lanczos": Image.Resampling.LANCZOS,
}


class SlideTileDataset(Dataset):
    """Item i = uint8 tensor (3, out_size, out_size) of tile i, and i.

    Each worker opens its own OpenSlide handle lazily (handles are not
    fork-safe to share). Regions are read at level 0 with ``read_size`` pixels
    and resized once to ``out_size``; transparent areas become white.
    """

    def __init__(
        self,
        slide_path: str,
        coords: np.ndarray,
        read_size: int,
        out_size: int,
        interpolation: str = "bicubic",
    ) -> None:
        self.slide_path = str(slide_path)
        self.coords = np.asarray(coords, dtype=np.int64)
        self.read_size = int(read_size)
        self.out_size = int(out_size)
        self.resample = _INTERPOLATION[interpolation]
        self._slide = None

    def __len__(self) -> int:
        return len(self.coords)

    def _handle(self):
        if self._slide is None:
            import openslide

            self._slide = openslide.OpenSlide(self.slide_path)
        return self._slide

    def read_tile(self, i: int) -> Image.Image:
        x, y = (int(v) for v in self.coords[i])
        region = self._handle().read_region((x, y), 0, (self.read_size, self.read_size))
        if region.mode == "RGBA":
            alpha = np.asarray(region.getchannel("A"))
            if alpha.min() < 255:
                background = Image.new("RGBA", region.size, (255, 255, 255, 255))
                region = Image.alpha_composite(background, region)
            region = region.convert("RGB")
        if self.read_size != self.out_size:
            region = region.resize((self.out_size, self.out_size), resample=self.resample)
        return region

    def __getitem__(self, i: int) -> Tuple[torch.Tensor, int]:
        array = np.asarray(self.read_tile(i), dtype=np.uint8)
        return torch.from_numpy(array.copy()).permute(2, 0, 1), i

    def close(self) -> None:
        if self._slide is not None:
            self._slide.close()
            self._slide = None
