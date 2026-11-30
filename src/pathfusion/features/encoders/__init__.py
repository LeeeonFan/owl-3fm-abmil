"""Tile encoders (pathology foundation models), one module per model.

Each encoder takes uint8 RGB tiles (B, 3, H, W) and applies its own
normalization, so one decoded batch can be fed to every encoder.
"""

from __future__ import annotations

from typing import Dict, Sequence

from pathfusion.features.encoders.base import Encoder
from pathfusion.registry import get_registry


def build_encoders(names: Sequence[str]) -> Dict[str, Encoder]:
    registry = get_registry("encoder")
    return {name: registry.get(name).build() for name in names}


__all__ = ["Encoder", "build_encoders"]
