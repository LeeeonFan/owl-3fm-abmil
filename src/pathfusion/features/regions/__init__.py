"""Region sources: where on a slide tiles may come from.

Each source returns a low-resolution label map aligned to the slide. The
first version uses tissue masks shipped with the dataset; a SAM3-based source
(tumor / gland / stroma) plugs in later with the same interface.
"""

from __future__ import annotations

from typing import Any, Mapping

from pathfusion.features.regions.base import RegionMask, RegionSource
from pathfusion.registry import get_registry


def build_region_source(region_cfg: Mapping[str, Any]) -> RegionSource:
    return get_registry("region").build(region_cfg["source"], **dict(region_cfg.get("args") or {}))


__all__ = ["RegionMask", "RegionSource", "build_region_source"]
