"""Training cache: per-FM contiguous arrays of each slide's budget tiles.

Layout of one cache directory (shared index, one array per encoder)::

    <features_root>/<tiling_id>/cache/<cache_id>/
        index.json        slides -> [row_start, row_count], settings, sha256s
        tile_index.npy    int64 (R,)  row -> tile index in the coords/features files
        <encoder>.npy     float16 (R, D)

The tile subset per slide is: tissue_frac >= min_tissue_frac, then the
deterministic spatial budget (see data/sampling.py). All encoders share the
same rows, so tile-level fusion stays aligned.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import h5py
import numpy as np

from pathfusion.config import file_sha256
from pathfusion.data.sampling import budget_indices
from pathfusion.features.store import FeatureLayout, read_h5

CACHE_RULE_VERSION = 1


def cache_id(min_tissue_frac: float, budget: Optional[int]) -> str:
    key = json.dumps({"min_tissue_frac": min_tissue_frac, "budget": budget, "rule": CACHE_RULE_VERSION})
    return f"tiss{int(round(100 * min_tissue_frac))}_b{budget or 'all'}_{hashlib.sha256(key.encode()).hexdigest()[:6]}"


def cache_root(cfg: Mapping) -> Path:
    """Cache directory implied by a composed config (tiling + data sections)."""
    from pathfusion.features.tiling import tiling_id

    cid = cache_id(cfg["data"]["min_tissue_frac"], cfg["data"]["eval_tile_budget"])
    return Path(cfg["paths"]["features_root"]) / tiling_id(cfg["tiling"]) / "cache" / cid


def select_rows(coords: np.ndarray, tissue_frac: np.ndarray, min_tissue_frac: float,
                budget: Optional[int]) -> np.ndarray:
    keep = np.flatnonzero(tissue_frac.astype(np.float32) >= min_tissue_frac)
    return keep[budget_indices(coords[keep], budget)]


def build_index(layout: FeatureLayout, slide_ids: Sequence[str], min_tissue_frac: float,
                budget: Optional[int]) -> Tuple[Dict[str, List[int]], np.ndarray]:
    """Row ranges per slide and the concatenated tile indices (encoder independent)."""
    ranges: Dict[str, List[int]] = {}
    parts: List[np.ndarray] = []
    start = 0
    for sid in sorted(slide_ids):
        coords_file = read_h5(layout.coords_path(sid), keys=["coords", "tissue_frac"])
        idx = select_rows(coords_file["coords"], coords_file["tissue_frac"], min_tissue_frac, budget)
        ranges[sid] = [start, int(len(idx))]
        parts.append(idx)
        start += len(idx)
    tile_index = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)
    return ranges, tile_index.astype(np.int64)


def build_cache(
    layout: FeatureLayout,
    slide_ids: Sequence[str],
    encoders: Sequence[str],
    min_tissue_frac: float,
    budget: Optional[int],
    out_dir: Optional[Path] = None,
) -> Path:
    """Build (or extend with new encoders) a cache directory. Returns its path."""
    cid = cache_id(min_tissue_frac, budget)
    out = Path(out_dir) if out_dir is not None else layout.root / "cache" / cid
    ranges, tile_index = build_index(layout, slide_ids, min_tissue_frac, budget)
    index_path = out / "index.json"
    if index_path.is_file():
        existing = json.loads(index_path.read_text())
        if existing["slides"] != ranges:
            raise RuntimeError(f"{out} exists with a different tile selection; refusing to mix")
        info = existing
    else:
        out.mkdir(parents=True, exist_ok=True)
        _save_npy_atomic(out / "tile_index.npy", tile_index)
        info = {"cache_id": cid, "tiling_id": layout.tiling_id, "min_tissue_frac": min_tissue_frac,
                "budget": budget, "rule_version": CACHE_RULE_VERSION, "n_rows": int(len(tile_index)),
                "slides": ranges, "encoders": {}}

    for enc in encoders:
        target = out / f"{enc}.npy"
        if target.is_file() and enc in info["encoders"]:
            continue
        array = None
        for sid in sorted(ranges):
            start, count = ranges[sid]
            wanted = tile_index[start:start + count]
            block, dim = _read_rows(layout, enc, sid, cid, wanted)
            if array is None:
                tmp = target.with_name(f"{target.name}.tmp-{os.getpid()}")
                array = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16,
                                                  shape=(len(tile_index), dim))
            if count:
                array[start:start + count] = block
        array.flush()
        del array
        os.replace(tmp, target)
        info["encoders"][enc] = {"sha256": file_sha256(target)}
        _write_json_atomic(index_path, info)
    if not encoders:
        _write_json_atomic(index_path, info)
    return out


@dataclass
class FeatureCache:
    """Read access to a cache directory (memory-mapped or fully loaded)."""

    root: Path
    info: dict
    arrays: Dict[str, np.ndarray]
    tile_index: np.ndarray

    @classmethod
    def open(cls, root: str | os.PathLike, encoders: Iterable[str], preload: bool = False) -> "FeatureCache":
        root = Path(root)
        info = json.loads((root / "index.json").read_text())
        missing = [e for e in encoders if e not in info["encoders"]]
        if missing:
            raise FileNotFoundError(f"{root}: encoders not cached: {missing}")
        mode = None if preload else "r"
        arrays = {e: np.load(root / f"{e}.npy", mmap_mode=mode) for e in encoders}
        return cls(root=root, info=info, arrays=arrays, tile_index=np.load(root / "tile_index.npy"))

    def rows(self, slide_id: str) -> Tuple[int, int]:
        start, count = self.info["slides"][slide_id]
        return start, count

    def slide_features(self, encoder: str, slide_id: str, subset: Optional[np.ndarray] = None) -> np.ndarray:
        start, count = self.rows(slide_id)
        block = self.arrays[encoder][start:start + count]
        return np.asarray(block if subset is None else block[subset])

    def provenance(self) -> Mapping[str, object]:
        return {"cache_id": self.info["cache_id"], "tiling_id": self.info["tiling_id"],
                "min_tissue_frac": self.info["min_tissue_frac"], "budget": self.info["budget"],
                "encoders": self.info["encoders"]}


def _read_rows(layout: FeatureLayout, encoder: str, slide_id: str, subset_id: str,
               wanted: np.ndarray) -> Tuple[np.ndarray, int]:
    """Features of ``wanted`` tile rows, from full-slide or matching subset files."""
    full = layout.features_path(encoder, slide_id)
    if full.is_file():
        with h5py.File(full, "r") as fh:
            # Whole-slide read then index: much faster than HDF5 point selection.
            return fh["features"][()][wanted], fh["features"].shape[1]
    subset = layout.features_path(encoder, slide_id, subset_id)
    if subset.is_file():
        with h5py.File(subset, "r") as fh:
            stored = fh["tile_index"][()]
            if not np.array_equal(stored, wanted):
                raise RuntimeError(f"{subset}: stored tile subset differs from the cache selection")
            return fh["features"][()], fh["features"].shape[1]
    raise FileNotFoundError(f"no features for {encoder}/{slide_id} (looked for {full} and {subset})")


def _save_npy_atomic(path: Path, array: np.ndarray) -> None:
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}.npy")
    np.save(tmp, array)
    os.replace(tmp, path)


def _write_json_atomic(path: Path, data: dict) -> None:
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=1))
    os.replace(tmp, path)
