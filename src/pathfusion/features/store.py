"""On-disk layout of tiles and features (HDF5), with atomic writes.

    <features_root>/<tiling_id>/coords/<slide_id>.h5
        coords      int32  (N, 2)  level-0 top-left [x, y]
        tissue_frac float16 (N,)
        attrs: tiling config, slide geometry, provenance
    <features_root>/<tiling_id>/<encoder>/<slide_id>.h5      (stage 2, all tiles)
        features    float16 (N, D)
        coords      int32  (N, 2)  identical to the coords file
    <features_root>/<tiling_id>/<encoder>@<subset_id>/<slide_id>.h5   (stage 2, subset)
        features    float16 (M, D)
        coords      int32  (M, 2)
        tile_index  int64  (M,)    rows of the coords file, sorted

A file that exists is complete: writers write to '<name>.tmp-<pid>' and rename.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import h5py
import numpy as np


class FeatureLayout:
    def __init__(self, features_root: str | os.PathLike, tiling_id: str) -> None:
        self.root = Path(features_root) / tiling_id
        self.tiling_id = tiling_id

    def coords_path(self, slide_id: str) -> Path:
        return self.root / "coords" / f"{slide_id}.h5"

    def features_path(self, encoder: str, slide_id: str, subset_id: Optional[str] = None) -> Path:
        """Full-slide features, or features of a tile subset (rows listed in 'tile_index')."""
        folder = encoder if subset_id is None else f"{encoder}@{subset_id}"
        return self.root / folder / f"{slide_id}.h5"


def _encode_attr(value: Any) -> Any:
    """Numbers are stored natively; everything else as JSON text (decoded on read).

    Storing strings as JSON too keeps e.g. the slide id "0001" a string on read.
    """
    if isinstance(value, (bool, int, float, np.integer, np.floating)):
        return value
    return json.dumps(value, default=str)


def write_h5_atomic(
    path: str | os.PathLike,
    datasets: Mapping[str, np.ndarray],
    attrs: Optional[Mapping[str, Any]] = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    try:
        with h5py.File(tmp, "w") as fh:
            for name, array in datasets.items():
                array = np.asarray(array)
                chunks = (min(len(array), 4096),) + array.shape[1:] if array.ndim >= 1 and len(array) > 0 else None
                fh.create_dataset(name, data=array, chunks=chunks)
            for key, value in (attrs or {}).items():
                fh.attrs[key] = _encode_attr(value)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def read_h5(path: str | os.PathLike, keys: Optional[list] = None) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    with h5py.File(path, "r") as fh:
        for name in keys or list(fh.keys()):
            out[name] = fh[name][()]
        attrs = {}
        for key, value in fh.attrs.items():
            if isinstance(value, (bytes, str)):
                value = json.loads(value.decode() if isinstance(value, bytes) else value)
            attrs[key] = value
        out["attrs"] = attrs
    return out
