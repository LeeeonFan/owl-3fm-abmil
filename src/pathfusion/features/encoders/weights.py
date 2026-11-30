"""Pinned foundation-model weights: the single source of repo + revision.

Used by scripts/download_weights.py and by the encoder classes, so the weights
that were downloaded are exactly the ones that are loaded.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class WeightSpec:
    repo: str
    revision: str  # full commit sha
    files: Tuple[str, ...]

    @property
    def timm_id(self) -> str:
        return f"hf-hub:{self.repo}@{self.revision}"


WEIGHTS: Dict[str, WeightSpec] = {
    "virchow2": WeightSpec(
        "paige-ai/Virchow2", "3158645804b69e3f3bc4439d4116edddf0840a72",
        ("config.json", "model.safetensors", "README.md"),
    ),
    "uni2h": WeightSpec(
        "MahmoodLab/UNI2-h", "d517a8dd47902dd7c308b3c36f63bce47e7b9a43",
        ("config.json", "pytorch_model.bin", "README.md"),
    ),
    "hoptimus0": WeightSpec(
        "bioptimus/H-optimus-0", "b145cc1e6c6b30d3251aa8b1f844e6974188a743",
        ("config.json", "pytorch_model.bin", "README.md"),
    ),
    "hoptimus1": WeightSpec(
        "bioptimus/H-optimus-1", "50170265f1240b9b21ad65c6781f5432e438fa68",
        ("config.json", "model.safetensors", "README.md"),
    ),
    "conch15": WeightSpec(
        "MahmoodLab/conchv1_5", "3e5766a5d1500d53c73c03005e24c30c1f27be13",
        ("meta.yaml", "pytorch_model_vision.bin", "README.md"),
    ),
    "gigapath": WeightSpec(
        "prov-gigapath/prov-gigapath", "64f9e26c15019f2d4f6d9113c6822f88bb16b01b",
        ("config.json", "pytorch_model.bin", "README.md"),
    ),
}
