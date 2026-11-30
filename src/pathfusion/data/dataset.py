"""Patient-level feature bags drawn from a FeatureCache."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np
import torch

from pathfusion.data.cache import FeatureCache
from pathfusion.data.manifest import Cohort
from pathfusion.data.sampling import epoch_sample


@dataclass
class PatientBag:
    patient_id: str
    # one entry per slide: {encoder: (n_tiles, D) float16 tensor}
    slides: List[Dict[str, torch.Tensor]]
    # one entry per slide: row positions inside the cache block (for attribution)
    rows: List[np.ndarray]
    slide_ids: List[str]


class PatientBags:
    """Builds bags for a fixed list of patients.

    mode="train": a seeded random subset of ``train_tiles`` rows per slide,
                  resampled every epoch (call ``set_epoch``).
    mode="eval":  every cached row (the deterministic evaluation budget).
    """

    def __init__(
        self,
        cache: FeatureCache,
        cohort: Cohort,
        patient_ids: Sequence[str],
        encoders: Sequence[str],
        mode: str,
        seed: int,
        train_tiles: Optional[int] = None,
    ) -> None:
        if mode not in ("train", "eval"):
            raise ValueError("mode must be 'train' or 'eval'")
        self.cache, self.cohort = cache, cohort
        self.patient_ids = list(patient_ids)
        self.encoders = list(encoders)
        self.mode, self.seed, self.train_tiles = mode, seed, train_tiles
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.patient_ids)

    def bag(self, patient_id: str) -> PatientBag:
        slides, rows, sids = [], [], []
        for slide in self.cohort.slides_of(patient_id):
            _, count = self.cache.rows(slide.slide_id)
            if count == 0:
                continue
            if self.mode == "train":
                subset = epoch_sample(count, self.train_tiles, self.seed, self.epoch, slide.slide_id)
            else:
                subset = np.arange(count)
            slides.append({e: torch.from_numpy(self.cache.slide_features(e, slide.slide_id, subset))
                           for e in self.encoders})
            rows.append(subset)
            sids.append(slide.slide_id)
        if not slides:
            raise RuntimeError(f"patient {patient_id} has no cached tiles")
        return PatientBag(patient_id=patient_id, slides=slides, rows=rows, slide_ids=sids)

    def __getitem__(self, i: int) -> PatientBag:
        return self.bag(self.patient_ids[i])


def to_device(bag: PatientBag, device: torch.device, dtype: torch.dtype = torch.float32) -> List[Dict[str, torch.Tensor]]:
    return [{e: t.to(device, non_blocking=True).to(dtype) for e, t in slide.items()} for slide in bag.slides]


def targets_tensor(task, patients, device: torch.device) -> Mapping[str, torch.Tensor]:
    return {k: torch.as_tensor(v, device=device) for k, v in task.targets(patients).items()}
