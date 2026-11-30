"""End-to-end prediction for a new slide: WSI + tissue mask -> outputs.

Steps (each timed): tiling on the given mask -> deterministic tile budget ->
FM features -> model -> calibrated outputs -> attributions -> map TIFF -> PDF.
Dataset-specific file names/formats belong in a thin adapter around this.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from pathfusion.data.cache import select_rows
from pathfusion.features.encoders import build_encoders
from pathfusion.features.extract import extract_slide
from pathfusion.features.regions import build_region_source
from pathfusion.features.tile_dataset import SlideTileDataset
from pathfusion.features.tiling import GridSpec, tile_slide
from pathfusion.inference.explain import SlideGeometry, explain_slide, survival_prediction, write_attribution_map
from pathfusion.inference.load import TrainedRun
from pathfusion.phenotypes import PhenotypeModel


@dataclass
class CaseResult:
    case_id: str
    prediction: Dict[str, Any]
    n_tiles: int
    timings: Dict[str, float] = field(default_factory=dict)
    files: Dict[str, str] = field(default_factory=dict)
    faithfulness: Optional[Dict[str, float]] = None


class CasePredictor:
    def __init__(self, run: TrainedRun, task, device: torch.device, num_workers: int = 4,
                 batch_size: int = 128, phenotypes: Optional[PhenotypeModel] = None,
                 phenotype_cohort=None, phenotype_names=None, train_risks: Optional[np.ndarray] = None,
                 reference_curves=None, case_hook: Optional[Callable[..., Dict[str, str]]] = None) -> None:
        """``case_hook(out_dir, case_id, task=, fms=, expl=, geom=, prediction=, slide_path=, calibrator=,
        reference_curves=, phenotypes=, phenotype_cohort=, phenotype_names=, notes=)`` writes
        challenge-specific outputs (e.g. the OWL PDF report) and returns {name: path}."""
        self.run, self.task, self.device = run, task, device
        self.cfg = run.cfg
        self.fms = list(self.cfg["model"]["fms"])
        self.encoders = {n: e.to(device) for n, e in build_encoders(self.fms).items()}
        self.num_workers, self.batch_size = num_workers, batch_size
        self.phenotypes, self.phenotype_cohort = phenotypes, phenotype_cohort
        self.phenotype_names = phenotype_names or {}
        self.train_risks, self.reference_curves = train_risks, reference_curves
        self.case_hook = case_hook

    def _features(self, case_id: str, slide_path: str, mask_path: str, t: Dict[str, float]):
        """Tiling + FM features of one slide; returns (feats, coords, spec, region, (width, height), mpp)."""
        import openslide

        tic = time.time()
        tiling, data, ext = self.cfg["tiling"], self.cfg["data"], self.cfg["extraction"]
        with openslide.OpenSlide(str(slide_path)) as s:
            width, height = s.dimensions
            mpp = float(tiling.get("slide_mpp") or s.properties[openslide.PROPERTY_NAME_MPP_X])
        spec = GridSpec(slide_mpp=mpp, target_mpp=tiling["target_mpp"], tile_size=tiling["tile_size"],
                        stride=tiling["stride"])
        source = build_region_source(tiling["region"])
        region = source.load_path(Path(mask_path), (width, height), case_id)
        tiles = tile_slide(width, height, spec, region, tiling["min_tissue_frac"])
        rows = select_rows(tiles["coords"], tiles["tissue_frac"], data["min_tissue_frac"], data["eval_tile_budget"])
        coords = tiles["coords"][rows]
        t["tiling_s"] = time.time() - tic

        tic = time.time()
        dataset = SlideTileDataset(str(slide_path), coords, spec.read_size, spec.tile_size, ext["resize_interpolation"])
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers,
                            pin_memory=self.device.type == "cuda")
        feats, timing = extract_slide(self.encoders, loader, len(coords), self.device, ext["precision"])
        t["features_s"] = time.time() - tic
        t["features_read_bound_frac"] = timing.read_bound_frac
        return feats, coords, spec, region, (width, height), mpp

    def predict_only(self, case_id: str, slide_path: str, mask_path: str) -> Dict[str, Any]:
        """Prediction only (no attribution, deletion test or files), e.g. for perturbation runs."""
        t: Dict[str, float] = {}
        feats, *_ = self._features(case_id, slide_path, mask_path, t)
        slide = {fm: torch.from_numpy(feats[fm]).to(self.device).float() for fm in self.fms}
        with torch.inference_mode():
            output = self.run.model([slide]).outputs.float().cpu().numpy()
        risk = float(self.task.risk(output.reshape(1, -1))[0])
        return (survival_prediction(self.run.calibrator, risk, self.train_risks)
                if self.run.calibrator is not None else {"output": risk})

    def predict(self, case_id: str, slide_path: str, mask_path: str, out_dir: str | Path,
                map_mode: str = "positive") -> CaseResult:
        t: Dict[str, float] = {}
        feats, coords, spec, region, (width, height), mpp = self._features(case_id, slide_path, mask_path, t)

        tic = time.time()
        slide_feats = {fm: torch.from_numpy(feats[fm]).to(self.device) for fm in self.fms}
        expl = explain_slide(self.run.model, self.task, slide_feats, seed=int(self.cfg["seed"]), key=case_id,
                             phenotypes=self.phenotypes)
        risk = float(self.task.risk(expl.output.reshape(1, -1))[0])
        prediction = (survival_prediction(self.run.calibrator, risk, self.train_risks)
                      if self.run.calibrator is not None else {"output": risk})
        t["model_and_attribution_s"] = time.time() - tic

        out_dir = Path(out_dir)
        files = {}
        tic = time.time()
        geom = SlideGeometry(coords=coords, read_size=spec.read_size, slide_size=(width, height), slide_mpp=mpp,
                             map_downsample=region.downsample)
        files["attribution_map"] = str(write_attribution_map(out_dir / f"{case_id}_attribution.tif",
                                                             expl.attribution.total, geom, map_mode))
        if self.case_hook is not None:
            files.update(self.case_hook(
                out_dir, case_id, task=self.task, fms=self.fms, expl=expl, geom=geom, prediction=prediction,
                slide_path=str(slide_path), calibrator=self.run.calibrator,
                reference_curves=self.reference_curves, phenotypes=self.phenotypes,
                phenotype_cohort=self.phenotype_cohort, phenotype_names=self.phenotype_names,
                notes={"model_tag": "+".join(self.fms), "tiling": f"{spec.effective_mpp:.3f} mpp, "
                       f"{spec.tile_size}px"}))
        t["outputs_s"] = time.time() - tic
        t["total_s"] = sum(v for k, v in t.items() if k.endswith("_s"))
        return CaseResult(case_id=case_id, prediction=prediction, n_tiles=len(coords), timings=t, files=files,
                          faithfulness=expl.faithfulness)
