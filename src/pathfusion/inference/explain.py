"""Explain one case: prediction, tile attributions, faithfulness, phenotypes and the
attribution map TIFF (task-agnostic; challenge-specific reports such as the OWL PDF
plug in through a case hook, see owl.report). Used by the cohort script
(scripts/explain.py) and by end-to-end inference on a new slide."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from pathfusion.attribution import TileAttribution, deletion_test, grad_x_input
from pathfusion.attribution.render import paint_tiles, to_uint8, write_pyramid_tiff
from pathfusion.phenotypes import PhenotypeModel, attribution_by_phenotype
from pathfusion.train.survival_outputs import SurvivalCalibrator


@dataclass
class SlideGeometry:
    """Where tiles sit on the slide and on the attribution-map grid."""

    coords: np.ndarray                 # (N, 2) level-0 coords of the explained tiles
    read_size: int                     # level-0 pixels per tile
    slide_size: Tuple[int, int]        # level-0 (width, height)
    slide_mpp: float
    map_downsample: Tuple[float, float]  # level-0 pixels per map pixel (= tissue mask grid)

    @property
    def map_shape(self) -> Tuple[int, int]:
        sx, sy = self.map_downsample
        return int(math.ceil(self.slide_size[1] / sy)), int(math.ceil(self.slide_size[0] / sx))

    @property
    def map_mpp(self) -> float:
        return self.slide_mpp * self.map_downsample[0]


@dataclass
class CaseExplanation:
    output: np.ndarray
    attribution: TileAttribution
    faithfulness: Optional[Dict[str, float]] = None
    phenotype_labels: Optional[np.ndarray] = None
    extras: Dict[str, Any] = field(default_factory=dict)


def explain_slide(
    model: torch.nn.Module,
    task,
    feats: Mapping[str, torch.Tensor],
    deletion_fractions: Sequence[float] = (0.05, 0.1, 0.2, 0.5),
    n_random: int = 5,
    seed: int = 0,
    key: str = "",
    phenotypes: Optional[PhenotypeModel] = None,
) -> CaseExplanation:
    """Prediction + attribution (+ deletion test, + phenotype labels) for one slide."""
    slide = {fm: t.float() for fm, t in feats.items()}
    with torch.inference_mode():
        output = model([slide]).outputs.float().cpu().numpy()
    att = grad_x_input(model, [slide], task.attribution_target)[0]
    faith = None
    if deletion_fractions:
        faith = deletion_test(model, slide, att.total, task.attribution_target, deletion_fractions,
                              n_random=n_random, seed=seed, key=key)
    labels = None
    if phenotypes is not None:
        labels = phenotypes.assign(slide[phenotypes.encoder].cpu().numpy())
    return CaseExplanation(output=output, attribution=att, faithfulness=faith, phenotype_labels=labels)


def write_attribution_map(path: str | Path, values: np.ndarray, geom: SlideGeometry, mode: str = "positive") -> Path:
    heat = paint_tiles(values, geom.coords, geom.read_size, geom.map_shape, geom.map_downsample)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_pyramid_tiff(path, to_uint8(heat, mode), mpp=geom.map_mpp)
    return path


def read_tiles(slide_path: str, coords: np.ndarray, read_size: int, size: int = 192) -> List[np.ndarray]:
    import openslide
    from PIL import Image

    out = []
    with openslide.OpenSlide(str(slide_path)) as slide:
        for x, y in np.asarray(coords):
            im = slide.read_region((int(x), int(y)), 0, (read_size, read_size)).convert("RGB")
            out.append(np.asarray(im.resize((size, size), Image.Resampling.BILINEAR)))
    return out


def read_thumbnail(slide_path: str, max_side: int = 900) -> np.ndarray:
    import openslide

    with openslide.OpenSlide(str(slide_path)) as slide:
        return np.asarray(slide.get_thumbnail((max_side, max_side)).convert("RGB"))


def survival_prediction(calibrator: SurvivalCalibrator, risk: float,
                        train_risks: Optional[np.ndarray] = None) -> Dict[str, Any]:
    pred = {"output": float(risk), "predicted_years": float(calibrator.rmst(np.array([risk]))[0]),
            "risk_group": calibrator.risk_group(np.array([risk]))[0]}
    if train_risks is not None and len(train_risks):
        pred["percentile"] = float(100.0 * np.mean(np.asarray(train_risks) <= risk))
    return pred


def reference_km_curves(risk_groups: Sequence[str], time: np.ndarray, event: np.ndarray
                        ) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Kaplan-Meier curve of each risk group on the training cohort."""
    from lifelines import KaplanMeierFitter

    out = {}
    groups = np.asarray(risk_groups)
    for g in ("low", "medium", "high"):
        m = groups == g
        if m.sum() < 2:
            continue
        km = KaplanMeierFitter().fit(np.asarray(time)[m], np.asarray(event)[m])
        sf = km.survival_function_
        out[g] = (sf.index.to_numpy(dtype=float), sf.iloc[:, 0].to_numpy(dtype=float))
    return out
