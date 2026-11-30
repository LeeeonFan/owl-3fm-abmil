"""Assemble the OWL PDF report of one case from a core ``CaseExplanation``."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from pathfusion.inference.explain import CaseExplanation, SlideGeometry, read_thumbnail, read_tiles
from pathfusion.phenotypes import PhenotypeModel, attribution_by_phenotype
from pathfusion.train.survival_outputs import SurvivalCalibrator

from owl.report.builder import ReportContext, build_report


def make_report(
    path: str | Path,
    case_id: str,
    task,
    fms: List[str],
    expl: CaseExplanation,
    geom: SlideGeometry,
    prediction: Dict[str, Any],
    slide_path: Optional[str] = None,
    calibrator: Optional[SurvivalCalibrator] = None,
    reference_curves: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None,
    phenotypes: Optional[PhenotypeModel] = None,
    phenotype_cohort=None,
    phenotype_names: Optional[Dict[int, str]] = None,
    fold_outputs: Optional[Sequence[float]] = None,
    notes: Optional[Dict[str, Any]] = None,
    n_tiles_shown: int = 6,
) -> Path:
    total = expl.attribution.total
    tile_images: Dict[str, list] = {}
    thumb = None
    if slide_path is not None:
        top = np.argsort(-total, kind="stable")[:n_tiles_shown]
        bottom = np.argsort(total, kind="stable")[:n_tiles_shown]
        tile_images = {
            "increase": list(zip(read_tiles(slide_path, geom.coords[top], geom.read_size), total[top])),
            "decrease": list(zip(read_tiles(slide_path, geom.coords[bottom], geom.read_size), total[bottom])),
        }
        thumb = read_thumbnail(slide_path)
    curve = None
    if calibrator is not None:
        curve = (np.concatenate([[0.0], calibrator.times]),
                 np.concatenate([[1.0], calibrator.survival_curves(np.array([prediction["output"]]))[0]]))
    pheno_patient = None
    if expl.phenotype_labels is not None and phenotypes is not None:
        pheno_patient = attribution_by_phenotype(expl.phenotype_labels, total, phenotypes.n_clusters)
    ctx = ReportContext(
        case_id=case_id, label_type=task.label_type, prediction=prediction, fms=fms,
        attribution_per_fm=expl.attribution.per_fm, coords=geom.coords, read_size=geom.read_size,
        map_shape=geom.map_shape, map_downsample=geom.map_downsample, thumbnail=thumb,
        survival_curve=curve, reference_curves=reference_curves or {}, fold_outputs=fold_outputs,
        tile_images=tile_images, phenotype_patient=pheno_patient, phenotype_cohort=phenotype_cohort,
        phenotype_names=phenotype_names or {}, faithfulness=expl.faithfulness, notes=notes or {},
    )
    return build_report(ctx, path)


def write_case_report(out_dir: str | Path, case_id: str, **kwargs: Any) -> Dict[str, str]:
    """Case hook for ``CasePredictor`` / ``scripts/explain.py``: writes <case_id>_report.pdf."""
    path = make_report(Path(out_dir) / f"{case_id}_report.pdf", case_id, **kwargs)
    return {"report": str(path)}
