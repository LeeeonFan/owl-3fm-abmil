"""Report context and PDF assembly."""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from pathfusion.registry import get_registry

DEFAULT_SECTIONS = ("prediction", "where", "what", "reliability", "notes")
PAGE_SIZE = (8.27, 11.69)  # A4 portrait, inches


@dataclass
class ReportContext:
    """Everything a section may draw. Optional fields may be None; sections
    that need a missing field render a short note instead of failing."""

    case_id: str
    label_type: str                                   # e.g. "survival"
    prediction: Dict[str, Any]                        # output, predicted_years, risk_group, percentile, ...
    fms: List[str]
    attribution_per_fm: Dict[str, np.ndarray]         # encoder -> (N,) signed tile attributions
    coords: np.ndarray                                # (N, 2) level-0 coords of the attributed tiles
    read_size: int
    map_shape: Tuple[int, int]                        # (H, W) of the attribution map grid
    map_downsample: Tuple[float, float]               # level-0 pixels per map pixel
    thumbnail: Optional[np.ndarray] = None            # RGB image aligned with the map grid (any size)
    survival_curve: Optional[Tuple[np.ndarray, np.ndarray]] = None          # (times, S) for this case
    reference_curves: Dict[str, Tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)  # group -> (times, S)
    fold_outputs: Optional[Sequence[float]] = None    # predictions of CV fold models (uncertainty)
    tile_images: Dict[str, List[Tuple[np.ndarray, float]]] = field(default_factory=dict)  # "increase"/"decrease"
    phenotype_patient: Optional[Any] = None           # DataFrame from attribution_by_phenotype
    phenotype_cohort: Optional[Any] = None            # DataFrame from cluster_outcome_table
    phenotype_names: Dict[int, str] = field(default_factory=dict)
    faithfulness: Optional[Dict[str, float]] = None   # from deletion_test
    notes: Dict[str, Any] = field(default_factory=dict)

    @property
    def total_attribution(self) -> np.ndarray:
        return np.sum(np.stack([self.attribution_per_fm[f] for f in self.fms]), axis=0)


def build_report(ctx: ReportContext, path: str | os.PathLike,
                 sections: Sequence[str] = DEFAULT_SECTIONS, max_pages: int = 5) -> Path:
    """Render the listed sections (one page each) into a PDF."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    if len(sections) > max_pages:
        raise ValueError(f"{len(sections)} sections exceed the {max_pages}-page limit")
    registry = get_registry("report_section")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    with PdfPages(tmp) as pdf:
        for i, name in enumerate(sections, start=1):
            fig = plt.figure(figsize=PAGE_SIZE)
            try:
                registry.get(name)(ctx, fig)
            except Exception as exc:  # a broken section must not lose the whole report
                fig.clf()
                fig.text(0.08, 0.9, f"Section '{name}' could not be rendered: {type(exc).__name__}: {exc}",
                         wrap=True, fontsize=9)
            fig.text(0.5, 0.015, f"Case {ctx.case_id} - page {i}/{len(sections)}", ha="center", fontsize=7,
                     color="0.4")
            pdf.savefig(fig)
            plt.close(fig)
        info = pdf.infodict()
        info["Title"] = f"Interpretability report - case {ctx.case_id}"
    os.replace(tmp, path)
    return path


def downscale_map(values: np.ndarray, max_side: int) -> np.ndarray:
    """Block-average a (H, W) map (NaN-aware) so its longer side is <= max_side."""
    h, w = values.shape
    f = int(np.ceil(max(h, w) / max_side))
    if f <= 1:
        return values
    hp, wp = int(np.ceil(h / f)) * f, int(np.ceil(w / f)) * f
    padded = np.full((hp, wp), np.nan)
    padded[:h, :w] = values
    blocks = padded.reshape(hp // f, f, wp // f, f)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN blocks stay NaN
        return np.nanmean(blocks, axis=(1, 3))
