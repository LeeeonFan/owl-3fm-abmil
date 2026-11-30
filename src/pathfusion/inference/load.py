"""Load a trained run (final mode) for inference."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import torch

from pathfusion.models import build_model
from pathfusion.train.survival_outputs import SurvivalCalibrator


@dataclass
class TrainedRun:
    run_dir: Path
    cfg: Dict[str, Any]
    model: torch.nn.Module
    fm_dims: Dict[str, int]
    threshold: float
    calibrator: Optional[SurvivalCalibrator]


def load_run(run_dir: str | Path, device: torch.device, task) -> TrainedRun:
    run_dir = Path(run_dir)
    state = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    cfg = state["config"]
    fm_dims = {k: int(v) for k, v in state["fm_dims"].items()}
    model = build_model(cfg["model"], fm_dims, task.output_dim)
    model.load_state_dict(state["model"])
    model.to(device).eval()
    calib_path = run_dir / "calibrator.json"
    calibrator = SurvivalCalibrator.from_dict(json.loads(calib_path.read_text())) if calib_path.is_file() else None
    return TrainedRun(run_dir=run_dir, cfg=cfg, model=model, fm_dims=fm_dims,
                      threshold=float(state["threshold"]), calibrator=calibrator)


def output_columns(frame: pd.DataFrame) -> list:
    """The model output columns output_0 .. output_{d-1} of a predictions.csv, in order."""
    cols = sorted((c for c in frame.columns if c.startswith("output_")), key=lambda c: int(c.split("_")[1]))
    if not cols:
        raise ValueError("predictions frame has no output_<j> columns")
    return cols


def risks_from_predictions(frame: pd.DataFrame, task) -> np.ndarray:
    """Scalar risk per row (Task.risk of all output columns): output_0 for Cox,
    -sum_k S(k) for the discrete-time NLL task."""
    return task.risk(frame[output_columns(frame)].to_numpy(dtype=np.float64))
