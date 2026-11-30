"""Training-health checks of a CV trial, from its per-fold result.json files.

Flags (a flag is raised when it holds in a majority of folds):
  nan              a fold's selection metric is not finite            -> trial not used
  lr_too_high      the raw val loss rises from epoch 0 to epoch 1, i.e. training starts
                   by making the validation loss worse (whatever happens later)
                   -> trial not used; the lr grid is extended downwards. A val-loss
                   minimum at an early epoch after an initial decrease is ordinary
                   overfitting handled by early stopping and is not flagged.
                   Folds with a rising start are always listed in the detail string.
  not_converged    the run used every epoch and the best epoch is in
                   the last two: still improving (lr too low / too few epochs)
  ranking_worsens  val loss at the best risk scale ends higher than at
                   epoch 0: genuine overfitting of the ranking (needs diagnostics)
  loss_inflation   raw val loss ends > 0.1 above epoch 0 while the risk spread at
                   least doubles: the scale is inflating (over-confidence). The ranking
                   can still be fine, so the trial stays usable, but it is reported.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import List, Tuple



def trial_health(run_dir: Path, n_folds: int, metric: str = "best/val_c_index") -> Tuple[List[str], str]:
    folds = []
    for k in range(n_folds):
        f = Path(run_dir) / f"fold{k}" / "result.json"
        if f.is_file():
            folds.append(json.loads(f.read_text()))
    if not folds:
        return [], ""
    majority = len(folds) // 2 + 1
    flags: List[str] = []

    vals = [r.get(metric) for r in folds]
    if any(v is None or not math.isfinite(float(v)) for v in vals):
        flags.append("nan")
    best_epochs = [int(r.get("best_epoch", -1)) for r in folds]
    loss_min = [r["val_loss_min_epoch"] for r in folds if r.get("val_loss_min_epoch") is not None]
    rising = [int(r["fold"]) if "fold" in r else k for k, r in enumerate(folds)
              if r.get("epoch0/val_loss") is not None and r.get("epoch1/val_loss") is not None
              and float(r["epoch1/val_loss"]) > float(r["epoch0/val_loss"])]
    if len(rising) >= majority:
        flags.append("lr_too_high")
    full = [r for r in folds if r.get("n_epochs") and r.get("max_epochs") and r["n_epochs"] >= r["max_epochs"]]
    if sum(int(r["best_epoch"]) >= int(r["n_epochs"]) - 2 for r in full) >= majority:
        flags.append("not_converged")
    diag = [r for r in folds if r.get("epoch0/val_loss_best_scale") is not None
            and r.get("last/val_loss_best_scale") is not None]
    if diag and sum(r["last/val_loss_best_scale"] > r["epoch0/val_loss_best_scale"] + 0.02
                    for r in diag) >= majority:
        flags.append("ranking_worsens")

    infl = [r for r in folds if r.get("epoch0/val_loss") is not None and r.get("last/val_loss") is not None]
    def _inflating(r):
        grows = True
        if r.get("epoch0/val_risk_std") and r.get("last/val_risk_std") is not None:
            grows = r["last/val_risk_std"] >= 2 * r["epoch0/val_risk_std"]
        return r["last/val_loss"] > r["epoch0/val_loss"] + 0.1 and grows
    if infl and sum(_inflating(r) for r in infl) >= majority:
        flags.append("loss_inflation")

    gains = [float(r[metric]) - float(r["epoch0/val_c_index"]) for r in folds
             if r.get("epoch0/val_c_index") is not None and r.get(metric) is not None]
    detail = f"best epochs {best_epochs}"
    if loss_min:
        detail += f"; val-loss minimum epochs {loss_min}"
    if rising:
        detail += f"; val loss rises from epoch 0 in folds {rising}"
    if gains:
        detail += f"; val C gain over epoch 0: {sum(gains) / len(gains):+.3f}"
    return flags, detail
