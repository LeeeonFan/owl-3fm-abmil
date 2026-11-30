"""Evaluation metrics (numpy in, floats out)."""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np


def harrell_c_index(time: np.ndarray, event: np.ndarray, risk: np.ndarray) -> float:
    """Harrell's concordance index; NaN if there are no comparable pairs."""
    from sksurv.metrics import concordance_index_censored

    time = np.asarray(time, dtype=np.float64)
    event = np.asarray(event).astype(bool)
    risk = np.asarray(risk, dtype=np.float64)
    if event.sum() == 0:
        return float("nan")
    try:
        return float(concordance_index_censored(event, time, risk)[0])
    except ZeroDivisionError:
        return float("nan")


def balanced_accuracy(event: np.ndarray, risk: np.ndarray, threshold: float) -> float:
    """Balanced accuracy of 'risk > threshold' as a predictor of the event flag.

    Censored patients count as negatives, so this is coarser than the C-index;
    the threshold must come from training data, never from the evaluated set.
    """
    event = np.asarray(event).astype(bool)
    pred = np.asarray(risk, dtype=np.float64) > threshold
    if event.all() or (~event).all():
        return float("nan")
    tpr = (pred & event).sum() / event.sum()
    tnr = (~pred & ~event).sum() / (~event).sum()
    return float((tpr + tnr) / 2)


def time_dependent_auc(
    ref_time: np.ndarray,
    ref_event: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    risk: np.ndarray,
    eval_times: Sequence[float],
) -> Dict[str, float]:
    """Cumulative/dynamic AUC at each valid time point, plus their mean.

    ``ref_*`` (training set) estimates the censoring distribution. Time points
    outside the evaluable range are skipped rather than extrapolated.
    """
    from sksurv.metrics import cumulative_dynamic_auc
    from sksurv.util import Surv

    ref = Surv.from_arrays(np.asarray(ref_event).astype(bool), np.asarray(ref_time, dtype=np.float64))
    test = Surv.from_arrays(np.asarray(event).astype(bool), np.asarray(time, dtype=np.float64))
    t = np.asarray(time, dtype=np.float64)
    e = np.asarray(event).astype(bool)
    upper = min(t.max(), np.asarray(ref_time, dtype=np.float64).max())
    # A time point needs at least one event before it (cases) and someone
    # still event-free after it (controls); otherwise AUC is undefined.
    valid = [
        float(x) for x in eval_times
        if t.min() <= x < upper and np.any(e & (t <= x)) and np.any(t > x)
    ]
    out: Dict[str, float] = {}
    if not valid:
        return out
    try:
        aucs, _ = cumulative_dynamic_auc(ref, test, np.asarray(risk, dtype=np.float64), valid)
    except ValueError:
        return out
    finite = []
    for x, auc in zip(valid, aucs):
        if np.isfinite(auc):
            out[f"td_auc@{x:g}"] = float(auc)
            finite.append(float(auc))
    if finite:
        out["td_auc_mean"] = float(np.mean(finite))
    return out
