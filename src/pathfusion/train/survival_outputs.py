"""Turn Cox risks into predicted times and risk groups.

Predicted time = restricted mean survival time (RMST) up to ``tau`` under the
Breslow estimate of the baseline hazard fitted on training data. RMST is
strictly decreasing in the risk, so the C-index of -RMST equals that of the
risk, and unlike the median survival time it is always defined.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np


@dataclass
class SurvivalCalibrator:
    times: np.ndarray            # event times of the baseline step function
    baseline_cumhaz: np.ndarray  # H0 at those times
    tau: float
    tertiles: np.ndarray         # two risk cut points (training risks)

    @classmethod
    def fit(cls, risk: np.ndarray, time: np.ndarray, event: np.ndarray, tau: Optional[float] = None) -> "SurvivalCalibrator":
        risk = np.asarray(risk, dtype=np.float64)
        time = np.asarray(time, dtype=np.float64)
        event = np.asarray(event).astype(bool)
        w = np.exp(risk - risk.max())  # stable; the shift cancels in predictions below
        event_times = np.unique(time[event])
        increments = []
        for t in event_times:
            d = np.sum(event & (time == t))
            increments.append(d / w[time >= t].sum())
        cumhaz = np.cumsum(increments) * np.exp(-risk.max())
        return cls(times=event_times, baseline_cumhaz=cumhaz,
                   tau=float(tau if tau is not None else time.max()),
                   tertiles=np.quantile(risk, [1 / 3, 2 / 3]))

    def survival_curves(self, risk: np.ndarray) -> np.ndarray:
        """S(t | risk) at self.times, shape (n, T)."""
        return np.exp(-np.outer(np.exp(np.asarray(risk, dtype=np.float64)), self.baseline_cumhaz))

    def rmst(self, risk: np.ndarray) -> np.ndarray:
        """Area under the step survival curve on [0, tau]."""
        risk = np.atleast_1d(np.asarray(risk, dtype=np.float64))
        grid = np.concatenate([[0.0], self.times[self.times < self.tau], [self.tau]])
        surv = self.survival_curves(risk)[:, : len(grid) - 2]
        steps = np.concatenate([np.ones((len(risk), 1)), surv], axis=1)  # S on each interval
        return (steps * np.diff(grid)[None, :]).sum(axis=1)

    def risk_group(self, risk: np.ndarray) -> List[str]:
        labels = np.array(["low", "medium", "high"])
        return labels[np.searchsorted(self.tertiles, np.asarray(risk, dtype=np.float64), side="right")].tolist()

    def to_dict(self) -> Dict[str, list]:
        return {"times": self.times.tolist(), "baseline_cumhaz": self.baseline_cumhaz.tolist(),
                "tau": self.tau, "tertiles": self.tertiles.tolist()}

    @classmethod
    def from_dict(cls, d: Dict[str, list]) -> "SurvivalCalibrator":
        return cls(times=np.asarray(d["times"]), baseline_cumhaz=np.asarray(d["baseline_cumhaz"]),
                   tau=float(d["tau"]), tertiles=np.asarray(d["tertiles"]))
