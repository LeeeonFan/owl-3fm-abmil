"""Right-censored survival task (time-to-event with an event indicator)."""

from __future__ import annotations

import math
from typing import Any, Dict, Hashable, Mapping, Optional, Sequence

import numpy as np

from pathfusion.data.manifest import ManifestError, PatientRecord
from pathfusion.registry import register
from pathfusion.tasks.base import Task
from pathfusion.train.metrics import balanced_accuracy, harrell_c_index, time_dependent_auc


@register("task", "survival")
class SurvivalTask(Task):
    """Model output is one risk score per patient (higher = earlier event).

    Config keys (besides the common ones):
      label_columns: {time: <col>, event: <col>}
      eval_times: time points for time-dependent AUC, in the manifest's unit
    """

    label_type = "survival"
    primary_metric = "c_index"
    higher_is_better = True

    @property
    def label_columns(self) -> Dict[str, str]:
        return dict(self.cfg["label_columns"])

    @property
    def output_dim(self) -> int:
        return 1

    def parse_labels(self, raw: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        time_raw, event_raw = str(raw["time"]).strip(), str(raw["event"]).strip()
        if time_raw == "" and event_raw == "":
            return None
        try:
            time = float(time_raw)
            event_f = float(event_raw)
        except ValueError:
            raise ManifestError("survival labels must be numeric") from None
        if not math.isfinite(time) or time < 0:
            raise ManifestError("survival time must be finite and >= 0")
        if event_f not in (0.0, 1.0):
            raise ManifestError("event indicator must be 0 or 1")
        return {"time": time, "event": int(event_f)}

    def stratum(self, labels: Mapping[str, Any]) -> Hashable:
        return int(labels["event"])

    def targets(self, patients: Sequence[PatientRecord]) -> Dict[str, np.ndarray]:
        if any(p.labels is None for p in patients):
            raise ValueError("targets requested for unlabeled patients")
        return {
            "time": np.array([p.labels["time"] for p in patients], dtype=np.float64),
            "event": np.array([p.labels["event"] for p in patients], dtype=np.int64),
        }

    def loss(self, outputs: Any, targets: Mapping[str, Any]) -> Any:
        from pathfusion.train.losses import cox_ph_loss

        return cox_ph_loss(outputs.reshape(-1), targets["time"], targets["event"])

    def null_loss(self, targets: Mapping[str, np.ndarray],
                  train_targets: Mapping[str, np.ndarray]) -> Optional[float]:
        """Cox loss with equal risks: mean over events of log(size of the risk set)."""
        import torch

        n = len(targets["time"])
        return float(self.loss(torch.zeros(n, 1, dtype=torch.float64),
                               {k: torch.as_tensor(v) for k, v in targets.items()}))

    def evaluate(
        self,
        predictions: np.ndarray,
        targets: Mapping[str, np.ndarray],
        reference: Optional[Mapping[str, np.ndarray]] = None,
        threshold: Optional[float] = None,
    ) -> Dict[str, float]:
        """``threshold``: decision threshold on risk for balanced accuracy,
        taken from the training predictions (e.g. their median)."""
        risk = np.asarray(predictions, dtype=np.float64).reshape(-1)
        metrics = {"c_index": harrell_c_index(targets["time"], targets["event"], risk)}
        if threshold is not None:
            metrics["balanced_acc"] = balanced_accuracy(targets["event"], risk, threshold)
        eval_times = self.cfg.get("eval_times") or []
        if reference is not None and eval_times:
            metrics.update(
                time_dependent_auc(
                    reference["time"], reference["event"],
                    targets["time"], targets["event"], risk, eval_times,
                )
            )
        return metrics


@register("task", "survival_nll")
class SurvivalNLLTask(SurvivalTask):
    """Right-censored survival with a discrete-time likelihood (``nll_surv_loss``).

    The model outputs one hazard logit per time bin. Bin edges are the quantiles
    of the event times of the training split (``fit``), so every fold gets its own
    edges and validation times are never used. Risk score = -sum_k S(k) (higher =
    earlier event), used for C-index, td-AUC and balanced accuracy.

    Extra config keys: n_bins (default 4), alpha (default 0.0).
    """

    def __init__(self, cfg: Mapping[str, Any]) -> None:
        super().__init__(cfg)
        self.n_bins = int(self.cfg.get("n_bins", 4))
        self.alpha = float(self.cfg.get("alpha", 0.0))
        if self.n_bins < 2:
            raise ValueError("n_bins must be >= 2")
        self.inner_edges: Optional[np.ndarray] = None

    @property
    def output_dim(self) -> int:
        return self.n_bins

    def fit(self, train_targets: Mapping[str, np.ndarray]) -> Dict[str, Any]:
        t = np.asarray(train_targets["time"], dtype=np.float64)
        e = np.asarray(train_targets["event"]).astype(bool)
        if e.sum() < self.n_bins:
            raise ValueError(f"need at least n_bins={self.n_bins} events in the training split to define the bins")
        q = np.quantile(t[e], np.arange(1, self.n_bins) / self.n_bins)
        self.inner_edges = np.asarray(q, dtype=np.float64)
        return {"time_bins_inner_edges": self.inner_edges.tolist(), "n_bins": self.n_bins, "alpha": self.alpha}

    def bin_index(self, time: Any) -> np.ndarray:
        """Bin k holds times in [edge_{k-1}, edge_k) with edge_{-1} = 0, edge_{K-1} = inf."""
        if self.inner_edges is None:
            raise RuntimeError("SurvivalNLLTask.fit must be called on the training targets first")
        return np.searchsorted(self.inner_edges, np.asarray(time, dtype=np.float64), side="right")

    def loss(self, outputs: Any, targets: Mapping[str, Any]) -> Any:
        import torch

        from pathfusion.train.losses import nll_surv_loss

        time = targets["time"]
        time = time.detach().cpu().numpy() if isinstance(time, torch.Tensor) else np.asarray(time)
        bins = torch.as_tensor(self.bin_index(time), device=outputs.device)
        return nll_surv_loss(outputs.reshape(outputs.shape[0], -1), bins, targets["event"], alpha=self.alpha)

    def null_loss(self, targets: Mapping[str, np.ndarray],
                  train_targets: Mapping[str, np.ndarray]) -> Optional[float]:
        """NLL of the feature-free model: per-bin hazard = training events in the bin /
        training patients at risk at its start (censored patients survive their bin)."""
        import torch

        b = self.bin_index(train_targets["time"])
        e = np.asarray(train_targets["event"]).astype(bool)
        h = np.array([(e & (b == k)).sum() / max(int((b >= k).sum()), 1) for k in range(self.n_bins)])
        h = np.clip(h, 1e-6, 1 - 1e-6)
        logits = torch.as_tensor(np.log(h / (1 - h)), dtype=torch.float64).expand(len(targets["time"]), -1)
        return float(self.loss(logits, {k: torch.as_tensor(v) for k, v in targets.items()}))

    def risk(self, outputs: np.ndarray) -> np.ndarray:
        logits = np.asarray(outputs, dtype=np.float64).reshape(len(outputs), -1)
        surv = np.cumprod(1.0 / (1.0 + np.exp(logits)), axis=1)   # 1 - sigmoid(l) = sigmoid(-l)
        return -surv.sum(axis=1)

    def attribution_target(self, outputs: Any) -> Any:
        import torch

        return -torch.cumprod(torch.sigmoid(-outputs.reshape(-1)), dim=0).sum()

    def evaluate(self, predictions: np.ndarray, targets: Mapping[str, np.ndarray],
                 reference: Optional[Mapping[str, np.ndarray]] = None,
                 threshold: Optional[float] = None) -> Dict[str, float]:
        return super().evaluate(self.risk(predictions), targets, reference=reference, threshold=threshold)
