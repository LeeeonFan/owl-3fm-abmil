"""Task interface: what a label is, how to load a cohort, train and evaluate.

Everything task-specific that the training, search and inference code needs
goes through this interface, so those parts never mention a dataset by name.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar, Dict, Hashable, Mapping, Optional, Sequence

import numpy as np

from pathfusion.data.manifest import Cohort, PatientRecord, load_cohort


class Task(ABC):
    #: "survival" | "classification" | "regression"
    label_type: ClassVar[str]
    #: name of the metric used for model selection
    primary_metric: ClassVar[str]
    higher_is_better: ClassVar[bool] = True

    def __init__(self, cfg: Mapping[str, Any]) -> None:
        self.cfg = dict(cfg)
        self.name: str = self.cfg["name"]

    # ----------------------------------------------------------------- labels
    @property
    @abstractmethod
    def label_columns(self) -> Dict[str, str]:
        """Logical label name -> manifest column."""

    @abstractmethod
    def parse_labels(self, raw: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        """Typed, validated labels for one patient (None if unlabeled)."""

    @abstractmethod
    def stratum(self, labels: Mapping[str, Any]) -> Hashable:
        """Value used to stratify cross-validation folds."""

    @property
    @abstractmethod
    def output_dim(self) -> int:
        """Number of model outputs per patient."""

    # ------------------------------------------------------------------- data
    def load_cohort(self) -> Cohort:
        return load_cohort(
            self.cfg["manifest"],
            columns=self.cfg.get("columns"),
            filters=self.cfg.get("filters"),
            parse_labels=self.parse_labels,
            label_columns=self.label_columns,
        )

    @abstractmethod
    def targets(self, patients: Sequence[PatientRecord]) -> Dict[str, np.ndarray]:
        """Stack labels of ``patients`` into arrays (order preserved)."""

    # -------------------------------------------------------- train / evaluate
    @abstractmethod
    def loss(self, outputs: Any, targets: Mapping[str, Any]) -> Any:
        """Differentiable training loss for a batch of patients."""

    def fit(self, train_targets: Mapping[str, np.ndarray]) -> Dict[str, Any]:
        """Fit label-dependent task state on the training split (e.g. time bins);
        returns that state (stored with the checkpoint). Default: none."""
        return {}

    def risk(self, outputs: np.ndarray) -> np.ndarray:
        """(n,) score per patient from the model outputs (default: first output)."""
        return np.asarray(outputs, dtype=np.float64)[:, 0]

    def null_loss(self, targets: Mapping[str, np.ndarray],
                  train_targets: Mapping[str, np.ndarray]) -> Optional[float]:
        """Loss of a model that ignores the features (reference for the loss curves);
        None if the task has no such reference."""
        return None

    def attribution_target(self, outputs: Any) -> Any:
        """Scalar explained by attribution methods (default: first output)."""
        return outputs.reshape(-1)[0]

    @abstractmethod
    def evaluate(
        self,
        predictions: np.ndarray,
        targets: Mapping[str, np.ndarray],
        reference: Optional[Mapping[str, np.ndarray]] = None,
        threshold: Optional[float] = None,
    ) -> Dict[str, float]:
        """Metrics; ``reference`` is the training-set targets when needed and
        ``threshold`` a decision threshold fitted on training predictions."""
