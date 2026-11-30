"""PolicySpec: the complete behaviour of a proposer.

Everything a proposer decides with (stages, decision rule, thresholds,
simplicity orders, budget; later prompt templates for an LLM proposer) lives
in one YAML file. Improving a proposer (e.g. by a meta-optimizer) means
changing that file, never the code. Versions are git commits; each search
stores the policy content and its sha256.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

import yaml


@dataclass
class PolicySpec:
    name: str
    metric: str = "best/val_c_index"          # per-fold metric aggregated by the runner
    higher_is_better: bool = True
    rule: str = "one_se"                       # decision rule among candidates
    stages: List[str] = field(default_factory=lambda: ["S1", "S1b", "S2", "S3", "S3b", "S4"])
    simplicity: Dict[str, List[str]] = field(default_factory=dict)  # dimension -> names, simplest first
    max_trials: int = 80
    max_failures_per_trial: int = 2
    max_concurrent_trials: int = 0             # trial jobs running at once per step; 0 = no limit
    extra: Dict[str, Any] = field(default_factory=dict)              # proposer-specific settings

    @classmethod
    def load(cls, path: str | Path) -> "PolicySpec":
        return cls(**yaml.safe_load(Path(path).read_text()))

    def to_dict(self) -> Dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}

    def sha256(self) -> str:
        return hashlib.sha256(yaml.safe_dump(self.to_dict(), sort_keys=True).encode()).hexdigest()

    def rank(self, dimension: str, name: str) -> int:
        order = self.simplicity.get(dimension, [])
        return order.index(name) if name in order else len(order)
