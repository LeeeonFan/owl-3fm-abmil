"""Search history: every trial, every decision and its rationale (JSON lines).

This is the search trajectory: the record shown in the thesis and the data a
future meta-optimizer would learn from.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from pathfusion.search.space import TrialSpec

PENDING = ("submitted",)
FINISHED = ("done", "reused", "failed")


@dataclass
class TrialRecord:
    trial_id: str
    stage: str
    spec: Dict[str, Any]
    config_hash: str
    run_dir: str
    status: str = "submitted"          # submitted | done | reused | failed
    job_id: Optional[str] = None
    fold_metrics: List[float] = field(default_factory=list)
    mean: Optional[float] = None
    se: Optional[float] = None
    rationale: str = ""
    proposer: str = ""
    attempts: int = 1
    health: List[str] = field(default_factory=list)   # e.g. lr_too_high, not_converged, nan
    health_detail: str = ""
    created: float = field(default_factory=time.time)
    finished: Optional[float] = None

    @property
    def trial_spec(self) -> TrialSpec:
        return TrialSpec.from_dict(self.spec)

    @property
    def ok(self) -> bool:
        return self.status in ("done", "reused") and self.mean is not None and math.isfinite(self.mean)


@dataclass
class Decision:
    stage: str
    text: str
    chosen: Optional[Dict[str, Any]] = None
    time: float = field(default_factory=time.time)


class History:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.trials: Dict[str, TrialRecord] = {}
        self.decisions: List[Decision] = []
        if self.path.is_file():
            for line in self.path.read_text().splitlines():
                if not line.strip():
                    continue
                item = json.loads(line)
                if item["kind"] == "trial":
                    rec = TrialRecord(**item["data"])
                    self.trials[rec.trial_id] = rec  # later lines update earlier ones
                elif item["kind"] == "decision":
                    self.decisions.append(Decision(**item["data"]))

    def _append(self, kind: str, data: Dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as fh:
            fh.write(json.dumps({"kind": kind, "data": data}, default=str) + "\n")

    def put(self, rec: TrialRecord) -> None:
        self.trials[rec.trial_id] = rec
        self._append("trial", asdict(rec))

    def decide(self, stage: str, text: str, chosen: Optional[TrialSpec] = None) -> None:
        d = Decision(stage=stage, text=text, chosen=chosen.as_dict() if chosen else None)
        self.decisions.append(d)
        self._append("decision", asdict(d))

    def by_spec(self, spec: TrialSpec) -> Optional[TrialRecord]:
        key = spec.key()
        for rec in self.trials.values():
            if rec.trial_spec.key() == key:
                return rec
        return None

    def pending(self) -> List[TrialRecord]:
        return [r for r in self.trials.values() if r.status in PENDING]

    def n_trials(self) -> int:
        return len(self.trials)

    def table(self) -> List[Dict[str, Any]]:
        rows = []
        for r in sorted(self.trials.values(), key=lambda r: r.created):
            rows.append({"trial_id": r.trial_id, "stage": r.stage, "config": r.trial_spec.short(),
                         "status": r.status, "mean": r.mean, "se": r.se, "n_folds": len(r.fold_metrics),
                         "config_hash": r.config_hash, "job_id": r.job_id, "rationale": r.rationale})
        return rows
