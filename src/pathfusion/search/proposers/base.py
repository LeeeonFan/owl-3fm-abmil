"""Proposer interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from pathfusion.search.history import History
from pathfusion.search.policy import PolicySpec
from pathfusion.search.space import SearchSpace, TrialSpec


@dataclass
class Proposal:
    spec: TrialSpec
    stage: str
    rationale: str


@dataclass
class ProposerOutput:
    proposals: List[Proposal] = field(default_factory=list)
    decisions: List[Tuple[str, str, Optional[TrialSpec]]] = field(default_factory=list)  # (stage, text, chosen)
    done: bool = False
    best: Optional[TrialSpec] = None
    paused: bool = False    # all listed stages finished, later stages not yet enabled
    blocked: bool = False   # a stage had no usable candidate: stop for inspection


class Proposer(ABC):
    """Maps (history, space, policy) to the next trials.

    Must be a pure function of its inputs (no hidden state), see only CV
    metrics, and explain every proposal and decision in words.
    """

    name: str = "proposer"

    @abstractmethod
    def propose(self, history: History, space: SearchSpace, policy: PolicySpec) -> ProposerOutput:
        ...
