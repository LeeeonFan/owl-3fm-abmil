"""Meta-optimizer interface for improving proposers (recursive self-improvement).

A meta-optimizer reads finished search trajectories and proposes a changed
PolicySpec (committed to git). It never edits code and never sees test metrics; a new
policy is accepted only if it beats the old one on held-out tasks/searches
under the same trial budget. Not implemented yet.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

from pathfusion.search.history import History
from pathfusion.search.policy import PolicySpec


class MetaOptimizer(ABC):
    @abstractmethod
    def improve(self, policy: PolicySpec, trajectories: Sequence[History]) -> PolicySpec:
        """Return an improved PolicySpec."""
