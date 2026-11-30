"""LLM agent proposer: interface only (not implemented yet).

Contract for a future implementation:
  inputs   the history table (CV metrics only), the search space, the PolicySpec
           (whose ``extra`` holds prompt templates and output schema)
  outputs  a ProposerOutput whose proposals and decisions carry a written
           rationale, exactly like StagedRules
  rules    stateless given (history, space, policy, LLM client + seed); every
           prompt and raw response is appended to the history directory so
           the trajectory can be audited and replayed
"""

from __future__ import annotations

from pathfusion.registry import register
from pathfusion.search.history import History
from pathfusion.search.policy import PolicySpec
from pathfusion.search.proposers.base import Proposer, ProposerOutput
from pathfusion.search.space import SearchSpace


@register("proposer", "llm_agent")
class LLMAgent(Proposer):
    name = "llm_agent"

    def __init__(self, client=None) -> None:
        self.client = client  # pathfusion.search.llm.LLMClient

    def propose(self, history: History, space: SearchSpace, policy: PolicySpec) -> ProposerOutput:
        raise NotImplementedError("LLM agent proposer is an interface for later work")
