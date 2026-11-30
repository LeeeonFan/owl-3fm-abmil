"""Provider-independent LLM client interface (no implementation yet)."""

from __future__ import annotations

from typing import Protocol


class LLMClient(Protocol):
    def complete(self, system: str, prompt: str, *, seed: int, max_tokens: int) -> str:
        """Return the model's text response. Implementations must log requests/responses."""
        ...
