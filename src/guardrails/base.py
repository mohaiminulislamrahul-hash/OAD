"""Shared interface for input and output guardrails."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Mapping

from pydantic import BaseModel

if TYPE_CHECKING:
    from src.agents.state import AgentState


class GuardrailResult(BaseModel):
    """Outcome of one guardrail check."""

    passed: bool
    reason: str = ""
    sanitized_text: str | None = None

    @classmethod
    def ok(cls, sanitized_text: str | None = None) -> "GuardrailResult":
        return cls(passed=True, sanitized_text=sanitized_text)

    @classmethod
    def block(cls, reason: str, sanitized_text: str | None = None) -> "GuardrailResult":
        return cls(passed=False, reason=reason, sanitized_text=sanitized_text)


class Guardrail(ABC):
    """Base class for all input and output guardrails."""

    @property
    def name(self) -> str:
        return type(self).__name__

    @abstractmethod
    def check(self, state: "AgentState | Mapping[str, Any]") -> GuardrailResult:
        """Check the current agent state."""


class PassThroughGuardrail(Guardrail):
    """No-op implementation for tests."""

    def check(self, state: "AgentState | Mapping[str, Any]") -> GuardrailResult:
        return GuardrailResult.ok()
