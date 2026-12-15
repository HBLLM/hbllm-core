"""Cognition Provider Protocol — HBLLM Cognitive Runtime.

Cognition providers reason about evidence and state.  The interface
is NOT prompt-based — it receives structured ``CognitionRequest``
objects so that:

- A local LLM can translate the request into a prompt.
- A symbolic reasoner can process it without an LLM.
- A remote model can receive a transformed representation.

This keeps HBLLM cognition independent of LLM prompting.

Architecture::

    CognitionRequest
        ├── local 3B LLM
        ├── local VLM
        ├── symbolic reasoner
        ├── planning engine
        └── cloud LLM

The provider should not determine the cognitive interface.
"""

from __future__ import annotations

import math
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field, field_validator

from hbllm.runtime.providers.capability import ProviderCapability

# ═══════════════════════════════════════════════════════════════════════════
# Request & Response Types
# ═══════════════════════════════════════════════════════════════════════════


class CognitionRequest(BaseModel):
    """Structured cognition request — NOT a prompt string.

    Encapsulates everything a cognition provider needs to reason,
    independent of the underlying implementation (LLM, VLM,
    symbolic, mathematical).
    """

    intent: str = ""
    cognitive_state_summary: dict[str, Any] = Field(default_factory=dict)
    evidence_refs: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    goals: list[str] = Field(default_factory=list)
    latency_budget_ms: int = Field(default=3000, ge=0)
    reasoning_budget_tokens: int = Field(default=2048, ge=0)
    output_schema: dict[str, Any] | None = None

    @field_validator("latency_budget_ms", "reasoning_budget_tokens", mode="before")
    @classmethod
    def _reject_bool_budgets(cls, v: Any) -> Any:
        if isinstance(v, bool):
            raise ValueError("Budget field must be an int, not bool")
        return v


class ThoughtResult(BaseModel):
    """Result from any cognition provider.

    Captures the conclusion, confidence, reasoning trace, and
    resource usage — regardless of whether the provider was a
    local LLM, VLM, symbolic reasoner, or cloud API.
    """

    conclusion: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    reasoning_trace: list[str] = Field(default_factory=list)
    evidence_produced: list[str] = Field(default_factory=list)
    tokens_used: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    provider_id: str = ""

    @field_validator("tokens_used", mode="before")
    @classmethod
    def _reject_bool_tokens(cls, v: Any) -> Any:
        if isinstance(v, bool):
            raise ValueError("tokens_used must be an int, not bool")
        return v

    @field_validator("confidence", "latency_ms", mode="before")
    @classmethod
    def _validate_finite_float(cls, v: Any) -> Any:
        if isinstance(v, bool):
            raise ValueError("Metric field must be float, not bool")
        if isinstance(v, (int, float)) and not math.isfinite(float(v)):
            raise ValueError(f"Metric field must be finite, got {v}")
        return v


# ═══════════════════════════════════════════════════════════════════════════
# Protocol
# ═══════════════════════════════════════════════════════════════════════════


@runtime_checkable
class CognitionProvider(Protocol):
    """Reasoning provider — local LLM, VLM, symbolic reasoner, or cloud API.

    Receives structured ``CognitionRequest`` objects rather than
    raw prompts, keeping HBLLM cognition independent of LLM
    prompting conventions.

    A local LLM implementation would translate the request into
    a prompt.  A symbolic reasoner could process it directly.
    A remote model could receive a transformed representation.
    """

    @property
    def capability(self) -> ProviderCapability:
        """Declarative capability manifest for this provider."""
        ...

    async def reason(self, request: CognitionRequest) -> ThoughtResult:
        """Perform a reasoning operation.

        Args:
            request: Structured cognition request with intent,
                evidence refs, constraints, goals, and budgets.

        Returns:
            ThoughtResult with conclusion, confidence, and trace.
        """
        ...

    async def initialize(self) -> None:
        """Initialize provider resources (load model, etc.)."""
        ...

    async def shutdown(self) -> None:
        """Release provider resources."""
        ...
