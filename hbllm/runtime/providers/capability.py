"""Provider Capability Declaration — HBLLM Cognitive Runtime.

Declarative capability manifests for perception, cognition, and action
providers.  The ``ProviderCapability`` is the first-class object that the
``ProviderRegistry`` indexes and the ``CognitiveBudgetEngine`` queries.

The key abstraction: the Cognitive Budget asks **"What capability do I need?"**
rather than **"Which model should I call?"**

Example::

    capability = ProviderCapability(
        provider_id="whisper_small",
        provider_type="perception",
        capabilities=["transcribe_speech", "detect_language"],
        modalities=["audio"],
        latency_profile="low",
        quality_profile="medium",
        memory_requirement_mb=500,
        hardware_requirements=["cpu"],
        requires_network=False,
    )
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ProviderCapability(BaseModel):
    """Immutable declarative capability manifest for any provider."""

    model_config = ConfigDict(frozen=True)

    provider_id: str
    provider_type: Literal["perception", "cognition", "action"]

    # Capabilities — what this provider can DO
    capabilities: list[str] = Field(default_factory=list)
    modalities: list[str] = Field(default_factory=list)

    # Performance profiles — for Cognitive Budget decisions
    latency_profile: Literal["very_low", "low", "medium", "high", "variable"] = "medium"
    quality_profile: Literal["low", "medium", "high", "very_high"] = "medium"
    risk_profile: Literal["none", "low", "medium", "high"] = "none"

    # Resource requirements
    memory_requirement_mb: int = Field(default=0, ge=0)
    hardware_requirements: list[str] = Field(default_factory=list)

    # Operational constraints
    requires_network: bool = False
    precision: str = ""

    # Cost profiles — for budget engine
    energy_cost: float = Field(default=0.0, ge=0.0, le=1.0)
    monetary_cost: float = Field(default=0.0, ge=0.0)

    # Capacity
    max_input_tokens: int | None = Field(default=None, ge=0)
    max_concurrent: int = Field(default=1, ge=1)

    @field_validator("provider_id")
    @classmethod
    def _validate_provider_id(cls, value: str) -> str:
        clean = value.strip()
        if not clean:
            raise ValueError("provider_id must be non-empty")
        return clean

    @field_validator("capabilities", "modalities", "hardware_requirements")
    @classmethod
    def _dedup_preserve_order(cls, items: list[str]) -> list[str]:
        return list(dict.fromkeys(str(item) for item in items if str(item)))

    def supports_capability(self, capability: str) -> bool:
        """Check if this provider supports a specific capability."""
        return capability in self.capabilities

    def supports_modality(self, modality: str) -> bool:
        """Check if this provider supports a specific modality."""
        return modality in self.modalities
