"""Action Provider Protocol — HBLLM Cognitive Runtime.

Action providers execute intents in the physical or digital world.
The interface uses structured ``ActionIntent`` objects with explicit
safety constraints, preconditions, and authorization — because
``"say hello"`` and ``"move robotic arm to position X"`` cannot
have the same risk model.

Architecture::

    ActionIntent
        ├── TTS provider
        ├── OS command provider
        ├── ROS2 provider
        ├── CAN bus provider
        └── notification provider

The same cognitive runtime produces intents.  Which action provider
executes them is a deployment detail.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field, model_validator

from hbllm.hcir.types import Provenance
from hbllm.runtime.providers.capability import ProviderCapability

# ═══════════════════════════════════════════════════════════════════════════
# Request & Response Types
# ═══════════════════════════════════════════════════════════════════════════


class ActionIntent(BaseModel):
    """Structured action request with safety model.

    Carries everything an action provider needs to execute safely:
    what to do, the expected effect, safety constraints, and
    authorization level.

    Attributes:
        action_type: What kind of action (``"speak"``, ``"move_arm"``,
            ``"send_notification"``, ``"run_command"``).
        target: What to act on (``"speaker_0"``, ``"arm_left"``,
            ``"user_123"``).
        parameters: Action-specific parameters.
        preconditions: Conditions that must be true before execution.
        expected_effect: What should change in the world state.
        safety_constraints: Limits on execution (force limits,
            speed limits, content filters).
        authorization: Permission level required (``"user"``,
            ``"admin"``, ``"safety_override"``).
        provenance: Why this action was requested (audit trail).
        max_duration_ms: Maximum time allowed for execution.
    """

    action_type: str = ""
    target: str = ""
    parameters: dict[str, Any] = Field(default_factory=dict)
    preconditions: list[str] = Field(default_factory=list)
    expected_effect: str = ""
    safety_constraints: list[str] = Field(default_factory=list)
    authorization: str = ""
    provenance: Provenance = Field(default_factory=Provenance)
    max_duration_ms: int = 5000


class ExecutionStatus(StrEnum):
    """Typed execution disposition returned by ActionProvider implementations."""

    EXECUTED = "executed"
    SIMULATED = "simulated"
    UNAVAILABLE = "unavailable"
    FAILED = "failed"
    UNKNOWN = "unknown"


class ExecutionResult(BaseModel):
    """Result from any action provider.

    Captures success/failure, actual effect, timing, and error
    details — regardless of whether the provider was TTS, OS,
    or robot motor control.

    Attributes:
        success: Whether the action completed successfully.
        action_type: Echo of the requested action type.
        actual_effect: What actually changed (may differ from expected).
        error: Error description if failed.
        duration_ms: Wall-clock duration in milliseconds.
        provider_id: Which provider executed this action.
        execution_status: Typed execution status (`executed`, `simulated`, `unavailable`, `failed`, `unknown`).
        simulated: True only when synthetic simulation was explicitly permitted and run.
        side_effects_observed: Non-empty only for verified/real side effects (empty for simulated/unavailable).
    """

    success: bool = False
    action_type: str = ""
    actual_effect: str = ""
    error: str = ""
    duration_ms: float = 0.0
    provider_id: str = ""
    execution_status: ExecutionStatus = ExecutionStatus.FAILED
    simulated: bool = False
    side_effects_observed: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_status_consistency(self) -> ExecutionResult:
        if self.execution_status == ExecutionStatus.EXECUTED:
            if not self.success:
                raise ValueError("ExecutionStatus.EXECUTED requires success=True")
            if self.simulated:
                raise ValueError("ExecutionStatus.EXECUTED cannot have simulated=True")
            if not (self.actual_effect or "").strip():
                raise ValueError("ExecutionStatus.EXECUTED requires non-empty actual_effect")
            if not self.side_effects_observed:
                raise ValueError(
                    "ExecutionStatus.EXECUTED requires non-empty side_effects_observed"
                )
        elif self.execution_status == ExecutionStatus.SIMULATED:
            if self.success:
                raise ValueError("ExecutionStatus.SIMULATED cannot report success=True")
            if not self.simulated:
                raise ValueError("ExecutionStatus.SIMULATED requires simulated=True")
            if self.side_effects_observed:
                raise ValueError("ExecutionStatus.SIMULATED must have empty side_effects_observed")
        else:
            if self.success:
                raise ValueError(
                    f"ExecutionStatus.{self.execution_status.value} cannot report success=True"
                )
            if self.simulated:
                raise ValueError(
                    f"ExecutionStatus.{self.execution_status.value} cannot have simulated=True"
                )
            if self.side_effects_observed:
                raise ValueError(
                    f"ExecutionStatus.{self.execution_status.value} must have empty side_effects_observed"
                )
        return self


def parse_positive_backend_acknowledgement(
    out: Any, *, adapter_label: str
) -> tuple[ExecutionStatus, bool, str, str]:
    """Validate backend return value under a strict positive-acknowledgement contract.

    Returns ``(execution_status, simulated, actual_effect, error_message)``.
    Never manufactures synthetic observed effect text when a backend omits confirmation.
    """
    from collections.abc import Mapping

    if out is False:
        return ExecutionStatus.FAILED, False, "", f"{adapter_label} reported failure (False)"
    if out is None:
        return ExecutionStatus.UNKNOWN, False, "", f"{adapter_label} returned indeterminate None"
    if isinstance(out, bool):
        return (
            ExecutionStatus.UNKNOWN,
            False,
            "",
            f"{adapter_label} returned bare bool without observed effect",
        )
    if isinstance(out, str):
        cleaned = out.strip()
        if not cleaned:
            return ExecutionStatus.UNKNOWN, False, "", f"{adapter_label} returned empty string"
        low = cleaned.lower()
        if low in ("false", "failed", "error", "denied", "unavailable", "rejected"):
            return (
                ExecutionStatus.FAILED,
                False,
                "",
                f"{adapter_label} reported failure string '{cleaned}'",
            )
        if low == "unknown":
            return ExecutionStatus.UNKNOWN, False, "", f"{adapter_label} returned unknown status"
        if low == "simulated" or low.startswith("simulated:"):
            return (
                ExecutionStatus.SIMULATED,
                True,
                cleaned,
                f"{adapter_label} reported simulated outcome",
            )
        return ExecutionStatus.EXECUTED, False, cleaned, ""

    if isinstance(out, Mapping):
        raw_status = str(out.get("status", "")).strip().lower()
        has_positive_flag = (
            out.get("success") is True
            or out.get("ok") is True
            or out.get("executed") is True
            or raw_status in ("executed", "ok", "succeeded", "completed")
        )
        has_negative_flag = (
            out.get("success") is False
            or out.get("ok") is False
            or out.get("executed") is False
            or raw_status in ("failed", "error", "denied", "unavailable", "rejected")
        )
        is_simulated = out.get("simulated") is True or raw_status == "simulated"

        if has_positive_flag and has_negative_flag:
            return (
                ExecutionStatus.UNKNOWN,
                False,
                "",
                f"{adapter_label} returned contradictory success and failure flags",
            )
        if is_simulated:
            if has_positive_flag:
                return (
                    ExecutionStatus.UNKNOWN,
                    False,
                    "",
                    f"{adapter_label} returned contradictory simulated and positive flags",
                )
            sim_effect = str(out.get("actual_effect") or out.get("effect") or "simulated").strip()
            return (
                ExecutionStatus.SIMULATED,
                True,
                sim_effect,
                f"{adapter_label} reported simulated execution",
            )
        if has_negative_flag:
            err_detail = str(
                out.get("error") or out.get("reason") or raw_status or "backend_failed"
            )
            return ExecutionStatus.FAILED, False, "", f"{adapter_label} failed: {err_detail}"
        if raw_status == "unknown":
            return (
                ExecutionStatus.UNKNOWN,
                False,
                "",
                f"{adapter_label} reported unknown execution status",
            )
        if not has_positive_flag:
            return (
                ExecutionStatus.UNKNOWN,
                False,
                "",
                f"{adapter_label} mapping lacked positive confirmation flag",
            )
        raw_effect = (
            out.get("actual_effect")
            if out.get("actual_effect") is not None
            else out.get("effect", out.get("output"))
        )
        effect_str = str(raw_effect).strip() if raw_effect is not None else ""
        if not effect_str:
            return (
                ExecutionStatus.UNKNOWN,
                False,
                "",
                f"{adapter_label} positive acknowledgement lacked observed effect",
            )
        return ExecutionStatus.EXECUTED, False, effect_str, ""

    return (
        ExecutionStatus.UNKNOWN,
        False,
        "",
        f"{adapter_label} returned unsupported acknowledgement type {type(out).__name__}",
    )


# ═══════════════════════════════════════════════════════════════════════════
# Protocol
# ═══════════════════════════════════════════════════════════════════════════


@runtime_checkable
class ActionProvider(Protocol):
    """Action execution — TTS, OS commands, robot motor control.

    ``"say hello"`` and ``"move robotic arm to position X"``
    cannot have the same risk model.  The ``ActionIntent``
    carries explicit safety constraints and authorization.

    The same cognitive runtime produces intents.  Which action
    provider executes them is a deployment detail:

    - Desktop: TTS + OS commands
    - Mobile: TTS + notifications
    - Robot: TTS + ROS2/CAN motor commands
    """

    @property
    def capability(self) -> ProviderCapability:
        """Declarative capability manifest for this provider."""
        ...

    async def execute(self, intent: ActionIntent) -> ExecutionResult:
        """Execute an action intent.

        Args:
            intent: Structured action request with safety model.

        Returns:
            ExecutionResult with success/failure and actual effect.
        """
        ...

    async def initialize(self) -> None:
        """Initialize provider resources."""
        ...

    async def shutdown(self) -> None:
        """Release provider resources."""
        ...
