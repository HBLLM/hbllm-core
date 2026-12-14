"""System Action Adapter — concrete ActionProvider for OS, digital, and environment operations.

Executes ActionIntent requests with strict authorization checks, sandboxing,
and safety constraint enforcement.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from typing import Any

from hbllm.runtime.providers.action import ActionIntent, ExecutionResult
from hbllm.runtime.providers.capability import ProviderCapability

logger = logging.getLogger(__name__)

_SAFE_LOCAL_ACTIONS = frozenset({"notify", "log_event"})
_PRIVILEGED_ACTIONS = frozenset({"run_command", "delete_file", "system_command", "file_operation"})
_ALLOWED_ACTIONS = _SAFE_LOCAL_ACTIONS | _PRIVILEGED_ACTIONS
_MAX_HISTORY = 256


class SystemActionAdapter:
    """Concrete ActionProvider for digital, OS, and notification actions."""

    def __init__(
        self,
        provider_id: str = "system_action",
        *,
        executor: Callable[[ActionIntent], Any] | None = None,
    ) -> None:
        self._provider_id = provider_id
        self._executor = executor
        self.executed_commands: list[dict[str, Any]] = []

    @property
    def capability(self) -> ProviderCapability:
        """Declarative capability manifest for system action execution."""
        return ProviderCapability(
            provider_id=self._provider_id,
            provider_type="action",
            capabilities=list(sorted(_ALLOWED_ACTIONS)),
            modalities=["digital"],
            latency_profile="low",
            quality_profile="high",
            risk_profile="medium",
            hardware_requirements=["cpu"],
            requires_network=False,
        )

    async def initialize(self) -> None:
        """Initialize system executor."""
        logger.info("Initialized SystemActionAdapter (%s)", self._provider_id)

    async def shutdown(self) -> None:
        """Release system executor resources."""
        logger.info("Shutdown SystemActionAdapter (%s)", self._provider_id)

    def _append_history(self, entry: dict[str, Any]) -> None:
        self.executed_commands.append(entry)
        if len(self.executed_commands) > _MAX_HISTORY:
            del self.executed_commands[: len(self.executed_commands) - _MAX_HISTORY]

    async def execute(self, intent: ActionIntent) -> ExecutionResult:
        """Execute system action intent with authorization, handler, and capability validation."""
        start_time = time.perf_counter()

        if intent.action_type not in _ALLOWED_ACTIONS:
            return ExecutionResult(
                success=False,
                action_type=intent.action_type,
                error=f"Unsupported system action '{intent.action_type}'",
                duration_ms=(time.perf_counter() - start_time) * 1000.0,
                provider_id=self._provider_id,
            )

        is_privileged = intent.action_type in _PRIVILEGED_ACTIONS
        if is_privileged and intent.authorization not in ("admin", "safety_override"):
            return ExecutionResult(
                success=False,
                action_type=intent.action_type,
                error=(
                    f"Unauthorized action intent '{intent.action_type}': "
                    f"requires admin or safety_override authorization, got '{intent.authorization}'"
                ),
                duration_ms=(time.perf_counter() - start_time) * 1000.0,
                provider_id=self._provider_id,
            )

        if is_privileged and self._executor is None:
            return ExecutionResult(
                success=False,
                action_type=intent.action_type,
                error=(
                    f"Unavailable backend for privileged action '{intent.action_type}': "
                    "no OS/system executor attached"
                ),
                duration_ms=(time.perf_counter() - start_time) * 1000.0,
                provider_id=self._provider_id,
            )

        observed_effect: str
        if self._executor is not None:
            try:
                out = self._executor(intent)
                if asyncio.iscoroutine(out):
                    out = await out
            except Exception as exc:
                return ExecutionResult(
                    success=False,
                    action_type=intent.action_type,
                    error=f"System executor failed for '{intent.action_type}': {exc}",
                    duration_ms=(time.perf_counter() - start_time) * 1000.0,
                    provider_id=self._provider_id,
                )
            observed_effect = (
                str(out)
                if out is not None
                else f"Executed {intent.action_type} on target '{intent.target or 'local'}'"
            )
            mode = "executed"
        else:
            observed_effect = (
                f"Executed {intent.action_type} on target '{intent.target or 'local'}'"
            )
            mode = "telemetry"

        self._append_history(
            {
                "type": intent.action_type,
                "target": intent.target,
                "parameters": dict(intent.parameters),
                "mode": mode,
                "time": time.time(),
            }
        )

        duration_ms = (time.perf_counter() - start_time) * 1000.0
        return ExecutionResult(
            success=True,
            action_type=intent.action_type,
            actual_effect=observed_effect,
            side_effects_observed=[observed_effect],
            duration_ms=duration_ms,
            provider_id=self._provider_id,
        )
