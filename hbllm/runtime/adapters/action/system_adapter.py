"""System Action Adapter — concrete ActionProvider for OS, digital, and environment operations.

Executes ActionIntent requests with strict authorization checks, sandboxing,
and safety constraint enforcement.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable, Mapping
from typing import Any

from hbllm.runtime.providers.action import ActionIntent, ExecutionResult, ExecutionStatus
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
        allow_simulation: bool = False,
        authority_verifier: Callable[[ActionIntent], bool | tuple[bool, str]] | None = None,
    ) -> None:
        self._provider_id = provider_id
        self._executor = executor
        self._allow_simulation = bool(allow_simulation)
        self._authority_verifier = authority_verifier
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
                execution_status=ExecutionStatus.FAILED,
                error=f"Unsupported system action '{intent.action_type}'",
                duration_ms=(time.perf_counter() - start_time) * 1000.0,
                provider_id=self._provider_id,
            )

        is_privileged = intent.action_type in _PRIVILEGED_ACTIONS
        if is_privileged and intent.authorization not in ("admin", "safety_override"):
            return ExecutionResult(
                success=False,
                action_type=intent.action_type,
                execution_status=ExecutionStatus.FAILED,
                error=(
                    f"Unauthorized action intent '{intent.action_type}': "
                    f"requires admin or safety_override authorization, got '{intent.authorization}'"
                ),
                duration_ms=(time.perf_counter() - start_time) * 1000.0,
                provider_id=self._provider_id,
            )

        if self._authority_verifier is not None:
            try:
                auth_out = self._authority_verifier(intent)
                if isinstance(auth_out, tuple):
                    auth_ok, auth_reason = bool(auth_out[0]), str(auth_out[1])
                else:
                    auth_ok, auth_reason = bool(auth_out), ""
            except Exception as exc:
                auth_ok, auth_reason = False, str(exc)
            if not auth_ok:
                return ExecutionResult(
                    success=False,
                    action_type=intent.action_type,
                    execution_status=ExecutionStatus.FAILED,
                    error=(
                        f"Authority verification denied '{intent.action_type}'"
                        f"{': ' + auth_reason if auth_reason else ''}"
                    ),
                    duration_ms=(time.perf_counter() - start_time) * 1000.0,
                    provider_id=self._provider_id,
                )

        if self._executor is None:
            if not is_privileged and self._allow_simulation:
                sim_effect = (
                    f"Simulated {intent.action_type} on target '{intent.target or 'local'}'"
                )
                return ExecutionResult(
                    success=False,
                    action_type=intent.action_type,
                    actual_effect=sim_effect,
                    error=f"Simulated execution for '{intent.action_type}': no backend attached",
                    execution_status=ExecutionStatus.SIMULATED,
                    simulated=True,
                    side_effects_observed=[],
                    duration_ms=(time.perf_counter() - start_time) * 1000.0,
                    provider_id=self._provider_id,
                )
            return ExecutionResult(
                success=False,
                action_type=intent.action_type,
                execution_status=ExecutionStatus.UNAVAILABLE,
                simulated=False,
                side_effects_observed=[],
                error=(
                    f"Unavailable backend for {'privileged ' if is_privileged else ''}"
                    f"action '{intent.action_type}': no OS/system executor attached"
                ),
                duration_ms=(time.perf_counter() - start_time) * 1000.0,
                provider_id=self._provider_id,
            )

        try:
            out = self._executor(intent)
            if asyncio.iscoroutine(out):
                timeout_s = (
                    float(intent.max_duration_ms) / 1000.0
                    if intent.max_duration_ms and intent.max_duration_ms > 0
                    else None
                )
                out = await asyncio.wait_for(out, timeout=timeout_s)
        except TimeoutError:
            return ExecutionResult(
                success=False,
                action_type=intent.action_type,
                execution_status=ExecutionStatus.FAILED,
                error=f"System executor timed out for '{intent.action_type}'",
                duration_ms=(time.perf_counter() - start_time) * 1000.0,
                provider_id=self._provider_id,
            )
        except Exception as exc:
            return ExecutionResult(
                success=False,
                action_type=intent.action_type,
                execution_status=ExecutionStatus.FAILED,
                error=f"System executor failed for '{intent.action_type}': {exc}",
                duration_ms=(time.perf_counter() - start_time) * 1000.0,
                provider_id=self._provider_id,
            )

        if out is False:
            return ExecutionResult(
                success=False,
                action_type=intent.action_type,
                execution_status=ExecutionStatus.FAILED,
                error=f"System executor reported failure (False) for '{intent.action_type}'",
                duration_ms=(time.perf_counter() - start_time) * 1000.0,
                provider_id=self._provider_id,
            )
        if out is None:
            return ExecutionResult(
                success=False,
                action_type=intent.action_type,
                execution_status=ExecutionStatus.UNKNOWN,
                error=f"System executor returned indeterminate None for '{intent.action_type}'",
                duration_ms=(time.perf_counter() - start_time) * 1000.0,
                provider_id=self._provider_id,
            )
        if isinstance(out, Mapping):
            failed_flag = (
                out.get("success") is False
                or out.get("ok") is False
                or out.get("executed") is False
                or str(out.get("status", "")).strip().lower()
                in ("failed", "error", "denied", "unavailable", "unknown")
            )
            if failed_flag:
                err_detail = str(
                    out.get("error") or out.get("reason") or out.get("status") or "executor_failed"
                )
                status_val = (
                    ExecutionStatus.UNKNOWN
                    if str(out.get("status", "")).strip().lower() == "unknown"
                    else ExecutionStatus.FAILED
                )
                return ExecutionResult(
                    success=False,
                    action_type=intent.action_type,
                    execution_status=status_val,
                    error=f"System executor failed for '{intent.action_type}': {err_detail}",
                    duration_ms=(time.perf_counter() - start_time) * 1000.0,
                    provider_id=self._provider_id,
                )
            observed_effect = str(
                out.get("actual_effect")
                or out.get("effect")
                or out.get("message")
                or f"Executed {intent.action_type} on target '{intent.target or 'local'}'"
            ).strip()
        else:
            observed_effect = str(out).strip()
            if not observed_effect:
                return ExecutionResult(
                    success=False,
                    action_type=intent.action_type,
                    execution_status=ExecutionStatus.UNKNOWN,
                    error=f"System executor returned empty outcome for '{intent.action_type}'",
                    duration_ms=(time.perf_counter() - start_time) * 1000.0,
                    provider_id=self._provider_id,
                )

        self._append_history(
            {
                "type": intent.action_type,
                "target": intent.target,
                "parameters": dict(intent.parameters),
                "mode": ExecutionStatus.EXECUTED.value,
                "time": time.time(),
            }
        )

        duration_ms = (time.perf_counter() - start_time) * 1000.0
        return ExecutionResult(
            success=True,
            action_type=intent.action_type,
            actual_effect=observed_effect,
            execution_status=ExecutionStatus.EXECUTED,
            simulated=False,
            side_effects_observed=[observed_effect],
            duration_ms=duration_ms,
            provider_id=self._provider_id,
        )
