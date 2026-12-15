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

from hbllm.runtime.providers.action import (
    ActionIntent,
    ExecutionResult,
    ExecutionStatus,
    parse_positive_backend_acknowledgement,
)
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
        precondition_verifier: Callable[[ActionIntent], bool | tuple[bool, str]] | None = None,
        allow_legacy_string_ack: bool = False,
    ) -> None:
        self._provider_id = provider_id
        self._executor = executor
        self._allow_simulation = bool(allow_simulation)
        self._authority_verifier = authority_verifier
        self._precondition_verifier = precondition_verifier
        self._allow_legacy_string_ack = bool(allow_legacy_string_ack)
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

        if not isinstance(intent.target, str) or not intent.target.strip():
            return ExecutionResult(
                success=False,
                action_type=intent.action_type,
                execution_status=ExecutionStatus.FAILED,
                error=f"Missing target for system action '{intent.action_type}'",
                duration_ms=(time.perf_counter() - start_time) * 1000.0,
                provider_id=self._provider_id,
            )

        if intent.preconditions:
            if self._precondition_verifier is None:
                return ExecutionResult(
                    success=False,
                    action_type=intent.action_type,
                    execution_status=ExecutionStatus.FAILED,
                    error=(
                        f"Unverified preconditions for '{intent.action_type}': "
                        f"{intent.preconditions}"
                    ),
                    duration_ms=(time.perf_counter() - start_time) * 1000.0,
                    provider_id=self._provider_id,
                )
            try:
                pre_out = self._precondition_verifier(intent)
                if pre_out is True:
                    pre_ok, pre_reason = True, ""
                elif isinstance(pre_out, tuple) and len(pre_out) >= 1 and pre_out[0] is True:
                    pre_ok, pre_reason = True, ""
                elif isinstance(pre_out, tuple) and len(pre_out) >= 2:
                    pre_ok, pre_reason = False, str(pre_out[1])
                else:
                    pre_ok, pre_reason = False, "precondition verifier did not return strict True"
            except Exception as exc:
                pre_ok, pre_reason = False, str(exc)
            if not pre_ok:
                return ExecutionResult(
                    success=False,
                    action_type=intent.action_type,
                    execution_status=ExecutionStatus.FAILED,
                    error=(
                        f"Preconditions not satisfied for '{intent.action_type}'"
                        f"{': ' + pre_reason if pre_reason else ''}"
                    ),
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
                if auth_out is True:
                    auth_ok, auth_reason = True, ""
                elif isinstance(auth_out, tuple) and len(auth_out) >= 1 and auth_out[0] is True:
                    auth_ok, auth_reason = True, ""
                elif isinstance(auth_out, tuple) and len(auth_out) >= 2:
                    auth_ok, auth_reason = False, str(auth_out[1])
                else:
                    auth_ok, auth_reason = False, "authority verifier did not return strict True"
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

        if is_privileged and self._authority_verifier is None:
            return ExecutionResult(
                success=False,
                action_type=intent.action_type,
                execution_status=ExecutionStatus.FAILED,
                error=(
                    f"Unauthorized privileged action '{intent.action_type}': "
                    "no runtime authority_verifier bound to verify credentials"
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
                execution_status=ExecutionStatus.UNKNOWN,
                error=(
                    f"System executor timed out for '{intent.action_type}'; "
                    "external side-effect outcome unknown"
                ),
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

        status, simulated_flag, observed_effect, ack_err = parse_positive_backend_acknowledgement(
            out,
            adapter_label="System executor",
            allow_legacy_string_ack=self._allow_legacy_string_ack,
        )
        if status != ExecutionStatus.EXECUTED:
            return ExecutionResult(
                success=False,
                action_type=intent.action_type,
                actual_effect=observed_effect,
                execution_status=status,
                simulated=simulated_flag,
                side_effects_observed=[],
                error=ack_err
                or f"System executor did not confirm execution of '{intent.action_type}'",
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
