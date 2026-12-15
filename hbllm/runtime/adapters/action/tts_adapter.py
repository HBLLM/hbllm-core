"""TTS Action Adapter — concrete ActionProvider wrapping speech synthesis.

Executes structured ActionIntent requests with safety boundaries (e.g. max volume,
utterance length) and produces ExecutionResult outputs.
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
_MAX_SPEECH_HISTORY = 256


class TTSActionAdapter:
    """Concrete ActionProvider for text-to-speech synthesis."""

    def __init__(
        self,
        provider_id: str = "piper_tts",
        backend: str = "kokoro",
        *,
        synthesizer: Callable[[str, ActionIntent], Any] | None = None,
        require_backend: bool = False,
        allow_simulation: bool = False,
        authority_verifier: Callable[[ActionIntent], bool | tuple[bool, str]] | None = None,
        precondition_verifier: Callable[[ActionIntent], bool | tuple[bool, str]] | None = None,
        allow_legacy_string_ack: bool = False,
    ) -> None:
        self._provider_id = provider_id
        self._backend = backend
        self._synthesizer = synthesizer
        self._require_backend = require_backend
        self._allow_simulation = bool(allow_simulation) and not bool(require_backend)
        self._authority_verifier = authority_verifier
        self._precondition_verifier = precondition_verifier
        self._allow_legacy_string_ack = bool(allow_legacy_string_ack)
        self.speech_history: list[str] = []

    @property
    def capability(self) -> ProviderCapability:
        """Declarative capability manifest for speech synthesis."""
        return ProviderCapability(
            provider_id=self._provider_id,
            provider_type="action",
            capabilities=["speak", "voice_synthesis", "audio_feedback"],
            modalities=["audio"],
            latency_profile="very_low",
            quality_profile="high",
            risk_profile="none",
            memory_requirement_mb=250,
            hardware_requirements=["cpu"],
            requires_network=False,
        )

    async def initialize(self) -> None:
        """Initialize TTS audio output resources."""
        logger.info(
            "Initialized TTSActionAdapter (%s, backend=%s)", self._provider_id, self._backend
        )

    async def shutdown(self) -> None:
        """Release TTS audio resources."""
        logger.info("Shutdown TTSActionAdapter (%s)", self._provider_id)

    async def execute(self, intent: ActionIntent) -> ExecutionResult:
        """Execute speech action intent with strict constraint and backend validation."""
        start_time = time.perf_counter()

        if intent.action_type != "speak":
            return ExecutionResult(
                success=False,
                action_type=intent.action_type,
                execution_status=ExecutionStatus.FAILED,
                error=f"TTSActionAdapter cannot handle action type '{intent.action_type}'",
                duration_ms=(time.perf_counter() - start_time) * 1000.0,
                provider_id=self._provider_id,
            )

        if intent.preconditions:
            if self._precondition_verifier is None:
                return ExecutionResult(
                    success=False,
                    action_type=intent.action_type,
                    execution_status=ExecutionStatus.FAILED,
                    error=f"Unverified preconditions for 'speak': {intent.preconditions}",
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
                        "Preconditions not satisfied for 'speak'"
                        f"{': ' + pre_reason if pre_reason else ''}"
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
                        f"Authority verification denied 'speak'"
                        f"{': ' + auth_reason if auth_reason else ''}"
                    ),
                    duration_ms=(time.perf_counter() - start_time) * 1000.0,
                    provider_id=self._provider_id,
                )

        raw_text = intent.parameters.get("text", "")
        if not isinstance(raw_text, str) or not raw_text.strip():
            return ExecutionResult(
                success=False,
                action_type=intent.action_type,
                error="No valid text parameter provided for speech action",
                duration_ms=(time.perf_counter() - start_time) * 1000.0,
                provider_id=self._provider_id,
            )
        text = raw_text

        for constraint in intent.safety_constraints:
            if not isinstance(constraint, str):
                return ExecutionResult(
                    success=False,
                    action_type=intent.action_type,
                    error=f"Invalid non-string safety constraint: {constraint!r}",
                    duration_ms=(time.perf_counter() - start_time) * 1000.0,
                    provider_id=self._provider_id,
                )
            if constraint.startswith("max_chars="):
                raw_limit = constraint.split("=", 1)[1].strip()
                try:
                    max_chars = int(raw_limit)
                except ValueError as exc:
                    return ExecutionResult(
                        success=False,
                        action_type=intent.action_type,
                        error=f"Invalid max_chars constraint '{constraint}': {exc}",
                        duration_ms=(time.perf_counter() - start_time) * 1000.0,
                        provider_id=self._provider_id,
                    )
                if max_chars <= 0:
                    return ExecutionResult(
                        success=False,
                        action_type=intent.action_type,
                        error=f"max_chars constraint must be > 0, got {max_chars}",
                        duration_ms=(time.perf_counter() - start_time) * 1000.0,
                        provider_id=self._provider_id,
                    )
                if len(text) > max_chars:
                    if max_chars >= 4:
                        text = text[: max_chars - 3] + "..."
                    else:
                        text = text[:max_chars]

        if self._synthesizer is None:
            if self._allow_simulation:
                sim_effect = f"Simulated speech utterance ({len(text)} chars): '{text}'"
                return ExecutionResult(
                    success=False,
                    action_type=intent.action_type,
                    actual_effect=sim_effect,
                    error="Simulated speech execution: no TTS synthesizer backend attached",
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
                error="Unavailable TTS backend: no synthesizer attached",
                duration_ms=(time.perf_counter() - start_time) * 1000.0,
                provider_id=self._provider_id,
            )

        try:
            out = self._synthesizer(text, intent)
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
                error="TTS synthesizer backend timed out; audio output outcome unknown",
                duration_ms=(time.perf_counter() - start_time) * 1000.0,
                provider_id=self._provider_id,
            )
        except Exception as exc:
            return ExecutionResult(
                success=False,
                action_type=intent.action_type,
                execution_status=ExecutionStatus.FAILED,
                error=f"TTS synthesizer backend failed: {exc}",
                duration_ms=(time.perf_counter() - start_time) * 1000.0,
                provider_id=self._provider_id,
            )

        status, simulated_flag, effect, ack_err = parse_positive_backend_acknowledgement(
            out,
            adapter_label="TTS synthesizer backend",
            allow_legacy_string_ack=self._allow_legacy_string_ack,
        )
        if status != ExecutionStatus.EXECUTED:
            return ExecutionResult(
                success=False,
                action_type=intent.action_type,
                actual_effect=effect,
                execution_status=status,
                simulated=simulated_flag,
                side_effects_observed=[],
                error=ack_err or "TTS synthesizer backend did not confirm synthesis",
                duration_ms=(time.perf_counter() - start_time) * 1000.0,
                provider_id=self._provider_id,
            )

        self.speech_history.append(text)
        if len(self.speech_history) > _MAX_SPEECH_HISTORY:
            del self.speech_history[: len(self.speech_history) - _MAX_SPEECH_HISTORY]
        duration_ms = (time.perf_counter() - start_time) * 1000.0

        return ExecutionResult(
            success=True,
            action_type=intent.action_type,
            actual_effect=effect,
            execution_status=ExecutionStatus.EXECUTED,
            simulated=False,
            side_effects_observed=[effect],
            duration_ms=duration_ms,
            provider_id=self._provider_id,
        )
