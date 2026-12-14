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

from hbllm.runtime.providers.action import ActionIntent, ExecutionResult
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
    ) -> None:
        self._provider_id = provider_id
        self._backend = backend
        self._synthesizer = synthesizer
        self._require_backend = require_backend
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
                error=f"TTSActionAdapter cannot handle action type '{intent.action_type}'",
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
            if self._require_backend:
                return ExecutionResult(
                    success=False,
                    action_type=intent.action_type,
                    error="Unavailable TTS backend: no synthesizer attached",
                    duration_ms=(time.perf_counter() - start_time) * 1000.0,
                    provider_id=self._provider_id,
                )
            effect = f"Simulated speech utterance ({len(text)} chars): '{text}'"
        else:
            try:
                out = self._synthesizer(text, intent)
                if asyncio.iscoroutine(out):
                    out = await out
            except Exception as exc:
                return ExecutionResult(
                    success=False,
                    action_type=intent.action_type,
                    error=f"TTS synthesizer backend failed: {exc}",
                    duration_ms=(time.perf_counter() - start_time) * 1000.0,
                    provider_id=self._provider_id,
                )
            effect = (
                str(out) if out is not None else f"Synthesized speech ({len(text)} chars): '{text}'"
            )

        self.speech_history.append(text)
        if len(self.speech_history) > _MAX_SPEECH_HISTORY:
            del self.speech_history[: len(self.speech_history) - _MAX_SPEECH_HISTORY]
        duration_ms = (time.perf_counter() - start_time) * 1000.0

        return ExecutionResult(
            success=True,
            action_type=intent.action_type,
            actual_effect=effect,
            side_effects_observed=[effect] if self._synthesizer is not None else [],
            duration_ms=duration_ms,
            provider_id=self._provider_id,
        )
