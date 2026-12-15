"""Speech Perception Adapter — concrete UnifiedPerceptionProvider wrapping Moonshine / Whisper.

Converts speech audio inputs into typed SpeechEvidence observations without coupling
the ASR models directly to HCIR.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from hbllm.hcir.types import Provenance
from hbllm.perception.providers.audio_evidence import (
    AcousticObservation,
    SpeechEvidence,
)
from hbllm.perception.providers.audio_types import TemporalSpan
from hbllm.perception.providers.moonshine_speech_provider import MoonshineSpeechProvider
from hbllm.perception.providers.provider_provenance import ProviderProvenance
from hbllm.runtime.providers.capability import ProviderCapability

logger = logging.getLogger(__name__)


class SpeechPerceptionAdapter:
    """Concrete perception adapter wrapping MoonshineSpeechProvider / Whisper.

    Conforms to ``UnifiedPerceptionProvider``.
    Produces ``SpeechEvidence`` instances that ``EvidenceNormalizer``
    converts to canonical ``PerceptualEvidenceNode`` objects.

    Usage::

        adapter = SpeechPerceptionAdapter()
        await adapter.initialize()
        evidence_list = await adapter.observe(pcm_audio_bytes)
    """

    def __init__(
        self,
        provider_id: str = "moonshine_speech",
        model_size: str = "base",
        target_sample_rate: int = 16000,
        underlying_provider: MoonshineSpeechProvider | None = None,
        *,
        allow_cloud_fallback: bool = False,
    ) -> None:
        self._provider_id = provider_id
        self._model_size = model_size
        self._allow_cloud_fallback = bool(allow_cloud_fallback)
        self._provider = underlying_provider or MoonshineSpeechProvider(
            model_size=model_size,
            target_sample_rate=target_sample_rate,
            allow_cloud_fallback=self._allow_cloud_fallback,
        )
        if underlying_provider is not None and hasattr(
            underlying_provider, "_allow_cloud_fallback"
        ):
            underlying_provider._allow_cloud_fallback = self._allow_cloud_fallback

    @property
    def capability(self) -> ProviderCapability:
        """Declarative capability manifest reflecting local-only vs cloud egress accurately."""
        return ProviderCapability(
            provider_id=self._provider_id,
            provider_type="perception",
            capabilities=["transcribe_speech"],
            modalities=["audio"],
            latency_profile="low",
            quality_profile="high",
            memory_requirement_mb=350,
            hardware_requirements=["cpu"],
            requires_network=self._allow_cloud_fallback,
        )

    async def initialize(self) -> None:
        """Initialize speech model resources."""
        await self._provider.initialize()
        logger.info("Initialized SpeechPerceptionAdapter (%s)", self._provider_id)

    async def shutdown(self) -> None:
        """Release speech model resources."""
        await self._provider.shutdown()
        logger.info("Shutdown SpeechPerceptionAdapter (%s)", self._provider_id)

    async def observe(self, input_data: Any) -> list[SpeechEvidence]:
        """Produce typed speech observations from audio input with exact backend provenance."""
        try:
            result = await self._provider.transcribe(input_data)
            if not result.transcript or result.confidence <= 0.0:
                return []

            backend = str(getattr(self._provider, "_last_backend", "") or "")
            if backend == "nvidia_cloud" and not self._allow_cloud_fallback:
                raise PermissionError("Cloud ASR fallback blocked by local-only adapter policy")

            actual_provider = backend or str(
                getattr(self._provider, "provider_id", self._provider_id)
            )
            model_label = (
                "whisper-large-v3-cloud"
                if backend == "nvidia_cloud"
                else (
                    f"whisper-{self._model_size}"
                    if backend == "whisper"
                    else f"moonshine-{self._model_size}"
                )
            )

            obs = AcousticObservation(
                temporal=result.temporal
                if result.temporal
                else TemporalSpan(start_time=time.time()),
                provenance=Provenance(
                    created_by=self._provider_id,
                    engine=model_label,
                    source_type="observed",
                ),
            )

            speech_ev = SpeechEvidence(
                observation=obs,
                transcript=result.transcript,
                language=result.language,
                confidence=result.confidence,
                speaker_ref=result.speaker,
                paralinguistic=result.paralinguistic,
                is_partial=False,
                provider_provenance=ProviderProvenance(
                    provider=actual_provider,
                    model=model_label,
                    version="1.0",
                ),
            )
            return [speech_ev]
        except Exception as e:
            logger.error("SpeechPerceptionAdapter observation failed: %s", e)
            return []
