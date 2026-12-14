"""Audio Event Perception Adapter — concrete UnifiedPerceptionProvider wrapping AmbientEventProvider (YAMNet).

Converts ambient sound classifications and scene characterizations into typed
SoundEventEvidence / AcousticSceneEvidence without coupling to HCIR.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from hbllm.hcir.types import Provenance
from hbllm.perception.providers.ambient_event_provider import AmbientEventProvider
from hbllm.perception.providers.audio_evidence import (
    AcousticObservation,
    AcousticSceneEvidence,
    SoundEventEvidence,
)
from hbllm.perception.providers.audio_types import (
    AudioEventState,
    TemporalSpan,
)
from hbllm.perception.providers.provider_provenance import ProviderProvenance
from hbllm.runtime.providers.capability import ProviderCapability

logger = logging.getLogger(__name__)


class AudioEventPerceptionAdapter:
    """Concrete perception adapter wrapping AmbientEventProvider (YAMNet/heuristic).

    Conforms to ``UnifiedPerceptionProvider``.
    Produces ``SoundEventEvidence`` and ``AcousticSceneEvidence`` instances
    that ``EvidenceNormalizer`` converts to canonical ``PerceptualEvidenceNode`` objects.

    Usage::

        adapter = AudioEventPerceptionAdapter()
        await adapter.initialize()
        evidence_list = await adapter.observe(pcm_audio_bytes)
    """

    def __init__(
        self,
        provider_id: str = "yamnet_event",
        model_path: str | None = None,
        min_energy_db: float = -40.0,
        underlying_provider: AmbientEventProvider | None = None,
    ) -> None:
        self._provider_id = provider_id
        self._provider = underlying_provider or AmbientEventProvider(
            model_path=model_path,
            min_energy_db=min_energy_db,
        )

    @property
    def capability(self) -> ProviderCapability:
        """Declarative capability manifest for acoustic event detection."""
        return ProviderCapability(
            provider_id=self._provider_id,
            provider_type="perception",
            capabilities=[
                "classify_sound_events",
                "detect_acoustic_scene",
                "audio_event_detection",
            ],
            modalities=["audio"],
            latency_profile="very_low",
            quality_profile="high",
            memory_requirement_mb=120,
            hardware_requirements=["cpu"],
            requires_network=False,
        )

    async def initialize(self) -> None:
        """Initialize ambient audio classifier resources."""
        await self._provider.initialize()
        logger.info("Initialized AudioEventPerceptionAdapter (%s)", self._provider_id)

    async def shutdown(self) -> None:
        """Release audio classifier resources."""
        await self._provider.shutdown()
        logger.info("Shutdown AudioEventPerceptionAdapter (%s)", self._provider_id)

    async def observe(self, input_data: Any) -> list[SoundEventEvidence | AcousticSceneEvidence]:
        """Produce typed acoustic event/scene observations with truthful backend provenance."""
        observations: list[SoundEventEvidence | AcousticSceneEvidence] = []
        try:
            events, scene, raw_conf = await self._provider.classify_and_analyze_once(input_data)
            if not events and scene.scene_tags == ["unknown"]:
                return []

            backend_id = getattr(self._provider, "provider_id", "ambient:heuristic")
            is_onnx = "onnx" in backend_id
            model_label = "yamnet-onnx" if is_onnx else "ambient-heuristic"
            prov_name = "yamnet" if is_onnx else "ambient_heuristic"

            shared_temporal = (
                events[0].temporal
                if events and events[0].temporal
                else (scene.temporal if scene.temporal else TemporalSpan(start_time=time.time()))
            )
            shared_obs = AcousticObservation(
                temporal=shared_temporal,
                provenance=Provenance(
                    created_by=self._provider_id,
                    engine=backend_id,
                    source_type="observed",
                ),
            )
            prov_meta = ProviderProvenance(
                provider=prov_name,
                model=model_label,
                version="1.0",
            )

            for ev in events:
                observations.append(
                    SoundEventEvidence(
                        observation=shared_obs,
                        event_type=ev.event_type,
                        confidence=ev.confidence,
                        is_critical=ev.is_critical,
                        event_state=AudioEventState.INSTANTANEOUS,
                        top_classes=ev.top_classes,
                        provider_provenance=prov_meta,
                    )
                )

            scene_conf = (
                max(0.0, min(1.0, raw_conf if is_onnx else min(raw_conf, 0.6)))
                if scene.scene_tags != ["unknown"]
                else 0.0
            )
            observations.append(
                AcousticSceneEvidence(
                    observation=shared_obs,
                    indoor=scene.indoor,
                    speech_present=scene.speech_present,
                    noise_level=scene.noise_level,
                    estimated_activity=scene.estimated_activity,
                    scene_tags=scene.scene_tags,
                    confidence=scene_conf,
                    provider_provenance=prov_meta,
                )
            )
            return observations
        except Exception as e:
            logger.error("AudioEventPerceptionAdapter observation failed: %s", e)
            return []
