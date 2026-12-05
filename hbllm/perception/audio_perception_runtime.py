"""Audio Perception Runtime — evidence-only layer.

Produces AudioAssessment from audio input. NEVER mutates HCIR.

Architecture:
    AudioInput → providers → raw results → normalize → AudioAssessment

    The runtime coordinates multiple providers (speech, event, scene,
    speaker) and normalizes their outputs into a single AudioAssessment
    with epistemic profile.

Invariant:
    Providers produce raw perception results.
    Runtime normalizes them into evidence.
    HCIR transaction commits observations.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any

import numpy as np

from hbllm.perception.audio_memory import AudioMemory
from hbllm.perception.providers.audio_base import (
    AcousticEventProvider,
    AcousticSceneProvider,
    SpeakerProvider,
    SpeechProvider,
)
from hbllm.perception.providers.audio_evidence import (
    AcousticObservation,
    AcousticSceneEvidence,
    AudioAssessment,
    AudioEpistemicProfile,
    SoundEventEvidence,
    SpeechEvidence,
)
from hbllm.perception.providers.audio_types import (
    AudioInput,
    TemporalSpan,
)
from hbllm.perception.providers.provider_provenance import ProviderProvenance

if TYPE_CHECKING:
    from hbllm.hcir.snn.perception.audio_ensemble import AudioPerceptionEnsemble

logger = logging.getLogger(__name__)


class AudioPerceptionRuntime:
    """Evidence-only audio perception runtime.

    Coordinates providers, normalizes results into evidence, and
    builds an AudioAssessment. NEVER mutates HCIR or memory.

    Usage::

        runtime = AudioPerceptionRuntime(
            speech=moonshine_provider,
            events=ambient_provider,
        )
        assessment = await runtime.perceive(audio_bytes)

    """

    def __init__(
        self,
        speech: SpeechProvider | None = None,
        events: AcousticEventProvider | None = None,
        scene: AcousticSceneProvider | None = None,
        speaker: SpeakerProvider | None = None,
        memory: AudioMemory | None = None,
        snn_gate: AudioPerceptionEnsemble | None = None,
    ) -> None:
        self._speech = speech
        self._events = events
        self._scene = scene
        self._speaker = speaker
        self._memory = memory or AudioMemory()
        self._snn_gate = snn_gate
        self._prev_spectrum: np.ndarray | None = None

    @staticmethod
    def _coerce_audio_samples(audio: AudioInput) -> np.ndarray | None:
        """Convert in-memory AudioInput waveforms to mono float32 samples for SNN gating."""
        if isinstance(audio, np.ndarray):
            return audio.astype(np.float32).ravel()
        if isinstance(audio, (bytes, bytearray)) and len(audio) >= 2 and len(audio) % 2 == 0:
            return np.frombuffer(audio, dtype=np.int16).astype(np.float32) / 32768.0
        return None

    def _get_provenance(self, provider: Any) -> ProviderProvenance:
        """Extract provenance metadata from a provider."""
        provider_id = getattr(provider, "provider_id", "unknown")
        # Parse provider_id format "name:model" if available
        parts = provider_id.split(":", 1)
        return ProviderProvenance(
            provider=parts[0],
            model=parts[1] if len(parts) > 1 else "",
        )

    async def perceive(
        self,
        audio: AudioInput,
        label: str | None = None,
    ) -> AudioAssessment:
        """Full perception — run all available providers.

        Args:
            audio: Raw audio input.
            label: Optional user-provided label (for learning).

        Returns:
            AudioAssessment with all evidence and epistemic profile.

        """
        now = time.time()
        observation = AcousticObservation(
            temporal=TemporalSpan(start_time=now),
        )

        if self._snn_gate is not None:
            samples = self._coerce_audio_samples(audio)
            if samples is not None:
                from hbllm.hcir.snn.perception.audio_signals import extract_audio_signals

                signals = extract_audio_signals(samples, prev_spectrum=self._prev_spectrum)
                n_fft = min(2048, samples.size)
                if n_fft > 0:
                    self._prev_spectrum = np.abs(np.fft.rfft(samples[:n_fft] * np.hanning(n_fft)))
                decision = self._snn_gate.step(signals)
                if not decision.should_process:
                    return AudioAssessment(
                        observation=observation,
                        epistemic_profile=AudioEpistemicProfile(),
                        proposed_label=label,
                    )

        speech_evidence = None
        event_evidence: list[SoundEventEvidence] = []
        scene_evidence = None

        # ── Speech ──
        if self._speech is not None:
            try:
                result = await self._speech.transcribe(audio)
                speech_evidence = SpeechEvidence(
                    observation=observation,
                    transcript=result.transcript,
                    language=result.language,
                    confidence=result.confidence,
                    speaker_ref=result.speaker,
                    paralinguistic=result.paralinguistic,
                    provider_provenance=self._get_provenance(self._speech),
                )
            except Exception:
                logger.exception("Speech provider failed")

        # ── Events ──
        if self._events is not None:
            try:
                results = await self._events.classify(audio)
                event_prov = self._get_provenance(self._events)
                for r in results:
                    event_evidence.append(
                        SoundEventEvidence(
                            observation=observation,
                            event_type=r.event_type,
                            confidence=r.confidence,
                            is_critical=r.is_critical,
                            event_state=r.temporal.state,
                            top_classes=r.top_classes,
                            provider_provenance=event_prov,
                        ),
                    )
            except Exception:
                logger.exception("Event provider failed")

        # ── Scene ──
        if self._scene is not None:
            try:
                scene_result = await self._scene.analyze_scene(audio)
                scene_evidence = AcousticSceneEvidence(
                    observation=observation,
                    indoor=scene_result.indoor,
                    speech_present=scene_result.speech_present,
                    noise_level=scene_result.noise_level,
                    estimated_activity=scene_result.estimated_activity,
                    scene_tags=scene_result.scene_tags,
                    provider_provenance=self._get_provenance(self._scene),
                )
            except Exception:
                logger.exception("Scene provider failed")

        # ── Build epistemic profile ──
        profile = self._build_profile(
            speech_evidence,
            event_evidence,
            scene_evidence,
        )

        return AudioAssessment(
            observation=observation,
            speech=speech_evidence,
            events=event_evidence,
            scene=scene_evidence,
            epistemic_profile=profile,
            proposed_label=label,
        )

    async def perceive_speech(self, audio: AudioInput) -> SpeechEvidence:
        """Speech-only perception.

        Args:
            audio: Raw audio input.

        Returns:
            SpeechEvidence from the speech provider.

        Raises:
            RuntimeError: If no speech provider is configured.

        """
        if self._speech is None:
            msg = "No speech provider configured"
            raise RuntimeError(msg)

        result = await self._speech.transcribe(audio)
        observation = AcousticObservation(
            temporal=TemporalSpan(start_time=time.time()),
        )
        return SpeechEvidence(
            observation=observation,
            transcript=result.transcript,
            language=result.language,
            confidence=result.confidence,
            speaker_ref=result.speaker,
            paralinguistic=result.paralinguistic,
            provider_provenance=self._get_provenance(self._speech),
        )

    def _build_profile(
        self,
        speech: SpeechEvidence | None,
        events: list[SoundEventEvidence],
        scene: AcousticSceneEvidence | None,
    ) -> AudioEpistemicProfile:
        """Build epistemic profile from available evidence."""
        perceptual = 0.0
        classification = 0.0
        temporal = 0.5  # Moderate default

        if speech is not None:
            perceptual = max(perceptual, speech.confidence)

        if events:
            best_event = max(events, key=lambda e: e.confidence)
            classification = best_event.confidence

        if scene is not None:
            classification = max(classification, scene.confidence)

        return AudioEpistemicProfile(
            perceptual_confidence=perceptual,
            classification_confidence=classification,
            temporal_confidence=temporal,
        )
