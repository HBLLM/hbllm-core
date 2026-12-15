"""Ambient Event Provider — HBLLM Audio Perception §A7.

Implements AcousticEventProvider and AcousticSceneProvider protocols
by wrapping the existing AmbientAudioClassifier (YAMNet ONNX + heuristic).

The provider returns raw classification results. The runtime converts
them into evidence. No HCIR awareness.

Multiple classifier results are preserved as ranked candidates —
no arbitration happens at the provider level.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
import wave
from typing import Any

import numpy as np

from hbllm.perception.providers.audio_types import (
    AcousticSceneResult,
    AudioInput,
    SoundEventResult,
    TemporalSpan,
)

logger = logging.getLogger(__name__)


class AmbientEventProvider:
    """AcousticEventProvider + AcousticSceneProvider wrapping AmbientAudioClassifier."""

    def __init__(
        self,
        model_path: str | None = None,
        min_energy_db: float = -40.0,
    ) -> None:
        self._model_path = model_path
        self._min_energy_db = min_energy_db
        self._classifier: Any = None
        self._target_sr = 16000

    # ── PerceptionProvider protocol ──────────────────────────────────────

    @property
    def modality(self) -> str:
        return "audio"

    @property
    def backend_mode(self) -> str:
        return (
            "onnx"
            if (self._classifier and getattr(self._classifier, "_use_onnx", False))
            else "heuristic"
        )

    @property
    def provider_id(self) -> str:
        return f"ambient:{self.backend_mode}"

    @property
    def sample_rate(self) -> int:
        return self._target_sr

    async def initialize(self) -> None:
        """Initialize the ambient audio classifier off the event loop."""
        from hbllm.perception.ambient_audio_classifier import AmbientAudioClassifier

        self._classifier = await asyncio.to_thread(
            AmbientAudioClassifier,
            model_path=self._model_path,
            min_energy_db=self._min_energy_db,
        )

    async def shutdown(self) -> None:
        """Release classifier resources."""
        self._classifier = None

    @staticmethod
    def _build_events_and_scene(
        samples: np.ndarray,
        sample_rate: int,
        classifier: Any,
    ) -> tuple[list[SoundEventResult], AcousticSceneResult, float]:
        from hbllm.perception.ambient_audio_classifier import CRITICAL_SOUNDS

        now = time.time()
        if len(samples) == 0:
            span = TemporalSpan(start_time=now, end_time=now, duration=0.0)
            return (
                [],
                AcousticSceneResult(
                    indoor=False,
                    speech_present=False,
                    noise_level=0.0,
                    estimated_activity=0.0,
                    scene_tags=["unknown"],
                    temporal=span,
                ),
                0.0,
            )

        result = classifier.classify(samples, sample_rate)
        duration = float(len(samples)) / float(max(1, sample_rate))
        span = TemporalSpan(start_time=now, end_time=now + duration, duration=duration)
        critical_names = {c.value for c in CRITICAL_SOUNDS}

        events: list[SoundEventResult] = []
        if result.sound_class.value != "silence":
            events.append(
                SoundEventResult(
                    event_type=result.sound_class.value,
                    confidence=float(result.confidence),
                    is_critical=bool(result.is_critical),
                    temporal=span,
                    top_classes=result.top_classes,
                )
            )

        for class_name, score in result.top_classes[1:]:
            if score >= 0.3 and class_name != "silence":
                events.append(
                    SoundEventResult(
                        event_type=class_name,
                        confidence=float(score),
                        is_critical=(class_name in critical_names),
                        temporal=span,
                        top_classes=[],
                    )
                )

        speech_present = result.sound_class.value == "speech" or any(
            cname == "speech" and sc >= 0.3 for cname, sc in result.top_classes
        )
        scene_tags = [result.sound_class.value]
        if result.is_critical or any(ev.is_critical for ev in events):
            scene_tags.append("alert")
        noise_level = max(0.0, min(1.0, (float(result.energy_db) + 60.0) / 60.0))
        activity = (
            min(1.0, float(result.confidence) * 0.5 + noise_level * 0.5)
            if result.sound_class.value != "silence"
            else 0.0
        )
        scene = AcousticSceneResult(
            indoor=False,  # Require environmental context rather than guessing indoor=True
            speech_present=speech_present,
            noise_level=noise_level,
            estimated_activity=activity,
            scene_tags=scene_tags,
            temporal=span,
        )
        return events, scene, float(result.confidence)

    async def classify_and_analyze_once(
        self, audio: AudioInput
    ) -> tuple[list[SoundEventResult], AcousticSceneResult, float]:
        """Decode and classify audio once, returning events, scene summary, and calibrated confidence."""
        if self._classifier is None:
            await self.initialize()
        samples = self._to_float32(audio)
        if len(samples) == 0:
            now = time.time()
            span = TemporalSpan(start_time=now, end_time=now, duration=0.0)
            return (
                [],
                AcousticSceneResult(
                    indoor=False,
                    speech_present=False,
                    noise_level=0.0,
                    estimated_activity=0.0,
                    scene_tags=["unknown"],
                    temporal=span,
                ),
                0.0,
            )
        return await asyncio.to_thread(
            self._build_events_and_scene, samples, self._target_sr, self._classifier
        )

    # ── AcousticEventProvider protocol ───────────────────────────────────

    async def classify(self, audio: AudioInput) -> list[SoundEventResult]:
        """Classify audio into acoustic events."""
        events, _, _ = await self.classify_and_analyze_once(audio)
        return events

    # ── AcousticSceneProvider protocol ───────────────────────────────────

    async def analyze_scene(self, audio: AudioInput) -> AcousticSceneResult:
        """Analyze the acoustic scene from audio."""
        _, scene, _ = await self.classify_and_analyze_once(audio)
        return scene

    # ── Audio Conversion ─────────────────────────────────────────────────

    def _to_float32(self, audio: AudioInput) -> np.ndarray:
        """Convert AudioInput cleanly to 1D finite float32 numpy array."""
        arr: np.ndarray
        if isinstance(audio, np.ndarray):
            if audio.size == 0:
                return np.zeros(0, dtype=np.float32)
            if audio.dtype == np.int16:
                arr = audio.astype(np.float32) / 32768.0
            else:
                arr = audio.astype(np.float32, copy=False)
            if arr.ndim > 1:
                arr = arr.mean(axis=-1).astype(np.float32)
            if not np.all(np.isfinite(arr)):
                return np.zeros(0, dtype=np.float32)
            return arr.reshape(-1)

        if isinstance(audio, bytes):
            usable = len(audio) - (len(audio) % 2)
            if usable <= 0:
                return np.zeros(0, dtype=np.float32)
            return np.frombuffer(audio[:usable], dtype=np.int16).astype(np.float32) / 32768.0

        if isinstance(audio, (str, os.PathLike)):
            try:
                import soundfile as sf  # type: ignore[import-not-found]

                data, _sr = sf.read(str(audio), dtype="float32")
                arr = np.asarray(data, dtype=np.float32)
                if arr.ndim > 1:
                    arr = arr.mean(axis=-1).astype(np.float32)
                return (
                    arr
                    if arr.size > 0 and np.all(np.isfinite(arr))
                    else np.zeros(0, dtype=np.float32)
                )
            except ImportError:
                pass
            except OSError:
                return np.zeros(0, dtype=np.float32)
            try:
                with wave.open(str(audio), "rb") as wf:
                    raw = wf.readframes(wf.getnframes())
                    usable = len(raw) - (len(raw) % 2)
                    if usable <= 0:
                        return np.zeros(0, dtype=np.float32)
                    arr = np.frombuffer(raw[:usable], dtype=np.int16).astype(np.float32) / 32768.0
                    chans = max(1, wf.getnchannels())
                    if chans > 1:
                        arr = arr.reshape(-1, chans).mean(axis=1).astype(np.float32)
                    return arr
            except (OSError, wave.Error):
                return np.zeros(0, dtype=np.float32)

        return np.zeros(0, dtype=np.float32)
