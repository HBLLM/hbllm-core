"""Live Real-Time Streaming Multimodal Loop (Zero LLM, Zero Third-Party ASR/TTS).

Coordinates continuous real-time streams across the 4 perceptual modalities:
  1. **Audio PCM16 stream**: incremental Rust ``StreamingSpeechVad`` (with
     pure-Python parity fallback) segments live microphone PCM chunks into speech
     utterances, decodes words via ``NativeSpeechGroundingEngine``, optionally runs
     ``MultimodalDialogueRuntime``, and synthesizes spoken responses natively.
  2. **Camera frame stream**: maintains a bounded sliding window of frames, runs
     ``VisualConceptGroundingEngine`` + ``ImageToSymbolicDeRenderer`` (with OCR),
     extracts continuous motion trajectories via ``VideoMotionToSymbolicDeRenderer``,
     and runs autonomous cross-modal OCR/book self-teaching.
  3. **Telemetry stream**: buffers bounded per-channel scalar samples, de-renders
     symbolic waveforms via ``SensoryToSymbolicDeRenderer``, and continuously verifies
     numeric book beliefs via ``MultimodalKnowledgeBridge``.

All mutations flow through ``TransactionOperation``s; state is strictly partitioned
by ``tenant_id`` and ``scene_id``.
"""

from __future__ import annotations

import base64
import io
import math
import time
import wave
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from hbllm.hcir.grounding.active_multimodal_learner import (
    ActiveMultimodalLearner,
    MultimodalCuriosityPrompt,
)
from hbllm.hcir.grounding.audio.native_speech import (
    NativeSpeechGroundingEngine,
    synthesize_text_speech,
)
from hbllm.hcir.grounding.contracts.enums import ModalitySource
from hbllm.hcir.grounding.contracts.motion_scene import MotionClipPacket
from hbllm.hcir.grounding.contracts.scene import OcrTextRegion
from hbllm.hcir.grounding.contracts.sensory_scene import SensoryChannelSpec, SensoryPacket
from hbllm.hcir.grounding.knowledge_bridge import MultimodalKnowledgeBridge
from hbllm.hcir.grounding.motion.de_renderer import VideoMotionToSymbolicDeRenderer
from hbllm.hcir.grounding.multimodal_dialogue import (
    MultimodalDialogueRuntime,
    MultimodalDialogueTurn,
)
from hbllm.hcir.grounding.scene.de_renderer import ImageToSymbolicDeRenderer
from hbllm.hcir.grounding.scene.visual_concepts import VisualConceptGroundingEngine
from hbllm.hcir.grounding.sensory.cross_modal import CrossModalBindingEngine
from hbllm.hcir.grounding.sensory.de_renderer import SensoryToSymbolicDeRenderer
from hbllm.hcir.workspace import HCIRWorkspaceState


class _PythonStreamingSpeechVad:
    """Pure-Python parity implementation of ``rust/perception/src/streaming_vad.rs``."""

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        frame_ms: int = 20,
        energy_threshold: float = 0.015,
        min_speech_frames: int = 6,
        silence_hangover_frames: int = 12,
        pre_roll_frames: int = 4,
        max_utterance_s: float = 8.0,
    ) -> None:
        if sample_rate < 8000:
            raise ValueError(f"sample_rate must be >= 8000 Hz, got {sample_rate}")
        if not (10 <= frame_ms <= 100):
            raise ValueError(f"frame_ms must be in [10, 100], got {frame_ms}")
        if not math.isfinite(energy_threshold) or not (0.0 < energy_threshold < 1.0):
            raise ValueError(f"energy_threshold must be finite in (0, 1), got {energy_threshold}")
        if min_speech_frames < 1:
            raise ValueError("min_speech_frames must be >= 1")
        if silence_hangover_frames < 1:
            raise ValueError("silence_hangover_frames must be >= 1")
        if not math.isfinite(max_utterance_s) or not (0.5 <= max_utterance_s <= 60.0):
            raise ValueError(f"max_utterance_s must be in [0.5, 60.0], got {max_utterance_s}")

        self._sample_rate = int(sample_rate)
        self._frame_ms = int(frame_ms)
        self._frame_len = max(80, (self._sample_rate * self._frame_ms) // 1000)
        self._energy_threshold = float(energy_threshold)
        self._min_speech_frames = int(min_speech_frames)
        self._silence_hangover_frames = int(silence_hangover_frames)
        self._pre_roll_frames = int(pre_roll_frames)
        self._max_utterance_samples = max(
            self._frame_len, int(round(float(self._sample_rate) * float(max_utterance_s)))
        )

        self._pending: list[float] = []
        self._pre_roll: deque[list[float]] = deque(maxlen=max(0, self._pre_roll_frames))
        self._active: list[float] = []
        self._in_speech = False
        self._speech_frames = 0
        self._silence_frames = 0
        self._speech_start_sample = 0
        self._active_peak_rms = 0.0
        self._active_rms_sum = 0.0
        self._active_frame_count = 0
        self._noise_floor_rms = 0.003
        self._total_samples_seen = 0

    def is_speaking(self) -> bool:
        return self._in_speech

    def noise_floor_rms(self) -> float:
        return self._noise_floor_rms

    def total_samples_seen(self) -> int:
        return self._total_samples_seen

    def reset(self) -> None:
        self._pending.clear()
        self._pre_roll.clear()
        self._active.clear()
        self._in_speech = False
        self._speech_frames = 0
        self._silence_frames = 0
        self._speech_start_sample = 0
        self._active_peak_rms = 0.0
        self._active_rms_sum = 0.0
        self._active_frame_count = 0
        self._noise_floor_rms = 0.003
        self._total_samples_seen = 0

    def _reset_active(self) -> None:
        self._active.clear()
        self._in_speech = False
        self._speech_frames = 0
        self._silence_frames = 0
        self._speech_start_sample = 0
        self._active_peak_rms = 0.0
        self._active_rms_sum = 0.0
        self._active_frame_count = 0

    @staticmethod
    def _frame_rms_zcr(frame: Sequence[float]) -> tuple[float, float]:
        if not frame:
            return 0.0, 0.0
        arr = np.asarray(frame, dtype=np.float32)
        rms = float(np.sqrt(np.mean(arr * arr)))
        if arr.size > 1:
            signs = arr >= 0.0
            flips = int(np.sum(signs[1:] != signs[:-1]))
            zcr = float(flips) / float(arr.size - 1)
        else:
            zcr = 0.0
        return rms, zcr

    def _encode_wav(self, samples: Sequence[float]) -> bytes:
        arr = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
        pcm16 = np.round(arr * 32767.0).astype(np.int16)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self._sample_rate)
            wf.writeframes(pcm16.tobytes())
        return buf.getvalue()

    def _finalize_active(self) -> dict[str, Any] | None:
        if (
            (not self._in_speech)
            or self._speech_frames < self._min_speech_frames
            or not self._active
        ):
            self._reset_active()
            return None
        start_s = float(self._speech_start_sample) / float(self._sample_rate)
        dur_s = float(len(self._active)) / float(self._sample_rate)
        mean_rms = (
            self._active_rms_sum / float(self._active_frame_count)
            if self._active_frame_count > 0
            else self._active_peak_rms
        )
        wav_bytes = self._encode_wav(self._active)
        peak_rms = self._active_peak_rms
        self._reset_active()
        return {
            "start_s": start_s,
            "end_s": start_s + dur_s,
            "peak_rms": float(peak_rms),
            "mean_rms": float(mean_rms),
            "wav_bytes": wav_bytes,
        }

    def push_pcm_bytes(self, pcm_bytes: bytes) -> list[dict[str, Any]]:
        if len(pcm_bytes) % 2 != 0:
            raise ValueError(f"PCM16 byte stream must have even length, got {len(pcm_bytes)}")
        if not pcm_bytes:
            return []
        samples = (np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32) / 32768.0).tolist()
        self._pending.extend(samples)
        emitted: list[dict[str, Any]] = []

        while len(self._pending) >= self._frame_len:
            frame = self._pending[: self._frame_len]
            del self._pending[: self._frame_len]
            frame_start = self._total_samples_seen
            self._total_samples_seen += self._frame_len

            rms, zcr = self._frame_rms_zcr(frame)
            gate = max(self._energy_threshold, self._noise_floor_rms * 2.8)
            is_speech = rms >= gate and zcr <= 0.48

            if not self._in_speech:
                if is_speech:
                    pre_count = sum(len(p) for p in self._pre_roll)
                    self._speech_start_sample = max(0, frame_start - pre_count)
                    while self._pre_roll:
                        self._active.extend(self._pre_roll.popleft())
                    self._in_speech = True
                    self._speech_frames = 1
                    self._silence_frames = 0
                    self._active_peak_rms = rms
                    self._active_rms_sum = rms
                    self._active_frame_count = 1
                    self._active.extend(frame)
                else:
                    self._noise_floor_rms = 0.94 * self._noise_floor_rms + 0.06 * rms
                    if self._pre_roll_frames > 0:
                        self._pre_roll.append(frame)
            else:
                self._active.extend(frame)
                if rms > self._active_peak_rms:
                    self._active_peak_rms = rms
                self._active_rms_sum += rms
                self._active_frame_count += 1
                if is_speech:
                    self._speech_frames += 1
                    self._silence_frames = 0
                else:
                    self._silence_frames += 1

                if (
                    self._silence_frames >= self._silence_hangover_frames
                    or len(self._active) >= self._max_utterance_samples
                ):
                    seg = self._finalize_active()
                    if seg is not None:
                        emitted.append(seg)
        return emitted

    def flush(self) -> dict[str, Any] | None:
        if self._pending:
            self._total_samples_seen += len(self._pending)
            if self._in_speech:
                rms, _ = self._frame_rms_zcr(self._pending)
                if rms > self._active_peak_rms:
                    self._active_peak_rms = rms
                self._active_rms_sum += rms
                self._active_frame_count += 1
                self._active.extend(self._pending)
            self._pending.clear()
        return self._finalize_active()


class StreamingSpeechVadAdapter:
    """Thin adapter preferring native Rust ``StreamingSpeechVad`` with pure-Python fallback."""

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        frame_ms: int = 20,
        energy_threshold: float = 0.015,
        min_speech_frames: int = 6,
        silence_hangover_frames: int = 12,
        pre_roll_frames: int = 4,
        max_utterance_s: float = 8.0,
        use_native: bool = True,
    ) -> None:
        self._native_used = False
        self._impl: Any
        if use_native:
            try:
                import hbllm_perception_rs  # type: ignore[import-not-found]

                self._impl = hbllm_perception_rs.StreamingSpeechVad(
                    sample_rate=int(sample_rate),
                    frame_ms=int(frame_ms),
                    energy_threshold=float(energy_threshold),
                    min_speech_frames=int(min_speech_frames),
                    silence_hangover_frames=int(silence_hangover_frames),
                    pre_roll_frames=int(pre_roll_frames),
                    max_utterance_s=float(max_utterance_s),
                )
                self._native_used = True
                return
            except (ImportError, AttributeError):
                pass
        self._impl = _PythonStreamingSpeechVad(
            sample_rate=sample_rate,
            frame_ms=frame_ms,
            energy_threshold=energy_threshold,
            min_speech_frames=min_speech_frames,
            silence_hangover_frames=silence_hangover_frames,
            pre_roll_frames=pre_roll_frames,
            max_utterance_s=max_utterance_s,
        )

    @property
    def is_native(self) -> bool:
        return self._native_used

    def push_pcm_bytes(self, pcm_bytes: bytes) -> list[dict[str, Any]]:
        return [dict(seg) for seg in self._impl.push_pcm_bytes(pcm_bytes)]

    def flush(self) -> dict[str, Any] | None:
        res = self._impl.flush()
        return dict(res) if res is not None else None

    def reset(self) -> None:
        self._impl.reset()

    def is_speaking(self) -> bool:
        return bool(self._impl.is_speaking())

    def noise_floor_rms(self) -> float:
        return float(self._impl.noise_floor_rms())

    def total_samples_seen(self) -> int:
        return int(self._impl.total_samples_seen())


@dataclass(frozen=True)
class LiveStreamConfig:
    """Configuration for bounded sliding-window live multimodal processing."""

    sample_rate: int = 16000
    frame_ms: int = 20
    energy_threshold: float = 0.015
    min_speech_frames: int = 6
    silence_hangover_frames: int = 12
    pre_roll_frames: int = 4
    max_utterance_s: float = 8.0
    max_camera_window: int = 12
    motion_stride_frames: int = 3
    max_telemetry_window: int = 64
    telemetry_commit_batch: int = 4
    max_temporal_gap_s: float = 2.0
    auto_correlate: bool = True
    auto_self_teach: bool = True
    auto_dialogue_on_speech: bool = True
    commit_unknown_speech: bool = False
    synthesize_voice_reply: bool = True
    use_native: bool = True
    clock_domain: str = "monotonic"
    min_speech_confidence: float = 0.25
    backpressure_policy: str = "bounded_window_drop_oldest"


@dataclass(frozen=True)
class LiveStreamUpdate:
    """Structured update emitted after an incremental stream event is processed."""

    tenant_id: str
    scene_id: str
    stream_kind: str
    timestamp_s: float
    is_speaking: bool
    clock_domain: str = "monotonic"
    principal_id: str = ""
    producer_id: str = ""
    vad_segments_emitted: int = 0
    recognized_words: tuple[str, ...] = ()
    word_evidence: tuple[dict[str, Any], ...] = ()
    unknown_gaps: tuple[dict[str, Any], ...] = ()
    articulatory_tokens: tuple[str, ...] = ()
    visual_labels: tuple[str, ...] = ()
    motion_kinds: tuple[str, ...] = ()
    self_taught_labels: tuple[str, ...] = ()
    dialogue_turn: dict[str, Any] | None = None
    reply_wav_b64: str | None = None
    correlations_committed: int = 0
    verified_beliefs: tuple[dict[str, Any], ...] = ()
    curiosity_prompts: tuple[dict[str, Any], ...] = ()
    telemetry_channels_committed: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "tenant_id": self.tenant_id,
            "scene_id": self.scene_id,
            "stream_kind": self.stream_kind,
            "timestamp_s": round(self.timestamp_s, 4),
            "clock_domain": self.clock_domain,
            "principal_id": self.principal_id,
            "producer_id": self.producer_id,
            "is_speaking": self.is_speaking,
            "vad_segments_emitted": self.vad_segments_emitted,
            "recognized_words": list(self.recognized_words),
            "word_evidence": list(self.word_evidence),
            "unknown_gaps": list(self.unknown_gaps),
            "articulatory_tokens": list(self.articulatory_tokens),
            "visual_labels": list(self.visual_labels),
            "motion_kinds": list(self.motion_kinds),
            "self_taught_labels": list(self.self_taught_labels),
            "dialogue_turn": self.dialogue_turn,
            "reply_wav_b64": self.reply_wav_b64,
            "correlations_committed": self.correlations_committed,
            "verified_beliefs": list(self.verified_beliefs),
            "curiosity_prompts": list(self.curiosity_prompts),
            "telemetry_channels_committed": list(self.telemetry_channels_committed),
        }


def _curiosity_to_dict(prompt: MultimodalCuriosityPrompt) -> dict[str, Any]:
    return {
        "hypothesis_id": prompt.hypothesis_id,
        "modality": prompt.modality,
        "scene_id": prompt.scene_id,
        "question": prompt.question,
        "candidate_labels": list(prompt.candidate_labels),
        "spatial_or_temporal_ref": list(prompt.spatial_or_temporal_ref),
        "novelty_score": prompt.novelty_score,
    }


def _turn_to_dict(turn: MultimodalDialogueTurn) -> dict[str, Any]:
    return {
        "query": turn.query,
        "language": turn.language,
        "intent": turn.intent,
        "answer": turn.answer,
        "is_known": turn.is_known,
        "confidence": turn.confidence,
        "uncertainty": turn.uncertainty,
        "cited_node_ids": list(turn.cited_node_ids),
        "modalities_used": list(turn.modalities_used),
        "verification_verdicts": list(turn.verification_verdicts),
        "grounded_frame_type": turn.grounded_frame_type,
    }


def _safe_synthesize_b64(text: str, *, use_native: bool) -> str | None:
    if not text.strip():
        return None
    try:
        wav_b = synthesize_text_speech(text, use_native=use_native)
    except ValueError:
        return None
    return base64.b64encode(wav_b).decode("ascii")


def _labels_from_outcome(
    workspace: HCIRWorkspaceState, concept_ids: Sequence[str], fallback_words: Sequence[str] = ()
) -> tuple[str, ...]:
    labels: list[str] = []
    for cid in concept_ids:
        node = workspace.graph.get_node(cid)
        if node is None:
            continue
        lbl = str(
            getattr(node, "concept_name", "")
            or getattr(node, "semantic_label", "")
            or getattr(node, "label", "")
            or (node.properties or {}).get("semantic_label", "")
        ).strip()
        if lbl and lbl not in labels:
            labels.append(lbl)
    for w in fallback_words:
        if w and w not in labels:
            labels.append(w)
    return tuple(labels)


@dataclass
class _SessionTelemetryState:
    buffers: dict[str, deque[tuple[float, float]]] = field(default_factory=dict)
    units: dict[str, str] = field(default_factory=dict)
    pending_since_commit: dict[str, int] = field(default_factory=dict)


class LiveMultimodalStreamSession:
    """Tenant- and scene-isolated continuous multimodal coordinator with bounded windows."""

    def __init__(
        self,
        workspace: HCIRWorkspaceState,
        *,
        tenant_id: str,
        scene_id: str = "default",
        principal_id: str = "",
        producer_id: str = "",
        config: LiveStreamConfig | None = None,
        visual_concepts: VisualConceptGroundingEngine | None = None,
        speech_engine: NativeSpeechGroundingEngine | None = None,
        bridge: MultimodalKnowledgeBridge | None = None,
    ) -> None:
        if not tenant_id:
            raise ValueError("tenant_id must be non-empty")
        self._workspace = workspace
        self.tenant_id = tenant_id
        self.scene_id = scene_id.strip() or "default"
        self.principal_id = principal_id.strip()
        self.producer_id = producer_id.strip()
        self.config = config or LiveStreamConfig()

        self._vad = StreamingSpeechVadAdapter(
            sample_rate=self.config.sample_rate,
            frame_ms=self.config.frame_ms,
            energy_threshold=self.config.energy_threshold,
            min_speech_frames=self.config.min_speech_frames,
            silence_hangover_frames=self.config.silence_hangover_frames,
            pre_roll_frames=self.config.pre_roll_frames,
            max_utterance_s=self.config.max_utterance_s,
            use_native=self.config.use_native,
        )
        self._camera_window: deque[tuple[float, bytes]] = deque(
            maxlen=max(2, int(self.config.max_camera_window))
        )
        self._telemetry = _SessionTelemetryState()

        self._vis = visual_concepts or VisualConceptGroundingEngine()
        self._spk = speech_engine or NativeSpeechGroundingEngine()
        self._bridge = bridge or MultimodalKnowledgeBridge()
        self._img_derender = ImageToSymbolicDeRenderer()
        self._mot_derender = VideoMotionToSymbolicDeRenderer()
        self._sen_derender = SensoryToSymbolicDeRenderer()
        self._learner = ActiveMultimodalLearner(
            visual_concepts=self._vis,
            speech_engine=self._spk,
            bridge=self._bridge,
        )
        self._dialogue = MultimodalDialogueRuntime(workspace=self._workspace, bridge=self._bridge)
        self._corr_engine = CrossModalBindingEngine(
            max_temporal_gap_s=self.config.max_temporal_gap_s
        )

        self._audio_chunks_seen = 0
        self._camera_frames_seen = 0
        self._telemetry_samples_seen = 0
        self._vad_segments_total = 0
        self._last_timestamp_s = 0.0

    @property
    def camera_window_len(self) -> int:
        return len(self._camera_window)

    def telemetry_window_len(self, channel: str) -> int:
        buf = self._telemetry.buffers.get(channel)
        return len(buf) if buf is not None else 0

    def _run_cross_modal_sync(
        self,
    ) -> tuple[int, tuple[dict[str, Any], ...], tuple[str, ...]]:
        corr_count = 0
        if self.config.auto_correlate:
            corrs = self._corr_engine.commit_correlations(
                self._workspace,
                tenant_id=self.tenant_id,
                scene_id=self.scene_id,
            )
            corr_count = len(corrs)

        taught_labels: list[str] = []
        if self.config.auto_self_teach:
            out = self._learner.self_teach_from_cross_modal_context(
                self._workspace,
                tenant_id=self.tenant_id,
                scene_id=self.scene_id,
            )
            taught_labels.extend(
                _labels_from_outcome(
                    self._workspace, out.learned_concept_ids, out.newly_bound_words
                )
            )

        self._bridge.commit_scene_to_book_knowledge(
            self._workspace,
            tenant_id=self.tenant_id,
            scene_id=self.scene_id,
        )
        checks = self._bridge.commit_book_verification(
            self._workspace,
            tenant_id=self.tenant_id,
            scene_id=self.scene_id,
        )
        verified = tuple(
            {
                "belief_id": c.belief_id,
                "statement": c.statement,
                "verdict": c.verdict,
                "measured_value": c.measured_value,
            }
            for c in checks
        )
        return corr_count, verified, tuple(dict.fromkeys(taught_labels))

    def _open_curiosity_dicts(self) -> tuple[dict[str, Any], ...]:
        prompts = self._learner.discover_curiosity_prompts(
            self._workspace,
            tenant_id=self.tenant_id,
            scene_id=self.scene_id,
            commit_goals=False,
        )
        return tuple(_curiosity_to_dict(p) for p in prompts)

    def _process_vad_segments(
        self, segments: Sequence[dict[str, Any]], *, stream_kind: str, timestamp_s: float
    ) -> LiveStreamUpdate:
        if not segments:
            return LiveStreamUpdate(
                tenant_id=self.tenant_id,
                scene_id=self.scene_id,
                stream_kind=stream_kind,
                timestamp_s=timestamp_s,
                is_speaking=self._vad.is_speaking(),
            )

        words: list[str] = []
        word_evidence: list[dict[str, Any]] = []
        unknown_gaps: list[dict[str, Any]] = []
        art_tokens: list[str] = []
        for seg in segments:
            wav_b = bytes(seg["wav_bytes"])
            seg_offset_s = float(seg.get("start_s", timestamp_s) or timestamp_s)
            rec = self._spk.recognize_speech_wav(
                self._workspace,
                wav_b,
                tenant_id=self.tenant_id,
                scene_id=self.scene_id,
                commit_unknowns=bool(self.config.commit_unknown_speech),
                use_native=self.config.use_native,
            )
            for hit in rec.hits:
                if hit.word:
                    words.append(hit.word)
                    word_evidence.append(
                        {
                            "word": hit.word,
                            "concept_id": getattr(hit, "concept_id", ""),
                            "confidence": round(float(getattr(hit, "confidence", 0.0)), 4),
                            "start_s": round(seg_offset_s + float(getattr(hit, "start_s", 0.0)), 4),
                            "end_s": round(seg_offset_s + float(getattr(hit, "end_s", 0.0)), 4),
                            "clock_domain": self.config.clock_domain,
                            "principal_id": self.principal_id,
                            "producer_id": self.producer_id,
                        }
                    )
            for unk in getattr(rec, "unknown_structures", ()) or ():
                unknown_gaps.append(
                    {
                        "start_s": round(seg_offset_s + float(getattr(unk, "start_s", 0.0)), 4),
                        "end_s": round(seg_offset_s + float(getattr(unk, "end_s", 0.0)), 4),
                        "articulatory": list(getattr(unk, "articulatory_sequence", ()) or ()),
                        "clock_domain": self.config.clock_domain,
                    }
                )
            for tok in rec.articulatory_sequence:
                art_tokens.append(tok)

        turn_dict: dict[str, Any] | None = None
        reply_wav_b64: str | None = None
        # MM-008: Only auto-dispatch dialogue when recognized words meet confidence floor
        # and are not obscured by unknown acoustic gaps.
        confident_words = [
            ev["word"]
            for ev in word_evidence
            if float(ev.get("confidence", 0.0)) >= self.config.min_speech_confidence
        ]
        if confident_words and not unknown_gaps and self.config.auto_dialogue_on_speech:
            turn = self._dialogue.process_text(
                " ".join(confident_words),
                tenant_id=self.tenant_id,
                scene_id=self.scene_id,
                read_only=True,
                principal_id=self.principal_id or None,
            )
            turn_dict = _turn_to_dict(turn)
            if self.config.synthesize_voice_reply and turn.answer.strip():
                reply_wav_b64 = _safe_synthesize_b64(turn.answer, use_native=self.config.use_native)

        corr_count, verified, self_taught = self._run_cross_modal_sync()
        curiosity = self._open_curiosity_dicts()
        self._vad_segments_total += len(segments)
        return LiveStreamUpdate(
            tenant_id=self.tenant_id,
            scene_id=self.scene_id,
            stream_kind=stream_kind,
            timestamp_s=timestamp_s,
            clock_domain=self.config.clock_domain,
            principal_id=self.principal_id,
            producer_id=self.producer_id,
            is_speaking=self._vad.is_speaking(),
            vad_segments_emitted=len(segments),
            recognized_words=tuple(words),
            word_evidence=tuple(word_evidence),
            unknown_gaps=tuple(unknown_gaps),
            articulatory_tokens=tuple(art_tokens),
            self_taught_labels=self_taught,
            dialogue_turn=turn_dict,
            reply_wav_b64=reply_wav_b64,
            correlations_committed=corr_count,
            verified_beliefs=verified,
            curiosity_prompts=curiosity,
        )

    def ingest_audio_pcm(
        self, pcm16_bytes: bytes, *, timestamp_s: float | None = None
    ) -> LiveStreamUpdate:
        """Feed raw mono PCM16 chunk into Rust VAD and trigger speech/dialogue grounding."""
        ts = float(timestamp_s) if timestamp_s is not None else time.monotonic()
        self._last_timestamp_s = ts
        self._audio_chunks_seen += 1
        segments = self._vad.push_pcm_bytes(pcm16_bytes)
        return self._process_vad_segments(segments, stream_kind="audio.pcm", timestamp_s=ts)

    def flush_audio(self, *, timestamp_s: float | None = None) -> LiveStreamUpdate:
        """Flush any active VAD utterance buffer at pause or disconnect."""
        ts = float(timestamp_s) if timestamp_s is not None else time.monotonic()
        self._last_timestamp_s = ts
        seg = self._vad.flush()
        segs = [seg] if seg is not None else []
        return self._process_vad_segments(segs, stream_kind="audio.flush", timestamp_s=ts)

    def ingest_camera_frame(
        self,
        image_bytes: bytes,
        *,
        timestamp_s: float | None = None,
        ocr_regions: Sequence[OcrTextRegion | dict[str, Any]] = (),
        auto_ocr: bool = False,
    ) -> LiveStreamUpdate:
        """Process live camera frame: VisualConcept, Scene/OCR de-render, sliding Motion V2 & curiosity."""
        if not image_bytes:
            raise ValueError("image_bytes must be non-empty")
        # MM-006: Use the same monotonic clock domain as audio/telemetry when timestamp_s is omitted.
        ts = float(timestamp_s) if timestamp_s is not None else time.monotonic()
        self._last_timestamp_s = ts
        self._camera_frames_seen += 1
        self._camera_window.append((ts, image_bytes))

        vis_res = self._vis.recognize_and_ground(
            self._workspace,
            image_bytes,
            tenant_id=self.tenant_id,
            scene_id=self.scene_id,
            use_native=self.config.use_native,
        )
        self._img_derender.commit_to_workspace(
            self._workspace,
            image_bytes,
            tenant_id=self.tenant_id,
            scene_id=self.scene_id,
            ocr_regions=ocr_regions,
            use_native=self.config.use_native,
            auto_ocr=auto_ocr,
        )

        motion_kinds: list[str] = []
        stride = max(1, int(self.config.motion_stride_frames))
        if len(self._camera_window) >= 3 and (
            self._camera_frames_seen == 3 or self._camera_frames_seen % stride == 0
        ):
            frames_snap = tuple(self._camera_window)
            dur = max(0.05, frames_snap[-1][0] - frames_snap[0][0])
            fps = max(1.0, float(len(frames_snap) - 1) / dur)
            clip = MotionClipPacket(
                frames_png=frames_snap,
                fps=fps,
                scene_id=self.scene_id,
                timestamp_s=frames_snap[0][0],
            )
            mot_res = self._mot_derender.de_render(
                clip,
                tenant_id=self.tenant_id,
                scene_id=self.scene_id,
                use_native=self.config.use_native,
            )
            if mot_res.operations:
                self._workspace.commit_operations(
                    mot_res.operations,
                    author="live_multimodal_stream",
                    tenant_id=self.tenant_id,
                )
            for hyp in mot_res.hypotheses:
                motion_kinds.append(f"motion_{hyp.primary_kind}")

        corr_count, verified, self_taught = self._run_cross_modal_sync()
        curiosity = self._open_curiosity_dicts()
        vis_labels = tuple(
            dict.fromkeys(
                m.concept_label for m in vis_res.matches if m.concept_label and not m.is_unknown
            )
        )
        return LiveStreamUpdate(
            tenant_id=self.tenant_id,
            scene_id=self.scene_id,
            stream_kind="camera.frame",
            timestamp_s=ts,
            is_speaking=self._vad.is_speaking(),
            visual_labels=vis_labels,
            motion_kinds=tuple(dict.fromkeys(motion_kinds)),
            self_taught_labels=self_taught,
            correlations_committed=corr_count,
            verified_beliefs=verified,
            curiosity_prompts=curiosity,
        )

    def ingest_telemetry_sample(
        self,
        channel: str,
        value: float,
        *,
        unit: str = "",
        timestamp_s: float | None = None,
        flush: bool = False,
    ) -> LiveStreamUpdate:
        """Buffer scalar telemetry into bounded window and commit Sensory V2 + belief checks."""
        ch_clean = str(channel).strip()
        if not ch_clean:
            raise ValueError("channel must be non-empty")
        val_f = float(value)
        if not math.isfinite(val_f):
            raise ValueError(f"telemetry value for {ch_clean!r} must be finite")

        ts = float(timestamp_s) if timestamp_s is not None else (self._telemetry_samples_seen * 0.1)
        self._last_timestamp_s = ts
        self._telemetry_samples_seen += 1

        max_win = max(2, int(self.config.max_telemetry_window))
        buf = self._telemetry.buffers.get(ch_clean)
        if buf is None:
            buf = deque(maxlen=max_win)
            self._telemetry.buffers[ch_clean] = buf
        buf.append((ts, val_f))
        if unit:
            self._telemetry.units[ch_clean] = unit
        self._telemetry.pending_since_commit[ch_clean] = (
            self._telemetry.pending_since_commit.get(ch_clean, 0) + 1
        )

        batch_thresh = max(1, int(self.config.telemetry_commit_batch))
        ready = (self._telemetry.pending_since_commit[ch_clean] >= batch_thresh or flush) and len(
            buf
        ) >= 2
        if not ready:
            return LiveStreamUpdate(
                tenant_id=self.tenant_id,
                scene_id=self.scene_id,
                stream_kind="telemetry.sample",
                timestamp_s=ts,
                is_speaking=self._vad.is_speaking(),
            )

        t0 = buf[0][0]
        dt_span = max(0.05, buf[-1][0] - t0)
        sample_rate_hz = max(1.0, float(len(buf) - 1) / dt_span)
        spec = SensoryChannelSpec(
            channel_id=ch_clean,
            modality=ModalitySource.PROPRIOCEPTIVE,
            unit=self._telemetry.units.get(ch_clean, ""),
            sample_rate_hz=sample_rate_hz,
        )
        pkt = SensoryPacket(
            signals_1d={ch_clean: [float(v) for _, v in buf]},
            channels={ch_clean: spec},
            timestamp_s=t0,
        )
        self._sen_derender.commit_to_workspace(
            self._workspace,
            pkt,
            tenant_id=self.tenant_id,
            scene_id=self.scene_id,
            use_native=self.config.use_native,
        )
        self._telemetry.pending_since_commit[ch_clean] = 0

        corr_count, verified, self_taught = self._run_cross_modal_sync()
        curiosity = self._open_curiosity_dicts()
        return LiveStreamUpdate(
            tenant_id=self.tenant_id,
            scene_id=self.scene_id,
            stream_kind="telemetry.sample",
            timestamp_s=ts,
            is_speaking=self._vad.is_speaking(),
            self_taught_labels=self_taught,
            correlations_committed=corr_count,
            verified_beliefs=verified,
            curiosity_prompts=curiosity,
            telemetry_channels_committed=(ch_clean,),
        )

    def resolve_curiosity(
        self,
        hypothesis_id: str,
        label: str,
        *,
        image_bytes: bytes | None = None,
        wav_bytes: bytes | None = None,
        speaker_id: str = "live_stream_user",
        lang: str = "en",
    ) -> LiveStreamUpdate:
        """Resolve an open curiosity hypothesis mid-stream and refresh open prompts."""
        out = self._learner.resolve_curiosity_with_label(
            self._workspace,
            hypothesis_id=hypothesis_id,
            label=label,
            tenant_id=self.tenant_id,
            image_bytes=image_bytes,
            wav_bytes=wav_bytes,
            speaker_id=speaker_id,
            lang=lang,
            use_native=self.config.use_native,
        )
        corr_count, verified, _ = self._run_cross_modal_sync()
        curiosity = self._open_curiosity_dicts()
        resolved_labels = _labels_from_outcome(
            self._workspace, out.learned_concept_ids, out.newly_bound_words
        ) or (label.strip().lower().replace(" ", "_"),)
        return LiveStreamUpdate(
            tenant_id=self.tenant_id,
            scene_id=self.scene_id,
            stream_kind="curiosity.resolve",
            timestamp_s=self._last_timestamp_s,
            is_speaking=self._vad.is_speaking(),
            self_taught_labels=resolved_labels,
            correlations_committed=corr_count,
            verified_beliefs=verified,
            curiosity_prompts=curiosity,
        )

    def status_snapshot(self) -> dict[str, Any]:
        """Return bounded sliding-window & open curiosity snapshot for this stream."""
        return {
            "tenant_id": self.tenant_id,
            "scene_id": self.scene_id,
            "principal_id": self.principal_id,
            "producer_id": self.producer_id,
            "clock_domain": self.config.clock_domain,
            "native_vad": self._vad.is_native,
            "is_speaking": self._vad.is_speaking(),
            "noise_floor_rms": round(self._vad.noise_floor_rms(), 5),
            "total_audio_samples": self._vad.total_samples_seen(),
            "audio_chunks_seen": self._audio_chunks_seen,
            "vad_segments_emitted": self._vad_segments_total,
            "camera_frames_seen": self._camera_frames_seen,
            "camera_window_len": len(self._camera_window),
            "telemetry_samples_seen": self._telemetry_samples_seen,
            "telemetry_windows": {ch: len(buf) for ch, buf in self._telemetry.buffers.items()},
            "open_curiosity": list(self._open_curiosity_dicts()),
        }


__all__ = [
    "LiveMultimodalStreamSession",
    "LiveStreamConfig",
    "LiveStreamUpdate",
    "StreamingSpeechVadAdapter",
]
