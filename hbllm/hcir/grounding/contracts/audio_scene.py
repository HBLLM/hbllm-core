"""Canonical Symbolic Audio Form and Real-Time Soundscape Patch Contracts.

Provides a domain-agnostic, time-relative intermediate representation (IR)
shared across:
  1. Audio (general sounds + speech) -> Symbolic Sound Graph (HCIR EventNodes)
  2. Symbolic Sound Graph -> Real-Time Soundscape / Synthesizer (delta patch stream)
  3. Bi-directional Soundscape Input -> ObservationEnvelope (active perception)
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from hbllm.hcir.grounding.contracts.enums import ModalitySource, TrafficClass
from hbllm.hcir.grounding.contracts.observation import (
    CoordinateType,
    ObservationEnvelope,
    ReferenceFrame,
)

_SLOT_TOKEN_RE = re.compile(r"\{\{([a-zA-Z0-9_]+)\}\}")


def _blake3_or_sha256(payload: bytes) -> str:
    try:
        import hbllm_hcir_graph  # type: ignore[import-not-found]

        return str(hbllm_hcir_graph.blake3_hash(payload))
    except ImportError:
        return hashlib.sha256(payload).hexdigest()


class SoundOp(StrEnum):
    """Universal acoustic, speech, and temporal composition primitives."""

    MIX = "mix"
    SEQUENCE = "sequence"
    TONE = "tone"
    HARMONIC = "harmonic"
    CHIRP = "chirp"
    PULSE = "pulse"
    NOISE = "noise"
    SPEECH = "speech"
    REPEAT = "repeat"


class AudioPatchOpType(StrEnum):
    """Delta operations emitted over the real-time soundscape wire protocol."""

    CLEAR = "clear"
    UPSERT = "upsert"
    MODULATE = "modulate"
    REMOVE = "remove"
    TRANSPORT = "transport"


class AudioEventOrigin(StrEnum):
    """Provenance tag preventing HCIR -> Studio WS -> Observation feedback loops."""

    HCIR_PROJECTION = "hcir_projection"
    USER_INPUT = "user_input"
    SYSTEM_RESYNC = "system_resync"


@dataclass(frozen=True)
class EnvelopeADSR:
    """Domain-blind ADSR amplitude envelope in seconds / normalized sustain."""

    attack_s: float = 0.01
    decay_s: float = 0.05
    sustain: float = 0.7
    release_s: float = 0.05

    def to_dict(self) -> dict[str, float]:
        return {
            "attack_s": float(self.attack_s),
            "decay_s": float(self.decay_s),
            "sustain": float(self.sustain),
            "release_s": float(self.release_s),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EnvelopeADSR:
        return cls(
            attack_s=float(data.get("attack_s", 0.01)),
            decay_s=float(data.get("decay_s", 0.05)),
            sustain=float(data.get("sustain", 0.7)),
            release_s=float(data.get("release_s", 0.05)),
        )


@dataclass(frozen=True)
class AudioPlacement:
    """Temporal and gain placement of a symbolic sound event."""

    start_s: float = 0.0
    duration_s: float = 0.25
    gain: float = 0.6
    pan: float = 0.0
    pitch_shift_semitones: float = 0.0

    def as_tuple(self) -> tuple[float, float, float, float, float]:
        return (
            float(self.start_s),
            float(self.duration_s),
            float(self.gain),
            float(self.pan),
            float(self.pitch_shift_semitones),
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "start_s": float(self.start_s),
            "duration_s": float(self.duration_s),
            "gain": float(self.gain),
            "pan": float(self.pan),
            "pitch_shift_semitones": float(self.pitch_shift_semitones),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | list[float] | tuple[float, ...]) -> AudioPlacement:
        if isinstance(data, (list, tuple)):
            vals = list(data) + [0.0, 0.25, 0.6, 0.0, 0.0]
            return cls(
                start_s=float(vals[0]),
                duration_s=float(vals[1]),
                gain=float(vals[2]),
                pan=float(vals[3]),
                pitch_shift_semitones=float(vals[4]),
            )
        return cls(
            start_s=float(data.get("start_s", 0.0)),
            duration_s=float(data.get("duration_s", 0.25)),
            gain=float(data.get("gain", 0.6)),
            pan=float(data.get("pan", 0.0)),
            pitch_shift_semitones=float(data.get("pitch_shift_semitones", 0.0)),
        )


def _substitute_str(value: str | None, slots: Mapping[str, Any]) -> str | None:
    if value is None or "{{" not in value:
        return value
    return _SLOT_TOKEN_RE.sub(lambda m: str(slots.get(m.group(1), m.group(0))), value)


def _substitute_float(value: float | str | None, slots: Mapping[str, Any]) -> float | None:
    if value is None:
        return None
    if isinstance(value, str):
        m = _SLOT_TOKEN_RE.fullmatch(value.strip())
        if m and m.group(1) in slots:
            return float(slots[m.group(1)])
        return float(value)
    return float(value)


@dataclass(frozen=True)
class SoundNode:
    """Recursive, homoiconic AST node describing an acoustic event or speech span."""

    op: SoundOp
    id: str = ""
    f0_hz: float | None = None
    f1_hz: float | None = None
    harmonics: tuple[float, ...] = ()
    spectral_centroid_hz: float | None = None
    bandwidth_hz: float | None = None
    text: str | None = None
    lang: str | None = None
    speaker_id: str | None = None
    count: int | None = None
    step_s: float | None = None
    envelope: EnvelopeADSR | None = None
    placement: AudioPlacement | None = None
    children: tuple[SoundNode, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.op, str) and not isinstance(self.op, SoundOp):
            object.__setattr__(self, "op", SoundOp(self.op))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"op": self.op.value}
        if self.id:
            out["id"] = self.id
        for attr in (
            "f0_hz",
            "f1_hz",
            "spectral_centroid_hz",
            "bandwidth_hz",
            "text",
            "lang",
            "speaker_id",
            "count",
            "step_s",
        ):
            val = getattr(self, attr)
            if val is not None:
                out[attr] = val
        if self.harmonics:
            out["harmonics"] = [float(h) for h in self.harmonics]
        if self.envelope is not None:
            out["envelope"] = self.envelope.to_dict()
        if self.placement is not None:
            out["placement"] = self.placement.to_dict()
        if self.children:
            out["children"] = [c.to_dict() for c in self.children]
        if self.metadata:
            out["metadata"] = dict(self.metadata)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SoundNode:
        raw_harm = data.get("harmonics") or ()
        harmonics = tuple(float(h) for h in raw_harm)
        env_raw = data.get("envelope")
        envelope = (
            env_raw
            if isinstance(env_raw, EnvelopeADSR)
            else (EnvelopeADSR.from_dict(env_raw) if isinstance(env_raw, Mapping) else None)
        )
        pl_raw = data.get("placement")
        placement = (
            pl_raw
            if isinstance(pl_raw, AudioPlacement)
            else (
                AudioPlacement.from_dict(pl_raw)
                if isinstance(pl_raw, (Mapping, list, tuple))
                else None
            )
        )
        raw_children = data.get("children") or ()
        children = tuple(c if isinstance(c, SoundNode) else cls.from_dict(c) for c in raw_children)
        return cls(
            op=SoundOp(str(data["op"])),
            id=str(data.get("id", "")),
            f0_hz=float(data["f0_hz"]) if data.get("f0_hz") is not None else None,
            f1_hz=float(data["f1_hz"]) if data.get("f1_hz") is not None else None,
            harmonics=harmonics,
            spectral_centroid_hz=(
                float(data["spectral_centroid_hz"])
                if data.get("spectral_centroid_hz") is not None
                else None
            ),
            bandwidth_hz=(
                float(data["bandwidth_hz"]) if data.get("bandwidth_hz") is not None else None
            ),
            text=str(data["text"]) if data.get("text") is not None else None,
            lang=str(data["lang"]) if data.get("lang") is not None else None,
            speaker_id=(str(data["speaker_id"]) if data.get("speaker_id") is not None else None),
            count=int(data["count"]) if data.get("count") is not None else None,
            step_s=float(data["step_s"]) if data.get("step_s") is not None else None,
            envelope=envelope,
            placement=placement,
            children=children,
            metadata=dict(data.get("metadata") or {}),
        )

    def substitute_slots(self, slots: Mapping[str, Any]) -> SoundNode:
        """Specialize ``{{slot}}`` tokens in text or numeric parameters (via metadata/slots)."""
        if not slots:
            return self
        meta = dict(self.metadata)
        f0 = _substitute_float(meta.get("f0_slot", self.f0_hz), slots)
        f1 = _substitute_float(meta.get("f1_slot", self.f1_hz), slots)
        if "f0_hz" in slots and self.id and f"{self.id}.f0_hz" in slots:
            f0 = float(slots[f"{self.id}.f0_hz"])
        elif "f0_hz" in slots and self.op in (SoundOp.TONE, SoundOp.HARMONIC, SoundOp.CHIRP):
            f0 = float(slots["f0_hz"])
        if "f1_hz" in slots and self.op == SoundOp.CHIRP:
            f1 = float(slots["f1_hz"])
        new_children = tuple(c.substitute_slots(slots) for c in self.children)
        return SoundNode(
            op=self.op,
            id=self.id,
            f0_hz=f0,
            f1_hz=f1,
            harmonics=self.harmonics,
            spectral_centroid_hz=self.spectral_centroid_hz,
            bandwidth_hz=self.bandwidth_hz,
            text=_substitute_str(self.text, slots),
            lang=_substitute_str(self.lang, slots),
            speaker_id=_substitute_str(self.speaker_id, slots),
            count=self.count,
            step_s=self.step_s,
            envelope=self.envelope,
            placement=self.placement,
            children=new_children,
            metadata=meta,
        )

    def content_hash(self) -> str:
        """Compute deterministic content hash for soundscape diffing."""
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
        return _blake3_or_sha256(canonical)


@dataclass(frozen=True)
class SpeechSpan:
    """Temporally grounded speech utterance bound to start/end timestamps."""

    text: str
    start_s: float
    end_s: float
    confidence: float = 1.0
    lang: str = "en"
    speaker_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "start_s": float(self.start_s),
            "end_s": float(self.end_s),
            "confidence": float(self.confidence),
            "lang": self.lang,
            "speaker_id": self.speaker_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SpeechSpan:
        return cls(
            text=str(data.get("text", "")),
            start_s=float(data.get("start_s", 0.0)),
            end_s=float(data.get("end_s", 0.0)),
            confidence=float(data.get("confidence", 1.0)),
            lang=str(data.get("lang", "en")),
            speaker_id=str(data.get("speaker_id", "")),
        )


@dataclass(frozen=True)
class SymbolicSoundForm:
    """Time-invariant prototype or acoustic concept sound form stored in HCIR."""

    form_id: str
    root: SoundNode
    concept_ref: str = ""
    slots: dict[str, Any] = field(default_factory=dict)
    affordances: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "form_id": self.form_id,
            "root": self.root.to_dict(),
            "concept_ref": self.concept_ref,
            "slots": dict(self.slots),
            "affordances": list(self.affordances),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SymbolicSoundForm:
        raw_root = data["root"]
        root = raw_root if isinstance(raw_root, SoundNode) else SoundNode.from_dict(raw_root)
        return cls(
            form_id=str(data.get("form_id", "")),
            root=root,
            concept_ref=str(data.get("concept_ref", "")),
            slots=dict(data.get("slots") or {}),
            affordances=tuple(str(a) for a in (data.get("affordances") or ())),
        )


@dataclass(frozen=True)
class AudioPatchOp:
    """Single atomic operation inside an ``AudioPatch``."""

    op: AudioPatchOpType
    id: str = ""
    track: int = 0
    placement: tuple[float, float, float, float, float] | None = None
    node: dict[str, Any] | None = None
    transport: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if isinstance(self.op, str) and not isinstance(self.op, AudioPatchOpType):
            object.__setattr__(self, "op", AudioPatchOpType(self.op))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"op": self.op.value}
        if self.id:
            out["id"] = self.id
        if self.track != 0 or self.op == AudioPatchOpType.UPSERT:
            out["track"] = int(self.track)
        if self.placement is not None:
            out["placement"] = [float(v) for v in self.placement]
        if self.node is not None:
            out["node"] = dict(self.node)
        if self.transport is not None:
            out["transport"] = dict(self.transport)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AudioPatchOp:
        raw_pl = data.get("placement")
        placement: tuple[float, float, float, float, float] | None = None
        if isinstance(raw_pl, (list, tuple)) and len(raw_pl) >= 2:
            vals = list(raw_pl) + [0.0, 0.25, 0.6, 0.0, 0.0]
            placement = (
                float(vals[0]),
                float(vals[1]),
                float(vals[2]),
                float(vals[3]),
                float(vals[4]),
            )
        return cls(
            op=AudioPatchOpType(str(data["op"])),
            id=str(data.get("id", "")),
            track=int(data.get("track", 0)),
            placement=placement,
            node=dict(data["node"]) if isinstance(data.get("node"), Mapping) else None,
            transport=(
                dict(data["transport"]) if isinstance(data.get("transport"), Mapping) else None
            ),
        )


@dataclass(frozen=True)
class AudioPatch:
    """Tenant-scoped soundscape delta frame transmitted over WebSocket or kernel bus."""

    tenant_id: str
    scene_id: str
    seq: int
    ops: tuple[AudioPatchOp, ...]
    sample_rate: int = 16000
    duration_s: float = 0.0
    sim_branch: str = "main"
    base_revision: int = 0
    target_revision: int = 0
    event_origin: AudioEventOrigin = AudioEventOrigin.HCIR_PROJECTION
    correlation_id: str = ""
    timestamp: float = field(default_factory=time.time)
    type: str = "audio.patch"

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "tenant_id": self.tenant_id,
            "scene_id": self.scene_id,
            "seq": int(self.seq),
            "sample_rate": int(self.sample_rate),
            "duration_s": float(self.duration_s),
            "sim_branch": self.sim_branch,
            "base_revision": int(self.base_revision),
            "target_revision": int(self.target_revision),
            "event_origin": self.event_origin.value,
            "correlation_id": self.correlation_id,
            "timestamp": float(self.timestamp),
            "ops": [op.to_dict() for op in self.ops],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AudioPatch:
        raw_ops = data.get("ops") or ()
        ops = tuple(
            op if isinstance(op, AudioPatchOp) else AudioPatchOp.from_dict(op) for op in raw_ops
        )
        raw_origin = str(data.get("event_origin", AudioEventOrigin.HCIR_PROJECTION.value))
        try:
            origin = AudioEventOrigin(raw_origin)
        except ValueError:
            origin = AudioEventOrigin.HCIR_PROJECTION
        return cls(
            tenant_id=str(data.get("tenant_id", "default")),
            scene_id=str(data.get("scene_id", "default")),
            seq=int(data.get("seq", 0)),
            ops=ops,
            sample_rate=int(data.get("sample_rate", 16000)),
            duration_s=float(data.get("duration_s", 0.0)),
            sim_branch=str(data.get("sim_branch", "main")),
            base_revision=int(data.get("base_revision", 0)),
            target_revision=int(data.get("target_revision", 0)),
            event_origin=origin,
            correlation_id=str(data.get("correlation_id", "")),
            timestamp=float(data.get("timestamp", time.time())),
            type=str(data.get("type", "audio.patch")),
        )


@dataclass(frozen=True)
class AudioInputEvent:
    """Client-to-server interactive event on the real-time soundscape."""

    scene_id: str
    event: str
    time_s: float = 0.0
    hit_event_id: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)
    base_revision: int | None = None
    event_origin: AudioEventOrigin = AudioEventOrigin.USER_INPUT
    correlation_id: str = ""
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "audio.input",
            "scene_id": self.scene_id,
            "event": self.event,
            "time_s": float(self.time_s),
            "hit_event_id": self.hit_event_id,
            "payload": dict(self.payload),
            "base_revision": self.base_revision,
            "event_origin": self.event_origin.value,
            "correlation_id": self.correlation_id,
            "timestamp": float(self.timestamp),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AudioInputEvent:
        hit = data.get("hit_event_id")
        raw_base_rev = data.get("base_revision")
        base_rev = int(raw_base_rev) if raw_base_rev is not None else None
        raw_origin = str(data.get("event_origin", AudioEventOrigin.USER_INPUT.value))
        try:
            origin = AudioEventOrigin(raw_origin)
        except ValueError:
            origin = AudioEventOrigin.USER_INPUT
        return cls(
            scene_id=str(data.get("scene_id", "default")),
            event=str(data.get("event", "trigger")),
            time_s=float(data.get("time_s", 0.0)),
            hit_event_id=str(hit) if hit is not None else None,
            payload=dict(data.get("payload") or {}),
            base_revision=base_rev,
            event_origin=origin,
            correlation_id=str(data.get("correlation_id", "")),
            timestamp=float(data.get("timestamp", time.time())),
        )

    def to_observation_envelope(
        self,
        tenant_id: str,
        sequence_number: int = 0,
    ) -> ObservationEnvelope:
        """Convert this interactive soundscape event into a governed ObservationEnvelope."""
        frame = ReferenceFrame.generic_nd(
            dimensions=1,
            coordinate_type=CoordinateType.CONTINUOUS,
            frame_id=f"audio_time_{self.scene_id}",
            axes=("time_s",),
            unit="second",
        )
        return ObservationEnvelope.create(
            observation_id=f"obs_audio_{uuid.uuid4().hex[:10]}",
            source_modality=ModalitySource.AUDIO,
            source_channel_id=f"soundscape:{tenant_id}:{self.scene_id}",
            traffic_class=TrafficClass.CLASS_DISCRETE,
            sequence_number=max(0, int(sequence_number)),
            raw_payload_ref=f"soundscape://{tenant_id}/{self.scene_id}/{self.event}",
            metadata={
                "tenant_id": tenant_id,
                "scene_id": self.scene_id,
                "event": self.event,
                "time_s": float(self.time_s),
                "hit_event_id": self.hit_event_id,
                "payload": dict(self.payload),
                "base_revision": self.base_revision,
                "event_origin": self.event_origin.value,
                "correlation_id": self.correlation_id,
            },
            wall_timestamp=self.timestamp if self.timestamp > 0 else time.time(),
            reference_frame=frame,
        )


@dataclass(frozen=True)
class GroundTruthAudioEvent:
    """Independent ground-truth reference event for evaluating symbolic audio recovery."""

    event_id: str
    kind: str
    start_s: float
    duration_s: float
    semantic_label: str | None = None
    f0_hz: float | None = None
    f1_hz: float | None = None

    @property
    def end_s(self) -> float:
        return float(self.start_s) + max(0.0, float(self.duration_s))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "event_id": self.event_id,
            "kind": self.kind,
            "start_s": float(self.start_s),
            "duration_s": float(self.duration_s),
            "semantic_label": self.semantic_label,
        }
        if self.f0_hz is not None:
            out["f0_hz"] = float(self.f0_hz)
        if self.f1_hz is not None:
            out["f1_hz"] = float(self.f1_hz)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GroundTruthAudioEvent:
        return cls(
            event_id=str(data.get("event_id", "")),
            kind=str(data.get("kind", "")),
            start_s=float(data.get("start_s", 0.0)),
            duration_s=float(data.get("duration_s", 0.0)),
            semantic_label=(
                str(data["semantic_label"]) if data.get("semantic_label") is not None else None
            ),
            f0_hz=float(data["f0_hz"]) if data.get("f0_hz") is not None else None,
            f1_hz=float(data["f1_hz"]) if data.get("f1_hz") is not None else None,
        )


@dataclass(frozen=True)
class SegmentReconstructionMeasurement:
    """Per-segment acoustic, envelope, and temporal alignment measurements."""

    segment_id: str
    start_s: float
    end_s: float
    acoustic_error: float
    envelope_error: float
    temporal_iou: float
    onset_error_s: float
    offset_error_s: float
    matched_reference_id: str | None = None
    predicted_kind: str = ""
    reference_kind: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment_id": self.segment_id,
            "start_s": float(self.start_s),
            "end_s": float(self.end_s),
            "acoustic_error": float(self.acoustic_error),
            "envelope_error": float(self.envelope_error),
            "temporal_iou": float(self.temporal_iou),
            "onset_error_s": float(self.onset_error_s),
            "offset_error_s": float(self.offset_error_s),
            "matched_reference_id": self.matched_reference_id,
            "predicted_kind": self.predicted_kind,
            "reference_kind": self.reference_kind,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SegmentReconstructionMeasurement:
        return cls(
            segment_id=str(data.get("segment_id", "")),
            start_s=float(data.get("start_s", 0.0)),
            end_s=float(data.get("end_s", 0.0)),
            acoustic_error=float(data.get("acoustic_error", 0.0)),
            envelope_error=float(data.get("envelope_error", 0.0)),
            temporal_iou=float(data.get("temporal_iou", 0.0)),
            onset_error_s=float(data.get("onset_error_s", 0.0)),
            offset_error_s=float(data.get("offset_error_s", 0.0)),
            matched_reference_id=(
                str(data["matched_reference_id"])
                if data.get("matched_reference_id") is not None
                else None
            ),
            predicted_kind=str(data.get("predicted_kind", "")),
            reference_kind=(
                str(data["reference_kind"]) if data.get("reference_kind") is not None else None
            ),
        )


@dataclass(frozen=True)
class AudioVerificationMetrics:
    """Four-axis verification contract separating acoustic, temporal, primitive, and semantic error."""

    acoustic_reconstruction_error: float
    temporal_reconstruction_error: float
    primitive_classification_error: float | None
    semantic_grounding_error: float | None
    compared_duration_s: float
    sample_rate: int
    mean_temporal_iou: float = 0.0
    mean_onset_error_s: float = 0.0
    mean_offset_error_s: float = 0.0
    segment_measurements: tuple[SegmentReconstructionMeasurement, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "acoustic_reconstruction_error": float(self.acoustic_reconstruction_error),
            "temporal_reconstruction_error": float(self.temporal_reconstruction_error),
            "primitive_classification_error": (
                float(self.primitive_classification_error)
                if self.primitive_classification_error is not None
                else None
            ),
            "semantic_grounding_error": (
                float(self.semantic_grounding_error)
                if self.semantic_grounding_error is not None
                else None
            ),
            "compared_duration_s": float(self.compared_duration_s),
            "sample_rate": int(self.sample_rate),
            "mean_temporal_iou": float(self.mean_temporal_iou),
            "mean_onset_error_s": float(self.mean_onset_error_s),
            "mean_offset_error_s": float(self.mean_offset_error_s),
            "segment_measurements": [m.to_dict() for m in self.segment_measurements],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AudioVerificationMetrics:
        raw_segs = data.get("segment_measurements") or ()
        segs = tuple(
            s
            if isinstance(s, SegmentReconstructionMeasurement)
            else SegmentReconstructionMeasurement.from_dict(s)
            for s in raw_segs
        )
        pce = data.get("primitive_classification_error")
        sge = data.get("semantic_grounding_error")
        return cls(
            acoustic_reconstruction_error=float(data.get("acoustic_reconstruction_error", 0.0)),
            temporal_reconstruction_error=float(data.get("temporal_reconstruction_error", 0.0)),
            primitive_classification_error=float(pce) if pce is not None else None,
            semantic_grounding_error=float(sge) if sge is not None else None,
            compared_duration_s=float(data.get("compared_duration_s", 0.0)),
            sample_rate=int(data.get("sample_rate", 16000)),
            mean_temporal_iou=float(data.get("mean_temporal_iou", 0.0)),
            mean_onset_error_s=float(data.get("mean_onset_error_s", 0.0)),
            mean_offset_error_s=float(data.get("mean_offset_error_s", 0.0)),
            segment_measurements=segs,
        )


@dataclass(frozen=True)
class UnknownAcousticStructure:
    """Explicit representation of an observed acoustic structure not yet grounded to a known concept.

    Keeps reconstruction error, structural novelty, membership uncertainty, and grounding
    uncertainty strictly orthogonal rather than conflating novelty with poor reconstruction.
    """

    observation_id: str
    structure_id: str
    acoustic_signature: dict[str, float]
    temporal_signature: dict[str, float]
    reconstruction_error: float
    membership_uncertainty: float
    novelty_score: float
    grounding_uncertainty: float = 1.0
    candidate_matches: tuple[str, ...] = ()
    evidence_refs: tuple[str, ...] = ()
    discovery_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "observation_id": self.observation_id,
            "structure_id": self.structure_id,
            "acoustic_signature": {k: float(v) for k, v in self.acoustic_signature.items()},
            "temporal_signature": {k: float(v) for k, v in self.temporal_signature.items()},
            "reconstruction_error": float(self.reconstruction_error),
            "membership_uncertainty": float(self.membership_uncertainty),
            "novelty_score": float(self.novelty_score),
            "grounding_uncertainty": float(self.grounding_uncertainty),
            "candidate_matches": list(self.candidate_matches),
            "evidence_refs": list(self.evidence_refs),
            "discovery_reason": self.discovery_reason,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> UnknownAcousticStructure:
        return cls(
            observation_id=str(data.get("observation_id", "")),
            structure_id=str(data.get("structure_id", "")),
            acoustic_signature={
                str(k): float(v) for k, v in dict(data.get("acoustic_signature") or {}).items()
            },
            temporal_signature={
                str(k): float(v) for k, v in dict(data.get("temporal_signature") or {}).items()
            },
            reconstruction_error=float(data.get("reconstruction_error", 0.0)),
            membership_uncertainty=float(data.get("membership_uncertainty", 1.0)),
            novelty_score=float(data.get("novelty_score", 1.0)),
            grounding_uncertainty=float(data.get("grounding_uncertainty", 1.0)),
            candidate_matches=tuple(str(m) for m in (data.get("candidate_matches") or ())),
            evidence_refs=tuple(str(r) for r in (data.get("evidence_refs") or ())),
            discovery_reason=str(data.get("discovery_reason", "")),
        )

    def content_hash(self) -> str:
        """Compute deterministic content hash for deduplication across observations."""
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
        return _blake3_or_sha256(canonical)
