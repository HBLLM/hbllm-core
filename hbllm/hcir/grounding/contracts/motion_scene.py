"""Canonical Symbolic Motion & Video Trajectory Contracts (M2).

Domain-agnostic kinematic intermediate representation supporting:
  1. Video Frame Sequences / Trajectory Tracks -> Symbolic Motion Graph (HCIR)
  2. Symbolic Motion Graph -> Synthesized Trajectories & Animated ScenePatches
  3. Coordinate-frame transformation invariance (entity identity preserved across transforms)
  4. 4-channel motion analysis-by-synthesis verification metrics
"""

from __future__ import annotations

import json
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
from hbllm.hcir.grounding.contracts.scene import (
    _blake3_or_sha256,
    _canonicalize_json_value,
)


class MotionOp(StrEnum):
    """Universal mathematical kinematic and dyadic motion primitives."""

    REST = "rest"
    TRANSLATE = "translate"
    ROTATE = "rotate"
    OSCILLATE = "oscillate"
    ORBIT = "orbit"
    IMPULSE = "impulse"
    APPROACH = "approach"
    RECEDE = "recede"
    FOLLOW = "follow"
    COLLIDE = "collide"
    COMPOSITE = "composite"


class MotionPatchOpType(StrEnum):
    """Delta operations emitted for symbolic motion streams."""

    CLEAR = "clear"
    UPSERT = "upsert"
    TRANSFORM = "transform"
    REMOVE = "remove"


class MotionEventOrigin(StrEnum):
    """Authoritative origin tag separating user/clip inputs from system projections."""

    USER_INPUT = "user_input"
    HCIR_PROJECTION = "hcir_projection"
    SYSTEM_REPLAY = "system_replay"


@dataclass(frozen=True)
class TrajectoryKeyframe:
    """Single timestamped 2D/3D pose + finite-difference kinematics sample."""

    t_s: float
    x: float
    y: float
    z: float = 0.0
    rot: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    ax: float = 0.0
    ay: float = 0.0
    az: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return {
            "t_s": float(self.t_s),
            "x": float(self.x),
            "y": float(self.y),
            "z": float(self.z),
            "rot": float(self.rot),
            "vx": float(self.vx),
            "vy": float(self.vy),
            "vz": float(self.vz),
            "ax": float(self.ax),
            "ay": float(self.ay),
            "az": float(self.az),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TrajectoryKeyframe:
        return cls(
            t_s=float(data.get("t_s", 0.0)),
            x=float(data.get("x", 0.0)),
            y=float(data.get("y", 0.0)),
            z=float(data.get("z", 0.0)),
            rot=float(data.get("rot", 0.0)),
            vx=float(data.get("vx", 0.0)),
            vy=float(data.get("vy", 0.0)),
            vz=float(data.get("vz", 0.0)),
            ax=float(data.get("ax", 0.0)),
            ay=float(data.get("ay", 0.0)),
            az=float(data.get("az", 0.0)),
        )


@dataclass(frozen=True)
class MotionNode:
    """Composable symbolic AST node representing parametric or dyadic motion."""

    op: MotionOp
    id: str = ""
    entity_id: str = ""
    secondary_entity_id: str | None = None
    start_s: float = 0.0
    duration_s: float = 0.0
    x0: float = 0.0
    y0: float = 0.0
    z0: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    ax: float = 0.0
    ay: float = 0.0
    az: float = 0.0
    rot0: float = 0.0
    omega: float = 0.0
    amplitude: float = 0.0
    freq_hz: float = 0.0
    phase_rad: float = 0.0
    axis_x: float = 1.0
    axis_y: float = 0.0
    radius: float = 0.0
    keyframes: tuple[TrajectoryKeyframe, ...] = ()
    children: tuple[MotionNode, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.op, str) and not isinstance(self.op, MotionOp):
            object.__setattr__(self, "op", MotionOp(self.op))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "op": self.op.value,
            "id": self.id,
            "entity_id": self.entity_id,
            "start_s": float(self.start_s),
            "duration_s": float(self.duration_s),
            "x0": float(self.x0),
            "y0": float(self.y0),
            "z0": float(self.z0),
            "vx": float(self.vx),
            "vy": float(self.vy),
            "vz": float(self.vz),
            "ax": float(self.ax),
            "ay": float(self.ay),
            "az": float(self.az),
            "rot0": float(self.rot0),
            "omega": float(self.omega),
            "amplitude": float(self.amplitude),
            "freq_hz": float(self.freq_hz),
            "phase_rad": float(self.phase_rad),
            "axis_x": float(self.axis_x),
            "axis_y": float(self.axis_y),
            "radius": float(self.radius),
        }
        if self.secondary_entity_id is not None:
            out["secondary_entity_id"] = self.secondary_entity_id
        if self.keyframes:
            out["keyframes"] = [k.to_dict() for k in self.keyframes]
        if self.children:
            out["children"] = [c.to_dict() for c in self.children]
        if self.metadata:
            out["metadata"] = dict(self.metadata)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MotionNode:
        kfs = tuple(
            k if isinstance(k, TrajectoryKeyframe) else TrajectoryKeyframe.from_dict(k)
            for k in (data.get("keyframes") or ())
        )
        kids = tuple(
            c if isinstance(c, MotionNode) else cls.from_dict(c)
            for c in (data.get("children") or ())
        )
        sec = data.get("secondary_entity_id")
        return cls(
            op=MotionOp(str(data["op"])),
            id=str(data.get("id", "")),
            entity_id=str(data.get("entity_id", "")),
            secondary_entity_id=str(sec) if sec is not None else None,
            start_s=float(data.get("start_s", 0.0)),
            duration_s=float(data.get("duration_s", 0.0)),
            x0=float(data.get("x0", 0.0)),
            y0=float(data.get("y0", 0.0)),
            z0=float(data.get("z0", 0.0)),
            vx=float(data.get("vx", 0.0)),
            vy=float(data.get("vy", 0.0)),
            vz=float(data.get("vz", 0.0)),
            ax=float(data.get("ax", 0.0)),
            ay=float(data.get("ay", 0.0)),
            az=float(data.get("az", 0.0)),
            rot0=float(data.get("rot0", 0.0)),
            omega=float(data.get("omega", 0.0)),
            amplitude=float(data.get("amplitude", 0.0)),
            freq_hz=float(data.get("freq_hz", 0.0)),
            phase_rad=float(data.get("phase_rad", 0.0)),
            axis_x=float(data.get("axis_x", 1.0)),
            axis_y=float(data.get("axis_y", 0.0)),
            radius=float(data.get("radius", 0.0)),
            keyframes=kfs,
            children=kids,
            metadata=dict(data.get("metadata") or {}),
        )

    def content_hash(self) -> str:
        """Compute deterministic canonicalized content hash for motion diffing."""
        payload = {"schema_version": 2, **_canonicalize_json_value(self.to_dict())}
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return _blake3_or_sha256(canonical)


@dataclass(frozen=True)
class MotionProvenance:
    """10-field causal & extraction provenance attached to every Stage-2/3 motion hypothesis."""

    source_id: str
    source_hash: str
    extractor_id: str
    extractor_version: str
    track_id: str
    coordinate_frame_id: str
    confidence: float
    derived_from: tuple[str, ...] = ()
    observed_at: float = field(default_factory=time.time)
    schema_version: int = 2

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "source_hash": self.source_hash,
            "extractor_id": self.extractor_id,
            "extractor_version": self.extractor_version,
            "track_id": self.track_id,
            "coordinate_frame_id": self.coordinate_frame_id,
            "confidence": float(self.confidence),
            "derived_from": list(self.derived_from),
            "observed_at": float(self.observed_at),
            "schema_version": int(self.schema_version),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MotionProvenance:
        return cls(
            source_id=str(data.get("source_id", "")),
            source_hash=str(data.get("source_hash", "")),
            extractor_id=str(data.get("extractor_id", "")),
            extractor_version=str(data.get("extractor_version", "2.0.0")),
            track_id=str(data.get("track_id", "")),
            coordinate_frame_id=str(data.get("coordinate_frame_id", "world_2d")),
            confidence=float(data.get("confidence", 0.0)),
            derived_from=tuple(str(x) for x in (data.get("derived_from") or ())),
            observed_at=float(data.get("observed_at", 0.0)),
            schema_version=int(data.get("schema_version", 2)),
        )


@dataclass(frozen=True)
class MotionAlternative:
    """Candidate alternative kinematic model for ambiguity retention."""

    kind: str
    confidence: float
    node: MotionNode

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "confidence": float(self.confidence),
            "node": self.node.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MotionAlternative:
        raw_n = data["node"]
        node = raw_n if isinstance(raw_n, MotionNode) else MotionNode.from_dict(raw_n)
        return cls(kind=str(data["kind"]), confidence=float(data.get("confidence", 0.0)), node=node)


@dataclass(frozen=True)
class MotionPrimitiveHypothesis:
    """Stage-2 epistemic hypothesis for a motion primitive prior to commitment."""

    primitive_id: str
    entity_id: str
    primary_kind: str
    motion: MotionNode
    confidence: float
    source_evidence_ref: str
    coordinate_frame_id: str
    alternatives: tuple[MotionAlternative, ...] = ()
    provenance: MotionProvenance | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "primitive_id": self.primitive_id,
            "entity_id": self.entity_id,
            "primary_kind": self.primary_kind,
            "motion": self.motion.to_dict(),
            "confidence": float(self.confidence),
            "source_evidence_ref": self.source_evidence_ref,
            "coordinate_frame_id": self.coordinate_frame_id,
            "alternatives": [a.to_dict() for a in self.alternatives],
            "provenance": self.provenance.to_dict() if self.provenance is not None else None,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MotionPrimitiveHypothesis:
        raw_m = data["motion"]
        motion = raw_m if isinstance(raw_m, MotionNode) else MotionNode.from_dict(raw_m)
        alts = tuple(
            a if isinstance(a, MotionAlternative) else MotionAlternative.from_dict(a)
            for a in (data.get("alternatives") or ())
        )
        raw_p = data.get("provenance")
        prov = (
            raw_p
            if isinstance(raw_p, MotionProvenance)
            else (MotionProvenance.from_dict(raw_p) if isinstance(raw_p, Mapping) else None)
        )
        return cls(
            primitive_id=str(data.get("primitive_id", "")),
            entity_id=str(data.get("entity_id", "")),
            primary_kind=str(data.get("primary_kind", "")),
            motion=motion,
            confidence=float(data.get("confidence", 0.0)),
            source_evidence_ref=str(data.get("source_evidence_ref", "")),
            coordinate_frame_id=str(data.get("coordinate_frame_id", "world_2d")),
            alternatives=alts,
            provenance=prov,
        )


@dataclass(frozen=True)
class MotionTrackInput:
    """Explicit trajectory track input (or extracted from video frames)."""

    track_id: str
    entity_id: str
    keyframes: tuple[TrajectoryKeyframe, ...]
    bbox_wh: tuple[float, float] = (24.0, 24.0)
    color_hex: str = "#60a5fa"
    shape_kind: str = "rect"

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "entity_id": self.entity_id,
            "keyframes": [k.to_dict() for k in self.keyframes],
            "bbox_wh": [float(self.bbox_wh[0]), float(self.bbox_wh[1])],
            "color_hex": self.color_hex,
            "shape_kind": self.shape_kind,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MotionTrackInput:
        raw_wh = data.get("bbox_wh") or (24.0, 24.0)
        return cls(
            track_id=str(data.get("track_id", "trk_0")),
            entity_id=str(data.get("entity_id", "")),
            keyframes=tuple(
                k if isinstance(k, TrajectoryKeyframe) else TrajectoryKeyframe.from_dict(k)
                for k in (data.get("keyframes") or ())
            ),
            bbox_wh=(float(raw_wh[0]), float(raw_wh[1])),
            color_hex=str(data.get("color_hex", "#60a5fa")),
            shape_kind=str(data.get("shape_kind", "rect")),
        )


@dataclass(frozen=True)
class MotionClipPacket:
    """Input clip for Motion/Video de-rendering (raw PNG frames and/or trajectory tracks)."""

    tracks: tuple[MotionTrackInput, ...] = ()
    frames_png: tuple[tuple[float, bytes], ...] = ()
    fps: float = 10.0
    scene_id: str = "default"
    timestamp_s: float = field(default_factory=time.time)
    frame_id: str = "world_2d"

    def summary_dict(self) -> dict[str, Any]:
        """Lightweight metadata dict without embedding raw video frame byte buffers."""
        return {
            "scene_id": self.scene_id,
            "fps": float(self.fps),
            "timestamp_s": float(self.timestamp_s),
            "frame_id": self.frame_id,
            "tracks_count": len(self.tracks),
            "frames_count": len(self.frames_png),
            "track_ids": [t.track_id for t in self.tracks],
        }


@dataclass(frozen=True)
class MotionPatchOp:
    """Single atomic operation inside a ``MotionPatch``."""

    op: MotionPatchOpType
    id: str = ""
    entity_id: str = ""
    node: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if isinstance(self.op, str) and not isinstance(self.op, MotionPatchOpType):
            object.__setattr__(self, "op", MotionPatchOpType(self.op))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"op": self.op.value}
        if self.id:
            out["id"] = self.id
        if self.entity_id:
            out["entity_id"] = self.entity_id
        if self.node is not None:
            out["node"] = dict(self.node)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MotionPatchOp:
        return cls(
            op=MotionPatchOpType(str(data["op"])),
            id=str(data.get("id", "")),
            entity_id=str(data.get("entity_id", "")),
            node=dict(data["node"]) if isinstance(data.get("node"), Mapping) else None,
        )


@dataclass(frozen=True)
class MotionPatch:
    """Tenant-scoped symbolic motion delta frame with revision consistency."""

    tenant_id: str
    scene_id: str
    seq: int
    ops: tuple[MotionPatchOp, ...]
    sim_branch: str = "main"
    timestamp: float = field(default_factory=time.time)
    type: str = "motion.patch"
    base_revision: int = 0
    target_revision: int = 0
    patch_id: str = ""
    schema_version: int = 2
    event_origin: MotionEventOrigin = MotionEventOrigin.HCIR_PROJECTION
    correlation_id: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.event_origin, str) and not isinstance(
            self.event_origin, MotionEventOrigin
        ):
            object.__setattr__(self, "event_origin", MotionEventOrigin(self.event_origin))
        if not self.patch_id:
            object.__setattr__(
                self,
                "patch_id",
                f"sp_mot_{self.scene_id}_{self.target_revision or self.seq}",
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "tenant_id": self.tenant_id,
            "scene_id": self.scene_id,
            "seq": int(self.seq),
            "base_revision": int(self.base_revision),
            "target_revision": int(self.target_revision),
            "patch_id": self.patch_id,
            "schema_version": int(self.schema_version),
            "event_origin": self.event_origin.value,
            "correlation_id": self.correlation_id,
            "sim_branch": self.sim_branch,
            "timestamp": float(self.timestamp),
            "ops": [op.to_dict() for op in self.ops],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MotionPatch:
        raw_ops = data.get("ops") or ()
        ops = tuple(
            op if isinstance(op, MotionPatchOp) else MotionPatchOp.from_dict(op) for op in raw_ops
        )
        seq = int(data.get("seq", 0))
        return cls(
            tenant_id=str(data.get("tenant_id", "default")),
            scene_id=str(data.get("scene_id", "default")),
            seq=seq,
            ops=ops,
            sim_branch=str(data.get("sim_branch", "main")),
            timestamp=float(data.get("timestamp", time.time())),
            type=str(data.get("type", "motion.patch")),
            base_revision=int(data.get("base_revision", 0)),
            target_revision=int(data.get("target_revision", seq)),
            patch_id=str(data.get("patch_id", "")),
            schema_version=int(data.get("schema_version", 2)),
            event_origin=MotionEventOrigin(
                str(data.get("event_origin", MotionEventOrigin.HCIR_PROJECTION.value))
            ),
            correlation_id=str(data.get("correlation_id", "")),
        )


@dataclass(frozen=True)
class MotionInputEvent:
    """Client-to-server live pose/velocity injection or trajectory edit event."""

    scene_id: str
    entity_id: str
    event: str = "pose_update"
    pose: tuple[float, float, float, float, float] | None = None
    velocity: tuple[float, float, float] | None = None
    payload: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    event_origin: MotionEventOrigin = MotionEventOrigin.USER_INPUT
    correlation_id: str = ""
    base_revision: int | None = None

    def __post_init__(self) -> None:
        if isinstance(self.event_origin, str) and not isinstance(
            self.event_origin, MotionEventOrigin
        ):
            object.__setattr__(self, "event_origin", MotionEventOrigin(self.event_origin))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "type": "motion.input",
            "scene_id": self.scene_id,
            "entity_id": self.entity_id,
            "event": self.event,
            "pose": [float(v) for v in self.pose] if self.pose is not None else None,
            "velocity": [float(v) for v in self.velocity] if self.velocity is not None else None,
            "payload": dict(self.payload),
            "timestamp": float(self.timestamp),
            "event_origin": self.event_origin.value,
            "correlation_id": self.correlation_id,
        }
        if self.base_revision is not None:
            out["base_revision"] = int(self.base_revision)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MotionInputEvent:
        raw_pose = data.get("pose")
        pose: tuple[float, float, float, float, float] | None = None
        if isinstance(raw_pose, (list, tuple)) and len(raw_pose) >= 2:
            vals = list(raw_pose) + [0.0, 0.0, 0.0, 1.0, 1.0]
            pose = (
                float(vals[0]),
                float(vals[1]),
                float(vals[2]),
                float(vals[3]),
                float(vals[4]),
            )
        raw_vel = data.get("velocity")
        velocity: tuple[float, float, float] | None = None
        if isinstance(raw_vel, (list, tuple)) and len(raw_vel) >= 2:
            vx, vy = float(raw_vel[0]), float(raw_vel[1])
            vz = float(raw_vel[2]) if len(raw_vel) >= 3 else 0.0
            velocity = (vx, vy, vz)
        base_rev = data.get("base_revision")
        return cls(
            scene_id=str(data.get("scene_id", "default")),
            entity_id=str(data.get("entity_id", "ent_0")),
            event=str(data.get("event", "pose_update")),
            pose=pose,
            velocity=velocity,
            payload=dict(data.get("payload") or {}),
            timestamp=float(data.get("timestamp", time.time())),
            event_origin=MotionEventOrigin(
                str(data.get("event_origin", MotionEventOrigin.USER_INPUT.value))
            ),
            correlation_id=str(data.get("correlation_id", "")),
            base_revision=int(base_rev) if base_rev is not None else None,
        )

    def to_observation_envelope(
        self,
        tenant_id: str,
        sequence_number: int = 0,
    ) -> ObservationEnvelope:
        """Convert interactive motion input into a governed ``ObservationEnvelope``."""
        frame = ReferenceFrame.generic_nd(
            dimensions=3,
            coordinate_type=CoordinateType.CONTINUOUS,
            frame_id=f"motion_{self.scene_id}",
            axes=("x", "y", "z"),
            unit="px",
        )
        return ObservationEnvelope.create(
            observation_id=f"obs_mot_{uuid.uuid4().hex[:10]}",
            source_modality=ModalitySource.KINESTHETIC,
            source_channel_id=f"motion:{tenant_id}:{self.scene_id}:{self.entity_id}",
            traffic_class=TrafficClass.CLASS_TELEMETRY,
            sequence_number=max(0, int(sequence_number)),
            raw_payload_ref=f"motion://{tenant_id}/{self.scene_id}/{self.entity_id}/{self.event}",
            metadata={
                "tenant_id": tenant_id,
                "scene_id": self.scene_id,
                "entity_id": self.entity_id,
                "event": self.event,
                "pose": list(self.pose) if self.pose is not None else None,
                "velocity": list(self.velocity) if self.velocity is not None else None,
                "payload": dict(self.payload),
            },
            wall_timestamp=self.timestamp if self.timestamp > 0 else time.time(),
            reference_frame=frame,
        )


@dataclass(frozen=True)
class GroundTruthMotionEvent:
    """Independent ground-truth motion event for evaluating M2 grounding accuracy."""

    event_id: str
    entity_id: str
    kind: str
    start_s: float = 0.0
    duration_s: float = 0.0
    semantic_label: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "entity_id": self.entity_id,
            "kind": self.kind,
            "start_s": float(self.start_s),
            "duration_s": float(self.duration_s),
            "semantic_label": self.semantic_label,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GroundTruthMotionEvent:
        return cls(
            event_id=str(data.get("event_id", "")),
            entity_id=str(data.get("entity_id", "")),
            kind=str(data.get("kind", "")),
            start_s=float(data.get("start_s", 0.0)),
            duration_s=float(data.get("duration_s", 0.0)),
            semantic_label=(
                str(data["semantic_label"]) if data.get("semantic_label") is not None else None
            ),
        )


@dataclass(frozen=True)
class MotionVerificationMetrics:
    """Four-channel motion verification separating trajectory, kinematic, event-topology, and semantic error."""

    trajectory_error: float
    kinematic_error: float
    event_topology_error: float
    semantic_error: float | None
    event_f1: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "trajectory_error": float(self.trajectory_error),
            "kinematic_error": float(self.kinematic_error),
            "event_topology_error": float(self.event_topology_error),
            "semantic_error": (
                float(self.semantic_error) if self.semantic_error is not None else None
            ),
            "event_f1": float(self.event_f1) if self.event_f1 is not None else None,
        }


__all__ = [
    "GroundTruthMotionEvent",
    "MotionAlternative",
    "MotionClipPacket",
    "MotionEventOrigin",
    "MotionInputEvent",
    "MotionNode",
    "MotionOp",
    "MotionPatch",
    "MotionPatchOp",
    "MotionPatchOpType",
    "MotionPrimitiveHypothesis",
    "MotionProvenance",
    "MotionTrackInput",
    "MotionVerificationMetrics",
    "TrajectoryKeyframe",
]
