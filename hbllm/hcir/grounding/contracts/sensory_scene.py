"""Canonical Universal Sensory Form & Real-Time Telemetry Patch Contracts.

Provides a domain-agnostic intermediate representation shared across all
physical sensor modalities (tactile, thermal, olfactory, gustatory, biometric,
chemical, electrical, depth, IMU, LiDAR, discrete switches, and custom channels):
  1. Multi-modal Sensory Inputs -> Symbolic Sensory Graph (HCIR)
  2. Symbolic Sensory Graph -> Real-Time Telemetry / Field Synthesizer (delta patch)
  3. Bi-directional Telemetry / Actuation Input -> ObservationEnvelope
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


class SensoryOp(StrEnum):
    """Universal 1D, 2D, 3D, and discrete symbolic sensory primitives."""

    COMPOSITE = "composite"
    CONSTANT = "constant"
    RAMP = "ramp"
    STEP = "step"
    SPIKE = "spike"
    OSCILLATION = "oscillation"
    NOISY_BAND = "noisy_band"
    CONTACT_PATCH = "contact_patch"
    GRADIENT = "gradient"
    POINT_CLUSTER = "point_cluster"
    DISCRETE_STATE = "discrete_state"
    REPEAT = "repeat"


class SensoryPatchOpType(StrEnum):
    """Delta operations emitted over the real-time sensory wire protocol."""

    CLEAR = "clear"
    UPSERT = "upsert"
    UPDATE = "update"
    REMOVE = "remove"
    ACTUATE = "actuate"


@dataclass(frozen=True)
class SensoryChannelSpec:
    """Descriptor for an arbitrary physical sensor channel."""

    channel_id: str
    modality: ModalitySource = ModalitySource.ENVIRONMENTAL_SENSOR
    unit: str = ""
    sample_rate_hz: float = 100.0
    min_value: float | None = None
    max_value: float | None = None
    dimensions: int = 1
    width: int | None = None
    height: int | None = None

    def __post_init__(self) -> None:
        if isinstance(self.modality, str) and not isinstance(self.modality, ModalitySource):
            object.__setattr__(self, "modality", ModalitySource(self.modality))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "channel_id": self.channel_id,
            "modality": self.modality.value,
            "unit": self.unit,
            "sample_rate_hz": float(self.sample_rate_hz),
            "dimensions": int(self.dimensions),
        }
        if self.min_value is not None:
            out["min_value"] = float(self.min_value)
        if self.max_value is not None:
            out["max_value"] = float(self.max_value)
        if self.width is not None:
            out["width"] = int(self.width)
        if self.height is not None:
            out["height"] = int(self.height)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SensoryChannelSpec:
        return cls(
            channel_id=str(data.get("channel_id", "default")),
            modality=ModalitySource(
                str(data.get("modality", ModalitySource.ENVIRONMENTAL_SENSOR.value))
            ),
            unit=str(data.get("unit", "")),
            sample_rate_hz=float(data.get("sample_rate_hz", 100.0)),
            min_value=(float(data["min_value"]) if data.get("min_value") is not None else None),
            max_value=(float(data["max_value"]) if data.get("max_value") is not None else None),
            dimensions=int(data.get("dimensions", 1)),
            width=int(data["width"]) if data.get("width") is not None else None,
            height=int(data["height"]) if data.get("height") is not None else None,
        )


def _substitute_str(value: str | None, slots: Mapping[str, Any]) -> str | None:
    if value is None or "{{" not in value:
        return value
    return _SLOT_TOKEN_RE.sub(lambda m: str(slots.get(m.group(1), m.group(0))), value)


@dataclass(frozen=True)
class SensoryNode:
    """Recursive, homoiconic AST node describing any sensory pattern in HCIR."""

    op: SensoryOp
    id: str = ""
    channel_id: str = ""
    modality: str = ""
    start_s: float | None = None
    duration_s: float | None = None
    v0: float | None = None
    v1: float | None = None
    mean: float | None = None
    std_dev: float | None = None
    amplitude: float | None = None
    freq_hz: float | None = None
    slope: float | None = None
    cx: float | None = None
    cy: float | None = None
    cz: float | None = None
    w: float | None = None
    h: float | None = None
    sx: float | None = None
    sy: float | None = None
    sz: float | None = None
    area: int | None = None
    count: int | None = None
    step_s: float | None = None
    peak_value: float | None = None
    gx: float | None = None
    gy: float | None = None
    baseline: float | None = None
    state_value: Any = None
    prev_value: Any = None
    unit: str | None = None
    children: tuple[SensoryNode, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.op, str) and not isinstance(self.op, SensoryOp):
            object.__setattr__(self, "op", SensoryOp(self.op))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"op": self.op.value}
        if self.id:
            out["id"] = self.id
        if self.channel_id:
            out["channel_id"] = self.channel_id
        if self.modality:
            out["modality"] = self.modality
        for attr in (
            "start_s",
            "duration_s",
            "v0",
            "v1",
            "mean",
            "std_dev",
            "amplitude",
            "freq_hz",
            "slope",
            "cx",
            "cy",
            "cz",
            "w",
            "h",
            "sx",
            "sy",
            "sz",
            "area",
            "count",
            "step_s",
            "peak_value",
            "gx",
            "gy",
            "baseline",
            "state_value",
            "prev_value",
            "unit",
        ):
            val = getattr(self, attr)
            if val is not None:
                out[attr] = val
        if self.children:
            out["children"] = [c.to_dict() for c in self.children]
        if self.metadata:
            out["metadata"] = dict(self.metadata)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SensoryNode:
        raw_children = data.get("children") or ()
        children = tuple(
            c if isinstance(c, SensoryNode) else cls.from_dict(c) for c in raw_children
        )
        return cls(
            op=SensoryOp(str(data["op"])),
            id=str(data.get("id", "")),
            channel_id=str(data.get("channel_id", "")),
            modality=str(data.get("modality", "")),
            start_s=float(data["start_s"]) if data.get("start_s") is not None else None,
            duration_s=(float(data["duration_s"]) if data.get("duration_s") is not None else None),
            v0=float(data["v0"]) if data.get("v0") is not None else None,
            v1=float(data["v1"]) if data.get("v1") is not None else None,
            mean=float(data["mean"]) if data.get("mean") is not None else None,
            std_dev=float(data["std_dev"]) if data.get("std_dev") is not None else None,
            amplitude=float(data["amplitude"]) if data.get("amplitude") is not None else None,
            freq_hz=float(data["freq_hz"]) if data.get("freq_hz") is not None else None,
            slope=float(data["slope"]) if data.get("slope") is not None else None,
            cx=float(data["cx"]) if data.get("cx") is not None else None,
            cy=float(data["cy"]) if data.get("cy") is not None else None,
            cz=float(data["cz"]) if data.get("cz") is not None else None,
            w=float(data["w"]) if data.get("w") is not None else None,
            h=float(data["h"]) if data.get("h") is not None else None,
            sx=float(data["sx"]) if data.get("sx") is not None else None,
            sy=float(data["sy"]) if data.get("sy") is not None else None,
            sz=float(data["sz"]) if data.get("sz") is not None else None,
            area=int(data["area"]) if data.get("area") is not None else None,
            count=int(data["count"]) if data.get("count") is not None else None,
            step_s=float(data["step_s"]) if data.get("step_s") is not None else None,
            peak_value=(float(data["peak_value"]) if data.get("peak_value") is not None else None),
            gx=float(data["gx"]) if data.get("gx") is not None else None,
            gy=float(data["gy"]) if data.get("gy") is not None else None,
            baseline=float(data["baseline"]) if data.get("baseline") is not None else None,
            state_value=data.get("state_value"),
            prev_value=data.get("prev_value"),
            unit=str(data["unit"]) if data.get("unit") is not None else None,
            children=children,
            metadata=dict(data.get("metadata") or {}),
        )

    def substitute_slots(self, slots: Mapping[str, Any]) -> SensoryNode:
        """Specialize slot values inside a prototype ``SensoryNode`` AST."""
        if not slots:
            return self
        new_children = tuple(c.substitute_slots(slots) for c in self.children)
        return SensoryNode(
            op=self.op,
            id=self.id,
            channel_id=_substitute_str(self.channel_id, slots) or self.channel_id,
            modality=_substitute_str(self.modality, slots) or self.modality,
            start_s=float(slots["start_s"]) if "start_s" in slots else self.start_s,
            duration_s=(float(slots["duration_s"]) if "duration_s" in slots else self.duration_s),
            v0=float(slots["v0"]) if "v0" in slots else self.v0,
            v1=float(slots["v1"]) if "v1" in slots else self.v1,
            mean=float(slots["mean"]) if "mean" in slots else self.mean,
            std_dev=float(slots["std_dev"]) if "std_dev" in slots else self.std_dev,
            amplitude=(float(slots["amplitude"]) if "amplitude" in slots else self.amplitude),
            freq_hz=float(slots["freq_hz"]) if "freq_hz" in slots else self.freq_hz,
            slope=float(slots["slope"]) if "slope" in slots else self.slope,
            cx=float(slots["cx"]) if "cx" in slots else self.cx,
            cy=float(slots["cy"]) if "cy" in slots else self.cy,
            cz=float(slots["cz"]) if "cz" in slots else self.cz,
            w=self.w,
            h=self.h,
            sx=self.sx,
            sy=self.sy,
            sz=self.sz,
            area=self.area,
            count=self.count,
            step_s=self.step_s,
            peak_value=(float(slots["peak_value"]) if "peak_value" in slots else self.peak_value),
            gx=self.gx,
            gy=self.gy,
            baseline=self.baseline,
            state_value=slots.get("state_value", self.state_value),
            prev_value=slots.get("prev_value", self.prev_value),
            unit=_substitute_str(self.unit, slots),
            children=new_children,
            metadata=dict(self.metadata),
        )

    def content_hash(self) -> str:
        """Compute deterministic content hash for telemetry diffing."""
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
        return _blake3_or_sha256(canonical)


@dataclass(frozen=True)
class DiscreteSensorReading:
    """Discrete switch, fault flag, or threshold crossing event."""

    channel_id: str
    state_value: Any
    prev_value: Any = None
    timestamp_s: float = 0.0
    modality: ModalitySource = ModalitySource.DISCRETE
    confidence: float = 1.0

    def __post_init__(self) -> None:
        if isinstance(self.modality, str) and not isinstance(self.modality, ModalitySource):
            object.__setattr__(self, "modality", ModalitySource(self.modality))

    def to_dict(self) -> dict[str, Any]:
        return {
            "channel_id": self.channel_id,
            "state_value": self.state_value,
            "prev_value": self.prev_value,
            "timestamp_s": float(self.timestamp_s),
            "modality": self.modality.value,
            "confidence": float(self.confidence),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DiscreteSensorReading:
        return cls(
            channel_id=str(data.get("channel_id", "switch")),
            state_value=data.get("state_value"),
            prev_value=data.get("prev_value"),
            timestamp_s=float(data.get("timestamp_s", 0.0)),
            modality=ModalitySource(str(data.get("modality", ModalitySource.DISCRETE.value))),
            confidence=float(data.get("confidence", 1.0)),
        )


@dataclass(frozen=True)
class SensoryPacket:
    """Universal multi-channel sensory bundle (1D signals, 2D fields, 3D clouds, discrete)."""

    signals_1d: dict[str, list[float]] = field(default_factory=dict)
    fields_2d: dict[str, list[list[float]]] = field(default_factory=dict)
    point_clouds: dict[str, list[tuple[float, float, float]]] = field(default_factory=dict)
    discrete_events: list[DiscreteSensorReading] = field(default_factory=list)
    channels: dict[str, SensoryChannelSpec] = field(default_factory=dict)
    timestamp_s: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "signals_1d": {k: [float(v) for v in vs] for k, vs in self.signals_1d.items()},
            "fields_2d": {
                k: [[float(c) for c in row] for row in mat] for k, mat in self.fields_2d.items()
            },
            "point_clouds": {
                k: [[float(p[0]), float(p[1]), float(p[2])] for p in pts]
                for k, pts in self.point_clouds.items()
            },
            "discrete_events": [e.to_dict() for e in self.discrete_events],
            "channels": {k: v.to_dict() for k, v in self.channels.items()},
            "timestamp_s": float(self.timestamp_s),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SensoryPacket:
        signals = {
            str(k): [float(x) for x in vs] for k, vs in (data.get("signals_1d") or {}).items()
        }
        fields = {
            str(k): [[float(x) for x in row] for row in mat]
            for k, mat in (data.get("fields_2d") or {}).items()
        }
        clouds = {
            str(k): [(float(p[0]), float(p[1]), float(p[2])) for p in pts if len(p) >= 3]
            for k, pts in (data.get("point_clouds") or {}).items()
        }
        discrete = [
            d if isinstance(d, DiscreteSensorReading) else DiscreteSensorReading.from_dict(d)
            for d in (data.get("discrete_events") or ())
        ]
        channels = {
            str(k): (v if isinstance(v, SensoryChannelSpec) else SensoryChannelSpec.from_dict(v))
            for k, v in (data.get("channels") or {}).items()
        }
        return cls(
            signals_1d=signals,
            fields_2d=fields,
            point_clouds=clouds,
            discrete_events=discrete,
            channels=channels,
            timestamp_s=float(data.get("timestamp_s", time.time())),
        )


@dataclass(frozen=True)
class SensoryPatchOp:
    """Single atomic operation inside a ``SensoryPatch``."""

    op: SensoryPatchOpType
    id: str = ""
    channel_id: str = ""
    modality: str = ""
    node: dict[str, Any] | None = None
    value: Any = None

    def __post_init__(self) -> None:
        if isinstance(self.op, str) and not isinstance(self.op, SensoryPatchOpType):
            object.__setattr__(self, "op", SensoryPatchOpType(self.op))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"op": self.op.value}
        if self.id:
            out["id"] = self.id
        if self.channel_id:
            out["channel_id"] = self.channel_id
        if self.modality:
            out["modality"] = self.modality
        if self.node is not None:
            out["node"] = dict(self.node)
        if self.value is not None:
            out["value"] = self.value
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SensoryPatchOp:
        return cls(
            op=SensoryPatchOpType(str(data["op"])),
            id=str(data.get("id", "")),
            channel_id=str(data.get("channel_id", "")),
            modality=str(data.get("modality", "")),
            node=dict(data["node"]) if isinstance(data.get("node"), Mapping) else None,
            value=data.get("value"),
        )


@dataclass(frozen=True)
class SensoryPatch:
    """Tenant-scoped universal sensory delta frame transmitted over WebSocket or kernel bus."""

    tenant_id: str
    scene_id: str
    seq: int
    ops: tuple[SensoryPatchOp, ...]
    sim_branch: str = "main"
    timestamp: float = field(default_factory=time.time)
    type: str = "sensory.patch"

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "tenant_id": self.tenant_id,
            "scene_id": self.scene_id,
            "seq": int(self.seq),
            "sim_branch": self.sim_branch,
            "timestamp": float(self.timestamp),
            "ops": [op.to_dict() for op in self.ops],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SensoryPatch:
        raw_ops = data.get("ops") or ()
        ops = tuple(
            op if isinstance(op, SensoryPatchOp) else SensoryPatchOp.from_dict(op) for op in raw_ops
        )
        return cls(
            tenant_id=str(data.get("tenant_id", "default")),
            scene_id=str(data.get("scene_id", "default")),
            seq=int(data.get("seq", 0)),
            ops=ops,
            sim_branch=str(data.get("sim_branch", "main")),
            timestamp=float(data.get("timestamp", time.time())),
            type=str(data.get("type", "sensory.patch")),
        )


@dataclass(frozen=True)
class SensoryInputEvent:
    """Client-to-server sensor injection, override, or tactile tap event."""

    scene_id: str
    channel_id: str
    event: str = "sample"
    modality: ModalitySource = ModalitySource.ENVIRONMENTAL_SENSOR
    value: Any = None
    payload: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        if isinstance(self.modality, str) and not isinstance(self.modality, ModalitySource):
            object.__setattr__(self, "modality", ModalitySource(self.modality))

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "sensory.input",
            "scene_id": self.scene_id,
            "channel_id": self.channel_id,
            "event": self.event,
            "modality": self.modality.value,
            "value": self.value,
            "payload": dict(self.payload),
            "timestamp": float(self.timestamp),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SensoryInputEvent:
        return cls(
            scene_id=str(data.get("scene_id", "default")),
            channel_id=str(data.get("channel_id", "default")),
            event=str(data.get("event", "sample")),
            modality=ModalitySource(
                str(data.get("modality", ModalitySource.ENVIRONMENTAL_SENSOR.value))
            ),
            value=data.get("value"),
            payload=dict(data.get("payload") or {}),
            timestamp=float(data.get("timestamp", time.time())),
        )

    def to_observation_envelope(
        self,
        tenant_id: str,
        sequence_number: int = 0,
    ) -> ObservationEnvelope:
        """Convert this interactive sensory input into a governed ObservationEnvelope."""
        frame = ReferenceFrame.generic_nd(
            dimensions=1,
            coordinate_type=CoordinateType.CONTINUOUS,
            frame_id=f"sensory_{self.scene_id}_{self.channel_id}",
            axes=("t",),
            unit="second",
        )
        return ObservationEnvelope.create(
            observation_id=f"obs_sen_{uuid.uuid4().hex[:10]}",
            source_modality=self.modality,
            source_channel_id=f"sensory:{tenant_id}:{self.scene_id}:{self.channel_id}",
            traffic_class=TrafficClass.CLASS_TELEMETRY,
            sequence_number=max(0, int(sequence_number)),
            raw_payload_ref=f"sensory://{tenant_id}/{self.scene_id}/{self.channel_id}/{self.event}",
            metadata={
                "tenant_id": tenant_id,
                "scene_id": self.scene_id,
                "channel_id": self.channel_id,
                "event": self.event,
                "value": self.value,
                "payload": dict(self.payload),
            },
            wall_timestamp=self.timestamp if self.timestamp > 0 else time.time(),
            reference_frame=frame,
        )
