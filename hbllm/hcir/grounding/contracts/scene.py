"""Canonical Symbolic Object Form and Real-Time Canvas Patch Contracts.

Provides a domain-agnostic, coordinate-invariant intermediate representation (IR)
shared across:
  1. Image + OCR -> Symbolic Object Graph (de-rendering into HCIR entities)
  2. Symbolic Object Graph -> Real-Time Graphics Canvas (delta patch streaming)
  3. Bi-directional Canvas Input -> ObservationEnvelope (active perception)
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
import unicodedata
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


class ShapeOp(StrEnum):
    """Universal geometric, text, and composition primitives for symbolic forms."""

    GROUP = "group"
    RECT = "rect"
    ELLIPSE = "ellipse"
    POLYGON = "polygon"
    PATH = "path"
    LINE = "line"
    GRID = "grid"
    TEXT = "text"
    REPEAT = "repeat"


class ScenePatchOpType(StrEnum):
    """Delta operations emitted over the real-time canvas wire protocol."""

    CLEAR = "clear"
    UPSERT = "upsert"
    TRANSFORM = "transform"
    REMOVE = "remove"
    CAMERA = "camera"


class CanvasEventOrigin(StrEnum):
    """Authoritative origin tag distinguishing user edits from system projections."""

    USER_INPUT = "user_input"
    HCIR_PROJECTION = "hcir_projection"
    SYSTEM_REPLAY = "system_replay"


def _canonicalize_json_value(value: Any) -> Any:
    """Canonicalize strings (Unicode NFC), floats (4dp, no -0.0), and dict key order."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value) or abs(value) < 1e-9:
            return 0.0
        q = round(float(value), 4)
        return 0.0 if abs(q) < 1e-9 else q
    if isinstance(value, str):
        return unicodedata.normalize("NFC", value)
    if isinstance(value, Mapping):
        return {
            unicodedata.normalize("NFC", str(k)): _canonicalize_json_value(v)
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_canonicalize_json_value(item) for item in value]
    return value


@dataclass(frozen=True)
class Transform2D:
    """2D affine pose/transform in a local or world ReferenceFrame."""

    tx: float = 0.0
    ty: float = 0.0
    rot: float = 0.0
    sx: float = 1.0
    sy: float = 1.0

    def as_tuple(self) -> tuple[float, float, float, float, float]:
        return (float(self.tx), float(self.ty), float(self.rot), float(self.sx), float(self.sy))

    def to_dict(self) -> dict[str, float]:
        return {
            "tx": float(self.tx),
            "ty": float(self.ty),
            "rot": float(self.rot),
            "sx": float(self.sx),
            "sy": float(self.sy),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | SequenceLikeTransform) -> Transform2D:
        if isinstance(data, (list, tuple)):
            vals = list(data) + [0.0, 0.0, 0.0, 1.0, 1.0]
            return cls(
                tx=float(vals[0]),
                ty=float(vals[1]),
                rot=float(vals[2]),
                sx=float(vals[3]),
                sy=float(vals[4]),
            )
        return cls(
            tx=float(data.get("tx", 0.0)),
            ty=float(data.get("ty", 0.0)),
            rot=float(data.get("rot", 0.0)),
            sx=float(data.get("sx", 1.0)),
            sy=float(data.get("sy", 1.0)),
        )


SequenceLikeTransform = list[float] | tuple[float, ...]


@dataclass(frozen=True)
class ShapeStyle:
    """Continuous/color styling attributes (no hardcoded semantic color names)."""

    fill: str | None = None
    stroke: str | None = None
    stroke_width: float = 1.0
    opacity: float = 1.0
    rgba: tuple[int, int, int, int] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "stroke_width": float(self.stroke_width),
            "opacity": float(self.opacity),
        }
        if self.fill is not None:
            out["fill"] = self.fill
        if self.stroke is not None:
            out["stroke"] = self.stroke
        if self.rgba is not None:
            out["rgba"] = [int(c) for c in self.rgba]
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ShapeStyle:
        raw_rgba = data.get("rgba")
        rgba_tuple: tuple[int, int, int, int] | None = None
        if isinstance(raw_rgba, (list, tuple)) and len(raw_rgba) == 4:
            rgba_tuple = (int(raw_rgba[0]), int(raw_rgba[1]), int(raw_rgba[2]), int(raw_rgba[3]))
        return cls(
            fill=str(data["fill"]) if data.get("fill") is not None else None,
            stroke=str(data["stroke"]) if data.get("stroke") is not None else None,
            stroke_width=float(data.get("stroke_width", 1.0)),
            opacity=float(data.get("opacity", 1.0)),
            rgba=rgba_tuple,
        )


def _substitute_str(value: str | None, slots: Mapping[str, Any]) -> str | None:
    if value is None or "{{" not in value:
        return value
    return _SLOT_TOKEN_RE.sub(lambda m: str(slots.get(m.group(1), m.group(0))), value)


@dataclass(frozen=True)
class ShapeNode:
    """Recursive, homoiconic AST node describing an object's visual geometry or text."""

    op: ShapeOp
    id: str = ""
    x: float | None = None
    y: float | None = None
    w: float | None = None
    h: float | None = None
    rx: float | None = None
    ry: float | None = None
    cx: float | None = None
    cy: float | None = None
    x1: float | None = None
    y1: float | None = None
    x2: float | None = None
    y2: float | None = None
    points: tuple[tuple[float, float], ...] = ()
    path_d: str | None = None
    content: str | None = None
    font_size: float | None = None
    align: str | None = None
    max_w: float | None = None
    lang: str | None = None
    rows: int | None = None
    cols: int | None = None
    cell_w: float | None = None
    cell_h: float | None = None
    cells_rle: tuple[tuple[int, int], ...] = ()
    palette: tuple[str, ...] = ()
    count: int | None = None
    dx: float | None = None
    dy: float | None = None
    d_rot: float | None = None
    style: ShapeStyle | None = None
    transform: Transform2D | None = None
    children: tuple[ShapeNode, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.op, str) and not isinstance(self.op, ShapeOp):
            object.__setattr__(self, "op", ShapeOp(self.op))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"op": self.op.value}
        if self.id:
            out["id"] = self.id
        for attr in (
            "x",
            "y",
            "w",
            "h",
            "rx",
            "ry",
            "cx",
            "cy",
            "x1",
            "y1",
            "x2",
            "y2",
            "path_d",
            "content",
            "font_size",
            "align",
            "max_w",
            "lang",
            "rows",
            "cols",
            "cell_w",
            "cell_h",
            "count",
            "dx",
            "dy",
            "d_rot",
        ):
            val = getattr(self, attr)
            if val is not None:
                out[attr] = val
        if self.points:
            out["points"] = [[float(px), float(py)] for px, py in self.points]
        if self.cells_rle:
            out["cells_rle"] = [[int(v), int(n)] for v, n in self.cells_rle]
        if self.palette:
            out["palette"] = list(self.palette)
        if self.style is not None:
            out["style"] = self.style.to_dict()
        if self.transform is not None:
            out["transform"] = self.transform.to_dict()
        if self.children:
            out["children"] = [c.to_dict() for c in self.children]
        if self.metadata:
            out["metadata"] = dict(self.metadata)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ShapeNode:
        raw_pts = data.get("points") or ()
        points = tuple((float(p[0]), float(p[1])) for p in raw_pts if len(p) >= 2)
        raw_rle = data.get("cells_rle") or ()
        cells_rle = tuple((int(r[0]), int(r[1])) for r in raw_rle if len(r) >= 2)
        raw_palette = data.get("palette") or ()
        palette = tuple(str(c) for c in raw_palette)
        raw_children = data.get("children") or ()
        children = tuple(c if isinstance(c, ShapeNode) else cls.from_dict(c) for c in raw_children)
        style_raw = data.get("style")
        style = (
            style_raw
            if isinstance(style_raw, ShapeStyle)
            else (ShapeStyle.from_dict(style_raw) if isinstance(style_raw, Mapping) else None)
        )
        tf_raw = data.get("transform")
        transform = (
            tf_raw
            if isinstance(tf_raw, Transform2D)
            else (
                Transform2D.from_dict(tf_raw)
                if isinstance(tf_raw, (Mapping, list, tuple))
                else None
            )
        )
        return cls(
            op=ShapeOp(str(data["op"])),
            id=str(data.get("id", "")),
            x=float(data["x"]) if data.get("x") is not None else None,
            y=float(data["y"]) if data.get("y") is not None else None,
            w=float(data["w"]) if data.get("w") is not None else None,
            h=float(data["h"]) if data.get("h") is not None else None,
            rx=float(data["rx"]) if data.get("rx") is not None else None,
            ry=float(data["ry"]) if data.get("ry") is not None else None,
            cx=float(data["cx"]) if data.get("cx") is not None else None,
            cy=float(data["cy"]) if data.get("cy") is not None else None,
            x1=float(data["x1"]) if data.get("x1") is not None else None,
            y1=float(data["y1"]) if data.get("y1") is not None else None,
            x2=float(data["x2"]) if data.get("x2") is not None else None,
            y2=float(data["y2"]) if data.get("y2") is not None else None,
            points=points,
            path_d=str(data["path_d"]) if data.get("path_d") is not None else None,
            content=str(data["content"]) if data.get("content") is not None else None,
            font_size=float(data["font_size"]) if data.get("font_size") is not None else None,
            align=str(data["align"]) if data.get("align") is not None else None,
            max_w=float(data["max_w"]) if data.get("max_w") is not None else None,
            lang=str(data["lang"]) if data.get("lang") is not None else None,
            rows=int(data["rows"]) if data.get("rows") is not None else None,
            cols=int(data["cols"]) if data.get("cols") is not None else None,
            cell_w=float(data["cell_w"]) if data.get("cell_w") is not None else None,
            cell_h=float(data["cell_h"]) if data.get("cell_h") is not None else None,
            cells_rle=cells_rle,
            palette=palette,
            count=int(data["count"]) if data.get("count") is not None else None,
            dx=float(data["dx"]) if data.get("dx") is not None else None,
            dy=float(data["dy"]) if data.get("dy") is not None else None,
            d_rot=float(data["d_rot"]) if data.get("d_rot") is not None else None,
            style=style,
            transform=transform,
            children=children,
            metadata=dict(data.get("metadata") or {}),
        )

    def substitute_slots(self, slots: Mapping[str, Any]) -> ShapeNode:
        """Return a new ShapeNode with ``{{slot}}`` tokens specialized from *slots*."""
        if not slots:
            return self
        new_style = self.style
        if self.style is not None:
            new_style = ShapeStyle(
                fill=_substitute_str(self.style.fill, slots),
                stroke=_substitute_str(self.style.stroke, slots),
                stroke_width=self.style.stroke_width,
                opacity=self.style.opacity,
                rgba=self.style.rgba,
            )
        new_children = tuple(c.substitute_slots(slots) for c in self.children)
        return ShapeNode(
            op=self.op,
            id=self.id,
            x=self.x,
            y=self.y,
            w=self.w,
            h=self.h,
            rx=self.rx,
            ry=self.ry,
            cx=self.cx,
            cy=self.cy,
            x1=self.x1,
            y1=self.y1,
            x2=self.x2,
            y2=self.y2,
            points=self.points,
            path_d=_substitute_str(self.path_d, slots),
            content=_substitute_str(self.content, slots),
            font_size=self.font_size,
            align=self.align,
            max_w=self.max_w,
            lang=self.lang,
            rows=self.rows,
            cols=self.cols,
            cell_w=self.cell_w,
            cell_h=self.cell_h,
            cells_rle=self.cells_rle,
            palette=self.palette,
            count=self.count,
            dx=self.dx,
            dy=self.dy,
            d_rot=self.d_rot,
            style=new_style,
            transform=self.transform,
            children=new_children,
            metadata=dict(self.metadata),
        )

    def content_hash(self) -> str:
        """Compute deterministic canonicalized content hash for scene diffing."""
        payload = {"schema_version": 2, **_canonicalize_json_value(self.to_dict())}
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return _blake3_or_sha256(canonical)


@dataclass(frozen=True)
class OcrTextRegion:
    """Spatially grounded OCR detection bound to coordinates rather than a flat string."""

    text: str
    bbox: tuple[float, float, float, float]
    confidence: float = 1.0
    lang: str = "en"
    polygon: tuple[tuple[float, float], ...] = ()
    quad: tuple[tuple[float, float], ...] | None = None
    color: str | None = None
    engine_id: str = "external_ocr"
    engine_version: str = "1.0"
    source_hash: str = ""

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "text": self.text,
            "bbox": [float(v) for v in self.bbox],
            "confidence": float(self.confidence),
            "lang": self.lang,
            "engine_id": self.engine_id,
            "engine_version": self.engine_version,
        }
        if self.polygon:
            out["polygon"] = [[float(px), float(py)] for px, py in self.polygon]
        if self.quad is not None:
            out["quad"] = [[float(qx), float(qy)] for qx, qy in self.quad]
        if self.color is not None:
            out["color"] = self.color
        if self.source_hash:
            out["source_hash"] = self.source_hash
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OcrTextRegion:
        raw_bbox = data.get("bbox") or (0.0, 0.0, 0.0, 0.0)
        bbox = (
            float(raw_bbox[0]),
            float(raw_bbox[1]),
            float(raw_bbox[2]),
            float(raw_bbox[3]),
        )
        raw_poly = data.get("polygon") or ()
        polygon = tuple((float(p[0]), float(p[1])) for p in raw_poly if len(p) >= 2)
        raw_quad = data.get("quad")
        quad = (
            tuple((float(q[0]), float(q[1])) for q in raw_quad if len(q) >= 2)
            if isinstance(raw_quad, (list, tuple))
            else None
        )
        return cls(
            text=str(data.get("text", "")),
            bbox=bbox,
            confidence=float(data.get("confidence", 1.0)),
            lang=str(data.get("lang", "en")),
            polygon=polygon,
            quad=quad,
            color=str(data["color"]) if data.get("color") is not None else None,
            engine_id=str(data.get("engine_id", "external_ocr")),
            engine_version=str(data.get("engine_version", "1.0")),
            source_hash=str(data.get("source_hash", "")),
        )


@dataclass(frozen=True)
class SymbolicObjectForm:
    """Coordinate-invariant prototype or entity visual form stored in HCIR."""

    form_id: str
    root: ShapeNode
    concept_ref: str = ""
    reference_frame: ReferenceFrame | None = None
    slots: dict[str, Any] = field(default_factory=dict)
    affordances: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "form_id": self.form_id,
            "root": self.root.to_dict(),
            "concept_ref": self.concept_ref,
            "slots": dict(self.slots),
            "affordances": list(self.affordances),
        }
        if self.reference_frame is not None:
            out["reference_frame"] = {
                "frame_id": self.reference_frame.frame_id,
                "dimensions": self.reference_frame.dimensions,
                "coordinate_type": self.reference_frame.coordinate_type.value,
                "axes": list(self.reference_frame.axes),
                "unit": self.reference_frame.unit,
            }
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SymbolicObjectForm:
        raw_root = data["root"]
        root = raw_root if isinstance(raw_root, ShapeNode) else ShapeNode.from_dict(raw_root)
        rf_raw = data.get("reference_frame")
        rf: ReferenceFrame | None = None
        if isinstance(rf_raw, ReferenceFrame):
            rf = rf_raw
        elif isinstance(rf_raw, Mapping):
            rf = ReferenceFrame.generic_nd(
                dimensions=int(rf_raw.get("dimensions", 2)),
                coordinate_type=str(rf_raw.get("coordinate_type", CoordinateType.CONTINUOUS.value)),
                frame_id=str(rf_raw.get("frame_id", "object_local")),
                axes=tuple(str(a) for a in rf_raw.get("axes", ("x", "y"))),
                unit=str(rf_raw.get("unit", "px")),
            )
        return cls(
            form_id=str(data.get("form_id", "")),
            root=root,
            concept_ref=str(data.get("concept_ref", "")),
            reference_frame=rf,
            slots=dict(data.get("slots") or {}),
            affordances=tuple(str(a) for a in (data.get("affordances") or ())),
        )


@dataclass(frozen=True)
class SceneViewport:
    """Target canvas viewport dimensions and background color."""

    w: float = 1280.0
    h: float = 720.0
    bg: str = "#0f172a"

    def to_dict(self) -> dict[str, Any]:
        return {"w": float(self.w), "h": float(self.h), "bg": self.bg}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SceneViewport:
        return cls(
            w=float(data.get("w", 1280.0)),
            h=float(data.get("h", 720.0)),
            bg=str(data.get("bg", "#0f172a")),
        )


@dataclass(frozen=True)
class ScenePatchOp:
    """Single atomic operation inside a ``ScenePatch``."""

    op: ScenePatchOpType
    id: str = ""
    z: int = 0
    pose: tuple[float, float, float, float, float] | None = None
    node: dict[str, Any] | None = None
    camera: dict[str, float] | None = None

    def __post_init__(self) -> None:
        if isinstance(self.op, str) and not isinstance(self.op, ScenePatchOpType):
            object.__setattr__(self, "op", ScenePatchOpType(self.op))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"op": self.op.value}
        if self.id:
            out["id"] = self.id
        if self.z != 0 or self.op == ScenePatchOpType.UPSERT:
            out["z"] = int(self.z)
        if self.pose is not None:
            out["pose"] = [float(v) for v in self.pose]
        if self.node is not None:
            out["node"] = dict(self.node)
        if self.camera is not None:
            out["camera"] = {str(k): float(v) for k, v in self.camera.items()}
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ScenePatchOp:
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
        return cls(
            op=ScenePatchOpType(str(data["op"])),
            id=str(data.get("id", "")),
            z=int(data.get("z", 0)),
            pose=pose,
            node=dict(data["node"]) if isinstance(data.get("node"), Mapping) else None,
            camera=(
                {str(k): float(v) for k, v in data["camera"].items()}
                if isinstance(data.get("camera"), Mapping)
                else None
            ),
        )


@dataclass(frozen=True)
class ScenePatch:
    """Tenant-scoped canvas delta frame with revision consistency & origin metadata."""

    tenant_id: str
    scene_id: str
    seq: int
    ops: tuple[ScenePatchOp, ...]
    viewport: SceneViewport = field(default_factory=SceneViewport)
    sim_branch: str = "main"
    timestamp: float = field(default_factory=time.time)
    type: str = "canvas.patch"
    base_revision: int = 0
    target_revision: int = 0
    patch_id: str = ""
    schema_version: int = 2
    event_origin: CanvasEventOrigin = CanvasEventOrigin.HCIR_PROJECTION
    correlation_id: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.event_origin, str) and not isinstance(
            self.event_origin, CanvasEventOrigin
        ):
            object.__setattr__(self, "event_origin", CanvasEventOrigin(self.event_origin))
        if not self.patch_id:
            object.__setattr__(
                self,
                "patch_id",
                f"patch_{self.scene_id}_{self.target_revision or self.seq}",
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
            "viewport": self.viewport.to_dict(),
            "ops": [op.to_dict() for op in self.ops],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ScenePatch:
        vp_raw = data.get("viewport")
        viewport = (
            vp_raw
            if isinstance(vp_raw, SceneViewport)
            else (
                SceneViewport.from_dict(vp_raw) if isinstance(vp_raw, Mapping) else SceneViewport()
            )
        )
        raw_ops = data.get("ops") or ()
        ops = tuple(
            op if isinstance(op, ScenePatchOp) else ScenePatchOp.from_dict(op) for op in raw_ops
        )
        seq = int(data.get("seq", 0))
        return cls(
            tenant_id=str(data.get("tenant_id", "default")),
            scene_id=str(data.get("scene_id", "default")),
            seq=seq,
            ops=ops,
            viewport=viewport,
            sim_branch=str(data.get("sim_branch", "main")),
            timestamp=float(data.get("timestamp", time.time())),
            type=str(data.get("type", "canvas.patch")),
            base_revision=int(data.get("base_revision", 0)),
            target_revision=int(data.get("target_revision", seq)),
            patch_id=str(data.get("patch_id", "")),
            schema_version=int(data.get("schema_version", 2)),
            event_origin=CanvasEventOrigin(
                str(data.get("event_origin", CanvasEventOrigin.HCIR_PROJECTION.value))
            ),
            correlation_id=str(data.get("correlation_id", "")),
        )


@dataclass(frozen=True)
class CanvasInputEvent:
    """Client-to-server interactive pointer or edit event on the real-time canvas."""

    scene_id: str
    event: str
    world_pos: tuple[float, float]
    hit_entity_id: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    event_origin: CanvasEventOrigin = CanvasEventOrigin.USER_INPUT
    correlation_id: str = ""
    base_revision: int | None = None

    def __post_init__(self) -> None:
        if isinstance(self.event_origin, str) and not isinstance(
            self.event_origin, CanvasEventOrigin
        ):
            object.__setattr__(self, "event_origin", CanvasEventOrigin(self.event_origin))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "type": "canvas.input",
            "scene_id": self.scene_id,
            "event": self.event,
            "world_pos": [float(self.world_pos[0]), float(self.world_pos[1])],
            "hit_entity_id": self.hit_entity_id,
            "payload": dict(self.payload),
            "timestamp": float(self.timestamp),
            "event_origin": self.event_origin.value,
            "correlation_id": self.correlation_id,
        }
        if self.base_revision is not None:
            out["base_revision"] = int(self.base_revision)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CanvasInputEvent:
        raw_pos = data.get("world_pos") or (0.0, 0.0)
        pos = (float(raw_pos[0]), float(raw_pos[1]))
        hit = data.get("hit_entity_id")
        base_rev = data.get("base_revision")
        return cls(
            scene_id=str(data.get("scene_id", "default")),
            event=str(data.get("event", "pointer_down")),
            world_pos=pos,
            hit_entity_id=str(hit) if hit is not None else None,
            payload=dict(data.get("payload") or {}),
            timestamp=float(data.get("timestamp", time.time())),
            event_origin=CanvasEventOrigin(
                str(data.get("event_origin", CanvasEventOrigin.USER_INPUT.value))
            ),
            correlation_id=str(data.get("correlation_id", "")),
            base_revision=int(base_rev) if base_rev is not None else None,
        )

    def to_observation_envelope(
        self,
        tenant_id: str,
        sequence_number: int = 0,
    ) -> ObservationEnvelope:
        """Convert this interactive canvas event into a governed ObservationEnvelope."""
        frame = ReferenceFrame.generic_nd(
            dimensions=2,
            coordinate_type=CoordinateType.CONTINUOUS,
            frame_id=f"canvas_{self.scene_id}",
            axes=("x", "y"),
            unit="px",
        )
        return ObservationEnvelope.create(
            observation_id=f"obs_canvas_{uuid.uuid4().hex[:10]}",
            source_modality=ModalitySource.VISION,
            source_channel_id=f"canvas:{tenant_id}:{self.scene_id}",
            traffic_class=TrafficClass.CLASS_DISCRETE,
            sequence_number=max(0, int(sequence_number)),
            raw_payload_ref=f"canvas://{tenant_id}/{self.scene_id}/{self.event}",
            metadata={
                "tenant_id": tenant_id,
                "scene_id": self.scene_id,
                "event": self.event,
                "world_pos": [float(self.world_pos[0]), float(self.world_pos[1])],
                "hit_entity_id": self.hit_entity_id,
                "payload": dict(self.payload),
                "event_origin": self.event_origin.value,
                "correlation_id": self.correlation_id,
                "base_revision": self.base_revision,
            },
            wall_timestamp=self.timestamp if self.timestamp > 0 else time.time(),
            reference_frame=frame,
        )


@dataclass(frozen=True)
class CoordinateFrameSpec:
    """First-class HCIR coordinate frame separating coordinates from entity identity."""

    frame_id: str
    frame_type: str = "image_px"
    origin: tuple[float, float] = (0.0, 0.0)
    units: str = "px"
    dimensions: int = 2
    parent_frame_id: str | None = None
    schema_version: int = 2

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_id": self.frame_id,
            "frame_type": self.frame_type,
            "origin": [float(self.origin[0]), float(self.origin[1])],
            "units": self.units,
            "dimensions": int(self.dimensions),
            "parent_frame_id": self.parent_frame_id,
            "schema_version": int(self.schema_version),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CoordinateFrameSpec:
        raw_orig = data.get("origin") or (0.0, 0.0)
        return cls(
            frame_id=str(data.get("frame_id", "image_px_default")),
            frame_type=str(data.get("frame_type", "image_px")),
            origin=(float(raw_orig[0]), float(raw_orig[1])),
            units=str(data.get("units", "px")),
            dimensions=int(data.get("dimensions", 2)),
            parent_frame_id=(
                str(data["parent_frame_id"]) if data.get("parent_frame_id") is not None else None
            ),
            schema_version=int(data.get("schema_version", 2)),
        )


@dataclass(frozen=True)
class FrameTransform2D:
    """Explicit affine mapping between two coordinate frames without altering entity identity."""

    from_frame_id: str
    to_frame_id: str
    transform: Transform2D
    confidence: float = 1.0

    def apply_point(self, pt: tuple[float, float]) -> tuple[float, float]:
        x = float(pt[0]) * float(self.transform.sx)
        y = float(pt[1]) * float(self.transform.sy)
        rot = float(self.transform.rot)
        if abs(rot) > 1e-9:
            cr, sr = math.cos(rot), math.sin(rot)
            rx = x * cr - y * sr
            ry = x * sr + y * cr
            return (rx + float(self.transform.tx), ry + float(self.transform.ty))
        return (x + float(self.transform.tx), y + float(self.transform.ty))

    def apply_pose(
        self, pose: tuple[float, float, float, float, float]
    ) -> tuple[float, float, float, float, float]:
        nx, ny = self.apply_point((pose[0], pose[1]))
        return (
            nx,
            ny,
            float(pose[2]) + float(self.transform.rot),
            float(pose[3]) * float(self.transform.sx),
            float(pose[4]) * float(self.transform.sy),
        )

    def inverse(self) -> FrameTransform2D:
        sx = float(self.transform.sx) if abs(self.transform.sx) > 1e-9 else 1.0
        sy = float(self.transform.sy) if abs(self.transform.sy) > 1e-9 else 1.0
        rot = -float(self.transform.rot)
        inv_sx, inv_sy = 1.0 / sx, 1.0 / sy
        tx, ty = float(self.transform.tx), float(self.transform.ty)
        cr, sr = math.cos(rot), math.sin(rot)
        ntx = -((tx * cr - ty * sr) * inv_sx)
        nty = -((tx * sr + ty * cr) * inv_sy)
        return FrameTransform2D(
            from_frame_id=self.to_frame_id,
            to_frame_id=self.from_frame_id,
            transform=Transform2D(tx=ntx, ty=nty, rot=rot, sx=inv_sx, sy=inv_sy),
            confidence=self.confidence,
        )

    def compose(self, next_tf: FrameTransform2D) -> FrameTransform2D:
        new_origin = next_tf.apply_point((float(self.transform.tx), float(self.transform.ty)))
        return FrameTransform2D(
            from_frame_id=self.from_frame_id,
            to_frame_id=next_tf.to_frame_id,
            transform=Transform2D(
                tx=new_origin[0],
                ty=new_origin[1],
                rot=float(self.transform.rot) + float(next_tf.transform.rot),
                sx=float(self.transform.sx) * float(next_tf.transform.sx),
                sy=float(self.transform.sy) * float(next_tf.transform.sy),
            ),
            confidence=min(float(self.confidence), float(next_tf.confidence)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "from_frame_id": self.from_frame_id,
            "to_frame_id": self.to_frame_id,
            "transform": self.transform.to_dict(),
            "confidence": float(self.confidence),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FrameTransform2D:
        tf_raw = data.get("transform")
        tf = tf_raw if isinstance(tf_raw, Transform2D) else Transform2D.from_dict(tf_raw or {})
        return cls(
            from_frame_id=str(data.get("from_frame_id", "")),
            to_frame_id=str(data.get("to_frame_id", "")),
            transform=tf,
            confidence=float(data.get("confidence", 1.0)),
        )


@dataclass(frozen=True)
class VisualProvenance:
    """Standardized 10-field provenance record surviving transforms and projections."""

    source_id: str
    source_hash: str
    extractor_id: str
    extractor_version: str
    source_region: tuple[float, float, float, float]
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
            "source_region": [float(v) for v in self.source_region],
            "coordinate_frame_id": self.coordinate_frame_id,
            "confidence": float(self.confidence),
            "derived_from": list(self.derived_from),
            "observed_at": float(self.observed_at),
            "schema_version": int(self.schema_version),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> VisualProvenance:
        reg = data.get("source_region") or (0.0, 0.0, 0.0, 0.0)
        return cls(
            source_id=str(data.get("source_id", "")),
            source_hash=str(data.get("source_hash", "")),
            extractor_id=str(data.get("extractor_id", "")),
            extractor_version=str(data.get("extractor_version", "1.0")),
            source_region=(float(reg[0]), float(reg[1]), float(reg[2]), float(reg[3])),
            coordinate_frame_id=str(data.get("coordinate_frame_id", "")),
            confidence=float(data.get("confidence", 1.0)),
            derived_from=tuple(str(x) for x in (data.get("derived_from") or ())),
            observed_at=float(data.get("observed_at", 0.0)),
            schema_version=int(data.get("schema_version", 2)),
        )


@dataclass(frozen=True)
class ShapeAlternative:
    """Candidate geometric interpretation with calibrated confidence and fit error."""

    kind: str
    shape: ShapeNode
    confidence: float
    fit_error: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "shape": self.shape.to_dict(),
            "confidence": float(self.confidence),
            "fit_error": float(self.fit_error),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ShapeAlternative:
        s_raw = data["shape"]
        shape = s_raw if isinstance(s_raw, ShapeNode) else ShapeNode.from_dict(s_raw)
        return cls(
            kind=str(data.get("kind", "")),
            shape=shape,
            confidence=float(data.get("confidence", 0.5)),
            fit_error=float(data.get("fit_error", 0.0)),
        )


@dataclass(frozen=True)
class VisualPrimitiveHypothesis:
    """Uncertain Stage-2 visual hypothesis preserving alternative geometric fits."""

    primitive_id: str
    primary_kind: str
    geometry: ShapeNode
    bounding_region: tuple[float, float, float, float]
    confidence: float
    source_evidence_ref: str
    coordinate_frame_id: str
    alternatives: tuple[ShapeAlternative, ...] = ()
    provenance: VisualProvenance | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "primitive_id": self.primitive_id,
            "primary_kind": self.primary_kind,
            "geometry": self.geometry.to_dict(),
            "bounding_region": [float(v) for v in self.bounding_region],
            "confidence": float(self.confidence),
            "source_evidence_ref": self.source_evidence_ref,
            "coordinate_frame_id": self.coordinate_frame_id,
            "alternatives": [a.to_dict() for a in self.alternatives],
        }
        if self.provenance is not None:
            out["provenance"] = self.provenance.to_dict()
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> VisualPrimitiveHypothesis:
        g_raw = data["geometry"]
        geom = g_raw if isinstance(g_raw, ShapeNode) else ShapeNode.from_dict(g_raw)
        reg = data.get("bounding_region") or (0.0, 0.0, 0.0, 0.0)
        alts = tuple(
            a if isinstance(a, ShapeAlternative) else ShapeAlternative.from_dict(a)
            for a in (data.get("alternatives") or ())
        )
        p_raw = data.get("provenance")
        prov = (
            p_raw
            if isinstance(p_raw, VisualProvenance)
            else (VisualProvenance.from_dict(p_raw) if isinstance(p_raw, Mapping) else None)
        )
        return cls(
            primitive_id=str(data.get("primitive_id", "")),
            primary_kind=str(data.get("primary_kind", "")),
            geometry=geom,
            bounding_region=(float(reg[0]), float(reg[1]), float(reg[2]), float(reg[3])),
            confidence=float(data.get("confidence", 0.5)),
            source_evidence_ref=str(data.get("source_evidence_ref", "")),
            coordinate_frame_id=str(data.get("coordinate_frame_id", "")),
            alternatives=alts,
            provenance=prov,
        )


@dataclass(frozen=True)
class TopologyRelationSpec:
    """Formal relationship metadata specifying directionality, symmetry, and geometry."""

    relation: str
    source_id: str
    target_id: str
    directionality: str = "directed"
    symmetric: bool = False
    transitive: bool = False
    geometry_method: str = "bbox_containment"
    intersection_ratio: float = 0.0
    tolerance_px: float = 2.0
    confidence: float = 1.0
    evidence_ref: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "relation": self.relation,
            "source_id": self.source_id,
            "target_id": self.target_id,
            "directionality": self.directionality,
            "symmetric": bool(self.symmetric),
            "transitive": bool(self.transitive),
            "geometry_method": self.geometry_method,
            "intersection_ratio": float(self.intersection_ratio),
            "tolerance_px": float(self.tolerance_px),
            "confidence": float(self.confidence),
            "evidence_ref": self.evidence_ref,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TopologyRelationSpec:
        return cls(
            relation=str(data.get("relation", "")),
            source_id=str(data.get("source_id", "")),
            target_id=str(data.get("target_id", "")),
            directionality=str(data.get("directionality", "directed")),
            symmetric=bool(data.get("symmetric", False)),
            transitive=bool(data.get("transitive", False)),
            geometry_method=str(data.get("geometry_method", "bbox_containment")),
            intersection_ratio=float(data.get("intersection_ratio", 0.0)),
            tolerance_px=float(data.get("tolerance_px", 2.0)),
            confidence=float(data.get("confidence", 1.0)),
            evidence_ref=str(data.get("evidence_ref", "")),
        )


@dataclass(frozen=True)
class GroundTruthVisualEntity:
    """Independent ground-truth entity for evaluating visual grounding accuracy."""

    entity_id: str
    kind: str
    bbox: tuple[float, float, float, float]
    semantic_label: str | None = None
    text: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "kind": self.kind,
            "bbox": [float(v) for v in self.bbox],
            "semantic_label": self.semantic_label,
            "text": self.text,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GroundTruthVisualEntity:
        raw_b = data.get("bbox") or (0.0, 0.0, 0.0, 0.0)
        return cls(
            entity_id=str(data.get("entity_id", "")),
            kind=str(data.get("kind", "")),
            bbox=(float(raw_b[0]), float(raw_b[1]), float(raw_b[2]), float(raw_b[3])),
            semantic_label=(
                str(data["semantic_label"]) if data.get("semantic_label") is not None else None
            ),
            text=str(data["text"]) if data.get("text") is not None else None,
        )


@dataclass(frozen=True)
class GroundTruthVisualRelation:
    """Independent ground-truth typed relation between two GT entities."""

    relation: str
    source_id: str
    target_id: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "relation": self.relation,
            "source_id": self.source_id,
            "target_id": self.target_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GroundTruthVisualRelation:
        return cls(
            relation=str(data.get("relation", "")),
            source_id=str(data.get("source_id", "")),
            target_id=str(data.get("target_id", "")),
        )


@dataclass(frozen=True)
class VisualVerificationMetrics:
    """Four-channel visual verification separating pixel, geometry, topology, and semantic error."""

    pixel_error: float
    geometry_error: float
    topology_error: float
    semantic_error: float | None
    primitive_f1: float | None = None
    mean_bbox_iou: float = 0.0
    topology_f1: float | None = None
    graph_edit_distance: int | None = None
    image_size: tuple[int, int] = (0, 0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pixel_error": float(self.pixel_error),
            "geometry_error": float(self.geometry_error),
            "topology_error": float(self.topology_error),
            "semantic_error": float(self.semantic_error)
            if self.semantic_error is not None
            else None,
            "primitive_f1": float(self.primitive_f1) if self.primitive_f1 is not None else None,
            "mean_bbox_iou": float(self.mean_bbox_iou),
            "topology_f1": float(self.topology_f1) if self.topology_f1 is not None else None,
            "graph_edit_distance": (
                int(self.graph_edit_distance) if self.graph_edit_distance is not None else None
            ),
            "image_size": [int(self.image_size[0]), int(self.image_size[1])],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> VisualVerificationMetrics:
        sem = data.get("semantic_error")
        pf1 = data.get("primitive_f1")
        tf1 = data.get("topology_f1")
        ged = data.get("graph_edit_distance")
        sz = data.get("image_size") or (0, 0)
        return cls(
            pixel_error=float(data.get("pixel_error", 0.0)),
            geometry_error=float(data.get("geometry_error", 0.0)),
            topology_error=float(data.get("topology_error", 0.0)),
            semantic_error=float(sem) if sem is not None else None,
            primitive_f1=float(pf1) if pf1 is not None else None,
            mean_bbox_iou=float(data.get("mean_bbox_iou", 0.0)),
            topology_f1=float(tf1) if tf1 is not None else None,
            graph_edit_distance=int(ged) if ged is not None else None,
            image_size=(int(sz[0]), int(sz[1])),
        )
