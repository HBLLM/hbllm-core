"""Image + OCR -> Symbolic Object Graph de-renderer.

Converts raw images and spatially grounded OCR regions into coordinate-invariant
HCIR ``PhysicalEntityNode``s, ``VisualObservationNode``s, and typed spatial /
compositional edges (``PART_OF``, ``LOCATED_IN``, ``CONNECTS``, ``IDENTIFIES``)
via ``TransactionOperation`` proposals (never mutating the graph directly).
"""

from __future__ import annotations

import hashlib
import io
import math
import time
import uuid
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from hbllm.hcir.graph import HCIREdge
from hbllm.hcir.grounding.contracts.scene import (
    CoordinateFrameSpec,
    FrameTransform2D,
    OcrTextRegion,
    ShapeAlternative,
    ShapeNode,
    ShapeOp,
    ShapeStyle,
    TopologyRelationSpec,
    Transform2D,
    VisualPrimitiveHypothesis,
    VisualProvenance,
)
from hbllm.hcir.grounding.relations.topology import TopologicalInvariant, TopologyClassifier
from hbllm.hcir.grounding.scene.evidence_store import VisualEvidenceBlobStore
from hbllm.hcir.grounding.scene.ocr import extract_ocr_regions_tesseract
from hbllm.hcir.nodes import (
    EntityLifecycle,
    HCIREdgeType,
    HypothesisNode,
    NodeLifecycle,
    PhysicalEntityNode,
    VisualObservationNode,
)
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope
from hbllm.perception.safe_image import safe_open_image_bytes


@dataclass(frozen=True)
class RawPrimitive:
    """Intermediate extracted geometric region matching ``hbllm_perception_rs.ExtractedPrimitive``."""

    kind: str
    x: float
    y: float
    w: float
    h: float
    cx: float
    cy: float
    area: int
    fill_ratio: float
    rgba: tuple[int, int, int, int]
    points: tuple[tuple[float, float], ...]
    confidence: float


@dataclass(frozen=True)
class DeRenderResult:
    """Pure result returned by ``ImageToSymbolicDeRenderer.de_render``."""

    observation_node_id: str
    entity_ids: list[str]
    text_entity_ids: list[str]
    operations: list[TransactionOperation]
    image_size: tuple[int, int]
    primitives_count: int
    ocr_count: int
    background_hex: str
    hypothesis_ids: list[str] = field(default_factory=list)
    hypotheses: tuple[VisualPrimitiveHypothesis, ...] = ()
    coordinate_frame: CoordinateFrameSpec | None = None
    evidence_ref: str = ""


def _rgba_to_hex(rgba: tuple[int, int, int, int]) -> str:
    return f"#{rgba[0]:02x}{rgba[1]:02x}{rgba[2]:02x}"


def _cross(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _convex_hull(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    unique = sorted(set((round(p[0], 4), round(p[1], 4)) for p in pts))
    if len(unique) <= 2:
        return [(float(x), float(y)) for x, y in unique]
    lower: list[tuple[float, float]] = []
    for p in unique:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float]] = []
    for p in reversed(unique):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def _point_to_seg_dist(
    p: tuple[float, float], a: tuple[float, float], b: tuple[float, float]
) -> float:
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    len_sq = dx * dx + dy * dy
    if len_sq < 1e-6:
        return math.hypot(p[0] - a[0], p[1] - a[1])
    t = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len_sq))
    return math.hypot(p[0] - (a[0] + t * dx), p[1] - (a[1] + t * dy))


def _simplify_closed_polygon(
    hull: list[tuple[float, float]], tolerance: float
) -> list[tuple[float, float]]:
    if len(hull) <= 3:
        return list(hull)
    pts = list(hull)
    while len(pts) > 3:
        n = len(pts)
        min_dist = float("inf")
        min_idx = 0
        for i in range(n):
            d = _point_to_seg_dist(pts[i], pts[(i - 1) % n], pts[(i + 1) % n])
            if d < min_dist:
                min_dist = d
                min_idx = i
        if min_dist <= tolerance:
            pts.pop(min_idx)
        else:
            break
    return pts


def _estimate_background_rgb(arr: np.ndarray) -> tuple[int, int, int]:
    h, w, _ = arr.shape
    border_pixels: list[tuple[int, int, int]] = []
    for x in range(w):
        r0, g0, b0 = int(arr[0, x, 0]), int(arr[0, x, 1]), int(arr[0, x, 2])
        border_pixels.append((r0, g0, b0))
        if h > 1:
            r1, g1, b1 = int(arr[h - 1, x, 0]), int(arr[h - 1, x, 1]), int(arr[h - 1, x, 2])
            border_pixels.append((r1, g1, b1))
    for y in range(1, max(1, h - 1)):
        r0, g0, b0 = int(arr[y, 0, 0]), int(arr[y, 0, 1]), int(arr[y, 0, 2])
        border_pixels.append((r0, g0, b0))
        if w > 1:
            r1, g1, b1 = int(arr[y, w - 1, 0]), int(arr[y, w - 1, 1]), int(arr[y, w - 1, 2])
            border_pixels.append((r1, g1, b1))

    buckets: dict[int, list[tuple[int, int, int]]] = {}
    for rgb in border_pixels:
        key = ((rgb[0] >> 4) << 8) | ((rgb[1] >> 4) << 4) | (rgb[2] >> 4)
        buckets.setdefault(key, []).append(rgb)
    if not buckets:
        return (int(arr[0, 0, 0]), int(arr[0, 0, 1]), int(arr[0, 0, 2]))
    best = max(buckets.values(), key=len)
    n = len(best)
    return (
        sum(c[0] for c in best) // n,
        sum(c[1] for c in best) // n,
        sum(c[2] for c in best) // n,
    )


def _extract_primitives_python(
    image_bytes: bytes,
    color_tolerance: int = 24,
    min_area: int = 16,
    max_regions: int = 128,
) -> list[RawPrimitive]:
    """Pure-Python parity fallback mirroring ``hbllm_perception_rs.extract_visual_primitives``."""
    if min_area < 1 or max_regions < 1:
        raise ValueError("min_area and max_regions must be >= 1")
    img = safe_open_image_bytes(image_bytes, convert_mode="RGBA")
    arr = np.asarray(img, dtype=np.uint8)
    h, w, _ = arr.shape
    if w == 0 or h == 0:
        raise ValueError("image dimensions must be positive")

    bg_r, bg_g, bg_b = _estimate_background_rgb(arr)
    rgb = arr[:, :, :3].astype(np.int32)
    alpha = arr[:, :, 3]
    l1_bg = np.abs(rgb[:, :, 0] - bg_r) + np.abs(rgb[:, :, 1] - bg_g) + np.abs(rgb[:, :, 2] - bg_b)
    fg_mask = (alpha >= 16) & (l1_bg > int(color_tolerance))

    region_map = np.zeros((h, w), dtype=np.int32)
    raw_regions: list[tuple[int, list[tuple[int, int]]]] = []
    cur_id = 0
    tol = int(color_tolerance)

    for sy in range(h):
        for sx in range(w):
            if not fg_mask[sy, sx] or region_map[sy, sx] != 0:
                continue
            cur_id += 1
            seed_r, seed_g, seed_b = int(rgb[sy, sx, 0]), int(rgb[sy, sx, 1]), int(rgb[sy, sx, 2])
            region_map[sy, sx] = cur_id
            q: deque[tuple[int, int]] = deque([(sx, sy)])
            pixels: list[tuple[int, int]] = []
            while q:
                px, py = q.popleft()
                pixels.append((px, py))
                for nx, ny in ((px - 1, py), (px + 1, py), (px, py - 1), (px, py + 1)):
                    if 0 <= nx < w and 0 <= ny < h and fg_mask[ny, nx] and region_map[ny, nx] == 0:
                        dist = (
                            abs(int(rgb[ny, nx, 0]) - seed_r)
                            + abs(int(rgb[ny, nx, 1]) - seed_g)
                            + abs(int(rgb[ny, nx, 2]) - seed_b)
                        )
                        if dist <= tol:
                            region_map[ny, nx] = cur_id
                            q.append((nx, ny))
            if len(pixels) >= min_area:
                raw_regions.append((cur_id, pixels))

    raw_regions.sort(key=lambda item: (-len(item[1]), item[1][0][1], item[1][0][0]))
    raw_regions = raw_regions[:max_regions]

    out: list[RawPrimitive] = []
    for reg_id, pixels in raw_regions:
        area = len(pixels)
        xs = [p[0] for p in pixels]
        ys = [p[1] for p in pixels]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        bw = float(max_x - min_x + 1)
        bh = float(max_y - min_y + 1)
        cx = (sum(xs) / area) + 0.5
        cy = (sum(ys) / area) + 0.5
        fill_ratio = min(1.0, area / max(1.0, bw * bh))
        aspect = max(bw, bh) / max(1.0, min(bw, bh))

        sum_r = sum(int(arr[py, px, 0]) for px, py in pixels)
        sum_g = sum(int(arr[py, px, 1]) for px, py in pixels)
        sum_b = sum(int(arr[py, px, 2]) for px, py in pixels)
        sum_a = sum(int(arr[py, px, 3]) for px, py in pixels)
        rgba = (sum_r // area, sum_g // area, sum_b // area, sum_a // area)

        boundary_pts: list[tuple[float, float]] = []
        for px, py in pixels:
            if (
                px == 0
                or px + 1 == w
                or py == 0
                or py + 1 == h
                or region_map[py, px - 1] != reg_id
                or region_map[py, px + 1] != reg_id
                or region_map[py - 1, px] != reg_id
                or region_map[py + 1, px] != reg_id
            ):
                boundary_pts.append((px + 0.5, py + 0.5))

        box_cx = min_x + bw * 0.5
        box_cy = min_y + bh * 0.5
        rx = max(0.5, bw * 0.5)
        ry = max(0.5, bh * 0.5)
        if boundary_pts:
            rad_errs = [
                (math.hypot((bx - box_cx) / rx, (by - box_cy) / ry) - 1.0) ** 2
                for bx, by in boundary_pts
            ]
            radial_rmse = math.sqrt(sum(rad_errs) / len(boundary_pts))
        else:
            radial_rmse = 1.0

        hull = _convex_hull(boundary_pts)
        p_start, p_end, hull_span = (0.0, 0.0), (0.0, 0.0), 0.0
        if len(hull) == 1:
            p_start = p_end = hull[0]
        elif len(hull) >= 2:
            best_d2 = -1.0
            for i in range(len(hull)):
                for j in range(i + 1, len(hull)):
                    d2 = (hull[j][0] - hull[i][0]) ** 2 + (hull[j][1] - hull[i][1]) ** 2
                    if d2 > best_d2:
                        best_d2 = d2
                        p_start, p_end = hull[i], hull[j]
            hull_span = math.sqrt(max(0.0, best_d2))
        minor_thickness = area / max(1.0, hull_span)

        if (aspect >= 5.0 and min(bw, bh) <= 10.0) or (
            fill_ratio < 0.35 and hull_span >= 8.0 and minor_thickness <= 12.0
        ):
            kind = "line"
            pts = (p_start, p_end)
            conf = max(0.5, min(1.0, 1.0 - min(0.4, minor_thickness / 16.0)))
        elif fill_ratio >= 0.88:
            kind = "rect"
            pts = (
                (float(min_x), float(min_y)),
                (float(min_x) + bw, float(min_y)),
                (float(min_x) + bw, float(min_y) + bh),
                (float(min_x), float(min_y) + bh),
            )
            conf = max(0.5, min(1.0, fill_ratio))
        elif 0.68 <= fill_ratio < 0.88 and radial_rmse <= 0.22:
            kind = "ellipse"
            pts = tuple(_simplify_closed_polygon(hull, 1.0))
            conf = max(0.5, min(1.0, 1.0 - radial_rmse))
        else:
            kind = "polygon"
            pts = tuple(_simplify_closed_polygon(hull, 1.75))
            conf = 0.85

        out.append(
            RawPrimitive(
                kind=kind,
                x=float(min_x),
                y=float(min_y),
                w=bw,
                h=bh,
                cx=cx,
                cy=cy,
                area=area,
                fill_ratio=fill_ratio,
                rgba=rgba,
                points=pts,
                confidence=conf,
            )
        )

    return out


def _extract_primitives(
    image_bytes: bytes,
    *,
    color_tolerance: int = 24,
    min_area: int = 16,
    max_regions: int = 128,
    use_native: bool = True,
) -> list[RawPrimitive]:
    if use_native:
        try:
            import hbllm_perception_rs  # type: ignore[import-not-found]

            native_prims = hbllm_perception_rs.extract_visual_primitives(
                image_bytes,
                color_tolerance=color_tolerance,
                min_area=min_area,
                max_regions=max_regions,
            )
            return [
                RawPrimitive(
                    kind=str(p.kind),
                    x=float(p.x),
                    y=float(p.y),
                    w=float(p.w),
                    h=float(p.h),
                    cx=float(p.cx),
                    cy=float(p.cy),
                    area=int(p.area),
                    fill_ratio=float(p.fill_ratio),
                    rgba=(
                        int(p.rgba[0]),
                        int(p.rgba[1]),
                        int(p.rgba[2]),
                        int(p.rgba[3]),
                    ),
                    points=tuple((float(px), float(py)) for px, py in p.points),
                    confidence=float(p.confidence),
                )
                for p in native_prims
            ]
        except ImportError:
            pass
    return _extract_primitives_python(
        image_bytes,
        color_tolerance=color_tolerance,
        min_area=min_area,
        max_regions=max_regions,
    )


def _primitive_to_local_shape(prim: RawPrimitive, shape_id: str) -> ShapeNode:
    color_hex = _rgba_to_hex(prim.rgba)
    if prim.kind == "rect":
        return ShapeNode(
            op=ShapeOp.RECT,
            id=shape_id,
            x=-prim.w * 0.5,
            y=-prim.h * 0.5,
            w=prim.w,
            h=prim.h,
            style=ShapeStyle(fill=color_hex, rgba=prim.rgba),
        )
    if prim.kind == "ellipse":
        return ShapeNode(
            op=ShapeOp.ELLIPSE,
            id=shape_id,
            cx=0.0,
            cy=0.0,
            rx=prim.w * 0.5,
            ry=prim.h * 0.5,
            style=ShapeStyle(fill=color_hex, rgba=prim.rgba),
        )
    if prim.kind == "line":
        p0 = prim.points[0] if len(prim.points) >= 1 else (prim.x, prim.y)
        p1 = prim.points[1] if len(prim.points) >= 2 else (prim.x + prim.w, prim.y + prim.h)
        stroke_w = max(2.0, min(prim.w, prim.h))
        return ShapeNode(
            op=ShapeOp.LINE,
            id=shape_id,
            x1=p0[0] - prim.cx,
            y1=p0[1] - prim.cy,
            x2=p1[0] - prim.cx,
            y2=p1[1] - prim.cy,
            style=ShapeStyle(stroke=color_hex, stroke_width=stroke_w, rgba=prim.rgba),
        )
    local_pts = tuple((px - prim.cx, py - prim.cy) for px, py in prim.points)
    return ShapeNode(
        op=ShapeOp.POLYGON,
        id=shape_id,
        points=local_pts,
        style=ShapeStyle(fill=color_hex, rgba=prim.rgba),
    )


def _build_shape_alternatives(prim: RawPrimitive, shape_id: str) -> tuple[ShapeAlternative, ...]:
    """Generate ranked candidate geometric fits so primitive uncertainty stays explicit."""
    color_hex = _rgba_to_hex(prim.rgba)
    rect_shape = ShapeNode(
        op=ShapeOp.RECT,
        id=f"{shape_id}_alt_rect",
        x=-prim.w * 0.5,
        y=-prim.h * 0.5,
        w=prim.w,
        h=prim.h,
        style=ShapeStyle(fill=color_hex, rgba=prim.rgba),
    )
    ell_shape = ShapeNode(
        op=ShapeOp.ELLIPSE,
        id=f"{shape_id}_alt_ellipse",
        cx=0.0,
        cy=0.0,
        rx=prim.w * 0.5,
        ry=prim.h * 0.5,
        style=ShapeStyle(fill=color_hex, rgba=prim.rgba),
    )
    local_pts = tuple((px - prim.cx, py - prim.cy) for px, py in prim.points)
    poly_shape = ShapeNode(
        op=ShapeOp.POLYGON,
        id=f"{shape_id}_alt_poly",
        points=local_pts
        or (
            (-prim.w * 0.5, -prim.h * 0.5),
            (prim.w * 0.5, -prim.h * 0.5),
            (prim.w * 0.5, prim.h * 0.5),
            (-prim.w * 0.5, prim.h * 0.5),
        ),
        style=ShapeStyle(fill=color_hex, rgba=prim.rgba),
    )
    err_rect = abs(1.0 - prim.fill_ratio)
    err_ell = abs(0.7854 - prim.fill_ratio)
    err_poly = 0.08 if len(prim.points) >= 3 else 0.25

    candidates: dict[str, tuple[ShapeNode, float]] = {
        "rect": (rect_shape, err_rect),
        "ellipse": (ell_shape, err_ell),
        "polygon": (poly_shape, err_poly),
    }
    ordered: list[ShapeAlternative] = []
    primary_shape = _primitive_to_local_shape(prim, shape_id=shape_id)
    primary_err = candidates.get(prim.kind, (primary_shape, 0.12))[1]
    ordered.append(
        ShapeAlternative(
            kind=prim.kind,
            shape=primary_shape,
            confidence=prim.confidence,
            fit_error=float(primary_err),
        )
    )
    for kind, (alt_shape, err) in sorted(candidates.items(), key=lambda kv: kv[1][1]):
        if kind == prim.kind:
            continue
        alt_conf = max(0.05, min(0.95, 1.0 - err * 1.4))
        ordered.append(
            ShapeAlternative(
                kind=kind,
                shape=alt_shape,
                confidence=float(alt_conf),
                fit_error=float(err),
            )
        )
    return tuple(ordered)


def build_formal_topology_edges(
    shape_entries: Sequence[dict[str, Any]],
    text_entries: Sequence[dict[str, Any]],
    *,
    img_w: int,
    img_h: int,
    evidence_ref: str,
    provenance: Provenance,
) -> list[TransactionOperation]:
    """Build formal ``LOCATED_IN`` (distinct from ``PART_OF``), ``TOUCHING``, ``OVERLAPPING``, and ``CONNECTS`` edges."""
    edge_ops: list[TransactionOperation] = []
    non_line_shapes = [s for s in shape_entries if s["kind"] != "line"]
    line_shapes = [s for s in shape_entries if s["kind"] == "line"]

    # Shape-to-shape geometric containment -> LOCATED_IN (never conflated with semantic PART_OF).
    for child in sorted(non_line_shapes, key=lambda s: s["area"]):
        candidates = [
            p
            for p in sorted(non_line_shapes, key=lambda s: s["area"])
            if p["id"] != child["id"] and p["area"] > child["area"]
        ]
        for parent in candidates:
            inv, ratio = TopologyClassifier.classify_2d_boxes(child["bbox"], parent["bbox"])
            if inv == TopologicalInvariant.CONTAINED:
                local_off = [child["cx"] - parent["cx"], child["cy"] - parent["cy"]]
                child_props = child.setdefault("props", {})
                child_props["parent_entity_id"] = parent["id"]
                child_props["local_offset"] = local_off
                child["parent_id"] = parent["id"]
                spec = TopologyRelationSpec(
                    relation=HCIREdgeType.LOCATED_IN.value,
                    source_id=child["id"],
                    target_id=parent["id"],
                    directionality="directed",
                    symmetric=False,
                    transitive=True,
                    geometry_method="bbox_containment",
                    intersection_ratio=float(ratio),
                    tolerance_px=2.0,
                    confidence=0.95,
                    evidence_ref=evidence_ref,
                )
                edge_ops.append(
                    TransactionOperation(
                        op=TransactionOp.ADD_EDGE,
                        edge=HCIREdge(
                            id=f"e_loc_{uuid.uuid4().hex[:10]}",
                            edge_type=HCIREdgeType.LOCATED_IN,
                            sources=[child["id"]],
                            targets=[parent["id"]],
                            properties={
                                "local_offset": local_off,
                                "containment_ratio": ratio,
                                **spec.to_dict(),
                            },
                            provenance=provenance,
                        ),
                    )
                )
                break

    # Pairwise spatial topology (TOUCHING / OVERLAPPING) with explicit symmetry & ratio metadata.
    for i in range(len(non_line_shapes)):
        for j in range(i + 1, len(non_line_shapes)):
            a = non_line_shapes[i]
            b = non_line_shapes[j]
            inv, ratio = TopologyClassifier.classify_2d_boxes(a["bbox"], b["bbox"])
            if inv == TopologicalInvariant.TOUCHING:
                spec = TopologyRelationSpec(
                    relation=HCIREdgeType.TOUCHING.value,
                    source_id=a["id"],
                    target_id=b["id"],
                    directionality="undirected",
                    symmetric=True,
                    transitive=False,
                    geometry_method="bbox_adjacency_tolerance",
                    intersection_ratio=float(ratio),
                    tolerance_px=2.0,
                    confidence=0.92,
                    evidence_ref=evidence_ref,
                )
                edge_ops.append(
                    TransactionOperation(
                        op=TransactionOp.ADD_EDGE,
                        edge=HCIREdge(
                            id=f"e_touch_{uuid.uuid4().hex[:10]}",
                            edge_type=HCIREdgeType.TOUCHING,
                            sources=[a["id"]],
                            targets=[b["id"]],
                            properties=spec.to_dict(),
                            provenance=provenance,
                        ),
                    )
                )
            elif inv == TopologicalInvariant.OVERLAPPING:
                spec = TopologyRelationSpec(
                    relation=HCIREdgeType.OVERLAPPING.value,
                    source_id=a["id"],
                    target_id=b["id"],
                    directionality="undirected",
                    symmetric=True,
                    transitive=False,
                    geometry_method="bbox_intersection",
                    intersection_ratio=float(ratio),
                    tolerance_px=2.0,
                    confidence=0.95,
                    evidence_ref=evidence_ref,
                )
                edge_ops.append(
                    TransactionOperation(
                        op=TransactionOp.ADD_EDGE,
                        edge=HCIREdge(
                            id=f"e_ov_{uuid.uuid4().hex[:10]}",
                            edge_type=HCIREdgeType.OVERLAPPING,
                            sources=[a["id"]],
                            targets=[b["id"]],
                            properties=spec.to_dict(),
                            provenance=provenance,
                        ),
                    )
                )

    # Bind OCR text spans to tightest containing shape
    shapes_asc = sorted(non_line_shapes, key=lambda s: s["area"])
    for t_entry in text_entries:
        for s_entry in shapes_asc:
            inv, ratio = TopologyClassifier.classify_2d_boxes(t_entry["bbox"], s_entry["bbox"])
            if inv == TopologicalInvariant.CONTAINED:
                local_off = [t_entry["cx"] - s_entry["cx"], t_entry["cy"] - s_entry["cy"]]
                t_entry["props"]["parent_entity_id"] = s_entry["id"]
                t_entry["props"]["local_offset"] = local_off
                part_spec = TopologyRelationSpec(
                    relation=HCIREdgeType.PART_OF.value,
                    source_id=t_entry["id"],
                    target_id=s_entry["id"],
                    directionality="directed",
                    symmetric=False,
                    transitive=False,
                    geometry_method="ocr_box_containment",
                    intersection_ratio=float(ratio),
                    tolerance_px=2.0,
                    confidence=min(0.98, float(t_entry["confidence"])),
                    evidence_ref=evidence_ref,
                )
                edge_ops.append(
                    TransactionOperation(
                        op=TransactionOp.ADD_EDGE,
                        edge=HCIREdge(
                            id=f"e_txt_part_{uuid.uuid4().hex[:10]}",
                            edge_type=HCIREdgeType.PART_OF,
                            sources=[t_entry["id"]],
                            targets=[s_entry["id"]],
                            properties={
                                "relation": "label_of",
                                "local_offset": local_off,
                                "containment_ratio": ratio,
                                **part_spec.to_dict(),
                            },
                            provenance=provenance,
                        ),
                    )
                )
                loc_spec = TopologyRelationSpec(
                    relation=HCIREdgeType.LOCATED_IN.value,
                    source_id=t_entry["id"],
                    target_id=s_entry["id"],
                    directionality="directed",
                    symmetric=False,
                    transitive=True,
                    geometry_method="bbox_containment",
                    intersection_ratio=float(ratio),
                    tolerance_px=2.0,
                    confidence=0.95,
                    evidence_ref=evidence_ref,
                )
                edge_ops.append(
                    TransactionOperation(
                        op=TransactionOp.ADD_EDGE,
                        edge=HCIREdge(
                            id=f"e_txt_loc_{uuid.uuid4().hex[:10]}",
                            edge_type=HCIREdgeType.LOCATED_IN,
                            sources=[t_entry["id"]],
                            targets=[s_entry["id"]],
                            properties={"containment_ratio": ratio, **loc_spec.to_dict()},
                            provenance=provenance,
                        ),
                    )
                )
                break

    # Detect connectors (lines bridging two distinct non-line shapes)
    snap_tol = max(18.0, min(img_w, img_h) * 0.06)
    for line_entry in line_shapes:
        pts = line_entry["points"]
        if len(pts) < 2 or len(non_line_shapes) < 2:
            continue
        p0, p1 = pts[0], pts[-1]
        best_a = min(non_line_shapes, key=lambda s: _point_to_bbox_dist(p0, s["bbox"]))
        best_b = min(non_line_shapes, key=lambda s: _point_to_bbox_dist(p1, s["bbox"]))
        dist_a = _point_to_bbox_dist(p0, best_a["bbox"])
        dist_b = _point_to_bbox_dist(p1, best_b["bbox"])
        if best_a["id"] != best_b["id"] and dist_a <= snap_tol and dist_b <= snap_tol:
            conn_spec = TopologyRelationSpec(
                relation=HCIREdgeType.CONNECTS.value,
                source_id=best_a["id"],
                target_id=best_b["id"],
                directionality="undirected",
                symmetric=True,
                transitive=False,
                geometry_method="endpoint_proximity_bridge",
                intersection_ratio=0.0,
                tolerance_px=float(snap_tol),
                confidence=0.90,
                evidence_ref=evidence_ref,
            )
            edge_ops.append(
                TransactionOperation(
                    op=TransactionOp.ADD_EDGE,
                    edge=HCIREdge(
                        id=f"e_conn_{uuid.uuid4().hex[:10]}",
                        edge_type=HCIREdgeType.CONNECTS,
                        sources=[best_a["id"]],
                        targets=[best_b["id"]],
                        properties={"connector_id": line_entry["id"], **conn_spec.to_dict()},
                        provenance=provenance,
                    ),
                )
            )
    return edge_ops


def _point_to_bbox_dist(pt: tuple[float, float], bbox: tuple[float, float, float, float]) -> float:
    bx, by, bw, bh = bbox
    dx = max(bx - pt[0], 0.0, pt[0] - (bx + bw))
    dy = max(by - pt[1], 0.0, pt[1] - (by + bh))
    return math.hypot(dx, dy)


def _drop_antialias_border_shells(prims: list[RawPrimitive]) -> list[RawPrimitive]:
    """Suppress thin hollow boundary-ring artifacts wrapping solid filled primitives."""
    solids = [p for p in prims if p.kind != "line" and p.fill_ratio >= 0.45]
    if not solids:
        return prims
    kept: list[RawPrimitive] = []
    for p in prims:
        if p.kind == "line" and p.fill_ratio < 0.25:
            is_shell = False
            for s in solids:
                pad = 6.0
                if (
                    p.x >= s.x - pad
                    and p.y >= s.y - pad
                    and (p.x + p.w) <= (s.x + s.w + pad)
                    and (p.y + p.h) <= (s.y + s.h + pad)
                    and p.w >= s.w * 0.6
                    and p.h >= s.h * 0.6
                ):
                    is_shell = True
                    break
            if is_shell:
                continue
        kept.append(p)
    return kept


def _normalize_illumination_rgba(image_bytes: bytes) -> bytes:
    """Remove slow 2D lighting gradients/vignettes via border quadratic surface fit + 3x3 median."""
    from PIL import Image, ImageFilter

    img = safe_open_image_bytes(image_bytes, convert_mode="RGBA")
    filtered = img.filter(ImageFilter.MedianFilter(size=3))
    arr = np.asarray(filtered, dtype=np.float32)
    h, w, _ = arr.shape
    if h < 8 or w < 8:
        out_buf = io.BytesIO()
        filtered.save(out_buf, format="PNG")
        return out_buf.getvalue()

    ys_full = np.linspace(-1.0, 1.0, h, dtype=np.float32)
    xs_full = np.linspace(-1.0, 1.0, w, dtype=np.float32)
    xg, yg = np.meshgrid(xs_full, ys_full)

    band = min(3, max(1, min(h, w) // 8))
    mask = np.zeros((h, w), dtype=bool)
    mask[:band, :] = True
    mask[h - band :, :] = True
    mask[:, :band] = True
    mask[:, w - band :] = True

    xb = xg[mask]
    yb = yg[mask]
    design_b = np.column_stack([np.ones_like(xb), xb, yb, xb * xb, xb * yb, yb * yb])
    design_full = np.column_stack(
        [
            np.ones(h * w, dtype=np.float32),
            xg.ravel(),
            yg.ravel(),
            (xg * xg).ravel(),
            (xg * yg).ravel(),
            (yg * yg).ravel(),
        ]
    )

    rgb = arr[:, :, :3].copy()
    for ch in range(3):
        vals_b = arr[:, :, ch][mask]
        med = float(np.median(vals_b))
        coef, *_ = np.linalg.lstsq(design_b, vals_b, rcond=None)
        surface = (design_full @ coef).reshape((h, w))
        rgb[:, :, ch] = np.clip(rgb[:, :, ch] - (surface - med), 0.0, 255.0)

    out_arr = arr.copy()
    out_arr[:, :, :3] = np.round(rgb)
    out_img = Image.fromarray(out_arr.astype(np.uint8), mode="RGBA")
    buf = io.BytesIO()
    out_img.save(buf, format="PNG")
    return buf.getvalue()


class ImageToSymbolicDeRenderer:
    """De-renders raw images and OCR detections into HCIR TransactionOperations."""

    def de_render(
        self,
        image_bytes: bytes,
        *,
        tenant_id: str,
        scene_id: str = "default",
        ocr_regions: Sequence[OcrTextRegion | dict[str, Any]] = (),
        color_tolerance: int = 24,
        min_area: int = 16,
        max_regions: int = 128,
        commit_mode: str = "governed",
        evidence_store: VisualEvidenceBlobStore | None = None,
        use_native: bool = True,
        normalize_illumination: bool = False,
        auto_ocr: bool = False,
        extract_natural_regions: bool = False,
    ) -> DeRenderResult:
        if not tenant_id:
            raise ValueError("tenant_id must be non-empty")
        if commit_mode not in ("governed", "hypothesis_only"):
            raise ValueError(f"Unsupported commit_mode {commit_mode!r}")

        proc_bytes = (
            _normalize_illumination_rgba(image_bytes) if normalize_illumination else image_bytes
        )
        img = safe_open_image_bytes(proc_bytes, convert_mode="RGBA")
        img_w, img_h = img.size
        arr = np.asarray(img, dtype=np.uint8)
        bg_r, bg_g, bg_b = _estimate_background_rgb(arr)
        bg_hex = f"#{bg_r:02x}{bg_g:02x}{bg_b:02x}"
        image_hash = hashlib.sha256(image_bytes).hexdigest()
        observed_at = time.time()

        base_ref = (
            evidence_store.put_image(tenant_id, image_bytes)
            if evidence_store is not None
            else f"visual_hash://{image_hash[:24]}"
        )
        frame_spec = CoordinateFrameSpec(
            frame_id=f"image_px_{scene_id}_{image_hash[:8]}",
            frame_type="image_px",
            origin=(0.0, 0.0),
            units="px",
            dimensions=2,
            parent_frame_id="world_2d",
        )
        frame_tf = FrameTransform2D(
            from_frame_id=frame_spec.frame_id,
            to_frame_id="world_2d",
            transform=Transform2D(),
            confidence=1.0,
        )
        extractor_id = "hbllm_perception_rs" if use_native else "python_visual_de_renderer"
        extractor_ver = "0.2.0"

        primitives = _extract_primitives(
            proc_bytes,
            color_tolerance=color_tolerance,
            min_area=min_area,
            max_regions=max_regions,
            use_native=use_native,
        )
        if normalize_illumination:
            primitives = _drop_antialias_border_shells(primitives)
        raw_ocr = (
            extract_ocr_regions_tesseract(image_bytes)
            if auto_ocr and not ocr_regions
            else ocr_regions
        )
        normalized_ocr = [
            r if isinstance(r, OcrTextRegion) else OcrTextRegion.from_dict(r)
            for r in raw_ocr
            if (r.text if isinstance(r, OcrTextRegion) else str(r.get("text", "")).strip())
        ]

        scope = Scope(tenant_id=tenant_id)
        prov = Provenance(created_by="symbolic_de_renderer", source_node="symbolic_de_renderer")
        obs_id = f"vis_obs_{scene_id}_{image_hash[:12]}"
        ops: list[TransactionOperation] = []

        region_summaries = [
            {
                "kind": p.kind,
                "bbox": [p.x, p.y, p.w, p.h],
                "rgba": list(p.rgba),
                "confidence": p.confidence,
            }
            for p in primitives
        ]
        for o in normalized_ocr:
            region_summaries.append(
                {
                    "kind": "ocr_text",
                    "text": o.text,
                    "bbox": list(o.bbox),
                    "confidence": o.confidence,
                    "lang": o.lang,
                }
            )

        natural_regions_meta: list[dict[str, Any]] = []
        if extract_natural_regions:
            from hbllm.hcir.grounding.scene.visual_concepts import (
                extract_natural_visual_regions,
            )

            nat_regs = extract_natural_visual_regions(
                image_bytes, min_area=max(64, min_area), max_regions=8, use_native=use_native
            )
            for nr in nat_regs:
                nr_dict = nr.to_dict()
                natural_regions_meta.append(nr_dict)
                region_summaries.append(
                    {
                        "kind": "natural_region",
                        "bbox": [nr.x, nr.y, nr.w, nr.h],
                        "saliency": nr.saliency,
                        "area": nr.area,
                    }
                )

        raw_payload_dict: dict[str, Any] = {
            "scene_id": scene_id,
            "image_size": [img_w, img_h],
            "bg_color": bg_hex,
            "coordinate_frame": frame_spec.to_dict(),
            "extractor_id": extractor_id,
            "extractor_version": extractor_ver,
            "schema_version": 2,
        }
        if natural_regions_meta:
            raw_payload_dict["natural_regions"] = natural_regions_meta

        obs_node = VisualObservationNode(
            id=obs_id,
            scope=scope,
            provenance=prov,
            lifecycle=NodeLifecycle.OBSERVED,
            image_hash=image_hash,
            caption=f"De-rendered scene {scene_id} ({len(primitives)} shapes, {len(normalized_ocr)} OCR spans)",
            regions=region_summaries,
            raw_payload=raw_payload_dict,
            properties={
                "scene_id": scene_id,
                "evidence_ref": base_ref,
                "coordinate_frame_id": frame_spec.frame_id,
                "schema_version": 2,
            },
            sensor_source="visual_de_renderer",
        )
        ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=obs_node))

        shape_entries: list[dict[str, Any]] = []
        hypothesis_ids: list[str] = []
        hypotheses: list[VisualPrimitiveHypothesis] = []
        entity_ids: list[str] = []

        for idx, prim in enumerate(primitives):
            ent_id = f"ent_{scene_id}_shape_{idx}"
            hyp_id = f"hyp_vis_{scene_id}_shape_{idx}"
            local_shape = _primitive_to_local_shape(prim, shape_id=f"shape_{idx}")
            alts = _build_shape_alternatives(prim, shape_id=f"shape_{idx}")
            z_order = 2 if prim.kind == "line" else 1
            bbox = (prim.x, prim.y, prim.w, prim.h)
            reg_ref = VisualEvidenceBlobStore.make_region_ref(base_ref, bbox)
            vprov = VisualProvenance(
                source_id=obs_id,
                source_hash=image_hash,
                extractor_id=extractor_id,
                extractor_version=extractor_ver,
                source_region=bbox,
                coordinate_frame_id=frame_spec.frame_id,
                confidence=prim.confidence,
                derived_from=(obs_id,),
                observed_at=observed_at,
                schema_version=2,
            )
            prim_hyp = VisualPrimitiveHypothesis(
                primitive_id=hyp_id,
                primary_kind=prim.kind,
                geometry=local_shape,
                bounding_region=bbox,
                confidence=prim.confidence,
                source_evidence_ref=reg_ref,
                coordinate_frame_id=frame_spec.frame_id,
                alternatives=alts,
                provenance=vprov,
            )
            hypotheses.append(prim_hyp)
            hypothesis_ids.append(hyp_id)

            props: dict[str, Any] = {
                "scene_id": scene_id,
                "bbox": [prim.x, prim.y, prim.w, prim.h],
                "world_pose": [prim.cx, prim.cy, 0.0, 1.0, 1.0],
                "z_order": z_order,
                "symbolic_form": local_shape.to_dict(),
                "area": prim.area,
                "fill_ratio": prim.fill_ratio,
                "confidence": prim.confidence,
                "image_size": [img_w, img_h],
                "bg_color": bg_hex,
                "kind": prim.kind,
                "points": [[px, py] for px, py in prim.points],
                "coordinate_frame_id": frame_spec.frame_id,
                "coordinate_frame": frame_spec.to_dict(),
                "frame_transform": frame_tf.to_dict(),
                "evidence_ref": reg_ref,
                "visual_provenance": vprov.to_dict(),
                "hypothesis_id": hyp_id,
            }

            hyp_node = HypothesisNode(
                id=hyp_id,
                scope=scope,
                provenance=prov,
                lifecycle=NodeLifecycle.OBSERVED,
                claim=f"Region {bbox} is {prim.kind} (conf={prim.confidence:.2f})",
                confidence=prim.confidence,
                properties={
                    "scene_id": scene_id,
                    "role": "visual_primitive_hypothesis",
                    "target_entity_id": ent_id,
                    "entity_type": f"visual_{prim.kind}",
                    "name": f"{prim.kind}_{ent_id}",
                    "primitive_hypothesis": prim_hyp.to_dict(),
                    "visual_provenance": vprov.to_dict(),
                    "entity_properties": props,
                },
            )
            ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=hyp_node))
            ops.append(
                TransactionOperation(
                    op=TransactionOp.ADD_EDGE,
                    edge=HCIREdge(
                        id=f"e_hobs_{uuid.uuid4().hex[:10]}",
                        edge_type=HCIREdgeType.DERIVED_FROM,
                        sources=[hyp_id],
                        targets=[obs_id],
                        provenance=prov,
                    ),
                )
            )

            shape_entries.append(
                {
                    "id": ent_id,
                    "hyp_id": hyp_id,
                    "prim": prim,
                    "kind": prim.kind,
                    "points": prim.points,
                    "bbox": bbox,
                    "cx": prim.cx,
                    "cy": prim.cy,
                    "area": prim.area,
                    "confidence": prim.confidence,
                    "props": props,
                    "parent_id": None,
                }
            )
            if commit_mode == "governed":
                entity_ids.append(ent_id)

        # Text entries from OCR regions (keeping quad + engine provenance)
        text_entries: list[dict[str, Any]] = []
        text_entity_ids: list[str] = []
        for idx, ocr in enumerate(normalized_ocr):
            ent_id = f"ent_{scene_id}_text_{idx}"
            hyp_id = f"hyp_vis_{scene_id}_text_{idx}"
            bx, by, bw, bh = ocr.bbox
            tcx = bx + bw * 0.5
            tcy = by + bh * 0.5
            text_shape = ShapeNode(
                op=ShapeOp.TEXT,
                id=f"text_{idx}",
                content=ocr.text,
                x=0.0,
                y=0.0,
                font_size=max(10.0, bh * 0.8),
                align="center",
                max_w=max(10.0, bw),
                lang=ocr.lang,
                style=ShapeStyle(fill=ocr.color or "#ffffff"),
            )
            reg_ref = VisualEvidenceBlobStore.make_region_ref(base_ref, ocr.bbox)
            vprov = VisualProvenance(
                source_id=obs_id,
                source_hash=ocr.source_hash or image_hash,
                extractor_id=ocr.engine_id,
                extractor_version=ocr.engine_version,
                source_region=ocr.bbox,
                coordinate_frame_id=frame_spec.frame_id,
                confidence=ocr.confidence,
                derived_from=(obs_id,),
                observed_at=observed_at,
                schema_version=2,
            )
            ocr_hyp = VisualPrimitiveHypothesis(
                primitive_id=hyp_id,
                primary_kind="text",
                geometry=text_shape,
                bounding_region=ocr.bbox,
                confidence=ocr.confidence,
                source_evidence_ref=reg_ref,
                coordinate_frame_id=frame_spec.frame_id,
                alternatives=(
                    ShapeAlternative(kind="text", shape=text_shape, confidence=ocr.confidence),
                ),
                provenance=vprov,
            )
            hypotheses.append(ocr_hyp)
            hypothesis_ids.append(hyp_id)

            props = {
                "scene_id": scene_id,
                "text": ocr.text,
                "bbox": [bx, by, bw, bh],
                "world_pose": [tcx, tcy, 0.0, 1.0, 1.0],
                "z_order": 3,
                "symbolic_form": text_shape.to_dict(),
                "confidence": ocr.confidence,
                "image_size": [img_w, img_h],
                "bg_color": bg_hex,
                "ocr": ocr.to_dict(),
                "kind": "text",
                "coordinate_frame_id": frame_spec.frame_id,
                "coordinate_frame": frame_spec.to_dict(),
                "frame_transform": frame_tf.to_dict(),
                "evidence_ref": reg_ref,
                "visual_provenance": vprov.to_dict(),
                "hypothesis_id": hyp_id,
            }
            if ocr.quad is not None:
                props["quad"] = [[float(qx), float(qy)] for qx, qy in ocr.quad]

            hyp_node = HypothesisNode(
                id=hyp_id,
                scope=scope,
                provenance=prov,
                lifecycle=NodeLifecycle.OBSERVED,
                claim=f"OCR span {ocr.bbox} reads {ocr.text!r} via {ocr.engine_id}",
                confidence=ocr.confidence,
                properties={
                    "scene_id": scene_id,
                    "role": "visual_text_hypothesis",
                    "target_entity_id": ent_id,
                    "entity_type": "visual_text",
                    "name": ocr.text,
                    "primitive_hypothesis": ocr_hyp.to_dict(),
                    "visual_provenance": vprov.to_dict(),
                    "entity_properties": props,
                },
            )
            ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=hyp_node))
            ops.append(
                TransactionOperation(
                    op=TransactionOp.ADD_EDGE,
                    edge=HCIREdge(
                        id=f"e_htobs_{uuid.uuid4().hex[:10]}",
                        edge_type=HCIREdgeType.DERIVED_FROM,
                        sources=[hyp_id],
                        targets=[obs_id],
                        provenance=prov,
                    ),
                )
            )

            text_entries.append(
                {
                    "id": ent_id,
                    "hyp_id": hyp_id,
                    "ocr": ocr,
                    "bbox": (bx, by, bw, bh),
                    "cx": tcx,
                    "cy": tcy,
                    "confidence": ocr.confidence,
                    "props": props,
                }
            )
            if commit_mode == "governed":
                text_entity_ids.append(ent_id)

        if commit_mode == "governed":
            edge_ops = build_formal_topology_edges(
                shape_entries,
                text_entries,
                img_w=img_w,
                img_h=img_h,
                evidence_ref=base_ref,
                provenance=prov,
            )

            for s_entry in shape_entries:
                ent = PhysicalEntityNode(
                    id=s_entry["id"],
                    scope=scope,
                    provenance=prov,
                    lifecycle=NodeLifecycle.VALIDATED,
                    entity_lifecycle=EntityLifecycle.TRACKED,
                    entity_type=f"visual_{s_entry['prim'].kind}",
                    name=f"{s_entry['prim'].kind}_{s_entry['id']}",
                    properties=s_entry["props"],
                    confidence=s_entry["prim"].confidence,
                )
                ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=ent))
                ops.append(
                    TransactionOperation(
                        op=TransactionOp.ADD_EDGE,
                        edge=HCIREdge(
                            id=f"e_id_{uuid.uuid4().hex[:10]}",
                            edge_type=HCIREdgeType.IDENTIFIES,
                            sources=[obs_id],
                            targets=[s_entry["id"]],
                            properties={"evidence_ref": s_entry["props"]["evidence_ref"]},
                            provenance=prov,
                        ),
                    )
                )
                ops.append(
                    TransactionOperation(
                        op=TransactionOp.ADD_EDGE,
                        edge=HCIREdge(
                            id=f"e_edev_{uuid.uuid4().hex[:10]}",
                            edge_type=HCIREdgeType.DERIVED_FROM,
                            sources=[s_entry["id"]],
                            targets=[s_entry["hyp_id"]],
                            provenance=prov,
                        ),
                    )
                )

            for t_entry in text_entries:
                ocr_item: OcrTextRegion = t_entry["ocr"]
                ent = PhysicalEntityNode(
                    id=t_entry["id"],
                    scope=scope,
                    provenance=prov,
                    lifecycle=NodeLifecycle.VALIDATED,
                    entity_lifecycle=EntityLifecycle.TRACKED,
                    entity_type="visual_text",
                    name=ocr_item.text,
                    properties=t_entry["props"],
                    confidence=ocr_item.confidence,
                )
                ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=ent))
                ops.append(
                    TransactionOperation(
                        op=TransactionOp.ADD_EDGE,
                        edge=HCIREdge(
                            id=f"e_id_{uuid.uuid4().hex[:10]}",
                            edge_type=HCIREdgeType.IDENTIFIES,
                            sources=[obs_id],
                            targets=[t_entry["id"]],
                            properties={"evidence_ref": t_entry["props"]["evidence_ref"]},
                            provenance=prov,
                        ),
                    )
                )
                ops.append(
                    TransactionOperation(
                        op=TransactionOp.ADD_EDGE,
                        edge=HCIREdge(
                            id=f"e_tedev_{uuid.uuid4().hex[:10]}",
                            edge_type=HCIREdgeType.DERIVED_FROM,
                            sources=[t_entry["id"]],
                            targets=[t_entry["hyp_id"]],
                            provenance=prov,
                        ),
                    )
                )

            ops.extend(edge_ops)

        return DeRenderResult(
            observation_node_id=obs_id,
            entity_ids=entity_ids,
            text_entity_ids=text_entity_ids,
            operations=ops,
            image_size=(img_w, img_h),
            primitives_count=len(primitives),
            ocr_count=len(normalized_ocr),
            background_hex=bg_hex,
            hypothesis_ids=hypothesis_ids,
            hypotheses=tuple(hypotheses),
            coordinate_frame=frame_spec,
            evidence_ref=base_ref,
        )

    def commit_to_workspace(
        self,
        workspace: Any,
        image_bytes: bytes,
        *,
        tenant_id: str,
        scene_id: str = "default",
        ocr_regions: Sequence[OcrTextRegion | dict[str, Any]] = (),
        color_tolerance: int = 24,
        min_area: int = 16,
        max_regions: int = 128,
        commit_mode: str = "governed",
        evidence_store: VisualEvidenceBlobStore | None = None,
        use_native: bool = True,
        normalize_illumination: bool = False,
        auto_ocr: bool = False,
        extract_natural_regions: bool = False,
    ) -> DeRenderResult:
        """De-render an image and commit resulting nodes/edges transactionally."""
        result = self.de_render(
            image_bytes,
            tenant_id=tenant_id,
            scene_id=scene_id,
            ocr_regions=ocr_regions,
            color_tolerance=color_tolerance,
            min_area=min_area,
            max_regions=max_regions,
            commit_mode=commit_mode,
            evidence_store=evidence_store,
            use_native=use_native,
            normalize_illumination=normalize_illumination,
            auto_ocr=auto_ocr,
            extract_natural_regions=extract_natural_regions,
        )
        workspace.commit_operations(
            result.operations,
            author="symbolic_de_renderer",
            tenant_id=tenant_id,
        )
        return result
