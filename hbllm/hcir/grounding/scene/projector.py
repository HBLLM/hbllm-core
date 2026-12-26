"""Symbolic Object Graph -> Real-Time Canvas Projector & Analysis-by-Synthesis Verifier.

Projects HCIR ``PhysicalEntityNode`` subgraphs (and ``GroundedConceptNode`` /
``VisualConceptNode`` prototype forms) into compact ``ScenePatch`` delta frames,
rasterizes patches offscreen for self-verification, and emits ``PredictionErrorNode``
operations when reconstructed scenes diverge from observed images.
"""

from __future__ import annotations

import io
import math
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from PIL import ImageDraw

from hbllm.hcir.graph import CognitiveGraph
from hbllm.hcir.grounding.contracts.scene import (
    CanvasEventOrigin,
    GroundTruthVisualEntity,
    GroundTruthVisualRelation,
    ScenePatch,
    ScenePatchOp,
    ScenePatchOpType,
    SceneViewport,
    ShapeNode,
    ShapeOp,
    ShapeStyle,
    Transform2D,
    VisualVerificationMetrics,
)
from hbllm.hcir.grounding.scene.de_renderer import _estimate_background_rgb
from hbllm.hcir.grounding.scene.metrics import evaluate_visual_verification
from hbllm.hcir.nodes import (
    EntityLifecycle,
    GroundedConceptNode,
    HCIREdgeType,
    PhysicalEntityNode,
    PredictionErrorNode,
    VisualConceptNode,
)
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope
from hbllm.perception.safe_image import safe_open_image_bytes


@dataclass(frozen=True)
class SynthesisVerificationResult:
    """Result of comparing an offscreen-rendered symbolic scene against an input image."""

    residual: float
    passed: bool
    threshold: float
    rendered_png: bytes
    prediction_error_op: TransactionOperation | None = None
    metrics: VisualVerificationMetrics | None = None


def _parse_color(
    color: str | None, rgba: tuple[int, int, int, int] | None, default: tuple[int, int, int, int]
) -> tuple[int, int, int, int]:
    if rgba is not None:
        return (int(rgba[0]), int(rgba[1]), int(rgba[2]), int(rgba[3]))
    if not color:
        return default
    c = color.strip()
    if c.startswith("#"):
        h = c[1:]
        if len(h) == 6:
            return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), 255)
        if len(h) == 8:
            return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), int(h[6:8], 16))
        if len(h) == 3:
            return (int(h[0] * 2, 16), int(h[1] * 2, 16), int(h[2] * 2, 16), 255)
    return default


def _compose_pose(
    parent: tuple[float, float, float, float, float],
    local: Transform2D | None,
) -> tuple[float, float, float, float, float]:
    if local is None:
        return parent
    px, py, prot, psx, psy = parent
    cos_r = math.cos(prot)
    sin_r = math.sin(prot)
    lx = local.tx * psx
    ly = local.ty * psy
    nx = px + (lx * cos_r - ly * sin_r)
    ny = py + (lx * sin_r + ly * cos_r)
    return (nx, ny, prot + local.rot, psx * local.sx, psy * local.sy)


def _apply_pose_pt(
    pt: tuple[float, float], pose: tuple[float, float, float, float, float]
) -> tuple[float, float]:
    px, py, rot, sx, sy = pose
    x = pt[0] * sx
    y = pt[1] * sy
    if abs(rot) > 1e-6:
        cos_r = math.cos(rot)
        sin_r = math.sin(rot)
        rx = x * cos_r - y * sin_r
        ry = x * sin_r + y * cos_r
        return (px + rx, py + ry)
    return (px + x, py + y)


def _extract_entity_pose(node: PhysicalEntityNode) -> tuple[float, float, float, float, float]:
    raw_pose = node.properties.get("world_pose")
    if isinstance(raw_pose, (list, tuple)) and len(raw_pose) >= 2:
        vals = list(raw_pose) + [0.0, 0.0, 0.0, 1.0, 1.0]
        return (float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3]), float(vals[4]))
    raw_coords = node.properties.get("coords")
    if isinstance(raw_coords, (list, tuple)) and len(raw_coords) >= 2:
        return (float(raw_coords[0]), float(raw_coords[1]), 0.0, 1.0, 1.0)
    raw_bbox = node.properties.get("bbox")
    if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) >= 4:
        return (
            float(raw_bbox[0]) + float(raw_bbox[2]) * 0.5,
            float(raw_bbox[1]) + float(raw_bbox[3]) * 0.5,
            0.0,
            1.0,
            1.0,
        )
    return (0.0, 0.0, 0.0, 1.0, 1.0)


def _resolve_base_shape(graph: CognitiveGraph, node: PhysicalEntityNode) -> ShapeNode:
    sym_form = node.properties.get("symbolic_form")
    if isinstance(sym_form, dict) and "op" in sym_form:
        base = ShapeNode.from_dict(sym_form)
        slots = node.properties.get("slots")
        return base.substitute_slots(slots) if isinstance(slots, dict) else base

    # Check INSTANCE_OF edge -> GroundedConceptNode / VisualConceptNode prototype form_ast
    for edge in graph.edges_from(node.id):
        if edge.edge_type != HCIREdgeType.INSTANCE_OF:
            continue
        for tgt_id in edge.targets:
            concept = graph.get_node(tgt_id)
            if isinstance(concept, GroundedConceptNode):
                form_ast = concept.feature_prototype.get("form_ast")
                if isinstance(form_ast, dict) and "op" in form_ast:
                    base = ShapeNode.from_dict(form_ast)
                    slots = node.properties.get("slots")
                    return base.substitute_slots(slots) if isinstance(slots, dict) else base
            elif isinstance(concept, VisualConceptNode):
                form_ast = concept.properties.get("form_ast")
                if isinstance(form_ast, dict) and "op" in form_ast:
                    base = ShapeNode.from_dict(form_ast)
                    slots = node.properties.get("slots")
                    return base.substitute_slots(slots) if isinstance(slots, dict) else base

    raw_bbox = node.properties.get("bbox")
    if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) >= 4:
        bw = float(raw_bbox[2])
        bh = float(raw_bbox[3])
        return ShapeNode(
            op=ShapeOp.RECT,
            id=node.id,
            x=-bw * 0.5,
            y=-bh * 0.5,
            w=bw,
            h=bh,
            style=ShapeStyle(fill=str(node.properties.get("color", "#60a5fa"))),
        )

    return ShapeNode(
        op=ShapeOp.ELLIPSE,
        id=node.id,
        cx=0.0,
        cy=0.0,
        rx=12.0,
        ry=12.0,
        style=ShapeStyle(fill=str(node.properties.get("color", "#60a5fa"))),
    )


def _compute_residual_python(image_a_bytes: bytes, image_b_bytes: bytes) -> float:
    img_a = safe_open_image_bytes(image_a_bytes, convert_mode="RGBA")
    img_b = safe_open_image_bytes(image_b_bytes, convert_mode="RGBA")
    if img_a.size != img_b.size:
        from PIL import Image

        img_b = img_b.resize(img_a.size, Image.Resampling.BILINEAR)
    arr_a = np.asarray(img_a, dtype=np.int16)[:, :, :3]
    arr_b = np.asarray(img_b, dtype=np.int16)[:, :, :3]
    return float(np.mean(np.abs(arr_a - arr_b)) / 255.0)


def _compute_residual(image_a_bytes: bytes, image_b_bytes: bytes, *, use_native: bool) -> float:
    if use_native:
        try:
            import hbllm_perception_rs  # type: ignore[import-not-found]

            return float(hbllm_perception_rs.compute_image_residual(image_a_bytes, image_b_bytes))
        except ImportError:
            pass
    return _compute_residual_python(image_a_bytes, image_b_bytes)


class SymbolicSceneProjector:
    """Projects HCIR symbolic entities into ``ScenePatch`` diffs and offscreen rasters."""

    def __init__(self) -> None:
        self._seq_by_scene: dict[tuple[str, str], int] = {}
        self._rev_by_scene: dict[tuple[str, str], int] = {}
        self._state_by_scene: dict[
            tuple[str, str], dict[str, tuple[str, tuple[float, float, float, float, float]]]
        ] = {}

    def reset_scene(self, tenant_id: str, scene_id: str = "default") -> None:
        key = (tenant_id, scene_id)
        self._state_by_scene.pop(key, None)
        self._rev_by_scene.pop(key, None)

    def _assemble_composite_shape(
        self,
        graph: CognitiveGraph,
        entity: PhysicalEntityNode,
        children_by_parent: dict[str, list[PhysicalEntityNode]],
        visited: set[str],
    ) -> ShapeNode:
        visited.add(entity.id)
        base = _resolve_base_shape(graph, entity)
        kids = children_by_parent.get(entity.id, [])
        if not kids:
            return base

        parent_pose = _extract_entity_pose(entity)
        assembled_children: list[ShapeNode] = [base]
        for child in sorted(kids, key=lambda n: (int(n.properties.get("z_order", 0)), n.id)):
            if child.id in visited:
                continue
            child_shape = self._assemble_composite_shape(graph, child, children_by_parent, visited)
            raw_off = child.properties.get("local_offset")
            if isinstance(raw_off, (list, tuple)) and len(raw_off) >= 2:
                dx, dy = float(raw_off[0]), float(raw_off[1])
            else:
                cp = _extract_entity_pose(child)
                dx, dy = cp[0] - parent_pose[0], cp[1] - parent_pose[1]
            tf = Transform2D(tx=dx, ty=dy)
            assembled_children.append(
                ShapeNode(
                    op=child_shape.op,
                    id=child.id,
                    x=child_shape.x,
                    y=child_shape.y,
                    w=child_shape.w,
                    h=child_shape.h,
                    rx=child_shape.rx,
                    ry=child_shape.ry,
                    cx=child_shape.cx,
                    cy=child_shape.cy,
                    x1=child_shape.x1,
                    y1=child_shape.y1,
                    x2=child_shape.x2,
                    y2=child_shape.y2,
                    points=child_shape.points,
                    path_d=child_shape.path_d,
                    content=child_shape.content,
                    font_size=child_shape.font_size,
                    align=child_shape.align,
                    max_w=child_shape.max_w,
                    lang=child_shape.lang,
                    rows=child_shape.rows,
                    cols=child_shape.cols,
                    cell_w=child_shape.cell_w,
                    cell_h=child_shape.cell_h,
                    cells_rle=child_shape.cells_rle,
                    palette=child_shape.palette,
                    count=child_shape.count,
                    dx=child_shape.dx,
                    dy=child_shape.dy,
                    d_rot=child_shape.d_rot,
                    style=child_shape.style,
                    transform=tf,
                    children=child_shape.children,
                    metadata=child_shape.metadata,
                )
            )
        return ShapeNode(op=ShapeOp.GROUP, id=entity.id, children=tuple(assembled_children))

    def project_diff(
        self,
        graph: CognitiveGraph,
        *,
        tenant_id: str,
        scene_id: str = "default",
        viewport: SceneViewport | None = None,
        sim_branch: str = "main",
        full: bool = False,
        correlation_id: str = "",
    ) -> ScenePatch:
        """Compute an incremental (or full) ``ScenePatch`` from ``graph`` for ``tenant_id``."""
        key = (tenant_id, scene_id)
        seq = self._seq_by_scene.get(key, 0) + 1
        self._seq_by_scene[key] = seq
        base_rev = 0 if full else self._rev_by_scene.get(key, 0)
        prev_state = {} if full else dict(self._state_by_scene.get(key, {}))

        active_entities: dict[str, PhysicalEntityNode] = {}
        for node in graph.all_nodes():
            if not isinstance(node, PhysicalEntityNode):
                continue
            if node.entity_lifecycle == EntityLifecycle.FORGOTTEN:
                continue
            if node.scope.tenant_id != tenant_id:
                continue
            node_scene = node.properties.get("scene_id")
            if node_scene is not None and str(node_scene) != scene_id:
                continue
            if node_scene is None and scene_id != "default":
                continue
            active_entities[node.id] = node

        parent_of: dict[str, str] = {}
        children_by_parent: dict[str, list[PhysicalEntityNode]] = {}
        for eid, ent in active_entities.items():
            for edge in graph.edges_from(eid):
                if edge.edge_type != HCIREdgeType.PART_OF:
                    continue
                for tgt_id in edge.targets:
                    if tgt_id in active_entities and tgt_id != eid:
                        parent_of[eid] = tgt_id
                        children_by_parent.setdefault(tgt_id, []).append(ent)
                        break
                if eid in parent_of:
                    break

        root_entities = [ent for eid, ent in active_entities.items() if eid not in parent_of]
        root_entities.sort(key=lambda n: (int(n.properties.get("z_order", 0)), n.id))

        resolved_vp = viewport
        if resolved_vp is None:
            inferred_bg = "#0f172a"
            inferred_w, inferred_h = 1280.0, 720.0
            for ent in root_entities:
                sz = ent.properties.get("image_size")
                if isinstance(sz, (list, tuple)) and len(sz) == 2:
                    inferred_w, inferred_h = float(sz[0]), float(sz[1])
                if ent.properties.get("bg_color"):
                    inferred_bg = str(ent.properties["bg_color"])
                break
            resolved_vp = SceneViewport(w=inferred_w, h=inferred_h, bg=inferred_bg)

        ops: list[ScenePatchOp] = []
        if full:
            ops.append(ScenePatchOp(op=ScenePatchOpType.CLEAR))

        new_state: dict[str, tuple[str, tuple[float, float, float, float, float]]] = {}
        for ent in root_entities:
            composite = self._assemble_composite_shape(graph, ent, children_by_parent, set())
            chash = composite.content_hash()
            pose = _extract_entity_pose(ent)
            z = int(ent.properties.get("z_order", 0))
            new_state[ent.id] = (chash, pose)

            prev = prev_state.get(ent.id)
            if full or prev is None or prev[0] != chash:
                ops.append(
                    ScenePatchOp(
                        op=ScenePatchOpType.UPSERT,
                        id=ent.id,
                        z=z,
                        pose=pose,
                        node=composite.to_dict(),
                    )
                )
            elif prev[1] != pose:
                ops.append(
                    ScenePatchOp(
                        op=ScenePatchOpType.TRANSFORM,
                        id=ent.id,
                        pose=pose,
                    )
                )

        if not full:
            for old_id in sorted(prev_state):
                if old_id not in new_state:
                    ops.append(ScenePatchOp(op=ScenePatchOpType.REMOVE, id=old_id))

        self._state_by_scene[key] = new_state
        if ops or full:
            target_rev = base_rev + 1
            self._rev_by_scene[key] = target_rev
        else:
            target_rev = base_rev

        corr_id = correlation_id or f"proj_{scene_id}_{target_rev}"
        return ScenePatch(
            tenant_id=tenant_id,
            scene_id=scene_id,
            seq=seq,
            ops=tuple(ops),
            viewport=resolved_vp,
            sim_branch=sim_branch,
            base_revision=base_rev,
            target_revision=target_rev,
            patch_id=f"sp_{scene_id}_{target_rev}_{seq}",
            schema_version=2,
            event_origin=CanvasEventOrigin.HCIR_PROJECTION,
            correlation_id=corr_id,
        )

    def _draw_shape_node(
        self,
        draw: ImageDraw.ImageDraw,
        node: ShapeNode,
        parent_pose: tuple[float, float, float, float, float],
    ) -> None:
        pose = _compose_pose(parent_pose, node.transform)
        style = node.style
        fill = _parse_color(
            style.fill if style else None, style.rgba if style else None, (0, 0, 0, 0)
        )
        stroke = _parse_color(style.stroke if style else None, None, (0, 0, 0, 0))
        stroke_w = max(1, int(round(style.stroke_width))) if style else 1

        if node.op == ShapeOp.GROUP:
            for child in node.children:
                self._draw_shape_node(draw, child, pose)
            return

        if node.op == ShapeOp.REPEAT and node.children:
            count = max(0, int(node.count or 0))
            dx = float(node.dx or 0.0)
            dy = float(node.dy or 0.0)
            d_rot = float(node.d_rot or 0.0)
            for idx in range(count):
                step_pose = _compose_pose(
                    pose, Transform2D(tx=dx * idx, ty=dy * idx, rot=d_rot * idx)
                )
                for child in node.children:
                    self._draw_shape_node(draw, child, step_pose)
            return

        if node.op == ShapeOp.RECT:
            x = float(node.x or 0.0)
            y = float(node.y or 0.0)
            w = float(node.w or 0.0)
            h = float(node.h or 0.0)
            corners = [
                _apply_pose_pt((x, y), pose),
                _apply_pose_pt((x + w, y), pose),
                _apply_pose_pt((x + w, y + h), pose),
                _apply_pose_pt((x, y + h), pose),
            ]
            draw.polygon(
                corners,
                fill=fill if fill[3] > 0 else None,
                outline=stroke if stroke[3] > 0 else None,
            )
            return

        if node.op == ShapeOp.ELLIPSE:
            cx = float(node.cx or 0.0)
            cy = float(node.cy or 0.0)
            rx = abs(float(node.rx or 0.0) * pose[3])
            ry = abs(float(node.ry or 0.0) * pose[4])
            wc = _apply_pose_pt((cx, cy), pose)
            bbox = [wc[0] - rx, wc[1] - ry, wc[0] + rx, wc[1] + ry]
            draw.ellipse(
                bbox,
                fill=fill if fill[3] > 0 else None,
                outline=stroke if stroke[3] > 0 else None,
                width=stroke_w if stroke[3] > 0 else 0,
            )
            return

        if node.op == ShapeOp.POLYGON and node.points:
            pts = [_apply_pose_pt(pt, pose) for pt in node.points]
            draw.polygon(
                pts,
                fill=fill if fill[3] > 0 else None,
                outline=stroke if stroke[3] > 0 else None,
            )
            return

        if node.op == ShapeOp.LINE:
            p1 = _apply_pose_pt((float(node.x1 or 0.0), float(node.y1 or 0.0)), pose)
            p2 = _apply_pose_pt((float(node.x2 or 0.0), float(node.y2 or 0.0)), pose)
            line_col = stroke if stroke[3] > 0 else fill
            draw.line([p1, p2], fill=line_col, width=stroke_w)
            return

        if node.op == ShapeOp.GRID and node.rows and node.cols:
            cw = float(node.cell_w or 16.0)
            ch = float(node.cell_h or 16.0)
            palette = node.palette or ("#000000", "#ffffff")
            flat_vals: list[int] = []
            for val, run in node.cells_rle:
                flat_vals.extend([int(val)] * max(0, int(run)))
            idx = 0
            for r in range(node.rows):
                for c in range(node.cols):
                    v = flat_vals[idx] if idx < len(flat_vals) else 0
                    idx += 1
                    col_str = palette[v % len(palette)]
                    col = _parse_color(col_str, None, (0, 0, 0, 255))
                    ox = float(node.x or 0.0) + c * cw
                    oy = float(node.y or 0.0) + r * ch
                    corners = [
                        _apply_pose_pt((ox, oy), pose),
                        _apply_pose_pt((ox + cw, oy), pose),
                        _apply_pose_pt((ox + cw, oy + ch), pose),
                        _apply_pose_pt((ox, oy + ch), pose),
                    ]
                    draw.polygon(corners, fill=col)
            return

        if node.op == ShapeOp.TEXT and node.content:
            from PIL import ImageFont

            wc = _apply_pose_pt((float(node.x or 0.0), float(node.y or 0.0)), pose)
            fsize = max(8, int(round(float(node.font_size or 14.0) * abs(pose[4]))))
            font = ImageFont.load_default(size=fsize)
            txt_col = fill if fill[3] > 0 else (255, 255, 255, 255)
            anchor = "mm" if (node.align or "center") == "center" else "lm"
            draw.text(wc, node.content, fill=txt_col, font=font, anchor=anchor)

    def rasterize_patch(self, patch: ScenePatch) -> bytes:
        """Render a ``ScenePatch`` into PNG bytes for offscreen synthesis verification."""
        from PIL import Image, ImageDraw

        w = max(1, int(round(patch.viewport.w)))
        h = max(1, int(round(patch.viewport.h)))
        bg = _parse_color(patch.viewport.bg, None, (15, 23, 42, 255))
        img = Image.new("RGBA", (w, h), bg)
        draw = ImageDraw.Draw(img, "RGBA")

        # MM-043: Reject ANY patch targeting base_revision > 0 without CLEAR/prior base state
        # (even mixed UPSERT + REMOVE/TRANSFORM patches!).
        if patch.base_revision > 0 and not any(op.op == ScenePatchOpType.CLEAR for op in patch.ops):
            raise ValueError(
                f"Cannot apply incremental ScenePatch (base_revision={patch.base_revision}) without base state"
            )
        materialized: dict[
            str, tuple[int, tuple[float, float, float, float, float], ShapeNode]
        ] = {}
        for op in patch.ops:
            if op.op == ScenePatchOpType.CLEAR:
                materialized.clear()
            elif op.op == ScenePatchOpType.REMOVE and op.id:
                materialized.pop(op.id, None)
            elif op.op == ScenePatchOpType.UPSERT and op.id and op.node is not None:
                pose = op.pose or (0.0, 0.0, 0.0, 1.0, 1.0)
                materialized[op.id] = (op.z, pose, ShapeNode.from_dict(op.node))
            elif op.op == ScenePatchOpType.TRANSFORM and op.id and op.id in materialized:
                z, _, shape = materialized[op.id]
                pose = op.pose or (0.0, 0.0, 0.0, 1.0, 1.0)
                materialized[op.id] = (z, pose, shape)

        for _, (_, pose, shape) in sorted(materialized.items(), key=lambda kv: (kv[1][0], kv[0])):
            self._draw_shape_node(draw, shape, pose)

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    def verify_analysis_by_synthesis(
        self,
        original_image_bytes: bytes,
        graph: CognitiveGraph,
        *,
        tenant_id: str,
        scene_id: str = "default",
        threshold: float = 0.18,
        ground_truth_entities: Sequence[GroundTruthVisualEntity | Mapping[str, Any]] | None = None,
        ground_truth_relations: Sequence[GroundTruthVisualRelation | Mapping[str, Any]]
        | None = None,
        predicted_semantic_labels: Mapping[str, str] | None = None,
        use_native: bool = True,
    ) -> SynthesisVerificationResult:
        """Re-render the symbolic graph and emit 4-channel verification + ``PredictionErrorNode`` if exceeded."""
        orig_img = safe_open_image_bytes(original_image_bytes, convert_mode="RGBA")
        w, h = orig_img.size
        arr = np.asarray(orig_img, dtype=np.uint8)
        bg_r, bg_g, bg_b = _estimate_background_rgb(arr)
        bg_hex = f"#{bg_r:02x}{bg_g:02x}{bg_b:02x}"

        # Use an isolated projection pass so verification never mutates streaming delta state.
        helper = SymbolicSceneProjector()
        patch = helper.project_diff(
            graph,
            tenant_id=tenant_id,
            scene_id=scene_id,
            viewport=SceneViewport(w=float(w), h=float(h), bg=bg_hex),
            full=True,
        )
        rendered_png = helper.rasterize_patch(patch)
        metrics = evaluate_visual_verification(
            original_image_bytes,
            rendered_png,
            graph,
            tenant_id=tenant_id,
            scene_id=scene_id,
            ground_truth_entities=ground_truth_entities,
            ground_truth_relations=ground_truth_relations,
            predicted_semantic_labels=predicted_semantic_labels,
            use_native=use_native,
        )
        residual = metrics.pixel_error
        passed = residual <= float(threshold)

        pred_op: TransactionOperation | None = None
        if not passed:
            err_node = PredictionErrorNode(
                id=f"pe_syn_{scene_id}_{uuid.uuid4().hex[:8]}",
                scope=Scope(tenant_id=tenant_id),
                provenance=Provenance(
                    created_by="analysis_by_synthesis", source_node="analysis_by_synthesis"
                ),
                prediction_id=f"scene:{scene_id}",
                predicted_value={"scene_id": scene_id, "ops_count": len(patch.ops)},
                observed_value={"image_size": [w, h]},
                delta=residual,
                error_magnitude=min(1.0, residual),
                suspected_cause="symbolic_reconstruction_residual_exceeded",
                properties={
                    "scene_id": scene_id,
                    "threshold": float(threshold),
                    "pixel_error": metrics.pixel_error,
                    "geometry_error": metrics.geometry_error,
                    "topology_error": metrics.topology_error,
                    "semantic_error": metrics.semantic_error,
                },
            )
            pred_op = TransactionOperation(op=TransactionOp.UPSERT_NODE, node=err_node)

        return SynthesisVerificationResult(
            residual=residual,
            passed=passed,
            threshold=float(threshold),
            rendered_png=rendered_png,
            prediction_error_op=pred_op,
            metrics=metrics,
        )
