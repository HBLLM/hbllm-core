"""Four-channel visual verification metrics separating pixel, geometry, topology, and semantic error."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from hbllm.hcir.graph import CognitiveGraph
from hbllm.hcir.grounding.contracts.scene import (
    GroundTruthVisualEntity,
    GroundTruthVisualRelation,
    VisualVerificationMetrics,
)
from hbllm.hcir.grounding.scene.de_renderer import _extract_primitives
from hbllm.hcir.nodes import EntityLifecycle, HCIREdgeType, PhysicalEntityNode
from hbllm.perception.safe_image import safe_open_image_bytes

_TOPOLOGY_EDGE_TYPES: frozenset[HCIREdgeType] = frozenset(
    {
        HCIREdgeType.LOCATED_IN,
        HCIREdgeType.PART_OF,
        HCIREdgeType.TOUCHING,
        HCIREdgeType.OVERLAPPING,
        HCIREdgeType.CONNECTS,
        HCIREdgeType.CONTAINS,
    }
)


def _bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix1 = max(ax, bx)
    iy1 = max(ay, by)
    ix2 = min(ax + max(0.0, aw), bx + max(0.0, bw))
    iy2 = min(ay + max(0.0, ah), by + max(0.0, bh))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    union = max(1e-6, max(0.0, aw) * max(0.0, ah) + max(0.0, bw) * max(0.0, bh) - inter)
    return max(0.0, min(1.0, inter / union))


def _greedy_bbox_match(
    pred_boxes: Sequence[tuple[float, float, float, float]],
    ref_boxes: Sequence[tuple[float, float, float, float]],
) -> tuple[list[tuple[int, int, float]], float]:
    if not pred_boxes and not ref_boxes:
        return ([], 1.0)
    cands: list[tuple[float, int, int]] = []
    for i, pb in enumerate(pred_boxes):
        for j, rb in enumerate(ref_boxes):
            iou = _bbox_iou(pb, rb)
            if iou > 0.0:
                cands.append((iou, i, j))
    cands.sort(key=lambda t: t[0], reverse=True)
    used_p: set[int] = set()
    used_r: set[int] = set()
    matched: list[tuple[int, int, float]] = []
    iou_sum = 0.0
    for iou, i, j in cands:
        if i in used_p or j in used_r:
            continue
        used_p.add(i)
        used_r.add(j)
        matched.append((i, j, iou))
        iou_sum += iou
    denom = float(max(1, max(len(pred_boxes), len(ref_boxes))))
    return matched, max(0.0, min(1.0, iou_sum / denom))


def _entity_bbox(node: PhysicalEntityNode) -> tuple[float, float, float, float]:
    raw = node.properties.get("bbox")
    if isinstance(raw, (list, tuple)) and len(raw) >= 4:
        return (float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3]))
    pose = node.properties.get("world_pose")
    if isinstance(pose, (list, tuple)) and len(pose) >= 2:
        return (float(pose[0]) - 12.0, float(pose[1]) - 12.0, 24.0, 24.0)
    return (0.0, 0.0, 0.0, 0.0)


def evaluate_visual_verification(
    original_image_bytes: bytes,
    rendered_image_bytes: bytes,
    graph: CognitiveGraph,
    *,
    tenant_id: str,
    scene_id: str = "default",
    ground_truth_entities: Sequence[GroundTruthVisualEntity | Mapping[str, Any]] | None = None,
    ground_truth_relations: Sequence[GroundTruthVisualRelation | Mapping[str, Any]] | None = None,
    predicted_semantic_labels: Mapping[str, str] | None = None,
    use_native: bool = True,
) -> VisualVerificationMetrics:
    """Compute 4 independent error channels: pixel, geometry, topology, and optional semantic error."""
    from hbllm.hcir.grounding.scene.projector import _compute_residual

    img = safe_open_image_bytes(original_image_bytes, convert_mode="RGBA")
    img_w, img_h = img.size

    pixel_error = float(
        _compute_residual(original_image_bytes, rendered_image_bytes, use_native=use_native)
    )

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

    pred_nodes = sorted(active_entities.values(), key=lambda n: n.id)
    pred_boxes = [_entity_bbox(n) for n in pred_nodes]

    gt_ents = [
        g if isinstance(g, GroundTruthVisualEntity) else GroundTruthVisualEntity.from_dict(g)
        for g in (ground_truth_entities or ())
    ]
    gt_rels = [
        r if isinstance(r, GroundTruthVisualRelation) else GroundTruthVisualRelation.from_dict(r)
        for r in (ground_truth_relations or ())
    ]

    if gt_ents:
        matched, mean_iou = _greedy_bbox_match(pred_boxes, [g.bbox for g in gt_ents])
        geometry_error = max(0.0, min(1.0, 1.0 - mean_iou))

        tp = sum(
            1
            for pi, gi, iou in matched
            if iou >= 0.25
            and (
                str(
                    pred_nodes[pi].properties.get("kind")
                    or pred_nodes[pi].entity_type.removeprefix("visual_")
                )
                == gt_ents[gi].kind
            )
        )
        prec = float(tp) / float(max(1, len(pred_nodes)))
        rec = float(tp) / float(max(1, len(gt_ents)))
        prim_f1: float | None = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0

        # Canonical edge comparison mapped onto GT entity IDs.
        pred_to_gt = {
            pred_nodes[pi].id: gt_ents[gi].entity_id for pi, gi, iou in matched if iou >= 0.15
        }
        pred_edge_set: set[tuple[str, str, str]] = set()
        for edge in graph.edges.values():
            if edge.edge_type not in _TOPOLOGY_EDGE_TYPES or not edge.sources or not edge.targets:
                continue
            s_id, t_id = edge.sources[0], edge.targets[0]
            if s_id not in active_entities or t_id not in active_entities:
                continue
            ms = pred_to_gt.get(s_id, s_id)
            mt = pred_to_gt.get(t_id, t_id)
            rel_val = edge.edge_type.value
            if edge.edge_type in (
                HCIREdgeType.TOUCHING,
                HCIREdgeType.OVERLAPPING,
                HCIREdgeType.CONNECTS,
            ):
                a, b = sorted((ms, mt))
                pred_edge_set.add((rel_val, a, b))
            else:
                pred_edge_set.add((rel_val, ms, mt))

        gt_edge_set: set[tuple[str, str, str]] = set()
        for rel in gt_rels:
            if rel.relation in (
                HCIREdgeType.TOUCHING.value,
                HCIREdgeType.OVERLAPPING.value,
                HCIREdgeType.CONNECTS.value,
            ):
                a, b = sorted((rel.source_id, rel.target_id))
                gt_edge_set.add((rel.relation, a, b))
            else:
                gt_edge_set.add((rel.relation, rel.source_id, rel.target_id))

        if not gt_edge_set and not pred_edge_set:
            top_f1: float | None = 1.0
            topology_error = 0.0
        else:
            edge_tp = len(pred_edge_set & gt_edge_set)
            ep = float(edge_tp) / float(max(1, len(pred_edge_set))) if pred_edge_set else 0.0
            er = float(edge_tp) / float(max(1, len(gt_edge_set))) if gt_edge_set else 0.0
            top_f1 = (2.0 * ep * er / (ep + er)) if (ep + er) > 0.0 else 0.0
            topology_error = max(0.0, min(1.0, 1.0 - top_f1))

        unmatched_nodes = (len(pred_nodes) - len(matched)) + (len(gt_ents) - len(matched))
        edge_diff = len(pred_edge_set ^ gt_edge_set)
        ged: int | None = int(unmatched_nodes + edge_diff)
    else:
        # Without external GT, compare geometry of rendered primitives against original primitives.
        orig_prims = _extract_primitives(
            original_image_bytes,
            color_tolerance=24,
            min_area=16,
            max_regions=128,
            use_native=use_native,
        )
        rend_prims = _extract_primitives(
            rendered_image_bytes,
            color_tolerance=24,
            min_area=16,
            max_regions=128,
            use_native=use_native,
        )
        _, mean_iou = _greedy_bbox_match(
            [(p.x, p.y, p.w, p.h) for p in rend_prims],
            [(p.x, p.y, p.w, p.h) for p in orig_prims],
        )
        geometry_error = max(0.0, min(1.0, 1.0 - mean_iou))
        # Structural check: count vs extracted primitives.
        cnt_diff = abs(len(rend_prims) - len(orig_prims))
        topology_error = float(cnt_diff) / float(max(1, max(len(rend_prims), len(orig_prims))))
        prim_f1 = None
        top_f1 = None
        ged = None

    labeled_gt = [g for g in gt_ents if g.semantic_label is not None]
    if not labeled_gt:
        semantic_error: float | None = None
    else:
        matched_by_gt = {gi: pi for pi, gi, iou in matched if iou >= 0.15}
        sem_map = predicted_semantic_labels or {}
        correct = 0
        for gi, g in enumerate(gt_ents):
            if g.semantic_label is None:
                continue
            pi_opt = matched_by_gt.get(gi)
            if pi_opt is None:
                continue
            pred_lbl = sem_map.get(pred_nodes[pi_opt].id) or pred_nodes[pi_opt].properties.get(
                "semantic_label"
            )
            if pred_lbl == g.semantic_label:
                correct += 1
        semantic_error = 1.0 - (float(correct) / float(len(labeled_gt)))

    return VisualVerificationMetrics(
        pixel_error=pixel_error,
        geometry_error=geometry_error,
        topology_error=topology_error,
        semantic_error=semantic_error,
        primitive_f1=prim_f1,
        mean_bbox_iou=mean_iou,
        topology_f1=top_f1,
        graph_edit_distance=ged,
        image_size=(img_w, img_h),
    )


__all__ = ["evaluate_visual_verification"]
