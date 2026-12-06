"""Stage-3 Visual Hypothesis Promotion, Frame-Transform Invariance & Document Layout Graph.

Operates cleanly over Stage-2 ``HypothesisNode``s produced by ``ImageToSymbolicDeRenderer``
without ever overwriting original ``VisualObservationNode``s or mutating entity identities
under coordinate-frame changes.
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from hbllm.hcir.graph import CognitiveGraph, HCIREdge
from hbllm.hcir.grounding.contracts.scene import (
    FrameTransform2D,
    VisualPrimitiveHypothesis,
)
from hbllm.hcir.grounding.scene.de_renderer import build_formal_topology_edges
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


@dataclass(frozen=True)
class VisualPromotionResult:
    """Result of evaluating Stage-2 visual hypotheses and committing Stage-3 entities."""

    promoted_entity_ids: list[str]
    promoted_hypothesis_ids: list[str]
    rejected_hypothesis_ids: list[str]
    operations: list[TransactionOperation]


class VisualHypothesisCommitter:
    """Promotes uncertain visual hypotheses into governed entities and applies frame transforms."""

    def promote_hypotheses(
        self,
        graph: CognitiveGraph,
        *,
        tenant_id: str,
        scene_id: str = "default",
        min_confidence: float = 0.60,
        select_alternative_by_hyp: Mapping[str, str] | None = None,
    ) -> VisualPromotionResult:
        """Promote Stage-2 ``HypothesisNode``s >= ``min_confidence`` to ``PhysicalEntityNode``s."""
        if not tenant_id:
            raise ValueError("tenant_id must be non-empty")

        scope = Scope(tenant_id=tenant_id)
        prov = Provenance(
            created_by="visual_hypothesis_committer",
            source_node="visual_hypothesis_committer",
        )
        alt_overrides = dict(select_alternative_by_hyp or {})

        hyps: list[HypothesisNode] = []
        for node in graph.all_nodes():
            if not isinstance(node, HypothesisNode):
                continue
            if node.scope.tenant_id != tenant_id:
                continue
            if node.lifecycle in (NodeLifecycle.ARCHIVED, NodeLifecycle.FORGOTTEN):
                continue
            role = str(node.properties.get("role") or "")
            if role not in ("visual_primitive_hypothesis", "visual_text_hypothesis"):
                continue
            if str(node.properties.get("scene_id") or "default") != scene_id:
                continue
            hyps.append(node)
        hyps.sort(key=lambda h: h.id)

        ops: list[TransactionOperation] = []
        promoted_ent_ids: list[str] = []
        promoted_hyp_ids: list[str] = []
        rejected_hyp_ids: list[str] = []
        shape_entries: list[dict[str, Any]] = []
        text_entries: list[dict[str, Any]] = []
        img_w, img_h = 256, 256
        evidence_ref = ""

        for hnode in hyps:
            conf = float(hnode.confidence if hnode.confidence is not None else 0.0)
            role = str(hnode.properties.get("role") or "")
            raw_hyp = hnode.properties.get("primitive_hypothesis")
            prim_hyp = (
                VisualPrimitiveHypothesis.from_dict(raw_hyp)
                if isinstance(raw_hyp, Mapping)
                else None
            )
            if conf < float(min_confidence) or prim_hyp is None:
                rej = hnode.model_copy(
                    update={
                        "lifecycle": NodeLifecycle.ARCHIVED,
                        "properties": {
                            **hnode.properties,
                            "promotion_status": "rejected_low_confidence",
                        },
                    }
                )
                ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=rej))
                rejected_hyp_ids.append(hnode.id)
                continue

            ent_id = str(hnode.properties.get("target_entity_id") or f"ent_{hnode.id}")
            ent_props = dict(hnode.properties.get("entity_properties") or {})
            sz = ent_props.get("image_size")
            if isinstance(sz, (list, tuple)) and len(sz) >= 2:
                img_w, img_h = int(sz[0]), int(sz[1])
            if not evidence_ref:
                evidence_ref = str(prim_hyp.source_evidence_ref).split("#", 1)[0]

            chosen_kind = prim_hyp.primary_kind
            chosen_conf = prim_hyp.confidence
            if hnode.id in alt_overrides:
                wanted = alt_overrides[hnode.id]
                for alt in prim_hyp.alternatives:
                    if alt.kind == wanted:
                        chosen_kind = alt.kind
                        chosen_conf = alt.confidence
                        ent_props["symbolic_form"] = alt.shape.to_dict()
                        ent_props["kind"] = alt.kind
                        break

            promoted_hyp = hnode.model_copy(
                update={
                    "lifecycle": NodeLifecycle.VALIDATED,
                    "properties": {
                        **hnode.properties,
                        "promotion_status": "promoted",
                        "selected_kind": chosen_kind,
                    },
                }
            )
            ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=promoted_hyp))
            promoted_hyp_ids.append(hnode.id)

            ent_type = (
                "visual_text" if role == "visual_text_hypothesis" else f"visual_{chosen_kind}"
            )
            ent_name = str(hnode.properties.get("name") or f"{chosen_kind}_{ent_id}")
            ent = PhysicalEntityNode(
                id=ent_id,
                scope=scope,
                provenance=prov,
                lifecycle=NodeLifecycle.VALIDATED,
                entity_lifecycle=EntityLifecycle.TRACKED,
                entity_type=ent_type,
                name=ent_name,
                properties=ent_props,
                confidence=chosen_conf,
            )
            ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=ent))
            promoted_ent_ids.append(ent_id)

            obs_id = prim_hyp.provenance.source_id if prim_hyp.provenance is not None else ""
            if obs_id and isinstance(graph.get_node(obs_id), VisualObservationNode):
                ops.append(
                    TransactionOperation(
                        op=TransactionOp.ADD_EDGE,
                        edge=HCIREdge(
                            id=f"e_pid_{uuid.uuid4().hex[:10]}",
                            edge_type=HCIREdgeType.IDENTIFIES,
                            sources=[obs_id],
                            targets=[ent_id],
                            properties={"evidence_ref": prim_hyp.source_evidence_ref},
                            provenance=prov,
                        ),
                    )
                )
            ops.append(
                TransactionOperation(
                    op=TransactionOp.ADD_EDGE,
                    edge=HCIREdge(
                        id=f"e_pdev_{uuid.uuid4().hex[:10]}",
                        edge_type=HCIREdgeType.DERIVED_FROM,
                        sources=[ent_id],
                        targets=[hnode.id],
                        provenance=prov,
                    ),
                )
            )

            bbox = prim_hyp.bounding_region
            cx = bbox[0] + bbox[2] * 0.5
            cy = bbox[1] + bbox[3] * 0.5
            if role == "visual_text_hypothesis":
                text_entries.append(
                    {
                        "id": ent_id,
                        "bbox": bbox,
                        "cx": cx,
                        "cy": cy,
                        "confidence": chosen_conf,
                        "props": ent_props,
                    }
                )
            else:
                pts = tuple(
                    (float(p[0]), float(p[1]))
                    for p in (ent_props.get("points") or ())
                    if len(p) >= 2
                )
                shape_entries.append(
                    {
                        "id": ent_id,
                        "kind": chosen_kind,
                        "bbox": bbox,
                        "cx": cx,
                        "cy": cy,
                        "area": int(ent_props.get("area", max(1, int(bbox[2] * bbox[3])))),
                        "points": pts,
                        "props": ent_props,
                    }
                )

        if shape_entries or text_entries:
            ops.extend(
                build_formal_topology_edges(
                    shape_entries,
                    text_entries,
                    img_w=img_w,
                    img_h=img_h,
                    evidence_ref=evidence_ref,
                    provenance=prov,
                )
            )

        return VisualPromotionResult(
            promoted_entity_ids=promoted_ent_ids,
            promoted_hypothesis_ids=promoted_hyp_ids,
            rejected_hypothesis_ids=rejected_hyp_ids,
            operations=ops,
        )

    def commit_promotions(
        self,
        workspace: Any,
        *,
        tenant_id: str,
        scene_id: str = "default",
        min_confidence: float = 0.60,
        select_alternative_by_hyp: Mapping[str, str] | None = None,
    ) -> VisualPromotionResult:
        """Promote eligible visual hypotheses and commit atomically to ``workspace``."""
        res = self.promote_hypotheses(
            workspace.graph,
            tenant_id=tenant_id,
            scene_id=scene_id,
            min_confidence=min_confidence,
            select_alternative_by_hyp=select_alternative_by_hyp,
        )
        if res.operations:
            workspace.commit_operations(
                res.operations,
                author="visual_hypothesis_committer",
                tenant_id=tenant_id,
            )
        return res

    def apply_frame_transform(
        self,
        graph: CognitiveGraph,
        *,
        tenant_id: str,
        scene_id: str,
        frame_transform: FrameTransform2D,
    ) -> list[TransactionOperation]:
        """Re-project coordinates into ``frame_transform.to_frame_id`` with ZERO entity ID changes."""
        ops: list[TransactionOperation] = []
        for node in graph.all_nodes():
            if not isinstance(node, PhysicalEntityNode):
                continue
            if node.scope.tenant_id != tenant_id:
                continue
            if str(node.properties.get("scene_id") or "default") != scene_id:
                continue
            props = dict(node.properties)
            raw_pose = props.get("world_pose")
            if isinstance(raw_pose, (list, tuple)) and len(raw_pose) >= 5:
                old_pose = (
                    float(raw_pose[0]),
                    float(raw_pose[1]),
                    float(raw_pose[2]),
                    float(raw_pose[3]),
                    float(raw_pose[4]),
                )
                new_pose = frame_transform.apply_pose(old_pose)
                props["world_pose"] = list(new_pose)
            raw_bbox = props.get("bbox")
            if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) >= 4:
                bx, by, bw, bh = (
                    float(raw_bbox[0]),
                    float(raw_bbox[1]),
                    float(raw_bbox[2]),
                    float(raw_bbox[3]),
                )
                corners = [
                    frame_transform.apply_point((bx, by)),
                    frame_transform.apply_point((bx + bw, by)),
                    frame_transform.apply_point((bx + bw, by + bh)),
                    frame_transform.apply_point((bx, by + bh)),
                ]
                min_x = min(c[0] for c in corners)
                min_y = min(c[1] for c in corners)
                max_x = max(c[0] for c in corners)
                max_y = max(c[1] for c in corners)
                props["bbox"] = [min_x, min_y, max_x - min_x, max_y - min_y]

            props["coordinate_frame_id"] = frame_transform.to_frame_id
            props["frame_transform"] = frame_transform.to_dict()
            updated = node.model_copy(update={"properties": props})
            ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=updated))
        return ops

    def commit_frame_transform(
        self,
        workspace: Any,
        *,
        tenant_id: str,
        scene_id: str,
        frame_transform: FrameTransform2D,
    ) -> list[TransactionOperation]:
        """Apply a coordinate frame transform transactionally while keeping entity IDs invariant."""
        ops = self.apply_frame_transform(
            workspace.graph,
            tenant_id=tenant_id,
            scene_id=scene_id,
            frame_transform=frame_transform,
        )
        if ops:
            workspace.commit_operations(
                ops,
                author="visual_hypothesis_committer",
                tenant_id=tenant_id,
            )
        return ops

    def build_document_layout_ops(
        self,
        graph: CognitiveGraph,
        *,
        tenant_id: str,
        scene_id: str = "default",
    ) -> list[TransactionOperation]:
        """Organize ``visual_text`` entities into an HCIR Document -> Section -> Heading/Paragraph graph."""
        text_nodes: list[PhysicalEntityNode] = [
            node
            for node in graph.all_nodes()
            if isinstance(node, PhysicalEntityNode)
            and node.scope.tenant_id == tenant_id
            and node.entity_type == "visual_text"
            and str(node.properties.get("scene_id") or "default") == scene_id
        ]
        if not text_nodes:
            return []

        def _sort_key(n: PhysicalEntityNode) -> tuple[float, float, str]:
            bb = n.properties.get("bbox") or [0.0, 0.0, 0.0, 0.0]
            return (float(bb[1]), float(bb[0]), n.id)

        ordered = sorted(text_nodes, key=_sort_key)
        heights = [float((n.properties.get("bbox") or [0, 0, 0, 14])[3]) for n in ordered]
        median_h = sorted(heights)[len(heights) // 2] if heights else 14.0

        scope = Scope(tenant_id=tenant_id)
        prov = Provenance(
            created_by="visual_document_layout_builder",
            source_node="visual_document_layout_builder",
        )
        doc_id = f"doc_{scene_id}"
        doc_node = PhysicalEntityNode(
            id=doc_id,
            scope=scope,
            provenance=prov,
            lifecycle=NodeLifecycle.VALIDATED,
            entity_lifecycle=EntityLifecycle.TRACKED,
            entity_type="document",
            name=f"document_{scene_id}",
            properties={"scene_id": scene_id, "role": "document_root"},
        )
        ops: list[TransactionOperation] = [
            TransactionOperation(op=TransactionOp.UPSERT_NODE, node=doc_node)
        ]

        sec_idx = 0
        current_sec_id = f"sec_{scene_id}_{sec_idx}"
        sec_node = PhysicalEntityNode(
            id=current_sec_id,
            scope=scope,
            provenance=prov,
            lifecycle=NodeLifecycle.VALIDATED,
            entity_lifecycle=EntityLifecycle.TRACKED,
            entity_type="document_section",
            name=f"section_{sec_idx}",
            properties={"scene_id": scene_id, "section_index": sec_idx},
        )
        ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=sec_node))
        ops.append(
            TransactionOperation(
                op=TransactionOp.ADD_EDGE,
                edge=HCIREdge(
                    id=f"e_doc_sec_{uuid.uuid4().hex[:10]}",
                    edge_type=HCIREdgeType.CONTAINS,
                    sources=[doc_id],
                    targets=[current_sec_id],
                    properties={"layout_role": "document_contains_section"},
                    provenance=prov,
                ),
            )
        )

        section_started_with_content = False
        for i, tnode in enumerate(ordered):
            bb = tnode.properties.get("bbox") or [0.0, 0.0, 10.0, 14.0]
            h_val = float(bb[3])
            is_heading = h_val >= median_h * 1.25
            if is_heading and section_started_with_content:
                sec_idx += 1
                current_sec_id = f"sec_{scene_id}_{sec_idx}"
                new_sec = PhysicalEntityNode(
                    id=current_sec_id,
                    scope=scope,
                    provenance=prov,
                    lifecycle=NodeLifecycle.VALIDATED,
                    entity_lifecycle=EntityLifecycle.TRACKED,
                    entity_type="document_section",
                    name=f"section_{sec_idx}",
                    properties={"scene_id": scene_id, "section_index": sec_idx},
                )
                ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=new_sec))
                ops.append(
                    TransactionOperation(
                        op=TransactionOp.ADD_EDGE,
                        edge=HCIREdge(
                            id=f"e_doc_sec_{uuid.uuid4().hex[:10]}",
                            edge_type=HCIREdgeType.CONTAINS,
                            sources=[doc_id],
                            targets=[current_sec_id],
                            properties={"layout_role": "document_contains_section"},
                            provenance=prov,
                        ),
                    )
                )
            section_started_with_content = True
            layout_role = "heading" if is_heading else "paragraph"
            ops.append(
                TransactionOperation(
                    op=TransactionOp.ADD_EDGE,
                    edge=HCIREdge(
                        id=f"e_sec_blk_{uuid.uuid4().hex[:10]}",
                        edge_type=HCIREdgeType.CONTAINS,
                        sources=[current_sec_id],
                        targets=[tnode.id],
                        properties={"layout_role": layout_role, "reading_order": i},
                        provenance=prov,
                    ),
                )
            )
            if i > 0:
                ops.append(
                    TransactionOperation(
                        op=TransactionOp.ADD_EDGE,
                        edge=HCIREdge(
                            id=f"e_read_{uuid.uuid4().hex[:10]}",
                            edge_type=HCIREdgeType.BEFORE,
                            sources=[ordered[i - 1].id],
                            targets=[tnode.id],
                            properties={"relation": "reading_order"},
                            provenance=prov,
                        ),
                    )
                )
        return ops

    def commit_document_layout(
        self,
        workspace: Any,
        *,
        tenant_id: str,
        scene_id: str = "default",
    ) -> list[TransactionOperation]:
        """Commit an HCIR document layout hierarchy over OCR text entities."""
        ops = self.build_document_layout_ops(
            workspace.graph, tenant_id=tenant_id, scene_id=scene_id
        )
        if ops:
            workspace.commit_operations(
                ops,
                author="visual_document_layout_builder",
                tenant_id=tenant_id,
            )
        return ops


def build_transform_invariant_check(entities: Sequence[PhysicalEntityNode]) -> tuple[str, ...]:
    """Return canonical sorted entity IDs for transform invariance verification."""
    return tuple(sorted(e.id for e in entities))


__all__ = [
    "VisualHypothesisCommitter",
    "VisualPromotionResult",
    "build_transform_invariant_check",
]
