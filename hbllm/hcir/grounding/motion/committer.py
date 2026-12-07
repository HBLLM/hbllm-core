"""Stage-3 Motion Hypothesis Promotion & Frame-Transform Invariance (M2)."""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from hbllm.hcir.graph import CognitiveGraph, HCIREdge
from hbllm.hcir.grounding.contracts.motion_scene import (
    MotionNode,
    MotionOp,
    MotionPrimitiveHypothesis,
    TrajectoryKeyframe,
)
from hbllm.hcir.grounding.contracts.scene import FrameTransform2D
from hbllm.hcir.nodes import (
    EntityLifecycle,
    EventNode,
    HCIREdgeType,
    HypothesisNode,
    NodeLifecycle,
    ObservationNode,
    PhysicalEntityNode,
)
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope


@dataclass(frozen=True)
class MotionPromotionResult:
    """Result of promoting Stage-2 motion hypotheses into entities & events."""

    promoted_entity_ids: list[str]
    promoted_event_ids: list[str]
    promoted_hypothesis_ids: list[str]
    rejected_hypothesis_ids: list[str]
    operations: list[TransactionOperation]


class MotionHypothesisCommitter:
    """Promotes Stage-2 motion hypotheses and re-projects coordinate frames without ID churn."""

    def promote_hypotheses(
        self,
        graph: CognitiveGraph,
        *,
        tenant_id: str,
        scene_id: str = "default",
        min_confidence: float = 0.60,
        select_alternative_by_hyp: Mapping[str, str] | None = None,
    ) -> MotionPromotionResult:
        if not tenant_id:
            raise ValueError("tenant_id must be non-empty")

        scope = Scope(tenant_id=tenant_id)
        prov = Provenance(
            created_by="motion_hypothesis_committer",
            source_node="motion_hypothesis_committer",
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
            if str(node.properties.get("role") or "") != "motion_primitive_hypothesis":
                continue
            if str(node.properties.get("scene_id") or "default") != scene_id:
                continue
            hyps.append(node)
        hyps.sort(key=lambda h: h.id)

        ops: list[TransactionOperation] = []
        promoted_ent_ids: list[str] = []
        promoted_ev_ids: list[str] = []
        promoted_hyp_ids: list[str] = []
        rejected_hyp_ids: list[str] = []
        seen_entities: set[str] = set()
        per_entity_unary: dict[str, list[tuple[float, str]]] = {}

        for hnode in hyps:
            conf = float(hnode.confidence if hnode.confidence is not None else 0.0)
            raw_hyp = hnode.properties.get("primitive_hypothesis")
            prim_hyp = (
                MotionPrimitiveHypothesis.from_dict(raw_hyp)
                if isinstance(raw_hyp, Mapping)
                else None
            )
            chosen_alt = alt_overrides.get(hnode.id)
            chosen_conf = conf
            ev_kind = str(hnode.properties.get("event_kind") or "motion_rest")
            ev_data = dict(hnode.properties.get("event_data") or {})

            if prim_hyp is not None and chosen_alt is not None:
                for alt in prim_hyp.alternatives:
                    if alt.kind == chosen_alt:
                        chosen_conf = float(alt.confidence)
                        ev_kind = f"motion_{alt.kind}"
                        ev_data["motion_form"] = alt.node.to_dict()
                        break

            if chosen_conf < float(min_confidence) and hnode.id not in alt_overrides:
                rejected_hyp_ids.append(hnode.id)
                archived = hnode.model_copy(update={"lifecycle": NodeLifecycle.ARCHIVED})
                ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=archived))
                continue

            ent_id = str(hnode.properties.get("target_entity_id") or "")
            ent_props = hnode.properties.get("entity_properties")
            if ent_id and isinstance(ent_props, Mapping) and ent_id not in seen_entities:
                seen_entities.add(ent_id)
                promoted_ent_ids.append(ent_id)
                ent_node = PhysicalEntityNode(
                    id=ent_id,
                    scope=scope,
                    provenance=prov,
                    lifecycle=NodeLifecycle.VALIDATED,
                    entity_lifecycle=EntityLifecycle.TRACKED,
                    entity_type=f"moving_{ent_props.get('kind', 'rect')}",
                    name=ent_id,
                    properties=dict(ent_props),
                )
                ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=ent_node))

            ev_id = str(hnode.properties.get("target_event_id") or f"mot_{uuid.uuid4().hex[:8]}")
            ev_ts = float(hnode.properties.get("event_timestamp", 0.0))
            ev_node = EventNode(
                id=ev_id,
                scope=scope,
                provenance=prov,
                lifecycle=NodeLifecycle.VALIDATED,
                event_kind=ev_kind,
                event_timestamp=ev_ts,
                confidence=chosen_conf,
                event_data=ev_data,
                properties={
                    "scene_id": scene_id,
                    "coordinate_frame_id": str(ev_data.get("coordinate_frame_id") or "world_2d"),
                    "evidence_ref": str(ev_data.get("evidence_ref") or ""),
                    "motion_provenance": hnode.properties.get("motion_provenance"),
                    "hypothesis_id": hnode.id,
                },
            )
            ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=ev_node))
            promoted_ev_ids.append(ev_id)

            obs_id = prim_hyp.provenance.source_id if prim_hyp and prim_hyp.provenance else ""
            if obs_id and isinstance(graph.get_node(obs_id), ObservationNode):
                ops.append(
                    TransactionOperation(
                        op=TransactionOp.ADD_EDGE,
                        edge=HCIREdge(
                            id=f"e_mid_{uuid.uuid4().hex[:10]}",
                            edge_type=HCIREdgeType.IDENTIFIES,
                            sources=[obs_id],
                            targets=[ev_id],
                            provenance=prov,
                        ),
                    )
                )
            if ent_id:
                ops.append(
                    TransactionOperation(
                        op=TransactionOp.ADD_EDGE,
                        edge=HCIREdge(
                            id=f"e_ment_{uuid.uuid4().hex[:10]}",
                            edge_type=HCIREdgeType.CHANGES_STATE_OF,
                            sources=[ev_id],
                            targets=[ent_id],
                            provenance=prov,
                        ),
                    )
                )
                mform = ev_data.get("motion_form")
                if isinstance(mform, Mapping) and mform.get("secondary_entity_id") is None:
                    per_entity_unary.setdefault(ent_id, []).append((ev_ts, ev_id))

            promoted_hyp_ids.append(hnode.id)
            validated = hnode.model_copy(update={"lifecycle": NodeLifecycle.VALIDATED})
            ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=validated))

        for items in per_entity_unary.values():
            if len(items) < 2:
                continue
            items.sort(key=lambda pair: (pair[0], pair[1]))
            for i in range(len(items) - 1):
                ops.append(
                    TransactionOperation(
                        op=TransactionOp.ADD_EDGE,
                        edge=HCIREdge(
                            id=f"e_mbef_{uuid.uuid4().hex[:10]}",
                            edge_type=HCIREdgeType.BEFORE,
                            sources=[items[i][1]],
                            targets=[items[i + 1][1]],
                            provenance=prov,
                        ),
                    )
                )

        return MotionPromotionResult(
            promoted_entity_ids=promoted_ent_ids,
            promoted_event_ids=promoted_ev_ids,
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
    ) -> MotionPromotionResult:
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
                author="motion_hypothesis_committer",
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
        """Re-project motion event & entity coordinates into ``to_frame_id`` with ZERO ID churn."""
        ops: list[TransactionOperation] = []
        for node in graph.all_nodes():
            if node.scope.tenant_id != tenant_id:
                continue
            if isinstance(node, PhysicalEntityNode):
                if str(node.properties.get("scene_id") or "default") != scene_id:
                    continue
                props = dict(node.properties)
                raw_pose = props.get("world_pose")
                if isinstance(raw_pose, (list, tuple)) and len(raw_pose) >= 5:
                    new_pose = frame_transform.apply_pose(
                        (
                            float(raw_pose[0]),
                            float(raw_pose[1]),
                            float(raw_pose[2]),
                            float(raw_pose[3]),
                            float(raw_pose[4]),
                        )
                    )
                    props["world_pose"] = list(new_pose)
                props["coordinate_frame_id"] = frame_transform.to_frame_id
                ops.append(
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE,
                        node=node.model_copy(update={"properties": props}),
                    )
                )
            elif isinstance(node, EventNode) and node.event_kind.startswith("motion_"):
                if str(node.event_data.get("scene_id") or "default") != scene_id:
                    continue
                ev_data = dict(node.event_data)
                raw_form = ev_data.get("motion_form")
                if isinstance(raw_form, Mapping):
                    mnode = MotionNode.from_dict(raw_form)
                    nx0, ny0 = frame_transform.apply_point((mnode.x0, mnode.y0))
                    # Rotate & scale velocity vector cleanly
                    v0 = frame_transform.apply_point((0.0, 0.0))
                    v1 = frame_transform.apply_point((mnode.vx, mnode.vy))
                    nvx, nvy = v1[0] - v0[0], v1[1] - v0[1]
                    a1 = frame_transform.apply_point((mnode.ax, mnode.ay))
                    nax, nay = a1[0] - v0[0], a1[1] - v0[1]
                    ax_vec = frame_transform.apply_point((mnode.axis_x, mnode.axis_y))
                    rax, ray = ax_vec[0] - v0[0], ax_vec[1] - v0[1]
                    new_kfs = tuple(
                        TrajectoryKeyframe(
                            t_s=k.t_s,
                            x=frame_transform.apply_point((k.x, k.y))[0],
                            y=frame_transform.apply_point((k.x, k.y))[1],
                            z=k.z,
                            rot=k.rot + float(frame_transform.transform.rot),
                            vx=frame_transform.apply_point((k.vx, k.vy))[0] - v0[0],
                            vy=frame_transform.apply_point((k.vx, k.vy))[1] - v0[1],
                            vz=k.vz,
                        )
                        for k in mnode.keyframes
                    )
                    avg_scale = 0.5 * (
                        abs(float(frame_transform.transform.sx))
                        + abs(float(frame_transform.transform.sy))
                    )
                    transformed = MotionNode(
                        op=mnode.op,
                        id=mnode.id,
                        entity_id=mnode.entity_id,
                        secondary_entity_id=mnode.secondary_entity_id,
                        start_s=mnode.start_s,
                        duration_s=mnode.duration_s,
                        x0=nx0,
                        y0=ny0,
                        z0=mnode.z0,
                        vx=nvx,
                        vy=nvy,
                        vz=mnode.vz,
                        ax=nax,
                        ay=nay,
                        az=mnode.az,
                        rot0=mnode.rot0 + float(frame_transform.transform.rot),
                        omega=mnode.omega,
                        amplitude=mnode.amplitude * avg_scale,
                        freq_hz=mnode.freq_hz,
                        phase_rad=(
                            mnode.phase_rad + float(frame_transform.transform.rot)
                            if mnode.op == MotionOp.ORBIT
                            else mnode.phase_rad
                        ),
                        axis_x=rax,
                        axis_y=ray,
                        radius=mnode.radius * avg_scale,
                        keyframes=new_kfs,
                        metadata=dict(mnode.metadata),
                    )
                    ev_data["motion_form"] = transformed.to_dict()
                ev_data["coordinate_frame_id"] = frame_transform.to_frame_id
                props = dict(node.properties)
                props["coordinate_frame_id"] = frame_transform.to_frame_id
                ops.append(
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE,
                        node=node.model_copy(update={"event_data": ev_data, "properties": props}),
                    )
                )
        return ops

    def commit_frame_transform(
        self,
        workspace: Any,
        *,
        tenant_id: str,
        scene_id: str,
        frame_transform: FrameTransform2D,
    ) -> list[TransactionOperation]:
        ops = self.apply_frame_transform(
            workspace.graph,
            tenant_id=tenant_id,
            scene_id=scene_id,
            frame_transform=frame_transform,
        )
        if ops:
            workspace.commit_operations(
                ops,
                author="motion_hypothesis_committer",
                tenant_id=tenant_id,
            )
        return ops


__all__ = ["MotionHypothesisCommitter", "MotionPromotionResult"]
