"""Stage-3 Sensory Hypothesis Promotion without overwriting original observations."""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from hbllm.hcir.graph import CognitiveGraph, HCIREdge
from hbllm.hcir.grounding.contracts.sensory_scene import SensoryPrimitiveHypothesis
from hbllm.hcir.nodes import (
    EventNode,
    HCIREdgeType,
    HypothesisNode,
    NodeLifecycle,
    ObservationNode,
    WorldVariableNode,
)
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope


@dataclass(frozen=True)
class SensoryPromotionResult:
    """Result of evaluating Stage-2 sensory hypotheses and committing Stage-3 events."""

    promoted_variable_ids: list[str]
    promoted_event_ids: list[str]
    promoted_hypothesis_ids: list[str]
    rejected_hypothesis_ids: list[str]
    operations: list[TransactionOperation]


class SensoryHypothesisCommitter:
    """Promotes uncertain sensory hypotheses into governed ``WorldVariableNode`` + ``EventNode``s."""

    def promote_hypotheses(
        self,
        graph: CognitiveGraph,
        *,
        tenant_id: str,
        scene_id: str = "default",
        min_confidence: float = 0.60,
        select_alternative_by_hyp: Mapping[str, str] | None = None,
    ) -> SensoryPromotionResult:
        if not tenant_id:
            raise ValueError("tenant_id must be non-empty")

        scope = Scope(tenant_id=tenant_id)
        prov = Provenance(
            created_by="sensory_hypothesis_committer",
            source_node="sensory_hypothesis_committer",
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
            if str(node.properties.get("role") or "") != "sensory_primitive_hypothesis":
                continue
            if str(node.properties.get("scene_id") or "default") != scene_id:
                continue
            hyps.append(node)
        hyps.sort(key=lambda h: h.id)

        ops: list[TransactionOperation] = []
        promoted_var_ids: list[str] = []
        promoted_ev_ids: list[str] = []
        promoted_hyp_ids: list[str] = []
        rejected_hyp_ids: list[str] = []
        seen_vars: set[str] = set()
        per_channel_sig_events: dict[str, list[dict[str, Any]]] = {}

        for hnode in hyps:
            conf = float(hnode.confidence if hnode.confidence is not None else 0.0)
            ev_id = str(hnode.properties.get("target_event_id") or f"sen_{uuid.uuid4().hex[:8]}")
            raw_hyp = hnode.properties.get("primitive_hypothesis")
            prim_hyp = (
                SensoryPrimitiveHypothesis.from_dict(raw_hyp)
                if isinstance(raw_hyp, Mapping)
                else None
            )
            chosen_alt_kind = alt_overrides.get(hnode.id)
            chosen_conf = conf
            ev_data = dict(hnode.properties.get("event_data") or {})
            ev_kind = str(hnode.properties.get("event_kind") or "sensory_constant")

            if prim_hyp is not None and chosen_alt_kind is not None:
                for alt in prim_hyp.alternatives:
                    if alt.kind == chosen_alt_kind:
                        chosen_conf = float(alt.confidence)
                        ev_kind = f"sensory_{alt.kind}"
                        ev_data["sensory_form"] = alt.node.to_dict()
                        break

            if chosen_conf < float(min_confidence) and hnode.id not in alt_overrides:
                rejected_hyp_ids.append(hnode.id)
                archived = hnode.model_copy(update={"lifecycle": NodeLifecycle.ARCHIVED})
                ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=archived))
                continue

            var_spec = dict(hnode.properties.get("variable_spec") or {})
            var_id = str(
                var_spec.get("var_id") or f"var_{scene_id}_{ev_data.get('channel_id', 'ch')}"
            )
            if var_id not in seen_vars:
                seen_vars.add(var_id)
                promoted_var_ids.append(var_id)
                var_node = WorldVariableNode(
                    id=var_id,
                    scope=scope,
                    provenance=prov,
                    lifecycle=NodeLifecycle.VALIDATED,
                    variable_name=str(var_spec.get("channel_id") or var_id),
                    value=var_spec.get("latest_value"),
                    unit=str(var_spec.get("unit") or ""),
                    min_value=var_spec.get("min_value"),
                    max_value=var_spec.get("max_value"),
                    properties={
                        "scene_id": scene_id,
                        "modality": str(var_spec.get("modality") or "environmental_sensor"),
                        "evidence_ref": str(ev_data.get("evidence_ref") or ""),
                    },
                )
                ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=var_node))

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
                    "evidence_ref": str(ev_data.get("evidence_ref") or ""),
                    "sensory_provenance": hnode.properties.get("sensory_provenance"),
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
                            id=f"e_sid_{uuid.uuid4().hex[:10]}",
                            edge_type=HCIREdgeType.IDENTIFIES,
                            sources=[obs_id],
                            targets=[ev_id],
                            provenance=prov,
                        ),
                    )
                )
            ops.append(
                TransactionOperation(
                    op=TransactionOp.ADD_EDGE,
                    edge=HCIREdge(
                        id=f"e_svar_{uuid.uuid4().hex[:10]}",
                        edge_type=HCIREdgeType.CHANGES_STATE_OF,
                        sources=[ev_id],
                        targets=[var_id],
                        provenance=prov,
                    ),
                )
            )

            ch_id = str(ev_data.get("channel_id") or "")
            sform = ev_data.get("sensory_form")
            if isinstance(sform, Mapping) and sform.get("duration_s") is not None:
                dur_s = float(sform.get("duration_s") or 0.0)
                st_s = float(sform.get("start_s") or ev_ts)
                per_channel_sig_events.setdefault(ch_id, []).append(
                    {"id": ev_id, "start_s": st_s, "end_s": st_s + dur_s}
                )

            promoted_hyp_ids.append(hnode.id)
            validated = hnode.model_copy(update={"lifecycle": NodeLifecycle.VALIDATED})
            ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=validated))

        for items in per_channel_sig_events.values():
            items.sort(key=lambda x: (x["start_s"], x["id"]))
            for i in range(len(items) - 1):
                a, b = items[i], items[i + 1]
                overlap = min(a["end_s"], b["end_s"]) - max(a["start_s"], b["start_s"])
                etype = HCIREdgeType.OVERLAPPING if overlap > 0.0 else HCIREdgeType.BEFORE
                ops.append(
                    TransactionOperation(
                        op=TransactionOp.ADD_EDGE,
                        edge=HCIREdge(
                            id=f"e_stmp_{uuid.uuid4().hex[:10]}",
                            edge_type=etype,
                            sources=[a["id"]],
                            targets=[b["id"]],
                            provenance=prov,
                        ),
                    )
                )

        return SensoryPromotionResult(
            promoted_variable_ids=promoted_var_ids,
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
    ) -> SensoryPromotionResult:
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
                author="sensory_hypothesis_committer",
                tenant_id=tenant_id,
            )
        return res


__all__ = ["SensoryHypothesisCommitter", "SensoryPromotionResult"]
