"""Epistemically governed Audio Hypothesis Committer (3-stage Observation -> Hypothesis -> Event)."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any

from hbllm.hcir.graph import CognitiveGraph, HCIREdge
from hbllm.hcir.nodes import EventNode, HCIREdgeType, HypothesisNode, NodeLifecycle
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope


@dataclass(frozen=True)
class AudioPromotionResult:
    """Pure result of promoting or archiving audio perception hypotheses."""

    promoted_event_ids: list[str]
    promoted_speech_event_ids: list[str]
    rejected_hypothesis_ids: list[str]
    operations: list[TransactionOperation] = field(default_factory=list)


class AudioHypothesisCommitter:
    """Promotes high-confidence audio hypotheses into VALIDATED ``EventNode``s."""

    def promote_hypotheses(
        self,
        graph: CognitiveGraph,
        *,
        tenant_id: str,
        scene_id: str = "default",
        min_confidence: float = 0.55,
    ) -> AudioPromotionResult:
        if not tenant_id:
            raise ValueError("tenant_id must be non-empty")

        scope = Scope(tenant_id=tenant_id)
        prov = Provenance(
            created_by="audio_hypothesis_committer",
            source_node="audio_hypothesis_committer",
        )
        ops: list[TransactionOperation] = []
        promoted_events: list[str] = []
        promoted_speech: list[str] = []
        rejected_hyps: list[str] = []
        promoted_entries: list[dict[str, Any]] = []
        speech_links: list[tuple[str, dict[str, Any]]] = []

        hyps = [
            n
            for n in graph.all_nodes()
            if isinstance(n, HypothesisNode)
            and n.scope.tenant_id == tenant_id
            and n.lifecycle not in (NodeLifecycle.FORGOTTEN, NodeLifecycle.ARCHIVED)
            and str(n.properties.get("scene_id") or "default") == scene_id
            and isinstance(n.properties.get("audio_hypothesis"), dict)
        ]
        hyps.sort(
            key=lambda h: (0 if not h.properties["audio_hypothesis"].get("is_speech") else 1, h.id)
        )

        for hyp in hyps:
            spec = dict(hyp.properties["audio_hypothesis"])
            obs_id = str(hyp.properties.get("observation_id") or "")
            hyp_conf = float(hyp.confidence) if hyp.confidence is not None else 0.0
            if hyp_conf < float(min_confidence):
                archived = hyp.model_copy(update={"lifecycle": NodeLifecycle.ARCHIVED})
                ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=archived))
                rejected_hyps.append(hyp.id)
                continue

            raw_ev_conf = spec.get("confidence")
            ev_conf = float(raw_ev_conf) if raw_ev_conf is not None else hyp_conf
            ev_id = str(spec["target_event_id"])
            ev_node = EventNode(
                id=ev_id,
                scope=scope,
                provenance=prov,
                lifecycle=NodeLifecycle.VALIDATED,
                event_kind=str(spec["event_kind"]),
                event_data=dict(spec.get("event_data") or {}),
                event_timestamp=float(spec.get("event_timestamp", 0.0)),
                confidence=ev_conf,
                properties={"scene_id": scene_id},
            )
            ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=ev_node))
            if obs_id:
                ops.append(
                    TransactionOperation(
                        op=TransactionOp.ADD_EDGE,
                        edge=HCIREdge(
                            id=f"e_ac_obs_{uuid.uuid4().hex[:10]}",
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
                        id=f"e_ac_sup_{uuid.uuid4().hex[:10]}",
                        edge_type=HCIREdgeType.SUPPORTS,
                        sources=[hyp.id],
                        targets=[ev_id],
                        provenance=prov,
                    ),
                )
            )
            validated_hyp = hyp.model_copy(update={"lifecycle": NodeLifecycle.VALIDATED})
            ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=validated_hyp))

            if bool(spec.get("is_speech")):
                promoted_speech.append(ev_id)
                speech_links.append((ev_id, spec))
            else:
                promoted_events.append(ev_id)
                promoted_entries.append(
                    {
                        "id": ev_id,
                        "start_s": float(spec.get("start_s", 0.0)),
                        "end_s": float(spec.get("end_s", 0.0)),
                    }
                )

        # Temporal ordering & overlap edges across promoted acoustic events
        promoted_entries.sort(key=lambda e: (e["start_s"], e["id"]))
        for i in range(len(promoted_entries)):
            a = promoted_entries[i]
            for j in range(i + 1, len(promoted_entries)):
                b = promoted_entries[j]
                overlap = min(a["end_s"], b["end_s"]) - max(a["start_s"], b["start_s"])
                if overlap > 0.01:
                    ops.append(
                        TransactionOperation(
                            op=TransactionOp.ADD_EDGE,
                            edge=HCIREdge(
                                id=f"e_ac_ov_{uuid.uuid4().hex[:10]}",
                                edge_type=HCIREdgeType.OVERLAPPING,
                                sources=[a["id"]],
                                targets=[b["id"]],
                                properties={"overlap_s": overlap},
                                provenance=prov,
                            ),
                        )
                    )
                elif a["end_s"] <= b["start_s"] + 0.025 and j == i + 1:
                    ops.append(
                        TransactionOperation(
                            op=TransactionOp.ADD_EDGE,
                            edge=HCIREdge(
                                id=f"e_ac_bef_{uuid.uuid4().hex[:10]}",
                                edge_type=HCIREdgeType.BEFORE,
                                sources=[a["id"]],
                                targets=[b["id"]],
                                properties={"gap_s": max(0.0, b["start_s"] - a["end_s"])},
                                provenance=prov,
                            ),
                        )
                    )

        active_event_set = set(promoted_events)
        for sp_id, spec in speech_links:
            parent_id = spec.get("speech_parent_id")
            if isinstance(parent_id, str) and parent_id in active_event_set:
                ops.append(
                    TransactionOperation(
                        op=TransactionOp.ADD_EDGE,
                        edge=HCIREdge(
                            id=f"e_ac_sdur_{uuid.uuid4().hex[:10]}",
                            edge_type=HCIREdgeType.DURING,
                            sources=[sp_id],
                            targets=[parent_id],
                            properties={"overlap_ratio": float(spec.get("overlap_ratio", 1.0))},
                            provenance=prov,
                        ),
                    )
                )
                ops.append(
                    TransactionOperation(
                        op=TransactionOp.ADD_EDGE,
                        edge=HCIREdge(
                            id=f"e_ac_spart_{uuid.uuid4().hex[:10]}",
                            edge_type=HCIREdgeType.PART_OF,
                            sources=[sp_id],
                            targets=[parent_id],
                            properties={
                                "relation": "speech_on",
                                "local_offset_s": float(spec.get("local_offset_s", 0.0)),
                            },
                            provenance=prov,
                        ),
                    )
                )

        return AudioPromotionResult(
            promoted_event_ids=promoted_events,
            promoted_speech_event_ids=promoted_speech,
            rejected_hypothesis_ids=rejected_hyps,
            operations=ops,
        )

    def commit_promotions(
        self,
        workspace: Any,
        *,
        tenant_id: str,
        scene_id: str = "default",
        min_confidence: float = 0.55,
    ) -> AudioPromotionResult:
        res = self.promote_hypotheses(
            workspace.graph,
            tenant_id=tenant_id,
            scene_id=scene_id,
            min_confidence=min_confidence,
        )
        if res.operations:
            workspace.commit_operations(
                res.operations,
                author="audio_hypothesis_committer",
                tenant_id=tenant_id,
            )
        return res


__all__ = ["AudioHypothesisCommitter", "AudioPromotionResult"]
