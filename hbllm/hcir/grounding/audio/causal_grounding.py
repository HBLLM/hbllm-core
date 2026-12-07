"""Causal Cross-Modal Acoustic Grounding via Independent Physical Evidence.

Distinguishes acoustically indistinguishable signals (e.g. a physical impact vs. an
isolated synthetic pulse) strictly from independent synchronized visual/tactile/IMU
evidence rather than acoustic shape shortcuts, and emits ``HCIREdgeType.CAUSES`` links
only when independent physical evidence corroborates the event.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from hbllm.hcir.graph import CognitiveGraph, HCIREdge
from hbllm.hcir.grounding.audio.projector import (
    SymbolicAudioProjector,
    _extract_placement,
    _resolve_base_sound,
)
from hbllm.hcir.nodes import (
    AcousticConceptNode,
    EventNode,
    HCIREdgeType,
    NodeLifecycle,
    PhysicalEntityNode,
    VisualObservationNode,
)
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope

_PHYSICAL_SENSORY_KINDS: frozenset[str] = frozenset(
    {"sensory_spike", "sensory_step", "sensory_contact_patch"}
)


@dataclass(frozen=True)
class CausalGroundingAssessment:
    """Per-event causal cross-modal grounding assessment."""

    event_id: str
    grounding_status: str
    grounding_uncertainty: float
    causal_confidence: float
    supporting_physical_ids: tuple[str, ...]
    grounded_concept_id: str | None
    physical_cause_category: str | None


@dataclass(frozen=True)
class CausalGroundingResult:
    """Pure transactional output of ``CausalCrossModalGrounder.ground_scene``."""

    scene_id: str
    assessments: list[CausalGroundingAssessment]
    predicted_semantic_labels: dict[str, str]
    operations: list[TransactionOperation]


def _collect_physical_evidence_candidates(
    graph: CognitiveGraph,
    *,
    tenant_id: str,
    scene_id: str,
) -> list[tuple[str, float, str]]:
    """Return ``[(node_id, timestamp_s, category)]`` for independent physical shock/contact cues."""
    out: list[tuple[str, float, str]] = []
    touching_entities: set[str] = set()
    for edge in graph.edges.values():
        if edge.edge_type == HCIREdgeType.TOUCHING:
            touching_entities.update(edge.sources)
            touching_entities.update(edge.targets)

    for node in graph.all_nodes():
        if node.scope.tenant_id != tenant_id:
            continue
        if node.lifecycle in (NodeLifecycle.FORGOTTEN, NodeLifecycle.ARCHIVED):
            continue

        if isinstance(node, EventNode):
            n_scene = node.event_data.get("scene_id") or node.properties.get("scene_id")
            if n_scene is not None and str(n_scene) != scene_id:
                continue
            if n_scene is None and scene_id != "default":
                continue
            if node.event_kind in _PHYSICAL_SENSORY_KINDS:
                channel = str(node.event_data.get("channel") or node.event_kind)
                out.append((node.id, float(node.event_timestamp), f"sensory:{channel}"))
        elif isinstance(node, VisualObservationNode):
            n_scene = node.raw_payload.get("scene_id") or node.properties.get("scene_id")
            if n_scene is not None and str(n_scene) != scene_id:
                continue
            if n_scene is None and scene_id != "default":
                continue
            has_contact = bool(
                node.properties.get("contact_detected")
                or node.properties.get("collision")
                or node.raw_payload.get("collision")
            )
            if has_contact:
                t = float(
                    node.properties.get(
                        "event_time_s",
                        node.temporal_span.get("event_time_s", 0.0),
                    )
                )
                out.append((node.id, t, "visual_collision"))
        elif isinstance(node, PhysicalEntityNode):
            n_scene = node.properties.get("scene_id")
            if n_scene is not None and str(n_scene) != scene_id:
                continue
            if n_scene is None and scene_id != "default":
                continue
            has_contact = bool(
                node.properties.get("contact_detected")
                or node.properties.get("collision")
                or node.id in touching_entities
            )
            if has_contact:
                t = float(node.properties.get("event_time_s", 0.0))
                out.append((node.id, t, "visual_entity_contact"))
    return out


class CausalCrossModalGrounder:
    """Elevates synchronized independent physical evidence into causal HCIR grounding."""

    def __init__(
        self, *, max_causal_lag_s: float = 0.20, min_causal_confidence: float = 0.40
    ) -> None:
        self._max_causal_lag_s = max(0.01, float(max_causal_lag_s))
        self._min_conf = max(0.0, min(1.0, float(min_causal_confidence)))

    def ground_scene(
        self,
        graph: CognitiveGraph,
        *,
        tenant_id: str,
        scene_id: str = "default",
    ) -> CausalGroundingResult:
        """Evaluate acoustic events against independent physical cues without direct mutation."""
        if not tenant_id:
            raise ValueError("tenant_id must be non-empty")

        projector = SymbolicAudioProjector()
        active_map = projector._collect_active_scene_events(
            graph, tenant_id=tenant_id, scene_id=scene_id
        )
        audio_events = [
            ev
            for ev in sorted(active_map.values(), key=lambda n: (_extract_placement(n)[0], n.id))
            if ev.event_kind != "acoustic_speech"
        ]
        physical_cues = _collect_physical_evidence_candidates(
            graph, tenant_id=tenant_id, scene_id=scene_id
        )

        scope = Scope(tenant_id=tenant_id)
        prov = Provenance(
            created_by="causal_cross_modal_grounder",
            source_node="causal_cross_modal_grounder",
        )
        ops: list[TransactionOperation] = []
        concept_edge_ops: list[TransactionOperation] = []
        assessments: list[CausalGroundingAssessment] = []
        predicted_labels: dict[str, str] = {}
        emitted_concepts: dict[str, AcousticConceptNode] = {}

        for ev in audio_events:
            t_aud = float(_extract_placement(ev)[0])
            matched_phys: list[tuple[str, float, str]] = []
            for phys_id, t_phys, category in physical_cues:
                dt = abs(t_phys - t_aud)
                if dt <= self._max_causal_lag_s:
                    # Slight temporal precedence bonus when physical onset occurs <= audio onset + 40ms.
                    prec_bonus = 1.0 if t_phys <= t_aud + 0.04 else 0.75
                    conf = max(
                        0.0, min(1.0, (1.0 - dt / max(1e-4, self._max_causal_lag_s)) * prec_bonus)
                    )
                    if conf >= self._min_conf:
                        matched_phys.append((phys_id, conf, category))

            kind = ev.event_kind.removeprefix("acoustic_")
            if matched_phys:
                phys_ids = tuple(p[0] for p in matched_phys)
                categories = {p[2] for p in matched_phys}
                mean_conf = sum(p[1] for p in matched_phys) / float(len(matched_phys))
                grounding_unc = 1.0 / (1.0 + 0.85 * float(len(matched_phys)))

                has_visual = any(c.startswith("visual") for c in categories)
                has_sensory = any(c.startswith("sensory") for c in categories)
                cause_cat = "physical_impact" if (has_visual or has_sensory) else "physical_event"

                for phys_id, conf, category in matched_phys:
                    already = any(
                        e.edge_type == HCIREdgeType.CAUSES
                        and phys_id in e.sources
                        and ev.id in e.targets
                        for e in graph.edges_from(phys_id)
                    )
                    if not already:
                        ops.append(
                            TransactionOperation(
                                op=TransactionOp.ADD_EDGE,
                                edge=HCIREdge(
                                    id=f"e_caus_{uuid.uuid4().hex[:10]}",
                                    edge_type=HCIREdgeType.CAUSES,
                                    sources=[phys_id],
                                    targets=[ev.id],
                                    weight=conf,
                                    properties={
                                        "scene_id": scene_id,
                                        "cause_category": category,
                                    },
                                    provenance=prov,
                                ),
                            )
                        )

                concept_id = f"acoustic:grounded_{kind}_{cause_cat}"
                existing_node = graph.get_node(concept_id)
                sound_ast = _resolve_base_sound(graph, ev).to_dict()
                if concept_id in emitted_concepts:
                    cnode = emitted_concepts[concept_id]
                    merged_ev = list(dict.fromkeys([*cnode.grounding_evidence, *phys_ids]))
                    cnode = cnode.model_copy(
                        update={
                            "grounding_evidence": merged_ev,
                            "observation_count": cnode.observation_count + 1,
                        }
                    )
                elif isinstance(existing_node, AcousticConceptNode):
                    merged_ev = list(dict.fromkeys([*existing_node.grounding_evidence, *phys_ids]))
                    cnode = existing_node.model_copy(
                        update={
                            "grounding_evidence": merged_ev,
                            "observation_count": existing_node.observation_count + 1,
                            "semantic_label": existing_node.semantic_label or cause_cat,
                        }
                    )
                else:
                    cnode = AcousticConceptNode(
                        id=concept_id,
                        scope=scope,
                        provenance=prov,
                        lifecycle=NodeLifecycle.VALIDATED,
                        label=cause_cat,
                        domain="acoustic",
                        sound_type="physically_grounded",
                        observation_count=1,
                        grounding_evidence=list(phys_ids),
                        semantic_label=cause_cat,
                        properties={
                            "sound_ast": sound_ast,
                            "grounding_status": "physically_grounded",
                        },
                    )
                emitted_concepts[concept_id] = cnode
                concept_edge_ops.append(
                    TransactionOperation(
                        op=TransactionOp.ADD_EDGE,
                        edge=HCIREdge(
                            id=f"e_cg_{uuid.uuid4().hex[:10]}",
                            edge_type=HCIREdgeType.INSTANCE_OF,
                            sources=[ev.id],
                            targets=[concept_id],
                            weight=mean_conf,
                            provenance=prov,
                        ),
                    )
                )

                assessments.append(
                    CausalGroundingAssessment(
                        event_id=ev.id,
                        grounding_status="physically_grounded",
                        grounding_uncertainty=grounding_unc,
                        causal_confidence=mean_conf,
                        supporting_physical_ids=phys_ids,
                        grounded_concept_id=concept_id,
                        physical_cause_category=cause_cat,
                    )
                )
                predicted_labels[ev.id] = cause_cat
            else:
                # Zero independent physical evidence: emit NO CAUSES edges and keep semantic_label=None.
                assessments.append(
                    CausalGroundingAssessment(
                        event_id=ev.id,
                        grounding_status="ungrounded_acoustic_only",
                        grounding_uncertainty=1.0,
                        causal_confidence=0.0,
                        supporting_physical_ids=(),
                        grounded_concept_id=None,
                        physical_cause_category=None,
                    )
                )
                predicted_labels[ev.id] = "isolated_synthetic_pulse"

        # Commit concept node upserts BEFORE edges referencing them.
        for cnode in emitted_concepts.values():
            ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=cnode))
        ops.extend(concept_edge_ops)

        return CausalGroundingResult(
            scene_id=scene_id,
            assessments=assessments,
            predicted_semantic_labels=predicted_labels,
            operations=ops,
        )

    def commit_grounding(
        self,
        workspace: Any,
        *,
        tenant_id: str,
        scene_id: str = "default",
    ) -> CausalGroundingResult:
        """Evaluate causal cross-modal grounding and commit edges/concepts transactionally."""
        result = self.ground_scene(workspace.graph, tenant_id=tenant_id, scene_id=scene_id)
        if result.operations:
            workspace.commit_operations(
                result.operations,
                author="causal_cross_modal_grounder",
                tenant_id=tenant_id,
            )
        return result


def summarize_grounding_evidence(
    assessments: Sequence[CausalGroundingAssessment],
) -> dict[str, float]:
    if not assessments:
        return {"grounded_ratio": 0.0, "mean_grounding_uncertainty": 1.0}
    grounded = sum(1 for a in assessments if a.grounding_status == "physically_grounded")
    mean_unc = sum(a.grounding_uncertainty for a in assessments) / float(len(assessments))
    return {
        "grounded_ratio": float(grounded) / float(len(assessments)),
        "mean_grounding_uncertainty": mean_unc,
    }


__all__ = [
    "CausalCrossModalGrounder",
    "CausalGroundingAssessment",
    "CausalGroundingResult",
    "summarize_grounding_evidence",
]
