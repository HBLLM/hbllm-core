"""Grounded Concept Registry — HCIR-native concept management for A15.

Each concept is a GroundedConceptNode in the graph with:
- EXEMPLAR_OF edges during hypothesis (candidate phase)
- INSTANCE_OF edges after predictive utility validation

Concept confidence is derived from recent predictive performance —
NOT time decay or instance count.

Low-confidence concepts emit ConceptDegradationSignal
rather than being immediately deleted.
"""

from __future__ import annotations

import hashlib
import logging
from typing import Any

from hbllm.hcir.graph import (
    CognitiveGraph,
    GroundedConceptNode,
    HCIREdge,
    HCIREdgeType,
    HCIRNodeType,
)
from hbllm.hcir.transactions import TransactionOp, TransactionOperation

logger = logging.getLogger(__name__)


class GroundedConceptRegistry:
    """HCIR-native registry of grounded concepts.

    Usage::

        registry = GroundedConceptRegistry(graph, workspace=workspace)
        concept_id = registry.register(
            concept_name="C-00417",
            feature_prototype={...},
            member_ids=["e1", "e2", "e3"],
            ...
        )

        registry.update_confidence(concept_id, prediction_success=True)
    """

    def __init__(self, graph: CognitiveGraph | Any, workspace: Any | None = None) -> None:
        if hasattr(graph, "commit_operations") and hasattr(graph, "graph"):
            self._workspace = graph
            self._graph = graph.graph
        else:
            self._graph = graph
            if workspace is None:
                from hbllm.hcir.workspace import HCIRWorkspaceState

                workspace = HCIRWorkspaceState(graph=graph)
            self._workspace = workspace
        self._concept_counter = 0
        # Bounded in-memory mirrors hydrated from committed GroundedConceptNode.properties (R21).
        self._prediction_history: dict[str, list[bool]] = {}
        self._seen_prediction_events: dict[str, list[str]] = {}
        self._max_tracked_concepts: int = 4096
        self._replay_horizon: int = 1024
        self._history_window: int = 20

    @staticmethod
    def _event_digest(event_id: str) -> str:
        return hashlib.sha256(event_id.encode("utf-8")).hexdigest()[:16]

    def _workspace_tenant_id(self) -> str:
        ws_tid = getattr(self._workspace, "tenant_id", None)
        if ws_tid:
            return str(ws_tid)
        ws_scope = getattr(self._workspace, "scope", None)
        sc_tid = getattr(ws_scope, "tenant_id", None) if ws_scope is not None else None
        return str(sc_tid or "default")

    def register(
        self,
        feature_prototype: dict[str, Any],
        member_ids: list[str],
        behavioral_regularities: list[str] | None = None,
        causal_rule_ids: list[str] | None = None,
        domain: str = "",
        formation_source: str = "",
        formation_score: dict[str, float] | None = None,
        utility_delta: float = 0.0,
        concept_name: str = "",
    ) -> str:
        """Register a validated grounded concept in HCIR.

        Creates INSTANCE_OF edges (validated membership, not EXEMPLAR_OF).

        Returns:
            The ID of the created GroundedConceptNode.
        """
        self._concept_counter += 1
        name = concept_name or f"C-{self._concept_counter:05d}"

        # R21: Fail closed on ANY missing or cross-tenant member ID (reject partial invalid lists).
        dedup_member_ids = list(dict.fromkeys(member_ids))
        eff_tenant = self._workspace_tenant_id()
        valid_member_ids: list[str] = []
        for mid in dedup_member_ids:
            mnode = self._graph.get_node(mid)
            if mnode is None:
                logger.warning(
                    "GroundedConceptRegistry: rejecting concept '%s' — missing member '%s'",
                    name,
                    mid,
                )
                return ""
            m_scope = getattr(mnode, "scope", None)
            m_tenant = getattr(m_scope, "tenant_id", None) if m_scope is not None else None
            if m_tenant is not None and str(m_tenant) != eff_tenant:
                logger.warning(
                    "GroundedConceptRegistry: rejecting concept '%s' — cross-tenant member '%s' (%s != %s)",
                    name,
                    mid,
                    m_tenant,
                    eff_tenant,
                )
                return ""
            valid_member_ids.append(mid)

        concept = GroundedConceptNode(
            concept_name=name,
            feature_prototype=feature_prototype,
            behavioral_regularities=behavioral_regularities or [],
            causal_rule_ids=causal_rule_ids or [],
            prediction_accuracy=0.5,
            confidence=0.5 + min(utility_delta, 0.3),  # Initial from utility
            formation_score=formation_score or {},
            exemplar_count=len(valid_member_ids),
            domain=domain,
            formation_source=formation_source,
            utility_delta=utility_delta,
            tags=["grounded_concept", domain, formation_source],
            properties={
                "prediction_history": [],
                "seen_event_digests": [],
                "replay_horizon": self._replay_horizon,
                "phase": "validated" if valid_member_ids else "candidate",
            },
        )
        ops: list[TransactionOperation] = [
            TransactionOperation(
                op=TransactionOp.INSERT_NODE,
                node_id=concept.id,
                node_data=concept.model_dump(),
            )
        ]
        for member_id in valid_member_ids:
            edge = HCIREdge(
                edge_type=HCIREdgeType.INSTANCE_OF,
                sources=[member_id],
                targets=[concept.id],
            )
            ops.append(
                TransactionOperation(
                    op=TransactionOp.ADD_EDGE,
                    edge_id=edge.id,
                    edge_data=edge.model_dump(),
                )
            )
        tx = self._workspace.commit_operations(ops, author="grounded_concept_registry")
        # R21 / AGKI-017: FAIL CLOSED on None, missing is_committed, or False!
        if tx is None or getattr(tx, "is_committed", None) is not True:
            logger.warning(
                "GroundedConceptRegistry: rejected concept %s (%s) — missing/false commit ack",
                concept.id,
                name,
            )
            return ""

        if len(self._prediction_history) >= self._max_tracked_concepts:
            oldest = next(iter(self._prediction_history))
            self._prediction_history.pop(oldest, None)
            self._seen_prediction_events.pop(oldest, None)
        self._prediction_history[concept.id] = []
        self._seen_prediction_events[concept.id] = []

        logger.debug(
            "GroundedConceptRegistry: registered concept %s (%s, %d members, Δ=%.3f)",
            concept.id,
            name,
            len(valid_member_ids),
            utility_delta,
        )

        return concept.id

    def get_concept(self, concept_id: str) -> GroundedConceptNode | None:
        """Retrieve a concept by ID."""
        node = self._graph.get_node(concept_id)
        if isinstance(node, GroundedConceptNode):
            return node
        return None

    def record_prediction(
        self,
        concept_id: str,
        correct: bool,
        *,
        event_id: str = "",
    ) -> None:
        """Record a durably deduplicated, commit-gated prediction outcome (R21)."""
        concept = self.get_concept(concept_id)
        if concept is None:
            return

        props = dict(concept.properties) if isinstance(concept.properties, dict) else {}
        durable_hist_raw = props.get("prediction_history")
        prior: list[bool] = (
            [bool(x) for x in durable_hist_raw]
            if isinstance(durable_hist_raw, list)
            else list(self._prediction_history.get(concept_id, []))
        )
        durable_seen_raw = props.get("seen_event_digests")
        seen_digests: list[str] = (
            [str(x) for x in durable_seen_raw]
            if isinstance(durable_seen_raw, list)
            else list(self._seen_prediction_events.get(concept_id, []))
        )
        clean_eid = str(event_id or "").strip()
        eid_digest = self._event_digest(clean_eid) if clean_eid else ""
        if eid_digest and eid_digest in seen_digests:
            # Durable duplicate event replay must never inflate prediction_count!
            return

        candidate_hist = [*prior, bool(correct)][-self._history_window :]
        new_seen = (
            [*seen_digests, eid_digest][-self._replay_horizon :] if eid_digest else seen_digests
        )
        new_props = {
            **props,
            "prediction_history": candidate_hist,
            "seen_event_digests": new_seen,
            "replay_horizon": self._replay_horizon,
        }

        updates: dict[str, Any] = {
            "prediction_count": concept.prediction_count + 1,
            "properties": new_props,
        }

        # Update prediction accuracy (exponential moving average)
        alpha = 0.15
        outcome = 1.0 if correct else 0.0
        updates["prediction_accuracy"] = concept.prediction_accuracy * (1 - alpha) + outcome * alpha

        # Update confidence from bounded recent prediction window
        if len(candidate_hist) >= 3:
            updates["confidence"] = sum(candidate_hist) / len(candidate_hist)
        updated = concept.model_copy(deep=True, update=updates)

        tx = self._workspace.commit_operations(
            [
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=updated.id,
                    node_data=updated.model_dump(),
                )
            ],
            author="grounded_concept_registry",
        )
        # R21 / AGKI-020: FAIL CLOSED on None, missing is_committed, or False!
        if tx is None or getattr(tx, "is_committed", None) is not True:
            return
        if (
            concept_id not in self._prediction_history
            and len(self._prediction_history) >= self._max_tracked_concepts
        ):
            oldest = next(iter(self._prediction_history))
            self._prediction_history.pop(oldest, None)
            self._seen_prediction_events.pop(oldest, None)
        self._prediction_history[concept_id] = candidate_hist
        self._seen_prediction_events[concept_id] = new_seen

    def concept_members(self, concept_id: str) -> list[str]:
        """Get all entity IDs that are INSTANCE_OF this concept."""
        members: list[str] = []
        for edge in self._graph.edges_to(concept_id):
            if edge.edge_type == HCIREdgeType.INSTANCE_OF:
                members.extend(edge.sources)
        return members

    def entity_concepts(self, entity_id: str) -> list[str]:
        """Get all concept IDs that this entity is INSTANCE_OF."""
        concepts: list[str] = []
        for edge in self._graph.edges_from(entity_id):
            if edge.edge_type == HCIREdgeType.INSTANCE_OF:
                concepts.extend(edge.targets)
        return concepts

    def all_concepts(self) -> list[GroundedConceptNode]:
        """Return all grounded concepts."""
        return [
            node
            for node in self._graph.nodes_by_type(HCIRNodeType.GROUNDED_CONCEPT)
            if isinstance(node, GroundedConceptNode)
        ]

    @property
    def total_concepts(self) -> int:
        return len(list(self._graph.nodes_by_type(HCIRNodeType.GROUNDED_CONCEPT)))
