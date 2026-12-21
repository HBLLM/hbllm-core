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
        # Prediction tracking: concept_id → bounded recent outcomes (max 20)
        self._prediction_history: dict[str, list[bool]] = {}
        # Deduplication tracking: concept_id → bounded recent event IDs (max 64)
        self._seen_prediction_events: dict[str, list[str]] = {}
        self._max_tracked_concepts: int = 4096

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

        # Only count verified in-graph members; fail closed if caller supplied invalid/foreign IDs (R21).
        valid_member_ids = [
            mid for mid in dict.fromkeys(member_ids) if self._graph.get_node(mid) is not None
        ]
        if member_ids and not valid_member_ids:
            logger.warning(
                "GroundedConceptRegistry: rejecting concept '%s' — no valid in-graph members",
                name,
            )
            return ""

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
        """Record a deduplicated, commit-gated prediction outcome with bounded window (R21)."""
        concept = self.get_concept(concept_id)
        if concept is None:
            return

        seen_events = self._seen_prediction_events.get(concept_id, [])
        clean_eid = str(event_id or "").strip()
        if clean_eid and clean_eid in seen_events:
            # Duplicate event replay must never inflate prediction_count!
            return

        prior = self._prediction_history.get(concept_id, [])
        candidate_hist = [*prior, bool(correct)][-20:]

        updates: dict[str, float | int] = {"prediction_count": concept.prediction_count + 1}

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
        if clean_eid:
            self._seen_prediction_events[concept_id] = [*seen_events, clean_eid][-64:]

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
