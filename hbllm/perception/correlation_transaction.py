"""Correlation Transaction — commits cross-modal associations to HCIR.

Takes CorrelationCandidate from the CorrelationEngine and creates
CORRELATES_WITH hyperedges between observation nodes in the cognitive graph.

CORRELATES_WITH semantics:
    - Temporal/spatial association ONLY
    - NOT causal ("the person made the footsteps")
    - NOT identity ("this is the same thing")
    - Edge metadata carries: confidence, temporal_overlap, spatial_overlap, created_by

The observations remain independent nodes. The edge says:
    "These observations are statistically aligned."

That's an important distinction. The epistemic layer later decides
whether the correlation implies causation, identity, or coincidence.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from hbllm.hcir.graph import CognitiveGraph, HCIREdge, HCIREdgeType, ObservationNode
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.perception.correlation_engine import CorrelationCandidate

logger = logging.getLogger(__name__)


class CorrelationTransaction:
    """Commits cross-modal correlation candidates through governed HCIR transactions.

    Creates CORRELATES_WITH edges ONLY between existing observation nodes within
    the same tenant scope, deduplicating duplicate candidate pairs.
    """

    def __init__(
        self,
        graph: CognitiveGraph | None = None,
        *,
        workspace: HCIRWorkspaceState | None = None,
    ) -> None:
        if workspace is not None:
            self._workspace = workspace
            self._graph = workspace.graph
        elif graph is not None:
            self._graph = graph
            self._workspace = HCIRWorkspaceState(graph=graph)
        else:
            self._workspace = HCIRWorkspaceState()
            self._graph = self._workspace.graph

    def _existing_correlation_edge(self, source_id: str, target_id: str) -> HCIREdge | None:
        pair = {source_id, target_id}
        for edge in self._graph.edges_from(source_id) + self._graph.edges_to(source_id):
            if edge.edge_type != HCIREdgeType.CORRELATES_WITH:
                continue
            endpoints = set(edge.sources) | set(edge.targets)
            if pair.issubset(endpoints):
                return edge
        return None

    def _build_operation(
        self,
        candidate: CorrelationCandidate,
        pending_pairs: set[frozenset[str]],
    ) -> tuple[TransactionOperation, HCIREdge] | None:
        src_id = candidate.source_observation_id
        tgt_id = candidate.target_observation_id
        if src_id == tgt_id:
            return None

        source_node = self._graph.get_node(src_id)
        target_node = self._graph.get_node(tgt_id)
        if source_node is None or target_node is None:
            logger.debug("Skipping correlation: node(s) not found (%s, %s)", src_id, tgt_id)
            return None

        if not isinstance(source_node, ObservationNode) or not isinstance(
            target_node, ObservationNode
        ):
            logger.warning(
                "Rejecting correlation between non-observation nodes: %s (%s) -> %s (%s)",
                src_id,
                getattr(source_node, "node_type", ""),
                tgt_id,
                getattr(target_node, "node_type", ""),
            )
            return None

        src_tenant = source_node.scope.tenant_id if source_node.scope is not None else None
        tgt_tenant = target_node.scope.tenant_id if target_node.scope is not None else None
        if src_tenant != tgt_tenant:
            logger.warning(
                "Rejecting cross-tenant correlation: %s (%s) vs %s (%s)",
                src_id,
                src_tenant,
                tgt_id,
                tgt_tenant,
            )
            return None

        pair_key = frozenset((src_id, tgt_id))
        if pair_key in pending_pairs or self._existing_correlation_edge(src_id, tgt_id) is not None:
            return None
        pending_pairs.add(pair_key)

        properties: dict[str, Any] = {
            "confidence": candidate.score,
            "temporal_overlap": candidate.temporal_overlap,
            "delta_time_ms": candidate.delta_time_ms,
            "source_modality": candidate.source_modality,
            "target_modality": candidate.target_modality,
            "created_by": "correlation_engine",
            "created_at": time.time(),
        }
        if src_tenant is not None:
            properties["tenant_id"] = src_tenant
        if candidate.spatial_overlap is not None:
            properties["spatial_overlap"] = candidate.spatial_overlap

        edge = HCIREdge(
            edge_type=HCIREdgeType.CORRELATES_WITH,
            sources=[src_id],
            targets=[tgt_id],
            properties=properties,
        )
        op = TransactionOperation(
            op=TransactionOp.ADD_EDGE,
            edge_id=edge.id,
            edge_data=edge.model_dump(),
        )
        return op, edge

    def commit_correlation(
        self,
        candidate: CorrelationCandidate,
    ) -> HCIREdge | None:
        """Commit a single correlation candidate via TransactionManager."""
        built = self._build_operation(candidate, set())
        if built is None:
            return None
        op, edge = built
        source_node = self._graph.get_node(candidate.source_observation_id)
        tenant_id = (
            source_node.scope.tenant_id
            if source_node is not None and source_node.scope is not None
            else None
        )
        tx = self._workspace.commit_operations(
            [op],
            author="correlation_engine",
            metadata={"correlation_commit": "single"},
            tenant_id=tenant_id,
        )
        if not tx.is_committed:
            logger.warning("Correlation transaction rejected: %s", tx.rejection_reason)
            return None
        return self._graph.get_edge(edge.id) or edge

    def commit_batch(
        self,
        candidates: list[CorrelationCandidate],
        min_score: float = 0.3,
    ) -> list[HCIREdge]:
        """Commit eligible correlation candidates in a single atomic transaction."""
        pending_pairs: set[frozenset[str]] = set()
        ops: list[TransactionOperation] = []
        edges: list[HCIREdge] = []
        for candidate in candidates:
            if candidate.score < min_score:
                continue
            built = self._build_operation(candidate, pending_pairs)
            if built is not None:
                op, edge = built
                ops.append(op)
                edges.append(edge)
        if not ops:
            return []

        first_node = self._graph.get_node(edges[0].sources[0])
        tenant_id = (
            first_node.scope.tenant_id
            if first_node is not None and first_node.scope is not None
            else None
        )
        tx = self._workspace.commit_operations(
            ops,
            author="correlation_engine",
            metadata={"correlation_commit": "batch", "count": len(ops)},
            tenant_id=tenant_id,
        )
        if not tx.is_committed:
            logger.warning("Correlation batch transaction rolled back: %s", tx.rejection_reason)
            return []
        return [self._graph.get_edge(e.id) or e for e in edges]
