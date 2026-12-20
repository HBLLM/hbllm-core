"""
Contradiction Operator — LLM-free graph-based contradiction detection.

The existing ``ContradictionDetector`` depends on an LLM for semantic
comparison.  This operator provides an LLM-free alternative that
detects contradictions structurally from HCIR edges and belief confidence.

Detection strategies (all LLM-free):
    1. **Edge-based**: CONTRADICTS edges already in the graph.
    2. **Confidence inversion**: Two beliefs about the same topic with
       inverted confidence (one high, one low).
    3. **Negation pattern**: Belief claims containing explicit negation
       of another belief's claim.
    4. **Prediction failure**: PredictionErrorNodes with high magnitude.

Independence Level: L1 (no LLM)
"""

from __future__ import annotations

import logging
import time
from typing import Any

from hbllm.hcir.graph import (
    BeliefNode,
    ContradictionNode,
    HCIREdge,
    HCIREdgeType,
    HCIRNodeType,
    PredictionErrorNode,
)
from hbllm.hcir.reasoning.contradiction_utils import (
    _STOP_WORDS,
    MODAL_NEGATION_PAIRS,
    _clean_token,
    detect_structural_contradiction,
)
from hbllm.hcir.reasoning.operators.base import (
    CanonicalConclusionIdentity,
    CognitiveContext,
    CognitiveResult,
    ConclusionKind,
    EpistemicTruthValue,
    ProblemType,
    ProvenanceChain,
    ReasoningProblem,
    ResourceCost,
    ResultStatus,
    TypedConclusion,
)
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance

logger = logging.getLogger(__name__)

# Negation markers (backward-compatible alias)
_NEGATION_PAIRS = MODAL_NEGATION_PAIRS


class ContradictionOperator:
    """LLM-free contradiction detection over HCIR beliefs.

    Scans the frozen view for structural contradictions using
    edge analysis, negation patterns, and prediction errors.
    """

    @property
    def operator_id(self) -> str:
        return "contradiction"

    @property
    def operator_name(self) -> str:
        return "Graph-Based Contradiction Detector"

    @property
    def prerequisites(self) -> tuple[str, ...]:
        return ()

    def can_handle(
        self,
        problem: ReasoningProblem,
        context: CognitiveContext,
    ) -> float:
        type_scores: dict[ProblemType, float] = {
            ProblemType.CONTRADICTION: 0.95,
            ProblemType.EXPLANATION: 0.4,
            ProblemType.DIAGNOSIS: 0.5,
            ProblemType.CLASSIFICATION: 0.2,
        }
        base = type_scores.get(problem.problem_type, 0.1)

        view = context.graph_view
        n_beliefs = len(view.nodes_by_type(HCIRNodeType.BELIEF))
        if n_beliefs < 2:
            return 0.0

        return min(1.0, base + min(0.2, n_beliefs * 0.01))

    def estimated_cost(
        self,
        problem: ReasoningProblem,
        context: CognitiveContext,
    ) -> ResourceCost:
        n = context.graph_view.node_count
        return ResourceCost(
            wall_clock_ms=max(1.0, n * n * 0.01),
            nodes_read=n,
            edges_read=context.graph_view.edge_count,
        )

    def execute(
        self,
        problem: ReasoningProblem,
        context: CognitiveContext,
    ) -> CognitiveResult:
        """Detect contradictions in the frozen HCIR view."""
        start = time.time()
        view = context.graph_view

        contradictions: list[dict[str, Any]] = []

        # Strategy 1: Existing CONTRADICTS edges
        contradictions.extend(self._detect_edge_contradictions(view))

        # Strategy 2: Negation patterns in belief claims
        contradictions.extend(self._detect_negation_contradictions(view))

        # Strategy 3: High-magnitude prediction errors
        contradictions.extend(self._detect_prediction_failures(view))

        # Strategy 4: Physical deadlocks conflicting with goals
        contradictions.extend(self._detect_physical_deadlocks(view))

        if not contradictions:
            return CognitiveResult(
                status=ResultStatus.NO_RESULT,
                operator_id=self.operator_id,
                conclusions={"contradictions_found": 0},
                metadata={"reason": "No contradictions detected"},
                resource_cost=ResourceCost(
                    wall_clock_ms=(time.time() - start) * 1000,
                    nodes_read=view.node_count,
                    edges_read=view.edge_count,
                ),
            )

        # ── Build result ─────────────────────────────────────────────
        # Collect already-recorded contradictions & CONTRADICTS edges to prevent re-emission loops
        existing_descriptions = {
            getattr(n, "description", "").strip().lower()
            for n in view.nodes_by_type(HCIRNodeType.CONTRADICTION)
            if getattr(n, "description", "").strip()
        }
        existing_pairs: set[tuple[str, str]] = set()
        for nid in view.all_node_ids():
            for edge in view.edges_from(nid):
                if edge.edge_type == HCIREdgeType.CONTRADICTS:
                    for tgt in edge.targets:
                        existing_pairs.add((min(nid, tgt), max(nid, tgt)))

        contradictions.sort(
            key=lambda c: (-float(c.get("severity", 0.0)), str(c.get("description", "")))
        )

        proposed_ops: list[TransactionOperation] = []
        provenance_chains: list[ProvenanceChain] = []
        evidence_refs: list[str] = []
        typed_conclusions: list[TypedConclusion] = []

        for c in contradictions:
            desc_key = str(c["description"]).strip().lower()
            na, nb = c.get("node_a"), c.get("node_b")
            pair_key = (min(na, nb), max(na, nb)) if na and nb else None
            already_recorded = desc_key in existing_descriptions or (
                pair_key is not None
                and pair_key in existing_pairs
                and c.get("strategy") == "edge_contradiction"
            )

            tx_ops_for_c: list[TransactionOperation] = []
            if not already_recorded:
                cnode = ContradictionNode(
                    description=c["description"],
                    provenance=Provenance(
                        created_by=self.operator_id,
                        source_type="inferred",
                        reason=f"Detected via {c['strategy']}",
                    ),
                )
                cnode.uncertainty.confidence = c["severity"]
                add_cnode = TransactionOperation(
                    op=TransactionOp.ADD_NODE,
                    node_data=cnode.model_dump(),
                )
                proposed_ops.append(add_cnode)
                tx_ops_for_c.append(add_cnode)
                existing_descriptions.add(desc_key)

            if na and nb and pair_key is not None and pair_key not in existing_pairs:
                edge = HCIREdge(
                    edge_type=HCIREdgeType.CONTRADICTS,
                    sources=[na],
                    targets=[nb],
                    weight=c["severity"],
                    provenance=Provenance(
                        created_by=self.operator_id,
                        source_type="inferred",
                    ),
                )
                add_edge = TransactionOperation(
                    op=TransactionOp.ADD_EDGE,
                    edge_data=edge.model_dump(),
                )
                proposed_ops.append(add_edge)
                tx_ops_for_c.append(add_edge)
                existing_pairs.add(pair_key)

            if na and nb:
                evidence_refs.extend([na, nb])

            typed_conclusions.append(
                TypedConclusion(
                    identity=CanonicalConclusionIdentity(
                        subject=str(na or "graph"),
                        predicate="contradicts",
                        object_value=str(nb or c["description"][:80]),
                        polarity=True,
                        modality="contradiction",
                        authority="verified",
                    ),
                    truth_value=EpistemicTruthValue.CONFLICTED,
                    kind=ConclusionKind.CONFLICT_RECORD,
                    confidence=float(c["severity"]),
                    evidence_ids=tuple(r for r in (na, nb) if r),
                    operator_id=self.operator_id,
                    proposed_transitions=tuple(tx_ops_for_c),
                )
            )

            provenance_chains.append(
                ProvenanceChain(
                    conclusion=c["description"],
                    evidence_node_ids=[na or "", nb or ""],
                    operator_id=self.operator_id,
                    reasoning_steps=[f"Strategy: {c['strategy']}"],
                    confidence=c["severity"],
                )
            )

        evidence_refs = list(dict.fromkeys(r for r in evidence_refs if r))
        elapsed_ms = (time.time() - start) * 1000

        return CognitiveResult(
            status=ResultStatus.SUCCESS,
            status_detail="conflicted",
            conclusions={
                "contradictions_found": len(contradictions),
                "new_proposals": len(proposed_ops),
                "contradictions": [
                    {"description": c["description"], "severity": c["severity"]}
                    for c in contradictions
                ],
            },
            typed_conclusions=typed_conclusions,
            conflicts=contradictions,
            confidence=max(c["severity"] for c in contradictions),
            evidence_refs=evidence_refs,
            proposed_transitions=proposed_ops,
            provenance_chains=provenance_chains,
            operator_id=self.operator_id,
            resource_cost=ResourceCost(
                wall_clock_ms=elapsed_ms,
                nodes_read=view.node_count,
                edges_read=view.edge_count,
            ),
        )

    # ── Detection Strategies ─────────────────────────────────────────

    @staticmethod
    def _detect_edge_contradictions(view: Any) -> list[dict[str, Any]]:
        """Find existing CONTRADICTS edges in the view."""
        results: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()

        for node_id in sorted(view.all_node_ids()):
            for edge in sorted(view.edges_from(node_id), key=lambda e: e.id):
                if edge.edge_type == HCIREdgeType.CONTRADICTS:
                    for target in sorted(edge.targets):
                        pair = (min(node_id, target), max(node_id, target))
                        if pair not in seen:
                            seen.add(pair)
                            node_a = view.get_node(node_id)
                            node_b = view.get_node(target)
                            desc_a = getattr(node_a, "claim", node_id) if node_a else node_id
                            desc_b = getattr(node_b, "claim", target) if node_b else target
                            results.append(
                                {
                                    "description": f"Edge contradiction: '{desc_a}' vs '{desc_b}'",
                                    "severity": edge.weight,
                                    "strategy": "edge_contradiction",
                                    "node_a": node_id,
                                    "node_b": target,
                                }
                            )
        return results

    @staticmethod
    def _detect_negation_contradictions(view: Any) -> list[dict[str, Any]]:
        """Detect belief pairs with negation/antonym patterns via inverted token index."""
        beliefs: list[tuple[str, str]] = []  # (node_id, claim_lower)
        for node in view.nodes_by_type(HCIRNodeType.BELIEF):
            if isinstance(node, BeliefNode) and node.claim.strip():
                beliefs.append((node.id, node.claim.strip().lower()))

        if len(beliefs) < 2:
            return []

        # Build token inverted index so O(B^2) scans collapse to rare-token candidate pairs.
        inv_index: dict[str, list[int]] = {}
        claim_tokens: list[list[str]] = []
        concise_indices: list[int] = []
        low_content_indices: list[int] = []

        for idx, (_, claim) in enumerate(beliefs):
            words = [_clean_token(w) for w in claim.split() if _clean_token(w)]
            non_stop = list(dict.fromkeys(w for w in words if w not in _STOP_WORDS))
            tokens = non_stop if non_stop else list(dict.fromkeys(words))
            claim_tokens.append(tokens)
            for tok in tokens:
                inv_index.setdefault(tok, []).append(idx)
            if len(words) <= 2:
                concise_indices.append(idx)
            if len(non_stop) <= 1:
                low_content_indices.append(idx)

        candidate_pairs: set[tuple[int, int]] = set()
        for idx, tokens in enumerate(claim_tokens):
            if not tokens:
                continue
            # Pigeonhole principle for Strategy 1 & 2: at most one content token can differ,
            # so any contradicting claim must appear in the buckets of the 2 rarest tokens.
            sorted_toks = sorted(tokens, key=lambda t: len(inv_index.get(t, ())))
            for tok in sorted_toks[:2]:
                for other_idx in inv_index.get(tok, ()):
                    if other_idx != idx:
                        pair_idx = (idx, other_idx) if idx < other_idx else (other_idx, idx)
                        candidate_pairs.add(pair_idx)

        # Preserve Strategy 3 direct polarity check among concise phrases and low-content claims.
        for group in (concise_indices, low_content_indices):
            if len(group) > 250:
                continue
            for pos_i, i in enumerate(group):
                for j in group[pos_i + 1 :]:
                    candidate_pairs.add((i, j) if i < j else (j, i))

        results: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for i, j in sorted(candidate_pairs):
            id_a, claim_a = beliefs[i]
            id_b, claim_b = beliefs[j]
            pair = (min(id_a, id_b), max(id_a, id_b))
            if pair in seen:
                continue
            is_conflict, _explanation, conf = detect_structural_contradiction(claim_a, claim_b)
            if is_conflict:
                seen.add(pair)
                results.append(
                    {
                        "description": f"Negation contradiction: '{claim_a}' vs '{claim_b}'",
                        "severity": conf,
                        "strategy": "negation_pattern",
                        "node_a": id_a,
                        "node_b": id_b,
                    }
                )

        return results

    @staticmethod
    def _detect_prediction_failures(view: Any) -> list[dict[str, Any]]:
        """Detect high-magnitude prediction errors as implicit contradictions."""
        results: list[dict[str, Any]] = []

        for node in view.nodes_by_type(HCIRNodeType.PREDICTION_ERROR):
            if isinstance(node, PredictionErrorNode):
                if node.error_magnitude > 0.5:
                    results.append(
                        {
                            "description": (
                                f"Prediction failure: expected={node.predicted_value}, "
                                f"observed={node.observed_value}, "
                                f"magnitude={node.error_magnitude:.2f}"
                            ),
                            "severity": min(1.0, node.error_magnitude),
                            "strategy": "prediction_failure",
                            "node_a": node.prediction_id,
                            "node_b": node.id,
                        }
                    )

        return results

    @staticmethod
    def _detect_physical_deadlocks(view: Any) -> list[dict[str, Any]]:
        """Detect physical deadlocks (e.g. trapped movable entities) conflicting with goals."""
        results: list[dict[str, Any]] = []
        goals = [
            node
            for node in view.nodes_by_type(HCIRNodeType.GOAL)
            if getattr(node, "resolved", False) is False
        ]
        if not goals:
            return results

        for node_id in view.all_node_ids():
            node = view.get_node(node_id)
            if not node:
                continue

            is_deadlocked = False
            deadlock_desc = ""

            if node.node_type == HCIRNodeType.PREDICTION:
                props = getattr(node, "properties", {}) or {}
                predicted_state = props.get("predicted_state") or {}
                spatial_outcome = (
                    predicted_state.get("spatial_outcome")
                    if isinstance(predicted_state, dict)
                    else {}
                )
                if spatial_outcome and spatial_outcome.get("deadlock"):
                    is_deadlocked = True
                    entities = spatial_outcome.get("deadlocked_entities", [])
                    deadlock_desc = f"Prediction {node_id} results in fatal physical deadlock for entities {entities}"
                elif "deadlock': True" in str(getattr(node, "predicted_outcome", "")):
                    is_deadlocked = True
                    deadlock_desc = (
                        f"Prediction {node_id} predicted outcome contains fatal deadlock"
                    )

            elif node.node_type == HCIRNodeType.PHYSICAL_ENTITY:
                props = getattr(node, "properties", {}) or {}
                if getattr(node, "status", "") == "deadlocked" or props.get("deadlock") is True:
                    is_deadlocked = True
                    deadlock_desc = f"Physical entity {getattr(node, 'entity_name', node_id)} is trapped in corner deadlock"

            if is_deadlocked:
                for g in goals:
                    results.append(
                        {
                            "description": (
                                f"Physical deadlock contradiction: '{deadlock_desc}' violates goal '{getattr(g, 'description', g.id)}'"
                            ),
                            "severity": 1.0,
                            "strategy": "physical_deadlock",
                            "node_a": g.id,
                            "node_b": node_id,
                        }
                    )

        return results
