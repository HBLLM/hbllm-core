"""
Analogy Operator — Structure-Mapping Theory over HCIR.

Finds deterministic, role-preserving one-to-one structural correspondences
between a source domain and a target domain, checks dimensional compatibility
and counterexamples, and proposes unverified analogical transfers exclusively
as OBSERVED HypothesisNodes (never direct authoritative CAUSES edges).

Independence Level: L1 (no LLM execution)
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

from hbllm.hcir.graph import (
    HCIREdgeType,
    HypothesisNode,
    NodeLifecycle,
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
    sanitize_unit_float,
)
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance

logger = logging.getLogger(__name__)


@dataclass
class StructuralMapping:
    """A role-preserving bijection between source and target domain entities."""

    entity_map: dict[str, str]  # source_node_id -> target_node_id
    relation_map: dict[str, str]  # source_edge_type -> target_edge_type
    score: float = 0.0
    transferred_inferences: list[dict[str, Any]] = field(default_factory=list)


class AnalogyOperator:
    """Structure-mapping analogy over HCIR subgraphs."""

    @property
    def operator_id(self) -> str:
        return "analogy"

    @property
    def operator_name(self) -> str:
        return "Structure-Mapping Analogy Engine"

    @property
    def prerequisites(self) -> tuple[str, ...]:
        return ()

    def can_handle(
        self,
        problem: ReasoningProblem,
        context: CognitiveContext,
    ) -> float:
        type_scores: dict[ProblemType, float] = {
            ProblemType.ANALOGY: 0.95,
            ProblemType.EXPLANATION: 0.3,
            ProblemType.GENERALIZATION: 0.5,
            ProblemType.CLASSIFICATION: 0.3,
        }
        base = type_scores.get(problem.problem_type, 0.05)
        view = context.graph_view
        if view.edge_count < 2:
            return 0.0
        if problem.focus_node_ids:
            base += 0.2
        return min(1.0, base)

    def estimated_cost(
        self,
        problem: ReasoningProblem,
        context: CognitiveContext,
    ) -> ResourceCost:
        n = context.graph_view.node_count
        e = context.graph_view.edge_count
        return ResourceCost(
            wall_clock_ms=max(2.0, n * e * 0.01),
            nodes_read=n,
            edges_read=e,
        )

    def execute(
        self,
        problem: ReasoningProblem,
        context: CognitiveContext,
    ) -> CognitiveResult:
        """Find deterministic structural analogies and propose OBSERVED hypotheses."""
        start = time.time()
        view = context.graph_view

        source_ids, target_ids = self._identify_domains(view, problem)
        if not source_ids or not target_ids:
            return CognitiveResult(
                status=ResultStatus.NO_RESULT,
                operator_id=self.operator_id,
                metadata={"reason": "Could not identify source and target domains"},
                resource_cost=ResourceCost(
                    wall_clock_ms=(time.time() - start) * 1000,
                    nodes_read=view.node_count,
                ),
            )

        source_structure = self._extract_structure(view, source_ids)
        target_structure = self._extract_structure(view, target_ids)
        if not source_structure or not target_structure:
            return CognitiveResult(
                status=ResultStatus.NO_RESULT,
                operator_id=self.operator_id,
                metadata={"reason": "Insufficient relational structure"},
                resource_cost=ResourceCost(
                    wall_clock_ms=(time.time() - start) * 1000,
                    nodes_read=view.node_count,
                ),
            )

        mapping = self._find_mapping(
            source_structure,
            target_structure,
            source_ids,
            target_ids,
            view=view,
        )
        if mapping is None or mapping.score < 0.1:
            return CognitiveResult(
                status=ResultStatus.NO_RESULT,
                operator_id=self.operator_id,
                conclusions={"mapping_score": mapping.score if mapping else 0.0},
                metadata={"reason": "No role-consistent structural correspondence"},
                resource_cost=ResourceCost(
                    wall_clock_ms=(time.time() - start) * 1000,
                    nodes_read=view.node_count,
                ),
            )

        transfers = self._transfer_inferences(
            view,
            mapping,
            source_structure,
            target_ids,
        )
        mapping.transferred_inferences = transfers

        proposed_ops: list[TransactionOperation] = []
        typed_conclusions: list[TypedConclusion] = []

        for transfer in transfers:
            conf = sanitize_unit_float(transfer["confidence"], default=0.0)
            hyp = HypothesisNode(
                claim=transfer["description"],
                origin="analogy",
                lifecycle=NodeLifecycle.OBSERVED,
                plausibility=conf,
                novelty=0.6,
                properties={
                    "kind": "analogical_proposal",
                    "proposed_edge_type": transfer["edge_type"],
                    "proposed_source": transfer["source"],
                    "proposed_target": transfer["target"],
                    "source_analogy": transfer.get("source_edge", ""),
                    "requires_empirical_verification": True,
                },
                provenance=Provenance(
                    created_by=self.operator_id,
                    source_type="inferred",
                    reason=f"Analogical hypothesis (unverified): {transfer['description']}",
                ),
            )
            hyp.uncertainty.confidence = conf
            tx_op = TransactionOperation(
                op=TransactionOp.ADD_NODE,
                node_data=hyp.model_dump(),
            )
            proposed_ops.append(tx_op)
            typed_conclusions.append(
                TypedConclusion(
                    identity=CanonicalConclusionIdentity(
                        subject=transfer["source"],
                        predicate=f"analogically_{transfer['edge_type']}",
                        object_value=transfer["target"],
                        polarity=True,
                        modality="analogical",
                        authority="hypothesis",
                    ),
                    truth_value=EpistemicTruthValue.UNKNOWN,
                    kind=ConclusionKind.ANALOGICAL_PROPOSAL,
                    confidence=conf,
                    evidence_ids=tuple(sorted(source_ids | target_ids)),
                    operator_id=self.operator_id,
                    proposed_transitions=(tx_op,),
                    metadata=(
                        ("source_analogy", transfer.get("source_edge", "")),
                        ("mapping_score", round(mapping.score, 4)),
                    ),
                )
            )

        sorted_ev = sorted(source_ids | target_ids)
        provenance = ProvenanceChain(
            conclusion=f"Structural analogy: {len(mapping.entity_map)} role-preserving mappings",
            evidence_node_ids=sorted_ev,
            operator_id=self.operator_id,
            reasoning_steps=[
                f"Source domain: {len(source_ids)} nodes",
                f"Target domain: {len(target_ids)} nodes",
                f"Mapping score: {mapping.score:.3f}",
                f"Entity mappings: {len(mapping.entity_map)}",
                f"Proposed analogical hypotheses: {len(transfers)}",
            ],
            assumptions=[
                "Role-preserving structural isomorphism motivates experimental hypothesis only",
                "Analogical transfers are never authoritative CAUSES edges without empirical confirmation",
            ],
            confidence=mapping.score,
        )

        elapsed_ms = (time.time() - start) * 1000
        return CognitiveResult(
            status=ResultStatus.SUCCESS,
            status_detail="hypothesis_only",
            conclusions={
                "mapping_score": round(mapping.score, 4),
                "entity_mappings": mapping.entity_map,
                "transferred_inferences": len(transfers),
                "transfers": [
                    {
                        "from": t["description"],
                        "confidence": round(t["confidence"], 3),
                        "edge_type": t["edge_type"],
                        "proposal_only": True,
                    }
                    for t in transfers
                ],
            },
            typed_conclusions=typed_conclusions,
            confidence=mapping.score,
            evidence_refs=sorted_ev,
            proposed_transitions=proposed_ops,
            provenance_chains=[provenance],
            operator_id=self.operator_id,
            resource_cost=ResourceCost(
                wall_clock_ms=elapsed_ms,
                nodes_read=view.node_count,
                edges_read=view.edge_count,
            ),
        )

    # ── Internal Structure Mapping ───────────────────────────────────

    @staticmethod
    def _identify_domains(
        view: Any,
        problem: ReasoningProblem,
    ) -> tuple[set[str], set[str]]:
        focus = list(problem.focus_node_ids)
        all_ids = set(view.all_node_ids())

        if len(focus) >= 2:
            mid = len(focus) // 2
            return set(focus[:mid]), set(focus[mid:])
        if len(focus) == 1:
            target = {focus[0]}
            return all_ids - target, target

        sorted_ids = sorted(all_ids)
        if len(sorted_ids) >= 4:
            mid = len(sorted_ids) // 2
            return set(sorted_ids[:mid]), set(sorted_ids[mid:])
        return set(), set()

    @staticmethod
    def _extract_structure(
        view: Any,
        node_ids: set[str],
    ) -> list[tuple[str, str, str]]:
        """Extract deterministic sorted relational structure: (source, edge_type, target)."""
        structure: list[tuple[str, str, str]] = []
        for nid in sorted(node_ids):
            for edge in sorted(view.edges_from(nid), key=lambda e: e.id):
                et = str(getattr(edge.edge_type, "value", edge.edge_type))
                for target in sorted(edge.targets):
                    if target in node_ids:
                        structure.append((nid, et, target))
        return structure

    @staticmethod
    def _compatible_dimensions(view: Any, node_a: str, node_b: str) -> bool:
        """Reject cross-unit/dimension mismatches when explicit metadata exists."""
        if view is None:
            return True
        na, nb = view.get_node(node_a), view.get_node(node_b)
        if na is None or nb is None:
            return True
        pa = getattr(na, "properties", None) or {}
        pb = getattr(nb, "properties", None) or {}
        dim_a = str(pa.get("dimension") or pa.get("unit_dimension") or "").strip().lower()
        dim_b = str(pb.get("dimension") or pb.get("unit_dimension") or "").strip().lower()
        if dim_a and dim_b and dim_a != dim_b:
            return False
        cat_a = str(getattr(na, "node_type", "")).lower()
        cat_b = str(getattr(nb, "node_type", "")).lower()
        # Prevent cross-type mismatch between Event/Action and inanimate entities when distinct
        if (
            {"action", "event"} & {cat_a, cat_b}
            and cat_a != cat_b
            and not ({cat_a, cat_b} <= {"belief", "fact", "concept", "hypothesis"})
        ):
            return False
        return True

    @staticmethod
    def _find_mapping(
        source_struct: list[tuple[str, str, str]],
        target_struct: list[tuple[str, str, str]],
        source_ids: set[str],
        target_ids: set[str],
        *,
        view: Any = None,
    ) -> StructuralMapping | None:
        """Deterministic role-oriented one-to-one mapping over directed edge multisets."""

        def _role_profiles(struct: list[tuple[str, str, str]]) -> dict[str, dict[str, int]]:
            profs: dict[str, dict[str, int]] = {}
            for src, etype, tgt in struct:
                profs.setdefault(src, {})
                profs[src][f"out:{etype}"] = profs[src].get(f"out:{etype}", 0) + 1
                profs.setdefault(tgt, {})
                profs[tgt][f"in:{etype}"] = profs[tgt].get(f"in:{etype}", 0) + 1
            return profs

        source_profiles = _role_profiles(source_struct)
        target_profiles = _role_profiles(target_struct)
        if not source_profiles or not target_profiles:
            return StructuralMapping(entity_map={}, relation_map={}, score=0.0)

        def _multiset_jaccard(p1: dict[str, int], p2: dict[str, int]) -> float:
            keys = set(p1.keys()) | set(p2.keys())
            if not keys:
                return 0.0
            num = sum(min(p1.get(k, 0), p2.get(k, 0)) for k in keys)
            den = sum(max(p1.get(k, 0), p2.get(k, 0)) for k in keys)
            return num / den if den > 0 else 0.0

        entity_map: dict[str, str] = {}
        used_targets: set[str] = set()

        # Sort source nodes by descending role degree then ID for deterministic greedy binding
        ranked_sources = sorted(
            source_profiles.keys(),
            key=lambda sid: (-sum(source_profiles[sid].values()), sid),
        )
        for s_id in ranked_sources:
            s_prof = source_profiles[s_id]
            best_target: str | None = None
            best_similarity = 0.0
            for t_id in sorted(target_profiles.keys()):
                if t_id in used_targets:
                    continue
                if not AnalogyOperator._compatible_dimensions(view, s_id, t_id):
                    continue
                sim = _multiset_jaccard(s_prof, target_profiles[t_id])
                if sim > best_similarity:
                    best_similarity = sim
                    best_target = t_id
            if best_target is not None and best_similarity > 0.0:
                entity_map[s_id] = best_target
                used_targets.add(best_target)

        if not entity_map:
            return StructuralMapping(entity_map={}, relation_map={}, score=0.0)

        target_edge_set = set(target_struct)
        matched_edges = sum(
            1
            for src, etype, tgt in source_struct
            if (ms := entity_map.get(src)) is not None
            and (mt := entity_map.get(tgt)) is not None
            and (ms, etype, mt) in target_edge_set
        )
        score = matched_edges / max(1, len(source_struct))
        return StructuralMapping(entity_map=entity_map, relation_map={}, score=score)

    @staticmethod
    def _transfer_inferences(
        view: Any,
        mapping: StructuralMapping,
        source_struct: list[tuple[str, str, str]],
        target_ids: set[str],
    ) -> list[dict[str, Any]]:
        """Propose missing relations validated against contradiction/counterexample checks."""
        transfers: list[dict[str, Any]] = []
        seen_transfers: set[tuple[str, str, str]] = set()

        for src, etype, tgt in sorted(source_struct):
            mapped_src = mapping.entity_map.get(src)
            mapped_tgt = mapping.entity_map.get(tgt)
            if not mapped_src or not mapped_tgt:
                continue
            if not AnalogyOperator._compatible_dimensions(view, mapped_src, mapped_tgt):
                continue

            existing_out = view.edges_from(mapped_src)
            already_exists = any(
                str(getattr(e.edge_type, "value", e.edge_type)) == etype and mapped_tgt in e.targets
                for e in existing_out
            )
            if already_exists:
                continue

            # Counterexample / contradiction check between mapped endpoints.
            # R24: Only block reversed existing edges for strictly asymmetric directed relations;
            # symmetric or feedback relations (e.g. CAUSES feedback loops, RELATED_TO) stay eligible.
            _asymmetric_etypes = frozenset(
                {
                    "part_of",
                    "instance_of",
                    "depends_on",
                    "requires",
                    "before",
                    "after",
                    "supersedes",
                    "contains",
                    "derived_from",
                    "generalizes",
                    "exemplar_of",
                }
            )
            contradicted = any(
                e.edge_type == HCIREdgeType.CONTRADICTS
                and (mapped_tgt in e.targets or mapped_tgt in e.sources)
                for e in (*existing_out, *view.edges_to(mapped_src))
            )
            if not contradicted and etype.lower() in _asymmetric_etypes:
                contradicted = any(
                    str(getattr(e.edge_type, "value", e.edge_type)) == etype
                    and mapped_src in e.targets
                    for e in view.edges_from(mapped_tgt)
                )
            if contradicted:
                continue

            try:
                HCIREdgeType(etype)
            except ValueError:
                continue

            tkey = (mapped_src, etype, mapped_tgt)
            if tkey in seen_transfers:
                continue
            seen_transfers.add(tkey)

            src_weights = [
                sanitize_unit_float(e.weight, default=0.8)
                for e in view.edges_from(src)
                if str(getattr(e.edge_type, "value", e.edge_type)) == etype and tgt in e.targets
            ]
            avg_w = sum(src_weights) / len(src_weights) if src_weights else 0.8
            conf = max(0.0, min(0.85, mapping.score * avg_w * 0.7))
            transfers.append(
                {
                    "source": mapped_src,
                    "target": mapped_tgt,
                    "edge_type": etype,
                    "confidence": conf,
                    "source_edge": f"{src} --{etype}--> {tgt}",
                    "description": (
                        f"{mapped_src} --{etype}--> {mapped_tgt} "
                        f"(analogical hypothesis from {src} --{etype}--> {tgt})"
                    ),
                }
            )

        return transfers
