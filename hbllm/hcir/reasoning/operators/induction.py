"""
Induction Operator — statistical pattern discovery over HCIR observations.

Discovers calibrated, relation-preserving inductive generalizations from
observed facts, beliefs, and observations in the frozen HCIR view.
Applies alias/source cluster deduplication, explicit polarity tracking,
base-rate lift checks, and one-sided 95% Wilson lower-bound calibration
so small or correlated samples never overclaim deductive certainty.

Independence Level: L1 (no LLM execution)
"""

from __future__ import annotations

import logging
import math
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from hbllm.hcir.graph import (
    BeliefNode,
    FactNode,
    HCIRNodeType,
    ObservationNode,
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


@dataclass(frozen=True)
class _EntityAssertion:
    subject: str
    cluster_id: str
    predicate: str
    value: str
    polarity: bool
    confidence: float
    node_id: str

    @property
    def typed_key(self) -> str:
        return f"{self.predicate}:{self.value}"


def _wilson_lower_bound(successes: float, total: float, z: float = 1.645) -> float:
    """One-sided 95% Wilson score confidence lower bound bounded strictly below 1.0."""
    if total <= 0.0 or successes <= 0.0:
        return 0.0
    p = min(1.0, max(0.0, successes / total))
    z2 = z * z
    denom = 1.0 + z2 / total
    center = p + z2 / (2.0 * total)
    margin = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)
    return max(0.0, min(0.9999, (center - margin) / denom))


def _parse_typed_claim(raw_claim: str) -> tuple[str, str, str, bool] | None:
    """Extract (subject, relation, value, polarity) without collapsing relation semantics."""
    text = re.sub(r"\s+", " ", (raw_claim or "").strip().lower()).rstrip(".")
    if not text:
        return None
    polarity = True
    if text.startswith("not (") and text.endswith(")"):
        polarity = False
        text = text[5:-1].strip()
    elif text.startswith("not "):
        polarity = False
        text = text[4:].strip()

    for neg_pat, rel in (
        (" is not ", "is"),
        (" are not ", "are"),
        (" cannot ", "can"),
        (" can not ", "can"),
        (" does not have ", "has"),
        (" has no ", "has"),
    ):
        if neg_pat in text:
            subj, val = text.split(neg_pat, 1)
            subj, val = subj.strip(), val.strip()
            if subj and val:
                return subj, rel, val, (not polarity)

    for rel in (" is ", " are ", " can ", " has "):
        if rel in text:
            subj, val = text.split(rel, 1)
            subj, val = subj.strip(), val.strip()
            if subj and val:
                return subj, rel.strip(), val, polarity

    return None


class InductionOperator:
    """Pattern → calibrated inductive generalization over HCIR observations."""

    @property
    def operator_id(self) -> str:
        return "induction"

    @property
    def operator_name(self) -> str:
        return "Statistical Induction Engine"

    @property
    def prerequisites(self) -> tuple[str, ...]:
        return ()

    def can_handle(
        self,
        problem: ReasoningProblem,
        context: CognitiveContext,
    ) -> float:
        """Score applicability for induction."""
        type_scores: dict[ProblemType, float] = {
            ProblemType.GENERALIZATION: 0.9,
            ProblemType.CLASSIFICATION: 0.6,
            ProblemType.EXPLANATION: 0.4,
            ProblemType.PREDICTION: 0.5,
            ProblemType.CAUSAL: 0.3,
        }
        base = type_scores.get(problem.problem_type, 0.15)
        view = context.graph_view
        total = (
            len(view.nodes_by_type(HCIRNodeType.OBSERVATION))
            + len(view.nodes_by_type(HCIRNodeType.BELIEF))
            + len(view.nodes_by_type(HCIRNodeType.FACT))
        )
        if total < 3:
            return 0.0
        data_boost = min(0.3, total * 0.01)
        return min(1.0, base + data_boost)

    def estimated_cost(
        self,
        problem: ReasoningProblem,
        context: CognitiveContext,
    ) -> ResourceCost:
        """Induction is moderately cheap — statistical analysis."""
        n = context.graph_view.node_count
        return ResourceCost(
            wall_clock_ms=max(1.0, n * 0.5),
            nodes_read=n,
            edges_read=context.graph_view.edge_count,
        )

    def execute(
        self,
        problem: ReasoningProblem,
        context: CognitiveContext,
    ) -> CognitiveResult:
        """Run calibrated inductive generalization over typed HCIR assertions."""
        start = time.time()
        view = context.graph_view

        try:
            assertions, entity_meta = self._extract_assertions(view)
        except ValueError as exc:
            return CognitiveResult(
                status=ResultStatus.ERROR,
                operator_id=self.operator_id,
                confidence=0.0,
                metadata={"error": f"Invalid certainty in observation/belief: {exc}"},
                resource_cost=ResourceCost(
                    wall_clock_ms=(time.time() - start) * 1000,
                    nodes_read=view.node_count,
                ),
            )

        distinct_clusters = {a.cluster_id for a in assertions}
        if len(distinct_clusters) < 2:
            return CognitiveResult(
                status=ResultStatus.NO_RESULT,
                operator_id=self.operator_id,
                metadata={"reason": "Insufficient distinct observations for induction"},
                resource_cost=ResourceCost(
                    wall_clock_ms=(time.time() - start) * 1000,
                    nodes_read=view.node_count,
                ),
            )

        generalizations = self._find_generalizations_from_assertions(
            assertions,
            min_support=max(2, len(distinct_clusters) // 5),
            min_confidence=1.0 - context.budget.uncertainty_tolerance,
        )

        if not generalizations:
            return CognitiveResult(
                status=ResultStatus.NO_RESULT,
                operator_id=self.operator_id,
                conclusions={"patterns_found": 0},
                metadata={"reason": "No statistically informative patterns above threshold"},
                resource_cost=ResourceCost(
                    wall_clock_ms=(time.time() - start) * 1000,
                    nodes_read=view.node_count,
                ),
            )

        proposed_ops: list[TransactionOperation] = []
        provenance_chains: list[ProvenanceChain] = []
        evidence_refs: list[str] = []
        typed_conclusions: list[TypedConclusion] = []

        for gen in generalizations:
            claim = gen["claim"]
            confidence = gen["confidence"]
            support = gen["support"]
            sources = gen["source_ids"]

            new_belief = BeliefNode(
                claim=claim,
                belief_type="hypothetical",
                evidence_sources=sources,
                properties={
                    "kind": "inductive_hypothesis",
                    "conditional_rate": round(gen["conditional_rate"], 4),
                    "base_rate": round(gen["base_rate"], 4),
                    "lift": round(gen["lift"], 4),
                    "wilson_lower": round(confidence, 4),
                    "counterexamples": gen["counterexamples"],
                    "raw_support": gen["raw_support"],
                    "effective_support": support,
                },
                provenance=Provenance(
                    created_by=self.operator_id,
                    source_type="inferred",
                    reason=(
                        f"Inductive hypothesis ({support}/{gen['total']} independent entities, "
                        f"lift={gen['lift']:+.3f}, wilson_lb={confidence:.3f})"
                    ),
                ),
            )
            new_belief.uncertainty.confidence = confidence

            tx_op = TransactionOperation(
                op=TransactionOp.ADD_NODE,
                node_data=new_belief.model_dump(),
            )
            proposed_ops.append(tx_op)

            typed_conclusions.append(
                TypedConclusion(
                    identity=CanonicalConclusionIdentity(
                        subject=gen["antecedent"],
                        predicate="inductively_associated_with",
                        object_value=gen["consequent"],
                        polarity=True,
                        quantification="statistical",
                        modality="inductive",
                        authority="hypothesis",
                    ),
                    truth_value=EpistemicTruthValue.UNKNOWN,
                    kind=ConclusionKind.HYPOTHESIS,
                    confidence=confidence,
                    probability=gen["conditional_rate"],
                    evidence_ids=tuple(sources),
                    observation_source_ids=tuple(gen["cluster_ids"]),
                    operator_id=self.operator_id,
                    proposed_transitions=(tx_op,),
                    metadata=(
                        ("base_rate", round(gen["base_rate"], 4)),
                        ("lift", round(gen["lift"], 4)),
                        ("counterexamples", gen["counterexamples"]),
                    ),
                )
            )

            provenance_chains.append(
                ProvenanceChain(
                    conclusion=claim,
                    evidence_node_ids=sources,
                    operator_id=self.operator_id,
                    reasoning_steps=[
                        f"Effective support: {support}/{gen['total']} independent clusters",
                        f"Base rate: {gen['base_rate']:.3f}; Conditional: {gen['conditional_rate']:.3f}; Lift: {gen['lift']:+.3f}",
                        f"Wilson 95% lower bound: {confidence:.3f}",
                        f"Counterexamples: {gen['counterexamples']}",
                    ],
                    assumptions=[
                        "Independent cluster assumption after alias/source deduplication",
                        "Sampled hypothesis calibrated via Wilson lower bound (not deductive law)",
                    ],
                    confidence=confidence,
                )
            )
            evidence_refs.extend(sources)

        evidence_refs = list(dict.fromkeys(evidence_refs))
        elapsed_ms = (time.time() - start) * 1000

        return CognitiveResult(
            status=ResultStatus.SUCCESS,
            status_detail="hypothesis_only",
            conclusions={
                "patterns_found": len(generalizations),
                "generalizations": [g["claim"] for g in generalizations],
                "generalization_details": [
                    {
                        "claim": g["claim"],
                        "confidence": round(g["confidence"], 4),
                        "conditional_rate": round(g["conditional_rate"], 4),
                        "base_rate": round(g["base_rate"], 4),
                        "lift": round(g["lift"], 4),
                        "counterexamples": g["counterexamples"],
                    }
                    for g in generalizations
                ],
                "distinct_clusters": len(distinct_clusters),
                "entity_count": len(entity_meta),
            },
            typed_conclusions=typed_conclusions,
            confidence=min(g["confidence"] for g in generalizations),
            evidence_refs=evidence_refs,
            assumptions=[
                "Clusters deduplicated across aliases and shared observation sources",
                "All patterns remain inductive hypotheses rather than universal laws",
            ],
            proposed_transitions=proposed_ops,
            provenance_chains=provenance_chains,
            operator_id=self.operator_id,
            resource_cost=ResourceCost(
                wall_clock_ms=elapsed_ms,
                nodes_read=view.node_count,
                edges_read=view.edge_count,
            ),
        )

    # ── Internal Methods ─────────────────────────────────────────────

    @staticmethod
    def _extract_assertions(
        view: Any,
    ) -> tuple[list[_EntityAssertion], set[str]]:
        """Extract typed (subject, relation, value, polarity) assertions with cluster dedup."""
        assertions: list[_EntityAssertion] = []
        entities: set[str] = set()

        def _cluster_for(node: Any, subject: str) -> str:
            props = getattr(node, "properties", None)
            if isinstance(props, dict):
                explicit_cluster = (
                    props.get("observation_source_id")
                    or props.get("dependency_group")
                    or props.get("canonical_entity_id")
                    or props.get("alias_of")
                )
                if explicit_cluster:
                    return str(explicit_cluster).strip().lower()
            prov = getattr(node, "provenance", None)
            src_node = str(getattr(prov, "source_node", "") or "").strip().lower()
            if src_node and src_node != subject:
                return f"src:{src_node}"
            return subject

        for node in sorted(view.nodes_by_type(HCIRNodeType.BELIEF), key=lambda n: n.id):
            if not isinstance(node, BeliefNode):
                continue
            conf = sanitize_unit_float(
                node.uncertainty.confidence, default=0.0, field_name="belief.confidence"
            )
            if conf <= 0.0:
                continue
            parsed = _parse_typed_claim(node.claim)
            if parsed is not None:
                subj, rel, val, pol = parsed
                entities.add(subj)
                assertions.append(
                    _EntityAssertion(
                        subject=subj,
                        cluster_id=_cluster_for(node, subj),
                        predicate=rel,
                        value=val,
                        polarity=pol,
                        confidence=conf,
                        node_id=node.id,
                    )
                )

        for node in sorted(view.nodes_by_type(HCIRNodeType.FACT), key=lambda n: n.id):
            if not isinstance(node, FactNode):
                continue
            raw_conf = getattr(node, "confidence", None)
            if raw_conf is None:
                raw_conf = getattr(getattr(node, "uncertainty", None), "confidence", 1.0)
            conf = sanitize_unit_float(raw_conf, default=1.0, field_name="fact.confidence")
            if conf <= 0.0:
                continue
            parsed = _parse_typed_claim(node.claim)
            if parsed is not None:
                subj, rel, val, pol = parsed
                entities.add(subj)
                assertions.append(
                    _EntityAssertion(
                        subject=subj,
                        cluster_id=_cluster_for(node, subj),
                        predicate=rel,
                        value=val,
                        polarity=pol,
                        confidence=conf,
                        node_id=node.id,
                    )
                )

        for node in sorted(view.nodes_by_type(HCIRNodeType.OBSERVATION), key=lambda n: n.id):
            if not isinstance(node, ObservationNode) or not node.payload:
                continue
            subject = str(node.payload.get("subject", node.id)).strip().lower()
            entities.add(subject)
            cluster = _cluster_for(node, subject)
            raw_conf = getattr(getattr(node, "uncertainty", None), "confidence", 0.9)
            conf = sanitize_unit_float(raw_conf, default=0.9, field_name="observation.confidence")
            if conf <= 0.0:
                continue
            for key in sorted(node.payload.keys()):
                if key == "subject":
                    continue
                value = node.payload[key]
                if isinstance(value, (str, bool, int, float)):
                    val_str = str(value).strip().lower()
                    if key.startswith("not_"):
                        rel = key[4:]
                        pol = False
                    else:
                        rel = str(key).strip().lower()
                        pol = True
                    assertions.append(
                        _EntityAssertion(
                            subject=subject,
                            cluster_id=cluster,
                            predicate=rel,
                            value=val_str,
                            polarity=pol,
                            confidence=conf,
                            node_id=node.id,
                        )
                    )

        return assertions, entities

    @staticmethod
    def _extract_entity_properties(view: Any) -> dict[str, set[str]]:
        """Legacy helper returning typed ``predicate:value`` sets per entity."""
        assertions, _ = InductionOperator._extract_assertions(view)
        entity_props: dict[str, set[str]] = defaultdict(set)
        for a in assertions:
            if a.polarity:
                entity_props[a.subject].add(a.typed_key)
        return dict(entity_props)

    @staticmethod
    def _find_generalizations_from_assertions(
        assertions: list[_EntityAssertion],
        *,
        min_support: int = 2,
        min_confidence: float = 0.5,
    ) -> list[dict[str, Any]]:
        """Find calibrated, non-trivial co-occurrence patterns from typed assertions."""
        # Map (typed_key, polarity) -> cluster -> max weight + node IDs
        pos_clusters: dict[str, dict[str, float]] = defaultdict(dict)
        neg_clusters: dict[str, set[str]] = defaultdict(set)
        raw_support_counts: dict[str, set[str]] = defaultdict(set)
        cluster_nodes: dict[tuple[str, str], list[str]] = defaultdict(list)
        all_clusters: set[str] = set()

        for a in assertions:
            all_clusters.add(a.cluster_id)
            if a.polarity:
                prev = pos_clusters[a.typed_key].get(a.cluster_id, 0.0)
                pos_clusters[a.typed_key][a.cluster_id] = max(prev, a.confidence)
                raw_support_counts[a.typed_key].add(a.node_id)
                cluster_nodes[(a.typed_key, a.cluster_id)].append(a.node_id)
            else:
                neg_clusters[a.typed_key].add(a.cluster_id)

        n_total = max(1, len(all_clusters))
        properties = sorted(pos_clusters.keys())
        generalizations: list[dict[str, Any]] = []

        def _evaluate_pair(ant: str, cons: str) -> dict[str, Any] | None:
            c_ant = pos_clusters[ant]
            c_cons = pos_clusters[cons]
            if len(c_ant) < min_support:
                return None
            # Reject conflicted clusters on same key
            ant_clean = set(c_ant.keys()) - neg_clusters.get(ant, set())
            cons_clean = set(c_cons.keys()) - neg_clusters.get(cons, set())
            both = sorted(ant_clean & cons_clean)
            if len(both) < min_support:
                return None

            weighted_support = sum(min(c_ant[c], c_cons[c]) for c in both)
            total_ant = float(len(ant_clean))
            cond_rate = min(1.0, weighted_support / total_ant)
            base_rate = len(cons_clean) / n_total
            lift = cond_rate - base_rate

            # Base-rate guard: skip ubiquitous properties (P(B)=1) or negative/zero lift
            if base_rate >= 1.0 or lift <= 0.0:
                return None

            wilson_lb = _wilson_lower_bound(weighted_support, total_ant)
            if wilson_lb < min_confidence:
                return None

            explicit_neg = len(ant_clean & neg_clusters.get(cons, set()))
            unobserved_neg = len(ant_clean - cons_clean - neg_clusters.get(cons, set()))
            node_ids = sorted(
                {
                    nid
                    for cid in both
                    for nid in (*cluster_nodes[(ant, cid)], *cluster_nodes[(cons, cid)])
                }
            )
            raw_count = len(raw_support_counts[ant] & raw_support_counts[cons]) or len(both)
            return {
                "claim": f"entities with '{ant}' tend to have '{cons}'",
                "antecedent": ant,
                "consequent": cons,
                "confidence": wilson_lb,
                "conditional_rate": cond_rate,
                "base_rate": base_rate,
                "lift": lift,
                "counterexamples": explicit_neg + unobserved_neg,
                "support": len(both),
                "raw_support": max(len(both), raw_count),
                "total": len(ant_clean),
                "cluster_ids": both,
                "source_ids": node_ids,
            }

        for i, prop_a in enumerate(properties):
            for prop_b in properties[i + 1 :]:
                cand_ab = _evaluate_pair(prop_a, prop_b)
                cand_ba = _evaluate_pair(prop_b, prop_a)
                best: dict[str, Any] | None = None
                if cand_ab and cand_ba:
                    best = (
                        cand_ab
                        if (cand_ab["confidence"], cand_ab["lift"])
                        >= (cand_ba["confidence"], cand_ba["lift"])
                        else cand_ba
                    )
                elif cand_ab:
                    best = cand_ab
                elif cand_ba:
                    best = cand_ba
                if best is not None:
                    generalizations.append(best)

        generalizations.sort(
            key=lambda g: (-g["confidence"] * g["support"], g["claim"]),
        )
        return generalizations

    @staticmethod
    def _find_generalizations(
        entity_properties: dict[str, set[str]],
        min_support: int = 2,
        min_confidence: float = 0.5,
    ) -> list[dict[str, Any]]:
        """Legacy adapter delegating to calibrated assertion generalization."""
        assertions: list[_EntityAssertion] = []
        for entity in sorted(entity_properties.keys()):
            for prop in sorted(entity_properties[entity]):
                if ":" in prop:
                    pred, val = prop.split(":", 1)
                else:
                    pred, val = "has", prop
                assertions.append(
                    _EntityAssertion(
                        subject=entity,
                        cluster_id=entity,
                        predicate=pred,
                        value=val,
                        polarity=True,
                        confidence=1.0,
                        node_id=entity,
                    )
                )
        return InductionOperator._find_generalizations_from_assertions(
            assertions,
            min_support=min_support,
            min_confidence=min_confidence,
        )
