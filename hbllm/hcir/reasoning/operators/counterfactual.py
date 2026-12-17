"""
Counterfactual Operator — Structural Sensitivity & Pearl do(X=v) Simulation.

Performs two cleanly separated modes without external LLMs or graph mutation:
1. Multi-hop epistemic sensitivity analysis (ConclusionKind.SENSITIVITY)
   evaluating downstream impact if a hypothesis were falsified or evidence removed.
2. Three-step structural counterfactuals (Abduction -> Graph Mutilation do(X=v)
   -> Forward Causal Prediction) returning explicitly hypothetical outcomes
   (ConclusionKind.INTERVENTION_OUTCOME) while leaving the frozen view unchanged.

Independence Level: L1 (no LLM)
"""

from __future__ import annotations

import logging
import time
from collections import deque
from typing import Any

from hbllm.hcir.graph import (
    BeliefNode,
    EvidenceNode,
    HCIREdgeType,
    HCIRNodeType,
    HypothesisNode,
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

logger = logging.getLogger(__name__)


class CounterfactualOperator:
    """Counterfactual intervention & sensitivity analysis over immutable HCIR views."""

    @property
    def operator_id(self) -> str:
        return "counterfactual"

    @property
    def operator_name(self) -> str:
        return "Counterfactual Reasoning Engine"

    @property
    def prerequisites(self) -> tuple[str, ...]:
        return ()

    def can_handle(
        self,
        problem: ReasoningProblem,
        context: CognitiveContext,
    ) -> float:
        type_scores: dict[ProblemType, float] = {
            ProblemType.COUNTERFACTUAL: 0.95,
            ProblemType.EXPLANATION: 0.4,
            ProblemType.DIAGNOSIS: 0.5,
            ProblemType.CAUSAL: 0.4,
        }
        base = type_scores.get(problem.problem_type, 0.05)

        params = problem.param_dict
        has_interventions = bool(params.get("interventions") or params.get("do"))
        view = context.graph_view
        n_hyp = len(view.nodes_by_type(HCIRNodeType.HYPOTHESIS))
        n_evi = len(view.nodes_by_type(HCIRNodeType.EVIDENCE))
        n_beliefs = len(view.nodes_by_type(HCIRNodeType.BELIEF))
        has_causal = any(
            (e := view.get_edge(eid)) is not None and e.edge_type == HCIREdgeType.CAUSES
            for eid in view.all_edge_ids()
        )

        if has_interventions and view.node_count > 0:
            return min(1.0, base + 0.1)
        if not has_causal and (n_beliefs < 1 or (n_hyp + n_evi) < 1):
            return 0.0
        if (n_hyp + n_evi) < 1 and not has_causal:
            return 0.0

        return min(1.0, base + min(0.3, (n_hyp + n_evi) * 0.03))

    def estimated_cost(
        self,
        problem: ReasoningProblem,
        context: CognitiveContext,
    ) -> ResourceCost:
        n = context.graph_view.node_count
        return ResourceCost(
            wall_clock_ms=max(2.0, n * 0.5),
            nodes_read=n,
            edges_read=context.graph_view.edge_count,
        )

    def execute(
        self,
        problem: ReasoningProblem,
        context: CognitiveContext,
    ) -> CognitiveResult:
        """Evaluate Pearl do(X=v) interventions and multi-hop structural sensitivity."""
        start = time.time()
        view = context.graph_view
        max_depth = max(1, int(context.budget.operator_depth))
        params = problem.param_dict

        # Extract explicit interventions if provided: {"node_id": value, ...}
        raw_do = params.get("interventions") or params.get("do") or {}
        interventions: dict[str, Any] = {}
        if isinstance(raw_do, dict):
            for k in sorted(raw_do.keys()):
                if view.has_node(str(k)):
                    interventions[str(k)] = raw_do[k]

        intervention_outcomes: list[dict[str, Any]] = []
        if interventions:
            intervention_outcomes.extend(
                self._evaluate_do_interventions(view, interventions, max_depth=max_depth)
            )

        scenarios: list[dict[str, Any]] = []
        for node in sorted(view.nodes_by_type(HCIRNodeType.HYPOTHESIS), key=lambda n: n.id):
            if isinstance(node, HypothesisNode):
                result = self._what_if_falsified(view, node.id, max_depth=max_depth)
                if result["affected_count"] > 0:
                    scenarios.append(result)

        for node in sorted(view.nodes_by_type(HCIRNodeType.EVIDENCE), key=lambda n: n.id):
            if isinstance(node, EvidenceNode):
                result = self._what_if_removed(view, node.id, max_depth=max_depth)
                if result["affected_count"] > 0:
                    scenarios.append(result)

        if not scenarios and not intervention_outcomes:
            return CognitiveResult(
                status=ResultStatus.NO_RESULT,
                operator_id=self.operator_id,
                conclusions={"scenarios_evaluated": 0, "interventions_evaluated": 0},
                metadata={"reason": "No impactful counterfactual or intervention scenarios found"},
                resource_cost=ResourceCost(
                    wall_clock_ms=(time.time() - start) * 1000,
                    nodes_read=view.node_count,
                    edges_read=view.edge_count,
                ),
            )

        scenarios.sort(key=lambda s: (-s["structural_impact"], s["target_id"]))
        provenance_chains: list[ProvenanceChain] = []
        typed_conclusions: list[TypedConclusion] = []
        derived_confidences: list[float] = []

        for out in intervention_outcomes:
            conf = sanitize_unit_float(out["confidence"], default=0.5)
            derived_confidences.append(conf)
            typed_conclusions.append(
                TypedConclusion(
                    identity=CanonicalConclusionIdentity(
                        subject=out["target_id"],
                        predicate="counterfactual_value_under_do",
                        object_value=str(out["counterfactual_value"]),
                        polarity=True,
                        modality="counterfactual",
                        authority="simulated",
                        context_scope=out["intervention_key"],
                    ),
                    truth_value=EpistemicTruthValue.UNKNOWN,
                    kind=ConclusionKind.INTERVENTION_OUTCOME,
                    confidence=conf,
                    probability=out["probability"],
                    evidence_ids=tuple(out["path"]),
                    operator_id=self.operator_id,
                    metadata=(
                        ("hypothetical", True),
                        ("intervened", out["intervention_key"]),
                    ),
                )
            )
            provenance_chains.append(
                ProvenanceChain(
                    conclusion=out["scenario"],
                    evidence_node_ids=list(out["path"]),
                    operator_id=self.operator_id,
                    reasoning_steps=list(out["steps"]),
                    assumptions=[
                        "Structural causal graph mutilated at intervened node(s); no live mutation"
                    ],
                    confidence=conf,
                )
            )

        for sc in scenarios[:10]:
            sens_conf = sanitize_unit_float(sc["derived_confidence"], default=0.5)
            derived_confidences.append(sens_conf)
            typed_conclusions.append(
                TypedConclusion(
                    identity=CanonicalConclusionIdentity(
                        subject=sc["target_id"],
                        predicate=sc["mutation_type"],
                        object_value=f"impact:{sc['structural_impact']:.3f}",
                        polarity=True,
                        modality="sensitivity",
                        authority="inferred",
                    ),
                    truth_value=EpistemicTruthValue.UNKNOWN,
                    kind=ConclusionKind.SENSITIVITY,
                    confidence=sens_conf,
                    evidence_ids=tuple(sc.get("affected_ids", ())),
                    operator_id=self.operator_id,
                )
            )
            provenance_chains.append(
                ProvenanceChain(
                    conclusion=sc["scenario"],
                    evidence_node_ids=sc.get("affected_ids", []),
                    operator_id=self.operator_id,
                    reasoning_steps=sc.get("cascading", []),
                    confidence=sens_conf,
                )
            )

        overall_conf = (
            sum(derived_confidences) / len(derived_confidences) if derived_confidences else 0.0
        )
        elapsed_ms = (time.time() - start) * 1000
        ev_refs = sorted(
            {
                *{nid for s in scenarios for nid in s.get("affected_ids", ())},
                *{nid for o in intervention_outcomes for nid in o.get("path", ())},
            }
        )

        return CognitiveResult(
            status=ResultStatus.SUCCESS,
            status_detail="hypothetical_simulation",
            conclusions={
                "scenarios_evaluated": len(scenarios),
                "interventions_evaluated": len(intervention_outcomes),
                "most_impactful": (
                    scenarios[0]["scenario"]
                    if scenarios
                    else (intervention_outcomes[0]["scenario"] if intervention_outcomes else "")
                ),
                "max_structural_impact": round(scenarios[0]["structural_impact"], 3)
                if scenarios
                else 0.0,
                "scenarios": [
                    {
                        "scenario": s["scenario"],
                        "affected_count": s["affected_count"],
                        "structural_impact": round(s["structural_impact"], 3),
                        "kind": ConclusionKind.SENSITIVITY.value,
                    }
                    for s in scenarios[:10]
                ],
                "interventions": intervention_outcomes,
            },
            typed_conclusions=typed_conclusions,
            confidence=overall_conf,
            evidence_refs=ev_refs,
            assumptions=[
                "All counterfactual outcomes are hypothetical simulations; original graph unchanged"
            ],
            provenance_chains=provenance_chains,
            operator_id=self.operator_id,
            resource_cost=ResourceCost(
                wall_clock_ms=elapsed_ms,
                nodes_read=view.node_count,
                edges_read=view.edge_count,
            ),
        )

    # ── Internal Counterfactual Algorithms ───────────────────────────

    @staticmethod
    def _evaluate_do_interventions(
        view: Any,
        interventions: dict[str, Any],
        *,
        max_depth: int = 4,
    ) -> list[dict[str, Any]]:
        """Execute Pearl 3-step Abduction -> Action do(X=v) -> Prediction on an isolated clone."""
        # Step 1 (Abduction): Snapshot observed exogenous state without touching live graph
        factual_state: dict[str, Any] = {}
        node_confs: dict[str, float] = {}
        for nid in sorted(view.all_node_ids()):
            node = view.get_node(nid)
            if node is None:
                continue
            props = getattr(node, "properties", None) or {}
            factual_state[nid] = (
                props.get("state")
                if "state" in props
                else props.get("value", getattr(node, "claim", nid))
            )
            node_confs[nid] = sanitize_unit_float(
                getattr(getattr(node, "uncertainty", None), "confidence", 0.8),
                default=0.8,
            )

        # Step 2 (Action): Graph mutilation — sever incoming CAUSES edges into intervened nodes
        mutilated_adj: dict[str, list[tuple[str, float, tuple[str, ...]]]] = {}
        for eid in sorted(view.all_edge_ids()):
            edge = view.get_edge(eid)
            if edge is None or edge.edge_type != HCIREdgeType.CAUSES:
                continue
            w = sanitize_unit_float(edge.weight, default=0.5)
            sources = tuple(sorted(edge.sources))
            for tgt in sorted(edge.targets):
                if tgt in interventions:
                    continue  # Mutilate incoming causal mechanisms for do(tgt = val)
                for src in sources:
                    mutilated_adj.setdefault(src, []).append((tgt, w, sources))

        cf_state = dict(factual_state)
        for nid, val in interventions.items():
            cf_state[nid] = val

        # Step 3 (Forward Prediction): Propagate intervened effects along mutilated causal DAG
        intervention_key = ", ".join(f"do({k}={v})" for k, v in sorted(interventions.items()))
        outcomes: list[dict[str, Any]] = []
        visited_targets: set[str] = set()

        queue: deque[tuple[str, list[str], float]] = deque(
            (nid, [nid], node_confs.get(nid, 0.9)) for nid in sorted(interventions.keys())
        )

        while queue:
            cur, path, prob = queue.popleft()
            if len(path) - 1 >= max_depth:
                continue
            for tgt, weight, req_sources in sorted(mutilated_adj.get(cur, ()), key=lambda x: x[0]):
                if tgt in path or tgt in interventions:
                    continue
                # Conjunctive parent gate: all parents must hold an active/intervened state
                if len(req_sources) > 1 and not all(
                    s in interventions or bool(cf_state.get(s)) for s in req_sources
                ):
                    continue

                propagated = cf_state[cur]
                if isinstance(propagated, bool) and not propagated:
                    new_val: Any = False
                elif isinstance(propagated, (int, float)) and not isinstance(propagated, bool):
                    new_val = round(float(propagated) * weight, 4)
                else:
                    new_val = f"caused_by({cur}={propagated})"

                cf_state[tgt] = new_val
                new_prob = sanitize_unit_float(prob * weight, default=0.0)
                new_path = [*path, tgt]

                if tgt not in visited_targets:
                    visited_targets.add(tgt)
                    outcomes.append(
                        {
                            "scenario": f"Under {intervention_key}, '{tgt}' becomes {new_val!r}",
                            "intervention_key": intervention_key,
                            "target_id": tgt,
                            "factual_value": factual_state.get(tgt),
                            "counterfactual_value": new_val,
                            "probability": round(new_prob, 4),
                            "confidence": new_prob,
                            "path": new_path,
                            "steps": [
                                f"Abducted factual state for {tgt}: {factual_state.get(tgt)!r}",
                                f"Applied mutilated graph intervention {intervention_key}",
                                f"Propagated along {' -> '.join(new_path)} (p={new_prob:.3f})",
                            ],
                        }
                    )
                queue.append((tgt, new_path, new_prob))

        return outcomes

    @staticmethod
    def _what_if_falsified(view: Any, hypothesis_id: str, *, max_depth: int = 4) -> dict[str, Any]:
        """Evaluate multi-hop impact of falsifying a hypothesis without infinite cycles."""
        node = view.get_node(hypothesis_id)
        claim = getattr(node, "claim", hypothesis_id) if node else hypothesis_id
        hyp_conf = sanitize_unit_float(
            getattr(getattr(node, "uncertainty", None), "confidence", 0.5), default=0.5
        )

        affected_ids: list[str] = []
        cascading: list[str] = []
        confidence_deltas: dict[str, float] = {}
        support_types = {
            HCIREdgeType.SUPPORTS,
            HCIREdgeType.STRENGTHENS,
            HCIREdgeType.DERIVED_FROM,
        }

        queue: deque[tuple[str, float, int]] = deque([(hypothesis_id, 1.0, 0)])
        visited: set[str] = {hypothesis_id}
        edge_weights: list[float] = [hyp_conf]

        while queue:
            cur_id, cur_attenuation, depth = queue.popleft()
            if depth >= max_depth:
                continue
            for edge in sorted(view.edges_from(cur_id), key=lambda e: e.id):
                w = sanitize_unit_float(edge.weight, default=0.5)
                if edge.edge_type in support_types:
                    for target in sorted(edge.targets):
                        if target in visited:
                            continue
                        visited.add(target)
                        target_node = view.get_node(target)
                        other_support = len(
                            [
                                e
                                for e in view.edges_to(target)
                                if e.edge_type in support_types and cur_id not in e.sources
                            ]
                        )
                        impact = (cur_attenuation * w) / max(1, other_support + 1)
                        edge_weights.append(w)
                        if isinstance(target_node, BeliefNode):
                            affected_ids.append(target)
                            confidence_deltas[target] = -impact
                            cascading.append(
                                f"Hop {depth + 1}: Belief '{target_node.claim[:50]}' loses {impact:.2f}"
                            )
                        queue.append((target, impact, depth + 1))
                elif edge.edge_type == HCIREdgeType.PREDICTS:
                    for target in sorted(edge.targets):
                        if target not in visited:
                            visited.add(target)
                            affected_ids.append(target)
                            cascading.append(f"Hop {depth + 1}: Prediction {target} invalidated")

        total_beliefs = max(1, len(view.nodes_by_type(HCIRNodeType.BELIEF)))
        structural_impact = min(1.0, len(affected_ids) / total_beliefs)
        derived_confidence = sum(edge_weights) / len(edge_weights)

        return {
            "scenario": f"If hypothesis '{claim[:60]}' were falsified",
            "mutation_type": "falsify_hypothesis",
            "target_id": hypothesis_id,
            "affected_ids": affected_ids,
            "affected_count": len(affected_ids),
            "confidence_deltas": confidence_deltas,
            "cascading": cascading,
            "structural_impact": structural_impact,
            "derived_confidence": derived_confidence,
        }

    @staticmethod
    def _what_if_removed(view: Any, evidence_id: str, *, max_depth: int = 4) -> dict[str, Any]:
        """Evaluate multi-hop impact of removing evidence."""
        node = view.get_node(evidence_id)
        desc = getattr(node, "claim", evidence_id) if node else evidence_id
        ev_conf = sanitize_unit_float(
            getattr(getattr(node, "uncertainty", None), "confidence", 0.7), default=0.7
        )

        affected_ids: list[str] = []
        cascading: list[str] = []
        support_types = {HCIREdgeType.SUPPORTS, HCIREdgeType.STRENGTHENS}

        queue: deque[tuple[str, int]] = deque([(evidence_id, 0)])
        visited: set[str] = {evidence_id}
        edge_weights: list[float] = [ev_conf]

        while queue:
            cur_id, depth = queue.popleft()
            if depth >= max_depth:
                continue
            for edge in sorted(view.edges_from(cur_id), key=lambda e: e.id):
                if edge.edge_type not in support_types:
                    continue
                edge_weights.append(sanitize_unit_float(edge.weight, default=0.5))
                for target in sorted(edge.targets):
                    if target in visited:
                        continue
                    visited.add(target)
                    target_node = view.get_node(target)
                    if target_node is not None:
                        affected_ids.append(target)
                        label = getattr(target_node, "claim", target)
                        cascading.append(f"Hop {depth + 1}: '{str(label)[:50]}' loses support")
                        queue.append((target, depth + 1))

        total_beliefs = max(1, len(view.nodes_by_type(HCIRNodeType.BELIEF)))
        structural_impact = min(1.0, len(affected_ids) / total_beliefs)
        derived_confidence = sum(edge_weights) / len(edge_weights)

        return {
            "scenario": f"If evidence '{desc[:60]}' were removed",
            "mutation_type": "remove_evidence",
            "target_id": evidence_id,
            "affected_ids": affected_ids,
            "affected_count": len(affected_ids),
            "cascading": cascading,
            "structural_impact": structural_impact,
            "derived_confidence": derived_confidence,
        }
