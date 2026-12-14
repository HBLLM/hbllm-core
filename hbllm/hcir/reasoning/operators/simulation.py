"""
Simulation Operator — wraps LayeredSimulationEngine as a ReasoningOperator.

Evaluates proposed actions/mutations through multiple simulation layers
(safety, reliability, social, resource, belief consistency) and returns
risk scores as cognitive results.

The wrapper adapts the existing async simulation API to the synchronous
ReasoningOperator protocol. It constructs lightweight simulations over
the frozen HCIR view rather than requiring a full CognitiveState.

Independence Level: L1 (no LLM)
"""

from __future__ import annotations

import json
import logging
import math
import re
import time
from typing import Any

from hbllm.hcir.graph import (
    ActionNode,
    ConstraintNode,
    HCIREdgeType,
    HCIRNodeType,
)
from hbllm.hcir.reasoning.operators.base import (
    CognitiveContext,
    CognitiveResult,
    ProblemType,
    ProvenanceChain,
    ReasoningProblem,
    ResourceCost,
    ResultStatus,
)

logger = logging.getLogger(__name__)

# Normalized destructive safety patterns (advisory heuristics only)
_DANGEROUS_PATTERNS = [
    re.compile(r"\brm\s+(?:-[a-zA-Z]*[rf][a-zA-Z]*\s*)+", re.IGNORECASE),
    re.compile(r"\bchmod\s+(?:-R\s+)?777\b", re.IGNORECASE),
    re.compile(r"\bmkfs(?:\.\w+)?\b", re.IGNORECASE),
    re.compile(r"\bdd\s+if=", re.IGNORECASE),
    re.compile(r"\bcurl\b.*\|\s*(?:/\S*/)?(?:bash|sh)\b", re.IGNORECASE),
]

_CONFLICT_EDGE_TYPES = {HCIREdgeType.CONTRADICTS, HCIREdgeType.FALSIFIES}


class SimulationOperator:
    """Multi-layer risk simulation over HCIR actions.

    Evaluates actions through safety, resource, and belief-consistency
    simulations. Returns risk assessments as CognitiveResults.
    """

    @property
    def operator_id(self) -> str:
        return "simulation"

    @property
    def operator_name(self) -> str:
        return "Layered Risk Simulation Engine"

    @property
    def prerequisites(self) -> tuple[str, ...]:
        return ()

    def can_handle(
        self,
        problem: ReasoningProblem,
        context: CognitiveContext,
    ) -> float:
        type_scores: dict[ProblemType, float] = {
            ProblemType.PLANNING: 0.7,
            ProblemType.CONSTRAINT: 0.6,
            ProblemType.PREDICTION: 0.4,
        }
        base = type_scores.get(problem.problem_type, 0.05)

        view = context.graph_view
        n_actions = len(view.nodes_by_type(HCIRNodeType.ACTION))
        if n_actions == 0:
            return 0.0

        return min(1.0, base + min(0.2, n_actions * 0.05))

    def estimated_cost(
        self,
        problem: ReasoningProblem,
        context: CognitiveContext,
    ) -> ResourceCost:
        n = len(context.graph_view.nodes_by_type(HCIRNodeType.ACTION))
        return ResourceCost(
            wall_clock_ms=max(1.0, n * 1.0),
            nodes_read=context.graph_view.node_count,
            simulation_steps_used=n * 5,
        )

    def execute(
        self,
        problem: ReasoningProblem,
        context: CognitiveContext,
    ) -> CognitiveResult:
        """Simulate actions and compute risk scores."""
        start = time.time()
        view = context.graph_view

        actions = [n for n in view.nodes_by_type(HCIRNodeType.ACTION) if isinstance(n, ActionNode)]

        if not actions:
            return CognitiveResult(
                status=ResultStatus.NO_RESULT,
                operator_id=self.operator_id,
                metadata={"reason": "No ActionNodes to simulate"},
                resource_cost=ResourceCost(
                    wall_clock_ms=(time.time() - start) * 1000,
                    nodes_read=view.node_count,
                ),
            )

        # Collect structured HCIR constraints (no world transition model)
        constraints = [
            n for n in view.nodes_by_type(HCIRNodeType.CONSTRAINT) if isinstance(n, ConstraintNode)
        ]
        simulation_results: list[dict[str, Any]] = []
        checks_executed = 0

        for action in actions:
            layer_risks: dict[str, float] = {}
            intent = action.intent or ""
            payload_text = " ".join(
                part
                for part in (
                    intent,
                    action.action_type or "",
                    json.dumps(action.parameters, sort_keys=True, default=str)
                    if action.parameters
                    else "",
                    json.dumps(action.properties, sort_keys=True, default=str)
                    if action.properties
                    else "",
                )
                if part
            )

            # 1. Destructive command heuristic
            checks_executed += 1
            safety_risk = 0.0
            for pattern in _DANGEROUS_PATTERNS:
                if pattern.search(payload_text):
                    safety_risk = 1.0
                    break
            layer_risks["safety"] = safety_risk

            # 2. Resource/budget check (fail-closed when budget <= 0 or non-finite)
            checks_executed += 1
            cost = float(action.estimated_cost) if action.estimated_cost else 0.0
            budget_ms = float(context.budget.compute_ms)
            if not math.isfinite(budget_ms) or budget_ms <= 0.0 or not math.isfinite(cost):
                resource_risk = 1.0
            elif cost > 0.0:
                resource_risk = min(1.0, cost / budget_ms)
            else:
                resource_risk = 0.1
            layer_risks["resource"] = resource_risk

            # 3. Structural graph conflict / constraint check
            checks_executed += 1
            structural_risk = 0.0
            evidence_ids = [action.id]
            for edge in (*view.edges_from(action.id), *view.edges_to(action.id)):
                if edge.edge_type in _CONFLICT_EDGE_TYPES:
                    structural_risk = 1.0
                    for nid in (*edge.sources, *edge.targets):
                        if nid != action.id and nid not in evidence_ids:
                            evidence_ids.append(nid)
            for con in constraints:
                c_props = con.properties if isinstance(con.properties, dict) else {}
                blocked_targets = set(c_props.get("blocked_actions") or ()) | set(
                    c_props.get("forbidden_action_types") or ()
                )
                if (
                    action.id in blocked_targets
                    or (action.action_type and action.action_type in blocked_targets)
                    or (intent and intent in blocked_targets)
                ):
                    structural_risk = 1.0
                    evidence_ids.append(con.id)
            layer_risks["structural_constraint"] = structural_risk

            total_risk = max(layer_risks.values())
            deterministic_block = (
                safety_risk >= 0.8 or resource_risk >= 0.8 or structural_risk >= 0.8
            )
            allowed = not deterministic_block and total_risk < 0.8
            if deterministic_block:
                step_confidence = 0.9
                advisory_status = "blocked_advisory"
            else:
                # Without a learned world transition model, heuristic non-detection cannot claim high safety certainty.
                step_confidence = 0.3
                advisory_status = "unverified_advisory" if allowed else "caution_advisory"

            simulation_results.append(
                {
                    "action_id": action.id,
                    "intent": intent,
                    "total_risk": total_risk,
                    "allowed": allowed,
                    "authoritative_allowed": False,
                    "verified_safe": False,
                    "unmodeled_world_state": True,
                    "advisory_status": advisory_status,
                    "confidence": step_confidence,
                    "evidence_ids": evidence_ids,
                    "layer_risks": layer_risks,
                }
            )

        blocked_count = sum(1 for r in simulation_results if not r["allowed"])
        provenance_chains: list[ProvenanceChain] = []
        for sim in simulation_results:
            provenance_chains.append(
                ProvenanceChain(
                    conclusion=(
                        f"Advisory scan for '{sim['intent']}': "
                        f"{'BLOCKED' if not sim['allowed'] else 'UNVERIFIED_ALLOW'} "
                        f"(risk={sim['total_risk']:.2f}, mode=heuristic_advisory)"
                    ),
                    evidence_node_ids=sim["evidence_ids"],
                    operator_id=self.operator_id,
                    reasoning_steps=[
                        f"{layer}: {risk:.2f}" for layer, risk in sim["layer_risks"].items()
                    ],
                    confidence=sim["confidence"],
                )
            )

        elapsed_ms = (time.time() - start) * 1000
        overall_confidence = (
            max((s["confidence"] for s in simulation_results if not s["allowed"]), default=0.3)
            if blocked_count > 0
            else min((s["confidence"] for s in simulation_results), default=0.0)
        )

        return CognitiveResult(
            status=ResultStatus.SUCCESS,
            conclusions={
                "assessment_mode": "heuristic_advisory",
                "authoritative_dispatch_gate": False,
                "actions_simulated": len(simulation_results),
                "blocked_count": blocked_count,
                "simulations": [
                    {
                        "action": s["intent"],
                        "risk": round(s["total_risk"], 3),
                        "allowed": s["allowed"],
                        "authoritative_allowed": s["authoritative_allowed"],
                        "verified_safe": s["verified_safe"],
                        "unmodeled_world_state": s["unmodeled_world_state"],
                        "advisory_status": s["advisory_status"],
                        "confidence": s["confidence"],
                    }
                    for s in simulation_results
                ],
            },
            confidence=overall_confidence,
            evidence_refs=[s["action_id"] for s in simulation_results],
            provenance_chains=provenance_chains,
            operator_id=self.operator_id,
            metadata={
                "assessment_mode": "heuristic_advisory",
                "authoritative_dispatch_gate": False,
                "checks_executed": checks_executed,
            },
            resource_cost=ResourceCost(
                wall_clock_ms=elapsed_ms,
                nodes_read=view.node_count,
                simulation_steps_used=checks_executed,
            ),
        )
