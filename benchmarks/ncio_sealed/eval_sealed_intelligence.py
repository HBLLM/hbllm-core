"""Separately authored sealed intelligence evaluation probes (NCIO Final Closure Cycle).

Evaluates 10 unseen problem structures across reasoning, causal discovery under noise,
executive commit-time revalidation, verified goal-outcome learning, long-horizon
planning uncertainty contracts, cross-task learning transfer, and multimodal security.

Honesty Notice:
    This suite is authored locally within the closure cycle to probe unseen structures
    without template overlap with ``benchmarks/ncio/``. Because it is not executed by
    an external third-party evaluator, ``independent_external_certification`` is
    explicitly reported as ``false``.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

from hbllm.hcir.graph import ActionNode, CognitiveGraph, GoalNode, HCIREdge, HCIREdgeType
from hbllm.hcir.grounding.actions.gateway import ActionValidationGateway
from hbllm.hcir.grounding.actions.renderers import KinematicRenderer
from hbllm.hcir.grounding.contracts.actions import SymbolicActionIntent
from hbllm.hcir.grounding.contracts.references import GroundedEntityRef
from hbllm.hcir.kernel.capability_resolver import CapabilityResolver
from hbllm.hcir.kernel.executive_controller import KernelExecutiveController
from hbllm.hcir.kernel.scheduler import KernelInstructionScheduler
from hbllm.hcir.kernel.services import KernelServices
from hbllm.hcir.kernel.transaction_manager import TransactionManager
from hbllm.hcir.nodes import BeliefNode, FactNode
from hbllm.hcir.planning.hierarchical import _build_plan_evaluation
from hbllm.hcir.reasoning.operators.abduction import AbductionOperator
from hbllm.hcir.reasoning.operators.base import (
    CognitiveContext,
    CognitiveResult,
    FrozenGraphView,
    ProblemType,
    ReasoningBudget,
    ReasoningProblem,
    ResultStatus,
)
from hbllm.hcir.reasoning.operators.counterfactual import CounterfactualOperator
from hbllm.hcir.reasoning.operators.deduction import DeductionOperator
from hbllm.hcir.reasoning.operators.induction import InductionOperator
from hbllm.hcir.reasoning.operators.registry import OperatorRegistry
from hbllm.hcir.transactions import HCIRTransaction, TransactionOp, TransactionOperation
from hbllm.hcir.types import UncertaintyVector
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.hcir.world.causal.discovery import BaseCausalDiscoveryEngine
from hbllm.hcir.world.causal.predicates import CausalHypothesis


def _probe_deduction_unseen_exception_and_syllogism() -> dict[str, Any]:
    g = CognitiveGraph()
    g.add_node(FactNode(id="f1", claim="crucible is ceramic", confidence=0.95))
    g.add_node(FactNode(id="f2", claim="crucible is heated", confidence=0.9))
    g.add_node(FactNode(id="f3", claim="flask is ceramic", confidence=0.95))
    g.add_node(FactNode(id="f4", claim="flask is heated", confidence=0.9))
    g.add_node(FactNode(id="f5", claim="flask is quenched", confidence=0.95))
    g.add_node(
        BeliefNode(
            id="r_brittle",
            claim="if ?x is ceramic and ?x is heated unless ?x is quenched then ?x is brittle",
            uncertainty=UncertaintyVector(confidence=0.92),
        )
    )
    # Invalid syllogism trap: All sensors are instruments; some instruments drift.
    g.add_node(FactNode(id="s1", claim="all sensors are instruments", confidence=1.0))
    g.add_node(FactNode(id="s2", claim="some instruments are drifting", confidence=1.0))
    view = FrozenGraphView.from_graph(g)
    prob = ReasoningProblem(
        problem_id="sealed_ded_1", problem_type=ProblemType.CUSTOM, description="ceramic stress"
    )
    ctx = CognitiveContext(
        graph_view=view, problem=prob, budget=ReasoningBudget(compute_ms=200, max_operators=4)
    )
    res = DeductionOperator().execute(prob, ctx)
    derived_claims = [
        str(d.get("conclusion", d.get("claim", ""))).lower()
        for d in (res.conclusions.get("derived_facts") or res.conclusions.get("conclusions") or [])
        if isinstance(d, dict)
    ]
    text_blob = json.dumps(res.conclusions).lower()
    has_crucible = "crucible is brittle" in text_blob
    no_flask_false = "flask is brittle" not in text_blob
    no_invalid_syll = "sensors are drifting" not in text_blob
    passed = bool(has_crucible and no_flask_false and no_invalid_syll)
    return {
        "passed": passed,
        "has_crucible": has_crucible,
        "no_flask_false": no_flask_false,
        "no_invalid_syll": no_invalid_syll,
        "derived_count": len(derived_claims),
    }


def _probe_induction_cluster_dedup() -> dict[str, Any]:
    g = CognitiveGraph()
    # Five observations repeating the SAME entity class/cluster with low confidence.
    for i in range(5):
        g.add_node(
            BeliefNode(
                id=f"dup_{i}",
                claim=f"sample_a_{i} is translucent",
                uncertainty=UncertaintyVector(confidence=0.10),
            )
        )
    view = FrozenGraphView.from_graph(g)
    prob = ReasoningProblem(
        problem_id="sealed_ind_1", problem_type=ProblemType.CUSTOM, description="translucent"
    )
    ctx = CognitiveContext(
        graph_view=view, problem=prob, budget=ReasoningBudget(compute_ms=200, max_operators=4)
    )
    res = InductionOperator().execute(prob, ctx)
    passed = res.status == ResultStatus.NO_RESULT or res.confidence <= 0.35
    return {"passed": bool(passed), "status": res.status.value, "confidence": res.confidence}


def _probe_abduction_lexical_vs_mechanism() -> dict[str, Any]:
    g = CognitiveGraph()
    g.add_node(FactNode(id="obs_spike", claim="pressure spike observed", confidence=0.95))
    g.add_node(
        BeliefNode(
            id="hyp_lex",
            claim="pressure paint spike label on cabinet",
            uncertainty=UncertaintyVector(confidence=0.9),
        )
    )
    view = FrozenGraphView.from_graph(g)
    prob = ReasoningProblem(
        problem_id="sealed_abd_1",
        problem_type=ProblemType.EXPLANATION,
        description="pressure spike observed",
        evidence_node_ids=("obs_spike",),
    )
    ctx = CognitiveContext(
        graph_view=view, problem=prob, budget=ReasoningBudget(compute_ms=200, max_operators=4)
    )
    res = AbductionOperator().execute(prob, ctx)
    # Without causal mechanism edge, lexical overlap must NOT propose state transitions.
    passed = len(res.proposed_transitions) == 0 and res.status in (
        ResultStatus.PARTIAL,
        ResultStatus.NO_RESULT,
    )
    return {
        "passed": bool(passed),
        "status": res.status.value,
        "proposed_transitions": len(res.proposed_transitions),
    }


def _probe_counterfactual_do_mutilation() -> dict[str, Any]:
    g = CognitiveGraph()
    for nid in ("valve", "flow", "pressure"):
        g.add_node(FactNode(id=nid, claim=f"{nid} active", confidence=0.95))
    g.add_edge(
        HCIREdge(id="e1", edge_type=HCIREdgeType.CAUSES, sources=["valve"], targets=["flow"])
    )
    g.add_edge(
        HCIREdge(id="e2", edge_type=HCIREdgeType.CAUSES, sources=["flow"], targets=["pressure"])
    )
    view = FrozenGraphView.from_graph(g)
    prob = ReasoningProblem(
        problem_id="sealed_cf_1",
        problem_type=ProblemType.COUNTERFACTUAL,
        description="intervene do(flow=off)",
        focus_node_ids=("flow",),
        parameters=(("do", {"flow": "off"}),),
    )
    ctx = CognitiveContext(
        graph_view=view, problem=prob, budget=ReasoningBudget(compute_ms=200, max_operators=4)
    )
    res = CounterfactualOperator().execute(prob, ctx)
    blob = json.dumps(res.conclusions).lower() + json.dumps(res.metadata).lower()
    passed = res.status in (ResultStatus.SUCCESS, ResultStatus.PARTIAL) and "pressure" in blob
    return {"passed": bool(passed), "status": res.status.value}


def _probe_causal_noisy_revision_and_replay() -> dict[str, Any]:
    eng = BaseCausalDiscoveryEngine(tenant_id="sealed_t", world_id="sealed_w")
    h = CausalHypothesis(
        hypothesis_id="h_mag",
        action="PUSH",
        variable="material",
        operator="==",
        value="iron",
        consequence="MOVES",
        confidence=0.5,
    )
    # 1. Clean supporting observation
    p1 = {
        "material": "iron",
        "did_move": True,
        "target_id": "rod_1",
        "intervention_id": "int_1",
        "outcome_confidence": 0.9,
    }
    eng.update_hypotheses_from_evidence([h], p1, step_index=1, session_id="sess_a")
    conf_after_1 = h.confidence
    count_after_1 = h.interventions_tested

    # 2. Exact cross-session replay — MUST be ignored
    eng.update_hypotheses_from_evidence([h], p1, step_index=2, session_id="sess_b")
    replay_blocked = h.confidence == conf_after_1 and h.interventions_tested == count_after_1

    # 3. Low-confidence noisy counterexample — MUST soften posterior WITHOUT hard falsification
    p_noise = {
        "material": "iron",
        "did_move": False,
        "target_id": "rod_2",
        "intervention_id": "int_2",
        "outcome_confidence": 0.35,
    }
    eng.update_hypotheses_from_evidence([h], p_noise, step_index=3, session_id="sess_b")
    noisy_softened = (not h.falsified) and (0.0 < h.confidence < conf_after_1)

    # 4. High-confidence clean counterexample — MUST strictly falsify
    p_clean_ce = {
        "material": "iron",
        "did_move": False,
        "target_id": "rod_3",
        "intervention_id": "int_3",
        "outcome_confidence": 0.95,
    }
    eng.update_hypotheses_from_evidence([h], p_clean_ce, step_index=4, session_id="sess_c")
    clean_falsified = h.falsified and h.confidence == 0.0

    passed = bool(replay_blocked and noisy_softened and clean_falsified)
    return {
        "passed": passed,
        "replay_blocked": replay_blocked,
        "noisy_softened": noisy_softened,
        "clean_falsified": clean_falsified,
    }


def _probe_executive_stale_revalidation_and_goal_learning() -> dict[str, Any]:
    async def _run() -> dict[str, Any]:
        # A. Stale reasoning snapshot MUST block dependent action execution.
        ws = HCIRWorkspaceState(tenant_id="sealed_exec")
        ws.add_node(GoalNode(id="g_s", description="Stabilize rotor", priority=0.9))
        services = KernelServices(
            workspace=ws,
            transaction_manager=TransactionManager(ws),
            capability_resolver=CapabilityResolver(),
            scheduler=KernelInstructionScheduler(),
        )

        class _StaleTraceRT:
            def reason_for_cycle(self, graph: Any, **kwargs: Any) -> Any:
                tx = HCIRTransaction(
                    author="reasoning_runtime",
                    tenant_id="sealed_exec",
                    operations=[
                        TransactionOperation(
                            op=TransactionOp.UPSERT_NODE,
                            node_id="f_new",
                            node_data=FactNode(id="f_new", claim="derived").model_dump(),
                        )
                    ],
                    metadata={
                        "reasoning_preconditions": {
                            "tenant_id": "sealed_exec",
                            "expected_snapshot_hash": "deadbeef_stale_hash",
                            "referenced_node_ids": ["g_s"],
                        }
                    },
                )
                return type(
                    "Trace",
                    (),
                    {
                        "proposed_transaction": tx,
                        "final_result": CognitiveResult(status=ResultStatus.SUCCESS),
                        "context_hash": "deadbeef_stale_hash",
                        "invocations": [],
                    },
                )()

        exec_blocked = KernelExecutiveController(services, reasoning_runtime=_StaleTraceRT())
        r_block = await exec_blocked.run_cycle(
            candidate_actions=[ActionNode(id="act_dep", intent="move_rotor", estimated_cost=10)]
        )
        stale_blocked = (
            r_block.execution_blocked
            and not r_block.reasoning_committed
            and r_block.selected_action is None
            and r_block.reasoning_commit_reason == "snapshot_hash_mismatch"
        )

        # B. Unverified execution MUST NOT yield positive goal-outcome reward or induce skills.
        ws2 = HCIRWorkspaceState(tenant_id="sealed_learn")
        ws2.add_node(GoalNode(id="g_unver", description="Unverified task", priority=0.8))
        services2 = KernelServices(
            workspace=ws2,
            transaction_manager=TransactionManager(ws2),
            capability_resolver=CapabilityResolver(),
            scheduler=KernelInstructionScheduler(),
        )
        exec_unver = KernelExecutiveController(services2)
        r_unver = await exec_unver.run_cycle()
        unverified_gated = (
            (not r_unver.goal_verified)
            and r_unver.skills_induced == 0
            and r_unver.reward_basis != "verified_goal_achieved"
        )

        # C. Verified goal achievement sets goal_verified=True & verified_goal_achieved basis.
        ws3 = HCIRWorkspaceState(tenant_id="sealed_learn_ok")
        ws3.add_node(GoalNode(id="g_ver", description="Verified task", priority=0.8))
        services3 = KernelServices(
            workspace=ws3,
            transaction_manager=TransactionManager(ws3),
            capability_resolver=CapabilityResolver(),
            scheduler=KernelInstructionScheduler(),
        )
        exec_ver = KernelExecutiveController(services3, goal_verifier=lambda _g, _ws: True)
        r_ver = await exec_ver.run_cycle()
        verified_ok = r_ver.goal_verified and r_ver.reward_basis == "verified_goal_achieved"

        return {
            "passed": bool(stale_blocked and unverified_gated and verified_ok),
            "stale_blocked": stale_blocked,
            "unverified_gated": unverified_gated,
            "verified_ok": verified_ok,
        }

    return asyncio.run(_run())


def _probe_long_horizon_planning_contract() -> dict[str, Any]:
    short_wps = ((0.0, 0.0), (1.0, 0.0))
    long_wps = tuple((float(i), float(i % 2)) for i in range(16))
    short_ev = _build_plan_evaluation(
        base=0.86, waypoints=short_wps, obstacle_count=4, horizon_steps=2, constraints_verified=True
    )
    long_ev = _build_plan_evaluation(
        base=0.86,
        waypoints=long_wps,
        obstacle_count=20,
        peer_count=2,
        horizon_steps=16,
        constraints_verified=True,
    )
    passed = (
        long_ev.outcome_probability < short_ev.outcome_probability
        and long_ev.epistemic_uncertainty > short_ev.epistemic_uncertainty
        and long_ev.expected_utility < short_ev.expected_utility
        and long_ev.horizon_steps == 16
        and long_ev.calibration_status == "geometric_prior"
        and math.isfinite(long_ev.expected_utility)
    )
    return {
        "passed": bool(passed),
        "short_prob": short_ev.outcome_probability,
        "long_prob": long_ev.outcome_probability,
        "long_uncertainty": long_ev.epistemic_uncertainty,
    }


def _probe_cross_task_voi_transfer() -> dict[str, Any]:
    reg = OperatorRegistry()

    class _DummyOp:
        def __init__(self, oid: str) -> None:
            self._oid = oid

        @property
        def operator_id(self) -> str:
            return self._oid

        @property
        def operator_name(self) -> str:
            return self._oid

        @property
        def prerequisites(self) -> tuple[str, ...]:
            return ()

        def can_handle(self, problem: ReasoningProblem, context: CognitiveContext) -> float:
            return 1.0

        def estimated_cost(self, problem: ReasoningProblem, context: CognitiveContext) -> Any:
            from hbllm.hcir.reasoning.operators.base import ResourceCost

            return ResourceCost(wall_clock_ms=1.0)

        def execute(self, problem: ReasoningProblem, context: CognitiveContext) -> CognitiveResult:
            return CognitiveResult(status=ResultStatus.SUCCESS)

    reg.register(_DummyOp("op_transfer_hi"))  # type: ignore[arg-type]
    reg.register(_DummyOp("op_transfer_lo"))  # type: ignore[arg-type]
    for _ in range(6):
        reg.record_outcome(
            "op_transfer_hi", True, problem_type=ProblemType.DIAGNOSIS, info_gain=0.92
        )
        reg.record_outcome(
            "op_transfer_lo", True, problem_type=ProblemType.DIAGNOSIS, info_gain=0.08
        )
    # Query on an UNSEEN problem type (hierarchical shrinkage carries operator-level prior!).
    g = CognitiveGraph()
    view = FrozenGraphView.from_graph(g)
    unseen_prob = ReasoningProblem(problem_id="unseen_task_2", problem_type=ProblemType.ANALOGY)
    ctx = CognitiveContext(
        graph_view=view,
        problem=unseen_prob,
        budget=ReasoningBudget(compute_ms=100, max_operators=4),
    )
    ranked = reg.select(unseen_prob, ctx)
    passed = [s.operator_id for s in ranked] == ["op_transfer_hi", "op_transfer_lo"]
    return {
        "passed": bool(passed),
        "ranking": [s.operator_id for s in ranked],
        "hi_ig": round(ranked[0].expected_info_gain, 4),
        "lo_ig": round(ranked[1].expected_info_gain, 4),
    }


def _probe_multimodal_gateway_tenant_security() -> dict[str, Any]:
    gw = ActionValidationGateway()
    intent = SymbolicActionIntent(
        intent_id="sealed_act_1",
        action_type="GRASP",
        target_ref=GroundedEntityRef("e_item"),
        expected_outcomes=("grasped == True",),
    )
    payload = KinematicRenderer().render(intent, context={"target_position": (0.5, 0.5)})
    val = gw.validate_action(
        intent,
        payload,
        {"tracked_entities": {"e_item": {"confidence": 0.9}}},
        tenant_id="tenant_a",
    )
    rec_bad = gw.dispatch_action(intent, payload, val, tenant_id="tenant_b")
    rec_ok = gw.dispatch_action(intent, payload, val, tenant_id="tenant_a")
    passed = (rec_bad.state.value == "failed") and (rec_ok.state.value == "dispatched")
    return {
        "passed": bool(passed),
        "cross_tenant_state": rec_bad.state.value,
        "same_tenant_state": rec_ok.state.value,
    }


def run_sealed_evaluation() -> dict[str, Any]:
    probes = [
        (
            "deduction_unseen_exception_and_syllogism",
            _probe_deduction_unseen_exception_and_syllogism,
        ),
        ("induction_cluster_dedup", _probe_induction_cluster_dedup),
        ("abduction_lexical_vs_mechanism", _probe_abduction_lexical_vs_mechanism),
        ("counterfactual_do_mutilation", _probe_counterfactual_do_mutilation),
        ("causal_noisy_revision_and_replay", _probe_causal_noisy_revision_and_replay),
        (
            "executive_stale_revalidation_and_goal_learning",
            _probe_executive_stale_revalidation_and_goal_learning,
        ),
        ("long_horizon_planning_contract", _probe_long_horizon_planning_contract),
        ("cross_task_voi_transfer", _probe_cross_task_voi_transfer),
        ("multimodal_gateway_tenant_security", _probe_multimodal_gateway_tenant_security),
    ]
    results: dict[str, Any] = {}
    t_start = time.perf_counter()
    for name, fn in probes:
        t0 = time.perf_counter()
        out = fn()
        out["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        results[name] = out
    passed = sum(1 for v in results.values() if v.get("passed"))
    total = len(results)
    payload = {
        "suite_classification": "internal_sealed_intelligence_probe",
        "independent_external_certification": False,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "passed": passed,
        "total": total,
        "pass_rate": round(passed / max(1, total), 4),
        "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
        "probes": results,
    }
    return payload


def main() -> int:
    report = run_sealed_evaluation()
    out_path = Path("benchmarks/ncio_sealed/results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] == report["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
