"""NCIO Final Closure Cycle — regression, mutation, and production multimodal E2E tests."""

from __future__ import annotations

import math
from typing import Any

import pytest

from hbllm.hcir.graph import ActionNode, FactNode, GoalNode, HCIRNodeType
from hbllm.hcir.grounding.actions.gateway import ActionValidationGateway
from hbllm.hcir.grounding.actions.renderers import KinematicRenderer
from hbllm.hcir.grounding.contracts.actions import SymbolicActionIntent
from hbllm.hcir.grounding.contracts.references import GroundedEntityRef
from hbllm.hcir.kernel.capability_resolver import CapabilityResolver
from hbllm.hcir.kernel.executive_controller import KernelExecutiveController
from hbllm.hcir.kernel.scheduler import KernelInstructionScheduler
from hbllm.hcir.kernel.services import KernelServices
from hbllm.hcir.kernel.transaction_manager import TransactionManager
from hbllm.hcir.learning_loop import LearningLoopEngine
from hbllm.hcir.planning.hierarchical import (
    HierarchicalPlanDecision,
    PlanEvaluationContract,
    _build_plan_evaluation,
)
from hbllm.hcir.reasoning.operators.base import CognitiveResult, ResultStatus
from hbllm.hcir.receipt import ExecutionMetrics, ExecutionReceipt
from hbllm.hcir.snn.perception.audio_signals import AudioSignals
from hbllm.hcir.snn.perception.visual_signals import VisualSignals
from hbllm.hcir.transactions import HCIRTransaction, TransactionOp, TransactionOperation
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.hcir.world.causal.discovery import BaseCausalDiscoveryEngine
from hbllm.hcir.world.causal.predicates import (
    CausalEvidenceRecord,
    CausalHypothesis,
    CausalOutcomeType,
)
from hbllm.network.messages import Message, MessageType
from hbllm.perception.perception_fuser import PerceptionFuser
from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system


class _FixedTraceRuntime:
    def __init__(self, expected_hash: str, node_id: str, tenant_id: str) -> None:
        self._hash = expected_hash
        self._node_id = node_id
        self._tenant_id = tenant_id

    def reason_for_cycle(self, graph: Any, **kwargs: Any) -> Any:
        tx = HCIRTransaction(
            author="reasoning_runtime",
            tenant_id=self._tenant_id,
            operations=[
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id="derived_fact_1",
                    node_data=FactNode(id="derived_fact_1", claim="derived").model_dump(),
                )
            ],
            metadata={
                "reasoning_preconditions": {
                    "tenant_id": self._tenant_id,
                    "expected_snapshot_hash": self._hash,
                    "referenced_node_ids": [self._node_id],
                }
            },
        )
        return type(
            "Trace",
            (),
            {
                "proposed_transaction": tx,
                "final_result": CognitiveResult(status=ResultStatus.SUCCESS),
                "context_hash": self._hash,
                "invocations": [],
            },
        )()


@pytest.mark.asyncio
async def test_req1_executive_blocks_execution_on_stale_or_revoked_reasoning_commit() -> None:
    ws = HCIRWorkspaceState(tenant_id="tenant_exec")
    ws.add_node(GoalNode(id="g1", description="Maintain pressure", priority=0.9))
    services = KernelServices(
        workspace=ws,
        transaction_manager=TransactionManager(ws),
        capability_resolver=CapabilityResolver(),
        scheduler=KernelInstructionScheduler(),
    )
    exec_ctrl = KernelExecutiveController(
        services,
        reasoning_runtime=_FixedTraceRuntime("stale_hash_000", "g1", "tenant_exec"),
    )
    res = await exec_ctrl.run_cycle(
        candidate_actions=[ActionNode(id="act_1", intent="open_valve", estimated_cost=5)]
    )
    assert res.reasoning_committed is False
    assert res.execution_blocked is True
    assert res.selected_action is None
    assert res.reasoning_commit_reason == "snapshot_hash_mismatch"
    assert ws.graph.get_node("derived_fact_1") is None


@pytest.mark.asyncio
async def test_req2_verified_goal_outcome_gates_learning_and_mutation() -> None:
    # Mutation check: even with user_reward=1.0 and receipt.success=True,
    # explicit goal_verified=False MUST cap utility <= 0.0 and suppress skill extraction.
    ws = HCIRWorkspaceState(tenant_id="t_learn")
    loop = LearningLoopEngine(ws)
    receipt = ExecutionReceipt(
        execution_id="exec_mut_1",
        author="exec",
        success=True,
        capabilities_used=["motor.interact"],
        metrics=ExecutionMetrics(tokens_consumed=10),
    )
    out_unverified = loop.evaluate_receipt(
        receipt, user_reward=1.0, goal_verified=False, require_verified_goal=True
    )
    assert out_unverified.utility_score <= 0.0
    assert out_unverified.should_extract_skill is False

    out_verified = loop.evaluate_receipt(
        receipt, user_reward=1.0, goal_verified=True, require_verified_goal=True
    )
    assert out_verified.utility_score > 0.6
    assert out_verified.should_extract_skill is True

    # Executive loop: clean execution without verified goal yields unverified_execution & 0 skills.
    ws.add_node(GoalNode(id="g_exec", description="Achieve target", priority=0.85))
    services = KernelServices(
        workspace=ws,
        transaction_manager=TransactionManager(ws),
        capability_resolver=CapabilityResolver(),
        scheduler=KernelInstructionScheduler(),
    )
    exec_ctrl = KernelExecutiveController(services)
    r_unver = await exec_ctrl.run_cycle()
    assert r_unver.goal_verified is False
    assert r_unver.reward_basis == "unverified_execution"
    assert r_unver.skills_induced == 0

    # With authoritative goal verifier returning True, reward_basis switches cleanly.
    exec_ok = KernelExecutiveController(services, goal_verifier=lambda _g, _ws: True)
    r_ver = await exec_ok.run_cycle()
    assert r_ver.goal_verified is True
    assert r_ver.reward_basis == "verified_goal_achieved"


def test_req3_durable_scoped_causal_evidence_replay_and_uncertainty_revision() -> None:
    ws = HCIRWorkspaceState(tenant_id="tenant_c")
    eng = BaseCausalDiscoveryEngine(tenant_id="tenant_c", world_id="world_c")
    hyp = CausalHypothesis(
        hypothesis_id="h_c1",
        action="PUSH",
        variable="shape",
        operator="==",
        value="sphere",
        consequence="ROLLS",
        confidence=0.5,
    )
    # Typed AMBIGUOUS / UNOBSERVED outcomes must not alter belief or test count.
    assert (
        eng.update_hypotheses_from_evidence(
            [hyp],
            {"shape": "sphere", "outcome_type": CausalOutcomeType.AMBIGUOUS.value},
            workspace=ws,
        )
        == []
    )
    assert hyp.interventions_tested == 0

    # Clean support persists EvidenceNode into HCIR workspace.
    probe = {
        "shape": "sphere",
        "did_move": True,
        "intervention_id": "int_101",
        "outcome_confidence": 0.9,
    }
    eng.update_hypotheses_from_evidence([hyp], probe, session_id="s1", workspace=ws)
    assert hyp.interventions_tested == 1
    assert len(ws.graph.nodes_by_type(HCIRNodeType.EVIDENCE)) == 1
    c1 = hyp.confidence
    u1 = hyp.epistemic_uncertainty

    # Cross-session exact replay (even without target_id!) must be rejected.
    eng.update_hypotheses_from_evidence([hyp], probe, session_id="s2", workspace=ws)
    assert hyp.interventions_tested == 1
    assert hyp.confidence == c1

    # Noisy counterexample (0.35) weakens posterior without hard falsification.
    eng.update_hypotheses_from_evidence(
        [hyp],
        {
            "shape": "sphere",
            "did_move": False,
            "intervention_id": "int_102",
            "outcome_confidence": 0.35,
        },
        session_id="s2",
        workspace=ws,
    )
    assert hyp.falsified is False
    assert 0.0 < hyp.confidence < c1
    assert math.isfinite(u1)

    # High-confidence counterexample (0.95) strictly falsifies.
    eng.update_hypotheses_from_evidence(
        [hyp],
        {
            "shape": "sphere",
            "did_move": False,
            "intervention_id": "int_103",
            "outcome_confidence": 0.95,
        },
        session_id="s3",
        workspace=ws,
    )
    assert hyp.falsified is True
    assert hyp.confidence == 0.0

    # Non-finite outcome_confidence mutation must fail closed.
    with pytest.raises(ValueError, match="out of"):
        CausalEvidenceRecord(evidence_id="bad", outcome_confidence=float("nan"))


def test_req4_planning_evaluation_contract_and_long_horizon_decay() -> None:
    short_eval = _build_plan_evaluation(
        base=0.88,
        waypoints=((0.0, 0.0), (1.0, 0.0)),
        obstacle_count=2,
        horizon_steps=2,
        constraints_verified=True,
    )
    long_eval = _build_plan_evaluation(
        base=0.88,
        waypoints=tuple((float(i), 0.0) for i in range(14)),
        obstacle_count=18,
        peer_count=2,
        horizon_steps=14,
        constraints_verified=True,
    )
    assert isinstance(long_eval, PlanEvaluationContract)
    assert long_eval.outcome_probability < short_eval.outcome_probability
    assert long_eval.epistemic_uncertainty > short_eval.epistemic_uncertainty
    assert long_eval.expected_utility < short_eval.expected_utility
    assert long_eval.calibration_status == "geometric_prior"
    dec = HierarchicalPlanDecision(
        mode="continuous_control",
        branch="test",
        confidence=long_eval.outcome_probability,
        evaluation=long_eval,
    )
    assert dec.evaluation is long_eval
    with pytest.raises(ValueError, match="finite"):
        PlanEvaluationContract(
            expected_utility=float("nan"),
            outcome_probability=0.5,
            epistemic_uncertainty=0.5,
            risk_penalty=0.1,
            horizon_steps=1,
        )


@pytest.mark.asyncio
async def test_req9_production_runtime_multimodal_e2e_integration() -> None:
    cfg = CognitiveSystemConfig(
        memory_dir=None,
        tenant_id="mm_tenant",
        enable_grounding=True,
        enable_autonomous_curiosity=False,
    )
    system = build_cognitive_system(cfg)
    assert system.services.neuromodulation is not None

    # Drive real SNN visual + audio perception gating inside PerceptionFuser.
    fuser = PerceptionFuser(enable_snn_gating=True)
    await fuser.on_perception_event(
        Message(
            type=MessageType.EVENT,
            source_node_id="cam_0",
            topic="perception.vision",
            payload={
                "text": "static background",
                "visual_signals": VisualSignals(
                    motion=0.0, intensity=0.0, edge=0.0, color=0.0, texture=0.0
                ),
            },
        )
    )
    if fuser._fusion_task is not None:
        fuser._fusion_task.cancel()
    assert fuser._gated_dropped_events == 1
    assert len(fuser.get_current_window()) == 0

    await fuser.on_perception_event(
        Message(
            type=MessageType.EVENT,
            source_node_id="cam_0",
            topic="perception.vision",
            payload={
                "text": "red beacon moving near door",
                "visual_signals": VisualSignals(
                    motion=0.95, intensity=0.9, edge=0.85, color=0.8, texture=0.7
                ),
            },
        )
    )
    await fuser.on_perception_event(
        Message(
            type=MessageType.EVENT,
            source_node_id="mic_0",
            topic="perception.audio",
            payload={
                "text": "alarm chime detected",
                "audio_signals": AudioSignals(
                    energy=0.95,
                    spectral_centroid=0.4,
                    spectral_flux=0.9,
                    zero_crossing_rate=0.3,
                    speech_likelihood=0.95,
                ),
            },
        )
    )
    if fuser._fusion_task is not None:
        fuser._fusion_task.cancel()

    window = fuser.get_current_window()
    assert len(window) == 2
    assert all("snn_gate_level" in ev.metadata for ev in window)

    # Language turn through actual production CognitiveSystem.
    turn = system.process_dialogue("calculate 7 * 8")
    assert turn.is_success is True
    assert "56" in turn.response_text

    # ActionValidationGateway enforces tenant-scoped MAC binding before dispatch.
    gw = ActionValidationGateway()
    intent = SymbolicActionIntent(
        intent_id="mm_act_1",
        action_type="GRASP",
        target_ref=GroundedEntityRef("e_beacon"),
        expected_outcomes=("grasped == True",),
    )
    payload = KinematicRenderer().render(intent, context={"target_position": (1.0, 0.2)})
    val = gw.validate_action(
        intent,
        payload,
        {"tracked_entities": {"e_beacon": {"confidence": 0.92}}},
        tenant_id="mm_tenant",
    )
    # Cross-tenant mutation check must fail closed.
    bad_rec = gw.dispatch_action(intent, payload, val, tenant_id="other_tenant")
    assert bad_rec.state.value == "failed"
    ok_rec = gw.dispatch_action(intent, payload, val, tenant_id="mm_tenant")
    assert ok_rec.state.value == "dispatched"
