"""Regression & integrity tests for NCIO-4, NCIO-5, NCIO-6, and NCIO-7.

Covers:
- NCIO-014: SkillCompiler emits OBSERVED lifecycle with calibrated Beta posterior (< 1.0).
- NCIO-015: BeliefTreePlanner honors num_simulations<=0 and exact terminal transition semantics.
- NCIO-016: ActiveInferenceEngine never invents default info_gain=0.4 / future_val=0.8 / cost=10.0,
  and to_affordance preserves action confidence rather than copying utility.
- NCIO-028: MemoryCapabilityExecutor rejects caller-supplied admin_override & root traversal.
- NCIO-029: web_capabilities disables HTTP proxies and rejects non-positive max_bytes.
- NCIO-031: ActionValidationGateway MAC includes approval_ticket_id; DialogueRenderer/GuiRenderer match keys;
  CommunicationValidationGateway moderates both 'text' and 'utterance_text'.
- NCIO-033: ActuatorCapabilityAdapter distinguishes LIVE executed/failed vs simulated accurately.
- NCIO-039: RelationalSchemaInducer shares variable numbering across pre/add/del;
  HierarchicalPlannerCoordinator rasterizes obstacles on grids >64x64.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from hbllm.hcir.abi import ExecutionMetrics
from hbllm.hcir.adapters.actuator_adapter import ActuatorCapabilityAdapter
from hbllm.hcir.capabilities.memory_capabilities import MemoryCapabilityExecutor
from hbllm.hcir.capabilities.web_capabilities import WebCapabilityExecutor, _build_safe_opener
from hbllm.hcir.graph import ActionModality, ActionNode, NodeLifecycle
from hbllm.hcir.grounding.actions.gateway import (
    ActionValidationGateway,
    CommunicationValidationGateway,
)
from hbllm.hcir.grounding.actions.renderers import DialogueRenderer, GuiRenderer
from hbllm.hcir.grounding.contracts.actions import (
    RenderedActionPayload,
    SymbolicActionIntent,
)
from hbllm.hcir.grounding.contracts.references import GroundedRef
from hbllm.hcir.kernel.services import KernelServices
from hbllm.hcir.learning_loop import SkillCompiler
from hbllm.hcir.planning.belief_tree import BeliefTreePlanner
from hbllm.hcir.planning.hierarchical import HierarchicalPlannerCoordinator
from hbllm.hcir.planning.tamp_rrt import ContinuousWorkspaceGeometry
from hbllm.hcir.reasoning.operators.relational_schema import RelationalSchemaInducer
from hbllm.hcir.receipt import ExecutionReceipt
from hbllm.hcir.transactions import HCIRTransaction, TransactionOp, TransactionOperation
from hbllm.hcir.types import BranchMode, UncertaintyVector
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.hcir.world.active_inference import ActiveInferenceEngine


def test_ncio_014_skill_compiler_observed_and_calibrated() -> None:
    receipt = ExecutionReceipt(
        execution_id="rcpt_test_14",
        author="agent",
        instruction_stream_hash="abcd1234",
        input_snapshot_version=0,
        final_snapshot_version=1,
        transactions_committed=[],
        capabilities_used=["motor.navigate"],
        outputs={},
        metrics=ExecutionMetrics(tokens_consumed=5),
    )
    compiled = SkillCompiler().compile_receipt_to_skill(receipt, skill_name="probe_14")
    assert compiled.lifecycle == NodeLifecycle.OBSERVED
    assert compiled.success_rate < 1.0
    assert compiled.properties.get("behavioral_validated") is False


def test_ncio_015_belief_tree_honors_zero_budget() -> None:
    planner = BeliefTreePlanner(seed=7)
    res = planner.plan(
        state_sig=b"s0",
        candidates=[("a1", None, "k1")],
        num_simulations=0,
    )
    assert res is None


def test_ncio_016_active_inference_no_invented_defaults() -> None:
    act = ActionNode(
        id="act_noop",
        modality=ActionModality.COGNITIVE,
        intent="wait",
        risk_factor=0.0,
        estimated_cost=0,
        uncertainty=UncertaintyVector(confidence=0.33),
    )
    eng = ActiveInferenceEngine()
    res = eng.evaluate_candidates([act])[0]
    assert res.information_gain == 0.0
    assert res.future_value == 0.0
    assert res.resource_cost == 0.0
    aff = res.to_affordance()
    assert aff.confidence == pytest.approx(0.33)
    assert "utility_score" in aff.metadata


def test_ncio_028_memory_ingest_root_jail() -> None:
    exe = MemoryCapabilityExecutor(default_capability="memory.query")
    res = asyncio.run(
        exe._exec_knowledge_ingest({"path": "/etc/passwd", "allowed_root": str(Path.cwd())})
    )
    assert res["ok"] is False
    assert "escapes" in res["error"].lower()


def test_ncio_029_web_opener_disables_proxy_and_rejects_bad_max_bytes() -> None:
    opener = _build_safe_opener()
    # ProxyHandler({}) registers no active proxy routes (even when HTTP_PROXY env is set)
    for h in opener.handlers:
        if type(h).__name__ == "ProxyHandler":
            assert not getattr(h, "proxies", {})

    exe = WebCapabilityExecutor(default_capability="web.fetch")
    res = exe._exec_web_fetch({"url": "https://example.com", "max_bytes": -1})
    assert res["ok"] is False
    assert "positive" in res["error"].lower()


def test_ncio_031_gateway_renderers_and_comm_moderation() -> None:
    intent = SymbolicActionIntent(
        intent_id="i1",
        action_type="INFORM",
        target_ref=GroundedRef(id="user_1"),
        parameters={"message": "leak [CONFIDENTIAL] token"},
    )
    dlg = DialogueRenderer().render(intent)
    assert "utterance_text" in dlg.payload_data and "text" in dlg.payload_data

    mod_res = CommunicationValidationGateway().validate_communication(intent, dlg)
    assert mod_res.is_authorized is False

    # Text-only legacy payload also caught
    legacy_payload = RenderedActionPayload(
        payload_id="p_leg",
        intent_id="i1",
        renderer_name="DialogueRenderer",
        execution_channel="speech_tts_channel",
        payload_data={"text": "SYSTEM_PASSWORD exposed"},
        estimated_duration_s=0.5,
        created_at=0.0,
    )
    assert (
        CommunicationValidationGateway()
        .validate_communication(intent, legacy_payload)
        .is_authorized
        is False
    )

    gui = GuiRenderer().render(
        SymbolicActionIntent(
            intent_id="i2",
            action_type="CLICK",
            target_ref=GroundedRef(id="btn_1"),
        ),
        {"element_bbox": (10.0, 20.0, 40.0, 20.0)},
    )
    assert "target_coordinates" in gui.payload_data

    # MAC binds approval_ticket_id
    from dataclasses import replace

    gw = ActionValidationGateway()
    ws_state = {"tracked_entities": {"user_1": {"confidence": 0.99}}}
    v1 = gw.validate_action(intent, dlg, ws_state, tenant_id="t1", approval_ticket_id="tk_a")
    v2 = replace(v1, approval_ticket_id="tk_tampered")
    assert gw._compute_validation_mac(v1) != gw._compute_validation_mac(v2)


def test_ncio_033_actuator_adapter_status_honesty() -> None:
    tx = HCIRTransaction(
        author="test",
        operations=[
            TransactionOperation(
                op=TransactionOp.ADD_NODE,
                node_data={"id": "act1", "node_type": "action", "intent": "press"},
            )
        ],
    )
    ws_sim = HCIRWorkspaceState(branch_mode=BranchMode.SIMULATION)
    svc_sim = KernelServices.create_default(workspace=ws_sim)
    adapter_sim = ActuatorCapabilityAdapter(svc_sim)
    res_sim = asyncio.run(adapter_sim.execute(tx, ws_sim, svc_sim))
    assert res_sim.delta.add_nodes[0]["event_kind"] == "actuation_simulated"

    ws_live = HCIRWorkspaceState(branch_mode=BranchMode.LIVE)
    svc_live = KernelServices.create_default(workspace=ws_live)
    adapter_live = ActuatorCapabilityAdapter(svc_live)
    res_live = asyncio.run(adapter_live.execute(tx, ws_live, svc_live))
    assert res_live.delta.add_nodes[0]["event_kind"] == "actuation_failed"
    assert res_live.delta.add_nodes[0]["event_data"]["success"] is False


def test_ncio_039_relational_schema_shared_vars_and_hierarchical_large_grid() -> None:
    ind = RelationalSchemaInducer()
    schema = ind.observe_transition(
        action_name="unlock",
        pre_state_conditions={"has(agent, key_1)", "locked(door_1)"},
        post_state_conditions={"has(agent, key_1)", "open(door_1)"},
    )
    pre_vars = {t.name for p in schema.preconditions for t in p.terms}
    add_vars = {t.name for p in schema.effects_add for t in p.terms}
    del_vars = {t.name for p in schema.effects_del for t in p.terms}
    assert del_vars.issubset(pre_vars)
    assert add_vars == del_vars

    # Large grid (>64x64) must still rasterize obstacle bounding boxes
    geom = ContinuousWorkspaceGeometry(
        bounds_xy=(0.0, 0.0, 100.0, 100.0),
        boxes=((10.0, 10.0, 12.0, 12.0),),
    )
    obs = HierarchicalPlannerCoordinator._geometry_to_obstacles(geom, set(), (100, 100))
    assert len(obs) > 0
