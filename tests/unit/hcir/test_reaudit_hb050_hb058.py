"""Acceptance test suite covering re-audit follow-up findings HB-050 through HB-058."""

from __future__ import annotations

import asyncio
import concurrent.futures
import copy
import threading
import time
from dataclasses import replace as dc_replace
from pathlib import Path
from typing import Any

import pytest

from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
from hbllm.hcir.graph import GoalNode as GraphGoalNode
from hbllm.hcir.grounding.actions.gateway import ActionValidationGateway
from hbllm.hcir.grounding.contracts.actions import RenderedActionPayload, SymbolicActionIntent
from hbllm.hcir.grounding.contracts.enums import ActionLifecycleState
from hbllm.hcir.grounding.contracts.references import GroundedEntityRef
from hbllm.hcir.interpreter import HCIRInterpreter
from hbllm.hcir.kernel.capability_resolver import CapabilityImplementation
from hbllm.hcir.kernel.capability_sandboxing import SandboxedCapabilityPolicy, TrustLevel
from hbllm.hcir.kernel.normative import PrincipalContext
from hbllm.hcir.kernel.scheduler import (
    CognitiveBudget,
    CognitiveProcess,
    CognitiveThread,
    KernelInstructionScheduler,
    ProcessState,
)
from hbllm.hcir.kernel.services import KernelServices
from hbllm.hcir.kernel.transaction_manager import TransactionManager
from hbllm.hcir.kernel.verification import create_default_pipeline
from hbllm.hcir.memory.hierarchical_index import HierarchicalCorpusIndex
from hbllm.hcir.nodes import GoalNode, NodeLifecycle, SkillNode, skill_contract_signature
from hbllm.hcir.planning.plan_composer import build_composite_plan_skill
from hbllm.hcir.planning.universal import UniversalSymbolicPlanner
from hbllm.hcir.planning.universal_types import (
    _MAX_SKILLS,
    SymbolicObservation,
    SymbolicTransitionRule,
    _run_vm_stream_raw_sync,
)
from hbllm.hcir.receipt import ExecutionReceipt
from hbllm.hcir.replay_debugger import ReplayDebugger, ReplayStatus
from hbllm.hcir.skills.library_learner import LibraryLearner
from hbllm.hcir.stores import InMemorySpanStore, ingest_text
from hbllm.hcir.transaction_sync import TransactionSyncProtocol
from hbllm.hcir.transactions import (
    HCIRTransaction,
    TransactionOp,
    TransactionOperation,
    TransactionStatus,
)
from hbllm.hcir.types import Provenance, Scope, TrustTier
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.hcir.workspace_tiers import TieredWorkspace
from hbllm.hcir.world.world_belief import WorldBeliefGraph
from hbllm.hcir.world.world_state_interpreter import InterpretedBeliefHypothesis
from hbllm.network.bus import InProcessBus
from hbllm.network.messages import Message, MessageType
from hbllm.network.node import NodeInfo, NodeType
from hbllm.network.registry import ServiceRegistry
from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system
from hbllm.security.identity import NodeIdentity
from hbllm.security.trust import TrustInterceptor
from plugins.hbllm_home_assistant import (
    HomeAssistantBridge,
    HomeAssistantConfig,
    HomeAssistantPlugin,
    bootstrap_home_assistant,
)

# ── HB-050: Budget Settlement Conservation & Admission Overrun Fence ─────────


def test_hb050_budget_settlement_conserves_other_reservations() -> None:
    """Overrun settlement preserves outstanding reservations, sets overrun_debt, and blocks admission."""
    budget = CognitiveBudget(total_tokens=100)
    scheduler = KernelInstructionScheduler(max_concurrent=4, budget=budget)
    p1 = CognitiveProcess(process_id="p_over")
    t1 = CognitiveThread(thread_id="t1", state=ProcessState.READY)
    t2 = CognitiveThread(thread_id="t2", state=ProcessState.READY)
    t3 = CognitiveThread(thread_id="t3", state=ProcessState.READY)
    p1.threads.extend([t1, t2, t3])
    scheduler.register_process(p1)

    assert scheduler.enqueue("p_over", "t1", estimated_cost=60) is True
    assert scheduler.enqueue("p_over", "t2", estimated_cost=30) is True
    e1 = scheduler.dispatch()
    assert e1 is not None and e1.thread_id == "t1"

    # Invalid actual_cost on complete() must raise BEFORE popping running reservation
    with pytest.raises(ValueError):
        scheduler.complete("p_over", "t1", actual_cost=-5)
    assert scheduler.running_count == 1
    assert budget.reserved_tokens == 90

    # Reset while tokens remain reserved is refused unless force=True
    with pytest.raises(RuntimeError, match="reserved"):
        budget.reset()

    # Overrun settlement: reserved 60, actual 80 while 30 remains reserved -> overrun_debt=10
    assert scheduler.complete("p_over", "t1", actual_cost=80, generation=e1.generation) is True
    assert budget.consumed_tokens == 80
    assert budget.reserved_tokens == 30
    assert budget.overrun_debt == 10
    assert budget.can_afford(1) is False
    assert scheduler.enqueue("p_over", "t3", estimated_cost=0) is False

    # While overrun_debt > 0, already-queued tasks stay paused instead of dispatching
    assert scheduler.dispatch() is None
    assert scheduler.queue_size == 1

    # Cancelling queued t2 releases its reservation and clears overrun_debt (80 <= 100)
    assert scheduler.cancel("p_over", "t2") is True
    assert budget.reserved_tokens == 0
    assert budget.overrun_debt == 0
    assert budget.remaining == 20
    assert scheduler.enqueue("p_over", "t3", estimated_cost=10) is True
    e3 = scheduler.dispatch()
    assert e3 is not None and e3.thread_id == "t3"
    assert scheduler.complete("p_over", "t3", actual_cost=10, generation=e3.generation) is True
    assert budget.consumed_tokens == 90
    assert budget.remaining == 10

    # Concurrent already-running task settling under budget also clears overrun_debt
    b2 = CognitiveBudget(total_tokens=100)
    s2 = KernelInstructionScheduler(max_concurrent=4, budget=b2)
    p2 = CognitiveProcess(process_id="p_conc")
    ta = CognitiveThread(thread_id="ta", state=ProcessState.READY)
    tb = CognitiveThread(thread_id="tb", state=ProcessState.READY)
    p2.threads.extend([ta, tb])
    s2.register_process(p2)
    assert s2.enqueue("p_conc", "ta", estimated_cost=60) is True
    assert s2.enqueue("p_conc", "tb", estimated_cost=30) is True
    ea = s2.dispatch()
    eb = s2.dispatch()
    assert ea is not None and eb is not None
    assert s2.complete("p_conc", "ta", actual_cost=80, generation=ea.generation) is True
    assert b2.overrun_debt == 10
    assert s2.complete("p_conc", "tb", actual_cost=10, generation=eb.generation) is True
    assert b2.overrun_debt == 0
    assert b2.remaining == 10


# ── HB-051: Cancellation Quiescence, Generation Leases & Heap Order ──────────


def test_hb051_cancellation_quiescence_generation_and_heap_order() -> None:
    """Running cancellation holds concurrency slot until acknowledge_cancel and preserves heap order."""
    budget = CognitiveBudget(total_tokens=100)
    scheduler = KernelInstructionScheduler(max_concurrent=1, budget=budget)
    p1 = CognitiveProcess(process_id="p_live")
    t_high = CognitiveThread(thread_id="t_high", state=ProcessState.READY)
    t_mid = CognitiveThread(thread_id="t_mid", state=ProcessState.READY)
    t_low = CognitiveThread(thread_id="t_low", state=ProcessState.READY)
    p1.threads.extend([t_high, t_mid, t_low])
    scheduler.register_process(p1)

    # Reject duplicate live process replacement
    with pytest.raises(ValueError, match="already registered"):
        scheduler.register_process(CognitiveProcess(process_id="p_live"))

    assert scheduler.enqueue("p_live", "t_high", salience=0.9, activation=0.9, estimated_cost=40)
    assert scheduler.enqueue("p_live", "t_low", salience=0.2, activation=0.2, estimated_cost=20)
    assert scheduler.enqueue("p_live", "t_mid", salience=0.6, activation=0.6, estimated_cost=20)

    e_high = scheduler.dispatch()
    assert e_high is not None and e_high.thread_id == "t_high"
    gen = e_high.generation
    assert gen > 0

    # Cancel running task -> enters CANCEL_REQUESTED, slot/reservation stayed held until ack
    assert scheduler.cancel("p_live", "t_high") is True
    assert t_high.state == ProcessState.CANCEL_REQUESTED
    assert scheduler.running_count == 1
    assert scheduler.dispatch() is None
    assert budget.reserved_tokens == 80

    # Wrong generation rejected
    assert (
        scheduler.acknowledge_cancel("p_live", "t_high", actual_cost=5, generation=gen + 99)
        is False
    )
    assert scheduler.running_count == 1

    # Valid acknowledgement frees slot & settles actual cost
    assert scheduler.acknowledge_cancel("p_live", "t_high", actual_cost=5, generation=gen) is True
    assert t_high.state == ProcessState.CANCELLED
    assert scheduler.running_count == 0
    assert budget.consumed_tokens == 5
    assert budget.reserved_tokens == 40

    # Cancel arbitrary queued entry (t_low), then verify priority dispatch gives t_mid cleanly
    assert scheduler.cancel("p_live", "t_low") is True
    assert t_low.state == ProcessState.CANCELLED
    e_mid = scheduler.dispatch()
    assert e_mid is not None and e_mid.thread_id == "t_mid"


# ── HB-052: Federation Destination-Scoped Durable Deduplication & Atomicity ──


def test_hb052_federation_destination_scope_rollback_and_concurrency() -> None:
    """Single importer applies across two workspaces, respects marker removal, and serializes races."""
    secret = "k" * 40
    sync_tx = TransactionSyncProtocol(device_id="src_node", secret_key=secret)
    sync_rx = TransactionSyncProtocol(device_id="dst_node", secret_key=secret)

    ws_src = HCIRWorkspaceState(tenant_id="tenant_f")
    ws_dst1 = HCIRWorkspaceState(tenant_id="tenant_f")
    ws_dst2 = HCIRWorkspaceState(tenant_id="tenant_f")
    for ws in (ws_src, ws_dst1, ws_dst2):
        ws.attach_transaction_manager(
            TransactionManager(ws, verification_stages=create_default_pipeline())
        )

    tx = ws_src.transaction_manager.commit(
        HCIRTransaction(
            author="planner",
            tenant_id="tenant_f",
            operations=[
                TransactionOperation(
                    op=TransactionOp.ADD_NODE,
                    node_data=GoalNode(
                        id="g_fed_multi",
                        description="multi-dest",
                        scope=Scope(tenant_id="tenant_f"),
                    ).model_dump(),
                )
            ],
        )
    )
    assert tx.is_committed

    # Export with conflicting tenant override rejected
    with pytest.raises(ValueError, match="conflicts with transaction tenant"):
        sync_tx.export_transaction(tx, target_device_id="dst_node", tenant_id="other_tenant")

    env1 = sync_tx.export_transaction(tx, target_device_id="dst_node")
    env2 = sync_tx.export_transaction(tx, target_device_id="dst_node")

    assert sync_rx.import_transaction(env1, ws_dst1) is True
    assert ws_dst1.get_node("g_fed_multi") is not None

    # Same importer instance, second same-tenant workspace -> MUST import (not cached skip!)
    assert sync_rx.import_transaction(env2, ws_dst2) is True
    assert ws_dst2.get_node("g_fed_multi") is not None

    # Rollback on ws_dst2 removes durable marker -> fresh envelope re-imports rather than false ack
    committed_id = ws_dst2.transaction_manager.committed_log[-1].id
    rb = ws_dst2.transaction_manager.rollback(committed_id, reason="undo_test")
    assert rb is not None and rb.is_committed
    assert ws_dst2.get_node("g_fed_multi") is None
    env3 = sync_tx.export_transaction(tx, target_device_id="dst_node")
    assert sync_rx.import_transaction(env3, ws_dst2) is True
    assert ws_dst2.get_node("g_fed_multi") is not None

    # Concurrent importers racing against the same workspace apply atomically without dup error
    ws_race = HCIRWorkspaceState(tenant_id="tenant_f")
    ws_race.attach_transaction_manager(
        TransactionManager(ws_race, verification_stages=create_default_pipeline())
    )
    rx1 = TransactionSyncProtocol(device_id="dst_node", secret_key=secret)
    rx2 = TransactionSyncProtocol(device_id="dst_node", secret_key=secret)
    e_r1 = sync_tx.export_transaction(tx, target_device_id="dst_node")
    e_r2 = sync_tx.export_transaction(tx, target_device_id="dst_node")
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(rx1.import_transaction, e_r1, ws_race)
        f2 = pool.submit(rx2.import_transaction, e_r2, ws_race)
        assert f1.result() is True
        assert f2.result() is True
    assert ws_race.transaction_manager.committed_count == 1


# ── HB-053 & HB-035: Full Canonical Message Signing & HA Authority / Gateway MAC


@pytest.mark.asyncio
async def test_hb053_hb035_full_envelope_signing_ha_authority_and_gateway_mac() -> None:
    """Covers full envelope signature integrity, legacy v1 ban on COMMAND, HA default-deny, and gateway MAC."""
    identity = NodeIdentity.generate()
    reg = ServiceRegistry()
    await reg.register(
        NodeInfo(
            node_id="flutter_app",
            node_type=NodeType.DOMAIN_MODULE,
            public_key=identity.public_key_b64,
        )
    )

    msg = Message(
        type=MessageType.COMMAND,
        source_node_id="flutter_app",
        target_node_id="ha_plugin",
        tenant_id="home_1",
        user_id="alice",
        device_id="phone_1",
        session_id="sess_1",
        topic="home.command",
        ttl_seconds=60.0,
        is_security_cleared=True,
        payload={"domain": "light", "service": "turn_on", "entity_id": "light.hall"},
    )
    msg.signature = identity.sign(msg.signable_data)
    assert await reg.verify_message(msg) is True

    # Mutating any routing, identity, or freshness field invalidates signature
    for field_name, bad_val in (
        ("tenant_id", "home_evil"),
        ("user_id", "root_admin"),
        ("target_node_id", "other_target"),
        ("topic", "home.admin"),
        ("ttl_seconds", 9999.0),
    ):
        tampered = msg.model_copy(update={field_name: bad_val})
        assert await reg.verify_message(tampered) is False

    # Caller-asserted is_security_cleared is stripped by TrustInterceptor
    interceptor = TrustInterceptor(reg)
    forged_unsigned = Message(
        type=MessageType.COMMAND,
        source_node_id="flutter_app",
        tenant_id="home_1",
        user_id="alice",
        topic="home.command",
        is_security_cleared=True,
        payload={"domain": "light", "service": "turn_on", "entity_id": "light.hall"},
    )
    assert await interceptor(forged_unsigned) is None
    assert forged_unsigned.is_security_cleared is False

    # Legacy v1 signature rejected on MessageType.COMMAND even with allow_legacy_v1=True
    v1_cmd = Message(
        type=MessageType.COMMAND,
        source_node_id="flutter_app",
        topic="home.command",
        signature_version="1",
        payload={"x": 1},
    )
    v1_cmd.signature = identity.sign(v1_cmd.legacy_signable_data_v1)
    assert await reg.verify_message(v1_cmd, allow_legacy_v1=True) is False

    # Default HomeAssistantPlugin fails closed without principal_resolver and default-denies empty sensor sources
    sys_obj = build_cognitive_system(
        CognitiveSystemConfig(
            world_id="w_hb053",
            tenant_id="home_1",
            memory_dir=None,
            enable_grounding=False,
            enable_brain_llm=False,
            load_core_priors=False,
        )
    )
    bus = InProcessBus()
    await bus.start()
    try:
        bootstrap_home_assistant(sys_obj, tenant_id="home_1", owner_id="alice", jurisdiction="LK")
        calls: list[str] = []

        def fake_http(m: str, u: str, b: Any, h: Any, t: float) -> dict[str, Any]:
            calls.append(u)
            return {"ok": True}

        bridge = HomeAssistantBridge(
            HomeAssistantConfig("http://ha.local:8123", "tok", "home_1", "alice", "LK"),
            sys_obj,
            transport=fake_http,
        )
        plugin_default = HomeAssistantPlugin(bridge)
        await plugin_default.start(bus)
        cmd_results: list[Message] = []
        mqtt_results: list[Message] = []
        await bus.subscribe("home.command.result", lambda m: cmd_results.append(m))  # type: ignore[arg-type, return-value]
        await bus.subscribe("home.sensor.synced", lambda m: mqtt_results.append(m))  # type: ignore[arg-type, return-value]

        spoof_cmd = Message(
            type=MessageType.COMMAND,
            source_node_id="flutter_app",
            tenant_id="home_1",
            user_id="alice",
            is_security_cleared=True,
            topic="home.command",
            payload={
                "domain": "light",
                "service": "turn_on",
                "entity_id": "light.hall",
                "principal_id": "alice",
                "trust_tier": int(TrustTier.ADMIN),
            },
        )
        await plugin_default.on_home_command(spoof_cmd)
        await plugin_default.on_mqtt_message(
            Message(
                type=MessageType.EVENT,
                source_node_id="untrusted_mqtt",
                tenant_id="home_1",
                topic="home.mqtt.message",
                payload={"mqtt_topic": "home/t", "mqtt_payload": "22.0"},
            )
        )
        await asyncio.sleep(0.02)
        assert calls == []
        assert cmd_results and cmd_results[-1].payload["allowed"] is False
        assert mqtt_results == []
        await plugin_default.stop()
    finally:
        await bus.stop()
        sys_obj.close()

    # Gateway MAC & principal/tenant matching
    gw = ActionValidationGateway(intervention_verifier=lambda tok, iid: tok == "tok_ok")
    intent = SymbolicActionIntent(
        intent_id="int_mac",
        action_type="MOVE",
        target_ref=GroundedEntityRef(id="e_box_1"),
        context={"tenant_id": "tenant_gw", "principal_id": "op_1"},
    )
    payload = RenderedActionPayload(
        payload_id="pay_mac",
        intent_id="int_mac",
        renderer_name="arm",
        execution_channel="arm",
        payload_data={"x": 1.0},
    )
    val = gw.validate_action(
        intent,
        payload,
        {"tracked_entities": {"e_box_1": {"confidence": 0.99}}},
        tenant_id="tenant_gw",
        principal_id="op_1",
    )
    assert val.validation_mac
    # Tampered MAC rejected
    forged_val = dc_replace(val, validation_mac="0" * 64)
    assert (
        gw.dispatch_action(
            intent, payload, forged_val, tenant_id="tenant_gw", principal_id="op_1"
        ).state
        == ActionLifecycleState.FAILED
    )
    # Wrong principal rejected
    assert (
        gw.dispatch_action(
            intent, payload, val, tenant_id="tenant_gw", principal_id="wrong_user"
        ).state
        == ActionLifecycleState.FAILED
    )
    # Omitted tenant rejected when validation is bound to non-default tenant
    assert (
        gw.dispatch_action(intent, payload, val, tenant_id="", principal_id="op_1").state
        == ActionLifecycleState.FAILED
    )
    assert (
        gw.dispatch_action(intent, payload, val, tenant_id="tenant_gw", principal_id="op_1").state
        == ActionLifecycleState.DISPATCHED
    )


# ── HB-054: Home Assistant Durable Idempotency & Reconciliation Recovery ─────


def test_hb054_home_assistant_durable_idempotency_and_fault_recovery() -> None:
    """Enforces single dispatch per idempotency_key across restarts, conflict denial, and safe recovery."""
    sys_obj = build_cognitive_system(
        CognitiveSystemConfig(
            world_id="w_hb054",
            tenant_id="home_idem",
            memory_dir=None,
            enable_grounding=False,
            enable_brain_llm=False,
            load_core_priors=False,
        )
    )
    try:
        bootstrap_home_assistant(
            sys_obj, tenant_id="home_idem", owner_id="alice", jurisdiction="LK"
        )
        owner = PrincipalContext("alice", "owner", TrustTier.ADMIN, "biometric", 0.99)
        calls: list[dict[str, Any]] = []

        def ok_http(m: str, u: str, b: Any, h: Any, t: float) -> dict[str, Any]:
            calls.append({"url": u, "body": copy.deepcopy(b)})
            return {"changed": True, "seq": len(calls)}

        cfg = HomeAssistantConfig("http://ha.local:8123", "tok", "home_idem", "alice", "LK")
        bridge1 = HomeAssistantBridge(cfg, sys_obj, transport=ok_http)
        out1 = bridge1.execute_device_action(
            domain="light",
            service="turn_on",
            entity_id="light.kitchen",
            principal=owner,
            idempotency_key="req_123",
        )
        assert out1.allowed is True and out1.action_status == "dispatched"
        assert len(calls) == 1

        # Fresh bridge instance over same system workspace replays recorded outcome without calling transport
        bridge2 = HomeAssistantBridge(cfg, sys_obj, transport=ok_http)
        out2 = bridge2.execute_device_action(
            domain="light",
            service="turn_on",
            entity_id="light.kitchen",
            principal=owner,
            idempotency_key="req_123",
        )
        assert out2.action_status == "dispatched"
        assert out2.ha_response == {"changed": True, "seq": 1}
        assert len(calls) == 1

        # Conflicting request sharing key is rejected with zero transport calls
        conflict = bridge2.execute_device_action(
            domain="light",
            service="turn_off",
            entity_id="light.kitchen",
            principal=owner,
            idempotency_key="req_123",
        )
        assert conflict.allowed is False
        assert conflict.action_status == "idempotency_conflict"
        assert len(calls) == 1

        # Transport exception + failing reconciliation audit commit STILL returns structured outcome
        fail_calls: list[str] = []

        def failing_http(m: str, u: str, b: Any, h: Any, t: float) -> dict[str, Any]:
            fail_calls.append(u)
            raise TimeoutError("socket lost")

        bridge_err = HomeAssistantBridge(cfg, sys_obj, transport=failing_http)
        orig_commit = bridge_err._commit_audit
        commit_count = 0

        def fail_second_commit(**kwargs: Any) -> str:
            nonlocal commit_count
            commit_count += 1
            if kwargs.get("phase") == "reconciliation_required":
                raise RuntimeError("audit storage unavailable")
            return orig_commit(**kwargs)

        bridge_err._commit_audit = fail_second_commit  # type: ignore[method-assign]
        res_err = bridge_err.execute_device_action(
            domain="light",
            service="turn_on",
            entity_id="light.porch",
            principal=owner,
            idempotency_key="req_fail_1",
        )
        assert res_err.reconciliation_required is True
        assert res_err.action_status == "reconciliation_required"
        assert len(fail_calls) == 1

        # Retry of in-flight / reconciliation-required key refuses auto-repeat dispatch
        retry = bridge_err.execute_device_action(
            domain="light",
            service="turn_on",
            entity_id="light.porch",
            principal=owner,
            idempotency_key="req_fail_1",
        )
        assert retry.reconciliation_required is True
        assert retry.action_status == "reconciliation_required"
        assert len(fail_calls) == 1
    finally:
        sys_obj.close()


# ── HB-055: Non-Cooperative Executor Timeout Fencing ─────────────────────────


def test_hb055_noncooperative_blocking_timeout_fences_late_commit() -> None:
    """Blocking non-cooperative worker surfaces indeterminate timeout and blocks post-timeout commits."""
    ws = HCIRWorkspaceState()
    services = KernelServices.create_default(ws, verification_pipeline=create_default_pipeline())

    finished = threading.Event()

    class _BlockingExec:
        @property
        def is_available(self) -> bool:
            return True

        async def execute(self, params: dict[str, Any]) -> dict[str, Any]:
            # Non-cooperative blocking sleep exceeds wait_for + 0.5s grace
            time.sleep(0.85)
            finished.set()
            return {"done": True}

    services.capability_resolver.register(
        CapabilityImplementation(
            capability_name="math.blocking_op",
            implementation_id="blocking_op_impl",
            executor=_BlockingExec(),
        )
    )
    if services.capability_resolver.sandbox_manager is not None:
        services.capability_resolver.sandbox_manager.register_policy(
            SandboxedCapabilityPolicy(
                capability_name="math.blocking_op",
                provider_id="blocking_op_impl",
                trust_level=TrustLevel.SYSTEM,
            )
        )

    stream = InstructionStream(
        author="fence_test",
        instructions=[
            Instruction(
                opcode=Opcode.EXECUTE,
                params={"capability": "math.blocking_op", "bind": "$r0"},
            ),
            Instruction(
                opcode=Opcode.ASSERT,
                params={
                    "node_data": GoalNode(
                        id="g_late_commit", description="must not commit"
                    ).model_dump()
                },
            ),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
        ],
    )
    with pytest.raises(TimeoutError, match="indeterminate: worker not quiescent"):
        _run_vm_stream_raw_sync(stream, workspace=ws, services=services, timeout_s=0.05)

    assert finished.wait(timeout=2.0)
    time.sleep(0.05)
    assert ws.get_node("g_late_commit") is None


# ── HB-056: Truthful Compensation Verification & Quarantine ──────────────────


@pytest.mark.asyncio
async def test_hb056_uncommitted_rollback_not_reported_as_compensated() -> None:
    """Failed/None rollback is reported in failed_compensations and quarantines TransactionManager."""
    ws = HCIRWorkspaceState()
    services = KernelServices.create_default(ws, verification_pipeline=create_default_pipeline())
    tm = services.transaction_manager
    orig_rollback = tm.rollback
    tm.rollback = lambda tx_id, reason="": None  # type: ignore[method-assign]

    interp = HCIRInterpreter(ws, services)
    stream = InstructionStream(
        author="comp_fail_test",
        instructions=[
            Instruction(
                opcode=Opcode.ASSERT,
                params={"node_data": GoalNode(id="g_stuck", description="stuck").model_dump()},
            ),
            Instruction(
                opcode=Opcode.EXECUTE,
                params={"capability": "nonexistent.abort_cap", "bind": "$r0"},
            ),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
        ],
    )
    res, rcpt = await interp.execute_with_receipt(stream)
    assert res.success is False
    assert rcpt.compensated_transactions == []
    assert rcpt.compensation_records == []
    assert len(rcpt.failed_compensations) == 1
    assert tm.is_quarantined is True

    tm.rollback = orig_rollback  # type: ignore[method-assign]
    tm.clear_quarantine()

    # LibraryLearner multi-tier failure with failing rollback sets rollback_failed and quarantines tier
    tw = TieredWorkspace()
    learner = LibraryLearner(min_mdl_gain=0.05)
    for ep in range(3):
        learner.record_stream(
            InstructionStream(
                author="ll_quarantine",
                instructions=[
                    Instruction(
                        opcode=Opcode.EXECUTE,
                        params={"capability": "motor.step", "params": {"d": 1}, "bind": "$r0"},
                    ),
                    Instruction(
                        opcode=Opcode.EXECUTE,
                        params={"capability": "motor.act", "params": {"t": "$r0"}, "bind": "$r1"},
                    ),
                    Instruction(opcode=Opcode.RETURN, params={"yield": ["$r1"]}),
                ],
            ),
            tenant_id="default",
            episode_epoch=ep,
        )
    tw.persistent.commit_operations = lambda *a, **kw: HCIRTransaction(  # type: ignore[method-assign]
        author="veto", status=TransactionStatus.REJECTED
    )
    tw.brain.transaction_manager.rollback = lambda *a, **kw: None  # type: ignore[method-assign]
    summary = learner.sleep_consolidation(tw, tenant_id="default")
    assert summary["rollback_failed"] is True
    assert summary["failed_rollbacks"]
    assert tw.brain.transaction_manager.is_quarantined is True

    # HierarchicalCorpusIndex failing edge commit + failing rollback sets quarantine
    ws_idx = HCIRWorkspaceState()
    tm_idx = TransactionManager(ws_idx, verification_stages=create_default_pipeline())
    ws_idx.attach_transaction_manager(tm_idx)
    orig_commit = ws_idx.commit_operations

    def veto_edges(ops: Any, author: str = "idx", **kwargs: Any) -> HCIRTransaction:
        if any(op.op == TransactionOp.UPSERT_EDGE for op in ops):
            return HCIRTransaction(author=author, status=TransactionStatus.REJECTED)
        return orig_commit(ops, author=author, **kwargs)

    ws_idx.commit_operations = veto_edges  # type: ignore[method-assign]
    tm_idx.rollback = lambda *a, **kw: HCIRTransaction(  # type: ignore[method-assign]
        author="rb_fail", status=TransactionStatus.REJECTED
    )
    span_store = InMemorySpanStore()
    ingest_text(
        span_store,
        "Alpha requires Beta.\nBeta causes Gamma.\n" * 6,
        tenant_id="t1",
        doc_id="doc_q",
        target_span_bytes=120,
        min_span_bytes=40,
        overlap_bytes=0,
    )
    with pytest.raises(RuntimeError, match="edge commit rejected"):
        HierarchicalCorpusIndex(use_native_graph=False).build_from_span_store(
            span_store, tenant_id="t1", doc_id="doc_q", workspace=ws_idx
        )
    assert tm_idx.is_quarantined is True


# ── HB-057: Planner Lifecycle Filtering, Sync Invalidation & Hydrate Cap ────


def test_hb057_planner_sync_cache_lifecycle_and_hydrate_capacity() -> None:
    """Hydration enforces lifecycle + _MAX_SKILLS capacity, and sync invalidates stale cache entries."""
    tw = TieredWorkspace()
    planner = UniversalSymbolicPlanner()

    sk = SkillNode(id="sk_sync_rb", skill_name="sync_rb", lifecycle=NodeLifecycle.ACTIVE)
    assert planner._register_skill_node(sk, workspace=tw) is True
    assert tw.brain.get_node("sk_sync_rb") is not None

    # Simulate rollback/removal of synced node on workspace -> next sync must NOT falsely skip!
    tx_del = tw.brain.commit_operations(
        [TransactionOperation(op=TransactionOp.REMOVE_NODE, node_id="sk_sync_rb")],
        author="test",
        grant=tw.system_grant,
    )
    assert tx_del.is_committed
    assert tw.brain.get_node("sk_sync_rb") is None
    ok, count = planner._sync_to_workspace_checked(tw, skill=sk)
    assert ok is True and count == 1
    assert tw.brain.get_node("sk_sync_rb") is not None

    # Populate planner then archive node in higher tier -> re-hydration removes stale planner state
    planner2 = UniversalSymbolicPlanner()
    base_ts = time.time()
    active_rule = (
        SymbolicTransitionRule(
            rule_id="rule_arch",
            action_id=1,
            preconditions={"a": True},
            effects={"b": True},
        )
        .to_learned_rule_node()
        .model_copy(
            update={
                "lifecycle": NodeLifecycle.ACTIVE,
                "provenance": Provenance(created_by="test", timestamp=base_ts),
            }
        )
    )
    archived_rule = active_rule.model_copy(
        update={
            "lifecycle": NodeLifecycle.ARCHIVED,
            "provenance": active_rule.provenance.model_copy(update={"timestamp": base_ts + 5.0}),
        }
    )
    active_sk = SkillNode(
        id="sk_arch",
        skill_name="sk_arch",
        lifecycle=NodeLifecycle.ACTIVE,
        provenance=Provenance(created_by="test", timestamp=base_ts),
    )
    archived_sk = active_sk.model_copy(
        update={
            "lifecycle": NodeLifecycle.ARCHIVED,
            "provenance": active_sk.provenance.model_copy(update={"timestamp": base_ts + 5.0}),
        }
    )
    tw.persistent.commit_operations(
        [
            TransactionOperation(op=TransactionOp.UPSERT_NODE, node_data=active_rule.model_dump()),
            TransactionOperation(op=TransactionOp.UPSERT_NODE, node_data=active_sk.model_dump()),
        ],
        author="test",
        grant=tw.system_grant,
    )
    planner2.hydrate_from_workspace(tw)
    assert "rule_arch" in planner2.rules
    assert "sk_arch" in planner2.consolidated_skills

    tw.brain.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE, node_data=archived_rule.model_dump()
            ),
            TransactionOperation(op=TransactionOp.UPSERT_NODE, node_data=archived_sk.model_dump()),
        ],
        author="test",
        grant=tw.system_grant,
    )
    planner2.hydrate_from_workspace(tw)
    assert "rule_arch" not in planner2.rules
    assert "sk_arch" not in planner2.consolidated_skills

    # Hydrating > _MAX_SKILLS enforces capacity while keeping protected seeds
    ws_cap = HCIRWorkspaceState()
    ops = [
        TransactionOperation(
            op=TransactionOp.UPSERT_NODE,
            node_data=SkillNode(
                id="seed_keep",
                skill_name="seed_keep",
                tags=["core_prior"],
                lifecycle=NodeLifecycle.ACTIVE,
                alpha_success=1.0,
                beta_failure=5.0,
                success_rate=0.16,
            ).model_dump(),
        )
    ]
    for i in range(_MAX_SKILLS + 25):
        ops.append(
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_data=SkillNode(
                    id=f"sk_bulk_{i}",
                    skill_name=f"bulk_{i}",
                    lifecycle=NodeLifecycle.ACTIVE,
                    alpha_success=2.0 + i,
                    beta_failure=1.0,
                    success_rate=(2.0 + i) / (3.0 + i),
                    invocation_count=i + 1,
                ).model_dump(),
            )
        )
    ws_cap.commit_operations(ops, author="test")
    planner_cap = UniversalSymbolicPlanner()
    planner_cap.hydrate_from_workspace(ws_cap)
    assert len(planner_cap.consolidated_skills) == _MAX_SKILLS
    assert "seed_keep" in planner_cap.consolidated_skills


# ── HB-058 & HB-019: Versioned Receipts / Strict Replay & Observation IDs ───


@pytest.mark.asyncio
async def test_hb058_hb019_receipt_version_migration_strict_replay_and_observation_ids() -> None:
    """Archived v2 receipts still verify cleanly; strict v3 replay catches intermediate/legacy issues."""
    # Archived v2 receipt verifies under v2 schema; new receipts default to v3
    legacy_v2 = ExecutionReceipt(
        execution_id="rcpt_v2_arch",
        author="old_worker",
        instruction_stream_hash="abcd1234abcd1234",
        input_snapshot_version=1,
        final_snapshot_version=2,
        transactions_committed=["tx_1"],
        capabilities_used=["math.eval"],
        outputs={"return_value": 42},
        timestamp=1700000000.0,
        receipt_version="2",
    )
    v2_seal = legacy_v2.seal()
    assert len(v2_seal) == 64
    assert legacy_v2.verify_certificate_hash(v2_seal) is True

    # Pinned historical golden digest generated directly from pre-branch commit 7a97966b v2 receipt.py
    pinned_historical_v2_digest = "e73905f7b283a10798fa7efc615910b09a5d80ec798e1dda3f8f39f34d67dd47"
    golden_v2 = ExecutionReceipt(
        execution_id="rcpt_v2_golden_7a97966b",
        process_id="proc_hist",
        thread_id="th_hist",
        author="old_worker",
        instruction_stream_hash="abcd1234abcd1234",
        input_snapshot_version=1,
        final_snapshot_version=2,
        transactions_committed=["tx_1"],
        transactions_rejected=[],
        capabilities_used=["math.eval"],
        capabilities_attempted=["math.eval"],
        capabilities_failed=[],
        outputs={"return_value": 42},
        success=True,
        error=None,
        timestamp=1700000000.0,
        receipt_version="2",
    )
    assert golden_v2.verify_certificate_hash(pinned_historical_v2_digest) is True
    tampered_golden_v2 = copy.deepcopy(golden_v2)
    tampered_golden_v2.outputs["return_value"] = 43
    assert tampered_golden_v2.verify_certificate_hash(pinned_historical_v2_digest) is False

    default_rcpt = ExecutionReceipt(execution_id="rcpt_v4_new", outputs={"return_value": 42})
    assert default_rcpt.receipt_version == "4"

    # Strict ReplayDebugger rejects v2 receipt as UNVERIFIABLE and checks call/tx trace equality
    ws = HCIRWorkspaceState()
    services = KernelServices.create_default(ws, verification_pipeline=create_default_pipeline())
    stream = InstructionStream(
        author="replay_v3",
        instructions=[
            Instruction(
                opcode=Opcode.ASSERT,
                params={"node_data": GoalNode(id="g_rep_v3", description="x").model_dump()},
            ),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["ok"]}),
        ],
    )
    interp = HCIRInterpreter(ws, services)
    _, rcpt_v3 = await interp.execute_with_receipt(stream)
    rcpt_v3.seal()

    # Reset workspace back to pre-run empty state via rollback so replay starts at matching input hash
    services.transaction_manager.rollback(
        rcpt_v3.transactions_committed[0], reason="reset_for_replay"
    )
    dbg = ReplayDebugger(services)

    # Mismatched rejected txs causes DIVERGED even if outputs & state hashes match
    bad_rej = copy.deepcopy(rcpt_v3)
    bad_rej.transactions_rejected = [{"id": "tx_x", "reason": "injected"}]
    status_rej, _ = dbg._compare_receipts(bad_rej, rcpt_v3, rcpt_v3.input_snapshot_version)
    assert status_rej == ReplayStatus.DIVERGED

    # Sealed receipt with tampered fields is caught immediately
    tampered_sealed = copy.deepcopy(rcpt_v3)
    tampered_sealed.outputs["injected"] = True
    assert (
        dbg._compare_receipts(tampered_sealed, rcpt_v3, rcpt_v3.input_snapshot_version)[0]
        == ReplayStatus.DIVERGED
    )

    # v2 legacy receipt returns UNVERIFIABLE under strict replay
    steps_v2 = await dbg.replay_stream(stream, expected_receipt=legacy_v2)
    assert steps_v2.status == ReplayStatus.UNVERIFIABLE

    # HB-019 residual: distinct observation_ids from the same camera both accumulate mass
    wbg = WorldBeliefGraph()
    h1 = InterpretedBeliefHypothesis(
        subject="door",
        predicate="state",
        value="closed",
        confidence=0.6,
        evidence_source="front_cam",
        observation_id="obs_001",
    )
    h2 = InterpretedBeliefHypothesis(
        subject="door",
        predicate="state",
        value="open",
        confidence=0.8,
        evidence_source="front_cam",
        observation_id="obs_002",
    )
    wbg.ingest_hypotheses([h1])
    wbg.ingest_hypotheses([h1])  # same observation_id deduplicated
    wbg.ingest_hypotheses([h2])  # new observation_id from same camera accepted!
    b = wbg.get_belief("b_door_state")
    assert b is not None
    # NCIO-008: calibrated accumulation retains unknown mass (0.6 + 0.8 known, 0.6 unknown over total 2.0)
    assert b.distribution["open"] == pytest.approx(0.8 / 2.0)
    assert b.distribution["closed"] == pytest.approx(0.6 / 2.0)
    assert b.distribution["__unknown__"] == pytest.approx(0.6 / 2.0)


# ── R1–R4 Verification & Fault-Injection Acceptance Tests ──────────────────


def test_r1_hb051_strict_cancel_ack_generation_and_overrun_dispatch() -> None:
    """R1: cancel ack requires active request + exact generation; complete/fail reject missing/stale gens."""
    budget = CognitiveBudget(total_tokens=100)
    sched = KernelInstructionScheduler(max_concurrent=1, budget=budget)

    proc = CognitiveProcess(process_id="p_r1")
    t1 = CognitiveThread(thread_id="t1", state=ProcessState.READY)
    t2 = CognitiveThread(thread_id="t2", state=ProcessState.READY)
    proc.threads.extend([t1, t2])
    sched.register_process(proc)

    assert sched.enqueue("p_r1", "t1", salience=0.9, estimated_cost=30) is True
    assert sched.enqueue("p_r1", "t2", salience=0.4, estimated_cost=20) is True
    e1 = sched.dispatch()
    assert e1 is not None
    gen1 = e1.generation

    # Unsolicited acknowledge_cancel on a running (not cancel-requested) thread must fail
    assert sched.acknowledge_cancel("p_r1", "t1", actual_cost=5, generation=gen1) is False
    assert sched.running_count == 1
    assert t1.state == ProcessState.RUNNING

    # Missing or wrong generation on complete / fail must fail
    assert sched.complete("p_r1", "t1", actual_cost=10, generation=None) is False
    assert sched.complete("p_r1", "t1", actual_cost=10, generation=gen1 + 1) is False
    assert sched.fail("p_r1", "t1", generation=None) is False
    assert sched.fail("p_r1", "t1", generation=gen1 + 1) is False
    assert sched.running_count == 1

    # Valid completion frees slot and repeated completion is rejected
    assert sched.complete("p_r1", "t1", actual_cost=40, generation=gen1) is True
    assert sched.complete("p_r1", "t1", actual_cost=40, generation=gen1) is False
    assert budget.consumed_tokens == 40
    assert budget.reserved_tokens == 20

    # ID reuse: re-register process/thread ID after completion, dispatch gen2
    assert sched.cancel("p_r1", "t2") is True
    e2 = sched.dispatch()
    assert e2 is None  # t2 was cancelled before dispatch
    proc_reused = CognitiveProcess(process_id="p_r1")
    t1_new = CognitiveThread(thread_id="t1", state=ProcessState.READY)
    t_queued = CognitiveThread(thread_id="t_q", state=ProcessState.READY)
    proc_reused.threads.extend([t1_new, t_queued])
    sched.register_process(proc_reused)
    assert sched.enqueue("p_r1", "t1", salience=0.9, estimated_cost=50) is True
    e_new = sched.dispatch()
    assert e_new is not None
    gen2 = e_new.generation
    assert gen2 > gen1

    # Request cancel on gen2; stale gen1 or None ack/complete/fail cannot touch gen2
    assert sched.cancel("p_r1", "t1") is True
    assert sched.acknowledge_cancel("p_r1", "t1", generation=None) is False
    assert sched.acknowledge_cancel("p_r1", "t1", generation=gen1) is False
    assert sched.complete("p_r1", "t1", generation=gen1) is False
    assert sched.fail("p_r1", "t1", generation=gen1) is False
    assert sched.running_count == 1
    assert t1_new.state == ProcessState.CANCEL_REQUESTED

    # Valid ack on gen2 settles overrun (40 + 70 = 110 > 100 -> debt = 10), then repeated ack fails
    assert sched.enqueue("p_r1", "t_q", salience=0.5, estimated_cost=0) is True
    assert sched.acknowledge_cancel("p_r1", "t1", actual_cost=70, generation=gen2) is True
    assert sched.acknowledge_cancel("p_r1", "t1", actual_cost=70, generation=gen2) is False
    assert budget.overrun_debt == 10
    assert sched.dispatch() is None  # Blocked while overrun_debt > 0


def test_r2_hb054_effective_key_multi_instance_and_restart_claim() -> None:
    """R2: generated keys deduplicate on retry, dual bridges claim atomically, and restart refuses dup dispatch."""
    sys_obj = build_cognitive_system(
        CognitiveSystemConfig(
            world_id="w_r2",
            tenant_id="home_r2",
            memory_dir=None,
            enable_grounding=False,
            enable_brain_llm=False,
            load_core_priors=False,
        )
    )
    try:
        bootstrap_home_assistant(sys_obj, tenant_id="home_r2", owner_id="alice", jurisdiction="LK")
        dispatched: list[tuple[str, dict[str, Any] | None]] = []
        dispatch_lock = threading.Lock()

        def _mock_transport(
            method: str,
            url: str,
            body: dict[str, Any] | None,
            headers: dict[str, str],
            timeout: float,
        ) -> dict[str, Any]:
            with dispatch_lock:
                dispatched.append((url, copy.deepcopy(body)))
            return {"ok": True, "url": url}

        cfg = HomeAssistantConfig(
            base_url="http://mock.ha", token="tok", tenant_id="home_r2", owner_id="alice"
        )
        bridge1 = HomeAssistantBridge(cfg, sys_obj, transport=_mock_transport)
        bridge2 = HomeAssistantBridge(cfg, sys_obj, transport=_mock_transport)
        principal = PrincipalContext(
            principal_id="alice",
            role_tag="owner",
            trust_tier=TrustTier.ADMIN,
            auth_method="signed",
            auth_confidence=1.0,
        )

        # 1. No idempotency_key provided -> generated key persisted deterministically and deduplicates retry
        first = bridge1.execute_device_action(
            domain="light",
            service="turn_on",
            entity_id="light.porch",
            principal=principal,
            service_data={"brightness": 180},
        )
        assert first.allowed is True
        assert first.action_status == "dispatched"
        assert first.idempotency_key
        assert len(dispatched) == 1

        retry = bridge1.execute_device_action(
            domain="light",
            service="turn_on",
            entity_id="light.porch",
            principal=principal,
            service_data={"brightness": 180},
            idempotency_key=first.idempotency_key,
        )
        assert retry.action_status == "dispatched"
        assert retry.ha_response == first.ha_response
        assert len(dispatched) == 1

        conflict = bridge1.execute_device_action(
            domain="light",
            service="turn_on",
            entity_id="light.porch",
            principal=principal,
            service_data={"brightness": 99},
            idempotency_key=first.idempotency_key,
        )
        assert conflict.allowed is False
        assert conflict.action_status == "idempotency_conflict"
        assert len(dispatched) == 1

        # 2. Two independent bridge instances racing on same workspace + same key -> at most 1 dispatch
        dispatched.clear()
        barrier = threading.Barrier(2)

        def _call_b(br: HomeAssistantBridge) -> Any:
            barrier.wait()
            return br.execute_device_action(
                domain="light",
                service="turn_on",
                entity_id="light.kitchen",
                principal=principal,
                idempotency_key="shared-concurrent-key",
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(_call_b, bridge1)
            f2 = pool.submit(_call_b, bridge2)
            out1, out2 = f1.result(), f2.result()
        assert len(dispatched) == 1
        statuses = {out1.action_status, out2.action_status}
        assert statuses <= {"dispatched", "reconciliation_required"}

        # 3. Simulated process restart after pre-dispatch intent persistence -> reconciliation_required
        dispatched.clear()
        failing_transport_calls = 0

        def _crash_transport(*_a: Any, **_kw: Any) -> Any:
            nonlocal failing_transport_calls
            failing_transport_calls += 1
            raise RuntimeError("simulated network partition")

        crash_bridge = HomeAssistantBridge(cfg, sys_obj, transport=_crash_transport)
        crashed = crash_bridge.execute_device_action(
            domain="light",
            service="turn_on",
            entity_id="light.garage",
            principal=principal,
            idempotency_key="restart-key-2",
        )
        assert crashed.action_status == "reconciliation_required"
        assert failing_transport_calls == 1

        restarted_bridge = HomeAssistantBridge(cfg, sys_obj, transport=_mock_transport)
        after_restart = restarted_bridge.execute_device_action(
            domain="light",
            service="turn_on",
            entity_id="light.garage",
            principal=principal,
            idempotency_key="restart-key-2",
        )
        assert after_restart.action_status == "reconciliation_required"
        assert after_restart.reconciliation_required is True
        assert len(dispatched) == 0
    finally:
        sys_obj.close()


@pytest.mark.asyncio
async def test_r2_hb054_plugin_on_home_command_stable_message_idempotency() -> None:
    """R2: HomeAssistantPlugin derives stable fallback idempotency key from authenticated message ID."""
    sys_obj = build_cognitive_system(
        CognitiveSystemConfig(
            world_id="w_r2_bus",
            tenant_id="home_r2b",
            memory_dir=None,
            enable_grounding=False,
            enable_brain_llm=False,
            load_core_priors=False,
        )
    )
    bootstrap_home_assistant(sys_obj, tenant_id="home_r2b", owner_id="alice", jurisdiction="LK")
    dispatched: list[str] = []

    def _record_transport(
        _m: str,
        url: str,
        _b: dict[str, Any] | None,
        _h: dict[str, str],
        _t: float,
    ) -> dict[str, Any]:
        dispatched.append(url)
        return {"ok": True}

    bridge = HomeAssistantBridge(
        HomeAssistantConfig(
            base_url="http://mock.ha", token="tok", tenant_id="home_r2b", owner_id="alice"
        ),
        sys_obj,
        transport=_record_transport,
    )
    plugin = HomeAssistantPlugin(
        bridge,
        trusted_command_sources=frozenset({"flutter_app"}),
        principal_resolver=lambda _m: PrincipalContext(
            principal_id="alice",
            role_tag="owner",
            trust_tier=TrustTier.ADMIN,
            auth_method="signed",
            auth_confidence=1.0,
        ),
    )
    bus = InProcessBus()
    await bus.start()
    await plugin.start(bus)
    try:
        cmd = Message(
            id="cmd-unique-001",
            type=MessageType.COMMAND,
            source_node_id="flutter_app",
            tenant_id="home_r2b",
            topic="home.command",
            payload={"domain": "light", "service": "turn_on", "entity_id": "light.hall"},
        )
        await plugin.on_home_command(cmd)
        await plugin.on_home_command(cmd)
        assert len(dispatched) == 1
    finally:
        await plugin.stop()
        await bus.stop()
        sys_obj.close()


@pytest.mark.asyncio
async def test_r3_hb055_hb056_commit_boundary_cancel_fence_and_rollback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R3: cancel arriving during committing ASSERT/EXECUTE still compensates committed TX; pre-commit cancel fences."""
    # Case 1: handler commits, then cancellation triggers BEFORE returning -> rollback compensates exact commit
    ws = HCIRWorkspaceState()
    services = KernelServices.create_default(ws, verification_pipeline=create_default_pipeline())
    interp = HCIRInterpreter(ws, services)
    cancel_ev = threading.Event()
    committed_by_handler: list[str] = []

    orig_assert = interp._dispatcher._handlers[Opcode.ASSERT]

    async def _barrier_assert(
        ins: Instruction, w: HCIRWorkspaceState, s: KernelServices
    ) -> dict[str, Any]:
        out = await orig_assert(ins, w, s)
        if isinstance(out.get("tx_id"), str):
            committed_by_handler.append(out["tx_id"])
        cancel_ev.set()
        return out

    interp._dispatcher.register(Opcode.ASSERT, _barrier_assert)

    # Also commit an unrelated external TX on raw services.transaction_manager to ensure isolation
    ext_tx = HCIRTransaction(
        author="external_worker",
        operations=[
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_id="g_external_keep",
                node_data=GraphGoalNode(id="g_external_keep", description="keep").model_dump(),
            )
        ],
    )
    assert services.transaction_manager.commit(ext_tx).is_committed is True

    stream = InstructionStream(
        author="r3_barrier",
        instructions=[
            Instruction(
                opcode=Opcode.ASSERT,
                params={
                    "node_data": GraphGoalNode(id="g_r3_commit", description="race").model_dump()
                },
            ),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["done"]}),
        ],
    )
    res = await interp.execute(stream, atomic=True, cancel_event=cancel_ev)
    assert res.success is False
    assert committed_by_handler
    assert ws.get_node("g_r3_commit") is None
    assert ws.get_node("g_external_keep") is not None
    assert committed_by_handler[0] in res.events[-1]["compensated_tx_ids"]

    # Case 2: cancellation set BEFORE commit() executes inside handler -> fenced before commit
    cancel_pre = threading.Event()

    async def _pre_cancel_assert(
        ins: Instruction, w: HCIRWorkspaceState, s: KernelServices
    ) -> dict[str, Any]:
        cancel_pre.set()
        return await orig_assert(ins, w, s)

    interp._dispatcher.register(Opcode.ASSERT, _pre_cancel_assert)
    pre_stream = InstructionStream(
        author="r3_fence",
        instructions=[
            Instruction(
                opcode=Opcode.ASSERT,
                params={
                    "node_data": GraphGoalNode(id="g_r3_fenced", description="blocked").model_dump()
                },
            ),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["done"]}),
        ],
    )
    pre_res = await interp.execute(pre_stream, atomic=True, cancel_event=cancel_pre)
    assert pre_res.success is False
    assert ws.get_node("g_r3_fenced") is None

    # Case 3: rollback failure after cancelled commit surfaces reconciliation_required & quarantines TM
    cancel_rb = threading.Event()

    async def _barrier_assert_rb(
        ins: Instruction, w: HCIRWorkspaceState, s: KernelServices
    ) -> dict[str, Any]:
        out = await orig_assert(ins, w, s)
        cancel_rb.set()
        return out

    interp._dispatcher.register(Opcode.ASSERT, _barrier_assert_rb)
    monkeypatch.setattr(
        services.transaction_manager,
        "rollback",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("injected rollback failure")),
    )
    rb_res = await interp.execute(stream, atomic=True, cancel_event=cancel_rb)
    assert rb_res.success is False
    assert rb_res.events[-1]["reconciliation_required"] is True
    assert rb_res.events[-1]["failed_compensations"]
    assert services.transaction_manager.is_quarantined is True


def test_r4_hb057_projection_reconciliation_lifecycle_revision_and_composer() -> None:
    """R4: non-ACTIVE candidates stay non-executable; deletions/revisions/deps reconcile composer & capacity."""
    tw = TieredWorkspace()
    planner = UniversalSymbolicPlanner()

    base_active = SkillNode(
        id="sk_base",
        skill_name="base",
        lifecycle=NodeLifecycle.ACTIVE,
        invocation_count=50,
        provenance=Provenance(created_by="test", timestamp=100.0),
        properties={"revision": 1},
    )
    obs_candidate = SkillNode(
        id="sk_obs",
        skill_name="obs",
        lifecycle=NodeLifecycle.OBSERVED,
        invocation_count=20,
        provenance=Provenance(created_by="test", timestamp=100.0),
    )
    created_candidate = SkillNode(
        id="sk_created",
        skill_name="created",
        lifecycle=NodeLifecycle.CREATED,
        invocation_count=15,
        provenance=Provenance(created_by="test", timestamp=100.0),
    )
    comp_skill = build_composite_plan_skill(
        ("belief_mcts_goal", "symbolic_rule_search"),
        context_key="minimal",
        context_predicates={},
    )
    comp_with_dep = comp_skill.model_copy(
        update={
            "lifecycle": NodeLifecycle.ACTIVE,
            "provenance": Provenance(created_by="test", timestamp=100.0),
            "properties": {
                **(comp_skill.properties or {}),
                "composed_from": ["sk_base"],
                "revision": 1,
            },
        }
    )

    assert (
        tw.brain.commit_operations(
            [
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=n.id,
                    node_data=n.model_dump(),
                )
                for n in (base_active, obs_candidate, created_candidate, comp_with_dep)
            ],
            author="test",
        ).is_committed
        is True
    )

    planner.hydrate_from_workspace(tw)
    assert "sk_base" in planner.consolidated_skills
    assert comp_with_dep.id in planner.consolidated_skills
    assert comp_with_dep.id in planner._plan_composer.composite_skills
    assert "sk_obs" not in planner.consolidated_skills
    assert "sk_created" not in planner.consolidated_skills
    assert "sk_obs" in planner.candidate_skills
    assert "sk_created" in planner.candidate_skills

    # Candidate-only planner cannot select/execute OBSERVED or CREATED skills even with sequence/bytecode
    cand_ws = HCIRWorkspaceState()
    cand_exec = SkillNode(
        id="sk_cand_exec",
        skill_name="cand_exec",
        lifecycle=NodeLifecycle.OBSERVED,
        alpha_success=5.0,
        beta_failure=1.0,
        properties={"sequence": [{"action_id": 1}]},
    )
    cand_created = SkillNode(
        id="sk_cand_created",
        skill_name="cand_created",
        lifecycle=NodeLifecycle.CREATED,
        alpha_success=5.0,
        beta_failure=1.0,
        properties={"sequence": [{"action_id": 1}]},
    )
    cand_ws.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_id=n.id,
                node_data=n.model_dump(),
            )
            for n in (cand_exec, cand_created)
        ],
        author="test",
    )
    cand_planner = UniversalSymbolicPlanner()
    cand_planner.hydrate_from_workspace(cand_ws)
    assert cand_planner.consolidated_skills == {}
    assert set(cand_planner.candidate_skills) == {"sk_cand_exec", "sk_cand_created"}
    assert (
        cand_planner._plan_from_skills_impl(SymbolicObservation(facts={}), {1}, execute_in_vm=False)
        is None
    )

    # Preserve an explicitly local uncommitted skill across workspace deletion pruning
    local_only = SkillNode(
        id="sk_local_ephemeral", skill_name="local", lifecycle=NodeLifecycle.ACTIVE
    )
    planner._register_skill_node(local_only, workspace=None)

    # Higher authoritative revision + timestamp replaces local copy even with lower invocation_count
    revised_base = base_active.model_copy(
        update={
            "description": "revised contract v2",
            "invocation_count": 1,
            "provenance": Provenance(created_by="test", timestamp=200.0),
            "properties": {"revision": 2},
        }
    )
    assert (
        tw.brain.commit_operations(
            [
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=revised_base.id,
                    node_data=revised_base.model_dump(),
                )
            ],
            author="test",
        ).is_committed
        is True
    )
    planner.hydrate_from_workspace(tw)
    assert planner.consolidated_skills["sk_base"].description == "revised contract v2"
    assert planner.consolidated_skills["sk_base"].invocation_count == 1
    assert "sk_local_ephemeral" in planner.consolidated_skills

    # Deleting sk_base from workspace removes it AND retires dependent comp_with_dep from planner & composer
    assert (
        tw.brain.commit_operations(
            [TransactionOperation(op=TransactionOp.REMOVE_NODE, node_id="sk_base")],
            author="test",
        ).is_committed
        is True
    )
    planner.hydrate_from_workspace(tw)
    assert "sk_base" not in planner.consolidated_skills
    assert comp_with_dep.id not in planner.consolidated_skills
    assert comp_with_dep.id not in planner._plan_composer.composite_skills
    assert "sk_local_ephemeral" in planner.consolidated_skills

    # No-candidate path still enforces _MAX_SKILLS capacity bound
    empty_ws = HCIRWorkspaceState()
    overflow_planner = UniversalSymbolicPlanner()
    for i in range(_MAX_SKILLS + 10):
        sk_i = SkillNode(
            id=f"sk_nocand_{i}",
            skill_name=f"nc_{i}",
            lifecycle=NodeLifecycle.ACTIVE,
            alpha_success=2.0 + i,
            beta_failure=1.0,
        )
        overflow_planner.consolidated_skills[sk_i.id] = sk_i
    overflow_planner.hydrate_from_workspace(empty_ws)
    assert len(overflow_planner.consolidated_skills) == _MAX_SKILLS


@pytest.mark.asyncio
async def test_r4_hb057_repeated_hydration_restart_closure_and_vm_call(tmp_path: Path) -> None:
    """HB-057 residual: dependency closure holds across repeated hydration, fresh planners, composer, VM CALL, and restarts."""
    tw = TieredWorkspace()
    services = KernelServices.create_default(
        tw.working_state,
        tiered_workspace=tw,
        verification_pipeline=create_default_pipeline(),
    )
    interp = HCIRInterpreter(tw.working_state, services)

    leaf_stream = InstructionStream(
        author="test",
        instructions=[Instruction(opcode=Opcode.RETURN, params={"yield": ["leaf_v1"]})],
    )
    mid_stream = InstructionStream(
        author="test",
        instructions=[
            Instruction(opcode=Opcode.CALL, params={"skill_id": "sk_l1", "bind": "$r0"}),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
        ],
    )
    top_stream = InstructionStream(
        author="test",
        instructions=[
            Instruction(opcode=Opcode.CALL, params={"skill_id": "sk_l2", "bind": "$r0"}),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
        ],
    )

    sk_l1 = SkillNode(
        id="sk_l1",
        skill_name="l1_leaf",
        lifecycle=NodeLifecycle.ACTIVE,
        postcondition_pattern={"intent": "dep_l1"},
        bytecode_stream=leaf_stream.model_dump(),
        provenance=Provenance(created_by="test", timestamp=100.0),
        properties={"revision": 1},
    )
    sk_l1_sig = skill_contract_signature(sk_l1)
    sk_l2 = SkillNode(
        id="sk_l2",
        skill_name="l2_mid",
        lifecycle=NodeLifecycle.ACTIVE,
        postcondition_pattern={"intent": "dep_l2"},
        bytecode_stream=mid_stream.model_dump(),
        provenance=Provenance(created_by="test", timestamp=100.0),
        properties={
            "revision": 1,
            "composed_from": ["sk_l1"],
            "dependency_revisions": {"sk_l1": 1},
            "dependency_digests": {"sk_l1": sk_l1_sig},
        },
    )
    sk_l3 = SkillNode(
        id="sk_l3",
        skill_name="l3_top",
        lifecycle=NodeLifecycle.ACTIVE,
        postcondition_pattern={"intent": "dep_l3"},
        bytecode_stream=top_stream.model_dump(),
        provenance=Provenance(created_by="test", timestamp=100.0),
        properties={"revision": 1, "composed_from": ["sk_l2"]},
    )
    comp_dep = build_composite_plan_skill(
        ("belief_mcts_goal", "symbolic_rule_search"),
        context_key="minimal",
        context_predicates={},
    ).model_copy(
        update={
            "lifecycle": NodeLifecycle.ACTIVE,
            "provenance": Provenance(created_by="test", timestamp=100.0),
            "properties": {
                "hierarchy_level": 2,
                "plan_chain": ["belief_mcts_goal", "symbolic_rule_search"],
                "context_key": "minimal",
                "child_skill_ids": ["sk_l2"],
                "revision": 1,
            },
        }
    )

    # Valid self-recursive & mutually recursive skills (must NOT be over-pruned)
    self_rec = SkillNode(
        id="sk_self_rec",
        skill_name="self_rec",
        lifecycle=NodeLifecycle.ACTIVE,
        bytecode_stream=InstructionStream(
            author="test",
            instructions=[Instruction(opcode=Opcode.RETURN, params={"yield": ["self_ok"]})],
        ).model_dump(),
        provenance=Provenance(created_by="test", timestamp=100.0),
        properties={"composed_from": ["sk_self_rec"]},
    )
    mut_a = SkillNode(
        id="sk_mut_a",
        skill_name="mut_a",
        lifecycle=NodeLifecycle.ACTIVE,
        bytecode_stream=leaf_stream.model_dump(),
        provenance=Provenance(created_by="test", timestamp=100.0),
        properties={"composed_from": ["sk_mut_b"]},
    )
    mut_b = SkillNode(
        id="sk_mut_b",
        skill_name="mut_b",
        lifecycle=NodeLifecycle.ACTIVE,
        bytecode_stream=leaf_stream.model_dump(),
        provenance=Provenance(created_by="test", timestamp=100.0),
        properties={"composed_from": ["sk_mut_a"]},
    )

    assert (
        tw.brain.commit_operations(
            [
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE, node_id=n.id, node_data=n.model_dump()
                )
                for n in (sk_l1, sk_l2, sk_l3, comp_dep, self_rec, mut_a, mut_b)
            ],
            author="test",
            grant=tw.system_grant,
        ).is_committed
        is True
    )

    planner1 = UniversalSymbolicPlanner()
    planner1.hydrate_from_workspace(tw)
    assert {"sk_l1", "sk_l2", "sk_l3", comp_dep.id, "sk_self_rec", "sk_mut_a", "sk_mut_b"} <= set(
        planner1.consolidated_skills
    )
    assert comp_dep.id in planner1._plan_composer.composite_skills

    call_l3 = InstructionStream(
        author="test",
        instructions=[
            Instruction(opcode=Opcode.CALL, params={"skill_id": "sk_l3", "bind": "$r0"}),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
        ],
    )
    res_ok = await interp.execute(call_l3)
    assert res_ok.success is True
    assert res_ok.events[0]["return_value"] == "leaf_v1"

    # 1. Delete sk_l1 while leaving sk_l2, sk_l3, and comp_dep persisted in workspace
    assert (
        tw.brain.commit_operations(
            [TransactionOperation(op=TransactionOp.REMOVE_NODE, node_id="sk_l1")],
            author="test",
            grant=tw.system_grant,
        ).is_committed
        is True
    )
    assert tw.brain.get_node("sk_l2") is not None  # Durable knowledge is not silently rewritten

    # Repeat hydration TWICE -> parents must stay excluded on BOTH passes (no pass-2 resurrection)
    for _ in range(2):
        planner1.hydrate_from_workspace(tw)
        for broken in ("sk_l1", "sk_l2", "sk_l3", comp_dep.id):
            assert broken not in planner1.consolidated_skills
        assert comp_dep.id not in planner1._plan_composer.composite_skills
        assert {"sk_self_rec", "sk_mut_a", "sk_mut_b"} <= set(planner1.consolidated_skills)

    # Fresh planner hydrating from the same workspace also excludes sk_l2/sk_l3/comp_dep
    fresh_planner = UniversalSymbolicPlanner()
    fresh_planner.hydrate_from_workspace(tw)
    for broken in ("sk_l2", "sk_l3", comp_dep.id):
        assert broken not in fresh_planner.consolidated_skills
    assert comp_dep.id not in fresh_planner._plan_composer.composite_skills

    # VM CALL resolution rejects sk_l2 / sk_l3 by skill_id, skill_name, and goal_pattern,
    # while still allowing sk_self_rec / sk_mut_a
    for bad_call in (
        InstructionStream(
            author="test",
            instructions=[Instruction(opcode=Opcode.CALL, params={"skill_id": "sk_l3"})],
        ),
        InstructionStream(
            author="test",
            instructions=[Instruction(opcode=Opcode.CALL, params={"skill_name": "l2_mid"})],
        ),
        InstructionStream(
            author="test",
            instructions=[
                Instruction(opcode=Opcode.CALL, params={"goal_pattern": {"intent": "dep_l3"}})
            ],
        ),
    ):
        bad_res = await interp.execute(bad_call)
        assert bad_res.success is False
    rec_res = await interp.execute(
        InstructionStream(
            author="test",
            instructions=[
                Instruction(opcode=Opcode.CALL, params={"skill_id": "sk_self_rec", "bind": "$r0"}),
                Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
            ],
        )
    )
    assert rec_res.success is True
    assert rec_res.events[0]["return_value"] == "self_ok"

    # 2. Demote sk_l1 to OBSERVED, then archive it -> dependents remain non-executable
    for bad_lc, ts in ((NodeLifecycle.OBSERVED, 110.0), (NodeLifecycle.ARCHIVED, 120.0)):
        bad_child = sk_l1.model_copy(
            update={
                "lifecycle": bad_lc,
                "provenance": Provenance(created_by="test", timestamp=ts),
            }
        )
        assert (
            tw.brain.commit_operations(
                [
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE,
                        node_id=bad_child.id,
                        node_data=bad_child.model_dump(),
                    )
                ],
                author="test",
                grant=tw.system_grant,
            ).is_committed
            is True
        )
        planner1.hydrate_from_workspace(tw)
        planner1.hydrate_from_workspace(tw)
        for broken in ("sk_l2", "sk_l3", comp_dep.id):
            assert broken not in planner1.consolidated_skills
        assert (await interp.execute(call_l3)).success is False

    # 3. Incompatible contract revision (rev 2 != expected rev 1) keeps parents excluded
    incompat_l1 = sk_l1.model_copy(
        update={
            "description": "incompatible v2",
            "lifecycle": NodeLifecycle.ACTIVE,
            "provenance": Provenance(created_by="test", timestamp=130.0),
            "properties": {"revision": 2},
        }
    )
    assert (
        tw.brain.commit_operations(
            [
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=incompat_l1.id,
                    node_data=incompat_l1.model_dump(),
                )
            ],
            author="test",
            grant=tw.system_grant,
        ).is_committed
        is True
    )
    planner1.hydrate_from_workspace(tw)
    planner1.hydrate_from_workspace(tw)
    assert "sk_l1" in planner1.consolidated_skills
    for broken in ("sk_l2", "sk_l3", comp_dep.id):
        assert broken not in planner1.consolidated_skills
    assert (await interp.execute(call_l3)).success is False

    # 4. Compatible replacement / revalidation restores closure automatically
    compat_l1 = sk_l1.model_copy(
        update={
            "lifecycle": NodeLifecycle.ACTIVE,
            "provenance": Provenance(created_by="test", timestamp=140.0),
        }
    )
    assert (
        tw.brain.commit_operations(
            [
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=compat_l1.id,
                    node_data=compat_l1.model_dump(),
                )
            ],
            author="test",
            grant=tw.system_grant,
        ).is_committed
        is True
    )
    planner1.hydrate_from_workspace(tw)
    assert {"sk_l1", "sk_l2", "sk_l3", comp_dep.id} <= set(planner1.consolidated_skills)
    assert comp_dep.id in planner1._plan_composer.composite_skills
    restored_res = await interp.execute(call_l3)
    assert restored_res.success is True
    assert restored_res.events[0]["return_value"] == "leaf_v1"

    # 5. Cache eviction by _MAX_SKILLS does NOT falsely invalidate a valid parent in closure
    ws_ev = HCIRWorkspaceState()
    low_child = SkillNode(
        id="sk_ev_child",
        skill_name="ev_child",
        lifecycle=NodeLifecycle.ACTIVE,
        alpha_success=1.0,
        beta_failure=10.0,
        success_rate=0.1,
    )
    high_parent = SkillNode(
        id="sk_ev_parent",
        skill_name="ev_parent",
        lifecycle=NodeLifecycle.ACTIVE,
        alpha_success=500.0,
        beta_failure=1.0,
        success_rate=0.99,
        properties={"composed_from": ["sk_ev_child"]},
    )
    ev_ops = [
        TransactionOperation(op=TransactionOp.UPSERT_NODE, node_id=n.id, node_data=n.model_dump())
        for n in (low_child, high_parent)
    ]
    for i in range(_MAX_SKILLS + 5):
        filler = SkillNode(
            id=f"sk_ev_fill_{i}",
            skill_name=f"ev_fill_{i}",
            lifecycle=NodeLifecycle.ACTIVE,
            alpha_success=20.0 + i,
            beta_failure=1.0,
            success_rate=0.5,
        )
        ev_ops.append(
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE, node_id=filler.id, node_data=filler.model_dump()
            )
        )
    assert ws_ev.commit_operations(ev_ops, author="test").is_committed is True
    ev_planner = UniversalSymbolicPlanner()
    ev_planner.hydrate_from_workspace(ws_ev)
    assert "sk_ev_parent" in ev_planner.consolidated_skills
    assert "sk_ev_child" not in ev_planner.consolidated_skills

    # 6. Persistent SQLite restart test for durable dependency closure + revalidation
    mem_dir = tmp_path / "hb057_restart_db"
    cfg = CognitiveSystemConfig(
        world_id="w_hb057_restart",
        tenant_id="t_rst",
        memory_dir=mem_dir,
        enable_grounding=False,
        enable_brain_llm=False,
        load_core_priors=False,
    )
    sys1 = build_cognitive_system(cfg)
    assert sys1.tiered_workspace is not None
    disk_child = SkillNode(
        id="sk_disk_child",
        skill_name="disk_child",
        lifecycle=NodeLifecycle.ACTIVE,
        bytecode_stream=leaf_stream.model_dump(),
        scope=Scope(tenant_id="t_rst"),
    )
    disk_parent = SkillNode(
        id="sk_disk_parent",
        skill_name="disk_parent",
        lifecycle=NodeLifecycle.ACTIVE,
        bytecode_stream=InstructionStream(
            author="test",
            instructions=[
                Instruction(
                    opcode=Opcode.CALL, params={"skill_id": "sk_disk_child", "bind": "$r0"}
                ),
                Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
            ],
        ).model_dump(),
        properties={"composed_from": ["sk_disk_child"]},
        scope=Scope(tenant_id="t_rst"),
    )
    assert (
        sys1.tiered_workspace.persistent.commit_operations(
            [
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE, node_id=n.id, node_data=n.model_dump()
                )
                for n in (disk_child, disk_parent)
            ],
            author="test",
            grant=sys1.tiered_workspace.system_grant,
            tenant_id="t_rst",
        ).is_committed
        is True
    )
    disk_child_arch = disk_child.model_copy(
        update={
            "lifecycle": NodeLifecycle.ARCHIVED,
            "provenance": Provenance(created_by="test", timestamp=110.0),
        }
    )
    assert (
        sys1.tiered_workspace.persistent.commit_operations(
            [
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=disk_child_arch.id,
                    node_data=disk_child_arch.model_dump(),
                )
            ],
            author="test",
            grant=sys1.tiered_workspace.system_grant,
            tenant_id="t_rst",
        ).is_committed
        is True
    )
    sys1.close()

    sys2 = build_cognitive_system(cfg)
    try:
        assert sys2.tiered_workspace is not None
        assert sys2.tiered_workspace.persistent.get_node("sk_disk_parent") is not None
        p2 = sys2.engine.working_memory.symbolic_rule_planner
        p2.hydrate_from_workspace(sys2.tiered_workspace)
        p2.hydrate_from_workspace(sys2.tiered_workspace)
        assert "sk_disk_parent" not in p2.consolidated_skills

        interp2 = HCIRInterpreter(sys2.tiered_workspace.working_state, sys2.services)
        disk_call = InstructionStream(
            author="test",
            instructions=[
                Instruction(
                    opcode=Opcode.CALL, params={"skill_id": "sk_disk_parent", "bind": "$r0"}
                ),
                Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
            ],
        )
        assert (await interp2.execute(disk_call)).success is False

        # Restore compatible child on reopened persistent store -> revalidates cleanly
        disk_child_restored = disk_child.model_copy(
            update={
                "lifecycle": NodeLifecycle.ACTIVE,
                "provenance": Provenance(created_by="test", timestamp=120.0),
            }
        )
        assert (
            sys2.tiered_workspace.persistent.commit_operations(
                [
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE,
                        node_id=disk_child_restored.id,
                        node_data=disk_child_restored.model_dump(),
                    )
                ],
                author="test",
                grant=sys2.tiered_workspace.system_grant,
                tenant_id="t_rst",
            ).is_committed
            is True
        )
        p2.hydrate_from_workspace(sys2.tiered_workspace)
        assert "sk_disk_parent" in p2.consolidated_skills
        ok_after_restore = await interp2.execute(disk_call)
        assert ok_after_restore.success is True
        assert ok_after_restore.events[0]["return_value"] == "leaf_v1"
    finally:
        sys2.close()
