"""Acceptance test suite covering re-audit follow-up findings HB-050 through HB-058."""

from __future__ import annotations

import asyncio
import concurrent.futures
import copy
import threading
import time
from dataclasses import replace as dc_replace
from typing import Any

import pytest

from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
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
from hbllm.hcir.nodes import GoalNode, NodeLifecycle, SkillNode
from hbllm.hcir.planning.universal import UniversalSymbolicPlanner
from hbllm.hcir.planning.universal_types import (
    _MAX_SKILLS,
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

    # Settling t2 under budget clears overrun_debt? 80 + 10 = 90 <= 100 -> debt cleared
    e2 = scheduler.dispatch()
    assert e2 is not None and e2.thread_id == "t2"
    assert scheduler.complete("p_over", "t2", actual_cost=10, generation=e2.generation) is True
    assert budget.overrun_debt == 0
    assert budget.remaining == 10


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

    default_v3 = ExecutionReceipt(execution_id="rcpt_v3_new", outputs={"return_value": 42})
    assert default_v3.receipt_version == "3"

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
    assert b.distribution["open"] == pytest.approx(0.8 / 1.8)
    assert b.distribution["closed"] == pytest.approx(1.0 / 1.8)
