"""Boundary regression suite covering re-audit findings HB-039 through HB-049 and residual fixes."""

from __future__ import annotations

import asyncio
import time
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
from hbllm.hcir.kernel.governance.constitutional_verifier import ConstitutionalVerifier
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
from hbllm.hcir.nodes import BeliefNode, GoalNode, LearnedRuleNode, NodeLifecycle, SkillNode
from hbllm.hcir.planning.universal import UniversalSymbolicPlanner
from hbllm.hcir.planning.universal_types import (
    _MAX_SKILLS,
    _run_vm_stream_raw_sync,
    execute_instruction_stream_sync,
)
from hbllm.hcir.receipt import ExecutionReceipt
from hbllm.hcir.replay_debugger import ReplayDebugger, ReplayStatus
from hbllm.hcir.skills.library_learner import LibraryLearner
from hbllm.hcir.snn.eligibility import SpikingEligibilityTracker
from hbllm.hcir.stores import InMemorySpanStore, ingest_text
from hbllm.hcir.stream_verifier import verify_stream
from hbllm.hcir.tier_types import WorkspaceTier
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
from hbllm.hcir.world.causal.theory import HCIRSymbolicWorldTheory
from hbllm.hcir.world.causal.transition_kb import TransitionKnowledgeBase
from hbllm.hcir.world.world_belief import WorldBeliefGraph, WorldBeliefNode
from hbllm.hcir.world.world_state_interpreter import InterpretedBeliefHypothesis
from hbllm.network.bus import InProcessBus
from hbllm.network.messages import Message, MessageType
from hbllm.network.registry import ServiceRegistry
from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system
from hbllm.security.identity import NodeIdentity
from hbllm.security.trust import TrustInterceptor
from hbllm.security.trust_chain import TrustChain
from plugins.hbllm_home_assistant import (
    HomeAssistantBridge,
    HomeAssistantConfig,
    HomeAssistantPlugin,
    bootstrap_home_assistant,
)
from plugins.hbllm_home_assistant.home_pack import capability_for_ha_service

# ── HB-039 & HB-040: Budget Integrity & Scheduler Lifecycle ───────────────────


def test_hb039_hb040_budget_and_scheduler_invariants() -> None:
    """Rejects bool/negative budget charges, prevents overcommit, and refunds on cancel/unregister."""
    with pytest.raises(TypeError):
        CognitiveBudget(total_tokens=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        CognitiveBudget(total_tokens=-5)

    budget = CognitiveBudget(total_tokens=100)
    with pytest.raises(TypeError):
        budget.consume(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        budget.consume(-10)

    scheduler = KernelInstructionScheduler(max_concurrent=1, budget=budget)
    proc = CognitiveProcess(process_id="p_main")
    t1 = CognitiveThread(thread_id="t1", state=ProcessState.READY)
    t2 = CognitiveThread(thread_id="t2", state=ProcessState.READY)
    t_blocked = CognitiveThread(thread_id="t_blk", state=ProcessState.BLOCKED)
    proc.threads.extend([t1, t2, t_blocked])

    # Unregistered process rejected
    assert scheduler.enqueue("p_main", "t1", estimated_cost=10) is False

    scheduler.register_process(proc)
    assert scheduler.enqueue("p_main", "unknown") is False
    assert scheduler.enqueue("p_main", "t_blk") is False

    # Concurrent queued + running reservation respects total_tokens
    assert scheduler.enqueue("p_main", "t1", estimated_cost=60) is True
    assert scheduler.enqueue("p_main", "t1", estimated_cost=10) is False  # duplicate rejected
    assert scheduler.enqueue("p_main", "t2", estimated_cost=50) is False  # 60 + 50 > 100
    assert budget.reserved_tokens == 60
    assert budget.remaining == 40

    assert scheduler.enqueue("p_main", "t2", estimated_cost=30) is True
    assert budget.reserved_tokens == 90

    entry = scheduler.dispatch()
    assert entry is not None and entry.thread_id == "t1"
    assert scheduler.running_count == 1
    assert (
        scheduler.complete("p_main", "t2", generation=entry.generation) is False
    )  # t2 is queued, not running
    assert scheduler.complete("p_main", "t1", actual_cost=25, generation=entry.generation) is True
    assert scheduler.running_count == 0
    assert budget.consumed_tokens == 25
    assert budget.reserved_tokens == 30  # t2 still queued

    # Unregister refunds queued reservation and purges tasks
    scheduler.unregister_process("p_main")
    assert budget.reserved_tokens == 0
    assert scheduler.queue_size == 0
    assert scheduler.running_count == 0


# ── HB-041 & HB-042: Federated Transaction Sync Boundaries & Durable Dedup ─


def test_hb041_hb042_federation_sync_boundaries_and_durable_dedup() -> None:
    """Enforces committed-only export, peer/recipient checks, and persistent conflict detection."""
    secret = "k" * 40
    sync_a = TransactionSyncProtocol(device_id="edge_a", secret_key=secret)
    sync_b = TransactionSyncProtocol(
        device_id="edge_b",
        secret_key=secret,
        allowed_peers=["edge_a"],
        allow_broadcast=False,
    )
    sync_c = TransactionSyncProtocol(device_id="edge_c", secret_key=secret)

    ws_a = HCIRWorkspaceState(tenant_id="home_x")
    ws_b = HCIRWorkspaceState(tenant_id="home_x")
    tx_mgr_b = TransactionManager(ws_b, verification_stages=create_default_pipeline())
    ws_b.attach_transaction_manager(tx_mgr_b)

    uncommitted_tx = HCIRTransaction(
        author="tester",
        tenant_id="home_x",
        operations=[
            TransactionOperation(
                op=TransactionOp.ADD_NODE,
                node_data=GoalNode(
                    id="g_uncommitted",
                    description="x",
                    scope=Scope(tenant_id="home_x"),
                ).model_dump(),
            )
        ],
    )
    with pytest.raises(ValueError, match="uncommitted"):
        sync_a.export_transaction(uncommitted_tx)

    tx_mgr_a = TransactionManager(ws_a, verification_stages=create_default_pipeline())
    committed_tx = tx_mgr_a.commit(uncommitted_tx)
    assert committed_tx.status == TransactionStatus.COMMITTED

    # Broadcast rejected when allow_broadcast=False
    env_bcast = sync_a.export_transaction(committed_tx, target_device_id="broadcast")
    assert sync_b.import_transaction(env_bcast, ws_b) is False

    # Wrong recipient rejected
    env_for_c = sync_a.export_transaction(committed_tx, target_device_id="edge_c")
    assert sync_b.import_transaction(env_for_c, ws_b) is False

    # Untrusted peer rejected even if addressed to edge_b with shared secret
    env_untrusted = sync_c.export_transaction(committed_tx, target_device_id="edge_b")
    assert sync_b.import_transaction(env_untrusted, ws_b) is False

    # Valid peer -> recipient succeeds and writes durable marker
    env_ok = sync_a.export_transaction(committed_tx, target_device_id="edge_b")
    assert sync_b.import_transaction(env_ok, ws_b) is True
    assert ws_b.get_node("g_uncommitted") is not None

    # Restarted sync protocol instance deduplicates against durable workspace marker
    sync_b_restarted = TransactionSyncProtocol(
        device_id="edge_b",
        secret_key=secret,
        allowed_peers=["edge_a"],
    )
    env_replay = sync_a.export_transaction(committed_tx, target_device_id="edge_b")
    assert sync_b_restarted.import_transaction(env_replay, ws_b) is True

    # Equivocation (same transaction_id, different operation payload) is rejected
    tampered_tx = HCIRTransaction(
        id=committed_tx.id,
        author="tester",
        tenant_id="home_x",
        operations=[
            TransactionOperation(
                op=TransactionOp.ADD_NODE,
                node_data=GoalNode(
                    id="g_tampered",
                    description="evil",
                    scope=Scope(tenant_id="home_x"),
                ).model_dump(),
            )
        ],
        status=TransactionStatus.COMMITTED,
    )
    env_tampered = sync_a.export_transaction(tampered_tx, target_device_id="edge_b")
    assert sync_b_restarted.import_transaction(env_tampered, ws_b) is False
    assert sync_b_restarted.conflict_count == 1
    assert ws_b.get_node("g_tampered") is None


# ── HB-043, HB-044, HB-045, HB-034, HB-035: Home/Gateway/Security Trust ──────


@pytest.mark.asyncio
async def test_hb043_hb044_hb045_hb034_hb035_action_and_trust_boundaries() -> None:
    """Enforces HA selector canonicalization, pre-dispatch audit, single-use gateway, and trust rules."""
    # Loud capability inference for high volume service calls
    assert capability_for_ha_service("media_player", "volume_up") == "home.audio.loud_volume_up"
    assert (
        capability_for_ha_service("media_player", "volume_set", service_data={"volume_level": 0.85})
        == "home.audio.loud_volume_set"
    )
    assert capability_for_ha_service("light", "turn_on") == "home.lights.turn_on"

    sys_obj = build_cognitive_system(
        CognitiveSystemConfig(
            world_id="w_ha_reaudit",
            tenant_id="home_r",
            memory_dir=None,
            enable_grounding=False,
            enable_brain_llm=False,
            load_core_priors=False,
        )
    )
    try:
        bootstrap_home_assistant(sys_obj, tenant_id="home_r", owner_id="alice", jurisdiction="LK")
        calls: list[str] = []

        def flaky_http(
            method: str,
            url: str,
            body: dict[str, Any] | None,
            _headers: dict[str, str],
            _timeout: float,
        ) -> dict[str, Any]:
            calls.append(url)
            raise TimeoutError("HA socket timeout")

        bridge = HomeAssistantBridge(
            HomeAssistantConfig("http://ha.local:8123", "tok", "home_r", "alice", "LK"),
            sys_obj,
            transport=flaky_http,
        )
        owner = PrincipalContext("alice", "owner", TrustTier.ADMIN, "biometric", 0.99)

        # Wildcard or multi-target entity selector rejected before transport
        bad_wildcard = bridge.execute_device_action(
            domain="light",
            service="turn_on",
            entity_id="light.*",
            principal=owner,
        )
        assert bad_wildcard.allowed is False
        assert bad_wildcard.action_status == "denied"
        assert calls == []

        bad_scope = bridge.execute_device_action(
            domain="light",
            service="turn_on",
            entity_id="light.kitchen",
            service_data={"area_id": "living_room"},
            principal=owner,
        )
        assert bad_scope.allowed is False
        assert calls == []

        # Authorized call whose HTTP fails transitions to reconciliation_required with durable pre-audit
        out_timeout = bridge.execute_device_action(
            domain="light",
            service="turn_on",
            entity_id="light.kitchen",
            principal=owner,
        )
        assert out_timeout.allowed is True
        assert out_timeout.ha_response is None
        assert out_timeout.reconciliation_required is True
        assert out_timeout.action_status == "reconciliation_required"
        assert len(calls) == 1

        # Plugin source & security-cleared identity checks over InProcessBus
        bus = InProcessBus()
        await bus.start()
        cmd_results: list[Message] = []

        async def _collect_cmd(m: Message) -> None:
            cmd_results.append(m)

        plugin = HomeAssistantPlugin(
            bridge,
            trusted_command_sources=frozenset({"trusted_gateway"}),
        )
        await bus.subscribe("home.command.result", _collect_cmd)
        await plugin.start(bus)
        try:
            untrusted_msg = Message(
                type=MessageType.COMMAND,
                source_node_id="spoofed_node",
                topic="home.command",
                tenant_id="home_r",
                user_id="alice",
                is_security_cleared=True,
                payload={"domain": "light", "service": "turn_on", "entity_id": "light.kitchen"},
            )
            await plugin.on_home_command(untrusted_msg)
            await asyncio.sleep(0.02)
            assert len(calls) == 1  # Not dispatched
            assert cmd_results and cmd_results[-1].payload["allowed"] is False

            uncleared_msg = Message(
                type=MessageType.COMMAND,
                source_node_id="trusted_gateway",
                topic="home.command",
                tenant_id="home_r",
                user_id="alice",
                is_security_cleared=False,
                payload={"domain": "light", "service": "turn_on", "entity_id": "light.kitchen"},
            )
            await plugin.on_home_command(uncleared_msg)
            await asyncio.sleep(0.02)
            assert len(calls) == 1  # Not dispatched without cleared identity
            assert cmd_results[-1].payload["allowed"] is False
        finally:
            await plugin.stop()
            await bus.stop()
    finally:
        sys_obj.close()

    # ActionValidationGateway single-use, TTL, and spoofed context rejection
    gateway = ActionValidationGateway(
        intervention_verifier=lambda ticket, intent_id: ticket == "ticket_ok"
    )
    intent = SymbolicActionIntent(
        intent_id="int_del",
        action_type="DELETE",
        target_ref=GroundedEntityRef(id="e_file_1"),
        context={"human_confirmed": True, "tenant_id": "t_a"},
    )
    payload = RenderedActionPayload(
        payload_id="pay_1",
        intent_id="int_del",
        renderer_name="fs_renderer",
        execution_channel="fs",
        payload_data={"path": "/tmp/x"},
    )
    world_state = {"tracked_entities": {"e_file_1": {"confidence": 0.99}}}
    val = gateway.validate_action(intent, payload, world_state, tenant_id="t_a")
    assert val.is_authorized is True
    assert val.requires_human_confirmation is True

    # Untrusted intent.context["human_confirmed"] does NOT bypass confirmation
    rec_spoofed = gateway.dispatch_action(intent, payload, val, tenant_id="t_a")
    assert rec_spoofed.state == ActionLifecycleState.FAILED

    # Valid approval ticket succeeds once, then single-use blocks second dispatch
    rec_ok = gateway.dispatch_action(
        intent, payload, val, approval_ticket_id="ticket_ok", tenant_id="t_a"
    )
    assert rec_ok.state == ActionLifecycleState.DISPATCHED
    rec_replay = gateway.dispatch_action(
        intent, payload, val, approval_ticket_id="ticket_ok", tenant_id="t_a"
    )
    assert rec_replay.state == ActionLifecycleState.FAILED

    # TrustInterceptor & TrustChain fail closed without secret / pinned owner
    reg = ServiceRegistry()
    with pytest.raises(ValueError, match="local_bus_secret"):
        TrustInterceptor(reg, trusted_local_sources=frozenset({"local_cli"}))
    owner_id = NodeIdentity.generate()
    node_id = NodeIdentity.generate()
    sig = TrustChain(owner_identity=owner_id).sign_node_registration("n1", node_id.public_key_b64)
    tc_unpinned = TrustChain(require_pinned_owner=True)
    assert tc_unpinned.pinned_owner_public_key_b64 is None
    assert (
        tc_unpinned.verify_node_registration(
            "n1",
            node_id.public_key_b64,
            sig,
            owner_public_key_b64=owner_id.public_key_b64,
        )
        is False
    )


# ── HB-046 & HB-047: Sync Timeout Cancellation & Interpreter Abort Telemetry ──


@pytest.mark.asyncio
async def test_hb046_hb047_timeout_cancellation_and_abort_telemetry() -> None:
    """Bounds runaway VM sync streams with cancellation and preserves abort telemetry/rollback."""
    ws = HCIRWorkspaceState()
    services = KernelServices.create_default(ws, verification_pipeline=create_default_pipeline())
    interp = HCIRInterpreter(ws, services)

    # Slow capability triggers real timeout + cooperative cancellation
    import asyncio as _asyncio

    class _SlowWaitExecutor:
        @property
        def is_available(self) -> bool:
            return True

        async def execute(self, params: dict[str, Any]) -> dict[str, Any]:
            await _asyncio.sleep(1.0)
            return {"ok": True}

    services.capability_resolver.register(
        CapabilityImplementation(
            capability_name="math.slow_wait",
            implementation_id="slow_wait_impl",
            executor=_SlowWaitExecutor(),
        )
    )
    if services.capability_resolver.sandbox_manager is not None:
        services.capability_resolver.sandbox_manager.register_policy(
            SandboxedCapabilityPolicy(
                capability_name="math.slow_wait",
                provider_id="slow_wait_impl",
                trust_level=TrustLevel.SYSTEM,
            )
        )
    slow_stream = InstructionStream(
        author="timeout_test",
        instructions=[
            Instruction(
                opcode=Opcode.EXECUTE,
                params={"capability": "math.slow_wait", "bind": "$r0"},
            ),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
        ],
    )
    with pytest.raises(TimeoutError, match="timed out"):
        _run_vm_stream_raw_sync(slow_stream, workspace=ws, services=services, timeout_s=0.05)
    with pytest.raises(TimeoutError, match="timed out"):
        execute_instruction_stream_sync(
            slow_stream, workspace=ws, services=services, timeout_s=0.05
        )

    # Failed stream does not coerce into success dict
    fail_stream = InstructionStream(
        author="fail_test",
        instructions=[
            Instruction(
                opcode=Opcode.EXECUTE,
                params={"capability": "nonexistent.illegal_syscall", "bind": "$r0"},
            ),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
        ],
    )
    assert execute_instruction_stream_sync(fail_stream, workspace=ws, services=services) is None

    # Early abort rolls back atomic commits and populates terminal telemetry
    abort_stream = InstructionStream(
        author="abort_test",
        instructions=[
            Instruction(
                opcode=Opcode.ASSERT,
                params={
                    "node_data": GoalNode(
                        id="g_abort_tx", description="should rollback"
                    ).model_dump(),
                },
            ),
            Instruction(
                opcode=Opcode.EXECUTE,
                params={"capability": "nonexistent.capability", "bind": "$r0"},
            ),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["ok"]}),
        ],
    )
    res, rcpt = await interp.execute_with_receipt(abort_stream)
    assert res.success is False
    assert ws.get_node("g_abort_tx") is None  # rolled back atomically
    assert rcpt.capabilities_attempted == ["nonexistent.capability"]
    assert rcpt.capabilities_failed == ["nonexistent.capability"]
    assert len(rcpt.compensated_transactions) == 1


# ── HB-048, HB-049 & HB-007: Constitutional Allowlist & Planner Capacity ─────


def test_hb048_hb049_hb007_constitutional_allowlist_and_planner_capacity() -> None:
    """Superseding PERSISTENT skills requires ACTIVE status; rejected commits do not pollute planner."""
    ws = HCIRWorkspaceState()
    ws._tier = WorkspaceTier.PERSISTENT  # type: ignore[attr-defined]
    verifier = ConstitutionalVerifier()
    tm = TransactionManager(ws, verification_stages=[verifier])

    sk_old = SkillNode(id="sk_old", skill_name="old", lifecycle=NodeLifecycle.ACTIVE)
    assert tm.commit(
        HCIRTransaction(
            author="seed",
            operations=[
                TransactionOperation(op=TransactionOp.UPSERT_NODE, node_data=sk_old.model_dump())
            ],
        )
    ).is_committed

    for bad_lc in (
        NodeLifecycle.CREATED,
        NodeLifecycle.OBSERVED,
        NodeLifecycle.VALIDATED,
        NodeLifecycle.ARCHIVED,
        NodeLifecycle.FORGOTTEN,
    ):
        sk_bad = SkillNode(id=f"sk_{bad_lc.value}", skill_name="repl", lifecycle=bad_lc)
        tx = tm.commit(
            HCIRTransaction(
                author="updater",
                metadata={"supersedes": sk_bad.id},
                operations=[
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE, node_data=sk_bad.model_dump()
                    ),
                    TransactionOperation(op=TransactionOp.REMOVE_NODE, node_id="sk_old"),
                ],
            )
        )
        assert not tx.is_committed

    sk_active = SkillNode(id="sk_active_repl", skill_name="repl_ok", lifecycle=NodeLifecycle.ACTIVE)
    tx_ok = tm.commit(
        HCIRTransaction(
            author="updater",
            metadata={"supersedes": sk_active.id},
            operations=[
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE, node_data=sk_active.model_dump()
                ),
                TransactionOperation(op=TransactionOp.REMOVE_NODE, node_id="sk_old"),
            ],
        )
    )
    assert tx_ok.is_committed

    # Planner rejects registration when workspace commit vetoes it, and strictly enforces _MAX_SKILLS
    class _RejectingWorkspace(HCIRWorkspaceState):
        def commit_operations(self, operations: Any, author: str = "test", **kwargs: Any) -> Any:
            return HCIRTransaction(author=author, status=TransactionStatus.REJECTED)

    planner = UniversalSymbolicPlanner()
    sk_vetoed = SkillNode(id="sk_vetoed", skill_name="vetoed")
    planner._register_skill_node(sk_vetoed, workspace=_RejectingWorkspace())
    assert "sk_vetoed" not in planner.consolidated_skills

    # Saturate with _MAX_SKILLS unprotected skills, then add one more and confirm eviction + context cleanup
    for i in range(_MAX_SKILLS):
        sk_i = SkillNode(
            id=f"sk_cap_{i}",
            skill_name=f"cap_{i}",
            alpha_success=1.0 + i,
            beta_failure=1.0,
        )
        planner._register_skill_node(sk_i)
        planner._record_skill_context_outcome("ctx_1", sk_i.id, progressed=(i > 0))
    assert len(planner.consolidated_skills) == _MAX_SKILLS
    assert "sk_cap_0" in planner.consolidated_skills
    assert "sk_cap_0" in planner._skill_context_stats["ctx_1"]

    planner._register_skill_node(
        SkillNode(id="sk_cap_extra", skill_name="extra", alpha_success=10.0, beta_failure=1.0)
    )
    assert len(planner.consolidated_skills) == _MAX_SKILLS
    assert "sk_cap_0" not in planner.consolidated_skills
    assert "sk_cap_0" not in planner._skill_context_stats.get("ctx_1", {})

    # If saturated exclusively with core_prior/plugin_seed, refuse overflow
    protected_planner = UniversalSymbolicPlanner()
    for i in range(_MAX_SKILLS):
        protected_planner._register_skill_node(
            SkillNode(id=f"sk_prot_{i}", skill_name=f"p_{i}", tags=["core_prior"])
        )
    protected_planner._register_skill_node(SkillNode(id="sk_overflow", skill_name="overflow"))
    assert len(protected_planner.consolidated_skills) == _MAX_SKILLS
    assert "sk_overflow" not in protected_planner.consolidated_skills


# ── Residual VM, Receipt, Replay, Context, Learner, Beliefs, Index & Theory ─


@pytest.mark.asyncio
async def test_residual_vm_verifier_receipt_replay_and_context_hardening() -> None:
    """Verifies stream_verifier bind_all/read checks, strict digests, ReplayDebugger, and require_context."""
    # bind_all only valid on UNIFY
    bad_bind_all = InstructionStream(
        author="test",
        instructions=[
            Instruction(opcode=Opcode.QUERY, params={"node_type": "goal", "bind_all": "$r0"}),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
        ],
    )
    assert any(i.severity == "error" for i in verify_stream(bad_bind_all))

    # Unbound read on BRANCH/EXECUTE caught statically
    bad_branch_read = InstructionStream(
        author="test",
        instructions=[
            Instruction(
                opcode=Opcode.BRANCH,
                params={"condition": "if_bound", "register": "$r3", "target_label": "end"},
            ),
            Instruction(opcode=Opcode.RETURN, label="end", params={"yield": ["ok"]}),
        ],
    )
    assert any(i.severity == "error" for i in verify_stream(bad_branch_read))

    # Strict canonicalization rejects non-string dict keys and NaN/Inf
    bad_stream = InstructionStream(
        author="test",
        instructions=[Instruction(opcode=Opcode.RETURN, params={"nested": {1: "non_str"}})],
    )
    with pytest.raises(TypeError, match="Non-string dict key"):
        bad_stream.compute_full_hash()
    with pytest.raises(TypeError, match="Non-string dict key"):
        ExecutionReceipt(outputs={"nested": {1: "bad"}}).compute_certificate_hash()

    # Full 64-hex hashes, state hashes, runtime unbound RETURN rejection, and ReplayDebugger hardening
    ws = HCIRWorkspaceState()
    services = KernelServices.create_default(ws, verification_pipeline=create_default_pipeline())

    class _AddExecutor:
        @property
        def is_available(self) -> bool:
            return True

        async def execute(self, params: dict[str, Any]) -> dict[str, Any]:
            return {"sum": int(params.get("a", 0)) + int(params.get("b", 0))}

    services.capability_resolver.register(
        CapabilityImplementation(
            capability_name="math.add_test",
            implementation_id="add_test_impl",
            executor=_AddExecutor(),
        )
    )
    if services.capability_resolver.sandbox_manager is not None:
        services.capability_resolver.sandbox_manager.register_policy(
            SandboxedCapabilityPolicy(
                capability_name="math.add_test",
                provider_id="add_test_impl",
                trust_level=TrustLevel.SYSTEM,
            )
        )
    interp = HCIRInterpreter(ws, services)

    math_stream = InstructionStream(
        author="math_tester",
        instructions=[
            Instruction(
                opcode=Opcode.EXECUTE,
                params={"capability": "math.add_test", "params": {"a": 2, "b": 3}, "bind": "$r0"},
            ),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
        ],
    )
    res_ok, rcpt = await interp.execute_with_receipt(math_stream)
    assert res_ok.success is True
    assert len(rcpt.instruction_stream_full_hash) == 64
    assert len(rcpt.semantic_stream_hash) == 64
    assert rcpt.input_state_hash and rcpt.final_state_hash
    assert len(rcpt.capability_calls) == 1

    dbg = ReplayDebugger(services)
    # Without expected_receipt or recorded outcomes, math.* is blocked by default -> UNVERIFIABLE
    no_rcpt_steps = await dbg.replay_stream(math_stream)
    assert no_rcpt_steps.status == ReplayStatus.UNVERIFIABLE
    assert "error" in no_rcpt_steps[0].syscall_result

    # Unbound RETURN fails at runtime too
    unbound_ret = InstructionStream(
        author="ret_test",
        instructions=[Instruction(opcode=Opcode.RETURN, params={"yield": ["$r6"]})],
    )
    res_unbound = await interp.execute(unbound_ret)
    assert res_unbound.success is False

    # TransactionManager with require_context=True rejects None and unknown context objects
    tm_strict = TransactionManager(
        ws, verification_stages=create_default_pipeline(), require_context=True
    )
    tx_no_ctx = HCIRTransaction(
        author="ctx_test",
        operations=[
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_data=GoalNode(id="g_ctx", description="ctx").model_dump(),
            )
        ],
    )
    assert not tm_strict.commit(tx_no_ctx).is_committed
    assert not tm_strict.commit(tx_no_ctx, context={"fake": True}).is_committed  # type: ignore[arg-type]


def test_residual_multitier_belief_index_eligibility_and_theory_precedence() -> None:
    """Verifies LibraryLearner rollback, WorldBelief persistence/recovery, Index rollback, SNN bounds, and theory precedence."""
    # LibraryLearner rolls back brain tier when persistent commit fails
    tw = TieredWorkspace()
    learner = LibraryLearner(min_mdl_gain=0.05)
    for ep in range(3):
        learner.record_stream(
            InstructionStream(
                author="ll_test",
                instructions=[
                    Instruction(
                        opcode=Opcode.EXECUTE,
                        params={"capability": "motor.move", "params": {"dx": 1}, "bind": "$r0"},
                    ),
                    Instruction(
                        opcode=Opcode.EXECUTE,
                        params={
                            "capability": "motor.grab",
                            "params": {"target": "$r0"},
                            "bind": "$r1",
                        },
                    ),
                    Instruction(opcode=Opcode.RETURN, params={"yield": ["$r1"]}),
                ],
            ),
            episode_epoch=ep,
        )

    orig_persistent_commit = tw.persistent.commit_operations

    def veto_persistent(ops: Any, **kwargs: Any) -> HCIRTransaction:
        return HCIRTransaction(author="veto", status=TransactionStatus.REJECTED)

    tw.persistent.commit_operations = veto_persistent  # type: ignore[method-assign]
    summary = learner.sleep_consolidation(tw, tenant_id="default")
    tw.persistent.commit_operations = orig_persistent_commit  # type: ignore[method-assign]
    assert summary["promoted_count"] == 0
    assert tw.brain.graph.nodes_by_type(SkillNode(skill_name="x").node_type) == []

    # WorldBeliefNode commits through TransactionManager with valid category and recovers after contradiction
    ws_b = HCIRWorkspaceState()
    tm_b = TransactionManager(ws_b, verification_stages=create_default_pipeline())
    wb = WorldBeliefNode(belief_id="b_door", subject="door", predicate="state", value="open")
    wb.update_distribution({"open": 0.8, "closed": 0.2})
    wb.update_distribution({"open": 0.0, "closed": 0.0})
    assert wb.contradicted is True and wb.value is None
    assert wb.update_distribution({"open": 0.1, "closed": 0.9})["closed"] == pytest.approx(0.9)
    assert wb.contradicted is False

    res_wb = tm_b.commit(
        HCIRTransaction(author="wb_test", operations=wb.to_transaction_operations())
    )
    assert res_wb.is_committed
    stored_node = ws_b.get_node("b_door")
    assert stored_node is not None and isinstance(stored_node, BeliefNode)
    rehydrated = WorldBeliefNode.from_node_data(stored_node.model_dump())
    assert rehydrated.distribution["closed"] == pytest.approx(0.9)
    assert rehydrated.contradicted is False

    # WorldBeliefGraph deduplicates repeated (belief_id, evidence_source, value)
    wbg = WorldBeliefGraph()
    hyp = InterpretedBeliefHypothesis(
        subject="door", predicate="state", value="open", confidence=0.6, evidence_source="cam_1"
    )
    wbg.ingest_hypotheses([hyp])
    wbg.ingest_hypotheses([hyp])
    assert wbg.get_belief("b_door_state") is not None
    assert len(wbg.get_belief("b_door_state").evidence_sources) == 1  # type: ignore[union-attr]

    # HierarchicalCorpusIndex rolls back previously committed node batch when edge batch fails
    ws_idx = HCIRWorkspaceState()
    tm_idx = TransactionManager(ws_idx, verification_stages=create_default_pipeline())
    ws_idx.attach_transaction_manager(tm_idx)
    orig_commit = ws_idx.commit_operations

    def fail_edge_batch(operations: Any, author: str = "idx", **kwargs: Any) -> HCIRTransaction:
        if any(op.op == TransactionOp.UPSERT_EDGE for op in operations):
            return HCIRTransaction(author=author, status=TransactionStatus.REJECTED)
        return orig_commit(operations, author=author, **kwargs)

    ws_idx.commit_operations = fail_edge_batch  # type: ignore[method-assign]
    span_store = InMemorySpanStore()
    ingest_text(
        span_store,
        "Alpha requires Beta.\nBeta causes Gamma.\n" * 6,
        tenant_id="t1",
        doc_id="doc_rb",
        target_span_bytes=120,
        min_span_bytes=40,
        overlap_bytes=0,
    )
    corpus_idx = HierarchicalCorpusIndex(use_native_graph=False)
    with pytest.raises(RuntimeError, match="edge commit rejected"):
        corpus_idx.build_from_span_store(
            span_store, tenant_id="t1", doc_id="doc_rb", workspace=ws_idx
        )
    assert ws_idx.graph.node_count == 0

    # SpikingEligibilityTracker bounds witnesses and avoids redundant record_causal_rule calls
    class _CountingKB(TransitionKnowledgeBase):
        def __init__(self) -> None:
            super().__init__()
            self.rule_calls = 0

        def record_causal_rule(self, *args: Any, **kwargs: Any) -> Any:
            self.rule_calls += 1
            return super().record_causal_rule(*args, **kwargs)

    kb = _CountingKB()
    tracker = SpikingEligibilityTracker()
    for ep in range(70):
        tracker.record_action("press_btn", step=ep * 2, timestamp=float(ep * 2))
        tracker.attribute_effect(
            "light_on",
            step=ep * 2 + 1,
            timestamp=float(ep * 2 + 1),
            promote_coincidences=2,
            transition_kb=kb,
            episode_id=f"ep_{ep}",
            event_id=f"ev_{ep}",
        )
    assert len(tracker._pair_witnesses[("press_btn", "light_on")]) <= 64
    calls_before = kb.rule_calls
    tracker.attribute_effect(
        "light_on",
        step=200,
        timestamp=200.0,
        promote_coincidences=2,
        transition_kb=kb,
        episode_id="ep_69",
        event_id="ev_dup",
    )
    assert kb.rule_calls == calls_before

    # HCIRSymbolicWorldTheory suppresses older ACTIVE persistent rule when newer ARCHIVED rule exists in brain
    tw_th = TieredWorkspace()
    base_ts = time.time()
    older_active = LearnedRuleNode(
        id="rule_superseded",
        condition="c",
        prediction="p",
        lifecycle=NodeLifecycle.ACTIVE,
        provenance=Provenance(created_by="seed", timestamp=base_ts),
    )
    newer_archived = LearnedRuleNode(
        id="rule_superseded",
        condition="c",
        prediction="p",
        lifecycle=NodeLifecycle.ARCHIVED,
        provenance=Provenance(created_by="retire", timestamp=base_ts + 5.0),
    )
    tw_th.persistent.commit_operations(
        [TransactionOperation(op=TransactionOp.UPSERT_NODE, node_data=older_active.model_dump())],
        author="test",
        grant=tw_th.system_grant,
    )
    tw_th.brain.commit_operations(
        [TransactionOperation(op=TransactionOp.UPSERT_NODE, node_data=newer_archived.model_dump())],
        author="test",
        grant=tw_th.system_grant,
    )
    theory = HCIRSymbolicWorldTheory()
    theory.hydrate_from_workspace(tw_th)
    assert "rule_superseded" not in theory.learned_rules
