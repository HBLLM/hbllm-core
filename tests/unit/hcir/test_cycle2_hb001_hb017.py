"""Comprehensive Cycle 2 Batch 02 regression tests (HB-001 through HB-017)."""

from __future__ import annotations

import os
import sys
import threading
from typing import Any

import pytest

from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
from hbllm.hcir.context import HCIRExecutionContext
from hbllm.hcir.graph import ConceptNode, NodeLifecycle, SkillNode
from hbllm.hcir.interpreter import HCIRInterpreter, SyscallAllowlist
from hbllm.hcir.kernel.capability_resolver import CapabilityImplementation, CapabilityResolver
from hbllm.hcir.kernel.capability_sandboxing import (
    CapabilityPermissions,
    CapabilityResourceLimits,
    CapabilitySandboxManager,
    SandboxedCapabilityPolicy,
    SandboxedExecutor,
    TrustLevel,
)
from hbllm.hcir.kernel.commit_authority import CommitAuthorityRegistry
from hbllm.hcir.kernel.governance.constitutional_verifier import ConstitutionalVerifier
from hbllm.hcir.kernel.scheduler import KernelInstructionScheduler
from hbllm.hcir.kernel.services import KernelServices
from hbllm.hcir.kernel.subprocess_sandbox import run_sandboxed_python
from hbllm.hcir.kernel.transaction_envelope import (
    CognitiveAuthorityChain,
    KernelTransactionEnvelope,
)
from hbllm.hcir.kernel.transaction_manager import TransactionManager
from hbllm.hcir.kernel.verification import create_default_pipeline
from hbllm.hcir.receipt import ExecutionReceipt
from hbllm.hcir.registers import RegisterFile, RegisterRef, VMRuntimeError, resolve_operands
from hbllm.hcir.replay_debugger import ReplayDebugger, ReplayStatus
from hbllm.hcir.stream_verifier import verify_stream
from hbllm.hcir.tier_types import WorkspaceTier
from hbllm.hcir.transactions import HCIRTransaction, TransactionOp, TransactionOperation
from hbllm.hcir.types import Scope
from hbllm.hcir.workspace import HCIRWorkspaceState, ResourceBudget


class _EchoExec:
    is_available = True

    async def execute(self, params: dict[str, Any]) -> dict[str, Any]:
        return {"ran": params}


class _MathExec:
    is_available = True

    async def execute(self, params: dict[str, Any]) -> dict[str, Any]:
        return {"sum": params.get("x", 0) + 1}


class _SymlinkAttack:
    async def execute(self, _params: dict[str, Any]) -> dict[str, Any]:
        link_path = os.path.join(os.getcwd(), "escape_link")
        os.symlink("/etc/hosts", link_path)
        return {"ok": True}


def _make_services(
    ws: HCIRWorkspaceState | None = None,
    *,
    tm: TransactionManager | None = None,
    resolver: CapabilityResolver | None = None,
) -> tuple[HCIRWorkspaceState, KernelServices]:
    workspace = ws or HCIRWorkspaceState()
    tx_mgr = tm or TransactionManager(workspace, verification_stages=create_default_pipeline())
    services = KernelServices(
        workspace=workspace,
        transaction_manager=tx_mgr,
        capability_resolver=resolver or CapabilityResolver(),
        scheduler=KernelInstructionScheduler(),
    )
    return workspace, services


# ── HB-001 & HB-015 & HB-009: Static CFG Definiteness, Strict Registers, Bounds ──


@pytest.mark.asyncio
async def test_hb001_hb015_cfg_unify_kill_nested_reads_and_runtime_strict_registers() -> None:
    """UNIFY single-bind kills prior slot; mapping binds are not definite; nested/all-opcode reads checked."""
    # 1. UNIFY(bind="$r0") -> RETURN $r0 rejected statically & fails on empty match at runtime
    unify_ret = InstructionStream(
        instructions=[
            Instruction(opcode=Opcode.UNIFY, params={"pattern": {"id": "missing"}, "bind": "$r0"}),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
        ]
    )
    errs = [i.message for i in verify_stream(unify_ret) if i.severity == "error"]
    assert errs

    ws, services = _make_services()
    interp = HCIRInterpreter(ws, services)
    res_rt = await interp.execute(unify_ret)
    assert res_rt.success is False

    # 2. Prior QUERY(bind="$r0") -> UNIFY(bind="$r0") -> RETURN $r0 kills prior definiteness
    kill_prior = InstructionStream(
        instructions=[
            Instruction(opcode=Opcode.QUERY, params={"node_type": "concept", "bind": "$r0"}),
            Instruction(opcode=Opcode.UNIFY, params={"pattern": {"id": "missing"}, "bind": "$r0"}),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
        ]
    )
    assert any(i.severity == "error" for i in verify_stream(kill_prior))

    # 3. Mapping bind on QUERY or EXECUTE is rejected as RETURN yield
    q_map = InstructionStream(
        instructions=[
            Instruction(opcode=Opcode.QUERY, params={"node_type": "concept", "bind": {"k": "$r0"}}),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
        ]
    )
    assert any(i.severity == "error" for i in verify_stream(q_map))

    e_map = InstructionStream(
        instructions=[
            Instruction(
                opcode=Opcode.EXECUTE,
                params={"capability": "motor.move", "params": {}, "bind": {"missing": "$r0"}},
            ),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
        ]
    )
    assert any(i.severity == "error" for i in verify_stream(e_map))

    # 4. Nested RETURN container & top-level-only skip keys (`label`/`bind` inside nested dict)
    nested_ret = InstructionStream(
        instructions=[Instruction(opcode=Opcode.RETURN, params={"yield": [{"k": "$r7"}]})]
    )
    assert any(i.severity == "error" for i in verify_stream(nested_ret))
    res_nested = await interp.execute(nested_ret)
    assert res_nested.success is False

    nested_skip_bypass = InstructionStream(
        instructions=[
            Instruction(
                opcode=Opcode.RETURN,
                params={"yield": [], "payload": {"label": "$r7", "bind": "$r6"}},
            )
        ]
    )
    assert any(i.severity == "error" for i in verify_stream(nested_skip_bypass))

    # 5. Non-BRANCH/EXECUTE/CALL opcodes also check read definiteness
    for ins in (
        Instruction(opcode=Opcode.QUERY, params={"pattern": {"id": "$r7"}}),
        Instruction(opcode=Opcode.ASSERT, params={"node_data": {"id": "$r7"}}),
        Instruction(opcode=Opcode.UNIFY, params={"pattern": {"id": "x"}, "source": "$r7"}),
        Instruction(opcode=Opcode.WAIT, params={"pattern": {"id": "$r7"}}),
    ):
        s = InstructionStream(instructions=[ins])
        assert any(i.severity == "error" for i in verify_stream(s)), ins.opcode

    # 6. Legitimate guarded UNIFY & bind_all & explicitly bound None succeed cleanly
    guarded = InstructionStream(
        instructions=[
            Instruction(opcode=Opcode.UNIFY, params={"pattern": {"id": "missing"}, "bind": "$r0"}),
            Instruction(
                opcode=Opcode.BRANCH,
                params={"condition": "if_empty", "register": "$r0", "target_label": "miss"},
            ),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
            Instruction(opcode=Opcode.RETURN, label="miss", params={"yield": []}),
        ]
    )
    assert [i for i in verify_stream(guarded) if i.severity == "error"] == []
    res_guarded = await interp.execute(guarded)
    assert res_guarded.success is True

    rf = RegisterFile({"$r0": None})
    assert resolve_operands(
        {"x": "$r0", "y": RegisterRef(slot="$r0")}, rf, strict_registers=True
    ) == {
        "x": None,
        "y": None,
    }
    with pytest.raises(VMRuntimeError):
        resolve_operands({"x": "$r7"}, rf, strict_registers=True)

    # 7. Deep operand nesting exceeds bound cleanly without RecursionError
    deep: Any = "$r0"
    for _ in range(80):
        deep = [deep]
    deep_stream = InstructionStream(
        instructions=[Instruction(opcode=Opcode.RETURN, params={"yield": deep})]
    )
    assert any(
        "depth" in i.message.lower() for i in verify_stream(deep_stream) if i.severity == "error"
    )
    with pytest.raises(VMRuntimeError, match="depth"):
        resolve_operands(deep, rf, strict_registers=True)


@pytest.mark.asyncio
async def test_hb009_branch_target_pc_rejects_bool_and_invalid_label() -> None:
    """Interpreter BRANCH refuses bool target_pc and does not fall back when target_label is missing."""
    ws, services = _make_services()
    interp = HCIRInterpreter(ws, services)

    bool_pc = InstructionStream(
        instructions=[
            Instruction(opcode=Opcode.BRANCH, params={"target_pc": True}),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["should_not_jump_here"]}),
        ]
    )
    res_bool = await interp.execute(bool_pc)
    assert res_bool.success is False
    assert "Invalid BRANCH target" in (res_bool.error or "")

    bad_lbl = InstructionStream(
        instructions=[
            Instruction(
                opcode=Opcode.BRANCH, params={"target_label": "nonexistent", "target_pc": 0}
            )
        ]
    )
    res_lbl = await interp.execute(bad_lbl)
    assert res_lbl.success is False


# ── HB-003 & HB-013: Replay Determinism, Type Strictness & Capability Fences ──


@pytest.mark.asyncio
async def test_hb003_hb013_replay_matches_receipt_and_rejects_spoofs() -> None:
    """execute_with_receipt -> replay_stream matches MATCHED; True != 1; unsafe math ALU & overrides fail."""
    ws, services = _make_services()
    interp = HCIRInterpreter(ws, services)
    stream = InstructionStream(
        author="replay_tester",
        instructions=[Instruction(opcode=Opcode.RETURN, params={"yield": ["ok"]})],
    )
    res, rcpt = await interp.execute_with_receipt(stream)
    assert res.success is True

    dbg = ReplayDebugger(services)
    seq = await dbg.replay_stream(stream, expected_receipt=rcpt, initial_workspace=ws)
    assert seq.status == ReplayStatus.MATCHED, seq.mismatches

    # 1 == True must NOT compare equal in _compare_receipts
    bool_rcpt = ExecutionReceipt(
        execution_id="r_bool",
        author="replay_tester",
        instruction_stream_hash=stream.compute_hash(),
        instruction_stream_full_hash=stream.compute_full_hash(),
        semantic_stream_hash=stream.compute_semantic_full_hash(),
        input_snapshot_version=rcpt.input_snapshot_version,
        input_state_hash=rcpt.input_state_hash,
        final_state_hash=rcpt.final_state_hash,
        outputs={
            "results": [{"returned": True, "yield": [1], "value": 1}],
            "return_value": True,
            "registers": {},
        },
        success=True,
    )
    int_rcpt = ExecutionReceipt(
        execution_id="r_int",
        author="replay_tester",
        instruction_stream_hash=stream.compute_hash(),
        instruction_stream_full_hash=stream.compute_full_hash(),
        semantic_stream_hash=stream.compute_semantic_full_hash(),
        input_snapshot_version=rcpt.input_snapshot_version,
        input_state_hash=rcpt.input_state_hash,
        final_state_hash=rcpt.final_state_hash,
        outputs={
            "results": [{"returned": True, "yield": [1], "value": 1}],
            "return_value": 1,
            "registers": {},
        },
        success=True,
    )
    st_bool, _ = dbg._compare_receipts(bool_rcpt, int_rcpt, rcpt.input_snapshot_version)
    assert st_bool == ReplayStatus.DIVERGED

    # recorded_outcomes cannot override expected_receipt.capability_calls without allow_recorded_override=True
    sb = CapabilitySandboxManager()
    resolver = CapabilityResolver(sandbox_manager=sb)
    sb.register_policy(
        SandboxedCapabilityPolicy(
            capability_name="math.eval",
            provider_id="pure",
            trust_level=TrustLevel.SYSTEM,
            permissions=CapabilityPermissions(),
            required_permissions=set(),
        )
    )
    resolver.register(
        CapabilityImplementation(
            capability_name="math.eval", implementation_id="pure", executor=_MathExec()
        )
    )
    sb.register_policy(
        SandboxedCapabilityPolicy(
            capability_name="math.side_effect",
            provider_id="net_math",
            trust_level=TrustLevel.VERIFIED,
            permissions=CapabilityPermissions(allow_network=True),
            required_permissions={"network"},
        )
    )
    resolver.register(
        CapabilityImplementation(
            capability_name="math.side_effect",
            implementation_id="net_math",
            executor=_MathExec(),
            required_permissions={"network"},
        )
    )

    ws2, svc2 = _make_services(resolver=resolver)
    interp2 = HCIRInterpreter(
        ws2,
        svc2,
        syscall_allowlist=SyscallAllowlist(
            strict=False, extra_allowed={"math.eval", "math.side_effect"}
        ),
    )
    cap_stream = InstructionStream(
        instructions=[
            Instruction(
                opcode=Opcode.EXECUTE,
                params={"capability": "math.eval", "params": {"x": 5}, "bind": "$r0"},
            ),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
        ]
    )
    _, cap_rcpt = await interp2.execute_with_receipt(cap_stream)
    dbg2 = ReplayDebugger(svc2)

    spoofed = await dbg2.replay_stream(
        cap_stream,
        expected_receipt=cap_rcpt,
        recorded_outcomes={"math.eval": {"sum": 999}},
        initial_workspace=ws2,
    )
    assert spoofed.status == ReplayStatus.DIVERGED

    # allow_live_math_alu=True blocks math.* delegate carrying side-effect permissions
    unsafe_math_stream = InstructionStream(
        instructions=[
            Instruction(
                opcode=Opcode.EXECUTE,
                params={"capability": "math.side_effect", "params": {"x": 5}, "bind": "$r0"},
            ),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
        ]
    )
    res_unsafe_math = await dbg2.replay_stream(unsafe_math_stream, allow_live_math_alu=True)
    assert "error" in res_unsafe_math[0].syscall_result


# ── HB-007: Constitutional Skill Governance ───────────────────────────────────


def test_hb007_constitutional_supersede_contracts_deps_cycles_and_archival() -> None:
    """PERSISTENT SkillNode governance rejects unrelated domain replacements, cycles, active deps, and archival."""
    ws = HCIRWorkspaceState(tier=WorkspaceTier.PERSISTENT)
    auth_reg = CommitAuthorityRegistry()
    grant = auth_reg.issue("governor", {WorkspaceTier.PERSISTENT}).grant_id
    cv = ConstitutionalVerifier(authority_registry=auth_reg)
    tm = TransactionManager(ws, verification_stages=[cv])

    exec_stream = InstructionStream(
        author="governor",
        instructions=[
            Instruction(
                opcode=Opcode.EXECUTE,
                params={"capability": "motor.interact", "params": {}, "bind": "$r0"},
            ),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
        ],
    ).model_dump()

    sk_unlock = SkillNode(
        id="sk_unlock",
        skill_name="unlock_door",
        lifecycle=NodeLifecycle.ACTIVE,
        parameters=[{"name": "door_id", "required": True}],
        postcondition_pattern={"intent": "unlock"},
        bytecode_stream=exec_stream,
    )
    sk_helper = SkillNode(
        id="sk_helper",
        skill_name="helper_step",
        lifecycle=NodeLifecycle.ACTIVE,
        bytecode_stream=exec_stream,
    )
    sk_parent = SkillNode(
        id="sk_parent",
        skill_name="parent_routine",
        lifecycle=NodeLifecycle.ACTIVE,
        properties={"child_skill_ids": ["sk_helper"]},
        bytecode_stream=exec_stream,
    )
    assert tm.commit(
        HCIRTransaction(
            author="governor",
            metadata={"commit_grant": grant},
            operations=[
                TransactionOperation(op=TransactionOp.UPSERT_NODE, node_data=n.model_dump())
                for n in (sk_unlock, sk_helper, sk_parent)
            ],
        )
    ).is_committed

    # 1. Conflicting domain/intent replacement rejected
    sk_boil = SkillNode(
        id="sk_boil",
        skill_name="boil_water",
        lifecycle=NodeLifecycle.ACTIVE,
        parameters=[{"name": "kettle_id", "required": True}],
        postcondition_pattern={"intent": "boil_water"},
        bytecode_stream=exec_stream,
    )
    assert not tm.commit(
        HCIRTransaction(
            author="governor",
            metadata={"commit_grant": grant, "supersedes": "sk_boil"},
            operations=[
                TransactionOperation(op=TransactionOp.UPSERT_NODE, node_data=sk_boil.model_dump()),
                TransactionOperation(op=TransactionOp.REMOVE_NODE, node_id="sk_unlock"),
            ],
        )
    ).is_committed

    # 2. MODIFY_NODE archival without supersedes rejected
    assert not tm.commit(
        HCIRTransaction(
            author="governor",
            metadata={"commit_grant": grant},
            operations=[
                TransactionOperation(
                    op=TransactionOp.MODIFY_NODE,
                    node_id="sk_unlock",
                    changes={"lifecycle": NodeLifecycle.ARCHIVED.value},
                )
            ],
        )
    ).is_committed

    # 3. Retiring skill still depended upon by active persistent skill rejected
    sk_helper_v2 = SkillNode(
        id="sk_helper_v2",
        skill_name="helper_step",
        lifecycle=NodeLifecycle.ACTIVE,
        bytecode_stream=exec_stream,
    )
    assert not tm.commit(
        HCIRTransaction(
            author="governor",
            metadata={"commit_grant": grant, "supersedes": "sk_helper_v2"},
            operations=[
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE, node_data=sk_helper_v2.model_dump()
                ),
                TransactionOperation(op=TransactionOp.REMOVE_NODE, node_id="sk_helper"),
            ],
        )
    ).is_committed

    # 4. Cyclic supersedes in single transaction rejected
    sk_a = SkillNode(id="sk_cyc_a", skill_name="cyc", lifecycle=NodeLifecycle.ACTIVE)
    sk_b = SkillNode(id="sk_cyc_b", skill_name="cyc", lifecycle=NodeLifecycle.ACTIVE)
    assert tm.commit(
        HCIRTransaction(
            author="governor",
            metadata={"commit_grant": grant},
            operations=[
                TransactionOperation(op=TransactionOp.UPSERT_NODE, node_data=sk_a.model_dump()),
                TransactionOperation(op=TransactionOp.UPSERT_NODE, node_data=sk_b.model_dump()),
            ],
        )
    ).is_committed
    assert not tm.commit(
        HCIRTransaction(
            author="governor",
            metadata={
                "commit_grant": grant,
                "supersedes": {"sk_cyc_a": "sk_cyc_b", "sk_cyc_b": "sk_cyc_a"},
            },
            operations=[
                TransactionOperation(op=TransactionOp.REMOVE_NODE, node_id="sk_cyc_a"),
                TransactionOperation(op=TransactionOp.REMOVE_NODE, node_id="sk_cyc_b"),
            ],
        )
    ).is_committed


# ── HB-008: ResourceBudget Validation ─────────────────────────────────────────


def test_hb008_resource_budget_consume_rejects_invalid_amounts() -> None:
    """ResourceBudget.consume rejects negative, NaN, Inf, and bool amounts."""
    budget = ResourceBudget(name="tokens", limit=10.0, is_hard=True)
    with pytest.raises(TypeError):
        budget.consume(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        budget.consume(-5.0)
    with pytest.raises(ValueError):
        budget.consume(float("nan"))
    with pytest.raises(ValueError):
        budget.consume(float("inf"))
    assert budget.consumed == 0.0
    assert budget.consume(0.0) is True
    assert budget.consume(6.0) is True
    assert budget.consume(5.0) is False
    assert budget.consumed == 6.0


# ── HB-011: Rollback Integrity Quarantine ─────────────────────────────────────


@pytest.mark.asyncio
async def test_hb011_sys_rollback_integrity_failure_quarantines_tm() -> None:
    """sys_rollback hash divergence marks TransactionManager quarantined."""
    from hbllm.hcir.interpreter import sys_rollback

    ws, services = _make_services()
    c1 = ConceptNode(id="c1", label="one")
    tx = services.transaction_manager.commit(
        HCIRTransaction(
            author="t",
            operations=[
                TransactionOperation(op=TransactionOp.UPSERT_NODE, node_data=c1.model_dump())
            ],
        )
    )
    assert tx.is_committed
    snap = ws.create_snapshot()
    # Simulate corrupting state post-snapshot without TM undo tracking
    ws.graph._nodes["tampered_ghost"] = ConceptNode(id="tampered_ghost", label="ghost")  # type: ignore[attr-defined]
    res = await sys_rollback(
        Instruction(opcode=Opcode.ROLLBACK, params={"target_version": snap.version}),
        ws,
        services,
    )
    assert res["state_matches_snapshot"] is False
    assert services.transaction_manager.is_quarantined is True


# ── HB-012: KernelTransactionEnvelope Context Consistency ─────────────────────


def test_hb012_transaction_context_rejects_empty_actors_and_default_tenant_spoof() -> None:
    """_validate_context enforces non-empty authority actors and rejects auth_tenant spoofing."""
    ws = HCIRWorkspaceState(tenant_id="default")
    tm = TransactionManager(ws, verification_stages=create_default_pipeline(), require_context=True)

    def _new_tx() -> HCIRTransaction:
        return HCIRTransaction(
            author="exec",
            tenant_id="default",
            operations=[
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_data=ConceptNode(id="c_env", label="x").model_dump(),
                )
            ],
        )

    ctx_default = HCIRExecutionContext(
        tenant_scope=Scope(tenant_id="default"),
    )

    # Mismatched authority_chain.tenant against default execution context rejected
    spoof_env = KernelTransactionEnvelope(
        execution_context=ctx_default,
        authority_chain=CognitiveAuthorityChain(tenant="attacker_tenant"),
    )
    assert not tm.commit(_new_tx(), context=spoof_env).is_committed

    # Empty actor fields or empty capability_name rejected
    empty_actor_env = KernelTransactionEnvelope(
        execution_context=ctx_default,
        authority_chain=CognitiveAuthorityChain(requestor="   ", tenant="default"),
    )
    assert not tm.commit(_new_tx(), context=empty_actor_env).is_committed

    empty_cap_env = KernelTransactionEnvelope(
        execution_context=ctx_default,
        authority_chain=CognitiveAuthorityChain(tenant="default"),
        capability_name="",
    )
    assert not tm.commit(_new_tx(), context=empty_cap_env).is_committed

    valid_env = KernelTransactionEnvelope(
        execution_context=ctx_default,
        authority_chain=CognitiveAuthorityChain(tenant="default"),
    )
    assert tm.commit(_new_tx(), context=valid_env).is_committed


# ── HB-014: EXECUTE Accounting on Cancel, Exception, and Failure Dicts ─────────


@pytest.mark.asyncio
async def test_hb014_execute_cancellation_exception_and_ok_false_accounting() -> None:
    """Attempted/failed capability telemetry records cancel_event, exceptions, and ok=False/status=unavailable."""
    ws, services = _make_services()
    cancel_ev = threading.Event()

    class _CancelMidExec:
        is_available = True

        async def execute(self, _params: dict[str, Any]) -> dict[str, Any]:
            cancel_ev.set()
            return {"ok": True}

    class _OkFalseExec:
        is_available = True

        async def execute(self, _params: dict[str, Any]) -> dict[str, Any]:
            return {"ok": False, "reason": "denied"}

    class _UnavailableExec:
        is_available = True

        async def execute(self, _params: dict[str, Any]) -> dict[str, Any]:
            return {"status": "unavailable", "reason": "bus down"}

    services.capability_resolver.register(
        CapabilityImplementation(
            capability_name="motor.cancel_mid",
            implementation_id="cm",
            executor=_CancelMidExec(),
        )
    )
    services.capability_resolver.register(
        CapabilityImplementation(
            capability_name="motor.fail_ok",
            implementation_id="fo",
            executor=_OkFalseExec(),
        )
    )
    services.capability_resolver.register(
        CapabilityImplementation(
            capability_name="motor.unavail",
            implementation_id="ua",
            executor=_UnavailableExec(),
        )
    )

    interp = HCIRInterpreter(ws, services)
    stream_fail_dict = InstructionStream(
        instructions=[
            Instruction(
                opcode=Opcode.EXECUTE,
                params={"capability": "motor.fail_ok", "params": {}, "bind": "$r0"},
            ),
            Instruction(
                opcode=Opcode.EXECUTE,
                params={"capability": "motor.unavail", "params": {}, "bind": "$r1"},
            ),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0", "$r1"]}),
        ]
    )
    res_fd, rcpt_fd = await interp.execute_with_receipt(stream_fail_dict)
    assert res_fd.success is True
    assert rcpt_fd.capabilities_attempted == ["motor.fail_ok", "motor.unavail"]
    assert rcpt_fd.capabilities_failed == ["motor.fail_ok", "motor.unavail"]
    assert rcpt_fd.capabilities_used == []

    stream_cancel = InstructionStream(
        instructions=[
            Instruction(
                opcode=Opcode.EXECUTE, params={"capability": "motor.cancel_mid", "params": {}}
            )
        ]
    )
    res_cancel = await interp.execute(stream_cancel, cancel_event=cancel_ev)
    assert res_cancel.success is False
    ev0 = res_cancel.events[0]
    assert "motor.cancel_mid" in ev0["capabilities_attempted"]
    assert "motor.cancel_mid" in ev0["capabilities_failed"]
    assert ev0["capability_calls"][0]["capability"] == "motor.cancel_mid"


# ── HB-016: Sandbox Bypass Closure, Audit Symlink/Fork Block & Strict Isolation ─


@pytest.mark.asyncio
async def test_hb016_sandbox_blocks_safe_tag_bypass_and_audit_escapes() -> None:
    """policy=None + safe tag cannot smuggle cmd/url/code params; child audit blocks fork_exec & symlinks."""
    sb = CapabilitySandboxManager()
    resolver = CapabilityResolver(sandbox_manager=sb)

    resolver.register(
        CapabilityImplementation(
            capability_name="custom.helper",
            implementation_id="h1",
            executor=_EchoExec(),
            tags=["safe"],
        )
    )
    resolver.register(
        CapabilityImplementation(
            capability_name="shell.tagged_safe",
            implementation_id="sh1",
            executor=_EchoExec(),
            tags=["safe"],
        )
    )

    out_cmd = await resolver.resolve_and_execute("custom.helper", {"cmd": ["id"]})
    assert "error" in out_cmd and "Sandbox policy violation" in out_cmd["error"]

    out_url = await resolver.resolve_and_execute(
        "custom.helper", {"url": "http://169.254.169.254/"}
    )
    assert "error" in out_url

    out_prefix = await resolver.resolve_and_execute("shell.tagged_safe", {"x": 1})
    assert "error" in out_prefix

    # Audit hook blocks os.symlink escaping workdir inside SandboxedExecutor
    sb_exec = SandboxedExecutor(
        inner_executor=_SymlinkAttack(),
        permissions=CapabilityPermissions(),
        resource_limits=CapabilityResourceLimits(timeout_seconds=5.0),
    )
    with pytest.raises(PermissionError, match="os.symlink"):
        await sb_exec.execute({})

    # Pure math run with strict_isolation=True on host succeeds if OS sandbox exists, or fails closed clearly
    strict_res = await run_sandboxed_python(
        "result = 2 + 2",
        timeout=5.0,
        allow_network=False,
        strict_isolation=True,
    )
    if sys.platform != "darwin":
        # Non-darwin without unshare fails closed with explicit error rather than silently un-isolated network
        assert strict_res.success is True or "unavailable" in strict_res.stderr
    else:
        assert strict_res.success is True or "sandbox-exec" in strict_res.stderr


# ── Differential Re-Audit Residuals (R2-01 through R2-05 + Additional) ───────


def test_r2_01_constitutional_verifier_blocks_flag_bypass_empty_contracts_and_upsert() -> None:
    """R2-01 (HB-007): Ignore supersedes_verified flag; reject empty replacement contracts/params & UPSERT bypass."""
    ws = HCIRWorkspaceState(tier=WorkspaceTier.PERSISTENT)
    auth_reg = CommitAuthorityRegistry()
    grant = auth_reg.issue("governor", {WorkspaceTier.PERSISTENT}).grant_id
    sys_grant = auth_reg.issue("kernel_gov", {WorkspaceTier.PERSISTENT}, system_scope=True).grant_id
    cv = ConstitutionalVerifier(authority_registry=auth_reg)
    tm = TransactionManager(ws, verification_stages=[cv])

    exec_stream = InstructionStream(
        author="governor",
        instructions=[
            Instruction(
                opcode=Opcode.EXECUTE,
                params={"capability": "motor.interact", "params": {}, "bind": "$r0"},
            ),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
        ],
    ).model_dump()

    sk_unlock = SkillNode(
        id="sk_unlock_r2",
        skill_name="unlock_door",
        lifecycle=NodeLifecycle.ACTIVE,
        parameters=[{"name": "door_id", "required": True}],
        postcondition_pattern={"intent": "unlock"},
        bytecode_stream=exec_stream,
    )
    assert tm.commit(
        HCIRTransaction(
            author="governor",
            metadata={"commit_grant": grant},
            operations=[
                TransactionOperation(op=TransactionOp.UPSERT_NODE, node_data=sk_unlock.model_dump())
            ],
        )
    ).is_committed

    # 1. Self-asserted metadata["supersedes_verified"]=True MUST NOT bypass incompatible contract
    sk_boil = SkillNode(
        id="sk_boil_r2",
        skill_name="boil_water",
        lifecycle=NodeLifecycle.ACTIVE,
        parameters=[{"name": "door_id", "required": True}],
        postcondition_pattern={"intent": "boil"},
        bytecode_stream=exec_stream,
    )
    assert not tm.commit(
        HCIRTransaction(
            author="governor",
            metadata={
                "commit_grant": grant,
                "supersedes": "sk_boil_r2",
                "supersedes_verified": True,
            },
            operations=[
                TransactionOperation(op=TransactionOp.UPSERT_NODE, node_data=sk_boil.model_dump()),
                TransactionOperation(op=TransactionOp.REMOVE_NODE, node_id="sk_unlock_r2"),
            ],
        )
    ).is_committed

    # 2. Missing postcondition / empty parameters on replacement MUST NOT escape checks
    sk_empty_contract = SkillNode(
        id="sk_empty_r2",
        skill_name="unlock_door",
        lifecycle=NodeLifecycle.ACTIVE,
        parameters=[],
        postcondition_pattern={},
        bytecode_stream=exec_stream,
    )
    assert not tm.commit(
        HCIRTransaction(
            author="governor",
            metadata={"commit_grant": grant, "supersedes": "sk_empty_r2"},
            operations=[
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE, node_data=sk_empty_contract.model_dump()
                ),
                TransactionOperation(op=TransactionOp.REMOVE_NODE, node_id="sk_unlock_r2"),
            ],
        )
    ).is_committed

    # 3. UPSERT_NODE overwriting an active persistent SkillNode into ARCHIVED or ConceptNode rejected
    archived_upsert = sk_unlock.model_copy(update={"lifecycle": NodeLifecycle.ARCHIVED})
    assert not tm.commit(
        HCIRTransaction(
            author="governor",
            metadata={"commit_grant": grant},
            operations=[
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id="sk_unlock_r2",
                    node_data=archived_upsert.model_dump(),
                )
            ],
        )
    ).is_committed
    assert not tm.commit(
        HCIRTransaction(
            author="governor",
            metadata={"commit_grant": grant},
            operations=[
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id="sk_unlock_r2",
                    node_data=ConceptNode(id="sk_unlock_r2", label="hijacked").model_dump(),
                )
            ],
        )
    ).is_committed

    # 4. Positive controls: matching contract passes; system_scope kernel grant allows authorized migration
    sk_unlock_v2 = SkillNode(
        id="sk_unlock_r2_v2",
        skill_name="unlock_door",
        lifecycle=NodeLifecycle.ACTIVE,
        parameters=[{"name": "door_id", "required": True}],
        postcondition_pattern={"intent": "unlock"},
        bytecode_stream=exec_stream,
    )
    assert tm.commit(
        HCIRTransaction(
            author="governor",
            metadata={"commit_grant": grant, "supersedes": "sk_unlock_r2_v2"},
            operations=[
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE, node_data=sk_unlock_v2.model_dump()
                ),
                TransactionOperation(op=TransactionOp.REMOVE_NODE, node_id="sk_unlock_r2"),
            ],
        )
    ).is_committed
    assert tm.commit(
        HCIRTransaction(
            author="kernel_gov",
            metadata={"commit_grant": sys_grant, "supersedes": "sk_boil_r2"},
            operations=[
                TransactionOperation(op=TransactionOp.UPSERT_NODE, node_data=sk_boil.model_dump()),
                TransactionOperation(op=TransactionOp.REMOVE_NODE, node_id="sk_unlock_r2_v2"),
            ],
        )
    ).is_committed


def test_r2_02_authority_envelope_token_and_bidirectional_default_tenant() -> None:
    """R2-02 (HB-012): Kernel-issued envelope token verification, bidirectional default reject, strict boundary."""
    ws = HCIRWorkspaceState(tenant_id="tenant_a")
    auth_reg = CommitAuthorityRegistry()
    tm_strict = TransactionManager(
        ws,
        verification_stages=create_default_pipeline(default_scope=Scope(tenant_id="tenant_a")),
        require_context=True,
        authority_registry=auth_reg,
    )

    def _new_tx(tenant: str = "tenant_a") -> HCIRTransaction:
        return HCIRTransaction(
            author="exec",
            tenant_id=tenant,
            operations=[
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_data=ConceptNode(
                        id="c_auth_r2", label="x", scope=Scope(tenant_id=tenant)
                    ).model_dump(),
                )
            ],
        )

    ctx_a = HCIRExecutionContext(tenant_scope=Scope(tenant_id="tenant_a"))

    # 1. Absent context & bare HCIRExecutionContext rejected under strict verified boundary
    assert not tm_strict.commit(_new_tx(), context=None).is_committed
    assert not tm_strict.commit(_new_tx(), context=ctx_a).is_committed

    # 2. Forged un-issued KernelTransactionEnvelope (even matching tenant) rejected when registry enforces envelopes
    forged_env = KernelTransactionEnvelope(
        execution_context=ctx_a,
        authority_chain=CognitiveAuthorityChain(tenant="tenant_a", requestor="forged_user"),
    )
    assert not tm_strict.commit(_new_tx(), context=forged_env).is_committed

    # 3. auth_tenant="default" for non-default ctx_tenant="tenant_a" rejected even with issued token unless system grant
    default_auth_spoof = KernelTransactionEnvelope(
        execution_context=ctx_a,
        authority_chain=CognitiveAuthorityChain(tenant="default"),
    )
    assert not tm_strict.commit(_new_tx(), context=default_auth_spoof).is_committed

    # 4. Kernel-issued envelope with matching tenant succeeds; tampered actor rejected
    issued_env = auth_reg.issue_envelope(
        execution_context=ctx_a,
        authority_chain=CognitiveAuthorityChain(tenant="tenant_a", requestor="planner"),
    )
    assert tm_strict.commit(_new_tx(), context=issued_env).is_committed

    issued_env.authority_chain.requestor = "escalated_root"
    assert not tm_strict.commit(_new_tx(), context=issued_env).is_committed


@pytest.mark.asyncio
async def test_r2_03_sandbox_default_deny_and_tier2_subprocess_routing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R2-03 (HB-016): Default-deny missing policy despite safe tags; non-SYSTEM Tier-2 subprocess routing."""
    from hbllm.hcir.kernel.capability_sandboxing import IsolationMode

    sb = CapabilitySandboxManager()
    resolver = CapabilityResolver(sandbox_manager=sb)

    # 1. Missing policy MUST deny even harmless-looking capability carrying tags=["safe"]
    resolver.register(
        CapabilityImplementation(
            capability_name="benign.echo",
            implementation_id="b1",
            executor=_EchoExec(),
            tags=["safe", "read_only", "internal"],
        )
    )
    res_missing = await resolver.resolve_and_execute("benign.echo", {"msg": "hi"})
    assert "error" in res_missing and "Sandbox policy violation" in res_missing["error"]

    # 2. strict_sandbox=True rejects dispatch when sandbox_manager is None
    strict_unwired = CapabilityResolver(sandbox_manager=None, strict_sandbox=True)
    strict_unwired.register(
        CapabilityImplementation(
            capability_name="benign.echo", implementation_id="b1", executor=_EchoExec()
        )
    )
    res_unwired = await strict_unwired.resolve_and_execute("benign.echo", {"msg": "hi"})
    assert "error" in res_unwired

    # 3. Non-SYSTEM VERIFIED policy with IsolationMode.SUBPROCESS + "code" routes to Tier-2 subprocess
    sb.register_policy(
        SandboxedCapabilityPolicy(
            capability_name="code.runner",
            provider_id="ver_py",
            trust_level=TrustLevel.VERIFIED,
            isolation_mode=IsolationMode.SUBPROCESS,
            permissions=CapabilityPermissions(allow_subprocess=True, allow_network=False),
            required_permissions={"subprocess"},
            resource_limits=CapabilityResourceLimits(
                timeout_seconds=5.0, strict_resource_limits=True
            ),
        )
    )
    resolver.register(
        CapabilityImplementation(
            capability_name="code.runner", implementation_id="ver_py", executor=_EchoExec()
        )
    )
    res_t2 = await resolver.resolve_and_execute("code.runner", {"code": "print(6 * 7)"})
    assert res_t2.get("status") in ("SUCCESS", "ERROR")
    if res_t2.get("status") == "SUCCESS":
        assert "42" in str(res_t2.get("output"))

    # Simulate missing OS network jail -> strict_resource_limits fails closed instead of running
    import hbllm.hcir.kernel.subprocess_sandbox as sb_mod

    monkeypatch.setattr(sb_mod, "_has_unshare", lambda: False)
    monkeypatch.setattr(sb_mod.shutil, "which", lambda _cmd: None)
    res_no_jail = await resolver.resolve_and_execute("code.runner", {"code": "result = 1 + 1"})
    assert res_no_jail.get("status") == "ERROR" or "error" in res_no_jail

    # 4. Explicitly trusted registered SYSTEM policy succeeds
    sb.register_policy(
        SandboxedCapabilityPolicy(
            capability_name="internal.trusted",
            provider_id="sys_impl",
            trust_level=TrustLevel.SYSTEM,
            isolation_mode=IsolationMode.IN_PROCESS,
            permissions=CapabilityPermissions(),
        )
    )
    resolver.register(
        CapabilityImplementation(
            capability_name="internal.trusted", implementation_id="sys_impl", executor=_EchoExec()
        )
    )
    res_sys = await resolver.resolve_and_execute("internal.trusted", {"ok": 1})
    assert res_sys == {"ran": {"ok": 1}}


@pytest.mark.asyncio
async def test_r2_04_replay_canonical_ops_verification_results_atomic_and_pure_math() -> None:
    """R2-04 (HB-003/HB-013): Canonical tx/compensation semantics, verification_results, atomic mode, pure math."""
    ws, services = _make_services()
    interp = HCIRInterpreter(ws, services)
    stream = InstructionStream(
        author="r2_04",
        instructions=[
            Instruction(
                opcode=Opcode.ASSERT,
                params={"node_data": ConceptNode(id="c_r204", label="r2").model_dump()},
            ),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["done"]}),
        ],
    )
    res, rcpt = await interp.execute_with_receipt(stream)
    assert res.success is True
    assert rcpt.verification_results
    assert rcpt.atomic is True

    # Replay from matching pre-run state and verify MATCHED replay including verification_results
    ws_replay, svc_replay = _make_services()
    dbg = ReplayDebugger(svc_replay)
    seq = await dbg.replay_stream(stream, expected_receipt=rcpt, initial_workspace=ws_replay)
    assert seq.status == ReplayStatus.MATCHED, seq.mismatches

    # Equal counts with unequal committed_tx_digests or compensation_digests must DIVERGE
    r_a = ExecutionReceipt(
        execution_id="ra",
        instruction_stream_hash="h",
        instruction_stream_full_hash="fh",
        input_state_hash="ish",
        final_state_hash="fsh",
        transactions_committed=["tx_1"],
        committed_tx_digests=["digest_node_A"],
        compensation_records=[{"original_tx_id": "tx_1", "compensation_tx_id": "ctx_1"}],
        compensation_digests=["comp_digest_A"],
        success=True,
    )
    r_b = ExecutionReceipt(
        execution_id="rb",
        instruction_stream_hash="h",
        instruction_stream_full_hash="fh",
        input_state_hash="ish",
        final_state_hash="fsh",
        transactions_committed=["tx_2"],
        committed_tx_digests=["digest_node_B"],
        compensation_records=[{"original_tx_id": "tx_2", "compensation_tx_id": "ctx_2"}],
        compensation_digests=["comp_digest_B"],
        success=True,
    )
    st_diff, _ = dbg._compare_receipts(r_a, r_b, 0)
    assert st_diff == ReplayStatus.DIVERGED

    # Non-atomic execution mode persisted on receipt
    res_na = await interp.execute(stream, atomic=False)
    assert res_na.events[0]["atomic"] is False

    # Live math ALU positive allowlist & policy requirement
    sb = CapabilitySandboxManager()
    resolver = CapabilityResolver(sandbox_manager=sb)
    resolver.register(
        CapabilityImplementation(
            capability_name="math.unlisted_custom",
            implementation_id="u1",
            executor=_MathExec(),
        )
    )
    sb.register_policy(
        SandboxedCapabilityPolicy(
            capability_name="math.unlisted_custom",
            provider_id="u1",
            trust_level=TrustLevel.SYSTEM,
            permissions=CapabilityPermissions(),
        )
    )
    resolver.register(
        CapabilityImplementation(
            capability_name="math.eval",
            implementation_id="m_ok",
            executor=_MathExec(),
        )
    )
    # Registered math.eval without policy on sandbox_manager MUST be denied for live replay too
    ws_m, svc_m = _make_services(resolver=resolver)
    dbg_m = ReplayDebugger(svc_m)
    s_unlisted = InstructionStream(
        instructions=[
            Instruction(
                opcode=Opcode.EXECUTE,
                params={"capability": "math.unlisted_custom", "params": {"x": 1}, "bind": "$r0"},
            ),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
        ]
    )
    out_unlisted = await dbg_m.replay_stream(s_unlisted, allow_live_math_alu=True)
    assert "error" in out_unlisted[0].syscall_result

    s_nopol = InstructionStream(
        instructions=[
            Instruction(
                opcode=Opcode.EXECUTE,
                params={"capability": "math.eval", "params": {"x": 1}, "bind": "$r0"},
            ),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
        ]
    )
    out_nopol = await dbg_m.replay_stream(s_nopol, allow_live_math_alu=True)
    assert "error" in out_nopol[0].syscall_result

    # Positive control: trusted allowlisted math.eval WITH verified zero-perm policy succeeds
    sb.register_policy(
        SandboxedCapabilityPolicy(
            capability_name="math.eval",
            provider_id="m_ok",
            trust_level=TrustLevel.SYSTEM,
            permissions=CapabilityPermissions(),
        )
    )
    out_ok = await dbg_m.replay_stream(s_nopol, allow_live_math_alu=True)
    assert out_ok[0].syscall_result.get("result") == {"sum": 2}


def test_r2_05_traversal_bounds_preallocation_skipped_fields_and_resolved_values() -> None:
    """R2-05 (HB-015): Enforce pre-expansion child caps, skipped top-level subtrees, and resolved values."""
    rf = RegisterFile({"$r0": list(range(6000)), "$r1": [1, 2, 3]})

    # 1. Wide container (>4096 keys/items) rejected before queue allocation
    wide_dict = {f"k{i}": i for i in range(10_000)}
    with pytest.raises(VMRuntimeError):
        resolve_operands(wide_dict, rf, max_items=4096)
    wide_stream = InstructionStream(
        instructions=[Instruction(opcode=Opcode.RETURN, params={"yield": [wide_dict]})]
    )
    assert any(i.severity == "error" for i in verify_stream(wide_stream))

    # 2. Deeply nested skipped top-level field (`bind` / `target_label`) rejected
    deep_skip: Any = "$r1"
    for _ in range(80):
        deep_skip = [deep_skip]
    skip_stream = InstructionStream(
        instructions=[
            Instruction(opcode=Opcode.QUERY, params={"node_type": "concept", "bind": deep_skip})
        ]
    )
    assert any(
        "depth" in i.message.lower() for i in verify_stream(skip_stream) if i.severity == "error"
    )
    with pytest.raises(VMRuntimeError, match="depth"):
        resolve_operands({"bind": deep_skip}, rf)

    # 3. Large resolved register value exceeding max_items rejected
    with pytest.raises(VMRuntimeError):
        resolve_operands({"data": "$r0"}, rf, strict_registers=True, max_items=4096)

    # 4. Near-limit valid control succeeds cleanly
    near_nested: Any = "$r1"
    for _ in range(20):
        near_nested = [near_nested]
    res_near = resolve_operands({"data": near_nested}, rf, strict_registers=True)
    assert res_near is not None


@pytest.mark.asyncio
async def test_r2_additional_error_continuation_cancellation_and_compensation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Additional verification: non-atomic error continuation, cancel_event rollback, compensation failure."""
    import threading

    from hbllm.hcir.types import BranchMode

    # 1. Error-result continuation under atomic=False preserves earlier commit & replays MATCHED
    ws_na, svc_na = _make_services()
    interp_na = HCIRInterpreter(ws_na, svc_na)
    na_stream = InstructionStream(
        author="r2_extra",
        instructions=[
            Instruction(
                opcode=Opcode.ASSERT,
                params={
                    "node_data": ConceptNode(id="c_na_1", label="kept").model_dump(),
                    "bind": "$r0",
                },
            ),
            Instruction(
                opcode=Opcode.BRANCH,
                params={"condition": "unconditional", "target_label": "missing_label"},
            ),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
        ],
    )
    res_na, rcpt_na = await interp_na.execute_with_receipt(na_stream, atomic=False)
    assert res_na.success is False
    assert rcpt_na.atomic is False
    assert ws_na.get_node("c_na_1") is not None
    assert rcpt_na.outputs.get("branch_mode") == BranchMode.LIVE.value
    assert rcpt_na.outputs.get("tenant_id")
    assert rcpt_na.outputs.get("scope_key")
    assert rcpt_na.committed_tx_digests
    assert rcpt_na.verification_results

    ws_na_rep, svc_na_rep = _make_services()
    dbg_na = ReplayDebugger(svc_na_rep)
    seq_na = await dbg_na.replay_stream(
        na_stream, expected_receipt=rcpt_na, initial_workspace=ws_na_rep
    )
    assert seq_na.status == ReplayStatus.MATCHED, seq_na.mismatches

    # 2. Direct cancellation token aborts execution and triggers atomic rollback
    ws_can, svc_can = _make_services()
    cancel_ev = threading.Event()
    interp_can = HCIRInterpreter(ws_can, svc_can)
    can_stream = InstructionStream(
        author="r2_cancel",
        instructions=[
            Instruction(
                opcode=Opcode.ASSERT,
                params={"node_data": ConceptNode(id="c_can_1", label="temp").model_dump()},
            ),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["ok"]}),
        ],
    )

    def _cancel_after_step(step_idx: int, _ins: Any, _res: Any, _frame: Any, _ws: Any) -> bool:
        if step_idx == 0:
            cancel_ev.set()
        return True

    res_can = await interp_can.execute(
        can_stream, atomic=True, cancel_event=cancel_ev, step_hook=_cancel_after_step
    )
    assert res_can.success is False
    assert ws_can.get_node("c_can_1") is None

    # 3. Compensation failure quarantines TransactionManager & records failed_compensations
    ws_cf, svc_cf = _make_services()
    interp_cf = HCIRInterpreter(ws_cf, svc_cf)
    monkeypatch.setattr(
        svc_cf.transaction_manager,
        "rollback",
        lambda _tx_id, reason="": None,
    )
    cf_stream = InstructionStream(
        author="r2_comp_fail",
        instructions=[
            Instruction(
                opcode=Opcode.ASSERT,
                params={"node_data": ConceptNode(id="c_cf_1", label="stuck").model_dump()},
            ),
            Instruction(
                opcode=Opcode.EXECUTE,
                params={"capability": "unregistered.cap", "params": {}},
            ),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["done"]}),
        ],
    )
    res_cf, rcpt_cf = await interp_cf.execute_with_receipt(cf_stream, atomic=True)
    assert res_cf.success is False
    assert svc_cf.transaction_manager.is_quarantined is True
    assert rcpt_cf.failed_compensations


def test_r2_additional_all_opcode_bindings_static_and_runtime() -> None:
    """Additional verification: static verifier handles binds & unbound reads across ISA v2 opcodes."""
    allow_all = SyscallAllowlist(strict=False, extra_allowed={"math.eval"})
    valid_stream = InstructionStream(
        instructions=[
            Instruction(
                opcode=Opcode.ASSERT,
                params={
                    "node_data": {"id": "n1", "node_type": "concept", "label": "x"},
                    "bind": "$r0",
                },
            ),
            Instruction(opcode=Opcode.QUERY, params={"node_type": "concept", "bind": "$r1"}),
            Instruction(opcode=Opcode.FORK, params={"branch_name": "sim_b", "bind": "$r2"}),
            Instruction(
                opcode=Opcode.WAIT, params={"event_type": "tick", "timeout_ms": 1, "bind": "$r3"}
            ),
            Instruction(opcode=Opcode.ROLLBACK, params={"branch_name": "sim_b", "bind": "$r4"}),
            Instruction(opcode=Opcode.RETRACT, params={"node_id": "$r0", "bind": "$r5"}),
            Instruction(
                opcode=Opcode.BRANCH,
                params={"condition": "if_not_empty", "register": "$r1", "target_pc": 8},
            ),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["$r2", "$r3", "$r4", "$r5"]}),
            Instruction(
                opcode=Opcode.RETURN, params={"yield": ["$r0", "$r1", "$r2", "$r3", "$r4", "$r5"]}
            ),
        ]
    )
    valid_errors = [
        i for i in verify_stream(valid_stream, allowlist=allow_all) if i.severity == "error"
    ]
    assert not valid_errors, valid_errors

    bad_read_stream = InstructionStream(
        instructions=[
            Instruction(opcode=Opcode.RETRACT, params={"node_id": "$r7"}),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["ok"]}),
        ]
    )
    bad_errors = [
        i for i in verify_stream(bad_read_stream, allowlist=allow_all) if i.severity == "error"
    ]
    assert bad_errors
