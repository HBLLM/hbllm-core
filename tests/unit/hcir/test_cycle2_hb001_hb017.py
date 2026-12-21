"""Comprehensive Cycle 2 Batch 02 regression tests (HB-001 through HB-017)."""

from __future__ import annotations

import os
import sys
import threading
import time
from typing import Any, cast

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
from hbllm.hcir.kernel.normative import PrincipalContext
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
from hbllm.hcir.types import Scope, TrustTier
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


class _ValidatingCodeExec:
    is_available = True
    executes_raw_python = True

    def validate_params(self, params: dict[str, Any]) -> None:
        if "blocked_marker" in str(params.get("code", "")):
            raise ValueError("capability validation rejected blocked_marker")

    async def execute(self, params: dict[str, Any]) -> dict[str, Any]:
        return {"ran": params}


class _SandboxMathProbeExec:
    is_available = True

    async def execute(self, params: dict[str, Any]) -> dict[str, Any]:
        return {
            "sum": params.get("x", 0) + 1,
            "sandbox_env": os.environ.get("HBLLM_SANDBOX"),
        }


class _SlowMathExec:
    is_available = True

    async def execute(self, params: dict[str, Any]) -> dict[str, Any]:
        import asyncio

        await asyncio.sleep(2.0)
        return {"sum": 0}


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
        assert (
            strict_res.success is True
            or "sandbox-exec" in strict_res.stderr
            or "setrlimit" in strict_res.stderr
        )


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

    ctx_a = HCIRExecutionContext(
        tenant_scope=Scope(tenant_id="tenant_a", user_id="planner"),
        metadata={"principal_id": "planner"},
    )

    # 1. Absent context & bare HCIRExecutionContext rejected under strict verified boundary
    assert not tm_strict.commit(_new_tx(), context=None).is_committed
    assert not tm_strict.commit(_new_tx(), context=ctx_a).is_committed

    # 2. Forged un-issued KernelTransactionEnvelope (even matching tenant) rejected when registry enforces envelopes
    forged_env = KernelTransactionEnvelope(
        execution_context=ctx_a,
        authority_chain=CognitiveAuthorityChain(tenant="tenant_a", requestor="planner"),
    )
    assert not tm_strict.commit(_new_tx(), context=forged_env).is_committed

    # 3. auth_tenant="default" for non-default ctx_tenant="tenant_a" rejected even with issued token unless system grant
    default_auth_spoof = KernelTransactionEnvelope(
        execution_context=ctx_a,
        authority_chain=CognitiveAuthorityChain(tenant="default", requestor="planner"),
    )
    assert not tm_strict.commit(_new_tx(), context=default_auth_spoof).is_committed

    # 4. Kernel-issued envelope with matching tenant succeeds; tampered actor rejected
    tx_valid_r2 = _new_tx()
    issued_env = auth_reg.issue_envelope(
        execution_context=ctx_a,
        authority_chain=CognitiveAuthorityChain(tenant="tenant_a", requestor="planner"),
        transaction=tx_valid_r2,
        workspace=ws,
    )
    assert tm_strict.commit(tx_valid_r2, context=issued_env).is_committed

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
    res_ok = out_ok[0].syscall_result.get("result", {})
    assert res_ok.get("sum") == 2 and res_ok.get("sandboxed") is True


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


@pytest.mark.asyncio
async def test_r2_f01_factory_and_serving_envelope_authority(tmp_path: Any) -> None:
    """R2-F01 (HB-012): Factory strict mode, serving ingress helpers, grant/tx/freshness/replay."""
    from fastapi.testclient import TestClient

    from hbllm.hcir.kernel.commit_authority import commit_authenticated_operations
    from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system
    from hbllm.serving.api import app
    from hbllm.serving.state import _state
    from hbllm.serving.studio.helpers import resolve_studio_workspace

    # 1. Factory-level strict services (KernelServices.create_strict) & build_cognitive_system
    ws = HCIRWorkspaceState(tenant_id="tenant_f01")
    strict_svc = KernelServices.create_strict(ws)
    reg = strict_svc.commit_authority_registry
    assert reg is not None
    tm = strict_svc.transaction_manager

    def _op(nid: str, label: str = "x") -> TransactionOperation:
        return TransactionOperation(
            op=TransactionOp.UPSERT_NODE,
            node_id=nid,
            node_data=ConceptNode(
                id=nid, label=label, scope=Scope(tenant_id="tenant_f01")
            ).model_dump(),
        )

    def _tx(
        nid: str, *, author: str = "tester", meta: dict[str, Any] | None = None
    ) -> HCIRTransaction:
        return HCIRTransaction(
            author=author,
            tenant_id="tenant_f01",
            operations=[_op(nid)],
            metadata=dict(meta or {}),
        )

    ctx_ok = HCIRExecutionContext(
        tenant_scope=Scope(tenant_id="tenant_f01", user_id="alice"),
        metadata={"principal_id": "alice"},
    )
    chain_ok = CognitiveAuthorityChain(requestor="alice", tenant="tenant_f01")

    # (a) No context -> rejected
    assert tm.commit(_tx("n_none")).is_committed is False
    # (b) Bare HCIRExecutionContext -> rejected
    assert tm.commit(_tx("n_bare"), context=ctx_ok).is_committed is False
    # (c) Wrong tenant / wrong branch / wrong workspace -> rejected
    ctx_wrong_t = HCIRExecutionContext(
        tenant_scope=Scope(tenant_id="tenant_other", user_id="alice"),
        metadata={"principal_id": "alice"},
    )
    tx_bad_t = _tx("n_xt")
    env_bad_t = reg.issue_envelope(
        ctx_wrong_t,
        authority_chain=CognitiveAuthorityChain(requestor="alice", tenant="tenant_other"),
        transaction=tx_bad_t,
        workspace=ws,
    )
    assert tm.commit(tx_bad_t, context=env_bad_t).is_committed is False

    sim_ws = ws.fork("sim_f01")
    tx_wb = _tx("n_wb")
    env_wb = reg.issue_envelope(
        ctx_ok, authority_chain=chain_ok, transaction=tx_wb, workspace=sim_ws
    )
    assert tm.commit(tx_wb, context=env_wb).is_committed is False

    # (d) Expired TTL -> rejected
    tx_exp = _tx("n_exp")
    env_exp = reg.issue_envelope(
        ctx_ok,
        authority_chain=chain_ok,
        transaction=tx_exp,
        workspace=ws,
        ttl_seconds=-1.0,
    )
    assert tm.commit(tx_exp, context=env_exp).is_committed is False

    # (e) Un-HMAC'd tx commit_grant escalation/mismatch when envelope differs or omits grant -> rejected
    sys_grant = reg.issue(
        "privileged", {WorkspaceTier.WORKING, WorkspaceTier.PERSISTENT}, system_scope=True
    )
    tx_mixed = _tx("n_mix", meta={"commit_grant": sys_grant.grant_id})
    tx_for_issue = _tx("n_mix")  # issued without sys_grant!
    env_nogrant = reg.issue_envelope(
        ctx_ok, authority_chain=chain_ok, transaction=tx_for_issue, workspace=ws
    )
    assert tm.commit(tx_mixed, context=env_nogrant).is_committed is False

    # (f) Revoked grant -> rejected
    sess_grant = reg.issue("app", {WorkspaceTier.WORKING})
    tx_rev = _tx("n_rev")
    env_rev = reg.issue_envelope(
        ctx_ok,
        authority_chain=chain_ok,
        grant_id=sess_grant.grant_id,
        transaction=tx_rev,
        workspace=ws,
    )
    reg.revoke(sess_grant.grant_id)
    assert tm.commit(tx_rev, context=env_rev).is_committed is False

    # (g) Altered payload after signing -> rejected (`tx_digest` mismatch)
    tx_tamper = _tx("n_orig")
    env_tamper = reg.issue_envelope(
        ctx_ok, authority_chain=chain_ok, transaction=tx_tamper, workspace=ws
    )
    tx_tamper.operations[0].node_data["label"] = "tampered"
    assert tm.commit(tx_tamper, context=env_tamper).is_committed is False

    # (h) Valid transaction-bound envelope commits ONCE; exact replay rejected by single-use nonce
    tx_valid = _tx("n_valid")
    env_valid = reg.issue_envelope(
        ctx_ok, authority_chain=chain_ok, transaction=tx_valid, workspace=ws
    )
    assert tm.commit(tx_valid, context=env_valid).is_committed is True
    assert tm.commit(_tx("n_replay_unused"), context=env_valid).is_committed is False

    # (i) Explicit session-scoped envelope works across multiple commits within workspace/TTL, then expires/revokes
    live_grant = reg.issue("sess", {WorkspaceTier.WORKING}, session_scope=True)
    env_sess = reg.issue_envelope(
        ctx_ok,
        authority_chain=chain_ok,
        grant_id=live_grant.grant_id,
        workspace=ws,
        authority_scope="session",
        ttl_seconds=60.0,
    )
    assert (
        tm.commit(
            _tx("n_s1", meta={"commit_grant": live_grant.grant_id}), context=env_sess
        ).is_committed
        is True
    )
    assert (
        tm.commit(
            _tx("n_s2", meta={"commit_grant": live_grant.grant_id}), context=env_sess
        ).is_committed
        is True
    )
    reg.revoke(live_grant.grant_id)
    assert (
        tm.commit(
            _tx("n_s3", meta={"commit_grant": live_grant.grant_id}), context=env_sess
        ).is_committed
        is False
    )

    # (j) Booted CognitiveSystem with require_commit_envelope=True runs VM ASSERT via envelope while blocking un-enveloped commit
    boot_sys = build_cognitive_system(
        CognitiveSystemConfig(
            world_id="strict_boot",
            tenant_id="tenant_f01",
            memory_dir=None,
            load_core_priors=False,
            require_commit_envelope=True,
        )
    )
    try:
        assert not boot_sys.services.transaction_manager.commit(_tx("n_unauth")).is_committed
        interp = HCIRInterpreter(boot_sys.workspace, boot_sys.services)
        vm_stream = InstructionStream(
            author="alice",
            instructions=[
                Instruction(
                    opcode=Opcode.ASSERT,
                    params={
                        "node_data": ConceptNode(
                            id="c_vm_env", label="vm", scope=Scope(tenant_id="tenant_f01")
                        ).model_dump()
                    },
                ),
                Instruction(opcode=Opcode.RETURN, params={"yield": ["ok"]}),
            ],
        )
        vm_res = await interp.execute(vm_stream)
        assert vm_res.success is True
        assert boot_sys.workspace.get_node("c_vm_env") is not None
    finally:
        boot_sys.close()

    # (k) External serving boundary helper rejects missing principal/tenant or missing registry and enforces signed commit
    with pytest.raises(PermissionError, match="principal_id"):
        commit_authenticated_operations(
            ws,
            [_op("n_bad_p")],
            tenant_id="tenant_f01",
            principal_id="",
            author="api",
            capability_name="api.test",
        )
    res_auth = commit_authenticated_operations(
        ws,
        [_op("n_srv_ok")],
        tenant_id="tenant_f01",
        principal_id="svc_user",
        author="api",
        capability_name="api.test",
    )
    assert res_auth.is_committed is True

    # Real Studio ingress workspace uses CommitAuthorityRegistry + strict envelope commits
    prev_sws = _state.pop("studio_workspaces", None)
    prev_ssvc = _state.pop("studio_services_map", None)
    prev_sgrant = _state.pop("studio_seed_grants", None)
    try:
        studio_ws = resolve_studio_workspace("tenant_studio_test")
        assert getattr(studio_ws.transaction_manager, "_authority_registry", None) is not None
        client = TestClient(app)
        resp_unauth = client.post(
            "/studio/canvas/de-render", json={"scene_id": "s1", "image_b64": "AA=="}
        )
        assert resp_unauth.status_code in (401, 403, 422)
    finally:
        _state.pop("studio_workspaces", None)
        _state.pop("studio_services_map", None)
        _state.pop("studio_seed_grants", None)
        if prev_sws is not None:
            _state["studio_workspaces"] = prev_sws
        if prev_ssvc is not None:
            _state["studio_services_map"] = prev_ssvc
        if prev_sgrant is not None:
            _state["studio_seed_grants"] = prev_sgrant


@pytest.mark.asyncio
async def test_r2_f02_raw_python_permissions_cpu_rlimits_and_validation(tmp_path: Any) -> None:
    """R2-F02 (HB-016): Enforce fs/subprocess/network/CPU flags, validation, and strict rlimits."""
    from hbllm.hcir.kernel.capability_sandboxing import IsolationMode

    secret_file = tmp_path / "secret_note.txt"
    secret_file.write_text("TOP_SECRET_DATA", encoding="utf-8")
    out_file = tmp_path / "pwned.txt"

    sb = CapabilitySandboxManager()
    resolver = CapabilityResolver(sandbox_manager=sb, strict_sandbox=True)

    # 1. Validated raw Python capability with strict_resource_limits=False (enforces audit hooks on macOS & Linux)
    sb.register_policy(
        SandboxedCapabilityPolicy(
            capability_name="code.runner",
            provider_id="raw_py",
            trust_level=TrustLevel.VERIFIED,
            isolation_mode=IsolationMode.SUBPROCESS,
            permissions=CapabilityPermissions(
                allow_filesystem=False, allow_network=False, allow_subprocess=True
            ),
            required_permissions={"subprocess"},
            resource_limits=CapabilityResourceLimits(
                timeout_seconds=5.0,
                max_cpu_seconds=2.0,
                max_memory_mb=256,
                strict_resource_limits=False,
            ),
        )
    )
    resolver.register(
        CapabilityImplementation(
            capability_name="code.runner",
            implementation_id="raw_py",
            executor=_ValidatingCodeExec(),
            required_permissions={"subprocess"},
        )
    )

    # Normal safe arithmetic runs
    ok_res = await resolver.resolve_and_execute("code.runner", {"code": "print(6 * 7)"})
    assert ok_res["status"] == "SUCCESS"
    assert "42" in ok_res["output"]

    # Capability-specific validation is preserved (not bypassed)
    val_res = await resolver.resolve_and_execute(
        "code.runner", {"code": "# blocked_marker\nprint(1)"}
    )
    assert "error" in val_res and "blocked_marker" in val_res["error"]

    # Filesystem read outside workdir denied by child audit hook
    read_res = await resolver.resolve_and_execute(
        "code.runner", {"code": f"print(open({str(secret_file)!r}).read())"}
    )
    assert read_res["status"] == "ERROR"
    assert "sandbox denied filesystem read" in read_res["error"]

    # Filesystem write outside workdir denied by child audit hook
    write_res = await resolver.resolve_and_execute(
        "code.runner", {"code": f"open({str(out_file)!r}, 'w').write('x')"}
    )
    assert write_res["status"] == "ERROR"
    assert not out_file.exists()

    # Network access denied by OS net jail / audit hook
    net_res = await resolver.resolve_and_execute(
        "code.runner",
        {
            "code": "import socket; s = socket.socket(); s.settimeout(0.5); s.connect(('127.0.0.1', 9))"
        },
    )
    assert net_res["status"] == "ERROR"

    # Subprocess execution denied via run_sandboxed_python when allow_subprocess=False
    sub_res = await run_sandboxed_python(
        "import subprocess; subprocess.run(['true'], check=True)",
        allow_subprocess=False,
        allow_filesystem=False,
        allow_network=False,
        timeout=2.0,
    )
    assert sub_res.success is False
    assert "sandbox denied subprocess" in sub_res.error

    # CPU/timeout bound terminates runaway loop
    cpu_res = await run_sandboxed_python(
        "while True:\n    pass",
        allow_filesystem=False,
        allow_subprocess=False,
        allow_network=False,
        max_cpu_seconds=1,
        timeout=1.5,
    )
    assert cpu_res.success is False
    assert cpu_res.timed_out or cpu_res.killed_by_limit or cpu_res.exit_code != 0

    # Non-raw `code.python_ast` style capability is NOT redirected to raw Python execution
    sb.register_policy(
        SandboxedCapabilityPolicy(
            capability_name="code.inspect_only",
            provider_id="insp",
            trust_level=TrustLevel.VERIFIED,
            isolation_mode=IsolationMode.SUBPROCESS,
            permissions=CapabilityPermissions(allow_subprocess=True),
            required_permissions={"subprocess"},
        )
    )
    resolver.register(
        CapabilityImplementation(
            capability_name="code.inspect_only",
            implementation_id="insp",
            executor=_EchoExec(),
            required_permissions={"subprocess"},
        )
    )
    marker = tmp_path / "should_not_exist.txt"
    insp_res = await resolver.resolve_and_execute(
        "code.inspect_only", {"code": f"open({str(marker)!r}, 'w').write('pwn')"}
    )
    assert insp_res.get("ran") == {"code": f"open({str(marker)!r}, 'w').write('pwn')"}
    assert insp_res.get("sandboxed") is True
    assert not marker.exists()

    # On macOS, strict_resource_limits=True fails closed on RLIMIT_AS instead of silently skipping
    if sys.platform == "darwin":
        strict_py = await run_sandboxed_python(
            "print(1)",
            max_memory_mb=256,
            strict_isolation=True,
            strict_rlimits=True,
        )
        assert strict_py.success is False
        assert "setrlimit failure" in strict_py.error or "RLIMIT_AS" in strict_py.error


@pytest.mark.asyncio
async def test_r2_f03_v3_golden_compatibility_v4_digest_and_legacy_replay() -> None:
    """R2-F03 (HB-005/HB-003): Preserve v3 canonical digest; default v4 protects new fields."""
    from hbllm.hcir.receipt import ReceiptStore

    # Historical v3 digest pinned from pre-change commit fbfddae5
    pinned_v3_digest = "cd9bff89ae890313f3ad30f6dac7550ac5cb48449ccd713c8bd5d8fd8919a8a7"
    golden_v3 = ExecutionReceipt(
        execution_id="rcpt_v3_golden_fbfddae5",
        process_id="proc_v3",
        thread_id="th_v3",
        author="v3_worker",
        instruction_stream_hash="abcd" * 16,
        instruction_stream_full_hash="1234" * 16,
        semantic_stream_hash="5678" * 16,
        input_snapshot_version=1,
        final_snapshot_version=2,
        input_state_hash="aa" * 32,
        final_state_hash="bb" * 32,
        transactions_committed=["tx_v3_1"],
        transactions_rejected=[],
        compensated_transactions=[],
        compensation_records=[],
        failed_compensations=[],
        capabilities_used=["math.eval"],
        capabilities_attempted=["math.eval"],
        capabilities_failed=[],
        capability_calls=[
            {
                "capability": "math.eval",
                "params": {"expression": "1+1"},
                "outcome": {"result": 2},
            }
        ],
        outputs={"return_value": 2},
        success=True,
        error=None,
        timestamp=1700000000.0,
        receipt_version="3",
    )
    assert golden_v3.verify_certificate_hash(pinned_v3_digest) is True
    # Adding default v4 fields does NOT break v3 canonical hash verification
    golden_v3.atomic = False
    assert golden_v3.verify_certificate_hash(pinned_v3_digest) is True

    # New receipts default to v4 and protect atomic, committed_tx_digests, compensation_digests
    ws, services = _make_services()
    interp = HCIRInterpreter(ws, services)
    stream = InstructionStream(
        author="r2_f03",
        instructions=[
            Instruction(
                opcode=Opcode.ASSERT,
                params={"node_data": ConceptNode(id="c_f03", label="v4").model_dump()},
            ),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["ok"]}),
        ],
    )
    _, rcpt_v4 = await interp.execute_with_receipt(stream)
    assert rcpt_v4.receipt_version == "4"
    d4 = rcpt_v4.seal()
    assert rcpt_v4.verify_certificate_hash(d4) is True
    store = ReceiptStore()
    store.store(rcpt_v4)
    assert store.get(rcpt_v4.execution_id) is not None

    for attr, tampered_val in (
        ("atomic", False),
        ("committed_tx_digests", ["deadbeef"]),
        ("compensation_digests", ["deadbeef"]),
    ):
        bad = ExecutionReceipt(**{**rcpt_v4.__dict__, "_sealed_hash": d4}) if False else None
        import copy

        bad = copy.deepcopy(rcpt_v4)
        setattr(bad, attr, tampered_val)
        assert bad.verify_certificate_hash(d4) is False

    # Replay of v3 receipt: strict=True refuses to falsely certify (UNVERIFIABLE);
    # strict=False returns a qualified comparison result on shared v3 fields
    v3_copy = ExecutionReceipt(
        execution_id=rcpt_v4.execution_id,
        author=rcpt_v4.author,
        instruction_stream_hash=rcpt_v4.instruction_stream_hash,
        instruction_stream_full_hash=rcpt_v4.instruction_stream_full_hash,
        semantic_stream_hash=rcpt_v4.semantic_stream_hash,
        input_snapshot_version=rcpt_v4.input_snapshot_version,
        final_snapshot_version=rcpt_v4.final_snapshot_version,
        input_state_hash=rcpt_v4.input_state_hash,
        final_state_hash=rcpt_v4.final_state_hash,
        transactions_committed=list(rcpt_v4.transactions_committed),
        capabilities_used=list(rcpt_v4.capabilities_used),
        capabilities_attempted=list(rcpt_v4.capabilities_attempted),
        capabilities_failed=list(rcpt_v4.capabilities_failed),
        verification_results=list(rcpt_v4.verification_results),
        outputs=dict(rcpt_v4.outputs),
        success=rcpt_v4.success,
        receipt_version="3",
    )
    v3_copy.seal()
    ws_rep, svc_rep = _make_services()
    dbg = ReplayDebugger(svc_rep)
    strict_seq = await dbg.replay_stream(
        stream, expected_receipt=v3_copy, initial_workspace=ws_rep, strict=True
    )
    assert strict_seq.status == ReplayStatus.UNVERIFIABLE

    ws_rep2, svc_rep2 = _make_services()
    qualified_seq = await ReplayDebugger(svc_rep2).replay_stream(
        stream, expected_receipt=v3_copy, initial_workspace=ws_rep2, strict=False
    )
    assert qualified_seq.status == ReplayStatus.MATCHED, qualified_seq.mismatches


@pytest.mark.asyncio
async def test_r2_f04_privileged_retirement_and_replay_math_isolation() -> None:
    """R2-F04 (HB-007/HB-013): Explicit system retirement continuity & isolated/timed replay math."""
    from hbllm.hcir.capabilities.math_capabilities import MathCapabilityExecutor

    # 1. System archival without replacement records orphaned dependent warnings;
    # REMOVE_NODE without supersedes is STILL blocked even under system_scope=True
    ws = HCIRWorkspaceState(tier=WorkspaceTier.PERSISTENT)
    auth_reg = CommitAuthorityRegistry()
    sys_grant = auth_reg.issue("admin", {WorkspaceTier.PERSISTENT}, system_scope=True).grant_id
    cv = ConstitutionalVerifier(authority_registry=auth_reg)
    tm = TransactionManager(ws, verification_stages=[cv])

    base_stream = InstructionStream(
        author="admin", instructions=[Instruction(opcode=Opcode.RETURN, params={"yield": ["ok"]})]
    ).model_dump()
    sk_c = SkillNode(
        id="sk_c_f04",
        skill_name="child_s",
        lifecycle=NodeLifecycle.ACTIVE,
        bytecode_stream=base_stream,
    )
    sk_p = SkillNode(
        id="sk_p_f04",
        skill_name="parent_s",
        lifecycle=NodeLifecycle.ACTIVE,
        properties={"child_skill_ids": ["sk_c_f04"]},
        bytecode_stream=base_stream,
    )
    assert tm.commit(
        HCIRTransaction(
            author="admin",
            metadata={"commit_grant": sys_grant},
            operations=[
                TransactionOperation(op=TransactionOp.UPSERT_NODE, node_data=sk_c.model_dump()),
                TransactionOperation(op=TransactionOp.UPSERT_NODE, node_data=sk_p.model_dump()),
            ],
        )
    ).is_committed

    # Hard removal without supersedes STILL rejected even with system_grant
    assert not tm.commit(
        HCIRTransaction(
            author="admin",
            metadata={"commit_grant": sys_grant},
            operations=[TransactionOperation(op=TransactionOp.REMOVE_NODE, node_id="sk_c_f04")],
        )
    ).is_committed

    # Privileged non-removal archival without replacement succeeds and annotates orphaned caller warning
    arch_node = sk_c.model_copy(update={"lifecycle": NodeLifecycle.ARCHIVED})
    arch_tx = tm.commit(
        HCIRTransaction(
            author="admin",
            metadata={"commit_grant": sys_grant},
            operations=[
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=arch_node.id,
                    node_data=arch_node.model_dump(),
                )
            ],
        )
    )
    assert arch_tx.is_committed is True
    assert any(a.severity == "warning" and "sk_p_f04" in a.assertion for a in arch_tx.annotations)

    # 2. Replay math: VERIFIED / custom executor runs inside SandboxedExecutor & enforces timeout
    sb = CapabilitySandboxManager()
    resolver = CapabilityResolver(sandbox_manager=sb, strict_sandbox=True)
    resolver.register(
        CapabilityImplementation(
            capability_name="math.eval",
            implementation_id="builtin_math",
            executor=MathCapabilityExecutor(default_capability="math.eval"),
            priority=10,
        )
    )
    sb.register_policy(
        SandboxedCapabilityPolicy(
            capability_name="math.eval",
            provider_id="builtin_math",
            trust_level=TrustLevel.SYSTEM,
            permissions=CapabilityPermissions(),
        )
    )
    resolver.register(
        CapabilityImplementation(
            capability_name="math.symmetry_score",
            implementation_id="custom_probe",
            executor=_SandboxMathProbeExec(),
        )
    )
    sb.register_policy(
        SandboxedCapabilityPolicy(
            capability_name="math.symmetry_score",
            provider_id="custom_probe",
            trust_level=TrustLevel.VERIFIED,
            permissions=CapabilityPermissions(),
        )
    )
    resolver.register(
        CapabilityImplementation(
            capability_name="math.term_eval",
            implementation_id="slow_math",
            executor=_SlowMathExec(),
        )
    )
    sb.register_policy(
        SandboxedCapabilityPolicy(
            capability_name="math.term_eval",
            provider_id="slow_math",
            trust_level=TrustLevel.VERIFIED,
            permissions=CapabilityPermissions(),
            resource_limits=CapabilityResourceLimits(timeout_seconds=0.3),
        )
    )

    ws_m, svc_m = _make_services(resolver=resolver)
    dbg = ReplayDebugger(svc_m)

    builtin_seq = await dbg.replay_stream(
        InstructionStream(
            instructions=[
                Instruction(
                    opcode=Opcode.EXECUTE,
                    params={
                        "capability": "math.eval",
                        "params": {"expression": "2 + 3"},
                        "bind": "$r0",
                    },
                ),
                Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
            ]
        ),
        allow_live_math_alu=True,
    )
    assert builtin_seq[0].syscall_result["result"]["value"] == 5

    # Non-builtin / VERIFIED executor executes in isolated sandbox child (`HBLLM_SANDBOX=1`)
    probe_seq = await dbg.replay_stream(
        InstructionStream(
            instructions=[
                Instruction(
                    opcode=Opcode.EXECUTE,
                    params={"capability": "math.symmetry_score", "params": {"x": 4}, "bind": "$r0"},
                ),
                Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
            ]
        ),
        allow_live_math_alu=True,
    )
    assert probe_seq[0].syscall_result.get("result", {}).get("sandbox_env") == "1"

    # Timeout limit is enforced even on replay math dispatch
    slow_seq = await dbg.replay_stream(
        InstructionStream(
            instructions=[
                Instruction(
                    opcode=Opcode.EXECUTE,
                    params={"capability": "math.term_eval", "params": {}, "bind": "$r0"},
                ),
                Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
            ]
        ),
        allow_live_math_alu=True,
    )
    assert "timed out" in str(slow_seq[0].syscall_result.get("error", "")).lower()


@pytest.mark.asyncio
async def test_gate01_single_commit_authority_quarantine_logs_rollback_and_concurrency(
    tmp_path: Any,
) -> None:
    """GATE-01: Default/strict factories & serving ingress share one canonical TransactionManager."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, MagicMock

    import jwt
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from hbllm.hcir.kernel.commit_authority import commit_authenticated_operations
    from hbllm.serving.auth import JWTAuthMiddleware
    from hbllm.serving.cognitive_registry import CognitiveSystemRegistry
    from hbllm.serving.mcp_server import HBLLMMcpServer
    from hbllm.serving.routes.memory import router as memory_router
    from hbllm.serving.state import _state
    from hbllm.serving.studio.helpers import (
        commit_studio_request_operations,
        resolve_studio_workspace,
    )

    def _op(nid: str, *, tenant: str = "tenant_g1") -> TransactionOperation:
        return TransactionOperation(
            op=TransactionOp.UPSERT_NODE,
            node_id=nid,
            node_data=ConceptNode(id=nid, label=nid, scope=Scope(tenant_id=tenant)).model_dump(),
        )

    # 1. Default factory: authenticated commits run through the SAME canonical TransactionManager
    ws_def = HCIRWorkspaceState(tenant_id="tenant_g1")
    svc_def = KernelServices.create_default(ws_def)
    canonical_tm = svc_def.transaction_manager
    assert ws_def.transaction_manager is canonical_tm

    tx_ext = commit_authenticated_operations(
        ws_def,
        [_op("n_ext_1")],
        tenant_id="tenant_g1",
        principal_id="user_a",
        author="api",
        capability_name="api.upsert",
    )
    assert tx_ext.is_committed is True
    assert ws_def.get_node("n_ext_1") is not None
    assert canonical_tm.committed_count == 1
    assert canonical_tm.committed_log[-1].id == tx_ext.id

    # Rollback ownership remains visible through the canonical manager
    rb_tx = canonical_tm.rollback(tx_ext.id)
    assert rb_tx is not None and rb_tx.is_committed is True
    assert ws_def.get_node("n_ext_1") is None

    # Rejected ingress commit is recorded on canonical manager's rejected_log
    bad_op = _op("bad_cross_tenant", tenant="other_tenant")
    tx_bad = commit_authenticated_operations(
        ws_def,
        [bad_op],
        tenant_id="tenant_g1",
        principal_id="user_a",
        author="api",
        capability_name="api.upsert",
    )
    assert tx_bad.is_committed is False
    assert any(t.id == tx_bad.id for t in canonical_tm.rejected_log)

    # Concurrency: internal ws.commit_operations & external commit_authenticated_operations serialize
    barrier = threading.Barrier(12)
    conc_results: list[tuple[str, bool]] = []
    conc_lock = threading.Lock()

    def _worker(idx: int) -> None:
        barrier.wait(timeout=5.0)
        if idx % 2 == 0:
            res = ws_def.commit_operations(
                [_op(f"n_int_{idx}")], author="internal", tenant_id="tenant_g1"
            )
        else:
            res = commit_authenticated_operations(
                ws_def,
                [_op(f"n_ext_{idx}")],
                tenant_id="tenant_g1",
                principal_id=f"user_{idx}",
                author="api",
                capability_name="api.conc",
            )
        with conc_lock:
            conc_results.append((res.id, res.is_committed))

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
    assert len(conc_results) == 12
    assert all(ok for _, ok in conc_results)
    assert ws_def.transaction_manager is canonical_tm
    committed_ids = {t.id for t in canonical_tm.committed_log}
    for tid, _ in conc_results:
        assert tid in committed_ids

    # Quarantine on canonical default manager blocks signed ingress commit fail-closed
    ver_before_q = ws_def.snapshot_manager.current_version
    hash_before_q = ws_def.graph.canonical_state_hash()
    canonical_tm.mark_quarantined("simulated revert failure")
    tx_q = commit_authenticated_operations(
        ws_def,
        [_op("n_after_q")],
        tenant_id="tenant_g1",
        principal_id="user_a",
        author="api",
        capability_name="api.upsert",
    )
    assert tx_q.is_committed is False
    assert "quarantined" in (tx_q.rejection_reason or "").lower()
    assert ws_def.get_node("n_after_q") is None
    assert ws_def.snapshot_manager.current_version == ver_before_q
    assert ws_def.graph.canonical_state_hash() == hash_before_q
    assert any(t.id == tx_q.id for t in canonical_tm.rejected_log)

    # Missing/unwired/mismatched registry raises PermissionError (never AttributeError)
    with pytest.raises(PermissionError, match="TransactionManager"):
        commit_authenticated_operations(
            SimpleNamespace(transaction_manager=None),
            [_op("n_no_tm")],
            tenant_id="tenant_g1",
            principal_id="user_a",
            author="api",
            capability_name="api.upsert",
        )
    ws_unwired = HCIRWorkspaceState(tenant_id="tenant_g1")
    with pytest.raises(PermissionError, match="CommitAuthorityRegistry"):
        commit_authenticated_operations(
            ws_unwired,
            [_op("n_no_reg")],
            tenant_id="tenant_g1",
            principal_id="user_a",
            author="api",
            capability_name="api.upsert",
        )
    other_reg = CommitAuthorityRegistry()
    ws_healthy = HCIRWorkspaceState(tenant_id="tenant_g1")
    svc_healthy = KernelServices.create_default(ws_healthy)
    with pytest.raises(PermissionError, match="does not match"):
        commit_authenticated_operations(
            ws_healthy,
            [_op("n_mm_reg")],
            tenant_id="tenant_g1",
            principal_id="user_a",
            author="api",
            capability_name="api.upsert",
            authority_registry=other_reg,
        )
    assert not svc_healthy.transaction_manager.commit(
        HCIRTransaction(author="a", tenant_id="tenant_g1", operations=[_op("n_mm2")]),
        authority_registry=other_reg,
    ).is_committed

    # 2. Strict factory: per-call flags cannot downgrade manager; quarantine blocks ingress
    ws_strict = HCIRWorkspaceState(tenant_id="tenant_g1")
    svc_strict = KernelServices.create_strict(ws_strict)
    strict_tm = svc_strict.transaction_manager
    assert (
        strict_tm.commit(
            HCIRTransaction(author="a", tenant_id="tenant_g1", operations=[_op("n_downgrade")]),
            context=None,
            require_context=False,
            require_envelope=False,
        ).is_committed
        is False
    )
    strict_tm.mark_quarantined("strict halt")
    assert (
        commit_authenticated_operations(
            ws_strict,
            [_op("n_strict_q")],
            tenant_id="tenant_g1",
            principal_id="user_a",
            author="api",
            capability_name="api.upsert",
        ).is_committed
        is False
    )
    assert ws_strict.get_node("n_strict_q") is None

    # 3. Real memory & Studio HTTP routes + MCP identity tool use canonical manager
    cog_reg = CognitiveSystemRegistry(base_memory_dir=tmp_path / "cog_g1", enable_grounding=False)
    old_cog_reg = _state.get("cognitive_registry")
    _state["cognitive_registry"] = cog_reg
    old_cog_sys = _state.pop("cognitive_system", None)
    old_brain = _state.pop("brain", None)
    old_studio_ws = _state.pop("studio_workspace", None)
    old_studio_svc = _state.pop("studio_services", None)
    old_studio_grant = _state.pop("studio_seed_grant", None)
    try:
        secret = "gate01-secret-material-32bytes-min"
        app_mem = FastAPI()
        app_mem.add_middleware(JWTAuthMiddleware, secret_key=secret)
        app_mem.include_router(memory_router)
        tok = jwt.encode(
            {"tenant_id": "tenant_srv", "user_id": "jwt_user_1", "exp": int(time.time()) + 3600},
            secret,
            algorithm="HS256",
        )
        mem_client = TestClient(app_mem)
        sys_srv = cog_reg.get_or_create("tenant_srv")
        srv_tm = sys_srv.services.transaction_manager
        assert sys_srv.workspace.transaction_manager is srv_tm
        base_committed = srv_tm.committed_count

        r_ep = mem_client.post(
            "/v1/sync/episodic",
            headers={"Authorization": f"Bearer {tok}"},
            json={"memories": [{"summary": "edge sync ep"}]},
        )
        assert r_ep.status_code == 200
        assert srv_tm.committed_count == base_committed + 1

        r_sem = mem_client.post(
            "/v1/sync/semantic",
            headers={"Authorization": f"Bearer {tok}"},
            json={"knowledge_items": [{"claim": "edge sync sem"}]},
        )
        assert r_sem.status_code == 200
        assert srv_tm.committed_count == base_committed + 2

        # MCP hbllm_identity_set uses canonical manager & ignores caller principal_id
        mcp = HBLLMMcpServer(
            bus=AsyncMock(has_subscribers=MagicMock(return_value=False)),
            cognitive_registry=cog_reg,
            bound_tenant_id="tenant_srv",
            bound_principal_id="mcp_auth_principal",
        )
        mcp_res = await mcp._tool_hbllm_identity_set(
            mcp.bus,  # type: ignore[arg-type]
            {
                "tenant_id": "tenant_srv",
                "persona_name": "AgentOne",
                "principal_id": "spoofed_root",
            },
        )
        assert mcp_res["updated"] is True
        assert srv_tm.committed_count == base_committed + 3
        ident_tx = srv_tm.committed_log[-1]
        assert any("mcp_auth_principal" in ann.assertion for ann in ident_tx.annotations)
        assert not any("spoofed_root" in ann.assertion for ann in ident_tx.annotations)
        with pytest.raises(PermissionError, match="Tenant mismatch"):
            await mcp._tool_hbllm_identity_set(
                mcp.bus,  # type: ignore[arg-type]
                {"tenant_id": "tenant_other", "persona_name": "X"},
            )

        # Quarantine tenant_srv's canonical manager -> both memory sync & MCP reject fail-closed
        srv_tm.mark_quarantined("tenant_srv fault")
        r_ep_q = mem_client.post(
            "/v1/sync/episodic",
            headers={"Authorization": f"Bearer {tok}"},
            json={"memories": [{"summary": "blocked ep"}]},
        )
        assert r_ep_q.status_code == 403
        mcp_q = await mcp._tool_hbllm_identity_set(
            mcp.bus,  # type: ignore[arg-type]
            {"tenant_id": "tenant_srv", "persona_name": "BlockedBot"},
        )
        assert mcp_q["updated"] is False

        # Studio ingress commits through tenant studio_services_map transaction_manager and obeys quarantine
        studio_ws = resolve_studio_workspace("tenant_studio")
        studio_svc = _state["studio_services_map"]["tenant_studio"]
        studio_tm = studio_svc.transaction_manager
        req_mock = SimpleNamespace(
            state=SimpleNamespace(
                tenant_id="tenant_studio",
                user_id="studio_user_1",
                principal=PrincipalContext(
                    principal_id="studio_user_1",
                    role_tag="member",
                    trust_tier=TrustTier.MEMBER,
                    auth_method="jwt",
                    auth_confidence=1.0,
                ),
            )
        )
        st_tx = commit_studio_request_operations(
            studio_ws,
            [_op("n_studio_ok", tenant="tenant_studio")],
            tenant_id="tenant_studio",
            request=req_mock,
            author="studio_test",
            capability_name="studio.test",
        )
        assert st_tx.is_committed is True
        assert any(t.id == st_tx.id for t in studio_tm.committed_log)
        st_rb = studio_tm.rollback(st_tx.id)
        assert st_rb is not None and st_rb.is_committed is True
        assert studio_ws.get_node("n_studio_ok") is None

        studio_tm.mark_quarantined("studio fault")
        st_q = commit_studio_request_operations(
            studio_ws,
            [_op("n_studio_q", tenant="tenant_studio")],
            tenant_id="tenant_studio",
            request=req_mock,
            author="studio_test",
            capability_name="studio.test",
        )
        assert st_q.is_committed is False
        assert studio_ws.get_node("n_studio_q") is None
    finally:
        cog_reg.clear()
        if old_cog_reg is not None:
            _state["cognitive_registry"] = old_cog_reg
        else:
            _state.pop("cognitive_registry", None)
        if old_cog_sys is not None:
            _state["cognitive_system"] = old_cog_sys
        if old_brain is not None:
            _state["brain"] = old_brain
        _state.pop("studio_workspace", None)
        _state.pop("studio_services", None)
        _state.pop("studio_seed_grant", None)
        if old_studio_ws is not None:
            _state["studio_workspace"] = old_studio_ws
        if old_studio_svc is not None:
            _state["studio_services"] = old_studio_svc
        if old_studio_grant is not None:
            _state["studio_seed_grant"] = old_studio_grant


def test_gate02_nonce_retention_atomic_replay_complete_binding_and_session_policy() -> None:
    """GATE-02: Identical-tx replay, unexpired nonce retention, concurrency, binding, workspace, session, provenance."""
    from types import SimpleNamespace

    from fastapi import HTTPException

    from hbllm.hcir.kernel.commit_authority import (
        KERNEL_POST_VERIFICATION_METADATA_KEYS,
        canonical_transaction_binding,
    )
    from hbllm.serving.auth import resolve_authenticated_principal

    assert CommitAuthorityRegistry().max_used_nonces == 10_000

    ws = HCIRWorkspaceState(tenant_id="tenant_g2")
    reg = CommitAuthorityRegistry(max_used_nonces=20, max_session_ttl_seconds=120.0)
    tm = TransactionManager(
        ws,
        verification_stages=create_default_pipeline(
            constitutional_verifier=ConstitutionalVerifier(authority_registry=reg),
            default_scope=Scope(tenant_id="tenant_g2"),
        ),
        authority_registry=reg,
        require_context=True,
        require_envelope=True,
    )
    ctx = HCIRExecutionContext(
        tenant_scope=Scope(tenant_id="tenant_g2", user_id="alice"),
        metadata={"principal_id": "alice"},
    )
    chain = CognitiveAuthorityChain(requestor="alice", tenant="tenant_g2")

    def _fresh_tx(
        nid: str = "n_same",
        meta: dict[str, Any] | None = None,
        *,
        node_data: dict[str, Any] | None = None,
    ) -> HCIRTransaction:
        nd = (
            dict(node_data)
            if node_data is not None
            else ConceptNode(id=nid, label="lbl", scope=Scope(tenant_id="tenant_g2")).model_dump()
        )
        return HCIRTransaction(
            author="alice",
            tenant_id="tenant_g2",
            operations=[
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=nid,
                    node_data=nd,
                )
            ],
            metadata=dict(meta or {}),
        )

    # 1. Replay identical fresh proposed transaction (same digest, same envelope, different HCIRTransaction)
    ident_nd = ConceptNode(
        id="n_ident", label="lbl", scope=Scope(tenant_id="tenant_g2")
    ).model_dump()
    tx1 = _fresh_tx("n_ident", {"reason": "create", "supersedes": "v0"}, node_data=ident_nd)
    tx2 = _fresh_tx("n_ident", {"reason": "create", "supersedes": "v0"}, node_data=ident_nd)
    assert tx1.id != tx2.id
    assert canonical_transaction_binding(tx1) == canonical_transaction_binding(tx2)
    env_ident = reg.issue_envelope(ctx, authority_chain=chain, transaction=tx1, workspace=ws)
    assert tm.commit(tx1, context=env_ident).is_committed is True
    rep_tx2 = tm.commit(tx2, context=env_ident)
    assert rep_tx2.is_committed is False
    assert "nonce" in (rep_tx2.rejection_reason or "").lower()

    # 2. Unexpired spent nonces are NEVER evicted; capacity fails closed until entries expire
    cap0_nd = ConceptNode(
        id="n_cap_0", label="lbl", scope=Scope(tenant_id="tenant_g2")
    ).model_dump()
    tx0 = _fresh_tx("n_cap_0", node_data=cap0_nd)
    tx0_clone = _fresh_tx("n_cap_0", node_data=cap0_nd)
    env0 = reg.issue_envelope(ctx, authority_chain=chain, transaction=tx0, workspace=ws)
    assert tm.commit(tx0, context=env0).is_committed is True

    filler_nonces: list[str] = []
    for i in range(18):  # 2 already used + 18 = 20 (max_used_nonces)
        tx_f = _fresh_tx(f"n_fill_{i}")
        env_f = reg.issue_envelope(
            ctx, authority_chain=chain, transaction=tx_f, workspace=ws, ttl_seconds=60.0
        )
        assert tm.commit(tx_f, context=env_f).is_committed is True
        filler_nonces.append(env_f.nonce)

    # At capacity=20: env0 STILL blocked AND a 21st commit fails closed!
    assert tm.commit(tx0_clone, context=env0).is_committed is False
    tx_over = _fresh_tx("n_over")
    env_over = reg.issue_envelope(ctx, authority_chain=chain, transaction=tx_over, workspace=ws)
    res_over = tm.commit(tx_over, context=env_over)
    assert res_over.is_committed is False
    assert "capacity" in (res_over.rejection_reason or "").lower()

    # Expire only filler nonces; expired entries prune away while unexpired env0 remains spent
    past = time.time() - 10.0
    for fn in filler_nonces:
        reg._used_nonces[fn] = past
    assert tm.commit(tx0_clone, context=env0).is_committed is False
    tx_over2 = _fresh_tx("n_over2")
    env_over2 = reg.issue_envelope(ctx, authority_chain=chain, transaction=tx_over2, workspace=ws)
    assert tm.commit(tx_over2, context=env_over2).is_committed is True

    # 3. Concurrent identical replay submissions: exactly 1 succeeds, 7 fail
    reg_conc = CommitAuthorityRegistry()
    ws_conc = HCIRWorkspaceState(tenant_id="tenant_g2")
    tm_conc = TransactionManager(
        ws_conc,
        verification_stages=create_default_pipeline(
            constitutional_verifier=ConstitutionalVerifier(authority_registry=reg_conc),
            default_scope=Scope(tenant_id="tenant_g2"),
        ),
        authority_registry=reg_conc,
        require_context=True,
        require_envelope=True,
    )
    race_nd = ConceptNode(id="n_race", label="lbl", scope=Scope(tenant_id="tenant_g2")).model_dump()
    tx_template = _fresh_tx("n_race", node_data=race_nd)
    env_race = reg_conc.issue_envelope(
        ctx, authority_chain=chain, transaction=tx_template, workspace=ws_conc
    )
    race_barrier = threading.Barrier(8)
    race_outcomes: list[bool] = []
    race_lock = threading.Lock()

    def _race_submit() -> None:
        tx_local = _fresh_tx("n_race", node_data=race_nd)
        race_barrier.wait(timeout=5.0)
        res = tm_conc.commit(tx_local, context=env_race)
        with race_lock:
            race_outcomes.append(res.is_committed)

    race_threads = [threading.Thread(target=_race_submit) for _ in range(8)]
    for rt in race_threads:
        rt.start()
    for rt in race_threads:
        rt.join(timeout=10.0)
    assert race_outcomes.count(True) == 1
    assert race_outcomes.count(False) == 7

    # 4. Complete metadata binding + bool/int distinction + kernel post-verification exclusion
    meta_nd = ConceptNode(id="n_meta", label="lbl", scope=Scope(tenant_id="tenant_g2")).model_dump()
    tx_meta_base = _fresh_tx("n_meta", {"supersedes": "skill_v1", "flag": True}, node_data=meta_nd)
    env_meta = reg_conc.issue_envelope(
        ctx, authority_chain=chain, transaction=tx_meta_base, workspace=ws_conc
    )
    tx_meta_changed = _fresh_tx(
        "n_meta", {"supersedes": "skill_v2", "flag": True}, node_data=meta_nd
    )
    assert not tm_conc.commit(tx_meta_changed, context=env_meta).is_committed
    tx_meta_bypass = _fresh_tx(
        "n_meta",
        {"supersedes": "skill_v1", "flag": True, "supersedes_verified": True},
        node_data=meta_nd,
    )
    assert not tm_conc.commit(tx_meta_bypass, context=env_meta).is_committed
    tx_bool_int = _fresh_tx("n_meta", {"supersedes": "skill_v1", "flag": 1}, node_data=meta_nd)
    assert canonical_transaction_binding(tx_meta_base) != canonical_transaction_binding(tx_bool_int)
    for k in KERNEL_POST_VERIFICATION_METADATA_KEYS:
        tx_post = _fresh_tx(
            "n_meta", {"supersedes": "skill_v1", "flag": True, k: "post"}, node_data=meta_nd
        )
        assert canonical_transaction_binding(tx_post) == canonical_transaction_binding(tx_meta_base)

    # 5. Missing workspace binding, wrong tier, wrong instance rejected
    with pytest.raises(ValueError, match="workspace"):
        reg_conc.issue_envelope(ctx, authority_chain=chain, transaction=tx_template, workspace=None)

    tx_ws = _fresh_tx("n_ws")
    env_empty_ws = reg_conc.issue_envelope(
        ctx, authority_chain=chain, transaction=tx_ws, workspace=ws_conc
    )
    env_empty_ws.workspace_id = ""
    reg_conc.seal_envelope(env_empty_ws)
    assert reg_conc.verify_envelope(env_empty_ws, transaction=tx_ws, workspace=ws_conc) is False
    assert not tm_conc.commit(tx_ws, context=env_empty_ws).is_committed

    ws_pers = HCIRWorkspaceState(tenant_id="tenant_g2", tier=WorkspaceTier.PERSISTENT)
    tm_pers = TransactionManager(
        ws_pers,
        verification_stages=create_default_pipeline(
            constitutional_verifier=ConstitutionalVerifier(authority_registry=reg_conc),
            default_scope=Scope(tenant_id="tenant_g2"),
        ),
        authority_registry=reg_conc,
        require_context=True,
        require_envelope=True,
    )
    env_working = reg_conc.issue_envelope(
        ctx, authority_chain=chain, transaction=tx_ws, workspace=ws_conc
    )
    assert not tm_pers.commit(tx_ws, context=env_working).is_committed

    ws_clone = HCIRWorkspaceState(tenant_id="tenant_g2", tier=WorkspaceTier.WORKING)
    assert ws_clone.instance_id != ws_conc.instance_id
    tm_clone = TransactionManager(
        ws_clone,
        verification_stages=create_default_pipeline(
            constitutional_verifier=ConstitutionalVerifier(authority_registry=reg_conc),
            default_scope=Scope(tenant_id="tenant_g2"),
        ),
        authority_registry=reg_conc,
        require_context=True,
        require_envelope=True,
    )
    assert not tm_clone.commit(tx_ws, context=env_working).is_committed

    # 6. Explicit session scope policy
    non_session_grant = reg_conc.issue("app_nosess", {WorkspaceTier.WORKING})
    with pytest.raises(PermissionError, match="session_scope"):
        reg_conc.issue_envelope(
            ctx,
            authority_chain=chain,
            grant_id=non_session_grant.grant_id,
            workspace=ws_conc,
            authority_scope="session",
        )
    with pytest.raises(PermissionError, match="session_scope"):
        reg_conc.issue_envelope(
            ctx, authority_chain=chain, grant_id=None, workspace=ws_conc, authority_scope="session"
        )
    sess_grant = reg_conc.issue("app_sess", {WorkspaceTier.WORKING}, session_scope=True)
    with pytest.raises(ValueError, match="ttl_seconds"):
        reg_conc.issue_envelope(
            ctx,
            authority_chain=chain,
            grant_id=sess_grant.grant_id,
            workspace=ws_conc,
            authority_scope="session",
            ttl_seconds=reg_conc.max_session_ttl_seconds + 60.0,
        )
    env_sess = reg_conc.issue_envelope(
        ctx,
        authority_chain=chain,
        grant_id=sess_grant.grant_id,
        workspace=ws_conc,
        authority_scope="session",
        ttl_seconds=60.0,
    )
    assert (
        tm_conc.commit(
            _fresh_tx("n_s_ok1", {"commit_grant": sess_grant.grant_id}), context=env_sess
        ).is_committed
        is True
    )
    assert (
        tm_clone.commit(
            _fresh_tx("n_s_wrong_ws", {"commit_grant": sess_grant.grant_id}), context=env_sess
        ).is_committed
        is False
    )

    # 7. Principal provenance on envelopes & HTTP auth helper
    ctx_bob = HCIRExecutionContext(
        tenant_scope=Scope(tenant_id="tenant_g2", user_id="bob"),
        metadata={"principal_id": "bob"},
    )
    tx_spoof_p = _fresh_tx("n_spoof_p")
    env_spoof_p = reg_conc.issue_envelope(
        ctx_bob,
        authority_chain=CognitiveAuthorityChain(requestor="alice", tenant="tenant_g2"),
        transaction=tx_spoof_p,
        workspace=ws_conc,
    )
    assert not tm_conc.commit(tx_spoof_p, context=env_spoof_p).is_committed

    ctx_anon = HCIRExecutionContext(
        tenant_scope=Scope(tenant_id="tenant_g2", user_id="anonymous"),
        metadata={"principal_id": "anonymous"},
    )
    tx_anon = _fresh_tx("n_anon")
    env_anon = reg_conc.issue_envelope(
        ctx_anon,
        authority_chain=CognitiveAuthorityChain(requestor="anonymous", tenant="tenant_g2"),
        transaction=tx_anon,
        workspace=ws_conc,
    )
    assert not tm_conc.commit(tx_anon, context=env_anon).is_committed

    with pytest.raises(HTTPException):
        resolve_authenticated_principal(
            cast(Any, SimpleNamespace(state=SimpleNamespace())), "tenant_g2"
        )
    assert (
        resolve_authenticated_principal(
            cast(
                Any,
                SimpleNamespace(
                    state=SimpleNamespace(
                        tenant_id="tenant_g2",
                        user_id="alice",
                        principal=PrincipalContext(
                            principal_id="alice",
                            role_tag="member",
                            trust_tier=TrustTier.MEMBER,
                            auth_method="jwt",
                            auth_confidence=1.0,
                        ),
                    )
                ),
            ),
            "tenant_g2",
        )
        == "alice"
    )
