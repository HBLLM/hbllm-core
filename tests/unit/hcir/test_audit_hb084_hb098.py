"""Regression tests closing audit findings HB-084 through HB-098."""

from __future__ import annotations

import asyncio
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from hbllm.hbpkg.installer import SkillInstaller
from hbllm.hcir.graph import (
    ActionNode,
    CognitiveGraph,
    ConceptNode,
    ConstraintNode,
    HCIREdge,
    HCIREdgeType,
    NodeLifecycle,
    SkillNode,
    VisualObservationNode,
)
from hbllm.hcir.kernel.capability_resolver import CapabilityResolver
from hbllm.hcir.planning.causal_chaining import (
    detect_and_record_causal_unlocks,
    resolve_causal_precondition_boosts,
)
from hbllm.hcir.reasoning.operators.base import (
    CognitiveContext,
    FrozenGraphView,
    ProblemType,
    ReasoningBudget,
    ReasoningProblem,
)
from hbllm.hcir.reasoning.operators.simulation import SimulationOperator
from hbllm.hcir.reasoning.operators.temporal_dynamics import TemporalVelocityModel
from hbllm.hcir.snn.lif import LIFConfig, LIFNeuron, SpikingAccumulator
from hbllm.hcir.stores.hybrid_span_index import HybridSpanIndex
from hbllm.hcir.types import Scope
from hbllm.hcir.world.causal.transition_kb import (
    TransitionKnowledgeBase,
    TransitionOutcome,
)
from hbllm.perception.correlation_engine import CorrelationCandidate
from hbllm.perception.correlation_transaction import CorrelationTransaction
from hbllm.perception.event_log import EventLog
from hbllm.perception.reality_bus import EventOrigin, PerceptionEvent, RealityEventBus
from hbllm.runtime.adapters.action.system_adapter import SystemActionAdapter
from hbllm.runtime.adapters.action.tts_adapter import TTSActionAdapter
from hbllm.runtime.bootstrap import (
    CognitiveSystemConfig,
    build_cognitive_system,
    count_consolidated_skills,
    summarize_skill_inventory,
)
from hbllm.runtime.cognitive_budget import CognitiveBudgetEngine
from hbllm.runtime.providers.action import ActionIntent
from hbllm.runtime.providers.capability import ProviderCapability
from hbllm.runtime.providers.registry import ProviderRegistry
from plugins.developmental_adapter.blank_brain import create_blank_brain_substrate
from plugins.developmental_adapter.continual_development import ContinualDevelopmentEngine
from plugins.developmental_adapter.environment import BabyWorldEnvironment

# ── HB-084: System & TTS Action Adapters ─────────────────────────────────────


def test_hb084_system_action_adapter_privileges_and_executor() -> None:
    adapter = SystemActionAdapter()

    # Privileged action denied without admin/safety_override
    r1 = asyncio.run(
        adapter.execute(
            ActionIntent(
                action_type="run_command",
                target="ls",
                authorization="user",
            )
        )
    )
    assert r1.success is False
    assert r1.execution_status == "failed"
    assert "Unauthorized" in (r1.error or "")

    # Privileged AND unprivileged real actions fail closed without executor backend
    r2 = asyncio.run(
        adapter.execute(
            ActionIntent(
                action_type="delete_file",
                target="/tmp/foo",
                authorization="admin",
            )
        )
    )
    assert r2.success is False
    assert r2.execution_status == "unavailable"
    assert r2.side_effects_observed == []
    assert "no OS/system executor attached" in (r2.error or "")

    r_notify_unwired = asyncio.run(
        adapter.execute(
            ActionIntent(
                action_type="notify",
                target="dashboard",
                parameters={"message": "ping"},
                authorization="user",
            )
        )
    )
    assert r_notify_unwired.success is False
    assert r_notify_unwired.execution_status == "unavailable"
    assert r_notify_unwired.simulated is False
    assert r_notify_unwired.side_effects_observed == []

    # Explicit simulation mode never claims success=True or observed side effects
    sim_adapter = SystemActionAdapter(allow_simulation=True)
    r_notify_sim = asyncio.run(
        sim_adapter.execute(
            ActionIntent(action_type="notify", target="dashboard", authorization="user")
        )
    )
    assert r_notify_sim.success is False
    assert r_notify_sim.execution_status == "simulated"
    assert r_notify_sim.simulated is True
    assert r_notify_sim.side_effects_observed == []
    assert not r_notify_sim.actual_effect.startswith("Executed")

    # Unknown action rejected
    r3 = asyncio.run(
        adapter.execute(
            ActionIntent(action_type="drop_database", target="x", authorization="admin")
        )
    )
    assert r3.success is False
    assert r3.execution_status == "failed"

    # With injected executor & admin auth, privileged action succeeds honestly
    calls: list[str] = []

    def _exec(intent: ActionIntent) -> dict[str, Any]:
        calls.append(intent.target)
        return {"executed": True, "status": "executed", "actual_effect": "deleted"}

    # Legacy string protocol opt-in accepts verified protocol strings while blocking denied/queued
    legacy_wired = SystemActionAdapter(
        executor=lambda _i: "deleted_legacy", allow_legacy_string_ack=True
    )
    assert (
        asyncio.run(
            legacy_wired.execute(
                ActionIntent(action_type="notify", target="u", authorization="user")
            )
        ).execution_status
        == "executed"
    )
    assert (
        asyncio.run(
            SystemActionAdapter(
                executor=lambda _i: "permission denied: u", allow_legacy_string_ack=True
            ).execute(ActionIntent(action_type="notify", target="u", authorization="user"))
        ).success
        is False
    )

    # Privileged action WITHOUT bound authority_verifier is denied even if label says admin
    unverified_priv = SystemActionAdapter(executor=_exec)
    r_no_verif = asyncio.run(
        unverified_priv.execute(
            ActionIntent(action_type="delete_file", target="/tmp/ok", authorization="admin")
        )
    )
    assert r_no_verif.success is False
    assert r_no_verif.execution_status == "failed"
    assert calls == []

    # With injected executor & bound authority_verifier, privileged action succeeds honestly
    wired = SystemActionAdapter(
        executor=_exec,
        authority_verifier=lambda i: i.authorization in ("admin", "safety_override"),
    )
    r4 = asyncio.run(
        wired.execute(
            ActionIntent(action_type="delete_file", target="/tmp/ok", authorization="admin")
        )
    )
    assert r4.success is True
    assert r4.execution_status == "executed"
    assert r4.simulated is False
    assert r4.side_effects_observed == ["deleted"]
    assert calls == ["/tmp/ok"]

    # Contradictory/empty/simulated/generic-message/non-stringifiable executor outputs fail closed
    from hbllm.runtime.providers.action import ExecutionResult, ExecutionStatus

    for bad_ret, expected_status in (
        (False, "failed"),
        (None, "unknown"),
        (True, "unknown"),
        ({}, "unknown"),
        ({"status": "simulated"}, "simulated"),
        ({"status": "simulated", "ok": True}, "unknown"),
        ({"ok": True, "success": False}, "unknown"),
        ({"ok": True}, "unknown"),  # no observed effect!
        ({"message": "generic info without positive ack"}, "unknown"),
        ({"ok": False, "error": "perm"}, "failed"),
        (object(), "unknown"),
    ):
        res_bad = asyncio.run(
            SystemActionAdapter(executor=lambda _i, _v=bad_ret: _v).execute(
                ActionIntent(action_type="notify", target="u", authorization="user")
            )
        )
        assert res_bad.success is False
        assert res_bad.execution_status == expected_status
        assert res_bad.side_effects_observed == []

    # Unverified preconditions denied fail-closed
    res_pre = asyncio.run(
        wired.execute(
            ActionIntent(
                action_type="notify",
                target="u",
                authorization="user",
                preconditions=["door_locked == True"],
            )
        )
    )
    assert res_pre.success is False and "preconditions" in res_pre.error.lower()

    # ExecutionResult enforces strict status consistency
    with pytest.raises(ValueError):
        ExecutionResult(success=True, execution_status=ExecutionStatus.FAILED)
    with pytest.raises(ValueError):
        ExecutionResult(success=True, execution_status=ExecutionStatus.SIMULATED, simulated=True)

    async def _slow_exec(_i: ActionIntent) -> str:
        await asyncio.sleep(0.05)
        return "late"

    timed_out = asyncio.run(
        SystemActionAdapter(executor=_slow_exec).execute(
            ActionIntent(action_type="notify", target="u", authorization="user", max_duration_ms=5)
        )
    )
    assert timed_out.success is False
    assert timed_out.execution_status == "unknown"
    assert timed_out.side_effects_observed == []
    assert "timed out" in timed_out.error.lower()

    auth_denied = asyncio.run(
        SystemActionAdapter(
            executor=_exec,
            authority_verifier=lambda _i: (False, "policy_freeze"),
        ).execute(ActionIntent(action_type="notify", target="u", authorization="user"))
    )
    assert auth_denied.success is False and "policy_freeze" in auth_denied.error


def test_hb084_tts_adapter_validates_constraints_and_backend() -> None:
    tts = TTSActionAdapter()

    bad_non_int = asyncio.run(
        tts.execute(
            ActionIntent(
                action_type="speak",
                target="speaker",
                parameters={"text": "hello world"},
                safety_constraints=["max_chars=abc"],
            )
        )
    )
    assert bad_non_int.success is False

    bad_zero = asyncio.run(
        tts.execute(
            ActionIntent(
                action_type="speak",
                target="speaker",
                parameters={"text": "hello world"},
                safety_constraints=["max_chars=0"],
            )
        )
    )
    assert bad_zero.success is False

    # Default unwired adapter fails closed (unavailable) and records zero speech_history
    unwired_res = asyncio.run(
        tts.execute(
            ActionIntent(
                action_type="speak",
                target="speaker",
                parameters={"text": "abcdefgh"},
                safety_constraints=["max_chars=3"],
            )
        )
    )
    assert unwired_res.success is False
    assert unwired_res.execution_status == "unavailable"
    assert unwired_res.side_effects_observed == []
    assert tts.speech_history == []

    # Explicit simulation mode never claims success=True or observed hardware side effects
    sim_tts = TTSActionAdapter(allow_simulation=True)
    sim = asyncio.run(
        sim_tts.execute(
            ActionIntent(
                action_type="speak",
                target="speaker",
                parameters={"text": "abcdefgh"},
                safety_constraints=["max_chars=3"],
            )
        )
    )
    assert sim.success is False
    assert sim.execution_status == "simulated"
    assert sim.simulated is True
    assert sim.side_effects_observed == []
    assert sim.actual_effect.startswith("Simulated speech")

    # Wired synthesizer backend executes honestly and rejects False / None / failing outputs
    spoken: list[str] = []

    def _synth(txt: str, _i: ActionIntent) -> dict[str, Any]:
        spoken.append(txt)
        return {"executed": True, "status": "executed", "actual_effect": f"Audio: {txt}"}

    wired_tts = TTSActionAdapter(synthesizer=_synth)
    real_res = asyncio.run(
        wired_tts.execute(
            ActionIntent(
                action_type="speak",
                target="speaker",
                parameters={"text": "abcdefgh"},
                safety_constraints=["max_chars=3"],
            )
        )
    )
    assert real_res.success is True
    assert real_res.execution_status == "executed"
    assert real_res.simulated is False
    assert real_res.side_effects_observed == ["Audio: abc"]
    assert spoken == ["abc"]
    assert wired_tts.speech_history == ["abc"]

    assert (
        asyncio.run(
            TTSActionAdapter(synthesizer=lambda _t, _i: False).execute(
                ActionIntent(action_type="speak", target="speaker", parameters={"text": "hi"})
            )
        ).execution_status
        == "failed"
    )
    assert (
        asyncio.run(
            TTSActionAdapter(synthesizer=lambda _t, _i: None).execute(
                ActionIntent(action_type="speak", target="speaker", parameters={"text": "hi"})
            )
        ).execution_status
        == "unknown"
    )

    # require_backend fails closed when synthesizer is missing even if allow_simulation=True
    strict_tts = TTSActionAdapter(require_backend=True, allow_simulation=True)
    strict_res = asyncio.run(
        strict_tts.execute(
            ActionIntent(action_type="speak", target="speaker", parameters={"text": "hi"})
        )
    )
    assert strict_res.success is False
    assert strict_res.execution_status == "unavailable"


def test_hb084_strict_positive_ack_blocks_ambiguous_strings_and_nonbool_effects() -> None:
    """HB-084 counterexamples: ambiguous strings, queued status, boolean/list effects, & truthy auth strings rejected."""
    for ambiguous in (
        "permission denied: /tmp/x",
        "queued",
        "not executed",
        "pending",
        "accepted",
        {"success": True, "actual_effect": False},
        {"success": True, "actual_effect": []},
        {"success": True, "actual_effect": ["item"]},
        {"success": True, "status": "queued", "actual_effect": "queued for later"},
        {"ok": True, "actual_effect": "queued without completion status"},
        {"status": "cancelled", "actual_effect": "stopped"},
        {"cancelled": True, "actual_effect": "stopped"},
    ):
        res_sys = asyncio.run(
            SystemActionAdapter(executor=lambda _i, _v=ambiguous: _v).execute(
                ActionIntent(action_type="notify", target="dashboard", authorization="user")
            )
        )
        assert res_sys.success is False
        assert res_sys.execution_status != "executed"
        assert res_sys.side_effects_observed == []

    # Arbitrary truthy non-bool authority response ('yes', 1) must be rejected (strict is True required)
    for bad_auth in ("yes", 1, ["admin"]):
        res_auth = asyncio.run(
            SystemActionAdapter(
                executor=lambda _i: {
                    "executed": True,
                    "status": "executed",
                    "actual_effect": "deleted",
                },
                authority_verifier=lambda _i, _a=bad_auth: _a,  # type: ignore[arg-type,return-value]
            ).execute(
                ActionIntent(action_type="delete_file", target="/tmp/x", authorization="admin")
            )
        )
        assert res_auth.success is False
        assert res_auth.execution_status == "failed"


@pytest.mark.asyncio
async def test_hb084_canonical_gateway_provider_receipt_learning_pipeline(
    tmp_path: Path,
) -> None:
    """HB-084 component-composition & contract qualification (System + TTS providers across 6 outcomes).

    Note: no unified wired runtime path connects ActionValidationGateway -> ActionProvider ->
    ExecutionReceiptLedger -> LibraryLearner automatically; this verifies the component contracts
    without claiming end-to-end wired runtime automation.
    """
    from hbllm.hcir.bytecode import InstructionStream
    from hbllm.hcir.graph import GoalNode
    from hbllm.hcir.grounding.actions.gateway import ActionValidationGateway
    from hbllm.hcir.grounding.actions.renderers import DialogueRenderer
    from hbllm.hcir.grounding.contracts.actions import SymbolicActionIntent
    from hbllm.hcir.grounding.contracts.enums import ActionLifecycleState
    from hbllm.hcir.grounding.contracts.references import GroundedEntityRef
    from hbllm.hcir.interpreter import HCIRInterpreter, SyscallAllowlist
    from hbllm.hcir.kernel.services import KernelServices
    from hbllm.hcir.skills.library_learner import LibraryLearner
    from hbllm.hcir.transactions import TransactionOp, TransactionOperation
    from hbllm.hcir.types import Scope
    from hbllm.hcir.workspace_tiers import TieredWorkspace
    from hbllm.hcir.world.option_discovery import SymbolicOptionDiscovery
    from hbllm.runtime.providers.action import ExecutionStatus

    ws = TieredWorkspace(tenant_id="t_hb084_pipe")
    services = KernelServices.create_default(
        ws.working_state,
        tiered_workspace=ws,
        learning_db_dir=tmp_path / "hb084_learn",
    )
    ws.working_state.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.ADD_NODE,
                node_data=GoalNode(
                    id="g_hb084_pipe",
                    description="inform user",
                    scope=Scope(tenant_id="t_hb084_pipe"),
                ).model_dump(),
            )
        ],
        author="test",
    )
    learner = LibraryLearner(ledger_db_path=tmp_path / "hb084_learn" / "learner.db")
    opt_eng = SymbolicOptionDiscovery(
        dedup_db_path=tmp_path / "hb084_learn" / "dedup.db",
        receipt_lookup=services.receipt_lookup,
        durable_learning_required=True,
        durable_learning_available=True,
    )
    opt = opt_eng.induce_option(
        bottleneck="notify_user", subgoal_sequence=("prepare", "inform"), option_id="opt_inform_ok"
    )
    gateway = ActionValidationGateway()
    renderer = DialogueRenderer()
    world_state = {"tracked_entities": {"e_user": {"confidence": 0.99}}}
    interp = HCIRInterpreter(
        ws.working_state, services, syscall_allowlist=SyscallAllowlist(strict=True)
    )

    async def _run_pipeline_case(
        case_id: str, adapter: SystemActionAdapter, post_obs: dict[str, Any]
    ) -> tuple[ExecutionStatus, str, bool]:
        s_intent = SymbolicActionIntent(
            intent_id=f"intent_{case_id}",
            action_type="INFORM",
            target_ref=GroundedEntityRef("e_user"),
            parameters={"template": "Notify {user_name}"},
            expected_outcomes=("informed == True",),
        )
        payload = renderer.render(s_intent, context={"user_name": "Alice"})
        val = gateway.validate_action(s_intent, payload, world_state)
        assert val.is_authorized is True
        rec = gateway.dispatch_action(s_intent, payload, val)

        prov_res = await adapter.execute(
            ActionIntent(
                action_type="notify",
                target="e_user",
                parameters=dict(payload.payload_data),
                authorization="user",
                max_duration_ms=25,
            )
        )
        rep = gateway.report_execution(
            rec,
            success=prov_res.success,
            actuator_message=prov_res.error,
        )
        if rep.state != ActionLifecycleState.EXECUTION_REPORTED:
            return prov_res.execution_status, rep.state.value, False
        verified_rec = gateway.verify_outcome(rep, s_intent, post_obs)
        if (
            prov_res.execution_status != ExecutionStatus.EXECUTED
            or not verified_rec.outcome_verified
        ):
            return prov_res.execution_status, verified_rec.state.value, False

        stream = InstructionStream.model_validate(opt.to_skill_node().bytecode_stream)
        res, rcpt = await interp.execute_with_receipt(stream, scope_key="t_hb084_pipe:w1")
        assert res.success is True
        out = opt_eng.emit_to_library_learner(
            opt,
            learner,
            verified_receipt=rcpt,
            expected_scope="t_hb084_pipe:w1",
            expected_outcome=rcpt.outputs["return_value"],
        )
        return prov_res.execution_status, verified_rec.state.value, bool(out.accepted)

    # 1. Explicit completion -> COMPLETED + receipt + learned skill
    st1, gw1, learned1 = await _run_pipeline_case(
        "completed",
        SystemActionAdapter(
            executor=lambda _i: {
                "executed": True,
                "status": "executed",
                "actual_effect": "informed_user",
            }
        ),
        {"e_user": {"informed": True}},
    )
    assert st1 == ExecutionStatus.EXECUTED and gw1 == ActionLifecycleState.COMPLETED.value
    assert learned1 is True
    assert len(learner.wake_traces) == 1

    # 2. Queue admission (both queued status and bare ok=True without completion status) -> UNKNOWN, NO learning
    for q_idx, q_payload in enumerate(
        (
            {"success": True, "status": "queued", "actual_effect": "queued"},
            {"ok": True, "actual_effect": "queued_without_status"},
        )
    ):
        st_q, gw_q, learned_q = await _run_pipeline_case(
            f"queued_{q_idx}",
            SystemActionAdapter(executor=lambda _i, p=q_payload: p),
            {"e_user": {"informed": True}},
        )
        assert st_q == ExecutionStatus.UNKNOWN
        assert gw_q == ActionLifecycleState.FAILED.value
        assert learned_q is False

    # 3. Simulation -> SIMULATED, NO learning
    st_sim, gw_sim, learned_sim = await _run_pipeline_case(
        "sim",
        SystemActionAdapter(allow_simulation=True),
        {"e_user": {"informed": True}},
    )
    assert st_sim == ExecutionStatus.SIMULATED
    assert gw_sim == ActionLifecycleState.FAILED.value
    assert learned_sim is False

    # 4. Failure -> FAILED, NO learning
    st_fail, gw_fail, learned_fail = await _run_pipeline_case(
        "fail",
        SystemActionAdapter(
            executor=lambda _i: {"executed": False, "status": "failed", "error": "down"}
        ),
        {"e_user": {"informed": True}},
    )
    assert st_fail == ExecutionStatus.FAILED
    assert gw_fail == ActionLifecycleState.FAILED.value
    assert learned_fail is False

    # 5. Unknown timeout -> UNKNOWN, NO learning
    async def _slow_timeout(_i: ActionIntent) -> dict[str, Any]:
        await asyncio.sleep(0.08)
        return {"executed": True, "status": "executed", "actual_effect": "late"}

    st_to, gw_to, learned_to = await _run_pipeline_case(
        "timeout",
        SystemActionAdapter(executor=_slow_timeout),
        {"e_user": {"informed": True}},
    )
    assert st_to == ExecutionStatus.UNKNOWN
    assert gw_to == ActionLifecycleState.FAILED.value
    assert learned_to is False

    # 6a. Explicit cancelled status -> FAILED, NO learning
    st_can, gw_can, learned_can = await _run_pipeline_case(
        "cancelled",
        SystemActionAdapter(
            executor=lambda _i: {"status": "cancelled", "actual_effect": "aborted"}
        ),
        {"e_user": {"informed": True}},
    )
    assert st_can == ExecutionStatus.FAILED
    assert gw_can == ActionLifecycleState.FAILED.value
    assert learned_can is False

    # 6b. Async task cancellation propagates cleanly without forging success/learning
    async def _cancel_exec(_i: ActionIntent) -> dict[str, Any]:
        await asyncio.sleep(0.2)
        return {"executed": True, "status": "executed", "actual_effect": "never"}

    task = asyncio.create_task(
        SystemActionAdapter(executor=_cancel_exec).execute(
            ActionIntent(
                action_type="notify", target="e_user", authorization="user", max_duration_ms=500
            )
        )
    )
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    # 7. TTSActionAdapter contract across completion, queued admission, simulation, failure, timeout, and cancellation
    tts_ok = TTSActionAdapter(
        synthesizer=lambda txt, _i: {
            "executed": True,
            "status": "executed",
            "actual_effect": f"Audio:{txt}",
        }
    )
    tts_res_ok = await tts_ok.execute(
        ActionIntent(action_type="speak", target="speaker_0", parameters={"text": "ready"})
    )
    assert tts_res_ok.execution_status == ExecutionStatus.EXECUTED and tts_res_ok.success is True

    tts_queued = await TTSActionAdapter(
        synthesizer=lambda _t, _i: {"ok": True, "actual_effect": "queued_audio"}
    ).execute(ActionIntent(action_type="speak", target="speaker_0", parameters={"text": "q"}))
    assert tts_queued.execution_status == ExecutionStatus.UNKNOWN and tts_queued.success is False

    tts_sim = await TTSActionAdapter(allow_simulation=True).execute(
        ActionIntent(action_type="speak", target="speaker_0", parameters={"text": "sim"})
    )
    assert tts_sim.execution_status == ExecutionStatus.SIMULATED and tts_sim.success is False

    tts_fail = await TTSActionAdapter(
        synthesizer=lambda _t, _i: {"executed": False, "status": "failed", "error": "muted"}
    ).execute(ActionIntent(action_type="speak", target="speaker_0", parameters={"text": "f"}))
    assert tts_fail.execution_status == ExecutionStatus.FAILED and tts_fail.success is False

    async def _tts_slow(_t: str, _i: ActionIntent) -> dict[str, Any]:
        await asyncio.sleep(0.06)
        return {"executed": True, "status": "executed", "actual_effect": "late"}

    tts_to = await TTSActionAdapter(synthesizer=_tts_slow).execute(
        ActionIntent(
            action_type="speak", target="speaker_0", parameters={"text": "to"}, max_duration_ms=5
        )
    )
    assert tts_to.execution_status == ExecutionStatus.UNKNOWN and tts_to.success is False

    tts_can = await TTSActionAdapter(
        synthesizer=lambda _t, _i: {"status": "cancelled", "actual_effect": "aborted"}
    ).execute(ActionIntent(action_type="speak", target="speaker_0", parameters={"text": "can"}))
    assert tts_can.execution_status == ExecutionStatus.FAILED and tts_can.success is False
    assert len(learner.wake_traces) == 1


# ── HB-085 & HB-086: ProviderRegistry + CognitiveBudgetEngine ────────────────


def test_hb085_hb086_provider_registry_and_cognitive_budget() -> None:
    # Frozen + strict ProviderCapability validation
    cap = ProviderCapability(
        provider_id="local_phi",
        provider_type="cognition",
        capabilities=["text_reasoning", "text_reasoning"],
        requires_network=False,
        latency_profile="low",
        quality_profile="high",
        risk_profile="none",
        energy_cost=0.1,
    )
    assert cap.capabilities == ["text_reasoning"]
    with pytest.raises(Exception):
        cap.provider_id = "mutated"  # type: ignore[misc]

    reg = ProviderRegistry()
    reg.register(object(), cap)
    remote_cap = ProviderCapability(
        provider_id="cloud_big",
        provider_type="cognition",
        capabilities=["text_reasoning"],
        requires_network=True,
        latency_profile="high",
        quality_profile="high",
        risk_profile="medium",
    )
    reg.register(object(), remote_cap)
    assert reg.revision >= 2

    engine = CognitiveBudgetEngine()
    graph = CognitiveGraph()

    # Zero / negative budget abstains
    zero_plan = engine.plan("reason", graph, reg, latency_budget_ms=0)
    assert zero_plan.steps == []
    assert zero_plan.budget_latency_ms == 0

    # local_only admits only non-network providers
    local_plan = engine.plan("reason", graph, reg, latency_budget_ms=500, local_only=True)
    assert local_plan.steps
    assert all(s.provider_id == "local_phi" for s in local_plan.steps)
    assert sum(s.timeout_ms for s in local_plan.steps) <= 500


# ── HB-087: TemporalVelocityModel ────────────────────────────────────────────


def test_hb087_temporal_dynamics_monotonic_swept_and_invalidation() -> None:
    td = TemporalVelocityModel()
    # Add periodic points over dt=2.0s then out-of-order point (must be ignored)
    pts = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0), (0.0, 1.0), (0.0, 0.0)]
    for idx, (x, y) in enumerate(pts):
        td.record_observation("patrol", (x, y), timestamp=10.0 + idx * 2.0)

    traj = td.trajectories["patrol"]
    assert traj.is_periodic is True
    last_t = traj.history[-1][2]
    td.record_observation("patrol", (99.0, 99.0), timestamp=5.0)
    assert traj.history[-1][2] == last_t  # Out-of-order rejected

    # Unknown target returns None instead of falsely saying wait=0 is safe
    assert td.find_safe_wait_time((0.0, 0.0), "unknown_entity") is None

    # Diverging observation invalidates periodic orbit
    td.record_observation("patrol", (50.0, 50.0), timestamp=last_t + 2.0)
    assert traj.is_periodic is False


# ── HB-088, HB-089, HB-090: Perception Transaction, RealityBus, EventLog ─────


def test_hb088_correlation_transaction_enforces_types_tenancy_and_dedup() -> None:
    graph = CognitiveGraph()
    v_a = VisualObservationNode(id="v_a", description="sight", scope=Scope(tenant_id="t1"))
    v_b = VisualObservationNode(id="v_b", description="sound", scope=Scope(tenant_id="t1"))
    v_other = VisualObservationNode(id="v_other", description="other", scope=Scope(tenant_id="t2"))
    concept = ConceptNode(id="concept_1", label="thing", scope=Scope(tenant_id="t1"))
    for node in (v_a, v_b, v_other, concept):
        graph.add_node(node)

    tx = CorrelationTransaction(graph=graph)
    cross_tenant = CorrelationCandidate(
        source_observation_id="v_a",
        target_observation_id="v_other",
        source_modality="visual",
        target_modality="visual",
        temporal_overlap=0.9,
        spatial_overlap=0.9,
        delta_time_ms=10.0,
        score=0.9,
    )
    non_obs = CorrelationCandidate(
        source_observation_id="v_a",
        target_observation_id="concept_1",
        source_modality="visual",
        target_modality="concept",
        temporal_overlap=0.9,
        spatial_overlap=0.9,
        delta_time_ms=10.0,
        score=0.9,
    )
    valid = CorrelationCandidate(
        source_observation_id="v_a",
        target_observation_id="v_b",
        source_modality="visual",
        target_modality="visual",
        temporal_overlap=0.9,
        spatial_overlap=0.9,
        delta_time_ms=10.0,
        score=0.9,
    )
    dup = CorrelationCandidate(
        source_observation_id="v_b",
        target_observation_id="v_a",
        source_modality="visual",
        target_modality="visual",
        temporal_overlap=0.9,
        spatial_overlap=0.9,
        delta_time_ms=10.0,
        score=0.9,
    )
    edges = tx.commit_batch([cross_tenant, non_obs, valid, dup])
    assert len(edges) == 1
    assert edges[0].properties.get("tenant_id") == "t1"


def test_hb089_hb090_reality_bus_isolation_and_event_log_conflict(tmp_path: Path) -> None:
    seen_payloads: list[dict[str, Any]] = []

    async def mutating_sub(ev: PerceptionEvent) -> None:
        ev.payload["tampered"] = True
        seen_payloads.append(dict(ev.payload))

    def reader_sub(ev: PerceptionEvent) -> None:
        seen_payloads.append(dict(ev.payload))

    bus = RealityEventBus(max_autonomy_events_per_key=2)
    bus.subscribe(mutating_sub)
    bus.subscribe(reader_sub)

    async def _run() -> None:
        ev = PerceptionEvent(
            event_id="evt_1",
            entity_id="e1",
            tenant_id="t1",
            event_type="obj",
            payload={"k": 1},
            origin=EventOrigin.AUTONOMY,
        )
        ok1 = await bus.ingest(ev)
        assert ok1 is True
        await bus.drain()
        # Burst limit=2 allows 2, suppresses 3rd
        ev2 = PerceptionEvent(
            event_id="evt_2",
            entity_id="e1",
            tenant_id="t1",
            event_type="obj",
            payload={"k": 2},
            origin=EventOrigin.AUTONOMY,
        )
        ev3 = PerceptionEvent(
            event_id="evt_3",
            entity_id="e1",
            tenant_id="t1",
            event_type="obj",
            payload={"k": 3},
            origin=EventOrigin.AUTONOMY,
        )
        assert await bus.ingest(ev2) is True
        assert await bus.ingest(ev3) is False
        await bus.drain()

    asyncio.run(_run())
    # reader_sub must not observe mutating_sub's payload mutation
    assert {"k": 1} in seen_payloads

    log = EventLog(tmp_path)
    e1 = PerceptionEvent(
        event_id="dup_1", entity_id="e1", tenant_id="alpha", event_type="move", payload={"x": 1}
    )
    e1_same = PerceptionEvent(
        event_id="dup_1", entity_id="e1", tenant_id="alpha", event_type="move", payload={"x": 1}
    )
    e1_conflict = PerceptionEvent(
        event_id="dup_1", entity_id="e1", tenant_id="alpha", event_type="move", payload={"x": 99}
    )
    e2 = PerceptionEvent(
        event_id="other_2",
        logical_clock=2,
        entity_id="e2",
        tenant_id="beta",
        event_type="move",
        payload={"x": 2},
    )
    assert log.append(e1) is True
    assert log.append(e1_same) is False
    with pytest.raises(ValueError, match="Conflicting duplicate event_id"):
        log.append(e1_conflict)
    assert log.append(e2) is True
    alpha_events = list(log.replay(start_clock=0, tenant_id="alpha"))
    assert [e.event_id for e in alpha_events] == ["dup_1"]


# ── HB-091 & HB-092: Causal Chaining + TransitionKB ──────────────────────────


def test_hb091_causal_chaining_distal_vs_translation_and_priority() -> None:
    kb = TransitionKnowledgeBase()
    # Pure translation (same cell count) must NOT record removal
    _, unlocked_move = detect_and_record_causal_unlocks(
        p_entities=[
            {"feat": 2, "pos": (1, 1), "cells": [(1, 1)]},
            {"feat": 5, "pos": (3, 3), "cells": [(3, 3)]},
        ],
        c_entities=[
            {"feat": 5, "pos": (3, 4), "cells": [(3, 4)]},
        ],
        c_er=1,
        c_ec=1,
        moved_grid=True,
        step_idx=1,
        recent_trigger=None,
        step_blocked_targets=set(),
        transition_kb=kb,
    )
    assert unlocked_move is False
    assert kb.query_causal_rules(2) == []

    # True distal removal + multi-hop priority ordering
    kb.record_causal_rule(10, "removes_feature:20", confidence=0.9)
    kb.record_causal_rule(20, "removes_feature:30", confidence=0.9)
    kb.record_outcome(30, TransitionOutcome.BLOCKED)
    prios = resolve_causal_precondition_boosts(
        entities=[
            {"feat": 10, "reachable": True},
            {"feat": 20, "reachable": True},
            {"feat": 30, "reachable": False},
        ],
        transition_kb=kb,
        step_blocked_targets={((0, 0), 30)},
        goal_features=set(),
    )
    # Upstream root 10 (depth 2) should get higher priority (smaller rank) than intermediate 20 (depth 1)
    assert 10 in prios and 20 in prios
    assert prios[10] < prios[20]


def test_hb092_transition_kb_collision_free_and_thresholds() -> None:
    kb = TransitionKnowledgeBase()
    # Keys that used to collide under naïve stringification
    k1 = ("a_b", 1)
    k2 = ("a", "b_1")
    k_bool = (True, 1)
    k_int = (1, 1)
    kb.record_outcome(k1, TransitionOutcome.TRAVERSED)
    kb.record_outcome(k2, TransitionOutcome.BLOCKED)
    kb.record_outcome(k_bool, TransitionOutcome.TRAVERSED)
    kb.record_outcome(k_int, TransitionOutcome.BLOCKED)
    # Single blocked directional observation with no wins -> must NOT falsely mark traversable via delta0 prior!
    kb.record_action_outcome((2, 2), 1, TransitionOutcome.BLOCKED)
    act_ev = kb.evaluate_action_transition((2, 2), 1)
    assert act_ev.traversable is False

    # Fatal locus cannot be reported as traversable
    kb.record_outcome((4, 4), TransitionOutcome.TERMINAL_FAIL, scope="locus", weight=2.0)
    kb.record_outcome((4, 4), TransitionOutcome.TRAVERSED, scope="locus", weight=2.0)
    assert (4, 4) in kb.impassable_loci()
    assert (4, 4) not in kb.traversable_loci()

    # Retract across pos_action / modality_feature
    kb.record_modality_outcome("distal", 7, TransitionOutcome.BLOCKED)
    kb.retract_outcome(("distal", 7), TransitionOutcome.BLOCKED, scope="modality_feature")
    assert kb._modality_beliefs[("distal", 7)].counts.get("blocked", 0.0) == 0.0

    # Lossless serialization round-trip preserves bool vs int and distinct node IDs
    ops = kb.to_transaction_operations()
    node_ids = [op.node_id for op in ops]
    assert len(node_ids) == len(set(node_ids))


# ── HB-093: LIFNeuron ────────────────────────────────────────────────────────


def test_hb093_lif_neuron_validation_projection_and_reset_decay() -> None:
    with pytest.raises(ValueError):
        LIFConfig(threshold=0.0)
    with pytest.raises(ValueError):
        LIFConfig(decay_half_life=-1.0)

    cfg = LIFConfig(threshold=2.0, decay_half_life=1.0, reset_potential=-0.5)
    n = LIFNeuron(cfg, neuron_id="n1")
    n.step(1.0, timestamp=1.0)  # v = 0.5
    proj = n.project_potential(timestamp=2.0)
    assert math.isclose(proj, 0.0, abs_tol=1e-6)  # Half-way from 0.5 toward reset=-0.5
    assert math.isclose(n.v, 0.5, abs_tol=1e-9)  # Pure projection did not mutate v
    # Out-of-order backward timestamp ignored without rewinding clock or altering v
    ev_old = n.step(0.5, timestamp=0.5)
    assert ev_old.fired is False
    assert n.last_update_time == 1.0
    assert math.isclose(n.v, 0.5, abs_tol=1e-9)

    acc = SpikingAccumulator(cfg)
    assert isinstance(acc.get_potential(timestamp=2.0), float)


# ── HB-094: SkillInstaller ───────────────────────────────────────────────────


def test_hb094_skill_installer_atomic_and_confined(tmp_path: Path) -> None:
    skill_md = tmp_path / "good.md"
    skill_md.write_text(
        "---\nname: good-skill\ndescription: Test skill\ncategory: test\ntools: [fs.read]\n---\n"
        "## Steps\n1. Inspect file\n",
        encoding="utf-8",
    )

    # No registries configured -> fail closed
    unconfigured = SkillInstaller()
    res_none = asyncio.run(unconfigured.install_file(skill_md))
    assert res_none.success is False

    # Capability failure rolls back skill store atomically
    class _MemorySkillStore:
        def __init__(self) -> None:
            self.skills: dict[str, dict[str, Any]] = {}

        def store_skill(self, **kwargs: Any) -> None:
            self.skills[kwargs["name"]] = kwargs

        def delete_skill(self, name: str) -> bool:
            return self.skills.pop(name, None) is not None

        def get_skill(self, name: str) -> Any:
            return self.skills.get(name)

        def list_skills(self) -> list[dict[str, Any]]:
            return list(self.skills.values())

    class _FailingCapReg:
        def register(self, _impl: Any) -> None:
            raise RuntimeError("capability rejected")

        def unregister(self, _cap: str, _impl_id: str) -> bool:
            return False

    store = _MemorySkillStore()
    atomic_installer = SkillInstaller(skill_registry=store, capability_registry=_FailingCapReg())
    res_fail = asyncio.run(atomic_installer.install_file(skill_md))
    assert res_fail.success is False
    assert "good-skill" not in store.skills

    # Working install + uninstall + list_installed + CapabilityResolver permissions
    resolver = CapabilityResolver()
    good_installer = SkillInstaller(skill_registry=store, capability_registry=resolver)
    res_ok = asyncio.run(good_installer.install_file(skill_md))
    assert res_ok.success is True
    impl = resolver.resolve_implementation("skill.good-skill")
    assert impl is not None
    assert impl.required_permissions == {"fs.read"}
    listed = asyncio.run(good_installer.list_installed())
    assert len(listed) == 1 and listed[0]["name"] == "good-skill"

    assert asyncio.run(good_installer.uninstall("good-skill")) is True
    assert asyncio.run(good_installer.uninstall("good-skill")) is False

    # Directory install rejects symlink escaping root
    outside = tmp_path / "outside.md"
    outside.write_text(skill_md.read_text(encoding="utf-8"), encoding="utf-8")
    root_dir = tmp_path / "skills_root"
    root_dir.mkdir()
    escape_link = root_dir / "escape.md"
    escape_link.symlink_to(outside)
    batch = asyncio.run(good_installer.install_directory(root_dir))
    assert batch.error_count == 1
    assert "escapes" in batch.results[0].message


# ── HB-095: HybridSpanIndex native snapshot roundtrip & non-finite rejection ─


def test_hb095_hybrid_span_index_snapshot_rejects_nonfinite(tmp_path: Path) -> None:
    idx = HybridSpanIndex(use_native=True)
    if not idx.is_native:
        pytest.skip("Native hbllm_semantic_search backend unavailable")
    snap = tmp_path / "idx.hbhs"
    idx.upsert_span(
        span_id="s1",
        doc_id="d1",
        ordinal=0,
        text="alpha beta",
        symbols=["alpha"],
        section_path=["sec"],
        dense_vec=[1.0, 0.5],
        tenant_id="t1",
    )
    assert idx.save_native_snapshot(snap) == 1
    reloaded = HybridSpanIndex(use_native=True)
    assert reloaded.load_native_snapshot(snap) == 1

    bad_idx = HybridSpanIndex(use_native=True)
    bad_idx.upsert_span(
        span_id="bad1",
        doc_id="d1",
        ordinal=0,
        text="bad vec",
        symbols=[],
        section_path=[],
        dense_vec=[float("nan")],
        tenant_id="t1",
    )
    bad_snap = tmp_path / "bad.hbhs"
    with pytest.raises((OSError, ValueError, RuntimeError)):
        bad_idx.save_native_snapshot(bad_snap)


# ── HB-096: ContinualDevelopmentEngine ───────────────────────────────────────


def test_hb096_continual_development_fail_closed_and_per_stage() -> None:
    substrate = create_blank_brain_substrate()
    env = BabyWorldEnvironment(scenario="affordance_discovery_world")
    eng = ContinualDevelopmentEngine(substrate, env)

    # No baselines -> fail closed (not True!)
    bwt0, ok0 = eng.evaluate_backward_transfer({})
    assert ok0 is False

    # Missing rule confidence defaults to 0.0 and is pruned
    substrate.causal_rules.append({"action": "UNK", "consequence": "NONE"})
    report = eng.consolidate_memory_sleep_cycle()
    assert report["retained_rules"] == 0
    assert report["retention_measured"] is False

    # Non-finite baseline rejected
    with pytest.raises(ValueError):
        eng.record_stage_baseline("S1", float("nan"))

    eng.record_stage_baseline("S1", 0.9)
    eng.record_stage_baseline("S2", 0.5)

    # Missing stage cannot fabricate zero forgetting
    _, ok_incomplete = eng.evaluate_backward_transfer({"S1": 0.9})
    assert ok_incomplete is False

    # Equal gain + severe loss cannot pass via positive mean BWT
    mean_bwt, ok_masked = eng.evaluate_backward_transfer({"S1": 0.6, "S2": 0.9})
    assert mean_bwt > 0.0
    assert ok_masked is False

    # Non-finite evaluation score rejected
    with pytest.raises(ValueError):
        eng.evaluate_backward_transfer({"S1": 0.9, "S2": float("inf")})


# ── HB-097: count_consolidated_skills & summarize_skill_inventory ────────────


def test_hb097_consolidated_skills_excludes_candidates_archived_aliases_and_broken() -> None:
    sys = build_cognitive_system(
        CognitiveSystemConfig(world_id="hb097", memory_dir=None, enable_grounding=False)
    )
    try:
        from hbllm.hcir.transactions import TransactionOp, TransactionOperation

        valid_stream = {
            "author": "test",
            "instructions": [{"opcode": "RETURN", "params": {"yield": []}}],
        }
        s_active = SkillNode(
            id="skill_active",
            skill_name="skill_active",
            bytecode_stream=valid_stream,
            lifecycle=NodeLifecycle.ACTIVE,
        )
        s_alias = SkillNode(
            id="skill_active_alias",
            skill_name="skill_active_alias",
            bytecode_stream=valid_stream,
            lifecycle=NodeLifecycle.ACTIVE,
            properties={"canonical_skill_id": "skill_active"},
        )
        s_archived = SkillNode(
            id="skill_archived",
            skill_name="skill_archived",
            bytecode_stream=valid_stream,
            lifecycle=NodeLifecycle.ARCHIVED,
        )
        s_candidate = SkillNode(
            id="skill_candidate",
            skill_name="skill_candidate",
            bytecode_stream=valid_stream,
            lifecycle=NodeLifecycle.CREATED,
        )
        s_broken = SkillNode(
            id="skill_broken",
            skill_name="skill_broken",
            bytecode_stream=valid_stream,
            lifecycle=NodeLifecycle.ACTIVE,
            properties={"composed_from": ["skill_archived"]},
        )
        tx_brain = sys.tiered_workspace.brain.commit_operations(
            [
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=s.id,
                    node_data=s.model_dump(),
                )
                for s in (s_active, s_archived, s_candidate, s_broken)
            ],
            author="test_hb097",
            grant=sys.tiered_workspace.system_grant,
        )
        assert tx_brain.is_committed
        tx_ws = sys.tiered_workspace.working_state.commit_operations(
            [
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=s_alias.id,
                    node_data=s_alias.model_dump(),
                )
            ],
            author="test_hb097",
        )
        assert tx_ws.is_committed
        # Unpromoted option_discovery / candidate SkillNodes must NOT inflate consolidated count
        sys.engine.option_discovery = SimpleNamespace(
            discovered_options={"opt_unpromoted": object()}
        )

        inv = summarize_skill_inventory(sys)
        assert inv["active_executable"] == 1
        assert inv["durable_executable"] == 1
        assert inv["archived_count"] == 1
        assert inv["broken_dependency_count"] == 1
        assert inv["candidate_count"] >= 2
        assert count_consolidated_skills(sys) == 1
    finally:
        sys.close()


# ── HB-098: SimulationOperator heuristic advisory labeling ───────────────────


def test_hb098_simulation_operator_advisory_gate_and_calibration() -> None:
    graph = CognitiveGraph()
    danger = ActionNode(id="act_danger", intent="wipe", parameters={"cmd": "rm -fr /"})
    blocked_by_con = ActionNode(id="act_constrained", action_type="reboot", intent="reboot")
    unknown = ActionNode(id="act_unknown", intent="flux_capacitate")
    con = ConstraintNode(
        id="con_1",
        constraint_type="safety",
        expression="forbid reboot",
        properties={"forbidden_action_types": ["reboot"]},
    )
    for n in (danger, blocked_by_con, unknown, con):
        graph.add_node(n)
    graph.add_edge(
        HCIREdge(
            edge_type=HCIREdgeType.CONTRADICTS,
            sources=["con_1"],
            targets=["act_unknown"],
        )
    )

    op = SimulationOperator()
    prob = ReasoningProblem(problem_type=ProblemType.PLANNING, description="check actions")
    ctx = CognitiveContext(
        graph_view=FrozenGraphView.from_graph(graph),
        problem=prob,
        budget=ReasoningBudget(compute_ms=100),
    )
    res = op.execute(prob, ctx)
    assert res.conclusions["assessment_mode"] == "heuristic_advisory"
    assert res.conclusions["authoritative_dispatch_gate"] is False
    assert res.conclusions["blocked_count"] == 3
    # Deterministic blocks must have high confidence, NOT 1.0 - 1.0 = 0.0!
    assert res.confidence >= 0.85

    # Clean graph with unmodeled action returns low epistemic confidence and verified_safe=False
    g2 = CognitiveGraph()
    g2.add_node(ActionNode(id="a1", intent="custom_unknown_op"))
    res2 = op.execute(
        prob,
        CognitiveContext(graph_view=FrozenGraphView.from_graph(g2), problem=prob),
    )
    assert res2.conclusions["simulations"][0]["verified_safe"] is False
    assert res2.conclusions["simulations"][0]["authoritative_allowed"] is False
    assert res2.confidence <= 0.35
