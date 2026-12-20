"""ADLI Core Integrity & Developmental Learning Regression Suite (ADLI-001..039)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from hbllm.hcir.abi import ExecutionMetrics
from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
from hbllm.hcir.capabilities.epistemic_curiosity import EpistemicCuriosityController
from hbllm.hcir.feedback import FeedbackAssimilator, FeedbackSignal, FeedbackType
from hbllm.hcir.graph import NodeLifecycle, SkillNode
from hbllm.hcir.grounding.active_multimodal_learner import ActiveMultimodalLearner
from hbllm.hcir.kernel.executive_runtime import ExecutiveRuntime
from hbllm.hcir.kernel.normative import PrincipalContext
from hbllm.hcir.kernel.services import KernelServices
from hbllm.hcir.learning_loop import LearningLoopEngine, SkillCompiler, verify_experience_admission
from hbllm.hcir.receipt import ExecutionReceipt, ExecutionReceiptLedger
from hbllm.hcir.skills.curriculum import CurricularSkillGraph, SkillTier
from hbllm.hcir.skills.declarative import DeclarativeNeuroSymbolicSkill
from hbllm.hcir.skills.library_learner import LibraryLearner
from hbllm.hcir.skills.skill_store import HCIRSkillStore
from hbllm.hcir.snn.plasticity import STDPRule, SynapticConnection
from hbllm.hcir.types import Scope, TrustTier
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.hcir.workspace_tiers import TieredWorkspace


def _sample_stream(entity_id: str, cap: str = "motor.interact") -> InstructionStream:
    return InstructionStream(
        author="test_agent",
        instructions=[
            Instruction(
                opcode=Opcode.UNIFY,
                params={"pattern": {"id": entity_id}, "bind": "$r0"},
                cost_estimate=10,
            ),
            Instruction(
                opcode=Opcode.EXECUTE,
                params={"capability": "motor.navigate", "params": {"target": entity_id}},
                cost_estimate=15,
            ),
            Instruction(
                opcode=Opcode.EXECUTE,
                params={"capability": cap, "params": {"target": entity_id}},
                cost_estimate=15,
            ),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}, cost_estimate=0),
        ],
    )


def _issue_receipt(
    ledger: ExecutionReceiptLedger,
    exec_id: str,
    *,
    tenant_id: str = "t_alpha",
    success: bool = True,
) -> ExecutionReceipt:
    receipt = ExecutionReceipt(
        execution_id=exec_id,
        author="agent",
        success=success,
        capabilities_used=["motor.interact"],
        metrics=ExecutionMetrics(tokens_consumed=20),
    )
    digest = receipt.seal()
    ledger.record_issued(
        receipt,
        digest=digest,
        tenant_id=tenant_id,
        scope_key=f"{tenant_id}:default:default",
    )
    return receipt


# ── ADLI-001 / ADLI-002 / ADLI-039: Experience Admission & Scope Isolation ──


def test_adli_001_unissued_tampered_and_unverified_receipts_rejected() -> None:
    ledger = ExecutionReceiptLedger()
    lookup = ledger.as_read_only()
    ws = HCIRWorkspaceState(tenant_id="t_alpha")
    loop = LearningLoopEngine(ws, receipt_lookup=lookup, strict_mode=True)

    # Forged / unissued receipt
    forged = ExecutionReceipt(
        execution_id="forged_1",
        author="attacker",
        success=True,
        capabilities_used=["motor.interact"],
    )
    forged.seal()
    out = loop.evaluate_receipt(forged, user_reward=1.0, goal_verified=True)
    assert out.utility_score <= 0.0
    assert out.should_extract_skill is False

    # Valid issued receipt but goal unverified in strict mode
    valid = _issue_receipt(ledger, "issued_1", tenant_id="t_alpha")
    out_unv = loop.evaluate_receipt(valid, user_reward=1.0, goal_verified=None)
    assert out_unv.should_extract_skill is False

    # Valid issued receipt + goal verified -> admitted
    out_ok = loop.evaluate_receipt(
        valid, user_reward=1.0, source_stream=_sample_stream("obj_1"), goal_verified=True
    )
    assert out_ok.should_extract_skill is True

    # Non-finite user_reward rejected
    with pytest.raises(ValueError, match="Non-finite"):
        loop.evaluate_receipt(valid, user_reward=float("nan"), goal_verified=True)

    # Wrong tenant receipt rejected
    wrong_tenant = _issue_receipt(ledger, "issued_beta", tenant_id="t_beta")
    adm = verify_experience_admission(
        wrong_tenant,
        receipt_lookup=lookup,
        tenant_id="t_alpha",
        goal_verified=True,
        require_verified_goal=True,
        require_issued_receipt=True,
    )
    assert adm.admitted is False
    assert adm.reason == "receipt_scope_mismatch"


def test_adli_002_039_durable_inbox_scope_isolation_and_no_existence_leak(tmp_path: Path) -> None:
    db_path = tmp_path / "inbox.db"
    learner = LibraryLearner(tenant_id="t_alpha", principal_id="p_1", ledger_db_path=db_path)

    stream_a = _sample_stream("key_a")
    res_a = learner.record_stream(
        stream_a,
        tenant_id="t_alpha",
        principal_id="p_1",
        receipt_key="rk_shared_1",
    )
    assert res_a.accepted is True
    assert res_a.durable_persisted is True

    # Same tenant, different principal query must return indistinguishable unknown/not_found
    q_other_p = learner.query_receipt_status("rk_shared_1", tenant_id="t_alpha", principal_id="p_2")
    q_missing = learner.query_receipt_status(
        "does_not_exist", tenant_id="t_alpha", principal_id="p_2"
    )
    assert q_other_p.disposition == q_missing.disposition == "unknown"
    assert q_other_p.reason == q_missing.reason == "not_found"

    # Cross-tenant collision rejected without leaking owner info
    res_b = learner.record_stream(
        stream_a,
        tenant_id="t_beta",
        principal_id="p_9",
        receipt_key="rk_shared_1",
    )
    assert res_b.accepted is False
    assert res_b.reason == "receipt_not_admissible"

    # Same scope, conflicting payload rejected
    res_conflict = learner.record_stream(
        _sample_stream("key_different"),
        tenant_id="t_alpha",
        principal_id="p_1",
        receipt_key="rk_shared_1",
    )
    assert res_conflict.accepted is False
    assert res_conflict.reason == "stream_digest_mismatch_for_receipt"

    # Same scope, identical payload idempotent
    res_dup = learner.record_stream(
        stream_a,
        tenant_id="t_alpha",
        principal_id="p_1",
        receipt_key="rk_shared_1",
    )
    assert res_dup.accepted is True
    assert res_dup.disposition == "already_accepted"

    # Non-finite human_reward rejected
    res_nan = learner.record_stream(
        _sample_stream("key_c"),
        tenant_id="t_alpha",
        principal_id="p_1",
        human_reward=float("inf"),
    )
    assert res_nan.accepted is False
    assert res_nan.reason == "non_finite_human_reward"

    # Restart hydration preserves receipt and revocation tombstone prevents resurrection (ADLI-011)
    rev = learner.revoke_receipt("rk_shared_1", tenant_id="t_alpha", principal_id="p_1")
    assert rev["revoked"] is True
    reloaded = LibraryLearner(tenant_id="t_alpha", principal_id="p_1", ledger_db_path=db_path)
    assert (
        reloaded.query_receipt_status(
            "rk_shared_1", tenant_id="t_alpha", principal_id="p_1"
        ).disposition
        == "unknown"
    )
    re_admit = reloaded.record_stream(
        _sample_stream("key_a"),
        tenant_id="t_alpha",
        principal_id="p_1",
        receipt_key="rk_shared_1",
    )
    assert re_admit.accepted is False
    assert re_admit.reason == "receipt_revoked"


# ── ADLI-003 / ADLI-004 / ADLI-006 / ADLI-012: Promotion & Durability ──


def test_adli_003_004_strict_promotion_and_missing_workspace_guard(tmp_path: Path) -> None:
    learner = LibraryLearner(
        tenant_id="t_val",
        ledger_db_path=tmp_path / "inbox.db",
        strict_mode=False,
    )
    learner.record_stream(
        _sample_stream("key_1"), tenant_id="t_val", receipt_key="r1", goal_verified=True
    )
    learner.record_stream(
        _sample_stream("key_2"), tenant_id="t_val", receipt_key="r2", goal_verified=True
    )

    # Without workspace and require_durable_commit=True -> must reject commit and promote 0
    res_no_ws = learner.sleep_consolidation(None, tenant_id="t_val", require_durable_commit=True)
    assert res_no_ws["commit_rejected"] is True
    assert res_no_ws["promoted_count"] == 0
    assert len(learner.promoted_skills) == 0

    # With workspace and failing behavior_validator -> candidate staged OBSERVED, NOT ACTIVE
    tw = TieredWorkspace(tenant_id="t_val")
    res_fail = learner.sleep_consolidation(
        tw,
        tenant_id="t_val",
        require_behavioral_validation=True,
        behavior_validator=lambda _cand: (False, 0, 2),
    )
    assert res_fail["promoted_count"] == 0
    assert res_fail["candidate_count"] >= 1
    assert len(res_fail["validation_rejected_ids"]) >= 1
    assert len(learner.promoted_skills) == 0

    # With passing validator -> promoted ACTIVE with honest Beta posterior (not hardcoded 1.0)
    res_pass = learner.sleep_consolidation(
        tw,
        tenant_id="t_val",
        require_behavioral_validation=True,
        behavior_validator=lambda _cand: (True, 3, 1),
    )
    assert res_pass["promoted_count"] >= 1
    sk = next(iter(learner.promoted_skills.values()))
    assert sk.lifecycle == NodeLifecycle.ACTIVE
    assert math.isclose(sk.success_rate, 4.0 / 6.0, rel_tol=1e-6)
    assert sk.properties["behavioral_validated"] is True
    assert sk.invocation_count == 0


def test_adli_006_missing_source_stream_is_non_executable() -> None:
    compiler = SkillCompiler()
    receipt = ExecutionReceipt(
        execution_id="rcpt_nosrc",
        author="agent",
        success=True,
        capabilities_used=["motor.interact"],
    )
    node = compiler.compile_receipt_to_skill(receipt, skill_name="obs_only", tenant_id="t1")
    assert node.lifecycle == NodeLifecycle.OBSERVED
    assert node.provenance.non_executable is True
    assert node.properties["executable"] is False
    assert node.invocation_count == 0


def test_adli_012_quota_and_pair_budget_enforced() -> None:
    learner = LibraryLearner(tenant_id="t_q", max_wake_traces=2, max_pair_comparisons=1)
    assert learner.record_stream(_sample_stream("k1"), tenant_id="t_q").accepted is True
    assert learner.record_stream(_sample_stream("k2"), tenant_id="t_q").accepted is True
    over = learner.record_stream(_sample_stream("k3"), tenant_id="t_q")
    assert over.accepted is False
    assert over.reason == "quota_exceeded"


# ── ADLI-007 / ADLI-008: Curriculum & SkillStore Commit Gates ──


def test_adli_007_curriculum_rejects_cycles_and_uses_beta_posterior() -> None:
    cg = CurricularSkillGraph(tenant_id="t_curr")
    s1 = DeclarativeNeuroSymbolicSkill()
    s1.skill_name = "step_a"
    s2 = DeclarativeNeuroSymbolicSkill()
    s2.skill_name = "step_b"

    n1 = cg.register_skill(s1, tier=SkillTier.MICRO, dependencies=set())
    assert n1.confidence == 0.5
    n1.record_outcome(None)  # unknown outcome does not move confidence
    assert n1.confidence == 0.5 and n1.unknown_count == 1
    n1.record_outcome(True)
    assert math.isclose(n1.confidence, 2.0 / 3.0)

    cg.register_skill(s2, tier=SkillTier.MICRO, dependencies={"step_a"})
    with pytest.raises(ValueError, match="Cyclic"):
        cg.register_skill(s1, tier=SkillTier.MICRO, dependencies={"step_b"})

    # Transaction operation must carry executable bytecode_stream, never metadata-only
    op = n1.to_transaction_operation()
    assert op.node_data is not None
    assert op.node_data["bytecode_stream"] is not None
    assert op.node_data["lifecycle"] == NodeLifecycle.OBSERVED.value


def test_adli_008_skill_store_does_not_shadow_rejected_commit() -> None:
    store = HCIRSkillStore(tenant_id="t_ss")

    def _reject(*_args: Any, **_kwargs: Any) -> Any:
        return type("Tx", (), {"is_committed": False, "status": "rejected"})()

    store._ws.commit_operations = _reject  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="commit rejected"):
        store.store_skill(name="bad_skill", description="should not persist", tools_used=["t"])
    assert "skill_bad_skill" not in store._records


# ── ADLI-009 / ADLI-010: ExecutiveRuntime Replay & Commit Honesty ──


@pytest.mark.asyncio
async def test_adli_010_offline_consolidation_does_not_mark_complete_on_commit_failure() -> None:
    tw = TieredWorkspace(tenant_id="t_rt")
    services = KernelServices.create_default(workspace=tw.brain)
    services.tiered_workspace = tw
    rt = ExecutiveRuntime(services=services)
    rt._state.tenant_id = "t_rt"

    def _reject_commit(*_args: Any, **_kwargs: Any) -> Any:
        return type("Tx", (), {"is_committed": False, "id": "tx_rej"})()

    tw.persistent.commit_operations = _reject_commit  # type: ignore[method-assign]
    await rt.run_offline_consolidation()
    assert rt._consolidation_count == 0
    assert rt._is_idle_consolidated is False


# ── ADLI-013 / ADLI-014 / ADLI-021 / ADLI-038 ──


def test_adli_013_multimodal_skill_staged_observed_and_no_baked_tenant() -> None:
    ws = HCIRWorkspaceState(tenant_id="t_mm")
    learner = ActiveMultimodalLearner()
    sk = learner.consolidate_multimodal_skill(ws, skill_name="look_and_bind", tenant_id="t_mm")
    assert sk.lifecycle == NodeLifecycle.OBSERVED
    assert sk.properties["behavioral_validated"] is False
    assert sk.invocation_count == 0


@pytest.mark.asyncio
async def test_adli_014_curiosity_hard_session_quota_and_commit_ack() -> None:
    resolver = MagicMock()
    resolver.has_capability.return_value = True
    resolver.resolve_and_execute = AsyncMock(
        return_value={
            "ok": True,
            "propositions_ingested": 0,
            "results": [{"url": "https://example.com", "snippet": "test"}],
        }
    )
    tw = TieredWorkspace(tenant_id="t_cur")
    ctrl = EpistemicCuriosityController(resolver, tw, max_session_queries=1)
    r1 = await ctrl.research_concept("concept_one", uncertainty=0.95)
    assert r1.researched is True
    assert r1.disposition == "ingested_testimony"
    # Second distinct query must be blocked by hard session quota even though deque holds 1
    r2 = await ctrl.research_concept("concept_two", uncertainty=0.95)
    assert r2.researched is False
    assert r2.disposition == "quota_exhausted"


def test_adli_021_stdp_rejects_non_finite_reward_and_timestamp() -> None:
    rule = STDPRule(learning_rate=0.1)
    conn = SynapticConnection(source="a", target="b", weight=0.5, base_weight=0.5)
    conn.last_pre_time = 1.0
    conn.last_post_time = 1.1
    assert rule.update(conn, True, True, float("nan"), reward_signal=1.0) == 0.0
    assert rule.update(conn, True, True, 1.2, reward_signal=float("inf")) == 0.0
    assert conn.weight == 0.5


def test_adli_038_feedback_correction_skill_is_observed_not_active() -> None:
    tw = TieredWorkspace(tenant_id="t_fb")
    fb = FeedbackAssimilator(tw.working_state, tiered_workspace=tw)
    principal = PrincipalContext(
        principal_id="u1",
        role_tag="member",
        trust_tier=TrustTier.MEMBER,
        auth_method="jwt",
        auth_confidence=1.0,
    )
    sig = FeedbackSignal(
        tenant_id="t_fb",
        message_id="msg_adli_1",
        principal=principal,
        feedback_type=FeedbackType.CORRECTION,
        rating=1.0,
        corrected_action={"capability": "motor.interact", "params": {"target": "door_1"}},
        comment="Try interacting with door",
    )
    res = fb.assimilate(sig)
    assert res.accepted is True
    assert res.created_skill_id is not None
    sk = tw.persistent.graph.get_node(res.created_skill_id)
    assert isinstance(sk, SkillNode)
    assert sk.lifecycle == NodeLifecycle.OBSERVED
    assert sk.properties["behavioral_validated"] is False
    assert sk.invocation_count == 0


# ── ADLI-018 / ADLI-019 / ADLI-024 / ADLI-026 / ADLI-027 ──


def test_adli_024_control_descriptor_fail_closed_and_bounded_sampling() -> None:
    from hbllm.hcir.world.affordance_discovery import ControlDescriptor, ControlParameterSpec

    # Unknown / external_effect / missing safety envelope must block autonomous probing.
    unsafe = ControlDescriptor(capability_ref="real.arm", effect_class="external_effect")
    assert unsafe.is_autonomous_probe_allowed() is False
    assert unsafe.sample_legal_parameters(seed=7, max_samples=4) == []

    no_env = ControlDescriptor(capability_ref="sim.ch", effect_class="simulation_only")
    assert no_env.is_autonomous_probe_allowed() is False

    safe = ControlDescriptor(
        capability_ref="sim.actuator",
        parameters=(
            ControlParameterSpec("mag", "float", "norm", -1.0, 1.0),
            ControlParameterSpec("mode", "enum", "", allowed_values=("a", "b")),
        ),
        effect_class="simulation_only",
        safety_envelope_ref="safe_v1",
    )
    assert safe.is_autonomous_probe_allowed() is True
    samples = safe.sample_legal_parameters(seed=42, max_samples=6)
    assert len(samples) == 6
    assert all(safe.validate_params(s) for s in samples)
    assert safe.validate_params({"mag": float("nan"), "mode": "a"}) is False
    assert safe.validate_params({"mag": 2.0, "mode": "a"}) is False


def test_adli_026_027_validated_macro_composition_and_dependency_drift() -> None:
    from hbllm.hcir.skills.curriculum import (
        compute_skill_contract_digest,
        is_skill_applicable_with_dependencies,
    )

    cg = CurricularSkillGraph(tenant_id="t_c")
    s1 = DeclarativeNeuroSymbolicSkill()
    s1.skill_name = "micro_a"
    s2 = DeclarativeNeuroSymbolicSkill()
    s2.skill_name = "micro_b"
    cg.register_skill(s1, tier=SkillTier.MICRO, validated=False)
    cg.register_skill(s2, tier=SkillTier.MICRO, validated=True)

    # Unvalidated subskill must block validated macro composition.
    with pytest.raises(ValueError, match="not validated"):
        cg.compose_validated_macro("macro_bad", ["micro_a", "micro_b"])

    cg.register_skill(s1, tier=SkillTier.MICRO, validated=True)
    macro = cg.compose_validated_macro("macro_ok", ["micro_a", "micro_b"])
    assert macro.tier == SkillTier.MACRO
    assert macro.metadata["callee_versions"] == {"micro_a": 2, "micro_b": 1}

    # Dependency digest drift detection (ADLI-027)
    callee = SkillNode(
        id="sk_callee",
        skill_name="callee",
        bytecode_stream=_sample_stream("x").model_dump(),
        lifecycle=NodeLifecycle.ACTIVE,
        scope=Scope(tenant_id="t_c"),
    )
    parent = SkillNode(
        id="sk_parent",
        skill_name="parent",
        bytecode_stream=_sample_stream("y").model_dump(),
        lifecycle=NodeLifecycle.ACTIVE,
        scope=Scope(tenant_id="t_c"),
        properties={
            "callee_skills": ["sk_callee"],
            "dependency_digests": {"sk_callee": compute_skill_contract_digest(callee)},
        },
    )
    ok, reason = is_skill_applicable_with_dependencies(
        parent, {"sk_callee": callee}, expected_tenant="t_c"
    )
    assert ok is True and reason == "applicable"

    mutated = callee.model_copy(update={"parameters": [{"name": "changed"}]})
    ok_drift, reason_drift = is_skill_applicable_with_dependencies(
        parent, {"sk_callee": mutated}, expected_tenant="t_c"
    )
    assert ok_drift is False and "dependency_digest_drift" in reason_drift


def test_adli_018_019_plugin_matrix_and_typed_causal_evidence() -> None:
    from plugins.developmental_adapter.blank_brain import create_blank_brain_substrate
    from plugins.developmental_adapter.causal_discovery import InterventionalCausalDiscoveryEngine
    from plugins.developmental_adapter.continual_development import ContinualDevelopmentEngine
    from plugins.developmental_adapter.environment import BabyWorldEnvironment
    from plugins.developmental_adapter.perception import DevelopmentalPerceptionAdapter

    sub = create_blank_brain_substrate()
    env = BabyWorldEnvironment(scenario="affordance_discovery_world", random_seed=7)
    cont = ContinualDevelopmentEngine(sub, env)

    with pytest.raises(ValueError, match="evaluator_run_id"):
        cont.evaluate_continual_matrix([{"t1": 0.9}], evaluator_run_id="")

    rep = cont.evaluate_continual_matrix(
        [{"t1": 0.9, "t2": 0.2}, {"t1": 0.88, "t2": 0.85}],
        frozen_baselines={"t1": 0.1, "t2": 0.2},
        evaluator_run_id="run_test_1",
        task_version="v1",
    )
    assert rep["complete"] is True
    assert math.isclose(rep["bwt"], -0.02, abs_tol=1e-6)
    assert math.isclose(rep["fwt"], 0.0, abs_tol=1e-6)

    causal = InterventionalCausalDiscoveryEngine(sub, DevelopmentalPerceptionAdapter(), env)
    ev_u = causal.build_typed_evidence_record(
        experiment_id="e_u",
        action_name="PUSH",
        target_id="obj1",
        observed_features={"color": "red"},
        did_move=None,
        tenant_id="t_c",
    )
    assert ev_u.outcome_type.value == "unobserved"
    assert ev_u.observed_value is None
    assert ev_u.outcome_confidence == 0.0
