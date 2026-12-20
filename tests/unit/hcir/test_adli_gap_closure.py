"""ADLI Gap-Closure Adversarial, Replay, Recovery & Telemetry Tests (ADLI-005..034)."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from hbllm.hcir.abi import ExecutionMetrics
from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
from hbllm.hcir.capabilities.epistemic_curiosity import EpistemicCuriosityController
from hbllm.hcir.graph import NodeLifecycle
from hbllm.hcir.kernel.executive_runtime import ExecutiveRuntime
from hbllm.hcir.kernel.services import KernelServices
from hbllm.hcir.learning_loop import SkillCompiler
from hbllm.hcir.receipt import ExecutionReceipt
from hbllm.hcir.skills.curriculum import CurricularSkillGraph, SkillTier
from hbllm.hcir.skills.declarative import DeclarativeNeuroSymbolicSkill
from hbllm.hcir.skills.induction import SkillInductionEngine
from hbllm.hcir.skills.library_learner import (
    LibraryLearner,
    segment_trace_by_effect_boundaries,
)
from hbllm.hcir.stores.learner_inbox_store import LearnerInboxStore
from hbllm.hcir.workspace_tiers import TieredWorkspace
from plugins.developmental_adapter.blank_brain import create_blank_brain_substrate
from plugins.developmental_adapter.cross_transfer import CrossTransferEngine


def _two_op_stream(entity_id: str) -> InstructionStream:
    return InstructionStream(
        author="agent",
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
                params={"capability": "motor.interact", "params": {"target": entity_id}},
                cost_estimate=15,
            ),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}, cost_estimate=0),
        ],
    )


def test_adli_005_duplicate_replay_100x_and_dependence_group_support(tmp_path: Path) -> None:
    db_path = tmp_path / "inbox.db"
    learner = LibraryLearner(tenant_id="t_dup", ledger_db_path=db_path)
    st1 = _two_op_stream("k_1")
    st2 = _two_op_stream("k_2")

    # Replay the exact same receipt 100 times -> idempotent, zero duplicate support
    first = learner.record_stream(
        st1, tenant_id="t_dup", receipt_key="rk_1", dependence_group="dep_same"
    )
    assert first.accepted is True
    for _ in range(100):
        dup = learner.record_stream(
            st1, tenant_id="t_dup", receipt_key="rk_1", dependence_group="dep_same"
        )
        assert dup.disposition == "already_accepted"

    # Second distinct trace sharing the SAME dependence_group counts as 1 unique group, not 2
    learner.record_stream(st2, tenant_id="t_dup", receipt_key="rk_2", dependence_group="dep_same")
    assert len(learner.wake_traces) == 2

    tw = TieredWorkspace(tenant_id="t_dup")
    res = learner.sleep_consolidation(
        tw,
        tenant_id="t_dup",
        require_behavioral_validation=True,
        behavior_validator=lambda _c: (True, 2, 0),
    )
    if learner.promoted_skills:
        sk = next(iter(learner.promoted_skills.values()))
        assert sk.properties["unique_training_support"] == 1
        assert res["promoted_count"] >= 1


def test_adli_006_compiler_preserves_branches_and_early_return() -> None:
    stream = InstructionStream(
        author="agent",
        instructions=[
            Instruction(
                opcode=Opcode.UNIFY,
                params={"pattern": {"id": "?target"}, "bind": "$r0"},
                cost_estimate=5,
            ),
            Instruction(
                opcode=Opcode.BRANCH,
                params={"condition": "if_empty", "register": "$r0", "target_label": "miss"},
                cost_estimate=0,
            ),
            Instruction(
                opcode=Opcode.EXECUTE,
                params={"capability": "motor.interact", "params": {"target": "$r0"}},
                cost_estimate=10,
            ),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}, cost_estimate=0),
            Instruction(opcode=Opcode.RETURN, params={"yield": []}, label="miss", cost_estimate=0),
        ],
    )
    rcpt = ExecutionReceipt(
        execution_id="rcpt_cfg_1",
        author="agent",
        success=True,
        capabilities_used=["motor.interact"],
        metrics=ExecutionMetrics(tokens_consumed=10),
    )
    sk = SkillCompiler().compile_receipt_to_skill(
        rcpt, skill_name="cfg_skill", tenant_id="t_cfg", source_stream=stream
    )
    assert sk.lifecycle == NodeLifecycle.OBSERVED
    ops = [ins["opcode"] for ins in sk.bytecode_stream["instructions"]]
    assert Opcode.BRANCH in ops
    assert ops.count(Opcode.RETURN) == 2


def test_adli_008_induction_emits_observed_executable_skill() -> None:
    eng = SkillInductionEngine()
    sk = eng.induce_from_symbolic_steps(
        [("motor.navigate", {"target": "x"}), ("motor.interact", {"target": "x"})],
        goal_id="g_ind",
        skill_name="nav_int",
        tenant_id="t_ind",
    )
    assert sk.lifecycle == NodeLifecycle.OBSERVED
    assert sk.bytecode_stream is not None
    assert sk.invocation_count == 0
    assert sk.properties["behavioral_validated"] is False


@pytest.mark.asyncio
async def test_adli_009_offline_replay_never_rewards_past_episodes_without_success() -> None:
    from hbllm.hcir.kernel.protocols import Replayable

    class _FakeCortex(Replayable):  # type: ignore[misc]
        def __init__(self) -> None:
            self.successful_trajectories: list[Any] = []
            self.past_episodes: list[Any] = [[{"action": "fail_step"}]]
            self.calls: list[float] = []

        def replay_forward_and_reverse(self, _traj: Any, terminal_reward: float = 0.0) -> None:
            self.calls.append(terminal_reward)

    tw = TieredWorkspace(tenant_id="t_rep")
    services = KernelServices.create_default(workspace=tw.brain)
    services.tiered_workspace = tw
    rt = ExecutiveRuntime(services=services)
    rt._state.tenant_id = "t_rep"
    cortex = _FakeCortex()
    rt.attach_episodic_cortex(cortex)
    await rt.run_offline_consolidation()
    assert cortex.calls == []


def test_adli_011_revocation_invalidates_promoted_skill_across_restart(tmp_path: Path) -> None:
    db_path = tmp_path / "inbox.db"
    tw = TieredWorkspace(tenant_id="t_rev")
    learner = LibraryLearner(tenant_id="t_rev", ledger_db_path=db_path)
    learner.record_stream(_two_op_stream("a_1"), tenant_id="t_rev", receipt_key="rk_a")
    learner.record_stream(_two_op_stream("a_2"), tenant_id="t_rev", receipt_key="rk_b")
    res = learner.sleep_consolidation(
        tw,
        tenant_id="t_rev",
        require_behavioral_validation=True,
        behavior_validator=lambda _c: (True, 2, 0),
    )
    assert res["promoted_count"] >= 1
    assert len(learner.promoted_skills) >= 1

    rev = learner.revoke_receipt("rk_a", tenant_id="t_rev")
    assert rev["revoked"] is True
    assert len(rev["invalidated_skills"]) >= 1
    assert len(learner.promoted_skills) == 0


def test_adli_023_curriculum_goal_selector_enforces_auth_prereqs_and_budget() -> None:
    cg = CurricularSkillGraph(tenant_id="t_cur")
    base = DeclarativeNeuroSymbolicSkill()
    base.skill_name = "base_op"
    cg.register_skill(base, tier=SkillTier.MICRO, validated=True, confidence=0.95)
    gaps = [
        {"competency_id": "g_unauth", "authorized": False, "goal_relevance": 1.0, "cost": 0.1},
        {
            "competency_id": "g_blocked",
            "prerequisites": ["missing"],
            "goal_relevance": 1.0,
            "cost": 0.1,
        },
        {
            "competency_id": "g_too_exp",
            "prerequisites": ["base_op"],
            "goal_relevance": 1.0,
            "cost": 2.0,
        },
        {
            "competency_id": "g_ok",
            "prerequisites": ["base_op"],
            "goal_relevance": 0.7,
            "info_gain": 0.3,
            "cost": 0.2,
        },
    ]
    picked = cg.select_next_learning_goal(gaps, budget_remaining=1.0)
    assert picked is not None and picked["competency_id"] == "g_ok"
    assert cg.select_next_learning_goal(gaps, budget_remaining=0.0) is None


def test_adli_025_causal_effect_boundary_segmentation() -> None:
    stream = InstructionStream(
        author="agent",
        instructions=[
            Instruction(opcode=Opcode.UNIFY, params={"pattern": {"id": "?a"}, "bind": "$r0"}),
            Instruction(opcode=Opcode.EXECUTE, params={"capability": "motor.navigate"}),
            Instruction(opcode=Opcode.ASSERT, params={"effect": {"moved": True}}),
            Instruction(opcode=Opcode.UNIFY, params={"pattern": {"id": "?b"}, "bind": "$r1"}),
            Instruction(opcode=Opcode.EXECUTE, params={"capability": "motor.interact"}),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["$r1"]}),
        ],
    )
    segs = segment_trace_by_effect_boundaries(stream)
    assert len(segs) == 2
    assert segs[0][-1].opcode == Opcode.ASSERT
    assert segs[1][0].opcode == Opcode.UNIFY


def test_adli_028_single_writer_guard_blocks_competing_writer(tmp_path: Path) -> None:
    db_path = tmp_path / "inbox.db"
    s1 = LearnerInboxStore(db_path, enforce_single_writer=True)
    try:
        with pytest.raises(RuntimeError, match="Single-writer lock already held"):
            LearnerInboxStore(db_path, enforce_single_writer=True)
    finally:
        s1.close()
    # After release, acquiring succeeds again.
    s2 = LearnerInboxStore(db_path, enforce_single_writer=True)
    s2.close()


def test_adli_029_032_034_intent_budget_and_telemetry(tmp_path: Path) -> None:
    db_path = tmp_path / "inbox.db"
    tw = TieredWorkspace(tenant_id="t_bud")
    learner = LibraryLearner(tenant_id="t_bud", ledger_db_path=db_path, max_pair_comparisons=1)
    for i in range(4):
        learner.record_stream(_two_op_stream(f"ent_{i}"), tenant_id="t_bud", receipt_key=f"rk_{i}")
    res = learner.sleep_consolidation(tw, tenant_id="t_bud", require_behavioral_validation=True)
    assert res["budget_exhausted"] is True
    assert res["deferred_pairs"] > 0

    snap = learner.telemetry_snapshot(tenant_id="t_bud")
    assert snap["wake_trace_count"] == 4
    assert snap["mean_skill_success_rate"] is None

    # Zero-query curiosity budget blocks all research calls
    resolver = MagicMock()
    resolver.has_capability.return_value = True
    ctrl = EpistemicCuriosityController(resolver, tw, max_session_queries=0)
    assert ctrl.should_research("anything", uncertainty=1.0) is False

    # Store tracks publication intent lifecycle
    assert learner._inbox_store is not None
    learner._inbox_store.record_publication_intent(
        intent_id="inc_1",
        tenant_scope="t_bud",
        principal_scope="",
        world_scope="",
        payload_digest="abc",
        status="pending",
        skill_ids=["s1"],
    )
    inc = learner._inbox_store.list_incomplete_intents()
    assert any(row["intent_id"] == "inc_1" for row in inc)


def test_adli_016_031_oracle_isolation_blocks_unlearned_credit() -> None:
    # Empty brain must never gain accuracy from hidden obj.rollable metadata
    sub = create_blank_brain_substrate()
    res = CrossTransferEngine(sub).evaluate_cross_world_transfer()
    assert res.zero_shot_transfer_accuracy == 0.0
    assert res.reused_schemas == []
