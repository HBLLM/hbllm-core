"""Unit tests for seeded atomic skills, VM CALL composition, and scenario-scoped scoring."""

from __future__ import annotations

from pathlib import Path

from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
from hbllm.hcir.graph import NodeLifecycle, SkillNode
from hbllm.hcir.planning.universal_types import (
    GoalSpec,
    PlannedStep,
    SymbolicObservation,
    compile_symbolic_plan_to_stream,
    execute_skill_stream_dispatches_sync,
)
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance
from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system


def _make_atomic_skill(
    skill_id: str, action_id: int, capability: str = "motor.interact"
) -> SkillNode:
    stream = InstructionStream(
        author="test_seed",
        description=f"Atomic primitive {action_id}",
        instructions=[
            Instruction(
                opcode=Opcode.EXECUTE,
                params={
                    "capability": capability,
                    "params": {"action_id": action_id},
                    "bind": "$r4",
                },
                cost_estimate=1,
            ),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["$r4"]}, cost_estimate=0),
        ],
    )
    return SkillNode(
        id=skill_id,
        skill_name=skill_id,
        description=f"Atomic action {action_id}",
        precondition_pattern={"action_id": action_id},
        postcondition_pattern={"intent": f"atom_{action_id}"},
        bytecode_stream=stream.model_dump(),
        alpha_success=3.0,
        beta_failure=1.0,
        lifecycle=NodeLifecycle.VALIDATED,
        provenance=Provenance(created_by="test"),
        properties={"action_id": action_id},
        tags=["atomic_action_seed"],
    )


def test_vm_executes_seeded_composite_skill_calling_atomic_seeds() -> None:
    """Core executes hierarchical `Opcode.CALL` SkillNodes and emits CALLs during induction."""
    sys = build_cognitive_system(
        CognitiveSystemConfig(
            world_id="vm_call_compose", seed=0, enable_logging=False, memory_dir=None
        )
    )
    tw = sys.tiered_workspace
    assert tw is not None
    services = sys.services
    planner = sys.engine.working_memory.symbolic_rule_planner

    atom_move = _make_atomic_skill("atom_step_1", 1, "motor.navigate")
    atom_act = _make_atomic_skill("atom_act_5", 5, "motor.interact")
    comp_stream = InstructionStream(
        author="test_seed",
        description="Step then act via CALL",
        instructions=[
            Instruction(opcode=Opcode.CALL, params={"skill_id": "atom_step_1", "bind": "$r4"}),
            Instruction(opcode=Opcode.CALL, params={"skill_id": "atom_act_5", "bind": "$r4"}),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["$r4"]}, cost_estimate=0),
        ],
    )
    comp_skill = SkillNode(
        id="comp_step_and_act",
        skill_name="step_and_act",
        description="Composite two-step skill reusing atomic seeds",
        precondition_pattern={"has_ego": True, "ready_to_commit": True},
        postcondition_pattern={"intent": "step_and_act"},
        bytecode_stream=comp_stream.model_dump(),
        alpha_success=4.0,
        beta_failure=1.0,
        lifecycle=NodeLifecycle.VALIDATED,
        provenance=Provenance(created_by="test"),
        properties={"composed_from": ["atom_step_1", "atom_act_5"]},
        tags=["compositional_skill"],
    )
    tw.brain.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE, node_id=n.id, node_data=n.model_dump()
            )
            for n in (atom_move, atom_act, comp_skill)
        ],
        author="test",
        grant=tw.system_grant,
    )
    planner.hydrate_from_workspace(tw)

    dispatches, _ = execute_skill_stream_dispatches_sync(
        comp_stream, workspace=tw, services=services
    )
    assert [(d["action_id"], d["capability"]) for d in dispatches] == [
        (1, "motor.navigate"),
        (5, "motor.interact"),
    ]

    # When `ready_to_commit` is missing, unmet precondition prevents premature firing
    obs_unready = SymbolicObservation(
        facts={"ego_r": 1, "ego_c": 1},
        available_actions=(1, 5),
        metadata={"perceptual_graph": {"ego": (1, 1)}},
    )
    assert (
        planner._plan_from_skills(
            obs_unready,
            {1, 5},
            predicates={"has_ego": True, "has_perceptual_graph": True},
            workspace=tw,
            services=services,
        )
        is None
    )

    # Untried (no in-context evidence) bytecode skills are left to model-based planners
    ctx = "has_ego|has_perceptual_graph"
    assert (
        planner._plan_from_skills(
            SymbolicObservation(
                facts={"ego_r": 1, "ego_c": 1, "ready_to_commit": True},
                available_actions=(1, 5),
                metadata={"perceptual_graph": {"ego": (1, 1)}},
            ),
            {1, 5},
            predicates={"has_ego": True, "has_perceptual_graph": True},
            workspace=tw,
            services=services,
        )
        is None
    )
    planner._record_skill_context_outcome(ctx, "comp_step_and_act", progressed=True)

    # Once preconditions hold, `_plan_from_skills` unrolls the nested CALL chain via the VM
    obs_ready = SymbolicObservation(
        facts={"ego_r": 1, "ego_c": 1, "ready_to_commit": True},
        available_actions=(1, 5),
        metadata={"perceptual_graph": {"ego": (1, 1)}},
    )
    planned = planner._plan_from_skills(
        obs_ready,
        {1, 5},
        predicates={"has_ego": True, "has_perceptual_graph": True},
        workspace=tw,
        services=services,
    )
    assert planned is not None
    assert planned.source_skill_id == "comp_step_and_act"
    assert [(st.action_id, st.rule_id) for st in planned.steps] == [
        (1, "comp_step_and_act"),
        (5, "comp_step_and_act"),
    ]

    # Bottom-up `_compile_sequence_skill` reuses matching atomic seeds via Opcode.CALL
    induced = planner._compile_sequence_skill(
        skill_id="induced_seq_1_5",
        skill_name="induced_seq",
        description="Induced",
        seq=[(1, None, {"moved": True}), (5, None, {"activated": True})],
        goal_id="win_macro",
    )
    induced_stream = InstructionStream.model_validate(induced.bytecode_stream)
    called_ids = [
        ins.params.get("skill_id")
        for ins in induced_stream.instructions
        if ins.opcode == Opcode.CALL
    ]
    assert called_ids == ["atom_step_1", "atom_act_5"]
    assert "compositional_skill" in induced.tags
    assert (induced.properties or {}).get("composed_from") == ["atom_step_1", "atom_act_5"]


def test_context_keyed_skill_selection_and_library_learner_promotion() -> None:
    """Scenario Beta posteriors specialize per context and winning traces fold via LibraryLearner."""
    sys = build_cognitive_system(
        CognitiveSystemConfig(
            world_id="ctx_skill_scoring", seed=0, enable_logging=False, memory_dir=None
        )
    )
    tw = sys.tiered_workspace
    assert tw is not None
    services = sys.services
    planner = sys.engine.working_memory.symbolic_rule_planner

    atom_1 = _make_atomic_skill("atom_1", 1, "motor.navigate")
    atom_2 = _make_atomic_skill("atom_2", 2, "motor.navigate")
    planner._register_skill_node(atom_1, workspace=tw)
    planner._register_skill_node(atom_2, workspace=tw)

    sk_a = SkillNode(
        id="skill_a",
        skill_name="skill_a",
        description="Branch A",
        precondition_pattern={"enable_test": True},
        postcondition_pattern={"intent": "a"},
        bytecode_stream=compile_symbolic_plan_to_stream(
            [PlannedStep(1)], goal_id="g_a", atomic_skill_ids=["atom_1"]
        ).model_dump(),
        alpha_success=3.0,
        beta_failure=1.0,
        lifecycle=NodeLifecycle.VALIDATED,
        provenance=Provenance(created_by="test"),
        tags=["compositional_skill"],
    )
    sk_b = SkillNode(
        id="skill_b",
        skill_name="skill_b",
        description="Branch B",
        precondition_pattern={"enable_test": True},
        postcondition_pattern={"intent": "b"},
        bytecode_stream=compile_symbolic_plan_to_stream(
            [PlannedStep(2)], goal_id="g_b", atomic_skill_ids=["atom_2"]
        ).model_dump(),
        alpha_success=3.0,
        beta_failure=1.0,
        lifecycle=NodeLifecycle.VALIDATED,
        provenance=Provenance(created_by="test"),
        tags=["compositional_skill"],
    )
    planner._register_skill_node(sk_a, workspace=tw)
    planner._register_skill_node(sk_b, workspace=tw)

    # Context 1 favors skill_a; Context 2 favors skill_b
    for _ in range(3):
        planner._record_skill_context_outcome("has_ego", "skill_a", progressed=True)
        planner._record_skill_context_outcome("has_ego", "skill_b", progressed=False)
        planner._record_skill_context_outcome("has_non_ego_active", "skill_b", progressed=True)
        planner._record_skill_context_outcome("has_non_ego_active", "skill_a", progressed=False)

    obs = SymbolicObservation(
        facts={"enable_test": True},
        available_actions=(1, 2),
        goals=(GoalSpec(goal_id="g"),),
    )
    pick_ego = planner._plan_from_skills(
        obs, {1, 2}, predicates={"has_ego": True}, workspace=tw, services=services
    )
    pick_non_ego = planner._plan_from_skills(
        obs, {1, 2}, predicates={"has_non_ego_active": True}, workspace=tw, services=services
    )
    assert pick_ego is not None and pick_ego.source_skill_id == "skill_a"
    assert pick_non_ego is not None and pick_non_ego.source_skill_id == "skill_b"

    # Consecutive winning induced sequences feed LibraryLearner bottom-up consolidation
    win1 = planner._compile_sequence_skill(
        skill_id="win_1",
        skill_name="win_1",
        description="w1",
        seq=[(1, {"target": "door_a"}, {"ok": True}), (2, {"target": "door_a"}, {"win": True})],
        goal_id="win_macro",
        tags=("win_macro",),
    )
    win2 = planner._compile_sequence_skill(
        skill_id="win_2",
        skill_name="win_2",
        description="w2",
        seq=[(1, {"target": "door_b"}, {"ok": True}), (2, {"target": "door_b"}, {"win": True})],
        goal_id="win_macro",
        tags=("win_macro",),
    )
    planner._consolidate_library_motifs(win1, is_success=True, workspace=tw)
    planner._consolidate_library_motifs(win2, is_success=True, workspace=tw)
    assert any(
        "library_learned_skill" in (sk.tags or ()) for sk in planner.consolidated_skills.values()
    )


def test_close_auto_flushes_skills_and_context_stats_across_restart(tmp_path: Path) -> None:
    """`CognitiveSystem.close()` promotes brain skills & context Beta stats to SQLite across restarts."""
    mem_dir = tmp_path / "persisted_world"
    cfg = CognitiveSystemConfig(
        world_id="auto_flush_world", seed=0, enable_logging=False, memory_dir=mem_dir
    )
    sys1 = build_cognitive_system(cfg)
    p1 = sys1.engine.working_memory.symbolic_rule_planner
    atom = _make_atomic_skill("atom_flush_1", 1, "motor.navigate")
    p1._register_skill_node(atom, workspace=sys1.tiered_workspace)
    p1._record_skill_context_outcome("has_ego", "atom_flush_1", progressed=True)
    p1._record_skill_context_outcome("has_ego", "atom_flush_1", progressed=True)
    sys1.close()

    sys2 = build_cognitive_system(cfg)
    p2 = sys2.engine.working_memory.symbolic_rule_planner
    assert "atom_flush_1" in p2.consolidated_skills
    assert p2._skill_context_stats.get("has_ego", {}).get("atom_flush_1") == (2.0, 0.0)
    sys2.close()


def test_loop_erased_win_macro_replays_from_initial_state() -> None:
    """Winning trajectory macro strips cycles/no-ops and replays cleanly from S0 on restart."""
    sys = build_cognitive_system(
        CognitiveSystemConfig(
            world_id="loop_erase_win", seed=0, enable_logging=False, memory_dir=None
        )
    )
    planner = sys.engine.working_memory.symbolic_rule_planner
    goal = GoalSpec(goal_id="reach_exit", target_facts={"at_exit": True})

    # S0 -> S1 -> (noop) -> S2 -> S1 (cycle) -> S3 -> S4 (win)
    s0 = {"state_hex": "s0", "x": 0}
    s1 = {"state_hex": "s1", "x": 1}
    s2 = {"state_hex": "s2", "x": 2}
    s3 = {"state_hex": "s3", "x": 3}
    s4 = {"state_hex": "s4", "x": 4, "at_exit": True}
    transitions = [
        (s0, 4, s1, False),
        (s1, 5, s1, False),  # noop (same facts)
        (s1, 4, s2, False),
        (s2, 3, s1, False),  # cycle back to S1
        (s1, 2, s3, False),
        (s3, 4, s4, True),  # win
    ]
    for pf, aid, cf, win in transitions:
        planner.record_transition(
            prev_facts=pf,
            action_id=aid,
            params=None,
            curr_facts=cf,
            goals=(goal,),
            is_success=win,
            workspace=sys.tiered_workspace,
        )

    win_skills = [
        sk for sk in planner.consolidated_skills.values() if "win_macro" in (sk.tags or ())
    ]
    assert len(win_skills) == 1
    sk = win_skills[0]
    seq_aids = [step["action_id"] for step in (sk.properties or {}).get("sequence", [])]
    # Clean acyclic path from S0: 4 (S0->S1), 2 (S1->S3), 4 (S3->S4)
    assert seq_aids == [4, 2, 4]

    # Reset episode and replay from S0 — _plan_from_skills matches Step 0 and queues tail
    planner.reset_episode(retain_knowledge=True, is_same_context=False)
    obs0 = SymbolicObservation(
        facts=s0,
        available_actions=(1, 2, 3, 4, 5),
        goals=(goal,),
        metadata={"perceptual_graph": {"ego": (0, 0)}},
    )
    plan = planner._plan_from_skills(
        obs0,
        {1, 2, 3, 4, 5},
        predicates={"has_ego": True, "has_perceptual_graph": True},
        workspace=sys.tiered_workspace,
        services=sys.services,
    )
    assert plan is not None
    assert [st.action_id for st in plan.steps] == [4, 2, 4]
    # Simulate running all 3 steps in sequence: intermediate steps must NOT add false beta penalties
    planner.record_transition(
        prev_facts=s0, action_id=4, params=None, curr_facts=s1, goals=(goal,), is_success=False
    )
    planner.active_plan_queue.popleft()
    planner.record_transition(
        prev_facts=s1, action_id=2, params=None, curr_facts=s3, goals=(goal,), is_success=False
    )
    planner.active_plan_queue.popleft()
    planner.record_transition(
        prev_facts=s3, action_id=4, params=None, curr_facts=s4, goals=(goal,), is_success=True
    )
    replayed = planner.consolidated_skills[sk.id]
    assert replayed.beta_failure == sk.beta_failure
    assert replayed.alpha_success >= sk.alpha_success + 1.0
    assert planner._skill_context_stats
    sys.close()
