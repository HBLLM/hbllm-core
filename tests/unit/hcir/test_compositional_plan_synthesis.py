"""Unit tests for dynamic bottom-up compositional planning & recursive macro promotion."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from hbllm.hcir.bytecode import InstructionStream, Opcode
from hbllm.hcir.graph import SkillNode
from hbllm.hcir.interpreter import SyscallAllowlist
from hbllm.hcir.nodes import HCIRNodeType
from hbllm.hcir.planning.plan_composer import (
    CompositionalPlanEngine,
    extract_planning_predicates,
)
from hbllm.hcir.planning.universal import UniversalSymbolicPlanner
from hbllm.hcir.planning.universal_types import (
    GoalSpec,
    PlannedExecution,
    PlannedStep,
    SymbolicObservation,
    compile_symbolic_plan_to_stream,
)
from hbllm.hcir.skills.library_learner import LibraryLearner
from hbllm.hcir.workspace_tiers import TieredWorkspace


def test_level1_micro_plan_skills_are_homoiconic_and_allowlist_clean() -> None:
    """Every Level-1 micro-plan SkillNode must carry executable bytecode and pass allowlist."""
    engine = CompositionalPlanEngine(tenant_id="tenant_plan_l1")
    allowlist = SyscallAllowlist(strict=True)
    assert len(engine.micro_skills) >= 12
    for name, sk in engine.micro_skills.items():
        assert isinstance(sk, SkillNode)
        assert sk.precondition_pattern
        assert sk.postcondition_pattern is not None
        assert sk.postcondition_pattern.get("primitive") == name
        assert sk.bytecode_stream is not None
        stream = InstructionStream(**sk.bytecode_stream)
        opcodes = [ins.opcode for ins in stream.instructions]
        assert Opcode.UNIFY in opcodes
        assert Opcode.CALL in opcodes
        assert opcodes[-1] == Opcode.RETURN
        for ins in stream.instructions:
            if ins.opcode == Opcode.EXECUTE:
                cap = str((ins.params or {}).get("capability", ""))
                assert allowlist.classify(cap) == "allowed"


def test_dynamic_composition_promotes_l2_and_recursive_l3_via_library_learner() -> None:
    """Winning multi-phase chains promote to Level-2 composites, fold into Level-3, and feed LibraryLearner."""
    tw = TieredWorkspace(tenant_id="tenant_comp")
    learner = LibraryLearner()
    engine = CompositionalPlanEngine(tenant_id="tenant_comp")

    preds = extract_planning_predicates(
        has_perceptual_graph=True,
        has_ego=True,
        has_explicit_goals=False,
        has_induced_goal=True,
        has_goal_distance=True,
        has_state_vars=True,
        has_target_vars=True,
        has_rules=False,
        has_consolidated_skills=False,
        has_actuator_bounds=False,
        has_causal_precondition=True,
        has_non_ego_active=False,
    )

    def _run_phase(active_name: str) -> None:
        handlers: dict[str, Callable[[], str | None]] = {
            spec_name: (lambda n=spec_name: f"exec_{n}" if n == active_name else None)
            for spec_name in engine.micro_skills
        }
        res, prim, _ = engine.select_and_execute(preds, handlers)
        assert res == f"exec_{active_name}"
        assert prim == active_name

    # Episode 1: two-phase win (perceptual_topology -> counterfactual_var_align)
    _run_phase("perceptual_topology")
    engine.record_outcome(progressed=True, is_success=False, is_failure=False, was_noop=False)
    _run_phase("counterfactual_var_align")
    engine.record_outcome(progressed=True, is_success=True, is_failure=False, was_noop=False)

    stats1 = engine.consolidate_composite_plans(
        library_learner=learner, workspace=tw, tenant_id="tenant_comp"
    )
    assert stats1.promoted_this_pass == 1
    assert stats1.l2_composite_plans == 1
    l2_skill = next(iter(engine.composite_skills.values()))
    assert (l2_skill.properties or {}).get("hierarchy_level") == 2
    assert (l2_skill.properties or {}).get("plan_chain") == [
        "perceptual_topology",
        "counterfactual_var_align",
    ]
    l2_stream = InstructionStream(**(l2_skill.bytecode_stream or {}))
    assert sum(1 for i in l2_stream.instructions if i.opcode == Opcode.CALL) == 2

    # Episode 2: deeper winning chain embedding the L2 composite sub-chain triggers L3 folding
    engine.reset_episode(retain_knowledge=True)
    _run_phase("causal_precondition_act")
    engine.record_outcome(progressed=True, is_success=False, is_failure=False, was_noop=False)
    _run_phase("perceptual_topology")
    engine.record_outcome(progressed=True, is_success=False, is_failure=False, was_noop=False)
    _run_phase("counterfactual_var_align")
    engine.record_outcome(progressed=True, is_success=True, is_failure=False, was_noop=False)

    stats2 = engine.consolidate_composite_plans(
        library_learner=learner, workspace=tw, tenant_id="tenant_comp"
    )
    assert stats2.l2_composite_plans == 2
    l3_skills = [
        sk
        for sk in engine.composite_skills.values()
        if (sk.properties or {}).get("hierarchy_level") == 3
    ]
    assert len(l3_skills) == 1
    l3_props = l3_skills[0].properties or {}
    assert l2_skill.id in (l3_props.get("child_skill_ids") or ())
    assert l3_skills[0].id in tw.brain.graph.nodes

    # Both streams drained into LibraryLearner (wake traces recorded across both episodes)
    assert len(learner.wake_traces) >= 2
    brain_skills = [
        n
        for n in tw.brain.graph.nodes_by_type(HCIRNodeType.SKILL)
        if "plan_composite_skill" in (getattr(n, "tags", ()) or ())
    ]
    assert len(brain_skills) == 2


def test_context_beta_reordering_preserves_cold_start_and_adapts_online() -> None:
    """Cold start follows base priority; repeated no-ops/successes dynamically reorder Tier 2 while keeping Tier 2 > Tier 3."""
    engine = CompositionalPlanEngine()
    preds = extract_planning_predicates(
        has_perceptual_graph=True,
        has_ego=True,
        has_explicit_goals=False,
        has_induced_goal=True,
        has_goal_distance=True,
        has_state_vars=True,
        has_target_vars=True,
        has_rules=False,
        has_consolidated_skills=False,
        has_actuator_bounds=False,
        has_causal_precondition=False,
        has_non_ego_active=False,
    )
    called_order: list[str] = []

    def _make_handlers(*, fail_topo: bool = False) -> dict[str, Callable[[], str | None]]:
        called_order.clear()
        out: dict[str, Callable[[], str | None]] = {}
        for name in engine.micro_skills:

            def _h(n: str = name) -> str | None:
                called_order.append(n)
                if fail_topo and n in {"continuous_control", "perceptual_topology"}:
                    return None
                if n in {"continuous_control", "perceptual_topology", "counterfactual_var_align"}:
                    return f"hit_{n}"
                if n == "frontier_discovery":
                    return "hit_frontier"
                return None

            out[name] = _h
        return out

    # Cold start: continuous_control (80) > perceptual_topology (75) > counterfactual_var_align (60)
    res0, prim0, _ = engine.select_and_execute(preds, _make_handlers())
    assert prim0 == "continuous_control"
    assert res0 == "hit_continuous_control"
    assert called_order == ["continuous_control"]

    # Record repeated no-ops on continuous_control & perceptual_topology and successes on counterfactual_var_align
    for _ in range(20):
        engine.select_and_execute(preds, _make_handlers())
        engine.record_outcome(progressed=False, is_success=False, is_failure=False, was_noop=True)
    for _ in range(20):
        engine.select_and_execute(
            preds,
            {
                **{k: (lambda: None) for k in engine.micro_skills},
                "perceptual_topology": lambda: "hit_perceptual_topology",
            },
        )
        engine.record_outcome(progressed=False, is_success=False, is_failure=False, was_noop=True)
    for _ in range(15):
        engine.select_and_execute(preds, _make_handlers(fail_topo=True))
        engine.record_outcome(progressed=True, is_success=True, is_failure=False, was_noop=False)
        engine.reset_episode(retain_knowledge=True)

    # Clear composites so we directly test Tier-2 Bayesian priority adaptation
    engine.composite_skills.clear()
    res1, prim1, _ = engine.select_and_execute(preds, _make_handlers())
    assert prim1 == "counterfactual_var_align"
    assert res1 == "hit_counterfactual_var_align"

    # Even if frontier_discovery (Tier 3) gets many successes, Tier-2 continuous_control still outranks Tier 3
    for _ in range(10):
        handlers_t3 = {
            name: (lambda n=name: "t3" if n == "frontier_discovery" else None)
            for name in engine.micro_skills
        }
        engine.select_and_execute(preds, handlers_t3)
        engine.record_outcome(progressed=True, is_success=True, is_failure=False, was_noop=False)
        engine.reset_episode(retain_knowledge=True)

    _, prim2, _ = engine.select_and_execute(preds, _make_handlers())
    assert prim2 != "frontier_discovery"


def test_universal_planner_persists_hydrates_and_chains_composite_plan() -> None:
    """UniversalSymbolicPlanner persists composed plan into brain tier, hydrates into fresh planner, and steps stages."""
    tw = TieredWorkspace(tenant_id="tenant_hydrate")
    planner1 = UniversalSymbolicPlanner()

    obs_a = SymbolicObservation(
        facts={"state_vars": {"a": 0}, "phase": 0},
        available_actions=(1, 2),
        goals=(GoalSpec(goal_id="g", target_facts={"phase": 2}),),
        goal_distance=2.0,
        metadata={
            "target_state_vars": {"a": 1},
            "perceptual_graph": {"ego": (0, 0), "entities": []},
        },
    )
    obs_b = SymbolicObservation(
        facts={"state_vars": {"a": 1}, "phase": 1},
        available_actions=(1, 2),
        goals=(GoalSpec(goal_id="g", target_facts={"phase": 2}),),
        goal_distance=1.0,
        metadata={
            "target_state_vars": {"a": 1},
            "perceptual_graph": {"ego": (0, 0), "entities": []},
        },
    )

    # Simulate two productive phases using the internal composer directly & verify persistence/hydration
    preds = extract_planning_predicates(
        has_perceptual_graph=True,
        has_ego=True,
        has_explicit_goals=True,
        has_induced_goal=False,
        has_goal_distance=True,
        has_state_vars=True,
        has_target_vars=True,
        has_rules=False,
        has_consolidated_skills=False,
        has_actuator_bounds=False,
        has_causal_precondition=True,
        has_non_ego_active=False,
    )
    planner1._plan_composer.select_and_execute(
        preds,
        {
            **{k: (lambda: None) for k in planner1._plan_composer.micro_skills},
            "perceptual_topology": lambda: PlannedExecution(
                steps=[PlannedStep(action_id=1)],
                goal_id="g",
                instruction_stream=compile_symbolic_plan_to_stream([PlannedStep(1)], goal_id="g"),
                branch="topo_test",
            ),
        },
    )
    planner1._plan_composer.record_outcome(
        progressed=True, is_success=False, is_failure=False, was_noop=False
    )
    planner1._plan_composer.select_and_execute(
        preds,
        {
            **{k: (lambda: None) for k in planner1._plan_composer.micro_skills},
            "counterfactual_var_align": lambda: PlannedExecution(
                steps=[PlannedStep(action_id=2)],
                goal_id="g",
                instruction_stream=compile_symbolic_plan_to_stream([PlannedStep(2)], goal_id="g"),
                branch="cf_test",
            ),
        },
    )
    planner1._plan_composer.record_outcome(
        progressed=True, is_success=True, is_failure=False, was_noop=False
    )
    planner1._plan_composer.consolidate_composite_plans(workspace=tw, tenant_id="tenant_hydrate")

    planner2 = UniversalSymbolicPlanner()
    hydrated = planner2.hydrate_from_workspace(tw)
    assert hydrated >= 1
    assert len(planner2._plan_composer.composite_skills) == 1

    # Stage 0 returns None -> automatically advances to stage 1 ('counterfactual_var_align')
    stage_calls: list[str] = []

    def _topo_none() -> Any:
        stage_calls.append("perceptual_topology")
        return None

    def _cf_hit() -> PlannedExecution:
        stage_calls.append("counterfactual_var_align")
        return PlannedExecution(
            steps=[PlannedStep(action_id=2)],
            goal_id=obs_b.goals[0].goal_id,
            instruction_stream=compile_symbolic_plan_to_stream([PlannedStep(2)], goal_id="g"),
            branch="cf_test",
        )

    res, prim, comp_id = planner2._plan_composer.select_and_execute(
        preds,
        {
            **{k: (lambda: None) for k in planner2._plan_composer.micro_skills},
            "perceptual_topology": _topo_none,
            "counterfactual_var_align": _cf_hit,
        },
    )
    assert obs_a.facts["phase"] == 0
    assert res is not None and prim == "counterfactual_var_align"
    assert comp_id is not None and comp_id in planner2._plan_composer.composite_skills
    assert stage_calls == ["perceptual_topology", "counterfactual_var_align"]


def test_tier3_exploration_never_promoted_and_stalled_stage_advances() -> None:
    """Tier-3 exploration must never enter composite chains, and stalled composite stages auto-advance."""
    engine = CompositionalPlanEngine()
    preds = extract_planning_predicates(
        has_perceptual_graph=True,
        has_ego=True,
        has_explicit_goals=False,
        has_induced_goal=True,
        has_goal_distance=True,
        has_state_vars=True,
        has_target_vars=True,
        has_rules=False,
        has_consolidated_skills=False,
        has_actuator_bounds=False,
        has_causal_precondition=False,
        has_non_ego_active=False,
    )

    # Part A: frontier_discovery (Tier 3) followed by perceptual_topology (Tier 2) -> win
    engine.select_and_execute(
        preds,
        {
            **{k: (lambda: None) for k in engine.micro_skills},
            "frontier_discovery": lambda: "explore",
        },
    )
    engine.record_outcome(progressed=False, is_success=False, is_failure=False, was_noop=False)
    engine.select_and_execute(
        preds,
        {
            **{k: (lambda: None) for k in engine.micro_skills},
            "perceptual_topology": lambda: "topo",
        },
    )
    engine.record_outcome(progressed=True, is_success=True, is_failure=False, was_noop=False)
    stats = engine.consolidate_composite_plans()
    assert stats.promoted_this_pass == 0
    assert engine.composite_skills == {}

    # Part B: Promote valid Tier-2 composite [perceptual_topology, counterfactual_var_align]
    engine.reset_episode(retain_knowledge=True)
    engine.select_and_execute(
        preds,
        {
            **{k: (lambda: None) for k in engine.micro_skills},
            "perceptual_topology": lambda: "topo",
        },
    )
    engine.record_outcome(progressed=True, is_success=False, is_failure=False, was_noop=False)
    engine.select_and_execute(
        preds,
        {
            **{k: (lambda: None) for k in engine.micro_skills},
            "counterfactual_var_align": lambda: "cf",
        },
    )
    engine.record_outcome(progressed=True, is_success=True, is_failure=False, was_noop=False)
    stats2 = engine.consolidate_composite_plans()
    assert stats2.promoted_this_pass == 1
    engine.reset_episode(retain_knowledge=True)

    both_handlers = {
        **{k: (lambda: None) for k in engine.micro_skills},
        "perceptual_topology": lambda: "topo",
        "counterfactual_var_align": lambda: "cf",
    }
    # Execute stage 0 twice with no-op outcomes
    _, p0, cid0 = engine.select_and_execute(preds, both_handlers)
    assert p0 == "perceptual_topology" and cid0 is not None
    engine.record_outcome(progressed=False, is_success=False, is_failure=False, was_noop=True)
    _, p1, cid1 = engine.select_and_execute(preds, both_handlers)
    assert p1 == "perceptual_topology" and cid1 == cid0
    engine.record_outcome(progressed=False, is_success=False, is_failure=False, was_noop=True)

    # Third call automatically advances to stage 1 even though stage 0 handler still returns non-None
    res2, p2, cid2 = engine.select_and_execute(preds, both_handlers)
    assert res2 == "cf"
    assert p2 == "counterfactual_var_align"
    assert cid2 == cid0


def test_zero_shot_htn_backward_chaining_composes_prerequisites() -> None:
    """Zero-shot HTN backchaining prioritizes unmet prerequisite plans ahead of goal closure."""
    engine = CompositionalPlanEngine()
    preds_no_dep = extract_planning_predicates(
        has_perceptual_graph=True,
        has_ego=True,
        has_explicit_goals=False,
        has_induced_goal=True,
        has_goal_distance=True,
        has_state_vars=True,
        has_target_vars=True,
        has_rules=False,
        has_consolidated_skills=False,
        has_actuator_bounds=False,
        has_causal_precondition=False,
        has_non_ego_active=False,
    )
    # Without active dependency flags, backward_chain_plan returns empty -> parity preserved
    assert engine.backward_chain_plan(preds_no_dep) == ()

    preds_dep = {
        **preds_no_dep,
        "has_state_transform_dependency": True,
        "has_separated_target": True,
    }
    chain = engine.backward_chain_plan(preds_dep)
    assert len(chain) >= 2
    assert "perceptual_topology" in chain
    assert chain[-1] == "goal_descent_search"

    # Without any prior win (episode 0), continuous_control (base=80) would beat perceptual_topology (75),
    # EXCEPT HTN backward-chaining selects perceptual_topology first to unlock dependencies!
    res, prim, cid = engine.select_and_execute(
        preds_dep,
        {
            **{k: (lambda: None) for k in engine.micro_skills},
            "continuous_control": lambda: "cont",
            "perceptual_topology": lambda: "topo_unlock",
            "goal_descent_search": lambda: "desc",
        },
    )
    assert cid is None
    assert res == "topo_unlock"
    assert prim == "perceptual_topology"


def test_mid_episode_subgoal_skill_promotion_and_immediate_reuse() -> None:
    """Mid-episode milestone promotes a reusable subgoal SkillNode persisted and reused same episode."""
    tw = TieredWorkspace(tenant_id="tenant_subgoal")
    engine = CompositionalPlanEngine(tenant_id="tenant_subgoal")
    preds = extract_planning_predicates(
        has_perceptual_graph=True,
        has_ego=True,
        has_explicit_goals=False,
        has_induced_goal=True,
        has_goal_distance=True,
        has_state_vars=False,
        has_target_vars=False,
        has_rules=False,
        has_consolidated_skills=False,
        has_actuator_bounds=False,
        has_causal_precondition=True,
        has_non_ego_active=False,
        has_low_resource=True,
    )
    # Simulate an episode action using causal_precondition_act that restores a resource mid-episode
    engine.select_and_execute(
        preds,
        {
            **{k: (lambda: None) for k in engine.micro_skills},
            "causal_precondition_act": lambda: "trigger_refill",
        },
    )
    engine.record_outcome(progressed=True, is_success=False, is_failure=False, was_noop=False)
    sk = engine.record_subgoal_milestone(
        effect="resource_restored", workspace=tw, tenant_id="tenant_subgoal"
    )
    assert sk is not None
    assert "resource_restored" in engine.subgoal_skills
    assert sk.id in tw.brain.graph.nodes
    assert "plan_subgoal_skill" in (sk.tags or ())

    # Same episode (even with lower base priority on causal_precondition_act=70 vs perceptual_topology=75):
    # backward_chain_plan immediately reuses the promoted 'resource_restored' subgoal skill!
    res, prim, _ = engine.select_and_execute(
        preds,
        {
            **{k: (lambda: None) for k in engine.micro_skills},
            "perceptual_topology": lambda: "topo",
            "causal_precondition_act": lambda: "reuse_refill",
        },
    )
    assert res == "reuse_refill"
    assert prim == "causal_precondition_act"


def test_param_exploration_repeat_suppression_and_compact_calibration() -> None:
    """Non-progressing repeats are penalized globally and compact strides beat jump outliers."""
    from hbllm.hcir.planning.dynamics_synergies import calibrate_grid_displacement
    from hbllm.hcir.planning.global_dynamics import GlobalSetDynamicsModel
    from hbllm.hcir.planning.plan_composer import score_param_exploration_adjustments

    traj = [(b"s0", 6, '{"x":10,"y":10}', b"s1", 1, 0.0, {})]
    pen_repeat, bonus_repeat, _ = score_param_exploration_adjustments(
        action_id=6,
        pkey='{"x":10,"y":10}',
        global_attempts=1,
        lstats=[6.0, 6.0, 0.0],
        delta_stats=[1.0, 0.0, 0.0, 0.0],
        episode_trajectory=traj,
    )
    pen_fresh, bonus_fresh, _ = score_param_exploration_adjustments(
        action_id=6,
        pkey='{"x":20,"y":20}',
        global_attempts=0,
        lstats=None,
        delta_stats=None,
        episode_trajectory=traj,
    )
    assert pen_repeat > pen_fresh
    assert bonus_repeat == 0.0
    assert bonus_fresh == 0.0

    # Compact stride takes precedence over a 1-sample outlier jump
    mvecs: dict[tuple[str | int, str], tuple[int, int]] = {}
    hists: dict[tuple[str | int, str], dict[tuple[int, int], int]] = {}
    non_motion: set[tuple[str | int, str]] = set()
    calibrate_grid_displacement(
        prev_facts={"ego_r": 2, "ego_c": 12},
        curr_facts={"ego_r": 0, "ego_c": 1},
        b_key=(2, ""),
        pkey="",
        is_failure=False,
        is_success=False,
        motion_vectors=mvecs,
        non_motion_actions=non_motion,
        motion_histograms=hists,
    )
    assert mvecs[(2, "")] == (-2, -11)  # retained when no compact stride exists yet
    calibrate_grid_displacement(
        prev_facts={"ego_r": 5, "ego_c": 5},
        curr_facts={"ego_r": 6, "ego_c": 5},
        b_key=(2, ""),
        pkey="",
        is_failure=False,
        is_success=False,
        motion_vectors=mvecs,
        non_motion_actions=non_motion,
        motion_histograms=hists,
    )
    assert mvecs[(2, "")] == (1, 0)  # compact stride overrides equal-count jump outlier

    # GlobalSetDynamicsModel tracks attempted_actions even on no-match transitions and breaks 2-cycles
    gd = GlobalSetDynamicsModel()
    pg_same = {
        "shape": (6, 6),
        "ego": None,
        "barriers": [],
        "entities": [{"feat": 3, "pos": (1, 1)}],
    }
    gd.observe_transition(pg_same, 1, pg_same)
    assert 1 in gd.attempted_actions

    pg_m1 = {"shape": (6, 6), "ego": None, "barriers": [], "entities": [{"feat": 3, "pos": (2, 1)}]}
    pg_m2 = {"shape": (6, 6), "ego": None, "barriers": [], "entities": [{"feat": 3, "pos": (2, 2)}]}
    pg_m3 = {"shape": (6, 6), "ego": None, "barriers": [], "entities": [{"feat": 3, "pos": (2, 3)}]}
    gd.observe_transition(pg_m1, 2, pg_m2)
    gd.observe_transition(pg_m2, 3, pg_m3)
    gd.observe_transition(pg_m2, 4, pg_m1)
    hops = gd.plan_non_ego_action(
        pg=pg_m2,
        avail_ids=[2, 3, 4],
        is_blocked_fn=lambda _: False,
        recent_actions=[3, 4, 3, 4],
    )
    assert hops is not None and hops[0][0] == 2

    # Stagnation without goal targets eventually yields None so fallback / untried actions run
    gd_stag = GlobalSetDynamicsModel()
    gd_stag.observe_transition(pg_m1, 3, pg_m2)
    gd_stag.observe_transition(pg_m2, 4, pg_m1)
    stag_res: Any = None
    for _ in range(7):
        stag_res = gd_stag.plan_non_ego_action(
            pg=pg_m2,
            avail_ids=[3, 4],
            is_blocked_fn=lambda _: False,
            recent_actions=[3, 4, 3, 4],
        )
    assert stag_res is None


def test_abstract_transform_planner_cycle_learning_and_depth() -> None:
    """Learning a cyclic discrete operator avoids premature blacklisting and plans depth > 6."""
    from hbllm.hcir.planning.abstract_transform_planner import AbstractTransformPlanner

    tp = AbstractTransformPlanner()
    # Observe 3-cycle 0 -> 3 -> 5 -> 0 on var v0 under action 6
    tp.observe_var_transition({"v0": 0, "v1": 0}, 6, '{"x":1,"y":1}', {"v0": 3, "v1": 0})
    tp.observe_var_transition({"v0": 3, "v1": 0}, 6, '{"x":1,"y":1}', {"v0": 5, "v1": 0})
    tp.observe_var_transition({"v0": 5, "v1": 0}, 6, '{"x":1,"y":1}', {"v0": 0, "v1": 0})
    # Also model a toggle on v1 under action 6b so ops has >= 2 operators
    tp.observe_var_transition({"v0": 0, "v1": 0}, 6, '{"x":2,"y":2}', {"v0": 0, "v1": 1})
    tp.observe_var_transition({"v0": 0, "v1": 1}, 6, '{"x":2,"y":2}', {"v0": 0, "v1": 0})

    plan = tp.plan_counterfactual_var_descent(
        curr_vars={"v0": 0, "v1": 0},
        target_vars={"v0": 5, "v1": 1},
        available_candidates=[(6, {"x": 1, "y": 1}), (6, {"x": 2, "y": 2})],
        param_key_fn=lambda p: f'{{"x":{p["x"]},"y":{p["y"]}}}' if p else "",
        start_sig=b"s0",
        is_blocked_fn=lambda _s, _a, _p: False,
        is_oscillating_fn=lambda _s, _a, _p: False,
        use_native=False,
    )
    assert plan is not None and len(plan) == 3

    # Depth-7 chain with compact operator count succeeds (previously capped at 6)
    tp_deep = AbstractTransformPlanner()
    keys = [f"k{i}" for i in range(7)]
    cands = [(6, {"x": i, "y": 0}) for i in range(7)]
    zero_state = {k: 0 for k in keys}
    goal_state = {k: 1 for k in keys}
    for i, k in enumerate(keys):
        nxt = dict(zero_state)
        nxt[k] = 1
        tp_deep.observe_var_transition(zero_state, 6, f'{{"x":{i},"y":0}}', nxt)
        tp_deep.observe_var_transition(nxt, 6, f'{{"x":{i},"y":0}}', zero_state)
    deep_plan = tp_deep.plan_counterfactual_var_descent(
        curr_vars=zero_state,
        target_vars=goal_state,
        available_candidates=cands,
        param_key_fn=lambda p: f'{{"x":{p["x"]},"y":{p["y"]}}}' if p else "",
        start_sig=b"deep0",
        is_blocked_fn=lambda _s, _a, _p: False,
        is_oscillating_fn=lambda _s, _a, _p: False,
    )
    assert deep_plan is not None and len(deep_plan) == 7
