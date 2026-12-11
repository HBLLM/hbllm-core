"""Unit tests for all 5 domain-blind modern planning & world-model ALUs."""

from __future__ import annotations

from typing import Any

import numpy as np

from hbllm.hcir.planning.affordance_map import CoreSpatialAffordanceMap
from hbllm.hcir.planning.causal_chaining import (
    detect_and_record_causal_unlocks,
    resolve_causal_precondition_boosts,
)
from hbllm.hcir.planning.spacetime_alu import plan_spacetime_reach
from hbllm.hcir.planning.spatiotemporal import DynamicEntityTracker, TrackedEntityState
from hbllm.hcir.planning.stochastic_alu import (
    plan_stochastic_shortest_path,
    solve_stochastic_shortest_path_py,
)
from hbllm.hcir.planning.synergies import rank_pursuit_targets
from hbllm.hcir.planning.universal_types import canonical_param_key
from hbllm.hcir.world.autonomous_epistemic_engine import AutonomousEpistemicEngine
from hbllm.hcir.world.causal.transition_kb import TransitionKnowledgeBase, TransitionOutcome


def test_bayesian_transition_kb_and_cross_seed_resilience() -> None:
    """Engine shares TransitionKB with planner, updates Dirichlet posteriors, and avoids cross-seed deadlock."""
    engine = AutonomousEpistemicEngine()
    assert engine.planner.transition_kb is engine.symbolic_theory.transition_kb

    # Record prior-epoch fatal outcome for feature 2 and 3 across randomized seeds
    engine.planner.transition_kb.record_outcome(2, TransitionOutcome.TERMINAL_FAIL, weight=1.5)
    engine.planner._sync_role_views_from_kb()
    assert engine.planner.feature_lethal_prob(2) >= 0.45

    engine.planner.reset_episode(retain_knowledge=True, is_same_context=False)
    engine.planner.transition_kb.record_outcome(3, TransitionOutcome.TERMINAL_FAIL, weight=1.5)
    engine.planner._sync_role_views_from_kb()

    # Cross-seed epoch advance clears hard_fatal so randomized-role targets remain explorable by lowest risk
    engine.planner.reset_episode(retain_knowledge=True, is_same_context=False)
    assert 2 not in engine.planner.current_context_hard_fatal_features()
    assert 3 not in engine.planner.current_context_hard_fatal_features()

    entities = [
        {"feat": 2, "pos": (1, 1), "count": 1, "reachable": True, "geo_dist": 2},
        {"feat": 3, "pos": (1, 3), "count": 1, "reachable": True, "geo_dist": 2},
    ]
    cands, _ = rank_pursuit_targets(
        entities=entities,
        move_acts=[(1, None, (-1, 0))],
        non_motion=[],
        fatal_features=engine.planner._fatal_features,
        fatal_shapes=set(),
        terminal_success_features=set(),
        terminal_success_shapes=set(),
        fatal_positions=set(),
        step_blocked_targets=set(),
        entity_probe_done=set(),
        probed_entity_actions={},
        separated_features=set(),
        coupled_features=set(),
        sep_count=0,
        param_key_fn=canonical_param_key,
        feature_risk_fn=engine.planner.feature_lethal_prob,
        feature_goal_fn=engine.planner.feature_goal_prob,
        hard_fatal_features=engine.planner.current_context_hard_fatal_features(),
    )
    assert len(cands) == 2

    # Clean traversal evidence eventually overrides a single false-positive fatal signal
    for _ in range(6):
        engine.planner.transition_kb.record_outcome(2, TransitionOutcome.TRAVERSED, weight=1.0)
    engine.planner._sync_role_views_from_kb()
    assert 2 not in engine.planner._fatal_features


def test_ssp_bellman_rust_python_parity_and_hazard_clearance() -> None:
    """Rust solve_stochastic_shortest_path matches Python fallback and routes safely around slip hazards."""
    # 5x5 grid with a hazard at (2, 2); direct step north from (3, 1) passes (2, 1) right next to (2, 2).
    # Under 30% orthogonal slip, stepping right via (2, 0) or (3, 0) has lower expected risk than skirting (2, 2)?
    # Even clearer: bridge between two hazards at (2, 1) and (2, 3) vs safe wide detour around column 0!
    h, w = 5, 5
    obstacles = [False] * (h * w)
    lethal_costs = [0.0] * (h * w)
    lethal_costs[2 * w + 1] = 5000.0
    lethal_costs[2 * w + 3] = 5000.0
    # Wait: if moving up from (3, 2) through (2, 2), orthogonal E/W slip hits (2, 1) or (2, 3) -> death!
    # Moving around through column 0 -> up -> row 0 -> goal (0, 2) stays safe from orthogonal fatal cliffs.
    # Let's make row 2 column 0 open and put wall at (2, 4) so only col 0 or col 2 pass row 2.
    obstacles[2 * w + 4] = True
    # Only orthogonal slip for UP/DOWN moves
    kernels = [
        [(-1, 0, 0.7), (0, -1, 0.15), (0, 1, 0.15)],  # up
        [(1, 0, 0.7), (0, -1, 0.15), (0, 1, 0.15)],  # down
        [(0, -1, 0.7), (-1, 0, 0.15), (1, 0, 0.15)],  # left
        [(0, 1, 0.7), (-1, 0, 0.15), (1, 0, 0.15)],  # right
    ]
    first_blk = [False, False, False, False]

    py_path = solve_stochastic_shortest_path_py(
        h, w, 4, 2, [(0, 2)], obstacles, lethal_costs, kernels, first_blk, False, 1, 128, 64
    )
    move_acts = [(0, None, (-1, 0)), (1, None, (1, 0)), (2, None, (0, -1)), (3, None, (0, 1))]
    rs_hops = plan_stochastic_shortest_path(
        start=(4, 2),
        target_cells={(0, 2)},
        shape=(h, w),
        move_acts=move_acts,
        obstacles={(2, 4)},
        other_entities=set(),
        fatal_cells={(2, 1), (2, 3)},
        cell_risk_map={(2, 1): 5000.0, (2, 3): 5000.0},
        motion_histograms={
            (0, ""): {(-1, 0): 7, (0, -1): 2, (0, 1): 1},
            (1, ""): {(1, 0): 7, (0, -1): 2, (0, 1): 1},
            (2, ""): {(0, -1): 7, (-1, 0): 2, (1, 0): 1},
            (3, ""): {(0, 1): 7, (-1, 0): 2, (1, 0): 1},
        },
        global_slip_rate=0.30,
        first_step_blocked_fn=lambda _a, _p: False,
        param_key_fn=canonical_param_key,
        adj_only=False,
        step_stride=1,
        use_native=True,
    )
    assert py_path is not None and rs_hops is not None
    assert py_path[0] == 2  # Left detour away from narrow hazardous (2,2) squeeze!
    assert int(rs_hops[0][0]) == 2  # Native Rust matches Python SSP decision cleanly!


def test_spacetime_astar_waits_or_ducks_past_mobile_agents() -> None:
    """Space-Time A* waits/ducks into an alcove for a blocker and avoids a moving patroller."""
    # Single-lane horizontal corridor at row 1 from c=0..5 with one alcove at (2, 2); goal at (1, 5).
    obstacles = set()
    for r in range(4):
        for c in range(6):
            if r == 0 or r == 3 or (r == 2 and c != 2):
                obstacles.add((r, c))

    tracks = {
        # Neutral blocker moving left toward ego along row 1 (reaches (1,2) at t=3 after ego ducks into (2,2))
        1: TrackedEntityState(track_id=1, feat=6, pos=(1.0, 5.0), vel=(0.0, -1.0)),
    }
    move_acts = [(0, None, (-1, 0)), (1, None, (1, 0)), (2, None, (0, -1)), (3, None, (0, 1))]
    hops = plan_spacetime_reach(
        start=(1, 0),
        target_cells={(1, 5)},
        shape=(4, 6),
        move_acts=move_acts,
        wait_action=(4, None),
        obstacles=obstacles,
        static_fatal_cells=set(),
        static_other_entities=set(),
        tracks=tracks,
        intent_predictor=None,
        fatal_features=set(),
        fatal_shapes=set(),
        first_step_blocked_fn=lambda _a, _p: False,
    )
    assert hops is not None
    # Verify simulated ego path reaches (1, 5) and never collides with predicted blocker trajectory
    er, ec = 1, 0
    visited_alcove_or_waited = False
    for aid, _, rid in hops:
        if rid == "spacetime_wait":
            visited_alcove_or_waited = True
        else:
            dr, dc = move_acts[int(aid)][2]
            er, ec = er + dr, ec + dc
            if (er, ec) == (2, 2):
                visited_alcove_or_waited = True
    assert (er, ec) == (1, 5)
    assert visited_alcove_or_waited is True


def test_causal_chaining_discovers_unlocks_and_boosts_preconditions() -> None:
    """Causal rule detection captures distal removals + delayed unlocks and boosts preconditions."""
    kb = TransitionKnowledgeBase()
    # Trigger feat=2 consumed -> feat=11 distally removed simultaneously
    p_ents = [
        {"feat": 2, "pos": (1, 2), "cells": [(1, 2)], "reachable": True},
        {"feat": 11, "pos": (4, 4), "cells": [(4, 4)], "reachable": False},
    ]
    c_ents: list[dict] = []
    trig, unlocked = detect_and_record_causal_unlocks(
        p_entities=p_ents,
        c_entities=c_ents,
        c_er=1,
        c_ec=2,
        moved_grid=True,
        step_idx=5,
        recent_trigger=None,
        step_blocked_targets=set(),
        transition_kb=kb,
    )
    assert unlocked is True
    assert trig == (2, 5)
    assert any(r.effect_signature == "removes_feature:11" for r in kb.query_causal_rules(2))

    # Precondition feature 2 should be prioritized ahead of blocked/goal target 11
    boosts = resolve_causal_precondition_boosts(
        entities=p_ents,
        transition_kb=kb,
        step_blocked_targets={((4, 4), 11)},
        goal_features={11},
    )
    assert boosts.get(2, 10) < 10

    # Exports cleanly as HCIR LearnedRuleNode
    ops = kb.to_transaction_operations()
    assert any(
        (op.node_id or "").startswith("kb_rule_")
        and op.node_data
        and op.node_data.get("prediction") == "removes_feature:11"
        for op in ops
    )


def test_core_affordance_map_and_static_occlusion_permanence() -> None:
    """AffordanceMap learns floor/wall roles + shroud dynamics and Tracker keeps outside-FOV static tracks."""
    amap = CoreSpatialAffordanceMap()
    kb = TransitionKnowledgeBase()

    # 8x8 partial-obs grid: shroud=9 everywhere except 3x3 window around ego
    g0 = np.full((8, 8), 9, dtype=int)
    g0[1:4, 1:4] = 0
    g0[1, 1:4] = 4  # wall at top
    g0[2, 2] = 1  # ego at (2, 2)
    g0[3, 3] = 5  # item at (3, 3)

    amap.observe_lattice(g0, ego_pos=(2, 2), transition_kb=kb)
    assert amap.shroud_val == 9
    assert amap.visible_bounds == (1, 3, 1, 3)

    # Move down from (2, 2) -> (3, 2) onto tile 0 -> feature 0 becomes traversable
    g1 = np.full((8, 8), 9, dtype=int)
    g1[2:5, 1:4] = 0
    g1[3, 2] = 1
    g1[3, 3] = 5
    amap.observe_lattice(
        g1, ego_pos=(3, 2), prev_ego_pos=(2, 2), intended_vec=(1, 0), moved=True, transition_kb=kb
    )
    assert 0 in amap.traversable_features

    # Bump wall 4 moving up into (1, 2) twice -> feature 4 becomes impassable
    for _ in range(2):
        amap.observe_lattice(
            g0,
            ego_pos=(2, 2),
            prev_ego_pos=(2, 2),
            intended_vec=(-1, 0),
            moved=False,
            transition_kb=kb,
        )
    assert 4 in amap.impassable_features
    assert amap.allocentric_grid is not None
    assert amap.frontier_cells((2, 2))

    # DynamicEntityTracker preserves static item (feat=5 at (0, 0)) outside visible_bounds=(2, 4, 2, 4)
    tracker = DynamicEntityTracker(max_occlusion_ttl=4, max_static_occlusion_ttl=100)
    tracker.observe(
        {
            "shape": (8, 8),
            "entities": [
                {"feat": 5, "pos": (0, 0), "cells": [(0, 0)], "size": 1, "reachable": True}
            ],
            "visible_bounds": (0, 2, 0, 2),
        },
        ego_pos=(1.0, 1.0),
    )
    for step_idx in range(10):
        tracker.observe(
            {
                "shape": (8, 8),
                "entities": [],
                "visible_bounds": (3, 6, 3, 6),
            },
            ego_pos=(4.0, 4.0),
        )
    occ = tracker.occluded_entities()
    assert len(occ) == 1 and int(occ[0]["feat"]) == 5

    # Re-enter FOV where (0, 0) IS visible and item isn't there -> disconfirmed and dropped
    tracker.observe(
        {
            "shape": (8, 8),
            "entities": [],
            "visible_bounds": (0, 2, 0, 2),
        },
        ego_pos=(1.0, 1.0),
    )
    assert tracker.occluded_entities() == []


def test_wall_bump_with_moving_agent_does_not_misclassify_non_motion() -> None:
    """Autonomous entity drift while ego bumps a wall must not mark movement actions non-motion."""
    from hbllm.hcir.planning.dynamics_synergies import classify_unparameterized_non_motion

    non_motion: set[tuple[str | int, str]] = set()
    trials: dict[tuple[str | int, str], int] = {}
    classify_unparameterized_non_motion(
        prev_facts={"ego_r": 1, "ego_c": 1, "nbr_u": -1, "nbr_l": -1, "nbr_d": 0, "nbr_r": 0},
        action_id=1,
        b_key=(1, ""),
        pkey="",
        changed_count=2,  # autonomous patroller/blocker shifted elsewhere
        is_failure=False,
        is_success=False,
        moved_any=False,
        motion_vectors={},
        actuator_bounds={},
        zero_motion_trials=trials,
        non_motion_actions=non_motion,
    )
    assert (1, "") not in non_motion


def test_mission_grounding_rejects_absent_feature_and_preserves_preconditions_when_goal_unreachable() -> (
    None
):
    """Absent mission feature defaults do not poison entities; unreachable goals preserve tools/doors."""
    from hbllm.hcir.world.causal.theory import HCIRSymbolicWorldTheory
    from hbllm.hcir.world.grounding import CorticalGroundingBridge

    bridge = CorticalGroundingBridge()

    # Case A: MiniGrid LavaGap where color-code "green" (3) is absent from raw lattice
    lava_grid = np.array(
        [
            [56, 56, 56, 56, 56, 56],
            [56, 17, 0, 0, 0, 56],
            [56, 0, 67, 0, 0, 56],
            [56, 0, 67, 0, 0, 56],
            [56, 0, 67, 0, 70, 56],
            [56, 56, 56, 56, 56, 56],
        ]
    )
    theory_lava = HCIRSymbolicWorldTheory()
    priors_lava = bridge.ground_mission_instruction(
        "avoid the lava and get to the green goal square",
        theory=theory_lava,
        entities=[
            {"feat": 67, "size": 3, "reachable": True},
            {"feat": 70, "size": 1, "reachable": True},
        ],
        curr_grid=lava_grid,
    )
    assert priors_lava == {}

    # Case B: DoorKey cross-seed where theory already knows goal=69, but goal is behind door
    doorkey_grid = np.array(
        [
            [87, 87, 87, 87, 87, 87],
            [87, 52, 0, 90, 0, 87],
            [87, 0, 0, 87, 0, 87],
            [87, 0, 0, 87, 69, 87],
            [87, 87, 87, 87, 87, 87],
        ]
    )
    theory_dk = HCIRSymbolicWorldTheory()
    theory_dk.goal_features.add(69)
    priors_dk = bridge.ground_mission_instruction(
        "use the key to open the door and then get to the goal",
        theory=theory_dk,
        entities=[
            {"feat": 52, "size": 1, "reachable": True},
            {"feat": 90, "size": 1, "reachable": True},
            {"feat": 69, "size": 1, "reachable": False},
        ],
        curr_grid=doorkey_grid,
    )
    assert priors_dk.get(69, {}).get("goal", 0.0) >= 0.9
    assert "hazard" not in priors_dk.get(52, {})
    assert "hazard" not in priors_dk.get(90, {})

    # Case C: Explicit reachable goal instruction keeps both goal and complementary hazard priors
    lang_grid = np.array(
        [
            [5, 5, 5, 5, 5],
            [5, 8, 0, 2, 5],
            [5, 0, 1, 0, 5],
            [5, 5, 5, 5, 5],
        ]
    )
    theory_lang = HCIRSymbolicWorldTheory()
    priors_lang = bridge.ground_mission_instruction(
        "go to feature 8",
        theory=theory_lang,
        entities=[
            {"feat": 8, "size": 1, "reachable": True},
            {"feat": 2, "size": 1, "reachable": True},
        ],
        curr_grid=lang_grid,
    )
    assert priors_lang.get(8, {}).get("goal", 0.0) >= 0.9
    assert priors_lang.get(2, {}).get("hazard", 0.0) >= 0.7


def test_open_boundary_grid_does_not_invert_floor_into_barriers() -> None:
    """Open-boundary grids whose floor touches borders must not classify floor as enclosing walls."""
    from types import SimpleNamespace

    from benchmarks.suites.runner import _lift_benchmark_observation

    grid = np.array(
        [
            [21, 0, 0, 0, 0],
            [10, 0, 0, 0, 10],
            [10, 0, 0, 10, 0],
            [0, 0, 0, 0, 0],
            [0, 10, 0, 0, 61],
        ]
    )
    obs = SimpleNamespace(
        lattice=grid,
        available_actions=(1, 2, 3, 4),
        context_id="frozenlake_test",
        metadata={},
    )
    lifted = _lift_benchmark_observation(obs, {})
    pg = lifted.metadata["perceptual_graph"]
    assert pg["barriers"] == []
    assert pg["ego_locked"] is False
    assert "bg_feature" not in pg and "avatar_feature" not in pg
    goal_ents = [e for e in pg["entities"] if int(e["feat"]) == 61]
    assert len(goal_ents) == 1 and goal_ents[0]["reachable"] is True


def test_ego_identity_switch_recovers_true_displacement_without_corrupting_motion_vector() -> None:
    """When lifter switches mover identity from false singleton to true ego, calibration uses true prev pos."""
    from hbllm.hcir.planning.universal import UniversalSymbolicPlanner

    planner = UniversalSymbolicPlanner()
    prev_facts = {"ego_r": 7, "ego_c": 4, "nbr_u": 0, "nbr_d": 0, "nbr_l": 0, "nbr_r": 0}
    curr_facts = {"ego_r": 5, "ego_c": 3}
    prev_pg = {
        "mover_feat": 5,
        "ego_locked": False,
        "entities": [{"feat": 6, "pos": (6, 3), "count": 1}],
    }
    curr_pg = {
        "mover_feat": 6,
        "ego_locked": True,
        "entities": [],
    }
    planner._assimilate_empirical_dynamics(
        prev_facts=prev_facts,
        curr_facts=curr_facts,
        action_id=1,
        pkey="",
        changed_count=2,
        is_failure=False,
        is_success=False,
        prev_metadata={"perceptual_graph": prev_pg},
        curr_metadata={"perceptual_graph": curr_pg},
    )
    assert planner._motion_vectors[(1, "")] == (-1, 0)
    assert (1, "") not in planner._non_motion_actions


def test_safe_motor_babbling_steps_away_from_adjacent_unknown_entity_before_uncalibrated_probe() -> (
    None
):
    """When adjacent to an unverified entity and testing an uncalibrated action, step to open floor first."""
    from hbllm.hcir.planning.universal import SymbolicObservation, UniversalSymbolicPlanner

    planner = UniversalSymbolicPlanner()
    planner._motion_vectors = {(1, ""): (-1, 0), (2, ""): (1, 0)}
    barriers = [(0, c) for c in range(5)] + [(4, c) for c in range(5)] + [(r, 0) for r in range(5)]
    obs = SymbolicObservation(
        facts={"ego_r": 1, "ego_c": 1},
        available_actions=(1, 2, 3, 4),
        metadata={
            "perceptual_graph": {
                "shape": (5, 5),
                "ego": (1, 1),
                "barriers": barriers,
                "entities": [
                    {
                        "feat": 67,
                        "pos": (1, 2),
                        "cells": [(1, 2)],
                        "size": 1,
                        "count": 1,
                        "reachable": True,
                    }
                ],
            }
        },
    )
    res = planner._plan_frontier_discovery(obs, [(3, None), (4, None), (1, None), (2, None)])
    assert res is not None
    assert res.branch == "safe_calibration_move"
    assert res.steps[0].action_id == 2


def test_rank_pursuit_targets_prefers_compact_singleton_and_wall_embedded_gate_and_clears_after_unlock() -> (
    None
):
    """Compact singletons and wall-embedded gates outrank multi-cell hazards, and unlock clears probe locks."""
    from hbllm.hcir.planning.dynamics_synergies import invalidate_unlocked_obstacles

    entities = [
        {"feat": 9, "pos": (2, 1), "size": 1, "count": 3, "reachable": True, "geo_dist": 2},
        {"feat": 67, "pos": (2, 2), "size": 3, "count": 1, "reachable": True, "geo_dist": 2},
        {"feat": 6, "pos": (4, 4), "size": 1, "count": 1, "reachable": True, "geo_dist": 5},
        {"feat": 3, "pos": (2, 6), "size": 1, "count": 1, "reachable": True, "geo_dist": 4},
    ]
    cands, _ = rank_pursuit_targets(
        entities=entities,
        move_acts=[(1, None, (-1, 0))],
        non_motion=[],
        fatal_features=set(),
        fatal_shapes=set(),
        terminal_success_features=set(),
        terminal_success_shapes=set(),
        fatal_positions=set(),
        step_blocked_targets=set(),
        entity_probe_done=set(),
        probed_entity_actions={},
        separated_features=set(),
        coupled_features=set(),
        sep_count=1,
        param_key_fn=canonical_param_key,
        obstacles={(1, 6), (3, 6)},
    )
    ordered_feats = [int(ent["feat"]) for _, ent in cands]
    assert ordered_feats == [3, 6, 67, 9]

    gate_key = ((2, 6), 3)
    step_blocked = {gate_key}
    dir_blocked: set[tuple[tuple[int, int], int, tuple[int, int]]] = set()
    probed: dict[tuple[tuple[int, int], int], set[tuple[str | int, str]]] = {gate_key: {(7, "")}}
    probe_done = {gate_key}
    invalidate_unlocked_obstacles(
        curr_facts={"sep_count": 1},
        last_sep_count=1,
        non_ego_mutated=True,
        moved_grid=True,
        has_dynamic_entity=False,
        step_blocked_targets=step_blocked,
        dir_blocked_targets=dir_blocked,
        probed_entity_actions=probed,
        entity_probe_done=probe_done,
        on_unlock_fn=lambda: None,
    )
    assert gate_key not in step_blocked
    assert gate_key not in probe_done
    assert gate_key not in probed

    # When sep_count == 0 (open room), invalidate_unlocked_obstacles preserves already-probed entities
    open_key = ((7, 7), 8)
    step_blocked2 = {open_key}
    dir_blocked2: set[tuple[tuple[int, int], int, tuple[int, int]]] = set()
    probed2: dict[tuple[tuple[int, int], int], set[tuple[str | int, str]]] = {open_key: {(7, "")}}
    probe_done2 = {open_key}
    invalidate_unlocked_obstacles(
        curr_facts={"sep_count": 0},
        last_sep_count=0,
        non_ego_mutated=True,
        moved_grid=True,
        has_dynamic_entity=False,
        step_blocked_targets=step_blocked2,
        dir_blocked_targets=dir_blocked2,
        probed_entity_actions=probed2,
        entity_probe_done=probe_done2,
        on_unlock_fn=lambda: None,
    )
    assert open_key not in step_blocked2
    assert open_key in probe_done2
    assert open_key in probed2

    # Newly unlocked feature salience ranks newly reachable feat=7 ahead of closer stale feat=12
    cands_unlocked, _ = rank_pursuit_targets(
        entities=[
            {"feat": 12, "pos": (3, 3), "size": 1, "count": 1, "reachable": True, "geo_dist": 2},
            {"feat": 7, "pos": (8, 8), "size": 1, "count": 1, "reachable": True, "geo_dist": 9},
        ],
        move_acts=[(1, None, (-1, 0))],
        non_motion=[],
        fatal_features=set(),
        fatal_shapes=set(),
        terminal_success_features=set(),
        terminal_success_shapes=set(),
        fatal_positions=set(),
        step_blocked_targets=set(),
        entity_probe_done=set(),
        probed_entity_actions={},
        separated_features=set(),
        coupled_features=set(),
        sep_count=0,
        param_key_fn=canonical_param_key,
        newly_unlocked_features={7},
    )
    assert [int(ent["feat"]) for _, ent in cands_unlocked] == [7, 12]


def test_ssp_treats_other_entities_as_slip_risk_not_harmless_walls() -> None:
    """Under slip, SSP penalizes other_entities so paths avoid squeezing between unverified entities."""
    move_acts = [(0, None, (-1, 0)), (1, None, (1, 0)), (2, None, (0, -1)), (3, None, (0, 1))]
    rs_hops = plan_stochastic_shortest_path(
        start=(4, 2),
        target_cells={(0, 2)},
        shape=(5, 5),
        move_acts=move_acts,
        obstacles={(2, 4)},
        other_entities={(2, 1), (2, 3)},
        fatal_cells=set(),
        cell_risk_map={},
        motion_histograms={
            (0, ""): {(-1, 0): 7, (0, -1): 2, (0, 1): 1},
            (1, ""): {(1, 0): 7, (0, -1): 2, (0, 1): 1},
            (2, ""): {(0, -1): 7, (-1, 0): 2, (1, 0): 1},
            (3, ""): {(0, 1): 7, (-1, 0): 2, (1, 0): 1},
        },
        global_slip_rate=0.30,
        first_step_blocked_fn=lambda _a, _p: False,
        param_key_fn=canonical_param_key,
        adj_only=False,
        step_stride=1,
        use_native=True,
    )
    assert rs_hops is not None
    assert int(rs_hops[0][0]) == 2  # Left safe detour away from (2, 1)/(2, 3) squeeze!


def test_segmenter_and_feature_extractor_auto_infer_nonzero_interior_field() -> None:
    """Layer-0 segmentation & feature context auto-infer nonzero interior field without caller bg_feature."""
    from hbllm.hcir.grounding.concepts.relational_graph_matcher import RelationalGraphMatcher
    from hbllm.hcir.grounding.contracts.enums import ModalitySource, TrafficClass
    from hbllm.hcir.grounding.contracts.observation import ObservationEnvelope
    from hbllm.hcir.grounding.features.feature_extractor import _extract_grid_context
    from hbllm.hcir.world.inferotemporal_segmentation import InferotemporalSegmentationEngine

    # Small 6x6 walled grid: border wall=0 (20 cells > 14 floor cells=6), plus entities 3 and 7
    grid = np.full((6, 6), 6, dtype=np.int32)
    grid[0, :] = 0
    grid[-1, :] = 0
    grid[:, 0] = 0
    grid[:, -1] = 0
    grid[2, 2] = 3
    grid[3, 3] = 7

    tokens = InferotemporalSegmentationEngine.segment_objects(grid)
    feats = {t.feature_id for t in tokens}
    assert 6 not in feats
    assert {3, 7}.issubset(feats)

    tokens_filtered = InferotemporalSegmentationEngine.segment_objects(
        grid, exclude_features={0, 7}
    )
    assert [t.feature_id for t in tokens_filtered] == [3]

    scene_graph = RelationalGraphMatcher.build_scene_graph(grid)
    assert 6 not in {node.feature_id for node in scene_graph.nodes.values()}

    env = ObservationEnvelope(
        observation_id="obs_field_test",
        source_modality=ModalitySource.VISION,
        source_channel_id="test",
        traffic_class=TrafficClass.CLASS_HIGH_FREQ,
        sequence_number=0,
        wall_timestamp=1.0,
        monotonic_timestamp=1.0,
        payload_ref="hcir://test/grid",
        clock_domain="test",
        metadata={"grid": grid},
    )
    _, inferred_field, counts = _extract_grid_context(env)
    assert inferred_field == 6
    assert counts[0] == 20 and counts[6] == 14


def test_bayesian_lethal_prior_monotonicity_and_slip_recalibration() -> None:
    """Verify unobserved Dirichlet lethal prior exceeds safely probed risk and duplicate vectors recalibrate."""
    from hbllm.hcir.planning.universal import SymbolicObservation

    engine = AutonomousEpistemicEngine()
    planner = engine.planner

    # Feature 99 has 0 observations (unobserved Dirichlet prior = 0.05/1.1)
    p_unobserved = planner.feature_lethal_prob(99)
    # Feature 9 has 1 safe traversal observation -> risk drops strictly below unobserved prior
    planner.transition_kb.record_outcome(9, TransitionOutcome.TRAVERSED, weight=1.0)
    p_safe = planner.feature_lethal_prob(9)
    assert p_unobserved > 0.04
    assert p_safe < p_unobserved

    # Simulate duplicate calibrated motion vectors on two distinct actions from an initial slip
    planner._motion_vectors[(1, "")] = (-1, 0)
    planner._motion_vectors[(3, "")] = (-1, 0)
    planner._motion_histograms[(1, "")] = {(-1, 0): 2}
    planner._motion_histograms[(3, "")] = {(-1, 0): 1}

    obs = SymbolicObservation(
        facts={"ego_r": 4, "ego_c": 4, "sep_count": 0},
        available_actions=(1, 3),
        metadata={
            "perceptual_graph": {
                "ego": (4, 4),
                "shape": (8, 8),
                "barriers": [],
                "entities": [
                    {
                        "feat": 8,
                        "pos": (7, 7),
                        "size": 1,
                        "count": 1,
                        "reachable": True,
                        "geo_dist": 6,
                    }
                ],
            }
        },
    )
    plan_exec = planner.plan(obs, execute_in_vm=False)
    assert plan_exec is not None
    assert plan_exec.branch == "slip_recalibration"
    assert plan_exec.steps[0].action_id == 3


def test_ssp_start_state_not_poisoned_rust_python_parity() -> None:
    """`val[start_sq]` converges during SSP VI so start-adjacent neighbors are not poisoned."""
    h, w = 4, 5
    obstacles = [False] * (h * w)
    obstacles[1 * w + 1] = True
    obstacles[1 * w + 2] = True
    lethal_costs = [0.0] * (h * w)
    lethal_costs[2 * w + 2] = 5000.0
    lethal_costs[3 * w + 2] = 5000.0
    kernels = [
        [(-1, 0, 0.7), (0, -1, 0.15), (0, 1, 0.15)],
        [(1, 0, 0.7), (0, -1, 0.15), (0, 1, 0.15)],
        [(0, -1, 0.7), (-1, 0, 0.15), (1, 0, 0.15)],
        [(0, 1, 0.7), (-1, 0, 0.15), (1, 0, 0.15)],
    ]
    py_path = solve_stochastic_shortest_path_py(
        h, w, 2, 1, [(0, 4)], obstacles, lethal_costs, kernels, [False] * 4, False, 1, 128, 64
    )
    move_acts = [(0, None, (-1, 0)), (1, None, (1, 0)), (2, None, (0, -1)), (3, None, (0, 1))]
    rs_hops = plan_stochastic_shortest_path(
        start=(2, 1),
        target_cells={(0, 4)},
        shape=(h, w),
        move_acts=move_acts,
        obstacles={(1, 1), (1, 2)},
        other_entities=set(),
        fatal_cells={(2, 2), (3, 2)},
        cell_risk_map={(2, 2): 5000.0, (3, 2): 5000.0},
        motion_histograms={
            (0, ""): {(-1, 0): 7, (0, -1): 2, (0, 1): 1},
            (1, ""): {(1, 0): 7, (0, -1): 2, (0, 1): 1},
            (2, ""): {(0, -1): 7, (-1, 0): 2, (1, 0): 1},
            (3, ""): {(0, 1): 7, (-1, 0): 2, (1, 0): 1},
        },
        global_slip_rate=0.30,
        first_step_blocked_fn=lambda _a, _p: False,
        param_key_fn=canonical_param_key,
        adj_only=False,
        step_stride=1,
        use_native=True,
    )
    assert py_path is not None and rs_hops is not None
    assert py_path[0] == 2
    assert [int(h[0]) for h in rs_hops] == py_path


def test_build_empirical_action_kernels_dirichlet_smoothing() -> None:
    """Dirichlet smoothing preserves unobserved orthogonal slip probability when slip > 0.03."""
    from collections.abc import Mapping

    from hbllm.hcir.planning.stochastic_alu import build_empirical_action_kernels

    move_acts = [(1, None, (-1, 0))]
    hist: dict[tuple[str | int, str], Mapping[tuple[int, int], int]] = {
        (1, ""): {(-1, 0): 5, (0, 1): 1}
    }
    smoothed = build_empirical_action_kernels(
        move_acts, hist, global_slip_rate=0.25, param_key_fn=canonical_param_key
    )
    dist = {(dr, dc): p for dr, dc, p in smoothed[0]}
    assert abs(sum(dist.values()) - 1.0) < 1e-9
    assert dist[(0, -1)] > 0.01

    det = build_empirical_action_kernels(
        move_acts, hist, global_slip_rate=0.0, param_key_fn=canonical_param_key
    )
    det_dist = {(dr, dc): p for dr, dc, p in det[0]}
    assert (0, -1) not in det_dist


def test_slip_probe_and_dead_end_attribution_guards() -> None:
    """Slips do not false-probe intended targets or false-block on a single no-op."""
    from collections.abc import Mapping

    from hbllm.hcir.planning.dynamics_synergies import update_entity_probe_state
    from hbllm.hcir.planning.universal import ExperienceRecord, UniversalSymbolicPlanner

    probed_ent: dict[tuple[tuple[int, int], int], set[tuple[str | int, str]]] = {}
    dir_blk: set[tuple[tuple[int, int], int, tuple[int, int]]] = set()
    step_blk: set[tuple[tuple[int, int], int]] = set()
    p_entities: list[Mapping[str, Any]] = [{"feat": 9, "pos": (3, 4), "reachable": True}]

    # Slipped right (0, 1) when intending up (-1, 0): must NOT probe (3, 4)
    update_entity_probe_state(
        p_entities=p_entities,
        p_er=4,
        p_ec=4,
        b_key=(1, ""),
        moved_grid=True,
        non_ego_mutated=False,
        motion_vectors={(1, ""): (-1, 0)},
        dir_blocked_targets=dir_blk,
        step_blocked_targets=step_blk,
        probed_entity_actions=probed_ent,
        probed_feature_actions={},
        entity_probe_done=set(),
        separated_features=set(),
        dr_obs=0,
        dc_obs=1,
        slip_rate=0.25,
        noop_attempts=1,
    )
    assert ((3, 4), 9) not in probed_ent

    # Single no-op under slip must NOT mark dir_blocked or probed
    update_entity_probe_state(
        p_entities=p_entities,
        p_er=4,
        p_ec=4,
        b_key=(1, ""),
        moved_grid=False,
        non_ego_mutated=False,
        motion_vectors={(1, ""): (-1, 0)},
        dir_blocked_targets=dir_blk,
        step_blocked_targets=step_blk,
        probed_entity_actions=probed_ent,
        probed_feature_actions={},
        entity_probe_done=set(),
        separated_features=set(),
        dr_obs=0,
        dc_obs=0,
        slip_rate=0.25,
        noop_attempts=1,
    )
    assert not dir_blk and ((3, 4), 9) not in probed_ent

    # Three repeated no-ops DO confirm directional block
    update_entity_probe_state(
        p_entities=p_entities,
        p_er=4,
        p_ec=4,
        b_key=(1, ""),
        moved_grid=False,
        non_ego_mutated=False,
        motion_vectors={(1, ""): (-1, 0)},
        dir_blocked_targets=dir_blk,
        step_blocked_targets=step_blk,
        probed_entity_actions=probed_ent,
        probed_feature_actions={},
        entity_probe_done=set(),
        separated_features=set(),
        dr_obs=0,
        dc_obs=0,
        slip_rate=0.25,
        noop_attempts=3,
    )
    assert ((3, 4), 9, (-1, 0)) in dir_blk

    planner = UniversalSymbolicPlanner()
    planner._motion_vectors[(1, "")] = (-1, 0)
    planner._motion_histograms[(1, "")] = {(-1, 0): 7, (0, 1): 3}
    sig = b"s0"
    planner.experience_ledger[(sig, 1, "")] = ExperienceRecord(noop_count=1)
    assert not planner.is_dead_end(sig, 1, None)
    planner.experience_ledger[(sig, 1, "")].noop_count = 3
    assert planner.is_dead_end(sig, 1, None)


def test_calibrate_grid_displacement_bipartite_tie_break() -> None:
    """Tied empirical slip counts prefer unclaimed directions over claiming another action's mode."""
    from hbllm.hcir.planning.dynamics_synergies import calibrate_grid_displacement

    motion_vectors: dict[tuple[str | int, str], tuple[int, int]] = {(2, ""): (1, 0)}
    histograms: dict[tuple[str | int, str], dict[tuple[int, int], int]] = {
        (2, ""): {(1, 0): 8},
        (3, ""): {(1, 0): 1},
    }
    non_motion: set[tuple[str | int, str]] = set()
    moved, dr, dc = calibrate_grid_displacement(
        prev_facts={"ego_r": 4, "ego_c": 4},
        curr_facts={"ego_r": 4, "ego_c": 3},
        b_key=(3, ""),
        pkey="",
        is_failure=False,
        is_success=False,
        motion_vectors=motion_vectors,
        non_motion_actions=non_motion,
        motion_histograms=histograms,
    )
    assert moved and (dr, dc) == (0, -1)
    assert motion_vectors[(2, "")] == (1, 0)
    assert motion_vectors[(3, "")] == (0, -1)


def test_engine_active_plan_queue_retained_when_expected_effects_match() -> None:
    """Surprise from derived facts must not clear `active_plan_queue` if `expected_effects` match."""
    from collections import deque

    from hbllm.hcir.bytecode import InstructionStream
    from hbllm.hcir.planning.universal import PlannedExecution, PlannedStep, SymbolicObservation

    engine = AutonomousEpistemicEngine(enable_logging=False)
    step1 = PlannedStep(
        action_id=4, params=None, rule_id="pursuit_hop", expected_effects={"ego_r": 2, "ego_c": 3}
    )
    step2 = PlannedStep(
        action_id=2, params=None, rule_id="pursuit_hop", expected_effects={"ego_r": 3, "ego_c": 3}
    )
    engine.prev_facts = {"ego_r": 2, "ego_c": 2, "nbr_r": 0}
    engine.last_action_id = 4
    engine.last_execution = PlannedExecution(
        steps=[step1, step2],
        goal_id="g",
        instruction_stream=InstructionStream(instructions=[]),
        branch="topological_pursuit",
        confidence=0.95,
    )
    engine.planner.active_plan_queue = deque([step2])

    # Derived sensor fact shifts sharply, but expected_effects (ego_r=2, ego_c=3) match -> keep queue
    engine.assimilate_feedback(
        SymbolicObservation(
            facts={"ego_r": 2, "ego_c": 3, "nbr_r": 9, "extra_a": 1, "extra_b": 2},
            available_actions=(1, 2, 3, 4),
        )
    )
    assert len(engine.planner.active_plan_queue) == 1

    # Actual mismatch on expected_effects (ego_c stays 3 instead of 4) -> clear queue
    step_bad = PlannedStep(
        action_id=4, params=None, rule_id="pursuit_hop", expected_effects={"ego_r": 2, "ego_c": 4}
    )
    engine.prev_facts = {"ego_r": 2, "ego_c": 3}
    engine.last_action_id = 4
    engine.last_execution = PlannedExecution(
        steps=[step_bad, step2],
        goal_id="g",
        instruction_stream=InstructionStream(instructions=[]),
        branch="topological_pursuit",
        confidence=0.95,
    )
    engine.assimilate_feedback(
        SymbolicObservation(
            facts={"ego_r": 2, "ego_c": 3, "nbr_r": 9, "extra_a": 1, "extra_b": 2},
            available_actions=(1, 2, 3, 4),
        )
    )
    assert len(engine.planner.active_plan_queue) == 0


def test_uncalibrated_wall_bump_does_not_probe_adjacent_entity() -> None:
    """Uncalibrated actions not yet in `non_motion_actions` must not mark entities as probed."""
    from collections.abc import Mapping

    from hbllm.hcir.planning.dynamics_synergies import update_entity_probe_state

    probed_ent: dict[tuple[tuple[int, int], int], set[tuple[str | int, str]]] = {}
    p_entities: list[Mapping[str, Any]] = [{"feat": 2, "pos": (1, 2), "reachable": True}]
    non_motion: set[tuple[str | int, str]] = {(7, "")}

    # Action 1 is uncalibrated (neither in motion_vectors nor in non_motion_actions) -> must NOT probe
    update_entity_probe_state(
        p_entities=p_entities,
        p_er=1,
        p_ec=3,
        b_key=(1, ""),
        moved_grid=False,
        non_ego_mutated=False,
        motion_vectors={},
        dir_blocked_targets=set(),
        step_blocked_targets=set(),
        probed_entity_actions=probed_ent,
        probed_feature_actions={},
        entity_probe_done=set(),
        separated_features=set(),
        non_motion_actions=non_motion,
    )
    assert ((1, 2), 2) not in probed_ent

    # True non-motion interact action (7, "") DOES record adjacent probe
    update_entity_probe_state(
        p_entities=p_entities,
        p_er=1,
        p_ec=3,
        b_key=(7, ""),
        moved_grid=False,
        non_ego_mutated=False,
        motion_vectors={},
        dir_blocked_targets=set(),
        step_blocked_targets=set(),
        probed_entity_actions=probed_ent,
        probed_feature_actions={},
        entity_probe_done=set(),
        separated_features=set(),
        non_motion_actions=non_motion,
    )
    assert (7, "") in probed_ent[((1, 2), 2)]


def test_safe_calibration_multistep_escape_around_hazard_strip() -> None:
    """Escape BFS walks along a multi-cell caution strip to calibrate untried actions safely."""
    from hbllm.hcir.planning.universal import SymbolicObservation, UniversalSymbolicPlanner

    planner = UniversalSymbolicPlanner()
    planner._motion_vectors[(1, "")] = (-1, 0)
    planner._motion_vectors[(2, "")] = (1, 0)
    obs = SymbolicObservation(
        facts={"ego_r": 1, "ego_c": 1, "sep_count": 0},
        available_actions=(1, 2, 4),
        metadata={
            "perceptual_graph": {
                "ego": (1, 1),
                "shape": (5, 5),
                "barriers": [(0, 1)],
                "entities": [
                    {
                        "feat": 9,
                        "pos": (1, 2),
                        "size": 3,
                        "count": 1,
                        "reachable": True,
                        "cells": [(1, 2), (2, 2), (3, 2)],
                    }
                ],
            }
        },
    )
    plan_exec = planner.plan(obs, execute_in_vm=False)
    assert plan_exec is not None
    assert plan_exec.branch == "safe_calibration_move"
    assert plan_exec.steps[0].action_id == 2


def test_kinematic_detour_continuous_subcell_and_occluded_permanence() -> None:
    """Continuous detour converges within < 0.6 goal radius and retains occluded targets."""

    from hbllm.hcir.planning.universal import SymbolicObservation, UniversalSymbolicPlanner

    planner = UniversalSymbolicPlanner()
    planner._metric_vectors = {
        (1, ""): (0.0, 0.5),
        (2, ""): (0.0, -0.5),
        (3, ""): (-0.5, 0.0),
        (4, ""): (0.5, 0.0),
    }

    # Initial frame sees singleton goal at grid (1, 8) -> continuous (8.5, 8.5)
    pg_visible = {
        "ego": (2, 8),
        "shape": (10, 10),
        "barriers": [],
        "continuous": True,
        "entities": [
            {"feat": 8, "pos": (1, 8), "size": 1, "count": 1, "reachable": True, "geo_dist": 1}
        ],
    }
    obs1 = SymbolicObservation(
        facts={"agent_x": 8.2, "agent_y": 7.8, "ego_r": 2, "ego_c": 8},
        available_actions=(1, 2, 3, 4),
        metadata={"perceptual_graph": pg_visible},
    )
    plan1 = planner.plan(obs1, execute_in_vm=False)
    assert plan1 is not None and plan1.branch == "kinematic_detour_plan"
    cx, cy = 8.2, 7.8
    for st in plan1.steps:
        dx, dy = planner._metric_vectors[(st.action_id, "")]
        cx, cy = round(cx + dx, 2), round(cy + dy, 2)
    assert ((cx - 8.5) ** 2 + (cy - 8.5) ** 2) ** 0.5 < 0.6

    # Next frame: ego enters (1, 8) -> rasterized avatar occludes goal in pg["entities"]
    pg_occluded: dict[str, Any] = {
        "ego": (1, 8),
        "shape": (10, 10),
        "barriers": [],
        "continuous": True,
        "entities": [],
    }
    planner._entity_tracker.observe(pg_occluded, ego_pos=(1.0, 8.0))
    assert len(planner._entity_tracker.occluded_entities()) == 1
    obs2 = SymbolicObservation(
        facts={"agent_x": 8.0, "agent_y": 8.5, "ego_r": 1, "ego_c": 8},
        available_actions=(1, 2, 3, 4),
        metadata={"perceptual_graph": pg_occluded},
    )
    plan2 = planner.plan(obs2, execute_in_vm=False)
    assert plan2 is not None and plan2.branch == "kinematic_detour_plan"
    assert plan2.steps[0].action_id == 4


def test_repeatable_entity_pursuit_and_empirical_cell_blocks() -> None:
    """Repeatable state transformers re-enter pursuit (<4 visits) and non-entity bumps record blocked cells."""
    from collections.abc import Mapping

    from hbllm.hcir.planning.affordance_map import CoreSpatialAffordanceMap
    from hbllm.hcir.planning.dynamics_synergies import update_entity_probe_state
    from hbllm.hcir.planning.synergies import rank_pursuit_targets

    amap = CoreSpatialAffordanceMap()
    # Non-entity cell bump records coordinate in amap.blocked_cells
    p_ent0: list[Mapping[str, Any]] = [
        {"feat": 7, "pos": (2, 2), "cells": [(2, 2)], "reachable": True}
    ]
    update_entity_probe_state(
        p_entities=p_ent0,
        p_er=1,
        p_ec=1,
        b_key=(1, ""),
        moved_grid=False,
        non_ego_mutated=False,
        motion_vectors={(1, ""): (-1, 0)},
        dir_blocked_targets=set(),
        step_blocked_targets=set(),
        probed_entity_actions={},
        probed_feature_actions={},
        entity_probe_done=set(),
        separated_features=set(),
        slip_rate=0.0,
        noop_attempts=1,
        blocked_cells=amap.blocked_cells,
    )
    assert (0, 1) in amap.blocked_cells

    # Productive step onto surviving entity (2, 2) marks it repeatable (visit=1)
    probed: dict[tuple[tuple[int, int], int], set[tuple[str | int, str]]] = {}
    ents: list[Mapping[str, Any]] = [
        {
            "feat": 7,
            "pos": (2, 2),
            "cells": [(2, 2)],
            "size": 1,
            "count": 1,
            "reachable": True,
            "geo_dist": 1,
        }
    ]
    update_entity_probe_state(
        p_entities=ents,
        p_er=1,
        p_ec=2,
        b_key=(2, ""),
        moved_grid=True,
        non_ego_mutated=False,
        motion_vectors={(2, ""): (1, 0)},
        dir_blocked_targets=set(),
        step_blocked_targets=set(),
        probed_entity_actions=probed,
        probed_feature_actions={},
        entity_probe_done=set(),
        separated_features=set(),
        dr_obs=1,
        dc_obs=0,
        c_entities=ents,
        c_er=2,
        c_ec=2,
        state_mutated=True,
        repeatable_visits=amap.repeatable_entity_visits,
    )
    assert amap.repeatable_entity_visits.get(((2, 2), 7)) == 1

    # While away from (2, 2) and visits < 4, target stays rankable despite already_stepped=True
    cands_away, _ = rank_pursuit_targets(
        entities=ents,
        move_acts=[(2, None, (1, 0))],
        non_motion=[],
        fatal_features=set(),
        fatal_shapes=set(),
        terminal_success_features=set(),
        terminal_success_shapes=set(),
        fatal_positions=set(),
        step_blocked_targets=set(),
        entity_probe_done=set(),
        probed_entity_actions=probed,
        separated_features=set(),
        coupled_features=set(),
        sep_count=0,
        param_key_fn=lambda _: "",
        ego_pos=(1, 2),
        repeatable_visits=amap.repeatable_entity_visits,
    )
    assert len(cands_away) == 1

    # When standing ON (2, 2) or once visits reach 4, target is skipped
    cands_on, _ = rank_pursuit_targets(
        entities=ents,
        move_acts=[(2, None, (1, 0))],
        non_motion=[],
        fatal_features=set(),
        fatal_shapes=set(),
        terminal_success_features=set(),
        terminal_success_shapes=set(),
        fatal_positions=set(),
        step_blocked_targets=set(),
        entity_probe_done=set(),
        probed_entity_actions=probed,
        separated_features=set(),
        coupled_features=set(),
        sep_count=0,
        param_key_fn=lambda _: "",
        ego_pos=(2, 2),
        repeatable_visits=amap.repeatable_entity_visits,
    )
    assert len(cands_on) == 0

    amap.repeatable_entity_visits[((2, 2), 7)] = 4
    cands_capped, _ = rank_pursuit_targets(
        entities=ents,
        move_acts=[(2, None, (1, 0))],
        non_motion=[],
        fatal_features=set(),
        fatal_shapes=set(),
        terminal_success_features=set(),
        terminal_success_shapes=set(),
        fatal_positions=set(),
        step_blocked_targets=set(),
        entity_probe_done=set(),
        probed_entity_actions=probed,
        separated_features=set(),
        coupled_features=set(),
        sep_count=0,
        param_key_fn=lambda _: "",
        ego_pos=(1, 2),
        repeatable_visits=amap.repeatable_entity_visits,
    )
    assert len(cands_capped) == 0


def test_param_diversity_schema_shift_and_non_motion_undo() -> None:
    """ParamDiversityAndUndoTracker preserves motion vectors, resets inert coords on schema shift, and separates single-action grids."""
    from hbllm.hcir.planning.dynamics_synergies import ParamDiversityAndUndoTracker

    tracker = ParamDiversityAndUndoTracker()
    mv: dict[tuple[str | int, str], tuple[int, int]] = {(3, ""): (0, -1), (4, ""): (0, 1)}
    hist: dict[tuple[str | int, str], dict[tuple[int, int], int]] = {}
    lifted = {"group_a": [5, 0]}

    # 1. Seed schema first, then record inert action so inert_vecs[6] populates
    tracker.observe_transition(
        action_id=6,
        params={"x": 5, "y": 5},
        pkey='{"x":5,"y":5}',
        curr_sig=b"init",
        curr_facts={"state_vars": {"tool": 0}},
        changed_count=1,
        is_failure=False,
        is_success=False,
        is_motion=False,
        episode_trajectory=[],
        motion_vectors=mv,
        motion_histograms=hist,
        lifted_class_stats=lifted,
    )
    tracker.observe_transition(
        action_id=6,
        params={"x": 10, "y": 10},
        pkey='{"x":10,"y":10}',
        curr_sig=b"s0",
        curr_facts={"state_vars": {"tool": 0}},
        changed_count=0,
        is_failure=False,
        is_success=False,
        is_motion=False,
        episode_trajectory=[],
        motion_vectors=mv,
        motion_histograms=hist,
        lifted_class_stats=lifted,
    )
    assert (
        tracker.score_param_diversity(6, {"x": 10, "y": 10}, multi_actions=False, global_attempts=0)
        >= 0.20
    )
    assert (
        tracker.score_param_diversity(6, {"x": 10, "y": 10}, multi_actions=False, global_attempts=1)
        <= -0.5
    )
    assert (
        tracker.score_param_diversity(6, {"x": 30, "y": 30}, multi_actions=False, global_attempts=1)
        == 0.0
    )

    # 2. Multi-action: inert proximity penalized, novel coords rewarded
    assert tracker.score_param_diversity(6, {"x": 10, "y": 10}, multi_actions=True) <= -1.9
    assert tracker.score_param_diversity(6, {"x": 45, "y": 45}, multi_actions=True) > 0.2

    # 3. state_vars schema shift invalidates inert_vecs & lifted_class_stats
    assert tracker.inert_vecs.get(6)
    lifted["group_b"] = [1, 0]
    tracker.observe_transition(
        action_id=6,
        params={"x": 25, "y": 25},
        pkey='{"x":25,"y":25}',
        curr_sig=b"s1",
        curr_facts={"state_vars": {"tool": 1, "brush": 2}},
        changed_count=1,
        is_failure=False,
        is_success=False,
        is_motion=False,
        episode_trajectory=[],
        motion_vectors=mv,
        motion_histograms=hist,
        lifted_class_stats=lifted,
    )
    assert not tracker.inert_vecs.get(6)
    assert lifted == {}

    # 4. Calibrated motion actions never trigger empirical undo eviction
    traj_rev = [(b"a", 3, "", b"b")]
    tracker.observe_transition(
        action_id=4,
        params=None,
        pkey="",
        curr_sig=b"a",
        curr_facts={"state_vars": {"tool": 1, "brush": 2}},
        changed_count=1,
        is_failure=False,
        is_success=False,
        is_motion=True,
        episode_trajectory=traj_rev,
        motion_vectors=mv,
        motion_histograms=hist,
    )
    assert not tracker.is_empirical_undo((4, ""))
    assert (4, "") in mv

    # Backoff helpers enforce bounded retries when no goal distance gain occurs
    assert [tracker.allow_sym_call(5.0) for _ in range(6)] == [True, True, True, True, False, False]
    assert [tracker.allow_subgoal_step("sg0", b"s1", 5.0) for _ in range(3)] == [True, False, False]
    assert tracker.allow_cf_call(5.0) is True


def test_synthesize_entity_point_bindings_and_milestone_tracker() -> None:
    """Entity centroid synthesis scales proportions cleanly; MilestonePrefixTracker baselines first transition."""
    from hbllm.hcir.planning.dynamics_synergies import (
        MilestonePrefixTracker,
        synthesize_entity_point_bindings,
    )

    cands: list[tuple[str | int, dict[str, Any] | None]] = [(6, {"x": 8, "y": 8}), (1, None)]
    pg = {
        "shape": (32, 32),
        "entities": [
            {"feat": 9, "pos": (15, 7), "count": 1, "size": 1},
            {"feat": 5, "pos": (3, 15), "count": 2, "size": 2},
        ],
    }
    augmented = synthesize_entity_point_bindings(
        cands,
        pg,
        {"shape": "64x64"},
        canonical_param_key,
        max_added=8,
    )
    pts = [(p["x"], p["y"]) for aid, p in augmented if aid == 6 and isinstance(p, dict)]
    assert (8, 8) in pts
    assert (15, 31) in pts
    assert (31, 7) in pts

    mpt = MilestonePrefixTracker(max_replays_per_digest=2)
    mpt.observe_progress(
        prev_facts={"td": 1},
        curr_facts={"td": 1},
        g_dist=3.0,
        is_failure=False,
        is_success=False,
        episode_trajectory=[],
        motion_vectors={},
    )
    assert mpt.baseline_score is not None
    # Non-improving first observation after seeding baseline must not store a best prefix for replay
    mpt.observe_progress(
        prev_facts={"td": 1},
        curr_facts={"td": 1},
        g_dist=3.0,
        is_failure=True,
        is_success=False,
        episode_trajectory=[(1, "")],
        motion_vectors={},
    )
    assert mpt.pop_replay_actions({}) == []


def test_global_dynamics_cooldown_and_oscillation_guard() -> None:
    """GlobalSetDynamicsModel cycles trigger cooldown; detect_oscillating_partial_step catches counter-motion cycles."""
    from types import SimpleNamespace

    from hbllm.hcir.planning.global_dynamics import GlobalSetDynamicsModel
    from hbllm.hcir.planning.synergies import detect_oscillating_partial_step

    gd = GlobalSetDynamicsModel()
    pg_a = {
        "shape": (8, 8),
        "ego": None,
        "barriers": (),
        "entities": [{"feat": 5, "pos": (2, 2), "cells": [(2, 2)], "count": 1, "size": 1}],
    }
    pg_b = {
        "shape": (8, 8),
        "ego": None,
        "barriers": (),
        "entities": [{"feat": 5, "pos": (2, 3), "cells": [(2, 3)], "count": 1, "size": 1}],
    }
    for _ in range(2):
        gd.observe_transition(pg_a, 1, pg_b)
        gd.observe_transition(pg_b, 2, pg_a)
    plan = gd.plan_non_ego_action(
        pg=pg_a,
        avail_ids=[1, 2],
        is_blocked_fn=lambda _: False,
        goal_target_positions=None,
        recent_actions=[1, 2, 1, 2],
        use_native=False,
    )
    # 2-cycle suppression activates cooldown cleanly
    assert plan is None
    assert gd._cycle_cooldown == 4

    s0, s1 = b"s0", b"s1"
    osc = detect_oscillating_partial_step(
        transition_graph={s0: {(4, ""): SimpleNamespace(next_sig=s1, changed_count=1)}},
        episode_trajectory=[
            (s0, 3, "", s1, 0, False, {"ego_r": 2, "ego_c": 2}),
            (s1, 4, "", s0, 0, False, {"ego_r": 2, "ego_c": 3}),
            (s0, 3, "", s1, 0, False, {"ego_r": 2, "ego_c": 2}),
        ],
        state_visit_counts={s0: 1, s1: 2},
        start_sig=s0,
        action_id=4,
        param_key="",
        reaches_top_goal=False,
        motion_vectors={(3, ""): (0, -1), (4, ""): (0, 1)},
    )
    assert osc is True


def test_zero_motion_fluke_rejection_and_adjacent_mutation_classification() -> None:
    """Fluke shifts from in-place actions never steal motion vectors, and in-place mutations classify near tiles."""
    from hbllm.hcir.planning.dynamics_synergies import (
        calibrate_grid_displacement,
        classify_unparameterized_non_motion,
        should_defer_revert_calibration,
    )

    mvecs: dict[tuple[str | int, str], tuple[int, int]] = {}
    hists: dict[tuple[str | int, str], dict[tuple[int, int], int]] = {
        (3, ""): {(-1, -1): 1, (0, -1): 1},
    }
    z_trials: dict[tuple[str | int, str], int] = {(5, ""): 3}
    nm: set[tuple[str | int, str]] = set()

    # Fluke 1-shot shift on action 5 with z_trials >= 2 must NOT claim (0, -1) over action 3
    calibrate_grid_displacement(
        prev_facts={"ego_r": 4, "ego_c": 4},
        curr_facts={"ego_r": 4, "ego_c": 3},
        b_key=(5, ""),
        pkey="",
        is_failure=False,
        is_success=False,
        motion_vectors=mvecs,
        non_motion_actions=nm,
        motion_histograms=hists,
        zero_motion_trials=z_trials,
    )
    assert mvecs.get((3, "")) == (0, -1)
    assert (5, "") not in mvecs

    # In-place mutation (changed_count > 0) classifies cleanly even adjacent to non-zero neighbor tile
    z_adj: dict[tuple[str | int, str], int] = {}
    nm_adj: set[tuple[str | int, str]] = set()
    for _ in range(2):
        classify_unparameterized_non_motion(
            prev_facts={"nbr_u": 0, "nbr_d": 6, "nbr_l": 6, "nbr_r": 0},
            action_id=4,
            b_key=(4, ""),
            pkey="",
            changed_count=12,
            is_failure=False,
            is_success=False,
            moved_any=False,
            motion_vectors=mvecs,
            actuator_bounds={},
            zero_motion_trials=z_adj,
            non_motion_actions=nm_adj,
            ego_locked=True,
        )
    assert (4, "") in nm_adj

    # Opposite motion (action 1 -> (-1, 0) reversing action 2 -> (1, 0)) is NOT deferred when unclaimed
    assert not should_defer_revert_calibration(
        pkey="",
        curr_sig=b"s0",
        b_key=(1, ""),
        p_er=2,
        p_ec=2,
        c_er=1,
        c_ec=2,
        motion_vectors={(2, ""): (1, 0)},
        episode_trajectory=[(b"s0", 2, "", b"s1")],
    )
    # Undo key reverting (4 -> (0, 1)) while (3 -> (0, -1)) already owns (0, -1) IS deferred
    assert should_defer_revert_calibration(
        pkey="",
        curr_sig=b"s0",
        b_key=(7, ""),
        p_er=2,
        p_ec=3,
        c_er=2,
        c_ec=2,
        motion_vectors={(3, ""): (0, -1), (4, ""): (0, 1)},
        episode_trajectory=[(b"s0", 4, "", b"s1")],
    )


def test_cf_loop_subgoal_push_cluster_saturation_and_side_effect_accuracy() -> None:
    """CF loop guard, subgoal push limit, cluster saturation, and unexpected side-effect accuracy."""
    from hbllm.hcir.planning.abstract_transform_planner import AbstractTransformPlanner
    from hbllm.hcir.planning.dynamics_synergies import ParamDiversityAndUndoTracker

    tracker = ParamDiversityAndUndoTracker()
    tracker.observe_transition(
        action_id=6,
        params={"x": 18, "y": 58},
        pkey='{"x":18,"y":58}',
        curr_sig=b"a",
        curr_facts={},
        changed_count=20,
        is_failure=False,
        is_success=False,
        is_motion=False,
        episode_trajectory=[],
        motion_vectors={},
        motion_histograms={},
    )
    tracker.clear()
    assert len(tracker.tried_vecs.get(6, ())) == 0

    # Nearby probes within < 3px are penalized while distant novel centroids stay rewarded
    tracker.observe_transition(
        action_id=6,
        params={"x": 19, "y": 57},
        pkey='{"x":19,"y":57}',
        curr_sig=b"a",
        curr_facts={},
        changed_count=20,
        is_failure=False,
        is_success=False,
        is_motion=False,
        episode_trajectory=[],
        motion_vectors={},
        motion_histograms={},
    )
    assert tracker.score_param_diversity(6, {"x": 20, "y": 58}, multi_actions=True) <= -2.0
    assert tracker.score_param_diversity(6, {"x": 38, "y": 24}, multi_actions=True) > 0.35

    # Repeating identical multi-step CF plan from same start_sig triggers loop rejection
    hops = [(6, {"x": 36, "y": 36}, "cf"), (6, {"x": 56, "y": 56}, "cf")]
    assert tracker.check_cf_loop_and_note(hops, [], canonical_param_key, start_sig=b"cf0") is True
    assert tracker.check_cf_loop_and_note(hops, [], canonical_param_key, start_sig=b"cf0") is False

    # Re-pushing exhausted subgoal ID is blocked
    for _ in range(3):
        tracker.allow_subgoal_step("sg_dead", b"x0", 5.0)
    assert tracker.allow_subgoal_push("sg_dead", b"x1", 5.0) is False

    # Unexpected variable mutation outside `existing` records inaccuracy
    tp = AbstractTransformPlanner()
    tp.observe_var_transition({"v_0": 9, "v_1": 9}, 6, "k", {"v_0": 8, "v_1": 9})
    tp.observe_var_transition({"v_0": 8, "v_1": 9}, 6, "k", {"v_0": 9, "v_1": 8})
    acc = tp.var_model_accuracy.get((6, "k"))
    assert acc is not None and acc[0] >= 1.0 and acc[1] == 0.0


def test_nd_world_grounding_prediction_and_transition_kb() -> None:
    """World/grounding predictors, surprise assimilator, and TransitionKB support 1D/3D/5D states."""
    from hbllm.hcir.grounding.contracts.references import GroundedEntityRef
    from hbllm.hcir.grounding.predictive.assimilator import GroundingSurpriseAssimilator
    from hbllm.hcir.grounding.predictive.predictor import ForwardWorldPredictor
    from hbllm.hcir.world.causal.transition_kb import TransitionKnowledgeBase, TransitionOutcome
    from hbllm.hcir.world.grounding.bridge import CorticalGroundingBridge

    predictor = ForwardWorldPredictor()
    assimilator = GroundingSurpriseAssimilator(surprise_threshold=0.25, spatial_sigma=0.5)
    ref5 = GroundedEntityRef("e_drone5d")
    preds = predictor.predict_next_state(
        {
            "e_drone5d": {
                "ref": ref5,
                "position": (1.0, 2.0, 3.0, 0.5, -1.0),
                "velocity": (0.0, 0.0, 1.0, 0.5, 2.0),
                "color": 4,
            }
        },
        dt=1.0,
    )
    assert preds["e_drone5d"].predicted_position == (1.0, 2.0, 4.0, 1.0, 1.0)
    # Deviation solely on dim-5 (beyond 3D) triggers surprise
    alerts = assimilator.evaluate_observation(
        preds,
        {"e_drone5d": {"position": (1.0, 2.0, 4.0, 1.0, 9.0), "color": 4}},
    )
    assert len(alerts) == 1 and abs(alerts[0].position_error - 8.0) < 1e-6

    # 3D and 1D entity tracking preserves N-D velocity & computes distances without truncation
    bridge = CorticalGroundingBridge()
    r1 = bridge.process_perception(
        extracted_entities=[
            {"id": "arm1", "position": (1.0, 2.0, 5.0), "color": 3},
            {"id": "slider", "position": (4.0,), "color": 2},
        ]
    )
    arm_st1 = next(st for st in r1["sge_entity_states"].values() if st["color"] == 3)
    slider_st1 = next(st for st in r1["sge_entity_states"].values() if st["color"] == 2)
    assert arm_st1["velocity"] == (0.0, 0.0, 0.0)
    assert slider_st1["velocity"] == (0.0,)
    r2 = bridge.process_perception(
        extracted_entities=[
            {"id": "arm1", "position": (1.0, 2.0, 8.0), "color": 3},
            {"id": "slider", "position": (6.0,), "color": 2},
        ]
    )
    arm_st2 = next(st for st in r2["sge_entity_states"].values() if st["color"] == 3)
    slider_st2 = next(st for st in r2["sge_entity_states"].values() if st["color"] == 2)
    assert arm_st2["velocity"] == (0.0, 0.0, 3.0)
    assert arm_st2["moved"] is True
    assert slider_st2["velocity"] == (2.0,)

    # TransitionKB preserves 3D locus beliefs across serialization/hydration
    kb = TransitionKnowledgeBase()
    kb.record_outcome((2, 4, 9), TransitionOutcome.BLOCKED, scope="locus")
    kb.record_action_outcome((2, 4, 9), "ascend", TransitionOutcome.TRAVERSED)
    assert (2, 4, 9) in kb.impassable_loci()
    b3 = kb.get_action_belief((2, 4, 9), "ascend")
    assert b3 is not None and b3.counts["traversed"] == 1.0


def test_world_model_closed_loop_and_external_prior_priority() -> None:
    """Engine wires forward prediction/assimilation/role-sync into planner and overrides bad priors."""
    from hbllm.hcir.planning.causal_affordance import CausalAffordanceModel
    from hbllm.hcir.planning.dynamics_synergies import score_world_and_external_priors
    from hbllm.hcir.world.autonomous_epistemic_engine import AutonomousEpistemicEngine
    from hbllm.hcir.world.causal.transition_kb import TransitionOutcome
    from hbllm.hcir.world.grounding.bridge import CorticalGroundingBridge
    from hbllm.hcir.world.percept import EmbodiedObservation, TerminalSignal

    bridge = CorticalGroundingBridge()
    engine = AutonomousEpistemicEngine(world_id="nd_loop")
    engine.attach_grounding_bridge(bridge)

    # Pure non-2D 3D observation (no lattice) + symbolic variables
    obs0 = EmbodiedObservation(
        facts={"pose_x": 0.0, "pose_y": 0.0, "pose_z": 1.0},
        available_actions=("thrust_up", "vent"),
        entities=(
            {
                "id": "probe",
                "position": (0.0, 0.0, 1.0),
                "color": 3,
                "velocity": (0.0, 0.0, 0.0),
            },
        ),
    )
    act0, meta0 = engine.step(obs0)
    assert act0 in ("thrust_up", "vent")
    assert "world_model_context" not in meta0  # kept cleanly internal to planner input
    assert len(bridge.state.active_predictions) == 1

    # Second step causes unexpected jump in Z -> assimilation + role sync runs cleanly
    obs1 = EmbodiedObservation(
        facts={"pose_x": 0.0, "pose_y": 0.0, "pose_z": 7.0},
        available_actions=("thrust_up", "vent"),
        terminal=TerminalSignal.SUCCESS,
        entities=({"id": "probe", "position": (0.0, 0.0, 7.0), "color": 3},),
    )
    engine.step(obs1)
    assert bridge.state.last_surprise_alerts  # ForwardWorldPredictor flagged Z mismatch

    # Core World Model suppresses unparameterized repeated-lethal action or hazardous feature
    ca = CausalAffordanceModel()
    engine.symbolic_theory.transition_kb.record_outcome("bad_act", TransitionOutcome.TERMINAL_FAIL)
    engine.symbolic_theory.transition_kb.record_outcome("bad_act", TransitionOutcome.TERMINAL_FAIL)
    wm_ctx = engine._build_world_model_context(obs1.facts, ("bad_act", "safe_act"))
    score_bad, _ = score_world_and_external_priors(
        metadata={"world_model_context": wm_ctx},
        action_id="bad_act",
        pkey="",
        global_attempts=0,
        causal_affordance=ca,
    )
    assert score_bad <= -2.0

    # External prior decays strongly once exploration accumulates or empirical roles ground
    s0, _ = score_world_and_external_priors(
        metadata={
            "binding_attributes": {"safe_act:p": {"affordance_prior": 0.80, "feat": 2}},
            "world_model_context": wm_ctx,
        },
        action_id="safe_act",
        pkey="p",
        global_attempts=0,
        causal_affordance=ca,
    )
    s1, _ = score_world_and_external_priors(
        metadata={
            "binding_attributes": {"safe_act:p": {"affordance_prior": 0.80, "feat": 2}},
            "world_model_context": wm_ctx,
        },
        action_id="safe_act",
        pkey="p",
        global_attempts=12,
        causal_affordance=ca,
    )
    assert s0 > s1 * 2.0


def test_nd_affordance_map_epistemic_curiosity_mediation_and_kernel_sync() -> None:
    """Verify N-D affordance map, epistemic target scoring, mediation + VerificationGate, and WorldKernel sync."""
    from hbllm.hcir.planning.affordance_map import CoreSpatialAffordanceMap
    from hbllm.hcir.planning.causal_affordance import CausalAffordanceModel
    from hbllm.hcir.planning.dynamics_synergies import score_world_and_external_priors
    from hbllm.hcir.world.percept import EmbodiedObservation, EpisodeBoundary, EpisodeBoundaryKind
    from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system

    # 1. N-D CoreSpatialAffordanceMap tracks 3D visited/blocked coords and ranks N-D frontier
    amap = CoreSpatialAffordanceMap()
    amap.observe_nd_transition(
        coord=(1, 2, 4),
        prev_coord=(1, 2, 3),
        intended_delta=(0, 0, 1),
        moved=True,
        target_feature=7,
    )
    amap.observe_nd_transition(
        prev_coord=(1, 2, 4),
        intended_delta=(0, 1, 0),
        moved=False,
        target_feature=9,
    )
    assert (1, 2, 4) in amap.visited_coords
    assert (1, 3, 4) in amap.blocked_coords
    assert 7 in amap.traversable_features and 9 in amap.impassable_features
    frontier = amap.nd_frontier_coords((1, 2, 4), ((1, 3, 4), (1, 2, 5), (4, 5, 6)))
    assert frontier == [(1, 2, 5), (4, 5, 6)]

    # 2. score_world_and_external_priors lifts N-D epistemic_targets and verified_mediators
    ca = CausalAffordanceModel()
    wm_curious = {
        "action_predictions": {},
        "role_priors": {},
        "epistemic_targets": [{"entity_id": "e1", "position": (2.0, 4.0, 6.0), "priority": 0.9}],
        "verified_mediators": {"probe_3d": {"total_effect": 0.75, "identified": True}},
    }
    near_s, _ = score_world_and_external_priors(
        metadata={"world_model_context": wm_curious},
        action_id="probe_3d",
        pkey="p",
        global_attempts=0,
        causal_affordance=ca,
        params={"x": 2.0, "y": 4.0, "z": 6.5},
    )
    far_s, _ = score_world_and_external_priors(
        metadata={"world_model_context": wm_curious},
        action_id="other_act",
        pkey="p",
        global_attempts=0,
        causal_affordance=ca,
        params={"x": 20.0, "y": 40.0, "z": 60.0},
    )
    assert near_s > far_s + 0.10

    # 3. Full CognitiveSystem unifies engine <-> WorldKernel TransitionKB & mediation contingency loop
    sys = build_cognitive_system(
        CognitiveSystemConfig(world_id="nd_clean_world", enable_logging=False)
    )
    assert sys.services.world_kernel is not None
    assert sys.services.world_kernel.transition_kb is sys.engine.symbolic_theory.transition_kb

    for step_idx in range(8):
        obs = EmbodiedObservation(
            facts={"step": step_idx, "mode": step_idx % 2},
            available_actions=("probe_a", "probe_b"),
            entities=({"id": "target", "position": (float(step_idx), 1.0, 2.0), "color": 3},),
        )
        act, _ = sys.engine.step(obs)
        assert act in ("probe_a", "probe_b")
    assert len(sys.engine._causal_obs_window) >= 6
    sys.engine.on_boundary(
        EpisodeBoundary(kind=EpisodeBoundaryKind.CONTEXT_RESET, retain_dynamics=False)
    )
    assert len(sys.engine._causal_obs_window) == 0


def test_six_pillar_planning_upgrades_and_nd_generalization() -> None:
    """Verify deep Rust descent, VOI BeliefTree, lifted noop suppression, stalled subgoals, & N-D."""
    from hbllm.hcir.graph import BeliefNode
    from hbllm.hcir.planning.abstract_transform_planner import AbstractTransformPlanner
    from hbllm.hcir.planning.belief_tree import BeliefTreePlanner
    from hbllm.hcir.planning.dynamics_synergies import (
        extract_belief_action_priors,
        extract_local_context_features,
        find_stalled_state_transform_hop,
    )
    from hbllm.hcir.planning.global_dynamics import GlobalSetDynamicsModel
    from hbllm.hcir.planning.plan_composer import (
        CompositionalPlanEngine,
        extract_planning_predicates,
    )
    from hbllm.hcir.planning.universal import UniversalSymbolicPlanner
    from hbllm.hcir.planning.universal_types import (
        ActionSchema,
        GoalSpec,
        SymbolicObservation,
        TransitionEdge,
        canonical_param_key,
    )
    from hbllm.hcir.transactions import TransactionOp, TransactionOperation
    from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system

    # 1. Rust goal_descent_bfs finds 9-hop plateau recovery path (beyond old Python 5-hop cap)
    atp = AbstractTransformPlanner()
    sigs = [f"s{i}".encode() for i in range(10)]
    edges: dict[bytes, dict[tuple[str | int, str], TransitionEdge]] = {}
    for i in range(9):
        edges[sigs[i]] = {
            ("adv", ""): TransitionEdge(
                next_sig=sigs[i + 1], changed_count=1, is_failure=False, is_success=False
            )
        }
        atp.record_transition(
            prev_sig=sigs[i],
            action_id="adv",
            param_key="",
            curr_sig=sigs[i + 1],
            prev_gdist=9.0,
            curr_gdist=0.0 if i == 8 else 9.0,
        )
    rust_hops = atp.plan_goal_descent(
        start_sig=sigs[0],
        curr_gdist=9.0,
        transition_graph=edges,
        state_visit_counts={},
        param_registry={},
        is_blocked_fn=lambda _s, _a, _p: False,
        is_oscillating_fn=lambda _s, _a, _p: False,
        use_native=True,
    )
    py_hops = atp.plan_goal_descent(
        start_sig=sigs[0],
        curr_gdist=9.0,
        transition_graph=edges,
        state_visit_counts={},
        param_registry={},
        is_blocked_fn=lambda _s, _a, _p: False,
        is_oscillating_fn=lambda _s, _a, _p: False,
        use_native=False,
    )
    assert rust_hops is not None and len(rust_hops) == 9
    assert py_hops is not None and len(py_hops) == 9

    # 2. BeliefTree VOI priors favor verified mediators & avoid lethal world predictions
    priors = extract_belief_action_priors(
        {
            "world_model_context": {
                "action_predictions": {
                    "risky": {"lethal_prob": 0.9, "confidence": 0.9, "effects": []},
                    "safe_probe": {"lethal_prob": 0.0, "confidence": 0.8, "effects": ["toggle"]},
                },
                "verified_mediators": {"safe_probe": {"identified": True, "total_effect": 0.85}},
            }
        },
        [("risky", None, ""), ("safe_probe", None, "")],
    )
    assert priors[("risky", "")] < 0.0 and priors[("safe_probe", "")] > 0.3
    bt = BeliefTreePlanner()
    bt_pick = bt.plan(
        state_sig=b"root",
        candidates=[("risky", None, ""), ("safe_probe", None, "")],
        action_priors=priors,
        num_simulations=48,
    )
    assert bt_pick is not None and bt_pick[0] == "safe_probe"

    # 3. Lifted context features (N-D) & lifted noop suppression
    ctx_3d = extract_local_context_features(
        {"nbr_n": 2},
        {
            "perceptual_graph": {
                "ego": (5, 5, 5),
                "entities": [
                    {"feat": 7, "pos": (5, 6, 4)},
                    {"feat": 11, "pos": (9, 9, 9)},
                ],
            }
        },
    )
    assert ctx_3d == frozenset({2, 7})

    planner = UniversalSymbolicPlanner()
    inert_meta = {
        "binding_attributes": {
            f"click:{canonical_param_key({'i': 0})}": {"shape": 4},
            f"click:{canonical_param_key({'i': 1})}": {"shape": 4},
            f"click:{canonical_param_key({'i': 2})}": {"shape": 9},
        }
    }
    cands_p0: tuple[tuple[str | int, dict[str, Any] | None], ...] = (
        ("click", {"i": 0}),
        ("click", {"i": 1}),
        ("click", {"i": 2}),
    )
    obs_p0 = SymbolicObservation(
        facts={"x": 0},
        available_actions=(ActionSchema(action_id="click"),),
        candidate_bindings=cands_p0,
        metadata=inert_meta,
    )
    for i in range(2):
        planner.record_transition(
            prev_facts={"x": 0},
            action_id="click",
            params={"i": i},
            curr_facts={"x": 0},
            prev_metadata=inert_meta,
            curr_metadata=inert_meta,
        )
    s_inert = planner._score_candidate_exploration(obs_p0, "click", {"i": 1})
    s_fresh = planner._score_candidate_exploration(obs_p0, "click", {"i": 2})
    assert s_fresh > s_inert + 0.8

    # 4. Stalled subgoal synthesis & find_stalled_state_transform_hop
    preds = extract_planning_predicates(
        has_perceptual_graph=True,
        has_ego=True,
        has_explicit_goals=True,
        has_induced_goal=False,
        has_goal_distance=True,
        has_state_vars=False,
        has_target_vars=False,
        has_rules=False,
        has_consolidated_skills=False,
        has_actuator_bounds=False,
        has_causal_precondition=True,
        has_non_ego_active=False,
        has_stalled_precondition=True,
    )
    composer = CompositionalPlanEngine()
    chain = composer.backward_chain_plan(preds)
    assert any(p in chain for p in ("perceptual_topology", "causal_precondition_act"))
    assert "goal_descent_search" in chain

    st_hop = find_stalled_state_transform_hop(
        start_sig=b"a",
        candidates=[("move", None), ("interact", None)],
        edges_map={
            b"a": {
                ("move", ""): TransitionEdge(
                    next_sig=b"b", changed_count=1, is_failure=False, is_success=False
                ),
                ("interact", ""): TransitionEdge(
                    next_sig=b"a", changed_count=0, is_failure=False, is_success=False
                ),
            },
            b"b": {},
        },
        motion_vectors={("move", ""): (0, 1)},
        param_registry={},
        param_key_fn=lambda _p: "",
        is_blocked_fn=lambda _s, _a, _p: False,
        is_oscillating_fn=lambda _s, _a, _p: False,
        is_inert_fn=lambda _a, _p: False,
    )
    assert st_hop is not None and st_hop[-1][0] == "interact"

    # 5. GlobalSetDynamicsModel supports 1D and 3D non-ego entities
    gdm_1d = GlobalSetDynamicsModel()
    gdm_1d.observe_transition(
        {"shape": (12,), "entities": [{"feat": 2, "pos": (3,)}]},
        "slide_r",
        {"shape": (12,), "entities": [{"feat": 2, "pos": (4,)}]},
    )
    gdm_1d.observe_transition(
        {"shape": (12,), "entities": [{"feat": 2, "pos": (4,)}]},
        "slide_l",
        {"shape": (12,), "entities": [{"feat": 2, "pos": (3,)}]},
    )
    plan_1d = gdm_1d.plan_non_ego_action(
        pg={"shape": (12,), "entities": [{"feat": 2, "pos": (4,)}]},
        avail_ids=["slide_r", "slide_l"],
        is_blocked_fn=lambda _a: False,
        goal_target_positions=[(7, 0)],
    )
    assert plan_1d is not None and all(s[0] == "slide_r" for s in plan_1d)

    gdm_3d = GlobalSetDynamicsModel()
    gdm_3d.observe_transition(
        {"shape": (8, 8, 8), "entities": [{"feat": 5, "pos": (1, 1, 1)}]},
        "step_z",
        {"shape": (8, 8, 8), "entities": [{"feat": 5, "pos": (1, 1, 2)}]},
    )
    gdm_3d.observe_transition(
        {"shape": (8, 8, 8), "entities": [{"feat": 5, "pos": (1, 1, 2)}]},
        "step_x",
        {"shape": (8, 8, 8), "entities": [{"feat": 5, "pos": (2, 1, 2)}]},
    )
    plan_3d = gdm_3d.plan_non_ego_action(
        pg={"shape": (8, 8, 8), "entities": [{"feat": 5, "pos": (1, 1, 2)}]},
        avail_ids=["step_z", "step_x"],
        is_blocked_fn=lambda _a: False,
        goal_target_positions=[(1, 1, 5)],
    )
    assert plan_3d is not None and all(s[0] == "step_z" for s in plan_3d)

    # 6. Mid-episode hydrate_from_workspace propagates committed BeliefNodes to planner
    sys = build_cognitive_system(
        CognitiveSystemConfig(world_id="refresh_world", enable_logging=False)
    )
    ws = sys.services.workspace
    assert ws is not None
    bn = BeliefNode(
        id="belief_warning_hazard",
        belief_type="warning",
        claim="avoid hazardous action act_x",
        properties={"action_id": "act_x", "bias": -0.9},
    )
    ws.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE, node_id=bn.id, node_data=bn.model_dump()
            )
        ],
        author="test",
    )
    sys.engine.planner.hydrate_from_workspace(ws)
    assert "belief_warning_hazard" in sys.engine.planner.memory_beliefs
    obs_g = SymbolicObservation(
        facts={},
        available_actions=(ActionSchema(action_id="act_x"),),
        goals=(GoalSpec(goal_id="g", target_facts={"done": True}),),
    )
    assert sys.engine.planner._score_memory_prior(obs_g, "act_x", None) < -0.2


def test_lifted_control_group_exclusion_and_uncalibrated_pursuit_guards() -> None:
    """Verify attr_sig lifts across control groups, multi-hop pursuit backtracks, and 3-axis guard."""
    from hbllm.hcir.planning.dynamics_synergies import (
        extract_binding_attr_sig,
        find_stalled_state_transform_hop,
    )
    from hbllm.hcir.planning.universal import UniversalSymbolicPlanner
    from hbllm.hcir.planning.universal_types import (
        ActionSchema,
        SymbolicObservation,
        TransitionEdge,
        canonical_param_key,
        canonical_state_signature,
    )

    # 1. Structurally identical bindings across distinct control groups share lifted signature
    meta_cg = {
        "binding_attributes": {
            f"click:{canonical_param_key({'x': 1, 'y': 1})}": {
                "feat": 9,
                "interior": False,
                "control_group": "sec_0_0_f9",
            },
            f"click:{canonical_param_key({'x': 9, 'y': 1})}": {
                "feat": 9,
                "interior": False,
                "control_group": "sec_1_0_f9",
            },
            f"click:{canonical_param_key({'x': 5, 'y': 5})}": {
                "control_group": "only_group",
            },
        }
    }
    sig_a = extract_binding_attr_sig(
        "click",
        {"x": 1, "y": 1},
        meta_cg,
        param_key_fn=canonical_param_key,
        state_sig_fn=canonical_state_signature,
    )
    sig_b = extract_binding_attr_sig(
        "click",
        {"x": 9, "y": 1},
        meta_cg,
        param_key_fn=canonical_param_key,
        state_sig_fn=canonical_state_signature,
    )
    sig_only = extract_binding_attr_sig(
        "click",
        {"x": 5, "y": 5},
        meta_cg,
        param_key_fn=canonical_param_key,
        state_sig_fn=canonical_state_signature,
    )
    assert sig_a is not None and sig_a == sig_b
    assert sig_only is not None and sig_only != sig_a

    # 2. find_stalled_state_transform_hop skips start_sig parameterized click and uses multi-hop BFS
    cands_st: tuple[tuple[str | int, dict[str, Any] | None], ...] = (
        ("move", None),
        ("click", {"i": 0}),
    )
    st_bfs = find_stalled_state_transform_hop(
        start_sig=b"s0",
        candidates=cands_st,
        edges_map={
            b"s0": {
                ("move", ""): TransitionEdge(
                    next_sig=b"s1", changed_count=1, is_failure=False, is_success=False
                )
            },
            b"s1": {},
        },
        motion_vectors={("move", ""): (0, 1)},
        param_registry={},
        param_key_fn=canonical_param_key,
        is_blocked_fn=lambda _s, _a, _p: False,
        is_oscillating_fn=lambda _s, _a, _p: False,
        is_inert_fn=lambda _a, _p: False,
    )
    assert st_bfs is not None
    assert len(st_bfs) == 2 and st_bfs[0][0] == "move" and st_bfs[1][0] == "click"
    assert st_bfs[1][2] == "stalled_transform_bfs"

    # 3. Uncalibrated 4th motion action is not misclassified into non_motion during adjacent probe
    planner = UniversalSymbolicPlanner()
    planner._motion_vectors[(1, "")] = (-1, 0)
    planner._motion_vectors[(2, "")] = (1, 0)
    planner._motion_vectors[(4, "")] = (0, 1)
    planner.episode_trajectory.extend([(b"init", 1, "", b"init2", 1, 5.0, {})] * 10)
    obs_probe = SymbolicObservation(
        facts={"ego_r": 1, "ego_c": 2},
        available_actions=(
            ActionSchema(action_id=1),
            ActionSchema(action_id=2),
            ActionSchema(action_id=3),
            ActionSchema(action_id=4),
        ),
        metadata={
            "perceptual_graph": {
                "ego": (1, 2),
                "shape": (5, 5),
                "barriers": [],
                "entities": [
                    {
                        "feat": 70,
                        "pos": (2, 2),
                        "size": 1,
                        "count": 1,
                        "cells": [(2, 2)],
                        "reachable": True,
                    }
                ],
            }
        },
    )
    res_probe = planner._plan_perceptual_topology(
        obs_probe,
        {1, 2, 3, 4},
        execute_in_vm=False,
    )
    assert res_probe is None or res_probe.branch != "epistemic_entity_probe"

    # 4. Multi-hop pursuit backtracks onto a prior tile to reach an unprobed singleton goal
    planner._motion_vectors[(3, "")] = (0, -1)
    planner.record_transition(
        prev_facts={"ego_r": 3, "ego_c": 4},
        action_id=3,
        params=None,
        curr_facts={"ego_r": 3, "ego_c": 3},
        prev_sig=b"r34",
        curr_sig=b"r33",
    )
    obs_back = SymbolicObservation(
        facts={"ego_r": 3, "ego_c": 3},
        available_actions=(
            ActionSchema(action_id=1),
            ActionSchema(action_id=2),
            ActionSchema(action_id=3),
            ActionSchema(action_id=4),
        ),
        metadata={
            "perceptual_graph": {
                "ego": (3, 3),
                "shape": (6, 6),
                "barriers": [(0, c) for c in range(6)],
                "entities": [
                    {
                        "feat": 67,
                        "pos": (4, 2),
                        "size": 2,
                        "count": 2,
                        "cells": [(3, 2), (4, 2)],
                        "reachable": True,
                        "geo_dist": 1,
                    },
                    {
                        "feat": 70,
                        "pos": (4, 4),
                        "size": 1,
                        "count": 1,
                        "cells": [(4, 4)],
                        "reachable": True,
                        "geo_dist": 2,
                    },
                ],
            }
        },
    )
    res_back = planner._plan_perceptual_topology(
        obs_back,
        {1, 2, 3, 4},
        execute_in_vm=False,
    )
    assert res_back is not None and res_back.branch == "topological_pursuit"
    assert res_back.goal_id == "target_feat_70"
