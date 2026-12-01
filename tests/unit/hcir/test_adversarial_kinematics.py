"""Domain-blind unit tests for TurnBasedKinematicModel and AdversarialSearchPlanner."""

from __future__ import annotations

import numpy as np

from hbllm.hcir.planning.adversarial_kinematics import TurnBasedKinematicModel
from hbllm.hcir.planning.universal import (
    GoalSpec,
    SymbolicObservation,
    UniversalSymbolicPlanner,
)


def test_kinematic_model_learns_asymmetric_and_slider_classes_from_trials() -> None:
    """Opaque positive/negative tokens induce distinct step-limited vs sliding classes."""
    model = TurnBasedKinematicModel()
    g0 = np.zeros((6, 6), dtype=np.int16)
    g0[4, 2] = 1  # asymmetric foot token
    g0[5, 0] = 4  # axial slider token
    g0[0, 5] = -9  # opponent token (triggers top-vs-bottom calibration)
    model.calibrate_orientation(g0)
    assert model.team_forward_sign[1] == -1

    # Class 1 moves forward (1, 0) step=1, rejected moving sideways (0, 1) twice
    g1 = g0.copy()
    g1[4, 2], g1[3, 2] = 0, 1
    model.observe_trial(
        prev_grid=g0,
        action_params={"fr": 4, "fc": 2, "tr": 3, "tc": 2},
        curr_grid=g1,
        rejected=False,
    )
    for _ in range(2):
        model.observe_trial(
            prev_grid=g1,
            action_params={"fr": 3, "fc": 2, "tr": 3, "tc": 3},
            curr_grid=g1,
            rejected=True,
        )

    # Class 4 moves 3 squares sideways -> generalized to axial slider + higher value
    g2 = g1.copy()
    g2[5, 0], g2[5, 3] = 0, 4
    model.observe_trial(
        prev_grid=g1,
        action_params={"fr": 5, "fc": 0, "tr": 5, "tc": 3},
        curr_grid=g2,
        rejected=False,
    )

    assert (1, 0) in model._allowed_directions(model.classes[1], is_capture=False)
    assert (0, 1) not in model._allowed_directions(model.classes[1], is_capture=False)
    allowed_4 = model._allowed_directions(model.classes[4], is_capture=False)
    assert allowed_4[(0, 1)][0] >= 7
    assert model.estimated_class_value(4) > model.estimated_class_value(1)


def test_displacement_capture_does_not_pollute_quiet_modes() -> None:
    """Captures landing on an empty cell when an enemy disappears must stay capture-only."""
    model = TurnBasedKinematicModel()
    g0 = np.zeros((6, 6), dtype=np.int16)
    g0[3, 2] = 1
    g0[3, 3] = -1
    g0[0, 0] = -9
    model.calibrate_orientation(g0)

    mid = g0.copy()
    mid[3, 2] = 0
    mid[3, 3] = 0
    mid[2, 3] = 1  # diagonal landing on previously empty (2, 3) while removing (3, 3)

    model.observe_trial(
        prev_grid=g0,
        action_params={"fr": 3, "fc": 2, "tr": 2, "tc": 3},
        curr_grid=mid,
        mid_grid=mid,
        rejected=False,
    )
    m1 = model.classes[1]
    assert "diag" not in m1.confirmed_quiet_axes
    assert (1, 1) not in m1.quiet_modes or m1.quiet_modes[(1, 1)].accepts == 0


def test_universal_planner_routes_turn_based_grid_and_finds_mate_equivalent() -> None:
    """UniversalSymbolicPlanner handles turn_based_grid metadata end-to-end."""
    planner = UniversalSymbolicPlanner()
    grid = np.zeros((5, 5), dtype=np.int16)
    grid[4, 2] = 6  # ego singleton critical token
    grid[4, 0] = 4  # ego axial slider
    grid[0, 4] = -6  # enemy critical singleton
    grid[1, 3] = -1  # shield blocking diagonal escape
    grid[1, 4] = -1  # shield blocking forward escape

    tk = planner._turn_kinematics
    tk.team_forward_sign = {1: -1, -1: 1}
    tk.calibrated_forward = True
    tk.max_class_count = {6: 1, 4: 1, 1: 2}
    tk.critical_scores[6] = 6.0

    # Teach class 6 single-step axial/diag and slider 4 axial motion
    g_crit = np.zeros((5, 5), dtype=np.int16)
    g_crit[4, 2] = 6
    g_crit[0, 4] = -6
    for dr, dc in ((-1, 0), (-1, 1)):
        g_c_nxt = g_crit.copy()
        g_c_nxt[4, 2], g_c_nxt[4 + dr, 2 + dc] = 0, 6
        tk.observe_trial(
            prev_grid=g_crit,
            action_params={"fr": 4, "fc": 2, "tr": 4 + dr, "tc": 2 + dc},
            curr_grid=g_c_nxt,
            rejected=False,
        )
        tk.observe_trial(
            prev_grid=g_crit,
            action_params={"fr": 4, "fc": 2, "tr": 4 + 2 * dr, "tc": 2 + 2 * dc},
            curr_grid=g_crit,
            rejected=True,
        )

    g_slider = np.zeros((5, 5), dtype=np.int16)
    g_slider[4, 0] = 4
    g_slider[0, 4] = -6
    g_after = g_slider.copy()
    g_after[4, 0], g_after[1, 0] = 0, 4
    tk.observe_trial(
        prev_grid=g_slider,
        action_params={"fr": 4, "fc": 0, "tr": 1, "tc": 0},
        curr_grid=g_after,
        rejected=False,
    )

    obs = SymbolicObservation(
        facts={},
        available_actions=("move",),
        goals=(GoalSpec(goal_id="win_turn_game", target_facts={"outcome": 1}),),
        metadata={
            "turn_based_grid": True,
            "turn_grid": grid.tolist(),
            "search_depth": 2,
            "search_budget_ms": 80.0,
        },
    )
    result = planner.plan(obs)
    assert result.steps
    params = result.steps[0].params
    # Slider moves to top rank (tr=0, tc=0) to deliver inescapable check on enemy critical (0, 4)
    assert (params["fr"], params["fc"], params["tr"], params["tc"]) == (4, 0, 0, 0)


def test_rust_and_python_adversarial_search_parity() -> None:
    """Compiled Rust search ALU matches pure-Python Negamax/Quiescence decisions identically."""
    from hbllm.hcir.planning.adversarial_kinematics import AdversarialSearchPlanner

    model = TurnBasedKinematicModel()
    model.team_forward_sign = {1: -1, -1: 1}
    model.calibrated_forward = True
    model.max_class_count = {6: 1, 4: 2, 1: 4}
    model.critical_scores[6] = 8.0

    # Teach singleton 6, slider 4, and foot unit 1
    g = np.zeros((6, 6), dtype=np.int16)
    g[5, 2], g[0, 4] = 6, -6
    for dr, dc in ((-1, 0), (-1, 1)):
        gn = g.copy()
        gn[5, 2], gn[5 + dr, 2 + dc] = 0, 6
        model.observe_trial(
            prev_grid=g,
            action_params={"fr": 5, "fc": 2, "tr": 5 + dr, "tc": 2 + dc},
            curr_grid=gn,
            rejected=False,
        )
    gs = np.zeros((6, 6), dtype=np.int16)
    gs[5, 0], gs[0, 5] = 4, -4
    gsn = gs.copy()
    gsn[5, 0], gsn[2, 0] = 0, 4
    model.observe_trial(
        prev_grid=gs,
        action_params={"fr": 5, "fc": 0, "tr": 2, "tc": 0},
        curr_grid=gsn,
        rejected=False,
    )

    board = np.zeros((6, 6), dtype=np.int16)
    board[5, 2] = 6
    board[4, 1] = 4
    board[2, 4] = -4
    board[0, 4] = -6

    search = AdversarialSearchPlanner(model)
    res_py = search.select_move(board, max_depth=3, time_budget_ms=2000.0, use_native=False)
    res_rs = search.select_move(board, max_depth=3, time_budget_ms=2000.0, use_native=True)
    assert res_py is not None and res_rs is not None
    assert res_rs[0] == res_py[0]
    assert abs(res_rs[1] - res_py[1]) < 1e-6

    # Persistent searcher handles depth >= 4 (null-move, SEE-lite ordering, TT cache) cleanly
    res_d5 = search.select_move(board, max_depth=5, time_budget_ms=1000.0, use_native=True)
    assert res_d5 is not None
    assert res_d5[0][0] in (4, 5)
    search.clear_search_cache()
    res_d5_after_clear = search.select_move(
        board, max_depth=5, time_budget_ms=1000.0, use_native=True
    )
    assert res_d5_after_clear is not None and res_d5_after_clear[0] == res_d5[0]


def test_turn_kinematics_persists_through_hcir_sqlite(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """Learned TurnBasedKinematicModel persists to SQLite persistent tier and rehydrates cleanly."""
    from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system

    cfg = CognitiveSystemConfig(
        world_id="turn_kin_persist_test",
        memory_dir=tmp_path,
        tenant_id="tenant_turn",
        enable_grounding=False,
        enable_logging=False,
        load_core_priors=False,
    )
    sys1 = build_cognitive_system(cfg)
    tk1 = sys1.engine.planner._turn_kinematics
    tk1.team_forward_sign = {1: -1, -1: 1}
    tk1.calibrated_forward = True
    tk1.max_class_count = {6: 1, 4: 1, 1: 2}
    tk1.critical_scores[6] = 6.0

    # Observe slider class 4 and singleton class 6 moves
    g_slider = np.zeros((5, 5), dtype=np.int16)
    g_slider[4, 0], g_slider[0, 4] = 4, -6
    g_after = g_slider.copy()
    g_after[4, 0], g_after[1, 0] = 0, 4
    tk1.observe_trial(
        prev_grid=g_slider,
        action_params={"fr": 4, "fc": 0, "tr": 1, "tc": 0},
        curr_grid=g_after,
        rejected=False,
    )
    sys1.engine.persist_to_workspace()
    tw = sys1.tiered_workspace
    assert tw is not None
    assert tw.promote_batch(
        ["mem_turn_kinematics"],
        tw.brain.tier,
        tw.persistent.tier,
    )

    # Boot completely fresh instance from disk
    sys2 = build_cognitive_system(cfg)
    tk2 = sys2.engine.planner._turn_kinematics
    assert tk2.calibrated_forward is True
    assert tk2.is_critical_class(6) is True
    assert tk2.estimated_class_value(4) > 4.5
    assert tk2._allowed_directions(tk2.classes[4], is_capture=False)[(1, 0)][0] >= 7
