"""Unit tests for composable planning primitives and coordinated Option synergies."""

from __future__ import annotations

from collections.abc import Mapping

from hbllm.hcir.planning.control_synergies import (
    build_exploration_candidates,
    should_use_general_mpc,
    verify_or_evade_trajectory,
)
from hbllm.hcir.planning.dynamics_synergies import (
    calibrate_grid_displacement,
    discover_coupled_entity_features,
)
from hbllm.hcir.planning.synergies import (
    compose_reach_and_probe_synergy,
    compute_motion_stride,
    detect_oscillating_partial_step,
    extract_entity_cells,
    is_axial_adjacent,
    plan_frontier_bfs,
    plan_geodesic_reach,
)
from hbllm.hcir.planning.universal import TransitionEdge, canonical_param_key


def test_compute_motion_stride_and_geodesic_allows_backtrack() -> None:
    """Geodesic reach must allow turning back out of a visited corridor."""
    move_acts = [(1, None, (-1, 0)), (2, None, (1, 0)), (3, None, (0, -1)), (4, None, (0, 1))]
    assert compute_motion_stride(move_acts) == 1
    hops = plan_geodesic_reach(
        start=(2, 2),
        target_pos=(2, 4),
        target_feat=9,
        target_cells={(2, 4)},
        shape=(5, 5),
        move_acts=move_acts,
        obstacles={(1, 2), (3, 2)},
        fatal_cells=set(),
        other_entities=set(),
        dir_blocked_targets=set(),
        first_step_blocked_fn=lambda _aid, _prm: False,
        adj_only=False,
        step_stride=1,
    )
    assert hops == [(4, None, "pursuit_hop"), (4, None, "pursuit_hop")]


def test_compose_reach_and_probe_synergy_binds_interact() -> None:
    """Adjacent-only pursuit chains reach hops + un-probed non-motion action as one group."""
    reach_hops = [(4, None, "pursuit_hop"), (4, None, "pursuit_hop")]
    synergy = compose_reach_and_probe_synergy(
        reach_hops=reach_hops,
        target_pos=(2, 4),
        target_feat=7,
        adj_only=True,
        non_motion=[(5, None)],
        entity_probe_done=set(),
        probed_entity_actions={},
        param_key_fn=canonical_param_key,
    )
    assert synergy == [
        (4, None, "pursuit_hop"),
        (4, None, "pursuit_hop"),
        (5, None, "synergy_probe"),
    ]


def test_detect_oscillating_partial_step_catches_two_cycle() -> None:
    """Partial/subgoal transitions that immediately ping-pong back are flagged as oscillating."""
    sa, sb = b"state_aaaaaa", b"state_bbbbbb"
    tg: dict[bytes, dict[tuple[str | int, str], TransitionEdge]] = {
        sa: {
            (4, ""): TransitionEdge(
                next_sig=sb, changed_count=5, is_failure=False, is_success=False
            )
        },
        sb: {
            (3, ""): TransitionEdge(
                next_sig=sa, changed_count=5, is_failure=False, is_success=False
            )
        },
    }
    traj = [(sa, 4, "", sb, 5, 2.0, {}), (sb, 3, "", sa, 5, 2.0, {})]
    assert detect_oscillating_partial_step(
        transition_graph=tg,
        episode_trajectory=traj,
        state_visit_counts={sa: 2, sb: 2},
        start_sig=sa,
        action_id=4,
        param_key="",
        reaches_top_goal=False,
    )
    assert not detect_oscillating_partial_step(
        transition_graph=tg,
        episode_trajectory=traj,
        state_visit_counts={sa: 2, sb: 2},
        start_sig=sa,
        action_id=4,
        param_key="",
        reaches_top_goal=True,
    )


def test_axial_stride_and_centroid_anchor_ignore_diagonal_outliers() -> None:
    """Noisy diagonal teleports and multi-cell bounds must not distort axial stride or centroids."""
    move_acts = [(1, None, (-1, 0)), (2, None, (4, 4)), (3, None, (0, -1)), (4, None, (-3, -5))]
    assert compute_motion_stride(move_acts) == 1
    assert compute_motion_stride([(1, None, (0, 2)), (2, None, (-2, 0))]) == 2
    assert is_axial_adjacent((5, 5), (5, 7), stride=2)
    assert not is_axial_adjacent((5, 5), (6, 6), stride=2)
    assert extract_entity_cells({"pos": (4, 5), "cells": [(3, 4), (4, 5), (5, 6)]}) == {(4, 5)}


def test_calibrate_grid_displacement_and_coupled_motion() -> None:
    """Unparameterized ego moves calibrate motion vectors while parameterized clicks do not."""
    motion_vectors: dict[tuple[str | int, str], tuple[int, int]] = {}
    non_motion: set[tuple[str | int, str]] = {(1, "")}
    moved, dr, dc = calibrate_grid_displacement(
        prev_facts={"ego_r": 4, "ego_c": 4},
        curr_facts={"ego_r": 3, "ego_c": 4},
        b_key=(1, ""),
        pkey="",
        is_failure=False,
        is_success=False,
        motion_vectors=motion_vectors,
        non_motion_actions=non_motion,
    )
    assert (moved, dr, dc) == (True, -1, 0)
    assert motion_vectors[(1, "")] == (-1, 0)
    assert (1, "") not in non_motion

    moved_param, _, _ = calibrate_grid_displacement(
        prev_facts={"ego_r": 3, "ego_c": 4},
        curr_facts={"ego_r": 7, "ego_c": 8},
        b_key=(6, "x=7,y=8"),
        pkey="x=7,y=8",
        is_failure=False,
        is_success=False,
        motion_vectors=motion_vectors,
        non_motion_actions=non_motion,
    )
    assert not moved_param
    assert (6, "x=7,y=8") not in motion_vectors

    coupled: set[int] = set()
    discover_coupled_entity_features(
        prev_facts={"ego_r": 4, "ego_c": 4, "ent_7_r": 3, "ent_7_c": 4},
        curr_facts={"ego_r": 3, "ego_c": 4, "ent_7_r": 2, "ent_7_c": 4},
        dr_obs=-1,
        dc_obs=0,
        coupled_features=coupled,
    )
    assert coupled == {7}


def test_verify_or_evade_trajectory_and_control_helpers() -> None:
    """Dynamic-threat verification substitutes safe evade/wait steps and general MPC flags."""
    hops = [(4, None, "pursuit_hop")]
    evade = verify_or_evade_trajectory(
        hops=hops,
        ego=(2, 2),
        shape=(5, 5),
        move_acts=[(1, None, (-1, 0)), (4, None, (0, 1))],
        non_motion=[(5, None)],
        obstacles=set(),
        fatal_cells=set(),
        motion_vectors={(4, ""): (0, 1), (1, ""): (-1, 0)},
        param_key_fn=canonical_param_key,
        is_trajectory_safe_fn=lambda _s, _pts: False,
        is_step_safe_fn=lambda _s, _p0, p1: p1 == (1, 2),
    )
    assert evade == [(1, None, "cone_evade")]
    assert should_use_general_mpc({"state_vec": [0.0, 1.0]}, {1: {"u": (-1.0, 1.0)}})
    cands = build_exploration_candidates([(6, {"x": 2, "y": 3})], [1, 6], {1, 6})
    assert cands == [(6, {"x": 2, "y": 3}), (1, None)]


def test_rust_geodesic_and_frontier_bfs_depth_and_parity() -> None:
    """Rust graph/geodesic ALUs match Python on winding mazes and deep 20-hop frontiers."""
    move_acts = [(1, None, (-1, 0)), (2, None, (1, 0)), (3, None, (0, -1)), (4, None, (0, 1))]
    # Serpentine 16x16 obstacle maze requiring long detour > 30 steps
    obstacles = {(r, 4) for r in range(15)} | {(r, 10) for r in range(1, 16)}
    hops_rs = plan_geodesic_reach(
        start=(0, 0),
        target_pos=(15, 15),
        target_feat=3,
        target_cells={(15, 15)},
        shape=(16, 16),
        move_acts=move_acts,
        obstacles=obstacles,
        fatal_cells=set(),
        other_entities=set(),
        dir_blocked_targets=set(),
        first_step_blocked_fn=lambda _aid, _prm: False,
        adj_only=False,
        step_stride=1,
        use_native=True,
    )
    hops_py = plan_geodesic_reach(
        start=(0, 0),
        target_pos=(15, 15),
        target_feat=3,
        target_cells={(15, 15)},
        shape=(16, 16),
        move_acts=move_acts,
        obstacles=obstacles,
        fatal_cells=set(),
        other_entities=set(),
        dir_blocked_targets=set(),
        first_step_blocked_fn=lambda _aid, _prm: False,
        adj_only=False,
        step_stride=1,
        use_native=False,
    )
    assert hops_rs is not None and hops_py is not None
    assert len(hops_rs) == len(hops_py) >= 30

    # Deep 20-hop symbolic transition frontier (exceeds legacy depth=12 limit)
    sigs = [f"s{i}".encode() for i in range(21)]
    # Branch at i=0..19 appears explored (2 actions), node 20 is unexplored (0 edges)
    candidates: list[tuple[str | int, None]] = [("step", None), ("alt", None)]
    tgraph: dict[bytes, Mapping[tuple[str | int, str], TransitionEdge]] = {
        sigs[i]: {
            ("step", ""): TransitionEdge(
                next_sig=sigs[i + 1], changed_count=1, is_failure=False, is_success=False
            ),
            ("alt", ""): TransitionEdge(
                next_sig=sigs[i], changed_count=0, is_failure=False, is_success=False
            ),
        }
        for i in range(20)
    }
    fpath_rs = plan_frontier_bfs(
        start_sig=sigs[0],
        transition_graph=tgraph,
        candidates=candidates,
        stalled_param_aid=None,
        conflict_level=0.0,
        state_visit_counts={},
        action_progress_bias={},
        failed_prefixes=set(),
        prefix_failed_fn=lambda _s, _a, _p: False,
        param_registry={"": None},
        param_key_fn=canonical_param_key,
        use_native=True,
    )
    fpath_py = plan_frontier_bfs(
        start_sig=sigs[0],
        transition_graph=tgraph,
        candidates=candidates,
        stalled_param_aid=None,
        conflict_level=0.0,
        state_visit_counts={},
        action_progress_bias={},
        failed_prefixes=set(),
        prefix_failed_fn=lambda _s, _a, _p: False,
        param_registry={"": None},
        param_key_fn=canonical_param_key,
        use_native=False,
    )
    assert fpath_rs is not None and len(fpath_rs) == 20
    assert fpath_rs == fpath_py
