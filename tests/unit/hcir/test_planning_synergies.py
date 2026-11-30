"""Unit tests for composable planning primitives and coordinated Option synergies."""

from __future__ import annotations

from hbllm.hcir.planning.synergies import (
    compose_reach_and_probe_synergy,
    compute_motion_stride,
    detect_oscillating_partial_step,
    extract_entity_cells,
    is_axial_adjacent,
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
