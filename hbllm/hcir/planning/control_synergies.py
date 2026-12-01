"""Composable domain-blind primitives for hierarchical, continuous, SE(2), and belief control.

Eliminates duplicated geometry extraction, MPC selection predicates, candidate pool assembly,
and SE(2) deceleration guards across `UniversalSymbolicPlanner.plan` and
`UniversalSymbolicPlanner._plan_continuous_or_se2`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from hbllm.hcir.planning.spatiotemporal import extract_continuous_pose
from hbllm.hcir.planning.stabilization_ilqr import extract_se3_pose

GridPos = tuple[int, int]
Point2F = tuple[float, float]
PlanHop = tuple[str | int, dict[str, Any] | None, str]

_HIERARCHICAL_META_KEYS: tuple[str, ...] = (
    "scheduling_problem",
    "resource_flow",
    "uncertain_gates",
    "stochastic_gates",
    "speed_limit",
    "symbolic_operators",
    "continuous_obstacles",
    "peer_intents",
    "peer_agents",
    "multi_agent_blackboard",
)


def has_hierarchical_metadata(
    meta: Mapping[str, Any],
    shared_blackboard: Any,
) -> bool:
    """Return True if the observation carries scheduling, multi-agent, TAMP, or belief metadata."""
    return shared_blackboard is not None or any(k in meta for k in _HIERARCHICAL_META_KEYS)


def should_use_general_mpc(
    facts: Mapping[str, Any],
    actuator_bounds: Mapping[str | int, Mapping[str, Any]],
) -> bool:
    """Return True when high-DOF/generalized MPPI-CEM control should run instead of kinematic MPC."""
    return (
        "state_vec" in facts
        or extract_continuous_pose(facts) is None
        or ("agent_theta" not in facts and any(len(b) >= 3 for b in actuator_bounds.values()))
    )


def extract_grid_obstacles_and_bounds(
    pg: Mapping[str, Any] | None,
    *,
    default_shape: GridPos = (64, 64),
) -> tuple[GridPos, set[GridPos], bool]:
    """Extract `(bounds_hw, obstacles, is_continuous)` safely from a perceptual graph."""
    shape = (pg.get("shape") if isinstance(pg, Mapping) else None) or default_shape
    bounds_hw = (max(4, int(shape[0])), max(4, int(shape[1])))
    if not isinstance(pg, Mapping):
        return bounds_hw, set(), False
    obstacles: set[GridPos] = {(int(pt[0]), int(pt[1])) for pt in (pg.get("barriers") or ())}
    return bounds_hw, obstacles, bool(pg.get("continuous"))


def extract_goal_heading_and_waypoints(
    goals: Sequence[Any],
    metadata: Any,
    pg: Mapping[str, Any] | None,
) -> tuple[float | None, tuple[Point2F, ...]]:
    """Extract optional desired heading `goal_theta` and ordered 2D waypoints from goals/metadata."""
    goal_theta: float | None = None
    for g in goals:
        gt = (getattr(g, "target_facts", None) or {}).get("agent_theta")
        if isinstance(gt, (int, float)) and not isinstance(gt, bool):
            goal_theta = float(gt)
            break

    raw_wps = pg.get("waypoints") if isinstance(pg, Mapping) else None
    if not raw_wps and isinstance(metadata, Mapping):
        raw_wps = metadata.get("waypoints")
    waypoints: tuple[Point2F, ...] = tuple(
        (float(pt[0]), float(pt[1]))
        for pt in (raw_wps or ())
        if isinstance(pt, (list, tuple)) and len(pt) >= 2
    )
    return goal_theta, waypoints


def extract_tamp_grid_obstacles(geom: Any) -> tuple[GridPos, set[GridPos]]:
    """Rasterize continuous TAMP obstacle geometry into a bounded grid for local MPC."""
    x0, y0, x1, y1 = geom.bounds_xy
    b_hw = (max(4, int(math.ceil(y1 - y0))), max(4, int(math.ceil(x1 - x0))))
    tamp_obs: set[GridPos] = set()
    if b_hw[0] <= 64 and b_hw[1] <= 64:
        for rr in range(b_hw[0]):
            cy_c = (float(b_hw[0]) - 0.5) - float(rr)
            for cc in range(b_hw[1]):
                cx_c = float(cc) + 0.5
                if not geom.point_free(cx_c, cy_c, clearance=0.2):
                    tamp_obs.add((rr, cc))
    return b_hw, tamp_obs


def should_delay_se2_for_deceleration(
    *,
    actuator_bounds: Mapping[str | int, Any],
    se2_saw_heading: bool,
    se2_effects: Mapping[tuple[str | int, str], Any],
    trajectory_len: int,
    avail_set: set[str | int],
    non_motion_actions: set[tuple[str | int, str]],
    prefix_failed_fn: Any,
    state_sig: bytes,
) -> bool:
    """Delay SE(2) planning only when all learned actions decelerate and untried actions remain."""
    if (
        actuator_bounds
        or not se2_saw_heading
        or not se2_effects
        or trajectory_len >= max(6, len(avail_set))
        or not all(e.delta_speed < -0.05 for e in se2_effects.values())
    ):
        return False
    return any(
        (aid, "") not in se2_effects
        and (aid, "") not in non_motion_actions
        and not prefix_failed_fn(state_sig, aid, None)
        for aid in sorted(avail_set, key=str)
    )


def build_exploration_candidates(
    candidate_bindings: Sequence[tuple[str | int, Mapping[str, Any] | None]] | None,
    avail_ids: Sequence[str | int],
    avail_set: set[str | int],
) -> list[tuple[str | int, dict[str, Any] | None]]:
    """Build deterministic exploration candidate list combining explicit bindings and action IDs."""
    candidates: list[tuple[str | int, dict[str, Any] | None]] = []
    if candidate_bindings:
        candidates.extend(
            (aid, dict(prm) if prm else None) for aid, prm in candidate_bindings if aid in avail_set
        )
    for aid in avail_ids:
        if not any(c_aid == aid for c_aid, _ in candidates):
            candidates.append((aid, None))
    return candidates


def verify_or_evade_trajectory(
    *,
    hops: Sequence[PlanHop],
    ego: GridPos,
    shape: GridPos,
    move_acts: Sequence[tuple[str | int, dict[str, Any] | None, GridPos]],
    non_motion: Sequence[tuple[str | int, dict[str, Any] | None]],
    obstacles: set[GridPos],
    fatal_cells: set[GridPos],
    motion_vectors: Mapping[tuple[str | int, str], GridPos],
    param_key_fn: Any,
    is_trajectory_safe_fn: Any,
    is_step_safe_fn: Any,
) -> list[PlanHop] | None:
    """Validate a planned hop sequence against dynamic threat cones or substitute an evasion."""
    H, W = shape
    mr, mc = ego
    traj_pts: list[GridPos] = [(mr, mc)]
    tr_r, tr_c = mr, mc
    for aid, prm, _ in hops:
        vec = motion_vectors.get((aid, param_key_fn(prm)))
        if vec is None:
            break
        tr_r += vec[0]
        tr_c += vec[1]
        traj_pts.append((tr_r, tr_c))

    if is_trajectory_safe_fn(shape, traj_pts):
        return list(hops)

    for aid_s, prm_s, (dr_s, dc_s) in move_acts:
        nr_s, nc_s = mr + dr_s, mc + dc_s
        if (
            0 <= nr_s < H
            and 0 <= nc_s < W
            and (nr_s, nc_s) not in obstacles
            and (nr_s, nc_s) not in fatal_cells
            and is_step_safe_fn(shape, (mr, mc), (nr_s, nc_s))
        ):
            return [(aid_s, prm_s, "cone_evade")]

    if non_motion:
        return [(non_motion[0][0], non_motion[0][1], "cone_wait")]
    return None


def assimilate_continuous_controller(
    *,
    prev_facts: Mapping[str, Any],
    curr_facts: Mapping[str, Any],
    action_id: str | int,
    params: Mapping[str, Any] | None,
    actuator_bounds: Mapping[str | int, Mapping[str, Any]],
    ilqr_planner: Any,
    general_mpc: Any,
    continuous_ctrl: Any,
) -> bool:
    """Assimilate one continuous transition into the active iLQR, general-MPC, or kinematic model."""
    if not actuator_bounds or not params:
        return False
    b_act = actuator_bounds.get(action_id, {})
    if extract_se3_pose(curr_facts) is not None:
        return bool(
            ilqr_planner.assimilate(
                prev_facts=prev_facts,
                curr_facts=curr_facts,
                action_id=action_id,
                params=params,
                bounds_map=actuator_bounds,
            )
        )
    if should_use_general_mpc(curr_facts, {action_id: b_act}):
        moved = bool(
            general_mpc.assimilate(
                prev_facts=prev_facts,
                curr_facts=curr_facts,
                action_id=action_id,
                params=params,
                bounds_map=actuator_bounds,
            )
        )
        if ilqr_planner.assimilate(
            prev_facts=prev_facts,
            curr_facts=curr_facts,
            action_id=action_id,
            params=params,
            bounds_map=actuator_bounds,
        ):
            return True
        return moved
    return bool(
        continuous_ctrl.assimilate(
            prev_facts=prev_facts,
            curr_facts=curr_facts,
            action_id=action_id,
            params=params,
            bounds_map=actuator_bounds,
        )
    )
