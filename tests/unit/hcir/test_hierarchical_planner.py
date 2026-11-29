"""End-to-end tests for 4-layer HierarchicalPlannerCoordinator composition."""

from __future__ import annotations

import math
from typing import Any

from hbllm.hcir.planning.universal import ActionSchema, GoalSpec, SymbolicObservation
from hbllm.hcir.world.autonomous_epistemic_engine import AutonomousEpistemicEngine
from hbllm.hcir.world.percept import ActuatorSchema


def _make_vehicle_schemas() -> tuple[list[ActionSchema], tuple[ActuatorSchema, ...]]:
    bounds = {
        "steer": (-0.6, 0.6),
        "throttle": (0.0, 1.0),
        "brake": (0.0, 1.0),
    }
    act_cont = ActionSchema(
        action_id="drive_ctrl",
        action_type="continuous",
        params_schema={"bounds": dict(bounds)},
    )
    act_mode = ActionSchema(action_id="shift_drive", action_type="discrete")
    act_schema = ActuatorSchema(actuator_id="drive_ctrl", kind="continuous", bounds=bounds)
    return [act_cont, act_mode], (act_schema,)


def test_hybrid_route_traffic_signal_gear_and_3dof_vehicle() -> None:
    """Layer 1-4 compose gear precondition + stochastic stop gate + RRT* detour + 3-DoF MPC."""
    engine = AutonomousEpistemicEngine(enable_logging=False, seed=0)
    avail_acts, actuator_schemas = _make_vehicle_schemas()

    x, y, th, spd = 2.0, 3.0, 0.0, 0.0
    gear_active = False
    goal_xy = (14.0, 13.0)
    # Static box blocks direct diagonal from (6,6)->(10,10); RRT* must detour around it
    static_boxes = [(7.0, 6.0, 9.5, 9.5)]
    # Moving cross-traffic threat crossing (11.5, 10.5) leftward at y=10.5
    cross_x, cross_y, cross_vx = 13.5, 10.5, -0.35

    branches_seen: set[str] = set()
    shifted_early = False
    held_on_blocked_gate = False
    crossed_early = False

    def _in_box(px: float, py: float) -> bool:
        return any(bx0 <= px <= bx1 and by0 <= py <= by1 for bx0, by0, bx1, by1 in static_boxes)

    last_params: dict[str, Any] | None = None
    for step in range(95):
        gate_blocked = 8 <= step <= 20
        p_blocked = 0.88 if gate_blocked else 0.04
        c_rr = max(0, min(15, int(round(15.5 - cross_y))))
        c_cc = max(0, min(15, int(round(cross_x - 0.5))))

        obs = SymbolicObservation(
            facts={
                "agent_x": round(x, 4),
                "agent_y": round(y, 4),
                "agent_theta": round(th, 4),
                "speed": round(spd, 4),
                "drive_mode": "active" if gear_active else "park",
                "step": step,
            },
            available_actions=tuple(avail_acts),
            actuators=actuator_schemas,
            goals=(
                GoalSpec(
                    goal_id="route_target",
                    target_facts={
                        "drive_mode": "active",
                        "agent_x": goal_xy[0],
                        "agent_y": goal_xy[1],
                    },
                ),
            ),
            goal_distance=round(math.hypot(goal_xy[0] - x, goal_xy[1] - y), 3),
            metadata={
                "continuous_obstacles": {"boxes": static_boxes, "spheres": [], "clearance": 0.4},
                "waypoints": [(2.0, 3.0), (5.0, 6.0), (11.5, 10.5), goal_xy],
                "uncertain_gates": [
                    {"pos": [6.0, 6.0], "radius": 1.4, "p_blocked": p_blocked, "threshold": 0.35}
                ],
                "symbolic_operators": [
                    {
                        "op_id": "engage_drive_mode",
                        "action_id": "shift_drive",
                        "preconditions": {"drive_mode": "park"},
                        "effects": {"drive_mode": "active"},
                    }
                ],
                "fatal_features": [7],
                "perceptual_graph": {
                    "shape": (16, 16),
                    "ego": (max(0, min(15, int(15.5 - y))), max(0, min(15, int(x - 0.5)))),
                    "barriers": [],
                    "continuous": True,
                    "entities": [
                        {
                            "id": "cross_agent",
                            "feat": 7,
                            "pos": (c_rr, c_cc),
                            "size": 1,
                            "radius": 0.9,
                            "reachable": True,
                        }
                    ],
                },
            },
        )
        engine.last_action_params = last_params
        act, meta = engine.step(obs)
        branch = str(meta.get("branch"))
        branches_seen.add(branch)
        prm = dict(meta.get("params") or {}) if meta.get("params") else None
        last_params = prm

        if act == "shift_drive":
            gear_active = True
            shifted_early = True
        elif act == "drive_ctrl" and prm is not None and gear_active:
            steer = max(-0.6, min(0.6, float(prm.get("steer", 0.0))))
            thr = max(0.0, min(1.0, float(prm.get("throttle", 0.0))))
            brk = max(0.0, min(1.0, float(prm.get("brake", 0.0))))
            spd = max(0.0, min(1.8, spd + 0.55 * thr - 0.85 * brk - 0.08 * spd))
            th = (th + 0.45 * steer * min(1.2, max(0.25, spd)) + math.pi) % (
                2.0 * math.pi
            ) - math.pi
            nx = max(0.4, min(15.6, x + spd * 0.65 * math.cos(th)))
            ny = max(0.4, min(15.6, y + spd * 0.65 * math.sin(th)))
            if not _in_box(nx, ny):
                x, y = nx, ny
            else:
                spd = 0.0

        if gate_blocked and branch == "hierarchical_belief_stop_hold":
            held_on_blocked_gate = True
            if math.hypot(x - 6.0, y - 6.0) < 0.7:
                crossed_early = True

        cross_x += cross_vx
        if cross_x < 1.0:
            cross_x = 14.5

        if math.hypot(goal_xy[0] - x, goal_xy[1] - y) <= 1.8 and gear_active:
            break

    assert shifted_early
    assert held_on_blocked_gate
    assert not crossed_early
    assert (
        "tamp_bilevel_rrt_mpc" in branches_seen
        or "hierarchical_tamp_rrt_mpc" in branches_seen
        or "hierarchical_route_rrt_mpc" in branches_seen
    )
    assert math.hypot(goal_xy[0] - x, goal_xy[1] - y) <= 2.2


def test_unknown_item_active_frontier_search_then_tamp_suppression() -> None:
    """When prerequisite anchor is unknown/occluded, frontier exploration finds it then TAMP finishes."""
    engine = AutonomousEpistemicEngine(enable_logging=False, seed=1)
    bounds = {"vx": (-1.0, 1.0), "vy": (-1.0, 1.0)}
    act_move = ActionSchema(
        action_id="move", action_type="continuous", params_schema={"bounds": bounds}
    )
    act_acq = ActionSchema(action_id="acquire", action_type="discrete")
    act_apply = ActionSchema(action_id="apply", action_type="discrete")
    actuator_schemas = (ActuatorSchema(actuator_id="move", kind="continuous", bounds=bounds),)

    # Wall dividing bottom/top except gap on right (x in [11, 15])
    boxes = [(0.5, 6.8, 10.8, 8.2)]
    hidden_item_xy = (3.5, 11.5)
    target_xy = (13.0, 11.5)
    x, y = 4.0, 3.0
    discovered = False
    acquired = False
    cleared = False
    branches_seen: set[str] = set()

    def _free(px: float, py: float) -> bool:
        if not (0.5 <= px <= 15.5 and 0.5 <= py <= 15.5):
            return False
        return not any(bx0 <= px <= bx1 and by0 <= py <= by1 for bx0, by0, bx1, by1 in boxes)

    last_params: dict[str, Any] | None = None
    for step in range(90):
        if math.hypot(hidden_item_xy[0] - x, hidden_item_xy[1] - y) <= 5.5:
            discovered = True

        ops = [
            {
                "op_id": "acquire_required_tool",
                "action_id": "acquire",
                "anchor_xy": list(hidden_item_xy) if discovered else None,
                "anchor_radius": 1.6,
                "requires_anchor": True,
                "preconditions": {"item_acquired": False},
                "effects": {"item_acquired": True},
            },
            {
                "op_id": "resolve_target_hazard",
                "action_id": "apply",
                "anchor_xy": list(target_xy),
                "anchor_radius": 1.6,
                "preconditions": {"item_acquired": True, "target_cleared": False},
                "effects": {"target_cleared": True},
            },
        ]
        obs = SymbolicObservation(
            facts={
                "agent_x": round(x, 4),
                "agent_y": round(y, 4),
                "speed": 0.6,
                "item_acquired": acquired,
                "target_cleared": cleared,
                "step": step,
            },
            available_actions=(act_move, act_acq, act_apply),
            actuators=actuator_schemas,
            goals=(
                GoalSpec(
                    goal_id="clear_target",
                    target_facts={
                        "target_cleared": True,
                        "agent_x": target_xy[0],
                        "agent_y": target_xy[1],
                    },
                ),
            ),
            goal_distance=0.0
            if cleared
            else round(math.hypot(target_xy[0] - x, target_xy[1] - y), 2),
            metadata={
                "continuous_obstacles": {"boxes": boxes, "spheres": [], "clearance": 0.4},
                "frontiers": [(12.5, 4.0), (12.5, 11.5), (3.5, 11.5)],
                "symbolic_operators": ops,
                "perceptual_graph": {
                    "shape": (16, 16),
                    "ego": (max(0, min(15, int(15.5 - y))), max(0, min(15, int(x - 0.5)))),
                    "barriers": [],
                    "continuous": True,
                },
            },
        )
        engine.last_action_params = last_params
        act, meta = engine.step(obs)
        branches_seen.add(str(meta.get("branch")))
        prm = dict(meta.get("params") or {}) if meta.get("params") else None
        last_params = prm

        if (
            act == "acquire"
            and discovered
            and math.hypot(hidden_item_xy[0] - x, hidden_item_xy[1] - y) <= 1.8
        ):
            acquired = True
        elif act == "apply" and acquired and math.hypot(target_xy[0] - x, target_xy[1] - y) <= 1.8:
            cleared = True
            break
        elif act == "move" and prm is not None:
            vx = max(-1.0, min(1.0, float(prm.get("vx", 0.0))))
            vy = max(-1.0, min(1.0, float(prm.get("vy", 0.0))))
            nx, ny = x + 0.9 * vx, y + 0.9 * vy
            if _free(nx, ny):
                x, y = nx, ny

    assert "hierarchical_frontier_localization" in branches_seen
    assert discovered
    assert acquired
    assert cleared


def test_layer1_scheduler_drives_layer3_and_layer4_execution() -> None:
    """Layer 1 MILP task assignment sets ego's goal, which RRT* + MPC execute physically."""
    engine = AutonomousEpistemicEngine(enable_logging=False, seed=0)
    bounds = {"vx": (-1.0, 1.0), "vy": (-1.0, 1.0)}
    act_move = ActionSchema(
        action_id="move", action_type="continuous", params_schema={"bounds": bounds}
    )
    actuator_schemas = (ActuatorSchema(actuator_id="move", kind="continuous", bounds=bounds),)

    x, y = 2.0, 2.0
    assigned_goal = (9.0, 9.0)
    last_params: dict[str, Any] | None = None
    branches_seen: set[str] = set()

    for step in range(35):
        obs = SymbolicObservation(
            facts={"agent_x": round(x, 4), "agent_y": round(y, 4), "speed": 0.5, "step": step},
            available_actions=(act_move,),
            actuators=actuator_schemas,
            goals=(GoalSpec(goal_id="ego_task", target_facts={"agent_x": 2.0, "agent_y": 2.0}),),
            metadata={
                "ego_unit_id": "u_ego",
                "scheduling_problem": {
                    "time_now": float(step),
                    "travel_speed": 2.0,
                    "units": [
                        {"unit_id": "u_ego", "capacity": 5.0, "available_at": 0.0, "pos": [x, y]}
                    ],
                    "tasks": [
                        {
                            "task_id": "task_alpha",
                            "demand": 3.0,
                            "duration": 1.0,
                            "earliest": 0.0,
                            "deadline": 40.0,
                            "utility": 10.0,
                            "pos": list(assigned_goal),
                        }
                    ],
                },
                "continuous_obstacles": {
                    "boxes": [(4.5, 4.5, 6.0, 6.0)],
                    "spheres": [],
                    "clearance": 0.35,
                },
                "perceptual_graph": {
                    "shape": (12, 12),
                    "ego": (9, 2),
                    "barriers": [],
                    "continuous": True,
                },
            },
        )
        engine.last_action_params = last_params
        act, meta = engine.step(obs)
        branches_seen.add(str(meta.get("branch")))
        prm = dict(meta.get("params") or {}) if meta.get("params") else None
        last_params = prm
        if act == "move" and prm is not None:
            x += 0.9 * max(-1.0, min(1.0, float(prm.get("vx", 0.0))))
            y += 0.9 * max(-1.0, min(1.0, float(prm.get("vy", 0.0))))
        if math.hypot(assigned_goal[0] - x, assigned_goal[1] - y) <= 1.2:
            break

    assert (
        "hierarchical_constrained_mpc" in branches_seen
        or "hierarchical_tamp_rrt_mpc" in branches_seen
        or "tamp_bilevel_rrt_mpc" in branches_seen
    )
    assert math.hypot(assigned_goal[0] - x, assigned_goal[1] - y) <= 1.5


def test_speed_limit_only_constraint_holds_at_start() -> None:
    """A speed_limit-only tail constraint must still emit a hold plan at start_xy."""
    from hbllm.hcir.planning.hierarchical import HierarchicalPlannerCoordinator
    from hbllm.hcir.planning.resource_scheduler import TemporalResourceScheduler
    from hbllm.hcir.planning.tamp_rrt import BilevelTAMPPlanner

    coord = HierarchicalPlannerCoordinator()
    obs = SymbolicObservation(
        facts={"agent_x": 3.0, "agent_y": 4.0},
        available_actions=(),
        metadata={"speed_limit": 1.5},
    )
    decision = coord.plan_step(
        observation=obs,
        pg=None,
        pose=(3.0, 4.0, 0.0, 0.0),
        avail_ids=(),
        avail_set=set(),
        has_continuous_actuators=True,
        scheduler=TemporalResourceScheduler(),
        tamp_planner=BilevelTAMPPlanner(),
        threats=(),
        goal_xy=None,
    )
    assert decision is not None
    assert decision.branch == "hierarchical_constrained_mpc"
    assert decision.goal_xy == (3.0, 4.0)
    assert decision.speed_limit == 1.5
