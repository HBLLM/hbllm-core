"""Tests for domain-blind BilevelTAMPPlanner & ContinuousRRTStarPlanner (Class-4 TAMP)."""

from __future__ import annotations

import math

from hbllm.hcir.planning.tamp_rrt import (
    ContinuousRRTStarPlanner,
    ContinuousWorkspaceGeometry,
)
from hbllm.hcir.planning.universal import ActionSchema, GoalSpec, SymbolicObservation
from hbllm.hcir.world.autonomous_epistemic_engine import AutonomousEpistemicEngine
from hbllm.hcir.world.percept import ActuatorSchema


def test_rrt_star_navigates_continuous_u_maze_and_spheres() -> None:
    """RRT* finds collision-free smoothed corridor through narrow doorway & spherical pillars."""
    geom = ContinuousWorkspaceGeometry(
        bounds_xy=(0.0, 0.0, 20.0, 20.0),
        # Wall with a narrow gap near y=16..18 + large blocking circle around midpoint
        boxes=((9.0, 0.0, 10.2, 15.0),),
        spheres=((14.5, 13.0, 2.5),),
        clearance=0.4,
    )
    rrt = ContinuousRRTStarPlanner(seed=7)
    path = rrt.plan((2.0, 3.0), (17.0, 3.0), geom, max_iters=600)
    assert path is not None and len(path) >= 3
    for i in range(len(path) - 1):
        assert geom.segment_free(path[i], path[i + 1])
    # Must detour above y=15 wall gap
    assert max(p[1] for p in path) > 15.0


def test_bilevel_tamp_sequences_symbolic_operators_and_continuous_motion() -> None:
    """Engine combines symbolic preconditions with continuous RRT* + MPC across cluttered rooms."""
    engine = AutonomousEpistemicEngine(enable_logging=False, seed=0)
    geom_dict = {
        "bounds_xy": [0.0, 0.0, 20.0, 20.0],
        "boxes": [[9.0, 0.0, 10.2, 14.5]],
        "spheres": [[5.0, 8.0, 1.6]],
        "clearance": 0.4,
    }
    x, y, theta, speed = 2.0, 3.0, 0.5, 0.0
    holding: str | None = None
    placed = False
    item_xy = (4.5, 16.5)
    drop_xy = (16.5, 4.0)

    drive_bounds = {"throttle": (-1.0, 1.0), "steer": (-0.6, 0.6)}
    drive_act = ActionSchema(
        action_id="move", action_type="continuous", params_schema={"bounds": drive_bounds}
    )
    drive_schema = ActuatorSchema(actuator_id="move", kind="continuous", bounds=drive_bounds)

    branches: set[str] = set()
    last_action = None
    last_params = None

    for _ in range(95):
        ops = [
            {
                "op_id": "fetch_item",
                "action_id": "interact_pick",
                "preconditions": {"holding": None},
                "effects": {"holding": "obj_a"},
                "anchor_xy": list(item_xy),
                "anchor_radius": 1.3,
            },
            {
                "op_id": "deliver_item",
                "action_id": "interact_place",
                "preconditions": {"holding": "obj_a"},
                "effects": {"delivered": True},
                "anchor_xy": list(drop_xy),
                "anchor_radius": 1.3,
            },
        ]
        obs = SymbolicObservation(
            facts={
                "agent_x": round(x, 4),
                "agent_y": round(y, 4),
                "agent_theta": round(theta, 4),
                "agent_speed": round(speed, 4),
                "holding": holding,
                "delivered": placed,
            },
            available_actions=(drive_act, "interact_pick", "interact_place"),
            goals=(GoalSpec(goal_id="tamp_deliver", target_facts={"delivered": True}),),
            metadata={"continuous_obstacles": geom_dict, "symbolic_operators": ops},
            actuators=(drive_schema,),
        )
        if last_action is not None:
            engine.last_action_params = last_params
        act, meta = engine.step(obs)
        branches.add(str(meta.get("branch")))
        prm = dict(meta.get("params") or {})
        last_action, last_params = act, prm

        if act == "interact_pick" and holding is None:
            if math.hypot(x - item_xy[0], y - item_xy[1]) <= 1.3:
                holding = "obj_a"
        elif act == "interact_place" and holding == "obj_a":
            if math.hypot(x - drop_xy[0], y - drop_xy[1]) <= 1.3:
                placed = True
                break
        elif act == "move":
            thr = max(-1.0, min(1.0, float(prm.get("throttle", 0.0))))
            st = max(-0.6, min(0.6, float(prm.get("steer", 0.0))))
            theta = (theta + 0.45 * st + math.pi) % (2.0 * math.pi) - math.pi
            speed = max(-0.6, min(1.2, 0.5 * speed + 0.7 * thr))
            x += speed * math.cos(theta)
            y += speed * math.sin(theta)
            x = max(0.3, min(19.7, x))
            y = max(0.3, min(19.7, y))

    assert "tamp_bilevel_rrt_mpc" in branches
    assert "tamp_symbolic_action" in branches
    assert placed is True
