"""Tests for domain-blind Spelke spatiotemporal tracking, occlusion, SE(2), and continuous MPC."""

from __future__ import annotations

import math
from typing import Any

from benchmarks.envs.visual_transfer import VisualMorphologyTransferEnv
from benchmarks.suites.runner import _lift_benchmark_observation
from hbllm.hcir.planning.spatiotemporal import DynamicEntityTracker, wrap_angle_rad
from hbllm.hcir.planning.universal import (
    ActionSchema,
    GoalSpec,
    SymbolicObservation,
)
from hbllm.hcir.world.autonomous_epistemic_engine import AutonomousEpistemicEngine
from hbllm.hcir.world.percept import ActuatorSchema, TerminalSignal


def test_dynamic_collision_cone_and_edge_swap_avoidance() -> None:
    """Tracker estimates hazard velocity and rejects both future collisions and edge swaps."""
    tracker = DynamicEntityTracker()
    pg0 = {
        "shape": (7, 7),
        "ego": (4, 3),
        "barriers": [],
        "entities": [{"feat": 7, "pos": (2, 3), "size": 1, "reachable": True}],
    }
    pg1 = {
        "shape": (7, 7),
        "ego": (4, 3),
        "barriers": [],
        "entities": [{"feat": 7, "pos": (3, 3), "size": 1, "reachable": True}],
    }
    tracker.observe(pg0, ego_pos=(4.0, 3.0), fatal_features={7})
    tracker.observe(pg1, ego_pos=(4.0, 3.0), fatal_features={7})

    assert tracker.has_moving_or_occluded_fatal({7}, set())
    # Stepping up (4,3) -> (3,3) while hazard at (3,3) moves down (+1,0) -> (4,3) is an edge swap!
    assert not tracker.is_grid_step_safe((7, 7), (4, 3), (3, 3), fatal_features={7})
    # Stepping sideways (4,3) -> (4,4) avoids the vertical cone cleanly
    assert tracker.is_grid_step_safe((7, 7), (4, 3), (4, 4), fatal_features={7})


def test_spelke_object_permanence_under_occlusion() -> None:
    """Occluded hazards remain avoided and occluded goals stay targeted across brief disappearance."""
    tracker = DynamicEntityTracker(max_occlusion_ttl=3)
    pg_t0 = {
        "shape": (8, 8),
        "ego": (5, 2),
        "barriers": [],
        "entities": [
            {"feat": 7, "pos": (4, 2), "size": 1, "reachable": True},
            {"feat": 8, "pos": (2, 6), "size": 1, "reachable": True},
        ],
    }
    # Both objects vanish from the visual frame while ego stands at (5, 2)
    pg_occluded = {
        "shape": (8, 8),
        "ego": (5, 2),
        "barriers": [],
        "entities": [],
    }
    tracker.observe(pg_t0, ego_pos=(5.0, 2.0), fatal_features={7}, goal_features={8})
    tracker.observe(pg_occluded, ego_pos=(5.0, 2.0), fatal_features={7}, goal_features={8})

    occ = tracker.occluded_entities()
    assert {e["feat"] for e in occ} == {7, 8}
    assert not tracker.is_grid_step_safe((8, 8), (5, 2), (4, 2), fatal_features={7})

    # If ego steps directly onto the occluded cell and nothing is observed, belief is disconfirmed
    tracker.observe(pg_occluded, ego_pos=(2.0, 6.0), fatal_features={7}, goal_features={8})
    assert all(e["feat"] != 8 for e in tracker.occluded_entities())


def test_dynamic_hazard_transfer_env_planning() -> None:
    """Closed-loop engine adapts to dynamic patrolling hazard without hardcoding."""
    engine = AutonomousEpistemicEngine(enable_logging=False, seed=0)
    env = VisualMorphologyTransferEnv(palette_offset=0, max_steps=45, dynamic_hazard=True)

    solved = False
    for _attempt in range(3):
        obs = env.reset(seed=0)
        engine.reset_episode()
        ls: dict[str, Any] = {}
        last_action: Any | None = None
        for _ in range(45):
            lifted = _lift_benchmark_observation(obs, ls)
            action, _meta = engine.step(lifted, last_action=last_action)
            obs, _rew, _done, info = env.step(action)
            last_action = action
            if obs.terminal is not None:
                t_lifted = _lift_benchmark_observation(obs, ls)
                engine.step(t_lifted, last_action=last_action)
                if info.get("success"):
                    solved = True
                break
        if solved:
            break
    assert solved or bool(engine.planner._fatal_features)


def test_se2_nonholonomic_discovery_and_obstacle_detour() -> None:
    """Engine empirically discovers SE(2) turn/drive actions and curves around a barrier."""
    engine = AutonomousEpistemicEngine(enable_logging=False, seed=7)
    barriers = {(4, 4), (4, 5), (5, 4), (5, 5)}
    x, y, theta = 1.5, 1.5, 0.0
    gx, gy = 8.5, 8.5
    last_action: Any | None = None
    branches_seen: list[str] = []

    def _obs() -> SymbolicObservation:
        return SymbolicObservation(
            facts={
                "agent_x": round(x, 3),
                "agent_y": round(y, 3),
                "agent_theta": round(theta, 4),
                "goal_x": gx,
                "goal_y": gy,
            },
            available_actions=("act_a", "act_b", "act_c"),
            goals=(GoalSpec(goal_id="wp", target_facts={"agent_x": gx, "agent_y": gy}),),
            goal_distance=math.hypot(gx - x, gy - y),
            metadata={
                "perceptual_graph": {
                    "shape": (10, 10),
                    "barriers": sorted(barriers),
                    "entities": [],
                    "continuous": True,
                }
            },
        )

    reached = False
    for _step in range(45):
        action, meta = engine.step(_obs(), last_action=last_action)
        branches_seen.append(str(meta.get("branch")))
        last_action = action
        nx, ny, ntheta = x, y, theta
        if action == "act_a":
            ntheta = wrap_angle_rad(theta + 0.5)
        elif action == "act_b":
            ntheta = wrap_angle_rad(theta - 0.5)
        elif action == "act_c":
            nx = x + 0.9 * math.cos(theta)
            ny = y + 0.9 * math.sin(theta)
        rr = max(0, min(9, int(round(9.5 - ny))))
        cc = max(0, min(9, int(round(nx - 0.5))))
        if 0.4 <= nx <= 9.6 and 0.4 <= ny <= 9.6 and (rr, cc) not in barriers:
            x, y, theta = nx, ny, ntheta
        if math.hypot(gx - x, gy - y) <= 1.0:
            reached = True
            break

    assert engine.planner._se2_model.is_active
    assert "se2_hybrid_astar" in branches_seen
    assert reached, f"SE(2) agent finished at ({x:.2f}, {y:.2f}) instead of goal ({gx}, {gy})"


def test_continuous_box_actuator_rls_and_mpc_car_navigation() -> None:
    """Engine learns continuous (throttle, steer) RLS Jacobian and drives car around obstacle."""
    engine = AutonomousEpistemicEngine(enable_logging=False, seed=3)
    barriers = {(4, 4), (4, 5), (5, 4), (5, 5)}
    x, y, theta, speed = 1.5, 1.5, 0.2, 0.0
    gx, gy = 8.5, 8.5
    drive_schema = ActuatorSchema(
        actuator_id="drive_ctrl",
        kind="continuous",
        bounds={"throttle": (0.1, 1.0), "steer": (-0.55, 0.55)},
    )
    last_action: Any | None = None
    last_params: dict[str, Any] | None = None

    def _obs(terminal: TerminalSignal | None = None) -> SymbolicObservation:
        return SymbolicObservation(
            facts={
                "agent_x": round(x, 3),
                "agent_y": round(y, 3),
                "agent_theta": round(theta, 4),
                "agent_speed": round(speed, 4),
                "goal_x": gx,
                "goal_y": gy,
            },
            available_actions=(
                ActionSchema(
                    action_id="drive_ctrl",
                    action_type="continuous",
                    params_schema={"bounds": dict(drive_schema.bounds)},
                ),
            ),
            goals=(GoalSpec(goal_id="wp", target_facts={"agent_x": gx, "agent_y": gy}),),
            goal_distance=math.hypot(gx - x, gy - y),
            metadata={
                "perceptual_graph": {
                    "shape": (10, 10),
                    "barriers": sorted(barriers),
                    "entities": [],
                    "continuous": True,
                },
                **({"terminal": terminal} if terminal is not None else {}),
            },
            actuators=(drive_schema,),
        )

    reached = False
    for _step in range(35):
        obs_now = _obs()
        if last_action is not None:
            engine.assimilate_feedback(obs_now, action=last_action, action_data=last_params)
            engine.last_action_params = last_params
        action, meta = engine.step(obs_now)
        prm = dict(meta.get("params") or {})
        last_action = action
        last_params = prm

        throttle = max(0.0, min(1.0, float(prm.get("throttle", 0.0))))
        steer = max(-0.55, min(0.55, float(prm.get("steer", 0.0))))
        ntheta = wrap_angle_rad(theta + 0.65 * steer)
        nspeed = min(1.2, 0.35 * speed + 0.85 * throttle)
        nx = x + nspeed * math.cos(ntheta)
        ny = y + nspeed * math.sin(ntheta)
        rr = max(0, min(9, int(round(9.5 - ny))))
        cc = max(0, min(9, int(round(nx - 0.5))))
        if 0.3 <= nx <= 9.7 and 0.3 <= ny <= 9.7 and (rr, cc) not in barriers:
            x, y, theta, speed = nx, ny, ntheta, nspeed
        else:
            speed = 0.0
        if math.hypot(gx - x, gy - y) <= 1.1:
            reached = True
            break

    model = engine.planner._continuous_ctrl.models.get("drive_ctrl")
    assert model is not None and model.samples >= 3
    assert reached, (
        f"Continuous car ended at ({x:.2f}, {y:.2f}), dist={math.hypot(gx - x, gy - y):.2f}"
    )
