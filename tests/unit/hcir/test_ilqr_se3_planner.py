"""Tests for domain-blind IterativeLQRPlanner (Class-2 feedback stabilization & 3D SE(3))."""

from __future__ import annotations

import math

import numpy as np

from hbllm.hcir.planning.stabilization_ilqr import rotation_matrix_zyx
from hbllm.hcir.planning.universal import ActionSchema, GoalSpec, SymbolicObservation
from hbllm.hcir.world.autonomous_epistemic_engine import AutonomousEpistemicEngine
from hbllm.hcir.world.percept import ActuatorSchema


def test_ilqr_stabilizes_unstable_inverted_system() -> None:
    """Core identifies unstable second-order dynamics online and stabilizes equilibrium via iLQR."""
    engine = AutonomousEpistemicEngine(enable_logging=False, seed=2)
    # Unstable linearized inverted-cart system (eigenvalue > 1 without feedback)
    dt = 0.05
    theta, dtheta, x_pos, dx = 0.08, 0.0, 0.0, 0.0
    bounds = {"u_0": (-4.0, 4.0)}
    schema = ActuatorSchema(actuator_id="ctrl", kind="continuous", bounds=bounds)
    act_schema = ActionSchema(
        action_id="ctrl", action_type="continuous", params_schema={"bounds": dict(bounds)}
    )

    branches: set[str] = set()
    last_action = None
    last_params = None

    for _step in range(80):
        obs = SymbolicObservation(
            facts={"state_vec": [round(x_pos, 5), round(theta, 5), round(dx, 5), round(dtheta, 5)]},
            available_actions=(act_schema,),
            goals=(
                GoalSpec(
                    goal_id="balance",
                    target_facts={
                        "target_indices": [1, 3, 0, 2],
                        "target_vec": [0.0, 0.0, 0.0, 0.0],
                        "state_weights": [25.0, 2.5, 0.5, 0.1],
                    },
                ),
            ),
            goal_distance=abs(theta),
            metadata={"control_mode": "stabilize"},
            actuators=(schema,),
        )
        if last_action is not None:
            engine.last_action_params = last_params
        act, meta = engine.step(obs)
        branches.add(str(meta.get("branch")))
        prm = dict(meta.get("params") or {})
        last_action = act
        last_params = prm
        u = float(prm.get("u_0", 0.0))

        # Euler integration of true unstable nonlinear cart-pole dynamics
        ddtheta = 15.0 * math.sin(theta) - 2.2 * u * math.cos(theta) - 0.1 * dtheta
        ddx = u - 0.15 * dx
        dtheta += ddtheta * dt
        theta += dtheta * dt
        dx += ddx * dt
        x_pos += dx * dt
        assert abs(theta) < 0.8, f"Unstable system fell at step {_step}: theta={theta:.3f}"

    assert "ilqr_feedback_stabilization" in branches
    assert abs(theta) < 0.25


def test_se3_hover_and_waypoint_flight_with_yaw_rotation() -> None:
    """Core learns 3D SE(3) attitude-thrust coupling under non-zero yaw and tracks 3D target."""
    engine = AutonomousEpistemicEngine(enable_logging=False, seed=5)
    pos = np.array([0.0, 0.0, 0.5], dtype=float)
    vel = np.array([0.0, 0.0, 0.0], dtype=float)
    roll, pitch, yaw = 0.0, 0.0, 0.9  # Non-zero yaw tests SE(3) body-frame invariance
    goal = np.array([1.5, 1.2, 2.0], dtype=float)

    bounds = {
        "u_0": (-4.0, 4.0),  # collective thrust delta
        "u_1": (-0.3, 0.3),  # roll cmd
        "u_2": (-0.3, 0.3),  # pitch cmd
        "u_3": (-0.4, 0.4),  # yaw rate cmd
    }
    schema = ActuatorSchema(actuator_id="flight", kind="continuous", bounds=bounds)
    act_schema = ActionSchema(
        action_id="flight", action_type="continuous", params_schema={"bounds": dict(bounds)}
    )
    dt = 0.1
    last_action = None
    last_params = None
    init_dist = float(np.linalg.norm(goal - pos))

    for _step in range(60):
        obs = SymbolicObservation(
            facts={
                "agent_x": round(float(pos[0]), 5),
                "agent_y": round(float(pos[1]), 5),
                "agent_z": round(float(pos[2]), 5),
                "agent_roll": round(roll, 5),
                "agent_pitch": round(pitch, 5),
                "agent_yaw": round(yaw, 5),
                "agent_vx": round(float(vel[0]), 5),
                "agent_vy": round(float(vel[1]), 5),
                "agent_vz": round(float(vel[2]), 5),
                "goal_x": float(goal[0]),
                "goal_y": float(goal[1]),
                "goal_z": float(goal[2]),
            },
            available_actions=(act_schema,),
            goals=(
                GoalSpec(
                    goal_id="fly_3d",
                    target_facts={
                        "agent_x": float(goal[0]),
                        "agent_y": float(goal[1]),
                        "agent_z": float(goal[2]),
                        "agent_yaw": 0.9,
                    },
                ),
            ),
            goal_distance=float(np.linalg.norm(goal - pos)),
            actuators=(schema,),
        )
        if last_action is not None:
            engine.last_action_params = last_params
        act, meta = engine.step(obs)
        prm = dict(meta.get("params") or {})
        last_action = act
        last_params = prm

        # True nonlinear SE(3) rigid-body physics around hover thrust g=9.81
        thrust = 9.81 + float(prm.get("u_0", 0.0))
        roll = 0.55 * roll + 0.45 * float(prm.get("u_1", 0.0))
        pitch = 0.55 * pitch + 0.45 * float(prm.get("u_2", 0.0))
        yaw += float(prm.get("u_3", 0.0)) * dt
        rot = rotation_matrix_zyx(roll, pitch, yaw)
        acc = (
            rot @ np.array([0.0, 0.0, thrust], dtype=float)
            - np.array([0.0, 0.0, 9.81])
            - 0.35 * vel
        )
        vel = vel + acc * dt
        pos = pos + vel * dt

    final_dist = float(np.linalg.norm(goal - pos))
    assert final_dist < 0.45 * init_dist, (
        f"3D SE(3) craft failed to converge: {init_dist:.2f} -> {final_dist:.2f}"
    )
