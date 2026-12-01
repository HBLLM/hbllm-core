"""Perception lifting from 6-DoF SE(3) quadrotor state into `SymbolicObservation`."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from hbllm.hcir.planning.universal import ActionSchema, GoalSpec, SymbolicObservation
from hbllm.hcir.world.percept import ActuatorSchema, TerminalSignal


class Flight3DPerceptionLifter:
    """Lifts 3D rigid-body SE(3) kinematics into domain-blind `SymbolicObservation`."""

    def lift(
        self,
        env: Any,
        raw_obs: Mapping[str, Any],
        *,
        info: Mapping[str, Any] | None = None,
        terminated: bool = False,
        truncated: bool = False,
        step_index: int = 0,
    ) -> SymbolicObservation:
        pos = np.asarray(raw_obs["pos"], dtype=float)
        vel = np.asarray(raw_obs["vel"], dtype=float)
        roll, pitch, yaw = raw_obs["rpy"]
        gx, gy, gz = raw_obs["goal"]

        lows = np.asarray(env.action_space.low, dtype=float).ravel()
        highs = np.asarray(env.action_space.high, dtype=float).ravel()
        bounds = {
            "thrust_delta": (float(lows[0]), float(highs[0])),
            "roll_cmd": (float(lows[1]), float(highs[1])),
            "pitch_cmd": (float(lows[2]), float(highs[2])),
            "yaw_rate": (float(lows[3]), float(highs[3])),
        }
        act_schema = ActuatorSchema(actuator_id="flight", kind="continuous", bounds=bounds)
        action_schema = ActionSchema(
            action_id="flight",
            action_type="continuous",
            params_schema={"bounds": dict(bounds)},
        )

        dist = float(math.dist(pos.tolist(), [float(gx), float(gy), float(gz)]))
        terminal: TerminalSignal | None = None
        if (info or {}).get("success"):
            terminal = TerminalSignal.SUCCESS
        elif (info or {}).get("crashed") or terminated:
            terminal = TerminalSignal.FAILURE
        elif truncated:
            terminal = TerminalSignal.TIMEOUT

        facts: dict[str, Any] = {
            "agent_x": round(float(pos[0]), 5),
            "agent_y": round(float(pos[1]), 5),
            "agent_z": round(float(pos[2]), 5),
            "agent_roll": round(float(roll), 5),
            "agent_pitch": round(float(pitch), 5),
            "agent_yaw": round(float(yaw), 5),
            "agent_vx": round(float(vel[0]), 5),
            "agent_vy": round(float(vel[1]), 5),
            "agent_vz": round(float(vel[2]), 5),
            "goal_x": round(float(gx), 5),
            "goal_y": round(float(gy), 5),
            "goal_z": round(float(gz), 5),
        }
        meta: dict[str, Any] = {"step": int(step_index), "control_mode": "stabilize"}
        if terminal is not None:
            meta["terminal"] = terminal

        return SymbolicObservation(
            facts=facts,
            available_actions=(action_schema,),
            goals=(
                GoalSpec(
                    goal_id="fly_waypoint_3d",
                    target_facts={
                        "agent_x": round(float(gx), 5),
                        "agent_y": round(float(gy), 5),
                        "agent_z": round(float(gz), 5),
                    },
                ),
            ),
            goal_distance=round(dist, 5),
            context_id="quadrotor_3d",
            metadata=meta,
            actuators=(act_schema,),
        )


__all__ = ["Flight3DPerceptionLifter"]
