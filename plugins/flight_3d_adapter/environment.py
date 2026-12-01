"""6-DoF SE(3) Rigid-Body Quadrotor Physics Simulator (hover, 3D waypoints, wind gusts)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from hbllm.hcir.planning.spatiotemporal import wrap_angle_rad
from hbllm.hcir.planning.stabilization_ilqr import rotation_matrix_zyx


@dataclass(frozen=True)
class BoxActionSpace:
    low: np.ndarray
    high: np.ndarray


class Quadrotor3DSimulator:
    """Nonlinear 6-DoF SE(3) quadrotor environment supporting hover and multi-waypoint 3D flight."""

    def __init__(
        self,
        *,
        task: str = "waypoints",
        max_steps: int = 160,
        wind_std: float = 0.2,
        dt: float = 0.08,
    ) -> None:
        self.task = str(task)
        self.max_steps = int(max_steps)
        self.wind_std = float(wind_std)
        self.dt = float(dt)
        self.action_space = BoxActionSpace(
            low=np.array([-4.5, -0.35, -0.35, -0.8], dtype=np.float32),
            high=np.array([4.5, 0.35, 0.35, 0.8], dtype=np.float32),
        )
        self.pos = np.zeros(3, dtype=float)
        self.vel = np.zeros(3, dtype=float)
        self.roll = 0.0
        self.pitch = 0.0
        self.yaw = 0.0
        self.waypoints: list[tuple[float, float, float]] = []
        self.wp_idx = 0
        self.steps = 0
        self.trajectory: list[tuple[float, float, float]] = []
        self._rng = np.random.default_rng(0)

    def reset(self, *, seed: int = 0) -> tuple[dict[str, Any], dict[str, Any]]:
        self._rng = np.random.default_rng(seed)
        self.steps = 0
        self.wp_idx = 0
        self.vel = np.zeros(3, dtype=float)
        self.roll = 0.0
        self.pitch = 0.0
        self.yaw = float(self._rng.uniform(-math.pi, math.pi))
        if self.task == "hover":
            self.pos = np.array([0.5, -0.4, 1.0], dtype=float)
            self.waypoints = [(0.0, 0.0, 2.5)]
        else:
            self.pos = np.array([0.0, 0.0, 1.0], dtype=float)
            self.waypoints = [
                (2.0, 1.5, 2.5),
                (-1.0, 3.0, 3.0),
                (-2.0, 0.0, 2.0),
            ]
        self.trajectory = [tuple(float(v) for v in self.pos)]
        return self._state_dict(), self._info(reached=False, crashed=False)

    @property
    def current_goal(self) -> tuple[float, float, float]:
        return self.waypoints[min(self.wp_idx, len(self.waypoints) - 1)]

    def _state_dict(self) -> dict[str, Any]:
        return {
            "pos": self.pos.copy(),
            "vel": self.vel.copy(),
            "rpy": (self.roll, self.pitch, self.yaw),
            "goal": self.current_goal,
            "wp_idx": self.wp_idx,
            "total_wps": len(self.waypoints),
        }

    def _info(self, *, reached: bool, crashed: bool) -> dict[str, Any]:
        gx, gy, gz = self.current_goal
        dist = float(math.dist(self.pos.tolist(), [gx, gy, gz]))
        return {
            "goal_dist": dist,
            "waypoints_cleared": self.wp_idx,
            "total_waypoints": len(self.waypoints),
            "success": reached,
            "crashed": crashed,
        }

    def step(self, action: np.ndarray) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        u = np.clip(
            np.asarray(action, dtype=float).ravel(), self.action_space.low, self.action_space.high
        )
        thrust = 9.81 + float(u[0])
        self.roll = 0.55 * self.roll + 0.45 * float(u[1])
        self.pitch = 0.55 * self.pitch + 0.45 * float(u[2])
        self.yaw = wrap_angle_rad(self.yaw + float(u[3]) * self.dt)

        rot = rotation_matrix_zyx(self.roll, self.pitch, self.yaw)
        wind = self._rng.normal(0.0, self.wind_std, size=3) if self.wind_std > 0 else np.zeros(3)
        acc = (
            rot @ np.array([0.0, 0.0, thrust], dtype=float)
            - np.array([0.0, 0.0, 9.81], dtype=float)
            - 0.35 * self.vel
            + wind
        )
        self.vel = self.vel + acc * self.dt
        self.pos = self.pos + self.vel * self.dt
        self.steps += 1
        self.trajectory.append(tuple(float(v) for v in self.pos))

        gx, gy, gz = self.current_goal
        dist = float(math.dist(self.pos.tolist(), [gx, gy, gz]))
        if dist <= 0.65 and self.wp_idx < len(self.waypoints) - 1:
            self.wp_idx += 1

        crashed = bool(self.pos[2] <= 0.0 or abs(self.roll) > 1.2 or abs(self.pitch) > 1.2)
        reached = bool(self.wp_idx == len(self.waypoints) - 1 and dist <= 0.75)
        terminated = crashed or (reached and self.task != "hover")
        truncated = self.steps >= self.max_steps
        reward = (
            (-dist - 0.05 * float(np.linalg.norm(self.vel)))
            + (25.0 if reached else 0.0)
            - (25.0 if crashed else 0.0)
        )
        return (
            self._state_dict(),
            reward,
            terminated,
            truncated,
            self._info(reached=reached, crashed=crashed),
        )


__all__ = ["Quadrotor3DSimulator"]
