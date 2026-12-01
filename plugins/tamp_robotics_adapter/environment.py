"""Continuous Cluttered Multi-Room Mobile Manipulation TAMP Simulator."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from hbllm.hcir.planning.tamp_rrt import ContinuousWorkspaceGeometry


@dataclass(frozen=True)
class ContinuousBoxSpace:
    low: np.ndarray
    high: np.ndarray


class ClutteredMultiRoomTAMPEnv:
    """2D continuous non-holonomic mobile robot in multi-room TAMP tasks with walls, gates & pillars."""

    def __init__(self, *, tier: int = 1, max_steps: int = 160) -> None:
        self.tier = int(tier)
        self.max_steps = int(max_steps)
        self.action_space = ContinuousBoxSpace(
            low=np.array([-1.0, -0.6], dtype=np.float32),
            high=np.array([1.0, 0.6], dtype=np.float32),
        )
        self.x = 2.0
        self.y = 3.0
        self.theta = 0.0
        self.speed = 0.0
        self.steps = 0
        self.collisions = 0
        self.holding: str | None = None
        self.delivered_count = 0
        self.total_items = 1
        self.gate_open = True
        self.boxes: list[tuple[float, float, float, float]] = []
        self.spheres: list[tuple[float, float, float]] = []
        self.items: list[tuple[str, tuple[float, float]]] = []
        self.switch_xy: tuple[float, float] | None = None
        self.drop_xy = (16.5, 4.0)
        self.trajectory: list[tuple[float, float]] = []
        self.reset(seed=0)

    def reset(self, *, seed: int = 0) -> tuple[dict[str, Any], dict[str, Any]]:
        rng = np.random.default_rng(seed)
        self.x = 2.0 + float(rng.uniform(-0.3, 0.3))
        self.y = 3.0 + float(rng.uniform(-0.3, 0.3))
        self.theta = float(rng.uniform(-0.3, 0.3))
        self.speed = 0.0
        self.steps = 0
        self.collisions = 0
        self.holding = None
        self.delivered_count = 0
        self.drop_xy = (16.5, 4.0)
        self.trajectory = [(self.x, self.y)]

        if self.tier == 1:
            self.gate_open = True
            self.switch_xy = None
            self.boxes = [(9.0, 0.0, 10.2, 14.5)]
            self.spheres = [(5.0, 8.5, 1.5), (14.5, 11.5, 1.7)]
            self.items = [("item_a", (4.5, 16.5))]
        elif self.tier == 2:
            self.gate_open = False
            self.switch_xy = (3.5, 16.5)
            # Hallway gate blocks y=14.5..20.0 until switch toggled
            self.boxes = [(9.0, 0.0, 10.2, 14.5), (9.0, 14.5, 10.2, 20.0)]
            self.spheres = [(5.5, 9.5, 1.5), (14.5, 11.0, 1.6)]
            self.items = [("item_a", (16.0, 16.5))]
        else:
            self.gate_open = True
            self.switch_xy = None
            self.boxes = [(9.0, 0.0, 10.2, 14.0)]
            self.spheres = [(4.8, 8.0, 1.4), (14.2, 10.5, 1.6), (13.0, 16.2, 1.2)]
            self.items = [("item_a", (4.2, 16.5)), ("item_b", (16.5, 16.5))]

        self.total_items = len(self.items)
        return self._obs(), self._info(won=False)

    def active_boxes(self) -> list[tuple[float, float, float, float]]:
        if self.tier == 2 and self.gate_open:
            return [self.boxes[0]]
        return list(self.boxes)

    def _geometry(self) -> ContinuousWorkspaceGeometry:
        return ContinuousWorkspaceGeometry(
            bounds_xy=(0.0, 0.0, 20.0, 20.0),
            spheres=tuple(self.spheres),
            boxes=tuple(self.active_boxes()),
            clearance=0.35,
        )

    def _target_count(self) -> int:
        return int(self.total_items)

    def _obs(self) -> dict[str, Any]:
        return {
            "x": self.x,
            "y": self.y,
            "theta": self.theta,
            "speed": self.speed,
            "holding": self.holding,
            "delivered": self.delivered_count >= self._target_count(),
            "delivered_count": self.delivered_count,
            "remaining_items": list(self.items),
            "gate_open": self.gate_open,
            "switch_xy": self.switch_xy,
            "drop_xy": self.drop_xy,
            "boxes": self.active_boxes(),
            "spheres": list(self.spheres),
        }

    def _info(self, *, won: bool) -> dict[str, Any]:
        return {
            "success": won,
            "delivered": self.delivered_count,
            "collisions": self.collisions,
        }

    def step(
        self, action_id: str | int, params: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        self.steps += 1
        reward = -0.05

        if action_id == "toggle_gate" and self.switch_xy is not None:
            if math.hypot(self.x - self.switch_xy[0], self.y - self.switch_xy[1]) <= 1.4:
                self.gate_open = True
                reward += 2.0
        elif action_id == "interact_pick" and self.holding is None and self.items:
            for idx, (iid, (ix, iy)) in enumerate(self.items):
                if math.hypot(self.x - ix, self.y - iy) <= 1.4:
                    self.holding = iid
                    self.items.pop(idx)
                    reward += 5.0
                    break
        elif action_id == "interact_place" and self.holding is not None:
            if math.hypot(self.x - self.drop_xy[0], self.y - self.drop_xy[1]) <= 1.4:
                self.holding = None
                self.delivered_count += 1
                reward += 15.0
        elif action_id == "move":
            thr = max(-1.0, min(1.0, float((params or {}).get("throttle", 0.0))))
            st = max(-0.6, min(0.6, float((params or {}).get("steer", 0.0))))
            self.theta = (self.theta + 0.45 * st + math.pi) % (2.0 * math.pi) - math.pi
            self.speed = max(-0.6, min(1.15, 0.45 * self.speed + 0.7 * thr))
            nx = self.x + self.speed * math.cos(self.theta)
            ny = self.y + self.speed * math.sin(self.theta)
            if self._geometry().point_free(nx, ny, clearance=0.25):
                self.x, self.y = nx, ny
            else:
                self.speed = 0.0
                self.collisions += 1
                reward -= 1.0

        self.trajectory.append((self.x, self.y))
        won = not self.items and self.holding is None
        terminated = bool(won)
        truncated = bool(self.steps >= self.max_steps and not won)
        return self._obs(), reward, terminated, truncated, self._info(won=won)


__all__ = ["ClutteredMultiRoomTAMPEnv"]
