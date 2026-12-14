"""Spatio-Temporal Hazard & Velocity Dynamics Model for HCIR.

Tracks dynamic obstacles and autonomous hazards across time ticks:
1. Fits linear velocities v = (dx/dt, dy/dt).
2. Detects periodic cyclical patterns (e.g. moving lasers, patrol sentries)
   with period T and discrete cycle trajectory phases.
3. Forecasts future hazard occupancy H(t + dt) to enable collision-free path planning
   and safe wait-state synchronization.

Independence Level: L1 (100% deterministic, 0 LLM tokens).
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class EntityTrajectory:
    """Historical spatio-temporal trajectory points for an entity."""

    entity_id: str
    history: list[tuple[float, float, float]] = field(default_factory=list)  # (x, y, t)
    velocity: tuple[float, float] = (0.0, 0.0)
    is_periodic: bool = False
    detected_period: float = 0.0
    cycle_positions: list[tuple[float, float]] = field(default_factory=list)
    mean_dt: float = 1.0

    def add_point(self, x: float, y: float, t: float | None = None) -> None:
        xf, yf = float(x), float(y)
        tf = float(time.time() if t is None else t)
        if not (math.isfinite(xf) and math.isfinite(yf) and math.isfinite(tf)):
            raise ValueError(f"Non-finite trajectory point: ({x!r}, {y!r}, {t!r})")
        if self.history and tf < self.history[-1][2]:
            logger.warning(
                "Ignoring out-of-order trajectory sample for %s: t=%s < last=%s",
                self.entity_id,
                tf,
                self.history[-1][2],
            )
            return
        self.history.append((xf, yf, tf))
        if len(self.history) > 50:
            self.history.pop(0)
        self._update_kinematics()

    def _update_kinematics(self) -> None:
        if len(self.history) < 2:
            return

        # 1. Instantaneous / moving average velocity using positive dt only
        p_prev = self.history[-2]
        p_curr = self.history[-1]
        dt = p_curr[2] - p_prev[2]
        if dt > 1e-5:
            dx = (p_curr[0] - p_prev[0]) / dt
            dy = (p_curr[1] - p_prev[1]) / dt
            self.velocity = (0.6 * dx + 0.4 * self.velocity[0], 0.6 * dy + 0.4 * self.velocity[1])

        dts = [
            self.history[i][2] - self.history[i - 1][2]
            for i in range(1, len(self.history))
            if (self.history[i][2] - self.history[i - 1][2]) > 1e-5
        ]
        if dts:
            self.mean_dt = sum(dts) / len(dts)

        # 2. Periodic verification / invalidation & anchored cycle construction
        if self.is_periodic and self.cycle_positions and len(self.cycle_positions) >= 2:
            expected_next = self.cycle_positions[1 % len(self.cycle_positions)]
            if math.isclose(p_curr[0], expected_next[0], abs_tol=0.5) and math.isclose(
                p_curr[1], expected_next[1], abs_tol=0.5
            ):
                # Rotate cycle so index 0 is ALWAYS current phase
                self.cycle_positions = self.cycle_positions[1:] + self.cycle_positions[:1]
                return
            # Observation diverged from predicted periodic orbit — invalidate stale cycle
            self.is_periodic = False
            self.detected_period = 0.0
            self.cycle_positions = []

        if len(self.history) >= 6:
            positions = [(p[0], p[1]) for p in self.history]
            current = positions[-1]
            revisit_indices = [
                i
                for i, pos in enumerate(positions[:-1])
                if math.isclose(pos[0], current[0], abs_tol=0.5)
                and math.isclose(pos[1], current[1], abs_tol=0.5)
            ]
            if revisit_indices:
                idx = revisit_indices[-1]
                period_steps = len(positions) - 1 - idx
                if period_steps >= 2:
                    raw_cycle = positions[idx:-1]
                    if len(raw_cycle) >= 2:
                        # raw_cycle[0] matches current position, so index 0 is current phase!
                        self.is_periodic = True
                        self.detected_period = float(period_steps) * self.mean_dt
                        self.cycle_positions = raw_cycle


class TemporalVelocityModel:
    """Predictive trajectory and dynamic collision forecasting engine."""

    def __init__(self) -> None:
        self.trajectories: dict[str, EntityTrajectory] = {}

    def record_observation(
        self,
        entity_id: str,
        position: tuple[float, float],
        timestamp: float | None = None,
    ) -> EntityTrajectory:
        """Record entity observation and update its trajectory model."""
        if entity_id not in self.trajectories:
            self.trajectories[entity_id] = EntityTrajectory(entity_id=entity_id)
        traj = self.trajectories[entity_id]
        traj.add_point(position[0], position[1], timestamp)
        return traj

    def predict_position(self, entity_id: str, future_dt: float) -> tuple[float, float]:
        """Predict position of entity at non-negative future_dt (or None/raise if missing)."""
        if future_dt < 0.0 or not math.isfinite(future_dt):
            raise ValueError(f"future_dt must be finite >= 0, got {future_dt!r}")
        traj = self.trajectories.get(entity_id)
        if traj is None or not traj.history:
            return (0.0, 0.0)

        curr_x, curr_y, _ = traj.history[-1]
        if traj.is_periodic and traj.cycle_positions and traj.detected_period > 0.0:
            step_unit = traj.mean_dt if traj.mean_dt > 1e-5 else 1.0
            step_offset = int(round(future_dt / step_unit)) % len(traj.cycle_positions)
            return traj.cycle_positions[step_offset]

        vx, vy = traj.velocity
        return (curr_x + vx * future_dt, curr_y + vy * future_dt)

    @staticmethod
    def _segment_point_distance(
        p0: tuple[float, float],
        p1: tuple[float, float],
        target: tuple[float, float],
    ) -> float:
        """Minimum Euclidean distance from point `target` to line segment `p0 -> p1`."""
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        len_sq = dx * dx + dy * dy
        if len_sq <= 1e-12:
            return math.hypot(p0[0] - target[0], p0[1] - target[1])
        t = ((target[0] - p0[0]) * dx + (target[1] - p0[1]) * dy) / len_sq
        t = max(0.0, min(1.0, t))
        proj_x = p0[0] + t * dx
        proj_y = p0[1] + t * dy
        return math.hypot(proj_x - target[0], proj_y - target[1])

    def _swept_collision(
        self,
        traj: EntityTrajectory,
        target_pos: tuple[float, float],
        future_dt: float,
        safe_margin: float,
    ) -> bool:
        """Check whether swept path over [0, future_dt] enters `safe_margin` of `target_pos`."""
        if not traj.history:
            return False
        curr_pos = (traj.history[-1][0], traj.history[-1][1])
        if traj.is_periodic and traj.cycle_positions and traj.detected_period > 0.0:
            step_unit = traj.mean_dt if traj.mean_dt > 1e-5 else 1.0
            steps = max(0, int(round(future_dt / step_unit)))
            for s in range(steps + 1):
                px, py = traj.cycle_positions[s % len(traj.cycle_positions)]
                if math.hypot(px - target_pos[0], py - target_pos[1]) < safe_margin:
                    return True
            return False
        end_pos = (
            curr_pos[0] + traj.velocity[0] * future_dt,
            curr_pos[1] + traj.velocity[1] * future_dt,
        )
        return self._segment_point_distance(curr_pos, end_pos, target_pos) < safe_margin

    def is_collision_imminent(
        self,
        agent_pos: tuple[float, float],
        future_dt: float = 1.0,
        safe_margin: float = 1.5,
    ) -> list[str]:
        """Return IDs of tracked entities whose swept path collides within [0, future_dt]."""
        if future_dt < 0.0 or not math.isfinite(future_dt):
            raise ValueError(f"future_dt must be finite >= 0, got {future_dt!r}")
        colliding_entities: list[str] = []
        for eid, traj in self.trajectories.items():
            if not traj.history:
                continue
            if self._swept_collision(traj, agent_pos, future_dt, safe_margin):
                colliding_entities.append(eid)
        return colliding_entities

    def find_safe_wait_time(
        self,
        target_pos: tuple[float, float],
        entity_id: str,
        max_lookahead: int = 10,
        safe_margin: float = 1.5,
    ) -> int | None:
        """Find earliest future step offset where target_pos is safe, or None if entity unknown."""
        traj = self.trajectories.get(entity_id)
        if traj is None or not traj.history:
            return None
        step_unit = traj.mean_dt if traj.mean_dt > 1e-5 else 1.0
        for step in range(max_lookahead + 1):
            dt = float(step) * step_unit
            pred_x, pred_y = self.predict_position(entity_id, dt)
            dist = math.hypot(pred_x - target_pos[0], pred_y - target_pos[1])
            if dist >= safe_margin:
                return step
        return None
