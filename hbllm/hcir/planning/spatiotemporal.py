"""Domain-Blind Spelke Spatiotemporal Tracking, SE(2) Kinematics & Continuous Control.

Implements Layer-0 pure-math universal physics priors from `docs/architecture/priors.md`:
1. Dynamic entity velocity estimation & forward collision cones (``priors.md`` §2.2.3, §2.3.3).
2. Object permanence under occlusion (``priors.md`` §2.1.3).
3. State-conditioned SE(2) non-holonomic kinematics & hybrid A* (``priors.md`` §2.1–2.2).
4. Empirical Recursive-Least-Squares (RLS) Jacobian identification & shooting MPC
   for continuous boxed ``ActuatorSchema`` controls (``priors.md`` §2.5.2–2.5.3).

Contains zero environment names, palette assumptions, or domain heuristics.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from hbllm.hcir.capabilities.cortical_alus import compute_collision_cone


def wrap_angle_rad(angle: float) -> float:
    """Wrap an angle in radians to ``[-pi, pi]``."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def extract_continuous_pose(
    facts: Mapping[str, Any],
) -> tuple[float, float, float | None, float] | None:
    """Extract ``(x, y, theta_or_none, speed)`` from generic scalar coordinate facts."""
    ax = facts.get("agent_x")
    ay = facts.get("agent_y")
    if not isinstance(ax, (int, float)) or isinstance(ax, bool):
        return None
    if not isinstance(ay, (int, float)) or isinstance(ay, bool):
        return None
    theta: float | None = None
    for key in ("agent_theta", "theta", "heading", "yaw"):
        val = facts.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            theta = wrap_angle_rad(float(val))
            break
    speed = 0.0
    for key in ("agent_speed", "speed", "vel"):
        val = facts.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            speed = float(val)
            break
    return float(ax), float(ay), theta, speed


@dataclass
class TrackedEntityState:
    """Persistent kinematic estimate for one observed object across frames."""

    track_id: int
    feat: int
    pos: tuple[float, float]
    vel: tuple[float, float] = (0.0, 0.0)
    size: int = 1
    shape: tuple[int, int] | None = None
    cells: tuple[tuple[int, int], ...] = ()
    radius: float | None = None
    last_seen_step: int = 0
    occluded: bool = False
    reachable: bool = True
    geo_dist: int | None = None
    paired: bool = False
    is_fatal: bool = False
    is_goal: bool = False


class DynamicEntityTracker:
    """Tracks moving entities, predicts collision cones, and maintains occluded beliefs."""

    def __init__(self, *, max_assoc_dist: float = 2.5, max_occlusion_ttl: int = 4) -> None:
        self.max_assoc_dist = max_assoc_dist
        self.max_occlusion_ttl = max_occlusion_ttl
        self._next_id = 1
        self._step = 0
        self._last_shape_hw: tuple[int, int] = (32, 32)
        self.tracks: dict[int, TrackedEntityState] = {}

    def clear(self) -> None:
        self._next_id = 1
        self._step = 0
        self._last_shape_hw = (32, 32)
        self.tracks.clear()

    def reset_episode(self) -> None:
        self.tracks.clear()
        self._step = 0

    @staticmethod
    def _entity_fatal_or_goal(
        feat: int,
        size: int,
        shape: tuple[int, int] | None,
        fatal_features: set[int],
        fatal_shapes: set[tuple[int, int]],
        goal_features: set[int],
        goal_shapes: set[tuple[int, int]],
    ) -> tuple[bool, bool]:
        is_fatal = feat in fatal_features or (
            size >= 2 and shape is not None and shape in fatal_shapes
        )
        is_goal = feat in goal_features or (
            size >= 2 and shape is not None and shape in goal_shapes
        )
        return is_fatal, is_goal

    def observe(
        self,
        pg: Mapping[str, Any] | None,
        *,
        ego_pos: tuple[float, float] | None = None,
        fatal_features: set[int] | None = None,
        fatal_shapes: set[tuple[int, int]] | None = None,
        goal_features: set[int] | None = None,
        goal_shapes: set[tuple[int, int]] | None = None,
    ) -> None:
        """Associate current visible entities with prior tracks and project occluded ones."""
        if not isinstance(pg, Mapping):
            return
        self._step += 1
        f_feats = fatal_features or set()
        f_shapes = fatal_shapes or set()
        g_feats = goal_features or set()
        g_shapes = goal_shapes or set()

        shape_hw = pg.get("shape") or (32, 32)
        h_lim = max(1, int(shape_hw[0]))
        w_lim = max(1, int(shape_hw[1]))
        self._last_shape_hw = (h_lim, w_lim)
        eff_assoc = (
            max(self.max_assoc_dist, min(12.0, 0.15 * float(max(h_lim, w_lim))))
            if pg.get("continuous")
            else self.max_assoc_dist
        )

        raw_entities = list(pg.get("entities") or ())
        parsed: list[
            tuple[
                int,
                tuple[float, float],
                int,
                tuple[int, int] | None,
                tuple[tuple[int, int], ...],
                tuple[float, float] | None,
                bool,
                int | None,
                bool,
                float | None,
            ]
        ] = []
        for ent in raw_entities:
            pos = ent.get("pos")
            if not isinstance(pos, Sequence) or len(pos) < 2:
                continue
            feat = int(ent.get("feat", -1))
            fpos = (float(pos[0]), float(pos[1]))
            size = int(ent.get("size", 1))
            raw_rad = ent.get("radius")
            rad_f = float(raw_rad) if isinstance(raw_rad, (int, float)) else None
            raw_shp = ent.get("shape")
            shp = (
                (int(raw_shp[0]), int(raw_shp[1]))
                if isinstance(raw_shp, (list, tuple)) and len(raw_shp) == 2
                else None
            )
            cells = tuple(
                (int(pt[0]), int(pt[1]))
                for pt in (ent.get("cells") or ((int(round(fpos[0])), int(round(fpos[1]))),))
                if len(pt) >= 2
            )
            raw_vel = ent.get("vel")
            explicit_vel: tuple[float, float] | None = None
            if (
                isinstance(raw_vel, (list, tuple))
                and len(raw_vel) >= 2
                and isinstance(raw_vel[0], (int, float))
                and isinstance(raw_vel[1], (int, float))
            ):
                explicit_vel = (float(raw_vel[0]), float(raw_vel[1]))
            parsed.append(
                (
                    feat,
                    fpos,
                    size,
                    shp,
                    cells,
                    explicit_vel,
                    bool(ent.get("reachable", True)),
                    int(ent["geo_dist"]) if ent.get("geo_dist") is not None else None,
                    bool(ent.get("paired", False)),
                    rad_f,
                )
            )

        # Hungarian-style minimal-cost greedy matching per feature (or shape when palette changes)
        unmatched_tracks = set(self.tracks.keys())
        unmatched_obs = set(range(len(parsed)))
        pairs: list[tuple[float, int, int]] = []
        for obs_idx, (feat, fpos, size, shp, *_rest) in enumerate(parsed):
            for tid in unmatched_tracks:
                tr = self.tracks[tid]
                if tr.feat != feat and not (size >= 2 and shp is not None and tr.shape == shp):
                    continue
                pred_r = tr.pos[0] + tr.vel[0]
                pred_c = tr.pos[1] + tr.vel[1]
                dist_pred = math.hypot(fpos[0] - pred_r, fpos[1] - pred_c)
                dist_raw = math.hypot(fpos[0] - tr.pos[0], fpos[1] - tr.pos[1])
                dist = min(dist_pred, dist_raw)
                if dist <= eff_assoc:
                    pairs.append((dist, tid, obs_idx))
        pairs.sort(key=lambda item: item[0])

        matched_tracks: set[int] = set()
        matched_obs: set[int] = set()
        updated: dict[int, TrackedEntityState] = {}
        for _, tid, obs_idx in pairs:
            if tid in matched_tracks or obs_idx in matched_obs:
                continue
            matched_tracks.add(tid)
            matched_obs.add(obs_idx)
            unmatched_tracks.discard(tid)
            unmatched_obs.discard(obs_idx)

            prev = self.tracks[tid]
            feat, fpos, size, shp, cells, explicit_vel, reach, gdist, paired, rad_f = parsed[
                obs_idx
            ]
            dt = max(1, self._step - prev.last_seen_step)
            inst_vx = (fpos[0] - prev.pos[0]) / float(dt)
            inst_vy = (fpos[1] - prev.pos[1]) / float(dt)
            if explicit_vel is not None:
                vel = explicit_vel
            elif dt == 1:
                vel = (inst_vx, inst_vy)
            else:
                vel = (0.5 * prev.vel[0] + 0.5 * inst_vx, 0.5 * prev.vel[1] + 0.5 * inst_vy)
            is_fatal, is_goal = self._entity_fatal_or_goal(
                feat, size, shp, f_feats, f_shapes, g_feats, g_shapes
            )
            updated[tid] = TrackedEntityState(
                track_id=tid,
                feat=feat,
                pos=fpos,
                vel=vel,
                size=size,
                shape=shp,
                cells=cells,
                radius=rad_f if rad_f is not None else prev.radius,
                last_seen_step=self._step,
                occluded=False,
                reachable=reach,
                geo_dist=gdist,
                paired=paired,
                is_fatal=is_fatal or prev.is_fatal,
                is_goal=is_goal or prev.is_goal,
            )

        for obs_idx in sorted(unmatched_obs):
            feat, fpos, size, shp, cells, explicit_vel, reach, gdist, paired, rad_f = parsed[
                obs_idx
            ]
            tid = self._next_id
            self._next_id += 1
            is_fatal, is_goal = self._entity_fatal_or_goal(
                feat, size, shp, f_feats, f_shapes, g_feats, g_shapes
            )
            updated[tid] = TrackedEntityState(
                track_id=tid,
                feat=feat,
                pos=fpos,
                vel=explicit_vel or (0.0, 0.0),
                size=size,
                shape=shp,
                cells=cells,
                radius=rad_f,
                last_seen_step=self._step,
                occluded=False,
                reachable=reach,
                geo_dist=gdist,
                paired=paired,
                is_fatal=is_fatal,
                is_goal=is_goal,
            )

        # Retain Spelke object permanence for occluded objects that disappeared unexpectedly
        for tid in unmatched_tracks:
            prev = self.tracks[tid]
            age = self._step - prev.last_seen_step
            if age > self.max_occlusion_ttl:
                continue
            pred_r = max(0.0, min(float(h_lim - 1), prev.pos[0] + prev.vel[0]))
            pred_c = max(0.0, min(float(w_lim - 1), prev.pos[1] + prev.vel[1]))
            # Prune if ego is already standing on the expected occluded position (disconfirmed)
            if ego_pos is not None and math.hypot(ego_pos[0] - pred_r, ego_pos[1] - pred_c) < 0.75:
                continue
            moved = math.hypot(prev.vel[0], prev.vel[1]) > 0.15
            # Only maintain permanence for tracked movers or safety/goal objects (size >= 1)
            if not (moved or prev.is_fatal or prev.is_goal):
                continue
            pr_i, pc_i = int(round(pred_r)), int(round(pred_c))
            is_fatal, is_goal = self._entity_fatal_or_goal(
                prev.feat, prev.size, prev.shape, f_feats, f_shapes, g_feats, g_shapes
            )
            updated[tid] = TrackedEntityState(
                track_id=tid,
                feat=prev.feat,
                pos=(pred_r, pred_c),
                vel=prev.vel,
                size=prev.size,
                shape=prev.shape,
                cells=((pr_i, pc_i),),
                last_seen_step=prev.last_seen_step,
                occluded=True,
                reachable=prev.reachable,
                geo_dist=prev.geo_dist,
                paired=prev.paired,
                is_fatal=is_fatal or prev.is_fatal,
                is_goal=is_goal or prev.is_goal,
            )

        self.tracks = updated

    def has_moving_or_occluded_fatal(
        self,
        fatal_features: set[int],
        fatal_shapes: set[tuple[int, int]],
    ) -> bool:
        for tr in self.tracks.values():
            fatal = (
                tr.is_fatal
                or tr.feat in fatal_features
                or (tr.size >= 2 and tr.shape is not None and tr.shape in fatal_shapes)
            )
            if fatal and (tr.occluded or math.hypot(tr.vel[0], tr.vel[1]) > 0.15):
                return True
        return False

    def occluded_entities(self) -> list[dict[str, Any]]:
        """Expose currently occluded tracked objects as virtual perceptual entities."""
        out: list[dict[str, Any]] = []
        for tr in self.tracks.values():
            if not tr.occluded:
                continue
            ir, ic = int(round(tr.pos[0])), int(round(tr.pos[1]))
            out.append(
                {
                    "feat": tr.feat,
                    "pos": (ir, ic),
                    "size": tr.size,
                    "shape": tr.shape,
                    "cells": [(ir, ic)],
                    "count": 1,
                    "reachable": tr.reachable,
                    "geo_dist": tr.geo_dist,
                    "paired": tr.paired,
                    "occluded": True,
                    "vel": tr.vel,
                }
            )
        return out

    def threat_states_for_cones(
        self,
        fatal_features: set[int],
        fatal_shapes: set[tuple[int, int]],
    ) -> list[dict[str, Any]]:
        """Build integer-velocity threat specs compatible with ``compute_collision_cone``."""
        threats: list[dict[str, Any]] = []
        for tr in self.tracks.values():
            fatal = (
                tr.is_fatal
                or tr.feat in fatal_features
                or (tr.size >= 2 and tr.shape is not None and tr.shape in fatal_shapes)
            )
            if not fatal:
                continue
            vr = int(round(tr.vel[0]))
            vc = int(round(tr.vel[1]))
            if vr == 0 and vc == 0 and not tr.occluded:
                continue
            threats.append(
                {
                    "pos": (int(round(tr.pos[0])), int(round(tr.pos[1]))),
                    "facing": (vr, vc),
                }
            )
        return threats

    def continuous_threats(
        self,
        fatal_features: set[int],
        fatal_shapes: set[tuple[int, int]],
        *,
        h_cells: int | None = None,
        include_moving: bool = False,
        goal_features: set[int] | None = None,
    ) -> list[tuple[float, float, float, float, float]]:
        """Return Cartesian ``(x, y, vx, vy, radius)`` for fatal or moving solid entities."""
        h_use = float(h_cells if h_cells is not None else self._last_shape_hw[0])
        g_feats = goal_features or set()
        out: list[tuple[float, float, float, float, float]] = []
        for tr in self.tracks.values():
            fatal = (
                tr.is_fatal
                or tr.feat in fatal_features
                or (tr.size >= 2 and tr.shape is not None and tr.shape in fatal_shapes)
            )
            moving_solid = (
                include_moving
                and not tr.is_goal
                and tr.feat not in g_feats
                and (math.hypot(tr.vel[0], tr.vel[1]) > 0.08 or tr.radius is not None)
            )
            if not (fatal or moving_solid):
                continue
            tx = float(tr.pos[1]) + 0.5
            ty = (h_use - 0.5) - float(tr.pos[0])
            tvx = float(tr.vel[1])
            tvy = -float(tr.vel[0])
            rad = float(tr.radius) if tr.radius is not None else max(0.75, 0.5 * tr.size)
            out.append((tx, ty, tvx, tvy, rad))
        return out

    def is_grid_step_safe(
        self,
        grid_shape: tuple[int, int],
        cur_pos: tuple[int, int],
        next_pos: tuple[int, int],
        *,
        blocked_cells: set[tuple[int, int]] | Sequence[Sequence[int]] = (),
        fatal_features: set[int] | None = None,
        fatal_shapes: set[tuple[int, int]] | None = None,
    ) -> bool:
        """Check whether stepping ``cur_pos -> next_pos`` avoids collision cones & occluded hazards."""
        threats = self.threat_states_for_cones(fatal_features or set(), fatal_shapes or set())
        if not threats:
            return True
        res = compute_collision_cone(
            grid_shape,
            [cur_pos, next_pos],
            threats,
            blocked_cells=list(blocked_cells),
            step_size=1,
        )
        return bool(res.get("is_safe", True))

    def is_grid_trajectory_safe(
        self,
        grid_shape: tuple[int, int],
        trajectory: Sequence[tuple[int, int]],
        *,
        blocked_cells: set[tuple[int, int]] | Sequence[Sequence[int]] = (),
        fatal_features: set[int] | None = None,
        fatal_shapes: set[tuple[int, int]] | None = None,
    ) -> bool:
        """Check full candidate multi-step trajectory against dynamic collision cones."""
        if len(trajectory) < 2:
            return True
        threats = self.threat_states_for_cones(fatal_features or set(), fatal_shapes or set())
        if not threats:
            return True
        res = compute_collision_cone(
            grid_shape,
            list(trajectory),
            threats,
            blocked_cells=list(blocked_cells),
            step_size=1,
        )
        return bool(res.get("is_safe", True))


@dataclass
class SE2ActionEffect:
    """Learned ego-frame SE(2) transition statistics for one discrete action."""

    delta_theta: float = 0.0
    fwd_disp: float = 0.0
    lat_disp: float = 0.0
    delta_speed: float = 0.0
    samples: int = 0

    def update(self, dtheta: float, dfwd: float, dlat: float, dspeed: float) -> None:
        n = self.samples
        w = 1.0 / float(n + 1) if n < 4 else 0.35
        self.delta_theta = wrap_angle_rad((1.0 - w) * self.delta_theta + w * dtheta)
        self.fwd_disp = (1.0 - w) * self.fwd_disp + w * dfwd
        self.lat_disp = (1.0 - w) * self.lat_disp + w * dlat
        self.delta_speed = (1.0 - w) * self.delta_speed + w * dspeed
        self.samples += 1

    def predict(
        self, x: float, y: float, theta: float, speed: float
    ) -> tuple[float, float, float, float]:
        nxt_theta = wrap_angle_rad(theta + self.delta_theta)
        mid_theta = wrap_angle_rad(theta + 0.5 * self.delta_theta)
        cos_t = math.cos(mid_theta)
        sin_t = math.sin(mid_theta)
        nxt_x = x + self.fwd_disp * cos_t - self.lat_disp * sin_t
        nxt_y = y + self.fwd_disp * sin_t + self.lat_disp * cos_t
        return nxt_x, nxt_y, nxt_theta, speed + self.delta_speed


class SE2KinematicModel:
    """Empirically induced non-holonomic SE(2) kinematics and hybrid A* planner."""

    def __init__(self) -> None:
        self.effects: dict[tuple[str | int, str], SE2ActionEffect] = {}
        self.saw_heading: bool = False
        self.saw_rotation: bool = False

    def clear(self) -> None:
        self.effects.clear()
        self.saw_heading = False
        self.saw_rotation = False

    @property
    def is_active(self) -> bool:
        return (
            self.saw_heading
            and len(self.effects) >= 2
            and any(abs(e.fwd_disp) > 1e-3 or abs(e.lat_disp) > 1e-3 for e in self.effects.values())
        )

    def assimilate(
        self,
        *,
        prev_facts: Mapping[str, Any],
        curr_facts: Mapping[str, Any],
        action_id: str | int,
        pkey: str,
    ) -> bool:
        """Record body-frame displacement + yaw delta when heading facts are present."""
        p_pose = extract_continuous_pose(prev_facts)
        c_pose = extract_continuous_pose(curr_facts)
        if p_pose is None or c_pose is None:
            return False
        px, py, p_th, p_spd = p_pose
        cx, cy, c_th, c_spd = c_pose
        if p_th is None or c_th is None:
            return False

        self.saw_heading = True
        dtheta = wrap_angle_rad(c_th - p_th)
        if abs(dtheta) > 1e-3:
            self.saw_rotation = True
        mid_th = wrap_angle_rad(p_th + 0.5 * dtheta)
        dx = cx - px
        dy = cy - py
        cos_t = math.cos(mid_th)
        sin_t = math.sin(mid_th)
        # Rotate world delta into agent's forward/lateral frame
        dfwd = dx * cos_t + dy * sin_t
        dlat = -dx * sin_t + dy * cos_t
        dspeed = c_spd - p_spd
        if abs(dtheta) > 1e-4 or abs(dfwd) > 1e-4 or abs(dlat) > 1e-4 or abs(dspeed) > 1e-4:
            key = (action_id, pkey)
            eff = self.effects.setdefault(key, SE2ActionEffect())
            eff.update(dtheta, dfwd, dlat, dspeed)
            return True
        return False

    def plan_hybrid_astar(
        self,
        *,
        start_pose: tuple[float, float, float, float],
        goal_xy: tuple[float, float],
        bounds_hw: tuple[int, int],
        obstacles: set[tuple[int, int]],
        avail_set: set[str | int],
        param_registry: Mapping[str, dict[str, Any] | None],
        dynamic_threats: Sequence[tuple[float, float, float, float, float]] = (),
        goal_tol: float = 0.75,
    ) -> list[tuple[str | int, dict[str, Any] | None, SE2ActionEffect]] | None:
        """Plan collision-free SE(2) trajectory over ``(x, y, theta, speed)``."""
        if not self.is_active:
            return None
        acts = [
            (aid, param_registry.get(pk), eff)
            for (aid, pk), eff in sorted(self.effects.items(), key=lambda x: str(x[0]))
            if aid in avail_set
        ]
        if len(acts) < 2:
            return None

        h_cells, w_cells = bounds_hw
        sx, sy, sth, sspd = start_pose
        gx, gy = goal_xy

        def _heur(x: float, y: float, th: float) -> float:
            d = math.hypot(gx - x, gy - y)
            ang = abs(wrap_angle_rad(math.atan2(gy - y, gx - x) - th))
            return d + 0.15 * ang

        h0 = _heur(sx, sy, sth)
        pq: list[
            tuple[
                float,
                float,
                int,
                tuple[float, float, float, float],
                list[tuple[str | int, dict[str, Any] | None, SE2ActionEffect]],
            ]
        ] = [(h0, 0.0, 0, (sx, sy, sth, sspd), [])]
        visited: set[tuple[int, int, int]] = {
            (int(round(sx * 2.0)), int(round(sy * 2.0)), int(round(sth * 6.0)))
        }
        best_path: list[tuple[str | int, dict[str, Any] | None, SE2ActionEffect]] | None = None
        best_dist = math.hypot(gx - sx, gy - sy)
        ctr = 0
        expansions = 0

        while pq and expansions < 480:
            _, g_cost, _, (cx, cy, cth, cspd), path = heapq.heappop(pq)
            expansions += 1
            cur_d = math.hypot(gx - cx, gy - cy)
            if cur_d <= goal_tol and path:
                best_path = path
                break
            if len(path) >= 24:
                continue
            step_t = len(path) + 1
            for aid, prm, eff in acts:
                nx, ny, nth, nspd = eff.predict(cx, cy, cth, cspd)
                if not (0.4 <= nx <= float(w_cells) - 0.4 and 0.4 <= ny <= float(h_cells) - 0.4):
                    continue
                rr = max(0, min(h_cells - 1, int(round((float(h_cells) - 0.5) - ny))))
                cc = max(0, min(w_cells - 1, int(round(nx - 0.5))))
                if (rr, cc) in obstacles:
                    continue
                if any(
                    math.hypot(
                        (0.5 * (cx + nx)) - (tx + tvx * (step_t - 0.5)),
                        (0.5 * (cy + ny)) - (ty + tvy * (step_t - 0.5)),
                    )
                    <= trad
                    or math.hypot(nx - (tx + tvx * step_t), ny - (ty + tvy * step_t)) <= trad
                    for tx, ty, tvx, tvy, trad in dynamic_threats
                ):
                    continue
                vkey = (int(round(nx * 2.0)), int(round(ny * 2.0)), int(round(nth * 6.0)))
                if vkey in visited:
                    continue
                visited.add(vkey)
                nd = math.hypot(gx - nx, gy - ny)
                nxt_path = [*path, (aid, prm, eff)]
                if nd < best_dist - 1e-4:
                    best_dist = nd
                    best_path = nxt_path
                ctr += 1
                step_cost = max(
                    0.15, math.hypot(eff.fwd_disp, eff.lat_disp) + 0.1 * abs(eff.delta_theta)
                )
                nh = _heur(nx, ny, nth)
                heapq.heappush(
                    pq,
                    (
                        g_cost + step_cost + nh,
                        g_cost + step_cost,
                        ctr,
                        (nx, ny, nth, nspd),
                        nxt_path,
                    ),
                )
        return best_path


@dataclass
class LinearJacobianModel:
    """Online RLS estimator for local state-delta Jacobian ``Δstate = B · φ(u, speed)``."""

    action_id: str | int
    param_names: tuple[str, ...]
    bounds: tuple[tuple[float, float], ...]
    state_dim: int = 4  # [d_fwd, d_lat, d_theta, d_speed] or [dx, dy, 0, 0]
    bilinear_speed: bool = False
    B: np.ndarray = field(init=False)
    P: np.ndarray = field(init=False)
    last_u: np.ndarray = field(init=False)
    samples: int = 0

    def __post_init__(self) -> None:
        m_u = len(self.param_names)
        dim = (2 * m_u + 2) if self.bilinear_speed else (m_u + 1)
        self.B = np.zeros((self.state_dim, dim), dtype=float)
        if self.bilinear_speed:
            diag = [25.0] * m_u + [10.0] + [10.0] * m_u + [5.0]
            self.P = np.diag(diag)
        else:
            self.P = np.eye(dim, dtype=float) * 100.0
        self.last_u = np.array([0.5 * (lo + hi) for lo, hi in self.bounds], dtype=float)

    def _features(self, u_vec: np.ndarray, speed: float) -> np.ndarray:
        if not self.bilinear_speed:
            return np.append(u_vec, 1.0)
        return np.concatenate(
            [u_vec, np.array([speed], dtype=float), speed * u_vec, np.array([1.0])]
        )

    def update(
        self, params: Mapping[str, Any], delta_vec: np.ndarray, *, speed: float = 0.0
    ) -> None:
        u_raw = np.array([float(params.get(name, 0.0)) for name in self.param_names], dtype=float)
        phi = self._features(u_raw, float(speed))
        pu = self.P @ phi
        denom = 1.0 + float(phi @ pu)
        k_gain = pu / denom
        err = delta_vec - (self.B @ phi)
        self.B = self.B + np.outer(err, k_gain)
        # Bounded forgetting prevents covariance windup along unexcited axes during cruising
        forget = 0.99 if self.bilinear_speed else 0.98
        self.P = (self.P - np.outer(k_gain, phi @ self.P)) / forget
        self.P = np.clip(self.P, -150.0, 150.0)
        np.fill_diagonal(self.P, np.clip(np.diag(self.P), 1e-4, 100.0))
        self.last_u = u_raw
        self.samples += 1

    def predict_delta(self, u_vec: np.ndarray, *, speed: float = 0.0) -> np.ndarray:
        phi = self._features(u_vec, float(speed))
        return self.B @ phi


class ContinuousControlSynthesizer:
    """Empirical Box-bounded continuous control identifier & trajectory shooting MPC."""

    def __init__(self) -> None:
        self.models: dict[str | int, LinearJacobianModel] = {}

    def clear(self) -> None:
        self.models.clear()

    @staticmethod
    def extract_actuator_bounds(
        observation: Any,
    ) -> dict[str | int, dict[str, tuple[float, float]]]:
        """Extract continuous ``{action_id: {param_name: (lo, hi)}}`` from schemas."""
        out: dict[str | int, dict[str, tuple[float, float]]] = {}
        for act in getattr(observation, "available_actions", ()) or ():
            ps = getattr(act, "params_schema", None)
            aid = getattr(act, "action_id", None)
            if aid is not None and isinstance(ps, Mapping):
                raw_b = ps.get("bounds")
                if isinstance(raw_b, Mapping):
                    parsed: dict[str, tuple[float, float]] = {}
                    for k, rng in raw_b.items():
                        if isinstance(rng, Sequence) and len(rng) >= 2:
                            lo, hi = float(rng[0]), float(rng[1])
                            if hi > lo:
                                parsed[str(k)] = (lo, hi)
                    if parsed:
                        out[aid] = parsed
        for schema in getattr(observation, "actuators", ()) or ():
            if getattr(schema, "kind", None) != "continuous":
                continue
            raw_b = getattr(schema, "bounds", None) or getattr(schema, "params", None)
            if not isinstance(raw_b, Mapping):
                continue
            parsed_s: dict[str, tuple[float, float]] = {}
            for k, rng in raw_b.items():
                if isinstance(rng, Sequence) and len(rng) >= 2:
                    lo, hi = float(rng[0]), float(rng[1])
                    if hi > lo:
                        parsed_s[str(k)] = (lo, hi)
            if parsed_s:
                out[getattr(schema, "actuator_id")] = parsed_s
        return out

    def assimilate(
        self,
        *,
        prev_facts: Mapping[str, Any],
        curr_facts: Mapping[str, Any],
        action_id: str | int,
        params: Mapping[str, Any] | None,
        bounds_map: Mapping[str | int, dict[str, tuple[float, float]]],
    ) -> bool:
        if action_id not in bounds_map or not params:
            return False
        p_pose = extract_continuous_pose(prev_facts)
        c_pose = extract_continuous_pose(curr_facts)
        if p_pose is None or c_pose is None:
            return False
        px, py, p_th, p_spd = p_pose
        cx, cy, c_th, c_spd = c_pose

        b_dict = bounds_map[action_id]
        model = self.models.get(action_id)
        if model is None:
            names = tuple(sorted(b_dict.keys()))
            model = LinearJacobianModel(
                action_id=action_id,
                param_names=names,
                bounds=tuple(b_dict[n] for n in names),
                bilinear_speed=(p_th is not None),
            )
            self.models[action_id] = model

        dx = cx - px
        dy = cy - py
        if p_th is not None and c_th is not None:
            dtheta = wrap_angle_rad(c_th - p_th)
            mid_th = wrap_angle_rad(p_th + 0.5 * dtheta)
            dfwd = dx * math.cos(mid_th) + dy * math.sin(mid_th)
            dlat = -dx * math.sin(mid_th) + dy * math.cos(mid_th)
            delta_vec = np.array([dfwd, dlat, dtheta, c_spd - p_spd], dtype=float)
        else:
            delta_vec = np.array([dx, dy, 0.0, c_spd - p_spd], dtype=float)
        model.update(params, delta_vec, speed=p_spd)
        return True

    def synthesize_action(
        self,
        *,
        observation: Any,
        goal_xy: tuple[float, float],
        obstacles: set[tuple[int, int]],
        bounds_hw: tuple[int, int],
        dynamic_threats: Sequence[tuple[float, float, float, float, float]] = (),
        goal_theta: float | None = None,
    ) -> tuple[str | int, dict[str, float]] | None:
        """Choose continuous parameters via exploration probe or shooting MPC over learned ``B``."""
        bounds_map = self.extract_actuator_bounds(observation)
        if not bounds_map:
            return None
        pose = extract_continuous_pose(getattr(observation, "facts", {}))
        if pose is None:
            return None
        px, py, p_th, p_spd = pose
        aid = next(iter(bounds_map))
        b_dict = bounds_map[aid]
        model = self.models.get(aid)
        if model is None:
            names = tuple(sorted(b_dict.keys()))
            model = LinearJacobianModel(
                action_id=aid,
                param_names=names,
                bounds=tuple(b_dict[n] for n in names),
                bilinear_speed=(p_th is not None),
            )
            self.models[aid] = model

        m = len(model.param_names)
        los = np.array([b[0] for b in model.bounds], dtype=float)
        his = np.array([b[1] for b in model.bounds], dtype=float)
        mids = 0.5 * (los + his)

        # Gentle excitation phase: excite coupled axes cleanly while ensuring forward motion from rest
        if model.samples < max(3, m + 1):
            u = mids.copy()
            spans = his - los
            if p_th is not None and m >= 2:
                idx = model.samples
                if idx == 0:
                    u = np.clip(mids + 0.15 * spans, los, his)
                elif idx == 1:
                    u[0] = np.clip(mids[0] - 0.15 * spans[0], los[0], his[0])
                    u[1:] = np.clip(mids[1:] + 0.15 * spans[1:], los[1:], his[1:])
                elif idx == 2:
                    u[0] = np.clip(mids[0] + 0.15 * spans[0], los[0], his[0])
                    u[1:] = np.clip(mids[1:] - 0.15 * spans[1:], los[1:], his[1:])
                else:
                    axis = idx % m
                    u[axis] = np.clip(mids[axis] + 0.25 * spans[axis], los[axis], his[axis])
            else:
                axis = model.samples % max(1, m)
                step_delta = (0.15 if model.samples % 2 == 0 else -0.15) * spans[axis]
                u[axis] = float(np.clip(mids[axis] + step_delta, los[axis], his[axis]))
            return aid, {name: round(float(u[i]), 4) for i, name in enumerate(model.param_names)}

        # Shooting MPC over smooth candidate grid in R^m
        has_heading = p_th is not None
        if m <= 2 and has_heading:
            base_frac = np.array([-1.0, -0.5, -0.2, 0.0, 0.2, 0.5, 1.0], dtype=float)
            grid_axes = [
                np.linspace(los[i], his[i], 7)
                if abs(los[i] + his[i]) > 1e-4
                else mids[i] + 0.5 * (his[i] - los[i]) * base_frac
                for i in range(m)
            ]
        else:
            levels = 7 if m <= 2 else (5 if m == 3 else 3)
            grid_axes = [np.linspace(los[i], his[i], levels) for i in range(m)]
        mesh = np.meshgrid(*grid_axes, indexing="ij")
        candidates = np.stack([arr.ravel() for arr in mesh], axis=1)

        gx, gy = goal_xy
        h_cells, w_cells = bounds_hw
        best_cost = float("inf")
        best_u = mids
        best_fallback: tuple[int, float] | None = None
        best_fallback_u = mids
        horizon = 10 if (has_heading and m <= 2) else 6

        for u_cand in candidates:
            cx, cy, cth, cspd = px, py, (p_th if p_th is not None else 0.0), p_spd
            collided = False
            traj_cost = 0.03 * float(np.sum((u_cand - model.last_u) ** 2))
            clear_steps = 0
            last_d_goal = math.hypot(gx - cx, gy - cy)
            for t in range(1, horizon + 1):
                delta = model.predict_delta(u_cand, speed=cspd)
                prev_cx, prev_cy = cx, cy
                if has_heading:
                    dtheta = float(delta[2])
                    dfwd = float(delta[0])
                    dlat = float(delta[1])
                    mid_th = wrap_angle_rad(cth + 0.5 * dtheta)
                    cth = wrap_angle_rad(cth + dtheta)
                    cx += dfwd * math.cos(mid_th) - dlat * math.sin(mid_th)
                    cy += dfwd * math.sin(mid_th) + dlat * math.cos(mid_th)
                    cspd += float(delta[3])
                else:
                    cx += float(delta[0])
                    cy += float(delta[1])
                if not (
                    0.25 <= cx <= float(w_cells) - 0.25 and 0.25 <= cy <= float(h_cells) - 0.25
                ):
                    collided = True
                    break
                rr = max(0, min(h_cells - 1, int(round((float(h_cells) - 0.5) - cy))))
                cc = max(0, min(w_cells - 1, int(round(cx - 0.5))))
                if (rr, cc) in obstacles:
                    collided = True
                    break
                if any(
                    math.hypot(
                        (0.5 * (prev_cx + cx)) - (tx + tvx * (t - 0.5)),
                        (0.5 * (prev_cy + cy)) - (ty + tvy * (t - 0.5)),
                    )
                    <= trad
                    or math.hypot(cx - (tx + tvx * t), cy - (ty + tvy * t)) <= trad
                    for tx, ty, tvx, tvy, trad in dynamic_threats
                ):
                    collided = True
                    break
                clear_steps = t
                d_goal = math.hypot(gx - cx, gy - cy)
                last_d_goal = d_goal
                traj_cost += d_goal
                if has_heading:
                    des_th = math.atan2(gy - cy, gx - cx)
                    ang_err = abs(wrap_angle_rad(des_th - cth))
                    if goal_theta is not None:
                        blend = 1.0 / (1.0 + 0.25 * d_goal * d_goal)
                        pose_err = abs(wrap_angle_rad(goal_theta - cth))
                        traj_cost += 0.35 * (1.0 - blend) * ang_err + 0.85 * blend * pose_err
                        traj_cost += (0.08 + 0.45 * blend) * abs(cspd) / (1.0 + d_goal)
                    else:
                        traj_cost += 0.35 * ang_err
                        if ang_err > 0.25 and abs(cspd) > 1.5:
                            traj_cost += (
                                (1.2 + 2.0 * ang_err) * (ang_err - 0.25) * (abs(cspd) - 1.5)
                            )
                        elif abs(cspd) > 6.5:
                            traj_cost += 0.05 * ((abs(cspd) - 6.5) ** 2)
                        traj_cost += 0.08 * abs(cspd) / (1.0 + d_goal)
            if collided:
                fb_key = (-clear_steps, last_d_goal)
                if best_fallback is None or fb_key < best_fallback:
                    best_fallback = fb_key
                    best_fallback_u = u_cand
                continue
            if traj_cost < best_cost:
                best_cost = traj_cost
                best_u = u_cand

        chosen_u = best_u if best_cost < float("inf") else best_fallback_u
        return aid, {name: round(float(chosen_u[i]), 4) for i, name in enumerate(model.param_names)}


__all__ = [
    "ContinuousControlSynthesizer",
    "DynamicEntityTracker",
    "LinearJacobianModel",
    "SE2ActionEffect",
    "SE2KinematicModel",
    "TrackedEntityState",
    "extract_continuous_pose",
    "wrap_angle_rad",
]
