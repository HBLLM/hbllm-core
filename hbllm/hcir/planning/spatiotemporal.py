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
from hbllm.hcir.planning.belief_tree import InteractiveAgentPredictor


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

    def __init__(
        self,
        *,
        max_assoc_dist: float = 2.5,
        max_occlusion_ttl: int = 4,
        max_static_occlusion_ttl: int = 256,
    ) -> None:
        self.max_assoc_dist = max_assoc_dist
        self.max_occlusion_ttl = max_occlusion_ttl
        self.max_static_occlusion_ttl = max_static_occlusion_ttl
        self._next_id = 1
        self._step = 0
        self._last_shape_hw: tuple[int, int] = (32, 32)
        self.tracks: dict[int, TrackedEntityState] = {}
        self.intent_predictor = InteractiveAgentPredictor()

    def clear(self) -> None:
        self._next_id = 1
        self._step = 0
        self._last_shape_hw = (32, 32)
        self.tracks.clear()
        self.intent_predictor.clear()

    def reset_episode(self) -> None:
        self.tracks.clear()
        self.intent_predictor.clear()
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
        visible_bounds: tuple[int, int, int, int] | None = None,
        shroud_cells: set[tuple[int, int]] | None = None,
    ) -> None:
        """Associate current visible entities with prior tracks and project occluded ones."""
        if not isinstance(pg, Mapping):
            return
        self._step += 1
        eff_vis_bounds = visible_bounds if visible_bounds is not None else pg.get("visible_bounds")
        eff_shroud_cells = shroud_cells if shroud_cells is not None else pg.get("shroud_cells")
        f_feats = fatal_features or set()
        f_shapes = fatal_shapes or set()
        g_feats = goal_features or set()
        g_shapes = goal_shapes or set()

        shape_hw = pg.get("shape") or (32, 32)
        h_lim = max(1, int(shape_hw[0]))
        w_lim = max(1, int(shape_hw[1]))
        self._last_shape_hw = (h_lim, w_lim)
        is_continuous = bool(pg.get("continuous"))
        eff_assoc = (
            max(self.max_assoc_dist, min(12.0, 0.15 * float(max(h_lim, w_lim))))
            if is_continuous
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

        # Retain Spelke object permanence for occluded objects that disappeared outside visible FOV
        for tid in unmatched_tracks:
            prev = self.tracks[tid]
            age = self._step - prev.last_seen_step
            moved = math.hypot(prev.vel[0], prev.vel[1]) > 0.15
            pred_r = max(0.0, min(float(h_lim - 1), prev.pos[0] + prev.vel[0]))
            pred_c = max(0.0, min(float(w_lim - 1), prev.pos[1] + prev.vel[1]))
            ego_overlapping = (
                ego_pos is not None and math.hypot(ego_pos[0] - pred_r, ego_pos[1] - pred_c) < 0.75
            )
            # Prune if ego is already standing on the expected occluded position (disconfirmed/consumed)
            if ego_overlapping and not is_continuous:
                continue
            pr_i, pc_i = int(round(pred_r)), int(round(pred_c))
            is_hidden_now = False
            if eff_shroud_cells is not None and (pr_i, pc_i) in eff_shroud_cells:
                is_hidden_now = True
            elif (
                isinstance(eff_vis_bounds, (list, tuple))
                and len(eff_vis_bounds) == 4
                and not (
                    int(eff_vis_bounds[0]) <= pr_i <= int(eff_vis_bounds[1])
                    and int(eff_vis_bounds[2]) <= pc_i <= int(eff_vis_bounds[3])
                )
            ):
                is_hidden_now = True

            if moved:
                if age > self.max_occlusion_ttl:
                    continue
            else:
                # If visible inside FOV and gone without ego stepping on it, disconfirm it.
                if (
                    eff_vis_bounds is not None
                    and not is_hidden_now
                    and not (is_continuous and ego_overlapping)
                ):
                    continue
                if not (
                    is_hidden_now
                    or prev.is_fatal
                    or prev.is_goal
                    or (is_continuous and ego_overlapping)
                ):
                    continue
                ttl = (
                    6
                    if (is_continuous and ego_overlapping)
                    else (
                        self.max_static_occlusion_ttl if is_hidden_now else self.max_occlusion_ttl
                    )
                )
                if age > ttl:
                    continue

            is_fatal, is_goal = self._entity_fatal_or_goal(
                prev.feat, prev.size, prev.shape, f_feats, f_shapes, g_feats, g_shapes
            )
            updated[tid] = TrackedEntityState(
                track_id=tid,
                feat=prev.feat,
                pos=(pred_r, pred_c) if moved else prev.pos,
                vel=prev.vel,
                size=prev.size,
                shape=prev.shape,
                cells=((pr_i, pc_i),) if moved else (prev.cells or ((pr_i, pc_i),)),
                last_seen_step=prev.last_seen_step,
                occluded=True,
                reachable=prev.reachable,
                geo_dist=prev.geo_dist,
                paired=prev.paired,
                is_fatal=is_fatal or prev.is_fatal,
                is_goal=is_goal or prev.is_goal,
            )

        self.tracks = updated
        for tid, tr in self.tracks.items():
            if not tr.occluded:
                self.intent_predictor.observe(tid, tr.pos, tr.vel, ego_pos=ego_pos)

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
            if moving_solid:
                tx, ty, tvx, tvy, rad = self.intent_predictor.project_threat(
                    tr.track_id, tx, ty, tvx, tvy, rad
                )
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
    mean_speed: float = 0.0
    min_speed: float = 0.0
    samples: int = 0

    def update(
        self,
        dtheta: float,
        dfwd: float,
        dlat: float,
        dspeed: float,
        *,
        prev_speed: float = 0.0,
    ) -> None:
        n = self.samples
        w = 1.0 / float(n + 1) if n < 4 else 0.35
        self.delta_theta = wrap_angle_rad((1.0 - w) * self.delta_theta + w * dtheta)
        self.fwd_disp = (1.0 - w) * self.fwd_disp + w * dfwd
        self.lat_disp = (1.0 - w) * self.lat_disp + w * dlat
        self.delta_speed = (1.0 - w) * self.delta_speed + w * dspeed
        self.mean_speed = (1.0 - w) * self.mean_speed + w * prev_speed
        self.min_speed = prev_speed if n == 0 else min(self.min_speed, prev_speed)
        self.samples += 1

    def predict(
        self, x: float, y: float, theta: float, speed: float
    ) -> tuple[float, float, float, float]:
        nxt_theta = wrap_angle_rad(theta + self.delta_theta)
        mid_theta = wrap_angle_rad(theta + 0.5 * self.delta_theta)
        cos_t = math.cos(mid_theta)
        sin_t = math.sin(mid_theta)
        # Scale longitudinal displacement smoothly by speed when speed-varying actions exist
        eff_fwd = self.fwd_disp
        if self.mean_speed > 0.25 and abs(self.delta_speed) > 0.05:
            ratio = max(0.0, min(2.0, (speed + 0.5 * self.delta_speed) / self.mean_speed))
            eff_fwd = self.fwd_disp * ratio
        nxt_x = x + eff_fwd * cos_t - self.lat_disp * sin_t
        nxt_y = y + eff_fwd * sin_t + self.lat_disp * cos_t
        nxt_speed = speed + self.delta_speed
        if self.min_speed >= -1e-4 and self.delta_speed <= 0.0:
            nxt_speed = max(0.0, nxt_speed)
        return nxt_x, nxt_y, nxt_theta, nxt_speed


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
            eff.update(dtheta, dfwd, dlat, dspeed, prev_speed=p_spd)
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
        # Trace-bounded forgetting preserves symmetry and positive-definiteness (PSD) forever
        forget = 0.99 if self.bilinear_speed else 0.98
        p_new = self.P - np.outer(k_gain, phi @ self.P)
        if float(np.trace(p_new)) < 180.0:
            p_new = p_new / forget
        self.P = 0.5 * (p_new + p_new.T) + 1e-4 * np.eye(self.P.shape[0], dtype=float)
        self.last_u = u_raw
        self.samples += 1

    def predict_delta(self, u_vec: np.ndarray, *, speed: float = 0.0) -> np.ndarray:
        phi = self._features(u_vec, float(speed))
        return self.B @ phi

    def predict_delta_batch(self, u_mat: np.ndarray, speeds: np.ndarray) -> np.ndarray:
        """Vectorized ``Δstate`` prediction for a batch of controls ``(N, m)`` and speeds ``(N,)``."""
        n = int(u_mat.shape[0])
        ones = np.ones((n, 1), dtype=float)
        if not self.bilinear_speed:
            phi = np.hstack([u_mat, ones])
        else:
            s_col = speeds.reshape(n, 1)
            phi = np.hstack([u_mat, s_col, u_mat * s_col, ones])
        return phi @ self.B.T


class ContinuousControlSynthesizer:
    """Empirical Box-bounded continuous control identifier & trajectory shooting MPC."""

    def __init__(self) -> None:
        self.models: dict[str | int, LinearJacobianModel] = {}
        self._stall_steps: dict[str | int, int] = {}

    def clear(self) -> None:
        self.models.clear()
        self._stall_steps.clear()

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
        if abs(dx) < 1e-4 and abs(dy) < 1e-4 and abs(c_spd) < 0.02:
            self._stall_steps[action_id] = self._stall_steps.get(action_id, 0) + 1
            if self._stall_steps[action_id] >= 3:
                model.P = model.P + 5.0 * np.eye(model.P.shape[0], dtype=float)
        else:
            self._stall_steps[action_id] = 0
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
        waypoints: Sequence[tuple[float, float]] = (),
        max_speed: float | None = None,
    ) -> tuple[str | int, dict[str, float]] | None:
        """Choose continuous parameters via exploration probe or vectorized 2-stage MPC."""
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

        # Unipolar actuators (e.g., [0, 1] thrust/throttle/brake) can oppose each other if excited together.
        spans = his - los
        is_unipolar = (los >= -1e-6) | (np.abs(los + his) > 1e-4)
        multi_unipolar = int(np.count_nonzero(is_unipolar)) >= 2
        neutral = np.where(is_unipolar, los + 0.04 * spans, mids)

        # Gentle excitation phase (or unstick stall recovery)
        stalled = self._stall_steps.get(aid, 0) >= 3 and abs(p_spd) < 0.05
        req_samples = max(3, m + 2) if multi_unipolar else max(3, m + 1)
        if model.samples < req_samples or stalled:
            if multi_unipolar:
                u = neutral.copy()
                idx = (self._stall_steps.get(aid, 0) + model.samples) if stalled else model.samples
                axis = idx % m
                if not bool(is_unipolar[axis]):
                    sign = 1.0 if (idx // m) % 2 == 0 else -1.0
                    u[axis] = float(
                        np.clip(
                            neutral[axis] + sign * (0.28 if stalled else 0.18) * spans[axis],
                            los[axis],
                            his[axis],
                        )
                    )
                else:
                    frac = 0.72 if stalled else 0.45
                    u[axis] = float(np.clip(los[axis] + frac * spans[axis], los[axis], his[axis]))
                return aid, {
                    name: round(float(u[i]), 4) for i, name in enumerate(model.param_names)
                }

            u = mids.copy()
            if stalled:
                for ax in range(m):
                    if abs(los[ax] + his[ax]) > 1e-4:
                        u[ax] = float(np.clip(mids[ax] + 0.35 * spans[ax], los[ax], his[ax]))
                idx_s = self._stall_steps.get(aid, 0)
                if p_th is not None and m >= 2:
                    for ax in range(m):
                        if abs(los[ax] + his[ax]) <= 1e-4:
                            u[ax] = float(
                                np.clip(
                                    mids[ax] + (0.15 if idx_s % 2 == 0 else -0.15) * spans[ax],
                                    los[ax],
                                    his[ax],
                                )
                            )
                        else:
                            u[ax] = float(np.clip(his[ax] * 0.8 + mids[ax] * 0.2, los[ax], his[ax]))
            elif p_th is not None and m >= 2:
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

        # Vectorized shooting MPC over candidate grid + 2-stage piecewise sequence refinement
        has_heading = p_th is not None
        if m == 1 and has_heading:
            fine_frac = np.array(
                [-1.0, -0.6, -0.35, -0.2, -0.1, -0.04, 0.0, 0.04, 0.1, 0.2, 0.35, 0.6, 1.0],
                dtype=float,
            )
            grid_axes = [
                np.linspace(los[0], his[0], 13)
                if abs(los[0] + his[0]) > 1e-4
                else mids[0] + 0.5 * (his[0] - los[0]) * fine_frac
            ]
        elif m <= 2 and has_heading:
            sym_frac = np.array([-1.0, -0.6, -0.3, -0.12, 0.0, 0.12, 0.3, 0.6, 1.0], dtype=float)
            asym_frac = np.array([-1.0, -0.5, -0.2, 0.0, 0.2, 0.5, 1.0], dtype=float)
            grid_axes = [
                mids[i]
                + 0.5 * (his[i] - los[i]) * (asym_frac if abs(los[i] + his[i]) > 1e-4 else sym_frac)
                for i in range(m)
            ]
        else:
            levels = 7 if m <= 2 else (5 if m == 3 else 3)
            grid_axes = [np.linspace(los[i], his[i], levels) for i in range(m)]
        mesh = np.meshgrid(*grid_axes, indexing="ij")
        candidates = np.stack([arr.ravel() for arr in mesh], axis=1)

        gx, gy = goal_xy
        h_cells, w_cells = bounds_hw
        obs_mask = np.zeros((h_cells, w_cells), dtype=bool)
        if obstacles:
            for r_obs, c_obs in obstacles:
                if 0 <= r_obs < h_cells and 0 <= c_obs < w_cells:
                    obs_mask[r_obs, c_obs] = True

        threat_arr = (
            np.asarray(dynamic_threats, dtype=float).reshape(-1, 5)
            if dynamic_threats
            else np.empty((0, 5), dtype=float)
        )

        wp_arr = (
            np.asarray(waypoints, dtype=float).reshape(-1, 2)
            if len(waypoints) >= 2
            else np.empty((0, 2), dtype=float)
        )
        curve_ahead = 0.0
        if wp_arr.shape[0] >= 2:
            segs = np.diff(wp_arr, axis=0)
            seg_lens = np.hypot(segs[:, 0], segs[:, 1])
            valid_seg = seg_lens > 1e-4
            if np.count_nonzero(valid_seg) >= 2:
                seg_dirs = np.arctan2(segs[valid_seg, 1], segs[valid_seg, 0])
                d_angs = np.abs((np.diff(seg_dirs) + math.pi) % (2.0 * math.pi) - math.pi)
                curve_ahead = float(np.max(d_angs))
                if has_heading and p_th is not None:
                    entry_turn = abs(wrap_angle_rad(float(seg_dirs[0]) - float(p_th)))
                    curve_ahead = max(curve_ahead, 0.7 * entry_turn)
            segs_ab = segs
            seg_ab_len2 = np.maximum(1e-8, np.sum(segs_ab * segs_ab, axis=1))
        else:
            segs_ab = np.empty((0, 2), dtype=float)
            seg_ab_len2 = np.empty((0,), dtype=float)

        horizon = 12 if (has_heading and m <= 2) else 6
        start_th = float(p_th) if p_th is not None else 0.0

        def _rollout_batch(
            u_seq: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            n_cand, h_steps, _ = u_seq.shape
            cx = np.full(n_cand, px, dtype=float)
            cy = np.full(n_cand, py, dtype=float)
            cth = np.full(n_cand, start_th, dtype=float)
            cspd = np.full(n_cand, p_spd, dtype=float)
            alive = np.ones(n_cand, dtype=bool)
            clear_steps = np.zeros(n_cand, dtype=int)
            last_d_goal = np.full(n_cand, math.hypot(gx - px, gy - py), dtype=float)

            # Penalize abrupt initial step change + high-frequency piecewise jumps
            traj_cost = 0.03 * np.sum((u_seq[:, 0, :] - model.last_u[None, :]) ** 2, axis=1)
            if h_steps > 1:
                du = np.diff(u_seq, axis=1)
                traj_cost += 0.015 * np.sum(du * du, axis=(1, 2))

            has_wps = wp_arr.shape[0] >= 2
            has_threats = threat_arr.shape[0] > 0

            for t in range(1, h_steps + 1):
                if not np.any(alive):
                    break
                delta = model.predict_delta_batch(u_seq[:, t - 1, :], cspd)
                prev_cx = cx.copy()
                prev_cy = cy.copy()
                if has_heading:
                    dtheta = delta[:, 2]
                    dfwd = delta[:, 0]
                    dlat = delta[:, 1]
                    mid_th = (cth + 0.5 * dtheta + math.pi) % (2.0 * math.pi) - math.pi
                    cth = (cth + dtheta + math.pi) % (2.0 * math.pi) - math.pi
                    cos_m = np.cos(mid_th)
                    sin_m = np.sin(mid_th)
                    cx = cx + dfwd * cos_m - dlat * sin_m
                    cy = cy + dfwd * sin_m + dlat * cos_m
                    cspd = cspd + delta[:, 3]
                else:
                    cx = cx + delta[:, 0]
                    cy = cy + delta[:, 1]

                in_bounds = (
                    (cx >= 0.25)
                    & (cx <= float(w_cells) - 0.25)
                    & (cy >= 0.25)
                    & (cy <= float(h_cells) - 0.25)
                )
                rr = np.clip(np.rint((float(h_cells) - 0.5) - cy).astype(int), 0, h_cells - 1)
                cc = np.clip(np.rint(cx - 0.5).astype(int), 0, w_cells - 1)
                safe = alive & in_bounds & (~obs_mask[rr, cc])

                if has_threats and np.any(safe):
                    s_idx = np.flatnonzero(safe)
                    tx_mid = threat_arr[:, 0] + threat_arr[:, 2] * (t - 0.5)
                    ty_mid = threat_arr[:, 1] + threat_arr[:, 3] * (t - 0.5)
                    tx_end = threat_arr[:, 0] + threat_arr[:, 2] * t
                    ty_end = threat_arr[:, 1] + threat_arr[:, 3] * t
                    trad = threat_arr[:, 4][None, :]
                    mid_x = 0.5 * (prev_cx[s_idx] + cx[s_idx])
                    mid_y = 0.5 * (prev_cy[s_idx] + cy[s_idx])
                    d_mid = np.hypot(
                        mid_x[:, None] - tx_mid[None, :], mid_y[:, None] - ty_mid[None, :]
                    )
                    d_end = np.hypot(
                        cx[s_idx, None] - tx_end[None, :], cy[s_idx, None] - ty_end[None, :]
                    )
                    hit = np.any((d_mid <= trad) | (d_end <= trad), axis=1)
                    safe[s_idx[hit]] = False

                alive = safe
                if not np.any(alive):
                    break

                clear_steps[alive] = t
                d_goal = np.hypot(gx - cx, gy - cy)
                last_d_goal = np.where(alive, d_goal, last_d_goal)
                step_cost = d_goal.copy()

                if has_wps:
                    a = wp_arr[:-1]
                    ap_x = cx[:, None] - a[None, :, 0]
                    ap_y = cy[:, None] - a[None, :, 1]
                    proj = np.clip(
                        (ap_x * segs_ab[None, :, 0] + ap_y * segs_ab[None, :, 1])
                        / seg_ab_len2[None, :],
                        0.0,
                        1.0,
                    )
                    dx_seg = ap_x - proj * segs_ab[None, :, 0]
                    dy_seg = ap_y - proj * segs_ab[None, :, 1]
                    cte = np.sqrt(np.min(dx_seg * dx_seg + dy_seg * dy_seg, axis=1))
                    step_cost = step_cost + 1.8 * cte

                if has_heading:
                    des_th = np.arctan2(gy - cy, gx - cx)
                    ang_err = np.abs((des_th - cth + math.pi) % (2.0 * math.pi) - math.pi)
                    if goal_theta is not None:
                        blend = 1.0 / (1.0 + 0.25 * d_goal * d_goal)
                        pose_err = np.abs((goal_theta - cth + math.pi) % (2.0 * math.pi) - math.pi)
                        step_cost = (
                            step_cost + 0.35 * (1.0 - blend) * ang_err + 0.85 * blend * pose_err
                        )
                        step_cost = step_cost + (0.08 + 0.45 * blend) * np.abs(cspd) / (
                            1.0 + d_goal
                        )
                    else:
                        step_cost = step_cost + 0.35 * ang_err
                        eff_turn = np.maximum(ang_err, 0.55 * curve_ahead) if has_wps else ang_err
                        abs_spd = np.abs(cspd)
                        brake_mask = (eff_turn > 0.25) & (abs_spd > 1.5)
                        step_cost = step_cost + np.where(
                            brake_mask,
                            (1.2 + 2.0 * eff_turn) * (eff_turn - 0.25) * (abs_spd - 1.5),
                            0.0,
                        )
                        spd_cap = 4.2 if (has_wps and curve_ahead > 0.40) else 5.8
                        cap_mask = (~brake_mask) & (abs_spd > spd_cap)
                        step_cost = step_cost + np.where(
                            cap_mask, 0.65 * ((abs_spd - spd_cap) ** 2), 0.0
                        )
                        step_cost = step_cost + 0.08 * abs_spd / (1.0 + d_goal)

                if max_speed is not None:
                    abs_spd_lim = np.abs(cspd)
                    lim_val = max(0.0, float(max_speed))
                    over = np.maximum(0.0, abs_spd_lim - lim_val)
                    step_cost = step_cost + 24.0 * (over * over + 0.5 * over)
                    if lim_val <= 0.05:
                        # Strongly hold stationary position rather than creeping through stop zone
                        step_cost = step_cost + 14.0 * np.hypot(cx - px, cy - py)

                traj_cost = np.where(alive, traj_cost + step_cost, traj_cost)

            return alive, traj_cost, clear_steps, last_d_goal

        # Stage 1: Evaluate all constant-control trajectories vectorized
        u_seq1 = np.broadcast_to(candidates[:, None, :], (candidates.shape[0], horizon, m)).copy()
        alive1, cost1, clear1, dlast1 = _rollout_batch(u_seq1)

        best_u = mids
        best_cost = float("inf")
        best_fb_key: tuple[int, float] | None = None
        best_fb_u = mids

        if np.any(alive1):
            surv_idx = np.flatnonzero(alive1)
            win = surv_idx[int(np.argmin(cost1[surv_idx]))]
            best_cost = float(cost1[win])
            best_u = candidates[win]
        else:
            order_fb = np.lexsort((dlast1, -clear1))
            fb = int(order_fb[0])
            best_fb_key = (-int(clear1[fb]), float(dlast1[fb]))
            best_fb_u = candidates[fb]

        # Stage 2: 2-phase piecewise refinement [(u_0 for t=1..split), (u_1 for t=split+1..H)]
        if horizon >= 6 and m >= 1:
            split_t = max(2, horizon // 3)
            rank_score = np.where(alive1, cost1, 1e6 - 1e3 * clear1 + dlast1)
            top_k = np.argsort(rank_score)[: min(8, candidates.shape[0])]

            # Compact second-stage policies: hold, straighten, counter-steer, moderate/brake
            u1_list: list[np.ndarray] = []
            for idx_k in top_k:
                u0 = candidates[idx_k]
                u1_vars = [u0.copy()]
                u_zero = u0.copy()
                for ax in range(m):
                    if abs(los[ax] + his[ax]) <= 1e-4:
                        u_zero[ax] = mids[ax]
                u1_vars.append(u_zero)
                # Reverse symmetric axes (e.g., S-curve counter-steer / opposite curvature)
                for mult in (-0.6, -1.0):
                    u_rev = u0.copy()
                    for ax in range(m):
                        if abs(los[ax] + his[ax]) <= 1e-4:
                            u_rev[ax] = float(
                                np.clip(mids[ax] + mult * (u0[ax] - mids[ax]), los[ax], his[ax])
                            )
                    u1_vars.append(u_rev)
                # Decelerate / modulate asymmetric or second axis if present
                if m >= 2:
                    for ax in range(m):
                        if abs(los[ax] + his[ax]) <= 1e-4:
                            continue
                        for frac in (0.0, 0.35, -0.5):
                            u_mod = u_zero.copy()
                            u_mod[ax] = float(
                                np.clip(
                                    mids[ax] + 0.5 * (his[ax] - los[ax]) * frac, los[ax], his[ax]
                                )
                            )
                            u1_vars.append(u_mod)
                # Build piecewise horizon tensor rows
                for u1 in u1_vars:
                    row = np.empty((horizon, m), dtype=float)
                    row[:split_t, :] = u0
                    row[split_t:, :] = u1
                    u1_list.append(row)

            if u1_list:
                u_seq2 = np.stack(u1_list, axis=0)
                alive2, cost2, clear2, dlast2 = _rollout_batch(u_seq2)
                if np.any(alive2):
                    surv2 = np.flatnonzero(alive2)
                    win2 = surv2[int(np.argmin(cost2[surv2]))]
                    if float(cost2[win2]) < best_cost:
                        best_cost = float(cost2[win2])
                        best_u = u_seq2[win2, 0, :]
                elif best_cost == float("inf"):
                    order_fb2 = np.lexsort((dlast2, -clear2))
                    fb2 = int(order_fb2[0])
                    fb_key2 = (-int(clear2[fb2]), float(dlast2[fb2]))
                    if best_fb_key is None or fb_key2 < best_fb_key:
                        best_fb_u = u_seq2[fb2, 0, :]

        chosen_u = best_u if best_cost < float("inf") else best_fb_u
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
