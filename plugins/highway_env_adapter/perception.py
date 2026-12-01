"""Domain-agnostic perception lifting from `highway-env` telemetry into `SymbolicObservation`."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from hbllm.hcir.planning.universal import ActionSchema, GoalSpec, SymbolicObservation
from hbllm.hcir.world.percept import ActuatorSchema, TerminalSignal


@dataclass
class HighwayEpisodeFrame:
    """Episode-fixed world-to-grid transform so consecutive `facts` share one Euclidean frame."""

    origin_x: float
    origin_y: float
    scale: float
    shape_hw: tuple[int, int]

    def world_to_xy(self, wx: float, wy: float) -> tuple[float, float]:
        """Map world coordinates `(wx, wy)` in meters into positive bounded `(cx, cy)`."""
        cx = (float(wx) - self.origin_x) * self.scale
        cy = (float(wy) - self.origin_y) * self.scale
        return cx, cy

    def xy_to_rc(self, cx: float, cy: float) -> tuple[int, int]:
        """Map positive `(cx, cy)` into `(row, col)` matching `spatiotemporal.py`."""
        h_cells, w_cells = self.shape_hw
        rr = max(0, min(h_cells - 1, int(round((float(h_cells) - 0.5) - cy))))
        cc = max(0, min(w_cells - 1, int(round(cx - 0.5))))
        return rr, cc


class HighwayPerceptionLifter:
    """Lifts `highway-env` vehicle kinematics, lane waypoints, traffic, and road bounds."""

    def __init__(self, *, lookahead_m: float = 18.0) -> None:
        self.lookahead_m = float(lookahead_m)
        self._frame: HighwayEpisodeFrame | None = None
        self._on_road_cache: dict[tuple[int, int], bool] = {}

    def reset(self, env: Any) -> None:
        """Initialize an episode-consistent coordinate frame from the loaded road network."""
        self._on_road_cache.clear()
        uw = env.unwrapped
        veh = getattr(uw, "vehicle", None)
        vx = float(veh.position[0]) if veh is not None else 0.0
        vy = float(veh.position[1]) if veh is not None else 0.0

        spec_id = str(getattr(getattr(env, "spec", None), "id", "") or "")
        road = getattr(uw, "road", None)
        network = getattr(road, "network", None) if road is not None else None
        lanes = list(network.lanes_list()) if network is not None else []

        # Long highway strips span thousands of meters along +x; bounded tracks/intersections fit tightly.
        if "highway" in spec_id or "merge" in spec_id:
            self._frame = HighwayEpisodeFrame(
                origin_x=vx - 30.0,
                origin_y=-40.0,
                scale=0.5,
                shape_hw=(80, 800),
            )
            return

        xs = [vx]
        ys = [vy]
        for ln in lanes[:64]:
            length = float(getattr(ln, "length", 0.0) or 0.0)
            for s in (0.0, 0.5 * length, length):
                try:
                    pt = ln.position(s, 0.0)
                    xs.append(float(pt[0]))
                    ys.append(float(pt[1]))
                except Exception:
                    continue
        min_x = min(xs) - 35.0
        max_x = max(xs) + 35.0
        min_y = min(ys) - 35.0
        max_y = max(ys) + 35.0
        span = max(80.0, max_x - min_x, max_y - min_y)
        scale = min(0.5, 90.0 / span)
        h_cells = max(32, min(160, int(math.ceil((max_y - min_y) * scale)) + 4))
        w_cells = max(32, min(160, int(math.ceil((max_x - min_x) * scale)) + 4))
        self._frame = HighwayEpisodeFrame(
            origin_x=min_x,
            origin_y=min_y,
            scale=scale,
            shape_hw=(h_cells, w_cells),
        )

    def _resolve_waypoints_world(
        self, env: Any, raw_obs: Any
    ) -> tuple[list[tuple[float, float]], float | None]:
        """Compute ordered `(wx, wy)` route waypoints and optional terminal heading."""
        uw = env.unwrapped
        veh = uw.vehicle
        vx, vy = float(veh.position[0]), float(veh.position[1])
        vh = float(veh.heading)

        if isinstance(raw_obs, Mapping) and "desired_goal" in raw_obs:
            dg = np.asarray(raw_obs["desired_goal"], dtype=float)
            obs_cfg = getattr(uw, "config", {}).get("observation", {})
            scales = obs_cfg.get("scales", [100.0, 100.0, 5.0, 5.0, 1.0, 1.0])
            gx = float(dg[0]) * float(scales[0]) if len(dg) >= 1 else vx
            gy = float(dg[1]) * float(scales[1]) if len(dg) >= 2 else vy
            gh: float | None = None
            if len(dg) >= 6 and (abs(float(dg[4])) > 1e-6 or abs(float(dg[5])) > 1e-6):
                gh = math.atan2(float(dg[5]), float(dg[4]))
            return [(gx, gy)], gh

        lane = getattr(veh, "lane", None)
        road = getattr(uw, "road", None)
        network = getattr(road, "network", None) if road is not None else None
        ahead = max(10.0, min(self.lookahead_m, abs(float(veh.speed)) * 1.4 + 8.0))
        offsets = (5.0, 10.0, ahead, max(ahead + 6.0, 22.0), max(ahead + 12.0, 28.0))
        if lane is not None:
            try:
                s_cur, _lat = lane.local_coordinates(veh.position)
                lane_len = float(getattr(lane, "length", 0.0) or 0.0)
                cur_idx = getattr(veh, "lane_index", None)
                nxt_lane = None
                if network is not None and cur_idx is not None and len(cur_idx) >= 2:
                    next_map = network.graph.get(cur_idx[1], {})
                    if next_map:
                        nxt_to = next(iter(next_map.keys()))
                        cand_lanes = next_map[nxt_to]
                        if cand_lanes:
                            preferred_id = (
                                min(int(cur_idx[2]), len(cand_lanes) - 1)
                                if cur_idx[2] is not None
                                else 0
                            )
                            nxt_lane = cand_lanes[max(0, preferred_id)]
                nxt_len = float(getattr(nxt_lane, "length", 0.0) or 0.0) if nxt_lane else 0.0
                pts: list[tuple[float, float]] = []
                last_hd = vh
                for dist in offsets:
                    s_tgt = float(s_cur) + dist
                    if s_tgt <= lane_len or network is None:
                        s_clamp = min(s_tgt, lane_len if lane_len > 0 else s_tgt)
                        pt = lane.position(s_clamp, 0.0)
                        pts.append((float(pt[0]), float(pt[1])))
                        last_hd = float(lane.heading_at(s_clamp))
                    elif nxt_lane is not None and nxt_len > 0.0:
                        rem = min(s_tgt - lane_len, nxt_len)
                        pt = nxt_lane.position(rem, 0.0)
                        pts.append((float(pt[0]), float(pt[1])))
                        last_hd = float(nxt_lane.heading_at(rem))
                if pts:
                    return pts, last_hd
            except Exception:
                pass

        return [(vx + 15.0 * math.cos(vh), vy + 15.0 * math.sin(vh))], vh

    def _resolve_goal_world(self, env: Any, raw_obs: Any) -> tuple[float, float, float | None]:
        """Compute target `(goal_wx, goal_wy, goal_heading)` from parking goal or ahead road lane."""
        pts, hd = self._resolve_waypoints_world(env, raw_obs)
        gx, gy = pts[min(2, len(pts) - 1)]
        return gx, gy, hd

    def _collect_local_barriers(
        self, env: Any, ego_wx: float, ego_wy: float
    ) -> list[tuple[int, int]]:
        """Sample off-road boundary cells around ego into `barriers` for non-parking lanes."""
        frame = self._frame
        if frame is None:
            return []
        uw = env.unwrapped
        road = getattr(uw, "road", None)
        network = getattr(road, "network", None) if road is not None else None
        veh = getattr(uw, "vehicle", None)
        lane = getattr(veh, "lane", None) if veh is not None else None
        spec_id = str(getattr(getattr(env, "spec", None), "id", "") or "")

        # In open parking lots (`parking-v0`), outer curbs sit outside the lot; parked cars are entities.
        if "parking" in spec_id or lane is None or network is None:
            return []

        barriers: set[tuple[int, int]] = set()
        h_cells, w_cells = frame.shape_hw
        ego_cx, ego_cy = frame.world_to_xy(ego_wx, ego_wy)
        ego_r, ego_c = frame.xy_to_rc(ego_cx, ego_cy)
        radius = 8
        lanes = list(network.lanes_list())
        for dr in range(-radius, radius + 1):
            rr = ego_r + dr
            if not (0 <= rr < h_cells):
                continue
            wy = frame.origin_y + ((float(h_cells) - 0.5) - float(rr)) / frame.scale
            for dc in range(-radius, radius + 1):
                cc = ego_c + dc
                if not (0 <= cc < w_cells):
                    continue
                key = (rr, cc)
                on_rd = self._on_road_cache.get(key)
                if on_rd is None:
                    wx = frame.origin_x + (float(cc) + 0.5) / frame.scale
                    pt = np.array([wx, wy], dtype=float)
                    on_rd = any(ln.on_lane(pt, margin=1.5) for ln in lanes)
                    self._on_road_cache[key] = on_rd
                if not on_rd:
                    barriers.add(key)
        return sorted(barriers)

    def _build_actions(
        self, env: Any
    ) -> tuple[tuple[ActionSchema | int, ...], tuple[ActuatorSchema, ...]]:
        """Expose discrete or continuous actuator schemas directly from `env.action_space`."""
        uw = env.unwrapped
        aspace = env.action_space
        if hasattr(aspace, "n"):
            actions = tuple(int(i) for i in range(int(aspace.n)))
            return actions, ()

        # Continuous Box action space
        lows = np.asarray(aspace.low, dtype=float).ravel()
        highs = np.asarray(aspace.high, dtype=float).ravel()
        dim = int(lows.size)
        atype = getattr(uw, "action_type", None)
        param_names: list[str] = []
        if atype is not None:
            if getattr(atype, "longitudinal", False):
                param_names.append("acceleration")
            if getattr(atype, "lateral", False):
                param_names.append("steering")
        if len(param_names) != dim:
            if dim == 1:
                param_names = ["steering"]
            elif dim == 2:
                param_names = ["acceleration", "steering"]
            else:
                param_names = [f"u{i}" for i in range(dim)]

        bounds = {param_names[i]: (float(lows[i]), float(highs[i])) for i in range(dim)}
        act_schema = ActuatorSchema(
            actuator_id="drive",
            kind="continuous",
            bounds=bounds,
        )
        action_schema = ActionSchema(
            action_id="drive",
            action_type="continuous",
            params_schema={"bounds": dict(bounds)},
        )
        return (action_schema,), (act_schema,)

    def lift(
        self,
        env: Any,
        raw_obs: Any,
        *,
        info: Mapping[str, Any] | None = None,
        terminated: bool = False,
        truncated: bool = False,
        step_index: int = 0,
    ) -> SymbolicObservation:
        """Lift one `highway-env` step into a domain-blind `SymbolicObservation`."""
        if self._frame is None:
            self.reset(env)
        assert self._frame is not None
        frame = self._frame

        uw = env.unwrapped
        veh = uw.vehicle
        ego_wx, ego_wy = float(veh.position[0]), float(veh.position[1])
        ego_h = float(veh.heading)
        ego_spd = float(veh.speed)

        ego_cx, ego_cy = frame.world_to_xy(ego_wx, ego_wy)
        ego_r, ego_c = frame.xy_to_rc(ego_cx, ego_cy)

        wp_world, _g_hd = self._resolve_waypoints_world(env, raw_obs)
        g_wx, g_wy = wp_world[min(2, len(wp_world) - 1)]
        g_cx, g_cy = frame.world_to_xy(g_wx, g_wy)
        waypoints = [
            (round(wx_c, 4), round(wy_c, 4))
            for wx_c, wy_c in (frame.world_to_xy(px, py) for px, py in wp_world)
        ]

        road = getattr(uw, "road", None)
        other_vehicles = [v for v in (getattr(road, "vehicles", ()) or ()) if v is not veh]
        entities: list[dict[str, Any]] = []
        for idx, ov in enumerate(other_vehicles):
            ox_c, oy_c = frame.world_to_xy(float(ov.position[0]), float(ov.position[1]))
            orr, occ = frame.xy_to_rc(ox_c, oy_c)
            if 0 <= orr < frame.shape_hw[0] and 0 <= occ < frame.shape_hw[1]:
                entities.append(
                    {
                        "id": f"veh_{idx}",
                        "feat": 2,
                        "pos": (orr, occ),
                        "size": 2,
                        "radius": round(max(1.2, 4.8 * frame.scale), 2),
                        "reachable": True,
                    }
                )

        crashed = bool(getattr(veh, "crashed", False) or (info or {}).get("crashed", False))
        is_success = bool((info or {}).get("is_success", False))
        terminal: TerminalSignal | None = None
        if crashed:
            terminal = TerminalSignal.FAILURE
        elif is_success:
            terminal = TerminalSignal.SUCCESS
        elif truncated:
            terminal = TerminalSignal.TIMEOUT

        dist_world = math.hypot(g_wx - ego_wx, g_wy - ego_wy)
        dist_grid = math.hypot(g_cx - ego_cx, g_cy - ego_cy)
        barriers = self._collect_local_barriers(env, ego_wx, ego_wy)
        avail_actions, actuators = self._build_actions(env)

        facts: dict[str, Any] = {
            "agent_x": round(ego_cx, 4),
            "agent_y": round(ego_cy, 4),
            "agent_theta": round(ego_h, 4),
            "agent_speed": round(ego_spd * frame.scale, 4),
            "ego_r": ego_r,
            "ego_c": ego_c,
            "goal_x": round(g_cx, 4),
            "goal_y": round(g_cy, 4),
            "crashed": int(crashed),
            "on_road": int(bool(getattr(veh, "on_road", True))),
        }

        meta: dict[str, Any] = {
            "perceptual_graph": {
                "shape": frame.shape_hw,
                "ego": (ego_r, ego_c),
                "barriers": barriers,
                "entities": entities,
                "continuous": True,
                "waypoints": waypoints,
            },
            "waypoints": waypoints,
            "step": int(step_index),
            "world_dist": round(dist_world, 3),
            "fatal_features": [2],
        }
        if terminal is not None:
            meta["terminal"] = terminal

        target_facts: dict[str, Any] = {
            "agent_x": round(g_cx, 4),
            "agent_y": round(g_cy, 4),
        }
        if isinstance(raw_obs, Mapping) and "desired_goal" in raw_obs and _g_hd is not None:
            target_facts["agent_theta"] = round(float(_g_hd), 4)

        return SymbolicObservation(
            facts=facts,
            available_actions=avail_actions,
            goals=(
                GoalSpec(
                    goal_id="drive_waypoint",
                    target_facts=target_facts,
                ),
            ),
            goal_distance=round(dist_grid, 4),
            context_id=str(getattr(getattr(env, "spec", None), "id", "highway_env")),
            metadata=meta,
            actuators=actuators,
        )


__all__ = ["HighwayEpisodeFrame", "HighwayPerceptionLifter"]
