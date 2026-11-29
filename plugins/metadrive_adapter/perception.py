"""Domain-agnostic perception lifting from MetaDrive 3D vehicle telemetry into `SymbolicObservation`."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from hbllm.hcir.planning.universal import ActionSchema, GoalSpec, SymbolicObservation
from hbllm.hcir.world.percept import ActuatorSchema, TerminalSignal


@dataclass
class MetaDriveEpisodeFrame:
    """Episode-fixed world-to-grid transform so consecutive `facts` share one Euclidean frame."""

    origin_x: float
    origin_y: float
    scale: float
    shape_hw: tuple[int, int]

    def world_to_xy(self, wx: float, wy: float) -> tuple[float, float]:
        """Map MetaDrive world meters `(wx, wy)` into positive `(cx, cy)`."""
        return (float(wx) - self.origin_x) * self.scale, (float(wy) - self.origin_y) * self.scale

    def xy_to_rc(self, cx: float, cy: float) -> tuple[int, int]:
        """Map positive `(cx, cy)` into `(row, col)` matching `spatiotemporal.py`."""
        h_cells, w_cells = self.shape_hw
        rr = max(0, min(h_cells - 1, int(round((float(h_cells) - 0.5) - cy))))
        cc = max(0, min(w_cells - 1, int(round(cx - 0.5))))
        return rr, cc


class MetaDrivePerceptionLifter:
    """Lifts MetaDrive ego state, route waypoints, road boundaries, and traffic into HCIR."""

    def __init__(self, *, lookahead_m: float = 18.0) -> None:
        self.lookahead_m = float(lookahead_m)
        self._frame: MetaDriveEpisodeFrame | None = None
        self._on_road_cache: dict[tuple[int, int], bool] = {}
        self._network_lanes: list[tuple[float, float, float, float, Any]] = []

    def reset(self, env: Any) -> None:
        """Build a fixed world-coordinate frame covering the scenario's road blocks."""
        self._on_road_cache.clear()
        self._network_lanes.clear()
        agent = env.agent
        ax, ay = float(agent.position[0]), float(agent.position[1])
        xs = [ax]
        ys = [ay]

        cur_map = getattr(env, "current_map", None)
        road_net = getattr(cur_map, "road_network", None) if cur_map is not None else None
        graph = getattr(road_net, "graph", None)
        if isinstance(graph, Mapping):
            for out_edges in graph.values():
                if not isinstance(out_edges, Mapping):
                    continue
                for lanes in out_edges.values():
                    for ln in lanes or ():
                        length = float(getattr(ln, "length", 0.0) or 0.0)
                        lxs: list[float] = []
                        lys: list[float] = []
                        for s in np.linspace(0.0, length, 5):
                            try:
                                pt = ln.position(float(s), 0.0)
                                px, py = float(pt[0]), float(pt[1])
                                xs.append(px)
                                ys.append(py)
                                lxs.append(px)
                                lys.append(py)
                            except Exception:
                                continue
                        if lxs and lys:
                            pad = 6.0
                            self._network_lanes.append(
                                (min(lxs) - pad, max(lxs) + pad, min(lys) - pad, max(lys) + pad, ln)
                            )

        min_x = min(xs) - 45.0
        max_x = max(xs) + 45.0
        min_y = min(ys) - 45.0
        max_y = max(ys) + 45.0
        span = max(80.0, max_x - min_x, max_y - min_y)
        scale = 0.5 if span <= 1200.0 else max(0.25, 600.0 / span)
        h_cells = max(32, int(math.ceil((max_y - min_y) * scale)) + 4)
        w_cells = max(32, int(math.ceil((max_x - min_x) * scale)) + 4)
        self._frame = MetaDriveEpisodeFrame(
            origin_x=min_x,
            origin_y=min_y,
            scale=scale,
            shape_hw=(h_cells, w_cells),
        )

    @staticmethod
    def _all_ref_lanes(env: Any) -> list[Any]:
        """Collect active reference and upcoming lanes along the vehicle navigation route."""
        nav = getattr(env.agent, "navigation", None)
        lanes: list[Any] = []
        if nav is not None:
            for attr in ("current_ref_lanes", "next_ref_lanes"):
                seq = getattr(nav, attr, None)
                if seq:
                    lanes.extend(seq)
            if not lanes and getattr(nav, "current_lane", None) is not None:
                lanes.append(nav.current_lane)
        return lanes

    def _resolve_waypoints_world(self, env: Any) -> list[tuple[float, float]]:
        """Sample ordered centerline waypoints ``[+6, +12, +18, +26, +34]m`` along route."""
        agent = env.agent
        ax, ay = float(agent.position[0]), float(agent.position[1])
        ah = float(agent.heading_theta)
        nav = getattr(agent, "navigation", None)
        ref_lanes = list(getattr(nav, "current_ref_lanes", ()) or ()) if nav is not None else []
        cur_lane = getattr(nav, "current_lane", None) if nav is not None else None
        # Prefer the route's reference lane so intersections/roundabouts never snap to cross-streets
        track_lane = None
        if ref_lanes:
            if cur_lane in ref_lanes:
                track_lane = cur_lane
            else:
                track_lane = min(
                    ref_lanes,
                    key=lambda ln: abs(float(ln.local_coordinates(agent.position)[1])),
                )
        else:
            track_lane = cur_lane

        spd = abs(float(agent.speed))
        base_ahead = max(12.0, min(self.lookahead_m, spd * 1.3 + 10.0))
        offsets = (6.0, 12.0, base_ahead, max(base_ahead + 8.0, 26.0), max(base_ahead + 16.0, 34.0))
        if track_lane is not None:
            try:
                s_cur, _lat = track_lane.local_coordinates(agent.position)
                lane_len = float(getattr(track_lane, "length", 0.0) or 0.0)
                nxt_lanes = (
                    list(getattr(nav, "next_ref_lanes", ()) or ()) if nav is not None else []
                )
                lane_idx = ref_lanes.index(track_lane) if track_lane in ref_lanes else 0
                nxt_lane = nxt_lanes[min(lane_idx, len(nxt_lanes) - 1)] if nxt_lanes else None
                nxt_len = float(getattr(nxt_lane, "length", 0.0) or 0.0) if nxt_lane else 0.0
                pts: list[tuple[float, float]] = []
                for dist in offsets:
                    s_tgt = float(s_cur) + dist
                    if s_tgt <= lane_len:
                        pt = track_lane.position(s_tgt, 0.0)
                        pts.append((float(pt[0]), float(pt[1])))
                    elif nxt_lane is not None and nxt_len > 0.0:
                        rem = max(0.0, s_tgt - lane_len)
                        pt = nxt_lane.position(min(rem, nxt_len), 0.0)
                        pts.append((float(pt[0]), float(pt[1])))
                if not pts and nav is not None and hasattr(nav, "get_checkpoints"):
                    ck0, _ck1 = nav.get_checkpoints()
                    if len(ck0) >= 2:
                        pts.append((float(ck0[0]), float(ck0[1])))
                if pts:
                    return pts
            except Exception:
                pass

        return [(ax + d * math.cos(ah), ay + d * math.sin(ah)) for d in offsets]

    def _resolve_goal_world(self, env: Any) -> tuple[float, float]:
        """Return primary lookahead waypoint `(gx, gy)` strictly along navigation route."""
        pts = self._resolve_waypoints_world(env)
        return pts[min(2, len(pts) - 1)]

    @staticmethod
    def _point_near_lane(ln: Any, wx: float, wy: float) -> bool:
        """Check lane interior with longitudinal seam overlap and crisp lateral curb margin."""
        try:
            s, lat = ln.local_coordinates((wx, wy))
            ln_len = float(getattr(ln, "length", 0.0) or 0.0)
            half_w = 0.5 * float(ln.width_at(float(s)) if hasattr(ln, "width_at") else 3.5)
            return (-1.0 <= float(s) <= ln_len + 1.0) and (abs(float(lat)) <= half_w + 0.25)
        except Exception:
            return bool(ln.point_on_lane((wx, wy))) if hasattr(ln, "point_on_lane") else False

    def _collect_local_barriers(
        self, env: Any, ego_wx: float, ego_wy: float
    ) -> list[tuple[int, int]]:
        """Sample off-road boundary cells around ego with seam-tolerant per-episode caching."""
        frame = self._frame
        if frame is None:
            return []
        fallback_lanes = self._all_ref_lanes(env)
        if not self._network_lanes and not fallback_lanes:
            return []

        barriers: set[tuple[int, int]] = set()
        h_cells, w_cells = frame.shape_hw
        ego_cx, ego_cy = frame.world_to_xy(ego_wx, ego_wy)
        ego_r, ego_c = frame.xy_to_rc(ego_cx, ego_cy)
        radius = 12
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
                    if self._network_lanes:
                        on_rd = any(
                            self._point_near_lane(ln, wx, wy)
                            for x0, x1, y0, y1, ln in self._network_lanes
                            if x0 <= wx <= x1 and y0 <= wy <= y1
                        )
                    else:
                        on_rd = any(self._point_near_lane(ln, wx, wy) for ln in fallback_lanes)
                    self._on_road_cache[key] = on_rd
                if not on_rd:
                    barriers.add(key)
        return sorted(barriers)

    def lift(
        self,
        env: Any,
        *,
        info: Mapping[str, Any] | None = None,
        terminated: bool = False,
        truncated: bool = False,
        step_index: int = 0,
    ) -> SymbolicObservation:
        """Lift current MetaDrive simulator state into a domain-blind `SymbolicObservation`."""
        if self._frame is None:
            self.reset(env)
        assert self._frame is not None
        frame = self._frame

        agent = env.agent
        ego_wx, ego_wy = float(agent.position[0]), float(agent.position[1])
        ego_h = float(agent.heading_theta)
        ego_spd = float(agent.speed)
        ego_cx, ego_cy = frame.world_to_xy(ego_wx, ego_wy)
        ego_r, ego_c = frame.xy_to_rc(ego_cx, ego_cy)

        wp_world = self._resolve_waypoints_world(env)
        g_wx, g_wy = wp_world[min(2, len(wp_world) - 1)]
        g_cx, g_cy = frame.world_to_xy(g_wx, g_wy)
        waypoints = [
            (round(wx_c, 4), round(wy_c, 4))
            for wx_c, wy_c in (frame.world_to_xy(px, py) for px, py in wp_world)
        ]

        entities: list[dict[str, Any]] = []
        objs = env.engine.get_objects() if getattr(env, "engine", None) is not None else {}
        for oid, obj in objs.items():
            if obj is agent or not hasattr(obj, "position"):
                continue
            ox, oy = float(obj.position[0]), float(obj.position[1])
            ox_c, oy_c = frame.world_to_xy(ox, oy)
            orr, occ = frame.xy_to_rc(ox_c, oy_c)
            if 0 <= orr < frame.shape_hw[0] and 0 <= occ < frame.shape_hw[1]:
                entities.append(
                    {
                        "id": str(oid),
                        "feat": 2,
                        "pos": (orr, occ),
                        "size": 2,
                        "radius": round(max(1.2, 4.8 * frame.scale), 2),
                        "reachable": True,
                    }
                )

        crashed = bool(
            (info or {}).get("crash", False)
            or (info or {}).get("crash_vehicle", False)
            or (info or {}).get("crash_object", False)
            or (info or {}).get("out_of_road", False)
        )
        arrive_dest = bool((info or {}).get("arrive_dest", False))
        terminal: TerminalSignal | None = None
        if arrive_dest:
            terminal = TerminalSignal.SUCCESS
        elif crashed:
            terminal = TerminalSignal.FAILURE
        elif truncated:
            terminal = TerminalSignal.TIMEOUT

        lows = np.asarray(env.action_space.low, dtype=float).ravel()
        highs = np.asarray(env.action_space.high, dtype=float).ravel()
        bounds = {
            "steering": (float(lows[0]), float(highs[0])),
            "throttle_brake": (float(lows[1]), float(highs[1])),
        }
        act_schema = ActuatorSchema(actuator_id="drive", kind="continuous", bounds=bounds)
        action_schema = ActionSchema(
            action_id="drive",
            action_type="continuous",
            params_schema={"bounds": dict(bounds)},
        )

        dist_world = math.hypot(g_wx - ego_wx, g_wy - ego_wy)
        dist_grid = math.hypot(g_cx - ego_cx, g_cy - ego_cy)
        barriers = self._collect_local_barriers(env, ego_wx, ego_wy)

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
            "route_completion": round(float((info or {}).get("route_completion", 0.0)), 4),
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
        }
        if terminal is not None:
            meta["terminal"] = terminal

        return SymbolicObservation(
            facts=facts,
            available_actions=(action_schema,),
            goals=(
                GoalSpec(
                    goal_id="drive_waypoint",
                    target_facts={"agent_x": round(g_cx, 4), "agent_y": round(g_cy, 4)},
                ),
            ),
            goal_distance=round(dist_grid, 4),
            context_id="metadrive",
            metadata=meta,
            actuators=(act_schema,),
        )


__all__ = ["MetaDriveEpisodeFrame", "MetaDrivePerceptionLifter"]
