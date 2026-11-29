"""Domain-Blind Bilevel Task-and-Motion Planning (TAMP) & Continuous RRT* Planner.

Implements Class-4 long-horizon hybrid symbolic + continuous motion planning:
1. ``ContinuousWorkspaceGeometry``: analytic signed-distance collision checking
   over continuous spheres ``(cx, cy, r)``, axis-aligned boxes ``(x0, y0, x1, y1)``,
   and optional discrete barrier cells.
2. ``ContinuousRRTStarPlanner``: sampling-based asymptotically optimal RRT* path
   finder with neighbor rewiring and line-of-sight shortcut smoothing.
3. ``BilevelTAMPPlanner``: couples discrete symbolic precondition search with
   RRT* geometric feasibility verification and downstream continuous MPC waypoint tracking.

Zero environment names, domain vocabulary, or LLM imports.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np


def _dist_point_to_segment(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> float:
    vx, vy = bx - ax, by - ay
    len2 = vx * vx + vy * vy
    if len2 <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / len2))
    proj_x = ax + t * vx
    proj_y = ay + t * vy
    return math.hypot(px - proj_x, py - proj_y)


def _segment_intersects_aabb(
    ax: float,
    ay: float,
    bx: float,
    by: float,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    margin: float = 0.0,
) -> bool:
    """Liang-Barsky slab intersection between segment ``[A, B]`` and expanded AABB."""
    rx0, ry0 = x0 - margin, y0 - margin
    rx1, ry1 = x1 + margin, y1 + margin
    dx = bx - ax
    dy = by - ay
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, ax - rx0), (dx, rx1 - ax), (-dy, ay - ry0), (dy, ry1 - ay)):
        if abs(p) <= 1e-12:
            if q < 0.0:
                return False
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return False
                t0 = max(t0, r)
            else:
                if r < t0:
                    return False
                t1 = min(t1, r)
    return t0 <= t1


@dataclass
class ContinuousWorkspaceGeometry:
    """Continuous collision constraints parsed from symbolic metadata & obstacle sets."""

    bounds_xy: tuple[float, float, float, float] = (0.0, 0.0, 20.0, 20.0)
    spheres: tuple[tuple[float, float, float], ...] = ()  # (cx, cy, r)
    boxes: tuple[tuple[float, float, float, float], ...] = ()  # (x0, y0, x1, y1)
    clearance: float = 0.35

    def point_free(self, x: float, y: float, clearance: float | None = None) -> bool:
        c = self.clearance if clearance is None else float(clearance)
        x0, y0, x1, y1 = self.bounds_xy
        if not (x0 + c <= x <= x1 - c and y0 + c <= y <= y1 - c):
            return False
        for sx, sy, sr in self.spheres:
            if math.hypot(x - sx, y - sy) <= sr + c:
                return False
        for bx0, by0, bx1, by1 in self.boxes:
            if (bx0 - c) <= x <= (bx1 + c) and (by0 - c) <= y <= (by1 + c):
                return False
        return True

    def segment_free(
        self, p0: tuple[float, float], p1: tuple[float, float], clearance: float | None = None
    ) -> bool:
        c = self.clearance if clearance is None else float(clearance)
        ax, ay = float(p0[0]), float(p0[1])
        bx, by = float(p1[0]), float(p1[1])
        if not (self.point_free(ax, ay, c) and self.point_free(bx, by, c)):
            return False
        for sx, sy, sr in self.spheres:
            if _dist_point_to_segment(sx, sy, ax, ay, bx, by) <= sr + c:
                return False
        for rx0, ry0, rx1, ry1 in self.boxes:
            if _segment_intersects_aabb(ax, ay, bx, by, rx0, ry0, rx1, ry1, margin=c):
                return False
        return True

    @classmethod
    def from_observation(
        cls,
        observation: Any,
        pg: Mapping[str, Any] | None,
    ) -> ContinuousWorkspaceGeometry:
        meta = getattr(observation, "metadata", None) or {}
        raw_geom = meta.get("continuous_obstacles") if isinstance(meta, Mapping) else None
        bounds_xy = (0.0, 0.0, 20.0, 20.0)
        spheres: list[tuple[float, float, float]] = []
        boxes: list[tuple[float, float, float, float]] = []
        clearance = 0.35

        if isinstance(raw_geom, Mapping):
            rb = raw_geom.get("bounds_xy")
            if isinstance(rb, Sequence) and len(rb) == 4:
                bounds_xy = (float(rb[0]), float(rb[1]), float(rb[2]), float(rb[3]))
            for sp in raw_geom.get("spheres", ()) or ():
                if isinstance(sp, Sequence) and len(sp) >= 3:
                    spheres.append((float(sp[0]), float(sp[1]), float(sp[2])))
            for bx in raw_geom.get("boxes", ()) or ():
                if isinstance(bx, Sequence) and len(bx) == 4:
                    boxes.append((float(bx[0]), float(bx[1]), float(bx[2]), float(bx[3])))
            if isinstance(raw_geom.get("clearance"), (int, float)):
                clearance = float(raw_geom["clearance"])
        elif isinstance(pg, Mapping):
            shape = pg.get("shape") or (32, 32)
            h_c, w_c = int(shape[0]), int(shape[1])
            bounds_xy = (0.0, 0.0, float(w_c), float(h_c))
            for pt in pg.get("barriers") or ():
                if isinstance(pt, Sequence) and len(pt) >= 2:
                    rr, cc = float(pt[0]), float(pt[1])
                    cx, cy = cc + 0.5, (float(h_c) - 0.5) - rr
                    boxes.append((cx - 0.45, cy - 0.45, cx + 0.45, cy + 0.45))

        return cls(
            bounds_xy=bounds_xy,
            spheres=tuple(spheres),
            boxes=tuple(boxes),
            clearance=clearance,
        )


@dataclass
class _RRTNode:
    x: float
    y: float
    parent: int | None
    cost: float


class ContinuousRRTStarPlanner:
    """Sampling-based RRT* with neighbor rewiring and shortcut waypoint smoothing."""

    def __init__(self, *, seed: int = 0) -> None:
        self._rng = np.random.default_rng(seed)

    def plan(
        self,
        start_xy: tuple[float, float],
        goal_xy: tuple[float, float],
        geom: ContinuousWorkspaceGeometry,
        *,
        max_iters: int = 360,
        step_size: float = 1.6,
        rewire_radius: float = 3.5,
        goal_tol: float = 1.0,
    ) -> list[tuple[float, float]] | None:
        """Compute a collision-free smoothed waypoint path from ``start_xy`` to ``goal_xy``."""
        sx, sy = float(start_xy[0]), float(start_xy[1])
        gx, gy = float(goal_xy[0]), float(goal_xy[1])

        if math.hypot(gx - sx, gy - sy) <= 1e-4:
            return [(gx, gy)]
        # Fast direct line-of-sight short-circuit
        if geom.segment_free((sx, sy), (gx, gy)):
            return [(sx, sy), (gx, gy)]

        # If start sits slightly within clearance margin, use tighter start check for escape
        c_eff = geom.clearance if geom.point_free(sx, sy) else 0.05
        if not geom.point_free(gx, gy, c_eff):
            # Try projecting goal inside clearance edge if anchored near an obstacle
            pass

        nodes: list[_RRTNode] = [_RRTNode(sx, sy, None, 0.0)]
        x0, y0, x1, y1 = geom.bounds_xy
        goal_node_idx: int | None = None
        best_goal_cost = float("inf")

        for _ in range(max(40, int(max_iters))):
            if self._rng.random() < 0.22:
                rx, ry = gx, gy
            else:
                rx = float(self._rng.uniform(x0 + c_eff, x1 - c_eff))
                ry = float(self._rng.uniform(y0 + c_eff, y1 - c_eff))

            # Nearest node
            nearest_i = min(
                range(len(nodes)), key=lambda i: (nodes[i].x - rx) ** 2 + (nodes[i].y - ry) ** 2
            )
            ni = nodes[nearest_i]
            dx, dy = rx - ni.x, ry - ni.y
            d = math.hypot(dx, dy)
            if d < 1e-6:
                continue
            scale = min(1.0, step_size / d)
            nx, ny = ni.x + dx * scale, ni.y + dy * scale

            if not geom.segment_free((ni.x, ni.y), (nx, ny), c_eff):
                continue

            # RRT* best parent inside rewire radius
            near_ids = [
                i for i, nd in enumerate(nodes) if math.hypot(nd.x - nx, nd.y - ny) <= rewire_radius
            ]
            best_parent = nearest_i
            best_cost = ni.cost + math.hypot(nx - ni.x, ny - ni.y)
            for j in near_ids:
                nd = nodes[j]
                cand_c = nd.cost + math.hypot(nx - nd.x, ny - nd.y)
                if cand_c < best_cost and geom.segment_free((nd.x, nd.y), (nx, ny), c_eff):
                    best_parent = j
                    best_cost = cand_c

            new_idx = len(nodes)
            nodes.append(_RRTNode(nx, ny, best_parent, best_cost))

            # RRT* rewiring
            for j in near_ids:
                nd = nodes[j]
                via_c = best_cost + math.hypot(nd.x - nx, nd.y - ny)
                if via_c + 1e-6 < nd.cost and geom.segment_free((nx, ny), (nd.x, nd.y), c_eff):
                    nd.parent = new_idx
                    nd.cost = via_c

            dg = math.hypot(gx - nx, gy - ny)
            if dg <= goal_tol or (
                dg <= 2.2 * step_size and geom.segment_free((nx, ny), (gx, gy), c_eff)
            ):
                tot_c = best_cost + dg
                if tot_c < best_goal_cost:
                    best_goal_cost = tot_c
                    goal_node_idx = new_idx

        if goal_node_idx is None:
            return None

        # Backtrack + shortcut smoothing
        raw_path: list[tuple[float, float]] = [(gx, gy)]
        cur: int | None = goal_node_idx
        while cur is not None:
            nd = nodes[cur]
            raw_path.append((nd.x, nd.y))
            cur = nd.parent
        raw_path.reverse()

        smoothed: list[tuple[float, float]] = [raw_path[0]]
        idx = 0
        while idx < len(raw_path) - 1:
            far = len(raw_path) - 1
            while far > idx + 1:
                if geom.segment_free(raw_path[idx], raw_path[far], c_eff):
                    break
                far -= 1
            smoothed.append(raw_path[far])
            idx = far

        return smoothed


@dataclass
class SymbolicOperatorSpec:
    """Grounded hybrid task-and-motion operator with preconditions, effects & geometric anchor."""

    op_id: str
    action_id: str | int
    params: dict[str, Any] | None = None
    preconditions: dict[str, Any] = field(default_factory=dict)
    effects: dict[str, Any] = field(default_factory=dict)
    anchor_xy: tuple[float, float] | None = None
    anchor_radius: float = 1.0
    requires_anchor: bool = False


class BilevelTAMPPlanner:
    """Combines symbolic task-level search with RRT* geometric feasibility verification."""

    def __init__(self, *, seed: int = 0) -> None:
        self.rrt = ContinuousRRTStarPlanner(seed=seed)
        self._cached_key: tuple[Any, ...] | None = None
        self._cached_path: list[tuple[float, float]] | None = None

    def _plan_cached(
        self,
        start_xy: tuple[float, float],
        goal_xy: tuple[float, float],
        geom: ContinuousWorkspaceGeometry,
        *,
        goal_tol: float = 1.0,
    ) -> list[tuple[float, float]] | None:
        g_key = (round(goal_xy[0], 2), round(goal_xy[1], 2), geom.boxes, geom.spheres)
        if self._cached_key == g_key and self._cached_path and len(self._cached_path) >= 2:
            best_idx: int | None = None
            for idx in range(len(self._cached_path) - 1, 0, -1):
                if geom.segment_free(start_xy, self._cached_path[idx], 0.15):
                    best_idx = idx
                    break
            if best_idx is not None:
                return [start_xy, *self._cached_path[best_idx:]]
        path = self.rrt.plan(
            start_xy,
            goal_xy,
            geom,
            max_iters=520,
            step_size=1.8,
            rewire_radius=3.8,
            goal_tol=goal_tol,
        )
        if path:
            self._cached_key = g_key
            self._cached_path = list(path)
        return path

    @staticmethod
    def _parse_operators(observation: Any) -> list[SymbolicOperatorSpec]:
        meta = getattr(observation, "metadata", None) or {}
        raw_ops = meta.get("symbolic_operators") if isinstance(meta, Mapping) else None
        if not isinstance(raw_ops, Sequence):
            return []
        specs: list[SymbolicOperatorSpec] = []
        for idx, item in enumerate(raw_ops):
            if not isinstance(item, Mapping):
                continue
            aid = item.get("action_id")
            if aid is None:
                continue
            raw_anc = item.get("anchor_xy")
            anchor = (
                (float(raw_anc[0]), float(raw_anc[1]))
                if isinstance(raw_anc, Sequence) and len(raw_anc) >= 2
                else None
            )
            specs.append(
                SymbolicOperatorSpec(
                    op_id=str(item.get("op_id", f"op_{idx}")),
                    action_id=aid,
                    params=dict(item["params"])
                    if isinstance(item.get("params"), Mapping)
                    else None,
                    preconditions=dict(item.get("preconditions") or {}),
                    effects=dict(item.get("effects") or {}),
                    anchor_xy=anchor,
                    anchor_radius=float(item.get("anchor_radius", 1.0)),
                    requires_anchor=bool(item.get("requires_anchor", False)),
                )
            )
        return specs

    @staticmethod
    def _goal_satisfied(facts: Mapping[str, Any], goal_facts: Mapping[str, Any]) -> bool:
        for k, v in goal_facts.items():
            if k in ("agent_x", "agent_y", "target_vec", "target_indices", "state_weights"):
                continue
            if facts.get(k) != v:
                return False
        return True

    def plan_task_and_motion(
        self,
        *,
        observation: Any,
        start_xy: tuple[float, float],
        geom: ContinuousWorkspaceGeometry,
        avail_set: set[str | int],
    ) -> dict[str, Any] | None:
        """Compute next TAMP command: either symbolic interaction or RRT* motion waypoints."""
        ops = [op for op in self._parse_operators(observation) if op.action_id in avail_set]
        goals = list(getattr(observation, "goals", ()) or ())
        if not goals:
            return None

        target_facts = dict(getattr(goals[0], "target_facts", None) or {})
        facts = dict(getattr(observation, "facts", None) or {})
        goal_xy_t = (
            (float(target_facts["agent_x"]), float(target_facts["agent_y"]))
            if isinstance(target_facts.get("agent_x"), (int, float))
            and isinstance(target_facts.get("agent_y"), (int, float))
            else None
        )

        # Case A: Symbolic task operators exist -> search symbolic plan verified by geometry
        symbolic_keys = [
            k
            for k in target_facts
            if k not in ("agent_x", "agent_y", "target_vec", "target_indices", "state_weights")
        ]
        if ops and symbolic_keys and not self._goal_satisfied(facts, target_facts):

            def _state_key(f: Mapping[str, Any]) -> tuple[tuple[str, Any], ...]:
                keys = sorted(
                    {k for op in ops for k in (*op.preconditions.keys(), *op.effects.keys())}
                    | set(symbolic_keys)
                )
                return tuple((k, f.get(k)) for k in keys)

            start_k = _state_key(facts)
            pq: list[
                tuple[
                    int,
                    int,
                    tuple[tuple[str, Any], ...],
                    dict[str, Any],
                    list[SymbolicOperatorSpec],
                ]
            ] = [(0, 0, start_k, facts, [])]
            visited: set[tuple[tuple[str, Any], ...]] = {start_k}
            ctr = 0
            chosen_seq: list[SymbolicOperatorSpec] | None = None

            while pq:
                cost, _, _sk, cur_f, seq = heapq.heappop(pq)
                if self._goal_satisfied(cur_f, target_facts) and seq:
                    chosen_seq = seq
                    break
                if len(seq) >= 6:
                    continue
                for op in ops:
                    if op.requires_anchor and op.anchor_xy is None:
                        continue
                    if not all(cur_f.get(k) == v for k, v in op.preconditions.items()):
                        continue
                    nxt_f = dict(cur_f)
                    nxt_f.update(op.effects)
                    nk = _state_key(nxt_f)
                    if nk in visited:
                        continue
                    # For first symbolic step, verify continuous reachability via RRT* when anchored
                    if not seq and op.anchor_xy is not None:
                        if (
                            math.hypot(op.anchor_xy[0] - start_xy[0], op.anchor_xy[1] - start_xy[1])
                            > op.anchor_radius
                        ):
                            if self._plan_cached(start_xy, op.anchor_xy, geom) is None:
                                continue
                    visited.add(nk)
                    ctr += 1
                    heapq.heappush(pq, (cost + 1, ctr, nk, nxt_f, [*seq, op]))

            if chosen_seq:
                first_op = chosen_seq[0]
                if first_op.anchor_xy is None or (
                    math.hypot(
                        first_op.anchor_xy[0] - start_xy[0], first_op.anchor_xy[1] - start_xy[1]
                    )
                    <= first_op.anchor_radius
                ):
                    return {
                        "mode": "symbolic_action",
                        "action_id": first_op.action_id,
                        "params": first_op.params,
                        "branch": "tamp_symbolic_action",
                    }
                wp_path = self._plan_cached(
                    start_xy,
                    first_op.anchor_xy,
                    geom,
                    goal_tol=max(0.5, 0.7 * first_op.anchor_radius),
                )
                if wp_path:
                    return {
                        "mode": "motion_waypoints",
                        "waypoints": wp_path,
                        "subgoal_xy": wp_path[min(1, len(wp_path) - 1)],
                        "branch": "tamp_bilevel_rrt_mpc",
                    }

        # Case B: Pure geometric goal with continuous obstacles -> RRT* corridor to goal_xy
        # Skip Case B if unmet symbolic goals require symbolic operators that are currently unlocated/blocked.
        has_unmet_symbolic = bool(
            ops and symbolic_keys and not self._goal_satisfied(facts, target_facts)
        )
        if goal_xy_t is not None and (geom.spheres or geom.boxes) and not has_unmet_symbolic:
            if math.hypot(goal_xy_t[0] - start_xy[0], goal_xy_t[1] - start_xy[1]) > 0.35:
                wp_path = self._plan_cached(start_xy, goal_xy_t, geom)
                if wp_path and len(wp_path) >= 2:
                    return {
                        "mode": "motion_waypoints",
                        "waypoints": wp_path,
                        "subgoal_xy": wp_path[min(1, len(wp_path) - 1)],
                        "branch": "tamp_bilevel_rrt_mpc",
                    }

        return None


__all__ = [
    "BilevelTAMPPlanner",
    "ContinuousRRTStarPlanner",
    "ContinuousWorkspaceGeometry",
    "SymbolicOperatorSpec",
]
