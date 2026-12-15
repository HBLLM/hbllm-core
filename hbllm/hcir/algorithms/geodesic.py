"""Pure-Math Geodesic Pathfinding Helper (Python + Rust PyO3 fast-path)."""

from __future__ import annotations

import heapq
import logging
import math
from dataclasses import dataclass
from typing import Any, Literal

logger = logging.getLogger(__name__)

try:
    import hbllm_hcir_graph as _rust_graph
except ImportError:
    _rust_graph = None


@dataclass(frozen=True)
class GeodesicPathResult:
    """Explicit geodesic path outcome distinguishing complete, standoff, partial, and infeasible results."""

    path: list[tuple[int, int]]
    status: Literal["complete", "standoff", "partial", "unreachable", "invalid"]
    reached_goal: bool
    iterations: int = 0


def compute_geodesic_path_result(
    start: tuple[int, int],
    goal: tuple[int, int],
    blocked_nodes: set[tuple[int, int]] | frozenset[tuple[int, int]] = frozenset(),
    grid_shape: tuple[int, int] | None = None,
    step_size: int = 1,
    footprint_offsets: list[tuple[int, int]] | set[tuple[int, int]] | None = None,
    transition_kb: Any | None = None,
    grid: Any | None = None,
    *,
    standoff_goal: bool = False,
    allow_partial: bool = False,
    max_iterations: int = 3500,
    use_native: bool = True,
) -> GeodesicPathResult:
    """Compute a collision-free swept A* path with explicit status semantics."""
    del transition_kb  # Domain transitions are handled above Layer-0 geodesic planning.
    if grid_shape is None and grid is not None and getattr(grid, "ndim", 0) >= 2:
        H, W = int(grid.shape[0]), int(grid.shape[1])
    elif grid_shape is not None:
        H, W = int(grid_shape[0]), int(grid_shape[1])
    else:
        max_r = max([start[0], goal[0], *(c[0] for c in blocked_nodes)])
        max_c = max([start[1], goal[1], *(c[1] for c in blocked_nodes)])
        H, W = max(1, max_r + 1), max(1, max_c + 1)

    if H <= 0 or W <= 0:
        return GeodesicPathResult(path=[], status="invalid", reached_goal=False)

    start_r, start_c = int(start[0]), int(start[1])
    goal_r, goal_c = int(goal[0]), int(goal[1])
    if not (0 <= start_r < H and 0 <= start_c < W and 0 <= goal_r < H and 0 <= goal_c < W):
        return GeodesicPathResult(path=[], status="invalid", reached_goal=False)

    offsets: list[tuple[int, int]] = [(0, 0)]
    if footprint_offsets:
        for o in footprint_offsets:
            pt = (int(round(o[0])), int(round(o[1])))
            if pt != (0, 0) and pt not in offsets:
                offsets.append(pt)

    effective_barriers = set(blocked_nodes)

    def is_valid(r: int, c: int) -> bool:
        for off_r, off_c in offsets:
            fr, fc = r + off_r, c + off_c
            if not (0 <= fr < H and 0 <= fc < W) or (fr, fc) in effective_barriers:
                return False
        return True

    if not is_valid(start_r, start_c):
        return GeodesicPathResult(path=[], status="invalid", reached_goal=False)

    if (start_r, start_c) == (goal_r, goal_c):
        return GeodesicPathResult(path=[(start_r, start_c)], status="complete", reached_goal=True)

    goal_valid = is_valid(goal_r, goal_c)
    step = max(1, int(step_size))
    if not standoff_goal and not goal_valid and not allow_partial:
        return GeodesicPathResult(path=[], status="unreachable", reached_goal=False)

    if (
        use_native
        and offsets == [(0, 0)]
        and _rust_graph is not None
        and hasattr(_rust_graph, "fast_geodesic_astar")
    ):
        try:
            rust_barriers = [
                (int(r), int(c)) for r, c in effective_barriers if 0 <= r < H and 0 <= c < W
            ]
            rust_path = _rust_graph.fast_geodesic_astar(
                H,
                W,
                (start_r, start_c),
                (goal_r, goal_c),
                rust_barriers,
                step,
                max(1, int(max_iterations)),
                bool(allow_partial),
                bool(standoff_goal),
            )
            norm_path = [(int(r), int(c)) for r, c in rust_path]
            if norm_path:
                end_pt = norm_path[-1]
                if end_pt == (goal_r, goal_c) and goal_valid:
                    return GeodesicPathResult(path=norm_path, status="complete", reached_goal=True)
                if (
                    standoff_goal
                    and not goal_valid
                    and (abs(end_pt[0] - goal_r) + abs(end_pt[1] - goal_c) <= step)
                ):
                    return GeodesicPathResult(path=norm_path, status="standoff", reached_goal=True)
                if allow_partial:
                    return GeodesicPathResult(path=norm_path, status="partial", reached_goal=False)
            return GeodesicPathResult(path=[], status="unreachable", reached_goal=False)
        except Exception as exc:
            logger.debug("Rust pathfinder unavailable, falling back to Python A*: %s", exc)

    def _is_reached(r: int, c: int) -> Literal["complete", "standoff"] | None:
        if (r, c) == (goal_r, goal_c) and goal_valid:
            return "complete"
        if standoff_goal and not goal_valid and (abs(r - goal_r) + abs(c - goal_c) <= step):
            return "standoff"
        return None

    initial_status = _is_reached(start_r, start_c)
    if initial_status is not None:
        return GeodesicPathResult(
            path=[(start_r, start_c)], status=initial_status, reached_goal=True
        )

    def _swept_step_valid(r: int, c: int, dr: int, dc: int) -> bool:
        sgn_r = (1 if dr > 0 else -1) if dr != 0 else 0
        sgn_c = (1 if dc > 0 else -1) if dc != 0 else 0
        for k in range(1, step + 1):
            ir, ic = r + sgn_r * k, c + sgn_c * k
            if not is_valid(ir, ic):
                return False
        return True

    def _reconstruct(
        end_pt: tuple[int, int], parents: dict[tuple[int, int], tuple[int, int]]
    ) -> list[tuple[int, int]]:
        rev: list[tuple[int, int]] = [end_pt]
        cur = end_pt
        while cur in parents:
            cur = parents[cur]
            rev.append(cur)
        rev.reverse()
        return rev

    deltas = [(-step, 0), (step, 0), (0, -step), (0, step)]
    open_set: list[tuple[float, float, int, int, int]] = [
        (math.hypot(goal_r - start_r, goal_c - start_c), 0.0, 0, start_r, start_c)
    ]
    g_scores: dict[tuple[int, int], float] = {(start_r, start_c): 0.0}
    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    best_pt = (start_r, start_c)
    min_dist = math.hypot(goal_r - start_r, goal_c - start_c)
    counter = 0
    iters = 0
    iter_cap = max(1, int(max_iterations))

    while open_set:
        _, g, _, r, c = heapq.heappop(open_set)
        if g > g_scores.get((r, c), float("inf")):
            continue
        iters += 1
        if iters > iter_cap:
            break
        reached_kind = _is_reached(r, c)
        if reached_kind is not None:
            return GeodesicPathResult(
                path=_reconstruct((r, c), came_from),
                status="complete" if reached_kind == "complete" else "standoff",
                reached_goal=True,
                iterations=iters,
            )
        d = math.hypot(goal_r - r, goal_c - c)
        if d < min_dist:
            min_dist = d
            best_pt = (r, c)
        for dr, dc in deltas:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < H and 0 <= nc < W):
                continue
            if not _swept_step_valid(r, c, dr, dc):
                continue
            ng = g + step
            if ng < g_scores.get((nr, nc), float("inf")):
                g_scores[(nr, nc)] = ng
                came_from[(nr, nc)] = (r, c)
                counter += 1
                h = math.hypot(goal_r - nr, goal_c - nc)
                heapq.heappush(open_set, (ng + h, ng, counter, nr, nc))

    if allow_partial:
        return GeodesicPathResult(
            path=_reconstruct(best_pt, came_from),
            status="partial",
            reached_goal=False,
            iterations=iters,
        )
    return GeodesicPathResult(path=[], status="unreachable", reached_goal=False, iterations=iters)


def compute_geodesic_path(
    start: tuple[int, int],
    goal: tuple[int, int],
    blocked_nodes: set[tuple[int, int]] | frozenset[tuple[int, int]] = frozenset(),
    grid_shape: tuple[int, int] | None = None,
    step_size: int = 1,
    footprint_offsets: list[tuple[int, int]] | set[tuple[int, int]] | None = None,
    transition_kb: Any | None = None,
    grid: Any | None = None,
    *,
    standoff_goal: bool = False,
    allow_partial: bool = False,
    max_iterations: int = 3500,
    use_native: bool = True,
) -> list[tuple[int, int]]:
    """Breadth/A* shortest collision-free path over discrete 2D coordinates."""
    return compute_geodesic_path_result(
        start=start,
        goal=goal,
        blocked_nodes=blocked_nodes,
        grid_shape=grid_shape,
        step_size=step_size,
        footprint_offsets=footprint_offsets,
        transition_kb=transition_kb,
        grid=grid,
        standoff_goal=standoff_goal,
        allow_partial=allow_partial,
        max_iterations=max_iterations,
        use_native=use_native,
    ).path


__all__ = ["GeodesicPathResult", "compute_geodesic_path", "compute_geodesic_path_result"]
