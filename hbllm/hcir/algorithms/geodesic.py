"""Pure-Math Geodesic Pathfinding Helper (Python + Rust PyO3 fast-path)."""

from __future__ import annotations

import heapq
import logging
import math
from typing import Any

logger = logging.getLogger(__name__)

try:
    import hcir_graph as _rust_graph
except ImportError:
    _rust_graph = None


def compute_geodesic_path(
    start: tuple[int, int],
    goal: tuple[int, int],
    barrier_cells: set[tuple[int, int]] | frozenset[tuple[int, int]] = frozenset(),
    grid_shape: tuple[int, int] | None = None,
    step_size: int = 1,
    footprint_offsets: list[tuple[int, int]] | set[tuple[int, int]] | None = None,
    blocked_nodes: set[tuple[int, int]] | frozenset[tuple[int, int]] | None = None,
    transition_kb: Any | None = None,
    grid: Any | None = None,
) -> list[tuple[int, int]]:
    """Breadth/A* shortest collision-free path over discrete 2D coordinates."""
    if grid_shape is None and grid is not None and getattr(grid, "ndim", 0) >= 2:
        H, W = int(grid.shape[0]), int(grid.shape[1])
    elif grid_shape is not None:
        H, W = int(grid_shape[0]), int(grid_shape[1])
    else:
        max_r = max(
            [
                start[0],
                goal[0],
                *(c[0] for c in barrier_cells),
                *(c[0] for c in (blocked_nodes or ())),
            ]
        )
        max_c = max(
            [
                start[1],
                goal[1],
                *(c[1] for c in barrier_cells),
                *(c[1] for c in (blocked_nodes or ())),
            ]
        )
        H, W = max(1, max_r + 1), max(1, max_c + 1)

    start_r, start_c = int(start[0]), int(start[1])
    goal_r, goal_c = int(goal[0]), int(goal[1])
    if (start_r, start_c) == (goal_r, goal_c):
        return [(start_r, start_c)]

    offsets: list[tuple[int, int]] = [(0, 0)]
    if footprint_offsets:
        for o in footprint_offsets:
            pt = (int(round(o[0])), int(round(o[1])))
            if pt != (0, 0) and pt not in offsets:
                offsets.append(pt)

    effective_barriers = set(blocked_nodes if blocked_nodes is not None else barrier_cells)
    effective_barriers.discard((goal_r, goal_c))
    for off_r, off_c in offsets:
        effective_barriers.discard((goal_r + off_r, goal_c + off_c))

    if (
        transition_kb is None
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
                max(1, int(step_size)),
                3500,
            )
            if rust_path:
                return [(int(r), int(c)) for r, c in rust_path]
        except Exception as exc:
            logger.debug("Rust pathfinder unavailable, falling back to Python A*: %s", exc)

    def is_valid(r: int, c: int) -> bool:
        for off_r, off_c in offsets:
            fr, fc = r + off_r, c + off_c
            if not (0 <= fr < H and 0 <= fc < W) or (fr, fc) in effective_barriers:
                return False
        return True

    step = max(1, int(step_size))
    deltas = [(-step, 0), (step, 0), (0, -step), (0, step)]
    open_set: list[tuple[float, float, int, int, int, list[tuple[int, int]]]] = [
        (
            math.hypot(goal_r - start_r, goal_c - start_c),
            0.0,
            0,
            start_r,
            start_c,
            [(start_r, start_c)],
        )
    ]
    g_scores: dict[tuple[int, int], float] = {(start_r, start_c): 0.0}
    best_path = [(start_r, start_c)]
    min_dist = math.hypot(goal_r - start_r, goal_c - start_c)
    counter = 0

    for _ in range(3500):
        if not open_set:
            break
        _, g, _, r, c, path = heapq.heappop(open_set)
        d = math.hypot(goal_r - r, goal_c - c)
        if d < min_dist:
            min_dist = d
            best_path = path
        if (r, c) == (goal_r, goal_c) or d <= (step * 0.9):
            return path
        for dr, dc in deltas:
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W and is_valid(nr, nc):
                ng = g + step
                if (nr, nc) not in g_scores or ng < g_scores[(nr, nc)]:
                    g_scores[(nr, nc)] = ng
                    counter += 1
                    h = math.hypot(goal_r - nr, goal_c - nc)
                    heapq.heappush(open_set, (ng + h, ng, counter, nr, nc, [*path, (nr, nc)]))
    return best_path


__all__ = ["compute_geodesic_path"]
