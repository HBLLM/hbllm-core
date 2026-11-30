"""Domain-Agnostic Spatial, Topological & Relational Primitives for HCIR.

Pure mathematical, cellular, and topological operations over discrete 2D integer lattices.
Zero domain-specific hardcoding. Part of the core HBLLM Cognitive OS ISA.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from typing import Any

import numpy as np

Grid: Any = np.ndarray


# ─────────────────────────────────────────────────────────────────────────────
# 1. Connected Component & Topological Segmentation
# ─────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class EntityComponent:
    """Discrete spatial entity segmented from 2D discrete lattice."""

    color: int
    coords: frozenset[tuple[int, int]]
    min_r: int
    max_r: int
    min_c: int
    max_c: int
    area: int
    is_frame: bool
    enclosed_coords: frozenset[tuple[int, int]]

    @property
    def height(self) -> int:
        return self.max_r - self.min_r + 1

    @property
    def width(self) -> int:
        return self.max_c - self.min_c + 1

    @property
    def shape_signature(self) -> tuple[tuple[int, ...], ...]:
        sub = np.zeros((self.height, self.width), dtype=int)
        for r, c in self.coords:
            sub[r - self.min_r, c - self.min_c] = 1
        return tuple(tuple(int(x) for x in row) for row in sub)

    @property
    def centroid(self) -> tuple[float, float]:
        if not self.coords:
            return (0.0, 0.0)
        return (
            sum(r for r, _ in self.coords) / self.area,
            sum(c for _, c in self.coords) / self.area,
        )


def detect_background_color(grid: Grid) -> int:
    """Detect dominant border/background color."""
    h, w = grid.shape
    border = list(grid[0, :]) + list(grid[h - 1, :]) + list(grid[:, 0]) + list(grid[:, w - 1])
    if border:
        most_common, count = Counter(border).most_common(1)[0]
        if count >= len(border) * 0.25:
            return int(most_common)
    if 0 in grid:
        return 0
    return int(Counter(grid.flatten()).most_common(1)[0][0])


def segment_entities(
    grid: Grid, bg_color: int | None = None, connectivity: int = 4
) -> list[EntityComponent]:
    """Segment lattice into discrete connected entity components."""
    if bg_color is None:
        bg_color = detect_background_color(grid)

    h, w = grid.shape
    fg_pts = np.argwhere(grid != bg_color)
    if fg_pts.size == 0:
        return []

    raw = grid.tolist()
    visited = [[False] * w for _ in range(h)]
    components: list[EntityComponent] = []

    dirs = ((-1, 0), (1, 0), (0, -1), (0, 1))
    if connectivity == 8:
        dirs = (*dirs, (-1, -1), (-1, 1), (1, -1), (1, 1))

    for pt in fg_pts.tolist():
        r, c = int(pt[0]), int(pt[1])
        if visited[r][c]:
            continue
        color = int(raw[r][c])
        coords_set: set[tuple[int, int]] = set()
        queue: deque[tuple[int, int]] = deque([(r, c)])
        visited[r][c] = True
        min_r = max_r = r
        min_c = max_c = c

        while queue:
            cr, cc = queue.popleft()
            coords_set.add((cr, cc))
            if cr < min_r:
                min_r = cr
            elif cr > max_r:
                max_r = cr
            if cc < min_c:
                min_c = cc
            elif cc > max_c:
                max_c = cc
            for dr, dc in dirs:
                nr, nc = cr + dr, cc + dc
                if (
                    0 <= nr < h
                    and 0 <= nc < w
                    and not visited[nr][nc]
                    and int(raw[nr][nc]) == color
                ):
                    visited[nr][nc] = True
                    queue.append((nr, nc))

        area = len(coords_set)

        # Detect enclosed void pixels inside bounding box
        enclosed = _detect_enclosed_voids(coords_set, min_r, max_r, min_c, max_c)
        is_frame = len(enclosed) > 0

        components.append(
            EntityComponent(
                color=color,
                coords=frozenset(coords_set),
                min_r=min_r,
                max_r=max_r,
                min_c=min_c,
                max_c=max_c,
                area=area,
                is_frame=is_frame,
                enclosed_coords=frozenset(enclosed),
            )
        )

    return components


def _detect_enclosed_voids(
    boundary: set[tuple[int, int]], min_r: int, max_r: int, min_c: int, max_c: int
) -> set[tuple[int, int]]:
    """Flood fill from perimeter using 4-connectivity to isolate enclosed cavities."""
    if (max_r - min_r < 2) or (max_c - min_c < 2):
        return set()

    bbox_pixels = {
        (r, c)
        for r in range(min_r, max_r + 1)
        for c in range(min_c, max_c + 1)
        if (r, c) not in boundary
    }
    if not bbox_pixels:
        return set()

    outside: set[tuple[int, int]] = set()
    queue: deque[tuple[int, int]] = deque()

    # Perimeter seeding
    for r in range(min_r, max_r + 1):
        for c in (min_c, max_c):
            if (r, c) in bbox_pixels and (r, c) not in outside:
                outside.add((r, c))
                queue.append((r, c))
    for c in range(min_c, max_c + 1):
        for r in (min_r, max_r):
            if (r, c) in bbox_pixels and (r, c) not in outside:
                outside.add((r, c))
                queue.append((r, c))

    while queue:
        cr, cc = queue.popleft()
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = cr + dr, cc + dc
            if (
                min_r <= nr <= max_r
                and min_c <= nc <= max_c
                and (nr, nc) in bbox_pixels
                and (nr, nc) not in outside
            ):
                outside.add((nr, nc))
                queue.append((nr, nc))

    return bbox_pixels - outside
