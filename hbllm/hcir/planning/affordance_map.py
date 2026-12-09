"""Dynamics-Grounded Spatial Affordance Map & Core Allocentric Belief Persistence.

Learns traversable vs. impassable tile roles strictly from observed movement transitions
(`PASS_THROUGH` / `TRAVERSED` vs. `BLOCKED`), detects dynamic occlusion shrouds from
viewport shifts, and maintains a core-owned persistent allocentric grid.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np

from hbllm.hcir.world.causal.transition_kb import TransitionKnowledgeBase, TransitionOutcome


class CoreSpatialAffordanceMap:
    """Domain-blind spatial affordance and persistent allocentric visibility map."""

    def __init__(self) -> None:
        self.shroud_val: int | None = None
        self.allocentric_grid: np.ndarray | None = None
        self.prev_raw_grid: np.ndarray | None = None
        self.visible_bounds: tuple[int, int, int, int] | None = None
        self.visited_cells: set[tuple[int, int]] = set()
        self.blocked_cells: set[tuple[int, int]] = set()
        self.repeatable_entity_visits: dict[tuple[tuple[int, int], int], int] = {}
        self.traversable_features: set[int] = set()
        self.impassable_features: set[int] = set()

    def clear(self) -> None:
        self.reset_episode()
        self.traversable_features.clear()
        self.impassable_features.clear()

    def reset_episode(self) -> None:
        self.shroud_val = None
        self.allocentric_grid = None
        self.prev_raw_grid = None
        self.visible_bounds = None
        self.visited_cells.clear()
        self.blocked_cells.clear()
        self.repeatable_entity_visits.clear()

    def observe_lattice(
        self,
        lattice: Any,
        *,
        ego_pos: tuple[int, int] | None = None,
        prev_ego_pos: tuple[int, int] | None = None,
        intended_vec: tuple[int, int] | None = None,
        moved: bool = False,
        transition_kb: TransitionKnowledgeBase | None = None,
    ) -> None:
        """Ingest one 2D discrete observation lattice and ground affordances from dynamics."""
        if lattice is None:
            return
        arr = np.asarray(lattice)
        if arr.ndim != 2 or arr.size == 0 or not np.issubdtype(arr.dtype, np.number):
            return
        H, W = arr.shape

        # 1. Detect partial-observability mask from frame-shift dynamics or enclosed initial FOV
        if self.shroud_val is None:
            vals, counts = np.unique(arr, return_counts=True)
            if vals.size > 0:
                cand = int(vals[int(np.argmax(counts))])
                if self.prev_raw_grid is not None and self.prev_raw_grid.shape == arr.shape:
                    newly_hidden = int(np.sum((self.prev_raw_grid != cand) & (arr == cand)))
                    newly_revealed = int(np.sum((self.prev_raw_grid == cand) & (arr != cand)))
                    if newly_hidden >= 5 and newly_revealed >= 5:
                        self.shroud_val = cand
                elif H >= 8 and W >= 8:
                    vis_mask0 = arr != cand
                    if vis_mask0.any() and int(np.sum(~vis_mask0)) >= int(0.40 * arr.size):
                        rs0, cs0 = np.where(vis_mask0)
                        r0_s, r1_s = int(rs0.min()), int(rs0.max())
                        c0_s, c1_s = int(cs0.min()), int(cs0.max())
                        is_box = r0_s == 1 and r1_s == H - 2 and c0_s == 1 and c1_s == W - 2
                        if (
                            not is_box
                            and ((r1_s - r0_s + 1) <= H - 3 or (c1_s - c0_s + 1) <= W - 3)
                            and len(np.unique(arr[vis_mask0])) >= 3
                        ):
                            self.shroud_val = cand

        # 2. Update persistent allocentric grid & current visible FOV bounding box
        if self.shroud_val is not None:
            if self.allocentric_grid is None or self.allocentric_grid.shape != arr.shape:
                self.allocentric_grid = arr.copy()
            vis_mask = arr != self.shroud_val
            self.allocentric_grid[vis_mask] = arr[vis_mask]
            if vis_mask.any():
                rs, cs = np.where(vis_mask)
                self.visible_bounds = (
                    int(rs.min()),
                    int(rs.max()),
                    int(cs.min()),
                    int(cs.max()),
                )
        else:
            self.allocentric_grid = arr.copy()
            self.visible_bounds = None

        # 3. Classify tile affordances strictly from observed movement outcomes
        if ego_pos is not None:
            ego_tup = (int(ego_pos[0]), int(ego_pos[1]))
            self.visited_cells.add(ego_tup)
            self.blocked_cells.discard(ego_tup)

        if (
            self.prev_raw_grid is not None
            and self.prev_raw_grid.shape == arr.shape
            and prev_ego_pos is not None
        ):
            if moved and ego_pos is not None and 0 <= ego_pos[0] < H and 0 <= ego_pos[1] < W:
                entered_val = int(self.prev_raw_grid[ego_pos[0], ego_pos[1]])
                if self.shroud_val is None or entered_val != self.shroud_val:
                    self.traversable_features.add(entered_val)
                    self.impassable_features.discard(entered_val)
                    if transition_kb is not None:
                        transition_kb.record_outcome(
                            entered_val, TransitionOutcome.TRAVERSED, scope="feature", weight=1.0
                        )
            elif (not moved) and intended_vec is not None:
                nr = int(prev_ego_pos[0]) + int(intended_vec[0])
                nc = int(prev_ego_pos[1]) + int(intended_vec[1])
                if 0 <= nr < H and 0 <= nc < W:
                    blocked_val = int(self.prev_raw_grid[nr, nc])
                    if self.shroud_val is None or blocked_val != self.shroud_val:
                        if transition_kb is not None:
                            bel = transition_kb.record_outcome(
                                blocked_val,
                                TransitionOutcome.BLOCKED,
                                scope="feature",
                                weight=0.75,
                            )
                            if (
                                bel.dirichlet_posterior().p_block >= 0.6
                                and blocked_val not in self.traversable_features
                            ):
                                self.impassable_features.add(blocked_val)
                        elif blocked_val not in self.traversable_features:
                            self.impassable_features.add(blocked_val)

        self.prev_raw_grid = arr.copy()

    def frontier_cells(
        self, ego_pos: tuple[int, int] | None, *, limit: int = 16
    ) -> list[tuple[int, int]]:
        """Return nearest reachable allocentric cells adjacent to unobserved shroud cells."""
        if (
            self.shroud_val is None
            or self.allocentric_grid is None
            or ego_pos is None
            or not self.traversable_features
        ):
            return []
        H, W = self.allocentric_grid.shape
        sr, sc = int(ego_pos[0]), int(ego_pos[1])
        if not (0 <= sr < H and 0 <= sc < W):
            return []
        seen: set[tuple[int, int]] = {(sr, sc)}
        q: deque[tuple[int, int]] = deque([(sr, sc)])
        out: list[tuple[int, int]] = []
        while q and len(out) < limit:
            cr, cc = q.popleft()
            adj_shroud = False
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = cr + dr, cc + dc
                if not (0 <= nr < H and 0 <= nc < W):
                    continue
                v = int(self.allocentric_grid[nr, nc])
                if v == self.shroud_val:
                    adj_shroud = True
                elif (nr, nc) not in seen and v in self.traversable_features:
                    seen.add((nr, nc))
                    q.append((nr, nc))
            if adj_shroud and (cr, cc) != (sr, sc):
                out.append((cr, cc))
        return out


__all__ = ["CoreSpatialAffordanceMap"]
