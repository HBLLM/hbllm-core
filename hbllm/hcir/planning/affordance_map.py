"""Dynamics-Grounded Spatial Affordance Map & Core Allocentric Belief Persistence.

Learns traversable vs. impassable tile roles strictly from observed movement transitions
(`PASS_THROUGH` / `TRAVERSED` vs. `BLOCKED`), detects dynamic occlusion shrouds from
viewport shifts, and maintains a core-owned persistent allocentric grid.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Sequence
from itertools import zip_longest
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
        self.visited_coords: set[tuple[int, ...]] = set()
        self.blocked_coords: set[tuple[int, ...]] = set()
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
        self.visited_coords.clear()
        self.blocked_coords.clear()
        self.repeatable_entity_visits.clear()

    def observe_nd_transition(
        self,
        *,
        coord: Sequence[int] | None = None,
        prev_coord: Sequence[int] | None = None,
        intended_delta: Sequence[int] | None = None,
        moved: bool = False,
        target_feature: int | None = None,
        transition_kb: TransitionKnowledgeBase | None = None,
    ) -> None:
        """Record N-D manifold traversability and blockage outcomes into `TransitionKnowledgeBase`."""
        if coord is not None:
            tup = tuple(int(v) for v in coord)
            self.visited_coords.add(tup)
            self.blocked_coords.discard(tup)
            if len(tup) == 2:
                self.visited_cells.add((tup[0], tup[1]))
                self.blocked_cells.discard((tup[0], tup[1]))
            if moved and target_feature is not None:
                self.traversable_features.add(target_feature)
                self.impassable_features.discard(target_feature)
                if transition_kb is not None:
                    transition_kb.record_outcome(
                        target_feature, TransitionOutcome.TRAVERSED, scope="feature", weight=1.0
                    )
        if not moved and prev_coord is not None and intended_delta is not None:
            blocked = tuple(
                int(p) + int(d) for p, d in zip_longest(prev_coord, intended_delta, fillvalue=0)
            )
            self.blocked_coords.add(blocked)
            if len(blocked) == 2:
                self.blocked_cells.add((blocked[0], blocked[1]))
            if target_feature is not None:
                if transition_kb is not None:
                    bel = transition_kb.record_outcome(
                        target_feature,
                        TransitionOutcome.BLOCKED,
                        scope="feature",
                        weight=0.75,
                    )
                    if (
                        bel.dirichlet_posterior().p_block >= 0.6
                        and target_feature not in self.traversable_features
                    ):
                        self.impassable_features.add(target_feature)
                elif target_feature not in self.traversable_features:
                    self.impassable_features.add(target_feature)

    def nd_frontier_coords(
        self,
        origin: Sequence[int] | None,
        candidates: Iterable[Sequence[int]],
        *,
        limit: int = 16,
    ) -> list[tuple[int, ...]]:
        """Rank unvisited/non-blocked N-D coordinates nearest to `origin` by Manhattan distance."""
        if origin is None:
            return []
        orig = tuple(int(v) for v in origin)
        ranked: list[tuple[int, tuple[int, ...]]] = []
        for cand in candidates:
            tup = tuple(int(v) for v in cand)
            if tup == orig or tup in self.visited_coords or tup in self.blocked_coords:
                continue
            dist = sum(abs(a - b) for a, b in zip_longest(orig, tup, fillvalue=0))
            ranked.append((dist, tup))
        ranked.sort(key=lambda item: item[0])
        return [tup for _, tup in ranked[:limit]]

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

        # 3. Classify tile affordances strictly from observed movement outcomes via N-D transition ALU
        target_feat: int | None = None
        if (
            self.prev_raw_grid is not None
            and self.prev_raw_grid.shape == arr.shape
            and prev_ego_pos is not None
        ):
            if moved and ego_pos is not None and 0 <= ego_pos[0] < H and 0 <= ego_pos[1] < W:
                cand_feat = int(self.prev_raw_grid[ego_pos[0], ego_pos[1]])
                if self.shroud_val is None or cand_feat != self.shroud_val:
                    target_feat = cand_feat
            elif (not moved) and intended_vec is not None:
                nr = int(prev_ego_pos[0]) + int(intended_vec[0])
                nc = int(prev_ego_pos[1]) + int(intended_vec[1])
                if 0 <= nr < H and 0 <= nc < W:
                    cand_feat = int(self.prev_raw_grid[nr, nc])
                    if self.shroud_val is None or cand_feat != self.shroud_val:
                        target_feat = cand_feat
        self.observe_nd_transition(
            coord=ego_pos,
            prev_coord=prev_ego_pos,
            intended_delta=intended_vec,
            moved=moved,
            target_feature=target_feat,
            transition_kb=transition_kb,
        )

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
