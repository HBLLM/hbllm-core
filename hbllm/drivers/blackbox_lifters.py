"""Domain-agnostic perception lifters bridging raw DriverInput to SpatialEntity graphs."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np

from hbllm.drivers.blackbox_state import AgentState
from hbllm.hcir.spatial_entities import EntityRole, SpatialEntity

# ── Perception Lifter Protocol ────────────────────────────────────────────
# A lifter converts raw perception data (from driver.get_perception_data())
# into internal HCIR types (SpatialEntity, barriers). This is the boundary
# where domain-specific interpretation happens. Lifters are registered
# per source type and called ONLY inside the blackbox — never by drivers.

PerceptionLifterFn = Callable[
    [dict[str, Any], "AgentState"],
    tuple[list[SpatialEntity], set[tuple[int, int]]],
]


def default_grid_2d_lifter(
    perception_data: dict[str, Any],
    state: AgentState,
) -> tuple[list[SpatialEntity], set[tuple[int, int]]]:
    """Domain-agnostic perception lifter for 2D grid modalities.

    Extracts spatial entities and barriers using empirical feature memory:
    - Segments connected components of non-background cells.
    - Estimates background feature from perimeter distribution.
    - Identifies avatar from state.avatar_feature or perception data.
    - Dynamically maps entity roles:
        * Feature in learned_target_features -> EntityRole.GOAL
        * Feature in learned_obstacle_features -> barriers
        * Unknown features -> EntityRole.UNKNOWN
    """
    grid = perception_data.get("grid")
    if grid is None:
        return [], set()
    if not isinstance(grid, np.ndarray):
        grid = np.array(grid)
    if grid.ndim != 2:
        return [], set()

    H, W = grid.shape

    # Update avatar feature if provided in perception data
    if perception_data.get("avatar_feature") is not None:
        state.avatar_feature = perception_data.get("avatar_feature")
    elif perception_data.get("avatar_color") is not None:
        state.avatar_feature = perception_data.get("avatar_color")

    # Estimate background feature from perimeter mode
    perimeter = np.concatenate([grid[0, :], grid[-1, :], grid[:, 0], grid[:, -1]])
    vals, counts = np.unique(perimeter, return_counts=True)
    if state.avatar_feature is not None and len(vals) > 1:
        other_idx = [i for i, v in enumerate(vals) if v != state.avatar_feature]
        bg_val = (
            int(vals[other_idx[np.argmax(counts[other_idx])]])
            if other_idx
            else int(vals[np.argmax(counts)])
        )
    else:
        bg_val = int(vals[np.argmax(counts)]) if len(vals) > 0 else 0

    barriers: set[tuple[int, int]] = set()
    for r in range(H):
        for c in range(W):
            if int(grid[r, c]) in state.learned_obstacle_features:
                barriers.add((r, c))

    visited = np.zeros((H, W), dtype=bool)
    entities: list[SpatialEntity] = []

    # 1. Lift Avatar Entity if known
    if state.avatar_feature is not None:
        avatar_pts = np.argwhere(grid == state.avatar_feature)
        if len(avatar_pts) > 0:
            for ar, ac in avatar_pts:
                visited[ar, ac] = True
            min_r, min_c = avatar_pts.min(axis=0)
            max_r, max_c = avatar_pts.max(axis=0)
            cr, cc = avatar_pts.mean(axis=0)
            avatar_ent = SpatialEntity(
                id="agent",
                role=EntityRole.AGENT,
                centroid=(float(cr), float(cc)),
                grid_pos=(int(round(cr)), int(round(cc))),
                area=len(avatar_pts),
                bounding_box=(int(min_r), int(max_r), int(min_c), int(max_c)),
                feature_id=state.avatar_feature,
                properties={
                    "cells": [tuple(p) for p in avatar_pts],
                    "feature": state.avatar_feature,
                },
            )
            entities.append(avatar_ent)

    # 2. Lift Other Connected Components
    foreground_features = {
        int(grid[r, c])
        for r in range(H)
        for c in range(W)
        if int(grid[r, c]) != bg_val and int(grid[r, c]) not in state.learned_obstacle_features
    }
    grid_has_learned_targets = bool(foreground_features & state.learned_target_features)

    for r in range(H):
        for c in range(W):
            if visited[r, c]:
                continue
            val = int(grid[r, c])
            if val == bg_val:
                visited[r, c] = True
                continue
            if val in state.learned_obstacle_features:
                visited[r, c] = True
                continue

            # Connected component flood fill
            cells: list[tuple[int, int]] = []
            queue = [(r, c)]
            visited[r, c] = True
            while queue:
                cr, cc = queue.pop()
                cells.append((cr, cc))
                for nr, nc in ((cr - 1, cc), (cr + 1, cc), (cr, cc - 1), (cr, cc + 1)):
                    if 0 <= nr < H and 0 <= nc < W and not visited[nr, nc]:
                        if int(grid[nr, nc]) == val:
                            visited[nr, nc] = True
                            queue.append((nr, nc))

            min_r = min(p[0] for p in cells)
            max_r = max(p[0] for p in cells)
            min_c = min(p[1] for p in cells)
            max_c = max(p[1] for p in cells)

            # Check if this component is an outer border frame or massive wall partition
            is_outer_frame = (
                (min_r <= 1 and max_r >= H - 2 and min_c <= 1 and max_c >= W - 2)
                or (max_r - min_r >= H - 2 and max_c - min_c >= W - 2)
                or (len(cells) > H * W * 0.35)
            )
            if is_outer_frame:
                barriers.update(cells)
                continue

            centroid = (
                sum(p[0] for p in cells) / len(cells),
                sum(p[1] for p in cells) / len(cells),
            )
            grid_pos = (int(round(centroid[0])), int(round(centroid[1])))

            if val in state.learned_target_features:
                role = EntityRole.GOAL
                ent_id = f"goal_{val}_{len(entities)}"
            elif (not grid_has_learned_targets) and (1 <= len(cells) <= max(64, int(H * W * 0.08))):
                # Gestalt Visual Saliency: isolated, rare foreground cluster hypothesized as candidate goal
                role = EntityRole.GOAL
                ent_id = f"cand_goal_{val}_{len(entities)}"
            else:
                role = EntityRole.UNKNOWN
                ent_id = f"entity_{val}_{len(entities)}"

            saliency = 1.0 / math.log2(2 + len(cells))
            ent = SpatialEntity(
                id=ent_id,
                role=role,
                centroid=centroid,
                grid_pos=grid_pos,
                area=len(cells),
                bounding_box=(min_r, max_r, min_c, max_c),
                feature_id=val,
                properties={"cells": cells, "feature": val, "saliency": saliency},
            )
            sig_key = ent.get_signature_key()
            if sig_key in state.learned_affordance_rules:
                ent.role = state.learned_affordance_rules[sig_key].role
            elif sig_key in state.learned_obstacle_signatures:
                barriers.update(cells)
                continue
            elif sig_key in state.learned_cargo_signatures:
                ent.role = EntityRole.MANIPULABLE
            elif sig_key in state.learned_target_signatures:
                ent.role = EntityRole.GOAL

            entities.append(ent)

    return entities, barriers
