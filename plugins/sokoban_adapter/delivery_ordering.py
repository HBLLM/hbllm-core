"""Sokoban multi-box delivery ordering — moved verbatim from
``hbllm/hcir/subgoal_decomposer.py``.  Box→target matching is task-specific and
belongs in the adapter, not the task-agnostic core.
"""

from __future__ import annotations

import math

import numpy as np


@staticmethod
def order_multibox_deliveries(
    boxes: list[tuple[int, int]],
    targets: list[tuple[int, int]],
    barrier_cells: set[tuple[int, int]] | None = None,
    avatar_pos: tuple[int, int] | None = None,
    bottleneck_cells: set[tuple[int, int]] | None = None,
) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """Computes an optimal, deadlock-free matching and delivery order of boxes to targets.

    1. Uses Hungarian matching (scipy.optimize.linear_sum_assignment) on Manhattan distance
       between candidate boxes and targets to minimize total transportation displacement.
    2. Orders matched pairs topologically to prevent corridor / target-room deadlocks:
       - Boxes that sit in or obstruct bottlenecks/doorways are prioritized for first delivery.
       - Targets positioned deeper in enclosed target zones (furthest from entrances/bottlenecks)
         are filled first so subsequent deliveries are not obstructed.
       - If depths are equal, prioritizes boxes closest to avatar.
    """
    if not boxes or not targets:
        return []

    try:
        from scipy.optimize import linear_sum_assignment

        has_scipy = True
    except ImportError:
        has_scipy = False

    num_boxes = len(boxes)
    num_targets = len(targets)
    cost_matrix = np.zeros((num_boxes, num_targets), dtype=float)

    for i, (br, bc) in enumerate(boxes):
        for j, (tr, tc) in enumerate(targets):
            cost_matrix[i, j] = abs(br - tr) + abs(bc - tc)

    if has_scipy:
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        matched_pairs = [(boxes[r], targets[c]) for r, c in zip(row_ind, col_ind)]
    else:
        matched_pairs = []
        used_targets = set()
        for r, b in enumerate(boxes):
            best_c = -1
            best_dist = float("inf")
            for c, t in enumerate(targets):
                if c not in used_targets and cost_matrix[r, c] < best_dist:
                    best_dist = cost_matrix[r, c]
                    best_c = c
            if best_c >= 0:
                used_targets.add(best_c)
                matched_pairs.append((b, targets[best_c]))

    def pair_priority(
        pair: tuple[tuple[int, int], tuple[int, int]],
    ) -> tuple[int, float, float]:
        box, target = pair
        is_bottleneck_box = 0 if (bottleneck_cells and box in bottleneck_cells) else 1

        if bottleneck_cells:
            min_bottleneck_dist = min(
                math.hypot(target[0] - bnr, target[1] - bnc) for bnr, bnc in bottleneck_cells
            )
            target_depth_score = -min_bottleneck_dist
        else:
            target_depth_score = 0.0

        avatar_dist = (
            math.hypot(box[0] - avatar_pos[0], box[1] - avatar_pos[1])
            if avatar_pos is not None
            else 0.0
        )

        return (is_bottleneck_box, target_depth_score, avatar_dist)

    matched_pairs.sort(key=pair_priority)
    return matched_pairs
