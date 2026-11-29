"""Topological deadlock detection tests for the Sokoban adapter.

One layout per deadlock type asserting detection, plus a solvable level
asserting no false positive and a box-on-target exemption.
"""

from __future__ import annotations

from plugins.sokoban_adapter.deadlock_detector import CounterfactualDeadlockDetector
from plugins.sokoban_adapter.types import SokobanDeadlockType


def _border_walls(h: int, w: int) -> set[tuple[int, int]]:
    walls: set[tuple[int, int]] = set()
    for c in range(w):
        walls.add((0, c))
        walls.add((h - 1, c))
    for r in range(h):
        walls.add((r, 0))
        walls.add((r, w - 1))
    return walls


class TestDeadlockDetector:
    def test_corner_deadlock_detected(self) -> None:
        """Box boxed into a wall corner (not on a target) -> CORNER."""
        walls = _border_walls(5, 5)
        evaluation = CounterfactualDeadlockDetector.detect(
            boxes={(1, 1)},
            goals=set(),
            static_barriers=walls,
            grid_shape=(5, 5),
        )
        assert evaluation.is_deadlock is True
        assert evaluation.deadlock_type == SokobanDeadlockType.CORNER

    def test_wall_freeze_deadlock_detected(self) -> None:
        """Box against a goal-free wall segment -> WALL_FREEZE."""
        walls = _border_walls(6, 6)
        evaluation = CounterfactualDeadlockDetector.detect(
            boxes={(1, 3)},
            goals=set(),
            static_barriers=walls,
            grid_shape=(6, 6),
        )
        assert evaluation.is_deadlock is True
        assert evaluation.deadlock_type == SokobanDeadlockType.WALL_FREEZE

    def test_square_2x2_deadlock_detected(self) -> None:
        """Four boxes forming an immovable 2x2 cluster -> SQUARE_2X2."""
        walls = _border_walls(7, 7)
        boxes = {(2, 2), (2, 3), (3, 2), (3, 3)}
        evaluation = CounterfactualDeadlockDetector.detect(
            boxes=boxes,
            goals=set(),
            static_barriers=walls,
            grid_shape=(7, 7),
        )
        assert evaluation.is_deadlock is True
        assert evaluation.deadlock_type == SokobanDeadlockType.SQUARE_2X2

    def test_line_freeze_deadlock_detected(self) -> None:
        """Two adjacent boxes frozen along the same wall satisfy the LINE_FREEZE predicate.

        Evaluation order classifies this layout as SQUARE_2X2 (the two boxes plus
        the backing wall complete a 2x2 solid window), so the predicate is
        exercised directly.
        """
        walls = _border_walls(6, 6)
        boxes = {(1, 3), (1, 4)}
        assert (
            CounterfactualDeadlockDetector.is_line_freeze_deadlock(
                (1, 3),
                goals=set(),
                static_barriers=walls,
                all_blocks=boxes,
                grid_shape=(6, 6),
            )
            is True
        )
        evaluation = CounterfactualDeadlockDetector.detect(
            boxes=boxes,
            goals=set(),
            static_barriers=walls,
            grid_shape=(6, 6),
        )
        assert evaluation.is_deadlock is True

    def test_solvable_level_no_false_positive(self) -> None:
        """A standard solvable micro-level must not be flagged."""
        walls = _border_walls(6, 6)
        evaluation = CounterfactualDeadlockDetector.detect(
            boxes={(3, 3)},
            goals={(2, 4)},
            static_barriers=walls,
            grid_shape=(6, 6),
        )
        assert evaluation.is_deadlock is False
        assert evaluation.deadlock_type == SokobanDeadlockType.NONE

    def test_box_on_target_never_deadlocked(self) -> None:
        """A box resting on a target is exempt even in a corner."""
        walls = _border_walls(5, 5)
        evaluation = CounterfactualDeadlockDetector.detect(
            boxes={(1, 1)},
            goals={(1, 1)},
            static_barriers=walls,
            grid_shape=(5, 5),
        )
        assert evaluation.is_deadlock is False
        assert evaluation.deadlock_type == SokobanDeadlockType.NONE
