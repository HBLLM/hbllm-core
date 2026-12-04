"""Unit tests for TopologicalCutSetAnalyzer."""

from __future__ import annotations

from hbllm.hcir.topological_cut_set import TopologicalCutSetAnalyzer


def test_unpartitioned_path() -> None:
    """Verify that an open grid is detected as not partitioned."""
    grid_shape = (10, 10)
    barriers: set[tuple[int, int]] = set()
    start = (1, 1)
    goal = (8, 8)

    res = TopologicalCutSetAnalyzer.analyze_cut_set(
        start=start, goal=goal, blocked_nodes=barriers, grid_shape=grid_shape
    )
    assert not res.is_partitioned
    assert goal in res.start_component
    assert res.best_gate_cell is None


def test_partitioned_maze_detects_cut_set_and_gate() -> None:
    """Verify that a wall separating left and right halves is identified as cut-set."""
    grid_shape = (10, 10)
    # Vertical wall down column 5 from row 0 to 9
    barriers: set[tuple[int, int]] = {(r, 5) for r in range(10)}
    start = (2, 2)
    goal = (2, 8)

    res = TopologicalCutSetAnalyzer.analyze_cut_set(
        start=start, goal=goal, blocked_nodes=barriers, grid_shape=grid_shape
    )
    assert res.is_partitioned
    assert goal not in res.start_component
    assert len(res.cut_set) > 0
    # The best gate cell should be at column 5, closest to row 2
    assert res.best_gate_cell is not None
    assert res.best_gate_cell[1] == 5
    assert res.best_gate_cell[0] == 2  # Closest to (2, 8)
    assert res.approach_cell == (2, 4)  # Accessible cell adjacent to (2, 5)


def test_analyze_manifold_topology_with_blocked_nodes() -> None:
    """Verify analyze_manifold_topology, cut_set, best_gate_cell, and min-cut use blocked_nodes."""
    grid_shape = (6, 6)
    blocked = {(r, 3) for r in range(6)}
    res = TopologicalCutSetAnalyzer.analyze_manifold_topology(
        start=(2, 1),
        goal=(2, 5),
        blocked_nodes=blocked,
        grid_shape=grid_shape,
    )
    assert res.cut_set_result.is_partitioned
    assert len(res.cut_set_result.cut_set) > 0
    assert res.cut_set_result.best_gate_cell == (2, 3)
    assert res.min_cut_result is not None
    assert len(res.min_cut_result.critical_cut_cells) > 0


def test_compute_betti_invariants_deep_grid_no_recursion_error() -> None:
    """Verify that compute_betti_invariants handles deep graphs (> recursion limit) without RecursionError."""
    # A single corridor of 2500 cells exceeds Python's default recursion limit (1000)
    cells = {(0, c) for c in range(2500)}
    betti = TopologicalCutSetAnalyzer.compute_betti_invariants((1, 2500), cells)
    assert betti.betti_0 == 1
    assert betti.betti_1 == 0
    # Endpoints are not articulation points; inner 2498 cells are bottlenecks
    assert len(betti.bottlenecks) == 2498
