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


def test_rust_and_python_weighted_cut_set_and_min_cut_parity(monkeypatch) -> None:
    """Verify Rust ALU and pure-Python fallback produce identical cut-set and min-cut results."""
    import hbllm.hcir.topological_cut_set as tcs

    grid_shape = (6, 6)
    blocked = {(r, 3) for r in range(6)}
    passability = {(4, 3): 0.85}

    rust_cut = TopologicalCutSetAnalyzer.analyze_cut_set(
        start=(1, 1),
        goal=(1, 5),
        blocked_nodes=blocked,
        grid_shape=grid_shape,
        passability_degrees=passability,
    )
    rust_flow = TopologicalCutSetAnalyzer.compute_min_cut_max_flow(
        start=(1, 1),
        goal=(1, 5),
        grid_shape=grid_shape,
        blocked_nodes=blocked,
        passability_degrees=passability,
    )

    monkeypatch.setattr(tcs, "_rust_sim", None)
    monkeypatch.setattr(tcs, "_rust_graph", None)

    py_cut = TopologicalCutSetAnalyzer.analyze_cut_set(
        start=(1, 1),
        goal=(1, 5),
        blocked_nodes=blocked,
        grid_shape=grid_shape,
        passability_degrees=passability,
    )
    py_flow = TopologicalCutSetAnalyzer.compute_min_cut_max_flow(
        start=(1, 1),
        goal=(1, 5),
        grid_shape=grid_shape,
        blocked_nodes=blocked,
        passability_degrees=passability,
    )

    assert rust_cut.is_partitioned == py_cut.is_partitioned is True
    assert rust_cut.start_component == py_cut.start_component
    assert rust_cut.goal_component == py_cut.goal_component
    assert rust_cut.cut_set == py_cut.cut_set
    assert rust_cut.best_gate_cell == py_cut.best_gate_cell == (4, 3)
    assert rust_cut.approach_cell == py_cut.approach_cell == (4, 2)

    assert abs(rust_flow.max_flow - py_flow.max_flow) < 1e-6
    assert abs(rust_flow.min_cut_capacity - py_flow.min_cut_capacity) < 1e-6
    assert rust_flow.critical_cut_cells == py_flow.critical_cut_cells
    assert (4, 3) in rust_flow.critical_cut_cells


def test_fuzzy_and_transition_kb_weighted_cut_set_prefers_unlockable_gate() -> None:
    """Verify TransitionKB and fuzzy passability weights select unlockable gates over solid walls."""
    import numpy as np

    from hbllm.hcir.world.causal.transition_kb import TransitionKnowledgeBase, TransitionOutcome

    grid = np.zeros((6, 6), dtype=int)
    for r in range(6):
        grid[r, 3] = 3  # Immutable wall feature
    grid[5, 3] = 7  # Unlockable / state-mutating gate far from direct line (1,1)->(1,5)

    kb = TransitionKnowledgeBase()
    for _ in range(4):
        kb.record_outcome(3, TransitionOutcome.BLOCKED, evidence="solid_wall")
    kb.record_outcome(7, TransitionOutcome.MUTATED_STATE, evidence="unlockable_gate")

    blocked = {(r, 3) for r in range(6)}
    res = TopologicalCutSetAnalyzer.analyze_cut_set(
        start=(1, 1),
        goal=(1, 5),
        blocked_nodes=blocked,
        grid_shape=(6, 6),
        transition_kb=kb,
        grid=grid,
    )
    assert res.is_partitioned
    assert res.best_gate_cell == (5, 3)
    assert res.approach_cell == (5, 2)
    assert res.node_costs[(5, 3)] < res.node_costs[(1, 3)]

    min_cut = TopologicalCutSetAnalyzer.compute_min_cut_max_flow(
        start=(1, 1),
        goal=(1, 5),
        grid_shape=(6, 6),
        blocked_nodes=blocked,
        transition_kb=kb,
        grid=grid,
    )
    assert min_cut.max_flow < 20.0
    assert (5, 3) in min_cut.critical_cut_cells


def test_rust_and_python_betti_invariants_parity(monkeypatch) -> None:
    """Verify Rust compute_betti_invariants matches pure-Python topology invariants."""
    import hbllm.hcir.topological_cut_set as tcs

    # 5x5 loop + dead-end spur at (4, 2)
    cells = {
        (0, 0),
        (0, 1),
        (0, 2),
        (1, 0),
        (1, 2),
        (2, 0),
        (2, 1),
        (2, 2),
        (3, 2),
        (4, 2),
    }
    rust_betti = TopologicalCutSetAnalyzer.compute_betti_invariants((5, 5), cells)
    monkeypatch.setattr(tcs, "_rust_sim", None)
    py_betti = TopologicalCutSetAnalyzer.compute_betti_invariants((5, 5), cells)

    assert rust_betti.betti_0 == py_betti.betti_0 == 1
    assert rust_betti.betti_1 == py_betti.betti_1 == 1
    assert rust_betti.euler_characteristic == py_betti.euler_characteristic == 0
    assert rust_betti.bottlenecks == py_betti.bottlenecks
    assert sorted(sorted(c) for c in rust_betti.cavities) == sorted(
        sorted(c) for c in py_betti.cavities
    )
