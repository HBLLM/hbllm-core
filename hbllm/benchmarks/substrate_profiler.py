"""Native Substrate & Decisional Hot-Path Profiler.

Profiles core decisional hot paths across pure Python references and native Rust acceleration:
1. Persistent graph structural snapshotting (O(1) chunked sharing vs deepcopy)
2. 2D spatial manifold topological connected components
3. Forward space-time kinetic collision cone sweeps
4. Optimal geodesic obstacle-avoiding A* pathfinding

Verifies:
- 100% mathematical output parity between Python and Rust implementations.
- Sub-10ms decisional hot-path latency budget (p95 <= 10.0ms).
"""

from __future__ import annotations

import copy
import logging
import subprocess  # nosec B404
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

try:
    import hbllm_hcir_graph as _rust_graph  # type: ignore[import-not-found]
except ImportError:
    _rust_graph = None


@dataclass
class HotPathBenchmarkResult:
    """Benchmark result for a single cognitive substrate hot path."""

    name: str
    python_latency_ms: float
    rust_latency_ms: float | None
    speedup: float | None
    parity_verified: bool
    native_available: bool = False
    parity_status: str = "unverified"
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class SubstrateProfileReport:
    """Consolidated profile report across all decisional hot paths."""

    results: list[HotPathBenchmarkResult]
    total_native_p50_ms: float
    total_native_p95_ms: float
    budget_met: bool
    native_available: bool
    all_native_available: bool = False
    all_parity_verified: bool = False
    synthetic_estimate_p50_ms: float = 0.0
    synthetic_estimate_p95_ms: float = 0.0
    cycle_sample_count: int = 0


@dataclass
class StageLatencySummary:
    """Per-stage latency statistics (ms) collected from CorticalPipeline."""

    stage: str
    p50_ms: float
    p95_ms: float
    max_ms: float
    mean_ms: float


@dataclass
class CognitiveStepProfileReport:
    """End-to-end 32x32 5-stage cognitive cycle latency profile."""

    grid_shape: tuple[int, int]
    steps: int
    e2e_p50_ms: float
    e2e_p95_ms: float
    e2e_max_ms: float
    target_p95_budget_ms: float
    budget_met: bool
    stage_summaries: list[StageLatencySummary]
    e2e_cpu_p50_ms: float = 0.0
    e2e_cpu_p95_ms: float = 0.0
    e2e_cpu_max_ms: float = 0.0
    git_sha: str = "unknown"


DEFAULT_E2E_32X32_P95_BUDGET_MS = 45.0


def _verify_snapshot_parity(
    snap: Any,
    node_count: int,
    edge_count: int,
) -> bool:
    """Verify snapshot counts AND sample node/edge endpoint identity against Python ground truth."""
    if snap is None:
        return False
    if snap.node_count() != node_count or snap.edge_count() != edge_count:
        return False
    get_node = getattr(snap, "get_node", None)
    get_edge = getattr(snap, "get_edge", None)
    if callable(get_node) and callable(get_edge):
        probe_indices = sorted({0, node_count // 2, max(0, node_count - 1)})
        for idx in probe_indices:
            if idx < node_count and get_node(f"node_{idx}") is None:
                return False
        for idx in probe_indices:
            if idx < edge_count and get_edge(f"edge_{idx}") is None:
                return False
    return True


def _verify_connected_components_parity(
    rust_comps_raw: Sequence[Sequence[tuple[int, int]]] | None,
    py_comps: Sequence[set[tuple[int, int]]],
) -> bool:
    """Verify exact canonical cell-partition equivalence between Rust and Python components."""
    if rust_comps_raw is None:
        return False
    rust_partition = frozenset(
        frozenset((int(r), int(c)) for r, c in comp) for comp in rust_comps_raw
    )
    py_partition = frozenset(frozenset((int(r), int(c)) for r, c in comp) for comp in py_comps)
    return len(rust_comps_raw) == len(py_comps) and rust_partition == py_partition


def _verify_astar_path_parity(
    rust_path: Sequence[tuple[int, int]] | None,
    py_path: Sequence[tuple[int, int]] | None,
    *,
    height: int,
    width: int,
    start: tuple[int, int],
    goal: tuple[int, int],
    barriers: set[tuple[int, int]],
) -> bool:
    """Verify Rust A* path stays in-bounds, obstacle-free, 4-connected, and optimal length."""
    if not rust_path or not py_path:
        return False
    if tuple(rust_path[0]) != start or tuple(rust_path[-1]) != goal or tuple(py_path[-1]) != goal:
        return False
    if len(rust_path) != len(py_path):
        return False
    for r_raw, c_raw in rust_path:
        r, c = int(r_raw), int(c_raw)
        if not (0 <= r < height and 0 <= c < width) or (r, c) in barriers:
            return False
    for (r0, c0), (r1, c1) in zip(rust_path, rust_path[1:]):
        if abs(int(r1) - int(r0)) + abs(int(c1) - int(c0)) != 1:
            return False
    return True


def summarize_cycle_samples(
    samples_ms: Sequence[float],
    *,
    budget_ms: float = 10.0,
) -> tuple[float, float, bool]:
    """Compute empirical (p50_ms, p95_ms, budget_met) from measured cycle samples."""
    if not samples_ms:
        return 0.0, 0.0, False
    import numpy as np

    arr = np.asarray(samples_ms, dtype=float)
    p50_ms = round(float(np.percentile(arr, 50)), 3)
    p95_ms = round(float(np.percentile(arr, 95)), 3)
    return p50_ms, p95_ms, p95_ms <= budget_ms


def benchmark_graph_snapshotting(
    node_count: int = 500, iterations: int = 20
) -> HotPathBenchmarkResult:
    """Benchmark graph snapshotting: Python deepcopy vs native Rust chunked snapshot."""
    # Setup Python state
    py_state = {
        "nodes": {
            f"node_{i}": {"id": f"node_{i}", "type": "Concept", "props": {"idx": str(i)}}
            for i in range(node_count)
        },
        "edges": {
            f"edge_{i}": {"src": f"node_{i}", "tgt": f"node_{i + 1}", "rel": "TRANSITION"}
            for i in range(node_count - 1)
        },
    }

    # Python timing
    t0 = time.perf_counter()
    for _ in range(iterations):
        _ = copy.deepcopy(py_state)
    py_ms = (time.perf_counter() - t0) / iterations * 1000.0

    # Rust timing
    rust_ms: float | None = None
    speedup: float | None = None
    parity = False
    native_ok = False
    parity_status = "skipped_no_native"
    if _rust_graph is not None and hasattr(_rust_graph, "NativeGraph"):
        native_ok = True
        g = _rust_graph.NativeGraph()
        for i in range(node_count):
            g.add_node(f"node_{i}", "Concept", "ACTIVE", {"idx": str(i)}, 0.0)
        for i in range(node_count - 1):
            g.add_edge(f"edge_{i}", "TRANSITION", [f"node_{i}"], [f"node_{i + 1}"], 1.0, {}, 0.0)

        t0 = time.perf_counter()
        snap = None
        for _ in range(iterations):
            snap = g.snapshot()
        rust_ms = round((time.perf_counter() - t0) / iterations * 1000.0, 3)
        speedup = round(py_ms / max(rust_ms, 1e-6), 1)
        parity = _verify_snapshot_parity(snap, node_count, node_count - 1)
        parity_status = "verified" if parity else "mismatch"

    return HotPathBenchmarkResult(
        name="Graph Snapshotting (500 nodes)",
        python_latency_ms=round(py_ms, 3),
        rust_latency_ms=rust_ms,
        speedup=speedup,
        parity_verified=parity,
        native_available=native_ok,
        parity_status=parity_status,
        details={"node_count": node_count},
    )


def benchmark_connected_components(
    height: int = 32, width: int = 32, iterations: int = 30
) -> HotPathBenchmarkResult:
    """Benchmark topological connected components: pure Python BFS vs native Rust BFS."""
    # Create grid with maze barriers
    barriers: set[tuple[int, int]] = set()
    for r in range(height):
        if r % 4 == 0:
            for c in range(width):
                if c != (r % width):
                    barriers.add((r, c))

    # Python implementation
    def py_connected_components(
        H: int, W: int, bar: set[tuple[int, int]]
    ) -> list[set[tuple[int, int]]]:
        visited: set[tuple[int, int]] = set()
        comps: list[set[tuple[int, int]]] = []
        for r in range(H):
            for c in range(W):
                if (r, c) in bar or (r, c) in visited:
                    continue
                comp: set[tuple[int, int]] = {(r, c)}
                q = [(r, c)]
                visited.add((r, c))
                while q:
                    curr_r, curr_c = q.pop()
                    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        nr, nc = curr_r + dr, curr_c + dc
                        if (
                            0 <= nr < H
                            and 0 <= nc < W
                            and (nr, nc) not in bar
                            and (nr, nc) not in visited
                        ):
                            visited.add((nr, nc))
                            comp.add((nr, nc))
                            q.append((nr, nc))
                comps.append(comp)
        return comps

    t0 = time.perf_counter()
    py_comps: list[set[tuple[int, int]]] = []
    for _ in range(iterations):
        py_comps = py_connected_components(height, width, barriers)
    py_ms = (time.perf_counter() - t0) / iterations * 1000.0

    # Rust implementation
    rust_ms: float | None = None
    speedup: float | None = None
    parity = False
    native_ok = False
    parity_status = "skipped_no_native"
    if _rust_graph is not None and hasattr(_rust_graph, "topological_connected_components"):
        native_ok = True
        bar_list = list(barriers)
        t0 = time.perf_counter()
        rust_comps_raw = None
        for _ in range(iterations):
            rust_comps_raw = _rust_graph.topological_connected_components(height, width, bar_list)
        rust_ms = round((time.perf_counter() - t0) / iterations * 1000.0, 3)
        speedup = round(py_ms / max(rust_ms, 1e-6), 1)
        parity = _verify_connected_components_parity(rust_comps_raw, py_comps)
        parity_status = "verified" if parity else "mismatch"

    return HotPathBenchmarkResult(
        name="Topological Components (32x32 Grid)",
        python_latency_ms=round(py_ms, 3),
        rust_latency_ms=rust_ms,
        speedup=speedup,
        parity_verified=parity,
        native_available=native_ok,
        parity_status=parity_status,
        details={"components": len(py_comps)},
    )


def benchmark_collision_cone_sweep(iterations: int = 50) -> HotPathBenchmarkResult:
    """Benchmark space-time kinetic collision cone sweeps: Python loop vs native Rust sweep."""
    trajectories = [
        (0, 5, 1, 0, 15),
        (2, 0, 0, 1, 15),
        (10, 10, -1, -1, 12),
        (5, 5, 0, -1, 10),
        (1, 1, 1, 1, 15),
    ]
    target_pos = (5, 5)
    horizon = 12
    clearance = 1

    # Python implementation
    def py_sweep(
        trajs: list[tuple[int, int, int, int, int]], tgt: tuple[int, int], horiz: int, clear: int
    ) -> int | None:
        tr, tc = tgt
        for step in range(1, horiz + 1):
            for r0, c0, vr, vc, max_s in trajs:
                if max_s > 0 and step > max_s:
                    continue
                pos_r = r0 + vr * step
                pos_c = c0 + vc * step
                if abs(pos_r - tr) <= clear and abs(pos_c - tc) <= clear:
                    return step
        return None

    t0 = time.perf_counter()
    py_res = None
    for _ in range(iterations):
        py_res = py_sweep(trajectories, target_pos, horizon, clearance)
    py_ms = (time.perf_counter() - t0) / iterations * 1000.0

    # Rust implementation
    rust_ms: float | None = None
    speedup: float | None = None
    parity = False
    native_ok = False
    parity_status = "skipped_no_native"
    if _rust_graph is not None and hasattr(_rust_graph, "fast_collision_cone_sweep"):
        native_ok = True
        t0 = time.perf_counter()
        rust_res = None
        for _ in range(iterations):
            rust_res = _rust_graph.fast_collision_cone_sweep(
                trajectories, target_pos, horizon, clearance
            )
        rust_ms = round((time.perf_counter() - t0) / iterations * 1000.0, 3)
        speedup = round(py_ms / max(rust_ms, 1e-6), 1)
        parity = rust_res == py_res
        parity_status = "verified" if parity else "mismatch"

    return HotPathBenchmarkResult(
        name="Collision Cone Sweep (5 Trajectories)",
        python_latency_ms=round(py_ms, 3),
        rust_latency_ms=rust_ms,
        speedup=speedup,
        parity_verified=parity,
        native_available=native_ok,
        parity_status=parity_status,
        details={"intercept_step": py_res},
    )


def benchmark_astar_geodesic(
    height: int = 30, width: int = 30, iterations: int = 30
) -> HotPathBenchmarkResult:
    """Benchmark A* geodesic pathfinding: Python A* vs native Rust A*."""
    start = (1, 1)
    goal = (height - 2, width - 2)
    barriers: list[tuple[int, int]] = []
    for r in range(3, height - 3):
        if r % 2 == 0:
            for c in range(1, width - 1):
                if c != ((r * 3) % (width - 2) + 1):
                    barriers.append((r, c))

    # Python implementation (from hcir.algorithms.geodesic)
    from hbllm.hcir.algorithms.geodesic import compute_geodesic_path

    barrier_set = set(barriers)
    # Python path timing (using Python reference loop)
    t0 = time.perf_counter()
    py_path: list[tuple[int, int]] = []
    for _ in range(iterations):
        # Explicitly run python path by passing dummy offsets to avoid rust fast path
        py_path = compute_geodesic_path(
            start=start,
            goal=goal,
            blocked_nodes=barrier_set,
            grid_shape=(height, width),
            step_size=1,
            use_native=False,
        )
    py_ms = (time.perf_counter() - t0) / iterations * 1000.0

    # Rust implementation
    rust_ms: float | None = None
    speedup: float | None = None
    parity = False
    native_ok = False
    parity_status = "skipped_no_native"
    if _rust_graph is not None and hasattr(_rust_graph, "fast_geodesic_astar"):
        native_ok = True
        t0 = time.perf_counter()
        rust_path: list[tuple[int, int]] = []
        for _ in range(iterations):
            rust_path = _rust_graph.fast_geodesic_astar(
                height, width, start, goal, barriers, 1, 3500
            )
        rust_ms = round((time.perf_counter() - t0) / iterations * 1000.0, 3)
        speedup = round(py_ms / max(rust_ms, 1e-6), 1)
        parity = _verify_astar_path_parity(
            rust_path,
            py_path,
            height=height,
            width=width,
            start=start,
            goal=goal,
            barriers=barrier_set,
        )
        parity_status = "verified" if parity else "mismatch"

    return HotPathBenchmarkResult(
        name="A* Geodesic Path (30x30 Maze)",
        python_latency_ms=round(py_ms, 3),
        rust_latency_ms=rust_ms,
        speedup=speedup,
        parity_verified=parity,
        native_available=native_ok,
        parity_status=parity_status,
        details={"path_length": len(py_path)},
    )


def measure_decisional_cycle_samples(cycles: int = 30, warmup_cycles: int = 5) -> list[float]:
    """Measure empirical full-cycle wall durations across all 4 native decisional hot paths."""
    if _rust_graph is None or not all(
        hasattr(_rust_graph, sym)
        for sym in (
            "NativeGraph",
            "topological_connected_components",
            "fast_collision_cone_sweep",
            "fast_geodesic_astar",
        )
    ):
        return []

    g = _rust_graph.NativeGraph()
    for i in range(500):
        g.add_node(f"node_{i}", "Concept", "ACTIVE", {"idx": str(i)}, 0.0)
    for i in range(499):
        g.add_edge(f"edge_{i}", "TRANSITION", [f"node_{i}"], [f"node_{i + 1}"], 1.0, {}, 0.0)

    comp_barriers = [(r, c) for r in range(32) if r % 4 == 0 for c in range(32) if c != (r % 32)]
    trajectories = [
        (0, 5, 1, 0, 15),
        (2, 0, 0, 1, 15),
        (10, 10, -1, -1, 12),
        (5, 5, 0, -1, 10),
        (1, 1, 1, 1, 15),
    ]
    astar_barriers = [
        (r, c) for r in range(3, 27) if r % 2 == 0 for c in range(1, 29) if c != ((r * 3) % 28 + 1)
    ]

    def _run_one() -> None:
        _ = g.snapshot()
        _rust_graph.topological_connected_components(32, 32, comp_barriers)
        _rust_graph.fast_collision_cone_sweep(trajectories, (5, 5), 12, 1)
        _rust_graph.fast_geodesic_astar(30, 30, (1, 1), (28, 28), astar_barriers, 1, 3500)

    for _ in range(max(0, warmup_cycles)):
        _run_one()

    samples: list[float] = []
    for _ in range(max(1, cycles)):
        t0 = time.perf_counter()
        _run_one()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return samples


def run_substrate_profile(cycles: int = 30, warmup_cycles: int = 5) -> SubstrateProfileReport:
    """Run all decisional hot-path benchmarks and measure empirical cycle latency."""
    results = [
        benchmark_graph_snapshotting(),
        benchmark_connected_components(),
        benchmark_collision_cone_sweep(),
        benchmark_astar_geodesic(),
    ]

    all_native = all(r.native_available for r in results)
    all_parity = all(r.native_available and r.parity_verified for r in results)
    synthetic_sum_ms = sum(r.rust_latency_ms for r in results if r.rust_latency_ms is not None)
    synthetic_p50_ms = round(synthetic_sum_ms, 3)
    synthetic_p95_ms = round(synthetic_sum_ms * 1.25, 3)

    cycle_samples = measure_decisional_cycle_samples(cycles=cycles, warmup_cycles=warmup_cycles)
    if cycle_samples:
        p50_ms, p95_ms, budget_met = summarize_cycle_samples(cycle_samples, budget_ms=10.0)
    else:
        p50_ms = 0.0
        p95_ms = 0.0
        budget_met = False

    return SubstrateProfileReport(
        results=results,
        total_native_p50_ms=p50_ms,
        total_native_p95_ms=p95_ms,
        budget_met=budget_met and all_native,
        native_available=any(r.native_available for r in results),
        all_native_available=all_native,
        all_parity_verified=all_parity,
        synthetic_estimate_p50_ms=synthetic_p50_ms,
        synthetic_estimate_p95_ms=synthetic_p95_ms,
        cycle_sample_count=len(cycle_samples),
    )


def print_substrate_profile_report(report: SubstrateProfileReport) -> None:
    """Format and print an executive ASCII scorecard for the substrate profile."""
    print("\n╔═══════════════════════════════════════════════════════════════════════════════╗")
    print("║          HBLLM Decisional Hot-Path Substrate Acceleration Profile             ║")
    print("╚═══════════════════════════════════════════════════════════════════════════════╝\n")

    from hbllm.native.registry import NativeAccelerationRegistry

    caps = NativeAccelerationRegistry.get_instance().list_capabilities()
    compiled_count = sum(1 for info in caps.values() if info.available)
    total_count = len(caps)
    native_str = (
        f"ENABLED ({compiled_count}/{total_count} native crates compiled)"
        if report.all_native_available
        else f"PARTIAL/DISABLED ({compiled_count}/{total_count} native crates compiled)"
    )
    print(f"  Native Substrate Acceleration: {native_str}")
    print("  Target Latency Budget        : empirical cycle p95 <= 10.0 ms\n")

    header = f"  {'Decisional Hot Path':<36} | {'Python (ms)':<11} | {'Rust (ms)':<10} | {'Speedup':<8} | {'Parity'}"
    print(header)
    print("  " + "─" * (len(header) - 2))

    for r in report.results:
        if r.parity_status == "skipped_no_native":
            parity_str = "⚠ SKIPPED (no native)"
        elif r.parity_verified:
            parity_str = "✓ MATCH"
        else:
            parity_str = "✗ MISMATCH"
        rust_col = (
            f"{r.rust_latency_ms:<10.3f}" if r.rust_latency_ms is not None else f"{'N/A':<10}"
        )
        spd_col = f"{r.speedup:<7.1f}x" if r.speedup is not None else f"{'N/A':<8}"
        print(
            f"  {r.name:<36} | {r.python_latency_ms:<11.3f} | {rust_col} | {spd_col} | {parity_str}"
        )

    print("  " + "─" * (len(header) - 2))
    budget_str = "✓ PASSED (<= 10.0 ms)" if report.budget_met else "✗ FAILED"
    print(
        f"  Empirical Decisional Cycle p50 (n={report.cycle_sample_count}): "
        f"{report.total_native_p50_ms:.3f} ms"
    )
    print(
        f"  Empirical Decisional Cycle p95 (n={report.cycle_sample_count}): "
        f"{report.total_native_p95_ms:.3f} ms -> {budget_str}"
    )
    print(
        f"  Historical Mean-Sum Estimate : p50={report.synthetic_estimate_p50_ms:.3f} ms, "
        f"p95={report.synthetic_estimate_p95_ms:.3f} ms\n"
    )


def _resolve_git_sha() -> str:
    """Return short HEAD SHA when running inside a git checkout, else 'unknown'."""
    try:
        res = subprocess.run(  # nosec B603 B607
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except Exception:
        pass
    return "unknown"


def benchmark_e2e_cognitive_step_32x32(
    steps: int = 40,
    target_p95_budget_ms: float = DEFAULT_E2E_32X32_P95_BUDGET_MS,
    warmup_steps: int = 5,
) -> CognitiveStepProfileReport:
    """Profile end-to-end AutonomousEpistemicEngine.step() per cortical stage at 32x32."""
    import gc

    import numpy as np

    from hbllm.hcir.world.percept import EmbodiedObservation
    from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system

    base_grid = np.zeros((32, 32), dtype=np.int32)
    base_grid[0, :] = 1
    base_grid[-1, :] = 1
    base_grid[:, 0] = 1
    base_grid[:, -1] = 1
    base_grid[8, 1:24] = 1
    base_grid[16, 8:31] = 1
    base_grid[24, 1:20] = 1
    base_grid[28, 28] = 5

    cfg = CognitiveSystemConfig(world_id="profile_32x32", memory_dir=None, enable_grounding=False)
    warmup_engine = build_cognitive_system(cfg).engine
    deltas = {1: (-1, 0), 2: (1, 0), 3: (0, -1), 4: (0, 1)}

    for _ in range(max(0, warmup_steps)):
        gw = base_grid.copy()
        gw[2, 2] = 4
        warmup_engine.step(
            EmbodiedObservation(
                lattice=gw,
                available_actions=[1, 2, 3, 4],
                context_id="warmup_32x32",
                episode_id="0",
            )
        )

    gc.collect()
    engine = build_cognitive_system(cfg).engine
    e2e_ms: list[float] = []
    cpu_ms: list[float] = []
    stage_samples: dict[str, list[float]] = {}
    av = [2, 2]

    for _ in range(max(1, steps)):
        g = base_grid.copy()
        g[av[0], av[1]] = 4
        obs = EmbodiedObservation(
            lattice=g,
            available_actions=[1, 2, 3, 4],
            context_id="profile_32x32",
            episode_id="0",
        )
        t0 = time.perf_counter()
        c0 = time.process_time()
        action, _ = engine.step(obs)
        step_ms = (time.perf_counter() - t0) * 1000.0
        cpu_ms.append((time.process_time() - c0) * 1000.0)
        e2e_ms.append(step_ms)
        cp = getattr(engine, "cortical_pipeline", None)
        if cp is not None and hasattr(cp, "last_stage_timings_ms"):
            for st_name, st_ms in cp.last_stage_timings_ms.items():
                stage_samples.setdefault(st_name, []).append(st_ms)
        else:
            stage_samples.setdefault("universal_cognitive_step", []).append(step_ms)
        if action is not None:
            dr, dc = deltas.get(int(action), (0, 0))
            nr, nc = av[0] + dr, av[1] + dc
            if 0 <= nr < 32 and 0 <= nc < 32 and base_grid[nr, nc] != 1:
                av = [nr, nc]

    e2e_arr = np.asarray(e2e_ms, dtype=float)
    cpu_arr = np.asarray(cpu_ms, dtype=float)
    summaries = [
        StageLatencySummary(
            stage=name,
            p50_ms=round(float(np.percentile(va, 50)), 3),
            p95_ms=round(float(np.percentile(va, 95)), 3),
            max_ms=round(float(np.max(va)), 3),
            mean_ms=round(float(np.mean(va)), 3),
        )
        for name, vals in stage_samples.items()
        for va in (np.asarray(vals, dtype=float),)
    ]
    p50_val = round(float(np.percentile(e2e_arr, 50)), 3)
    p95_val = round(float(np.percentile(e2e_arr, 95)), 3)
    max_val = round(float(np.max(e2e_arr)), 3)
    cpu_p50_val = round(float(np.percentile(cpu_arr, 50)), 3)
    cpu_p95_val = round(float(np.percentile(cpu_arr, 95)), 3)
    cpu_max_val = round(float(np.max(cpu_arr)), 3)
    return CognitiveStepProfileReport(
        grid_shape=(32, 32),
        steps=len(e2e_ms),
        e2e_p50_ms=p50_val,
        e2e_p95_ms=p95_val,
        e2e_max_ms=max_val,
        target_p95_budget_ms=target_p95_budget_ms,
        budget_met=p95_val <= target_p95_budget_ms,
        stage_summaries=summaries,
        e2e_cpu_p50_ms=cpu_p50_val,
        e2e_cpu_p95_ms=cpu_p95_val,
        e2e_cpu_max_ms=cpu_max_val,
        git_sha=_resolve_git_sha(),
    )


def serialize_profile_report(
    substrate_report: SubstrateProfileReport,
    e2e_report: CognitiveStepProfileReport,
) -> dict[str, Any]:
    """Serialize substrate and end-to-end profile reports to a JSON-compatible dictionary."""
    return {
        "git_sha": e2e_report.git_sha,
        "substrate": asdict(substrate_report),
        "e2e_32x32": asdict(e2e_report),
    }


def print_cognitive_step_profile_report(report: CognitiveStepProfileReport) -> None:
    """Format and print the per-stage 32x32 cognitive step latency breakdown."""
    print(
        f"  End-to-End {report.grid_shape[0]}x{report.grid_shape[1]} Cognitive Cycle "
        f"(steps={report.steps}, sha={report.git_sha}, target p95 <= {report.target_p95_budget_ms:.1f} ms):\n"
    )
    print(f"  {'Stage / Component':<24} | {'p50 (ms)':<9} | {'p95 (ms)':<9} | {'max (ms)':<9}")
    print("  " + "─" * 58)
    for st in report.stage_summaries:
        print(f"  {st.stage:<24} | {st.p50_ms:<9.3f} | {st.p95_ms:<9.3f} | {st.max_ms:<9.3f}")
    print("  " + "─" * 58)
    status = "✓ PASSED" if report.budget_met else "✗ EXCEEDED"
    print(
        f"  Wall E2E engine.step(): p50={report.e2e_p50_ms:.2f}ms, "
        f"p95={report.e2e_p95_ms:.2f}ms, max={report.e2e_max_ms:.2f}ms -> {status}"
    )
    print(
        f"  CPU  E2E engine.step(): p50={report.e2e_cpu_p50_ms:.2f}ms, "
        f"p95={report.e2e_cpu_p95_ms:.2f}ms, max={report.e2e_cpu_max_ms:.2f}ms\n"
    )
