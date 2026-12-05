"""Topological Cut-Set & Gate Analyzer — Spatial Partitioning and Obstruction Bottleneck Discovery.

Identifies:
1. Disconnected spatial partitions (C_start vs C_goal) separated by impassable barriers.
2. The critical barrier cut-set (the separating barrier boundary).
3. The optimal gate/bottleneck cell to unlock or penetrate.
4. Accessible approach coordinates from the avatar's reachable component.
"""

from __future__ import annotations

import logging
import math
from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from hbllm.hcir.fuzzy import get_fuzzy_profile
from hbllm.hcir.world.causal.transition_kb import TransitionKnowledgeBase

try:
    import hbllm_hcir_graph as _rust_graph  # type: ignore[import-not-found]
except ImportError:
    _rust_graph = None

try:
    import hbllm_simulation_engine as _rust_sim  # type: ignore[import-not-found]
except ImportError:
    _rust_sim = None

logger = logging.getLogger(__name__)


def _clamp01(value: float) -> float:
    x = float(value)
    if math.isnan(x) or x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    return x


@dataclass
class CutSetResult:
    """Result of topological graph cut-set analysis."""

    is_partitioned: bool
    start_component: set[tuple[int, int]]
    goal_component: set[tuple[int, int]]
    cut_set: set[tuple[int, int]]
    best_gate_cell: tuple[int, int] | None
    approach_cell: (
        tuple[int, int] | None
    )  # Accessible cell in start_component adjacent to best_gate_cell
    all_gates: list[tuple[tuple[int, int], tuple[int, int]]] = field(default_factory=list)
    node_costs: dict[tuple[int, int], float] = field(default_factory=dict)


@dataclass
class BettiInvariants:
    """Persistent homology invariants for 2D spatial manifolds."""

    betti_0: int  # Number of connected components
    betti_1: int  # 1D cycle rank (number of independent loops/tunnels)
    euler_characteristic: int  # V - E
    cavities: list[set[tuple[int, int]]] = field(
        default_factory=list
    )  # Dead-end cavities/cul-de-sacs
    bottlenecks: set[tuple[int, int]] = field(
        default_factory=set
    )  # Articulation points / narrow corridors


@dataclass
class MinCutMaxFlowResult:
    """Result of max-flow min-cut network analysis on spatial partition."""

    max_flow: float
    min_cut_capacity: float
    cut_edges: list[tuple[tuple[int, int], tuple[int, int]]]
    source_partition: set[tuple[int, int]]
    sink_partition: set[tuple[int, int]]
    critical_cut_cells: set[tuple[int, int]]


@dataclass
class ManifoldTopologyResult:
    """Integrated spatial topology and homology analysis."""

    cut_set_result: CutSetResult
    betti_invariants: BettiInvariants
    min_cut_result: MinCutMaxFlowResult | None


class TopologicalCutSetAnalyzer:
    """Performs graph cut-set analysis on spatial grids to find partition bottlenecks."""

    @staticmethod
    def _normalize_transition_deltas(
        step_size: int,
        transition_deltas: Sequence[tuple[int, int]] | None,
    ) -> list[tuple[int, int]]:
        step = max(1, int(step_size))
        if transition_deltas is None:
            return [(-step, 0), (step, 0), (0, -step), (0, step)]
        seen: set[tuple[int, int]] = set()
        normalized: list[tuple[int, int]] = []
        for delta in transition_deltas:
            if len(delta) < 2:
                continue
            dr, dc = int(delta[0]), int(delta[1])
            if dr == 0 and dc == 0:
                continue
            pair = (dr, dc)
            if pair not in seen:
                seen.add(pair)
                normalized.append(pair)
        return normalized

    @staticmethod
    def get_reachable_component(
        start: tuple[int, int],
        blocked_nodes: set[tuple[int, int]] | frozenset[tuple[int, int]] = frozenset(),
        grid_shape: tuple[int, int] = (64, 64),
        step_size: int = 1,
        transition_deltas: Sequence[tuple[int, int]] | None = None,
    ) -> set[tuple[int, int]]:
        """Compute the flood-fill reachable connected component from start under calibrated operators."""
        H, W = grid_shape
        sr, sc = int(round(start[0])), int(round(start[1]))
        effective_blocked = set(blocked_nodes)
        if (sr, sc) in effective_blocked or not (0 <= sr < H and 0 <= sc < W):
            return set()

        deltas = TopologicalCutSetAnalyzer._normalize_transition_deltas(
            step_size, transition_deltas
        )
        if transition_deltas is not None and not deltas:
            return {(sr, sc)}

        is_unit_cardinal = step_size == 1 and set(deltas) == {(-1, 0), (1, 0), (0, -1), (0, 1)}
        if is_unit_cardinal and _rust_graph is not None:
            try:
                rust_comps = _rust_graph.topological_connected_components(
                    H,
                    W,
                    [(int(r), int(c)) for r, c in effective_blocked if 0 <= r < H and 0 <= c < W],
                )
                for comp in rust_comps:
                    comp_set = {(int(r), int(c)) for r, c in comp}
                    if (sr, sc) in comp_set:
                        return comp_set
                return set()
            except Exception as exc:
                logger.debug("Rust topological_connected_components fallback: %s", exc)

        visited = {(sr, sc)}
        queue: deque[tuple[int, int]] = deque([(sr, sc)])

        while queue:
            r, c = queue.popleft()
            for dr, dc in deltas:
                nr, nc = r + dr, c + dc
                if 0 <= nr < H and 0 <= nc < W:
                    if (nr, nc) not in visited and (nr, nc) not in effective_blocked:
                        visited.add((nr, nc))
                        queue.append((nr, nc))

        return visited

    @staticmethod
    def compute_node_breach_costs(
        blocked_nodes: set[tuple[int, int]] | frozenset[tuple[int, int]],
        *,
        passability_degrees: Mapping[tuple[int, int], float] | None = None,
        transition_kb: Any | None = None,
        grid: Any | None = None,
        fuzzy_profile: str = "product",
    ) -> dict[tuple[int, int], float]:
        """Compute probabilistic / fuzzy breach costs in ``[0.05, 10.0]`` for blocked cells."""
        kb = transition_kb if isinstance(transition_kb, TransitionKnowledgeBase) else None
        if passability_degrees is None and kb is None:
            return {}

        profile = get_fuzzy_profile(fuzzy_profile)
        unlock_target_feats: set[int] = set()
        if kb is not None:
            for rule in kb.query_causal_rules():
                eff = rule.effect_signature
                if eff.startswith("unlocks_feature:") or eff.startswith("removes_feature:"):
                    try:
                        unlock_target_feats.add(int(eff.split(":", 1)[1]))
                    except (IndexError, ValueError):
                        continue

        costs: dict[tuple[int, int], float] = {}
        for cell in blocked_nodes:
            r, c = int(cell[0]), int(cell[1])
            has_explicit = passability_degrees is not None and (r, c) in passability_degrees
            mu_exp = (
                _clamp01(passability_degrees[(r, c)])
                if has_explicit and passability_degrees is not None
                else 0.0
            )

            cost = 1.0
            if kb is not None:
                feat = -1
                if grid is not None:
                    try:
                        feat = int(grid[r, c])
                    except (IndexError, TypeError, KeyError, ValueError):
                        feat = -1
                ev = kb.evaluate_transition(feat, locus=(r, c))
                if ev.risk_cost > 0.0 and ev.confidence > 0.0:
                    costs[(r, c)] = 10.0
                    continue
                if ev.confidence > 0.0 or feat in unlock_target_feats:
                    mu_kb = _clamp01(ev.prior_pass)
                    if ev.mutates_state or feat in unlock_target_feats:
                        mu_kb = _clamp01(
                            mu_kb + 0.35
                            if feat not in unlock_target_feats
                            else max(mu_kb + 0.35, 0.75)
                        )
                    mu_combined = profile.t_norm(mu_exp, mu_kb) if has_explicit else mu_kb
                    if ev.mutates_state or ev.traversable or feat in unlock_target_feats:
                        cost = max(0.05, 1.0 - 0.9 * mu_combined)
                    else:
                        # Empirically impassable solid wall ranks strictly higher than 1.0
                        cost = 1.0 + 3.0 * (1.0 - mu_combined)
                    if has_explicit and not (
                        ev.mutates_state or ev.traversable or feat in unlock_target_feats
                    ):
                        # Blend down slightly if explicit passability overrides uncertainty
                        cost = min(cost, max(0.05, 1.0 - 0.9 * mu_combined) + 0.5)
                    costs[(r, c)] = float(cost)
                    continue

            if has_explicit:
                costs[(r, c)] = max(0.05, 1.0 - 0.9 * mu_exp)
            else:
                costs[(r, c)] = 1.0
        return costs

    @staticmethod
    def analyze_cut_set(
        start: tuple[int, int],
        goal: tuple[int, int],
        blocked_nodes: set[tuple[int, int]] | frozenset[tuple[int, int]] = frozenset(),
        grid_shape: tuple[int, int] = (64, 64),
        step_size: int = 1,
        movable_nodes: set[tuple[int, int]] | None = None,
        occupied_cells: set[tuple[int, int]] | None = None,
        transition_deltas: Sequence[tuple[int, int]] | None = None,
        passability_degrees: Mapping[tuple[int, int], float] | None = None,
        transition_kb: Any | None = None,
        grid: Any | None = None,
    ) -> CutSetResult:
        """Analyze whether start and goal are in disjoint components and locate the cut-set."""
        H, W = grid_shape
        sr, sc = int(round(start[0])), int(round(start[1]))
        gr, gc = int(round(goal[0])), int(round(goal[1]))
        effective_blocked = set(blocked_nodes)
        node_costs = TopologicalCutSetAnalyzer.compute_node_breach_costs(
            effective_blocked,
            passability_degrees=passability_degrees,
            transition_kb=transition_kb,
            grid=grid,
        )
        deltas = TopologicalCutSetAnalyzer._normalize_transition_deltas(
            step_size, transition_deltas
        )
        goal_tol = max(1.5, step_size * 0.9)

        c_start: set[tuple[int, int]] | None = None
        c_goal: set[tuple[int, int]] | None = None
        cut_set: set[tuple[int, int]] = set()
        node_to_approach: dict[tuple[int, int], tuple[int, int]] = {}

        if (
            _rust_sim is not None
            and H > 0
            and W > 0
            and 0 <= sr < H
            and 0 <= sc < W
            and 0 <= gr < H
            and 0 <= gc < W
            and not (transition_deltas is not None and not deltas)
        ):
            try:
                blocked_flat = [False] * (H * W)
                node_caps = [1.0] * (H * W) if node_costs else []
                for br, bc in effective_blocked:
                    if 0 <= br < H and 0 <= bc < W:
                        idx = br * W + bc
                        blocked_flat[idx] = True
                        if node_costs:
                            node_caps[idx] = float(node_costs.get((br, bc), 1.0))
                is_part, raw_start, raw_goal, raw_cuts = _rust_sim.analyze_weighted_cut_set(
                    H,
                    W,
                    sr,
                    sc,
                    gr,
                    gc,
                    blocked_flat,
                    node_caps,
                    deltas,
                    goal_tol,
                )
                c_start = {(int(r), int(c)) for r, c in raw_start}
                c_goal = {(int(r), int(c)) for r, c in raw_goal}
                if not is_part:
                    return CutSetResult(
                        is_partitioned=False,
                        start_component=c_start,
                        goal_component=c_goal,
                        cut_set=set(),
                        best_gate_cell=None,
                        approach_cell=None,
                    )
                for gate_r, gate_c, appr_r, appr_c, cap in raw_cuts:
                    pt = (int(gate_r), int(gate_c))
                    cut_set.add(pt)
                    node_to_approach[pt] = (int(appr_r), int(appr_c))
                    if node_costs and pt not in node_costs:
                        node_costs[pt] = float(cap)
            except Exception as exc:
                logger.debug("Rust analyze_weighted_cut_set fallback: %s", exc)
                c_start = None
                c_goal = None
                cut_set.clear()
                node_to_approach.clear()

        if c_start is None or c_goal is None:
            c_start = TopologicalCutSetAnalyzer.get_reachable_component(
                start,
                effective_blocked,
                grid_shape,
                step_size,
                transition_deltas=transition_deltas,
            )
            blocked_for_goal = set(effective_blocked)
            if goal in blocked_for_goal:
                blocked_for_goal.remove(goal)
            c_goal = TopologicalCutSetAnalyzer.get_reachable_component(
                goal,
                blocked_for_goal,
                grid_shape,
                step_size,
                transition_deltas=transition_deltas,
            )

            # If goal is in start component or within step tolerance, they are mutually reachable
            goal_reached = (goal in c_start) or any(
                math.hypot(r - goal[0], c - goal[1]) < goal_tol for r, c in c_start
            )
            if goal_reached:
                return CutSetResult(
                    is_partitioned=False,
                    start_component=c_start,
                    goal_component=c_goal,
                    cut_set=set(),
                    best_gate_cell=None,
                    approach_cell=None,
                )

            # Find blocked cells adjacent/coupled to c_start under active operators
            scan_deltas = (
                deltas
                if deltas
                else [(-step_size, 0), (step_size, 0), (0, -step_size), (0, step_size)]
            )
            rev_deltas = list(
                dict.fromkeys(
                    [
                        *((-dr, -dc) for dr, dc in scan_deltas),
                        *scan_deltas,
                        (-1, 0),
                        (1, 0),
                        (0, -1),
                        (0, 1),
                    ]
                )
            )

            for r, c in c_start:
                for dr, dc in scan_deltas:
                    nr, nc = r + dr, c + dc
                    if (nr, nc) in effective_blocked:
                        adj_to_goal = any((nr + gdr, nc + gdc) in c_goal for gdr, gdc in rev_deltas)
                        if adj_to_goal:
                            cut_set.add((nr, nc))
                            if (nr, nc) not in node_to_approach:
                                node_to_approach[(nr, nc)] = (r, c)

        if not cut_set:
            return CutSetResult(
                is_partitioned=True,
                start_component=c_start,
                goal_component=c_goal,
                cut_set=set(),
                best_gate_cell=None,
                approach_cell=None,
            )

        # Rank cut_set cells: prioritize adjacent to c_goal, movable nodes, low breach cost,
        # unoccupied gates, grid alignment, proximity
        def gate_score(
            b_cell: tuple[int, int],
        ) -> tuple[int, int, float, int, int, float]:
            br, bc = b_cell
            is_occ = (
                1
                if (
                    occupied_cells
                    and any(
                        math.hypot(br - oc[0], bc - oc[1]) < max(2.5, step_size * 0.8)
                        for oc in occupied_cells
                    )
                )
                else 0
            )
            is_movable = 0 if (movable_nodes and b_cell in movable_nodes) else 1
            breach_cost = round(float(node_costs.get(b_cell, 1.0)), 3)
            # Check if b_cell is adjacent to c_goal (direct separating bottleneck)
            adj_to_goal_comp = any(
                (br + dr, bc + dc) in c_goal
                for dr, dc in [
                    (-step_size, 0),
                    (step_size, 0),
                    (0, -step_size),
                    (0, step_size),
                    (-1, 0),
                    (1, 0),
                    (0, -1),
                    (0, 1),
                ]
            )
            is_aligned = 0 if (br % step_size == 0 and bc % step_size == 0) else 1
            dist_start = math.hypot(br - start[0], bc - start[1])
            dist_goal = math.hypot(br - goal[0], bc - goal[1])
            total_dist = dist_start + dist_goal
            return (
                0 if adj_to_goal_comp else 1,
                is_movable,
                breach_cost,
                is_occ,
                is_aligned,
                total_dist,
            )

        ranked_gates = []
        for b_cell in cut_set:
            if b_cell in node_to_approach:
                appr = node_to_approach[b_cell]
                score = gate_score(b_cell)
                ranked_gates.append((score, b_cell, appr))
        ranked_gates.sort(key=lambda x: x[0])

        best_gate = ranked_gates[0][1] if ranked_gates else None
        approach = ranked_gates[0][2] if ranked_gates else None
        all_gates = [(gate, appr) for _, gate, appr in ranked_gates]
        cut_costs = {pt: node_costs[pt] for pt in cut_set if pt in node_costs} if node_costs else {}

        return CutSetResult(
            is_partitioned=True,
            start_component=c_start,
            goal_component=c_goal,
            cut_set=cut_set,
            best_gate_cell=best_gate,
            approach_cell=approach,
            all_gates=all_gates,
            node_costs=cut_costs,
        )

    @staticmethod
    def compute_betti_invariants(
        grid_shape: tuple[int, int],
        traversable_cells: set[tuple[int, int]],
    ) -> BettiInvariants:
        """Compute 0-th and 1-st Betti numbers and detect cavities/bottlenecks in traversable space."""
        V = len(traversable_cells)
        if V == 0:
            return BettiInvariants(
                betti_0=0,
                betti_1=0,
                euler_characteristic=0,
                cavities=[],
                bottlenecks=set(),
            )

        H, W = int(grid_shape[0]), int(grid_shape[1])
        if (
            _rust_sim is not None
            and H > 0
            and W > 0
            and all(0 <= r < H and 0 <= c < W for r, c in traversable_cells)
        ):
            try:
                trav_flat = [False] * (H * W)
                for rr, cc in traversable_cells:
                    trav_flat[rr * W + cc] = True
                b0_r, b1_r, chi_r, cavs_r, bn_r = _rust_sim.compute_betti_invariants(
                    H, W, trav_flat
                )
                return BettiInvariants(
                    betti_0=int(b0_r),
                    betti_1=int(b1_r),
                    euler_characteristic=int(chi_r),
                    cavities=[{(int(r), int(c)) for r, c in cav} for cav in cavs_r],
                    bottlenecks={(int(r), int(c)) for r, c in bn_r},
                )
            except Exception as exc:
                logger.debug("Rust compute_betti_invariants fallback: %s", exc)

        # Build adjacency graph
        adj: dict[tuple[int, int], list[tuple[int, int]]] = {cell: [] for cell in traversable_cells}
        edge_count = 0
        deltas = [(0, 1), (1, 0)]  # Count each undirected edge once
        for r, c in traversable_cells:
            for dr, dc in deltas:
                nr, nc = r + dr, c + dc
                if (nr, nc) in traversable_cells:
                    adj[(r, c)].append((nr, nc))
                    adj[(nr, nc)].append((r, c))
                    edge_count += 1

        # 1. Connected components (b_0)
        visited: set[tuple[int, int]] = set()
        components: list[set[tuple[int, int]]] = []
        for cell in traversable_cells:
            if cell not in visited:
                comp: set[tuple[int, int]] = set()
                queue: deque[tuple[int, int]] = deque([cell])
                visited.add(cell)
                while queue:
                    curr = queue.popleft()
                    comp.add(curr)
                    for nbr in adj[curr]:
                        if nbr not in visited:
                            visited.add(nbr)
                            queue.append(nbr)
                components.append(comp)

        b_0 = len(components)
        chi = V - edge_count
        b_1 = max(0, edge_count - V + b_0)

        # 2. Articulation points / Bottlenecks (cells whose removal increases b_0)
        # Computed iteratively to avoid recursion depth limits on large grid manifolds
        bottlenecks: set[tuple[int, int]] = set()
        tin: dict[tuple[int, int], int] = {}
        low: dict[tuple[int, int], int] = {}
        timer = 0

        for comp in components:
            if not comp:
                continue
            root = next(iter(comp))
            timer += 1
            tin[root] = low[root] = timer
            # Stack stores: [node, parent, neighbor_iterator, children_count]
            stack: list[
                tuple[tuple[int, int], tuple[int, int] | None, Iterator[tuple[int, int]], int]
            ] = [(root, None, iter(adj[root]), 0)]

            while stack:
                u, p, it, children = stack[-1]
                try:
                    v = next(it)
                    if v == p:
                        continue
                    if v in tin:
                        low[u] = min(low[u], tin[v])
                    else:
                        timer += 1
                        tin[v] = low[v] = timer
                        stack.append((v, u, iter(adj[v]), 0))
                except StopIteration:
                    stack.pop()
                    if p is None:
                        if children > 1:
                            bottlenecks.add(u)
                    else:
                        pu, pp, pit, pchildren = stack[-1]
                        low[pu] = min(low[pu], low[u])
                        if low[u] >= tin[pu] and pp is not None:
                            bottlenecks.add(pu)
                        stack[-1] = (pu, pp, pit, pchildren + 1)

        # 3. Cavities (dead-end pockets / cul-de-sacs with degree <= 1)
        cavities: list[set[tuple[int, int]]] = []
        dead_ends = [cell for cell, nbrs in adj.items() if len(nbrs) <= 1]
        for de in dead_ends:
            cavity: set[tuple[int, int]] = set()
            curr = de
            prev: tuple[int, int] | None = None
            while curr not in bottlenecks and len(adj[curr]) <= 2:
                if curr in cavity:
                    break
                cavity.add(curr)
                next_cells = [n for n in adj[curr] if n != prev]
                if not next_cells:
                    break
                prev = curr
                curr = next_cells[0]
            if cavity and cavity not in cavities:
                cavities.append(cavity)

        return BettiInvariants(
            betti_0=b_0,
            betti_1=b_1,
            euler_characteristic=chi,
            cavities=cavities,
            bottlenecks=bottlenecks,
        )

    @staticmethod
    def compute_min_cut_max_flow(
        start: tuple[int, int],
        goal: tuple[int, int],
        grid_shape: tuple[int, int],
        blocked_nodes: set[tuple[int, int]] | frozenset[tuple[int, int]] = frozenset(),
        traversable_cells: set[tuple[int, int]] | None = None,
        passability_degrees: Mapping[tuple[int, int], float] | None = None,
        transition_kb: Any | None = None,
        grid: Any | None = None,
    ) -> MinCutMaxFlowResult:
        """Compute the weighted s-t min-cut and bottleneck partition via Dinic/Edmonds-Karp."""
        H, W = grid_shape
        sr, sc = int(round(start[0])), int(round(start[1]))
        gr, gc = int(round(goal[0])), int(round(goal[1]))
        effective_blocked = set(blocked_nodes)
        node_costs = TopologicalCutSetAnalyzer.compute_node_breach_costs(
            effective_blocked,
            passability_degrees=passability_degrees,
            transition_kb=transition_kb,
            grid=grid,
        )
        trav = (
            traversable_cells
            if traversable_cells is not None
            else {(r, c) for r in range(H) for c in range(W) if (r, c) not in effective_blocked}
        )
        INF_CAP = 1000.0

        if (
            _rust_sim is not None
            and H > 0
            and W > 0
            and 0 <= sr < H
            and 0 <= sc < W
            and 0 <= gr < H
            and 0 <= gc < W
        ):
            try:
                trav_flat = [False] * (H * W)
                blocked_flat = [False] * (H * W)
                node_caps = [1.0] * (H * W) if node_costs else []
                for rr, cc in trav:
                    if 0 <= rr < H and 0 <= cc < W:
                        trav_flat[rr * W + cc] = True
                for br, bc in effective_blocked:
                    if 0 <= br < H and 0 <= bc < W:
                        idx = br * W + bc
                        blocked_flat[idx] = True
                        if node_costs:
                            node_caps[idx] = float(node_costs.get((br, bc), 1.0))
                max_flow, raw_cut_edges, raw_src, raw_snk, raw_crit = (
                    _rust_sim.compute_weighted_min_cut(
                        H, W, sr, sc, gr, gc, trav_flat, blocked_flat, node_caps
                    )
                )
                rust_cut_edges = [
                    ((int(u[0]), int(u[1])), (int(v[0]), int(v[1]))) for u, v in raw_cut_edges
                ]
                min_cut_cap = 0.0
                for u, v in rust_cut_edges:
                    u_blk = u in effective_blocked
                    v_blk = v in effective_blocked
                    if u_blk or v_blk:
                        cu = float(node_costs.get(u, 1.0)) if u_blk else INF_CAP
                        cv = float(node_costs.get(v, 1.0)) if v_blk else INF_CAP
                        min_cut_cap += min(cu, cv)
                    else:
                        min_cut_cap += INF_CAP
                return MinCutMaxFlowResult(
                    max_flow=float(max_flow),
                    min_cut_capacity=float(min_cut_cap),
                    cut_edges=rust_cut_edges,
                    source_partition={(int(r), int(c)) for r, c in raw_src},
                    sink_partition={(int(r), int(c)) for r, c in raw_snk},
                    critical_cut_cells={(int(r), int(c)) for r, c in raw_crit},
                )
            except Exception as exc:
                logger.debug("Rust compute_weighted_min_cut fallback: %s", exc)

        all_nodes: set[tuple[int, int]] = set(trav) | set(effective_blocked)
        if start not in all_nodes or goal not in all_nodes:
            return MinCutMaxFlowResult(
                max_flow=0.0,
                min_cut_capacity=0.0,
                cut_edges=[],
                source_partition={start},
                sink_partition=all_nodes - {start},
                critical_cut_cells=set(),
            )

        # Build weighted capacity graph
        capacities: dict[tuple[int, int], dict[tuple[int, int], float]] = {u: {} for u in all_nodes}
        deltas = [(-1, 0), (1, 0), (0, -1), (0, 1)]

        for r, c in all_nodes:
            is_blocked_u = (r, c) in effective_blocked
            cap_u = float(node_costs.get((r, c), 1.0)) if is_blocked_u else INF_CAP
            for dr, dc in deltas:
                nr, nc = r + dr, c + dc
                if (nr, nc) in all_nodes:
                    is_blocked_v = (nr, nc) in effective_blocked
                    if is_blocked_u or is_blocked_v:
                        cap_v = float(node_costs.get((nr, nc), 1.0)) if is_blocked_v else INF_CAP
                        cap = min(cap_u, cap_v)
                    else:
                        cap = INF_CAP
                    capacities[(r, c)][(nr, nc)] = cap

        # Residual network copy
        residual: dict[tuple[int, int], dict[tuple[int, int], float]] = {
            u: dict(nbrs) for u, nbrs in capacities.items()
        }
        for u in all_nodes:
            for v in capacities[u]:
                if u not in residual[v]:
                    residual[v][u] = 0.0

        # Edmonds-Karp BFS augmenting path
        max_flow = 0.0
        while True:
            parent: dict[tuple[int, int], tuple[int, int]] = {}
            queue: deque[tuple[int, int]] = deque([start])
            while queue and goal not in parent:
                curr = queue.popleft()
                for nxt, res_cap in residual[curr].items():
                    if res_cap > 1e-6 and nxt not in parent and nxt != start:
                        parent[nxt] = curr
                        queue.append(nxt)

            if goal not in parent:
                break

            # Find bottleneck along path
            path_flow = float("inf")
            curr = goal
            while curr != start:
                p = parent[curr]
                path_flow = min(path_flow, residual[p][curr])
                curr = p

            # Augment flow
            curr = goal
            while curr != start:
                p = parent[curr]
                residual[p][curr] -= path_flow
                residual[curr][p] += path_flow
                curr = p

            max_flow += path_flow
            if max_flow > 10000.0:  # Direct path without barriers
                break

        # Compute S (reachable from start in residual) and T (sink partition)
        source_partition: set[tuple[int, int]] = set()
        queue_reach = deque([start])
        source_partition.add(start)
        while queue_reach:
            curr = queue_reach.popleft()
            for nxt, res_cap in residual[curr].items():
                if res_cap > 1e-6 and nxt not in source_partition:
                    source_partition.add(nxt)
                    queue_reach.append(nxt)

        sink_partition = all_nodes - source_partition
        cut_edges: list[tuple[tuple[int, int], tuple[int, int]]] = []
        min_cut_capacity = 0.0
        critical_cut_cells: set[tuple[int, int]] = set()

        for u in source_partition:
            for v, orig_cap in capacities[u].items():
                if v in sink_partition and orig_cap > 0:
                    cut_edges.append((u, v))
                    min_cut_capacity += orig_cap
                    if u in effective_blocked:
                        critical_cut_cells.add(u)
                    if v in effective_blocked:
                        critical_cut_cells.add(v)

        return MinCutMaxFlowResult(
            max_flow=max_flow,
            min_cut_capacity=min_cut_capacity,
            cut_edges=cut_edges,
            source_partition=source_partition,
            sink_partition=sink_partition,
            critical_cut_cells=critical_cut_cells,
        )

    @staticmethod
    def analyze_manifold_topology(
        start: tuple[int, int],
        goal: tuple[int, int],
        blocked_nodes: set[tuple[int, int]] | frozenset[tuple[int, int]] = frozenset(),
        grid_shape: tuple[int, int] = (64, 64),
        step_size: int = 1,
        movable_nodes: set[tuple[int, int]] | None = None,
        occupied_cells: set[tuple[int, int]] | None = None,
        passability_degrees: Mapping[tuple[int, int], float] | None = None,
        transition_kb: Any | None = None,
        grid: Any | None = None,
    ) -> ManifoldTopologyResult:
        """Perform comprehensive persistent homology and min-cut manifold analysis."""
        effective_blocked = set(blocked_nodes)
        cut_res = TopologicalCutSetAnalyzer.analyze_cut_set(
            start=start,
            goal=goal,
            blocked_nodes=effective_blocked,
            grid_shape=grid_shape,
            step_size=step_size,
            movable_nodes=movable_nodes,
            occupied_cells=occupied_cells,
            passability_degrees=passability_degrees,
            transition_kb=transition_kb,
            grid=grid,
        )
        H, W = grid_shape
        trav = {(r, c) for r in range(H) for c in range(W) if (r, c) not in effective_blocked}
        betti = TopologicalCutSetAnalyzer.compute_betti_invariants(grid_shape, trav)
        min_cut = None
        if cut_res.is_partitioned:
            min_cut = TopologicalCutSetAnalyzer.compute_min_cut_max_flow(
                start=start,
                goal=goal,
                grid_shape=grid_shape,
                blocked_nodes=effective_blocked,
                traversable_cells=trav,
                passability_degrees=passability_degrees,
                transition_kb=transition_kb,
                grid=grid,
            )
        return ManifoldTopologyResult(
            cut_set_result=cut_res,
            betti_invariants=betti,
            min_cut_result=min_cut,
        )
