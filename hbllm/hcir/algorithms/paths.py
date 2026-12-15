from __future__ import annotations

"""Pure Path Traversal and Distance Algorithms (WP5)."""

import heapq
import math
from collections import defaultdict, deque
from typing import Any

from hbllm.hcir.algorithms.protocol import native_of


def bfs_path(graph: Any, start: str, end: str, max_depth: int = 10) -> list[str]:
    """Find the shortest unweighted path using Breadth-First Search."""
    if start == end:
        return [start]
    queue = deque([(start, [start], 0)])
    visited = {start}

    while queue:
        curr, path, depth = queue.popleft()
        if depth >= max_depth:
            continue
        neighbors = (
            graph.neighbors(curr)
            if hasattr(graph, "neighbors")
            else (graph.neighbors(curr) if hasattr(graph, "neighbors") else [])
        )
        for nbr in neighbors:
            if nbr == end:
                return path + [nbr]
            if nbr not in visited:
                visited.add(nbr)
                queue.append((nbr, path + [nbr], depth + 1))
    return []


def _extract_edge_weight(edge: Any, weight_attr: str) -> float:
    """Extract and validate a finite non-negative edge weight."""
    raw: Any
    if isinstance(edge, dict):
        raw = edge.get(weight_attr, 1.0)
    else:
        raw = getattr(edge, weight_attr, None)
        if raw is None and hasattr(edge, "properties") and isinstance(edge.properties, dict):
            raw = edge.properties.get(weight_attr, 1.0)
        elif raw is None:
            raw = 1.0
    if raw is None:
        raw = 1.0
    if isinstance(raw, bool):
        raise ValueError(f"Edge weight '{weight_attr}' must be numeric, got bool")
    w = float(raw)
    if not math.isfinite(w) or w < 0.0:
        raise ValueError(
            f"Edge weight '{weight_attr}' must be finite and non-negative, got {raw!r}"
        )
    return w


def dijkstra(
    graph: Any,
    start: str,
    end: str | None = None,
    weight_attr: str = "weight",
) -> tuple[dict[str, float], dict[str, str]]:
    """Compute single-source shortest paths using Dijkstra's algorithm."""
    dist: dict[str, float] = {start: 0.0}
    prev: dict[str, str] = {}
    pq: list[tuple[float, str]] = [(0.0, start)]
    visited: set[str] = set()

    while pq:
        d, u = heapq.heappop(pq)
        if u in visited:
            continue
        visited.add(u)
        if end is not None and u == end:
            break

        edges = graph.edges_from(u) if hasattr(graph, "edges_from") else []
        for e in edges:
            targets = e.targets if hasattr(e, "targets") else e.get("targets", [])
            w = _extract_edge_weight(e, weight_attr)
            for v in targets:
                if v in visited:
                    continue
                new_d = d + w
                if new_d < dist.get(v, float("inf")):
                    dist[v] = new_d
                    prev[v] = u
                    heapq.heappush(pq, (new_d, v))
    return dist, prev


def all_pairs_shortest_paths(
    graph: Any, weight_attr: str = "weight"
) -> tuple[dict[tuple[str, str], float], dict[tuple[str, str], list[str]]]:
    """Compute all-pairs shortest paths using repeated Dijkstra or Floyd-Warshall."""
    native = native_of(graph)
    if native is not None:
        return native.all_pairs_shortest_paths(weight_attribute=weight_attr)
    all_nodes: list[str] = []
    if hasattr(graph, "all_nodes"):
        all_nodes = [n.id if hasattr(n, "id") else str(n) for n in graph.all_nodes()]
    elif hasattr(graph, "all_node_ids"):
        all_nodes = list(graph.all_node_ids())
    else:
        all_nodes = list(graph.nodes.keys())

    distances: dict[tuple[str, str], float] = {}
    paths: dict[tuple[str, str], list[str]] = {}
    for u in all_nodes:
        dist_u, prev = dijkstra(graph, u, weight_attr=weight_attr)
        for v in all_nodes:
            if u == v:
                distances[(u, v)] = 0.0
                paths[(u, v)] = [u]
            elif v in dist_u:
                distances[(u, v)] = dist_u[v]
                curr: str | None = v
                p: list[str] = []
                visited: set[str] = set()
                while curr is not None and curr != u and curr not in visited:
                    visited.add(curr)
                    p.append(curr)
                    curr = prev.get(curr)
                if curr == u:
                    p.append(u)
                    p.reverse()
                    paths[(u, v)] = p
                else:
                    paths[(u, v)] = []
            else:
                distances[(u, v)] = float("inf")
                paths[(u, v)] = []
    return distances, paths


def graph_radius_and_diameter(graph: Any, weight_attr: str = "weight") -> tuple[float, float]:
    """Compute the radius and diameter of the graph based on node eccentricities.

    Eccentricity e(u) = max_{v != u, reachable} dist(u, v).
    Radius R = min_u e(u), Diameter D = max_u e(u).
    """
    native = native_of(graph)
    if native is not None:
        return native.graph_radius_and_diameter()
    apsp, _ = all_pairs_shortest_paths(graph, weight_attr=weight_attr)
    all_nodes = set()
    for u, v in apsp.keys():
        all_nodes.add(u)
        all_nodes.add(v)

    if len(all_nodes) <= 1:
        return 0.0, 0.0

    eccentricities: list[float] = []
    for u in all_nodes:
        dists = [d for (src, tgt), d in apsp.items() if src == u and tgt != u and d < float("inf")]
        if dists:
            eccentricities.append(max(dists))

    if not eccentricities:
        return 0.0, 0.0

    return min(eccentricities), max(eccentricities)


def topological_sort(graph: Any) -> list[str]:
    """Compute topological ordering of DAG nodes using Kahn's algorithm."""
    native = native_of(graph)
    if native is not None:
        return native.topological_sort()
    if hasattr(graph, "all_nodes"):
        all_ids = set(n.id if hasattr(n, "id") else str(n) for n in graph.all_nodes())
    elif hasattr(graph, "_nodes"):
        all_ids = set(graph.nodes.keys())
    else:
        all_ids = set(getattr(graph, "nodes", set()))

    if not all_ids:
        return []

    sorted_ids = sorted(all_ids)
    in_degree: dict[str, int] = {nid: 0 for nid in sorted_ids}
    adj: dict[str, list[str]] = {nid: [] for nid in sorted_ids}

    all_edges = (
        list(graph.all_edges()) if hasattr(graph, "all_edges") else list(graph.edges.values())
    )

    for edge in all_edges:
        sources = edge.sources if hasattr(edge, "sources") else edge.get("sources", [])
        targets = edge.targets if hasattr(edge, "targets") else edge.get("targets", [])
        for s in sources:
            if s in all_ids:
                for t in targets:
                    if t in all_ids:
                        adj[s].append(t)
                        in_degree[t] += 1

    queue: deque[str] = deque([nid for nid in sorted_ids if in_degree[nid] == 0])
    order: list[str] = []

    while queue:
        curr = queue.popleft()
        order.append(curr)
        for neighbor in sorted(adj[curr]):
            in_degree[neighbor] -= 1
            if in_degree[neighbor] == 0:
                queue.append(neighbor)

    return order


def find_eulerian_path_or_circuit(
    graph: Any,
) -> tuple[bool, list[tuple[str, str]]]:
    """Find an Eulerian path or circuit traversing every directed edge exactly once (Hierholzer).

    Returns:
        Tuple of (is_eulerian, edge_sequence).
    """
    native = native_of(graph)
    if native is not None:
        return native.find_eulerian_path_or_circuit()
    from collections import defaultdict

    if hasattr(graph, "all_nodes"):
        all_nodes = sorted([n.id if hasattr(n, "id") else str(n) for n in graph.all_nodes()])
    elif hasattr(graph, "_nodes"):
        all_nodes = sorted(list(graph.nodes.keys()))
    else:
        all_nodes = sorted(list(getattr(graph, "nodes", [])))

    if not all_nodes:
        return True, []

    all_directed_edges: list[tuple[str, str]] = []
    in_deg: dict[str, int] = defaultdict(int)
    out_deg: dict[str, int] = defaultdict(int)

    all_edges = (
        list(graph.all_edges()) if hasattr(graph, "all_edges") else list(graph.edges.values())
    )

    for edge in all_edges:
        sources = edge.sources if hasattr(edge, "sources") else edge.get("sources", [])
        targets = edge.targets if hasattr(edge, "targets") else edge.get("targets", [])
        for s in sources:
            if s in all_nodes:
                for t in targets:
                    if t in all_nodes:
                        all_directed_edges.append((s, t))
                        out_deg[s] += 1
                        in_deg[t] += 1

    if not all_directed_edges:
        return True, []

    start_candidates: list[str] = []
    end_candidates: list[str] = []
    unbalanced: list[str] = []

    active_nodes = sorted(
        list({u for u, v in all_directed_edges} | {v for u, v in all_directed_edges})
    )

    for v in active_nodes:
        diff = out_deg[v] - in_deg[v]
        if diff == 1:
            start_candidates.append(v)
        elif diff == -1:
            end_candidates.append(v)
        elif diff != 0:
            unbalanced.append(v)

    if unbalanced:
        return False, []

    if len(start_candidates) == 0 and len(end_candidates) == 0:
        start_node = min(active_nodes, key=lambda n: (out_deg[n] == 0, n))
    elif len(start_candidates) == 1 and len(end_candidates) == 1:
        start_node = start_candidates[0]
    else:
        return False, []

    adj: dict[str, list[str]] = defaultdict(list)
    for u, v in sorted(all_directed_edges, reverse=True):
        adj[u].append(v)

    curr_path: list[str] = [start_node]
    circuit: list[str] = []

    while curr_path:
        curr = curr_path[-1]
        if adj[curr]:
            nxt = adj[curr].pop()
            curr_path.append(nxt)
        else:
            circuit.append(curr_path.pop())

    circuit.reverse()
    path_edges = [(circuit[i], circuit[i + 1]) for i in range(len(circuit) - 1)]

    if len(path_edges) != len(all_directed_edges):
        return False, []

    return True, path_edges


def _solve_directed_chinese_postman(
    directed_edges: list[tuple[str, str, float]],
) -> tuple[float, list[tuple[str, str]]]:
    """Solve directed Chinese Postman Problem with strong-connectivity and min-cost flow balancing."""
    if not directed_edges:
        return 0.0, []

    in_deg: dict[str, int] = defaultdict(int)
    out_deg: dict[str, int] = defaultdict(int)
    min_edge_cost: dict[tuple[str, str], float] = {}
    fwd_adj: dict[str, set[str]] = defaultdict(set)
    rev_adj: dict[str, set[str]] = defaultdict(set)
    base_cost = 0.0

    for u, v, w in directed_edges:
        if isinstance(w, bool) or not math.isfinite(w) or w < 0.0:
            raise ValueError(f"CPP edge weights must be finite and non-negative, got {w!r}")
        base_cost += w
        out_deg[u] += 1
        in_deg[v] += 1
        fwd_adj[u].add(v)
        rev_adj[v].add(u)
        if (u, v) not in min_edge_cost or w < min_edge_cost[(u, v)]:
            min_edge_cost[(u, v)] = w

    active_nodes = sorted({u for u, _, _ in directed_edges} | {v for _, v, _ in directed_edges})
    root = active_nodes[0]

    def _bfs(start: str, adj_map: dict[str, set[str]]) -> set[str]:
        seen = {start}
        q = deque([start])
        while q:
            cur = q.popleft()
            for nxt in adj_map.get(cur, ()):
                if nxt not in seen:
                    seen.add(nxt)
                    q.append(nxt)
        return seen

    # A closed covering walk exists iff the subgraph induced by active edges is strongly connected
    if len(_bfs(root, fwd_adj)) != len(active_nodes) or len(_bfs(root, rev_adj)) != len(
        active_nodes
    ):
        return float("inf"), []

    deficit = {v: in_deg[v] - out_deg[v] for v in active_nodes}
    demand = [v for v in active_nodes if deficit[v] > 0]
    supply = [v for v in active_nodes if deficit[v] < 0]

    augmented_edges: list[tuple[str, str]] = [(u, v) for u, v, _ in directed_edges]
    added_cost = 0.0

    if demand or supply:
        sp_adj: dict[str, list[tuple[str, float]]] = defaultdict(list)
        for (u, v), cost_uv in sorted(min_edge_cost.items()):
            sp_adj[u].append((v, cost_uv))

        pair_paths: dict[tuple[str, str], tuple[float, list[tuple[str, str]]]] = {}
        for d in demand:
            d_dist: dict[str, float] = {d: 0.0}
            d_prev: dict[str, str] = {}
            pq: list[tuple[float, str]] = [(0.0, d)]
            seen_d: set[str] = set()
            while pq:
                cur_d, u = heapq.heappop(pq)
                if u in seen_d:
                    continue
                seen_d.add(u)
                for nxt, w in sp_adj.get(u, ()):
                    if nxt in seen_d:
                        continue
                    cand = cur_d + w
                    if cand < d_dist.get(nxt, float("inf")):
                        d_dist[nxt] = cand
                        d_prev[nxt] = u
                        heapq.heappush(pq, (cand, nxt))
            for s in supply:
                if s not in d_dist:
                    return float("inf"), []
                path_edges: list[tuple[str, str]] = []
                cur = s
                while cur != d:
                    p = d_prev[cur]
                    path_edges.append((p, cur))
                    cur = p
                path_edges.reverse()
                pair_paths[(d, s)] = (d_dist[s], path_edges)

        # Solve min-cost flow on bipartite network (SRC -> demand -> supply -> SNK) via SPFA
        n_d = len(demand)
        n_s = len(supply)
        src_idx = 0
        snk_idx = 1 + n_d + n_s
        n_flow_nodes = snk_idx + 1
        # Residual graph: list of [to, cap, cost, rev_idx, flow_sent]
        flow_adj: list[list[list[Any]]] = [[] for _ in range(n_flow_nodes)]

        def _add_flow_edge(u: int, v: int, cap: int, cost: float) -> None:
            flow_adj[u].append([v, cap, cost, len(flow_adj[v]), 0])
            flow_adj[v].append([u, 0, -cost, len(flow_adj[u]) - 1, 0])

        total_required = sum(deficit[d] for d in demand)
        for i, d in enumerate(demand):
            _add_flow_edge(src_idx, 1 + i, deficit[d], 0.0)
        bipartite_edge_refs: list[tuple[str, str, list[Any]]] = []
        for i, d in enumerate(demand):
            for j, s in enumerate(supply):
                sp_cost, _ = pair_paths[(d, s)]
                edge_ref = [
                    1 + n_d + j,
                    min(deficit[d], -deficit[s]),
                    sp_cost,
                    len(flow_adj[1 + n_d + j]),
                    0,
                ]
                flow_adj[1 + i].append(edge_ref)
                flow_adj[1 + n_d + j].append([1 + i, 0, -sp_cost, len(flow_adj[1 + i]) - 1, 0])
                bipartite_edge_refs.append((d, s, edge_ref))
        for j, s in enumerate(supply):
            _add_flow_edge(1 + n_d + j, snk_idx, -deficit[s], 0.0)

        sent = 0
        inf = float("inf")
        while sent < total_required:
            dist_f = [inf] * n_flow_nodes
            par_v = [-1] * n_flow_nodes
            par_e = [-1] * n_flow_nodes
            in_q = [False] * n_flow_nodes
            dist_f[src_idx] = 0.0
            q_spfa: deque[int] = deque([src_idx])
            in_q[src_idx] = True
            while q_spfa:
                u_f = q_spfa.popleft()
                in_q[u_f] = False
                for e_idx, edge_rec in enumerate(flow_adj[u_f]):
                    v_f, cap, cost_f, _, _ = edge_rec
                    if cap > 0 and dist_f[u_f] + cost_f < dist_f[v_f] - 1e-12:
                        dist_f[v_f] = dist_f[u_f] + cost_f
                        par_v[v_f] = u_f
                        par_e[v_f] = e_idx
                        if not in_q[v_f]:
                            q_spfa.append(v_f)
                            in_q[v_f] = True
            if dist_f[snk_idx] == inf:
                return float("inf"), []
            aug = total_required - sent
            cur_v = snk_idx
            while cur_v != src_idx:
                p_v = par_v[cur_v]
                aug = min(aug, int(flow_adj[p_v][par_e[cur_v]][1]))
                cur_v = p_v
            cur_v = snk_idx
            while cur_v != src_idx:
                p_v = par_v[cur_v]
                e_rec = flow_adj[p_v][par_e[cur_v]]
                rev_i = int(e_rec[3])
                e_rec[1] -= aug
                e_rec[4] += aug
                flow_adj[cur_v][rev_i][1] += aug
                flow_adj[cur_v][rev_i][4] -= aug
                cur_v = p_v
            sent += aug

        for d, s, edge_rec in bipartite_edge_refs:
            units = int(edge_rec[4])
            if units > 0:
                sp_cost, path_edges = pair_paths[(d, s)]
                for _ in range(units):
                    augmented_edges.extend(path_edges)
                    added_cost += sp_cost

    adj_aug: dict[str, list[str]] = defaultdict(list)
    for u, v in sorted(augmented_edges, reverse=True):
        adj_aug[u].append(v)

    curr_path = [active_nodes[0]]
    circuit: list[str] = []
    while curr_path:
        curr = curr_path[-1]
        if adj_aug[curr]:
            curr_path.append(adj_aug[curr].pop())
        else:
            circuit.append(curr_path.pop())
    circuit.reverse()
    tour = [(circuit[i], circuit[i + 1]) for i in range(len(circuit) - 1)]

    # Validate continuity, closure, and full coverage of all edges
    if len(tour) != len(augmented_edges) or not tour or tour[0][0] != tour[-1][1]:
        return float("inf"), []
    for idx in range(len(tour) - 1):
        if tour[idx][1] != tour[idx + 1][0]:
            return float("inf"), []

    return float(base_cost + added_cost), tour


def chinese_postman_tour(
    graph: Any,
    weight_attr: str = "weight",
) -> tuple[float, list[tuple[str, str]]]:
    """Compute minimum-weight edge-covering tour traversing every edge at least once (CPP).

    Returns:
        Tuple of (total_tour_weight, tour_edge_sequence).
    """
    native = native_of(graph)
    if native is not None:
        return native.chinese_postman_tour(weight_attribute=weight_attr)

    if hasattr(graph, "all_nodes"):
        node_set = {n.id if hasattr(n, "id") else str(n) for n in graph.all_nodes()}
    elif hasattr(graph, "_nodes"):
        node_set = set(graph.nodes.keys())
    else:
        node_set = set(getattr(graph, "nodes", []))

    if not node_set:
        return 0.0, []

    all_edges = (
        list(graph.all_edges()) if hasattr(graph, "all_edges") else list(graph.edges.values())
    )

    directed_edges: list[tuple[str, str, float]] = []
    for edge in all_edges:
        w = _extract_edge_weight(edge, weight_attr)
        sources = edge.sources if hasattr(edge, "sources") else edge.get("sources", [])
        targets = edge.targets if hasattr(edge, "targets") else edge.get("targets", [])
        for s in sources:
            if s in node_set:
                for t in targets:
                    if t in node_set:
                        directed_edges.append((s, t, w))

    return _solve_directed_chinese_postman(directed_edges)
