from __future__ import annotations

"""Pure Spanning Tree and Reachability Reduction Algorithms (WP5)."""

from collections import deque
from collections.abc import Iterable
from typing import Any

try:
    from hbllm_hcir_graph import (
        compute_transitive_closure_pairs as _native_tc_pairs,  # type: ignore[import-not-found,no-redef]
    )
    from hbllm_hcir_graph import (
        compute_transitive_reduction_pairs as _native_tr_pairs,  # type: ignore[import-not-found,no-redef]
    )
    from hbllm_hcir_graph import (
        kruskal_mst_indices as _native_kruskal_mst_indices,  # type: ignore[import-not-found,no-redef]
    )
except ImportError:
    _native_tc_pairs = None  # type: ignore[assignment]
    _native_tr_pairs = None  # type: ignore[assignment]
    _native_kruskal_mst_indices = None  # type: ignore[assignment]


def minimum_spanning_tree(graph: Any, weight_attr: str = "weight") -> tuple[list[Any], float]:
    """Compute Minimum Spanning Tree using Kruskal's algorithm."""
    all_edges = (
        list(graph.all_edges()) if hasattr(graph, "all_edges") else list(graph.edges.values())
    )
    if _native_kruskal_mst_indices is not None:
        valid_edges: list[Any] = []
        edge_tuples: list[tuple[str, str, float]] = []
        for e in all_edges:
            sources = e.sources if hasattr(e, "sources") else e.get("sources", [])
            targets = e.targets if hasattr(e, "targets") else e.get("targets", [])
            if sources and targets:
                w = float(
                    getattr(
                        e,
                        weight_attr,
                        e.get(weight_attr, 1.0) if isinstance(e, dict) else 1.0,
                    )
                )
                valid_edges.append(e)
                edge_tuples.append((str(sources[0]), str(targets[0]), w))
        chosen_idx, total_w = _native_kruskal_mst_indices(edge_tuples)
        return [valid_edges[i] for i in chosen_idx], float(total_w)

    # Sort edges by weight
    sorted_edges = sorted(
        all_edges,
        key=lambda e: float(
            getattr(
                e,
                weight_attr,
                e.get(weight_attr, 1.0) if isinstance(e, dict) else 1.0,
            )
        ),
    )

    parent: dict[str, str] = {}

    def find(i: str) -> str:
        if parent.setdefault(i, i) == i:
            return i
        parent[i] = find(parent[i])
        return parent[i]

    def union(i: str, j: str) -> bool:
        root_i = find(i)
        root_j = find(j)
        if root_i != root_j:
            parent[root_i] = root_j
            return True
        return False

    mst_edges: list[Any] = []
    total_weight = 0.0

    for e in sorted_edges:
        sources = e.sources if hasattr(e, "sources") else e.get("sources", [])
        targets = e.targets if hasattr(e, "targets") else e.get("targets", [])
        if sources and targets:
            u, v = sources[0], targets[0]
            if union(u, v):
                mst_edges.append(e)
                w = float(
                    getattr(
                        e,
                        weight_attr,
                        e.get(weight_attr, 1.0) if isinstance(e, dict) else 1.0,
                    )
                )
                total_weight += w

    return mst_edges, total_weight


def compute_transitive_reduction_pairs(
    nodes: Iterable[str],
    edges: Iterable[tuple[str, str]],
    *,
    strict_dag: bool = False,
) -> set[tuple[str, str]]:
    """Compute minimal existing edge pairs preserving all non-reflexive reachability.

    Condenses strongly connected components into a DAG for exact acyclic reduction,
    and retains a minimal existing-edge strongly connected backbone within each cyclic
    SCC (or raises ValueError if ``strict_dag=True``). Self-loops are excluded.
    """
    node_list = list(nodes)
    edge_list = list(edges)
    if _native_tr_pairs is not None:
        return {(u, v) for u, v in _native_tr_pairs(node_list, edge_list, strict_dag)}
    node_set = set(node_list)
    clean_edges: set[tuple[str, str]] = set()
    for u, v in edge_list:
        node_set.add(u)
        node_set.add(v)
        if u == v:
            if strict_dag:
                raise ValueError(f"Self-loop edge ({u!r}, {u!r}) violates DAG precondition")
            continue
        clean_edges.add((u, v))

    if not clean_edges:
        return set()

    all_nodes = sorted(node_set)
    adj: dict[str, list[str]] = {n: [] for n in all_nodes}
    rev_adj: dict[str, list[str]] = {n: [] for n in all_nodes}
    for u, v in sorted(clean_edges):
        adj[u].append(v)
        rev_adj[v].append(u)

    # Tarjan SCC decomposition (iterative to avoid recursion depth limits)
    index_counter = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    on_stack: set[str] = set()
    tarjan_stack: list[str] = []
    sccs: list[list[str]] = []

    for start in all_nodes:
        if start in indices:
            continue
        call_stack: list[tuple[str, int]] = [(start, 0)]
        indices[start] = lowlink[start] = index_counter
        index_counter += 1
        tarjan_stack.append(start)
        on_stack.add(start)

        while call_stack:
            v, nbr_i = call_stack[-1]
            nbrs = adj[v]
            if nbr_i < len(nbrs):
                call_stack[-1] = (v, nbr_i + 1)
                w = nbrs[nbr_i]
                if w not in indices:
                    indices[w] = lowlink[w] = index_counter
                    index_counter += 1
                    tarjan_stack.append(w)
                    on_stack.add(w)
                    call_stack.append((w, 0))
                elif w in on_stack:
                    lowlink[v] = min(lowlink[v], indices[w])
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    lowlink[parent] = min(lowlink[parent], lowlink[v])
                if lowlink[v] == indices[v]:
                    comp: list[str] = []
                    while True:
                        node_w = tarjan_stack.pop()
                        on_stack.remove(node_w)
                        comp.append(node_w)
                        if node_w == v:
                            break
                    sccs.append(comp)

    scc_id: dict[str, int] = {}
    for cid, comp in enumerate(sccs):
        if strict_dag and len(comp) > 1:
            raise ValueError(
                "Graph contains a cycle; transitive_reduction requires a DAG when strict_dag=True"
            )
        for n in comp:
            scc_id[n] = cid

    # 1. Exact transitive reduction over the condensed SCC DAG
    dag_edges: dict[tuple[int, int], tuple[str, str]] = {}
    dag_adj: dict[int, set[int]] = {cid: set() for cid in range(len(sccs))}
    for u, v in sorted(clean_edges):
        cu, cv = scc_id[u], scc_id[v]
        if cu != cv:
            dag_adj[cu].add(cv)
            if (cu, cv) not in dag_edges:
                dag_edges[(cu, cv)] = (u, v)

    dag_reach: dict[int, set[int]] = {}
    for cu in range(len(sccs)):
        seen_c: set[int] = set()
        stk = list(dag_adj[cu])
        while stk:
            cur_c = stk.pop()
            if cur_c not in seen_c:
                seen_c.add(cur_c)
                stk.extend(dag_adj[cur_c])
        dag_reach[cu] = seen_c

    reduced_edges: set[tuple[str, str]] = set()
    for (cu, cv), rep_edge in dag_edges.items():
        if not any(cv in dag_reach[cw] for cw in dag_adj[cu] if cw != cv):
            reduced_edges.add(rep_edge)

    # 2. Minimal existing-edge strongly-connected backbone per cyclic SCC
    for comp in sccs:
        if len(comp) <= 1:
            continue
        comp_set = set(comp)
        root = min(comp)
        kept: list[tuple[str, str]] = []
        kept_set: set[tuple[str, str]] = set()

        # Forward BFS spanning tree from root within SCC
        fwd_seen = {root}
        q_fwd = deque([root])
        while q_fwd:
            u = q_fwd.popleft()
            for v in adj[u]:
                if v in comp_set and v not in fwd_seen:
                    fwd_seen.add(v)
                    q_fwd.append(v)
                    edge_uv = (u, v)
                    if edge_uv not in kept_set:
                        kept_set.add(edge_uv)
                        kept.append(edge_uv)

        # Reverse BFS spanning tree into root within SCC
        rev_seen = {root}
        q_rev = deque([root])
        while q_rev:
            v = q_rev.popleft()
            for u in rev_adj[v]:
                if u in comp_set and u not in rev_seen:
                    rev_seen.add(u)
                    q_rev.append(u)
                    edge_uv = (u, v)
                    if edge_uv not in kept_set:
                        kept_set.add(edge_uv)
                        kept.append(edge_uv)

        # Deterministically prune any redundant intra-SCC edge that preserves SCC reachability
        for edge_uv in list(sorted(kept)):
            u_e, v_e = edge_uv
            kept_set.remove(edge_uv)
            q_chk = deque([u_e])
            seen_chk = {u_e}
            reachable = False
            while q_chk:
                cur_n = q_chk.popleft()
                if cur_n == v_e:
                    reachable = True
                    break
                for a, b in kept_set:
                    if a == cur_n and b not in seen_chk:
                        seen_chk.add(b)
                        q_chk.append(b)
            if not reachable:
                kept_set.add(edge_uv)

        reduced_edges.update(kept_set)

    return reduced_edges


def transitive_reduction(graph: Any, *, strict_dag: bool = False) -> set[tuple[str, str]]:
    """Compute minimal direct edge set preserving reachability (exact on DAGs and cyclic SCCs)."""
    all_nodes: list[str] = []
    if hasattr(graph, "all_nodes"):
        all_nodes = [n.id if hasattr(n, "id") else str(n) for n in graph.all_nodes()]
    elif hasattr(graph, "all_node_ids"):
        all_nodes = list(graph.all_node_ids())
    else:
        all_nodes = list(graph.nodes.keys())

    all_edges = (
        list(graph.all_edges()) if hasattr(graph, "all_edges") else list(graph.edges.values())
    )
    edge_pairs: list[tuple[str, str]] = []
    for e in all_edges:
        sources = e.sources if hasattr(e, "sources") else e.get("sources", [])
        targets = e.targets if hasattr(e, "targets") else e.get("targets", [])
        for u in sources:
            for v in targets:
                edge_pairs.append((u, v))

    return compute_transitive_reduction_pairs(all_nodes, edge_pairs, strict_dag=strict_dag)


def transitive_closure(graph: Any) -> set[tuple[str, str]]:
    """Compute transitive closure reachability pairs (u, v)."""
    all_nodes: list[str] = []
    if hasattr(graph, "all_nodes"):
        all_nodes = [n.id if hasattr(n, "id") else str(n) for n in graph.all_nodes()]
    elif hasattr(graph, "all_node_ids"):
        all_nodes = list(graph.all_node_ids())
    else:
        all_nodes = list(graph.nodes.keys())

    if _native_tc_pairs is not None:
        all_edges = (
            list(graph.all_edges()) if hasattr(graph, "all_edges") else list(graph.edges.values())
        )
        edge_pairs: list[tuple[str, str]] = []
        for e in all_edges:
            sources = e.sources if hasattr(e, "sources") else e.get("sources", [])
            targets = e.targets if hasattr(e, "targets") else e.get("targets", [])
            for u in sources:
                for v in targets:
                    edge_pairs.append((str(u), str(v)))
        return {(u, v) for u, v in _native_tc_pairs(all_nodes, edge_pairs)}

    adj: dict[str, set[str]] = {n: set() for n in all_nodes}
    all_edges = (
        list(graph.all_edges()) if hasattr(graph, "all_edges") else list(graph.edges.values())
    )
    for e in all_edges:
        sources = e.sources if hasattr(e, "sources") else e.get("sources", [])
        targets = e.targets if hasattr(e, "targets") else e.get("targets", [])
        for u in sources:
            for v in targets:
                adj.setdefault(u, set()).add(v)

    closure: set[tuple[str, str]] = set()
    for u in all_nodes:
        seen: set[str] = set()
        stack = list(adj.get(u, set()))
        while stack:
            curr = stack.pop()
            if curr not in seen:
                seen.add(curr)
                closure.add((u, curr))
                stack.extend(adj.get(curr, set()))

    return closure


def minimum_spanning_tree_subgraph(graph: Any, weight_attr: str = "weight") -> tuple[Any, float]:
    """Compute the MST and return it as a new ``CognitiveGraph`` plus total weight."""
    import copy

    from hbllm.hcir.graph import CognitiveGraph

    mst_edges, total_weight = minimum_spanning_tree(graph, weight_attr=weight_attr)
    mst_graph = CognitiveGraph(enable_native_substrate=False)
    for node in graph.all_nodes():
        mst_graph.add_node(copy.deepcopy(node))
    for edge in mst_edges:
        mst_graph.add_edge(copy.deepcopy(edge))
    return mst_graph, total_weight


def transitive_reduction_subgraph(graph: Any) -> Any:
    """Compute the transitive reduction and return it as a new ``CognitiveGraph``."""
    import copy

    from hbllm.hcir.graph import CognitiveGraph

    surviving = transitive_reduction(graph)
    reduced_graph = CognitiveGraph(enable_native_substrate=False)
    for node in graph.all_nodes():
        reduced_graph.add_node(copy.deepcopy(node))
    for edge in graph.all_edges():
        keep = False
        for s in edge.sources:
            for t in edge.targets:
                if (s, t) in surviving:
                    keep = True
                    break
            if keep:
                break
        if keep:
            reduced_graph.add_edge(copy.deepcopy(edge))
    return reduced_graph
