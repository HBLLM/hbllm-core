//! Wave 2 parity tests for `hbllm/hcir/algorithms/*.py` and `hbllm/hcir/graph.py`.

use std::collections::{BTreeSet, HashMap};

use hbllm_hcir_graph::{
    all_pairs_shortest_paths, articulation_points_and_bridges, betweenness_centrality,
    bfs_shortest_path, closeness_centrality, compute_transitive_closure_pairs,
    compute_transitive_reduction_pairs, condense_scc_metagraph, connected_components_graph,
    dijkstra_shortest_paths, edmonds_karp_max_flow, feedback_arc_set, feedback_vertex_set,
    find_eulerian_path_or_circuit, fundamental_cycle_basis, graph_radius_and_diameter,
    greedy_edge_coloring, is_biconnected, kruskal_mst_indices, max_flow_min_cut,
    maximum_independent_set, min_st_cut, minimum_dominating_set, minimum_vertex_cover,
    strongly_connected_components, topological_sort_kahn, FastEdge, FastNode, GraphState,
};

fn s(x: &str) -> String {
    x.to_string()
}

#[test]
fn w2_paths_flow_cut_mst_connectivity_and_centrality_parity() {
    let nodes = vec![s("A"), s("B"), s("C"), s("D")];
    let weighted = vec![
        (s("A"), s("B"), 1.0),
        (s("A"), s("C"), 2.0),
        (s("B"), s("C"), 1.0),
        (s("B"), s("D"), 3.0),
        (s("C"), s("D"), 1.0),
    ];
    let unweighted: Vec<(String, String)> = weighted
        .iter()
        .map(|(u, v, _)| (u.clone(), v.clone()))
        .collect();

    // BFS & Dijkstra (matches test_algorithms.py::test_mock_graphview_protocol).
    let path = bfs_shortest_path(&unweighted, "A", "D", 10);
    assert!(path == vec!["A", "B", "D"] || path == vec!["A", "C", "D"]);

    let (dist, _) = dijkstra_shortest_paths(&weighted, "A", Some("D")).unwrap();
    assert!((dist["D"] - 3.0).abs() < 1e-12); // A->B->C->D = 3.0
    assert!(dijkstra_shortest_paths(&[(s("A"), s("B"), -1.0)], "A", None).is_err());

    let (apsp, paths) = all_pairs_shortest_paths(&nodes, &weighted).unwrap();
    assert!((apsp[&(s("A"), s("D"))] - 3.0).abs() < 1e-12);
    let ad = &paths[&(s("A"), s("D"))];
    assert!(
        ad == &vec!["A", "B", "C", "D"] || ad == &vec!["A", "C", "D"],
        "unexpected shortest path: {ad:?}"
    );

    let (rad, diam) = graph_radius_and_diameter(&nodes, &weighted).unwrap();
    assert!(rad <= diam && diam >= 3.0 - 1e-12);

    // Connected components & Max-flow/Min-cut.
    let comps = connected_components_graph(&nodes, &unweighted);
    assert_eq!(comps.len(), 1);
    let (max_f, _) = edmonds_karp_max_flow(&weighted, "A", "D").unwrap();
    let (s_cut, t_cut, cut_w) = min_st_cut(&weighted, "A", "D").unwrap();
    assert!(s_cut.contains("A") && t_cut.contains("D"));
    assert!((cut_w - max_f).abs() < 1e-12 && max_f > 0.0);
    let (mf2, cut_edges, _, _) = max_flow_min_cut(&weighted, "A", "D").unwrap();
    assert!((mf2 - max_f).abs() < 1e-12 && !cut_edges.is_empty());

    // MST, Transitive Reduction/Closure, Centrality (matches test_algorithms_on_cognitive_graph).
    let cg_w = vec![
        (s("A"), s("B"), 1.0),
        (s("B"), s("C"), 1.0),
        (s("C"), s("D"), 1.0),
        (s("A"), s("C"), 5.0),
    ];
    let cg_u: Vec<(String, String)> = cg_w
        .iter()
        .map(|(u, v, _)| (u.clone(), v.clone()))
        .collect();
    let (mst_idx, mst_w) = kruskal_mst_indices(&cg_w).unwrap();
    assert_eq!(mst_idx.len(), 3);
    assert!((mst_w - 3.0).abs() < 1e-12);

    let red = compute_transitive_reduction_pairs(&nodes, &cg_u, true).unwrap();
    assert!(!red.contains(&(s("A"), s("C"))));
    let clo = compute_transitive_closure_pairs(&nodes, &cg_u);
    assert!(clo.contains(&(s("A"), s("D"))));

    let bc = betweenness_centrality(&nodes, &cg_u, false, false);
    // In unweighted cg_u (A-B, B-C, C-D, A-C), C sits on A-D and B-D; B lies on zero shortest paths.
    assert!(bc["C"] > 0.0 && bc["B"] == 0.0, "unexpected bc: {bc:?}");
    let cc = closeness_centrality(&nodes, &cg_w, "B", false).unwrap();
    assert!(cc > 0.0);

    // Topological sort on DAG.
    let topo = topological_sort_kahn(&nodes, &cg_u);
    assert_eq!(topo, vec!["A", "B", "C", "D"]);
}

#[test]
fn w2_connectivity_cycles_optimization_and_eulerian() {
    // Bridge graph: A-B-C where B is an articulation point, (A,B) and (B,C) are bridges.
    let line_nodes = vec![s("A"), s("B"), s("C")];
    let line_edges = vec![(s("A"), s("B")), (s("B"), s("C"))];
    let (art, bridges) = articulation_points_and_bridges(&line_nodes, &line_edges);
    assert!(art.contains("B"));
    assert_eq!(bridges.len(), 2);
    assert!(!is_biconnected(&line_nodes, &line_edges));

    // Triangle is biconnected and has a cycle.
    let tri_edges = vec![(s("A"), s("B")), (s("B"), s("C")), (s("C"), s("A"))];
    assert!(is_biconnected(&line_nodes, &tri_edges));
    assert!(!fundamental_cycle_basis(&line_nodes, &tri_edges).is_empty());

    // SCC & condensation.
    let scc_nodes = vec![s("A"), s("B"), s("C"), s("D")];
    let scc_edges = vec![
        (s("A"), s("B")),
        (s("B"), s("A")),
        (s("B"), s("C")),
        (s("C"), s("D")),
    ];
    let sccs = strongly_connected_components(&scc_nodes, &scc_edges);
    assert_eq!(sccs.len(), 3);
    let (scc_map, meta_edges) = condense_scc_metagraph(&scc_nodes, &scc_edges);
    assert_eq!(scc_map.len(), 3);
    assert_eq!(meta_edges.len(), 2);

    // Feedback Arc Set & Feedback Vertex Set break cycles.
    let (fas, _order) = feedback_arc_set(&line_nodes, &tri_edges);
    assert!(!fas.is_empty());
    let fas_set: BTreeSet<_> = fas.into_iter().collect();
    let remaining: Vec<_> = tri_edges
        .iter()
        .filter(|e| !fas_set.contains(*e))
        .cloned()
        .collect();
    assert_eq!(topological_sort_kahn(&line_nodes, &remaining).len(), 3);

    let fvs = feedback_vertex_set(&line_nodes, &tri_edges);
    assert_eq!(fvs.len(), 1);

    // Dominating set, independent set, vertex cover, proper edge coloring.
    let star_nodes = vec![s("hub"), s("l1"), s("l2"), s("l3")];
    let star_edges = vec![
        (s("hub"), s("l1")),
        (s("hub"), s("l2")),
        (s("hub"), s("l3")),
    ];
    assert_eq!(
        minimum_dominating_set(&star_nodes, &star_edges),
        BTreeSet::from([s("hub")])
    );
    let mis = maximum_independent_set(&star_nodes, &star_edges);
    assert_eq!(mis.len(), 3);
    let mvc = minimum_vertex_cover(&star_nodes, &star_edges);
    assert_eq!(mvc, BTreeSet::from([s("hub")]));
    let col = greedy_edge_coloring(&star_nodes, &star_edges);
    let unique_colors: BTreeSet<_> = col.values().copied().collect();
    assert_eq!(unique_colors.len(), 3);

    // Eulerian circuit on directed triangle.
    let (ok, seq) = find_eulerian_path_or_circuit(&line_nodes, &tri_edges);
    assert!(ok && seq.len() == 3);
}

#[test]
fn w2_graph_state_crud_cow_fork_and_diff() {
    let mut g = GraphState::new();
    let mk_node = |id: &str, nt: &str| FastNode {
        id: id.to_string(),
        node_type: nt.to_string(),
        lifecycle: "created".to_string(),
        properties: HashMap::from([("tag".to_string(), "urgent".to_string())]),
        created_at: 1.0,
    };
    g = g.with_node_added(mk_node("g1", "goal"));
    g = g.with_node_added(mk_node("a1", "action"));
    let e = FastEdge {
        id: "e1".to_string(),
        edge_type: "depends_on".to_string(),
        sources: vec![s("g1")],
        targets: vec![s("a1")],
        weight: 1.0,
        properties: HashMap::new(),
        created_at: 2.0,
    };
    g = g.with_edge_added(e);
    assert_eq!(g.node_count(), 2);
    assert_eq!(g.edge_count(), 1);
    assert_eq!(g.bfs_path("g1", "a1", 5), vec!["g1", "a1"]);

    // CoW fork does not mutate parent.
    let forked = g.snapshot().with_node_added(mk_node("g2", "goal"));
    assert_eq!(g.node_count(), 2);
    assert_eq!(forked.node_count(), 3);
    assert_ne!(g.canonical_hash(), forked.canonical_hash());
}
