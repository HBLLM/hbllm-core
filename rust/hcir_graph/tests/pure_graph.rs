//! Pure-Rust contract tests for `hbllm_hcir_graph` (zero Python/PyO3).

use std::collections::HashMap;

use hbllm_hcir_graph::{
    blake3_hash, fast_collision_cone_sweep, fast_geodesic_astar, topological_connected_components,
    FastEdge, FastNode, GraphState, CANONICAL_HASH_VERSION,
};

fn node(id: &str, node_type: &str, props: &[(&str, &str)]) -> FastNode {
    let mut properties = HashMap::new();
    for (k, v) in props {
        properties.insert((*k).to_string(), (*v).to_string());
    }
    FastNode {
        id: id.to_string(),
        node_type: node_type.to_string(),
        lifecycle: "ACTIVE".to_string(),
        properties,
        created_at: 1.0,
    }
}

fn edge(id: &str, edge_type: &str, sources: &[&str], targets: &[&str]) -> FastEdge {
    FastEdge {
        id: id.to_string(),
        edge_type: edge_type.to_string(),
        sources: sources.iter().map(|s| (*s).to_string()).collect(),
        targets: targets.iter().map(|t| (*t).to_string()).collect(),
        weight: 1.0,
        properties: HashMap::new(),
        created_at: 2.0,
    }
}

#[test]
fn canonical_hash_is_permutation_invariant_and_versioned() {
    assert_eq!(CANONICAL_HASH_VERSION, "HCIR_STATE_V3");

    let empty = GraphState::new();
    let empty_hash = empty.canonical_hash();
    assert_eq!(empty_hash.len(), 64);

    let g1 = GraphState::new()
        .with_node_added(node("n1", "concept", &[("k", "v"), ("a", "1")]))
        .with_node_added(node("n2", "concept", &[("x", "λ")]))
        .with_edge_added(edge("e1", "causes", &["n1"], &["n2"]));

    let g2 = GraphState::new()
        .with_node_added(node("n2", "concept", &[("x", "λ")]))
        .with_node_added(node("n1", "concept", &[("a", "1"), ("k", "v")]))
        .with_edge_added(edge("e1", "causes", &["n1"], &["n2"]));

    assert_eq!(g1.canonical_hash(), g2.canonical_hash());
    assert_ne!(g1.canonical_hash(), empty_hash);
}

#[test]
fn snapshots_are_isolated_and_rollback_preserves_original() {
    let base = GraphState::new()
        .with_node_added(node("a", "entity", &[]))
        .with_node_added(node("b", "entity", &[]))
        .with_edge_added(edge("e1", "links", &["a"], &["b"]));
    let base_hash = base.canonical_hash();

    let branch = base
        .snapshot()
        .with_node_added(node("c", "entity", &[]))
        .with_edge_added(edge("e2", "links", &["b"], &["c"]));

    assert_eq!(base.node_count(), 2);
    assert_eq!(base.edge_count(), 1);
    assert_eq!(base.canonical_hash(), base_hash);

    assert_eq!(branch.node_count(), 3);
    assert_eq!(branch.edge_count(), 2);
    assert_eq!(branch.bfs_path("a", "c", 5), vec!["a", "b", "c"]);
    assert!(base.bfs_path("a", "c", 5).is_empty());
}

#[test]
fn pure_algorithms_work_without_python() {
    assert_eq!(blake3_hash(b"hcir").len(), 64);

    let comps = topological_connected_components(2, 3, vec![(0, 1), (1, 1)]);
    assert_eq!(comps.len(), 2);

    let hit = fast_collision_cone_sweep(vec![(0, 0, 1, 1, 5)], (3, 3), 5, 0);
    assert_eq!(hit, Some(3));

    let path = fast_geodesic_astar(
        3,
        3,
        (0, 0),
        (0, 2),
        vec![(0, 1)],
        Some(1),
        None,
        None,
        None,
    );
    assert!(!path.is_empty());
    assert_eq!(path.first(), Some(&(0, 0)));
    assert_eq!(path.last(), Some(&(0, 2)));
}
