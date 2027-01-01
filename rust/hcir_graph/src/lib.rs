//! Native HCIR Persistent Graph Substrate.
//!
//! Pure-Rust core modules (`chunk`, `fold_events`, `graph`, `hash`, `algorithms`)
//! compile without PyO3 or Python when built with `--no-default-features`.
//! Enable the `python` feature (default) to expose the thin PyO3 bindings in `python`.

pub mod algorithms;
pub mod chunk;
pub mod fold_events;
pub mod graph;
pub mod hash;

#[cfg(feature = "python")]
pub mod python;

pub use algorithms::{
    all_pairs_shortest_paths, articulation_points_and_bridges, betweenness_centrality,
    bfs_shortest_path, blake3_hash, closeness_centrality, compute_transitive_closure_pairs,
    compute_transitive_reduction_pairs, condense_scc_metagraph, connected_components_graph,
    dijkstra_shortest_paths, directed_chinese_postman, edmonds_karp_max_flow,
    fast_collision_cone_sweep, fast_geodesic_astar, feedback_arc_set, feedback_vertex_set,
    find_eulerian_path_or_circuit, fundamental_cycle_basis, graph_radius_and_diameter,
    greedy_edge_coloring, is_biconnected, kruskal_mst_indices, max_flow_min_cut,
    maximum_independent_set, min_st_cut, minimum_dominating_set, minimum_vertex_cover,
    strongly_connected_components, topological_connected_components, topological_sort_kahn,
};
pub use graph::{FastEdge, FastNode, GraphState, StateDelta};
pub use hash::{compute_canonical_hash, CANONICAL_HASH_VERSION};
