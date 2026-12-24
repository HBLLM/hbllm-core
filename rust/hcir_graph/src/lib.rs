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
    blake3_hash, fast_collision_cone_sweep, fast_geodesic_astar, topological_connected_components,
};
pub use graph::{FastEdge, FastNode, GraphState, StateDelta};
pub use hash::{compute_canonical_hash, CANONICAL_HASH_VERSION};
