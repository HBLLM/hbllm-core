//! Native Mental Simulation Engine & Resident Cognitive Runtime.
//!
//! Pure-Rust core modules (`adversarial_search`, `counterfactual_search`,
//! `entity_set_search`, `geometry`, `graph_search`, `rollout`) compile without
//! PyO3 or Python when built with `--no-default-features`.

pub mod adversarial_search;
pub mod counterfactual_search;
pub mod entity_set_search;
pub mod geometry;
pub mod graph_search;
pub mod rollout;

#[cfg(feature = "python")]
pub mod python;
