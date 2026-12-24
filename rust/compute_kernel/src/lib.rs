//! Universal SIMD compute kernels for HBLLM quantization and inference.
//!
//! Pure-Rust kernels live in `kernels` and compile with zero `pyo3`/`numpy`
//! dependencies under `--no-default-features`. Enable the `python` feature
//! (default) to expose the thin PyO3/numpy bindings in `python`.

pub mod kernels;

pub use kernels::{
    bitboard_simulate_rollout_core, causal_attribution_core, fast_astar_search_core,
    forecast_hazard_density_core, grid_cell_path_integrate_core, kuramoto_phase_step_core,
    snn_continuous_encode_core, snn_eligibility_step_core, snn_patch_forward_core,
    snn_sparse_wta_topk_core, snn_step_lif_core, LifStepResult,
};

#[cfg(feature = "python")]
pub mod python;

#[cfg(feature = "python")]
pub use python::*;
