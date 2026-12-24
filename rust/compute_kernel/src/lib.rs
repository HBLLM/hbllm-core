//! Universal SIMD compute kernels for HBLLM quantization and inference.
//!
//! Enable the `python` feature (default) to expose the PyO3/numpy bindings.
//! Building with `--no-default-features` excludes `pyo3` and `numpy` completely.

#[cfg(feature = "python")]
pub mod python;

#[cfg(feature = "python")]
pub use python::*;
