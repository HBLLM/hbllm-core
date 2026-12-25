//! Rust-native ONNX vision engine and perception primitives for HBLLM.
//!
//! All perception, audio, motion, sensory, speech, VAD, and visual feature
//! modules are pure Rust and compile without PyO3/Python when built with
//! `--no-default-features`. Enable the `python` feature (default) to expose
//! the thin PyO3 bindings in `python`.

pub mod audio_primitives;
pub mod change_detector;
pub mod ffi;
pub mod motion_primitives;
pub mod preprocessing;
pub mod primitives;
pub mod sensory_primitives;
pub mod speech_features;
pub mod speech_synth;
pub mod streaming_vad;
pub mod vision_engine;
pub mod visual_features;

pub use vision_engine::{VisionEngine, VisionError};

#[cfg(feature = "python")]
pub mod python;
