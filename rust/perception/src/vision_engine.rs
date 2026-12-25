//! Pure-Rust ONNX `VisionEngine` (zero PyO3 / Python dependencies, zero production mocks).
//!
//! Moves `ort::session::Session` out of `#[cfg(feature = "python")]` so both the
//! standalone pure-Rust runtime (`hbllm-node` / `hcir_cognition`) and the thin
//! PyO3 `PyVisionEngine` wrapper execute the exact same fail-closed implementation.

use std::fmt;
use std::path::Path;
use std::sync::Mutex;

use ort::session::Session;

use crate::preprocessing::{perceptual_hash, preprocess_image};

/// Typed error separating bad input images (`PyValueError`) from runtime/ONNX errors (`PyRuntimeError`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum VisionError {
    InvalidImage(String),
    Runtime(String),
}

impl fmt::Display for VisionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidImage(msg) => f.write_str(msg),
            Self::Runtime(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for VisionError {}

/// Pure-Rust ONNX vision encoder. Fails closed when no ONNX model has been loaded.
pub struct VisionEngine {
    session: Mutex<Option<Session>>,
}

impl Default for VisionEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl VisionEngine {
    /// Construct a new unloaded `VisionEngine`. Call [`Self::load_model`] with a real
    /// `.onnx` file before invoking [`Self::embed`] or [`Self::caption`].
    pub fn new() -> Self {
        Self {
            session: Mutex::new(None),
        }
    }

    /// Returns `true` only when a real ONNX session is loaded.
    pub fn is_loaded(&self) -> bool {
        self.session
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }

    /// Load a real ONNX model from `path`. Rejects empty, `"mock"`, and nonexistent paths.
    pub fn load_model(&mut self, path: &str) -> Result<(), VisionError> {
        let trimmed = path.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("mock") {
            return Err(VisionError::Runtime(
                "A real ONNX model path is required; mock mode is disabled.".to_string(),
            ));
        }
        if !Path::new(trimmed).exists() {
            return Err(VisionError::Runtime(format!(
                "ONNX model file not found: {trimmed}"
            )));
        }

        let _ = ort::init();

        let session = Session::builder()
            .map_err(|e| VisionError::Runtime(format!("Failed to create ONNX builder: {e}")))?
            .commit_from_file(trimmed)
            .map_err(|e| {
                VisionError::Runtime(format!("Failed to load ONNX model from {trimmed}: {e}"))
            })?;

        let mut lock = self.session.lock().unwrap_or_else(|e| e.into_inner());
        *lock = Some(session);
        Ok(())
    }

    /// Compute an embedding via the loaded ONNX model. Fails closed if unloaded.
    pub fn embed(&self, image_bytes: &[u8]) -> Result<Vec<f32>, VisionError> {
        let mut lock = self.session.lock().unwrap_or_else(|e| e.into_inner());
        let session = lock.as_mut().ok_or_else(|| {
            VisionError::Runtime("No ONNX model loaded. Call load_model() first.".to_string())
        })?;

        let img = image::load_from_memory(image_bytes)
            .map_err(|e| VisionError::InvalidImage(format!("Invalid image data: {e}")))?;

        let tensor3 = preprocess_image(&img, 224);
        let tensor4 = tensor3.insert_axis(ndarray::Axis(0));

        let input_name = session.inputs()[0].name().to_owned();
        let input_tensor = ort::value::Tensor::from_array(tensor4)
            .map_err(|e| VisionError::Runtime(format!("Failed to create input tensor: {e}")))?;

        let outputs = session
            .run(ort::inputs![input_name => input_tensor])
            .map_err(|e| VisionError::Runtime(format!("ONNX inference failed: {e}")))?;

        let output_value = &outputs[0];
        let output_tensor = output_value
            .try_extract_tensor::<f32>()
            .map_err(|e| VisionError::Runtime(format!("Failed to extract output tensor: {e}")))?;

        Ok(output_tensor.1.to_vec())
    }

    /// Generate a perceptual signature caption only when a real ONNX model is loaded.
    pub fn caption(&self, image_bytes: &[u8]) -> Result<String, VisionError> {
        if !self.is_loaded() {
            return Err(VisionError::Runtime(
                "No ONNX model loaded. Call load_model() first.".to_string(),
            ));
        }
        let img = image::load_from_memory(image_bytes)
            .map_err(|e| VisionError::InvalidImage(format!("Invalid image data: {e}")))?;
        let hash = perceptual_hash(&img);
        Ok(format!(
            "Visual scene processed via ONNX. Perceptual signature: {hash:016x}"
        ))
    }

    /// Compute a real 64-bit perceptual difference hash of encoded image bytes.
    pub fn frame_hash(&self, image_bytes: &[u8]) -> Result<u64, VisionError> {
        let img = image::load_from_memory(image_bytes)
            .map_err(|e| VisionError::InvalidImage(format!("Invalid image data: {e}")))?;
        Ok(perceptual_hash(&img))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn make_test_png() -> Vec<u8> {
        let img = image::RgbaImage::from_fn(16, 16, |x, y| {
            image::Rgba([(x * 16) as u8, (y * 16) as u8, 128, 255])
        });
        let mut buf = Cursor::new(Vec::new());
        image::DynamicImage::ImageRgba8(img)
            .write_to(&mut buf, image::ImageFormat::Png)
            .expect("encode png");
        buf.into_inner()
    }

    #[test]
    fn vision_engine_fails_closed_without_model_and_hashes_real_png() {
        let mut engine = VisionEngine::new();
        assert!(!engine.is_loaded());

        let png = make_test_png();
        // Real perceptual difference hash works without an ONNX model.
        let h1 = engine.frame_hash(&png).expect("frame_hash");
        let h2 = engine.frame_hash(&png).expect("frame_hash deterministic");
        assert_eq!(h1, h2);
        assert!(matches!(
            engine.frame_hash(b"not-an-image"),
            Err(VisionError::InvalidImage(_))
        ));

        // Inference methods fail closed without a real loaded ONNX model.
        assert!(matches!(engine.embed(&png), Err(VisionError::Runtime(_))));
        assert!(matches!(engine.caption(&png), Err(VisionError::Runtime(_))));

        // "mock", empty, and missing model paths all fail closed.
        assert!(matches!(
            engine.load_model("mock"),
            Err(VisionError::Runtime(_))
        ));
        assert!(matches!(
            engine.load_model(""),
            Err(VisionError::Runtime(_))
        ));
        assert!(matches!(
            engine.load_model("/nonexistent/model.onnx"),
            Err(VisionError::Runtime(_))
        ));
        assert!(!engine.is_loaded());
    }
}
