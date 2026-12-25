//! Pure-Rust ONNX `VisionEngine` (zero PyO3 / Python dependencies).
//!
//! Moves `ort::session::Session` out of `#[cfg(feature = "python")]` so both the
//! standalone pure-Rust runtime (`hbllm-node` / `hcir_cognition`) and the thin
//! PyO3 `PyVisionEngine` wrapper execute the exact same implementation.

use std::fmt;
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

/// Pure-Rust ONNX vision encoder supporting deterministic mock mode and dynamic ONNX loading.
pub struct VisionEngine {
    session: Mutex<Option<Session>>,
    mock_mode: bool,
}

impl Default for VisionEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl VisionEngine {
    /// Construct a new `VisionEngine` in deterministic mock mode until `load_model` is called.
    pub fn new() -> Self {
        Self {
            session: Mutex::new(None),
            mock_mode: true,
        }
    }

    pub fn is_mock_mode(&self) -> bool {
        self.mock_mode
    }

    /// Load an ONNX model from `path`, or reset to deterministic mock mode for `"mock"` / `""`.
    pub fn load_model(&mut self, path: &str) -> Result<(), VisionError> {
        if path == "mock" || path.is_empty() {
            self.mock_mode = true;
            let mut lock = self.session.lock().unwrap_or_else(|e| e.into_inner());
            *lock = None;
            return Ok(());
        }

        if !std::path::Path::new(path).exists() {
            return Err(VisionError::Runtime(format!(
                "ONNX model file not found: {path}"
            )));
        }

        let _ = ort::init();

        let session = Session::builder()
            .map_err(|e| VisionError::Runtime(format!("Failed to create ONNX builder: {e}")))?
            .commit_from_file(path)
            .map_err(|e| {
                VisionError::Runtime(format!("Failed to load ONNX model from {path}: {e}"))
            })?;

        let mut lock = self.session.lock().unwrap_or_else(|e| e.into_inner());
        *lock = Some(session);
        self.mock_mode = false;
        Ok(())
    }

    /// Compute a 768-D deterministic embedding (mock mode) or run ONNX inference.
    pub fn embed(&self, image_bytes: &[u8]) -> Result<Vec<f32>, VisionError> {
        if self.mock_mode {
            let img = image::load_from_memory(image_bytes)
                .map_err(|e| VisionError::InvalidImage(format!("Invalid image data: {e}")))?;
            let hash = perceptual_hash(&img);
            let mut emb = vec![0.0f32; 768];
            for (i, val) in emb.iter_mut().enumerate() {
                let seed = hash.wrapping_add(i as u64);
                let v = ((seed.wrapping_mul(48271) % 2147483647) as f32) / 2147483647.0;
                *val = v * 2.0 - 1.0;
            }
            return Ok(emb);
        }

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

    /// Generate a perceptual caption string without calling any external LLM.
    pub fn caption(&self, image_bytes: &[u8]) -> Result<String, VisionError> {
        let img = image::load_from_memory(image_bytes)
            .map_err(|e| VisionError::InvalidImage(format!("Invalid image data: {e}")))?;
        let hash = perceptual_hash(&img);

        if self.mock_mode {
            return Ok(format!("A mock caption of the image (hash: {hash:016x})"));
        }

        Ok(format!(
            "Visual scene processed via ONNX. Perceptual signature: {hash:016x}"
        ))
    }

    /// Compute a 64-bit perceptual difference hash of encoded image bytes.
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
    fn vision_engine_pure_rust_mock_embed_caption_hash_and_errors() {
        let mut engine = VisionEngine::new();
        assert!(engine.is_mock_mode());

        let png = make_test_png();
        let emb1 = engine.embed(&png).expect("embed png");
        let emb2 = engine.embed(&png).expect("embed png deterministically");
        assert_eq!(emb1.len(), 768);
        assert_eq!(emb1, emb2);
        assert!(emb1
            .iter()
            .all(|v| v.is_finite() && (-1.0..=1.0).contains(v)));

        let h = engine.frame_hash(&png).expect("frame_hash");
        let cap = engine.caption(&png).expect("caption");
        assert!(cap.contains(&format!("{h:016x}")));

        assert!(matches!(
            engine.embed(b"not-an-image"),
            Err(VisionError::InvalidImage(_))
        ));
        assert!(matches!(
            engine.caption(b"not-an-image"),
            Err(VisionError::InvalidImage(_))
        ));
        assert!(matches!(
            engine.frame_hash(b"not-an-image"),
            Err(VisionError::InvalidImage(_))
        ));

        // Resetting with "mock" stays in mock mode; missing ONNX file returns Runtime error.
        engine.load_model("mock").expect("reset mock");
        assert!(engine.is_mock_mode());
        let missing = engine.load_model("/nonexistent/model.onnx");
        assert!(matches!(missing, Err(VisionError::Runtime(_))));
    }
}
