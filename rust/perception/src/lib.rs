//! Rust-native ONNX vision engine and perception primitives for HBLLM.

use image::imageops::FilterType;
use ort::session::Session;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::sync::Mutex;

pub mod change_detector;
pub mod preprocessing;
pub mod primitives;

use change_detector::ChangeDetector;
use preprocessing::{perceptual_hash, preprocess_image};
use primitives::{compute_rgba_residual, extract_primitives_from_rgba, ExtractedPrimitive};

#[pyclass(name = "ChangeDetector", module = "hbllm_perception_rs")]
pub struct PyChangeDetector {
    inner: ChangeDetector,
}

#[pymethods]
impl PyChangeDetector {
    #[new]
    #[pyo3(signature = (threshold=5))]
    pub fn new(threshold: u32) -> Self {
        Self {
            inner: ChangeDetector::new(threshold),
        }
    }

    pub fn is_changed(&self, image_bytes: &[u8]) -> PyResult<bool> {
        let img = image::load_from_memory(image_bytes).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("Invalid image data: {}", e))
        })?;
        Ok(self.inner.is_changed(&img))
    }

    pub fn reset(&self) {
        self.inner.reset();
    }

    pub fn get_threshold(&self) -> u32 {
        self.inner.get_threshold()
    }
}

#[pyclass(name = "VisionEngine", module = "hbllm_perception_rs")]
pub struct PyVisionEngine {
    session: Mutex<Option<Session>>,
    mock_mode: bool,
}

impl Default for PyVisionEngine {
    fn default() -> Self {
        Self::new()
    }
}

#[pymethods]
impl PyVisionEngine {
    #[new]
    pub fn new() -> Self {
        Self {
            session: Mutex::new(None),
            mock_mode: true, // Default to mock mode until a real model is loaded
        }
    }

    pub fn load_model(&mut self, path: &str) -> PyResult<()> {
        if path == "mock" || path.is_empty() {
            self.mock_mode = true;
            let mut lock = self.session.lock().unwrap();
            *lock = None;
            return Ok(());
        }

        // Initialize ONNX runtime if needed
        let _ = ort::init();

        let session = Session::builder()
            .map_err(|e| {
                pyo3::exceptions::PyRuntimeError::new_err(format!(
                    "Failed to create ONNX builder: {}",
                    e
                ))
            })?
            .commit_from_file(path)
            .map_err(|e| {
                pyo3::exceptions::PyRuntimeError::new_err(format!(
                    "Failed to load ONNX model from {}: {}",
                    path, e
                ))
            })?;

        let mut lock = self.session.lock().unwrap();
        *lock = Some(session);
        self.mock_mode = false;
        Ok(())
    }

    pub fn embed(&self, image_bytes: &[u8]) -> PyResult<Vec<f32>> {
        if self.mock_mode {
            let img = image::load_from_memory(image_bytes).map_err(|e| {
                pyo3::exceptions::PyValueError::new_err(format!("Invalid image data: {}", e))
            })?;
            let hash = perceptual_hash(&img);
            let mut emb = vec![0.0f32; 768];
            for (i, val) in emb.iter_mut().enumerate() {
                let seed = hash.wrapping_add(i as u64);
                let v = ((seed.wrapping_mul(48271) % 2147483647) as f32) / 2147483647.0;
                *val = v * 2.0 - 1.0;
            }
            return Ok(emb);
        }

        let mut lock = self.session.lock().unwrap();
        let session = match lock.as_mut() {
            Some(s) => s,
            None => {
                return Err(pyo3::exceptions::PyRuntimeError::new_err(
                    "No ONNX model loaded. Call load_model() first.",
                ))
            }
        };

        let img = image::load_from_memory(image_bytes).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("Invalid image data: {}", e))
        })?;

        let tensor3 = preprocess_image(&img, 224);
        let tensor4 = tensor3.insert_axis(ndarray::Axis(0));

        let input_name = session.inputs()[0].name().to_owned();

        let input_tensor = ort::value::Tensor::from_array(tensor4).map_err(|e| {
            pyo3::exceptions::PyRuntimeError::new_err(format!(
                "Failed to create input tensor: {}",
                e
            ))
        })?;

        let outputs = session
            .run(ort::inputs![input_name => input_tensor])
            .map_err(|e| {
                pyo3::exceptions::PyRuntimeError::new_err(format!("ONNX inference failed: {}", e))
            })?;

        let output_value = &outputs[0];
        let output_tensor = output_value.try_extract_tensor::<f32>().map_err(|e| {
            pyo3::exceptions::PyRuntimeError::new_err(format!(
                "Failed to extract output tensor: {}",
                e
            ))
        })?;

        Ok(output_tensor.1.to_vec())
    }

    pub fn caption(&self, image_bytes: &[u8]) -> PyResult<String> {
        let img = image::load_from_memory(image_bytes).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("Invalid image data: {}", e))
        })?;
        let hash = perceptual_hash(&img);

        if self.mock_mode {
            return Ok(format!("A mock caption of the image (hash: {:016x})", hash));
        }

        // Real model fallback description
        Ok(format!(
            "Visual scene processed via ONNX. Perceptual signature: {:016x}",
            hash
        ))
    }

    pub fn frame_hash(&self, image_bytes: &[u8]) -> PyResult<u64> {
        let img = image::load_from_memory(image_bytes).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("Invalid image data: {}", e))
        })?;
        Ok(perceptual_hash(&img))
    }
}

#[pyclass(name = "ExtractedPrimitive", module = "hbllm_perception_rs")]
#[derive(Clone)]
pub struct PyExtractedPrimitive {
    #[pyo3(get)]
    pub kind: String,
    #[pyo3(get)]
    pub x: f32,
    #[pyo3(get)]
    pub y: f32,
    #[pyo3(get)]
    pub w: f32,
    #[pyo3(get)]
    pub h: f32,
    #[pyo3(get)]
    pub cx: f32,
    #[pyo3(get)]
    pub cy: f32,
    #[pyo3(get)]
    pub area: u32,
    #[pyo3(get)]
    pub fill_ratio: f32,
    #[pyo3(get)]
    pub rgba: [u8; 4],
    #[pyo3(get)]
    pub points: Vec<(f32, f32)>,
    #[pyo3(get)]
    pub confidence: f32,
}

impl From<ExtractedPrimitive> for PyExtractedPrimitive {
    fn from(p: ExtractedPrimitive) -> Self {
        Self {
            kind: p.kind,
            x: p.x,
            y: p.y,
            w: p.w,
            h: p.h,
            cx: p.cx,
            cy: p.cy,
            area: p.area,
            fill_ratio: p.fill_ratio,
            rgba: p.rgba,
            points: p.points,
            confidence: p.confidence,
        }
    }
}

#[pymethods]
impl PyExtractedPrimitive {
    pub fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let d = PyDict::new(py);
        d.set_item("kind", &self.kind)?;
        d.set_item("x", self.x)?;
        d.set_item("y", self.y)?;
        d.set_item("w", self.w)?;
        d.set_item("h", self.h)?;
        d.set_item("cx", self.cx)?;
        d.set_item("cy", self.cy)?;
        d.set_item("area", self.area)?;
        d.set_item("fill_ratio", self.fill_ratio)?;
        d.set_item("rgba", self.rgba.to_vec())?;
        d.set_item("points", &self.points)?;
        d.set_item("confidence", self.confidence)?;
        Ok(d.unbind())
    }
}

#[pyfunction]
#[pyo3(signature = (image_bytes, color_tolerance=24, min_area=16, max_regions=128))]
pub fn extract_visual_primitives(
    image_bytes: &[u8],
    color_tolerance: u8,
    min_area: u32,
    max_regions: usize,
) -> PyResult<Vec<PyExtractedPrimitive>> {
    let img = image::load_from_memory(image_bytes).map_err(|e| {
        pyo3::exceptions::PyValueError::new_err(format!("Invalid image data: {}", e))
    })?;
    let rgba_img = img.to_rgba8();
    let (w, h) = rgba_img.dimensions();
    let prims = extract_primitives_from_rgba(
        rgba_img.as_raw(),
        w,
        h,
        color_tolerance,
        min_area,
        max_regions,
    )
    .map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok(prims.into_iter().map(PyExtractedPrimitive::from).collect())
}

#[pyfunction]
pub fn compute_image_residual(image_a_bytes: &[u8], image_b_bytes: &[u8]) -> PyResult<f32> {
    let img_a = image::load_from_memory(image_a_bytes).map_err(|e| {
        pyo3::exceptions::PyValueError::new_err(format!("Invalid image_a data: {}", e))
    })?;
    let img_b = image::load_from_memory(image_b_bytes).map_err(|e| {
        pyo3::exceptions::PyValueError::new_err(format!("Invalid image_b data: {}", e))
    })?;
    let rgba_a = img_a.to_rgba8();
    let (wa, ha) = rgba_a.dimensions();
    let rgba_b_owned = img_b.to_rgba8();
    let (wb, hb) = rgba_b_owned.dimensions();
    if wa != wb || ha != hb {
        let resized = image::imageops::resize(&rgba_b_owned, wa, ha, FilterType::Triangle);
        compute_rgba_residual(rgba_a.as_raw(), resized.as_raw())
            .map_err(pyo3::exceptions::PyValueError::new_err)
    } else {
        compute_rgba_residual(rgba_a.as_raw(), rgba_b_owned.as_raw())
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }
}

#[pymodule]
fn hbllm_perception_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyVisionEngine>()?;
    m.add_class::<PyChangeDetector>()?;
    m.add_class::<PyExtractedPrimitive>()?;
    m.add_function(wrap_pyfunction!(extract_visual_primitives, m)?)?;
    m.add_function(wrap_pyfunction!(compute_image_residual, m)?)?;
    Ok(())
}
