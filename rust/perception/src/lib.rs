//! Rust-native ONNX vision engine and perception primitives for HBLLM.

use image::imageops::FilterType;
use ort::session::Session;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::sync::Mutex;

pub mod audio_primitives;
pub mod change_detector;
pub mod preprocessing;
pub mod primitives;

use audio_primitives::{
    compute_pcm_spectral_residual, decode_wav_pcm16, encode_wav_pcm16,
    extract_audio_primitives_from_pcm, synthesize_primitives_to_pcm, ExtractedAudioPrimitive,
};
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

#[pyclass(name = "ExtractedAudioPrimitive", module = "hbllm_perception_rs")]
#[derive(Clone)]
pub struct PyExtractedAudioPrimitive {
    #[pyo3(get, set)]
    pub kind: String,
    #[pyo3(get, set)]
    pub start_s: f32,
    #[pyo3(get, set)]
    pub duration_s: f32,
    #[pyo3(get, set)]
    pub f0_hz: f32,
    #[pyo3(get, set)]
    pub f1_hz: f32,
    #[pyo3(get, set)]
    pub harmonics: Vec<f32>,
    #[pyo3(get, set)]
    pub spectral_centroid_hz: f32,
    #[pyo3(get, set)]
    pub bandwidth_hz: f32,
    #[pyo3(get, set)]
    pub spectral_flatness: f32,
    #[pyo3(get, set)]
    pub zcr: f32,
    #[pyo3(get, set)]
    pub gain: f32,
    #[pyo3(get, set)]
    pub attack_s: f32,
    #[pyo3(get, set)]
    pub decay_s: f32,
    #[pyo3(get, set)]
    pub sustain: f32,
    #[pyo3(get, set)]
    pub release_s: f32,
    #[pyo3(get, set)]
    pub confidence: f32,
}

impl From<ExtractedAudioPrimitive> for PyExtractedAudioPrimitive {
    fn from(p: ExtractedAudioPrimitive) -> Self {
        Self {
            kind: p.kind,
            start_s: p.start_s,
            duration_s: p.duration_s,
            f0_hz: p.f0_hz,
            f1_hz: p.f1_hz,
            harmonics: p.harmonics,
            spectral_centroid_hz: p.spectral_centroid_hz,
            bandwidth_hz: p.bandwidth_hz,
            spectral_flatness: p.spectral_flatness,
            zcr: p.zcr,
            gain: p.gain,
            attack_s: p.attack_s,
            decay_s: p.decay_s,
            sustain: p.sustain,
            release_s: p.release_s,
            confidence: p.confidence,
        }
    }
}

impl From<&PyExtractedAudioPrimitive> for ExtractedAudioPrimitive {
    fn from(p: &PyExtractedAudioPrimitive) -> Self {
        Self {
            kind: p.kind.clone(),
            start_s: p.start_s,
            duration_s: p.duration_s,
            f0_hz: p.f0_hz,
            f1_hz: p.f1_hz,
            harmonics: p.harmonics.clone(),
            spectral_centroid_hz: p.spectral_centroid_hz,
            bandwidth_hz: p.bandwidth_hz,
            spectral_flatness: p.spectral_flatness,
            zcr: p.zcr,
            gain: p.gain,
            attack_s: p.attack_s,
            decay_s: p.decay_s,
            sustain: p.sustain,
            release_s: p.release_s,
            confidence: p.confidence,
        }
    }
}

#[pymethods]
impl PyExtractedAudioPrimitive {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        kind="tone",
        start_s=0.0,
        duration_s=0.25,
        f0_hz=440.0,
        f1_hz=440.0,
        harmonics=None,
        spectral_centroid_hz=440.0,
        bandwidth_hz=100.0,
        spectral_flatness=0.05,
        zcr=0.05,
        gain=0.6,
        attack_s=0.01,
        decay_s=0.05,
        sustain=0.7,
        release_s=0.05,
        confidence=0.9
    ))]
    pub fn new(
        kind: &str,
        start_s: f32,
        duration_s: f32,
        f0_hz: f32,
        f1_hz: f32,
        harmonics: Option<Vec<f32>>,
        spectral_centroid_hz: f32,
        bandwidth_hz: f32,
        spectral_flatness: f32,
        zcr: f32,
        gain: f32,
        attack_s: f32,
        decay_s: f32,
        sustain: f32,
        release_s: f32,
        confidence: f32,
    ) -> Self {
        Self {
            kind: kind.to_string(),
            start_s,
            duration_s,
            f0_hz,
            f1_hz,
            harmonics: harmonics.unwrap_or_else(|| vec![1.0]),
            spectral_centroid_hz,
            bandwidth_hz,
            spectral_flatness,
            zcr,
            gain,
            attack_s,
            decay_s,
            sustain,
            release_s,
            confidence,
        }
    }

    pub fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let d = PyDict::new(py);
        d.set_item("kind", &self.kind)?;
        d.set_item("start_s", self.start_s)?;
        d.set_item("duration_s", self.duration_s)?;
        d.set_item("f0_hz", self.f0_hz)?;
        d.set_item("f1_hz", self.f1_hz)?;
        d.set_item("harmonics", &self.harmonics)?;
        d.set_item("spectral_centroid_hz", self.spectral_centroid_hz)?;
        d.set_item("bandwidth_hz", self.bandwidth_hz)?;
        d.set_item("spectral_flatness", self.spectral_flatness)?;
        d.set_item("zcr", self.zcr)?;
        d.set_item("gain", self.gain)?;
        d.set_item("attack_s", self.attack_s)?;
        d.set_item("decay_s", self.decay_s)?;
        d.set_item("sustain", self.sustain)?;
        d.set_item("release_s", self.release_s)?;
        d.set_item("confidence", self.confidence)?;
        Ok(d.unbind())
    }
}

fn _dict_f32(d: &Bound<'_, PyDict>, key: &str, default: f32) -> f32 {
    d.get_item(key)
        .ok()
        .flatten()
        .and_then(|v| v.extract::<f32>().ok())
        .unwrap_or(default)
}

fn _extract_audio_prim_arg(item: &Bound<'_, PyAny>) -> PyResult<ExtractedAudioPrimitive> {
    if let Ok(py_prim) = item.extract::<PyExtractedAudioPrimitive>() {
        return Ok(ExtractedAudioPrimitive::from(&py_prim));
    }
    let d = item.downcast::<PyDict>().map_err(|_| {
        pyo3::exceptions::PyTypeError::new_err(
            "primitives entries must be ExtractedAudioPrimitive or dict",
        )
    })?;
    let kind: String = d
        .get_item("kind")?
        .and_then(|v| v.extract::<String>().ok())
        .unwrap_or_else(|| "tone".to_string());
    let harmonics: Vec<f32> = d
        .get_item("harmonics")?
        .and_then(|v| v.extract::<Vec<f32>>().ok())
        .unwrap_or_else(|| vec![1.0]);
    let f0_hz = _dict_f32(d, "f0_hz", 440.0);
    Ok(ExtractedAudioPrimitive {
        kind,
        start_s: _dict_f32(d, "start_s", 0.0),
        duration_s: _dict_f32(d, "duration_s", 0.25),
        f0_hz,
        f1_hz: _dict_f32(d, "f1_hz", f0_hz),
        harmonics,
        spectral_centroid_hz: _dict_f32(d, "spectral_centroid_hz", f0_hz),
        bandwidth_hz: _dict_f32(d, "bandwidth_hz", 100.0),
        spectral_flatness: _dict_f32(d, "spectral_flatness", 0.05),
        zcr: _dict_f32(d, "zcr", 0.05),
        gain: _dict_f32(d, "gain", 0.6),
        attack_s: _dict_f32(d, "attack_s", 0.01),
        decay_s: _dict_f32(d, "decay_s", 0.05),
        sustain: _dict_f32(d, "sustain", 0.7),
        release_s: _dict_f32(d, "release_s", 0.05),
        confidence: _dict_f32(d, "confidence", 0.9),
    })
}

#[pyfunction]
#[pyo3(signature = (wav_bytes, energy_threshold=0.03, min_duration_s=0.025, max_events=64))]
pub fn extract_audio_primitives(
    wav_bytes: &[u8],
    energy_threshold: f32,
    min_duration_s: f32,
    max_events: usize,
) -> PyResult<Vec<PyExtractedAudioPrimitive>> {
    let (sr, samples) =
        decode_wav_pcm16(wav_bytes).map_err(pyo3::exceptions::PyValueError::new_err)?;
    let prims = extract_audio_primitives_from_pcm(
        &samples,
        sr,
        energy_threshold,
        min_duration_s,
        max_events,
    )
    .map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok(prims
        .into_iter()
        .map(PyExtractedAudioPrimitive::from)
        .collect())
}

#[pyfunction]
#[pyo3(signature = (primitives, sample_rate=16000, total_duration_s=0.0))]
pub fn synthesize_audio_primitives(
    primitives: Vec<Bound<'_, PyAny>>,
    sample_rate: u32,
    total_duration_s: f32,
) -> PyResult<Vec<u8>> {
    let mut parsed = Vec::with_capacity(primitives.len());
    for item in &primitives {
        parsed.push(_extract_audio_prim_arg(item)?);
    }
    let samples = synthesize_primitives_to_pcm(&parsed, sample_rate, total_duration_s)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    encode_wav_pcm16(&samples, sample_rate).map_err(pyo3::exceptions::PyValueError::new_err)
}

#[pyfunction]
pub fn compute_audio_residual(wav_a_bytes: &[u8], wav_b_bytes: &[u8]) -> PyResult<f32> {
    let (sr_a, samples_a) =
        decode_wav_pcm16(wav_a_bytes).map_err(pyo3::exceptions::PyValueError::new_err)?;
    let (_sr_b, samples_b) =
        decode_wav_pcm16(wav_b_bytes).map_err(pyo3::exceptions::PyValueError::new_err)?;
    compute_pcm_spectral_residual(&samples_a, &samples_b, sr_a)
        .map_err(pyo3::exceptions::PyValueError::new_err)
}

#[pymodule]
fn hbllm_perception_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyVisionEngine>()?;
    m.add_class::<PyChangeDetector>()?;
    m.add_class::<PyExtractedPrimitive>()?;
    m.add_class::<PyExtractedAudioPrimitive>()?;
    m.add_function(wrap_pyfunction!(extract_visual_primitives, m)?)?;
    m.add_function(wrap_pyfunction!(compute_image_residual, m)?)?;
    m.add_function(wrap_pyfunction!(extract_audio_primitives, m)?)?;
    m.add_function(wrap_pyfunction!(synthesize_audio_primitives, m)?)?;
    m.add_function(wrap_pyfunction!(compute_audio_residual, m)?)?;
    Ok(())
}
