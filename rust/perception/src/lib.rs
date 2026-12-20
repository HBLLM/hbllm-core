//! Rust-native ONNX vision engine and perception primitives for HBLLM.

use image::imageops::FilterType;
use ort::session::Session;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use std::sync::Mutex;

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
pub mod visual_features;

use audio_primitives::{
    compute_pcm_spectral_residual, compute_pcm_temporal_alignment, compute_segmented_pcm_residuals,
    decode_wav_pcm16, encode_wav_pcm16, extract_audio_primitives_from_pcm,
    extract_residual_audio_primitives_from_pcm, extract_window_acoustic_signature,
    synthesize_primitives_to_pcm, ExtractedAudioPrimitive,
};
use change_detector::ChangeDetector;
use motion_primitives::{
    compute_trajectory_residual as compute_trajectory_residual_rs,
    extract_motion_segments as extract_motion_segments_rs,
    synthesize_motion_track as synthesize_motion_track_rs, ExtractedMotionSegment, SynthesizedPose,
};
use preprocessing::{perceptual_hash, preprocess_image};
use primitives::{compute_rgba_residual, extract_primitives_from_rgba, ExtractedPrimitive};
use sensory_primitives::{
    compute_field_residual as compute_field_residual_rs,
    compute_signal_residual as compute_signal_residual_rs,
    extract_field_primitives as extract_field_primitives_rs,
    extract_point_clusters as extract_point_clusters_rs,
    extract_signal_primitives as extract_signal_primitives_rs,
    synthesize_field_primitives as synthesize_field_primitives_rs,
    synthesize_signal_primitives as synthesize_signal_primitives_rs, ExtractedFieldPrimitive,
    ExtractedPointCluster, ExtractedSignalPrimitive,
};
use speech_features::{
    dtw_speech_distance_rs, extract_speech_frames_from_wav_opts, subsequence_dtw_best_match_rs,
    ExtractedSpeechFrame,
};
use speech_synth::{synthesize_articulatory_wav, synthesize_text_wav};
use streaming_vad::{StreamingSpeechVad, VadSegment};
use visual_features::{
    extract_multiscale_patch_descriptors_rgba, extract_natural_regions_from_rgba,
    extract_visual_descriptor_rgba, match_multiscale_patch_bags_rs, ExtractedVisualRegion,
    VisualPatchDescriptor,
};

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

#[pyclass(name = "ExtractedVisualRegion", module = "hbllm_perception_rs")]
#[derive(Clone)]
pub struct PyExtractedVisualRegion {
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
    pub saliency: f32,
    #[pyo3(get)]
    pub descriptor: Vec<f32>,
}

impl From<ExtractedVisualRegion> for PyExtractedVisualRegion {
    fn from(r: ExtractedVisualRegion) -> Self {
        Self {
            x: r.x,
            y: r.y,
            w: r.w,
            h: r.h,
            cx: r.cx,
            cy: r.cy,
            area: r.area,
            saliency: r.saliency,
            descriptor: r.descriptor,
        }
    }
}

#[pymethods]
impl PyExtractedVisualRegion {
    pub fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let d = PyDict::new(py);
        d.set_item("x", self.x)?;
        d.set_item("y", self.y)?;
        d.set_item("w", self.w)?;
        d.set_item("h", self.h)?;
        d.set_item("cx", self.cx)?;
        d.set_item("cy", self.cy)?;
        d.set_item("area", self.area)?;
        d.set_item("saliency", self.saliency)?;
        d.set_item("descriptor", &self.descriptor)?;
        Ok(d.unbind())
    }
}

#[pyfunction]
pub fn extract_visual_descriptor(image_bytes: &[u8]) -> PyResult<Vec<f32>> {
    let img = image::load_from_memory(image_bytes).map_err(|e| {
        pyo3::exceptions::PyValueError::new_err(format!("Invalid image data: {}", e))
    })?;
    let rgba_img = img.to_rgba8();
    let (w, h) = rgba_img.dimensions();
    extract_visual_descriptor_rgba(rgba_img.as_raw(), w, h)
        .map_err(pyo3::exceptions::PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (image_bytes, min_area=64, max_regions=16))]
pub fn extract_natural_visual_regions(
    image_bytes: &[u8],
    min_area: u32,
    max_regions: usize,
) -> PyResult<Vec<PyExtractedVisualRegion>> {
    let img = image::load_from_memory(image_bytes).map_err(|e| {
        pyo3::exceptions::PyValueError::new_err(format!("Invalid image data: {}", e))
    })?;
    let rgba_img = img.to_rgba8();
    let (w, h) = rgba_img.dimensions();
    let regs = extract_natural_regions_from_rgba(rgba_img.as_raw(), w, h, min_area, max_regions)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok(regs
        .into_iter()
        .map(PyExtractedVisualRegion::from)
        .collect())
}

#[pyclass(name = "VisualPatchDescriptor", module = "hbllm_perception_rs")]
#[derive(Clone)]
pub struct PyVisualPatchDescriptor {
    #[pyo3(get)]
    pub x: f32,
    #[pyo3(get)]
    pub y: f32,
    #[pyo3(get)]
    pub w: f32,
    #[pyo3(get)]
    pub h: f32,
    #[pyo3(get)]
    pub scale_idx: u8,
    #[pyo3(get)]
    pub saliency: f32,
    #[pyo3(get)]
    pub descriptor: Vec<f32>,
    #[pyo3(get)]
    pub spike_rates: Vec<f32>,
}

impl From<VisualPatchDescriptor> for PyVisualPatchDescriptor {
    fn from(p: VisualPatchDescriptor) -> Self {
        Self {
            x: p.x,
            y: p.y,
            w: p.w,
            h: p.h,
            scale_idx: p.scale_idx,
            saliency: p.saliency,
            descriptor: p.descriptor,
            spike_rates: p.spike_rates,
        }
    }
}

#[pyfunction]
#[pyo3(signature = (image_bytes, max_patches=16))]
pub fn extract_multiscale_patch_descriptors(
    image_bytes: &[u8],
    max_patches: usize,
) -> PyResult<Vec<PyVisualPatchDescriptor>> {
    let img = image::load_from_memory(image_bytes).map_err(|e| {
        pyo3::exceptions::PyValueError::new_err(format!("Invalid image data: {}", e))
    })?;
    let rgba_img = img.to_rgba8();
    let (w, h) = rgba_img.dimensions();
    let patches = extract_multiscale_patch_descriptors_rgba(rgba_img.as_raw(), w, h, max_patches)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok(patches
        .into_iter()
        .map(PyVisualPatchDescriptor::from)
        .collect())
}

#[pyfunction]
#[pyo3(signature = (query, proto, top_k_ratio=0.55))]
pub fn match_multiscale_patch_bags(
    query: Vec<Vec<f32>>,
    proto: Vec<Vec<f32>>,
    top_k_ratio: f32,
) -> PyResult<f32> {
    match_multiscale_patch_bags_rs(&query, &proto, top_k_ratio)
        .map_err(pyo3::exceptions::PyValueError::new_err)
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
    let (sr_b, samples_b) =
        decode_wav_pcm16(wav_b_bytes).map_err(pyo3::exceptions::PyValueError::new_err)?;
    if sr_a != sr_b {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "Sample rate mismatch: {sr_a} Hz != {sr_b} Hz"
        )));
    }
    compute_pcm_spectral_residual(&samples_a, &samples_b, sr_a)
        .map_err(pyo3::exceptions::PyValueError::new_err)
}

#[pyfunction]
pub fn compute_segmented_audio_residuals(
    py: Python<'_>,
    wav_a_bytes: &[u8],
    wav_b_bytes: &[u8],
    windows: Vec<(f32, f32)>,
) -> PyResult<Vec<Py<PyDict>>> {
    let (sr_a, samples_a) =
        decode_wav_pcm16(wav_a_bytes).map_err(pyo3::exceptions::PyValueError::new_err)?;
    let (sr_b, samples_b) =
        decode_wav_pcm16(wav_b_bytes).map_err(pyo3::exceptions::PyValueError::new_err)?;
    if sr_a != sr_b {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "Sample rate mismatch: {sr_a} Hz != {sr_b} Hz"
        )));
    }
    let segments = compute_segmented_pcm_residuals(&samples_a, &samples_b, sr_a, &windows)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    let mut out = Vec::with_capacity(segments.len());
    for seg in segments {
        let d = PyDict::new(py);
        d.set_item("start_s", seg.start_s)?;
        d.set_item("end_s", seg.end_s)?;
        d.set_item("acoustic_error", seg.acoustic_error)?;
        d.set_item("envelope_error", seg.envelope_error)?;
        out.push(d.unbind());
    }
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (wav_a_bytes, wav_b_bytes, energy_threshold=0.03))]
pub fn compute_audio_temporal_alignment(
    py: Python<'_>,
    wav_a_bytes: &[u8],
    wav_b_bytes: &[u8],
    energy_threshold: f32,
) -> PyResult<Py<PyDict>> {
    let (sr_a, samples_a) =
        decode_wav_pcm16(wav_a_bytes).map_err(pyo3::exceptions::PyValueError::new_err)?;
    let (sr_b, samples_b) =
        decode_wav_pcm16(wav_b_bytes).map_err(pyo3::exceptions::PyValueError::new_err)?;
    if sr_a != sr_b {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "Sample rate mismatch: {sr_a} Hz != {sr_b} Hz"
        )));
    }
    let metrics = compute_pcm_temporal_alignment(&samples_a, &samples_b, sr_a, energy_threshold)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    let d = PyDict::new(py);
    d.set_item("temporal_error", metrics.temporal_error)?;
    d.set_item("mean_iou", metrics.mean_iou)?;
    d.set_item("mean_onset_error_s", metrics.mean_onset_error_s)?;
    d.set_item("mean_offset_error_s", metrics.mean_offset_error_s)?;
    d.set_item("envelope_error", metrics.envelope_error)?;
    Ok(d.unbind())
}

#[pyfunction]
pub fn extract_audio_window_signature(
    py: Python<'_>,
    wav_bytes: &[u8],
    start_s: f32,
    end_s: f32,
) -> PyResult<Py<PyDict>> {
    let (sr, samples) =
        decode_wav_pcm16(wav_bytes).map_err(pyo3::exceptions::PyValueError::new_err)?;
    let sig = extract_window_acoustic_signature(&samples, sr, start_s, end_s)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    let d = PyDict::new(py);
    d.set_item("rms_mean", sig.rms_mean)?;
    d.set_item("rms_peak", sig.rms_peak)?;
    d.set_item("crest_factor", sig.crest_factor)?;
    d.set_item("f0_hz", sig.f0_hz)?;
    d.set_item("f1_hz", sig.f1_hz)?;
    d.set_item("delta_log_f0", sig.delta_log_f0)?;
    d.set_item("spectral_centroid_hz", sig.spectral_centroid_hz)?;
    d.set_item("bandwidth_hz", sig.bandwidth_hz)?;
    d.set_item("spectral_flatness", sig.spectral_flatness)?;
    d.set_item("zcr", sig.zcr)?;
    d.set_item("peak_to_mean_ratio", sig.peak_to_mean_ratio)?;
    d.set_item("spectral_flux", sig.spectral_flux)?;
    d.set_item("band_ratios", sig.band_ratios.to_vec())?;
    d.set_item("attack_ratio", sig.attack_ratio)?;
    d.set_item("release_ratio", sig.release_ratio)?;
    Ok(d.unbind())
}

#[pyfunction]
#[pyo3(signature = (orig_wav_bytes, synth_wav_bytes, residual_threshold=0.035, min_duration_s=0.025, max_events=16))]
pub fn extract_residual_audio_primitives(
    orig_wav_bytes: &[u8],
    synth_wav_bytes: &[u8],
    residual_threshold: f32,
    min_duration_s: f32,
    max_events: usize,
) -> PyResult<Vec<PyExtractedAudioPrimitive>> {
    let (sr_o, orig_samples) =
        decode_wav_pcm16(orig_wav_bytes).map_err(pyo3::exceptions::PyValueError::new_err)?;
    let (_sr_s, synth_samples) =
        decode_wav_pcm16(synth_wav_bytes).map_err(pyo3::exceptions::PyValueError::new_err)?;
    let prims = extract_residual_audio_primitives_from_pcm(
        &orig_samples,
        &synth_samples,
        sr_o,
        residual_threshold,
        min_duration_s,
        max_events,
    )
    .map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok(prims
        .into_iter()
        .map(PyExtractedAudioPrimitive::from)
        .collect())
}

#[pyclass(name = "ExtractedSignalPrimitive", module = "hbllm_perception_rs")]
#[derive(Clone)]
pub struct PyExtractedSignalPrimitive {
    #[pyo3(get, set)]
    pub kind: String,
    #[pyo3(get, set)]
    pub channel: String,
    #[pyo3(get, set)]
    pub start_s: f32,
    #[pyo3(get, set)]
    pub duration_s: f32,
    #[pyo3(get, set)]
    pub v0: f32,
    #[pyo3(get, set)]
    pub v1: f32,
    #[pyo3(get, set)]
    pub mean: f32,
    #[pyo3(get, set)]
    pub std_dev: f32,
    #[pyo3(get, set)]
    pub amplitude: f32,
    #[pyo3(get, set)]
    pub freq_hz: f32,
    #[pyo3(get, set)]
    pub slope: f32,
    #[pyo3(get, set)]
    pub confidence: f32,
}

impl From<ExtractedSignalPrimitive> for PyExtractedSignalPrimitive {
    fn from(p: ExtractedSignalPrimitive) -> Self {
        Self {
            kind: p.kind,
            channel: p.channel,
            start_s: p.start_s,
            duration_s: p.duration_s,
            v0: p.v0,
            v1: p.v1,
            mean: p.mean,
            std_dev: p.std_dev,
            amplitude: p.amplitude,
            freq_hz: p.freq_hz,
            slope: p.slope,
            confidence: p.confidence,
        }
    }
}

impl From<&PyExtractedSignalPrimitive> for ExtractedSignalPrimitive {
    fn from(p: &PyExtractedSignalPrimitive) -> Self {
        Self {
            kind: p.kind.clone(),
            channel: p.channel.clone(),
            start_s: p.start_s,
            duration_s: p.duration_s,
            v0: p.v0,
            v1: p.v1,
            mean: p.mean,
            std_dev: p.std_dev,
            amplitude: p.amplitude,
            freq_hz: p.freq_hz,
            slope: p.slope,
            confidence: p.confidence,
        }
    }
}

#[pymethods]
impl PyExtractedSignalPrimitive {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        kind="constant",
        channel="default",
        start_s=0.0,
        duration_s=1.0,
        v0=0.0,
        v1=0.0,
        mean=0.0,
        std_dev=0.0,
        amplitude=0.0,
        freq_hz=0.0,
        slope=0.0,
        confidence=0.9
    ))]
    pub fn new(
        kind: &str,
        channel: &str,
        start_s: f32,
        duration_s: f32,
        v0: f32,
        v1: f32,
        mean: f32,
        std_dev: f32,
        amplitude: f32,
        freq_hz: f32,
        slope: f32,
        confidence: f32,
    ) -> Self {
        Self {
            kind: kind.to_string(),
            channel: channel.to_string(),
            start_s,
            duration_s,
            v0,
            v1,
            mean,
            std_dev,
            amplitude,
            freq_hz,
            slope,
            confidence,
        }
    }

    pub fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let d = PyDict::new(py);
        d.set_item("kind", &self.kind)?;
        d.set_item("channel", &self.channel)?;
        d.set_item("start_s", self.start_s)?;
        d.set_item("duration_s", self.duration_s)?;
        d.set_item("v0", self.v0)?;
        d.set_item("v1", self.v1)?;
        d.set_item("mean", self.mean)?;
        d.set_item("std_dev", self.std_dev)?;
        d.set_item("amplitude", self.amplitude)?;
        d.set_item("freq_hz", self.freq_hz)?;
        d.set_item("slope", self.slope)?;
        d.set_item("confidence", self.confidence)?;
        Ok(d.unbind())
    }
}

#[pyclass(name = "ExtractedFieldPrimitive", module = "hbllm_perception_rs")]
#[derive(Clone)]
pub struct PyExtractedFieldPrimitive {
    #[pyo3(get, set)]
    pub kind: String,
    #[pyo3(get, set)]
    pub cx: f32,
    #[pyo3(get, set)]
    pub cy: f32,
    #[pyo3(get, set)]
    pub w: f32,
    #[pyo3(get, set)]
    pub h: f32,
    #[pyo3(get, set)]
    pub area: u32,
    #[pyo3(get, set)]
    pub peak_value: f32,
    #[pyo3(get, set)]
    pub mean_value: f32,
    #[pyo3(get, set)]
    pub gx: f32,
    #[pyo3(get, set)]
    pub gy: f32,
    #[pyo3(get, set)]
    pub baseline: f32,
    #[pyo3(get, set)]
    pub confidence: f32,
}

impl From<ExtractedFieldPrimitive> for PyExtractedFieldPrimitive {
    fn from(p: ExtractedFieldPrimitive) -> Self {
        Self {
            kind: p.kind,
            cx: p.cx,
            cy: p.cy,
            w: p.w,
            h: p.h,
            area: p.area,
            peak_value: p.peak_value,
            mean_value: p.mean_value,
            gx: p.gx,
            gy: p.gy,
            baseline: p.baseline,
            confidence: p.confidence,
        }
    }
}

impl From<&PyExtractedFieldPrimitive> for ExtractedFieldPrimitive {
    fn from(p: &PyExtractedFieldPrimitive) -> Self {
        Self {
            kind: p.kind.clone(),
            cx: p.cx,
            cy: p.cy,
            w: p.w,
            h: p.h,
            area: p.area,
            peak_value: p.peak_value,
            mean_value: p.mean_value,
            gx: p.gx,
            gy: p.gy,
            baseline: p.baseline,
            confidence: p.confidence,
        }
    }
}

#[pymethods]
impl PyExtractedFieldPrimitive {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        kind="contact_patch",
        cx=0.0,
        cy=0.0,
        w=2.0,
        h=2.0,
        area=4,
        peak_value=1.0,
        mean_value=0.8,
        gx=0.0,
        gy=0.0,
        baseline=0.0,
        confidence=0.9
    ))]
    pub fn new(
        kind: &str,
        cx: f32,
        cy: f32,
        w: f32,
        h: f32,
        area: u32,
        peak_value: f32,
        mean_value: f32,
        gx: f32,
        gy: f32,
        baseline: f32,
        confidence: f32,
    ) -> Self {
        Self {
            kind: kind.to_string(),
            cx,
            cy,
            w,
            h,
            area,
            peak_value,
            mean_value,
            gx,
            gy,
            baseline,
            confidence,
        }
    }

    pub fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let d = PyDict::new(py);
        d.set_item("kind", &self.kind)?;
        d.set_item("cx", self.cx)?;
        d.set_item("cy", self.cy)?;
        d.set_item("w", self.w)?;
        d.set_item("h", self.h)?;
        d.set_item("area", self.area)?;
        d.set_item("peak_value", self.peak_value)?;
        d.set_item("mean_value", self.mean_value)?;
        d.set_item("gx", self.gx)?;
        d.set_item("gy", self.gy)?;
        d.set_item("baseline", self.baseline)?;
        d.set_item("confidence", self.confidence)?;
        Ok(d.unbind())
    }
}

#[pyclass(name = "ExtractedPointCluster", module = "hbllm_perception_rs")]
#[derive(Clone)]
pub struct PyExtractedPointCluster {
    #[pyo3(get)]
    pub cx: f32,
    #[pyo3(get)]
    pub cy: f32,
    #[pyo3(get)]
    pub cz: f32,
    #[pyo3(get)]
    pub sx: f32,
    #[pyo3(get)]
    pub sy: f32,
    #[pyo3(get)]
    pub sz: f32,
    #[pyo3(get)]
    pub count: u32,
    #[pyo3(get)]
    pub confidence: f32,
}

impl From<ExtractedPointCluster> for PyExtractedPointCluster {
    fn from(p: ExtractedPointCluster) -> Self {
        Self {
            cx: p.cx,
            cy: p.cy,
            cz: p.cz,
            sx: p.sx,
            sy: p.sy,
            sz: p.sz,
            count: p.count,
            confidence: p.confidence,
        }
    }
}

#[pymethods]
impl PyExtractedPointCluster {
    pub fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let d = PyDict::new(py);
        d.set_item("cx", self.cx)?;
        d.set_item("cy", self.cy)?;
        d.set_item("cz", self.cz)?;
        d.set_item("sx", self.sx)?;
        d.set_item("sy", self.sy)?;
        d.set_item("sz", self.sz)?;
        d.set_item("count", self.count)?;
        d.set_item("confidence", self.confidence)?;
        Ok(d.unbind())
    }
}

fn _extract_signal_prim_arg(item: &Bound<'_, PyAny>) -> PyResult<ExtractedSignalPrimitive> {
    if let Ok(py_prim) = item.extract::<PyExtractedSignalPrimitive>() {
        return Ok(ExtractedSignalPrimitive::from(&py_prim));
    }
    let d = item.downcast::<PyDict>().map_err(|_| {
        pyo3::exceptions::PyTypeError::new_err(
            "signal primitives entries must be ExtractedSignalPrimitive or dict",
        )
    })?;
    let kind = d
        .get_item("kind")?
        .and_then(|v| v.extract::<String>().ok())
        .unwrap_or_else(|| "constant".to_string());
    let channel = d
        .get_item("channel")?
        .and_then(|v| v.extract::<String>().ok())
        .unwrap_or_else(|| "default".to_string());
    Ok(ExtractedSignalPrimitive {
        kind,
        channel,
        start_s: _dict_f32(d, "start_s", 0.0),
        duration_s: _dict_f32(d, "duration_s", 1.0),
        v0: _dict_f32(d, "v0", 0.0),
        v1: _dict_f32(d, "v1", 0.0),
        mean: _dict_f32(d, "mean", 0.0),
        std_dev: _dict_f32(d, "std_dev", 0.0),
        amplitude: _dict_f32(d, "amplitude", 0.0),
        freq_hz: _dict_f32(d, "freq_hz", 0.0),
        slope: _dict_f32(d, "slope", 0.0),
        confidence: _dict_f32(d, "confidence", 0.9),
    })
}

fn _extract_field_prim_arg(item: &Bound<'_, PyAny>) -> PyResult<ExtractedFieldPrimitive> {
    if let Ok(py_prim) = item.extract::<PyExtractedFieldPrimitive>() {
        return Ok(ExtractedFieldPrimitive::from(&py_prim));
    }
    let d = item.downcast::<PyDict>().map_err(|_| {
        pyo3::exceptions::PyTypeError::new_err(
            "field primitives entries must be ExtractedFieldPrimitive or dict",
        )
    })?;
    let kind = d
        .get_item("kind")?
        .and_then(|v| v.extract::<String>().ok())
        .unwrap_or_else(|| "contact_patch".to_string());
    let area = d
        .get_item("area")?
        .and_then(|v| v.extract::<u32>().ok())
        .unwrap_or(4);
    Ok(ExtractedFieldPrimitive {
        kind,
        cx: _dict_f32(d, "cx", 0.0),
        cy: _dict_f32(d, "cy", 0.0),
        w: _dict_f32(d, "w", 2.0),
        h: _dict_f32(d, "h", 2.0),
        area,
        peak_value: _dict_f32(d, "peak_value", 1.0),
        mean_value: _dict_f32(d, "mean_value", 0.8),
        gx: _dict_f32(d, "gx", 0.0),
        gy: _dict_f32(d, "gy", 0.0),
        baseline: _dict_f32(d, "baseline", 0.0),
        confidence: _dict_f32(d, "confidence", 0.9),
    })
}

#[pyfunction]
#[pyo3(signature = (samples, sample_rate_hz=100.0, channel="default", spike_sigma=4.0, min_segment_samples=8, max_events=64))]
pub fn extract_sensory_signals(
    samples: Vec<f32>,
    sample_rate_hz: f32,
    channel: &str,
    spike_sigma: f32,
    min_segment_samples: usize,
    max_events: usize,
) -> PyResult<Vec<PyExtractedSignalPrimitive>> {
    let prims = extract_signal_primitives_rs(
        &samples,
        sample_rate_hz,
        channel,
        spike_sigma,
        min_segment_samples,
        max_events,
    )
    .map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok(prims
        .into_iter()
        .map(PyExtractedSignalPrimitive::from)
        .collect())
}

#[pyfunction]
#[pyo3(signature = (primitives, sample_rate_hz=100.0, total_duration_s=0.0))]
pub fn synthesize_sensory_signals(
    primitives: Vec<Bound<'_, PyAny>>,
    sample_rate_hz: f32,
    total_duration_s: f32,
) -> PyResult<Vec<f32>> {
    let mut parsed = Vec::with_capacity(primitives.len());
    for item in &primitives {
        parsed.push(_extract_signal_prim_arg(item)?);
    }
    synthesize_signal_primitives_rs(&parsed, sample_rate_hz, total_duration_s)
        .map_err(pyo3::exceptions::PyValueError::new_err)
}

#[pyfunction]
pub fn compute_signal_residual(a: Vec<f32>, b: Vec<f32>) -> PyResult<f32> {
    compute_signal_residual_rs(&a, &b).map_err(pyo3::exceptions::PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (values, width, height, threshold_sigma=2.0, min_cells=4, max_patches=32))]
pub fn extract_sensory_field(
    values: Vec<f32>,
    width: usize,
    height: usize,
    threshold_sigma: f32,
    min_cells: usize,
    max_patches: usize,
) -> PyResult<Vec<PyExtractedFieldPrimitive>> {
    let prims = extract_field_primitives_rs(
        &values,
        width,
        height,
        threshold_sigma,
        min_cells,
        max_patches,
    )
    .map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok(prims
        .into_iter()
        .map(PyExtractedFieldPrimitive::from)
        .collect())
}

#[pyfunction]
#[pyo3(signature = (primitives, width, height, baseline=0.0))]
pub fn synthesize_sensory_field(
    primitives: Vec<Bound<'_, PyAny>>,
    width: usize,
    height: usize,
    baseline: f32,
) -> PyResult<Vec<f32>> {
    let mut parsed = Vec::with_capacity(primitives.len());
    for item in &primitives {
        parsed.push(_extract_field_prim_arg(item)?);
    }
    synthesize_field_primitives_rs(&parsed, width, height, baseline)
        .map_err(pyo3::exceptions::PyValueError::new_err)
}

#[pyfunction]
pub fn compute_field_residual(a: Vec<f32>, b: Vec<f32>) -> PyResult<f32> {
    compute_field_residual_rs(&a, &b).map_err(pyo3::exceptions::PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (points, eps=0.5, min_points=3, max_clusters=32))]
pub fn extract_point_clusters(
    points: Vec<(f32, f32, f32)>,
    eps: f32,
    min_points: usize,
    max_clusters: usize,
) -> PyResult<Vec<PyExtractedPointCluster>> {
    let clusters = extract_point_clusters_rs(&points, eps, min_points, max_clusters)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok(clusters
        .into_iter()
        .map(PyExtractedPointCluster::from)
        .collect())
}

#[pyclass(
    name = "ExtractedMotionSegment",
    module = "hbllm_perception_rs",
    get_all
)]
#[derive(Clone)]
pub struct PyExtractedMotionSegment {
    pub kind: String,
    pub start_s: f64,
    pub duration_s: f64,
    pub x0: f64,
    pub y0: f64,
    pub z0: f64,
    pub vx: f64,
    pub vy: f64,
    pub vz: f64,
    pub ax: f64,
    pub ay: f64,
    pub az: f64,
    pub rot0: f64,
    pub omega: f64,
    pub amplitude: f64,
    pub freq_hz: f64,
    pub phase_rad: f64,
    pub axis_x: f64,
    pub axis_y: f64,
    pub radius: f64,
    pub confidence: f64,
}

impl From<ExtractedMotionSegment> for PyExtractedMotionSegment {
    fn from(s: ExtractedMotionSegment) -> Self {
        Self {
            kind: s.kind,
            start_s: s.start_s,
            duration_s: s.duration_s,
            x0: s.x0,
            y0: s.y0,
            z0: s.z0,
            vx: s.vx,
            vy: s.vy,
            vz: s.vz,
            ax: s.ax,
            ay: s.ay,
            az: s.az,
            rot0: s.rot0,
            omega: s.omega,
            amplitude: s.amplitude,
            freq_hz: s.freq_hz,
            phase_rad: s.phase_rad,
            axis_x: s.axis_x,
            axis_y: s.axis_y,
            radius: s.radius,
            confidence: s.confidence,
        }
    }
}

fn _dict_f64(d: &Bound<'_, PyDict>, key: &str, default: f64) -> f64 {
    d.get_item(key)
        .ok()
        .flatten()
        .and_then(|v| v.extract::<f64>().ok())
        .unwrap_or(default)
}

fn _extract_motion_seg_arg(obj: &Bound<'_, PyAny>) -> PyResult<ExtractedMotionSegment> {
    if let Ok(seg) = obj.extract::<PyExtractedMotionSegment>() {
        return Ok(ExtractedMotionSegment {
            kind: seg.kind,
            start_s: seg.start_s,
            duration_s: seg.duration_s,
            x0: seg.x0,
            y0: seg.y0,
            z0: seg.z0,
            vx: seg.vx,
            vy: seg.vy,
            vz: seg.vz,
            ax: seg.ax,
            ay: seg.ay,
            az: seg.az,
            rot0: seg.rot0,
            omega: seg.omega,
            amplitude: seg.amplitude,
            freq_hz: seg.freq_hz,
            phase_rad: seg.phase_rad,
            axis_x: seg.axis_x,
            axis_y: seg.axis_y,
            radius: seg.radius,
            confidence: seg.confidence,
        });
    }
    let d = obj.downcast::<PyDict>().map_err(|_| {
        pyo3::exceptions::PyTypeError::new_err("Expected dict or ExtractedMotionSegment")
    })?;
    let kind = d
        .get_item("kind")?
        .or(d.get_item("op")?)
        .and_then(|v| v.extract::<String>().ok())
        .unwrap_or_else(|| "rest".to_string());
    Ok(ExtractedMotionSegment {
        kind,
        start_s: _dict_f64(d, "start_s", 0.0),
        duration_s: _dict_f64(d, "duration_s", 0.0),
        x0: _dict_f64(d, "x0", 0.0),
        y0: _dict_f64(d, "y0", 0.0),
        z0: _dict_f64(d, "z0", 0.0),
        vx: _dict_f64(d, "vx", 0.0),
        vy: _dict_f64(d, "vy", 0.0),
        vz: _dict_f64(d, "vz", 0.0),
        ax: _dict_f64(d, "ax", 0.0),
        ay: _dict_f64(d, "ay", 0.0),
        az: _dict_f64(d, "az", 0.0),
        rot0: _dict_f64(d, "rot0", 0.0),
        omega: _dict_f64(d, "omega", 0.0),
        amplitude: _dict_f64(d, "amplitude", 0.0),
        freq_hz: _dict_f64(d, "freq_hz", 0.0),
        phase_rad: _dict_f64(d, "phase_rad", 0.0),
        axis_x: _dict_f64(d, "axis_x", 1.0),
        axis_y: _dict_f64(d, "axis_y", 0.0),
        radius: _dict_f64(d, "radius", 0.0),
        confidence: _dict_f64(d, "confidence", 0.9),
    })
}

#[pyfunction]
#[pyo3(signature = (timestamps, xs, ys, zs=None, rots=None, speed_threshold=1.5, accel_threshold=5.0))]
pub fn extract_motion_segments(
    timestamps: Vec<f64>,
    xs: Vec<f64>,
    ys: Vec<f64>,
    zs: Option<Vec<f64>>,
    rots: Option<Vec<f64>>,
    speed_threshold: f64,
    accel_threshold: f64,
) -> PyResult<Vec<PyExtractedMotionSegment>> {
    let n = timestamps.len();
    let zs_vec = zs.unwrap_or_else(|| vec![0.0; n]);
    let rots_vec = rots.unwrap_or_else(|| vec![0.0; n]);
    let segs = extract_motion_segments_rs(
        &timestamps,
        &xs,
        &ys,
        &zs_vec,
        &rots_vec,
        speed_threshold,
        accel_threshold,
    )
    .map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok(segs
        .into_iter()
        .map(PyExtractedMotionSegment::from)
        .collect())
}

#[pyfunction]
pub fn synthesize_motion_track(
    segments: Vec<Bound<'_, PyAny>>,
    timestamps: Vec<f64>,
) -> PyResult<Vec<SynthesizedPose>> {
    let mut parsed = Vec::with_capacity(segments.len());
    for item in &segments {
        parsed.push(_extract_motion_seg_arg(item)?);
    }
    synthesize_motion_track_rs(&parsed, &timestamps)
        .map_err(pyo3::exceptions::PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (orig, recon, spatial_scale=200.0))]
pub fn compute_trajectory_residual(
    orig: Vec<(f64, f64, f64, f64)>,
    recon: Vec<(f64, f64, f64, f64)>,
    spatial_scale: f64,
) -> PyResult<(f64, f64)> {
    compute_trajectory_residual_rs(&orig, &recon, spatial_scale)
        .map_err(pyo3::exceptions::PyValueError::new_err)
}

#[pyclass(name = "SpeechFrame", module = "hbllm_perception_rs")]
#[derive(Clone)]
pub struct PySpeechFrame {
    #[pyo3(get)]
    pub t_s: f32,
    #[pyo3(get)]
    pub rms: f32,
    #[pyo3(get)]
    pub zcr: f32,
    #[pyo3(get)]
    pub low_ratio: f32,
    #[pyo3(get)]
    pub mid_ratio: f32,
    #[pyo3(get)]
    pub high_ratio: f32,
    #[pyo3(get)]
    pub flatness: f32,
    #[pyo3(get)]
    pub flux: f32,
    #[pyo3(get)]
    pub mfcc_cmvn: Vec<f32>,
}

impl From<ExtractedSpeechFrame> for PySpeechFrame {
    fn from(f: ExtractedSpeechFrame) -> Self {
        Self {
            t_s: f.t_s,
            rms: f.rms,
            zcr: f.zcr,
            low_ratio: f.low_ratio,
            mid_ratio: f.mid_ratio,
            high_ratio: f.high_ratio,
            flatness: f.flatness,
            flux: f.flux,
            mfcc_cmvn: f.mfcc_cmvn,
        }
    }
}

#[pymethods]
impl PySpeechFrame {
    pub fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let d = PyDict::new(py);
        d.set_item("t_s", self.t_s)?;
        d.set_item("rms", self.rms)?;
        d.set_item("zcr", self.zcr)?;
        d.set_item("low_ratio", self.low_ratio)?;
        d.set_item("mid_ratio", self.mid_ratio)?;
        d.set_item("high_ratio", self.high_ratio)?;
        d.set_item("flatness", self.flatness)?;
        d.set_item("flux", self.flux)?;
        d.set_item("mfcc_cmvn", &self.mfcc_cmvn)?;
        Ok(d.unbind())
    }
}

#[pyfunction]
#[pyo3(signature = (wav_bytes, noise_suppress=false))]
pub fn extract_speech_frames(
    wav_bytes: &[u8],
    noise_suppress: bool,
) -> PyResult<Vec<PySpeechFrame>> {
    let frames = extract_speech_frames_from_wav_opts(wav_bytes, noise_suppress)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok(frames.into_iter().map(PySpeechFrame::from).collect())
}

#[pyfunction]
#[pyo3(signature = (seq_a, seq_b, band_ratio=0.30))]
pub fn dtw_speech_distance(
    seq_a: Vec<Vec<f32>>,
    seq_b: Vec<Vec<f32>>,
    band_ratio: f32,
) -> PyResult<f32> {
    dtw_speech_distance_rs(&seq_a, &seq_b, band_ratio)
        .map_err(pyo3::exceptions::PyValueError::new_err)
}

#[pyfunction]
pub fn subsequence_dtw_best_match(
    utterance: Vec<Vec<f32>>,
    template: Vec<Vec<f32>>,
) -> PyResult<(f32, usize, usize)> {
    subsequence_dtw_best_match_rs(&utterance, &template)
        .map_err(pyo3::exceptions::PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (tokens, sample_rate=16000, f0_hz=135.0, phone_duration_s=0.075))]
pub fn synthesize_articulatory_speech(
    py: Python<'_>,
    tokens: Vec<String>,
    sample_rate: u32,
    f0_hz: f32,
    phone_duration_s: f32,
) -> PyResult<Py<PyBytes>> {
    let wav = synthesize_articulatory_wav(&tokens, sample_rate, f0_hz, phone_duration_s)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok(PyBytes::new(py, &wav).unbind())
}

fn vad_segment_to_pydict(py: Python<'_>, seg: VadSegment) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("start_s", seg.start_s)?;
    d.set_item("end_s", seg.end_s)?;
    d.set_item("peak_rms", seg.peak_rms)?;
    d.set_item("mean_rms", seg.mean_rms)?;
    d.set_item("wav_bytes", PyBytes::new(py, &seg.wav_bytes))?;
    Ok(d.unbind())
}

#[pyclass(name = "StreamingSpeechVad", module = "hbllm_perception_rs")]
pub struct PyStreamingSpeechVad {
    inner: Mutex<StreamingSpeechVad>,
}

#[pymethods]
impl PyStreamingSpeechVad {
    #[new]
    #[pyo3(signature = (
        sample_rate=16000,
        frame_ms=20,
        energy_threshold=0.015,
        min_speech_frames=6,
        silence_hangover_frames=12,
        pre_roll_frames=4,
        max_utterance_s=8.0
    ))]
    pub fn new(
        sample_rate: u32,
        frame_ms: usize,
        energy_threshold: f32,
        min_speech_frames: usize,
        silence_hangover_frames: usize,
        pre_roll_frames: usize,
        max_utterance_s: f32,
    ) -> PyResult<Self> {
        let inner = StreamingSpeechVad::new(
            sample_rate,
            frame_ms,
            energy_threshold,
            min_speech_frames,
            silence_hangover_frames,
            pre_roll_frames,
            max_utterance_s,
        )
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
        Ok(Self {
            inner: Mutex::new(inner),
        })
    }

    pub fn push_pcm_bytes(&self, py: Python<'_>, pcm_bytes: &[u8]) -> PyResult<Vec<Py<PyDict>>> {
        let segs = {
            let mut lock = self.inner.lock().unwrap();
            lock.push_pcm_i16(pcm_bytes)
                .map_err(pyo3::exceptions::PyValueError::new_err)?
        };
        segs.into_iter()
            .map(|s| vad_segment_to_pydict(py, s))
            .collect()
    }

    pub fn flush(&self, py: Python<'_>) -> PyResult<Option<Py<PyDict>>> {
        let seg_opt = {
            let mut lock = self.inner.lock().unwrap();
            lock.flush()
                .map_err(pyo3::exceptions::PyValueError::new_err)?
        };
        match seg_opt {
            Some(seg) => Ok(Some(vad_segment_to_pydict(py, seg)?)),
            None => Ok(None),
        }
    }

    pub fn reset(&self) {
        let mut lock = self.inner.lock().unwrap();
        lock.reset();
    }

    pub fn is_speaking(&self) -> bool {
        let lock = self.inner.lock().unwrap();
        lock.is_speaking()
    }

    pub fn noise_floor_rms(&self) -> f32 {
        let lock = self.inner.lock().unwrap();
        lock.noise_floor_rms()
    }

    pub fn total_samples_seen(&self) -> u64 {
        let lock = self.inner.lock().unwrap();
        lock.total_samples_seen()
    }
}

#[pyfunction]
#[pyo3(signature = (text, sample_rate=16000, f0_hz=135.0, phone_duration_s=0.075))]
pub fn synthesize_text_speech(
    py: Python<'_>,
    text: &str,
    sample_rate: u32,
    f0_hz: f32,
    phone_duration_s: f32,
) -> PyResult<Py<PyBytes>> {
    let wav = synthesize_text_wav(text, sample_rate, f0_hz, phone_duration_s)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok(PyBytes::new(py, &wav).unbind())
}

#[pymodule]
fn hbllm_perception_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyVisionEngine>()?;
    m.add_class::<PyChangeDetector>()?;
    m.add_class::<PyExtractedPrimitive>()?;
    m.add_class::<PyExtractedAudioPrimitive>()?;
    m.add_class::<PyExtractedSignalPrimitive>()?;
    m.add_class::<PyExtractedFieldPrimitive>()?;
    m.add_class::<PyExtractedPointCluster>()?;
    m.add_class::<PyExtractedMotionSegment>()?;
    m.add_class::<PyExtractedVisualRegion>()?;
    m.add_class::<PyVisualPatchDescriptor>()?;
    m.add_class::<PySpeechFrame>()?;
    m.add_class::<PyStreamingSpeechVad>()?;
    m.add_function(wrap_pyfunction!(extract_visual_primitives, m)?)?;
    m.add_function(wrap_pyfunction!(extract_visual_descriptor, m)?)?;
    m.add_function(wrap_pyfunction!(extract_natural_visual_regions, m)?)?;
    m.add_function(wrap_pyfunction!(extract_multiscale_patch_descriptors, m)?)?;
    m.add_function(wrap_pyfunction!(match_multiscale_patch_bags, m)?)?;
    m.add_function(wrap_pyfunction!(extract_speech_frames, m)?)?;
    m.add_function(wrap_pyfunction!(dtw_speech_distance, m)?)?;
    m.add_function(wrap_pyfunction!(subsequence_dtw_best_match, m)?)?;
    m.add_function(wrap_pyfunction!(synthesize_articulatory_speech, m)?)?;
    m.add_function(wrap_pyfunction!(synthesize_text_speech, m)?)?;
    m.add_function(wrap_pyfunction!(compute_image_residual, m)?)?;
    m.add_function(wrap_pyfunction!(extract_audio_primitives, m)?)?;
    m.add_function(wrap_pyfunction!(synthesize_audio_primitives, m)?)?;
    m.add_function(wrap_pyfunction!(compute_audio_residual, m)?)?;
    m.add_function(wrap_pyfunction!(compute_segmented_audio_residuals, m)?)?;
    m.add_function(wrap_pyfunction!(compute_audio_temporal_alignment, m)?)?;
    m.add_function(wrap_pyfunction!(extract_audio_window_signature, m)?)?;
    m.add_function(wrap_pyfunction!(extract_residual_audio_primitives, m)?)?;
    m.add_function(wrap_pyfunction!(extract_sensory_signals, m)?)?;
    m.add_function(wrap_pyfunction!(synthesize_sensory_signals, m)?)?;
    m.add_function(wrap_pyfunction!(compute_signal_residual, m)?)?;
    m.add_function(wrap_pyfunction!(extract_sensory_field, m)?)?;
    m.add_function(wrap_pyfunction!(synthesize_sensory_field, m)?)?;
    m.add_function(wrap_pyfunction!(compute_field_residual, m)?)?;
    m.add_function(wrap_pyfunction!(extract_point_clusters, m)?)?;
    m.add_function(wrap_pyfunction!(extract_motion_segments, m)?)?;
    m.add_function(wrap_pyfunction!(synthesize_motion_track, m)?)?;
    m.add_function(wrap_pyfunction!(compute_trajectory_residual, m)?)?;
    Ok(())
}
