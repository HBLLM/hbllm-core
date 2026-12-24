//! Thin PyO3/numpy bindings for `hbllm_compute`.
//!
//! Performs type conversion, argument validation, GIL release, and exception
//! translation only. All computation lives in `crate::engine` and `crate::kernels`.

use crate::engine::UniversalEngineCore;
use crate::kernels;
use numpy::ndarray::Array2;
use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

type LifStepOutput<'py> = (
    Bound<'py, PyArray2<i32>>,
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<i32>>,
);

#[pyclass]
pub struct UniversalEngine {
    inner: UniversalEngineCore,
    #[pyo3(get)]
    pub arch: String,
}

#[pymethods]
impl UniversalEngine {
    #[new]
    fn new() -> Self {
        let inner = UniversalEngineCore::new();
        let arch = inner.arch.clone();
        Self { inner, arch }
    }

    fn dequantize_4bit_simd<'py>(
        &self,
        py: Python<'py>,
        packed: PyReadonlyArray2<'py, u8>,
        scale: PyReadonlyArray2<'py, f32>,
        bias: PyReadonlyArray2<'py, f32>,
        group_size: usize,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let packed = packed.as_array();
        let scale = scale.as_array();
        let bias = bias.as_array();
        let (out_features, packed_in) = (packed.shape()[0], packed.shape()[1]);
        let scale_cols = scale.shape()[1];
        let bias_cols = bias.shape()[1];
        let packed_own = packed.as_standard_layout().to_owned();
        let scale_own = scale.as_standard_layout().to_owned();
        let bias_own = bias.as_standard_layout().to_owned();

        let out = py
            .allow_threads(|| {
                self.inner.dequantize_4bit(
                    packed_own.as_slice().unwrap_or(&[]),
                    out_features,
                    packed_in,
                    scale_own.as_slice().unwrap_or(&[]),
                    scale_cols,
                    bias_own.as_slice().unwrap_or(&[]),
                    bias_cols,
                    group_size,
                )
            })
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        Ok(PyArray1::from_vec(py, out))
    }

    fn gemv_4bit_simd<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray1<'py, f32>,
        packed: PyReadonlyArray2<'py, u8>,
        scale: PyReadonlyArray2<'py, f32>,
        bias: PyReadonlyArray2<'py, f32>,
        group_size: usize,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let x = x.as_array();
        let packed = packed.as_array();
        let scale = scale.as_array();
        let bias = bias.as_array();
        let (out_features, packed_in) = (packed.shape()[0], packed.shape()[1]);
        let scale_cols = scale.shape()[1];
        let bias_cols = bias.shape()[1];
        let x_own = x.as_standard_layout().to_owned();
        let packed_own = packed.as_standard_layout().to_owned();
        let scale_own = scale.as_standard_layout().to_owned();
        let bias_own = bias.as_standard_layout().to_owned();

        let out = py
            .allow_threads(|| {
                self.inner.gemv_4bit(
                    x_own.as_slice().unwrap_or(&[]),
                    packed_own.as_slice().unwrap_or(&[]),
                    out_features,
                    packed_in,
                    scale_own.as_slice().unwrap_or(&[]),
                    scale_cols,
                    bias_own.as_slice().unwrap_or(&[]),
                    bias_cols,
                    group_size,
                )
            })
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        Ok(PyArray1::from_vec(py, out))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn snn_step_lif_simd<'py>(
        &self,
        py: Python<'py>,
        membrane: PyReadonlyArray2<'py, f32>,
        refractory: PyReadonlyArray2<'py, i32>,
        current_input: PyReadonlyArray2<'py, f32>,
        v_thresh: f32,
        v_reset: f32,
        decay: f32,
        refractory_steps: i32,
    ) -> PyResult<LifStepOutput<'py>> {
        snn_step_lif_simd(
            py,
            membrane,
            refractory,
            current_input,
            v_thresh,
            v_reset,
            decay,
            refractory_steps,
        )
    }

    pub fn forecast_hazard_density_simd<'py>(
        &self,
        py: Python<'py>,
        height: usize,
        width: usize,
        tracks: Vec<(i32, i32, i32, i32)>,
        horizon_steps: usize,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        forecast_hazard_density_simd(py, height, width, tracks, horizon_steps)
    }

    pub fn causal_attribution_simd(
        &self,
        factual_vals: Vec<f32>,
        cf_vals: Vec<f32>,
        weights: Vec<f32>,
    ) -> PyResult<(f32, f32)> {
        causal_attribution_simd(factual_vals, cf_vals, weights)
    }

    pub fn fast_astar_search(
        &self,
        height: usize,
        width: usize,
        start: (usize, usize),
        goal: (usize, usize),
        barriers: Vec<(usize, usize)>,
    ) -> PyResult<Option<Vec<(usize, usize)>>> {
        Ok(fast_astar_search(height, width, start, goal, barriers))
    }

    pub fn bitboard_simulate_rollout(
        &self,
        height: usize,
        width: usize,
        start: (usize, usize),
        goal: (usize, usize),
        barriers: Vec<(usize, usize)>,
        action_deltas: Vec<(isize, isize)>,
    ) -> PyResult<(bool, usize, (usize, usize))> {
        Ok(bitboard_simulate_rollout(
            height,
            width,
            start,
            goal,
            barriers,
            action_deltas,
        ))
    }

    pub fn kuramoto_phase_step_simd(
        &self,
        phases: Vec<f32>,
        omegas: Vec<f32>,
        proximity_matrix: Vec<Vec<f32>>,
        coupling_k: f32,
        dt: f32,
    ) -> PyResult<Vec<f32>> {
        Ok(kuramoto_phase_step_simd(
            phases,
            omegas,
            proximity_matrix,
            coupling_k,
            dt,
        ))
    }

    pub fn grid_cell_path_integrate_simd(
        &self,
        phases_x: Vec<f32>,
        phases_y: Vec<f32>,
        wavelengths: Vec<f32>,
        delta_r: f32,
        delta_c: f32,
    ) -> PyResult<(Vec<f32>, Vec<f32>)> {
        Ok(grid_cell_path_integrate_simd(
            phases_x,
            phases_y,
            wavelengths,
            delta_r,
            delta_c,
        ))
    }
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn snn_step_lif_simd<'py>(
    py: Python<'py>,
    membrane: PyReadonlyArray2<'py, f32>,
    refractory: PyReadonlyArray2<'py, i32>,
    current_input: PyReadonlyArray2<'py, f32>,
    v_thresh: f32,
    v_reset: f32,
    decay: f32,
    refractory_steps: i32,
) -> PyResult<LifStepOutput<'py>> {
    let mem = membrane.as_array();
    let ref_arr = refractory.as_array();
    let inp = current_input.as_array();
    let shape = mem.shape();
    if ref_arr.shape() != shape || inp.shape() != shape {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "membrane, refractory, and current_input must have identical shapes",
        ));
    }
    let (h, w) = (shape[0], shape[1]);
    let mem_owned = mem.as_standard_layout().to_owned();
    let ref_owned = ref_arr.as_standard_layout().to_owned();
    let inp_owned = inp.as_standard_layout().to_owned();

    let res = py
        .allow_threads(|| {
            kernels::snn_step_lif_core(
                h,
                w,
                mem_owned.as_slice().unwrap_or(&[]),
                ref_owned.as_slice().unwrap_or(&[]),
                inp_owned.as_slice().unwrap_or(&[]),
                v_thresh,
                v_reset,
                decay,
                refractory_steps,
            )
        })
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    let spikes_arr = Array2::from_shape_vec((res.height, res.width), res.spikes)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("Shape error: {}", e)))?;
    let mem_arr = Array2::from_shape_vec((res.height, res.width), res.membrane)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("Shape error: {}", e)))?;
    let ref_arr_out = Array2::from_shape_vec((res.height, res.width), res.refractory)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("Shape error: {}", e)))?;

    Ok((
        PyArray2::from_owned_array(py, spikes_arr),
        PyArray2::from_owned_array(py, mem_arr),
        PyArray2::from_owned_array(py, ref_arr_out),
    ))
}

#[pyfunction]
pub fn forecast_hazard_density_simd<'py>(
    py: Python<'py>,
    height: usize,
    width: usize,
    tracks: Vec<(i32, i32, i32, i32)>,
    horizon_steps: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let density = py
        .allow_threads(|| {
            kernels::forecast_hazard_density_core(height, width, &tracks, horizon_steps)
        })
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    let arr = Array2::from_shape_vec((height, width), density)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("Shape error: {}", e)))?;
    Ok(PyArray2::from_owned_array(py, arr))
}

#[pyfunction]
pub fn causal_attribution_simd(
    factual_vals: Vec<f32>,
    cf_vals: Vec<f32>,
    weights: Vec<f32>,
) -> PyResult<(f32, f32)> {
    kernels::causal_attribution_core(&factual_vals, &cf_vals, &weights)
        .map_err(pyo3::exceptions::PyValueError::new_err)
}

#[pyfunction]
pub fn fast_astar_search(
    height: usize,
    width: usize,
    start: (usize, usize),
    goal: (usize, usize),
    barriers: Vec<(usize, usize)>,
) -> Option<Vec<(usize, usize)>> {
    kernels::fast_astar_search_core(height, width, start, goal, &barriers)
}

#[pyfunction]
pub fn bitboard_simulate_rollout(
    height: usize,
    width: usize,
    start: (usize, usize),
    goal: (usize, usize),
    barriers: Vec<(usize, usize)>,
    action_deltas: Vec<(isize, isize)>,
) -> (bool, usize, (usize, usize)) {
    kernels::bitboard_simulate_rollout_core(height, width, start, goal, &barriers, &action_deltas)
}

#[pyfunction]
pub fn kuramoto_phase_step_simd(
    phases: Vec<f32>,
    omegas: Vec<f32>,
    proximity_matrix: Vec<Vec<f32>>,
    coupling_k: f32,
    dt: f32,
) -> Vec<f32> {
    kernels::kuramoto_phase_step_core(&phases, &omegas, &proximity_matrix, coupling_k, dt)
}

#[pyfunction]
pub fn grid_cell_path_integrate_simd(
    phases_x: Vec<f32>,
    phases_y: Vec<f32>,
    wavelengths: Vec<f32>,
    delta_r: f32,
    delta_c: f32,
) -> (Vec<f32>, Vec<f32>) {
    kernels::grid_cell_path_integrate_core(&phases_x, &phases_y, &wavelengths, delta_r, delta_c)
}

#[pyfunction]
#[pyo3(signature = (patch_ch, delta_patch, scalars, syn_patch, syn_delta, syn_kin, syn_bias, init_v=None, decay=0.65, num_steps=4, threshold=0.85))]
#[allow(clippy::too_many_arguments)]
pub fn snn_patch_forward_simd(
    patch_ch: Vec<u8>,
    delta_patch: Vec<f32>,
    scalars: Vec<f32>,
    syn_patch: Vec<f32>,
    syn_delta: Vec<f32>,
    syn_kin: Vec<f32>,
    syn_bias: Vec<f32>,
    init_v: Option<Vec<f32>>,
    decay: f32,
    num_steps: usize,
    threshold: f32,
) -> PyResult<(Vec<f32>, Vec<f32>)> {
    kernels::snn_patch_forward_core(
        &patch_ch,
        &delta_patch,
        &scalars,
        &syn_patch,
        &syn_delta,
        &syn_kin,
        &syn_bias,
        init_v.as_deref(),
        decay,
        num_steps,
        threshold,
    )
    .map_err(PyErr::new::<pyo3::exceptions::PyValueError, _>)
}

#[pyfunction]
#[pyo3(signature = (features, weights, bias, init_v=None, decay=0.65, num_steps=4, threshold=0.85))]
pub fn snn_continuous_encode_simd(
    features: Vec<f32>,
    weights: Vec<f32>,
    bias: Vec<f32>,
    init_v: Option<Vec<f32>>,
    decay: f32,
    num_steps: usize,
    threshold: f32,
) -> PyResult<(Vec<f32>, Vec<f32>)> {
    kernels::snn_continuous_encode_core(
        &features,
        &weights,
        &bias,
        init_v.as_deref(),
        decay,
        num_steps,
        threshold,
    )
    .map_err(PyErr::new::<pyo3::exceptions::PyValueError, _>)
}

#[pyfunction]
#[pyo3(signature = (traces, dt_sec, tau_sec, fired_indices, spike_gain=1.0, prune_floor=0.05))]
pub fn snn_eligibility_step_simd(
    traces: Vec<f32>,
    dt_sec: f32,
    tau_sec: f32,
    fired_indices: Vec<usize>,
    spike_gain: f32,
    prune_floor: f32,
) -> PyResult<Vec<f32>> {
    kernels::snn_eligibility_step_core(
        traces,
        dt_sec,
        tau_sec,
        &fired_indices,
        spike_gain,
        prune_floor,
    )
    .map_err(PyErr::new::<pyo3::exceptions::PyValueError, _>)
}

#[pyfunction]
#[pyo3(signature = (query_tokens, doc_offsets, doc_tokens, doc_weights, top_k=24, lateral_inhibition=0.2, threshold=0.05))]
pub fn snn_sparse_wta_topk(
    query_tokens: Vec<u64>,
    doc_offsets: Vec<usize>,
    doc_tokens: Vec<u64>,
    doc_weights: Vec<f32>,
    top_k: usize,
    lateral_inhibition: f32,
    threshold: f32,
) -> PyResult<Vec<(usize, f32)>> {
    kernels::snn_sparse_wta_topk_core(
        &query_tokens,
        &doc_offsets,
        &doc_tokens,
        &doc_weights,
        top_k,
        lateral_inhibition,
        threshold,
    )
    .map_err(PyErr::new::<pyo3::exceptions::PyValueError, _>)
}

#[pymodule]
fn hbllm_compute(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<UniversalEngine>()?;
    m.add_function(wrap_pyfunction!(snn_step_lif_simd, m)?)?;
    m.add_function(wrap_pyfunction!(snn_patch_forward_simd, m)?)?;
    m.add_function(wrap_pyfunction!(snn_continuous_encode_simd, m)?)?;
    m.add_function(wrap_pyfunction!(snn_eligibility_step_simd, m)?)?;
    m.add_function(wrap_pyfunction!(snn_sparse_wta_topk, m)?)?;
    m.add_function(wrap_pyfunction!(forecast_hazard_density_simd, m)?)?;
    m.add_function(wrap_pyfunction!(causal_attribution_simd, m)?)?;
    m.add_function(wrap_pyfunction!(fast_astar_search, m)?)?;
    m.add_function(wrap_pyfunction!(bitboard_simulate_rollout, m)?)?;
    m.add_function(wrap_pyfunction!(kuramoto_phase_step_simd, m)?)?;
    m.add_function(wrap_pyfunction!(grid_cell_path_integrate_simd, m)?)?;
    Ok(())
}
