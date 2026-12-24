//! Pure-Rust SIMD, SNN, spatial, causal, and planning kernels for `hbllm_compute`.
//!
//! Zero PyO3, zero `numpy`, zero Python dependencies. Callable directly from
//! standalone Rust binaries, mobile targets, and tests compiled with
//! `--no-default-features`.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet};

/// Output of a 2D Leaky Integrate-and-Fire (LIF) step:
/// `(spikes, new_membrane, new_refractory)` in row-major order.
#[derive(Clone, Debug, PartialEq)]
pub struct LifStepResult {
    pub height: usize,
    pub width: usize,
    pub spikes: Vec<i32>,
    pub membrane: Vec<f32>,
    pub refractory: Vec<i32>,
}

/// Pure-Rust vectorized Leaky Integrate-and-Fire (LIF) membrane update.
#[allow(clippy::too_many_arguments)]
pub fn snn_step_lif_core(
    height: usize,
    width: usize,
    membrane: &[f32],
    refractory: &[i32],
    current_input: &[f32],
    v_thresh: f32,
    v_reset: f32,
    decay: f32,
    refractory_steps: i32,
) -> Result<LifStepResult, &'static str> {
    let total = height.checked_mul(width).ok_or("height * width overflow")?;
    if membrane.len() != total || refractory.len() != total || current_input.len() != total {
        return Err("membrane, refractory, and current_input must match height * width");
    }

    let mut spikes = vec![0i32; total];
    let mut new_mem = vec![0.0f32; total];
    let mut new_ref = vec![0i32; total];

    for (i, ((&m_in, &r_in), &cur_in)) in membrane
        .iter()
        .zip(refractory.iter())
        .zip(current_input.iter())
        .enumerate()
    {
        let mut m = m_in;
        let mut r = r_in;
        let mut spk = 0i32;

        if r <= 0 {
            m = m * decay + cur_in;
            if m >= v_thresh {
                spk = 1;
                m = v_reset;
                r = refractory_steps;
            }
        }
        if r > 0 {
            r -= 1;
        }

        spikes[i] = spk;
        new_mem[i] = m;
        new_ref[i] = r;
    }

    Ok(LifStepResult {
        height,
        width,
        spikes,
        membrane: new_mem,
        refractory: new_ref,
    })
}

/// Pure-Rust kinematic limit-cycle hazard density projection with border reflection.
pub fn forecast_hazard_density_core(
    height: usize,
    width: usize,
    tracks: &[(i32, i32, i32, i32)],
    horizon_steps: usize,
) -> Result<Vec<f32>, &'static str> {
    if height == 0 || width == 0 {
        return Err("height and width must be > 0");
    }
    let total = height.checked_mul(width).ok_or("height * width overflow")?;
    let mut density = vec![0.0f32; total];

    for &(cur_r, cur_c, mut vr, mut vc) in tracks {
        if vr == 0 && vc == 0 {
            continue;
        }
        let mut r = cur_r;
        let mut c = cur_c;

        for step in 1..=horizon_steps {
            r += vr;
            c += vc;

            if r < 0 || r >= height as i32 {
                vr = -vr;
                r = r.clamp(0, height as i32 - 1);
            }
            if c < 0 || c >= width as i32 {
                vc = -vc;
                c = c.clamp(0, width as i32 - 1);
            }

            let weight = 1.0f32 / (1.0f32 + 0.1f32 * (step as f32));
            let idx = (r as usize) * width + (c as usize);
            density[idx] += weight;
        }
    }

    let max_d = density.iter().copied().fold(0.0f32, f32::max);
    if max_d > 0.0 {
        for val in &mut density {
            *val /= max_d;
        }
    }

    Ok(density)
}

/// Pure-Rust probability of necessity (PN) and sufficiency (PS) calculation.
pub fn causal_attribution_core(
    factual_vals: &[f32],
    cf_vals: &[f32],
    weights: &[f32],
) -> Result<(f32, f32), &'static str> {
    let n = factual_vals.len();
    if n == 0 || cf_vals.len() != n || weights.len() != n {
        return Err("Vectors must have non-zero identical lengths");
    }

    let mut diff_sum = 0.0f32;
    let mut total_weight = 0.0f32;
    for i in 0..n {
        diff_sum += (factual_vals[i] - cf_vals[i]).abs() * weights[i];
        total_weight += weights[i];
    }

    let norm_diff = if total_weight > 0.0 {
        diff_sum / total_weight
    } else {
        0.0
    };
    let clamped = norm_diff.clamp(0.0, 1.0);
    Ok((clamped, clamped))
}

#[derive(Copy, Clone, Eq, PartialEq)]
struct AStarState {
    cost: usize,
    pos: usize,
}

impl Ord for AStarState {
    fn cmp(&self, other: &Self) -> Ordering {
        other.cost.cmp(&self.cost)
    }
}

impl PartialOrd for AStarState {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Fast pure-Rust A* grid search.
pub fn fast_astar_search_core(
    height: usize,
    width: usize,
    start: (usize, usize),
    goal: (usize, usize),
    barriers: &[(usize, usize)],
) -> Option<Vec<(usize, usize)>> {
    if height == 0 || width == 0 {
        return None;
    }
    if start.0 >= height || start.1 >= width || goal.0 >= height || goal.1 >= width {
        return None;
    }
    let total = height * width;
    let mut barrier_grid = vec![false; total];
    for &(r, c) in barriers {
        if r < height && c < width {
            barrier_grid[r * width + c] = true;
        }
    }
    if barrier_grid[start.0 * width + start.1] || barrier_grid[goal.0 * width + goal.1] {
        return None;
    }
    if start == goal {
        return Some(vec![start]);
    }

    let start_idx = start.0 * width + start.1;
    let goal_idx = goal.0 * width + goal.1;
    let mut dist = vec![usize::MAX; total];
    let mut parent = vec![usize::MAX; total];
    let mut heap = BinaryHeap::new();

    dist[start_idx] = 0;
    heap.push(AStarState {
        cost: start.0.abs_diff(goal.0) + start.1.abs_diff(goal.1),
        pos: start_idx,
    });

    let dr: [isize; 4] = [-1, 1, 0, 0];
    let dc: [isize; 4] = [0, 0, -1, 1];

    while let Some(AStarState { cost: _, pos }) = heap.pop() {
        if pos == goal_idx {
            let mut path = Vec::new();
            let mut curr = goal_idx;
            while curr != usize::MAX {
                path.push((curr / width, curr % width));
                curr = parent[curr];
            }
            path.reverse();
            return Some(path);
        }

        let r = (pos / width) as isize;
        let c = (pos % width) as isize;
        let d = dist[pos];

        for i in 0..4 {
            let nr = r + dr[i];
            let nc = c + dc[i];
            if nr >= 0 && nr < height as isize && nc >= 0 && nc < width as isize {
                let n_idx = (nr as usize) * width + (nc as usize);
                if !barrier_grid[n_idx] && d + 1 < dist[n_idx] {
                    dist[n_idx] = d + 1;
                    parent[n_idx] = pos;
                    let h = (nr as usize).abs_diff(goal.0) + (nc as usize).abs_diff(goal.1);
                    heap.push(AStarState {
                        cost: d + 1 + h,
                        pos: n_idx,
                    });
                }
            }
        }
    }

    None
}

/// Pure-Rust spatial rollout simulation for MCTS.
pub fn bitboard_simulate_rollout_core(
    height: usize,
    width: usize,
    start: (usize, usize),
    goal: (usize, usize),
    barriers: &[(usize, usize)],
    action_deltas: &[(isize, isize)],
) -> (bool, usize, (usize, usize)) {
    if height == 0 || width == 0 {
        return (false, 0, start);
    }
    let total = height * width;
    let mut barrier_grid = vec![false; total];
    for &(r, c) in barriers {
        if r < height && c < width {
            barrier_grid[r * width + c] = true;
        }
    }

    let mut curr_r = start.0 as isize;
    let mut curr_c = start.1 as isize;

    if (curr_r as usize, curr_c as usize) == goal {
        return (true, 0, goal);
    }

    for (step, &(dr, dc)) in action_deltas.iter().enumerate() {
        let nr = curr_r + dr;
        let nc = curr_c + dc;
        if nr >= 0 && nr < height as isize && nc >= 0 && nc < width as isize {
            let n_idx = (nr as usize) * width + (nc as usize);
            if !barrier_grid[n_idx] {
                curr_r = nr;
                curr_c = nc;
            }
        }
        if (curr_r as usize, curr_c as usize) == goal {
            return (true, step + 1, goal);
        }
    }

    (
        false,
        action_deltas.len(),
        (curr_r as usize, curr_c as usize),
    )
}

/// Pure-Rust Kuramoto phase synchronization step.
pub fn kuramoto_phase_step_core(
    phases: &[f32],
    omegas: &[f32],
    proximity_matrix: &[Vec<f32>],
    coupling_k: f32,
    dt: f32,
) -> Vec<f32> {
    let n = phases.len();
    if n <= 1 {
        return phases.to_vec();
    }
    let two_pi = 2.0 * std::f32::consts::PI;
    let k_scaled = coupling_k / ((n - 1) as f32).max(1.0);

    let mut new_phases = vec![0.0f32; n];
    for (i, &phi_i) in phases.iter().enumerate().take(n) {
        let mut coupling_sum = 0.0f32;
        let row_prox = proximity_matrix.get(i);
        for (j, &phi_j) in phases.iter().enumerate().take(n) {
            if i != j {
                let weight = row_prox.and_then(|r| r.get(j)).copied().unwrap_or(1.0);
                coupling_sum += weight * (phi_j - phi_i).sin();
            }
        }
        let omega_i = omegas.get(i).copied().unwrap_or(0.0);
        let p = (phi_i + (omega_i + k_scaled * coupling_sum) * dt) % two_pi;
        new_phases[i] = if p < 0.0 { p + two_pi } else { p };
    }
    new_phases
}

/// Pure-Rust continuous attractor multi-scale grid cell path integration step.
pub fn grid_cell_path_integrate_core(
    phases_x: &[f32],
    phases_y: &[f32],
    wavelengths: &[f32],
    delta_r: f32,
    delta_c: f32,
) -> (Vec<f32>, Vec<f32>) {
    let n = phases_x.len().min(phases_y.len());
    let two_pi = 2.0 * std::f32::consts::PI;
    let mut out_x = vec![0.0f32; n];
    let mut out_y = vec![0.0f32; n];

    for i in 0..n {
        let wl = wavelengths.get(i).copied().unwrap_or(3.0).max(0.01);
        let k = two_pi / wl;
        let px = (phases_x[i] + k * delta_c) % two_pi;
        out_x[i] = if px < 0.0 { px + two_pi } else { px };
        let py = (phases_y[i] + k * delta_r) % two_pi;
        out_y[i] = if py < 0.0 { py + two_pi } else { py };
    }
    (out_x, out_y)
}

fn lif_integrate_and_normalize(
    currents: &[f64],
    init_v: Option<&[f32]>,
    decay: f32,
    num_steps: usize,
    threshold: f32,
) -> (Vec<f32>, Vec<f32>) {
    let m_dim = currents.len();
    let mut v: Vec<f64> = match init_v {
        Some(iv) => iv.iter().map(|&x| x as f64).collect(),
        None => vec![0.0f64; m_dim],
    };
    let mut rate = vec![0.0f64; m_dim];
    let step_inv = 1.0f64 / (num_steps as f64);
    let decay_f = decay as f64;
    let thresh_f = threshold as f64;

    for _ in 0..num_steps {
        for m in 0..m_dim {
            v[m] = decay_f * v[m] + 0.35 * currents[m];
            if v[m] >= thresh_f {
                rate[m] += step_inv;
                v[m] -= thresh_f;
            }
        }
    }

    let raw: Vec<f64> = (0..m_dim)
        .map(|m| 0.6 * rate[m] + 0.4 * v[m].tanh())
        .collect();
    let mean = raw.iter().sum::<f64>() / (m_dim as f64);
    let var = raw.iter().map(|r| (r - mean) * (r - mean)).sum::<f64>() / (m_dim as f64);
    let std = (var + 1e-5f64).sqrt();
    let normed = raw
        .iter()
        .map(|r| ((r - mean) / std).tanh() as f32)
        .collect();
    let final_v = v.iter().map(|&val| val as f32).collect();
    (normed, final_v)
}

/// Pure-Rust 5x5x4 patch + delta + kinematic scalar spiking LIF forward pass.
#[allow(clippy::too_many_arguments)]
pub fn snn_patch_forward_core(
    patch_ch: &[u8],
    delta_patch: &[f32],
    scalars: &[f32],
    syn_patch: &[f32],
    syn_delta: &[f32],
    syn_kin: &[f32],
    syn_bias: &[f32],
    init_v: Option<&[f32]>,
    decay: f32,
    num_steps: usize,
    threshold: f32,
) -> Result<(Vec<f32>, Vec<f32>), &'static str> {
    let m_dim = syn_bias.len();
    if m_dim == 0 {
        return Err("syn_bias must not be empty");
    }
    if patch_ch.len() != 25 || delta_patch.len() != 25 {
        return Err("patch_ch and delta_patch must have length 25 (5x5)");
    }
    if syn_patch.len() != m_dim * 100 || syn_delta.len() != m_dim * 25 {
        return Err("syn_patch/syn_delta size mismatch with syn_bias");
    }
    let s_dim = scalars.len();
    if syn_kin.len() != m_dim * s_dim {
        return Err("syn_kin length must equal len(syn_bias) * len(scalars)");
    }
    if num_steps == 0 || !(0.0..=1.0).contains(&decay) || threshold <= 0.0 {
        return Err("num_steps >= 1, 0 <= decay <= 1, and threshold > 0 required");
    }
    if let Some(iv) = init_v {
        if iv.len() != m_dim {
            return Err("init_v length must match len(syn_bias)");
        }
    }
    for &ch in patch_ch {
        if ch >= 4 {
            return Err("patch_ch channel index must be < 4");
        }
    }

    let mut currents = vec![0.0f64; m_dim];
    for m in 0..m_dim {
        let mut acc = syn_bias[m] as f64;
        let sp_base = m * 100;
        let sd_base = m * 25;
        let sk_base = m * s_dim;
        for idx25 in 0..25 {
            let ch = patch_ch[idx25] as usize;
            acc += syn_patch[sp_base + idx25 * 4 + ch] as f64;
            let d_val = delta_patch[idx25] as f64;
            if d_val != 0.0 {
                acc += (syn_delta[sd_base + idx25] as f64) * d_val;
            }
        }
        for idx in 0..s_dim {
            acc += (syn_kin[sk_base + idx] as f64) * (scalars[idx] as f64);
        }
        currents[m] = acc;
    }

    Ok(lif_integrate_and_normalize(
        &currents, init_v, decay, num_steps, threshold,
    ))
}

/// Pure-Rust continuous vector spiking LIF encoder with persistent traces.
pub fn snn_continuous_encode_core(
    features: &[f32],
    weights: &[f32],
    bias: &[f32],
    init_v: Option<&[f32]>,
    decay: f32,
    num_steps: usize,
    threshold: f32,
) -> Result<(Vec<f32>, Vec<f32>), &'static str> {
    let m_dim = bias.len();
    let d_dim = features.len();
    if m_dim == 0 || d_dim == 0 {
        return Err("features and bias must not be empty");
    }
    if weights.len() != m_dim * d_dim {
        return Err("weights length must equal len(bias) * len(features)");
    }
    if num_steps == 0 || !(0.0..=1.0).contains(&decay) || threshold <= 0.0 {
        return Err("num_steps >= 1, 0 <= decay <= 1, and threshold > 0 required");
    }
    if let Some(iv) = init_v {
        if iv.len() != m_dim {
            return Err("init_v length must match len(bias)");
        }
    }

    let mut currents = vec![0.0f64; m_dim];
    for m in 0..m_dim {
        let mut acc = bias[m] as f64;
        let w_base = m * d_dim;
        for d in 0..d_dim {
            acc += (weights[w_base + d] as f64) * (features[d] as f64);
        }
        currents[m] = acc;
    }

    Ok(lif_integrate_and_normalize(
        &currents, init_v, decay, num_steps, threshold,
    ))
}

/// Pure-Rust exponential continuous-time spiking eligibility trace decay & update.
pub fn snn_eligibility_step_core(
    traces: Vec<f32>,
    dt_sec: f32,
    tau_sec: f32,
    fired_indices: &[usize],
    spike_gain: f32,
    prune_floor: f32,
) -> Result<Vec<f32>, &'static str> {
    if dt_sec < 0.0 || tau_sec <= 0.0 || prune_floor < 0.0 {
        return Err("dt_sec >= 0, tau_sec > 0, and prune_floor >= 0 required");
    }
    let decay = (-(dt_sec as f64) / (tau_sec as f64)).exp();
    let mut out: Vec<f32> = traces
        .into_iter()
        .map(|val| ((val as f64) * decay) as f32)
        .collect();
    for &idx in fired_indices {
        if idx < out.len() {
            out[idx] = (out[idx] + spike_gain).clamp(0.0, 4.0);
        }
    }
    for val in &mut out {
        if *val < prune_floor {
            *val = 0.0;
        }
    }
    Ok(out)
}

/// Pure-Rust sparse spiking / soft k-WTA associative retrieval over CSR token bags.
pub fn snn_sparse_wta_topk_core(
    query_tokens: &[u64],
    doc_offsets: &[usize],
    doc_tokens: &[u64],
    doc_weights: &[f32],
    top_k: usize,
    lateral_inhibition: f32,
    threshold: f32,
) -> Result<Vec<(usize, f32)>, &'static str> {
    if doc_offsets.is_empty() {
        return Err("doc_offsets must contain at least one boundary element");
    }
    if doc_tokens.len() != doc_weights.len() {
        return Err("doc_tokens and doc_weights must have equal length");
    }
    if !(0.0..=1.0).contains(&lateral_inhibition) {
        return Err("lateral_inhibition must be in [0.0, 1.0]");
    }
    let mut prev_off = 0usize;
    for &off in doc_offsets {
        if off < prev_off || off > doc_tokens.len() {
            return Err("doc_offsets must be non-decreasing and <= len(doc_tokens)");
        }
        prev_off = off;
    }

    let n_docs = doc_offsets.len() - 1;
    if n_docs == 0 || query_tokens.is_empty() || top_k == 0 {
        return Ok(Vec::new());
    }

    let q_set: HashSet<u64> = query_tokens.iter().copied().collect();
    let mut raw_scores = vec![0.0f64; n_docs];
    let mut pos_sum = 0.0f64;
    let mut pos_count = 0usize;

    for doc_idx in 0..n_docs {
        let start = doc_offsets[doc_idx];
        let end = doc_offsets[doc_idx + 1];
        if start == end {
            continue;
        }
        let mut s = 0.0f64;
        for j in start..end {
            if q_set.contains(&doc_tokens[j]) {
                s += doc_weights[j] as f64;
            }
        }
        if s > 0.0 {
            let normed = s / (((end - start) as f64) + 1.0).sqrt();
            raw_scores[doc_idx] = normed;
            pos_sum += normed;
            pos_count += 1;
        }
    }

    if pos_count == 0 {
        return Ok(Vec::new());
    }

    let inhib = (lateral_inhibition as f64) * (pos_sum / (pos_count as f64));
    let thresh_f = threshold as f64;
    let mut hits: Vec<(usize, f32)> = raw_scores
        .into_iter()
        .enumerate()
        .filter_map(|(doc_idx, raw)| {
            if raw <= 0.0 {
                return None;
            }
            let act = (raw - inhib).max(0.0);
            if act >= thresh_f {
                Some((doc_idx, act as f32))
            } else {
                None
            }
        })
        .collect();
    hits.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    hits.truncate(top_k);
    Ok(hits)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lif_step_fires_and_sets_refractory() {
        let res =
            snn_step_lif_core(1, 2, &[0.5, 0.1], &[0, 0], &[0.6, 0.2], 1.0, 0.0, 0.9, 2).unwrap();
        assert_eq!(res.spikes, vec![1, 0]);
        assert_eq!(res.refractory, vec![1, 0]);
    }

    #[test]
    fn hazard_density_is_normalized_and_bounded() {
        let d = forecast_hazard_density_core(4, 4, &[(0, 0, 1, 0)], 3).unwrap();
        assert_eq!(d.len(), 16);
        let max_v = d.iter().copied().fold(0.0f32, f32::max);
        assert!((max_v - 1.0).abs() < 1e-6);
    }

    #[test]
    fn causal_attribution_validates_lengths() {
        assert!(causal_attribution_core(&[], &[], &[]).is_err());
        let (pn, ps) = causal_attribution_core(&[1.0, 0.0], &[0.0, 0.0], &[1.0, 1.0]).unwrap();
        assert!((pn - 0.5).abs() < 1e-6 && (ps - 0.5).abs() < 1e-6);
    }

    #[test]
    fn astar_and_rollout_find_valid_path() {
        let path = fast_astar_search_core(3, 3, (0, 0), (0, 2), &[(0, 1)]).unwrap();
        assert_eq!(path.first(), Some(&(0, 0)));
        assert_eq!(path.last(), Some(&(0, 2)));
        let (hit, steps, pos) =
            bitboard_simulate_rollout_core(3, 3, (0, 0), (0, 2), &[], &[(0, 1), (0, 1)]);
        assert!(hit && steps == 2 && pos == (0, 2));
    }

    #[test]
    fn kuramoto_and_grid_cell_preserve_bounds() {
        let p = kuramoto_phase_step_core(
            &[0.0, 1.0],
            &[0.1, 0.1],
            &[vec![1.0, 1.0], vec![1.0, 1.0]],
            0.5,
            0.1,
        );
        assert_eq!(p.len(), 2);
        let (ox, oy) =
            grid_cell_path_integrate_core(&[0.1, 0.2], &[0.3, 0.4], &[3.0, 6.0], 1.0, 0.0);
        assert_eq!(ox.len(), 2);
        assert_eq!(oy.len(), 2);
    }

    #[test]
    fn snn_eligibility_and_wta_work_without_python() {
        let e = snn_eligibility_step_core(vec![0.5, 0.01], 0.1, 1.0, &[1], 1.0, 0.05).unwrap();
        assert!(e[0] > 0.4 && e[1] >= 0.99);

        let hits = snn_sparse_wta_topk_core(
            &[1, 2],
            &[0, 2, 4],
            &[1, 2, 3, 4],
            &[1.0, 1.0, 1.0, 1.0],
            5,
            0.1,
            0.05,
        )
        .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].0, 0);
    }

    #[test]
    fn snn_patch_and_continuous_encoders_work_without_python() {
        let patch_ch = [0u8; 25];
        let delta = [0.1f32; 25];
        let scalars = [0.5f32, -0.5];
        let syn_patch = vec![0.02f32; 4 * 100];
        let syn_delta = vec![0.01f32; 4 * 25];
        let syn_kin = vec![0.1f32; 4 * 2];
        let syn_bias = vec![0.0f32, 0.2, -0.1, 0.3];
        let (normed, v) = snn_patch_forward_core(
            &patch_ch, &delta, &scalars, &syn_patch, &syn_delta, &syn_kin, &syn_bias, None, 0.65,
            4, 0.85,
        )
        .unwrap();
        assert_eq!(normed.len(), 4);
        assert_eq!(v.len(), 4);

        let (c_norm, c_v) = snn_continuous_encode_core(
            &[0.5, -0.2, 0.8],
            &[0.3f32; 6],
            &[0.0, 0.1],
            None,
            0.65,
            4,
            0.85,
        )
        .unwrap();
        assert_eq!(c_norm.len(), 2);
        assert_eq!(c_v.len(), 2);
    }
}
