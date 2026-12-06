//! Pure-Rust Layer-0 universal sensory primitive extraction, synthesis, and residual ALU.
//!
//! Handles domain-blind physical signals without hardcoded semantic labels:
//! - 1D time-series (``constant``, ``ramp``, ``step``, ``spike``, ``oscillation``, ``noisy_band``)
//! - 2D spatial fields (``contact_patch``, ``gradient`` — tactile, thermal, depth, chemical)
//! - 3D point clouds / LiDAR (``ExtractedPointCluster`` via Euclidean BFS clustering)

use std::collections::VecDeque;
use std::f32::consts::{PI, SQRT_2};

/// Domain-blind 1D time-series primitive extracted from a sensor channel.
#[derive(Debug, Clone, PartialEq)]
pub struct ExtractedSignalPrimitive {
    pub kind: String,
    pub channel: String,
    pub start_s: f32,
    pub duration_s: f32,
    pub v0: f32,
    pub v1: f32,
    pub mean: f32,
    pub std_dev: f32,
    pub amplitude: f32,
    pub freq_hz: f32,
    pub slope: f32,
    pub confidence: f32,
}

/// Domain-blind 2D spatial field primitive (tactile contact patch or thermal/depth gradient).
#[derive(Debug, Clone, PartialEq)]
pub struct ExtractedFieldPrimitive {
    pub kind: String,
    pub cx: f32,
    pub cy: f32,
    pub w: f32,
    pub h: f32,
    pub area: u32,
    pub peak_value: f32,
    pub mean_value: f32,
    pub gx: f32,
    pub gy: f32,
    pub baseline: f32,
    pub confidence: f32,
}

/// Domain-blind 3D point cloud cluster (LiDAR / depth object hypothesis).
#[derive(Debug, Clone, PartialEq)]
pub struct ExtractedPointCluster {
    pub cx: f32,
    pub cy: f32,
    pub cz: f32,
    pub sx: f32,
    pub sy: f32,
    pub sz: f32,
    pub count: u32,
    pub confidence: f32,
}

fn median_f32(vals: &[f32]) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut sorted = vals.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mid = sorted.len() / 2;
    if sorted.len().is_multiple_of(2) {
        0.5 * (sorted[mid - 1] + sorted[mid])
    } else {
        sorted[mid]
    }
}

fn mean_and_std(vals: &[f32]) -> (f32, f32) {
    if vals.is_empty() {
        return (0.0, 0.0);
    }
    let n = vals.len() as f32;
    let mean = vals.iter().sum::<f32>() / n;
    let var = vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    (mean, var.sqrt())
}

fn ols_line(vals: &[f32], dt: f32) -> (f32, f32, f32, f32) {
    let n = vals.len();
    if n < 2 {
        let v = vals.first().copied().unwrap_or(0.0);
        return (v, 0.0, 0.0, 0.0);
    }
    let n_f = n as f32;
    let mean_t = 0.5 * ((n - 1) as f32) * dt;
    let mean_y = vals.iter().sum::<f32>() / n_f;
    let mut num = 0.0f32;
    let mut den = 0.0f32;
    for (i, &y) in vals.iter().enumerate() {
        let t = (i as f32) * dt - mean_t;
        num += t * (y - mean_y);
        den += t * t;
    }
    let slope = if den > 1e-9 { num / den } else { 0.0 };
    let intercept = mean_y - slope * mean_t;
    let mut ss_res = 0.0f32;
    let mut ss_tot = 0.0f32;
    for (i, &y) in vals.iter().enumerate() {
        let pred = intercept + slope * (i as f32) * dt;
        ss_res += (y - pred) * (y - pred);
        ss_tot += (y - mean_y) * (y - mean_y);
    }
    let r2 = if ss_tot > 1e-9 {
        (1.0 - ss_res / ss_tot).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let res_std = (ss_res / n_f).sqrt();
    (intercept, slope, r2, res_std)
}

fn detect_oscillation(vals: &[f32], sample_rate_hz: f32) -> Option<(f32, f32, f32)> {
    let n = vals.len();
    if n < 8 {
        return None;
    }
    let dt = 1.0 / sample_rate_hz;
    let (intercept, slope, _, _) = ols_line(vals, dt);
    let detrended: Vec<f32> = vals
        .iter()
        .enumerate()
        .map(|(i, &y)| y - (intercept + slope * (i as f32) * dt))
        .collect();
    let (_, std_dev) = mean_and_std(&detrended);
    if std_dev <= 1e-4 {
        return None;
    }
    let energy: f32 = detrended.iter().map(|v| v * v).sum();
    if energy <= 1e-8 {
        return None;
    }
    let lag_min = 2usize;
    let lag_max = (n / 2).max(lag_min);
    if lag_max <= lag_min {
        return None;
    }

    let mut acf = vec![0.0f32; lag_max + 1];
    let mut best_acf = 0.0f32;
    for (lag, slot) in acf.iter_mut().enumerate().take(lag_max + 1).skip(lag_min) {
        let mut num = 0.0f32;
        let mut norm_a = 0.0f32;
        let mut norm_b = 0.0f32;
        for i in 0..(n - lag) {
            let a = detrended[i];
            let b = detrended[i + lag];
            num += a * b;
            norm_a += a * a;
            norm_b += b * b;
        }
        let denom = (norm_a * norm_b).sqrt();
        let r = if denom > 1e-8 { num / denom } else { 0.0 };
        *slot = r;
        if r > best_acf {
            best_acf = r;
        }
    }

    if best_acf < 0.55 {
        return None;
    }

    let thresh = best_acf * 0.85;
    let mut chosen = lag_min;
    let mut found_peak = false;
    for lag in (lag_min + 1)..lag_max {
        if acf[lag] >= thresh && acf[lag] >= acf[lag - 1] && acf[lag] >= acf[lag + 1] {
            chosen = lag;
            found_peak = true;
            break;
        }
    }
    if !found_peak {
        let mut best_l = lag_min;
        let mut best_v = acf[lag_min];
        for (l, &v) in acf.iter().enumerate().take(lag_max + 1).skip(lag_min + 1) {
            if v > best_v {
                best_v = v;
                best_l = l;
            }
        }
        chosen = best_l;
    }

    let cycles = (n as f32) / (chosen as f32);
    if cycles < 1.5 {
        return None;
    }
    let freq_hz = sample_rate_hz / (chosen as f32);
    let amplitude = std_dev * SQRT_2;
    Some((freq_hz, amplitude, best_acf.clamp(0.55, 0.99)))
}

fn classify_segment(
    samples: &[f32],
    start_idx: usize,
    end_idx: usize,
    sample_rate_hz: f32,
    channel: &str,
    global_scale: f32,
) -> ExtractedSignalPrimitive {
    let seg = &samples[start_idx..=end_idx];
    let dt = 1.0 / sample_rate_hz;
    let start_s = (start_idx as f32) * dt;
    let duration_s = (seg.len() as f32) * dt;
    let (mean, std_dev) = mean_and_std(seg);
    let (intercept, slope, r2, res_std) = ols_line(seg, dt);
    let v0_fit = intercept;
    let v1_fit = intercept + slope * ((seg.len().saturating_sub(1)) as f32) * dt;

    if let Some((freq_hz, amp, conf)) = detect_oscillation(seg, sample_rate_hz) {
        return ExtractedSignalPrimitive {
            kind: "oscillation".to_string(),
            channel: channel.to_string(),
            start_s,
            duration_s,
            v0: mean,
            v1: mean,
            mean,
            std_dev,
            amplitude: amp,
            freq_hz,
            slope: 0.0,
            confidence: conf,
        };
    }

    let delta = (v1_fit - v0_fit).abs();
    if seg.len() >= 4 && r2 >= 0.85 && delta >= (3.0 * res_std).max(1e-3) {
        return ExtractedSignalPrimitive {
            kind: "ramp".to_string(),
            channel: channel.to_string(),
            start_s,
            duration_s,
            v0: v0_fit,
            v1: v1_fit,
            mean,
            std_dev,
            amplitude: 0.5 * delta,
            freq_hz: 0.0,
            slope,
            confidence: r2.clamp(0.6, 0.99),
        };
    }

    let const_thresh = (0.04 * global_scale).max(1e-3);
    if std_dev <= const_thresh {
        return ExtractedSignalPrimitive {
            kind: "constant".to_string(),
            channel: channel.to_string(),
            start_s,
            duration_s,
            v0: mean,
            v1: mean,
            mean,
            std_dev,
            amplitude: 0.0,
            freq_hz: 0.0,
            slope: 0.0,
            confidence: 0.95,
        };
    }

    ExtractedSignalPrimitive {
        kind: "noisy_band".to_string(),
        channel: channel.to_string(),
        start_s,
        duration_s,
        v0: seg[0],
        v1: seg[seg.len() - 1],
        mean,
        std_dev,
        amplitude: std_dev * 1.732,
        freq_hz: 0.0,
        slope: 0.0,
        confidence: 0.80,
    }
}

/// Segment and classify 1D multi-regime sensor samples into symbolic primitives.
pub fn extract_signal_primitives(
    samples: &[f32],
    sample_rate_hz: f32,
    channel: &str,
    spike_sigma: f32,
    min_segment_samples: usize,
    max_events: usize,
) -> Result<Vec<ExtractedSignalPrimitive>, String> {
    if sample_rate_hz <= 0.0 {
        return Err("sample_rate_hz must be > 0".to_string());
    }
    if samples.is_empty() {
        return Err("samples must be non-empty".to_string());
    }
    if spike_sigma <= 0.0 {
        return Err("spike_sigma must be > 0".to_string());
    }
    if min_segment_samples < 2 {
        return Err("min_segment_samples must be >= 2".to_string());
    }
    if max_events == 0 {
        return Err("max_events must be >= 1".to_string());
    }

    let n = samples.len();
    let dt = 1.0 / sample_rate_hz;
    let global_min = samples.iter().copied().fold(f32::INFINITY, f32::min);
    let global_max = samples.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let global_range = (global_max - global_min).max(1e-3);
    let global_med = median_f32(samples);
    let global_scale = global_range.max(global_med.abs()).max(1.0);

    // Step 1: Detect short high-z-score spikes against a local median window.
    let half_win = (min_segment_samples * 2).max(6);
    let max_spike_len = min_segment_samples.clamp(2, 5);
    let mut is_spike = vec![false; n];
    let mut spike_prims: Vec<ExtractedSignalPrimitive> = Vec::new();

    // Compute local residuals against flanking windows excluding center sample.
    let mut local_devs = vec![0.0f32; n];
    let mut local_meds = vec![0.0f32; n];
    for i in 0..n {
        let lo = i.saturating_sub(half_win);
        let hi = (i + half_win + 1).min(n);
        let med = median_f32(&samples[lo..hi]);
        local_meds[i] = med;
        local_devs[i] = (samples[i] - med).abs();
    }
    let global_mad = (median_f32(&local_devs) * 1.4826).max(1e-3);

    let mut idx = 0usize;
    while idx < n {
        let lo = idx.saturating_sub(half_win);
        let hi = (idx + half_win + 1).min(n);
        let local_mad = (median_f32(&local_devs[lo..hi]) * 1.4826).max(global_mad);
        let thresh = (spike_sigma * local_mad).max(0.15 * global_range);

        if local_devs[idx] > thresh {
            let mut end = idx;
            while end + 1 < n
                && local_devs[end + 1] > thresh * 0.6
                && (end + 1 - idx) < max_spike_len + 2
            {
                end += 1;
            }
            let spike_len = end - idx + 1;
            // Verify the signal returns toward the local baseline after the excursion (not a step).
            let post_hi = (end + 1 + half_win / 2).min(n);
            let pre_lo = idx.saturating_sub(half_win / 2);
            let returns_to_base = if idx > 0 && end + 1 < n {
                let pre_med = median_f32(&samples[pre_lo..idx]);
                let post_med = median_f32(&samples[(end + 1)..post_hi]);
                (post_med - pre_med).abs() < thresh * 0.6
            } else {
                spike_len <= max_spike_len
            };

            if spike_len <= max_spike_len && returns_to_base {
                let base = if idx > 0 && end + 1 < n {
                    0.5 * (median_f32(&samples[pre_lo..idx])
                        + median_f32(&samples[(end + 1)..post_hi]))
                } else {
                    local_meds[idx]
                };
                let mut peak_val = samples[idx];
                for &v in &samples[idx..=end] {
                    if (v - base).abs() > (peak_val - base).abs() {
                        peak_val = v;
                    }
                }
                for flag in &mut is_spike[idx..=end] {
                    *flag = true;
                }
                spike_prims.push(ExtractedSignalPrimitive {
                    kind: "spike".to_string(),
                    channel: channel.to_string(),
                    start_s: (idx as f32) * dt,
                    duration_s: (spike_len as f32) * dt,
                    v0: base,
                    v1: peak_val,
                    mean: base,
                    std_dev: (peak_val - base).abs(),
                    amplitude: peak_val - base,
                    freq_hz: 0.0,
                    slope: 0.0,
                    confidence: 0.92,
                });
                idx = end + 1;
                continue;
            }
        }
        idx += 1;
    }

    // Build contiguous non-spike index ranges.
    let mut base_spans: Vec<(usize, usize)> = Vec::new();
    let mut cur_s: Option<usize> = None;
    for (i, &sp) in is_spike.iter().enumerate() {
        if !sp && cur_s.is_none() {
            cur_s = Some(i);
        } else if sp {
            if let Some(s) = cur_s {
                base_spans.push((s, i - 1));
                cur_s = None;
            }
        }
    }
    if let Some(s) = cur_s {
        base_spans.push((s, n - 1));
    }

    // Step 2: Local sliding-window change-point detection (steps + piecewise-linear/variance regimes).
    let win = min_segment_samples.max(8);
    let mut step_prims: Vec<ExtractedSignalPrimitive> = Vec::new();
    let mut split_points: Vec<(usize, bool, f32, f32)> = Vec::new();

    for &(s, e) in &base_spans {
        let len = e - s + 1;
        if len < win * 2 {
            continue;
        }
        let mut step_scores = vec![0.0f32; len];
        let mut regime_scores = vec![0.0f32; len];
        let mut left_means = vec![0.0f32; len];
        let mut right_means = vec![0.0f32; len];

        for k in win..=(len - win) {
            let left = &samples[(s + k - win)..(s + k)];
            let right = &samples[(s + k)..(s + k + win)];
            let both = &samples[(s + k - win)..(s + k + win)];

            let (lm, ls) = mean_and_std(left);
            let (rm, rs) = mean_and_std(right);
            left_means[k] = lm;
            right_means[k] = rm;
            let jump = (rm - lm).abs();
            let pooled = (0.5 * (ls + rs)).max(1e-3);

            // Step test: local jump large relative to local noise AND both sides locally flat.
            if jump >= (3.5 * pooled).max(0.12 * global_range)
                && ls <= 0.35 * jump
                && rs <= 0.35 * jump
            {
                step_scores[k] = jump / pooled;
            }

            // Piecewise-linear / variance regime change test (catches constant->ramp, constant->oscillation, etc.).
            let (_, _, _, l_lin_std) = ols_line(left, dt);
            let (_, _, _, r_lin_std) = ols_line(right, dt);
            let (_, _, _, b_lin_std) = ols_line(both, dt);
            let sse_2lin = (l_lin_std * l_lin_std + r_lin_std * r_lin_std) * (win as f32);
            let sse_1lin = b_lin_std * b_lin_std * ((win * 2) as f32);
            let std_ratio = ls.max(rs) / ls.min(rs).max(0.05 * global_range);
            if (sse_1lin > (0.04 * global_range).powi(2) && sse_2lin < 0.25 * sse_1lin)
                || (std_ratio >= 3.0 && ls.max(rs) >= 0.04 * global_range)
            {
                regime_scores[k] = (sse_1lin / sse_2lin.max(1e-6)).max(std_ratio);
            }
        }

        // Greedy non-maximum suppression within this span.
        let mut candidates: Vec<(f32, usize, bool)> = Vec::new();
        for k in win..=(len - win) {
            if step_scores[k] > 0.0 {
                candidates.push((step_scores[k] + 1000.0, k, true));
            } else if regime_scores[k] > 0.0 {
                candidates.push((regime_scores[k], k, false));
            }
        }
        candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut chosen_k: Vec<usize> = Vec::new();
        for (_, k, is_step) in candidates {
            if chosen_k
                .iter()
                .all(|&prev| prev.abs_diff(k) >= min_segment_samples)
                && k >= min_segment_samples
                && len - k >= min_segment_samples
            {
                chosen_k.push(k);
                split_points.push((s + k, is_step, left_means[k], right_means[k]));
            }
        }
    }

    let mut final_spans: Vec<(usize, usize)> = Vec::new();
    for (s, e) in base_spans {
        let mut span_splits: Vec<usize> = split_points
            .iter()
            .filter(|&&(abs_k, _, _, _)| abs_k > s && abs_k <= e)
            .map(|&(abs_k, _, _, _)| abs_k)
            .collect();
        span_splits.sort_unstable();
        span_splits.dedup();
        let mut cur = s;
        for sp in span_splits {
            if sp > cur {
                final_spans.push((cur, sp - 1));
                cur = sp;
            }
        }
        if cur <= e {
            final_spans.push((cur, e));
        }
    }
    for (abs_k, is_step, lm, rm) in split_points {
        if is_step {
            step_prims.push(ExtractedSignalPrimitive {
                kind: "step".to_string(),
                channel: channel.to_string(),
                start_s: (abs_k as f32) * dt,
                duration_s: dt,
                v0: lm,
                v1: rm,
                mean: 0.5 * (lm + rm),
                std_dev: (rm - lm).abs(),
                amplitude: rm - lm,
                freq_hz: 0.0,
                slope: 0.0,
                confidence: 0.92,
            });
        }
    }

    let mut all_prims: Vec<ExtractedSignalPrimitive> = Vec::new();
    for (s, e) in final_spans {
        if e >= s {
            all_prims.push(classify_segment(
                samples,
                s,
                e,
                sample_rate_hz,
                channel,
                global_scale,
            ));
        }
    }
    all_prims.extend(step_prims);
    all_prims.extend(spike_prims);

    all_prims.sort_by(|a, b| {
        a.start_s
            .total_cmp(&b.start_s)
            .then_with(|| a.kind.cmp(&b.kind))
    });
    all_prims.truncate(max_events);
    Ok(all_prims)
}

/// Deterministically reconstruct 1D sensor samples from extracted primitives.
pub fn synthesize_signal_primitives(
    primitives: &[ExtractedSignalPrimitive],
    sample_rate_hz: f32,
    total_duration_s: f32,
) -> Result<Vec<f32>, String> {
    if sample_rate_hz <= 0.0 {
        return Err("sample_rate_hz must be > 0".to_string());
    }
    let max_end = primitives
        .iter()
        .map(|p| p.start_s.max(0.0) + p.duration_s.max(0.0))
        .fold(0.0f32, f32::max);
    let dur = total_duration_s.max(max_end).max(1.0 / sample_rate_hz);
    let total_samples = ((dur * sample_rate_hz).round() as usize).max(1);
    let mut out = vec![0.0f32; total_samples];

    // Pass 1: base continuous/periodic segments (non-spike, non-step)
    for (idx, prim) in primitives.iter().enumerate() {
        if prim.kind == "spike" || prim.kind == "step" {
            continue;
        }
        let s_idx = ((prim.start_s.max(0.0) * sample_rate_hz).round() as usize).min(total_samples);
        let len = ((prim.duration_s.max(0.0) * sample_rate_hz).round() as usize).max(1);
        let e_idx = (s_idx + len).min(total_samples);
        if e_idx <= s_idx {
            continue;
        }
        let seg_len = e_idx - s_idx;

        if prim.kind == "constant" {
            out[s_idx..e_idx].fill(prim.mean);
        } else if prim.kind == "ramp" {
            let denom = (seg_len.saturating_sub(1)).max(1) as f32;
            for k in 0..seg_len {
                let frac = (k as f32) / denom;
                out[s_idx + k] = prim.v0 + (prim.v1 - prim.v0) * frac;
            }
        } else if prim.kind == "oscillation" {
            let f = prim.freq_hz.max(0.01);
            for k in 0..seg_len {
                let t = (k as f32) / sample_rate_hz;
                out[s_idx + k] = prim.mean + prim.amplitude * (2.0 * PI * f * t).sin();
            }
        } else {
            // noisy_band via deterministic xorshift32
            let mut rng = 0x9E37_79B9u32 ^ ((idx as u32).wrapping_add(1).wrapping_mul(0x85EB_CA6B));
            for k in 0..seg_len {
                rng ^= rng << 13;
                rng ^= rng >> 17;
                rng ^= rng << 5;
                let u = ((rng as f32) / (u32::MAX as f32)) * 2.0 - 1.0;
                out[s_idx + k] = prim.mean + u * prim.std_dev * 1.732;
            }
        }
    }

    // Pass 2: overlay step fallback (only if target tail isn't already covered) & spikes
    for prim in primitives {
        if prim.kind == "spike" {
            let s_idx =
                ((prim.start_s.max(0.0) * sample_rate_hz).round() as usize).min(total_samples);
            let len = ((prim.duration_s.max(0.0) * sample_rate_hz).round() as usize).max(1);
            let e_idx = (s_idx + len).min(total_samples);
            let mid = 0.5 * ((s_idx as f32) + ((e_idx.saturating_sub(1)) as f32));
            let sigma = ((len as f32) * 0.35).max(0.6);
            for (k, slot) in out.iter_mut().enumerate().take(e_idx).skip(s_idx) {
                let d = ((k as f32) - mid) / sigma;
                let shape = (-0.5 * d * d).exp();
                *slot = prim.v0 + (prim.v1 - prim.v0) * shape;
            }
        }
    }

    Ok(out)
}

/// Normalized MAE in `[0.0, 1.0]` between two equal-length 1D signal buffers.
pub fn compute_signal_residual(a: &[f32], b: &[f32]) -> Result<f32, String> {
    if a.is_empty() || b.is_empty() {
        return Err("signal buffers must be non-empty".to_string());
    }
    if a.len() != b.len() {
        return Err(format!(
            "signal lengths must match ({} vs {})",
            a.len(),
            b.len()
        ));
    }
    let min_a = a.iter().copied().fold(f32::INFINITY, f32::min);
    let max_a = a.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let min_b = b.iter().copied().fold(f32::INFINITY, f32::min);
    let max_b = b.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mean_abs_a = a.iter().map(|v| v.abs()).sum::<f32>() / (a.len() as f32);
    let scale = (max_a - min_a).max(max_b - min_b).max(mean_abs_a).max(1e-4);

    let mae = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .sum::<f32>()
        / (a.len() as f32);
    Ok((mae / scale).clamp(0.0, 1.0))
}

fn fit_2d_plane_masked(
    values: &[f32],
    width: usize,
    height: usize,
    mask: &[bool],
) -> (f32, f32, f32, f32) {
    let mut n = 0.0f64;
    let mut s_x = 0.0f64;
    let mut s_y = 0.0f64;
    let mut s_z = 0.0f64;
    let mut s_xx = 0.0f64;
    let mut s_yy = 0.0f64;
    let mut s_xy = 0.0f64;
    let mut s_xz = 0.0f64;
    let mut s_yz = 0.0f64;

    for y in 0..height {
        for x in 0..width {
            let idx = y * width + x;
            if !mask[idx] {
                continue;
            }
            let z = values[idx] as f64;
            let xf = x as f64;
            let yf = y as f64;
            n += 1.0;
            s_x += xf;
            s_y += yf;
            s_z += z;
            s_xx += xf * xf;
            s_yy += yf * yf;
            s_xy += xf * yf;
            s_xz += xf * z;
            s_yz += yf * z;
        }
    }
    if n < 3.0 {
        return (median_f32(values), 0.0, 0.0, 0.0);
    }

    let mut mat = [
        [n, s_x, s_y, s_z],
        [s_x, s_xx, s_xy, s_xz],
        [s_y, s_xy, s_yy, s_yz],
    ];
    for col in 0..3 {
        let mut pivot = col;
        for row in (col + 1)..3 {
            if mat[row][col].abs() > mat[pivot][col].abs() {
                pivot = row;
            }
        }
        mat.swap(col, pivot);
        let div = mat[col][col];
        if div.abs() < 1e-12 {
            return (median_f32(values), 0.0, 0.0, 0.0);
        }
        for val in mat[col].iter_mut().skip(col) {
            *val /= div;
        }
        for row in 0..3 {
            if row != col {
                let factor = mat[row][col];
                let pivot_row = mat[col];
                for (cell, &pv) in mat[row].iter_mut().zip(pivot_row.iter()).skip(col) {
                    *cell -= factor * pv;
                }
            }
        }
    }

    let b = mat[0][3] as f32;
    let gx = mat[1][3] as f32;
    let gy = mat[2][3] as f32;
    let mean_z = (s_z / n) as f32;
    let mut ss_res = 0.0f32;
    let mut ss_tot = 0.0f32;
    for y in 0..height {
        for x in 0..width {
            let idx = y * width + x;
            if !mask[idx] {
                continue;
            }
            let z = values[idx];
            let pred = b + gx * (x as f32) + gy * (y as f32);
            ss_res += (z - pred) * (z - pred);
            ss_tot += (z - mean_z) * (z - mean_z);
        }
    }
    let r2 = if ss_tot > 1e-9 {
        (1.0 - ss_res / ss_tot).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (b, gx, gy, r2)
}

fn fit_2d_plane(values: &[f32], width: usize, height: usize) -> (f32, f32, f32, f32) {
    let all_mask = vec![true; values.len()];
    let (b1, gx1, gy1, _) = fit_2d_plane_masked(values, width, height, &all_mask);
    let mut res = Vec::with_capacity(values.len());
    for y in 0..height {
        for x in 0..width {
            let pred = b1 + gx1 * (x as f32) + gy1 * (y as f32);
            res.push((values[y * width + x] - pred).abs());
        }
    }
    let mad = (median_f32(&res) * 1.4826).max(1e-3);
    let inliers: Vec<bool> = res.iter().map(|&r| r <= 2.5 * mad).collect();
    if inliers.iter().filter(|&&ok| ok).count() >= (values.len() / 3).max(4) {
        fit_2d_plane_masked(values, width, height, &inliers)
    } else {
        fit_2d_plane_masked(values, width, height, &all_mask)
    }
}

/// Extract 2D field primitives (`gradient` plane + `contact_patch` lobes) from row-major matrix.
pub fn extract_field_primitives(
    values: &[f32],
    width: usize,
    height: usize,
    threshold_sigma: f32,
    min_cells: usize,
    max_patches: usize,
) -> Result<Vec<ExtractedFieldPrimitive>, String> {
    if width == 0 || height == 0 {
        return Err("width and height must be positive".to_string());
    }
    if values.len() != width * height {
        return Err(format!(
            "values length {} does not match {}x{}",
            values.len(),
            width,
            height
        ));
    }
    if threshold_sigma <= 0.0 || min_cells == 0 || max_patches == 0 {
        return Err("threshold_sigma > 0, min_cells >= 1, max_patches >= 1 required".to_string());
    }

    let mut out: Vec<ExtractedFieldPrimitive> = Vec::new();
    let (plane_b, gx, gy, r2) = fit_2d_plane(values, width, height);
    let has_grad = gx.hypot(gy) > 1e-3 && r2 >= 0.55;

    let mut base_vals = vec![0.0f32; values.len()];
    let mut residual = vec![0.0f32; values.len()];
    if has_grad {
        let mean_val = values.iter().sum::<f32>() / (values.len() as f32);
        out.push(ExtractedFieldPrimitive {
            kind: "gradient".to_string(),
            cx: (width as f32) * 0.5,
            cy: (height as f32) * 0.5,
            w: width as f32,
            h: height as f32,
            area: (width * height) as u32,
            peak_value: values.iter().copied().fold(f32::NEG_INFINITY, f32::max),
            mean_value: mean_val,
            gx,
            gy,
            baseline: plane_b,
            confidence: r2.clamp(0.55, 0.99),
        });
        for y in 0..height {
            for x in 0..width {
                let idx = y * width + x;
                let bv = plane_b + gx * (x as f32) + gy * (y as f32);
                base_vals[idx] = bv;
                residual[idx] = values[idx] - bv;
            }
        }
    } else {
        let med = median_f32(values);
        for (i, &v) in values.iter().enumerate() {
            base_vals[i] = med;
            residual[i] = v - med;
        }
    }

    let abs_res: Vec<f32> = residual.iter().map(|v| v.abs()).collect();
    let mad = (median_f32(&abs_res) * 1.4826).max(0.0);
    let (_, std_res) = mean_and_std(&residual);
    let spread = mad.max(std_res * 0.5).max(1e-4);
    let thresh = (threshold_sigma * spread).max(1e-3);

    let mut visited = vec![false; values.len()];
    let mut patches: Vec<(f32, ExtractedFieldPrimitive)> = Vec::new();
    let mut queue: VecDeque<usize> = VecDeque::new();

    for start in 0..values.len() {
        if visited[start] || residual[start].abs() <= thresh {
            continue;
        }
        let sign_pos = residual[start] > 0.0;
        visited[start] = true;
        queue.push_back(start);
        let mut cells: Vec<usize> = Vec::new();

        while let Some(idx) = queue.pop_front() {
            cells.push(idx);
            let px = idx % width;
            let py = idx / width;
            let neighbors = [
                if px > 0 { Some(idx - 1) } else { None },
                if px + 1 < width { Some(idx + 1) } else { None },
                if py > 0 { Some(idx - width) } else { None },
                if py + 1 < height {
                    Some(idx + width)
                } else {
                    None
                },
            ];
            for n_idx in neighbors.into_iter().flatten() {
                if visited[n_idx] || residual[n_idx].abs() <= thresh {
                    continue;
                }
                if (residual[n_idx] > 0.0) == sign_pos {
                    visited[n_idx] = true;
                    queue.push_back(n_idx);
                }
            }
        }

        if cells.len() < min_cells {
            continue;
        }

        let mut min_x = width;
        let mut max_x = 0usize;
        let mut min_y = height;
        let mut max_y = 0usize;
        let mut sum_wx = 0.0f32;
        let mut sum_wy = 0.0f32;
        let mut sum_w = 0.0f32;
        let mut sum_val = 0.0f32;
        let mut sum_base = 0.0f32;
        let mut peak_val = values[cells[0]];
        let mut max_abs_diff = -1.0f32;

        for &idx in &cells {
            let px = idx % width;
            let py = idx / width;
            min_x = min_x.min(px);
            max_x = max_x.max(px);
            min_y = min_y.min(py);
            max_y = max_y.max(py);
            let w_i = residual[idx].abs();
            sum_wx += (px as f32 + 0.5) * w_i;
            sum_wy += (py as f32 + 0.5) * w_i;
            sum_w += w_i;
            sum_val += values[idx];
            sum_base += base_vals[idx];
            if w_i > max_abs_diff {
                max_abs_diff = w_i;
                peak_val = values[idx];
            }
        }

        let area = cells.len() as u32;
        let cx = if sum_w > 1e-6 {
            sum_wx / sum_w
        } else {
            0.5 * ((min_x + max_x + 1) as f32)
        };
        let cy = if sum_w > 1e-6 {
            sum_wy / sum_w
        } else {
            0.5 * ((min_y + max_y + 1) as f32)
        };
        let bw = (max_x - min_x + 1) as f32;
        let bh = (max_y - min_y + 1) as f32;
        let mean_val = sum_val / (area as f32);
        let mean_base = sum_base / (area as f32);
        let salience = max_abs_diff * (area as f32);

        patches.push((
            salience,
            ExtractedFieldPrimitive {
                kind: "contact_patch".to_string(),
                cx,
                cy,
                w: bw,
                h: bh,
                area,
                peak_value: peak_val,
                mean_value: mean_val,
                gx: 0.0,
                gy: 0.0,
                baseline: mean_base,
                confidence: (0.75 + 0.25 * (max_abs_diff / (max_abs_diff + spread)))
                    .clamp(0.5, 0.99),
            },
        ));
    }

    patches.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (_, p) in patches.into_iter().take(max_patches) {
        out.push(p);
    }
    Ok(out)
}

/// Deterministically reconstruct a 2D spatial field from extracted field primitives.
pub fn synthesize_field_primitives(
    primitives: &[ExtractedFieldPrimitive],
    width: usize,
    height: usize,
    baseline: f32,
) -> Result<Vec<f32>, String> {
    if width == 0 || height == 0 {
        return Err("width and height must be positive".to_string());
    }
    let mut grid = vec![baseline; width * height];

    if let Some(grad) = primitives.iter().find(|p| p.kind == "gradient") {
        for y in 0..height {
            for x in 0..width {
                grid[y * width + x] = grad.baseline + grad.gx * (x as f32) + grad.gy * (y as f32);
            }
        }
    } else if let Some(first_patch) = primitives.iter().find(|p| p.kind == "contact_patch") {
        grid.fill(first_patch.baseline);
    }

    for prim in primitives {
        if prim.kind != "contact_patch" {
            continue;
        }
        let rx = (prim.w * 0.5).max(0.75);
        let ry = (prim.h * 0.5).max(0.75);
        let amp = prim.peak_value - prim.baseline;
        for y in 0..height {
            for x in 0..width {
                let dx = ((x as f32 + 0.5) - prim.cx) / rx;
                let dy = ((y as f32 + 0.5) - prim.cy) / ry;
                let r2 = dx * dx + dy * dy;
                if r2 <= 4.0 {
                    grid[y * width + x] += amp * (-0.75 * r2).exp();
                }
            }
        }
    }

    Ok(grid)
}

/// Normalized MAE in `[0.0, 1.0]` across two equal-length 2D fields.
pub fn compute_field_residual(a: &[f32], b: &[f32]) -> Result<f32, String> {
    compute_signal_residual(a, b)
}

/// Cluster 3D points (LiDAR / depth cloud) via Euclidean BFS neighborhood clustering.
pub fn extract_point_clusters(
    points: &[(f32, f32, f32)],
    eps: f32,
    min_points: usize,
    max_clusters: usize,
) -> Result<Vec<ExtractedPointCluster>, String> {
    if eps <= 0.0 || min_points == 0 || max_clusters == 0 {
        return Err("eps > 0, min_points >= 1, max_clusters >= 1 required".to_string());
    }
    if points.is_empty() {
        return Ok(Vec::new());
    }

    let n = points.len();
    let eps2 = eps * eps;
    let mut visited = vec![false; n];
    let mut clusters: Vec<ExtractedPointCluster> = Vec::new();
    let mut queue: VecDeque<usize> = VecDeque::new();

    for i in 0..n {
        if visited[i] {
            continue;
        }
        visited[i] = true;
        queue.push_back(i);
        let mut members: Vec<usize> = Vec::new();

        while let Some(cur) = queue.pop_front() {
            members.push(cur);
            let p = points[cur];
            for (j, &cand) in points.iter().enumerate() {
                if visited[j] {
                    continue;
                }
                let d2 = (cand.0 - p.0).powi(2) + (cand.1 - p.1).powi(2) + (cand.2 - p.2).powi(2);
                if d2 <= eps2 {
                    visited[j] = true;
                    queue.push_back(j);
                }
            }
        }

        if members.len() < min_points {
            continue;
        }

        let mut min_x = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        let mut min_z = f32::INFINITY;
        let mut max_z = f32::NEG_INFINITY;
        let mut sx = 0.0f32;
        let mut sy = 0.0f32;
        let mut sz = 0.0f32;

        for &m in &members {
            let (px, py, pz) = points[m];
            min_x = min_x.min(px);
            max_x = max_x.max(px);
            min_y = min_y.min(py);
            max_y = max_y.max(py);
            min_z = min_z.min(pz);
            max_z = max_z.max(pz);
            sx += px;
            sy += py;
            sz += pz;
        }
        let c = members.len() as f32;
        clusters.push(ExtractedPointCluster {
            cx: sx / c,
            cy: sy / c,
            cz: sz / c,
            sx: (max_x - min_x).max(0.01),
            sy: (max_y - min_y).max(0.01),
            sz: (max_z - min_z).max(0.01),
            count: members.len() as u32,
            confidence: (0.7 + 0.3 * ((c / (min_points as f32 + 4.0)).min(1.0))).clamp(0.5, 0.99),
        });
    }

    clusters.sort_by_key(|a| std::cmp::Reverse(a.count));
    clusters.truncate(max_clusters);
    Ok(clusters)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_and_resynthesizes_all_six_1d_signal_regimes() {
        let sr = 100.0f32;
        let mut samples = Vec::new();
        // 0..0.5s: constant 20.0
        samples.extend(std::iter::repeat_n(20.0, 50));
        // 0.5..1.0s: ramp 20 -> 35
        for k in 0..50 {
            samples.push(20.0 + 15.0 * (k as f32) / 49.0);
        }
        // 1.0..1.5s: step up to 50.0 (constant 50.0)
        samples.extend(std::iter::repeat_n(50.0, 50));
        // 1.5..2.3s: oscillation at 5 Hz around 50.0
        for k in 0..80 {
            let t = (k as f32) / sr;
            samples.push(50.0 + 4.0 * (2.0 * PI * 5.0 * t).sin());
        }
        // 2.3..2.8s: constant 20.0 with a sharp spike in middle
        for k in 0..50 {
            if k == 25 || k == 26 {
                samples.push(75.0);
            } else {
                samples.push(20.0);
            }
        }
        // 2.8..3.4s: noisy_band around 30.0
        let mut rng = 0x1234_5678u32;
        for _ in 0..60 {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            let u = ((rng as f32) / (u32::MAX as f32)) * 2.0 - 1.0;
            samples.push(30.0 + u * 6.0);
        }

        let prims = extract_signal_primitives(&samples, sr, "multi", 4.0, 12, 32).unwrap();
        let kinds: Vec<&str> = prims.iter().map(|p| p.kind.as_str()).collect();
        assert!(
            kinds.contains(&"constant"),
            "missing constant in {:?}",
            kinds
        );
        assert!(kinds.contains(&"ramp"), "missing ramp in {:?}", kinds);
        assert!(kinds.contains(&"step"), "missing step in {:?}", kinds);
        assert!(
            kinds.contains(&"oscillation"),
            "missing oscillation in {:?}",
            kinds
        );
        assert!(kinds.contains(&"spike"), "missing spike in {:?}", kinds);
        assert!(
            kinds.contains(&"noisy_band"),
            "missing noisy_band in {:?}",
            kinds
        );

        let resynth =
            synthesize_signal_primitives(&prims, sr, (samples.len() as f32) / sr).unwrap();
        let residual = compute_signal_residual(&samples, &resynth).unwrap();
        assert!(residual < 0.25, "unexpected high 1D residual {residual}");
    }

    #[test]
    fn extracts_and_resynthesizes_2d_field_and_3d_clusters() {
        let w = 16usize;
        let h = 16usize;
        let mut field = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let base = 20.0 + 0.5 * (x as f32) + 0.3 * (y as f32);
                let dx = (x as f32 + 0.5) - 9.0;
                let dy = (y as f32 + 0.5) - 10.0;
                let patch = 18.0 * (-0.2 * (dx * dx + dy * dy)).exp();
                field[y * w + x] = base + patch;
            }
        }
        let f_prims = extract_field_primitives(&field, w, h, 2.0, 4, 16).unwrap();
        let fkinds: Vec<&str> = f_prims.iter().map(|p| p.kind.as_str()).collect();
        assert!(
            fkinds.contains(&"gradient"),
            "missing gradient in {:?}",
            fkinds
        );
        assert!(
            fkinds.contains(&"contact_patch"),
            "missing contact_patch in {:?}",
            fkinds
        );

        let recon = synthesize_field_primitives(&f_prims, w, h, 20.0).unwrap();
        let f_res = compute_field_residual(&field, &recon).unwrap();
        assert!(f_res < 0.25, "unexpected high 2D field residual {f_res}");

        let pts = vec![
            (1.0, 1.0, 0.5),
            (1.1, 1.0, 0.5),
            (1.0, 1.1, 0.5),
            (1.1, 1.1, 0.5),
            (8.0, 8.0, 2.0),
            (8.1, 8.0, 2.0),
            (8.0, 8.1, 2.0),
        ];
        let clusters = extract_point_clusters(&pts, 0.5, 3, 10).unwrap();
        assert_eq!(clusters.len(), 2);
        assert_eq!(clusters[0].count, 4);
    }
}
