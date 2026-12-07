//! Pure-Rust Layer-0 cochlear/articulatory feature extraction and DTW alignment ALU.
//!
//! Operates strictly on raw WAV/PCM audio with zero Python/GIL dependencies,
//! zero `unsafe` blocks, and zero external ASR crates or LLMs.

use std::f32::consts::PI;

use crate::audio_primitives::decode_wav_pcm16;

/// Single 10 ms cochlear & articulatory speech frame with CMVN-normalized MFCC+Δ features.
#[derive(Debug, Clone, PartialEq)]
pub struct ExtractedSpeechFrame {
    pub t_s: f32,
    pub rms: f32,
    pub zcr: f32,
    pub low_ratio: f32,
    pub mid_ratio: f32,
    pub high_ratio: f32,
    pub flatness: f32,
    pub flux: f32,
    /// L2-normalized 24-D vector: [12 CMVN MFCC (c1..c12), 0.7 * 12 CMVN Δ-MFCC].
    pub mfcc_cmvn: Vec<f32>,
}

fn resample_linear_16k(samples: &[f32], src_sr: u32) -> Vec<f32> {
    let target_sr = 16000u32;
    if src_sr == target_sr || samples.len() <= 1 {
        return samples.to_vec();
    }
    let n_out = ((samples.len() as f64) * (target_sr as f64) / (src_sr as f64))
        .round()
        .max(1.0) as usize;
    if n_out <= 1 {
        return vec![samples[0]];
    }
    let mut out = Vec::with_capacity(n_out);
    let max_idx = (samples.len() - 1) as f64;
    let denom = (n_out - 1) as f64;
    for i in 0..n_out {
        let pos = (i as f64) * max_idx / denom;
        let lo = pos.floor() as usize;
        let hi = (lo + 1).min(samples.len() - 1);
        let frac = (pos - lo as f64) as f32;
        out.push(samples[lo] * (1.0 - frac) + samples[hi] * frac);
    }
    out
}

/// Iterative in-place radix-2 Cooley-Tukey FFT on a power-of-two slice (`N=512`).
fn fft_radix2(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let angle = -2.0 * PI / (len as f32);
        let (w_sin, w_cos) = angle.sin_cos();
        let mut start = 0usize;
        while start < n {
            let mut wr = 1.0_f32;
            let mut wi = 0.0_f32;
            for k in 0..half {
                let even = start + k;
                let odd = even + half;
                let tr = wr * re[odd] - wi * im[odd];
                let ti = wr * im[odd] + wi * re[odd];
                re[odd] = re[even] - tr;
                im[odd] = im[even] - ti;
                re[even] += tr;
                im[even] += ti;
                let nxt_wr = wr * w_cos - wi * w_sin;
                wi = wr * w_sin + wi * w_cos;
                wr = nxt_wr;
            }
            start += len;
        }
        len <<= 1;
    }
}

#[inline]
fn hz_to_mel(hz: f32) -> f32 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

#[inline]
fn mel_to_hz(mel: f32) -> f32 {
    700.0 * (10.0_f32.powf(mel / 2595.0) - 1.0)
}

fn build_mel_filterbank(n_filters: usize, n_fft: usize, sr: f32) -> Vec<Vec<f32>> {
    let n_bins = n_fft / 2 + 1;
    let m_low = hz_to_mel(100.0);
    let m_high = hz_to_mel(7200.0_f32.min(sr * 0.45));
    let mut bin_pts = Vec::with_capacity(n_filters + 2);
    for m in 0..(n_filters + 2) {
        let mel = m_low + (m_high - m_low) * (m as f32) / ((n_filters + 1) as f32);
        let hz = mel_to_hz(mel);
        bin_pts.push(hz * (n_fft as f32) / sr);
    }

    let mut bank = Vec::with_capacity(n_filters);
    for m in 0..n_filters {
        let left = bin_pts[m];
        let center = bin_pts[m + 1];
        let right = bin_pts[m + 2];
        let mut weights = vec![0.0_f32; n_bins];
        for (k, w) in weights.iter_mut().enumerate() {
            let kf = k as f32;
            if kf > left && kf < center && center > left {
                *w = (kf - left) / (center - left);
            } else if kf >= center && kf < right && right > center {
                *w = (right - kf) / (right - center);
            }
        }
        bank.push(weights);
    }
    bank
}

fn cmvn_normalize_2d(rows: &mut [Vec<f32>], active_mask: &[bool]) {
    if rows.is_empty() {
        return;
    }
    let dim = rows[0].len();
    let use_mask = active_mask.iter().any(|&a| a);
    let mut count = 0.0_f64;
    let mut sum = vec![0.0_f64; dim];
    let mut sum_sq = vec![0.0_f64; dim];

    for (idx, row) in rows.iter().enumerate() {
        if use_mask && !active_mask[idx] {
            continue;
        }
        count += 1.0;
        for d in 0..dim {
            let v = row[d] as f64;
            sum[d] += v;
            sum_sq[d] += v * v;
        }
    }

    if count < 1.0 {
        return;
    }

    let mut mean = vec![0.0_f32; dim];
    let mut inv_std = vec![1.0_f32; dim];
    for d in 0..dim {
        let mu = sum[d] / count;
        let var = (sum_sq[d] / count - mu * mu).max(0.0);
        let sd = var.sqrt().max(1e-4);
        mean[d] = mu as f32;
        inv_std[d] = (1.0 / sd) as f32;
    }

    for row in rows.iter_mut() {
        for d in 0..dim {
            row[d] = (row[d] - mean[d]) * inv_std[d];
        }
    }
}

/// Extract 10 ms speaker-normalized cochlear & articulatory frames from raw PCM samples.
pub fn extract_speech_frames_from_pcm(
    samples: &[f32],
    sample_rate: u32,
) -> Result<Vec<ExtractedSpeechFrame>, String> {
    extract_speech_frames_from_pcm_opts(samples, sample_rate, false)
}

/// Extract 10 ms cochlear & articulatory frames with optional spectral noise suppression.
pub fn extract_speech_frames_from_pcm_opts(
    samples: &[f32],
    sample_rate: u32,
    noise_suppress: bool,
) -> Result<Vec<ExtractedSpeechFrame>, String> {
    if samples.is_empty() {
        return Err("PCM samples must be non-empty".to_string());
    }
    if sample_rate < 4000 {
        return Err(format!("sample_rate must be >= 4000 Hz, got {sample_rate}"));
    }

    let mut pcm = resample_linear_16k(samples, sample_rate);
    let mean_dc: f64 = pcm.iter().map(|&v| v as f64).sum::<f64>() / (pcm.len() as f64);
    for v in &mut pcm {
        *v -= mean_dc as f32;
    }

    let win = 400usize; // 25 ms at 16 kHz
    let hop = 160usize; // 10 ms at 16 kHz
    let n_fft = 512usize;
    let n_bins = n_fft / 2 + 1;
    let n_filters = 20usize;
    let n_mfcc = 12usize;

    if pcm.len() < win {
        pcm.resize(win, 0.0);
    }

    // Pre-emphasis stream for spectral / MFCC extraction
    let mut pre = Vec::with_capacity(pcm.len());
    pre.push(pcm[0]);
    for i in 1..pcm.len() {
        pre.push(pcm[i] - 0.97 * pcm[i - 1]);
    }

    let hann: Vec<f32> = (0..win)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * (i as f32) / ((win - 1) as f32)).cos()))
        .collect();
    let mel_bank = build_mel_filterbank(n_filters, n_fft, 16000.0);
    let dct_scale = (2.0_f32 / (n_filters as f32)).sqrt();

    let mut raw_pows: Vec<Vec<f32>> = Vec::new();
    let mut rms_list: Vec<f32> = Vec::new();
    let mut zcr_list: Vec<f32> = Vec::new();
    let mut times_list: Vec<f32> = Vec::new();

    let mut st = 0usize;
    while st + win <= pcm.len() {
        let seg_raw = &pcm[st..st + win];
        let mut e_sum = 0.0_f64;
        let mut crossings = 0usize;
        for i in 0..win {
            let s = seg_raw[i];
            e_sum += (s as f64) * (s as f64);
            if i > 0 && ((seg_raw[i - 1] >= 0.0) != (s >= 0.0)) {
                crossings += 1;
            }
        }
        let rms = (e_sum / (win as f64)).sqrt() as f32;
        let zcr = (crossings as f32) / ((win - 1) as f32);

        let seg_pre = &pre[st..st + win];
        let mut re = vec![0.0_f32; n_fft];
        let mut im = vec![0.0_f32; n_fft];
        for i in 0..win {
            re[i] = seg_pre[i] * hann[i];
        }
        fft_radix2(&mut re, &mut im);

        let mut pow = vec![0.0_f32; n_bins];
        for k in 0..n_bins {
            pow[k] = re[k] * re[k] + im[k] * im[k];
        }

        raw_pows.push(pow);
        rms_list.push(rms);
        zcr_list.push(zcr);
        times_list.push((st as f32) / 16000.0);
        st += hop;
    }

    let n_frames = raw_pows.len();
    let peak_rms = rms_list
        .iter()
        .copied()
        .fold(0.0_f32, |a, b| if b > a { b } else { a });

    let mut noise_pow = vec![0.0_f32; n_bins];
    let mut noise_rms_est = 0.0_f32;
    if noise_suppress && n_frames >= 6 {
        let mut order: Vec<usize> = (0..n_frames).collect();
        order.sort_by(|&a, &b| rms_list[a].total_cmp(&rms_list[b]));
        let n_quiet = ((n_frames as f32) * 0.15).round().max(3.0) as usize;
        let n_quiet = n_quiet.min(n_frames);
        let mut sum_noise_rms = 0.0_f64;
        for &idx in order.iter().take(n_quiet) {
            sum_noise_rms += rms_list[idx] as f64;
            for (k, &pv) in raw_pows[idx].iter().enumerate() {
                noise_pow[k] += pv;
            }
        }
        noise_rms_est = (sum_noise_rms / (n_quiet as f64)) as f32;
        if noise_rms_est > 0.015 * peak_rms {
            let inv_q = 1.0_f32 / (n_quiet as f32);
            for np in &mut noise_pow {
                *np *= inv_q;
            }
        } else {
            noise_pow.fill(0.0);
            noise_rms_est = 0.0;
        }
    }

    let mut raw_mfccs: Vec<Vec<f32>> = Vec::with_capacity(n_frames);
    let mut low_list: Vec<f32> = Vec::with_capacity(n_frames);
    let mut mid_list: Vec<f32> = Vec::with_capacity(n_frames);
    let mut high_list: Vec<f32> = Vec::with_capacity(n_frames);
    let mut flat_list: Vec<f32> = Vec::with_capacity(n_frames);
    let mut flux_list: Vec<f32> = Vec::with_capacity(n_frames);
    let mut prev_pnorm = vec![0.0_f32; n_bins];
    let mut has_prev = false;

    for raw_pow in &raw_pows {
        let pow: Vec<f32> = if noise_suppress && noise_rms_est > 0.0 {
            raw_pow
                .iter()
                .zip(noise_pow.iter())
                .map(|(&p, &np)| (p - 0.75 * np).max(0.10 * p))
                .collect()
        } else {
            raw_pow.clone()
        };

        let mut low_e = 0.0_f64;
        let mut mid_e = 0.0_f64;
        let mut high_e = 0.0_f64;
        let mut total_e = 0.0_f64;
        let mut log_sum = 0.0_f64;
        for (k, &pk) in pow.iter().enumerate().skip(1) {
            let pf = pk as f64;
            total_e += pf;
            log_sum += (pf + 1e-12).ln();
            let hz = (k as f32) * (16000.0 / (n_fft as f32));
            if hz < 700.0 {
                low_e += pf;
            } else if hz < 2400.0 {
                mid_e += pf;
            } else if hz >= 2600.0 {
                high_e += pf;
            }
        }
        let denom = total_e.max(1e-12);
        let low_r = (low_e / denom) as f32;
        let mid_r = (mid_e / denom) as f32;
        let high_r = (high_e / denom) as f32;
        let arith = total_e / ((n_bins - 1) as f64);
        let geo = (log_sum / ((n_bins - 1) as f64)).exp();
        let flat = ((geo / arith.max(1e-12)).clamp(0.0, 1.0)) as f32;

        let mut pnorm = vec![0.0_f32; n_bins];
        let mut flux_sq = 0.0_f64;
        for k in 1..n_bins {
            let pn = ((pow[k] as f64) / denom) as f32;
            pnorm[k] = pn;
            if has_prev {
                let d = (pn - prev_pnorm[k]).max(0.0) as f64;
                flux_sq += d * d;
            }
        }
        let flux = if has_prev { flux_sq.sqrt() as f32 } else { 0.0 };
        prev_pnorm = pnorm;
        has_prev = true;

        let mut log_mel = vec![0.0_f32; n_filters];
        for (m, weights) in mel_bank.iter().enumerate() {
            let mut m_energy = 0.0_f64;
            for k in 0..n_bins {
                m_energy += (pow[k] as f64) * (weights[k] as f64);
            }
            log_mel[m] = (m_energy + 1e-8).ln() as f32;
        }

        let mut mfcc = vec![0.0_f32; n_mfcc];
        for (c, out_c) in mfcc.iter_mut().enumerate() {
            let k_idx = (c + 1) as f32;
            let mut acc = 0.0_f32;
            for (m, &lm) in log_mel.iter().enumerate() {
                acc += lm * (PI * k_idx * ((m as f32) + 0.5) / (n_filters as f32)).cos();
            }
            *out_c = dct_scale * acc;
        }

        raw_mfccs.push(mfcc);
        low_list.push(low_r);
        mid_list.push(mid_r);
        high_list.push(high_r);
        flat_list.push(flat);
        flux_list.push(flux);
    }

    let cmvn_thresh = if noise_suppress && noise_rms_est > 0.0 {
        (peak_rms * 0.05).max(noise_rms_est * 1.45)
    } else {
        peak_rms * 0.05
    };
    let active_mask: Vec<bool> = rms_list.iter().map(|&r| r > cmvn_thresh).collect();

    cmvn_normalize_2d(&mut raw_mfccs, &active_mask);

    let mut deltas = vec![vec![0.0_f32; n_mfcc]; n_frames];
    for (t, delta_row) in deltas.iter_mut().enumerate().take(n_frames) {
        let tp1 = (t + 1).min(n_frames - 1);
        let tp2 = (t + 2).min(n_frames - 1);
        let tm1 = t.saturating_sub(1);
        let tm2 = t.saturating_sub(2);
        for d in 0..n_mfcc {
            delta_row[d] = (2.0 * (raw_mfccs[tp2][d] - raw_mfccs[tm2][d])
                + (raw_mfccs[tp1][d] - raw_mfccs[tm1][d]))
                / 10.0;
        }
    }
    cmvn_normalize_2d(&mut deltas, &active_mask);

    let mut frames = Vec::with_capacity(n_frames);
    for t in 0..n_frames {
        let mut feat = Vec::with_capacity(n_mfcc * 2);
        feat.extend_from_slice(&raw_mfccs[t]);
        for &dv in &deltas[t] {
            feat.push(0.7 * dv);
        }
        let norm_sq: f64 = feat.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let norm = norm_sq.sqrt();
        if norm > 1e-9 {
            let inv = (1.0 / norm) as f32;
            for v in &mut feat {
                *v *= inv;
            }
        } else {
            let u = 1.0 / ((n_mfcc * 2) as f32).sqrt();
            feat.fill(u);
        }

        frames.push(ExtractedSpeechFrame {
            t_s: times_list[t],
            rms: rms_list[t],
            zcr: zcr_list[t],
            low_ratio: low_list[t],
            mid_ratio: mid_list[t],
            high_ratio: high_list[t],
            flatness: flat_list[t],
            flux: flux_list[t],
            mfcc_cmvn: feat,
        });
    }
    Ok(frames)
}

/// Extract 10 ms cochlear & articulatory frames from WAV bytes.
pub fn extract_speech_frames_from_wav(
    wav_bytes: &[u8],
) -> Result<Vec<ExtractedSpeechFrame>, String> {
    extract_speech_frames_from_wav_opts(wav_bytes, false)
}

/// Extract 10 ms cochlear & articulatory frames from WAV bytes with optional spectral noise suppression.
pub fn extract_speech_frames_from_wav_opts(
    wav_bytes: &[u8],
    noise_suppress: bool,
) -> Result<Vec<ExtractedSpeechFrame>, String> {
    let (sr, pcm) = decode_wav_pcm16(wav_bytes)?;
    extract_speech_frames_from_pcm_opts(&pcm, sr, noise_suppress)
}

#[inline]
fn cosine_dist(a: &[f32], b: &[f32]) -> f32 {
    let k = a.len().min(b.len());
    if k == 0 {
        return 1.0;
    }
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for idx in 0..k {
        let va = a[idx] as f64;
        let vb = b[idx] as f64;
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    if na <= 1e-9 || nb <= 1e-9 {
        return 1.0;
    }
    let cos = (dot / (na.sqrt() * nb.sqrt())).clamp(-1.0, 1.0);
    (1.0 - cos) as f32
}

/// Sakoe-Chiba banded symmetric DTW cosine distance normalized by `(len_a + len_b)`.
pub fn dtw_speech_distance_rs(
    seq_a: &[Vec<f32>],
    seq_b: &[Vec<f32>],
    band_ratio: f32,
) -> Result<f32, String> {
    if seq_a.is_empty() || seq_b.is_empty() {
        return Err("speech sequences must be non-empty".to_string());
    }
    if !band_ratio.is_finite() || band_ratio <= 0.0 {
        return Err("band_ratio must be positive and finite".to_string());
    }

    let n = seq_a.len();
    let m = seq_b.len();
    let diff = n.abs_diff(m);
    let radius = ((n.max(m) as f32) * band_ratio).ceil() as usize + diff + 2;
    let inf = 1e20_f32;

    let mut prev = vec![inf; m];
    let mut curr = vec![inf; m];

    let d00 = cosine_dist(&seq_a[0], &seq_b[0]);
    prev[0] = 2.0 * d00;
    let j_limit_0 = radius.min(m - 1);
    for j in 1..=j_limit_0 {
        let dij = cosine_dist(&seq_a[0], &seq_b[j]);
        prev[j] = prev[j - 1] + dij;
    }

    for (i, a_frame) in seq_a.iter().enumerate().skip(1) {
        curr.fill(inf);
        let j_center = (i * (m - 1)) / (n - 1).max(1);
        let j_lo = j_center.saturating_sub(radius);
        let j_hi = (j_center + radius).min(m - 1);

        for j in j_lo..=j_hi {
            let dij = cosine_dist(a_frame, &seq_b[j]);
            let mut best = prev[j] + dij; // (i-1, j) -> +1*d
            if j > 0 {
                let c_diag = prev[j - 1] + 2.0 * dij; // (i-1, j-1) -> +2*d
                if c_diag < best {
                    best = c_diag;
                }
                let c_left = curr[j - 1] + dij; // (i, j-1) -> +1*d
                if c_left < best {
                    best = c_left;
                }
            }
            curr[j] = best;
        }
        std::mem::swap(&mut prev, &mut curr);
    }

    let dist = prev[m - 1] / ((n + m) as f32);
    Ok(dist.clamp(0.0, 2.0))
}

/// Open-begin / open-end subsequence DTW finding best matching span of `template` inside `utterance`.
pub fn subsequence_dtw_best_match_rs(
    utterance: &[Vec<f32>],
    template: &[Vec<f32>],
) -> Result<(f32, usize, usize), String> {
    if utterance.is_empty() || template.is_empty() {
        return Err("utterance and template must be non-empty".to_string());
    }

    let _n = utterance.len();
    let m = template.len();
    let inf = 1e20_f32;

    let mut prev_cost = vec![inf; m];
    let mut curr_cost = vec![inf; m];
    let mut prev_start = vec![0usize; m];
    let mut curr_start = vec![0usize; m];

    let d00 = cosine_dist(&utterance[0], &template[0]);
    prev_cost[0] = 2.0 * d00;
    prev_start[0] = 0;
    for j in 1..m {
        let d0j = cosine_dist(&utterance[0], &template[j]);
        prev_cost[j] = prev_cost[j - 1] + d0j;
        prev_start[j] = 0;
    }

    let min_span = ((m as f32) * 0.45).floor().max(1.0) as usize;
    let max_span = ((m as f32) * 2.25).ceil().max(2.0) as usize;

    let mut best_norm_dist = inf;
    let mut best_span = (0usize, 0usize);
    let mut fallback_norm = prev_cost[m - 1] / ((m + 1) as f32);
    let mut fallback_span = (0usize, 0usize);

    if 1 >= min_span && 1 <= max_span {
        best_norm_dist = fallback_norm;
        best_span = (0, 0);
    }

    for (i, u_frame) in utterance.iter().enumerate().skip(1) {
        let di0 = cosine_dist(u_frame, &template[0]);
        curr_cost[0] = 2.0 * di0;
        curr_start[0] = i;

        for (j, t_frame) in template.iter().enumerate().skip(1) {
            let dij = cosine_dist(u_frame, t_frame);
            let c_diag = prev_cost[j - 1] + 2.0 * dij;
            let c_up = prev_cost[j] + dij;
            let c_left = curr_cost[j - 1] + dij;

            if c_diag <= c_up && c_diag <= c_left {
                curr_cost[j] = c_diag;
                curr_start[j] = prev_start[j - 1];
            } else if c_up <= c_left {
                curr_cost[j] = c_up;
                curr_start[j] = prev_start[j];
            } else {
                curr_cost[j] = c_left;
                curr_start[j] = curr_start[j - 1];
            }
        }

        let st = curr_start[m - 1];
        let span = i + 1 - st;
        let norm = curr_cost[m - 1] / ((m + span) as f32);
        if norm < fallback_norm {
            fallback_norm = norm;
            fallback_span = (st, i);
        }
        if span >= min_span && span <= max_span && norm < best_norm_dist {
            best_norm_dist = norm;
            best_span = (st, i);
        }

        std::mem::swap(&mut prev_cost, &mut curr_cost);
        std::mem::swap(&mut prev_start, &mut curr_start);
    }

    if best_norm_dist >= inf * 0.5 {
        Ok((
            fallback_norm.clamp(0.0, 2.0),
            fallback_span.0,
            fallback_span.1,
        ))
    } else {
        Ok((best_norm_dist.clamp(0.0, 2.0), best_span.0, best_span.1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_formant_chirp(sr: u32, dur_s: f32, f0: f32, f1_start: f32, f1_end: f32) -> Vec<f32> {
        let n = ((sr as f32) * dur_s) as usize;
        let mut out = Vec::with_capacity(n);
        let mut phase1 = 0.0_f32;
        for i in 0..n {
            let t = (i as f32) / (sr as f32);
            let frac = t / dur_s.max(1e-4);
            let f1 = f1_start + (f1_end - f1_start) * frac;
            phase1 += 2.0 * PI * f1 / (sr as f32);
            let env = (t / 0.03).min(1.0) * ((dur_s - t) / 0.03).clamp(0.0, 1.0);
            let s = env * (0.45 * (2.0 * PI * f0 * t).sin() + 0.55 * phase1.sin());
            out.push(s);
        }
        out
    }

    #[test]
    fn test_speech_frames_and_cmvn_normalized() {
        let sig = synth_formant_chirp(16000, 0.35, 130.0, 450.0, 1450.0);
        let frames = extract_speech_frames_from_pcm(&sig, 16000).unwrap();
        assert!(frames.len() >= 25);
        for f in &frames {
            assert_eq!(f.mfcc_cmvn.len(), 24);
            let norm: f32 = f.mfcc_cmvn.iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-4, "norm={norm}");
        }
    }

    #[test]
    fn test_dtw_self_warp_and_subsequence_spotting() {
        let word_a = synth_formant_chirp(16000, 0.32, 120.0, 420.0, 1800.0);
        let word_a_fast_highpitch = synth_formant_chirp(16000, 0.26, 210.0, 440.0, 1850.0);
        let word_b = synth_formant_chirp(16000, 0.32, 140.0, 2600.0, 600.0);

        let fa: Vec<Vec<f32>> = extract_speech_frames_from_pcm(&word_a, 16000)
            .unwrap()
            .into_iter()
            .map(|f| f.mfcc_cmvn)
            .collect();
        let fa2: Vec<Vec<f32>> = extract_speech_frames_from_pcm(&word_a_fast_highpitch, 16000)
            .unwrap()
            .into_iter()
            .map(|f| f.mfcc_cmvn)
            .collect();
        let fb: Vec<Vec<f32>> = extract_speech_frames_from_pcm(&word_b, 16000)
            .unwrap()
            .into_iter()
            .map(|f| f.mfcc_cmvn)
            .collect();

        let d_self = dtw_speech_distance_rs(&fa, &fa, 0.30).unwrap();
        let d_same = dtw_speech_distance_rs(&fa, &fa2, 0.35).unwrap();
        let d_diff = dtw_speech_distance_rs(&fa, &fb, 0.35).unwrap();

        assert!(d_self < 1e-4, "d_self={d_self}");
        assert!(d_same < d_diff, "d_same={d_same}, d_diff={d_diff}");

        let mut phrase = Vec::new();
        phrase.extend(vec![0.0_f32; 3200]);
        phrase.extend(word_a.iter().copied());
        phrase.extend(vec![0.0_f32; 2400]);
        phrase.extend(word_b.iter().copied());

        let fp: Vec<Vec<f32>> = extract_speech_frames_from_pcm(&phrase, 16000)
            .unwrap()
            .into_iter()
            .map(|f| f.mfcc_cmvn)
            .collect();
        let (sub_d, st, en) = subsequence_dtw_best_match_rs(&fp, &fa).unwrap();
        assert!(sub_d < 0.25, "sub_d={sub_d}");
        assert!(
            st >= 10 && en < fp.len() / 2 + 8,
            "st={st}, en={en}, len={}",
            fp.len()
        );
    }

    #[test]
    fn test_noise_suppressed_speech_extraction_stabilizes_dtw() {
        let clean = synth_formant_chirp(16000, 0.35, 135.0, 500.0, 1750.0);
        let mut padded_clean = vec![0.0_f32; 2400];
        padded_clean.extend_from_slice(&clean);
        padded_clean.extend(vec![0.0_f32; 2400]);

        let mut noisy = padded_clean.clone();
        let mut prng: u64 = 0x123456789ABCDEF1;
        for s in &mut noisy {
            prng = prng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let white = ((prng >> 33) as f32) / 1073741823.5 - 1.0;
            *s += 0.045 * white;
        }

        let f_clean: Vec<Vec<f32>> =
            extract_speech_frames_from_pcm_opts(&padded_clean, 16000, false)
                .unwrap()
                .into_iter()
                .map(|f| f.mfcc_cmvn)
                .collect();
        let f_raw_noisy: Vec<Vec<f32>> = extract_speech_frames_from_pcm_opts(&noisy, 16000, false)
            .unwrap()
            .into_iter()
            .map(|f| f.mfcc_cmvn)
            .collect();
        let f_sup_noisy: Vec<Vec<f32>> = extract_speech_frames_from_pcm_opts(&noisy, 16000, true)
            .unwrap()
            .into_iter()
            .map(|f| f.mfcc_cmvn)
            .collect();

        let d_raw = dtw_speech_distance_rs(&f_clean, &f_raw_noisy, 0.35).unwrap();
        let d_sup = dtw_speech_distance_rs(&f_clean, &f_sup_noisy, 0.35).unwrap();
        assert!(
            d_sup <= d_raw + 0.05 && d_sup < 0.70,
            "raw={d_raw}, sup={d_sup}"
        );
    }
}
