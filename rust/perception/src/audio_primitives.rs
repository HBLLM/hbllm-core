//! Pure-Rust Layer-0 acoustic primitive extraction, additive/subtractive synthesis,
//! and phase-invariant spectral residual ALU.
//!
//! Operates strictly on raw WAV/PCM buffers with zero Python/GIL dependencies
//! and zero domain-specific semantic assumptions (acoustics & temporal envelope only).

use std::f32::consts::PI;

/// Domain-blind acoustic primitive extracted from a contiguous audio event.
#[derive(Debug, Clone, PartialEq)]
pub struct ExtractedAudioPrimitive {
    pub kind: String,
    pub start_s: f32,
    pub duration_s: f32,
    pub f0_hz: f32,
    pub f1_hz: f32,
    pub harmonics: Vec<f32>,
    pub spectral_centroid_hz: f32,
    pub bandwidth_hz: f32,
    pub spectral_flatness: f32,
    pub zcr: f32,
    pub gain: f32,
    pub attack_s: f32,
    pub decay_s: f32,
    pub sustain: f32,
    pub release_s: f32,
    pub confidence: f32,
}

/// Decode 16-bit PCM RIFF/WAVE bytes (mono or stereo) into `(sample_rate, mono_f32)`.
pub fn decode_wav_pcm16(wav_bytes: &[u8]) -> Result<(u32, Vec<f32>), String> {
    if wav_bytes.len() < 44 {
        return Err("WAV buffer too short (< 44 bytes)".to_string());
    }
    if &wav_bytes[0..4] != b"RIFF" || &wav_bytes[8..12] != b"WAVE" {
        return Err("Invalid RIFF/WAVE header".to_string());
    }

    let mut pos = 12usize;
    let mut sample_rate: Option<u32> = None;
    let mut channels: u16 = 1;
    let mut bits_per_sample: u16 = 16;
    let mut audio_format: u16 = 1;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= wav_bytes.len() {
        let chunk_id = &wav_bytes[pos..pos + 4];
        let chunk_size = u32::from_le_bytes([
            wav_bytes[pos + 4],
            wav_bytes[pos + 5],
            wav_bytes[pos + 6],
            wav_bytes[pos + 7],
        ]) as usize;
        pos += 8;
        let end = pos.saturating_add(chunk_size).min(wav_bytes.len());
        let payload = &wav_bytes[pos..end];

        if chunk_id == b"fmt " && payload.len() >= 16 {
            audio_format = u16::from_le_bytes([payload[0], payload[1]]);
            channels = u16::from_le_bytes([payload[2], payload[3]]);
            sample_rate = Some(u32::from_le_bytes([
                payload[4], payload[5], payload[6], payload[7],
            ]));
            bits_per_sample = u16::from_le_bytes([payload[14], payload[15]]);
        } else if chunk_id == b"data" {
            data_slice = Some(payload);
        }

        pos = end;
        if chunk_size % 2 == 1 && pos < wav_bytes.len() {
            pos += 1;
        }
    }

    let sr = sample_rate.ok_or_else(|| "WAV missing fmt chunk".to_string())?;
    if sr < 1000 {
        return Err(format!("sample_rate must be >= 1000 Hz, got {sr}"));
    }
    if audio_format != 1 {
        return Err(format!(
            "Unsupported WAV format {audio_format} (expected PCM=1)"
        ));
    }
    if bits_per_sample != 16 {
        return Err(format!(
            "Unsupported bits_per_sample {bits_per_sample} (expected 16)"
        ));
    }
    if channels == 0 || channels > 2 {
        return Err(format!(
            "Unsupported channel count {channels} (expected 1 or 2)"
        ));
    }
    let data = data_slice.ok_or_else(|| "WAV missing data chunk".to_string())?;
    let frame_bytes = (channels as usize) * 2;
    let num_frames = data.len() / frame_bytes;
    if num_frames == 0 {
        return Err("WAV contains zero audio frames".to_string());
    }

    let mut samples = Vec::with_capacity(num_frames);
    for frame in data[..num_frames * frame_bytes].chunks_exact(frame_bytes) {
        if channels == 1 {
            let s = i16::from_le_bytes([frame[0], frame[1]]) as f32 / 32768.0;
            samples.push(s);
        } else {
            let l = i16::from_le_bytes([frame[0], frame[1]]) as f32 / 32768.0;
            let r = i16::from_le_bytes([frame[2], frame[3]]) as f32 / 32768.0;
            samples.push(0.5 * (l + r));
        }
    }

    Ok((sr, samples))
}

/// Encode mono `f32` samples (`[-1.0, 1.0]`) into 16-bit PCM RIFF/WAVE bytes.
pub fn encode_wav_pcm16(samples: &[f32], sample_rate: u32) -> Result<Vec<u8>, String> {
    if sample_rate < 1000 {
        return Err(format!("sample_rate must be >= 1000 Hz, got {sample_rate}"));
    }
    if samples.is_empty() {
        return Err("samples must be non-empty".to_string());
    }
    let data_bytes = (samples.len() * 2) as u32;
    let riff_size = 36u32.saturating_add(data_bytes);
    let byte_rate = sample_rate * 2;

    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());

    for &s in samples {
        let clamped = s.clamp(-1.0, 1.0);
        let q = (clamped * 32767.0).round() as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
    Ok(out)
}

fn fft_radix2_real_mag(frame: &[f32]) -> Vec<f32> {
    let n = frame.len();
    debug_assert!(n.is_power_of_two());
    let mut re = frame.to_vec();
    let mut im = vec![0.0f32; n];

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
        }
    }

    let mut len = 2usize;
    while len <= n {
        let ang = -2.0 * PI / (len as f32);
        let wlen_re = ang.cos();
        let wlen_im = ang.sin();
        let half = len >> 1;
        for i in (0..n).step_by(len) {
            let mut w_re = 1.0f32;
            let mut w_im = 0.0f32;
            for k in 0..half {
                let u_re = re[i + k];
                let u_im = im[i + k];
                let t_re = re[i + k + half] * w_re - im[i + k + half] * w_im;
                let t_im = re[i + k + half] * w_im + im[i + k + half] * w_re;
                re[i + k] = u_re + t_re;
                im[i + k] = u_im + t_im;
                re[i + k + half] = u_re - t_re;
                im[i + k + half] = u_im - t_im;
                let next_re = w_re * wlen_re - w_im * wlen_im;
                let next_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
                w_im = next_im;
            }
        }
        len <<= 1;
    }

    let bins = (n / 2) + 1;
    let scale = 2.0 / (n as f32);
    (0..bins)
        .map(|k| (re[k] * re[k] + im[k] * im[k]).sqrt() * scale)
        .collect()
}

#[derive(Debug, Clone)]
struct FrameMetrics {
    start_sample: usize,
    rms: f32,
    zcr: f32,
    f0_hz: f32,
    centroid_hz: f32,
    bandwidth_hz: f32,
    flatness: f32,
    peak_to_mean: f32,
    mag: Vec<f32>,
}

fn estimate_f0_acf(windowed: &[f32], sample_rate: u32) -> f32 {
    let n = windowed.len();
    let sr = sample_rate as f32;
    let lag_min = ((sr / 4000.0).floor() as usize).max(2);
    let lag_max = ((sr / 45.0).ceil() as usize).min(n.saturating_sub(2));
    if lag_min >= lag_max {
        return 0.0;
    }

    let energy: f32 = windowed.iter().map(|v| v * v).sum();
    if energy <= 1e-8 {
        return 0.0;
    }

    let mut acf = vec![0.0f32; lag_max + 1];
    let mut global_max = 0.0f32;
    for (lag, acf_slot) in acf.iter_mut().enumerate().take(lag_max + 1).skip(lag_min) {
        let mut sum = 0.0f32;
        let limit = n - lag;
        for i in 0..limit {
            sum += windowed[i] * windowed[i + lag];
        }
        let norm = sum / energy;
        *acf_slot = norm;
        if norm > global_max {
            global_max = norm;
        }
    }

    if global_max < 0.35 {
        return 0.0;
    }

    // Choose the smallest-lag local peak reaching >= 85% of global max (avoids octave-down jumps).
    let thresh = global_max * 0.85;
    let mut chosen_lag: Option<usize> = None;
    for lag in (lag_min + 1)..lag_max {
        if acf[lag] >= thresh && acf[lag] >= acf[lag - 1] && acf[lag] >= acf[lag + 1] {
            chosen_lag = Some(lag);
            break;
        }
    }
    let lag = chosen_lag.unwrap_or_else(|| {
        let mut best_l = lag_min;
        let mut best_v = acf[lag_min];
        for (l, &v) in acf.iter().enumerate().take(lag_max + 1).skip(lag_min + 1) {
            if v > best_v {
                best_v = v;
                best_l = l;
            }
        }
        best_l
    });

    // Parabolic refinement around chosen lag.
    let refined = if lag > lag_min && lag < lag_max {
        let y0 = acf[lag - 1];
        let y1 = acf[lag];
        let y2 = acf[lag + 1];
        let denom = y0 - 2.0 * y1 + y2;
        if denom.abs() > 1e-6 {
            let delta = 0.5 * (y0 - y2) / denom;
            (lag as f32) + delta.clamp(-0.5, 0.5)
        } else {
            lag as f32
        }
    } else {
        lag as f32
    };

    if refined > 0.5 {
        sr / refined
    } else {
        0.0
    }
}

fn analyze_frames(samples: &[f32], sample_rate: u32) -> (usize, usize, Vec<FrameMetrics>) {
    let frame_len = if samples.len() >= 512 {
        512
    } else {
        let mut p = 64usize;
        while p * 2 <= samples.len() && p < 512 {
            p *= 2;
        }
        p
    };
    let hop = (frame_len / 2).max(16);
    let hann: Vec<f32> = (0..frame_len)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * (i as f32) / (frame_len as f32)).cos()))
        .collect();

    let mut frames = Vec::new();
    let mut start = 0usize;
    let sr = sample_rate as f32;
    let bin_hz = sr / (frame_len as f32);

    while start < samples.len() {
        let mut raw = vec![0.0f32; frame_len];
        let end = (start + frame_len).min(samples.len());
        let len = end - start;
        raw[..len].copy_from_slice(&samples[start..end]);

        let rms = (raw.iter().map(|v| v * v).sum::<f32>() / (frame_len as f32)).sqrt();
        let mut crossings = 0usize;
        for i in 1..len {
            if (raw[i - 1] >= 0.0) != (raw[i] >= 0.0) {
                crossings += 1;
            }
        }
        let zcr = if len > 1 {
            (crossings as f32) / ((len - 1) as f32)
        } else {
            0.0
        };

        let mut windowed = vec![0.0f32; frame_len];
        for i in 0..frame_len {
            windowed[i] = raw[i] * hann[i];
        }

        let mag = fft_radix2_real_mag(&windowed);
        let f0_hz = estimate_f0_acf(&windowed, sample_rate);

        let bins = mag.len();
        let mut sum_mag = 0.0f32;
        let mut weighted_freq = 0.0f32;
        let mut log_sum = 0.0f32;
        let mut peak_mag = 0.0f32;
        let valid_bins = bins.saturating_sub(1).max(1);

        for (k, &m) in mag.iter().enumerate().skip(1) {
            let f = (k as f32) * bin_hz;
            sum_mag += m;
            weighted_freq += f * m;
            log_sum += (m + 1e-9).ln();
            if m > peak_mag {
                peak_mag = m;
            }
        }

        let centroid_hz = if sum_mag > 1e-8 {
            weighted_freq / sum_mag
        } else {
            0.0
        };

        let mut bw_acc = 0.0f32;
        for (k, &m) in mag.iter().enumerate().skip(1) {
            let diff = (k as f32) * bin_hz - centroid_hz;
            bw_acc += diff * diff * m;
        }
        let bandwidth_hz = if sum_mag > 1e-8 {
            (bw_acc / sum_mag).sqrt()
        } else {
            0.0
        };

        let arith_mean = sum_mag / (valid_bins as f32);
        let geo_mean = (log_sum / (valid_bins as f32)).exp();
        let flatness = if arith_mean > 1e-8 {
            (geo_mean / arith_mean).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let peak_to_mean = if arith_mean > 1e-8 {
            peak_mag / arith_mean
        } else {
            0.0
        };

        frames.push(FrameMetrics {
            start_sample: start,
            rms,
            zcr,
            f0_hz,
            centroid_hz,
            bandwidth_hz,
            flatness,
            peak_to_mean,
            mag,
        });

        if end == samples.len() {
            break;
        }
        start += hop;
    }

    (frame_len, hop, frames)
}

fn median_f32(vals: &mut [f32]) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let mid = vals.len() / 2;
    if vals.len().is_multiple_of(2) {
        0.5 * (vals[mid - 1] + vals[mid])
    } else {
        vals[mid]
    }
}

fn extract_harmonic_weights(
    frames: &[&FrameMetrics],
    f0_hz: f32,
    sample_rate: u32,
    frame_len: usize,
) -> Vec<f32> {
    if f0_hz < 40.0 || frames.is_empty() {
        return vec![1.0];
    }
    let bin_hz = (sample_rate as f32) / (frame_len as f32);
    let nyquist = (sample_rate as f32) * 0.48;
    let bins = frames[0].mag.len();
    let mut avg_mag = vec![0.0f32; bins];
    for fm in frames {
        for (acc, &v) in avg_mag.iter_mut().zip(fm.mag.iter()) {
            *acc += v;
        }
    }
    let inv_n = 1.0 / (frames.len() as f32);
    for acc in &mut avg_mag {
        *acc *= inv_n;
    }

    let mut weights = Vec::with_capacity(6);
    for h in 1..=6 {
        let target_hz = f0_hz * (h as f32);
        if target_hz >= nyquist {
            break;
        }
        let center_bin = (target_hz / bin_hz).round() as isize;
        let lo = (center_bin - 2).max(1) as usize;
        let hi = (center_bin + 2).min((bins - 1) as isize) as usize;
        let mut peak = 0.0f32;
        for &v in &avg_mag[lo..=hi] {
            if v > peak {
                peak = v;
            }
        }
        weights.push(peak);
    }

    if weights.is_empty() || weights[0] <= 1e-7 {
        return vec![1.0];
    }
    let f0_amp = weights[0];
    let mut norm: Vec<f32> = weights
        .into_iter()
        .map(|w| (w / f0_amp).clamp(0.0, 2.0))
        .collect();
    norm[0] = 1.0;
    norm
}

/// Extract domain-blind acoustic primitives from mono `f32` PCM samples.
pub fn extract_audio_primitives_from_pcm(
    samples: &[f32],
    sample_rate: u32,
    energy_threshold: f32,
    min_duration_s: f32,
    max_events: usize,
) -> Result<Vec<ExtractedAudioPrimitive>, String> {
    if sample_rate < 1000 {
        return Err(format!("sample_rate must be >= 1000 Hz, got {sample_rate}"));
    }
    if samples.is_empty() {
        return Err("samples must be non-empty".to_string());
    }
    if energy_threshold <= 0.0 {
        return Err("energy_threshold must be > 0".to_string());
    }
    if min_duration_s <= 0.0 {
        return Err("min_duration_s must be > 0".to_string());
    }
    if max_events == 0 {
        return Err("max_events must be >= 1".to_string());
    }

    let (frame_len, hop, frames) = analyze_frames(samples, sample_rate);
    if frames.is_empty() {
        return Ok(Vec::new());
    }

    // Segment active regions; also split on sharp valley + onset flux.
    let mut segments: Vec<(usize, usize)> = Vec::new();
    let mut seg_start: Option<usize> = None;
    let mut running_peak = 0.0f32;
    let mut valley_seen = false;

    for (idx, fm) in frames.iter().enumerate() {
        let active = fm.rms > energy_threshold;
        match seg_start {
            None => {
                if active {
                    seg_start = Some(idx);
                    running_peak = fm.rms;
                    valley_seen = false;
                }
            }
            Some(s_idx) => {
                if !active {
                    segments.push((s_idx, idx - 1));
                    seg_start = None;
                    running_peak = 0.0;
                    valley_seen = false;
                } else {
                    if fm.rms < running_peak * 0.35 {
                        valley_seen = true;
                    }
                    let prev_rms = frames[idx - 1].rms;
                    if valley_seen && fm.rms > prev_rms * 2.0 && idx > s_idx {
                        segments.push((s_idx, idx - 1));
                        seg_start = Some(idx);
                        running_peak = fm.rms;
                        valley_seen = false;
                    } else if fm.rms > running_peak {
                        running_peak = fm.rms;
                    }
                }
            }
        }
    }
    if let Some(s_idx) = seg_start {
        segments.push((s_idx, frames.len() - 1));
    }

    let sr = sample_rate as f32;
    let hop_s = (hop as f32) / sr;
    let pulse_min_dur = min_duration_s.min(0.015);

    let mut out = Vec::new();
    for (s_idx, e_idx) in segments {
        let seg_frames: Vec<&FrameMetrics> = frames[s_idx..=e_idx].iter().collect();
        let start_sample = seg_frames[0].start_sample;
        let end_sample =
            (seg_frames[seg_frames.len() - 1].start_sample + frame_len).min(samples.len());
        let start_s = (start_sample as f32) / sr;
        let duration_s = ((end_sample - start_sample) as f32) / sr;
        let peak_rms = seg_frames.iter().map(|f| f.rms).fold(0.0f32, f32::max);

        if duration_s < min_duration_s
            && !(duration_s >= pulse_min_dur && peak_rms >= energy_threshold * 2.0)
        {
            continue;
        }

        let mean_rms = seg_frames.iter().map(|f| f.rms).sum::<f32>() / (seg_frames.len() as f32);
        let gain = (peak_rms * 1.414).clamp(0.02, 1.0);

        // ADSR estimate across segment frames.
        let mut peak_idx = 0usize;
        for (i, fm) in seg_frames.iter().enumerate() {
            if fm.rms >= peak_rms * 0.95 {
                peak_idx = i;
                break;
            }
        }
        let attack_s = ((peak_idx + 1) as f32 * hop_s).min(duration_s * 0.5);
        let mut release_frames = 0usize;
        for fm in seg_frames.iter().rev() {
            if fm.rms < peak_rms * 0.5 {
                release_frames += 1;
            } else {
                break;
            }
        }
        let release_s = ((release_frames.max(1)) as f32 * hop_s).min(duration_s * 0.5);
        let sustain = if peak_rms > 1e-6 {
            (mean_rms / peak_rms).clamp(0.05, 1.0)
        } else {
            0.5
        };
        let decay_s = (duration_s * 0.15).clamp(0.005, 0.15);

        let n_f = seg_frames.len();
        let third = (n_f / 3).max(1);
        let mut f0_vals: Vec<f32> = seg_frames[..third]
            .iter()
            .map(|f| f.f0_hz)
            .filter(|&v| v >= 40.0)
            .collect();
        let mut f1_vals: Vec<f32> = seg_frames[n_f.saturating_sub(third)..]
            .iter()
            .map(|f| f.f0_hz)
            .filter(|&v| v >= 40.0)
            .collect();
        let mut all_f0: Vec<f32> = seg_frames
            .iter()
            .map(|f| f.f0_hz)
            .filter(|&v| v >= 40.0)
            .collect();

        let overall_f0 = median_f32(&mut all_f0);
        let f0_hz = if f0_vals.is_empty() {
            overall_f0
        } else {
            median_f32(&mut f0_vals)
        };
        let f1_hz = if f1_vals.is_empty() {
            f0_hz
        } else {
            median_f32(&mut f1_vals)
        };

        let mut centroid_vals: Vec<f32> = seg_frames.iter().map(|f| f.centroid_hz).collect();
        let mut bw_vals: Vec<f32> = seg_frames.iter().map(|f| f.bandwidth_hz).collect();
        let mut flat_vals: Vec<f32> = seg_frames.iter().map(|f| f.flatness).collect();
        let mut zcr_vals: Vec<f32> = seg_frames.iter().map(|f| f.zcr).collect();
        let mut ptm_vals: Vec<f32> = seg_frames.iter().map(|f| f.peak_to_mean).collect();

        let spectral_centroid_hz = median_f32(&mut centroid_vals);
        let bandwidth_hz = median_f32(&mut bw_vals).max(40.0);
        let spectral_flatness = median_f32(&mut flat_vals);
        let zcr = median_f32(&mut zcr_vals);
        let peak_to_mean = median_f32(&mut ptm_vals);

        let harmonics = extract_harmonic_weights(&seg_frames, overall_f0, sample_rate, frame_len);
        let upper_harmonic_sum: f32 = harmonics.iter().skip(1).sum();

        let is_chirp =
            f0_hz >= 40.0 && f1_hz >= 40.0 && ((f1_hz - f0_hz).abs() / f0_hz.max(f1_hz)) >= 0.10;
        let is_noise = spectral_flatness >= 0.35 || (zcr >= 0.30 && peak_to_mean < 4.5);

        let (kind, out_f0, out_f1, out_harmonics, confidence) =
            if duration_s <= 0.14 && attack_s <= 0.04 && !is_chirp {
                let pulse_f0 = if overall_f0 >= 40.0 {
                    overall_f0
                } else {
                    spectral_centroid_hz.clamp(80.0, 2000.0)
                };
                ("pulse".to_string(), pulse_f0, pulse_f0, vec![1.0], 0.90)
            } else if is_noise {
                (
                    "noise".to_string(),
                    0.0,
                    0.0,
                    vec![1.0],
                    spectral_flatness.clamp(0.55, 0.98),
                )
            } else if is_chirp {
                ("chirp".to_string(), f0_hz, f1_hz, vec![1.0], 0.90)
            } else if overall_f0 >= 40.0 && upper_harmonic_sum >= 0.22 {
                (
                    "harmonic".to_string(),
                    overall_f0,
                    overall_f0,
                    harmonics,
                    0.92,
                )
            } else {
                let tone_f0 = if overall_f0 >= 40.0 {
                    overall_f0
                } else {
                    spectral_centroid_hz.max(60.0)
                };
                ("tone".to_string(), tone_f0, tone_f0, vec![1.0], 0.88)
            };

        out.push(ExtractedAudioPrimitive {
            kind,
            start_s,
            duration_s,
            f0_hz: out_f0,
            f1_hz: out_f1,
            harmonics: out_harmonics,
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
        });

        if out.len() >= max_events {
            break;
        }
    }

    Ok(out)
}

fn adsr_gain(t: f32, dur: f32, attack_s: f32, decay_s: f32, sustain: f32, release_s: f32) -> f32 {
    if dur <= 0.0 || t < 0.0 || t > dur {
        return 0.0;
    }
    let a = attack_s.clamp(0.001, dur * 0.5);
    let r = release_s.clamp(0.001, dur * 0.5);
    let d = decay_s.clamp(0.0, (dur - a - r).max(0.0));
    let s = sustain.clamp(0.05, 1.0);

    if t < a {
        return t / a;
    }
    if t < a + d && d > 1e-5 {
        let frac = (t - a) / d;
        return 1.0 - frac * (1.0 - s);
    }
    if t > dur - r {
        let rem = ((dur - t) / r).clamp(0.0, 1.0);
        return s * rem;
    }
    s
}

/// Deterministically synthesize symbolic audio primitives into mono `f32` PCM samples.
pub fn synthesize_primitives_to_pcm(
    primitives: &[ExtractedAudioPrimitive],
    sample_rate: u32,
    total_duration_s: f32,
) -> Result<Vec<f32>, String> {
    if sample_rate < 1000 {
        return Err(format!("sample_rate must be >= 1000 Hz, got {sample_rate}"));
    }
    let max_end = primitives
        .iter()
        .map(|p| p.start_s.max(0.0) + p.duration_s.max(0.01))
        .fold(0.0f32, f32::max);
    let dur = total_duration_s.max(max_end).max(0.05);
    let total_samples = ((dur * (sample_rate as f32)).ceil() as usize).max(1);
    let mut out = vec![0.0f32; total_samples];
    let sr = sample_rate as f32;

    for (idx, prim) in primitives.iter().enumerate() {
        let start_idx = ((prim.start_s.max(0.0) * sr).round() as usize).min(total_samples);
        let len_samples = (prim.duration_s.max(0.01) * sr).round() as usize;
        let end_idx = (start_idx + len_samples).min(total_samples);
        if end_idx <= start_idx {
            continue;
        }
        let dur_p = (end_idx - start_idx) as f32 / sr;
        let gain = prim.gain.clamp(0.0, 1.0);

        if prim.kind == "noise" {
            // Deterministic xorshift32 noise filtered with a 2nd-order RBJ bandpass filter.
            let fc = prim.spectral_centroid_hz.clamp(80.0, sr * 0.45);
            let q = (fc / prim.bandwidth_hz.max(60.0)).clamp(0.5, 10.0);
            let w0 = 2.0 * PI * fc / sr;
            let alpha = w0.sin() / (2.0 * q);
            let b0 = alpha;
            let b2 = -alpha;
            let a0 = 1.0 + alpha;
            let a1 = -2.0 * w0.cos();
            let a2 = 1.0 - alpha;

            let mut x1 = 0.0f32;
            let mut x2 = 0.0f32;
            let mut y1 = 0.0f32;
            let mut y2 = 0.0f32;
            let mut rng = 0x9E37_79B9u32 ^ ((idx as u32).wrapping_add(1).wrapping_mul(0x85EB_CA6B));

            let mut buf = Vec::with_capacity(end_idx - start_idx);
            let mut sum_sq = 0.0f32;
            for _ in start_idx..end_idx {
                rng ^= rng << 13;
                rng ^= rng >> 17;
                rng ^= rng << 5;
                let white = ((rng as f32) / (u32::MAX as f32)) * 2.0 - 1.0;
                let y = (b0 * white + b2 * x2 - a1 * y1 - a2 * y2) / a0;
                x2 = x1;
                x1 = white;
                y2 = y1;
                y1 = y;
                sum_sq += y * y;
                buf.push(y);
            }
            let rms = (sum_sq / (buf.len().max(1) as f32)).sqrt().max(1e-5);
            let norm = (gain * 0.707) / rms;
            for (k, val) in buf.into_iter().enumerate() {
                let t = (k as f32) / sr;
                let env = adsr_gain(
                    t,
                    dur_p,
                    prim.attack_s,
                    prim.decay_s,
                    prim.sustain,
                    prim.release_s,
                );
                out[start_idx + k] += val * norm * env;
            }
            continue;
        }

        let mut phase = 0.0f32;
        let f0 = prim.f0_hz.max(40.0);
        let f1 = if prim.f1_hz >= 40.0 { prim.f1_hz } else { f0 };
        let harmonics = if prim.harmonics.is_empty() {
            vec![1.0]
        } else {
            prim.harmonics.clone()
        };
        let norm_h: f32 = harmonics.iter().map(|w| w * w).sum::<f32>().sqrt().max(1.0);

        for k in 0..(end_idx - start_idx) {
            let t = (k as f32) / sr;
            let frac = (t / dur_p).clamp(0.0, 1.0);
            let inst_freq = if prim.kind == "chirp" {
                f0 + (f1 - f0) * frac
            } else {
                f0
            };
            phase += 2.0 * PI * inst_freq / sr;

            let sample = if prim.kind == "pulse" {
                let damp = (-t * 32.0).exp();
                phase.sin() * damp
            } else if prim.kind == "harmonic" {
                let mut acc = 0.0f32;
                for (h_idx, &w) in harmonics.iter().enumerate() {
                    let mult = (h_idx + 1) as f32;
                    if inst_freq * mult < sr * 0.48 {
                        acc += w * (phase * mult).sin();
                    }
                }
                acc / norm_h
            } else {
                phase.sin()
            };

            let env = if prim.kind == "pulse" {
                1.0
            } else {
                adsr_gain(
                    t,
                    dur_p,
                    prim.attack_s,
                    prim.decay_s,
                    prim.sustain,
                    prim.release_s,
                )
            };
            out[start_idx + k] += sample * gain * env;
        }
    }

    for s in &mut out {
        *s = s.clamp(-1.0, 1.0);
    }
    Ok(out)
}

/// Phase-invariant normalized log-magnitude STFT residual in `[0.0, 1.0]`.
pub fn compute_pcm_spectral_residual(
    samples_a: &[f32],
    samples_b: &[f32],
    sample_rate: u32,
) -> Result<f32, String> {
    if sample_rate < 1000 {
        return Err(format!("sample_rate must be >= 1000 Hz, got {sample_rate}"));
    }
    if samples_a.is_empty() || samples_b.is_empty() {
        return Err("PCM buffers must be non-empty".to_string());
    }
    let max_len = samples_a.len().max(samples_b.len());
    let mut a = vec![0.0f32; max_len];
    let mut b = vec![0.0f32; max_len];
    a[..samples_a.len()].copy_from_slice(samples_a);
    b[..samples_b.len()].copy_from_slice(samples_b);

    let (_, _, frames_a) = analyze_frames(&a, sample_rate);
    let (_, _, frames_b) = analyze_frames(&b, sample_rate);
    let count = frames_a.len().min(frames_b.len());
    if count == 0 {
        return Ok(0.0);
    }

    let mut diff_sum = 0.0f64;
    let mut total_sum = 0.0f64;
    for idx in 0..count {
        for (&ma, &mb) in frames_a[idx]
            .mag
            .iter()
            .zip(frames_b[idx].mag.iter())
            .skip(1)
        {
            let la = (1.0 + 12.0 * ma).ln() as f64;
            let lb = (1.0 + 12.0 * mb).ln() as f64;
            diff_sum += (la - lb).abs();
            total_sum += la + lb;
        }
    }

    if total_sum < 1e-6 {
        return Ok(0.0);
    }
    Ok((diff_sum / total_sum).clamp(0.0, 1.0) as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_and_resynthesizes_all_five_sound_classes() {
        let sr = 16000u32;
        let primitives = vec![
            ExtractedAudioPrimitive {
                kind: "tone".to_string(),
                start_s: 0.05,
                duration_s: 0.25,
                f0_hz: 440.0,
                f1_hz: 440.0,
                harmonics: vec![1.0],
                spectral_centroid_hz: 440.0,
                bandwidth_hz: 50.0,
                spectral_flatness: 0.05,
                zcr: 0.05,
                gain: 0.7,
                attack_s: 0.01,
                decay_s: 0.02,
                sustain: 0.9,
                release_s: 0.02,
                confidence: 0.9,
            },
            ExtractedAudioPrimitive {
                kind: "harmonic".to_string(),
                start_s: 0.40,
                duration_s: 0.25,
                f0_hz: 220.0,
                f1_hz: 220.0,
                harmonics: vec![1.0, 0.6, 0.4, 0.25],
                spectral_centroid_hz: 450.0,
                bandwidth_hz: 200.0,
                spectral_flatness: 0.1,
                zcr: 0.05,
                gain: 0.7,
                attack_s: 0.01,
                decay_s: 0.02,
                sustain: 0.9,
                release_s: 0.02,
                confidence: 0.9,
            },
            ExtractedAudioPrimitive {
                kind: "chirp".to_string(),
                start_s: 0.75,
                duration_s: 0.30,
                f0_hz: 300.0,
                f1_hz: 900.0,
                harmonics: vec![1.0],
                spectral_centroid_hz: 600.0,
                bandwidth_hz: 200.0,
                spectral_flatness: 0.1,
                zcr: 0.1,
                gain: 0.7,
                attack_s: 0.01,
                decay_s: 0.02,
                sustain: 0.9,
                release_s: 0.02,
                confidence: 0.9,
            },
            ExtractedAudioPrimitive {
                kind: "pulse".to_string(),
                start_s: 1.15,
                duration_s: 0.06,
                f0_hz: 180.0,
                f1_hz: 180.0,
                harmonics: vec![1.0],
                spectral_centroid_hz: 180.0,
                bandwidth_hz: 100.0,
                spectral_flatness: 0.2,
                zcr: 0.05,
                gain: 0.85,
                attack_s: 0.002,
                decay_s: 0.02,
                sustain: 0.2,
                release_s: 0.02,
                confidence: 0.9,
            },
            ExtractedAudioPrimitive {
                kind: "noise".to_string(),
                start_s: 1.35,
                duration_s: 0.25,
                f0_hz: 0.0,
                f1_hz: 0.0,
                harmonics: vec![1.0],
                spectral_centroid_hz: 2400.0,
                bandwidth_hz: 1200.0,
                spectral_flatness: 0.7,
                zcr: 0.4,
                gain: 0.65,
                attack_s: 0.01,
                decay_s: 0.02,
                sustain: 0.9,
                release_s: 0.02,
                confidence: 0.9,
            },
        ];

        let pcm = synthesize_primitives_to_pcm(&primitives, sr, 1.70).unwrap();
        let wav = encode_wav_pcm16(&pcm, sr).unwrap();
        let (decoded_sr, decoded_pcm) = decode_wav_pcm16(&wav).unwrap();
        assert_eq!(decoded_sr, sr);

        let extracted =
            extract_audio_primitives_from_pcm(&decoded_pcm, sr, 0.03, 0.025, 32).unwrap();
        let kinds: Vec<&str> = extracted.iter().map(|e| e.kind.as_str()).collect();
        assert!(kinds.contains(&"tone"), "missing tone in {:?}", kinds);
        assert!(
            kinds.contains(&"harmonic"),
            "missing harmonic in {:?}",
            kinds
        );
        assert!(kinds.contains(&"chirp"), "missing chirp in {:?}", kinds);
        assert!(kinds.contains(&"pulse"), "missing pulse in {:?}", kinds);
        assert!(kinds.contains(&"noise"), "missing noise in {:?}", kinds);

        let resynth = synthesize_primitives_to_pcm(&extracted, sr, 1.70).unwrap();
        let residual = compute_pcm_spectral_residual(&decoded_pcm, &resynth, sr).unwrap();
        assert!(residual < 0.35, "unexpected high residual {residual}");

        let silence = vec![0.0f32; decoded_pcm.len()];
        let sil_residual = compute_pcm_spectral_residual(&decoded_pcm, &silence, sr).unwrap();
        assert!(
            sil_residual > 0.85,
            "expected high residual vs silence, got {sil_residual}"
        );
    }
}
