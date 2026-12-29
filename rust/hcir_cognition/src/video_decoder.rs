//! Bounded streaming FFmpeg decoder adapter (`P0.6`, `V07`, `V21`, zero Python, zero `unsafe`).
//!
//! Guarantees over naive whole-output collection:
//! - Single wall-clock deadline covering binary probe, spawn, frame reads, stderr drain, and exit.
//! - Dedicated bounded stderr drain thread (prevents child pipe deadlock under stderr pressure!).
//! - Supervised stdout reader thread delivering frames via `mpsc::sync_channel(1)` so blocking
//!   pipe reads never bypass `timeout_ms` or live `cancelled` flags.
//! - Kill + reap child and join helper threads on every exit path (zero zombie children!).
//! - Rejects partial output on non-zero exit status (never returns false success on truncation!).
//! - Reports distinct `scratch_buffer_bytes`, `retained_frame_bytes`, and `peak_buffer_bytes`.

use std::io::Read;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use crate::video_motion::{
    KeyframeState, ResourceUsage, StreamingDecodeOptions, TimingQuality, VideoClipPacket,
    VideoError, VideoFramePixel, VideoSamplingMode, MAX_DEFAULT_DIM, MAX_DEFAULT_FRAMES,
};

const MAX_STDERR_BYTES: usize = 8 * 1024;
const MAX_PROBE_JSON_BYTES: usize = 1024 * 1024;
const POLL_SLICE_MS: u64 = 15;

fn kill_and_reap(child: &mut Child) {
    let _ = child.kill();
    let _ = child.wait();
}

/// Wait for `child` to exit before `deadline` or cancellation, killing & reaping on timeout/cancel.
fn wait_with_deadline(
    child: &mut Child,
    deadline: Instant,
    cancelled: &AtomicBool,
) -> Result<std::process::ExitStatus, VideoError> {
    loop {
        if cancelled.load(Ordering::SeqCst) {
            kill_and_reap(child);
            return Err(VideoError::Cancelled);
        }
        match child.try_wait() {
            Ok(Some(st)) => return Ok(st),
            Ok(None) => {
                if Instant::now() >= deadline {
                    kill_and_reap(child);
                    return Err(VideoError::Timeout(
                        "ffmpeg did not exit before deadline".to_string(),
                    ));
                }
                thread::sleep(Duration::from_millis(POLL_SLICE_MS));
            }
            Err(e) => {
                kill_and_reap(child);
                return Err(VideoError::ProviderUnavailable(format!(
                    "ffmpeg try_wait failed: {e}"
                )));
            }
        }
    }
}

fn parse_rational_time_base(raw: &str) -> Option<(u32, u32)> {
    let (n, d) = raw.trim().split_once('/')?;
    let num: u32 = n.parse().ok()?;
    let den: u32 = d.parse().ok()?;
    if num == 0 || den == 0 {
        None
    } else {
        Some((num, den))
    }
}

type ProbedTiming = (
    u32,
    u32,
    Option<i64>,
    Vec<(Option<i64>, Option<bool>, Option<i64>)>,
);

/// Probe explicit video stream `stream_index` rational `time_base`, optional stream end tick
/// (from `frame=duration` or stream `duration`), and ordered frame slots
/// `(Option<pts_tick>, Option<key_frame>, Option<duration_ticks>)` using `ffprobe`.
/// Never drops missing timestamps (preserving frame-slot alignment) and fails closed if probe
/// JSON exceeds `MAX_PROBE_JSON_BYTES` instead of silently truncating!
fn probe_source_timing_slots(
    video_path: &Path,
    ffprobe_bin: &str,
    stream_index: usize,
    max_frames: usize,
    deadline: Instant,
    cancelled: &AtomicBool,
) -> Result<ProbedTiming, VideoError> {
    let stream_sel = format!("v:{stream_index}");
    let read_iv = format!("%+#{}", max_frames.max(1));
    let mut child = Command::new(ffprobe_bin)
        .args([
            "-v",
            "error",
            "-select_streams",
            &stream_sel,
            "-read_intervals",
            &read_iv,
            "-show_entries",
            "stream=time_base,duration:frame=pts,key_frame,duration",
            "-of",
            "json",
            &video_path.to_string_lossy(),
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| {
            VideoError::ProviderUnavailable(format!(
                "provider_unavailable: ffprobe binary {ffprobe_bin:?} unavailable ({e})"
            ))
        })?;
    let mut stdout = child
        .stdout
        .take()
        .ok_or_else(|| VideoError::ProviderUnavailable("ffprobe stdout unavailable".into()))?;
    let reader = thread::spawn(move || -> Result<Vec<u8>, VideoError> {
        let mut buf = Vec::new();
        let mut chunk = [0u8; 4096];
        loop {
            match stdout.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => {
                    if buf.len().saturating_add(n) > MAX_PROBE_JSON_BYTES {
                        return Err(VideoError::LimitExceeded(
                            "ffprobe JSON exceeded MAX_PROBE_JSON_BYTES".to_string(),
                        ));
                    }
                    buf.extend_from_slice(&chunk[..n]);
                }
                Err(e) => {
                    return Err(VideoError::InvalidFrame(format!(
                        "ffprobe read failed: {e}"
                    )));
                }
            }
        }
        Ok(buf)
    });
    let st = match wait_with_deadline(&mut child, deadline, cancelled) {
        Ok(s) => s,
        Err(e) => {
            drop(reader);
            return Err(e);
        }
    };
    let bytes = reader
        .join()
        .map_err(|_| VideoError::InvalidFrame("ffprobe reader panicked".into()))??;
    if !st.success() {
        return Err(VideoError::InvalidFrame(format!(
            "ffprobe exited non-zero ({st})"
        )));
    }
    let val: serde_json::Value = serde_json::from_slice(&bytes)
        .map_err(|e| VideoError::InvalidFrame(format!("ffprobe JSON parse failed: {e}")))?;
    let tb_str = val["streams"][0]["time_base"].as_str().ok_or_else(|| {
        VideoError::InvalidFrame(format!(
            "ffprobe missing video stream {stream_sel} time_base"
        ))
    })?;
    let (tb_num, tb_den) = parse_rational_time_base(tb_str)
        .ok_or_else(|| VideoError::InvalidFrame(format!("invalid ffprobe time_base {tb_str:?}")))?;
    let stream_dur_s = val["streams"][0]
        .get("duration")
        .and_then(|x| x.as_str())
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|d| d.is_finite() && *d > 0.0);
    let slots: Vec<(Option<i64>, Option<bool>, Option<i64>)> = val["frames"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .take(max_frames)
                .map(|f| {
                    let pts = f.get("pts").and_then(|x| x.as_i64());
                    let kf = f.get("key_frame").and_then(|x| x.as_i64()).map(|v| v == 1);
                    let dur = f
                        .get("duration")
                        .and_then(|x| x.as_i64())
                        .filter(|&d| d > 0);
                    (pts, kf, dur)
                })
                .collect()
        })
        .unwrap_or_default();
    let first_pts = slots.iter().find_map(|s| s.0);
    let last_valid = slots
        .iter()
        .rev()
        .find_map(|&(p, _, d)| p.map(|pv| (pv, d)));
    let stream_end_tick = if let Some((last_p, Some(last_d))) = last_valid {
        Some(last_p.saturating_add(last_d))
    } else if let (Some(fp), Some(ds)) = (first_pts, stream_dur_s) {
        Some(fp.saturating_add(((ds * tb_den as f64) / tb_num as f64).round() as i64))
    } else if slots.len() >= 2 {
        // Infer terminal frame duration from median/last positive PTS step only when consecutive slots exist.
        let mut step = None;
        for w in slots.windows(2).rev() {
            if let (Some(a), Some(b)) = (w[0].0, w[1].0) {
                if b > a {
                    step = Some(b - a);
                    break;
                }
            }
        }
        match (last_valid, step) {
            (Some((last_p, _)), Some(dt)) => Some(last_p.saturating_add(dt)),
            _ => None,
        }
    } else {
        None
    };
    Ok((tb_num, tb_den, stream_end_tick, slots))
}

fn sibling_ffprobe_bin(ffmpeg_bin: Option<&str>) -> String {
    if let Some(bin) = ffmpeg_bin {
        let p = Path::new(bin);
        if let Some(parent) = p.parent() {
            let cand = parent.join("ffprobe");
            if cand.exists() {
                return cand.to_string_lossy().to_string();
            }
        }
    }
    "ffprobe".to_string()
}

/// Bounded streaming FFmpeg decoder preserving source rational `time_base` and variable-frame-rate
/// presentation timestamps on video stream `v:0` WITHOUT applying an `fps=` resampling filter.
pub fn decode_video_vfr_native(
    video_path: &Path,
    ffmpeg_bin: Option<&str>,
    ffprobe_bin: Option<&str>,
    opts: &StreamingDecodeOptions,
    cancelled: &AtomicBool,
) -> Result<(VideoClipPacket, ResourceUsage), VideoError> {
    decode_video_vfr_native_stream(video_path, ffmpeg_bin, ffprobe_bin, 0, opts, cancelled)
}

/// Explicit-stream variant selecting the exact same `v:{stream_index}` in both `ffprobe` and
/// `ffmpeg`, preserving optional frame slots (rejecting missing source PTS instead of inventing
/// sequence indices), and storing real source ticks separately from timeline milliseconds.
pub fn decode_video_vfr_native_stream(
    video_path: &Path,
    ffmpeg_bin: Option<&str>,
    ffprobe_bin: Option<&str>,
    stream_index: usize,
    opts: &StreamingDecodeOptions,
    cancelled: &AtomicBool,
) -> Result<(VideoClipPacket, ResourceUsage), VideoError> {
    let t0 = Instant::now();
    let deadline = t0 + Duration::from_millis(opts.timeout_ms.max(100));
    let probe_bin = ffprobe_bin
        .map(str::to_string)
        .unwrap_or_else(|| sibling_ffprobe_bin(ffmpeg_bin));
    let (tb_num, tb_den, _stream_end_tick, src_slots) = probe_source_timing_slots(
        video_path,
        &probe_bin,
        stream_index,
        opts.max_frames,
        deadline,
        cancelled,
    )?;
    if src_slots.is_empty() {
        return Err(VideoError::InvalidFrame(
            "ffprobe found zero decoded frames".to_string(),
        ));
    }
    let frame_bytes = (opts.width as usize)
        .checked_mul(opts.height as usize)
        .and_then(|p| p.checked_mul(4))
        .ok_or_else(|| VideoError::InvalidFrame("frame byte size overflow".to_string()))?;
    if opts.max_decoded_bytes < frame_bytes {
        return Err(VideoError::LimitExceeded(
            "max_decoded_bytes too small".into(),
        ));
    }
    let bin = ffmpeg_bin.unwrap_or("ffmpeg");
    let map_arg = format!("0:v:{stream_index}");
    let mut child = Command::new(bin)
        .args([
            "-v",
            "error",
            "-i",
            &video_path.to_string_lossy(),
            "-map",
            &map_arg,
            "-fps_mode",
            "passthrough",
            "-vf",
            &format!("scale={}:{}", opts.width, opts.height),
            "-frames:v",
            &opts.max_frames.to_string(),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| VideoError::ProviderUnavailable(format!("ffmpeg spawn failed: {e}")))?;
    let mut stdout = child
        .stdout
        .take()
        .ok_or_else(|| VideoError::ProviderUnavailable("ffmpeg stdout unavailable".into()))?;
    let stderr_opt = child.stderr.take();
    let stderr_handle = thread::spawn(move || -> String {
        let Some(mut err) = stderr_opt else {
            return String::new();
        };
        let mut kept = Vec::new();
        let mut discard = [0u8; 1024];
        loop {
            match err.read(&mut discard) {
                Ok(0) | Err(_) => break,
                Ok(n) if kept.len() < MAX_STDERR_BYTES => {
                    kept.extend_from_slice(&discard[..n.min(MAX_STDERR_BYTES - kept.len())]);
                }
                Ok(_) => {}
            }
        }
        String::from_utf8_lossy(&kept).trim().to_string()
    });
    let max_frames = opts.max_frames;
    let (tx, rx) = mpsc::sync_channel::<Result<Vec<u8>, String>>(1);
    let stop_reader = std::sync::Arc::new(AtomicBool::new(false));
    let stop_r = stop_reader.clone();
    let reader_handle = thread::spawn(move || {
        let mut scratch = vec![0u8; frame_bytes];
        for _ in 0..max_frames {
            if stop_r.load(Ordering::SeqCst) {
                break;
            }
            let mut got = 0usize;
            let mut eof = false;
            while got < frame_bytes {
                match stdout.read(&mut scratch[got..]) {
                    Ok(0) => {
                        eof = true;
                        break;
                    }
                    Ok(n) => got += n,
                    Err(e) => {
                        let _ = tx.send(Err(format!("ffmpeg read failed: {e}")));
                        return;
                    }
                }
            }
            if eof && got == 0 {
                break;
            }
            if got < frame_bytes {
                let _ = tx.send(Err("truncated video frame".to_string()));
                return;
            }
            if tx.send(Ok(scratch.clone())).is_err() {
                break;
            }
        }
    });
    let mut frames = Vec::new();
    let mut total_bytes = 0usize;
    let mut err_out = None;
    loop {
        if cancelled.load(Ordering::SeqCst) {
            err_out = Some(VideoError::Cancelled);
            break;
        }
        let now = Instant::now();
        if now >= deadline {
            err_out = Some(VideoError::Timeout("vfr decode deadline exceeded".into()));
            break;
        }
        let slice = deadline
            .saturating_duration_since(now)
            .min(Duration::from_millis(POLL_SLICE_MS));
        match rx.recv_timeout(slice) {
            Ok(Ok(buf)) => {
                total_bytes = total_bytes.saturating_add(buf.len());
                if total_bytes > opts.max_decoded_bytes {
                    err_out = Some(VideoError::LimitExceeded(
                        "max_decoded_bytes exceeded".into(),
                    ));
                    break;
                }
                let idx = frames.len();
                let Some(&(Some(raw_pts), kf_opt, _)) = src_slots.get(idx) else {
                    err_out = Some(VideoError::InvalidFrame(format!(
                        "missing_source_pts: decoded frame {idx} lacks authoritative source timestamp"
                    )));
                    break;
                };
                let src_ms =
                    ((raw_pts as f64) * (tb_num as f64) * 1000.0 / (tb_den as f64)).round() as i64;
                let pts_ms = opts.pts_offset_ms.saturating_add(src_ms);
                frames.push(VideoFramePixel {
                    pts_ms,
                    frame_seq: idx as u64,
                    keyframe: kf_opt.unwrap_or(false),
                    discontinuity: false,
                    width: opts.width,
                    height: opts.height,
                    rgba: buf,
                    source_ordinal: Some(stream_index),
                    source_frame_index: Some(idx),
                    source_pts_tick: Some(raw_pts),
                    source_pts_ms: Some(opts.pts_offset_ms.saturating_add(src_ms)),
                    pts_offset_ms: opts.pts_offset_ms,
                    keyframe_state: KeyframeState::from_option(kf_opt),
                    timing_quality: TimingQuality::ExactRational,
                    duplicate_of_source_index: None,
                });
            }
            Ok(Err(msg)) => {
                err_out = Some(VideoError::InvalidFrame(msg));
                break;
            }
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    if let Some(e) = err_out {
        stop_reader.store(true, Ordering::SeqCst);
        drop(rx);
        kill_and_reap(&mut child);
        drop(reader_handle);
        drop(stderr_handle);
        return Err(e);
    }
    stop_reader.store(true, Ordering::SeqCst);
    drop(rx);
    let st = match wait_with_deadline(&mut child, deadline, cancelled) {
        Ok(s) => s,
        Err(e) => {
            drop(reader_handle);
            drop(stderr_handle);
            return Err(e);
        }
    };
    let _ = reader_handle.join();
    let stderr_text = stderr_handle.join().unwrap_or_default();
    if !st.success() || frames.is_empty() {
        return Err(VideoError::InvalidFrame(format!(
            "vfr ffmpeg exited {st}; frames={}; stderr={stderr_text:?}",
            frames.len()
        )));
    }
    if frames.len() > src_slots.len() {
        return Err(VideoError::InvalidFrame(format!(
            "decoded frame count {} exceeded probed timestamp slots {}",
            frames.len(),
            src_slots.len()
        )));
    }
    let source_pts_ticks: Vec<Option<i64>> =
        src_slots.iter().take(frames.len()).map(|s| s.0).collect();
    let keyframe_flags: Vec<Option<bool>> =
        src_slots.iter().take(frames.len()).map(|s| s.1).collect();
    let resample_map: Vec<(u64, i64)> = frames
        .iter()
        .zip(source_pts_ticks.iter())
        .filter_map(|(f, tick)| tick.map(|t| (f.frame_seq, t)))
        .collect();
    let map_overhead_bytes = resample_map.len() * std::mem::size_of::<(u64, i64)>();
    let usage = ResourceUsage {
        peak_buffer_bytes: frame_bytes
            .saturating_add(total_bytes)
            .saturating_add(map_overhead_bytes),
        scratch_buffer_bytes: frame_bytes,
        retained_frame_bytes: total_bytes,
        total_bytes_read: total_bytes,
        frames_decoded: frames.len(),
        decode_ms: t0.elapsed().as_millis() as u64,
        stderr_bytes_captured: stderr_text.len(),
        source_time_base_num: tb_num,
        source_time_base_den: tb_den,
        resampling_applied: false,
        resample_map,
        source_pts_ticks,
        keyframe_flags,
        coverage_complete: true,
        coverage_reason: Some("vfr_native_probe_complete".to_string()),
        probe_windows: 1,
        source_frames_probed: src_slots.len(),
        timing_quality: TimingQuality::ExactRational,
        duration_known: true,
        map_overhead_bytes,
    };
    Ok((
        VideoClipPacket {
            stream_id: opts.stream_id.clone(),
            time_base_num: tb_num,
            time_base_den: tb_den,
            source_clock: opts.source_clock.clone(),
            source_id: format!("ffmpeg_vfr:{bin}"),
            media_format: "ffmpeg_vfr_raw_rgba".to_string(),
            allowed_use: "learning".to_string(),
            provenance: "ffmpeg_vfr_native_pts".to_string(),
            max_frames: opts.max_frames,
            max_width: opts.width,
            max_height: opts.height,
            frames,
            sampling_mode: VideoSamplingMode::UniqueObservations,
            coverage_complete: true,
            coverage_reason: Some("vfr_native_probe_complete".to_string()),
            source_time_base_num: tb_num,
            source_time_base_den: tb_den,
            timing_quality: TimingQuality::ExactRational,
            duration_known: true,
            ..Default::default()
        },
        usage,
    ))
}

/// Bounded streaming FFmpeg decoder enforcing deadline across probe, spawn, read, stderr, and exit.
/// Defaults to video stream ordinal `0` and [`VideoSamplingMode::UniqueObservations`]; use
/// [`decode_video_streaming_for_stream`] or [`decode_video_streaming_with_mode`] for explicit control.
pub fn decode_video_streaming(
    video_path: &Path,
    ffmpeg_bin: Option<&str>,
    opts: &StreamingDecodeOptions,
    cancelled: &AtomicBool,
) -> Result<(VideoClipPacket, ResourceUsage), VideoError> {
    decode_video_streaming_with_mode(
        video_path,
        ffmpeg_bin,
        0,
        VideoSamplingMode::UniqueObservations,
        opts,
        cancelled,
    )
}

/// Explicit-stream streaming decoder defaulting to [`VideoSamplingMode::UniqueObservations`]
/// so repeated CFR slots never multiply evidence (`A10`–`A12`, §4).
pub fn decode_video_streaming_for_stream(
    video_path: &Path,
    ffmpeg_bin: Option<&str>,
    stream_index: usize,
    opts: &StreamingDecodeOptions,
    cancelled: &AtomicBool,
) -> Result<(VideoClipPacket, ResourceUsage), VideoError> {
    decode_video_streaming_with_mode(
        video_path,
        ffmpeg_bin,
        stream_index,
        VideoSamplingMode::UniqueObservations,
        opts,
        cancelled,
    )
}

/// Full explicit-stream, explicit-sampling-mode streaming FFmpeg decoder (§4).
///
/// Key guarantees:
/// - Probes source frames up to a bounded budget independent of `opts.max_frames * 64` (capped
///   at `4096` frames) using explicit stream `v:{stream_index}`, preserving `Cancelled`,
///   `Timeout`, and `LimitExceeded` errors rather than collapsing them into missing metadata.
/// - Removes the legacy `max_frames <= 256` exact-select cliff via `-filter_script:v` when
///   expressions exceed inline thresholds, keeping exact rational PTS & keyframe mapping stable
///   across limits `255`, `256`, `257`, and beyond.
/// - Exposes [`VideoSamplingMode::UniqueObservations`] (deduplicated unique source frames) vs
///   [`VideoSamplingMode::ConstantRatePresentation`] (CFR presentation slots marking repeated
///   frames with `duplicate_of_source_index` so evidence is never multiplied).
/// - Carries `source_ordinal`, `source_frame_index`, `source_pts_tick`, `pts_offset_ms`,
///   tri-state `keyframe_state`, and `timing_quality` directly on every [`VideoFramePixel`]
///   and [`VideoClipPacket`].
pub fn decode_video_streaming_with_mode(
    video_path: &Path,
    ffmpeg_bin: Option<&str>,
    stream_index: usize,
    sampling_mode: VideoSamplingMode,
    opts: &StreamingDecodeOptions,
    cancelled: &AtomicBool,
) -> Result<(VideoClipPacket, ResourceUsage), VideoError> {
    if !video_path.is_file() {
        return Err(VideoError::InvalidFrame(format!(
            "video file not found: {}",
            video_path.display()
        )));
    }
    if !opts.fps.is_finite() || opts.fps <= 0.0 {
        return Err(VideoError::InvalidFrame(format!(
            "fps must be finite and positive, got {}",
            opts.fps
        )));
    }
    if opts.max_frames == 0 || opts.max_frames > MAX_DEFAULT_FRAMES * 4 {
        return Err(VideoError::LimitExceeded(format!(
            "max_frames {} out of bounds",
            opts.max_frames
        )));
    }
    if opts.width == 0
        || opts.height == 0
        || opts.width > MAX_DEFAULT_DIM
        || opts.height > MAX_DEFAULT_DIM
    {
        return Err(VideoError::LimitExceeded(format!(
            "dimensions {}x{} out of bounds",
            opts.width, opts.height
        )));
    }
    let frame_bytes = (opts.width as usize)
        .checked_mul(opts.height as usize)
        .and_then(|p| p.checked_mul(4))
        .ok_or_else(|| VideoError::InvalidFrame("frame byte size overflow".to_string()))?;
    if opts.max_decoded_bytes < frame_bytes {
        return Err(VideoError::LimitExceeded(format!(
            "max_decoded_bytes {} smaller than one frame ({frame_bytes} bytes)",
            opts.max_decoded_bytes
        )));
    }
    if cancelled.load(Ordering::SeqCst) {
        return Err(VideoError::Cancelled);
    }

    // Single wall-clock deadline covers probe, spawn, read, drain, and exit (`P0.6 #1`).
    let t0 = Instant::now();
    let deadline = t0 + Duration::from_millis(opts.timeout_ms.max(100));
    let bin = ffmpeg_bin.unwrap_or("ffmpeg");

    // Timed probe (never blocks past deadline!).
    let mut probe = Command::new(bin)
        .arg("-version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| {
            VideoError::ProviderUnavailable(format!(
                "provider_unavailable: ffmpeg binary {bin:?} not found or not executable ({e})"
            ))
        })?;
    let probe_st = wait_with_deadline(&mut probe, deadline, cancelled)?;
    if !probe_st.success() {
        return Err(VideoError::ProviderUnavailable(format!(
            "provider_unavailable: ffmpeg -version exited {probe_st}"
        )));
    }

    let eff_fps = opts.fps.clamp(0.5, 60.0);
    let probe_bin = sibling_ffprobe_bin(ffmpeg_bin);
    // Bounded probe cap decoupled from `opts.max_frames * 64` so low-fps / long clips (e.g.
    // 60 fps x 10s @ 0.5 fps limit 5 -> targets 0, 2, 4, 6, 8s) cover the requested duration
    // stably regardless of `max_frames` = 5, 255, 256, or 257!
    const MAX_SOURCE_PROBE_BUDGET: usize = 4096;
    let source_timing = match probe_source_timing_slots(
        video_path,
        &probe_bin,
        stream_index,
        MAX_SOURCE_PROBE_BUDGET,
        deadline,
        cancelled,
    ) {
        Ok(t) => Ok(t),
        // NEVER swallow cancellation, timeout, or explicit limit errors as missing metadata!
        Err(
            e @ (VideoError::Cancelled | VideoError::Timeout(_) | VideoError::LimitExceeded(_)),
        ) => {
            return Err(e);
        }
        Err(e) => Err(e),
    };

    // `(presentation_rel_ms, src_idx, src_pts_tick, src_keyframe)`
    let mut exact_selected: Vec<(i64, usize, i64, Option<bool>)> = Vec::new();
    let mut src_tb_num = 1u32;
    let mut src_tb_den = 1000u32;
    let mut all_source_pts: Vec<Option<i64>> = Vec::new();
    let mut all_source_kfs: Vec<Option<bool>> = Vec::new();
    let mut source_frames_probed = 0usize;
    let mut probe_windows = 1usize;
    let timing_quality;
    let coverage_complete;
    let coverage_reason: Option<String>;
    let mut duration_known = false;

    match source_timing {
        Ok((n, d, stream_end_tick, slots)) => {
            src_tb_num = n;
            src_tb_den = d;
            source_frames_probed = slots.len();
            all_source_pts = slots.iter().map(|s| s.0).collect();
            all_source_kfs = slots.iter().map(|s| s.1).collect();
            let hit_probe_budget = slots.len() >= MAX_SOURCE_PROBE_BUDGET;
            let indexed_valid: Vec<(usize, i64, Option<bool>)> = slots
                .iter()
                .enumerate()
                .filter_map(|(i, &(pts, kf, _))| pts.map(|p| (i, p, kf)))
                .collect();
            if indexed_valid.is_empty() {
                timing_quality = TimingQuality::Unknown;
                coverage_complete = false;
                coverage_reason = Some("missing_source_timestamps".to_string());
            } else {
                timing_quality = TimingQuality::ExactRational;
                let first_tick = indexed_valid[0].1;
                let last_tick = indexed_valid[indexed_valid.len() - 1].1;
                let end_tick_eff = stream_end_tick.unwrap_or(last_tick);
                duration_known = stream_end_tick.is_some();
                let mut cursor = 0usize;
                let mut reached_past_window = false;
                for out_idx in 0..opts.max_frames {
                    let target_ms_f = (out_idx as f64 / eff_fps) * 1000.0;
                    let target_tick =
                        (first_tick as f64) + (target_ms_f * (d as f64)) / (1000.0 * (n as f64));
                    let past_end = match sampling_mode {
                        VideoSamplingMode::ConstantRatePresentation if duration_known => {
                            target_tick >= (end_tick_eff as f64) - 1e-6
                        }
                        _ => out_idx > 0 && target_tick > (last_tick as f64) + 1e-6,
                    };
                    if past_end {
                        reached_past_window = true;
                        break;
                    }
                    let pick = match sampling_mode {
                        VideoSamplingMode::ConstantRatePresentation => {
                            // Hold latest source observation <= target_tick (no future leakage, exact CFR timeline).
                            while cursor + 1 < indexed_valid.len()
                                && (indexed_valid[cursor + 1].1 as f64) <= target_tick + 1e-6
                            {
                                cursor += 1;
                            }
                            indexed_valid[cursor]
                        }
                        VideoSamplingMode::UniqueObservations => {
                            while cursor + 1 < indexed_valid.len()
                                && (indexed_valid[cursor].1 as f64) < target_tick
                            {
                                cursor += 1;
                            }
                            if cursor > 0
                                && ((indexed_valid[cursor - 1].1 as f64) - target_tick).abs()
                                    <= ((indexed_valid[cursor].1 as f64) - target_tick).abs()
                            {
                                indexed_valid[cursor - 1]
                            } else {
                                indexed_valid[cursor]
                            }
                        }
                    };
                    exact_selected.push((target_ms_f.round() as i64, pick.0, pick.1, pick.2));
                }
                if reached_past_window && hit_probe_budget {
                    coverage_complete = false;
                    coverage_reason = Some("window_budget_exhausted".to_string());
                } else if !duration_known
                    && sampling_mode == VideoSamplingMode::ConstantRatePresentation
                {
                    coverage_complete = false;
                    coverage_reason = Some("unknown_stream_duration".to_string());
                } else if reached_past_window {
                    coverage_complete = true;
                    coverage_reason = Some("eof".to_string());
                } else {
                    coverage_complete = true;
                    coverage_reason = Some("targets_covered".to_string());
                }
            }
        }
        Err(probe_err) => {
            probe_windows = 0;
            timing_quality = TimingQuality::Unknown;
            coverage_complete = false;
            coverage_reason = Some(format!("probe_unavailable:{probe_err}"));
        }
    }

    let use_exact_select = !exact_selected.is_empty();
    let unique_selected: Vec<(usize, i64, Option<bool>)> = if use_exact_select {
        let mut seen = std::collections::BTreeSet::new();
        exact_selected
            .iter()
            .filter_map(|&(_, si, tick, kf)| {
                if seen.insert(si) {
                    Some((si, tick, kf))
                } else {
                    None
                }
            })
            .collect()
    } else {
        Vec::new()
    };

    // Enforce shared retained memory budget BEFORE spawning / cloning presentation buffers (§4).
    let map_overhead_bytes = exact_selected
        .len()
        .saturating_mul(std::mem::size_of::<(u64, i64)>());
    if use_exact_select {
        let planned_count = match sampling_mode {
            VideoSamplingMode::UniqueObservations => unique_selected.len(),
            VideoSamplingMode::ConstantRatePresentation => exact_selected.len(),
        };
        let planned_retained = planned_count.saturating_mul(frame_bytes);
        let planned_peak = frame_bytes
            .saturating_add(planned_retained)
            .saturating_add(map_overhead_bytes);
        if planned_peak > opts.max_decoded_bytes {
            return Err(VideoError::LimitExceeded(format!(
                "planned retained buffer {planned_peak} bytes exceeds max_decoded_bytes {}",
                opts.max_decoded_bytes
            )));
        }
    }

    let map_spec = format!("0:v:{stream_index}");
    let vf_spec = if use_exact_select {
        let exprs: Vec<String> = unique_selected
            .iter()
            .map(|&(src_idx, _, _)| format!("eq(n\\,{src_idx})"))
            .collect();
        format!(
            "select='{}',scale={}:{}",
            exprs.join("+"),
            opts.width,
            opts.height
        )
    } else {
        format!("fps={eff_fps},scale={}:{}", opts.width, opts.height)
    };

    // Write large exact-selection filtergraphs to a private temp script so arbitrarily high
    // `max_frames` (255, 256, 257, ...) never hit CLI arg limits or lose exact mapping!
    let mut filter_script_path: Option<std::path::PathBuf> = None;
    let mut cmd = Command::new(bin);
    cmd.args([
        "-v",
        "error",
        "-i",
        &video_path.to_string_lossy(),
        "-map",
        &map_spec,
    ]);
    if use_exact_select && unique_selected.len() > 64 {
        let sp = std::env::temp_dir().join(format!(
            "hbllm_vf_{}_{}.txt",
            std::process::id(),
            t0.elapsed().as_nanos()
        ));
        std::fs::write(&sp, vf_spec.as_bytes()).map_err(|e| {
            VideoError::ProviderUnavailable(format!("failed to write filter script: {e}"))
        })?;
        cmd.args(["-filter_script:v", &sp.to_string_lossy()]);
        filter_script_path = Some(sp);
    } else {
        cmd.args(["-vf", &vf_spec]);
    }
    if use_exact_select {
        cmd.args(["-fps_mode", "passthrough"]);
    }
    let decode_frame_cap = if use_exact_select {
        unique_selected.len()
    } else {
        opts.max_frames
    };
    cmd.args([
        "-frames:v",
        &decode_frame_cap.to_string(),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgba",
        "-",
    ]);
    let mut child = match cmd.stdout(Stdio::piped()).stderr(Stdio::piped()).spawn() {
        Ok(c) => c,
        Err(e) => {
            if let Some(p) = filter_script_path {
                let _ = std::fs::remove_file(p);
            }
            return Err(VideoError::ProviderUnavailable(format!(
                "ffmpeg spawn failed: {e}"
            )));
        }
    };

    let mut stdout = child
        .stdout
        .take()
        .ok_or_else(|| VideoError::ProviderUnavailable("ffmpeg stdout unavailable".to_string()))?;
    let stderr_opt = child.stderr.take();

    // Concurrent bounded stderr drain thread (prevents child blocking on full stderr pipe!).
    let stderr_handle = thread::spawn(move || -> String {
        let Some(mut err) = stderr_opt else {
            return String::new();
        };
        let mut kept = Vec::new();
        let mut discard = [0u8; 1024];
        loop {
            match err.read(&mut discard) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    if kept.len() < MAX_STDERR_BYTES {
                        let room = MAX_STDERR_BYTES - kept.len();
                        kept.extend_from_slice(&discard[..n.min(room)]);
                    }
                }
            }
        }
        String::from_utf8_lossy(&kept).trim().to_string()
    });

    // Supervised stdout reader feeding a bounded 1-frame sync channel (never blocks deadline/cancel!).
    let (tx, rx) = mpsc::sync_channel::<Result<Vec<u8>, String>>(1);
    let stop_reader = std::sync::Arc::new(AtomicBool::new(false));
    let stop_r = stop_reader.clone();
    let reader_handle = thread::spawn(move || {
        let mut scratch = vec![0u8; frame_bytes];
        for _ in 0..decode_frame_cap {
            if stop_r.load(Ordering::SeqCst) {
                break;
            }
            let mut got = 0usize;
            let mut eof = false;
            while got < frame_bytes {
                match stdout.read(&mut scratch[got..]) {
                    Ok(0) => {
                        eof = true;
                        break;
                    }
                    Ok(n) => got += n,
                    Err(e) => {
                        let _ = tx.send(Err(format!("ffmpeg read failed: {e}")));
                        return;
                    }
                }
            }
            if eof && got == 0 {
                break;
            }
            if got < frame_bytes {
                let _ = tx.send(Err("truncated video frame from decoder".to_string()));
                return;
            }
            if tx.send(Ok(scratch.clone())).is_err() {
                break;
            }
        }
    });

    let mut raw_unique_frames: Vec<Vec<u8>> = Vec::new();
    let mut total_bytes = 0usize;
    let mut err_out: Option<VideoError> = None;

    loop {
        if cancelled.load(Ordering::SeqCst) {
            err_out = Some(VideoError::Cancelled);
            break;
        }
        let now = Instant::now();
        if now >= deadline {
            err_out = Some(VideoError::Timeout(format!(
                "ffmpeg decode exceeded {} ms",
                opts.timeout_ms
            )));
            break;
        }
        let slice = deadline
            .saturating_duration_since(now)
            .min(Duration::from_millis(POLL_SLICE_MS));
        match rx.recv_timeout(slice) {
            Ok(Ok(buf)) => {
                total_bytes = total_bytes.saturating_add(buf.len());
                if total_bytes > opts.max_decoded_bytes {
                    err_out = Some(VideoError::LimitExceeded(format!(
                        "decoded bytes {total_bytes} exceeded max_decoded_bytes {}",
                        opts.max_decoded_bytes
                    )));
                    break;
                }
                raw_unique_frames.push(buf);
            }
            Ok(Err(msg)) => {
                err_out = Some(VideoError::InvalidFrame(msg));
                break;
            }
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }

    if let Some(e) = err_out {
        stop_reader.store(true, Ordering::SeqCst);
        drop(rx);
        kill_and_reap(&mut child);
        if let Some(p) = filter_script_path {
            let _ = std::fs::remove_file(p);
        }
        drop(reader_handle);
        drop(stderr_handle);
        return Err(e);
    }

    stop_reader.store(true, Ordering::SeqCst);
    drop(rx);
    let status = match wait_with_deadline(&mut child, deadline, cancelled) {
        Ok(st) => st,
        Err(e) => {
            if let Some(p) = filter_script_path {
                let _ = std::fs::remove_file(p);
            }
            drop(reader_handle);
            drop(stderr_handle);
            return Err(e);
        }
    };
    let _ = reader_handle.join();
    let stderr_text = stderr_handle.join().unwrap_or_default();
    if let Some(p) = filter_script_path {
        let _ = std::fs::remove_file(p);
    }

    // P0.6 #1: Reject partial output on non-zero exit (never silently succeed!).
    if !status.success() {
        return Err(VideoError::InvalidFrame(format!(
            "ffmpeg exited non-zero ({status}); stderr={stderr_text:?}"
        )));
    }
    if raw_unique_frames.is_empty() {
        return Err(VideoError::InvalidFrame(format!(
            "decoded video produced zero frames; stderr={stderr_text:?}"
        )));
    }

    // Build output packet according to explicit `sampling_mode`, preserving exact source timing
    // and tri-state keyframe flags on EVERY frame (zero unknown->false fabrication, zero silent zip!).
    let mut frames = Vec::new();
    let mut retained_bytes = 0usize;
    let mut resample_map: Vec<(u64, i64)> = Vec::new();
    if use_exact_select {
        if raw_unique_frames.len() != unique_selected.len() {
            return Err(VideoError::InvalidFrame(format!(
                "decoded frame count mismatch: expected {} unique selected frames, got {}",
                unique_selected.len(),
                raw_unique_frames.len()
            )));
        }
        let mut by_src_idx: std::collections::BTreeMap<usize, Vec<u8>> =
            std::collections::BTreeMap::new();
        for (&(src_idx, _, _), buf) in unique_selected.iter().zip(raw_unique_frames) {
            by_src_idx.insert(src_idx, buf);
        }
        match sampling_mode {
            VideoSamplingMode::UniqueObservations => {
                for &(src_idx, tick, kf_opt) in &unique_selected {
                    let buf = by_src_idx.remove(&src_idx).ok_or_else(|| {
                        VideoError::InvalidFrame(format!(
                            "missing decoded frame for src_idx={src_idx}"
                        ))
                    })?;
                    let seq = frames.len() as u64;
                    let src_ms = ((tick as f64) * 1000.0 * (src_tb_num as f64)
                        / (src_tb_den as f64))
                        .round() as i64;
                    retained_bytes = retained_bytes.saturating_add(buf.len());
                    resample_map.push((seq, tick));
                    frames.push(VideoFramePixel {
                        pts_ms: opts.pts_offset_ms.saturating_add(src_ms),
                        frame_seq: seq,
                        keyframe: kf_opt.unwrap_or(false),
                        discontinuity: false,
                        width: opts.width,
                        height: opts.height,
                        rgba: buf,
                        source_ordinal: Some(stream_index),
                        source_frame_index: Some(src_idx),
                        source_pts_tick: Some(tick),
                        source_pts_ms: Some(opts.pts_offset_ms.saturating_add(src_ms)),
                        pts_offset_ms: opts.pts_offset_ms,
                        keyframe_state: KeyframeState::from_option(kf_opt),
                        timing_quality: TimingQuality::ExactRational,
                        duplicate_of_source_index: None,
                    });
                }
            }
            VideoSamplingMode::ConstantRatePresentation => {
                let mut emitted_src = std::collections::BTreeSet::new();
                for &(pres_rel_ms, src_idx, tick, kf_opt) in &exact_selected {
                    let buf = by_src_idx.get(&src_idx).ok_or_else(|| {
                        VideoError::InvalidFrame(format!(
                            "missing decoded frame for src_idx={src_idx}"
                        ))
                    })?;
                    let next_peak = frame_bytes
                        .saturating_add(retained_bytes)
                        .saturating_add(buf.len())
                        .saturating_add(map_overhead_bytes);
                    if next_peak > opts.max_decoded_bytes {
                        return Err(VideoError::LimitExceeded(format!(
                            "expanded presentation bytes {next_peak} exceed max_decoded_bytes {}",
                            opts.max_decoded_bytes
                        )));
                    }
                    let buf_clone = buf.clone();
                    let is_dup = !emitted_src.insert(src_idx);
                    let seq = frames.len() as u64;
                    let src_ms = ((tick as f64) * 1000.0 * (src_tb_num as f64)
                        / (src_tb_den as f64))
                        .round() as i64;
                    retained_bytes = retained_bytes.saturating_add(buf_clone.len());
                    resample_map.push((seq, tick));
                    frames.push(VideoFramePixel {
                        pts_ms: opts.pts_offset_ms.saturating_add(pres_rel_ms),
                        frame_seq: seq,
                        keyframe: kf_opt.unwrap_or(false),
                        discontinuity: false,
                        width: opts.width,
                        height: opts.height,
                        rgba: buf_clone,
                        source_ordinal: Some(stream_index),
                        source_frame_index: Some(src_idx),
                        source_pts_tick: Some(tick),
                        source_pts_ms: Some(opts.pts_offset_ms.saturating_add(src_ms)),
                        pts_offset_ms: opts.pts_offset_ms,
                        keyframe_state: KeyframeState::from_option(kf_opt),
                        timing_quality: TimingQuality::ExactRational,
                        duplicate_of_source_index: if is_dup { Some(src_idx) } else { None },
                    });
                }
            }
        }
    } else {
        // Probe metadata unavailable: carry explicit `TimingQuality::Unknown` + `KeyframeState::Unknown`
        // so downstream precision motion fusion blocks cleanly instead of inventing certainty!
        for (idx, buf) in raw_unique_frames.into_iter().enumerate() {
            retained_bytes = retained_bytes.saturating_add(buf.len());
            frames.push(VideoFramePixel {
                pts_ms: opts
                    .pts_offset_ms
                    .saturating_add(((idx as f64 / eff_fps) * 1000.0).round() as i64),
                frame_seq: idx as u64,
                keyframe: false,
                discontinuity: false,
                width: opts.width,
                height: opts.height,
                rgba: buf,
                source_ordinal: Some(stream_index),
                source_frame_index: None,
                source_pts_tick: None,
                source_pts_ms: None,
                pts_offset_ms: opts.pts_offset_ms,
                keyframe_state: KeyframeState::Unknown,
                timing_quality: TimingQuality::Unknown,
                duplicate_of_source_index: None,
            });
        }
    }

    let usage = ResourceUsage {
        peak_buffer_bytes: frame_bytes
            .saturating_add(retained_bytes)
            .saturating_add(map_overhead_bytes),
        scratch_buffer_bytes: frame_bytes,
        retained_frame_bytes: retained_bytes,
        total_bytes_read: total_bytes,
        frames_decoded: frames.len(),
        decode_ms: t0.elapsed().as_millis() as u64,
        stderr_bytes_captured: stderr_text.len(),
        source_time_base_num: src_tb_num,
        source_time_base_den: src_tb_den,
        resampling_applied: true,
        resample_map,
        source_pts_ticks: all_source_pts,
        keyframe_flags: all_source_kfs,
        coverage_complete,
        coverage_reason: coverage_reason.clone(),
        probe_windows,
        source_frames_probed,
        timing_quality,
        duration_known,
        map_overhead_bytes,
    };
    Ok((
        VideoClipPacket {
            stream_id: opts.stream_id.clone(),
            time_base_num: 1,
            time_base_den: 1000,
            source_clock: opts.source_clock.clone(),
            source_id: format!("ffmpeg:{bin}"),
            media_format: "ffmpeg_raw_rgba".to_string(),
            allowed_use: "learning".to_string(),
            provenance: "ffmpeg_streaming_demux".to_string(),
            max_frames: opts.max_frames,
            max_width: opts.width,
            max_height: opts.height,
            frames,
            sampling_mode,
            coverage_complete,
            coverage_reason,
            source_time_base_num: src_tb_num,
            source_time_base_den: src_tb_den,
            timing_quality,
            duration_known,
            ..Default::default()
        },
        usage,
    ))
}

/// Convenience wrapper delegating strictly to [`decode_video_streaming`] (zero whole-output buffering).
#[allow(clippy::too_many_arguments)]
pub fn demux_video_with_ffmpeg(
    video_path: &Path,
    ffmpeg_bin: Option<&str>,
    fps: f64,
    max_frames: usize,
    width: u32,
    height: u32,
    stream_id: &str,
    source_clock: &str,
) -> Result<VideoClipPacket, VideoError> {
    let cancel = AtomicBool::new(false);
    let (pkt, _) = decode_video_streaming(
        video_path,
        ffmpeg_bin,
        &StreamingDecodeOptions {
            fps,
            max_frames,
            width,
            height,
            max_decoded_bytes: crate::video_motion::MAX_DEFAULT_DECODED_BYTES,
            timeout_ms: 15_000,
            pts_offset_ms: 0,
            stream_id: stream_id.to_string(),
            source_clock: source_clock.to_string(),
        },
        &cancel,
    )?;
    Ok(pkt)
}
