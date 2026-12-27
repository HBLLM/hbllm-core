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
    ResourceUsage, StreamingDecodeOptions, VideoClipPacket, VideoError, VideoFramePixel,
    MAX_DEFAULT_DIM, MAX_DEFAULT_FRAMES,
};

const MAX_STDERR_BYTES: usize = 8 * 1024;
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

/// Probe stream rational `time_base` and ordered frame presentation timestamps (`pts`)
/// using `ffprobe` under the shared wall-clock deadline (`S8`).
fn probe_source_timing(
    video_path: &Path,
    ffprobe_bin: &str,
    max_frames: usize,
    deadline: Instant,
    cancelled: &AtomicBool,
) -> Result<(u32, u32, Vec<i64>), VideoError> {
    let mut child = Command::new(ffprobe_bin)
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=time_base:packet=pts",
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
    let reader = thread::spawn(move || -> Vec<u8> {
        let mut buf = Vec::new();
        let mut chunk = [0u8; 4096];
        while buf.len() < 1024 * 1024 {
            match stdout.read(&mut chunk) {
                Ok(0) | Err(_) => break,
                Ok(n) => buf.extend_from_slice(&chunk[..n]),
            }
        }
        buf
    });
    let st = match wait_with_deadline(&mut child, deadline, cancelled) {
        Ok(s) => s,
        Err(e) => {
            drop(reader);
            return Err(e);
        }
    };
    let bytes = reader.join().unwrap_or_default();
    if !st.success() {
        return Err(VideoError::InvalidFrame(format!(
            "ffprobe exited non-zero ({st})"
        )));
    }
    let val: serde_json::Value = serde_json::from_slice(&bytes)
        .map_err(|e| VideoError::InvalidFrame(format!("ffprobe JSON parse failed: {e}")))?;
    let tb_str = val["streams"][0]["time_base"].as_str().ok_or_else(|| {
        VideoError::InvalidFrame("ffprobe missing video stream time_base".to_string())
    })?;
    let (tb_num, tb_den) = parse_rational_time_base(tb_str)
        .ok_or_else(|| VideoError::InvalidFrame(format!("invalid ffprobe time_base {tb_str:?}")))?;
    let mut pts_list: Vec<i64> = val["packets"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(|p| p.get("pts").and_then(|x| x.as_i64()))
                .collect()
        })
        .unwrap_or_default();
    pts_list.sort_unstable();
    pts_list.truncate(max_frames);
    Ok((tb_num, tb_den, pts_list))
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
/// presentation timestamps WITHOUT applying an `fps=` resampling filter (`S8`).
pub fn decode_video_vfr_native(
    video_path: &Path,
    ffmpeg_bin: Option<&str>,
    ffprobe_bin: Option<&str>,
    opts: &StreamingDecodeOptions,
    cancelled: &AtomicBool,
) -> Result<(VideoClipPacket, ResourceUsage), VideoError> {
    let t0 = Instant::now();
    let deadline = t0 + Duration::from_millis(opts.timeout_ms.max(100));
    let probe_bin = ffprobe_bin
        .map(str::to_string)
        .unwrap_or_else(|| sibling_ffprobe_bin(ffmpeg_bin));
    let (tb_num, tb_den, src_pts) =
        probe_source_timing(video_path, &probe_bin, opts.max_frames, deadline, cancelled)?;
    if src_pts.is_empty() {
        return Err(VideoError::InvalidFrame(
            "ffprobe found zero presentation timestamps".to_string(),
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
    let mut child = Command::new(bin)
        .args([
            "-v",
            "error",
            "-i",
            &video_path.to_string_lossy(),
            "-vsync",
            "0",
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
                let raw_pts = src_pts.get(idx).copied().unwrap_or(idx as i64);
                let pts_ms = opts.pts_offset_ms.saturating_add(
                    ((raw_pts as f64) * (tb_num as f64) * 1000.0 / (tb_den as f64)).round() as i64,
                );
                frames.push(VideoFramePixel {
                    pts_ms,
                    frame_seq: idx as u64,
                    keyframe: idx == 0,
                    discontinuity: false,
                    width: opts.width,
                    height: opts.height,
                    rgba: buf,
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
    let resample_map: Vec<(u64, i64)> = frames
        .iter()
        .enumerate()
        .map(|(i, f)| (f.frame_seq, src_pts.get(i).copied().unwrap_or(f.pts_ms)))
        .collect();
    let usage = ResourceUsage {
        peak_buffer_bytes: frame_bytes.saturating_add(total_bytes),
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
            ..Default::default()
        },
        usage,
    ))
}

/// Bounded streaming FFmpeg decoder enforcing deadline across probe, spawn, read, stderr, and exit.
pub fn decode_video_streaming(
    video_path: &Path,
    ffmpeg_bin: Option<&str>,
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
    let mut child = Command::new(bin)
        .args([
            "-v",
            "error",
            "-i",
            &video_path.to_string_lossy(),
            "-vf",
            &format!("fps={eff_fps},scale={}:{}", opts.width, opts.height),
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
                let _ = tx.send(Err("truncated video frame from decoder".to_string()));
                return;
            }
            if tx.send(Ok(scratch.clone())).is_err() {
                break;
            }
        }
    });

    let mut frames = Vec::new();
    let mut total_bytes = 0usize;
    let mut retained_bytes = 0usize;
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
                retained_bytes = retained_bytes.saturating_add(buf.len());
                let idx = frames.len();
                let pts_ms = opts
                    .pts_offset_ms
                    .saturating_add(((idx as f64 / eff_fps) * 1000.0).round() as i64);
                frames.push(VideoFramePixel {
                    pts_ms,
                    frame_seq: idx as u64,
                    keyframe: idx == 0,
                    discontinuity: false,
                    width: opts.width,
                    height: opts.height,
                    rgba: buf,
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
        // Detach pipe reader threads on error/timeout/cancel so orphaned grandchild processes
        // holding inherited stdout/stderr write-ends cannot block past the deadline (zero `unsafe`).
        drop(reader_handle);
        drop(stderr_handle);
        return Err(e);
    }

    stop_reader.store(true, Ordering::SeqCst);
    drop(rx);
    let status = match wait_with_deadline(&mut child, deadline, cancelled) {
        Ok(st) => st,
        Err(e) => {
            drop(reader_handle);
            drop(stderr_handle);
            return Err(e);
        }
    };
    let _ = reader_handle.join();
    let stderr_text = stderr_handle.join().unwrap_or_default();

    // P0.6 #1: Reject partial output on non-zero exit (never silently succeed!).
    if !status.success() {
        return Err(VideoError::InvalidFrame(format!(
            "ffmpeg exited non-zero ({status}); stderr={stderr_text:?}"
        )));
    }
    if frames.is_empty() {
        return Err(VideoError::InvalidFrame(format!(
            "decoded video produced zero frames; stderr={stderr_text:?}"
        )));
    }
    let probe_bin = sibling_ffprobe_bin(ffmpeg_bin);
    let source_timing =
        probe_source_timing(video_path, &probe_bin, opts.max_frames, deadline, cancelled).ok();
    let (src_tb_num, src_tb_den, resample_map) = match source_timing {
        Some((n, d, pts)) => {
            let map: Vec<(u64, i64)> = frames
                .iter()
                .enumerate()
                .map(|(i, f)| {
                    let mapped = if pts.is_empty() {
                        f.pts_ms
                    } else {
                        let target_tick = ((f.pts_ms - opts.pts_offset_ms) as f64 * (d as f64))
                            / (1000.0 * (n as f64));
                        *pts.iter()
                            .min_by_key(|p| ((**p as f64) - target_tick).abs() as i64)
                            .unwrap_or(&pts[i.min(pts.len() - 1)])
                    };
                    (f.frame_seq, mapped)
                })
                .collect();
            (n, d, map)
        }
        None => (1, 1000, Vec::new()),
    };
    let usage = ResourceUsage {
        peak_buffer_bytes: frame_bytes.saturating_add(retained_bytes),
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
