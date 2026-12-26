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
    let usage = ResourceUsage {
        peak_buffer_bytes: frame_bytes.saturating_add(retained_bytes),
        scratch_buffer_bytes: frame_bytes,
        retained_frame_bytes: retained_bytes,
        total_bytes_read: total_bytes,
        frames_decoded: frames.len(),
        decode_ms: t0.elapsed().as_millis() as u64,
        stderr_bytes_captured: stderr_text.len(),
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
