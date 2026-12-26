//! Pure-Rust video-to-event vertical slice (`MT01–MT15`, zero Python, zero `unsafe`).
//!
//! Pipeline:
//! - **MT01–02:** Bounded timed-frame packet validation (`VideoClipPacket`) + optional
//!   fail-closed `ffmpeg` container demuxer (`demux_video_with_ffmpeg`, returning
//!   [`VideoError::ProviderUnavailable`] when absent). Zero node per redundant frame.
//! - **MT03–04:** Coarse global camera-motion translation compensation, shifted pixel
//!   foreground differencing, 4-connected BFS blob extraction, cut detection, and
//!   anonymous `image_2d` tracking through occlusion, crossing, and reappearance
//!   (explicit `interpolated` flag & growing `uncertainty_px`, zero uncalibrated depth).
//! - **MT05–06:** Cut-free kinematic fitting reusing `hbllm_perception_rs::motion_primitives`
//!   (`extract_motion_segments`, `synthesize_motion_track`, `compute_trajectory_residual`)
//!   persisted as typed `motion_track_node`, `motion_interval_node`, `motion_event_node`,
//!   and `motion_pattern_node` nodes with `source_frame_digests`.
//! - **MT07–08:** Event detection (`start`, `stop`, `direction_change`, `occlusion`,
//!   `reappearance`, `contact_candidate`) with strict clock-mapped audiovisual & sensor
//!   correlation (`CORRELATES_WITH`, never causal claims; shifted sound never links!).
//! - **MT09–10:** Prefix-only suffix prediction + translation-invariant unnamed action
//!   pattern extraction, delayed naming via `MultimodalCycleLearner`, and viewpoint-shifted
//!   retrieval after restart (marked `proposed_procedure_pending_verification`).
//! - **MT11–13:** Trajectory reconstruction with residual & frame evidence + simulated
//!   constrained plans routed through `DeviceDispatchOwner` (zero live actuation!).
//! - **MT14–15:** Chunked `VideoStreamSession` with persistent frame deduplication across
//!   reconnects, bounded backpressure, cancellation flag, and full raw+derived erasure.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use hbllm_hcir_graph::{FastEdge, FastNode, GraphState};
use hbllm_hcir_kernel::{KernelError, ReadView, WorkspaceRuntime};
use hbllm_hcir_vm::{DeviceDispatchOwner, EffectIntent, EffectRecord, TransportOutcome};
use hbllm_perception_rs::motion_primitives::{
    compute_trajectory_residual, extract_motion_segments, synthesize_motion_track,
    ExtractedMotionSegment,
};
use serde::{Deserialize, Serialize};

use crate::mind_graph::{
    concept_node_id, concept_to_node, observed_as_edge, ConceptRecord, EDGE_TYPE_CO_OCCURS_WITH,
    EDGE_TYPE_DERIVED_FROM, MIND_SCHEMA_VERSION, VALIDITY_ACTIVE, VALIDITY_ERASED,
};
use crate::multimodal_cycle::{is_permitted_for_learning, RawAudioStimulus, RawSensorStimulus};

pub const NODE_TYPE_MOTION_TRACK: &str = "motion_track_node";
pub const NODE_TYPE_MOTION_INTERVAL: &str = "motion_interval_node";
pub const NODE_TYPE_MOTION_EVENT: &str = "motion_event_node";
pub const NODE_TYPE_MOTION_PATTERN: &str = "motion_pattern_node";
pub const VIDEO_DEDUP_EXT_KEY: &str = "hcir.video_dedup.v1";
pub const VIDEO_SCHEMA_VERSION: &str = "hbllm.video_motion.v1";
pub const MAX_DEFAULT_FRAMES: usize = 240;
pub const MAX_DEFAULT_DIM: u32 = 512;

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum VideoError {
    ProviderUnavailable(String),
    LimitExceeded(String),
    InvalidFrame(String),
    PolicyDenied(String),
    Cancelled,
    Backpressure(String),
    UnsupportedCapability(String),
    Storage(String),
}

impl std::fmt::Display for VideoError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for VideoError {}

/// Single bounded timed RGBA video frame (`MT01`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VideoFramePixel {
    pub pts_ms: i64,
    pub frame_seq: u64,
    pub keyframe: bool,
    pub discontinuity: bool,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

impl VideoFramePixel {
    pub fn digest(&self) -> String {
        let mut h = blake3::Hasher::new();
        h.update(&self.frame_seq.to_le_bytes());
        h.update(&self.pts_ms.to_le_bytes());
        h.update(&self.width.to_le_bytes());
        h.update(&self.height.to_le_bytes());
        h.update(&self.rgba);
        h.finalize().to_hex().to_string()
    }
}

/// Versioned bounded clip/stream submission packet (`MT01`, public contract).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VideoClipPacket {
    pub stream_id: String,
    pub time_base_num: u32,
    pub time_base_den: u32,
    pub source_clock: String,
    pub source_id: String,
    pub media_format: String,
    pub allowed_use: String,
    pub provenance: String,
    pub max_frames: usize,
    pub max_width: u32,
    pub max_height: u32,
    pub frames: Vec<VideoFramePixel>,
    #[serde(default)]
    pub audio: Vec<RawAudioStimulus>,
    #[serde(default)]
    pub sensors: Vec<RawSensorStimulus>,
}

impl Default for VideoClipPacket {
    fn default() -> Self {
        Self {
            stream_id: String::new(),
            time_base_num: 1,
            time_base_den: 1000,
            source_clock: "mono".to_string(),
            source_id: "cam0".to_string(),
            media_format: "raw_rgba".to_string(),
            allowed_use: "learning".to_string(),
            provenance: "video_stream".to_string(),
            max_frames: MAX_DEFAULT_FRAMES,
            max_width: MAX_DEFAULT_DIM,
            max_height: MAX_DEFAULT_DIM,
            frames: Vec::new(),
            audio: Vec::new(),
            sensors: Vec::new(),
        }
    }
}

/// Deterministic pixel-tracking, cut-detection, and AV-sync configuration.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VideoStreamConfig {
    pub fg_threshold: f32,
    pub min_blob_pixels: usize,
    pub max_assoc_dist_px: f32,
    pub max_occlusion_frames: usize,
    pub cut_fg_fraction: f32,
    pub contact_dist_px: f32,
    pub av_sync_window_ms: i64,
    pub speed_threshold: f64,
    pub accel_threshold: f64,
    pub max_camera_shift_px: i32,
    pub max_buffered_frames: usize,
    pub chunk_size: usize,
}

impl Default for VideoStreamConfig {
    fn default() -> Self {
        Self {
            fg_threshold: 28.0,
            min_blob_pixels: 8,
            max_assoc_dist_px: 26.0,
            max_occlusion_frames: 8,
            cut_fg_fraction: 0.45,
            contact_dist_px: 3.0,
            av_sync_window_ms: 250,
            speed_threshold: 3.0,
            accel_threshold: 5.0,
            max_camera_shift_px: 12,
            max_buffered_frames: 120,
            chunk_size: 32,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TrackSample2D {
    pub pts_ms: i64,
    pub frame_seq: u64,
    pub cx: f64,
    pub cy: f64,
    pub radius_px: f64,
    pub mean_rgb: [f32; 3],
    pub uncertainty_px: f64,
    pub interpolated: bool,
    pub cut_epoch: u32,
    pub frame_digest: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MotionIntervalRecord {
    pub interval_id: String,
    pub track_id: String,
    pub kind: String,
    pub start_ms: i64,
    pub end_ms: i64,
    pub cut_epoch: u32,
    pub x0: f64,
    pub y0: f64,
    pub vx: f64,
    pub vy: f64,
    pub ax: f64,
    pub ay: f64,
    pub radius: f64,
    pub confidence: f64,
    pub coordinate_frame: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MotionEventRecord {
    pub event_id: String,
    pub stream_id: String,
    pub kind: String,
    pub pts_ms: i64,
    pub participants: Vec<String>,
    pub uncertainty_ms: i64,
    pub correlated_audio_obs_ids: Vec<String>,
    pub correlated_sensor_obs_ids: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MotionTrackRecord {
    pub track_id: String,
    pub stream_id: String,
    pub coordinate_frame: String,
    pub samples: Vec<TrackSample2D>,
    pub intervals: Vec<MotionIntervalRecord>,
    pub source_frame_digests: Vec<String>,
    pub interpolated_count: usize,
    pub occlusion_recoveries: usize,
    pub residual_pos: f64,
    pub residual_vel: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MotionPatternSignature {
    pub pattern_id: String,
    pub concept_id: String,
    pub segment_kinds: Vec<String>,
    pub event_kinds: Vec<String>,
    pub heading_buckets: Vec<i8>,
    pub proposed_procedure_pending_verification: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VideoIngestReport {
    pub stream_id: String,
    pub frames_processed: usize,
    pub frames_deduplicated: usize,
    pub cuts_detected: usize,
    pub camera_shifts_px: Vec<(i32, i32)>,
    pub tracks: Vec<MotionTrackRecord>,
    pub events: Vec<MotionEventRecord>,
    pub pattern: Option<MotionPatternSignature>,
    pub cancelled: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct VideoDedupLedger {
    /// Per-stream seen frame digests & checkpointed max sequence.
    seen_frames: BTreeMap<String, BTreeSet<String>>,
    last_seq: BTreeMap<String, u64>,
    erased_streams: BTreeSet<String>,
}

/// Optional fail-closed container demuxer via `ffmpeg` (`MT01–02`).
/// Returns [`VideoError::ProviderUnavailable`] cleanly if `ffmpeg` is missing.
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
    if !video_path.is_file() {
        return Err(VideoError::InvalidFrame(format!(
            "video file not found: {}",
            video_path.display()
        )));
    }
    if max_frames == 0 || max_frames > MAX_DEFAULT_FRAMES * 4 {
        return Err(VideoError::LimitExceeded(format!(
            "max_frames {max_frames} out of allowed bounds"
        )));
    }
    if width == 0 || height == 0 || width > MAX_DEFAULT_DIM || height > MAX_DEFAULT_DIM {
        return Err(VideoError::LimitExceeded(format!(
            "dimensions {width}x{height} out of allowed bounds"
        )));
    }
    let bin = ffmpeg_bin.unwrap_or("ffmpeg");
    let probe = Command::new(bin).arg("-version").output();
    if probe.is_err() || !probe.as_ref().is_ok_and(|o| o.status.success()) {
        return Err(VideoError::ProviderUnavailable(format!(
            "provider_unavailable: ffmpeg binary {bin:?} not found or not executable"
        )));
    }
    let eff_fps = fps.clamp(0.5, 60.0);
    let out = Command::new(bin)
        .args([
            "-v",
            "error",
            "-i",
            &video_path.to_string_lossy(),
            "-vf",
            &format!("fps={eff_fps},scale={width}:{height}"),
            "-frames:v",
            &max_frames.to_string(),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-",
        ])
        .output()
        .map_err(|e| VideoError::ProviderUnavailable(format!("ffmpeg invoke failed: {e}")))?;
    if !out.status.success() {
        return Err(VideoError::InvalidFrame(format!(
            "ffmpeg decode failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        )));
    }
    let frame_bytes = (width as usize) * (height as usize) * 4;
    if frame_bytes == 0 || out.stdout.len() < frame_bytes {
        return Err(VideoError::InvalidFrame(
            "decoded video produced zero frames".to_string(),
        ));
    }
    let n_frames = (out.stdout.len() / frame_bytes).min(max_frames);
    let mut frames = Vec::with_capacity(n_frames);
    for i in 0..n_frames {
        let start = i * frame_bytes;
        let pts_ms = ((i as f64 / eff_fps) * 1000.0).round() as i64;
        frames.push(VideoFramePixel {
            pts_ms,
            frame_seq: i as u64,
            keyframe: i == 0,
            discontinuity: false,
            width,
            height,
            rgba: out.stdout[start..start + frame_bytes].to_vec(),
        });
    }
    Ok(VideoClipPacket {
        stream_id: stream_id.to_string(),
        time_base_num: 1,
        time_base_den: 1000,
        source_clock: source_clock.to_string(),
        source_id: format!("ffmpeg:{bin}"),
        media_format: "ffmpeg_raw_rgba".to_string(),
        allowed_use: "learning".to_string(),
        provenance: "ffmpeg_demux".to_string(),
        max_frames,
        max_width: width,
        max_height: height,
        frames,
        audio: Vec::new(),
        sensors: Vec::new(),
    })
}

/// Validate packet bounds, policy eligibility, and frame dimensions (`MT01`).
pub fn validate_clip_packet(packet: &VideoClipPacket) -> Result<(), VideoError> {
    if packet.stream_id.trim().is_empty() {
        return Err(VideoError::InvalidFrame(
            "stream_id must be non-empty".to_string(),
        ));
    }
    if packet.time_base_num == 0 || packet.time_base_den == 0 {
        return Err(VideoError::InvalidFrame(
            "time_base numerator and denominator must be > 0".to_string(),
        ));
    }
    if !is_permitted_for_learning(&packet.allowed_use, &packet.provenance) {
        return Err(VideoError::PolicyDenied(format!(
            "policy_denied: allowed_use={:?} provenance={:?}",
            packet.allowed_use, packet.provenance
        )));
    }
    if packet.frames.is_empty() {
        return Err(VideoError::InvalidFrame(
            "video clip contains zero frames".to_string(),
        ));
    }
    if packet.frames.len() > packet.max_frames {
        return Err(VideoError::LimitExceeded(format!(
            "frame count {} exceeds max_frames {}",
            packet.frames.len(),
            packet.max_frames
        )));
    }
    for (i, f) in packet.frames.iter().enumerate() {
        if f.width == 0
            || f.height == 0
            || f.width > packet.max_width
            || f.height > packet.max_height
        {
            return Err(VideoError::LimitExceeded(format!(
                "frame {i} dimensions {}x{} exceed max {}x{}",
                f.width, f.height, packet.max_width, packet.max_height
            )));
        }
        let expect = (f.width as usize)
            .checked_mul(f.height as usize)
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| VideoError::InvalidFrame("frame size overflow".to_string()))?;
        if f.rgba.len() != expect {
            return Err(VideoError::InvalidFrame(format!(
                "frame {i} byte length {} != expected {expect}",
                f.rgba.len()
            )));
        }
    }
    Ok(())
}

fn to_gray(rgba: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut g = Vec::with_capacity(w * h);
    for px in rgba.as_chunks::<4>().0 {
        let l = (u32::from(px[0]) * 77 + u32::from(px[1]) * 150 + u32::from(px[2]) * 29) >> 8;
        g.push(l as u8);
    }
    g
}

/// Estimate global camera-motion translation `(dx, dy)` between `prev` and `curr`
/// via coarse-to-fine SAD search (handles camera pan without faking moving objects; `MT03`).
fn estimate_camera_shift(
    prev: &[u8],
    curr: &[u8],
    w: usize,
    h: usize,
    max_shift: i32,
) -> (i32, i32) {
    if max_shift <= 0 || w < 16 || h < 16 {
        return (0, 0);
    }
    let sad = |dx: i32, dy: i32| -> u64 {
        let mut sum = 0u64;
        let mut cnt = 0u64;
        let margin = max_shift as usize;
        let mut y = margin;
        while y + margin < h {
            let mut x = margin;
            while x + margin < w {
                let px = (x as i32 - dx) as usize;
                let py = (y as i32 - dy) as usize;
                let a = prev[py * w + px] as i32;
                let b = curr[y * w + x] as i32;
                sum += a.abs_diff(b) as u64;
                cnt += 1;
                x += 2;
            }
            y += 2;
        }
        sum.checked_div(cnt).unwrap_or(u64::MAX)
    };
    let mut best = (0i32, 0i32, sad(0, 0));
    let mut dy = -max_shift;
    while dy <= max_shift {
        let mut dx = -max_shift;
        while dx <= max_shift {
            let s = sad(dx, dy);
            if s < best.2 {
                best = (dx, dy, s);
            }
            dx += 2;
        }
        dy += 2;
    }
    let (bx, by, _) = best;
    for ddy in (by - 1)..=(by + 1) {
        for ddx in (bx - 1)..=(bx + 1) {
            if ddx.abs() <= max_shift && ddy.abs() <= max_shift {
                let s = sad(ddx, ddy);
                if s < best.2 {
                    best = (ddx, ddy, s);
                }
            }
        }
    }
    (best.0, best.1)
}

#[derive(Clone, Debug)]
struct Blob2D {
    cx: f64,
    cy: f64,
    radius_px: f64,
    mean_rgb: [f32; 3],
    area: usize,
}

/// Extract connected foreground blobs comparing camera-compensated `bg` and `curr` (`MT03`).
fn detect_foreground_blobs(
    bg_rgba: &[u8],
    curr_rgba: &[u8],
    w: usize,
    h: usize,
    shift_from_bg: (i32, i32),
    fg_threshold: f32,
    min_blob_pixels: usize,
) -> (Vec<Blob2D>, f32) {
    let mut fg = vec![false; w * h];
    let mut fg_count = 0usize;
    let mut valid_count = 0usize;
    let thr_sq = fg_threshold * fg_threshold * 3.0;
    for y in 0..h {
        let by_i = y as i32 - shift_from_bg.1;
        if by_i < 0 || by_i >= h as i32 {
            continue;
        }
        let by = by_i as usize;
        for x in 0..w {
            let bx_i = x as i32 - shift_from_bg.0;
            if bx_i < 0 || bx_i >= w as i32 {
                continue;
            }
            let bx = bx_i as usize;
            valid_count += 1;
            let ci = (y * w + x) * 4;
            let bi = (by * w + bx) * 4;
            let dr = curr_rgba[ci] as f32 - bg_rgba[bi] as f32;
            let dg = curr_rgba[ci + 1] as f32 - bg_rgba[bi + 1] as f32;
            let db = curr_rgba[ci + 2] as f32 - bg_rgba[bi + 2] as f32;
            if dr * dr + dg * dg + db * db >= thr_sq {
                fg[y * w + x] = true;
                fg_count += 1;
            }
        }
    }
    let fg_fraction = if valid_count == 0 {
        0.0
    } else {
        fg_count as f32 / valid_count as f32
    };
    let mut visited = vec![false; w * h];
    let mut blobs = Vec::new();
    let mut q = VecDeque::new();
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if !fg[idx] || visited[idx] {
                continue;
            }
            visited[idx] = true;
            q.push_back((x, y));
            let mut sx = 0.0f64;
            let mut sy = 0.0f64;
            let mut sr = 0.0f64;
            let mut sg = 0.0f64;
            let mut sb = 0.0f64;
            let mut area = 0usize;
            while let Some((cx, cy)) = q.pop_front() {
                let ci = (cy * w + cx) * 4;
                sx += cx as f64;
                sy += cy as f64;
                sr += curr_rgba[ci] as f64;
                sg += curr_rgba[ci + 1] as f64;
                sb += curr_rgba[ci + 2] as f64;
                area += 1;
                if cx > 0 && fg[cy * w + cx - 1] && !visited[cy * w + cx - 1] {
                    visited[cy * w + cx - 1] = true;
                    q.push_back((cx - 1, cy));
                }
                if cx + 1 < w && fg[cy * w + cx + 1] && !visited[cy * w + cx + 1] {
                    visited[cy * w + cx + 1] = true;
                    q.push_back((cx + 1, cy));
                }
                if cy > 0 && fg[(cy - 1) * w + cx] && !visited[(cy - 1) * w + cx] {
                    visited[(cy - 1) * w + cx] = true;
                    q.push_back((cx, cy - 1));
                }
                if cy + 1 < h && fg[(cy + 1) * w + cx] && !visited[(cy + 1) * w + cx] {
                    visited[(cy + 1) * w + cx] = true;
                    q.push_back((cx, cy + 1));
                }
            }
            if area >= min_blob_pixels {
                let af = area as f64;
                blobs.push(Blob2D {
                    cx: sx / af,
                    cy: sy / af,
                    radius_px: (af / std::f64::consts::PI).sqrt().max(1.0),
                    mean_rgb: [(sr / af) as f32, (sg / af) as f32, (sb / af) as f32],
                    area,
                });
            }
        }
    }
    blobs.sort_by_key(|a| std::cmp::Reverse(a.area));
    (blobs, fg_fraction)
}

#[derive(Clone, Debug)]
struct ActiveTrackState {
    track_id: String,
    samples: Vec<TrackSample2D>,
    vx_px_s: f64,
    vy_px_s: f64,
    last_rgb: [f32; 3],
    last_radius: f64,
    missed_frames: usize,
    occlusion_recoveries: usize,
}

fn color_dist(a: [f32; 3], b: [f32; 3]) -> f64 {
    let dr = (a[0] - b[0]) as f64;
    let dg = (a[1] - b[1]) as f64;
    let db = (a[2] - b[2]) as f64;
    (dr * dr + dg * dg + db * db).sqrt()
}

fn heading_bucket(vx: f64, vy: f64) -> i8 {
    let spd = vx.hypot(vy);
    if spd < 1.0 {
        return -1;
    }
    let ang = vy.atan2(vx); // [-pi, pi]
    let norm = (ang + std::f64::consts::PI) / (2.0 * std::f64::consts::PI);
    ((norm * 8.0).floor() as i8).rem_euclid(8)
}

/// Extract translation-invariant unnamed action pattern signature (`MT10`).
pub fn extract_motion_pattern_signature(
    stream_id: &str,
    tracks: &[MotionTrackRecord],
    events: &[MotionEventRecord],
    concept_id: &str,
) -> MotionPatternSignature {
    let mut seg_kinds = Vec::new();
    let mut headings = Vec::new();
    for tr in tracks {
        for iv in &tr.intervals {
            if seg_kinds.last().map(String::as_str) != Some(iv.kind.as_str()) {
                seg_kinds.push(iv.kind.clone());
            }
            if iv.kind == "translate" {
                headings.push(heading_bucket(iv.vx, iv.vy));
            }
        }
    }
    let mut ev_kinds = Vec::new();
    for ev in events {
        if ev_kinds.last().map(String::as_str) != Some(ev.kind.as_str()) {
            ev_kinds.push(ev.kind.clone());
        }
    }
    let sig_digest = blake3::hash(format!("{seg_kinds:?}|{ev_kinds:?}|{stream_id}").as_bytes())
        .to_hex()
        .to_string();
    MotionPatternSignature {
        pattern_id: format!("pat_{}", &sig_digest[..12]),
        concept_id: concept_node_id(concept_id),
        segment_kinds: seg_kinds,
        event_kinds: ev_kinds,
        heading_buckets: headings,
        proposed_procedure_pending_verification: true,
    }
}

/// Prefix-only next-location prediction (`MT09`): fits kinematic segments strictly on
/// `samples[..prefix_len]` and synthesizes positions for `future_pts_ms` without peeking!
pub fn predict_track_suffix(
    samples: &[TrackSample2D],
    prefix_len: usize,
    future_pts_ms: &[i64],
    speed_threshold: f64,
    accel_threshold: f64,
) -> Result<Vec<(i64, f64, f64)>, String> {
    if prefix_len < 2 || prefix_len > samples.len() {
        return Err("prefix_len must be in [2, samples.len()]".to_string());
    }
    let measured: Vec<&TrackSample2D> = samples[..prefix_len]
        .iter()
        .filter(|s| !s.interpolated)
        .collect();
    if measured.len() < 2 {
        return Err("prefix needs at least 2 measured samples".to_string());
    }
    let t0 = measured[0].pts_ms as f64 / 1000.0;
    let ts: Vec<f64> = measured
        .iter()
        .map(|s| s.pts_ms as f64 / 1000.0 - t0)
        .collect();
    let xs: Vec<f64> = measured.iter().map(|s| s.cx).collect();
    let ys: Vec<f64> = measured.iter().map(|s| s.cy).collect();
    let zs = vec![0.0; ts.len()];
    let rots = vec![0.0; ts.len()];
    let segs =
        extract_motion_segments(&ts, &xs, &ys, &zs, &rots, speed_threshold, accel_threshold)?;
    let query_ts: Vec<f64> = future_pts_ms
        .iter()
        .map(|&p| p as f64 / 1000.0 - t0)
        .collect();
    let syn = synthesize_motion_track(&segs, &query_ts)?;
    Ok(future_pts_ms
        .iter()
        .zip(syn.iter())
        .map(|(&p, pose)| (p, pose.1, pose.2))
        .collect())
}

/// `(poses_ms_xy, position_residual, velocity_residual, source_frame_digests)`.
pub type ReconstructedTrack = (Vec<(i64, f64, f64)>, f64, f64, Vec<String>);

/// Reconstruct a track's path from persisted segments with residuals & frame evidence (`MT11`).
pub fn reconstruct_track_with_evidence(
    track: &MotionTrackRecord,
) -> Result<ReconstructedTrack, String> {
    let measured: Vec<&TrackSample2D> = track.samples.iter().filter(|s| !s.interpolated).collect();
    if measured.is_empty() || track.intervals.is_empty() {
        return Err("track has insufficient data for reconstruction".to_string());
    }
    let t0 = measured[0].pts_ms as f64 / 1000.0;
    let segs: Vec<ExtractedMotionSegment> = track
        .intervals
        .iter()
        .map(|iv| ExtractedMotionSegment {
            kind: iv.kind.clone(),
            start_s: iv.start_ms as f64 / 1000.0 - t0,
            duration_s: ((iv.end_ms - iv.start_ms) as f64 / 1000.0).max(0.01),
            x0: iv.x0,
            y0: iv.y0,
            z0: 0.0,
            vx: iv.vx,
            vy: iv.vy,
            vz: 0.0,
            ax: iv.ax,
            ay: iv.ay,
            az: 0.0,
            rot0: 0.0,
            omega: 0.0,
            amplitude: 0.0,
            freq_hz: 0.0,
            phase_rad: 0.0,
            axis_x: 1.0,
            axis_y: 0.0,
            radius: iv.radius,
            confidence: iv.confidence,
        })
        .collect();
    let ts: Vec<f64> = measured
        .iter()
        .map(|s| s.pts_ms as f64 / 1000.0 - t0)
        .collect();
    let syn = synthesize_motion_track(&segs, &ts)?;
    let orig: Vec<(f64, f64, f64, f64)> = measured
        .iter()
        .zip(ts.iter())
        .map(|(s, &t)| (t, s.cx, s.cy, 0.0))
        .collect();
    let rec_pts: Vec<(f64, f64, f64, f64)> = syn.iter().map(|p| (p.0, p.1, p.2, p.3)).collect();
    let (pos_err, vel_err) = compute_trajectory_residual(&orig, &rec_pts, 100.0)?;
    let poses = measured
        .iter()
        .zip(syn.iter())
        .map(|(s, p)| (s.pts_ms, p.1, p.2))
        .collect();
    Ok((poses, pos_err, vel_err, track.source_frame_digests.clone()))
}

/// Route a proposed motion procedure through `DeviceDispatchOwner` strictly as a
/// **simulated** constrained plan (`MT12–13`, zero physical actuation, refuses unsupported caps).
#[allow(clippy::too_many_arguments)]
pub fn plan_simulated_from_pattern(
    owner: &DeviceDispatchOwner,
    pattern: &MotionPatternSignature,
    operation_id: &str,
    actuator_id: &str,
    partition_key: &str,
    principal_id: &str,
    supported_capabilities: &BTreeSet<String>,
    now_ms: u64,
) -> Result<EffectRecord, VideoError> {
    for kind in &pattern.segment_kinds {
        if !supported_capabilities.contains(kind) {
            return Err(VideoError::UnsupportedCapability(format!(
                "capability {kind:?} not supported by actuator {actuator_id:?}"
            )));
        }
    }
    let payload_json = serde_json::json!({
        "pattern_id": pattern.pattern_id,
        "concept_id": pattern.concept_id,
        "steps": pattern.segment_kinds,
        "proposed_procedure_pending_verification": true,
    })
    .to_string();
    let intent = EffectIntent {
        operation_id: operation_id.to_string(),
        actuator_id: actuator_id.to_string(),
        partition_key: partition_key.to_string(),
        principal_id: principal_id.to_string(),
        payload_digest: EffectIntent::compute_payload_digest(&payload_json),
        payload_json,
        deadline_ms: now_ms.saturating_add(30_000),
        simulated: true,
    };
    owner
        .dispatch_with_postcondition(
            &intent,
            Some(&format!("sim_post:{}", pattern.pattern_id)),
            now_ms,
            None,
            &|_| TransportOutcome::Failed("physical transport forbidden for video plans".into()),
        )
        .map_err(VideoError::Storage)
}

/// Retrieve active unnamed/named motion patterns matching a viewpoint-shifted clip (`MT10`).
pub fn query_motion_pattern(
    view: &ReadView,
    signature: &MotionPatternSignature,
) -> Result<Vec<(String, String, f64)>, String> {
    let graph = view.snapshot().map_err(|e| format!("{e:?}"))?;
    let mut hits = Vec::new();
    for node in graph.nodes_of_type(NODE_TYPE_MOTION_PATTERN) {
        if node.lifecycle != VALIDITY_ACTIVE {
            continue;
        }
        let stored_segs: Vec<String> = node
            .properties
            .get("segment_kinds_json")
            .and_then(|s| serde_json::from_str(s).ok())
            .unwrap_or_default();
        let stored_evs: Vec<String> = node
            .properties
            .get("event_kinds_json")
            .and_then(|s| serde_json::from_str(s).ok())
            .unwrap_or_default();
        if stored_segs.is_empty() && stored_evs.is_empty() {
            continue;
        }
        let seg_match = if signature.segment_kinds.is_empty() && stored_segs.is_empty() {
            1.0
        } else {
            let a: BTreeSet<&String> = stored_segs.iter().collect();
            let b: BTreeSet<&String> = signature.segment_kinds.iter().collect();
            let inter = a.intersection(&b).count() as f64;
            let union = a.union(&b).count().max(1) as f64;
            inter / union
        };
        let ev_match = if signature.event_kinds.is_empty() && stored_evs.is_empty() {
            1.0
        } else {
            let a: BTreeSet<&String> = stored_evs.iter().collect();
            let b: BTreeSet<&String> = signature.event_kinds.iter().collect();
            let inter = a.intersection(&b).count() as f64;
            let union = a.union(&b).count().max(1) as f64;
            inter / union
        };
        let score = 0.55 * seg_match + 0.45 * ev_match;
        if score >= 0.5 {
            let cid = node
                .properties
                .get("concept_id")
                .cloned()
                .unwrap_or_default();
            hits.push((node.id.clone(), cid, score));
        }
    }
    hits.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
    Ok(hits)
}

/// Chunked bounded stream processor with reconnect dedup, cancellation, and erasure (`MT14–15`).
pub struct VideoStreamSession {
    cfg: VideoStreamConfig,
    cancelled: Arc<AtomicBool>,
}

impl VideoStreamSession {
    pub fn new(cfg: VideoStreamConfig) -> Self {
        Self {
            cfg,
            cancelled: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn cancel_handle(&self) -> Arc<AtomicBool> {
        self.cancelled.clone()
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
    }

    /// Ingest a bounded video clip transactionally into `WorkspaceRuntime`,
    /// running optional in-transaction `pre_commit_guard` inside the M1 commit lock.
    pub fn ingest_clip(
        &self,
        runtime: &mut WorkspaceRuntime,
        packet: &VideoClipPacket,
        pre_commit_guard: Option<&dyn Fn() -> Result<(), KernelError>>,
    ) -> Result<VideoIngestReport, VideoError> {
        validate_clip_packet(packet)?;
        if packet.frames.len() > self.cfg.max_buffered_frames {
            return Err(VideoError::Backpressure(format!(
                "buffer {} exceeds max_buffered_frames {}",
                packet.frames.len(),
                self.cfg.max_buffered_frames
            )));
        }
        if self.cancelled.load(Ordering::SeqCst) {
            return Err(VideoError::Cancelled);
        }

        // Check reconnect deduplication state before expensive pixel work.
        let prev_ledger: VideoDedupLedger = runtime
            .optional_extensions()
            .ok()
            .and_then(|exts| exts.get(VIDEO_DEDUP_EXT_KEY).cloned())
            .and_then(|raw| serde_json::from_str(&raw).ok())
            .unwrap_or_default();
        if prev_ledger.erased_streams.contains(&packet.stream_id) {
            return Err(VideoError::PolicyDenied(format!(
                "stream {:?} was erased; ingestion rejected",
                packet.stream_id
            )));
        }
        let already_seen = prev_ledger
            .seen_frames
            .get(&packet.stream_id)
            .cloned()
            .unwrap_or_default();

        let mut unique_frames = Vec::new();
        let mut new_digests = Vec::new();
        let mut frames_deduplicated = 0usize;
        for f in &packet.frames {
            let dig = f.digest();
            if already_seen.contains(&dig) {
                frames_deduplicated += 1;
                continue;
            }
            unique_frames.push((f, dig.clone()));
            new_digests.push(dig);
        }

        if unique_frames.is_empty() {
            return Ok(VideoIngestReport {
                stream_id: packet.stream_id.clone(),
                frames_processed: 0,
                frames_deduplicated,
                cuts_detected: 0,
                camera_shifts_px: Vec::new(),
                tracks: Vec::new(),
                events: Vec::new(),
                pattern: None,
                cancelled: false,
            });
        }

        // Stage 1: Frame-by-frame camera-motion compensation, blob detection, cut detection, tracking.
        let w = unique_frames[0].0.width as usize;
        let h = unique_frames[0].0.height as usize;
        let bg_rgba = unique_frames[0].0.rgba.clone();
        let mut prev_gray = to_gray(&bg_rgba, w, h);
        let mut cum_shift_from_bg = (0i32, 0i32);
        let mut camera_shifts_px = vec![(0i32, 0i32)];
        let mut cut_epoch = 0u32;
        let mut cuts_detected = 0usize;
        let mut active_tracks: Vec<ActiveTrackState> = Vec::new();
        let mut finished_tracks: Vec<ActiveTrackState> = Vec::new();
        let mut events: Vec<MotionEventRecord> = Vec::new();
        let mut next_trk_num = 0u64;
        let mut prev_pts = unique_frames[0].0.pts_ms;

        for chunk in unique_frames.chunks(self.cfg.chunk_size.max(1)) {
            if self.cancelled.load(Ordering::SeqCst) {
                return Err(VideoError::Cancelled);
            }
            for (idx_in_chunk, (frame, dig)) in chunk.iter().enumerate() {
                if self.cancelled.load(Ordering::SeqCst) {
                    return Err(VideoError::Cancelled);
                }
                if frame.width as usize != w || frame.height as usize != h {
                    return Err(VideoError::InvalidFrame(
                        "mid-stream resolution change unsupported without cut".to_string(),
                    ));
                }
                let curr_gray = to_gray(&frame.rgba, w, h);
                let is_first = camera_shifts_px.len() == 1
                    && idx_in_chunk == 0
                    && frame.frame_seq == unique_frames[0].0.frame_seq;
                if is_first {
                    prev_pts = frame.pts_ms;
                    continue;
                }
                let step_shift = estimate_camera_shift(
                    &prev_gray,
                    &curr_gray,
                    w,
                    h,
                    self.cfg.max_camera_shift_px,
                );
                cum_shift_from_bg.0 += step_shift.0;
                cum_shift_from_bg.1 += step_shift.1;
                camera_shifts_px.push(step_shift);
                prev_gray = curr_gray;

                let (blobs, fg_fraction) = detect_foreground_blobs(
                    &bg_rgba,
                    &frame.rgba,
                    w,
                    h,
                    cum_shift_from_bg,
                    self.cfg.fg_threshold,
                    self.cfg.min_blob_pixels,
                );
                let time_gap = frame.pts_ms < prev_pts;
                let is_cut =
                    frame.discontinuity || time_gap || fg_fraction > self.cfg.cut_fg_fraction;
                let dt_s = ((frame.pts_ms - prev_pts) as f64 / 1000.0).max(0.001);
                prev_pts = frame.pts_ms;

                if is_cut {
                    cut_epoch += 1;
                    cuts_detected += 1;
                    finished_tracks.append(&mut active_tracks);
                    continue;
                }

                // Greedy velocity-predicted + RGB-affinity assignment to anonymous tracks.
                let mut used_blobs = vec![false; blobs.len()];
                let mut matched_track = vec![false; active_tracks.len()];
                let mut pairs: Vec<(f64, usize, usize)> = Vec::new();
                for (ti, tr) in active_tracks.iter().enumerate() {
                    let last = tr.samples.last().expect("track non-empty");
                    let pred_x = last.cx + tr.vx_px_s * dt_s;
                    let pred_y = last.cy + tr.vy_px_s * dt_s;
                    let gate = self.cfg.max_assoc_dist_px as f64 + (tr.missed_frames as f64) * 6.0;
                    for (bi, bl) in blobs.iter().enumerate() {
                        let dist = (bl.cx - pred_x).hypot(bl.cy - pred_y);
                        let cdist = color_dist(bl.mean_rgb, tr.last_rgb);
                        if dist <= gate && cdist <= 160.0 {
                            pairs.push((dist + 0.12 * cdist, ti, bi));
                        }
                    }
                }
                pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
                for (_, ti, bi) in pairs {
                    if matched_track[ti] || used_blobs[bi] {
                        continue;
                    }
                    matched_track[ti] = true;
                    used_blobs[bi] = true;
                    let tr = &mut active_tracks[ti];
                    let bl = &blobs[bi];
                    let prev_s = tr.samples.last().expect("non-empty").clone();
                    if tr.missed_frames > 0 {
                        tr.occlusion_recoveries += 1;
                        events.push(MotionEventRecord {
                            event_id: format!(
                                "ev_{}_reapp_{}_{}",
                                packet.stream_id, tr.track_id, frame.frame_seq
                            ),
                            stream_id: packet.stream_id.clone(),
                            kind: "reappearance".to_string(),
                            pts_ms: frame.pts_ms,
                            participants: vec![tr.track_id.clone()],
                            uncertainty_ms: 40,
                            correlated_audio_obs_ids: Vec::new(),
                            correlated_sensor_obs_ids: Vec::new(),
                        });
                    }
                    let new_vx = (bl.cx - prev_s.cx) / dt_s;
                    let new_vy = (bl.cy - prev_s.cy) / dt_s;
                    let prev_spd = tr.vx_px_s.hypot(tr.vy_px_s);
                    let new_spd = new_vx.hypot(new_vy);
                    if tr.missed_frames == 0 && prev_spd >= 4.0 && new_spd >= 4.0 {
                        let dot =
                            (tr.vx_px_s * new_vx + tr.vy_px_s * new_vy) / (prev_spd * new_spd);
                        if dot < 0.5 {
                            events.push(MotionEventRecord {
                                event_id: format!(
                                    "ev_{}_dir_{}_{}",
                                    packet.stream_id, tr.track_id, frame.frame_seq
                                ),
                                stream_id: packet.stream_id.clone(),
                                kind: "direction_change".to_string(),
                                pts_ms: frame.pts_ms,
                                participants: vec![tr.track_id.clone()],
                                uncertainty_ms: 40,
                                correlated_audio_obs_ids: Vec::new(),
                                correlated_sensor_obs_ids: Vec::new(),
                            });
                        }
                    } else if prev_spd < self.cfg.speed_threshold
                        && new_spd >= self.cfg.speed_threshold
                    {
                        events.push(MotionEventRecord {
                            event_id: format!(
                                "ev_{}_start_{}_{}",
                                packet.stream_id, tr.track_id, frame.frame_seq
                            ),
                            stream_id: packet.stream_id.clone(),
                            kind: "start".to_string(),
                            pts_ms: frame.pts_ms,
                            participants: vec![tr.track_id.clone()],
                            uncertainty_ms: 40,
                            correlated_audio_obs_ids: Vec::new(),
                            correlated_sensor_obs_ids: Vec::new(),
                        });
                    } else if prev_spd >= self.cfg.speed_threshold
                        && new_spd < self.cfg.speed_threshold
                    {
                        events.push(MotionEventRecord {
                            event_id: format!(
                                "ev_{}_stop_{}_{}",
                                packet.stream_id, tr.track_id, frame.frame_seq
                            ),
                            stream_id: packet.stream_id.clone(),
                            kind: "stop".to_string(),
                            pts_ms: frame.pts_ms,
                            participants: vec![tr.track_id.clone()],
                            uncertainty_ms: 40,
                            correlated_audio_obs_ids: Vec::new(),
                            correlated_sensor_obs_ids: Vec::new(),
                        });
                    }
                    tr.vx_px_s = 0.65 * new_vx + 0.35 * tr.vx_px_s;
                    tr.vy_px_s = 0.65 * new_vy + 0.35 * tr.vy_px_s;
                    tr.last_rgb = bl.mean_rgb;
                    tr.last_radius = bl.radius_px;
                    tr.missed_frames = 0;
                    tr.samples.push(TrackSample2D {
                        pts_ms: frame.pts_ms,
                        frame_seq: frame.frame_seq,
                        cx: bl.cx,
                        cy: bl.cy,
                        radius_px: bl.radius_px,
                        mean_rgb: bl.mean_rgb,
                        uncertainty_px: 1.5,
                        interpolated: false,
                        cut_epoch,
                        frame_digest: dig.clone(),
                    });
                }

                // Unmatched tracks -> occluded with explicit `interpolated: true` prediction.
                let mut still_active = Vec::new();
                for (ti, mut tr) in active_tracks.into_iter().enumerate() {
                    if !matched_track[ti] {
                        if tr.missed_frames == 0 {
                            events.push(MotionEventRecord {
                                event_id: format!(
                                    "ev_{}_occ_{}_{}",
                                    packet.stream_id, tr.track_id, frame.frame_seq
                                ),
                                stream_id: packet.stream_id.clone(),
                                kind: "occlusion".to_string(),
                                pts_ms: frame.pts_ms,
                                participants: vec![tr.track_id.clone()],
                                uncertainty_ms: 50,
                                correlated_audio_obs_ids: Vec::new(),
                                correlated_sensor_obs_ids: Vec::new(),
                            });
                        }
                        tr.missed_frames += 1;
                        if tr.missed_frames <= self.cfg.max_occlusion_frames {
                            let last = tr.samples.last().expect("non-empty").clone();
                            tr.samples.push(TrackSample2D {
                                pts_ms: frame.pts_ms,
                                frame_seq: frame.frame_seq,
                                cx: last.cx + tr.vx_px_s * dt_s,
                                cy: last.cy + tr.vy_px_s * dt_s,
                                radius_px: last.radius_px,
                                mean_rgb: last.mean_rgb,
                                uncertainty_px: last.uncertainty_px + 2.5,
                                interpolated: true,
                                cut_epoch,
                                frame_digest: dig.clone(),
                            });
                            still_active.push(tr);
                        } else {
                            finished_tracks.push(tr);
                        }
                    } else {
                        still_active.push(tr);
                    }
                }
                active_tracks = still_active;

                // Spawn new anonymous tracks for unmatched foreground blobs.
                for (bi, bl) in blobs.iter().enumerate() {
                    if used_blobs[bi] {
                        continue;
                    }
                    let tid = format!("trk_{}_{}", packet.stream_id, next_trk_num);
                    next_trk_num += 1;
                    active_tracks.push(ActiveTrackState {
                        track_id: tid,
                        samples: vec![TrackSample2D {
                            pts_ms: frame.pts_ms,
                            frame_seq: frame.frame_seq,
                            cx: bl.cx,
                            cy: bl.cy,
                            radius_px: bl.radius_px,
                            mean_rgb: bl.mean_rgb,
                            uncertainty_px: 1.5,
                            interpolated: false,
                            cut_epoch,
                            frame_digest: dig.clone(),
                        }],
                        vx_px_s: 0.0,
                        vy_px_s: 0.0,
                        last_rgb: bl.mean_rgb,
                        last_radius: bl.radius_px,
                        missed_frames: 0,
                        occlusion_recoveries: 0,
                    });
                }

                // Pairwise contact candidate detection (distinct anonymous tracks).
                for i in 0..active_tracks.len() {
                    for j in (i + 1)..active_tracks.len() {
                        let a = active_tracks[i].samples.last().expect("non-empty");
                        let b = active_tracks[j].samples.last().expect("non-empty");
                        if a.interpolated || b.interpolated {
                            continue;
                        }
                        let dist = (a.cx - b.cx).hypot(a.cy - b.cy);
                        let touch = (a.radius_px + b.radius_px) + self.cfg.contact_dist_px as f64;
                        if dist <= touch {
                            let pair_id = format!(
                                "ev_{}_contact_{}_{}_{}",
                                packet.stream_id,
                                active_tracks[i].track_id,
                                active_tracks[j].track_id,
                                frame.frame_seq
                            );
                            let recent = events.iter().any(|e| {
                                e.kind == "contact_candidate"
                                    && e.participants.contains(&active_tracks[i].track_id)
                                    && e.participants.contains(&active_tracks[j].track_id)
                                    && (frame.pts_ms - e.pts_ms).abs() < 250
                            });
                            if !recent {
                                events.push(MotionEventRecord {
                                    event_id: pair_id,
                                    stream_id: packet.stream_id.clone(),
                                    kind: "contact_candidate".to_string(),
                                    pts_ms: frame.pts_ms,
                                    participants: vec![
                                        active_tracks[i].track_id.clone(),
                                        active_tracks[j].track_id.clone(),
                                    ],
                                    uncertainty_ms: 50,
                                    correlated_audio_obs_ids: Vec::new(),
                                    correlated_sensor_obs_ids: Vec::new(),
                                });
                            }
                        }
                    }
                }
            }
        }
        finished_tracks.append(&mut active_tracks);

        // Stage 2: Strict clock-mapped AV / sensor correlation (`MT07–08`; shifted sound excluded!).
        for ev in &mut events {
            for a in &packet.audio {
                if a.clock_domain == packet.source_clock
                    && (a.acquisition_ms - ev.pts_ms).abs() <= self.cfg.av_sync_window_ms
                {
                    ev.correlated_audio_obs_ids.push(a.obs_id.clone());
                }
            }
            for s in &packet.sensors {
                if s.clock_domain == packet.source_clock
                    && (s.sample.timestamp_ms - ev.pts_ms).abs() <= self.cfg.av_sync_window_ms
                {
                    ev.correlated_sensor_obs_ids
                        .push(s.sample.sample_id.clone());
                }
            }
        }

        // Stage 3: Fit kinematic segments per cut-free track span using `hbllm_perception_rs`.
        let mut tracks_out = Vec::new();
        for tr in finished_tracks {
            let measured: Vec<&TrackSample2D> =
                tr.samples.iter().filter(|s| !s.interpolated).collect();
            if measured.len() < 2 {
                continue;
            }
            let t0 = measured[0].pts_ms as f64 / 1000.0;
            let mut ts = Vec::with_capacity(measured.len());
            let mut xs = Vec::with_capacity(measured.len());
            let mut ys = Vec::with_capacity(measured.len());
            for (idx, s) in measured.iter().enumerate() {
                let mut t = s.pts_ms as f64 / 1000.0 - t0;
                if let Some(&last_t) = ts.last() {
                    if t <= last_t {
                        t = last_t + 0.001;
                    }
                }
                if !t.is_finite() || !s.cx.is_finite() || !s.cy.is_finite() {
                    continue;
                }
                let _ = idx;
                ts.push(t);
                xs.push(s.cx);
                ys.push(s.cy);
            }
            if ts.len() < 2 {
                continue;
            }
            let zs = vec![0.0; ts.len()];
            let rots = vec![0.0; ts.len()];
            let segs = extract_motion_segments(
                &ts,
                &xs,
                &ys,
                &zs,
                &rots,
                self.cfg.speed_threshold,
                self.cfg.accel_threshold,
            )
            .map_err(VideoError::InvalidFrame)?;
            let syn = synthesize_motion_track(&segs, &ts).map_err(VideoError::InvalidFrame)?;
            let orig: Vec<(f64, f64, f64, f64)> =
                (0..ts.len()).map(|i| (ts[i], xs[i], ys[i], 0.0)).collect();
            let rec_pts: Vec<(f64, f64, f64, f64)> =
                syn.iter().map(|p| (p.0, p.1, p.2, p.3)).collect();
            let (res_pos, res_vel) = compute_trajectory_residual(&orig, &rec_pts, 100.0)
                .map_err(VideoError::InvalidFrame)?;

            let mut intervals = Vec::new();
            for (si, seg) in segs.iter().enumerate() {
                let start_ms = measured[0].pts_ms + (seg.start_s * 1000.0).round() as i64;
                let end_ms = start_ms + (seg.duration_s * 1000.0).round() as i64;
                intervals.push(MotionIntervalRecord {
                    interval_id: format!("iv_{}_{si}", tr.track_id),
                    track_id: tr.track_id.clone(),
                    kind: seg.kind.clone(),
                    start_ms,
                    end_ms,
                    cut_epoch: measured[0].cut_epoch,
                    x0: seg.x0,
                    y0: seg.y0,
                    vx: seg.vx,
                    vy: seg.vy,
                    ax: seg.ax,
                    ay: seg.ay,
                    radius: seg.radius,
                    confidence: seg.confidence,
                    coordinate_frame: "image_2d".to_string(),
                });
            }
            let src_digests: Vec<String> = tr
                .samples
                .iter()
                .filter(|s| !s.interpolated)
                .map(|s| s.frame_digest.clone())
                .collect();
            let interp_cnt = tr.samples.iter().filter(|s| s.interpolated).count();
            tracks_out.push(MotionTrackRecord {
                track_id: tr.track_id,
                stream_id: packet.stream_id.clone(),
                coordinate_frame: "image_2d".to_string(),
                samples: tr.samples,
                intervals,
                source_frame_digests: src_digests,
                interpolated_count: interp_cnt,
                occlusion_recoveries: tr.occlusion_recoveries,
                residual_pos: res_pos,
                residual_vel: res_vel,
            });
        }

        // Stage 4: Atomically persist typed motion nodes + unnamed provisional pattern + dedup ledger.
        let sid = packet.stream_id.clone();
        let allowed_use = packet.allowed_use.clone();
        let prov = packet.provenance.clone();
        let max_seq = unique_frames
            .iter()
            .map(|(f, _)| f.frame_seq)
            .max()
            .unwrap_or(0);
        let tracks_for_tx = tracks_out.clone();
        let events_for_tx = events.clone();

        let pattern_out = runtime
            .transact_graph_and_extension_with_rev(VIDEO_DEDUP_EXT_KEY, |rev, graph, prev_ext| {
                if let Some(guard) = pre_commit_guard {
                    guard()?;
                }
                let mut ledger: VideoDedupLedger = match prev_ext {
                    Some(raw) => {
                        serde_json::from_str(raw).map_err(|e| KernelError::Codec(e.to_string()))?
                    }
                    None => VideoDedupLedger::default(),
                };
                if ledger.erased_streams.contains(&sid) {
                    return Err(KernelError::Denied);
                }
                let entry = ledger.seen_frames.entry(sid.clone()).or_default();
                for d in &new_digests {
                    entry.insert(d.clone());
                }
                ledger.last_seq.insert(sid.clone(), max_seq);

                let mut next = graph.clone();
                for tr in &tracks_for_tx {
                    let tnid = format!("mtrack:{}", tr.track_id);
                    let props = HashMap::from([
                        ("schema_version".into(), VIDEO_SCHEMA_VERSION.into()),
                        ("stream_id".into(), sid.clone()),
                        ("track_id".into(), tr.track_id.clone()),
                        ("coordinate_frame".into(), "image_2d".into()),
                        (
                            "interpolated_count".into(),
                            tr.interpolated_count.to_string(),
                        ),
                        (
                            "occlusion_recoveries".into(),
                            tr.occlusion_recoveries.to_string(),
                        ),
                        ("residual_pos".into(), tr.residual_pos.to_string()),
                        ("residual_vel".into(), tr.residual_vel.to_string()),
                        (
                            "source_frame_digests_json".into(),
                            serde_json::to_string(&tr.source_frame_digests).unwrap_or_default(),
                        ),
                        ("allowed_use".into(), allowed_use.clone()),
                        ("provenance".into(), prov.clone()),
                        ("validity_state".into(), VALIDITY_ACTIVE.into()),
                    ]);
                    next = next.with_node_added(FastNode {
                        id: tnid.clone(),
                        node_type: NODE_TYPE_MOTION_TRACK.into(),
                        lifecycle: VALIDITY_ACTIVE.into(),
                        properties: props,
                        created_at: rev as f64,
                    });
                    for iv in &tr.intervals {
                        let ivnid = format!("minterval:{}", iv.interval_id);
                        let iprops = HashMap::from([
                            ("schema_version".into(), VIDEO_SCHEMA_VERSION.into()),
                            ("stream_id".into(), sid.clone()),
                            ("track_id".into(), tr.track_id.clone()),
                            ("kind".into(), iv.kind.clone()),
                            ("start_ms".into(), iv.start_ms.to_string()),
                            ("end_ms".into(), iv.end_ms.to_string()),
                            ("coordinate_frame".into(), "image_2d".into()),
                            ("vx".into(), iv.vx.to_string()),
                            ("vy".into(), iv.vy.to_string()),
                            ("confidence".into(), iv.confidence.to_string()),
                            ("validity_state".into(), VALIDITY_ACTIVE.into()),
                        ]);
                        next = next.with_node_added(FastNode {
                            id: ivnid.clone(),
                            node_type: NODE_TYPE_MOTION_INTERVAL.into(),
                            lifecycle: VALIDITY_ACTIVE.into(),
                            properties: iprops,
                            created_at: rev as f64,
                        });
                        next = next.with_edge_added(FastEdge {
                            id: format!("edge:miv:{ivnid}:{tnid}:{rev}"),
                            edge_type: EDGE_TYPE_DERIVED_FROM.into(),
                            sources: vec![ivnid],
                            targets: vec![tnid.clone()],
                            weight: iv.confidence,
                            properties: HashMap::from([
                                ("validity_state".into(), VALIDITY_ACTIVE.into()),
                                ("stream_id".into(), sid.clone()),
                            ]),
                            created_at: rev as f64,
                        });
                    }
                }

                for ev in &events_for_tx {
                    let enid = format!("mevent:{}", ev.event_id);
                    let eprops = HashMap::from([
                        ("schema_version".into(), VIDEO_SCHEMA_VERSION.into()),
                        ("stream_id".into(), sid.clone()),
                        ("kind".into(), ev.kind.clone()),
                        ("pts_ms".into(), ev.pts_ms.to_string()),
                        ("uncertainty_ms".into(), ev.uncertainty_ms.to_string()),
                        (
                            "participants_json".into(),
                            serde_json::to_string(&ev.participants).unwrap_or_default(),
                        ),
                        (
                            "correlated_audio_json".into(),
                            serde_json::to_string(&ev.correlated_audio_obs_ids).unwrap_or_default(),
                        ),
                        (
                            "correlated_sensor_json".into(),
                            serde_json::to_string(&ev.correlated_sensor_obs_ids)
                                .unwrap_or_default(),
                        ),
                        ("validity_state".into(), VALIDITY_ACTIVE.into()),
                    ]);
                    next = next.with_node_added(FastNode {
                        id: enid.clone(),
                        node_type: NODE_TYPE_MOTION_EVENT.into(),
                        lifecycle: VALIDITY_ACTIVE.into(),
                        properties: eprops,
                        created_at: rev as f64,
                    });
                    // Keep audiovisual correlations strictly as CORRELATES_WITH (not causal!).
                    for aoid in &ev.correlated_audio_obs_ids {
                        next = next.with_edge_added(FastEdge {
                            id: format!("edge:avcorr:{enid}:{aoid}:{rev}"),
                            edge_type: EDGE_TYPE_CO_OCCURS_WITH.into(),
                            sources: vec![enid.clone()],
                            targets: vec![format!("obs:{aoid}")],
                            weight: 1.0,
                            properties: HashMap::from([
                                ("stream_id".into(), sid.clone()),
                                ("relation".into(), "temporal_correlation_only".into()),
                                ("validity_state".into(), VALIDITY_ACTIVE.into()),
                            ]),
                            created_at: rev as f64,
                        });
                    }
                    for soid in &ev.correlated_sensor_obs_ids {
                        next = next.with_edge_added(FastEdge {
                            id: format!("edge:scorr:{enid}:{soid}:{rev}"),
                            edge_type: EDGE_TYPE_CO_OCCURS_WITH.into(),
                            sources: vec![enid.clone()],
                            targets: vec![format!("obs:{soid}")],
                            weight: 1.0,
                            properties: HashMap::from([
                                ("stream_id".into(), sid.clone()),
                                ("relation".into(), "temporal_correlation_only".into()),
                                ("validity_state".into(), VALIDITY_ACTIVE.into()),
                            ]),
                            created_at: rev as f64,
                        });
                    }
                }

                // Unnamed action pattern concept (MT10) awaiting delayed naming!
                let pat_opt = if !tracks_for_tx.is_empty() {
                    let pat_cid = format!(
                        "c_mp_{}",
                        &blake3::hash(format!("mp:{sid}:{rev}").as_bytes()).to_hex()[..10]
                    );
                    let pat = extract_motion_pattern_signature(
                        &sid,
                        &tracks_for_tx,
                        &events_for_tx,
                        &pat_cid,
                    );
                    let concept = ConceptRecord {
                        concept_id: pat_cid.clone(),
                        member_count: 1,
                        visual_count: 0,
                        audio_count: 0,
                        sensor_count: 0,
                        confidence: 0.5,
                        visual_prototype: Vec::new(),
                        visual_prototypes: Vec::new(),
                        audio_prototype: Vec::new(),
                        audio_prototypes: Vec::new(),
                        sensor_unit: None,
                        sensor_mean: None,
                        sensor_uncertainty: None,
                        context_tags: BTreeSet::from(["motion_pattern".to_string()]),
                        independent_sources: BTreeSet::from([packet.source_id.clone()]),
                        contradiction_count: 0,
                        prediction_hits: 0,
                        prediction_total: 0,
                        provisional: true,
                        merged_into: None,
                        split_from: None,
                        created_ms: packet.frames[0].pts_ms,
                        last_observed_ms: packet.frames.last().map(|f| f.pts_ms).unwrap_or(0),
                    };
                    let cnode = concept_to_node(&concept).map_err(KernelError::Codec)?;
                    let pnid = format!("mpattern:{}", pat.pattern_id);
                    let pnode = FastNode {
                        id: pnid.clone(),
                        node_type: NODE_TYPE_MOTION_PATTERN.into(),
                        lifecycle: VALIDITY_ACTIVE.into(),
                        properties: HashMap::from([
                            ("schema_version".into(), VIDEO_SCHEMA_VERSION.into()),
                            ("stream_id".into(), sid.clone()),
                            ("concept_id".into(), pat.concept_id.clone()),
                            (
                                "segment_kinds_json".into(),
                                serde_json::to_string(&pat.segment_kinds).unwrap_or_default(),
                            ),
                            (
                                "event_kinds_json".into(),
                                serde_json::to_string(&pat.event_kinds).unwrap_or_default(),
                            ),
                            (
                                "proposed_procedure_pending_verification".into(),
                                "true".into(),
                            ),
                            ("validity_state".into(), VALIDITY_ACTIVE.into()),
                        ]),
                        created_at: rev as f64,
                    };
                    next = next
                        .with_node_added(cnode)
                        .with_node_added(pnode)
                        .with_edge_added(observed_as_edge(&pnid, &pat.concept_id, 1.0, rev));
                    Some(pat)
                } else {
                    None
                };

                let encoded = serde_json::to_string(&ledger)
                    .map_err(|e| KernelError::Codec(e.to_string()))?;
                *graph = next;
                Ok((Some(encoded), pat_opt))
            })
            .map_err(|e| {
                let s = format!("{e:?}");
                if s.contains("Denied") {
                    VideoError::PolicyDenied(s)
                } else {
                    VideoError::Storage(s)
                }
            })?;

        Ok(VideoIngestReport {
            stream_id: packet.stream_id.clone(),
            frames_processed: unique_frames.len(),
            frames_deduplicated,
            cuts_detected,
            camera_shifts_px,
            tracks: tracks_out,
            events,
            pattern: pattern_out,
            cancelled: false,
        })
    }
}

/// Erase all raw frame digests and derived motion track/interval/event/pattern nodes
/// for `stream_id` (`MT14–15`, retention/erasure compliance across restart).
pub fn erase_stream_evidence(
    runtime: &mut WorkspaceRuntime,
    stream_id: &str,
    pre_commit_guard: Option<&dyn Fn() -> Result<(), KernelError>>,
) -> Result<usize, VideoError> {
    let sid = stream_id.to_string();
    runtime
        .transact_graph_and_extension_with_rev(VIDEO_DEDUP_EXT_KEY, |rev, graph, prev_ext| {
            if let Some(guard) = pre_commit_guard {
                guard()?;
            }
            let mut ledger: VideoDedupLedger = match prev_ext {
                Some(raw) => {
                    serde_json::from_str(raw).map_err(|e| KernelError::Codec(e.to_string()))?
                }
                None => VideoDedupLedger::default(),
            };
            ledger.seen_frames.remove(&sid);
            ledger.last_seq.remove(&sid);
            ledger.erased_streams.insert(sid.clone());

            let mut next = graph.clone();
            let mut erased_count = 0usize;
            let matching_ids: Vec<String> = graph
                .nodes
                .values()
                .filter(|n| {
                    matches!(
                        n.node_type.as_str(),
                        NODE_TYPE_MOTION_TRACK
                            | NODE_TYPE_MOTION_INTERVAL
                            | NODE_TYPE_MOTION_EVENT
                            | NODE_TYPE_MOTION_PATTERN
                    ) && n.properties.get("stream_id").map(String::as_str) == Some(sid.as_str())
                })
                .map(|n| n.id.clone())
                .collect();
            let mut erased_concepts = BTreeSet::new();
            for nid in matching_ids {
                if let Some(node) = graph.get_node(&nid) {
                    if node.node_type == NODE_TYPE_MOTION_PATTERN {
                        if let Some(cid) = node.properties.get("concept_id") {
                            erased_concepts.insert(cid.clone());
                        }
                    }
                    // Scrub all sensitive derived payloads and raw frame digests!
                    let scrubbed = FastNode {
                        id: node.id.clone(),
                        node_type: node.node_type.clone(),
                        lifecycle: VALIDITY_ERASED.to_string(),
                        properties: HashMap::from([
                            ("schema_version".into(), VIDEO_SCHEMA_VERSION.into()),
                            ("stream_id".into(), sid.clone()),
                            ("erased_at_rev".into(), rev.to_string()),
                            ("validity_state".into(), VALIDITY_ERASED.into()),
                        ]),
                        created_at: node.created_at,
                    };
                    next = next.with_node_added(scrubbed);
                    erased_count += 1;
                }
            }
            for cid in erased_concepts {
                if let Some(cnode) = graph.get_node(&cid) {
                    let scrubbed = FastNode {
                        id: cnode.id.clone(),
                        node_type: cnode.node_type.clone(),
                        lifecycle: VALIDITY_ERASED.to_string(),
                        properties: HashMap::from([
                            ("schema_version".into(), MIND_SCHEMA_VERSION.into()),
                            ("erased_at_rev".into(), rev.to_string()),
                            ("validity_state".into(), VALIDITY_ERASED.into()),
                        ]),
                        created_at: cnode.created_at,
                    };
                    next = next.with_node_added(scrubbed);
                }
            }
            let encoded =
                serde_json::to_string(&ledger).map_err(|e| KernelError::Codec(e.to_string()))?;
            *graph = next;
            Ok((Some(encoded), erased_count))
        })
        .map_err(|e| {
            let s = format!("{e:?}");
            if s.contains("Denied") {
                VideoError::PolicyDenied(s)
            } else {
                VideoError::Storage(s)
            }
        })
}

/// Query active motion events for an optional `stream_id` (excludes `ERASED` streams!).
pub fn list_active_motion_events(
    graph: &GraphState,
    stream_filter: Option<&str>,
) -> Vec<serde_json::Value> {
    let mut out = Vec::new();
    for n in graph.nodes_of_type(NODE_TYPE_MOTION_EVENT) {
        if n.lifecycle != VALIDITY_ACTIVE {
            continue;
        }
        if let Some(sf) = stream_filter {
            if n.properties.get("stream_id").map(String::as_str) != Some(sf) {
                continue;
            }
        }
        out.push(serde_json::json!({
            "node_id": n.id,
            "stream_id": n.properties.get("stream_id"),
            "kind": n.properties.get("kind"),
            "pts_ms": n.properties.get("pts_ms").and_then(|s| s.parse::<i64>().ok()),
            "uncertainty_ms": n.properties.get("uncertainty_ms").and_then(|s| s.parse::<i64>().ok()),
            "participants": n.properties.get("participants_json").and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok()),
            "correlated_audio_obs_ids": n.properties.get("correlated_audio_json").and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok()),
            "correlated_sensor_obs_ids": n.properties.get("correlated_sensor_json").and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok()),
        }));
    }
    out.sort_by(|a, b| {
        a["pts_ms"]
            .as_i64()
            .cmp(&b["pts_ms"].as_i64())
            .then_with(|| a["node_id"].as_str().cmp(&b["node_id"].as_str()))
    });
    out
}
