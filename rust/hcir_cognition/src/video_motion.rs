//! Continuous pure-Rust video-to-event pipeline (`MT01–MT15`, Hardening Pass Phases 1–4).
//!
//! Guarantees:
//! - **Persistent `VideoStreamState`:** Scoped per-stream state (`stream_generation`,
//!   `scene_generation`, `active_tracks`, `next_track_num`, `bg_rgba`, `prev_gray`,
//!   `cum_shift_from_bg`, `seen_digests`, `seq_to_digest`, `job_state`, `retention_policy`)
//!   persisted atomically inside `WorkspaceRuntime` (zero `tenant_id` args!).
//! - **Cross-packet & cross-restart continuity:** Splitting one recording across single,
//!   multiple, irregular, or restart-separated packets preserves identities and intervals.
//! - **Strict deduplication & conflict rejection:** Within-packet, prior-committed, and
//!   concurrent replays are idempotent; same `frame_seq` with different bytes fails
//!   atomically with zero partial mutation.
//! - **Scene transitions:** Confirmed cuts finalize trajectories, close intervals,
//!   increment `scene_generation`, reset background & camera shift, and never associate
//!   objects across unrelated scenes.
//! - **Streaming bounded FFmpeg decoding:** Frame-by-frame pipe reads enforcing
//!   `max_decoded_bytes`, `max_frames`, `timeout_ms`, live cancellation, child reaping,
//!   and explicit `ProviderUnavailable` when absent, reporting `ResourceUsage`.
//! - **Complete erasure & shared-concept recomputation:** Scrubs raw digests, tracks,
//!   intervals, events, patterns, edges, stream checkpoints, and transitively suspends
//!   dependent skills while preserving & recomputing concepts shared with surviving streams.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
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
    node_to_observation, observation_node_id, observation_to_node, traverse_dependent_skills,
    MultimodalObservationRecord, EDGE_TYPE_CO_OCCURS_WITH, EDGE_TYPE_DERIVED_FROM,
    MIND_SCHEMA_VERSION, NODE_TYPE_CONCEPT, VALIDITY_ACTIVE, VALIDITY_ERASED,
};
use crate::multimodal_cycle::{is_permitted_for_learning, RawAudioStimulus, RawSensorStimulus};
pub use crate::video_decoder::{decode_video_streaming, demux_video_with_ffmpeg};
use crate::video_pattern::{
    build_ordered_motion_pattern, consolidate_motion_pattern_into_graph, match_ordered_pattern,
    motion_event_node_id, motion_interval_node_id, motion_track_node_id,
    recompute_motion_concept_from_graph, verify_motion_graph_invariants,
    MotionConsolidationContext, MotionMatchConfig, OrderedMotionPattern, PatternMatchResult,
};

pub const NODE_TYPE_MOTION_TRACK: &str = "motion_track_node";
pub const NODE_TYPE_MOTION_INTERVAL: &str = "motion_interval_node";
pub const NODE_TYPE_MOTION_EVENT: &str = "motion_event_node";
pub const NODE_TYPE_MOTION_PATTERN: &str = "motion_pattern_node";
pub const VIDEO_DEDUP_EXT_KEY: &str = "hcir.video_dedup.v1";
pub const VIDEO_STATE_EXT_KEY: &str = "hcir.video_state.v1";
pub const VIDEO_SCHEMA_VERSION: &str = "hbllm.video_motion.v3";
pub const VIDEO_FRAME_DIGEST_VERSION: &[u8] = b"hbllm.frame_digest.v2";
pub const MAX_DEFAULT_FRAMES: usize = 240;
pub const MAX_DEFAULT_DIM: u32 = 512;
pub const MAX_DEFAULT_DECODED_BYTES: usize = 32 * 1024 * 1024;

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum VideoError {
    ProviderUnavailable(String),
    LimitExceeded(String),
    InvalidFrame(String),
    InvalidState(String),
    UnknownJob(String),
    Conflict(String),
    PolicyDenied(String),
    Cancelled,
    Backpressure(String),
    UnsupportedCapability(String),
    Timeout(String),
    Storage(String),
}

impl std::fmt::Display for VideoError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for VideoError {}

/// Explicit video stream/job lifecycle state machine (`Phase 2 #7`, `V09`).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum VideoJobState {
    #[default]
    Pending,
    Running,
    CancellationRequested,
    Cancelled,
    Completed,
    Failed,
    Erased,
}

/// Tri-state keyframe flag so unknown source metadata is NEVER silently reported as `false` (§4).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KeyframeState {
    #[default]
    Unknown,
    KnownTrue,
    KnownFalse,
}

impl KeyframeState {
    pub fn from_option(opt: Option<bool>) -> Self {
        match opt {
            Some(true) => Self::KnownTrue,
            Some(false) => Self::KnownFalse,
            None => Self::Unknown,
        }
    }

    pub fn as_option(self) -> Option<bool> {
        match self {
            Self::KnownTrue => Some(true),
            Self::KnownFalse => Some(false),
            Self::Unknown => None,
        }
    }
}

/// Authoritative timing provenance carried directly on packets and frames (§4).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TimingQuality {
    #[default]
    Unknown,
    ExactRational,
    EstimatedFps,
}

/// Explicit sampling contract distinguishing unique observations from CFR presentation (§4).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VideoSamplingMode {
    #[default]
    UniqueObservations,
    ConstantRatePresentation,
}

/// Measured resource usage emitted by bounded streaming decoding (`Phase 1 #5`, `P0.6`).
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct ResourceUsage {
    pub peak_buffer_bytes: usize,
    #[serde(default)]
    pub scratch_buffer_bytes: usize,
    #[serde(default)]
    pub retained_frame_bytes: usize,
    pub total_bytes_read: usize,
    pub frames_decoded: usize,
    pub decode_ms: u64,
    #[serde(default)]
    pub stderr_bytes_captured: usize,
    #[serde(default)]
    pub source_time_base_num: u32,
    #[serde(default)]
    pub source_time_base_den: u32,
    #[serde(default)]
    pub resampling_applied: bool,
    #[serde(default)]
    pub resample_map: Vec<(u64, i64)>,
    #[serde(default)]
    pub source_pts_ticks: Vec<Option<i64>>,
    #[serde(default)]
    pub keyframe_flags: Vec<Option<bool>>,
    #[serde(default)]
    pub coverage_complete: bool,
    #[serde(default)]
    pub coverage_reason: Option<String>,
    #[serde(default)]
    pub probe_windows: usize,
    #[serde(default)]
    pub source_frames_probed: usize,
    #[serde(default)]
    pub timing_quality: TimingQuality,
    #[serde(default)]
    pub duration_known: bool,
    #[serde(default)]
    pub map_overhead_bytes: usize,
}

/// Options for bounded streaming `ffmpeg` decoding (`Phase 1 #5`, `V07`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StreamingDecodeOptions {
    pub fps: f64,
    pub max_frames: usize,
    pub width: u32,
    pub height: u32,
    pub max_decoded_bytes: usize,
    pub timeout_ms: u64,
    pub pts_offset_ms: i64,
    pub stream_id: String,
    pub source_clock: String,
}

/// Single bounded timed RGBA video frame (`MT01`, §4).
/// Carries full source timing provenance directly on the frame so retention and fusion
/// never have to rely exclusively on optional `ResourceUsage`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VideoFramePixel {
    pub pts_ms: i64,
    pub frame_seq: u64,
    pub keyframe: bool,
    pub discontinuity: bool,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    #[serde(default)]
    pub source_ordinal: Option<usize>,
    #[serde(default)]
    pub source_frame_index: Option<usize>,
    #[serde(default)]
    pub source_pts_tick: Option<i64>,
    #[serde(default)]
    pub source_pts_ms: Option<i64>,
    #[serde(default)]
    pub pts_offset_ms: i64,
    #[serde(default)]
    pub keyframe_state: KeyframeState,
    #[serde(default = "default_exact_timing")]
    pub timing_quality: TimingQuality,
    #[serde(default)]
    pub duplicate_of_source_index: Option<usize>,
}

fn default_exact_timing() -> TimingQuality {
    TimingQuality::ExactRational
}

impl Default for VideoFramePixel {
    fn default() -> Self {
        Self {
            pts_ms: 0,
            frame_seq: 0,
            keyframe: false,
            discontinuity: false,
            width: 0,
            height: 0,
            rgba: Vec::new(),
            source_ordinal: None,
            source_frame_index: None,
            source_pts_tick: None,
            source_pts_ms: None,
            pts_offset_ms: 0,
            keyframe_state: KeyframeState::Unknown,
            timing_quality: TimingQuality::ExactRational,
            duplicate_of_source_index: None,
        }
    }
}

impl VideoFramePixel {
    /// Versioned interpretation-complete digest (`v2`, §4): covers pixels, rounded `pts_ms`,
    /// `frame_seq`, `keyframe`, `discontinuity`, dimensions, AND source stream ordinal, source
    /// frame index, exact rational source PTS tick, `pts_offset_ms`, tri-state `keyframe_state`,
    /// `timing_quality`, and `duplicate_of_source_index`.
    pub fn digest(&self) -> String {
        let mut h = blake3::Hasher::new();
        h.update(VIDEO_FRAME_DIGEST_VERSION);
        h.update(&self.frame_seq.to_le_bytes());
        h.update(&self.pts_ms.to_le_bytes());
        h.update(&self.pts_offset_ms.to_le_bytes());
        h.update(&[
            u8::from(self.keyframe),
            u8::from(self.discontinuity),
            match self.keyframe_state {
                KeyframeState::Unknown => 0,
                KeyframeState::KnownFalse => 1,
                KeyframeState::KnownTrue => 2,
            },
            match self.timing_quality {
                TimingQuality::Unknown => 0,
                TimingQuality::EstimatedFps => 1,
                TimingQuality::ExactRational => 2,
            },
        ]);
        for opt in [
            self.source_ordinal,
            self.source_frame_index,
            self.duplicate_of_source_index,
        ] {
            match opt {
                Some(v) => {
                    h.update(&[1]);
                    h.update(&(v as u64).to_le_bytes());
                }
                None => {
                    h.update(&[0]);
                }
            }
        }
        for opt_i in [self.source_pts_tick, self.source_pts_ms] {
            match opt_i {
                Some(v) => {
                    h.update(&[1]);
                    h.update(&v.to_le_bytes());
                }
                None => {
                    h.update(&[0]);
                }
            }
        }
        h.update(&self.width.to_le_bytes());
        h.update(&self.height.to_le_bytes());
        h.update(&self.rgba);
        h.finalize().to_hex().to_string()
    }

    /// True only when this frame carries unique, authoritative timing evidence suitable for fusion.
    pub fn counts_as_unique_evidence(&self) -> bool {
        self.duplicate_of_source_index.is_none()
            && self.timing_quality == TimingQuality::ExactRational
    }
}

/// Versioned bounded clip/stream submission packet (`MT01`, `Phase 4 #16`).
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
    /// Existing scoped workspace observation IDs to correlate with events (`Phase 4 #16`, `V20`).
    #[serde(default)]
    pub audio_obs_refs: Vec<String>,
    #[serde(default)]
    pub sensor_obs_refs: Vec<String>,
    /// Optional explicit end-of-stream marker transitioning job to `Completed` (vs `Running`).
    #[serde(default = "default_finalize_true")]
    pub finalize_stream: bool,
    #[serde(default)]
    pub retention_policy: String,
    #[serde(default)]
    pub sampling_mode: VideoSamplingMode,
    #[serde(default = "default_finalize_true")]
    pub coverage_complete: bool,
    #[serde(default)]
    pub coverage_reason: Option<String>,
    #[serde(default)]
    pub source_time_base_num: u32,
    #[serde(default)]
    pub source_time_base_den: u32,
    #[serde(default = "default_exact_timing")]
    pub timing_quality: TimingQuality,
    #[serde(default = "default_finalize_true")]
    pub duration_known: bool,
}

fn default_finalize_true() -> bool {
    true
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
            audio_obs_refs: Vec::new(),
            sensor_obs_refs: Vec::new(),
            finalize_stream: true,
            retention_policy: "retain_until_erased".to_string(),
            sampling_mode: VideoSamplingMode::UniqueObservations,
            coverage_complete: true,
            coverage_reason: None,
            source_time_base_num: 1,
            source_time_base_den: 1000,
            timing_quality: TimingQuality::ExactRational,
            duration_known: true,
        }
    }
}

/// Deterministic pixel-tracking, cut-detection, AV-sync, and consolidation configuration.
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
    pub match_cfg: MotionMatchConfig,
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
            match_cfg: MotionMatchConfig::default(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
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

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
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

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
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

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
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

/// Maximum number of frame sequences/digests retained per stream for dedup/replay (`P1.4`).
pub const MAX_RETAINED_STREAM_SEQ: usize = 4_096;

/// Persistent per-scoped-stream state atomically checkpointed with graph commits (`Phase 1 #1`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct VideoStreamState {
    pub stream_id: String,
    pub stream_generation: u64,
    pub scene_generation: u32,
    pub source_id: String,
    pub clock_domain: String,
    pub width: u32,
    pub height: u32,
    pub last_seq: Option<u64>,
    pub last_pts_ms: Option<i64>,
    pub next_track_num: u64,
    pub next_event_num: u64,
    active_tracks: Vec<ActiveTrackState>,
    prev_gray: Vec<u8>,
    bg_rgba: Vec<u8>,
    cum_shift_from_bg: (i32, i32),
    pub seen_frame_digests: BTreeSet<String>,
    pub seq_to_digest: BTreeMap<u64, String>,
    /// Oldest evicted frame sequence (`P1.4`); resubmitting `frame_seq <= floor` yields `replay_too_old`.
    #[serde(default)]
    pub replay_floor_seq: Option<u64>,
    pub checkpoint_seq: u64,
    pub job_state: VideoJobState,
    pub retention_policy: String,
    pub last_error: Option<String>,
    pub last_resource_usage: Option<ResourceUsage>,
    /// True when migrated from legacy `hcir.video_dedup.v1` (cannot recover tracks/bg;
    /// sealed against unseen frames while preserving dedup digests and erasures; `P0.1`).
    #[serde(default)]
    pub legacy_sealed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub legacy_source_key: Option<String>,
    /// Pinned timebase for stream generation (`P0.4 #3`).
    #[serde(default)]
    pub time_base_num: u32,
    #[serde(default)]
    pub time_base_den: u32,
    /// Bounded early-closed tracks held until stream finalization (`P0.4 #1`, cleared on Complete).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    finished_tracks_buf: Vec<ActiveTrackState>,
    /// Bounded recent contact window for cross-packet debouncing (`P0.4 #1`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    recent_contacts: Vec<MotionEventRecord>,
}

/// Exact legacy `5cf87ca2` `hcir.video_dedup.v1` extension schema (`P0.1`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct LegacyVideoDedupLedger {
    #[serde(default)]
    seen_frames: BTreeMap<String, BTreeSet<String>>,
    #[serde(default)]
    last_seq: BTreeMap<String, u64>,
    #[serde(default)]
    erased_streams: BTreeSet<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct VideoStateStore {
    streams: BTreeMap<String, VideoStreamState>,
    erased_streams: BTreeSet<String>,
}

/// Explicit version-aware loader unifying `hcir.video_state.v1` and legacy `hcir.video_dedup.v1` (`P0.1`).
/// - Rejects malformed JSON with a typed `corrupt_video_state:` / `corrupt_legacy_video_dedup:` error.
/// - Erasures always win across conflicting stores.
/// - Legacy non-erased streams are sealed (`legacy_sealed = true`) without fabricating missing tracks/bg.
fn load_video_state_store_from_exts(
    exts: &BTreeMap<String, String>,
) -> Result<(VideoStateStore, bool), KernelError> {
    let mut store: VideoStateStore = match exts.get(VIDEO_STATE_EXT_KEY) {
        Some(raw) => serde_json::from_str(raw)
            .map_err(|e| KernelError::Codec(format!("corrupt_video_state: {e}")))?,
        None => VideoStateStore::default(),
    };
    let Some(legacy_raw) = exts.get(VIDEO_DEDUP_EXT_KEY) else {
        return Ok((store, false));
    };
    let legacy: LegacyVideoDedupLedger = serde_json::from_str(legacy_raw)
        .map_err(|e| KernelError::Codec(format!("corrupt_legacy_video_dedup: {e}")))?;

    for sid in legacy.erased_streams {
        store.erased_streams.insert(sid.clone());
        store.streams.insert(
            sid.clone(),
            VideoStreamState {
                stream_id: sid,
                job_state: VideoJobState::Erased,
                retention_policy: "erased_tombstone_only".to_string(),
                legacy_source_key: Some(VIDEO_DEDUP_EXT_KEY.to_string()),
                ..Default::default()
            },
        );
    }

    let mut legacy_sids: BTreeSet<String> = legacy.seen_frames.keys().cloned().collect();
    legacy_sids.extend(legacy.last_seq.keys().cloned());
    for sid in legacy_sids {
        if store.erased_streams.contains(&sid) {
            continue;
        }
        let legacy_digs = legacy.seen_frames.get(&sid).cloned().unwrap_or_default();
        let legacy_last = legacy.last_seq.get(&sid).copied();
        if let Some(cur) = store.streams.get_mut(&sid) {
            cur.seen_frame_digests.extend(legacy_digs);
            if let Some(ls) = legacy_last {
                cur.last_seq = Some(cur.last_seq.map_or(ls, |c| c.max(ls)));
            }
            if cur.legacy_source_key.is_none() {
                cur.legacy_source_key = Some(VIDEO_DEDUP_EXT_KEY.to_string());
            }
        } else {
            store.streams.insert(
                sid.clone(),
                VideoStreamState {
                    stream_id: sid,
                    stream_generation: 1,
                    seen_frame_digests: legacy_digs,
                    last_seq: legacy_last,
                    checkpoint_seq: legacy_last.unwrap_or(0),
                    job_state: VideoJobState::Completed,
                    retention_policy: "legacy_migrated_sealed".to_string(),
                    legacy_sealed: true,
                    legacy_source_key: Some(VIDEO_DEDUP_EXT_KEY.to_string()),
                    ..Default::default()
                },
            );
        }
    }
    Ok((store, true))
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VideoIngestReport {
    pub stream_id: String,
    pub job_state: VideoJobState,
    pub stream_generation: u64,
    pub scene_generation: u32,
    pub frames_processed: usize,
    pub frames_deduplicated: usize,
    pub cuts_detected: usize,
    pub camera_shifts_px: Vec<(i32, i32)>,
    pub tracks: Vec<MotionTrackRecord>,
    pub events: Vec<MotionEventRecord>,
    pub pattern: Option<OrderedMotionPattern>,
    pub consolidated_existing_concept: bool,
    pub cancelled: bool,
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

fn color_dist(a: [f32; 3], b: [f32; 3]) -> f64 {
    let dr = (a[0] - b[0]) as f64;
    let dg = (a[1] - b[1]) as f64;
    let db = (a[2] - b[2]) as f64;
    (dr * dr + dg * dg + db * db).sqrt()
}

/// Prefix-only next-location prediction (`MT09`, `V22`): fits strictly on `prefix_samples`.
pub fn predict_track_suffix(
    prefix_samples: &[TrackSample2D],
    prefix_len: usize,
    future_pts_ms: &[i64],
    speed_threshold: f64,
    accel_threshold: f64,
) -> Result<Vec<(i64, f64, f64)>, String> {
    if prefix_len < 2 || prefix_len > prefix_samples.len() {
        return Err("prefix_len must be in [2, prefix_samples.len()]".to_string());
    }
    let measured: Vec<&TrackSample2D> = prefix_samples[..prefix_len]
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
    pattern: &OrderedMotionPattern,
    operation_id: &str,
    actuator_id: &str,
    partition_key: &str,
    principal_id: &str,
    supported_capabilities: &BTreeSet<String>,
    now_ms: u64,
) -> Result<EffectRecord, VideoError> {
    for seg in &pattern.ordered_segments {
        if !supported_capabilities.contains(&seg.kind) {
            return Err(VideoError::UnsupportedCapability(format!(
                "capability {:?} not supported by actuator {actuator_id:?}",
                seg.kind
            )));
        }
    }
    let payload_json = serde_json::json!({
        "pattern_id": pattern.pattern_id,
        "concept_id": pattern.concept_id,
        "steps": pattern.ordered_segments.iter().map(|s| &s.kind).collect::<Vec<_>>(),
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

/// Sequence-aware query against active stored motion patterns (`Phase 3 #10`, `V13–V16`).
pub fn query_motion_pattern(
    view: &ReadView,
    signature: &OrderedMotionPattern,
    cfg: &MotionMatchConfig,
) -> Result<PatternMatchResult, String> {
    let graph = view.snapshot().map_err(|e| format!("{e:?}"))?;
    Ok(match_ordered_pattern(&graph, signature, cfg))
}

/// Read persisted [`VideoStreamState`] for `stream_id`, applying legacy `hcir.video_dedup.v1`
/// detection cleanly (`P0.1`; excludes scrubbed payloads on `Erased`).
pub fn get_stream_state(
    runtime: &WorkspaceRuntime,
    stream_id: &str,
) -> Result<Option<VideoStreamState>, VideoError> {
    let exts = runtime
        .optional_extensions()
        .map_err(|e| VideoError::Storage(format!("{e:?}")))?;
    let (store, _) = load_video_state_store_from_exts(&exts)
        .map_err(|e| VideoError::InvalidState(format!("{e:?}")))?;
    Ok(store.streams.get(stream_id).cloned())
}

/// Cancel a video job respecting lifecycle rules (`Phase 2 #7`, `P0.1`, `V09`):
/// - Unknown job -> `Err(VideoError::UnknownJob)`
/// - Completed or Erased job -> `Err(VideoError::InvalidState)` (never relabeled `Cancelled`!)
pub fn cancel_stream_job(
    runtime: &mut WorkspaceRuntime,
    stream_id: &str,
    pre_commit_guard: Option<&dyn Fn() -> Result<(), KernelError>>,
) -> Result<VideoJobState, VideoError> {
    let sid = stream_id.to_string();
    runtime
        .transact_graph_and_extensions_with_rev(|_rev, _g, exts| {
            if let Some(guard) = pre_commit_guard {
                guard()?;
            }
            let (mut store, migrated) = load_video_state_store_from_exts(exts)?;
            if store.streams.is_empty() && store.erased_streams.is_empty() {
                return Err(KernelError::Codec(format!("unknown_job: {sid}")));
            }
            let Some(st) = store.streams.get_mut(&sid) else {
                return Err(KernelError::Codec(format!("unknown_job: {sid}")));
            };
            if matches!(
                st.job_state,
                VideoJobState::Completed | VideoJobState::Erased
            ) {
                return Err(KernelError::Codec(format!(
                    "invalid_state: cannot cancel job {sid:?} in state {:?}",
                    st.job_state
                )));
            }
            st.job_state = VideoJobState::Cancelled;
            let new_state = st.job_state;
            let encoded =
                serde_json::to_string(&store).map_err(|e| KernelError::Codec(e.to_string()))?;
            exts.insert(VIDEO_STATE_EXT_KEY.to_string(), encoded);
            if migrated {
                exts.remove(VIDEO_DEDUP_EXT_KEY);
            }
            Ok(new_state)
        })
        .map_err(|e| {
            let s = format!("{e:?}");
            if s.contains("unknown_job:") {
                VideoError::UnknownJob(s)
            } else if s.contains("invalid_state:") || s.contains("corrupt_") {
                VideoError::InvalidState(s)
            } else if s.contains("Denied") {
                VideoError::PolicyDenied(s)
            } else {
                VideoError::Storage(s)
            }
        })
}

fn fit_track_record(
    tr: ActiveTrackState,
    stream_id: &str,
    cfg: &VideoStreamConfig,
) -> Result<Option<MotionTrackRecord>, VideoError> {
    let measured: Vec<&TrackSample2D> = tr.samples.iter().filter(|s| !s.interpolated).collect();
    if measured.len() < 2 {
        return Ok(None);
    }
    let t0 = measured[0].pts_ms as f64 / 1000.0;
    let mut ts = Vec::with_capacity(measured.len());
    let mut xs = Vec::with_capacity(measured.len());
    let mut ys = Vec::with_capacity(measured.len());
    for s in &measured {
        let mut t = s.pts_ms as f64 / 1000.0 - t0;
        if let Some(&last_t) = ts.last() {
            if t <= last_t {
                t = last_t + 0.001;
            }
        }
        if !t.is_finite() || !s.cx.is_finite() || !s.cy.is_finite() {
            continue;
        }
        ts.push(t);
        xs.push(s.cx);
        ys.push(s.cy);
    }
    if ts.len() < 2 {
        return Ok(None);
    }
    let zs = vec![0.0; ts.len()];
    let rots = vec![0.0; ts.len()];
    let segs = extract_motion_segments(
        &ts,
        &xs,
        &ys,
        &zs,
        &rots,
        cfg.speed_threshold,
        cfg.accel_threshold,
    )
    .map_err(VideoError::InvalidFrame)?;
    let syn = synthesize_motion_track(&segs, &ts).map_err(VideoError::InvalidFrame)?;
    let orig: Vec<(f64, f64, f64, f64)> =
        (0..ts.len()).map(|i| (ts[i], xs[i], ys[i], 0.0)).collect();
    let rec_pts: Vec<(f64, f64, f64, f64)> = syn.iter().map(|p| (p.0, p.1, p.2, p.3)).collect();
    let (res_pos, res_vel) =
        compute_trajectory_residual(&orig, &rec_pts, 100.0).map_err(VideoError::InvalidFrame)?;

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
    Ok(Some(MotionTrackRecord {
        track_id: tr.track_id,
        stream_id: stream_id.to_string(),
        coordinate_frame: "image_2d".to_string(),
        samples: tr.samples,
        intervals,
        source_frame_digests: src_digests,
        interpolated_count: interp_cnt,
        occlusion_recoveries: tr.occlusion_recoveries,
        residual_pos: res_pos,
        residual_vel: res_vel,
    }))
}

fn validate_obs_refs(
    graph: &GraphState,
    refs: &[String],
    expected_modality: &str,
    expected_clock: &str,
) -> Result<Vec<(String, i64)>, KernelError> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for raw_id in refs {
        if raw_id.trim().is_empty() {
            return Err(KernelError::Codec(
                "invalid_obs_ref: empty observation reference".to_string(),
            ));
        }
        let nid = crate::mind_graph::observation_node_id(raw_id);
        if !seen.insert(nid.clone()) {
            return Err(KernelError::Codec(format!(
                "invalid_obs_ref: duplicate reference {raw_id:?}"
            )));
        }
        let Some(node) = graph.get_node(&nid) else {
            return Err(KernelError::Codec(format!(
                "invalid_obs_ref: missing observation {raw_id:?}"
            )));
        };
        if node.lifecycle != VALIDITY_ACTIVE {
            return Err(KernelError::Codec(format!(
                "invalid_obs_ref: inactive observation {raw_id:?} (lifecycle={})",
                node.lifecycle
            )));
        }
        let rec = node_to_observation(node).map_err(KernelError::Codec)?;
        if rec.modality != expected_modality {
            return Err(KernelError::Codec(format!(
                "invalid_obs_ref: observation {raw_id:?} has modality {:?}, expected {expected_modality:?}",
                rec.modality
            )));
        }
        if !is_permitted_for_learning(&rec.allowed_use, &rec.source_id) {
            return Err(KernelError::Codec(format!(
                "invalid_obs_ref: observation {raw_id:?} allowed_use {:?} not permitted",
                rec.allowed_use
            )));
        }
        if rec.clock_domain != expected_clock {
            return Err(KernelError::Codec(format!(
                "invalid_obs_ref: clock_domain mismatch for {raw_id:?} ({:?} != {expected_clock:?})",
                rec.clock_domain
            )));
        }
        out.push((rec.obs_id, rec.acquisition_ms));
    }
    Ok(out)
}

/// Continuous bounded stream processor with persistent `VideoStreamState` (`Phases 1–4`).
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

    /// Ingest a packet into the persistent scoped stream atomically inside `WorkspaceRuntime`.
    /// Supports continuous multi-packet streaming across restarts, scene cut resets, strict
    /// within-packet & cross-packet deduplication, same-seq conflict rejection, pre-commit
    /// cancellation, workspace observation ref validation, and ordered motion consolidation!
    pub fn ingest_clip(
        &self,
        runtime: &mut WorkspaceRuntime,
        packet: &VideoClipPacket,
        pre_commit_guard: Option<&dyn Fn() -> Result<(), KernelError>>,
    ) -> Result<VideoIngestReport, VideoError> {
        validate_clip_packet(packet)?;
        if packet.timing_quality == TimingQuality::Unknown
            || packet
                .frames
                .iter()
                .any(|f| f.timing_quality == TimingQuality::Unknown)
        {
            return Err(VideoError::InvalidFrame(
                "timing_unknown: precision motion fusion blocked when source timing metadata is unknown"
                    .to_string(),
            ));
        }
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

        // Explicit versioned state load (rejects corrupt state; migrates legacy `hcir.video_dedup.v1`!; `P0.1`).
        let pre_exts = runtime
            .optional_extensions()
            .map_err(|e| VideoError::Storage(format!("{e:?}")))?;
        let (prior_store, _had_legacy) = load_video_state_store_from_exts(&pre_exts)
            .map_err(|e| VideoError::InvalidState(format!("{e:?}")))?;
        if prior_store.erased_streams.contains(&packet.stream_id) {
            return Err(VideoError::PolicyDenied(format!(
                "stream {:?} was erased; ingestion rejected",
                packet.stream_id
            )));
        }
        let prior_opt = prior_store.streams.get(&packet.stream_id).cloned();
        let mut st = prior_opt.clone().unwrap_or_else(|| VideoStreamState {
            stream_id: packet.stream_id.clone(),
            stream_generation: 0,
            scene_generation: 0,
            source_id: packet.source_id.clone(),
            clock_domain: packet.source_clock.clone(),
            time_base_num: packet.time_base_num,
            time_base_den: packet.time_base_den,
            width: packet.frames[0].width,
            height: packet.frames[0].height,
            retention_policy: packet.retention_policy.clone(),
            job_state: VideoJobState::Pending,
            ..Default::default()
        });
        if prior_opt.is_some()
            && !st.legacy_sealed
            && (st.source_id != packet.source_id
                || st.clock_domain != packet.source_clock
                || (st.time_base_num != 0 && st.time_base_num != packet.time_base_num)
                || (st.time_base_den != 0 && st.time_base_den != packet.time_base_den))
        {
            return Err(VideoError::Conflict(format!(
                "stream_metadata_conflict: stream {:?} pinned to source={:?}/clock={:?}/tb={}/{}, got source={:?}/clock={:?}/tb={}/{}",
                packet.stream_id,
                st.source_id,
                st.clock_domain,
                st.time_base_num,
                st.time_base_den,
                packet.source_id,
                packet.source_clock,
                packet.time_base_num,
                packet.time_base_den
            )));
        }
        if st.width == 0 && st.height == 0 && st.legacy_sealed {
            st.width = packet.frames[0].width;
            st.height = packet.frames[0].height;
        }
        if matches!(st.job_state, VideoJobState::Erased) {
            return Err(VideoError::PolicyDenied(format!(
                "stream {:?} was erased",
                packet.stream_id
            )));
        }
        if matches!(st.job_state, VideoJobState::Cancelled) {
            return Err(VideoError::Cancelled);
        }

        let initial_gen = st.stream_generation;
        let had_bg = !st.bg_rgba.is_empty();
        let w = st.width as usize;
        let h = st.height as usize;

        // Within-packet + cross-packet deduplication & same-seq conflict rejection (`V03`, `V04`).
        let mut unique_frames = Vec::new();
        let mut batch_seq_dig: BTreeMap<u64, String> = BTreeMap::new();
        let mut batch_seen_dig: BTreeSet<String> = BTreeSet::new();
        let mut frames_deduplicated = 0usize;

        for f in &packet.frames {
            if f.duplicate_of_source_index.is_some() {
                frames_deduplicated += 1;
                continue;
            }
            if f.width as usize != w || f.height as usize != h {
                return Err(VideoError::InvalidFrame(format!(
                    "resolution mismatch {}x{} != stream {}x{}",
                    f.width, f.height, w, h
                )));
            }
            let dig = f.digest();
            if let Some(floor) = st.replay_floor_seq {
                if f.frame_seq <= floor {
                    return Err(VideoError::Conflict(format!(
                        "replay_too_old: stream {:?} seq {} <= replay_floor_seq {floor}",
                        packet.stream_id, f.frame_seq
                    )));
                }
            }
            if let Some(prev_d) = st.seq_to_digest.get(&f.frame_seq) {
                if prev_d != &dig {
                    return Err(VideoError::Conflict(format!(
                        "frame_seq_conflict: stream {:?} seq {} already committed with different content",
                        packet.stream_id, f.frame_seq
                    )));
                }
                frames_deduplicated += 1;
                continue;
            }
            if let Some(b_prev) = batch_seq_dig.get(&f.frame_seq) {
                if b_prev != &dig {
                    return Err(VideoError::Conflict(format!(
                        "within_packet_seq_conflict: stream {:?} seq {} appears twice with different content",
                        packet.stream_id, f.frame_seq
                    )));
                }
                frames_deduplicated += 1;
                continue;
            }
            if st.seen_frame_digests.contains(&dig) || !batch_seen_dig.insert(dig.clone()) {
                frames_deduplicated += 1;
                continue;
            }
            batch_seq_dig.insert(f.frame_seq, dig.clone());
            unique_frames.push((f, dig));
        }

        // P0.4 #2: Finalize an open Running stream even when replayed tail has 0 unique frames!
        let finalize_only = unique_frames.is_empty()
            && packet.finalize_stream
            && st.job_state == VideoJobState::Running;
        if unique_frames.is_empty() && !finalize_only {
            return Ok(VideoIngestReport {
                stream_id: packet.stream_id.clone(),
                job_state: st.job_state,
                stream_generation: st.stream_generation,
                scene_generation: st.scene_generation,
                frames_processed: 0,
                frames_deduplicated,
                cuts_detected: 0,
                camera_shifts_px: Vec::new(),
                tracks: Vec::new(),
                events: Vec::new(),
                pattern: None,
                consolidated_existing_concept: false,
                cancelled: false,
            });
        }
        if !unique_frames.is_empty() && st.job_state == VideoJobState::Completed {
            return Err(VideoError::InvalidState(format!(
                "completed_stream_sealed: stream {:?} is Completed; open a new stream_id for unseen frames",
                packet.stream_id
            )));
        }
        if st.legacy_sealed {
            return Err(VideoError::InvalidState(format!(
                "legacy_sealed: stream {:?} migrated from {VIDEO_DEDUP_EXT_KEY}; open a new generation/stream_id for unseen frames",
                packet.stream_id
            )));
        }

        // Order frames deterministically by `(frame_seq, pts_ms)` if packet arrived out of order.
        unique_frames.sort_by_key(|(f, _)| (f.frame_seq, f.pts_ms));

        let mut camera_shifts_px = Vec::new();
        let mut cuts_detected = 0usize;
        let mut finished_tracks: Vec<ActiveTrackState> = Vec::new();
        let mut events: Vec<MotionEventRecord> = Vec::new();
        let mut is_bg_init = !had_bg;
        let mut prev_pts = st
            .last_pts_ms
            .unwrap_or_else(|| unique_frames.first().map(|(f, _)| f.pts_ms).unwrap_or(0));

        st.job_state = VideoJobState::Running;
        for chunk in unique_frames.chunks(self.cfg.chunk_size.max(1)) {
            if self.cancelled.load(Ordering::SeqCst) {
                return Err(VideoError::Cancelled);
            }
            for (frame, dig) in chunk {
                if self.cancelled.load(Ordering::SeqCst) {
                    return Err(VideoError::Cancelled);
                }
                let curr_gray = to_gray(&frame.rgba, w, h);
                st.seen_frame_digests.insert(dig.clone());
                st.seq_to_digest.insert(frame.frame_seq, dig.clone());
                while st.seq_to_digest.len() > MAX_RETAINED_STREAM_SEQ {
                    if let Some((ev_seq, ev_dig)) = st.seq_to_digest.pop_first() {
                        st.seen_frame_digests.remove(&ev_dig);
                        st.replay_floor_seq =
                            Some(st.replay_floor_seq.map_or(ev_seq, |fl| fl.max(ev_seq)));
                    }
                }
                st.last_seq = Some(
                    st.last_seq
                        .map_or(frame.frame_seq, |l| l.max(frame.frame_seq)),
                );

                if is_bg_init {
                    st.bg_rgba = frame.rgba.clone();
                    st.prev_gray = curr_gray;
                    st.cum_shift_from_bg = (0, 0);
                    camera_shifts_px.push((0, 0));
                    prev_pts = frame.pts_ms;
                    st.last_pts_ms = Some(frame.pts_ms);
                    is_bg_init = false;
                    continue;
                }

                let step_shift = estimate_camera_shift(
                    &st.prev_gray,
                    &curr_gray,
                    w,
                    h,
                    self.cfg.max_camera_shift_px,
                );
                st.cum_shift_from_bg.0 += step_shift.0;
                st.cum_shift_from_bg.1 += step_shift.1;
                camera_shifts_px.push(step_shift);
                st.prev_gray = curr_gray.clone();

                let (blobs, fg_fraction) = detect_foreground_blobs(
                    &st.bg_rgba,
                    &frame.rgba,
                    w,
                    h,
                    st.cum_shift_from_bg,
                    self.cfg.fg_threshold,
                    self.cfg.min_blob_pixels,
                );
                let time_backwards = frame.pts_ms < prev_pts;
                let is_cut =
                    frame.discontinuity || time_backwards || fg_fraction > self.cfg.cut_fg_fraction;
                let dt_s = ((frame.pts_ms - prev_pts) as f64 / 1000.0).max(0.001);
                prev_pts = frame.pts_ms;
                st.last_pts_ms = Some(frame.pts_ms);

                // Phase 1 #4 (`V06`): Scene cut finalizes existing trajectories, resets bg/camera!
                if is_cut {
                    finished_tracks.append(&mut st.active_tracks);
                    st.scene_generation = st.scene_generation.saturating_add(1);
                    cuts_detected += 1;
                    let eno = st.next_event_num;
                    st.next_event_num += 1;
                    events.push(MotionEventRecord {
                        event_id: format!("ev_{}_s{}_{eno}", packet.stream_id, st.scene_generation),
                        stream_id: packet.stream_id.clone(),
                        kind: "scene_cut".to_string(),
                        pts_ms: frame.pts_ms,
                        participants: Vec::new(),
                        uncertainty_ms: 0,
                        correlated_audio_obs_ids: Vec::new(),
                        correlated_sensor_obs_ids: Vec::new(),
                    });
                    st.bg_rgba = frame.rgba.clone();
                    st.prev_gray = curr_gray;
                    st.cum_shift_from_bg = (0, 0);
                    continue;
                }

                let mut used_blobs = vec![false; blobs.len()];
                let mut matched_track = vec![false; st.active_tracks.len()];
                let mut pairs: Vec<(f64, usize, usize)> = Vec::new();
                for (ti, tr) in st.active_tracks.iter().enumerate() {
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
                    let tr = &mut st.active_tracks[ti];
                    let bl = &blobs[bi];
                    let prev_s = tr.samples.last().expect("non-empty").clone();
                    if tr.missed_frames > 0 {
                        tr.occlusion_recoveries += 1;
                        let eno = st.next_event_num;
                        st.next_event_num += 1;
                        events.push(MotionEventRecord {
                            event_id: format!(
                                "ev_{}_s{}_{eno}",
                                packet.stream_id, st.scene_generation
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
                            let eno = st.next_event_num;
                            st.next_event_num += 1;
                            events.push(MotionEventRecord {
                                event_id: format!(
                                    "ev_{}_s{}_{eno}",
                                    packet.stream_id, st.scene_generation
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
                        let eno = st.next_event_num;
                        st.next_event_num += 1;
                        events.push(MotionEventRecord {
                            event_id: format!(
                                "ev_{}_s{}_{eno}",
                                packet.stream_id, st.scene_generation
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
                        let eno = st.next_event_num;
                        st.next_event_num += 1;
                        events.push(MotionEventRecord {
                            event_id: format!(
                                "ev_{}_s{}_{eno}",
                                packet.stream_id, st.scene_generation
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
                        cut_epoch: st.scene_generation,
                        frame_digest: dig.clone(),
                    });
                }

                let mut still_active = Vec::new();
                for (ti, mut tr) in std::mem::take(&mut st.active_tracks)
                    .into_iter()
                    .enumerate()
                {
                    if !matched_track[ti] {
                        if tr.missed_frames == 0 {
                            let eno = st.next_event_num;
                            st.next_event_num += 1;
                            events.push(MotionEventRecord {
                                event_id: format!(
                                    "ev_{}_s{}_{eno}",
                                    packet.stream_id, st.scene_generation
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
                                cut_epoch: st.scene_generation,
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
                st.active_tracks = still_active;

                for (bi, bl) in blobs.iter().enumerate() {
                    if used_blobs[bi] {
                        continue;
                    }
                    let tid = format!(
                        "trk_{}_s{}_{}",
                        packet.stream_id, st.scene_generation, st.next_track_num
                    );
                    st.next_track_num += 1;
                    st.active_tracks.push(ActiveTrackState {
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
                            cut_epoch: st.scene_generation,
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

                for i in 0..st.active_tracks.len() {
                    for j in (i + 1)..st.active_tracks.len() {
                        let a = st.active_tracks[i].samples.last().expect("non-empty");
                        let b = st.active_tracks[j].samples.last().expect("non-empty");
                        if a.interpolated || b.interpolated {
                            continue;
                        }
                        let dist = (a.cx - b.cx).hypot(a.cy - b.cy);
                        let touch = (a.radius_px + b.radius_px) + self.cfg.contact_dist_px as f64;
                        if dist <= touch {
                            let recent = st.recent_contacts.iter().chain(events.iter()).any(|e| {
                                e.kind == "contact_candidate"
                                    && e.participants.contains(&st.active_tracks[i].track_id)
                                    && e.participants.contains(&st.active_tracks[j].track_id)
                                    && frame.pts_ms.saturating_sub(e.pts_ms).abs() < 250
                            });
                            if !recent {
                                let eno = st.next_event_num;
                                st.next_event_num += 1;
                                let ev_rec = MotionEventRecord {
                                    event_id: format!(
                                        "ev_{}_s{}_{eno}",
                                        packet.stream_id, st.scene_generation
                                    ),
                                    stream_id: packet.stream_id.clone(),
                                    kind: "contact_candidate".to_string(),
                                    pts_ms: frame.pts_ms,
                                    participants: vec![
                                        st.active_tracks[i].track_id.clone(),
                                        st.active_tracks[j].track_id.clone(),
                                    ],
                                    uncertainty_ms: 50,
                                    correlated_audio_obs_ids: Vec::new(),
                                    correlated_sensor_obs_ids: Vec::new(),
                                };
                                st.recent_contacts.push(ev_rec.clone());
                                if st.recent_contacts.len() > 64 {
                                    st.recent_contacts.remove(0);
                                }
                                events.push(ev_rec);
                            }
                        }
                    }
                }
            }
        }

        // P0.4 #1: Retain early-closed tracks across packets until finalization;
        // P0.6 #4: Expire heavy pixels/buffers on `Completed` so resident state stays bounded!
        let mut tracks_to_fit = std::mem::take(&mut st.finished_tracks_buf);
        tracks_to_fit.extend(finished_tracks);
        if packet.finalize_stream {
            tracks_to_fit.append(&mut st.active_tracks);
            st.job_state = VideoJobState::Completed;
            st.bg_rgba.clear();
            st.prev_gray.clear();
            st.recent_contacts.clear();
        } else {
            st.finished_tracks_buf = tracks_to_fit.clone();
            if st.finished_tracks_buf.len() > 64 {
                let drop_n = st.finished_tracks_buf.len() - 64;
                st.finished_tracks_buf.drain(..drop_n);
            }
            tracks_to_fit.extend(st.active_tracks.iter().cloned());
            st.job_state = VideoJobState::Running;
        }
        st.checkpoint_seq = st.last_seq.unwrap_or(0);
        st.stream_generation = st.stream_generation.saturating_add(1);

        let mut tracks_out = Vec::new();
        for tr in tracks_to_fit {
            if let Some(rec) = fit_track_record(tr, &packet.stream_id, &self.cfg)? {
                tracks_out.push(rec);
            }
        }

        let allowed_use = packet.allowed_use.clone();
        // Validate inline audio/sensor payloads through unified admission checks (`P0.2 #3`).
        let mut inline_obs_nodes: Vec<FastNode> = Vec::new();
        let mut inline_audio_seen = BTreeSet::new();
        for a in &packet.audio {
            if a.obs_id.trim().is_empty() || a.source_id.trim().is_empty() {
                return Err(VideoError::InvalidFrame(
                    "inline audio observation requires non-empty obs_id and source_id".into(),
                ));
            }
            if !is_permitted_for_learning(&allowed_use, &a.source_id) {
                return Err(VideoError::PolicyDenied(format!(
                    "inline audio source {:?} not permitted for {allowed_use:?}",
                    a.source_id
                )));
            }
            let norm_id = observation_node_id(&a.obs_id);
            if !inline_audio_seen.insert(norm_id) {
                return Err(VideoError::InvalidFrame(format!(
                    "duplicate inline audio obs_id {:?}",
                    a.obs_id
                )));
            }
            let digest = blake3::hash(&a.wav_bytes).to_hex().to_string();
            let orec = MultimodalObservationRecord {
                obs_id: a.obs_id.clone(),
                source_id: a.source_id.clone(),
                modality: "audio".to_string(),
                acquisition_ms: a.acquisition_ms,
                clock_domain: a.clock_domain.clone(),
                unit: None,
                uncertainty: None,
                sensor_value: None,
                payload_digest: digest,
                allowed_use: allowed_use.clone(),
                vector: Vec::new(),
                reference_frame: None,
                calibration_rev: None,
                audio_frames: Vec::new(),
            };
            let onode = observation_to_node(&orec).map_err(VideoError::InvalidFrame)?;
            inline_obs_nodes.push(onode);
            if a.clock_domain == packet.source_clock {
                for ev in &mut events {
                    if (a.acquisition_ms - ev.pts_ms).abs() <= self.cfg.av_sync_window_ms
                        && !ev.correlated_audio_obs_ids.contains(&a.obs_id)
                    {
                        ev.correlated_audio_obs_ids.push(a.obs_id.clone());
                    }
                }
            }
        }
        let mut inline_sensor_seen = BTreeSet::new();
        for s in &packet.sensors {
            if s.sample.sample_id.trim().is_empty() || s.sample.sensor_id.trim().is_empty() {
                return Err(VideoError::InvalidFrame(
                    "inline sensor observation requires non-empty sample_id and sensor_id".into(),
                ));
            }
            if !is_permitted_for_learning(&allowed_use, &s.sample.sensor_id) {
                return Err(VideoError::PolicyDenied(format!(
                    "inline sensor source {:?} not permitted for {allowed_use:?}",
                    s.sample.sensor_id
                )));
            }
            if s.sample.uncertainty < 0.0 || !s.sample.uncertainty.is_finite() {
                return Err(VideoError::InvalidFrame(
                    "inline sensor uncertainty must be finite and non-negative".into(),
                ));
            }
            if let Some(val) = s.sample.value {
                if !val.is_finite() {
                    return Err(VideoError::InvalidFrame(
                        "inline sensor value must be finite".into(),
                    ));
                }
            }
            let norm_id = observation_node_id(&s.sample.sample_id);
            if !inline_sensor_seen.insert(norm_id) {
                return Err(VideoError::InvalidFrame(format!(
                    "duplicate inline sensor sample_id {:?}",
                    s.sample.sample_id
                )));
            }
            let digest = blake3::hash(
                serde_json::to_string(&s.sample)
                    .unwrap_or_default()
                    .as_bytes(),
            )
            .to_hex()
            .to_string();
            let orec = MultimodalObservationRecord {
                obs_id: s.sample.sample_id.clone(),
                source_id: s.sample.sensor_id.clone(),
                modality: "sensor".to_string(),
                acquisition_ms: s.sample.timestamp_ms,
                clock_domain: s.clock_domain.clone(),
                unit: Some(s.sample.unit.clone()),
                uncertainty: Some(s.sample.uncertainty),
                sensor_value: s.sample.value,
                payload_digest: digest,
                allowed_use: allowed_use.clone(),
                vector: Vec::new(),
                reference_frame: Some(s.sample.reference_frame.clone()),
                calibration_rev: Some(s.sample.calibration_rev),
                audio_frames: Vec::new(),
            };
            let onode = observation_to_node(&orec).map_err(VideoError::InvalidFrame)?;
            inline_obs_nodes.push(onode);
            if s.clock_domain == packet.source_clock {
                for ev in &mut events {
                    if (s.sample.timestamp_ms - ev.pts_ms).abs() <= self.cfg.av_sync_window_ms
                        && !ev.correlated_sensor_obs_ids.contains(&s.sample.sample_id)
                    {
                        ev.correlated_sensor_obs_ids
                            .push(s.sample.sample_id.clone());
                    }
                }
            }
        }

        let sid = packet.stream_id.clone();
        let prov = packet.provenance.clone();
        let src_id = packet.source_id.clone();
        let src_clock = packet.source_clock.clone();
        let a_refs = packet.audio_obs_refs.clone();
        let s_refs = packet.sensor_obs_refs.clone();
        let av_win = self.cfg.av_sync_window_ms;
        let match_cfg = self.cfg.match_cfg.clone();
        let created_ms = unique_frames
            .first()
            .map(|(f, _)| f.pts_ms)
            .or(st.last_pts_ms)
            .unwrap_or(0);
        let last_obs_ms = unique_frames
            .last()
            .map(|(f, _)| f.pts_ms)
            .or(st.last_pts_ms)
            .unwrap_or(0);
        let cancel_ref = self.cancelled.clone();
        let st_final = st.clone();
        let tracks_tx = tracks_out.clone();
        let mut events_tx = events.clone();

        // Atomic commit with optimistic stream-generation check, pre-commit cancellation (`V08`),
        // workspace observation ref validation (`V20`), and motion concept consolidation (`V18`)!
        let (pattern_out, consolidated, final_events) = runtime
            .transact_graph_and_extensions_with_rev(|rev, graph, exts| {
                // P0.5: Authorization guard runs FIRST (denial never masked by cancellation!);
                // then cancellation is checked right inside the lock before mutation (`V08`)!
                if let Some(guard) = pre_commit_guard {
                    guard()?;
                }
                if cancel_ref.load(Ordering::SeqCst) {
                    return Err(KernelError::Codec("video_cancelled".to_string()));
                }
                let (mut store, migrated_legacy) = load_video_state_store_from_exts(exts)?;
                if store.erased_streams.contains(&sid) {
                    return Err(KernelError::Denied);
                }
                // V05: Optimistic generation check prevents concurrent duplicate/stale clobber!
                if let Some(cur) = store.streams.get(&sid) {
                    if cur.job_state == VideoJobState::Cancelled {
                        return Err(KernelError::Codec("video_cancelled".to_string()));
                    }
                    if cur.legacy_sealed {
                        return Err(KernelError::Codec("legacy_sealed".to_string()));
                    }
                    if cur.stream_generation != initial_gen {
                        return Err(KernelError::Conflict);
                    }
                }

                // Phase 4 #16 (`V20`): Validate referenced workspace observations atomically!
                let resolved_audio = validate_obs_refs(graph, &a_refs, "audio", &src_clock)?;
                let resolved_sensors = validate_obs_refs(graph, &s_refs, "sensor", &src_clock)?;
                for ev in &mut events_tx {
                    for (aoid, ams) in &resolved_audio {
                        if (*ams - ev.pts_ms).abs() <= av_win
                            && !ev.correlated_audio_obs_ids.contains(aoid)
                        {
                            ev.correlated_audio_obs_ids.push(aoid.clone());
                        }
                    }
                    for (soid, sms) in &resolved_sensors {
                        if (*sms - ev.pts_ms).abs() <= av_win
                            && !ev.correlated_sensor_obs_ids.contains(soid)
                        {
                            ev.correlated_sensor_obs_ids.push(soid.clone());
                        }
                    }
                }

                let mut next = graph.clone();
                // P0.2 #3: Persist admitted inline observations atomically so every edge resolves!
                for onode in &inline_obs_nodes {
                    if !next.nodes.contains_key(&onode.id) {
                        next = next.with_node_added(onode.clone());
                    }
                }
                for tr in &tracks_tx {
                    let tnid = motion_track_node_id(&tr.track_id);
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
                        let ivnid = motion_interval_node_id(&iv.interval_id);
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
                            id: format!("edge:miv:{ivnid}:{tnid}"),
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

                for ev in &events_tx {
                    let enid = motion_event_node_id(&ev.event_id);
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
                    for aoid in &ev.correlated_audio_obs_ids {
                        let tgt = observation_node_id(aoid);
                        if next
                            .get_node(&tgt)
                            .is_some_and(|n| n.lifecycle == VALIDITY_ACTIVE)
                        {
                            next = next.with_edge_added(FastEdge {
                                id: format!("edge:avcorr:{enid}:{tgt}"),
                                edge_type: EDGE_TYPE_CO_OCCURS_WITH.into(),
                                sources: vec![enid.clone()],
                                targets: vec![tgt],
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
                    for soid in &ev.correlated_sensor_obs_ids {
                        let tgt = observation_node_id(soid);
                        if next
                            .get_node(&tgt)
                            .is_some_and(|n| n.lifecycle == VALIDITY_ACTIVE)
                        {
                            next = next.with_edge_added(FastEdge {
                                id: format!("edge:scorr:{enid}:{tgt}"),
                                edge_type: EDGE_TYPE_CO_OCCURS_WITH.into(),
                                sources: vec![enid.clone()],
                                targets: vec![tgt],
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
                }

                // Phase 3 #9–11 (`V01`, `V18`): Build ordered pattern from ALL stream events
                // (prior persisted chunks + current chunk) so split packets match single-packet!
                let (pat_opt, consol) = if !tracks_tx.is_empty() && packet.finalize_stream {
                    let mut all_events_map: BTreeMap<String, MotionEventRecord> = BTreeMap::new();
                    for en in next.nodes_of_type(NODE_TYPE_MOTION_EVENT) {
                        if en.lifecycle == VALIDITY_ACTIVE
                            && en.properties.get("stream_id").map(String::as_str)
                                == Some(sid.as_str())
                        {
                            let ev_id = en.id.strip_prefix("mevent:").unwrap_or(&en.id).to_string();
                            all_events_map.insert(
                                ev_id.clone(),
                                MotionEventRecord {
                                    event_id: ev_id,
                                    stream_id: sid.clone(),
                                    kind: en.properties.get("kind").cloned().unwrap_or_default(),
                                    pts_ms: en
                                        .properties
                                        .get("pts_ms")
                                        .and_then(|s| s.parse().ok())
                                        .unwrap_or(0),
                                    participants: en
                                        .properties
                                        .get("participants_json")
                                        .and_then(|s| serde_json::from_str(s).ok())
                                        .unwrap_or_default(),
                                    uncertainty_ms: en
                                        .properties
                                        .get("uncertainty_ms")
                                        .and_then(|s| s.parse().ok())
                                        .unwrap_or(0),
                                    correlated_audio_obs_ids: en
                                        .properties
                                        .get("correlated_audio_json")
                                        .and_then(|s| serde_json::from_str(s).ok())
                                        .unwrap_or_default(),
                                    correlated_sensor_obs_ids: en
                                        .properties
                                        .get("correlated_sensor_json")
                                        .and_then(|s| serde_json::from_str(s).ok())
                                        .unwrap_or_default(),
                                },
                            );
                        }
                    }
                    for ev in &events_tx {
                        all_events_map.insert(ev.event_id.clone(), ev.clone());
                    }
                    let mut all_events: Vec<MotionEventRecord> =
                        all_events_map.into_values().collect();
                    all_events.sort_by(|a, b| {
                        a.pts_ms
                            .cmp(&b.pts_ms)
                            .then_with(|| a.event_id.cmp(&b.event_id))
                    });
                    let mut pat = build_ordered_motion_pattern(&sid, &tracks_tx, &all_events, "");
                    let (g2, _cid, did_consolidate) = consolidate_motion_pattern_into_graph(
                        &next,
                        &MotionConsolidationContext {
                            stream_id: &sid,
                            source_id: &src_id,
                            created_ms,
                            last_observed_ms: last_obs_ms,
                            rev,
                        },
                        &mut pat,
                        &match_cfg,
                    )
                    .map_err(KernelError::Codec)?;
                    next = g2;
                    (Some(pat), did_consolidate)
                } else {
                    (None, false)
                };

                // P0.2 #4: Guarantee zero dangling active motion edges ever commit!
                if let Err(violations) = verify_motion_graph_invariants(&next) {
                    return Err(KernelError::Codec(format!(
                        "motion_graph_invariant_violation: {}",
                        violations.join("; ")
                    )));
                }

                store.streams.insert(sid.clone(), st_final);
                let encoded =
                    serde_json::to_string(&store).map_err(|e| KernelError::Codec(e.to_string()))?;
                exts.insert(VIDEO_STATE_EXT_KEY.to_string(), encoded);
                if migrated_legacy {
                    exts.remove(VIDEO_DEDUP_EXT_KEY);
                }
                *graph = next;
                Ok((pat_opt, consol, events_tx))
            })
            .map_err(|e| {
                let s = format!("{e:?}");
                if s.contains("video_cancelled") {
                    VideoError::Cancelled
                } else if s.contains("Conflict") {
                    VideoError::Conflict(s)
                } else if s.contains("Denied") {
                    VideoError::PolicyDenied(s)
                } else if s.contains("corrupt_") || s.contains("legacy_sealed") {
                    VideoError::InvalidState(s)
                } else if s.contains("invalid_obs_ref:") {
                    VideoError::InvalidFrame(s)
                } else {
                    VideoError::Storage(s)
                }
            })?;

        Ok(VideoIngestReport {
            stream_id: packet.stream_id.clone(),
            job_state: st.job_state,
            stream_generation: st.stream_generation,
            scene_generation: st.scene_generation,
            frames_processed: unique_frames.len(),
            frames_deduplicated,
            cuts_detected,
            camera_shifts_px,
            tracks: tracks_out,
            events: final_events,
            pattern: pattern_out,
            consolidated_existing_concept: consolidated,
            cancelled: false,
        })
    }
}

/// Complete stream erasure with shared-concept survival & recomputation (`Phase 2 #6`, `V10`, `V11`).
/// Scrubs raw refs, digests, tracks, intervals, events, patterns, edges, stream checkpoint,
/// and transitively suspends dependent skills while keeping surviving shared concepts ACTIVE!
pub fn erase_stream_evidence(
    runtime: &mut WorkspaceRuntime,
    stream_id: &str,
    pre_commit_guard: Option<&dyn Fn() -> Result<(), KernelError>>,
) -> Result<usize, VideoError> {
    let sid = stream_id.to_string();
    runtime
        .transact_graph_and_extensions_with_rev(|rev, graph, exts| {
            if let Some(guard) = pre_commit_guard {
                guard()?;
            }
            let (mut store, migrated_legacy) = load_video_state_store_from_exts(exts)?;
            // Replace rich stream checkpoint with minimal tombstone record ONLY!
            store.erased_streams.insert(sid.clone());
            store.streams.insert(
                sid.clone(),
                VideoStreamState {
                    stream_id: sid.clone(),
                    job_state: VideoJobState::Erased,
                    retention_policy: "erased_tombstone_only".to_string(),
                    ..Default::default()
                },
            );

            let mut next = graph.clone();
            let mut erased_nodes = BTreeSet::new();
            let mut touched_concepts = BTreeSet::new();

            // Pass 1: discover & erase all motion nodes belonging to `stream_id`.
            for n in graph.nodes.values() {
                if matches!(
                    n.node_type.as_str(),
                    NODE_TYPE_MOTION_TRACK
                        | NODE_TYPE_MOTION_INTERVAL
                        | NODE_TYPE_MOTION_EVENT
                        | NODE_TYPE_MOTION_PATTERN
                ) && n.properties.get("stream_id").map(String::as_str) == Some(sid.as_str())
                {
                    if n.node_type == NODE_TYPE_MOTION_PATTERN {
                        if let Some(cid) = n.properties.get("concept_id") {
                            touched_concepts.insert(cid.clone());
                        }
                    }
                    erased_nodes.insert(n.id.clone());
                    next = next.with_node_added(FastNode {
                        id: n.id.clone(),
                        node_type: n.node_type.clone(),
                        lifecycle: VALIDITY_ERASED.to_string(),
                        properties: HashMap::from([
                            ("schema_version".into(), VIDEO_SCHEMA_VERSION.into()),
                            ("stream_id".into(), sid.clone()),
                            ("erased_at_rev".into(), rev.to_string()),
                            ("validity_state".into(), VALIDITY_ERASED.into()),
                        ]),
                        created_at: n.created_at,
                    });
                }
            }

            // Pass 2: erase edges owned by `sid` or referencing any erased motion node BEFORE concept reduction.
            let initial_edges: Vec<FastEdge> = next
                .edges
                .values()
                .filter(|e| {
                    e.properties.get("stream_id").map(String::as_str) == Some(sid.as_str())
                        || e.sources.iter().any(|s| erased_nodes.contains(s))
                        || e.targets.iter().any(|t| erased_nodes.contains(t))
                })
                .cloned()
                .collect();
            for mut e in initial_edges {
                e.properties
                    .insert("validity_state".to_string(), VALIDITY_ERASED.to_string());
                e.properties
                    .insert("erased_at_rev".to_string(), rev.to_string());
                next = next.with_edge_added(e);
            }

            // Pass 3 (`P0.3`): Recompute EVERY touched concept through the single evidence-driven reducer!
            // Zero deleted `stream_id` written onto surviving concept nodes!
            let mut erased_concepts = BTreeSet::new();
            for cid in touched_concepts {
                let cnode_opt = next.get_node(&cid).cloned();
                let Some(cnode) = cnode_opt else {
                    continue;
                };
                if cnode.node_type != NODE_TYPE_CONCEPT || cnode.lifecycle != VALIDITY_ACTIVE {
                    continue;
                }
                match recompute_motion_concept_from_graph(&next, &cid)
                    .map_err(KernelError::Codec)?
                {
                    Some((rebuilt, _mc)) => {
                        next = next.with_node_added(rebuilt);
                    }
                    None => {
                        erased_concepts.insert(cid.clone());
                        next = next.with_node_added(FastNode {
                            id: cnode.id.clone(),
                            node_type: cnode.node_type.clone(),
                            lifecycle: VALIDITY_ERASED.to_string(),
                            properties: HashMap::from([
                                ("schema_version".into(), MIND_SCHEMA_VERSION.into()),
                                ("erased_at_rev".into(), rev.to_string()),
                                ("validity_state".into(), VALIDITY_ERASED.into()),
                            ]),
                            created_at: cnode.created_at,
                        });
                    }
                }
            }

            // Pass 4: erase EVERY edge incident on newly-erased concepts too (zero dangling edges!).
            if !erased_concepts.is_empty() {
                let concept_edges: Vec<FastEdge> = next
                    .edges
                    .values()
                    .filter(|e| {
                        e.properties.get("validity_state").map(String::as_str)
                            != Some(VALIDITY_ERASED)
                            && (e.sources.iter().any(|s| erased_concepts.contains(s))
                                || e.targets.iter().any(|t| erased_concepts.contains(t)))
                    })
                    .cloned()
                    .collect();
                for mut e in concept_edges {
                    e.properties
                        .insert("validity_state".to_string(), VALIDITY_ERASED.to_string());
                    e.properties
                        .insert("erased_at_rev".to_string(), rev.to_string());
                    next = next.with_edge_added(e);
                }
            }

            // Pass 5: transitively suspend skills depending on erased nodes or newly-erased concepts
            // without embedding the deleted `stream_id` in surviving metadata!
            let mut dep_roots = erased_nodes.clone();
            dep_roots.extend(erased_concepts);
            let affected_skills = traverse_dependent_skills(&next, &dep_roots);
            for snid in affected_skills {
                if let Some(mut snode) = next.get_node(&snid).cloned() {
                    snode.lifecycle = "SUSPENDED".to_string();
                    snode.properties.insert("active".into(), "false".into());
                    snode.properties.insert(
                        "suspended_reason".into(),
                        "dependent_evidence_erased".into(),
                    );
                    next = next.with_node_added(snode);
                }
            }

            // Verify zero dangling active motion edges remain after erasure!
            if let Err(violations) = verify_motion_graph_invariants(&next) {
                return Err(KernelError::Codec(format!(
                    "motion_graph_invariant_violation_after_erasure: {}",
                    violations.join("; ")
                )));
            }

            let erased_count = erased_nodes.len();
            let encoded =
                serde_json::to_string(&store).map_err(|e| KernelError::Codec(e.to_string()))?;
            exts.insert(VIDEO_STATE_EXT_KEY.to_string(), encoded);
            if migrated_legacy {
                exts.remove(VIDEO_DEDUP_EXT_KEY);
            }
            *graph = next;
            Ok(erased_count)
        })
        .map_err(|e| {
            let s = format!("{e:?}");
            if s.contains("Denied") {
                VideoError::PolicyDenied(s)
            } else if s.contains("corrupt_") {
                VideoError::InvalidState(s)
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

/// Query active motion patterns (excludes `ERASED` streams and inactive concepts!).
pub fn list_active_motion_patterns(
    graph: &GraphState,
    stream_filter: Option<&str>,
) -> Vec<serde_json::Value> {
    let mut out = Vec::new();
    for n in graph.nodes_of_type(NODE_TYPE_MOTION_PATTERN) {
        if n.lifecycle != VALIDITY_ACTIVE {
            continue;
        }
        if let Some(sf) = stream_filter {
            if n.properties.get("stream_id").map(String::as_str) != Some(sf) {
                continue;
            }
        }
        let cid = n.properties.get("concept_id").cloned().unwrap_or_default();
        if graph
            .get_node(&cid)
            .is_none_or(|cn| cn.lifecycle != VALIDITY_ACTIVE)
        {
            continue;
        }
        out.push(serde_json::json!({
            "node_id": n.id,
            "stream_id": n.properties.get("stream_id"),
            "pattern_id": n.properties.get("pattern_id"),
            "concept_id": cid,
            "repetition_count": n.properties.get("repetition_count").and_then(|s| s.parse::<u32>().ok()),
            "coordinate_frame": n.properties.get("coordinate_frame"),
        }));
    }
    out.sort_by(|a, b| a["node_id"].as_str().cmp(&b["node_id"].as_str()));
    out
}
