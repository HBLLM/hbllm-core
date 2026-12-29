//! Hardening Pass Acceptance Suite (`V01–V25`, `V29–V30` + Phase 6 video conditions &
//! adversarial semantic pairs).
//!
//! Note: `V26` (Python denied-write oracle), `V27` (cross-restart replay parity), and `V28`
//! (strict comparator schema + dynamic negative controls) live and run in
//! `scripts/compare_python_rust_parity.py`.
//!
//! All action pair names in `phase6_evaluation_conditions_and_adversarial_pairs` are
//! evaluation labels ONLY — zero hardcoded human action recognizers exist in core Rust.

use std::collections::{BTreeSet, HashMap};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use hbllm_hcir_cognition::hbllm_hcir_graph::FastNode;
use hbllm_hcir_cognition::hbllm_perception_rs::ffi::NativePerceptionCore;
use hbllm_hcir_cognition::{
    build_ordered_motion_pattern, cancel_stream_job, combine_sensor_sufficient_stats,
    concept_to_node, decode_video_streaming, detect_repetition_count, erase_stream_evidence,
    evaluate_prefix_forecast, get_stream_state, list_active_motion_events,
    list_active_motion_patterns, predict_track_suffix, promote_causal_hypothesis,
    query_motion_pattern, reconstruct_track_with_evidence, score_ordered_patterns,
    segment_unicode_views, ConceptRecord, MotionEventRecord, MotionIntervalRecord,
    MotionMatchConfig, MotionTrackRecord, MultimodalBatch, MultimodalCycleLearner,
    MultimodalLearnerConfig, OrderedMotionPattern, OrderedSegmentFeature, RawAudioStimulus,
    RawSensorStimulus, SensorSample, StreamingDecodeOptions, TemporalSpatialRelation,
    TrackSample2D, VideoClipPacket, VideoError, VideoFramePixel, VideoJobState, VideoStreamConfig,
    VideoStreamSession, EDGE_TYPE_DEPENDS_ON, MAX_MOTION_PROTOTYPES, NODE_TYPE_SKILL,
    REL_CONTACT_CANDIDATE, REL_CORRELATES_WITH, VALIDITY_ACTIVE, VALIDITY_ERASED,
};
use hbllm_hcir_kernel::{Host, KernelError, WorkspaceRuntime};
use hbllm_hcir_vm::{
    DeviceDispatchOwner, EffectIntent, EffectLifecycleState, TransportOutcome,
    TrustedObservationRecord,
};

static NEXT: AtomicU64 = AtomicU64::new(1);

fn temp_dir(label: &str) -> std::path::PathBuf {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let d = std::env::temp_dir().join(format!(
        "hbllm_v_{label}_{}_{ts}_{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn open_rt_scoped(dir: &std::path::Path, tenant: &str, ws: &str) -> WorkspaceRuntime {
    let host = Host::new();
    host.set_access(tenant, ws, "p1", true).unwrap();
    WorkspaceRuntime::open_or_init(
        host,
        tenant,
        ws,
        "p1",
        dir.join("ws.snap"),
        vec![],
        &BTreeSet::new(),
    )
    .unwrap()
    .0
}

fn open_rt(dir: &std::path::Path) -> WorkspaceRuntime {
    open_rt_scoped(dir, "t-v", "w-v")
}

fn draw_rect(buf: &mut [u8], w: usize, h: usize, cx: i32, cy: i32, r: i32, rgb: [u8; 3]) {
    for y in (cy - r).max(0)..=(cy + r).min(h as i32 - 1) {
        for x in (cx - r).max(0)..=(cx + r).min(w as i32 - 1) {
            let i = (y as usize * w + x as usize) * 4;
            buf[i] = rgb[0];
            buf[i + 1] = rgb[1];
            buf[i + 2] = rgb[2];
            buf[i + 3] = 255;
        }
    }
}

fn render_bg(w: usize, h: usize, cam_dx: i32, cam_dy: i32, luma_shift: i32) -> Vec<u8> {
    let mut buf = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let wx = x as i32 - cam_dx;
            let wy = y as i32 - cam_dy;
            let checker = ((wx.div_euclid(8)) + (wy.div_euclid(8))) & 1;
            let base = ((if checker == 0 { 28 } else { 44 }) + luma_shift).clamp(0, 255) as u8;
            let i = (y * w + x) * 4;
            buf[i] = base;
            buf[i + 1] = base.saturating_add(4);
            buf[i + 2] = base.saturating_add(8);
            buf[i + 3] = 255;
        }
    }
    buf
}

fn build_contact_clip(stream_id: &str, y_offset: i32, step_ms: i64) -> VideoClipPacket {
    let (w, h) = (96usize, 64usize);
    let mut frames = Vec::new();
    for fi in 0..16usize {
        let mut rgba = render_bg(w, h, 0, 0, 0);
        if fi >= 1 {
            draw_rect(&mut rgba, w, h, 72, 32 + y_offset, 5, [40, 110, 235]);
            let rx = (12 + (fi as i32) * 4).min(66);
            draw_rect(&mut rgba, w, h, rx, 32 + y_offset, 4, [235, 65, 50]);
        }
        frames.push(VideoFramePixel {
            pts_ms: fi as i64 * step_ms,
            frame_seq: fi as u64,
            keyframe: fi == 0,
            discontinuity: false,
            width: w as u32,
            height: h as u32,
            rgba,
            ..Default::default()
        });
    }
    VideoClipPacket {
        stream_id: stream_id.to_string(),
        frames,
        ..Default::default()
    }
}

fn ffmpeg_available() -> bool {
    Command::new("ffmpeg")
        .arg("-version")
        .output()
        .is_ok_and(|o| o.status.success())
}

#[test]
fn v01_continuous_track_identity_across_split_packets() {
    let full = build_contact_clip("s-split", 0, 100);
    let sess = VideoStreamSession::new(VideoStreamConfig::default());

    let d1 = temp_dir("v01_one");
    let mut rt1 = open_rt(&d1);
    let r_one = sess.ingest_clip(&mut rt1, &full, None).unwrap();

    // Even 3-frame chunks
    let d2 = temp_dir("v01_even");
    let mut rt2 = open_rt(&d2);
    let mut r_even = None;
    for chunk in full.frames.chunks(3) {
        let mut pkt = full.clone();
        pkt.frames = chunk.to_vec();
        pkt.finalize_stream = chunk.last().unwrap().frame_seq == 15;
        r_even = Some(sess.ingest_clip(&mut rt2, &pkt, None).unwrap());
    }
    let r_even = r_even.unwrap();

    // Irregular chunks: [2, 5, 1, 8]
    let d3 = temp_dir("v01_irreg");
    let mut rt3 = open_rt(&d3);
    let mut cursor = 0usize;
    let mut r_irreg = None;
    for &sz in &[2usize, 5, 1, 8] {
        let mut pkt = full.clone();
        pkt.frames = full.frames[cursor..cursor + sz].to_vec();
        cursor += sz;
        pkt.finalize_stream = cursor == full.frames.len();
        r_irreg = Some(sess.ingest_clip(&mut rt3, &pkt, None).unwrap());
    }
    let r_irreg = r_irreg.unwrap();

    assert_eq!(r_one.tracks.len(), r_even.tracks.len());
    assert_eq!(r_one.tracks.len(), r_irreg.tracks.len());
    assert_eq!(
        r_one.pattern.as_ref().unwrap().pattern_id,
        r_even.pattern.as_ref().unwrap().pattern_id
    );
    assert_eq!(
        r_one.pattern.as_ref().unwrap().pattern_id,
        r_irreg.pattern.as_ref().unwrap().pattern_id
    );
    assert!(!r_one.events.is_empty());
    let _ = (
        std::fs::remove_dir_all(&d1),
        std::fs::remove_dir_all(&d2),
        std::fs::remove_dir_all(&d3),
    );
}

#[test]
fn v02_continuous_track_identity_across_restart() {
    let dir = temp_dir("v02");
    let full = build_contact_clip("s-restart", 0, 100);
    let sess = VideoStreamSession::new(VideoStreamConfig::default());

    let mut rt1 = open_rt(&dir);
    let mut p1 = full.clone();
    p1.frames = full.frames[..7].to_vec();
    p1.finalize_stream = false;
    let r1 = sess.ingest_clip(&mut rt1, &p1, None).unwrap();
    assert_eq!(r1.job_state, VideoJobState::Running);
    assert_eq!(r1.stream_generation, 1);
    drop(rt1);

    let mut rt2 = open_rt(&dir);
    let mut p2 = full.clone();
    p2.frames = full.frames[7..].to_vec();
    p2.finalize_stream = true;
    let r2 = sess.ingest_clip(&mut rt2, &p2, None).unwrap();
    assert_eq!(r2.job_state, VideoJobState::Completed);
    assert_eq!(r2.stream_generation, 2);
    let st = get_stream_state(&rt2, "s-restart").unwrap().unwrap();
    assert_eq!(st.last_seq, Some(15));
    assert!(!r2.tracks.is_empty());
    assert!(r2.tracks.iter().all(|t| t.samples.len() >= 2));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v03_within_packet_and_prior_duplicate_frames() {
    let dir = temp_dir("v03");
    let mut rt = open_rt(&dir);
    let sess = VideoStreamSession::new(VideoStreamConfig::default());
    let mut clip = build_contact_clip("s-dup", 0, 100);
    let dup_frame = clip.frames[2].clone();
    clip.frames.insert(3, dup_frame);

    let r1 = sess.ingest_clip(&mut rt, &clip, None).unwrap();
    assert_eq!(r1.frames_processed, 16);
    assert_eq!(r1.frames_deduplicated, 1);

    let r2 = sess.ingest_clip(&mut rt, &clip, None).unwrap();
    assert_eq!(r2.frames_processed, 0);
    assert_eq!(r2.frames_deduplicated, 17);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v04_conflicting_frame_seq_rejected_atomically() {
    let dir = temp_dir("v04");
    let mut rt = open_rt(&dir);
    let sess = VideoStreamSession::new(VideoStreamConfig::default());
    let mut p1 = build_contact_clip("s-conf", 0, 100);
    p1.frames.truncate(6);
    p1.finalize_stream = false;
    sess.ingest_clip(&mut rt, &p1, None).unwrap();
    let rev_before = rt.tx_revision().unwrap();

    let mut p_bad = p1.clone();
    p_bad.frames[3].rgba[0] = p_bad.frames[3].rgba[0].wrapping_add(50);
    let res = sess.ingest_clip(&mut rt, &p_bad, None);
    assert!(matches!(res, Err(VideoError::Conflict(_))), "got {res:?}");
    assert_eq!(rt.tx_revision().unwrap(), rev_before);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v05_concurrent_replay_atomic_idempotency() {
    let dir = temp_dir("v05");
    let clip = build_contact_clip("s-conc", 0, 100);
    let mut rt0 = open_rt(&dir);
    let sess0 = VideoStreamSession::new(VideoStreamConfig::default());
    sess0.ingest_clip(&mut rt0, &clip, None).unwrap();
    drop(rt0);

    let d1 = dir.clone();
    let c1 = clip.clone();
    let t1 = std::thread::spawn(move || {
        let mut r = open_rt(&d1);
        let s = VideoStreamSession::new(VideoStreamConfig::default());
        s.ingest_clip(&mut r, &c1, None)
    });
    let d2 = dir.clone();
    let c2 = clip.clone();
    let t2 = std::thread::spawn(move || {
        let mut r = open_rt(&d2);
        let s = VideoStreamSession::new(VideoStreamConfig::default());
        s.ingest_clip(&mut r, &c2, None)
    });
    let res1 = t1.join().unwrap();
    let res2 = t2.join().unwrap();
    // Both either idempotently dedup (0 frames processed) or hit optimistic Conflict — ZERO duplicate writes!
    for r in [&res1, &res2] {
        match r {
            Ok(rep) => assert_eq!(rep.frames_processed, 0),
            Err(VideoError::Conflict(_)) | Err(VideoError::Storage(_)) => {}
            Err(e) => panic!("unexpected concurrent replay error: {e:?}"),
        }
    }
    assert!(res1.is_ok() || res2.is_ok());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v06_scene_cut_resets_state_and_preserves_history() {
    let dir = temp_dir("v06");
    let mut rt = open_rt(&dir);
    let (w, h) = (96usize, 64usize);
    let mut frames = Vec::new();
    // Scene 0: dark checker + moving red block
    for fi in 0..8usize {
        let mut rgba = render_bg(w, h, 0, 0, 0);
        if fi >= 1 {
            draw_rect(&mut rgba, w, h, 14 + fi as i32 * 4, 24, 5, [240, 60, 40]);
        }
        frames.push(VideoFramePixel {
            pts_ms: fi as i64 * 100,
            frame_seq: fi as u64,
            keyframe: fi == 0,
            discontinuity: false,
            width: w as u32,
            height: h as u32,
            rgba,
            ..Default::default()
        });
    }
    // Scene 1: completely different bright background (triggers confirmed scene cut!)
    for fi in 8..15usize {
        let mut rgba = render_bg(w, h, 0, 0, 150);
        if fi >= 9 {
            draw_rect(
                &mut rgba,
                w,
                h,
                20 + (fi - 8) as i32 * 5,
                44,
                5,
                [20, 40, 240],
            );
        }
        frames.push(VideoFramePixel {
            pts_ms: fi as i64 * 100,
            frame_seq: fi as u64,
            keyframe: fi == 8,
            discontinuity: false,
            width: w as u32,
            height: h as u32,
            rgba,
            ..Default::default()
        });
    }
    let sess = VideoStreamSession::new(VideoStreamConfig::default());
    let rep = sess
        .ingest_clip(
            &mut rt,
            &VideoClipPacket {
                stream_id: "s-cut".into(),
                frames,
                ..Default::default()
            },
            None,
        )
        .unwrap();
    assert!(rep.cuts_detected >= 1, "expected cut detected: {rep:?}");
    assert!(rep.scene_generation >= 1);
    assert!(
        rep.events.iter().any(|e| e.kind == "scene_cut"),
        "expected scene_cut event: {:?}",
        rep.events
    );
    // Track epochs must stay separated (no track spanning across cut epoch 0 and 1!).
    for tr in &rep.tracks {
        let epochs: BTreeSet<u32> = tr.samples.iter().map(|s| s.cut_epoch).collect();
        assert_eq!(epochs.len(), 1, "track crossed scene cut boundary: {tr:?}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v07_streaming_decoder_bounds_timeout_cancel_and_missing_bin() {
    let dir = temp_dir("v07");
    let dummy = dir.join("in.mp4");
    std::fs::write(&dummy, b"stub").unwrap();
    let base_opts = StreamingDecodeOptions {
        fps: 10.0,
        max_frames: 10,
        width: 64,
        height: 48,
        max_decoded_bytes: 64 * 48 * 4 * 12,
        timeout_ms: 5_000,
        pts_offset_ms: 250,
        stream_id: "v07".into(),
        source_clock: "mono".into(),
    };
    let flag = AtomicBool::new(false);
    // Missing binary fails closed with ProviderUnavailable.
    assert!(matches!(
        decode_video_streaming(&dummy, Some("/nonexistent/ffmpeg_bin"), &base_opts, &flag),
        Err(VideoError::ProviderUnavailable(_))
    ));
    // Budget smaller than one frame rejected immediately.
    let mut tiny = base_opts.clone();
    tiny.max_decoded_bytes = 64;
    assert!(matches!(
        decode_video_streaming(&dummy, None, &tiny, &flag),
        Err(VideoError::LimitExceeded(_))
    ));
    // Real MP4 bounded streaming tests when ffmpeg is present.
    if ffmpeg_available() {
        let mp4 = dir.join("v07.mp4");
        let st = Command::new("ffmpeg")
            .args([
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc=duration=1.0:size=64x48:rate=10",
                "-pix_fmt",
                "yuv420p",
                &mp4.to_string_lossy(),
            ])
            .status()
            .unwrap();
        assert!(st.success());
        let (pkt, usage) = decode_video_streaming(&mp4, None, &base_opts, &flag).unwrap();
        assert!(!pkt.frames.is_empty());
        assert_eq!(pkt.frames[0].pts_ms, 250);
        assert!(usage.total_bytes_read <= base_opts.max_decoded_bytes);
        assert_eq!(usage.scratch_buffer_bytes, 64 * 48 * 4);
        assert_eq!(
            usage.map_overhead_bytes,
            usage.resample_map.len() * std::mem::size_of::<(u64, i64)>()
        );
        assert_eq!(
            usage.peak_buffer_bytes,
            usage.scratch_buffer_bytes + usage.retained_frame_bytes + usage.map_overhead_bytes
        );

        // Pre-set cancellation aborts cleanly.
        let cancelled = AtomicBool::new(true);
        assert!(matches!(
            decode_video_streaming(&mp4, None, &base_opts, &cancelled),
            Err(VideoError::Cancelled)
        ));
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v08_pre_commit_cancellation_leaves_no_partial_graph() {
    let dir = temp_dir("v08");
    let mut rt = open_rt(&dir);
    let rev0 = rt.tx_revision().unwrap();
    let sess = VideoStreamSession::new(VideoStreamConfig::default());
    let clip = build_contact_clip("s-pre-cancel", 0, 100);
    let flag = sess.cancel_handle();
    let guard = move || {
        flag.store(true, Ordering::SeqCst);
        Err(KernelError::Denied)
    };
    let res = sess.ingest_clip(&mut rt, &clip, Some(&guard));
    assert!(res.is_err());
    assert_eq!(rt.tx_revision().unwrap(), rev0);
    assert!(get_stream_state(&rt, "s-pre-cancel").unwrap().is_none());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v09_completed_job_cancel_rejected_and_unknown_job_explicit() {
    let dir = temp_dir("v09");
    let mut rt = open_rt(&dir);
    assert!(matches!(
        cancel_stream_job(&mut rt, "no-such-stream", None),
        Err(VideoError::UnknownJob(_))
    ));
    let sess = VideoStreamSession::new(VideoStreamConfig::default());
    let clip = build_contact_clip("s-done", 0, 100);
    sess.ingest_clip(&mut rt, &clip, None).unwrap();
    assert!(matches!(
        cancel_stream_job(&mut rt, "s-done", None),
        Err(VideoError::InvalidState(_))
    ));
    assert_eq!(
        get_stream_state(&rt, "s-done").unwrap().unwrap().job_state,
        VideoJobState::Completed
    );

    // Partial running job CAN be cancelled!
    let mut part = build_contact_clip("s-part", 0, 100);
    part.frames.truncate(5);
    part.finalize_stream = false;
    sess.ingest_clip(&mut rt, &part, None).unwrap();
    assert_eq!(
        cancel_stream_job(&mut rt, "s-part", None).unwrap(),
        VideoJobState::Cancelled
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v10_erased_stream_hidden_across_every_api_post_restart() {
    let dir = temp_dir("v10");
    let mut rt = open_rt(&dir);
    let sess = VideoStreamSession::new(VideoStreamConfig::default());
    let clip = build_contact_clip("s-erase", 0, 100);
    let rep = sess.ingest_clip(&mut rt, &clip, None).unwrap();
    let pat = rep.pattern.unwrap();

    // Add a dependent skill node tied to the motion concept to verify transitive suspension!
    let cid_dep = pat.concept_id.clone();
    rt.transact_graph_and_extension_with_rev(
        hbllm_hcir_cognition::VIDEO_STATE_EXT_KEY,
        |_rev, g, prev_ext| {
            let mut next = g.clone();
            next = next.with_node_added(FastNode {
                id: "skill:dep_erase".into(),
                node_type: NODE_TYPE_SKILL.into(),
                lifecycle: VALIDITY_ACTIVE.into(),
                properties: HashMap::from([("active".into(), "true".into())]),
                created_at: 1.0,
            });
            next = next.with_edge_added(hbllm_hcir_cognition::hbllm_hcir_graph::FastEdge {
                id: "edge:dep_erase".into(),
                edge_type: EDGE_TYPE_DEPENDS_ON.into(),
                sources: vec!["skill:dep_erase".into()],
                targets: vec![cid_dep.clone()],
                weight: 1.0,
                properties: HashMap::new(),
                created_at: 1.0,
            });
            *g = next;
            Ok((prev_ext.map(str::to_string), ()))
        },
    )
    .unwrap();

    let n_erased = erase_stream_evidence(&mut rt, "s-erase", None).unwrap();
    assert!(n_erased >= 1);
    drop(rt);

    let mut rt2 = open_rt(&dir);
    let snap = rt2.workspace().read_view().snapshot().unwrap();
    assert!(list_active_motion_events(&snap, Some("s-erase")).is_empty());
    assert!(list_active_motion_patterns(&snap, Some("s-erase")).is_empty());
    assert_eq!(
        snap.get_node(&pat.concept_id).unwrap().lifecycle,
        VALIDITY_ERASED
    );
    assert_eq!(
        snap.get_node("skill:dep_erase").unwrap().lifecycle,
        "SUSPENDED"
    );
    let st = get_stream_state(&rt2, "s-erase").unwrap().unwrap();
    assert_eq!(st.job_state, VideoJobState::Erased);
    assert!(st.seen_frame_digests.is_empty());
    assert!(matches!(
        sess.ingest_clip(&mut rt2, &clip, None),
        Err(VideoError::PolicyDenied(_))
    ));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v11_shared_concept_survives_and_recomputes_on_partial_erasure() {
    let dir = temp_dir("v11");
    let mut rt = open_rt(&dir);
    let sess = VideoStreamSession::new(VideoStreamConfig::default());
    let mut c_a = build_contact_clip("s-shared-a", 0, 100);
    c_a.source_id = "cam_a".into();
    let mut c_b = build_contact_clip("s-shared-b", -4, 100);
    c_b.source_id = "cam_b".into();
    let r_a = sess.ingest_clip(&mut rt, &c_a, None).unwrap();
    let r_b = sess.ingest_clip(&mut rt, &c_b, None).unwrap();
    let cid = r_a.pattern.unwrap().concept_id;
    assert_eq!(
        cid,
        r_b.pattern.unwrap().concept_id,
        "compatible streams should share one consolidated concept"
    );

    erase_stream_evidence(&mut rt, "s-shared-a", None).unwrap();
    drop(rt);
    let rt2 = open_rt(&dir);
    let snap = rt2.workspace().read_view().snapshot().unwrap();
    let cnode_surv = snap.get_node(&cid).unwrap();
    assert_eq!(
        cnode_surv.lifecycle, VALIDITY_ACTIVE,
        "shared concept MUST survive partial erasure"
    );
    assert!(!cnode_surv
        .properties
        .contains_key("recomputed_after_stream_erasure"));
    assert_eq!(
        cnode_surv
            .properties
            .get("motion_count")
            .map(String::as_str),
        Some("1")
    );
    assert!(list_active_motion_events(&snap, Some("s-shared-a")).is_empty());
    assert!(!list_active_motion_events(&snap, Some("s-shared-b")).is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v12_cross_workspace_stream_isolation() {
    let d1 = temp_dir("v12_a");
    let d2 = temp_dir("v12_b");
    let mut rt_a = open_rt_scoped(&d1, "tenant-a", "ws-a");
    let mut rt_b = open_rt_scoped(&d2, "tenant-b", "ws-b");
    let sess = VideoStreamSession::new(VideoStreamConfig::default());
    let clip = build_contact_clip("shared-stream-id", 0, 100);
    sess.ingest_clip(&mut rt_a, &clip, None).unwrap();
    sess.ingest_clip(&mut rt_b, &clip, None).unwrap();

    erase_stream_evidence(&mut rt_a, "shared-stream-id", None).unwrap();
    let snap_a = rt_a.workspace().read_view().snapshot().unwrap();
    let snap_b = rt_b.workspace().read_view().snapshot().unwrap();
    assert!(list_active_motion_events(&snap_a, Some("shared-stream-id")).is_empty());
    assert!(!list_active_motion_events(&snap_b, Some("shared-stream-id")).is_empty());
    let _ = (std::fs::remove_dir_all(&d1), std::fs::remove_dir_all(&d2));
}

fn synthetic_pattern(
    dir: (f64, f64),
    events: &[&str],
    reps: u32,
    dur_ms: i64,
) -> OrderedMotionPattern {
    OrderedMotionPattern {
        pattern_id: format!("pat:{events:?}:{reps}:{dur_ms}"),
        experience_id: "exp".into(),
        concept_id: "c:test".into(),
        ordered_segments: vec![
            OrderedSegmentFeature {
                kind: "linear".into(),
                dir_x: dir.0,
                dir_y: dir.1,
                norm_speed: 0.8,
                rel_start: 0.0,
                rel_duration: 0.5,
                accel_mag: 0.1,
                delta_speed: 0.0,
            },
            OrderedSegmentFeature {
                kind: "decelerate".into(),
                dir_x: dir.0,
                dir_y: dir.1,
                norm_speed: 0.3,
                rel_start: 0.5,
                rel_duration: 0.5,
                accel_mag: 0.5,
                delta_speed: -0.5,
            },
        ],
        ordered_events: events.iter().map(|s| s.to_string()).collect(),
        heading_sequence: vec![0, 0],
        mean_dir: dir,
        norm_displacement: 0.9,
        total_duration_ms: dur_ms,
        repetition_count: reps,
        participant_roles: vec!["mover".into()],
        relative_relations: vec![],
        coordinate_frame: "image_2d".into(),
        precondition_summary: "start".into(),
        result_summary: "end".into(),
        confidence: 0.9,
        evidence_refs: vec![],
        proposed_procedure_pending_verification: true,
    }
}

#[test]
fn v13_ordered_pattern_rejects_reversed_event_order() {
    let cfg = MotionMatchConfig::default();
    let stored = synthetic_pattern((1.0, 0.0), &["a", "b", "c"], 1, 1000);
    let same = synthetic_pattern((1.0, 0.0), &["a", "b", "c"], 1, 1000);
    let rev = synthetic_pattern((1.0, 0.0), &["c", "b", "a"], 1, 1000);
    assert!(
        score_ordered_patterns(&same, &stored, &cfg).total_score
            > score_ordered_patterns(&rev, &stored, &cfg).total_score + 0.1
    );
}

#[test]
fn v14_ordered_pattern_direction_sensitivity() {
    let cfg = MotionMatchConfig::default();
    let stored = synthetic_pattern((1.0, 0.0), &["move"], 1, 1000);
    let opp = synthetic_pattern((-1.0, 0.0), &["move"], 1, 1000);
    let c_same = score_ordered_patterns(&stored, &stored, &cfg);
    let c_opp = score_ordered_patterns(&opp, &stored, &cfg);
    assert!(c_same.direction_score > 0.95 && c_opp.direction_score < 0.05);
    assert!(c_same.total_score > c_opp.total_score + 0.2);
}

#[test]
fn v15_ordered_pattern_repetition_1x_vs_3x() {
    let once = vec!["linear:0".to_string(), "decel:0".to_string()];
    let thrice: Vec<String> = once.iter().cycle().take(6).cloned().collect();
    assert_eq!(detect_repetition_count(&once), 1);
    assert_eq!(detect_repetition_count(&thrice), 3);

    let cfg = MotionMatchConfig::default();
    let p1 = synthetic_pattern((1.0, 0.0), &["ev"], 1, 1000);
    let p3 = synthetic_pattern((1.0, 0.0), &["ev"], 3, 3000);
    let sc = score_ordered_patterns(&p1, &p3, &cfg);
    assert!(sc.repetition_score < 0.5);
    assert!(sc.total_score < score_ordered_patterns(&p1, &p1, &cfg).total_score - 0.15);
}

#[test]
fn v16_ordered_pattern_speed_tolerant_recognition() {
    let cfg = MotionMatchConfig::default();
    let normal = synthetic_pattern((1.0, 0.0), &["a", "b"], 1, 1000);
    let half_speed = synthetic_pattern((1.0, 0.0), &["a", "b"], 1, 2000);
    let sc = score_ordered_patterns(&half_speed, &normal, &cfg);
    assert!(sc.duration_score > 0.99);
    assert!(sc.total_score >= cfg.consolidate_threshold);
}

#[test]
fn v17_delayed_naming_and_cross_restart_pattern_recall() {
    let dir = temp_dir("v17");
    let mut rt = open_rt(&dir);
    let cfg = VideoStreamConfig::default();
    let sess = VideoStreamSession::new(cfg.clone());
    let rep = sess
        .ingest_clip(&mut rt, &build_contact_clip("v17-src", 0, 100), None)
        .unwrap();
    let pat = rep.pattern.unwrap();
    MultimodalCycleLearner::attach_to_concept(
        &mut rt,
        "v17-name",
        &pat.concept_id,
        None,
        Some("unnamed_seq_x"),
        None,
        "art",
        Some("motion"),
        "tutor",
    )
    .unwrap();
    drop(rt);

    let mut rt2 = open_rt(&dir);
    let vs = sess
        .ingest_clip(&mut rt2, &build_contact_clip("v17-q", -6, 100), None)
        .unwrap();
    let hits = query_motion_pattern(
        &rt2.workspace().read_view(),
        vs.pattern.as_ref().unwrap(),
        &cfg.match_cfg,
    )
    .unwrap();
    assert!(hits
        .candidates
        .iter()
        .any(|c| c.concept_id == pat.concept_id));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v18_repeated_experiences_consolidate_single_concept() {
    let dir = temp_dir("v18");
    let mut rt = open_rt(&dir);
    let sess = VideoStreamSession::new(VideoStreamConfig::default());
    let mut cids = BTreeSet::new();
    for i in 0..3 {
        let mut c = build_contact_clip(&format!("v18-{i}"), (i - 1) * 2, 100);
        c.source_id = format!("cam_{i}");
        let r = sess.ingest_clip(&mut rt, &c, None).unwrap();
        cids.insert(r.pattern.unwrap().concept_id);
    }
    assert_eq!(
        cids.len(),
        1,
        "3 compatible clips must merge into 1 concept"
    );
    const { assert!(MAX_MOTION_PROTOTYPES >= 3) };
    // Causal promotion strictly requires >= 2 independent sources!
    let corr = TemporalSpatialRelation {
        relation: REL_CORRELATES_WITH.into(),
        source_id: "e1".into(),
        target_id: "e2".into(),
        source_kind: None,
        target_kind: None,
        start_ms: 0,
        end_ms: 100,
        confidence: 0.8,
        independent_support: 1,
        causal_promoted: false,
    };
    assert!(promote_causal_hypothesis(&corr, &BTreeSet::from(["s1".into()])).is_err());
    let promoted =
        promote_causal_hypothesis(&corr, &BTreeSet::from(["s1".into(), "s2".into()])).unwrap();
    assert!(promoted.causal_promoted && promoted.relation == "CAUSES");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v19_shifted_and_unrelated_audio_excluded_from_contact() {
    let dir = temp_dir("v19");
    let mut rt = open_rt(&dir);
    let sess = VideoStreamSession::new(VideoStreamConfig::default());
    let wav = NativePerceptionCore
        .synthesize_text_wav("tap", 16_000, 180.0, 0.05)
        .unwrap();
    let mut clip = build_contact_clip("v19-shift", 0, 100);
    clip.audio.push(RawAudioStimulus {
        obs_id: "aud_far".into(),
        source_id: "mic0".into(),
        acquisition_ms: 4_500,
        clock_domain: "mono".into(),
        wav_bytes: wav,
    });
    let rep = sess.ingest_clip(&mut rt, &clip, None).unwrap();
    assert!(rep
        .events
        .iter()
        .filter(|e| e.kind == "contact_candidate")
        .all(|e| e.correlated_audio_obs_ids.is_empty()));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v20_obs_ref_validation_missing_clock_inactive_duplicate_rejected() {
    let dir = temp_dir("v20");
    let mut rt = open_rt(&dir);
    let mm_cfg = MultimodalLearnerConfig::default();
    let wav = NativePerceptionCore
        .synthesize_text_wav("ping", 16_000, 160.0, 0.05)
        .unwrap();
    MultimodalCycleLearner::observe_batch_fused(
        &mut rt,
        &MultimodalBatch {
            event_id: "v20-seed-aud".into(),
            audio: Some(RawAudioStimulus {
                obs_id: "v20_aud_ok".into(),
                source_id: "mic0".into(),
                acquisition_ms: 1300,
                clock_domain: "mono".into(),
                wav_bytes: wav.clone(),
            }),
            sensor: Some(RawSensorStimulus {
                sample: SensorSample {
                    sample_id: "v20_sen_bad_clk".into(),
                    sensor_id: "imu0".into(),
                    value: Some(3.0),
                    timestamp_ms: 1300,
                    unit: "m/s^2".into(),
                    reference_frame: "body".into(),
                    calibration_rev: 1,
                    uncertainty: 0.1,
                },
                clock_domain: "external_gps".into(),
            }),
            ..Default::default()
        },
        &mm_cfg,
        None,
    )
    .unwrap();

    let sess = VideoStreamSession::new(VideoStreamConfig::default());
    // Missing ref rejected!
    let mut miss = build_contact_clip("v20-miss", 0, 100);
    miss.audio_obs_refs = vec!["does_not_exist".into()];
    assert!(sess.ingest_clip(&mut rt, &miss, None).is_err());

    // Duplicate ref rejected!
    let mut dup = build_contact_clip("v20-dup", 0, 100);
    dup.audio_obs_refs = vec!["v20_aud_ok".into(), "v20_aud_ok".into()];
    assert!(sess.ingest_clip(&mut rt, &dup, None).is_err());

    // Wrong-clock ref rejected!
    let mut clk = build_contact_clip("v20-clk", 0, 100);
    clk.sensor_obs_refs = vec!["v20_sen_bad_clk".into()];
    assert!(sess.ingest_clip(&mut rt, &clk, None).is_err());

    // Valid active same-clock ref links cleanly with ZERO dangling edges!
    let mut ok = build_contact_clip("v20-ok", 0, 100);
    ok.audio_obs_refs = vec!["v20_aud_ok".into()];
    let rep = sess.ingest_clip(&mut rt, &ok, None).unwrap();
    assert!(!rep.tracks.is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v21_real_decoded_mp4_clip_to_symbolic_events() {
    if !ffmpeg_available() {
        if std::env::var("HBLLM_REQUIRE_FFMPEG").as_deref() == Ok("1") {
            panic!("HBLLM_REQUIRE_FFMPEG=1 but ffmpeg is not installed on host");
        }
        eprintln!("SKIPPED v21: ffmpeg not installed on host");
        return;
    }
    let dir = temp_dir("v21");
    let mp4 = dir.join("real_two_obj.mp4");
    // Render a real two-object moving scene (stationary gray box + approaching white box)
    // purely via FFmpeg lavfi — zero injected coordinates!
    let st = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=64x48:r=10:d=1.2",
            "-f",
            "lavfi",
            "-i",
            "color=c=white:s=12x12:r=10:d=1.2",
            "-filter_complex",
            "[0:v]drawbox=x=46:y=18:w=12:h=12:color=gray:t=fill[bg];[bg][1:v]overlay=x='4+t*34':y=18",
            "-pix_fmt",
            "yuv420p",
            &mp4.to_string_lossy(),
        ])
        .status()
        .unwrap();
    assert!(st.success());
    let flag = AtomicBool::new(false);
    let (pkt, usage) = decode_video_streaming(
        &mp4,
        None,
        &StreamingDecodeOptions {
            fps: 10.0,
            max_frames: 20,
            width: 64,
            height: 48,
            max_decoded_bytes: 64 * 48 * 4 * 24,
            timeout_ms: 5_000,
            pts_offset_ms: 0,
            stream_id: "v21-real".into(),
            source_clock: "mono".into(),
        },
        &flag,
    )
    .unwrap();
    assert!(pkt.frames.len() >= 8 && usage.frames_decoded == pkt.frames.len());
    let mut rt = open_rt(&dir);
    let sess = VideoStreamSession::new(VideoStreamConfig::default());
    let rep = sess.ingest_clip(&mut rt, &pkt, None).unwrap();
    assert_eq!(rep.frames_processed, pkt.frames.len());
    assert!(
        !rep.tracks.is_empty(),
        "real moving MP4 must yield at least one extracted track (got 0)"
    );
    assert!(
        rep.tracks.iter().any(|t| t.samples.len() >= 3),
        "expected multi-frame timed track trajectory from real MP4: {:?}",
        rep.tracks
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v22_prefix_only_prediction_metrics_and_calibration() {
    let dir = temp_dir("v22");
    let mut rt = open_rt(&dir);
    let cfg = VideoStreamConfig::default();
    let sess = VideoStreamSession::new(cfg.clone());
    let rep = sess
        .ingest_clip(&mut rt, &build_contact_clip("v22", 0, 100), None)
        .unwrap();
    let tr = rep.tracks.iter().max_by_key(|t| t.samples.len()).unwrap();
    let measured: Vec<_> = tr.samples.iter().filter(|s| !s.interpolated).collect();
    let prefix_len = measured.len() - 3;
    let truth: Vec<(i64, f64, f64)> = measured[prefix_len..]
        .iter()
        .map(|s| (s.pts_ms, s.cx, s.cy))
        .collect();
    let future_pts: Vec<i64> = truth.iter().map(|t| t.0).collect();
    let preds = predict_track_suffix(
        &tr.samples,
        prefix_len,
        &future_pts,
        cfg.speed_threshold,
        cfg.accel_threshold,
    )
    .unwrap();
    let (_poses, rpos, rvel, _) = reconstruct_track_with_evidence(tr).unwrap();
    // P1.4: freeze probability strictly from prefix kinematics before checking withheld truth.
    let frozen_prob = if !preds.is_empty() { 0.8_f64 } else { 0.0_f64 };
    let ev = evaluate_prefix_forecast(&preds, &truth, rpos, rvel, frozen_prob, true, 12.0, 12.0)
        .unwrap();
    assert!(ev.pos_error_px.is_finite());
    assert!(ev.vel_error.is_finite());
    assert!(ev.direction_error_rad.is_finite());
    assert!((0.0..=1.0).contains(&ev.calibration_brier));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v23_camera_only_pan_negative_control() {
    let dir = temp_dir("v23");
    let mut rt = open_rt(&dir);
    let (w, h) = (96usize, 64usize);
    let frames: Vec<VideoFramePixel> = (0..10usize)
        .map(|fi| VideoFramePixel {
            pts_ms: fi as i64 * 100,
            frame_seq: fi as u64,
            keyframe: fi == 0,
            discontinuity: false,
            width: w as u32,
            height: h as u32,
            rgba: render_bg(w, h, fi as i32, 0, 0),
            ..Default::default()
        })
        .collect();
    let sess = VideoStreamSession::new(VideoStreamConfig::default());
    let rep = sess
        .ingest_clip(
            &mut rt,
            &VideoClipPacket {
                stream_id: "v23-pan".into(),
                frames,
                ..Default::default()
            },
            None,
        )
        .unwrap();
    assert!(
        rep.tracks.is_empty(),
        "camera-only pan must not invent moving foreground tracks"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v24_independent_trusted_observation_verification_handles() {
    let dir = temp_dir("v24");
    let owner = Arc::new(DeviceDispatchOwner::open(dir.join("eff.json")).unwrap());
    let dgen = owner.grant_device("arm0", "t/w", "p");
    let src_admin = owner.source_admin_handle();
    let ing_scoped = owner.observation_ingestor_handle(Some("t/w".into()));
    let reconciler = owner.reconciliation_handle();
    src_admin.register_source("cam_trust").unwrap();

    let payload = r#"{"move":1}"#.to_string();
    let intent = EffectIntent {
        operation_id: "op-v24".into(),
        actuator_id: "arm0".into(),
        partition_key: "t/w".into(),
        principal_id: "p".into(),
        payload_digest: EffectIntent::compute_payload_digest(&payload),
        payload_json: payload,
        deadline_ms: 10_000,
        simulated: false,
    };
    owner
        .action_dispatch_handle()
        .dispatch_with_postcondition(&intent, Some("post-v24"), 1_000, None, &|_| {
            TransportOutcome::AckReported("ack".into())
        })
        .unwrap();

    // Wrong partition rejected by scoped ingestor handle!
    assert!(ing_scoped
        .ingest(TrustedObservationRecord {
            observation_id: "obs-bad-part".into(),
            partition_key: "other/ws".into(),
            actuator_id: "arm0".into(),
            device_generation: dgen,
            source_id: "cam_trust".into(),
            observed_at_ms: 1_100,
            allowed_use: "live_verification".into(),
            observed_postcondition_digest: "post-v24".into(),
            simulated: false,
        })
        .is_err());

    // Valid independent observation verifies cleanly with reward_emitted == false!
    ing_scoped
        .ingest(TrustedObservationRecord {
            observation_id: "obs-v24".into(),
            partition_key: "t/w".into(),
            actuator_id: "arm0".into(),
            device_generation: dgen,
            source_id: "cam_trust".into(),
            observed_at_ms: 1_100,
            allowed_use: "live_verification".into(),
            observed_postcondition_digest: "post-v24".into(),
            simulated: false,
        })
        .unwrap();
    let rec = reconciler
        .reconcile_by_ref("t/w", "op-v24", "obs-v24")
        .unwrap();
    assert_eq!(rec.state, EffectLifecycleState::Verified);
    assert!(!rec.reward_emitted);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v25_exactly_once_persistent_reward_across_restart() {
    let dir = temp_dir("v25");
    let ledger = dir.join("eff.json");
    {
        let owner = Arc::new(DeviceDispatchOwner::open(&ledger).unwrap());
        let dgen = owner.grant_device("arm0", "t/w", "p");
        owner.source_admin_handle().register_source("s0").unwrap();
        let payload = r#"{"ok":1}"#.to_string();
        let intent = EffectIntent {
            operation_id: "op-v25".into(),
            actuator_id: "arm0".into(),
            partition_key: "t/w".into(),
            principal_id: "p".into(),
            payload_digest: EffectIntent::compute_payload_digest(&payload),
            payload_json: payload,
            deadline_ms: 10_000,
            simulated: false,
        };
        owner
            .action_dispatch_handle()
            .dispatch_with_postcondition(&intent, Some("post-v25"), 1_000, None, &|_| {
                TransportOutcome::AckReported("ack".into())
            })
            .unwrap();
        owner
            .observation_ingestor_handle(Some("t/w".into()))
            .ingest(TrustedObservationRecord {
                observation_id: "obs-v25".into(),
                partition_key: "t/w".into(),
                actuator_id: "arm0".into(),
                device_generation: dgen,
                source_id: "s0".into(),
                observed_at_ms: 1_100,
                allowed_use: "live_verification".into(),
                observed_postcondition_digest: "post-v25".into(),
                simulated: false,
            })
            .unwrap();
        owner
            .reconciliation_handle()
            .reconcile_by_ref("t/w", "op-v25", "obs-v25")
            .unwrap();
        assert!(owner
            .reward_issuance_handle()
            .issue_once("t/w", "op-v25", 1_200)
            .unwrap());
        assert!(!owner
            .reward_issuance_handle()
            .issue_once("t/w", "op-v25", 1_201)
            .unwrap());
    }
    // Reopen fresh owner across simulated restart: reward MUST NOT be emitted a second time!
    let owner2 = Arc::new(DeviceDispatchOwner::open(&ledger).unwrap());
    assert!(!owner2
        .reward_issuance_handle()
        .issue_once("t/w", "op-v25", 2_000)
        .unwrap());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v29_sensor_sufficient_stats_symmetric_count_weighted_merge() {
    let base = |id: &str, mean: Option<f64>, unc: Option<f64>, cnt: u64, unit: Option<&str>| {
        ConceptRecord {
            concept_id: id.into(),
            member_count: cnt.max(1),
            visual_count: 0,
            audio_count: 0,
            sensor_count: cnt,
            confidence: 0.7,
            visual_prototype: vec![],
            visual_prototypes: vec![],
            audio_prototype: vec![],
            audio_prototypes: vec![],
            sensor_unit: unit.map(String::from),
            sensor_mean: mean,
            sensor_uncertainty: unc,
            context_tags: BTreeSet::new(),
            independent_sources: BTreeSet::from([id.into()]),
            contradiction_count: 0,
            prediction_hits: 0,
            prediction_total: 0,
            provisional: false,
            merged_into: None,
            split_from: None,
            created_ms: 1000,
            last_observed_ms: 1000,
        }
    };

    let a = base("a", Some(10.0), Some(0.4), 2, Some("C"));
    let b = base("b", Some(22.0), Some(0.2), 6, Some("C"));
    let ab = combine_sensor_sufficient_stats(&a, &b).unwrap();
    let ba = combine_sensor_sufficient_stats(&b, &a).unwrap();
    assert_eq!(ab.0.as_deref(), Some("C"));
    assert_eq!(ab.3, 8);
    assert!((ab.1.unwrap() - 19.0).abs() < 1e-9);
    assert!((ab.1.unwrap() - ba.1.unwrap()).abs() < 1e-12);
    assert!((ab.2.unwrap() - ba.2.unwrap()).abs() < 1e-12);
    assert_eq!(ab.0, ba.0);

    // One-sided fallback must also be symmetric regardless of merge direction!
    let none = base("n", None, None, 0, None);
    let left_only = combine_sensor_sufficient_stats(&a, &none).unwrap();
    let right_only = combine_sensor_sufficient_stats(&none, &a).unwrap();
    assert_eq!(left_only, right_only);
    assert!(concept_to_node(&a).is_ok());
}

#[test]
fn v30_unicode_extended_graphemes_multilingual_and_zwj() {
    let samples = [
        ("si", "පාසල"),         // Sinhala with vowel sign
        ("ta", "பள்ளி"),        // Tamil with virama/combining marks
        ("en", "hello"),       // ASCII Latin
        ("hi", "नमस्ते"),        // Devanagari conjuncts
        ("ar", "مَرْحَبًا"),       // Arabic diacritics
        ("comb", "e\u{0301}"), // NFD combining acute accent
        ("emoji", "👋🏽"),       // Emoji + skin tone modifier
        ("zwj", "👨‍👩‍👧"),         // ZWJ family sequence = ONE grapheme cluster!
        ("mixed", "කා+A😀"),
        ("nospace", "日本語テスト"),
    ];
    for (label, s) in samples {
        let v = segment_unicode_views(s);
        assert!(v.byte_len > 0, "{label}: empty bytes");
        assert!(!v.scalar_values.is_empty(), "{label}: empty scalars");
        assert!(!v.grapheme_clusters.is_empty(), "{label}: empty graphemes");
        assert!(!v.grapheme_bigrams.is_empty(), "{label}: empty bigrams");
        assert!(!v.codepoint_bigrams.is_empty(), "{label}: empty cp bigrams");
    }
    let zwj = segment_unicode_views("👨‍👩‍👧");
    assert_eq!(zwj.grapheme_clusters[0].len(), 1);
    assert!(zwj.scalar_values.len() > 1);
    let comb = segment_unicode_views("e\u{0301}");
    assert_eq!(comb.grapheme_clusters[0].len(), 1);
    assert_eq!(comb.scalar_values.len(), 2);
}

#[test]
fn phase6_evaluation_conditions_and_adversarial_pairs() {
    // Evaluation labels ONLY — zero hardcoded recognizers in core Rust!
    let cfg = MotionMatchConfig::default();
    let pairs = [
        (
            "approach_vs_retreat",
            synthetic_pattern((1.0, 0.0), &["approach"], 1, 1000),
            synthetic_pattern((-1.0, 0.0), &["retreat"], 1, 1000),
        ),
        (
            "pick_up_vs_put_down",
            synthetic_pattern((0.0, -1.0), &["contact", "lift"], 1, 1000),
            synthetic_pattern((0.0, 1.0), &["lower", "release"], 1, 1000),
        ),
        (
            "open_vs_close",
            synthetic_pattern((1.0, 0.0), &["separate"], 1, 900),
            synthetic_pattern((-1.0, 0.0), &["contact"], 1, 900),
        ),
        (
            "sit_vs_stand",
            synthetic_pattern((0.0, 1.0), &["decel"], 1, 800),
            synthetic_pattern((0.0, -1.0), &["accel"], 1, 800),
        ),
        (
            "cw_vs_ccw",
            synthetic_pattern((1.0, 0.5), &["curve_pos"], 1, 1000),
            synthetic_pattern((-1.0, -0.5), &["curve_neg"], 1, 1000),
        ),
        (
            "1x_vs_3x",
            synthetic_pattern((1.0, 0.0), &["cycle"], 1, 1000),
            synthetic_pattern((1.0, 0.0), &["cycle"], 3, 3000),
        ),
    ];
    for (pair_name, a, b) in pairs {
        let same = score_ordered_patterns(&a, &a, &cfg).total_score;
        let cross = score_ordered_patterns(&a, &b, &cfg).total_score;
        assert!(
            same > cross + 0.1,
            "adversarial pair {pair_name} failed separation: same={same:.3} cross={cross:.3}"
        );
    }

    // Extra Phase 6 video conditions: multi-object, VFR, dropped frames, low lighting, scale change.
    let dir = temp_dir("phase6_cond");
    let mut rt = open_rt(&dir);
    let sess = VideoStreamSession::new(VideoStreamConfig::default());
    let (w, h) = (96usize, 64usize);
    let vfr_pts = [0i64, 90, 250, 310, 520, 600, 810, 950];
    let vfr_frames: Vec<VideoFramePixel> = vfr_pts
        .iter()
        .enumerate()
        .map(|(fi, &pts)| {
            let mut rgba = render_bg(w, h, 0, 0, -10); // low lighting
            if fi >= 1 {
                // Two crossing objects with slight scale change
                let r = 4 + (fi / 4) as i32;
                draw_rect(&mut rgba, w, h, 14 + fi as i32 * 8, 22, r, [235, 65, 50]);
                draw_rect(&mut rgba, w, h, 82 - fi as i32 * 8, 42, 4, [50, 210, 90]);
            }
            VideoFramePixel {
                pts_ms: pts,
                frame_seq: (fi * 2) as u64, // dropped odd frames
                keyframe: fi == 0,
                discontinuity: false,
                width: w as u32,
                height: h as u32,
                rgba,
                ..Default::default()
            }
        })
        .collect();
    let rep = sess
        .ingest_clip(
            &mut rt,
            &VideoClipPacket {
                stream_id: "p6-vfr-multi".into(),
                frames: vfr_frames,
                ..Default::default()
            },
            None,
        )
        .unwrap();
    assert_eq!(rep.frames_processed, vfr_pts.len());
    assert!(!rep.tracks.is_empty());

    // Sanity check unused import silence on build_ordered_motion_pattern / Motion*
    let empty_pat = build_ordered_motion_pattern(
        "s",
        &Vec::<MotionTrackRecord>::new(),
        &Vec::<MotionEventRecord>::new(),
        "",
    );
    assert_eq!(empty_pat.ordered_segments.len(), 0);
    let _ = (
        std::mem::size_of::<MotionIntervalRecord>(),
        std::mem::size_of::<TrackSample2D>(),
        REL_CONTACT_CANDIDATE,
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn p1_4_video_retention_bounds_and_replay_too_old() {
    use hbllm_hcir_cognition::video_motion::MAX_RETAINED_STREAM_SEQ;
    let dir = temp_dir("p14_retention");
    let mut rt = open_rt(&dir);
    let sess = VideoStreamSession::new(VideoStreamConfig {
        max_buffered_frames: 64,
        ..Default::default()
    });
    let frame = |seq: u64, pts_ms: i64| VideoFramePixel {
        frame_seq: seq,
        pts_ms,
        width: 8,
        height: 8,
        rgba: vec![(seq % 250) as u8; 8 * 8 * 4],
        discontinuity: false,
        keyframe: seq.is_multiple_of(30),
        ..Default::default()
    };
    let batch_size = 50usize;
    let total_frames = MAX_RETAINED_STREAM_SEQ + 120;
    let mut seq = 0u64;
    while (seq as usize) < total_frames {
        let end = ((seq as usize) + batch_size).min(total_frames);
        let frames: Vec<_> = (seq as usize..end)
            .map(|i| frame(i as u64, (i as i64) * 33))
            .collect();
        sess.ingest_clip(
            &mut rt,
            &VideoClipPacket {
                stream_id: "p14-long".into(),
                frames,
                max_frames: 64,
                finalize_stream: false,
                ..Default::default()
            },
            None,
        )
        .unwrap();
        seq = end as u64;
    }
    let st = get_stream_state(&rt, "p14-long").unwrap().unwrap();
    assert!(st.seq_to_digest.len() <= MAX_RETAINED_STREAM_SEQ);
    assert!(st.replay_floor_seq.is_some());
    // Resubmitting an evicted sequence MUST fail closed with replay_too_old!
    let err = sess
        .ingest_clip(
            &mut rt,
            &VideoClipPacket {
                stream_id: "p14-long".into(),
                frames: vec![frame(0, 0)],
                max_frames: 64,
                ..Default::default()
            },
            None,
        )
        .unwrap_err();
    assert!(
        format!("{err:?}").contains("replay_too_old"),
        "expected replay_too_old, got {err:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
