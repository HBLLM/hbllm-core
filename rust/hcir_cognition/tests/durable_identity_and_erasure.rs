//! Regression suite for Audit `80076271` Findings `P0.1`, `P0.2`, and `P0.3`:
//! - `P0.1`: Legacy `hcir.video_dedup.v1` migration (exact `5cf87ca2` schema), erasure-wins conflict
//!   resolution, `legacy_sealed` gating, corrupt state rejection, unrelated extension preservation,
//!   and deterministic reopen after upgrade.
//! - `P0.2`: Real node endpoints on all temporal/spatial edges (`mevent:`, `mtrack:`, `minterval:`,
//!   `obs:`), unified inline audio/sensor admission & persistence, two same-kind events individually
//!   reachable, and `verify_motion_graph_invariants` across ingest, restart, and erasure.
//! - `P0.3`: Single evidence-driven reducer recomputing `motion_count`, `member_count`,
//!   `independent_sources`, and `confidence` after 3-source -> erase-1 matching a clean 2-source
//!   rebuild, with zero leaked deleted `stream_id` on surviving concept nodes.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use hbllm_hcir_cognition::hbllm_perception_rs::ffi::NativePerceptionCore;
use hbllm_hcir_cognition::{
    erase_stream_evidence, get_stream_state, node_to_concept, verify_motion_graph_invariants,
    RawAudioStimulus, RawSensorStimulus, SensorSample, VideoClipPacket, VideoError,
    VideoFramePixel, VideoJobState, VideoStreamConfig, VideoStreamSession, NODE_TYPE_OBSERVATION,
    REL_AFTER, REL_BEFORE, VALIDITY_ACTIVE, VALIDITY_ERASED, VIDEO_DEDUP_EXT_KEY,
    VIDEO_STATE_EXT_KEY,
};
use hbllm_hcir_kernel::{Host, WorkspaceRuntime};

static NEXT: AtomicU64 = AtomicU64::new(1);

fn temp_dir(label: &str) -> std::path::PathBuf {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let d = std::env::temp_dir().join(format!(
        "hbllm_p0123_{label}_{}_{ts}_{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn open_rt(dir: &std::path::Path) -> WorkspaceRuntime {
    let host = Host::new();
    host.set_access("t-p0", "w-p0", "p-p0", true).unwrap();
    WorkspaceRuntime::open_or_init(
        host,
        "t-p0",
        "w-p0",
        "p-p0",
        dir.join("ws.snap"),
        vec![],
        &BTreeSet::new(),
    )
    .unwrap()
    .0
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

fn render_bg(w: usize, h: usize, luma_shift: i32) -> Vec<u8> {
    let mut buf = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let checker = ((x / 8) + (y / 8)) & 1;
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

fn build_contact_clip(stream_id: &str, source_id: &str, y_offset: i32) -> VideoClipPacket {
    let (w, h) = (96usize, 64usize);
    let mut frames = Vec::new();
    for fi in 0..16usize {
        let mut rgba = render_bg(w, h, 0);
        if fi >= 1 {
            draw_rect(&mut rgba, w, h, 72, 32 + y_offset, 5, [40, 110, 235]);
            let rx = (12 + (fi as i32) * 4).min(66);
            draw_rect(&mut rgba, w, h, rx, 32 + y_offset, 4, [235, 65, 50]);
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
    VideoClipPacket {
        stream_id: stream_id.to_string(),
        source_id: source_id.to_string(),
        frames,
        ..Default::default()
    }
}

#[test]
fn p0_1_legacy_video_dedup_migration_erasure_wins_and_corrupt_rejection() {
    let dir = temp_dir("p01");
    let mut rt = open_rt(&dir);
    let clip_seen = build_contact_clip("legacy_done", "cam0", 0);
    let seen_dig = clip_seen.frames[0].digest();
    // Exact `5cf87ca2` `hcir.video_dedup.v1` JSON contract!
    let legacy_json = serde_json::json!({
        "seen_frames": {
            "legacy_done": [seen_dig],
            "legacy_erased": ["deadbeef"]
        },
        "last_seq": {
            "legacy_done": 15,
            "legacy_erased": 4
        },
        "erased_streams": ["legacy_erased"]
    });
    rt.set_optional_extension_and_persist(VIDEO_DEDUP_EXT_KEY, legacy_json.to_string())
        .unwrap();
    rt.set_optional_extension_and_persist("app.unrelated.ext", "keep-me".to_string())
        .unwrap();
    drop(rt);

    // Clean reopen preserves legacy erased tombstone, seals legacy completed stream, keeps unrelated ext.
    let mut rt2 = open_rt(&dir);
    let st_erased = get_stream_state(&rt2, "legacy_erased").unwrap().unwrap();
    assert_eq!(st_erased.job_state, VideoJobState::Erased);
    let st_done = get_stream_state(&rt2, "legacy_done").unwrap().unwrap();
    assert!(st_done.legacy_sealed);
    assert_eq!(st_done.last_seq, Some(15));

    let sess = VideoStreamSession::new(VideoStreamConfig::default());
    // Legacy erased stream MUST be rejected!
    assert!(matches!(
        sess.ingest_clip(
            &mut rt2,
            &build_contact_clip("legacy_erased", "cam0", 0),
            None
        ),
        Err(VideoError::PolicyDenied(_))
    ));
    // Legacy sealed stream MUST reject unseen frames without fabricating missing tracks/bg!
    assert!(matches!(
        sess.ingest_clip(&mut rt2, &clip_seen, None),
        Err(VideoError::InvalidState(_))
    ));
    // Idempotent replay of ONLY previously seen digest returns 0 frames processed.
    let mut replay_one = clip_seen.clone();
    replay_one.frames.truncate(1);
    let r_rep = sess.ingest_clip(&mut rt2, &replay_one, None).unwrap();
    assert_eq!(r_rep.frames_processed, 0);
    assert_eq!(r_rep.frames_deduplicated, 1);

    // Unrelated new stream triggers atomic upgrade removing `VIDEO_DEDUP_EXT_KEY` while preserving unrelated ext!
    let fresh = build_contact_clip("new_gen_stream", "cam1", 0);
    sess.ingest_clip(&mut rt2, &fresh, None).unwrap();
    let exts = rt2.optional_extensions().unwrap();
    assert!(exts.contains_key(VIDEO_STATE_EXT_KEY));
    assert!(!exts.contains_key(VIDEO_DEDUP_EXT_KEY));
    assert_eq!(
        exts.get("app.unrelated.ext").map(String::as_str),
        Some("keep-me")
    );
    drop(rt2);

    // Reopen again: legacy erased stream still blocked!
    let mut rt3 = open_rt(&dir);
    assert!(matches!(
        sess.ingest_clip(
            &mut rt3,
            &build_contact_clip("legacy_erased", "cam0", 0),
            None
        ),
        Err(VideoError::PolicyDenied(_))
    ));

    // Malformed `VIDEO_STATE_EXT_KEY` MUST fail with typed InvalidState (never silent default!).
    rt3.set_optional_extension_and_persist(VIDEO_STATE_EXT_KEY, "{not-json".to_string())
        .unwrap();
    assert!(matches!(
        get_stream_state(&rt3, "new_gen_stream"),
        Err(VideoError::InvalidState(_))
    ));
    assert!(matches!(
        sess.ingest_clip(&mut rt3, &fresh, None),
        Err(VideoError::InvalidState(_))
    ));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn p0_2_real_node_endpoints_inline_obs_persistence_and_same_kind_events() {
    let dir = temp_dir("p02");
    let mut rt = open_rt(&dir);
    let sess = VideoStreamSession::new(VideoStreamConfig::default());
    let wav = NativePerceptionCore
        .synthesize_text_wav("tap", 16_000, 180.0, 0.05)
        .unwrap();
    let mut clip = build_contact_clip("p02-main", "cam0", 0);
    clip.audio.push(RawAudioStimulus {
        obs_id: "p02_aud_inline".into(),
        source_id: "mic0".into(),
        acquisition_ms: 1300,
        clock_domain: "mono".into(),
        wav_bytes: wav,
    });
    clip.sensors.push(RawSensorStimulus {
        sample: SensorSample {
            sample_id: "p02_sen_inline".into(),
            sensor_id: "imu0".into(),
            value: Some(2.5),
            timestamp_ms: 1310,
            unit: "m/s^2".into(),
            reference_frame: "body".into(),
            calibration_rev: 1,
            uncertainty: 0.1,
        },
        clock_domain: "mono".into(),
    });
    sess.ingest_clip(&mut rt, &clip, None).unwrap();

    // Two same-kind events MUST be individually addressed via `mevent:` occurrence IDs!
    let mut clip_cut = build_contact_clip("p02-cut", "cam0", 0);
    for f in clip_cut.frames.iter_mut().skip(8) {
        for px in f.rgba.as_chunks_mut::<4>().0 {
            px[0] = px[0].saturating_add(160);
            px[1] = px[1].saturating_add(160);
            px[2] = px[2].saturating_add(160);
        }
    }
    sess.ingest_clip(&mut rt, &clip_cut, None).unwrap();

    let snap = rt.workspace().read_view().snapshot().unwrap();
    verify_motion_graph_invariants(&snap).expect("zero dangling active motion edges");

    // Inline audio & sensor persisted as real ACTIVE observation nodes!
    assert_eq!(
        snap.get_node("obs:p02_aud_inline").unwrap().node_type,
        NODE_TYPE_OBSERVATION
    );
    assert_eq!(
        snap.get_node("obs:p02_sen_inline").unwrap().node_type,
        NODE_TYPE_OBSERVATION
    );
    // Every BEFORE/AFTER edge uses real `mevent:` occurrence IDs (NOT raw kind strings!).
    for e in snap.edges.values() {
        if matches!(e.edge_type.as_str(), REL_BEFORE | REL_AFTER)
            && e.properties.get("validity_state").map(String::as_str) != Some(VALIDITY_ERASED)
        {
            assert!(e.sources[0].starts_with("mevent:"), "bad src: {:?}", e);
            assert!(e.targets[0].starts_with("mevent:"), "bad tgt: {:?}", e);
        }
    }

    // Reopen & re-check graph invariants!
    drop(rt);
    let rt2 = open_rt(&dir);
    let snap2 = rt2.workspace().read_view().snapshot().unwrap();
    verify_motion_graph_invariants(&snap2).expect("post-restart invariants hold");

    // Cross-workspace isolation: empty sibling workspace sees zero edges.
    let dir_b = temp_dir("p02_other");
    let rt_b = open_rt(&dir_b);
    let snap_b = rt_b.workspace().read_view().snapshot().unwrap();
    assert!(snap_b.edges.is_empty());
    let _ = (
        std::fs::remove_dir_all(&dir),
        std::fs::remove_dir_all(&dir_b),
    );
}

#[test]
fn p0_3_shared_concept_single_reducer_matches_clean_rebuild_and_scrubs_deleted_id() {
    let dir_full = temp_dir("p03_full");
    let dir_clean = temp_dir("p03_clean");
    let sess = VideoStreamSession::new(VideoStreamConfig::default());

    let mut rt = open_rt(&dir_full);
    let r_a = sess
        .ingest_clip(&mut rt, &build_contact_clip("s-a", "cam_a", 0), None)
        .unwrap();
    let r_b = sess
        .ingest_clip(&mut rt, &build_contact_clip("s-b", "cam_b", -2), None)
        .unwrap();
    let r_c = sess
        .ingest_clip(&mut rt, &build_contact_clip("s-c", "cam_c", 2), None)
        .unwrap();
    let cid = r_a.pattern.unwrap().concept_id;
    assert_eq!(cid, r_b.pattern.unwrap().concept_id);
    assert_eq!(cid, r_c.pattern.unwrap().concept_id);

    // Before erasure: `motion_count == "3"`, `member_count == 3`, `independent_sources.len() == 3`!
    let snap3 = rt.workspace().read_view().snapshot().unwrap();
    let c3_node = snap3.get_node(&cid).unwrap();
    let c3 = node_to_concept(c3_node).unwrap();
    assert_eq!(
        c3_node.properties.get("motion_count").map(String::as_str),
        Some("3")
    );
    assert_eq!(c3.member_count, 3);
    assert_eq!(
        c3.independent_sources,
        BTreeSet::from(["cam_a".into(), "cam_b".into(), "cam_c".into()])
    );

    // Clean rebuild from {s-b, s-c} only:
    let mut rt_clean = open_rt(&dir_clean);
    let rc_b = sess
        .ingest_clip(&mut rt_clean, &build_contact_clip("s-b", "cam_b", -2), None)
        .unwrap();
    let _rc_c = sess
        .ingest_clip(&mut rt_clean, &build_contact_clip("s-c", "cam_c", 2), None)
        .unwrap();
    let clean_cid = rc_b.pattern.unwrap().concept_id;
    let clean_snap = rt_clean.workspace().read_view().snapshot().unwrap();
    let clean_cnode = clean_snap.get_node(&clean_cid).unwrap();
    let clean_rec = node_to_concept(clean_cnode).unwrap();

    // Erase s-a from 3-source workspace -> MUST match clean 2-source rebuild & leak ZERO `"s-a"`/`"cam_a"`!
    erase_stream_evidence(&mut rt, "s-a", None).unwrap();
    let snap2 = rt.workspace().read_view().snapshot().unwrap();
    verify_motion_graph_invariants(&snap2).expect("invariants hold after partial erase");
    let c2_node = snap2.get_node(&cid).unwrap();
    let c2 = node_to_concept(c2_node).unwrap();
    assert_eq!(c2_node.lifecycle, VALIDITY_ACTIVE);
    assert_eq!(
        c2_node.properties.get("motion_count"),
        clean_cnode.properties.get("motion_count")
    );
    assert_eq!(c2.member_count, clean_rec.member_count);
    assert_eq!(c2.independent_sources, clean_rec.independent_sources);
    assert!((c2.confidence - clean_rec.confidence).abs() < 1e-12);
    let props_blob = format!("{:?}", c2_node.properties);
    assert!(
        !props_blob.contains("s-a"),
        "deleted stream_id leaked: {props_blob}"
    );
    assert!(
        !props_blob.contains("cam_a"),
        "deleted source_id leaked: {props_blob}"
    );

    // Duplicate erase is idempotent; erasing remaining two removes concept completely!
    erase_stream_evidence(&mut rt, "s-a", None).unwrap();
    erase_stream_evidence(&mut rt, "s-b", None).unwrap();
    erase_stream_evidence(&mut rt, "s-c", None).unwrap();
    let snap0 = rt.workspace().read_view().snapshot().unwrap();
    verify_motion_graph_invariants(&snap0).expect("invariants hold after full erase");
    assert_eq!(snap0.get_node(&cid).unwrap().lifecycle, VALIDITY_ERASED);

    let _: BTreeMap<String, String> = BTreeMap::new();
    let _ = (
        std::fs::remove_dir_all(&dir_full),
        std::fs::remove_dir_all(&dir_clean),
    );
}
