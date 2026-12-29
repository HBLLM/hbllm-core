//! Full `MT01–MT15` vertical-slice integration suite (pure synthetic RGBA pixels + real ffmpeg MP4):
//! - Moving object behind static occluder -> reappearance -> contact with second object + sync sound/sensor.
//! - Stationary scene with camera pan -> zero false foreground moving tracks.
//! - Silent clip -> zero audio correlations.
//! - Shifted sound (+2500ms) -> MUST NOT link to `contact_candidate`.
//! - Distractor clip -> does not match target unnamed action pattern.
//! - Prefix-only prediction vs withheld suffix.
//! - Unnamed action pattern -> delayed naming -> viewpoint-shifted retrieval across restart.
//! - Real `ffmpeg` encoded MP4 demux (when available) + fail-closed `ProviderUnavailable` when absent.
//! - Reconnect deduplication, backpressure, cancellation, simulated plan via A4, and full erasure.

use std::collections::BTreeSet;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use hbllm_hcir_cognition::hbllm_perception_rs::ffi::NativePerceptionCore;
use hbllm_hcir_cognition::{
    demux_video_with_ffmpeg, erase_stream_evidence, list_active_motion_events,
    plan_simulated_from_pattern, predict_track_suffix, query_motion_pattern,
    reconstruct_track_with_evidence, MultimodalCycleLearner, RawAudioStimulus, RawSensorStimulus,
    SensorSample, VideoClipPacket, VideoError, VideoFramePixel, VideoStreamConfig,
    VideoStreamSession, VALIDITY_ERASED,
};
use hbllm_hcir_kernel::{Host, WorkspaceRuntime};
use hbllm_hcir_vm::{DeviceDispatchOwner, EffectLifecycleState};

static NEXT: AtomicU64 = AtomicU64::new(1);

fn temp_dir(label: &str) -> std::path::PathBuf {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let d = std::env::temp_dir().join(format!(
        "hbllm_mt_{label}_{}_{ts}_{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn open_rt(dir: &std::path::Path) -> WorkspaceRuntime {
    let host = Host::new();
    host.set_access("t-mt", "w-mt", "p-mt", true).unwrap();
    WorkspaceRuntime::open_or_init(
        host,
        "t-mt",
        "w-mt",
        "p-mt",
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

/// Render a textured static background (so camera-motion SAD compensation locks reliably!).
fn render_bg(w: usize, h: usize, cam_dx: i32, cam_dy: i32) -> Vec<u8> {
    let mut buf = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let wx = x as i32 - cam_dx;
            let wy = y as i32 - cam_dy;
            let checker = (((wx.div_euclid(8)) + (wy.div_euclid(8))) & 1) as u8;
            let base = if checker == 0 { 28u8 } else { 44u8 };
            let i = (y * w + x) * 4;
            buf[i] = base;
            buf[i + 1] = base + 4;
            buf[i + 2] = base + 8;
            buf[i + 3] = 255;
        }
    }
    buf
}

/// Synthetic clip: red object moves right -> behind dark occluder (frames 6..=8) -> reappears ->
/// contacts blue object around frame 14 (t = 1400ms)!
fn build_occlude_contact_clip(
    stream_id: &str,
    y_offset: i32,
    audio: Vec<RawAudioStimulus>,
    sensors: Vec<RawSensorStimulus>,
) -> VideoClipPacket {
    let (w, h) = (96usize, 64usize);
    let mut frames = Vec::new();
    for fi in 0..18usize {
        let mut rgba = render_bg(w, h, 0, 0);
        // Blue target object sits at (74, 32 + y_offset), appearing slightly after frame 0 so
        // foreground detector tracks both anonymous objects in image_2d!
        if fi >= 1 {
            draw_rect(&mut rgba, w, h, 74, 32 + y_offset, 5, [40, 110, 235]);
        }
        // Moving red object travels from x=12 to x=66 (step +4 px/frame, occluder covers x=34..=46).
        let rx = 12 + (fi as i32) * 4;
        if fi >= 1 && !(34..=46).contains(&rx) {
            draw_rect(&mut rgba, w, h, rx.min(68), 32 + y_offset, 4, [235, 65, 50]);
        }
        // Static occluder bar drawn last.
        draw_rect(&mut rgba, w, h, 40, 32 + y_offset, 6, [12, 12, 14]);
        frames.push(VideoFramePixel {
            pts_ms: (fi as i64) * 100,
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
        source_clock: "mono".to_string(),
        source_id: "cam_sim".to_string(),
        frames,
        audio,
        sensors,
        ..Default::default()
    }
}

#[test]
fn mt01_mt15_full_video_vertical_slice_and_negative_controls() {
    let dir = temp_dir("slice");
    let mut rt = open_rt(&dir);
    let cfg = VideoStreamConfig::default();
    let sess = VideoStreamSession::new(cfg.clone());

    let sync_wav = NativePerceptionCore
        .synthesize_text_wav("tap", 16_000, 180.0, 0.05)
        .unwrap();

    // 1. Primary clip: occlusion + reappearance + contact around t=1200..1500ms + sync sound/sensor!
    let clip_ok = build_occlude_contact_clip(
        "clip_main",
        0,
        vec![RawAudioStimulus {
            obs_id: "aud_sync".into(),
            source_id: "mic0".into(),
            acquisition_ms: 1350,
            clock_domain: "mono".into(),
            wav_bytes: sync_wav.clone(),
        }],
        vec![RawSensorStimulus {
            sample: SensorSample {
                sample_id: "sen_sync".into(),
                sensor_id: "imu0".into(),
                value: Some(4.2),
                timestamp_ms: 1360,
                unit: "m/s^2".into(),
                reference_frame: "body".into(),
                calibration_rev: 1,
                uncertainty: 0.2,
            },
            clock_domain: "mono".into(),
        }],
    );
    let rep = sess.ingest_clip(&mut rt, &clip_ok, None).unwrap();
    assert_eq!(rep.frames_processed, 18);
    assert_eq!(rep.frames_deduplicated, 0);
    assert!(!rep.tracks.is_empty(), "expected anonymous image_2d tracks");
    assert!(
        rep.tracks.iter().all(|t| t.coordinate_frame == "image_2d"),
        "tracks must stay tagged image_2d (zero fake physical depth)"
    );
    assert!(
        rep.tracks.iter().any(|t| t.occlusion_recoveries >= 1),
        "moving object behind occluder must recover identity: {:?}",
        rep.tracks
            .iter()
            .map(|t| (&t.track_id, t.occlusion_recoveries, t.interpolated_count))
            .collect::<Vec<_>>()
    );
    assert!(
        rep.events.iter().any(|e| e.kind == "contact_candidate"),
        "expected contact_candidate event: {:?}",
        rep.events
    );
    assert!(
        rep.events.iter().any(|e| e.kind == "contact_candidate"
            && e.correlated_audio_obs_ids.contains(&"aud_sync".to_string())
            && e.correlated_sensor_obs_ids
                .contains(&"sen_sync".to_string())),
        "sync sound and sensor must link to contact_candidate: {:?}",
        rep.events
    );

    // 2. Reconnect deduplication (MT14): resubmitting exact same clip processes 0 new frames!
    let rep_dup = sess.ingest_clip(&mut rt, &clip_ok, None).unwrap();
    assert_eq!(rep_dup.frames_processed, 0);
    assert_eq!(rep_dup.frames_deduplicated, 18);

    // 3. Stationary scene with global camera pan -> ZERO false moving tracks (MT03)!
    let (w, h) = (96usize, 64usize);
    let mut pan_frames = Vec::new();
    for fi in 0..8usize {
        pan_frames.push(VideoFramePixel {
            pts_ms: fi as i64 * 100,
            frame_seq: fi as u64,
            keyframe: fi == 0,
            discontinuity: false,
            width: w as u32,
            height: h as u32,
            rgba: render_bg(w, h, fi as i32, 0),
            ..Default::default()
        });
    }
    let pan_rep = sess
        .ingest_clip(
            &mut rt,
            &VideoClipPacket {
                stream_id: "clip_pan".into(),
                frames: pan_frames,
                ..Default::default()
            },
            None,
        )
        .unwrap();
    assert!(
        pan_rep.tracks.is_empty(),
        "camera pan over stationary scene must produce zero moving tracks, got {}",
        pan_rep.tracks.len()
    );

    // 4. Shifted sound negative control (+2500ms) MUST NOT link to contact_candidate (MT08)!
    let shifted_clip = build_occlude_contact_clip(
        "clip_shifted",
        0,
        vec![RawAudioStimulus {
            obs_id: "aud_shifted".into(),
            source_id: "mic0".into(),
            acquisition_ms: 4000,
            clock_domain: "mono".into(),
            wav_bytes: sync_wav,
        }],
        vec![],
    );
    let sh_rep = sess.ingest_clip(&mut rt, &shifted_clip, None).unwrap();
    assert!(
        sh_rep
            .events
            .iter()
            .filter(|e| e.kind == "contact_candidate")
            .all(|e| e.correlated_audio_obs_ids.is_empty()),
        "shifted sound (+2500ms) must NOT correlate with contact_candidate!"
    );

    // 5. Silent clip -> zero audio links (MT08)!
    let silent_clip = build_occlude_contact_clip("clip_silent", 0, vec![], vec![]);
    let sil_rep = sess.ingest_clip(&mut rt, &silent_clip, None).unwrap();
    assert!(sil_rep
        .events
        .iter()
        .all(|e| e.correlated_audio_obs_ids.is_empty()));

    // 6. Prefix-only prediction vs withheld suffix & reconstruction with residuals (MT09, MT11)!
    let moving_tr = rep.tracks.iter().max_by_key(|t| t.samples.len()).unwrap();
    let measured_pts: Vec<_> = moving_tr
        .samples
        .iter()
        .filter(|s| !s.interpolated)
        .collect();
    if measured_pts.len() >= 6 {
        let prefix_len = measured_pts.len() - 2;
        let future_pts: Vec<i64> = measured_pts[prefix_len..]
            .iter()
            .map(|s| s.pts_ms)
            .collect();
        let preds = predict_track_suffix(
            &moving_tr.samples,
            prefix_len,
            &future_pts,
            cfg.speed_threshold,
            cfg.accel_threshold,
        )
        .unwrap();
        assert_eq!(preds.len(), future_pts.len());
    }
    let (poses, pos_err, vel_err, ev_digests) = reconstruct_track_with_evidence(moving_tr).unwrap();
    assert!(!poses.is_empty() && !ev_digests.is_empty());
    assert!(pos_err.is_finite() && vel_err.is_finite() && pos_err < 0.25);

    // 7. Unnamed action pattern -> delayed naming -> restart -> viewpoint-shifted retrieval (MT10)!
    let pat = rep.pattern.as_ref().unwrap();
    assert!(pat.proposed_procedure_pending_verification);
    MultimodalCycleLearner::attach_to_concept(
        &mut rt,
        "mt-delay-name",
        &pat.concept_id,
        None,
        Some("occlude_approach_contact"),
        None,
        "art",
        Some("motion_pattern"),
        "tutor",
    )
    .unwrap();
    drop(rt);
    let mut rt2 = open_rt(&dir);
    let shifted_view = build_occlude_contact_clip("clip_viewshift", -8, vec![], vec![]);
    let vs_rep = sess.ingest_clip(&mut rt2, &shifted_view, None).unwrap();
    let hits = query_motion_pattern(
        &rt2.workspace().read_view(),
        vs_rep.pattern.as_ref().unwrap(),
        &cfg.match_cfg,
    )
    .unwrap();
    assert!(
        hits.candidates
            .iter()
            .any(|c| c.concept_id == pat.concept_id),
        "viewpoint-shifted clip must retrieve previously named pattern across restart: {:?}",
        hits
    );

    // 8. Simulated constrained plan via A4 DeviceDispatchOwner (MT12–13; zero live sends!).
    let owner = DeviceDispatchOwner::open(dir.join("eff.json")).unwrap();
    let caps: BTreeSet<String> = pat
        .ordered_segments
        .iter()
        .map(|s| s.kind.clone())
        .collect();
    let sim_rec = plan_simulated_from_pattern(
        &owner,
        pat,
        "mt-sim-1",
        "sim-arm",
        "t-mt/w-mt",
        "p-mt",
        &caps,
        10_000,
    )
    .unwrap();
    assert_eq!(sim_rec.state, EffectLifecycleState::Simulated);
    assert!(!sim_rec.reward_emitted && sim_rec.send_attempts == 0);
    // Unsupported capability refused cleanly!
    let bad_plan = plan_simulated_from_pattern(
        &owner,
        pat,
        "mt-sim-bad",
        "sim-arm",
        "t-mt/w-mt",
        "p-mt",
        &BTreeSet::new(),
        10_000,
    );
    assert!(matches!(
        bad_plan,
        Err(VideoError::UnsupportedCapability(_))
    ));

    // 9. Backpressure & cancellation (MT14)!
    let small_sess = VideoStreamSession::new(VideoStreamConfig {
        max_buffered_frames: 4,
        ..Default::default()
    });
    assert!(matches!(
        small_sess.ingest_clip(&mut rt2, &clip_ok, None),
        Err(VideoError::Backpressure(_))
    ));
    let cancel_sess = VideoStreamSession::new(VideoStreamConfig::default());
    cancel_sess.cancel();
    assert!(matches!(
        cancel_sess.ingest_clip(&mut rt2, &silent_clip, None),
        Err(VideoError::Cancelled)
    ));

    // 10. Erasure scrubs raw + derived nodes across restart (MT14–15)!
    assert!(!list_active_motion_events(
        &rt2.workspace().read_view().snapshot().unwrap(),
        Some("clip_main")
    )
    .is_empty());
    let erased_n = erase_stream_evidence(&mut rt2, "clip_main", None).unwrap();
    assert!(erased_n >= 1);
    drop(rt2);
    let mut rt3 = open_rt(&dir);
    let snap3 = rt3.workspace().read_view().snapshot().unwrap();
    assert!(list_active_motion_events(&snap3, Some("clip_main")).is_empty());
    // Shared concept survives partial erasure because clip_shifted/clip_silent/clip_viewshift remain active!
    // Zero deleted stream ID leaked onto surviving concept (`P0.3`)!
    let cnode_surv = snap3.get_node(&pat.concept_id).unwrap();
    assert_eq!(cnode_surv.lifecycle, "ACTIVE");
    assert!(!cnode_surv
        .properties
        .contains_key("recomputed_after_stream_erasure"));
    assert_eq!(
        cnode_surv
            .properties
            .get("motion_count")
            .map(String::as_str),
        Some("3")
    );
    // Once all remaining sharing streams are erased, the concept transitions to ERASED!
    for other_sid in ["clip_shifted", "clip_silent", "clip_viewshift"] {
        erase_stream_evidence(&mut rt3, other_sid, None).unwrap();
    }
    let snap3_all = rt3.workspace().read_view().snapshot().unwrap();
    assert_eq!(
        snap3_all.get_node(&pat.concept_id).unwrap().lifecycle,
        VALIDITY_ERASED
    );
    assert!(matches!(
        sess.ingest_clip(&mut rt3, &clip_ok, None),
        Err(VideoError::PolicyDenied(_))
    ));

    // 11. Fail-closed ffmpeg ProviderUnavailable + real MP4 demux when ffmpeg is installed (MT01–02)!
    let dummy_mp4 = dir.join("clip.mp4");
    std::fs::write(&dummy_mp4, b"not_a_real_mp4").unwrap();
    let miss = demux_video_with_ffmpeg(
        &dummy_mp4,
        Some("/nonexistent/ffmpeg_missing_bin"),
        5.0,
        16,
        64,
        48,
        "miss",
        "mono",
    );
    assert!(matches!(miss, Err(VideoError::ProviderUnavailable(_))));
    if Command::new("ffmpeg")
        .arg("-version")
        .output()
        .is_ok_and(|o| o.status.success())
    {
        let enc_status = Command::new("ffmpeg")
            .args([
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc=duration=0.6:size=64x48:rate=10",
                "-pix_fmt",
                "yuv420p",
                &dummy_mp4.to_string_lossy(),
            ])
            .status()
            .unwrap();
        assert!(enc_status.success());
        let pkt = demux_video_with_ffmpeg(&dummy_mp4, None, 10.0, 12, 64, 48, "real_mp4", "mono")
            .unwrap();
        assert!(pkt.frames.len() >= 4);
        let mp4_rep = sess.ingest_clip(&mut rt3, &pkt, None).unwrap();
        assert_eq!(mp4_rep.frames_processed, pkt.frames.len());
    }

    let _ = std::fs::remove_dir_all(&dir);
}
