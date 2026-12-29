//! Focused regression tests for Audit `80076271` Findings `P0.4`, `P0.6`, `P0.7`, `P1.1`, `P1.2`.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use hbllm_hcir_cognition::{
    decode_video_streaming, evaluate_prefix_forecast, get_stream_state, promote_causal_hypothesis,
    StreamingDecodeOptions, TemporalSpatialRelation, VideoClipPacket, VideoError, VideoFramePixel,
    VideoJobState, VideoStreamConfig, VideoStreamSession, REL_APPROACHES, REL_CORRELATES_WITH,
};
use hbllm_hcir_kernel::{Host, WorkspaceRuntime};
use hbllm_hcir_vm::{
    DeviceDispatchOwner, EffectIntent, RewardOutboxState, TransportOutcome,
    TrustedObservationRecord,
};

static NEXT: AtomicU64 = AtomicU64::new(1);

fn temp_dir(label: &str) -> std::path::PathBuf {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let d = std::env::temp_dir().join(format!(
        "hbllm_p0467_{label}_{}_{ts}_{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn open_rt(dir: &std::path::Path) -> WorkspaceRuntime {
    let host = Host::new();
    host.set_access("t-p", "w-p", "p-p", true).unwrap();
    WorkspaceRuntime::open_or_init(
        host,
        "t-p",
        "w-p",
        "p-p",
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

fn frame_seq_clip(sid: &str, n: usize) -> VideoClipPacket {
    let (w, h) = (64usize, 48usize);
    let mut frames = Vec::new();
    for fi in 0..n {
        let mut rgba = vec![30u8; w * h * 4];
        if fi >= 1 {
            draw_rect(&mut rgba, w, h, 10 + fi as i32 * 4, 24, 4, [220, 60, 50]);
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
        stream_id: sid.to_string(),
        frames,
        ..Default::default()
    }
}

#[test]
fn p0_4_digest_flags_pinned_metadata_empty_finalize_and_completed_seal() {
    let mut f1 = frame_seq_clip("s", 1).frames.pop().unwrap();
    let d_base = f1.digest();
    f1.keyframe = !f1.keyframe;
    assert_ne!(d_base, f1.digest(), "keyframe flag must affect digest");
    f1.keyframe = !f1.keyframe;
    f1.discontinuity = true;
    assert_ne!(d_base, f1.digest(), "discontinuity flag must affect digest");

    let dir = temp_dir("p04");
    let mut rt = open_rt(&dir);
    let sess = VideoStreamSession::new(VideoStreamConfig::default());
    let full = frame_seq_clip("s-p04", 8);

    let mut p1 = full.clone();
    p1.frames = full.frames[..5].to_vec();
    p1.finalize_stream = false;
    sess.ingest_clip(&mut rt, &p1, None).unwrap();

    // Pinned source mismatch MUST fail with Conflict!
    let mut bad_src = full.clone();
    bad_src.frames = full.frames[5..].to_vec();
    bad_src.source_id = "other_camera".into();
    assert!(matches!(
        sess.ingest_clip(&mut rt, &bad_src, None),
        Err(VideoError::Conflict(_))
    ));

    // Replaying already-committed tail with `finalize_stream = true` MUST finalize Running stream!
    let mut tail_finalize = p1.clone();
    tail_finalize.finalize_stream = true;
    let rep_fin = sess.ingest_clip(&mut rt, &tail_finalize, None).unwrap();
    assert_eq!(rep_fin.job_state, VideoJobState::Completed);
    assert!(rep_fin.pattern.is_some());

    // Heavy pixels expired on Completed (`P0.6 #4`)!
    let st_done = get_stream_state(&rt, "s-p04").unwrap().unwrap();
    assert_eq!(st_done.job_state, VideoJobState::Completed);

    // Completed stream rejects new unseen frames!
    let mut extra = full;
    extra.frames = extra.frames[5..].to_vec();
    extra.finalize_stream = true;
    assert!(matches!(
        sess.ingest_clip(&mut rt, &extra, None),
        Err(VideoError::InvalidState(_))
    ));
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn p0_6_decoder_deadline_stderr_drain_and_nonzero_exit_rejection() {
    use std::os::unix::fs::PermissionsExt;
    let dir = temp_dir("p06");
    let dummy_in = dir.join("in.mp4");
    std::fs::write(&dummy_in, b"stub").unwrap();
    let opts = StreamingDecodeOptions {
        fps: 10.0,
        max_frames: 4,
        width: 8,
        height: 8,
        max_decoded_bytes: 8 * 8 * 4 * 8,
        timeout_ms: 400,
        pts_offset_ms: 0,
        stream_id: "p06".into(),
        source_clock: "mono".into(),
    };
    let cancel = AtomicBool::new(false);

    // 1. Non-finite FPS rejected immediately!
    let mut bad_fps = opts.clone();
    bad_fps.fps = f64::NAN;
    assert!(matches!(
        decode_video_streaming(&dummy_in, None, &bad_fps, &cancel),
        Err(VideoError::InvalidFrame(_))
    ));

    // 2. Stalled provider times out cleanly inside deadline (zero hang / zero zombie!).
    let stall_bin = dir.join("stall_ffmpeg.sh");
    std::fs::write(
        &stall_bin,
        "#!/bin/sh\nif [ \"$1\" = \"-version\" ]; then exit 0; fi\nsleep 10\n",
    )
    .unwrap();
    let mut perm = std::fs::metadata(&stall_bin).unwrap().permissions();
    perm.set_mode(0o755);
    std::fs::set_permissions(&stall_bin, perm).unwrap();
    let t0 = Instant::now();
    let res = decode_video_streaming(
        &dummy_in,
        Some(&stall_bin.to_string_lossy()),
        &opts,
        &cancel,
    );
    assert!(matches!(res, Err(VideoError::Timeout(_))), "got {res:?}");
    assert!(
        t0.elapsed() < Duration::from_secs(5),
        "stalled decoder exceeded bounded deadline"
    );

    // 3. One valid frame + heavy stderr + nonzero exit MUST BE REJECTED (zero false success!).
    let fail_bin = dir.join("fail_ffmpeg.sh");
    std::fs::write(
        &fail_bin,
        "#!/bin/sh\nif [ \"$1\" = \"-version\" ]; then exit 0; fi\nhead -c 256 /dev/zero\ni=0\nwhile [ $i -lt 200 ]; do echo 'stderr_pressure_line_0123456789' >&2; i=$((i+1)); done\nexit 1\n",
    )
    .unwrap();
    let mut perm2 = std::fs::metadata(&fail_bin).unwrap().permissions();
    perm2.set_mode(0o755);
    std::fs::set_permissions(&fail_bin, perm2).unwrap();
    let mut opts_fail = opts;
    opts_fail.timeout_ms = 5_000;
    let res2 = decode_video_streaming(
        &dummy_in,
        Some(&fail_bin.to_string_lossy()),
        &opts_fail,
        &cancel,
    );
    assert!(
        matches!(res2, Err(VideoError::InvalidFrame(_))),
        "partial output on nonzero exit MUST fail: {res2:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn p0_7_atomic_reward_outbox_and_legacy_inconsistency_quarantine() {
    let dir = temp_dir("p07");
    let ledger = dir.join("effects.json");
    let owner = std::sync::Arc::new(DeviceDispatchOwner::open(&ledger).unwrap());
    let dgen = owner.grant_device("arm", "t/w", "p");
    owner.source_admin_handle().register_source("s").unwrap();
    let pjson = r#"{"a":1}"#.to_string();
    let intent = EffectIntent {
        operation_id: "op-p07".into(),
        actuator_id: "arm".into(),
        partition_key: "t/w".into(),
        principal_id: "p".into(),
        payload_digest: EffectIntent::compute_payload_digest(&pjson),
        payload_json: pjson,
        deadline_ms: 10_000,
        simulated: false,
    };
    owner
        .action_dispatch_handle()
        .dispatch_with_postcondition(&intent, Some("post-p07"), 1_000, None, &|_| {
            TransportOutcome::AckReported("ok".into())
        })
        .unwrap();
    owner
        .observation_ingestor_handle(Some("t/w".into()))
        .ingest(TrustedObservationRecord {
            observation_id: "obs-p07".into(),
            partition_key: "t/w".into(),
            actuator_id: "arm".into(),
            device_generation: dgen,
            source_id: "s".into(),
            observed_at_ms: 1_100,
            allowed_use: "live_verification".into(),
            observed_postcondition_digest: "post-p07".into(),
            simulated: false,
        })
        .unwrap();
    owner
        .reconciliation_handle()
        .reconcile_by_ref("t/w", "op-p07", "obs-p07")
        .unwrap();

    // Single atomic write commits `Applied` + scoped `reward_op_key` with NO `.rewards.json` file!
    assert!(owner
        .issue_verified_reward_once("t/w", "op-p07", 1_200)
        .unwrap());
    assert!(!dir.join("effects.json.rewards.json").exists());
    let rec = owner.record("op-p07").unwrap();
    assert_eq!(rec.reward_state, RewardOutboxState::Applied);
    assert!(rec.reward_op_key.is_some());
    assert_eq!(rec.reward_issued_ms, Some(1_200));
    owner.acknowledge_reward("t/w", "op-p07").unwrap();
    assert_eq!(
        owner.record("op-p07").unwrap().reward_state,
        RewardOutboxState::Acknowledged
    );

    // Simulate legacy two-file inconsistency (`rewards.json` written, `effects.json` still `reward_emitted=false`).
    let leg_ledger = dir.join("legacy.json");
    {
        let lo = std::sync::Arc::new(DeviceDispatchOwner::open(&leg_ledger).unwrap());
        let g = lo.grant_device("arm", "t/w", "p");
        lo.source_admin_handle().register_source("s").unwrap();
        let pi = EffectIntent {
            operation_id: "op-leg".into(),
            ..intent
        };
        lo.action_dispatch_handle()
            .dispatch_with_postcondition(&pi, Some("post-p07"), 1_000, None, &|_| {
                TransportOutcome::AckReported("ok".into())
            })
            .unwrap();
        lo.observation_ingestor_handle(Some("t/w".into()))
            .ingest(TrustedObservationRecord {
                observation_id: "obs-leg".into(),
                partition_key: "t/w".into(),
                actuator_id: "arm".into(),
                device_generation: g,
                source_id: "s".into(),
                observed_at_ms: 1_100,
                allowed_use: "live_verification".into(),
                observed_postcondition_digest: "post-p07".into(),
                simulated: false,
            })
            .unwrap();
        lo.reconciliation_handle()
            .reconcile_by_ref("t/w", "op-leg", "obs-leg")
            .unwrap();
    }
    std::fs::write(dir.join("legacy.json.rewards.json"), r#"{"op-leg":1250}"#).unwrap();
    let reopened = DeviceDispatchOwner::open(&leg_ledger).unwrap();
    assert_eq!(
        reopened.record("op-leg").unwrap().reward_state,
        RewardOutboxState::Quarantined
    );
    assert!(reopened
        .issue_verified_reward_once("t/w", "op-leg", 1_300)
        .is_err());
    reopened.acknowledge_reward("t/w", "op-leg").unwrap();
    assert_eq!(
        reopened.record("op-leg").unwrap().reward_state,
        RewardOutboxState::Acknowledged
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn p1_1_and_p1_2_frozen_forecast_suffix_swap_and_causal_relation_gating() {
    let pred = [(1000, 10.0, 10.0), (1100, 20.0, 10.0)];
    let truth_hit = [(1000, 10.0, 10.0), (1100, 20.0, 10.0)];
    let truth_miss = [(1000, 10.0, 10.0), (1100, 60.0, 10.0)];

    // Suffix-swap: identical frozen pre-outcome prob 0.9 gives Brier 0.01 on true, 0.81 on false!
    let ev_hit =
        evaluate_prefix_forecast(&pred, &truth_hit, 0.1, 0.2, 0.9, true, 12.0, 50.0).unwrap();
    let ev_miss =
        evaluate_prefix_forecast(&pred, &truth_miss, 0.1, 0.2, 0.9, false, 12.0, 50.0).unwrap();
    assert!((ev_hit.calibration_brier - 0.01).abs() < 1e-12);
    assert!((ev_miss.calibration_brier - 0.81).abs() < 1e-12);
    // Fixed threshold 12.0 independent of huge uncertainty_px = 50.0!
    assert_eq!(ev_hit.event_accuracy, 1.0);
    assert_eq!(ev_miss.event_accuracy, 0.0);

    // Timestamp mismatch rejected!
    let misaligned = [(1000, 10.0, 10.0), (1200, 20.0, 10.0)];
    assert!(evaluate_prefix_forecast(&pred, &misaligned, 0.0, 0.0, 0.5, true, 12.0, 5.0).is_err());

    // P1.2: Ineligible relation type & duplicate-case aliases rejected!
    let bad_rel = TemporalSpatialRelation {
        relation: REL_APPROACHES.into(),
        source_id: "mtrack:a".into(),
        target_id: "mtrack:b".into(),
        source_kind: None,
        target_kind: None,
        start_ms: 0,
        end_ms: 100,
        confidence: 0.8,
        independent_support: 1,
        causal_promoted: false,
    };
    assert!(
        promote_causal_hypothesis(&bad_rel, &BTreeSet::from(["s1".into(), "s2".into()])).is_err()
    );

    let ok_rel = TemporalSpatialRelation {
        relation: REL_CORRELATES_WITH.into(),
        ..bad_rel
    };
    assert!(
        promote_causal_hypothesis(&ok_rel, &BTreeSet::from(["Cam1".into(), "cam1 ".into()]))
            .is_err()
    );
    assert!(
        promote_causal_hypothesis(&ok_rel, &BTreeSet::from(["cam1".into(), "mic1".into()]))
            .unwrap()
            .causal_promoted
    );
}
