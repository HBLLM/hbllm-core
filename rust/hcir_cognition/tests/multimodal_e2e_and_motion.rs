//! Section 8 (HBLLM_8ff8a52f) P1 end-to-end developmental learning, real FFmpeg VFR timing,
//! prefix forecast baselines (last-position & constant-velocity), and 10x replay-window
//! concurrent long-stream retention tests.
//!
//! Note on evidence classes:
//! - Synthetic multimodal/motion fixtures and FFmpeg-decoded media are tested here.
//! - Independently recorded real-world multimodal datasets are `BLOCKED` (unavailable in repo).

use std::collections::BTreeSet;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::AtomicBool;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use hbllm_hcir_cognition::video_decoder::{
    decode_video_streaming_for_stream, decode_video_vfr_native, decode_video_vfr_native_stream,
};
use hbllm_hcir_cognition::video_motion::{
    get_stream_state, predict_track_suffix, StreamingDecodeOptions, TrackSample2D, VideoClipPacket,
    VideoError, VideoFramePixel, VideoStreamConfig, VideoStreamSession, MAX_RETAINED_STREAM_SEQ,
};
use hbllm_hcir_cognition::video_pattern::evaluate_prefix_forecast;
use hbllm_hcir_cognition::{
    render_synthetic_rgba, DelayedNamingEvent, MultimodalBatch, MultimodalCycleLearner,
    MultimodalLearnerConfig, RawAudioStimulus, RawSensorStimulus, RawVisionStimulus, SensorSample,
};
use hbllm_hcir_kernel::{Host, WorkspaceRuntime};
use hbllm_perception_rs::ffi::NativePerceptionCore;

fn temp_dir(tag: &str) -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(1, |d| d.as_nanos());
    let d = std::env::temp_dir().join(format!("hbllm_s8_{tag}_{}_{nanos}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn open_rt(dir: &Path, tenant: &str, ws: &str) -> WorkspaceRuntime {
    let h = Host::new();
    h.set_access(tenant, ws, "alice", true).unwrap();
    let (rt, _) = WorkspaceRuntime::open_or_init(
        h,
        tenant,
        ws,
        "alice",
        dir.join(format!("{tenant}_{ws}.snap")),
        vec![],
        &BTreeSet::new(),
    )
    .unwrap();
    rt
}

#[test]
fn s8_end_to_end_developmental_learning_naming_correction_and_isolation() {
    let dir = temp_dir("mm_e2e");
    let mut rt = open_rt(&dir, "t_a", "w_a");
    let cfg = MultimodalLearnerConfig::default();

    // 1. Unlabeled multimodal episode: novel visual + tone WAV + sensor delta (NO text label!).
    let obj_rgba = render_synthetic_rgba(32, 32, [20, 20, 20], [220, 40, 40], 1, 0, 1);
    let tone_wav = NativePerceptionCore
        .synthesize_text_wav("zorpa", 16_000, 220.0, 0.08)
        .unwrap();
    let o1 = MultimodalCycleLearner::observe_batch_fused(
        &mut rt,
        &MultimodalBatch {
            event_id: "s8-ep-1".into(),
            vision: Some(RawVisionStimulus {
                obs_id: "s8-v1".into(),
                source_id: "cam0".into(),
                acquisition_ms: 1_000,
                clock_domain: "mono".into(),
                width: 32,
                height: 32,
                rgba: obj_rgba.clone(),
            }),
            audio: Some(RawAudioStimulus {
                obs_id: "s8-a1".into(),
                source_id: "mic0".into(),
                acquisition_ms: 1_050,
                clock_domain: "mono".into(),
                wav_bytes: tone_wav.clone(),
            }),
            sensor: Some(RawSensorStimulus {
                sample: SensorSample {
                    sample_id: "s8-s1".into(),
                    sensor_id: "therm0".into(),
                    value: Some(42.5),
                    unit: "C".into(),
                    uncertainty: 0.2,
                    timestamp_ms: 1_020,
                    reference_frame: "body".into(),
                    calibration_rev: 1,
                },
                clock_domain: "mono".into(),
            }),
            ..Default::default()
        },
        &cfg,
        None,
    )
    .unwrap();
    assert!(!o1.replayed);
    let orig_cid = o1.concept_id.clone();

    // Self-generated output MUST be rejected (cannot reinforce its own beliefs).
    let self_err = MultimodalCycleLearner::observe_batch_fused(
        &mut rt,
        &MultimodalBatch {
            event_id: "s8-self-reject".into(),
            allowed_use: "self_output".into(),
            provenance: "self:speech_synth".into(),
            vision: Some(RawVisionStimulus {
                obs_id: "s8-v-self".into(),
                source_id: "cam0".into(),
                acquisition_ms: 1_500,
                clock_domain: "mono".into(),
                width: 32,
                height: 32,
                rgba: obj_rgba.clone(),
            }),
            ..Default::default()
        },
        &cfg,
        None,
    );
    assert!(self_err.is_err(), "self_output must not reinforce beliefs");

    // 2. Distractor sharing ONLY the sound but visually completely different -> separate identity!
    let dist_rgba = render_synthetic_rgba(32, 32, [240, 240, 20], [20, 40, 230], 2, 0, 2);
    let o_dist = MultimodalCycleLearner::observe_batch_fused(
        &mut rt,
        &MultimodalBatch {
            event_id: "s8-dist".into(),
            vision: Some(RawVisionStimulus {
                obs_id: "s8-v-dist".into(),
                source_id: "cam1".into(),
                acquisition_ms: 2_000,
                clock_domain: "mono".into(),
                width: 32,
                height: 32,
                rgba: dist_rgba,
            }),
            audio: Some(RawAudioStimulus {
                obs_id: "s8-a-dist".into(),
                source_id: "mic1".into(),
                acquisition_ms: 2_020,
                clock_domain: "mono".into(),
                wav_bytes: tone_wav,
            }),
            ..Default::default()
        },
        &cfg,
        None,
    )
    .unwrap();
    // Distractor either forms a separate concept or explicitly stays provisional/ambiguous.
    assert!(
        o_dist.concept_id != orig_cid || o_dist.ambiguous || o_dist.provisional,
        "distractor must stay distinct or flag ambiguity: orig={orig_cid} dist={o_dist:?}"
    );

    // 3. Delayed English + Sinhala naming attached to original entity!
    let (named_en, rep_en) = MultimodalCycleLearner::bind_delayed_name(
        &mut rt,
        &DelayedNamingEvent {
            event_id: "s8-name-en".into(),
            vision: RawVisionStimulus {
                obs_id: "s8-nv-en".into(),
                source_id: "tutor".into(),
                acquisition_ms: 3_000,
                clock_domain: "mono".into(),
                width: 32,
                height: 32,
                rgba: obj_rgba.clone(),
            },
            written_form: Some("red_block".into()),
            spoken_wav: None,
            language_tag: "en".into(),
            context_key: None,
            provenance: "tutor_label".into(),
        },
        &cfg,
    )
    .unwrap();
    assert!(!rep_en);
    assert_eq!(named_en, orig_cid);

    let (named_si, _) = MultimodalCycleLearner::bind_delayed_name(
        &mut rt,
        &DelayedNamingEvent {
            event_id: "s8-name-si".into(),
            vision: RawVisionStimulus {
                obs_id: "s8-nv-si".into(),
                source_id: "tutor".into(),
                acquisition_ms: 3_500,
                clock_domain: "mono".into(),
                width: 32,
                height: 32,
                rgba: obj_rgba.clone(),
            },
            written_form: Some("රතු_කැටය".into()),
            spoken_wav: None,
            language_tag: "si".into(),
            context_key: None,
            provenance: "tutor_label".into(),
        },
        &cfg,
    )
    .unwrap();
    assert_eq!(named_si, orig_cid);

    // Withheld-modality queries: vision-only and text-only (both EN and SI) resolve orig_cid;
    // unseen label abstains!
    let rv = rt.workspace().read_view();
    let q_vis = MultimodalCycleLearner::query_visual(&rv, "qv", &obj_rgba, 32, 32, &cfg).unwrap();
    assert_eq!(q_vis.concept_id.as_deref(), Some(orig_cid.as_str()));
    let q_en = MultimodalCycleLearner::query_text_only(&rv, "qe", "red_block", None).unwrap();
    assert_eq!(q_en.concept_id.as_deref(), Some(orig_cid.as_str()));
    let q_si = MultimodalCycleLearner::query_text_only(&rv, "qs", "රතු_කැටය", None).unwrap();
    assert_eq!(q_si.concept_id.as_deref(), Some(orig_cid.as_str()));
    let q_unk =
        MultimodalCycleLearner::query_text_only(&rv, "qu", "completely_unseen_label_z", None)
            .unwrap();
    assert!(q_unk.abstained);

    // Unrelated workspace cannot retrieve private concepts!
    let rt_other = open_rt(&dir, "t_b", "w_b");
    let q_iso = MultimodalCycleLearner::query_text_only(
        &rt_other.workspace().read_view(),
        "qiso",
        "රතු_කැටය",
        None,
    )
    .unwrap();
    assert!(q_iso.abstained);

    // Exact replay after naming does NOT teach twice (revision & hash unchanged!).
    let rev_before = rt.tx_revision().unwrap();
    let (_, replayed_en) = MultimodalCycleLearner::bind_delayed_name(
        &mut rt,
        &DelayedNamingEvent {
            event_id: "s8-name-en".into(),
            vision: RawVisionStimulus {
                obs_id: "s8-nv-en".into(),
                source_id: "tutor".into(),
                acquisition_ms: 3_000,
                clock_domain: "mono".into(),
                width: 32,
                height: 32,
                rgba: obj_rgba,
            },
            written_form: Some("red_block".into()),
            spoken_wav: None,
            language_tag: "en".into(),
            context_key: None,
            provenance: "tutor_label".into(),
        },
        &cfg,
    )
    .unwrap();
    assert!(replayed_en);
    assert_eq!(rt.tx_revision().unwrap(), rev_before);

    let _ = std::fs::remove_dir_all(&dir);
}

fn mk_sample(seq: u64, pts_ms: i64, cx: f64, cy: f64, interpolated: bool) -> TrackSample2D {
    TrackSample2D {
        pts_ms,
        frame_seq: seq,
        cx,
        cy,
        radius_px: 3.0,
        mean_rgb: [220.0, 20.0, 20.0],
        uncertainty_px: 0.5,
        interpolated,
        cut_epoch: 0,
        frame_digest: format!("dig-{seq}"),
    }
}

fn ade_fde(pred: &[(i64, f64, f64)], truth: &[(i64, f64, f64)]) -> (f64, f64) {
    let mut sum = 0.0;
    let mut fde = 0.0;
    for (p, t) in pred.iter().zip(truth.iter()) {
        let d = ((p.1 - t.1).powi(2) + (p.2 - t.2).powi(2)).sqrt();
        sum += d;
        fde = d;
    }
    (sum / (pred.len().max(1) as f64), fde)
}

#[test]
fn s8_decoder_vfr_native_pts_requires_ffmpeg_ffprobe() {
    let require_decoder = std::env::var("HBLLM_REQUIRE_FFMPEG_DECODER").as_deref() == Ok("1");
    let has_ffmpeg = Command::new("ffmpeg").arg("-version").output().is_ok();
    let has_ffprobe = Command::new("ffprobe").arg("-version").output().is_ok();
    if !has_ffmpeg || !has_ffprobe {
        assert!(
            !require_decoder,
            "HBLLM_REQUIRE_FFMPEG_DECODER=1 but ffmpeg={has_ffmpeg} ffprobe={has_ffprobe}"
        );
        eprintln!("SKIPPED_OPTIONAL_NO_FFMPEG_OR_FFPROBE: excluded from release proof");
        return;
    }
    let dir = temp_dir("vfr_pts");
    let mp4 = dir.join("vfr_test.mkv");
    // Synthesize a genuine uneven-interval variable-frame-rate clip: 0, 100ms, 300ms, 800ms.
    let st = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:s=16x16:d=1.0:r=10",
            "-vf",
            "setpts=if(eq(N\\,0)\\,0\\,if(eq(N\\,1)\\,0.1/TB\\,if(eq(N\\,2)\\,0.35/TB\\,0.8/TB)))",
            "-fps_mode",
            "passthrough",
            "-frames:v",
            "4",
            "-c:v",
            "libx264",
            "-bf",
            "0",
            "-pix_fmt",
            "yuv420p",
            &mp4.to_string_lossy(),
        ])
        .status()
        .expect("ffmpeg must start");
    assert!(
        st.success() && mp4.exists(),
        "ffmpeg clip generation failed: {st}"
    );

    // Independent ffprobe decoded-frame ground-truth timing (presentation order).
    let probe_out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=time_base:frame=pts",
            "-of",
            "json",
            &mp4.to_string_lossy(),
        ])
        .output()
        .expect("ffprobe must start");
    assert!(probe_out.status.success(), "ffprobe failed");
    let probe_json: serde_json::Value = serde_json::from_slice(&probe_out.stdout).unwrap();
    let tb_str = probe_json["streams"][0]["time_base"].as_str().unwrap();
    let (tb_n, tb_d) = tb_str.split_once('/').unwrap();
    let tick_ms = (tb_n.parse::<f64>().unwrap() * 1000.0) / tb_d.parse::<f64>().unwrap();
    let ref_pts_ms: Vec<i64> = probe_json["frames"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| (p["pts"].as_i64().unwrap() as f64 * tick_ms).round() as i64)
        .collect();
    assert_eq!(
        ref_pts_ms.len(),
        4,
        "expected 4 decoded VFR frames: {ref_pts_ms:?}"
    );

    let cancel = AtomicBool::new(false);
    let base_opts = StreamingDecodeOptions {
        fps: 10.0,
        max_frames: 16,
        width: 16,
        height: 16,
        max_decoded_bytes: 1024 * 1024,
        timeout_ms: 10_000,
        pts_offset_ms: 0,
        stream_id: "vfr-1".into(),
        source_clock: "media".into(),
    };
    let (pkt, usage) = decode_video_vfr_native(&mp4, None, None, &base_opts, &cancel).unwrap();
    assert!(!usage.resampling_applied);
    assert_eq!(pkt.frames.len(), ref_pts_ms.len());
    assert_eq!(usage.resample_map.len(), pkt.frames.len());
    let tol_ms = tick_ms.ceil().max(1.0) as i64;
    for (f, &exp_ms) in pkt.frames.iter().zip(ref_pts_ms.iter()) {
        assert!(
            (f.pts_ms - exp_ms).abs() <= tol_ms,
            "decoded pts {} deviated from ffprobe {} beyond 1 tick ({tol_ms}ms)",
            f.pts_ms,
            exp_ms
        );
    }
    let gaps: Vec<i64> = pkt
        .frames
        .windows(2)
        .map(|w| w[1].pts_ms - w[0].pts_ms)
        .collect();
    let min_gap = *gaps.iter().min().unwrap();
    let max_gap = *gaps.iter().max().unwrap();
    assert!(
        max_gap - min_gap >= 100,
        "VFR intervals must be genuinely uneven (constant-rate replacement must fail): gaps={gaps:?}"
    );

    // Offset check (+500ms) and truncation check (max_frames=2).
    let (pkt_off, _) = decode_video_vfr_native(
        &mp4,
        None,
        None,
        &StreamingDecodeOptions {
            pts_offset_ms: 500,
            ..base_opts.clone()
        },
        &cancel,
    )
    .unwrap();
    assert_eq!(pkt_off.frames[0].pts_ms, pkt.frames[0].pts_ms + 500);
    let (pkt_trunc, _) = decode_video_vfr_native(
        &mp4,
        None,
        None,
        &StreamingDecodeOptions {
            max_frames: 2,
            ..base_opts.clone()
        },
        &cancel,
    )
    .unwrap();
    assert_eq!(pkt_trunc.frames.len(), 2);

    // Item 5: keyframe_flags & source_pts_ticks recorded explicitly from ffprobe (no fake fallback).
    assert_eq!(usage.source_pts_ticks.len(), pkt.frames.len());
    assert!(usage.source_pts_ticks.iter().all(|t| t.is_some()));
    assert_eq!(usage.keyframe_flags.len(), pkt.frames.len());
    assert_eq!(usage.keyframe_flags[0], Some(true));

    // Item 5: pre-cancelled AtomicBool returns Cancelled cleanly; malformed file returns InvalidFrame!
    let pre_cancel = AtomicBool::new(true);
    let c_err = decode_video_vfr_native(&mp4, None, None, &base_opts, &pre_cancel).unwrap_err();
    assert!(
        matches!(
            c_err,
            hbllm_hcir_cognition::video_motion::VideoError::Cancelled
        ),
        "{c_err:?}"
    );
    let bad_file = dir.join("corrupt.mkv");
    std::fs::write(&bad_file, b"not a valid matroska stream").unwrap();
    let m_err = decode_video_vfr_native(&bad_file, None, None, &base_opts, &cancel).unwrap_err();
    assert!(
        matches!(
            m_err,
            hbllm_hcir_cognition::video_motion::VideoError::InvalidFrame(_)
        ),
        "{m_err:?}"
    );

    // Item 5: Two-video-track MKV (track 0 red, track 1 blue, nonzero start offset via -itsoffset).
    let two_track = dir.join("two_tracks.mkv");
    let st2 = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:s=16x16:d=0.4:r=10",
            "-itsoffset",
            "0.5",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=16x16:d=0.4:r=10",
            "-map",
            "0:v:0",
            "-map",
            "1:v:0",
            "-c:v",
            "libx264",
            "-bf",
            "0",
            "-pix_fmt",
            "yuv420p",
            &two_track.to_string_lossy(),
        ])
        .status()
        .expect("ffmpeg two-track mux must start");
    assert!(
        st2.success() && two_track.exists(),
        "two-track mux failed: {st2}"
    );
    let (trk1_pkt, trk1_usage) = decode_video_vfr_native_stream(
        &two_track,
        None,
        None,
        1,
        &StreamingDecodeOptions {
            max_frames: 2,
            ..base_opts
        },
        &cancel,
    )
    .unwrap();
    assert_eq!(trk1_pkt.frames.len(), 2);
    // Track 1 is blue (b > r) and starts near +500ms!
    let px = &trk1_pkt.frames[0].rgba;
    assert!(
        px[2] > px[0],
        "expected stream_index=1 (blue track), got RGB=({},{},{})",
        px[0],
        px[1],
        px[2]
    );
    assert!(
        trk1_pkt.frames[0].pts_ms >= 400,
        "expected nonzero start time >= 400ms on track 1, got {}",
        trk1_pkt.frames[0].pts_ms
    );
    assert!(trk1_usage.source_pts_ticks.iter().all(|t| t.is_some()));

    println!(
        "s8_decoder_vfr: evidence_class=decoded_video_evidence frames={} gaps_ms={:?} tick_ms={:.3} trk1_start_ms={}",
        pkt.frames.len(),
        gaps,
        tick_ms,
        trk1_pkt.frames[0].pts_ms
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn s8_production_prefix_predictor_vs_baselines_turning_and_occlusion() {
    // Call the REAL production Rust `predict_track_suffix` twice on identical prefix +
    // completely different withheld suffixes -> outputs MUST be bit-for-bit identical!
    let prefix = vec![
        mk_sample(0, 0, 10.0, 5.0, false),
        mk_sample(1, 250, 15.0, 5.0, false),
        mk_sample(2, 500, 20.0, 5.0, false),
        mk_sample(3, 750, 25.0, 5.0, false),
    ];
    let future_pts = [1000i64, 1250, 1500];
    let truth_linear = vec![(1000, 30.0, 5.0), (1250, 35.0, 5.0), (1500, 40.0, 5.0)];
    let truth_turn = vec![(1000, 30.0, 8.0), (1250, 32.0, 15.0), (1500, 30.0, 25.0)];

    let mut combined_a = prefix.clone();
    combined_a.extend(
        truth_linear
            .iter()
            .enumerate()
            .map(|(i, &(t, x, y))| mk_sample(4 + i as u64, t, x, y, false)),
    );
    let mut combined_b = prefix.clone();
    combined_b.extend(
        truth_turn
            .iter()
            .enumerate()
            .map(|(i, &(t, x, y))| mk_sample(4 + i as u64, t, x, y, false)),
    );
    let pred_a = predict_track_suffix(&combined_a, prefix.len(), &future_pts, 0.5, 0.5).unwrap();
    let pred_b = predict_track_suffix(&combined_b, prefix.len(), &future_pts, 0.5, 0.5).unwrap();
    assert_eq!(
        pred_a, pred_b,
        "production predict_track_suffix MUST be invariant to withheld suffix"
    );

    let p0 = prefix.first().unwrap();
    let p_last = prefix.last().unwrap();
    let dt_prefix = (p_last.pts_ms - p0.pts_ms) as f64;
    let cv_vx = (p_last.cx - p0.cx) / dt_prefix;
    let cv_vy = (p_last.cy - p0.cy) / dt_prefix;
    let last_pos: Vec<(i64, f64, f64)> = future_pts
        .iter()
        .map(|&t| (t, p_last.cx, p_last.cy))
        .collect();
    let cv_base: Vec<(i64, f64, f64)> = future_pts
        .iter()
        .map(|&t| {
            let dt = (t - p_last.pts_ms) as f64;
            (t, p_last.cx + cv_vx * dt, p_last.cy + cv_vy * dt)
        })
        .collect();
    let (prod_lin_ade, prod_lin_fde) = ade_fde(&pred_a, &truth_linear);
    let (last_lin_ade, last_lin_fde) = ade_fde(&last_pos, &truth_linear);
    let (cv_lin_ade, cv_lin_fde) = ade_fde(&cv_base, &truth_linear);
    let (prod_turn_ade, prod_turn_fde) = ade_fde(&pred_b, &truth_turn);
    let (last_turn_ade, last_turn_fde) = ade_fde(&last_pos, &truth_turn);
    let (cv_turn_ade, cv_turn_fde) = ade_fde(&cv_base, &truth_turn);
    let eval_prod =
        evaluate_prefix_forecast(&pred_a, &truth_linear, 0.0, 0.0, 0.5, false, 10.0, 1.0).unwrap();
    assert!(
        prod_lin_ade < last_lin_ade,
        "production predictor ADE ({prod_lin_ade}) must beat last-position ({last_lin_ade}) on linear motion"
    );
    assert!(eval_prod.pos_error_px.is_finite());

    // Occluded prefixes (fewer than 2 measured samples) -> count actual abstentions!
    let occlusion_cases = vec![
        vec![
            mk_sample(0, 0, 10.0, 5.0, false),
            mk_sample(1, 250, 15.0, 5.0, true),
            mk_sample(2, 500, 20.0, 5.0, true),
        ],
        vec![
            mk_sample(0, 0, 10.0, 5.0, true),
            mk_sample(1, 250, 15.0, 5.0, true),
        ],
    ];
    let mut abstentions_occluded = 0usize;
    for case in &occlusion_cases {
        if predict_track_suffix(case, case.len(), &future_pts, 0.5, 0.5).is_err() {
            abstentions_occluded += 1;
        }
    }
    assert_eq!(
        abstentions_occluded,
        occlusion_cases.len(),
        "every occluded prefix with <2 measured samples must abstain"
    );
    let measured_horizon_ms = future_pts.last().unwrap() - prefix.last().unwrap().pts_ms;
    let coverage_num = pred_a.len();
    let coverage_den = future_pts.len();
    let coverage_ratio = (coverage_num as f64) / (coverage_den.max(1) as f64);
    let max_lin_prod_ade = 1.0_f64;
    let min_coverage_ratio = 1.0_f64;
    assert!(prod_lin_ade <= max_lin_prod_ade);
    assert!(coverage_ratio >= min_coverage_ratio);
    let eval_json = serde_json::json!({
        "evidence_class": "synthetic_track_evaluation",
        "recorded_data_status": "BLOCKED_NO_AUTHORIZED_DATASET",
        "horizon_ms": measured_horizon_ms,
        "coverage_predicted": coverage_num,
        "coverage_total": coverage_den,
        "coverage_ratio": coverage_ratio,
        "occlusion_cases_total": occlusion_cases.len(),
        "abstentions_occluded": abstentions_occluded,
        "thresholds": {
            "max_linear_prod_ade": max_lin_prod_ade,
            "min_coverage_ratio": min_coverage_ratio,
            "require_all_occluded_abstain": true,
        },
        "linear": {
            "prod_ade": prod_lin_ade,
            "prod_fde": prod_lin_fde,
            "last_pos_ade": last_lin_ade,
            "last_pos_fde": last_lin_fde,
            "cv_ade": cv_lin_ade,
            "cv_fde": cv_lin_fde,
        },
        "turning": {
            "prod_ade": prod_turn_ade,
            "prod_fde": prod_turn_fde,
            "last_pos_ade": last_turn_ade,
            "last_pos_fde": last_turn_fde,
            "cv_ade": cv_turn_ade,
            "cv_fde": cv_turn_fde,
        },
    });
    println!("s8_prefix_eval_json: {eval_json}");
}

#[test]
fn s8_ten_times_replay_window_concurrent_long_stream() {
    let dir = temp_dir("10x_stream");
    let mut rt_a = open_rt(&dir, "t_s8", "w_a");
    let mut rt_b = open_rt(&dir, "t_s8", "w_b");
    let sess = VideoStreamSession::new(VideoStreamConfig {
        max_buffered_frames: 1024,
        ..Default::default()
    });
    let frame = |seq: u64| VideoFramePixel {
        frame_seq: seq,
        pts_ms: (seq as i64) * 33,
        width: 4,
        height: 4,
        rgba: vec![(seq % 250) as u8; 4 * 4 * 4],
        discontinuity: false,
        keyframe: seq.is_multiple_of(30),
        ..Default::default()
    };
    let total = MAX_RETAINED_STREAM_SEQ * 10;
    let t0 = Instant::now();
    // Run 10x replay window across 2 isolated streams concurrently on separate WorkspaceRuntimes.
    let h_a = std::thread::spawn(move || {
        let mut seq = 0usize;
        while seq < total {
            let end = (seq + 1024).min(total);
            let frames: Vec<_> = (seq..end).map(|i| frame(i as u64)).collect();
            sess.ingest_clip(
                &mut rt_a,
                &VideoClipPacket {
                    stream_id: "long-a".into(),
                    frames,
                    max_frames: 1024,
                    finalize_stream: false,
                    ..Default::default()
                },
                None,
            )
            .unwrap();
            seq = end;
        }
        get_stream_state(&rt_a, "long-a").unwrap().unwrap()
    });
    let sess_b = VideoStreamSession::new(VideoStreamConfig {
        max_buffered_frames: 1024,
        ..Default::default()
    });
    let h_b = std::thread::spawn(move || {
        let mut seq = 0usize;
        let sub_total = MAX_RETAINED_STREAM_SEQ + 1024;
        while seq < sub_total {
            let end = (seq + 1024).min(sub_total);
            let frames: Vec<_> = (seq..end).map(|i| frame(i as u64)).collect();
            sess_b
                .ingest_clip(
                    &mut rt_b,
                    &VideoClipPacket {
                        stream_id: "long-b".into(),
                        frames,
                        max_frames: 1024,
                        finalize_stream: false,
                        ..Default::default()
                    },
                    None,
                )
                .unwrap();
            seq = end;
        }
        get_stream_state(&rt_b, "long-b").unwrap().unwrap()
    });
    let st_a = h_a.join().unwrap();
    let st_b = h_b.join().unwrap();
    let elapsed_ms = t0.elapsed().as_millis();
    let fps = (total + MAX_RETAINED_STREAM_SEQ + 1024) as f64 / (elapsed_ms.max(1) as f64 / 1000.0);
    let state_bytes_a = serde_json::to_vec(&st_a).unwrap().len();
    println!(
        "s8_10x_stream: total_frames={} elapsed_ms={} throughput_fps={:.1} retained_a={} state_bytes_a={} floor_a={:?}",
        total + MAX_RETAINED_STREAM_SEQ + 1024,
        elapsed_ms,
        fps,
        st_a.seq_to_digest.len(),
        state_bytes_a,
        st_a.replay_floor_seq
    );
    assert!(st_a.seq_to_digest.len() <= MAX_RETAINED_STREAM_SEQ);
    assert!(st_b.seq_to_digest.len() <= MAX_RETAINED_STREAM_SEQ);
    assert!(st_a.replay_floor_seq.is_some());

    // Reopen stream A and verify evicted sequence returns replay_too_old AND changed-payload
    // retry of an in-window sequence rejects cleanly!
    let mut rt_a2 = open_rt(&dir, "t_s8", "w_a");
    let sess_r = VideoStreamSession::new(VideoStreamConfig {
        max_buffered_frames: 1024,
        ..Default::default()
    });
    let floor = st_a.replay_floor_seq.unwrap();
    assert!(floor > 0);
    let err = sess_r
        .ingest_clip(
            &mut rt_a2,
            &VideoClipPacket {
                stream_id: "long-a".into(),
                frames: vec![frame(floor - 1)],
                max_frames: 1024,
                ..Default::default()
            },
            None,
        )
        .unwrap_err();
    assert!(format!("{err:?}").contains("replay_too_old"), "{err:?}");
    let mut bad_frame = frame(floor);
    bad_frame.rgba.fill(123);
    let conflict_err = sess_r
        .ingest_clip(
            &mut rt_a2,
            &VideoClipPacket {
                stream_id: "long-a".into(),
                frames: vec![bad_frame],
                max_frames: 1024,
                ..Default::default()
            },
            None,
        )
        .unwrap_err();
    assert!(
        matches!(
            conflict_err,
            hbllm_hcir_cognition::video_motion::VideoError::Conflict(_)
        ),
        "changed-payload retry in window must reject with Conflict: {conflict_err:?}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a10_a11_a12_resampled_decode_exact_pts_stream_and_keyframes() {
    let require = std::env::var("HBLLM_REQUIRE_FFMPEG_DECODER").as_deref() == Ok("1");
    let ffmpeg_ok = Command::new("ffmpeg")
        .arg("-version")
        .output()
        .is_ok_and(|o| o.status.success());
    let ffprobe_ok = Command::new("ffprobe")
        .arg("-version")
        .output()
        .is_ok_and(|o| o.status.success());
    if !ffmpeg_ok || !ffprobe_ok {
        assert!(
            !require,
            "HBLLM_REQUIRE_FFMPEG_DECODER=1 but ffmpeg/ffprobe missing"
        );
        return;
    }

    let dir = temp_dir("a10_a12");
    // A10 & A12: 60 fps FFV1 clip where red channel literally encodes source frame index 0..60.
    let raw_path = dir.join("frames.rgba");
    let mut raw = Vec::with_capacity(60 * 16 * 16 * 4);
    for i in 0..60u8 {
        for _ in 0..(16 * 16) {
            raw.extend_from_slice(&[i, 0, 0, 255]);
        }
    }
    std::fs::write(&raw_path, &raw).unwrap();
    let clip_path = dir.join("downsample.mkv");
    let st = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-s",
            "16x16",
            "-r",
            "60",
            "-i",
            &raw_path.to_string_lossy(),
            "-c:v",
            "ffv1",
            "-g",
            "12",
            &clip_path.to_string_lossy(),
        ])
        .status()
        .unwrap();
    assert!(st.success());

    let opts = StreamingDecodeOptions {
        fps: 5.0,
        max_frames: 5,
        width: 16,
        height: 16,
        max_decoded_bytes: 16 * 16 * 4 * 16,
        timeout_ms: 15_000,
        pts_offset_ms: 0,
        stream_id: "ds-0".into(),
        source_clock: "media_pts".into(),
    };
    let cancel = AtomicBool::new(false);
    let (pkt, usage) =
        decode_video_streaming_for_stream(&clip_path, None, 0, &opts, &cancel).unwrap();
    assert_eq!(pkt.frames.len(), 5);
    assert_eq!(usage.resample_map.len(), 5);
    // Verify EVERY pixel-identified frame index matches its exact probed source PTS tick & keyframe flag!
    for (frame, &(seq, tick)) in pkt.frames.iter().zip(usage.resample_map.iter()) {
        assert_eq!(frame.frame_seq, seq);
        let src_idx = frame.rgba[0] as usize;
        assert_eq!(
            usage.source_pts_ticks[src_idx],
            Some(tick),
            "output frame {seq} (pixel={src_idx}) mapped to wrong source tick {tick}"
        );
        assert_eq!(
            Some(frame.keyframe),
            usage.keyframe_flags[src_idx],
            "output frame {seq} (pixel={src_idx}) keyframe mismatch"
        );
    }

    // A11: Two-track MKV where stream 1 (blue) is marked default and stream 0 (red) is non-default.
    let two_path = dir.join("two_tracks.mkv");
    let st2 = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=red:size=16x16:rate=5:duration=1",
            "-f",
            "lavfi",
            "-i",
            "color=blue:size=16x16:rate=5:duration=1",
            "-map",
            "0:v",
            "-map",
            "1:v",
            "-c:v",
            "ffv1",
            "-disposition:v:0",
            "0",
            "-disposition:v:1",
            "default",
            &two_path.to_string_lossy(),
        ])
        .status()
        .unwrap();
    assert!(st2.success());

    let (pkt0, _) = decode_video_streaming_for_stream(&two_path, None, 0, &opts, &cancel).unwrap();
    let (pkt1, _) = decode_video_streaming_for_stream(&two_path, None, 1, &opts, &cancel).unwrap();
    assert!(
        pkt0.frames[0].rgba[0] > 200 && pkt0.frames[0].rgba[2] < 50,
        "stream 0 must be red, got {:?}",
        &pkt0.frames[0].rgba[..4]
    );
    assert!(
        pkt1.frames[0].rgba[2] > 200 && pkt1.frames[0].rgba[0] < 50,
        "stream 1 must be blue, got {:?}",
        &pkt1.frames[0].rgba[..4]
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn section4_timing_limits_255_256_257_long_probe_and_unknown_timing_gate() {
    use hbllm_hcir_cognition::{
        decode_video_streaming_with_mode, KeyframeState, TimingQuality, VideoSamplingMode,
    };

    if !Command::new("ffmpeg")
        .arg("-version")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
    {
        if std::env::var("HBLLM_REQUIRE_FFMPEG_DECODER").as_deref() == Ok("1") {
            panic!("ffmpeg required when HBLLM_REQUIRE_FFMPEG_DECODER=1");
        }
        return;
    }

    let dir = temp_dir("sec4_timing");
    let cancel = AtomicBool::new(false);

    // 1. FFmpeg lavfi testsrc2 16x16 FFV1 Matroska @ 2 fps, 1s -> 10 fps across limits 255, 256, 257.
    let clip_2fps = dir.join("testsrc2_2fps.mkv");
    let st = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=16x16:rate=2:duration=1",
            "-c:v",
            "ffv1",
            &clip_2fps.to_string_lossy(),
        ])
        .status()
        .unwrap();
    assert!(st.success());

    let mut uniq_pts_by_lim = Vec::new();
    let mut cfr_pts_by_lim = Vec::new();
    for lim in [255usize, 256, 257] {
        let opts = StreamingDecodeOptions {
            fps: 10.0,
            max_frames: lim,
            width: 16,
            height: 16,
            max_decoded_bytes: 16 * 16 * 4 * 64,
            timeout_ms: 15_000,
            pts_offset_ms: 0,
            stream_id: format!("u-{lim}"),
            source_clock: "media_pts".into(),
        };
        let (pkt_u, usage_u) = decode_video_streaming_with_mode(
            &clip_2fps,
            None,
            0,
            VideoSamplingMode::UniqueObservations,
            &opts,
            &cancel,
        )
        .unwrap();
        assert_eq!(pkt_u.timing_quality, TimingQuality::ExactRational);
        assert!(pkt_u.coverage_complete);
        assert_eq!(pkt_u.frames.len(), 2);
        assert_eq!(usage_u.resample_map.len(), 2);
        assert!(pkt_u
            .frames
            .iter()
            .all(|f| f.duplicate_of_source_index.is_none()));
        assert!(pkt_u.frames.iter().all(|f| f.source_frame_index.is_some()));
        assert!(pkt_u.frames.iter().all(|f| f.source_pts_tick.is_some()));
        assert!(pkt_u
            .frames
            .iter()
            .all(|f| f.keyframe_state != KeyframeState::Unknown));
        uniq_pts_by_lim.push(pkt_u.frames.iter().map(|f| f.pts_ms).collect::<Vec<_>>());

        let (pkt_c, usage_c) = decode_video_streaming_with_mode(
            &clip_2fps,
            None,
            0,
            VideoSamplingMode::ConstantRatePresentation,
            &opts,
            &cancel,
        )
        .unwrap();
        assert_eq!(usage_c.resample_map.len(), pkt_c.frames.len());
        assert!(pkt_c.duration_known, "testsrc2 2fps 1s has known duration");
        assert_eq!(pkt_c.frames.len(), 10, "exact 10 fps CFR timeline expected");
        assert_eq!(
            pkt_c.frames.iter().map(|f| f.pts_ms).collect::<Vec<_>>(),
            vec![0, 100, 200, 300, 400, 500, 600, 700, 800, 900],
            "CFR presentation timestamps must be distinct 0..=900ms"
        );
        assert_eq!(
            pkt_c
                .frames
                .iter()
                .map(|f| f.source_pts_ms)
                .collect::<Vec<_>>(),
            vec![
                Some(0),
                Some(0),
                Some(0),
                Some(0),
                Some(0),
                Some(500),
                Some(500),
                Some(500),
                Some(500),
                Some(500)
            ],
            "source_pts_ms must stay bound to the held unique source frame"
        );
        let uniq_evidence_count = pkt_c
            .frames
            .iter()
            .filter(|f| f.counts_as_unique_evidence())
            .count();
        assert_eq!(
            uniq_evidence_count, 2,
            "repeated CFR frames must NOT multiply unique evidence"
        );
        // Pixel-marker identity: frames 0..5 must have exact bytes of unique frame 0;
        // frames 5..10 must have exact bytes of unique frame 1!
        for i in 0..5 {
            assert_eq!(pkt_c.frames[i].rgba, pkt_u.frames[0].rgba);
            assert_eq!(pkt_c.frames[i].source_frame_index, Some(0));
        }
        for i in 5..10 {
            assert_eq!(pkt_c.frames[i].rgba, pkt_u.frames[1].rgba);
            assert_eq!(pkt_c.frames[i].source_frame_index, Some(1));
        }
        assert_eq!(
            usage_c.peak_buffer_bytes,
            usage_c.scratch_buffer_bytes
                + usage_c.retained_frame_bytes
                + usage_c.map_overhead_bytes
        );
        cfr_pts_by_lim.push(pkt_c.frames.iter().map(|f| f.pts_ms).collect::<Vec<_>>());
    }
    assert_eq!(uniq_pts_by_lim[0], vec![0, 500]);
    assert_eq!(uniq_pts_by_lim[0], uniq_pts_by_lim[1]);
    assert_eq!(uniq_pts_by_lim[1], uniq_pts_by_lim[2]);
    assert_eq!(cfr_pts_by_lim[0], cfr_pts_by_lim[1]);
    assert_eq!(cfr_pts_by_lim[1], cfr_pts_by_lim[2]);

    // 1b. Shared retained-memory budget rejects CFR expansion before cloning when only 2 unique frames fit!
    let tight_opts = StreamingDecodeOptions {
        fps: 10.0,
        max_frames: 256,
        width: 16,
        height: 16,
        max_decoded_bytes: 16 * 16 * 4 * 4, // fits 2 unique + scratch, NOT 10 expanded frames + scratch
        timeout_ms: 15_000,
        pts_offset_ms: 0,
        stream_id: "tight-cfr".into(),
        source_clock: "media_pts".into(),
    };
    let tight_err = decode_video_streaming_with_mode(
        &clip_2fps,
        None,
        0,
        VideoSamplingMode::ConstantRatePresentation,
        &tight_opts,
        &cancel,
    )
    .unwrap_err();
    assert!(
        matches!(tight_err, VideoError::LimitExceeded(_)),
        "expected LimitExceeded on presentation expansion overflow, got {tight_err:?}"
    );

    // 1c. Frame digest v2 distinguishes identical pixels + rounded pts_ms with differing source metadata!
    let base_f = VideoFramePixel {
        pts_ms: 100,
        frame_seq: 1,
        keyframe: false,
        discontinuity: false,
        width: 2,
        height: 2,
        rgba: vec![9u8; 16],
        source_ordinal: Some(0),
        source_frame_index: Some(0),
        source_pts_tick: Some(100),
        source_pts_ms: Some(0),
        pts_offset_ms: 0,
        keyframe_state: KeyframeState::KnownFalse,
        timing_quality: TimingQuality::ExactRational,
        duplicate_of_source_index: None,
    };
    let mut d_ord = base_f.clone();
    d_ord.source_ordinal = Some(1);
    let mut d_idx = base_f.clone();
    d_idx.source_frame_index = Some(2);
    let mut d_tick = base_f.clone();
    d_tick.source_pts_tick = Some(101);
    let mut d_kf = base_f.clone();
    d_kf.keyframe_state = KeyframeState::Unknown;
    let mut d_tq = base_f.clone();
    d_tq.timing_quality = TimingQuality::Unknown;
    let mut d_dup = base_f.clone();
    d_dup.duplicate_of_source_index = Some(0);
    for other in [d_ord, d_idx, d_tick, d_kf, d_tq, d_dup] {
        assert_ne!(base_f.digest(), other.digest());
    }

    // 1d. Nonzero pts_offset_ms shifts both presentation pts_ms and source_pts_ms cleanly,
    //     and fractional fps (2.5 fps) stays prefix-stable across limits.
    let off_opts = StreamingDecodeOptions {
        fps: 2.5,
        max_frames: 16,
        width: 16,
        height: 16,
        max_decoded_bytes: 16 * 16 * 4 * 64,
        timeout_ms: 15_000,
        pts_offset_ms: 1_000,
        stream_id: "off-25".into(),
        source_clock: "media_pts".into(),
    };
    let (pkt_off, _) = decode_video_streaming_with_mode(
        &clip_2fps,
        None,
        0,
        VideoSamplingMode::ConstantRatePresentation,
        &off_opts,
        &cancel,
    )
    .unwrap();
    assert_eq!(
        pkt_off.frames.iter().map(|f| f.pts_ms).collect::<Vec<_>>(),
        vec![1000, 1400, 1800]
    );
    assert_eq!(
        pkt_off
            .frames
            .iter()
            .map(|f| f.source_pts_ms)
            .collect::<Vec<_>>(),
        vec![Some(1000), Some(1000), Some(1500)]
    );

    // 2. 60 fps, 10s @ 0.5 fps limit 5 -> full duration coverage [0, 2000, 4000, 6000, 8000]!
    let clip_10s = dir.join("clip_60fps_10s.mkv");
    let st_10 = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=16x16:rate=60:duration=10",
            "-c:v",
            "ffv1",
            "-g",
            "30",
            &clip_10s.to_string_lossy(),
        ])
        .status()
        .unwrap();
    assert!(st_10.success());
    let opts_10s = StreamingDecodeOptions {
        fps: 0.5,
        max_frames: 5,
        width: 16,
        height: 16,
        max_decoded_bytes: 16 * 16 * 4 * 16,
        timeout_ms: 20_000,
        pts_offset_ms: 0,
        stream_id: "long-10s".into(),
        source_clock: "media_pts".into(),
    };
    let (pkt_10s, usage_10s) =
        decode_video_streaming_for_stream(&clip_10s, None, 0, &opts_10s, &cancel).unwrap();
    assert!(pkt_10s.coverage_complete);
    assert_eq!(usage_10s.resample_map.len(), 5);
    assert_eq!(
        pkt_10s.frames.iter().map(|f| f.pts_ms).collect::<Vec<_>>(),
        vec![0, 2000, 4000, 6000, 8000]
    );

    // 3. Unknown timing blocks precision motion fusion in ingest_clip!
    let mut rt = open_rt(&dir.join("rt_unk"), "t_sec4", "ws_sec4");
    let sess = VideoStreamSession::new(VideoStreamConfig::default());
    let mut unk_pkt = pkt_10s.clone();
    unk_pkt.stream_id = "unk-stream".into();
    unk_pkt.timing_quality = TimingQuality::Unknown;
    unk_pkt.frames[0].timing_quality = TimingQuality::Unknown;
    unk_pkt.frames[0].keyframe_state = KeyframeState::Unknown;
    let err = sess.ingest_clip(&mut rt, &unk_pkt, None).unwrap_err();
    assert!(
        format!("{err:?}").contains("timing_unknown"),
        "expected timing_unknown block, got {err:?}"
    );

    // 4. Absent stream 9 reports timing_quality == Unknown (or error) and NEVER fabricates keyframe=true!
    let absent_res = decode_video_streaming_for_stream(&clip_2fps, None, 9, &opts_10s, &cancel);
    assert!(absent_res.is_err());

    // 5. Gap / missing middle PTS: frames at 0ms (red), 1000ms (blue), 1200ms (blue), duration=200ms.
    //    CFR @ 5fps emits [0,200,400,600,800,1000,1200] holding red across the missing middle and
    //    switching to blue at 1000ms with exactly 3 unique source observations!
    let clip_gap = dir.join("gap_0_1000_1200.mkv");
    let st_gap = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:s=16x16:r=5:d=1.0",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=16x16:r=5:d=0.6",
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0,select='eq(n,0)+eq(n,5)+eq(n,6)'[v]",
            "-map",
            "[v]",
            "-vsync",
            "vfr",
            "-c:v",
            "ffv1",
            &clip_gap.to_string_lossy(),
        ])
        .status()
        .unwrap();
    assert!(st_gap.success());
    let gap_opts = StreamingDecodeOptions {
        fps: 5.0,
        max_frames: 16,
        width: 16,
        height: 16,
        max_decoded_bytes: 16 * 16 * 4 * 64,
        timeout_ms: 15_000,
        pts_offset_ms: 0,
        stream_id: "gap".into(),
        source_clock: "media_pts".into(),
    };
    let (pkt_gap, _) = decode_video_streaming_with_mode(
        &clip_gap,
        None,
        0,
        VideoSamplingMode::ConstantRatePresentation,
        &gap_opts,
        &cancel,
    )
    .unwrap();
    assert_eq!(
        pkt_gap.frames.iter().map(|f| f.pts_ms).collect::<Vec<_>>(),
        vec![0, 200, 400, 600, 800, 1000, 1200]
    );
    assert_eq!(
        pkt_gap
            .frames
            .iter()
            .map(|f| f.source_pts_ms)
            .collect::<Vec<_>>(),
        vec![
            Some(0),
            Some(0),
            Some(0),
            Some(0),
            Some(0),
            Some(1000),
            Some(1200),
        ]
    );
    assert_eq!(
        pkt_gap
            .frames
            .iter()
            .filter(|f| f.counts_as_unique_evidence())
            .count(),
        3
    );
    for i in 0..5 {
        assert!(
            pkt_gap.frames[i].rgba[0] > pkt_gap.frames[i].rgba[2],
            "t={} must be red",
            i * 200
        );
    }
    assert!(
        pkt_gap.frames[5].rgba[2] > pkt_gap.frames[5].rgba[0],
        "t=1000 must be blue"
    );
    assert!(
        pkt_gap.frames[6].rgba[2] > pkt_gap.frames[6].rgba[0],
        "t=1200 must be blue"
    );

    // 6. Multiple video tracks stay separated by stream index & pixel markers.
    let clip_multi = dir.join("multi_track.mkv");
    let st_mt = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=green:s=16x16:r=2:d=1",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=16x16:r=2:d=1",
            "-map",
            "0:v",
            "-map",
            "1:v",
            "-c:v",
            "ffv1",
            &clip_multi.to_string_lossy(),
        ])
        .status()
        .unwrap();
    assert!(st_mt.success());
    let mt_opts = StreamingDecodeOptions {
        fps: 2.0,
        max_frames: 8,
        width: 16,
        height: 16,
        max_decoded_bytes: 16 * 16 * 4 * 16,
        timeout_ms: 15_000,
        pts_offset_ms: 0,
        stream_id: "mt".into(),
        source_clock: "media_pts".into(),
    };
    let (mt0, _) =
        decode_video_streaming_for_stream(&clip_multi, None, 0, &mt_opts, &cancel).unwrap();
    let (mt1, _) =
        decode_video_streaming_for_stream(&clip_multi, None, 1, &mt_opts, &cancel).unwrap();
    assert!(
        mt0.frames[0].rgba[1] > mt0.frames[0].rgba[2],
        "track 0 must be green"
    );
    assert!(
        mt1.frames[0].rgba[2] > mt1.frames[0].rgba[1],
        "track 1 must be blue"
    );

    // 7. Pre-set cancellation fails fast with VideoError::Cancelled.
    let cancel_now = AtomicBool::new(true);
    let cancel_err = decode_video_streaming_with_mode(
        &clip_2fps,
        None,
        0,
        VideoSamplingMode::ConstantRatePresentation,
        &off_opts,
        &cancel_now,
    )
    .unwrap_err();
    assert!(
        matches!(cancel_err, VideoError::Cancelled),
        "expected Cancelled, got {cancel_err:?}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
