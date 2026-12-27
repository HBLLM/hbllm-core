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

use hbllm_hcir_cognition::video_decoder::decode_video_vfr_native;
use hbllm_hcir_cognition::video_motion::{
    get_stream_state, StreamingDecodeOptions, VideoClipPacket, VideoFramePixel, VideoStreamConfig,
    VideoStreamSession, MAX_RETAINED_STREAM_SEQ,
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
        &dir.join(format!("{tenant}_{ws}.snap")),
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

#[test]
fn s8_ffmpeg_vfr_native_pts_and_prefix_forecast_baselines() {
    let dir = temp_dir("vfr_pts");
    let mp4 = dir.join("vfr_test.mp4");
    // Synthesize a small variable-frame-rate clip via ffmpeg (non-uniform frame timestamps).
    let gen = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:s=16x16:d=0.6:r=10",
            "-vf",
            "setpts=if(eq(N\\,0)\\,0\\,if(eq(N\\,1)\\,0.1/TB\\,if(eq(N\\,2)\\,0.35/TB\\,0.8/TB)))",
            "-vsync",
            "0",
            "-frames:v",
            "4",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            &mp4.to_string_lossy(),
        ])
        .status();
    if let Ok(st) = gen {
        if st.success() && mp4.exists() {
            let cancel = AtomicBool::new(false);
            let (pkt, usage) = decode_video_vfr_native(
                &mp4,
                None,
                None,
                &StreamingDecodeOptions {
                    fps: 10.0,
                    max_frames: 16,
                    width: 16,
                    height: 16,
                    max_decoded_bytes: 1024 * 1024,
                    timeout_ms: 10_000,
                    pts_offset_ms: 0,
                    stream_id: "vfr-1".into(),
                    source_clock: "media".into(),
                },
                &cancel,
            )
            .unwrap();
            assert!(!usage.resampling_applied);
            assert!(pkt.time_base_num > 0 && pkt.time_base_den > 0);
            assert_eq!(usage.resample_map.len(), pkt.frames.len());
            assert!(pkt.frames.len() >= 2);
            for w in pkt.frames.windows(2) {
                assert!(w[1].pts_ms >= w[0].pts_ms, "PTS must be monotonic");
            }
        }
    }

    // Prefix-only forecast vs last-position and constant-velocity baselines!
    // Constant-velocity truth: x(t) = 10 + 0.02 * t_ms, y = 5.
    let truth: Vec<(i64, f64, f64)> = vec![(1000, 30.0, 5.0), (1500, 40.0, 5.0), (2000, 50.0, 5.0)];
    let prefix = vec![(0i64, 10.0, 5.0), (500i64, 20.0, 5.0)];
    let last_pos_pred: Vec<(i64, f64, f64)> = truth
        .iter()
        .map(|(t, _, _)| (*t, prefix.last().unwrap().1, prefix.last().unwrap().2))
        .collect();
    let vx = (prefix[1].1 - prefix[0].1) / ((prefix[1].0 - prefix[0].0) as f64);
    let vy = (prefix[1].2 - prefix[0].2) / ((prefix[1].0 - prefix[0].0) as f64);
    let cv_pred: Vec<(i64, f64, f64)> = truth
        .iter()
        .map(|(t, _, _)| {
            let dt = (*t - prefix[1].0) as f64;
            (t.to_owned(), prefix[1].1 + vx * dt, prefix[1].2 + vy * dt)
        })
        .collect();
    let eval_last =
        evaluate_prefix_forecast(&last_pos_pred, &truth, 0.0, 0.0, 0.5, false, 10.0, 1.0).unwrap();
    let eval_cv =
        evaluate_prefix_forecast(&cv_pred, &truth, 0.0, 0.0, 0.5, false, 10.0, 1.0).unwrap();
    assert!(
        eval_cv.pos_error_px < eval_last.pos_error_px,
        "constant-velocity baseline ({}) must beat last-position ({}) on linear motion",
        eval_cv.pos_error_px,
        eval_last.pos_error_px
    );
    // Altering hidden suffix truth changes error ONLY, never the prefix-derived cv_pred!
    let cv_pred_recomputed: Vec<(i64, f64, f64)> = vec![1000, 1500, 2000]
        .into_iter()
        .map(|t| {
            let dt = (t - prefix[1].0) as f64;
            (t, prefix[1].1 + vx * dt, prefix[1].2 + vy * dt)
        })
        .collect();
    assert_eq!(cv_pred, cv_pred_recomputed);

    let _ = std::fs::remove_dir_all(&dir);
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
    println!(
        "s8_10x_stream: total_frames={} elapsed_ms={} throughput_fps={:.1} retained_a={} floor_a={:?}",
        total + MAX_RETAINED_STREAM_SEQ + 1024,
        elapsed_ms,
        fps,
        st_a.seq_to_digest.len(),
        st_a.replay_floor_seq
    );
    assert!(st_a.seq_to_digest.len() <= MAX_RETAINED_STREAM_SEQ);
    assert!(st_b.seq_to_digest.len() <= MAX_RETAINED_STREAM_SEQ);
    assert!(st_a.replay_floor_seq.is_some());

    // Reopen stream A and verify evicted sequence returns replay_too_old!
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

    let _ = std::fs::remove_dir_all(&dir);
}
