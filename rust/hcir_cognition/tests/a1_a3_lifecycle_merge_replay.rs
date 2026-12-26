//! Red-first regression suite for audit work packages A1, A2, and A3 (`0328236a` handoff):
//! - A1: Consistent concept lifecycle across every lookup/read/write/forget/restart/transitive-skill path.
//! - A2: Evidence-preserving merge, split, and unmerge (order-independent mean, dedup shared obs,
//!   incompatible unit/frame/calibration rejection, atomic invalid-split rollback, stale unmerge rejection).
//! - A3: Truthful replay receipts preserving original provisional/ambiguous/competitors, deterministic
//!   largest-cluster temporal admission shared between inspect & observe, unique scoped obs_id conflict checks.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use hbllm_hcir_codec::{Instruction, InstructionStream, Opcode};
use hbllm_hcir_cognition::hbllm_perception_rs::ffi::NativePerceptionCore;
use hbllm_hcir_cognition::{
    lookup_concepts_for_form, lookup_concepts_for_sensor, lookup_forms_for_concept,
    node_to_concept, render_synthetic_rgba, skill_to_graph_ops, AttachmentMeta, MultimodalBatch,
    MultimodalCycleLearner, MultimodalLearnerConfig, PromotedSkill, RawAudioStimulus,
    RawSensorStimulus, RawTextStimulus, RawVisionStimulus, SensorSample, VALIDITY_FORGOTTEN,
};
use hbllm_hcir_kernel::{Host, WorkspaceRuntime};

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

fn temp_dir(label: &str) -> std::path::PathBuf {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!(
        "hbllm_a1a3_{label}_{}_{ts}_{id}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn open_rt(dir: &std::path::Path) -> WorkspaceRuntime {
    let host = Host::new();
    host.set_access("t-a", "w-a", "p-a", true).unwrap();
    WorkspaceRuntime::open_or_init(
        host,
        "t-a",
        "w-a",
        "p-a",
        dir.join("ws.snap"),
        vec![],
        &BTreeSet::new(),
    )
    .unwrap()
    .0
}

fn wav(word: &str, f0: f32) -> Vec<u8> {
    NativePerceptionCore
        .synthesize_text_wav(word, 16_000, f0, 0.06)
        .unwrap()
}

#[allow(clippy::too_many_arguments)]
fn sens(
    id: &str,
    src: &str,
    ms: i64,
    val: Option<f64>,
    unit: &str,
    unc: f64,
    frame: &str,
    cal: u64,
    clk: &str,
) -> RawSensorStimulus {
    RawSensorStimulus {
        sample: SensorSample {
            sample_id: id.into(),
            sensor_id: src.into(),
            value: val,
            timestamp_ms: ms,
            unit: unit.into(),
            reference_frame: frame.into(),
            calibration_rev: cal,
            uncertainty: unc,
        },
        clock_domain: clk.into(),
    }
}

#[test]
fn a1_forgotten_concept_invisible_everywhere_and_never_revived() {
    let dir = temp_dir("a1");
    let mut rt = open_rt(&dir);
    let cfg = MultimodalLearnerConfig::default();
    let img = render_synthetic_rgba(48, 48, [16, 20, 26], [220, 60, 40], 0, 0, 1);
    let sound = wav("zorp", 130.0);

    let out = MultimodalCycleLearner::observe_batch_fused(
        &mut rt,
        &MultimodalBatch {
            event_id: "a1-seed".into(),
            vision: Some(RawVisionStimulus {
                obs_id: "a1-v".into(),
                source_id: "cam1".into(),
                acquisition_ms: 1000,
                clock_domain: "mono".into(),
                width: 48,
                height: 48,
                rgba: img.clone(),
            }),
            audio: Some(RawAudioStimulus {
                obs_id: "a1-a".into(),
                source_id: "mic1".into(),
                acquisition_ms: 1010,
                clock_domain: "mono".into(),
                wav_bytes: sound.clone(),
            }),
            sensor: Some(sens(
                "a1-s",
                "th1",
                1020,
                Some(22.0),
                "C",
                0.5,
                "lab",
                1,
                "mono",
            )),
            ..Default::default()
        },
        &cfg,
        None,
    )
    .unwrap();
    let cid = out.concept_id;

    // Bind two languages + spoken form.
    MultimodalCycleLearner::attach_to_concept_guarded(
        &mut rt,
        "a1-n1",
        &cid,
        None,
        Some("zorp"),
        Some(&RawAudioStimulus {
            obs_id: "a1-as".into(),
            source_id: "mic1".into(),
            acquisition_ms: 1030,
            clock_domain: "mono".into(),
            wav_bytes: sound.clone(),
        }),
        "art",
        None,
        "tutor",
        &AttachmentMeta {
            source_id: "tutor",
            clock_domain: "mono",
            acquisition_ms: 1030,
            allowed_use: "naming",
        },
        None,
    )
    .unwrap();
    MultimodalCycleLearner::attach_to_concept(
        &mut rt,
        "a1-n2",
        &cid,
        None,
        Some("කලු"),
        None,
        "si",
        None,
        "tutor",
    )
    .unwrap();

    // Transitive dependent skill chain: sk_b -> sk_a -> cid
    let mk_skill = |id: &str, dep: String| PromotedSkill {
        skill_id: id.into(),
        stream: InstructionStream {
            id: id.into(),
            author: "t".into(),
            description: "d".into(),
            instructions: vec![Instruction {
                id: "r".into(),
                opcode: Opcode::Return,
                params: Default::default(),
                label: None,
                cost_estimate: 0,
            }],
        },
        base_generation: 1,
        dependencies: BTreeSet::from([dep]),
        active: true,
        negative_evidence_count: 0,
        negative_evidence_threshold: 3,
    };
    let (sa, ea) = skill_to_graph_ops(&mk_skill("sk_a", cid.clone())).unwrap();
    let (sb, eb) = skill_to_graph_ops(&mk_skill("sk_b", "skill:sk_a".into())).unwrap();
    rt.transact_graph_and_extension("ext.a1", |g, _| {
        let mut next = g.with_node_added(sa).with_node_added(sb);
        for e in ea.into_iter().chain(eb) {
            next = next.with_edge_added(e);
        }
        *g = next;
        Ok((None, ()))
    })
    .unwrap();

    // Forget concept & restart.
    MultimodalCycleLearner::forget_concept(&mut rt, &cid, "erasure_request").unwrap();
    drop(rt);
    let mut rt2 = open_rt(&dir);
    let rv = rt2.workspace().read_view();
    let snap = rv.snapshot().unwrap();

    // Both skills transitively suspended!
    assert_eq!(snap.get_node("skill:sk_a").unwrap().lifecycle, "SUSPENDED");
    assert_eq!(snap.get_node("skill:sk_b").unwrap().lifecycle, "SUSPENDED");

    // Invisible in ALL ordinary lookups!
    assert!(
        lookup_concepts_for_form(&snap, "zorp", None).is_empty(),
        "forgotten concept leaked in text lookup"
    );
    assert!(
        lookup_concepts_for_form(&snap, "කලු", None).is_empty(),
        "forgotten synonym leaked in text lookup"
    );
    assert!(
        lookup_forms_for_concept(&snap, &cid).is_empty(),
        "forgotten concept leaked in reverse form lookup"
    );
    assert!(
        lookup_concepts_for_sensor(&snap, "C", 22.0, 0.5).is_empty(),
        "forgotten concept leaked in sensor lookup"
    );
    assert!(
        MultimodalCycleLearner::query_text_only(&rv, "qt", "zorp", None)
            .unwrap()
            .abstained
    );
    assert!(
        MultimodalCycleLearner::query_audio_only(&rv, "qa", &sound, &cfg)
            .unwrap()
            .abstained
    );
    assert!(
        MultimodalCycleLearner::query_unnamed_audio(&rv, "qau", &sound, &cfg)
            .unwrap()
            .abstained
    );
    assert!(
        MultimodalCycleLearner::query_visual(&rv, "qv", &img, 48, 48, &cfg)
            .unwrap()
            .abstained
    );
    assert!(
        MultimodalCycleLearner::query_sensor_only(
            &rv,
            "qs",
            &sens("qs", "th2", 2000, Some(22.0), "C", 0.5, "lab", 1, "mono").sample,
        )
        .unwrap()
        .abstained,
        "forgotten concept leaked in query_sensor_only"
    );
    assert!(MultimodalCycleLearner::inspect_hypotheses(
        &rv,
        &MultimodalBatch {
            event_id: "h".into(),
            vision: Some(RawVisionStimulus {
                obs_id: "hv".into(),
                source_id: "c2".into(),
                acquisition_ms: 2000,
                clock_domain: "mono".into(),
                width: 48,
                height: 48,
                rgba: img,
            }),
            ..Default::default()
        },
        &cfg,
    )
    .unwrap()
    .is_empty());

    // Late prediction outcome / attach / correction MUST fail & NEVER reactivate the concept!
    assert!(
        MultimodalCycleLearner::record_prediction_outcome(&mut rt2, &cid, true).is_err(),
        "late prediction must not update or reactivate forgotten concept"
    );
    assert!(MultimodalCycleLearner::attach_to_concept(
        &mut rt2,
        "late-att",
        &cid,
        None,
        Some("revive"),
        None,
        "en",
        None,
        "tutor"
    )
    .is_err());
    assert_eq!(
        rt2.workspace()
            .read_view()
            .snapshot()
            .unwrap()
            .get_node(&cid)
            .unwrap()
            .lifecycle,
        VALIDITY_FORGOTTEN
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a2_merge_order_independent_mean_atomic_split_and_stale_unmerge_rejected() {
    let cfg = MultimodalLearnerConfig::default();

    // Order-independent merge of 10, 10, 40 -> count=3, mean=20.0 regardless of merge order!
    // Give each concept a distinct visual patch so all 3 exist independently before merging.
    let run_order = |vals: [f64; 3], label: &str| -> (u64, f64) {
        let dir = temp_dir(label);
        let mut rt = open_rt(&dir);
        let fgs = [[220, 40, 40], [40, 220, 40], [40, 40, 220]];
        let mut ids = Vec::new();
        for (i, v) in vals.iter().enumerate() {
            let out = MultimodalCycleLearner::observe_batch_fused(
                &mut rt,
                &MultimodalBatch {
                    event_id: format!("{label}-e{i}"),
                    vision: Some(RawVisionStimulus {
                        obs_id: format!("{label}-v{i}"),
                        source_id: format!("cam{i}"),
                        acquisition_ms: (i as i64 + 1) * 5000,
                        clock_domain: "mono".into(),
                        width: 48,
                        height: 48,
                        rgba: render_synthetic_rgba(
                            48,
                            48,
                            [12, 12, 12],
                            fgs[i],
                            i as u8,
                            0,
                            i as u64 + 1,
                        ),
                    }),
                    sensor: Some(sens(
                        &format!("{label}-s{i}"),
                        &format!("th{i}"),
                        (i as i64 + 1) * 5000,
                        Some(*v),
                        "C",
                        0.5,
                        "lab",
                        1,
                        "mono",
                    )),
                    ..Default::default()
                },
                &cfg,
                None,
            )
            .unwrap();
            ids.push(out.concept_id);
        }
        assert_ne!(ids[0], ids[1]);
        assert_ne!(ids[1], ids[2]);
        assert_ne!(ids[0], ids[2]);
        let m1 = MultimodalCycleLearner::merge_concepts(&mut rt, &ids[0], &ids[1], "same").unwrap();
        let m2 = MultimodalCycleLearner::merge_concepts(&mut rt, &m1, &ids[2], "same").unwrap();
        let rec = node_to_concept(
            rt.workspace()
                .read_view()
                .snapshot()
                .unwrap()
                .get_node(&m2)
                .unwrap(),
        )
        .unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        (rec.sensor_count, rec.sensor_mean.unwrap())
    };
    let (c_fwd, m_fwd) = run_order([10.0, 10.0, 40.0], "m_fwd");
    let (c_rev, m_rev) = run_order([40.0, 10.0, 10.0], "m_rev");
    assert_eq!(c_fwd, 3, "expected count=3, got {c_fwd}");
    assert_eq!(c_rev, 3, "expected count=3, got {c_rev}");
    assert!(
        (m_fwd - 20.0).abs() < 1e-6,
        "expected mean=20.0, got {m_fwd}"
    );
    assert!(
        (m_rev - 20.0).abs() < 1e-6,
        "expected mean=20.0, got {m_rev}"
    );

    // Incompatible unit / reference frame / calibration rejected atomically!
    let dir = temp_dir("a2_split");
    let mut rt = open_rt(&dir);
    let s1 = MultimodalCycleLearner::observe_batch_fused(
        &mut rt,
        &MultimodalBatch {
            event_id: "u-c".into(),
            sensor: Some(sens(
                "sc",
                "th1",
                1000,
                Some(20.0),
                "C",
                0.5,
                "lab",
                1,
                "mono",
            )),
            ..Default::default()
        },
        &cfg,
        None,
    )
    .unwrap();
    let s2 = MultimodalCycleLearner::observe_batch_fused(
        &mut rt,
        &MultimodalBatch {
            event_id: "u-m".into(),
            sensor: Some(sens(
                "sm",
                "ln1",
                5000,
                Some(2.0),
                "m",
                0.1,
                "lab",
                1,
                "mono",
            )),
            ..Default::default()
        },
        &cfg,
        None,
    )
    .unwrap();
    assert!(
        MultimodalCycleLearner::merge_concepts(&mut rt, &s1.concept_id, &s2.concept_id, "bad")
            .is_err(),
        "incompatible units C vs m must not merge silently"
    );

    // Atomic invalid split leaves revision & graph completely unchanged!
    let rev_before = rt.tx_revision().unwrap();
    assert!(
        MultimodalCycleLearner::split_concept(
            &mut rt,
            &s1.concept_id,
            &BTreeSet::from(["nonexistent_obs".into()]),
            "bad_split",
        )
        .is_err(),
        "splitting nonexistent obs_id must fail atomically"
    );
    assert_eq!(rt.tx_revision().unwrap(), rev_before);

    // Mixed valid + foreign obs_id must also fail atomically!
    assert!(MultimodalCycleLearner::split_concept(
        &mut rt,
        &s1.concept_id,
        &BTreeSet::from(["sc".into(), "sm".into()]),
        "foreign_split",
    )
    .is_err());
    assert_eq!(rt.tx_revision().unwrap(), rev_before);

    // Merge compatible concepts, attach post-merge observation -> stale unmerge MUST be rejected!
    let s1b = MultimodalCycleLearner::observe_batch_fused(
        &mut rt,
        &MultimodalBatch {
            event_id: "u-k".into(),
            sensor: Some(sens(
                "sk",
                "th2",
                9000,
                Some(293.15),
                "K",
                0.5,
                "lab",
                1,
                "mono",
            )),
            ..Default::default()
        },
        &cfg,
        None,
    )
    .unwrap();
    // Force distinct second concept first via different temperature, then merge
    let s1c = MultimodalCycleLearner::observe_batch_fused(
        &mut rt,
        &MultimodalBatch {
            event_id: "u-hot".into(),
            sensor: Some(sens(
                "sh",
                "th3",
                13_000,
                Some(30.0),
                "C",
                0.5,
                "lab",
                1,
                "mono",
            )),
            ..Default::default()
        },
        &cfg,
        None,
    )
    .unwrap();
    assert_ne!(s1b.concept_id, s1c.concept_id);
    MultimodalCycleLearner::attach_to_concept(
        &mut rt,
        "m-name",
        &s1.concept_id,
        None,
        Some("warmth"),
        None,
        "en",
        None,
        "tutor",
    )
    .unwrap();
    let merged =
        MultimodalCycleLearner::merge_concepts(&mut rt, &s1.concept_id, &s1c.concept_id, "union")
            .unwrap();
    // Active form resolution must survive merge!
    let q_merged =
        MultimodalCycleLearner::query_text_only(&rt.workspace().read_view(), "qm", "warmth", None)
            .unwrap();
    assert_eq!(
        q_merged.concept_id.as_deref(),
        Some(merged.as_str()),
        "merged concept must retain active form lookup"
    );
    // New observation attached to merged concept -> stale unmerge must fail!
    MultimodalCycleLearner::attach_to_concept(
        &mut rt,
        "post-merge-ev",
        &merged,
        Some(&RawVisionStimulus {
            obs_id: "pm-v".into(),
            source_id: "cam9".into(),
            acquisition_ms: 20_000,
            clock_domain: "mono".into(),
            width: 48,
            height: 48,
            rgba: render_synthetic_rgba(48, 48, [10, 10, 10], [200, 100, 50], 0, 0, 99),
        }),
        None,
        None,
        "und",
        None,
        "cam9",
    )
    .unwrap();
    assert!(
        MultimodalCycleLearner::unmerge_concept(&mut rt, &merged).is_err(),
        "stale unmerge after post-merge evidence must be rejected"
    );

    // Atomic split recomputes BOTH parent and child stats across restart!
    let sp_parent = MultimodalCycleLearner::observe_batch_fused(
        &mut rt,
        &MultimodalBatch {
            event_id: "sp-1".into(),
            vision: Some(RawVisionStimulus {
                obs_id: "sp-v1".into(),
                source_id: "cam-sp".into(),
                acquisition_ms: 30_000,
                clock_domain: "mono".into(),
                width: 48,
                height: 48,
                rgba: render_synthetic_rgba(48, 48, [5, 5, 5], [220, 220, 20], 1, 0, 11),
            }),
            sensor: Some(sens(
                "sp-s1",
                "th-sp1",
                30_000,
                Some(10.0),
                "C",
                0.4,
                "lab",
                1,
                "mono",
            )),
            ..Default::default()
        },
        &cfg,
        None,
    )
    .unwrap();
    let sp_other = MultimodalCycleLearner::observe_batch_fused(
        &mut rt,
        &MultimodalBatch {
            event_id: "sp-2".into(),
            vision: Some(RawVisionStimulus {
                obs_id: "sp-v2".into(),
                source_id: "cam-sp2".into(),
                acquisition_ms: 35_000,
                clock_domain: "mono".into(),
                width: 48,
                height: 48,
                rgba: render_synthetic_rgba(48, 48, [5, 5, 5], [20, 220, 220], 2, 0, 12),
            }),
            sensor: Some(sens(
                "sp-s2",
                "th-sp2",
                35_000,
                Some(50.0),
                "C",
                0.4,
                "lab",
                1,
                "mono",
            )),
            ..Default::default()
        },
        &cfg,
        None,
    )
    .unwrap();
    let sp_merged = MultimodalCycleLearner::merge_concepts(
        &mut rt,
        &sp_parent.concept_id,
        &sp_other.concept_id,
        "tmp",
    )
    .unwrap();
    let child_cid = MultimodalCycleLearner::split_concept(
        &mut rt,
        &sp_merged,
        &BTreeSet::from(["sp-s2".into()]),
        "separate_temp",
    )
    .unwrap();
    drop(rt);
    let rt_re = open_rt(&dir);
    let snap_re = rt_re.workspace().read_view().snapshot().unwrap();
    let p_after = node_to_concept(snap_re.get_node(&sp_merged).unwrap()).unwrap();
    let c_after = node_to_concept(snap_re.get_node(&child_cid).unwrap()).unwrap();
    assert_eq!(p_after.sensor_count, 1);
    assert!((p_after.sensor_mean.unwrap() - 10.0).abs() < 1e-6);
    assert_eq!(c_after.sensor_count, 1);
    assert!((c_after.sensor_mean.unwrap() - 50.0).abs() < 1e-6);

    // Clean merge -> unmerge restores original form lookup!
    let mut rt_um = open_rt(&temp_dir("um_clean"));
    let u1 = MultimodalCycleLearner::observe_batch_fused(
        &mut rt_um,
        &MultimodalBatch {
            event_id: "um-1".into(),
            sensor: Some(sens(
                "um-s1",
                "th-u1",
                1000,
                Some(15.0),
                "C",
                0.4,
                "lab",
                1,
                "mono",
            )),
            ..Default::default()
        },
        &cfg,
        None,
    )
    .unwrap();
    let u2 = MultimodalCycleLearner::observe_batch_fused(
        &mut rt_um,
        &MultimodalBatch {
            event_id: "um-2".into(),
            sensor: Some(sens(
                "um-s2",
                "th-u2",
                5000,
                Some(25.0),
                "C",
                0.4,
                "lab",
                1,
                "mono",
            )),
            ..Default::default()
        },
        &cfg,
        None,
    )
    .unwrap();
    MultimodalCycleLearner::attach_to_concept(
        &mut rt_um,
        "um-n1",
        &u1.concept_id,
        None,
        Some("alpha_u"),
        None,
        "en",
        None,
        "tutor",
    )
    .unwrap();
    let um_m = MultimodalCycleLearner::merge_concepts(
        &mut rt_um,
        &u1.concept_id,
        &u2.concept_id,
        "clean_merge",
    )
    .unwrap();
    MultimodalCycleLearner::unmerge_concept(&mut rt_um, &um_m).unwrap();
    let q_restored = MultimodalCycleLearner::query_text_only(
        &rt_um.workspace().read_view(),
        "qur",
        "alpha_u",
        None,
    )
    .unwrap();
    assert_eq!(
        q_restored.concept_id.as_deref(),
        Some(u1.concept_id.as_str())
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a3_truthful_replay_largest_cluster_admission_and_obs_id_uniqueness() {
    let dir = temp_dir("a3");
    let mut rt = open_rt(&dir);
    let cfg = MultimodalLearnerConfig::default();

    let img_a = render_synthetic_rgba(48, 48, [10, 10, 10], [200, 80, 40], 0, 0, 5);
    let img_b = render_synthetic_rgba(48, 48, [10, 10, 10], [200, 80, 40], 0, 3, 6);
    let img_mid = render_synthetic_rgba(48, 48, [10, 10, 10], [200, 80, 40], 0, 2, 9);
    MultimodalCycleLearner::observe_batch_fused(
        &mut rt,
        &MultimodalBatch {
            event_id: "a3-c1".into(),
            vision: Some(RawVisionStimulus {
                obs_id: "a3-v1".into(),
                source_id: "cam1".into(),
                acquisition_ms: 1000,
                clock_domain: "mono".into(),
                width: 48,
                height: 48,
                rgba: img_a,
            }),
            audio: Some(RawAudioStimulus {
                obs_id: "a3-a1".into(),
                source_id: "mic1".into(),
                acquisition_ms: 1000,
                clock_domain: "mono".into(),
                wav_bytes: wav("bren", 125.0),
            }),
            ..Default::default()
        },
        &cfg,
        None,
    )
    .unwrap();
    MultimodalCycleLearner::observe_batch_fused(
        &mut rt,
        &MultimodalBatch {
            event_id: "a3-c2".into(),
            vision: Some(RawVisionStimulus {
                obs_id: "a3-v2".into(),
                source_id: "cam1".into(),
                acquisition_ms: 5000,
                clock_domain: "mono".into(),
                width: 48,
                height: 48,
                rgba: img_b,
            }),
            audio: Some(RawAudioStimulus {
                obs_id: "a3-a2".into(),
                source_id: "mic1".into(),
                acquisition_ms: 5000,
                clock_domain: "mono".into(),
                wav_bytes: wav("quod", 165.0),
            }),
            ..Default::default()
        },
        &cfg,
        None,
    )
    .unwrap();

    // Ambiguous event -> another event -> restart -> retry exact ambiguous event: MUST return original decision!
    let amb_batch = MultimodalBatch {
        event_id: "a3-amb".into(),
        vision: Some(RawVisionStimulus {
            obs_id: "a3-vp".into(),
            source_id: "cam2".into(),
            acquisition_ms: 9000,
            clock_domain: "mono".into(),
            width: 48,
            height: 48,
            rgba: img_mid,
        }),
        ..Default::default()
    };
    let orig =
        MultimodalCycleLearner::observe_batch_fused(&mut rt, &amb_batch, &cfg, None).unwrap();
    assert!(orig.ambiguous && orig.provisional && orig.competing_hypotheses.len() >= 2);
    drop(rt);
    let mut rt2 = open_rt(&dir);
    let replayed =
        MultimodalCycleLearner::observe_batch_fused(&mut rt2, &amb_batch, &cfg, None).unwrap();
    assert!(replayed.replayed);
    assert_eq!(replayed.concept_id, orig.concept_id);
    assert_eq!(
        replayed.provisional, orig.provisional,
        "replay dropped provisional=true!"
    );
    assert_eq!(
        replayed.ambiguous, orig.ambiguous,
        "replay dropped ambiguous=true!"
    );
    assert_eq!(
        replayed.competing_hypotheses.len(),
        orig.competing_hypotheses.len(),
        "replay dropped competing hypotheses!"
    );

    // Temporal admission: stale distant camera frame MUST NOT exclude valid synchronized (audio, sensor) cluster!
    let stale_cam_batch = MultimodalBatch {
        event_id: "a3-cluster".into(),
        vision: Some(RawVisionStimulus {
            obs_id: "a3-stale-v".into(),
            source_id: "cam-stale".into(),
            acquisition_ms: 100,
            clock_domain: "mono".into(),
            width: 48,
            height: 48,
            rgba: render_synthetic_rgba(48, 48, [10, 10, 10], [40, 220, 40], 2, 0, 77),
        }),
        audio: Some(RawAudioStimulus {
            obs_id: "a3-sync-a".into(),
            source_id: "mic2".into(),
            acquisition_ms: 50_000,
            clock_domain: "mono".into(),
            wav_bytes: wav("tara", 135.0),
        }),
        sensors: vec![
            sens(
                "a3-bad-s", "th-bad", 50_010, None, "C", 0.1, "lab", 1, "mono",
            ),
            sens(
                "a3-sync-s",
                "th-ok",
                50_020,
                Some(33.0),
                "C",
                0.2,
                "lab",
                1,
                "mono",
            ),
        ],
        ..Default::default()
    };
    let cl = MultimodalCycleLearner::observe_batch_fused(&mut rt2, &stale_cam_batch, &cfg, None)
        .unwrap();
    let cl_rec = node_to_concept(
        rt2.workspace()
            .read_view()
            .snapshot()
            .unwrap()
            .get_node(&cl.concept_id)
            .unwrap(),
    )
    .unwrap();
    assert_eq!(
        cl_rec.audio_count, 1,
        "largest synchronized (audio, sensor) cluster must be admitted"
    );
    assert_eq!(
        cl_rec.sensor_count, 1,
        "valid sensor in cluster must be admitted"
    );
    assert_eq!(
        cl_rec.visual_count, 0,
        "stale unrelated camera frame must be excluded"
    );

    // Duplicate obs_id with conflicting payload digest must be rejected atomically!
    let rev_before = rt2.tx_revision().unwrap();
    assert!(
        MultimodalCycleLearner::observe_batch_fused(
            &mut rt2,
            &MultimodalBatch {
                event_id: "a3-dup-obs".into(),
                text: Some(RawTextStimulus {
                    obs_id: "a3-sync-s".into(),
                    source_id: "kbd".into(),
                    acquisition_ms: 60_000,
                    clock_domain: "mono".into(),
                    text: "conflicting_reuse".into(),
                    language_tag: "en".into(),
                    context_key: None,
                }),
                ..Default::default()
            },
            &cfg,
            None,
        )
        .is_err(),
        "reusing obs_id with different content must conflict"
    );
    assert_eq!(rt2.tx_revision().unwrap(), rev_before);

    let _ = std::fs::remove_dir_all(&dir);
}
