//! Comprehensive Phase 2, Phase 3, and Phase 6 regression tests for true
//! modality-neutral evidence fusion, bounded multi-prototype continuous learning,
//! calibrated confidence, reversible merge/split, controlled forgetting, and
//! developmental language learning (`#5–26`, `#46–52`).

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use hbllm_hcir_codec::{Instruction, InstructionStream, Opcode};
use hbllm_hcir_cognition::hbllm_perception_rs::ffi::NativePerceptionCore;
use hbllm_hcir_cognition::{
    discover_grapheme_bigrams, extract_acoustic_segment_codes, is_permitted_for_learning,
    lookup_pronunciations_for_form, node_to_concept, render_synthetic_rgba, skill_to_graph_ops,
    MultimodalBatch, MultimodalCycleLearner, MultimodalLearnerConfig, PromotedSkill,
    RawAudioStimulus, RawSensorStimulus, RawTextStimulus, RawVisionStimulus, SensorSample,
    MAX_AUDIO_PROTOTYPES, MAX_VISUAL_PROTOTYPES, MM_OBS_SCHEMA_VERSION, VALIDITY_ACTIVE,
    VALIDITY_FORGOTTEN, VALIDITY_MERGED,
};
use hbllm_hcir_kernel::{Host, WorkspaceRuntime};

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

fn temp_runtime(label: &str) -> (std::path::PathBuf, WorkspaceRuntime) {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "hbllm_p26_{label}_{}_{ts}_{id}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let host = Host::new();
    host.set_access("tenant-p26", "ws-p26", "agent-p26", true)
        .unwrap();
    let snap = dir.join("ws.snap");
    let (rt, _) = WorkspaceRuntime::open_or_init(
        host,
        "tenant-p26",
        "ws-p26",
        "agent-p26",
        &snap,
        vec![],
        &BTreeSet::new(),
    )
    .unwrap();
    (dir, rt)
}

fn synth_wav(word: &str, f0_hz: f32) -> Vec<u8> {
    NativePerceptionCore
        .synthesize_text_wav(word, 16_000, f0_hz, 0.06)
        .unwrap()
}

fn vis(id: &str, src: &str, ms: i64, rgba: Vec<u8>) -> RawVisionStimulus {
    RawVisionStimulus {
        obs_id: id.to_string(),
        source_id: src.to_string(),
        acquisition_ms: ms,
        clock_domain: "mono".to_string(),
        width: 48,
        height: 48,
        rgba,
    }
}

fn aud(id: &str, src: &str, ms: i64, wav: Vec<u8>) -> RawAudioStimulus {
    RawAudioStimulus {
        obs_id: id.to_string(),
        source_id: src.to_string(),
        acquisition_ms: ms,
        clock_domain: "mono".to_string(),
        wav_bytes: wav,
    }
}

fn sens(id: &str, src: &str, ms: i64, val: Option<f64>, unit: &str, unc: f64) -> RawSensorStimulus {
    RawSensorStimulus {
        sample: SensorSample {
            sample_id: id.to_string(),
            sensor_id: src.to_string(),
            value: val,
            timestamp_ms: ms,
            unit: unit.to_string(),
            reference_frame: "lab".to_string(),
            calibration_rev: 1,
            uncertainty: unc,
        },
        clock_domain: "mono".to_string(),
    }
}

#[test]
fn p2_identical_visual_different_sounds_and_vice_versa() {
    let (dir, mut rt) = temp_runtime("vis_aud");
    let cfg = MultimodalLearnerConfig::default();
    let img_same = render_synthetic_rgba(48, 48, [18, 22, 28], [220, 60, 50], 0, 0, 11);
    let img_other = render_synthetic_rgba(48, 48, [18, 22, 28], [40, 210, 90], 1, 0, 22);
    let wav_a = synth_wav("kalo", 130.0);
    let wav_b = synth_wav("vire", 160.0);

    // Scenario 1: identical visual appearance, different sounds -> audio contradiction prevents collapse!
    let o1 = MultimodalCycleLearner::observe_batch_fused(
        &mut rt,
        &MultimodalBatch {
            event_id: "va-1".into(),
            vision: Some(vis("v1", "cam1", 1000, img_same.clone())),
            audio: Some(aud("a1", "mic1", 1010, wav_a.clone())),
            ..Default::default()
        },
        &cfg,
        None,
    )
    .unwrap();
    let o2 = MultimodalCycleLearner::observe_batch_fused(
        &mut rt,
        &MultimodalBatch {
            event_id: "va-2".into(),
            vision: Some(vis("v2", "cam1", 2000, img_same.clone())),
            audio: Some(aud("a2", "mic1", 2010, wav_b.clone())),
            ..Default::default()
        },
        &cfg,
        None,
    )
    .unwrap();
    assert_ne!(
        o1.concept_id, o2.concept_id,
        "same visual + distinct sound must not collapse"
    );
    assert!(!o2.explanation.is_empty());

    // Scenario 2: identical sound, different visual appearance -> visual contradiction prevents collapse!
    let o3 = MultimodalCycleLearner::observe_batch_fused(
        &mut rt,
        &MultimodalBatch {
            event_id: "av-3".into(),
            vision: Some(vis("v3", "cam1", 3000, img_other)),
            audio: Some(aud("a3", "mic1", 3010, wav_a)),
            ..Default::default()
        },
        &cfg,
        None,
    )
    .unwrap();
    assert_ne!(
        o1.concept_id, o3.concept_id,
        "same sound + distinct visual must not collapse"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn p2_strong_audio_and_sensor_not_overridden_by_misleading_vision() {
    let (dir, mut rt) = temp_runtime("no_vis_prec");
    let cfg = MultimodalLearnerConfig::default();
    let img_a = render_synthetic_rgba(48, 48, [15, 15, 15], [230, 50, 40], 0, 0, 1);
    let img_b = render_synthetic_rgba(48, 48, [15, 15, 15], [30, 120, 240], 1, 0, 2);
    let wav_a = synth_wav("tola", 130.0);
    let wav_a_shift = synth_wav("tola", 180.0);
    let wav_b = synth_wav("mizu", 140.0);

    let a = MultimodalCycleLearner::observe_batch_fused(
        &mut rt,
        &MultimodalBatch {
            event_id: "c-a".into(),
            vision: Some(vis("va", "cam1", 100, img_a.clone())),
            audio: Some(aud("aa", "mic1", 105, wav_a.clone())),
            sensor: Some(sens("sa", "th1", 110, Some(22.0), "C", 0.2)),
            ..Default::default()
        },
        &cfg,
        None,
    )
    .unwrap();
    let b = MultimodalCycleLearner::observe_batch_fused(
        &mut rt,
        &MultimodalBatch {
            event_id: "c-b".into(),
            vision: Some(vis("vb", "cam1", 5000, img_b.clone())),
            audio: Some(aud("ab", "mic1", 5005, wav_b)),
            sensor: Some(sens("sb", "th1", 5010, Some(90.0), "C", 0.2)),
            ..Default::default()
        },
        &cfg,
        None,
    )
    .unwrap();
    assert_ne!(a.concept_id, b.concept_id);

    // Scenario 3: misleading vision (looks like B) + strong audio (matches A) -> B MUST NOT win over A!
    let hyps_aud = MultimodalCycleLearner::inspect_hypotheses(
        &rt.workspace().read_view(),
        &MultimodalBatch {
            event_id: "probe-aud".into(),
            vision: Some(vis("pv1", "cam1", 9000, img_b.clone())),
            audio: Some(aud("pa1", "mic2", 9005, wav_a_shift)),
            ..Default::default()
        },
        &cfg,
    )
    .unwrap();
    let h_a = hyps_aud
        .iter()
        .find(|h| h.concept_id == a.concept_id)
        .unwrap();
    let h_b = hyps_aud
        .iter()
        .find(|h| h.concept_id == b.concept_id)
        .unwrap();
    assert!(h_a.modality_scores["audio"] > h_b.modality_scores["audio"]);
    assert!(
        !h_b.contradictions.is_empty(),
        "audio mismatch must record contradiction on B"
    );
    assert!(
        !h_a.contradictions.is_empty(),
        "visual mismatch must record contradiction on A"
    );
    assert!(
        h_b.total_score < cfg.fusion_admit_threshold,
        "visual alone cannot force B to win"
    );

    // Scenario 4: strong sensor (exact A = 295.15 K = 22 C) + misleading vision (looks like B) -> B does NOT override!
    let hyps_sens = MultimodalCycleLearner::inspect_hypotheses(
        &rt.workspace().read_view(),
        &MultimodalBatch {
            event_id: "probe-sens".into(),
            vision: Some(vis("pv2", "cam1", 12_000, img_b)),
            sensor: Some(sens("ps2", "th2", 12_005, Some(295.15), "K", 0.1)),
            ..Default::default()
        },
        &cfg,
    )
    .unwrap();
    let s_a = hyps_sens
        .iter()
        .find(|h| h.concept_id == a.concept_id)
        .unwrap();
    let s_b = hyps_sens
        .iter()
        .find(|h| h.concept_id == b.concept_id)
        .unwrap();
    assert!(
        s_a.modality_scores["sensor"] > 0.9,
        "295.15 K == 22 C must match A"
    );
    assert!(
        s_b.modality_scores["sensor"] < 0.2,
        "295.15 K != 90 C must contradict B"
    );
    assert!(s_b.total_score < cfg.fusion_admit_threshold);

    // Scenario 6: missing modalities are neutral (audio-only probe cleanly retrieves A with zero contradictions).
    let hyps_miss = MultimodalCycleLearner::inspect_hypotheses(
        &rt.workspace().read_view(),
        &MultimodalBatch {
            event_id: "probe-miss".into(),
            audio: Some(aud("pa2", "mic3", 15_000, wav_a)),
            ..Default::default()
        },
        &cfg,
    )
    .unwrap();
    assert_eq!(hyps_miss[0].concept_id, a.concept_id);
    assert!(hyps_miss[0].contradictions.is_empty());
    assert!(hyps_miss[0].modality_scores.contains_key("audio"));
    assert!(!hyps_miss[0].modality_scores.contains_key("visual"));
    assert!(hyps_miss[0].total_score >= cfg.fusion_admit_threshold);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn p2_ambiguity_temporal_misalignment_and_clock_domain() {
    let (dir, mut rt) = temp_runtime("amb_time");
    let cfg = MultimodalLearnerConfig::default();
    let img_a = render_synthetic_rgba(48, 48, [10, 10, 10], [200, 80, 40], 0, 0, 5);
    let img_b = render_synthetic_rgba(48, 48, [10, 10, 10], [200, 80, 40], 0, 3, 6);
    let wav_a = synth_wav("bren", 125.0);
    let wav_b = synth_wav("quod", 165.0);

    // Seed two visually near-identical concepts distinguished by sound.
    let c1 = MultimodalCycleLearner::observe_batch_fused(
        &mut rt,
        &MultimodalBatch {
            event_id: "amb-1".into(),
            vision: Some(vis("v1", "cam1", 1000, img_a.clone())),
            audio: Some(aud("a1", "mic1", 1000, wav_a)),
            ..Default::default()
        },
        &cfg,
        None,
    )
    .unwrap();
    let c2 = MultimodalCycleLearner::observe_batch_fused(
        &mut rt,
        &MultimodalBatch {
            event_id: "amb-2".into(),
            vision: Some(vis("v2", "cam1", 5000, img_b)),
            audio: Some(aud("a2", "mic1", 5000, wav_b)),
            ..Default::default()
        },
        &cfg,
        None,
    )
    .unwrap();
    assert_ne!(c1.concept_id, c2.concept_id);

    // Visual-only probe sits between c1 (shift=0) and c2 (shift=3) -> MUST preserve ambiguity!
    let img_mid = render_synthetic_rgba(48, 48, [10, 10, 10], [200, 80, 40], 0, 2, 9);
    let amb = MultimodalCycleLearner::observe_batch_fused(
        &mut rt,
        &MultimodalBatch {
            event_id: "amb-probe".into(),
            vision: Some(vis("vp", "cam2", 9000, img_mid)),
            ..Default::default()
        },
        &cfg,
        None,
    )
    .unwrap();
    assert!(
        amb.ambiguous,
        "expected ambiguity across near-identical visual concepts: {amb:?}"
    );
    assert!(
        amb.provisional,
        "ambiguous observation must create provisional concept"
    );
    assert!(amb.competing_hypotheses.len() >= 2);

    // Temporal misalignment: audio delayed by 10s (> 1.5s sync window) is NOT fused into visual concept.
    let mut bad_clk = aud("a-late", "mic9", 20_000, synth_wav("zera", 130.0));
    bad_clk.clock_domain = "other_clock".to_string();
    let mis = MultimodalCycleLearner::observe_batch_fused(
        &mut rt,
        &MultimodalBatch {
            event_id: "mis-1".into(),
            vision: Some(vis("vm", "cam3", 10_000, img_a)),
            audio: Some(bad_clk),
            ..Default::default()
        },
        &cfg,
        None,
    )
    .unwrap();
    let snap = rt.workspace().read_view().snapshot().unwrap();
    let mis_node = snap.get_node(&mis.concept_id).unwrap();
    let mis_rec = node_to_concept(mis_node).unwrap();
    assert_eq!(
        mis_rec.audio_count, 0,
        "mismatched clock domain / out-of-window audio must be excluded"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn p3_multi_prototype_calibration_merge_split_forget_and_self_output() {
    let (dir, mut rt) = temp_runtime("p3_cont");
    let cfg = MultimodalLearnerConfig::default();
    let base_img = render_synthetic_rgba(48, 48, [20, 20, 20], [210, 70, 50], 0, 0, 7);

    // Self-output / tainted / fictional payloads strictly rejected.
    assert!(!is_permitted_for_learning("self_output", "tts"));
    assert!(!is_permitted_for_learning("learning", "self:model"));
    assert!(MultimodalCycleLearner::observe_batch_fused(
        &mut rt,
        &MultimodalBatch {
            event_id: "self-rej".into(),
            vision: Some(vis("vs", "cam1", 100, base_img.clone())),
            allowed_use: "self_output".into(),
            provenance: "self:render".into(),
            ..Default::default()
        },
        &cfg,
        None,
    )
    .is_err());

    // Bounded multi-prototype updates across lighting shifts (10 observations -> capped at MAX_*_PROTOTYPES = 6).
    let first = MultimodalCycleLearner::observe_batch_fused(
        &mut rt,
        &MultimodalBatch {
            event_id: "mp-0".into(),
            vision: Some(vis("mpv0", "cam1", 1000, base_img.clone())),
            audio: Some(aud("mpa0", "mic1", 1000, synth_wav("luma", 120.0))),
            ..Default::default()
        },
        &cfg,
        None,
    )
    .unwrap();
    let cid = first.concept_id;
    let c_single_src_1 = node_to_concept(
        rt.workspace()
            .read_view()
            .snapshot()
            .unwrap()
            .get_node(&cid)
            .unwrap(),
    )
    .unwrap()
    .confidence;

    for i in 1..10u64 {
        let shifted = render_synthetic_rgba(
            48,
            48,
            [20, 20, 20],
            [210, 70, 50],
            0,
            (i as i16) * 2,
            7 + i,
        );
        let pitch = 120.0 + (i as f32) * 10.0;
        let _ = MultimodalCycleLearner::observe_batch_fused(
            &mut rt,
            &MultimodalBatch {
                event_id: format!("mp-{i}"),
                vision: Some(vis(
                    &format!("mpv{i}"),
                    "cam1",
                    1000 + (i as i64) * 5000,
                    shifted,
                )),
                audio: Some(aud(
                    &format!("mpa{i}"),
                    "mic1",
                    1000 + (i as i64) * 5000,
                    synth_wav("luma", pitch),
                )),
                ..Default::default()
            },
            &cfg,
            None,
        )
        .unwrap();
    }
    let rec_rep = node_to_concept(
        rt.workspace()
            .read_view()
            .snapshot()
            .unwrap()
            .get_node(&cid)
            .unwrap(),
    )
    .unwrap();
    assert!(rec_rep.visual_prototypes.len() <= MAX_VISUAL_PROTOTYPES);
    assert!(rec_rep.audio_prototypes.len() <= MAX_AUDIO_PROTOTYPES);
    assert!(
        rec_rep.audio_prototypes.len() >= 2,
        "must retain multiple speaker/pitch prototypes"
    );

    // Independent corroboration (new source + sensor modality) raises confidence beyond single-source repetition.
    let mut rt_indep_dir = temp_runtime("p3_indep");
    let ind = MultimodalCycleLearner::observe_batch_fused(
        &mut rt_indep_dir.1,
        &MultimodalBatch {
            event_id: "ind-0".into(),
            vision: Some(vis("iv0", "camA", 1000, base_img.clone())),
            audio: Some(aud("ia0", "micB", 1000, synth_wav("luma", 120.0))),
            sensor: Some(sens("is0", "thermC", 1000, Some(30.0), "C", 0.2)),
            ..Default::default()
        },
        &cfg,
        None,
    )
    .unwrap();
    let c_ind = node_to_concept(
        rt_indep_dir
            .1
            .workspace()
            .read_view()
            .snapshot()
            .unwrap()
            .get_node(&ind.concept_id)
            .unwrap(),
    )
    .unwrap()
    .confidence;
    assert!(
        c_ind > c_single_src_1,
        "independent multimodal corroboration must beat fewer modalities"
    );

    // Contradiction lowers calibrated confidence.
    let c_before = rec_rep.confidence;
    let c_after_contra = MultimodalCycleLearner::record_contradiction(&mut rt, &cid).unwrap();
    assert!(
        c_after_contra < c_before,
        "contradiction must lower confidence ({c_before} -> {c_after_contra})"
    );
    let c_after_hit =
        MultimodalCycleLearner::record_prediction_outcome(&mut rt, &cid, true).unwrap();
    assert!(
        c_after_hit > c_after_contra,
        "verified hit raises calibrated confidence"
    );

    // Reversible merge & unmerge + split!
    let other = MultimodalCycleLearner::observe_batch_fused(
        &mut rt,
        &MultimodalBatch {
            event_id: "other-1".into(),
            vision: Some(vis(
                "ov1",
                "cam2",
                90_000,
                render_synthetic_rgba(48, 48, [10, 10, 10], [30, 190, 210], 2, 0, 99),
            )),
            ..Default::default()
        },
        &cfg,
        None,
    )
    .unwrap();
    let merged_id =
        MultimodalCycleLearner::merge_concepts(&mut rt, &cid, &other.concept_id, "same_entity")
            .unwrap();
    let snap_m = rt.workspace().read_view().snapshot().unwrap();
    assert_eq!(snap_m.get_node(&cid).unwrap().lifecycle, VALIDITY_MERGED);
    assert_eq!(
        snap_m.get_node(&other.concept_id).unwrap().lifecycle,
        VALIDITY_MERGED
    );
    assert_eq!(
        snap_m.get_node(&merged_id).unwrap().lifecycle,
        VALIDITY_ACTIVE
    );

    MultimodalCycleLearner::unmerge_concept(&mut rt, &merged_id).unwrap();
    let snap_u = rt.workspace().read_view().snapshot().unwrap();
    assert_eq!(snap_u.get_node(&cid).unwrap().lifecycle, VALIDITY_ACTIVE);
    assert_eq!(
        snap_u.get_node(&other.concept_id).unwrap().lifecycle,
        VALIDITY_ACTIVE
    );

    let split_child = MultimodalCycleLearner::split_concept(
        &mut rt,
        &cid,
        &BTreeSet::from(["obs:mpv0".to_string()]),
        "distinct_subkind",
    )
    .unwrap();
    assert_ne!(split_child, cid);
    assert_eq!(
        rt.workspace()
            .read_view()
            .snapshot()
            .unwrap()
            .get_node(&split_child)
            .unwrap()
            .lifecycle,
        VALIDITY_ACTIVE
    );

    // Controlled forgetting suspends dependent skill!
    let dep_skill = PromotedSkill {
        skill_id: "sk_luma".into(),
        stream: InstructionStream {
            id: "sk_luma".into(),
            author: "test".into(),
            description: "uses luma concept".into(),
            instructions: vec![Instruction {
                id: "ret".into(),
                opcode: Opcode::Return,
                params: Default::default(),
                label: None,
                cost_estimate: 0,
            }],
        },
        base_generation: 1,
        dependencies: BTreeSet::from([cid.clone()]),
        active: true,
        negative_evidence_count: 0,
        negative_evidence_threshold: 3,
    };
    let (snode, sedges) = skill_to_graph_ops(&dep_skill).unwrap();
    rt.transact_graph_and_extension("hcir.test.ext", |g, _| {
        let mut next = g.with_node_added(snode);
        for e in sedges {
            next = next.with_edge_added(e);
        }
        *g = next;
        Ok((None, ()))
    })
    .unwrap();
    MultimodalCycleLearner::forget_concept(&mut rt, &cid, "stale_entry").unwrap();
    let snap_f = rt.workspace().read_view().snapshot().unwrap();
    assert_eq!(snap_f.get_node(&cid).unwrap().lifecycle, VALIDITY_FORGOTTEN);
    assert_eq!(
        snap_f.get_node("skill:sk_luma").unwrap().lifecycle,
        "SUSPENDED"
    );

    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&rt_indep_dir.0);
}

#[test]
fn p6_unseen_symbol_pronunciations_homonyms_and_developmental_units() {
    let (dir, mut rt) = temp_runtime("p6_lang");
    let cfg = MultimodalLearnerConfig::default();

    let wav_env = synth_wav("koro", 130.0);
    let wav_alt = synth_wav("koru", 175.0);

    // Start from sound alone -> unseen Unicode symbol "◈⟡" attached (NO hardcoded table!).
    let c1 = MultimodalCycleLearner::observe_batch_fused(
        &mut rt,
        &MultimodalBatch {
            event_id: "lang-1".into(),
            schema_version: MM_OBS_SCHEMA_VERSION.into(),
            audio: Some(aud("la1", "mic1", 1000, wav_env.clone())),
            ..Default::default()
        },
        &cfg,
        None,
    )
    .unwrap();
    // Before naming: transcription matched_form is None (environmental sound distinct from text!).
    let env_pred =
        MultimodalCycleLearner::query_audio_only(&rt.workspace().read_view(), "q1", &wav_env, &cfg)
            .unwrap();
    assert!(!env_pred.abstained);
    assert_eq!(env_pred.concept_id.as_deref(), Some(c1.concept_id.as_str()));
    assert!(env_pred.matched_form.is_none());

    // Bind unseen symbol "◈⟡" plus contextual pronunciation variants.
    MultimodalCycleLearner::attach_to_concept(
        &mut rt,
        "lang-att-1",
        &c1.concept_id,
        None,
        Some("◈⟡"),
        Some(&aud("la1s", "mic1", 1010, wav_env.clone())),
        "art",
        Some("formal"),
        "tutor",
    )
    .unwrap();
    MultimodalCycleLearner::attach_pronunciation_variant(
        &mut rt,
        "lang-pron-2",
        "◈⟡",
        &aud("la2s", "mic2", 1020, wav_alt),
        "art",
        Some("casual"),
        "tutor",
    )
    .unwrap();
    let snap = rt.workspace().read_view().snapshot().unwrap();
    let prons = lookup_pronunciations_for_form(&snap, "◈⟡", None);
    assert_eq!(
        prons.len(),
        2,
        "one written form must store multiple contextual pronunciations"
    );
    assert!(prons.iter().any(|(_, c, _)| c.as_deref() == Some("formal")));
    assert!(prons.iter().any(|(_, c, _)| c.as_deref() == Some("casual")));

    // Second concept shares the same written form in a DIFFERENT context -> homonym requires context hint!
    let c2 = MultimodalCycleLearner::observe_batch_fused(
        &mut rt,
        &MultimodalBatch {
            event_id: "lang-2".into(),
            text: Some(RawTextStimulus {
                obs_id: "lt2".into(),
                source_id: "txt1".into(),
                acquisition_ms: 5000,
                clock_domain: "mono".into(),
                text: "◈⟡".into(),
                language_tag: "art".into(),
                context_key: Some("music".into()),
            }),
            ..Default::default()
        },
        &cfg,
        None,
    )
    .unwrap();
    assert_ne!(c1.concept_id, c2.concept_id);
    let amb =
        MultimodalCycleLearner::query_text_only(&rt.workspace().read_view(), "qt-amb", "◈⟡", None)
            .unwrap();
    assert!(amb.abstained && amb.ambiguous_candidates.len() == 2);
    let disamb = MultimodalCycleLearner::query_text_only(
        &rt.workspace().read_view(),
        "qt-ok",
        "◈⟡",
        Some("music"),
    )
    .unwrap();
    assert_eq!(disamb.concept_id.as_deref(), Some(c2.concept_id.as_str()));

    // Unsupervised acoustic segment codes & grapheme bigram discovery are deterministic and non-empty.
    let frames = NativePerceptionCore
        .speech_frames_from_wav_robust(&wav_env, true)
        .unwrap();
    let mfccs: Vec<Vec<f32>> = frames.into_iter().map(|f| f.mfcc_cmvn).collect();
    let codes = extract_acoustic_segment_codes(&mfccs);
    assert!(!codes.is_empty());
    assert_eq!(codes, extract_acoustic_segment_codes(&mfccs));
    assert_eq!(discover_grapheme_bigrams("◈⟡◈"), vec!["◈⟡", "⟡◈"]);

    let _ = std::fs::remove_dir_all(&dir);
}
