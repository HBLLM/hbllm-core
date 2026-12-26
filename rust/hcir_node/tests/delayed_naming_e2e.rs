//! End-to-end Section 3 Delayed Naming acceptance test through production
//! `NodeServerState`, `VerifiedGrant`, `ScopedWorkspacePort`, `hcir.mind.v2` typed graph,
//! `NativePerceptionCore`, `SensorFusionEngine`, `DeviceDispatchOwner`, and
//! `LearningFeedbackGate` — including full restart, cross-workspace isolation,
//! idempotent replay, homonym disambiguation, correction/skill-suspension, and
//! simulated effect receipts.

use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use hbllm_hcir_codec::{Instruction, InstructionStream, Opcode};
use hbllm_hcir_cognition::hbllm_hcir_graph::GraphState;
use hbllm_hcir_cognition::hbllm_perception_rs::ffi::NativePerceptionCore;
use hbllm_hcir_cognition::{
    node_to_concept, node_to_skill, render_synthetic_rgba, skill_to_graph_ops, DelayedNamingEvent,
    FeedbackDisposition, FeedbackOutcome, LearningFeedbackGate, MultimodalCycleLearner,
    MultimodalLearnerConfig, PendingIntent, PromotedSkill, RawAudioStimulus, RawUnlabeledEpisode,
    RawVisionStimulus, SensorFusionEngine, SensorSample, EDGE_TYPE_CO_OCCURS_WITH,
    EDGE_TYPE_NAMED_BY, EDGE_TYPE_SUPERSEDES, NODE_TYPE_CONCEPT, VALIDITY_SUPERSEDED,
};
use hbllm_hcir_kernel::WorkspaceRuntime;
use hbllm_hcir_vm::{DeviceDispatchOwner, EffectIntent, EffectLifecycleState, TransportOutcome};
use hbllm_node::{AtomicDocumentStore, AuthService, NodeServerState, SessionKey};

fn tmp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("hbllm_delayed_naming_{label}_{nanos}"));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn open_runtime_for(
    state: &NodeServerState,
    key: SessionKey,
) -> (WorkspaceRuntime, hbllm_node::VerifiedGrant) {
    let grant = state
        .issue_local_grant(
            key.clone(),
            BTreeSet::from([
                "kb.read".to_string(),
                "kb.write".to_string(),
                "state.write".to_string(),
                "motor.actuate".to_string(),
            ]),
            false,
            300_000,
        )
        .unwrap();
    state
        .host
        .set_access(&key.tenant_id, &key.workspace_id, &key.principal_id, true)
        .unwrap();
    let ws = state
        .host
        .open(&key.tenant_id, &key.workspace_id, &key.principal_id)
        .unwrap();
    let snap = hbllm_node::state_persist::partition_snapshot_path(&state.data_dir, ws.partition());
    drop(ws);
    let (rt, _) = WorkspaceRuntime::open_or_attach(
        state.host.clone(),
        &key.tenant_id,
        &key.workspace_id,
        &key.principal_id,
        &snap,
        vec![],
        &BTreeSet::new(),
    )
    .unwrap();
    (rt, grant)
}

fn count_edges(graph: &GraphState, etype: &str) -> usize {
    graph
        .edges
        .values()
        .filter(|e| e.edge_type == etype)
        .count()
}

#[test]
fn section3_delayed_naming_full_production_lifecycle() {
    let dir = tmp_dir("e2e");
    let cfg = MultimodalLearnerConfig::default();
    let core = NativePerceptionCore;

    let key_alice = SessionKey {
        tenant_id: "tenant-mm".into(),
        workspace_id: "ws-alpha".into(),
        principal_id: "alice".into(),
    };
    let key_bob = SessionKey {
        tenant_id: "tenant-mm".into(),
        workspace_id: "ws-beta".into(),
        principal_id: "bob".into(),
    };

    // Pure raw sensory stimuli (ZERO labels / object IDs / filenames exposed to learner!).
    let img_0 = render_synthetic_rgba(48, 48, [18, 22, 30], [235, 65, 55], 0, 0, 1);
    let img_0_heldout = render_synthetic_rgba(48, 48, [18, 22, 30], [235, 65, 55], 0, 14, 99);
    let img_1 = render_synthetic_rgba(48, 48, [20, 28, 20], [50, 210, 85], 1, 0, 2);
    let img_2 = render_synthetic_rgba(48, 48, [26, 22, 16], [55, 115, 240], 2, 0, 3);
    let img_distractor = render_synthetic_rgba(48, 48, [215, 215, 215], [25, 25, 25], 1, 0, 77);

    // Distinct acoustic waveforms (different syllable rhythms; held-out uses higher speaker pitch).
    let wav_0_train = core
        .synthesize_text_wav("boma", 16_000, 125.0, 0.08)
        .unwrap();
    let wav_0_heldout = core
        .synthesize_text_wav("boma", 16_000, 185.0, 0.075)
        .unwrap();
    let wav_1_train = core
        .synthesize_text_wav("tiko", 16_000, 130.0, 0.08)
        .unwrap();
    let wav_2_train = core
        .synthesize_text_wav("lupa", 16_000, 120.0, 0.08)
        .unwrap();

    // ── Phase 1 & 2: Unlabeled discovery, delayed naming (synonyms + homonym), replay dedup ──
    let (cid_0, cid_1, cid_2, count_before_replay, conf_before_replay) = {
        let docs = AtomicDocumentStore::open_or_create(dir.join("documents.json")).unwrap();
        let state =
            NodeServerState::try_new(AuthService::new("mm-secret-key"), docs, dir.clone()).unwrap();
        let (mut rt_a, _) = open_runtime_for(&state, key_alice.clone());

        let (cid_0, r0) = MultimodalCycleLearner::observe_unlabeled(
            &mut rt_a,
            &RawUnlabeledEpisode {
                event_id: "ep-001".into(),
                vision: RawVisionStimulus {
                    obs_id: "obs-v0".into(),
                    source_id: "cam-0".into(),
                    acquisition_ms: 1_000,
                    clock_domain: "mono".into(),
                    width: 48,
                    height: 48,
                    rgba: img_0.clone(),
                },
                audio: Some(RawAudioStimulus {
                    obs_id: "obs-a0".into(),
                    source_id: "mic-0".into(),
                    acquisition_ms: 1_120,
                    clock_domain: "mono".into(),
                    wav_bytes: wav_0_train.clone(),
                }),
                sensor: Some(SensorSample {
                    sample_id: "obs-s0".into(),
                    sensor_id: "therm-0".into(),
                    value: Some(24.0),
                    timestamp_ms: 1_050,
                    unit: "C".into(),
                    reference_frame: "lab".into(),
                    calibration_rev: 1,
                    uncertainty: 0.4,
                }),
            },
            &cfg,
        )
        .unwrap();
        assert!(!r0);

        // Time-shifted audio distractor (dt = 20_000ms > sync_window_ms) must NOT gain CO_OCCURS_WITH.
        let (cid_1, _) = MultimodalCycleLearner::observe_unlabeled(
            &mut rt_a,
            &RawUnlabeledEpisode {
                event_id: "ep-002".into(),
                vision: RawVisionStimulus {
                    obs_id: "obs-v1".into(),
                    source_id: "cam-0".into(),
                    acquisition_ms: 5_000,
                    clock_domain: "mono".into(),
                    width: 48,
                    height: 48,
                    rgba: img_1.clone(),
                },
                audio: Some(RawAudioStimulus {
                    obs_id: "obs-a1-late".into(),
                    source_id: "mic-0".into(),
                    acquisition_ms: 25_000,
                    clock_domain: "mono".into(),
                    wav_bytes: wav_1_train.clone(),
                }),
                sensor: Some(SensorSample {
                    sample_id: "obs-s1".into(),
                    sensor_id: "therm-0".into(),
                    value: Some(68.0),
                    timestamp_ms: 5_040,
                    unit: "C".into(),
                    reference_frame: "lab".into(),
                    calibration_rev: 1,
                    uncertainty: 0.5,
                }),
            },
            &cfg,
        )
        .unwrap();

        let (cid_2, _) = MultimodalCycleLearner::observe_unlabeled(
            &mut rt_a,
            &RawUnlabeledEpisode {
                event_id: "ep-003".into(),
                vision: RawVisionStimulus {
                    obs_id: "obs-v2".into(),
                    source_id: "cam-0".into(),
                    acquisition_ms: 9_000,
                    clock_domain: "mono".into(),
                    width: 48,
                    height: 48,
                    rgba: img_2.clone(),
                },
                audio: Some(RawAudioStimulus {
                    obs_id: "obs-a2".into(),
                    source_id: "mic-0".into(),
                    acquisition_ms: 9_100,
                    clock_domain: "mono".into(),
                    wav_bytes: wav_2_train.clone(),
                }),
                sensor: None,
            },
            &cfg,
        )
        .unwrap();
        assert_ne!(
            cid_0, cid_1,
            "sim check failed: cid_0={cid_0} cid_1={cid_1} cid_2={cid_2}"
        );
        assert_ne!(cid_1, cid_2);
        assert_ne!(cid_0, cid_2);

        // Verify late audio distractor did NOT emit CO_OCCURS_WITH with obs-v1.
        let g_mid = rt_a.workspace().read_view().snapshot().unwrap();
        assert!(!g_mid.edges.values().any(|e| {
            e.edge_type == EDGE_TYPE_CO_OCCURS_WITH
                && ((e.sources[0] == "obs:obs-v1" && e.targets[0] == "obs:obs-a1-late")
                    || (e.sources[0] == "obs:obs-a1-late" && e.targets[0] == "obs:obs-v1"))
        }));
        assert_eq!(
            g_mid.nodes_of_type(NODE_TYPE_CONCEPT).len(),
            3,
            "3 unfamiliar objects must form 3 distinct opaque concepts"
        );

        // Delayed naming: concept 0 receives TWO synonyms ("zorp", "kalu") + spoken WAV.
        let (n0_a, _) = MultimodalCycleLearner::bind_delayed_name(
            &mut rt_a,
            &DelayedNamingEvent {
                event_id: "name-0a".into(),
                vision: RawVisionStimulus {
                    obs_id: "obs-nv0a".into(),
                    source_id: "cam-0".into(),
                    acquisition_ms: 30_000,
                    clock_domain: "mono".into(),
                    width: 48,
                    height: 48,
                    rgba: img_0.clone(),
                },
                written_form: Some("zorp".into()),
                spoken_wav: Some(RawAudioStimulus {
                    obs_id: "obs-na0a".into(),
                    source_id: "mic-0".into(),
                    acquisition_ms: 30_020,
                    clock_domain: "mono".into(),
                    wav_bytes: wav_0_train.clone(),
                }),
                language_tag: "art".into(),
                context_key: None,
                provenance: "teacher-utterance-1".into(),
            },
            &cfg,
        )
        .unwrap();
        assert_eq!(n0_a, cid_0);

        MultimodalCycleLearner::bind_delayed_name(
            &mut rt_a,
            &DelayedNamingEvent {
                event_id: "name-0b".into(),
                vision: RawVisionStimulus {
                    obs_id: "obs-nv0b".into(),
                    source_id: "cam-0".into(),
                    acquisition_ms: 31_000,
                    clock_domain: "mono".into(),
                    width: 48,
                    height: 48,
                    rgba: img_0.clone(),
                },
                written_form: Some("kalu".into()),
                spoken_wav: None,
                language_tag: "art".into(),
                context_key: None,
                provenance: "teacher-utterance-2".into(),
            },
            &cfg,
        )
        .unwrap();

        // Homonym "pira" bound to concept 1 in "kitchen" and concept 2 in "workshop".
        MultimodalCycleLearner::bind_delayed_name(
            &mut rt_a,
            &DelayedNamingEvent {
                event_id: "name-h1".into(),
                vision: RawVisionStimulus {
                    obs_id: "obs-nh1".into(),
                    source_id: "cam-0".into(),
                    acquisition_ms: 32_000,
                    clock_domain: "mono".into(),
                    width: 48,
                    height: 48,
                    rgba: img_1.clone(),
                },
                written_form: Some("pira".into()),
                spoken_wav: None,
                language_tag: "art".into(),
                context_key: Some("kitchen".into()),
                provenance: "teacher-homonym-1".into(),
            },
            &cfg,
        )
        .unwrap();
        MultimodalCycleLearner::bind_delayed_name(
            &mut rt_a,
            &DelayedNamingEvent {
                event_id: "name-h2".into(),
                vision: RawVisionStimulus {
                    obs_id: "obs-nh2".into(),
                    source_id: "cam-0".into(),
                    acquisition_ms: 33_000,
                    clock_domain: "mono".into(),
                    width: 48,
                    height: 48,
                    rgba: img_2.clone(),
                },
                written_form: Some("pira".into()),
                spoken_wav: None,
                language_tag: "art".into(),
                context_key: Some("workshop".into()),
                provenance: "teacher-homonym-2".into(),
            },
            &cfg,
        )
        .unwrap();

        // Capture concept 0 stats before replay.
        let g_pre = rt_a.workspace().read_view().snapshot().unwrap();
        let c0_pre = node_to_concept(g_pre.get_node(&cid_0).unwrap()).unwrap();
        let named_edges_pre = count_edges(&g_pre, EDGE_TYPE_NAMED_BY);

        // Replay identical naming event: MUST be idempotent (zero confidence/edge inflation).
        let (re_cid, replayed) = MultimodalCycleLearner::bind_delayed_name(
            &mut rt_a,
            &DelayedNamingEvent {
                event_id: "name-0a".into(),
                vision: RawVisionStimulus {
                    obs_id: "obs-nv0a".into(),
                    source_id: "cam-0".into(),
                    acquisition_ms: 30_000,
                    clock_domain: "mono".into(),
                    width: 48,
                    height: 48,
                    rgba: img_0.clone(),
                },
                written_form: Some("zorp".into()),
                spoken_wav: Some(RawAudioStimulus {
                    obs_id: "obs-na0a".into(),
                    source_id: "mic-0".into(),
                    acquisition_ms: 30_020,
                    clock_domain: "mono".into(),
                    wav_bytes: wav_0_train.clone(),
                }),
                language_tag: "art".into(),
                context_key: None,
                provenance: "teacher-utterance-1".into(),
            },
            &cfg,
        )
        .unwrap();
        assert!(replayed);
        assert_eq!(re_cid, cid_0);
        let g_post = rt_a.workspace().read_view().snapshot().unwrap();
        let c0_post = node_to_concept(g_post.get_node(&cid_0).unwrap()).unwrap();
        assert_eq!(c0_post.member_count, c0_pre.member_count);
        assert_eq!(c0_post.confidence, c0_pre.confidence);
        assert_eq!(count_edges(&g_post, EDGE_TYPE_NAMED_BY), named_edges_pre);

        // Register a dependent executable skill node tied to concept 0 to verify suspension on correction.
        let sk = PromotedSkill {
            skill_id: "sk_obj0".into(),
            stream: InstructionStream {
                id: "sk_obj0".into(),
                author: "mm-test".into(),
                description: "depends on kalu binding".into(),
                instructions: vec![Instruction {
                    id: "r".into(),
                    opcode: Opcode::Return,
                    params: Default::default(),
                    label: None,
                    cost_estimate: 0,
                }],
            },
            base_generation: 1,
            dependencies: BTreeSet::from([cid_0.clone()]),
            active: true,
            negative_evidence_count: 0,
            negative_evidence_threshold: 3,
        };
        let (sk_node, sk_edges) = skill_to_graph_ops(&sk).unwrap();
        rt_a.transact_graph_and_extension("hcir.mm.seen_events.v1", |g, _| {
            let mut n = g.with_node_added(sk_node);
            for e in sk_edges {
                n = n.with_edge_added(e);
            }
            *g = n;
            Ok((None, ()))
        })
        .unwrap();

        (cid_0, cid_1, cid_2, c0_pre.member_count, c0_pre.confidence)
    };

    // ── Phase 3: FULL RESTART — held-out queries & cross-workspace isolation ──
    {
        let docs = AtomicDocumentStore::open_or_create(dir.join("documents.json")).unwrap();
        let state =
            NodeServerState::try_new(AuthService::new("mm-secret-key"), docs, dir.clone()).unwrap();
        let (mut rt_a, _) = open_runtime_for(&state, key_alice.clone());
        let rv_a = rt_a.workspace().read_view();

        // Held-out new view (brightness shifted + noise) -> predicts cid_0 + synonyms + evidence!
        let pv = MultimodalCycleLearner::query_visual(&rv_a, "q-v0", &img_0_heldout, 48, 48, &cfg)
            .unwrap();
        assert!(!pv.abstained);
        assert_eq!(pv.concept_id.as_deref(), Some(cid_0.as_str()));
        assert!(pv.names.contains(&"zorp".to_string()));
        assert!(pv.names.contains(&"kalu".to_string()));
        assert!(!pv.evidence_obs_ids.is_empty());

        // Audio-only query (different speaker pitch & speed!) -> matches cid_0 via DTW.
        let pa =
            MultimodalCycleLearner::query_audio_only(&rv_a, "q-a0", &wav_0_heldout, &cfg).unwrap();
        assert!(!pa.abstained, "audio-only query failed: {pa:?}");
        assert_eq!(pa.concept_id.as_deref(), Some(cid_0.as_str()));

        // Text-only synonyms & homonym disambiguation.
        assert_eq!(
            MultimodalCycleLearner::query_text_only(&rv_a, "q-tz", "zorp", None)
                .unwrap()
                .concept_id
                .as_deref(),
            Some(cid_0.as_str())
        );
        let hom_amb =
            MultimodalCycleLearner::query_text_only(&rv_a, "q-hp-amb", "pira", None).unwrap();
        assert!(hom_amb.abstained);
        assert_eq!(hom_amb.ambiguous_candidates.len(), 2);
        assert_eq!(
            MultimodalCycleLearner::query_text_only(&rv_a, "q-hp-k", "pira", Some("kitchen"))
                .unwrap()
                .concept_id
                .as_deref(),
            Some(cid_1.as_str())
        );
        assert_eq!(
            MultimodalCycleLearner::query_text_only(&rv_a, "q-hp-w", "pira", Some("workshop"))
                .unwrap()
                .concept_id
                .as_deref(),
            Some(cid_2.as_str())
        );

        // Incomplete sensor (None != 0.0) & incompatible unit ("K" vs "C") MUST abstain.
        let miss = MultimodalCycleLearner::query_sensor_only(
            &rv_a,
            "q-smiss",
            &SensorSample {
                sample_id: "qs1".into(),
                sensor_id: "therm-0".into(),
                value: None,
                timestamp_ms: 40_000,
                unit: "C".into(),
                reference_frame: "lab".into(),
                calibration_rev: 1,
                uncertainty: 0.4,
            },
        )
        .unwrap();
        assert!(miss.abstained);
        let bad_u = MultimodalCycleLearner::query_sensor_only(
            &rv_a,
            "q-sunit",
            &SensorSample {
                sample_id: "qs2".into(),
                sensor_id: "therm-0".into(),
                value: Some(24.0),
                timestamp_ms: 40_001,
                unit: "K".into(),
                reference_frame: "lab".into(),
                calibration_rev: 1,
                uncertainty: 0.4,
            },
        )
        .unwrap();
        assert!(bad_u.abstained);

        // Unrelated distractor object MUST abstain.
        let pd =
            MultimodalCycleLearner::query_visual(&rv_a, "q-dist", &img_distractor, 48, 48, &cfg)
                .unwrap();
        assert!(pd.abstained);

        // Cross-workspace isolation: Bob recalls ZERO of Alice's associations.
        let (rt_b, _) = open_runtime_for(&state, key_bob);
        let rv_b = rt_b.workspace().read_view();
        assert!(
            MultimodalCycleLearner::query_text_only(&rv_b, "qb-t", "zorp", None)
                .unwrap()
                .abstained
        );
        assert!(
            MultimodalCycleLearner::query_visual(&rv_b, "qb-v", &img_0, 48, 48, &cfg)
                .unwrap()
                .abstained
        );
        assert!(
            MultimodalCycleLearner::query_audio_only(&rv_b, "qb-a", &wav_0_train, &cfg)
                .unwrap()
                .abstained
        );

        // ── Phase 4: Correction & supersession (suspends dependent skill) ──
        MultimodalCycleLearner::correct_name_binding(
            &mut rt_a,
            "kalu",
            &cid_0,
            &cid_1,
            None,
            "teacher correction: kalu denotes object 1",
            "correction-evt-1",
            Some("sk_obj0"),
        )
        .unwrap();

        let c0_check = node_to_concept(
            rt_a.workspace()
                .read_view()
                .snapshot()
                .unwrap()
                .get_node(&cid_0)
                .unwrap(),
        )
        .unwrap();
        assert_eq!(c0_check.member_count, count_before_replay);
        assert_eq!(c0_check.confidence, conf_before_replay);
    }

    // ── Phase 4b & 5: SECOND RESTART verifies supersession, skill suspension & simulated action ──
    {
        let docs = AtomicDocumentStore::open_or_create(dir.join("documents.json")).unwrap();
        let state =
            NodeServerState::try_new(AuthService::new("mm-secret-key"), docs, dir.clone()).unwrap();
        let (rt_a, grant_a) = open_runtime_for(&state, key_alice);
        let g = rt_a.workspace().read_view().snapshot().unwrap();

        assert_eq!(
            MultimodalCycleLearner::query_text_only(
                &rt_a.workspace().read_view(),
                "q-after-fix",
                "kalu",
                None
            )
            .unwrap()
            .concept_id
            .as_deref(),
            Some(cid_1.as_str())
        );
        assert!(g.edges.values().any(|e| {
            e.edge_type == EDGE_TYPE_NAMED_BY
                && e.properties.get("validity_state").map(String::as_str)
                    == Some(VALIDITY_SUPERSEDED)
        }));
        assert!(count_edges(&g, EDGE_TYPE_SUPERSEDES) >= 1);
        let sk_after = node_to_skill(g.get_node("skill:sk_obj0").unwrap()).unwrap();
        assert!(
            !sk_after.active,
            "dependent skill must be suspended after binding correction"
        );

        // Bounded simulated action + outcome delta + lost-ack/denied/duplicate safety checks.
        let owner = DeviceDispatchOwner::open(dir.join("sim_effects.ledger.json")).unwrap();
        let part_key = rt_a.workspace().partition().canonical_id();
        let gen = owner.grant_device("heater-sim-1", &part_key, &grant_a.key().principal_id);

        let sim_payload = r#"{"setpoint_c":28.0,"simulated":true}"#;
        let sim_intent = EffectIntent {
            operation_id: "op-sim-1".into(),
            actuator_id: "heater-sim-1".into(),
            partition_key: part_key.clone(),
            principal_id: grant_a.key().principal_id.clone(),
            payload_json: sim_payload.into(),
            payload_digest: EffectIntent::compute_payload_digest(sim_payload),
            deadline_ms: 99_999,
            simulated: true,
        };
        let sim_rec = owner
            .dispatch(&sim_intent, 1_000, None, &|_| {
                TransportOutcome::AckReported("sim-ack".into())
            })
            .unwrap();
        assert_eq!(sim_rec.state, EffectLifecycleState::Simulated);
        assert!(!sim_rec.reward_emitted);

        // Compare pre/post sensor observation delta via SensorFusionEngine.
        let sf = SensorFusionEngine::new();
        let s_before = SensorSample {
            sample_id: "act-before".into(),
            sensor_id: "therm-0".into(),
            value: Some(24.0),
            timestamp_ms: 10_000,
            unit: "C".into(),
            reference_frame: "lab".into(),
            calibration_rev: 1,
            uncertainty: 0.4,
        };
        let s_after = SensorSample {
            sample_id: "act-after".into(),
            sensor_id: "therm-0".into(),
            value: Some(28.0),
            timestamp_ms: 12_000,
            unit: "C".into(),
            reference_frame: "lab".into(),
            calibration_rev: 1,
            uncertainty: 0.4,
        };
        let delta = sf.compute_delta(&s_before, &s_after).unwrap();
        assert!((delta.delta - 4.0).abs() < 1e-9);
        assert!((delta.rate_per_sec - 2.0).abs() < 1e-9);

        // Lost ack -> Unknown (zero reward, blocks blind retry).
        let lost_payload = r#"{"setpoint_c":30.0}"#;
        let lost_intent = EffectIntent {
            operation_id: "op-lost-1".into(),
            actuator_id: "heater-sim-1".into(),
            partition_key: part_key.clone(),
            principal_id: grant_a.key().principal_id.clone(),
            payload_json: lost_payload.into(),
            payload_digest: EffectIntent::compute_payload_digest(lost_payload),
            deadline_ms: 99_999,
            simulated: false,
        };
        let lost_rec = owner
            .dispatch(&lost_intent, 1_000, None, &|_| TransportOutcome::LostAck)
            .unwrap();
        assert_eq!(lost_rec.state, EffectLifecycleState::Unknown);
        assert!(!lost_rec.reward_emitted);
        assert!(owner
            .dispatch(&lost_intent, 1_001, None, &|_| {
                TransportOutcome::AckReported("retry".into())
            })
            .is_err());

        // Feedback gate blocks duplicate receipts and unverified outcomes.
        let mut gate = LearningFeedbackGate::new();
        gate.register_intent(PendingIntent {
            intent_id: "i1".into(),
            operation_id: "op-sim-1".into(),
            device_generation: gen,
            expected_source_id: "therm-0".into(),
        });
        let sim_fb = FeedbackOutcome {
            receipt_id: "rcpt-sim-1".into(),
            intent_id: Some("i1".into()),
            operation_id: Some("op-sim-1".into()),
            device_generation: Some(gen),
            source_id: "therm-0".into(),
            bridge_present: true,
            verified: false, // simulated outcome never masquerades as real verified reward!
            reward: 10,
        };
        assert_eq!(gate.admit(&sim_fb), FeedbackDisposition::DiagnosticOnly);
        assert_eq!(gate.admit(&sim_fb), FeedbackDisposition::DiagnosticOnly);
        assert_eq!(gate.total_reward, 0);
        assert_eq!(gate.rule_updates, 0);

        // Verified feedback is admitted once; replaying the same receipt_id is rejected as duplicate.
        gate.register_intent(PendingIntent {
            intent_id: "i-ver".into(),
            operation_id: "op-ver-1".into(),
            device_generation: gen,
            expected_source_id: "therm-0".into(),
        });
        let ver_fb = FeedbackOutcome {
            receipt_id: "rcpt-ver-1".into(),
            intent_id: Some("i-ver".into()),
            operation_id: Some("op-ver-1".into()),
            device_generation: Some(gen),
            source_id: "therm-0".into(),
            bridge_present: true,
            verified: true,
            reward: 1,
        };
        assert_eq!(
            gate.admit(&ver_fb),
            FeedbackDisposition::AcceptedForLearning
        );
        assert_eq!(gate.admit(&ver_fb), FeedbackDisposition::RejectedDuplicate);
        assert_eq!(gate.total_reward, 1);
        assert_eq!(gate.rule_updates, 1);

        // Revoked device denies dispatch cleanly.
        owner.revoke_device("heater-sim-1");
        let den_payload = r#"{"setpoint_c":19.0}"#;
        let den_intent = EffectIntent {
            operation_id: "op-denied-1".into(),
            actuator_id: "heater-sim-1".into(),
            partition_key: part_key,
            principal_id: grant_a.key().principal_id.clone(),
            payload_json: den_payload.into(),
            payload_digest: EffectIntent::compute_payload_digest(den_payload),
            deadline_ms: 99_999,
            simulated: false,
        };
        let den_res = owner.dispatch(&den_intent, 2_000, None, &|_| {
            panic!("revoked device must never invoke transport")
        });
        assert!(den_res.is_err() || den_res.unwrap().state == EffectLifecycleState::Denied);

        let _ = fs::remove_dir_all(&dir);
    }
}

#[test]
fn mm3_audio_transcribe_and_mm4_chat_completions_grounded_outputs() {
    use hbllm_node::entrypoints::base64_encode;
    use hbllm_node::{dispatch_catalog_http_real, find_entrypoint};

    let dir = tmp_dir("mm3_mm4_http");
    let docs = AtomicDocumentStore::open_or_create(dir.join("documents.json")).unwrap();
    let state =
        NodeServerState::try_new(AuthService::new("mm-http-secret"), docs, dir.clone()).unwrap();
    let key = SessionKey {
        tenant_id: "tenant-h".into(),
        workspace_id: "ws-h".into(),
        principal_id: "user-h".into(),
    };
    let (rt_init, grant) = open_runtime_for(&state, key.clone());
    drop(rt_init);

    let core = NativePerceptionCore;
    let wav = core
        .synthesize_text_wav("boma", 16_000, 125.0, 0.08)
        .unwrap();
    let wav_b64 = base64_encode(&wav);

    let (ep_aud, params_aud) = find_entrypoint("HTTP", "POST", "/v1/audio/transcribe").unwrap();
    let body_aud = serde_json::json!({"audio_base64": wav_b64}).to_string();

    // MM3 negative: unlearned workspace MUST return 503 provider_unavailable (NOT fake 200 transcript!).
    let reply_unlearned = dispatch_catalog_http_real(
        &state,
        ep_aud,
        params_aud.clone(),
        None,
        Some(&grant),
        body_aud.as_bytes(),
        10_000,
    );
    assert_eq!(reply_unlearned.code, 503, "body={}", reply_unlearned.body);
    let j_unlearned: serde_json::Value = serde_json::from_str(&reply_unlearned.body).unwrap();
    assert_eq!(j_unlearned["error"], "provider_unavailable");
    assert!(j_unlearned["diagnostics"]["frame_count"].as_u64().unwrap() > 0);
    assert!(j_unlearned.get("text").is_none());

    // MM4 negative: empty workspace MUST abstain honestly (NOT return raw hcir:<digest>!).
    let (ep_chat, params_chat) = find_entrypoint("HTTP", "POST", "/v1/chat/completions").unwrap();
    let body_chat = serde_json::json!({
        "idempotency_key": "mm4-empty-1",
        "messages": [{"role": "user", "content": "what is zorp"}]
    })
    .to_string();
    let reply_empty = dispatch_catalog_http_real(
        &state,
        ep_chat,
        params_chat.clone(),
        None,
        Some(&grant),
        body_chat.as_bytes(),
        10_000,
    );
    assert_eq!(reply_empty.code, 200, "body={}", reply_empty.body);
    let j_empty: serde_json::Value = serde_json::from_str(&reply_empty.body).unwrap();
    let content_empty = j_empty["choices"][0]["message"]["content"]
        .as_str()
        .unwrap();
    assert!(
        !content_empty.starts_with("hcir:"),
        "chat completion must not return raw receipt string as content: {content_empty}"
    );
    assert!(
        content_empty.contains("do not have sufficient grounded evidence"),
        "unexpected empty content: {content_empty}"
    );
    assert!(j_empty["hcir_receipt"]["turn"]["receipt_digest"].is_string());

    // Teach spoken + written form "zorp" using a fresh attached runtime handle (post-HTTP turn),
    // then re-test MM3 & MM4!
    let (mut rt, _) = open_runtime_for(&state, key);
    let img = render_synthetic_rgba(48, 48, [18, 22, 30], [235, 65, 55], 0, 0, 1);
    let cfg = MultimodalLearnerConfig::default();
    MultimodalCycleLearner::bind_delayed_name(
        &mut rt,
        &DelayedNamingEvent {
            event_id: "http-name-1".into(),
            vision: RawVisionStimulus {
                obs_id: "http-v1".into(),
                source_id: "cam".into(),
                acquisition_ms: 1_000,
                clock_domain: "mono".into(),
                width: 48,
                height: 48,
                rgba: img,
            },
            written_form: Some("zorp".into()),
            spoken_wav: Some(RawAudioStimulus {
                obs_id: "http-a1".into(),
                source_id: "mic".into(),
                acquisition_ms: 1_020,
                clock_domain: "mono".into(),
                wav_bytes: wav.clone(),
            }),
            language_tag: "art".into(),
            context_key: None,
            provenance: "http-teacher".into(),
        },
        &cfg,
    )
    .unwrap();
    drop(rt);

    // MM3 positive: learned acoustic prototype matches spoken WAV (at different pitch!).
    let wav_q = core
        .synthesize_text_wav("boma", 16_000, 185.0, 0.075)
        .unwrap();
    let body_aud_q = serde_json::json!({"audio_base64": base64_encode(&wav_q)}).to_string();
    let reply_learned = dispatch_catalog_http_real(
        &state,
        ep_aud,
        params_aud,
        None,
        Some(&grant),
        body_aud_q.as_bytes(),
        11_000,
    );
    assert_eq!(reply_learned.code, 200, "body={}", reply_learned.body);
    let j_learned: serde_json::Value = serde_json::from_str(&reply_learned.body).unwrap();
    assert_eq!(j_learned["text"], "zorp");
    assert_eq!(j_learned["source"], "learned_acoustic_dtw");
    assert!(j_learned["diagnostics"]["frame_count"].as_u64().unwrap() > 0);

    // MM4 positive: returns grounded answer mentioning "zorp" & opaque concept ID, separate from hcir_receipt.
    let body_chat2 = serde_json::json!({
        "idempotency_key": "mm4-grounded-2",
        "messages": [{"role": "user", "content": "what is zorp"}]
    })
    .to_string();
    let reply_grounded = dispatch_catalog_http_real(
        &state,
        ep_chat,
        params_chat,
        None,
        Some(&grant),
        body_chat2.as_bytes(),
        11_000,
    );
    assert_eq!(reply_grounded.code, 200, "body={}", reply_grounded.body);
    let j_g: serde_json::Value = serde_json::from_str(&reply_grounded.body).unwrap();
    let content_g = j_g["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(
        content_g.contains("zorp") && content_g.contains("concept:"),
        "got: {content_g}"
    );
    assert!(j_g["response_plan"]["plan_digest"].is_string());
    assert!(j_g["hcir_receipt"]["turn"]["receipt_digest"].is_string());

    let _ = fs::remove_dir_all(&dir);
}
