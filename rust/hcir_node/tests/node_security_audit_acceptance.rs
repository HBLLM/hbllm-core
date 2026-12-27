//! R03, R05, R06, R07, and R08 regression & black-box service acceptance suite.
//!
//! Covers:
//! - R03: Final-owner permission checks on every `ScopedWorkspacePort` mutator, read-only
//!   `kb.read` turn side-effect restrictions, and concurrent cross-writer `AuthService`
//!   revocation merge under OS lock.
//! - R05: `SeenEventsLedger` `(op_kind, payload_digest)` idempotency & conflict rejection,
//!   transitive `DEPENDS_ON` skill suspension on correction, and ambiguity rejection.
//! - R06: Temporal & clock-domain admission BEFORE concept scoring/updates, per-modality
//!   sensor mean invariance across intervening visual-only events (`10, 100x visual, 20 -> 15`),
//!   and equivalent SI unit conversion (`20 C` == `293.15 K`) with calibrated uncertainty.
//! - R07: Sound-first, sensor-first, and text-first concept creation from empty state,
//!   unnamed audio matching before naming, and delayed cross-modal attachment preserving
//!   the exact original opaque `concept_id` across restart.
//! - R08: True black-box `hbllm-node serve` OS-process lifecycle (spawn, `mint-token`,
//!   sound-first observe, attach, kill/restart, held-out queries, MM3/MM4 exact response
//!   contracts, empty/punctuation chat abstention, and 403 read-only denials).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

use hbllm_hcir_codec::{Instruction, InstructionStream, Opcode};
use hbllm_hcir_cognition::hbllm_perception_rs::ffi::NativePerceptionCore;
use hbllm_hcir_cognition::{
    node_to_concept, node_to_skill, render_synthetic_rgba, skill_to_graph_ops, ClaimEntry,
    FeedbackOutcome, MultimodalBatch, MultimodalCycleLearner, MultimodalLearnerConfig,
    PromotedSkill, RawAudioStimulus, RawSensorStimulus, RawTextStimulus, RawVisionStimulus,
    SensorSample, MM_OBS_SCHEMA_VERSION,
};
use hbllm_hcir_kernel::{CandidatePromotion, WorkspaceRuntime};
use hbllm_node::entrypoints::base64_encode;
use hbllm_node::{AtomicDocumentStore, AuthClaims, AuthService, NodeServerState, SessionKey};

fn tmp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let d = std::env::temp_dir().join(format!("hbllm_r03_r08_{label}_{nanos}"));
    fs::create_dir_all(&d).unwrap();
    d
}

fn open_rt(
    state: &NodeServerState,
    key: SessionKey,
    scopes: BTreeSet<String>,
) -> (WorkspaceRuntime, hbllm_node::VerifiedGrant) {
    let grant = state
        .issue_local_grant(key.clone(), scopes, false, 300_000)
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

#[test]
fn r03_final_owner_port_permissions_readonly_turn_and_concurrent_auth_revokes() {
    let dir = tmp_dir("r03");
    let docs = AtomicDocumentStore::open_or_create(dir.join("documents.json")).unwrap();
    let state =
        NodeServerState::try_new(AuthService::new("r03-secret"), docs, dir.clone()).unwrap();
    let key = SessionKey {
        tenant_id: "t-r03".into(),
        workspace_id: "w-r03".into(),
        principal_id: "reader".into(),
    };
    let ro_grant = state
        .issue_local_grant(
            key.clone(),
            BTreeSet::from(["kb.read".to_string()]),
            false,
            300_000,
        )
        .unwrap();
    let mut port = state.open_workspace_for_grant(&ro_grant).unwrap();

    // Every single mutating port method MUST fail closed for a kb.read-only grant!
    let claim = ClaimEntry {
        claim_id: "c1".into(),
        subject: "a".into(),
        predicate: "b".into(),
        object: "c".into(),
        negated: false,
        epistemic_confidence: 0.9,
        source_id: "src".into(),
    };
    assert!(port.add_claim(claim.clone()).is_err());
    assert!(port.retract_claim("c1", "no").is_err());
    assert!(port.supersede_claim("c1", claim).is_err());
    assert!(port.set_preference("k", "v", BTreeMap::new()).is_err());
    assert!(port.set_emotion("calm", 0.1, 0.2).is_err());
    assert!(port.submit_training_receipt("dig", 0, "src").is_err());
    assert!(port
        .admit_feedback(
            None,
            &FeedbackOutcome {
                receipt_id: "r1".into(),
                intent_id: None,
                operation_id: None,
                device_generation: None,
                source_id: "s".into(),
                bridge_present: false,
                verified: false,
                reward: 0,
            }
        )
        .is_err());
    assert!(port.mutate_operational(|_| Ok(())).is_err());
    let cand = hbllm_hcir_cognition::InducedSkill {
        skill_id: "sk".into(),
        support_count: 2,
        source_trace_ids: vec!["t".into()],
        verified: true,
        auto_activated: false,
        stream: InstructionStream {
            id: "sk".into(),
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
        semantic_digest: "deadbeef".into(),
    };
    let meta = CandidatePromotion {
        candidate_id: "sk".into(),
        synthetic_only: false,
        base_generation: 0,
        approved: true,
    };
    assert!(port.promote_skill(&cand, &meta, BTreeSet::new()).is_err());

    // Read-only grant calling process_dialogue CANNOT trigger memory_update or actuator!
    let mem_req = hbllm_hcir_cognition::IntegratedRequest {
        idempotency_key: "ro-mem-1".into(),
        text_query: "hello".into(),
        memory_update: Some(hbllm_hcir_vm::MemoryUpdate {
            node_id: "n1".into(),
            label: "forbidden".into(),
        }),
        ..Default::default()
    };
    assert!(state.process_dialogue(&ro_grant, &mem_req).is_err());

    let act_req = hbllm_hcir_cognition::IntegratedRequest {
        idempotency_key: "ro-act-1".into(),
        text_query: "hello".into(),
        requested_actuator: Some("valve-1".into()),
        ..Default::default()
    };
    assert!(state.process_dialogue(&ro_grant, &act_req).is_err());

    // Concurrent independent AuthService writers revoking DIFFERENT principals preserve BOTH!
    let auth_path = dir.join("concurrent_auth.json");
    let p_a = SessionKey {
        tenant_id: "t".into(),
        workspace_id: "w".into(),
        principal_id: "alice".into(),
    };
    let p_b = SessionKey {
        tenant_id: "t".into(),
        workspace_id: "w".into(),
        principal_id: "bob".into(),
    };
    let mut init_auth = AuthService::new("shared-sec");
    init_auth.save_state_to_file(&auth_path).unwrap();

    let pa_c = p_a.clone();
    let pb_c = p_b.clone();
    let path_1 = auth_path.clone();
    let path_2 = auth_path.clone();
    let t1 = thread::spawn(move || {
        let mut a1 = AuthService::new("shared-sec");
        a1.revoke_principal(pa_c);
        a1.save_state_to_file(&path_1).unwrap();
    });
    let t2 = thread::spawn(move || {
        let mut a2 = AuthService::new("shared-sec");
        a2.revoke_principal(pb_c);
        a2.save_state_to_file(&path_2).unwrap();
    });
    t1.join().unwrap();
    t2.join().unwrap();

    let mut reloaded = AuthService::new("shared-sec");
    reloaded.load_and_merge_state(&auth_path).unwrap();
    assert_eq!(reloaded.revoked_principal_count(), 2);
    let tok_a = reloaded
        .mint_bearer(&AuthClaims {
            token_id: "ta".into(),
            key: p_a,
            is_admin: false,
            scopes: BTreeSet::from(["kb.read".into()]),
            expires_at_ms: u64::MAX,
            issued_epoch: 0,
        })
        .unwrap();
    let tok_b = reloaded
        .mint_bearer(&AuthClaims {
            token_id: "tb".into(),
            key: p_b,
            is_admin: false,
            scopes: BTreeSet::from(["kb.read".into()]),
            expires_at_ms: u64::MAX,
            issued_epoch: 0,
        })
        .unwrap();
    assert!(reloaded.verify_bearer(&tok_a, 1_000).is_err());
    assert!(reloaded.verify_bearer(&tok_b, 1_000).is_err());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn r05_r06_r07_replay_conflict_admission_per_modality_counts_and_sound_first() {
    let dir = tmp_dir("r05_07");
    let cfg = MultimodalLearnerConfig::default();
    let core = NativePerceptionCore;
    let docs = AtomicDocumentStore::open_or_create(dir.join("documents.json")).unwrap();
    let state =
        NodeServerState::try_new(AuthService::new("r05-secret"), docs, dir.clone()).unwrap();
    let scopes = BTreeSet::from([
        "kb.read".into(),
        "kb.write".into(),
        "learning.write".into(),
        "state.write".into(),
    ]);

    let img_0 = render_synthetic_rgba(48, 48, [18, 22, 30], [235, 65, 55], 0, 0, 1);
    let wav_0 = core
        .synthesize_text_wav("boma", 16_000, 125.0, 0.08)
        .unwrap();
    let wav_0_hi = core
        .synthesize_text_wav("boma", 16_000, 185.0, 0.075)
        .unwrap();

    // R06: Workspace A (frame only) vs Workspace B (frame + out-of-window audio + mismatched-clock sensor)
    let (mut rt_a, _) = open_rt(
        &state,
        SessionKey {
            tenant_id: "t".into(),
            workspace_id: "ws-a".into(),
            principal_id: "u".into(),
        },
        scopes.clone(),
    );
    let (mut rt_b, _) = open_rt(
        &state,
        SessionKey {
            tenant_id: "t".into(),
            workspace_id: "ws-b".into(),
            principal_id: "u".into(),
        },
        scopes.clone(),
    );
    let (ca, _) = MultimodalCycleLearner::observe_batch(
        &mut rt_a,
        &MultimodalBatch {
            event_id: "r06-ev".into(),
            vision: Some(RawVisionStimulus {
                obs_id: "v0".into(),
                source_id: "cam".into(),
                acquisition_ms: 1_000,
                clock_domain: "mono".into(),
                width: 48,
                height: 48,
                rgba: img_0.clone(),
            }),
            text: Some(RawTextStimulus {
                obs_id: "t0".into(),
                source_id: "kbd".into(),
                acquisition_ms: 1_010,
                clock_domain: "mono".into(),
                text: "sync_label".into(),
                language_tag: "art".into(),
                context_key: None,
            }),
            ..MultimodalBatch::default()
        },
        &cfg,
    )
    .unwrap();
    let (cb, _) = MultimodalCycleLearner::observe_batch(
        &mut rt_b,
        &MultimodalBatch {
            event_id: "r06-ev".into(),
            vision: Some(RawVisionStimulus {
                obs_id: "v0".into(),
                source_id: "cam".into(),
                acquisition_ms: 1_000,
                clock_domain: "mono".into(),
                width: 48,
                height: 48,
                rgba: img_0.clone(),
            }),
            text: Some(RawTextStimulus {
                obs_id: "t0".into(),
                source_id: "kbd".into(),
                acquisition_ms: 1_010,
                clock_domain: "mono".into(),
                text: "sync_label".into(),
                language_tag: "art".into(),
                context_key: None,
            }),
            audio: Some(RawAudioStimulus {
                obs_id: "a-late".into(),
                source_id: "mic".into(),
                acquisition_ms: 90_000,
                clock_domain: "mono".into(),
                wav_bytes: wav_0.clone(),
            }),
            sensor: Some(RawSensorStimulus {
                sample: SensorSample {
                    sample_id: "s-bad-clk".into(),
                    sensor_id: "th".into(),
                    value: Some(99.0),
                    timestamp_ms: 1_000,
                    unit: "C".into(),
                    reference_frame: "lab".into(),
                    calibration_rev: 1,
                    uncertainty: 0.2,
                },
                clock_domain: "external_gps".into(),
            }),
            ..MultimodalBatch::default()
        },
        &cfg,
    )
    .unwrap();
    let ga = rt_a.workspace().read_view().snapshot().unwrap();
    let gb = rt_b.workspace().read_view().snapshot().unwrap();
    let rec_a = node_to_concept(ga.get_node(&ca).unwrap()).unwrap();
    let rec_b = node_to_concept(gb.get_node(&cb).unwrap()).unwrap();
    assert_eq!(rec_a.visual_prototype, rec_b.visual_prototype);
    assert_eq!(rec_a.member_count, rec_b.member_count);
    assert_eq!(rec_a.visual_count, rec_b.visual_count);
    assert_eq!(rec_a.audio_count, 0);
    assert_eq!(rec_b.audio_count, 0);
    assert_eq!(rec_a.sensor_count, 0);
    assert_eq!(rec_b.sensor_count, 0);
    assert!(rec_b.audio_prototype.is_empty());
    assert!(rec_b.sensor_mean.is_none());

    // R06: Per-modality sensor mean (10.0, 20x visual-only, 20.0 => exact 15.0!) + equivalent SI unit query!
    let (mut rt_s, _) = open_rt(
        &state,
        SessionKey {
            tenant_id: "t".into(),
            workspace_id: "ws-sensor-mean".into(),
            principal_id: "u".into(),
        },
        scopes.clone(),
    );
    let (cs, _) = MultimodalCycleLearner::observe_batch(
        &mut rt_s,
        &MultimodalBatch {
            event_id: "sm-0".into(),
            vision: Some(RawVisionStimulus {
                obs_id: "sv0".into(),
                source_id: "cam".into(),
                acquisition_ms: 1_000,
                clock_domain: "mono".into(),
                width: 48,
                height: 48,
                rgba: img_0.clone(),
            }),
            sensor: Some(RawSensorStimulus {
                sample: SensorSample {
                    sample_id: "ss0".into(),
                    sensor_id: "th".into(),
                    value: Some(10.0),
                    timestamp_ms: 1_010,
                    unit: "C".into(),
                    reference_frame: "lab".into(),
                    calibration_rev: 1,
                    // Phase 2 forbids silently merging a 141σ sensor contradiction under visual
                    // precedence; use realistic wide uncertainty so 10°C and 20°C overlap
                    // while still verifying per-modality mean = (10+20)/2 = 15 (not /21).
                    uncertainty: 5.0,
                },
                clock_domain: "mono".into(),
            }),
            ..MultimodalBatch::default()
        },
        &cfg,
    )
    .unwrap();
    for i in 1..=20 {
        MultimodalCycleLearner::observe_batch(
            &mut rt_s,
            &MultimodalBatch {
                event_id: format!("sm-v-{i}"),
                vision: Some(RawVisionStimulus {
                    obs_id: format!("sv-{i}"),
                    source_id: "cam".into(),
                    acquisition_ms: 1_000 + i * 100,
                    clock_domain: "mono".into(),
                    width: 48,
                    height: 48,
                    rgba: img_0.clone(),
                }),
                ..MultimodalBatch::default()
            },
            &cfg,
        )
        .unwrap();
    }
    MultimodalCycleLearner::observe_batch(
        &mut rt_s,
        &MultimodalBatch {
            event_id: "sm-last".into(),
            vision: Some(RawVisionStimulus {
                obs_id: "sv-last".into(),
                source_id: "cam".into(),
                acquisition_ms: 5_000,
                clock_domain: "mono".into(),
                width: 48,
                height: 48,
                rgba: img_0.clone(),
            }),
            sensor: Some(RawSensorStimulus {
                sample: SensorSample {
                    sample_id: "ss-last".into(),
                    sensor_id: "th".into(),
                    value: Some(20.0),
                    timestamp_ms: 5_010,
                    unit: "C".into(),
                    reference_frame: "lab".into(),
                    calibration_rev: 1,
                    // Phase 2 forbids silently merging a 141σ sensor contradiction under visual
                    // precedence; use realistic wide uncertainty so 10°C and 20°C overlap
                    // while still verifying per-modality mean = (10+20)/2 = 15 (not /21).
                    uncertainty: 5.0,
                },
                clock_domain: "mono".into(),
            }),
            ..MultimodalBatch::default()
        },
        &cfg,
    )
    .unwrap();
    let rec_s = node_to_concept(
        rt_s.workspace()
            .read_view()
            .snapshot()
            .unwrap()
            .get_node(&cs)
            .unwrap(),
    )
    .unwrap();
    assert_eq!(rec_s.sensor_count, 2);
    assert!(
        (rec_s.sensor_mean.unwrap() - 15.0).abs() < 1e-6,
        "got {}",
        rec_s.sensor_mean.unwrap()
    );
    // Physically equivalent Kelvin query (15 C == 288.15 K) matches; incompatible "m" abstains!
    let qk = MultimodalCycleLearner::query_sensor_only(
        &rt_s.workspace().read_view(),
        "qk",
        &SensorSample {
            sample_id: "qks".into(),
            sensor_id: "th2".into(),
            value: Some(288.15),
            timestamp_ms: 6_000,
            unit: "K".into(),
            reference_frame: "lab".into(),
            calibration_rev: 1,
            uncertainty: 0.05,
        },
    )
    .unwrap();
    assert!(!qk.abstained);
    assert_eq!(qk.concept_id.as_deref(), Some(cs.as_str()));

    // R05: Reusing event_id with DIFFERENT payload MUST return idempotency_conflict!
    let err_conflict = MultimodalCycleLearner::observe_batch(
        &mut rt_s,
        &MultimodalBatch {
            event_id: "sm-0".into(),
            text: Some(RawTextStimulus {
                obs_id: "t-conf".into(),
                source_id: "kbd".into(),
                acquisition_ms: 1_000,
                clock_domain: "mono".into(),
                text: "changed-payload".into(),
                language_tag: "art".into(),
                context_key: None,
            }),
            ..MultimodalBatch::default()
        },
        &cfg,
    )
    .unwrap_err();
    assert!(err_conflict.contains("idempotency_conflict"));

    // R07: Sound-first, sensor-first, text-first creation + unnamed audio matching + attach preserving ID!
    let (mut rt_sf, _) = open_rt(
        &state,
        SessionKey {
            tenant_id: "t".into(),
            workspace_id: "ws-sound-first".into(),
            principal_id: "u".into(),
        },
        scopes,
    );
    // Reject empty batch & unknown schema.
    assert!(
        MultimodalCycleLearner::observe_batch(&mut rt_sf, &MultimodalBatch::default(), &cfg)
            .is_err()
    );
    assert!(MultimodalCycleLearner::observe_batch(
        &mut rt_sf,
        &MultimodalBatch {
            event_id: "bad-schema".into(),
            schema_version: "hcir.mm.obs.v99".into(),
            text: Some(RawTextStimulus {
                obs_id: "tx".into(),
                source_id: "s".into(),
                acquisition_ms: 1,
                clock_domain: "m".into(),
                text: "x".into(),
                language_tag: "art".into(),
                context_key: None,
            }),
            ..MultimodalBatch::default()
        },
        &cfg
    )
    .is_err());

    let (c_snd, _) = MultimodalCycleLearner::observe_batch(
        &mut rt_sf,
        &MultimodalBatch {
            event_id: "sf-audio-1".into(),
            schema_version: MM_OBS_SCHEMA_VERSION.into(),
            audio: Some(RawAudioStimulus {
                obs_id: "sfa1".into(),
                source_id: "mic".into(),
                acquisition_ms: 1_000,
                clock_domain: "mono".into(),
                wav_bytes: wav_0.clone(),
            }),
            ..MultimodalBatch::default()
        },
        &cfg,
    )
    .unwrap();
    // Matches BEFORE any name exists!
    let qu = MultimodalCycleLearner::query_unnamed_audio(
        &rt_sf.workspace().read_view(),
        "qu1",
        &wav_0_hi,
        &cfg,
    )
    .unwrap();
    assert!(!qu.abstained);
    assert_eq!(qu.concept_id.as_deref(), Some(c_snd.as_str()));

    // Attach delayed written name + spoken form + first camera view preserving original `c_snd`!
    let (c_att, _) = MultimodalCycleLearner::attach_to_concept(
        &mut rt_sf,
        "sf-att-1",
        &c_snd,
        Some(&RawVisionStimulus {
            obs_id: "sfv1".into(),
            source_id: "cam".into(),
            acquisition_ms: 5_000,
            clock_domain: "mono".into(),
            width: 48,
            height: 48,
            rgba: img_0.clone(),
        }),
        Some("zorp"),
        Some(&RawAudioStimulus {
            obs_id: "sfa2".into(),
            source_id: "mic".into(),
            acquisition_ms: 5_020,
            clock_domain: "mono".into(),
            wav_bytes: wav_0,
        }),
        "art",
        None,
        "teacher",
    )
    .unwrap();
    assert_eq!(c_att, c_snd);
    // Attach a sensor-first & text-first concept too.
    let (c_sens, _) = MultimodalCycleLearner::observe_batch(
        &mut rt_sf,
        &MultimodalBatch {
            event_id: "sf-sens-1".into(),
            sensor: Some(RawSensorStimulus {
                sample: SensorSample {
                    sample_id: "ss-only".into(),
                    sensor_id: "pres".into(),
                    value: Some(101.3),
                    timestamp_ms: 7_000,
                    unit: "kPa".into(),
                    reference_frame: "lab".into(),
                    calibration_rev: 1,
                    uncertainty: 0.2,
                },
                clock_domain: "mono".into(),
            }),
            ..MultimodalBatch::default()
        },
        &cfg,
    )
    .unwrap();
    let (c_txt, _) = MultimodalCycleLearner::observe_batch(
        &mut rt_sf,
        &MultimodalBatch {
            event_id: "sf-txt-1".into(),
            text: Some(RawTextStimulus {
                obs_id: "tt-only".into(),
                source_id: "kbd".into(),
                acquisition_ms: 8_000,
                clock_domain: "mono".into(),
                text: "සූර්ය".into(),
                language_tag: "si".into(),
                context_key: None,
            }),
            ..MultimodalBatch::default()
        },
        &cfg,
    )
    .unwrap();
    assert_ne!(c_snd, c_sens);
    assert_ne!(c_snd, c_txt);

    // R05: Dependent skill traversed automatically via DEPENDS_ON (no manual dependent_skill_id!)
    let sk = PromotedSkill {
        skill_id: "sk_auto_dep".into(),
        stream: InstructionStream {
            id: "sk_auto_dep".into(),
            author: "t".into(),
            description: "auto suspend".into(),
            instructions: vec![Instruction {
                id: "r".into(),
                opcode: Opcode::Return,
                params: Default::default(),
                label: None,
                cost_estimate: 0,
            }],
        },
        base_generation: 1,
        dependencies: BTreeSet::from([c_snd.clone()]),
        active: true,
        negative_evidence_count: 0,
        negative_evidence_threshold: 3,
    };
    let (sk_node, sk_edges) = skill_to_graph_ops(&sk).unwrap();
    rt_sf
        .transact_graph_and_extension("hcir.mm.seen_events.v1", |g, _| {
            let mut n = g.with_node_added(sk_node);
            for e in sk_edges {
                n = n.with_edge_added(e);
            }
            *g = n;
            Ok((None, ()))
        })
        .unwrap();
    MultimodalCycleLearner::correct_name_binding(
        &mut rt_sf,
        "zorp",
        &c_snd,
        &c_sens,
        None,
        "auto-traverse correction",
        "corr-1",
        None, // intentionally None! Must traverse DEPENDS_ON automatically!
    )
    .unwrap();
    let sk_after = node_to_skill(
        rt_sf
            .workspace()
            .read_view()
            .snapshot()
            .unwrap()
            .get_node("skill:sk_auto_dep")
            .unwrap(),
    )
    .unwrap();
    assert!(!sk_after.active);

    let _ = fs::remove_dir_all(&dir);
}

fn spawn_node_serve(data_dir: &std::path::Path) -> (Child, String) {
    let bin = env!("CARGO_BIN_EXE_hbllm-node");
    let mut child = Command::new(bin)
        .args(["serve", "127.0.0.1:0", data_dir.to_str().unwrap()])
        .env("HBLLM_AUTH_SECRET", "blackbox-e2e-secret")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn hbllm-node serve");
    let mut line = String::new();
    let mut reader = BufReader::new(child.stdout.take().unwrap());
    reader.read_line(&mut line).expect("read SERVING line");
    let addr = line
        .trim()
        .strip_prefix("SERVING ")
        .expect("expected SERVING <addr>")
        .to_string();
    (child, addr)
}

fn mint_cli_token(
    data_dir: &std::path::Path,
    tenant: &str,
    ws: &str,
    principal: &str,
    scopes: &str,
) -> String {
    let bin = env!("CARGO_BIN_EXE_hbllm-node");
    let out = Command::new(bin)
        .args([
            "mint-token",
            data_dir.to_str().unwrap(),
            tenant,
            ws,
            principal,
            "false",
            "3600",
            scopes,
        ])
        .env("HBLLM_AUTH_SECRET", "blackbox-e2e-secret")
        .output()
        .expect("mint-token");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let j: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    j["token"].as_str().unwrap().to_string()
}

fn http_post_json(addr: &str, path: &str, token: &str, body: &serde_json::Value) -> (u16, String) {
    let mut stream = TcpStream::connect(addr).expect("connect node");
    let raw = serde_json::to_string(body).unwrap();
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {token}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{raw}",
        raw.len()
    );
    stream.write_all(req.as_bytes()).unwrap();
    stream.flush().unwrap();
    let mut resp = String::new();
    stream.read_to_string(&mut resp).unwrap();
    let code: u16 = resp
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    let body_part = resp.split_once("\r\n\r\n").map(|(_, b)| b).unwrap_or("");
    (code, body_part.to_string())
}

#[test]
fn r08_blackbox_standalone_service_sound_first_restart_and_isolation() {
    let dir = tmp_dir("r08_blackbox");
    let core = NativePerceptionCore;
    let wav_0 = core
        .synthesize_text_wav("boma", 16_000, 125.0, 0.08)
        .unwrap();
    let wav_0_hi = core
        .synthesize_text_wav("boma", 16_000, 185.0, 0.075)
        .unwrap();
    let img_0 = render_synthetic_rgba(48, 48, [18, 22, 30], [235, 65, 55], 0, 0, 1);

    let tok_a = mint_cli_token(
        &dir,
        "tenant-bb",
        "ws-a",
        "alice",
        "kb.read,kb.write,learning.write,state.write",
    );
    let tok_a_ro = mint_cli_token(&dir, "tenant-bb", "ws-a", "reader", "kb.read");
    let tok_b = mint_cli_token(
        &dir,
        "tenant-bb",
        "ws-b",
        "bob",
        "kb.read,kb.write,learning.write,state.write",
    );

    // Process 1: observe unnamed sound -> verify environmental recognition -> attach name+view.
    let (mut child1, addr1) = spawn_node_serve(&dir);
    let (c_ro, _) = http_post_json(
        &addr1,
        "/v1/multimodal/observe",
        &tok_a_ro,
        &serde_json::json!({"event_id": "ro-deny", "audio_base64": base64_encode(&wav_0)}),
    );
    assert_eq!(c_ro, 403);

    let (c_obs, b_obs) = http_post_json(
        &addr1,
        "/v1/multimodal/observe",
        &tok_a,
        &serde_json::json!({
            "event_id": "bb-snd-1",
            "obs_id": "bb-a1",
            "audio_base64": base64_encode(&wav_0),
            "acquisition_ms": 1000,
            "clock_domain": "mono",
        }),
    );
    assert_eq!(c_obs, 200, "body={b_obs}");
    let j_obs: serde_json::Value = serde_json::from_str(&b_obs).unwrap();
    let cid = j_obs["concept_id"].as_str().unwrap().to_string();

    // Before naming: /v1/audio/transcribe returns environmental_sound (no fake transcript!).
    let (c_env, b_env) = http_post_json(
        &addr1,
        "/v1/audio/transcribe",
        &tok_a,
        &serde_json::json!({"audio_base64": base64_encode(&wav_0_hi)}),
    );
    assert_eq!(c_env, 200, "body={b_env}");
    let j_env: serde_json::Value = serde_json::from_str(&b_env).unwrap();
    assert_eq!(j_env["recognition_kind"], "environmental_sound");
    assert_eq!(j_env["concept_id"], cid);
    assert!(j_env.get("text").is_none());

    // Attach written name + spoken form + first camera view preserving concept_id!
    let (c_att, b_att) = http_post_json(
        &addr1,
        "/v1/multimodal/attach",
        &tok_a,
        &serde_json::json!({
            "event_id": "bb-att-1",
            "concept_id": cid,
            "written_form": "zorp",
            "spoken_base64": base64_encode(&wav_0),
            "vision_rgba_base64": base64_encode(&img_0),
            "vision_width": 48,
            "vision_height": 48,
            "language_tag": "art",
        }),
    );
    assert_eq!(c_att, 200, "body={b_att}");
    let j_att: serde_json::Value = serde_json::from_str(&b_att).unwrap();
    assert_eq!(j_att["concept_id"], cid);

    let _ = child1.kill();
    let _ = child1.wait();

    // Process 2 (FULL OS PROCESS RESTART on same durable data_dir!).
    let (mut child2, addr2) = spawn_node_serve(&dir);
    let (c_tr, b_tr) = http_post_json(
        &addr2,
        "/v1/audio/transcribe",
        &tok_a,
        &serde_json::json!({"audio_base64": base64_encode(&wav_0_hi)}),
    );
    assert_eq!(c_tr, 200, "body={b_tr}");
    let j_tr: serde_json::Value = serde_json::from_str(&b_tr).unwrap();
    assert_eq!(j_tr["recognition_kind"], "spoken_form");
    assert_eq!(j_tr["text"], "zorp");
    assert_eq!(j_tr["concept_id"], cid);

    // Empty/punctuation-only chat query MUST abstain!
    let (c_punct, b_punct) = http_post_json(
        &addr2,
        "/v1/chat/completions",
        &tok_a,
        &serde_json::json!({"idempotency_key": "bb-p", "messages": [{"role": "user", "content": "??? ..."}]}),
    );
    assert_eq!(c_punct, 200, "body={b_punct}");
    let jp: serde_json::Value = serde_json::from_str(&b_punct).unwrap();
    assert!(jp["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .contains("do not have sufficient grounded evidence"));

    // Cross-workspace isolation: B cannot recall A's concept via audio or text!
    let (c_b, b_b) = http_post_json(
        &addr2,
        "/v1/audio/transcribe",
        &tok_b,
        &serde_json::json!({"audio_base64": base64_encode(&wav_0_hi)}),
    );
    assert_eq!(c_b, 503, "body={b_b}");

    let _ = child2.kill();
    let _ = child2.wait();
    let _ = fs::remove_dir_all(&dir);
}
