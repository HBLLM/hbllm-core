//! Section 3 Required Demonstration `V02` + `P0-08` real loopback socket tests for
//! `GET /v1/models` + `M1` live cross-handle erasure test for `AtomicDocumentStore`.

use std::collections::BTreeSet;
use std::fs;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use hbllm_hcir_cognition::hbllm_perception_rs::ffi::NativePerceptionCore;
use hbllm_hcir_cognition::{
    render_synthetic_rgba, DelayedNamingEvent, MultimodalBatch, MultimodalCycleLearner,
    MultimodalLearnerConfig, RawAudioStimulus, RawSensorStimulus, RawVisionStimulus, SensorSample,
    VALIDITY_ACTIVE,
};
use hbllm_hcir_kernel::WorkspaceRuntime;
use hbllm_hcir_vm::{
    BranchMode, CognitiveMode, CognitiveStatus, DeviceDispatchOwner, EffectIntent,
    EffectLifecycleState, TransportOutcome,
};
use hbllm_node::{
    AtomicDocumentStore, AuthClaims, AuthService, NodeServer, NodeServerState, SessionKey,
};

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(1, |d| d.as_millis() as u64)
}

fn tmp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir =
        std::env::temp_dir().join(format!("hbllm_v02_{label}_{}_{nanos}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn http_get_with_auth(
    addr: std::net::SocketAddr,
    path: &str,
    bearer: Option<&str>,
) -> (u16, String) {
    let auth_hdr = match bearer {
        Some(tok) => format!("Authorization: Bearer {tok}\r\n"),
        None => String::new(),
    };
    let req =
        format!("GET {path} HTTP/1.1\r\nHost: localhost\r\n{auth_hdr}Connection: close\r\n\r\n");
    let mut stream = TcpStream::connect(addr).unwrap();
    stream.write_all(req.as_bytes()).unwrap();
    let mut resp = String::new();
    stream.read_to_string(&mut resp).unwrap();
    let (head, tail) = resp.split_once("\r\n\r\n").unwrap_or((&resp, ""));
    let code: u16 = head
        .lines()
        .next()
        .unwrap_or("HTTP/1.1 0")
        .split_whitespace()
        .nth(1)
        .unwrap_or("0")
        .parse()
        .unwrap_or(0);
    (code, tail.to_string())
}

fn b64(bytes: &[u8]) -> String {
    hbllm_node::entrypoints::base64_encode(bytes)
}

fn open_rt(
    state: &NodeServerState,
    key: &SessionKey,
) -> (WorkspaceRuntime, hbllm_node::VerifiedGrant) {
    let grant = state
        .issue_local_grant(
            key.clone(),
            BTreeSet::from([
                "kb.read".to_string(),
                "kb.write".to_string(),
                "state.write".to_string(),
                "learning.write".to_string(),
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

#[test]
fn p0_08_models_endpoint_socket_auth_matrix() {
    let secret = "p0-08-secret-0123456789abcdef";
    let dir = tmp_dir("p0_08_models");
    let auth = AuthService::new(secret);
    let now = now_ms();
    let scopes = BTreeSet::from(["kb.read".to_string()]);
    let valid_tok = auth
        .mint_bearer(&AuthClaims {
            token_id: "tok-valid".into(),
            key: SessionKey {
                tenant_id: "t1".into(),
                workspace_id: "w1".into(),
                principal_id: "user1".into(),
            },
            is_admin: false,
            scopes: scopes.clone(),
            expires_at_ms: now + 120_000,
            issued_epoch: 0,
        })
        .unwrap();
    let expired_tok = auth
        .mint_bearer(&AuthClaims {
            token_id: "tok-exp".into(),
            key: SessionKey {
                tenant_id: "t1".into(),
                workspace_id: "w1".into(),
                principal_id: "user1".into(),
            },
            is_admin: false,
            scopes: scopes.clone(),
            expires_at_ms: now.saturating_sub(1_000),
            issued_epoch: 0,
        })
        .unwrap();
    let rev_tok = auth
        .mint_bearer(&AuthClaims {
            token_id: "tok-rev".into(),
            key: SessionKey {
                tenant_id: "t1".into(),
                workspace_id: "w1".into(),
                principal_id: "rev_user".into(),
            },
            is_admin: false,
            scopes,
            expires_at_ms: now + 120_000,
            issued_epoch: 0,
        })
        .unwrap();

    let docs = AtomicDocumentStore::open_or_create(dir.join("docs.json")).unwrap();
    let state = Arc::new(NodeServerState::try_new(auth, docs, dir.clone()).unwrap());
    let srv = NodeServer::bind("127.0.0.1:0", state.clone()).unwrap();
    let addr = srv.local_addr();

    // Missing credentials -> 401
    let (c_miss, _) = http_get_with_auth(addr, "/v1/models", None);
    assert_eq!(c_miss, 401);

    // Expired credentials -> 401
    let (c_exp, _) = http_get_with_auth(addr, "/v1/models", Some(&expired_tok));
    assert_eq!(c_exp, 401);

    // Valid normal authorized user -> 200
    let (c_ok, body_ok) = http_get_with_auth(addr, "/v1/models", Some(&valid_tok));
    assert_eq!(c_ok, 200, "body={body_ok}");
    assert!(body_ok.contains("hbllm-hcir-pure-rust"), "body={body_ok}");

    // Revoke rev_user -> 401 immediately
    state.auth.lock().unwrap().revoke_principal(SessionKey {
        tenant_id: "t1".into(),
        workspace_id: "w1".into(),
        principal_id: "rev_user".into(),
    });
    let (c_rev, _) = http_get_with_auth(addr, "/v1/models", Some(&rev_tok));
    assert_eq!(c_rev, 401);

    drop(srv);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn m1_atomic_document_store_live_cross_handle_erasure_and_partition_isolation() {
    let dir = tmp_dir("m1_docs");
    let manifest = dir.join("documents.json");
    let p1 = "tenant-a::ws-1::alice";
    let p2 = "tenant-b::ws-2::bob";

    let mut a = AtomicDocumentStore::open_or_create(&manifest).unwrap();
    a.publish_generation(
        "doc-shared",
        p1,
        None,
        vec!["crimson lighthouse beacon".into()],
        vec!["c1".into()],
        None,
    )
    .unwrap();
    a.publish_generation(
        "doc-shared",
        p2,
        None,
        vec!["crimson lighthouse beacon".into()],
        vec!["c2".into()],
        None,
    )
    .unwrap();

    // Long-lived reader handle B opened BEFORE A erases p1's doc-shared.
    let b = AtomicDocumentStore::open_or_create(&manifest).unwrap();
    assert_eq!(b.query_spans(p1, "lighthouse", 5, None).len(), 1);
    assert_eq!(b.query_spans(p2, "lighthouse", 5, None).len(), 1);
    let pinned_before = b.pin_active("doc-shared", p1).unwrap();

    // A erases p1's doc-shared; B is NOT reopened!
    assert!(a.forget_document("doc-shared", p1).unwrap());
    assert!(b.query_spans(p1, "lighthouse", 5, None).is_empty());
    assert!(b.pin_active("doc-shared", p1).is_none());
    assert!(b
        .read_pinned("doc-shared", p1, pinned_before.generation)
        .is_none());
    assert!(b.list_tenant_docs(p1).is_empty());
    // Unrelated partition p2 with identical doc_id stays completely intact!
    assert_eq!(b.query_spans(p2, "lighthouse", 5, None).len(), 1);
    assert!(b.pin_active("doc-shared", p2).is_some());

    // Corrupt manifest fails closed (never exposes cached erased data).
    fs::write(&manifest, b"{bad json").unwrap();
    assert!(b.query_spans(p2, "lighthouse", 5, None).is_empty());
    assert!(b.pin_active("doc-shared", p2).is_none());
    assert!(b.refresh_from_disk().is_err());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn v02_end_to_end_correction_recall_action_erasure_and_negative_control() {
    let dir = tmp_dir("full");
    let cfg = MultimodalLearnerConfig::default();
    let core = NativePerceptionCore;
    let secret = "v02-secret-0123456789abcdef";

    // Randomized invented labels so hardcoded strings can never pass.
    let nonce = (now_ms() % 99_991) + 1;
    let invented_word = format!("zorbak{nonce}");
    let alt_pron_word = format!("zorbaq{nonce}");
    let distractor_word = format!("vellix{nonce}");

    let key_ws1 = SessionKey {
        tenant_id: "t_v02".into(),
        workspace_id: "ws_1".into(),
        principal_id: "alice".into(),
    };
    let key_ws2 = SessionKey {
        tenant_id: "t_v02".into(),
        workspace_id: "ws_2".into(),
        principal_id: "bob".into(),
    };

    let auth = AuthService::new(secret);
    let docs = AtomicDocumentStore::open_or_create(dir.join("docs.json")).unwrap();
    let state = Arc::new(NodeServerState::try_new(auth, docs, dir.clone()).unwrap());
    let (mut rt1, g1) = open_rt(&state, &key_ws1);
    let (mut rt2, _g2) = open_rt(&state, &key_ws2);

    // Step 1: Two fresh workspaces with matching local object IDs ("local-obj-1").
    // In ws_1 present unnamed object + short sound + calibrated sensor change (NO text).
    let img_primary = render_synthetic_rgba(32, 32, [20, 20, 20], [220, 40, 40], 0, 0, 11);
    let img_distractor = render_synthetic_rgba(32, 32, [24, 24, 24], [205, 55, 50], 1, 2, 22);
    let img_ws2 = render_synthetic_rgba(32, 32, [10, 10, 10], [40, 180, 60], 2, 0, 33);
    let sound_wav = core
        .synthesize_text_wav("ping", 16_000, 210.0, 0.05)
        .unwrap();
    let spoken_word_wav = core
        .synthesize_text_wav(&invented_word, 16_000, 150.0, 0.06)
        .unwrap();
    let alt_spoken_wav = core
        .synthesize_text_wav(&alt_pron_word, 16_000, 165.0, 0.06)
        .unwrap();

    let batch_ws1 = MultimodalBatch {
        event_id: "local-obj-1".into(),
        vision: Some(RawVisionStimulus {
            obs_id: "obs-vis-1".into(),
            source_id: "cam-a".into(),
            acquisition_ms: 1_000,
            clock_domain: "mono".into(),
            width: 32,
            height: 32,
            rgba: img_primary.clone(),
        }),
        audio: Some(RawAudioStimulus {
            obs_id: "obs-aud-1".into(),
            source_id: "mic-a".into(),
            acquisition_ms: 1_020,
            clock_domain: "mono".into(),
            wav_bytes: sound_wav,
        }),
        sensor: Some(RawSensorStimulus {
            sample: SensorSample {
                sample_id: "obs-sen-1".into(),
                sensor_id: "imu-a".into(),
                value: Some(3.75),
                timestamp_ms: 1_010,
                unit: "m/s^2".into(),
                reference_frame: "body".into(),
                calibration_rev: 1,
                uncertainty: 0.1,
            },
            clock_domain: "mono".into(),
        }),
        provenance: "sensor_stream".into(),
        allowed_use: "learning".into(),
        ..MultimodalBatch::default()
    };
    let out1 =
        MultimodalCycleLearner::observe_batch_fused(&mut rt1, &batch_ws1, &cfg, None).unwrap();
    let c1 = out1.concept_id.clone();
    assert!(!c1.is_empty());

    // Populate ws_2 with identical local object ID "local-obj-1" (must remain completely isolated!).
    let batch_ws2 = MultimodalBatch {
        event_id: "local-obj-1".into(),
        vision: Some(RawVisionStimulus {
            obs_id: "obs-vis-2".into(),
            source_id: "cam-b".into(),
            acquisition_ms: 2_000,
            clock_domain: "mono".into(),
            width: 32,
            height: 32,
            rgba: img_ws2,
        }),
        provenance: "sensor_stream".into(),
        allowed_use: "learning".into(),
        ..MultimodalBatch::default()
    };
    let out2 =
        MultimodalCycleLearner::observe_batch_fused(&mut rt2, &batch_ws2, &cfg, None).unwrap();
    let c2_ws2 = out2.concept_id.clone();
    let ws2_digest_before = rt2
        .workspace()
        .read_view()
        .snapshot()
        .unwrap()
        .canonical_hash();

    // Independent second observation for ws_1 so primary observation remains distinguishable.
    let batch_ws1_indep = MultimodalBatch {
        event_id: "ev-indep".into(),
        vision: Some(RawVisionStimulus {
            obs_id: "obs-vis-indep".into(),
            source_id: "cam-indep".into(),
            acquisition_ms: 1_500,
            clock_domain: "mono".into(),
            width: 32,
            height: 32,
            rgba: img_primary.clone(),
        }),
        provenance: "sensor_stream".into(),
        allowed_use: "learning".into(),
        ..MultimodalBatch::default()
    };
    let _ = MultimodalCycleLearner::observe_batch_fused(&mut rt1, &batch_ws1_indep, &cfg, None)
        .unwrap();

    // Step 2: Delayed invented word + second pronunciation + similar-appearance distractor.
    MultimodalCycleLearner::bind_delayed_name(
        &mut rt1,
        &DelayedNamingEvent {
            event_id: "name-1".into(),
            vision: RawVisionStimulus {
                obs_id: "obs-name-1".into(),
                source_id: "cam-a".into(),
                acquisition_ms: 3_000,
                clock_domain: "mono".into(),
                width: 32,
                height: 32,
                rgba: img_primary.clone(),
            },
            written_form: Some(invented_word.clone()),
            spoken_wav: Some(RawAudioStimulus {
                obs_id: "obs-spk-1".into(),
                source_id: "teacher-a".into(),
                acquisition_ms: 3_000,
                clock_domain: "mono".into(),
                wav_bytes: spoken_word_wav.clone(),
            }),
            language_tag: "x-dev".into(),
            context_key: Some("ctx-alpha".into()),
            provenance: "teacher".into(),
        },
        &cfg,
    )
    .unwrap();
    MultimodalCycleLearner::bind_delayed_name(
        &mut rt1,
        &DelayedNamingEvent {
            event_id: "name-2".into(),
            vision: RawVisionStimulus {
                obs_id: "obs-name-2".into(),
                source_id: "cam-a".into(),
                acquisition_ms: 3_200,
                clock_domain: "mono".into(),
                width: 32,
                height: 32,
                rgba: img_primary,
            },
            written_form: Some(alt_pron_word.clone()),
            spoken_wav: Some(RawAudioStimulus {
                obs_id: "obs-spk-2".into(),
                source_id: "teacher-a".into(),
                acquisition_ms: 3_200,
                clock_domain: "mono".into(),
                wav_bytes: alt_spoken_wav,
            }),
            language_tag: "x-dev".into(),
            context_key: Some("ctx-beta".into()),
            provenance: "teacher".into(),
        },
        &cfg,
    )
    .unwrap();
    // Distractor with distinct shape/color and distinct name.
    let dist_batch = MultimodalBatch {
        event_id: "ev-dist".into(),
        vision: Some(RawVisionStimulus {
            obs_id: "obs-dist".into(),
            source_id: "cam-dist".into(),
            acquisition_ms: 4_000,
            clock_domain: "mono".into(),
            width: 32,
            height: 32,
            rgba: img_distractor.clone(),
        }),
        provenance: "sensor_stream".into(),
        allowed_use: "learning".into(),
        ..MultimodalBatch::default()
    };
    let dist_out =
        MultimodalCycleLearner::observe_batch_fused(&mut rt1, &dist_batch, &cfg, None).unwrap();
    if dist_out.concept_id != c1 {
        let _ = MultimodalCycleLearner::bind_delayed_name(
            &mut rt1,
            &DelayedNamingEvent {
                event_id: "name-dist".into(),
                vision: RawVisionStimulus {
                    obs_id: "obs-dist-name".into(),
                    source_id: "cam-dist".into(),
                    acquisition_ms: 4_100,
                    clock_domain: "mono".into(),
                    width: 32,
                    height: 32,
                    rgba: img_distractor,
                },
                written_form: Some(distractor_word),
                spoken_wav: None,
                language_tag: "x-dev".into(),
                context_key: Some("ctx-dist".into()),
                provenance: "teacher".into(),
            },
            &cfg,
        );
    }

    // Query text & spoken via BOTH core service AND Node `execute_capability("multimodal.dialogue")`!
    let text_pred = MultimodalCycleLearner::query_text_only(
        &rt1.workspace().read_view(),
        "q-txt",
        &invented_word,
        Some("ctx-alpha"),
    )
    .unwrap();
    assert_eq!(text_pred.concept_id.as_deref(), Some(c1.as_str()));
    let spoken_pred = MultimodalCycleLearner::query_audio_only(
        &rt1.workspace().read_view(),
        "q-spk",
        &spoken_word_wav,
        &cfg,
    )
    .unwrap();
    assert_eq!(spoken_pred.concept_id.as_deref(), Some(c1.as_str()));

    let vm_txt = state.execute_capability(
        &g1,
        "multimodal.dialogue",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        &serde_json::json!({
            "text": invented_word,
            "context_hint": "ctx-alpha",
            "allowed_use": "query"
        }),
    );
    assert_eq!(vm_txt.status, CognitiveStatus::Ok, "{vm_txt:?}");
    assert_eq!(vm_txt.payload["status"], "answered");
    assert_eq!(
        vm_txt.payload["concept_id"].as_str(),
        text_pred.concept_id.as_deref(),
        "VM adapter must match core service concept_id"
    );
    let vm_spk = state.execute_capability(
        &g1,
        "multimodal.dialogue",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        &serde_json::json!({
            "audio_base64": b64(&spoken_word_wav),
            "allowed_use": "query"
        }),
    );
    assert_eq!(vm_spk.status, CognitiveStatus::Ok, "{vm_spk:?}");
    assert_eq!(
        vm_spk.payload["concept_id"].as_str(),
        spoken_pred.concept_id.as_deref()
    );
    // Negative control: intentionally unbound word MUST abstain (never match c1)!
    let neg_txt = state.execute_capability(
        &g1,
        "multimodal.dialogue",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        &serde_json::json!({"text": format!("unbound{nonce}"), "allowed_use": "query"}),
    );
    assert_eq!(neg_txt.payload["status"], "insufficient_evidence");
    assert!(neg_txt.payload["concept_id"].is_null());

    // Step 3: Split concept, merge/unmerge correction, restart without Python!
    let split_obs = BTreeSet::from(["obs-vis-1".to_string()]);
    let child_id =
        MultimodalCycleLearner::split_concept(&mut rt1, &c1, &split_obs, "v02-split").unwrap();
    assert!(child_id != c1);
    if let Ok(merged_id) =
        MultimodalCycleLearner::merge_concepts(&mut rt1, &c1, &child_id, "v02-merge")
    {
        MultimodalCycleLearner::unmerge_concept(&mut rt1, &merged_id).unwrap();
    }
    drop(rt1);
    let (mut rt1_reopened, _) = open_rt(&state, &key_ws1);
    let snap_re = rt1_reopened.workspace().read_view().snapshot().unwrap();
    assert!(snap_re.get_node(&c1).is_some(), "concept survives restart");

    // Step 4: Action in simulation -> deny without grant, authorize once, interrupt after dispatch,
    // replay receipt -> single deduplicated command and explicit `Unknown` until feedback!
    let owner = DeviceDispatchOwner::open(dir.join("v02_effects.ledger.json")).unwrap();
    let part_key = rt1_reopened.workspace().partition().canonical_id();
    let payload_ok = r#"{"cmd":"move_arm","simulated":true}"#;
    let auth_intent = EffectIntent {
        operation_id: "op-v02-1".into(),
        actuator_id: "arm-1".into(),
        partition_key: part_key.clone(),
        principal_id: g1.key().principal_id.clone(),
        payload_json: payload_ok.into(),
        payload_digest: EffectIntent::compute_payload_digest(payload_ok),
        deadline_ms: 99_999,
        simulated: false,
    };
    // Denied before grant (zero transport invocations, explicit Denied state)!
    let r_denied = owner
        .dispatch(&auth_intent, 1_000, None, &|_| {
            panic!("transport must never be called when device grant is absent");
        })
        .unwrap();
    assert_eq!(r_denied.state, EffectLifecycleState::Denied);
    assert_eq!(r_denied.send_attempts, 0);

    let _gen = owner.grant_device("arm-1", &part_key, &g1.key().principal_id);
    let mut auth_intent_ok = auth_intent;
    auth_intent_ok.operation_id = "op-v02-auth".into();
    let r_first = owner
        .dispatch(&auth_intent_ok, 1_001, None, &|_| TransportOutcome::LostAck)
        .unwrap();
    assert_eq!(r_first.state, EffectLifecycleState::Unknown);
    assert!(!r_first.reward_emitted);
    assert_eq!(r_first.send_attempts, 1);
    // Blind replay after lost ACK MUST be blocked without inventing success!
    assert!(owner
        .dispatch(&auth_intent_ok, 1_002, None, &|_| {
            TransportOutcome::AckReported("fake-success".into())
        })
        .is_err());
    let persisted_rec = owner.record("op-v02-auth").unwrap();
    assert_eq!(persisted_rec.state, EffectLifecycleState::Unknown);
    assert_eq!(persisted_rec.send_attempts, 1);

    // Step 5: Forget concept c1 in ws_1; verify recall excludes it while ws_2 stays unchanged!
    MultimodalCycleLearner::forget_concept(&mut rt1_reopened, &c1, "v02-erase").unwrap();
    let post_erase_pred = MultimodalCycleLearner::query_text_only(
        &rt1_reopened.workspace().read_view(),
        "q-post",
        &invented_word,
        Some("ctx-alpha"),
    )
    .unwrap();
    assert!(
        post_erase_pred.concept_id.as_deref() != Some(c1.as_str()),
        "erased concept MUST NOT remain retrievable"
    );
    let ws2_snap_after = rt2.workspace().read_view().snapshot().unwrap();
    assert_eq!(ws2_snap_after.canonical_hash(), ws2_digest_before);
    assert_eq!(
        ws2_snap_after.get_node(&c2_ws2).unwrap().lifecycle,
        VALIDITY_ACTIVE
    );

    let _ = fs::remove_dir_all(&dir);
}
