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
    observation_node_id, render_synthetic_rgba, DelayedNamingEvent, MultimodalBatch,
    MultimodalCycleLearner, MultimodalLearnerConfig, RawAudioStimulus, RawSensorStimulus,
    RawVisionStimulus, SensorSample, VALIDITY_ACTIVE, VALIDITY_ERASED,
};
use hbllm_hcir_kernel::WorkspaceRuntime;
use hbllm_hcir_vm::{
    BranchMode, CognitiveMode, CognitiveStatus, DeviceDispatchOwner, EffectIntent,
    EffectLifecycleState, TransportOutcome, TrustedObservationRecord,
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

    // Step 3: Unconditional compatible split -> merge -> unmerge correction + negative control!
    let split_obs = BTreeSet::from(["obs-vis-1".to_string()]);
    let support_before = {
        let snap = rt1.workspace().read_view().snapshot().unwrap();
        assert_eq!(snap.get_node(&c1).unwrap().lifecycle, VALIDITY_ACTIVE);
        snap.get_node(&observation_node_id("obs-vis-1"))
            .unwrap()
            .lifecycle
            .clone()
    };
    assert_eq!(support_before, VALIDITY_ACTIVE);
    let child_id =
        MultimodalCycleLearner::split_concept(&mut rt1, &c1, &split_obs, "v02-split").unwrap();
    assert_ne!(child_id, c1);
    let merged_id = MultimodalCycleLearner::merge_concepts(&mut rt1, &c1, &child_id, "v02-merge")
        .expect("compatible split pair (c1, child_id) MUST merge unconditionally");
    assert_ne!(merged_id, "");
    {
        let snap_m = rt1.workspace().read_view().snapshot().unwrap();
        assert_eq!(
            snap_m.get_node(&merged_id).unwrap().lifecycle,
            VALIDITY_ACTIVE
        );
    }
    MultimodalCycleLearner::unmerge_concept(&mut rt1, &merged_id)
        .expect("compatible merge MUST reverse cleanly");
    {
        let snap_u = rt1.workspace().read_view().snapshot().unwrap();
        assert_eq!(snap_u.get_node(&c1).unwrap().lifecycle, VALIDITY_ACTIVE);
        assert_eq!(
            snap_u.get_node(&child_id).unwrap().lifecycle,
            VALIDITY_ACTIVE
        );
    }
    // Negative control: merging against a nonexistent concept MUST fail loudly!
    assert!(
        MultimodalCycleLearner::merge_concepts(
            &mut rt1,
            &c1,
            "concept:does-not-exist",
            "neg-merge"
        )
        .is_err(),
        "negative control merge must fail"
    );

    // Partial erasure: erase `obs-vis-1` while retaining independent source `obs-vis-indep`.
    // `obs-vis-1` disappears as active evidence while `c1` stays supported via `obs-vis-indep`!
    {
        let obs1_nid = observation_node_id("obs-vis-1");
        rt1.transact_graph_and_extension_with_rev(
            hbllm_node::state_persist::WORKSPACE_STATE_EXT_KEY,
            move |_rev, graph, prev_ext| {
                let mut n = graph.get_node(&obs1_nid).cloned().ok_or_else(|| {
                    hbllm_hcir_kernel::KernelError::Codec("obs-vis-1 missing".into())
                })?;
                n.lifecycle = VALIDITY_ERASED.to_string();
                *graph = graph.with_node_added(n);
                Ok((prev_ext.map(str::to_string), ()))
            },
        )
        .unwrap();
        let snap_p = rt1.workspace().read_view().snapshot().unwrap();
        assert_eq!(
            snap_p
                .get_node(&observation_node_id("obs-vis-1"))
                .unwrap()
                .lifecycle,
            VALIDITY_ERASED
        );
        assert_eq!(
            snap_p
                .get_node(&observation_node_id("obs-vis-indep"))
                .unwrap()
                .lifecycle,
            VALIDITY_ACTIVE
        );
        let partial_pred = MultimodalCycleLearner::query_text_only(
            &rt1.workspace().read_view(),
            "q-partial",
            &invented_word,
            Some("ctx-alpha"),
        )
        .unwrap();
        assert_eq!(partial_pred.concept_id.as_deref(), Some(c1.as_str()));
        assert!(
            !partial_pred
                .evidence_obs_ids
                .iter()
                .any(|e| e == "obs-vis-1"),
            "erased obs-vis-1 must disappear from active evidence citations"
        );
    }

    drop(rt1);
    let (mut rt1_reopened, _) = open_rt(&state, &key_ws1);
    let snap_re = rt1_reopened.workspace().read_view().snapshot().unwrap();
    assert!(snap_re.get_node(&c1).is_some(), "concept survives restart");

    // Step 4: Action in simulation -> deny without grant, authorize once, interrupt after dispatch,
    // persist & restart DeviceDispatchOwner, verify dedup across restart, revoked grant, safe stop,
    // and matching trusted-observation feedback reconciliation!
    let ledger_path = dir.join("v02_effects.ledger.json");
    let owner = DeviceDispatchOwner::open(&ledger_path).unwrap();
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
    let r_denied = owner
        .dispatch(&auth_intent, 1_000, None, &|_| {
            panic!("transport must never be called when device grant is absent");
        })
        .unwrap();
    assert_eq!(r_denied.state, EffectLifecycleState::Denied);
    assert_eq!(r_denied.send_attempts, 0);

    let gen1 = owner.grant_device("arm-1", &part_key, &g1.key().principal_id);
    let mut auth_intent_ok = auth_intent.clone();
    auth_intent_ok.operation_id = "op-v02-auth".into();
    let r_first = owner
        .dispatch(&auth_intent_ok, 1_001, None, &|_| TransportOutcome::LostAck)
        .unwrap();
    assert_eq!(r_first.state, EffectLifecycleState::Unknown);
    assert!(!r_first.reward_emitted);
    assert_eq!(r_first.send_attempts, 1);

    // Restart DeviceDispatchOwner from disk -> replay MUST still be blocked with send_attempts == 1!
    drop(owner);
    let owner_re = DeviceDispatchOwner::open(&ledger_path).unwrap();
    assert!(owner_re
        .dispatch(&auth_intent_ok, 1_002, None, &|_| {
            panic!("duplicate replay across restart must never invoke transport");
        })
        .is_err());
    let persisted_rec = owner_re.record("op-v02-auth").unwrap();
    assert_eq!(persisted_rec.state, EffectLifecycleState::Unknown);
    assert_eq!(persisted_rec.send_attempts, 1);

    // Safe stop reconciles Unknown to Failed without emitting reward.
    let stopped = owner_re
        .reconcile_unknown(
            "op-v02-auth",
            EffectLifecycleState::Failed,
            "safe_stop_after_lost_ack",
        )
        .unwrap();
    assert_eq!(stopped.state, EffectLifecycleState::Failed);
    assert!(!stopped.reward_emitted);

    // Revoked grant denies subsequent operation immediately (zero transport invocations).
    let _rev_gen = owner_re.revoke_device("arm-1");
    let mut rev_intent = auth_intent.clone();
    rev_intent.operation_id = "op-v02-revoked".into();
    let r_rev = owner_re
        .dispatch(&rev_intent, 1_003, None, &|_| {
            panic!("revoked grant must never invoke transport");
        })
        .unwrap();
    assert_eq!(r_rev.state, EffectLifecycleState::Denied);
    assert_eq!(r_rev.send_attempts, 0);

    // Matching trusted-observation feedback reconciles a LostAck postcondition op to Verified!
    let gen_fb = owner_re.grant_device("arm-1", &part_key, &g1.key().principal_id);
    assert!(gen_fb > gen1);
    let post_digest = EffectIntent::compute_payload_digest(r#"{"arm_pose":"home"}"#);
    let mut fb_intent = auth_intent;
    fb_intent.operation_id = "op-v02-fb".into();
    let r_fb_lost = owner_re
        .dispatch_with_postcondition(&fb_intent, Some(post_digest.as_str()), 1_004, None, &|_| {
            TransportOutcome::LostAck
        })
        .unwrap();
    assert_eq!(r_fb_lost.state, EffectLifecycleState::Unknown);
    owner_re.register_trusted_source("arm-encoder-1").unwrap();
    owner_re
        .record_trusted_observation(TrustedObservationRecord {
            observation_id: "obs-fb-1".into(),
            partition_key: part_key,
            actuator_id: "arm-1".into(),
            device_generation: gen_fb,
            source_id: "arm-encoder-1".into(),
            observed_at_ms: 1_005,
            allowed_use: "live_verification".into(),
            observed_postcondition_digest: post_digest,
            simulated: false,
        })
        .unwrap();
    let r_verified = owner_re
        .reconcile_from_trusted_observation_id("op-v02-fb", "obs-fb-1")
        .unwrap();
    assert_eq!(r_verified.state, EffectLifecycleState::Verified);

    // Step 5: Forget remaining concept c1 in ws_1; reopen from disk and assert EXPLICIT
    // abstention/null/insufficient_evidence across text, audio, AND VM dialogue while ws_2 stays intact!
    MultimodalCycleLearner::forget_concept(&mut rt1_reopened, &c1, "v02-erase").unwrap();
    drop(rt1_reopened);
    let (rt1_after_erase, _) = open_rt(&state, &key_ws1);
    let post_erase_txt = MultimodalCycleLearner::query_text_only(
        &rt1_after_erase.workspace().read_view(),
        "q-post-txt",
        &invented_word,
        Some("ctx-alpha"),
    )
    .unwrap();
    assert!(post_erase_txt.abstained, "erased text query must abstain");
    assert!(
        post_erase_txt.concept_id.is_none(),
        "erased text query must return null concept_id"
    );
    let post_erase_aud = MultimodalCycleLearner::query_audio_only(
        &rt1_after_erase.workspace().read_view(),
        "q-post-aud",
        &spoken_word_wav,
        &cfg,
    )
    .unwrap();
    assert!(post_erase_aud.abstained, "erased audio query must abstain");
    assert!(
        post_erase_aud.concept_id.is_none(),
        "erased audio query must return null concept_id"
    );
    let post_erase_vm = state.execute_capability(
        &g1,
        "multimodal.dialogue",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        &serde_json::json!({"text": invented_word, "context_hint": "ctx-alpha", "allowed_use": "query"}),
    );
    assert_eq!(post_erase_vm.status, CognitiveStatus::Ok);
    assert_eq!(post_erase_vm.payload["status"], "insufficient_evidence");
    assert!(post_erase_vm.payload["concept_id"].is_null());

    // Erased explicit scene ref must be rejected rather than cited!
    let erased_scene_vm = state.execute_capability(
        &g1,
        "multimodal.dialogue",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        &serde_json::json!({"scene_ref": "obs-vis-1", "allowed_use": "query"}),
    );
    assert_eq!(erased_scene_vm.status, CognitiveStatus::InvalidInput);

    let ws2_snap_after = rt2.workspace().read_view().snapshot().unwrap();
    assert_eq!(ws2_snap_after.canonical_hash(), ws2_digest_before);
    assert_eq!(
        ws2_snap_after.get_node(&c2_ws2).unwrap().lifecycle,
        VALIDITY_ACTIVE
    );

    let _ = fs::remove_dir_all(&dir);
}

fn http_json(
    addr: std::net::SocketAddr,
    method: &str,
    path: &str,
    bearer: &str,
    body: Option<&serde_json::Value>,
) -> (u16, serde_json::Value) {
    let body_str = body
        .map(|b| serde_json::to_string(b).unwrap())
        .unwrap_or_default();
    let len_hdr = if body.is_some() {
        format!(
            "Content-Type: application/json\r\nContent-Length: {}\r\n",
            body_str.len()
        )
    } else {
        String::new()
    };
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {bearer}\r\n{len_hdr}Connection: close\r\n\r\n{body_str}"
    );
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
    let parsed = serde_json::from_str(tail).unwrap_or_else(|_| serde_json::json!({"raw": tail}));
    (code, parsed)
}

fn spawn_standalone_node(
    data_dir: &std::path::Path,
    secret: &str,
) -> (std::process::Child, std::net::SocketAddr) {
    use std::io::{BufRead, BufReader};
    use std::process::{Command, Stdio};

    let bin = env!("CARGO_BIN_EXE_hbllm-node");
    let mut child = Command::new(bin)
        .args(["serve", "127.0.0.1:0", &data_dir.to_string_lossy()])
        .env("HBLLM_AUTH_SECRET", secret)
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .expect("spawn standalone hbllm-node binary");
    let stdout = child.stdout.take().expect("piped stdout");
    let mut reader = BufReader::new(stdout);
    let mut line = String::new();
    reader.read_line(&mut line).expect("read SERVING line");
    let addr_str = line
        .trim()
        .strip_prefix("SERVING ")
        .unwrap_or_else(|| panic!("expected SERVING <addr>, got {line:?}"));
    let addr: std::net::SocketAddr = addr_str.parse().expect("valid socket addr");
    (child, addr)
}

#[test]
fn v02_standalone_node_process_restart_and_public_http_mcp_contracts() {
    let dir = tmp_dir("standalone_v02");
    let secret = "standalone-v02-secret-0123456789abcdef";
    let auth = AuthService::new(secret);
    let now = now_ms();
    let scopes = BTreeSet::from([
        "kb.read".to_string(),
        "kb.write".to_string(),
        "state.read".to_string(),
        "state.write".to_string(),
        "learning.write".to_string(),
    ]);
    let tok_ws1 = auth
        .mint_bearer(&AuthClaims {
            token_id: "tok-s-ws1".into(),
            key: SessionKey {
                tenant_id: "t_live".into(),
                workspace_id: "ws_a".into(),
                principal_id: "alice".into(),
            },
            is_admin: false,
            scopes: scopes.clone(),
            expires_at_ms: now + 300_000,
            issued_epoch: 0,
        })
        .unwrap();
    let tok_ws2 = auth
        .mint_bearer(&AuthClaims {
            token_id: "tok-s-ws2".into(),
            key: SessionKey {
                tenant_id: "t_live".into(),
                workspace_id: "ws_b".into(),
                principal_id: "bob".into(),
            },
            is_admin: false,
            scopes,
            expires_at_ms: now + 300_000,
            issued_epoch: 0,
        })
        .unwrap();

    let core = NativePerceptionCore;
    let nonce = (now_ms() % 99_991) + 7;
    let word = format!("krelon{nonce}");
    let dist_word = format!("nimbaq{nonce}");
    let img_a = render_synthetic_rgba(32, 32, [16, 16, 16], [230, 30, 30], 0, 0, 17);
    let img_a_new = render_synthetic_rgba(32, 32, [18, 16, 16], [228, 32, 30], 0, 0, 18);
    let img_b = render_synthetic_rgba(32, 32, [16, 16, 16], [30, 40, 235], 2, 0, 29);
    let img_ws2 = render_synthetic_rgba(32, 32, [10, 10, 10], [40, 220, 60], 1, 0, 41);
    let wav_pron = core
        .synthesize_text_wav(&word, 16_000, 155.0, 0.06)
        .unwrap();
    // Separate unseen utterance (different pitch and duration) — assert input bytes differ!
    let wav_unseen = core
        .synthesize_text_wav(&word, 16_000, 185.0, 0.068)
        .unwrap();
    assert_ne!(
        wav_unseen, wav_pron,
        "unseen evaluation utterance must differ in raw bytes from training utterance"
    );
    let wav_dist = core
        .synthesize_text_wav(&dist_word, 16_000, 210.0, 0.05)
        .unwrap();
    // Distinct unnamed audio belonging exclusively to A (so text=word->B vs audio=wav_a_only->A
    // creates a real cross-modal disagreement over deployed POST /mcp!).
    let wav_a_only = core
        .synthesize_text_wav("kalimta", 16_000, 130.0, 0.055)
        .unwrap();
    let word_a_alt = format!("mirenza{nonce}");

    // Process #1: observe A + B + ws_2 isolated object, attach word + held-out audio, correct A -> B,
    // query via HTTP and MCP tools/list + hbllm_health.
    let (mut child1, addr1) = spawn_standalone_node(&dir, secret);
    let (code, obs_a) = http_json(
        addr1,
        "POST",
        "/v1/multimodal/observe",
        &tok_ws1,
        Some(&serde_json::json!({
            "event_id": "local-obj-1",
            "obs_id": "obs-a-1",
            "source_id": "cam-1",
            "clock_domain": "mono",
            "acquisition_ms": 1_000,
            "vision_rgba_base64": b64(&img_a),
            "vision_width": 32,
            "vision_height": 32,
            "provenance": "sensor_stream",
            "allowed_use": "learning"
        })),
    );
    assert_eq!(code, 200, "observe A: {obs_a}");
    let cid_a = obs_a["concept_id"].as_str().unwrap().to_string();

    let (code, obs_b) = http_json(
        addr1,
        "POST",
        "/v1/multimodal/observe",
        &tok_ws1,
        Some(&serde_json::json!({
            "event_id": "local-obj-2",
            "obs_id": "obs-b-1",
            "source_id": "cam-1",
            "clock_domain": "mono",
            "acquisition_ms": 2_000,
            "vision_rgba_base64": b64(&img_b),
            "vision_width": 32,
            "vision_height": 32,
            "provenance": "sensor_stream",
            "allowed_use": "learning"
        })),
    );
    assert_eq!(code, 200, "observe B: {obs_b}");
    let cid_b = obs_b["concept_id"].as_str().unwrap().to_string();
    assert_ne!(cid_a, cid_b);

    let (code, obs_ws2) = http_json(
        addr1,
        "POST",
        "/v1/multimodal/observe",
        &tok_ws2,
        Some(&serde_json::json!({
            "event_id": "local-obj-1",
            "obs_id": "obs-w2-1",
            "source_id": "cam-2",
            "clock_domain": "mono",
            "acquisition_ms": 1_000,
            "vision_rgba_base64": b64(&img_ws2),
            "vision_width": 32,
            "vision_height": 32,
            "provenance": "sensor_stream",
            "allowed_use": "learning"
        })),
    );
    assert_eq!(code, 200, "observe ws2: {obs_ws2}");

    let (code, att) = http_json(
        addr1,
        "POST",
        "/v1/multimodal/attach",
        &tok_ws1,
        Some(&serde_json::json!({
            "event_id": "att-a-1",
            "concept_id": cid_a,
            "written_form": word,
            "spoken_base64": b64(&wav_pron),
            "language_tag": "x-dev",
            "context_key": "ctx-live",
            "provenance": "teacher",
            "allowed_use": "naming"
        })),
    );
    assert_eq!(code, 200, "attach: {att}");

    // Attach a second independent spoken label exclusively to A for deployed MCP disagreement test.
    let (code, att_a2) = http_json(
        addr1,
        "POST",
        "/v1/multimodal/attach",
        &tok_ws1,
        Some(&serde_json::json!({
            "event_id": "att-a-2",
            "concept_id": cid_a,
            "written_form": word_a_alt,
            "spoken_base64": b64(&wav_a_only),
            "language_tag": "x-dev",
            "context_key": "ctx-live",
            "provenance": "teacher",
            "allowed_use": "naming"
        })),
    );
    assert_eq!(code, 200, "attach A alt: {att_a2}");

    // Also run 2 additional randomized words/scenes to measure multi-case generalization & retention.
    let mut trial_summary = Vec::new();
    for trial in 0..2u8 {
        let t_word = format!("tword{nonce}_{trial}");
        let t_img = render_synthetic_rgba(
            32,
            32,
            [12, 12, 12],
            [40 + trial * 60, 180 - trial * 40, 210],
            trial,
            0,
            70 + u64::from(trial),
        );
        let (tc, tobs) = http_json(
            addr1,
            "POST",
            "/v1/multimodal/observe",
            &tok_ws1,
            Some(&serde_json::json!({
                "event_id": format!("trial-obj-{trial}"),
                "obs_id": format!("trial-obs-{trial}"),
                "source_id": "cam-trial",
                "clock_domain": "mono",
                "acquisition_ms": 3_000 + i64::from(trial) * 100,
                "vision_rgba_base64": b64(&t_img),
                "vision_width": 32,
                "vision_height": 32,
                "provenance": "sensor_stream",
                "allowed_use": "learning"
            })),
        );
        assert_eq!(tc, 200);
        let t_cid = tobs["concept_id"].as_str().unwrap().to_string();
        let (ac, _) = http_json(
            addr1,
            "POST",
            "/v1/multimodal/attach",
            &tok_ws1,
            Some(&serde_json::json!({
                "event_id": format!("trial-att-{trial}"),
                "concept_id": t_cid,
                "written_form": t_word,
                "language_tag": "x-dev",
                "context_key": "ctx-trial",
                "provenance": "teacher",
                "allowed_use": "naming"
            })),
        );
        assert_eq!(ac, 200);
        trial_summary.push((t_word, t_cid));
    }

    // Correct binding from cid_a -> cid_b via public HTTP /v1/multimodal/correct!
    let (code, corr) = http_json(
        addr1,
        "POST",
        "/v1/multimodal/correct",
        &tok_ws1,
        Some(&serde_json::json!({
            "form_surface": word,
            "old_concept_id": cid_a,
            "new_concept_id": cid_b,
            "context_key": "ctx-live",
            "reason": "v02_http_correction",
            "provenance": "teacher"
        })),
    );
    assert_eq!(code, 200, "correct: {corr}");

    let (code, concepts_res) = http_json(addr1, "GET", "/v1/multimodal/concepts", &tok_ws1, None);
    assert_eq!(code, 200, "concepts: {concepts_res}");
    let (code, evidence_res) = http_json(addr1, "GET", "/v1/multimodal/evidence", &tok_ws1, None);
    assert_eq!(code, 200, "evidence: {evidence_res}");
    let (code, mcp_tools) = http_json(
        addr1,
        "POST",
        "/mcp",
        &tok_ws1,
        Some(&serde_json::json!({"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}})),
    );
    assert_eq!(code, 200, "mcp tools/list: {mcp_tools}");
    let (code, mcp_health) = http_json(
        addr1,
        "POST",
        "/mcp",
        &tok_ws1,
        Some(&serde_json::json!({
            "jsonrpc":"2.0",
            "id":2,
            "method":"tools/call",
            "params":{"name":"hbllm_health","arguments":{}}
        })),
    );
    assert_eq!(code, 200, "mcp hbllm_health: {mcp_health}");
    println!(
        "V02_HTTP_LOG p1 obs_a={cid_a} obs_b={cid_b} correct_status={code} concepts={} evidence={}",
        concepts_res["concepts"].as_array().map_or(0, Vec::len),
        evidence_res["evidence"].as_array().map_or(0, Vec::len)
    );

    // Stop Process #1 completely, then restart Process #2 on the EXACT same data_dir!
    child1.kill().unwrap();
    let _ = child1.wait();

    let (mut child2, addr2) = spawn_standalone_node(&dir, secret);
    let (code, q_txt) = http_json(
        addr2,
        "POST",
        "/v1/multimodal/query",
        &tok_ws1,
        Some(&serde_json::json!({
            "query_id": "post-restart-txt",
            "modality": "text",
            "text": word,
            "context_key": "ctx-live"
        })),
    );
    assert_eq!(code, 200, "restart text query: {q_txt}");
    assert_eq!(
        q_txt["concept_id"].as_str(),
        Some(cid_b.as_str()),
        "corrected identity must persist across standalone restart and never reintroduce {cid_a}: {q_txt}"
    );
    assert!(!q_txt["evidence_obs_ids"]
        .as_array()
        .is_none_or(Vec::is_empty));

    // Exact recall control (same bytes as attached audio).
    let (code, q_aud) = http_json(
        addr2,
        "POST",
        "/v1/multimodal/query",
        &tok_ws1,
        Some(&serde_json::json!({
            "query_id": "post-restart-aud-exact",
            "modality": "audio",
            "audio_base64": b64(&wav_pron)
        })),
    );
    assert_eq!(code, 200, "restart exact audio query: {q_aud}");
    assert_eq!(
        q_aud["concept_id"].as_str(),
        Some(cid_b.as_str()),
        "exact control spoken pronunciation must move to {cid_b} across restart: {q_aud}"
    );

    // Unseen utterance (different pitch/rate bytes) reported separately from exact recall!
    let (code, q_aud_unseen) = http_json(
        addr2,
        "POST",
        "/v1/multimodal/query",
        &tok_ws1,
        Some(&serde_json::json!({
            "query_id": "post-restart-aud-unseen",
            "modality": "audio",
            "audio_base64": b64(&wav_unseen)
        })),
    );
    assert_eq!(code, 200, "restart unseen audio query: {q_aud_unseen}");
    let unseen_cid = q_aud_unseen["concept_id"].as_str().map(str::to_string);
    // Unseen pronunciation must NEVER resurrect obsolete cid_a!
    assert_ne!(unseen_cid.as_deref(), Some(cid_a.as_str()));

    // Similar-sounding distractor audio + silence control.
    let (code, q_aud_dist) = http_json(
        addr2,
        "POST",
        "/v1/multimodal/query",
        &tok_ws1,
        Some(&serde_json::json!({
            "query_id": "post-restart-aud-dist",
            "modality": "audio",
            "audio_base64": b64(&wav_dist)
        })),
    );
    assert_eq!(code, 200);
    assert_ne!(q_aud_dist["concept_id"].as_str(), Some(cid_b.as_str()));

    // Visual correction contract (R3): only the name moved from A -> B, so a held-out view
    // of A MUST retain visual identity cid_a with abstained=false and non-empty evidence!
    let (code, q_vis_new) = http_json(
        addr2,
        "POST",
        "/v1/multimodal/query",
        &tok_ws1,
        Some(&serde_json::json!({
            "query_id": "post-restart-vis-new",
            "modality": "visual",
            "vision_rgba_base64": b64(&img_a_new),
            "vision_width": 32,
            "vision_height": 32
        })),
    );
    assert_eq!(code, 200, "restart new visual query: {q_vis_new}");
    assert_eq!(q_vis_new["abstained"], false, "{q_vis_new}");
    assert_eq!(
        q_vis_new["concept_id"].as_str(),
        Some(cid_a.as_str()),
        "held-out view of A must retain A's visual identity when only the name moved: {q_vis_new}"
    );
    assert!(!q_vis_new["evidence_obs_ids"]
        .as_array()
        .is_none_or(Vec::is_empty));

    // Deployed POST /mcp multimodal.dialogue single-referent disagreement in BOTH orders + multi_object!
    let (mc1, md1) = http_json(
        addr2,
        "POST",
        "/mcp",
        &tok_ws1,
        Some(&serde_json::json!({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "multimodal.dialogue",
                "mode": "read_only",
                "arguments": {
                    "text": word,
                    "audio_base64": b64(&wav_a_only),
                    "context_hint": "ctx-live",
                    "allowed_use": "query"
                }
            }
        })),
    );
    assert_eq!(mc1, 200);
    let mp1 = &md1["result"]["payload"];
    assert_eq!(mp1["status"], "clarification_required", "{md1}");
    assert!(mp1["concept_id"].is_null());
    assert!(mp1["approved_motor_command"].is_null());

    let (mc2, md2) = http_json(
        addr2,
        "POST",
        "/mcp",
        &tok_ws1,
        Some(&serde_json::json!({
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {
                "name": "multimodal.dialogue",
                "mode": "read_only",
                "arguments": {
                    "audio_base64": b64(&wav_a_only),
                    "text": word,
                    "context_hint": "ctx-live",
                    "allowed_use": "query"
                }
            }
        })),
    );
    assert_eq!(mc2, 200);
    assert_eq!(
        md2["result"]["payload"]["clarification"],
        mp1["clarification"]
    );

    let (mc3, md3) = http_json(
        addr2,
        "POST",
        "/mcp",
        &tok_ws1,
        Some(&serde_json::json!({
            "jsonrpc": "2.0",
            "id": 12,
            "method": "tools/call",
            "params": {
                "name": "multimodal.dialogue",
                "mode": "read_only",
                "arguments": {
                    "text": word,
                    "audio_base64": b64(&wav_a_only),
                    "context_hint": "ctx-live",
                    "multi_object": true,
                    "allowed_use": "query"
                }
            }
        })),
    );
    assert_eq!(mc3, 200);
    assert_eq!(md3["result"]["payload"]["status"], "answered", "{md3}");
    assert_eq!(
        md3["result"]["payload"]["bindings"]
            .as_array()
            .unwrap()
            .len(),
        2
    );

    // Silence via deployed MCP abstains cleanly.
    let (mc_sil, md_sil) = http_json(
        addr2,
        "POST",
        "/mcp",
        &tok_ws1,
        Some(&serde_json::json!({
            "jsonrpc": "2.0",
            "id": 13,
            "method": "tools/call",
            "params": {
                "name": "multimodal.dialogue",
                "mode": "read_only",
                "arguments": {"audio_silence": true, "allowed_use": "query"}
            }
        })),
    );
    assert_eq!(mc_sil, 200);
    assert_eq!(
        md_sil["result"]["payload"]["status"],
        "insufficient_evidence"
    );

    // Verify both extra randomized trials retained exact recall across restart!
    let mut trial_ok = 0usize;
    for (tw, tc) in &trial_summary {
        let (qc, qr) = http_json(
            addr2,
            "POST",
            "/v1/multimodal/query",
            &tok_ws1,
            Some(&serde_json::json!({
                "query_id": format!("trial-q-{tw}"),
                "modality": "text",
                "text": tw,
                "context_key": "ctx-trial"
            })),
        );
        assert_eq!(qc, 200);
        if qr["concept_id"].as_str() == Some(tc.as_str()) {
            trial_ok += 1;
        }
    }
    assert_eq!(trial_ok, trial_summary.len());

    // Stop Process #2 and start Process #3 (second restart!) confirming persistence & isolation.
    child2.kill().unwrap();
    let _ = child2.wait();
    let (mut child3, addr3) = spawn_standalone_node(&dir, secret);
    let (c3t, q3t) = http_json(
        addr3,
        "POST",
        "/v1/multimodal/query",
        &tok_ws1,
        Some(&serde_json::json!({
            "query_id": "p3-txt",
            "modality": "text",
            "text": word,
            "context_key": "ctx-live"
        })),
    );
    assert_eq!(c3t, 200);
    assert_eq!(q3t["concept_id"].as_str(), Some(cid_b.as_str()));
    println!(
        "R3_EVAL_LOG exact_aud_match={} unseen_aud_cid={:?} unseen_aud_abstain={} dist_aud_abstain={} vis_a_retained={} trials={}/{}",
        q_aud["concept_id"].as_str() == Some(cid_b.as_str()),
        unseen_cid,
        q_aud_unseen["abstained"],
        q_aud_dist["abstained"],
        q_vis_new["concept_id"].as_str() == Some(cid_a.as_str()),
        trial_ok,
        trial_summary.len()
    );
    let (code, q_dist) = http_json(
        addr3,
        "POST",
        "/v1/multimodal/query",
        &tok_ws1,
        Some(&serde_json::json!({
            "query_id": "post-restart-dist",
            "modality": "text",
            "text": dist_word,
            "context_key": "ctx-live"
        })),
    );
    assert_eq!(code, 200, "distractor query: {q_dist}");
    assert_eq!(q_dist["abstained"], true);
    assert!(q_dist["concept_id"].is_null());

    // Workspace isolation: ws_b MUST NOT see ws_a's corrected word even after 2nd restart!
    let (code, q_ws2) = http_json(
        addr3,
        "POST",
        "/v1/multimodal/query",
        &tok_ws2,
        Some(&serde_json::json!({
            "query_id": "ws2-iso",
            "modality": "text",
            "text": word,
            "context_key": "ctx-live"
        })),
    );
    assert_eq!(code, 200, "ws2 isolation query: {q_ws2}");
    assert_eq!(q_ws2["abstained"], true);
    assert!(q_ws2["concept_id"].is_null());

    println!(
        "V02_HTTP_LOG p2 txt_cid={:?} aud_cid={:?} vis_new_cid={:?} dist_abstain={} ws2_abstain={}",
        q_txt["concept_id"],
        q_aud["concept_id"],
        q_vis_new["concept_id"],
        q_dist["abstained"],
        q_ws2["abstained"]
    );

    child3.kill().unwrap();
    let _ = child3.wait();
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn section2_node_curiosity_evidence_binding_auth_replay_conflict_and_concurrency() {
    let dir = tmp_dir("sec2_curiosity");
    let secret = "sec2-secret-0123456789abcdef";
    let auth = AuthService::new(secret);
    let docs = AtomicDocumentStore::open_or_create(dir.join("docs.json")).unwrap();
    let state = Arc::new(NodeServerState::try_new(auth, docs, dir.clone()).unwrap());
    let key = SessionKey {
        tenant_id: "t_s2".into(),
        workspace_id: "ws_s2".into(),
        principal_id: "alice".into(),
    };
    let (mut rt, g) = open_rt(&state, &key);

    // Seed typed curiosity_question + positively linked obs-s2-ok + edge-linked evidence
    // + withdrawn/wrong-q/unlinked-same-ts/contradictory/ambiguous/tied evidence (R1 + R2)!
    let img = render_synthetic_rgba(32, 32, [10, 10, 10], [200, 100, 40], 0, 0, 5);
    let _ = MultimodalCycleLearner::observe_batch_fused(
        &mut rt,
        &MultimodalBatch {
            event_id: "ev-s2-ok".into(),
            vision: Some(RawVisionStimulus {
                obs_id: "obs-s2-ok".into(),
                source_id: "cam-s2".into(),
                acquisition_ms: 2_000,
                clock_domain: "mono".into(),
                width: 32,
                height: 32,
                rgba: img,
            }),
            provenance: "sensor_stream".into(),
            allowed_use: "learning".into(),
            ..MultimodalBatch::default()
        },
        &MultimodalLearnerConfig::default(),
        None,
    )
    .unwrap();
    rt.transact_graph_and_extension_with_rev(
        hbllm_node::state_persist::WORKSPACE_STATE_EXT_KEY,
        |_rev, graph, prev_ext| {
            // Attach positive link + likelihoods onto obs-s2-ok.
            let obs_nid = observation_node_id("obs-s2-ok");
            let mut obs_n = graph.get_node(&obs_nid).cloned().unwrap();
            obs_n
                .properties
                .insert("question_id".to_string(), "q-live".to_string());
            obs_n
                .properties
                .insert("likelihoods_json".to_string(), "[0.95,0.05]".to_string());
            *graph = graph.with_node_added(obs_n);

            let mk_q = |id: &str, prior: &str| hbllm_hcir_cognition::hbllm_hcir_graph::FastNode {
                id: id.to_string(),
                node_type: "curiosity_question".to_string(),
                lifecycle: VALIDITY_ACTIVE.to_string(),
                properties: std::collections::HashMap::from([
                    ("question_revision".to_string(), "1".to_string()),
                    ("created_at_ms".to_string(), "1500".to_string()),
                    (
                        "hypothesis_ids_json".to_string(),
                        r#"["h1","h2"]"#.to_string(),
                    ),
                    ("prior_probs_json".to_string(), prior.to_string()),
                ]),
                created_at: 1500.0,
            };
            let mk_ev = |id: &str, qid: Option<&str>, lik: &str, life: &str, ts: i64| {
                let mut props = std::collections::HashMap::from([
                    ("likelihoods_json".to_string(), lik.to_string()),
                    ("acquisition_ms".to_string(), ts.to_string()),
                ]);
                if let Some(q) = qid {
                    props.insert("question_id".to_string(), q.to_string());
                }
                hbllm_hcir_cognition::hbllm_hcir_graph::FastNode {
                    id: id.to_string(),
                    node_type: "evidence_item".to_string(),
                    lifecycle: life.to_string(),
                    properties: props,
                    created_at: ts as f64,
                }
            };
            *graph = graph.with_node_added(mk_q("q-live", "[0.5,0.5]"));
            *graph = graph.with_node_added(mk_ev(
                "ev-withdrawn",
                Some("q-live"),
                "[0.9,0.1]",
                VALIDITY_ERASED,
                2000,
            ));
            *graph = graph.with_node_added(mk_ev(
                "ev-other-q",
                Some("other-question"),
                "[0.9,0.1]",
                VALIDITY_ACTIVE,
                2000,
            ));
            // Same instant as obs-s2-ok (ts=2000), active, NO positive link!
            *graph = graph.with_node_added(mk_ev(
                "ev-unlinked-same-ts",
                None,
                "[0.99,0.01]",
                VALIDITY_ACTIVE,
                2000,
            ));
            // Edge-linked (no question_id property) evidence item.
            *graph = graph.with_node_added(mk_ev(
                "ev-edge-ok",
                None,
                "[0.6,0.4]",
                VALIDITY_ACTIVE,
                2000,
            ));
            *graph = graph.with_edge_added(hbllm_hcir_cognition::hbllm_hcir_graph::FastEdge {
                id: "edge:ev-edge-ok:q-live".to_string(),
                edge_type: "EVIDENCE_FOR".to_string(),
                sources: vec!["ev-edge-ok".to_string()],
                targets: vec!["q-live".to_string()],
                weight: 1.0,
                properties: std::collections::HashMap::new(),
                created_at: 2000.0,
            });
            // Paired control: identical questions + identical evidence, differing caller claims!
            *graph = graph.with_node_added(mk_q("q-pair-1", "[0.5,0.5]"));
            *graph = graph.with_node_added(mk_q("q-pair-2", "[0.5,0.5]"));
            *graph = graph.with_node_added(mk_ev(
                "ev-p1",
                Some("q-pair-1"),
                "[0.85,0.15]",
                VALIDITY_ACTIVE,
                2000,
            ));
            *graph = graph.with_node_added(mk_ev(
                "ev-p2",
                Some("q-pair-2"),
                "[0.85,0.15]",
                VALIDITY_ACTIVE,
                2000,
            ));
            // Edge cases: contradictory [0,0], high-conf wrong prior, tied [0.5,0.5], tiny gain.
            *graph = graph.with_node_added(mk_q("q-contra", "[0.5,0.5]"));
            *graph = graph.with_node_added(mk_ev(
                "ev-contra",
                Some("q-contra"),
                "[0.0,0.0]",
                VALIDITY_ACTIVE,
                2000,
            ));
            *graph = graph.with_node_added(mk_q("q-wrong-prior", "[0.95,0.05]"));
            *graph = graph.with_node_added(mk_ev(
                "ev-flip",
                Some("q-wrong-prior"),
                "[0.05,0.95]",
                VALIDITY_ACTIVE,
                2000,
            ));
            *graph = graph.with_node_added(mk_q("q-tied", "[0.5,0.5]"));
            *graph = graph.with_node_added(mk_ev(
                "ev-tie",
                Some("q-tied"),
                "[0.5,0.5]",
                VALIDITY_ACTIVE,
                2000,
            ));
            Ok((prev_ext.map(str::to_string), ()))
        },
    )
    .unwrap();
    let rev0 = rt.tx_revision().unwrap();
    drop(rt);

    // 1. ReadOnly estimate NEVER mutates durable revision or consumes receipt_id `rcpt-live-1`.
    let est = state.execute_capability(
        &g,
        "multimodal.resolve_curiosity",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        &serde_json::json!({
            "action": "estimate",
            "question_id": "q-live",
            "receipt_id": "rcpt-live-1",
            "hypothesis_ids": ["h1", "h2"],
            "prior_probs": [0.5, 0.5],
            "posterior_probs": [0.95, 0.05],
            "after_evidence_ids": ["obs-s2-ok"]
        }),
    );
    assert_eq!(est.status, CognitiveStatus::Ok, "{est:?}");
    assert_eq!(est.payload["result_kind"], "estimate");
    assert_eq!(est.effects_committed, 0);

    // 2. Reject missing, withdrawn, wrong-question, and unlinked same-timestamp evidence.
    for bad_ev in [
        "missing-ev",
        "ev-withdrawn",
        "ev-other-q",
        "ev-unlinked-same-ts",
    ] {
        let r = state.execute_capability(
            &g,
            "multimodal.resolve_curiosity",
            BranchMode::Live,
            CognitiveMode::Execute,
            &serde_json::json!({
                "action": "resolve",
                "question_id": "q-live",
                "receipt_id": format!("rcpt-bad-{bad_ev}"),
                "hypothesis_ids": ["h1", "h2"],
                "after_evidence_ids": [bad_ev]
            }),
        );
        assert_eq!(
            r.status,
            CognitiveStatus::InvalidInput,
            "bad_ev={bad_ev}: {r:?}"
        );
        assert_eq!(r.effects_committed, 0);
    }

    // 3. R1 serial retry with expected_revision=1: 1st Accepted (1 effect), 2nd Ok replay (0 effects,
    //    same revision_after and decision!).
    let s1 = state.execute_capability(
        &g,
        "multimodal.resolve_curiosity",
        BranchMode::Live,
        CognitiveMode::Execute,
        &serde_json::json!({
            "action": "resolve",
            "question_id": "q-live",
            "receipt_id": "rcpt-serial-1",
            "expected_revision": 1,
            "hypothesis_ids": ["h1", "h2"],
            "after_evidence_ids": ["ev-edge-ok"]
        }),
    );
    assert_eq!(s1.status, CognitiveStatus::Accepted, "{s1:?}");
    assert_eq!(s1.effects_committed, 1);
    assert_eq!(s1.payload["pre_commit_revision"], 1);
    assert_eq!(s1.payload["revision_after"], rev0 + 1);
    let s2 = state.execute_capability(
        &g,
        "multimodal.resolve_curiosity",
        BranchMode::Live,
        CognitiveMode::Execute,
        &serde_json::json!({
            "action": "resolve",
            "question_id": "q-live",
            "receipt_id": "rcpt-serial-1",
            "expected_revision": 1,
            "hypothesis_ids": ["h1", "h2"],
            "after_evidence_ids": ["ev-edge-ok"]
        }),
    );
    assert_eq!(s2.status, CognitiveStatus::Ok, "{s2:?}");
    assert_eq!(s2.payload["duplicate_receipt"], true);
    assert_eq!(s2.payload["replayed"], true);
    assert_eq!(s2.effects_committed, 0);
    assert_eq!(s2.payload["revision_after"], s1.payload["revision_after"]);
    assert_eq!(s2.payload["posterior_probs"], s1.payload["posterior_probs"]);

    // 3b. Re-submitting identical evidence under a DIFFERENT receipt -> no_new_evidence, 0 effects!
    let r_nonew = state.execute_capability(
        &g,
        "multimodal.resolve_curiosity",
        BranchMode::Live,
        CognitiveMode::Execute,
        &serde_json::json!({
            "action": "resolve",
            "question_id": "q-live",
            "receipt_id": "rcpt-diff-no-new",
            "hypothesis_ids": ["h1", "h2"],
            "after_evidence_ids": ["ev-edge-ok"]
        }),
    );
    assert_eq!(r_nonew.status, CognitiveStatus::Ok, "{r_nonew:?}");
    assert_eq!(r_nonew.payload["status"], "no_new_evidence");
    assert_eq!(r_nonew.effects_committed, 0);

    // 4. Simulation deduplicates locally without touching live revision or consuming `rcpt-live-1`.
    let sim1 = state.execute_capability(
        &g,
        "multimodal.resolve_curiosity",
        BranchMode::Simulation,
        CognitiveMode::Execute,
        &serde_json::json!({
            "action": "resolve",
            "question_id": "q-live",
            "receipt_id": "rcpt-live-1",
            "expected_revision": 2,
            "hypothesis_ids": ["h1", "h2"],
            "after_evidence_ids": ["obs-s2-ok"]
        }),
    );
    assert_eq!(sim1.status, CognitiveStatus::Accepted, "{sim1:?}");
    assert_eq!(sim1.payload["simulated"], true);
    assert_eq!(sim1.effects_committed, 0);

    // 5. R1 Barrier-synchronized 4-way concurrent retry: EXACTLY 1 Accepted (effects=1) and
    //    EXACTLY 3 Ok duplicate replays (effects=0, identical decision & revision_after), 0 errors!
    let barrier = Arc::new(std::sync::Barrier::new(4));
    let mut handles = Vec::new();
    for _ in 0..4 {
        let st = state.clone();
        let gg = g.clone();
        let bar = barrier.clone();
        handles.push(std::thread::spawn(move || {
            bar.wait();
            st.execute_capability(
                &gg,
                "multimodal.resolve_curiosity",
                BranchMode::Live,
                CognitiveMode::Execute,
                &serde_json::json!({
                    "action": "resolve",
                    "question_id": "q-live",
                    "receipt_id": "rcpt-live-1",
                    "expected_revision": 2,
                    "hypothesis_ids": ["h1", "h2"],
                    "after_evidence_ids": ["obs-s2-ok"]
                }),
            )
        }));
    }
    let outcomes: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    for (i, o) in outcomes.iter().enumerate() {
        println!(
            "R1_RETRY_{i} status={:?} effects={} dup={} replayed={} pre_rev={} rev_after={} post={}",
            o.status,
            o.effects_committed,
            o.payload["duplicate_receipt"],
            o.payload["replayed"],
            o.payload["pre_commit_revision"],
            o.payload["revision_after"],
            o.payload["posterior_probs"]
        );
    }
    let accepted: Vec<_> = outcomes
        .iter()
        .filter(|o| o.status == CognitiveStatus::Accepted)
        .collect();
    let replays: Vec<_> = outcomes
        .iter()
        .filter(|o| o.status == CognitiveStatus::Ok)
        .collect();
    assert_eq!(accepted.len(), 1, "expected 1 Accepted: {outcomes:?}");
    assert_eq!(replays.len(), 3, "expected 3 Ok replays: {outcomes:?}");
    assert_eq!(accepted[0].effects_committed, 1);
    for rp in &replays {
        assert_eq!(rp.effects_committed, 0);
        assert_eq!(rp.payload["duplicate_receipt"], true);
        assert_eq!(rp.payload["replayed"], true);
        assert_eq!(
            rp.payload["revision_after"],
            accepted[0].payload["revision_after"]
        );
        assert_eq!(
            rp.payload["posterior_probs"],
            accepted[0].payload["posterior_probs"]
        );
    }

    // 6. R2 Paired control: identical evidence + different caller-claimed probabilities ->
    //    EXACT same authoritative posterior/decision!
    let p1 = state.execute_capability(
        &g,
        "multimodal.resolve_curiosity",
        BranchMode::Live,
        CognitiveMode::Execute,
        &serde_json::json!({
            "action": "resolve",
            "question_id": "q-pair-1",
            "receipt_id": "rcpt-p1",
            "prior_probs": [0.99, 0.01],
            "posterior_probs": [0.01, 0.99],
            "after_evidence_ids": ["ev-p1"]
        }),
    );
    let p2 = state.execute_capability(
        &g,
        "multimodal.resolve_curiosity",
        BranchMode::Live,
        CognitiveMode::Execute,
        &serde_json::json!({
            "action": "resolve",
            "question_id": "q-pair-2",
            "receipt_id": "rcpt-p2",
            "prior_probs": [0.1, 0.9],
            "posterior_probs": [0.99, 0.01],
            "after_evidence_ids": ["ev-p2"]
        }),
    );
    assert_eq!(p1.status, CognitiveStatus::Accepted, "{p1:?}");
    assert_eq!(p2.status, CognitiveStatus::Accepted, "{p2:?}");
    assert_eq!(p1.payload["posterior_probs"], p2.payload["posterior_probs"]);
    assert_eq!(p1.payload["top_hypothesis"], p2.payload["top_hypothesis"]);
    assert_eq!(p1.payload["resolved"], p2.payload["resolved"]);

    // 7. R2 Edge cases: contradictory [0,0], high-conf wrong prior, tied [0.5,0.5].
    let contra = state.execute_capability(
        &g,
        "multimodal.resolve_curiosity",
        BranchMode::Live,
        CognitiveMode::Execute,
        &serde_json::json!({"action": "resolve", "question_id": "q-contra", "receipt_id": "r-c", "after_evidence_ids": ["ev-contra"]}),
    );
    assert_eq!(contra.payload["contradictory"], true);
    assert_eq!(contra.payload["resolved"], false);
    let flip = state.execute_capability(
        &g,
        "multimodal.resolve_curiosity",
        BranchMode::Live,
        CognitiveMode::Execute,
        &serde_json::json!({"action": "resolve", "question_id": "q-wrong-prior", "receipt_id": "r-f", "after_evidence_ids": ["ev-flip"]}),
    );
    assert_eq!(flip.payload["uncertainty_increased"], true);
    assert_eq!(flip.payload["resolved"], false);
    let tie = state.execute_capability(
        &g,
        "multimodal.resolve_curiosity",
        BranchMode::Live,
        CognitiveMode::Execute,
        &serde_json::json!({"action": "resolve", "question_id": "q-tied", "receipt_id": "r-t", "after_evidence_ids": ["ev-tie"]}),
    );
    assert_eq!(tie.payload["resolved"], false);
    assert_eq!(tie.payload["reason"], "insufficient_information_gain");

    // 8. Changed payload with same receipt_id MUST return Conflict!
    let conflict = state.execute_capability(
        &g,
        "multimodal.resolve_curiosity",
        BranchMode::Live,
        CognitiveMode::Execute,
        &serde_json::json!({
            "action": "resolve",
            "question_id": "q-live",
            "receipt_id": "rcpt-live-1",
            "expected_revision": 2,
            "hypothesis_ids": ["h1", "h2"],
            "posterior_probs": [0.99, 0.01],
            "after_evidence_ids": ["obs-s2-ok"]
        }),
    );
    assert_eq!(conflict.status, CognitiveStatus::Conflict, "{conflict:?}");

    // 9. Replay survives NodeServerState reopen from disk (simulated restart)!
    let prev_rev_after = accepted[0].payload["revision_after"].clone();
    drop(state);
    let docs2 = AtomicDocumentStore::open_or_create(dir.join("docs.json")).unwrap();
    let state2 =
        Arc::new(NodeServerState::try_new(AuthService::new(secret), docs2, dir.clone()).unwrap());
    let g2 = state2
        .issue_local_grant(key.clone(), g.scopes().clone(), false, 300_000)
        .unwrap();
    let post_restart_replay = state2.execute_capability(
        &g2,
        "multimodal.resolve_curiosity",
        BranchMode::Live,
        CognitiveMode::Execute,
        &serde_json::json!({
            "action": "resolve",
            "question_id": "q-live",
            "receipt_id": "rcpt-live-1",
            "expected_revision": 2,
            "hypothesis_ids": ["h1", "h2"],
            "after_evidence_ids": ["obs-s2-ok"]
        }),
    );
    assert_eq!(
        post_restart_replay.status,
        CognitiveStatus::Ok,
        "{post_restart_replay:?}"
    );
    assert_eq!(post_restart_replay.payload["duplicate_receipt"], true);
    assert_eq!(post_restart_replay.effects_committed, 0);
    assert_eq!(
        post_restart_replay.payload["revision_after"],
        prev_rev_after
    );

    // 10. Revocation denies even replay!
    state2.auth.lock().unwrap().revoke_principal(key);
    let rev_replay = state2.execute_capability(
        &g2,
        "multimodal.resolve_curiosity",
        BranchMode::Live,
        CognitiveMode::Execute,
        &serde_json::json!({
            "action": "resolve",
            "question_id": "q-live",
            "receipt_id": "rcpt-live-1",
            "expected_revision": 2,
            "hypothesis_ids": ["h1", "h2"],
            "after_evidence_ids": ["obs-s2-ok"]
        }),
    );
    assert_eq!(rev_replay.status, CognitiveStatus::Denied, "{rev_replay:?}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn section3_node_multimodal_dialogue_disagreement_ref_validation_and_sensor() {
    let dir = tmp_dir("sec3_dialogue");
    let auth = AuthService::new("sec3-secret-0123456789abcdef");
    let docs = AtomicDocumentStore::open_or_create(dir.join("docs.json")).unwrap();
    let state = Arc::new(NodeServerState::try_new(auth, docs, dir.clone()).unwrap());
    let key = SessionKey {
        tenant_id: "t_s3".into(),
        workspace_id: "ws_s3".into(),
        principal_id: "alice".into(),
    };
    let (mut rt, g) = open_rt(&state, &key);
    let cfg = MultimodalLearnerConfig::default();
    let core = NativePerceptionCore;

    // Two independently supported concepts A (audio + wordA) and B (vision + sensor + wordB).
    let img_a = render_synthetic_rgba(32, 32, [10, 10, 10], [230, 30, 30], 0, 0, 3);
    let img_b = render_synthetic_rgba(32, 32, [10, 10, 10], [30, 40, 235], 2, 0, 7);
    let wav_a = core
        .synthesize_text_wav("alphanote", 16_000, 140.0, 0.06)
        .unwrap();
    let word_a = "alphatoken".to_string();
    let word_b = "betatoken".to_string();

    let c_a = MultimodalCycleLearner::observe_batch_fused(
        &mut rt,
        &MultimodalBatch {
            event_id: "ev-a".into(),
            vision: Some(RawVisionStimulus {
                obs_id: "obs-s3-vis-a".into(),
                source_id: "sess-1".into(),
                acquisition_ms: 1_000,
                clock_domain: "mono".into(),
                width: 32,
                height: 32,
                rgba: img_a.clone(),
            }),
            provenance: "sensor_stream".into(),
            allowed_use: "learning".into(),
            ..MultimodalBatch::default()
        },
        &cfg,
        None,
    )
    .unwrap()
    .concept_id;
    MultimodalCycleLearner::bind_delayed_name(
        &mut rt,
        &DelayedNamingEvent {
            event_id: "nm-a".into(),
            vision: RawVisionStimulus {
                obs_id: "obs-s3-nva".into(),
                source_id: "sess-1".into(),
                acquisition_ms: 1_100,
                clock_domain: "mono".into(),
                width: 32,
                height: 32,
                rgba: img_a,
            },
            written_form: Some(word_a),
            spoken_wav: Some(RawAudioStimulus {
                obs_id: "obs-s3-spka".into(),
                source_id: "sess-1".into(),
                acquisition_ms: 1_100,
                clock_domain: "mono".into(),
                wav_bytes: wav_a.clone(),
            }),
            language_tag: "x-dev".into(),
            context_key: Some("ctx-s3".into()),
            provenance: "teacher".into(),
        },
        &cfg,
    )
    .unwrap();

    let c_b = MultimodalCycleLearner::observe_batch_fused(
        &mut rt,
        &MultimodalBatch {
            event_id: "ev-b".into(),
            vision: Some(RawVisionStimulus {
                obs_id: "obs-s3-vis-b".into(),
                source_id: "sess-2".into(),
                acquisition_ms: 2_000,
                clock_domain: "mono".into(),
                width: 32,
                height: 32,
                rgba: img_b.clone(),
            }),
            sensor: Some(RawSensorStimulus {
                sample: SensorSample {
                    sample_id: "obs-s3-sen-b".into(),
                    sensor_id: "thermo-1".into(),
                    value: Some(42.5),
                    timestamp_ms: 2_000,
                    unit: "degC".into(),
                    reference_frame: "room".into(),
                    calibration_rev: 1,
                    uncertainty: 0.2,
                },
                clock_domain: "mono".into(),
            }),
            provenance: "sensor_stream".into(),
            allowed_use: "learning".into(),
            ..MultimodalBatch::default()
        },
        &cfg,
        None,
    )
    .unwrap()
    .concept_id;
    MultimodalCycleLearner::bind_delayed_name(
        &mut rt,
        &DelayedNamingEvent {
            event_id: "nm-b".into(),
            vision: RawVisionStimulus {
                obs_id: "obs-s3-nvb".into(),
                source_id: "sess-2".into(),
                acquisition_ms: 2_100,
                clock_domain: "mono".into(),
                width: 32,
                height: 32,
                rgba: img_b,
            },
            written_form: Some(word_b.clone()),
            spoken_wav: None,
            language_tag: "x-dev".into(),
            context_key: Some("ctx-s3".into()),
            provenance: "teacher".into(),
        },
        &cfg,
    )
    .unwrap();
    assert_ne!(c_a, c_b);

    // Random non-observation active node (must NEVER be accepted as scene_ref!).
    rt.transact_graph_and_extension_with_rev(
        hbllm_node::state_persist::WORKSPACE_STATE_EXT_KEY,
        |_rev, graph, prev_ext| {
            *graph = graph.with_node_added(hbllm_hcir_cognition::hbllm_hcir_graph::FastNode {
                id: "random-active-node".to_string(),
                node_type: "capability_memory".to_string(),
                lifecycle: VALIDITY_ACTIVE.to_string(),
                properties: std::collections::HashMap::new(),
                created_at: 100.0,
            });
            Ok((prev_ext.map(str::to_string), ()))
        },
    )
    .unwrap();
    drop(rt);

    // 1. Single-referent audio=A vs text=B -> clarification_required (invariant to JSON key order)!
    let d1 = state.execute_capability(
        &g,
        "multimodal.dialogue",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        &serde_json::json!({
            "audio_base64": b64(&wav_a),
            "text": word_b,
            "context_hint": "ctx-s3",
            "proposed_action_intent": {"kind": "reach", "target": "unknown"},
            "allowed_use": "query"
        }),
    );
    assert_eq!(d1.status, CognitiveStatus::Ok, "{d1:?}");
    assert_eq!(d1.payload["status"], "clarification_required", "{d1:?}");
    assert!(d1.payload["concept_id"].is_null());
    assert_eq!(
        d1.payload["clarification"]["reason"],
        "modality_disagreement"
    );
    assert_eq!(d1.payload["uncertainty"], 1.0);
    assert!(d1.payload["approved_motor_command"].is_null());
    assert_eq!(d1.payload["proposed_action_intent"]["kind"], "reach");

    // 2. multi_object=true returns separate bindings and independent citations!
    let dm = state.execute_capability(
        &g,
        "multimodal.dialogue",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        &serde_json::json!({
            "text": word_b,
            "audio_base64": b64(&wav_a),
            "context_hint": "ctx-s3",
            "multi_object": true,
            "allowed_use": "query"
        }),
    );
    assert_eq!(dm.status, CognitiveStatus::Ok, "{dm:?}");
    assert_eq!(dm.payload["status"], "answered");
    assert!(dm.payload["concept_id"].is_null());
    assert_eq!(dm.payload["bindings"].as_array().unwrap().len(), 2);

    // 3. Wrong ref node type, wrong session, malformed audio, explicit silence, and valid sensor-only!
    let bad_type = state.execute_capability(
        &g,
        "multimodal.dialogue",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        &serde_json::json!({"scene_ref": "random-active-node", "allowed_use": "query"}),
    );
    assert_eq!(bad_type.status, CognitiveStatus::InvalidInput);
    let bad_sess = state.execute_capability(
        &g,
        "multimodal.dialogue",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        &serde_json::json!({"scene_ref": "obs-s3-vis-a", "session_ref": "wrong-sess", "allowed_use": "query"}),
    );
    assert_eq!(bad_sess.status, CognitiveStatus::Denied);
    let bad_wav = state.execute_capability(
        &g,
        "multimodal.dialogue",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        &serde_json::json!({"audio_base64": b64(b"NOT_A_WAV_PAYLOAD"), "allowed_use": "query"}),
    );
    assert_eq!(bad_wav.status, CognitiveStatus::InvalidInput);
    let silence = state.execute_capability(
        &g,
        "multimodal.dialogue",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        &serde_json::json!({"audio_silence": true, "allowed_use": "query"}),
    );
    assert_eq!(silence.status, CognitiveStatus::Ok);
    assert_eq!(silence.payload["status"], "insufficient_evidence");
    assert_eq!(
        silence.payload["clarification"]["reason"],
        "audio_silence_no_other_modality"
    );
    let sensor_q = state.execute_capability(
        &g,
        "multimodal.dialogue",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        &serde_json::json!({
            "sensor": {"unit": "degC", "value": 42.5, "uncertainty": 0.2},
            "allowed_use": "query"
        }),
    );
    assert_eq!(sensor_q.status, CognitiveStatus::Ok, "{sensor_q:?}");
    assert_eq!(sensor_q.payload["status"], "answered");
    assert_eq!(sensor_q.payload["concept_id"].as_str(), Some(c_b.as_str()));

    let _ = fs::remove_dir_all(&dir);
}
