//! Phase 4 & Phase 5 regression tests:
//! - Universal `/v1/multimodal/observe` sensor sequences, invalid/missing sensor rejection,
//!   deterministic retry without explicit timestamps, policy denial on `self_output`,
//!   empty-attach rejection, full metadata replay digest, and all 7 public authenticated
//!   multimodal endpoints (`#27–36`).
//! - In-tx grant revocation, simultaneous policy change, cross-process grant change,
//!   and `DeviceDispatchOwner::reconcile_from_trusted_observation` binding expected
//!   postconditions internally without caller-supplied booleans (`#37–45`).

#[cfg(feature = "failpoints")]
use std::collections::BTreeSet;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use hbllm_hcir_cognition::hbllm_perception_rs::ffi::NativePerceptionCore;
use hbllm_hcir_cognition::render_synthetic_rgba;
#[cfg(feature = "failpoints")]
use hbllm_hcir_vm::{
    DeviceDispatchOwner, EffectIntent, EffectLifecycleState, TransportOutcome,
    TrustedObservationRecord,
};
use hbllm_node::{
    base64_encode, AtomicDocumentStore, AuthClaims, AuthService, NodeServer, NodeServerState,
    SessionKey,
};

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

fn temp_dir(label: &str) -> std::path::PathBuf {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!(
        "hbllm_p45_{label}_{}_{ts}_{id}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64
}

fn http_req(
    addr: &str,
    method: &str,
    path: &str,
    token: &str,
    body: Option<&serde_json::Value>,
) -> (u16, String) {
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    let payload = body
        .map(|v| serde_json::to_string(v).unwrap())
        .unwrap_or_default();
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {token}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    );
    s.write_all(req.as_bytes()).unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    let (hdr, b) = resp.split_once("\r\n\r\n").unwrap_or((&resp, ""));
    let code: u16 = hdr
        .lines()
        .next()
        .unwrap_or("")
        .split_whitespace()
        .nth(1)
        .unwrap_or("0")
        .parse()
        .unwrap_or(0);
    (code, b.to_string())
}

fn mint(auth: &AuthService, key: SessionKey, scopes: &[&str], ttl_ms: u64) -> String {
    auth.mint_bearer(&AuthClaims {
        token_id: format!("tok-{}", NEXT_ID.fetch_add(1, Ordering::Relaxed)),
        key,
        is_admin: false,
        scopes: scopes.iter().map(|s| s.to_string()).collect(),
        expires_at_ms: now_ms() + ttl_ms,
        issued_epoch: 0,
    })
    .unwrap()
}

#[test]
fn p4_universal_ingress_sensors_retry_and_all_endpoints() {
    let dir = temp_dir("ingress");
    let auth = AuthService::new("test-secret-p45-ingress");
    let key = SessionKey {
        tenant_id: "t-p4".into(),
        workspace_id: "w-p4".into(),
        principal_id: "alice".into(),
    };
    let tok_rw = mint(
        &auth,
        key.clone(),
        &["kb.read", "kb.write", "learning.write"],
        60_000,
    );
    let tok_ro = mint(&auth, key, &["kb.read"], 60_000);
    let docs = AtomicDocumentStore::open_or_create(dir.join("documents.json")).unwrap();
    let state = Arc::new(NodeServerState::new(auth, docs, dir.clone()));
    let srv = NodeServer::bind("127.0.0.1:0", state).unwrap();
    let addr = srv.local_addr().to_string();

    // 1. Sensor-only missing value rejected 400 (NOT coerced to 0.0!).
    let (c_miss, _) = http_req(
        &addr,
        "POST",
        "/v1/multimodal/observe",
        &tok_rw,
        Some(&serde_json::json!({
            "event_id": "s-miss",
            "sensor": {"sample_id": "sm1", "sensor_id": "th1", "value": null, "unit": "C", "uncertainty": 0.1}
        })),
    );
    assert_eq!(c_miss, 400);

    // 2. Malformed sensor entry (missing unit) rejected 400.
    let (c_bad, _) = http_req(
        &addr,
        "POST",
        "/v1/multimodal/observe",
        &tok_rw,
        Some(&serde_json::json!({
            "event_id": "s-bad",
            "sensors": [{"sample_id": "sb1", "value": 25.0}]
        })),
    );
    assert_eq!(c_bad, 400);

    // 3. Disallowed allowed_use rejected 403.
    let (c_pol, _) = http_req(
        &addr,
        "POST",
        "/v1/multimodal/observe",
        &tok_rw,
        Some(&serde_json::json!({
            "event_id": "s-pol",
            "allowed_use": "self_output",
            "sensor": {"sample_id": "sp1", "sensor_id": "th1", "value": 25.0, "unit": "C", "uncertainty": 0.1}
        })),
    );
    assert_eq!(c_pol, 403);

    // 4a. Universal observe with sensors sequence & explicit clock -> retry stays idempotent!
    let img = render_synthetic_rgba(48, 48, [12, 18, 22], [220, 90, 40], 0, 0, 3);
    let wav = NativePerceptionCore
        .synthesize_text_wav("nema", 16_000, 130.0, 0.06)
        .unwrap();
    let observe_body = serde_json::json!({
        "event_id": "mm-seq-1",
        "source_id": "rig-1",
        "clock_domain": "rig-sync",
        "acquisition_ms": 1000,
        "vision_rgba_base64": base64_encode(&img),
        "vision_width": 48,
        "vision_height": 48,
        "audio_base64": base64_encode(&wav),
        "sensors": [
            {"sample_id": "sq1", "sensor_id": "th-a", "value": 21.5, "unit": "C", "uncertainty": 0.2, "reference_frame": "room"},
            {"sample_id": "sq2", "sensor_id": "th-b", "value": 21.7, "unit": "C", "uncertainty": 0.2, "reference_frame": "room"}
        ],
    });
    // 4b. Unrelated sources with NO timestamps must retry deterministically AND must NOT imply simultaneity.
    let no_ts_body = serde_json::json!({
        "event_id": "mm-no-ts-1",
        "vision_source_id": "cam-unclocked",
        "vision_rgba_base64": base64_encode(&render_synthetic_rgba(48, 48, [10, 10, 10], [30, 210, 60], 2, 0, 19)),
        "vision_width": 48,
        "vision_height": 48,
        "audio_source_id": "mic-unclocked",
        "audio_base64": base64_encode(&NativePerceptionCore.synthesize_text_wav("kelo", 16_000, 175.0, 0.06).unwrap()),
    });
    let (c_nt1, b_nt1) = http_req(
        &addr,
        "POST",
        "/v1/multimodal/observe",
        &tok_rw,
        Some(&no_ts_body),
    );
    assert_eq!(c_nt1, 200, "b_nt1={b_nt1}");
    let j_nt1: serde_json::Value = serde_json::from_str(&b_nt1).unwrap();
    let cid_nt = j_nt1["concept_id"].as_str().unwrap().to_string();
    std::thread::sleep(Duration::from_millis(15));
    let (c_nt2, b_nt2) = http_req(
        &addr,
        "POST",
        "/v1/multimodal/observe",
        &tok_rw,
        Some(&no_ts_body),
    );
    assert_eq!(c_nt2, 200, "b_nt2={b_nt2}");
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&b_nt2).unwrap()["replayed"],
        true
    );
    let (_, b_co_nt) = http_req(&addr, "GET", "/v1/multimodal/concepts", &tok_ro, None);
    let nt_entry = serde_json::from_str::<serde_json::Value>(&b_co_nt).unwrap()["concepts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["concept_id"] == cid_nt)
        .cloned()
        .unwrap();
    assert!(
        nt_entry["visual_count"].as_u64().unwrap() + nt_entry["audio_count"].as_u64().unwrap() == 1,
        "omitted HTTP timestamps across unrelated sources must not imply simultaneity: {nt_entry}"
    );
    let (c1, b1) = http_req(
        &addr,
        "POST",
        "/v1/multimodal/observe",
        &tok_rw,
        Some(&observe_body),
    );
    assert_eq!(c1, 200, "b1={b1}");
    let j1: serde_json::Value = serde_json::from_str(&b1).unwrap();
    let cid = j1["concept_id"].as_str().unwrap().to_string();
    assert_eq!(j1["replayed"], false);

    std::thread::sleep(Duration::from_millis(15));
    let (c2, b2) = http_req(
        &addr,
        "POST",
        "/v1/multimodal/observe",
        &tok_rw,
        Some(&observe_body),
    );
    assert_eq!(c2, 200, "b2={b2}");
    let j2: serde_json::Value = serde_json::from_str(&b2).unwrap();
    assert_eq!(
        j2["replayed"], true,
        "retry without timestamp MUST replay deterministically"
    );
    assert_eq!(j2["concept_id"], cid);

    // 5. Empty attach rejected 400.
    let (c_ea, _) = http_req(
        &addr,
        "POST",
        "/v1/multimodal/attach",
        &tok_rw,
        Some(&serde_json::json!({"event_id": "att-empty", "concept_id": cid})),
    );
    assert_eq!(c_ea, 400);

    // 6. Attach written form & verify metadata digest mismatch detection on replay!
    let (c_a1, _) = http_req(
        &addr,
        "POST",
        "/v1/multimodal/attach",
        &tok_rw,
        Some(&serde_json::json!({
            "event_id": "att-1", "concept_id": cid, "written_form": "nema",
            "language_tag": "art", "source_id": "tutor-1", "clock_domain": "mono"
        })),
    );
    assert_eq!(c_a1, 200);
    let (c_a_dup, _) = http_req(
        &addr,
        "POST",
        "/v1/multimodal/attach",
        &tok_rw,
        Some(&serde_json::json!({
            "event_id": "att-1", "concept_id": cid, "written_form": "nema",
            "language_tag": "art", "source_id": "tutor-DIFFERENT", "clock_domain": "mono"
        })),
    );
    assert_eq!(
        c_a_dup, 409,
        "changing metadata under same event_id must fail with 409 Conflict"
    );

    // 7. Read-only endpoints: query, hypotheses, concepts, evidence, relationships!
    let (c_q, b_q) = http_req(
        &addr,
        "POST",
        "/v1/multimodal/query",
        &tok_ro,
        Some(&serde_json::json!({"modality": "text", "text": "nema"})),
    );
    assert_eq!(c_q, 200, "b_q={b_q}");
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&b_q).unwrap()["concept_id"],
        cid
    );

    let (c_h, b_h) = http_req(
        &addr,
        "POST",
        "/v1/multimodal/hypotheses",
        &tok_ro,
        Some(&serde_json::json!({"audio_base64": base64_encode(&wav)})),
    );
    assert_eq!(c_h, 200, "b_h={b_h}");
    assert!(
        serde_json::from_str::<serde_json::Value>(&b_h).unwrap()["count"]
            .as_u64()
            .unwrap()
            >= 1
    );

    let (c_co, b_co) = http_req(&addr, "GET", "/v1/multimodal/concepts", &tok_ro, None);
    assert_eq!(c_co, 200, "b_co={b_co}");
    let j_co: serde_json::Value = serde_json::from_str(&b_co).unwrap();
    assert_eq!(j_co["count"], 2);
    let seq_entry = j_co["concepts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["concept_id"] == cid)
        .unwrap();
    assert_eq!(seq_entry["sensor_count"], 2);

    let (c_ev, b_ev) = http_req(
        &addr,
        "GET",
        &format!("/v1/multimodal/evidence?concept_id={cid}"),
        &tok_ro,
        None,
    );
    assert_eq!(c_ev, 200, "b_ev={b_ev}");
    assert!(
        serde_json::from_str::<serde_json::Value>(&b_ev).unwrap()["count"]
            .as_u64()
            .unwrap()
            >= 4
    );

    let (c_rel, b_rel) = http_req(
        &addr,
        "GET",
        &format!("/v1/multimodal/relationships?concept_id={cid}"),
        &tok_ro,
        None,
    );
    assert_eq!(c_rel, 200, "b_rel={b_rel}");
    assert!(
        serde_json::from_str::<serde_json::Value>(&b_rel).unwrap()["count"]
            .as_u64()
            .unwrap()
            >= 1
    );

    // 8. Create second concept & exercise POST /v1/multimodal/correct!
    let (_, b_c2) = http_req(
        &addr,
        "POST",
        "/v1/multimodal/observe",
        &tok_rw,
        Some(&serde_json::json!({
            "event_id": "mm-c2",
            "sensor": {"sample_id": "sc2", "sensor_id": "th-z", "value": 95.0, "unit": "C", "uncertainty": 0.2}
        })),
    );
    let c2 = serde_json::from_str::<serde_json::Value>(&b_c2).unwrap()["concept_id"]
        .as_str()
        .unwrap()
        .to_string();
    let (c_cor_ro, _) = http_req(
        &addr,
        "POST",
        "/v1/multimodal/correct",
        &tok_ro,
        Some(
            &serde_json::json!({"form_surface": "nema", "old_concept_id": cid, "new_concept_id": c2}),
        ),
    );
    assert_eq!(c_cor_ro, 403);
    let (c_cor, _) = http_req(
        &addr,
        "POST",
        "/v1/multimodal/correct",
        &tok_rw,
        Some(
            &serde_json::json!({"form_surface": "nema", "old_concept_id": cid, "new_concept_id": c2, "reason": "misbound"}),
        ),
    );
    assert_eq!(c_cor, 200);
    let (_, b_q2) = http_req(
        &addr,
        "POST",
        "/v1/multimodal/query",
        &tok_ro,
        Some(&serde_json::json!({"modality": "text", "text": "nema"})),
    );
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&b_q2).unwrap()["concept_id"],
        c2
    );

    srv.shutdown();
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(feature = "failpoints")]
#[test]
fn p5_in_tx_revocation_cross_process_grant_and_trusted_effect_verification() {
    let dir = temp_dir("auth_eff");
    let auth = AuthService::new("test-secret-p5-auth");
    let key = SessionKey {
        tenant_id: "t-p5".into(),
        workspace_id: "w-p5".into(),
        principal_id: "carol".into(),
    };
    let tok = mint(
        &auth,
        key.clone(),
        &["kb.read", "kb.write", "learning.write"],
        60_000,
    );
    let docs = AtomicDocumentStore::open_or_create(dir.join("documents.json")).unwrap();
    let state = Arc::new(NodeServerState::new(auth, docs, dir.clone()));
    let srv = NodeServer::bind("127.0.0.1:0", state.clone()).unwrap();
    let addr = srv.local_addr().to_string();

    // Cross-process revocation injected INSIDE pre_commit_hook (after feature extraction,
    // right before durable graph publication) MUST fail with 403 and persist zero concepts!
    let auth_path = dir.join("auth_state.json");
    let key_clone = key.clone();
    *state.pre_commit_hook.lock().unwrap() = Some(Arc::new(move || {
        let mut peer_auth = AuthService::new("test-secret-p5-auth");
        let _ = peer_auth.load_and_merge_state(&auth_path);
        peer_auth.revoke_principal(key_clone.clone());
        peer_auth.save_state_to_file(&auth_path).unwrap();
    }));

    let (code, body) = http_req(
        &addr,
        "POST",
        "/v1/multimodal/observe",
        &tok,
        Some(&serde_json::json!({
            "event_id": "revoked-in-tx",
            "sensor": {"sample_id": "sr1", "sensor_id": "th1", "value": 42.0, "unit": "C", "uncertainty": 0.1}
        })),
    );
    assert_eq!(code, 403, "body={body}");
    *state.pre_commit_hook.lock().unwrap() = None;
    srv.shutdown();

    // Verify zero concepts were committed on disk!
    let ro_grant = state
        .issue_local_grant(
            SessionKey {
                tenant_id: "t-p5".into(),
                workspace_id: "w-p5".into(),
                principal_id: "auditor".into(),
            },
            BTreeSet::from(["kb.read".to_string()]),
            false,
            60_000,
        )
        .unwrap();
    let snap = state
        .open_workspace_for_grant(&ro_grant)
        .unwrap()
        .read_view()
        .snapshot()
        .unwrap();
    assert_eq!(snap.nodes_of_type("concept_node").len(), 0);

    // Phase 5 #39–45 + Phase 2 #8: Separated observation/reconciliation/reward handles (no caller bool!).
    let owner = Arc::new(DeviceDispatchOwner::open(dir.join("effects.json")).unwrap());
    let gen = owner.grant_device("valve-1", "t-p5/w-p5", "carol");
    let src_admin = owner.source_admin_handle();
    let obs_ing = owner.observation_ingestor_handle(Some("t-p5/w-p5".into()));
    let reconciler = owner.reconciliation_handle();
    let rewarder = owner.reward_issuance_handle();
    src_admin.register_source("flow-sensor-1").unwrap();
    let now = 10_000u64;
    let payload_json = r#"{"cmd":"open"}"#.to_string();
    let intent = EffectIntent {
        operation_id: "op-unbound".into(),
        actuator_id: "valve-1".into(),
        partition_key: "t-p5/w-p5".into(),
        principal_id: "carol".into(),
        payload_digest: EffectIntent::compute_payload_digest(&payload_json),
        payload_json: payload_json.clone(),
        deadline_ms: now + 5_000,
        simulated: false,
    };
    owner
        .action_dispatch_handle()
        .dispatch_with_postcondition(&intent, None, now, None, &|_| {
            TransportOutcome::AckReported("ack".into())
        })
        .unwrap();
    let obs_ok = TrustedObservationRecord {
        observation_id: "obs-v1".into(),
        partition_key: "t-p5/w-p5".into(),
        actuator_id: "valve-1".into(),
        device_generation: gen,
        source_id: "flow-sensor-1".into(),
        observed_at_ms: now + 50,
        allowed_use: "live_verification".into(),
        observed_postcondition_digest: "post-open-ok".into(),
        simulated: false,
    };
    obs_ing.ingest(obs_ok.clone()).unwrap();
    assert!(
        reconciler
            .reconcile_by_ref("t-p5/w-p5", "op-unbound", "obs-v1")
            .is_err(),
        "unbound effect intent must fail trusted-observation verification"
    );

    let intent_bound = EffectIntent {
        operation_id: "op-bound".into(),
        ..intent.clone()
    };
    owner
        .action_dispatch_handle()
        .dispatch_with_postcondition(&intent_bound, Some("post-open-ok"), now, None, &|_| {
            TransportOutcome::AckReported("ack".into())
        })
        .unwrap();

    // Combined insert+verify API is disabled in production!
    #[allow(deprecated)]
    let combined_err =
        owner.reconcile_from_trusted_observation("op-bound", &obs_ok, "post-open-ok");
    assert!(combined_err.is_err());

    // Reject pre-operation timestamp, simulated, self_output, unknown allowed_use, unregistered source.
    let mut pre_op = obs_ok.clone();
    pre_op.observation_id = "obs-pre-op".into();
    pre_op.observed_at_ms = now - 1;
    obs_ing.ingest(pre_op).unwrap();
    assert!(reconciler
        .reconcile_by_ref("t-p5/w-p5", "op-bound", "obs-pre-op")
        .is_err());
    let mut sim_obs = obs_ok.clone();
    sim_obs.observation_id = "obs-sim".into();
    sim_obs.simulated = true;
    obs_ing.ingest(sim_obs).unwrap();
    assert!(reconciler
        .reconcile_by_ref("t-p5/w-p5", "op-bound", "obs-sim")
        .is_err());
    let mut self_obs = obs_ok.clone();
    self_obs.observation_id = "obs-self".into();
    self_obs.allowed_use = "self_output".into();
    obs_ing.ingest(self_obs).unwrap();
    assert!(reconciler
        .reconcile_by_ref("t-p5/w-p5", "op-bound", "obs-self")
        .is_err());
    let mut unk_use = obs_ok.clone();
    unk_use.observation_id = "obs-unk".into();
    unk_use.allowed_use = "unlisted_claim".into();
    obs_ing.ingest(unk_use).unwrap();
    assert!(reconciler
        .reconcile_by_ref("t-p5/w-p5", "op-bound", "obs-unk")
        .is_err());
    let mut untrusted_src = obs_ok.clone();
    untrusted_src.observation_id = "obs-untrusted".into();
    untrusted_src.source_id = "rogue-sensor".into();
    assert!(obs_ing.ingest(untrusted_src).is_err());
    // Cross-partition ingest rejected by scoped handle!
    let mut xpart = obs_ok.clone();
    xpart.observation_id = "obs-xpart".into();
    xpart.partition_key = "other/ws".into();
    assert!(obs_ing.ingest(xpart).is_err());

    // Valid matching trusted observation verified strictly by scoped ref + explicit reward once!
    let verified = reconciler
        .reconcile_by_ref("t-p5/w-p5", "op-bound", "obs-v1")
        .unwrap();
    assert_eq!(verified.state, EffectLifecycleState::Verified);
    assert!(!verified.reward_emitted);
    assert!(rewarder
        .issue_once("t-p5/w-p5", "op-bound", now + 60)
        .unwrap());
    assert!(!rewarder
        .issue_once("t-p5/w-p5", "op-bound", now + 61)
        .unwrap());

    // A4 #4: Simulated, Denied, and Expired retries with non-empty expected_postcondition_digest
    // return identical non-rewarding outcomes (0 sends) and reject changed digest!
    let sim_intent = EffectIntent {
        operation_id: "op-sim-digest".into(),
        simulated: true,
        ..intent.clone()
    };
    let s1 = owner
        .dispatch_with_postcondition(&sim_intent, Some("post-sim"), now, None, &|_| {
            panic!("simulated must never send")
        })
        .unwrap();
    let s2 = owner
        .dispatch_with_postcondition(&sim_intent, Some("post-sim"), now, None, &|_| {
            panic!("simulated retry must never send")
        })
        .unwrap();
    assert_eq!(s1.state, EffectLifecycleState::Simulated);
    assert_eq!(s1, s2);
    assert!(!s1.reward_emitted && s1.send_attempts == 0);
    assert!(owner
        .dispatch_with_postcondition(&sim_intent, Some("post-sim-CHANGED"), now, None, &|_| {
            TransportOutcome::LostAck
        })
        .is_err());

    let exp_intent = EffectIntent {
        operation_id: "op-exp-digest".into(),
        deadline_ms: now - 1,
        ..intent.clone()
    };
    let e1 = owner
        .dispatch_with_postcondition(&exp_intent, Some("post-exp"), now, None, &|_| {
            panic!("expired must never send")
        })
        .unwrap();
    let e2 = owner
        .dispatch_with_postcondition(&exp_intent, Some("post-exp"), now, None, &|_| {
            panic!("expired retry must never send")
        })
        .unwrap();
    assert_eq!(e1.state, EffectLifecycleState::Denied);
    assert_eq!(e1, e2);
    assert!(owner
        .dispatch_with_postcondition(&exp_intent, Some("post-exp-CHANGED"), now, None, &|_| {
            TransportOutcome::LostAck
        })
        .is_err());

    let denied_intent = EffectIntent {
        operation_id: "op-den-digest".into(),
        actuator_id: "unowned-valve".into(),
        ..intent
    };
    let d1 = owner
        .dispatch_with_postcondition(&denied_intent, Some("post-den"), now, None, &|_| {
            panic!("unowned must never send")
        })
        .unwrap();
    let d2 = owner
        .dispatch_with_postcondition(&denied_intent, Some("post-den"), now, None, &|_| {
            panic!("unowned retry must never send")
        })
        .unwrap();
    assert_eq!(d1.state, EffectLifecycleState::Denied);
    assert_eq!(d1, d2);
    assert!(owner
        .dispatch_with_postcondition(&denied_intent, Some("post-den-CHANGED"), now, None, &|_| {
            TransportOutcome::LostAck
        })
        .is_err());

    // A4 #1: Direct ScopedWorkspacePort writer enforces live revocation via non-optional verifier!
    let direct_key = SessionKey {
        tenant_id: "t-p5".into(),
        workspace_id: "w-direct".into(),
        principal_id: "dana".into(),
    };
    let direct_grant = state
        .issue_local_grant(
            direct_key.clone(),
            BTreeSet::from(["kb.read".into(), "kb.write".into(), "learning.write".into()]),
            false,
            60_000,
        )
        .unwrap();
    let mut direct_port = state.open_workspace_for_grant(&direct_grant).unwrap();
    let dir_hook = dir.clone();
    let dk_hook = direct_key.clone();
    *state.pre_commit_hook.lock().unwrap() = Some(Arc::new(move || {
        let mut ext_auth = AuthService::new("test-secret-p5-auth");
        ext_auth
            .load_and_merge_state(&dir_hook.join("auth_state.json"))
            .unwrap();
        ext_auth.revoke_principal(dk_hook.clone());
        ext_auth
            .save_state_to_file(&dir_hook.join("auth_state.json"))
            .unwrap();
    }));
    let direct_res = direct_port.observe_multimodal_batch(
        &hbllm_hcir_cognition::MultimodalBatch {
            event_id: "direct-revoked".into(),
            sensor: Some(hbllm_hcir_cognition::RawSensorStimulus {
                sample: hbllm_hcir_cognition::SensorSample {
                    sample_id: "ds1".into(),
                    sensor_id: "th1".into(),
                    value: Some(25.0),
                    timestamp_ms: 1000,
                    unit: "C".into(),
                    reference_frame: "lab".into(),
                    calibration_rev: 1,
                    uncertainty: 0.2,
                },
                clock_domain: "mono".into(),
            }),
            ..Default::default()
        },
        &hbllm_hcir_cognition::MultimodalLearnerConfig::default(),
    );
    *state.pre_commit_hook.lock().unwrap() = None;
    assert!(
        direct_res.is_err(),
        "direct ScopedWorkspacePort writer must deny revoked grant at commit lock"
    );

    // A4 #5: source_aliases collapses multiple client labels of one physical source to 1 source!
    let alias_key = SessionKey {
        tenant_id: "t-p5".into(),
        workspace_id: "w-alias".into(),
        principal_id: "eve".into(),
    };
    let alias_grant = state
        .issue_local_grant(
            alias_key,
            BTreeSet::from(["kb.read".into(), "kb.write".into(), "learning.write".into()]),
            false,
            60_000,
        )
        .unwrap();
    let mut alias_port = state.open_workspace_for_grant(&alias_grant).unwrap();
    let mut alias_cfg = hbllm_hcir_cognition::MultimodalLearnerConfig::default();
    alias_cfg
        .source_aliases
        .insert("th_usb_alias".into(), "phys_therm_0".into());
    alias_cfg
        .source_aliases
        .insert("th_http_alias".into(), "phys_therm_0".into());
    let oa1 = alias_port
        .observe_multimodal_batch(
            &hbllm_hcir_cognition::MultimodalBatch {
                event_id: "al-1".into(),
                sensor: Some(hbllm_hcir_cognition::RawSensorStimulus {
                    sample: hbllm_hcir_cognition::SensorSample {
                        sample_id: "as1".into(),
                        sensor_id: "th_usb_alias".into(),
                        value: Some(25.0),
                        timestamp_ms: 1000,
                        unit: "C".into(),
                        reference_frame: "lab".into(),
                        calibration_rev: 1,
                        uncertainty: 0.2,
                    },
                    clock_domain: "mono".into(),
                }),
                ..Default::default()
            },
            &alias_cfg,
        )
        .unwrap();
    let oa2 = alias_port
        .observe_multimodal_batch(
            &hbllm_hcir_cognition::MultimodalBatch {
                event_id: "al-2".into(),
                sensor: Some(hbllm_hcir_cognition::RawSensorStimulus {
                    sample: hbllm_hcir_cognition::SensorSample {
                        sample_id: "as2".into(),
                        sensor_id: "th_http_alias".into(),
                        value: Some(25.0),
                        timestamp_ms: 5000,
                        unit: "C".into(),
                        reference_frame: "lab".into(),
                        calibration_rev: 1,
                        uncertainty: 0.2,
                    },
                    clock_domain: "mono".into(),
                }),
                ..Default::default()
            },
            &alias_cfg,
        )
        .unwrap();
    assert_eq!(oa1.concept_id, oa2.concept_id);
    let snap_al = alias_port.read_view().snapshot().unwrap();
    let rec_al =
        hbllm_hcir_cognition::node_to_concept(snap_al.get_node(&oa1.concept_id).unwrap()).unwrap();
    assert_eq!(
        rec_al.independent_sources.len(),
        1,
        "aliases of one physical sensor must collapse to 1 source: {:?}",
        rec_al.independent_sources
    );

    // Duplicate observation_id rejected on any subsequent effect!
    let intent_2 = EffectIntent {
        operation_id: "op-bound-2".into(),
        ..intent_bound
    };
    owner
        .dispatch_with_postcondition(&intent_2, Some("post-open-bad"), now, None, &|_| {
            TransportOutcome::AckReported("ack".into())
        })
        .unwrap();
    assert!(owner
        .reconcile_from_trusted_observation_id("op-bound-2", "obs-v1")
        .is_err());
    // Non-matching observation derives Failed (reward_emitted == false)!
    let obs_mismatch = TrustedObservationRecord {
        observation_id: "obs-v2".into(),
        observed_postcondition_digest: "still-closed".into(),
        ..obs_ok
    };
    owner.record_trusted_observation(obs_mismatch).unwrap();
    let failed = owner
        .reconcile_from_trusted_observation_id("op-bound-2", "obs-v2")
        .unwrap();
    assert_eq!(failed.state, EffectLifecycleState::Failed);
    assert!(!failed.reward_emitted);

    let _ = std::fs::remove_dir_all(&dir);
}
