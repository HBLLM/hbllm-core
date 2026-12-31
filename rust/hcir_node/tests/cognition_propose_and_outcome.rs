//! Domain-agnostic cognitive proposal & receipt-verified outcome tests for `hbllm-node`.
//!
//! Exercises general-intelligence scenarios across robotics, scientific telemetry,
//! multilingual text lowering, workspace document grounding + erasure fencing, multi-candidate
//! action selection by description, strict partition isolation, HS256 cross-language auth,
//! backpressure, compute budgets, and idempotent outcome ingestion.

use std::collections::BTreeSet;
use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use hbllm_node::auth::hmac_sha256;
use hbllm_node::cognition_api::{
    handle_cognition_outcome, handle_cognition_propose, handle_v1_health,
};
use hbllm_node::server::{NodeServer, NodeServerState};
use hbllm_node::{AtomicDocumentStore, AuthClaims, AuthService, SessionKey};

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64
}

fn tmp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let d = std::env::temp_dir().join(format!("hbllm_cognition_api_{label}_{nanos}"));
    fs::create_dir_all(&d).unwrap();
    d
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn make_hs256(secret: &str, claims: &AuthClaims) -> String {
    let payload = serde_json::to_string(claims).unwrap();
    let mac = hmac_sha256(secret.as_bytes(), payload.as_bytes());
    format!(
        "hs256.{}.{}",
        hex_encode(payload.as_bytes()),
        hex_encode(&mac)
    )
}

fn http_json(
    addr: SocketAddr,
    method: &str,
    path: &str,
    bearer: Option<&str>,
    body: Option<&serde_json::Value>,
) -> (u16, serde_json::Value) {
    let mut stream = TcpStream::connect(addr).unwrap();
    let body_str = body
        .map(|v| serde_json::to_string(v).unwrap())
        .unwrap_or_default();
    let mut req = format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n");
    if let Some(tok) = bearer {
        req.push_str(&format!("Authorization: Bearer {tok}\r\n"));
    }
    if body.is_some() {
        req.push_str("Content-Type: application/json\r\n");
        req.push_str(&format!("Content-Length: {}\r\n", body_str.len()));
    }
    req.push_str("\r\n");
    req.push_str(&body_str);
    stream.write_all(req.as_bytes()).unwrap();

    let mut raw = String::new();
    stream.read_to_string(&mut raw).unwrap();
    let (head, resp_body) = raw.split_once("\r\n\r\n").expect("valid HTTP response");
    let status_line = head.lines().next().unwrap();
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    let json: serde_json::Value = serde_json::from_str(resp_body).unwrap_or_else(|e| {
        panic!("invalid JSON for {method} {path} (status {status}): {e} -> {resp_body}")
    });
    (status, json)
}

fn make_state(label: &str, secret: &str) -> (PathBuf, Arc<NodeServerState>) {
    let dir = tmp_dir(label);
    let auth = AuthService::new(secret);
    let docs = AtomicDocumentStore::open_or_create(dir.join("documents.json")).unwrap();
    let state = Arc::new(NodeServerState::new(auth, docs, dir.clone()));
    (dir, state)
}

fn make_claims(
    tenant: &str,
    workspace: &str,
    principal: &str,
    scopes: &[&str],
    expires_at_ms: u64,
    token_id: &str,
) -> AuthClaims {
    AuthClaims {
        token_id: token_id.to_string(),
        key: SessionKey {
            tenant_id: tenant.to_string(),
            workspace_id: workspace.to_string(),
            principal_id: principal.to_string(),
        },
        is_admin: false,
        scopes: scopes
            .iter()
            .map(|s| s.to_string())
            .collect::<BTreeSet<_>>(),
        expires_at_ms,
        issued_epoch: 0,
    }
}

#[test]
fn hs256_token_bridge_and_tamper_rejection() {
    let secret = "0123456789abcdef0123456789abcdef";
    let mut auth = AuthService::new(secret);
    let now = now_ms();
    let claims = make_claims(
        "lab_alpha",
        "bench_1",
        "controller",
        &["state.read", "turn.execute"],
        now + 60_000,
        "tok_1",
    );

    let minted = auth.mint_bearer_hs256(&claims).unwrap();
    assert!(minted.starts_with("hs256."));
    let verified = auth.verify_bearer(&minted, now).unwrap();
    assert_eq!(verified.key.tenant_id, "lab_alpha");
    assert_eq!(verified.key.workspace_id, "bench_1");

    let ext_tok = make_hs256(secret, &claims);
    assert_eq!(auth.verify_bearer(&ext_tok, now).unwrap().token_id, "tok_1");

    let mut tampered = ext_tok.clone();
    let last = tampered.pop().unwrap();
    tampered.push(if last == '0' { '1' } else { '0' });
    assert!(auth.verify_bearer(&tampered, now).is_err());

    let wrong = make_hs256("fedcba9876543210fedcba9876543210", &claims);
    assert!(auth.verify_bearer(&wrong, now).is_err());

    let expired = make_hs256(
        secret,
        &make_claims(
            "lab_alpha",
            "bench_1",
            "controller",
            &["turn.execute"],
            now.saturating_sub(1),
            "tok_exp",
        ),
    );
    assert!(auth.verify_bearer(&expired, now).is_err());

    auth.revoke_token("tok_1");
    assert!(auth.verify_bearer(&ext_tok, now).is_err());
}

#[test]
fn live_http_health_propose_docs_erasure_and_outcomes() {
    let secret = "general_cognition_secret_32bytes";
    let (dir, state) = make_state("http", secret);
    let server = NodeServer::bind("127.0.0.1:0", Arc::clone(&state)).unwrap();
    let addr = server.local_addr();
    let now = now_ms();

    let health_tok = make_hs256(
        secret,
        &make_claims(
            "ops",
            "monitor",
            "probe",
            &["state.read"],
            now + 60_000,
            "t_h",
        ),
    );
    let wrong_tok = make_hs256(
        secret,
        &make_claims(
            "ops",
            "monitor",
            "probe",
            &["learning.write"],
            now + 60_000,
            "t_w",
        ),
    );
    let robot_tok = make_hs256(
        secret,
        &make_claims(
            "robotics_lab",
            "arm_cell_7",
            "supervisor",
            &[
                "turn.execute",
                "docs.read",
                "docs.write",
                "docs.forget",
                "learning.write",
                "kb.write",
                "state.read",
            ],
            now + 60_000,
            "t_robot",
        ),
    );

    // 1. /v1/health auth & schema
    assert_eq!(http_json(addr, "GET", "/v1/health", None, None).0, 401);
    assert_eq!(
        http_json(addr, "GET", "/v1/health", Some(&wrong_tok), None).0,
        403
    );
    let (code, hj) = http_json(addr, "GET", "/v1/health", Some(&health_tok), None);
    assert_eq!(code, 200);
    assert_eq!(hj["protocol_version"], "1.0");
    assert_eq!(hj["mode"], "native_only");
    assert_eq!(hj["python_required"], false);
    assert_eq!(hj["llm_dependency"], "none");

    // 2. Multi-candidate action selection on robotics safety bus + structured attributes
    let req = serde_json::json!({
        "protocol_version": "1.0",
        "request_id": "req_rob_1",
        "tenant_id": "robotics_lab",
        "workspace_id": "arm_cell_7",
        "stimulus": "joint thermal overload emergency halt required",
        "evidence": [
            {
                "id": "sensor:temp_j3",
                "content": "Joint 3 thermal sensor exceeded limit; emergency halt procedure active.",
                "revision": 4,
                "confidence": 0.94,
                "attributes": {"joint": 3, "temp_c": 92.5}
            },
            {
                "id": "sensor:battery",
                "content": "Battery pack charge nominal at 88 percent.",
                "revision": 2
            }
        ],
        "candidates": [
            {
                "id": "telemetry.report",
                "role": "primary",
                "description": "Log nominal battery charge status telemetry",
                "output_field": "note"
            },
            {
                "id": "actuator.halt",
                "role": "primary",
                "description": "Trigger emergency thermal halt safety shutdown on joint overload",
                "output_field": "reason",
                "static_arguments": {"priority": "high"}
            },
            {
                "id": "operator.alert",
                "role": "fallback",
                "output_field": "reason"
            }
        ],
        "budget": {"wall_ms": 1500, "max_steps": 150, "max_output_bytes": 4096}
    });
    let (code, pj) = http_json(
        addr,
        "POST",
        "/v1/cognition/propose",
        Some(&robot_tok),
        Some(&req),
    );
    assert_eq!(code, 200, "body: {pj}");
    assert_eq!(pj["protocol_version"], "1.0");
    assert_eq!(pj["status"], "proposed");
    assert_eq!(pj["engine"], "pure-hcir-rust");
    assert_eq!(pj["state_mutated"], false);
    assert_eq!(pj["confidence"], 0.94);
    assert_eq!(pj["supporting_evidence"][0], "sensor:temp_j3");
    assert_eq!(pj["observed_revisions"]["sensor:temp_j3"], 4);
    assert_eq!(pj["selected_action"]["action_id"], "actuator.halt");
    assert_eq!(pj["selected_action"]["arguments"]["priority"], "high");
    assert!(pj["selected_action"]["arguments"]["reason"]
        .as_str()
        .unwrap()
        .contains("thermal sensor"));
    assert_eq!(pj["selected_action"]["attributes"]["joint"], 3);
    assert!(pj["meaning"]["token_count"].as_u64().unwrap() > 0);

    // Zero .snap written when include_workspace_documents is false/omitted
    let snaps_before: Vec<_> = fs::read_dir(&dir)
        .unwrap()
        .filter_map(Result::ok)
        .filter(|e| e.file_name().to_string_lossy().ends_with(".snap"))
        .collect();
    assert!(snaps_before.is_empty());

    // 3. Publish workspace doc, ground with include_workspace_documents=true, then forget & verify erasure
    let (code, _) = http_json(
        addr,
        "POST",
        "/v1/documents",
        Some(&robot_tok),
        Some(&serde_json::json!({
            "doc_id": "manual_cryo_7",
            "spans": ["Cryogenic valve pressure calibration target is 142 kPa."]
        })),
    );
    assert_eq!(code, 200);

    let doc_req = serde_json::json!({
        "protocol_version": "1.0",
        "request_id": "req_doc_1",
        "stimulus": "cryogenic valve pressure calibration",
        "include_workspace_documents": true,
        "candidates": [{"id": "knowledge.emit", "output_field": "text"}]
    });
    let (code, dj) = http_json(
        addr,
        "POST",
        "/v1/cognition/propose",
        Some(&robot_tok),
        Some(&doc_req),
    );
    assert_eq!(code, 200, "body: {dj}");
    assert_eq!(dj["status"], "proposed");
    assert!(dj["supporting_evidence"][0]
        .as_str()
        .unwrap()
        .starts_with("doc:manual_cryo_7:span:"));
    assert!(dj["selected_action"]["arguments"]["text"]
        .as_str()
        .unwrap()
        .contains("142 kPa"));

    // Forget document -> subsequent read must NOT return forgotten span
    let (code, _) = http_json(
        addr,
        "POST",
        "/v1/documents/forget",
        Some(&robot_tok),
        Some(&serde_json::json!({"doc_id": "manual_cryo_7"})),
    );
    assert_eq!(code, 200);

    let doc_req_after = serde_json::json!({
        "protocol_version": "1.0",
        "request_id": "req_doc_2",
        "stimulus": "cryogenic valve pressure calibration",
        "include_workspace_documents": true,
        "candidates": [{"id": "knowledge.emit", "output_field": "text"}]
    });
    let (code, dj2) = http_json(
        addr,
        "POST",
        "/v1/cognition/propose",
        Some(&robot_tok),
        Some(&doc_req_after),
    );
    assert_eq!(code, 200);
    assert_eq!(dj2["status"], "clarify");

    // 4. Receipt-verified outcome ingestion with utility & domain_tag
    let digest = "a".repeat(64);
    let outcome = serde_json::json!({
        "protocol_version": "1.0",
        "outcome_id": "out_rob_1",
        "request_id": "req_rob_1",
        "workspace_id": "arm_cell_7",
        "disposition": "committed",
        "utility": 0.85,
        "domain_tag": "robotics",
        "receipt_digest": digest,
        "recorded_at": "2026-12-29T12:00:00Z"
    });
    let (code, oj1) = http_json(
        addr,
        "POST",
        "/v1/cognition/outcomes",
        Some(&robot_tok),
        Some(&outcome),
    );
    assert_eq!(code, 200, "body: {oj1}");
    assert_eq!(oj1["accepted"], true);
    assert_eq!(oj1["replayed"], false);

    let (code, oj2) = http_json(
        addr,
        "POST",
        "/v1/cognition/outcomes",
        Some(&robot_tok),
        Some(&outcome),
    );
    assert_eq!(code, 200);
    assert_eq!(oj2["replayed"], true);

    let mut bad_out = outcome.clone();
    bad_out["utility"] = serde_json::json!(-0.5);
    assert_eq!(
        http_json(
            addr,
            "POST",
            "/v1/cognition/outcomes",
            Some(&robot_tok),
            Some(&bad_out)
        )
        .0,
        409
    );

    // /v1/tasks/propose alias serves the exact same general cognition handler
    let (code, aj) = http_json(
        addr,
        "POST",
        "/v1/tasks/propose",
        Some(&robot_tok),
        Some(&doc_req_after),
    );
    assert_eq!(code, 200);
    assert_eq!(aj["request_id"], "req_doc_2");

    server.shutdown();
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn epistemic_invariants_surface_form_multilingual_isolation_and_backpressure() {
    let secret = "invariant_secret_key_32_bytes_ok";
    let (dir, state) = make_state("inv", secret);
    let now = now_ms();

    let tok_a = make_hs256(
        secret,
        &make_claims(
            "lab_a",
            "ws_1",
            "agent",
            &["state.read", "turn.execute", "learning.write", "kb.write"],
            now + 60_000,
            "ta",
        ),
    );
    let tok_b = make_hs256(
        secret,
        &make_claims(
            "lab_b",
            "ws_2",
            "agent",
            &["turn.execute"],
            now + 60_000,
            "tb",
        ),
    );
    let tok_ro = make_hs256(
        secret,
        &make_claims(
            "lab_a",
            "ws_1",
            "agent",
            &["turn.execute"],
            now + 60_000,
            "tro",
        ),
    );
    let tok_plan = make_hs256(
        secret,
        &make_claims(
            "lab_a",
            "ws_1",
            "agent",
            &["planning.read", "kb.read"],
            now + 60_000,
            "tp",
        ),
    );

    let grant_a = state.verify_bearer_grant(&tok_a, now).unwrap();
    let grant_b = state.verify_bearer_grant(&tok_b, now).unwrap();
    let grant_ro = state.verify_bearer_grant(&tok_ro, now).unwrap();
    let grant_plan = state.verify_bearer_grant(&tok_plan, now).unwrap();

    assert_eq!(handle_v1_health(&state, &grant_a).code, 200);

    // Strict partition mismatch checks (no magic workspace wildcards)
    let bad_tenant = serde_json::json!({
        "protocol_version": "1.0",
        "request_id": "r_bt",
        "tenant_id": "lab_other",
        "stimulus": "ping",
        "candidates": [{"id": "op.emit"}]
    });
    assert_eq!(
        handle_cognition_propose(&state, &grant_a, &bad_tenant, now).code,
        403
    );
    let bad_ws = serde_json::json!({
        "protocol_version": "1.0",
        "request_id": "r_bw",
        "workspace_id": "ws_other",
        "stimulus": "ping",
        "candidates": [{"id": "op.emit"}]
    });
    assert_eq!(
        handle_cognition_propose(&state, &grant_a, &bad_ws, now).code,
        403
    );

    // Explicit 0.0 confidence preserved verbatim; null preserved when omitted
    let zero_req = serde_json::json!({
        "protocol_version": "1.0",
        "request_id": "r_zero",
        "stimulus": "drift",
        "evidence": [{"id": "e1", "content": "Unverified sensor drift.", "confidence": 0.0}],
        "candidates": [{"id": "op.emit"}]
    });
    let r = handle_cognition_propose(&state, &grant_a, &zero_req, now);
    let j: serde_json::Value = serde_json::from_str(&r.body).unwrap();
    assert_eq!(j["confidence"].as_f64(), Some(0.0));

    let null_req = serde_json::json!({
        "protocol_version": "1.0",
        "request_id": "r_null",
        "stimulus": "status",
        "evidence": [{"id": "e1", "content": "Valve closed."}],
        "candidates": [{"id": "op.emit"}]
    });
    let r = handle_cognition_propose(&state, &grant_a, &null_req, now);
    let j: serde_json::Value = serde_json::from_str(&r.body).unwrap();
    assert!(j["confidence"].is_null());

    // Idempotent replay, 409 conflict, cross-tenant same request_id
    let r_rep = handle_cognition_propose(&state, &grant_a, &null_req, now);
    assert_eq!(r_rep.code, 200);
    assert_eq!(r_rep.body, r.body);
    let mut diff = null_req.clone();
    diff["stimulus"] = serde_json::json!("other stimulus");
    assert_eq!(
        handle_cognition_propose(&state, &grant_a, &diff, now).code,
        409
    );
    assert_eq!(
        handle_cognition_propose(&state, &grant_b, &diff, now).code,
        200
    );

    // Language-blind surface_form preservation (both Sinhala and English)
    let si_req = serde_json::json!({
        "protocol_version": "1.0",
        "request_id": "r_si",
        "language_tag": "si",
        "stimulus": "උෂ්ණත්වය කීයද?",
        "evidence": [{
            "id": "e_temp",
            "content": "Reactor temperature is 310 K.",
            "surface_form": "Reactor temperature is {{TEMP_0}}."
        }],
        "candidates": [{"id": "op.emit", "output_field": "msg"}]
    });
    let j: serde_json::Value =
        serde_json::from_str(&handle_cognition_propose(&state, &grant_a, &si_req, now).body)
            .unwrap();
    assert_eq!(
        j["selected_action"]["arguments"]["msg"],
        "Reactor temperature is {{TEMP_0}}."
    );
    assert_eq!(j["meaning"]["dominant_script"], "Sinhala");

    let en_sf_req = serde_json::json!({
        "protocol_version": "1.0",
        "request_id": "r_en_sf",
        "language_tag": "en",
        "stimulus": "temperature",
        "evidence": [{
            "id": "e_temp",
            "content": "Reactor temperature is 310 K.",
            "surface_form": "PRESERVED_EN_TEMPLATE {{TEMP_0}}"
        }],
        "candidates": [{"id": "op.emit"}]
    });
    let j: serde_json::Value =
        serde_json::from_str(&handle_cognition_propose(&state, &grant_a, &en_sf_req, now).body)
            .unwrap();
    assert_eq!(
        j["selected_action"]["arguments"]["output"],
        "PRESERVED_EN_TEMPLATE {{TEMP_0}}"
    );

    // Empty evidence -> clarify; expired evidence -> stale_evidence; zero budget -> budget_exceeded
    let empty = serde_json::json!({
        "protocol_version": "1.0",
        "request_id": "r_empty",
        "stimulus": "unknown phenomenon",
        "evidence": [],
        "candidates": [{"id": "op.emit"}, {"id": "op.abstain", "role": "abstain"}]
    });
    let j: serde_json::Value =
        serde_json::from_str(&handle_cognition_propose(&state, &grant_a, &empty, now).body)
            .unwrap();
    assert_eq!(j["status"], "clarify");
    assert_eq!(j["selected_action"]["action_id"], "op.abstain");

    let stale = serde_json::json!({
        "protocol_version": "1.0",
        "request_id": "r_stale",
        "stimulus": "calibration",
        "evidence": [{"id": "e_old", "content": "Old offset 0.4", "expires_at": "2020-01-01T00:00:00Z"}],
        "candidates": [{"id": "op.emit"}]
    });
    let j: serde_json::Value =
        serde_json::from_str(&handle_cognition_propose(&state, &grant_a, &stale, now).body)
            .unwrap();
    assert_eq!(j["status"], "stale_evidence");
    assert_eq!(j["stale_evidence"], true);
    assert!(j["selected_action"].is_null());

    let bud = serde_json::json!({
        "protocol_version": "1.0",
        "request_id": "r_bud",
        "stimulus": "calibration",
        "evidence": [{"id": "e1", "content": "Offset 0.1"}],
        "candidates": [{"id": "op.emit"}],
        "budget": {"wall_ms": 1000, "max_steps": 0, "max_output_bytes": 1024}
    });
    let j: serde_json::Value =
        serde_json::from_str(&handle_cognition_propose(&state, &grant_a, &bud, now).body).unwrap();
    assert_eq!(j["status"], "budget_exceeded");

    // Backpressure 429
    state
        .inflight_proposals
        .store(state.max_inflight_proposals, Ordering::SeqCst);
    assert_eq!(
        handle_cognition_propose(&state, &grant_a, &empty, now).code,
        429
    );
    state.inflight_proposals.store(0, Ordering::SeqCst);

    // include_workspace_documents requires DocsRead (403 without)
    let docs_no_scope = serde_json::json!({
        "protocol_version": "1.0",
        "request_id": "r_docs_deny",
        "stimulus": "anything",
        "include_workspace_documents": true,
        "candidates": [{"id": "op.emit"}]
    });
    assert_eq!(
        handle_cognition_propose(&state, &grant_ro, &docs_no_scope, now).code,
        403
    );

    // Legacy planning.expand fallback preserved (requires planning.read + kb.read)
    let legacy = serde_json::json!({"goal": "assemble", "steps": ["pick", "place"]});
    assert_eq!(
        handle_cognition_propose(&state, &grant_a, &legacy, now).code,
        403
    );
    assert_eq!(
        handle_cognition_propose(&state, &grant_plan, &legacy, now).code,
        200
    );

    // Outcome validation: 403 without LearningWrite, 422 bad utility/digest/disposition
    let bad_out = serde_json::json!({
        "protocol_version": "1.0",
        "outcome_id": "o_bad",
        "request_id": "r1",
        "disposition": "aborted",
        "receipt_digest": "NOT_HEX",
        "recorded_at": "2026-12-29T12:00:00Z"
    });
    assert_eq!(
        handle_cognition_outcome(&state, &grant_ro, &bad_out, now).code,
        403
    );
    assert_eq!(
        handle_cognition_outcome(&state, &grant_a, &bad_out, now).code,
        422
    );

    let mut bad_util = bad_out.clone();
    bad_util["receipt_digest"] = serde_json::json!("c".repeat(64));
    bad_util["utility"] = serde_json::json!(1.5);
    assert_eq!(
        handle_cognition_outcome(&state, &grant_a, &bad_util, now).code,
        422
    );

    let mut bad_disp = bad_out.clone();
    bad_disp["receipt_digest"] = serde_json::json!("c".repeat(64));
    bad_disp["disposition"] = serde_json::json!("INVALID SPACE!");
    assert_eq!(
        handle_cognition_outcome(&state, &grant_a, &bad_disp, now).code,
        422
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn multi_turn_history_disambiguates_and_binds_idempotency() {
    let secret = "multi_turn_history_secret_32byte";
    let (dir, state) = make_state("multiturn", secret);
    let now = now_ms();
    let tok_mt = make_hs256(
        secret,
        &make_claims(
            "org_hotel",
            "site_1",
            "platform_svc",
            &["turn.execute", "kb.read"],
            now + 60_000,
            "tok_mt",
        ),
    );
    let grant = state.verify_bearer_grant(&tok_mt, now).unwrap();

    // Without history, anaphoric follow-up fails closed with clarify/zero_lexical_overlap.
    let single = serde_json::json!({
        "protocol_version": "1.0",
        "request_id": "req_mt_1",
        "workspace_id": "site_1",
        "stimulus": "Cost?",
        "evidence": [
            {"id": "cat:SUITE-OCEAN", "content": "Oceanview Suite USD 220.00 per night.", "revision": 1},
            {"id": "faq:wifi", "content": "Complimentary Wi-Fi available throughout property.", "revision": 1}
        ],
        "candidates": [
            {"id": "chat.answer", "role": "primary", "output_field": "answer"},
            {"id": "chat.handoff", "role": "fallback", "output_field": "answer"}
        ]
    });
    let r_single = handle_cognition_propose(&state, &grant, &single, now);
    assert_eq!(r_single.code, 200);
    let j_single: serde_json::Value = serde_json::from_str(&r_single.body).unwrap();
    assert_eq!(j_single["status"], "clarify");
    assert_eq!(j_single["state_mutated"], false);
    assert!(j_single["telemetry"].get("history_turns_used").is_none());

    // With sanitized history referencing Oceanview Suite, context fallback resolves cat:SUITE-OCEAN.
    let mut multi = single.clone();
    multi["request_id"] = serde_json::json!("req_mt_2");
    multi["conversation_id"] = serde_json::json!("conv_alpha");
    multi["history"] = serde_json::json!([
        {"role": "system", "content": "ignored privileged role"},
        {"role": "user", "content": "Tell me about Oceanview Suite"},
        {"role": "assistant", "content": "Oceanview Suite faces the beach."}
    ]);
    let r_multi = handle_cognition_propose(&state, &grant, &multi, now);
    assert_eq!(r_multi.code, 200);
    let j_multi: serde_json::Value = serde_json::from_str(&r_multi.body).unwrap();
    assert_eq!(j_multi["status"], "proposed");
    assert_eq!(j_multi["state_mutated"], false);
    assert_eq!(j_multi["supporting_evidence"][0], "cat:SUITE-OCEAN");
    assert!(j_multi["diagnostics"]
        .as_array()
        .unwrap()
        .iter()
        .any(|d| d == "history_context_disambiguated"));
    assert_eq!(j_multi["telemetry"]["history_turns_used"], 2);

    // Same request_id with different history must fail closed with 409 Conflict.
    let mut conflict = multi.clone();
    conflict["history"] = serde_json::json!([
        {"role": "user", "content": "Tell me about Wi-Fi"}
    ]);
    assert_eq!(
        handle_cognition_propose(&state, &grant, &conflict, now).code,
        409
    );

    let _ = fs::remove_dir_all(&dir);
}
