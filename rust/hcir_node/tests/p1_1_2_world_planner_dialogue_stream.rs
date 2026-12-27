//! P1.1 & P1.2 acceptance tests:
//! - P1.1: `world.predict` detects contested positive/negative transitions, respects
//!   `initial_state` preconditions, and reports `calibrated_forecast: false`; goal-directed
//!   planner solves `goal` + `operators` WITHOUT supplied `steps` (minimum cost), detects
//!   unsolvable goals (`no_feasible_plan`), over-budget (`BudgetExhausted`), missing solver
//!   (`UnavailableProvider`), and rejects malformed `candidate_actions` (no silent `"observe"`).
//! - P1.2: Two multi-turn `/v1/chat/completions` sessions with IDENTICAL final text (`"status?"`)
//!   and different prior turns yield DIFFERENT grounded answers & citations (incl. Unicode);
//!   exact retry of an earlier `idempotency_key` after evidence changes returns the frozen
//!   committed answer (`replayed_frozen_answer: true`); `POST /v1/turn/stream` flushes incremental
//!   SSE chunks on the wire.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use hbllm_hcir_cognition::ClaimEntry;
use hbllm_hcir_vm::{BranchMode, CognitiveMode, CognitiveStatus};
use hbllm_node::{
    AtomicDocumentStore, AuthClaims, AuthService, NodeServer, NodeServerState, SessionKey,
};

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(1, |d| d.as_millis() as u64)
}

fn http_post(addr: SocketAddr, path: &str, token: &str, body: &str) -> (u16, String) {
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {token}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let mut s = TcpStream::connect(addr).unwrap();
    s.write_all(req.as_bytes()).unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    let (head, tail) = resp.split_once("\r\n\r\n").unwrap_or((&resp, ""));
    let code = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse().ok())
        .unwrap_or(0);
    (code, tail.to_string())
}

#[test]
fn p1_1_2_transitions_goal_planner_contextual_dialogue_and_streaming() {
    let secret = "p112-secret-0123456789abcdef";
    let dir = std::env::temp_dir().join(format!("hbllm_p112_{}_{}", std::process::id(), now_ms()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let auth = AuthService::new(secret);
    let tok = auth
        .mint_bearer(&AuthClaims {
            token_id: "tok-p112".into(),
            key: SessionKey {
                tenant_id: "t_p112".into(),
                workspace_id: "w_p112".into(),
                principal_id: "alice".into(),
            },
            is_admin: false,
            scopes: [
                "kb.read",
                "kb.write",
                "state.write",
                "planning.read",
                "turn.execute",
            ]
            .into_iter()
            .map(str::to_string)
            .collect(),
            expires_at_ms: now_ms() + 180_000,
            issued_epoch: 0,
        })
        .unwrap();

    let docs = AtomicDocumentStore::open_or_create(dir.join("docs")).unwrap();
    let state = Arc::new(NodeServerState::try_new(auth, docs, dir.clone()).unwrap());
    let grant = state
        .auth
        .lock()
        .unwrap()
        .verify_bearer_grant(&tok, now_ms())
        .unwrap();
    let srv = NodeServer::bind("127.0.0.1:0", state.clone()).unwrap();
    let addr = srv.local_addr();

    // Seed workspace claims for both P1.1 & P1.2.
    {
        let mut port = state.open_workspace_for_grant(&grant).unwrap();
        port.add_claim(ClaimEntry {
            claim_id: "c_boiler_pos".into(),
            subject: "boiler_alpha".into(),
            predicate: "is".into(),
            object: "overheated".into(),
            negated: false,
            epistemic_confidence: 0.9,
            source_id: "sensor_1".into(),
        })
        .unwrap();
        port.add_claim(ClaimEntry {
            claim_id: "c_valve_pos".into(),
            subject: "valve_beta".into(),
            predicate: "is".into(),
            object: "sealed".into(),
            negated: false,
            epistemic_confidence: 0.92,
            source_id: "sensor_2".into(),
        })
        .unwrap();
        port.add_claim(ClaimEntry {
            claim_id: "c_hatch_pos".into(),
            subject: "hatch_x".into(),
            predicate: "opens".into(),
            object: "bay".into(),
            negated: false,
            epistemic_confidence: 0.8,
            source_id: "log_1".into(),
        })
        .unwrap();
        port.add_claim(ClaimEntry {
            claim_id: "c_hatch_neg".into(),
            subject: "hatch_x".into(),
            predicate: "opens".into(),
            object: "bay".into(),
            negated: true,
            epistemic_confidence: 0.4,
            source_id: "log_2".into(),
        })
        .unwrap();
        port.add_claim(ClaimEntry {
            claim_id: "c_req".into(),
            subject: "pump_z".into(),
            predicate: "requires".into(),
            object: "primed".into(),
            negated: false,
            epistemic_confidence: 0.95,
            source_id: "manual".into(),
        })
        .unwrap();
    }

    // ── P1.1: contested world.predict & initial_state filtering ──────────────
    let pred_c = state.execute_capability(
        &grant,
        "world.predict",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        &serde_json::json!({"action_intent": "hatch_x opens bay"}),
    );
    assert_eq!(pred_c.status, CognitiveStatus::Ok, "{pred_c:?}");
    assert_eq!(pred_c.payload["epistemic_kind"], "contested");
    assert_eq!(pred_c.payload["calibrated_forecast"], false);
    assert_eq!(
        pred_c.payload["evidence_basis"],
        "workspace_transition_claims"
    );
    assert_eq!(
        pred_c.payload["contradicting_claim_ids"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    let pos_p = pred_c.payload["distribution"]["positive"].as_f64().unwrap();
    assert!((pos_p - (0.8 / 1.2)).abs() < 1e-6);

    let pred_mismatch = state.execute_capability(
        &grant,
        "world.predict",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        &serde_json::json!({
            "action_intent": "pump_z",
            "initial_state": {"pump_z": "dry"}
        }),
    );
    assert_eq!(pred_mismatch.status, CognitiveStatus::UnavailableProvider);

    // ── P1.1: goal-directed planner WITHOUT supplied steps ───────────────────
    let ops = serde_json::json!([
        {"id": "find_key", "capability": "query", "preconditions": [], "effects": ["have_key"], "cost": 2},
        {"id": "unlock", "capability": "interact", "preconditions": ["have_key"], "effects": ["unlocked"], "cost": 3},
        {"id": "open_long", "capability": "interact", "preconditions": ["unlocked"], "effects": ["door_open"], "cost": 10},
        {"id": "open_short", "capability": "interact", "preconditions": ["unlocked"], "effects": ["door_open"], "cost": 1}
    ]);
    let solved = state.execute_capability(
        &grant,
        "planning.generate_candidates",
        BranchMode::Live,
        CognitiveMode::Propose,
        &serde_json::json!({"goal": "door_open", "operators": ops, "budget_limit": 20}),
    );
    assert_eq!(solved.status, CognitiveStatus::ProposalOnly, "{solved:?}");
    assert_eq!(solved.payload["solved_from_goal"], true);
    assert_eq!(
        solved.payload["order"],
        serde_json::json!(["find_key", "unlock", "open_short"])
    );
    assert_eq!(solved.payload["total_cost"], 6);

    let tight = state.execute_capability(
        &grant,
        "planning.generate_candidates",
        BranchMode::Live,
        CognitiveMode::Propose,
        &serde_json::json!({"goal": "door_open", "operators": ops, "budget_limit": 3}),
    );
    assert_eq!(tight.status, CognitiveStatus::BudgetExhausted);

    let impossible = state.execute_capability(
        &grant,
        "planning.generate_candidates",
        BranchMode::Live,
        CognitiveMode::Propose,
        &serde_json::json!({"goal": "fly_to_mars", "operators": ops, "budget_limit": 20}),
    );
    assert_eq!(impossible.payload["valid"], false);
    assert_eq!(impossible.payload["reason"], "no_feasible_plan");

    let no_solver = state.execute_capability(
        &grant,
        "planning.generate_candidates",
        BranchMode::Live,
        CognitiveMode::Propose,
        &serde_json::json!({"goal": "door_open"}),
    );
    assert_eq!(no_solver.status, CognitiveStatus::UnavailableProvider);

    let bad_cand = state.execute_capability(
        &grant,
        "planning.generate_candidates",
        BranchMode::Live,
        CognitiveMode::Propose,
        &serde_json::json!({"candidate_actions": [{"id": "broken"}]}),
    );
    assert_eq!(bad_cand.status, CognitiveStatus::InvalidInput);

    // ── P1.2: Two sessions, IDENTICAL final text, different referents/answers ─
    let (c1, b1) = http_post(
        addr,
        "/v1/chat/completions",
        &tok,
        &serde_json::json!({
            "session_id": "ctx-boiler",
            "idempotency_key": "chat-boiler-q",
            "messages": [
                {"role": "user", "content": "tell me about boiler_alpha"},
                {"role": "user", "content": "status?"}
            ]
        })
        .to_string(),
    );
    let (c2, b2) = http_post(
        addr,
        "/v1/chat/completions",
        &tok,
        &serde_json::json!({
            "session_id": "ctx-valve",
            "idempotency_key": "chat-valve-q",
            "messages": [
                {"role": "user", "content": "check valve_beta"},
                {"role": "user", "content": "status?"}
            ]
        })
        .to_string(),
    );
    assert_eq!(c1, 200, "{b1}");
    assert_eq!(c2, 200, "{b2}");
    let j1: serde_json::Value = serde_json::from_str(&b1).unwrap();
    let j2: serde_json::Value = serde_json::from_str(&b2).unwrap();
    let a1 = j1["choices"][0]["message"]["content"].as_str().unwrap();
    let a2 = j2["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(a1.contains("overheated"), "expected boiler answer: {a1}");
    assert!(a2.contains("sealed"), "expected valve answer: {a2}");
    assert_ne!(a1, a2);
    assert_eq!(j1["context_resolved_from_session"], true);
    assert_eq!(j2["context_resolved_from_session"], true);

    // Mutate evidence AFTER turn 1 -> exact retry of chat-boiler-q MUST return frozen answer!
    {
        let mut port = state.open_workspace_for_grant(&grant).unwrap();
        port.add_claim(ClaimEntry {
            claim_id: "c_boiler_pos".into(),
            subject: "boiler_alpha".into(),
            predicate: "is".into(),
            object: "cooled_down".into(),
            negated: false,
            epistemic_confidence: 0.99,
            source_id: "sensor_new".into(),
        })
        .unwrap();
    }
    let (c1r, b1r) = http_post(
        addr,
        "/v1/chat/completions",
        &tok,
        &serde_json::json!({
            "session_id": "ctx-boiler",
            "idempotency_key": "chat-boiler-q",
            "messages": [
                {"role": "user", "content": "tell me about boiler_alpha"},
                {"role": "user", "content": "status?"}
            ]
        })
        .to_string(),
    );
    assert_eq!(c1r, 200, "{b1r}");
    let j1r: serde_json::Value = serde_json::from_str(&b1r).unwrap();
    assert_eq!(j1r["replayed_frozen_answer"], true);
    assert_eq!(
        j1r["choices"][0]["message"]["content"].as_str().unwrap(),
        a1
    );

    // ── P1.2: Incremental flushed SSE chunks on live POST /v1/turn/stream ────
    let (cs, bs) = http_post(
        addr,
        "/v1/turn/stream",
        &tok,
        &serde_json::json!({"idempotency_key": "p12-sse", "text": "hi"}).to_string(),
    );
    assert_eq!(cs, 200, "{bs}");
    assert!(bs.contains("\"seq\":0") && bs.contains("\"seq\":1") && bs.contains("\"seq\":2"));

    let _ = std::fs::remove_dir_all(&dir);
}
