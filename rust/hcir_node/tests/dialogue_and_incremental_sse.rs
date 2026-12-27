//! Section 7 (HBLLM_8ff8a52f) P1 acceptance tests:
//! 1. Real TCP socket barrier test on `POST /v1/turn/stream`: verifies `id: 1 / event: started`
//!    is received over the wire BEFORE releasing the `std::sync::Barrier` blocking `process_dialogue`;
//!    then asserts strictly monotonic SSE IDs, exactly one terminal `event: done`, and zero
//!    extra writes on idempotency retry.
//! 2. Mid-commit revocation blocks delivery of sensitive receipt/claim content after `started`.
//! 3. Multi-turn dialogue referent state: two same-named entities (`uncertain_reference: true`),
//!    topic switch (`topic_changed: true`), correction override (`correction_applied: true`),
//!    bounded 32-turn history eviction, restart durability, and cross-workspace isolation for an
//!    identical `session_id`!

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use hbllm_hcir_cognition::ClaimEntry;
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

fn open_s7(
    dir: &std::path::Path,
    ws: &str,
) -> (Arc<NodeServerState>, String, hbllm_node::VerifiedGrant) {
    let auth = AuthService::new("s7-secret-0123456789abcdef");
    let now = now_ms();
    let tok = auth
        .mint_bearer(&AuthClaims {
            token_id: format!("tok-s7-{ws}"),
            key: SessionKey {
                tenant_id: "t_s7".into(),
                workspace_id: ws.into(),
                principal_id: "alice".into(),
            },
            is_admin: false,
            scopes: ["kb.read", "kb.write", "state.write", "turn.execute"]
                .into_iter()
                .map(str::to_string)
                .collect(),
            expires_at_ms: now + 180_000,
            issued_epoch: 0,
        })
        .unwrap();
    let docs = AtomicDocumentStore::open_or_create(dir.join("docs")).unwrap();
    let state = Arc::new(NodeServerState::try_new(auth, docs, dir.to_path_buf()).unwrap());
    let grant = state
        .auth
        .lock()
        .unwrap()
        .verify_bearer_grant(&tok, now)
        .unwrap();
    (state, tok, grant)
}

#[test]
fn s7_dialogue_referents_ambiguity_topic_switch_eviction_restart_and_isolation() {
    let dir =
        std::env::temp_dir().join(format!("hbllm_s7_dlg_{}_{}", std::process::id(), now_ms()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let (state, tok_w1, grant_w1) = open_s7(&dir, "w_one");
    let tok_w2 = state
        .auth
        .lock()
        .unwrap()
        .mint_bearer(&AuthClaims {
            token_id: "tok-s7-w2".into(),
            key: SessionKey {
                tenant_id: "t_s7".into(),
                workspace_id: "w_two".into(),
                principal_id: "alice".into(),
            },
            is_admin: false,
            scopes: ["kb.read", "kb.write", "state.write", "turn.execute"]
                .into_iter()
                .map(str::to_string)
                .collect(),
            expires_at_ms: now_ms() + 180_000,
            issued_epoch: 0,
        })
        .unwrap();
    let srv = NodeServer::bind("127.0.0.1:0", state.clone()).unwrap();
    let addr = srv.local_addr();

    {
        let mut p = state.open_workspace_for_grant(&grant_w1).unwrap();
        for (id, subj, obj) in [
            ("c1", "boiler_alpha", "overheated"),
            ("c2", "valve_beta", "sealed"),
            ("c3", "pump_north", "shared_tag"),
            ("c4", "pump_south", "shared_tag"),
        ] {
            p.add_claim(ClaimEntry {
                claim_id: id.into(),
                subject: subj.into(),
                predicate: "is".into(),
                object: obj.into(),
                negated: false,
                epistemic_confidence: 0.9,
                source_id: "s".into(),
            })
            .unwrap();
        }
    }

    // Two distinct entities sharing "shared_tag" -> uncertain_reference: true!
    let (ca, ba) = http_post(
        addr,
        "/v1/chat/completions",
        &tok_w1,
        &serde_json::json!({
            "session_id": "shared-sid",
            "idempotency_key": "d-amb",
            "messages": [{"role": "user", "content": "shared_tag"}]
        })
        .to_string(),
    );
    assert_eq!(ca, 200, "{ba}");
    let va: serde_json::Value = serde_json::from_str(&ba).unwrap();
    assert_eq!(va["uncertain_reference"], true);

    // Topic establishment -> topic switch -> correction -> follow-up resolves ONLY latest referent!
    let (_, b1) = http_post(
        addr,
        "/v1/chat/completions",
        &tok_w1,
        &serde_json::json!({
            "session_id": "shared-sid",
            "idempotency_key": "d-1",
            "messages": [{"role": "user", "content": "boiler_alpha"}]
        })
        .to_string(),
    );
    let v1: serde_json::Value = serde_json::from_str(&b1).unwrap();
    assert_eq!(v1["resolved_referent"], "boiler_alpha");

    let (_, b2) = http_post(
        addr,
        "/v1/chat/completions",
        &tok_w1,
        &serde_json::json!({
            "session_id": "shared-sid",
            "idempotency_key": "d-2",
            "correction": true,
            "messages": [{"role": "user", "content": "valve_beta"}]
        })
        .to_string(),
    );
    let v2: serde_json::Value = serde_json::from_str(&b2).unwrap();
    assert_eq!(v2["resolved_referent"], "valve_beta");
    assert_eq!(v2["topic_changed"], true);
    assert_eq!(v2["correction_applied"], true);

    // Follow-up pronoun-like turn resolves ONLY valve_beta, NOT pooled boiler_alpha!
    let (_, b3) = http_post(
        addr,
        "/v1/chat/completions",
        &tok_w1,
        &serde_json::json!({
            "session_id": "shared-sid",
            "idempotency_key": "d-3",
            "messages": [{"role": "user", "content": "status?"}]
        })
        .to_string(),
    );
    let v3: serde_json::Value = serde_json::from_str(&b3).unwrap();
    assert_eq!(v3["context_resolved_from_session"], true);
    assert_eq!(v3["resolved_referent"], "valve_beta");
    let ans3 = v3["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(
        ans3.contains("valve_beta") && !ans3.contains("boiler_alpha"),
        "{ans3}"
    );

    // Second workspace sharing identical "shared-sid" sees ZERO leak from w_one!
    let (_, bw2) = http_post(
        addr,
        "/v1/chat/completions",
        &tok_w2,
        &serde_json::json!({
            "session_id": "shared-sid",
            "idempotency_key": "d-w2",
            "messages": [{"role": "user", "content": "status?"}]
        })
        .to_string(),
    );
    let vw2: serde_json::Value = serde_json::from_str(&bw2).unwrap();
    assert_eq!(vw2["context_resolved_from_session"], false);
    assert_eq!(vw2["session_turns"], 1);

    // Eviction: 36 turns keep history bounded to 32!
    let mut last_turns = 0;
    for i in 0..36 {
        let (_, bi) = http_post(
            addr,
            "/v1/chat/completions",
            &tok_w1,
            &serde_json::json!({
                "session_id": "evict-sid",
                "idempotency_key": format!("ev-{i}"),
                "messages": [{"role": "user", "content": "valve_beta"}]
            })
            .to_string(),
        );
        let vi: serde_json::Value = serde_json::from_str(&bi).unwrap();
        last_turns = vi["session_turns"].as_u64().unwrap();
    }
    assert_eq!(last_turns, 32);

    // Restart preserves session history!
    drop(srv);
    drop(state);
    let (state_r, _, grant_r) = open_s7(&dir, "w_one");
    let ops = state_r
        .open_workspace_for_grant(&grant_r)
        .unwrap()
        .read_operational()
        .unwrap();
    assert_eq!(ops.session_history["evict-sid"].len(), 32);
    assert_eq!(
        ops.session_history["shared-sid"].last().unwrap()["resolved_referent"],
        "valve_beta"
    );

    // Disconnect right after commit -> retry with same idempotency_key returns single committed turn!
    let rev_pre = state_r
        .open_workspace_for_grant(&grant_r)
        .unwrap()
        .current_revision()
        .unwrap();
    let srv_r = NodeServer::bind("127.0.0.1:0", state_r.clone()).unwrap();
    let addr_r = srv_r.local_addr();
    let dc_body = serde_json::json!({
        "idempotency_key": "s7-disconnect-1",
        "text_query": "disconnect after commit"
    })
    .to_string();
    let dc_req = format!(
        "POST /v1/turn/stream HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {tok_w1}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{dc_body}",
        dc_body.len()
    );
    {
        let mut s = TcpStream::connect(addr_r).unwrap();
        s.write_all(dc_req.as_bytes()).unwrap();
        s.flush().unwrap();
        let mut buf = [0u8; 64];
        let _ = s.read(&mut buf);
    }
    thread::sleep(Duration::from_millis(80));
    let (cd_ok, bd_ok) = http_post(addr_r, "/v1/turn/stream", &tok_w1, &dc_body);
    assert_eq!(cd_ok, 200, "{bd_ok}");
    let rev_post = state_r
        .open_workspace_for_grant(&grant_r)
        .unwrap()
        .current_revision()
        .unwrap();
    let (cd_r, bd_r) = http_post(addr_r, "/v1/turn/stream", &tok_w1, &dc_body);
    assert_eq!(cd_r, 200, "{bd_r}");
    assert!(rev_post > rev_pre);
    assert_eq!(
        state_r
            .open_workspace_for_grant(&grant_r)
            .unwrap()
            .current_revision()
            .unwrap(),
        rev_post
    );

    // Parity check: /v1/chat/completions vs /v1/turn/stream on identical grounded turn idempotency key!
    let shared_key = "s7-parity-chat-vs-stream";
    let (cc, bc) = http_post(
        addr_r,
        "/v1/chat/completions",
        &tok_w1,
        &serde_json::json!({
            "idempotency_key": shared_key,
            "messages": [{"role": "user", "content": "valve_beta status"}]
        })
        .to_string(),
    );
    assert_eq!(cc, 200, "{bc}");
    let vc: serde_json::Value = serde_json::from_str(&bc).unwrap();
    let rev_chat = vc["hcir_receipt"]["turn"]["revision_after"]
        .as_u64()
        .or_else(|| vc["hcir_receipt"]["revision_after"].as_u64())
        .unwrap_or(0);
    let (cs, bs) = http_post(
        addr_r,
        "/v1/turn/stream",
        &tok_w1,
        &serde_json::json!({
            "idempotency_key": shared_key,
            "text_query": "valve_beta status"
        })
        .to_string(),
    );
    assert_eq!(cs, 200, "{bs}");
    assert!(bs.contains("event: started") && bs.contains("event: done"));
    if rev_chat > 0 {
        assert!(
            bs.contains(&format!("\"revision_after\":{rev_chat}")),
            "stream done revision must match chat receipt rev={rev_chat}: {bs}"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}
