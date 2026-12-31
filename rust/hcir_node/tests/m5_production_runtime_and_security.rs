//! M5 live loopback production runtime, HTTP protocol security, health/readiness,
//! native-manifest, tenant-isolated WebRTC signaling, and restart persistence tests.
//! Zero Python, zero mocks for transport security checks.

use std::collections::BTreeSet;
use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use hbllm_hcir_cognition::ClaimEntry;
use hbllm_node::network::{FederationNode, SignalingState, MAX_SIGNALING_SESSIONS};
use hbllm_node::{
    AtomicDocumentStore, AuthClaims, AuthService, NodeServer, NodeServerState, SessionKey,
};

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(1, |d| d.as_millis() as u64)
}

fn send_raw_http(addr: SocketAddr, raw: &str) -> (u16, String) {
    let mut s = TcpStream::connect(addr).unwrap();
    s.write_all(raw.as_bytes()).unwrap();
    let _ = s.shutdown(std::net::Shutdown::Write);
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    let (head, body) = resp.split_once("\r\n\r\n").unwrap_or((&resp, ""));
    let code = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse().ok())
        .unwrap_or(0);
    (code, body.to_string())
}

fn mint(auth: &AuthService, tid: &str, ws: &str, token_id: &str, is_admin: bool) -> String {
    auth.mint_bearer_hs256(&AuthClaims {
        token_id: token_id.into(),
        key: SessionKey {
            tenant_id: tid.into(),
            workspace_id: ws.into(),
            principal_id: "user".into(),
        },
        is_admin,
        scopes: [
            "kb.read",
            "kb.write",
            "state.read",
            "state.write",
            "turn.execute",
        ]
        .into_iter()
        .map(String::from)
        .collect::<BTreeSet<_>>(),
        expires_at_ms: now_ms() + 180_000,
        issued_epoch: 0,
    })
    .unwrap()
}

#[test]
fn m5_live_http_hardening_auth_webrtc_isolation_and_restart() {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("hbllm_m5_sec_{nanos}"));
    fs::create_dir_all(&dir).unwrap();
    let secret = "0123456789abcdef0123456789abcdef";

    let auth = AuthService::new(secret);
    let tok_a = mint(&auth, "tenant_a", "ws1", "tok_a", false);
    let tok_b = mint(&auth, "tenant_b", "ws1", "tok_b", false);
    let tok_rev = mint(&auth, "tenant_a", "ws1", "tok_rev", false);
    let grant_a = auth.verify_bearer_grant(&tok_a, now_ms()).unwrap();
    let docs = AtomicDocumentStore::open_or_create(dir.join("documents.json")).unwrap();
    let state = Arc::new(NodeServerState::try_new(auth, docs, dir.clone()).unwrap());
    state.auth.lock().unwrap().revoke_token("tok_rev");

    // Seed a claim for restart durability check.
    state
        .open_workspace_for_grant(&grant_a)
        .unwrap()
        .add_claim(ClaimEntry {
            claim_id: "m5_c1".into(),
            subject: "turbine".into(),
            predicate: "is_a".into(),
            object: "engine".into(),
            negated: false,
            epistemic_confidence: 0.95,
            source_id: "m5_test".into(),
        })
        .unwrap();

    let srv = NodeServer::bind("127.0.0.1:0", state.clone()).unwrap();
    let addr = srv.local_addr();

    // 1. Health, readiness, and native manifest endpoints.
    let (c, _) = send_raw_http(
        addr,
        "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    );
    assert_eq!(c, 200);
    let (c, b_ready) = send_raw_http(
        addr,
        "GET /ready HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    );
    assert_eq!(c, 200);
    assert!(b_ready.contains("\"ready\":true"));
    let (c, b_man) = send_raw_http(
        addr,
        "GET /v1/native-manifest HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    );
    assert_eq!(c, 200);
    assert!(!b_man.is_empty());

    // 2. Authentication, revocation, and admin authorization negative matrix.
    let (c, _) = send_raw_http(
        addr,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}",
    );
    assert_eq!(c, 401, "missing bearer must fail 401");
    let (c, _) = send_raw_http(
        addr,
        &format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {tok_rev}\r\nContent-Length: 2\r\n\r\n{{}}"
        ),
    );
    assert_eq!(c, 401, "revoked bearer must fail 401");
    let (c, _) = send_raw_http(
        addr,
        &format!(
            "GET /v1/admin/tenants HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {tok_a}\r\nConnection: close\r\n\r\n"
        ),
    );
    assert_eq!(c, 403, "non-admin must fail 403 on admin route");

    // 3. HTTP protocol smuggling, traversal, header flood, and size limits.
    let (c, _) = send_raw_http(
        addr,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: abc\r\n\r\n",
    );
    assert_eq!(c, 400, "malformed Content-Length must fail 400");
    let (c, _) = send_raw_http(
        addr,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 5\r\nContent-Length: 9\r\n\r\n",
    );
    assert_eq!(c, 400, "conflicting duplicate Content-Length must fail 400");
    let (c, _) = send_raw_http(
        addr,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
    );
    assert_eq!(c, 501, "Transfer-Encoding must fail closed with 501");
    let (c, _) = send_raw_http(
        addr,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 20000000\r\n\r\n",
    );
    assert_eq!(c, 413, "oversized Content-Length must fail 413");
    let (c, _) = send_raw_http(
        addr,
        "GET /v1/../etc/passwd HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    );
    assert_eq!(c, 400, "dot-dot traversal must fail 400");
    let (c, _) = send_raw_http(
        addr,
        "GET /v1/%2e%2e/secret HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    );
    assert_eq!(c, 400, "encoded traversal must fail 400");
    let mut flood = String::from("GET /health HTTP/1.1\r\nHost: localhost\r\n");
    for i in 0..135 {
        flood.push_str(&format!("X-Flood-{i}: v\r\n"));
    }
    flood.push_str("\r\n");
    let (c, _) = send_raw_http(addr, &flood);
    assert_eq!(c, 431, "header flood (>128) must fail 431");

    // 4. WebRTC cross-tenant signaling isolation & honest 501 external ICE/TURN.
    let offer_body = r#"{"session_id":"rtc-shared","op":"offer"}"#;
    let ans_body = r#"{"session_id":"rtc-shared","op":"answer"}"#;
    let ext_body = r#"{"session_id":"rtc-shared","op":"external"}"#;
    let (c, _) = send_raw_http(
        addr,
        &format!(
            "POST /v1/synapse/webrtc/offer HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {tok_a}\r\nContent-Length: {}\r\n\r\n{offer_body}",
            offer_body.len()
        ),
    );
    assert_eq!(c, 200);
    let (c, _) = send_raw_http(
        addr,
        &format!(
            "POST /v1/synapse/webrtc/offer HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {tok_a}\r\nContent-Length: {}\r\n\r\n{ans_body}",
            ans_body.len()
        ),
    );
    assert_eq!(c, 200);
    // Tenant B MUST start cleanly from Idle for identical "rtc-shared" (no cross-tenant collision!).
    let (c, b_rtc_b) = send_raw_http(
        addr,
        &format!(
            "POST /v1/synapse/webrtc/offer HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {tok_b}\r\nContent-Length: {}\r\n\r\n{offer_body}",
            offer_body.len()
        ),
    );
    assert_eq!(c, 200, "cross-tenant WebRTC collision: {b_rtc_b}");
    let (c, b_ext) = send_raw_http(
        addr,
        &format!(
            "POST /v1/synapse/webrtc/offer HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {tok_a}\r\nContent-Length: {}\r\n\r\n{ext_body}",
            ext_body.len()
        ),
    );
    assert_eq!(c, 501, "external ICE/TURN must fail 501: {b_ext}");
    assert!(b_ext.contains("unavailable_provider"));

    // 5. Graceful shutdown & cold restart persistence verification.
    srv.shutdown();
    drop(state);
    let auth2 = AuthService::new(secret);
    let tok_a2 = mint(&auth2, "tenant_a", "ws1", "tok_a2", false);
    let grant_a2 = auth2.verify_bearer_grant(&tok_a2, now_ms()).unwrap();
    let docs2 = AtomicDocumentStore::open_or_create(dir.join("documents.json")).unwrap();
    let state2 = Arc::new(NodeServerState::try_new(auth2, docs2, dir.clone()).unwrap());
    let re = state2
        .open_workspace_for_grant(&grant_a2)
        .unwrap()
        .reasoning_engine()
        .unwrap();
    assert!(re.claims().contains_key("m5_c1"));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn m5_federation_webrtc_session_ceiling_enforced() {
    let mut fed = FederationNode::new("node-a", 4);
    for i in 0..MAX_SIGNALING_SESSIONS {
        fed.signaling_transition(&format!("s{i}"), SignalingState::OfferSent)
            .unwrap();
    }
    assert!(
        fed.signaling_transition("overflow", SignalingState::OfferSent)
            .is_err(),
        "open sessions at MAX_SIGNALING_SESSIONS must fail closed"
    );
    // Closing one session frees a slot via bounded eviction.
    fed.signaling_transition("s0", SignalingState::Closed)
        .unwrap();
    assert!(fed
        .signaling_transition("reclaimed", SignalingState::OfferSent)
        .is_ok());
}
