#![cfg(feature = "failpoints")]
//! Failpoint-gated TCP barrier & mid-stream revocation tests for `POST /v1/turn/stream`.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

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
fn real_socket_barrier_streaming_revocation_and_retry() {
    let dir = std::env::temp_dir().join(format!(
        "hbllm_stream_fp_{}_{}",
        std::process::id(),
        now_ms()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let auth = AuthService::new("stream-fp-secret-0123456789abcdef");
    let now = now_ms();
    let tok = auth
        .mint_bearer(&AuthClaims {
            token_id: "tok-stream-fp".into(),
            key: SessionKey {
                tenant_id: "t_sfp".into(),
                workspace_id: "w_sfp".into(),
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
    let state = Arc::new(NodeServerState::try_new(auth, docs, dir.clone()).unwrap());
    let grant = state
        .auth
        .lock()
        .unwrap()
        .verify_bearer_grant(&tok, now)
        .unwrap();
    let srv = NodeServer::bind("127.0.0.1:0", state.clone()).unwrap();
    let addr = srv.local_addr();

    let barrier = Arc::new(Barrier::new(2));
    let b_srv = barrier.clone();
    let hook_fired = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let hf_srv = hook_fired.clone();
    *state.pre_commit_hook.lock().unwrap() = Some(Arc::new(move || {
        if !hf_srv.swap(true, std::sync::atomic::Ordering::SeqCst) {
            b_srv.wait();
        }
    }));

    let body = serde_json::json!({
        "idempotency_key": "stream-barrier-fp-1",
        "text_query": "barrier check"
    })
    .to_string();
    let req = format!(
        "POST /v1/turn/stream HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {tok}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let mut tcp = TcpStream::connect(addr).unwrap();
    tcp.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    tcp.write_all(req.as_bytes()).unwrap();
    tcp.flush().unwrap();

    let mut reader = BufReader::new(tcp);
    let mut status_line = String::new();
    reader.read_line(&mut status_line).unwrap();
    assert!(status_line.contains("200 OK"), "{status_line}");
    loop {
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        if line == "\r\n" || line.is_empty() {
            break;
        }
    }
    let mut first_event = String::new();
    loop {
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        if line == "\n" || line == "\r\n" || line.is_empty() {
            break;
        }
        first_event.push_str(&line);
    }
    assert!(first_event.contains("id: 1") && first_event.contains("event: started"));
    thread::sleep(Duration::from_millis(50));
    barrier.wait();

    let mut rest = String::new();
    reader.read_to_string(&mut rest).unwrap();
    let full = format!("{first_event}\n\n{rest}");
    let ids: Vec<u64> = full
        .lines()
        .filter_map(|l| l.strip_prefix("id: "))
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    assert!(ids.len() >= 3);
    for w in ids.windows(2) {
        assert_eq!(w[1], w[0] + 1);
    }
    assert_eq!(full.lines().filter(|l| *l == "event: done").count(), 1);

    // Retry produces zero revision bump.
    let rev_before = state
        .open_workspace_for_grant(&grant)
        .unwrap()
        .current_revision()
        .unwrap();
    let (cr, _) = http_post(addr, "/v1/turn/stream", &tok, &body);
    assert_eq!(cr, 200);
    assert_eq!(
        state
            .open_workspace_for_grant(&grant)
            .unwrap()
            .current_revision()
            .unwrap(),
        rev_before
    );

    // Revocation before sensitive delivery emits NO receipt content and NO done event!
    let st_rev = state.clone();
    let key_rev = grant.key().clone();
    *state.pre_commit_hook.lock().unwrap() = Some(Arc::new(move || {
        let mut auth = st_rev.auth.lock().unwrap();
        auth.revoke_principal(key_rev.clone());
        let _ = auth.save_state_to_file(&st_rev.data_dir.join("auth_state.json"));
    }));
    let (c_rev, b_rev) = http_post(
        addr,
        "/v1/turn/stream",
        &tok,
        &serde_json::json!({"idempotency_key": "stream-rev-fp-1", "text_query": "sensitive"})
            .to_string(),
    );
    assert_eq!(c_rev, 200);
    assert!(!b_rev.contains("receipt="));
    assert!(!b_rev.contains("event: done"));
    assert!(b_rev.contains("event: error") || b_rev.contains("event: revoked"));

    let _ = std::fs::remove_dir_all(&dir);
}
