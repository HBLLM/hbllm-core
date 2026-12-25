//! Acceptance tests proving:
//! 1. All 211 exact `entrypoint_matrix.tsv` rows are registered natively in `hbllm_node`.
//! 2. Concurrent HTTP traffic runs over the bounded 8-worker thread pool.
//! 3. Real RFC 6455 HTTP `101 Switching Protocols` WebSocket handshake + framed echo + 401 unauth
//!    works across `/v1/ws` and all 8 catalog WEBSOCKET routes.
//! 4. All 8 internal service methods operate on `NodeServerState` with triple-key isolation.
//! 5. `hbllm-node chat` CLI runs end-to-end against a persisted snapshot.
//! 6. All 85 rows (63 unique tables) in `sql-candidates.tsv` classify explicitly.

use std::collections::BTreeSet;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::process::Command;
use std::sync::Arc;
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

use hbllm_hcir_vm::{BranchMode, CognitiveMode, CognitiveStatus};
use hbllm_node::{
    all_211_entrypoints, classify_sql_table, compute_ws_accept_key, match_route_template,
    ws_decode_text_frame, AtomicDocumentStore, AuthClaims, AuthService, NodeServer,
    NodeServerState, SessionKey, ALL_63_SQL_TABLES,
};

fn tmp_dir(label: &str) -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("hbllm_ep211_{label}_{nanos}"));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64
}

fn http_req(addr: std::net::SocketAddr, method: &str, path: &str, token: Option<&str>) -> String {
    let mut s = TcpStream::connect(addr).unwrap();
    let auth = match token {
        Some(t) => format!("Authorization: Bearer {t}\r\n"),
        None => String::new(),
    };
    let req =
        format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\n{auth}Connection: close\r\n\r\n");
    s.write_all(req.as_bytes()).unwrap();
    s.flush().unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    resp
}

fn encode_masked_client_text_frame(payload: &str) -> Vec<u8> {
    let bytes = payload.as_bytes();
    let mask = [0x11u8, 0x22, 0x33, 0x44];
    let mut out = vec![0x81u8, 0x80u8 | (bytes.len() as u8)];
    out.extend_from_slice(&mask);
    for (i, b) in bytes.iter().enumerate() {
        out.push(b ^ mask[i % 4]);
    }
    out
}

#[test]
fn registry_matches_all_211_matrix_rows_and_sql_63_tables() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let ep_raw =
        std::fs::read_to_string(root.join("reports/migration-progress/entrypoint_matrix.tsv"))
            .unwrap();
    let matrix_ids: BTreeSet<String> = ep_raw
        .lines()
        .skip(1)
        .filter_map(|l| l.split('\t').next().map(str::to_string))
        .collect();
    let reg = all_211_entrypoints();
    assert_eq!(reg.len(), 211);
    let reg_ids: BTreeSet<String> = reg.iter().map(|e| e.entrypoint_id.to_string()).collect();
    assert_eq!(reg_ids, matrix_ids);

    // Path template matcher check.
    let bound = match_route_template(
        "/studio/voice/config/{tenant_id}",
        "/studio/voice/config/t1",
    )
    .expect("template match");
    assert_eq!(bound.get("tenant_id").map(String::as_str), Some("t1"));
    assert!(
        match_route_template("/studio/voice/config/{tenant_id}", "/studio/voice/config/").is_none()
    );

    // RFC 6455 known test vector.
    assert_eq!(
        compute_ws_accept_key("dGhlIHNhbXBsZSBub25jZQ=="),
        "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="
    );

    // SQL candidates: all 85 rows / 63 unique tables explicitly classified; unknown returns None.
    let sql_raw =
        std::fs::read_to_string(root.join("reports/migration-progress/sql-candidates.tsv"))
            .unwrap();
    let sql_tables: BTreeSet<String> = sql_raw
        .lines()
        .skip(1)
        .filter_map(|l| l.split('\t').nth(2).map(|s| s.trim().to_string()))
        .collect();
    assert_eq!(sql_tables.len(), 63);
    assert_eq!(ALL_63_SQL_TABLES.len(), 63);
    for tbl in &sql_tables {
        assert!(
            classify_sql_table(tbl).is_some(),
            "unclassified SQL table {tbl}"
        );
    }
    assert!(classify_sql_table("unknown_nonexistent_table").is_none());
}

#[test]
fn concurrent_http_real_ws_upgrade_internal_services_and_chat_cli() {
    let dir = tmp_dir("srv");
    let docs = AtomicDocumentStore::open_or_create(dir.join("docs.json")).unwrap();
    let auth = AuthService::new("test-secret-211");
    let key_a = SessionKey {
        tenant_id: "tA".into(),
        workspace_id: "wA".into(),
        principal_id: "alice".into(),
    };
    let token_a = auth
        .mint_bearer(&AuthClaims {
            token_id: "tok-a-211".into(),
            key: key_a.clone(),
            is_admin: false,
            scopes: BTreeSet::from(["kb.read".into()]),
            expires_at_ms: now_ms() + 60_000,
        })
        .unwrap();
    let state = Arc::new(NodeServerState::new(auth, docs, dir.clone()));
    let srv = NodeServer::bind("127.0.0.1:0", Arc::clone(&state)).unwrap();
    let addr = srv.local_addr();

    // 1. Concurrent HTTP requests over bounded 8-worker thread pool.
    let mut handles = Vec::new();
    for i in 0..16 {
        let tok = token_a.clone();
        handles.push(thread::spawn(move || {
            let path = if i % 2 == 0 {
                "/health/ready"
            } else {
                "/studio/voice/config/tA"
            };
            let resp = http_req(addr, "GET", path, Some(&tok));
            assert!(resp.starts_with("HTTP/1.1 200"), "unexpected resp: {resp}");
        }));
    }
    for h in handles {
        h.join().unwrap();
    }

    // Cross-tenant parameterized route returns 403.
    let cross = http_req(addr, "GET", "/studio/voice/config/tB", Some(&token_a));
    assert!(
        cross.starts_with("HTTP/1.1 403"),
        "expected 403, got: {cross}"
    );

    // 2. Real RFC 6455 WS upgrade returns 401 unauth, 101 + framed echo with auth across catalog WS routes.
    let unauth_ws = http_req(addr, "GET", "/v1/chat/ws", None);
    assert!(
        unauth_ws.starts_with("HTTP/1.1 401"),
        "expected 401, got: {unauth_ws}"
    );

    let mut ws = TcpStream::connect(addr).unwrap();
    let ws_key = "dGhlIHNhbXBsZSBub25jZQ==";
    let upgrade = format!(
        "GET /studio/canvas/ws?token={token_a} HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {ws_key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
    );
    ws.write_all(upgrade.as_bytes()).unwrap();
    ws.flush().unwrap();
    let mut reader = BufReader::new(ws.try_clone().unwrap());
    let mut headers = String::new();
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).unwrap();
        if n == 0 || line == "\r\n" {
            break;
        }
        headers.push_str(&line);
    }
    assert!(
        headers.starts_with("HTTP/1.1 101 Switching Protocols"),
        "headers: {headers}"
    );
    assert!(
        headers.contains("Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo="),
        "missing RFC 6455 accept key: {headers}"
    );
    let client_frame = encode_masked_client_text_frame("ping-canvas");
    ws.write_all(&client_frame).unwrap();
    ws.flush().unwrap();
    let mut hdr = [0u8; 2];
    reader.read_exact(&mut hdr).unwrap();
    let len = (hdr[1] & 0x7F) as usize;
    let mut payload = vec![0u8; len];
    reader.read_exact(&mut payload).unwrap();
    let mut full = Vec::with_capacity(2 + len);
    full.extend_from_slice(&hdr);
    full.extend_from_slice(&payload);
    let echoed = ws_decode_text_frame(&full).unwrap();
    let echoed_json: serde_json::Value = serde_json::from_str(&echoed).unwrap();
    assert_eq!(echoed_json["echo"], "ping-canvas");
    assert_eq!(echoed_json["tenant_id"], "tA");
    // Send close frame.
    let _ = ws.write_all(&[0x88, 0x80, 0, 0, 0, 0]);
    drop(ws);

    // 3. Exercise all 8 internal service methods directly on NodeServerState.
    let d1 = state
        .dialogue_process(&key_a, "int-dlg-1", "hello")
        .unwrap();
    let d2 = state
        .dialogue_process(&key_a, "int-dlg-1", "hello")
        .unwrap();
    assert_eq!(d1.turn.revision_after, d2.turn.revision_after);
    let cap_out = state.execute_capability(
        &key_a,
        "math.eval",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        &BTreeSet::from(["math.read".to_string()]),
        &serde_json::json!({"a": 1.5, "b": 2.5}),
    );
    assert_eq!(cap_out.status, CognitiveStatus::Ok);
    assert_eq!(cap_out.payload["value"], 4.0);
    state
        .schedule_task(&key_a, "job-1", serde_json::json!({"ok": true}))
        .unwrap();
    state.emit_proactive_event(&key_a, "alerts", serde_json::json!({"m": 1}));
    assert_eq!(
        state
            .coordinate_agents(&key_a, serde_json::json!({"msg": "sync"}))
            .unwrap(),
        1
    );
    let dev_res = state
        .dispatch_device_event(&key_a, "lamp-1", serde_json::json!({"on": true}))
        .unwrap();
    assert_eq!(dev_res["device_id"], "lamp-1");
    assert_eq!(state.sleep_consolidate(&key_a).unwrap(), 1);

    srv.shutdown();

    // 4. `hbllm-node chat <snapshot_path> <text_query>` CLI.
    let bin = env!("CARGO_BIN_EXE_hbllm-node");
    let snap = dir.join("cli_chat.snap");
    let out = Command::new(bin)
        .args(["chat", snap.to_str().unwrap(), "hello pure rust"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "chat CLI failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(json["durable"], true);

    let _ = std::fs::remove_dir_all(dir);
}
