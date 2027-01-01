//! Acceptance tests proving:
//! 1. All 211 exact `entrypoint_matrix.tsv` rows are classified into
//!    `RequiredHcirCore` (80), `ConsolidatedAlias` (28), and `RetiredNonCore` (103).
//! 2. Retired HTTP & Studio WS routes return HTTP `410 Gone` after auth (zero fake 200 OK).
//! 3. Concurrent HTTP traffic runs over the bounded 8-worker thread pool.
//! 4. Real RFC 6455 HTTP `101 Switching Protocols` WebSocket upgrade + JSON `turn` command
//!    works on required `/v1/chat/ws` (`401` unauth).
//! 5. Real pure-Rust handlers work end-to-end: `/v1/large-io/{ingest,query}` BM25 hit,
//!    `/sync/semantic` -> `/knowledge/path` BFS hit, `/v1/audio/synthesize` WAV output,
//!    `/v1/chat/completions` durable HCIR receipt, `/mcp` `tools/list` (83 tools) & `tools/call`.
//! 6. All 8 internal service methods, `DeviceWireFrame`/`DeviceWireAck`, `MobileRuntimeBridge`,
//!    `hbllm-node chat` CLI, and all 63 unique SQL table classifications pass.

use std::collections::BTreeSet;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::process::Command;
use std::sync::Arc;
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

use hbllm_hcir_vm::{
    BranchMode, CognitiveMode, CognitiveStatus, DeviceDispatchOwner, EffectIntent,
    EffectLifecycleState,
};
use hbllm_node::{
    all_211_entrypoints, classify_sql_table, compute_ws_accept_key, entrypoint_audit_summary,
    match_route_template, ws_decode_text_frame, AtomicDocumentStore, AuthClaims, AuthService,
    DeviceWireAck, DeviceWireFrame, DriverHost, MobileRuntimeBridge, NodeServer, NodeServerState,
    SessionKey, ALL_63_SQL_TABLES,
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

fn http_req_body(
    addr: std::net::SocketAddr,
    method: &str,
    path: &str,
    token: Option<&str>,
    body: &str,
) -> (u16, String) {
    let mut s = TcpStream::connect(addr).unwrap();
    let auth = match token {
        Some(t) => format!("Authorization: Bearer {t}\r\n"),
        None => String::new(),
    };
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\n{auth}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    s.write_all(req.as_bytes()).unwrap();
    s.flush().unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    let code: u16 = resp
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse().ok())
        .unwrap_or(0);
    let rbody = resp
        .split_once("\r\n\r\n")
        .map(|(_, b)| b.to_string())
        .unwrap_or_default();
    (code, rbody)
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

fn read_server_text_frame(reader: &mut BufReader<TcpStream>) -> String {
    let mut hdr = [0u8; 2];
    reader.read_exact(&mut hdr).unwrap();
    let len_code = hdr[1] & 0x7F;
    let len = match len_code {
        0..=125 => len_code as usize,
        126 => {
            let mut b = [0u8; 2];
            reader.read_exact(&mut b).unwrap();
            u16::from_be_bytes(b) as usize
        }
        _ => {
            let mut b = [0u8; 8];
            reader.read_exact(&mut b).unwrap();
            u64::from_be_bytes(b) as usize
        }
    };
    let mut payload = vec![0u8; len];
    reader.read_exact(&mut payload).unwrap();
    let mut full = Vec::with_capacity(2 + 8 + len);
    full.extend_from_slice(&hdr);
    if len_code == 126 {
        full.extend_from_slice(&(len as u16).to_be_bytes());
    } else if len_code == 127 {
        full.extend_from_slice(&(len as u64).to_be_bytes());
    }
    full.extend_from_slice(&payload);
    ws_decode_text_frame(&full).unwrap()
}

#[test]
fn registry_matches_all_211_matrix_rows_audit_counts_and_sql_63_tables() {
    let live_ep = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../reports/migration-progress/entrypoint_matrix.tsv");
    let ep_path = if live_ep.exists() {
        live_ep
    } else {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../assets/reference/entrypoint_matrix.tsv")
    };
    let ep_raw = std::fs::read_to_string(ep_path).unwrap();
    let matrix_ids: BTreeSet<String> = ep_raw
        .lines()
        .skip(1)
        .filter_map(|l| l.split('\t').next().map(str::to_string))
        .collect();
    let reg = all_211_entrypoints();
    assert_eq!(reg.len(), 211);
    let reg_ids: BTreeSet<String> = reg.iter().map(|e| e.entrypoint_id.to_string()).collect();
    assert_eq!(reg_ids, matrix_ids);

    // Exact HCIR endpoint audit summary: 80 required + 28 aliases + 103 retired == 211.
    let audit = entrypoint_audit_summary();
    assert_eq!(audit.total, 211);
    assert_eq!(audit.required_core, 80);
    assert_eq!(audit.consolidated_aliases, 28);
    assert_eq!(audit.retired_non_core, 103);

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
    let live_sql = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../reports/migration-progress/sql-candidates.tsv");
    let sql_path = if live_sql.exists() {
        live_sql
    } else {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../assets/reference/sql-candidates.tsv")
    };
    let sql_raw = std::fs::read_to_string(sql_path).unwrap();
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
fn concurrent_http_410_retirements_real_handlers_ws_transport_and_mobile_bridge() {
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
            scopes: BTreeSet::from(["kb.read".into(), "math.read".into()]),
            expires_at_ms: now_ms() + 60_000,
            issued_epoch: 0,
        })
        .unwrap();
    let token_a_writer = auth
        .mint_bearer(&AuthClaims {
            token_id: "tok-aw-211".into(),
            key: key_a.clone(),
            is_admin: false,
            scopes: BTreeSet::from([
                "kb.read".into(),
                "kb.write".into(),
                "docs.write".into(),
                "motor.actuate".into(),
                "math.read".into(),
            ]),
            expires_at_ms: now_ms() + 60_000,
            issued_epoch: 0,
        })
        .unwrap();
    let key_m = SessionKey {
        tenant_id: "tM".into(),
        workspace_id: "wM".into(),
        principal_id: "bob".into(),
    };
    let token_m = auth
        .mint_bearer(&AuthClaims {
            token_id: "tok-m-211".into(),
            key: key_m,
            is_admin: false,
            scopes: BTreeSet::from(["kb.read".into(), "state.write".into()]),
            expires_at_ms: now_ms() + 60_000,
            issued_epoch: 0,
        })
        .unwrap();
    let state = Arc::new(NodeServerState::new(auth, docs, dir.clone()));
    let grant_a = state.verify_bearer_grant(&token_a, now_ms()).unwrap();
    let grant_aw = state
        .verify_bearer_grant(&token_a_writer, now_ms())
        .unwrap();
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
                "/v1/languages"
            };
            let (code, _) = http_req_body(addr, "GET", path, Some(&tok), "");
            assert_eq!(code, 200, "unexpected code for {path}");
        }));
    }
    for h in handles {
        h.join().unwrap();
    }

    // 2. Retired endpoints return 401 unauth, 403 cross-tenant, and 410 Gone when authorized.
    assert_eq!(
        http_req_body(addr, "GET", "/v1/billing/plans", None, "").0,
        401
    );
    let (b_code, b_body) = http_req_body(addr, "GET", "/v1/billing/plans", Some(&token_a), "");
    assert_eq!(b_code, 410, "billing should be retired: {b_body}");
    assert!(b_body.contains("retired_non_core"));
    assert_eq!(
        http_req_body(addr, "GET", "/widget/hbllm-widget.js", Some(&token_a), "").0,
        410
    );
    assert_eq!(
        http_req_body(addr, "GET", "/studio/voice/config/tB", Some(&token_a), "").0,
        403
    );
    assert_eq!(
        http_req_body(addr, "GET", "/studio/voice/config/tA", Some(&token_a), "").0,
        410
    );
    // Retired Studio WS route returns 410 Gone after auth.
    assert_eq!(
        http_req_body(addr, "GET", "/studio/canvas/ws", Some(&token_a), "").0,
        410
    );

    // 3. Real pure-Rust HTTP handlers end-to-end.
    // Large-I/O ingest -> BM25 query hit.
    // Read-only token denied on ingest; writer token succeeds.
    assert_eq!(
        http_req_body(
            addr,
            "POST",
            "/v1/large-io/ingest",
            Some(&token_a),
            r#"{"doc_id":"d1","spans":["denied"]}"#,
        )
        .0,
        403
    );
    let (ic, _) = http_req_body(
        addr,
        "POST",
        "/v1/large-io/ingest",
        Some(&token_a_writer),
        r#"{"doc_id":"d1","spans":["valve pressure exceeded threshold"]}"#,
    );
    assert_eq!(ic, 200);
    let (qc, qbody) = http_req_body(
        addr,
        "POST",
        "/v1/large-io/query",
        Some(&token_a),
        r#"{"query":"valve pressure","top_k":3}"#,
    );
    assert_eq!(qc, 200);
    let qjson: serde_json::Value = serde_json::from_str(&qbody).unwrap();
    assert!(qjson["count"].as_u64().unwrap() >= 1, "query: {qjson}");

    // Semantic sync -> BFS /knowledge/path hit (read-only denied, writer succeeds).
    assert_eq!(
        http_req_body(
            addr,
            "POST",
            "/sync/semantic",
            Some(&token_a),
            r#"{"nodes":[{"id":"bad","label":"x"}]}"#,
        )
        .0,
        403
    );
    let (sc, _) = http_req_body(
        addr,
        "POST",
        "/sync/semantic",
        Some(&token_a_writer),
        r#"{"nodes":[{"id":"n1","label":"key"},{"id":"n2","label":"door"}],"edges":[{"source":"n1","target":"n2","edge_type":"opens"}]}"#,
    );
    assert_eq!(sc, 200);
    let (pc, pbody) = http_req_body(
        addr,
        "GET",
        "/knowledge/path?start=n1&end=n2",
        Some(&token_a),
        "",
    );
    assert_eq!(pc, 200);
    let pjson: serde_json::Value = serde_json::from_str(&pbody).unwrap();
    assert_eq!(pjson["path"], serde_json::json!(["n1", "n2"]));

    // Audio synthesize WAV output.
    let (ac, abody) = http_req_body(
        addr,
        "POST",
        "/v1/audio/synthesize",
        Some(&token_a),
        r#"{"text":"valve open","sample_rate":16000}"#,
    );
    assert_eq!(ac, 200);
    let ajson: serde_json::Value = serde_json::from_str(&abody).unwrap();
    assert!(ajson["bytes_len"].as_u64().unwrap() > 44);
    assert!(!ajson["audio_base64"].as_str().unwrap().is_empty());

    // OpenAI-compat /v1/chat/completions executes real durable turn & returns hcir_receipt.
    let (cc, cbody) = http_req_body(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(&token_a),
        r#"{"idempotency_key":"oai-1","messages":[{"role":"user","content":"hello hcir"}]}"#,
    );
    assert_eq!(cc, 200);
    let cjson: serde_json::Value = serde_json::from_str(&cbody).unwrap();
    assert_eq!(cjson["durable"], true);
    assert!(cjson["hcir_receipt"]["turn"]["receipt_digest"].is_string());

    // MCP tools/list exposes all 83 active capabilities + 8 canonical hbllm_* tools (91 total).
    let (mlc, mlbody) = http_req_body(
        addr,
        "POST",
        "/mcp",
        Some(&token_a),
        r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#,
    );
    assert_eq!(mlc, 200);
    let mljson: serde_json::Value = serde_json::from_str(&mlbody).unwrap();
    assert_eq!(mljson["result"]["capability_count"], 83);
    assert_eq!(mljson["result"]["hbllm_tool_count"], 8);
    assert_eq!(mljson["result"]["count"], 91);
    let (mcc, mcbody) = http_req_body(
        addr,
        "POST",
        "/mcp",
        Some(&token_a),
        r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"math.eval","arguments":{"a":7,"b":5}}}"#,
    );
    assert_eq!(mcc, 200);
    let mcjson: serde_json::Value = serde_json::from_str(&mcbody).unwrap();
    assert_eq!(mcjson["result"]["payload"]["value"], 12.0);

    // 4. Real RFC 6455 WS upgrade returns 401 unauth, 101 + JSON turn & echo on /v1/chat/ws.
    assert_eq!(http_req_body(addr, "GET", "/v1/chat/ws", None, "").0, 401);
    let mut ws = TcpStream::connect(addr).unwrap();
    let ws_key = "dGhlIHNhbXBsZSBub25jZQ==";
    let upgrade = format!(
        "GET /v1/chat/ws?token={token_a} HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {ws_key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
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
    assert!(headers.contains("Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo="));
    // W03 typed WS protocol: non-JSON rejected (no fake echo), ping -> pong, turn -> partial then final!
    ws.write_all(&encode_masked_client_text_frame("ping-chat"))
        .unwrap();
    ws.flush().unwrap();
    let bad_json: serde_json::Value =
        serde_json::from_str(&read_server_text_frame(&mut reader)).unwrap();
    assert_eq!(bad_json["type"], "error");
    assert_eq!(bad_json["code"], "invalid_json");

    ws.write_all(&encode_masked_client_text_frame(r#"{"op":"ping"}"#))
        .unwrap();
    ws.flush().unwrap();
    let pong_json: serde_json::Value =
        serde_json::from_str(&read_server_text_frame(&mut reader)).unwrap();
    assert_eq!(pong_json["op"], "pong");

    let ws_turn = r#"{"op":"turn","idempotency_key":"ws-t1","text":"hi ws"}"#;
    ws.write_all(&encode_masked_client_text_frame(ws_turn))
        .unwrap();
    ws.flush().unwrap();
    let ws_turn_partial: serde_json::Value =
        serde_json::from_str(&read_server_text_frame(&mut reader)).unwrap();
    assert_eq!(ws_turn_partial["type"], "partial");
    let ws_turn_resp: serde_json::Value =
        serde_json::from_str(&read_server_text_frame(&mut reader)).unwrap();
    assert_eq!(ws_turn_resp["op"], "turn");
    assert_eq!(ws_turn_resp["type"], "final");
    assert!(ws_turn_resp["receipt"]["turn"]["receipt_digest"].is_string());
    let _ = ws.write_all(&[0x88, 0x80, 0, 0, 0, 0]);
    drop(ws);

    // Read-only MCP account MUST be denied on state-mutating tools (`B1`).
    let (mc_deny, mb_deny) = http_req_body(
        addr,
        "POST",
        "/mcp",
        Some(&token_a),
        r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"agents.register","arguments":{"agent_id":"evil"}}}"#,
    );
    assert_eq!(mc_deny, 200);
    let mv_deny: serde_json::Value = serde_json::from_str(&mb_deny).unwrap();
    assert_eq!(
        mv_deny["result"]["status"], "denied",
        "read-only MCP token must not mutate: {mv_deny}"
    );

    // 5. All 8 internal service methods directly on NodeServerState using VerifiedGrant.
    let d1 = state
        .dialogue_process(&grant_a, "int-dlg-1", "hello")
        .unwrap();
    let d2 = state
        .dialogue_process(&grant_a, "int-dlg-1", "hello")
        .unwrap();
    assert_eq!(d1.turn.revision_after, d2.turn.revision_after);
    let cap_out = state.execute_capability(
        &grant_a,
        "math.eval",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        &serde_json::json!({"a": 1.5, "b": 2.5}),
    );
    assert_eq!(cap_out.status, CognitiveStatus::Ok);
    assert_eq!(cap_out.payload["value"], 4.0);
    assert!(state
        .schedule_task(&grant_a, "job-deny", serde_json::json!({"ok": false}))
        .is_err());
    state
        .schedule_task(&grant_aw, "job-1", serde_json::json!({"ok": true}))
        .unwrap();
    state.emit_proactive_event(&grant_aw, "alerts", serde_json::json!({"m": 1}));
    assert_eq!(
        state
            .coordinate_agents(&grant_aw, serde_json::json!({"msg": "sync"}))
            .unwrap(),
        1
    );
    let dev_res = state
        .dispatch_device_event(&grant_aw, "lamp-1", serde_json::json!({"on": true}))
        .unwrap();
    assert_eq!(dev_res["device_id"], "lamp-1");
    assert_eq!(state.sleep_consolidate(&grant_aw).unwrap(), 1);

    // Read-only token denied on device action (403); authorized motor.actuate fails closed (503)
    // when no physical transport is registered, and persists Simulated when simulated=true.
    assert_eq!(
        http_req_body(
            addr,
            "POST",
            "/v1/devices/lamp-1/action",
            Some(&token_a),
            r#"{"on":true}"#,
        )
        .0,
        403
    );
    let (dc_unavail, dbody_unavail) = http_req_body(
        addr,
        "POST",
        "/v1/devices/lamp-1/action",
        Some(&token_a_writer),
        r#"{"on":true}"#,
    );
    assert_eq!(dc_unavail, 503, "expected 503 fail-closed: {dbody_unavail}");
    assert!(dbody_unavail.contains("device_transport_unavailable"));
    let (dc_sim, dbody_sim) = http_req_body(
        addr,
        "POST",
        "/v1/devices/lamp-1/action",
        Some(&token_a_writer),
        r#"{"operation_id":"sim-1","on":true,"simulated":true}"#,
    );
    assert_eq!(dc_sim, 200, "expected 200 simulated: {dbody_sim}");
    assert!(dbody_sim.contains("\"simulated\""));

    // 6. Test-only JSON-line wire frame/ack exchange through single-owner DriverHost.
    let owner = Arc::new(DeviceDispatchOwner::open(dir.join("drv_test.json")).unwrap());
    owner.grant_device("valve-1", "tA::wA::alice", "alice");
    let drv = DriverHost::new(owner);
    let pjson = r#"{"open":true}"#.to_string();
    let intent = EffectIntent {
        operation_id: "op-jl-1".into(),
        actuator_id: "valve-1".into(),
        partition_key: "tA::wA::alice".into(),
        principal_id: "alice".into(),
        payload_digest: EffectIntent::compute_payload_digest(&pjson),
        payload_json: pjson,
        deadline_ms: now_ms() + 10_000,
        simulated: false,
    };
    let (rec, frame) = drv
        .dispatch_json_line(&intent, 1, now_ms(), &|line| {
            let f = DeviceWireFrame::decode_line(line)?;
            DeviceWireAck {
                sequence: f.sequence,
                payload_digest: f.payload_digest,
                accepted: true,
                device_receipt: format!("test-rcpt:{}:{}", f.actuator_id, f.sequence),
                error: None,
            }
            .encode_line()
        })
        .unwrap();
    // R04: device ACK alone lands in Reported (reward_emitted=false) until independent evidence verifies outcome.
    assert_eq!(rec.state, EffectLifecycleState::Reported);
    assert!(!rec.reward_emitted);
    assert_eq!(frame.sequence, 1);

    // 7. Handle-safe MobileRuntimeBridge (Flutter/mobile JSON ABI) requires verified bearer token.
    let bridge = MobileRuntimeBridge::new(Arc::clone(&state));
    let forged: serde_json::Value = serde_json::from_str(
        &bridge.open_session_json(r#"{"tenant_id":"tM","workspace_id":"wM","principal_id":"bob"}"#),
    )
    .unwrap();
    assert_eq!(forged["ok"], false, "raw tenant strings must be rejected");
    let opened: serde_json::Value = serde_json::from_str(
        &bridge.open_session_json(&format!(r#"{{"bearer_token":"{token_m}"}}"#)),
    )
    .unwrap();
    assert_eq!(opened["ok"], true);
    let h = opened["handle"].as_u64().unwrap();
    let ing: serde_json::Value = serde_json::from_str(&bridge.ingest_document_json(&format!(
        r#"{{"handle":{h},"doc_id":"m-doc","spans":["mobile turbine manual"]}}"#
    )))
    .unwrap();
    assert_eq!(ing["ok"], true);
    let qry: serde_json::Value = serde_json::from_str(
        &bridge.query_knowledge_json(&format!(r#"{{"handle":{h},"query":"turbine","top_k":3}}"#)),
    )
    .unwrap();
    assert_eq!(qry["ok"], true);
    assert_eq!(qry["count"], 1);
    let mt: serde_json::Value = serde_json::from_str(&bridge.execute_turn_json(&format!(
        r#"{{"handle":{h},"idempotency_key":"mob-1","text":"status"}}"#
    )))
    .unwrap();
    assert_eq!(mt["ok"], true);
    let closed: serde_json::Value =
        serde_json::from_str(&bridge.close_session_json(&format!(r#"{{"handle":{h}}}"#))).unwrap();
    assert_eq!(closed["closed"], true);
    let after_close: serde_json::Value = serde_json::from_str(
        &bridge.query_knowledge_json(&format!(r#"{{"handle":{h},"query":"turbine"}}"#)),
    )
    .unwrap();
    assert_eq!(after_close["ok"], false);

    srv.shutdown();

    // 8. `hbllm-node chat <snapshot_path> <text_query>` CLI.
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
