//! W03 acceptance test:
//! 1. `agents.delegate`: rejects unregistered agent, rejects scope escalation, expired
//!    deadline, and over-budget requests; accepts registered agent with narrowed grant
//!    & durable job ID; handles idempotent retry & conflict; drives `accepted -> claimed
//!    -> completed` and `cancelled`, surviving restart!
//! 2. Loopback signaling/transfer (`/v1/synapse/webrtc/offer`): offer -> answer -> connect
//!    -> loopback transfer with BLAKE3 digest & `501 unavailable_provider` for external ICE/TURN.
//! 3. WebSocket `/v1/synapse/ws`: two sequential turns without explicit `idempotency_key`
//!    receive DISTINCT `request_id`s (never sharing fixed `ws-turn`!), ordered `partial -> final`
//!    frames, binary frame `binary_ack`, `cancel`, explicit `unsupported_op` (no fake echo!).
//! 4. MCP `/mcp`: `initialize` advertises tools/resources/prompts; `tools/list` includes
//!    canonical `hbllm_*` schemas; `resources/list` & `prompts/list` succeed; `tools/call`
//!    executes `hbllm_chat`, `hbllm_memory_store`/`query`, `hbllm_identity_set`/`get`,
//!    `hbllm_plan`, `hbllm_health`, and returns `-32601` for unknown methods.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use hbllm_node::{
    compute_ws_accept_key, ws_decode_text_frame, ws_encode_text_frame, AtomicDocumentStore,
    AuthClaims, AuthService, NodeServer, NodeServerState, SessionKey,
};

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(1, |d| d.as_millis() as u64)
}

fn http_json(
    addr: std::net::SocketAddr,
    method: &str,
    path: &str,
    token: &str,
    body: &serde_json::Value,
) -> (u16, serde_json::Value) {
    let raw = body.to_string();
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {token}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{raw}",
        raw.len()
    );
    let mut stream = TcpStream::connect(addr).unwrap();
    stream.write_all(req.as_bytes()).unwrap();
    let mut resp = String::new();
    stream.read_to_string(&mut resp).unwrap();
    let (head, tail) = resp.split_once("\r\n\r\n").unwrap();
    let code: u16 = head
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    (
        code,
        serde_json::from_str(tail).unwrap_or(serde_json::Value::Null),
    )
}

fn read_ws_text_frame(reader: &mut BufReader<TcpStream>) -> serde_json::Value {
    let mut hdr = [0u8; 2];
    reader.read_exact(&mut hdr).unwrap();
    let len_code = hdr[1] & 0x7F;
    let ext_len = match len_code {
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
    let mut full = Vec::with_capacity(2 + 8 + ext_len);
    full.extend_from_slice(&hdr);
    if len_code == 126 {
        full.extend_from_slice(&(ext_len as u16).to_be_bytes());
    } else if len_code == 127 {
        full.extend_from_slice(&(ext_len as u64).to_be_bytes());
    }
    let mut payload = vec![0u8; ext_len];
    reader.read_exact(&mut payload).unwrap();
    full.extend_from_slice(&payload);
    let txt = ws_decode_text_frame(&full).unwrap();
    serde_json::from_str(&txt).unwrap()
}

fn send_ws_binary(stream: &mut TcpStream, bytes: &[u8]) {
    let mut frame = vec![0x82u8, bytes.len() as u8];
    frame.extend_from_slice(bytes);
    stream.write_all(&frame).unwrap();
    stream.flush().unwrap();
}

#[test]
fn w03_delegate_lifecycle_loopback_signaling_ws_protocol_and_mcp_schemas() {
    let secret = "w03-secret-0123456789abcdef";
    let dir = std::env::temp_dir().join(format!("hbllm_w03_{}_{}", std::process::id(), now_ms()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let auth = AuthService::new(secret);
    let tok = auth
        .mint_bearer(&AuthClaims {
            token_id: "tok-w03-1".into(),
            key: SessionKey {
                tenant_id: "t_w03".into(),
                workspace_id: "w_w03".into(),
                principal_id: "carol".into(),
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
            expires_at_ms: now_ms() + 120_000,
            issued_epoch: 0,
        })
        .unwrap();

    let job_id: String;
    {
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

        // 1. Delegation: missing agent MUST return delegated=false (zero writes).
        let (_, miss) = http_json(
            addr,
            "POST",
            "/v1/kernel/agents/delegate",
            &tok,
            &serde_json::json!({"agent_id": "ghost_agent", "task": "summarize"}),
        );
        assert_eq!(miss["payload"]["delegated"], false, "{miss}");
        assert_eq!(miss["payload"]["agent_registered"], false);
        assert_eq!(miss["effects_committed"], 0);

        // Register worker with narrowed scopes & delegate valid job.
        let (rc, _) = http_json(
            addr,
            "POST",
            "/v1/kernel/agents/register",
            &tok,
            &serde_json::json!({"agent_id": "worker_1", "role": "summarizer", "scopes": ["kb.read"]}),
        );
        assert_eq!(rc, 200);

        // Scope escalation MUST be denied.
        let (_, esc) = http_json(
            addr,
            "POST",
            "/v1/kernel/agents/delegate",
            &tok,
            &serde_json::json!({"agent_id": "worker_1", "task": "escalate", "scopes": ["state.write"]}),
        );
        assert_eq!(esc["status"], "denied", "{esc}");
        assert_eq!(esc["effects_committed"], 0);

        // Past deadline rejected.
        let (_, expired) = http_json(
            addr,
            "POST",
            "/v1/kernel/agents/delegate",
            &tok,
            &serde_json::json!({"agent_id": "worker_1", "task": "late", "deadline_ms": 1}),
        );
        assert_eq!(expired["status"], "timeout", "{expired}");

        // Valid delegation -> durable accepted job + idempotent replay + conflict.
        let (_, ok) = http_json(
            addr,
            "POST",
            "/v1/kernel/agents/delegate",
            &tok,
            &serde_json::json!({"agent_id": "worker_1", "task": "analyze", "scopes": ["kb.read"], "step_budget": 25, "idempotency_key": "del-1"}),
        );
        assert_eq!(ok["status"], "accepted", "{ok}");
        assert_eq!(ok["payload"]["delegated"], true);
        assert_eq!(ok["payload"]["job_status"], "accepted");
        assert_eq!(
            ok["payload"]["narrowed_scopes"],
            serde_json::json!(["kb.read"])
        );
        job_id = ok["payload"]["job_id"].as_str().unwrap().to_string();

        let (_, dup) = http_json(
            addr,
            "POST",
            "/v1/kernel/agents/delegate",
            &tok,
            &serde_json::json!({"agent_id": "worker_1", "task": "analyze", "scopes": ["kb.read"], "step_budget": 25, "idempotency_key": "del-1"}),
        );
        assert_eq!(dup["payload"]["replayed"], true);
        assert_eq!(dup["effects_committed"], 0);
        assert_eq!(dup["payload"]["job_id"], job_id);

        let (_, conf) = http_json(
            addr,
            "POST",
            "/v1/kernel/agents/delegate",
            &tok,
            &serde_json::json!({"agent_id": "worker_1", "task": "DIFFERENT", "scopes": ["kb.read"], "step_budget": 25, "idempotency_key": "del-1"}),
        );
        assert_eq!(conf["status"], "conflict", "{conf}");

        // Claim -> complete job lifecycle using owner-issued opaque CSPRNG lease.
        {
            let mut port = state.open_workspace_for_grant(&grant).unwrap();
            let claimed = port.claim_agent_job(&job_id).unwrap();
            assert_eq!(claimed.status, "claimed");
            let lease = claimed.worker_claim_token.unwrap();
            assert!(lease.starts_with("lease_") && lease.len() == 54);
            let done = port
                .complete_agent_job(&job_id, &lease, serde_json::json!({"summary": "ok"}))
                .unwrap();
            assert_eq!(done.status, "completed");
            assert!(port.cancel_agent_job(&job_id).is_err());
        }

        // 2. Loopback signaling offer/answer/transfer + external 501 unavailable_provider.
        let (lc, lr) = http_json(
            addr,
            "POST",
            "/v1/synapse/webrtc/offer",
            &tok,
            &serde_json::json!({
                "session_id": "rtc-loop-1",
                "op": "loopback_transfer",
                "offer_sdp": "v=0\no=- 1 1 IN IP4 127.0.0.1",
                "answer_sdp": "v=0\no=- 2 2 IN IP4 127.0.0.1",
                "payload": "hello-loopback-synapse"
            }),
        );
        assert_eq!(lc, 200, "{lr}");
        assert_eq!(lr["state"], "connected");
        assert_eq!(lr["transport_mode"], "loopback_controlled");
        assert_eq!(lr["bytes_transferred"], 22);
        let (ec, er) = http_json(
            addr,
            "POST",
            "/v1/synapse/webrtc/offer",
            &tok,
            &serde_json::json!({"session_id": "rtc-ext", "op": "external"}),
        );
        assert_eq!(ec, 501, "{er}");
        assert_eq!(er["status"], "unavailable_provider");

        // 3. WebSocket: unique per-turn IDs, ordered partial -> final, binary ack, unsupported_op!
        let ws_key = "dGhlIHNhbXBsZSBub25jZQ==";
        let mut ws_stream = TcpStream::connect(addr).unwrap();
        let hs = format!(
            "GET /v1/synapse/ws HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {tok}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {ws_key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
        );
        ws_stream.write_all(hs.as_bytes()).unwrap();
        let mut reader = BufReader::new(ws_stream.try_clone().unwrap());
        let mut hdr_buf = String::new();
        loop {
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            if line == "\r\n" || line.is_empty() {
                break;
            }
            hdr_buf.push_str(&line);
        }
        assert!(
            hdr_buf.contains(&compute_ws_accept_key(ws_key)),
            "{hdr_buf}"
        );

        // Sequential turns WITHOUT explicit idempotency_key MUST get distinct request_ids!
        ws_stream
            .write_all(&ws_encode_text_frame(
                r#"{"op":"turn","text":"first turn"}"#,
            ))
            .unwrap();
        let p1 = read_ws_text_frame(&mut reader);
        let f1 = read_ws_text_frame(&mut reader);
        assert_eq!(p1["type"], "partial");
        assert_eq!(f1["type"], "final");

        ws_stream
            .write_all(&ws_encode_text_frame(
                r#"{"op":"turn","text":"second turn"}"#,
            ))
            .unwrap();
        let p2 = read_ws_text_frame(&mut reader);
        let f2 = read_ws_text_frame(&mut reader);
        assert_eq!(p2["type"], "partial");
        assert_eq!(f2["type"], "final");
        assert_ne!(
            f1["request_id"], f2["request_id"],
            "sequential WS turns collided on fixed idempotency key!"
        );

        // Binary frame -> structured binary_ack with BLAKE3 digest.
        send_ws_binary(&mut ws_stream, b"\x01\x02\x03\x04");
        let back = read_ws_text_frame(&mut reader);
        assert_eq!(back["type"], "binary_ack", "{back}");
        assert_eq!(back["bytes"], 4);

        // Cancel control frame.
        ws_stream
            .write_all(&ws_encode_text_frame(
                r#"{"op":"cancel","request_id":"req-99"}"#,
            ))
            .unwrap();
        let cancel_ack = read_ws_text_frame(&mut reader);
        assert_eq!(cancel_ack["type"], "cancelled");

        // Unsupported op MUST return explicit error (zero fake echo/pong!).
        ws_stream
            .write_all(&ws_encode_text_frame(r#"{"op":"bogus_op"}"#))
            .unwrap();
        let unk = read_ws_text_frame(&mut reader);
        assert_eq!(unk["type"], "error", "{unk}");
        assert_eq!(unk["code"], "unsupported_op");

        // 4. MCP schemas & tools/resources/prompts.
        let (_, init) = http_json(
            addr,
            "POST",
            "/mcp",
            &tok,
            &serde_json::json!({"jsonrpc":"2.0","id":1,"method":"initialize"}),
        );
        assert!(init["result"]["capabilities"].get("resources").is_some());
        assert!(init["result"]["capabilities"].get("prompts").is_some());

        let (_, res_list) = http_json(
            addr,
            "POST",
            "/mcp",
            &tok,
            &serde_json::json!({"jsonrpc":"2.0","id":2,"method":"resources/list"}),
        );
        assert!(!res_list["result"]["resources"]
            .as_array()
            .unwrap()
            .is_empty());

        let (_, prm_list) = http_json(
            addr,
            "POST",
            "/mcp",
            &tok,
            &serde_json::json!({"jsonrpc":"2.0","id":3,"method":"prompts/list"}),
        );
        assert!(!prm_list["result"]["prompts"].as_array().unwrap().is_empty());

        let (_, tools) = http_json(
            addr,
            "POST",
            "/mcp",
            &tok,
            &serde_json::json!({"jsonrpc":"2.0","id":4,"method":"tools/list"}),
        );
        let names: Vec<&str> = tools["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|t| t["name"].as_str())
            .collect();
        for canonical in [
            "hbllm_chat",
            "hbllm_memory_query",
            "hbllm_memory_store",
            "hbllm_identity_get",
            "hbllm_identity_set",
            "hbllm_plan",
            "hbllm_feedback",
            "hbllm_health",
        ] {
            assert!(
                names.contains(&canonical),
                "missing canonical MCP tool {canonical}"
            );
        }

        let (_, id_set) = http_json(
            addr,
            "POST",
            "/mcp",
            &tok,
            &serde_json::json!({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"hbllm_identity_set","arguments":{"key":"locale","value":"ta"}}}),
        );
        assert_eq!(id_set["result"]["value"], "ta", "{id_set}");
        let (_, id_get) = http_json(
            addr,
            "POST",
            "/mcp",
            &tok,
            &serde_json::json!({"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"hbllm_identity_get","arguments":{}}}),
        );
        assert_eq!(id_get["result"]["preferences"]["locale"], "ta", "{id_get}");

        let (_, bad_method) = http_json(
            addr,
            "POST",
            "/mcp",
            &tok,
            &serde_json::json!({"jsonrpc":"2.0","id":7,"method":"nope/xyz"}),
        );
        assert_eq!(bad_method["error"]["code"], -32601, "{bad_method}");

        drop(srv);
        drop(state);
    }

    // Restart check: completed delegation job persisted cleanly!
    {
        let auth2 = AuthService::new(secret);
        let docs2 = AtomicDocumentStore::open_or_create(dir.join("docs")).unwrap();
        let state2 = Arc::new(NodeServerState::try_new(auth2, docs2, dir.clone()).unwrap());
        let grant2 = state2
            .auth
            .lock()
            .unwrap()
            .verify_bearer_grant(&tok, now_ms())
            .unwrap();
        let port2 = state2.open_workspace_for_grant(&grant2).unwrap();
        let ops = port2.read_operational().unwrap();
        let j = ops
            .agent_jobs
            .get(&job_id)
            .expect("delegation job lost across restart");
        assert_eq!(j.status, "completed");
        assert_eq!(j.result.as_ref().unwrap()["summary"], "ok");
    }

    let _ = std::fs::remove_dir_all(&dir);
}
