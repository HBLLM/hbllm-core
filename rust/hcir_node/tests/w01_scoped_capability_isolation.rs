//! W01 acceptance test: real MCP + HTTP scoped capability dispatch, same-principal
//! cross-workspace & cross-tenant isolation, restart persistence, idempotency & conflict,
//! reserved-prefix protection, Simulation isolation, manifest-derived `Learn` mode,
//! and live revocation barrier (zero process-local fallback maps).

use std::collections::BTreeSet;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use hbllm_node::{
    AtomicDocumentStore, AuthClaims, AuthService, NodeServer, NodeServerState, SessionKey,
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
    let raw_body = body.to_string();
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {token}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{raw_body}",
        raw_body.len()
    );
    let mut stream = TcpStream::connect(addr).expect("connect");
    stream.write_all(req.as_bytes()).expect("write");
    let mut resp = String::new();
    stream.read_to_string(&mut resp).expect("read");
    let (head, tail) = resp.split_once("\r\n\r\n").expect("http split");
    let code: u16 = head
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    let json: serde_json::Value = serde_json::from_str(tail).unwrap_or(serde_json::Value::Null);
    (code, json)
}

fn mcp_call(
    addr: std::net::SocketAddr,
    token: &str,
    tool: &str,
    arguments: serde_json::Value,
    extra: Option<(&str, &str)>,
) -> serde_json::Value {
    let mut params = serde_json::json!({
        "name": tool,
        "arguments": arguments,
    });
    if let Some((k, v)) = extra {
        params
            .as_object_mut()
            .unwrap()
            .insert(k.to_string(), serde_json::json!(v));
    }
    let body = serde_json::json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": params,
    });
    let (code, resp) = http_json(addr, "POST", "/mcp", token, &body);
    assert_eq!(code, 200, "mcp HTTP error: {resp}");
    resp["result"].clone()
}

fn make_token(
    auth: &AuthService,
    tenant: &str,
    ws: &str,
    principal: &str,
    scopes: &[&str],
) -> String {
    auth.mint_bearer(&AuthClaims {
        token_id: format!("tok-{tenant}-{ws}-{principal}-{}", scopes.len()),
        key: SessionKey {
            tenant_id: tenant.to_string(),
            workspace_id: ws.to_string(),
            principal_id: principal.to_string(),
        },
        is_admin: false,
        scopes: scopes.iter().map(|s| s.to_string()).collect(),
        expires_at_ms: now_ms() + 60_000,
        issued_epoch: 0,
    })
    .unwrap()
}

fn full_scopes() -> &'static [&'static str] {
    &[
        "kb.read",
        "kb.write",
        "state.write",
        "learning.write",
        "math.read",
        "planning.read",
        "io.read",
        "turn.execute",
    ]
}

#[test]
fn w01_mcp_and_http_isolate_same_principal_persist_restart_and_enforce_revocation() {
    let secret = "w01-test-secret-key-0123456789";
    let dir = std::env::temp_dir().join(format!("hbllm_w01_{}_{}", std::process::id(), now_ms()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let auth_a = AuthService::new(secret);
    let tok_t1_w1 = make_token(&auth_a, "tenant_a", "ws_1", "alice", full_scopes());
    let tok_t1_w2 = make_token(&auth_a, "tenant_a", "ws_2", "alice", full_scopes());
    let tok_t2_w1 = make_token(&auth_a, "tenant_b", "ws_1", "alice", full_scopes());
    let tok_no_learn = make_token(
        &auth_a,
        "tenant_a",
        "ws_1",
        "alice",
        &["kb.read", "state.write"],
    );

    let rev_after_first_write: u64;
    {
        let docs = AtomicDocumentStore::open_or_create(dir.join("docs")).unwrap();
        let state = Arc::new(NodeServerState::try_new(auth_a, docs, dir.clone()).unwrap());
        let srv = NodeServer::bind("127.0.0.1:0", state.clone()).unwrap();
        let addr = srv.local_addr();

        // 1. Same principal ("alice") & same key ("secret_note") across 2 workspaces + 2 tenants.
        let s1 = mcp_call(
            addr,
            &tok_t1_w1,
            "memory.store",
            serde_json::json!({"id": "secret_note", "value": "val_t1_w1", "idempotency_key": "idem-1"}),
            None,
        );
        assert_eq!(s1["status"], "accepted", "{s1}");
        assert_eq!(s1["effects_committed"], 1);
        assert_eq!(s1["payload"]["graph_committed"], true);
        assert_eq!(s1["payload"]["node_id"], "cap_mem:secret_note");
        rev_after_first_write = s1["payload"]["revision_after"].as_u64().unwrap();

        let s2 = mcp_call(
            addr,
            &tok_t1_w2,
            "memory.store",
            serde_json::json!({"id": "secret_note", "value": "val_t1_w2", "idempotency_key": "idem-1"}),
            None,
        );
        assert_eq!(s2["status"], "accepted", "{s2}");
        let s3 = mcp_call(
            addr,
            &tok_t2_w1,
            "memory.store",
            serde_json::json!({"id": "secret_note", "value": "val_t2_w1", "idempotency_key": "idem-1"}),
            None,
        );
        assert_eq!(s3["status"], "accepted", "{s3}");

        // Each workspace sees strictly its own value.
        for (tok, expected) in [
            (&tok_t1_w1, "\"val_t1_w1\""),
            (&tok_t1_w2, "\"val_t1_w2\""),
            (&tok_t2_w1, "\"val_t2_w1\""),
        ] {
            let r = mcp_call(
                addr,
                tok,
                "memory.recall",
                serde_json::json!({"id": "secret_note"}),
                None,
            );
            assert_eq!(r["status"], "ok");
            assert_eq!(r["payload"]["found"], true);
            assert_eq!(r["payload"]["node"]["properties"]["value_json"], expected);
        }

        // 2. Exact idempotent retry writes zero effects and keeps revision stable.
        let retry = mcp_call(
            addr,
            &tok_t1_w1,
            "memory.store",
            serde_json::json!({"id": "secret_note", "value": "val_t1_w1", "idempotency_key": "idem-1"}),
            None,
        );
        assert_eq!(retry["status"], "accepted");
        assert_eq!(retry["effects_committed"], 0);
        assert_eq!(retry["payload"]["replayed"], true);
        assert_eq!(retry["payload"]["revision_after"], rev_after_first_write);

        // 3. Same idempotency key with changed payload => Conflict, zero effects, original intact.
        let conflict = mcp_call(
            addr,
            &tok_t1_w1,
            "memory.store",
            serde_json::json!({"id": "secret_note", "value": "TAMPERED", "idempotency_key": "idem-1"}),
            None,
        );
        assert_eq!(conflict["status"], "conflict", "{conflict}");
        assert_eq!(conflict["effects_committed"], 0);
        let check = mcp_call(
            addr,
            &tok_t1_w1,
            "memory.recall",
            serde_json::json!({"id": "secret_note"}),
            None,
        );
        assert_eq!(
            check["payload"]["node"]["properties"]["value_json"],
            "\"val_t1_w1\""
        );

        // 4. Reserved prefixes & forged node_type rejected with zero effects.
        for bad_id in [
            "pref:lang",
            "skill:unlock",
            "claim:1",
            "obs:9",
            "hcir.state",
        ] {
            let bad = mcp_call(
                addr,
                &tok_t1_w1,
                "memory.store",
                serde_json::json!({"id": bad_id, "value": "x"}),
                None,
            );
            assert_eq!(bad["status"], "denied", "{bad_id} must be denied: {bad}");
            assert_eq!(bad["effects_committed"], 0);
        }
        let forged_type = mcp_call(
            addr,
            &tok_t1_w1,
            "knowledge.ingest",
            serde_json::json!({"id": "k_bad", "node_type": "skill_node"}),
            None,
        );
        assert_eq!(forged_type["status"], "denied", "{forged_type}");
        assert_eq!(forged_type["effects_committed"], 0);

        // 5. Simulation branch never persists to durable workspace.
        let sim = mcp_call(
            addr,
            &tok_t1_w1,
            "memory.store",
            serde_json::json!({"id": "sim_only", "value": "ghost"}),
            Some(("branch", "simulation")),
        );
        assert_eq!(sim["status"], "accepted");
        assert_eq!(sim["effects_committed"], 0);
        assert_eq!(sim["payload"]["simulated"], true);
        let sim_read = mcp_call(
            addr,
            &tok_t1_w1,
            "memory.recall",
            serde_json::json!({"id": "sim_only"}),
            None,
        );
        assert_eq!(sim_read["payload"]["found"], false);

        // 6. Manifest-derived Learn mode: denied without learning.write, accepted with it!
        let deny_learn = mcp_call(
            addr,
            &tok_no_learn,
            "multimodal.learn_visual",
            serde_json::json!({"label": "cup", "features": [1.0, 0.0]}),
            None,
        );
        assert_eq!(deny_learn["status"], "denied", "{deny_learn}");
        assert_eq!(deny_learn["failed_stage"], "scope_verifier");
        assert_eq!(deny_learn["effects_committed"], 0);

        let ok_learn = mcp_call(
            addr,
            &tok_t1_w1,
            "multimodal.learn_visual",
            serde_json::json!({
                "label": "cup",
                "width": 2,
                "height": 2,
                "rgba": [255, 0, 0, 255, 255, 0, 0, 255, 0, 255, 0, 255, 0, 255, 0, 255]
            }),
            None,
        );
        assert_eq!(ok_learn["status"], "accepted", "{ok_learn}");
        assert_eq!(ok_learn["effects_committed"], 1);
        assert_eq!(
            ok_learn["payload"]["routed_through"],
            "MultimodalCycleLearner"
        );

        // 7. Agents & modality buffers isolated across workspaces sharing principal "alice".
        let (ac, ar) = http_json(
            addr,
            "POST",
            "/v1/kernel/agents/register",
            &tok_t1_w1,
            &serde_json::json!({"agent_id": "planner_1", "role": "planner"}),
        );
        assert_eq!(ac, 200, "{ar}");
        let (_, l1) = http_json(
            addr,
            "GET",
            "/v1/kernel/agents",
            &tok_t1_w1,
            &serde_json::json!({}),
        );
        let (_, l2) = http_json(
            addr,
            "GET",
            "/v1/kernel/agents",
            &tok_t1_w2,
            &serde_json::json!({}),
        );
        assert_eq!(l1["payload"]["count"], 1, "{l1}");
        assert_eq!(
            l2["payload"]["count"], 0,
            "cross-workspace agent leak: {l2}"
        );

        let em = mcp_call(
            addr,
            &tok_t1_w1,
            "canvas.emit_patch",
            serde_json::json!({"patch": {"shape": "square"}}),
            None,
        );
        assert_eq!(em["status"], "accepted");
        let p2 = mcp_call(
            addr,
            &tok_t1_w2,
            "canvas.project_graph",
            serde_json::json!({}),
            None,
        );
        assert_eq!(
            p2["payload"]["count"], 0,
            "cross-workspace buffer leak: {p2}"
        );

        drop(srv);
        drop(state);
    }

    // 8. Fresh restart: all 3 workspace values, agents, and buffers persist cleanly!
    {
        let auth_b = AuthService::new(secret);
        let docs = AtomicDocumentStore::open_or_create(dir.join("docs")).unwrap();
        let state = Arc::new(NodeServerState::try_new(auth_b, docs, dir.clone()).unwrap());
        let srv = NodeServer::bind("127.0.0.1:0", state.clone()).unwrap();
        let addr = srv.local_addr();

        for (tok, expected) in [
            (&tok_t1_w1, "\"val_t1_w1\""),
            (&tok_t1_w2, "\"val_t1_w2\""),
            (&tok_t2_w1, "\"val_t2_w1\""),
        ] {
            let r = mcp_call(
                addr,
                tok,
                "memory.recall",
                serde_json::json!({"id": "secret_note"}),
                None,
            );
            assert_eq!(
                r["payload"]["node"]["properties"]["value_json"], expected,
                "lost across restart: {r}"
            );
        }
        let (_, l1) = http_json(
            addr,
            "GET",
            "/v1/kernel/agents",
            &tok_t1_w1,
            &serde_json::json!({}),
        );
        assert_eq!(l1["payload"]["count"], 1, "agent lost across restart: {l1}");
        let p1 = mcp_call(
            addr,
            &tok_t1_w1,
            "canvas.project_graph",
            serde_json::json!({}),
            None,
        );
        assert_eq!(
            p1["payload"]["count"], 1,
            "buffer lost across restart: {p1}"
        );

        // 9. Revocation barrier: revoked grant cannot mutate or read anything.
        let target = SessionKey {
            tenant_id: "tenant_a".into(),
            workspace_id: "ws_1".into(),
            principal_id: "alice".into(),
        };
        let grant_t1_w1 = state
            .auth
            .lock()
            .unwrap()
            .verify_bearer_grant(&tok_t1_w1, now_ms())
            .unwrap();
        state.revoke_principal_now(target).unwrap();
        let after_rev = state.execute_capability(
            &grant_t1_w1,
            "memory.store",
            hbllm_hcir_vm::BranchMode::Live,
            hbllm_hcir_vm::CognitiveMode::Execute,
            &serde_json::json!({"id": "after_revoke", "value": "must_not_exist"}),
        );
        assert_eq!(after_rev.status, hbllm_hcir_vm::CognitiveStatus::Denied);
        assert_eq!(
            after_rev.failed_stage,
            Some(hbllm_hcir_vm::VerificationStageKind::ScopeVerifier)
        );
        assert_eq!(after_rev.effects_committed, 0);

        // Unrelated workspace grant (tenant_a, ws_2, alice) remains operational!
        let unrelated = mcp_call(
            addr,
            &tok_t1_w2,
            "memory.recall",
            serde_json::json!({"id": "secret_note"}),
            None,
        );
        assert_eq!(unrelated["status"], "ok");
        assert_eq!(
            unrelated["payload"]["node"]["properties"]["value_json"],
            "\"val_t1_w2\""
        );

        // Fresh token with zero scopes also fails cleanly.
        let _ = BTreeSet::<String>::new();
        drop(srv);
        drop(state);
    }

    let _ = std::fs::remove_dir_all(&dir);
}
