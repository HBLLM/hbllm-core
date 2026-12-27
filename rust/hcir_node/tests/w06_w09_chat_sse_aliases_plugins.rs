//! W06-W09 acceptance tests:
//! - W06: Multi-turn chat transcript-bound `idempotency_key` (identical final text with
//!   different prior turns never collides), exact retry idempotency, and durable bounded
//!   `session_history` across restart.
//! - W07: `web.fetch` / `web.search` explicitly report `mode: "offline_corpus_only"` and
//!   `live_fetch_performed: false`.
//! - W08: Multi-event incremental SSE on `POST /v1/turn/stream` and `GET /interventions/stream`,
//!   distinct `/interventions` vs `/interventions/delegations`, `403` on
//!   `POST /studio/learning/reset_weights`, durable `DELETE /interventions/delegations/{grant_id}`,
//!   and live dispatch verification of all 28 `ConsolidatedAlias` routes (incl. `trace_id`).
//! - W09: Persistent owner-bound `PluginHost` with namespace-isolated `PackageStore`s,
//!   same package name across two tenants, cross-tenant `403`, stale `import_id` `409`,
//!   real uninstall surviving restart, and all 41 `plugin_groups.tsv` entries reported.

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use hbllm_hcir_codec::{HBPkgBundle, HBPkgManifest, PermissionScope};
use hbllm_node::{
    all_211_entrypoints, all_41_plugin_groups, AtomicDocumentStore, AuthClaims, AuthService,
    EntrypointDisposition, NodeServer, NodeServerState, SessionKey,
};

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(1, |d| d.as_millis() as u64)
}

fn http_call(
    addr: SocketAddr,
    method: &str,
    path: &str,
    token: Option<&str>,
    body: &str,
) -> (u16, String, String) {
    let auth_hdr = token
        .map(|t| format!("Authorization: Bearer {t}\r\n"))
        .unwrap_or_default();
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\n{auth_hdr}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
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
        .and_then(|c| c.parse::<u16>().ok())
        .unwrap_or(0);
    (code, head.to_string(), tail.to_string())
}

fn make_bundle(name: &str, version: &str) -> HBPkgBundle {
    HBPkgBundle {
        manifest: HBPkgManifest {
            name: name.into(),
            version: version.into(),
            min_abi_version: "1.0.0".into(),
            description: format!("test plugin {name} v{version}"),
            capabilities: vec![],
            permissions: vec![PermissionScope::ReadMemory],
            dependencies: BTreeMap::new(),
            asset_dirs: vec![],
            optional_extensions: BTreeMap::new(),
            required_features: vec![],
            extra_fields: BTreeMap::new(),
        },
        files: BTreeMap::new(),
        symbol_map: BTreeMap::new(),
        optional_extensions: BTreeMap::new(),
    }
}

fn make_auth_claims(id: &str, tenant: &str, ws: &str, principal: &str, admin: bool) -> AuthClaims {
    AuthClaims {
        token_id: id.into(),
        key: SessionKey {
            tenant_id: tenant.into(),
            workspace_id: ws.into(),
            principal_id: principal.into(),
        },
        is_admin: admin,
        scopes: [
            "kb.read",
            "kb.write",
            "state.write",
            "io.read",
            "memory.read",
            "memory.write",
            "learning.write",
            "planning.read",
            "admin",
        ]
        .into_iter()
        .map(str::to_string)
        .collect(),
        expires_at_ms: now_ms() + 180_000,
        issued_epoch: 0,
    }
}

#[test]
fn w06_w09_chat_offline_web_sse_aliases_and_plugins() {
    let secret = "w06-w09-secret-0123456789abcdef";
    let dir =
        std::env::temp_dir().join(format!("hbllm_w06_w09_{}_{}", std::process::id(), now_ms()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let auth = AuthService::new(secret);
    let tok_a = auth
        .mint_bearer(&make_auth_claims("tok-a", "t_a", "w_a", "alice", false))
        .unwrap();
    let tok_b = auth
        .mint_bearer(&make_auth_claims("tok-b", "t_b", "w_b", "bob", false))
        .unwrap();
    let tok_admin = auth
        .mint_bearer(&make_auth_claims("tok-adm", "t_a", "w_a", "admin", true))
        .unwrap();
    let tok_ephem = auth
        .mint_bearer(&make_auth_claims("tok-eph", "t_a", "w_a", "temp", false))
        .unwrap();

    assert_eq!(all_41_plugin_groups().len(), 41);

    let import_b_v1: String;
    let import_a_keep: String;
    {
        let docs = AtomicDocumentStore::open_or_create(dir.join("docs")).unwrap();
        let state = Arc::new(NodeServerState::try_new(auth, docs, dir.clone()).unwrap());
        let srv = NodeServer::bind("127.0.0.1:0", state.clone()).unwrap();
        let addr = srv.local_addr();

        // ── W06: multi-turn transcript-bound idempotency keys ────────────────
        let chat_1 = serde_json::json!({
            "session_id": "sess-1",
            "messages": [
                {"role": "user", "content": "context alpha"},
                {"role": "user", "content": "tell me"}
            ]
        })
        .to_string();
        let chat_2 = serde_json::json!({
            "session_id": "sess-1",
            "messages": [
                {"role": "user", "content": "context beta"},
                {"role": "user", "content": "tell me"}
            ]
        })
        .to_string();
        let (c1, _, b1) = http_call(addr, "POST", "/v1/chat/completions", Some(&tok_a), &chat_1);
        let (c2, _, b2) = http_call(addr, "POST", "/v1/chat/completions", Some(&tok_a), &chat_2);
        let (c1r, _, b1r) = http_call(addr, "POST", "/v1/chat/completions", Some(&tok_a), &chat_1);
        assert_eq!(c1, 200, "{b1}");
        assert_eq!(c2, 200, "{b2}");
        assert_eq!(c1r, 200, "{b1r}");
        let j1: serde_json::Value = serde_json::from_str(&b1).unwrap();
        let j2: serde_json::Value = serde_json::from_str(&b2).unwrap();
        let j1r: serde_json::Value = serde_json::from_str(&b1r).unwrap();
        assert_ne!(j1["idempotency_key"], j2["idempotency_key"]);
        assert_eq!(j1["idempotency_key"], j1r["idempotency_key"]);
        assert_eq!(j1["session_turns"], 1);
        assert_eq!(j2["session_turns"], 2);
        assert_eq!(j1r["session_turns"], 2);

        // ── W07: offline web flags ───────────────────────────────────────────
        let mcp_web = serde_json::json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "web.fetch", "arguments": {"query": "doc"}}
        })
        .to_string();
        let (cw, _, bw) = http_call(addr, "POST", "/mcp", Some(&tok_a), &mcp_web);
        assert_eq!(cw, 200, "{bw}");
        let jw: serde_json::Value = serde_json::from_str(&bw).unwrap();
        assert_eq!(
            jw["result"]["payload"]["mode"], "offline_corpus_only",
            "{bw}"
        );
        assert_eq!(
            jw["result"]["payload"]["live_fetch_performed"], false,
            "{bw}"
        );
        assert_eq!(
            jw["result"]["payload"]["external_socket_used"], false,
            "{bw}"
        );

        // ── W08: multi-event SSE, distinct interventions, 403 reset_weights ──
        // Native /v1/turn/stream emits ordered seq 0..2 with plan_digest.
        let (csse, hsse, bsse) = http_call(
            addr,
            "POST",
            "/v1/turn/stream",
            Some(&tok_a),
            &serde_json::json!({"idempotency_key": "sse-1", "text_query": "hello"}).to_string(),
        );
        assert_eq!(csse, 200, "{bsse}");
        assert!(hsse.to_ascii_lowercase().contains("text/event-stream"));
        assert!(bsse.contains("\"seq\":0"), "{bsse}");
        assert!(bsse.contains("\"seq\":1"), "{bsse}");
        assert!(
            bsse.contains("\"seq\":2") && bsse.contains("\"is_final\":true"),
            "{bsse}"
        );
        assert!(bsse.contains("\"plan_digest\":"), "{bsse}");

        // Alias /v1/chat/stream emits 4 ordered id/event SSE frames.
        let (csse2, hsse2, bsse2) = http_call(
            addr,
            "POST",
            "/v1/chat/stream",
            Some(&tok_a),
            &serde_json::json!({"idempotency_key": "sse-2", "text_query": "hello"}).to_string(),
        );
        assert_eq!(csse2, 200, "{bsse2}");
        assert!(hsse2.to_ascii_lowercase().contains("text/event-stream"));
        assert!(bsse2.contains("id: 1\nevent: started\n"), "{bsse2}");
        assert!(bsse2.contains("id: 2\nevent: partial\n"), "{bsse2}");
        assert!(bsse2.contains("id: 3\nevent: receipt\n"), "{bsse2}");
        assert!(bsse2.contains("id: 4\nevent: done\n"), "{bsse2}");

        let (c_int, _, b_int) = http_call(addr, "GET", "/interventions", Some(&tok_a), "");
        let (c_del, _, b_del) =
            http_call(addr, "GET", "/interventions/delegations", Some(&tok_a), "");
        let (c_ist, _, b_ist) = http_call(addr, "GET", "/interventions/stream", Some(&tok_a), "");
        assert_eq!(c_int, 200, "{b_int}");
        assert_eq!(c_del, 200, "{b_del}");
        assert_eq!(c_ist, 200, "{b_ist}");
        let j_int: serde_json::Value = serde_json::from_str(&b_int).unwrap();
        let j_del: serde_json::Value = serde_json::from_str(&b_del).unwrap();
        assert!(j_int.get("items").is_some());
        assert!(j_del.get("delegations").is_some());
        assert!(b_ist.contains("event: done\n"), "{b_ist}");

        let (c_rst, _, b_rst) = http_call(
            addr,
            "POST",
            "/studio/learning/reset_weights",
            Some(&tok_admin),
            "{}",
        );
        assert_eq!(c_rst, 403, "{b_rst}");
        assert!(b_rst.contains("weight_reset_disabled"), "{b_rst}");

        // trace_id alias propagates through to execution_id lookup
        let (c_tr, _, b_tr) = http_call(addr, "GET", "/v1/xai/trace/op-xyz", Some(&tok_a), "");
        assert_eq!(c_tr, 200, "{b_tr}");
        let j_tr: serde_json::Value = serde_json::from_str(&b_tr).unwrap();
        assert_eq!(j_tr["execution_id"], "op-xyz");

        // Exercise every ConsolidatedAlias route on the live router
        let aliases: Vec<_> = all_211_entrypoints()
            .into_iter()
            .filter(|e| {
                matches!(
                    e.disposition,
                    EntrypointDisposition::ConsolidatedAlias { .. }
                )
            })
            .collect();
        assert_eq!(aliases.len(), 28, "expected 28 ConsolidatedAlias routes");
        for ep in aliases {
            let path = ep
                .path_or_symbol
                .replace("{trace_id}", "op-alias")
                .replace("{agent_id}", "missing-agent")
                .replace("{collection_id}", "col-alias");
            let body = if ep.method == "POST" { "{}" } else { "" };
            let use_tok = if ep.admin_only {
                Some(tok_admin.as_str())
            } else if ep.auth_required {
                Some(tok_a.as_str())
            } else {
                None
            };
            let (code, _, resp) = http_call(addr, ep.method, &path, use_tok, body);
            assert_ne!(
                code, 404,
                "alias {} {} returned 404: {resp}",
                ep.method, path
            );
            assert_ne!(
                code, 500,
                "alias {} {} returned 500: {resp}",
                ep.method, path
            );
            if ep.path_or_symbol == "/studio/learning/reset_weights" {
                assert_eq!(code, 403, "reset_weights must be 403: {resp}");
            }
        }

        // Non-admin CANNOT revoke another caller's delegation grant (403); token stays valid.
        let (c_ok_eph, _, _) = http_call(addr, "GET", "/interventions", Some(&tok_ephem), "");
        assert_eq!(c_ok_eph, 200);
        let (c_rvk_deny, _, b_rvk_deny) = http_call(
            addr,
            "DELETE",
            "/interventions/delegations/tok-eph",
            Some(&tok_a),
            "",
        );
        assert_eq!(c_rvk_deny, 403, "{b_rvk_deny}");
        let (c_still_ok, _, _) = http_call(addr, "GET", "/interventions", Some(&tok_ephem), "");
        assert_eq!(c_still_ok, 200);

        // Non-admin Tenant A CANNOT revoke a device not present in Tenant A's workspace.
        let dev_gen_before = state
            .device_owner
            .grant_device("dev-b-only", "t_b::w_b", "bob");
        let (c_dev_deny, _, b_dev_deny) =
            http_call(addr, "DELETE", "/v1/devices/dev-b-only", Some(&tok_a), "");
        assert_eq!(c_dev_deny, 404, "{b_dev_deny}");
        let dev_gen_after = state
            .device_owner
            .grant_device("dev-b-only", "t_b::w_b", "bob");
        assert_eq!(
            dev_gen_after,
            dev_gen_before + 1,
            "unexpected extra generation bump (cross-tenant revoke happened)"
        );

        // Admin durable DELETE /interventions/delegations/{grant_id}
        let (c_rvk_deny, _, b_rvk_deny) = http_call(
            addr,
            "DELETE",
            "/interventions/delegations/tok-eph",
            Some(&tok_a),
            "",
        );
        assert_eq!(c_rvk_deny, 403, "{b_rvk_deny}");
        let (c_still_ok, _, _) = http_call(addr, "GET", "/interventions", Some(&tok_ephem), "");
        assert_eq!(c_still_ok, 200);

        // Non-admin Tenant A CANNOT revoke a device not present in Tenant A's workspace.
        let dev_gen_before = state
            .device_owner
            .grant_device("dev-b-only", "t_b::w_b", "bob");
        let (c_dev_deny, _, b_dev_deny) =
            http_call(addr, "DELETE", "/v1/devices/dev-b-only", Some(&tok_a), "");
        assert_eq!(c_dev_deny, 404, "{b_dev_deny}");
        let dev_gen_after = state
            .device_owner
            .grant_device("dev-b-only", "t_b::w_b", "bob");
        assert_eq!(
            dev_gen_after,
            dev_gen_before + 1,
            "unexpected extra generation bump (cross-tenant revoke happened)"
        );

        // Admin durable DELETE /interventions/delegations/{grant_id}
        let (c_rvk, _, b_rvk) = http_call(
            addr,
            "DELETE",
            "/interventions/delegations/tok-eph",
            Some(&tok_admin),
            "",
        );
        assert_eq!(c_rvk, 200, "{b_rvk}");
        let (c_after_rvk, _, _) = http_call(addr, "GET", "/interventions", Some(&tok_ephem), "");
        assert_eq!(c_after_rvk, 401);

        // ── W09: persistent owner-bound PluginHost + namespace isolation ─────
        let (c_pl, _, b_pl) = http_call(addr, "GET", "/v1/plugins", Some(&tok_a), "");
        assert_eq!(c_pl, 200, "{b_pl}");
        let j_pl: serde_json::Value = serde_json::from_str(&b_pl).unwrap();
        assert_eq!(j_pl["plugin_groups"].as_array().unwrap().len(), 41);
        assert_eq!(j_pl["installed"].as_array().unwrap().len(), 0);

        // Both tenants install the exact same package name without collision.
        let pkg_a_v1 =
            serde_json::json!({"bundle": make_bundle("shared_pkg", "1.0.0")}).to_string();
        let pkg_b_v1 =
            serde_json::json!({"bundle": make_bundle("shared_pkg", "1.0.0")}).to_string();
        let (c_ia, _, b_ia) = http_call(
            addr,
            "POST",
            "/api/plugins/install",
            Some(&tok_a),
            &pkg_a_v1,
        );
        let (c_ib, _, b_ib) = http_call(
            addr,
            "POST",
            "/api/plugins/install",
            Some(&tok_b),
            &pkg_b_v1,
        );
        assert_eq!(c_ia, 200, "{b_ia}");
        assert_eq!(c_ib, 200, "{b_ib}");
        let import_a_v1 = serde_json::from_str::<serde_json::Value>(&b_ia).unwrap()["import_id"]
            .as_str()
            .unwrap()
            .to_string();
        import_b_v1 = serde_json::from_str::<serde_json::Value>(&b_ib).unwrap()["import_id"]
            .as_str()
            .unwrap()
            .to_string();

        // Cross-tenant install & uninstall rejected with 403.
        let (c_xi, _, _) = http_call(
            addr,
            "POST",
            "/api/plugins/install",
            Some(&tok_a),
            &serde_json::json!({"namespace": "t_b", "bundle": make_bundle("evil", "1.0.0")})
                .to_string(),
        );
        assert_eq!(c_xi, 403);
        let (c_xu, _, _) = http_call(
            addr,
            "DELETE",
            "/api/plugins/uninstall",
            Some(&tok_a),
            &serde_json::json!({"name": "shared_pkg", "namespace": "t_b"}).to_string(),
        );
        assert_eq!(c_xu, 403);

        // Tenant A upgrades shared_pkg v1 -> v2; stale v1 import_id uninstall returns 409.
        let pkg_a_v2 =
            serde_json::json!({"bundle": make_bundle("shared_pkg", "2.0.0")}).to_string();
        let (c_ia2, _, b_ia2) = http_call(
            addr,
            "POST",
            "/api/plugins/install",
            Some(&tok_a),
            &pkg_a_v2,
        );
        assert_eq!(c_ia2, 200, "{b_ia2}");
        let import_a_v2 = serde_json::from_str::<serde_json::Value>(&b_ia2).unwrap()["import_id"]
            .as_str()
            .unwrap()
            .to_string();
        let (c_stale, _, b_stale) = http_call(
            addr,
            "DELETE",
            "/api/plugins/uninstall",
            Some(&tok_a),
            &serde_json::json!({"name": "shared_pkg", "import_id": import_a_v1}).to_string(),
        );
        assert_eq!(c_stale, 409, "{b_stale}");

        // Tenant A uninstalls v2; Tenant B's v1 remains intact!
        let (c_ua, _, b_ua) = http_call(
            addr,
            "DELETE",
            "/api/plugins/uninstall",
            Some(&tok_a),
            &serde_json::json!({"name": "shared_pkg", "import_id": import_a_v2}).to_string(),
        );
        assert_eq!(c_ua, 200, "{b_ua}");
        let (_, _, b_la) = http_call(addr, "GET", "/v1/plugins", Some(&tok_a), "");
        let (_, _, b_lb) = http_call(addr, "GET", "/v1/plugins", Some(&tok_b), "");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&b_la).unwrap()["installed"]
                .as_array()
                .unwrap()
                .len(),
            0
        );
        let lb_arr = serde_json::from_str::<serde_json::Value>(&b_lb).unwrap()["installed"]
            .as_array()
            .unwrap()
            .clone();
        assert_eq!(lb_arr.len(), 1);
        assert_eq!(lb_arr[0]["import_id"], import_b_v1);
        assert!(state
            .plugins
            .lock()
            .unwrap()
            .is_installed_in_namespace("shared_pkg", "t_b")
            .unwrap());
        assert!(!state
            .plugins
            .lock()
            .unwrap()
            .is_installed_in_namespace("shared_pkg", "t_a")
            .unwrap());

        // Install pkg_x (seq 3), pkg_y (seq 4), uninstall pkg_x so pkg_y must retain
        // its exact pre-restart import_id across replay (no seq reset drift).
        let (c_ix, _, b_ix) = http_call(
            addr,
            "POST",
            "/api/plugins/install",
            Some(&tok_a),
            &serde_json::json!({"bundle": make_bundle("pkg_x", "1.0.0")}).to_string(),
        );
        let (c_iy, _, b_iy) = http_call(
            addr,
            "POST",
            "/api/plugins/install",
            Some(&tok_a),
            &serde_json::json!({"bundle": make_bundle("pkg_y", "1.0.0")}).to_string(),
        );
        assert_eq!(c_ix, 200, "{b_ix}");
        assert_eq!(c_iy, 200, "{b_iy}");
        let import_x = serde_json::from_str::<serde_json::Value>(&b_ix).unwrap()["import_id"]
            .as_str()
            .unwrap()
            .to_string();
        import_a_keep = serde_json::from_str::<serde_json::Value>(&b_iy).unwrap()["import_id"]
            .as_str()
            .unwrap()
            .to_string();
        let (c_ux, _, b_ux) = http_call(
            addr,
            "DELETE",
            "/api/plugins/uninstall",
            Some(&tok_a),
            &serde_json::json!({"name": "pkg_x", "import_id": import_x}).to_string(),
        );
        assert_eq!(c_ux, 200, "{b_ux}");
    }

    // ── Restart persistence check (W06 session_history + W09 plugins + W08 revocation) ──
    {
        let auth2 = AuthService::new(secret);
        let docs2 = AtomicDocumentStore::open_or_create(dir.join("docs")).unwrap();
        let state2 = Arc::new(NodeServerState::try_new(auth2, docs2, dir.clone()).unwrap());
        let srv2 = NodeServer::bind("127.0.0.1:0", state2.clone()).unwrap();
        let addr2 = srv2.local_addr();

        // Revoked token remains revoked? Wait: auth_state persistence check if loaded.
        let tok_a2 = state2
            .auth
            .lock()
            .unwrap()
            .mint_bearer(&make_auth_claims("tok-a2", "t_a", "w_a", "alice", false))
            .unwrap();
        let tok_b2 = state2
            .auth
            .lock()
            .unwrap()
            .mint_bearer(&make_auth_claims("tok-b2", "t_b", "w_b", "bob", false))
            .unwrap();

        let (c_la, _, b_la) = http_call(addr2, "GET", "/v1/plugins", Some(&tok_a2), "");
        let (c_lb, _, b_lb) = http_call(addr2, "GET", "/v1/plugins", Some(&tok_b2), "");
        assert_eq!(c_la, 200, "{b_la}");
        assert_eq!(c_lb, 200, "{b_lb}");
        let la_after = serde_json::from_str::<serde_json::Value>(&b_la).unwrap()["installed"]
            .as_array()
            .unwrap()
            .clone();
        assert_eq!(la_after.len(), 1);
        assert_eq!(la_after[0]["package_name"], "pkg_y");
        assert_eq!(
            la_after[0]["import_id"], import_a_keep,
            "import_id drifted across restart replay"
        );
        // Wrong import_id returns 409; exact pre-restart import_id succeeds (200).
        let (c_bad_id, _, _) = http_call(
            addr2,
            "DELETE",
            "/api/plugins/uninstall",
            Some(&tok_a2),
            &serde_json::json!({"name": "pkg_y", "import_id": "import-pkg_y-1"}).to_string(),
        );
        assert_eq!(c_bad_id, 409);
        let (c_good_id, _, b_good_id) = http_call(
            addr2,
            "DELETE",
            "/api/plugins/uninstall",
            Some(&tok_a2),
            &serde_json::json!({"name": "pkg_y", "import_id": import_a_keep}).to_string(),
        );
        assert_eq!(c_good_id, 200, "{b_good_id}");
        let lb_after = serde_json::from_str::<serde_json::Value>(&b_lb).unwrap()["installed"]
            .as_array()
            .unwrap()
            .clone();
        assert_eq!(lb_after.len(), 1);
        assert_eq!(lb_after[0]["package_name"], "shared_pkg");
        assert_eq!(lb_after[0]["version"], "1.0.0");

        // Verify revoked delegation token remains revoked after restart.
        let (c_rvk2, _, b_rvk2) = http_call(addr2, "GET", "/interventions", Some(&tok_ephem), "");
        assert_eq!(c_rvk2, 401, "revoked token survived restart: {b_rvk2}");

        // Verify session_history survived restart by replaying turn 1 (session_turns stays 2).
        let chat_1 = serde_json::json!({
            "session_id": "sess-1",
            "messages": [
                {"role": "user", "content": "context alpha"},
                {"role": "user", "content": "tell me"}
            ]
        })
        .to_string();
        let (c_r, _, b_r) = http_call(
            addr2,
            "POST",
            "/v1/chat/completions",
            Some(&tok_a2),
            &chat_1,
        );
        assert_eq!(c_r, 200, "{b_r}");
        let jr: serde_json::Value = serde_json::from_str(&b_r).unwrap();
        assert_eq!(jr["session_turns"], 2);
    }

    let _ = std::fs::remove_dir_all(&dir);
}
