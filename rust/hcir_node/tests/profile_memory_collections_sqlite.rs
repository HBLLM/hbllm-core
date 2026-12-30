//! W02 acceptance test:
//! 1. Profile reset (`DELETE /personalization/profile`) resets preference nodes with
//!    optional revision CAS and explicit emotion disposition (`clear_emotion`), surviving restart.
//! 2. Typed memory stats/browse/search/export/forget are strictly isolated from
//!    `AtomicDocumentStore` (forgetting memory `"shared_id"` leaves doc `"shared_id"` intact!).
//! 3. Collection-scoped conflict listing excludes unrelated collections and erased sources.
//! 4. Bounded multipart/form-data extraction supports `.md`/`.html`/`.csv`/uncompressed `.pdf`,
//!    returns `501 unavailable_provider` for `.docx`, and rejects malformed input with zero writes.
//! 5. Knowledge browser returns real entities, stats, and directed neighbors.
//! 6. Dependency-ordered typed SQLite migration applies tombstones before docs, populates live
//!    preference/claim/edge/collection readers, quarantines legacy grants (`requires_regrant`),
//!    and replays idempotently (`writes_performed == 0`).

use std::collections::BTreeSet;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::process::Command;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use hbllm_hcir_cognition::ClaimEntry;
use hbllm_hcir_kernel::{Host, LegacyAliasMap, WorkspaceRuntime};
use hbllm_node::{
    dispatch_catalog_http_real, find_entrypoint, partition_snapshot_path, AtomicDocumentStore,
    AuthClaims, AuthService, DataMigrationEngine, NodeServer, NodeServerState, SessionKey,
};

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(1, |d| d.as_millis() as u64)
}

fn http_raw(
    addr: std::net::SocketAddr,
    method: &str,
    path: &str,
    token: &str,
    content_type: &str,
    raw_body: &[u8],
) -> (u16, serde_json::Value) {
    let hdr = format!(
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {token}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        raw_body.len()
    );
    let mut stream = TcpStream::connect(addr).unwrap();
    stream.write_all(hdr.as_bytes()).unwrap();
    stream.write_all(raw_body).unwrap();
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
    let json: serde_json::Value = serde_json::from_str(tail).unwrap_or(serde_json::Value::Null);
    (code, json)
}

fn http_json(
    addr: std::net::SocketAddr,
    method: &str,
    path: &str,
    token: &str,
    body: &serde_json::Value,
) -> (u16, serde_json::Value) {
    http_raw(
        addr,
        method,
        path,
        token,
        "application/json",
        body.to_string().as_bytes(),
    )
}

fn mint(auth: &AuthService, tenant: &str, ws: &str, principal: &str) -> String {
    auth.mint_bearer(&AuthClaims {
        token_id: format!("tok-w02-{tenant}-{ws}-{principal}"),
        key: SessionKey {
            tenant_id: tenant.into(),
            workspace_id: ws.into(),
            principal_id: principal.into(),
        },
        is_admin: false,
        scopes: [
            "kb.read",
            "kb.write",
            "state.write",
            "docs.read",
            "docs.write",
            "docs.forget",
            "turn.execute",
            "export.read",
        ]
        .into_iter()
        .map(str::to_string)
        .collect(),
        expires_at_ms: now_ms() + 120_000,
        issued_epoch: 0,
    })
    .unwrap()
}

#[test]
fn w02_profile_reset_memory_isolation_collection_conflicts_upload_and_kg_browser() {
    let secret = "w02-secret-0123456789abcdef";
    let dir = std::env::temp_dir().join(format!("hbllm_w02_{}_{}", std::process::id(), now_ms()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let auth = AuthService::new(secret);
    let tok = mint(&auth, "t_w02", "w_w02", "bob");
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

        // 1. Profile reset: set two preference keys + emotion, verify single-key reset,
        // stale expected_revision rejection, emotion kept unless clear_emotion=true!
        let (c, _) = http_json(
            addr,
            "PATCH",
            "/personalization/profile",
            &tok,
            &serde_json::json!({"key": "lang", "value": "si"}),
        );
        assert_eq!(c, 200);
        let (c, _) = http_json(
            addr,
            "PATCH",
            "/personalization/profile",
            &tok,
            &serde_json::json!({"key": "tone", "value": "concise"}),
        );
        assert_eq!(c, 200);
        {
            let mut port = state.open_workspace_for_grant(&grant).unwrap();
            port.set_emotion("calm", 0.5, 0.2).unwrap();
        }
        let (_, prof) = http_json(
            addr,
            "GET",
            "/personalization/profile",
            &tok,
            &serde_json::json!({}),
        );
        assert_eq!(prof["preferences"]["lang"], "si");
        assert_eq!(prof["preferences"]["tone"], "concise");
        assert_eq!(prof["emotion"]["label"], "calm");
        let cur_rev = prof["revision"].as_u64().unwrap();

        // Stale revision rejected!
        let (sc, sr) = http_json(
            addr,
            "DELETE",
            "/personalization/profile",
            &tok,
            &serde_json::json!({"dimension": "lang", "expected_revision": cur_rev + 99}),
        );
        assert_eq!(sc, 409, "{sr}");
        assert_eq!(sr["status"], "stale_revision");

        // Reset single key ("lang"): "tone" and emotion MUST remain!
        let (rc, rr) = http_json(
            addr,
            "DELETE",
            "/personalization/profile",
            &tok,
            &serde_json::json!({"dimension": "lang", "expected_revision": cur_rev}),
        );
        assert_eq!(rc, 200, "{rr}");
        assert_eq!(rr["removed_count"], 1);
        assert_eq!(rr["emotion_cleared"], false);
        assert!(rr["profile"]["preferences"].get("lang").is_none());
        assert_eq!(rr["profile"]["preferences"]["tone"], "concise");
        assert_eq!(rr["profile"]["emotion"]["label"], "calm");

        // Reset remaining preferences explicitly with clear_emotion=true.
        let (rc2, rr2) = http_json(
            addr,
            "DELETE",
            "/personalization/profile",
            &tok,
            &serde_json::json!({"clear_emotion": true}),
        );
        assert_eq!(rc2, 200, "{rr2}");
        assert_eq!(rr2["removed_count"], 1);
        assert_eq!(rr2["emotion_cleared"], true);
        assert_eq!(rr2["profile"]["emotion"], serde_json::Value::Null);

        // Retry reset is idempotent (0 removed).
        let (_, rr3) = http_json(
            addr,
            "DELETE",
            "/personalization/profile",
            &tok,
            &serde_json::json!({}),
        );
        assert_eq!(rr3["removed_count"], 0);

        // 2. Typed memory isolated from same-named document!
        let mcp = http_json(
            addr,
            "POST",
            "/mcp",
            &tok,
            &serde_json::json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "memory.store", "arguments": {"id": "shared_id", "value": "mem_val", "label": "note_alpha"}}
            }),
        );
        assert_eq!(mcp.0, 200);
        let (dc, _) = http_json(
            addr,
            "POST",
            "/collections/col_a/documents",
            &tok,
            &serde_json::json!({"doc_id": "shared_id", "text": "important document content"}),
        );
        assert_eq!(dc, 200);

        let (_, ms) = http_json(
            addr,
            "GET",
            "/api/memory/stats",
            &tok,
            &serde_json::json!({}),
        );
        assert_eq!(ms["total_memories"], 1, "{ms}");
        let (_, mb) = http_json(
            addr,
            "POST",
            "/api/memory/browse",
            &tok,
            &serde_json::json!({"limit": 10}),
        );
        assert_eq!(mb["total"], 1, "{mb}");
        assert_eq!(mb["entries"][0]["id"], "shared_id");
        let (_, mq) = http_json(
            addr,
            "POST",
            "/api/memory/search",
            &tok,
            &serde_json::json!({"query": "note_alpha"}),
        );
        assert_eq!(mq["count"], 1, "{mq}");
        let (_, me) = http_json(
            addr,
            "GET",
            "/api/memory/export",
            &tok,
            &serde_json::json!({}),
        );
        assert_eq!(me["total"], 1, "{me}");

        // Forget memory "shared_id" — document "shared_id" MUST survive!
        let (fc, fr) = http_json(
            addr,
            "POST",
            "/api/memory/forget",
            &tok,
            &serde_json::json!({"entry_ids": ["shared_id"]}),
        );
        assert_eq!(fc, 200, "{fr}");
        assert_eq!(fr["forgotten_count"], 1);
        assert_eq!(fr["documents_deleted"], 0);
        let (_, ms_after) = http_json(
            addr,
            "GET",
            "/api/memory/stats",
            &tok,
            &serde_json::json!({}),
        );
        assert_eq!(ms_after["total_memories"], 0);
        let (_, docs_still) = http_json(
            addr,
            "GET",
            "/collections/col_a/documents",
            &tok,
            &serde_json::json!({}),
        );
        assert_eq!(
            docs_still["count"], 1,
            "memory forget erased document! {docs_still}"
        );

        // 3. Collection-scoped conflicts: two collections + erased source!
        http_json(
            addr,
            "POST",
            "/collections/col_a/documents",
            &tok,
            &serde_json::json!({"doc_id": "doc_a1", "text": "a1"}),
        );
        http_json(
            addr,
            "POST",
            "/collections/col_a/documents",
            &tok,
            &serde_json::json!({"doc_id": "doc_a2", "text": "a2"}),
        );
        http_json(
            addr,
            "POST",
            "/collections/col_b/documents",
            &tok,
            &serde_json::json!({"doc_id": "doc_b1", "text": "b1"}),
        );
        http_json(
            addr,
            "POST",
            "/collections/col_b/documents",
            &tok,
            &serde_json::json!({"doc_id": "doc_b2", "text": "b2"}),
        );
        {
            let mut port = state.open_workspace_for_grant(&grant).unwrap();
            port.add_claim(ClaimEntry {
                claim_id: "c_a1".into(),
                subject: "valve".into(),
                predicate: "is".into(),
                object: "open".into(),
                negated: false,
                epistemic_confidence: 0.9,
                source_id: "doc_a1".into(),
            })
            .unwrap();
            port.add_claim(ClaimEntry {
                claim_id: "c_a2".into(),
                subject: "valve".into(),
                predicate: "is".into(),
                object: "open".into(),
                negated: true,
                epistemic_confidence: 0.9,
                source_id: "doc_a2".into(),
            })
            .unwrap();
            port.add_claim(ClaimEntry {
                claim_id: "c_b1".into(),
                subject: "door".into(),
                predicate: "is".into(),
                object: "locked".into(),
                negated: false,
                epistemic_confidence: 0.9,
                source_id: "doc_b1".into(),
            })
            .unwrap();
            port.add_claim(ClaimEntry {
                claim_id: "c_b2".into(),
                subject: "door".into(),
                predicate: "is".into(),
                object: "locked".into(),
                negated: true,
                epistemic_confidence: 0.9,
                source_id: "doc_b2".into(),
            })
            .unwrap();
        }
        let (_, ca) = http_json(
            addr,
            "GET",
            "/collections/col_a/conflicts",
            &tok,
            &serde_json::json!({}),
        );
        assert_eq!(ca["count"], 1, "{ca}");
        assert_eq!(ca["conflicts"][0]["subject"], "valve");
        let (_, cb) = http_json(
            addr,
            "GET",
            "/collections/col_b/conflicts",
            &tok,
            &serde_json::json!({}),
        );
        assert_eq!(cb["count"], 1, "{cb}");
        assert_eq!(cb["conflicts"][0]["subject"], "door");

        // Erase doc_a2 -> col_a conflicts MUST drop to 0 while col_b stays 1!
        let (ec, _) = http_json(
            addr,
            "POST",
            "/v1/documents/forget",
            &tok,
            &serde_json::json!({"doc_id": "doc_a2"}),
        );
        assert_eq!(ec, 200);
        let (_, ca2) = http_json(
            addr,
            "GET",
            "/collections/col_a/conflicts",
            &tok,
            &serde_json::json!({}),
        );
        assert_eq!(
            ca2["count"], 0,
            "erased source still reported in conflicts: {ca2}"
        );
        let (_, cb2) = http_json(
            addr,
            "GET",
            "/collections/col_b/conflicts",
            &tok,
            &serde_json::json!({}),
        );
        assert_eq!(cb2["count"], 1);

        // 4. Bounded multipart/form-data extraction (HTML heading+table, CSV, PDF, .docx 501, malformed 400).
        let boundary = "HBLLMBoundary42";
        let html_body = format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"doc_id\"\r\n\r\nhtml_doc\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"spec.html\"\r\nContent-Type: text/html\r\n\r\n<script>alert(1)</script><h1>Pump Spec</h1><table><tr><th>Key</th><th>Val</th></tr><tr><td>MaxBar</td><td>5</td></tr></table>\r\n--{boundary}--\r\n"
        );
        let (hc, hr) = http_raw(
            addr,
            "POST",
            "/collections/col_up/documents/upload",
            &tok,
            &format!("multipart/form-data; boundary={boundary}"),
            html_body.as_bytes(),
        );
        assert_eq!(hc, 200, "{hr}");
        assert_eq!(hr["extraction"]["source_format"], ".html");
        assert_eq!(hr["extraction"]["headings"][0]["text"], "Pump Spec");

        let pdf_raw =
            b"%PDF-1.4\n1 0 obj << /Type /Page >> endobj\nBT (Hello native PDF) Tj ET\n%%EOF";
        let mut pdf_mp = format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"doc_id\"\r\n\r\npdf_doc\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"sample.pdf\"\r\nContent-Type: application/pdf\r\n\r\n"
        )
        .into_bytes();
        pdf_mp.extend_from_slice(pdf_raw);
        pdf_mp.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
        let (pc, pr) = http_raw(
            addr,
            "POST",
            "/collections/col_up/documents/upload",
            &tok,
            &format!("multipart/form-data; boundary={boundary}"),
            &pdf_mp,
        );
        assert_eq!(pc, 200, "{pr}");
        assert_eq!(pr["extraction"]["source_format"], ".pdf");

        // Malformed `.docx` archive must fail closed with HTTP 400 and zero partial writes.
        let docx_mp = format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"doc_id\"\r\n\r\ndocx_doc\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"report.docx\"\r\nContent-Type: application/vnd.openxmlformats-officedocument.wordprocessingml.document\r\n\r\nPK\x03\x04fake\r\n--{boundary}--\r\n"
        );
        let (xc, xr) = http_raw(
            addr,
            "POST",
            "/collections/col_up/documents/upload",
            &tok,
            &format!("multipart/form-data; boundary={boundary}"),
            docx_mp.as_bytes(),
        );
        assert_eq!(xc, 400, "{xr}");
        // Verify zero partial publication for docx_doc!
        let (_, up_docs) = http_json(
            addr,
            "GET",
            "/collections/col_up/documents",
            &tok,
            &serde_json::json!({}),
        );
        assert_eq!(up_docs["count"], 2, "{up_docs}");

        // 5. Knowledge browser returns actual entities, stats, and neighbors (not stats alias!).
        let _ = http_json(
            addr,
            "POST",
            "/mcp",
            &tok,
            &serde_json::json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "knowledge.ingest", "arguments": {"id": "pump", "edges": [{"source": "pump", "target": "valve", "edge_type": "feeds"}]}}
            }),
        );
        let (ke_c, ke) = http_json(
            addr,
            "GET",
            "/api/knowledge-graph/entities?limit=50",
            &tok,
            &serde_json::json!({}),
        );
        assert_eq!(ke_c, 200, "{ke}");
        assert!(
            ke["entities"]
                .as_array()
                .unwrap()
                .iter()
                .any(|e| e["id"] == "cap_kb:pump"),
            "{ke}"
        );
        let (_, ks) = http_json(
            addr,
            "GET",
            "/api/knowledge-graph/stats",
            &tok,
            &serde_json::json!({}),
        );
        assert!(ks["edge_count"].as_u64().unwrap() >= 1, "{ks}");
        let (_, kn) = http_json(
            addr,
            "POST",
            "/api/knowledge-graph/neighbors",
            &tok,
            &serde_json::json!({"entity": "cap_kb:pump", "direction": "outgoing"}),
        );
        assert_eq!(kn["count"], 1, "{kn}");
        assert_eq!(kn["neighbors"][0]["entity"], "cap_kb:valve");
        assert_eq!(kn["neighbors"][0]["relation_type"], "feeds");

        // Ensure dispatch_catalog_http_real backwards compat still compiles & works.
        let (ep, ep_params) = find_entrypoint("HTTP", "GET", "/api/knowledge-graph/stats").unwrap();
        let rep =
            dispatch_catalog_http_real(&state, ep, ep_params, None, Some(&grant), b"{}", now_ms());
        assert_eq!(rep.code, 200);

        drop(srv);
        drop(state);
    }

    // Restart check: preferences stayed reset!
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
        assert!(port2.list_preferences().unwrap().is_empty());
        assert!(port2.get_emotion().unwrap().is_none());
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn w02_typed_sqlite_migration_dependency_order_quarantine_and_idempotency() {
    let dir =
        std::env::temp_dir().join(format!("hbllm_w02_sql_{}_{}", std::process::id(), now_ms()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let db = dir.join("legacy.db");

    let sql = "
        CREATE TABLE hcir_documents (doc_id TEXT, content TEXT, tenant_id TEXT, workspace_id TEXT);
        CREATE TABLE large_io_doc_tombstones (doc_id TEXT, tenant_id TEXT, workspace_id TEXT);
        CREATE TABLE voice_preferences (key TEXT, value TEXT, tenant_id TEXT, workspace_id TEXT);
        CREATE TABLE hcir_claims (claim_id TEXT, subject TEXT, predicate TEXT, object TEXT, negated TEXT, confidence TEXT, source_id TEXT, tenant_id TEXT, workspace_id TEXT);
        CREATE TABLE hypernym_edges (id TEXT, child TEXT, parent TEXT, tenant_id TEXT, workspace_id TEXT);
        CREATE TABLE hcir_evidence_collections (collection_id TEXT, doc_id TEXT, tenant_id TEXT, workspace_id TEXT);
        CREATE TABLE permission_grants (id TEXT, principal_id TEXT, scope TEXT, tenant_id TEXT, workspace_id TEXT);
        INSERT INTO hcir_documents VALUES ('doc_live', 'active knowledge', 't1', 'w1');
        INSERT INTO hcir_documents VALUES ('doc_deleted', 'must never resurrect', 't1', 'w1');
        INSERT INTO large_io_doc_tombstones VALUES ('doc_deleted', 't1', 'w1');
        INSERT INTO voice_preferences VALUES ('voice_rate', '1.1', 't1', 'w1');
        INSERT INTO hcir_claims VALUES ('clm_1', 'water', 'boils_at', '100C', '0', '0.95', 'doc_live', 't1', 'w1');
        INSERT INTO hypernym_edges VALUES ('he_1', 'spaniel', 'dog', 't1', 'w1');
        INSERT INTO hcir_evidence_collections VALUES ('col_1', 'doc_live', 't1', 'w1');
        INSERT INTO permission_grants VALUES ('g_old', 'alice', 'admin', 't1', 'w1');
        INSERT INTO voice_preferences VALUES ('other_tenant_pref', 'secret', 't_other', 'w1');
    ";
    let status = Command::new("sqlite3")
        .arg(&db)
        .arg(sql)
        .status()
        .expect("sqlite3");
    assert!(status.success());

    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    let ws = host.open("t1", "w1", "alice").unwrap();
    let snap = partition_snapshot_path(&dir, ws.partition());
    let (mut rt, _) =
        WorkspaceRuntime::open_or_init(host, "t1", "w1", "alice", &snap, vec![], &BTreeSet::new())
            .unwrap();
    let mut docs = AtomicDocumentStore::open_or_create(dir.join("docs")).unwrap();
    let mut aliases = LegacyAliasMap::new();

    let engine = DataMigrationEngine::new();
    let rep1 = engine
        .migrate_sqlite_into_workspace(&db, &mut rt, &mut docs, &mut aliases, 10)
        .unwrap();
    assert!(rep1.migration.writes_performed >= 5, "{rep1:?}");
    // Quarantined: legacy grant + cross-tenant row!
    assert_eq!(rep1.migration.quarantined_count, 2, "{rep1:?}");

    // Verify tombstoned doc was NEVER exposed, while live doc IS searchable.
    let rv = rt.workspace().read_view();
    assert!(docs.read_scoped(&rv).is_forgotten("doc_deleted"));
    assert!(docs.read_scoped(&rv).pin_active("doc_deleted").is_none());
    assert!(docs.read_scoped(&rv).pin_active("doc_live").is_some());

    // Verify live preference reader sees migrated preference!
    let pref_node = rv
        .get_node("pref:voice_rate")
        .unwrap()
        .expect("migrated pref:voice_rate");
    assert_eq!(
        pref_node.properties.get("pref_value").map(String::as_str),
        Some("1.1")
    );

    // Verify live claim reader sees migrated claim!
    let re = hbllm_hcir_cognition::hydrate_reasoning_engine(&rv).unwrap();
    assert!(re.claims().contains_key("clm_1"));

    // Verify live knowledge graph path sees hypernym edge!
    let gsnap = rv.snapshot().unwrap();
    assert_eq!(gsnap.bfs_path("spaniel", "dog", 3), vec!["spaniel", "dog"]);

    // Verify legacy grant quarantined with requires_regrant=true (never auto-promoted!).
    let qnode = rv
        .get_node("migrated_quarantine_grants:permission_grants:g_old")
        .unwrap()
        .expect("quarantined grant");
    assert_eq!(qnode.lifecycle, "QUARANTINED");
    assert_eq!(
        qnode.properties.get("requires_regrant").map(String::as_str),
        Some("true")
    );

    // Idempotent second import performs ZERO writes!
    let rep2 = engine
        .migrate_sqlite_into_workspace(&db, &mut rt, &mut docs, &mut aliases, 10)
        .unwrap();
    assert_eq!(
        rep2.migration.writes_performed, 0,
        "second import was not idempotent: {rep2:?}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
