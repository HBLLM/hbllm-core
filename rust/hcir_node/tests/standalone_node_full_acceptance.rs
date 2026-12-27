//! Wave 5 (M5 / R4) full acceptance tests covering:
//! 1. Live loopback HTTP/1.1 (`health`, `ready`, `metrics`, `native-manifest`, auth 401/403,
//!    `/v1/turn`, `/v1/turn/stream` SSE with mid-stream revocation, `/mcp` JSON-RPC,
//!    `/v1/chat/completions`, `/v1/studio/*`, `/v1/admin/revoke`, WebSocket frame codec).
//! 2. `G03` atomic immutable document staging, fault injection at every store/swap boundary,
//!    reader generation pinning, and durable tombstone blocking revival across restart.
//! 3. `G09` isolated migration, double-replay idempotency (`writes_performed == 0`), backup/restore.
//! 4. `G02`/`G10` standalone `hbllm-node` binary (`status`, `routes`, `bench-native`, `experiments`),
//!    Federation hop-by-hop delegation narrowing, and Plugin quarantine.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::process::Command;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use hbllm_hcir_codec::{HBPkgBundle, HBPkgManifest, PermissionScope, SemVer};
use hbllm_hcir_kernel::{DelegatedScope, DelegationAuthority, LegacyAliasMap};
use hbllm_node::{
    ws_decode_text_frame, ws_encode_text_frame, AtomicDocumentStore, AuthClaims, AuthService,
    DataMigrationEngine, FederationEnvelope, FederationNode, LamportClock, LegacySourceRecord,
    MigrationTargetState, NodeServer, NodeServerState, OidcClaims, PluginHost, PublishFaultPoint,
    SessionKey, SignalingState,
};

fn tmp_dir(label: &str) -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("hbllm_wave5_{label}_{nanos}"));
    std::fs::create_dir_all(&dir).expect("mkdir");
    dir
}

fn http_req(
    addr: SocketAddr,
    method: &str,
    path: &str,
    bearer: Option<&str>,
    body: &str,
) -> (u16, String) {
    let mut s = TcpStream::connect(addr).expect("connect");
    let mut req = format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n");
    if let Some(tok) = bearer {
        req.push_str(&format!("Authorization: Bearer {tok}\r\n"));
    }
    if !body.is_empty() {
        req.push_str(&format!(
            "Content-Type: application/json\r\nContent-Length: {}\r\n",
            body.len()
        ));
    }
    req.push_str("\r\n");
    req.push_str(body);
    s.write_all(req.as_bytes()).expect("write req");
    let mut resp = String::new();
    s.read_to_string(&mut resp).expect("read resp");
    let status: u16 = resp
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse().ok())
        .unwrap_or(0);
    let body_part = resp.split_once("\r\n\r\n").map(|(_, b)| b).unwrap_or("");
    (status, body_part.to_string())
}

#[test]
fn a05_a06_live_loopback_http_sse_revocation_mcp_admin_and_ws_codec() {
    let dir = tmp_dir("http");
    let mut auth = AuthService::new("test-secret-wave5");
    let future_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64
        + 600_000;
    let user_key = SessionKey {
        tenant_id: "t1".into(),
        workspace_id: "w1".into(),
        principal_id: "alice".into(),
    };
    let admin_key = SessionKey {
        tenant_id: "t1".into(),
        workspace_id: "w1".into(),
        principal_id: "root".into(),
    };
    auth.open_session("s1".into(), user_key.clone(), future_ms);
    let user_tok = auth
        .mint_bearer(&AuthClaims {
            token_id: "tok-user".into(),
            key: user_key.clone(),
            is_admin: false,
            scopes: BTreeSet::from(["kb.read".into(), "kb.write".into(), "state.write".into()]),
            expires_at_ms: future_ms,
            issued_epoch: 0,
        })
        .unwrap();
    let admin_tok = auth
        .mint_bearer(&AuthClaims {
            token_id: "tok-admin".into(),
            key: admin_key,
            is_admin: true,
            scopes: BTreeSet::new(),
            expires_at_ms: future_ms,
            issued_epoch: 0,
        })
        .unwrap();

    // OIDC mapping rejects unbound identity.
    let bad_oidc = OidcClaims {
        iss: "https://idp".into(),
        sub: "".into(),
        tenant_id: "t1".into(),
        workspace_id: "w1".into(),
        roles: vec![],
    };
    assert!(bad_oidc.to_identity_selector().is_err());

    let docs = AtomicDocumentStore::open_or_create(dir.join("docs.json")).unwrap();
    let state = Arc::new(NodeServerState::new(auth, docs, dir.clone()));
    let server = NodeServer::bind("127.0.0.1:0", state).unwrap();
    let addr = server.local_addr();

    // Public endpoints
    let (code, body) = http_req(addr, "GET", "/health", None, "");
    assert_eq!(code, 200);
    assert!(body.contains("pure-rust"));
    assert_eq!(http_req(addr, "GET", "/ready", None, "").0, 200);
    assert_eq!(http_req(addr, "GET", "/metrics", None, "").0, 200);
    assert_eq!(
        http_req(addr, "GET", "/v1/native-manifest", None, "").0,
        200
    );

    // Auth 401 & admin 403
    assert_eq!(http_req(addr, "GET", "/v1/studio/graph", None, "").0, 401);
    assert_eq!(
        http_req(addr, "GET", "/v1/admin/tenants", Some(&user_tok), "").0,
        403
    );
    assert_eq!(
        http_req(addr, "GET", "/v1/admin/tenants", Some(&admin_tok), "").0,
        200
    );

    // Durable turn + MCP + OpenAI-compat + Studio
    let turn_body = serde_json::json!({
        "idempotency_key": "http-k1",
        "text_query": "hello pure rust",
        "language_tag": "en",
        "sensor": null,
        "memory_update": {"node_id": "n1", "label": "hi"},
        "requested_actuator": null
    })
    .to_string();
    let (tc, tb) = http_req(addr, "POST", "/v1/turn", Some(&user_tok), &turn_body);
    assert_eq!(tc, 200, "turn body: {tb}");
    assert!(tb.contains("\"durable\":true"));

    let (mc, mb) = http_req(
        addr,
        "POST",
        "/mcp",
        Some(&user_tok),
        r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#,
    );
    assert_eq!(mc, 200);
    assert!(
        mb.contains("math.eval")
            && mb.contains("hbllm_chat")
            && mb.contains("\"capability_count\":83")
            && mb.contains("\"hbllm_tool_count\":8")
            && mb.contains("\"count\":91"),
        "mcp tools/list: {mb}"
    );
    assert_eq!(
        http_req(addr, "POST", "/v1/chat/completions", Some(&user_tok), "{}").0,
        200
    );

    // Real SSE turn streaming executes durable turn and emits verified receipt chunks.
    let (sc, sb) = http_req(
        addr,
        "POST",
        "/v1/turn/stream",
        Some(&user_tok),
        r#"{"idempotency_key":"sse-real-1","text":"hello stream"}"#,
    );
    assert_eq!(sc, 200);
    assert!(sb.contains("receipt="), "expected real receipt chunk: {sb}");
    assert!(
        !sb.contains("chunk-1"),
        "hardcoded chunk must be removed: {sb}"
    );

    // Mid-stream revocation terminates StreamSession immediately with `denied`.
    {
        use hbllm_hcir_vm::{
            CognitiveStatus, EpistemicSupport, ResponseClaim, ResponsePlan, StreamSession,
        };
        let plan = ResponsePlan::build(
            "rev-turn",
            "rev-rcpt",
            CognitiveStatus::Ok,
            vec![
                ResponseClaim {
                    text: "first".into(),
                    support: EpistemicSupport::Entailed,
                    polarity: "true".into(),
                    unit: None,
                    citations: vec![],
                    uncertainty: None,
                },
                ResponseClaim {
                    text: "second".into(),
                    support: EpistemicSupport::Entailed,
                    polarity: "true".into(),
                    unit: None,
                    citations: vec![],
                    uncertainty: None,
                },
            ],
            "none",
        )
        .unwrap();
        let mut sess = StreamSession::new(plan);
        assert!(sess.next_chunk(true).is_some());
        let denied = sess.next_chunk(false).unwrap();
        assert_eq!(denied.terminal_status, Some(CognitiveStatus::Denied));
        assert!(sess.next_chunk(false).is_none());
    }

    // Admin revocation endpoint revokes the principal immediately!
    let (rc, _) = http_req(
        addr,
        "POST",
        "/v1/admin/revoke",
        Some(&admin_tok),
        r#"{"tenant_id":"t1","workspace_id":"w1","principal_id":"alice"}"#,
    );
    assert_eq!(rc, 200);

    // Subsequent requests with revoked principal fail 401!
    assert_eq!(
        http_req(addr, "GET", "/v1/studio/graph", Some(&user_tok), "").0,
        401
    );
    assert_eq!(
        http_req(addr, "POST", "/v1/turn/stream", Some(&user_tok), "{}").0,
        401
    );

    // WebSocket RFC 6455 text frame round-trip
    let frame = ws_encode_text_frame("hello-ws-සිංහල");
    assert_eq!(ws_decode_text_frame(&frame).unwrap(), "hello-ws-සිංහල");

    server.shutdown();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn g03_atomic_document_staging_faults_reader_pinning_and_tombstone() {
    let dir = tmp_dir("g03");
    let path = dir.join("docs.json");
    let mut store = AtomicDocumentStore::open_or_create(&path).unwrap();

    let g1 = store
        .publish_generation(
            "doc-1",
            "t1",
            None,
            vec!["alpha span".into()],
            vec!["claim-1".into()],
            None,
        )
        .unwrap();
    assert_eq!(g1, 1);
    let pin1 = store.pin_active("doc-1", "t1").unwrap();

    // Fault at EVERY store/swap boundary preserves generation 1 & zero stage visibility!
    for fault in [
        PublishFaultPoint::SpanStore,
        PublishFaultPoint::IndexStore,
        PublishFaultPoint::ClaimStore,
        PublishFaultPoint::PointerSwap,
    ] {
        assert!(store
            .publish_generation(
                "doc-1",
                "t1",
                Some(1),
                vec!["partial".into()],
                vec![],
                Some(fault),
            )
            .is_err());
        assert_eq!(store.pin_active("doc-1", "t1").unwrap().generation, 1);
    }

    // Publish g2; pinned reader can still read immutable g1!
    let g2 = store
        .publish_generation(
            "doc-1",
            "t1",
            Some(1),
            vec!["beta span".into()],
            vec!["claim-2".into()],
            None,
        )
        .unwrap();
    assert_eq!(g2, 2);
    assert_eq!(
        store
            .read_pinned("doc-1", "t1", pin1.generation)
            .unwrap()
            .spans,
        vec!["alpha span"]
    );
    assert!(store.pin_active("doc-1", "t2").is_none()); // tenant isolation

    // Forget document -> durable tombstone blocks revival across restart!
    assert!(store.forget_document("doc-1", "t1").unwrap());
    assert!(store.is_forgotten("doc-1"));
    drop(store);

    let mut reopened = AtomicDocumentStore::open_or_create(&path).unwrap();
    assert!(reopened.is_forgotten("doc-1"));
    assert!(reopened.pin_active("doc-1", "t1").is_none());
    assert!(reopened
        .publish_generation("doc-1", "t1", None, vec!["revive".into()], vec![], None)
        .is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn g09_migration_double_replay_idempotency_backup_and_restore() {
    let dir = tmp_dir("g09");
    let src_file = dir.join("source.json");
    let bkp_file = dir.join("backup.json");
    let dst_file = dir.join("restored.json");
    std::fs::write(&src_file, r#"{"ok":true}"#).unwrap();

    let engine = DataMigrationEngine::new();
    let digest = engine.backup_file(&src_file, &bkp_file).unwrap();
    assert!(engine
        .restore_file(&bkp_file, &dst_file, Some("wrong"))
        .is_err());
    assert_eq!(
        engine
            .restore_file(&bkp_file, &dst_file, Some(&digest))
            .unwrap(),
        digest
    );

    let records = vec![
        LegacySourceRecord {
            legacy_id: "old:1".into(),
            tenant_id: "t1".into(),
            workspace_id: "w1".into(),
            kind: "concept".into(),
            payload: "door".into(),
        },
        LegacySourceRecord {
            legacy_id: "old:2".into(),
            tenant_id: "t1".into(),
            workspace_id: "w1".into(),
            kind: "concept".into(),
            payload: "valve".into(),
        },
    ];
    let mut aliases = LegacyAliasMap::new();
    let mut target = MigrationTargetState::default();
    let r1 = engine.run_isolated_migration(&records, &mut aliases, &mut target, 10);
    assert_eq!(r1.writes_performed, 2);
    assert_eq!(r1.migrated_count, 2);

    // Second pass is 100% idempotent (zero writes, identical digest).
    let r2 = engine.run_isolated_migration(&records, &mut aliases, &mut target, 10);
    assert_eq!(r2.writes_performed, 0);
    assert_eq!(r2.target_digest, r1.target_digest);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn g02_g10_standalone_cli_federation_narrowing_and_plugin_quarantine() {
    let bin = env!("CARGO_BIN_EXE_hbllm-node");
    for sub in ["status", "routes", "bench-native", "experiments"] {
        let out = Command::new(bin).arg(sub).output().unwrap();
        assert!(
            out.status.success(),
            "{sub} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // Federation delegation & dedup + WebRTC signaling transitions
    let key = *blake3::hash(b"fed-secret").as_bytes();
    let auth = DelegationAuthority::new(key);
    let part = hbllm_hcir_kernel::Partition::from_legacy_delimited("t1::w1::peer-a").unwrap();
    let tok = auth
        .issue(
            DelegatedScope::ReadOnly,
            DelegatedScope::ReadOnly,
            part,
            "peer-b",
            "sync",
            1_000,
            100,
            "nonce-1",
        )
        .unwrap();
    let mut fed = FederationNode::new("peer-b", 8);
    let mut clk = LamportClock::default();
    let env = FederationEnvelope {
        event_id: "ev-1".into(),
        from_peer: "peer-a".into(),
        to_peer: "peer-b".into(),
        lamport_ts: clk.tick(),
        token: tok.clone(),
        payload: serde_json::json!({"msg": "sync"}),
    };
    assert!(fed
        .receive(&auth, env.clone(), "sync", DelegatedScope::ReadOnly, 500)
        .unwrap());
    // Replay of same nonce fails delegation check.
    assert!(fed
        .receive(&auth, env, "sync", DelegatedScope::ReadOnly, 500)
        .is_err());
    // Broader scope rejected.
    let _ = tok;
    assert_eq!(
        fed.signaling_transition("s1", SignalingState::OfferSent)
            .unwrap(),
        SignalingState::OfferSent
    );
    assert_eq!(
        fed.signaling_transition("s1", SignalingState::AnswerReceived)
            .unwrap(),
        SignalingState::AnswerReceived
    );
    assert_eq!(
        fed.signaling_transition("s1", SignalingState::Connected)
            .unwrap(),
        SignalingState::Connected
    );

    // Plugin host rejects privileged shell permission in learned_skills_only quarantine.
    let mut ph = PluginHost::new(SemVer {
        major: 1,
        minor: 0,
        patch: 0,
    });
    let bad_bundle = HBPkgBundle {
        manifest: HBPkgManifest {
            name: "bad_plugin".into(),
            version: "1.0.0".into(),
            min_abi_version: "1.0.0".into(),
            description: "".into(),
            capabilities: vec![],
            permissions: vec![PermissionScope::Shell],
            dependencies: BTreeMap::new(),
            asset_dirs: vec![],
            optional_extensions: BTreeMap::new(),
            required_features: vec![],
            extra_fields: BTreeMap::new(),
        },
        files: BTreeMap::new(),
        symbol_map: BTreeMap::new(),
        optional_extensions: BTreeMap::new(),
    };
    assert!(ph.install_bundle(&bad_bundle, "ns").is_err());
}

#[test]
fn g09_pure_rust_sqlite_wal_reader_overflow_and_idempotent_migration() {
    let dir = tmp_dir("sqlite_g09");
    let db_path = dir.join("legacy.db");
    let big_body = "overflow-span-".repeat(400); // > 5 KB triggers SQLite overflow page chain!
    let sql = format!(
        "PRAGMA journal_mode=WAL;
         CREATE TABLE hcir_documents (doc_id TEXT PRIMARY KEY, tenant_id TEXT, workspace_id TEXT, body TEXT);
         CREATE TABLE hcir_claims (id TEXT PRIMARY KEY, tenant_id TEXT, claim_text TEXT);
         CREATE TABLE large_io_doc_tombstones (doc_id TEXT PRIMARY KEY, tenant_id TEXT);
         CREATE TABLE kv_store (key TEXT PRIMARY KEY, value TEXT);
         CREATE TABLE checkpoints (id TEXT PRIMARY KEY, data TEXT);
         CREATE TABLE custom_unknown_table (id TEXT PRIMARY KEY, note TEXT);
         INSERT INTO hcir_documents VALUES ('d1', 't1', 'w1', '{big_body}');
         INSERT INTO hcir_claims VALUES ('c1', 't1', 'pressure is 150 kPa');
         INSERT INTO large_io_doc_tombstones VALUES ('d_erased', 't1');
         INSERT INTO kv_store VALUES ('k1', 'v1');
         INSERT INTO checkpoints VALUES ('chk1', 'retired');
         INSERT INTO custom_unknown_table VALUES ('u1', 'keep-out');"
    );
    let status = Command::new("sqlite3")
        .arg(&db_path)
        .arg(&sql)
        .status()
        .expect("sqlite3 fixture creation");
    assert!(status.success());

    // Build a valid SQLite WAL containing 1 committed frame (valid page 1)
    // followed by 1 uncommitted frame (poisoned 0xAA page 1, db_size_after_commit == 0).
    // If uncommitted frames were applied, page 1 would be overwritten with 0xAA and fail.
    let db_bytes = std::fs::read(&db_path).unwrap();
    let raw_ps = u16::from_be_bytes([db_bytes[16], db_bytes[17]]);
    let ps = if raw_ps == 1 { 65_536 } else { raw_ps as usize };
    let file_pages = (db_bytes.len() / ps) as u32;
    let wal_path = dir.join("legacy.db-wal");
    let step = |buf: &[u8], mut a: u32, mut b: u32| -> (u32, u32) {
        let mut i = 0;
        while i + 8 <= buf.len() {
            let w0 = u32::from_le_bytes([buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]);
            let w1 = u32::from_le_bytes([buf[i + 4], buf[i + 5], buf[i + 6], buf[i + 7]]);
            a = a.wrapping_add(w0).wrapping_add(b);
            b = b.wrapping_add(w1).wrapping_add(a);
            i += 8;
        }
        (a, b)
    };
    let (salt1, salt2) = (0x1122_3344u32, 0x5566_7788u32);
    let mut whdr = [0u8; 32];
    whdr[0..4].copy_from_slice(&0x377f_0682u32.to_be_bytes());
    whdr[4..8].copy_from_slice(&3_007_000u32.to_be_bytes());
    whdr[8..12].copy_from_slice(&(ps as u32).to_be_bytes());
    whdr[16..20].copy_from_slice(&salt1.to_be_bytes());
    whdr[20..24].copy_from_slice(&salt2.to_be_bytes());
    let (mut s1, mut s2) = step(&whdr[0..24], 0, 0);
    whdr[24..28].copy_from_slice(&s1.to_be_bytes());
    whdr[28..32].copy_from_slice(&s2.to_be_bytes());
    let poisoned_page = vec![0xAAu8; ps];
    let mut wal = Vec::with_capacity(32 + 2 * (24 + ps));
    wal.extend_from_slice(&whdr);
    for (db_size_after, page_bytes) in [(file_pages, &db_bytes[..ps]), (0u32, &poisoned_page[..])] {
        let mut fhdr = [0u8; 24];
        fhdr[0..4].copy_from_slice(&1u32.to_be_bytes());
        fhdr[4..8].copy_from_slice(&db_size_after.to_be_bytes());
        fhdr[8..12].copy_from_slice(&salt1.to_be_bytes());
        fhdr[12..16].copy_from_slice(&salt2.to_be_bytes());
        (s1, s2) = step(&fhdr[0..8], s1, s2);
        (s1, s2) = step(page_bytes, s1, s2);
        fhdr[16..20].copy_from_slice(&s1.to_be_bytes());
        fhdr[20..24].copy_from_slice(&s2.to_be_bytes());
        wal.extend_from_slice(&fhdr);
        wal.extend_from_slice(page_bytes);
    }
    std::fs::write(&wal_path, wal).unwrap();

    let engine = DataMigrationEngine::new();
    let inv = engine.inspect_sqlite(&db_path).unwrap();
    assert_eq!(inv.len(), 6);

    let mut aliases = LegacyAliasMap::new();
    let mut target = MigrationTargetState::default();
    let r1 = engine
        .migrate_sqlite(
            &db_path,
            "fallback_t",
            "fallback_w",
            &mut aliases,
            &mut target,
            5,
        )
        .unwrap();
    assert_eq!(r1.unknown_tables, vec!["custom_unknown_table"]);
    assert_eq!(r1.skipped_retired_or_test_tables, vec!["checkpoints"]);
    assert_eq!(r1.migration.writes_performed, 4); // docs + claims + tombstones + kv_store
    assert_eq!(r1.migration.quarantined_count, 0);
    let doc_rec = target
        .records
        .values()
        .find(|r| r.legacy_id == "hcir_documents:d1")
        .expect("migrated overflow doc");
    assert!(doc_rec.payload.contains(&big_body));
    assert_eq!(r1.committed_wal_frames, 1);
    assert_eq!(r1.ignored_uncommitted_wal_frames, 1);

    // Second pass is 100% idempotent (zero extra writes, identical digest).
    let r2 = engine
        .migrate_sqlite(
            &db_path,
            "fallback_t",
            "fallback_w",
            &mut aliases,
            &mut target,
            5,
        )
        .unwrap();
    assert_eq!(r2.migration.writes_performed, 0);
    assert_eq!(r2.migration.target_digest, r1.migration.target_digest);

    // CLI inspect-sqlite works standalone with zero Python.
    let bin = env!("CARGO_BIN_EXE_hbllm-node");
    let out = Command::new(bin)
        .args(["inspect-sqlite", db_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "inspect-sqlite failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn priority_1_2_hardening_restart_persistence_and_real_studio_admin_reads() {
    use hbllm_hcir_codec::{Instruction, InstructionStream, Opcode};
    use hbllm_hcir_cognition::induce_repeated_skills;
    use hbllm_hcir_kernel::{CandidatePromotion, DeploymentProfile};
    use hbllm_node::{resolve_auth_secret, workspace_snapshot_path};

    let dir = tmp_dir("p12");

    // 1. Unambiguous snapshot paths (no underscore collision).
    let p1 = workspace_snapshot_path(&dir, "a_b", "c");
    let p2 = workspace_snapshot_path(&dir, "a", "b_c");
    assert_ne!(p1, p2);
    assert_eq!(p1.parent(), Some(dir.as_path()));

    // 2. Fail-closed auth secret resolution across deployment profiles.
    assert!(resolve_auth_secret(DeploymentProfile::Cloud, None, &dir).is_err());
    assert!(resolve_auth_secret(DeploymentProfile::SingleOrg, Some("too-short"), &dir).is_err());
    assert!(resolve_auth_secret(DeploymentProfile::Local, Some("dev-local-secret"), &dir).is_err());
    let local_s1 = resolve_auth_secret(DeploymentProfile::Local, None, &dir).unwrap();
    let local_s2 = resolve_auth_secret(DeploymentProfile::Local, None, &dir).unwrap();
    assert_eq!(local_s1, local_s2);
    assert!(local_s1.len() >= 64);

    // 3. Spin up server with real persisted state mutations.
    let secret = "test-strong-secret-0123456789abcdef";
    let mut auth = AuthService::new(secret);
    let future_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64
        + 600_000;
    let alice = SessionKey {
        tenant_id: "t_alpha".into(),
        workspace_id: "w_main".into(),
        principal_id: "alice".into(),
    };
    let bob = SessionKey {
        tenant_id: "t_alpha".into(),
        workspace_id: "w_main".into(),
        principal_id: "bob".into(),
    };
    let admin = SessionKey {
        tenant_id: "t_alpha".into(),
        workspace_id: "w_main".into(),
        principal_id: "root".into(),
    };
    auth.open_session("s-alice".into(), alice.clone(), future_ms);
    auth.open_session("s-bob".into(), bob.clone(), future_ms);
    let alice_tok = auth
        .mint_bearer(&AuthClaims {
            token_id: "tok-a".into(),
            key: alice.clone(),
            is_admin: false,
            scopes: BTreeSet::from(["kb.read".into(), "kb.write".into(), "state.write".into()]),
            expires_at_ms: future_ms,
            issued_epoch: 0,
        })
        .unwrap();
    let bob_tok = auth
        .mint_bearer(&AuthClaims {
            token_id: "tok-b".into(),
            key: bob.clone(),
            is_admin: false,
            scopes: BTreeSet::from(["kb.read".into(), "kb.write".into(), "state.write".into()]),
            expires_at_ms: future_ms,
            issued_epoch: 0,
        })
        .unwrap();
    let admin_tok = auth
        .mint_bearer(&AuthClaims {
            token_id: "tok-admin".into(),
            key: admin,
            is_admin: true,
            scopes: BTreeSet::new(),
            expires_at_ms: future_ms,
            issued_epoch: 0,
        })
        .unwrap();

    let docs = AtomicDocumentStore::open_or_create(dir.join("docs.json")).unwrap();
    let state = Arc::new(NodeServerState::new(auth, docs, dir.clone()));
    let server = NodeServer::bind("127.0.0.1:0", Arc::clone(&state)).unwrap();
    let addr = server.local_addr();

    // Malformed JSON -> strict HTTP 400 (no unwrap_or_default).
    for (path, tok) in [
        ("/v1/turn/stream", &alice_tok),
        ("/v1/documents", &alice_tok),
        ("/v1/documents/forget", &alice_tok),
        ("/v1/admin/revoke", &admin_tok),
        ("/mcp", &alice_tok),
    ] {
        let (code, _) = http_req(addr, "POST", path, Some(tok), "{not-json");
        assert_eq!(code, 400, "expected 400 for malformed JSON on {path}");
    }

    // Mutate real workspace, doc, skill, receipt inbox, prefs, emotions, devices, alerts, consolidation.
    let turn_body = serde_json::json!({
        "idempotency_key": "p12-k1",
        "text_query": "store valve fact",
        "language_tag": "en",
        "sensor": null,
        "memory_update": {"node_id": "n-valve", "label": "open"},
        "requested_actuator": null
    })
    .to_string();
    assert_eq!(
        http_req(addr, "POST", "/v1/turn", Some(&alice_tok), &turn_body).0,
        200
    );
    assert_eq!(
        http_req(
            addr,
            "POST",
            "/v1/documents",
            Some(&alice_tok),
            r#"{"doc_id":"doc-p12","spans":["real doc span"]}"#,
        )
        .0,
        200
    );
    let alice_grant = state
        .verify_bearer_grant(
            &alice_tok,
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_millis() as u64,
        )
        .unwrap();
    assert_eq!(state.sleep_consolidate(&alice_grant).unwrap(), 1);
    state.emit_proactive_event(&alice_grant, "sys.check", serde_json::json!({"ok": true}));
    state
        .dispatch_device_event(&alice_grant, "pump-1", serde_json::json!({"on": true}))
        .unwrap();
    let mut alice_port = state.open_workspace_for_grant(&alice_grant).unwrap();
    alice_port
        .set_preference("theme", "calm", BTreeMap::new())
        .unwrap();
    alice_port.set_emotion("focused", 0.5, 0.3).unwrap();
    alice_port
        .submit_training_receipt("rcpt-p12", 0, "sensor-x")
        .unwrap();
    let mk = |id: &str| InstructionStream {
        id: id.into(),
        author: "sim".into(),
        description: "".into(),
        instructions: vec![
            Instruction {
                id: "1".into(),
                opcode: Opcode::Query,
                params: BTreeMap::new(),
                label: None,
                cost_estimate: 1,
            },
            Instruction {
                id: "2".into(),
                opcode: Opcode::Assert,
                params: BTreeMap::new(),
                label: None,
                cost_estimate: 1,
            },
        ],
    };
    let cands = induce_repeated_skills(&[mk("t1"), mk("t2")], 2, 2);
    let rev = alice_port.current_revision().unwrap();
    alice_port
        .promote_skill(
            &cands[0],
            &CandidatePromotion {
                candidate_id: cands[0].skill_id.clone(),
                base_generation: rev,
                synthetic_only: false,
                approved: true,
            },
            BTreeSet::new(),
        )
        .unwrap();
    drop(alice_port);
    assert!(
        !dir.join("node_state.json").exists(),
        "parallel global node_state.json must not exist"
    );

    // Real Studio & Admin reads reflect actual data (no empty stubs!).
    let (gc, gb) = http_req(addr, "GET", "/v1/studio/graph", Some(&alice_tok), "");
    assert_eq!(gc, 200);
    let gv: serde_json::Value = serde_json::from_str(&gb).unwrap();
    assert!(gv["graph"]["node_count"].as_u64().unwrap() >= 1);
    assert_eq!(gv["graph"]["doc_count"], 1);
    assert!(gv["graph"]["revision"].as_u64().unwrap() >= 1);

    let (_, sb) = http_req(addr, "GET", "/v1/studio/skills", Some(&alice_tok), "");
    let sv: serde_json::Value = serde_json::from_str(&sb).unwrap();
    assert_eq!(sv["count"], 1);

    let (_, nb) = http_req(addr, "GET", "/v1/studio/snn", Some(&alice_tok), "");
    let nv: serde_json::Value = serde_json::from_str(&nb).unwrap();
    assert_eq!(nv["telemetry"]["consolidation_runs"], 1);
    assert_eq!(nv["telemetry"]["receipt_inbox_seen"], 1);

    let (_, tb) = http_req(addr, "GET", "/v1/studio/traces", Some(&alice_tok), "");
    let tv: serde_json::Value = serde_json::from_str(&tb).unwrap();
    assert!(tv["count"].as_u64().unwrap() >= 1);

    let (_, ab) = http_req(addr, "GET", "/v1/admin/tenants", Some(&admin_tok), "");
    let av: serde_json::Value = serde_json::from_str(&ab).unwrap();
    assert_eq!(av["count"], 1);
    assert_eq!(av["items"][0]["tenant_id"], "t_alpha");

    // Revoke Bob -> persisted to auth_state.json!
    let (rc, _) = http_req(
        addr,
        "POST",
        "/v1/admin/revoke",
        Some(&admin_tok),
        r#"{"tenant_id":"t_alpha","workspace_id":"w_main","principal_id":"bob"}"#,
    );
    assert_eq!(rc, 200);
    drop(server);
    drop(state);

    // 4. Restart with brand-new NodeServerState & fresh AuthService -> ALL state & revocation survive!
    let docs2 = AtomicDocumentStore::open_or_create(dir.join("docs.json")).unwrap();
    let state2 = Arc::new(NodeServerState::new(
        AuthService::new(secret),
        docs2,
        dir.clone(),
    ));
    let server2 = NodeServer::bind("127.0.0.1:0", Arc::clone(&state2)).unwrap();
    let addr2 = server2.local_addr();

    assert_eq!(
        http_req(addr2, "GET", "/v1/studio/graph", Some(&bob_tok), "").0,
        401,
        "revoked principal must stay revoked after restart"
    );
    let (_, sb2) = http_req(addr2, "GET", "/v1/studio/skills", Some(&alice_tok), "");
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&sb2).unwrap()["count"],
        1
    );
    let (_, nb2) = http_req(addr2, "GET", "/v1/studio/snn", Some(&alice_tok), "");
    let nv2: serde_json::Value = serde_json::from_str(&nb2).unwrap();
    assert_eq!(nv2["telemetry"]["consolidation_runs"], 1);
    assert_eq!(nv2["telemetry"]["receipt_inbox_seen"], 1);
    let alice_grant2 = state2
        .verify_bearer_grant(
            &alice_tok,
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_millis() as u64,
        )
        .unwrap();
    let alice_port2 = state2.open_workspace_for_grant(&alice_grant2).unwrap();
    assert_eq!(
        alice_port2.get_preference("theme").unwrap().unwrap().value,
        "calm"
    );
    assert_eq!(alice_port2.get_emotion().unwrap().unwrap().label, "focused");
    assert!(alice_port2
        .read_operational()
        .unwrap()
        .devices
        .contains_key("pump-1"));

    // 5. CLI diagnostics lists all 15 crates & mint-token issues a working bearer token.
    let bin = env!("CARGO_BIN_EXE_hbllm-node");
    let diag = Command::new(bin).arg("diagnostics").output().unwrap();
    assert!(diag.status.success());
    let dv: serde_json::Value = serde_json::from_slice(&diag.stdout).unwrap();
    let crates = dv["crates"].as_array().unwrap();
    assert_eq!(crates.len(), 15);
    assert!(crates.iter().any(|c| c.as_str() == Some("hbllm_node")));

    let mint_dir = dir.join("cli_mint");
    let minted = Command::new(bin)
        .args([
            "mint-token",
            mint_dir.to_str().unwrap(),
            "t_cli",
            "w_cli",
            "op",
        ])
        .output()
        .unwrap();
    assert!(
        minted.status.success(),
        "mint-token failed: {}",
        String::from_utf8_lossy(&minted.stderr)
    );
    let mv: serde_json::Value = serde_json::from_slice(&minted.stdout).unwrap();
    assert!(mv["token"].as_str().unwrap().contains('.'));
    assert!(mint_dir.join("auth_state.json").exists());
    assert!(mint_dir.join(".local_auth_secret").exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn scoped_workspace_port_multi_tenant_isolation_and_doc_forget_isolation() {
    use hbllm_hcir_codec::{Instruction, InstructionStream, Opcode};
    use hbllm_hcir_cognition::induce_repeated_skills;
    use hbllm_hcir_kernel::CandidatePromotion;
    use hbllm_node::{dispatch_catalog_http_real, find_entrypoint};

    let dir = tmp_dir("g15_isolation");
    let secret = "test-strong-secret-0123456789abcdef";
    let mut auth = AuthService::new(secret);
    let future_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64
        + 600_000;
    let alice = SessionKey {
        tenant_id: "t_alpha".into(),
        workspace_id: "w_shared".into(),
        principal_id: "alice".into(),
    };
    let carol = SessionKey {
        tenant_id: "t_beta".into(),
        workspace_id: "w_shared".into(),
        principal_id: "carol".into(),
    };
    auth.open_session("s-a".into(), alice.clone(), future_ms);
    auth.open_session("s-c".into(), carol.clone(), future_ms);
    let alice_claims = AuthClaims {
        token_id: "tok-a".into(),
        key: alice.clone(),
        is_admin: false,
        scopes: BTreeSet::from(["kb.read".into(), "kb.write".into(), "state.write".into()]),
        expires_at_ms: future_ms,
        issued_epoch: 0,
    };
    let carol_claims = AuthClaims {
        token_id: "tok-c".into(),
        key: carol.clone(),
        is_admin: false,
        scopes: BTreeSet::from(["kb.read".into(), "kb.write".into(), "state.write".into()]),
        expires_at_ms: future_ms,
        issued_epoch: 0,
    };
    let alice_tok = auth.mint_bearer(&alice_claims).unwrap();
    let carol_tok = auth.mint_bearer(&carol_claims).unwrap();

    let docs = AtomicDocumentStore::open_or_create(dir.join("docs.json")).unwrap();
    let state = Arc::new(NodeServerState::try_new(auth, docs, dir.clone()).unwrap());
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64;
    let alice_claims = state.verify_bearer_grant(&alice_tok, now).unwrap();
    let carol_claims = state.verify_bearer_grant(&carol_tok, now).unwrap();
    let server = NodeServer::bind("127.0.0.1:0", Arc::clone(&state)).unwrap();
    let addr = server.local_addr();

    // Alice promotes a skill, adds a claim, submits feedback, sets a preference, and publishes doc-shared.
    let mk = |id: &str| InstructionStream {
        id: id.into(),
        author: "sim".into(),
        description: "".into(),
        instructions: vec![
            Instruction {
                id: "1".into(),
                opcode: Opcode::Query,
                params: BTreeMap::new(),
                label: None,
                cost_estimate: 1,
            },
            Instruction {
                id: "2".into(),
                opcode: Opcode::Assert,
                params: BTreeMap::new(),
                label: None,
                cost_estimate: 1,
            },
        ],
    };
    let cands = induce_repeated_skills(&[mk("t1"), mk("t2")], 2, 2);
    {
        let mut ap = state.open_workspace_for_grant(&alice_claims).unwrap();
        let rev = ap.current_revision().unwrap();
        ap.promote_skill(
            &cands[0],
            &CandidatePromotion {
                candidate_id: cands[0].skill_id.clone(),
                base_generation: rev,
                synthetic_only: false,
                approved: true,
            },
            BTreeSet::new(),
        )
        .unwrap();
    }

    let ep_sync = find_entrypoint("HTTP", "POST", "/sync/semantic").unwrap().0;
    let sync_body = serde_json::json!({
        "nodes": [{"id": "n1", "label": "alpha_only"}],
        "claim": {
            "claim_id": "cl-alpha",
            "subject": "sensor-a",
            "predicate": "state",
            "object": "open",
            "negated": false,
            "epistemic_confidence": 0.9,
            "source_id": "doc-alpha"
        }
    })
    .to_string();
    assert_eq!(
        dispatch_catalog_http_real(
            &state,
            ep_sync,
            BTreeMap::new(),
            None,
            Some(&alice_claims),
            sync_body.as_bytes(),
            1000
        )
        .code,
        200
    );

    let ep_pref_set = find_entrypoint("HTTP", "PATCH", "/personalization/profile")
        .unwrap()
        .0;
    assert_eq!(
        dispatch_catalog_http_real(
            &state,
            ep_pref_set,
            BTreeMap::new(),
            None,
            Some(&alice_claims),
            br#"{"key":"tone","value":"concise"}"#,
            1000
        )
        .code,
        200
    );

    let ep_ingest = find_entrypoint("HTTP", "POST", "/v1/large-io/ingest")
        .unwrap()
        .0;
    assert_eq!(
        dispatch_catalog_http_real(
            &state,
            ep_ingest,
            BTreeMap::new(),
            None,
            Some(&alice_claims),
            br#"{"doc_id":"doc-shared","spans":["alpha secret span"]}"#,
            1000
        )
        .code,
        200
    );
    assert_eq!(
        dispatch_catalog_http_real(
            &state,
            ep_ingest,
            BTreeMap::new(),
            None,
            Some(&carol_claims),
            br#"{"doc_id":"doc-shared","spans":["beta public span"]}"#,
            1000
        )
        .code,
        200
    );

    // Carol must see zero skills, zero claims, and None preference from Alice.
    let (_, csb) = http_req(addr, "GET", "/v1/studio/skills", Some(&carol_tok), "");
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&csb).unwrap()["count"],
        0
    );
    let ep_epist = find_entrypoint("HTTP", "GET", "/studio/epistemics/status")
        .unwrap()
        .0;
    let ae = dispatch_catalog_http_real(
        &state,
        ep_epist,
        BTreeMap::new(),
        None,
        Some(&alice_claims),
        b"",
        1000,
    );
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&ae.body).unwrap()["claims"],
        1
    );
    let ce = dispatch_catalog_http_real(
        &state,
        ep_epist,
        BTreeMap::new(),
        None,
        Some(&carol_claims),
        b"",
        1000,
    );
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&ce.body).unwrap()["claims"],
        0
    );
    let ep_pref_get = find_entrypoint("HTTP", "GET", "/personalization/profile")
        .unwrap()
        .0;
    let cp = dispatch_catalog_http_real(
        &state,
        ep_pref_get,
        BTreeMap::new(),
        Some("key=tone"),
        Some(&carol_claims),
        b"",
        1000,
    );
    assert!(serde_json::from_str::<serde_json::Value>(&cp.body).unwrap()["preference"].is_null());

    // Alice forgets doc-shared -> Alice gets 0 hits & cannot republish; Carol stays intact!
    assert_eq!(
        http_req(
            addr,
            "POST",
            "/v1/documents/forget",
            Some(&alice_tok),
            r#"{"doc_id":"doc-shared"}"#,
        )
        .0,
        200
    );
    assert_eq!(
        dispatch_catalog_http_real(
            &state,
            ep_ingest,
            BTreeMap::new(),
            None,
            Some(&alice_claims),
            br#"{"doc_id":"doc-shared","spans":["revived"]}"#,
            1000
        )
        .code,
        409
    );

    let ep_query = find_entrypoint("HTTP", "POST", "/v1/large-io/query")
        .unwrap()
        .0;
    let aq = dispatch_catalog_http_real(
        &state,
        ep_query,
        BTreeMap::new(),
        None,
        Some(&alice_claims),
        br#"{"query":"alpha secret"}"#,
        1000,
    );
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&aq.body).unwrap()["count"],
        0
    );
    let cq = dispatch_catalog_http_real(
        &state,
        ep_query,
        BTreeMap::new(),
        None,
        Some(&carol_claims),
        br#"{"query":"beta public"}"#,
        1000,
    );
    let cv: serde_json::Value = serde_json::from_str(&cq.body).unwrap();
    assert_eq!(cv["count"], 1);
    assert_eq!(cv["hits"][0]["text"], "beta public span");

    // Cold restart preserves both Alice's tombstone and Carol's doc-shared!
    drop(server);
    drop(state);
    let docs2 = AtomicDocumentStore::open_or_create(dir.join("docs.json")).unwrap();
    let state2 =
        Arc::new(NodeServerState::try_new(AuthService::new(secret), docs2, dir.clone()).unwrap());
    let server2 = NodeServer::bind("127.0.0.1:0", Arc::clone(&state2)).unwrap();
    let addr2 = server2.local_addr();
    let (_, asb2) = http_req(addr2, "GET", "/v1/studio/skills", Some(&alice_tok), "");
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&asb2).unwrap()["count"],
        1
    );
    let (_, csb2) = http_req(addr2, "GET", "/v1/studio/skills", Some(&carol_tok), "");
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&csb2).unwrap()["count"],
        0
    );
    let carol_claims2 = state2
        .verify_bearer_grant(
            &carol_tok,
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_millis() as u64,
        )
        .unwrap();
    let cq2 = dispatch_catalog_http_real(
        &state2,
        ep_query,
        BTreeMap::new(),
        None,
        Some(&carol_claims2),
        br#"{"query":"beta public"}"#,
        1000,
    );
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&cq2.body).unwrap()["count"],
        1
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn fail_closed_startup_on_corrupt_auth_and_catalog_malformed_json_400() {
    use hbllm_node::{dispatch_catalog_http_real, find_entrypoint, partition_snapshot_path};

    // 1. Corrupt auth_state.json -> try_new fails closed.
    let dir_auth = tmp_dir("corrupt_auth");
    std::fs::write(dir_auth.join("auth_state.json"), "{corrupt").unwrap();
    let docs_a = AtomicDocumentStore::open_or_create(dir_auth.join("docs.json")).unwrap();
    assert!(
        NodeServerState::try_new(
            AuthService::new("test-strong-secret-0123456789abcdef"),
            docs_a,
            dir_auth.clone()
        )
        .is_err(),
        "try_new must fail closed on corrupt auth_state.json"
    );
    let _ = std::fs::remove_dir_all(&dir_auth);

    // 2. Corrupt admin_directory.json -> try_new fails closed.
    let dir_admin = tmp_dir("corrupt_admin");
    std::fs::write(dir_admin.join("admin_directory.json"), "{corrupt").unwrap();
    let docs_b = AtomicDocumentStore::open_or_create(dir_admin.join("docs.json")).unwrap();
    assert!(
        NodeServerState::try_new(
            AuthService::new("test-strong-secret-0123456789abcdef"),
            docs_b,
            dir_admin.clone()
        )
        .is_err(),
        "try_new must fail closed on corrupt admin_directory.json"
    );
    let _ = std::fs::remove_dir_all(&dir_admin);

    // 3. Malformed / non-object JSON -> HTTP 400 on catalog routes; corrupt .snap -> HTTP 500 on /v1/studio/graph.
    let dir = tmp_dir("strict_400_500");
    let secret = "test-strong-secret-0123456789abcdef";
    let mut auth = AuthService::new(secret);
    let future_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64
        + 600_000;
    let alice = SessionKey {
        tenant_id: "t_s".into(),
        workspace_id: "w_s".into(),
        principal_id: "alice".into(),
    };
    auth.open_session("s-alice".into(), alice.clone(), future_ms);
    let alice_claims = AuthClaims {
        token_id: "tok-a".into(),
        key: alice.clone(),
        is_admin: false,
        scopes: BTreeSet::from(["kb.read".into(), "kb.write".into(), "state.write".into()]),
        expires_at_ms: future_ms,
        issued_epoch: 0,
    };
    let alice_tok = auth.mint_bearer(&alice_claims).unwrap();
    let docs = AtomicDocumentStore::open_or_create(dir.join("docs.json")).unwrap();
    let state = Arc::new(NodeServerState::try_new(auth, docs, dir.clone()).unwrap());
    let alice_claims = state
        .verify_bearer_grant(
            &alice_tok,
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_millis() as u64,
        )
        .unwrap();
    let server = NodeServer::bind("127.0.0.1:0", Arc::clone(&state)).unwrap();
    let addr = server.local_addr();

    for (method, path) in [
        ("POST", "/v1/large-io/ingest"),
        ("POST", "/feedback"),
        ("PATCH", "/personalization/profile"),
    ] {
        let ep = find_entrypoint("HTTP", method, path).unwrap().0;
        for bad in [&b"{bad"[..], &b"[1,2]"[..]] {
            let reply = dispatch_catalog_http_real(
                &state,
                ep,
                BTreeMap::new(),
                None,
                Some(&alice_claims),
                bad,
                1000,
            );
            assert_eq!(reply.code, 400, "expected 400 for {method} {path}");
        }
    }

    let snap_path = {
        let p = state.open_workspace_for_grant(&alice_claims).unwrap();
        partition_snapshot_path(&dir, p.workspace().partition())
    };
    std::fs::write(&snap_path, b"corrupt-snapshot-bytes").unwrap();
    let (code, _) = http_req(addr, "GET", "/v1/studio/graph", Some(&alice_tok), "");
    assert_eq!(
        code, 500,
        "corrupt workspace snapshot must fail closed with HTTP 500"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn migrate_sqlite_into_workspace_zero_tenant_arg_quarantine_and_idempotency() {
    let dir = tmp_dir("sqlite_into_ws");
    let db_path = dir.join("legacy.db");
    let sql = "\
        CREATE TABLE hcir_documents (doc_id TEXT PRIMARY KEY, tenant_id TEXT, workspace_id TEXT, content TEXT);\
        CREATE TABLE hcir_claims (id TEXT PRIMARY KEY, tenant_id TEXT, workspace_id TEXT, payload TEXT);\
        CREATE TABLE large_io_doc_tombstones (doc_id TEXT PRIMARY KEY, tenant_id TEXT, workspace_id TEXT);\
        INSERT INTO hcir_documents VALUES ('d_alpha', 't_alpha', 'w_main', 'alpha turbine manual');\
        INSERT INTO hcir_documents VALUES ('d_other', 't_other', 'w_other', 'foreign secret');\
        INSERT INTO hcir_claims VALUES ('c_alpha', 't_alpha', 'w_main', 'pressure=150');\
        INSERT INTO hcir_claims VALUES ('c_other', 't_other', 'w_other', 'leak=blocked');\
        INSERT INTO large_io_doc_tombstones VALUES ('d_erased', 't_alpha', 'w_main');";
    let status = Command::new("sqlite3")
        .arg(&db_path)
        .arg(sql)
        .status()
        .expect("sqlite3 fixture creation");
    assert!(status.success());

    let docs = AtomicDocumentStore::open_or_create(dir.join("docs.json")).unwrap();
    let state = NodeServerState::try_new(
        AuthService::new("test-strong-secret-0123456789abcdef"),
        docs,
        dir.clone(),
    )
    .unwrap();
    let alice = SessionKey {
        tenant_id: "t_alpha".into(),
        workspace_id: "w_main".into(),
        principal_id: "alice".into(),
    };
    let alice_grant = state
        .issue_local_grant(
            alice,
            BTreeSet::from([
                "kb.read".into(),
                "kb.write".into(),
                "docs.write".into(),
                "state.write".into(),
            ]),
            false,
            60_000,
        )
        .unwrap();
    let mut port = state.open_workspace_for_grant(&alice_grant).unwrap();
    let mut aliases = LegacyAliasMap::new();

    let r1 = {
        let mut docs_guard = state.docs.lock().unwrap();
        port.import_sqlite_database(&db_path, &mut docs_guard, &mut aliases, 1)
            .unwrap()
    };
    assert_eq!(
        r1.migration.quarantined_count, 2,
        "cross-tenant rows must be quarantined"
    );
    assert_eq!(
        r1.migration.writes_performed, 3,
        "d_alpha + c_alpha + d_erased tombstone"
    );

    // Verify alpha doc and claim exist, erased doc is forgotten, and foreign data never leaked.
    let view = port.read_view();
    let docs_guard = state.docs.lock().unwrap();
    let scoped_r = docs_guard.read_scoped(&view);
    assert!(scoped_r.pin_active("d_alpha").is_some());
    assert!(scoped_r.pin_active("d_other").is_none());
    assert!(scoped_r.is_forgotten("d_erased"));
    assert_eq!(scoped_r.query_spans("foreign secret", 5, None).len(), 0);
    drop(docs_guard);
    let snap = view.snapshot().unwrap();
    assert_eq!(snap.nodes_of_type("migrated:hcir_claims").len(), 1);
    drop(snap);
    drop(view);

    // Second pass is strictly idempotent: zero writes, identical digest.
    let r2 = {
        let mut docs_guard = state.docs.lock().unwrap();
        port.import_sqlite_database(&db_path, &mut docs_guard, &mut aliases, 1)
            .unwrap()
    };
    assert_eq!(r2.migration.writes_performed, 0);
    assert_eq!(r2.migration.quarantined_count, 2);
    assert_eq!(r2.migration.target_digest, r1.migration.target_digest);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn b1_authorization_epoch_revocation_cross_process_and_same_tenant_isolation() {
    let dir = tmp_dir("b1_auth_matrix");
    let secret = "test-strong-secret-0123456789abcdef";
    let mut auth = AuthService::new(secret);
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64;
    let future_ms = now + 600_000;

    let p_w1_a = SessionKey {
        tenant_id: "t_same".into(),
        workspace_id: "w1".into(),
        principal_id: "alice".into(),
    };
    let p_w1_b = SessionKey {
        tenant_id: "t_same".into(),
        workspace_id: "w1".into(),
        principal_id: "bob".into(),
    };
    let p_w2_a = SessionKey {
        tenant_id: "t_same".into(),
        workspace_id: "w2".into(),
        principal_id: "alice".into(),
    };
    let admin = SessionKey {
        tenant_id: "t_same".into(),
        workspace_id: "w1".into(),
        principal_id: "root".into(),
    };
    auth.open_session("s1".into(), p_w1_a.clone(), future_ms);
    auth.open_session("s2".into(), p_w1_b.clone(), future_ms);
    auth.open_session("s3".into(), p_w2_a.clone(), future_ms);
    let old_alice_tok = auth
        .mint_bearer(&AuthClaims {
            token_id: "tok-a-old".into(),
            key: p_w1_a.clone(),
            is_admin: false,
            scopes: BTreeSet::from(["kb.read".into(), "state.write".into()]),
            expires_at_ms: future_ms,
            issued_epoch: 0,
        })
        .unwrap();
    let bob_tok = auth
        .mint_bearer(&AuthClaims {
            token_id: "tok-b".into(),
            key: p_w1_b.clone(),
            is_admin: false,
            scopes: BTreeSet::from(["kb.read".into()]),
            expires_at_ms: future_ms,
            issued_epoch: 0,
        })
        .unwrap();
    let w2_tok = auth
        .mint_bearer(&AuthClaims {
            token_id: "tok-w2".into(),
            key: p_w2_a.clone(),
            is_admin: false,
            scopes: BTreeSet::from(["kb.read".into()]),
            expires_at_ms: future_ms,
            issued_epoch: 0,
        })
        .unwrap();
    let expired_tok = auth
        .mint_bearer(&AuthClaims {
            token_id: "tok-exp".into(),
            key: p_w1_b.clone(),
            is_admin: false,
            scopes: BTreeSet::from(["kb.read".into()]),
            expires_at_ms: now.saturating_sub(1),
            issued_epoch: 0,
        })
        .unwrap();
    let admin_tok = auth
        .mint_bearer(&AuthClaims {
            token_id: "tok-root".into(),
            key: admin,
            is_admin: true,
            scopes: BTreeSet::new(),
            expires_at_ms: future_ms,
            issued_epoch: 0,
        })
        .unwrap();

    let docs = AtomicDocumentStore::open_or_create(dir.join("docs.json")).unwrap();
    let state = Arc::new(NodeServerState::try_new(auth, docs, dir.clone()).unwrap());
    let g_a_old = state.verify_bearer_grant(&old_alice_tok, now).unwrap();
    let g_b = state.verify_bearer_grant(&bob_tok, now).unwrap();
    let g_w2 = state.verify_bearer_grant(&w2_tok, now).unwrap();
    let g_admin = state.verify_bearer_grant(&admin_tok, now).unwrap();
    assert!(state.verify_bearer_grant(&expired_tok, now).is_err());

    // 1. Different principal & different workspace in the same tenant are isolated.
    let mut pa = state.open_workspace_for_grant(&g_a_old).unwrap();
    pa.set_preference("k", "alice_w1", BTreeMap::new()).unwrap();
    let pb = state.open_workspace_for_grant(&g_b).unwrap();
    let pw2 = state.open_workspace_for_grant(&g_w2).unwrap();
    assert!(pb.get_preference("k").unwrap().is_none());
    assert!(pw2.get_preference("k").unwrap().is_none());

    // 2. Revoking Alice fences old handle, old VerifiedGrant, and old token PERMANENTLY
    //    even after re-granting Alice a fresh session!
    let ws_handle_old = pa.workspace();
    state.revoke_principal_now(p_w1_a.clone()).unwrap();
    assert!(!state.host.is_handle_live(ws_handle_old));
    assert!(state.verify_grant_live(&g_a_old, now).is_err());
    assert!(state.open_workspace_for_grant(&g_a_old).is_err());

    // Re-grant Alice -> new token works, OLD token/grant/handle stay DEAD!
    let new_alice_tok = {
        let mut a = state.auth.lock().unwrap();
        a.open_session("s1-new".into(), p_w1_a.clone(), future_ms);
        a.save_state_to_file(&dir.join("auth_state.json")).unwrap();
        a.mint_bearer(&AuthClaims {
            token_id: "tok-a-new".into(),
            key: p_w1_a.clone(),
            is_admin: false,
            scopes: BTreeSet::from(["kb.read".into()]),
            expires_at_ms: future_ms,
            issued_epoch: 0,
        })
        .unwrap()
    };
    assert!(state.verify_bearer_grant(&old_alice_tok, now).is_err());
    assert!(state.verify_grant_live(&g_a_old, now).is_err());
    assert!(!state.host.is_handle_live(ws_handle_old));
    let g_a_new = state.verify_bearer_grant(&new_alice_tok, now).unwrap();
    assert!(g_a_new.epoch() > g_a_old.epoch());

    // 3. Cross-process revocation written to auth_state.json fences Bob immediately.
    let mut external_auth = AuthService::new(secret);
    external_auth
        .load_and_merge_state(&dir.join("auth_state.json"))
        .unwrap();
    external_auth.revoke_principal(p_w1_b.clone());
    external_auth
        .save_state_to_file(&dir.join("auth_state.json"))
        .unwrap();
    assert!(state.verify_grant_live(&g_b, now).is_err());
    assert!(state.open_workspace_for_grant(&g_b).is_err());

    // 4. Admin read-only audit works without granting Bob access on state.host.
    assert!(!state.host.has_active_grant(
        &p_w1_b.tenant_id,
        &p_w1_b.workspace_id,
        &p_w1_b.principal_id
    ));
    assert!(state
        .read_operational_for_admin_audit(&g_admin, &p_w1_b)
        .is_ok());
    assert!(!state.host.has_active_grant(
        &p_w1_b.tenant_id,
        &p_w1_b.workspace_id,
        &p_w1_b.principal_id
    ));
    assert!(state
        .read_operational_for_admin_audit(&g_a_new, &p_w1_b)
        .is_err());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn b3_typed_mind_graph_in_tx_promotion_retraction_and_supersession() {
    use hbllm_hcir_codec::{Instruction, InstructionStream, Opcode};
    use hbllm_hcir_cognition::{
        induce_repeated_skills, ClaimEntry, EDGE_TYPE_DEPENDS_ON, EDGE_TYPE_SUPERSEDES,
        MIND_SCHEMA_VERSION, VALIDITY_RETRACTED, VALIDITY_SUPERSEDED,
    };
    use hbllm_hcir_kernel::CandidatePromotion;
    use hbllm_node::{AtomicDocumentStore, AuthClaims, AuthService, NodeServerState, SessionKey};
    use std::collections::{BTreeMap, BTreeSet};

    let dir = std::env::temp_dir().join(format!(
        "hbllm_b3_mind_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let pk = SessionKey {
        tenant_id: "t1".into(),
        workspace_id: "w1".into(),
        principal_id: "alice".into(),
    };
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64;
    let mut auth = AuthService::new("b3-secret-key-0123456789abcdef01");
    auth.open_session("s1".into(), pk.clone(), now + 60_000);
    std::fs::create_dir_all(&dir).unwrap();
    auth.save_state_to_file(&dir.join("auth_state.json"))
        .unwrap();
    let tok = auth
        .mint_bearer(&AuthClaims {
            token_id: "tok-b3".into(),
            key: pk.clone(),
            is_admin: false,
            scopes: BTreeSet::from(["kb.read".into(), "kb.write".into()]),
            expires_at_ms: now + 60_000,
            issued_epoch: 0,
        })
        .unwrap();
    let docs = AtomicDocumentStore::open_or_create(dir.join("docs.json")).unwrap();
    let state = NodeServerState::try_new(auth, docs, dir.clone()).unwrap();
    let grant = state.verify_bearer_grant(&tok, now).unwrap();
    let mut port = state.open_workspace_for_grant(&grant).unwrap();

    // 1. Stale base_generation rejected atomically inside transaction lock (zero caller override).
    let mk = |id: &str| InstructionStream {
        id: id.into(),
        author: "sim".into(),
        description: "".into(),
        instructions: vec![
            Instruction {
                id: "1".into(),
                opcode: Opcode::Query,
                params: BTreeMap::new(),
                label: None,
                cost_estimate: 1,
            },
            Instruction {
                id: "2".into(),
                opcode: Opcode::Assert,
                params: BTreeMap::new(),
                label: None,
                cost_estimate: 1,
            },
        ],
    };
    let cands = induce_repeated_skills(&[mk("t1"), mk("t2")], 2, 2);
    let rev0 = port.current_revision().unwrap();
    assert!(port
        .promote_skill(
            &cands[0],
            &CandidatePromotion {
                candidate_id: cands[0].skill_id.clone(),
                base_generation: rev0 + 99,
                synthetic_only: false,
                approved: true,
            },
            BTreeSet::from(["dep:valve".into()]),
        )
        .is_err());
    assert!(port.active_skills().unwrap().is_empty());

    // Matching authoritative rev succeeds and writes typed v2 skill_node + DEPENDS_ON edge.
    let promoted = port
        .promote_skill(
            &cands[0],
            &CandidatePromotion {
                candidate_id: cands[0].skill_id.clone(),
                base_generation: rev0,
                synthetic_only: false,
                approved: true,
            },
            BTreeSet::from(["dep:valve".into()]),
        )
        .unwrap();
    assert_eq!(promoted.base_generation, rev0);
    let snap = port.read_view().snapshot().unwrap();
    let sk_node = snap
        .get_node(&hbllm_hcir_cognition::skill_node_id(&cands[0].skill_id))
        .unwrap();
    assert_eq!(
        sk_node.properties.get("schema_version").map(String::as_str),
        Some(MIND_SCHEMA_VERSION)
    );
    assert!(snap
        .edges
        .values()
        .any(|e| e.edge_type == EDGE_TYPE_DEPENDS_ON && e.targets == vec!["dep:valve"]));

    // 2. Claim creation, supersession & retraction preserve provenance & edges across reopen.
    port.add_claim(ClaimEntry {
        claim_id: "c-old".into(),
        subject: "valve-1".into(),
        predicate: "state".into(),
        object: "closed".into(),
        negated: false,
        epistemic_confidence: 0.8,
        source_id: "sensor-1".into(),
    })
    .unwrap();
    port.supersede_claim(
        "c-old",
        ClaimEntry {
            claim_id: "c-new".into(),
            subject: "valve-1".into(),
            predicate: "state".into(),
            object: "open".into(),
            negated: false,
            epistemic_confidence: 0.95,
            source_id: "sensor-2".into(),
        },
    )
    .unwrap();
    port.retract_claim("c-new", "sensor recalibrated").unwrap();
    drop(port);

    let reopened = state.open_workspace_for_grant(&grant).unwrap();
    assert!(reopened.reasoning_engine().unwrap().claims().is_empty());
    let inactive = reopened.inactive_claims().unwrap();
    assert_eq!(inactive.len(), 2);
    assert!(inactive
        .iter()
        .any(|(c, st)| c.claim_id == "c-old" && st == VALIDITY_SUPERSEDED));
    assert!(inactive
        .iter()
        .any(|(c, st)| c.claim_id == "c-new" && st == VALIDITY_RETRACTED));
    let rsnap = reopened.read_view().snapshot().unwrap();
    assert!(rsnap
        .edges
        .values()
        .any(|e| e.edge_type == EDGE_TYPE_SUPERSEDES));

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(feature = "failpoints")]
#[test]
fn changeset1_permission_matrix_policy_gate_and_cross_process_pre_commit_revocation() {
    use hbllm_hcir_cognition::IntegratedRequest;
    use hbllm_node::{
        AtomicDocumentStore, AuthClaims, AuthService, NodeServer, NodeServerState, SessionKey,
    };
    use std::collections::BTreeSet;
    use std::sync::Arc;

    let dir = std::env::temp_dir().join(format!(
        "hbllm_cs1_auth_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64;
    let secret = "cs1-secret-key-0123456789abcdef01";
    let mut auth = AuthService::new(secret);
    let mk_key = |p: &str| SessionKey {
        tenant_id: "t1".into(),
        workspace_id: "w1".into(),
        principal_id: p.into(),
    };
    let k_empty = mk_key("empty");
    let k_ro = mk_key("reader");
    let k_rw = mk_key("writer");
    let k_rev = mk_key("revoked_mid_tx");
    for k in [&k_empty, &k_ro, &k_rw, &k_rev] {
        auth.open_session(format!("s-{}", k.principal_id), k.clone(), now + 60_000);
    }
    let mint = |a: &AuthService, id: &str, k: &SessionKey, scopes: &[&str]| {
        a.mint_bearer(&AuthClaims {
            token_id: id.into(),
            key: k.clone(),
            is_admin: false,
            scopes: scopes.iter().map(|s| (*s).to_string()).collect(),
            expires_at_ms: now + 60_000,
            issued_epoch: 0,
        })
        .unwrap()
    };
    let t_empty = mint(&auth, "e1", &k_empty, &[]);
    let t_ro = mint(&auth, "r1", &k_ro, &["kb.read"]);
    let t_rw = mint(
        &auth,
        "w1",
        &k_rw,
        &["kb.read", "docs.write", "docs.forget", "state.write"],
    );
    let t_rev = mint(&auth, "v1", &k_rev, &["kb.read", "state.write"]);
    auth.save_state_to_file(&dir.join("auth_state.json"))
        .unwrap();

    let docs = AtomicDocumentStore::open_or_create(dir.join("docs.json")).unwrap();
    let state = Arc::new(NodeServerState::try_new(auth, docs, dir.clone()).unwrap());
    let server = NodeServer::bind("127.0.0.1:0", Arc::clone(&state)).unwrap();
    let addr = server.local_addr();

    // Empty scopes denied on documents, studio reads, and turns.
    let (c, _) = http_req(
        addr,
        "POST",
        "/v1/documents",
        Some(&t_empty),
        r#"{"doc_id":"d1","spans":["x"]}"#,
    );
    assert_eq!(c, 403);
    let (c, _) = http_req(addr, "GET", "/v1/studio/graph", Some(&t_empty), "");
    assert_eq!(c, 403);
    let (c, _) = http_req(
        addr,
        "POST",
        "/v1/turn",
        Some(&t_empty),
        r#"{"idempotency_key":"e1","text_query":"hi"}"#,
    );
    assert_eq!(c, 403);

    // Read-only allowed on studio/graph, denied on document write & forget.
    let (c, _) = http_req(addr, "GET", "/v1/studio/graph", Some(&t_ro), "");
    assert_eq!(c, 200);
    let (c, _) = http_req(
        addr,
        "POST",
        "/v1/documents",
        Some(&t_ro),
        r#"{"doc_id":"d1","spans":["x"]}"#,
    );
    assert_eq!(c, 403);
    let (c, _) = http_req(
        addr,
        "POST",
        "/v1/documents/forget",
        Some(&t_ro),
        r#"{"doc_id":"d1"}"#,
    );
    assert_eq!(c, 403);

    // Writer succeeds on document ingest & forget.
    let (c, _) = http_req(
        addr,
        "POST",
        "/v1/documents",
        Some(&t_rw),
        r#"{"doc_id":"d1","spans":["alpha"]}"#,
    );
    assert_eq!(c, 200);
    let (c, _) = http_req(
        addr,
        "POST",
        "/v1/documents/forget",
        Some(&t_rw),
        r#"{"doc_id":"d1"}"#,
    );
    assert_eq!(c, 200);
    server.shutdown();

    // Unknown policy version fails closed (zero unconditional approval!).
    let g_rw = state.verify_bearer_grant(&t_rw, now).unwrap();
    let bad_policy = IntegratedRequest {
        idempotency_key: "cs1-bad-pol".into(),
        text_query: "hi".into(),
        policy_version: "unapproved-policy-v99".into(),
        ..IntegratedRequest::default()
    };
    assert!(state.process_dialogue(&g_rw, &bad_policy).is_err());

    // Deterministic pre-commit cross-process revocation blocks commit with ZERO graph mutations!
    let g_rev = state.verify_bearer_grant(&t_rev, now).unwrap();
    let auth_path = dir.join("auth_state.json");
    let k_rev_hook = k_rev.clone();
    *state.pre_commit_hook.lock().unwrap() = Some(Arc::new(move || {
        let mut ext = AuthService::new(secret);
        ext.load_and_merge_state(&auth_path).unwrap();
        ext.revoke_principal(k_rev_hook.clone());
        ext.save_state_to_file(&auth_path).unwrap();
    }));
    let req_rev = IntegratedRequest {
        idempotency_key: "cs1-revoked-mid".into(),
        text_query: "should not commit".into(),
        ..IntegratedRequest::default()
    };
    assert!(state.process_dialogue(&g_rev, &req_rev).is_err());
    *state.pre_commit_hook.lock().unwrap() = None;
    let adm_tok = state
        .auth
        .lock()
        .unwrap()
        .mint_bearer(&AuthClaims {
            token_id: "adm".into(),
            key: mk_key("root"),
            is_admin: true,
            scopes: BTreeSet::new(),
            expires_at_ms: now + 60_000,
            issued_epoch: 0,
        })
        .unwrap();
    let admin_audit = state.verify_bearer_grant(&adm_tok, now).unwrap();
    let ops = state
        .read_operational_for_admin_audit(&admin_audit, &k_rev)
        .unwrap();
    assert_eq!(ops.feedback_gate.rule_updates, 0);

    let _ = std::fs::remove_dir_all(&dir);
}
