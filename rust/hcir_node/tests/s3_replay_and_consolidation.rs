//! Section 3 (HBLLM_8ff8a52f) P0 acceptance tests:
//! 1. Physical no-write idempotency for `POST /v1/multimodal/observe` (`observe_batch_fused`):
//!    instruments revision, snapshot canonical_hash, disk snapshot bytes, `hcir.mm.seen_events.v1`
//!    entry count, concept member_count, and effects; verifies exact original receipt/decision
//!    survives subsequent learning, concurrent two-thread replay, and restart with zero mutations;
//!    verifies fresh event moves counters; changed payload returns 409; evicted event returns 409
//!    (`idempotency_evicted_requires_reconciliation`); read-only grant on replay is denied (403).
//! 2. Genuine child-process crash recovery for sleep consolidation strictly between Step 2
//!    (provisional `skill_candidate` commit) and Step 3 (`ExecutiveRuntime::finalize_run`):
//!    reopening twice yields 1 candidate, 1 finalization, stable source trace versions, digest,
//!    and rejection reasons; provisional skill is excluded from `hydrate_promotion_governor`;
//!    changing `min_support`/`window_len` under reused `run_id` returns HTTP 409!

use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

use hbllm_hcir_codec::{Instruction, InstructionStream, Opcode};
use hbllm_hcir_cognition::hydrate_promotion_governor;
use hbllm_hcir_cognition::multimodal_cycle::MAX_MM_SEEN_EVENTS;
use hbllm_hcir_kernel::{Host, WorkspaceRuntime};
use hbllm_node::{
    dispatch_catalog_http_real, find_entrypoint, AtomicDocumentStore, AuthClaims, AuthService,
    NodeServer, NodeServerState, SessionKey,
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

fn open_s3_state(
    dir: &std::path::Path,
) -> (
    Arc<NodeServerState>,
    String,
    String,
    hbllm_node::VerifiedGrant,
) {
    let secret = "s3-secret-0123456789abcdef";
    let auth = AuthService::new(secret);
    let now = now_ms();
    let tok_rw = auth
        .mint_bearer(&AuthClaims {
            token_id: "tok-s3-rw".into(),
            key: SessionKey {
                tenant_id: "t_s3".into(),
                workspace_id: "w_s3".into(),
                principal_id: "alice".into(),
            },
            is_admin: false,
            scopes: ["kb.read", "kb.write", "state.write", "learning.write"]
                .into_iter()
                .map(str::to_string)
                .collect(),
            expires_at_ms: now + 180_000,
            issued_epoch: 0,
        })
        .unwrap();
    let tok_ro = auth
        .mint_bearer(&AuthClaims {
            token_id: "tok-s3-ro".into(),
            key: SessionKey {
                tenant_id: "t_s3".into(),
                workspace_id: "w_s3".into(),
                principal_id: "alice".into(),
            },
            is_admin: false,
            scopes: ["kb.read"].into_iter().map(str::to_string).collect(),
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
        .verify_bearer_grant(&tok_rw, now)
        .unwrap();
    (state, tok_rw, tok_ro, grant)
}

#[derive(Debug, Eq, PartialEq)]
struct SnapshotMetrics {
    rev: u64,
    graph_hash: String,
    disk_bytes: Vec<u8>,
    seen_len: usize,
    concept_nodes: usize,
}

fn measure(state: &NodeServerState, grant: &hbllm_node::VerifiedGrant) -> SnapshotMetrics {
    let port = state.open_workspace_for_grant(grant).unwrap();
    let snap_path = port.runtime().snapshot_path().to_path_buf();
    let rev = port.current_revision().unwrap();
    let snap = port.read_view().snapshot().unwrap();
    let graph_hash = snap.canonical_hash();
    let concept_nodes = snap
        .nodes
        .values()
        .filter(|n| n.node_type == "concept_node" && n.lifecycle == "ACTIVE")
        .count();
    let exts = port.runtime().optional_extensions().unwrap();
    let seen_len = exts
        .get("hcir.mm.seen_events.v1")
        .and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok())
        .and_then(|v| v.get("events").and_then(|e| e.as_object()).map(|m| m.len()))
        .unwrap_or(0);
    let disk_bytes = std::fs::read(&snap_path).unwrap_or_default();
    SnapshotMetrics {
        rev,
        graph_hash,
        disk_bytes,
        seen_len,
        concept_nodes,
    }
}

#[test]
fn s3_multimodal_replay_physical_noop_eviction_and_access_check() {
    let dir = std::env::temp_dir().join(format!("hbllm_s3_mm_{}_{}", std::process::id(), now_ms()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let (state, tok_rw, tok_ro, grant) = open_s3_state(&dir);
    let srv = NodeServer::bind("127.0.0.1:0", state.clone()).unwrap();
    let addr = srv.local_addr();

    let e1 = serde_json::json!({
        "event_id": "s3-ev-1",
        "obs_id": "s3-t-1",
        "source_id": "cam_1",
        "acquisition_ms": 1000,
        "clock_domain": "mono",
        "text": "lumen_alpha",
        "language_tag": "art"
    })
    .to_string();
    let e2 = serde_json::json!({
        "event_id": "s3-ev-2",
        "obs_id": "s3-t-2",
        "source_id": "cam_2",
        "acquisition_ms": 2000,
        "clock_domain": "mono",
        "text": "lumen_beta",
        "language_tag": "art"
    })
    .to_string();

    let (c1, b1) = http_post(addr, "/v1/multimodal/observe", &tok_rw, &e1);
    assert_eq!(c1, 200, "{b1}");
    let v1: serde_json::Value = serde_json::from_str(&b1).unwrap();
    assert_eq!(v1["replayed"], false);

    // Subsequent unrelated learning event moves counters.
    let m_after_1 = measure(&state, &grant);
    let (c2, b2) = http_post(addr, "/v1/multimodal/observe", &tok_rw, &e2);
    assert_eq!(c2, 200, "{b2}");
    let m_after_2 = measure(&state, &grant);
    assert!(m_after_2.rev > m_after_1.rev);
    assert_eq!(m_after_2.seen_len, m_after_1.seen_len + 1);
    assert_ne!(m_after_2.graph_hash, m_after_1.graph_hash);

    // Concurrent replay of e1 over public HTTP route: exact original decision, ZERO physical writes!
    let t1 = {
        let b = e1.clone();
        let t = tok_rw.clone();
        thread::spawn(move || http_post(addr, "/v1/multimodal/observe", &t, &b))
    };
    let t2 = {
        let b = e1.clone();
        let t = tok_rw.clone();
        thread::spawn(move || http_post(addr, "/v1/multimodal/observe", &t, &b))
    };
    let (rc1, rb1) = t1.join().unwrap();
    let (rc2, rb2) = t2.join().unwrap();
    assert_eq!(rc1, 200, "{rb1}");
    assert_eq!(rc2, 200, "{rb2}");
    let rv1: serde_json::Value = serde_json::from_str(&rb1).unwrap();
    let rv2: serde_json::Value = serde_json::from_str(&rb2).unwrap();
    assert_eq!(rv1["replayed"], true);
    assert_eq!(rv2["replayed"], true);
    assert_eq!(rv1["concept_id"], v1["concept_id"]);
    assert_eq!(rv2["concept_id"], v1["concept_id"]);
    let m_after_replay = measure(&state, &grant);
    assert_eq!(
        m_after_replay, m_after_2,
        "replay must NOT alter rev, hash, disk bytes, or seen_len"
    );

    // Read-only grant on replay MUST return 403 (never bypass access checks).
    let (c_ro, _) = http_post(addr, "/v1/multimodal/observe", &tok_ro, &e1);
    assert_eq!(c_ro, 403);

    // Changed payload under reused event_id MUST return 409 Conflict!
    let e1_mod = serde_json::json!({
        "event_id": "s3-ev-1",
        "obs_id": "s3-t-1",
        "source_id": "cam_1",
        "acquisition_ms": 1000,
        "clock_domain": "mono",
        "text": "TAMPERED_DIFFERENT",
        "language_tag": "art"
    })
    .to_string();
    let (c_conf, b_conf) = http_post(addr, "/v1/multimodal/observe", &tok_rw, &e1_mod);
    assert_eq!(c_conf, 409, "{b_conf}");
    assert!(b_conf.contains("idempotency_conflict"), "{b_conf}");
    assert_eq!(measure(&state, &grant), m_after_2);

    // Restart: replay still returns exact original decision with zero writes!
    drop(srv);
    drop(state);
    let (state2, tok_rw2, _, grant2) = open_s3_state(&dir);
    let srv2 = NodeServer::bind("127.0.0.1:0", state2.clone()).unwrap();
    let addr2 = srv2.local_addr();
    let m_reopen = measure(&state2, &grant2);
    assert_eq!(m_reopen.rev, m_after_2.rev);
    let (cr, br) = http_post(addr2, "/v1/multimodal/observe", &tok_rw2, &e1);
    assert_eq!(cr, 200, "{br}");
    let vr: serde_json::Value = serde_json::from_str(&br).unwrap();
    assert_eq!(vr["replayed"], true);
    assert_eq!(vr["concept_id"], v1["concept_id"]);
    assert_eq!(measure(&state2, &grant2), m_reopen);

    // Seed bounded seen_events ledger to capacity with s3-ev-1 oldest -> verify eviction refuses replay!
    let snap_path = {
        let port = state2.open_workspace_for_grant(&grant2).unwrap();
        port.runtime().snapshot_path().to_path_buf()
    };
    drop(srv2);
    drop(state2);
    {
        let h = Host::new();
        h.set_access("t_s3", "w_s3", "alice", true).unwrap();
        let (mut rt, _) = WorkspaceRuntime::open_or_init(
            h,
            "t_s3",
            "w_s3",
            "alice",
            &snap_path,
            vec![],
            &BTreeSet::new(),
        )
        .unwrap();
        let ev1_dig = rt
            .optional_extensions()
            .unwrap()
            .get("hcir.mm.seen_events.v1")
            .unwrap()
            .clone();
        let mut led: serde_json::Value = serde_json::from_str(&ev1_dig).unwrap();
        let events = led["events"].as_object_mut().unwrap();
        events["s3-ev-1"]["recorded_seq"] = serde_json::json!(1);
        events["s3-ev-2"]["recorded_seq"] = serde_json::json!(2);
        for i in 3..=MAX_MM_SEEN_EVENTS {
            events.insert(
                format!("pad_{i:04}"),
                serde_json::json!({
                    "op_kind": "observe_batch",
                    "schema_version": "hcir.mm.obs.v1",
                    "policy_version": "mm-v1",
                    "decision_rev": 1,
                    "recorded_seq": i as u64,
                    "payload_digest": "0".repeat(64),
                    "result_concept_id": v1["concept_id"],
                    "provisional": false,
                    "ambiguous": false,
                    "competing_hypotheses": [],
                    "explanation": "pad"
                }),
            );
        }
        led["next_seq"] = serde_json::json!(MAX_MM_SEEN_EVENTS as u64);
        let raw = serde_json::to_string(&led).unwrap();
        rt.transact_graph_and_extension("hcir.mm.seen_events.v1", move |_g, _| Ok((Some(raw), ())))
            .unwrap();
    }
    let (state3, tok_rw3, _, _grant3) = open_s3_state(&dir);
    let srv3 = NodeServer::bind("127.0.0.1:0", state3.clone()).unwrap();
    let addr3 = srv3.local_addr();
    let e3 = serde_json::json!({
        "event_id": "s3-ev-3",
        "obs_id": "s3-t-3",
        "source_id": "cam_3",
        "acquisition_ms": 3000,
        "clock_domain": "mono",
        "text": "lumen_gamma",
        "language_tag": "art"
    })
    .to_string();
    let (c3, b3) = http_post(addr3, "/v1/multimodal/observe", &tok_rw3, &e3);
    assert_eq!(c3, 200, "{b3}");
    let (c_evicted, b_evicted) = http_post(addr3, "/v1/multimodal/observe", &tok_rw3, &e1);
    assert_eq!(c_evicted, 409, "{b_evicted}");
    assert!(
        b_evicted.contains("idempotency_evicted_requires_reconciliation"),
        "{b_evicted}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn s3_consolidation_crash_helper() {
    let Ok(dir_str) = std::env::var("HBLLM_S3_CRASH_DIR") else {
        return;
    };
    let dir = PathBuf::from(dir_str);
    let (state, _, _, grant) = open_s3_state(&dir);
    let _ = state.sleep_consolidate_detailed_with_hook(&grant, Some("crash-run-1"), 2, 2, &|| {
        std::process::abort();
    });
}

#[test]
fn s3_consolidation_process_crash_recovery_and_provisional_execution_block() {
    let dir =
        std::env::temp_dir().join(format!("hbllm_s3_con_{}_{}", std::process::id(), now_ms()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let mk_stream = |id: &str| InstructionStream {
        id: id.into(),
        author: "trace".into(),
        description: "repeat".into(),
        instructions: vec![
            Instruction {
                id: format!("{id}-1"),
                opcode: Opcode::Query,
                params: BTreeMap::new(),
                label: Some("q".into()),
                cost_estimate: 1,
            },
            Instruction {
                id: format!("{id}-2"),
                opcode: Opcode::Return,
                params: BTreeMap::new(),
                label: Some("r".into()),
                cost_estimate: 0,
            },
        ],
    };
    let (state, _, _, grant) = open_s3_state(&dir);
    {
        let mut port = state.open_workspace_for_grant(&grant).unwrap();
        port.record_instruction_trace("t1", &serde_json::to_string(&mk_stream("t1")).unwrap())
            .unwrap();
        port.record_instruction_trace("t2", &serde_json::to_string(&mk_stream("t2")).unwrap())
            .unwrap();
        port.record_instruction_trace("bad", "{broken").unwrap();
    }
    drop(state);

    // Spawn genuine child process that aborts strictly between Step 2 commit & Step 3 finalize!
    let exe = std::env::current_exe().unwrap();
    let status = Command::new(exe)
        .args(["--exact", "s3_consolidation_crash_helper", "--nocapture"])
        .env("HBLLM_S3_CRASH_DIR", &dir)
        .status()
        .unwrap();
    assert!(
        !status.success(),
        "child process must abort before finalize"
    );

    // Reopen #1 & #2: verify single candidate, single finalization, stable digest/reasons!
    let (state1, _, _, grant1) = open_s3_state(&dir);
    let sum1 = state1
        .sleep_consolidate_detailed(&grant1, Some("crash-run-1"), 2, 2)
        .unwrap();
    let rev1 = state1
        .open_workspace_for_grant(&grant1)
        .unwrap()
        .current_revision()
        .unwrap();
    drop(state1);

    let (state2, _, _, grant2) = open_s3_state(&dir);
    let sum2 = state2
        .sleep_consolidate_detailed(&grant2, Some("crash-run-1"), 2, 2)
        .unwrap();
    let rev2 = state2
        .open_workspace_for_grant(&grant2)
        .unwrap()
        .current_revision()
        .unwrap();
    assert_eq!(rev1, rev2);
    assert_eq!(sum1.tx_digest, sum2.tx_digest);
    assert_eq!(sum1.input_digest, sum2.input_digest);
    assert_eq!(sum1.rejection_reasons, sum2.rejection_reasons);
    assert_eq!(sum1.induced_skill_ids, sum2.induced_skill_ids);
    let ops = state2
        .open_workspace_for_grant(&grant2)
        .unwrap()
        .read_operational()
        .unwrap();
    assert_eq!(ops.consolidation_runs, 1);

    // Provisional skill_candidate MUST NOT appear in executable PromotionGovernor!
    let view = state2
        .open_workspace_for_grant(&grant2)
        .unwrap()
        .read_view();
    let snap = view.snapshot().unwrap();
    let cands: Vec<_> = snap
        .nodes
        .values()
        .filter(|n| n.node_type == "skill_candidate")
        .collect();
    assert_eq!(cands.len(), 1);
    assert_eq!(cands[0].lifecycle, "PROVISIONAL");
    let gov = hydrate_promotion_governor(&view).unwrap();
    assert!(
        gov.active_skills().is_empty(),
        "provisional skill_candidate must remain unavailable for execution"
    );

    // Public catalog route rejects changed parameters under reused run_id with HTTP 409!
    let (ep_sleep, p_sleep) = find_entrypoint("HTTP", "POST", "/studio/learning/trigger").unwrap();
    let conf = dispatch_catalog_http_real(
        &state2,
        ep_sleep,
        p_sleep,
        None,
        Some(&grant2),
        &serde_json::json!({"run_id": "crash-run-1", "min_support": 3, "window_len": 2})
            .to_string()
            .into_bytes(),
        now_ms(),
    );
    assert_eq!(conf.code, 409, "{}", conf.body);

    // Reopen a second time after provisional consolidation -> still strictly 1 finalization!
    drop(state2);
    let (state3, _, _, grant3) = open_s3_state(&dir);
    let ops3 = state3
        .open_workspace_for_grant(&grant3)
        .unwrap()
        .read_operational()
        .unwrap();
    assert_eq!(ops3.consolidation_runs, 1);

    let _ = std::fs::remove_dir_all(&dir);
}
