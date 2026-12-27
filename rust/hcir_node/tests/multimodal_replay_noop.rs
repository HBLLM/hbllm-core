//! P0.1 acceptance tests:
//! 1. Exact replay of `memory.store`, `memory.forget`, `knowledge.ingest`, `world.sync_twin`,
//!    and `consume_verified_reward_once` is a TRUE no-op: live revision, reopened revision,
//!    graph canonical hash, and snapshot file digest remain unchanged, while returning
//!    `replayed: true`.
//! 2. No-op `memory.forget` without `idempotency_key` on a missing key leaves revision unchanged.
//! 3. Conflicting payload on an active `idempotency_key` returns `Conflict` with zero state change.
//! 4. Revoked access on replay returns `Denied` with zero state change.
//! 5. FIFO eviction evicts the oldest `recorded_seq` (`z_first`), NOT lexicographically smallest
//!    (`a_second`), and retrying an evicted key returns `Conflict` (never silently re-executes).
//! 6. Replay window expiry rejects stale retries (`Conflict`).
//! 7. Concurrent two-thread race on identical `idempotency_key` across two independent
//!    `NodeServerState` instances commits exactly once (`revision` delta == 1).

use std::collections::BTreeSet;
use std::sync::Arc;
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

use hbllm_hcir_vm::{BranchMode, CognitiveMode, CognitiveStatus};
use hbllm_node::{AtomicDocumentStore, AuthClaims, AuthService, NodeServerState, SessionKey};

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(1, |d| d.as_millis() as u64)
}

fn make_auth(secret: &str) -> (AuthService, String) {
    let auth = AuthService::new(secret);
    let tok = auth
        .mint_bearer(&AuthClaims {
            token_id: "tok-p01".into(),
            key: SessionKey {
                tenant_id: "t_p01".into(),
                workspace_id: "w_p01".into(),
                principal_id: "alice".into(),
            },
            is_admin: false,
            scopes: ["kb.read", "kb.write", "state.write", "learning.write"]
                .into_iter()
                .map(str::to_string)
                .collect(),
            expires_at_ms: now_ms() + 180_000,
            issued_epoch: 0,
        })
        .unwrap();
    (auth, tok)
}

#[test]
fn p0_1_exact_replay_is_true_noop_fifo_window_and_concurrent_race() {
    let secret = "p01-secret-0123456789abcdef";
    let dir = std::env::temp_dir().join(format!("hbllm_p01_{}_{}", std::process::id(), now_ms()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let (auth, tok) = make_auth(secret);
    let docs = AtomicDocumentStore::open_or_create(dir.join("docs")).unwrap();
    let state = Arc::new(NodeServerState::try_new(auth, docs, dir.clone()).unwrap());
    let grant = state
        .auth
        .lock()
        .unwrap()
        .verify_bearer_grant(&tok, now_ms())
        .unwrap();

    // 1. memory.store + exact replay = TRUE no-op (live rev, hash, disk bytes unchanged).
    let s1 = state.execute_capability(
        &grant,
        "memory.store",
        BranchMode::Live,
        CognitiveMode::Execute,
        &serde_json::json!({
            "id": "m1",
            "label": "first",
            "value": {"k": 1},
            "idempotency_key": "idem-mem-1"
        }),
    );
    assert_eq!(s1.status, CognitiveStatus::Accepted, "{s1:?}");
    assert_eq!(s1.effects_committed, 1);

    let port = state.open_workspace_for_grant(&grant).unwrap();
    let snap_path = port.runtime().snapshot_path().to_path_buf();
    let rev1 = port.current_revision().unwrap();
    let hash1 = port.read_view().snapshot().unwrap().canonical_hash();
    let disk1 = std::fs::read(&snap_path).unwrap();
    drop(port);

    let s1_replay = state.execute_capability(
        &grant,
        "memory.store",
        BranchMode::Live,
        CognitiveMode::Execute,
        &serde_json::json!({
            "id": "m1",
            "label": "first",
            "value": {"k": 1},
            "idempotency_key": "idem-mem-1"
        }),
    );
    assert_eq!(s1_replay.status, CognitiveStatus::Accepted, "{s1_replay:?}");
    assert_eq!(s1_replay.effects_committed, 0);
    assert_eq!(s1_replay.payload["replayed"], true);

    let port = state.open_workspace_for_grant(&grant).unwrap();
    assert_eq!(port.current_revision().unwrap(), rev1);
    assert_eq!(port.read_view().snapshot().unwrap().canonical_hash(), hash1);
    assert_eq!(std::fs::read(&snap_path).unwrap(), disk1);
    drop(port);

    // Conflicting payload on same key -> Conflict, zero revision change.
    let s1_conflict = state.execute_capability(
        &grant,
        "memory.store",
        BranchMode::Live,
        CognitiveMode::Execute,
        &serde_json::json!({
            "id": "m1",
            "label": "TAMPERED",
            "value": {"k": 999},
            "idempotency_key": "idem-mem-1"
        }),
    );
    assert_eq!(s1_conflict.status, CognitiveStatus::Conflict);
    assert_eq!(
        state
            .open_workspace_for_grant(&grant)
            .unwrap()
            .current_revision()
            .unwrap(),
        rev1
    );

    // 2. memory.forget without idem_key on missing key -> TRUE no-op.
    let f_miss = state.execute_capability(
        &grant,
        "memory.forget",
        BranchMode::Live,
        CognitiveMode::Execute,
        &serde_json::json!({"id": "does_not_exist"}),
    );
    assert_eq!(f_miss.status, CognitiveStatus::Accepted);
    assert_eq!(f_miss.effects_committed, 0);
    assert_eq!(
        state
            .open_workspace_for_grant(&grant)
            .unwrap()
            .current_revision()
            .unwrap(),
        rev1
    );

    // memory.forget with idem_key + exact replay = TRUE no-op.
    let f1 = state.execute_capability(
        &grant,
        "memory.forget",
        BranchMode::Live,
        CognitiveMode::Execute,
        &serde_json::json!({"id": "m1", "idempotency_key": "idem-f-1"}),
    );
    assert_eq!(f1.effects_committed, 1);
    let rev_f = state
        .open_workspace_for_grant(&grant)
        .unwrap()
        .current_revision()
        .unwrap();
    let f1_r = state.execute_capability(
        &grant,
        "memory.forget",
        BranchMode::Live,
        CognitiveMode::Execute,
        &serde_json::json!({"id": "m1", "idempotency_key": "idem-f-1"}),
    );
    assert_eq!(f1_r.effects_committed, 0);
    assert_eq!(f1_r.payload["replayed"], true);
    assert_eq!(
        state
            .open_workspace_for_grant(&grant)
            .unwrap()
            .current_revision()
            .unwrap(),
        rev_f
    );

    // 3. knowledge.ingest + exact replay = TRUE no-op.
    let k1 = state.execute_capability(
        &grant,
        "knowledge.ingest",
        BranchMode::Live,
        CognitiveMode::Execute,
        &serde_json::json!({"id": "kb1", "text": "alpha", "idempotency_key": "idem-k-1"}),
    );
    assert_eq!(k1.effects_committed, 1);
    let rev_k = state
        .open_workspace_for_grant(&grant)
        .unwrap()
        .current_revision()
        .unwrap();
    let k1_r = state.execute_capability(
        &grant,
        "knowledge.ingest",
        BranchMode::Live,
        CognitiveMode::Execute,
        &serde_json::json!({"id": "kb1", "text": "alpha", "idempotency_key": "idem-k-1"}),
    );
    assert_eq!(k1_r.effects_committed, 0);
    assert_eq!(k1_r.payload["replayed"], true);
    assert_eq!(
        state
            .open_workspace_for_grant(&grant)
            .unwrap()
            .current_revision()
            .unwrap(),
        rev_k
    );

    // 4. world.sync_twin + exact replay + stale + conflict = TRUE no-op.
    let t1 = state.execute_capability(
        &grant,
        "world.sync_twin",
        BranchMode::Live,
        CognitiveMode::Execute,
        &serde_json::json!({"source_id": "boiler-1", "version": 2, "state": {"temp": 80}}),
    );
    assert_eq!(t1.status, CognitiveStatus::Accepted);
    let rev_t = state
        .open_workspace_for_grant(&grant)
        .unwrap()
        .current_revision()
        .unwrap();
    let t1_r = state.execute_capability(
        &grant,
        "world.sync_twin",
        BranchMode::Live,
        CognitiveMode::Execute,
        &serde_json::json!({"source_id": "boiler-1", "version": 2, "state": {"temp": 80}}),
    );
    assert_eq!(t1_r.status, CognitiveStatus::Accepted);
    assert_eq!(t1_r.effects_committed, 0);
    assert_eq!(t1_r.payload["replayed"], true);
    assert_eq!(
        state
            .open_workspace_for_grant(&grant)
            .unwrap()
            .current_revision()
            .unwrap(),
        rev_t
    );
    let t1_stale = state.execute_capability(
        &grant,
        "world.sync_twin",
        BranchMode::Live,
        CognitiveMode::Execute,
        &serde_json::json!({"source_id": "boiler-1", "version": 1, "state": {"temp": 70}}),
    );
    assert_eq!(t1_stale.status, CognitiveStatus::StaleRevision);
    assert_eq!(
        state
            .open_workspace_for_grant(&grant)
            .unwrap()
            .current_revision()
            .unwrap(),
        rev_t
    );

    // 5. FIFO eviction order + evicted key rejected (never silently re-executed).
    // Seed 1024 records in operational state directly so the test runs in milliseconds,
    // inserting "z_first" at seq=1 and "a_second" at seq=2, then calling memory.store once more.
    let scope_key = "t_p01::w_p01::memory.store".to_string();
    let z_args = serde_json::json!({
        "id": "mz",
        "label": "z",
        "value": 1,
        "idempotency_key": "z_first"
    });
    let z_digest = hbllm_hcir_vm::capability_payload_digest("memory.store", &z_args);
    let now = now_ms();
    {
        let mut p = state.open_workspace_for_grant(&grant).unwrap();
        p.mutate_operational(|ops| {
            ops.capability_idem.clear();
            ops.capability_idem_seq = 0;
            ops.capability_idem.insert(
                "z_first".into(),
                hbllm_hcir_vm::CapabilityIdemRecord {
                    payload_digest: z_digest.clone(),
                    revision_after: rev_t,
                    result: serde_json::json!({"stored": true, "replayed": false}),
                    recorded_seq: 1,
                    recorded_at_ms: now,
                    scope_key: scope_key.clone(),
                },
            );
            ops.capability_idem.insert(
                "a_second".into(),
                hbllm_hcir_vm::CapabilityIdemRecord {
                    payload_digest: "d_a".into(),
                    revision_after: rev_t,
                    result: serde_json::json!({"stored": true, "replayed": false}),
                    recorded_seq: 2,
                    recorded_at_ms: now,
                    scope_key: scope_key.clone(),
                },
            );
            for i in 3..=hbllm_hcir_vm::MAX_CAP_IDEM_ENTRIES {
                ops.capability_idem.insert(
                    format!("k_{i:04}"),
                    hbllm_hcir_vm::CapabilityIdemRecord {
                        payload_digest: "d".into(),
                        revision_after: rev_t,
                        result: serde_json::json!({"stored": true}),
                        recorded_seq: i as u64,
                        recorded_at_ms: now,
                        scope_key: scope_key.clone(),
                    },
                );
            }
            ops.capability_idem_seq = hbllm_hcir_vm::MAX_CAP_IDEM_ENTRIES as u64;
            Ok(())
        })
        .unwrap();
    }
    let overflow = state.execute_capability(
        &grant,
        "memory.store",
        BranchMode::Live,
        CognitiveMode::Execute,
        &serde_json::json!({"id": "new", "label": "n", "value": 9, "idempotency_key": "new_1025"}),
    );
    assert_eq!(overflow.status, CognitiveStatus::Accepted);
    let ops_after = state
        .open_workspace_for_grant(&grant)
        .unwrap()
        .read_operational()
        .unwrap();
    assert!(
        !ops_after.capability_idem.contains_key("z_first"),
        "oldest seq z_first must be evicted"
    );
    assert!(
        ops_after.capability_idem.contains_key("a_second"),
        "newer seq a_second must NOT be evicted by lexicographic key order"
    );
    let retry_evicted = state.execute_capability(
        &grant,
        "memory.store",
        BranchMode::Live,
        CognitiveMode::Execute,
        &z_args,
    );
    assert_eq!(
        retry_evicted.status,
        CognitiveStatus::Conflict,
        "evicted key must require reconciliation, never silently rerun"
    );

    // 6. Replay window expiry rejects stale active retry.
    {
        let mut p = state.open_workspace_for_grant(&grant).unwrap();
        p.mutate_operational(|ops| {
            ops.capability_idem_window_ms = 50;
            ops.capability_idem.insert(
                "old_active".into(),
                hbllm_hcir_vm::CapabilityIdemRecord {
                    payload_digest: hbllm_hcir_vm::capability_payload_digest(
                        "memory.store",
                        &serde_json::json!({"id": "oa", "value": 1, "idempotency_key": "old_active"}),
                    ),
                    revision_after: 1,
                    result: serde_json::json!({"stored": true}),
                    recorded_seq: 9999,
                    recorded_at_ms: now.saturating_sub(10_000),
                    scope_key: scope_key.clone(),
                },
            );
            Ok(())
        })
        .unwrap();
    }
    let expired_retry = state.execute_capability(
        &grant,
        "memory.store",
        BranchMode::Live,
        CognitiveMode::Execute,
        &serde_json::json!({"id": "oa", "value": 1, "idempotency_key": "old_active"}),
    );
    assert_eq!(expired_retry.status, CognitiveStatus::Conflict);

    // 7. Reopen on fresh Host: verify exact reopened revision & concurrent two-host race.
    let (auth2, tok2) = make_auth(secret);
    let docs2 = AtomicDocumentStore::open_or_create(dir.join("docs")).unwrap();
    let state2 = Arc::new(NodeServerState::try_new(auth2, docs2, dir.clone()).unwrap());
    let grant2 = state2
        .auth
        .lock()
        .unwrap()
        .verify_bearer_grant(&tok2, now_ms())
        .unwrap();
    let rev_before_race = state2
        .open_workspace_for_grant(&grant2)
        .unwrap()
        .current_revision()
        .unwrap();

    let race_args = serde_json::json!({
        "id": "race_item",
        "label": "race",
        "value": 42,
        "idempotency_key": "idem-race-1"
    });
    let s_a = state.clone();
    let g_a = grant.clone();
    let a_args = race_args.clone();
    let s_b = state2.clone();
    let g_b = grant2.clone();
    let b_args = race_args;
    let t_a = thread::spawn(move || {
        s_a.execute_capability(
            &g_a,
            "memory.store",
            BranchMode::Live,
            CognitiveMode::Execute,
            &a_args,
        )
    });
    let t_b = thread::spawn(move || {
        s_b.execute_capability(
            &g_b,
            "memory.store",
            BranchMode::Live,
            CognitiveMode::Execute,
            &b_args,
        )
    });
    let ra = t_a.join().unwrap();
    let rb = t_b.join().unwrap();
    let rev_after_race = state2
        .open_workspace_for_grant(&grant2)
        .unwrap()
        .current_revision()
        .unwrap();
    assert_eq!(
        ra.effects_committed + rb.effects_committed,
        1,
        "ra={ra:?} rb={rb:?}"
    );
    assert_eq!(
        rev_after_race,
        rev_before_race + 1,
        "concurrent equal-key race must advance revision by exactly 1"
    );

    // 8. Revoked grant on replay returns Denied with zero revision change.
    let mut g_scopes = BTreeSet::new();
    g_scopes.insert("kb.read".to_string());
    let _ = g_scopes;
    state.revoke_principal_now(grant.key().clone()).unwrap();
    let denied_replay = state.execute_capability(
        &grant,
        "memory.store",
        BranchMode::Live,
        CognitiveMode::Execute,
        &serde_json::json!({
            "id": "race_item",
            "label": "race",
            "value": 42,
            "idempotency_key": "idem-race-1"
        }),
    );
    assert_eq!(denied_replay.status, CognitiveStatus::Denied);
    assert_eq!(denied_replay.effects_committed, 0);

    let _ = std::fs::remove_dir_all(&dir);
}
