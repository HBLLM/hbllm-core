#![cfg(feature = "failpoints")]

//! Session 28 M1 authority & durable turn persistence regressions (`R28-01`..`R28-05`, `R28-20`).

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use hbllm_hcir_graph::FastNode;
use hbllm_hcir_kernel::store::{
    arm_persist_failpoint, recovery_record_path, set_persist_pause_hook, PersistFailpoint,
    PersistPausePoint,
};
use hbllm_hcir_kernel::{
    DurableWorkspaceStore, Host, KernelError, RecoveryOp, WorkspaceRuntime,
    RESERVED_REPLAY_EXT_PREFIX,
};

fn node(id: &str, label: &str) -> FastNode {
    let mut properties = HashMap::new();
    properties.insert("label".to_string(), label.to_string());
    FastNode {
        id: id.to_string(),
        node_type: "concept".to_string(),
        lifecycle: "ACTIVE".to_string(),
        properties,
        created_at: 1.0,
    }
}

fn fresh_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("hbllm_s28_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn open_empty_rt(host: &Host, snap: &Path) -> WorkspaceRuntime {
    WorkspaceRuntime::open_or_init(
        host.clone(),
        "t1",
        "w1",
        "alice",
        snap,
        vec![],
        &BTreeSet::new(),
    )
    .unwrap()
    .0
}

fn write_synced_marker(path: &Path, content: &str) {
    use std::io::Write;
    let mut f = std::fs::File::create(path).unwrap();
    f.write_all(content.as_bytes()).unwrap();
    f.sync_all().unwrap();
}

/// R28-01: Wrong operation_id rejected against an IN-MEMORY-ONLY recovery context (`A01`).
#[test]
fn r28_01_in_memory_recovery_op_id_mismatch_denied() {
    let dir = fresh_dir("r28_01");
    let snap = dir.join("ws.snap");
    let host_a = Host::new();
    host_a.set_access("t1", "w1", "alice", true).unwrap();
    host_a
        .set_recovery_admin("t1", "w1", "alice", true)
        .unwrap();
    let ws_a = host_a.open("t1", "w1", "alice").unwrap();
    ws_a.commit_port().upsert_node(node("n1", "v1")).unwrap();
    let (_,) = (DurableWorkspaceStore::save_owned(&snap, &host_a, &ws_a, None).unwrap(),);
    let base_digest = DurableWorkspaceStore::peek_disk_digest(&snap).unwrap();

    // Fence host_a after rename before dir sync (creates recovery.json + in-memory ctx).
    ws_a.commit_port().upsert_node(node("n2", "v2")).unwrap();
    let base_rev = host_a.tx_revision(&ws_a).unwrap();
    arm_persist_failpoint(Some(PersistFailpoint::AfterRenameBeforeDirSync));
    assert!(matches!(
        DurableWorkspaceStore::save_owned(&snap, &host_a, &ws_a, Some(&base_digest)),
        Err(KernelError::UncertainCommit(_))
    ));
    arm_persist_failpoint(None);
    // Remove recovery.json to simulate in-memory-only recovery context while peer advances!
    let rec_path = recovery_record_path(&snap).unwrap();
    let _ = std::fs::remove_file(&rec_path);

    let host_b = Host::new();
    host_b.set_access("t1", "w1", "alice", true).unwrap();
    let ws_b = host_b.open("t1", "w1", "alice").unwrap();
    DurableWorkspaceStore::restore_owned(&snap, &host_b, &ws_b, None, &BTreeSet::new()).unwrap();
    let cur_d = DurableWorkspaceStore::peek_disk_digest(&snap).unwrap();
    ws_b.commit_port().upsert_node(node("n3", "v3")).unwrap();
    DurableWorkspaceStore::save_owned(&snap, &host_b, &ws_b, Some(&cur_d)).unwrap();
    let newer_d = DurableWorkspaceStore::peek_disk_digest(&snap).unwrap();

    // Wrong operation_id MUST be DENIED against in-memory-only context!
    let wrong_cap = host_a
        .issue_recovery_capability(
            &ws_a,
            RecoveryOp::ReconcileAuthoritative,
            &snap,
            Some("wrong-op"),
        )
        .unwrap();
    assert_eq!(
        DurableWorkspaceStore::reconcile_fenced_authorized(
            &wrong_cap,
            &snap,
            &host_a,
            &ws_a,
            base_rev,
            &newer_d,
            &BTreeSet::new(),
        )
        .err(),
        Some(KernelError::Denied)
    );
    assert!(matches!(
        ws_a.read_view().node_count(),
        Err(KernelError::UncertainCommit(_))
    ));

    // Exact authoritative operation_id succeeds!
    let exact_op = DurableWorkspaceStore::peek_recovery_operation_id(&snap, &host_a, &ws_a)
        .unwrap()
        .unwrap();
    let ok_cap = host_a
        .issue_recovery_capability(
            &ws_a,
            RecoveryOp::ReconcileAuthoritative,
            &snap,
            Some(&exact_op),
        )
        .unwrap();
    DurableWorkspaceStore::reconcile_fenced_authorized(
        &ok_cap,
        &snap,
        &host_a,
        &ws_a,
        base_rev,
        &newer_d,
        &BTreeSet::new(),
    )
    .unwrap();
    assert!(ws_a.read_view().get_node("n3").unwrap().is_some());
    let _ = std::fs::remove_dir_all(&dir);
}

/// R28-02: Wrong operation_id rejected against a LEGACY `.fence` sidecar (`A01`).
#[test]
fn r28_02_legacy_fence_op_id_mismatch_denied() {
    let dir = fresh_dir("r28_02");
    let snap = dir.join("legacy.snap");
    let fence_path = snap.with_extension("fence");
    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    host.set_recovery_admin("t1", "w1", "alice", true).unwrap();
    let ws = host.open("t1", "w1", "alice").unwrap();
    ws.commit_port().upsert_node(node("n1", "v1")).unwrap();
    ws.commit_port().upsert_node(node("n2", "v2")).unwrap();
    ws.commit_port().upsert_node(node("n3", "v3")).unwrap();
    DurableWorkspaceStore::save_owned(&snap, &host, &ws, None).unwrap();
    let newer_d = DurableWorkspaceStore::peek_disk_digest(&snap).unwrap();

    // Plant a valid Session 22 legacy `.fence` sidecar representing older base=0, cand=1.
    let legacy = serde_json::json!({
        "partition": { "tenant_id": "t1", "workspace_id": "w1", "principal_id": "alice" },
        "storage_key": "legacy",
        "base_revision": 0,
        "candidate_revision": 1,
        "candidate_digest": "old_cand_digest"
    });
    let legacy_bytes = serde_json::to_vec(&legacy).unwrap();
    std::fs::write(&fence_path, &legacy_bytes).unwrap();

    let h_fresh = Host::new();
    h_fresh.set_access("t1", "w1", "alice", true).unwrap();
    h_fresh
        .set_recovery_admin("t1", "w1", "alice", true)
        .unwrap();
    let ws_f = h_fresh.open("t1", "w1", "alice").unwrap();

    // Wrong op_id MUST return Denied and leave `.fence` bytes untouched!
    let wrong_cap = h_fresh
        .issue_recovery_capability(
            &ws_f,
            RecoveryOp::ReconcileAuthoritative,
            &snap,
            Some("stale-op"),
        )
        .unwrap();
    assert_eq!(
        DurableWorkspaceStore::reconcile_fenced_authorized(
            &wrong_cap,
            &snap,
            &h_fresh,
            &ws_f,
            0,
            &newer_d,
            &BTreeSet::new(),
        )
        .err(),
        Some(KernelError::Denied)
    );
    assert_eq!(std::fs::read(&fence_path).unwrap(), legacy_bytes);

    // Exact derived legacy op_id succeeds and clears `.fence`!
    let exact_op = DurableWorkspaceStore::peek_recovery_operation_id(&snap, &h_fresh, &ws_f)
        .unwrap()
        .unwrap();
    let ok_cap = h_fresh
        .issue_recovery_capability(
            &ws_f,
            RecoveryOp::ReconcileAuthoritative,
            &snap,
            Some(&exact_op),
        )
        .unwrap();
    DurableWorkspaceStore::reconcile_fenced_authorized(
        &ok_cap,
        &snap,
        &h_fresh,
        &ws_f,
        0,
        &newer_d,
        &BTreeSet::new(),
    )
    .unwrap();
    assert!(!fence_path.exists());
    let _ = std::fs::remove_dir_all(&dir);
}

/// R28-03, R28-04, R28-05, R28-20: Replay record protected from extension overwrite;
/// failed durable turn persistence creates zero live replay record; genuine SIGABRT
/// after durable turn commit recovers idempotently in a fresh process.
#[test]
fn r28_03_04_05_20_durable_turn_protection_failure_and_crash_replay() {
    const CRASH_ENV: &str = "HBLLM_S28_DURABLE_TURN_CRASH";
    if let Ok(dir_s) = std::env::var(CRASH_ENV) {
        let dir = PathBuf::from(dir_s);
        let snap = dir.join("turn.snap");
        let h = Host::new();
        h.set_access("t1", "w1", "alice", true).unwrap();
        let mut rt = open_empty_rt(&h, &snap);
        let m = dir.join("marker.txt");
        set_persist_pause_hook(Some(Arc::new(move |pt| {
            if pt == PersistPausePoint::AfterRecoveryCompletedBeforeRemove {
                write_synced_marker(&m, "MARKER:TURN_COMMITTED");
                std::process::abort();
            }
        })));
        let _ = rt.execute_durable_turn(
            "vm_turn",
            "crash-k1",
            "digest-crash-1",
            vec![node("n_crash", "durable")],
            |rev, count| {
                Ok(serde_json::json!({
                    "idempotency_key": "crash-k1",
                    "payload_digest": "digest-crash-1",
                    "meaning": {
                        "language_tag": "en",
                        "original_text_digest": "0000000000000000000000000000000000000000000000000000000000000000",
                        "tokens": [],
                        "slots": {},
                        "dominant_script": "other"
                    },
                    "retrieved_node_count": count,
                    "memory_committed": true,
                    "sensor_recorded": false,
                    "action_status": "none",
                    "revision_after": rev,
                    "receipt_digest": "rcpt-crash-1",
                    "replayed": false
                })
                .to_string())
            },
            || Ok(()),
        );
        unreachable!();
    }

    let dir = fresh_dir("r28_03_20");
    let snap = dir.join("turn.snap");
    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    let mut rt = open_empty_rt(&host, &snap);
    let ws = host.open("t1", "w1", "alice").unwrap();

    // R28-05: Reserved replay prefix rejected on ordinary `set_optional_extension`!
    assert_eq!(
        ws.commit_port()
            .set_optional_extension(format!("{RESERVED_REPLAY_EXT_PREFIX}k1"), "forged")
            .err(),
        Some(KernelError::Denied)
    );

    // R28-03: Failure before snapshot rename leaves ZERO live node AND ZERO replay record!
    arm_persist_failpoint(Some(PersistFailpoint::BeforeRename));
    assert!(rt
        .execute_durable_turn(
            "vm_turn",
            "fail-k1",
            "digest-fail-1",
            vec![node("n_fail", "should-not-exist")],
            |rev, count| {
                Ok(serde_json::json!({
                    "idempotency_key": "fail-k1",
                    "payload_digest": "digest-fail-1",
                    "meaning": {
                        "language_tag": "en",
                        "original_text_digest": "0000000000000000000000000000000000000000000000000000000000000000",
                        "tokens": [],
                        "slots": {},
                        "dominant_script": "other"
                    },
                    "retrieved_node_count": count,
                    "memory_committed": true,
                    "sensor_recorded": false,
                    "action_status": "none",
                    "revision_after": rev,
                    "receipt_digest": "rcpt-fail-1",
                    "replayed": false
                })
                .to_string())
            },
            || Ok(()),
        )
        .is_err());
    arm_persist_failpoint(None);
    assert!(ws.read_view().get_node("n_fail").unwrap().is_none());
    assert!(rt.get_replay_record("fail-k1").unwrap().is_none());

    // R28-04 & R28-20: Genuine SIGABRT after durable turn commit before finalize/response!
    let exe = std::env::current_exe().unwrap();
    let out = Command::new(&exe)
        .args([
            "--exact",
            "r28_03_04_05_20_durable_turn_protection_failure_and_crash_replay",
        ])
        .env(CRASH_ENV, &dir)
        .output()
        .unwrap();
    assert!(!out.status.success());
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        assert_eq!(out.status.signal(), Some(6));
    }
    assert_eq!(
        std::fs::read_to_string(dir.join("marker.txt")).unwrap(),
        "MARKER:TURN_COMMITTED"
    );

    // Fresh process recovers & replays EXACT committed turn without duplicate mutation!
    let h_next = Host::new();
    h_next.set_access("t1", "w1", "alice", true).unwrap();
    let mut rt_next = open_empty_rt(&h_next, &snap);
    let (rec, replayed) = rt_next
        .execute_durable_turn(
            "vm_turn",
            "crash-k1",
            "digest-crash-1",
            vec![node("n_crash", "durable")],
            |_, _| panic!("must NOT rebuild response on replay!"),
            || Ok(()),
        )
        .unwrap();
    assert!(replayed);
    assert_eq!(rec.payload_digest, "digest-crash-1");
    let ws_next = h_next.open("t1", "w1", "alice").unwrap();
    assert!(ws_next.read_view().get_node("n_crash").unwrap().is_some());
    assert_eq!(ws_next.read_view().node_count().unwrap(), 1);
    let _ = std::fs::remove_dir_all(&dir);
}
