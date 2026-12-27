//! Session 12: Coordinated two-phase G20 publication tests against real
//! `hbllm_semantic_search::NativeHybridSpanIndex`.
//!
//! Covers:
//! 1. Worker A paused AFTER `begin_publish_for_ws` approval while Worker B commits,
//!    publishes, and persists `r3` ("sunflower"); resuming A returns `Superseded`
//!    and NEVER invokes A's index-write closure.
//! 2. Crash/error during derived index write leaves `pending` intact on disk so a
//!    fresh recovery pass replays and converges cleanly.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::thread;

use hbllm_hcir_kernel::{
    DurableIndexReceipt, DurablePublicationStore, Host, KernelError, ProjectionKind, PublishOutcome,
};
use hbllm_semantic_search::NativeHybridSpanIndex;

#[test]
fn g20_pause_after_approval_never_writes_stale_index() {
    let dir = std::env::temp_dir().join(format!("hbllm_g20_coord_pause_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let ledger_path = dir.join("pub.json");
    let index_path = dir.join("search.hbhs");

    let host = Arc::new(Host::new());
    host.set_access("t1", "w1", "alice", true).unwrap();
    let ws_a = Arc::new(host.open("t1", "w1", "alice").unwrap());
    let ws_b = Arc::new(host.open("t1", "w1", "alice").unwrap());
    let index = Arc::new(Mutex::new(NativeHybridSpanIndex::new()));

    // Worker A commits r2 ("replacement").
    let t_r2 = DurablePublicationStore::commit_document_for_ws(
        &ledger_path,
        &host,
        &ws_a,
        "doc1",
        "replacement",
        "v1",
        ProjectionKind::SearchIndex,
    )
    .unwrap();

    let approved_barrier = Arc::new(Barrier::new(2));
    let r3_done_barrier = Arc::new(Barrier::new(2));
    let stale_write_called = Arc::new(AtomicBool::new(false));

    let b1 = Arc::clone(&approved_barrier);
    let b2 = Arc::clone(&r3_done_barrier);
    let host_a = Arc::clone(&host);
    let ws_a_thr = Arc::clone(&ws_a);
    let lp_a = ledger_path.clone();
    let called_a = Arc::clone(&stale_write_called);
    let ip_a = index_path.clone();
    let worker_a = thread::spawn(move || {
        // Phase 1: Worker A obtains approval. Ticket must STILL remain pending.
        let approval = DurablePublicationStore::begin_publish_for_ws(
            &lp_a,
            &host_a,
            &ws_a_thr,
            &t_r2,
            "replacement",
        )
        .unwrap();
        assert_eq!(approval, PublishOutcome::Published);
        assert_eq!(
            DurablePublicationStore::pending_tickets_for_ws(&lp_a, &host_a, &ws_a_thr)
                .unwrap()
                .len(),
            1
        );

        // Pause Worker A AFTER approval and BEFORE index mutation.
        b1.wait();
        b2.wait();

        // Resume Worker A through the coordinated boundary -> must be Superseded
        // and MUST NOT invoke the index mutation closure.
        DurablePublicationStore::execute_coordinated_publish_for_ws(
            &lp_a,
            &host_a,
            &ws_a_thr,
            &t_r2,
            "replacement",
            |t| {
                called_a.store(true, Ordering::SeqCst);
                DurableIndexReceipt::from_persisted_file_for_adapter(
                    "native_hybrid_span_index/1.0",
                    t,
                    "replacement",
                    &ip_a,
                )
            },
        )
        .unwrap()
    });

    // Wait until Worker A has received approval, then Worker B commits & publishes r3.
    approved_barrier.wait();
    let t_r3 = DurablePublicationStore::commit_document_for_ws(
        &ledger_path,
        &host,
        &ws_b,
        "doc1",
        "sunflower",
        "v1",
        ProjectionKind::SearchIndex,
    )
    .unwrap();
    let idx_b = Arc::clone(&index);
    let ip_b = index_path.clone();
    let out_b = DurablePublicationStore::execute_coordinated_publish_for_ws(
        &ledger_path,
        &host,
        &ws_b,
        &t_r3,
        "sunflower",
        |t| {
            let mut idx = idx_b.lock().unwrap();
            idx.remove_document("t1", "doc1");
            idx.upsert_span(
                "t1".into(),
                "s1".into(),
                "doc1".into(),
                0,
                "sunflower".into(),
                vec![],
                vec![],
                None,
            );
            idx.save_snapshot(ip_b.to_str().unwrap())
                .map_err(|e| KernelError::Io(e.to_string()))?;
            DurableIndexReceipt::from_persisted_file_for_adapter(
                "native_hybrid_span_index/1.0",
                t,
                "sunflower",
                &ip_b,
            )
        },
    )
    .unwrap();
    assert_eq!(out_b, PublishOutcome::Published);

    r3_done_barrier.wait();
    assert_eq!(worker_a.join().unwrap(), PublishOutcome::Superseded);
    assert!(
        !stale_write_called.load(Ordering::SeqCst),
        "stale worker A must never invoke derived index mutation closure"
    );

    // Two independent snapshot restarts confirm r3 canonical, 0 r2 hits, 1 r3 hit, 0 pending.
    for _ in 0..2 {
        let reopened =
            NativeHybridSpanIndex::load_from_snapshot(index_path.to_str().unwrap()).unwrap();
        assert_eq!(
            reopened
                .query("t1", "replacement", 10, None, None, None)
                .len(),
            0
        );
        assert_eq!(
            reopened
                .query("t1", "sunflower", 10, None, None, None)
                .len(),
            1
        );
        assert!(
            DurablePublicationStore::pending_tickets_for_ws(&ledger_path, &host, &ws_b)
                .unwrap()
                .is_empty()
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn g20_failure_before_index_persist_retains_pending_for_recovery() {
    let dir = std::env::temp_dir().join(format!("hbllm_g20_coord_crash_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let ledger_path = dir.join("pub.json");
    let index_path = dir.join("search.hbhs");

    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    let ws = host.open("t1", "w1", "alice").unwrap();

    let ticket = DurablePublicationStore::commit_document_for_ws(
        &ledger_path,
        &host,
        &ws,
        "doc1",
        "durable-item",
        "v1",
        ProjectionKind::SearchIndex,
    )
    .unwrap();

    // Simulate crash/IO failure between approval and durable index write.
    let res = DurablePublicationStore::execute_coordinated_publish_for_ws(
        &ledger_path,
        &host,
        &ws,
        &ticket,
        "durable-item",
        |_t| {
            Err(KernelError::Io(
                "simulated crash before index persist".into(),
            ))
        },
    );
    assert!(matches!(res, Err(KernelError::Io(_))));

    // Pending ticket MUST remain durable and visible MUST remain empty.
    let pending =
        DurablePublicationStore::pending_tickets_for_ws(&ledger_path, &host, &ws).unwrap();
    assert_eq!(pending.len(), 1);
    assert!(DurablePublicationStore::get_visible_for_ws(
        &ledger_path,
        &host,
        &ws,
        "doc1",
        &ProjectionKind::SearchIndex,
    )
    .unwrap()
    .is_none());

    // Automatic recovery replays the retained pending ticket and persists the index.
    let recovery_out = DurablePublicationStore::execute_coordinated_publish_for_ws(
        &ledger_path,
        &host,
        &ws,
        &pending[0],
        "durable-item",
        |t| {
            let mut idx = NativeHybridSpanIndex::new();
            idx.upsert_span(
                "t1".into(),
                "s1".into(),
                "doc1".into(),
                0,
                "durable-item".into(),
                vec![],
                vec![],
                None,
            );
            idx.save_snapshot(index_path.to_str().unwrap())
                .map_err(|e| KernelError::Io(e.to_string()))?;
            DurableIndexReceipt::from_persisted_file_for_adapter(
                "native_hybrid_span_index/1.0",
                t,
                "durable-item",
                &index_path,
            )
        },
    )
    .unwrap();
    assert_eq!(recovery_out, PublishOutcome::Published);
    assert!(
        DurablePublicationStore::pending_tickets_for_ws(&ledger_path, &host, &ws)
            .unwrap()
            .is_empty()
    );

    let reopened = NativeHybridSpanIndex::load_from_snapshot(index_path.to_str().unwrap()).unwrap();
    assert_eq!(
        reopened
            .query("t1", "durable-item", 10, None, None, None)
            .len(),
        1
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn g20_crash_after_index_persist_before_ledger_confirm_recovers_idempotently() {
    let dir =
        std::env::temp_dir().join(format!("hbllm_g20_crash_after_idx_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let ledger_path = dir.join("pub.json");
    let index_path = dir.join("search.hbhs");

    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    let ws = host.open("t1", "w1", "alice").unwrap();

    // 1. Commit r2 ("crash-item") -> pending == 1.
    let ticket = DurablePublicationStore::commit_document_for_ws(
        &ledger_path,
        &host,
        &ws,
        "doc1",
        "crash-item",
        "v1",
        ProjectionKind::SearchIndex,
    )
    .unwrap();

    // 2. Persist derived index snapshot, then simulate crash/kill before ledger confirmation.
    let crash_res = DurablePublicationStore::execute_coordinated_publish_for_ws(
        &ledger_path,
        &host,
        &ws,
        &ticket,
        "crash-item",
        |_t| {
            let mut idx = NativeHybridSpanIndex::new();
            idx.upsert_span(
                "t1".into(),
                "s1".into(),
                "doc1".into(),
                0,
                "crash-item".into(),
                vec![],
                vec![],
                None,
            );
            idx.save_snapshot(index_path.to_str().unwrap())
                .map_err(|e| KernelError::Io(e.to_string()))?;
            Err(KernelError::Io(
                "simulated process termination after index persist".into(),
            ))
        },
    );
    assert!(matches!(crash_res, Err(KernelError::Io(_))));

    // Ledger still retains pending ticket even though index snapshot is already persisted.
    let pending =
        DurablePublicationStore::pending_tickets_for_ws(&ledger_path, &host, &ws).unwrap();
    assert_eq!(pending.len(), 1);
    assert!(DurablePublicationStore::get_visible_for_ws(
        &ledger_path,
        &host,
        &ws,
        "doc1",
        &ProjectionKind::SearchIndex,
    )
    .unwrap()
    .is_none());

    // 3. Automatic recovery replays pending ticket idempotently and confirms ledger.
    let rec1 = DurablePublicationStore::execute_coordinated_publish_for_ws(
        &ledger_path,
        &host,
        &ws,
        &pending[0],
        "crash-item",
        |t| {
            let mut idx = NativeHybridSpanIndex::new();
            idx.upsert_span(
                "t1".into(),
                "s1".into(),
                "doc1".into(),
                0,
                "crash-item".into(),
                vec![],
                vec![],
                None,
            );
            idx.save_snapshot(index_path.to_str().unwrap())
                .map_err(|e| KernelError::Io(e.to_string()))?;
            DurableIndexReceipt::from_persisted_file_for_adapter(
                "native_hybrid_span_index/1.0",
                t,
                "crash-item",
                &index_path,
            )
        },
    )
    .unwrap();
    assert_eq!(rec1, PublishOutcome::Published);

    // 4. Repeated replay returns DuplicateReceipt (idempotent) with zero extra writes.
    let rec2 = DurablePublicationStore::execute_coordinated_publish_for_ws(
        &ledger_path,
        &host,
        &ws,
        &ticket,
        "crash-item",
        |_t| panic!("duplicate replay must not rewrite index"),
    )
    .unwrap();
    assert_eq!(rec2, PublishOutcome::DuplicateReceipt);

    // 5. Two independent restarts confirm 1 hit and 0 pending.
    for _ in 0..2 {
        let reopened =
            NativeHybridSpanIndex::load_from_snapshot(index_path.to_str().unwrap()).unwrap();
        assert_eq!(
            reopened
                .query("t1", "crash-item", 10, None, None, None)
                .len(),
            1
        );
        assert!(
            DurablePublicationStore::pending_tickets_for_ws(&ledger_path, &host, &ws)
                .unwrap()
                .is_empty()
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn g20_genuine_abort_after_index_persist_auto_recovers_in_fresh_process() {
    use std::process::Command;

    let dir = std::env::temp_dir().join(format!("hbllm_g20_real_abort_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let ledger = dir.join("pub.json");
    let artifact = dir.join("proj.out");
    let bin = env!("CARGO_BIN_EXE_hcir-fixture-runner");

    // 1. Spawn child that commits, persists artifact bytes, and calls std::process::abort().
    let crash_out = Command::new(bin)
        .args([
            "pub-crash-after-index",
            ledger.to_str().unwrap(),
            artifact.to_str().unwrap(),
            "t1::w1::alice",
            "doc-abort",
            "survives-abort",
        ])
        .output()
        .unwrap();
    assert!(
        !crash_out.status.success(),
        "expected abnormal termination via abort()"
    );
    assert_eq!(
        std::fs::read_to_string(&artifact).unwrap(),
        "survives-abort"
    );

    // 2. Fresh process auto-recovers pending work WITHOUT manual ticket resubmission.
    let rec1 = Command::new(bin)
        .args([
            "pub-recover",
            ledger.to_str().unwrap(),
            artifact.to_str().unwrap(),
            "t1::w1::alice",
        ])
        .output()
        .unwrap();
    assert!(
        rec1.status.success(),
        "pub-recover failed: {}",
        String::from_utf8_lossy(&rec1.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&rec1.stdout).trim(), "1");

    // 3. Second fresh recovery run is idempotent (0 newly recovered).
    let rec2 = Command::new(bin)
        .args([
            "pub-recover",
            ledger.to_str().unwrap(),
            artifact.to_str().unwrap(),
            "t1::w1::alice",
        ])
        .output()
        .unwrap();
    assert!(rec2.status.success());
    assert_eq!(String::from_utf8_lossy(&rec2.stdout).trim(), "0");

    // 4. Fresh status check confirms live, visible, and zero pending.
    let status = Command::new(bin)
        .args([
            "pub-status",
            ledger.to_str().unwrap(),
            "t1::w1::alice",
            "doc-abort",
        ])
        .output()
        .unwrap();
    assert!(status.status.success());
    assert_eq!(
        String::from_utf8_lossy(&status.stdout).trim(),
        "live=survives-abort visible=survives-abort pending=0"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
