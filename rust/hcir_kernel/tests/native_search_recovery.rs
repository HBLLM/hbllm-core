//! Item 7: Real native G20 search recovery test exercising `hbllm_semantic_search::NativeHybridSpanIndex`
//! together with `hbllm_hcir_kernel::DurablePublicationStore` under overlapping workers,
//! stale generation rejection, and two independent snapshot restarts.

use std::sync::{Arc, Barrier, Mutex};
use std::thread;

use hbllm_hcir_kernel::{
    DurableIndexReceipt, DurablePublicationStore, Host, ProjectionKind, PublishOutcome,
};
use hbllm_semantic_search::NativeHybridSpanIndex;

#[test]
fn g20_real_native_search_overlapping_workers_and_two_restarts() {
    let dir = std::env::temp_dir().join(format!("hbllm_g20_native_search_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let ledger_path = dir.join("pub.json");
    let index_path = dir.join("search.hbhs");

    let host = Arc::new(Host::new());
    host.set_access("t1", "w1", "alice", true).unwrap();
    let ws_a = Arc::new(host.open("t1", "w1", "alice").unwrap());
    let ws_b = Arc::new(host.open("t1", "w1", "alice").unwrap());

    let index = Arc::new(Mutex::new(NativeHybridSpanIndex::new()));

    // Worker A commits r2 ("replacement") and pauses at barrier before publishing.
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

    let barrier_r2_read = Arc::new(Barrier::new(2));
    let barrier_r3_done = Arc::new(Barrier::new(2));

    let b1_a = Arc::clone(&barrier_r2_read);
    let b2_a = Arc::clone(&barrier_r3_done);
    let host_a = Arc::clone(&host);
    let ws_a_thr = Arc::clone(&ws_a);
    let idx_a = Arc::clone(&index);
    let lp_a = ledger_path.clone();
    let ip_a = index_path.clone();
    let worker_a = thread::spawn(move || {
        // Worker A has read r2 bytes and waits while Worker B commits & publishes r3.
        b1_a.wait();
        b2_a.wait();
        DurablePublicationStore::execute_coordinated_publish_for_ws(
            &lp_a,
            &host_a,
            &ws_a_thr,
            &t_r2,
            "replacement",
            |t| {
                let mut idx = idx_a.lock().unwrap();
                idx.upsert_span(
                    "t1".into(),
                    "s1".into(),
                    "doc1".into(),
                    0,
                    "replacement".into(),
                    vec![],
                    vec![],
                    None,
                );
                idx.save_snapshot(ip_a.to_str().unwrap())
                    .map_err(|e| hbllm_hcir_kernel::KernelError::Io(e.to_string()))?;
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

    // Worker B waits until Worker A has read r2, then commits & publishes r3 ("sunflower").
    barrier_r2_read.wait();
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
                .map_err(|e| hbllm_hcir_kernel::KernelError::Io(e.to_string()))?;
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

    // Release Worker A -> must receive Superseded and leave search index untouched.
    barrier_r3_done.wait();
    assert_eq!(worker_a.join().unwrap(), PublishOutcome::Superseded);

    // Two independent restarts from disk snapshot + durable publication ledger.
    for _ in 0..2 {
        let reopened_idx =
            NativeHybridSpanIndex::load_from_snapshot(index_path.to_str().unwrap()).unwrap();
        let rep_hits = reopened_idx.query("t1", "replacement", 10, None, None, None);
        let sun_hits = reopened_idx.query("t1", "sunflower", 10, None, None, None);
        assert_eq!(rep_hits.len(), 0, "stale r2 hit leaked after reopen");
        assert_eq!(sun_hits.len(), 1, "expected exactly 1 r3 sunflower hit");

        let vis = DurablePublicationStore::get_visible_for_ws(
            &ledger_path,
            &host,
            &ws_b,
            "doc1",
            &ProjectionKind::SearchIndex,
        )
        .unwrap();
        assert_eq!(vis.map(|p| p.payload), Some("sunflower".to_string()));
        assert!(
            DurablePublicationStore::pending_tickets_for_ws(&ledger_path, &host, &ws_b)
                .unwrap()
                .is_empty()
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn g20_genuine_abort_inside_native_search_publish_auto_recovers() {
    use std::path::PathBuf;
    use std::process::Command;

    const CHILD_ENV: &str = "HBLLM_G20_NATIVE_ABORT_DIR";
    if let Ok(dir_str) = std::env::var(CHILD_ENV) {
        let dir = PathBuf::from(dir_str);
        let ledger_path = dir.join("pub.json");
        let index_path = dir.join("search.hbhs");
        let host = Host::new();
        host.set_access("t1", "w1", "alice", true).unwrap();
        let ws = host.open("t1", "w1", "alice").unwrap();
        let _ticket = DurablePublicationStore::commit_document_for_ws(
            &ledger_path,
            &host,
            &ws,
            "doc-native-abort",
            "real-index-survives",
            "v1",
            ProjectionKind::SearchIndex,
        )
        .unwrap();
        let mut idx = NativeHybridSpanIndex::new();
        idx.upsert_span(
            "t1".into(),
            "s1".into(),
            "doc-native-abort".into(),
            0,
            "real-index-survives".into(),
            vec![],
            vec![],
            None,
        );
        idx.save_snapshot(index_path.to_str().unwrap()).unwrap();
        // Genuine forced termination AFTER real NativeHybridSpanIndex persistence
        // and BEFORE ledger confirmation.
        std::process::abort();
    }

    let dir = std::env::temp_dir().join(format!("hbllm_g20_native_abort_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let ledger_path = dir.join("pub.json");
    let index_path = dir.join("search.hbhs");

    let exe = std::env::current_exe().unwrap();
    let child_out = Command::new(exe)
        .args([
            "--exact",
            "g20_genuine_abort_inside_native_search_publish_auto_recovers",
        ])
        .env(CHILD_ENV, &dir)
        .output()
        .unwrap();
    assert!(
        !child_out.status.success(),
        "expected abnormal termination from std::process::abort()"
    );
    assert!(index_path.is_file());

    // Fresh initialization + automatic recovery WITHOUT manual ticket resubmission.
    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    let ws = host.open("t1", "w1", "alice").unwrap();
    assert_eq!(
        DurablePublicationStore::pending_tickets_for_ws(&ledger_path, &host, &ws)
            .unwrap()
            .len(),
        1
    );

    let rec1 =
        DurablePublicationStore::recover_pending_for_ws(&ledger_path, &host, &ws, |t, payload| {
            let mut idx = NativeHybridSpanIndex::load_from_snapshot(index_path.to_str().unwrap())
                .unwrap_or_else(|_| NativeHybridSpanIndex::new());
            idx.remove_document("t1", &t.doc_id);
            idx.upsert_span(
                "t1".into(),
                "s1".into(),
                t.doc_id.clone(),
                0,
                payload.to_string(),
                vec![],
                vec![],
                None,
            );
            idx.save_snapshot(index_path.to_str().unwrap())
                .map_err(|e| hbllm_hcir_kernel::KernelError::Io(e.to_string()))?;
            DurableIndexReceipt::from_persisted_file(t, payload, &index_path)
        })
        .unwrap();
    assert_eq!(rec1, 1);

    // Second recovery pass is a no-op (idempotent).
    let rec2 =
        DurablePublicationStore::recover_pending_for_ws(&ledger_path, &host, &ws, |t, payload| {
            DurableIndexReceipt::from_persisted_file(t, payload, &index_path)
        })
        .unwrap();
    assert_eq!(rec2, 0);

    // Two independent snapshot restarts verify 1 hit and 0 pending.
    for _ in 0..2 {
        let reopened =
            NativeHybridSpanIndex::load_from_snapshot(index_path.to_str().unwrap()).unwrap();
        assert_eq!(
            reopened
                .query("t1", "real-index-survives", 10, None, None, None)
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
