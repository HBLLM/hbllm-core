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
                DurableIndexReceipt::from_persisted_bytes(t, "replacement", b"replacement")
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
            let bytes = std::fs::read(&ip_b)
                .map_err(|e| hbllm_hcir_kernel::KernelError::Io(e.to_string()))?;
            DurableIndexReceipt::from_persisted_bytes(t, "sunflower", &bytes)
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
