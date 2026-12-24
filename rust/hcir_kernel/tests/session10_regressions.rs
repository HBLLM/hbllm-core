//! Regression tests covering Session 10 items 1–7 in `hbllm_hcir_kernel`.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use hbllm_hcir_graph::FastNode;
use hbllm_hcir_kernel::{
    DurableIndexReceipt, DurablePublicationStore, DurableWorkspaceStore, Host, KernelError,
    ProjectionKind, PublicationLedger, PublishOutcome,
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

#[test]
fn item1_injective_partition_identity_avoids_delimiter_collision() {
    let host = Host::new();
    host.set_access("a::b", "c", "d", true).unwrap();
    host.set_access("a", "b::c", "d", true).unwrap();
    let ws1 = host.open("a::b", "c", "d").unwrap();
    let ws2 = host.open("a", "b::c", "d").unwrap();

    let dir = std::env::temp_dir().join(format!("hbllm_s10_item1_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let ledger = dir.join("pub.json");

    let t1 = DurablePublicationStore::commit_projections_for_ws(
        &ledger,
        &host,
        &ws1,
        "doc",
        "ws1-secret",
        "v1",
        &[ProjectionKind::SearchIndex],
    )
    .unwrap();
    let t2 = DurablePublicationStore::commit_projections_for_ws(
        &ledger,
        &host,
        &ws2,
        "doc",
        "ws2-secret",
        "v1",
        &[ProjectionKind::SearchIndex],
    )
    .unwrap();
    assert_ne!(t1[0].partition_key, t2[0].partition_key);
    assert_eq!(
        DurablePublicationStore::execute_coordinated_publish_for_ws(
            &ledger,
            &host,
            &ws1,
            &t2[0],
            "stolen",
            |t| DurableIndexReceipt::from_persisted_bytes(t, "stolen", b"stolen")
        ),
        Err(KernelError::Denied)
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn item2_snapshot_rejects_foreign_publication_records() {
    let dir = std::env::temp_dir().join(format!("hbllm_s10_item2_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let snap = dir.join("snap.json");

    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    let ws = host.open("t1", "w1", "alice").unwrap();
    ws.commit_port().upsert_node(node("n1", "ok")).unwrap();

    let mut foreign_ledger = PublicationLedger::new();
    foreign_ledger
        .commit_document(
            "foreign::p::k",
            "doc",
            "bad",
            "v1",
            ProjectionKind::SearchIndex,
        )
        .unwrap();

    assert_eq!(
        DurableWorkspaceStore::save(&snap, &host, &ws, &foreign_ledger),
        Err(KernelError::Denied)
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn item4_workspace_scoped_read_publish_tombstone_and_recovery() {
    let dir = std::env::temp_dir().join(format!("hbllm_s10_item4_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let ledger = dir.join("pub.json");

    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    host.set_access("t2", "w1", "bob", true).unwrap();
    let alice = host.open("t1", "w1", "alice").unwrap();
    let bob = host.open("t2", "w1", "bob").unwrap();

    let tickets = DurablePublicationStore::commit_projections_for_ws(
        &ledger,
        &host,
        &alice,
        "d1",
        "v1-body",
        "tv1",
        &[ProjectionKind::SearchIndex],
    )
    .unwrap();
    assert_eq!(
        DurablePublicationStore::pending_tickets_for_ws(&ledger, &host, &alice)
            .unwrap()
            .len(),
        1
    );
    assert!(
        DurablePublicationStore::pending_tickets_for_ws(&ledger, &host, &bob)
            .unwrap()
            .is_empty()
    );

    assert_eq!(
        DurablePublicationStore::execute_coordinated_publish_for_ws(
            &ledger,
            &host,
            &alice,
            &tickets[0],
            "rendered",
            |t| DurableIndexReceipt::from_persisted_bytes(t, "rendered", b"rendered")
        ),
        Ok(PublishOutcome::Published)
    );
    assert_eq!(
        DurablePublicationStore::get_visible_for_ws(
            &ledger,
            &host,
            &alice,
            "d1",
            &ProjectionKind::SearchIndex
        )
        .unwrap()
        .map(|p| p.payload),
        Some("rendered".to_string())
    );

    DurablePublicationStore::commit_tombstone_for_ws(&ledger, &host, &alice, "d1").unwrap();
    assert!(DurablePublicationStore::get_visible_for_ws(
        &ledger,
        &host,
        &alice,
        "d1",
        &ProjectionKind::SearchIndex
    )
    .unwrap()
    .is_none());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn item5_6_7_extensions_roundtrip_cas_save_and_orphan_tmp_ignored() {
    let dir = std::env::temp_dir().join(format!("hbllm_s10_item567_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let snap = dir.join("ws.json");

    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    let ws = host.open("t1", "w1", "alice").unwrap();
    ws.commit_port().upsert_node(node("n1", "v1")).unwrap();

    let mut ext = BTreeMap::new();
    ext.insert("future.ext".to_string(), "opaque-42".to_string());
    DurableWorkspaceStore::save_initial(
        &snap,
        &host,
        &ws,
        &PublicationLedger::new(),
        ext.clone(),
        BTreeSet::new(),
    )
    .unwrap();

    let digest1 = DurableWorkspaceStore::peek_disk_digest(&snap).unwrap();

    // Load -> modify -> save with stale CAS digest fails without overwriting.
    let loaded =
        DurableWorkspaceStore::load_snapshot_full(&snap, &host, &ws, None, &BTreeSet::new())
            .unwrap();
    assert_eq!(loaded.optional_extensions, ext);
    ws.commit_port().upsert_node(node("n2", "v2")).unwrap();

    assert_eq!(
        DurableWorkspaceStore::save_replace(
            &snap,
            &host,
            &ws,
            &loaded.publication,
            "stale-digest",
            loaded.optional_extensions.clone(),
            loaded.required_features.clone(),
        ),
        Err(KernelError::StaleRevision)
    );

    // Save with matching CAS digest succeeds and preserves optional extensions.
    DurableWorkspaceStore::save_replace(
        &snap,
        &host,
        &ws,
        &loaded.publication,
        &digest1,
        loaded.optional_extensions,
        loaded.required_features,
    )
    .unwrap();

    // Orphan temp file simulating interrupted write must not affect reload.
    std::fs::write(snap.with_extension("tmp.99999"), b"{corrupt").unwrap();
    let host2 = Host::new();
    host2.set_access("t1", "w1", "alice", true).unwrap();
    let ws2 = host2.open("t1", "w1", "alice").unwrap();
    let reloaded =
        DurableWorkspaceStore::load_snapshot_full(&snap, &host2, &ws2, None, &BTreeSet::new())
            .unwrap();
    assert_eq!(reloaded.optional_extensions, ext);
    assert_eq!(ws2.read_view().node_count().unwrap(), 2);

    let _ = std::fs::remove_dir_all(&dir);
}
