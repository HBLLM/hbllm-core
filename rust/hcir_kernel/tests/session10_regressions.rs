//! Regression tests covering Session 10 items 1–7 in `hbllm_hcir_kernel`.

use std::collections::{BTreeSet, HashMap};

use hbllm_hcir_graph::FastNode;
use hbllm_hcir_kernel::{
    DurableIndexReceipt, DurablePublicationStore, DurableWorkspaceStore, Host, KernelError,
    ProjectionKind, PublishOutcome,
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
    let artifact_path = dir.join("stolen.out");
    assert_eq!(
        DurablePublicationStore::execute_coordinated_publish_for_ws(
            &ledger,
            &host,
            &ws1,
            &t2[0],
            "stolen",
            |t| {
                std::fs::write(&artifact_path, b"stolen")
                    .map_err(|e| KernelError::Io(e.to_string()))?;
                DurableIndexReceipt::from_persisted_file_for_adapter(
                    "test-adapter/1.0",
                    t,
                    "stolen",
                    &artifact_path,
                )
            }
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
    ws.commit_port()
        .commit_knowledge(
            node("n1", "ok"),
            "doc",
            "ok",
            "v1",
            &[ProjectionKind::SearchIndex],
        )
        .unwrap();
    DurableWorkspaceStore::save_owned(&snap, &host, &ws, None).unwrap();

    // Inject a foreign partition record into the on-disk JSON and recompute nothing ->
    // or verify valid JSON with foreign key fails with Conflict/Denied on restore_owned.
    let mut val: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&snap).unwrap()).unwrap();
    val["body"]["publication"]["docs"]["13:foreign::p::k:doc"] = val["body"]["publication"]["docs"]
        .as_object()
        .unwrap()
        .values()
        .next()
        .unwrap()
        .clone();
    std::fs::write(&snap, serde_json::to_vec(&val).unwrap()).unwrap();
    assert!(matches!(
        DurableWorkspaceStore::restore_owned(&snap, &host, &ws, Some(1), &BTreeSet::new()),
        Err(KernelError::Conflict) | Err(KernelError::Denied)
    ));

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

    let artifact_path = dir.join("rendered.out");
    assert_eq!(
        DurablePublicationStore::execute_coordinated_publish_for_ws(
            &ledger,
            &host,
            &alice,
            &tickets[0],
            "rendered",
            |t| {
                std::fs::write(&artifact_path, b"rendered")
                    .map_err(|e| KernelError::Io(e.to_string()))?;
                DurableIndexReceipt::from_persisted_file_for_adapter(
                    "test-adapter/1.0",
                    t,
                    "rendered",
                    &artifact_path,
                )
            }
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

    ws.commit_port()
        .set_optional_extension("future.ext", "opaque-42")
        .unwrap();
    DurableWorkspaceStore::save_owned(&snap, &host, &ws, None).unwrap();

    let digest1 = DurableWorkspaceStore::peek_disk_digest(&snap).unwrap();

    // Load -> modify -> save with stale CAS digest fails without overwriting.
    let (_h, _d, rev1) =
        DurableWorkspaceStore::restore_owned(&snap, &host, &ws, Some(2), &BTreeSet::new()).unwrap();
    assert_eq!(
        host.optional_extensions(&ws)
            .unwrap()
            .get("future.ext")
            .map(String::as_str),
        Some("opaque-42")
    );
    ws.commit_port().upsert_node(node("n2", "v2")).unwrap();

    assert_eq!(
        DurableWorkspaceStore::save_owned(&snap, &host, &ws, Some("stale-digest")),
        Err(KernelError::StaleRevision)
    );

    // Save with matching CAS digest succeeds and preserves optional extensions.
    DurableWorkspaceStore::save_owned(&snap, &host, &ws, Some(&digest1)).unwrap();

    // Orphan temp file simulating interrupted write must not affect reload.
    std::fs::write(snap.with_extension("tmp.99999"), b"{corrupt").unwrap();
    let host2 = Host::new();
    host2.set_access("t1", "w1", "alice", true).unwrap();
    let ws2 = host2.open("t1", "w1", "alice").unwrap();
    let (_h2, _d2, rev2) =
        DurableWorkspaceStore::restore_owned(&snap, &host2, &ws2, None, &BTreeSet::new()).unwrap();
    assert!(rev2 > rev1);
    assert_eq!(
        host2
            .optional_extensions(&ws2)
            .unwrap()
            .get("future.ext")
            .map(String::as_str),
        Some("opaque-42")
    );
    assert_eq!(ws2.read_view().node_count().unwrap(), 2);

    let _ = std::fs::remove_dir_all(&dir);
}
