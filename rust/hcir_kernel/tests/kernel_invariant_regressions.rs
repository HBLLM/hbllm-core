//! Regression tests covering review items 1–8 from the 90e31b88 continuation checklist.

use std::collections::{BTreeSet, HashMap};

use hbllm_hcir_graph::FastNode;
use hbllm_hcir_kernel::{
    DurableIndexReceipt, DurablePublicationStore, DurableWorkspaceStore, EvidenceId, Host,
    KernelError, ProjectionKind, PublishOutcome, SupportEntry, SupportSnapshot,
};

fn node_with_props(id: &str, props: &[(&str, &str)]) -> FastNode {
    let mut properties = HashMap::new();
    for (k, v) in props {
        properties.insert((*k).to_string(), (*v).to_string());
    }
    FastNode {
        id: id.to_string(),
        node_type: "concept".to_string(),
        lifecycle: "ACTIVE".to_string(),
        properties,
        created_at: 1.0,
    }
}

#[test]
fn item1_canonical_snapshot_bytes_are_deterministic_across_hashmap_orders() {
    let dir = std::env::temp_dir().join(format!("hbllm_item1_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let s1 = dir.join("s1.json");
    let s2 = dir.join("s2.json");

    let host1 = Host::new();
    host1.set_access("t1", "w1", "u1", true).unwrap();
    let ws1 = host1.open("t1", "w1", "u1").unwrap();

    ws1.commit_port()
        .upsert_node(node_with_props("n1", &[("z", "9"), ("a", "1"), ("m", "5")]))
        .unwrap();
    DurableWorkspaceStore::save_owned(&s1, &host1, &ws1, None).unwrap();

    // Independent host with identical partition & tx_revision=1, opposite HashMap insertion order.
    let host2 = Host::new();
    host2.set_access("t1", "w1", "u1", true).unwrap();
    let ws2 = host2.open("t1", "w1", "u1").unwrap();
    ws2.commit_port()
        .upsert_node(node_with_props("n1", &[("m", "5"), ("z", "9"), ("a", "1")]))
        .unwrap();
    DurableWorkspaceStore::save_owned(&s2, &host2, &ws2, None).unwrap();

    let b1 = std::fs::read(&s1).unwrap();
    let b2 = std::fs::read(&s2).unwrap();
    assert_eq!(b1, b2);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn item2_and_6_workspace_bound_persistent_multi_projection_scheduling() {
    let dir = std::env::temp_dir().join(format!("hbllm_item2_6_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let ledger_path = dir.join("pub.json");

    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    host.set_access("t2", "w1", "bob", true).unwrap();
    let alice = host.open("t1", "w1", "alice").unwrap();
    let bob = host.open("t2", "w1", "bob").unwrap();

    let tickets = DurablePublicationStore::commit_projections_for_ws(
        &ledger_path,
        &host,
        &alice,
        "doc1",
        "hello-world",
        "v2",
        &[
            ProjectionKind::SearchIndex,
            ProjectionKind::GraphMaterialization,
        ],
    )
    .unwrap();
    assert_eq!(tickets.len(), 2);
    assert_eq!(tickets[0].generation, tickets[1].generation);

    let artifact_path = dir.join("artifact.out");
    let write_receipt = |t: &hbllm_hcir_kernel::DerivedWorkTicket, payload: &str| {
        std::fs::write(&artifact_path, payload.as_bytes())
            .map_err(|e| KernelError::Io(e.to_string()))?;
        DurableIndexReceipt::from_persisted_file_for_adapter(
            "test-adapter/1.0",
            t,
            payload,
            &artifact_path,
        )
    };

    // Cross-workspace publish rejected.
    assert_eq!(
        DurablePublicationStore::execute_coordinated_publish_for_ws(
            &ledger_path,
            &host,
            &bob,
            &tickets[0],
            "spoofed",
            |t| write_receipt(t, "spoofed")
        ),
        Err(KernelError::Denied)
    );

    // Authorized publish succeeds for each kind independently.
    assert_eq!(
        DurablePublicationStore::execute_coordinated_publish_for_ws(
            &ledger_path,
            &host,
            &alice,
            &tickets[0],
            "search-ok",
            |t| write_receipt(t, "search-ok")
        ),
        Ok(PublishOutcome::Published)
    );
    assert_eq!(
        DurablePublicationStore::execute_coordinated_publish_for_ws(
            &ledger_path,
            &host,
            &alice,
            &tickets[1],
            "graph-ok",
            |t| write_receipt(t, "graph-ok")
        ),
        Ok(PublishOutcome::Published)
    );

    // Item 7: mismatched transform_version on duplicate ticket rejected.
    let mut bad_transform = tickets[0].clone();
    bad_transform.transform_version = "v999".to_string();
    assert_eq!(
        DurablePublicationStore::execute_coordinated_publish_for_ws(
            &ledger_path,
            &host,
            &alice,
            &bad_transform,
            "search-ok",
            |t| write_receipt(t, "search-ok")
        ),
        Ok(PublishOutcome::Superseded)
    );

    // Revoked workspace handle denied.
    host.revoke("t1", "w1", "alice").unwrap();
    assert_eq!(
        DurablePublicationStore::commit_projections_for_ws(
            &ledger_path,
            &host,
            &alice,
            "doc1",
            "blocked",
            "v2",
            &[ProjectionKind::SearchIndex],
        ),
        Err(KernelError::Denied)
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn item3_equal_version_source_cannot_bypass_whole_override() {
    let src_late = EvidenceId([7; 16]);
    let snap = SupportSnapshot::default()
        .plan_whole_override(SupportEntry {
            version: 8,
            weight_millionths: 200_000,
        })
        .unwrap()
        .unwrap();

    // Both older AND equal-version source updates behind a whole override are StaleRevision.
    assert_eq!(
        snap.add_source(
            src_late,
            SupportEntry {
                version: 8,
                weight_millionths: 900_000,
            }
        ),
        Err(KernelError::StaleRevision)
    );
    assert_eq!(snap.effective_support_millionths(), 200_000);

    // Strictly newer version succeeds.
    let next = snap
        .add_source(
            src_late,
            SupportEntry {
                version: 9,
                weight_millionths: 900_000,
            },
        )
        .unwrap()
        .unwrap();
    assert_eq!(next.effective_support_millionths(), 900_000);
}

#[test]
fn item8_optional_extensions_round_trip_losslessly_through_snapshot() {
    let dir = std::env::temp_dir().join(format!("hbllm_item8_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let snap_path = dir.join("ext.json");

    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    let ws = host.open("t1", "w1", "alice").unwrap();
    ws.commit_port()
        .upsert_node(node_with_props("n1", &[("k", "v")]))
        .unwrap();

    ws.commit_port()
        .set_optional_extension("future.meta", "preserve-exact-value")
        .unwrap();
    DurableWorkspaceStore::save_owned(&snap_path, &host, &ws, None).unwrap();

    let host2 = Host::new();
    host2.set_access("t1", "w1", "alice", true).unwrap();
    let ws2 = host2.open("t1", "w1", "alice").unwrap();
    DurableWorkspaceStore::restore_owned(&snap_path, &host2, &ws2, None, &BTreeSet::new()).unwrap();
    assert_eq!(
        host2
            .optional_extensions(&ws2)
            .unwrap()
            .get("future.meta")
            .map(String::as_str),
        Some("preserve-exact-value")
    );

    let _ = std::fs::remove_dir_all(&dir);
}
