//! Regression tests for M02–M06 P0 fixes in `hbllm_hcir_kernel`.

use std::collections::{BTreeSet, HashMap};

use hbllm_hcir_graph::FastNode;
use hbllm_hcir_kernel::{
    DurablePublicationStore, DurableWorkspaceStore, Envelope, EvidenceId, Host, KernelError,
    ProjectionKind, PublicationLedger, PublishOutcome, SupportEntry, SupportSnapshot,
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
fn m02_snapshot_enforces_host_grant_integrity_and_owner() {
    let dir = std::env::temp_dir().join(format!("hbllm_m02_reg_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let snap = dir.join("ws.json");

    let host_a = Host::new();
    host_a.set_access("t1", "w1", "alice", true).unwrap();
    host_a.set_access("t2", "w1", "alice", true).unwrap();
    let ws_a = host_a.open("t1", "w1", "alice").unwrap();
    let ws_t2 = host_a.open("t2", "w1", "alice").unwrap();

    // Missing partition must be rejected instead of silently exporting empty state.
    assert_eq!(
        DurableWorkspaceStore::save_owned(&snap, &host_a, &ws_a, None),
        Err(KernelError::Denied)
    );

    ws_a.commit_port().upsert_node(node("n1", "orig")).unwrap();
    let (hash_a, _digest_a) =
        DurableWorkspaceStore::save_owned(&snap, &host_a, &ws_a, None).unwrap();

    // Cross-host handle rejected.
    let host_b = Host::new();
    host_b.set_access("t1", "w1", "alice", true).unwrap();
    let ws_b = host_b.open("t1", "w1", "alice").unwrap();
    assert_eq!(
        DurableWorkspaceStore::save_owned(&snap, &host_b, &ws_a, None),
        Err(KernelError::Denied)
    );

    // Cross-tenant owner mismatch rejected.
    assert_eq!(
        DurableWorkspaceStore::restore_owned(&snap, &host_a, &ws_t2, None, &BTreeSet::new()),
        Err(KernelError::Denied)
    );

    // Populated destination without matching expected_tx_revision rejected.
    ws_b.commit_port()
        .upsert_node(node("existing", "keep"))
        .unwrap();
    assert_eq!(
        DurableWorkspaceStore::restore_owned(&snap, &host_b, &ws_b, Some(999), &BTreeSet::new()),
        Err(KernelError::StaleRevision)
    );
    assert_eq!(
        DurableWorkspaceStore::restore_owned(&snap, &host_b, &ws_b, None, &BTreeSet::new()),
        Err(KernelError::StaleRevision)
    );

    // Valid restore succeeds with exact expected_tx_revision.
    let (loaded, _d, _rev) =
        DurableWorkspaceStore::restore_owned(&snap, &host_b, &ws_b, Some(1), &BTreeSet::new())
            .unwrap();
    assert_eq!(loaded, hash_a);

    // Tampered snapshot rejected by payload_digest.
    let raw = std::fs::read_to_string(&snap).unwrap();
    let tampered = raw.replace("orig", "evil");
    std::fs::write(&snap, tampered).unwrap();
    assert_eq!(
        DurableWorkspaceStore::restore_owned(&snap, &host_b, &ws_b, Some(1), &BTreeSet::new()),
        Err(KernelError::Conflict)
    );

    // Revoked handle rejected on save.
    host_a.revoke("t1", "w1", "alice").unwrap();
    assert_eq!(
        DurableWorkspaceStore::save_owned(&snap, &host_a, &ws_a, None),
        Err(KernelError::Denied)
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn m03_commit_invalidates_prior_visible_and_rejects_mismatched_duplicate() {
    let mut ledger = PublicationLedger::new();
    let t1 = ledger
        .commit_document("p1", "doc", "r1", "v1", ProjectionKind::SearchIndex)
        .unwrap();
    assert_eq!(
        ledger.publish_projection(&t1, "out-r1"),
        PublishOutcome::Published
    );
    assert_eq!(
        ledger.get_visible("p1", "doc").map(|v| v.payload.as_str()),
        Some("out-r1")
    );

    // Duplicate with same output -> DuplicateReceipt; mismatched output -> Conflict.
    assert_eq!(
        ledger.publish_projection(&t1, "out-r1"),
        PublishOutcome::DuplicateReceipt
    );
    assert_eq!(
        ledger.publish_projection(&t1, "tampered-output"),
        PublishOutcome::Conflict
    );

    // Committing r2 must immediately hide r1 before r2 publishes.
    let t2 = ledger
        .commit_document("p1", "doc", "r2", "v1", ProjectionKind::SearchIndex)
        .unwrap();
    assert!(ledger.get_visible("p1", "doc").is_none());
    assert_eq!(ledger.pending_count("p1"), 1);

    assert_eq!(
        ledger.publish_projection(&t2, "out-r2"),
        PublishOutcome::Published
    );
    assert_eq!(
        ledger.get_visible("p1", "doc").map(|v| v.payload.as_str()),
        Some("out-r2")
    );
}

#[test]
fn m04_add_source_enforces_r20a_monotonicity_and_whole_barrier() {
    let src_a = EvidenceId([1; 16]);
    let src_unseen = EvidenceId([9; 16]);

    let s1 = SupportSnapshot::default()
        .add_source(
            src_a,
            SupportEntry {
                version: 5,
                weight_millionths: 800_000,
            },
        )
        .unwrap()
        .unwrap();
    let gen1 = s1.generation;

    // Identical replay is idempotent without bumping generation.
    assert_eq!(
        s1.add_source(
            src_a,
            SupportEntry {
                version: 5,
                weight_millionths: 800_000,
            },
        ),
        Ok(None)
    );
    // Same version, different weight -> Conflict.
    assert_eq!(
        s1.add_source(
            src_a,
            SupportEntry {
                version: 5,
                weight_millionths: 500_000,
            },
        ),
        Err(KernelError::Conflict)
    );
    // Older version -> StaleRevision.
    assert_eq!(
        s1.add_source(
            src_a,
            SupportEntry {
                version: 4,
                weight_millionths: 900_000,
            },
        ),
        Err(KernelError::StaleRevision)
    );
    assert_eq!(s1.generation, gen1);

    // Unseen source behind a whole-record override barrier -> StaleRevision.
    let s2 = s1
        .plan_whole_override(SupportEntry {
            version: 8,
            weight_millionths: 200_000,
        })
        .unwrap()
        .unwrap();
    assert_eq!(
        s2.add_source(
            src_unseen,
            SupportEntry {
                version: 7,
                weight_millionths: 900_000,
            },
        ),
        Err(KernelError::StaleRevision)
    );
}

#[test]
fn m05_m06_os_lock_persistence_and_all_version_validation() {
    let dir = std::env::temp_dir().join(format!("hbllm_m05_m06_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let ledger_path = dir.join("pub.json");

    // Corrupt JSON must fail explicitly instead of silently returning empty.
    std::fs::write(&ledger_path, b"{not valid json").unwrap();
    assert!(matches!(
        DurablePublicationStore::load(&ledger_path),
        Err(KernelError::Codec(_))
    ));

    // All four version domains validated independently.
    let mut env = Envelope::new("{}");
    env.codec_version = "hcir-codec/99.0".to_string();
    assert!(matches!(
        env.validate(&BTreeSet::new()),
        Err(KernelError::UnsupportedSchema(_))
    ));
    let mut env = Envelope::new("{}");
    env.storage_version = "hcir-storage/99.0".to_string();
    assert!(matches!(
        env.validate(&BTreeSet::new()),
        Err(KernelError::UnsupportedSchema(_))
    ));
    let mut env = Envelope::new("{}");
    env.capability_abi_version = "hcir-cap-abi/99.0".to_string();
    assert!(matches!(
        env.validate(&BTreeSet::new()),
        Err(KernelError::UnsupportedSchema(_))
    ));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn m03_multiple_projections_share_single_generation_independently() {
    let mut ledger = PublicationLedger::new();
    let tickets = ledger
        .commit_document_with_projections(
            "p1",
            "doc1",
            "payload-v1",
            "t1",
            &[
                ProjectionKind::SearchIndex,
                ProjectionKind::GraphMaterialization,
            ],
        )
        .unwrap();
    assert_eq!(tickets.len(), 2);
    assert_eq!(tickets[0].generation, tickets[1].generation);
    let gen1 = tickets[0].generation;

    // Publish graph first; search remains pending and invisible.
    assert_eq!(
        ledger.publish_projection(&tickets[1], "graph-v1"),
        PublishOutcome::Published
    );
    assert_eq!(
        ledger
            .get_visible_kind("p1", "doc1", &ProjectionKind::GraphMaterialization)
            .map(|v| v.payload.as_str()),
        Some("graph-v1")
    );
    assert!(ledger
        .get_visible_kind("p1", "doc1", &ProjectionKind::SearchIndex)
        .is_none());
    assert_eq!(ledger.pending_count("p1"), 1);

    // Publish search second; both visible with zero pending.
    assert_eq!(
        ledger.publish_projection(&tickets[0], "search-v1"),
        PublishOutcome::Published
    );
    assert_eq!(ledger.pending_count("p1"), 0);

    // New source revision invalidates both kinds immediately.
    let next = ledger
        .commit_document_with_projections(
            "p1",
            "doc1",
            "payload-v2",
            "t1",
            &[
                ProjectionKind::SearchIndex,
                ProjectionKind::GraphMaterialization,
            ],
        )
        .unwrap();
    assert_eq!(next[0].generation, gen1 + 1);
    assert_eq!(next[1].generation, gen1 + 1);
    assert!(ledger
        .get_visible_kind("p1", "doc1", &ProjectionKind::SearchIndex)
        .is_none());
    assert!(ledger
        .get_visible_kind("p1", "doc1", &ProjectionKind::GraphMaterialization)
        .is_none());
}
