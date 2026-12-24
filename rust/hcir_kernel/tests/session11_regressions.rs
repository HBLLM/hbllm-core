//! Regression tests for Session 11 requirements (save_initial/save_replace,
//! legacy delimiter partition migration, and two-cycle extension preservation).

use std::collections::{BTreeMap, BTreeSet, HashMap};

use hbllm_hcir_graph::FastNode;
use hbllm_hcir_kernel::{DurableWorkspaceStore, Host, KernelError, Partition, PublicationLedger};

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
fn legacy_delimited_partition_migration_rejects_ambiguous_inputs() {
    let p = Partition::from_legacy_delimited("tenant1::ws1::alice").unwrap();
    assert_eq!(p.tenant_id(), "tenant1");
    assert_eq!(p.workspace_id(), "ws1");
    assert_eq!(p.principal_id(), "alice");
    assert_eq!(p.canonical_id(), "7:tenant13:ws15:alice");

    // Ambiguous or malformed strings must fail closed.
    assert_eq!(
        Partition::from_legacy_delimited("a::b::c::d"),
        Err(KernelError::Conflict)
    );
    assert_eq!(
        Partition::from_legacy_delimited("only_two::parts"),
        Err(KernelError::Conflict)
    );
    assert_eq!(
        Partition::from_legacy_delimited("t1::::alice"),
        Err(KernelError::Conflict)
    );
}

#[test]
fn save_initial_save_replace_and_two_cycle_extension_preservation() {
    let dir = std::env::temp_dir().join(format!("hbllm_s11_reg_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let snap = dir.join("ws.json");

    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    let ws = host.open("t1", "w1", "alice").unwrap();
    ws.commit_port().upsert_node(node("n1", "v1")).unwrap();

    let mut ext = BTreeMap::new();
    ext.insert("future.v9".to_string(), "keep-across-cycles".to_string());

    // Initial save creates file; second save_initial must fail.
    DurableWorkspaceStore::save_initial(
        &snap,
        &host,
        &ws,
        &PublicationLedger::new(),
        ext.clone(),
        BTreeSet::new(),
    )
    .unwrap();
    assert_eq!(
        DurableWorkspaceStore::save_initial(
            &snap,
            &host,
            &ws,
            &PublicationLedger::new(),
            ext.clone(),
            BTreeSet::new(),
        ),
        Err(KernelError::StaleRevision)
    );

    // Cycle 1: load -> modify -> replace with matching digest.
    let d1 = DurableWorkspaceStore::peek_disk_digest(&snap).unwrap();
    let l1 = DurableWorkspaceStore::load_snapshot_full(&snap, &host, &ws, None, &BTreeSet::new())
        .unwrap();
    ws.commit_port().upsert_node(node("n2", "v2")).unwrap();
    assert_eq!(
        DurableWorkspaceStore::save_replace(
            &snap,
            &host,
            &ws,
            &l1.publication,
            "wrong",
            l1.optional_extensions.clone(),
            l1.required_features.clone(),
        ),
        Err(KernelError::StaleRevision)
    );
    DurableWorkspaceStore::save_replace(
        &snap,
        &host,
        &ws,
        &l1.publication,
        &d1,
        l1.optional_extensions,
        l1.required_features,
    )
    .unwrap();

    // Cycle 2: fresh host reload -> verify extension & 2 nodes survive.
    let host2 = Host::new();
    host2.set_access("t1", "w1", "alice", true).unwrap();
    let ws2 = host2.open("t1", "w1", "alice").unwrap();
    let l2 = DurableWorkspaceStore::load_snapshot_full(&snap, &host2, &ws2, None, &BTreeSet::new())
        .unwrap();
    assert_eq!(l2.optional_extensions, ext);
    assert_eq!(ws2.read_view().node_count().unwrap(), 2);

    let _ = std::fs::remove_dir_all(&dir);
}
