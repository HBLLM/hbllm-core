//! Session 19 mandatory regression matrix (D1–D8, F1–F3, G1, E1).
//!
//! Exercises ordinary `WorkspaceRuntime` calls against real persisted
//! `hbllm_semantic_search::NativeHybridSpanIndex` files and instrumented adapters.

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use hbllm_hcir_graph::FastNode;
use hbllm_hcir_kernel::{
    AbsenceVerifier, DerivedWorkTicket, DurableDeletionReceipt, DurableIndexReceipt,
    DurableWorkspaceStore, Host, KernelError, ProjectionKind, ProjectionTransformer,
    PublicationLedger, PublishOutcome, TicketOperation, WorkspaceRuntime,
};
use hbllm_semantic_search::NativeHybridSpanIndex;

struct TestAdapter {
    adapter_id: &'static str,
    kind: ProjectionKind,
    version: &'static str,
    tenant_id: String,
    index_path: PathBuf,
    apply_calls: AtomicUsize,
    remove_calls: AtomicUsize,
    fake_unverified_delete: AtomicBool,
    fail_delete: AtomicBool,
}

impl TestAdapter {
    fn new(
        adapter_id: &'static str,
        kind: ProjectionKind,
        version: &'static str,
        tenant_id: &str,
        index_path: PathBuf,
    ) -> Self {
        Self {
            adapter_id,
            kind,
            version,
            tenant_id: tenant_id.to_string(),
            index_path,
            apply_calls: AtomicUsize::new(0),
            remove_calls: AtomicUsize::new(0),
            fake_unverified_delete: AtomicBool::new(false),
            fail_delete: AtomicBool::new(false),
        }
    }

    fn query(&self, term: &str) -> usize {
        if !self.index_path.exists() {
            return 0;
        }
        let idx =
            NativeHybridSpanIndex::load_from_snapshot(self.index_path.to_str().unwrap()).unwrap();
        idx.query(&self.tenant_id, term, 10, None, None, None).len()
    }
}

struct HbhsAbsenceVerifier {
    tenant_id: String,
    index_path: PathBuf,
}

impl AbsenceVerifier for HbhsAbsenceVerifier {
    fn verify_absent(
        &self,
        ticket: &DerivedWorkTicket,
        expected_target_id: &str,
    ) -> Result<(), KernelError> {
        if self.index_path.to_string_lossy() != expected_target_id {
            return Err(KernelError::Conflict);
        }
        if !self.index_path.exists() {
            return Ok(());
        }
        let idx = NativeHybridSpanIndex::load_from_snapshot(self.index_path.to_str().unwrap())
            .map_err(|e| KernelError::Io(e.to_string()))?;
        if idx.doc_span_count(&self.tenant_id, &ticket.doc_id) != 0 {
            return Err(KernelError::Conflict);
        }
        Ok(())
    }
}

impl ProjectionTransformer for TestAdapter {
    fn adapter_id(&self) -> &'static str {
        self.adapter_id
    }

    fn projection_kind(&self) -> ProjectionKind {
        self.kind.clone()
    }

    fn transform_version(&self) -> &'static str {
        self.version
    }

    fn target_id(&self) -> String {
        self.index_path.to_string_lossy().to_string()
    }

    fn expected_artifact_path(&self) -> Option<PathBuf> {
        Some(self.index_path.clone())
    }

    fn absence_verifier(&self) -> Option<Arc<dyn AbsenceVerifier>> {
        Some(Arc::new(HbhsAbsenceVerifier {
            tenant_id: self.tenant_id.clone(),
            index_path: self.index_path.clone(),
        }))
    }

    fn apply_and_persist(
        &self,
        ticket: &DerivedWorkTicket,
        payload: &str,
    ) -> Result<DurableIndexReceipt, KernelError> {
        self.apply_calls.fetch_add(1, Ordering::SeqCst);
        let mut idx = if self.index_path.exists() {
            NativeHybridSpanIndex::load_from_snapshot(self.index_path.to_str().unwrap())
                .map_err(|e| KernelError::Io(e.to_string()))?
        } else {
            NativeHybridSpanIndex::new()
        };
        idx.remove_document(&self.tenant_id, &ticket.doc_id);
        idx.upsert_span(
            self.tenant_id.clone(),
            format!("s::{}", ticket.doc_id),
            ticket.doc_id.clone(),
            0,
            payload.to_string(),
            vec![],
            vec![],
            None,
        );
        idx.save_snapshot(self.index_path.to_str().unwrap())
            .map_err(|e| KernelError::Io(e.to_string()))?;
        DurableIndexReceipt::from_persisted_target_file(
            self.adapter_id(),
            self.target_id(),
            ticket,
            payload,
            &self.index_path,
        )
    }

    fn remove_and_persist(
        &self,
        ticket: &DerivedWorkTicket,
    ) -> Result<DurableDeletionReceipt, KernelError> {
        self.remove_calls.fetch_add(1, Ordering::SeqCst);
        if self.fail_delete.load(Ordering::SeqCst) {
            return Err(KernelError::Io("injected delete failure".into()));
        }
        if self.fake_unverified_delete.load(Ordering::SeqCst) {
            // Adapter returns without actually removing anything or proving absence.
            return DurableDeletionReceipt::from_verified_absence(
                self.adapter_id(),
                self.target_id(),
                ticket,
                Some(&self.index_path),
                false,
            );
        }
        if self.index_path.exists() {
            let mut idx =
                NativeHybridSpanIndex::load_from_snapshot(self.index_path.to_str().unwrap())
                    .map_err(|e| KernelError::Io(e.to_string()))?;
            idx.remove_document(&self.tenant_id, &ticket.doc_id);
            idx.save_snapshot(self.index_path.to_str().unwrap())
                .map_err(|e| KernelError::Io(e.to_string()))?;
            let mut verify =
                NativeHybridSpanIndex::load_from_snapshot(self.index_path.to_str().unwrap())
                    .map_err(|e| KernelError::Io(e.to_string()))?;
            let absent = verify.remove_document(&self.tenant_id, &ticket.doc_id) == 0;
            return DurableDeletionReceipt::from_verified_absence(
                self.adapter_id(),
                self.target_id(),
                ticket,
                Some(&self.index_path),
                absent,
            );
        }
        DurableDeletionReceipt::from_verified_absence(
            self.adapter_id(),
            self.target_id(),
            ticket,
            Some(&self.index_path),
            true,
        )
    }
}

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

fn open_with(
    host: &Host,
    tenant: &str,
    ws: &str,
    principal: &str,
    snap: &Path,
    adapters: Vec<Arc<TestAdapter>>,
) -> (WorkspaceRuntime, usize) {
    let transformers: Vec<Arc<dyn ProjectionTransformer>> = adapters
        .into_iter()
        .map(|a| a as Arc<dyn ProjectionTransformer>)
        .collect();
    WorkspaceRuntime::open_or_init(
        host.clone(),
        tenant,
        ws,
        principal,
        snap,
        transformers,
        &BTreeSet::new(),
    )
    .unwrap()
}

fn fresh_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("hbllm_s19_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn d1_d2_deletion_auth_blocks_replayed_foreign_revoked_and_publish_as_delete() {
    let dir = fresh_dir("d1_d2");
    let snap_a = dir.join("a.snap");
    let idx_a = dir.join("a.hbhs");
    let snap_b = dir.join("b.snap");
    let idx_b = dir.join("b.hbhs");

    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    host.set_access("t2", "w1", "bob", true).unwrap();

    let ad_a = Arc::new(TestAdapter::new(
        "search-a/1.0",
        ProjectionKind::SearchIndex,
        "v1",
        "t1",
        idx_a.clone(),
    ));
    let ad_b = Arc::new(TestAdapter::new(
        "search-b/1.0",
        ProjectionKind::SearchIndex,
        "v1",
        "t2",
        idx_b.clone(),
    ));

    let (mut rt_a, _) = open_with(&host, "t1", "w1", "alice", &snap_a, vec![ad_a.clone()]);
    let (mut rt_b, _) = open_with(&host, "t2", "w1", "bob", &snap_b, vec![ad_b.clone()]);

    // Seed doc1 on both isolated workspaces with identical local IDs.
    rt_a.commit_and_publish(
        node("n1", "alpha"),
        "doc1",
        "alpha",
        "v1",
        &[ProjectionKind::SearchIndex],
    )
    .unwrap();
    rt_b.commit_and_publish(
        node("n1", "beta"),
        "doc1",
        "beta",
        "v1",
        &[ProjectionKind::SearchIndex],
    )
    .unwrap();

    // Tombstone doc1 on workspace A, capture a copy of the deletion ticket, and verify completion.
    rt_a.tombstone_and_publish("doc1").unwrap();
    assert_eq!(ad_a.query("alpha"), 0);
    assert_eq!(ad_a.remove_calls.load(Ordering::SeqCst), 1);

    // Construct a stale deletion ticket for incarnation 1 / generation 2.
    let stale_del = DerivedWorkTicket {
        partition_key: "2:t12:w15:alice".to_string(),
        doc_id: "doc1".to_string(),
        incarnation: 1,
        generation: 2,
        input_digest: "tombstone".to_string(),
        transform_version: "v1".to_string(),
        projection_kind: ProjectionKind::SearchIndex,
        operation: TicketOperation::Delete,
        adapter_id: "search-a/1.0".to_string(),
        target_id: ad_a.target_id(),
    };

    // Replay of already-completed deletion returns DuplicateReceipt with ZERO adapter calls.
    let calls_before = ad_a.remove_calls.load(Ordering::SeqCst);
    assert_eq!(
        rt_a.execute_registered_deletion(&stale_del),
        Ok(PublishOutcome::DuplicateReceipt)
    );
    assert_eq!(ad_a.remove_calls.load(Ordering::SeqCst), calls_before);

    // Recreate doc1 ("gamma") -> replaying old deletion ticket MUST be Superseded (0 calls).
    rt_a.commit_and_publish(
        node("n1", "gamma"),
        "doc1",
        "gamma",
        "v1",
        &[ProjectionKind::SearchIndex],
    )
    .unwrap();
    let bytes_before = std::fs::read(&idx_a).unwrap();
    assert_eq!(
        rt_a.execute_registered_deletion(&stale_del),
        Ok(PublishOutcome::Superseded)
    );
    assert_eq!(ad_a.remove_calls.load(Ordering::SeqCst), calls_before);
    assert_eq!(std::fs::read(&idx_a).unwrap(), bytes_before);
    assert_eq!(ad_a.query("gamma"), 1);

    // Foreign workspace ticket submitted to workspace B -> Denied (0 calls).
    let b_calls = ad_b.remove_calls.load(Ordering::SeqCst);
    assert_eq!(
        rt_b.execute_registered_deletion(&stale_del),
        Err(KernelError::Denied)
    );
    assert_eq!(ad_b.remove_calls.load(Ordering::SeqCst), b_calls);
    assert_eq!(ad_b.query("beta"), 1);

    // Publish ticket submitted as deletion -> Denied (0 calls).
    let pub_ticket = DerivedWorkTicket {
        operation: TicketOperation::Publish,
        ..stale_del.clone()
    };
    assert_eq!(
        rt_a.execute_registered_deletion(&pub_ticket),
        Err(KernelError::Denied)
    );
    assert_eq!(ad_a.remove_calls.load(Ordering::SeqCst), calls_before);

    // Wrong transform version -> Superseded (0 calls).
    let wrong_ver = DerivedWorkTicket {
        transform_version: "v999".to_string(),
        ..stale_del.clone()
    };
    assert_eq!(
        rt_a.execute_registered_deletion(&wrong_ver),
        Ok(PublishOutcome::Superseded)
    );
    assert_eq!(ad_a.remove_calls.load(Ordering::SeqCst), calls_before);

    // Revoked grant -> Denied (0 calls).
    host.revoke("t1", "w1", "alice").unwrap();
    assert_eq!(
        rt_a.execute_registered_deletion(&stale_del),
        Err(KernelError::Denied)
    );
    assert_eq!(ad_a.remove_calls.load(Ordering::SeqCst), calls_before);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn d3_publish_ab_restart_with_a_only_delete_restore_b_restart_twice() {
    let dir = fresh_dir("d3");
    let snap = dir.join("ws.snap");
    let idx_a = dir.join("a.hbhs");
    let idx_b = dir.join("b.hbhs");

    let mk_a = || {
        Arc::new(TestAdapter::new(
            "search-a/1.0",
            ProjectionKind::SearchIndex,
            "v1",
            "t1",
            idx_a.clone(),
        ))
    };
    let mk_b = || {
        Arc::new(TestAdapter::new(
            "graph-b/1.0",
            ProjectionKind::GraphMaterialization,
            "v1",
            "t1",
            idx_b.clone(),
        ))
    };

    // 1. Publish doc1 to BOTH A and B.
    let h1 = Host::new();
    h1.set_access("t1", "w1", "alice", true).unwrap();
    let ad_a1 = mk_a();
    let ad_b1 = mk_b();
    let (mut rt1, _) = open_with(
        &h1,
        "t1",
        "w1",
        "alice",
        &snap,
        vec![ad_a1.clone(), ad_b1.clone()],
    );
    rt1.commit_and_publish(
        node("n1", "lotus"),
        "doc1",
        "lotus",
        "v1",
        &[
            ProjectionKind::SearchIndex,
            ProjectionKind::GraphMaterialization,
        ],
    )
    .unwrap();
    assert_eq!(ad_a1.query("lotus"), 1);
    assert_eq!(ad_b1.query("lotus"), 1);

    // 2. Restart with A ALONE and delete doc1 -> A cleaned, B MUST stay durably owed!
    let h2 = Host::new();
    h2.set_access("t1", "w1", "alice", true).unwrap();
    let ad_a2 = mk_a();
    let (mut rt2, rec2) = open_with(&h2, "t1", "w1", "alice", &snap, vec![ad_a2.clone()]);
    assert_eq!(rec2, 0);
    rt2.tombstone_and_publish("doc1").unwrap();
    assert_eq!(ad_a2.query("lotus"), 0);
    assert_eq!(ad_b1.query("lotus"), 1); // B was absent, so index B still holds stale copy.
    assert_eq!(rt2.pending_deletion_count().unwrap(), 1); // B MUST remain owed!
    assert!(rt2
        .workspace()
        .read_view()
        .get_node("n1")
        .unwrap()
        .is_none());

    // 3. Restore B -> ordinary open_or_init automatically cleans B!
    let h3 = Host::new();
    h3.set_access("t1", "w1", "alice", true).unwrap();
    let ad_a3 = mk_a();
    let ad_b3 = mk_b();
    let (rt3, rec3) = open_with(
        &h3,
        "t1",
        "w1",
        "alice",
        &snap,
        vec![ad_a3.clone(), ad_b3.clone()],
    );
    assert_eq!(rec3, 1);
    assert_eq!(rt3.pending_deletion_count().unwrap(), 0);
    assert_eq!(ad_b3.query("lotus"), 0);
    assert_eq!(ad_b3.remove_calls.load(Ordering::SeqCst), 1);

    // 4. Second restart -> ZERO recovery work, ZERO adapter calls!
    let h4 = Host::new();
    h4.set_access("t1", "w1", "alice", true).unwrap();
    let ad_a4 = mk_a();
    let ad_b4 = mk_b();
    let (rt4, rec4) = open_with(
        &h4,
        "t1",
        "w1",
        "alice",
        &snap,
        vec![ad_a4.clone(), ad_b4.clone()],
    );
    assert_eq!(rec4, 0);
    assert_eq!(rt4.pending_deletion_count().unwrap(), 0);
    assert_eq!(ad_a4.remove_calls.load(Ordering::SeqCst), 0);
    assert_eq!(ad_b4.remove_calls.load(Ordering::SeqCst), 0);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn d4_correct_with_reduced_targets_and_version_switch_accounts_for_every_old_copy() {
    let dir = fresh_dir("d4");
    let snap = dir.join("ws.snap");
    let idx_a_v1 = dir.join("a_v1.hbhs");
    let idx_a_v2 = dir.join("a_v2.hbhs");
    let idx_b_v1 = dir.join("b_v1.hbhs");

    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    let ad_a1 = Arc::new(TestAdapter::new(
        "search-a/1.0",
        ProjectionKind::SearchIndex,
        "v1",
        "t1",
        idx_a_v1,
    ));
    let ad_a2 = Arc::new(TestAdapter::new(
        "search-a/2.0",
        ProjectionKind::SearchIndex,
        "v2",
        "t1",
        idx_a_v2,
    ));
    let ad_b1 = Arc::new(TestAdapter::new(
        "graph-b/1.0",
        ProjectionKind::GraphMaterialization,
        "v1",
        "t1",
        idx_b_v1,
    ));

    let (mut rt, _) = open_with(
        &host,
        "t1",
        "w1",
        "alice",
        &snap,
        vec![ad_a1.clone(), ad_a2.clone(), ad_b1.clone()],
    );
    // Publish doc1 to A@v1 and B@v1.
    rt.commit_and_publish(
        node("n1", "old-copy"),
        "doc1",
        "old-copy",
        "v1",
        &[
            ProjectionKind::SearchIndex,
            ProjectionKind::GraphMaterialization,
        ],
    )
    .unwrap();
    assert_eq!(ad_a1.query("old-copy"), 1);
    assert_eq!(ad_b1.query("old-copy"), 1);

    // Correct using A@v2 ONLY -> old A@v1 AND B@v1 MUST both be cleaned up automatically!
    rt.correct_and_publish(
        node("n1", "new-copy"),
        "doc1",
        "new-copy",
        "v2",
        &[ProjectionKind::SearchIndex],
    )
    .unwrap();
    assert_eq!(ad_a2.query("new-copy"), 1);
    assert_eq!(ad_a1.query("old-copy"), 0);
    assert_eq!(ad_b1.query("old-copy"), 0);
    assert_eq!(rt.pending_deletion_count().unwrap(), 0);

    // Delete doc1 -> A@v2 cleaned up; A@v1 and B@v1 NOT redundantly cleaned again.
    let a1_del_before = ad_a1.remove_calls.load(Ordering::SeqCst);
    let b1_del_before = ad_b1.remove_calls.load(Ordering::SeqCst);
    rt.tombstone_and_publish("doc1").unwrap();
    assert_eq!(ad_a2.query("new-copy"), 0);
    assert_eq!(ad_a1.remove_calls.load(Ordering::SeqCst), a1_del_before);
    assert_eq!(ad_b1.remove_calls.load(Ordering::SeqCst), b1_del_before);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn d5_d6_blocked_recreation_repeat_tombstone_fake_success_and_partial_failure() {
    let dir = fresh_dir("d5_d6");
    let snap = dir.join("ws.snap");
    let idx_a = dir.join("a.hbhs");
    let idx_b = dir.join("b.hbhs");

    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    let ad_a = Arc::new(TestAdapter::new(
        "search-a/1.0",
        ProjectionKind::SearchIndex,
        "v1",
        "t1",
        idx_a,
    ));
    let ad_b = Arc::new(TestAdapter::new(
        "graph-b/1.0",
        ProjectionKind::GraphMaterialization,
        "v1",
        "t1",
        idx_b,
    ));

    let (mut rt, _) = open_with(
        &host,
        "t1",
        "w1",
        "alice",
        &snap,
        vec![ad_a.clone(), ad_b.clone()],
    );
    rt.commit_and_publish(
        node("n1", "orchid"),
        "doc1",
        "orchid",
        "v1",
        &[
            ProjectionKind::SearchIndex,
            ProjectionKind::GraphMaterialization,
        ],
    )
    .unwrap();

    // Fake unverified success on B MUST fail closed and retain B's obligation!
    ad_b.fake_unverified_delete.store(true, Ordering::SeqCst);
    let err = rt.tombstone_and_publish("doc1");
    assert_eq!(err, Err(KernelError::Conflict));
    assert_eq!(ad_a.query("orchid"), 0); // A succeeded!
    assert_eq!(ad_b.query("orchid"), 1); // B did NOT delete!
    assert_eq!(rt.pending_deletion_count().unwrap(), 1); // B remains owed!

    // Repeated tombstone keeps B owed (never drops obligations).
    let _ = rt.tombstone_and_publish("doc1");
    assert_eq!(rt.pending_deletion_count().unwrap(), 1);

    // Recreation of doc1 while cleanup is pending MUST be blocked.
    assert_eq!(
        rt.commit_and_publish(
            node("n1", "recreated"),
            "doc1",
            "recreated",
            "v1",
            &[ProjectionKind::SearchIndex],
        ),
        Err(KernelError::Conflict)
    );
    // Unrelated document doc2 proceeds normally!
    rt.commit_and_publish(
        node("n2", "control"),
        "doc2",
        "control",
        "v1",
        &[ProjectionKind::SearchIndex],
    )
    .unwrap();
    assert_eq!(ad_a.query("control"), 1);

    // Fix B and restart -> automatic recovery clears B; recreation of doc1 now succeeds!
    ad_b.fake_unverified_delete.store(false, Ordering::SeqCst);
    let h2 = Host::new();
    h2.set_access("t1", "w1", "alice", true).unwrap();
    let (mut rt2, rec2) = open_with(
        &h2,
        "t1",
        "w1",
        "alice",
        &snap,
        vec![ad_a.clone(), ad_b.clone()],
    );
    assert_eq!(rec2, 1);
    assert_eq!(rt2.pending_deletion_count().unwrap(), 0);
    assert_eq!(ad_b.query("orchid"), 0);
    rt2.commit_and_publish(
        node("n1", "recreated"),
        "doc1",
        "recreated",
        "v1",
        &[ProjectionKind::SearchIndex],
    )
    .unwrap();
    assert_eq!(ad_a.query("recreated"), 1);
    assert_eq!(ad_a.query("control"), 1);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn f3_corrupt_truncated_incompatible_and_legacy_snapshot_handling() {
    let dir = fresh_dir("f3");
    let snap = dir.join("ws.snap");
    let idx = dir.join("a.hbhs");
    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    let ad = Arc::new(TestAdapter::new(
        "search-a/1.0",
        ProjectionKind::SearchIndex,
        "v1",
        "t1",
        idx,
    ));
    let (mut rt, _) = open_with(&host, "t1", "w1", "alice", &snap, vec![ad]);
    rt.commit_and_publish(
        node("n1", "keep"),
        "doc1",
        "keep",
        "v1",
        &[ProjectionKind::SearchIndex],
    )
    .unwrap();

    // Truncated snapshot rejected; live state unchanged.
    let good_bytes = std::fs::read(&snap).unwrap();
    std::fs::write(&snap, &good_bytes[..good_bytes.len() / 2]).unwrap();
    assert!(matches!(
        DurableWorkspaceStore::restore_owned(
            &snap,
            &host,
            rt.workspace(),
            Some(rt.tx_revision().unwrap()),
            &BTreeSet::new()
        ),
        Err(KernelError::Codec(_))
    ));
    assert!(rt.workspace().read_view().get_node("n1").unwrap().is_some());

    // Incompatible schema_version rejected.
    let mut bad_schema: serde_json::Value = serde_json::from_slice(&good_bytes).unwrap();
    bad_schema["body"]["schema_version"] = serde_json::json!("hcir-schema/99.0");
    std::fs::write(&snap, serde_json::to_vec(&bad_schema).unwrap()).unwrap();
    assert!(matches!(
        DurableWorkspaceStore::restore_owned(
            &snap,
            &host,
            rt.workspace(),
            Some(rt.tx_revision().unwrap()),
            &BTreeSet::new()
        ),
        Err(KernelError::Conflict) | Err(KernelError::UnsupportedSchema(_))
    ));

    // Pre-Session-19 snapshot lacking `node_owners` (different integrity-covered field set)
    // MUST fail closed on raw restore_owned, while `PublicationLedger::migrate_legacy_entries()`
    // losslessly upgrades legacy `pending_by_kind`/`visible_by_kind`/`pending_deletions_by_kind`.
    let mut legacy: serde_json::Value = serde_json::from_slice(&good_bytes).unwrap();
    legacy["body"]
        .as_object_mut()
        .unwrap()
        .remove("node_owners");
    let mut pub_val = legacy["body"]["publication"].clone();
    if let Some(docs) = pub_val["docs"].as_object_mut() {
        for doc in docs.values_mut() {
            if let Some(obj) = doc.as_object_mut() {
                obj.remove("pending_obligations");
                obj.remove("materialized_targets");
                obj.remove("completed_deletions");
            }
        }
    }
    legacy["body"]["publication"] = pub_val.clone();
    let body_bytes = serde_json::to_vec(&legacy["body"]).unwrap();
    legacy["payload_digest"] = serde_json::json!(blake3::hash(&body_bytes).to_hex().to_string());
    let legacy_snap = dir.join("legacy.snap");
    std::fs::write(&legacy_snap, serde_json::to_vec(&legacy).unwrap()).unwrap();
    let h_leg = Host::new();
    h_leg.set_access("t1", "w1", "alice", true).unwrap();
    let ws_leg = h_leg.open("t1", "w1", "alice").unwrap();
    assert_eq!(
        DurableWorkspaceStore::restore_owned(&legacy_snap, &h_leg, &ws_leg, None, &BTreeSet::new()),
        Err(KernelError::Conflict)
    );
    let mut legacy_led: PublicationLedger = serde_json::from_value(pub_val).unwrap();
    legacy_led.migrate_legacy_entries();
    assert!(legacy_led
        .pending_deletion_tickets_for("2:t12:w15:alice")
        .is_empty());

    // PublicationLedger legacy helper routes through derived cleanup safely.
    let mut led = PublicationLedger::new();
    let _ = led.commit_document("p", "d", "x", "v1", ProjectionKind::SearchIndex);
    let _ = led.commit_tombstone("p", "d");
    assert_eq!(led.pending_deletion_tickets_for("p").len(), 1);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn g1_doc_owned_node_removed_while_shared_and_standalone_facts_survive() {
    let dir = fresh_dir("g1");
    let snap = dir.join("ws.snap");
    let idx = dir.join("a.hbhs");
    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    let ad = Arc::new(TestAdapter::new(
        "search-a/1.0",
        ProjectionKind::SearchIndex,
        "v1",
        "t1",
        idx,
    ));
    let (mut rt, _) = open_with(&host, "t1", "w1", "alice", &snap, vec![ad.clone()]);

    // 1. Standalone fact (independent support).
    rt.workspace()
        .commit_port()
        .upsert_node(node("n_fact", "gravity"))
        .unwrap();
    rt.persist().unwrap();

    // 2. doc1 owns n_private (node_id != doc_id).
    rt.commit_and_publish(
        node("n_private", "secret"),
        "doc1",
        "secret",
        "v1",
        &[ProjectionKind::SearchIndex],
    )
    .unwrap();
    // 3. doc2 and doc3 share n_shared.
    rt.commit_and_publish(
        node("n_shared", "shared"),
        "doc2",
        "shared-from-2",
        "v1",
        &[ProjectionKind::SearchIndex],
    )
    .unwrap();
    rt.commit_and_publish(
        node("n_shared", "shared"),
        "doc3",
        "shared-from-3",
        "v1",
        &[ProjectionKind::SearchIndex],
    )
    .unwrap();

    // Tombstone doc1 -> n_private removed; n_shared and n_fact survive!
    rt.tombstone_and_publish("doc1").unwrap();
    assert!(rt
        .workspace()
        .read_view()
        .get_node("n_private")
        .unwrap()
        .is_none());
    assert!(rt
        .workspace()
        .read_view()
        .get_node("n_shared")
        .unwrap()
        .is_some());
    assert!(rt
        .workspace()
        .read_view()
        .get_node("n_fact")
        .unwrap()
        .is_some());

    // Tombstone doc2 -> n_shared STILL survives because doc3 still owns it!
    rt.tombstone_and_publish("doc2").unwrap();
    assert!(rt
        .workspace()
        .read_view()
        .get_node("n_shared")
        .unwrap()
        .is_some());
    assert!(rt
        .workspace()
        .read_view()
        .get_node("n_fact")
        .unwrap()
        .is_some());

    // Tombstone doc3 -> n_shared removed; n_fact STILL survives!
    rt.tombstone_and_publish("doc3").unwrap();
    assert!(rt
        .workspace()
        .read_view()
        .get_node("n_shared")
        .unwrap()
        .is_none());
    assert!(rt
        .workspace()
        .read_view()
        .get_node("n_fact")
        .unwrap()
        .is_some());

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(feature = "failpoints")]
#[test]
fn f1_failpoints_before_rename_and_after_rename_before_dir_sync() {
    use hbllm_hcir_kernel::store::{arm_persist_failpoint, PersistFailpoint};

    let dir = fresh_dir("f1_fp");
    let snap = dir.join("ws.snap");
    let idx = dir.join("a.hbhs");
    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    let ad = Arc::new(TestAdapter::new(
        "search-a/1.0",
        ProjectionKind::SearchIndex,
        "v1",
        "t1",
        idx,
    ));
    let (mut rt, _) = open_with(&host, "t1", "w1", "alice", &snap, vec![ad.clone()]);
    rt.commit_and_publish(
        node("n1", "initial"),
        "doc1",
        "initial",
        "v1",
        &[ProjectionKind::SearchIndex],
    )
    .unwrap();
    let rev_before = rt.tx_revision().unwrap();
    let calls_before = ad.apply_calls.load(Ordering::SeqCst);

    // 1. Failure BEFORE rename -> safe rollback, zero adapter calls, disk unchanged.
    arm_persist_failpoint(Some(PersistFailpoint::BeforeRename));
    assert!(matches!(
        rt.commit_and_publish(
            node("n2", "rolled-back"),
            "doc2",
            "rolled-back",
            "v1",
            &[ProjectionKind::SearchIndex],
        ),
        Err(KernelError::Io(_))
    ));
    assert!(!rt.is_fenced());
    assert_eq!(rt.tx_revision().unwrap(), rev_before);
    assert!(rt.workspace().read_view().get_node("n2").unwrap().is_none());
    assert_eq!(ad.apply_calls.load(Ordering::SeqCst), calls_before);

    // 2. Failure AFTER rename BEFORE dir sync -> UncertainCommit, runtime fenced, NOT rolled back!
    arm_persist_failpoint(Some(PersistFailpoint::AfterRenameBeforeDirSync));
    assert!(matches!(
        rt.commit_and_publish(
            node("n2", "renamed-on-disk"),
            "doc2",
            "renamed-on-disk",
            "v1",
            &[ProjectionKind::SearchIndex],
        ),
        Err(KernelError::UncertainCommit(_))
    ));
    assert!(rt.is_fenced());
    assert!(matches!(rt.persist(), Err(KernelError::UncertainCommit(_))));

    // Safe reopen picks up the renamed pending commit and automatically recovers it!
    let h2 = Host::new();
    h2.set_access("t1", "w1", "alice", true).unwrap();
    let (rt2, rec2) = open_with(&h2, "t1", "w1", "alice", &snap, vec![ad.clone()]);
    assert!(!rt2.is_fenced());
    assert_eq!(rec2, 1);
    assert_eq!(ad.query("renamed-on-disk"), 1);

    let _ = std::fs::remove_dir_all(&dir);
}
