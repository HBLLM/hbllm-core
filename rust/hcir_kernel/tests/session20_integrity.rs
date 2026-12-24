//! Session 20 M1 integrity tests (`M1-19-01` through `M1-19-07`).

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;

use hbllm_hcir_graph::FastNode;
use hbllm_hcir_kernel::{
    AbsenceVerifier, DerivedWorkTicket, DurableDeletionReceipt, DurableIndexReceipt,
    DurableWorkspaceStore, Host, KernelError, NodeOwner, ProjectionKind, ProjectionTransformer,
    PublicationLedger, PublishOutcome, TicketOperation, WorkspaceRuntime,
};
use hbllm_semantic_search::NativeHybridSpanIndex;

struct SharedFileVerifier {
    tenant_id: String,
    index_path: PathBuf,
}

impl AbsenceVerifier for SharedFileVerifier {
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

struct SharedFileAdapter {
    adapter_id: &'static str,
    version: &'static str,
    tenant_id: String,
    index_path: PathBuf,
    wrong_receipt_path: Option<PathBuf>,
    apply_calls: AtomicUsize,
    remove_calls: AtomicUsize,
    leave_residual_span_claiming_true: AtomicBool,
    abort_on_payload: Option<String>,
    abort_after_delete_persist: Option<String>,
}

impl SharedFileAdapter {
    fn new(adapter_id: &'static str, version: &'static str, tenant: &str, idx: PathBuf) -> Self {
        Self {
            adapter_id,
            version,
            tenant_id: tenant.to_string(),
            index_path: idx,
            wrong_receipt_path: None,
            apply_calls: AtomicUsize::new(0),
            remove_calls: AtomicUsize::new(0),
            leave_residual_span_claiming_true: AtomicBool::new(false),
            abort_on_payload: None,
            abort_after_delete_persist: None,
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

    fn doc_span_count(&self, doc_id: &str) -> usize {
        if !self.index_path.exists() {
            return 0;
        }
        let idx =
            NativeHybridSpanIndex::load_from_snapshot(self.index_path.to_str().unwrap()).unwrap();
        idx.doc_span_count(&self.tenant_id, doc_id)
    }
}

impl ProjectionTransformer for SharedFileAdapter {
    fn adapter_id(&self) -> &'static str {
        self.adapter_id
    }

    fn projection_kind(&self) -> ProjectionKind {
        ProjectionKind::SearchIndex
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
        Some(Arc::new(SharedFileVerifier {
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
            format!("s1::{}", ticket.doc_id),
            ticket.doc_id.clone(),
            0,
            payload.to_string(),
            vec![],
            vec![],
            None,
        );
        idx.upsert_span(
            self.tenant_id.clone(),
            format!("s2::{}", ticket.doc_id),
            ticket.doc_id.clone(),
            1,
            format!("extra {payload}"),
            vec![],
            vec![],
            None,
        );
        idx.save_snapshot(self.index_path.to_str().unwrap())
            .map_err(|e| KernelError::Io(e.to_string()))?;

        if self.abort_on_payload.as_deref() == Some(payload) {
            std::process::abort();
        }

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
        if self
            .leave_residual_span_claiming_true
            .load(Ordering::SeqCst)
        {
            // Faulty adapter: removes only span s1, leaves residual span s2 IN THE REAL
            // .hbhs file, and FALSELY asserts absence_verified = true!
            let mut idx =
                NativeHybridSpanIndex::load_from_snapshot(self.index_path.to_str().unwrap())
                    .map_err(|e| KernelError::Io(e.to_string()))?;
            idx.remove_span(&self.tenant_id, &format!("s1::{}", ticket.doc_id));
            idx.save_snapshot(self.index_path.to_str().unwrap())
                .map_err(|e| KernelError::Io(e.to_string()))?;
            let path = self
                .wrong_receipt_path
                .as_deref()
                .unwrap_or(&self.index_path);
            return DurableDeletionReceipt::from_verified_absence(
                self.adapter_id(),
                self.target_id(),
                ticket,
                Some(path),
                true, // LIE!
            );
        }

        if self.index_path.exists() {
            let mut idx =
                NativeHybridSpanIndex::load_from_snapshot(self.index_path.to_str().unwrap())
                    .map_err(|e| KernelError::Io(e.to_string()))?;
            idx.remove_document(&self.tenant_id, &ticket.doc_id);
            idx.save_snapshot(self.index_path.to_str().unwrap())
                .map_err(|e| KernelError::Io(e.to_string()))?;
        }

        if self.abort_after_delete_persist.as_deref() == Some(ticket.doc_id.as_str()) {
            // Genuine forced abort AFTER durable index deletion, BEFORE confirmation!
            std::process::abort();
        }

        let path = self
            .wrong_receipt_path
            .as_deref()
            .unwrap_or(&self.index_path);
        DurableDeletionReceipt::from_verified_absence(
            self.adapter_id(),
            self.target_id(),
            ticket,
            Some(path),
            true,
        )
    }
}

fn node_props(id: &str, props: &[(&str, &str)]) -> FastNode {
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

fn fresh_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("hbllm_s20_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn open_rt(
    host: &Host,
    snap: &Path,
    adapters: Vec<Arc<SharedFileAdapter>>,
) -> (WorkspaceRuntime, usize) {
    let trs: Vec<Arc<dyn ProjectionTransformer>> = adapters
        .into_iter()
        .map(|a| a as Arc<dyn ProjectionTransformer>)
        .collect();
    WorkspaceRuntime::open_or_init(
        host.clone(),
        "t1",
        "w1",
        "alice",
        snap,
        trs,
        &BTreeSet::new(),
    )
    .unwrap()
}

#[test]
fn m1_19_01_same_file_version_upgrade_never_deletes_v2_replacement() {
    const ABORT_V2_ENV: &str = "HBLLM_S20_SAME_FILE_ABORT";
    if let Ok(dir_str) = std::env::var(ABORT_V2_ENV) {
        let dir = PathBuf::from(dir_str);
        let idx = dir.join("shared.hbhs");
        let host = Host::new();
        host.set_access("t1", "w1", "alice", true).unwrap();
        let mut v2 = SharedFileAdapter::new("search/2.0", "v2", "t1", idx.clone());
        v2.abort_on_payload = Some("versiontwo".to_string());
        let (mut rt, _) = open_rt(
            &host,
            &dir.join("ws.snap"),
            vec![
                Arc::new(SharedFileAdapter::new("search/1.0", "v1", "t1", idx)),
                Arc::new(v2),
            ],
        );
        let _ = rt.correct_and_publish(
            node_props("n1", &[("label", "versiontwo")]),
            "doc1",
            "versiontwo",
            "v2",
            &[ProjectionKind::SearchIndex],
        );
        unreachable!();
    }

    let dir = fresh_dir("m1_19_01");
    let snap = dir.join("ws.snap");
    let idx = dir.join("shared.hbhs");
    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    let v1 = Arc::new(SharedFileAdapter::new(
        "search/1.0",
        "v1",
        "t1",
        idx.clone(),
    ));
    let v2 = Arc::new(SharedFileAdapter::new(
        "search/2.0",
        "v2",
        "t1",
        idx.clone(),
    ));

    let (mut rt, _) = open_rt(&host, &snap, vec![v1.clone(), v2.clone()]);
    rt.commit_and_publish(
        node_props("n_ctrl", &[("label", "control")]),
        "ctrl",
        "control",
        "v1",
        &[ProjectionKind::SearchIndex],
    )
    .unwrap();
    rt.commit_and_publish(
        node_props("n1", &[("label", "versionone")]),
        "doc1",
        "versionone",
        "v1",
        &[ProjectionKind::SearchIndex],
    )
    .unwrap();
    assert_eq!(v1.query("versionone"), 2);

    // Upgrade doc1 to v2 inside the SAME .hbhs file -> MUST replace in place, ZERO v1 deletes!
    let v1_dels_before = v1.remove_calls.load(Ordering::SeqCst);
    rt.correct_and_publish(
        node_props("n1", &[("label", "upgraded")]),
        "doc1",
        "upgraded",
        "v2",
        &[ProjectionKind::SearchIndex],
    )
    .unwrap();
    assert_eq!(v1.remove_calls.load(Ordering::SeqCst), v1_dels_before);
    assert_eq!(rt.pending_count().unwrap(), 0);
    assert_eq!(rt.pending_deletion_count().unwrap(), 0);

    // Reopen twice and independently verify .hbhs contents.
    for _ in 0..2 {
        let reopened = NativeHybridSpanIndex::load_from_snapshot(idx.to_str().unwrap()).unwrap();
        assert_eq!(reopened.doc_span_count("t1", "doc1"), 2);
        assert_eq!(reopened.doc_span_count("t1", "ctrl"), 2);
        assert_eq!(
            reopened
                .query("t1", "versionone", 10, None, None, None)
                .len(),
            0
        );
        assert_eq!(
            reopened.query("t1", "upgraded", 10, None, None, None).len(),
            2
        );
    }

    // Delayed v1 cleanup ticket MUST return Superseded with 0 calls.
    let delayed_v1_del = DerivedWorkTicket {
        partition_key: "2:t12:w15:alice".to_string(),
        doc_id: "doc1".to_string(),
        incarnation: 1,
        generation: 2,
        input_digest: "tombstone".to_string(),
        transform_version: "v1".to_string(),
        projection_kind: ProjectionKind::SearchIndex,
        operation: TicketOperation::Delete,
        adapter_id: "search/1.0".to_string(),
        target_id: v1.target_id(),
    };
    assert_eq!(
        rt.execute_registered_deletion(&delayed_v1_del),
        Ok(PublishOutcome::Superseded)
    );
    assert_eq!(v1.remove_calls.load(Ordering::SeqCst), v1_dels_before);

    // Abort after v2 persistence before confirmation, then restart with v1 ABSENT!
    let exe = std::env::current_exe().unwrap();
    let out = Command::new(exe)
        .args([
            "--exact",
            "m1_19_01_same_file_version_upgrade_never_deletes_v2_replacement",
        ])
        .env(ABORT_V2_ENV, &dir)
        .output()
        .unwrap();
    assert!(!out.status.success());

    let h_after = Host::new();
    h_after.set_access("t1", "w1", "alice", true).unwrap();
    let v2_after = Arc::new(SharedFileAdapter::new(
        "search/2.0",
        "v2",
        "t1",
        idx.clone(),
    ));
    let (rt_after, rec) = open_rt(&h_after, &snap, vec![v2_after.clone()]);
    assert_eq!(rec, 1);
    assert_eq!(rt_after.pending_count().unwrap(), 0);
    assert_eq!(rt_after.pending_deletion_count().unwrap(), 0);
    assert_eq!(v2_after.query("versiontwo"), 2);
    assert_eq!(v2_after.query("control"), 2);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn m1_19_03_faulty_adapter_claiming_true_with_residual_span_and_abort_after_delete() {
    const ABORT_DEL_ENV: &str = "HBLLM_S20_ABORT_AFTER_DEL_PERSIST";
    if let Ok(dir_str) = std::env::var(ABORT_DEL_ENV) {
        let dir = PathBuf::from(dir_str);
        let idx = dir.join("idx.hbhs");
        let host = Host::new();
        host.set_access("t1", "w1", "alice", true).unwrap();
        let mut ad = SharedFileAdapter::new("search/1.0", "v1", "t1", idx);
        ad.abort_after_delete_persist = Some("doc1".to_string());
        let (mut rt, _) = open_rt(&host, &dir.join("ws.snap"), vec![Arc::new(ad)]);
        let _ = rt.tombstone_and_publish("doc1");
        unreachable!();
    }

    let dir = fresh_dir("m1_19_03");
    let snap = dir.join("ws.snap");
    let idx = dir.join("idx.hbhs");
    let wrong = dir.join("wrong.hbhs");
    std::fs::write(&wrong, b"wrong-artifact").unwrap();

    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    let ad = Arc::new(SharedFileAdapter::new(
        "search/1.0",
        "v1",
        "t1",
        idx.clone(),
    ));
    let (mut rt, _) = open_rt(&host, &snap, vec![ad.clone()]);
    rt.commit_and_publish(
        node_props("n_ctrl", &[("label", "control")]),
        "ctrl",
        "control",
        "v1",
        &[ProjectionKind::SearchIndex],
    )
    .unwrap();
    rt.commit_and_publish(
        node_props("n1", &[("label", "secret")]),
        "doc1",
        "secret",
        "v1",
        &[ProjectionKind::SearchIndex],
    )
    .unwrap();
    assert_eq!(ad.doc_span_count("doc1"), 2);

    // Faulty adapter deletes only span s1, leaves residual span s2, and FALSELY returns true.
    // Independent SharedFileVerifier MUST catch the residual span and keep obligation pending!
    ad.leave_residual_span_claiming_true
        .store(true, Ordering::SeqCst);
    assert_eq!(rt.tombstone_and_publish("doc1"), Err(KernelError::Conflict));
    assert_eq!(ad.doc_span_count("doc1"), 1); // residual span s2 still present!
    assert_eq!(rt.pending_deletion_count().unwrap(), 1);
    assert_eq!(ad.doc_span_count("ctrl"), 2);

    // Wrong receipt artifact path MUST be rejected.
    ad.leave_residual_span_claiming_true
        .store(false, Ordering::SeqCst);
    let mut wrong_ad = SharedFileAdapter::new("search/1.0", "v1", "t1", idx.clone());
    wrong_ad.wrong_receipt_path = Some(wrong);
    let h_wrong = Host::new();
    h_wrong.set_access("t1", "w1", "alice", true).unwrap();
    let ws_wrong = h_wrong.open("t1", "w1", "alice").unwrap();
    let res = WorkspaceRuntime::open_or_init(
        h_wrong.clone(),
        "t1",
        "w1",
        "alice",
        &snap,
        vec![Arc::new(wrong_ad)],
        &BTreeSet::new(),
    );
    let _ = ws_wrong;
    assert!(matches!(res, Err(KernelError::Conflict)));

    // Genuine child abort AFTER durable deletion persistence in .hbhs, BEFORE confirmation!
    let exe = std::env::current_exe().unwrap();
    let out = Command::new(exe)
        .args([
            "--exact",
            "m1_19_03_faulty_adapter_claiming_true_with_residual_span_and_abort_after_delete",
        ])
        .env(ABORT_DEL_ENV, &dir)
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert_eq!(ad.doc_span_count("doc1"), 0); // Deletion already persisted in .hbhs before abort!

    // Fresh recovery #1 confirms pending deletion idempotently; recovery #2 is a no-op!
    let h1 = Host::new();
    h1.set_access("t1", "w1", "alice", true).unwrap();
    let ad1 = Arc::new(SharedFileAdapter::new(
        "search/1.0",
        "v1",
        "t1",
        idx.clone(),
    ));
    let (rt1, rec1) = open_rt(&h1, &snap, vec![ad1.clone()]);
    assert_eq!(rec1, 1);
    assert_eq!(rt1.pending_deletion_count().unwrap(), 0);
    assert_eq!(ad1.doc_span_count("doc1"), 0);
    assert_eq!(ad1.doc_span_count("ctrl"), 2);

    let h2 = Host::new();
    h2.set_access("t1", "w1", "alice", true).unwrap();
    let ad2 = Arc::new(SharedFileAdapter::new(
        "search/1.0",
        "v1",
        "t1",
        idx.clone(),
    ));
    let (_rt2, rec2) = open_rt(&h2, &snap, vec![ad2.clone()]);
    assert_eq!(rec2, 0);
    assert_eq!(ad2.remove_calls.load(Ordering::SeqCst), 0);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn m1_19_04_concurrent_deletion_and_revocation_serialized_cleanly() {
    let dir = fresh_dir("m1_19_04");
    let snap = dir.join("ws.snap");
    let idx = dir.join("idx.hbhs");

    for _round in 0..4 {
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let host = Host::new();
        host.set_access("t1", "w1", "alice", true).unwrap();
        let ad = Arc::new(SharedFileAdapter::new(
            "search/1.0",
            "v1",
            "t1",
            idx.clone(),
        ));
        let (mut rt, _) = open_rt(&host, &snap, vec![ad.clone()]);
        rt.commit_and_publish(
            node_props("n1", &[("label", "target")]),
            "doc1",
            "target",
            "v1",
            &[ProjectionKind::SearchIndex],
        )
        .unwrap();

        let barrier = Arc::new(Barrier::new(2));
        let b_rev = Arc::clone(&barrier);
        let h_rev = host.clone();
        let revoker = thread::spawn(move || {
            b_rev.wait();
            h_rev.revoke("t1", "w1", "alice").unwrap()
        });

        barrier.wait();
        let del_res = rt.tombstone_and_publish("doc1");
        let _new_epoch = revoker.join().unwrap();

        // Exactly one valid ordering occurred:
        match del_res {
            Err(KernelError::Denied) => {
                // Revocation won BEFORE deletion ran -> 0 remove calls!
                assert_eq!(ad.remove_calls.load(Ordering::SeqCst), 0);
                assert_eq!(ad.doc_span_count("doc1"), 2);
            }
            Ok(_) => {
                // Deletion won and completed/recorded before revocation returned.
                assert_eq!(ad.doc_span_count("doc1"), 0);
            }
            other => panic!("unexpected result: {other:?}"),
        }

        // Revoked handle can NEVER start subsequent work.
        assert_eq!(
            rt.commit_and_publish(
                node_props("n2", &[("label", "after")]),
                "doc2",
                "after",
                "v1",
                &[ProjectionKind::SearchIndex],
            ),
            Err(KernelError::Denied)
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn m1_19_05_and_06_disjoint_standalone_and_per_source_contributions() {
    let dir = fresh_dir("m1_19_05_06");
    let snap = dir.join("ws.snap");
    let idx = dir.join("idx.hbhs");
    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    let ad = Arc::new(SharedFileAdapter::new(
        "search/1.0",
        "v1",
        "t1",
        idx.clone(),
    ));
    let (mut rt, _) = open_rt(&host, &snap, vec![ad]);

    // Independent standalone fact on n1.
    rt.workspace()
        .commit_port()
        .upsert_node(node_props("n1", &[("base", "independent")]))
        .unwrap();
    rt.persist().unwrap();

    // Real document literally named "__standalone__" contributes to n1!
    rt.commit_and_publish(
        node_props("n1", &[("from_doc", "collide_attempt")]),
        "__standalone__",
        "collide_attempt",
        "v1",
        &[ProjectionKind::SearchIndex],
    )
    .unwrap();
    assert_eq!(
        rt.workspace()
            .read_view()
            .get_node("n1")
            .unwrap()
            .unwrap()
            .properties
            .get("base")
            .map(String::as_str),
        Some("independent")
    );

    // Tombstoning doc "__standalone__" removes ONLY doc contribution; Standalone survives!
    rt.tombstone_and_publish("__standalone__").unwrap();
    let n1_after = rt.workspace().read_view().get_node("n1").unwrap().unwrap();
    assert_eq!(
        n1_after.properties.get("base").map(String::as_str),
        Some("independent")
    );
    assert!(!n1_after.properties.contains_key("from_doc"));

    // Per-source contributions: doc1 + doc2 both contribute different labels/props to n_shared.
    rt.commit_and_publish(
        node_props("n_shared", &[("label", "from1"), ("only1", "yes1")]),
        "doc1",
        "d1",
        "v1",
        &[ProjectionKind::SearchIndex],
    )
    .unwrap();
    rt.commit_and_publish(
        node_props("n_shared", &[("label", "from2"), ("only2", "yes2")]),
        "doc2",
        "d2",
        "v1",
        &[ProjectionKind::SearchIndex],
    )
    .unwrap();

    // Remove latest contributor (doc2) -> doc1's exact label & prop survive; only2 disappears!
    rt.tombstone_and_publish("doc2").unwrap();
    let shared_after = rt
        .workspace()
        .read_view()
        .get_node("n_shared")
        .unwrap()
        .unwrap();
    assert_eq!(
        shared_after.properties.get("label").map(String::as_str),
        Some("from1")
    );
    assert_eq!(
        shared_after.properties.get("only1").map(String::as_str),
        Some("yes1")
    );
    assert!(!shared_after.properties.contains_key("only2"));

    // Verify NodeOwner enum wire tag is disjoint.
    let s_json = serde_json::to_string(&NodeOwner::Standalone).unwrap();
    let d_json = serde_json::to_string(&NodeOwner::Document("__standalone__".into())).unwrap();
    assert_ne!(s_json, d_json);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn m1_19_02_same_host_private_staging_and_m1_19_07_legacy_rejection() {
    let dir = fresh_dir("m1_19_02_07");
    let snap = dir.join("ws.snap");
    let idx = dir.join("idx.hbhs");
    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    let peer_ws = host.open("t1", "w1", "alice").unwrap();
    let ad = Arc::new(SharedFileAdapter::new(
        "search/1.0",
        "v1",
        "t1",
        idx.clone(),
    ));
    let (mut rt, _) = open_rt(&host, &snap, vec![ad]);

    rt.commit_and_publish(
        node_props("n1", &[("label", "committed")]),
        "doc1",
        "committed",
        "v1",
        &[ProjectionKind::SearchIndex],
    )
    .unwrap();
    let rev_before = rt.tx_revision().unwrap();

    // Force failure via max_snapshot_bytes -> peer handle sees ZERO rejected state!
    rt.set_max_snapshot_bytes(Some(32));
    assert_eq!(
        rt.commit_and_publish(
            node_props("n2", &[("label", "rejected")]),
            "doc2",
            "rejected",
            "v1",
            &[ProjectionKind::SearchIndex],
        ),
        Err(KernelError::Exhausted)
    );
    assert!(peer_ws.read_view().get_node("n2").unwrap().is_none());
    assert_eq!(rt.tx_revision().unwrap(), rev_before);

    // Direct write from peer handle survives cleanly!
    peer_ws
        .commit_port()
        .upsert_node(node_props("n_peer", &[("label", "peer_ok")]))
        .unwrap();
    assert!(rt
        .workspace()
        .read_view()
        .get_node("n_peer")
        .unwrap()
        .is_some());

    // M1-19-07: Snapshot missing typed NodeOwner/node_contributions fails closed without
    // modifying original bytes or live host state; PublicationLedger::migrate_legacy_entries
    // upgrades legacy ledger JSON losslessly.
    let good_bytes = std::fs::read(&snap).unwrap();
    let mut old_snap: serde_json::Value = serde_json::from_slice(&good_bytes).unwrap();
    old_snap["body"]
        .as_object_mut()
        .unwrap()
        .remove("node_contributions");
    let old_path = dir.join("s18.snap");
    let old_bytes = serde_json::to_vec(&old_snap).unwrap();
    std::fs::write(&old_path, &old_bytes).unwrap();
    assert_eq!(
        DurableWorkspaceStore::restore_owned(
            &old_path,
            &host,
            &peer_ws,
            Some(rt.tx_revision().unwrap()),
            &BTreeSet::new()
        ),
        Err(KernelError::Conflict)
    );
    assert_eq!(std::fs::read(&old_path).unwrap(), old_bytes);
    assert!(peer_ws.read_view().get_node("n1").unwrap().is_some());

    let mut led = PublicationLedger::new();
    let _ = led.commit_document("p", "d", "v", "v1", ProjectionKind::SearchIndex);
    led.migrate_legacy_entries();
    assert_eq!(led.pending_tickets_for("p").len(), 1);

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(feature = "failpoints")]
#[test]
fn m1_19_02_uncertain_commit_fences_all_handles_until_reopen() {
    use hbllm_hcir_kernel::store::{arm_persist_failpoint, PersistFailpoint};

    let dir = fresh_dir("m1_19_02_fence");
    let snap = dir.join("ws.snap");
    let idx = dir.join("idx.hbhs");
    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    let peer_ws = host.open("t1", "w1", "alice").unwrap();
    let ad = Arc::new(SharedFileAdapter::new("search/1.0", "v1", "t1", idx));
    let (mut rt, _) = open_rt(&host, &snap, vec![ad.clone()]);
    rt.commit_and_publish(
        node_props("n1", &[("label", "ok")]),
        "doc1",
        "ok",
        "v1",
        &[ProjectionKind::SearchIndex],
    )
    .unwrap();

    let rev_before = rt.tx_revision().unwrap();
    arm_persist_failpoint(Some(PersistFailpoint::AfterRenameBeforeDirSync));
    assert!(matches!(
        rt.commit_and_publish(
            node_props("n2", &[("label", "uncertain")]),
            "doc2",
            "uncertain",
            "v1",
            &[ProjectionKind::SearchIndex],
        ),
        Err(KernelError::UncertainCommit(_))
    ));
    // ALL handles on that partition (even peer_ws!) are now fenced until safe reopen.
    assert!(matches!(
        peer_ws.read_view().get_node("n1"),
        Err(KernelError::UncertainCommit(_))
    ));
    assert!(matches!(
        peer_ws
            .commit_port()
            .upsert_node(node_props("n3", &[("x", "y")])),
        Err(KernelError::UncertainCommit(_))
    ));

    // Fresh Host reopen via ordinary open_or_init recovers the renamed pending commit!
    let h_fresh = Host::new();
    h_fresh.set_access("t1", "w1", "alice", true).unwrap();
    let (rt_reopened, rec) = open_rt(&h_fresh, &snap, vec![ad.clone()]);
    assert_eq!(rec, 1);
    assert!(!rt_reopened.is_fenced());
    assert!(rt_reopened
        .workspace()
        .read_view()
        .get_node("n2")
        .unwrap()
        .is_some());
    assert_eq!(ad.query("uncertain"), 2);

    // Explicit same-Host reconciliation with expected_tx_revision clears the fence on peer_ws.
    DurableWorkspaceStore::restore_owned(
        &snap,
        &host,
        &peer_ws,
        Some(rev_before),
        &BTreeSet::new(),
    )
    .unwrap();
    assert!(peer_ws.read_view().get_node("n2").unwrap().is_some());

    let _ = std::fs::remove_dir_all(&dir);
}
