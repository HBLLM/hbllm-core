//! Session 16: Integrated production-native lifecycle acceptance test across
//! two isolated workspaces with identical local IDs, real `NativeHybridSpanIndex`,
//! genuine `std::process::abort()` inside coordinated publication, and ordinary
//! startup auto-recovery (ZERO manual recovery commands).

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use hbllm_hcir_graph::FastNode;
use hbllm_hcir_kernel::{
    AbsenceVerifier, DerivedWorkTicket, DurableDeletionReceipt, DurableIndexReceipt,
    DurableWorkspaceStore, Host, KernelError, ProjectionKind, ProjectionTransformer,
    TicketOperation, WorkspaceRuntime,
};
use hbllm_semantic_search::NativeHybridSpanIndex;

const SEARCH_ADAPTER_ID: &str = "native_hybrid_span_index/1.0";
const SEARCH_TRANSFORM_VERSION: &str = "v1";

struct NativeSearchTransformer {
    tenant_id: String,
    index_path: PathBuf,
    abort_on_payload: Option<String>,
}

impl NativeSearchTransformer {
    fn new(tenant_id: &str, index_path: PathBuf, abort_on_payload: Option<&str>) -> Self {
        Self {
            tenant_id: tenant_id.to_string(),
            index_path,
            abort_on_payload: abort_on_payload.map(str::to_string),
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

impl ProjectionTransformer for NativeSearchTransformer {
    fn adapter_id(&self) -> &'static str {
        SEARCH_ADAPTER_ID
    }

    fn projection_kind(&self) -> ProjectionKind {
        ProjectionKind::SearchIndex
    }

    fn transform_version(&self) -> &'static str {
        SEARCH_TRANSFORM_VERSION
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

        if self.abort_on_payload.as_deref() == Some(payload) {
            // Genuine forced OS termination AFTER durable NativeHybridSpanIndex save
            // and BEFORE ledger confirmation.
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

fn open_runtime(
    host: &Host,
    tenant: &str,
    workspace: &str,
    principal: &str,
    snap_path: &Path,
    idx_path: &Path,
    abort_on: Option<&str>,
) -> Result<(WorkspaceRuntime, usize, Arc<NativeSearchTransformer>), KernelError> {
    let adapter = Arc::new(NativeSearchTransformer::new(
        tenant,
        idx_path.to_path_buf(),
        abort_on,
    ));
    let transformers: Vec<Arc<dyn ProjectionTransformer>> = vec![adapter.clone()];
    let (rt, recovered) = WorkspaceRuntime::open_or_init(
        host.clone(),
        tenant,
        workspace,
        principal,
        snap_path,
        transformers,
        &BTreeSet::new(),
    )?;
    Ok((rt, recovered, adapter))
}

#[test]
fn full_production_lifecycle_two_isolated_workspaces_with_genuine_abort() {
    const CHILD_ENV: &str = "HBLLM_LIFECYCLE_ABORT_DIR";
    if let Ok(dir_str) = std::env::var(CHILD_ENV) {
        let dir = PathBuf::from(dir_str);
        let host = Host::new();
        host.set_access("t1", "w1", "alice", true).unwrap();
        let (mut rt, _rec, _adapter) = open_runtime(
            &host,
            "t1",
            "w1",
            "alice",
            &dir.join("ws1.snap"),
            &dir.join("ws1.hbhs"),
            Some("orchid"),
        )
        .unwrap();
        // Inside production commit_and_publish: persists pending snapshot, writes real
        // .hbhs index for "orchid", then calls std::process::abort() before confirmation.
        let _ = rt.commit_and_publish(
            node("n1", "orchid"),
            "doc1",
            "orchid",
            SEARCH_TRANSFORM_VERSION,
            &[ProjectionKind::SearchIndex],
        );
        unreachable!("child must have aborted inside apply_and_persist");
    }

    let dir = std::env::temp_dir().join(format!("hbllm_prod_lifecycle_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let ws1_snap = dir.join("ws1.snap");
    let ws1_idx = dir.join("ws1.hbhs");
    let ws2_snap = dir.join("ws2.snap");
    let ws2_idx = dir.join("ws2.hbhs");

    // 1. Create two isolated workspaces using identical local IDs ("n1", "doc1").
    let host1 = Host::new();
    host1.set_access("t1", "w1", "alice", true).unwrap();
    host1.set_access("t2", "w1", "bob", true).unwrap();

    let (mut rt1, rec1, ad1) =
        open_runtime(&host1, "t1", "w1", "alice", &ws1_snap, &ws1_idx, None).unwrap();
    let (mut rt2, rec2, ad2) =
        open_runtime(&host1, "t2", "w1", "bob", &ws2_snap, &ws2_idx, None).unwrap();
    assert_eq!(rec1, 0);
    assert_eq!(rec2, 0);

    // 2. Attach unknown optional schema extension; commit, publish, and persist both.
    rt1.set_optional_extension("future.meta", "keep-across-all-restarts")
        .unwrap();
    let rev1_a = rt1
        .commit_and_publish(
            node("n1", "sunflower"),
            "doc1",
            "sunflower",
            SEARCH_TRANSFORM_VERSION,
            &[ProjectionKind::SearchIndex],
        )
        .unwrap();
    rt2.commit_and_publish(
        node("n1", "bamboo"),
        "doc1",
        "bamboo",
        SEARCH_TRANSFORM_VERSION,
        &[ProjectionKind::SearchIndex],
    )
    .unwrap();
    assert_eq!(ad1.query("sunflower"), 1);
    assert_eq!(ad2.query("bamboo"), 1);
    assert_eq!(ad1.query("bamboo"), 0);
    assert_eq!(ad2.query("sunflower"), 0);

    // 3. Unexpected forced termination inside production coordinated publication.
    let exe = std::env::current_exe().unwrap();
    let child_out = Command::new(exe)
        .args([
            "--exact",
            "full_production_lifecycle_two_isolated_workspaces_with_genuine_abort",
        ])
        .env(CHILD_ENV, &dir)
        .output()
        .unwrap();
    assert!(
        !child_out.status.success(),
        "expected abnormal termination via std::process::abort()"
    );

    // 4. Ordinary restart WITHOUT explicit recovery command -> auto-recovers "orchid".
    let host_after_crash = Host::new();
    host_after_crash
        .set_access("t1", "w1", "alice", true)
        .unwrap();
    let (mut rt1_restarted, recovered, ad1_restarted) = open_runtime(
        &host_after_crash,
        "t1",
        "w1",
        "alice",
        &ws1_snap,
        &ws1_idx,
        None,
    )
    .unwrap();
    assert_eq!(recovered, 1);
    assert_eq!(rt1_restarted.pending_count().unwrap(), 0);
    assert_eq!(
        rt1_restarted
            .workspace()
            .read_view()
            .get_node("n1")
            .unwrap()
            .unwrap()
            .properties
            .get("label")
            .map(String::as_str),
        Some("orchid")
    );
    assert_eq!(ad1_restarted.query("orchid"), 1);
    assert_eq!(ad1_restarted.query("sunflower"), 0);
    assert_eq!(
        rt1_restarted
            .optional_extensions()
            .unwrap()
            .get("future.meta")
            .map(String::as_str),
        Some("keep-across-all-restarts")
    );

    // 5. Correct knowledge ("orchid" -> "lavender"), persist, and restart again.
    let rev1_b = rt1_restarted
        .correct_and_publish(
            node("n1", "lavender"),
            "doc1",
            "lavender",
            SEARCH_TRANSFORM_VERSION,
            &[ProjectionKind::SearchIndex],
        )
        .unwrap();
    assert!(rev1_b > rev1_a);

    let host_final = Host::new();
    host_final.set_access("t1", "w1", "alice", true).unwrap();
    host_final.set_access("t2", "w1", "bob", true).unwrap();
    let (mut rt1_final, rec1_final, ad1_final) =
        open_runtime(&host_final, "t1", "w1", "alice", &ws1_snap, &ws1_idx, None).unwrap();
    let (rt2_final, rec2_final, ad2_final) =
        open_runtime(&host_final, "t2", "w1", "bob", &ws2_snap, &ws2_idx, None).unwrap();

    assert_eq!(rec1_final, 0);
    assert_eq!(rec2_final, 0);
    assert_eq!(rt1_final.pending_count().unwrap(), 0);
    assert_eq!(
        rt1_final
            .workspace()
            .read_view()
            .get_node("n1")
            .unwrap()
            .unwrap()
            .properties
            .get("label")
            .map(String::as_str),
        Some("lavender")
    );
    assert_eq!(
        rt2_final
            .workspace()
            .read_view()
            .get_node("n1")
            .unwrap()
            .unwrap()
            .properties
            .get("label")
            .map(String::as_str),
        Some("bamboo")
    );
    assert_eq!(ad1_final.query("lavender"), 1);
    assert_eq!(ad1_final.query("orchid"), 0);
    assert_eq!(ad2_final.query("bamboo"), 1);
    assert_eq!(ad2_final.query("lavender"), 0);
    assert_eq!(
        rt1_final
            .optional_extensions()
            .unwrap()
            .get("future.meta")
            .map(String::as_str),
        Some("keep-across-all-restarts")
    );

    // 6. Tombstone/forget doc1 in ws1, persist, and restart -> ws1 cleared, ws2 intact.
    rt1_final.tombstone_and_publish("doc1").unwrap();
    let host_after_tombstone = Host::new();
    host_after_tombstone
        .set_access("t1", "w1", "alice", true)
        .unwrap();
    host_after_tombstone
        .set_access("t2", "w1", "bob", true)
        .unwrap();
    let (rt1_tomb, rec1_tomb, ad1_tomb) = open_runtime(
        &host_after_tombstone,
        "t1",
        "w1",
        "alice",
        &ws1_snap,
        &ws1_idx,
        None,
    )
    .unwrap();
    let (_rt2_tomb, _rec2_tomb, ad2_tomb) = open_runtime(
        &host_after_tombstone,
        "t2",
        "w1",
        "bob",
        &ws2_snap,
        &ws2_idx,
        None,
    )
    .unwrap();
    assert_eq!(rec1_tomb, 0);
    assert_eq!(ad1_tomb.query("lavender"), 0);
    assert_eq!(ad2_tomb.query("bamboo"), 1);

    // 7. Destructive restore onto populated workspace without expected_tx_revision rejected.
    let dest_err = DurableWorkspaceStore::restore_owned(
        &ws1_snap,
        &host_after_tombstone,
        rt1_tomb.workspace(),
        None,
        &BTreeSet::new(),
    );
    assert_eq!(dest_err, Err(KernelError::StaleRevision));

    // 7. Missing transformer version fails explicitly without fallback.
    let h_missing = Host::new();
    h_missing.set_access("t1", "w1", "alice", true).unwrap();
    let (mut rt_missing, _, _) = open_runtime(
        &h_missing,
        "t1",
        "w1",
        "alice",
        &dir.join("missing.snap"),
        &dir.join("missing.hbhs"),
        None,
    )
    .unwrap();
    assert!(matches!(
        rt_missing.commit_and_publish(
            node("n9", "x"),
            "doc9",
            "x",
            "v999",
            &[ProjectionKind::SearchIndex],
        ),
        Err(KernelError::UnsupportedSchema(_))
    ));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn unverifiable_byte_only_and_wrong_adapter_receipts_rejected() {
    let dir = std::env::temp_dir().join(format!("hbllm_receipt_strict_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let artifact = dir.join("idx.hbhs");
    std::fs::write(&artifact, b"real-persisted-data").unwrap();

    let ticket = DerivedWorkTicket {
        partition_key: "2:t12:w15:alice".to_string(),
        doc_id: "doc1".to_string(),
        incarnation: 1,
        generation: 1,
        input_digest: "abc".to_string(),
        transform_version: "v1".to_string(),
        projection_kind: ProjectionKind::SearchIndex,
        operation: TicketOperation::Publish,
        adapter_id: SEARCH_ADAPTER_ID.to_string(),
        target_id: artifact.to_string_lossy().to_string(),
    };

    // Wrong adapter_id and altered on-disk file MUST be rejected.
    let good = DurableIndexReceipt::from_persisted_file_for_adapter(
        SEARCH_ADAPTER_ID,
        &ticket,
        "out",
        &artifact,
    )
    .unwrap();
    assert_eq!(
        good.verify_persistent("other_adapter/1.0", &ticket, "out"),
        Err(KernelError::Conflict)
    );
    assert_eq!(
        good.verify_persistent(SEARCH_ADAPTER_ID, &ticket, "out"),
        Ok(())
    );
    assert_eq!(good.verify_on_disk(), Ok(()));

    std::fs::write(&artifact, b"tampered-after-receipt").unwrap();
    assert_eq!(
        good.verify_persistent(SEARCH_ADAPTER_ID, &ticket, "out"),
        Err(KernelError::Conflict)
    );
    assert_eq!(good.verify_on_disk(), Err(KernelError::Conflict));

    let _ = std::fs::remove_dir_all(&dir);
}
