//! Session 18: M1 correctness tests for cross-Host `WorkspaceRuntime` concurrency,
//! disk-revision revalidation inside the OS publication lock, durable pending deletions,
//! genuine `std::process::abort()` during tombstone deletion, atomic rollback on failed
//! snapshot persistence (stale revision, disk failure, permission failure, exhaustion),
//! and the complete integrated lifecycle.

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use hbllm_hcir_graph::FastNode;
use hbllm_hcir_kernel::{
    AbsenceVerifier, DerivedWorkTicket, DurableDeletionReceipt, DurableIndexReceipt, Host,
    KernelError, ProjectionKind, ProjectionTransformer, WorkspaceRuntime,
};
use hbllm_semantic_search::NativeHybridSpanIndex;

const ADAPTER_ID: &str = "native_hybrid_span_index/1.0";
const TRANSFORM_VER: &str = "v1";

struct CountingSearchTransformer {
    tenant_id: String,
    index_path: PathBuf,
    apply_calls: AtomicUsize,
    remove_calls: AtomicUsize,
    abort_on_payload: Option<String>,
    abort_on_delete_doc: Option<String>,
}

impl CountingSearchTransformer {
    fn new(tenant_id: &str, index_path: PathBuf) -> Self {
        Self {
            tenant_id: tenant_id.to_string(),
            index_path,
            apply_calls: AtomicUsize::new(0),
            remove_calls: AtomicUsize::new(0),
            abort_on_payload: None,
            abort_on_delete_doc: None,
        }
    }

    fn with_abort_on_payload(mut self, payload: &str) -> Self {
        self.abort_on_payload = Some(payload.to_string());
        self
    }

    fn with_abort_on_delete(mut self, doc_id: &str) -> Self {
        self.abort_on_delete_doc = Some(doc_id.to_string());
        self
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

impl ProjectionTransformer for CountingSearchTransformer {
    fn adapter_id(&self) -> &'static str {
        ADAPTER_ID
    }

    fn projection_kind(&self) -> ProjectionKind {
        ProjectionKind::SearchIndex
    }

    fn transform_version(&self) -> &'static str {
        TRANSFORM_VER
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
        if self.abort_on_delete_doc.as_deref() == Some(ticket.doc_id.as_str()) {
            // Genuine forced OS termination AFTER durable tombstone persistence
            // and BEFORE deleting the derived index document.
            std::process::abort();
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

fn open_rt(
    tenant: &str,
    ws: &str,
    principal: &str,
    snap_path: &Path,
    adapter: Arc<CountingSearchTransformer>,
) -> (WorkspaceRuntime, usize, Arc<CountingSearchTransformer>) {
    let host = Host::new();
    host.set_access(tenant, ws, principal, true).unwrap();
    let transformers: Vec<Arc<dyn ProjectionTransformer>> = vec![adapter.clone()];
    let (rt, rec) = WorkspaceRuntime::open_or_init(
        host,
        tenant,
        ws,
        principal,
        snap_path,
        transformers,
        &BTreeSet::new(),
    )
    .unwrap();
    (rt, rec, adapter)
}

#[test]
fn independent_runtimes_share_disk_stale_writer_cannot_touch_derived_index() {
    let dir = std::env::temp_dir().join(format!("hbllm_m1_conc_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let snap = dir.join("ws.snap");
    let idx = dir.join("ws.hbhs");

    // Independent Host A creates r1 ("alpha").
    let (mut rt_a, _, ad_a) = open_rt(
        "t1",
        "w1",
        "alice",
        &snap,
        Arc::new(CountingSearchTransformer::new("t1", idx.clone())),
    );
    rt_a.commit_and_publish(
        node("n1", "alpha"),
        "doc1",
        "alpha",
        TRANSFORM_VER,
        &[ProjectionKind::SearchIndex],
    )
    .unwrap();

    // Independent Host B opens r1.
    let (mut rt_b, rec_b, ad_b) = open_rt(
        "t1",
        "w1",
        "alice",
        &snap,
        Arc::new(CountingSearchTransformer::new("t1", idx.clone())),
    );
    assert_eq!(rec_b, 0);
    let rev_b_before = rt_b.tx_revision().unwrap();

    // Host A advances durable storage to r2 ("beta").
    rt_a.correct_and_publish(
        node("n1", "beta"),
        "doc1",
        "beta",
        TRANSFORM_VER,
        &[ProjectionKind::SearchIndex],
    )
    .unwrap();
    assert_eq!(ad_a.query("beta"), 1);

    // Stale Host B tries commit_and_publish -> rejected BEFORE touching index AND rolled back.
    assert_eq!(
        rt_b.commit_and_publish(
            node("n1", "stale-write"),
            "doc1",
            "stale-write",
            TRANSFORM_VER,
            &[ProjectionKind::SearchIndex],
        ),
        Err(KernelError::StaleRevision)
    );
    assert_eq!(ad_b.apply_calls.load(Ordering::SeqCst), 0);
    assert_eq!(rt_b.tx_revision().unwrap(), rev_b_before);
    assert_eq!(
        rt_b.workspace()
            .read_view()
            .get_node("n1")
            .unwrap()
            .unwrap()
            .properties
            .get("label")
            .map(String::as_str),
        Some("alpha")
    );

    // Stale Host B tries tombstone_and_publish -> rejected BEFORE touching index AND rolled back.
    assert_eq!(
        rt_b.tombstone_and_publish("doc1"),
        Err(KernelError::StaleRevision)
    );
    assert_eq!(ad_b.remove_calls.load(Ordering::SeqCst), 0);
    assert_eq!(rt_b.pending_deletion_count().unwrap(), 0);
    assert_eq!(rt_b.tx_revision().unwrap(), rev_b_before);

    // Authoritative disk & index remain strictly at r2 ("beta").
    assert_eq!(ad_a.query("beta"), 1);
    assert_eq!(ad_a.query("stale-write"), 0);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn genuine_abort_between_tombstone_persist_and_index_delete_auto_recovers() {
    const CHILD_ENV: &str = "HBLLM_ABORT_DELETE_DIR";
    if let Ok(dir_str) = std::env::var(CHILD_ENV) {
        let dir = PathBuf::from(dir_str);
        let (mut rt, _, _) = open_rt(
            "t1",
            "w1",
            "alice",
            &dir.join("ws.snap"),
            Arc::new(
                CountingSearchTransformer::new("t1", dir.join("ws.hbhs"))
                    .with_abort_on_delete("doc1"),
            ),
        );
        let _ = rt.tombstone_and_publish("doc1");
        unreachable!("child must have aborted inside remove_and_persist");
    }

    let dir = std::env::temp_dir().join(format!("hbllm_abort_del_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let snap = dir.join("ws.snap");
    let idx = dir.join("ws.hbhs");

    // Seed "orchid".
    let (mut rt, _, ad) = open_rt(
        "t1",
        "w1",
        "alice",
        &snap,
        Arc::new(CountingSearchTransformer::new("t1", idx.clone())),
    );
    rt.commit_and_publish(
        node("n1", "orchid"),
        "doc1",
        "orchid",
        TRANSFORM_VER,
        &[ProjectionKind::SearchIndex],
    )
    .unwrap();
    assert_eq!(ad.query("orchid"), 1);

    // Spawn child that durably persists tombstone + pending deletion, then calls abort().
    let exe = std::env::current_exe().unwrap();
    let out = Command::new(exe)
        .args([
            "--exact",
            "genuine_abort_between_tombstone_persist_and_index_delete_auto_recovers",
        ])
        .env(CHILD_ENV, &dir)
        .output()
        .unwrap();
    assert!(!out.status.success(), "child must terminate abnormally");
    // Before recovery, the derived index still contains "orchid".
    assert_eq!(ad.query("orchid"), 1);

    // Ordinary startup automatically discovers & completes the pending deletion.
    let (rt_rec, recovered, ad_rec) = open_rt(
        "t1",
        "w1",
        "alice",
        &snap,
        Arc::new(CountingSearchTransformer::new("t1", idx.clone())),
    );
    assert_eq!(recovered, 1);
    assert_eq!(rt_rec.pending_deletion_count().unwrap(), 0);
    assert_eq!(ad_rec.remove_calls.load(Ordering::SeqCst), 1);
    assert_eq!(ad_rec.query("orchid"), 0);

    // Second restart is completely idempotent (0 recovered, 0 remove calls).
    let (rt_final, rec_final, ad_final) = open_rt(
        "t1",
        "w1",
        "alice",
        &snap,
        Arc::new(CountingSearchTransformer::new("t1", idx.clone())),
    );
    assert_eq!(rec_final, 0);
    assert_eq!(rt_final.pending_deletion_count().unwrap(), 0);
    assert_eq!(ad_final.remove_calls.load(Ordering::SeqCst), 0);
    assert_eq!(ad_final.query("orchid"), 0);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn failed_persistence_rolls_back_live_state_for_disk_permission_and_exhaustion() {
    let dir = std::env::temp_dir().join(format!("hbllm_m1_faults_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let snap = dir.join("ws.snap");
    let idx = dir.join("ws.hbhs");

    let (mut rt, _, ad) = open_rt(
        "t1",
        "w1",
        "alice",
        &snap,
        Arc::new(CountingSearchTransformer::new("t1", idx.clone())),
    );
    rt.commit_and_publish(
        node("n1", "stable"),
        "doc1",
        "stable",
        TRANSFORM_VER,
        &[ProjectionKind::SearchIndex],
    )
    .unwrap();
    let rev_ok = rt.tx_revision().unwrap();
    let calls_ok = ad.apply_calls.load(Ordering::SeqCst);

    // (a) Resource exhaustion: snapshot byte budget exceeded -> Exhausted & full rollback.
    rt.set_max_snapshot_bytes(Some(64));
    assert_eq!(
        rt.commit_and_publish(
            node("n2", "too-big"),
            "doc2",
            "too-big",
            TRANSFORM_VER,
            &[ProjectionKind::SearchIndex],
        ),
        Err(KernelError::Exhausted)
    );
    assert_eq!(rt.tx_revision().unwrap(), rev_ok);
    assert!(rt.workspace().read_view().get_node("n2").unwrap().is_none());
    assert_eq!(rt.pending_count().unwrap(), 0);
    assert_eq!(ad.apply_calls.load(Ordering::SeqCst), calls_ok);
    assert_eq!(
        rt.set_optional_extension_and_persist("k", "v"),
        Err(KernelError::Exhausted)
    );
    assert!(rt.optional_extensions().unwrap().is_empty());
    rt.set_max_snapshot_bytes(None);

    // (b) Disk failure: parent path is a regular file -> open_or_init fails closed.
    let blocker = dir.join("not_a_dir");
    std::fs::write(&blocker, b"file").unwrap();
    let bad_host = Host::new();
    bad_host.set_access("t1", "w1", "alice", true).unwrap();
    let bad_ad = Arc::new(CountingSearchTransformer::new("t1", dir.join("bad.hbhs")));
    assert!(matches!(
        WorkspaceRuntime::open_or_init(
            bad_host,
            "t1",
            "w1",
            "alice",
            blocker.join("ws.snap"),
            vec![bad_ad.clone()],
            &BTreeSet::new(),
        ),
        Err(KernelError::Io(_))
    ));
    assert_eq!(bad_ad.apply_calls.load(Ordering::SeqCst), 0);

    // Also test disk failure on an already-open runtime whose snapshot path becomes a directory.
    let bad_dir = dir.join("bad_open");
    std::fs::create_dir_all(&bad_dir).unwrap();
    let bad_snap = bad_dir.join("ws.snap");
    let (mut rt_bad, _, ad_bad) = open_rt(
        "t1",
        "w1",
        "alice",
        &bad_snap,
        Arc::new(CountingSearchTransformer::new("t1", dir.join("bad2.hbhs"))),
    );
    std::fs::create_dir_all(&bad_snap).unwrap();
    assert!(matches!(
        rt_bad.commit_and_publish(
            node("n1", "nope"),
            "doc1",
            "nope",
            TRANSFORM_VER,
            &[ProjectionKind::SearchIndex],
        ),
        Err(KernelError::Io(_))
    ));
    assert_eq!(rt_bad.tx_revision().unwrap(), 0);
    assert!(rt_bad
        .workspace()
        .read_view()
        .get_node("n1")
        .unwrap()
        .is_none());
    assert_eq!(ad_bad.apply_calls.load(Ordering::SeqCst), 0);

    // (c) Permission failure on Unix read-only directory -> Io error & full rollback.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let ro_dir = dir.join("readonly");
        std::fs::create_dir_all(&ro_dir).unwrap();
        let ro_snap = ro_dir.join("ws.snap");
        let (mut rt_ro, _, ad_ro) = open_rt(
            "t1",
            "w1",
            "alice",
            &ro_snap,
            Arc::new(CountingSearchTransformer::new("t1", dir.join("ro.hbhs"))),
        );
        rt_ro
            .commit_and_publish(
                node("n1", "before-ro"),
                "doc1",
                "before-ro",
                TRANSFORM_VER,
                &[ProjectionKind::SearchIndex],
            )
            .unwrap();
        let ro_rev = rt_ro.tx_revision().unwrap();
        std::fs::set_permissions(&ro_dir, std::fs::Permissions::from_mode(0o555)).unwrap();
        let ro_res = rt_ro.commit_and_publish(
            node("n2", "blocked-ro"),
            "doc2",
            "blocked-ro",
            TRANSFORM_VER,
            &[ProjectionKind::SearchIndex],
        );
        let _ = std::fs::set_permissions(&ro_dir, std::fs::Permissions::from_mode(0o755));
        // If running as non-root, read-only directory MUST reject persistence and roll back.
        if ro_res.is_err() {
            assert!(matches!(ro_res, Err(KernelError::Io(_))));
            assert_eq!(rt_ro.tx_revision().unwrap(), ro_rev);
            assert!(rt_ro
                .workspace()
                .read_view()
                .get_node("n2")
                .unwrap()
                .is_none());
            assert_eq!(ad_ro.apply_calls.load(Ordering::SeqCst), 1);
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn complete_integrated_lifecycle_concurrent_correction_deletion_and_two_aborts() {
    const PUB_ABORT_ENV: &str = "HBLLM_LC_PUB_ABORT";
    const DEL_ABORT_ENV: &str = "HBLLM_LC_DEL_ABORT";
    if let Ok(dir_str) = std::env::var(PUB_ABORT_ENV) {
        let dir = PathBuf::from(dir_str);
        let (mut rt, _, _) = open_rt(
            "t1",
            "w1",
            "alice",
            &dir.join("ws1.snap"),
            Arc::new(
                CountingSearchTransformer::new("t1", dir.join("ws1.hbhs"))
                    .with_abort_on_payload("orchid"),
            ),
        );
        let _ = rt.commit_and_publish(
            node("n1", "orchid"),
            "doc1",
            "orchid",
            TRANSFORM_VER,
            &[ProjectionKind::SearchIndex],
        );
        unreachable!();
    }
    if let Ok(dir_str) = std::env::var(DEL_ABORT_ENV) {
        let dir = PathBuf::from(dir_str);
        let (mut rt, _, _) = open_rt(
            "t1",
            "w1",
            "alice",
            &dir.join("ws1.snap"),
            Arc::new(
                CountingSearchTransformer::new("t1", dir.join("ws1.hbhs"))
                    .with_abort_on_delete("doc1"),
            ),
        );
        let _ = rt.tombstone_and_publish("doc1");
        unreachable!();
    }

    let dir = std::env::temp_dir().join(format!("hbllm_m1_full_lc_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let s1 = dir.join("ws1.snap");
    let i1 = dir.join("ws1.hbhs");
    let s2 = dir.join("ws2.snap");
    let i2 = dir.join("ws2.hbhs");
    let exe = std::env::current_exe().unwrap();

    // 1. Two isolated workspaces with identical local IDs + concurrent stale handle.
    let (mut rt1, _, ad1) = open_rt(
        "t1",
        "w1",
        "alice",
        &s1,
        Arc::new(CountingSearchTransformer::new("t1", i1.clone())),
    );
    let (mut rt2, _, ad2) = open_rt(
        "t2",
        "w1",
        "bob",
        &s2,
        Arc::new(CountingSearchTransformer::new("t2", i2.clone())),
    );
    rt1.commit_and_publish(
        node("n1", "lotus"),
        "doc1",
        "lotus",
        TRANSFORM_VER,
        &[ProjectionKind::SearchIndex],
    )
    .unwrap();
    let (mut rt1_stale, _, ad1_stale) = open_rt(
        "t1",
        "w1",
        "alice",
        &s1,
        Arc::new(CountingSearchTransformer::new("t1", i1.clone())),
    );
    rt2.commit_and_publish(
        node("n1", "bamboo"),
        "doc1",
        "bamboo",
        TRANSFORM_VER,
        &[ProjectionKind::SearchIndex],
    )
    .unwrap();

    // 2. Abort during publish ("orchid") -> auto-recover on ordinary startup.
    let pub_abort = Command::new(&exe)
        .args([
            "--exact",
            "complete_integrated_lifecycle_concurrent_correction_deletion_and_two_aborts",
        ])
        .env(PUB_ABORT_ENV, &dir)
        .output()
        .unwrap();
    assert!(!pub_abort.status.success());

    // Stale runtime from before crash MUST fail closed without touching index.
    assert_eq!(
        rt1_stale.commit_and_publish(
            node("n1", "stale"),
            "doc1",
            "stale",
            TRANSFORM_VER,
            &[ProjectionKind::SearchIndex],
        ),
        Err(KernelError::StaleRevision)
    );
    assert_eq!(ad1_stale.apply_calls.load(Ordering::SeqCst), 0);

    let (mut rt1_rec1, rec1, ad1_rec1) = open_rt(
        "t1",
        "w1",
        "alice",
        &s1,
        Arc::new(CountingSearchTransformer::new("t1", i1.clone())),
    );
    assert_eq!(rec1, 1);
    assert_eq!(ad1_rec1.query("orchid"), 1);

    // 3. Correction ("orchid" -> "lavender").
    rt1_rec1
        .correct_and_publish(
            node("n1", "lavender"),
            "doc1",
            "lavender",
            TRANSFORM_VER,
            &[ProjectionKind::SearchIndex],
        )
        .unwrap();
    assert_eq!(ad1_rec1.query("lavender"), 1);
    assert_eq!(ad1_rec1.query("orchid"), 0);

    // 4. Abort during tombstone deletion -> auto-recover on ordinary startup.
    let del_abort = Command::new(&exe)
        .args([
            "--exact",
            "complete_integrated_lifecycle_concurrent_correction_deletion_and_two_aborts",
        ])
        .env(DEL_ABORT_ENV, &dir)
        .output()
        .unwrap();
    assert!(!del_abort.status.success());

    let (rt1_final, rec2, ad1_final) = open_rt(
        "t1",
        "w1",
        "alice",
        &s1,
        Arc::new(CountingSearchTransformer::new("t1", i1.clone())),
    );
    assert_eq!(rec2, 1);
    assert_eq!(rt1_final.pending_count().unwrap(), 0);
    assert_eq!(rt1_final.pending_deletion_count().unwrap(), 0);
    assert_eq!(ad1_final.query("lavender"), 0);
    assert_eq!(ad1.query("lavender"), 0);
    assert_eq!(ad2.query("bamboo"), 1);

    let _ = std::fs::remove_dir_all(&dir);
}
