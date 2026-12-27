//! Session 23 durable recovery protocol closure tests (`S1`–`S10`).

#[cfg(feature = "failpoints")]
use std::collections::{BTreeSet, HashMap};
#[cfg(feature = "failpoints")]
use std::path::{Path, PathBuf};
#[cfg(feature = "failpoints")]
use std::sync::atomic::{AtomicUsize, Ordering};
#[cfg(feature = "failpoints")]
use std::sync::Arc;

#[cfg(feature = "failpoints")]
use hbllm_hcir_graph::FastNode;
#[cfg(feature = "failpoints")]
use hbllm_hcir_kernel::{
    AbsenceVerifier, DerivedWorkTicket, DurableDeletionReceipt, DurableIndexReceipt,
    DurableWorkspaceStore, Host, KernelError, ProjectionKind, ProjectionTransformer,
    WorkspaceRuntime,
};
#[cfg(feature = "failpoints")]
use hbllm_semantic_search::NativeHybridSpanIndex;

#[test]
fn s4_path_derivation_disjoint_and_rejects_meta_dir() {
    use hbllm_hcir_kernel::store::recovery_record_path;
    let base = std::env::temp_dir().join(format!("hbllm_s23_paths_{}", std::process::id()));
    let p_snap = recovery_record_path(&base.join("workspace.snap")).unwrap();
    let p_json = recovery_record_path(&base.join("workspace.json")).unwrap();
    let p_fence = recovery_record_path(&base.join("workspace.snap.fence")).unwrap();
    let p_lock = recovery_record_path(&base.join("workspace.snap.lock")).unwrap();
    assert_ne!(p_snap, p_json);
    assert_ne!(p_snap, p_fence);
    assert_ne!(p_snap, p_lock);
    assert_ne!(p_json, p_fence);
    assert_ne!(p_json, p_lock);
    assert_ne!(p_fence, p_lock);
    assert_eq!(
        recovery_record_path(&base.join(".hcir_meta").join("inside.snap")),
        Err(hbllm_hcir_kernel::KernelError::Conflict)
    );
}

#[cfg(feature = "failpoints")]
struct Verifier {
    tenant_id: String,
    index_path: PathBuf,
}

#[cfg(feature = "failpoints")]
impl AbsenceVerifier for Verifier {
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

#[cfg(feature = "failpoints")]
struct Adapter {
    tenant_id: String,
    index_path: PathBuf,
    apply_calls: AtomicUsize,
    remove_calls: AtomicUsize,
}

#[cfg(feature = "failpoints")]
impl Adapter {
    fn new(tenant_id: &str, index_path: PathBuf) -> Self {
        Self {
            tenant_id: tenant_id.to_string(),
            index_path,
            apply_calls: AtomicUsize::new(0),
            remove_calls: AtomicUsize::new(0),
        }
    }
}

#[cfg(feature = "failpoints")]
impl ProjectionTransformer for Adapter {
    fn adapter_id(&self) -> &'static str {
        "s23-search/1.0"
    }

    fn projection_kind(&self) -> ProjectionKind {
        ProjectionKind::SearchIndex
    }

    fn transform_version(&self) -> &'static str {
        "v1"
    }

    fn target_id(&self) -> String {
        self.index_path.to_string_lossy().to_string()
    }

    fn expected_artifact_path(&self) -> Option<PathBuf> {
        Some(self.index_path.clone())
    }

    fn absence_verifier(&self) -> Option<Arc<dyn AbsenceVerifier>> {
        Some(Arc::new(Verifier {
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
        if self.index_path.exists() {
            let mut idx =
                NativeHybridSpanIndex::load_from_snapshot(self.index_path.to_str().unwrap())
                    .map_err(|e| KernelError::Io(e.to_string()))?;
            idx.remove_document(&self.tenant_id, &ticket.doc_id);
            idx.save_snapshot(self.index_path.to_str().unwrap())
                .map_err(|e| KernelError::Io(e.to_string()))?;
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

#[cfg(feature = "failpoints")]
fn node(id: &str, props: &[(&str, &str)]) -> FastNode {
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

#[cfg(feature = "failpoints")]
fn fresh_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("hbllm_s23_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[cfg(feature = "failpoints")]
fn open_rt(
    host: &Host,
    tenant: &str,
    workspace: &str,
    principal: &str,
    snap: &Path,
    ad: Arc<Adapter>,
) -> (WorkspaceRuntime, usize) {
    WorkspaceRuntime::open_or_init(
        host.clone(),
        tenant,
        workspace,
        principal,
        snap,
        vec![ad as Arc<dyn ProjectionTransformer>],
        &BTreeSet::new(),
    )
    .unwrap()
}

/// S4 baseline: `workspace.snap` and `workspace.json` MUST NOT collide on metadata paths.
#[cfg(feature = "failpoints")]
#[test]
fn s4_same_stem_different_extensions_and_reserved_suffixes_are_independent() {
    use hbllm_hcir_kernel::store::{arm_persist_failpoint, PersistFailpoint};

    let dir = fresh_dir("s4_same_stem");
    let snap_a = dir.join("workspace.snap");
    let snap_b = dir.join("workspace.json");
    let snap_c = dir.join("workspace.snap.fence");
    let idx_a = dir.join("a.hbhs");
    let idx_b = dir.join("b.hbhs");
    let idx_c = dir.join("c.hbhs");

    let host = Host::new();
    host.set_access("tA", "w1", "alice", true).unwrap();
    host.set_access("tB", "w1", "bob", true).unwrap();
    host.set_access("tC", "w1", "carol", true).unwrap();

    let (mut rt_a, _) = open_rt(
        &host,
        "tA",
        "w1",
        "alice",
        &snap_a,
        Arc::new(Adapter::new("tA", idx_a)),
    );
    let (mut rt_b, _) = open_rt(
        &host,
        "tB",
        "w1",
        "bob",
        &snap_b,
        Arc::new(Adapter::new("tB", idx_b.clone())),
    );
    let (mut rt_c, _) = open_rt(
        &host,
        "tC",
        "w1",
        "carol",
        &snap_c,
        Arc::new(Adapter::new("tC", idx_c.clone())),
    );

    rt_a.commit_and_publish(
        node("na", &[("label", "a")]),
        "da",
        "a",
        "v1",
        &[ProjectionKind::SearchIndex],
    )
    .unwrap();
    rt_b.commit_and_publish(
        node("nb", &[("label", "b")]),
        "db",
        "b",
        "v1",
        &[ProjectionKind::SearchIndex],
    )
    .unwrap();
    rt_c.commit_and_publish(
        node("nc", &[("label", "c")]),
        "dc",
        "c",
        "v1",
        &[ProjectionKind::SearchIndex],
    )
    .unwrap();
    let bytes_c_before = std::fs::read(&snap_c).unwrap();

    // Fence workspace.snap -> workspace.json AND workspace.snap.fence MUST stay completely independent!
    arm_persist_failpoint(Some(PersistFailpoint::AfterRenameBeforeDirSync));
    assert!(matches!(
        rt_a.commit_and_publish(
            node("na2", &[("label", "a2")]),
            "da2",
            "a2",
            "v1",
            &[ProjectionKind::SearchIndex]
        ),
        Err(KernelError::UncertainCommit(_))
    ));
    assert_eq!(std::fs::read(&snap_c).unwrap(), bytes_c_before);

    // Fresh Host opening workspace.json MUST succeed cleanly (zero cross-workspace fence collision!).
    let h_b2 = Host::new();
    h_b2.set_access("tB", "w1", "bob", true).unwrap();
    let (mut rt_b2, rec_b) = open_rt(
        &h_b2,
        "tB",
        "w1",
        "bob",
        &snap_b,
        Arc::new(Adapter::new("tB", idx_b)),
    );
    assert_eq!(rec_b, 0);
    rt_b2
        .commit_and_publish(
            node("nb2", &[("label", "b2")]),
            "db2",
            "b2",
            "v1",
            &[ProjectionKind::SearchIndex],
        )
        .unwrap();

    // Fresh Host opening workspace.snap.fence MUST also succeed cleanly!
    let h_c2 = Host::new();
    h_c2.set_access("tC", "w1", "carol", true).unwrap();
    let (_rt_c2, rec_c) = open_rt(
        &h_c2,
        "tC",
        "w1",
        "carol",
        &snap_c,
        Arc::new(Adapter::new("tC", idx_c)),
    );
    assert_eq!(rec_c, 0);

    let _ = std::fs::remove_dir_all(&dir);
}

/// S5 baseline: Missing snapshot with unresolved recovery record MUST NOT become a new empty workspace.
#[cfg(feature = "failpoints")]
#[test]
fn s5_missing_snapshot_with_unresolved_recovery_fails_closed() {
    use hbllm_hcir_kernel::store::{arm_persist_failpoint, PersistFailpoint};

    let dir = fresh_dir("s5_missing");
    let snap = dir.join("ws.snap");
    let idx = dir.join("ws.hbhs");
    let host_a = Host::new();
    host_a.set_access("t1", "w1", "alice", true).unwrap();
    let (mut rt_a, _) = open_rt(
        &host_a,
        "t1",
        "w1",
        "alice",
        &snap,
        Arc::new(Adapter::new("t1", idx.clone())),
    );
    rt_a.commit_and_publish(
        node("n1", &[("label", "base")]),
        "d1",
        "base",
        "v1",
        &[ProjectionKind::SearchIndex],
    )
    .unwrap();

    arm_persist_failpoint(Some(PersistFailpoint::AfterRenameBeforeDirSync));
    assert!(matches!(
        rt_a.commit_and_publish(
            node("n2", &[("label", "lost")]),
            "d2",
            "lost",
            "v1",
            &[ProjectionKind::SearchIndex]
        ),
        Err(KernelError::UncertainCommit(_))
    ));
    // Simulate missing snapshot file while recovery evidence remains durable!
    std::fs::remove_file(&snap).unwrap();

    let host_b = Host::new();
    host_b.set_access("t1", "w1", "alice", true).unwrap();
    let res = WorkspaceRuntime::open_or_init(
        host_b,
        "t1",
        "w1",
        "alice",
        &snap,
        vec![Arc::new(Adapter::new("t1", idx))],
        &BTreeSet::new(),
    );
    assert!(
        res.is_err(),
        "missing snapshot with durable recovery evidence must fail closed!"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

/// S6 baseline: Fresh Host calling direct save_owned while recovery record exists MUST fail closed.
#[cfg(feature = "failpoints")]
#[test]
fn s6_fresh_host_direct_save_blocked_by_unresolved_recovery() {
    use hbllm_hcir_kernel::store::{arm_persist_failpoint, PersistFailpoint};

    let dir = fresh_dir("s6_cross_host");
    let snap = dir.join("ws.snap");
    let idx = dir.join("ws.hbhs");
    let host_a = Host::new();
    host_a.set_access("t1", "w1", "alice", true).unwrap();
    let (mut rt_a, _) = open_rt(
        &host_a,
        "t1",
        "w1",
        "alice",
        &snap,
        Arc::new(Adapter::new("t1", idx.clone())),
    );
    rt_a.commit_and_publish(
        node("n1", &[("label", "base")]),
        "d1",
        "base",
        "v1",
        &[ProjectionKind::SearchIndex],
    )
    .unwrap();

    // Open an existing second runtime BEFORE uncertainty occurs.
    let host_pre = Host::new();
    host_pre.set_access("t1", "w1", "alice", true).unwrap();
    let ad_pre = Arc::new(Adapter::new("t1", idx));
    let (mut rt_pre, _) = open_rt(&host_pre, "t1", "w1", "alice", &snap, ad_pre.clone());
    let pre_applies = ad_pre.apply_calls.load(Ordering::SeqCst);

    arm_persist_failpoint(Some(PersistFailpoint::AfterRenameBeforeDirSync));
    assert!(matches!(
        rt_a.commit_and_publish(
            node("n2", &[("label", "unc")]),
            "d2",
            "unc",
            "v1",
            &[ProjectionKind::SearchIndex]
        ),
        Err(KernelError::UncertainCommit(_))
    ));
    let digest = DurableWorkspaceStore::peek_disk_digest(&snap).unwrap();
    let bytes_before = std::fs::read(&snap).unwrap();

    // Existing second runtime MUST fail closed BEFORE touching adapter or disk!
    assert!(matches!(
        rt_pre.commit_and_publish(
            node("np", &[("label", "pre-bypass")]),
            "dp",
            "pre-bypass",
            "v1",
            &[ProjectionKind::SearchIndex]
        ),
        Err(KernelError::UncertainCommit(_))
    ));
    assert_eq!(ad_pre.apply_calls.load(Ordering::SeqCst), pre_applies);
    assert_eq!(std::fs::read(&snap).unwrap(), bytes_before);

    // Fresh Host B creates a handle with an identical partition and tries direct save_owned!
    let host_b = Host::new();
    host_b.set_access("t1", "w1", "alice", true).unwrap();
    let ws_b = host_b.open("t1", "w1", "alice").unwrap();
    ws_b.commit_port()
        .upsert_node(node("evil", &[("label", "bypass")]))
        .unwrap();
    let res = DurableWorkspaceStore::save_owned(&snap, &host_b, &ws_b, Some(&digest));
    assert!(matches!(
        res,
        Err(KernelError::UncertainCommit(_)) | Err(KernelError::Conflict)
    ));
    assert_eq!(std::fs::read(&snap).unwrap(), bytes_before);

    let _ = std::fs::remove_dir_all(&dir);
}

/// S1: Every recovery-record preparation failure prevents snapshot replacement & keeps errors visible.
#[cfg(feature = "failpoints")]
#[test]
fn s1_recovery_prepare_failures_never_replace_snapshot() {
    use hbllm_hcir_kernel::store::{arm_persist_failpoint, recovery_record_path, PersistFailpoint};

    for fp in [
        PersistFailpoint::RecoveryPrepareSerialize,
        PersistFailpoint::RecoveryPrepareWrite,
        PersistFailpoint::RecoveryPrepareRename,
        PersistFailpoint::RecoveryPrepareDirSync,
    ] {
        let dir = fresh_dir(&format!("s1_{fp:?}"));
        let snap = dir.join("ws.snap");
        let idx = dir.join("ws.hbhs");
        let host = Host::new();
        host.set_access("t1", "w1", "alice", true).unwrap();
        let ad = Arc::new(Adapter::new("t1", idx));
        let (mut rt, _) = open_rt(&host, "t1", "w1", "alice", &snap, ad.clone());
        rt.commit_and_publish(
            node("n1", &[("label", "base")]),
            "d1",
            "base",
            "v1",
            &[ProjectionKind::SearchIndex],
        )
        .unwrap();
        let bytes_before = std::fs::read(&snap).unwrap();
        let applies_before = ad.apply_calls.load(Ordering::SeqCst);

        arm_persist_failpoint(Some(fp));
        let res = rt.commit_and_publish(
            node("n2", &[("label", "blocked")]),
            "d2",
            "blocked",
            "v1",
            &[ProjectionKind::SearchIndex],
        );
        arm_persist_failpoint(None);
        assert!(res.is_err(), "failpoint {fp:?} must return error");
        // Snapshot MUST remain byte-for-byte unchanged and zero adapter calls occurred!
        assert_eq!(std::fs::read(&snap).unwrap(), bytes_before);
        assert_eq!(ad.apply_calls.load(Ordering::SeqCst), applies_before);
        if fp == PersistFailpoint::RecoveryPrepareDirSync {
            // Prepare dir-sync uncertainty MUST retain recovery record & fence partition!
            assert!(recovery_record_path(&snap).unwrap().exists());
            assert!(matches!(
                rt.tx_revision(),
                Err(KernelError::UncertainCommit(_))
            ));
        } else {
            assert!(!recovery_record_path(&snap).unwrap().exists());
            assert!(rt.workspace().read_view().get_node("n1").unwrap().is_some());
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// S2 & S3: Genuine `std::process::abort()` child crashes after Prepare (before rename)
/// and after Rename (before dir-sync), including initial creation (`S2`).
#[cfg(feature = "failpoints")]
#[test]
fn s2_s3_genuine_child_aborts_at_prepare_and_post_rename_boundaries() {
    use hbllm_hcir_kernel::store::{
        recovery_record_path, set_persist_pause_hook, PersistPausePoint,
    };
    use std::process::Command;

    const ABORT_S2_INIT_ENV: &str = "HBLLM_S23_ABORT_PREPARE_INIT";
    const ABORT_S2_REPL_ENV: &str = "HBLLM_S23_ABORT_PREPARE_REPL";
    const ABORT_S3_ENV: &str = "HBLLM_S23_ABORT_AFTER_RENAME";

    if let Ok(dir_str) = std::env::var(ABORT_S2_INIT_ENV) {
        let dir = PathBuf::from(dir_str);
        let host = Host::new();
        host.set_access("t1", "w1", "alice", true).unwrap();
        let (mut rt, _) = open_rt(
            &host,
            "t1",
            "w1",
            "alice",
            &dir.join("init.snap"),
            Arc::new(Adapter::new("t1", dir.join("init.hbhs"))),
        );
        set_persist_pause_hook(Some(Arc::new(|pt| {
            if pt == PersistPausePoint::AfterPrepareBeforeRename {
                std::process::abort();
            }
        })));
        let _ = rt.set_optional_extension_and_persist("k", "v");
        unreachable!();
    }
    if let Ok(dir_str) = std::env::var(ABORT_S2_REPL_ENV) {
        let dir = PathBuf::from(dir_str);
        let host = Host::new();
        host.set_access("t1", "w1", "alice", true).unwrap();
        let (mut rt, _) = open_rt(
            &host,
            "t1",
            "w1",
            "alice",
            &dir.join("repl.snap"),
            Arc::new(Adapter::new("t1", dir.join("repl.hbhs"))),
        );
        set_persist_pause_hook(Some(Arc::new(|pt| {
            if pt == PersistPausePoint::AfterPrepareBeforeRename {
                std::process::abort();
            }
        })));
        let _ = rt.commit_and_publish(
            node("n2", &[("label", "new")]),
            "d2",
            "new",
            "v1",
            &[ProjectionKind::SearchIndex],
        );
        unreachable!();
    }
    if let Ok(dir_str) = std::env::var(ABORT_S3_ENV) {
        let dir = PathBuf::from(dir_str);
        let host = Host::new();
        host.set_access("t1", "w1", "alice", true).unwrap();
        let (mut rt, _) = open_rt(
            &host,
            "t1",
            "w1",
            "alice",
            &dir.join("s3.snap"),
            Arc::new(Adapter::new("t1", dir.join("s3.hbhs"))),
        );
        set_persist_pause_hook(Some(Arc::new(|pt| {
            if pt == PersistPausePoint::AfterRenameBeforeHostInstall {
                std::process::abort();
            }
        })));
        let _ = rt.commit_and_publish(
            node("n2", &[("label", "cand-s3")]),
            "d2",
            "cand-s3",
            "v1",
            &[ProjectionKind::SearchIndex],
        );
        unreachable!();
    }

    let exe = std::env::current_exe().unwrap();

    // S2a: Initial create abort after Prepared before rename -> MUST NOT fabricate empty workspace!
    {
        let dir = fresh_dir("s2_init");
        let snap = dir.join("init.snap");
        let out = Command::new(&exe)
            .args([
                "--exact",
                "s2_s3_genuine_child_aborts_at_prepare_and_post_rename_boundaries",
            ])
            .env(ABORT_S2_INIT_ENV, &dir)
            .output()
            .unwrap();
        assert!(!out.status.success());
        assert!(!snap.exists());
        assert!(recovery_record_path(&snap).unwrap().exists());

        let h = Host::new();
        h.set_access("t1", "w1", "alice", true).unwrap();
        let res = WorkspaceRuntime::open_or_init(
            h,
            "t1",
            "w1",
            "alice",
            &snap,
            vec![Arc::new(Adapter::new("t1", dir.join("init.hbhs")))],
            &BTreeSet::new(),
        );
        assert!(matches!(res, Err(KernelError::UncertainCommit(_))));
        assert!(recovery_record_path(&snap).unwrap().exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    // S2b: Replacement abort after Prepared before rename -> old snapshot is rejected as ambiguous!
    {
        let dir = fresh_dir("s2_repl");
        let snap = dir.join("repl.snap");
        let idx = dir.join("repl.hbhs");
        let h0 = Host::new();
        h0.set_access("t1", "w1", "alice", true).unwrap();
        let (mut rt0, _) = open_rt(
            &h0,
            "t1",
            "w1",
            "alice",
            &snap,
            Arc::new(Adapter::new("t1", idx.clone())),
        );
        rt0.commit_and_publish(
            node("n1", &[("label", "old")]),
            "d1",
            "old",
            "v1",
            &[ProjectionKind::SearchIndex],
        )
        .unwrap();
        drop(rt0);

        let out = Command::new(&exe)
            .args([
                "--exact",
                "s2_s3_genuine_child_aborts_at_prepare_and_post_rename_boundaries",
            ])
            .env(ABORT_S2_REPL_ENV, &dir)
            .output()
            .unwrap();
        assert!(!out.status.success());
        assert!(recovery_record_path(&snap).unwrap().exists());

        let h1 = Host::new();
        h1.set_access("t1", "w1", "alice", true).unwrap();
        let res = WorkspaceRuntime::open_or_init(
            h1,
            "t1",
            "w1",
            "alice",
            &snap,
            vec![Arc::new(Adapter::new("t1", idx))],
            &BTreeSet::new(),
        );
        assert!(matches!(res, Err(KernelError::Conflict)));
        assert!(recovery_record_path(&snap).unwrap().exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    // S3: Genuine abort AFTER snapshot rename, BEFORE host install -> fresh restart validates candidate & recovers once!
    {
        let dir = fresh_dir("s3_post_rename");
        let snap = dir.join("s3.snap");
        let idx = dir.join("s3.hbhs");
        let old_backup = dir.join("old.snap");
        let h0 = Host::new();
        h0.set_access("t1", "w1", "alice", true).unwrap();
        let (mut rt0, _) = open_rt(
            &h0,
            "t1",
            "w1",
            "alice",
            &snap,
            Arc::new(Adapter::new("t1", idx.clone())),
        );
        rt0.commit_and_publish(
            node("n1", &[("label", "old")]),
            "d1",
            "old",
            "v1",
            &[ProjectionKind::SearchIndex],
        )
        .unwrap();
        std::fs::copy(&snap, &old_backup).unwrap();
        drop(rt0);

        let out = Command::new(&exe)
            .args([
                "--exact",
                "s2_s3_genuine_child_aborts_at_prepare_and_post_rename_boundaries",
            ])
            .env(ABORT_S3_ENV, &dir)
            .output()
            .unwrap();
        assert!(!out.status.success());
        assert!(recovery_record_path(&snap).unwrap().exists());
        let cand_bytes = std::fs::read(&snap).unwrap();

        // Stale backup swapped in MUST be rejected!
        std::fs::copy(&old_backup, &snap).unwrap();
        let h_bad = Host::new();
        h_bad.set_access("t1", "w1", "alice", true).unwrap();
        assert!(matches!(
            WorkspaceRuntime::open_or_init(
                h_bad,
                "t1",
                "w1",
                "alice",
                &snap,
                vec![Arc::new(Adapter::new("t1", idx.clone()))],
                &BTreeSet::new()
            ),
            Err(KernelError::Conflict)
        ));

        // Actual renamed candidate recovers cleanly once, clears record; 2nd restart does 0 work!
        std::fs::write(&snap, &cand_bytes).unwrap();
        let h1 = Host::new();
        h1.set_access("t1", "w1", "alice", true).unwrap();
        let (rt1, rec1) = open_rt(
            &h1,
            "t1",
            "w1",
            "alice",
            &snap,
            Arc::new(Adapter::new("t1", idx.clone())),
        );
        assert_eq!(rec1, 1);
        assert!(!recovery_record_path(&snap).unwrap().exists());
        assert!(rt1
            .workspace()
            .read_view()
            .get_node("n2")
            .unwrap()
            .is_some());

        let h2 = Host::new();
        h2.set_access("t1", "w1", "alice", true).unwrap();
        let ad2 = Arc::new(Adapter::new("t1", idx));
        let (_rt2, rec2) = open_rt(&h2, "t1", "w1", "alice", &snap, ad2.clone());
        assert_eq!(rec2, 0);
        assert_eq!(ad2.apply_calls.load(Ordering::SeqCst), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// S7, S8, S9, S10: Cleanup failure keeps fence active, legacy ambiguous markers fail closed,
/// publish/delete restart idempotently, and healthy writes leave zero stranded metadata.
#[cfg(feature = "failpoints")]
#[test]
fn s7_s8_s9_s10_cleanup_legacy_idempotency_and_healthy_lifecycle() {
    use hbllm_hcir_kernel::store::{arm_persist_failpoint, recovery_record_path, PersistFailpoint};

    // --- S7: Remove and dir-sync failures during restore keep fence active; retry succeeds cleanly ---
    for fp in [
        PersistFailpoint::RecoveryRemoveFail,
        PersistFailpoint::RecoveryRemoveDirSyncFail,
    ] {
        let dir = fresh_dir(&format!("s7_{fp:?}"));
        let snap = dir.join("ws.snap");
        let idx = dir.join("ws.hbhs");
        let host = Host::new();
        host.set_access("t1", "w1", "alice", true).unwrap();
        let (mut rt, _) = open_rt(
            &host,
            "t1",
            "w1",
            "alice",
            &snap,
            Arc::new(Adapter::new("t1", idx)),
        );
        rt.commit_and_publish(
            node("n1", &[("label", "base")]),
            "d1",
            "base",
            "v1",
            &[ProjectionKind::SearchIndex],
        )
        .unwrap();
        let rev_before = rt.tx_revision().unwrap();
        arm_persist_failpoint(Some(PersistFailpoint::AfterRenameBeforeDirSync));
        assert!(matches!(
            rt.commit_and_publish(
                node("n2", &[("label", "cand")]),
                "d2",
                "cand",
                "v1",
                &[ProjectionKind::SearchIndex]
            ),
            Err(KernelError::UncertainCommit(_))
        ));
        let ws = rt.workspace();
        arm_persist_failpoint(Some(fp));
        assert!(DurableWorkspaceStore::restore_owned(
            &snap,
            &host,
            ws,
            Some(rev_before),
            &BTreeSet::new()
        )
        .is_err());
        arm_persist_failpoint(None);
        // Live fence MUST still be active after cleanup failure!
        assert!(matches!(
            ws.read_view().node_count(),
            Err(KernelError::UncertainCommit(_))
        ));

        // Retry succeeds cleanly and clears recovery record!
        DurableWorkspaceStore::restore_owned(&snap, &host, ws, Some(rev_before), &BTreeSet::new())
            .unwrap();
        assert!(ws.read_view().get_node("n2").unwrap().is_some());
        assert!(!recovery_record_path(&snap).unwrap().exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    // --- S8: Ambiguous Session 22 legacy `.fence` marker with two sibling stems fails closed ---
    {
        let dir = fresh_dir("s8_legacy");
        let snap1 = dir.join("ws.snap");
        let snap2 = dir.join("ws.json");
        let legacy_fence = dir.join("ws.fence");
        let idx = dir.join("ws.hbhs");
        let host = Host::new();
        host.set_access("t1", "w1", "alice", true).unwrap();
        let (mut rt, _) = open_rt(
            &host,
            "t1",
            "w1",
            "alice",
            &snap1,
            Arc::new(Adapter::new("t1", idx.clone())),
        );
        rt.commit_and_publish(
            node("n1", &[("label", "ok")]),
            "d1",
            "ok",
            "v1",
            &[ProjectionKind::SearchIndex],
        )
        .unwrap();
        std::fs::copy(&snap1, &snap2).unwrap();
        let fence_bytes = br#"{"partition":{"tenant_id":"t1","workspace_id":"w1","principal_id":"alice"},"last_verified_digest":null,"candidate_revision":1,"candidate_digest":"abc","base_revision":0}"#;
        std::fs::write(&legacy_fence, fence_bytes).unwrap();

        let h2 = Host::new();
        h2.set_access("t1", "w1", "alice", true).unwrap();
        let res = WorkspaceRuntime::open_or_init(
            h2,
            "t1",
            "w1",
            "alice",
            &snap1,
            vec![Arc::new(Adapter::new("t1", idx))],
            &BTreeSet::new(),
        );
        assert!(matches!(res, Err(KernelError::Conflict)));
        // Ambiguous legacy marker MUST be preserved verbatim!
        assert_eq!(std::fs::read(&legacy_fence).unwrap(), fence_bytes);
        // Invalid path inside `.hcir_meta` rejected cleanly!
        let bad_meta = dir.join(".hcir_meta").join("sneaky.snap");
        assert!(matches!(
            recovery_record_path(&bad_meta),
            Err(KernelError::Conflict)
        ));
        let _ = std::fs::remove_dir_all(&dir);
    }

    // --- S9 & S10: Healthy create/update/delete/direct save leave zero stranded metadata; 2nd restart = 0 work ---
    {
        let dir = fresh_dir("s9_s10");
        let snap = dir.join("ws.snap");
        let idx = dir.join("ws.hbhs");
        let host = Host::new();
        host.set_access("t1", "w1", "alice", true).unwrap();
        let ad = Arc::new(Adapter::new("t1", idx.clone()));
        let (mut rt, _) = open_rt(&host, "t1", "w1", "alice", &snap, ad);
        rt.commit_and_publish(
            node("n1", &[("label", "keep")]),
            "ctrl",
            "keep",
            "v1",
            &[ProjectionKind::SearchIndex],
        )
        .unwrap();
        rt.commit_and_publish(
            node("n2", &[("label", "del")]),
            "doc1",
            "del",
            "v1",
            &[ProjectionKind::SearchIndex],
        )
        .unwrap();
        rt.tombstone_and_publish("doc1").unwrap();
        assert!(!recovery_record_path(&snap).unwrap().exists());
        assert!(host.recovery_context(rt.workspace()).unwrap().is_none());

        // Direct save leaves zero stranded metadata and survives restart!
        let d = DurableWorkspaceStore::peek_disk_digest(&snap).unwrap();
        rt.workspace()
            .commit_port()
            .upsert_node(node("n_dir", &[("label", "direct")]))
            .unwrap();
        DurableWorkspaceStore::save_owned(&snap, &host, rt.workspace(), Some(&d)).unwrap();
        assert!(!recovery_record_path(&snap).unwrap().exists());

        for _ in 0..2 {
            let hr = Host::new();
            hr.set_access("t1", "w1", "alice", true).unwrap();
            let adr = Arc::new(Adapter::new("t1", idx.clone()));
            let (rtr, rec) = open_rt(&hr, "t1", "w1", "alice", &snap, adr.clone());
            assert_eq!(rec, 0);
            assert_eq!(adr.apply_calls.load(Ordering::SeqCst), 0);
            assert_eq!(adr.remove_calls.load(Ordering::SeqCst), 0);
            assert!(rtr
                .workspace()
                .read_view()
                .get_node("n_dir")
                .unwrap()
                .is_some());
            assert!(rtr
                .workspace()
                .read_view()
                .get_node("n2")
                .unwrap()
                .is_none());
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
