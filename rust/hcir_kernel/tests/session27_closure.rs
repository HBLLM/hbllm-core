#![cfg(feature = "failpoints")]

//! Session 27 Phase B M1 closure regressions (`R27-01`..`R27-03`):
//! - `R27-01`: Unbound/old recovery capability cannot authorize a future recovery transaction.
//! - `R27-02`: Same workspace partition, wrong recovery storage path cannot clear fence.
//! - `R27-03`: Genuine `SIGABRT` child termination during previous-state abortion
//!   before metadata removal, followed by fresh-process recovery and clean restart.

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use hbllm_hcir_graph::FastNode;
use hbllm_hcir_kernel::store::{
    arm_persist_failpoint, recovery_record_path, set_persist_pause_hook, PersistFailpoint,
    PersistPausePoint,
};
use hbllm_hcir_kernel::{
    AbsenceVerifier, DerivedWorkTicket, DurableDeletionReceipt, DurableIndexReceipt,
    DurableWorkspaceStore, Host, KernelError, PreparedRecoveryChoice, ProjectionKind,
    ProjectionTransformer, RecoveryOp, WorkspaceRuntime,
};
use hbllm_semantic_search::NativeHybridSpanIndex;

struct Verifier {
    tenant_id: String,
    index_path: PathBuf,
}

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

struct Adapter {
    tenant_id: String,
    index_path: PathBuf,
    apply_calls: AtomicUsize,
}

impl Adapter {
    fn new(tenant_id: &str, index_path: PathBuf) -> Self {
        Self {
            tenant_id: tenant_id.to_string(),
            index_path,
            apply_calls: AtomicUsize::new(0),
        }
    }
}

impl ProjectionTransformer for Adapter {
    fn adapter_id(&self) -> &'static str {
        "s27-search/1.0"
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

fn fresh_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("hbllm_s27_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn open_rt(host: &Host, snap: &Path, idx: &Path) -> (WorkspaceRuntime, usize) {
    WorkspaceRuntime::open_or_init(
        host.clone(),
        "t1",
        "w1",
        "alice",
        snap,
        vec![Arc::new(Adapter::new("t1", idx.to_path_buf())) as Arc<dyn ProjectionTransformer>],
        &BTreeSet::new(),
    )
    .unwrap()
}

fn write_synced_marker(path: &Path, content: &str) {
    use std::io::Write;
    let mut f = std::fs::File::create(path).unwrap();
    f.write_all(content.as_bytes()).unwrap();
    f.sync_all().unwrap();
}

/// R27-01: Unbound destructive capability issuance MUST be denied, and an unused
/// capability bound to operation A MUST NOT authorize operation B at the same path.
#[test]
fn r27_01_unbound_and_cross_operation_capability_reuse_denied() {
    let dir = fresh_dir("r27_01");
    let snap = dir.join("ws.snap");
    let idx = dir.join("ws.hbhs");
    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    host.set_recovery_admin("t1", "w1", "alice", true).unwrap();
    let (mut rt, _) = open_rt(&host, &snap, &idx);
    let ws = host.open("t1", "w1", "alice").unwrap();

    // Unbound destructive capability issuance MUST be denied immediately!
    for op in [
        RecoveryOp::CommitStaged,
        RecoveryOp::AbortPrevious,
        RecoveryOp::ReconcileAuthoritative,
    ] {
        assert_eq!(
            host.issue_recovery_capability(&ws, op, &snap, None).err(),
            Some(KernelError::Denied)
        );
    }

    // Operation A: fail during initial-create prepare, issue unused cap_a bound to op_a.
    arm_persist_failpoint(Some(PersistFailpoint::RecoveryPrepareDirSync));
    assert!(matches!(
        rt.set_optional_extension_and_persist("k1", "v1"),
        Err(KernelError::UncertainCommit(_))
    ));
    let op_a = DurableWorkspaceStore::peek_recovery_operation_id(&snap, &host, &ws)
        .unwrap()
        .unwrap();
    let cap_a = host
        .issue_recovery_capability(&ws, RecoveryOp::AbortPrevious, &snap, Some(&op_a))
        .unwrap();

    // Resolve operation A using the convenience wrapper (leaving cap_a unused!).
    arm_persist_failpoint(None);
    DurableWorkspaceStore::recover_abandoned_prepared(
        &snap,
        &host,
        &ws,
        PreparedRecoveryChoice::AbortToPreviousState,
        None,
        &BTreeSet::new(),
    )
    .unwrap();

    // Operation B: create a brand-new abandoned preparation at the SAME path!
    let (mut rt_b, _) = open_rt(&host, &snap, &idx);
    arm_persist_failpoint(Some(PersistFailpoint::RecoveryPrepareDirSync));
    assert!(matches!(
        rt_b.set_optional_extension_and_persist("k2", "v2"),
        Err(KernelError::UncertainCommit(_))
    ));
    arm_persist_failpoint(None);
    let op_b = DurableWorkspaceStore::peek_recovery_operation_id(&snap, &host, &ws)
        .unwrap()
        .unwrap();
    assert_ne!(op_a, op_b);
    let rec_path = recovery_record_path(&snap).unwrap();
    let rec_b_before = std::fs::read(&rec_path).unwrap();

    // Attempting operation B with unused cap_a MUST return Denied and leave evidence untouched!
    assert_eq!(
        DurableWorkspaceStore::recover_abandoned_prepared_authorized(
            &cap_a,
            &snap,
            &host,
            &ws,
            PreparedRecoveryChoice::AbortToPreviousState,
            None,
            &BTreeSet::new(),
        )
        .err(),
        Some(KernelError::Denied)
    );
    assert_eq!(std::fs::read(&rec_path).unwrap(), rec_b_before);
    assert!(matches!(
        ws.read_view().node_count(),
        Err(KernelError::UncertainCommit(_))
    ));
    let _ = std::fs::remove_dir_all(&dir);
}

/// R27-02: Two independent snapshot paths belonging to the SAME workspace partition;
/// aborting initial-create using evidence from `b.snap` MUST NOT clear `a.snap`'s fence.
#[test]
fn r27_02_same_partition_wrong_storage_identity_cannot_clear_fence() {
    let dir = fresh_dir("r27_02");
    let snap_a = dir.join("a.snap");
    let snap_b = dir.join("b.snap");
    let idx = dir.join("ws.hbhs");

    // Fence host on `a.snap` initial creation.
    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    host.set_recovery_admin("t1", "w1", "alice", true).unwrap();
    let (mut rt_a, _) = open_rt(&host, &snap_a, &idx);
    let ws = host.open("t1", "w1", "alice").unwrap();
    arm_persist_failpoint(Some(PersistFailpoint::RecoveryPrepareDirSync));
    assert!(matches!(
        rt_a.set_optional_extension_and_persist("ka", "va"),
        Err(KernelError::UncertainCommit(_))
    ));

    // Create an independent initial-create prepared record at `b.snap` on a separate Host.
    let h_b = Host::new();
    h_b.set_access("t1", "w1", "alice", true).unwrap();
    let (mut rt_b, _) = open_rt(&h_b, &snap_b, &idx);
    arm_persist_failpoint(Some(PersistFailpoint::RecoveryPrepareDirSync));
    assert!(matches!(
        rt_b.set_optional_extension_and_persist("kb", "vb"),
        Err(KernelError::UncertainCommit(_))
    ));
    arm_persist_failpoint(None);

    let op_b = DurableWorkspaceStore::peek_recovery_operation_id(&snap_b, &host, &ws)
        .unwrap()
        .unwrap();
    let cap_b = host
        .issue_recovery_capability(&ws, RecoveryOp::AbortPrevious, &snap_b, Some(&op_b))
        .unwrap();
    let rec_b_path = recovery_record_path(&snap_b).unwrap();
    let rec_b_bytes = std::fs::read(&rec_b_path).unwrap();

    // Trying to abort `b.snap` against `host` (fenced on `a.snap`!) MUST fail with Conflict!
    assert_eq!(
        DurableWorkspaceStore::recover_abandoned_prepared_authorized(
            &cap_b,
            &snap_b,
            &host,
            &ws,
            PreparedRecoveryChoice::AbortToPreviousState,
            None,
            &BTreeSet::new(),
        )
        .err(),
        Some(KernelError::Conflict)
    );
    assert_eq!(std::fs::read(&rec_b_path).unwrap(), rec_b_bytes);
    assert!(matches!(
        ws.read_view().node_count(),
        Err(KernelError::UncertainCommit(_))
    ));
    let _ = std::fs::remove_dir_all(&dir);
}

/// R27-03: Genuine Unix `SIGABRT` child termination during previous-state abortion
/// after durable `Completed("aborted_to_previous_state")` write before metadata removal,
/// followed by fresh-process recovery, clean second restart, and successful write.
#[test]
fn r27_03_previous_state_abort_genuine_sigabrt_and_recovery() {
    const CRASH_ENV: &str = "HBLLM_S27_PREV_ABORT_CRASH";
    if let Ok(dir_s) = std::env::var(CRASH_ENV) {
        let dir = PathBuf::from(dir_s);
        let snap = dir.join("ws.snap");
        let prev_digest = std::fs::read_to_string(dir.join("prev.digest")).unwrap();
        let h = Host::new();
        h.set_access("t1", "w1", "alice", true).unwrap();
        h.set_recovery_admin("t1", "w1", "alice", true).unwrap();
        let ws = h.open("t1", "w1", "alice").unwrap();
        let m = dir.join("marker.txt");
        set_persist_pause_hook(Some(Arc::new(move |pt| {
            if pt == PersistPausePoint::AfterAbortCompletedBeforeRemove {
                write_synced_marker(&m, "MARKER:ABORT_PREV_COMPLETED");
                std::process::abort();
            }
        })));
        let _ = DurableWorkspaceStore::recover_abandoned_prepared(
            &snap,
            &h,
            &ws,
            PreparedRecoveryChoice::AbortToPreviousState,
            Some(prev_digest.trim()),
            &BTreeSet::new(),
        );
        unreachable!();
    }

    let dir = fresh_dir("r27_03");
    let snap = dir.join("ws.snap");
    let idx = dir.join("ws.hbhs");
    let h0 = Host::new();
    h0.set_access("t1", "w1", "alice", true).unwrap();
    h0.set_recovery_admin("t1", "w1", "alice", true).unwrap();
    let (mut rt0, _) = open_rt(&h0, &snap, &idx);
    rt0.commit_and_publish(
        node("n1", "keep-prev"),
        "d1",
        "keep-prev",
        "v1",
        &[ProjectionKind::SearchIndex],
    )
    .unwrap();
    let prev_digest = DurableWorkspaceStore::peek_disk_digest(&snap).unwrap();
    write_synced_marker(&dir.join("prev.digest"), &prev_digest);

    arm_persist_failpoint(Some(PersistFailpoint::RecoveryPrepareDirSync));
    assert!(matches!(
        rt0.commit_and_publish(
            node("n2", "abort-me"),
            "d2",
            "abort-me",
            "v1",
            &[ProjectionKind::SearchIndex],
        ),
        Err(KernelError::UncertainCommit(_))
    ));
    drop(rt0);

    let exe = std::env::current_exe().unwrap();
    let out = Command::new(&exe)
        .args([
            "--exact",
            "r27_03_previous_state_abort_genuine_sigabrt_and_recovery",
        ])
        .env(CRASH_ENV, &dir)
        .output()
        .unwrap();
    assert!(!out.status.success());
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        assert_eq!(out.status.signal(), Some(6));
    }
    assert_eq!(
        std::fs::read_to_string(dir.join("marker.txt")).unwrap(),
        "MARKER:ABORT_PREV_COMPLETED"
    );

    // Durable record must explicitly encode `completed_outcome == "aborted_to_previous_state"`.
    let rec_path = recovery_record_path(&snap).unwrap();
    let rec_val: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&rec_path).unwrap()).unwrap();
    assert_eq!(rec_val["phase"], "completed");
    assert_eq!(rec_val["completed_outcome"], "aborted_to_previous_state");

    // Fresh process completes recovery idempotently!
    let h1 = Host::new();
    h1.set_access("t1", "w1", "alice", true).unwrap();
    h1.set_recovery_admin("t1", "w1", "alice", true).unwrap();
    let ws1 = h1.open("t1", "w1", "alice").unwrap();
    let (_, d1, _, receipt) = {
        let op_id = DurableWorkspaceStore::peek_recovery_operation_id(&snap, &h1, &ws1)
            .unwrap()
            .unwrap();
        let cap = h1
            .issue_recovery_capability(&ws1, RecoveryOp::AbortPrevious, &snap, Some(&op_id))
            .unwrap();
        DurableWorkspaceStore::recover_abandoned_prepared_authorized(
            &cap,
            &snap,
            &h1,
            &ws1,
            PreparedRecoveryChoice::AbortToPreviousState,
            Some(&prev_digest),
            &BTreeSet::new(),
        )
        .unwrap()
    };
    assert_eq!(d1.as_deref(), Some(prev_digest.as_str()));
    assert_eq!(receipt.outcome, "aborted_to_previous_state");
    assert!(!rec_path.exists());
    assert!(ws1.read_view().get_node("n1").unwrap().is_some());

    // Clean second restart does zero work, and a subsequent write succeeds!
    let h2 = Host::new();
    h2.set_access("t1", "w1", "alice", true).unwrap();
    let (mut rt2, rec) = open_rt(&h2, &snap, &idx);
    assert_eq!(rec, 0);
    rt2.commit_and_publish(
        node("n3", "post-crash"),
        "d3",
        "post-crash",
        "v1",
        &[ProjectionKind::SearchIndex],
    )
    .unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}
