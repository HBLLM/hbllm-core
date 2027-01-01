#![cfg(feature = "failpoints")]

//! Session 26 M1 recovery abortion atomicity, monotonic administrative capability
//! lifecycle, and genuine OS-lock contention proof (`R26-01`..`R26-12`).

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, Instant};

use hbllm_hcir_graph::FastNode;
use hbllm_hcir_kernel::store::{
    arm_persist_failpoint, recovery_record_path, set_os_lock_contention_hook,
    set_persist_pause_hook, PersistFailpoint, PersistPausePoint,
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

    fn query_hits(&self, term: &str) -> usize {
        if !self.index_path.exists() {
            return 0;
        }
        let idx =
            NativeHybridSpanIndex::load_from_snapshot(self.index_path.to_str().unwrap()).unwrap();
        idx.query(&self.tenant_id, term, 50, None, None, None).len()
    }
}

impl ProjectionTransformer for Adapter {
    fn adapter_id(&self) -> &'static str {
        "s26-search/1.0"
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

fn fresh_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("hbllm_s26_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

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

fn write_synced_marker(path: &Path, content: &str) {
    use std::io::Write;
    let mut f = std::fs::File::create(path).unwrap();
    f.write_all(content.as_bytes()).unwrap();
    f.sync_all().unwrap();
}

fn wait_for_file(path: &Path, timeout: Duration) {
    let deadline = Instant::now() + timeout;
    while !path.exists() {
        assert!(Instant::now() < deadline, "timed out waiting for {path:?}");
        thread::sleep(Duration::from_millis(5));
    }
}

/// R26-01, R26-02, R26-03: Initial-create abortion keeps fence on metadata failure,
/// records unambiguous `aborted_initial_create` outcome, and recovers from SIGABRT crash.
#[test]
fn r26_01_02_03_atomic_initial_create_abortion() {
    const ABORT_INIT_ABORT_ENV: &str = "HBLLM_S26_ABORT_INIT_ABORT";
    if let Ok(dir_s) = std::env::var(ABORT_INIT_ABORT_ENV) {
        let dir = PathBuf::from(dir_s);
        let snap = dir.join("init.snap");
        let h = Host::new();
        h.set_access("t1", "w1", "alice", true).unwrap();
        h.set_recovery_admin("t1", "w1", "alice", true).unwrap();
        let ws = h.open("t1", "w1", "alice").unwrap();
        let m = dir.join("marker.txt");
        set_persist_pause_hook(Some(Arc::new(move |pt| {
            if pt == PersistPausePoint::AfterAbortCompletedBeforeRemove {
                write_synced_marker(&m, "MARKER:ABORT_INIT_COMPLETED");
                std::process::abort();
            }
        })));
        let _ = DurableWorkspaceStore::recover_abandoned_prepared(
            &snap,
            &h,
            &ws,
            PreparedRecoveryChoice::AbortToPreviousState,
            None,
            &BTreeSet::new(),
        );
        unreachable!();
    }

    let dir = fresh_dir("r26_01_03");
    let snap = dir.join("init.snap");
    let idx = dir.join("init.hbhs");
    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    host.set_recovery_admin("t1", "w1", "alice", true).unwrap();
    let (mut rt, _) = open_rt(
        &host,
        "t1",
        "w1",
        "alice",
        &snap,
        Arc::new(Adapter::new("t1", idx.clone())),
    );
    arm_persist_failpoint(Some(PersistFailpoint::RecoveryPrepareDirSync));
    assert!(matches!(
        rt.set_optional_extension_and_persist("k", "v"),
        Err(KernelError::UncertainCommit(_))
    ));
    let ws = rt.workspace();
    let peer = host.open("t1", "w1", "alice").unwrap();
    let rec_path = recovery_record_path(&snap).unwrap();
    let rec_bytes = std::fs::read(&rec_path).unwrap();

    // R26-02: Failure during metadata removal MUST preserve fence & NOT consume capability!
    let op_id = DurableWorkspaceStore::peek_recovery_operation_id(&snap, &host, ws)
        .unwrap()
        .unwrap();
    let cap = host
        .issue_recovery_capability(ws, RecoveryOp::AbortPrevious, &snap, Some(&op_id))
        .unwrap();
    arm_persist_failpoint(Some(PersistFailpoint::RecoveryRemoveFail));
    assert!(matches!(
        DurableWorkspaceStore::recover_abandoned_prepared_authorized(
            &cap,
            &snap,
            &host,
            ws,
            PreparedRecoveryChoice::AbortToPreviousState,
            None,
            &BTreeSet::new(),
        ),
        Err(KernelError::UncertainCommit(_))
    ));
    arm_persist_failpoint(None);
    // Fence MUST still be active on BOTH retained peer and original handle!
    assert!(matches!(
        peer.read_view().node_count(),
        Err(KernelError::UncertainCommit(_))
    ));
    assert!(rec_path.exists());
    // Completed outcome must explicitly say "aborted_initial_create".
    let rec_after_fail: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&rec_path).unwrap()).unwrap();
    assert_eq!(
        rec_after_fail["completed_outcome"].as_str(),
        Some("aborted_initial_create")
    );
    // Attempting CommitStagedCandidate against an aborted record MUST fail with Conflict!
    assert!(matches!(
        DurableWorkspaceStore::recover_abandoned_prepared(
            &snap,
            &host,
            ws,
            PreparedRecoveryChoice::CommitStagedCandidate,
            None,
            &BTreeSet::new(),
        ),
        Err(KernelError::Conflict)
    ));

    // R26-03: Genuine SIGABRT crash after Completed("aborted_initial_create") before unlink.
    let _ = rec_bytes;
    let exe = std::env::current_exe().unwrap();
    let out = Command::new(&exe)
        .args(["--exact", "r26_01_02_03_atomic_initial_create_abortion"])
        .env(ABORT_INIT_ABORT_ENV, &dir)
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
        "MARKER:ABORT_INIT_COMPLETED"
    );

    // Retry with the unconsumed `cap` succeeds cleanly, clears fence & record!
    let (_h, _d, rev, receipt) = DurableWorkspaceStore::recover_abandoned_prepared_authorized(
        &cap,
        &snap,
        &host,
        ws,
        PreparedRecoveryChoice::AbortToPreviousState,
        None,
        &BTreeSet::new(),
    )
    .unwrap();
    assert_eq!(rev, 0);
    assert_eq!(receipt.outcome, "aborted_initial_create");
    assert!(!rec_path.exists());
    assert_eq!(peer.read_view().node_count().unwrap(), 0);

    // Subsequent legitimate workspace creation succeeds cleanly!
    let h_next = Host::new();
    h_next.set_access("t1", "w1", "alice", true).unwrap();
    let (mut rt_next, rec) = open_rt(
        &h_next,
        "t1",
        "w1",
        "alice",
        &snap,
        Arc::new(Adapter::new("t1", idx)),
    );
    assert_eq!(rec, 0);
    rt_next
        .commit_and_publish(
            node("n_ok", &[("label", "post-abort")]),
            "d1",
            "post-abort",
            "v1",
            &[ProjectionKind::SearchIndex],
        )
        .unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

/// R26-04, R26-05, R26-06, R26-07: Previous-state abortion prevalidation rejects
/// populated secondary host without deleting evidence; retry & two clean restarts succeed.
#[test]
fn r26_04_05_06_07_previous_state_abortion_and_retry() {
    let dir = fresh_dir("r26_04_07");
    let snap = dir.join("ws.snap");
    let idx = dir.join("ws.hbhs");
    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    host.set_recovery_admin("t1", "w1", "alice", true).unwrap();
    let (mut rt, _) = open_rt(
        &host,
        "t1",
        "w1",
        "alice",
        &snap,
        Arc::new(Adapter::new("t1", idx.clone())),
    );
    rt.commit_and_publish(
        node("n1", &[("label", "keep-prev")]),
        "d1",
        "keep-prev",
        "v1",
        &[ProjectionKind::SearchIndex],
    )
    .unwrap();
    let prev_digest = DurableWorkspaceStore::peek_disk_digest(&snap).unwrap();

    arm_persist_failpoint(Some(PersistFailpoint::RecoveryPrepareDirSync));
    assert!(matches!(
        rt.commit_and_publish(
            node("n2", &[("label", "abort-v2")]),
            "d2",
            "abort-v2",
            "v1",
            &[ProjectionKind::SearchIndex],
        ),
        Err(KernelError::UncertainCommit(_))
    ));
    let rec_path = recovery_record_path(&snap).unwrap();
    let rec_bytes = std::fs::read(&rec_path).unwrap();

    // R26-05: Populated secondary Host WITHOUT recovery context MUST be rejected
    // BEFORE removing recovery evidence!
    let h_sec = Host::new();
    h_sec.set_access("t1", "w1", "alice", true).unwrap();
    h_sec.set_recovery_admin("t1", "w1", "alice", true).unwrap();
    let ws_sec = h_sec.open("t1", "w1", "alice").unwrap();
    ws_sec
        .commit_port()
        .upsert_node(node("indep", &[("label", "accepted-on-sec")]))
        .unwrap();
    assert_eq!(
        DurableWorkspaceStore::recover_abandoned_prepared(
            &snap,
            &h_sec,
            &ws_sec,
            PreparedRecoveryChoice::AbortToPreviousState,
            Some(&prev_digest),
            &BTreeSet::new(),
        ),
        Err(KernelError::Conflict)
    );
    assert!(ws_sec.read_view().get_node("indep").unwrap().is_some());
    assert_eq!(std::fs::read(&rec_path).unwrap(), rec_bytes);

    // R26-07: Fail remove during same-host previous abort -> fence stays active; retry succeeds!
    let ws = rt.workspace();
    let op_id = DurableWorkspaceStore::peek_recovery_operation_id(&snap, &host, ws)
        .unwrap()
        .unwrap();
    let cap = host
        .issue_recovery_capability(ws, RecoveryOp::AbortPrevious, &snap, Some(&op_id))
        .unwrap();
    arm_persist_failpoint(Some(PersistFailpoint::RecoveryRemoveDirSyncFail));
    assert!(matches!(
        DurableWorkspaceStore::recover_abandoned_prepared_authorized(
            &cap,
            &snap,
            &host,
            ws,
            PreparedRecoveryChoice::AbortToPreviousState,
            Some(&prev_digest),
            &BTreeSet::new(),
        ),
        Err(KernelError::UncertainCommit(_))
    ));
    arm_persist_failpoint(None);
    assert!(matches!(
        ws.read_view().node_count(),
        Err(KernelError::UncertainCommit(_))
    ));

    // Retry with same unconsumed capability succeeds cleanly!
    let (_h, d_after, _r, receipt) = DurableWorkspaceStore::recover_abandoned_prepared_authorized(
        &cap,
        &snap,
        &host,
        ws,
        PreparedRecoveryChoice::AbortToPreviousState,
        Some(&prev_digest),
        &BTreeSet::new(),
    )
    .unwrap();
    assert_eq!(d_after.as_deref(), Some(prev_digest.as_str()));
    assert_eq!(receipt.outcome, "aborted_to_previous_state");
    assert!(ws.read_view().get_node("n1").unwrap().is_some());
    assert!(!rec_path.exists());

    // Two subsequent clean restarts do zero work.
    for _ in 0..2 {
        let hr = Host::new();
        hr.set_access("t1", "w1", "alice", true).unwrap();
        let ad = Arc::new(Adapter::new("t1", idx.clone()));
        let (_, rec) = open_rt(&hr, "t1", "w1", "alice", &snap, ad.clone());
        assert_eq!(rec, 0);
        assert_eq!(ad.apply_calls.load(Ordering::SeqCst), 0);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// R26-08, R26-09, R26-10: Monotonic `admin_epoch` invalidates old capabilities across
/// revoke+regrant, exact `operation_id` binding, and concurrent single-use consumption.
#[test]
fn r26_08_09_10_admin_epoch_and_concurrent_capability_use() {
    let dir = fresh_dir("r26_08_10");
    let snap = dir.join("ws.snap");
    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    host.set_recovery_admin("t1", "w1", "alice", true).unwrap();
    let ws = host.open("t1", "w1", "alice").unwrap();
    let ep1 = host.recovery_admin_epoch(&ws).unwrap().unwrap();
    let old_cap = host
        .issue_recovery_capability(&ws, RecoveryOp::CleanupStaging, &snap, None)
        .unwrap();
    assert_eq!(old_cap.admin_epoch(), ep1);

    // R26-08: Revoke AND regrant admin -> admin_epoch advances; old_cap permanently DENIED!
    host.set_recovery_admin("t1", "w1", "alice", false).unwrap();
    assert_eq!(host.recovery_admin_epoch(&ws).unwrap(), None);
    host.set_recovery_admin("t1", "w1", "alice", true).unwrap();
    let ep3 = host.recovery_admin_epoch(&ws).unwrap().unwrap();
    assert!(ep3 > ep1);
    assert!(matches!(
        DurableWorkspaceStore::cleanup_abandoned_staging_authorized(&old_cap, &snap, &host, &ws),
        Err(KernelError::Denied)
    ));

    // Fresh capability issued at ep3 succeeds!
    ws.commit_port()
        .upsert_node(node("n1", &[("label", "ok")]))
        .unwrap();
    DurableWorkspaceStore::save_owned(&snap, &host, &ws, None).unwrap();
    let fresh_cap = Arc::new(
        host.issue_recovery_capability(&ws, RecoveryOp::CleanupStaging, &snap, None)
            .unwrap(),
    );
    assert_eq!(fresh_cap.admin_epoch(), ep3);

    // R26-10: Two threads racing to consume the SAME single-use capability -> exactly 1 Ok, 1 Denied!
    let barrier = Arc::new(Barrier::new(2));
    let mut handles = Vec::new();
    for _ in 0..2 {
        let b = Arc::clone(&barrier);
        let c = Arc::clone(&fresh_cap);
        let h = host.clone();
        let p = snap.clone();
        handles.push(thread::spawn(move || {
            let w = h.open("t1", "w1", "alice").unwrap();
            b.wait();
            DurableWorkspaceStore::cleanup_abandoned_staging_authorized(&c, &p, &h, &w).is_ok()
        }));
    }
    let ok_count: usize = handles
        .into_iter()
        .map(|jh| usize::from(jh.join().unwrap()))
        .sum();
    assert_eq!(
        ok_count, 1,
        "single-use capability must succeed exactly once"
    );

    // R26-09: Capability bound to op-A cannot authorize cleanup for op-B!
    let wrong_op_cap = host
        .issue_recovery_capability(&ws, RecoveryOp::CleanupStaging, &snap, Some("op-A"))
        .unwrap();
    assert_eq!(
        DurableWorkspaceStore::cleanup_abandoned_staging_authorized(
            &wrong_op_cap,
            &snap,
            &host,
            &ws
        )
        .err(),
        Some(KernelError::Denied)
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// R26-11 & R26-12: Genuine OS-lock contention (`TryLockError::WouldBlock` hook!)
/// proven deterministically across two separate OS processes, plus two clean restarts.
#[test]
fn r26_11_12_genuine_os_lock_contention_and_clean_lifecycle() {
    const P1_ENV: &str = "HBLLM_S26_LOCK_P1";
    const P2_ENV: &str = "HBLLM_S26_LOCK_P2";

    if let Ok(dir_s) = std::env::var(P1_ENV) {
        let dir = PathBuf::from(dir_s);
        let h = Host::new();
        h.set_access("t1", "w1", "alice", true).unwrap();
        let dm = dir.clone();
        set_persist_pause_hook(Some(Arc::new(move |pt| {
            if pt == PersistPausePoint::AfterRecoveryCompletedBeforeRemove {
                write_synced_marker(&dm.join("p1_inside.marker"), "INSIDE");
                wait_for_file(&dm.join("p1_release.marker"), Duration::from_secs(60));
            }
        })));
        let (_rt, rec) = open_rt(
            &h,
            "t1",
            "w1",
            "alice",
            &dir.join("ws.snap"),
            Arc::new(Adapter::new("t1", dir.join("ws.hbhs"))),
        );
        write_synced_marker(&dir.join("p1_rec.txt"), &rec.to_string());
        return;
    }
    if let Ok(dir_s) = std::env::var(P2_ENV) {
        let dir = PathBuf::from(dir_s);
        let dm = dir.clone();
        set_os_lock_contention_hook(Some(Arc::new(move |_lock_path| {
            write_synced_marker(&dm.join("p2_would_block.marker"), "WOULD_BLOCK");
        })));
        let h = Host::new();
        h.set_access("t1", "w1", "alice", true).unwrap();
        let (_rt, rec) = open_rt(
            &h,
            "t1",
            "w1",
            "alice",
            &dir.join("ws.snap"),
            Arc::new(Adapter::new("t1", dir.join("ws.hbhs"))),
        );
        set_os_lock_contention_hook(None);
        write_synced_marker(&dir.join("p2_rec.txt"), &rec.to_string());
        return;
    }

    let dir = fresh_dir("r26_11_12");
    let snap = dir.join("ws.snap");
    let idx = dir.join("ws.hbhs");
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
        node("n1", &[("label", "control")]),
        "ctrl",
        "control",
        "v1",
        &[ProjectionKind::SearchIndex],
    )
    .unwrap();
    arm_persist_failpoint(Some(PersistFailpoint::AfterRenameBeforeDirSync));
    assert!(matches!(
        rt0.commit_and_publish(
            node("n2", &[("label", "lock-proof")]),
            "d2",
            "lock-proof",
            "v1",
            &[ProjectionKind::SearchIndex],
        ),
        Err(KernelError::UncertainCommit(_))
    ));
    drop(rt0);

    let exe = std::env::current_exe().unwrap();
    let p1 = Command::new(&exe)
        .args([
            "--exact",
            "r26_11_12_genuine_os_lock_contention_and_clean_lifecycle",
        ])
        .env(P1_ENV, &dir)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    wait_for_file(&dir.join("p1_inside.marker"), Duration::from_secs(60));

    let mut p2 = Command::new(&exe)
        .args([
            "--exact",
            "r26_11_12_genuine_os_lock_contention_and_clean_lifecycle",
        ])
        .env(P2_ENV, &dir)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    // Deterministic proof: Process 2's REAL `file.try_lock()` returned `WouldBlock`!
    wait_for_file(&dir.join("p2_would_block.marker"), Duration::from_secs(60));
    assert!(p2.try_wait().unwrap().is_none());

    write_synced_marker(&dir.join("p1_release.marker"), "GO");
    let s1 = p1.wait_with_output().unwrap();
    let s2 = p2.wait_with_output().unwrap();
    assert!(s1.status.success(), "p1 failed: {s1:?}");
    assert!(s2.status.success(), "p2 failed: {s2:?}");

    let rec1: usize = std::fs::read_to_string(dir.join("p1_rec.txt"))
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    let rec2: usize = std::fs::read_to_string(dir.join("p2_rec.txt"))
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    assert_eq!(rec1 + rec2, 1, "exactly one logical recovery effect");
    assert!(!recovery_record_path(&snap).unwrap().exists());

    // Two clean restarts do zero work.
    for _ in 0..2 {
        let h = Host::new();
        h.set_access("t1", "w1", "alice", true).unwrap();
        let ad = Arc::new(Adapter::new("t1", idx.clone()));
        let (_, rec) = open_rt(&h, "t1", "w1", "alice", &snap, ad.clone());
        assert_eq!(rec, 0);
        assert_eq!(ad.apply_calls.load(Ordering::SeqCst), 0);
        assert_eq!(ad.query_hits("lock-proof"), 1);
        assert_eq!(ad.query_hits("control"), 1);
    }
    let _ = std::fs::remove_dir_all(&dir);
}
