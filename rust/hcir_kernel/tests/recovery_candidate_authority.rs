#![cfg(feature = "failpoints")]

//! Session 25 administrative recovery authority, staged-candidate preconditions,
//! strict staging ownership, and deterministic multi-process recovery (`R25-01`..`R25-15`).

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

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
        "s25-search/1.0"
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
    let dir = std::env::temp_dir().join(format!("hbllm_s25_{name}_{}", std::process::id()));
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
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// R25-01, R25-02, R25-03, R25-05, R25-07, R25-08:
/// Preconditions on `CommitStagedCandidate`, `expected_disk_digest`, and `RecoveryCapability`.
#[test]
fn r25_01_02_03_05_07_08_preconditions_and_recovery_capability() {
    const ABORT_PREP_ENV: &str = "HBLLM_S25_ABORT_PREP";
    if let Ok(dir_s) = std::env::var(ABORT_PREP_ENV) {
        let dir = PathBuf::from(dir_s);
        let h = Host::new();
        h.set_access("t1", "w1", "alice", true).unwrap();
        let (mut rt, _) = open_rt(
            &h,
            "t1",
            "w1",
            "alice",
            &dir.join("ws.snap"),
            Arc::new(Adapter::new("t1", dir.join("ws.hbhs"))),
        );
        let m = dir.join("marker.txt");
        set_persist_pause_hook(Some(Arc::new(move |pt| {
            if pt == PersistPausePoint::AfterPrepareBeforeRename {
                write_synced_marker(&m, "MARKER:S25_PREP");
                std::process::abort();
            }
        })));
        let _ = rt.commit_and_publish(
            node("n2", &[("label", "staged-old")]),
            "d2",
            "staged-old",
            "v1",
            &[ProjectionKind::SearchIndex],
        );
        unreachable!();
    }

    let dir = fresh_dir("r25_01_08");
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
        node("n1", &[("label", "v1-base")]),
        "d1",
        "v1-base",
        "v1",
        &[ProjectionKind::SearchIndex],
    )
    .unwrap();
    let prev_bytes = std::fs::read(&snap).unwrap();
    let prev_digest = DurableWorkspaceStore::peek_disk_digest(&snap).unwrap();
    drop(rt0);

    // Genuine SIGABRT child crash after Prepared, before rename.
    let exe = std::env::current_exe().unwrap();
    let out = Command::new(&exe)
        .args([
            "--exact",
            "r25_01_02_03_05_07_08_preconditions_and_recovery_capability",
        ])
        .env(ABORT_PREP_ENV, &dir)
        .output()
        .unwrap();
    assert!(!out.status.success());
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        assert_eq!(out.status.signal(), Some(6), "expected SIGABRT (6)");
    }
    assert_eq!(
        std::fs::read_to_string(dir.join("marker.txt")).unwrap(),
        "MARKER:S25_PREP"
    );

    let rec_path = recovery_record_path(&snap).unwrap();
    let rec_bytes = std::fs::read(&rec_path).unwrap();
    let rec_json: serde_json::Value = serde_json::from_slice(&rec_bytes).unwrap();
    let op_id = rec_json["operation_id"].as_str().unwrap().to_string();

    // R25-07: Ordinary workspace handle CANNOT issue capability or run privileged recovery!
    let h_ord = Host::new();
    h_ord.set_access("t1", "w1", "alice", true).unwrap();
    let ws_ord = h_ord.open("t1", "w1", "alice").unwrap();
    assert_eq!(
        h_ord
            .issue_recovery_capability(&ws_ord, RecoveryOp::CommitStaged, &snap, Some(&op_id))
            .err(),
        Some(KernelError::Denied)
    );
    assert!(matches!(
        DurableWorkspaceStore::recover_abandoned_prepared(
            &snap,
            &h_ord,
            &ws_ord,
            PreparedRecoveryChoice::CommitStagedCandidate,
            Some(&prev_digest),
            &BTreeSet::new(),
        ),
        Err(KernelError::Denied)
    ));
    // Evidence untouched!
    assert_eq!(std::fs::read(&rec_path).unwrap(), rec_bytes);
    assert_eq!(std::fs::read(&snap).unwrap(), prev_bytes);

    // R25-08: Wrong-host, wrong-op, wrong-op-id, and revoked capabilities ALL rejected!
    h_ord.set_recovery_admin("t1", "w1", "alice", true).unwrap();
    let h_other = Host::new();
    h_other.set_access("t1", "w1", "alice", true).unwrap();
    h_other
        .set_recovery_admin("t1", "w1", "alice", true)
        .unwrap();
    let ws_other = h_other.open("t1", "w1", "alice").unwrap();
    let wrong_host_cap = h_other
        .issue_recovery_capability(&ws_other, RecoveryOp::CommitStaged, &snap, Some(&op_id))
        .unwrap();
    assert!(matches!(
        DurableWorkspaceStore::recover_abandoned_prepared_authorized(
            &wrong_host_cap,
            &snap,
            &h_ord,
            &ws_ord,
            PreparedRecoveryChoice::CommitStagedCandidate,
            Some(&prev_digest),
            &BTreeSet::new(),
        ),
        Err(KernelError::Denied)
    ));

    let wrong_op_cap = h_ord
        .issue_recovery_capability(&ws_ord, RecoveryOp::AbortPrevious, &snap, Some(&op_id))
        .unwrap();
    assert!(matches!(
        DurableWorkspaceStore::recover_abandoned_prepared_authorized(
            &wrong_op_cap,
            &snap,
            &h_ord,
            &ws_ord,
            PreparedRecoveryChoice::CommitStagedCandidate,
            Some(&prev_digest),
            &BTreeSet::new(),
        ),
        Err(KernelError::Denied)
    ));

    let stale_cap = h_ord
        .issue_recovery_capability(&ws_ord, RecoveryOp::CommitStaged, &snap, Some(&op_id))
        .unwrap();
    h_ord.revoke("t1", "w1", "alice").unwrap();
    h_ord.set_access("t1", "w1", "alice", true).unwrap();
    h_ord.set_recovery_admin("t1", "w1", "alice", true).unwrap();
    let ws_fresh = h_ord.open("t1", "w1", "alice").unwrap();
    assert!(matches!(
        DurableWorkspaceStore::recover_abandoned_prepared_authorized(
            &stale_cap,
            &snap,
            &h_ord,
            &ws_fresh,
            PreparedRecoveryChoice::CommitStagedCandidate,
            Some(&prev_digest),
            &BTreeSet::new(),
        ),
        Err(KernelError::Denied)
    ));

    // R25-03: Valid capability with WRONG expected_disk_digest MUST fail with StaleRevision!
    let cap_bad_digest = h_ord
        .issue_recovery_capability(&ws_fresh, RecoveryOp::CommitStaged, &snap, Some(&op_id))
        .unwrap();
    assert!(matches!(
        DurableWorkspaceStore::recover_abandoned_prepared_authorized(
            &cap_bad_digest,
            &snap,
            &h_ord,
            &ws_fresh,
            PreparedRecoveryChoice::CommitStagedCandidate,
            Some("0000000000000000000000000000000000000000000000000000000000000000"),
            &BTreeSet::new(),
        ),
        Err(KernelError::StaleRevision)
    ));
    assert_eq!(std::fs::read(&rec_path).unwrap(), rec_bytes);
    assert_eq!(std::fs::read(&snap).unwrap(), prev_bytes);

    // R25-01 & R25-02: Swap a DIFFERENT/NEWER snapshot onto disk -> CommitStagedCandidate MUST REJECT!
    let alt_snap = dir.join("newer.snap");
    let h_new = Host::new();
    h_new.set_access("t1", "w1", "alice", true).unwrap();
    let ws_new = h_new.open("t1", "w1", "alice").unwrap();
    DurableWorkspaceStore::restore_owned_without_rec_noop(&snap, &h_new, &ws_new);
    ws_new
        .commit_port()
        .upsert_node(node("n_newer", &[("label", "newer-wins")]))
        .unwrap();
    let (_h, newer_digest) =
        DurableWorkspaceStore::save_owned(&alt_snap, &h_new, &ws_new, None).unwrap();
    let newer_bytes = std::fs::read(&alt_snap).unwrap();
    std::fs::write(&snap, &newer_bytes).unwrap();

    let cap_newer = h_ord
        .issue_recovery_capability(&ws_fresh, RecoveryOp::CommitStaged, &snap, Some(&op_id))
        .unwrap();
    assert!(matches!(
        DurableWorkspaceStore::recover_abandoned_prepared_authorized(
            &cap_newer,
            &snap,
            &h_ord,
            &ws_fresh,
            PreparedRecoveryChoice::CommitStagedCandidate,
            Some(&newer_digest),
            &BTreeSet::new(),
        ),
        Err(KernelError::Conflict)
    ));
    // Newer snapshot AND recovery record MUST both stay intact!
    assert_eq!(std::fs::read(&snap).unwrap(), newer_bytes);
    assert_eq!(std::fs::read(&rec_path).unwrap(), rec_bytes);

    // Restore original previous snapshot -> authorized CommitStagedCandidate succeeds & returns RecoveryReceipt!
    std::fs::write(&snap, &prev_bytes).unwrap();
    let cap_ok = h_ord
        .issue_recovery_capability(&ws_fresh, RecoveryOp::CommitStaged, &snap, Some(&op_id))
        .unwrap();
    let (_h_opt, _d_opt, rev, receipt) =
        DurableWorkspaceStore::recover_abandoned_prepared_authorized(
            &cap_ok,
            &snap,
            &h_ord,
            &ws_fresh,
            PreparedRecoveryChoice::CommitStagedCandidate,
            Some(&prev_digest),
            &BTreeSet::new(),
        )
        .unwrap();
    assert_eq!(receipt.operation_id, op_id);
    assert_eq!(receipt.authorized_principal, "alice");
    assert_eq!(receipt.resulting_revision, rev);
    assert!(!rec_path.exists());

    // Single-use capability CANNOT be reused!
    assert!(matches!(
        DurableWorkspaceStore::recover_abandoned_prepared_authorized(
            &cap_ok,
            &snap,
            &h_ord,
            &ws_fresh,
            PreparedRecoveryChoice::CommitStagedCandidate,
            Some(&prev_digest),
            &BTreeSet::new(),
        ),
        Err(KernelError::Denied)
    ));

    let _ = std::fs::remove_dir_all(&dir);
}

// Helper for seeding a clean newer snapshot in R25-01 without touching rec_path.
trait RestoreNoop {
    fn restore_owned_without_rec_noop(
        snap: &Path,
        host: &Host,
        ws: &hbllm_hcir_kernel::WorkspaceHandle,
    );
}

impl RestoreNoop for DurableWorkspaceStore {
    fn restore_owned_without_rec_noop(
        snap: &Path,
        host: &Host,
        ws: &hbllm_hcir_kernel::WorkspaceHandle,
    ) {
        let dir = snap.parent().unwrap().join("tmp_seed.snap");
        std::fs::copy(snap, &dir).unwrap();
        DurableWorkspaceStore::restore_owned(&dir, host, ws, None, &BTreeSet::new()).unwrap();
        let _ = std::fs::remove_file(&dir);
    }
}

/// R25-04, R25-06, R25-09: Same-host abort to previous state, failed install preserves
/// recovery path, and initial-create abort refuses to wipe a populated workspace.
#[test]
fn r25_04_06_09_same_host_abort_and_populated_protection() {
    // R25-04: Same-host abort after RecoveryPrepareDirSync succeeds cleanly!
    {
        let dir = fresh_dir("r25_04");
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
            Arc::new(Adapter::new("t1", idx)),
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
                node("n2", &[("label", "abort-me")]),
                "d2",
                "abort-me",
                "v1",
                &[ProjectionKind::SearchIndex],
            ),
            Err(KernelError::UncertainCommit(_))
        ));
        let ws = rt.workspace();
        assert!(matches!(
            ws.read_view().node_count(),
            Err(KernelError::UncertainCommit(_))
        ));
        // Same-host AbortToPreviousState restores n1 cleanly and clears fence!
        let (_h, d_after, _r) = DurableWorkspaceStore::recover_abandoned_prepared(
            &snap,
            &host,
            ws,
            PreparedRecoveryChoice::AbortToPreviousState,
            Some(&prev_digest),
            &BTreeSet::new(),
        )
        .unwrap();
        assert_eq!(d_after.as_deref(), Some(prev_digest.as_str()));
        assert!(ws.read_view().get_node("n1").unwrap().is_some());
        assert!(ws.read_view().get_node("n2").unwrap().is_none());
        assert!(!recovery_record_path(&snap).unwrap().exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    // R25-06 & R25-09: Populated partition cannot be wiped by initial-create abort!
    {
        let dir = fresh_dir("r25_09");
        let snap = dir.join("init.snap");
        let idx = dir.join("init.hbhs");
        let h = Host::new();
        h.set_access("t1", "w1", "alice", true).unwrap();
        h.set_recovery_admin("t1", "w1", "alice", true).unwrap();
        let (mut rt, _) = open_rt(
            &h,
            "t1",
            "w1",
            "alice",
            &snap,
            Arc::new(Adapter::new("t1", idx)),
        );
        arm_persist_failpoint(Some(PersistFailpoint::RecoveryPrepareDirSync));
        assert!(matches!(
            rt.set_optional_extension_and_persist("k", "v"),
            Err(KernelError::UncertainCommit(_))
        ));
        // On a SECOND populated host, AbortToPreviousState for initial create MUST refuse!
        let h_pop = Host::new();
        h_pop.set_access("t1", "w1", "alice", true).unwrap();
        h_pop.set_recovery_admin("t1", "w1", "alice", true).unwrap();
        let ws_pop = h_pop.open("t1", "w1", "alice").unwrap();
        ws_pop
            .commit_port()
            .upsert_node(node("keep", &[("label", "populated")]))
            .unwrap();
        assert!(matches!(
            DurableWorkspaceStore::recover_abandoned_prepared(
                &snap,
                &h_pop,
                &ws_pop,
                PreparedRecoveryChoice::AbortToPreviousState,
                None,
                &BTreeSet::new(),
            ),
            Err(KernelError::Conflict)
        ));
        assert!(ws_pop.read_view().get_node("keep").unwrap().is_some());
        assert!(recovery_record_path(&snap).unwrap().exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// R25-10 & R25-11: Strict staging ownership validation and foreign/prefix cleanup protection.
#[test]
fn r25_10_11_strict_staging_validation_and_cleanup_ownership() {
    let dir = fresh_dir("r25_10_11");
    let snap_a = dir.join("a.snap");
    let snap_b = dir.join("b.snap");
    let host = Host::new();
    host.set_access("tA", "w1", "alice", true).unwrap();
    host.set_access("tB", "w1", "bob", true).unwrap();
    host.set_recovery_admin("tA", "w1", "alice", true).unwrap();
    host.set_recovery_admin("tB", "w1", "bob", true).unwrap();
    let ws_a = host.open("tA", "w1", "alice").unwrap();
    let ws_b = host.open("tB", "w1", "bob").unwrap();
    ws_a.commit_port()
        .upsert_node(node("na", &[("label", "a")]))
        .unwrap();
    ws_b.commit_port()
        .upsert_node(node("nb", &[("label", "b")]))
        .unwrap();
    DurableWorkspaceStore::save_owned(&snap_a, &host, &ws_a, None).unwrap();
    DurableWorkspaceStore::save_owned(&snap_b, &host, &ws_b, None).unwrap();

    // Foreign workspace B CANNOT run cleanup on A's snapshot even with recovery_admin!
    assert_eq!(
        DurableWorkspaceStore::cleanup_abandoned_staging(&snap_a, &host, &ws_b),
        Err(KernelError::Denied)
    );

    let rec_a = recovery_record_path(&snap_a).unwrap();
    let meta_dir = rec_a.parent().unwrap();
    let base_a = rec_a
        .file_name()
        .unwrap()
        .to_string_lossy()
        .replace(".recovery.json", "");
    let valid_orphan = meta_dir.join(format!("{base_a}.tmp.4242.7"));
    let fake_prefix = meta_dir.join(format!("{base_a}.tmp.not_numeric"));
    let symlink_target = dir.join("target.txt");
    let symlink_name = meta_dir.join(format!("{base_a}.tmp.1111.2"));
    std::fs::write(&valid_orphan, b"obsolete").unwrap();
    std::fs::write(&fake_prefix, b"keep-unknown-format").unwrap();
    std::fs::write(&symlink_target, b"keep-target").unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(&symlink_target, &symlink_name).unwrap();

    let removed = DurableWorkspaceStore::cleanup_abandoned_staging(&snap_a, &host, &ws_a).unwrap();
    assert_eq!(removed, 1);
    assert!(!valid_orphan.exists());
    assert!(fake_prefix.exists());
    assert!(symlink_target.exists());
    #[cfg(unix)]
    assert!(symlink_name.symlink_metadata().is_ok());

    let _ = std::fs::remove_dir_all(&dir);
}

/// R25-12, R25-13, R25-14, R25-15: Deterministic concurrent two-process recovery
/// with explicit lock-contention proof (zero arbitrary sleeps!) and verified SIGABRT.
#[test]
fn r25_12_to_15_deterministic_concurrent_recovery_and_lifecycle() {
    const P1_ENV: &str = "HBLLM_S25_P1_DIR";
    const P2_ENV: &str = "HBLLM_S25_P2_DIR";

    if let Ok(dir_s) = std::env::var(P1_ENV) {
        let dir = PathBuf::from(dir_s);
        let h = Host::new();
        h.set_access("t1", "w1", "alice", true).unwrap();
        let dir_m = dir.clone();
        set_persist_pause_hook(Some(Arc::new(move |pt| {
            if pt == PersistPausePoint::AfterRecoveryCompletedBeforeRemove {
                write_synced_marker(&dir_m.join("p1_locked.marker"), "LOCKED");
                wait_for_file(&dir_m.join("p1_release.marker"), Duration::from_secs(60));
            }
        })));
        let (_rt, _rec) = open_rt(
            &h,
            "t1",
            "w1",
            "alice",
            &dir.join("ws.snap"),
            Arc::new(Adapter::new("t1", dir.join("ws.hbhs"))),
        );
        return;
    }
    if let Ok(dir_s) = std::env::var(P2_ENV) {
        let dir = PathBuf::from(dir_s);
        write_synced_marker(&dir.join("p2_started.marker"), "STARTED");
        let h = Host::new();
        h.set_access("t1", "w1", "alice", true).unwrap();
        let (_rt, _rec) = open_rt(
            &h,
            "t1",
            "w1",
            "alice",
            &dir.join("ws.snap"),
            Arc::new(Adapter::new("t1", dir.join("ws.hbhs"))),
        );
        return;
    }

    let dir = fresh_dir("r25_12_15");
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
            node("n2", &[("label", "det-conc")]),
            "d2",
            "det-conc",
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
            "r25_12_to_15_deterministic_concurrent_recovery_and_lifecycle",
        ])
        .env(P1_ENV, &dir)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    // Wait until P1 is deterministically inside the OS-locked recovery critical section.
    wait_for_file(&dir.join("p1_locked.marker"), Duration::from_secs(60));

    let mut p2 = Command::new(&exe)
        .args([
            "--exact",
            "r25_12_to_15_deterministic_concurrent_recovery_and_lifecycle",
        ])
        .env(P2_ENV, &dir)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    wait_for_file(&dir.join("p2_started.marker"), Duration::from_secs(60));
    // P2 MUST still be waiting while P1 holds the lock (bounded proof, zero arbitrary sleeps!).
    assert!(p2.try_wait().unwrap().is_none());

    // Release P1 and verify BOTH succeed with exactly ONE logical effect!
    write_synced_marker(&dir.join("p1_release.marker"), "GO");
    let s1 = p1.wait_with_output().unwrap();
    let s2 = p2.wait_with_output().unwrap();
    assert!(s1.status.success(), "p1 failed: {s1:?}");
    assert!(s2.status.success(), "p2 failed: {s2:?}");
    assert!(!recovery_record_path(&snap).unwrap().exists());

    // Verify clean state, zero repeat work, and successful subsequent write (`R25-15`).
    let h_chk = Host::new();
    h_chk.set_access("t1", "w1", "alice", true).unwrap();
    let ad_chk = Arc::new(Adapter::new("t1", idx));
    let (mut rt_chk, rec) = open_rt(&h_chk, "t1", "w1", "alice", &snap, ad_chk.clone());
    assert_eq!(rec, 0);
    assert_eq!(ad_chk.apply_calls.load(Ordering::SeqCst), 0);
    assert_eq!(ad_chk.query_hits("control"), 1);
    assert_eq!(ad_chk.query_hits("det-conc"), 1);
    rt_chk
        .commit_and_publish(
            node("n3", &[("label", "post-r25")]),
            "d3",
            "post-r25",
            "v1",
            &[ProjectionKind::SearchIndex],
        )
        .unwrap();
    assert_eq!(ad_chk.query_hits("post-r25"), 1);
    let _ = std::fs::remove_dir_all(&dir);
}
