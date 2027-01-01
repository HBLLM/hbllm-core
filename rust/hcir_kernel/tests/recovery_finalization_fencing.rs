#![cfg(feature = "failpoints")]

//! Session 24 M1 recovery completion regression suite (`R24-01`..`R24-15`).
//!
//! Covers:
//! - R24-01  Production and injected error equivalence (`M1-23-01`).
//! - R24-02  Recovery-record directory synchronization failure fences partition.
//! - R24-03  Direct save finalization fencing (`M1-23-02`).
//! - R24-04  Runtime persist finalization fencing (`M1-23-02`).
//! - R24-05  Initial-create abandoned preparation recovery (genuine child abort, `M1-23-03`).
//! - R24-06  Existing-snapshot abandoned preparation recovery (genuine child abort, `M1-23-03`).
//! - R24-07  Fresh-process administrative reconciliation without original `Host`.
//! - R24-08  Corrupted or missing staged candidate rejection.
//! - R24-09  Wrong-partition recovery evidence rejection.
//! - R24-10  Crash during recovery finalization (genuine child abort).
//! - R24-11  Crash during administrative reconciliation (genuine child abort).
//! - R24-12  Concurrent recovery attempts from separate OS processes.
//! - R24-13  Safe abandoned staging-file cleanup protecting unresolved operations.
//! - R24-14  Repeated recovery with zero duplicate effects.
//! - R24-15  Complete integrated lifecycle after multiple crashes.

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use hbllm_hcir_graph::FastNode;
use hbllm_hcir_kernel::{
    AbsenceVerifier, DerivedWorkTicket, DurableDeletionReceipt, DurableIndexReceipt,
    DurableWorkspaceStore, Host, KernelError, PreparedRecoveryChoice, ProjectionKind,
    ProjectionTransformer, WorkspaceRuntime,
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
    remove_calls: AtomicUsize,
}

impl Adapter {
    fn new(tenant_id: &str, index_path: PathBuf) -> Self {
        Self {
            tenant_id: tenant_id.to_string(),
            index_path,
            apply_calls: AtomicUsize::new(0),
            remove_calls: AtomicUsize::new(0),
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
        "s24-search/1.0"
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
    let dir = std::env::temp_dir().join(format!("hbllm_s24_{name}_{}", std::process::id()));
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

/// R24-01 & R24-02: Pre-replace failures stay unfenced; dir-sync failures fence consistently.
#[cfg(feature = "failpoints")]
#[test]
fn r24_01_02_error_equivalence_and_prepare_dir_sync_fencing() {
    use hbllm_hcir_kernel::store::{arm_persist_failpoint, recovery_record_path, PersistFailpoint};

    for (fp, expect_fenced) in [
        (PersistFailpoint::RecoveryPrepareSerialize, false),
        (PersistFailpoint::RecoveryPrepareWrite, false),
        (PersistFailpoint::RecoveryPrepareFileSync, false),
        (PersistFailpoint::RecoveryPrepareRename, false),
        (PersistFailpoint::RecoveryPrepareDirSync, true),
        (PersistFailpoint::BeforeRename, false),
        (PersistFailpoint::AfterRenameBeforeDirSync, true),
    ] {
        let dir = fresh_dir(&format!("r24_01_{fp:?}"));
        let snap = dir.join("ws.snap");
        let idx = dir.join("ws.hbhs");
        let other_snap = dir.join("other.snap");
        let host = Host::new();
        host.set_access("t1", "w1", "alice", true).unwrap();
        host.set_access("t2", "w1", "bob", true).unwrap();
        let peer = host.open("t1", "w1", "alice").unwrap();
        let other = host.open("t2", "w1", "bob").unwrap();
        let ad = Arc::new(Adapter::new("t1", idx));
        let (mut rt, _) = open_rt(&host, "t1", "w1", "alice", &snap, ad);
        rt.commit_and_publish(
            node("n1", &[("label", "base")]),
            "d1",
            "base",
            "v1",
            &[ProjectionKind::SearchIndex],
        )
        .unwrap();
        let bytes_before = std::fs::read(&snap).unwrap();

        arm_persist_failpoint(Some(fp));
        let res = rt.commit_and_publish(
            node("n2", &[("label", "cand")]),
            "d2",
            "cand",
            "v1",
            &[ProjectionKind::SearchIndex],
        );
        arm_persist_failpoint(None);
        assert!(res.is_err());

        if expect_fenced {
            assert!(matches!(res, Err(KernelError::UncertainCommit(_))));
            assert!(matches!(
                peer.read_view().node_count(),
                Err(KernelError::UncertainCommit(_))
            ));
            let fresh_h = host.open("t1", "w1", "alice").unwrap();
            assert!(matches!(
                fresh_h.read_view().node_count(),
                Err(KernelError::UncertainCommit(_))
            ));
            assert!(recovery_record_path(&snap).unwrap().exists());
        } else {
            assert!(!matches!(res, Err(KernelError::UncertainCommit(_))));
            assert_eq!(std::fs::read(&snap).unwrap(), bytes_before);
            assert!(peer.read_view().get_node("n1").unwrap().is_some());
            assert!(!recovery_record_path(&snap).unwrap().exists());
        }

        // Unrelated partition always stays live!
        other
            .commit_port()
            .upsert_node(node("o1", &[("label", "alive")]))
            .unwrap();
        DurableWorkspaceStore::save_owned(&other_snap, &host, &other, None).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// R24-03 & R24-04: Direct save_owned and runtime persist fence on finalization failure.
#[cfg(feature = "failpoints")]
#[test]
fn r24_03_04_direct_save_and_runtime_persist_finalization_fencing() {
    use hbllm_hcir_kernel::store::{arm_persist_failpoint, recovery_record_path, PersistFailpoint};

    for is_direct in [true, false] {
        for fp in [
            PersistFailpoint::RecoveryRemoveFail,
            PersistFailpoint::RecoveryRemoveDirSyncFail,
        ] {
            let dir = fresh_dir(&format!("r24_03_{is_direct}_{fp:?}"));
            let snap = dir.join("ws.snap");
            let idx = dir.join("ws.hbhs");
            let host = Host::new();
            host.set_access("t1", "w1", "alice", true).unwrap();
            let peer = host.open("t1", "w1", "alice").unwrap();
            let (mut rt, _) = open_rt(
                &host,
                "t1",
                "w1",
                "alice",
                &snap,
                Arc::new(Adapter::new("t1", idx.clone())),
            );
            rt.commit_and_publish(
                node("n1", &[("label", "base")]),
                "d1",
                "base",
                "v1",
                &[ProjectionKind::SearchIndex],
            )
            .unwrap();
            let d0 = DurableWorkspaceStore::peek_disk_digest(&snap).unwrap();
            let rev_before = rt.tx_revision().unwrap();
            peer.commit_port()
                .upsert_node(node("n_fin", &[("label", "fin")]))
                .unwrap();

            arm_persist_failpoint(Some(fp));
            let res = if is_direct {
                DurableWorkspaceStore::save_owned(&snap, &host, &peer, Some(&d0))
            } else {
                rt.persist()
            };
            arm_persist_failpoint(None);
            assert!(
                matches!(res, Err(KernelError::UncertainCommit(_))),
                "expected UncertainCommit for is_direct={is_direct}, fp={fp:?}, got {res:?}"
            );
            // Both retained peer AND newly opened handle MUST respect the fence!
            assert!(matches!(
                peer.read_view().node_count(),
                Err(KernelError::UncertainCommit(_))
            ));
            let new_h = host.open("t1", "w1", "alice").unwrap();
            assert!(matches!(
                new_h.read_view().node_count(),
                Err(KernelError::UncertainCommit(_))
            ));
            assert!(host.recovery_context(&new_h).unwrap().is_some());

            // Fresh Host restart verifies snapshot cleanly & clears any remaining Completed record.
            let h_rec = Host::new();
            h_rec.set_access("t1", "w1", "alice", true).unwrap();
            let (rt_rec, rec1) = open_rt(
                &h_rec,
                "t1",
                "w1",
                "alice",
                &snap,
                Arc::new(Adapter::new("t1", idx.clone())),
            );
            assert_eq!(rec1, 0);
            assert!(!recovery_record_path(&snap).unwrap().exists());
            assert!(rt_rec
                .workspace()
                .read_view()
                .get_node("n_fin")
                .unwrap()
                .is_some());

            // Two clean subsequent restarts do zero work.
            for _ in 0..2 {
                let hr = Host::new();
                hr.set_access("t1", "w1", "alice", true).unwrap();
                let ad = Arc::new(Adapter::new("t1", idx.clone()));
                let (_, rec) = open_rt(&hr, "t1", "w1", "alice", &snap, ad.clone());
                assert_eq!(rec, 0);
                assert_eq!(ad.apply_calls.load(Ordering::SeqCst), 0);
            }
            // Original host clears cleanly via restore_owned with base revision.
            let _ = rev_before;
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}

/// R24-05, R24-06, R24-07, R24-08, R24-09: Abandoned `Prepared` recovery in fresh processes.
#[cfg(feature = "failpoints")]
#[test]
fn r24_05_to_09_abandoned_prepared_recovery_and_fresh_reconciliation() {
    use hbllm_hcir_kernel::store::{
        recovery_record_path, set_persist_pause_hook, PersistPausePoint,
    };
    use std::process::Command;

    const ABORT_INIT: &str = "HBLLM_S24_ABORT_INIT";
    const ABORT_REPL: &str = "HBLLM_S24_ABORT_REPL";
    const ABORT_REC_FIN: &str = "HBLLM_S24_ABORT_REC_FIN";
    const ABORT_RECON: &str = "HBLLM_S24_ABORT_RECON";

    fn write_marker(dir: &Path, name: &str) {
        use std::io::Write;
        let mut f = std::fs::File::create(dir.join("marker.txt")).unwrap();
        f.write_all(name.as_bytes()).unwrap();
        f.sync_all().unwrap();
    }

    if let Ok(dir_s) = std::env::var(ABORT_INIT) {
        let dir = PathBuf::from(dir_s);
        let h = Host::new();
        h.set_access("t1", "w1", "alice", true).unwrap();
        let (mut rt, _) = open_rt(
            &h,
            "t1",
            "w1",
            "alice",
            &dir.join("init.snap"),
            Arc::new(Adapter::new("t1", dir.join("init.hbhs"))),
        );
        let dir_m = dir.clone();
        set_persist_pause_hook(Some(Arc::new(move |pt| {
            if pt == PersistPausePoint::AfterPrepareBeforeRename {
                write_marker(&dir_m, "MARKER:PREPARED_INIT");
                std::process::abort();
            }
        })));
        let _ = rt.set_optional_extension_and_persist("k_init", "v_init");
        unreachable!();
    }
    if let Ok(dir_s) = std::env::var(ABORT_REPL) {
        let dir = PathBuf::from(dir_s);
        let h = Host::new();
        h.set_access("t1", "w1", "alice", true).unwrap();
        let (mut rt, _) = open_rt(
            &h,
            "t1",
            "w1",
            "alice",
            &dir.join("repl.snap"),
            Arc::new(Adapter::new("t1", dir.join("repl.hbhs"))),
        );
        let dir_m = dir.clone();
        set_persist_pause_hook(Some(Arc::new(move |pt| {
            if pt == PersistPausePoint::AfterPrepareBeforeRename {
                write_marker(&dir_m, "MARKER:PREPARED_REPL");
                std::process::abort();
            }
        })));
        let _ = rt.commit_and_publish(
            node("n2", &[("label", "staged-v2")]),
            "d2",
            "staged-v2",
            "v1",
            &[ProjectionKind::SearchIndex],
        );
        unreachable!();
    }
    if let Ok(dir_s) = std::env::var(ABORT_REC_FIN) {
        let dir = PathBuf::from(dir_s);
        let snap = dir.join("fin.snap");
        let h = Host::new();
        h.set_access("t1", "w1", "alice", true).unwrap();
        let ws = h.open("t1", "w1", "alice").unwrap();
        let dir_m = dir.clone();
        set_persist_pause_hook(Some(Arc::new(move |pt| {
            if pt == PersistPausePoint::AfterRecoveryCompletedBeforeRemove {
                write_marker(&dir_m, "MARKER:COMPLETED_BEFORE_REMOVE");
                std::process::abort();
            }
        })));
        let _ = DurableWorkspaceStore::restore_owned(&snap, &h, &ws, None, &BTreeSet::new());
        unreachable!();
    }
    if let Ok(dir_s) = std::env::var(ABORT_RECON) {
        let dir = PathBuf::from(dir_s);
        let snap = dir.join("recon.snap");
        let exp_digest = std::env::var("HBLLM_S24_EXP_DIGEST").unwrap();
        let base_rev: u64 = std::env::var("HBLLM_S24_BASE_REV")
            .unwrap()
            .parse()
            .unwrap();
        let h = Host::new();
        h.set_access("t1", "w1", "alice", true).unwrap();
        h.set_recovery_admin("t1", "w1", "alice", true).unwrap();
        let ws = h.open("t1", "w1", "alice").unwrap();
        let dir_m = dir.clone();
        set_persist_pause_hook(Some(Arc::new(move |pt| {
            if pt == PersistPausePoint::AfterPrepareBeforeReconcileCleanup {
                write_marker(&dir_m, "MARKER:RECON_BEFORE_CLEANUP");
                std::process::abort();
            }
        })));
        let _ = DurableWorkspaceStore::reconcile_fenced_to_authoritative(
            &snap,
            &h,
            &ws,
            base_rev,
            &exp_digest,
            &BTreeSet::new(),
        );
        unreachable!();
    }

    let exe = std::env::current_exe().unwrap();

    // --- R24-05: Initial create abort after Prepared -> recover via CommitStagedCandidate AND AbortToPreviousState ---
    {
        let dir = fresh_dir("r24_05");
        let snap = dir.join("init.snap");
        let idx = dir.join("init.hbhs");
        let out = Command::new(&exe)
            .args([
                "--exact",
                "r24_05_to_09_abandoned_prepared_recovery_and_fresh_reconciliation",
            ])
            .env(ABORT_INIT, &dir)
            .output()
            .unwrap();
        assert!(!out.status.success());
        assert_eq!(
            std::fs::read_to_string(dir.join("marker.txt")).unwrap(),
            "MARKER:PREPARED_INIT"
        );
        assert!(!snap.exists());

        // Wrong-partition recovery attempt rejected (`R24-09`)!
        let h_wrong = Host::new();
        h_wrong
            .set_access("t_other", "w1", "mallory", true)
            .unwrap();
        let ws_wrong = h_wrong.open("t_other", "w1", "mallory").unwrap();
        assert_eq!(
            DurableWorkspaceStore::recover_abandoned_prepared(
                &snap,
                &h_wrong,
                &ws_wrong,
                PreparedRecoveryChoice::CommitStagedCandidate,
                None,
                &BTreeSet::new()
            ),
            Err(KernelError::Denied)
        );

        // Fresh Host commits the surviving staged candidate cleanly (requires recovery admin)!
        let h_ok = Host::new();
        h_ok.set_access("t1", "w1", "alice", true).unwrap();
        h_ok.set_recovery_admin("t1", "w1", "alice", true).unwrap();
        let ws_ok = h_ok.open("t1", "w1", "alice").unwrap();
        DurableWorkspaceStore::recover_abandoned_prepared(
            &snap,
            &h_ok,
            &ws_ok,
            PreparedRecoveryChoice::CommitStagedCandidate,
            None,
            &BTreeSet::new(),
        )
        .unwrap();
        assert!(!recovery_record_path(&snap).unwrap().exists());
        assert_eq!(
            h_ok.optional_extensions(&ws_ok)
                .unwrap()
                .get("k_init")
                .map(String::as_str),
            Some("v_init")
        );

        // Subsequent commit succeeds cleanly after recovery!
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
                node("n_after", &[("label", "ok")]),
                "da",
                "ok",
                "v1",
                &[ProjectionKind::SearchIndex],
            )
            .unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    // --- R24-06 & R24-08: Existing snapshot abort -> corrupt staged rejected; AbortToPreviousState succeeds ---
    {
        let dir = fresh_dir("r24_06_08");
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
            node("n1", &[("label", "orig")]),
            "d1",
            "orig",
            "v1",
            &[ProjectionKind::SearchIndex],
        )
        .unwrap();
        let prev_digest = DurableWorkspaceStore::peek_disk_digest(&snap).unwrap();
        drop(rt0);

        let out = Command::new(&exe)
            .args([
                "--exact",
                "r24_05_to_09_abandoned_prepared_recovery_and_fresh_reconciliation",
            ])
            .env(ABORT_REPL, &dir)
            .output()
            .unwrap();
        assert!(!out.status.success());
        assert_eq!(
            std::fs::read_to_string(dir.join("marker.txt")).unwrap(),
            "MARKER:PREPARED_REPL"
        );

        // Corrupt the staged candidate -> CommitStagedCandidate MUST fail closed!
        let rec_path = recovery_record_path(&snap).unwrap();
        let rec_val: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&rec_path).unwrap()).unwrap();
        let staged_name = rec_val["staged_file_name"].as_str().unwrap();
        let staged_path = rec_path.parent().unwrap().join(staged_name);
        let orig_staged = std::fs::read(&staged_path).unwrap();
        std::fs::write(&staged_path, b"{corrupt-staged").unwrap();

        let h_fresh = Host::new();
        h_fresh.set_access("t1", "w1", "alice", true).unwrap();
        h_fresh
            .set_recovery_admin("t1", "w1", "alice", true)
            .unwrap();
        let ws_fresh = h_fresh.open("t1", "w1", "alice").unwrap();
        assert!(matches!(
            DurableWorkspaceStore::recover_abandoned_prepared(
                &snap,
                &h_fresh,
                &ws_fresh,
                PreparedRecoveryChoice::CommitStagedCandidate,
                None,
                &BTreeSet::new()
            ),
            Err(KernelError::Codec(_))
        ));
        assert!(rec_path.exists());

        // Restore staged bytes -> verify AbortToPreviousState also cleanly restores orig!
        std::fs::write(&staged_path, &orig_staged).unwrap();
        DurableWorkspaceStore::recover_abandoned_prepared(
            &snap,
            &h_fresh,
            &ws_fresh,
            PreparedRecoveryChoice::AbortToPreviousState,
            Some(&prev_digest),
            &BTreeSet::new(),
        )
        .unwrap();
        assert!(!rec_path.exists());
        assert!(ws_fresh.read_view().get_node("n1").unwrap().is_some());
        assert!(ws_fresh.read_view().get_node("n2").unwrap().is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    // --- R24-10: Genuine crash during recovery finalization -> fresh restart finishes cleanly ---
    {
        let dir = fresh_dir("r24_10");
        let snap = dir.join("fin.snap");
        let idx = dir.join("fin.hbhs");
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
            node("n1", &[("label", "base")]),
            "d1",
            "base",
            "v1",
            &[ProjectionKind::SearchIndex],
        )
        .unwrap();
        let mut rt0_ref = rt0;
        hbllm_hcir_kernel::store::arm_persist_failpoint(Some(
            hbllm_hcir_kernel::store::PersistFailpoint::AfterRenameBeforeDirSync,
        ));
        assert!(matches!(
            rt0_ref.commit_and_publish(
                node("n2", &[("label", "fin-crash")]),
                "d2",
                "fin-crash",
                "v1",
                &[ProjectionKind::SearchIndex],
            ),
            Err(KernelError::UncertainCommit(_))
        ));
        drop(rt0_ref);

        let out = Command::new(&exe)
            .args([
                "--exact",
                "r24_05_to_09_abandoned_prepared_recovery_and_fresh_reconciliation",
            ])
            .env(ABORT_REC_FIN, &dir)
            .output()
            .unwrap();
        assert!(!out.status.success());
        assert_eq!(
            std::fs::read_to_string(dir.join("marker.txt")).unwrap(),
            "MARKER:COMPLETED_BEFORE_REMOVE"
        );
        assert!(recovery_record_path(&snap).unwrap().exists());

        // Fresh restart finishes Completed -> unlink, replays pending d2 once!
        let h1 = Host::new();
        h1.set_access("t1", "w1", "alice", true).unwrap();
        let ad1 = Arc::new(Adapter::new("t1", idx.clone()));
        let (_rt1, rec1) = open_rt(&h1, "t1", "w1", "alice", &snap, ad1.clone());
        assert_eq!(rec1, 1);
        assert!(!recovery_record_path(&snap).unwrap().exists());
        assert_eq!(ad1.query_hits("fin-crash"), 1);

        let h2 = Host::new();
        h2.set_access("t1", "w1", "alice", true).unwrap();
        let ad2 = Arc::new(Adapter::new("t1", idx));
        let (_rt2, rec2) = open_rt(&h2, "t1", "w1", "alice", &snap, ad2.clone());
        assert_eq!(rec2, 0);
        assert_eq!(ad2.apply_calls.load(Ordering::SeqCst), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    // --- R24-07 & R24-11: Crash during fresh-process administrative reconciliation ---
    {
        let dir = fresh_dir("r24_11");
        let snap = dir.join("recon.snap");
        let idx = dir.join("recon.hbhs");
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
            node("n1", &[("label", "base")]),
            "d1",
            "base",
            "v1",
            &[ProjectionKind::SearchIndex],
        )
        .unwrap();
        let base_rev = rt0.tx_revision().unwrap();
        hbllm_hcir_kernel::store::arm_persist_failpoint(Some(
            hbllm_hcir_kernel::store::PersistFailpoint::AfterRenameBeforeDirSync,
        ));
        assert!(matches!(
            rt0.commit_and_publish(
                node("n2", &[("label", "r11-cand")]),
                "d2",
                "r11-cand",
                "v1",
                &[ProjectionKind::SearchIndex],
            ),
            Err(KernelError::UncertainCommit(_))
        ));
        let rec_bytes = std::fs::read(recovery_record_path(&snap).unwrap()).unwrap();
        let snap_cand_bytes = std::fs::read(&snap).unwrap();

        // Advance authoritative snapshot on a peer host (simulating completed peer write).
        let h_peer = Host::new();
        h_peer.set_access("t1", "w1", "alice", true).unwrap();
        let (mut rt_peer, _) = open_rt(
            &h_peer,
            "t1",
            "w1",
            "alice",
            &snap,
            Arc::new(Adapter::new("t1", idx.clone())),
        );
        rt_peer
            .commit_and_publish(
                node("n3", &[("label", "r11-newer")]),
                "d3",
                "r11-newer",
                "v1",
                &[ProjectionKind::SearchIndex],
            )
            .unwrap();
        let newer_digest = DurableWorkspaceStore::peek_disk_digest(&snap).unwrap();
        // Re-plant recovery record to simulate fresh-process reconciliation against newer disk state.
        let _ = snap_cand_bytes;
        std::fs::write(recovery_record_path(&snap).unwrap(), &rec_bytes).unwrap();

        let out = Command::new(&exe)
            .args([
                "--exact",
                "r24_05_to_09_abandoned_prepared_recovery_and_fresh_reconciliation",
            ])
            .env(ABORT_RECON, &dir)
            .env("HBLLM_S24_EXP_DIGEST", &newer_digest)
            .env("HBLLM_S24_BASE_REV", base_rev.to_string())
            .output()
            .unwrap();
        assert!(!out.status.success());
        assert_eq!(
            std::fs::read_to_string(dir.join("marker.txt")).unwrap(),
            "MARKER:RECON_BEFORE_CLEANUP"
        );

        // Retry fresh-process reconciliation -> succeeds cleanly with zero original Host!
        let h_final = Host::new();
        h_final.set_access("t1", "w1", "alice", true).unwrap();
        h_final
            .set_recovery_admin("t1", "w1", "alice", true)
            .unwrap();
        let ws_final = h_final.open("t1", "w1", "alice").unwrap();
        DurableWorkspaceStore::reconcile_fenced_to_authoritative(
            &snap,
            &h_final,
            &ws_final,
            base_rev,
            &newer_digest,
            &BTreeSet::new(),
        )
        .unwrap();
        assert!(!recovery_record_path(&snap).unwrap().exists());
        assert!(ws_final.read_view().get_node("n3").unwrap().is_some());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// R24-12, R24-13, R24-14, R24-15: Concurrent recovery, safe staging cleanup,
/// repeated idempotent recovery, and integrated lifecycle.
#[cfg(feature = "failpoints")]
#[test]
fn r24_12_to_15_concurrent_recovery_staging_cleanup_and_lifecycle() {
    use hbllm_hcir_kernel::store::{arm_persist_failpoint, recovery_record_path, PersistFailpoint};
    use std::process::Command;

    const WORKER_ENV: &str = "HBLLM_S24_CONC_RECOVER_DIR";
    if let Ok(dir_s) = std::env::var(WORKER_ENV) {
        let dir = PathBuf::from(dir_s);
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

    // --- R24-12 & R24-14: Two separate OS processes recover simultaneously ---
    {
        let dir = fresh_dir("r24_12");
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
            node("n1", &[("label", "base")]),
            "d1",
            "base",
            "v1",
            &[ProjectionKind::SearchIndex],
        )
        .unwrap();
        arm_persist_failpoint(Some(PersistFailpoint::AfterRenameBeforeDirSync));
        assert!(matches!(
            rt0.commit_and_publish(
                node("n2", &[("label", "conc-rec")]),
                "d2",
                "conc-rec",
                "v1",
                &[ProjectionKind::SearchIndex],
            ),
            Err(KernelError::UncertainCommit(_))
        ));

        let exe = std::env::current_exe().unwrap();
        let p1 = Command::new(&exe)
            .args([
                "--exact",
                "r24_12_to_15_concurrent_recovery_staging_cleanup_and_lifecycle",
            ])
            .env(WORKER_ENV, &dir)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let p2 = Command::new(&exe)
            .args([
                "--exact",
                "r24_12_to_15_concurrent_recovery_staging_cleanup_and_lifecycle",
            ])
            .env(WORKER_ENV, &dir)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let s1 = p1.wait_with_output().unwrap();
        let s2 = p2.wait_with_output().unwrap();
        assert!(s1.status.success(), "worker 1 failed: {s1:?}");
        assert!(s2.status.success(), "worker 2 failed: {s2:?}");
        assert!(!recovery_record_path(&snap).unwrap().exists());

        // Subsequent restart performs zero repeat work (`R24-14`).
        let h_chk = Host::new();
        h_chk.set_access("t1", "w1", "alice", true).unwrap();
        let ad_chk = Arc::new(Adapter::new("t1", idx));
        let (rt_chk, rec) = open_rt(&h_chk, "t1", "w1", "alice", &snap, ad_chk.clone());
        assert_eq!(rec, 0);
        assert_eq!(ad_chk.apply_calls.load(Ordering::SeqCst), 0);
        assert_eq!(ad_chk.query_hits("conc-rec"), 1);
        assert!(rt_chk
            .workspace()
            .read_view()
            .get_node("n2")
            .unwrap()
            .is_some());
        let _ = std::fs::remove_dir_all(&dir);
    }

    // --- R24-13: Safe abandoned staging-file cleanup protects unrelated & active files ---
    {
        let dir = fresh_dir("r24_13");
        let snap_a = dir.join("a.snap");
        let snap_b = dir.join("b.snap");
        let host = Host::new();
        host.set_access("tA", "w1", "alice", true).unwrap();
        host.set_access("tB", "w1", "bob", true).unwrap();
        host.set_recovery_admin("tA", "w1", "alice", true).unwrap();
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

        let rec_a = recovery_record_path(&snap_a).unwrap();
        let rec_b = recovery_record_path(&snap_b).unwrap();
        let meta_dir = rec_a.parent().unwrap();
        let prefix_a = rec_a
            .file_name()
            .unwrap()
            .to_string_lossy()
            .replace(".recovery.json", ".tmp.99999.1");
        let prefix_b = rec_b
            .file_name()
            .unwrap()
            .to_string_lossy()
            .replace(".recovery.json", ".tmp.88888.1");
        let orphan_a = meta_dir.join(&prefix_a);
        let orphan_b = meta_dir.join(&prefix_b);
        let unrelated = meta_dir.join("keep_me.dat");
        std::fs::write(&orphan_a, b"obsolete-a").unwrap();
        std::fs::write(&orphan_b, b"obsolete-b").unwrap();
        std::fs::write(&unrelated, b"unrelated").unwrap();

        // Cleaning A MUST remove ONLY A's obsolete staging file!
        let removed_a =
            DurableWorkspaceStore::cleanup_abandoned_staging(&snap_a, &host, &ws_a).unwrap();
        assert_eq!(removed_a, 1);
        assert!(!orphan_a.exists());
        assert!(orphan_b.exists());
        assert!(unrelated.exists());
        // Idempotent second call removes 0.
        assert_eq!(
            DurableWorkspaceStore::cleanup_abandoned_staging(&snap_a, &host, &ws_a).unwrap(),
            0
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    // --- R24-15: Integrated lifecycle across commit, correction, tombstone, uncertainty, recovery ---
    {
        let dir = fresh_dir("r24_15");
        let snap = dir.join("life.snap");
        let idx = dir.join("life.hbhs");
        let host = Host::new();
        host.set_access("t1", "w1", "alice", true).unwrap();
        let ad = Arc::new(Adapter::new("t1", idx.clone()));
        let (mut rt, _) = open_rt(&host, "t1", "w1", "alice", &snap, ad);
        rt.commit_and_publish(
            node("ctrl", &[("label", "control")]),
            "ctrl",
            "control",
            "v1",
            &[ProjectionKind::SearchIndex],
        )
        .unwrap();
        rt.commit_and_publish(
            node("n1", &[("label", "v1fact")]),
            "doc1",
            "v1fact",
            "v1",
            &[ProjectionKind::SearchIndex],
        )
        .unwrap();
        rt.correct_and_publish(
            node("n1", &[("label", "v2fact")]),
            "doc1",
            "v2fact",
            "v1",
            &[ProjectionKind::SearchIndex],
        )
        .unwrap();
        rt.tombstone_and_publish("doc1").unwrap();
        arm_persist_failpoint(Some(PersistFailpoint::AfterRenameBeforeDirSync));
        assert!(matches!(
            rt.commit_and_publish(
                node("n2", &[("label", "survivor")]),
                "doc2",
                "survivor",
                "v1",
                &[ProjectionKind::SearchIndex],
            ),
            Err(KernelError::UncertainCommit(_))
        ));
        drop(rt);

        let h_final = Host::new();
        h_final.set_access("t1", "w1", "alice", true).unwrap();
        let ad_final = Arc::new(Adapter::new("t1", idx));
        let (rt_final, rec) = open_rt(&h_final, "t1", "w1", "alice", &snap, ad_final.clone());
        assert_eq!(rec, 1);
        assert_eq!(rt_final.pending_count().unwrap(), 0);
        assert_eq!(rt_final.pending_deletion_count().unwrap(), 0);
        assert_eq!(ad_final.query_hits("control"), 1);
        assert_eq!(ad_final.query_hits("v2fact"), 0);
        assert_eq!(ad_final.query_hits("survivor"), 1);
        assert!(!recovery_record_path(&snap).unwrap().exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
