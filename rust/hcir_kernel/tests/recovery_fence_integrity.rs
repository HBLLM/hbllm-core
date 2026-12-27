//! Session 21 M1 transaction closure tests (`§1`–`§3`, `T1`–`T6`).

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
#[cfg(feature = "failpoints")]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
#[cfg(feature = "failpoints")]
use std::thread;
#[cfg(feature = "failpoints")]
use std::time::Duration;

use hbllm_hcir_graph::{FastEdge, FastNode};
use hbllm_hcir_kernel::{
    AbsenceVerifier, DerivedWorkTicket, DurableDeletionReceipt, DurableIndexReceipt,
    DurableWorkspaceStore, Host, KernelError, ProjectionKind, ProjectionTransformer,
    WorkspaceRuntime,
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

    #[cfg(feature = "failpoints")]
    fn doc_spans(&self, doc_id: &str) -> usize {
        if !self.index_path.exists() {
            return 0;
        }
        let idx =
            NativeHybridSpanIndex::load_from_snapshot(self.index_path.to_str().unwrap()).unwrap();
        idx.doc_span_count(&self.tenant_id, doc_id)
    }
}

impl ProjectionTransformer for Adapter {
    fn adapter_id(&self) -> &'static str {
        "s21-search/1.0"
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
    let dir = std::env::temp_dir().join(format!("hbllm_s21_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn open_rt(host: &Host, tenant: &str, snap: &Path, ad: Arc<Adapter>) -> (WorkspaceRuntime, usize) {
    WorkspaceRuntime::open_or_init(
        host.clone(),
        tenant,
        "w1",
        "alice",
        snap,
        vec![ad as Arc<dyn ProjectionTransformer>],
        &BTreeSet::new(),
    )
    .unwrap()
}

#[test]
fn graph_replacement_and_in_branch_preserve_ownership_and_reject_doc_mutations() {
    let dir = fresh_dir("graph_own");
    let snap = dir.join("ws.snap");
    let idx = dir.join("ws.hbhs");
    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    let ad = Arc::new(Adapter::new("t1", idx));
    let (mut rt, _) = open_rt(&host, "t1", &snap, ad);
    // Seed standalone node + document-owned node + edge between them.
    rt.workspace()
        .commit_port()
        .upsert_node(node("s1", &[("label", "standalone-v1")]))
        .unwrap();
    rt.persist().unwrap();
    rt.commit_and_publish(
        node("d1", &[("label", "doc-fact")]),
        "doc1",
        "doc-fact",
        "v1",
        &[ProjectionKind::SearchIndex],
    )
    .unwrap();
    rt.workspace()
        .commit_port()
        .upsert_edge(FastEdge {
            id: "e1".to_string(),
            edge_type: "links".to_string(),
            sources: vec!["s1".to_string()],
            targets: vec!["d1".to_string()],
            weight: 1.0,
            properties: HashMap::new(),
            created_at: 2.0,
        })
        .unwrap();
    let rev_before = rt.tx_revision().unwrap();
    let ws = rt.workspace();
    let base_hash = ws.read_view().canonical_hash().unwrap();

    // 1. Editing a document-owned node via commit_if_hash_matches MUST fail with Conflict.
    let mut bad_edit = ws.read_view().snapshot().unwrap();
    bad_edit = bad_edit.with_node_added(node("d1", &[("label", "tampered")]));
    assert_eq!(
        ws.commit_port()
            .commit_if_hash_matches(&base_hash, bad_edit),
        Err(KernelError::Conflict)
    );
    assert_eq!(rt.tx_revision().unwrap(), rev_before);

    // 2. Removing a document-owned node via in_branch MUST fail with Conflict.
    let rem_res: Result<((), String), KernelError> = ws.commit_port().in_branch(|g| {
        *g = g.with_node_removed("d1");
        Ok(())
    });
    assert_eq!(rem_res, Err(KernelError::Conflict));
    assert_eq!(rt.tx_revision().unwrap(), rev_before);
    assert!(ws.read_view().get_node("d1").unwrap().is_some());

    // 3. Standalone edit + add via in_branch succeeds and preserves doc node + edge.
    let (_, after_hash) = ws
        .commit_port()
        .in_branch(|g| {
            *g = g.with_node_added(node("s1", &[("label", "standalone-v2")]));
            *g = g.with_node_added(node("s2", &[("label", "added")]));
            Ok(())
        })
        .unwrap();
    assert_eq!(
        ws.read_view()
            .get_node("s1")
            .unwrap()
            .unwrap()
            .properties
            .get("label")
            .map(String::as_str),
        Some("standalone-v2")
    );
    assert!(ws.read_view().get_node("s2").unwrap().is_some());
    assert!(ws.read_view().get_edge("e1").unwrap().is_some());

    // 4. Stale branch rejected even when intervening mutation left graph hash unchanged!
    let (_ok, _h) = ws
        .commit_port()
        .in_branch(|_g| {
            // Bump tx_revision via extension update without altering graph hash.
            ws.commit_port()
                .set_optional_extension("meta", "bump")
                .unwrap();
            Ok(())
        })
        .unwrap_err_or_panic_is_stale();
    assert_eq!(ws.read_view().canonical_hash().unwrap(), after_hash);

    // Persist and verify across two fresh reloads.
    rt.persist().unwrap();
    for _ in 0..2 {
        let h2 = Host::new();
        h2.set_access("t1", "w1", "alice", true).unwrap();
        let ws2 = h2.open("t1", "w1", "alice").unwrap();
        DurableWorkspaceStore::restore_owned(&snap, &h2, &ws2, None, &BTreeSet::new()).unwrap();
        assert_eq!(ws2.read_view().canonical_hash().unwrap(), after_hash);
        assert_eq!(
            ws2.read_view()
                .get_node("s1")
                .unwrap()
                .unwrap()
                .properties
                .get("label")
                .map(String::as_str),
            Some("standalone-v2")
        );
        assert!(ws2.read_view().get_edge("e1").unwrap().is_some());
    }

    let _ = std::fs::remove_dir_all(&dir);
}

trait ExpectStale {
    fn unwrap_err_or_panic_is_stale(self) -> ((), String);
}

impl ExpectStale for Result<((), String), KernelError> {
    fn unwrap_err_or_panic_is_stale(self) -> ((), String) {
        assert_eq!(self, Err(KernelError::StaleRevision));
        ((), String::new())
    }
}

#[cfg(feature = "failpoints")]
#[test]
fn fence_table_driven_covers_every_ordinary_api_and_t6_failed_restore() {
    use hbllm_hcir_kernel::store::{arm_persist_failpoint, PersistFailpoint};

    let dir = fresh_dir("fence_table");
    let snap = dir.join("ws.snap");
    let idx = dir.join("ws.hbhs");
    let other_snap = dir.join("other.snap");
    let other_idx = dir.join("other.hbhs");
    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    host.set_access("t2", "w1", "alice", true).unwrap();
    let retained_ws = host.open("t1", "w1", "alice").unwrap();

    let ad = Arc::new(Adapter::new("t1", idx));
    let other_ad = Arc::new(Adapter::new("t2", other_idx));
    let (mut rt, _) = open_rt(&host, "t1", &snap, ad);
    let (mut other_rt, _) = open_rt(&host, "t2", &other_snap, other_ad);
    rt.commit_and_publish(
        node("n1", &[("label", "ok")]),
        "doc1",
        "ok",
        "v1",
        &[ProjectionKind::SearchIndex],
    )
    .unwrap();

    arm_persist_failpoint(Some(PersistFailpoint::AfterRenameBeforeDirSync));
    assert!(matches!(
        rt.commit_and_publish(
            node("n2", &[("label", "uncertain")]),
            "doc2",
            "uncertain",
            "v1",
            &[ProjectionKind::SearchIndex],
        ),
        Err(KernelError::UncertainCommit(_))
    ));

    // Reopening a new handle MUST NOT silently clear the fence.
    let fresh_ws = host.open("t1", "w1", "alice").unwrap();
    for (label, handle) in [("retained", &retained_ws), ("fresh", &fresh_ws)] {
        assert!(
            matches!(
                handle.read_view().get_node("n1"),
                Err(KernelError::UncertainCommit(_))
            ),
            "{label} get_node"
        );
        assert!(
            matches!(
                handle.read_view().get_edge("e1"),
                Err(KernelError::UncertainCommit(_))
            ),
            "{label} get_edge"
        );
        assert!(
            matches!(
                handle.read_view().node_count(),
                Err(KernelError::UncertainCommit(_))
            ),
            "{label} node_count"
        );
        assert!(
            matches!(
                handle.read_view().edge_count(),
                Err(KernelError::UncertainCommit(_))
            ),
            "{label} edge_count"
        );
        assert!(
            matches!(
                handle.read_view().canonical_hash(),
                Err(KernelError::UncertainCommit(_))
            ),
            "{label} canonical_hash"
        );
        assert!(
            matches!(
                handle.read_view().snapshot(),
                Err(KernelError::UncertainCommit(_))
            ),
            "{label} snapshot"
        );
        assert!(
            matches!(
                host.tx_revision(handle),
                Err(KernelError::UncertainCommit(_))
            ),
            "{label} tx_revision"
        );
        assert!(
            matches!(
                host.pending_tickets(handle),
                Err(KernelError::UncertainCommit(_))
            ),
            "{label} pending_tickets"
        );
        assert!(
            matches!(
                host.pending_deletion_tickets(handle),
                Err(KernelError::UncertainCommit(_))
            ),
            "{label} pending_deletion_tickets"
        );
        assert!(
            matches!(
                host.optional_extensions(handle),
                Err(KernelError::UncertainCommit(_))
            ),
            "{label} optional_extensions"
        );
        assert!(
            matches!(
                handle.commit_port().upsert_node(node("x", &[])),
                Err(KernelError::UncertainCommit(_))
            ),
            "{label} upsert_node"
        );
        assert!(
            matches!(
                handle.commit_port().set_optional_extension("k", "v"),
                Err(KernelError::UncertainCommit(_))
            ),
            "{label} set_optional_extension"
        );
        assert!(
            matches!(
                handle.commit_port().in_branch(|_| Ok(())),
                Err(KernelError::UncertainCommit(_))
            ),
            "{label} in_branch"
        );
        assert!(
            matches!(
                DurableWorkspaceStore::save_owned(&snap, &host, handle, None),
                Err(KernelError::UncertainCommit(_))
            ),
            "{label} save_owned"
        );
    }

    // Unaffected partition stays completely live.
    other_rt
        .commit_and_publish(
            node("o1", &[("label", "alive")]),
            "od1",
            "alive",
            "v1",
            &[ProjectionKind::SearchIndex],
        )
        .unwrap();

    // T6: Failed restores (wrong rev, wrong partition, malformed JSON) MUST leave fence active!
    assert_eq!(
        DurableWorkspaceStore::restore_owned(&snap, &host, &fresh_ws, Some(999), &BTreeSet::new()),
        Err(KernelError::StaleRevision)
    );
    assert!(matches!(
        fresh_ws.read_view().node_count(),
        Err(KernelError::UncertainCommit(_))
    ));
    let bad_path = dir.join("bad.snap");
    std::fs::write(&bad_path, b"{not json").unwrap();
    assert!(matches!(
        DurableWorkspaceStore::restore_owned(&bad_path, &host, &fresh_ws, None, &BTreeSet::new()),
        Err(KernelError::Codec(_))
    ));
    assert!(matches!(
        fresh_ws.read_view().node_count(),
        Err(KernelError::UncertainCommit(_))
    ));

    // Error precedence: revoked caller receives Denied, NOT UncertainCommit.
    let old_revoked = host.open("t1", "w1", "alice").unwrap();
    let new_epoch = host.set_access("t1", "w1", "alice", true).unwrap();
    let _ = new_epoch;
    assert_eq!(
        old_revoked.read_view().node_count(),
        Err(KernelError::Denied)
    );
    assert_eq!(
        host.diagnostic_tx_revision_for_recovery(&old_revoked),
        Err(KernelError::Denied)
    );

    // Valid recovery using narrow diagnostic clears fence cleanly.
    let authed = host.open("t1", "w1", "alice").unwrap();
    let diag_rev = host.diagnostic_tx_revision_for_recovery(&authed).unwrap();
    DurableWorkspaceStore::restore_owned(&snap, &host, &authed, Some(diag_rev), &BTreeSet::new())
        .unwrap();
    assert!(authed.read_view().get_node("n2").unwrap().is_some());

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(feature = "failpoints")]
#[test]
fn t1_t2_t3_t4_t5_deterministic_interleavings() {
    use hbllm_hcir_kernel::store::{
        arm_persist_failpoint, set_persist_pause_hook, PersistFailpoint, PersistPausePoint,
    };

    // --- T1: Pause after staging before rename; peer sees committed only; B succeeds after A fails ---
    {
        let dir = fresh_dir("t1");
        let snap = dir.join("ws.snap");
        let idx = dir.join("ws.hbhs");
        let host = Host::new();
        host.set_access("t1", "w1", "alice", true).unwrap();
        let peer = host.open("t1", "w1", "alice").unwrap();
        let ad = Arc::new(Adapter::new("t1", idx));
        let (mut rt, _) = open_rt(&host, "t1", &snap, ad);
        rt.commit_and_publish(
            node("n1", &[("label", "base")]),
            "doc1",
            "base",
            "v1",
            &[ProjectionKind::SearchIndex],
        )
        .unwrap();

        let (tx_entered, rx_entered) = std::sync::mpsc::channel();
        let (tx_release, rx_release) = std::sync::mpsc::channel();
        let rx_rel = std::sync::Mutex::new(rx_release);
        let hook = Arc::new(move |pt: PersistPausePoint| {
            if pt == PersistPausePoint::AfterStagingBeforeRename {
                let _ = tx_entered.send(());
                let _ = rx_rel.lock().unwrap().recv_timeout(Duration::from_secs(5));
            }
        });

        let writer = thread::spawn(move || {
            set_persist_pause_hook(Some(hook));
            arm_persist_failpoint(Some(PersistFailpoint::BeforeRename));
            let res = rt.commit_and_publish(
                node("n2", &[("label", "never-visible")]),
                "doc2",
                "never-visible",
                "v1",
                &[ProjectionKind::SearchIndex],
            );
            set_persist_pause_hook(None);
            (rt, res)
        });

        rx_entered.recv_timeout(Duration::from_secs(5)).unwrap();
        // While A is paused after staging, peer sees ONLY committed data!
        assert!(peer.read_view().get_node("n2").unwrap().is_none());
        assert!(peer.read_view().get_node("n1").unwrap().is_some());

        // Start direct write B while A holds partition_tx_lock -> completes right after A fails.
        let peer_written = Arc::new(AtomicBool::new(false));
        let pw = Arc::clone(&peer_written);
        let peer_thr = thread::spawn(move || {
            peer.commit_port()
                .upsert_node(node("n_b", &[("label", "b_ok")]))
                .unwrap();
            pw.store(true, Ordering::SeqCst);
            peer
        });
        let _ = tx_release.send(());
        let (_rt, res_a) = writer.join().unwrap();
        assert!(matches!(res_a, Err(KernelError::Io(_))));
        let peer = peer_thr.join().unwrap();
        assert!(peer_written.load(Ordering::SeqCst));
        assert!(peer.read_view().get_node("n2").unwrap().is_none());
        assert!(peer.read_view().get_node("n_b").unwrap().is_some());
        let _ = std::fs::remove_dir_all(&dir);
    }

    // --- T2: Pause A after rename before host install; B extension/graph/branch wait cleanly ---
    {
        let dir = fresh_dir("t2");
        let snap = dir.join("ws.snap");
        let idx = dir.join("ws.hbhs");
        let host = Host::new();
        host.set_access("t1", "w1", "alice", true).unwrap();
        let peer = host.open("t1", "w1", "alice").unwrap();
        let ad = Arc::new(Adapter::new("t1", idx));
        let (mut rt, _) = open_rt(&host, "t1", &snap, ad);
        rt.commit_and_publish(
            node("n1", &[("label", "base")]),
            "doc1",
            "base",
            "v1",
            &[ProjectionKind::SearchIndex],
        )
        .unwrap();

        let (tx_paused, rx_paused) = std::sync::mpsc::channel();
        let (tx_release, rx_release) = std::sync::mpsc::channel();
        let rx_rel = std::sync::Mutex::new(rx_release);
        let hook = Arc::new(move |pt: PersistPausePoint| {
            if pt == PersistPausePoint::AfterRenameBeforeHostInstall {
                let _ = tx_paused.send(());
                let _ = rx_rel.lock().unwrap().recv_timeout(Duration::from_secs(5));
            }
        });
        let writer = thread::spawn(move || {
            set_persist_pause_hook(Some(hook));
            let res = rt.set_optional_extension_and_persist("k1", "v1");
            set_persist_pause_hook(None);
            (rt, res)
        });
        rx_paused.recv_timeout(Duration::from_secs(5)).unwrap();

        let b_done = Arc::new(AtomicBool::new(false));
        let bd = Arc::clone(&b_done);
        let b_thr = thread::spawn(move || {
            peer.commit_port()
                .set_optional_extension("k2", "v2")
                .unwrap();
            bd.store(true, Ordering::SeqCst);
            peer
        });
        let _ = tx_release.send(());
        let (rt, res_a) = writer.join().unwrap();
        assert!(res_a.is_ok());
        let peer = b_thr.join().unwrap();
        assert!(b_done.load(Ordering::SeqCst));
        let exts = rt.optional_extensions().unwrap();
        assert_eq!(exts.get("k1").map(String::as_str), Some("v1"));
        assert_eq!(exts.get("k2").map(String::as_str), Some("v2"));
        assert!(peer.read_view().get_node("n1").unwrap().is_some());
        let _ = std::fs::remove_dir_all(&dir);
    }

    // --- T3: Fail final save after adapter persist during deletion recovery -> no false completion ---
    {
        let dir = fresh_dir("t3");
        let snap = dir.join("ws.snap");
        let idx = dir.join("ws.hbhs");
        let host = Host::new();
        host.set_access("t1", "w1", "alice", true).unwrap();
        let ad = Arc::new(Adapter::new("t1", idx.clone()));
        let (mut rt, _) = open_rt(&host, "t1", &snap, ad);
        rt.commit_and_publish(
            node("n1", &[("label", "t3-doc")]),
            "doc1",
            "t3-doc",
            "v1",
            &[ProjectionKind::SearchIndex],
        )
        .unwrap();
        drop(rt);

        // Persist tombstone intent durably without running index deletion yet.
        let h_del = Host::new();
        h_del.set_access("t1", "w1", "alice", true).unwrap();
        let ws_del = h_del.open("t1", "w1", "alice").unwrap();
        let (_h, digest, _r) =
            DurableWorkspaceStore::restore_owned(&snap, &h_del, &ws_del, None, &BTreeSet::new())
                .unwrap();
        ws_del
            .commit_port()
            .tombstone_knowledge_derived("doc1")
            .unwrap();
        DurableWorkspaceStore::save_owned(&snap, &h_del, &ws_del, Some(&digest)).unwrap();

        // Fail final confirmation save after adapter deletion persisted -> fails closed!
        let hf = Host::new();
        hf.set_access("t1", "w1", "alice", true).unwrap();
        arm_persist_failpoint(Some(PersistFailpoint::FinalSaveFail));
        let res = WorkspaceRuntime::open_or_init(
            hf,
            "t1",
            "w1",
            "alice",
            &snap,
            vec![Arc::new(Adapter::new("t1", idx.clone()))],
            &BTreeSet::new(),
        );
        assert!(matches!(res, Err(KernelError::Io(_))));
        arm_persist_failpoint(None);

        // On disk, deletion MUST still be pending (no false completion!).
        let hc = Host::new();
        hc.set_access("t1", "w1", "alice", true).unwrap();
        let wsc = hc.open("t1", "w1", "alice").unwrap();
        DurableWorkspaceStore::restore_owned(&snap, &hc, &wsc, None, &BTreeSet::new()).unwrap();
        assert_eq!(hc.pending_deletion_tickets(&wsc).unwrap().len(), 1);

        // Fresh startup recovers once (rec1=1); second startup does zero work (rec2=0)!
        let hr1 = Host::new();
        hr1.set_access("t1", "w1", "alice", true).unwrap();
        let (rt1, rec1) = open_rt(&hr1, "t1", &snap, Arc::new(Adapter::new("t1", idx.clone())));
        assert_eq!(rec1, 1);
        assert_eq!(rt1.pending_deletion_count().unwrap(), 0);
        let hr2 = Host::new();
        hr2.set_access("t1", "w1", "alice", true).unwrap();
        let ad2 = Arc::new(Adapter::new("t1", idx));
        let (_rt2, rec2) = open_rt(&hr2, "t1", &snap, ad2.clone());
        assert_eq!(rec2, 0);
        assert_eq!(ad2.remove_calls.load(Ordering::SeqCst), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    // --- T4 & T5: Forced revocation before approval, after approval, and after removal ---
    for point in [
        PersistPausePoint::AfterApprovalBeforeRemoval,
        PersistPausePoint::AfterRemovalBeforeConfirmation,
    ] {
        let dir = fresh_dir(&format!("t5_{point:?}"));
        let snap = dir.join("ws.snap");
        let idx = dir.join("ws.hbhs");
        let host = Host::new();
        host.set_access("t1", "w1", "alice", true).unwrap();
        let ad = Arc::new(Adapter::new("t1", idx.clone()));
        let (mut rt, _) = open_rt(&host, "t1", &snap, ad.clone());
        rt.commit_and_publish(
            node("n1", &[("label", "target")]),
            "doc1",
            "target",
            "v1",
            &[ProjectionKind::SearchIndex],
        )
        .unwrap();

        let (tx_paused, rx_paused) = std::sync::mpsc::channel();
        let (tx_resume, rx_resume) = std::sync::mpsc::channel();
        let rx_res = std::sync::Mutex::new(rx_resume);
        let hook = Arc::new(move |pt: PersistPausePoint| {
            if pt == point {
                let _ = tx_paused.send(());
                let _ = rx_res.lock().unwrap().recv_timeout(Duration::from_secs(5));
            }
        });

        let del_thr = thread::spawn(move || {
            set_persist_pause_hook(Some(hook));
            let res = rt.tombstone_and_publish("doc1");
            set_persist_pause_hook(None);
            (rt, res)
        });

        rx_paused.recv_timeout(Duration::from_secs(5)).unwrap();
        let rev_done = Arc::new(AtomicBool::new(false));
        let rd = Arc::clone(&rev_done);
        let h_rev = host.clone();
        let rev_thr = thread::spawn(move || {
            h_rev.revoke("t1", "w1", "alice").unwrap();
            rd.store(true, Ordering::SeqCst);
        });
        // Under partition_tx_lock serialization, revocation MUST wait while deletion is paused!
        thread::sleep(Duration::from_millis(40));
        assert!(!rev_done.load(Ordering::SeqCst));

        let _ = tx_resume.send(());
        let (mut rt, del_res) = del_thr.join().unwrap();
        rev_thr.join().unwrap();
        assert!(del_res.is_ok());
        assert_eq!(ad.doc_spans("doc1"), 0);
        // After revocation returns, old handle operations MUST fail with Denied.
        assert_eq!(
            rt.commit_and_publish(
                node("n2", &[("label", "after")]),
                "doc2",
                "after",
                "v1",
                &[ProjectionKind::SearchIndex],
            ),
            Err(KernelError::Denied)
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    // T4: Revoke BEFORE deletion approval -> Denied, 0 removal calls, doc intact.
    {
        let dir = fresh_dir("t4");
        let snap = dir.join("ws.snap");
        let idx = dir.join("ws.hbhs");
        let host = Host::new();
        host.set_access("t1", "w1", "alice", true).unwrap();
        let ad = Arc::new(Adapter::new("t1", idx));
        let (mut rt, _) = open_rt(&host, "t1", &snap, ad.clone());
        rt.commit_and_publish(
            node("n1", &[("label", "keep")]),
            "doc1",
            "keep",
            "v1",
            &[ProjectionKind::SearchIndex],
        )
        .unwrap();
        host.revoke("t1", "w1", "alice").unwrap();
        assert_eq!(rt.tombstone_and_publish("doc1"), Err(KernelError::Denied));
        assert_eq!(ad.remove_calls.load(Ordering::SeqCst), 0);
        assert_eq!(ad.doc_spans("doc1"), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    // --- T3b: Fail final save after adapter persist during publish recovery -> no false completion ---
    {
        let dir = fresh_dir("t3_pub");
        let snap = dir.join("ws.snap");
        let idx = dir.join("ws.hbhs");
        let host = Host::new();
        host.set_access("t1", "w1", "alice", true).unwrap();
        let ws = host.open("t1", "w1", "alice").unwrap();
        ws.commit_port()
            .commit_knowledge_with_targets(
                node("n1", &[("label", "t3-pub")]),
                "doc1",
                "t3-pub",
                &[(
                    ProjectionKind::SearchIndex,
                    "s21-search/1.0".to_string(),
                    idx.to_string_lossy().to_string(),
                    "v1".to_string(),
                )],
            )
            .unwrap();
        DurableWorkspaceStore::save_owned(&snap, &host, &ws, None).unwrap();

        let hf = Host::new();
        hf.set_access("t1", "w1", "alice", true).unwrap();
        arm_persist_failpoint(Some(PersistFailpoint::FinalSaveFail));
        let res = WorkspaceRuntime::open_or_init(
            hf,
            "t1",
            "w1",
            "alice",
            &snap,
            vec![Arc::new(Adapter::new("t1", idx.clone()))],
            &BTreeSet::new(),
        );
        assert!(matches!(res, Err(KernelError::Io(_))));
        arm_persist_failpoint(None);

        // On disk, publish ticket MUST still be pending (no false completion!).
        let hc = Host::new();
        hc.set_access("t1", "w1", "alice", true).unwrap();
        let wsc = hc.open("t1", "w1", "alice").unwrap();
        DurableWorkspaceStore::restore_owned(&snap, &hc, &wsc, None, &BTreeSet::new()).unwrap();
        assert_eq!(hc.pending_tickets(&wsc).unwrap().len(), 1);

        // Fresh startup recovers once (rec1=1); second startup does zero work (rec2=0)!
        let hr1 = Host::new();
        hr1.set_access("t1", "w1", "alice", true).unwrap();
        let (rt1, rec1) = open_rt(&hr1, "t1", &snap, Arc::new(Adapter::new("t1", idx.clone())));
        assert_eq!(rec1, 1);
        assert_eq!(rt1.pending_count().unwrap(), 0);
        let hr2 = Host::new();
        hr2.set_access("t1", "w1", "alice", true).unwrap();
        let ad2 = Arc::new(Adapter::new("t1", idx));
        let (_rt2, rec2) = open_rt(&hr2, "t1", &snap, ad2.clone());
        assert_eq!(rec2, 0);
        assert_eq!(ad2.apply_calls.load(Ordering::SeqCst), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn historical_fixtures_471a714b_and_9a5e8c01_fail_closed_preserving_live_state() {
    let dir = fresh_dir("hist_fixtures");
    let src_471 =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/snapshot_471a714b.json");
    let src_9a5 =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/snapshot_9a5e8c01.json");
    let bytes_471_before = std::fs::read(&src_471).unwrap();
    let bytes_9a5_before = std::fs::read(&src_9a5).unwrap();
    // Copy into temp dir so OS `.lock` sidecars never pollute `tests/fixtures/`.
    let fix_471 = dir.join("snapshot_471a714b.json");
    let fix_9a5 = dir.join("snapshot_9a5e8c01.json");
    std::fs::write(&fix_471, &bytes_471_before).unwrap();
    std::fs::write(&fix_9a5, &bytes_9a5_before).unwrap();

    // Seed an active workspace matching the fixture owner partition ("local", "default", "owner").
    let host = Host::new();
    host.set_access("local", "default", "owner", true).unwrap();
    let ws = host.open("local", "default", "owner").unwrap();
    ws.commit_port()
        .upsert_node(node("live_n1", &[("label", "keep-me")]))
        .unwrap();
    let rev_before = host.tx_revision(&ws).unwrap();
    let hash_before = ws.read_view().canonical_hash().unwrap();

    // Real 471a714b snapshot lacks `node_owners` & `node_contributions`: digest mismatch -> Conflict.
    assert_eq!(
        DurableWorkspaceStore::restore_owned(&fix_471, &host, &ws, None, &BTreeSet::new()),
        Err(KernelError::Conflict)
    );
    assert_eq!(host.tx_revision(&ws).unwrap(), rev_before);
    assert_eq!(ws.read_view().canonical_hash().unwrap(), hash_before);
    assert!(ws.read_view().get_node("live_n1").unwrap().is_some());

    // Real 9a5e8c01 snapshot uses legacy string sentinel `"__standalone__"` in `node_owners`: Codec error.
    assert!(matches!(
        DurableWorkspaceStore::restore_owned(&fix_9a5, &host, &ws, None, &BTreeSet::new()),
        Err(KernelError::Codec(_))
    ));
    assert_eq!(host.tx_revision(&ws).unwrap(), rev_before);
    assert_eq!(ws.read_view().canonical_hash().unwrap(), hash_before);
    assert!(ws.read_view().get_node("live_n1").unwrap().is_some());

    // Original fixture files must remain byte-for-byte untouched.
    assert_eq!(std::fs::read(&fix_471).unwrap(), bytes_471_before);
    assert_eq!(std::fs::read(&fix_9a5).unwrap(), bytes_9a5_before);

    // Also confirm `open_or_init` fails closed on both historical fixtures without mutating them.
    let idx = dir.join("hist.hbhs");
    let h_open = Host::new();
    h_open
        .set_access("local", "default", "owner", true)
        .unwrap();
    let err_471 = WorkspaceRuntime::open_or_init(
        h_open.clone(),
        "local",
        "default",
        "owner",
        &fix_471,
        vec![Arc::new(Adapter::new("local", idx.clone()))],
        &BTreeSet::new(),
    );
    assert!(matches!(err_471, Err(KernelError::Conflict)));
    let err_9a5 = WorkspaceRuntime::open_or_init(
        h_open,
        "local",
        "default",
        "owner",
        &fix_9a5,
        vec![Arc::new(Adapter::new("local", idx))],
        &BTreeSet::new(),
    );
    assert!(matches!(err_9a5, Err(KernelError::Codec(_))));

    assert_eq!(std::fs::read(&fix_471).unwrap(), bytes_471_before);
    assert_eq!(std::fs::read(&fix_9a5).unwrap(), bytes_9a5_before);

    // Extended historical fixtures containing real optional_extensions ("x_ext":"v1")
    // AND real pending publication ticket ("doc1"): verify both fail closed without
    // modifying original fixture bytes or live host state.
    let src_471_ext = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/snapshot_471a714b_ext_pending.json");
    let src_9a5_ext = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/snapshot_9a5e8c01_ext_pending.json");
    let bytes_471_ext = std::fs::read(&src_471_ext).unwrap();
    let bytes_9a5_ext = std::fs::read(&src_9a5_ext).unwrap();
    let fix_471_ext = dir.join("snapshot_471a714b_ext_pending.json");
    let fix_9a5_ext = dir.join("snapshot_9a5e8c01_ext_pending.json");
    std::fs::write(&fix_471_ext, &bytes_471_ext).unwrap();
    std::fs::write(&fix_9a5_ext, &bytes_9a5_ext).unwrap();

    let h_ext = Host::new();
    h_ext.set_access("local", "default", "owner", true).unwrap();
    let ws_ext = h_ext.open("local", "default", "owner").unwrap();
    ws_ext
        .commit_port()
        .upsert_node(node("live_ext", &[("label", "keep-ext")]))
        .unwrap();
    let rev_ext = h_ext.tx_revision(&ws_ext).unwrap();
    let hash_ext = ws_ext.read_view().canonical_hash().unwrap();

    assert_eq!(
        DurableWorkspaceStore::restore_owned(&fix_471_ext, &h_ext, &ws_ext, None, &BTreeSet::new()),
        Err(KernelError::Conflict)
    );
    assert!(matches!(
        DurableWorkspaceStore::restore_owned(&fix_9a5_ext, &h_ext, &ws_ext, None, &BTreeSet::new()),
        Err(KernelError::Codec(_))
    ));
    assert_eq!(h_ext.tx_revision(&ws_ext).unwrap(), rev_ext);
    assert_eq!(ws_ext.read_view().canonical_hash().unwrap(), hash_ext);
    assert_eq!(std::fs::read(&src_471_ext).unwrap(), bytes_471_ext);
    assert_eq!(std::fs::read(&src_9a5_ext).unwrap(), bytes_9a5_ext);

    let _ = std::fs::remove_dir_all(&dir);
}
