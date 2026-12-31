//! Session 22 M1 snapshot ownership, fencing, recovery (`R1`–`R6`), and interleaving (`T1`–`T6`) suite.

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use hbllm_hcir_graph::FastNode;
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
    fail_on_apply_doc: Option<String>,
    fail_on_remove_doc: Option<String>,
}

impl Adapter {
    fn new(tenant_id: &str, index_path: PathBuf) -> Self {
        Self {
            tenant_id: tenant_id.to_string(),
            index_path,
            apply_calls: AtomicUsize::new(0),
            remove_calls: AtomicUsize::new(0),
            fail_on_apply_doc: None,
            fail_on_remove_doc: None,
        }
    }

    #[allow(dead_code)]
    fn doc_spans(&self, doc_id: &str) -> usize {
        if !self.index_path.exists() {
            return 0;
        }
        let idx =
            NativeHybridSpanIndex::load_from_snapshot(self.index_path.to_str().unwrap()).unwrap();
        idx.doc_span_count(&self.tenant_id, doc_id)
    }

    #[allow(dead_code)]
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
        "s22-search/1.0"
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
        if self.fail_on_apply_doc.as_deref() == Some(ticket.doc_id.as_str()) {
            return Err(KernelError::Io("injected adapter apply error".into()));
        }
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
        if self.fail_on_remove_doc.as_deref() == Some(ticket.doc_id.as_str()) {
            return Err(KernelError::Io("injected adapter remove error".into()));
        }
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
    let dir = std::env::temp_dir().join(format!("hbllm_s22_{name}_{}", std::process::id()));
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

/// Mutate a `PersistedSnapshot` body (pretty or compact JSON) in place while preserving struct
/// field declaration order and recomputing the exact compact `blake3` `payload_digest`.
fn mutate_and_rehash_snapshot(raw_bytes: &[u8], from: &str, to: &str) -> (Vec<u8>, String) {
    let text = std::str::from_utf8(raw_bytes).unwrap();
    let (start, end) = if let Some(p) = text.find("\"body\": ") {
        (
            p + "\"body\": ".len(),
            text.rfind(",\n  \"payload_digest\":").unwrap(),
        )
    } else {
        (
            text.find("\"body\":").unwrap() + "\"body\":".len(),
            text.rfind(",\"payload_digest\":").unwrap(),
        )
    };
    let body_raw = &text[start..end];
    let mutated_raw = body_raw.replace(from, to);
    assert_ne!(mutated_raw, body_raw, "pattern `{from}` not found");
    let mut compact = String::with_capacity(mutated_raw.len());
    let mut in_str = false;
    let mut esc = false;
    for ch in mutated_raw.chars() {
        if in_str {
            compact.push(ch);
            if esc {
                esc = false;
            } else if ch == '\\' {
                esc = true;
            } else if ch == '"' {
                in_str = false;
            }
        } else if !ch.is_whitespace() {
            if ch == '"' {
                in_str = true;
            }
            compact.push(ch);
        }
    }
    let new_digest = blake3::hash(compact.as_bytes()).to_hex().to_string();
    let (digest_pos, suffix) = if let Some(p) = text.rfind("\"payload_digest\": \"") {
        (p + "\"payload_digest\": \"".len(), "\"\n}")
    } else {
        (
            text.rfind("\"payload_digest\":\"").unwrap() + "\"payload_digest\":\"".len(),
            "\"}",
        )
    };
    let out = format!(
        "{}{}{}{new_digest}{suffix}",
        &text[..start],
        mutated_raw,
        &text[end..digest_pos]
    );
    (out.into_bytes(), new_digest)
}

/// M1-21-01: B must NEVER overwrite A's snapshot even with A's exact current digest.
#[test]
fn m1_21_01_rejects_foreign_snapshot_tampered_body_and_invalid_schema() {
    let dir = fresh_dir("m1_21_01");
    let snap_a = dir.join("a.snap");
    let idx_a = dir.join("a.hbhs");
    let host = Host::new();
    host.set_access("tA", "w1", "alice", true).unwrap();
    host.set_access("tB", "w1", "bob", true).unwrap();
    host.set_access("tA", "w2", "alice", true).unwrap();
    host.set_access("tA", "w1", "charlie", true).unwrap();

    let ad_a = Arc::new(Adapter::new("tA", idx_a));
    let (mut rt_a, _) = open_rt(&host, "tA", "w1", "alice", &snap_a, ad_a.clone());
    rt_a.commit_and_publish(
        node("nA", &[("label", "secret-A")]),
        "docA",
        "secret-A",
        "v1",
        &[ProjectionKind::SearchIndex],
    )
    .unwrap();
    let bytes_a = std::fs::read(&snap_a).unwrap();
    let digest_a = DurableWorkspaceStore::peek_disk_digest(&snap_a).unwrap();
    let rev_a = rt_a.tx_revision().unwrap();
    let applies_a = ad_a.apply_calls.load(Ordering::SeqCst);

    // 1. Different tenant B with A's exact digest MUST be rejected with Denied.
    let ws_b = host.open("tB", "w1", "bob").unwrap();
    ws_b.commit_port()
        .upsert_node(node("nB", &[("label", "evil-B")]))
        .unwrap();
    assert_eq!(
        DurableWorkspaceStore::save_owned(&snap_a, &host, &ws_b, Some(&digest_a)),
        Err(KernelError::Denied)
    );
    // 2. Same tenant, different workspace MUST be rejected with Denied.
    let ws_a2 = host.open("tA", "w2", "alice").unwrap();
    ws_a2
        .commit_port()
        .upsert_node(node("nA2", &[("label", "other-ws")]))
        .unwrap();
    assert_eq!(
        DurableWorkspaceStore::save_owned(&snap_a, &host, &ws_a2, Some(&digest_a)),
        Err(KernelError::Denied)
    );
    // 3. Same tenant/workspace, wrong principal MUST be rejected with Denied.
    let ws_charlie = host.open("tA", "w1", "charlie").unwrap();
    ws_charlie
        .commit_port()
        .upsert_node(node("nC", &[("label", "other-principal")]))
        .unwrap();
    assert_eq!(
        DurableWorkspaceStore::save_owned(&snap_a, &host, &ws_charlie, Some(&digest_a)),
        Err(KernelError::Denied)
    );
    assert_eq!(std::fs::read(&snap_a).unwrap(), bytes_a);
    assert_eq!(rt_a.tx_revision().unwrap(), rev_a);
    assert_eq!(ad_a.apply_calls.load(Ordering::SeqCst), applies_a);

    // 4. Stale digest rejected with StaleRevision.
    assert_eq!(
        DurableWorkspaceStore::save_owned(
            &snap_a,
            &host,
            rt_a.workspace(),
            Some("0000000000000000000000000000000000000000000000000000000000000000")
        ),
        Err(KernelError::StaleRevision)
    );
    // 5. Existing file when creation expected (None) rejected with StaleRevision.
    assert_eq!(
        DurableWorkspaceStore::save_owned(&snap_a, &host, rt_a.workspace(), None),
        Err(KernelError::StaleRevision)
    );
    // 6. Missing file when replacement expected (Some) rejected with StaleRevision.
    let missing = dir.join("missing.snap");
    assert_eq!(
        DurableWorkspaceStore::save_owned(&missing, &host, rt_a.workspace(), Some(&digest_a)),
        Err(KernelError::StaleRevision)
    );
    // 7. Modified body retaining old payload_digest MUST be rejected with Conflict!
    let tampered_path = dir.join("tampered.snap");
    let mut val: serde_json::Value = serde_json::from_slice(&bytes_a).unwrap();
    val["body"]["graph"]["nodes"][0]["properties"]["label"] = serde_json::json!("TAMPERED");
    std::fs::write(&tampered_path, serde_json::to_vec(&val).unwrap()).unwrap();
    assert_eq!(
        DurableWorkspaceStore::save_owned(&tampered_path, &host, rt_a.workspace(), Some(&digest_a)),
        Err(KernelError::Conflict)
    );
    // 8. Unsupported schema version on disk (with VALID recomputed digest!) MUST return UnsupportedSchema!
    let bad_schema = dir.join("bad_schema.snap");
    let (bad_bytes, bad_digest) =
        mutate_and_rehash_snapshot(&bytes_a, "\"hcir-schema/1.0\"", "\"hcir-schema/99.0\"");
    std::fs::write(&bad_schema, bad_bytes).unwrap();
    let res_schema =
        DurableWorkspaceStore::save_owned(&bad_schema, &host, rt_a.workspace(), Some(&bad_digest));
    assert!(matches!(res_schema, Err(KernelError::UnsupportedSchema(_))));

    // 9. Valid first creation and valid same-owner replacement succeed; A reopens intact.
    let new_snap = dir.join("new_a.snap");
    let (_h1, d1) =
        DurableWorkspaceStore::save_owned(&new_snap, &host, rt_a.workspace(), None).unwrap();
    let (_h2, _d2) =
        DurableWorkspaceStore::save_owned(&new_snap, &host, rt_a.workspace(), Some(&d1)).unwrap();
    let h_reopen = Host::new();
    h_reopen.set_access("tA", "w1", "alice", true).unwrap();
    let (_rt_reopen, rec) = open_rt(&h_reopen, "tA", "w1", "alice", &snap_a, ad_a);
    assert_eq!(rec, 0);
    assert_eq!(std::fs::read(&snap_a).unwrap(), bytes_a);

    let _ = std::fs::remove_dir_all(&dir);
}

/// M1-21-02: Direct `save_owned` hitting `AfterRenameBeforeDirSync` MUST fence the partition.
#[cfg(feature = "failpoints")]
#[test]
fn m1_21_02_direct_save_owned_fences_partition_and_pre_rename_does_not() {
    use hbllm_hcir_kernel::store::{arm_persist_failpoint, PersistFailpoint};

    let dir = fresh_dir("m1_21_02");
    let snap = dir.join("ws.snap");
    let other_snap = dir.join("other.snap");
    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    host.set_access("t2", "w1", "alice", true).unwrap();
    let ws1 = host.open("t1", "w1", "alice").unwrap();
    let ws_other = host.open("t2", "w1", "alice").unwrap();
    ws1.commit_port()
        .upsert_node(node("n1", &[("label", "base")]))
        .unwrap();
    let (_h0, d0) = DurableWorkspaceStore::save_owned(&snap, &host, &ws1, None).unwrap();

    // BeforeRename failure MUST NOT fence the partition.
    ws1.commit_port()
        .upsert_node(node("n_pre", &[("label", "pre")]))
        .unwrap();
    arm_persist_failpoint(Some(PersistFailpoint::BeforeRename));
    assert!(matches!(
        DurableWorkspaceStore::save_owned(&snap, &host, &ws1, Some(&d0)),
        Err(KernelError::Io(_))
    ));
    assert!(ws1.read_view().get_node("n_pre").unwrap().is_some());

    // AfterRenameBeforeDirSync on DIRECT save_owned MUST fence ALL handles (retained + new).
    arm_persist_failpoint(Some(PersistFailpoint::AfterRenameBeforeDirSync));
    assert!(matches!(
        DurableWorkspaceStore::save_owned(&snap, &host, &ws1, Some(&d0)),
        Err(KernelError::UncertainCommit(_))
    ));
    let ws1_new = host.open("t1", "w1", "alice").unwrap();
    for handle in [&ws1, &ws1_new] {
        assert!(matches!(
            handle.read_view().get_node("n1"),
            Err(KernelError::UncertainCommit(_))
        ));
        assert!(matches!(
            handle.read_view().node_count(),
            Err(KernelError::UncertainCommit(_))
        ));
        assert!(matches!(
            handle.commit_port().upsert_node(node("x", &[])),
            Err(KernelError::UncertainCommit(_))
        ));
        assert!(matches!(
            DurableWorkspaceStore::save_owned(&snap, &host, handle, Some(&d0)),
            Err(KernelError::UncertainCommit(_))
        ));
    }
    // Unrelated partition stays live.
    ws_other
        .commit_port()
        .upsert_node(node("o1", &[("label", "alive")]))
        .unwrap();
    DurableWorkspaceStore::save_owned(&other_snap, &host, &ws_other, None).unwrap();

    // Verify recovery clears fence and next normal save survives.
    let diag_rev = host.diagnostic_tx_revision_for_recovery(&ws1_new).unwrap();
    let (_hr, dr, _rr) = DurableWorkspaceStore::restore_owned(
        &snap,
        &host,
        &ws1_new,
        Some(diag_rev),
        &BTreeSet::new(),
    )
    .unwrap();
    ws1_new
        .commit_port()
        .upsert_node(node("n_after", &[("label", "post-recovery")]))
        .unwrap();
    DurableWorkspaceStore::save_owned(&snap, &host, &ws1_new, Some(&dr)).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

/// M1-21-03 (R1–R6): Fenced recovery accepts ONLY trusted authoritative state / proven successor.
#[cfg(feature = "failpoints")]
#[test]
fn m1_21_03_recovery_matrix_r1_to_r6() {
    use hbllm_hcir_kernel::store::{arm_persist_failpoint, PersistFailpoint};

    // --- R1, R2, R3, R4 ---
    {
        let dir = fresh_dir("r1_r4");
        let snap = dir.join("ws.snap");
        let idx = dir.join("ws.hbhs");
        let old_backup = dir.join("old_backup.snap");
        let alt_path = dir.join("alt.snap");
        let host = Host::new();
        host.set_access("t1", "w1", "alice", true).unwrap();
        let ad = Arc::new(Adapter::new("t1", idx.clone()));
        let (mut rt, _) = open_rt(&host, "t1", "w1", "alice", &snap, ad.clone());

        // Control doc + doc1 v1 -> save older backup!
        rt.commit_and_publish(
            node("n_ctrl", &[("label", "control")]),
            "ctrl",
            "control",
            "v1",
            &[ProjectionKind::SearchIndex],
        )
        .unwrap();
        rt.commit_and_publish(
            node("n1", &[("label", "old-v1")]),
            "doc1",
            "old-v1",
            "v1",
            &[ProjectionKind::SearchIndex],
        )
        .unwrap();
        std::fs::copy(&snap, &old_backup).unwrap();

        // Tombstone doc1, then force UncertainCommit on a new commit.
        rt.tombstone_and_publish("doc1").unwrap();
        let rev_before = rt.tx_revision().unwrap();
        arm_persist_failpoint(Some(PersistFailpoint::AfterRenameBeforeDirSync));
        assert!(matches!(
            rt.commit_and_publish(
                node("n2", &[("label", "cand-v2")]),
                "doc2",
                "cand-v2",
                "v1",
                &[ProjectionKind::SearchIndex],
            ),
            Err(KernelError::UncertainCommit(_))
        ));
        let real_cand_bytes = std::fs::read(&snap).unwrap();
        let ws = rt.workspace();

        // R1: Offer older valid backup at authoritative path with exact live expected_tx_revision -> REJECT!
        std::fs::copy(&old_backup, &snap).unwrap();
        assert_eq!(
            DurableWorkspaceStore::restore_owned(
                &snap,
                &host,
                ws,
                Some(rev_before),
                &BTreeSet::new()
            ),
            Err(KernelError::Conflict)
        );
        assert!(matches!(
            ws.read_view().node_count(),
            Err(KernelError::UncertainCommit(_))
        ));

        // R2a: Valid divergent snapshot at SAME revision (candidate_revision) -> REJECT!
        let (div_bytes, _div_digest) = mutate_and_rehash_snapshot(
            &real_cand_bytes,
            "\"optional_extensions\":{}",
            "\"optional_extensions\": {\n      \"diverged\": \"yes\"\n    }",
        );
        std::fs::write(&snap, div_bytes).unwrap();
        assert_eq!(
            DurableWorkspaceStore::restore_owned(
                &snap,
                &host,
                ws,
                Some(rev_before),
                &BTreeSet::new()
            ),
            Err(KernelError::Conflict)
        );
        assert!(matches!(
            ws.read_view().node_count(),
            Err(KernelError::UncertainCommit(_))
        ));

        // R2b: Exact candidate bytes placed at an ALTERNATE path -> REJECT!
        std::fs::write(&alt_path, &real_cand_bytes).unwrap();
        assert_eq!(
            DurableWorkspaceStore::restore_owned(
                &alt_path,
                &host,
                ws,
                Some(rev_before),
                &BTreeSet::new()
            ),
            Err(KernelError::Conflict)
        );

        // R3: Revoked handle receives Denied (precedence over fence)!
        let revoked = host.open("t1", "w1", "alice").unwrap();
        let _new_ep = host.set_access("t1", "w1", "alice", true).unwrap();
        let authed = host.open("t1", "w1", "alice").unwrap();
        std::fs::write(&snap, &real_cand_bytes).unwrap();
        assert_eq!(
            DurableWorkspaceStore::restore_owned(
                &snap,
                &host,
                &revoked,
                Some(rev_before),
                &BTreeSet::new()
            ),
            Err(KernelError::Denied)
        );

        // R4: Restore ACTUAL renamed candidate from authoritative path -> SUCCESS, clears fence!
        DurableWorkspaceStore::restore_owned(
            &snap,
            &host,
            &authed,
            Some(rev_before),
            &BTreeSet::new(),
        )
        .unwrap();
        assert!(authed.read_view().get_node("n2").unwrap().is_some());
        assert!(authed.read_view().get_node("n1").unwrap().is_none());
        // Fresh reopen twice: recovery #1 = 1, recovery #2 = 0!
        let h1 = Host::new();
        h1.set_access("t1", "w1", "alice", true).unwrap();
        let (_rt1, rec1) = open_rt(
            &h1,
            "t1",
            "w1",
            "alice",
            &snap,
            Arc::new(Adapter::new("t1", idx.clone())),
        );
        assert_eq!(rec1, 1);
        let h2 = Host::new();
        h2.set_access("t1", "w1", "alice", true).unwrap();
        let ad2 = Arc::new(Adapter::new("t1", idx));
        let (_rt2, rec2) = open_rt(&h2, "t1", "w1", "alice", &snap, ad2.clone());
        assert_eq!(rec2, 0);
        assert_eq!(ad2.apply_calls.load(Ordering::SeqCst), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    // --- R6: Uncertainty on FIRST save of an empty partition cannot be cleared implicitly by open_or_init ---
    {
        let dir = fresh_dir("r6");
        let snap = dir.join("first.snap");
        let idx = dir.join("first.hbhs");
        let host = Host::new();
        host.set_access("t1", "w1", "alice", true).unwrap();
        let (mut rt, _) = open_rt(
            &host,
            "t1",
            "w1",
            "alice",
            &snap,
            Arc::new(Adapter::new("t1", idx.clone())),
        );
        // Force first-ever save (empty partition, no snapshot yet) to hit AfterRenameBeforeDirSync!
        arm_persist_failpoint(Some(PersistFailpoint::AfterRenameBeforeDirSync));
        assert!(matches!(
            rt.set_optional_extension_and_persist("first", "val"),
            Err(KernelError::UncertainCommit(_))
        ));
        let ws = rt.workspace();
        // open_or_init on SAME Host MUST NOT silently clear the fence!
        let res = WorkspaceRuntime::open_or_init(
            host.clone(),
            "t1",
            "w1",
            "alice",
            &snap,
            vec![Arc::new(Adapter::new("t1", idx))],
            &BTreeSet::new(),
        );
        assert!(matches!(res, Err(KernelError::StaleRevision)));
        assert!(matches!(
            ws.read_view().node_count(),
            Err(KernelError::UncertainCommit(_))
        ));
        // Explicit verified recovery with expected_tx_revision = Some(0) succeeds!
        let diag = host.diagnostic_tx_revision_for_recovery(ws).unwrap();
        assert_eq!(diag, 0);
        DurableWorkspaceStore::restore_owned(&snap, &host, ws, Some(diag), &BTreeSet::new())
            .unwrap();
        assert_eq!(ws.read_view().node_count().unwrap(), 0);
        assert_eq!(
            host.optional_extensions(ws)
                .unwrap()
                .get("first")
                .map(String::as_str),
            Some("val")
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    // --- R5: Proven pending-replay successor accepted; forged higher-revision snapshot rejected ---
    {
        let dir = fresh_dir("r5");
        let snap = dir.join("ws.snap");
        let idx = dir.join("ws.hbhs");
        let host_a = Host::new();
        host_a.set_access("t1", "w1", "alice", true).unwrap();
        let ad_a = Arc::new(Adapter::new("t1", idx.clone()));
        let (mut rt_a, _) = open_rt(&host_a, "t1", "w1", "alice", &snap, ad_a);
        rt_a.commit_and_publish(
            node("n_ctrl", &[("label", "control")]),
            "ctrl",
            "control",
            "v1",
            &[ProjectionKind::SearchIndex],
        )
        .unwrap();
        let rev_before = rt_a.tx_revision().unwrap();
        arm_persist_failpoint(Some(PersistFailpoint::AfterRenameBeforeDirSync));
        assert!(matches!(
            rt_a.commit_and_publish(
                node("n2", &[("label", "pending-r5")]),
                "doc2",
                "pending-r5",
                "v1",
                &[ProjectionKind::SearchIndex],
            ),
            Err(KernelError::UncertainCommit(_))
        ));

        // Host B legitimately opens authoritative snapshot and replays pending doc2.
        let host_b = Host::new();
        host_b.set_access("t1", "w1", "alice", true).unwrap();
        let (_rt_b, rec_b) = open_rt(
            &host_b,
            "t1",
            "w1",
            "alice",
            &snap,
            Arc::new(Adapter::new("t1", idx.clone())),
        );
        assert_eq!(rec_b, 1);
        let legit_bytes = std::fs::read(&snap).unwrap();

        // Forged higher-revision snapshot altering an extension (with VALID digest!) MUST be rejected!
        let (forged_bytes, _forged_digest) = mutate_and_rehash_snapshot(
            &legit_bytes,
            "\"optional_extensions\":{}",
            "\"optional_extensions\": {\n      \"tamper\": \"evil\"\n    }",
        );
        std::fs::write(&snap, forged_bytes).unwrap();
        let ws_a = rt_a.workspace();
        assert_eq!(
            DurableWorkspaceStore::restore_owned(
                &snap,
                &host_a,
                ws_a,
                Some(rev_before),
                &BTreeSet::new()
            ),
            Err(KernelError::Conflict)
        );
        assert!(matches!(
            ws_a.read_view().node_count(),
            Err(KernelError::UncertainCommit(_))
        ));

        // Restore legitimate successor bytes -> Host A proves monotonic replay lineage and clears fence!
        std::fs::write(&snap, &legit_bytes).unwrap();
        DurableWorkspaceStore::restore_owned(
            &snap,
            &host_a,
            ws_a,
            Some(rev_before),
            &BTreeSet::new(),
        )
        .unwrap();
        assert!(ws_a.read_view().get_node("n2").unwrap().is_some());
        assert_eq!(host_a.pending_tickets(ws_a).unwrap().len(), 0);
        assert!(host_a.recovery_context(ws_a).unwrap().is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    // --- Post-write install failure fences partition with RecoveryContext (`M1-21-02b`) ---
    {
        let dir = fresh_dir("post_write_install");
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
            "doc1",
            "base",
            "v1",
            &[ProjectionKind::SearchIndex],
        )
        .unwrap();
        let rev_before = rt.tx_revision().unwrap();
        arm_persist_failpoint(Some(PersistFailpoint::AfterRenameBeforeInstall));
        assert!(matches!(
            rt.commit_and_publish(
                node("n2", &[("label", "install-fail")]),
                "doc2",
                "install-fail",
                "v1",
                &[ProjectionKind::SearchIndex],
            ),
            Err(KernelError::UncertainCommit(_))
        ));
        let ws = rt.workspace();
        assert!(host.recovery_context(ws).unwrap().is_some());
        DurableWorkspaceStore::restore_owned(&snap, &host, ws, Some(rev_before), &BTreeSet::new())
            .unwrap();
        assert!(ws.read_view().get_node("n2").unwrap().is_some());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// Complete Session 22 T1 (tombstone & extension), T2 (graph replace & in_branch),
/// T3 (partial multi-target recovery), and T4/T5 (deterministic contention via `try_lock`).
#[cfg(feature = "failpoints")]
#[test]
fn session22_t1_t2_t3_t4_t5_extended_deterministic_interleavings() {
    use std::sync::atomic::AtomicBool;
    use std::thread;
    use std::time::Duration;

    use hbllm_hcir_kernel::authority::{set_revoke_contention_hook, set_tx_contention_hook};
    use hbllm_hcir_kernel::store::{
        arm_persist_failpoint, set_persist_pause_hook, PersistFailpoint, PersistPausePoint,
    };

    // --- T1 extended: Tombstone and extension pause-before-rename + fail A + persist B ---
    for kind in ["tombstone", "extension"] {
        let dir = fresh_dir(&format!("s22_t1_{kind}"));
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
            Arc::new(Adapter::new("t1", idx)),
        );
        rt.commit_and_publish(
            node("n1", &[("label", "committed")]),
            "doc1",
            "committed",
            "v1",
            &[ProjectionKind::SearchIndex],
        )
        .unwrap();
        let disk_digest = DurableWorkspaceStore::peek_disk_digest(&snap).unwrap();

        let (tx_entered, rx_entered) = std::sync::mpsc::channel();
        let (tx_release, rx_release) = std::sync::mpsc::channel();
        let rx_rel = std::sync::Mutex::new(rx_release);
        let hook = Arc::new(move |pt: PersistPausePoint| {
            if pt == PersistPausePoint::AfterStagingBeforeRename {
                let _ = tx_entered.send(());
                let _ = rx_rel.lock().unwrap().recv_timeout(Duration::from_secs(5));
            }
        });
        let kind_owned = kind.to_string();
        let writer_a = thread::spawn(move || {
            set_persist_pause_hook(Some(hook));
            arm_persist_failpoint(Some(PersistFailpoint::BeforeRename));
            let res = if kind_owned == "tombstone" {
                rt.tombstone_and_publish("doc1").map(|_| ())
            } else {
                rt.set_optional_extension_and_persist("k_fail", "never")
            };
            set_persist_pause_hook(None);
            (rt, res)
        });
        rx_entered.recv_timeout(Duration::from_secs(5)).unwrap();
        // Peer sees ONLY committed state while A is paused after staging.
        assert!(peer.read_view().get_node("n1").unwrap().is_some());
        assert!(!host
            .optional_extensions(&peer)
            .unwrap()
            .contains_key("k_fail"));

        // Start writer B; prove contention deterministically using try_lock observation before release.
        let b_done = Arc::new(AtomicBool::new(false));
        let bd = Arc::clone(&b_done);
        let (tx_b_contended, rx_b_contended) = std::sync::mpsc::channel();
        set_tx_contention_hook(Some(Arc::new(move || {
            let _ = tx_b_contended.send(());
        })));
        let h_b = host.clone();
        let peer_thr = thread::spawn(move || {
            peer.commit_port()
                .upsert_node(node("n_b", &[("label", "b_kept")]))
                .unwrap();
            bd.store(true, Ordering::SeqCst);
            peer
        });
        rx_b_contended.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(!b_done.load(Ordering::SeqCst));
        let _ = tx_release.send(());
        let (_rt, res_a) = writer_a.join().unwrap();
        assert!(matches!(res_a, Err(KernelError::Io(_))));
        let peer = peer_thr.join().unwrap();
        set_tx_contention_hook(None);
        assert!(b_done.load(Ordering::SeqCst));
        assert!(peer.read_view().get_node("n1").unwrap().is_some());
        assert!(peer.read_view().get_node("n_b").unwrap().is_some());
        assert!(!h_b
            .optional_extensions(&peer)
            .unwrap()
            .contains_key("k_fail"));

        // Explicitly persist B's accepted work before verifying restart survival.
        DurableWorkspaceStore::save_owned(&snap, &h_b, &peer, Some(&disk_digest)).unwrap();
        let hr = Host::new();
        hr.set_access("t1", "w1", "alice", true).unwrap();
        let wsr = hr.open("t1", "w1", "alice").unwrap();
        DurableWorkspaceStore::restore_owned(&snap, &hr, &wsr, None, &BTreeSet::new()).unwrap();
        assert!(wsr.read_view().get_node("n1").unwrap().is_some());
        assert!(wsr.read_view().get_node("n_b").unwrap().is_some());
        assert!(!hr.optional_extensions(&wsr).unwrap().contains_key("k_fail"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    // --- T2 extended: Pause after rename before host install; race graph replace & in_branch ---
    for op in ["replace", "in_branch"] {
        let dir = fresh_dir(&format!("s22_t2_{op}"));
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
            Arc::new(Adapter::new("t1", idx)),
        );
        rt.workspace()
            .commit_port()
            .upsert_node(node("s1", &[("label", "orig")]))
            .unwrap();
        rt.persist().unwrap();
        let base_hash = peer.read_view().canonical_hash().unwrap();

        let (tx_paused, rx_paused) = std::sync::mpsc::channel();
        let (tx_release, rx_release) = std::sync::mpsc::channel();
        let rx_rel = std::sync::Mutex::new(rx_release);
        let hook = Arc::new(move |pt: PersistPausePoint| {
            if pt == PersistPausePoint::AfterRenameBeforeHostInstall {
                let _ = tx_paused.send(());
                let _ = rx_rel.lock().unwrap().recv_timeout(Duration::from_secs(5));
            }
        });
        let writer_a = thread::spawn(move || {
            set_persist_pause_hook(Some(hook));
            let res = rt.set_optional_extension_and_persist("k_a", "v_a");
            set_persist_pause_hook(None);
            (rt, res)
        });
        rx_paused.recv_timeout(Duration::from_secs(5)).unwrap();

        let (tx_b_contended, rx_b_contended) = std::sync::mpsc::channel();
        set_tx_contention_hook(Some(Arc::new(move || {
            let _ = tx_b_contended.send(());
        })));
        let op_owned = op.to_string();
        let peer_thr = thread::spawn(move || {
            let res = if op_owned == "replace" {
                let snap_g = peer
                    .read_view()
                    .snapshot()
                    .unwrap()
                    .with_node_added(node("s2", &[("label", "b_added")]));
                peer.commit_port()
                    .commit_if_hash_matches(&base_hash, snap_g)
                    .map(|_| ())
            } else {
                peer.commit_port()
                    .in_branch(|g| {
                        *g = g.with_node_added(node("s2", &[("label", "b_added")]));
                        Ok(())
                    })
                    .map(|_| ())
            };
            (peer, res)
        });
        rx_b_contended.recv_timeout(Duration::from_secs(5)).unwrap();
        let _ = tx_release.send(());
        let (rt, res_a) = writer_a.join().unwrap();
        assert!(res_a.is_ok());
        let (_peer, res_b) = peer_thr.join().unwrap();
        set_tx_contention_hook(None);
        // Either serialized Ok or correctly rejected StaleRevision — zero lost k_a!
        assert!(matches!(res_b, Ok(()) | Err(KernelError::StaleRevision)));
        assert_eq!(
            rt.optional_extensions()
                .unwrap()
                .get("k_a")
                .map(String::as_str),
            Some("v_a")
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    // --- T3 extended: Partial multi-target publish recovery ---
    {
        struct TargetAdapter {
            id: &'static str,
            kind: ProjectionKind,
            index_path: PathBuf,
            fail: AtomicBool,
            calls: AtomicUsize,
        }
        impl ProjectionTransformer for TargetAdapter {
            fn adapter_id(&self) -> &'static str {
                self.id
            }
            fn projection_kind(&self) -> ProjectionKind {
                self.kind.clone()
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
                    tenant_id: "t1".into(),
                    index_path: self.index_path.clone(),
                }))
            }
            fn apply_and_persist(
                &self,
                ticket: &DerivedWorkTicket,
                payload: &str,
            ) -> Result<DurableIndexReceipt, KernelError> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                if self.fail.load(Ordering::SeqCst) {
                    return Err(KernelError::Io("target2 failed".into()));
                }
                let mut idx = NativeHybridSpanIndex::new();
                idx.upsert_span(
                    "t1".into(),
                    format!("s::{}", ticket.doc_id),
                    ticket.doc_id.clone(),
                    0,
                    payload.into(),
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
                DurableDeletionReceipt::from_verified_absence(
                    self.adapter_id(),
                    self.target_id(),
                    ticket,
                    Some(&self.index_path),
                    true,
                )
            }
        }

        let dir = fresh_dir("s22_t3_multi");
        let snap = dir.join("ws.snap");
        let t1 = Arc::new(TargetAdapter {
            id: "s22-t1/1.0",
            kind: ProjectionKind::SearchIndex,
            index_path: dir.join("t1.hbhs"),
            fail: AtomicBool::new(false),
            calls: AtomicUsize::new(0),
        });
        let t2 = Arc::new(TargetAdapter {
            id: "s22-t2/1.0",
            kind: ProjectionKind::EmbeddingCache,
            index_path: dir.join("t2.hbhs"),
            fail: AtomicBool::new(true),
            calls: AtomicUsize::new(0),
        });
        let host = Host::new();
        host.set_access("t1", "w1", "alice", true).unwrap();
        let (mut rt, _) = WorkspaceRuntime::open_or_init(
            host,
            "t1",
            "w1",
            "alice",
            &snap,
            vec![t1.clone(), t2.clone()],
            &BTreeSet::new(),
        )
        .unwrap();
        let res = rt.commit_and_publish(
            node("n1", &[("label", "multi")]),
            "doc1",
            "multi",
            "v1",
            &[ProjectionKind::SearchIndex, ProjectionKind::EmbeddingCache],
        );
        assert!(matches!(res, Err(KernelError::Io(_))));
        // Target 1 confirmed; ONLY target 2 remains pending!
        assert_eq!(rt.pending_count().unwrap(), 1);
        drop(rt);

        // Restart #1 with target 2 healed -> recovers ONLY target 2 (rec1=1, t1_calls=0)!
        t2.fail.store(false, Ordering::SeqCst);
        let t1_r = Arc::new(TargetAdapter {
            id: "s22-t1/1.0",
            kind: ProjectionKind::SearchIndex,
            index_path: dir.join("t1.hbhs"),
            fail: AtomicBool::new(false),
            calls: AtomicUsize::new(0),
        });
        let t2_r = Arc::new(TargetAdapter {
            id: "s22-t2/1.0",
            kind: ProjectionKind::EmbeddingCache,
            index_path: dir.join("t2.hbhs"),
            fail: AtomicBool::new(false),
            calls: AtomicUsize::new(0),
        });
        let h1 = Host::new();
        h1.set_access("t1", "w1", "alice", true).unwrap();
        let (_rt1, rec1) = WorkspaceRuntime::open_or_init(
            h1,
            "t1",
            "w1",
            "alice",
            &snap,
            vec![t1_r.clone(), t2_r.clone()],
            &BTreeSet::new(),
        )
        .unwrap();
        assert_eq!(rec1, 1);
        assert_eq!(t1_r.calls.load(Ordering::SeqCst), 0);
        assert_eq!(t2_r.calls.load(Ordering::SeqCst), 1);

        // Restart #2 does ZERO work!
        let t1_r2 = Arc::new(TargetAdapter {
            id: "s22-t1/1.0",
            kind: ProjectionKind::SearchIndex,
            index_path: dir.join("t1.hbhs"),
            fail: AtomicBool::new(false),
            calls: AtomicUsize::new(0),
        });
        let t2_r2 = Arc::new(TargetAdapter {
            id: "s22-t2/1.0",
            kind: ProjectionKind::EmbeddingCache,
            index_path: dir.join("t2.hbhs"),
            fail: AtomicBool::new(false),
            calls: AtomicUsize::new(0),
        });
        let h2 = Host::new();
        h2.set_access("t1", "w1", "alice", true).unwrap();
        let (_rt2, rec2) = WorkspaceRuntime::open_or_init(
            h2,
            "t1",
            "w1",
            "alice",
            &snap,
            vec![t1_r2.clone(), t2_r2.clone()],
            &BTreeSet::new(),
        )
        .unwrap();
        assert_eq!(rec2, 0);
        assert_eq!(t1_r2.calls.load(Ordering::SeqCst), 0);
        assert_eq!(t2_r2.calls.load(Ordering::SeqCst), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    // --- T5 deterministic contention via Host::set_access try_lock hook (ZERO sleeps!) ---
    for point in [
        PersistPausePoint::AfterApprovalBeforeRemoval,
        PersistPausePoint::AfterRemovalBeforeConfirmation,
    ] {
        let dir = fresh_dir(&format!("s22_t5_{point:?}"));
        let snap = dir.join("ws.snap");
        let idx = dir.join("ws.hbhs");
        let host = Host::new();
        host.set_access("t1", "w1", "alice", true).unwrap();
        let ad = Arc::new(Adapter::new("t1", idx));
        let (mut rt, _) = open_rt(&host, "t1", "w1", "alice", &snap, ad.clone());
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
        let (tx_contended, rx_contended) = std::sync::mpsc::channel();
        let rev_done = Arc::new(AtomicBool::new(false));
        set_revoke_contention_hook(Some(Arc::new(move || {
            let _ = tx_contended.send(());
        })));

        let del_thr = thread::spawn(move || {
            set_persist_pause_hook(Some(hook));
            let res = rt.tombstone_and_publish("doc1");
            set_persist_pause_hook(None);
            (rt, res)
        });
        rx_paused.recv_timeout(Duration::from_secs(5)).unwrap();

        let h_rev = host.clone();
        let rd = Arc::clone(&rev_done);
        let rev_thr = thread::spawn(move || {
            h_rev.revoke("t1", "w1", "alice").unwrap();
            rd.store(true, Ordering::SeqCst);
        });
        // Deterministic proof: revoke ACTUALLY failed try_lock on partition_tx_lock!
        rx_contended.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(!rev_done.load(Ordering::SeqCst));

        let _ = tx_resume.send(());
        let (mut rt, del_res) = del_thr.join().unwrap();
        rev_thr.join().unwrap();
        set_revoke_contention_hook(None);
        assert!(del_res.is_ok());
        assert_eq!(ad.doc_spans("doc1"), 0);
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
}

/// Durable `<snapshot>.fence` sidecar survives process/Host restart and blocks older backups,
/// while explicit `reconcile_fenced_to_authoritative` handles peer writes beyond pending replay.
#[cfg(feature = "failpoints")]
#[test]
fn durable_fence_sidecar_and_explicit_reconciliation() {
    use hbllm_hcir_kernel::store::{arm_persist_failpoint, PersistFailpoint};

    // Part A: Durable `.fence` sidecar enforces candidate match across a fresh Host restart.
    {
        let dir = fresh_dir("fence_sidecar");
        let snap = dir.join("ws.snap");
        let fence = hbllm_hcir_kernel::store::recovery_record_path(&snap).unwrap();
        let idx = dir.join("ws.hbhs");
        let old_backup = dir.join("old.snap");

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
            node("n1", &[("label", "old-v1")]),
            "doc1",
            "old-v1",
            "v1",
            &[ProjectionKind::SearchIndex],
        )
        .unwrap();
        std::fs::copy(&snap, &old_backup).unwrap();

        arm_persist_failpoint(Some(PersistFailpoint::AfterRenameBeforeDirSync));
        assert!(matches!(
            rt_a.commit_and_publish(
                node("n2", &[("label", "cand-v2")]),
                "doc2",
                "cand-v2",
                "v1",
                &[ProjectionKind::SearchIndex],
            ),
            Err(KernelError::UncertainCommit(_))
        ));
        assert!(fence.exists(), "durable .fence sidecar must exist");
        let cand_bytes = std::fs::read(&snap).unwrap();

        // Swap older backup onto authoritative path -> fresh Host restart MUST reject!
        std::fs::copy(&old_backup, &snap).unwrap();
        let host_bad = Host::new();
        host_bad.set_access("t1", "w1", "alice", true).unwrap();
        let err = WorkspaceRuntime::open_or_init(
            host_bad,
            "t1",
            "w1",
            "alice",
            &snap,
            vec![Arc::new(Adapter::new("t1", idx.clone()))],
            &BTreeSet::new(),
        );
        assert!(matches!(err, Err(KernelError::Conflict)));
        assert!(
            fence.exists(),
            "rejected restart must retain .fence sidecar"
        );

        // Restore actual renamed candidate -> fresh Host recovers, replays once, clears .fence!
        std::fs::write(&snap, &cand_bytes).unwrap();
        let host_ok = Host::new();
        host_ok.set_access("t1", "w1", "alice", true).unwrap();
        let (rt_ok, rec1) = open_rt(
            &host_ok,
            "t1",
            "w1",
            "alice",
            &snap,
            Arc::new(Adapter::new("t1", idx.clone())),
        );
        assert_eq!(rec1, 1);
        assert!(
            !fence.exists(),
            "verified restart must clear .fence sidecar"
        );
        assert!(rt_ok
            .workspace()
            .read_view()
            .get_node("n2")
            .unwrap()
            .is_some());

        // Second fresh restart does zero work.
        let host_ok2 = Host::new();
        host_ok2.set_access("t1", "w1", "alice", true).unwrap();
        let ad2 = Arc::new(Adapter::new("t1", idx));
        let (_rt_ok2, rec2) = open_rt(&host_ok2, "t1", "w1", "alice", &snap, ad2.clone());
        assert_eq!(rec2, 0);
        assert_eq!(ad2.apply_calls.load(Ordering::SeqCst), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    // Part B: Explicit `reconcile_fenced_to_authoritative` when peer wrote NEW data beyond replay.
    {
        let dir = fresh_dir("reconcile_auth");
        let snap = dir.join("ws.snap");
        let alt = dir.join("alt.snap");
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
            "doc1",
            "base",
            "v1",
            &[ProjectionKind::SearchIndex],
        )
        .unwrap();
        let base_rev = rt_a.tx_revision().unwrap();
        arm_persist_failpoint(Some(PersistFailpoint::AfterRenameBeforeDirSync));
        assert!(matches!(
            rt_a.commit_and_publish(
                node("n2", &[("label", "cand")]),
                "doc2",
                "cand",
                "v1",
                &[ProjectionKind::SearchIndex],
            ),
            Err(KernelError::UncertainCommit(_))
        ));

        // Fresh Host B replays doc2 AND commits a brand new doc3 beyond pending replay!
        let host_b = Host::new();
        host_b.set_access("t1", "w1", "alice", true).unwrap();
        let (mut rt_b, rec_b) = open_rt(
            &host_b,
            "t1",
            "w1",
            "alice",
            &snap,
            Arc::new(Adapter::new("t1", idx)),
        );
        assert_eq!(rec_b, 1);
        rt_b.commit_and_publish(
            node("n3", &[("label", "peer-new")]),
            "doc3",
            "peer-new",
            "v1",
            &[ProjectionKind::SearchIndex],
        )
        .unwrap();
        let peer_digest = DurableWorkspaceStore::peek_disk_digest(&snap).unwrap();
        let ws_a = rt_a.workspace();

        // Ordinary restore_owned MUST refuse (cannot prove lineage after extra peer write).
        assert_eq!(
            DurableWorkspaceStore::restore_owned(
                &snap,
                &host_a,
                ws_a,
                Some(base_rev),
                &BTreeSet::new()
            ),
            Err(KernelError::Conflict)
        );
        // Grant recovery admin to test wrong-digest (StaleRevision) and alternate-path (Conflict).
        host_a
            .set_recovery_admin("t1", "w1", "alice", true)
            .unwrap();
        // Wrong digest rejected with StaleRevision.
        assert_eq!(
            DurableWorkspaceStore::reconcile_fenced_to_authoritative(
                &snap,
                &host_a,
                ws_a,
                base_rev,
                "0000000000000000000000000000000000000000000000000000000000000000",
                &BTreeSet::new(),
            ),
            Err(KernelError::StaleRevision)
        );
        // Alternate path rejected with Conflict.
        std::fs::copy(&snap, &alt).unwrap();
        assert_eq!(
            DurableWorkspaceStore::reconcile_fenced_to_authoritative(
                &alt,
                &host_a,
                ws_a,
                base_rev,
                &peer_digest,
                &BTreeSet::new(),
            ),
            Err(KernelError::Conflict)
        );
        // Explicit authorized reconciliation with exact base_rev + disk digest succeeds!
        DurableWorkspaceStore::reconcile_fenced_to_authoritative(
            &snap,
            &host_a,
            ws_a,
            base_rev,
            &peer_digest,
            &BTreeSet::new(),
        )
        .unwrap();
        assert!(ws_a.read_view().get_node("n3").unwrap().is_some());
        assert!(host_a.recovery_context(ws_a).unwrap().is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
