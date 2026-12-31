//! Integrated single-authority production workspace runtime (Sessions 16–21).
//!
//! Guarantees:
//! - Strict lock order everywhere: `os_lock -> partition_tx_lock -> HostState mutex`.
//! - Private candidate staging for BOTH durable intent AND final confirmation
//!   (`capture_candidate` -> `save_candidate_locked` -> `commit_candidate_if_revision`):
//!   concurrent readers see ONLY committed state, and failed final saves never expose
//!   false completion (`T1`–`T3`).
//! - `Host::set_access`/`revoke` share `partition_tx_lock` with publication and
//!   deletion, giving ONE unambiguous authorization ordering point (`T4`–`T5`).
//! - Same-file version upgrades share a physical namespace `(kind, target_id)` and
//!   replace in place via upsert (`M1-19-01`).
//! - Independent `AbsenceVerifier` proves exact scoped absence across every span (`M1-19-03`).
//! - Post-rename `UncertainCommit` or post-save install failure fences ALL handles
//!   on the partition until verified recovery (`T6`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use hbllm_hcir_graph::FastNode;

use crate::authority::{
    validate_extension_key, DurableReplayRecord, Host, KernelError, RecoveryContext,
    StorageIdentity, WorkspaceHandle, MAX_REPLAY_RECORDS,
};
use crate::publication::{
    DerivedWorkTicket, DurableDeletionReceipt, DurableIndexReceipt, ProjectionKind, PublishOutcome,
    TicketOperation,
};
use crate::store::DurableWorkspaceStore;

/// Explicit commit disposition returned by `transact_graph_and_extension*_or_noop` (`P0.1`).
/// Exact idempotent replays return [`TxOutcome::ReturnWithoutCommit`] so staged state is
/// discarded, `tx_revision` does not increment, and no snapshot write occurs.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TxOutcome<R> {
    Commit(R),
    ReturnWithoutCommit(R),
}

/// Independent format-specific verifier (`M1-19-03`) registered outside the
/// generic symbolic kernel. Reopens persisted storage at the independently
/// configured `expected_target_id` and proves exact scoped absence across every span.
pub trait AbsenceVerifier: Send + Sync {
    fn verify_absent(
        &self,
        ticket: &DerivedWorkTicket,
        expected_target_id: &str,
    ) -> Result<(), KernelError>;
}

/// Registered projection transformer owning a specific
/// `(ProjectionKind, adapter_id, target_id, transform_version)` destination.
pub trait ProjectionTransformer: Send + Sync {
    fn adapter_id(&self) -> &'static str;
    fn projection_kind(&self) -> ProjectionKind;
    fn transform_version(&self) -> &'static str;

    fn target_id(&self) -> String {
        self.adapter_id().to_string()
    }

    fn expected_artifact_path(&self) -> Option<PathBuf> {
        None
    }

    fn absence_verifier(&self) -> Option<Arc<dyn AbsenceVerifier>> {
        None
    }

    fn apply_and_persist(
        &self,
        ticket: &DerivedWorkTicket,
        payload: &str,
    ) -> Result<DurableIndexReceipt, KernelError>;

    fn remove_and_persist(
        &self,
        ticket: &DerivedWorkTicket,
    ) -> Result<DurableDeletionReceipt, KernelError>;
}

type TransformerKey = (ProjectionKind, String, String, String);

/// Ordinary production workspace runtime performing automatic startup recovery,
/// private candidate staging for both intent and confirmation, single-point
/// deletion authorization, independent absence verification, and partition fencing.
pub struct WorkspaceRuntime {
    host: Host,
    ws: WorkspaceHandle,
    snapshot_path: PathBuf,
    last_disk_digest: Option<String>,
    /// Live transaction revision corresponding to `last_disk_digest` (`R29-02`).
    /// Detects unpersisted local mutations before allowing refresh from disk.
    last_disk_revision: u64,
    max_snapshot_bytes: Option<usize>,
    max_replay_records: usize,
    fenced: bool,
    supported_features: BTreeSet<String>,
    transformers: BTreeMap<TransformerKey, Arc<dyn ProjectionTransformer>>,
    verifiers: BTreeMap<(String, String), Arc<dyn AbsenceVerifier>>,
}

impl WorkspaceRuntime {
    /// Open or initialize a workspace using the ordinary production startup path.
    /// Rejects ambiguous duplicate registrations with `KernelError::Conflict`.
    /// Note: never silently clears an active partition fence on a populated same-`Host`
    /// partition; verified recovery requires `DurableWorkspaceStore::restore_owned`
    /// with the exact `expected_tx_revision`.
    pub fn open_or_init(
        host: Host,
        tenant_id: &str,
        workspace_id: &str,
        principal_id: &str,
        snapshot_path: impl Into<PathBuf>,
        transformers: Vec<Arc<dyn ProjectionTransformer>>,
        supported_features: &BTreeSet<String>,
    ) -> Result<(Self, usize), KernelError> {
        let ws = host.open(tenant_id, workspace_id, principal_id)?;
        let snapshot_path = snapshot_path.into();

        let mut registry = BTreeMap::new();
        let mut ns_versions = BTreeSet::new();
        let mut verifiers = BTreeMap::new();
        for t in transformers {
            let key = (
                t.projection_kind(),
                t.adapter_id().to_string(),
                t.target_id(),
                t.transform_version().to_string(),
            );
            let ns_ver = (
                t.projection_kind(),
                t.target_id(),
                t.transform_version().to_string(),
            );
            if registry.contains_key(&key) || !ns_versions.insert(ns_ver) {
                return Err(KernelError::Conflict);
            }
            if let Some(v) = t.absence_verifier() {
                verifiers.insert((t.adapter_id().to_string(), t.target_id()), v);
            }
            registry.insert(key, t);
        }

        // Strict lock order: snapshot_os_lock -> partition_tx_lock -> HostState mutex.
        let _lock = crate::store::acquire_snapshot_os_lock(&snapshot_path)?;
        let tx_lock = host.partition_tx_lock(&ws)?;
        let _tx_guard = tx_lock.lock();

        // Distinguish missing file from permission/metadata errors (`M1-21-01`).
        // Check durable recovery metadata BEFORE treating NotFound as a fresh workspace (`S5`).
        let (last_disk_digest, last_disk_revision) = match std::fs::metadata(&snapshot_path) {
            Ok(_) => {
                let (_hash, digest, rev) = DurableWorkspaceStore::restore_owned_locked(
                    &snapshot_path,
                    &host,
                    &ws,
                    None,
                    supported_features,
                )?;
                (Some(digest), rev)
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                DurableWorkspaceStore::check_recovery_before_open_locked(
                    &snapshot_path,
                    &ws.partition_clone(),
                )?;
                (None, 0)
            }
            Err(e) => return Err(KernelError::Io(e.to_string())),
        };

        let mut rt = Self {
            host,
            ws,
            snapshot_path,
            last_disk_digest,
            last_disk_revision,
            max_snapshot_bytes: None,
            max_replay_records: MAX_REPLAY_RECORDS,
            fenced: false,
            supported_features: supported_features.clone(),
            transformers: registry,
            verifiers,
        };

        let recovered = rt.recover_pending_internal_locked()?;
        Ok((rt, recovered))
    }

    /// Attach to an existing authoritative `Host` without creating a new `Host`
    /// (`B1` single-authority workspace binding).
    ///
    /// - Reuses `host`'s `GrantEpoch`, `partition_tx_lock`, and fence state.
    /// - If `host` already has committed state for this partition, validates on-disk
    ///   integrity and refreshes only when disk advanced cleanly (passes explicit
    ///   `Some(live_rev)` so destructive unchecked replacement is never used).
    /// - Fails closed on corrupt/missing authoritative snapshots or active fences.
    pub fn open_or_attach(
        host: Host,
        tenant_id: &str,
        workspace_id: &str,
        principal_id: &str,
        snapshot_path: impl Into<PathBuf>,
        transformers: Vec<Arc<dyn ProjectionTransformer>>,
        supported_features: &BTreeSet<String>,
    ) -> Result<(Self, usize), KernelError> {
        let ws = host.open(tenant_id, workspace_id, principal_id)?;
        let snapshot_path = snapshot_path.into();

        let mut registry = BTreeMap::new();
        let mut ns_versions = BTreeSet::new();
        let mut verifiers = BTreeMap::new();
        for t in transformers {
            let key = (
                t.projection_kind(),
                t.adapter_id().to_string(),
                t.target_id(),
                t.transform_version().to_string(),
            );
            let ns_ver = (
                t.projection_kind(),
                t.target_id(),
                t.transform_version().to_string(),
            );
            if registry.contains_key(&key) || !ns_versions.insert(ns_ver) {
                return Err(KernelError::Conflict);
            }
            if let Some(v) = t.absence_verifier() {
                verifiers.insert((t.adapter_id().to_string(), t.target_id()), v);
            }
            registry.insert(key, t);
        }

        let _lock = crate::store::acquire_snapshot_os_lock(&snapshot_path)?;
        let tx_lock = host.partition_tx_lock(&ws)?;
        let _tx_guard = tx_lock.lock();
        let already_populated = host.is_partition_populated(&ws)?;
        let live_rev = host.tx_revision(&ws)?;

        let (last_disk_digest, last_disk_revision) = match std::fs::metadata(&snapshot_path) {
            Ok(_) => {
                let info = DurableWorkspaceStore::peek_disk_lineage_cached_locked(
                    &snapshot_path,
                    &host,
                    &ws.partition_clone(),
                    supported_features,
                )?;
                let Some(info) = info else {
                    return Err(KernelError::Io(
                        "snapshot disappeared during attach".to_string(),
                    ));
                };
                if already_populated && info.tx_revision == live_rev {
                    (Some(info.payload_digest), live_rev)
                } else {
                    let expected = if already_populated {
                        Some(live_rev)
                    } else {
                        None
                    };
                    let (_hash, digest, rev) = DurableWorkspaceStore::restore_owned_locked(
                        &snapshot_path,
                        &host,
                        &ws,
                        expected,
                        supported_features,
                    )?;
                    (Some(digest), rev)
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                DurableWorkspaceStore::check_recovery_before_open_locked(
                    &snapshot_path,
                    &ws.partition_clone(),
                )?;
                if already_populated {
                    return Err(KernelError::Io(
                        "authoritative snapshot missing for populated partition".to_string(),
                    ));
                }
                (None, 0)
            }
            Err(e) => return Err(KernelError::Io(e.to_string())),
        };

        let mut rt = Self {
            host,
            ws,
            snapshot_path,
            last_disk_digest,
            last_disk_revision,
            max_snapshot_bytes: None,
            max_replay_records: MAX_REPLAY_RECORDS,
            fenced: false,
            supported_features: supported_features.clone(),
            transformers: registry,
            verifiers,
        };
        let recovered = rt.recover_pending_internal_locked()?;
        Ok((rt, recovered))
    }

    /// Re-verify live handle authorization, fence state, and on-disk snapshot integrity.
    pub fn verify_disk_healthy(&self) -> Result<(), KernelError> {
        self.ensure_not_fenced()?;
        let _lock = crate::store::acquire_snapshot_os_lock(&self.snapshot_path)?;
        let tx_lock = self.host.partition_tx_lock(&self.ws)?;
        let _tx_guard = tx_lock.lock();
        let info = DurableWorkspaceStore::peek_disk_lineage_locked(
            &self.snapshot_path,
            &self.ws.partition_clone(),
            &self.supported_features,
        )?;
        match (self.last_disk_digest.as_deref(), info) {
            (Some(_), None) => Err(KernelError::Io(
                "authoritative snapshot missing on disk".to_string(),
            )),
            _ => Ok(()),
        }
    }

    pub fn register_absence_verifier(
        &mut self,
        adapter_id: impl Into<String>,
        target_id: impl Into<String>,
        verifier: Arc<dyn AbsenceVerifier>,
    ) {
        self.verifiers
            .insert((adapter_id.into(), target_id.into()), verifier);
    }

    pub fn set_max_snapshot_bytes(&mut self, max_bytes: Option<usize>) {
        self.max_snapshot_bytes = max_bytes;
    }

    /// Configure a bounded replay capacity quota `1..=MAX_REPLAY_RECORDS` (`R30-06`).
    /// Never evicts existing records; if existing records already meet/exceed `limit`,
    /// existing records remain readable/replayable and new turns return `ReplayCapacityExceeded`.
    pub fn set_max_replay_records(&mut self, limit: usize) -> Result<(), KernelError> {
        if limit == 0 || limit > MAX_REPLAY_RECORDS {
            return Err(KernelError::InvalidReceipt(format!(
                "replay capacity limit must be in 1..={MAX_REPLAY_RECORDS}"
            )));
        }
        self.max_replay_records = limit;
        Ok(())
    }

    pub fn max_replay_records(&self) -> usize {
        self.max_replay_records
    }

    pub fn is_fenced(&self) -> bool {
        self.fenced
    }

    fn resolve_transformer(
        &self,
        ticket: &DerivedWorkTicket,
    ) -> Result<Option<Arc<dyn ProjectionTransformer>>, KernelError> {
        if !ticket.adapter_id.is_empty() {
            let key = (
                ticket.projection_kind.clone(),
                ticket.adapter_id.clone(),
                ticket.target_id.clone(),
                ticket.transform_version.clone(),
            );
            return Ok(self.transformers.get(&key).cloned());
        }
        let matches: Vec<&Arc<dyn ProjectionTransformer>> = self
            .transformers
            .iter()
            .filter(|((k, _a, _t, v), _)| {
                k == &ticket.projection_kind && v == &ticket.transform_version
            })
            .map(|(_, tr)| tr)
            .collect();
        match matches.len() {
            0 => Ok(None),
            1 => Ok(Some(Arc::clone(matches[0]))),
            _ => Err(KernelError::Conflict),
        }
    }

    fn resolve_targets_for_commit(
        &self,
        transform_version: &str,
        kinds: &[ProjectionKind],
    ) -> Result<Vec<(ProjectionKind, String, String, String)>, KernelError> {
        let mut out = Vec::new();
        for kind in kinds {
            let matches: Vec<&TransformerKey> = self
                .transformers
                .keys()
                .filter(|(k, _a, _t, v)| k == kind && v == transform_version)
                .collect();
            if matches.is_empty() {
                return Err(KernelError::UnsupportedSchema(format!(
                    "{kind:?}@{transform_version}"
                )));
            }
            for (k, a, t, v) in matches {
                out.push((k.clone(), a.clone(), t.clone(), v.clone()));
            }
        }
        Ok(out)
    }

    fn ensure_not_fenced(&self) -> Result<(), KernelError> {
        if self.fenced {
            return Err(KernelError::UncertainCommit(
                "runtime is fenced after uncertain commit; reopen via open_or_init".into(),
            ));
        }
        Ok(())
    }

    /// Stage a candidate mutation, save it durably, and install it atomically into
    /// live `HostState` only on success. Returns `Err(UncertainCommit)` and fences the
    /// entire partition if disk replacement succeeded but durability or install failed.
    fn save_and_install_candidate_locked(
        &mut self,
        base_rev: u64,
        candidate: crate::authority::PartitionState,
    ) -> Result<(), KernelError> {
        match DurableWorkspaceStore::save_candidate_locked(
            &self.snapshot_path,
            &self.host,
            &self.ws,
            base_rev,
            &candidate,
            self.last_disk_digest.as_deref(),
            self.max_snapshot_bytes,
        ) {
            Ok((_hash, next_digest)) => {
                let ctx = RecoveryContext {
                    partition: self.ws.partition_clone(),
                    storage_identity: StorageIdentity::from_path(&self.snapshot_path),
                    last_verified_digest: self.last_disk_digest.clone(),
                    candidate_revision: candidate.tx_revision,
                    candidate_digest: next_digest.clone(),
                    base_revision: base_rev,
                    candidate_state: candidate.clone(),
                };
                if let Err(err) = self.host.commit_candidate_if_revision(
                    &self.ws,
                    base_rev,
                    candidate,
                    ctx.clone(),
                ) {
                    self.fenced = true;
                    let note = crate::store::mark_recovery_uncertain(&self.snapshot_path, &ctx)
                        .err()
                        .map(|e| format!(" (secondary recovery-record update failed: {e})"))
                        .unwrap_or_default();
                    self.host.fence_partition_with_context(&self.ws, ctx);
                    return Err(KernelError::UncertainCommit(format!("{err}{note}")));
                }
                if let Err(err) = crate::store::finalize_with_fence(
                    &self.snapshot_path,
                    &self.host,
                    &self.ws,
                    &ctx,
                    &next_digest,
                ) {
                    self.fenced = true;
                    return Err(err);
                }
                self.last_disk_digest = Some(next_digest);
                self.last_disk_revision = ctx.candidate_revision;
                Ok(())
            }
            Err(err @ KernelError::UncertainCommit(_)) => {
                self.fenced = true;
                Err(err)
            }
            Err(err) => Err(err),
        }
    }

    /// Commit a graph node and schedule derived projections using private candidate
    /// staging for BOTH durable intent AND each per-target confirmation (`T1`–`T3`).
    pub fn commit_and_publish(
        &mut self,
        node: FastNode,
        doc_id: &str,
        content: &str,
        transform_version: &str,
        kinds: &[ProjectionKind],
    ) -> Result<u64, KernelError> {
        self.ensure_not_fenced()?;
        let targets = self.resolve_targets_for_commit(transform_version, kinds)?;

        let _lock = crate::store::acquire_snapshot_os_lock(&self.snapshot_path)?;
        let tx_lock = self.host.partition_tx_lock(&self.ws)?;
        let _tx_guard = tx_lock.lock();
        self.verify_disk_revision_locked()?;

        let (base_rev, mut candidate) = self.host.capture_candidate(&self.ws)?;
        let pkey = self.ws.partition_key();
        let (rev, tickets) =
            candidate.commit_knowledge_with_targets_local(pkey, node, doc_id, content, &targets)?;
        self.save_and_install_candidate_locked(base_rev, candidate)?;

        for ticket in tickets
            .iter()
            .filter(|t| t.operation == TicketOperation::Publish)
        {
            let out = self.execute_registered_publish_staged_locked(ticket, content)?;
            if out == PublishOutcome::Conflict || out == PublishOutcome::Superseded {
                return Err(KernelError::Conflict);
            }
        }
        for ticket in tickets
            .iter()
            .filter(|t| t.operation == TicketOperation::Delete)
        {
            if self.resolve_transformer(ticket)?.is_some() {
                let out = self.execute_registered_deletion_staged_locked(ticket)?;
                if out == PublishOutcome::Conflict || out == PublishOutcome::Superseded {
                    return Err(KernelError::Conflict);
                }
            }
        }
        Ok(rev)
    }

    pub fn correct_and_publish(
        &mut self,
        node: FastNode,
        doc_id: &str,
        new_content: &str,
        transform_version: &str,
        kinds: &[ProjectionKind],
    ) -> Result<u64, KernelError> {
        self.commit_and_publish(node, doc_id, new_content, transform_version, kinds)
    }

    /// Tombstone `doc_id` using private candidate staging for BOTH the durable
    /// tombstone intent AND each per-target confirmed deletion (`T1`–`T3`).
    pub fn tombstone_and_publish(&mut self, doc_id: &str) -> Result<u64, KernelError> {
        self.ensure_not_fenced()?;
        let _lock = crate::store::acquire_snapshot_os_lock(&self.snapshot_path)?;
        let tx_lock = self.host.partition_tx_lock(&self.ws)?;
        let _tx_guard = tx_lock.lock();
        self.verify_disk_revision_locked()?;

        let (base_rev, mut candidate) = self.host.capture_candidate(&self.ws)?;
        let pkey = self.ws.partition_key();
        let (rev, del_tickets) = candidate.tombstone_knowledge_derived_local(&pkey, doc_id)?;
        self.save_and_install_candidate_locked(base_rev, candidate)?;

        let mut first_err: Option<KernelError> = None;
        for ticket in &del_tickets {
            match self.resolve_transformer(ticket) {
                Ok(Some(_)) => match self.execute_registered_deletion_staged_locked(ticket) {
                    Ok(PublishOutcome::Published) | Ok(PublishOutcome::DuplicateReceipt) => {}
                    Ok(_) => {
                        if first_err.is_none() {
                            first_err = Some(KernelError::Conflict);
                        }
                    }
                    Err(e) => {
                        if first_err.is_none() {
                            first_err = Some(e);
                        }
                    }
                },
                Ok(None) => {}
                Err(e) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }

        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(rev)
    }

    pub fn persist(&mut self) -> Result<(String, String), KernelError> {
        self.ensure_not_fenced()?;
        let _lock = crate::store::acquire_snapshot_os_lock(&self.snapshot_path)?;
        let tx_lock = self.host.partition_tx_lock(&self.ws)?;
        let _tx_guard = tx_lock.lock();
        let (graph_hash, digest) = DurableWorkspaceStore::save_owned_locked(
            &self.snapshot_path,
            &self.host,
            &self.ws,
            self.last_disk_digest.as_deref(),
            self.max_snapshot_bytes,
        )
        .inspect_err(|err| {
            if matches!(err, KernelError::UncertainCommit(_)) {
                self.fenced = true;
            }
        })?;
        self.last_disk_digest = Some(digest.clone());
        self.last_disk_revision = self.host.tx_revision(&self.ws)?;
        Ok((graph_hash, digest))
    }

    pub fn set_optional_extension(
        &self,
        key: impl Into<String>,
        value: impl Into<String>,
    ) -> Result<(), KernelError> {
        self.ensure_not_fenced()?;
        self.ws.commit_port().set_optional_extension(key, value)
    }

    pub fn set_optional_extension_and_persist(
        &mut self,
        key: impl Into<String>,
        value: impl Into<String>,
    ) -> Result<(), KernelError> {
        let key_s = key.into();
        validate_extension_key(&key_s)?;
        self.ensure_not_fenced()?;
        let _lock = crate::store::acquire_snapshot_os_lock(&self.snapshot_path)?;
        let tx_lock = self.host.partition_tx_lock(&self.ws)?;
        let _tx_guard = tx_lock.lock();
        self.verify_disk_revision_locked()?;
        let (base_rev, mut candidate) = self.host.capture_candidate(&self.ws)?;
        candidate.optional_extensions.insert(key_s, value.into());
        candidate.tx_revision = candidate
            .tx_revision
            .checked_add(1)
            .ok_or(KernelError::Exhausted)?;
        self.save_and_install_candidate_locked(base_rev, candidate)
    }

    pub fn optional_extensions(&self) -> Result<BTreeMap<String, String>, KernelError> {
        self.host.optional_extensions(&self.ws)
    }

    pub fn tx_revision(&self) -> Result<u64, KernelError> {
        self.host.tx_revision(&self.ws)
    }

    pub fn pending_count(&self) -> Result<usize, KernelError> {
        Ok(self.host.pending_tickets(&self.ws)?.len())
    }

    pub fn pending_deletion_count(&self) -> Result<usize, KernelError> {
        Ok(self.host.pending_deletion_tickets(&self.ws)?.len())
    }

    pub fn snapshot_path(&self) -> &Path {
        &self.snapshot_path
    }

    pub fn workspace(&self) -> &WorkspaceHandle {
        &self.ws
    }

    pub fn partition(&self) -> &crate::authority::Partition {
        self.ws.partition()
    }

    pub fn durable_replay_count(&self) -> Result<usize, KernelError> {
        self.host.durable_replay_count(&self.ws)
    }

    /// Explicit commit disposition returned by [`WorkspaceRuntime::transact_graph_and_extensions_or_noop`]
    /// so exact idempotent replays discard staged state without bumping `tx_revision` or writing disk (`P0.1`).
    pub fn transact_graph_and_extensions_or_noop<F, R>(
        &mut self,
        mutate: F,
    ) -> Result<R, KernelError>
    where
        F: FnOnce(
            u64,
            &mut hbllm_hcir_graph::GraphState,
            &mut BTreeMap<String, String>,
        ) -> Result<TxOutcome<R>, KernelError>,
    {
        self.ensure_not_fenced()?;
        let _lock = crate::store::acquire_snapshot_os_lock(&self.snapshot_path)?;
        let tx_lock = self.host.partition_tx_lock(&self.ws)?;
        let _tx_guard = tx_lock.lock();
        self.sync_disk_if_clean_locked()?;

        let (base_rev, mut candidate) = self.host.capture_candidate(&self.ws)?;
        let before_exts = candidate.optional_extensions.clone();
        let mut next_graph = candidate.graph.snapshot();
        let mut next_exts = before_exts.clone();
        let out = match mutate(base_rev, &mut next_graph, &mut next_exts)? {
            TxOutcome::ReturnWithoutCommit(val) => return Ok(val),
            TxOutcome::Commit(val) => val,
        };
        for (k, v) in &next_exts {
            if before_exts.get(k) != Some(v) {
                validate_extension_key(k)?;
            }
        }
        for k in before_exts.keys() {
            if !next_exts.contains_key(k) {
                validate_extension_key(k)?;
            }
        }
        candidate.replace_graph_preserving_ownership(next_graph)?;
        candidate.optional_extensions = next_exts;
        candidate.tx_revision = candidate
            .tx_revision
            .checked_add(1)
            .ok_or(KernelError::Exhausted)?;
        self.save_and_install_candidate_locked(base_rev, candidate)?;
        Ok(out)
    }

    /// Atomically mutate graph state and a single validated optional extension, or return
    /// [`TxOutcome::ReturnWithoutCommit`] on exact replay / no-op without bumping revision (`P0.1`).
    pub fn transact_graph_and_extension_or_noop<F, R>(
        &mut self,
        extension_key: &str,
        mutate: F,
    ) -> Result<R, KernelError>
    where
        F: FnOnce(
            u64,
            &mut hbllm_hcir_graph::GraphState,
            Option<&str>,
        ) -> Result<TxOutcome<(Option<String>, R)>, KernelError>,
    {
        validate_extension_key(extension_key)?;
        self.transact_graph_and_extensions_or_noop(|base_rev, next_graph, exts| {
            let prev_ext = exts.get(extension_key).cloned();
            match mutate(base_rev, next_graph, prev_ext.as_deref())? {
                TxOutcome::ReturnWithoutCommit((_, out)) => Ok(TxOutcome::ReturnWithoutCommit(out)),
                TxOutcome::Commit((next_ext, out)) => {
                    if let Some(val) = next_ext {
                        exts.insert(extension_key.to_string(), val);
                    }
                    Ok(TxOutcome::Commit(out))
                }
            }
        })
    }

    /// Atomically mutate graph state and multiple validated optional extensions inside one
    /// write-ahead durable M1 transaction, passing the authoritative `base_rev` resolved
    /// under the snapshot + partition locks (enables atomic legacy-key migration).
    pub fn transact_graph_and_extensions_with_rev<F, R>(
        &mut self,
        mutate: F,
    ) -> Result<R, KernelError>
    where
        F: FnOnce(
            u64,
            &mut hbllm_hcir_graph::GraphState,
            &mut BTreeMap<String, String>,
        ) -> Result<R, KernelError>,
    {
        self.transact_graph_and_extensions_or_noop(|base_rev, next_graph, exts| {
            mutate(base_rev, next_graph, exts).map(TxOutcome::Commit)
        })
    }

    /// Atomically mutate graph state and a single validated optional extension inside one M1 transaction,
    /// passing the authoritative `base_rev` resolved under the snapshot + partition locks (`B3`).
    pub fn transact_graph_and_extension_with_rev<F, R>(
        &mut self,
        extension_key: &str,
        mutate: F,
    ) -> Result<R, KernelError>
    where
        F: FnOnce(
            u64,
            &mut hbllm_hcir_graph::GraphState,
            Option<&str>,
        ) -> Result<(Option<String>, R), KernelError>,
    {
        validate_extension_key(extension_key)?;
        self.transact_graph_and_extensions_with_rev(|base_rev, next_graph, exts| {
            let prev_ext = exts.get(extension_key).cloned();
            let (next_ext, out) = mutate(base_rev, next_graph, prev_ext.as_deref())?;
            if let Some(val) = next_ext {
                exts.insert(extension_key.to_string(), val);
            }
            Ok(out)
        })
    }

    pub fn transact_graph_and_extension<F, R>(
        &mut self,
        extension_key: &str,
        mutate: F,
    ) -> Result<R, KernelError>
    where
        F: FnOnce(
            &mut hbllm_hcir_graph::GraphState,
            Option<&str>,
        ) -> Result<(Option<String>, R), KernelError>,
    {
        self.transact_graph_and_extension_with_rev(extension_key, |_rev, graph, prev| {
            mutate(graph, prev)
        })
    }

    pub fn execute_registered_publish(
        &mut self,
        ticket: &DerivedWorkTicket,
        payload: &str,
    ) -> Result<PublishOutcome, KernelError> {
        self.ensure_not_fenced()?;
        let _lock = crate::store::acquire_snapshot_os_lock(&self.snapshot_path)?;
        let tx_lock = self.host.partition_tx_lock(&self.ws)?;
        let _tx_guard = tx_lock.lock();
        self.verify_disk_revision_locked()?;
        self.execute_registered_publish_staged_locked(ticket, payload)
    }

    pub fn execute_registered_deletion(
        &mut self,
        ticket: &DerivedWorkTicket,
    ) -> Result<PublishOutcome, KernelError> {
        self.ensure_not_fenced()?;
        let _lock = crate::store::acquire_snapshot_os_lock(&self.snapshot_path)?;
        let tx_lock = self.host.partition_tx_lock(&self.ws)?;
        let _tx_guard = tx_lock.lock();
        self.verify_disk_revision_locked()?;
        self.execute_registered_deletion_staged_locked(ticket)
    }

    fn verify_disk_revision_locked(&self) -> Result<(), KernelError> {
        let on_disk = DurableWorkspaceStore::peek_disk_lineage_cached_locked(
            &self.snapshot_path,
            &self.host,
            &self.ws.partition_clone(),
            &self.supported_features,
        )?
        .map(|info| info.payload_digest);
        if on_disk.as_deref() != self.last_disk_digest.as_deref() {
            return Err(KernelError::StaleRevision);
        }
        Ok(())
    }

    fn execute_registered_publish_staged_locked(
        &mut self,
        ticket: &DerivedWorkTicket,
        payload: &str,
    ) -> Result<PublishOutcome, KernelError> {
        if ticket.operation != TicketOperation::Publish {
            return Err(KernelError::Denied);
        }
        let approval = self.host.begin_publish_checked(&self.ws, ticket, payload)?;
        if approval != PublishOutcome::Published {
            return Ok(approval);
        }
        let transformer = self.resolve_transformer(ticket)?.ok_or_else(|| {
            KernelError::UnsupportedSchema(format!(
                "{:?}@{}",
                ticket.projection_kind, ticket.transform_version
            ))
        })?;

        let receipt = transformer.apply_and_persist(ticket, payload)?;
        if ticket.target_id.is_empty() {
            receipt.verify_persistent(transformer.adapter_id(), ticket, payload)?;
        } else {
            receipt.verify_persistent_target(
                transformer.adapter_id(),
                &transformer.target_id(),
                ticket,
                payload,
            )?;
        }

        // Stage confirmation privately and save durably BEFORE exposing completion (`T3`).
        let (base_rev, mut candidate) = self.host.capture_candidate(&self.ws)?;
        let next_rev = candidate
            .tx_revision
            .checked_add(1)
            .ok_or(KernelError::Exhausted)?;
        let outcome = candidate.publication.publish_projection(ticket, payload);
        if outcome == PublishOutcome::Published {
            candidate.tx_revision = next_rev;
            self.save_and_install_candidate_locked(base_rev, candidate)?;
        }
        Ok(outcome)
    }

    fn execute_registered_deletion_staged_locked(
        &mut self,
        ticket: &DerivedWorkTicket,
    ) -> Result<PublishOutcome, KernelError> {
        let approval = self.host.begin_deletion_checked(&self.ws, ticket)?;
        if approval != PublishOutcome::Published {
            return Ok(approval);
        }
        let transformer = self.resolve_transformer(ticket)?.ok_or_else(|| {
            KernelError::UnsupportedSchema(format!(
                "{:?}@{}",
                ticket.projection_kind, ticket.transform_version
            ))
        })?;

        #[cfg(feature = "failpoints")]
        crate::store::fire_pause_hook(crate::store::PersistPausePoint::AfterApprovalBeforeRemoval);

        let expected_target = transformer.target_id();
        let receipt = transformer.remove_and_persist(ticket)?;
        receipt.verify_persistent(transformer.adapter_id(), &expected_target, ticket)?;

        if let Some(expected_path) = transformer.expected_artifact_path() {
            if receipt.artifact_path() != Some(expected_path.as_path()) {
                return Err(KernelError::Conflict);
            }
        }
        let vkey = (
            transformer.adapter_id().to_string(),
            expected_target.clone(),
        );
        let verifier = self.verifiers.get(&vkey).ok_or_else(|| {
            KernelError::UnsupportedSchema(format!(
                "missing AbsenceVerifier for {}@{}",
                transformer.adapter_id(),
                expected_target
            ))
        })?;
        verifier.verify_absent(ticket, &expected_target)?;

        #[cfg(feature = "failpoints")]
        crate::store::fire_pause_hook(
            crate::store::PersistPausePoint::AfterRemovalBeforeConfirmation,
        );

        // Stage confirmation privately and save durably BEFORE exposing completion (`T3`).
        let (base_rev, mut candidate) = self.host.capture_candidate(&self.ws)?;
        let next_rev = candidate
            .tx_revision
            .checked_add(1)
            .ok_or(KernelError::Exhausted)?;
        let outcome = candidate.publication.confirm_deletion(ticket);
        if outcome == PublishOutcome::Published {
            candidate.tx_revision = next_rev;
            self.save_and_install_candidate_locked(base_rev, candidate)?;
        }
        Ok(outcome)
    }

    /// Read-only access to the underlying `Host` authority.
    pub fn host(&self) -> &Host {
        &self.host
    }

    /// Direct O(log n) lookup of a kernel-owned durable replay record (`B02`).
    pub fn get_replay_record(
        &self,
        idempotency_key: &str,
    ) -> Result<Option<DurableReplayRecord>, KernelError> {
        self.host.get_replay_record(&self.ws, idempotency_key)
    }

    /// Safely verify disk snapshot presence, freshness, hash-linked state ancestry
    /// (independent of `replay_records`, `R31-02`), and monotonic replay lineage,
    /// refreshing ONLY if local live state has zero unpersisted modifications.
    fn sync_disk_if_clean_locked(&mut self) -> Result<(), KernelError> {
        self.host.ensure_no_volatile_turns(&self.ws)?;
        let live_rev = self.host.tx_revision(&self.ws)?;
        let disk_info = DurableWorkspaceStore::peek_disk_lineage_cached_locked(
            &self.snapshot_path,
            &self.host,
            &self.ws.partition_clone(),
            &self.supported_features,
        )?;
        match (self.last_disk_digest.as_deref(), disk_info) {
            (Some(_), None) => Err(KernelError::Io(
                "authoritative snapshot missing on disk".to_string(),
            )),
            (None, None) => {
                if live_rev != self.last_disk_revision {
                    return Err(KernelError::DirtyLocalState);
                }
                Ok(())
            }
            (Some(exp), Some(info)) if exp == info.payload_digest => {
                if live_rev != self.last_disk_revision {
                    return Err(KernelError::DirtyLocalState);
                }
                Ok(())
            }
            (Some(exp), Some(info)) => {
                if live_rev != self.last_disk_revision {
                    return Err(KernelError::DirtyLocalState);
                }
                if info.tx_revision < self.last_disk_revision {
                    return Err(KernelError::StaleRevision);
                }
                if info.tx_revision == self.last_disk_revision {
                    return Err(KernelError::Conflict);
                }
                // R31-02: Verify true state ancestry INDEPENDENT of `replay_records`.
                // `exp` MUST appear in the incoming snapshot's verified `parent_digest` /
                // `lineage_digests` chain (within `LINEAGE_HISTORY_WINDOW`).
                let proven_ancestor = info.parent_digest.as_deref() == Some(exp)
                    || info.lineage_digests.iter().any(|d| d == exp);
                if !proven_ancestor {
                    return Err(KernelError::Conflict);
                }
                let local_replay = self.host.durable_replay_records_snapshot(&self.ws)?;
                for (k, local_rec) in &local_replay {
                    match info.replay_records.get(k) {
                        Some(inc_rec) if inc_rec == local_rec => {}
                        _ => return Err(KernelError::Conflict),
                    }
                }
                let (_h, refreshed, new_rev) = DurableWorkspaceStore::restore_owned_locked(
                    &self.snapshot_path,
                    &self.host,
                    &self.ws,
                    Some(self.last_disk_revision),
                    &self.supported_features,
                )?;
                self.last_disk_digest = Some(refreshed);
                self.last_disk_revision = new_rev;
                Ok(())
            }
            (None, Some(_info)) => {
                if live_rev != self.last_disk_revision {
                    return Err(KernelError::DirtyLocalState);
                }
                let (_h, refreshed, new_rev) = DurableWorkspaceStore::restore_owned_locked(
                    &self.snapshot_path,
                    &self.host,
                    &self.ws,
                    Some(self.last_disk_revision),
                    &self.supported_features,
                )?;
                self.last_disk_digest = Some(refreshed);
                self.last_disk_revision = new_rev;
                Ok(())
            }
        }
    }

    /// Lookup a validated **durable** replay record BEFORE running expensive cognitive
    /// evaluation (`R29-06`). Never holds kernel locks during caller's cognitive work!
    pub fn lookup_durable_replay_if_clean(
        &mut self,
        receipt_kind: &str,
        idempotency_key: &str,
        payload_digest: &str,
    ) -> Result<Option<DurableReplayRecord>, KernelError> {
        if idempotency_key.is_empty() || payload_digest.is_empty() || receipt_kind.is_empty() {
            return Err(KernelError::InvalidReceipt(
                "idempotency_key, receipt_kind, and payload_digest must be non-empty".to_string(),
            ));
        }
        let _lock = crate::store::acquire_snapshot_os_lock(&self.snapshot_path)?;
        let tx_lock = self.host.partition_tx_lock(&self.ws)?;
        let _tx_guard = tx_lock.lock();
        self.ensure_not_fenced()?;
        self.sync_disk_if_clean_locked()?;
        if let Some(existing) = self.host.get_replay_record(&self.ws, idempotency_key)? {
            existing.validate(
                idempotency_key,
                &self.ws.partition_clone(),
                self.last_disk_revision,
            )?;
            if existing.receipt_kind != receipt_kind {
                return Err(KernelError::ReceiptKindMismatch);
            }
            if existing.payload_digest != payload_digest {
                return Err(KernelError::IdempotencyMismatch);
            }
            return Ok(Some(existing));
        }
        Ok(None)
    }

    /// Execute a single durable, atomic, workspace-scoped cognitive turn through the
    /// existing M1 write-ahead private candidate persistence architecture (`R29-01`–`R29-07`).
    #[allow(clippy::too_many_arguments)]
    pub fn execute_durable_turn<F, C>(
        &mut self,
        receipt_kind: &str,
        idempotency_key: &str,
        payload_digest: &str,
        staged_nodes: Vec<FastNode>,
        build_response_json: F,
        before_commit: C,
    ) -> Result<(DurableReplayRecord, bool), KernelError>
    where
        F: FnOnce(u64, usize) -> Result<String, KernelError>,
        C: FnOnce() -> Result<(), KernelError>,
    {
        self.execute_durable_turn_checked(
            receipt_kind,
            idempotency_key,
            payload_digest,
            None,
            staged_nodes,
            build_response_json,
            before_commit,
        )
    }

    /// Same as [`Self::execute_durable_turn`], additionally asserting `base_rev == expected`
    /// INSIDE the authoritative `partition_tx_lock` right before committing (`B2`).
    /// Prevents persisting cognitive evaluations computed against a stale `ReadView`.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_durable_turn_checked<F, C>(
        &mut self,
        receipt_kind: &str,
        idempotency_key: &str,
        payload_digest: &str,
        expected_base_revision: Option<u64>,
        staged_nodes: Vec<FastNode>,
        build_response_json: F,
        before_commit: C,
    ) -> Result<(DurableReplayRecord, bool), KernelError>
    where
        F: FnOnce(u64, usize) -> Result<String, KernelError>,
        C: FnOnce() -> Result<(), KernelError>,
    {
        if idempotency_key.is_empty() || payload_digest.is_empty() || receipt_kind.is_empty() {
            return Err(KernelError::InvalidReceipt(
                "idempotency_key, receipt_kind, and payload_digest must be non-empty".to_string(),
            ));
        }
        let _lock = crate::store::acquire_snapshot_os_lock(&self.snapshot_path)?;
        let tx_lock = self.host.partition_tx_lock(&self.ws)?;
        let _tx_guard = tx_lock.lock();
        self.ensure_not_fenced()?;
        self.sync_disk_if_clean_locked()?;

        if let Some(existing) = self.host.get_replay_record(&self.ws, idempotency_key)? {
            existing.validate(
                idempotency_key,
                &self.ws.partition_clone(),
                self.last_disk_revision,
            )?;
            if existing.receipt_kind != receipt_kind {
                return Err(KernelError::ReceiptKindMismatch);
            }
            if existing.payload_digest != payload_digest {
                return Err(KernelError::IdempotencyMismatch);
            }
            return Ok((existing, true));
        }

        // Stage ALL mutations + validated versioned replay envelope privately (`R29-01`, `R29-03`).
        let (base_rev, mut candidate) = self.host.capture_candidate(&self.ws)?;
        if let Some(exp_rev) = expected_base_revision {
            if base_rev != exp_rev {
                return Err(KernelError::StaleRevision);
            }
        }
        if candidate.replay_records.len() >= self.max_replay_records {
            return Err(KernelError::ReplayCapacityExceeded);
        }
        let next_rev = candidate
            .tx_revision
            .checked_add(1)
            .ok_or(KernelError::Exhausted)?;
        let mut next_graph = candidate.graph.snapshot();
        for node in staged_nodes {
            next_graph = next_graph.with_node_added(node);
        }
        let predicted_count = next_graph.node_count();
        candidate.replace_graph_preserving_ownership(next_graph)?;
        candidate.tx_revision = next_rev;

        // Deterministic pre-commit cancellation hook (`B04`, `R29-07`).
        before_commit()?;

        let response_json = build_response_json(next_rev, predicted_count)?;
        let rec = DurableReplayRecord::new_validated(
            receipt_kind,
            idempotency_key,
            self.ws.partition_clone(),
            payload_digest,
            response_json,
            next_rev,
        )?;
        candidate
            .replay_records
            .insert(idempotency_key.to_string(), rec.clone());

        // Single authoritative write-ahead durable commit (`save_and_install_candidate_locked`).
        self.save_and_install_candidate_locked(base_rev, candidate)?;
        Ok((rec, false))
    }

    fn recover_pending_internal_locked(&mut self) -> Result<usize, KernelError> {
        let mut recovered = 0usize;
        let pending = self.host.pending_tickets(&self.ws)?;
        for ticket in pending {
            let Some(payload) = self.host.live_payload_for(&self.ws, &ticket.doc_id)? else {
                continue;
            };
            if self.resolve_transformer(&ticket)?.is_none() {
                continue;
            }
            let out = self.execute_registered_publish_staged_locked(&ticket, &payload)?;
            if out == PublishOutcome::Published {
                recovered += 1;
            }
        }
        let pending_deletes = self.host.pending_deletion_tickets(&self.ws)?;
        for ticket in pending_deletes {
            if self.resolve_transformer(&ticket)?.is_none() {
                continue;
            }
            let out = self.execute_registered_deletion_staged_locked(&ticket)?;
            if out == PublishOutcome::Published {
                recovered += 1;
            }
        }
        Ok(recovered)
    }
}
