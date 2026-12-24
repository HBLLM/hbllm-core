//! Integrated single-authority production workspace runtime (Sessions 16–20).
//!
//! Guarantees:
//! - Lock order strictly: `os_lock -> partition_tx_lock -> HostState mutex`.
//! - Private staged candidate (`capture_candidate` -> `save_candidate_locked` ->
//!   `commit_candidate_if_revision`): concurrent readers on the same `Host` see
//!   ONLY committed state while a save is paused or failing (`M1-19-02`).
//! - `Host::set_access`/`revoke` share `partition_tx_lock` with publication and
//!   deletion, giving ONE unambiguous authorization point (`M1-19-04`).
//! - Same-file version upgrades share a physical namespace `(kind, target_id)` and
//!   replace in place via upsert — never issuing an unconditional delete for the
//!   older version (`M1-19-01`).
//! - Independent `AbsenceVerifier` reopens persisted storage and checks exact
//!   scoped absence across every span — a bare caller boolean can never prove
//!   deletion (`M1-19-03`).
//! - Post-rename `UncertainCommit` fences ALL handles on the partition until
//!   verified reopen (`M1-19-02`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use hbllm_hcir_graph::FastNode;

use crate::authority::{Host, KernelError, WorkspaceHandle};
use crate::publication::{
    DerivedWorkTicket, DurableDeletionReceipt, DurableIndexReceipt, ProjectionKind, PublishOutcome,
    TicketOperation,
};
use crate::store::DurableWorkspaceStore;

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
///
/// Both persistence AND verified absence deletion are mandatory.
pub trait ProjectionTransformer: Send + Sync {
    fn adapter_id(&self) -> &'static str;
    fn projection_kind(&self) -> ProjectionKind;
    fn transform_version(&self) -> &'static str;

    /// Stable logical/physical destination identifier independent of Rust layout
    /// or process-local pointers. Defaults to `adapter_id()` for single-target adapters.
    fn target_id(&self) -> String {
        self.adapter_id().to_string()
    }

    /// Expected on-disk artifact path resolved independently of any receipt returned
    /// by `remove_and_persist` (`M1-19-03`).
    fn expected_artifact_path(&self) -> Option<PathBuf> {
        None
    }

    /// Optional independent absence verifier bound to this transformer's storage format.
    fn absence_verifier(&self) -> Option<Arc<dyn AbsenceVerifier>> {
        None
    }

    /// Render, durably persist, and return a file-backed `DurableIndexReceipt`
    /// bound to `adapter_id()`, `target_id()`, and `ticket`.
    fn apply_and_persist(
        &self,
        ticket: &DerivedWorkTicket,
        payload: &str,
    ) -> Result<DurableIndexReceipt, KernelError>;

    /// Durably remove derived representations for a tombstoned/superseded `ticket`
    /// and return a `DurableDeletionReceipt` proving verified absence.
    /// Must be idempotent across crash recovery replays.
    fn remove_and_persist(
        &self,
        ticket: &DerivedWorkTicket,
    ) -> Result<DurableDeletionReceipt, KernelError>;
}

type TransformerKey = (ProjectionKind, String, String, String);

/// Ordinary production workspace runtime performing automatic startup recovery,
/// private candidate staging, single-point deletion authorization, independent
/// absence verification, and partition-wide fencing on uncertain commits.
pub struct WorkspaceRuntime {
    host: Host,
    ws: WorkspaceHandle,
    snapshot_path: PathBuf,
    last_disk_digest: Option<String>,
    max_snapshot_bytes: Option<usize>,
    fenced: bool,
    transformers: BTreeMap<TransformerKey, Arc<dyn ProjectionTransformer>>,
    /// Independently registered verifiers keyed by `(adapter_id, target_id)` (`M1-19-03`).
    verifiers: BTreeMap<(String, String), Arc<dyn AbsenceVerifier>>,
}

impl WorkspaceRuntime {
    /// Open or initialize a workspace using the ordinary production startup path.
    /// Rejects ambiguous duplicate transformer registrations (including two adapters
    /// sharing `(kind, target_id, transform_version)`) with `KernelError::Conflict`.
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

        // Strict lock order: os_lock -> partition_tx_lock -> HostState mutex.
        let _lock = crate::store::acquire_os_lock(&snapshot_path)?;
        let tx_lock = host.partition_tx_lock(&ws)?;
        let _tx_guard = tx_lock.lock();

        let last_disk_digest = if snapshot_path.exists() {
            let (_hash, digest, _rev) = DurableWorkspaceStore::restore_owned_locked(
                &snapshot_path,
                &host,
                &ws,
                None,
                supported_features,
            )?;
            Some(digest)
        } else {
            None
        };

        let mut rt = Self {
            host,
            ws,
            snapshot_path,
            last_disk_digest,
            max_snapshot_bytes: None,
            fenced: false,
            transformers: registry,
            verifiers,
        };

        let recovered = rt.recover_pending_internal_locked()?;
        if recovered > 0 {
            let (_hash, digest) = DurableWorkspaceStore::save_owned_locked(
                &rt.snapshot_path,
                &rt.host,
                &rt.ws,
                rt.last_disk_digest.as_deref(),
                rt.max_snapshot_bytes,
            )
            .inspect_err(|err| {
                if matches!(err, KernelError::UncertainCommit(_)) {
                    rt.fenced = true;
                    rt.host.fence_partition(&rt.ws);
                }
            })?;
            rt.last_disk_digest = Some(digest);
        }
        Ok((rt, recovered))
    }

    /// Register an independent format-specific absence verifier for `(adapter_id, target_id)`.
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

    /// Commit a graph node and schedule derived projections using **private candidate staging**
    /// (`M1-19-02`): live `HostState` is NOT mutated until the durable pending snapshot succeeds!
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

        let _lock = crate::store::acquire_os_lock(&self.snapshot_path)?;
        let tx_lock = self.host.partition_tx_lock(&self.ws)?;
        let _tx_guard = tx_lock.lock();
        self.verify_disk_revision_locked()?;

        // Stage privately — concurrent readers on the same Host see ONLY committed data!
        let (base_rev, mut candidate) = self.host.capture_candidate(&self.ws)?;
        let pkey = self.ws.partition_key();
        let (rev, tickets) =
            candidate.commit_knowledge_with_targets_local(pkey, node, doc_id, content, &targets)?;

        match DurableWorkspaceStore::save_candidate_locked(
            &self.snapshot_path,
            &self.host,
            &self.ws,
            &candidate,
            self.last_disk_digest.as_deref(),
            self.max_snapshot_bytes,
        ) {
            Ok((_hash, pending_digest)) => {
                self.host
                    .commit_candidate_if_revision(&self.ws, base_rev, candidate)?;
                self.last_disk_digest = Some(pending_digest);
            }
            Err(err @ KernelError::UncertainCommit(_)) => {
                self.fenced = true;
                self.host.fence_partition(&self.ws);
                return Err(err);
            }
            Err(err) => {
                // Live HostState was NEVER mutated! Zero leaked reads, zero rollback risk.
                return Err(err);
            }
        }

        // Execute publish tickets first, then any stale cross-destination deletion tickets.
        for ticket in tickets
            .iter()
            .filter(|t| t.operation == TicketOperation::Publish)
        {
            let out = self.execute_registered_publish_locked(ticket, content)?;
            if out == PublishOutcome::Conflict || out == PublishOutcome::Superseded {
                return Err(KernelError::Conflict);
            }
        }
        for ticket in tickets
            .iter()
            .filter(|t| t.operation == TicketOperation::Delete)
        {
            if self.resolve_transformer(ticket)?.is_some() {
                let out = self.execute_registered_deletion_locked(ticket)?;
                if out == PublishOutcome::Conflict || out == PublishOutcome::Superseded {
                    return Err(KernelError::Conflict);
                }
            }
        }

        let (_hash, final_digest) = DurableWorkspaceStore::save_owned_locked(
            &self.snapshot_path,
            &self.host,
            &self.ws,
            self.last_disk_digest.as_deref(),
            self.max_snapshot_bytes,
        )
        .inspect_err(|_| {
            self.fenced = true;
            self.host.fence_partition(&self.ws);
        })?;
        self.last_disk_digest = Some(final_digest);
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

    /// Tombstone `doc_id` using private candidate staging (`M1-19-02`), deriving all
    /// deletion obligations strictly from durable state (`D3`).
    pub fn tombstone_and_publish(&mut self, doc_id: &str) -> Result<u64, KernelError> {
        self.ensure_not_fenced()?;
        let _lock = crate::store::acquire_os_lock(&self.snapshot_path)?;
        let tx_lock = self.host.partition_tx_lock(&self.ws)?;
        let _tx_guard = tx_lock.lock();
        self.verify_disk_revision_locked()?;

        let (base_rev, mut candidate) = self.host.capture_candidate(&self.ws)?;
        let pkey = self.ws.partition_key();
        let (rev, del_tickets) = candidate.tombstone_knowledge_derived_local(&pkey, doc_id)?;

        match DurableWorkspaceStore::save_candidate_locked(
            &self.snapshot_path,
            &self.host,
            &self.ws,
            &candidate,
            self.last_disk_digest.as_deref(),
            self.max_snapshot_bytes,
        ) {
            Ok((_hash, pending_digest)) => {
                self.host
                    .commit_candidate_if_revision(&self.ws, base_rev, candidate)?;
                self.last_disk_digest = Some(pending_digest);
            }
            Err(err @ KernelError::UncertainCommit(_)) => {
                self.fenced = true;
                self.host.fence_partition(&self.ws);
                return Err(err);
            }
            Err(err) => {
                return Err(err);
            }
        }

        let mut progressed = false;
        let mut first_err: Option<KernelError> = None;
        for ticket in &del_tickets {
            match self.resolve_transformer(ticket) {
                Ok(Some(_)) => match self.execute_registered_deletion_locked(ticket) {
                    Ok(PublishOutcome::Published) => progressed = true,
                    Ok(PublishOutcome::DuplicateReceipt) => {}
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

        if progressed {
            let (_hash, final_digest) = DurableWorkspaceStore::save_owned_locked(
                &self.snapshot_path,
                &self.host,
                &self.ws,
                self.last_disk_digest.as_deref(),
                self.max_snapshot_bytes,
            )
            .inspect_err(|_| {
                self.fenced = true;
                self.host.fence_partition(&self.ws);
            })?;
            self.last_disk_digest = Some(final_digest);
        }

        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(rev)
    }

    pub fn persist(&mut self) -> Result<(String, String), KernelError> {
        self.ensure_not_fenced()?;
        let _lock = crate::store::acquire_os_lock(&self.snapshot_path)?;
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
                self.host.fence_partition(&self.ws);
            }
        })?;
        self.last_disk_digest = Some(digest.clone());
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

    /// Stage optional extension update privately and persist (`M1-19-02`).
    pub fn set_optional_extension_and_persist(
        &mut self,
        key: impl Into<String>,
        value: impl Into<String>,
    ) -> Result<(), KernelError> {
        self.ensure_not_fenced()?;
        let _lock = crate::store::acquire_os_lock(&self.snapshot_path)?;
        let tx_lock = self.host.partition_tx_lock(&self.ws)?;
        let _tx_guard = tx_lock.lock();
        self.verify_disk_revision_locked()?;
        let (base_rev, mut candidate) = self.host.capture_candidate(&self.ws)?;
        candidate
            .optional_extensions
            .insert(key.into(), value.into());
        candidate.tx_revision = candidate
            .tx_revision
            .checked_add(1)
            .ok_or(KernelError::Exhausted)?;
        match DurableWorkspaceStore::save_candidate_locked(
            &self.snapshot_path,
            &self.host,
            &self.ws,
            &candidate,
            self.last_disk_digest.as_deref(),
            self.max_snapshot_bytes,
        ) {
            Ok((_hash, digest)) => {
                self.host
                    .commit_candidate_if_revision(&self.ws, base_rev, candidate)?;
                self.last_disk_digest = Some(digest);
                Ok(())
            }
            Err(err @ KernelError::UncertainCommit(_)) => {
                self.fenced = true;
                self.host.fence_partition(&self.ws);
                Err(err)
            }
            Err(err) => Err(err),
        }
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

    pub fn execute_registered_publish(
        &mut self,
        ticket: &DerivedWorkTicket,
        payload: &str,
    ) -> Result<PublishOutcome, KernelError> {
        self.ensure_not_fenced()?;
        let _lock = crate::store::acquire_os_lock(&self.snapshot_path)?;
        let tx_lock = self.host.partition_tx_lock(&self.ws)?;
        let _tx_guard = tx_lock.lock();
        self.verify_disk_revision_locked()?;
        let out = self.execute_registered_publish_locked(ticket, payload)?;
        if out == PublishOutcome::Published {
            let (_hash, digest) = DurableWorkspaceStore::save_owned_locked(
                &self.snapshot_path,
                &self.host,
                &self.ws,
                self.last_disk_digest.as_deref(),
                self.max_snapshot_bytes,
            )
            .inspect_err(|_| {
                self.fenced = true;
                self.host.fence_partition(&self.ws);
            })?;
            self.last_disk_digest = Some(digest);
        }
        Ok(out)
    }

    pub fn execute_registered_deletion(
        &mut self,
        ticket: &DerivedWorkTicket,
    ) -> Result<PublishOutcome, KernelError> {
        self.ensure_not_fenced()?;
        let _lock = crate::store::acquire_os_lock(&self.snapshot_path)?;
        let tx_lock = self.host.partition_tx_lock(&self.ws)?;
        let _tx_guard = tx_lock.lock();
        self.verify_disk_revision_locked()?;
        let out = self.execute_registered_deletion_locked(ticket)?;
        if out == PublishOutcome::Published {
            let (_hash, digest) = DurableWorkspaceStore::save_owned_locked(
                &self.snapshot_path,
                &self.host,
                &self.ws,
                self.last_disk_digest.as_deref(),
                self.max_snapshot_bytes,
            )
            .inspect_err(|_| {
                self.fenced = true;
                self.host.fence_partition(&self.ws);
            })?;
            self.last_disk_digest = Some(digest);
        }
        Ok(out)
    }

    fn verify_disk_revision_locked(&self) -> Result<(), KernelError> {
        let on_disk = DurableWorkspaceStore::peek_disk_digest_locked(&self.snapshot_path)?;
        if on_disk.as_deref() != self.last_disk_digest.as_deref() {
            return Err(KernelError::StaleRevision);
        }
        Ok(())
    }

    fn execute_registered_publish_locked(
        &self,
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
        self.host.confirm_publish_checked(&self.ws, ticket, payload)
    }

    fn execute_registered_deletion_locked(
        &self,
        ticket: &DerivedWorkTicket,
    ) -> Result<PublishOutcome, KernelError> {
        // Authorize FIRST under partition_tx_lock before resolving/invoking ANY removal.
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

        let expected_target = transformer.target_id();
        let receipt = transformer.remove_and_persist(ticket)?;
        receipt.verify_persistent(transformer.adapter_id(), &expected_target, ticket)?;

        // M1-19-03: Reject wrong artifact path when expected path is configured.
        if let Some(expected_path) = transformer.expected_artifact_path() {
            if receipt.artifact_path() != Some(expected_path.as_path()) {
                return Err(KernelError::Conflict);
            }
        }

        // M1-19-03: Independently reopen persisted storage and verify exact scoped
        // absence across every span — a caller boolean alone cannot prove deletion.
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
        self.host.confirm_deletion_checked(&self.ws, ticket)
    }

    fn recover_pending_internal_locked(&self) -> Result<usize, KernelError> {
        let mut recovered = 0usize;
        let pending = self.host.pending_tickets(&self.ws)?;
        for ticket in pending {
            let Some(payload) = self.host.live_payload_for(&self.ws, &ticket.doc_id)? else {
                continue;
            };
            if self.resolve_transformer(&ticket)?.is_none() {
                continue;
            }
            let out = self.execute_registered_publish_locked(&ticket, &payload)?;
            if out == PublishOutcome::Published {
                recovered += 1;
            }
        }
        let pending_deletes = self.host.pending_deletion_tickets(&self.ws)?;
        for ticket in pending_deletes {
            if self.resolve_transformer(&ticket)?.is_none() {
                continue;
            }
            let out = self.execute_registered_deletion_locked(&ticket)?;
            if out == PublishOutcome::Published {
                recovered += 1;
            }
        }
        Ok(recovered)
    }
}
