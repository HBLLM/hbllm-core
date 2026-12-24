//! Integrated single-authority production workspace runtime (Sessions 16–19).
//!
//! Guarantees:
//! - ONE OS-managed `File::lock()` spans disk revision revalidation, durable intent
//!   persistence, non-mutating approval (`begin_publish_checked` / `begin_deletion_checked`),
//!   adapter persistence/deletion, strict receipt verification, phase-2 confirmation,
//!   and final snapshot persistence.
//! - Deletion approval precedes ANY `remove_and_persist` call, sharing the exact same
//!   ticket predicate as confirmation.
//! - Deletion obligations are derived strictly from durable state (never from the
//!   transformer registry), keyed by `(operation, kind, adapter_id, target_id, version)`.
//! - Missing adapters keep obligations durably pending (never claiming completion) and
//!   automatically recover once the exact adapter returns.
//! - Post-rename `UncertainCommit` or post-adapter confirmation failure fences the
//!   runtime until safe reopen instead of blindly rolling back.
//! - Pre-rename persistence failure restores the rollback checkpoint strictly via CAS
//!   (`restore_rollback_checkpoint_if_revision`) so another handle's write is never clobbered.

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

/// Ordinary production workspace runtime performing automatic startup recovery
/// (for both pending publications AND pending deletions) under one OS lock,
/// authorized deletion before adapter mutation, fencing on uncertain commits,
/// and CAS rollback on pre-rename persistence failure.
pub struct WorkspaceRuntime {
    host: Host,
    ws: WorkspaceHandle,
    snapshot_path: PathBuf,
    last_disk_digest: Option<String>,
    max_snapshot_bytes: Option<usize>,
    fenced: bool,
    transformers: BTreeMap<TransformerKey, Arc<dyn ProjectionTransformer>>,
}

impl WorkspaceRuntime {
    /// Open or initialize a workspace using the ordinary production startup path.
    /// Rejects ambiguous duplicate transformer registrations with `KernelError::Conflict`.
    /// Holds ONE OS lock across restore, automatic recovery (publications & deletions),
    /// and final converged persist so no writer can sneak in between replay and persist.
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
        for t in transformers {
            let key = (
                t.projection_kind(),
                t.adapter_id().to_string(),
                t.target_id(),
                t.transform_version().to_string(),
            );
            if registry.contains_key(&key) {
                return Err(KernelError::Conflict);
            }
            registry.insert(key, t);
        }

        let _lock = crate::store::acquire_os_lock(&snapshot_path)?;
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
        };

        // Automatic startup recovery WITHOUT explicit recovery commands.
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
                }
            })?;
            rt.last_disk_digest = Some(digest);
        }
        Ok((rt, recovered))
    }

    pub fn set_max_snapshot_bytes(&mut self, max_bytes: Option<usize>) {
        self.max_snapshot_bytes = max_bytes;
    }

    pub fn is_fenced(&self) -> bool {
        self.fenced
    }

    /// Resolve a transformer by exact `(kind, adapter_id, target_id, transform_version)`.
    /// Falls back to matching `(kind, transform_version)` ONLY for migrated legacy tickets
    /// where `adapter_id` is empty — and only if exactly ONE transformer matches.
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

    /// Commit a graph node and schedule derived projections atomically under ONE OS lock.
    /// Automatically schedules `Delete` obligations for any prior materialized/pending
    /// physical target NOT replaced by the new target set (D4).
    /// Blocks recreation with `KernelError::Conflict` while deletions remain pending (D5).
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
        self.verify_disk_revision_locked()?;

        let checkpoint = self.host.capture_rollback_checkpoint(&self.ws)?;
        let (rev, tickets) = self
            .ws
            .commit_port()
            .commit_knowledge_with_targets(node, doc_id, content, &targets)?;

        match DurableWorkspaceStore::save_owned_locked(
            &self.snapshot_path,
            &self.host,
            &self.ws,
            self.last_disk_digest.as_deref(),
            self.max_snapshot_bytes,
        ) {
            Ok((_hash, pending_digest)) => {
                self.last_disk_digest = Some(pending_digest);
            }
            Err(err @ KernelError::UncertainCommit(_)) => {
                // Rename may have succeeded! Do NOT roll back; fence runtime until reopen.
                self.fenced = true;
                return Err(err);
            }
            Err(err) => {
                let _ = self
                    .host
                    .restore_rollback_checkpoint_if_revision(&self.ws, checkpoint, rev);
                return Err(err);
            }
        }

        // Execute publish tickets first, then any stale-copy deletion tickets (D4).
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
            match self.resolve_transformer(ticket)? {
                Some(_) => {
                    let out = self.execute_registered_deletion_locked(ticket)?;
                    if out == PublishOutcome::Conflict || out == PublishOutcome::Superseded {
                        return Err(KernelError::Conflict);
                    }
                }
                None => {
                    // Keep stale target durably owed until its exact adapter returns.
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

    /// Tombstone `doc_id` deriving ALL deletion obligations strictly from durable state
    /// (never from the transformer registry). Any obligation whose exact adapter is absent
    /// stays durably pending until that adapter returns (D3).
    pub fn tombstone_and_publish(&mut self, doc_id: &str) -> Result<u64, KernelError> {
        self.ensure_not_fenced()?;
        let _lock = crate::store::acquire_os_lock(&self.snapshot_path)?;
        self.verify_disk_revision_locked()?;

        let checkpoint = self.host.capture_rollback_checkpoint(&self.ws)?;
        let (rev, del_tickets) = self.ws.commit_port().tombstone_knowledge_derived(doc_id)?;

        match DurableWorkspaceStore::save_owned_locked(
            &self.snapshot_path,
            &self.host,
            &self.ws,
            self.last_disk_digest.as_deref(),
            self.max_snapshot_bytes,
        ) {
            Ok((_hash, pending_digest)) => {
                self.last_disk_digest = Some(pending_digest);
            }
            Err(err @ KernelError::UncertainCommit(_)) => {
                self.fenced = true;
                return Err(err);
            }
            Err(err) => {
                let _ = self
                    .host
                    .restore_rollback_checkpoint_if_revision(&self.ws, checkpoint, rev);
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
                Ok(None) => {
                    // Missing adapter: keep obligation durably owed; never claim completion.
                }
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
        self.ensure_not_fenced()?;
        let _lock = crate::store::acquire_os_lock(&self.snapshot_path)?;
        self.verify_disk_revision_locked()?;
        let checkpoint = self.host.capture_rollback_checkpoint(&self.ws)?;
        self.ws.commit_port().set_optional_extension(key, value)?;
        let mutated_rev = self.host.tx_revision(&self.ws)?;
        match DurableWorkspaceStore::save_owned_locked(
            &self.snapshot_path,
            &self.host,
            &self.ws,
            self.last_disk_digest.as_deref(),
            self.max_snapshot_bytes,
        ) {
            Ok((_hash, digest)) => {
                self.last_disk_digest = Some(digest);
                Ok(())
            }
            Err(err @ KernelError::UncertainCommit(_)) => {
                self.fenced = true;
                Err(err)
            }
            Err(err) => {
                let _ = self.host.restore_rollback_checkpoint_if_revision(
                    &self.ws,
                    checkpoint,
                    mutated_rev,
                );
                Err(err)
            }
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

    /// Execute coordinated publication with disk revision check, non-mutating approval,
    /// adapter persistence, strict receipt verification, confirmation, and durable persist.
    pub fn execute_registered_publish(
        &mut self,
        ticket: &DerivedWorkTicket,
        payload: &str,
    ) -> Result<PublishOutcome, KernelError> {
        self.ensure_not_fenced()?;
        let _lock = crate::store::acquire_os_lock(&self.snapshot_path)?;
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
            })?;
            self.last_disk_digest = Some(digest);
        }
        Ok(out)
    }

    /// Execute coordinated deletion: validates disk revision AND authorizes the deletion
    /// ticket via `begin_deletion_checked` **BEFORE** invoking `transformer.remove_and_persist`.
    /// Persists confirmation durably before returning `PublishOutcome::Published`.
    pub fn execute_registered_deletion(
        &mut self,
        ticket: &DerivedWorkTicket,
    ) -> Result<PublishOutcome, KernelError> {
        self.ensure_not_fenced()?;
        let _lock = crate::store::acquire_os_lock(&self.snapshot_path)?;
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
        // Authorize FIRST before resolving/invoking ANY adapter removal (Section 2).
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

        let receipt = transformer.remove_and_persist(ticket)?;
        receipt.verify_persistent(transformer.adapter_id(), &transformer.target_id(), ticket)?;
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
                // Missing adapter: keep obligation durably pending until adapter returns.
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
                // Missing adapter: keep obligation durably owed (D3); never claim completion.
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
