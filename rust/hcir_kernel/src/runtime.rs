//! Integrated single-authority production workspace runtime (Sessions 16–18).
//!
//! Wraps the existing `Host`, `WorkspaceHandle`, and `DurableWorkspaceStore` with
//! registered `ProjectionTransformer` implementations. Zero duplicate transaction
//! authorities, zero parallel knowledge stores, zero Python fallback.
//!
//! Guarantees:
//! - Inside one OS-managed `File::lock()`, authoritative persisted revision on disk
//!   is revalidated BEFORE any derived storage mutation (`apply_and_persist` or
//!   `remove_and_persist`), preventing stale processes/runtimes from touching indexes.
//! - Failed snapshot persistence rolls back the in-memory `HostState` checkpoint so
//!   rejected mutations are never visible through live workspace handles.
//! - Tombstones record durable `pending_deletions_by_kind` for every affected
//!   projection and are automatically recovered on ordinary `open_or_init`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use hbllm_hcir_graph::FastNode;

use crate::authority::{Host, KernelError, WorkspaceHandle};
use crate::publication::{DerivedWorkTicket, DurableIndexReceipt, ProjectionKind, PublishOutcome};
use crate::store::DurableWorkspaceStore;

/// Registered projection transformer owning a specific `(ProjectionKind, transform_version)`
/// pair and storage adapter identity.
///
/// Both persistence AND deletion are mandatory — no silent no-op deletion default exists.
pub trait ProjectionTransformer: Send + Sync {
    fn adapter_id(&self) -> &'static str;
    fn projection_kind(&self) -> ProjectionKind;
    fn transform_version(&self) -> &'static str;

    /// Render, durably persist, and return a file-backed `DurableIndexReceipt`
    /// bound to `adapter_id()` and `ticket`.
    fn apply_and_persist(
        &self,
        ticket: &DerivedWorkTicket,
        payload: &str,
    ) -> Result<DurableIndexReceipt, KernelError>;

    /// Durably remove derived representations for a tombstoned `ticket`.
    /// Must be idempotent across crash recovery replays.
    fn remove_and_persist(&self, ticket: &DerivedWorkTicket) -> Result<(), KernelError>;
}

/// Ordinary production workspace runtime performing automatic startup recovery
/// (for both pending publications AND pending deletions), disk-revision-checked
/// coordinated publication/deletion under one OS lock, and atomic rollback on
/// persistence failure.
pub struct WorkspaceRuntime {
    host: Host,
    ws: WorkspaceHandle,
    snapshot_path: PathBuf,
    last_disk_digest: Option<String>,
    max_snapshot_bytes: Option<usize>,
    transformers: BTreeMap<(ProjectionKind, String), Arc<dyn ProjectionTransformer>>,
}

impl WorkspaceRuntime {
    /// Open or initialize a workspace using the ordinary production startup path:
    /// 1. Opens authorized `WorkspaceHandle` from `host`.
    /// 2. If `snapshot_path` exists, restores graph + `tx_revision` + publication ledger +
    ///    tombstones + pending publications + pending deletions + optional schema extensions
    ///    atomically.
    /// 3. Automatically discovers and recovers every pending publication ticket AND every
    ///    pending deletion ticket using its exact registered `(projection_kind, transform_version)`
    ///    transformer and strict on-disk `DurableIndexReceipt::verify_persistent`.
    /// 4. Persists converged state if any pending ticket was recovered.
    ///
    /// Returns `(runtime, recovered_ticket_count)`.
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
            registry.insert((t.projection_kind(), t.transform_version().to_string()), t);
        }

        let last_disk_digest = if snapshot_path.exists() {
            let (_hash, digest, _rev) = DurableWorkspaceStore::restore_owned(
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
            transformers: registry,
        };

        // Automatic startup recovery WITHOUT explicit recovery commands.
        let recovered = rt.recover_pending_internal()?;
        if recovered > 0 {
            rt.persist()?;
        }
        Ok((rt, recovered))
    }

    /// Configure an optional snapshot byte-size ceiling (`KernelError::Exhausted` on overrun).
    pub fn set_max_snapshot_bytes(&mut self, max_bytes: Option<usize>) {
        self.max_snapshot_bytes = max_bytes;
    }

    /// Commit a graph node and schedule derived projections atomically inside ONE
    /// `HostState` lock and ONE OS file lock:
    /// 1. Revalidates on-disk `payload_digest == self.last_disk_digest` BEFORE mutating.
    /// 2. Persists durable pending intent; on ANY failure, rolls back `HostState` so live
    ///    workspace handles never see rejected mutations.
    /// 3. Runs each registered transformer + strict on-disk receipt verification.
    /// 4. Persists converged state.
    pub fn commit_and_publish(
        &mut self,
        node: FastNode,
        doc_id: &str,
        content: &str,
        transform_version: &str,
        kinds: &[ProjectionKind],
    ) -> Result<u64, KernelError> {
        for kind in kinds {
            let key = (kind.clone(), transform_version.to_string());
            if !self.transformers.contains_key(&key) {
                return Err(KernelError::UnsupportedSchema(format!(
                    "{kind:?}@{transform_version}"
                )));
            }
        }

        let _lock = crate::store::acquire_os_lock(&self.snapshot_path)?;
        self.verify_disk_revision_locked()?;

        let checkpoint = self.host.capture_rollback_checkpoint(&self.ws)?;
        let (rev, tickets) = self.ws.commit_port().commit_knowledge(
            node,
            doc_id,
            content,
            transform_version,
            kinds,
        )?;

        // Persist durable pending intent BEFORE touching any derived index.
        // On failure, roll back live HostState completely.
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
            Err(err) => {
                self.host
                    .restore_rollback_checkpoint(&self.ws, checkpoint)?;
                return Err(err);
            }
        }

        for ticket in &tickets {
            let out = self.execute_registered_publish_locked(ticket, content)?;
            if out == PublishOutcome::Conflict || out == PublishOutcome::Superseded {
                return Err(KernelError::Conflict);
            }
        }

        let (_hash, final_digest) = DurableWorkspaceStore::save_owned_locked(
            &self.snapshot_path,
            &self.host,
            &self.ws,
            self.last_disk_digest.as_deref(),
            self.max_snapshot_bytes,
        )?;
        self.last_disk_digest = Some(final_digest);
        Ok(rev)
    }

    /// Correct knowledge for `doc_id` (advances source generation, immediately
    /// invalidates prior visibility, republishes via coordinated path, and persists).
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

    /// Record a durable tombstone and pending deletion tickets for EVERY registered
    /// projection inside ONE OS file lock:
    /// 1. Revalidates on-disk `payload_digest == self.last_disk_digest` BEFORE mutating.
    /// 2. Persists durable tombstone + `pending_deletions_by_kind`; on ANY failure,
    ///    rolls back live `HostState` completely.
    /// 3. Invokes mandatory `remove_and_persist` for each ticket and confirms deletion.
    /// 4. Persists converged state.
    pub fn tombstone_and_publish(&mut self, doc_id: &str) -> Result<u64, KernelError> {
        let targets: Vec<(ProjectionKind, String)> = self.transformers.keys().cloned().collect();
        let _lock = crate::store::acquire_os_lock(&self.snapshot_path)?;
        self.verify_disk_revision_locked()?;

        let checkpoint = self.host.capture_rollback_checkpoint(&self.ws)?;
        let (rev, del_tickets) = self
            .ws
            .commit_port()
            .tombstone_knowledge_with_projections(doc_id, &targets)?;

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
            Err(err) => {
                self.host
                    .restore_rollback_checkpoint(&self.ws, checkpoint)?;
                return Err(err);
            }
        }

        for ticket in &del_tickets {
            self.execute_registered_deletion_locked(ticket)?;
        }

        let (_hash, final_digest) = DurableWorkspaceStore::save_owned_locked(
            &self.snapshot_path,
            &self.host,
            &self.ws,
            self.last_disk_digest.as_deref(),
            self.max_snapshot_bytes,
        )?;
        self.last_disk_digest = Some(final_digest);
        Ok(rev)
    }

    /// Persist a consistent workspace-owned snapshot (automatically preserving
    /// `optional_extensions` and `required_features`).
    pub fn persist(&mut self) -> Result<(String, String), KernelError> {
        let _lock = crate::store::acquire_os_lock(&self.snapshot_path)?;
        let (graph_hash, digest) = DurableWorkspaceStore::save_owned_locked(
            &self.snapshot_path,
            &self.host,
            &self.ws,
            self.last_disk_digest.as_deref(),
            self.max_snapshot_bytes,
        )?;
        self.last_disk_digest = Some(digest.clone());
        Ok((graph_hash, digest))
    }

    /// Set an unknown optional schema extension that is automatically preserved across
    /// all subsequent `persist()` / `open_or_init()` cycles.
    pub fn set_optional_extension(
        &self,
        key: impl Into<String>,
        value: impl Into<String>,
    ) -> Result<(), KernelError> {
        self.ws.commit_port().set_optional_extension(key, value)
    }

    /// Atomically set an optional schema extension and persist, rolling back live
    /// `HostState` if persistence fails.
    pub fn set_optional_extension_and_persist(
        &mut self,
        key: impl Into<String>,
        value: impl Into<String>,
    ) -> Result<(), KernelError> {
        let _lock = crate::store::acquire_os_lock(&self.snapshot_path)?;
        self.verify_disk_revision_locked()?;
        let checkpoint = self.host.capture_rollback_checkpoint(&self.ws)?;
        self.ws.commit_port().set_optional_extension(key, value)?;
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
            Err(err) => {
                self.host
                    .restore_rollback_checkpoint(&self.ws, checkpoint)?;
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

    /// Execute coordinated publication using a registered transformer.
    /// Revalidates authoritative persisted workspace revision on disk INSIDE the
    /// OS lock BEFORE invoking `transformer.apply_and_persist`.
    pub fn execute_registered_publish(
        &self,
        ticket: &DerivedWorkTicket,
        payload: &str,
    ) -> Result<PublishOutcome, KernelError> {
        let _lock = crate::store::acquire_os_lock(&self.snapshot_path)?;
        self.verify_disk_revision_locked()?;
        self.execute_registered_publish_locked(ticket, payload)
    }

    /// Execute coordinated deletion using a registered transformer.
    /// Revalidates authoritative persisted workspace revision on disk INSIDE the
    /// OS lock BEFORE invoking `transformer.remove_and_persist`.
    pub fn execute_registered_deletion(
        &self,
        ticket: &DerivedWorkTicket,
    ) -> Result<PublishOutcome, KernelError> {
        let _lock = crate::store::acquire_os_lock(&self.snapshot_path)?;
        self.verify_disk_revision_locked()?;
        self.execute_registered_deletion_locked(ticket)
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
        let key = (
            ticket.projection_kind.clone(),
            ticket.transform_version.clone(),
        );
        let transformer = self.transformers.get(&key).ok_or_else(|| {
            KernelError::UnsupportedSchema(format!(
                "{:?}@{}",
                ticket.projection_kind, ticket.transform_version
            ))
        })?;

        let approval = self.host.begin_publish_checked(&self.ws, ticket, payload)?;
        if approval != PublishOutcome::Published {
            return Ok(approval);
        }

        let receipt = transformer.apply_and_persist(ticket, payload)?;
        receipt.verify_persistent(transformer.adapter_id(), ticket, payload)?;
        self.host.confirm_publish_checked(&self.ws, ticket, payload)
    }

    fn execute_registered_deletion_locked(
        &self,
        ticket: &DerivedWorkTicket,
    ) -> Result<PublishOutcome, KernelError> {
        let key = (
            ticket.projection_kind.clone(),
            ticket.transform_version.clone(),
        );
        let transformer = self.transformers.get(&key).ok_or_else(|| {
            KernelError::UnsupportedSchema(format!(
                "{:?}@{}",
                ticket.projection_kind, ticket.transform_version
            ))
        })?;

        transformer.remove_and_persist(ticket)?;
        self.host.confirm_deletion_checked(&self.ws, ticket)
    }

    fn recover_pending_internal(&self) -> Result<usize, KernelError> {
        let mut recovered = 0usize;
        let pending = self.host.pending_tickets(&self.ws)?;
        for ticket in pending {
            let Some(payload) = self.host.live_payload_for(&self.ws, &ticket.doc_id)? else {
                continue;
            };
            let out = self.execute_registered_publish(&ticket, &payload)?;
            if out == PublishOutcome::Published {
                recovered += 1;
            }
        }
        let pending_deletes = self.host.pending_deletion_tickets(&self.ws)?;
        for ticket in pending_deletes {
            let out = self.execute_registered_deletion(&ticket)?;
            if out == PublishOutcome::Published {
                recovered += 1;
            }
        }
        Ok(recovered)
    }
}
