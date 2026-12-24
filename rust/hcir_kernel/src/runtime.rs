//! Integrated single-authority production workspace runtime (Session 16).
//!
//! Wraps the existing `Host`, `WorkspaceHandle`, and `DurableWorkspaceStore` with
//! registered `ProjectionTransformer` implementations. Zero duplicate transaction
//! authorities, zero parallel knowledge stores, zero Python fallback.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use hbllm_hcir_graph::FastNode;

use crate::authority::{Host, KernelError, WorkspaceHandle};
use crate::publication::{DerivedWorkTicket, DurableIndexReceipt, ProjectionKind, PublishOutcome};
use crate::store::DurableWorkspaceStore;

/// Registered projection transformer owning a specific `(ProjectionKind, transform_version)`
/// pair and storage adapter identity.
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

    /// Remove derived representations for a tombstoned document durably.
    fn remove_and_persist(&self, _doc_id: &str) -> Result<(), KernelError> {
        Ok(())
    }
}

/// Ordinary production workspace runtime performing automatic startup recovery,
/// coordinated two-phase projection publication, and workspace-owned atomic persistence.
pub struct WorkspaceRuntime {
    host: Host,
    ws: WorkspaceHandle,
    snapshot_path: PathBuf,
    last_disk_digest: Option<String>,
    transformers: BTreeMap<(ProjectionKind, String), Arc<dyn ProjectionTransformer>>,
}

impl WorkspaceRuntime {
    /// Open or initialize a workspace using the ordinary production startup path:
    /// 1. Opens authorized `WorkspaceHandle` from `host`.
    /// 2. If `snapshot_path` exists, restores graph + `tx_revision` + publication ledger +
    ///    tombstones + pending work + optional schema extensions atomically.
    /// 3. Automatically discovers and recovers every pending projection ticket using its
    ///    exact registered `(projection_kind, transform_version)` transformer and strict
    ///    on-disk `DurableIndexReceipt::verify_persistent`.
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
            transformers: registry,
        };

        // Automatic startup recovery WITHOUT explicit recovery commands.
        let recovered = rt.recover_pending_internal()?;
        if recovered > 0 {
            rt.persist()?;
        }
        Ok((rt, recovered))
    }

    /// Commit a graph node and schedule derived projections atomically inside ONE
    /// `HostState` lock, then publish each projection through its registered transformer
    /// with strict on-disk receipt verification, then persist the consistent workspace state.
    pub fn commit_and_publish(
        &mut self,
        node: FastNode,
        doc_id: &str,
        content: &str,
        transform_version: &str,
        kinds: &[ProjectionKind],
    ) -> Result<u64, KernelError> {
        // Verify all required transformers are registered BEFORE mutating state.
        for kind in kinds {
            let key = (kind.clone(), transform_version.to_string());
            if !self.transformers.contains_key(&key) {
                return Err(KernelError::UnsupportedSchema(format!(
                    "{kind:?}@{transform_version}"
                )));
            }
        }

        let (rev, tickets) = self.ws.commit_port().commit_knowledge(
            node,
            doc_id,
            content,
            transform_version,
            kinds,
        )?;
        // Persist commit + pending tickets BEFORE running projection writes so an
        // unexpected termination after index write leaves `pending` durable on disk.
        self.persist()?;

        for ticket in &tickets {
            let out = self.execute_registered_publish(ticket, content)?;
            if out == PublishOutcome::Conflict || out == PublishOutcome::Superseded {
                return Err(KernelError::Conflict);
            }
        }
        self.persist()?;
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

    /// Record a durable tombstone inside `HostState`, persist immediately so prior
    /// visibility is durably invalidated even on crash, remove derived index entries
    /// under the OS lock, and persist converged state.
    pub fn tombstone_and_publish(&mut self, doc_id: &str) -> Result<u64, KernelError> {
        let gen = self.ws.commit_port().tombstone_knowledge(doc_id)?;
        self.persist()?;
        {
            let _lock = crate::store::acquire_os_lock(&self.snapshot_path)?;
            for transformer in self.transformers.values() {
                transformer.remove_and_persist(doc_id)?;
            }
        }
        self.persist()?;
        Ok(gen)
    }

    /// Persist a consistent workspace-owned snapshot (automatically preserving
    /// `optional_extensions` and `required_features`).
    pub fn persist(&mut self) -> Result<(String, String), KernelError> {
        let (graph_hash, digest) = DurableWorkspaceStore::save_owned(
            &self.snapshot_path,
            &self.host,
            &self.ws,
            self.last_disk_digest.as_deref(),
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

    pub fn optional_extensions(&self) -> Result<BTreeMap<String, String>, KernelError> {
        self.host.optional_extensions(&self.ws)
    }

    pub fn tx_revision(&self) -> Result<u64, KernelError> {
        self.host.tx_revision(&self.ws)
    }

    pub fn pending_count(&self) -> Result<usize, KernelError> {
        Ok(self.host.pending_tickets(&self.ws)?.len())
    }

    pub fn snapshot_path(&self) -> &Path {
        &self.snapshot_path
    }

    pub fn workspace(&self) -> &WorkspaceHandle {
        &self.ws
    }

    /// Execute coordinated publication using a registered transformer.
    /// Exposed for real crash-injection tests verifying `std::process::abort()`
    /// inside the production coordinated publication path.
    pub fn execute_registered_publish(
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

        let _lock = crate::store::acquire_os_lock(&self.snapshot_path)?;
        let approval = self.host.begin_publish_checked(&self.ws, ticket, payload)?;
        if approval != PublishOutcome::Published {
            return Ok(approval);
        }

        let receipt = transformer.apply_and_persist(ticket, payload)?;
        receipt.verify_persistent(transformer.adapter_id(), ticket, payload)?;
        self.host.confirm_publish_checked(&self.ws, ticket, payload)
    }

    fn recover_pending_internal(&self) -> Result<usize, KernelError> {
        let pending = self.host.pending_tickets(&self.ws)?;
        let mut recovered = 0usize;
        for ticket in pending {
            let Some(payload) = self.host.live_payload_for(&self.ws, &ticket.doc_id)? else {
                continue;
            };
            let out = self.execute_registered_publish(&ticket, &payload)?;
            if out == PublishOutcome::Published {
                recovered += 1;
            }
        }
        Ok(recovered)
    }
}
