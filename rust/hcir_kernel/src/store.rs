//! Durable file-backed workspace snapshot + OS-locked publication store (items 1, 2, 4, 5, 6, 8).

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::Path;

use hbllm_hcir_graph::{FastEdge, FastNode, GraphState};
use serde::{Deserialize, Serialize};

use crate::authority::{Host, KernelError, Partition, WorkspaceHandle};
use crate::ontology::{
    Envelope, CAPABILITY_ABI_VERSION, CODEC_VERSION, SCHEMA_VERSION, STORAGE_VERSION,
};
use crate::publication::{
    DerivedWorkTicket, DurableIndexReceipt, ProjectionKind, PublicationLedger, PublishOutcome,
};

/// Item 1: Canonical node representation using `BTreeMap` for deterministic serialization.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct CanonicalNode {
    id: String,
    node_type: String,
    lifecycle: String,
    properties: BTreeMap<String, String>,
    created_at: f64,
}

impl From<FastNode> for CanonicalNode {
    fn from(n: FastNode) -> Self {
        Self {
            id: n.id,
            node_type: n.node_type,
            lifecycle: n.lifecycle,
            properties: n.properties.into_iter().collect(),
            created_at: n.created_at,
        }
    }
}

impl From<CanonicalNode> for FastNode {
    fn from(n: CanonicalNode) -> Self {
        Self {
            id: n.id,
            node_type: n.node_type,
            lifecycle: n.lifecycle,
            properties: n.properties.into_iter().collect(),
            created_at: n.created_at,
        }
    }
}

/// Item 1: Canonical edge representation using `BTreeMap` for deterministic serialization.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct CanonicalEdge {
    id: String,
    edge_type: String,
    sources: Vec<String>,
    targets: Vec<String>,
    weight: f64,
    properties: BTreeMap<String, String>,
    created_at: f64,
}

impl From<FastEdge> for CanonicalEdge {
    fn from(e: FastEdge) -> Self {
        Self {
            id: e.id,
            edge_type: e.edge_type,
            sources: e.sources,
            targets: e.targets,
            weight: e.weight,
            properties: e.properties.into_iter().collect(),
            created_at: e.created_at,
        }
    }
}

impl From<CanonicalEdge> for FastEdge {
    fn from(e: CanonicalEdge) -> Self {
        Self {
            id: e.id,
            edge_type: e.edge_type,
            sources: e.sources,
            targets: e.targets,
            weight: e.weight,
            properties: e.properties.into_iter().collect(),
            created_at: e.created_at,
        }
    }
}

#[derive(Serialize, Deserialize)]
struct PersistedGraph {
    nodes: Vec<CanonicalNode>,
    edges: Vec<CanonicalEdge>,
}

#[derive(Serialize, Deserialize)]
struct SnapshotBody {
    schema_version: String,
    codec_version: String,
    storage_version: String,
    capability_abi_version: String,
    owner_partition: Partition,
    /// Monotonic transaction revision captured inside the same `HostState` lock.
    #[serde(default)]
    tx_revision: u64,
    /// Item 2: Canonical graph hash bound inside the snapshot integrity envelope.
    graph_canonical_hash: String,
    optional_extensions: BTreeMap<String, String>,
    required_features: BTreeSet<String>,
    graph: PersistedGraph,
    publication: PublicationLedger,
}

#[derive(Serialize, Deserialize)]
struct PersistedSnapshot {
    body: SnapshotBody,
    payload_digest: String,
}

/// Result of loading a full workspace snapshot including preserved optional extensions (item 8).
#[derive(Clone, Debug)]
pub struct LoadedSnapshot {
    pub graph_hash: String,
    pub publication: PublicationLedger,
    pub optional_extensions: BTreeMap<String, String>,
    pub required_features: BTreeSet<String>,
}

fn digest_body(body: &SnapshotBody) -> Result<String, KernelError> {
    let bytes = serde_json::to_vec(body).map_err(|e| KernelError::Codec(e.to_string()))?;
    Ok(blake3::hash(&bytes).to_hex().to_string())
}

pub(crate) fn acquire_os_lock(path: &Path) -> Result<File, KernelError> {
    let lock_path = path.with_extension("lock");
    if let Some(parent) = lock_path.parent() {
        fs::create_dir_all(parent).map_err(|e| KernelError::Io(e.to_string()))?;
    }
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&lock_path)
        .map_err(|e| KernelError::Io(e.to_string()))?;
    file.lock().map_err(|e| KernelError::Io(e.to_string()))?;
    Ok(file)
}

fn write_staged_synced(path: &Path, bytes: &[u8]) -> Result<std::path::PathBuf, KernelError> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| KernelError::Io(e.to_string()))?;
    }
    let tmp_path = path.with_extension(format!("tmp.{}", std::process::id()));
    let mut file = File::create(&tmp_path).map_err(|e| KernelError::Io(e.to_string()))?;
    file.write_all(bytes)
        .map_err(|e| KernelError::Io(e.to_string()))?;
    file.sync_all()
        .map_err(|e| KernelError::Io(e.to_string()))?;
    drop(file);
    Ok(tmp_path)
}

#[cfg(unix)]
fn sync_parent_dir(path: &Path) -> Result<(), KernelError> {
    if let Some(parent) = path.parent() {
        let dir = if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        };
        File::open(dir)
            .and_then(|f| f.sync_all())
            .map_err(|e| KernelError::Io(e.to_string()))?;
    }
    Ok(())
}

#[cfg(not(unix))]
fn sync_parent_dir(_path: &Path) -> Result<(), KernelError> {
    Ok(())
}

fn write_file_atomic_synced(path: &Path, bytes: &[u8]) -> Result<(), KernelError> {
    let tmp_path = write_staged_synced(path, bytes)?;
    fs::rename(&tmp_path, path).map_err(|e| KernelError::Io(e.to_string()))?;
    sync_parent_dir(path)?;
    Ok(())
}

/// Atomic, integrity-checked, OS-locked, authority-scoped persistence helper (items 1, 4, 5, 8).
pub struct DurableWorkspaceStore;

impl DurableWorkspaceStore {
    /// Save a new workspace snapshot. Rejects overwriting an existing file — callers
    /// replacing an existing snapshot must use `save_replace` with `expected_disk_digest`.
    pub fn save(
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
        publication: &PublicationLedger,
    ) -> Result<String, KernelError> {
        Self::save_initial(
            path,
            host,
            ws,
            publication,
            BTreeMap::new(),
            BTreeSet::new(),
        )
    }

    /// Create a new snapshot file; fails with `StaleRevision` if the target already exists.
    pub fn save_initial(
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
        publication: &PublicationLedger,
        optional_extensions: BTreeMap<String, String>,
        required_features: BTreeSet<String>,
    ) -> Result<String, KernelError> {
        let _lock = acquire_os_lock(path)?;
        host.check_handle_live(ws)?;
        if path.exists() {
            return Err(KernelError::StaleRevision);
        }
        Self::write_snapshot_locked(
            path,
            host,
            ws,
            publication,
            optional_extensions,
            required_features,
        )
    }

    /// Replace an existing snapshot only if its on-disk `payload_digest` matches
    /// `expected_disk_digest` (mandatory revision validation).
    #[allow(clippy::too_many_arguments)]
    pub fn save_replace(
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
        publication: &PublicationLedger,
        expected_disk_digest: &str,
        optional_extensions: BTreeMap<String, String>,
        required_features: BTreeSet<String>,
    ) -> Result<String, KernelError> {
        Self::save_if_disk_matches(
            path,
            host,
            ws,
            publication,
            Some(expected_disk_digest),
            optional_extensions,
            required_features,
        )
    }

    /// Workspace-owned consistent snapshot save (items 1, 2, 9, 10).
    /// Captures graph, `tx_revision`, publication ledger, pending work, tombstones,
    /// and unknown schema extensions atomically from ONE `HostState` lock acquisition.
    /// No independently supplied `PublicationLedger` or extensions parameter exists.
    pub fn save_owned(
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
        expected_disk_digest: Option<&str>,
    ) -> Result<(String, String), KernelError> {
        let _lock = acquire_os_lock(path)?;
        host.check_handle_live(ws)?;
        if path.exists() {
            let expected = expected_disk_digest.ok_or(KernelError::StaleRevision)?;
            let bytes = fs::read(path).map_err(|e| KernelError::Io(e.to_string()))?;
            let current: PersistedSnapshot =
                serde_json::from_slice(&bytes).map_err(|e| KernelError::Codec(e.to_string()))?;
            if current.payload_digest != expected {
                return Err(KernelError::StaleRevision);
            }
        } else if expected_disk_digest.is_some() {
            return Err(KernelError::StaleRevision);
        }
        let capture = host.capture_workspace_snapshot(ws)?;
        if !capture
            .publication
            .verify_all_belong_to(&ws.partition_key())
        {
            return Err(KernelError::Denied);
        }

        let graph_canonical_hash = capture.graph.canonical_hash();
        let mut nodes: Vec<CanonicalNode> = capture
            .graph
            .nodes
            .keys()
            .filter_map(|k| capture.graph.nodes.get(k).cloned().map(CanonicalNode::from))
            .collect();
        nodes.sort_by(|a, b| a.id.cmp(&b.id));

        let mut edges: Vec<CanonicalEdge> = capture
            .graph
            .edges
            .keys()
            .filter_map(|k| capture.graph.edges.get(k).cloned().map(CanonicalEdge::from))
            .collect();
        edges.sort_by(|a, b| a.id.cmp(&b.id));

        let body = SnapshotBody {
            schema_version: SCHEMA_VERSION.to_string(),
            codec_version: CODEC_VERSION.to_string(),
            storage_version: STORAGE_VERSION.to_string(),
            capability_abi_version: CAPABILITY_ABI_VERSION.to_string(),
            owner_partition: capture.owner_partition,
            tx_revision: capture.tx_revision,
            graph_canonical_hash: graph_canonical_hash.clone(),
            optional_extensions: capture.optional_extensions,
            required_features: capture.required_features,
            graph: PersistedGraph { nodes, edges },
            publication: capture.publication,
        };
        let payload_digest = digest_body(&body)?;
        let snap = PersistedSnapshot {
            body,
            payload_digest: payload_digest.clone(),
        };
        let bytes =
            serde_json::to_vec_pretty(&snap).map_err(|e| KernelError::Codec(e.to_string()))?;
        let tmp_path = write_staged_synced(path, &bytes)?;

        if let Err(err) = host.check_handle_live(ws) {
            let _ = fs::remove_file(&tmp_path);
            return Err(err);
        }
        fs::rename(&tmp_path, path).map_err(|e| KernelError::Io(e.to_string()))?;
        sync_parent_dir(path)?;
        Ok((graph_canonical_hash, payload_digest))
    }

    /// Restore a verified workspace-owned snapshot atomically into `ws`'s partition.
    /// Returns `(graph_hash, disk_payload_digest, tx_revision)`.
    pub fn restore_owned(
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
        expected_tx_revision: Option<u64>,
        supported_features: &BTreeSet<String>,
    ) -> Result<(String, String, u64), KernelError> {
        let _lock = acquire_os_lock(path)?;
        host.check_handle_live(ws)?;
        let bytes = fs::read(path).map_err(|e| KernelError::Io(e.to_string()))?;
        let snap: PersistedSnapshot =
            serde_json::from_slice(&bytes).map_err(|e| KernelError::Codec(e.to_string()))?;

        let computed = digest_body(&snap.body)?;
        if computed != snap.payload_digest {
            return Err(KernelError::Conflict);
        }

        let env = Envelope {
            schema_version: snap.body.schema_version,
            codec_version: snap.body.codec_version,
            storage_version: snap.body.storage_version,
            capability_abi_version: snap.body.capability_abi_version,
            payload_json: String::new(),
            optional_extensions: snap.body.optional_extensions.clone(),
            required_features: snap.body.required_features.clone(),
        };
        env.validate(supported_features)?;

        let mut graph = GraphState::new();
        for node in snap.body.graph.nodes {
            graph = graph.with_node_added(FastNode::from(node));
        }
        for edge in snap.body.graph.edges {
            graph = graph.with_edge_added(FastEdge::from(edge));
        }

        if graph.canonical_hash() != snap.body.graph_canonical_hash {
            return Err(KernelError::Conflict);
        }
        if !snap
            .body
            .publication
            .verify_all_belong_to(&ws.partition_key())
        {
            return Err(KernelError::Denied);
        }

        let tx_rev = snap.body.tx_revision;
        let graph_hash = host.restore_workspace_snapshot(
            ws,
            crate::authority::WorkspaceSnapshotCapture {
                owner_partition: snap.body.owner_partition,
                graph,
                tx_revision: tx_rev,
                publication: snap.body.publication,
                optional_extensions: snap.body.optional_extensions,
                required_features: snap.body.required_features,
            },
            expected_tx_revision,
        )?;
        Ok((graph_hash, snap.payload_digest, tx_rev))
    }

    fn write_snapshot_locked(
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
        publication: &PublicationLedger,
        optional_extensions: BTreeMap<String, String>,
        required_features: BTreeSet<String>,
    ) -> Result<String, KernelError> {
        let (owner_partition, graph) = host.export_partition_checked(ws)?;

        if !publication.verify_all_belong_to(&ws.partition_key()) {
            return Err(KernelError::Denied);
        }

        let graph_canonical_hash = graph.canonical_hash();
        let mut nodes: Vec<CanonicalNode> = graph
            .nodes
            .keys()
            .filter_map(|k| graph.nodes.get(k).cloned().map(CanonicalNode::from))
            .collect();
        nodes.sort_by(|a, b| a.id.cmp(&b.id));

        let mut edges: Vec<CanonicalEdge> = graph
            .edges
            .keys()
            .filter_map(|k| graph.edges.get(k).cloned().map(CanonicalEdge::from))
            .collect();
        edges.sort_by(|a, b| a.id.cmp(&b.id));

        let body = SnapshotBody {
            schema_version: SCHEMA_VERSION.to_string(),
            codec_version: CODEC_VERSION.to_string(),
            storage_version: STORAGE_VERSION.to_string(),
            capability_abi_version: CAPABILITY_ABI_VERSION.to_string(),
            owner_partition,
            tx_revision: host.tx_revision(ws)?,
            graph_canonical_hash: graph_canonical_hash.clone(),
            optional_extensions,
            required_features,
            graph: PersistedGraph { nodes, edges },
            publication: publication.clone(),
        };
        let payload_digest = digest_body(&body)?;
        let snap = PersistedSnapshot {
            body,
            payload_digest,
        };
        let bytes =
            serde_json::to_vec_pretty(&snap).map_err(|e| KernelError::Codec(e.to_string()))?;
        let tmp_path = write_staged_synced(path, &bytes)?;

        if let Err(err) = host.check_handle_live(ws) {
            let _ = fs::remove_file(&tmp_path);
            return Err(err);
        }
        fs::rename(&tmp_path, path).map_err(|e| KernelError::Io(e.to_string()))?;
        sync_parent_dir(path)?;
        Ok(graph_canonical_hash)
    }

    /// Restrict optional-CAS `save_if_disk_matches` to crate-internal helpers.
    /// Public callers must use `save_replace` with a mandatory `expected_disk_digest`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn save_if_disk_matches(
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
        publication: &PublicationLedger,
        expected_disk_digest: Option<&str>,
        optional_extensions: BTreeMap<String, String>,
        required_features: BTreeSet<String>,
    ) -> Result<String, KernelError> {
        let _lock = acquire_os_lock(path)?;
        if let Some(expected_digest) = expected_disk_digest {
            let bytes = fs::read(path).map_err(|e| KernelError::Io(e.to_string()))?;
            let current: PersistedSnapshot =
                serde_json::from_slice(&bytes).map_err(|e| KernelError::Codec(e.to_string()))?;
            if current.payload_digest != expected_digest {
                return Err(KernelError::StaleRevision);
            }
        }
        Self::write_snapshot_locked(
            path,
            host,
            ws,
            publication,
            optional_extensions,
            required_features,
        )
    }

    /// Return the current on-disk `payload_digest` without modifying state (for CAS saves).
    pub fn peek_disk_digest(path: &Path) -> Result<String, KernelError> {
        let _lock = acquire_os_lock(path)?;
        let bytes = fs::read(path).map_err(|e| KernelError::Io(e.to_string()))?;
        let snap: PersistedSnapshot =
            serde_json::from_slice(&bytes).map_err(|e| KernelError::Codec(e.to_string()))?;
        Ok(snap.payload_digest)
    }

    pub fn load_into(
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
    ) -> Result<(String, PublicationLedger), KernelError> {
        let loaded = Self::load_snapshot_full(path, host, ws, None, &BTreeSet::new())?;
        Ok((loaded.graph_hash, loaded.publication))
    }

    pub fn load_into_with_cas(
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
        expected_current_hash: Option<&str>,
        supported_features: &BTreeSet<String>,
    ) -> Result<(String, PublicationLedger), KernelError> {
        let loaded =
            Self::load_snapshot_full(path, host, ws, expected_current_hash, supported_features)?;
        Ok((loaded.graph_hash, loaded.publication))
    }

    /// Item 8: Load snapshot preserving `optional_extensions` and `required_features`.
    pub fn load_snapshot_full(
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
        expected_current_hash: Option<&str>,
        supported_features: &BTreeSet<String>,
    ) -> Result<LoadedSnapshot, KernelError> {
        let _lock = acquire_os_lock(path)?;
        let bytes = fs::read(path).map_err(|e| KernelError::Io(e.to_string()))?;
        let snap: PersistedSnapshot =
            serde_json::from_slice(&bytes).map_err(|e| KernelError::Codec(e.to_string()))?;

        let computed = digest_body(&snap.body)?;
        if computed != snap.payload_digest {
            return Err(KernelError::Conflict);
        }

        let env = Envelope {
            schema_version: snap.body.schema_version,
            codec_version: snap.body.codec_version,
            storage_version: snap.body.storage_version,
            capability_abi_version: snap.body.capability_abi_version,
            payload_json: String::new(),
            optional_extensions: snap.body.optional_extensions.clone(),
            required_features: snap.body.required_features.clone(),
        };
        env.validate(supported_features)?;

        let mut graph = GraphState::new();
        for node in snap.body.graph.nodes {
            graph = graph.with_node_added(FastNode::from(node));
        }
        for edge in snap.body.graph.edges {
            graph = graph.with_edge_added(FastEdge::from(edge));
        }

        // Item 2: Verify graph hash matches the committed snapshot binding and
        // every publication record belongs to the authorized workspace.
        if graph.canonical_hash() != snap.body.graph_canonical_hash {
            return Err(KernelError::Conflict);
        }
        if !snap
            .body
            .publication
            .verify_all_belong_to(&ws.partition_key())
        {
            return Err(KernelError::Denied);
        }

        let graph_hash = host.import_partition_checked(
            ws,
            &snap.body.owner_partition,
            graph,
            expected_current_hash,
        )?;
        Ok(LoadedSnapshot {
            graph_hash,
            publication: snap.body.publication,
            optional_extensions: snap.body.optional_extensions,
            required_features: snap.body.required_features,
        })
    }
}

/// Pure-Rust cross-process OS-locked durable store for `PublicationLedger` (items 2, 5, 6).
pub struct DurablePublicationStore;

impl DurablePublicationStore {
    /// Load raw publication ledger (host/storage internal only).
    pub fn load(path: &Path) -> Result<PublicationLedger, KernelError> {
        let bytes = match fs::read(path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Ok(PublicationLedger::new());
            }
            Err(e) => return Err(KernelError::Io(e.to_string())),
        };
        serde_json::from_slice(&bytes).map_err(|e| KernelError::Codec(e.to_string()))
    }

    fn write_atomic(path: &Path, ledger: &PublicationLedger) -> Result<(), KernelError> {
        let bytes =
            serde_json::to_vec_pretty(ledger).map_err(|e| KernelError::Codec(e.to_string()))?;
        write_file_atomic_synced(path, &bytes)
    }

    /// Item 2 & 6: Workspace-bound commit scheduling multiple projections under one generation.
    pub fn commit_projections_for_ws(
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
        doc_id: &str,
        payload: &str,
        transform_version: &str,
        projection_kinds: &[ProjectionKind],
    ) -> Result<Vec<DerivedWorkTicket>, KernelError> {
        let _lock = acquire_os_lock(path)?;
        host.check_handle_live(ws)?;
        let mut ledger = Self::load(path)?;
        let tickets = ledger.commit_document_with_projections(
            ws.partition_key(),
            doc_id,
            payload,
            transform_version,
            projection_kinds,
        )?;
        host.check_handle_live(ws)?;
        Self::write_atomic(path, &ledger)?;
        Ok(tickets)
    }

    /// Phase 1: Validate `ticket` is approved to start writing to the derived index
    /// while **retaining** it in `pending` until durable confirmation.
    pub fn begin_publish_for_ws(
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
        ticket: &DerivedWorkTicket,
        rendered_payload: &str,
    ) -> Result<PublishOutcome, KernelError> {
        let _lock = acquire_os_lock(path)?;
        host.check_handle_live(ws)?;
        if ticket.partition_key != ws.partition_key() {
            return Err(KernelError::Denied);
        }
        let ledger = Self::load(path)?;
        Ok(ledger.begin_publish(ticket, rendered_payload))
    }

    /// Two-phase coordinated publication: holds the OS lock across approval check,
    /// derived index write closure (`write_index`), receipt verification, auth recheck,
    /// and durable ledger confirmation.
    /// - `write_index` must return a verified `DurableIndexReceipt` matching `ticket`
    ///   and `rendered_payload`.
    /// - If `ticket` is superseded before entering the lock, `write_index` is NEVER called.
    /// - If `write_index` fails (or process crashes), `pending` stays durable for recovery.
    pub fn execute_coordinated_publish_for_ws<F>(
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
        ticket: &DerivedWorkTicket,
        rendered_payload: &str,
        write_index: F,
    ) -> Result<PublishOutcome, KernelError>
    where
        F: FnOnce(&DerivedWorkTicket) -> Result<DurableIndexReceipt, KernelError>,
    {
        let _lock = acquire_os_lock(path)?;
        host.check_handle_live(ws)?;
        if ticket.partition_key != ws.partition_key() {
            return Err(KernelError::Denied);
        }
        let mut ledger = Self::load(path)?;
        let approval = ledger.begin_publish(ticket, rendered_payload);
        if approval != PublishOutcome::Published {
            return Ok(approval);
        }

        let receipt = write_index(ticket)?;
        let expected_out = blake3::hash(rendered_payload.as_bytes())
            .to_hex()
            .to_string();
        if receipt.ticket() != ticket || receipt.output_digest() != expected_out {
            return Err(KernelError::Conflict);
        }
        receipt.verify_on_disk()?;

        host.check_handle_live(ws)?;
        let final_outcome = ledger.publish_projection(ticket, rendered_payload);
        if final_outcome == PublishOutcome::Published {
            Self::write_atomic(path, &ledger)?;
        }
        Ok(final_outcome)
    }

    /// Item 9: Automatic startup pending-work recovery for `ws` without manual ticket
    /// resubmission. Replays all retained pending tickets via coordinated publication
    /// and returns the count of newly published tickets (`0` when already converged).
    pub fn recover_pending_for_ws<F>(
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
        mut persist_one: F,
    ) -> Result<usize, KernelError>
    where
        F: FnMut(&DerivedWorkTicket, &str) -> Result<DurableIndexReceipt, KernelError>,
    {
        let pending = Self::pending_tickets_for_ws(path, host, ws)?;
        let mut recovered = 0usize;
        for ticket in pending {
            let live_payload = {
                let _lock = acquire_os_lock(path)?;
                host.check_handle_live(ws)?;
                let ledger = Self::load(path)?;
                ledger
                    .get(&ticket.partition_key, &ticket.doc_id)
                    .and_then(|d| d.live_payload.clone())
            };
            let Some(payload) = live_payload else {
                continue;
            };
            let out =
                Self::execute_coordinated_publish_for_ws(path, host, ws, &ticket, &payload, |t| {
                    persist_one(t, &payload)
                })?;
            if out == PublishOutcome::Published {
                recovered += 1;
            }
        }
        Ok(recovered)
    }

    /// Item 2: Legacy direct ledger publish restricted to crate-internal tests/adapters.
    /// Production callers must use `execute_coordinated_publish_for_ws`.
    #[allow(dead_code)]
    pub(crate) fn publish_for_ws(
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
        ticket: &DerivedWorkTicket,
        rendered_payload: &str,
    ) -> Result<PublishOutcome, KernelError> {
        let _lock = acquire_os_lock(path)?;
        host.check_handle_live(ws)?;
        if ticket.partition_key != ws.partition_key() {
            return Err(KernelError::Denied);
        }
        let mut ledger = Self::load(path)?;
        let outcome = ledger.publish_projection(ticket, rendered_payload);
        if outcome == PublishOutcome::Published {
            host.check_handle_live(ws)?;
            Self::write_atomic(path, &ledger)?;
        }
        Ok(outcome)
    }

    /// Item 4: Workspace-bound tombstone commit.
    pub fn commit_tombstone_for_ws(
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
        doc_id: &str,
    ) -> Result<u64, KernelError> {
        let _lock = acquire_os_lock(path)?;
        host.check_handle_live(ws)?;
        let mut ledger = Self::load(path)?;
        let gen = ledger.commit_tombstone(&ws.partition_key(), doc_id)?;
        host.check_handle_live(ws)?;
        Self::write_atomic(path, &ledger)?;
        Ok(gen)
    }

    /// Item 4: Workspace-bound recovery query listing only this workspace's pending tickets.
    pub fn pending_tickets_for_ws(
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
    ) -> Result<Vec<DerivedWorkTicket>, KernelError> {
        let _lock = acquire_os_lock(path)?;
        host.check_handle_live(ws)?;
        let ledger = Self::load(path)?;
        Ok(ledger.pending_tickets_for(&ws.partition_key()))
    }

    /// Item 4: Workspace-bound visible projection read.
    pub fn get_visible_for_ws(
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
        doc_id: &str,
        kind: &ProjectionKind,
    ) -> Result<Option<crate::publication::PublishedProjection>, KernelError> {
        let _lock = acquire_os_lock(path)?;
        host.check_handle_live(ws)?;
        let ledger = Self::load(path)?;
        Ok(ledger
            .get_visible_kind(&ws.partition_key(), doc_id, kind)
            .cloned())
    }

    /// Workspace-bound commit helper returning a single ticket under `ws`.
    pub fn commit_document_for_ws(
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
        doc_id: &str,
        payload: &str,
        transform_version: &str,
        kind: ProjectionKind,
    ) -> Result<DerivedWorkTicket, KernelError> {
        let mut tickets = Self::commit_projections_for_ws(
            path,
            host,
            ws,
            doc_id,
            payload,
            transform_version,
            &[kind],
        )?;
        Ok(tickets.remove(0))
    }

    /// Low-level unrestricted commit (restricted to crate-internal tests/adapters).
    #[allow(dead_code)]
    pub(crate) fn commit_document(
        path: &Path,
        partition_key: &str,
        doc_id: &str,
        payload: &str,
        transform_version: &str,
        kind: ProjectionKind,
    ) -> Result<DerivedWorkTicket, KernelError> {
        let _lock = acquire_os_lock(path)?;
        let mut ledger = Self::load(path)?;
        let ticket =
            ledger.commit_document(partition_key, doc_id, payload, transform_version, kind)?;
        Self::write_atomic(path, &ledger)?;
        Ok(ticket)
    }

    /// Low-level unrestricted tombstone (restricted to crate-internal tests/adapters).
    #[allow(dead_code)]
    pub(crate) fn commit_tombstone(
        path: &Path,
        partition_key: &str,
        doc_id: &str,
    ) -> Result<u64, KernelError> {
        let _lock = acquire_os_lock(path)?;
        let mut ledger = Self::load(path)?;
        let gen = ledger.commit_tombstone(partition_key, doc_id)?;
        Self::write_atomic(path, &ledger)?;
        Ok(gen)
    }

    /// Low-level unrestricted publish (restricted to crate-internal tests/adapters).
    #[allow(dead_code)]
    pub(crate) fn publish(
        path: &Path,
        ticket: &DerivedWorkTicket,
        rendered_payload: &str,
    ) -> Result<PublishOutcome, KernelError> {
        let _lock = acquire_os_lock(path)?;
        let mut ledger = Self::load(path)?;
        let outcome = ledger.publish_projection(ticket, rendered_payload);
        if outcome == PublishOutcome::Published {
            Self::write_atomic(path, &ledger)?;
        }
        Ok(outcome)
    }
}
