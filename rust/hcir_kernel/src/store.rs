//! Durable file-backed workspace snapshot + OS-locked publication store (M02, M05, M06).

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
use crate::publication::{DerivedWorkTicket, ProjectionKind, PublicationLedger, PublishOutcome};

#[derive(Serialize, Deserialize)]
struct PersistedGraph {
    nodes: Vec<FastNode>,
    edges: Vec<FastEdge>,
}

#[derive(Serialize, Deserialize)]
struct SnapshotBody {
    schema_version: String,
    codec_version: String,
    storage_version: String,
    capability_abi_version: String,
    owner_partition: Partition,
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

fn digest_body(body: &SnapshotBody) -> Result<String, KernelError> {
    let bytes = serde_json::to_vec(body).map_err(|e| KernelError::Codec(e.to_string()))?;
    Ok(blake3::hash(&bytes).to_hex().to_string())
}

fn write_file_atomic_synced(path: &Path, bytes: &[u8]) -> Result<(), KernelError> {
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
    fs::rename(&tmp_path, path).map_err(|e| KernelError::Io(e.to_string()))?;
    Ok(())
}

/// Atomic, integrity-checked, authority-scoped persistence helper (M02, M06).
pub struct DurableWorkspaceStore;

impl DurableWorkspaceStore {
    pub fn save(
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
        publication: &PublicationLedger,
    ) -> Result<String, KernelError> {
        let (owner_partition, graph) = host.export_partition_checked(ws)?;

        let mut nodes: Vec<FastNode> = graph
            .nodes
            .keys()
            .filter_map(|k| graph.nodes.get(k).cloned())
            .collect();
        nodes.sort_by(|a, b| a.id.cmp(&b.id));

        let mut edges: Vec<FastEdge> = graph
            .edges
            .keys()
            .filter_map(|k| graph.edges.get(k).cloned())
            .collect();
        edges.sort_by(|a, b| a.id.cmp(&b.id));

        let body = SnapshotBody {
            schema_version: SCHEMA_VERSION.to_string(),
            codec_version: CODEC_VERSION.to_string(),
            storage_version: STORAGE_VERSION.to_string(),
            capability_abi_version: CAPABILITY_ABI_VERSION.to_string(),
            owner_partition,
            optional_extensions: BTreeMap::new(),
            required_features: BTreeSet::new(),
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
        write_file_atomic_synced(path, &bytes)?;
        Ok(graph.canonical_hash())
    }

    pub fn load_into(
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
    ) -> Result<(String, PublicationLedger), KernelError> {
        Self::load_into_with_cas(path, host, ws, None, &BTreeSet::new())
    }

    pub fn load_into_with_cas(
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
        expected_current_hash: Option<&str>,
        supported_features: &BTreeSet<String>,
    ) -> Result<(String, PublicationLedger), KernelError> {
        let bytes = fs::read(path).map_err(|e| KernelError::Io(e.to_string()))?;
        let snap: PersistedSnapshot =
            serde_json::from_slice(&bytes).map_err(|e| KernelError::Codec(e.to_string()))?;

        // M02: Verify integrity digest across all snapshot sections before mutating state.
        let computed = digest_body(&snap.body)?;
        if computed != snap.payload_digest {
            return Err(KernelError::Conflict);
        }

        // M06: Preserve and validate all version domains and required features.
        let env = Envelope {
            schema_version: snap.body.schema_version,
            codec_version: snap.body.codec_version,
            storage_version: snap.body.storage_version,
            capability_abi_version: snap.body.capability_abi_version,
            payload_json: String::new(),
            optional_extensions: snap.body.optional_extensions,
            required_features: snap.body.required_features,
        };
        env.validate(supported_features)?;

        let mut graph = GraphState::new();
        for node in snap.body.graph.nodes {
            graph = graph.with_node_added(node);
        }
        for edge in snap.body.graph.edges {
            graph = graph.with_edge_added(edge);
        }

        let hash = host.import_partition_checked(
            ws,
            &snap.body.owner_partition,
            graph,
            expected_current_hash,
        )?;
        Ok((hash, snap.body.publication))
    }
}

/// Pure-Rust cross-process OS-locked durable store for `PublicationLedger` (M05, G20).
/// Uses `std::fs::File::lock()` (kernel-managed advisory lock, automatically released
/// on process death / SIGKILL) plus synced atomic temp-file replacement.
pub struct DurablePublicationStore;

impl DurablePublicationStore {
    fn acquire_lock(path: &Path) -> Result<File, KernelError> {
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

    pub fn commit_document(
        path: &Path,
        partition_key: &str,
        doc_id: &str,
        payload: &str,
        transform_version: &str,
        kind: ProjectionKind,
    ) -> Result<DerivedWorkTicket, KernelError> {
        let _lock = Self::acquire_lock(path)?;
        let mut ledger = Self::load(path)?;
        let ticket =
            ledger.commit_document(partition_key, doc_id, payload, transform_version, kind)?;
        Self::write_atomic(path, &ledger)?;
        Ok(ticket)
    }

    pub fn commit_tombstone(
        path: &Path,
        partition_key: &str,
        doc_id: &str,
    ) -> Result<u64, KernelError> {
        let _lock = Self::acquire_lock(path)?;
        let mut ledger = Self::load(path)?;
        let gen = ledger.commit_tombstone(partition_key, doc_id)?;
        Self::write_atomic(path, &ledger)?;
        Ok(gen)
    }

    pub fn publish(
        path: &Path,
        ticket: &DerivedWorkTicket,
        rendered_payload: &str,
    ) -> Result<PublishOutcome, KernelError> {
        let _lock = Self::acquire_lock(path)?;
        let mut ledger = Self::load(path)?;
        let outcome = ledger.publish_projection(ticket, rendered_payload);
        if outcome == PublishOutcome::Published {
            Self::write_atomic(path, &ledger)?;
        }
        Ok(outcome)
    }
}
