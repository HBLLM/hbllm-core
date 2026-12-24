//! Durable file-backed workspace snapshot + publication ledger for fresh-process reopen.

use std::fs;
use std::path::Path;

use hbllm_hcir_graph::{FastEdge, FastNode, GraphState};
use serde::{Deserialize, Serialize};

use crate::authority::{Host, KernelError, WorkspaceHandle};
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
struct PersistedSnapshot {
    schema_version: String,
    codec_version: String,
    storage_version: String,
    capability_abi_version: String,
    graph: PersistedGraph,
    publication: PublicationLedger,
}

/// Atomic file-backed persistence helper for M1 standalone reopen tests.
pub struct DurableWorkspaceStore;

impl DurableWorkspaceStore {
    pub fn save(
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
        publication: &PublicationLedger,
    ) -> Result<String, KernelError> {
        let graph = host.export_partition(ws.partition()).unwrap_or_default();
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

        let payload = PersistedSnapshot {
            schema_version: SCHEMA_VERSION.to_string(),
            codec_version: CODEC_VERSION.to_string(),
            storage_version: STORAGE_VERSION.to_string(),
            capability_abi_version: CAPABILITY_ABI_VERSION.to_string(),
            graph: PersistedGraph { nodes, edges },
            publication: publication.clone(),
        };

        let bytes =
            serde_json::to_vec_pretty(&payload).map_err(|e| KernelError::Codec(e.to_string()))?;

        // Write atomically via temp file + rename so crash never leaves partial state.
        let tmp_path = path.with_extension("tmp");
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| KernelError::Io(e.to_string()))?;
        }
        fs::write(&tmp_path, &bytes).map_err(|e| KernelError::Io(e.to_string()))?;
        fs::rename(&tmp_path, path).map_err(|e| KernelError::Io(e.to_string()))?;

        Ok(graph.canonical_hash())
    }

    pub fn load_into(
        path: &Path,
        host: &Host,
        ws: &WorkspaceHandle,
    ) -> Result<(String, PublicationLedger), KernelError> {
        let bytes = fs::read(path).map_err(|e| KernelError::Io(e.to_string()))?;
        let snap: PersistedSnapshot =
            serde_json::from_slice(&bytes).map_err(|e| KernelError::Codec(e.to_string()))?;
        let env = Envelope {
            schema_version: snap.schema_version,
            codec_version: snap.codec_version,
            storage_version: snap.storage_version,
            capability_abi_version: snap.capability_abi_version,
            payload_json: String::new(),
            optional_extensions: Default::default(),
            required_features: Default::default(),
        };
        env.validate(&Default::default())?;

        let mut graph = GraphState::new();
        for node in snap.graph.nodes {
            graph = graph.with_node_added(node);
        }
        for edge in snap.graph.edges {
            graph = graph.with_edge_added(edge);
        }
        let hash = graph.canonical_hash();
        host.import_partition(ws.partition().clone(), graph);
        Ok((hash, snap.publication))
    }
}

/// Pure-Rust cross-process file-locked durable store for `PublicationLedger` (G20).
/// Uses atomic temp-file + rename and an exclusive lockfile so independent OS
/// processes serialize pointer swaps without losing or overwriting newer generations.
pub struct DurablePublicationStore;

struct LockGuard(std::path::PathBuf);

impl Drop for LockGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

impl DurablePublicationStore {
    fn acquire_lock(path: &Path) -> Result<LockGuard, KernelError> {
        let lock_path = path.with_extension("lock");
        if let Some(parent) = lock_path.parent() {
            fs::create_dir_all(parent).map_err(|e| KernelError::Io(e.to_string()))?;
        }
        for _ in 0..500 {
            match fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&lock_path)
            {
                Ok(_) => return Ok(LockGuard(lock_path)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                Err(e) => return Err(KernelError::Io(e.to_string())),
            }
        }
        Err(KernelError::Exhausted)
    }

    pub fn load(path: &Path) -> Result<PublicationLedger, KernelError> {
        if !path.exists() {
            return Ok(PublicationLedger::new());
        }
        let bytes = fs::read(path).map_err(|e| KernelError::Io(e.to_string()))?;
        serde_json::from_slice(&bytes).map_err(|e| KernelError::Codec(e.to_string()))
    }

    fn write_atomic(path: &Path, ledger: &PublicationLedger) -> Result<(), KernelError> {
        let bytes =
            serde_json::to_vec_pretty(ledger).map_err(|e| KernelError::Codec(e.to_string()))?;
        let tmp_path = path.with_extension(format!("tmp.{}", std::process::id()));
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| KernelError::Io(e.to_string()))?;
        }
        fs::write(&tmp_path, &bytes).map_err(|e| KernelError::Io(e.to_string()))?;
        fs::rename(&tmp_path, path).map_err(|e| KernelError::Io(e.to_string()))?;
        Ok(())
    }

    pub fn commit_document(
        path: &Path,
        partition_key: &str,
        doc_id: &str,
        payload: &str,
        transform_version: &str,
        kind: ProjectionKind,
    ) -> Result<DerivedWorkTicket, KernelError> {
        let _guard = Self::acquire_lock(path)?;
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
        let _guard = Self::acquire_lock(path)?;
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
        let _guard = Self::acquire_lock(path)?;
        let mut ledger = Self::load(path)?;
        let outcome = ledger.publish_projection(ticket, rendered_payload);
        if outcome == PublishOutcome::Published {
            Self::write_atomic(path, &ledger)?;
        }
        Ok(outcome)
    }
}
