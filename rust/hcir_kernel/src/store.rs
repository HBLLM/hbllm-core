//! Durable file-backed workspace snapshot + publication ledger for fresh-process reopen.

use std::fs;
use std::path::Path;

use hbllm_hcir_graph::{FastEdge, FastNode, GraphState};
use serde::{Deserialize, Serialize};

use crate::authority::{Host, KernelError, WorkspaceHandle};
use crate::ontology::{
    Envelope, CAPABILITY_ABI_VERSION, CODEC_VERSION, SCHEMA_VERSION, STORAGE_VERSION,
};
use crate::publication::PublicationLedger;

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
