//! Versioned Canonical HCIR State Hashing with BLAKE3.
//!
//! Enforces deterministic length-framed serialization (`HCIR_STATE_V3`):
//! 1. Header prefix `HCIR_STATE_V3`
//! 2. Nodes sorted deterministically by canonical Node ID
//! 3. Node attributes sorted by key with u64 length prefixes
//! 4. Edges sorted deterministically by canonical Edge ID with u64 length prefixes,
//!    preserving directed endpoint order and hashing sorted edge properties.
//! 5. Direct streaming into BLAKE3 hasher without JSON allocation overhead.

use crate::graph::{FastEdge, FastNode, GraphState};

pub const CANONICAL_HASH_VERSION: &str = "HCIR_STATE_V3";

#[inline]
fn write_len_bytes(hasher: &mut blake3::Hasher, bytes: &[u8]) {
    hasher.update((bytes.len() as u64).to_le_bytes().as_slice());
    hasher.update(bytes);
}

pub fn compute_canonical_hash(state: &GraphState) -> String {
    let mut hasher = blake3::Hasher::new();

    // 1. Version header
    hasher.update(CANONICAL_HASH_VERSION.as_bytes());
    hasher.update(b"\n");

    // 2. Sorted nodes
    let mut node_keys: Vec<&String> = state.nodes.keys().collect();
    node_keys.sort_unstable();

    hasher.update((node_keys.len() as u64).to_le_bytes().as_slice());

    for key in node_keys {
        if let Some(node) = state.nodes.get(key) {
            hash_node(&mut hasher, node);
        }
    }

    // 3. Sorted edges
    let mut edge_keys: Vec<&String> = state.edges.keys().collect();
    edge_keys.sort_unstable();

    hasher.update((edge_keys.len() as u64).to_le_bytes().as_slice());

    for key in edge_keys {
        if let Some(edge) = state.edges.get(key) {
            hash_edge(&mut hasher, edge);
        }
    }

    hasher.finalize().to_hex().to_string()
}

fn hash_node(hasher: &mut blake3::Hasher, node: &FastNode) {
    hasher.update(b"N");
    write_len_bytes(hasher, node.id.as_bytes());
    write_len_bytes(hasher, node.node_type.as_bytes());
    write_len_bytes(hasher, node.lifecycle.as_bytes());

    let mut prop_keys: Vec<&String> = node.properties.keys().collect();
    prop_keys.sort_unstable();
    hasher.update((prop_keys.len() as u64).to_le_bytes().as_slice());

    for pk in prop_keys {
        write_len_bytes(hasher, pk.as_bytes());
        if let Some(val) = node.properties.get(pk) {
            hasher.update(&[1u8]);
            write_len_bytes(hasher, val.as_bytes());
        } else {
            hasher.update(&[0u8]);
        }
    }
}

fn hash_edge(hasher: &mut blake3::Hasher, edge: &FastEdge) {
    hasher.update(b"E");
    write_len_bytes(hasher, edge.id.as_bytes());
    write_len_bytes(hasher, edge.edge_type.as_bytes());

    // Preserve directed endpoint order for sources and targets.
    hasher.update((edge.sources.len() as u64).to_le_bytes().as_slice());
    for s in &edge.sources {
        write_len_bytes(hasher, s.as_bytes());
    }

    hasher.update((edge.targets.len() as u64).to_le_bytes().as_slice());
    for t in &edge.targets {
        write_len_bytes(hasher, t.as_bytes());
    }

    hasher.update(edge.weight.to_bits().to_le_bytes().as_slice());

    let mut prop_keys: Vec<&String> = edge.properties.keys().collect();
    prop_keys.sort_unstable();
    hasher.update((prop_keys.len() as u64).to_le_bytes().as_slice());
    for pk in prop_keys {
        write_len_bytes(hasher, pk.as_bytes());
        if let Some(val) = edge.properties.get(pk) {
            hasher.update(&[1u8]);
            write_len_bytes(hasher, val.as_bytes());
        } else {
            hasher.update(&[0u8]);
        }
    }
}
