//! Pure-Rust HCIR event log folding into materialized JSON snapshot payloads.
//!
//! Eliminates Python per-event Pydantic validation and re-serialization overhead
//! during event-store compaction (`SQLiteEventStore.compact`) and snapshot creation.

use serde_json::{Map, Value};
use std::collections::{HashMap, HashSet};
use std::fmt;

/// Error returned while folding event-log records into snapshot payloads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FoldError {
    InvalidJson { index: usize, message: String },
    DuplicateNode(String),
    DuplicateEdge(String),
    DanglingEdge { edge_id: String, node_id: String },
}

impl fmt::Display for FoldError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FoldError::InvalidJson { index, message } => {
                write!(f, "Invalid JSON in event {index}: {message}")
            }
            FoldError::DuplicateNode(nid) => write!(f, "Duplicate node ID: {nid}"),
            FoldError::DuplicateEdge(eid) => write!(f, "Duplicate edge ID: {eid}"),
            FoldError::DanglingEdge { edge_id, node_id } => {
                write!(
                    f,
                    "Dangling edge reference on '{edge_id}': node '{node_id}' not in graph"
                )
            }
        }
    }
}

impl std::error::Error for FoldError {}

/// Folded graph snapshot state as ordered JSON node and edge objects.
#[derive(Debug, Clone, Default)]
pub struct FoldedSnapshot {
    pub nodes: Vec<Value>,
    pub edges: Vec<Value>,
}

struct FoldState {
    nodes: HashMap<String, Value>,
    node_order: Vec<String>,
    edges: HashMap<String, Value>,
    edge_order: Vec<String>,
    edges_by_source: HashMap<String, HashSet<String>>,
    edges_by_target: HashMap<String, HashSet<String>>,
}

impl FoldState {
    fn new() -> Self {
        Self {
            nodes: HashMap::new(),
            node_order: Vec::new(),
            edges: HashMap::new(),
            edge_order: Vec::new(),
            edges_by_source: HashMap::new(),
            edges_by_target: HashMap::new(),
        }
    }

    fn upsert_node(&mut self, node_val: Value) {
        let Some(nid) = node_val
            .get("id")
            .and_then(|v| v.as_str())
            .map(str::to_string)
        else {
            return;
        };
        if !self.nodes.contains_key(&nid) {
            self.node_order.push(nid.clone());
        }
        self.nodes.insert(nid, node_val);
    }

    fn add_node(&mut self, node_val: Value) -> Result<(), FoldError> {
        let Some(nid) = node_val
            .get("id")
            .and_then(|v| v.as_str())
            .map(str::to_string)
        else {
            return Ok(());
        };
        if self.nodes.contains_key(&nid) {
            return Err(FoldError::DuplicateNode(nid));
        }
        self.node_order.push(nid.clone());
        self.nodes.insert(nid, node_val);
        Ok(())
    }

    fn remove_node(&mut self, node_id: &str) {
        if self.nodes.remove(node_id).is_none() {
            return;
        }
        let mut connected: HashSet<String> = HashSet::new();
        if let Some(srcs) = self.edges_by_source.remove(node_id) {
            connected.extend(srcs);
        }
        if let Some(tgts) = self.edges_by_target.remove(node_id) {
            connected.extend(tgts);
        }
        for eid in connected {
            if let Some(edge) = self.edges.remove(&eid) {
                for src in edge_endpoints(&edge, "sources") {
                    if src != node_id {
                        if let Some(set) = self.edges_by_source.get_mut(&src) {
                            set.remove(&eid);
                        }
                    }
                }
                for tgt in edge_endpoints(&edge, "targets") {
                    if tgt != node_id {
                        if let Some(set) = self.edges_by_target.get_mut(&tgt) {
                            set.remove(&eid);
                        }
                    }
                }
            }
        }
    }

    fn add_edge(&mut self, edge_val: Value, skip_if_exists: bool) -> Result<(), FoldError> {
        let Some(eid) = edge_val
            .get("id")
            .and_then(|v| v.as_str())
            .map(str::to_string)
        else {
            return Ok(());
        };
        if self.edges.contains_key(&eid) {
            if skip_if_exists {
                return Ok(());
            }
            return Err(FoldError::DuplicateEdge(eid));
        }
        let sources = edge_endpoints(&edge_val, "sources");
        let targets = edge_endpoints(&edge_val, "targets");
        for nid in sources.iter().chain(targets.iter()) {
            if !self.nodes.contains_key(nid) {
                return Err(FoldError::DanglingEdge {
                    edge_id: eid,
                    node_id: nid.clone(),
                });
            }
        }
        for src in sources {
            self.edges_by_source
                .entry(src)
                .or_default()
                .insert(eid.clone());
        }
        for tgt in targets {
            self.edges_by_target
                .entry(tgt)
                .or_default()
                .insert(eid.clone());
        }
        self.edge_order.push(eid.clone());
        self.edges.insert(eid, edge_val);
        Ok(())
    }

    fn remove_edge(&mut self, edge_id: &str) {
        let Some(edge) = self.edges.remove(edge_id) else {
            return;
        };
        for src in edge_endpoints(&edge, "sources") {
            if let Some(set) = self.edges_by_source.get_mut(&src) {
                set.remove(edge_id);
            }
        }
        for tgt in edge_endpoints(&edge, "targets") {
            if let Some(set) = self.edges_by_target.get_mut(&tgt) {
                set.remove(edge_id);
            }
        }
    }

    fn into_snapshot(mut self) -> FoldedSnapshot {
        let mut nodes = Vec::with_capacity(self.nodes.len());
        for nid in self.node_order {
            if let Some(node) = self.nodes.remove(&nid) {
                nodes.push(node);
            }
        }
        let mut edges = Vec::with_capacity(self.edges.len());
        for eid in self.edge_order {
            if let Some(edge) = self.edges.remove(&eid) {
                edges.push(edge);
            }
        }
        FoldedSnapshot { nodes, edges }
    }
}

fn edge_endpoints(edge: &Value, key: &str) -> Vec<String> {
    edge.get(key)
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|item| item.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default()
}

fn normalize_event_type(raw: &str) -> String {
    let trimmed = raw.trim();
    let tail = trimmed.rsplit('.').next().unwrap_or(trimmed);
    tail.to_ascii_lowercase()
}

fn take_payload(obj: &mut Map<String, Value>, primary: &str, secondary: &str) -> Option<Value> {
    match obj.remove(primary) {
        Some(v) if !v.is_null() => Some(v),
        _ => match obj.remove(secondary) {
            Some(v) if !v.is_null() => Some(v),
            _ => None,
        },
    }
}

fn apply_node_changes(curr: &mut Map<String, Value>, changes: Map<String, Value>) {
    for (k, v) in changes {
        if k == "properties" {
            if let Value::Object(new_props) = v {
                let props_entry = curr
                    .entry("properties".to_string())
                    .or_insert_with(|| Value::Object(Map::new()));
                if let Value::Object(existing_props) = props_entry {
                    for (pk, pv) in new_props {
                        existing_props.insert(pk, pv);
                    }
                } else {
                    *props_entry = Value::Object(new_props);
                }
            }
        } else if curr.contains_key(&k) {
            curr.insert(k, v);
        }
    }
}

/// Fold raw `(event_type, data_json)` tuples into ordered JSON node and edge lists.
pub fn fold_events_json(events: &[(String, String)]) -> Result<FoldedSnapshot, FoldError> {
    let mut state = FoldState::new();

    for (idx, (raw_type, raw_json)) in events.iter().enumerate() {
        let etype = normalize_event_type(raw_type);
        if etype != "snapshot_created"
            && etype != "node_added"
            && etype != "node_modified"
            && etype != "node_removed"
            && etype != "edge_added"
            && etype != "edge_removed"
        {
            continue;
        }

        let parsed: Value = serde_json::from_str(raw_json).map_err(|e| FoldError::InvalidJson {
            index: idx,
            message: e.to_string(),
        })?;
        let Value::Object(mut data) = parsed else {
            continue;
        };

        match etype.as_str() {
            "snapshot_created" => {
                if let Some(Value::Array(nodes)) = data.remove("nodes") {
                    for node_val in nodes {
                        if !node_val.is_null() {
                            state.upsert_node(node_val);
                        }
                    }
                }
                if let Some(Value::Array(edges)) = data.remove("edges") {
                    for edge_val in edges {
                        if !edge_val.is_null() {
                            state.add_edge(edge_val, true)?;
                        }
                    }
                }
            }
            "node_added" => {
                if let Some(node_val) = take_payload(&mut data, "node", "node_data") {
                    state.add_node(node_val)?;
                }
            }
            "node_modified" => {
                if let Some(node_val) = take_payload(&mut data, "node", "node_data") {
                    state.upsert_node(node_val);
                } else if let (Some(Value::String(nid)), Some(Value::Object(changes))) =
                    (data.get("node_id"), data.get("changes"))
                {
                    if let Some(Value::Object(curr)) = state.nodes.get_mut(nid) {
                        apply_node_changes(curr, changes.clone());
                    }
                }
            }
            "node_removed" => {
                if let Some(Value::String(nid)) = data.get("node_id") {
                    state.remove_node(nid);
                }
            }
            "edge_added" => {
                if let Some(edge_val) = take_payload(&mut data, "edge", "edge_data") {
                    state.add_edge(edge_val, false)?;
                }
            }
            "edge_removed" => {
                if let Some(Value::String(eid)) = data.get("edge_id") {
                    state.remove_edge(eid);
                }
            }
            _ => {}
        }
    }

    Ok(state.into_snapshot())
}

/// Fold raw `(event_type, data_json)` tuples directly into a serialized checkpoint `data_json` string.
pub fn fold_events_to_checkpoint_json(
    events: &[(String, String)],
    compacted_events: usize,
    compacted_through: i64,
    pre_compaction_hash: &str,
) -> Result<String, FoldError> {
    let snap = fold_events_json(events)?;
    let payload = serde_json::json!({
        "compacted_events": compacted_events,
        "compacted_through": compacted_through,
        "pre_compaction_hash": pre_compaction_hash,
        "nodes": snap.nodes,
        "edges": snap.edges,
    });
    serde_json::to_string(&payload).map_err(|e| FoldError::InvalidJson {
        index: events.len(),
        message: e.to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fold_add_modify_remove_cascades_edges() {
        let events = vec![
            (
                "node_added".to_string(),
                r#"{"node_data": {"id": "n1", "node_type": "concept", "properties": {"a": 1, "b": 2}, "salience": 0.4}}"#.to_string(),
            ),
            (
                "node_added".to_string(),
                r#"{"node_data": {"id": "n2", "node_type": "concept", "properties": {}, "salience": 0.5}}"#.to_string(),
            ),
            (
                "edge_added".to_string(),
                r#"{"edge_data": {"id": "e1", "edge_type": "is_a", "sources": ["n1"], "targets": ["n2"]}}"#.to_string(),
            ),
            (
                "node_modified".to_string(),
                r#"{"node_id": "n1", "changes": {"properties": {"b": 20, "c": 30}, "salience": 0.9, "unknown_field": 123}}"#.to_string(),
            ),
            (
                "node_removed".to_string(),
                r#"{"node_id": "n2"}"#.to_string(),
            ),
        ];

        let snap = fold_events_json(&events).expect("fold should succeed");
        assert_eq!(snap.nodes.len(), 1);
        assert_eq!(snap.edges.len(), 0, "edge e1 connected to n2 must cascade");

        let n1 = &snap.nodes[0];
        assert_eq!(n1["id"], "n1");
        assert_eq!(n1["salience"], 0.9);
        assert_eq!(n1["properties"]["a"], 1);
        assert_eq!(n1["properties"]["b"], 20);
        assert_eq!(n1["properties"]["c"], 30);
        assert!(n1.get("unknown_field").is_none());
    }

    #[test]
    fn test_fold_snapshot_and_checkpoint_json() {
        let events = vec![
            (
                "snapshot_created".to_string(),
                r#"{"nodes": [{"id": "n1", "properties": {}}], "edges": []}"#.to_string(),
            ),
            (
                "node_added".to_string(),
                r#"{"node_data": {"id": "n2", "properties": {}}}"#.to_string(),
            ),
            (
                "edge_added".to_string(),
                r#"{"edge_data": {"id": "e1", "sources": ["n1"], "targets": ["n2"]}}"#.to_string(),
            ),
        ];

        let json_str = fold_events_to_checkpoint_json(&events, 3, 42, "abc123")
            .expect("checkpoint json should serialize");
        let parsed: Value = serde_json::from_str(&json_str).unwrap();
        assert_eq!(parsed["compacted_events"], 3);
        assert_eq!(parsed["compacted_through"], 42);
        assert_eq!(parsed["pre_compaction_hash"], "abc123");
        assert_eq!(parsed["nodes"].as_array().unwrap().len(), 2);
        assert_eq!(parsed["edges"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn test_dangling_edge_fails() {
        let events = vec![(
            "edge_added".to_string(),
            r#"{"edge_data": {"id": "e1", "sources": ["missing"], "targets": ["n2"]}}"#.to_string(),
        )];
        let err = fold_events_json(&events).unwrap_err();
        assert!(matches!(err, FoldError::DanglingEdge { .. }));
    }
}
