//! High-performance persistent GraphState with chunked structural sharing.

use std::collections::{HashMap, HashSet, VecDeque};

use serde::{Deserialize, Serialize};

use crate::chunk::ChunkedStore;
use crate::hash::compute_canonical_hash;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FastNode {
    pub id: String,
    pub node_type: String,
    pub lifecycle: String,
    pub properties: HashMap<String, String>,
    pub created_at: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FastEdge {
    pub id: String,
    pub edge_type: String,
    pub sources: Vec<String>,
    pub targets: Vec<String>,
    pub weight: f64,
    pub properties: HashMap<String, String>,
    pub created_at: f64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct StateDelta {
    pub added_nodes: Vec<FastNode>,
    pub modified_nodes: Vec<FastNode>,
    pub removed_node_ids: Vec<String>,
    pub added_edges: Vec<FastEdge>,
    pub removed_edge_ids: Vec<String>,
}

#[derive(Clone, Debug, Default)]
pub struct GraphState {
    pub nodes: ChunkedStore<FastNode>,
    pub edges: ChunkedStore<FastEdge>,
    pub outgoing_index: ChunkedStore<Vec<String>>,
    pub incoming_index: ChunkedStore<Vec<String>>,
    pub type_index: ChunkedStore<Vec<String>>,
}

impl GraphState {
    pub fn new() -> Self {
        Self {
            nodes: ChunkedStore::new(),
            edges: ChunkedStore::new(),
            outgoing_index: ChunkedStore::new(),
            incoming_index: ChunkedStore::new(),
            type_index: ChunkedStore::new(),
        }
    }

    /// O(1) root snapshot creation via chunk-granular structural sharing.
    pub fn snapshot(&self) -> Self {
        self.clone()
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    pub fn get_node(&self, id: &str) -> Option<&FastNode> {
        self.nodes.get(id)
    }

    pub fn get_edge(&self, id: &str) -> Option<&FastEdge> {
        self.edges.get(id)
    }

    pub fn contains_node(&self, id: &str) -> bool {
        self.nodes.contains_key(id)
    }

    pub fn contains_edge(&self, id: &str) -> bool {
        self.edges.contains_key(id)
    }

    /// O(N) bulk constructor matching sequential `with_node_added` + `with_edge_added`
    /// semantics without quadratic `type_index` or adjacency-list cloning.
    pub fn from_nodes_and_edges(
        nodes: impl IntoIterator<Item = FastNode>,
        edges: impl IntoIterator<Item = FastEdge>,
    ) -> Self {
        let mut nodes_store = ChunkedStore::new();
        let mut node_types: HashMap<String, String> = HashMap::new();
        let mut type_lists: HashMap<String, Vec<String>> = HashMap::new();
        let mut type_seen: HashMap<String, HashSet<String>> = HashMap::new();
        let mut stale_by_type: HashMap<String, HashSet<String>> = HashMap::new();

        for node in nodes {
            let nid = node.id.clone();
            let ntype = node.node_type.clone();
            if let Some(old_type) = node_types.insert(nid.clone(), ntype.clone()) {
                if old_type != ntype {
                    stale_by_type
                        .entry(old_type)
                        .or_default()
                        .insert(nid.clone());
                    stale_by_type.entry(ntype.clone()).or_default().remove(&nid);
                }
            }
            if type_seen
                .entry(ntype.clone())
                .or_default()
                .insert(nid.clone())
            {
                type_lists.entry(ntype).or_default().push(nid.clone());
            }
            nodes_store.insert_in_place(nid, node);
        }

        let mut type_index = ChunkedStore::new();
        for (ntype, mut list) in type_lists {
            if let Some(stale) = stale_by_type.get(&ntype) {
                list.retain(|id| !stale.contains(id));
            }
            if !list.is_empty() {
                type_index.insert_in_place(ntype, list);
            }
        }

        let mut edges_store = ChunkedStore::new();
        let mut out_lists: HashMap<String, Vec<String>> = HashMap::new();
        let mut out_seen: HashMap<String, HashSet<String>> = HashMap::new();
        let mut in_lists: HashMap<String, Vec<String>> = HashMap::new();
        let mut in_seen: HashMap<String, HashSet<String>> = HashMap::new();

        for edge in edges {
            let eid = edge.id.clone();
            for src in &edge.sources {
                if out_seen.entry(src.clone()).or_default().insert(eid.clone()) {
                    out_lists.entry(src.clone()).or_default().push(eid.clone());
                }
            }
            for tgt in &edge.targets {
                if in_seen.entry(tgt.clone()).or_default().insert(eid.clone()) {
                    in_lists.entry(tgt.clone()).or_default().push(eid.clone());
                }
            }
            edges_store.insert_in_place(eid, edge);
        }

        let mut outgoing_index = ChunkedStore::new();
        for (src, list) in out_lists {
            outgoing_index.insert_in_place(src, list);
        }
        let mut incoming_index = ChunkedStore::new();
        for (tgt, list) in in_lists {
            incoming_index.insert_in_place(tgt, list);
        }

        Self {
            nodes: nodes_store,
            edges: edges_store,
            outgoing_index,
            incoming_index,
            type_index,
        }
    }

    /// Insert or update a batch of nodes in O(existing_bucket + batch_len) instead of
    /// O(batch_len * bucket_len), updating each affected `type_index` bucket once.
    pub fn insert_nodes_batch(&mut self, nodes: impl IntoIterator<Item = FastNode>) {
        let mut added_by_type: HashMap<String, Vec<String>> = HashMap::new();
        let mut removed_by_type: HashMap<String, HashSet<String>> = HashMap::new();

        for node in nodes {
            let nid = node.id.clone();
            let ntype = node.node_type.clone();
            if let Some(old_type) = self.nodes.get(&nid).map(|n| n.node_type.clone()) {
                if old_type != ntype {
                    removed_by_type
                        .entry(old_type)
                        .or_default()
                        .insert(nid.clone());
                    if let Some(rem) = removed_by_type.get_mut(&ntype) {
                        rem.remove(&nid);
                    }
                }
            }
            added_by_type.entry(ntype).or_default().push(nid.clone());
            self.nodes.insert_in_place(nid, node);
        }

        let mut touched: HashSet<String> = HashSet::new();
        touched.extend(removed_by_type.keys().cloned());
        touched.extend(added_by_type.keys().cloned());

        for ntype in touched {
            let mut list: Vec<String> = self.type_index.get(&ntype).cloned().unwrap_or_default();
            if let Some(adds) = added_by_type.get(&ntype) {
                let mut seen: HashSet<String> = list.iter().cloned().collect();
                for id in adds {
                    if seen.insert(id.clone()) {
                        list.push(id.clone());
                    }
                }
            }
            if let Some(rem) = removed_by_type.get(&ntype) {
                if !rem.is_empty() {
                    list.retain(|id| !rem.contains(id));
                }
            }
            if list.is_empty() {
                self.type_index.remove_in_place(&ntype);
            } else {
                self.type_index.insert_in_place(ntype, list);
            }
        }
    }

    /// Returns a new GraphState with the node inserted/updated, copying only the affected chunk.
    pub fn with_node_added(&self, node: FastNode) -> Self {
        let node_id = node.id.clone();
        let node_type = node.node_type.clone();
        let prev_type = self.nodes.get(&node_id).map(|old| old.node_type.clone());

        let new_nodes = self.nodes.with_inserted(node_id.clone(), node);

        // Update type index, removing stale entry if node_type changed on upsert
        let mut new_type_index = self.type_index.clone();
        if let Some(old_type) = prev_type {
            if old_type != node_type {
                if let Some(old_ids) = new_type_index.get(&old_type) {
                    let filtered: Vec<String> = old_ids
                        .iter()
                        .filter(|id| id.as_str() != node_id.as_str())
                        .cloned()
                        .collect();
                    if filtered.is_empty() {
                        new_type_index = new_type_index.with_removed(&old_type);
                    } else {
                        new_type_index = new_type_index.with_inserted(old_type, filtered);
                    }
                }
            }
        }
        let mut current_type_ids = new_type_index.get(&node_type).cloned().unwrap_or_default();
        if !current_type_ids.contains(&node_id) {
            current_type_ids.push(node_id);
        }
        new_type_index = new_type_index.with_inserted(node_type, current_type_ids);

        Self {
            nodes: new_nodes,
            edges: self.edges.clone(),
            outgoing_index: self.outgoing_index.clone(),
            incoming_index: self.incoming_index.clone(),
            type_index: new_type_index,
        }
    }

    /// Returns a new GraphState with the edge inserted/updated, copying only affected chunks.
    pub fn with_edge_added(&self, edge: FastEdge) -> Self {
        let edge_id = edge.id.clone();
        let sources = edge.sources.clone();
        let targets = edge.targets.clone();

        let new_edges = self.edges.with_inserted(edge_id.clone(), edge);

        // Update outgoing indices for each source
        let mut new_outgoing = self.outgoing_index.clone();
        for src in &sources {
            let mut list = new_outgoing.get(src).cloned().unwrap_or_default();
            if !list.contains(&edge_id) {
                list.push(edge_id.clone());
            }
            new_outgoing = new_outgoing.with_inserted(src.clone(), list);
        }

        // Update incoming indices for each target
        let mut new_incoming = self.incoming_index.clone();
        for tgt in &targets {
            let mut list = new_incoming.get(tgt).cloned().unwrap_or_default();
            if !list.contains(&edge_id) {
                list.push(edge_id.clone());
            }
            new_incoming = new_incoming.with_inserted(tgt.clone(), list);
        }

        Self {
            nodes: self.nodes.clone(),
            edges: new_edges,
            outgoing_index: new_outgoing,
            incoming_index: new_incoming,
            type_index: self.type_index.clone(),
        }
    }

    /// Returns a new GraphState with the edge removed and adjacency indices updated.
    pub fn with_edge_removed(&self, id: &str) -> Self {
        let Some(edge) = self.edges.get(id) else {
            return self.clone();
        };
        let new_edges = self.edges.with_removed(id);

        let mut new_outgoing = self.outgoing_index.clone();
        for src in &edge.sources {
            if let Some(list) = new_outgoing.get(src) {
                let filtered: Vec<String> = list
                    .iter()
                    .filter(|eid| eid.as_str() != id)
                    .cloned()
                    .collect();
                if filtered.is_empty() {
                    new_outgoing = new_outgoing.with_removed(src);
                } else {
                    new_outgoing = new_outgoing.with_inserted(src.clone(), filtered);
                }
            }
        }

        let mut new_incoming = self.incoming_index.clone();
        for tgt in &edge.targets {
            if let Some(list) = new_incoming.get(tgt) {
                let filtered: Vec<String> = list
                    .iter()
                    .filter(|eid| eid.as_str() != id)
                    .cloned()
                    .collect();
                if filtered.is_empty() {
                    new_incoming = new_incoming.with_removed(tgt);
                } else {
                    new_incoming = new_incoming.with_inserted(tgt.clone(), filtered);
                }
            }
        }

        Self {
            nodes: self.nodes.clone(),
            edges: new_edges,
            outgoing_index: new_outgoing,
            incoming_index: new_incoming,
            type_index: self.type_index.clone(),
        }
    }

    /// Returns a new GraphState with the node and all incident edges removed.
    pub fn with_node_removed(&self, id: &str) -> Self {
        let Some(node) = self.nodes.get(id) else {
            return self.clone();
        };
        let node_type = node.node_type.clone();

        let mut incident: Vec<String> = Vec::new();
        if let Some(out_ids) = self.outgoing_index.get(id) {
            incident.extend(out_ids.iter().cloned());
        }
        if let Some(in_ids) = self.incoming_index.get(id) {
            for eid in in_ids {
                if !incident.contains(eid) {
                    incident.push(eid.clone());
                }
            }
        }

        let mut next = self.clone();
        for eid in &incident {
            next = next.with_edge_removed(eid);
        }

        let new_nodes = next.nodes.with_removed(id);
        let new_outgoing = next.outgoing_index.with_removed(id);
        let new_incoming = next.incoming_index.with_removed(id);
        let new_type_index = if let Some(list) = next.type_index.get(&node_type) {
            let filtered: Vec<String> = list
                .iter()
                .filter(|nid| nid.as_str() != id)
                .cloned()
                .collect();
            if filtered.is_empty() {
                next.type_index.with_removed(&node_type)
            } else {
                next.type_index.with_inserted(node_type, filtered)
            }
        } else {
            next.type_index
        };

        Self {
            nodes: new_nodes,
            edges: next.edges,
            outgoing_index: new_outgoing,
            incoming_index: new_incoming,
            type_index: new_type_index,
        }
    }

    /// Applies a StateDelta to create the next immutable GraphState version.
    pub fn with_delta_applied(&self, delta: &StateDelta) -> Self {
        let mut next = self.clone();
        for eid in &delta.removed_edge_ids {
            next = next.with_edge_removed(eid);
        }
        for nid in &delta.removed_node_ids {
            next = next.with_node_removed(nid);
        }
        for node in &delta.added_nodes {
            next = next.with_node_added(node.clone());
        }
        for node in &delta.modified_nodes {
            next = next.with_node_added(node.clone());
        }
        for edge in &delta.added_edges {
            next = next.with_edge_added(edge.clone());
        }
        next
    }

    pub fn edges_from(&self, node_id: &str) -> Vec<&FastEdge> {
        if let Some(edge_ids) = self.outgoing_index.get(node_id) {
            edge_ids
                .iter()
                .filter_map(|eid| self.edges.get(eid))
                .collect()
        } else {
            Vec::new()
        }
    }

    pub fn edges_to(&self, node_id: &str) -> Vec<&FastEdge> {
        if let Some(edge_ids) = self.incoming_index.get(node_id) {
            edge_ids
                .iter()
                .filter_map(|eid| self.edges.get(eid))
                .collect()
        } else {
            Vec::new()
        }
    }

    pub fn nodes_of_type(&self, node_type: &str) -> Vec<&FastNode> {
        if let Some(node_ids) = self.type_index.get(node_type) {
            node_ids
                .iter()
                .filter_map(|nid| self.nodes.get(nid))
                .collect()
        } else {
            Vec::new()
        }
    }

    pub fn bfs_path(&self, start: &str, end: &str, max_depth: usize) -> Vec<String> {
        if start == end {
            return vec![start.to_string()];
        }

        let mut visited: HashSet<String> = HashSet::new();
        let mut queue: VecDeque<(String, Vec<String>)> = VecDeque::new();

        visited.insert(start.to_string());
        queue.push_back((start.to_string(), vec![start.to_string()]));

        while let Some((curr, path)) = queue.pop_front() {
            if path.len() > max_depth {
                break;
            }

            for edge in self.edges_from(&curr) {
                for target in &edge.targets {
                    if target == end {
                        let mut res = path.clone();
                        res.push(target.clone());
                        return res;
                    }
                    if !visited.contains(target) {
                        visited.insert(target.clone());
                        let mut new_path = path.clone();
                        new_path.push(target.clone());
                        queue.push_back((target.clone(), new_path));
                    }
                }
            }
        }
        Vec::new()
    }

    pub fn subgraph_bfs(
        &self,
        center_id: &str,
        max_depth: usize,
    ) -> (Vec<FastNode>, Vec<FastEdge>) {
        let mut visited_nodes: HashSet<String> = HashSet::new();
        let mut collected_edges: HashSet<String> = HashSet::new();
        let mut queue: VecDeque<(String, usize)> = VecDeque::new();

        if self.contains_node(center_id) {
            visited_nodes.insert(center_id.to_string());
            queue.push_back((center_id.to_string(), 0));
        }

        while let Some((curr, depth)) = queue.pop_front() {
            if depth >= max_depth {
                continue;
            }

            for edge in self.edges_from(&curr) {
                collected_edges.insert(edge.id.clone());
                for tgt in &edge.targets {
                    if !visited_nodes.contains(tgt) {
                        visited_nodes.insert(tgt.clone());
                        queue.push_back((tgt.clone(), depth + 1));
                    }
                }
            }

            for edge in self.edges_to(&curr) {
                collected_edges.insert(edge.id.clone());
                for src in &edge.sources {
                    if !visited_nodes.contains(src) {
                        visited_nodes.insert(src.clone());
                        queue.push_back((src.clone(), depth + 1));
                    }
                }
            }
        }

        let nodes: Vec<FastNode> = visited_nodes
            .iter()
            .filter_map(|nid| self.get_node(nid).cloned())
            .collect();
        let edges: Vec<FastEdge> = collected_edges
            .iter()
            .filter_map(|eid| self.get_edge(eid).cloned())
            .collect();

        (nodes, edges)
    }

    pub fn canonical_hash(&self) -> String {
        compute_canonical_hash(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_node(id: &str, node_type: &str) -> FastNode {
        FastNode {
            id: id.to_string(),
            node_type: node_type.to_string(),
            lifecycle: "ACTIVE".to_string(),
            properties: HashMap::new(),
            created_at: 1000.0,
        }
    }

    fn make_edge(id: &str, edge_type: &str, src: &str, tgt: &str) -> FastEdge {
        FastEdge {
            id: id.to_string(),
            edge_type: edge_type.to_string(),
            sources: vec![src.to_string()],
            targets: vec![tgt.to_string()],
            weight: 1.0,
            properties: HashMap::new(),
            created_at: 1000.0,
        }
    }

    #[test]
    fn test_snapshot_creation_and_mutation() {
        let root = GraphState::new();
        let root = root.with_node_added(make_node("n1", "Entity"));
        assert_eq!(root.node_count(), 1);

        let branch = root.snapshot();
        let branch = branch.with_node_added(make_node("n2", "Entity"));

        assert_eq!(root.node_count(), 1);
        assert_eq!(branch.node_count(), 2);
        assert!(branch.contains_node("n1"));
        assert!(branch.contains_node("n2"));
        assert!(!root.contains_node("n2"));
    }

    #[test]
    fn test_snapshot_isolation_tree() {
        let root = GraphState::new()
            .with_node_added(make_node("root_node", "Root"))
            .with_node_added(make_node("common", "Shared"));

        let snap_a = root.snapshot();
        let snap_b = root.snapshot();

        // Mutate A
        let mutated_a = snap_a
            .with_node_added(make_node("a_only", "BranchA"))
            .with_edge_added(make_edge("e_a", "CONNECTED", "root_node", "a_only"));

        // Assert root unchanged
        assert_eq!(root.node_count(), 2);
        assert_eq!(root.edge_count(), 0);
        assert!(!root.contains_node("a_only"));

        // Assert B unchanged
        assert_eq!(snap_b.node_count(), 2);
        assert_eq!(snap_b.edge_count(), 0);
        assert!(!snap_b.contains_node("a_only"));

        // Assert A changed
        assert_eq!(mutated_a.node_count(), 3);
        assert_eq!(mutated_a.edge_count(), 1);
        assert!(mutated_a.contains_node("a_only"));
    }

    #[test]
    fn test_nested_snapshot_isolation() {
        let root = GraphState::new().with_node_added(make_node("root", "Root"));
        let a = root.snapshot();
        let b = a.snapshot();
        let c = a.snapshot();

        let mutated_b = b.with_node_added(make_node("b_node", "B"));
        let mutated_c = c.with_node_added(make_node("c_node", "C"));

        assert_ne!(mutated_b.canonical_hash(), mutated_c.canonical_hash());
        assert_eq!(a.canonical_hash(), root.canonical_hash());
        assert_eq!(root.node_count(), 1);
    }

    #[test]
    fn test_canonical_hash_order_invariance() {
        let mut props1 = HashMap::new();
        props1.insert("color".to_string(), "red".to_string());
        props1.insert("size".to_string(), "large".to_string());

        let mut props2 = HashMap::new();
        props2.insert("size".to_string(), "large".to_string());
        props2.insert("color".to_string(), "red".to_string());

        let mut n1 = make_node("node_1", "Entity");
        n1.properties = props1;

        let mut n2 = make_node("node_2", "Entity");
        n2.properties = props2;

        // Insert n1 then n2
        let g1 = GraphState::new()
            .with_node_added(n1.clone())
            .with_node_added(n2.clone());

        // Insert n2 then n1 (reversed order)
        let g2 = GraphState::new().with_node_added(n2).with_node_added(n1);

        assert_eq!(g1.canonical_hash(), g2.canonical_hash());
        assert!(g1.canonical_hash().len() > 10);
    }

    #[test]
    fn test_bfs_path_and_subgraph() {
        let g = GraphState::new()
            .with_node_added(make_node("A", "Node"))
            .with_node_added(make_node("B", "Node"))
            .with_node_added(make_node("C", "Node"))
            .with_edge_added(make_edge("e1", "NEXT", "A", "B"))
            .with_edge_added(make_edge("e2", "NEXT", "B", "C"));

        let path = g.bfs_path("A", "C", 5);
        assert_eq!(path, vec!["A", "B", "C"]);

        let (sub_nodes, sub_edges) = g.subgraph_bfs("B", 1);
        assert_eq!(sub_nodes.len(), 3);
        assert_eq!(sub_edges.len(), 2);
    }

    #[test]
    fn test_node_and_edge_removal_cleans_indices_and_hash() {
        let g = GraphState::new()
            .with_node_added(make_node("A", "Node"))
            .with_node_added(make_node("B", "Node"))
            .with_node_added(make_node("C", "Node"))
            .with_edge_added(make_edge("e1", "NEXT", "A", "B"))
            .with_edge_added(make_edge("e2", "NEXT", "B", "C"));

        let g_no_e1 = g.with_edge_removed("e1");
        assert_eq!(g_no_e1.edge_count(), 1);
        assert!(!g_no_e1.contains_edge("e1"));
        assert!(g_no_e1.edges_from("A").is_empty());
        assert!(g_no_e1.edges_to("B").is_empty());
        assert!(g_no_e1.bfs_path("A", "C", 5).is_empty());

        let g_no_b = g.with_node_removed("B");
        assert_eq!(g_no_b.node_count(), 2);
        assert_eq!(g_no_b.edge_count(), 0);
        assert!(!g_no_b.contains_node("B"));
        assert_eq!(g_no_b.nodes_of_type("Node").len(), 2);

        let g_direct = GraphState::new()
            .with_node_added(make_node("A", "Node"))
            .with_node_added(make_node("C", "Node"));
        assert_eq!(g_no_b.canonical_hash(), g_direct.canonical_hash());
    }

    #[test]
    fn test_node_type_change_cleans_old_type_index() {
        let g = GraphState::new()
            .with_node_added(make_node("n1", "Fact"))
            .with_node_added(make_node("n1", "Rule"));
        assert!(g.nodes_of_type("Fact").is_empty());
        let rule_ids: Vec<&str> = g
            .nodes_of_type("Rule")
            .iter()
            .map(|n| n.id.as_str())
            .collect();
        assert_eq!(rule_ids, vec!["n1"]);
    }

    #[test]
    fn test_canonical_hash_v3_direction_and_edge_properties() {
        let mut e_ab = make_edge("e1", "CAUSES", "A", "B");
        e_ab.sources = vec!["A".to_string(), "B".to_string()];
        e_ab.properties
            .insert("mode".to_string(), "and".to_string());

        let mut e_ba = e_ab.clone();
        e_ba.sources = vec!["B".to_string(), "A".to_string()];

        let mut e_or = e_ab.clone();
        e_or.properties.insert("mode".to_string(), "or".to_string());

        let base = GraphState::new()
            .with_node_added(make_node("A", "Node"))
            .with_node_added(make_node("B", "Node"));
        assert_ne!(
            base.with_edge_added(e_ab.clone()).canonical_hash(),
            base.with_edge_added(e_ba).canonical_hash()
        );
        assert_ne!(
            base.with_edge_added(e_ab).canonical_hash(),
            base.with_edge_added(e_or).canonical_hash()
        );
    }

    #[test]
    fn test_bulk_from_nodes_and_edges_and_batch_insert_match_sequential() {
        let seq = GraphState::new()
            .with_node_added(make_node("n1", "Fact"))
            .with_node_added(make_node("n2", "Episode"))
            .with_node_added(make_node("n1", "Rule")) // type change
            .with_node_added(make_node("n3", "Episode"))
            .with_edge_added(make_edge("e1", "NEXT", "n1", "n2"))
            .with_edge_added(make_edge("e2", "NEXT", "n2", "n3"));

        let bulk = GraphState::from_nodes_and_edges(
            vec![
                make_node("n1", "Fact"),
                make_node("n2", "Episode"),
                make_node("n1", "Rule"),
                make_node("n3", "Episode"),
            ],
            vec![
                make_edge("e1", "NEXT", "n1", "n2"),
                make_edge("e2", "NEXT", "n2", "n3"),
            ],
        );
        assert_eq!(bulk.canonical_hash(), seq.canonical_hash());
        assert!(bulk.nodes_of_type("Fact").is_empty());
        assert_eq!(bulk.nodes_of_type("Rule").len(), 1);
        assert_eq!(bulk.nodes_of_type("Episode").len(), 2);

        let mut batched = GraphState::new();
        batched.insert_nodes_batch(vec![
            make_node("n1", "Fact"),
            make_node("n2", "Episode"),
            make_node("n1", "Rule"),
            make_node("n3", "Episode"),
        ]);
        batched = batched
            .with_edge_added(make_edge("e1", "NEXT", "n1", "n2"))
            .with_edge_added(make_edge("e2", "NEXT", "n2", "n3"));
        assert_eq!(batched.canonical_hash(), seq.canonical_hash());
        assert!(batched.nodes_of_type("Fact").is_empty());
        assert_eq!(batched.nodes_of_type("Rule").len(), 1);
        assert_eq!(batched.nodes_of_type("Episode").len(), 2);
    }
}
