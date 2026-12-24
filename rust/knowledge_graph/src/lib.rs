//! HBLLM Knowledge Graph — fast graph algorithms for entity-relation traversal.
//!
//! Provides:
//! - BFS shortest path
//! - Depth-limited subgraph extraction
//! - String similarity for entity disambiguation (Jaccard)
//! - Neighbor lookups via adjacency list

use std::collections::{HashMap, HashSet, VecDeque};

pub mod quantity_alu;

// ── Graph Algorithms ────────────────────────────────────────────────────────

/// BFS shortest path between two nodes in an adjacency list graph.
/// Returns the path as a list of node labels, or empty if no path exists.
fn bfs_shortest_path(
    adj: &HashMap<String, Vec<(String, String)>>, // node → [(neighbor, relation)]
    start: &str,
    end: &str,
    max_depth: usize,
) -> Vec<String> {
    if start == end {
        return vec![start.to_string()];
    }

    let mut visited: HashSet<String> = HashSet::new();
    let mut queue: VecDeque<(String, Vec<String>)> = VecDeque::new();

    visited.insert(start.to_string());
    queue.push_back((start.to_string(), vec![start.to_string()]));

    while let Some((current, path)) = queue.pop_front() {
        if path.len() > max_depth {
            break;
        }

        if let Some(neighbors) = adj.get(&current) {
            for (neighbor, _relation) in neighbors {
                if neighbor == end {
                    let mut result = path.clone();
                    result.push(neighbor.clone());
                    return result;
                }

                if !visited.contains(neighbor) {
                    visited.insert(neighbor.clone());
                    let mut new_path = path.clone();
                    new_path.push(neighbor.clone());
                    queue.push_back((neighbor.clone(), new_path));
                }
            }
        }
    }

    Vec::new() // No path found
}

/// Extract a subgraph around a center node up to a given depth.
/// Returns (nodes, edges) where edges are (source, relation, target) tuples.
fn extract_subgraph(
    adj: &HashMap<String, Vec<(String, String)>>,
    center: &str,
    depth: usize,
) -> (Vec<String>, Vec<(String, String, String)>) {
    let mut visited: HashSet<String> = HashSet::new();
    let mut edges: Vec<(String, String, String)> = Vec::new();
    let mut queue: VecDeque<(String, usize)> = VecDeque::new();

    visited.insert(center.to_string());
    queue.push_back((center.to_string(), 0));

    while let Some((current, current_depth)) = queue.pop_front() {
        if current_depth >= depth {
            continue;
        }

        if let Some(neighbors) = adj.get(&current) {
            for (neighbor, relation) in neighbors {
                edges.push((current.clone(), relation.clone(), neighbor.clone()));

                if !visited.contains(neighbor) {
                    visited.insert(neighbor.clone());
                    queue.push_back((neighbor.clone(), current_depth + 1));
                }
            }
        }
    }

    let nodes: Vec<String> = visited.into_iter().collect();
    (nodes, edges)
}

/// Jaccard similarity between two strings (character bigram sets).
fn jaccard_similarity(a: &str, b: &str) -> f64 {
    let a_lower = a.to_lowercase();
    let b_lower = b.to_lowercase();

    let a_bigrams: HashSet<(char, char)> = a_lower.chars().zip(a_lower.chars().skip(1)).collect();
    let b_bigrams: HashSet<(char, char)> = b_lower.chars().zip(b_lower.chars().skip(1)).collect();

    if a_bigrams.is_empty() && b_bigrams.is_empty() {
        return 1.0;
    }

    let intersection = a_bigrams.intersection(&b_bigrams).count() as f64;
    let union = a_bigrams.union(&b_bigrams).count() as f64;

    if union == 0.0 {
        0.0
    } else {
        intersection / union
    }
}

/// Find pairs of entities that are similar above a threshold.
/// Returns Vec<(entity_a, entity_b, similarity)>.
fn find_similar_entities(entities: &[String], threshold: f64) -> Vec<(String, String, f64)> {
    let mut results = Vec::new();

    for i in 0..entities.len() {
        for j in (i + 1)..entities.len() {
            let sim = jaccard_similarity(&entities[i], &entities[j]);
            if sim >= threshold {
                results.push((entities[i].clone(), entities[j].clone(), sim));
            }
        }
    }

    results.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
    results
}

// ── Pure-Rust Public API ────────────────────────────────────────────────────

pub fn shortest_path(
    adj_list: HashMap<String, Vec<(String, String)>>,
    start: &str,
    end: &str,
    max_depth: usize,
) -> Vec<String> {
    bfs_shortest_path(&adj_list, start, end, max_depth)
}

pub fn subgraph(
    adj_list: HashMap<String, Vec<(String, String)>>,
    center: &str,
    depth: usize,
) -> (Vec<String>, Vec<(String, String, String)>) {
    extract_subgraph(&adj_list, center, depth)
}

pub fn disambiguate_entities(entities: Vec<String>, threshold: f64) -> Vec<(String, String, f64)> {
    find_similar_entities(&entities, threshold)
}

pub fn entity_similarity(a: &str, b: &str) -> f64 {
    jaccard_similarity(a, b)
}

// ── Incremental Multi-Tenant Cross-Span Graph (Phase P1-B) ──────────────────

type EdgeTriple = (String, String, String);
type EdgeBatchItem = (String, String, String, String, String);
type SubgraphResult = (Vec<String>, Vec<EdgeTriple>);

fn node_belongs_to_allowed_docs(tenant_id: &str, node_id: &str, allowed: &HashSet<String>) -> bool {
    let doc_prefix = format!("doc::{tenant_id}::");
    if let Some(doc_id) = node_id.strip_prefix(&doc_prefix) {
        return allowed.contains(doc_id);
    }
    if let Some(rest) = node_id.strip_prefix("ev_") {
        if let Some(sep_idx) = rest.find("::s") {
            let doc_id = &rest[..sep_idx];
            return allowed.contains(doc_id);
        }
    }
    true
}

#[derive(Default)]
struct TenantCrossSpanGraph {
    /// Outgoing adjacency: source -> [(target, relation)]
    adj: HashMap<String, Vec<(String, String)>>,
    /// Incoming adjacency: target -> [(source, relation)]
    rev_adj: HashMap<String, Vec<(String, String)>>,
    /// Exact edge deduplication: (source, relation, target)
    edge_set: HashSet<EdgeTriple>,
    /// Owning doc_ids per edge for project/collection authorization filtering
    edge_docs: HashMap<EdgeTriple, HashSet<String>>,
    /// Compact node metadata JSON / descriptor keyed by node_id
    node_meta: HashMap<String, String>,
    /// Edges associated with each doc_id for O(doc_edges) incremental removal
    doc_edges: HashMap<String, Vec<EdgeTriple>>,
}

impl TenantCrossSpanGraph {
    fn upsert_node(&mut self, node_id: &str, meta_json: &str) {
        if let Some(existing) = self.node_meta.get_mut(node_id) {
            if !meta_json.is_empty() {
                *existing = meta_json.to_string();
            }
        } else {
            self.node_meta
                .insert(node_id.to_string(), meta_json.to_string());
        }
    }

    fn add_edge(&mut self, source: &str, relation: &str, target: &str, doc_id: &str) -> bool {
        let key = (source.to_string(), relation.to_string(), target.to_string());
        let is_new = self.edge_set.insert(key.clone());
        if !doc_id.is_empty() {
            let inserted_doc = self
                .edge_docs
                .entry(key.clone())
                .or_default()
                .insert(doc_id.to_string());
            if inserted_doc {
                self.doc_edges
                    .entry(doc_id.to_string())
                    .or_default()
                    .push(key.clone());
            }
        }
        if !is_new {
            return false;
        }
        self.node_meta.entry(source.to_string()).or_default();
        self.node_meta.entry(target.to_string()).or_default();
        self.adj
            .entry(source.to_string())
            .or_default()
            .push((target.to_string(), relation.to_string()));
        self.rev_adj
            .entry(target.to_string())
            .or_default()
            .push((source.to_string(), relation.to_string()));
        true
    }

    fn is_edge_allowed(
        &self,
        tenant_id: &str,
        edge: &EdgeTriple,
        allowed_docs: Option<&HashSet<String>>,
    ) -> bool {
        let Some(allowed) = allowed_docs else {
            return true;
        };
        if allowed.is_empty() {
            return false;
        }
        if !node_belongs_to_allowed_docs(tenant_id, &edge.0, allowed)
            || !node_belongs_to_allowed_docs(tenant_id, &edge.2, allowed)
        {
            return false;
        }
        self.edge_docs
            .get(edge)
            .is_some_and(|owners| owners.iter().any(|d| allowed.contains(d)))
    }

    fn remove_document(&mut self, doc_id: &str) -> usize {
        let Some(edges) = self.doc_edges.remove(doc_id) else {
            return 0;
        };
        let mut removed = 0usize;
        for edge in edges {
            let still_owned = if let Some(owners) = self.edge_docs.get_mut(&edge) {
                owners.remove(doc_id);
                if owners.is_empty() {
                    self.edge_docs.remove(&edge);
                    false
                } else {
                    true
                }
            } else {
                false
            };
            if !still_owned && self.edge_set.remove(&edge) {
                let (ref src, ref rel, ref tgt) = edge;
                if let Some(vec) = self.adj.get_mut(src) {
                    vec.retain(|(t, r)| !(t == tgt && r == rel));
                    if vec.is_empty() {
                        self.adj.remove(src);
                    }
                }
                if let Some(vec) = self.rev_adj.get_mut(tgt) {
                    vec.retain(|(s, r)| !(s == src && r == rel));
                    if vec.is_empty() {
                        self.rev_adj.remove(tgt);
                    }
                }
                removed += 1;
            }
        }
        removed
    }

    fn neighbors(
        &self,
        tenant_id: &str,
        node_id: &str,
        relation_filter: Option<&str>,
        direction: &str,
        allowed_docs: Option<&HashSet<String>>,
    ) -> Vec<EdgeTriple> {
        if let Some(allowed) = allowed_docs {
            if allowed.is_empty() || !node_belongs_to_allowed_docs(tenant_id, node_id, allowed) {
                return Vec::new();
            }
        }
        let mut out: Vec<EdgeTriple> = Vec::new();
        let want_out = direction == "out" || direction == "both";
        let want_in = direction == "in" || direction == "both";

        if want_out {
            if let Some(list) = self.adj.get(node_id) {
                for (tgt, rel) in list {
                    if relation_filter.is_none_or(|f| f == rel) {
                        let triple = (node_id.to_string(), rel.clone(), tgt.clone());
                        if self.is_edge_allowed(tenant_id, &triple, allowed_docs) {
                            out.push(triple);
                        }
                    }
                }
            }
        }
        if want_in {
            if let Some(list) = self.rev_adj.get(node_id) {
                for (src, rel) in list {
                    if relation_filter.is_none_or(|f| f == rel) {
                        let triple = (src.clone(), rel.clone(), node_id.to_string());
                        if self.is_edge_allowed(tenant_id, &triple, allowed_docs) {
                            out.push(triple);
                        }
                    }
                }
            }
        }
        out.sort();
        out.dedup();
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn bfs_shortest_path(
        &self,
        tenant_id: &str,
        start: &str,
        end: &str,
        max_depth: usize,
        relation_filter: Option<&HashSet<String>>,
        undirected: bool,
        allowed_docs: Option<&HashSet<String>>,
    ) -> Vec<EdgeTriple> {
        if start == end || max_depth == 0 {
            return Vec::new();
        }
        if let Some(allowed) = allowed_docs {
            if allowed.is_empty()
                || !node_belongs_to_allowed_docs(tenant_id, start, allowed)
                || !node_belongs_to_allowed_docs(tenant_id, end, allowed)
            {
                return Vec::new();
            }
        }
        if !self.node_meta.contains_key(start) || !self.node_meta.contains_key(end) {
            return Vec::new();
        }

        let mut visited: HashSet<String> = HashSet::new();
        let mut parent: HashMap<String, (String, EdgeTriple)> = HashMap::new();
        let mut queue: VecDeque<(String, usize)> = VecDeque::new();

        visited.insert(start.to_string());
        queue.push_back((start.to_string(), 0));

        let mut found = false;
        while let Some((cur, depth)) = queue.pop_front() {
            if depth >= max_depth {
                continue;
            }

            let mut candidates: Vec<(String, EdgeTriple)> = Vec::new();
            if let Some(list) = self.adj.get(&cur) {
                for (tgt, rel) in list {
                    if relation_filter.is_none_or(|f| f.contains(rel)) {
                        let triple = (cur.clone(), rel.clone(), tgt.clone());
                        if self.is_edge_allowed(tenant_id, &triple, allowed_docs) {
                            candidates.push((tgt.clone(), triple));
                        }
                    }
                }
            }
            if undirected {
                if let Some(list) = self.rev_adj.get(&cur) {
                    for (src, rel) in list {
                        if relation_filter.is_none_or(|f| f.contains(rel)) {
                            let triple = (src.clone(), rel.clone(), cur.clone());
                            if self.is_edge_allowed(tenant_id, &triple, allowed_docs) {
                                candidates.push((src.clone(), triple));
                            }
                        }
                    }
                }
            }
            candidates.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1 .1.cmp(&b.1 .1)));

            for (next_node, edge_triple) in candidates {
                if visited.contains(&next_node) {
                    continue;
                }
                visited.insert(next_node.clone());
                parent.insert(next_node.clone(), (cur.clone(), edge_triple));
                if next_node == end {
                    found = true;
                    break;
                }
                queue.push_back((next_node, depth + 1));
            }
            if found {
                break;
            }
        }

        if !found {
            return Vec::new();
        }
        let mut path: Vec<EdgeTriple> = Vec::new();
        let mut cur = end.to_string();
        while cur != start {
            if let Some((prev, edge)) = parent.get(&cur) {
                path.push(edge.clone());
                cur = prev.clone();
            } else {
                break;
            }
        }
        path.reverse();
        path
    }

    #[allow(clippy::too_many_arguments)]
    fn extract_subgraph(
        &self,
        tenant_id: &str,
        center: &str,
        depth: usize,
        max_nodes: usize,
        relation_filter: Option<&HashSet<String>>,
        undirected: bool,
        allowed_docs: Option<&HashSet<String>>,
    ) -> SubgraphResult {
        if max_nodes == 0 || !self.node_meta.contains_key(center) {
            return (Vec::new(), Vec::new());
        }
        if let Some(allowed) = allowed_docs {
            if allowed.is_empty() || !node_belongs_to_allowed_docs(tenant_id, center, allowed) {
                return (Vec::new(), Vec::new());
            }
        }
        let mut visited: HashSet<String> = HashSet::new();
        let mut seen_edges: HashSet<EdgeTriple> = HashSet::new();
        let mut edges: Vec<EdgeTriple> = Vec::new();
        let mut queue: VecDeque<(String, usize)> = VecDeque::new();

        visited.insert(center.to_string());
        queue.push_back((center.to_string(), 0));

        while let Some((cur, cur_depth)) = queue.pop_front() {
            if cur_depth >= depth {
                continue;
            }
            let mut step_items: Vec<(String, EdgeTriple)> = Vec::new();
            if let Some(list) = self.adj.get(&cur) {
                for (tgt, rel) in list {
                    if relation_filter.is_none_or(|f| f.contains(rel)) {
                        let triple = (cur.clone(), rel.clone(), tgt.clone());
                        if self.is_edge_allowed(tenant_id, &triple, allowed_docs) {
                            step_items.push((tgt.clone(), triple));
                        }
                    }
                }
            }
            if undirected {
                if let Some(list) = self.rev_adj.get(&cur) {
                    for (src, rel) in list {
                        if relation_filter.is_none_or(|f| f.contains(rel)) {
                            let triple = (src.clone(), rel.clone(), cur.clone());
                            if self.is_edge_allowed(tenant_id, &triple, allowed_docs) {
                                step_items.push((src.clone(), triple));
                            }
                        }
                    }
                }
            }
            step_items.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

            for (nbr, triple) in step_items {
                if !visited.contains(&nbr) {
                    if visited.len() >= max_nodes {
                        continue;
                    }
                    visited.insert(nbr.clone());
                    queue.push_back((nbr, cur_depth + 1));
                }
                if seen_edges.insert(triple.clone()) {
                    edges.push(triple);
                }
            }
        }

        let mut nodes: Vec<String> = visited.into_iter().collect();
        nodes.sort();
        edges.sort();
        (nodes, edges)
    }
}

/// Persistent incremental multi-tenant entity/symbol/span graph for Phase P1-B.
pub struct NativeCrossSpanGraph {
    tenants: HashMap<String, TenantCrossSpanGraph>,
}

impl Default for NativeCrossSpanGraph {
    fn default() -> Self {
        Self::new()
    }
}

impl NativeCrossSpanGraph {
    pub fn new() -> Self {
        Self {
            tenants: HashMap::new(),
        }
    }

    pub fn put_node(&mut self, tenant_id: &str, node_id: &str, meta_json: &str) {
        self.tenants
            .entry(tenant_id.to_string())
            .or_default()
            .upsert_node(node_id, meta_json);
    }

    pub fn link_edge(
        &mut self,
        tenant_id: &str,
        source: &str,
        relation: &str,
        target: &str,
        doc_id: &str,
    ) -> bool {
        self.tenants
            .entry(tenant_id.to_string())
            .or_default()
            .add_edge(source, relation, target, doc_id)
    }

    pub fn link_edges_batch(&mut self, tenant_id: &str, edges: Vec<EdgeBatchItem>) -> usize {
        let tg = self.tenants.entry(tenant_id.to_string()).or_default();
        let mut added = 0usize;
        for (source, relation, target, doc_id, _span_id) in edges {
            if tg.add_edge(&source, &relation, &target, &doc_id) {
                added += 1;
            }
        }
        added
    }

    pub fn remove_document(&mut self, tenant_id: &str, doc_id: &str) -> usize {
        self.tenants
            .get_mut(tenant_id)
            .map_or(0, |tg| tg.remove_document(doc_id))
    }

    pub fn get_node_meta(&self, tenant_id: &str, node_id: &str) -> Option<String> {
        self.tenants
            .get(tenant_id)
            .and_then(|tg| tg.node_meta.get(node_id).cloned())
    }

    pub fn neighbors(
        &self,
        tenant_id: &str,
        node_id: &str,
        relation_filter: Option<&str>,
        direction: &str,
        allowed_docs: Option<Vec<String>>,
    ) -> Vec<EdgeTriple> {
        let allowed_set = allowed_docs.map(|v| v.into_iter().collect::<HashSet<String>>());
        self.tenants.get(tenant_id).map_or_else(Vec::new, |tg| {
            tg.neighbors(
                tenant_id,
                node_id,
                relation_filter,
                direction,
                allowed_set.as_ref(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bfs_shortest_path(
        &self,
        tenant_id: &str,
        start: &str,
        end: &str,
        max_depth: usize,
        relation_filter: Option<Vec<String>>,
        undirected: bool,
        allowed_docs: Option<Vec<String>>,
    ) -> Vec<EdgeTriple> {
        let Some(tg) = self.tenants.get(tenant_id) else {
            return Vec::new();
        };
        let filter_set = relation_filter.map(|v| v.into_iter().collect::<HashSet<String>>());
        let allowed_set = allowed_docs.map(|v| v.into_iter().collect::<HashSet<String>>());
        tg.bfs_shortest_path(
            tenant_id,
            start,
            end,
            max_depth,
            filter_set.as_ref(),
            undirected,
            allowed_set.as_ref(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn extract_subgraph(
        &self,
        tenant_id: &str,
        center: &str,
        depth: usize,
        max_nodes: usize,
        relation_filter: Option<Vec<String>>,
        undirected: bool,
        allowed_docs: Option<Vec<String>>,
    ) -> SubgraphResult {
        let Some(tg) = self.tenants.get(tenant_id) else {
            return (Vec::new(), Vec::new());
        };
        let filter_set = relation_filter.map(|v| v.into_iter().collect::<HashSet<String>>());
        let allowed_set = allowed_docs.map(|v| v.into_iter().collect::<HashSet<String>>());
        tg.extract_subgraph(
            tenant_id,
            center,
            depth,
            max_nodes,
            filter_set.as_ref(),
            undirected,
            allowed_set.as_ref(),
        )
    }

    pub fn stats(&self, tenant_id: &str) -> (usize, usize) {
        self.tenants
            .get(tenant_id)
            .map_or((0, 0), |tg| (tg.node_meta.len(), tg.edge_set.len()))
    }
}

#[cfg(feature = "python")]
mod python {
    use super::{
        bfs_shortest_path, extract_subgraph, find_similar_entities, jaccard_similarity,
        quantity_alu, EdgeBatchItem, EdgeTriple, NativeCrossSpanGraph, SubgraphResult,
    };
    use pyo3::prelude::*;
    use std::collections::HashMap;

    #[pyfunction]
    fn shortest_path(
        adj_list: HashMap<String, Vec<(String, String)>>,
        start: &str,
        end: &str,
        max_depth: usize,
    ) -> Vec<String> {
        bfs_shortest_path(&adj_list, start, end, max_depth)
    }

    #[pyfunction]
    fn subgraph(
        adj_list: HashMap<String, Vec<(String, String)>>,
        center: &str,
        depth: usize,
    ) -> (Vec<String>, Vec<(String, String, String)>) {
        extract_subgraph(&adj_list, center, depth)
    }

    #[pyfunction]
    fn disambiguate_entities(entities: Vec<String>, threshold: f64) -> Vec<(String, String, f64)> {
        find_similar_entities(&entities, threshold)
    }

    #[pyfunction]
    fn entity_similarity(a: &str, b: &str) -> f64 {
        jaccard_similarity(a, b)
    }

    #[pyfunction]
    fn normalize_quantity(value: f64, unit: &str) -> Option<(f64, String)> {
        quantity_alu::normalize_quantity(value, unit)
    }

    #[pyfunction]
    fn dimensions_compatible(unit_a: &str, unit_b: &str) -> bool {
        quantity_alu::dimensions_compatible(unit_a, unit_b)
    }

    #[pyfunction]
    #[pyo3(signature = (op_a, lo_a, hi_a, op_b, lo_b, hi_b, rel_tol=1e-6, abs_tol=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn intervals_compatible(
        op_a: &str,
        lo_a: f64,
        hi_a: f64,
        op_b: &str,
        lo_b: f64,
        hi_b: f64,
        rel_tol: f64,
        abs_tol: f64,
    ) -> bool {
        quantity_alu::intervals_compatible(op_a, lo_a, hi_a, op_b, lo_b, hi_b, rel_tol, abs_tol)
    }

    #[pyfunction]
    #[pyo3(signature = (operators, lows, highs, token_sets, rel_tol=1e-6, abs_tol=0.0, min_shared_tokens=2))]
    #[allow(clippy::too_many_arguments)]
    fn find_incompatible_claim_pairs(
        py: Python<'_>,
        operators: Vec<String>,
        lows: Vec<f64>,
        highs: Vec<f64>,
        token_sets: Vec<Vec<String>>,
        rel_tol: f64,
        abs_tol: f64,
        min_shared_tokens: usize,
    ) -> Vec<(usize, usize)> {
        py.allow_threads(|| {
            quantity_alu::find_incompatible_claim_pairs(
                &operators,
                &lows,
                &highs,
                &token_sets,
                rel_tol,
                abs_tol,
                min_shared_tokens,
            )
        })
    }

    #[pyclass(name = "NativeCrossSpanGraph")]
    pub struct PyNativeCrossSpanGraph(NativeCrossSpanGraph);

    #[pymethods]
    impl PyNativeCrossSpanGraph {
        #[new]
        pub fn new() -> Self {
            Self(NativeCrossSpanGraph::new())
        }

        #[pyo3(signature = (tenant_id, node_id, meta_json=""))]
        pub fn put_node(&mut self, tenant_id: &str, node_id: &str, meta_json: &str) {
            self.0.put_node(tenant_id, node_id, meta_json);
        }

        #[pyo3(signature = (tenant_id, source, relation, target, doc_id=""))]
        pub fn link_edge(
            &mut self,
            tenant_id: &str,
            source: &str,
            relation: &str,
            target: &str,
            doc_id: &str,
        ) -> bool {
            self.0
                .link_edge(tenant_id, source, relation, target, doc_id)
        }

        pub fn link_edges_batch(&mut self, tenant_id: &str, edges: Vec<EdgeBatchItem>) -> usize {
            self.0.link_edges_batch(tenant_id, edges)
        }

        pub fn remove_document(&mut self, tenant_id: &str, doc_id: &str) -> usize {
            self.0.remove_document(tenant_id, doc_id)
        }

        pub fn get_node_meta(&self, tenant_id: &str, node_id: &str) -> Option<String> {
            self.0.get_node_meta(tenant_id, node_id)
        }

        #[pyo3(signature = (tenant_id, node_id, relation_filter=None, direction="both", allowed_docs=None))]
        pub fn neighbors(
            &self,
            tenant_id: &str,
            node_id: &str,
            relation_filter: Option<&str>,
            direction: &str,
            allowed_docs: Option<Vec<String>>,
        ) -> Vec<EdgeTriple> {
            self.0
                .neighbors(tenant_id, node_id, relation_filter, direction, allowed_docs)
        }

        #[pyo3(signature = (tenant_id, start, end, max_depth=6, relation_filter=None, undirected=true, allowed_docs=None))]
        #[allow(clippy::too_many_arguments)]
        pub fn bfs_shortest_path(
            &self,
            tenant_id: &str,
            start: &str,
            end: &str,
            max_depth: usize,
            relation_filter: Option<Vec<String>>,
            undirected: bool,
            allowed_docs: Option<Vec<String>>,
        ) -> Vec<EdgeTriple> {
            self.0.bfs_shortest_path(
                tenant_id,
                start,
                end,
                max_depth,
                relation_filter,
                undirected,
                allowed_docs,
            )
        }

        #[pyo3(signature = (tenant_id, center, depth=2, max_nodes=256, relation_filter=None, undirected=true, allowed_docs=None))]
        #[allow(clippy::too_many_arguments)]
        pub fn extract_subgraph(
            &self,
            tenant_id: &str,
            center: &str,
            depth: usize,
            max_nodes: usize,
            relation_filter: Option<Vec<String>>,
            undirected: bool,
            allowed_docs: Option<Vec<String>>,
        ) -> SubgraphResult {
            self.0.extract_subgraph(
                tenant_id,
                center,
                depth,
                max_nodes,
                relation_filter,
                undirected,
                allowed_docs,
            )
        }

        pub fn stats(&self, tenant_id: &str) -> (usize, usize) {
            self.0.stats(tenant_id)
        }
    }

    #[pymodule]
    fn hbllm_knowledge_graph(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(shortest_path, m)?)?;
        m.add_function(wrap_pyfunction!(subgraph, m)?)?;
        m.add_function(wrap_pyfunction!(disambiguate_entities, m)?)?;
        m.add_function(wrap_pyfunction!(entity_similarity, m)?)?;
        m.add_function(wrap_pyfunction!(normalize_quantity, m)?)?;
        m.add_function(wrap_pyfunction!(dimensions_compatible, m)?)?;
        m.add_function(wrap_pyfunction!(intervals_compatible, m)?)?;
        m.add_function(wrap_pyfunction!(find_incompatible_claim_pairs, m)?)?;
        m.add_class::<PyNativeCrossSpanGraph>()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_graph() -> HashMap<String, Vec<(String, String)>> {
        let mut adj = HashMap::new();
        adj.insert(
            "A".into(),
            vec![("B".into(), "knows".into()), ("C".into(), "likes".into())],
        );
        adj.insert("B".into(), vec![("D".into(), "works_with".into())]);
        adj.insert("C".into(), vec![("D".into(), "related_to".into())]);
        adj
    }

    #[test]
    fn test_bfs_direct_neighbor() {
        let adj = make_graph();
        let path = bfs_shortest_path(&adj, "A", "B", 5);
        assert_eq!(path, vec!["A", "B"]);
    }

    #[test]
    fn test_bfs_two_hops() {
        let adj = make_graph();
        let path = bfs_shortest_path(&adj, "A", "D", 5);
        assert_eq!(path.len(), 3);
        assert_eq!(path[0], "A");
        assert_eq!(path[2], "D");
    }

    #[test]
    fn test_bfs_no_path() {
        let adj = make_graph();
        let path = bfs_shortest_path(&adj, "D", "A", 10); // No reverse edges
        assert!(path.is_empty());
    }

    #[test]
    fn test_bfs_same_node() {
        let adj = make_graph();
        let path = bfs_shortest_path(&adj, "A", "A", 5);
        assert_eq!(path, vec!["A"]);
    }

    #[test]
    fn test_bfs_max_depth() {
        let adj = make_graph();
        // A→B→D is 3 nodes (2 hops). With max_depth=1, path length limited to 1 hop.
        let path = bfs_shortest_path(&adj, "A", "D", 1);
        assert!(path.is_empty(), "Should not find D at depth 1");
    }

    #[test]
    fn test_subgraph_depth_0() {
        let adj = make_graph();
        let (nodes, edges) = extract_subgraph(&adj, "A", 0);
        assert_eq!(nodes.len(), 1);
        assert!(nodes.contains(&"A".to_string()));
        assert!(edges.is_empty());
    }

    #[test]
    fn test_subgraph_depth_1() {
        let adj = make_graph();
        let (nodes, edges) = extract_subgraph(&adj, "A", 1);
        assert!(nodes.contains(&"A".to_string()));
        assert!(nodes.contains(&"B".to_string()));
        assert!(nodes.contains(&"C".to_string()));
        assert_eq!(edges.len(), 2); // A→B and A→C
    }

    #[test]
    fn test_jaccard_identical() {
        let sim = jaccard_similarity("hello", "hello");
        assert!((sim - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_jaccard_disjoint() {
        let sim = jaccard_similarity("abc", "xyz");
        assert!((sim - 0.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_jaccard_empty_strings() {
        let sim = jaccard_similarity("", "");
        assert!((sim - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_find_similar_threshold() {
        let entities = vec![
            "machine learning".to_string(),
            "machine learning model".to_string(),
            "quantum physics".to_string(),
        ];
        let results = find_similar_entities(&entities, 0.5);
        // "machine learning" and "machine learning model" should be similar
        assert!(!results.is_empty());
        assert!(results[0].2 >= 0.5);
        // "quantum physics" should not match
        let has_quantum_ml_pair = results.iter().any(|(a, b, _)| {
            (a.contains("quantum") && b.contains("machine"))
                || (a.contains("machine") && b.contains("quantum"))
        });
        assert!(!has_quantum_ml_pair);
    }

    #[test]
    fn test_cross_span_graph_tenancy_path_and_removal() {
        let mut g = NativeCrossSpanGraph::new();
        g.put_node("t1", "span_early", "{\"ord\":0}");
        g.put_node("t1", "span_late", "{\"ord\":880}");
        assert!(g.link_edge("t1", "span_early", "defines", "sym:QuotaGuard", "doc_1"));
        assert!(!g.link_edge("t1", "span_early", "defines", "sym:QuotaGuard", "doc_1"));
        assert!(g.link_edge("t1", "span_late", "references", "sym:QuotaGuard", "doc_2"));
        assert!(g.link_edge("t2", "span_other", "defines", "sym:QuotaGuard", "doc_1"));

        // Tenant isolation
        assert_eq!(g.stats("t1").1, 2);
        assert_eq!(g.stats("t2").1, 1);

        // Undirected 2-hop connection from late usage back to early definition
        let path = g.bfs_shortest_path("t1", "span_late", "span_early", 4, None, true, None);
        assert_eq!(path.len(), 2);
        assert_eq!(
            path[0],
            (
                "span_late".into(),
                "references".into(),
                "sym:QuotaGuard".into()
            )
        );
        assert_eq!(
            path[1],
            (
                "span_early".into(),
                "defines".into(),
                "sym:QuotaGuard".into()
            )
        );

        // Subgraph extraction & project/collection allowed_docs isolation
        let (nodes, edges) = g.extract_subgraph("t1", "sym:QuotaGuard", 1, 10, None, true, None);
        assert_eq!(nodes.len(), 3);
        assert_eq!(edges.len(), 2);

        // Cross-doc supersession + allowed_docs fail-closed isolation
        g.link_edge(
            "t1",
            "doc::t1::doc_2",
            "supersedes",
            "doc::t1::doc_1",
            "doc_2",
        );
        assert!(g
            .bfs_shortest_path(
                "t1",
                "span_late",
                "span_early",
                4,
                None,
                true,
                Some(vec!["doc_1".into()])
            )
            .is_empty());
        assert!(g
            .neighbors("t1", "doc::t1::doc_2", None, "both", Some(vec![]))
            .is_empty());

        // Document removal only deletes doc_2 edges
        assert_eq!(g.remove_document("t1", "doc_2"), 2);
        assert_eq!(g.stats("t1").1, 1);
        assert!(g
            .bfs_shortest_path("t1", "span_late", "span_early", 4, None, true, None)
            .is_empty());
    }
}
