//! Thin PyO3 bindings for the pure-Rust `hbllm_hcir_graph` substrate.
//!
//! Compiled only when the `python` feature is enabled.

use parking_lot::RwLock;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use std::collections::{BTreeMap, HashMap};

use crate::algorithms;
use crate::fold_events;
use crate::graph::{FastEdge, FastNode, GraphState};

#[pyclass(name = "NativeGraph")]
pub struct PyNativeGraph {
    pub state: RwLock<GraphState>,
}

impl Default for PyNativeGraph {
    fn default() -> Self {
        Self::new()
    }
}

#[pymethods]
impl PyNativeGraph {
    #[new]
    pub fn new() -> Self {
        Self {
            state: RwLock::new(GraphState::new()),
        }
    }

    /// O(1) root snapshot creation via chunk-granular structural sharing.
    pub fn snapshot(&self) -> Self {
        let current = self.state.read();
        Self {
            state: RwLock::new(current.snapshot()),
        }
    }

    pub fn node_count(&self) -> usize {
        self.state.read().node_count()
    }

    pub fn edge_count(&self) -> usize {
        self.state.read().edge_count()
    }

    pub fn has_node(&self, id: &str) -> bool {
        self.state.read().contains_node(id)
    }

    pub fn has_edge(&self, id: &str) -> bool {
        self.state.read().contains_edge(id)
    }

    #[pyo3(signature = (id, node_type, lifecycle=None, properties=None, created_at=None))]
    pub fn add_node(
        &self,
        id: String,
        node_type: String,
        lifecycle: Option<String>,
        properties: Option<HashMap<String, String>>,
        created_at: Option<f64>,
    ) {
        let node = FastNode {
            id,
            node_type,
            lifecycle: lifecycle.unwrap_or_else(|| "ACTIVE".to_string()),
            properties: properties.unwrap_or_default(),
            created_at: created_at.unwrap_or(0.0),
        };
        let mut state = self.state.write();
        *state = state.with_node_added(node);
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (id, edge_type, sources, targets, weight=None, properties=None, created_at=None))]
    pub fn add_edge(
        &self,
        id: String,
        edge_type: String,
        sources: Vec<String>,
        targets: Vec<String>,
        weight: Option<f64>,
        properties: Option<HashMap<String, String>>,
        created_at: Option<f64>,
    ) {
        let edge = FastEdge {
            id,
            edge_type,
            sources,
            targets,
            weight: weight.unwrap_or(1.0),
            properties: properties.unwrap_or_default(),
            created_at: created_at.unwrap_or(0.0),
        };
        let mut state = self.state.write();
        *state = state.with_edge_added(edge);
    }

    pub fn remove_node(&self, id: &str) {
        let mut state = self.state.write();
        *state = state.with_node_removed(id);
    }

    pub fn remove_edge(&self, id: &str) {
        let mut state = self.state.write();
        *state = state.with_edge_removed(id);
    }

    pub fn get_node<'py>(&self, py: Python<'py>, id: &str) -> PyResult<Option<Bound<'py, PyDict>>> {
        let state = self.state.read();
        if let Some(node) = state.get_node(id) {
            let dict = PyDict::new(py);
            dict.set_item("id", &node.id)?;
            dict.set_item("node_type", &node.node_type)?;
            dict.set_item("lifecycle", &node.lifecycle)?;
            dict.set_item("properties", &node.properties)?;
            dict.set_item("created_at", node.created_at)?;
            Ok(Some(dict))
        } else {
            Ok(None)
        }
    }

    pub fn get_edge<'py>(&self, py: Python<'py>, id: &str) -> PyResult<Option<Bound<'py, PyDict>>> {
        let state = self.state.read();
        if let Some(edge) = state.get_edge(id) {
            let dict = PyDict::new(py);
            dict.set_item("id", &edge.id)?;
            dict.set_item("edge_type", &edge.edge_type)?;
            dict.set_item("sources", &edge.sources)?;
            dict.set_item("targets", &edge.targets)?;
            dict.set_item("weight", edge.weight)?;
            dict.set_item("properties", &edge.properties)?;
            dict.set_item("created_at", edge.created_at)?;
            Ok(Some(dict))
        } else {
            Ok(None)
        }
    }

    pub fn edges_from<'py>(&self, py: Python<'py>, node_id: &str) -> PyResult<Bound<'py, PyList>> {
        let state = self.state.read();
        let edges = state.edges_from(node_id);
        let list = PyList::empty(py);
        for e in edges {
            let dict = PyDict::new(py);
            dict.set_item("id", &e.id)?;
            dict.set_item("edge_type", &e.edge_type)?;
            dict.set_item("sources", &e.sources)?;
            dict.set_item("targets", &e.targets)?;
            dict.set_item("weight", e.weight)?;
            dict.set_item("properties", &e.properties)?;
            dict.set_item("created_at", e.created_at)?;
            list.append(dict)?;
        }
        Ok(list)
    }

    pub fn edges_to<'py>(&self, py: Python<'py>, node_id: &str) -> PyResult<Bound<'py, PyList>> {
        let state = self.state.read();
        let edges = state.edges_to(node_id);
        let list = PyList::empty(py);
        for e in edges {
            let dict = PyDict::new(py);
            dict.set_item("id", &e.id)?;
            dict.set_item("edge_type", &e.edge_type)?;
            dict.set_item("sources", &e.sources)?;
            dict.set_item("targets", &e.targets)?;
            dict.set_item("weight", e.weight)?;
            dict.set_item("properties", &e.properties)?;
            dict.set_item("created_at", e.created_at)?;
            list.append(dict)?;
        }
        Ok(list)
    }

    pub fn nodes_of_type<'py>(
        &self,
        py: Python<'py>,
        node_type: &str,
    ) -> PyResult<Bound<'py, PyList>> {
        let state = self.state.read();
        let nodes = state.nodes_of_type(node_type);
        let list = PyList::empty(py);
        for n in nodes {
            let dict = PyDict::new(py);
            dict.set_item("id", &n.id)?;
            dict.set_item("node_type", &n.node_type)?;
            dict.set_item("lifecycle", &n.lifecycle)?;
            dict.set_item("properties", &n.properties)?;
            dict.set_item("created_at", n.created_at)?;
            list.append(dict)?;
        }
        Ok(list)
    }

    #[pyo3(signature = (start, end, max_depth=None))]
    pub fn bfs_path(&self, start: &str, end: &str, max_depth: Option<usize>) -> Vec<String> {
        self.state
            .read()
            .bfs_path(start, end, max_depth.unwrap_or(10))
    }

    #[pyo3(signature = (center_id, max_depth=None))]
    pub fn subgraph_bfs<'py>(
        &self,
        py: Python<'py>,
        center_id: &str,
        max_depth: Option<usize>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let state = self.state.read();
        let (nodes, edges) = state.subgraph_bfs(center_id, max_depth.unwrap_or(3));

        let py_nodes = PyList::empty(py);
        for n in nodes {
            let dict = PyDict::new(py);
            dict.set_item("id", &n.id)?;
            dict.set_item("node_type", &n.node_type)?;
            dict.set_item("lifecycle", &n.lifecycle)?;
            dict.set_item("properties", &n.properties)?;
            dict.set_item("created_at", n.created_at)?;
            py_nodes.append(dict)?;
        }

        let py_edges = PyList::empty(py);
        for e in edges {
            let dict = PyDict::new(py);
            dict.set_item("id", &e.id)?;
            dict.set_item("edge_type", &e.edge_type)?;
            dict.set_item("sources", &e.sources)?;
            dict.set_item("targets", &e.targets)?;
            dict.set_item("weight", e.weight)?;
            dict.set_item("properties", &e.properties)?;
            dict.set_item("created_at", e.created_at)?;
            py_edges.append(dict)?;
        }

        PyTuple::new(py, [py_nodes, py_edges])
    }

    pub fn canonical_hash(&self) -> String {
        self.state.read().canonical_hash()
    }
}

#[pyfunction]
pub fn blake3_hash(data: &[u8]) -> String {
    algorithms::blake3_hash(data)
}

#[pyfunction]
pub fn topological_connected_components(
    height: usize,
    width: usize,
    barriers: Vec<(usize, usize)>,
) -> Vec<Vec<(usize, usize)>> {
    algorithms::topological_connected_components(height, width, barriers)
}

#[pyfunction]
pub fn fast_collision_cone_sweep(
    trajectories: Vec<(i32, i32, i32, i32, usize)>,
    target_pos: (i32, i32),
    max_horizon: usize,
    clearance: i32,
) -> Option<usize> {
    algorithms::fast_collision_cone_sweep(trajectories, target_pos, max_horizon, clearance)
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (height, width, start, goal, barriers, step_size=None, max_iterations=None, allow_partial=None, standoff_goal=None))]
pub fn fast_geodesic_astar(
    height: usize,
    width: usize,
    start: (usize, usize),
    goal: (usize, usize),
    barriers: Vec<(usize, usize)>,
    step_size: Option<usize>,
    max_iterations: Option<usize>,
    allow_partial: Option<bool>,
    standoff_goal: Option<bool>,
) -> Vec<(usize, usize)> {
    algorithms::fast_geodesic_astar(
        height,
        width,
        start,
        goal,
        barriers,
        step_size,
        max_iterations,
        allow_partial,
        standoff_goal,
    )
}

/// Fold `(event_type, data_json)` pairs into serialized `(nodes_json, edges_json)` arrays.
#[pyfunction]
fn fold_events_json_to_snapshot(
    py: Python<'_>,
    events: Vec<(String, String)>,
) -> PyResult<(String, String)> {
    let folded = py
        .allow_threads(move || fold_events::fold_events_json(&events))
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    let nodes_json = serde_json::to_string(&folded.nodes)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    let edges_json = serde_json::to_string(&folded.edges)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    Ok((nodes_json, edges_json))
}

/// Fold `(event_type, data_json)` pairs directly into a checkpoint `data_json` payload.
#[pyfunction]
fn fold_events_json_to_checkpoint(
    py: Python<'_>,
    events: Vec<(String, String)>,
    compacted_events: usize,
    compacted_through: i64,
    pre_compaction_hash: String,
) -> PyResult<String> {
    py.allow_threads(move || {
        fold_events::fold_events_to_checkpoint_json(
            &events,
            compacted_events,
            compacted_through,
            &pre_compaction_hash,
        )
    })
    .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (nodes, edges, normalized=true, directed=false))]
pub fn betweenness_centrality(
    py: Python<'_>,
    nodes: Vec<String>,
    edges: Vec<(String, String)>,
    normalized: bool,
    directed: bool,
) -> BTreeMap<String, f64> {
    py.allow_threads(move || {
        algorithms::betweenness_centrality(&nodes, &edges, normalized, directed)
    })
}

#[pyfunction]
#[pyo3(signature = (nodes, weighted_edges, source, wasserman_faust=false))]
pub fn closeness_centrality(
    py: Python<'_>,
    nodes: Vec<String>,
    weighted_edges: Vec<(String, String, f64)>,
    source: String,
    wasserman_faust: bool,
) -> PyResult<f64> {
    py.allow_threads(move || {
        algorithms::closeness_centrality(&nodes, &weighted_edges, &source, wasserman_faust)
    })
    .map_err(pyo3::exceptions::PyValueError::new_err)
}

#[pyfunction]
pub fn kruskal_mst_indices(
    py: Python<'_>,
    edges: Vec<(String, String, f64)>,
) -> PyResult<(Vec<usize>, f64)> {
    py.allow_threads(move || algorithms::kruskal_mst_indices(&edges))
        .map_err(pyo3::exceptions::PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (nodes, edges, strict_dag=false))]
pub fn compute_transitive_reduction_pairs(
    py: Python<'_>,
    nodes: Vec<String>,
    edges: Vec<(String, String)>,
    strict_dag: bool,
) -> PyResult<Vec<(String, String)>> {
    py.allow_threads(move || {
        algorithms::compute_transitive_reduction_pairs(&nodes, &edges, strict_dag)
    })
    .map_err(pyo3::exceptions::PyValueError::new_err)
}

#[pyfunction]
pub fn compute_transitive_closure_pairs(
    py: Python<'_>,
    nodes: Vec<String>,
    edges: Vec<(String, String)>,
) -> Vec<(String, String)> {
    py.allow_threads(move || algorithms::compute_transitive_closure_pairs(&nodes, &edges))
}

#[pymodule]
fn hbllm_hcir_graph(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyNativeGraph>()?;
    m.add_function(wrap_pyfunction!(blake3_hash, m)?)?;
    m.add_function(wrap_pyfunction!(topological_connected_components, m)?)?;
    m.add_function(wrap_pyfunction!(fast_collision_cone_sweep, m)?)?;
    m.add_function(wrap_pyfunction!(fast_geodesic_astar, m)?)?;
    m.add_function(wrap_pyfunction!(fold_events_json_to_snapshot, m)?)?;
    m.add_function(wrap_pyfunction!(fold_events_json_to_checkpoint, m)?)?;
    m.add_function(wrap_pyfunction!(betweenness_centrality, m)?)?;
    m.add_function(wrap_pyfunction!(closeness_centrality, m)?)?;
    m.add_function(wrap_pyfunction!(kruskal_mst_indices, m)?)?;
    m.add_function(wrap_pyfunction!(compute_transitive_reduction_pairs, m)?)?;
    m.add_function(wrap_pyfunction!(compute_transitive_closure_pairs, m)?)?;
    Ok(())
}
