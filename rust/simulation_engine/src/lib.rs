//! Native Mental Simulation Engine & Resident Cognitive Runtime — PyO3 Bindings.

pub mod adversarial_search;
pub mod counterfactual_search;
pub mod entity_set_search;
pub mod geometry;
pub mod graph_search;
pub mod rollout;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::collections::HashMap;

use crate::adversarial_search::{
    run_adversarial_search as rust_adversarial_search,
    run_adversarial_search_cached as rust_adversarial_search_cached, AdversarialSearchCache,
    MoveSpec, RootMoveInput, UnitClassMeta,
};
use crate::counterfactual_search::{rust_search_counterfactual_vars, OpTransitions};
use crate::entity_set_search::{rust_search_entity_set_dynamics, EntityActionModel, EntityTriplet};
use crate::geometry::{evaluate_support_stability as rust_eval_support, FastAABB};
use crate::graph_search::{
    run_betti_invariants as rust_betti_invariants, run_frontier_bfs as rust_frontier_bfs,
    run_geodesic_reach as rust_geodesic_reach, run_goal_descent_bfs as rust_goal_descent_bfs,
    run_multi_step_rules as rust_multi_step_rules,
    run_stochastic_shortest_path as rust_stochastic_shortest_path,
    run_weighted_cut_set as rust_weighted_cut_set, run_weighted_min_cut as rust_weighted_min_cut,
    BettiInvariantsOutput, FactVal, GoalInput, PrecondVal, RuleInput, TransitionGraphEngine,
    WeightedCutSetOutput, WeightedMinCutOutput,
};
use crate::rollout::{
    evaluate_parallel_rollouts as rust_eval_rollouts, ActionStep, BranchSpec,
    NativeCognitiveRuntime as RustRuntime,
};

#[pyclass]
pub struct NativeCognitiveRuntime {
    inner: RustRuntime,
}

impl Default for NativeCognitiveRuntime {
    fn default() -> Self {
        Self::new()
    }
}

#[pymethods]
impl NativeCognitiveRuntime {
    #[new]
    pub fn new() -> Self {
        Self {
            inner: RustRuntime::new(),
        }
    }

    pub fn node_count(&self) -> usize {
        self.inner.node_count()
    }

    pub fn edge_count(&self) -> usize {
        self.inner.edge_count()
    }

    pub fn canonical_hash(&self) -> String {
        self.inner.canonical_hash()
    }

    pub fn add_node(
        &self,
        id: String,
        node_type: String,
        lifecycle: String,
        properties: HashMap<String, String>,
        created_at: f64,
    ) {
        self.inner
            .add_node(id, node_type, lifecycle, properties, created_at);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_edge(
        &self,
        id: String,
        edge_type: String,
        sources: Vec<String>,
        targets: Vec<String>,
        weight: f64,
        properties: HashMap<String, String>,
        created_at: f64,
    ) {
        self.inner.add_edge(
            id, edge_type, sources, targets, weight, properties, created_at,
        );
    }

    pub fn clear_cache(&self) {
        self.inner.clear_cache();
    }

    pub fn cache_size(&self) -> usize {
        self.inner.cache_size()
    }

    /// Evaluates branch rollouts against resident state with DAG memoization, releasing the GIL.
    pub fn evaluate_rollouts<'py>(
        &self,
        py: Python<'py>,
        branches: &Bound<'py, PyList>,
        seed_hash: String,
    ) -> PyResult<(Bound<'py, PyList>, Bound<'py, PyDict>)> {
        // 1. Extract BranchSpecs from Python
        let mut specs = Vec::with_capacity(branches.len());
        for item in branches.iter() {
            let dict = item.downcast::<PyDict>()?;
            let branch_id: u32 = dict
                .get_item("branch_id")?
                .map(|v| v.extract())
                .transpose()?
                .unwrap_or(0);
            let initial_risk: f64 = dict
                .get_item("initial_risk")?
                .map(|v| v.extract())
                .transpose()?
                .unwrap_or(0.0);
            let initial_cost: f64 = dict
                .get_item("initial_cost")?
                .map(|v| v.extract())
                .transpose()?
                .unwrap_or(0.0);
            let max_steps: u32 = dict
                .get_item("max_steps")?
                .map(|v| v.extract())
                .transpose()?
                .unwrap_or(20);

            let py_actions: Bound<'_, PyList> = dict
                .get_item("actions")?
                .map(|v| v.extract())
                .transpose()?
                .unwrap_or_else(|| PyList::empty(py));
            let mut actions = Vec::with_capacity(py_actions.len());

            for act_item in py_actions.iter() {
                let act_dict = act_item.downcast::<PyDict>()?;
                let operator: String = act_dict
                    .get_item("operator")?
                    .map(|v| v.extract())
                    .transpose()?
                    .unwrap_or_default();
                let subject: String = act_dict
                    .get_item("subject")?
                    .map(|v| v.extract())
                    .transpose()?
                    .unwrap_or_default();
                let target: String = act_dict
                    .get_item("target")?
                    .map(|v| v.extract())
                    .transpose()?
                    .unwrap_or_default();
                let parameters: HashMap<String, f64> = act_dict
                    .get_item("parameters")?
                    .map(|v| v.extract())
                    .transpose()?
                    .unwrap_or_default();

                actions.push(ActionStep {
                    operator,
                    subject,
                    target,
                    parameters,
                });
            }

            specs.push(BranchSpec {
                branch_id,
                actions,
                initial_risk,
                initial_cost,
                max_steps,
            });
        }

        // 2. Release GIL and evaluate
        let runtime = self.inner.clone();
        let (results, stats) =
            py.allow_threads(move || runtime.evaluate_rollouts(&specs, &seed_hash));

        // 3. Convert results to Python
        let py_results = PyList::empty(py);
        for r in results {
            let dict = PyDict::new(py);
            dict.set_item("branch_id", r.branch_id)?;
            dict.set_item("success_probability", r.success_probability)?;
            dict.set_item("risk_score", r.risk_score)?;
            dict.set_item("trajectory_cost", r.trajectory_cost)?;
            dict.set_item("final_state_hash", r.final_state_hash)?;
            dict.set_item("steps_executed", r.steps_executed)?;
            dict.set_item("terminal_status", r.terminal_status)?;
            py_results.append(dict)?;
        }

        let py_stats = PyDict::new(py);
        py_stats.set_item("cache_hits", stats.cache_hits)?;
        py_stats.set_item("cache_misses", stats.cache_misses)?;
        py_stats.set_item("transitions_evaluated", stats.transitions_evaluated)?;
        py_stats.set_item("branches_reused", stats.branches_reused)?;

        Ok((py_results, py_stats))
    }
}

#[pyfunction]
#[pyo3(signature = (upper_bounds, base_bounds, tolerance=None))]
pub fn evaluate_support_stability(
    upper_bounds: (f64, f64, f64, f64, f64, f64),
    base_bounds: (f64, f64, f64, f64, f64, f64),
    tolerance: Option<f64>,
) -> (bool, f64) {
    let upper = FastAABB::new(
        upper_bounds.0,
        upper_bounds.1,
        upper_bounds.2,
        upper_bounds.3,
        upper_bounds.4,
        upper_bounds.5,
    );
    let base = FastAABB::new(
        base_bounds.0,
        base_bounds.1,
        base_bounds.2,
        base_bounds.3,
        base_bounds.4,
        base_bounds.5,
    );
    rust_eval_support(&upper, &base, tolerance.unwrap_or(0.05))
}

#[pyfunction]
pub fn evaluate_parallel_rollouts<'py>(
    py: Python<'py>,
    branches: &Bound<'py, PyList>,
    seed_hash: String,
) -> PyResult<Bound<'py, PyList>> {
    let mut specs = Vec::with_capacity(branches.len());
    for item in branches.iter() {
        let dict = item.downcast::<PyDict>()?;
        let branch_id: u32 = dict
            .get_item("branch_id")?
            .map(|v| v.extract())
            .transpose()?
            .unwrap_or(0);
        let initial_risk: f64 = dict
            .get_item("initial_risk")?
            .map(|v| v.extract())
            .transpose()?
            .unwrap_or(0.0);
        let initial_cost: f64 = dict
            .get_item("initial_cost")?
            .map(|v| v.extract())
            .transpose()?
            .unwrap_or(0.0);
        let max_steps: u32 = dict
            .get_item("max_steps")?
            .map(|v| v.extract())
            .transpose()?
            .unwrap_or(20);

        let py_actions: Bound<'_, PyList> = dict
            .get_item("actions")?
            .map(|v| v.extract())
            .transpose()?
            .unwrap_or_else(|| PyList::empty(py));
        let mut actions = Vec::with_capacity(py_actions.len());

        for act_item in py_actions.iter() {
            let act_dict = act_item.downcast::<PyDict>()?;
            let operator: String = act_dict
                .get_item("operator")?
                .map(|v| v.extract())
                .transpose()?
                .unwrap_or_default();
            let subject: String = act_dict
                .get_item("subject")?
                .map(|v| v.extract())
                .transpose()?
                .unwrap_or_default();
            let target: String = act_dict
                .get_item("target")?
                .map(|v| v.extract())
                .transpose()?
                .unwrap_or_default();
            let parameters: HashMap<String, f64> = act_dict
                .get_item("parameters")?
                .map(|v| v.extract())
                .transpose()?
                .unwrap_or_default();

            actions.push(ActionStep {
                operator,
                subject,
                target,
                parameters,
            });
        }

        specs.push(BranchSpec {
            branch_id,
            actions,
            initial_risk,
            initial_cost,
            max_steps,
        });
    }

    let results = py.allow_threads(move || rust_eval_rollouts(specs, &seed_hash));

    let py_results = PyList::empty(py);
    for r in results {
        let dict = PyDict::new(py);
        dict.set_item("branch_id", r.branch_id)?;
        dict.set_item("success_probability", r.success_probability)?;
        dict.set_item("risk_score", r.risk_score)?;
        dict.set_item("trajectory_cost", r.trajectory_cost)?;
        dict.set_item("final_state_hash", r.final_state_hash)?;
        dict.set_item("steps_executed", r.steps_executed)?;
        dict.set_item("terminal_status", r.terminal_status)?;
        py_results.append(dict)?;
    }

    Ok(py_results)
}

type SpecTupleIn = (
    (i32, i32, bool, i32, i32, i32, i32, i32, bool),
    Vec<i32>,
    Vec<i32>,
    Vec<i32>,
    Vec<(i32, i32, bool, i32)>,
);

type ClassMetaIn = Vec<(i32, f64, bool, i32)>;
type RootMoveIn = Vec<(usize, usize, usize, usize, f64, bool)>;
type ParsedAdversarialInputs = (
    Vec<UnitClassMeta>,
    Vec<(i32, i32, bool, MoveSpec)>,
    Vec<RootMoveInput>,
);
type FactTupleIn = (u8, i64, f64);
type RuleTupleIn = (
    Vec<(usize, FactTupleIn)>,
    Vec<(usize, FactTupleIn)>,
    Vec<(usize, f64)>,
    bool,
    bool,
    bool,
);

fn decode_fact_val(tag: u8, iv: i64, fv: f64) -> FactVal {
    match tag {
        0 => FactVal::Missing,
        1 => FactVal::NoneVal,
        2 => FactVal::Bool(iv != 0),
        3 => FactVal::Int(iv),
        4 => FactVal::Float(fv),
        _ => FactVal::Sym(iv as i32),
    }
}

fn parse_adversarial_inputs(
    board_len: usize,
    height: usize,
    width: usize,
    class_meta: ClassMetaIn,
    specs: Vec<SpecTupleIn>,
    root_moves: RootMoveIn,
) -> PyResult<ParsedAdversarialInputs> {
    if height == 0 || width == 0 {
        return Err(PyValueError::new_err("height and width must be > 0"));
    }
    let expected_len = height
        .checked_mul(width)
        .ok_or_else(|| PyValueError::new_err("height * width overflow"))?;
    if board_len != expected_len {
        return Err(PyValueError::new_err(
            "board length must equal height * width",
        ));
    }
    if root_moves.is_empty() {
        return Err(PyValueError::new_err("root_moves must not be empty"));
    }

    let classes: Vec<UnitClassMeta> = class_meta
        .into_iter()
        .map(|(cid, value, is_crit, promo_cid)| UnitClassMeta {
            cid,
            value,
            is_crit,
            promo_cid,
        })
        .collect();

    let spec_items: Vec<(i32, i32, bool, MoveSpec)> = specs
        .into_iter()
        .map(
            |(
                (cid, t, is_cap, ufdr, udc, sdr, sdc, max_s, req_clear),
                rej_steps,
                acc_ranks,
                rej_ranks,
                rej_exact,
            )| {
                (
                    cid,
                    t,
                    is_cap,
                    MoveSpec {
                        ufdr,
                        udc,
                        sdr,
                        sdc,
                        max_s,
                        req_clear,
                        rej_steps,
                        acc_ranks,
                        rej_ranks,
                        rej_exact,
                    },
                )
            },
        )
        .collect();

    let mut roots: Vec<RootMoveInput> = Vec::with_capacity(root_moves.len());
    for (fr, fc, tr, tc, tag_prio, is_probe) in root_moves {
        if fr >= height || fc >= width || tr >= height || tc >= width {
            return Err(PyValueError::new_err(
                "root_moves coordinates out of board bounds",
            ));
        }
        roots.push(RootMoveInput {
            fr,
            fc,
            tr,
            tc,
            tag_prio,
            is_probe,
        });
    }

    Ok((classes, spec_items, roots))
}

/// Persistent compiled adversarial searcher reusing TT & quiet history across turns.
#[pyclass]
pub struct NativeAdversarialSearcher {
    cache: AdversarialSearchCache,
}

impl Default for NativeAdversarialSearcher {
    fn default() -> Self {
        Self::new()
    }
}

#[pymethods]
impl NativeAdversarialSearcher {
    #[new]
    fn new() -> Self {
        Self {
            cache: AdversarialSearchCache::new(),
        }
    }

    fn clear(&mut self) {
        self.cache.clear();
    }

    #[allow(clippy::too_many_arguments)]
    fn search(
        &mut self,
        py: Python<'_>,
        board: Vec<i16>,
        height: usize,
        width: usize,
        team: i32,
        fs_pos: i32,
        fs_neg: i32,
        class_meta: ClassMetaIn,
        specs: Vec<SpecTupleIn>,
        root_moves: RootMoveIn,
        history_boards: Vec<Vec<i16>>,
        stand_pat_root: f64,
        max_depth: i32,
        time_budget_ms: f64,
    ) -> PyResult<(usize, usize, usize, usize, f64, i32)> {
        let (classes, spec_items, roots) =
            parse_adversarial_inputs(board.len(), height, width, class_meta, specs, root_moves)?;
        let cache = &mut self.cache;
        Ok(py.allow_threads(move || {
            rust_adversarial_search_cached(
                board,
                height,
                width,
                team,
                fs_pos,
                fs_neg,
                &classes,
                spec_items,
                roots,
                &history_boards,
                stand_pat_root,
                max_depth,
                time_budget_ms,
                cache,
            )
        }))
    }
}

/// Persistent Rust-side transition graph handle avoiding per-turn Python dict serialization.
#[pyclass]
pub struct NativeTransitionGraph {
    engine: TransitionGraphEngine,
}

impl Default for NativeTransitionGraph {
    fn default() -> Self {
        Self::new()
    }
}

#[pymethods]
impl NativeTransitionGraph {
    #[new]
    fn new() -> Self {
        Self {
            engine: TransitionGraphEngine::new(),
        }
    }

    fn clear(&mut self) {
        self.engine.clear();
    }

    fn set_unexplored(&mut self, sig: &[u8], unexplored: bool) -> usize {
        self.engine.set_unexplored(sig, unexplored)
    }

    fn upsert_edge(&mut self, src_sig: &[u8], dst_sig: &[u8], edge_id: i32) {
        self.engine.upsert_edge(src_sig, dst_sig, edge_id);
    }

    fn bfs_frontier(
        &self,
        py: Python<'_>,
        start_sig: Vec<u8>,
        blocked_first_edges: Vec<i32>,
        max_depth: usize,
        max_states: usize,
    ) -> PyResult<Option<Vec<i32>>> {
        let eng = &self.engine;
        Ok(py.allow_threads(move || {
            eng.bfs_frontier(&start_sig, &blocked_first_edges, max_depth, max_states)
        }))
    }
}

/// Executes iterative-deepening alpha-beta + quiescence search over flat domain-blind grids with GIL released.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn search_turn_based_grid(
    py: Python<'_>,
    board: Vec<i16>,
    height: usize,
    width: usize,
    team: i32,
    fs_pos: i32,
    fs_neg: i32,
    class_meta: ClassMetaIn,
    specs: Vec<SpecTupleIn>,
    root_moves: RootMoveIn,
    history_boards: Vec<Vec<i16>>,
    stand_pat_root: f64,
    max_depth: i32,
    time_budget_ms: f64,
) -> PyResult<(usize, usize, usize, usize, f64, i32)> {
    let (classes, spec_items, roots) =
        parse_adversarial_inputs(board.len(), height, width, class_meta, specs, root_moves)?;

    Ok(py.allow_threads(move || {
        rust_adversarial_search(
            board,
            height,
            width,
            team,
            fs_pos,
            fs_neg,
            &classes,
            spec_items,
            roots,
            &history_boards,
            stand_pat_root,
            max_depth,
            time_budget_ms,
        )
    }))
}

/// Shortest-path BFS over compacted symbolic transition graphs with GIL released.
#[pyfunction]
fn search_frontier_bfs(
    py: Python<'_>,
    adj: Vec<Vec<(usize, i32, bool)>>,
    unexplored: Vec<bool>,
    start_node: usize,
    max_depth: usize,
    max_states: usize,
) -> PyResult<Option<Vec<i32>>> {
    Ok(py.allow_threads(move || {
        rust_frontier_bfs(&adj, &unexplored, start_node, max_depth, max_states)
    }))
}

/// Deep shortest-path BFS over compacted transition graphs to recover lower goal distance with GIL released.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn search_goal_descent_bfs(
    py: Python<'_>,
    adj: Vec<Vec<(usize, i32, bool)>>,
    goal_dists: Vec<f64>,
    visit_counts: Vec<usize>,
    start_node: usize,
    curr_gdist: f64,
    best_goal_node: usize,
    has_regression: bool,
    max_depth: usize,
    max_expansions: usize,
    max_visit_count: usize,
) -> PyResult<Option<Vec<i32>>> {
    py.allow_threads(move || {
        rust_goal_descent_bfs(
            &adj,
            &goal_dists,
            &visit_counts,
            start_node,
            curr_gdist,
            best_goal_node,
            has_regression,
            max_depth,
            max_expansions,
            max_visit_count,
        )
    })
    .map_err(PyValueError::new_err)
}

/// Weighted grid geodesic Dijkstra with obstacle/corner penalties and GIL released.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn search_geodesic_reach(
    py: Python<'_>,
    height: usize,
    width: usize,
    start_r: usize,
    start_c: usize,
    target_r: usize,
    target_c: usize,
    target_cells: Vec<(usize, usize)>,
    obstacles: Vec<bool>,
    other_entities: Vec<bool>,
    move_acts: Vec<(i32, i32, bool)>,
    dir_blocked_vecs: Vec<(i32, i32)>,
    adj_only: bool,
    step_stride: i32,
    max_expansions: usize,
) -> PyResult<Option<Vec<usize>>> {
    Ok(py.allow_threads(move || {
        rust_geodesic_reach(
            height,
            width,
            start_r,
            start_c,
            target_r,
            target_c,
            &target_cells,
            &obstacles,
            &other_entities,
            &move_acts,
            &dir_blocked_vecs,
            adj_only,
            step_stride,
            max_expansions,
        )
    }))
}

/// Forward A* multi-step search over domain-blind symbolic transition rules with GIL released.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn search_multi_step_rules(
    py: Python<'_>,
    init_facts: Vec<FactTupleIn>,
    rules: Vec<RuleTupleIn>,
    target_facts: Vec<(usize, FactTupleIn)>,
    absent_keys: Vec<usize>,
    goal_weight: f64,
    empty_sym_id: i32,
    has_override_goals: bool,
    max_depth: usize,
    max_expansions: usize,
) -> PyResult<Option<(Vec<usize>, f64)>> {
    let init_vals: Vec<FactVal> = init_facts
        .into_iter()
        .map(|(t, iv, fv)| decode_fact_val(t, iv, fv))
        .collect();

    let rule_inputs: Vec<RuleInput> = rules
        .into_iter()
        .map(
            |(pre, eff, deltas, prefix_failed, osc_non_goal, osc_goal)| RuleInput {
                preconditions: pre
                    .into_iter()
                    .map(|(k, (t, iv, fv))| {
                        let pv = if t == 255 {
                            PrecondVal::Wildcard
                        } else {
                            PrecondVal::Exact(decode_fact_val(t, iv, fv))
                        };
                        (k, pv)
                    })
                    .collect(),
                effects: eff
                    .into_iter()
                    .map(|(k, (t, iv, fv))| (k, decode_fact_val(t, iv, fv)))
                    .collect(),
                delta_effects: deltas,
                prefix_failed,
                osc_if_non_goal: osc_non_goal,
                osc_if_goal: osc_goal,
            },
        )
        .collect();

    let goal = GoalInput {
        target_facts: target_facts
            .into_iter()
            .map(|(k, (t, iv, fv))| (k, decode_fact_val(t, iv, fv)))
            .collect(),
        absent_keys,
        weight: goal_weight,
        empty_sym_id,
    };

    Ok(py.allow_threads(move || {
        rust_multi_step_rules(
            init_vals,
            &rule_inputs,
            &goal,
            has_override_goals,
            max_depth,
            max_expansions,
        )
    }))
}

/// Stochastic Shortest-Path (SSP) Bellman risk-backup solver over empirical action kernels.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn solve_stochastic_shortest_path(
    py: Python<'_>,
    height: usize,
    width: usize,
    start_r: usize,
    start_c: usize,
    target_cells: Vec<(usize, usize)>,
    obstacles: Vec<bool>,
    lethal_costs: Vec<f64>,
    action_kernels: Vec<Vec<(i32, i32, f64)>>,
    first_blocked: Vec<bool>,
    adj_only: bool,
    step_stride: i32,
    max_iters: usize,
    max_plan_len: usize,
) -> PyResult<Option<Vec<usize>>> {
    Ok(py.allow_threads(move || {
        rust_stochastic_shortest_path(
            height,
            width,
            start_r,
            start_c,
            &target_cells,
            &obstacles,
            &lethal_costs,
            &action_kernels,
            &first_blocked,
            adj_only,
            step_stride,
            max_iters,
            max_plan_len,
        )
    }))
}

/// Weighted topological cut-set discovery over a 2D lattice with GIL released.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn analyze_weighted_cut_set(
    py: Python<'_>,
    height: usize,
    width: usize,
    start_r: usize,
    start_c: usize,
    goal_r: usize,
    goal_c: usize,
    blocked: Vec<bool>,
    node_capacities: Vec<f64>,
    deltas: Vec<(i32, i32)>,
    goal_tolerance: f64,
) -> PyResult<WeightedCutSetOutput> {
    py.allow_threads(move || {
        rust_weighted_cut_set(
            height,
            width,
            start_r,
            start_c,
            goal_r,
            goal_c,
            &blocked,
            &node_capacities,
            &deltas,
            goal_tolerance,
        )
    })
    .map_err(PyValueError::new_err)
}

/// Weighted s-t min-cut / max-flow solver via Dinic's algorithm with GIL released.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn compute_weighted_min_cut(
    py: Python<'_>,
    height: usize,
    width: usize,
    start_r: usize,
    start_c: usize,
    goal_r: usize,
    goal_c: usize,
    traversable: Vec<bool>,
    blocked: Vec<bool>,
    node_capacities: Vec<f64>,
) -> PyResult<WeightedMinCutOutput> {
    py.allow_threads(move || {
        rust_weighted_min_cut(
            height,
            width,
            start_r,
            start_c,
            goal_r,
            goal_c,
            &traversable,
            &blocked,
            &node_capacities,
        )
    })
    .map_err(PyValueError::new_err)
}

/// Persistent homology invariants, articulation bottlenecks, and dead-end cavities with GIL released.
#[pyfunction]
fn compute_betti_invariants(
    py: Python<'_>,
    height: usize,
    width: usize,
    traversable: Vec<bool>,
) -> PyResult<BettiInvariantsOutput> {
    py.allow_threads(move || rust_betti_invariants(height, width, &traversable))
        .map_err(PyValueError::new_err)
}

/// Bounded A* counterfactual search over discrete variable transition rules with GIL released.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn search_counterfactual_vars(
    py: Python<'_>,
    start_vals: Vec<i32>,
    goal_vals: Vec<i32>,
    ops: Vec<OpTransitions>,
    blocked_first_ops: Vec<usize>,
    palette: Vec<i32>,
    max_depth: usize,
    max_expansions: usize,
) -> PyResult<Option<Vec<usize>>> {
    py.allow_threads(move || {
        rust_search_counterfactual_vars(
            &start_vals,
            &goal_vals,
            &ops,
            &blocked_first_ops,
            &palette,
            max_depth,
            max_expansions,
        )
    })
    .map_err(PyValueError::new_err)
}

type RawEntityActionTuple = (
    Vec<(i32, i32, i32)>,
    Option<(i32, i32)>,
    Vec<(i32, i32)>,
    Vec<i32>,
);

/// Bounded multi-step search over factored active entity-set dynamics with GIL released.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn search_entity_set_dynamics(
    py: Python<'_>,
    start_entities: Vec<EntityTriplet>,
    height: i32,
    width: i32,
    barriers: Vec<(i32, i32)>,
    actions: Vec<RawEntityActionTuple>,
    blocked_first_actions: Vec<usize>,
    visited_projections: Vec<Vec<EntityTriplet>>,
    goal_targets: Vec<(i32, i32)>,
    max_depth: usize,
    max_expansions: usize,
) -> PyResult<Option<Vec<usize>>> {
    let models: Vec<EntityActionModel> = actions
        .into_iter()
        .map(
            |(feat_deltas, global_delta, inplace_flips, active_feats)| EntityActionModel {
                feat_deltas,
                global_delta,
                inplace_flips,
                active_feats,
            },
        )
        .collect();
    py.allow_threads(move || {
        rust_search_entity_set_dynamics(
            &start_entities,
            height,
            width,
            &barriers,
            &models,
            &blocked_first_actions,
            &visited_projections,
            &goal_targets,
            max_depth,
            max_expansions,
        )
    })
    .map_err(PyValueError::new_err)
}

#[pymodule]
fn hbllm_simulation_engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<NativeCognitiveRuntime>()?;
    m.add_class::<NativeAdversarialSearcher>()?;
    m.add_class::<NativeTransitionGraph>()?;
    m.add_function(wrap_pyfunction!(evaluate_support_stability, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate_parallel_rollouts, m)?)?;
    m.add_function(wrap_pyfunction!(search_turn_based_grid, m)?)?;
    m.add_function(wrap_pyfunction!(search_frontier_bfs, m)?)?;
    m.add_function(wrap_pyfunction!(search_goal_descent_bfs, m)?)?;
    m.add_function(wrap_pyfunction!(search_geodesic_reach, m)?)?;
    m.add_function(wrap_pyfunction!(search_multi_step_rules, m)?)?;
    m.add_function(wrap_pyfunction!(solve_stochastic_shortest_path, m)?)?;
    m.add_function(wrap_pyfunction!(analyze_weighted_cut_set, m)?)?;
    m.add_function(wrap_pyfunction!(compute_weighted_min_cut, m)?)?;
    m.add_function(wrap_pyfunction!(compute_betti_invariants, m)?)?;
    m.add_function(wrap_pyfunction!(search_counterfactual_vars, m)?)?;
    m.add_function(wrap_pyfunction!(search_entity_set_dynamics, m)?)?;
    Ok(())
}
