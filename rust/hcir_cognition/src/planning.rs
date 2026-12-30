//! Pure-Rust DAG plan validator & deterministic topological execution ordering.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use serde::{Deserialize, Serialize};

/// A single step inside a symbolic plan DAG.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct PlanStep {
    pub id: String,
    pub capability: String,
    #[serde(default)]
    pub depends_on: Vec<String>,
    #[serde(default)]
    pub preconditions: Vec<String>,
    #[serde(default)]
    pub cost: u64,
}

/// Errors emitted during DAG plan validation.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum PlanError {
    DuplicateStep(String),
    MissingDependency { step: String, dep: String },
    UnmetPrecondition { step: String, precondition: String },
    CycleDetected,
    BudgetExceeded { total: u64, limit: u64 },
}

/// Validate a plan DAG and return its deterministic topological execution order.
pub fn validate_and_order_plan(
    steps: &[PlanStep],
    satisfied_facts: &BTreeSet<String>,
    budget_limit: u64,
) -> Result<(Vec<String>, u64), PlanError> {
    let mut by_id: BTreeMap<&str, &PlanStep> = BTreeMap::new();
    let mut total_cost = 0u64;
    for s in steps {
        if by_id.insert(s.id.as_str(), s).is_some() {
            return Err(PlanError::DuplicateStep(s.id.clone()));
        }
        total_cost = total_cost.saturating_add(s.cost);
    }
    if total_cost > budget_limit {
        return Err(PlanError::BudgetExceeded {
            total: total_cost,
            limit: budget_limit,
        });
    }

    let mut in_degree: BTreeMap<&str, usize> = BTreeMap::new();
    let mut dependents: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for s in steps {
        for pre in &s.preconditions {
            if !satisfied_facts.contains(pre) {
                return Err(PlanError::UnmetPrecondition {
                    step: s.id.clone(),
                    precondition: pre.clone(),
                });
            }
        }
        in_degree.entry(s.id.as_str()).or_insert(0);
        for dep in &s.depends_on {
            if !by_id.contains_key(dep.as_str()) {
                return Err(PlanError::MissingDependency {
                    step: s.id.clone(),
                    dep: dep.clone(),
                });
            }
            *in_degree.entry(s.id.as_str()).or_insert(0) += 1;
            dependents
                .entry(dep.as_str())
                .or_default()
                .push(s.id.as_str());
        }
    }

    // Kahn's algorithm with deterministic lexicographical tie-breaking.
    let mut ready: BTreeSet<&str> = in_degree
        .iter()
        .filter(|(_, &deg)| deg == 0)
        .map(|(&id, _)| id)
        .collect();
    let mut queue = VecDeque::new();
    for id in ready.iter().copied() {
        queue.push_back(id);
    }
    ready.clear();

    let mut order = Vec::with_capacity(steps.len());
    while let Some(cur) = queue.pop_front() {
        order.push(cur.to_string());
        if let Some(children) = dependents.get(cur) {
            for &child in children {
                let deg = in_degree.get_mut(child).expect("child exists");
                *deg -= 1;
                if *deg == 0 {
                    ready.insert(child);
                }
            }
        }
        for id in std::mem::take(&mut ready) {
            queue.push_back(id);
        }
    }

    if order.len() != steps.len() {
        return Err(PlanError::CycleDetected);
    }
    Ok((order, total_cost))
}

/// Goal decomposition template into ordered subgoals (domain-agnostic).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SubgoalSpec {
    pub subgoal_id: String,
    pub required_effects: Vec<String>,
    pub depends_on: Vec<String>,
}

/// Stateless subgoal decomposer preserving explicit dependency edges.
#[derive(Default)]
pub struct SubgoalDecomposer;

impl SubgoalDecomposer {
    pub fn new() -> Self {
        Self
    }

    pub fn decompose(&self, subgoals: &[SubgoalSpec]) -> Result<Vec<SubgoalSpec>, PlanError> {
        let steps: Vec<PlanStep> = subgoals
            .iter()
            .map(|sg| PlanStep {
                id: sg.subgoal_id.clone(),
                capability: "subgoal".to_string(),
                depends_on: sg.depends_on.clone(),
                preconditions: Vec::new(),
                cost: 1,
            })
            .collect();
        let (order, _) = validate_and_order_plan(&steps, &BTreeSet::new(), u64::MAX)?;
        let by_id: BTreeMap<&str, &SubgoalSpec> = subgoals
            .iter()
            .map(|s| (s.subgoal_id.as_str(), s))
            .collect();
        Ok(order
            .into_iter()
            .filter_map(|id| by_id.get(id.as_str()).map(|s| (*s).clone()))
            .collect())
    }
}

/// Interruption policy controlling what happens when a plan is pre-empted mid-run.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InterruptionPolicy {
    AbortImmediately,
    FinishCurrentStepThenPause,
    RollbackBranch,
}

/// Candidate alternative plan ranked deterministically in simulation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AlternativePlan {
    pub plan_id: String,
    pub steps: Vec<PlanStep>,
    pub expected_reward: f64,
    pub risk: f64,
    pub interruption_policy: InterruptionPolicy,
}

/// Evaluation score returned by [`CounterfactualPlanEvaluator`] (strictly isolated).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EvaluatedPlan {
    pub plan_id: String,
    pub order: Vec<String>,
    pub total_cost: u64,
    pub score: f64,
    pub branch_isolated: bool,
}

/// Evaluates candidate plans strictly inside isolated counterfactual simulation
/// (never emits live side effects).
#[derive(Default)]
pub struct CounterfactualPlanEvaluator;

impl CounterfactualPlanEvaluator {
    pub fn new() -> Self {
        Self
    }

    pub fn select_best(
        &self,
        alternatives: &[AlternativePlan],
        satisfied_facts: &BTreeSet<String>,
        budget_limit: u64,
    ) -> Result<EvaluatedPlan, PlanError> {
        let mut best: Option<EvaluatedPlan> = None;
        let mut last_err: Option<PlanError> = None;
        for alt in alternatives {
            if !alt.expected_reward.is_finite() || !alt.risk.is_finite() {
                continue;
            }
            match validate_and_order_plan(&alt.steps, satisfied_facts, budget_limit) {
                Ok((order, total_cost)) => {
                    let score = alt.expected_reward - alt.risk - (total_cost as f64 * 0.01);
                    let cand = EvaluatedPlan {
                        plan_id: alt.plan_id.clone(),
                        order,
                        total_cost,
                        score,
                        branch_isolated: true,
                    };
                    let replace = match &best {
                        None => true,
                        Some(b) => {
                            cand.score > b.score
                                || ((cand.score - b.score).abs() < 1e-12
                                    && cand.plan_id < b.plan_id)
                        }
                    };
                    if replace {
                        best = Some(cand);
                    }
                }
                Err(e) => last_err = Some(e),
            }
        }
        best.ok_or_else(|| {
            last_err.unwrap_or(PlanError::BudgetExceeded {
                total: 0,
                limit: budget_limit,
            })
        })
    }
}

/// Compiled executable plan artifact verifying DAG, preconditions, budget, and contract digest.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct CompiledPlan {
    pub execution_order: Vec<String>,
    pub total_cost: u64,
    pub interruption_policy: InterruptionPolicy,
    pub contract_digest: String,
}

/// Output compiler validating a plan DAG into a deterministic execution contract.
#[derive(Default)]
pub struct OutputCompiler;

impl OutputCompiler {
    pub fn new() -> Self {
        Self
    }

    pub fn compile(
        &self,
        steps: &[PlanStep],
        satisfied_facts: &BTreeSet<String>,
        budget_limit: u64,
        interruption_policy: InterruptionPolicy,
    ) -> Result<CompiledPlan, PlanError> {
        let (execution_order, total_cost) =
            validate_and_order_plan(steps, satisfied_facts, budget_limit)?;
        let raw = serde_json::to_vec(&serde_json::json!({
            "order": execution_order,
            "cost": total_cost,
            "policy": interruption_policy,
        }))
        .unwrap_or_default();
        Ok(CompiledPlan {
            execution_order,
            total_cost,
            interruption_policy,
            contract_digest: blake3::hash(&raw).to_hex().to_string(),
        })
    }
}

// ── Pure-Rust STRIPS Planning (Add + Delete Effects) & SSP Bellman Solver ────

pub const MAX_STRIPS_OPS: usize = 256;
pub const MAX_STRIPS_EXPANDED: usize = 512;
pub const MAX_STRIPS_FRONTIER: usize = 2048;
pub const MAX_STRIPS_DEPTH: usize = 32;

/// STRIPS operator supporting explicit add and delete effects (delete-before-add semantics).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct StripsOperator {
    pub id: String,
    pub capability: String,
    #[serde(default)]
    pub preconditions: BTreeSet<String>,
    #[serde(default)]
    pub add_effects: BTreeSet<String>,
    #[serde(default)]
    pub delete_effects: BTreeSet<String>,
    #[serde(default = "default_op_cost")]
    pub cost: u64,
}

fn default_op_cost() -> u64 {
    1
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct StripsPlanResult {
    pub order: Vec<String>,
    pub steps: Vec<StripsStepSummary>,
    pub total_cost: u64,
    pub expanded_states: usize,
    pub final_facts: BTreeSet<String>,
    pub simulated_verified: bool,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct StripsStepSummary {
    pub id: String,
    pub capability: String,
    pub cost: u64,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum StripsPlanError {
    InvalidInput(String),
    CostOverflow(String),
    BudgetExceeded { limit: u64 },
    SearchLimitExceeded { expanded_states: usize },
    NoFeasiblePlan { expanded_states: usize },
    SimulationMismatch(String),
}

/// Apply one STRIPS transition deterministically using standard delete-before-add semantics.
pub fn apply_strips_operator(state: &BTreeSet<String>, op: &StripsOperator) -> BTreeSet<String> {
    let mut next = state.clone();
    for d in &op.delete_effects {
        next.remove(d);
    }
    for a in &op.add_effects {
        next.insert(a.clone());
    }
    next
}

/// Deterministic minimum-cost STRIPS planner with full add/delete effects, checked `u64`
/// arithmetic, explicit search-limit vs unreachable distinction, and independent forward
/// simulation before returning any plan.
pub fn solve_strips_plan(
    initial_facts: &BTreeSet<String>,
    goal_facts: &BTreeSet<String>,
    operators: &[StripsOperator],
    budget_limit: u64,
) -> Result<StripsPlanResult, StripsPlanError> {
    if goal_facts.is_empty() {
        return Err(StripsPlanError::InvalidInput(
            "goal_facts cannot be empty".into(),
        ));
    }
    if operators.len() > MAX_STRIPS_OPS {
        return Err(StripsPlanError::InvalidInput(format!(
            "operators count {} exceeds limit {MAX_STRIPS_OPS}",
            operators.len()
        )));
    }
    let mut seen_ids = BTreeSet::new();
    for (idx, op) in operators.iter().enumerate() {
        if op.id.trim().is_empty() || op.capability.trim().is_empty() {
            return Err(StripsPlanError::InvalidInput(format!(
                "operators[{idx}] requires non-empty id and capability"
            )));
        }
        if !seen_ids.insert(op.id.as_str()) {
            return Err(StripsPlanError::InvalidInput(format!(
                "duplicate operator id {:?}",
                op.id
            )));
        }
    }

    #[derive(Eq, PartialEq)]
    struct Node {
        cost: u64,
        path_ids: Vec<String>,
        path_idx: Vec<usize>,
        facts: BTreeSet<String>,
    }
    impl Ord for Node {
        fn cmp(&self, other: &Self) -> std::cmp::Ordering {
            other
                .cost
                .cmp(&self.cost)
                .then_with(|| other.path_ids.cmp(&self.path_ids))
        }
    }
    impl PartialOrd for Node {
        fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(other))
        }
    }

    let mut frontier = std::collections::BinaryHeap::new();
    let mut visited: BTreeSet<BTreeSet<String>> = BTreeSet::new();
    let mut saw_over_budget = false;
    let mut hit_search_limit = false;
    let mut expanded = 0usize;
    frontier.push(Node {
        cost: 0,
        path_ids: Vec::new(),
        path_idx: Vec::new(),
        facts: initial_facts.clone(),
    });

    while let Some(cur) = frontier.pop() {
        if goal_facts.is_subset(&cur.facts) {
            // Independent forward simulation from initial_facts using delete-before-add.
            let mut sim_facts = initial_facts.clone();
            let mut sim_cost = 0u64;
            let mut steps = Vec::with_capacity(cur.path_idx.len());
            for &oi in &cur.path_idx {
                let op = &operators[oi];
                if !op.preconditions.is_subset(&sim_facts) {
                    return Err(StripsPlanError::SimulationMismatch(format!(
                        "precondition failed for {:?}",
                        op.id
                    )));
                }
                sim_cost = sim_cost
                    .checked_add(op.cost)
                    .ok_or_else(|| StripsPlanError::CostOverflow("plan cost overflow".into()))?;
                sim_facts = apply_strips_operator(&sim_facts, op);
                steps.push(StripsStepSummary {
                    id: op.id.clone(),
                    capability: op.capability.clone(),
                    cost: op.cost,
                });
            }
            if sim_cost != cur.cost || !goal_facts.is_subset(&sim_facts) {
                return Err(StripsPlanError::SimulationMismatch(
                    "cost or goal satisfaction mismatch".into(),
                ));
            }
            return Ok(StripsPlanResult {
                order: cur.path_ids,
                steps,
                total_cost: sim_cost,
                expanded_states: expanded,
                final_facts: sim_facts,
                simulated_verified: true,
            });
        }
        if !visited.insert(cur.facts.clone()) {
            continue;
        }
        expanded += 1;
        if expanded > MAX_STRIPS_EXPANDED {
            hit_search_limit = true;
            break;
        }
        if cur.path_idx.len() >= MAX_STRIPS_DEPTH {
            hit_search_limit = true;
            continue;
        }
        for (oi, op) in operators.iter().enumerate() {
            if !op.preconditions.is_subset(&cur.facts) {
                continue;
            }
            let next_facts = apply_strips_operator(&cur.facts, op);
            if next_facts == cur.facts {
                continue;
            }
            let next_cost = cur.cost.checked_add(op.cost).ok_or_else(|| {
                StripsPlanError::CostOverflow(format!(
                    "plan cost overflow adding operator {:?}",
                    op.id
                ))
            })?;
            if next_cost > budget_limit {
                saw_over_budget = true;
                continue;
            }
            if frontier.len() >= MAX_STRIPS_FRONTIER {
                hit_search_limit = true;
                break;
            }
            let mut next_ids = cur.path_ids.clone();
            next_ids.push(op.id.clone());
            let mut next_idx = cur.path_idx.clone();
            next_idx.push(oi);
            frontier.push(Node {
                cost: next_cost,
                path_ids: next_ids,
                path_idx: next_idx,
                facts: next_facts,
            });
        }
        if hit_search_limit {
            break;
        }
    }

    if hit_search_limit {
        Err(StripsPlanError::SearchLimitExceeded {
            expanded_states: expanded,
        })
    } else if saw_over_budget {
        Err(StripsPlanError::BudgetExceeded {
            limit: budget_limit,
        })
    } else {
        Err(StripsPlanError::NoFeasiblePlan {
            expanded_states: expanded,
        })
    }
}

/// Beta-Dirichlet posterior over transition safety vs lethal outcome.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DirichletRiskPosterior {
    pub alpha_safe: f64,
    pub alpha_lethal: f64,
}

impl DirichletRiskPosterior {
    pub fn new(alpha_safe: f64, alpha_lethal: f64) -> Result<Self, String> {
        if !alpha_safe.is_finite()
            || !alpha_lethal.is_finite()
            || alpha_safe <= 0.0
            || alpha_lethal <= 0.0
        {
            return Err("Dirichlet alphas must be finite and strictly positive".into());
        }
        Ok(Self {
            alpha_safe,
            alpha_lethal,
        })
    }

    pub fn observe_outcome(&mut self, lethal: bool, weight: f64) -> Result<(), String> {
        if !weight.is_finite() || weight < 0.0 {
            return Err("observation weight must be finite and non-negative".into());
        }
        if lethal {
            self.alpha_lethal += weight;
        } else {
            self.alpha_safe += weight;
        }
        Ok(())
    }

    pub fn posterior_lethal_prob(&self) -> f64 {
        self.alpha_lethal / (self.alpha_safe + self.alpha_lethal)
    }

    pub fn risk_cost(&self, severity: f64) -> Result<f64, String> {
        if !severity.is_finite() || severity < 0.0 {
            return Err("severity must be finite and non-negative".into());
        }
        Ok(self.posterior_lethal_prob() * severity)
    }
}

/// Input specification for pure-Rust Stochastic Shortest-Path (SSP) Bellman grid planning.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SspGridRequest {
    pub height: usize,
    pub width: usize,
    pub start: (usize, usize),
    pub target_cells: Vec<(usize, usize)>,
    pub obstacles: Vec<bool>,
    pub lethal_costs: Vec<f64>,
    /// Per-action empirical displacement kernels `(dr, dc, prob)` summing to ~1.0.
    pub action_kernels: Vec<Vec<(i32, i32, f64)>>,
    pub first_blocked: Vec<bool>,
    #[serde(default)]
    pub adj_only: bool,
    #[serde(default = "default_step_stride")]
    pub step_stride: i32,
    #[serde(default = "default_ssp_iters")]
    pub max_iters: usize,
    #[serde(default = "default_ssp_plan_len")]
    pub max_plan_len: usize,
}

fn default_step_stride() -> i32 {
    1
}
fn default_ssp_iters() -> usize {
    120
}
fn default_ssp_plan_len() -> usize {
    64
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SspPlanResult {
    pub action_indices: Vec<usize>,
    pub step_count: usize,
    pub solver: &'static str,
}

/// Solve a Stochastic Shortest-Path problem via `hbllm_simulation_engine::graph_search::run_stochastic_shortest_path`.
pub fn solve_ssp_grid(req: &SspGridRequest) -> Result<SspPlanResult, String> {
    let n_sq = req
        .height
        .checked_mul(req.width)
        .ok_or_else(|| "grid dimensions overflow".to_string())?;
    if req.height == 0 || req.width == 0 {
        return Err("grid height and width must be positive".into());
    }
    if req.start.0 >= req.height || req.start.1 >= req.width {
        return Err("start cell out of bounds".into());
    }
    if req.obstacles.len() != n_sq || req.lethal_costs.len() != n_sq {
        return Err("obstacles and lethal_costs length must equal height * width".into());
    }
    if req.lethal_costs.iter().any(|c| !c.is_finite() || *c < 0.0) {
        return Err("lethal_costs must be finite and non-negative".into());
    }
    if req.action_kernels.is_empty() || req.first_blocked.len() != req.action_kernels.len() {
        return Err("action_kernels must be non-empty and match first_blocked length".into());
    }
    if req.max_iters == 0 || req.max_plan_len == 0 || req.step_stride <= 0 {
        return Err("max_iters, max_plan_len, and step_stride must be positive".into());
    }
    for (ai, kernel) in req.action_kernels.iter().enumerate() {
        if kernel.is_empty() {
            continue;
        }
        let mut p_sum = 0.0_f64;
        for &(_, _, prob) in kernel {
            if !prob.is_finite() || prob < 0.0 {
                return Err(format!("action_kernels[{ai}] has invalid probability"));
            }
            p_sum += prob;
        }
        if (p_sum - 1.0).abs() > 1e-3 {
            return Err(format!(
                "action_kernels[{ai}] probabilities must sum to 1.0 (got {p_sum:.6})"
            ));
        }
    }
    let Some(actions) = hbllm_simulation_engine::graph_search::run_stochastic_shortest_path(
        req.height,
        req.width,
        req.start.0,
        req.start.1,
        &req.target_cells,
        &req.obstacles,
        &req.lethal_costs,
        &req.action_kernels,
        &req.first_blocked,
        req.adj_only,
        req.step_stride,
        req.max_iters,
        req.max_plan_len,
    ) else {
        return Err("no_feasible_ssp_plan".into());
    };
    let step_count = actions.len();
    Ok(SspPlanResult {
        action_indices: actions,
        step_count,
        solver: "rust_ssp_bellman_v1",
    })
}
