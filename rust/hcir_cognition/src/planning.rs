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
