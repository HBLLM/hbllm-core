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
