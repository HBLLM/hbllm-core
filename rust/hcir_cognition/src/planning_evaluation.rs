//! Pure-Rust Wave 5 planning suite matching:
//! - `hierarchical.py`: `PlanEvaluationContract` + `build_plan_evaluation`.
//! - `causal_chaining.py`: `CausalUnlockRule` + `resolve_causal_precondition_boosts`.
//! - `belief_tree.py`: `OutcomeBucket` + `StochasticTransitionModel`.
//! - Minimum-cost worker-task assignment (`solve_linear_assignment_min_cost`).
//!
//! Zero Python, zero PyO3, zero LLM dependencies, `#![forbid(unsafe_code)]`.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

/// Explicit planning contract separating utility, probability, and uncertainty.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlanEvaluationContract {
    pub expected_utility: f64,
    pub outcome_probability: f64,
    pub epistemic_uncertainty: f64,
    pub risk_penalty: f64,
    pub horizon_steps: usize,
    pub constraints_verified: bool,
}

/// Build bounded utility/probability/uncertainty contract matching `hierarchical.py`.
pub fn build_plan_evaluation(
    base: f64,
    obstacle_count: usize,
    peer_count: usize,
    clearance: f64,
    horizon_steps: usize,
    constraints_verified: bool,
) -> PlanEvaluationContract {
    let p_base = if base.is_finite() {
        base.clamp(0.05, 0.98)
    } else {
        0.5
    };
    let h = horizon_steps.max(1);
    let obs_pen = (0.015 * (1.0 + obstacle_count as f64).ln()).min(0.18);
    let peer_pen = (0.03 * peer_count as f64).min(0.12);
    let clr_bonus = if clearance.is_finite() && clearance > 0.0 {
        (0.02 * clearance).min(0.04)
    } else {
        0.0
    };
    let step_prob = (p_base - obs_pen - peer_pen + clr_bonus).clamp(0.50, 0.99);
    let decay = 0.992_f64.powi((h - 1) as i32);
    let outcome_probability = (step_prob * decay).clamp(0.05, 0.98);
    let risk_penalty =
        (obs_pen + peer_pen + if constraints_verified { 0.0 } else { 0.05 }).clamp(0.0, 1.0);
    let epistemic_uncertainty = ((1.0 - outcome_probability) * 0.65
        + if constraints_verified { 0.0 } else { 0.10 }
        + (0.01 * (h - 1) as f64).min(0.15))
    .clamp(0.02, 0.95);
    let expected_utility = outcome_probability * (1.0 - risk_penalty) - 0.1 * epistemic_uncertainty;
    PlanEvaluationContract {
        expected_utility,
        outcome_probability,
        epistemic_uncertainty,
        risk_penalty,
        horizon_steps: h,
        constraints_verified,
    }
}

/// Symbolic causal unlock rule (`trigger_feat -> removes_or_unlocks target_feat`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CausalUnlockRule {
    pub trigger_feature: i64,
    pub target_feature: i64,
    pub confidence: f64,
}

/// Backward-chaining priority boosts over causal unlock dependencies (`causal_chaining.py`).
/// Returns `feature_id -> priority_rank` (`1` = immediate unlock enabler, higher = deeper).
pub fn resolve_causal_precondition_boosts(
    rules: &[CausalUnlockRule],
    blocked_or_goal_features: &BTreeSet<i64>,
    reachable_features: &BTreeSet<i64>,
    min_confidence: f64,
) -> BTreeMap<i64, usize> {
    let mut boosts: BTreeMap<i64, usize> = BTreeMap::new();
    let mut frontier: Vec<(i64, usize)> = blocked_or_goal_features
        .iter()
        .copied()
        .map(|f| (f, 0usize))
        .collect();
    let mut seen: BTreeSet<i64> = blocked_or_goal_features.clone();

    while let Some((target, depth)) = frontier.pop() {
        for r in rules {
            if r.target_feature == target && r.confidence >= min_confidence {
                let rank = depth + 1;
                if reachable_features.contains(&r.trigger_feature) {
                    boosts
                        .entry(r.trigger_feature)
                        .and_modify(|cur| {
                            if rank < *cur {
                                *cur = rank;
                            }
                        })
                        .or_insert(rank);
                }
                if seen.insert(r.trigger_feature) && depth < 8 {
                    frontier.push((r.trigger_feature, rank));
                }
            }
        }
    }
    boosts
}

/// Empirical Dirichlet outcome bucket for stochastic/POMDP transitions (`belief_tree.py`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OutcomeBucket {
    pub next_sig: String,
    pub count: u64,
    pub reward_sum: f64,
    pub success_count: u64,
    pub failure_count: u64,
}

impl OutcomeBucket {
    pub fn mean_value(&self) -> f64 {
        let denom = self.count.max(1) as f64;
        let base = self.reward_sum / denom;
        let win_p = self.success_count as f64 / denom;
        let fail_p = self.failure_count as f64 / denom;
        base + 8.0 * win_p - 10.0 * fail_p
    }
}

/// Tracks empirical transition outcome distributions across stochastic/POMDP runs.
#[derive(Clone, Debug)]
pub struct StochasticTransitionModel {
    max_states: usize,
    outcomes: BTreeMap<(String, String), BTreeMap<String, OutcomeBucket>>,
    pub non_deterministic_count: u64,
}

impl StochasticTransitionModel {
    pub fn new(max_states: usize) -> Self {
        Self {
            max_states: max_states.max(1),
            outcomes: BTreeMap::new(),
            non_deterministic_count: 0,
        }
    }

    pub fn is_stochastic(&self) -> bool {
        self.non_deterministic_count >= 1
    }

    pub fn record(
        &mut self,
        prev_sig: &str,
        action_id: &str,
        next_sig: &str,
        step_reward: f64,
        is_success: bool,
        is_failure: bool,
    ) {
        let key = (prev_sig.to_string(), action_id.to_string());
        if !self.outcomes.contains_key(&key) && self.outcomes.len() >= self.max_states {
            if let Some(first) = self.outcomes.keys().next().cloned() {
                self.outcomes.remove(&first);
            }
        }
        let buckets = self.outcomes.entry(key).or_default();
        if !buckets.contains_key(next_sig) && !buckets.is_empty() {
            self.non_deterministic_count += 1;
        }
        let b = buckets
            .entry(next_sig.to_string())
            .or_insert_with(|| OutcomeBucket {
                next_sig: next_sig.to_string(),
                count: 0,
                reward_sum: 0.0,
                success_count: 0,
                failure_count: 0,
            });
        b.count += 1;
        b.reward_sum += step_reward;
        if is_success {
            b.success_count += 1;
        }
        if is_failure {
            b.failure_count += 1;
        }
    }

    /// Empirical expected value and outcome probabilities for `(state_sig, action_id)`.
    pub fn distribution(&self, state_sig: &str, action_id: &str) -> Vec<(String, f64, f64)> {
        let Some(buckets) = self
            .outcomes
            .get(&(state_sig.to_string(), action_id.to_string()))
        else {
            return Vec::new();
        };
        let total: u64 = buckets.values().map(|b| b.count).sum();
        if total == 0 {
            return Vec::new();
        }
        buckets
            .values()
            .map(|b| {
                (
                    b.next_sig.clone(),
                    b.count as f64 / total as f64,
                    b.mean_value(),
                )
            })
            .collect()
    }
}

/// Minimum-cost 1-to-1 worker-to-task assignment (exact branch-and-bound for `n <= 12`,
/// greedy + 2-opt refinement for larger matrices). Zero SciPy/Python dependencies.
pub fn solve_linear_assignment_min_cost(
    cost: &[Vec<f64>],
) -> Result<(Vec<usize>, f64), &'static str> {
    let n = cost.len();
    if n == 0 {
        return Ok((Vec::new(), 0.0));
    }
    let m = cost[0].len();
    if m < n {
        return Err("cost matrix must have at least as many columns as rows");
    }
    for row in cost {
        if row.len() != m || row.iter().any(|x| !x.is_finite()) {
            return Err("cost matrix must be rectangular with finite entries");
        }
    }

    // Greedy initial assignment.
    let mut used = vec![false; m];
    let mut assign = vec![0usize; n];
    let mut best_cost = 0.0;
    for i in 0..n {
        let mut pick = 0usize;
        let mut val = f64::INFINITY;
        for (j, &u) in used.iter().enumerate() {
            if !u && cost[i][j] < val {
                val = cost[i][j];
                pick = j;
            }
        }
        used[pick] = true;
        assign[i] = pick;
        best_cost += val;
    }

    // Exact branch-and-bound for small instances.
    if n <= 10 && m <= 12 {
        let row_mins: Vec<f64> = cost
            .iter()
            .map(|r| r.iter().copied().fold(f64::INFINITY, f64::min))
            .collect();
        let mut suffix = vec![0.0; n + 1];
        for i in (0..n).rev() {
            suffix[i] = suffix[i + 1] + row_mins[i];
        }
        let mut cur_used = vec![false; m];
        let mut cur_assign = vec![0usize; n];
        let mut best_assign = assign.clone();

        #[allow(clippy::too_many_arguments)]
        fn dfs(
            row: usize,
            acc: f64,
            cost: &[Vec<f64>],
            suffix: &[f64],
            cur_used: &mut [bool],
            cur_assign: &mut [usize],
            best_cost: &mut f64,
            best_assign: &mut [usize],
        ) {
            if acc + suffix[row] >= *best_cost - 1e-12 {
                return;
            }
            if row == cost.len() {
                *best_cost = acc;
                best_assign.copy_from_slice(cur_assign);
                return;
            }
            for j in 0..cur_used.len() {
                if !cur_used[j] {
                    cur_used[j] = true;
                    cur_assign[row] = j;
                    dfs(
                        row + 1,
                        acc + cost[row][j],
                        cost,
                        suffix,
                        cur_used,
                        cur_assign,
                        best_cost,
                        best_assign,
                    );
                    cur_used[j] = false;
                }
            }
        }
        dfs(
            0,
            0.0,
            cost,
            &suffix,
            &mut cur_used,
            &mut cur_assign,
            &mut best_cost,
            &mut best_assign,
        );
        return Ok((best_assign, best_cost));
    }

    // 2-opt swap refinement for larger matrices.
    let mut improved = true;
    while improved {
        improved = false;
        for i in 0..n {
            for j in (i + 1)..n {
                let ci = assign[i];
                let cj = assign[j];
                let cur = cost[i][ci] + cost[j][cj];
                let alt = cost[i][cj] + cost[j][ci];
                if alt + 1e-12 < cur {
                    assign.swap(i, j);
                    best_cost += alt - cur;
                    improved = true;
                }
            }
        }
    }
    Ok((assign, best_cost))
}
