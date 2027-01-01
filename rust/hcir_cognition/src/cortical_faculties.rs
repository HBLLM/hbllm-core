//! Pure-Rust domain-agnostic cortical faculty ALUs named in `AGENTS.md` §2:
//! - `BodySchema`: empirical self-entity action->delta posterior & walkable/blocked beliefs.
//! - `AccConflictMonitor`: Anterior Cingulate Cortex prediction-error EMA & conflict escalation.
//! - `HazardTracker`: empirical lethal/damaging transition posterior & spatial risk map with decay.
//! - `BudgetGovernor` / `PredictionBudget`: step/compute/token pacing with emergency reserve.
//! - `RemoteCausalTracker`: distal switch-effect admission enforcing `AGENTS.md` Pattern D.
//!
//! Zero Python, zero PyO3, zero LLM dependencies, `#![forbid(unsafe_code)]`.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

/// Empirical self-entity kinematics tracker learned solely from observed action transitions.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BodySchema {
    action_deltas: BTreeMap<String, BTreeMap<(i32, i32), u64>>,
    walkable_features: BTreeSet<String>,
    blocked_features: BTreeSet<String>,
    avatar_features: BTreeSet<String>,
}

impl BodySchema {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record_avatar_feature(&mut self, feature: impl Into<String>) {
        self.avatar_features.insert(feature.into());
    }

    pub fn is_avatar_feature(&self, feature: &str) -> bool {
        self.avatar_features.contains(feature)
    }

    pub fn observe_step(&mut self, action: &str, delta: (i32, i32), dest_feature: &str) {
        *self
            .action_deltas
            .entry(action.to_string())
            .or_default()
            .entry(delta)
            .or_insert(0) += 1;
        if delta != (0, 0) {
            self.walkable_features.insert(dest_feature.to_string());
            self.blocked_features.remove(dest_feature);
        } else if !self.walkable_features.contains(dest_feature) {
            self.blocked_features.insert(dest_feature.to_string());
        }
    }

    /// Most likely observed `(dr, dc)` displacement and empirical probability.
    pub fn dominant_delta(&self, action: &str) -> Option<((i32, i32), f64)> {
        let hist = self.action_deltas.get(action)?;
        let total: u64 = hist.values().sum();
        if total == 0 {
            return None;
        }
        let (&best_d, &best_c) = hist.iter().max_by_key(|(_, &c)| c)?;
        Some((best_d, best_c as f64 / total as f64))
    }

    pub fn is_walkable(&self, feature: &str) -> bool {
        self.walkable_features.contains(feature)
    }

    pub fn is_blocked(&self, feature: &str) -> bool {
        self.blocked_features.contains(feature)
    }
}

/// Anterior Cingulate Cortex conflict monitor tracking prediction-error EMA and surprise spikes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AccConflictMonitor {
    ema_alpha: f64,
    spike_threshold: f64,
    ema_error: f64,
    samples: u64,
    consecutive_conflicts: u64,
}

impl AccConflictMonitor {
    pub fn new(ema_alpha: f64, spike_threshold: f64) -> Self {
        Self {
            ema_alpha: ema_alpha.clamp(0.01, 1.0),
            spike_threshold: spike_threshold.max(0.0),
            ema_error: 0.0,
            samples: 0,
            consecutive_conflicts: 0,
        }
    }

    /// Record a prediction error magnitude; returns `true` when deliberative override is warranted.
    pub fn observe_error(&mut self, error: f64) -> bool {
        if !error.is_finite() {
            return true;
        }
        let e = error.max(0.0);
        if self.samples == 0 {
            self.ema_error = e;
        } else {
            self.ema_error = self.ema_alpha * e + (1.0 - self.ema_alpha) * self.ema_error;
        }
        self.samples += 1;
        let conflict = e >= self.spike_threshold || self.ema_error >= self.spike_threshold;
        if conflict {
            self.consecutive_conflicts += 1;
        } else {
            self.consecutive_conflicts = 0;
        }
        conflict
    }

    pub fn ema_error(&self) -> f64 {
        self.ema_error
    }

    pub fn consecutive_conflicts(&self) -> u64 {
        self.consecutive_conflicts
    }

    pub fn reset(&mut self) {
        self.ema_error = 0.0;
        self.samples = 0;
        self.consecutive_conflicts = 0;
    }
}

/// Single canonical Pattern-D guard shared by `RemoteCausalTracker` and `TransitionKnowledgeBase`:
/// only verified remote mechanisms that are neither avatar features nor walkable terrain
/// may enter `actuator_features`.
pub fn is_valid_remote_mechanism(is_remote: bool, is_avatar: bool, is_walkable: bool) -> bool {
    is_remote && !is_avatar && !is_walkable
}

/// Empirical hazard tracker reusing [`crate::planning::DirichletRiskPosterior`] per feature
/// and decaying cell risks (zero duplicate Beta-Dirichlet arithmetic).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HazardTracker {
    prior_safe: f64,
    prior_lethal: f64,
    feature_counts: BTreeMap<String, crate::planning::DirichletRiskPosterior>,
    cell_risk: BTreeMap<(i32, i32), f64>,
    decay_factor: f64,
}

impl Default for HazardTracker {
    fn default() -> Self {
        Self::new(1.0, 0.25, 0.9)
    }
}

impl HazardTracker {
    pub fn new(prior_safe: f64, prior_lethal: f64, decay_factor: f64) -> Self {
        Self {
            prior_safe: prior_safe.max(1e-6),
            prior_lethal: prior_lethal.max(1e-6),
            feature_counts: BTreeMap::new(),
            cell_risk: BTreeMap::new(),
            decay_factor: decay_factor.clamp(0.0, 1.0),
        }
    }

    pub fn observe_outcome(&mut self, feature: &str, cell: (i32, i32), lethal: bool) {
        let entry = self
            .feature_counts
            .entry(feature.to_string())
            .or_insert_with(|| {
                crate::planning::DirichletRiskPosterior::new(self.prior_safe, self.prior_lethal)
                    .unwrap_or(crate::planning::DirichletRiskPosterior {
                        alpha_safe: 1.0,
                        alpha_lethal: 0.25,
                    })
            });
        let _ = entry.observe_outcome(lethal, 1.0);
        if lethal {
            let prev = self.cell_risk.get(&cell).copied().unwrap_or(0.0);
            self.cell_risk.insert(cell, (prev + 0.75).clamp(0.0, 1.0));
        }
    }

    pub fn feature_risk(&self, feature: &str) -> f64 {
        self.feature_counts
            .get(feature)
            .map(crate::planning::DirichletRiskPosterior::posterior_lethal_prob)
            .unwrap_or_else(|| self.prior_lethal / (self.prior_safe + self.prior_lethal))
    }

    pub fn cell_risk(&self, cell: (i32, i32)) -> f64 {
        self.cell_risk.get(&cell).copied().unwrap_or(0.0)
    }

    pub fn decay_step(&mut self) {
        let factor = self.decay_factor;
        self.cell_risk.retain(|_, v| {
            *v *= factor;
            *v >= 1e-3
        });
    }
}

/// Pacing governor protecting an emergency reserve across compute/step budgets.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BudgetGovernor {
    pub total_budget: u64,
    pub spent: u64,
    pub emergency_reserve: u64,
}

impl BudgetGovernor {
    pub fn new(total_budget: u64, emergency_reserve: u64) -> Self {
        Self {
            total_budget,
            spent: 0,
            emergency_reserve: emergency_reserve.min(total_budget),
        }
    }

    pub fn remaining(&self) -> u64 {
        self.total_budget.saturating_sub(self.spent)
    }

    pub fn remaining_discretionary(&self) -> u64 {
        self.remaining().saturating_sub(self.emergency_reserve)
    }

    /// Charge `cost`; rejects discretionary spends that dip into `emergency_reserve`.
    pub fn try_spend(&mut self, cost: u64, emergency: bool) -> bool {
        let avail = if emergency {
            self.remaining()
        } else {
            self.remaining_discretionary()
        };
        if cost > avail {
            return false;
        }
        self.spent = self.spent.saturating_add(cost);
        true
    }
}

/// Per-cycle speculative prediction budget limiter.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct PredictionBudget {
    pub max_rollouts: usize,
    pub used_rollouts: usize,
}

impl PredictionBudget {
    pub fn new(max_rollouts: usize) -> Self {
        Self {
            max_rollouts,
            used_rollouts: 0,
        }
    }

    pub fn consume(&mut self, n: usize) -> bool {
        if self.used_rollouts.saturating_add(n) > self.max_rollouts {
            return false;
        }
        self.used_rollouts += n;
        true
    }

    pub fn reset(&mut self) {
        self.used_rollouts = 0;
    }
}

/// Distal switch-effect tracker enforcing `AGENTS.md` Pattern D:
/// only verified remote mechanisms that are neither avatar features nor walkable terrain
/// may be admitted to `actuator_features`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RemoteCausalTracker {
    pub actuator_features: BTreeSet<String>,
    remote_links: BTreeMap<String, BTreeSet<String>>,
}

impl RemoteCausalTracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Attempt to admit a causal hypothesis into `actuator_features`.
    /// Returns `true` iff it is remote, non-avatar, and non-walkable.
    pub fn try_admit_remote_mechanism(
        &mut self,
        premise_feature: &str,
        effect_feature: &str,
        is_remote: bool,
        body_schema: &BodySchema,
    ) -> bool {
        if !is_valid_remote_mechanism(
            is_remote,
            body_schema.is_avatar_feature(premise_feature),
            body_schema.is_walkable(premise_feature),
        ) {
            return false;
        }
        self.actuator_features.insert(premise_feature.to_string());
        self.remote_links
            .entry(premise_feature.to_string())
            .or_default()
            .insert(effect_feature.to_string());
        true
    }

    pub fn effects_of(&self, premise_feature: &str) -> Option<&BTreeSet<String>> {
        self.remote_links.get(premise_feature)
    }
}
