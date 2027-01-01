//! Pure-Rust Wave 4 reasoning operator ALUs & ensemble disagreement analyzer:
//! - `NavigatorTaskMode`, `EvidenceItem`, `EvidenceBundle` (`evidence_bundle.py`).
//! - `BayesianOddsUpdater` (log-odds sequential posterior updates).
//! - `HornRule` + `DeductiveForwardChainer` (cycle-safe forward chaining).
//! - `AbductiveHypothesisCandidate` + `AbductiveRanker` (likelihood * parsimony).
//! - `DisagreementReport` + `analyze_disagreement` (`predictive_reality.py`).
//!
//! Zero Python, zero PyO3, zero LLM dependencies, `#![forbid(unsafe_code)]`.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

/// Supported large-scale reasoning strategies over out-of-core HCIR state.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NavigatorTaskMode {
    Local,
    MultiHop,
    GlobalEnumeration,
    GlobalAggregation,
    GlobalAudit,
    GraphReasoning,
}

/// Verified, provenance-preserving span slice inside an [`EvidenceBundle`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EvidenceItem {
    pub span_id: String,
    pub tenant_id: String,
    pub doc_id: String,
    pub ordinal: usize,
    pub byte_start: usize,
    pub byte_end: usize,
    pub content_hash: String,
    pub section_path: Vec<String>,
    pub text_excerpt: String,
    pub token_estimate: usize,
    pub score: f64,
}

/// Immutable, budget-bounded working-set evidence contract.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EvidenceBundle {
    pub bundle_id: String,
    pub tenant_id: String,
    pub doc_id: String,
    pub query: String,
    pub task_mode: NavigatorTaskMode,
    pub items: Vec<EvidenceItem>,
    pub total_tokens: usize,
    pub budget_max_tokens: usize,
    pub coverage_score: f64,
    pub abstained: bool,
    pub abstention_reason: String,
    pub bundle_digest: String,
}

impl EvidenceBundle {
    /// Construct a deduplicated, token-budget-bounded bundle in deterministic score order.
    #[allow(clippy::too_many_arguments)]
    pub fn build_bounded(
        bundle_id: impl Into<String>,
        tenant_id: impl Into<String>,
        doc_id: impl Into<String>,
        query: impl Into<String>,
        task_mode: NavigatorTaskMode,
        mut candidates: Vec<EvidenceItem>,
        budget_max_tokens: usize,
    ) -> Self {
        let tenant = tenant_id.into();
        let doc = doc_id.into();
        candidates.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.ordinal.cmp(&b.ordinal))
        });

        let mut seen_hashes = BTreeSet::new();
        let mut items = Vec::new();
        let mut total_tokens = 0usize;
        for it in candidates {
            if it.tenant_id != tenant {
                continue; // Strict tenant isolation.
            }
            if !seen_hashes.insert(it.content_hash.clone()) {
                continue; // Deduplicate identical spans.
            }
            if total_tokens.saturating_add(it.token_estimate) > budget_max_tokens {
                continue;
            }
            total_tokens = total_tokens.saturating_add(it.token_estimate);
            items.push(it);
        }

        let abstained = items.is_empty();
        let abstention_reason = if abstained {
            "no verified tenant-scoped evidence within token budget".to_string()
        } else {
            String::new()
        };
        let coverage_score = if abstained {
            0.0
        } else {
            items.iter().map(|i| i.score.clamp(0.0, 1.0)).sum::<f64>() / (items.len() as f64)
        };
        let joined_hashes: Vec<&str> = items.iter().map(|i| i.content_hash.as_str()).collect();
        let digest_input = format!("{tenant}|{doc}|{task_mode:?}|{}", joined_hashes.join("|"));
        let bundle_digest = blake3::hash(digest_input.as_bytes()).to_hex()[..16].to_string();

        Self {
            bundle_id: bundle_id.into(),
            tenant_id: tenant,
            doc_id: doc,
            query: query.into(),
            task_mode,
            items,
            total_tokens,
            budget_max_tokens,
            coverage_score,
            abstained,
            abstention_reason,
            bundle_digest,
        }
    }
}

/// Sequential Bayesian log-odds updater (rejects non-finite/out-of-range inputs).
#[derive(Clone, Debug, PartialEq)]
pub struct BayesianOddsUpdater;

impl BayesianOddsUpdater {
    pub fn update(
        prior: f64,
        likelihood_pos: f64,
        likelihood_neg: f64,
    ) -> Result<f64, &'static str> {
        if !prior.is_finite()
            || !likelihood_pos.is_finite()
            || !likelihood_neg.is_finite()
            || !(0.0..=1.0).contains(&prior)
            || likelihood_pos < 0.0
            || likelihood_neg < 0.0
        {
            return Err("invalid Bayesian update operand");
        }
        let num = prior * likelihood_pos;
        let den = num + (1.0 - prior) * likelihood_neg;
        if den <= 0.0 {
            return Ok(prior);
        }
        Ok((num / den).clamp(0.0, 1.0))
    }
}

/// Propositional Horn rule `body_1 & ... & body_k -> head` for cycle-safe forward chaining.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct HornRule {
    pub rule_id: String,
    pub body: Vec<String>,
    pub head: String,
}

/// Cycle-safe deductive forward chainer returning `(derived_facts, fired_rule_ids)`.
pub fn forward_chain_deduction(
    initial_facts: &BTreeSet<String>,
    rules: &[HornRule],
    max_rounds: usize,
) -> (BTreeSet<String>, Vec<String>) {
    let mut facts = initial_facts.clone();
    let mut fired = Vec::new();
    let mut fired_set = BTreeSet::new();
    for _ in 0..max_rounds {
        let mut changed = false;
        for r in rules {
            if fired_set.contains(&r.rule_id) {
                continue;
            }
            if r.body.iter().all(|b| facts.contains(b)) {
                fired_set.insert(r.rule_id.clone());
                fired.push(r.rule_id.clone());
                if facts.insert(r.head.clone()) {
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    (facts, fired)
}

/// Candidate explanation ranked by `likelihood * parsimony_penalty`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AbductiveCandidate {
    pub hypothesis_id: String,
    pub explained_observations: BTreeSet<String>,
    pub assumptions: usize,
    pub prior: f64,
}

/// Rank abductive explanations favoring coverage and minimal assumptions (Occam's razor).
pub fn rank_abductive_candidates(
    candidates: &[AbductiveCandidate],
    target_observations: &BTreeSet<String>,
) -> Vec<(String, f64)> {
    if target_observations.is_empty() {
        return Vec::new();
    }
    let denom = target_observations.len() as f64;
    let mut scored: Vec<(String, f64)> = candidates
        .iter()
        .map(|c| {
            let covered = c
                .explained_observations
                .intersection(target_observations)
                .count() as f64;
            let coverage = covered / denom;
            let parsimony = 1.0 / (1.0 + c.assumptions as f64 * 0.25);
            let score = coverage * parsimony * c.prior.clamp(0.0, 1.0);
            (c.hypothesis_id.clone(), score)
        })
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored
}

/// Ensemble divergence summary matching `hbllm/hcir/world/predictive_reality.py`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DisagreementReport {
    pub high_disagreement: bool,
    pub max_divergence: f64,
    pub disagreement_index: f64,
    pub conflicting_predictors: Vec<String>,
    pub notes: Vec<String>,
}

/// Single predictor output `(predicted_state_map, confidence)`.
#[derive(Clone, Debug, PartialEq)]
pub struct PredictorOutput {
    pub effects: BTreeSet<String>,
    pub scalars: BTreeMap<String, f64>,
    pub confidence: f64,
}

const DISAGREEMENT_THRESHOLD: f64 = 0.35;

fn pair_divergence(a: &PredictorOutput, b: &PredictorOutput) -> f64 {
    let mut signals = vec![(a.confidence - b.confidence).abs().min(1.0)];
    if !a.effects.is_empty() || !b.effects.is_empty() {
        let inter = a.effects.intersection(&b.effects).count() as f64;
        let union = a.effects.union(&b.effects).count().max(1) as f64;
        signals.push(1.0 - inter / union);
    }
    for (k, &va) in &a.scalars {
        if let Some(&vb) = b.scalars.get(k) {
            if va.is_finite() && vb.is_finite() {
                let scale = va.abs().max(vb.abs()).max(1.0);
                signals.push(((va - vb).abs() / scale).min(1.0));
            }
        }
    }
    signals.into_iter().fold(0.0_f64, f64::max).min(1.0)
}

/// Quantify pairwise divergence across independent predictors.
pub fn analyze_disagreement(outputs: &BTreeMap<String, PredictorOutput>) -> DisagreementReport {
    if outputs.len() < 2 {
        return DisagreementReport::default();
    }
    let names: Vec<&String> = outputs.keys().collect();
    let mut pair_divs = Vec::new();
    let mut conflicting = BTreeSet::new();
    let mut notes = Vec::new();
    for i in 0..names.len() {
        for j in (i + 1)..names.len() {
            let div = pair_divergence(&outputs[names[i]], &outputs[names[j]]);
            pair_divs.push(div);
            if div >= DISAGREEMENT_THRESHOLD {
                conflicting.insert(names[i].clone());
                conflicting.insert(names[j].clone());
                notes.push(format!("{} vs {} divergence={div:.3}", names[i], names[j]));
            }
        }
    }
    let max_divergence = pair_divs.iter().copied().fold(0.0_f64, f64::max);
    let disagreement_index = pair_divs.iter().sum::<f64>() / (pair_divs.len() as f64);
    DisagreementReport {
        high_disagreement: max_divergence >= DISAGREEMENT_THRESHOLD,
        max_divergence,
        disagreement_index,
        conflicting_predictors: conflicting.into_iter().collect(),
        notes,
    }
}
