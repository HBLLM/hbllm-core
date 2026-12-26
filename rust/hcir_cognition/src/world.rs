//! M4/R3 World model, reasoning engine, exact rational/interval quantitative math,
//! fuzzy-vs-epistemic orthogonality, and deterministic SNN bridge (`G30`).

use std::collections::{BTreeMap, BTreeSet};

use hbllm_compute::kernels::{
    snn_eligibility_step_core, snn_sparse_wta_topk_core, snn_step_lif_core,
};
use hbllm_hcir_kernel::{select_metacognitive_action, EpistemicCondition, MetacognitiveAction};
use hbllm_structure_matcher::{
    match_relational_schema_with_profile, CandidateAlignment, Pattern, TargetGraph,
};
use serde::{Deserialize, Serialize};

// ── World Model (prediction error, causal do(a) vs observation, affordances) ─

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CausalLaw {
    pub law_id: String,
    pub action: String,
    pub precondition: String,
    pub predicted_effect: String,
    pub interventional: bool,
    pub observations: u64,
    pub successes: u64,
    #[serde(default)]
    pub observational_count: u64,
    #[serde(default)]
    pub interventional_count: u64,
}

impl CausalLaw {
    pub fn success_rate(&self) -> f64 {
        if self.observations == 0 {
            0.0
        } else {
            self.successes as f64 / self.observations as f64
        }
    }
}

/// Domain-agnostic causal world model keeping interventional laws distinct from
/// observational correlation and supporting isolated counterfactual evaluation.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct WorldModel {
    laws: BTreeMap<String, CausalLaw>,
    affordances: BTreeMap<String, BTreeSet<String>>,
    pub model_revision: u64,
}

impl WorldModel {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register_affordance(&mut self, object_kind: &str, action: &str) {
        self.affordances
            .entry(object_kind.to_string())
            .or_default()
            .insert(action.to_string());
        self.model_revision += 1;
    }

    pub fn has_affordance(&self, object_kind: &str, action: &str) -> bool {
        self.affordances
            .get(object_kind)
            .is_some_and(|s| s.contains(action))
    }

    /// Update a causal law checking semantic compatibility and keeping observational
    /// counts distinct from interventional evidence (`E4`).
    pub fn observe_transition_checked(
        &mut self,
        law_id: &str,
        action: &str,
        precondition: &str,
        predicted_effect: &str,
        interventional: bool,
        observed_match: bool,
    ) -> Result<f64, &'static str> {
        if let Some(existing) = self.laws.get(law_id) {
            if existing.action != action
                || existing.precondition != precondition
                || existing.predicted_effect != predicted_effect
            {
                return Err("causal law semantic mismatch for existing law_id");
            }
        }
        let entry = self
            .laws
            .entry(law_id.to_string())
            .or_insert_with(|| CausalLaw {
                law_id: law_id.to_string(),
                action: action.to_string(),
                precondition: precondition.to_string(),
                predicted_effect: predicted_effect.to_string(),
                interventional: false,
                observations: 0,
                successes: 0,
                observational_count: 0,
                interventional_count: 0,
            });
        let prior = entry.success_rate();
        entry.observations = entry.observations.saturating_add(1);
        if observed_match {
            entry.successes = entry.successes.saturating_add(1);
        }
        if interventional {
            entry.interventional_count = entry.interventional_count.saturating_add(1);
            entry.interventional = true;
        } else {
            entry.observational_count = entry.observational_count.saturating_add(1);
        }
        self.model_revision = self.model_revision.saturating_add(1);
        let actual = if observed_match { 1.0 } else { 0.0 };
        Ok((actual - prior).abs())
    }

    /// Update a causal law and return absolute prediction error (`0.0` = match, `1.0` = surprise).
    pub fn observe_transition(
        &mut self,
        law_id: &str,
        action: &str,
        precondition: &str,
        predicted_effect: &str,
        interventional: bool,
        observed_match: bool,
    ) -> f64 {
        self.observe_transition_checked(
            law_id,
            action,
            precondition,
            predicted_effect,
            interventional,
            observed_match,
        )
        .unwrap_or(1.0)
    }

    /// Evaluate a counterfactual intervention on an isolated clone (zero live mutation).
    /// Requires actual interventional evidence (`interventional_count > 0`, never observational pooling).
    pub fn counterfactual_do(
        &self,
        facts: &BTreeSet<String>,
        action: &str,
    ) -> (BTreeSet<String>, Vec<String>) {
        let mut simulated = facts.clone();
        let mut applied = Vec::new();
        for law in self.laws.values() {
            if law.interventional
                && law.interventional_count > 0
                && law.action == action
                && simulated.contains(&law.precondition)
                && law.success_rate() >= 0.5
            {
                simulated.insert(law.predicted_effect.clone());
                applied.push(law.law_id.clone());
            }
        }
        (simulated, applied)
    }

    pub fn law(&self, law_id: &str) -> Option<&CausalLaw> {
        self.laws.get(law_id)
    }

    pub fn insert_law(&mut self, law: CausalLaw) {
        self.laws.insert(law.law_id.clone(), law);
    }

    pub fn laws(&self) -> Vec<&CausalLaw> {
        self.laws.values().collect()
    }

    pub fn affordances(&self) -> &BTreeMap<String, BTreeSet<String>> {
        &self.affordances
    }
}

// ── Reasoning Engine (proofs, analogy, contradiction, abduction, G30) ───────

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClaimEntry {
    pub claim_id: String,
    pub subject: String,
    pub predicate: String,
    pub object: String,
    pub negated: bool,
    pub epistemic_confidence: f64,
    pub source_id: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContradictionPair {
    pub positive_claim_id: String,
    pub negative_claim_id: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AbductiveHypothesis {
    pub premise: String,
    pub explained_observation: String,
    pub score: f64,
}

/// Reasoning runtime preserving contradictions without erasing either claim,
/// invoking native `hbllm_structure_matcher` for relational analogy, and wiring
/// `G30` metacognitive action selection.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ReasoningEngine {
    claims: BTreeMap<String, ClaimEntry>,
}

impl ReasoningEngine {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_claim(&mut self, claim: ClaimEntry) {
        self.claims.insert(claim.claim_id.clone(), claim);
    }

    pub fn claims(&self) -> &BTreeMap<String, ClaimEntry> {
        &self.claims
    }

    /// Detect direct contradictions while preserving BOTH opposing claims intact.
    pub fn detect_contradictions(&self) -> Vec<ContradictionPair> {
        let mut out = Vec::new();
        let vals: Vec<&ClaimEntry> = self.claims.values().collect();
        for i in 0..vals.len() {
            for j in (i + 1)..vals.len() {
                let a = vals[i];
                let b = vals[j];
                if a.subject == b.subject
                    && a.predicate == b.predicate
                    && a.object == b.object
                    && a.negated != b.negated
                {
                    let (pos, neg) = if !a.negated { (a, b) } else { (b, a) };
                    out.push(ContradictionPair {
                        positive_claim_id: pos.claim_id.clone(),
                        negative_claim_id: neg.claim_id.clone(),
                    });
                }
            }
        }
        out
    }

    /// Bounded forward-chaining proof derivation over `(premise -> conclusion)` rules.
    pub fn bounded_proof(
        &self,
        facts: &BTreeSet<String>,
        rules: &[(String, String)],
        goal: &str,
        max_steps: usize,
    ) -> Option<Vec<String>> {
        if facts.contains(goal) {
            return Some(vec![goal.to_string()]);
        }
        let mut known = facts.clone();
        let mut trace = Vec::new();
        for _ in 0..max_steps {
            let mut progressed = false;
            for (prem, concl) in rules {
                if known.contains(prem) && known.insert(concl.clone()) {
                    trace.push(format!("{prem}->{concl}"));
                    progressed = true;
                    if concl == goal {
                        return Some(trace);
                    }
                }
            }
            if !progressed {
                break;
            }
        }
        None
    }

    /// Abductive hypothesis ranking by observation coverage.
    pub fn abduce(
        &self,
        observation: &str,
        candidates: &[(String, Vec<String>)],
    ) -> Vec<AbductiveHypothesis> {
        let mut hyps = Vec::new();
        for (prem, explains) in candidates {
            if explains.iter().any(|e| e == observation) {
                hyps.push(AbductiveHypothesis {
                    premise: prem.clone(),
                    explained_observation: observation.to_string(),
                    score: 1.0 / (explains.len() as f64).max(1.0),
                });
            }
        }
        hyps.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.premise.cmp(&b.premise))
        });
        hyps
    }

    /// Structural analogy using the pure-Rust `hbllm_structure_matcher` crate.
    pub fn match_analogy(
        &self,
        pattern: &Pattern,
        target: &TargetGraph,
        min_systematicity: f64,
    ) -> Vec<CandidateAlignment> {
        match_relational_schema_with_profile(pattern, target, min_systematicity, "product")
    }

    /// Wired `G30` metacognitive action selector preserving distinct conditions.
    pub fn assess_condition(
        &self,
        has_conflict: bool,
        capability_unavailable: bool,
        missing_modality: bool,
        unknown_evidence: bool,
        confidence: Option<f64>,
    ) -> (EpistemicCondition, MetacognitiveAction) {
        let cond = if capability_unavailable {
            EpistemicCondition::Unavailable
        } else if missing_modality {
            EpistemicCondition::MissingModality
        } else if has_conflict || !self.detect_contradictions().is_empty() {
            EpistemicCondition::Conflict
        } else if unknown_evidence || confidence.is_none() {
            EpistemicCondition::Unknown
        } else if confidence.is_some_and(|c| c < 0.6) {
            EpistemicCondition::LowConfidence
        } else {
            EpistemicCondition::Sufficient
        };
        (cond, select_metacognitive_action(cond))
    }
}

// ── Exact Rational, Interval & Unit-Checked Quantities ──────────────────────

/// Exact reduced rational number `num / den` (`den > 0`).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Rational {
    pub num: i128,
    pub den: i128,
}

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.max(1)
}

impl Rational {
    /// Construct a reduced rational safely handling `i128::MIN` without overflow (`E4`).
    pub fn new(num: i128, den: i128) -> Result<Self, &'static str> {
        if den == 0 {
            return Err("division by zero in Rational");
        }
        if num == 0 {
            return Ok(Self { num: 0, den: 1 });
        }
        let negative = (num < 0) ^ (den < 0);
        let g = gcd_u128(num.unsigned_abs(), den.unsigned_abs());
        let mag_n = num.unsigned_abs() / g;
        let mag_d = den.unsigned_abs() / g;
        let r_den = i128::try_from(mag_d).map_err(|_| "rational denominator overflow")?;
        let r_num = if negative {
            if mag_n == (i128::MAX as u128) + 1 {
                i128::MIN
            } else {
                -(i128::try_from(mag_n).map_err(|_| "rational numerator overflow")?)
            }
        } else {
            i128::try_from(mag_n).map_err(|_| "rational numerator overflow")?
        };
        Ok(Self {
            num: r_num,
            den: r_den,
        })
    }

    pub fn add_exact(self, rhs: Self) -> Result<Self, &'static str> {
        let num = self
            .num
            .checked_mul(rhs.den)
            .and_then(|a| rhs.num.checked_mul(self.den).and_then(|b| a.checked_add(b)))
            .ok_or("rational overflow")?;
        let den = self.den.checked_mul(rhs.den).ok_or("rational overflow")?;
        Self::new(num, den)
    }

    pub fn to_f64(self) -> f64 {
        self.num as f64 / self.den as f64
    }
}

/// Closed finite numeric interval `[lo, hi]`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Interval {
    pub lo: f64,
    pub hi: f64,
}

impl Interval {
    pub fn new(lo: f64, hi: f64) -> Result<Self, &'static str> {
        if !lo.is_finite() || !hi.is_finite() || lo > hi {
            return Err("invalid interval");
        }
        Ok(Self { lo, hi })
    }

    pub fn overlaps(self, other: Self) -> bool {
        self.lo <= other.hi && other.lo <= self.hi
    }
}

/// Dimension-tagged physical quantity keeping fuzzy truth orthogonal to confidence.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Quantity {
    pub value: f64,
    pub unit: String,
    pub entity_id: String,
    pub attribute: String,
    pub epistemic_confidence: f64,
    #[serde(default)]
    pub fuzzy_grade: Option<f64>,
}

/// Unit conversion & quantitative conflict detector.
#[derive(Default)]
pub struct QuantitativeReasoner;

impl QuantitativeReasoner {
    pub fn new() -> Self {
        Self
    }

    pub fn convert(&self, value: f64, from_unit: &str, to_unit: &str) -> Result<f64, &'static str> {
        if !value.is_finite() {
            return Err("non-finite quantity");
        }
        if from_unit == to_unit {
            return Ok(value);
        }
        match (from_unit, to_unit) {
            ("Pa", "kPa") => Ok(value / 1000.0),
            ("kPa", "Pa") => Ok(value * 1000.0),
            ("m", "cm") => Ok(value * 100.0),
            ("cm", "m") => Ok(value / 100.0),
            ("g", "kg") => Ok(value / 1000.0),
            ("kg", "g") => Ok(value * 1000.0),
            _ => Err("incompatible units"),
        }
    }

    /// Detect conflicting quantities for the same `(entity_id, attribute)` beyond `tolerance`.
    pub fn detect_conflict(
        &self,
        a: &Quantity,
        b: &Quantity,
        tolerance: f64,
    ) -> Result<bool, &'static str> {
        if a.entity_id != b.entity_id || a.attribute != b.attribute {
            return Ok(false);
        }
        let b_in_a = self.convert(b.value, &b.unit, &a.unit)?;
        Ok((a.value - b_in_a).abs() > tolerance)
    }
}

// ── Deterministic Seeded SNN Bridge (`hbllm_compute`) ───────────────────────

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SnnStepReport {
    pub spike_indices: Vec<usize>,
    pub membrane_out: Vec<f32>,
    pub topk_indices: Vec<usize>,
    pub max_eligibility: f32,
}

/// Deterministic wrapper over pure-Rust `hbllm_compute::kernels` SNN ALUs.
#[derive(Default)]
pub struct SnnCognitiveBridge;

impl SnnCognitiveBridge {
    pub fn new() -> Self {
        Self
    }

    pub fn step_and_select(
        &self,
        stimulus: &[f32],
        reward: f32,
        topk: usize,
    ) -> Result<SnnStepReport, &'static str> {
        if stimulus.is_empty() {
            return Err("empty stimulus");
        }
        let n = stimulus.len();
        let mem = vec![0.0f32; n];
        let refrac = vec![0i32; n];
        let lif = snn_step_lif_core(1, n, &mem, &refrac, stimulus, 1.0, 0.0, 0.9, 2)?;
        let spike_indices: Vec<usize> = lif
            .spikes
            .iter()
            .enumerate()
            .filter_map(|(i, &s)| (s > 0).then_some(i))
            .collect();
        let trace = vec![0.0f32; n];
        let new_traces =
            snn_eligibility_step_core(trace, 0.1, 2.0, &spike_indices, reward.max(0.0), 0.01)?;
        let query_tokens: Vec<u64> = spike_indices.iter().map(|&i| i as u64 + 1).collect();
        let doc_offsets: Vec<usize> = (0..=n).collect();
        let doc_tokens: Vec<u64> = (0..n).map(|i| i as u64 + 1).collect();
        let doc_weights: Vec<f32> = lif.membrane.iter().map(|v| (*v).max(0.1)).collect();
        let k = topk.min(n).max(1);
        let topk_pairs = snn_sparse_wta_topk_core(
            &query_tokens,
            &doc_offsets,
            &doc_tokens,
            &doc_weights,
            k,
            0.1,
            0.0,
        )?;
        let topk_idx: Vec<usize> = topk_pairs.into_iter().map(|(i, _)| i).collect();
        let max_eligibility = new_traces.iter().copied().fold(0.0f32, f32::max);
        Ok(SnnStepReport {
            spike_indices,
            membrane_out: lif.membrane,
            topk_indices: topk_idx,
            max_eligibility,
        })
    }
}

// ── STATE-016 · AutonomyCalibrationHistory (CU-020) ─────────────────────────

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CalibrationRecord {
    pub domain: String,
    pub predicted_confidence: f64,
    pub outcome: bool,
}

/// Strict typed calibration history rejecting string `"false"`/`"true"` coercion
/// and non-finite predicted confidences (`STATE-016`, `CU-020`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct AutonomyCalibrationHistory {
    records: BTreeMap<String, Vec<CalibrationRecord>>,
}

impl AutonomyCalibrationHistory {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record(
        &mut self,
        domain: impl Into<String>,
        predicted_confidence: f64,
        outcome: bool,
    ) -> Result<(), &'static str> {
        let domain = domain.into();
        if domain.trim().is_empty() {
            return Err("domain must be non-empty");
        }
        if !predicted_confidence.is_finite() || !(0.0..=1.0).contains(&predicted_confidence) {
            return Err("predicted_confidence must be finite in [0.0, 1.0]");
        }
        self.records
            .entry(domain.clone())
            .or_default()
            .push(CalibrationRecord {
                domain,
                predicted_confidence,
                outcome,
            });
        Ok(())
    }

    /// Parse a raw JSON outcome strictly as a JSON boolean (rejects `"false"`, `1`, `null`).
    pub fn record_json_outcome(
        &mut self,
        domain: impl Into<String>,
        predicted_confidence: f64,
        raw_outcome: &serde_json::Value,
    ) -> Result<(), &'static str> {
        let outcome = raw_outcome
            .as_bool()
            .ok_or("outcome must be a strict boolean; string/numeric coercion forbidden")?;
        self.record(domain, predicted_confidence, outcome)
    }

    pub fn records_for(&self, domain: &str) -> &[CalibrationRecord] {
        self.records.get(domain).map(Vec::as_slice).unwrap_or(&[])
    }
}
