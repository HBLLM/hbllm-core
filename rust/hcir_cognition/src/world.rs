//! M4/R3 World model, reasoning engine, exact rational/interval quantitative math,
//! fuzzy-vs-epistemic orthogonality, and deterministic SNN bridge (`G30`).

use std::collections::{BTreeMap, BTreeSet, VecDeque};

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

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EntityExplanation {
    pub entity: String,
    pub hypernyms: Vec<String>,
    pub definitions: Vec<ClaimEntry>,
    pub attributes: Vec<ClaimEntry>,
    pub contradictions: Vec<ContradictionPair>,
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

    /// Explain an entity from active graph claims (definitions, transitive `is_a`/hypernym
    /// ancestors, attributes, and any direct contradictions). Strictly domain-agnostic.
    pub fn explain_entity(&self, entity: &str, max_depth: usize) -> Option<EntityExplanation> {
        let needle = entity.trim().to_lowercase();
        if needle.is_empty() {
            return None;
        }
        let mut direct: Vec<&ClaimEntry> = self
            .claims
            .values()
            .filter(|c| c.subject.trim().to_lowercase() == needle)
            .collect();
        direct.sort_by(|a, b| a.claim_id.cmp(&b.claim_id));
        if direct.is_empty() {
            return None;
        }

        let canonical_entity = direct[0].subject.clone();
        let mut definitions = Vec::new();
        let mut attributes = Vec::new();
        let mut direct_ids: BTreeSet<&str> = BTreeSet::new();
        let mut hypernyms: Vec<String> = Vec::new();
        let mut seen_hyp: BTreeSet<String> = BTreeSet::from([needle.clone()]);
        let mut queue: VecDeque<(String, usize)> = VecDeque::new();

        for clm in &direct {
            direct_ids.insert(clm.claim_id.as_str());
            let pred = clm.predicate.trim().to_lowercase();
            if pred == "definition" || pred == "gloss" {
                definitions.push((*clm).clone());
            } else if (pred == "is_a" || pred == "hypernym") && !clm.negated {
                let obj_lo = clm.object.trim().to_lowercase();
                if !obj_lo.is_empty() && seen_hyp.insert(obj_lo.clone()) {
                    hypernyms.push(clm.object.clone());
                    if max_depth > 1 {
                        queue.push_back((obj_lo, 1));
                    }
                }
            } else {
                attributes.push((*clm).clone());
            }
        }

        // Follow transitive taxonomic edges (`is_a` / `hypernym`) with cycle guard.
        while let Some((cur, depth)) = queue.pop_front() {
            if depth >= max_depth {
                continue;
            }
            let mut next_claims: Vec<&ClaimEntry> = self
                .claims
                .values()
                .filter(|c| !c.negated && c.subject.trim().to_lowercase() == cur)
                .filter(|c| {
                    let p = c.predicate.trim().to_lowercase();
                    p == "is_a" || p == "hypernym"
                })
                .collect();
            next_claims.sort_by(|a, b| a.claim_id.cmp(&b.claim_id));
            for clm in next_claims {
                let obj_lo = clm.object.trim().to_lowercase();
                if !obj_lo.is_empty() && seen_hyp.insert(obj_lo.clone()) {
                    hypernyms.push(clm.object.clone());
                    queue.push_back((obj_lo, depth + 1));
                }
            }
        }

        let contradictions = self
            .detect_contradictions()
            .into_iter()
            .filter(|p| {
                direct_ids.contains(p.positive_claim_id.as_str())
                    || direct_ids.contains(p.negative_claim_id.as_str())
            })
            .collect();

        Some(EntityExplanation {
            entity: canonical_entity,
            hypernyms,
            definitions,
            attributes,
            contradictions,
        })
    }

    /// Walk incoming active non-negated edges `(src, relation, cur)` backwards from `target`
    /// with a cycle guard and depth bound. Returns the longest discovered root-to-target chain
    /// in strict causal order (`[root->mid, mid->target]`), never reversing direction.
    pub fn trace_backward_chain(
        &self,
        relation: &str,
        target: &str,
        max_depth: usize,
    ) -> Vec<ClaimEntry> {
        let rel = relation.trim().to_lowercase();
        let target_lo = target.trim().to_lowercase();
        if rel.is_empty() || target_lo.is_empty() || max_depth == 0 {
            return Vec::new();
        }
        let mut incoming: BTreeMap<String, Vec<&ClaimEntry>> = BTreeMap::new();
        for clm in self.claims.values() {
            if clm.negated || clm.predicate.trim().to_lowercase() != rel {
                continue;
            }
            incoming
                .entry(clm.object.trim().to_lowercase())
                .or_default()
                .push(clm);
        }
        for list in incoming.values_mut() {
            list.sort_by(|a, b| {
                a.subject
                    .to_lowercase()
                    .cmp(&b.subject.to_lowercase())
                    .then_with(|| a.claim_id.cmp(&b.claim_id))
            });
        }

        let mut visited: BTreeSet<String> = BTreeSet::from([target_lo.clone()]);
        let mut parent_claim: BTreeMap<String, ClaimEntry> = BTreeMap::new();
        let mut queue: VecDeque<(String, usize)> = VecDeque::from([(target_lo.clone(), 0)]);
        let mut farthest: (String, usize) = (target_lo.clone(), 0);

        while let Some((cur, depth)) = queue.pop_front() {
            if depth > farthest.1 {
                farthest = (cur.clone(), depth);
            }
            if depth >= max_depth {
                continue;
            }
            if let Some(preds) = incoming.get(&cur) {
                for clm in preds {
                    let src_lo = clm.subject.trim().to_lowercase();
                    if !src_lo.is_empty() && visited.insert(src_lo.clone()) {
                        parent_claim.insert(src_lo.clone(), (*clm).clone());
                        queue.push_back((src_lo, depth + 1));
                    }
                }
            }
        }

        // Reconstruct from root ancestor forward to `target` (root -> ... -> target).
        let mut chain = Vec::new();
        let mut cur = farthest.0;
        while cur != target_lo {
            let Some(clm) = parent_claim.get(&cur) else {
                break;
            };
            chain.push(clm.clone());
            cur = clm.object.trim().to_lowercase();
        }
        chain
    }

    /// Walk outgoing active non-negated edges `(cur, relation, dst)` forward from `root`
    /// with a cycle guard and depth bound, returning ordered steps (`[root->d1, d1->d2]`).
    pub fn trace_forward_chain(
        &self,
        relation: &str,
        root: &str,
        max_depth: usize,
    ) -> Vec<ClaimEntry> {
        let rel = relation.trim().to_lowercase();
        let root_lo = root.trim().to_lowercase();
        if rel.is_empty() || root_lo.is_empty() || max_depth == 0 {
            return Vec::new();
        }
        let mut outgoing: BTreeMap<String, Vec<&ClaimEntry>> = BTreeMap::new();
        for clm in self.claims.values() {
            if clm.negated || clm.predicate.trim().to_lowercase() != rel {
                continue;
            }
            outgoing
                .entry(clm.subject.trim().to_lowercase())
                .or_default()
                .push(clm);
        }
        for list in outgoing.values_mut() {
            list.sort_by(|a, b| {
                a.object
                    .to_lowercase()
                    .cmp(&b.object.to_lowercase())
                    .then_with(|| a.claim_id.cmp(&b.claim_id))
            });
        }

        let mut visited: BTreeSet<String> = BTreeSet::from([root_lo.clone()]);
        let mut queue: VecDeque<(String, usize)> = VecDeque::from([(root_lo, 0)]);
        let mut ordered = Vec::new();

        while let Some((cur, depth)) = queue.pop_front() {
            if depth >= max_depth {
                continue;
            }
            if let Some(nexts) = outgoing.get(&cur) {
                for clm in nexts {
                    let dst_lo = clm.object.trim().to_lowercase();
                    if !dst_lo.is_empty() && visited.insert(dst_lo.clone()) {
                        ordered.push((*clm).clone());
                        queue.push_back((dst_lo, depth + 1));
                    }
                }
            }
        }
        ordered
    }

    /// Return `true` iff `entity_a` and `entity_b` are connected by an undirected path of
    /// at most `max_depth` active claims (`subject <-> object`). Strictly language-blind.
    pub fn are_entities_connected(&self, entity_a: &str, entity_b: &str, max_depth: usize) -> bool {
        self.are_entities_connected_excluding(entity_a, entity_b, max_depth, &[])
    }

    /// Return `true` iff `entity_a` and `entity_b` are connected by an active claim path
    /// excluding generic predicates (e.g. `is_a`/`hypernym`/`definition`) so two siblings
    /// sharing a taxonomic parent do not falsely appear relationally compared.
    pub fn are_entities_connected_excluding(
        &self,
        entity_a: &str,
        entity_b: &str,
        max_depth: usize,
        excluded_predicates: &[&str],
    ) -> bool {
        let a = entity_a.trim().to_lowercase();
        let b = entity_b.trim().to_lowercase();
        if a.is_empty() || b.is_empty() {
            return false;
        }
        if a == b {
            return true;
        }
        if max_depth == 0 {
            return false;
        }
        let mut adj: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for clm in self.claims.values() {
            let p = clm.predicate.trim().to_lowercase();
            if excluded_predicates.iter().any(|ex| ex == &p) {
                continue;
            }
            let s = clm.subject.trim().to_lowercase();
            let o = clm.object.trim().to_lowercase();
            if !s.is_empty() && !o.is_empty() {
                adj.entry(s.clone()).or_default().insert(o.clone());
                adj.entry(o).or_default().insert(s);
            }
        }
        let mut visited: BTreeSet<String> = BTreeSet::from([a.clone()]);
        let mut queue: VecDeque<(String, usize)> = VecDeque::from([(a, 0)]);
        while let Some((cur, depth)) = queue.pop_front() {
            if depth >= max_depth {
                continue;
            }
            if let Some(nbrs) = adj.get(&cur) {
                for n in nbrs {
                    if n == &b {
                        return true;
                    }
                    if visited.insert(n.clone()) {
                        queue.push_back((n.clone(), depth + 1));
                    }
                }
            }
        }
        false
    }

    /// Render a structured entity explanation deterministically without inventing claims.
    pub fn format_explanation(exp: &EntityExplanation) -> String {
        let mut parts: Vec<String> = Vec::new();
        if !exp.hypernyms.is_empty() {
            parts.push(format!("{} is_a {}", exp.entity, exp.hypernyms.join(", ")));
        }
        for def in &exp.definitions {
            parts.push(format!("{} definition: {}", def.subject, def.object));
        }
        for attr in &exp.attributes {
            let rel = if attr.negated {
                format!("not {}", attr.predicate)
            } else {
                attr.predicate.clone()
            };
            parts.push(format!("{} {} {}", attr.subject, rel, attr.object));
        }
        let mut out = parts.join("; ");
        if !exp.contradictions.is_empty() {
            let cids: Vec<String> = exp
                .contradictions
                .iter()
                .map(|p| format!("{}/{}", p.positive_claim_id, p.negative_claim_id))
                .collect();
            out.push_str(&format!(" [contradiction_detected: {}]", cids.join(", ")));
        }
        out
    }

    /// Render a root-to-target causal backward chain preserving strict cause->effect order.
    pub fn format_backward_chain(target: &str, chain: &[ClaimEntry]) -> String {
        if chain.is_empty() {
            return String::new();
        }
        let mut nodes: Vec<&str> = Vec::with_capacity(chain.len() + 1);
        for clm in chain {
            if nodes.last().copied() != Some(clm.subject.as_str()) {
                nodes.push(clm.subject.as_str());
            }
        }
        let last_obj = chain.last().map(|c| c.object.as_str()).unwrap_or(target);
        if nodes.last().copied() != Some(last_obj) {
            nodes.push(last_obj);
        }
        format!("{last_obj} occurs because {}", nodes.join(" -> "))
    }

    /// Render a forward dependency chain preserving prerequisite order.
    pub fn format_forward_chain(chain: &[ClaimEntry]) -> String {
        chain
            .iter()
            .map(|c| format!("{} {} {}", c.subject, c.predicate, c.object))
            .collect::<Vec<_>>()
            .join("; ")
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
        if !tolerance.is_finite() || tolerance < 0.0 {
            return Err("invalid tolerance");
        }
        if a.entity_id != b.entity_id || a.attribute != b.attribute {
            return Ok(false);
        }
        if !a.value.is_finite() {
            return Err("non-finite quantity");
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

#[cfg(test)]
mod reasoning_chain_tests {
    use super::*;

    fn claim(id: &str, s: &str, p: &str, o: &str, neg: bool) -> ClaimEntry {
        ClaimEntry {
            claim_id: id.into(),
            subject: s.into(),
            predicate: p.into(),
            object: o.into(),
            negated: neg,
            epistemic_confidence: 0.9,
            source_id: "unit".into(),
        }
    }

    #[test]
    fn explain_entity_transitive_hypernyms_and_contradiction() {
        let mut re = ReasoningEngine::new();
        re.add_claim(claim("c1", "prism", "is_a", "instrument", false));
        re.add_claim(claim("c2", "instrument", "is_a", "device", false));
        re.add_claim(claim("c3", "device", "is_a", "prism", false)); // cycle guard
        re.add_claim(claim(
            "c4",
            "prism",
            "definition",
            "optical glass instrument",
            false,
        ));
        re.add_claim(claim("c5", "vanadium", "is", "brittle", false));
        re.add_claim(claim("c6", "vanadium", "is", "brittle", true));

        let exp = re.explain_entity("PRISM", 6).unwrap();
        assert_eq!(exp.hypernyms, vec!["instrument", "device"]);
        assert_eq!(exp.definitions.len(), 1);
        assert!(exp.contradictions.is_empty());
        let txt = ReasoningEngine::format_explanation(&exp);
        assert!(txt.contains("instrument") && txt.contains("device") && txt.contains("optical"));

        let vexp = re.explain_entity("vanadium", 4).unwrap();
        assert_eq!(vexp.contradictions.len(), 1);
        let vtxt = ReasoningEngine::format_explanation(&vexp);
        assert!(vtxt.contains("contradiction_detected"));
        assert!(re.explain_entity("xenolith", 4).is_none());
    }

    #[test]
    fn backward_causal_and_forward_dependency_chains_guard_cycles() {
        let mut re = ReasoningEngine::new();
        re.add_claim(claim("c1", "voltage", "causes", "rotor", false));
        re.add_claim(claim("c2", "rotor", "causes", "torque", false));
        re.add_claim(claim("c3", "torque", "causes", "voltage", false)); // cycle
        re.add_claim(claim("r1", "ecosystem", "requires", "biodiversity", false));
        re.add_claim(claim(
            "r2",
            "biodiversity",
            "requires",
            "pollination",
            false,
        ));
        re.add_claim(claim("r3", "pollination", "requires", "ecosystem", false)); // cycle

        let back = re.trace_backward_chain("causes", "torque", 8);
        let btxt = ReasoningEngine::format_backward_chain("torque", &back);
        assert!(
            btxt.contains("because voltage -> rotor -> torque"),
            "{btxt}"
        );
        assert!(!btxt.contains("torque causes"), "{btxt}");

        let fwd = re.trace_forward_chain("requires", "ecosystem", 8);
        let ftxt = ReasoningEngine::format_forward_chain(&fwd);
        assert_eq!(
            ftxt,
            "ecosystem requires biodiversity; biodiversity requires pollination"
        );
    }

    #[test]
    fn multi_entity_link_excludes_shared_taxonomic_parent_and_supports_unicode() {
        let mut re = ReasoningEngine::new();
        re.add_claim(claim("c1", "compass", "is_a", "instrument", false));
        re.add_claim(claim("c2", "prism", "is_a", "instrument", false));
        re.add_claim(claim("c3", "compass", "is_on", "bench", false));
        re.add_claim(claim("c4", "voltage", "causes", "rotor", false));
        re.add_claim(claim("c5", "rotor", "causes", "torque", false));
        re.add_claim(claim("c6", "බෝලය", "මත", "මේසය", false));

        // Raw undirected graph connects siblings via `instrument`, but excluding taxonomic edges blocks it.
        assert!(re.are_entities_connected("compass", "prism", 3));
        assert!(!re.are_entities_connected_excluding(
            "compass",
            "prism",
            3,
            &["is_a", "hypernym", "definition", "gloss"],
        ));
        assert!(re.are_entities_connected_excluding(
            "voltage",
            "torque",
            3,
            &["is_a", "hypernym", "definition", "gloss"],
        ));
        assert!(re.are_entities_connected_excluding(
            "බෝලය",
            "මේසය",
            2,
            &["is_a", "hypernym", "definition", "gloss"],
        ));
    }
}
