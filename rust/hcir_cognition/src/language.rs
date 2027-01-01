//! M4/R3 Language, Dialogue State, Evidence Retrieval, and Verified Answer Planning
//! (`A11`, zero English pivot across English, Sinhala, Tamil, and unseen scripts).

use std::collections::{BTreeMap, BTreeSet};

use hbllm_hcir_codec::{
    lower_with_lexicon, verify_stream, Instruction, InstructionStream, LexicalIndex,
    MeaningWithSenses, Opcode, StreamLimits,
};
use hbllm_hcir_vm::{CognitiveStatus, EpistemicSupport, ResponseClaim, ResponsePlan};
use hbllm_structure_matcher::{match_relational_schema_with_profile, Pattern, TargetGraph};
use serde::{Deserialize, Serialize};

use crate::world::WorldModel;

/// Role-bound symbolic claim retaining time, polarity, provenance, and scope.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RoleBoundClaim {
    pub claim_id: String,
    pub subject: String,
    pub relation: String,
    pub object: String,
    pub polarity: String,
    #[serde(default)]
    pub timestamp_ms: Option<i64>,
    #[serde(default)]
    pub unit: Option<String>,
    pub provenance: String,
    pub scope: String,
    pub entailed: bool,
    #[serde(default)]
    pub uncertainty: Option<f64>,
}

/// Persistent multilingual dialogue state preserving homonym ambiguity,
/// cross-turn referents, topic transitions, negations, conflicts, & corrections.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct DialogueState {
    pub active_language: Option<String>,
    pub turns: Vec<String>,
    pub corrections: BTreeMap<String, String>,
    pub unresolved_ambiguities: Vec<String>,
    /// Active entity bindings across turns (slot -> symbol_id) for reference resolution.
    #[serde(default)]
    pub active_referents: BTreeMap<String, String>,
    /// Bounded recent topic stack (oldest first, max 32 entries).
    #[serde(default)]
    pub topic_history: Vec<String>,
    /// Claim IDs explicitly negated during dialogue.
    #[serde(default)]
    pub negated_claims: BTreeSet<String>,
    /// Conflicting claim clusters (claim_id -> opposing claim_ids).
    #[serde(default)]
    pub conflicted_claims: BTreeMap<String, Vec<String>>,
    /// Decaying entity salience tracker folded into the single canonical dialogue state.
    #[serde(default)]
    pub discourse: crate::language_core::DiscourseStructure,
}

impl DialogueState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn ingest_utterance(
        &mut self,
        text: &str,
        lang_hint: Option<&str>,
        lexicon: &LexicalIndex,
    ) -> MeaningWithSenses {
        let mws = lower_with_lexicon(text, lang_hint, lexicon);
        self.active_language = Some(mws.ir.language_tag.clone());
        self.turns.push(text.to_string());
        let mut observed = Vec::new();
        for (tok, senses) in mws.ir.tokens.iter().zip(mws.token_senses.iter()) {
            if senses.len() > 1 {
                if !self.unresolved_ambiguities.contains(&tok.surface) {
                    self.unresolved_ambiguities.push(tok.surface.clone());
                }
            } else if let Some(only) = senses.first() {
                self.bind_referent("last_symbol", &only.symbol_id);
                observed.push(only.symbol_id.clone());
                self.unresolved_ambiguities.retain(|a| a != &tok.surface);
            }
        }
        if !observed.is_empty() {
            let refs: Vec<&str> = observed.iter().map(String::as_str).collect();
            self.discourse.observe_turn(&refs);
        }
        mws
    }

    pub fn salient_referent(&self) -> Option<&str> {
        self.discourse.resolve_salient_referent()
    }

    pub fn bind_referent(&mut self, slot: &str, symbol_id: &str) {
        if !slot.trim().is_empty() && !symbol_id.trim().is_empty() {
            self.active_referents
                .insert(slot.to_string(), symbol_id.to_string());
        }
    }

    pub fn resolve_referent(&self, slot: &str) -> Option<&str> {
        self.active_referents.get(slot).map(String::as_str)
    }

    /// Record a topic symbol; returns `true` when it differs from the previous topic.
    pub fn set_topic(&mut self, topic_symbol: &str) -> bool {
        let changed = self.topic_history.last().map(String::as_str) != Some(topic_symbol);
        if changed && !topic_symbol.trim().is_empty() {
            if self.topic_history.len() >= 32 {
                self.topic_history.remove(0);
            }
            self.topic_history.push(topic_symbol.to_string());
        }
        changed
    }

    pub fn clear_ambiguity(&mut self, surface: &str) {
        self.unresolved_ambiguities.retain(|a| a != surface);
    }

    pub fn record_correction(&mut self, claim_id: &str, corrected_text: &str) {
        self.corrections
            .insert(claim_id.to_string(), corrected_text.to_string());
    }

    pub fn record_negation(&mut self, claim_id: &str) {
        if !claim_id.trim().is_empty() {
            self.negated_claims.insert(claim_id.to_string());
        }
    }

    /// Language-blind contradiction scan over symbolic `(subject, relation, object)` triples.
    pub fn detect_conflicts(&mut self, claims: &[RoleBoundClaim]) {
        self.conflicted_claims.clear();
        let mut by_triple: BTreeMap<(&str, &str, &str), Vec<&RoleBoundClaim>> = BTreeMap::new();
        for c in claims {
            by_triple
                .entry((&c.subject, &c.relation, &c.object))
                .or_default()
                .push(c);
        }
        for group in by_triple.into_values() {
            let polarities: BTreeSet<&str> = group.iter().map(|c| c.polarity.as_str()).collect();
            if polarities.len() > 1 {
                for c in &group {
                    let peers: Vec<String> = group
                        .iter()
                        .filter(|o| o.claim_id != c.claim_id && o.polarity != c.polarity)
                        .map(|o| o.claim_id.clone())
                        .collect();
                    if !peers.is_empty() {
                        self.conflicted_claims.insert(c.claim_id.clone(), peers);
                    }
                }
            }
        }
    }
}

/// Scoped evidence retriever keeping `RetrievedOnly` distinct from `Entailed`.
#[derive(Default)]
pub struct EvidenceRetriever {
    claims: Vec<RoleBoundClaim>,
}

impl EvidenceRetriever {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn index(&mut self, claim: RoleBoundClaim) {
        self.claims.push(claim);
    }

    pub fn retrieve(
        &self,
        allowed_scopes: &BTreeSet<String>,
        subject: Option<&str>,
    ) -> Vec<&RoleBoundClaim> {
        self.claims
            .iter()
            .filter(|c| allowed_scopes.contains(&c.scope))
            .filter(|c| subject.is_none_or(|s| c.subject == s))
            .collect()
    }
}

/// Compiles scoped evidence + corrections into one verified `ResponsePlan` (`A11`).
#[derive(Default)]
pub struct AnswerPlanner;

impl AnswerPlanner {
    pub fn new() -> Self {
        Self
    }

    pub fn plan(
        &self,
        turn_id: &str,
        receipt_digest: &str,
        evidence: &[&RoleBoundClaim],
        dialogue: &DialogueState,
        action_status: &str,
    ) -> Result<ResponsePlan, String> {
        if evidence.is_empty() {
            return ResponsePlan::build(
                turn_id,
                receipt_digest,
                CognitiveStatus::Ok,
                vec![ResponseClaim {
                    text: "insufficient_evidence".to_string(),
                    support: EpistemicSupport::Abstained,
                    polarity: "unknown".to_string(),
                    unit: None,
                    citations: Vec::new(),
                    uncertainty: None,
                }],
                action_status,
            );
        }

        let claims: Vec<ResponseClaim> = evidence
            .iter()
            .map(|c| {
                // E3: never inherit the superseded claim's Entailed status or original
                // citations onto an unverified dialogue correction override.
                if let Some(corrected) = dialogue.corrections.get(&c.claim_id) {
                    return ResponseClaim {
                        text: corrected.clone(),
                        support: EpistemicSupport::Uncertain,
                        polarity: "corrected".to_string(),
                        unit: c.unit.clone(),
                        citations: vec![format!("correction:{}", c.claim_id)],
                        uncertainty: Some(c.uncertainty.unwrap_or(0.5).max(0.5)),
                    };
                }
                if dialogue.negated_claims.contains(&c.claim_id) {
                    return ResponseClaim {
                        text: format!("{} {} {}", c.subject, c.relation, c.object),
                        support: EpistemicSupport::Uncertain,
                        polarity: "negated".to_string(),
                        unit: c.unit.clone(),
                        citations: vec![format!("negation:{}", c.claim_id)],
                        uncertainty: Some(c.uncertainty.unwrap_or(0.5).max(0.5)),
                    };
                }
                if let Some(peers) = dialogue.conflicted_claims.get(&c.claim_id) {
                    let mut cites = vec![c.provenance.clone()];
                    for p in peers {
                        cites.push(format!("conflict:{p}"));
                    }
                    return ResponseClaim {
                        text: format!("{} {} {}", c.subject, c.relation, c.object),
                        support: EpistemicSupport::Uncertain,
                        polarity: "contested".to_string(),
                        unit: c.unit.clone(),
                        citations: cites,
                        uncertainty: Some(c.uncertainty.unwrap_or(0.5).max(0.5)),
                    };
                }
                ResponseClaim {
                    text: format!("{} {} {}", c.subject, c.relation, c.object),
                    support: if c.entailed {
                        EpistemicSupport::Entailed
                    } else {
                        EpistemicSupport::RetrievedOnly
                    },
                    polarity: c.polarity.clone(),
                    unit: c.unit.clone(),
                    citations: vec![c.provenance.clone()],
                    uncertainty: c.uncertainty,
                }
            })
            .collect();

        ResponsePlan::build(
            turn_id,
            receipt_digest,
            CognitiveStatus::Ok,
            claims,
            action_status,
        )
    }
}

// ── Pattern F: 4-Step Unknown Construction Resolution (Zero Keyword Lists) ──

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TemplatePart {
    Literal { token: String },
    Slot { name: String },
}

/// Experience-learned construction template stored in the symbolic mind (zero hardcoded verbs).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ConstructionTemplate {
    pub id: String,
    pub language_tag: String,
    pub parts: Vec<TemplatePart>,
    pub target_capability: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LearnedConstructionCommit {
    pub template: ConstructionTemplate,
    pub skill_stream: InstructionStream,
    pub resolved_via: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum UnknownResolution {
    Unified {
        template_id: String,
        target_capability: String,
        bindings: BTreeMap<String, String>,
    },
    ResolvedAndLearn {
        unknown_span: String,
        bindings: BTreeMap<String, String>,
        commit: LearnedConstructionCommit,
    },
    RequestEvidence {
        unknown_span: String,
        partial_bindings: BTreeMap<String, String>,
    },
}

/// Language-blind construction grammar implementing `AGENTS.md` Pattern F:
/// 1. Partial unification binds known slots into `$r0..$rk` & isolates unknown span.
/// 2. Queries `LexicalIndex` + `EvidenceRetriever` definitions + `hbllm_structure_matcher` analogy.
/// 3. Falls back to isolated `WorldModel::counterfactual_do` simulation or `RequestEvidence`.
/// 4. Emits verified `LearnedConstructionCommit` so future utterances unify directly in step 1.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ConstructionGrammar {
    templates: Vec<ConstructionTemplate>,
}

impl ConstructionGrammar {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn learn(&mut self, template: ConstructionTemplate) {
        if !self.templates.iter().any(|t| t.id == template.id) {
            self.templates.push(template);
        }
    }

    pub fn len(&self) -> usize {
        self.templates.len()
    }

    pub fn is_empty(&self) -> bool {
        self.templates.is_empty()
    }

    pub fn templates(&self) -> &[ConstructionTemplate] {
        &self.templates
    }

    /// Resolve a token sequence across learned templates using the 4-step Pattern F pipeline.
    #[allow(clippy::too_many_arguments)]
    pub fn resolve_4_step(
        &self,
        language_tag: &str,
        tokens: &[&str],
        lexicon: &LexicalIndex,
        retriever: &EvidenceRetriever,
        allowed_scopes: &BTreeSet<String>,
        analogy: Option<(&Pattern, &TargetGraph)>,
        world: &WorldModel,
        sim_facts: &BTreeSet<String>,
    ) -> UnknownResolution {
        // Step 1: exact full match over learned constructions.
        let mut best_partial: Option<(BTreeMap<String, String>, String)> = None;
        for tmpl in &self.templates {
            if tmpl.language_tag != language_tag && tmpl.language_tag != "*" {
                continue;
            }
            if tmpl.parts.len() != tokens.len() {
                continue;
            }
            let mut bindings = BTreeMap::new();
            let mut mismatches = Vec::new();
            let mut reg_idx = 0usize;
            for (part, &tok) in tmpl.parts.iter().zip(tokens.iter()) {
                match part {
                    TemplatePart::Literal { token } if token == tok => {}
                    TemplatePart::Literal { .. } => {
                        mismatches.push(tok.to_string());
                    }
                    TemplatePart::Slot { name } => {
                        bindings.insert(format!("$r{reg_idx}:{name}"), tok.to_string());
                        reg_idx += 1;
                    }
                }
            }
            if mismatches.is_empty() {
                return UnknownResolution::Unified {
                    template_id: tmpl.id.clone(),
                    target_capability: tmpl.target_capability.clone(),
                    bindings,
                };
            }
            if mismatches.len() == 1 && best_partial.is_none() {
                best_partial = Some((bindings, mismatches.remove(0)));
            }
        }

        let (partial_bindings, unknown_span) = best_partial.unwrap_or_else(|| {
            (
                BTreeMap::new(),
                tokens.first().copied().unwrap_or("").to_string(),
            )
        });
        if unknown_span.is_empty() {
            return UnknownResolution::RequestEvidence {
                unknown_span,
                partial_bindings,
            };
        }

        // Step 2: Query Lexicon + EvidenceRetriever hypernyms/definitions + structural analogy.
        let mut resolved_cap: Option<(String, String)> = None;
        let lex_res = lower_with_lexicon(&unknown_span, Some(language_tag), lexicon);
        if let Some(sense) = lex_res.token_senses.first().and_then(|s| s.first()) {
            resolved_cap = Some((sense.symbol_id.clone(), "lexicon_lookup".to_string()));
        }
        if resolved_cap.is_none() {
            let defs = retriever.retrieve(allowed_scopes, Some(&unknown_span));
            if let Some(claim) = defs.first() {
                resolved_cap = Some((claim.object.clone(), "evidence_definition".to_string()));
            }
        }
        if resolved_cap.is_none() {
            if let Some((pat, tgt)) = analogy {
                if !match_relational_schema_with_profile(pat, tgt, 0.3, "product").is_empty() {
                    resolved_cap = Some((unknown_span.clone(), "structural_analogy".to_string()));
                }
            }
        }

        // Step 3: Isolated counterfactual simulation fallback; otherwise RequestEvidence.
        if resolved_cap.is_none() {
            let (sim_out, applied) = world.counterfactual_do(sim_facts, &unknown_span);
            if !applied.is_empty() && sim_out.len() >= sim_facts.len() {
                resolved_cap = Some((unknown_span.clone(), "counterfactual_sim".to_string()));
            }
        }

        let Some((target_capability, resolved_via)) = resolved_cap else {
            return UnknownResolution::RequestEvidence {
                unknown_span,
                partial_bindings,
            };
        };

        // Step 4: Emit verified LearnedConstructionCommit so future calls unify in Step 1.
        let parts: Vec<TemplatePart> = tokens
            .iter()
            .enumerate()
            .map(|(i, &tok)| {
                if tok == unknown_span {
                    TemplatePart::Literal {
                        token: tok.to_string(),
                    }
                } else {
                    TemplatePart::Slot {
                        name: format!("arg{i}"),
                    }
                }
            })
            .collect();
        let template = ConstructionTemplate {
            id: format!("cxn:{language_tag}:{unknown_span}"),
            language_tag: language_tag.to_string(),
            parts,
            target_capability: target_capability.clone(),
        };
        let skill_stream = InstructionStream {
            id: format!("skill:{}", template.id),
            author: "construction_grammar".to_string(),
            description: format!("learned via {resolved_via}"),
            instructions: vec![
                Instruction {
                    id: "exec".to_string(),
                    opcode: Opcode::Execute,
                    params: BTreeMap::from([(
                        "capability".to_string(),
                        serde_json::json!(target_capability),
                    )]),
                    label: None,
                    cost_estimate: 1,
                },
                Instruction {
                    id: "ret".to_string(),
                    opcode: Opcode::Return,
                    params: BTreeMap::new(),
                    label: None,
                    cost_estimate: 0,
                },
            ],
        };
        if verify_stream(&skill_stream, StreamLimits::default()).is_err() {
            return UnknownResolution::RequestEvidence {
                unknown_span,
                partial_bindings,
            };
        }
        UnknownResolution::ResolvedAndLearn {
            unknown_span,
            bindings: partial_bindings,
            commit: LearnedConstructionCommit {
                template,
                skill_stream,
                resolved_via,
            },
        }
    }
}
