//! M4/R3 Language, Dialogue State, Evidence Retrieval, and Verified Answer Planning
//! (`A11`, zero English pivot across English, Sinhala, Tamil, and unseen scripts).

use std::collections::{BTreeMap, BTreeSet};

use hbllm_hcir_codec::{lower_with_lexicon, LexicalIndex, MeaningWithSenses};
use hbllm_hcir_vm::{CognitiveStatus, EpistemicSupport, ResponseClaim, ResponsePlan};
use serde::{Deserialize, Serialize};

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

/// Persistent multilingual dialogue state preserving homonym ambiguity & corrections.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct DialogueState {
    pub active_language: Option<String>,
    pub turns: Vec<String>,
    pub corrections: BTreeMap<String, String>,
    pub unresolved_ambiguities: Vec<String>,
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
        for (tok, senses) in mws.ir.tokens.iter().zip(mws.token_senses.iter()) {
            if senses.len() > 1 {
                self.unresolved_ambiguities.push(tok.surface.clone());
            }
        }
        mws
    }

    pub fn record_correction(&mut self, claim_id: &str, corrected_text: &str) {
        self.corrections
            .insert(claim_id.to_string(), corrected_text.to_string());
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
                let text = dialogue
                    .corrections
                    .get(&c.claim_id)
                    .cloned()
                    .unwrap_or_else(|| format!("{} {} {}", c.subject, c.relation, c.object));
                ResponseClaim {
                    text,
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
