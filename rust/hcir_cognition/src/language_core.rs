//! Pure-Rust, language-blind discourse salience and profile-parameterized declarative
//! clause extraction (zero hardcoded English verb lists).
//!
//! Lexicon storage reuses the single canonical `hbllm_hcir_codec::LexicalIndex`
//! (homonyms, lifecycle status, cycle checks, deterministic ordering, audit log).
//! Dialogue persistence reuses the single canonical `crate::language::DialogueState`.

use std::collections::{BTreeMap, BTreeSet};

use hbllm_hcir_codec::{LanguageProfileDoc, LexicalIndex};
use serde::{Deserialize, Serialize};

use crate::language::DialogueState;

fn default_salience_decay() -> f64 {
    0.7
}

/// Salience-decaying discourse entity tracker for language-blind referent resolution.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DiscourseStructure {
    #[serde(default)]
    salience: BTreeMap<String, f64>,
    #[serde(default)]
    turn_index: u64,
    #[serde(default = "default_salience_decay")]
    decay: f64,
    #[serde(default)]
    last_mentioned: Vec<String>,
}

impl Default for DiscourseStructure {
    fn default() -> Self {
        Self::new(default_salience_decay())
    }
}

impl DiscourseStructure {
    pub fn new(decay: f64) -> Self {
        Self {
            salience: BTreeMap::new(),
            turn_index: 0,
            decay: decay.clamp(0.1, 0.99),
            last_mentioned: Vec::new(),
        }
    }

    /// Advance one discourse turn, decaying prior entities and boosting newly mentioned ones.
    pub fn observe_turn(&mut self, entities: &[&str]) {
        self.turn_index += 1;
        for v in self.salience.values_mut() {
            *v *= self.decay;
        }
        self.last_mentioned.clear();
        for &e in entities {
            if !e.trim().is_empty() {
                *self.salience.entry(e.to_string()).or_insert(0.0) += 1.0;
                if !self.last_mentioned.iter().any(|x| x == e) {
                    self.last_mentioned.push(e.to_string());
                }
            }
        }
        self.salience.retain(|_, &mut v| v >= 1e-3);
    }

    /// Return the highest-salience active entity (deterministic tie-break by name).
    pub fn resolve_salient_referent(&self) -> Option<&str> {
        self.salience
            .iter()
            .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(a.0)))
            .map(|(k, _)| k.as_str())
    }

    pub fn salience_of(&self, entity: &str) -> f64 {
        self.salience.get(entity).copied().unwrap_or(0.0)
    }

    pub fn turn_index(&self) -> u64 {
        self.turn_index
    }
}

/// Declarative triple extracted from text strictly via caller-supplied profile markers.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ExtractedClauseFact {
    pub subject: String,
    pub relation: String,
    pub object: String,
    pub lang: String,
}

/// Extract `(subject, relation, object)` facts using declarative `relation_markers`
/// from a caller-provided `(relation_name, marker_phrase)` list plus `LanguageProfileDoc`
/// stripping — zero hardcoded language keywords in Rust core.
pub fn extract_declarative_clauses(
    text: &str,
    profile: &LanguageProfileDoc,
    relation_markers: &[(&str, &str)],
) -> Vec<ExtractedClauseFact> {
    let mut facts = Vec::new();
    for raw_clause in text.split(['.', '!', '?', ';', '\n']) {
        let cleaned = profile.strip_polite_wrappers(raw_clause.trim());
        let trimmed = cleaned.trim();
        if trimmed.is_empty() {
            continue;
        }
        let lower = trimmed.to_lowercase();
        for &(rel_name, marker) in relation_markers {
            let pat = format!(" {} ", marker.trim().to_lowercase());
            if let Some(pos) = lower.find(&pat) {
                let subj = lower[..pos].trim();
                let obj = lower[pos + pat.len()..].trim();
                if !subj.is_empty() && !obj.is_empty() {
                    facts.push(ExtractedClauseFact {
                        subject: subj.to_string(),
                        relation: rel_name.to_string(),
                        object: obj.to_string(),
                        lang: profile.iso_code.clone(),
                    });
                    break;
                }
            }
        }
    }
    facts
}

/// Expand tokens using declarative adposition equivalence groups from a `LanguageProfileDoc`.
/// Strictly language-blind: zero hardcoded words in Rust core.
pub fn expand_tokens_with_profile_synonyms(
    tokens: &[&str],
    profile: &LanguageProfileDoc,
) -> BTreeSet<String> {
    let mut expanded = BTreeSet::new();
    for &tok in tokens {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        expanded.insert(t.to_lowercase());
        for syn in profile.adposition_synonyms(t) {
            expanded.insert(syn.to_lowercase());
        }
    }
    expanded
}

/// Thin coordinator pairing the canonical [`DialogueState`] and canonical [`LexicalIndex`]
/// with declarative profile-backed clause extraction (zero duplicate stores).
#[derive(Clone, Debug, Default)]
pub struct LanguageRuntime {
    pub dialogue: DialogueState,
    pub lexicon: LexicalIndex,
}

impl LanguageRuntime {
    pub fn new(salience_decay: f64) -> Self {
        let mut dialogue = DialogueState::new();
        dialogue.discourse = DiscourseStructure::new(salience_decay);
        Self {
            dialogue,
            lexicon: LexicalIndex::new(),
        }
    }

    pub fn ingest_declarative_text(
        &mut self,
        text: &str,
        profile: &LanguageProfileDoc,
        relation_markers: &[(&str, &str)],
    ) -> Vec<ExtractedClauseFact> {
        let facts = extract_declarative_clauses(text, profile, relation_markers);
        for f in &facts {
            self.dialogue
                .discourse
                .observe_turn(&[f.subject.as_str(), f.object.as_str()]);
        }
        facts
    }
}
