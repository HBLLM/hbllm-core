//! Pure-Rust, language-blind discourse salience, multilingual lexicon index,
//! and profile-parameterized declarative clause extractor (zero hardcoded English verb lists).

use std::collections::{BTreeMap, BTreeSet};

use hbllm_hcir_codec::LanguageProfileDoc;
use serde::{Deserialize, Serialize};

/// Salience-decaying discourse entity tracker for language-blind referent resolution.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DiscourseStructure {
    salience: BTreeMap<String, f64>,
    turn_index: u64,
    decay: f64,
    last_mentioned: Vec<String>,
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

/// Script-agnostic multilingual lexicon index mapping `(lang, surface)` -> concept IDs & hypernyms.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MultilingualLexiconIndex {
    forms: BTreeMap<(String, String), BTreeSet<String>>,
    hypernyms: BTreeMap<String, BTreeSet<String>>,
}

impl MultilingualLexiconIndex {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn bind_form(&mut self, lang: &str, surface: &str, concept_id: &str) {
        let key = (
            lang.trim().to_ascii_lowercase(),
            surface.trim().to_lowercase(),
        );
        self.forms
            .entry(key)
            .or_default()
            .insert(concept_id.to_string());
    }

    pub fn bind_hypernym(&mut self, child_concept: &str, parent_concept: &str) {
        self.hypernyms
            .entry(child_concept.to_string())
            .or_default()
            .insert(parent_concept.to_string());
    }

    pub fn lookup(&self, lang: &str, surface: &str) -> Vec<String> {
        let key = (
            lang.trim().to_ascii_lowercase(),
            surface.trim().to_lowercase(),
        );
        self.forms
            .get(&key)
            .map(|s| s.iter().cloned().collect())
            .unwrap_or_default()
    }

    /// Transitive hypernym closure with cycle guard.
    pub fn hypernym_closure(&self, concept_id: &str) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        let mut stack: Vec<String> = self
            .hypernyms
            .get(concept_id)
            .map(|s| s.iter().cloned().collect())
            .unwrap_or_default();
        while let Some(cur) = stack.pop() {
            if cur == concept_id || !out.insert(cur.clone()) {
                continue;
            }
            if let Some(parents) = self.hypernyms.get(&cur) {
                stack.extend(parents.iter().cloned());
            }
        }
        out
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

/// Unified pure-Rust declarative language runtime combining discourse salience,
/// script-agnostic lexicon lookup, and profile-backed clause extraction.
#[derive(Clone, Debug, Default)]
pub struct LanguageRuntime {
    pub discourse: DiscourseStructure,
    pub lexicon: MultilingualLexiconIndex,
}

impl LanguageRuntime {
    pub fn new(salience_decay: f64) -> Self {
        Self {
            discourse: DiscourseStructure::new(salience_decay),
            lexicon: MultilingualLexiconIndex::new(),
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
            self.discourse
                .observe_turn(&[f.subject.as_str(), f.object.as_str()]);
        }
        facts
    }
}
