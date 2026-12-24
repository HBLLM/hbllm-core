//! HBLLM Concept Extractor — fast keyword extraction and topic clustering.
//!
//! Provides:
//! - Batch keyword extraction with stopword filtering
//! - Keyword frequency counting across documents
//! - Co-occurrence clustering
//! - Rule extraction from query patterns

pub mod constructions;
pub mod propositions;

use regex::Regex;
use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

static WORD_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\b[a-z]{3,}\b").unwrap());

static STOPWORDS: LazyLock<HashSet<&'static str>> = LazyLock::new(|| {
    [
        "the", "a", "an", "is", "are", "was", "were", "and", "or", "but", "to", "in", "of", "for",
        "on", "with", "it", "this", "that", "be", "how", "what", "why", "when", "can", "do",
        "does", "did", "will", "would", "should", "could", "have", "has", "had", "not", "my", "i",
    ]
    .into_iter()
    .collect()
});

// ── Keyword Extraction ──────────────────────────────────────────────────────

pub fn extract_keywords(text: &str) -> HashSet<String> {
    WORD_RE
        .find_iter(&text.to_lowercase())
        .map(|m| m.as_str().to_string())
        .filter(|w| !STOPWORDS.contains(w.as_str()))
        .collect()
}

pub fn count_keywords_batch(texts: &[String]) -> HashMap<String, usize> {
    let mut freq: HashMap<String, usize> = HashMap::new();
    for text in texts {
        let unique = extract_keywords(text);
        for kw in unique {
            *freq.entry(kw).or_insert(0) += 1;
        }
    }
    freq
}

// ── Clustering ──────────────────────────────────────────────────────────────

/// Cluster queries by co-occurring significant keywords.
/// Returns Vec<(keywords, matching_query_indices)>.
pub fn cluster_queries(
    queries: &[String],
    min_frequency: usize,
    min_keyword_count: usize,
) -> Vec<(Vec<String>, Vec<usize>)> {
    let keyword_freq = count_keywords_batch(queries);

    // Significant keywords
    let significant: HashSet<&String> = keyword_freq
        .iter()
        .filter(|(_, &v)| v >= min_frequency)
        .map(|(k, _)| k)
        .collect();

    // Group queries by their significant keyword sets
    let mut clusters: HashMap<Vec<String>, Vec<usize>> = HashMap::new();

    for (i, query) in queries.iter().enumerate() {
        let words = extract_keywords(query);
        let mut matched: Vec<String> = words
            .iter()
            .filter(|w| significant.contains(w))
            .cloned()
            .collect();

        if matched.len() >= min_keyword_count {
            matched.sort();
            matched.truncate(5);
            clusters.entry(matched).or_default().push(i);
        }
    }

    let mut result: Vec<(Vec<String>, Vec<usize>)> = clusters.into_iter().collect();
    result.sort_by_key(|item| Reverse(item.1.len()));
    result
}

// ── Rule Extraction ─────────────────────────────────────────────────────────

pub fn extract_rules(queries: &[String]) -> Vec<String> {
    let mut rules = Vec::new();
    let len = queries.len();
    if len == 0 {
        return rules;
    }

    let question_count = queries.iter().filter(|q| q.contains('?')).count();
    if question_count as f64 > len as f64 * 0.7 {
        rules.push("Users frequently ask questions about this topic".to_string());
    }

    let howto_count = queries
        .iter()
        .filter(|q| q.to_lowercase().contains("how"))
        .count();
    if howto_count as f64 > len as f64 * 0.3 {
        rules.push("Topic requires procedural/how-to knowledge".to_string());
    }

    let error_words = ["error", "fix", "bug", "issue", "problem"];
    let error_count = queries
        .iter()
        .filter(|q| {
            let lower = q.to_lowercase();
            error_words.iter().any(|w| lower.contains(w))
        })
        .count();
    if error_count as f64 > len as f64 * 0.3 {
        rules.push("Topic is frequently related to troubleshooting".to_string());
    }

    rules
}

// ── Python Bindings ─────────────────────────────────────────────────────────

#[cfg(feature = "python")]
mod python {
    use super::{
        cluster_queries, constructions, count_keywords_batch, extract_keywords, extract_rules,
        propositions,
    };
    use pyo3::prelude::*;
    use std::collections::HashMap;

    type PropTuple = (
        String,
        String,
        String,
        String,
        bool,
        Vec<(String, String)>,
        usize,
        usize,
    );

    type TemplateMatchTuple = (String, f64, bool, Vec<(String, String)>);
    type BoundedMatchStatsTuple = (bool, String, usize, usize, usize, usize, bool);

    /// Count keyword frequencies across a batch of texts.
    /// Returns dict[str, int] of keyword → frequency.
    #[pyfunction]
    fn batch_keyword_count(texts: Vec<String>) -> HashMap<String, usize> {
        count_keywords_batch(&texts)
    }

    /// Cluster queries by co-occurring keywords.
    /// Returns list of (keywords, query_indices) tuples.
    #[pyfunction]
    #[pyo3(signature = (queries, min_frequency=3, min_keyword_count=2))]
    fn cluster_by_keywords(
        queries: Vec<String>,
        min_frequency: usize,
        min_keyword_count: usize,
    ) -> Vec<(Vec<String>, Vec<usize>)> {
        cluster_queries(&queries, min_frequency, min_keyword_count)
    }

    /// Extract generalized rules from a set of queries.
    #[pyfunction]
    fn extract_query_rules(queries: Vec<String>) -> Vec<String> {
        extract_rules(&queries)
    }

    /// Extract keywords from a single text (with stopword removal).
    #[pyfunction]
    fn extract_text_keywords(text: &str) -> Vec<String> {
        extract_keywords(text).into_iter().collect()
    }

    /// Extract structured propositions from one document in Rust.
    #[pyfunction]
    #[pyo3(signature = (text, include_extended=true, max_len=600))]
    fn extract_propositions_text(
        py: Python<'_>,
        text: &str,
        include_extended: bool,
        max_len: usize,
    ) -> Vec<PropTuple> {
        py.allow_threads(|| {
            propositions::extract_propositions_doc(text, include_extended, max_len)
                .into_iter()
                .map(|p| {
                    (
                        p.subject,
                        p.relation,
                        p.obj,
                        p.sentence,
                        p.polarity,
                        p.modifiers,
                        p.paragraph_idx,
                        p.sentence_idx,
                    )
                })
                .collect()
        })
    }

    /// Extract structured propositions from a batch of `(doc_id, text)` items in parallel via Rayon.
    #[pyfunction]
    #[pyo3(signature = (docs, include_extended=true, max_len=600))]
    fn extract_propositions_batch(
        py: Python<'_>,
        docs: Vec<(String, String)>,
        include_extended: bool,
        max_len: usize,
    ) -> Vec<Vec<PropTuple>> {
        py.allow_threads(move || {
            let borrowed: Vec<(&str, &str)> = docs
                .iter()
                .map(|(did, txt)| (did.as_str(), txt.as_str()))
                .collect();
            propositions::extract_propositions_parallel(&borrowed, include_extended, max_len)
                .into_iter()
                .map(|items| {
                    items
                        .into_iter()
                        .map(|p| {
                            (
                                p.subject,
                                p.relation,
                                p.obj,
                                p.sentence,
                                p.polarity,
                                p.modifiers,
                                p.paragraph_idx,
                                p.sentence_idx,
                            )
                        })
                        .collect()
                })
                .collect()
        })
    }

    /// Match an utterance against word-blind construction templates without holding the GIL.
    #[pyfunction]
    #[pyo3(signature = (utterance, templates, min_score=0.55))]
    fn match_construction_templates(
        py: Python<'_>,
        utterance: &str,
        templates: Vec<(String, String, Vec<String>, f64)>,
        min_score: f64,
    ) -> Vec<TemplateMatchTuple> {
        let utt = utterance.to_string();
        py.allow_threads(move || {
            constructions::match_construction_templates(&utt, &templates, min_score)
        })
    }

    /// Bounded matcher returning `(matches, (budget_exceeded, reason, steps_used, templates_evaluated, truncated_templates, rejected_duplicate_slot_templates, truncated_tokens))`.
    #[pyfunction]
    #[pyo3(signature = (
        utterance,
        templates,
        min_score=0.55,
        max_input_bytes=32768,
        max_tokens=128,
        max_template_parts=32,
        max_slots=8,
        max_templates=1000,
        max_steps=4096
    ))]
    #[allow(clippy::too_many_arguments)]
    fn match_construction_templates_bounded(
        py: Python<'_>,
        utterance: &str,
        templates: Vec<(String, String, Vec<String>, f64)>,
        min_score: f64,
        max_input_bytes: usize,
        max_tokens: usize,
        max_template_parts: usize,
        max_slots: usize,
        max_templates: usize,
        max_steps: usize,
    ) -> (Vec<TemplateMatchTuple>, BoundedMatchStatsTuple) {
        let utt = utterance.to_string();
        let budget = constructions::MatchBudget {
            max_input_bytes,
            max_tokens,
            max_template_parts,
            max_slots,
            max_templates,
            max_steps,
            ..constructions::MatchBudget::default()
        };
        py.allow_threads(move || {
            let (matches, st) = constructions::match_construction_templates_bounded(
                &utt, &templates, min_score, budget,
            );
            (
                matches,
                (
                    st.budget_exceeded,
                    st.reason,
                    st.steps_used,
                    st.templates_evaluated,
                    st.truncated_templates,
                    st.rejected_duplicate_slot_templates,
                    st.truncated_tokens,
                ),
            )
        })
    }

    /// Induce literal and `{slot}` construction pairs from raw `(input, reply)` turns without the GIL.
    #[pyfunction]
    #[pyo3(signature = (pairs, min_support=2))]
    fn anti_unify_surface_pairs(
        py: Python<'_>,
        pairs: Vec<(String, String)>,
        min_support: usize,
    ) -> Vec<(String, Vec<String>, usize)> {
        py.allow_threads(move || constructions::anti_unify_surface_pairs(&pairs, min_support))
    }

    #[pymodule]
    fn hbllm_concept_extract(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(batch_keyword_count, m)?)?;
        m.add_function(wrap_pyfunction!(cluster_by_keywords, m)?)?;
        m.add_function(wrap_pyfunction!(extract_query_rules, m)?)?;
        m.add_function(wrap_pyfunction!(extract_text_keywords, m)?)?;
        m.add_function(wrap_pyfunction!(extract_propositions_text, m)?)?;
        m.add_function(wrap_pyfunction!(extract_propositions_batch, m)?)?;
        m.add_function(wrap_pyfunction!(match_construction_templates, m)?)?;
        m.add_function(wrap_pyfunction!(match_construction_templates_bounded, m)?)?;
        m.add_function(wrap_pyfunction!(anti_unify_surface_pairs, m)?)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extract_keywords_filters_stopwords() {
        let kw = extract_keywords("the cat and the dog");
        assert!(kw.contains("cat"));
        assert!(kw.contains("dog"));
        assert!(!kw.contains("the"));
        assert!(!kw.contains("and"));
    }

    #[test]
    fn test_extract_keywords_lowercase() {
        let kw = extract_keywords("Rust Programming Language");
        assert!(kw.contains("rust"));
        assert!(kw.contains("programming"));
        assert!(kw.contains("language"));
    }

    #[test]
    fn test_extract_keywords_short_words_filtered() {
        let kw = extract_keywords("go is ok");
        // "go", "is", "ok" are all <=2 chars or stopwords → all filtered by regex [a-z]{3,}
        assert!(kw.is_empty());
    }

    #[test]
    fn test_count_keywords_batch() {
        let texts = vec![
            "rust programming".to_string(),
            "rust performance".to_string(),
            "python programming".to_string(),
        ];
        let freq = count_keywords_batch(&texts);
        assert_eq!(freq.get("rust"), Some(&2));
        assert_eq!(freq.get("programming"), Some(&2));
        assert_eq!(freq.get("performance"), Some(&1));
        assert_eq!(freq.get("python"), Some(&1));
    }

    #[test]
    fn test_cluster_queries_groups() {
        let queries: Vec<String> = (0..5)
            .map(|_| "rust async programming".to_string())
            .chain((0..5).map(|_| "python web framework".to_string()))
            .collect();
        let clusters = cluster_queries(&queries, 3, 2);
        assert!(!clusters.is_empty());
    }

    #[test]
    fn test_cluster_queries_min_frequency() {
        let queries = vec![
            "unique rare keyword".to_string(),
            "another unique query".to_string(),
        ];
        // min_frequency=5 means no keyword appears enough
        let clusters = cluster_queries(&queries, 5, 1);
        assert!(clusters.is_empty());
    }

    #[test]
    fn test_extract_rules_questions() {
        let queries: Vec<String> = (0..10)
            .map(|i| format!("how do I fix issue {}?", i))
            .collect();
        let rules = extract_rules(&queries);
        assert!(rules.iter().any(|r| r.contains("questions")));
    }

    #[test]
    fn test_extract_rules_howto() {
        let queries: Vec<String> = (0..5)
            .map(|i| format!("how to configure setting {}", i))
            .chain(std::iter::once("what is rust?".to_string()))
            .collect();
        let rules = extract_rules(&queries);
        assert!(rules.iter().any(|r| r.contains("procedural")));
    }

    #[test]
    fn test_extract_rules_errors() {
        let queries: Vec<String> = (0..5)
            .map(|i| format!("fix error {} in production", i))
            .collect();
        let rules = extract_rules(&queries);
        assert!(rules.iter().any(|r| r.contains("troubleshooting")));
    }

    #[test]
    fn test_extract_rules_empty() {
        let rules = extract_rules(&[]);
        assert!(rules.is_empty());
    }
}
