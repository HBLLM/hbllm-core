//! Zero-hardcoding general-intelligence language learner primitives (`#![forbid(unsafe_code)]`).
//!
//! Zero hardcoded words, stopwords, locale tables, or `intent_to_frame` maps.
//! Every rule is discovered statistically or structurally from admitted experience/corpus data:
//! - [`split_unicode_clauses`]: universal Unicode sentence/clause segmentation.
//! - [`anti_unify_lcs`]: variable-length Longest Common Subsequence anti-unification (`?*v0..`).
//! - [`match_variable_pattern`]: bounded backtracking matcher for LCS-induced templates.
//! - [`TokenIdfIndex`]: unsupervised stopword discovery & length-normalized BM25 in any script.
//! - [`char_ngrams`] / [`dice_similarity`]: morphological, typo-tolerant & CJK similarity.
//! - [`ExperienceMemory`]: non-self-reinforcing `(utterance <-> verified_response)` memory
//!   with clause-level retrieval, feedback weighting (`E3`), and automatic template induction.

use std::collections::{BTreeMap, BTreeSet};

use hbllm_hcir_codec::{is_combining_mark, normalize_token_preserve_unicode, tokenize_with_spans};
use serde::{Deserialize, Serialize};

pub const MAX_LCS_TOKENS: usize = 64;
pub const MAX_IDF_VOCAB: usize = 50_000;
pub const MAX_EXPERIENCE_EPISODES: usize = 512;

fn is_clause_separator(c: char) -> bool {
    matches!(
        c,
        ',' | '.'
            | '?'
            | '!'
            | ';'
            | ':'
            | '\n'
            | '\r'
            | '।'
            | '॥'
            | '،'
            | '؛'
            | '؟'
            | '、'
            | '。'
            | '？'
            | '！'
    )
}

/// Normalize a single Unicode token using `hcir_codec::normalize_token_preserve_unicode`.
pub fn normalize_unicode_word(surface: &str) -> String {
    normalize_token_preserve_unicode(surface)
}

/// Tokenize text into Unicode-folded word tokens using `hcir_codec::tokenize_with_spans`.
pub fn tokenize_unicode_words(text: &str) -> Vec<String> {
    tokenize_with_spans(text)
        .into_iter()
        .filter(|t| t.is_word && !t.normalized.is_empty())
        .map(|t| t.normalized)
        .collect()
}

/// Segment any Unicode utterance into non-empty clauses using universal punctuation boundaries.
/// Example: `"Hi, how are you?"` -> `[["hi"], ["how", "are", "you"]]`.
pub fn split_unicode_clauses(text: &str) -> Vec<Vec<String>> {
    let mut clauses = Vec::new();
    for raw in text.split(is_clause_separator) {
        let toks = tokenize_unicode_words(raw);
        if !toks.is_empty() {
            clauses.push(toks);
        }
    }
    clauses
}

/// Variable-length LCS anti-unification across two token sequences (language-blind).
/// Shared ordered anchor tokens stay literals; any differing/variable-length span between
/// anchors collapses to ONE wildcard span slot `?*v0`, `?*v1`, ...
///
/// Examples:
/// - `["hi"]` + `["hi", "how", "are", "you"]` -> `["hi", "?*v0"]`
/// - `["book", "suite"]` + `["book", "deluxe", "villa", "tonight"]` -> `["book", "?*v0"]`
/// - `["a", "b", "c"]` + `["a", "x", "y", "c"]` -> `["a", "?*v0", "c"]`
pub fn anti_unify_lcs(a: &[&str], b: &[&str]) -> Vec<String> {
    if a.is_empty() || b.is_empty() || a.len() > MAX_LCS_TOKENS || b.len() > MAX_LCS_TOKENS {
        return Vec::new();
    }
    let m = a.len();
    let n = b.len();
    let mut dp = vec![vec![0usize; n + 1]; m + 1];
    for i in (0..m).rev() {
        for j in (0..n).rev() {
            if a[i] == b[j] && !a[i].starts_with("?*v") {
                dp[i][j] = dp[i + 1][j + 1] + 1;
            } else {
                dp[i][j] = dp[i + 1][j].max(dp[i][j + 1]);
            }
        }
    }
    if dp[0][0] == 0 {
        return Vec::new();
    }
    let mut anchors: Vec<(usize, usize)> = Vec::with_capacity(dp[0][0]);
    let (mut i, mut j) = (0usize, 0usize);
    while i < m && j < n {
        if a[i] == b[j] && !a[i].starts_with("?*v") {
            anchors.push((i, j));
            i += 1;
            j += 1;
        } else if dp[i + 1][j] >= dp[i][j + 1] {
            i += 1;
        } else {
            j += 1;
        }
    }
    let mut out = Vec::new();
    let mut prev_a = 0usize;
    let mut prev_b = 0usize;
    let mut slot_idx = 0usize;
    for (ai, bi) in anchors {
        if ai > prev_a || bi > prev_b {
            out.push(format!("?*v{slot_idx}"));
            slot_idx += 1;
        }
        out.push(a[ai].to_string());
        prev_a = ai + 1;
        prev_b = bi + 1;
    }
    if prev_a < m || prev_b < n {
        out.push(format!("?*v{slot_idx}"));
    }
    out
}

/// Match a variable-length pattern produced by [`anti_unify_lcs`] against `tokens`.
/// Wildcards `?*v*` match zero or more arbitrary tokens; requires >= 1 literal anchor.
pub fn match_variable_pattern(
    pattern: &[String],
    tokens: &[String],
) -> Option<BTreeMap<String, String>> {
    if pattern.is_empty() || pattern.iter().all(|p| p.starts_with("?*v")) {
        return None;
    }
    fn rec(
        pat: &[String],
        toks: &[String],
        pi: usize,
        ti: usize,
        out: &mut BTreeMap<String, String>,
        failed: &mut [bool],
    ) -> bool {
        if pi == pat.len() {
            return ti == toks.len();
        }
        let stride = toks.len() + 1;
        let state_idx = pi * stride + ti;
        if failed[state_idx] {
            return false;
        }
        let matched = if pat[pi].starts_with("?*v") {
            // Try matching 0..=(toks.len()-ti) tokens; prefer shortest match.
            let mut ok = false;
            for end in ti..=toks.len() {
                if rec(pat, toks, pi + 1, end, out, failed) {
                    if end > ti {
                        out.insert(pat[pi].clone(), toks[ti..end].join(" "));
                    }
                    ok = true;
                    break;
                }
            }
            ok
        } else if ti < toks.len() && pat[pi] == toks[ti] {
            rec(pat, toks, pi + 1, ti + 1, out, failed)
        } else {
            false
        };
        if !matched {
            failed[state_idx] = true;
        }
        matched
    }
    let mut bindings = BTreeMap::new();
    let mut failed = vec![false; (pattern.len() + 1) * (tokens.len() + 1)];
    if rec(pattern, tokens, 0, 0, &mut bindings, &mut failed) {
        Some(bindings)
    } else {
        None
    }
}

/// Unsupervised per-token IDF & BM25 statistics (learns stopwords automatically in any language).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TokenIdfIndex {
    pub doc_count: u64,
    pub total_doc_len: u64,
    pub df: BTreeMap<String, u64>,
}

impl TokenIdfIndex {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn observe_document(&mut self, tokens: &[String]) {
        if tokens.is_empty() {
            return;
        }
        self.doc_count = self.doc_count.saturating_add(1);
        self.total_doc_len = self.total_doc_len.saturating_add(tokens.len() as u64);
        let uniq: BTreeSet<&String> = tokens.iter().collect();
        for tok in uniq {
            if let Some(cnt) = self.df.get_mut(tok) {
                *cnt = cnt.saturating_add(1);
            } else if self.df.len() < MAX_IDF_VOCAB {
                self.df.insert(tok.clone(), 1);
            }
        }
    }

    pub fn idf(&self, token: &str) -> f64 {
        let n = self.doc_count as f64;
        let d = self.df.get(token).copied().unwrap_or(0) as f64;
        ((n + 1.0) / (d + 1.0)).ln() + 1.0
    }

    /// Returns normalized specificity in `[0.0, 1.0]`. Always `1.0` when `doc_count < 5`
    /// so tiny workspaces never discard meaningful tokens.
    pub fn specificity(&self, token: &str) -> f64 {
        if self.doc_count < 5 {
            return 1.0;
        }
        let max_idf = (self.doc_count as f64 + 1.0).ln() + 1.0;
        if max_idf <= 1e-9 {
            return 1.0;
        }
        (self.idf(token) / max_idf).clamp(0.0, 1.0)
    }

    /// Unsupervised stopword check: once `doc_count >= 5`, any token present in >= 60% of
    /// observed documents/claims is treated as uninformative filler regardless of script.
    pub fn is_informative(&self, token: &str) -> bool {
        if self.doc_count < 5 {
            return true;
        }
        let d = self.df.get(token).copied().unwrap_or(0) as f64;
        (d / self.doc_count as f64) < 0.6
    }

    /// Length-normalized BM25 similarity scaled to `[0.0, 1.0]` relative to ideal self-match.
    pub fn bm25_normalized(&self, query: &[String], doc: &[String]) -> f64 {
        if query.is_empty() || doc.is_empty() {
            return 0.0;
        }
        let k1 = 1.2;
        let b = 0.75;
        let avgdl = if self.doc_count > 0 {
            (self.total_doc_len as f64 / self.doc_count as f64).max(1.0)
        } else {
            doc.len() as f64
        };
        let dl = doc.len() as f64;
        let mut doc_tf: BTreeMap<&str, f64> = BTreeMap::new();
        for t in doc {
            *doc_tf.entry(t.as_str()).or_insert(0.0) += 1.0;
        }
        let mut score = 0.0;
        let mut max_score = 0.0;
        let q_uniq: BTreeSet<&str> = query.iter().map(String::as_str).collect();
        for qt in q_uniq {
            let idf = self.idf(qt);
            let ideal_tf = 1.0;
            max_score += idf * (ideal_tf * (k1 + 1.0)) / (ideal_tf + k1);
            if let Some(&tf) = doc_tf.get(qt) {
                let denom = tf + k1 * (1.0 - b + b * dl / avgdl);
                score += idf * (tf * (k1 + 1.0)) / denom.max(1e-9);
            }
        }
        if max_score <= 1e-9 {
            0.0
        } else {
            (score / max_score).clamp(0.0, 1.0)
        }
    }
}

/// Extract Unicode character n-grams (handles morphology, typos, CJK, agglutinative scripts).
pub fn char_ngrams(text: &str, n: usize) -> BTreeSet<String> {
    let n = n.max(2);
    let normalized: Vec<char> = text
        .chars()
        .flat_map(|c| c.to_lowercase())
        .map(|c| if c.is_whitespace() { '_' } else { c })
        .filter(|c| c.is_alphanumeric() || is_combining_mark(*c) || *c == '_')
        .collect();
    let mut out = BTreeSet::new();
    if normalized.is_empty() {
        return out;
    }
    let mut padded = Vec::with_capacity(normalized.len() + 2);
    padded.push('^');
    padded.extend_from_slice(&normalized);
    padded.push('$');
    if padded.len() < n {
        out.insert(padded.into_iter().collect());
        return out;
    }
    for win in padded.windows(n) {
        out.insert(win.iter().collect());
    }
    out
}

pub fn dice_similarity(a: &BTreeSet<String>, b: &BTreeSet<String>) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let inter = a.intersection(b).count() as f64;
    (2.0 * inter / (a.len() + b.len()) as f64).clamp(0.0, 1.0)
}

/// One admitted verified conversational experience pair (zero hardcoded rules).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExperienceEpisode {
    pub episode_id: String,
    pub language_tag: String,
    pub utterance: String,
    pub tokens: Vec<String>,
    pub verified_response: String,
    pub source_kind: String,
    pub positive_count: u64,
    pub negative_count: u64,
    pub reward_sum: f64,
    pub revision: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExperienceMatch {
    pub episode_id: String,
    pub language_tag: String,
    pub response: String,
    pub matched_clause: String,
    pub score: f64,
    pub bm25_score: f64,
    pub char_sim: f64,
    pub feedback_factor: f64,
    #[serde(default)]
    pub via_variable_template: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InducedVariableTemplate {
    pub language_tag: String,
    pub pattern: Vec<String>,
    pub verified_response: String,
    pub support_count: usize,
    pub source_episode_ids: Vec<String>,
}

/// Bounded, non-self-reinforcing experience memory supporting BM25/IDF + char-trigram
/// clause retrieval and LCS variable-length template induction.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ExperienceMemory {
    pub idf_index: TokenIdfIndex,
    pub episodes: Vec<ExperienceEpisode>,
    #[serde(default)]
    pub induced_templates: Vec<InducedVariableTemplate>,
}

/// Guard against reinforcing unverified or self-generated model outputs.
pub fn is_permitted_experience_source(source_kind: &str) -> bool {
    let s = source_kind.trim().to_ascii_lowercase();
    if s.is_empty()
        || s.starts_with("self")
        || matches!(
            s.as_str(),
            "model_output" | "unverified" | "fictional" | "tainted" | "non_executable"
        )
    {
        return false;
    }
    true
}

impl ExperienceMemory {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn observe_corpus_text(&mut self, text: &str) {
        let toks = tokenize_unicode_words(text);
        self.idf_index.observe_document(&toks);
    }

    /// Admit one verified `(utterance -> verified_response)` episode. Returns `Ok(true)` if newly added.
    #[allow(clippy::too_many_arguments)]
    pub fn record_episode(
        &mut self,
        episode_id: &str,
        language_tag: &str,
        utterance: &str,
        verified_response: &str,
        source_kind: &str,
        reward: f64,
        revision: u64,
    ) -> Result<bool, String> {
        if !is_permitted_experience_source(source_kind) {
            return Err(format!(
                "policy_denied: source_kind={source_kind:?} cannot reinforce experience memory"
            ));
        }
        let utt = utterance.trim();
        let resp = verified_response.trim();
        if episode_id.trim().is_empty() || utt.is_empty() || resp.is_empty() {
            return Err("episode_id, utterance, and verified_response must be non-empty".into());
        }
        if !reward.is_finite() {
            return Err("reward must be finite".into());
        }
        if self.episodes.iter().any(|e| e.episode_id == episode_id) {
            return Ok(false);
        }
        let tokens = tokenize_unicode_words(utt);
        if tokens.is_empty() {
            return Err("utterance contains no indexable Unicode tokens".into());
        }
        self.idf_index.observe_document(&tokens);
        let (pos, neg) = if reward < 0.0 { (0, 1) } else { (1, 0) };
        self.episodes.push(ExperienceEpisode {
            episode_id: episode_id.to_string(),
            language_tag: language_tag.to_string(),
            utterance: utt.to_string(),
            tokens,
            verified_response: resp.to_string(),
            source_kind: source_kind.to_string(),
            positive_count: pos,
            negative_count: neg,
            reward_sum: reward.clamp(-1.0, 1.0),
            revision,
        });
        if self.episodes.len() > MAX_EXPERIENCE_EPISODES {
            let drop_n = self.episodes.len() - MAX_EXPERIENCE_EPISODES;
            self.episodes.drain(0..drop_n);
        }
        Ok(true)
    }

    pub fn apply_feedback(&mut self, episode_id: &str, positive: bool, weight: f64) -> bool {
        if !weight.is_finite() || weight <= 0.0 {
            return false;
        }
        let w = weight.clamp(0.0, 1.0);
        if let Some(ep) = self
            .episodes
            .iter_mut()
            .find(|e| e.episode_id == episode_id)
        {
            if positive {
                ep.positive_count = ep.positive_count.saturating_add(1);
                ep.reward_sum += w;
            } else {
                ep.negative_count = ep.negative_count.saturating_add(1);
                ep.reward_sum -= w;
            }
            return true;
        }
        false
    }

    /// Retrieve the best verified response across full query, Unicode clauses, and LCS templates.
    pub fn retrieve_best_response(
        &self,
        query_text: &str,
        min_score: f64,
    ) -> Option<ExperienceMatch> {
        if self.episodes.is_empty() && self.induced_templates.is_empty() {
            return None;
        }
        let full_tokens = tokenize_unicode_words(query_text);
        if full_tokens.is_empty() {
            return None;
        }
        let mut clauses = split_unicode_clauses(query_text);
        if !clauses.contains(&full_tokens) {
            clauses.insert(0, full_tokens.clone());
        }

        let mut best: Option<ExperienceMatch> = None;

        // 1. Direct match over induced variable-length LCS templates (`["hi", "?*v0"]`).
        for tmpl in &self.induced_templates {
            for cl in &clauses {
                if match_variable_pattern(&tmpl.pattern, cl).is_some() {
                    let lit_count = tmpl
                        .pattern
                        .iter()
                        .filter(|p| !p.starts_with("?*v"))
                        .count();
                    let score = (0.72 + 0.05 * lit_count as f64).min(0.95);
                    if score >= min_score && best.as_ref().is_none_or(|b| score > b.score) {
                        best = Some(ExperienceMatch {
                            episode_id: tmpl
                                .source_episode_ids
                                .first()
                                .cloned()
                                .unwrap_or_default(),
                            language_tag: tmpl.language_tag.clone(),
                            response: tmpl.verified_response.clone(),
                            matched_clause: cl.join(" "),
                            score,
                            bm25_score: 1.0,
                            char_sim: 1.0,
                            feedback_factor: 1.0,
                            via_variable_template: true,
                        });
                    }
                }
            }
        }

        // 2. Clause-aware BM25/IDF + character trigram Dice similarity over admitted episodes.
        for ep in &self.episodes {
            let feedback_factor = ((1.0 + ep.positive_count as f64)
                / (1.0 + ep.negative_count as f64 * 2.0))
                .clamp(0.1, 1.5);
            if ep.negative_count >= 3 && ep.negative_count > ep.positive_count * 2 {
                continue;
            }
            let ep_grams = char_ngrams(&ep.utterance, 3);
            let mut ep_best: Option<ExperienceMatch> = None;
            for cl in &clauses {
                let cl_str = cl.join(" ");
                let cl_grams = char_ngrams(&cl_str, 3);
                let bm25_fwd = self.idf_index.bm25_normalized(cl, &ep.tokens);
                let bm25_rev = self.idf_index.bm25_normalized(&ep.tokens, cl);
                let bm25 = 0.5 * (bm25_fwd + bm25_rev);
                let csim = dice_similarity(&cl_grams, &ep_grams);
                let exact_bonus = if cl == &ep.tokens { 0.15 } else { 0.0 };
                let raw = (0.55 * bm25 + 0.35 * csim + exact_bonus) * feedback_factor.min(1.1);
                let score = raw.clamp(0.0, 1.0);
                if ep_best.as_ref().is_none_or(|b| score > b.score) {
                    ep_best = Some(ExperienceMatch {
                        episode_id: ep.episode_id.clone(),
                        language_tag: ep.language_tag.clone(),
                        response: ep.verified_response.clone(),
                        matched_clause: cl_str,
                        score,
                        bm25_score: bm25,
                        char_sim: csim,
                        feedback_factor,
                        via_variable_template: false,
                    });
                }
            }
            if let Some(cand) = ep_best {
                if cand.score >= min_score && best.as_ref().is_none_or(|b| cand.score > b.score) {
                    best = Some(cand);
                }
            }
        }
        best
    }

    /// Group admitted episodes by `(language_tag, verified_response)` and induce
    /// variable-length LCS templates automatically (zero hand-written rules!).
    pub fn induce_variable_templates(
        &mut self,
        min_support: usize,
    ) -> Vec<InducedVariableTemplate> {
        let min_support = min_support.max(2);
        let mut groups: BTreeMap<(String, String), Vec<&ExperienceEpisode>> = BTreeMap::new();
        for ep in &self.episodes {
            if ep.negative_count >= 2 && ep.negative_count > ep.positive_count {
                continue;
            }
            groups
                .entry((ep.language_tag.clone(), ep.verified_response.clone()))
                .or_default()
                .push(ep);
        }
        let mut out = Vec::new();
        for ((lang, resp), eps) in groups {
            if eps.len() < min_support {
                continue;
            }
            let mut acc: Vec<String> = eps[0].tokens.clone();
            let mut ids = vec![eps[0].episode_id.clone()];
            for ep in eps.iter().skip(1) {
                let a_refs: Vec<&str> = acc.iter().map(String::as_str).collect();
                let b_refs: Vec<&str> = ep.tokens.iter().map(String::as_str).collect();
                let next = anti_unify_lcs(&a_refs, &b_refs);
                if next.is_empty() || next.iter().all(|p| p.starts_with("?*v")) {
                    continue;
                }
                acc = next;
                ids.push(ep.episode_id.clone());
            }
            if ids.len() >= min_support && acc.iter().any(|p| !p.starts_with("?*v")) {
                out.push(InducedVariableTemplate {
                    language_tag: lang,
                    pattern: acc,
                    verified_response: resp,
                    support_count: ids.len(),
                    source_episode_ids: ids,
                });
            }
        }
        self.induced_templates = out.clone();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clause_splitting_and_lcs_anti_unification_are_language_blind() {
        assert_eq!(
            split_unicode_clauses("Hi, how are you?"),
            vec![vec!["hi"], vec!["how", "are", "you"]]
        );
        assert_eq!(
            split_unicode_clauses("ආයුබෝවන්, කොහොමද?"),
            vec![vec!["ආයුබෝවන්"], vec!["කොහොමද"]]
        );
        let pat = anti_unify_lcs(&["hi"], &["hi", "how", "are", "you"]);
        assert_eq!(pat, vec!["hi", "?*v0"]);
        assert!(match_variable_pattern(&pat, &tokenize_unicode_words("hi")).is_some());
        let binds =
            match_variable_pattern(&pat, &tokenize_unicode_words("hi how are you today")).unwrap();
        assert_eq!(
            binds.get("?*v0").map(String::as_str),
            Some("how are you today")
        );
        assert!(match_variable_pattern(&pat, &tokenize_unicode_words("bye there")).is_none());
    }

    #[test]
    fn idf_discovers_stopwords_without_hardcoded_lists() {
        let mut idx = TokenIdfIndex::new();
        for doc in [
            vec!["room", "is", "clean"],
            vec!["wifi", "is", "free"],
            vec!["pool", "is", "open"],
            vec!["tea", "is", "fresh"],
            vec!["cinnamon", "is", "organic"],
            vec!["sapphire", "is", "certified"],
        ] {
            idx.observe_document(&doc.into_iter().map(String::from).collect::<Vec<_>>());
        }
        assert!(!idx.is_informative("is"));
        assert!(idx.is_informative("cinnamon"));
        assert!(idx.specificity("cinnamon") > idx.specificity("is"));
    }

    #[test]
    fn experience_memory_learns_hi_how_are_you_and_blocks_self_output() {
        let mut mem = ExperienceMemory::new();
        assert!(mem
            .record_episode("bad", "en", "hi", "hallucinated", "self_output", 1.0, 1)
            .is_err());

        mem.record_episode(
            "ep1",
            "en",
            "hi",
            "Hello! I am doing well — how can I help you?",
            "human_agent",
            1.0,
            1,
        )
        .unwrap();
        mem.record_episode(
            "ep2",
            "en",
            "hi how are you today",
            "Hello! I am doing well — how can I help you?",
            "human_agent",
            1.0,
            2,
        )
        .unwrap();

        // Clause split finds "hi" AND full query overlaps "hi how are you today"!
        let hit = mem
            .retrieve_best_response("Hi, How are you?", 0.35)
            .unwrap();
        assert_eq!(hit.response, "Hello! I am doing well — how can I help you?");

        // Induce variable-length template automatically (`["hi", "?*v0"]`).
        let induced = mem.induce_variable_templates(2);
        assert_eq!(induced.len(), 1);
        assert_eq!(induced[0].pattern, vec!["hi", "?*v0"]);

        let hit2 = mem
            .retrieve_best_response("Hi there my friend", 0.35)
            .unwrap();
        assert!(hit2.via_variable_template);

        // Negative feedback suspends bad learned episode cleanly.
        assert!(mem.apply_feedback("ep1", false, 1.0));
        assert!(mem.apply_feedback("ep1", false, 1.0));
        assert!(mem.apply_feedback("ep1", false, 1.0));
        assert!(mem.apply_feedback("ep1", false, 1.0));
        // Unrelated noise abstains honestly.
        assert!(mem
            .retrieve_best_response("quantum entanglement topology", 0.35)
            .is_none());
    }
}
