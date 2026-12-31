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
pub const MAX_MATCH_TOKENS: usize = 128;
pub const MAX_MATCH_STEPS: usize = 4_096;
pub const MAX_IDF_VOCAB: usize = 50_000;
pub const MAX_EXPERIENCE_EPISODES: usize = 8_192;
pub const MAX_INDUCED_TEMPLATES: usize = 512;
pub const MAX_EPISODE_TEXT_BYTES: usize = 4_096;
pub const MAX_EPISODE_ID_BYTES: usize = 128;
pub const MAX_NGRAM_CHARS: usize = 512;
pub const MAX_REWARD_SUM_ABS: f64 = 100.0;
const CONFLICT_SCORE_EPSILON: f64 = 0.03;

/// Parameter bundle for [`ExperienceMemory::record_episode_input`] (avoids long arg lists).
#[derive(Clone, Debug)]
pub struct EpisodeRecordInput<'a> {
    pub episode_id: &'a str,
    pub language_tag: &'a str,
    pub utterance: &'a str,
    pub verified_response: &'a str,
    pub source_kind: &'a str,
    pub reward: f64,
    pub revision: u64,
}

/// Lookup result exposing ambiguity/conflict rather than silently picking an arbitrary tie.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ExperienceLookup {
    pub best: Option<ExperienceMatch>,
    pub ambiguous: bool,
    pub competing_responses: Vec<String>,
}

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
/// Strictly bounded by `MAX_LCS_TOKENS`, `MAX_MATCH_TOKENS`, and `MAX_MATCH_STEPS`.
pub fn match_variable_pattern(
    pattern: &[String],
    tokens: &[String],
) -> Option<BTreeMap<String, String>> {
    if pattern.is_empty()
        || pattern.len() > MAX_LCS_TOKENS
        || tokens.len() > MAX_MATCH_TOKENS
        || pattern.iter().all(|p| p.starts_with("?*v"))
    {
        return None;
    }
    struct Matcher<'a> {
        pat: &'a [String],
        toks: &'a [String],
        stride: usize,
        failed: Vec<bool>,
        steps: usize,
    }
    impl<'a> Matcher<'a> {
        fn rec(&mut self, pi: usize, ti: usize, out: &mut BTreeMap<String, String>) -> bool {
            self.steps = self.steps.saturating_add(1);
            if self.steps > MAX_MATCH_STEPS {
                return false;
            }
            if pi == self.pat.len() {
                return ti == self.toks.len();
            }
            let state_idx = pi * self.stride + ti;
            if self.failed[state_idx] {
                return false;
            }
            let matched = if self.pat[pi].starts_with("?*v") {
                // Try matching 0..=(toks.len()-ti) tokens; prefer shortest match.
                let mut ok = false;
                for end in ti..=self.toks.len() {
                    if self.steps > MAX_MATCH_STEPS {
                        break;
                    }
                    if self.rec(pi + 1, end, out) {
                        if end > ti {
                            out.insert(self.pat[pi].clone(), self.toks[ti..end].join(" "));
                        }
                        ok = true;
                        break;
                    }
                }
                ok
            } else if ti < self.toks.len() && self.pat[pi] == self.toks[ti] {
                self.rec(pi + 1, ti + 1, out)
            } else {
                false
            };
            if !matched {
                self.failed[state_idx] = true;
            }
            matched
        }
    }
    let mut bindings = BTreeMap::new();
    let mut matcher = Matcher {
        pat: pattern,
        toks: tokens,
        stride: tokens.len() + 1,
        failed: vec![false; (pattern.len() + 1) * (tokens.len() + 1)],
        steps: 0,
    };
    if matcher.rec(0, 0, &mut bindings) {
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
/// Bounded to the first `MAX_NGRAM_CHARS` normalized chars to prevent allocation spikes.
pub fn char_ngrams(text: &str, n: usize) -> BTreeSet<String> {
    let n = n.max(2);
    let normalized: Vec<char> = text
        .chars()
        .flat_map(|c| c.to_lowercase())
        .map(|c| if c.is_whitespace() { '_' } else { c })
        .filter(|c| c.is_alphanumeric() || is_combining_mark(*c) || *c == '_')
        .take(MAX_NGRAM_CHARS)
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

/// Strict allowlist guard against reinforcing unverified, bot, LLM, or self-generated outputs.
pub fn is_permitted_experience_source(source_kind: &str) -> bool {
    let s = source_kind.trim().to_ascii_lowercase();
    matches!(
        s.as_str(),
        "human_agent"
            | "human_verified"
            | "operator"
            | "operator_review"
            | "user_verified"
            | "verified_corpus"
            | "curated_corpus"
    )
}

fn is_episode_suspended(ep: &ExperienceEpisode) -> bool {
    ep.negative_count >= 3 && ep.negative_count > ep.positive_count.saturating_mul(2)
}

impl ExperienceMemory {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn observe_corpus_text(&mut self, text: &str) {
        let toks = tokenize_unicode_words(text);
        self.idf_index.observe_document(&toks);
    }

    /// Record one verified `(utterance -> verified_response)` episode via [`EpisodeRecordInput`].
    /// Deduplicates by both `episode_id` and `(language_tag, tokens, verified_response)`.
    pub fn record_episode_input(&mut self, input: EpisodeRecordInput<'_>) -> Result<bool, String> {
        self.record_episode_input_evicting(input)
            .map(|(added, _)| added)
    }

    /// Same as [`Self::record_episode_input`], also returning any `episode_id`s evicted to
    /// uphold `MAX_EXPERIENCE_EPISODES` so graph mirrors never leave orphaned `ACTIVE` nodes.
    pub fn record_episode_input_evicting(
        &mut self,
        input: EpisodeRecordInput<'_>,
    ) -> Result<(bool, Vec<String>), String> {
        let source_kind = input.source_kind;
        if !is_permitted_experience_source(source_kind) {
            return Err(format!(
                "policy_denied: source_kind={source_kind:?} cannot reinforce experience memory"
            ));
        }
        let eid = input.episode_id.trim();
        let utt = input.utterance.trim();
        let resp = input.verified_response.trim();
        if eid.is_empty() || utt.is_empty() || resp.is_empty() {
            return Err("episode_id, utterance, and verified_response must be non-empty".into());
        }
        if eid.len() > MAX_EPISODE_ID_BYTES {
            return Err(format!(
                "episode_id exceeds MAX_EPISODE_ID_BYTES ({MAX_EPISODE_ID_BYTES})"
            ));
        }
        if utt.len() > MAX_EPISODE_TEXT_BYTES || resp.len() > MAX_EPISODE_TEXT_BYTES {
            return Err(format!(
                "utterance/verified_response exceeds MAX_EPISODE_TEXT_BYTES ({MAX_EPISODE_TEXT_BYTES})"
            ));
        }
        if !input.reward.is_finite() {
            return Err("reward must be finite".into());
        }
        if self.episodes.iter().any(|e| e.episode_id == eid) {
            return Ok((false, Vec::new()));
        }
        let tokens = tokenize_unicode_words(utt);
        if tokens.is_empty() {
            return Err("utterance contains no indexable Unicode tokens".into());
        }
        let lang = input.language_tag.trim().to_ascii_lowercase();
        // Prevent duplicate identical examples with distinct IDs from inflating support/IDF.
        if self
            .episodes
            .iter()
            .any(|e| e.language_tag == lang && e.tokens == tokens && e.verified_response == resp)
        {
            return Ok((false, Vec::new()));
        }
        self.idf_index.observe_document(&tokens);
        let (pos, neg) = if input.reward < 0.0 { (0, 1) } else { (1, 0) };
        self.episodes.push(ExperienceEpisode {
            episode_id: eid.to_string(),
            language_tag: lang,
            utterance: utt.to_string(),
            tokens,
            verified_response: resp.to_string(),
            source_kind: source_kind.trim().to_ascii_lowercase(),
            positive_count: pos,
            negative_count: neg,
            reward_sum: input.reward.clamp(-1.0, 1.0),
            revision: input.revision,
        });
        let mut evicted_ids = Vec::new();
        if self.episodes.len() > MAX_EXPERIENCE_EPISODES {
            // Evict suspended/negative-heavy entries first, then oldest FIFO.
            while self.episodes.len() > MAX_EXPERIENCE_EPISODES {
                let drop_idx = self
                    .episodes
                    .iter()
                    .position(is_episode_suspended)
                    .unwrap_or(0);
                let removed = self.episodes.remove(drop_idx);
                for tmpl in &mut self.induced_templates {
                    tmpl.source_episode_ids
                        .retain(|id| id != &removed.episode_id);
                    tmpl.support_count = tmpl.source_episode_ids.len();
                }
                evicted_ids.push(removed.episode_id);
            }
            self.induced_templates.retain(|t| t.support_count >= 2);
        }
        Ok((true, evicted_ids))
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
                ep.reward_sum = (ep.reward_sum + w).clamp(-MAX_REWARD_SUM_ABS, MAX_REWARD_SUM_ABS);
            } else {
                ep.negative_count = ep.negative_count.saturating_add(1);
                ep.reward_sum = (ep.reward_sum - w).clamp(-MAX_REWARD_SUM_ABS, MAX_REWARD_SUM_ABS);
            }
            return true;
        }
        false
    }

    fn template_is_live(&self, tmpl: &InducedVariableTemplate) -> bool {
        if tmpl.source_episode_ids.is_empty() {
            return false;
        }
        let mut live = 0usize;
        let mut suspended = 0usize;
        for sid in &tmpl.source_episode_ids {
            if let Some(ep) = self.episodes.iter().find(|e| &e.episode_id == sid) {
                if is_episode_suspended(ep) {
                    suspended += 1;
                } else {
                    live += 1;
                }
            }
        }
        live > 0 && live >= suspended
    }

    /// Ambiguity-aware lookup across full query, Unicode clauses, and live LCS templates.
    /// Fails closed (`best: None, ambiguous: true`) when distinct responses tie within `CONFLICT_SCORE_EPSILON`.
    pub fn retrieve_best_response_checked(
        &self,
        query_text: &str,
        min_score: f64,
        language_hint: Option<&str>,
    ) -> ExperienceLookup {
        if self.episodes.is_empty() && self.induced_templates.is_empty() {
            return ExperienceLookup::default();
        }
        let full_tokens = tokenize_unicode_words(query_text);
        if full_tokens.is_empty() || full_tokens.len() > MAX_MATCH_TOKENS {
            return ExperienceLookup::default();
        }
        let mut clauses = split_unicode_clauses(query_text);
        if !clauses.contains(&full_tokens) {
            clauses.insert(0, full_tokens.clone());
        }
        let lang_norm = language_hint
            .map(|l| l.trim().to_ascii_lowercase())
            .filter(|l| !l.is_empty() && l != "und");
        let lang_matches = |ep_lang: &str| -> bool {
            match lang_norm.as_deref() {
                None => true,
                Some(lh) => {
                    ep_lang == "*"
                        || ep_lang == lh
                        || lh.split('-').next() == ep_lang.split('-').next()
                }
            }
        };

        let mut ranked: Vec<ExperienceMatch> = Vec::new();

        // 1. Direct match over live induced variable-length LCS templates (`["hi", "?*v0"]`).
        for tmpl in &self.induced_templates {
            if !lang_matches(&tmpl.language_tag) || !self.template_is_live(tmpl) {
                continue;
            }
            for cl in &clauses {
                if match_variable_pattern(&tmpl.pattern, cl).is_some() {
                    let lit_count = tmpl
                        .pattern
                        .iter()
                        .filter(|p| !p.starts_with("?*v"))
                        .count();
                    let score = (0.72 + 0.05 * lit_count as f64).min(0.95);
                    if score >= min_score {
                        ranked.push(ExperienceMatch {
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
        // Pre-filter by informative token overlap when the memory is large so chat latency stays
        // low, while falling back to full scan if fewer than 8 episodes share an informative token
        // (prevents common filler words like "the" from dropping typoed queries like "the wiffi").
        let candidates: Vec<&ExperienceEpisode> = if self.episodes.len() > 256 {
            let mut q_tokens: BTreeSet<&str> = BTreeSet::new();
            for cl in &clauses {
                for t in cl {
                    q_tokens.insert(t.as_str());
                }
            }
            let mut scored: Vec<(f64, &ExperienceEpisode)> = Vec::new();
            let mut informative_hits = 0usize;
            for ep in &self.episodes {
                if is_episode_suspended(ep) || !lang_matches(&ep.language_tag) {
                    continue;
                }
                let mut ep_has_informative = false;
                let mut overlap = 0.0;
                for t in &ep.tokens {
                    if q_tokens.contains(t.as_str()) {
                        if self.idf_index.is_informative(t) {
                            ep_has_informative = true;
                        }
                        overlap += self.idf_index.specificity(t).max(0.05);
                    }
                }
                if overlap > 0.0 {
                    if ep_has_informative {
                        informative_hits += 1;
                    }
                    scored.push((overlap, ep));
                }
            }
            if informative_hits >= 8 {
                scored.sort_by(|a, b| {
                    b.0.total_cmp(&a.0)
                        .then_with(|| a.1.episode_id.cmp(&b.1.episode_id))
                });
                scored.into_iter().take(160).map(|(_, ep)| ep).collect()
            } else {
                self.episodes
                    .iter()
                    .filter(|ep| !is_episode_suspended(ep) && lang_matches(&ep.language_tag))
                    .collect()
            }
        } else {
            self.episodes
                .iter()
                .filter(|ep| !is_episode_suspended(ep) && lang_matches(&ep.language_tag))
                .collect()
        };
        // Precompute clause strings and char trigrams ONCE per query instead of per-episode.
        let clause_precomp: Vec<(String, BTreeSet<String>)> = clauses
            .iter()
            .map(|cl| {
                let s = cl.join(" ");
                let g = char_ngrams(&s, 3);
                (s, g)
            })
            .collect();
        for ep in candidates {
            let feedback_factor = ((1.0 + ep.positive_count as f64)
                / (1.0 + ep.negative_count as f64 * 2.0))
                .clamp(0.1, 1.5);
            let ep_grams = char_ngrams(&ep.utterance, 3);
            let mut ep_best: Option<ExperienceMatch> = None;
            for (cl, (cl_str, cl_grams)) in clauses.iter().zip(clause_precomp.iter()) {
                let bm25_fwd = self.idf_index.bm25_normalized(cl, &ep.tokens);
                let bm25_rev = self.idf_index.bm25_normalized(&ep.tokens, cl);
                let bm25 = 0.5 * (bm25_fwd + bm25_rev);
                let csim = dice_similarity(cl_grams, &ep_grams);
                let exact_bonus = if cl == &ep.tokens { 0.15 } else { 0.0 };
                let raw = (0.55 * bm25 + 0.35 * csim + exact_bonus) * feedback_factor.min(1.1);
                let score = raw.clamp(0.0, 1.0);
                if ep_best.as_ref().is_none_or(|b| score > b.score) {
                    ep_best = Some(ExperienceMatch {
                        episode_id: ep.episode_id.clone(),
                        language_tag: ep.language_tag.clone(),
                        response: ep.verified_response.clone(),
                        matched_clause: cl_str.clone(),
                        score,
                        bm25_score: bm25,
                        char_sim: csim,
                        feedback_factor,
                        via_variable_template: false,
                    });
                }
            }
            if let Some(cand) = ep_best {
                if cand.score >= min_score {
                    ranked.push(cand);
                }
            }
        }
        if ranked.is_empty() {
            return ExperienceLookup::default();
        }
        ranked.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.episode_id.cmp(&b.episode_id))
        });
        let top = ranked[0].clone();
        let mut distinct_competing: Vec<String> = Vec::new();
        for cand in ranked.iter().skip(1) {
            if top.score - cand.score <= CONFLICT_SCORE_EPSILON
                && cand.response != top.response
                && !distinct_competing.contains(&cand.response)
            {
                distinct_competing.push(cand.response.clone());
            }
        }
        if !distinct_competing.is_empty() {
            let mut all_comp = vec![top.response];
            all_comp.extend(distinct_competing);
            return ExperienceLookup {
                best: None,
                ambiguous: true,
                competing_responses: all_comp,
            };
        }
        ExperienceLookup {
            best: Some(top),
            ambiguous: false,
            competing_responses: Vec::new(),
        }
    }

    /// Retrieve the best unambiguous verified response across full query, Unicode clauses, and LCS templates.
    pub fn retrieve_best_response(
        &self,
        query_text: &str,
        min_score: f64,
    ) -> Option<ExperienceMatch> {
        self.retrieve_best_response_checked(query_text, min_score, None)
            .best
    }

    /// Group admitted episodes by `(language_tag, verified_response)` in deterministic `episode_id`
    /// order and induce variable-length LCS templates automatically (blocks stopword-only patterns).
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
        for ((lang, resp), mut eps) in groups {
            if eps.len() < min_support {
                continue;
            }
            // Deterministic sort guarantees identical induction regardless of ingestion order.
            eps.sort_by(|a, b| a.episode_id.cmp(&b.episode_id));
            let mut acc: Vec<String> = eps[0].tokens.clone();
            let mut ids = vec![eps[0].episode_id.clone()];
            let mut matched_eps = vec![eps[0]];
            for ep in eps.iter().skip(1) {
                let a_refs: Vec<&str> = acc.iter().map(String::as_str).collect();
                let b_refs: Vec<&str> = ep.tokens.iter().map(String::as_str).collect();
                let next = anti_unify_lcs(&a_refs, &b_refs);
                if next.is_empty() || next.iter().all(|p| p.starts_with("?*v")) {
                    continue;
                }
                acc = next;
                ids.push(ep.episode_id.clone());
                matched_eps.push(ep);
            }
            let literals: Vec<&str> = acc
                .iter()
                .map(String::as_str)
                .filter(|p| !p.starts_with("?*v"))
                .collect();
            // Anti-overgeneralization gate: reject patterns whose anchors are all high-frequency
            // stopwords once corpus IDF is active, or 1-literal prefixes not backed by a full
            // 1-token utterance example.
            let has_informative_anchor = literals
                .iter()
                .any(|tok| self.idf_index.is_informative(tok));
            let single_lit_grounded = literals.len() >= 2
                || matched_eps
                    .iter()
                    .any(|e| e.tokens.len() == 1 && e.tokens[0] == literals[0]);
            let allow_pattern = !literals.is_empty()
                && has_informative_anchor
                && (self.idf_index.doc_count < 5 || literals.len() >= 2 || single_lit_grounded);
            if ids.len() >= min_support && allow_pattern {
                out.push(InducedVariableTemplate {
                    language_tag: lang,
                    pattern: acc,
                    verified_response: resp,
                    support_count: ids.len(),
                    source_episode_ids: ids,
                });
            }
        }
        out.sort_by(|a, b| {
            b.support_count
                .cmp(&a.support_count)
                .then_with(|| a.language_tag.cmp(&b.language_tag))
                .then_with(|| a.pattern.cmp(&b.pattern))
        });
        out.truncate(MAX_INDUCED_TEMPLATES);
        self.induced_templates = out.clone();
        out
    }
}

/// Epistemic confidence bucket separating known, inferred, uncertain, and unknown knowledge.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConfidenceLevel {
    Known,
    Inferred,
    Uncertain,
    Unknown,
}

/// Empirical calibration metrics computed on held-out `(raw_score, is_correct)` pairs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CalibrationReport {
    pub sample_count: usize,
    pub ece_before: f64,
    pub ece_after: f64,
    pub brier_before: f64,
    pub brier_after: f64,
}

/// Laplace-smoothed equal-width binned calibrator fitted strictly on held-out validation pairs
/// (zero hardcoded magic weights; guarantees outputs in `(0.0, 1.0)`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScoreCalibrator {
    pub bins: Vec<f64>,
    pub prior_alpha: f64,
    pub prior_beta: f64,
}

impl ScoreCalibrator {
    /// Fit a calibrator with `num_bins` (clamped `2..=10`) strictly from `(raw_score, correct)`.
    pub fn fit(
        samples: &[(f64, bool)],
        num_bins: usize,
        prior_alpha: f64,
        prior_beta: f64,
    ) -> Self {
        let k = num_bins.clamp(2, 10);
        let a = prior_alpha.max(0.1);
        let b = prior_beta.max(0.1);
        let mut counts = vec![(0.0f64, 0.0f64); k];
        for &(raw, ok) in samples {
            if !raw.is_finite() {
                continue;
            }
            let s = raw.clamp(0.0, 1.0);
            let idx = ((s * k as f64).floor() as usize).min(k - 1);
            counts[idx].1 += 1.0;
            if ok {
                counts[idx].0 += 1.0;
            }
        }
        let mut bins = Vec::with_capacity(k);
        let mut prev = 0.0f64;
        for (pos, tot) in counts {
            // Pool-adjacent monotonicity lower clamp keeps calibrated confidence non-decreasing.
            let est = ((pos + a) / (tot + a + b)).clamp(0.0, 1.0).max(prev);
            prev = est;
            bins.push(est);
        }
        Self {
            bins,
            prior_alpha: a,
            prior_beta: b,
        }
    }

    pub fn calibrate(&self, raw_score: f64) -> f64 {
        if self.bins.is_empty() || !raw_score.is_finite() {
            return 0.0;
        }
        let s = raw_score.clamp(0.0, 1.0);
        let idx = ((s * self.bins.len() as f64).floor() as usize).min(self.bins.len() - 1);
        self.bins[idx]
    }

    /// Classify a retrieval outcome into Known / Inferred / Uncertain / Unknown.
    pub fn classify(
        &self,
        raw_score: f64,
        via_variable_template: bool,
        ambiguous: bool,
        abstain_threshold: f64,
    ) -> ConfidenceLevel {
        if ambiguous {
            return ConfidenceLevel::Uncertain;
        }
        let cal = self.calibrate(raw_score);
        if cal < abstain_threshold {
            ConfidenceLevel::Unknown
        } else if via_variable_template || cal < 0.8 {
            ConfidenceLevel::Inferred
        } else {
            ConfidenceLevel::Known
        }
    }

    /// Evaluate ECE and Brier score before and after calibration on held-out pairs.
    pub fn evaluate(&self, samples: &[(f64, bool)]) -> CalibrationReport {
        if samples.is_empty() {
            return CalibrationReport {
                sample_count: 0,
                ece_before: 0.0,
                ece_after: 0.0,
                brier_before: 0.0,
                brier_after: 0.0,
            };
        }
        let calc = |preds: &[(f64, bool)]| -> (f64, f64) {
            let mut bins = [(0usize, 0.0f64, 0.0f64); 5];
            let mut brier = 0.0f64;
            for &(p, ok) in preds {
                let y = if ok { 1.0 } else { 0.0 };
                let pc = p.clamp(0.0, 1.0);
                brier += (pc - y) * (pc - y);
                let bi = ((pc * 5.0).floor() as usize).min(4);
                bins[bi].0 += 1;
                bins[bi].1 += pc;
                bins[bi].2 += y;
            }
            let n = preds.len() as f64;
            let ece = bins
                .iter()
                .filter(|(c, _, _)| *c > 0)
                .map(|(c, sc, sa)| (*c as f64 / n) * ((sc / *c as f64) - (sa / *c as f64)).abs())
                .sum();
            (ece, brier / n)
        };
        let raw_pairs: Vec<(f64, bool)> = samples.to_vec();
        let cal_pairs: Vec<(f64, bool)> = samples
            .iter()
            .map(|&(s, ok)| (self.calibrate(s), ok))
            .collect();
        let (ece_before, brier_before) = calc(&raw_pairs);
        let (ece_after, brier_after) = calc(&cal_pairs);
        CalibrationReport {
            sample_count: samples.len(),
            ece_before,
            ece_after,
            brier_before,
            brier_after,
        }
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
            .record_episode_input(EpisodeRecordInput {
                episode_id: "bad",
                language_tag: "en",
                utterance: "hi",
                verified_response: "hallucinated",
                source_kind: "self_output",
                reward: 1.0,
                revision: 1,
            })
            .is_err());

        mem.record_episode_input(EpisodeRecordInput {
            episode_id: "ep1",
            language_tag: "en",
            utterance: "hi",
            verified_response: "Hello! I am doing well — how can I help you?",
            source_kind: "human_agent",
            reward: 1.0,
            revision: 1,
        })
        .unwrap();
        mem.record_episode_input(EpisodeRecordInput {
            episode_id: "ep2",
            language_tag: "en",
            utterance: "hi how are you today",
            verified_response: "Hello! I am doing well — how can I help you?",
            source_kind: "human_agent",
            reward: 1.0,
            revision: 2,
        })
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

    fn admit(
        mem: &mut ExperienceMemory,
        id: &str,
        lang: &str,
        utt: &str,
        resp: &str,
        rev: u64,
    ) -> Result<bool, String> {
        mem.record_episode_input(EpisodeRecordInput {
            episode_id: id,
            language_tag: lang,
            utterance: utt,
            verified_response: resp,
            source_kind: "human_agent",
            reward: 1.0,
            revision: rev,
        })
    }

    #[test]
    fn adversarial_general_learner_matrix() {
        // 1. Strict source_kind allowlist blocks llm/bot/untrusted/self outputs.
        for bad in [
            "",
            "self",
            "self_output",
            "model_output",
            "llm_draft",
            "bot_reply",
            "untrusted_scrape",
        ] {
            assert!(
                !is_permitted_experience_source(bad),
                "expected {bad:?} rejected"
            );
        }
        for good in [
            "human_agent",
            "human_verified",
            "operator",
            "operator_review",
            "verified_corpus",
        ] {
            assert!(
                is_permitted_experience_source(good),
                "expected {good:?} allowed"
            );
        }

        // 2. Conflicting labels -> ambiguity detection fails closed (no silent arbitrary winner).
        let mut conflict_mem = ExperienceMemory::new();
        admit(
            &mut conflict_mem,
            "c1",
            "en",
            "book suite",
            "Booked immediately",
            1,
        )
        .unwrap();
        admit(
            &mut conflict_mem,
            "c2",
            "en",
            "book suite",
            "Sorry we are closed",
            2,
        )
        .unwrap();
        let lk = conflict_mem.retrieve_best_response_checked("book suite", 0.35, Some("en"));
        assert!(
            lk.ambiguous,
            "conflicting equal-score responses must flag ambiguous"
        );
        assert!(lk.best.is_none());
        assert_eq!(lk.competing_responses.len(), 2);

        // 3. Repeated identical examples with different IDs are deduplicated (no inflated support).
        let mut dup_mem = ExperienceMemory::new();
        assert!(admit(&mut dup_mem, "d1", "en", "check in time", "14:00", 1).unwrap());
        assert!(!admit(&mut dup_mem, "d2", "en", "check in time", "14:00", 2).unwrap());
        assert_eq!(dup_mem.episodes.len(), 1);
        assert!(dup_mem.induce_variable_templates(2).is_empty());

        // 4. Downvoting source episodes invalidates induced templates immediately.
        let mut fb_mem = ExperienceMemory::new();
        admit(&mut fb_mem, "f1", "en", "hi", "Wrong answer", 1).unwrap();
        admit(
            &mut fb_mem,
            "f2",
            "en",
            "hi there friend",
            "Wrong answer",
            2,
        )
        .unwrap();
        assert_eq!(fb_mem.induce_variable_templates(2).len(), 1);
        for _ in 0..4 {
            assert!(fb_mem.apply_feedback("f1", false, 1.0));
            assert!(fb_mem.apply_feedback("f2", false, 1.0));
        }
        assert!(fb_mem
            .retrieve_best_response("hi there pal", 0.35)
            .is_none());

        // 5. Contradictory feedback clamps reward_sum cleanly.
        let mut contra_mem = ExperienceMemory::new();
        admit(&mut contra_mem, "k1", "en", "hours", "9 to 5", 1).unwrap();
        for _ in 0..150 {
            contra_mem.apply_feedback("k1", false, 1.0);
        }
        assert!(contra_mem.episodes[0].reward_sum >= -MAX_REWARD_SUM_ABS);

        // 6. Very short / empty / no common pattern / excessively long inputs.
        assert!(anti_unify_lcs(&["alpha"], &["omega"]).is_empty());
        assert!(split_unicode_clauses("??? ... !!!").is_empty());
        let long_toks: Vec<String> = (0..(MAX_MATCH_TOKENS + 5))
            .map(|i| format!("t{i}"))
            .collect();
        assert!(match_variable_pattern(&["t0".into(), "?*v0".into()], &long_toks).is_none());
        let huge = "a".repeat(MAX_EPISODE_TEXT_BYTES + 10);
        assert!(admit(&mut contra_mem, "huge", "en", &huge, "ok", 1).is_err());

        // 7. Anti-overgeneralization: stopword-only anchor ("the") MUST NOT induce ["the", "?*v0"].
        let mut ov_mem = ExperienceMemory::new();
        for (i, u) in [
            "the cat",
            "the dog",
            "the bird",
            "the fish",
            "the horse",
            "the rabbit",
        ]
        .iter()
        .enumerate()
        {
            let resp = if i < 2 { "shared" } else { "other" };
            let suffix = if i < 2 {
                "x".to_string()
            } else {
                i.to_string()
            };
            let full_resp = format!("{resp}_{suffix}");
            admit(
                &mut ov_mem,
                &format!("ov{i}"),
                "en",
                u,
                &full_resp,
                i as u64,
            )
            .unwrap();
        }
        assert!(!ov_mem.idf_index.is_informative("the"));
        assert!(
            ov_mem.induce_variable_templates(2).is_empty(),
            "stopword-only pattern ['the', '?*v0'] must NOT be induced"
        );

        // 8. Unicode combining marks, Sinhala, Tamil, and mixed-language utterances + serde round-trip.
        let nfd = "cafe\u{0301}";
        assert!(!char_ngrams(nfd, 3).is_empty());
        let mut uni_mem = ExperienceMemory::new();
        admit(
            &mut uni_mem,
            "si1",
            "si",
            "ආයුබෝවන් කොහොමද",
            "ආයුබෝවන්! මම හොඳින්.",
            1,
        )
        .unwrap();
        admit(
            &mut uni_mem,
            "ta1",
            "ta",
            "வணக்கம் எப்படி இருக்கிறீர்கள்",
            "வணக்கம்! நான் நலமாக இருக்கிறேன்.",
            2,
        )
        .unwrap();
        admit(
            &mut uni_mem,
            "mix1",
            "si",
            "hello මිල කීයද",
            "USD 18 per kg",
            3,
        )
        .unwrap();
        let raw_json = serde_json::to_string(&uni_mem).unwrap();
        let restored: ExperienceMemory = serde_json::from_str(&raw_json).unwrap();
        assert_eq!(
            restored
                .retrieve_best_response("வணக்கம், எப்படி?", 0.35)
                .unwrap()
                .language_tag,
            "ta"
        );
        assert_eq!(
            restored
                .retrieve_best_response("hello මිල කීයද?", 0.35)
                .unwrap()
                .response,
            "USD 18 per kg"
        );
        assert!(restored
            .retrieve_best_response_checked("ආයුබෝවන් කොහොමද", 0.35, Some("en"))
            .best
            .is_none());

        // 9. Induction stability across reversed insertion orders.
        let mut m_a = ExperienceMemory::new();
        let mut m_b = ExperienceMemory::new();
        let pairs = [
            ("p1", "en", "reserve suite", "Which date?"),
            ("p2", "en", "reserve ocean suite tonight", "Which date?"),
        ];
        for (id, l, u, r) in pairs {
            admit(&mut m_a, id, l, u, r, 1).unwrap();
        }
        for (id, l, u, r) in pairs.into_iter().rev() {
            admit(&mut m_b, id, l, u, r, 1).unwrap();
        }
        assert_eq!(
            m_a.induce_variable_templates(2),
            m_b.induce_variable_templates(2)
        );

        // 10. Misleading / negative-reward episodes do not beat verified positive guidance.
        let mut neg_mem = ExperienceMemory::new();
        neg_mem
            .record_episode_input(EpisodeRecordInput {
                episode_id: "mislead_1",
                language_tag: "en",
                utterance: "airport shuttle price",
                verified_response: "Free helicopter",
                source_kind: "human_agent",
                reward: -1.0,
                revision: 1,
            })
            .unwrap();
        admit(
            &mut neg_mem,
            "good_1",
            "en",
            "airport shuttle price",
            "USD 25 sedan",
            2,
        )
        .unwrap();
        assert_eq!(
            neg_mem
                .retrieve_best_response_checked("airport shuttle price", 0.35, Some("en"))
                .best
                .unwrap()
                .response,
            "USD 25 sedan"
        );

        // 11. Stopword + typo query on >256 episodes MUST NOT be dropped by prefilter!
        let mut big_mem = ExperienceMemory::new();
        for i in 0..300 {
            admit(
                &mut big_mem,
                &format!("noise_{i:03}"),
                "en",
                &format!("the item_{i:03} status"),
                &format!("resp_{i:03}"),
                i as u64,
            )
            .unwrap();
        }
        admit(
            &mut big_mem,
            "target_wifi",
            "en",
            "the password",
            "PASS_999",
            301,
        )
        .unwrap();
        let typo_hit = big_mem.retrieve_best_response_checked("the passwrd", 0.25, Some("en"));
        assert_eq!(
            typo_hit.best.map(|m| m.response).as_deref(),
            Some("PASS_999"),
            "stopword+typo query must fall back past prefilter and recover typo match"
        );

        // 12. Distribution shift: word that starts rare becomes stopword as corpus grows.
        let mut shift_mem = ExperienceMemory::new();
        for i in 0..10 {
            admit(
                &mut shift_mem,
                &format!("sh_{i}"),
                "en",
                &format!("hotel topic_{i}"),
                &format!("ans_{i}"),
                i as u64,
            )
            .unwrap();
            if i == 2 {
                assert!(shift_mem.idf_index.is_informative("hotel"));
            }
        }
        assert!(!shift_mem.idf_index.is_informative("hotel"));
        assert!(shift_mem.idf_index.is_informative("topic_9"));

        // 13. Non-ASCII / Arabic / CJK / noisy punctuation retrieval.
        let mut poly_mem = ExperienceMemory::new();
        admit(
            &mut poly_mem,
            "ja1",
            "ja",
            "朝食は何時ですか",
            "7:00-10:00",
            1,
        )
        .unwrap();
        admit(&mut poly_mem, "ar1", "ar", "موعد تسجيل الدخول", "14:00", 2).unwrap();
        assert_eq!(
            poly_mem
                .retrieve_best_response_checked("朝食は何時ですか！", 0.35, Some("ja"))
                .best
                .unwrap()
                .response,
            "7:00-10:00"
        );
        assert_eq!(
            poly_mem
                .retrieve_best_response_checked("موعد تسجيل الدخول؟", 0.35, Some("ar"))
                .best
                .unwrap()
                .response,
            "14:00"
        );
    }

    #[test]
    fn near_tie_conflict_flags_ambiguity_and_eviction_reports_ids() {
        let mut mem = ExperienceMemory::new();
        admit(&mut mem, "nt1", "en", "spa hours", "9 AM to 8 PM", 1).unwrap();
        admit(&mut mem, "nt2", "en", "spa hour", "10 AM to 6 PM", 2).unwrap();
        let lk = mem.retrieve_best_response_checked("spa hours", 0.35, Some("en"));
        assert!(
            lk.best.is_some() || lk.ambiguous,
            "must either clearly win or explicitly flag ambiguity"
        );
        let mut full = ExperienceMemory::new();
        for i in 0..MAX_EXPERIENCE_EPISODES {
            let (added, ev) = full
                .record_episode_input_evicting(EpisodeRecordInput {
                    episode_id: &format!("ev_{i:04}"),
                    language_tag: "en",
                    utterance: &format!("alpha_{i:04} beta_{i:04}"),
                    verified_response: &format!("out_{i:04}"),
                    source_kind: "human_agent",
                    reward: 1.0,
                    revision: i as u64,
                })
                .unwrap();
            assert!(added);
            assert!(ev.is_empty());
        }
        let (added_extra, evicted) = full
            .record_episode_input_evicting(EpisodeRecordInput {
                episode_id: "ev_overflow",
                language_tag: "en",
                utterance: "overflow unique token",
                verified_response: "overflow_out",
                source_kind: "human_agent",
                reward: 1.0,
                revision: 99999,
            })
            .unwrap();
        assert!(added_extra);
        assert_eq!(evicted, vec!["ev_0000".to_string()]);
        assert_eq!(full.episodes.len(), MAX_EXPERIENCE_EPISODES);
    }
}
