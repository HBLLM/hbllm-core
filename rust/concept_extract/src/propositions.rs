//! Pure-Rust GIL-free `rayon`-parallel proposition extraction for Track T4 corpora.
//!
//! Mirrors the deterministic English taxonomic (`is_a`), causal (`causes`),
//! dependency (`requires`), enabling (`enables`), exemplification, and purpose
//! extraction rules from `hbllm/hcir/language/reading_curriculum.py` without
//! `ProcessPoolExecutor` spawn or Python pickling overhead.

use rayon::prelude::*;
use regex::Regex;
use std::collections::HashSet;
use std::sync::LazyLock;

/// Extracted structured proposition tuple produced by Rust R1 extractor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtractedPropRaw {
    pub subject: String,
    pub relation: String,
    pub obj: String,
    pub sentence: String,
    pub polarity: bool,
    pub modifiers: Vec<(String, String)>,
    pub paragraph_idx: usize,
    pub sentence_idx: usize,
}

static RE_PARA_SPLIT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\n\s*\n+").unwrap());
static RE_IS_A: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:the\s+|a\s+|an\s+)?([a-zA-Z][a-zA-Z0-9_\s-]{1,35}?)\s+(?:is|are)\s+(?:a|an)?\s*(.+)$").unwrap()
});
static RE_CAUSES: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:the\s+|a\s+|an\s+)?([a-zA-Z][a-zA-Z0-9_-]{2,28})\s+(?:causes?|triggers?|leads?\s+to|produces?)\s+(?:the\s+|a\s+|an\s+)?([a-zA-Z][a-zA-Z0-9_-]{2,28})\b").unwrap()
});
static RE_REQUIRES: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:the\s+|a\s+|an\s+)?([a-zA-Z][a-zA-Z0-9_-]{2,28})\s+(?:requires?|depends?\s+on|needs?)\s+(?:the\s+|a\s+|an\s+)?([a-zA-Z][a-zA-Z0-9_-]{2,28})\b").unwrap()
});
static RE_GLOSSARY_IS_A: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^\*?\s*\*\*([a-zA-Z0-9_\s-]{2,40})\*\*:\s*(.+)$").unwrap());
static RE_GLOSSARY_BODY: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^(?:is\s+(?:a|an)\s+|are\s+|(?:a|an)\s+)(.+)$").unwrap());
static RE_NEGATION: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\b(?:is|are|was|were)\s+not\b|\bnever\b").unwrap());
static RE_HEDGE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:may|might|could|can)\s+(?:cause|trigger|lead|produce|require|need)\b")
        .unwrap()
});
static RE_INTRO_STRIP: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:however|furthermore|moreover|therefore|consequently|additionally|in\s+addition|in\s+fact|in\s+general|typically|generally)\s*,\s*").unwrap()
});
static RE_EXEMPLIFY: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b([a-zA-Z][a-zA-Z0-9_-]{2,28}(?:\s+[a-zA-Z][a-zA-Z0-9_-]{2,28})?)\s+(?:such\s+as|including|like)\s+([^.!?;]+?)(?:\s+to\s+(?:maintain|ensure|achieve|prevent|enable|improve|support|reduce)\b|[.!?;]*$)").unwrap()
});
static RE_PURPOSE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b([a-zA-Z][a-zA-Z0-9_-]{2,28}(?:\s+[a-zA-Z][a-zA-Z0-9_-]{2,28})?)\s+(?:(?:such\s+as|including|like)\s+[^.!?;]+?\s+)?\bto\s+(?:maintain|ensure|achieve|prevent|enable|improve|support|reduce)\s+(?:the\s+|a\s+|an\s+)?([a-zA-Z][a-zA-Z0-9_-]{2,28})\b").unwrap()
});
static RE_ENABLES: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:the\s+|a\s+|an\s+)?([a-zA-Z][a-zA-Z0-9_-]{2,28})\s+(?:(?:can|may|will)\s+)?(?:improves?|enables?|maintains?|supports?|reduces?|prevents?|faces?|designs?)\s+(?:the\s+|a\s+|an\s+|their\s+|its\s+|many\s+|often\s+)?([a-zA-Z][a-zA-Z0-9_-]{2,28})\b").unwrap()
});
static RE_REL_CLAUSE_ENABLES: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:who|that|which)\s+(?:practice|use|apply|build|design)\s+([a-zA-Z][a-zA-Z0-9_-]{2,28})\s+(?:improves?|enables?|maintains?|supports?|reduces?|prevents?)\s+(?:the\s+|a\s+|an\s+|their\s+|its\s+)?([a-zA-Z][a-zA-Z0-9_-]{2,28})\b").unwrap()
});
static RE_BECAUSE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^because\s+([^,]+),\s*(.+)$").unwrap());
static RE_REL_WHO: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^((?:the\s+|a\s+|an\s+)?[a-zA-Z][a-zA-Z0-9_\s-]{1,35}?)\s+(?:is|are)\s+(.+?)\s+(?:that|which|who)\s+(.+)$").unwrap()
});
static RE_LEADING_DET: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^(?:the|a|an)\s+").unwrap());
static RE_PRON: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^(it|he|she|they)\s+(.+)$").unwrap());
static RE_DEM: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(this|these|such)(?:\s+([a-zA-Z][a-zA-Z0-9_-]{1,24}))?\s+((?:is|are|was|were|has|have|can|may|will|causes|requires|enables|contains|produces|converts|stores|allows|prevents|triggers|turns|breaks|moves|transfers|forms|uses|takes)\b.+)$").unwrap()
});
static RE_TYPE_OF: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:type|kind|form|sort)\s+of\s+(?:the\s+|a\s+|an\s+)?([a-zA-Z0-9_-]+)")
        .unwrap()
});
static RE_NP_BOUNDARY: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\s+(?:that|which|who|whom|whose|where|when|because|while|although|though|with|toward|towards|from|for|by|in|on|at|into|to|through|across|between|under|over)\b|[,;]").unwrap()
});
static RE_WORD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[a-zA-Z0-9_-]+").unwrap());
static RE_ALPHA: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[a-zA-Z]+").unwrap());
static RE_SUBJ_WORD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[a-zA-Z0-9_'-]+").unwrap());
static RE_LIST_SPLIT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i),|\band\b|\bor\b").unwrap());
static RE_CLEAN_NON_WORD: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[^a-zA-Z0-9_\u0D80-\u0DFF\u0B80-\u0BFF-]+").unwrap());
static RE_TRAILING_DIGITS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"_\d+$").unwrap());
static RE_ABBR: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\b(mr|mrs|ms|dr|prof|st|e\.g|i\.e|vs|etc)\.").unwrap());
static RE_HEADING: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^#{1,4}\s+(.+)$").unwrap());
static RE_URL: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"https?://").unwrap());
static RE_NOISE_CODE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[{}\[\]]|\bdef\s+|\bclass\s+|\bimport\s+").unwrap());

fn is_garbage_obj(s: &str) -> bool {
    matches!(
        s,
        "the"
            | "a"
            | "an"
            | "if"
            | "when"
            | "must"
            | "determines"
            | "requiring"
            | "every"
            | "only"
            | "no"
            | "is"
            | "are"
            | "deep"
            | "neural"
            | "level"
            | "high"
            | "type"
            | "kind"
            | "form"
    )
}

fn is_skip_subject(s: &str) -> bool {
    matches!(
        s,
        "this"
            | "that"
            | "there"
            | "here"
            | "which"
            | "what"
            | "when"
            | "where"
            | "they"
            | "these"
            | "those"
            | "it"
            | "he"
            | "she"
            | "we"
            | "you"
            | "who"
            | "whom"
            | "whose"
            | "i"
            | "me"
            | "him"
            | "her"
            | "us"
            | "them"
            | "and"
            | "or"
            | "but"
            | "with"
            | "from"
            | "for"
            | "to"
            | "at"
            | "by"
            | "about"
            | "more"
            | "some"
            | "many"
            | "such"
            | "each"
            | "every"
            | "all"
            | "both"
            | "either"
            | "neither"
            | "very"
            | "also"
            | "then"
            | "thus"
    )
}

fn is_noisy_concept_term(s: &str) -> bool {
    matches!(
        s,
        "the"
            | "a"
            | "an"
            | "one"
            | "only"
            | "only_one"
            | "able"
            | "other"
            | "another"
            | "none"
            | "nothing"
            | "something"
            | "anything"
            | "everything"
            | "someone"
            | "anyone"
            | "everyone"
            | "no_one"
            | "this_one"
            | "that_one"
            | "each_other"
    )
}

fn is_isa_subj_noise(s: &str) -> bool {
    matches!(
        s,
        "the" | "if" | "when" | "where" | "while" | "although" | "because" | "how" | "why" | "what"
    )
}

fn is_invariant_s_noun(s: &str) -> bool {
    matches!(
        s,
        "species"
            | "series"
            | "means"
            | "news"
            | "lens"
            | "gas"
            | "basis"
            | "analysis"
            | "crisis"
            | "thesis"
            | "hypothesis"
            | "diagnosis"
            | "photosynthesis"
            | "osmosis"
            | "mitosis"
            | "meiosis"
            | "electrolysis"
            | "catalysis"
            | "synthesis"
            | "physics"
            | "mathematics"
            | "economics"
            | "optics"
            | "acoustics"
            | "mechanics"
            | "genetics"
            | "electronics"
            | "robotics"
            | "class"
            | "glass"
            | "mass"
            | "grass"
            | "pass"
            | "process"
            | "progress"
            | "stress"
            | "focus"
            | "radius"
            | "nucleus"
            | "status"
            | "virus"
            | "genus"
            | "corpus"
            | "bus"
            | "atlas"
            | "canvas"
            | "bias"
            | "chaos"
            | "cosmos"
    )
}

fn clean_term(raw: &str) -> String {
    let lower = raw.trim().to_lowercase();
    let replaced = RE_CLEAN_NON_WORD.replace_all(&lower, "_");
    replaced.trim_matches(&['_', '-'][..]).to_string()
}

fn singularize_basic(term: &str) -> String {
    if term.len() < 4 || is_invariant_s_noun(term) {
        return term.to_string();
    }
    if term.ends_with("ies") && term.len() > 4 {
        return format!("{}y", &term[..term.len() - 3]);
    }
    if term.ends_with("sses")
        || term.ends_with("shes")
        || term.ends_with("ches")
        || term.ends_with("xes")
    {
        return term[..term.len() - 2].to_string();
    }
    if term.ends_with('s')
        && !term.ends_with("ss")
        && !term.ends_with("us")
        && !term.ends_with("is")
    {
        return term[..term.len() - 1].to_string();
    }
    term.to_string()
}

fn is_valid_concept_term(term: &str) -> bool {
    if term.len() < 2
        || term.chars().all(|c| c.is_ascii_digit())
        || RE_TRAILING_DIGITS.is_match(term)
        || is_skip_subject(term)
        || is_noisy_concept_term(term)
    {
        return false;
    }
    let tokens: Vec<&str> = term.split('_').filter(|t| !t.is_empty()).collect();
    if tokens.is_empty() {
        return false;
    }
    if tokens
        .iter()
        .any(|t| matches!(*t, "ve" | "re" | "ll" | "d" | "m" | "t" | "s"))
    {
        return false;
    }
    if tokens
        .iter()
        .all(|t| is_skip_subject(t) || is_noisy_concept_term(t))
    {
        return false;
    }
    true
}

fn extract_head_from_np(np_text: &str) -> String {
    if let Some(caps) = RE_TYPE_OF.captures(np_text) {
        if let Some(m) = caps.get(1) {
            return singularize_basic(&clean_term(m.as_str()));
        }
    }
    let mut head_span = RE_NP_BOUNDARY.splitn(np_text, 2).next().unwrap_or(np_text);
    if let Some(pos) = head_span.find(" of ") {
        head_span = &head_span[..pos];
    }
    let content: Vec<&str> = RE_WORD
        .find_iter(head_span)
        .map(|m| m.as_str())
        .filter(|w| {
            let lw = w.to_ascii_lowercase();
            !matches!(
                lw.as_str(),
                "a" | "an" | "the" | "this" | "that" | "these" | "those" | "very" | "quite"
            )
        })
        .collect();
    match content.last() {
        Some(last) => singularize_basic(&clean_term(last)),
        None => String::new(),
    }
}

fn extract_np_modifiers(np_text: &str) -> Vec<(String, String)> {
    let mut head_span = RE_NP_BOUNDARY.splitn(np_text, 2).next().unwrap_or(np_text);
    if let Some(pos) = head_span.find(" of ") {
        head_span = &head_span[..pos];
    }
    let words: Vec<String> = RE_WORD
        .find_iter(head_span)
        .map(|m| m.as_str().to_ascii_lowercase())
        .filter(|lw| {
            !matches!(
                lw.as_str(),
                "a" | "an"
                    | "the"
                    | "this"
                    | "that"
                    | "these"
                    | "those"
                    | "very"
                    | "quite"
                    | "type"
                    | "kind"
                    | "form"
                    | "sort"
                    | "of"
            )
        })
        .collect();
    if words.len() <= 1 {
        return Vec::new();
    }
    words[..words.len() - 1]
        .iter()
        .filter(|w| w.len() >= 2)
        .filter_map(|w| {
            let cw = clean_term(w);
            if cw.is_empty() {
                None
            } else {
                Some(("adj".to_string(), cw))
            }
        })
        .collect()
}

fn is_noisy_prose_line(line: &str) -> bool {
    let trimmed = line.trim();
    if trimmed.is_empty() || RE_URL.is_match(trimmed) || RE_NOISE_CODE.is_match(trimmed) {
        return true;
    }
    let words: usize = trimmed.split_whitespace().count();
    words < 3
}

fn has_non_ascii_script(s: &str) -> bool {
    s.chars().any(|c| {
        let code = c as u32;
        (0x0D80..=0x0DFF).contains(&code) || (0x0B80..=0x0BFF).contains(&code)
    })
}

fn split_sentences_safe(text: &str) -> Vec<String> {
    let mut masked = text.to_string();
    let mut holders: Vec<(String, String)> = Vec::new();
    while let Some(m) = RE_ABBR.find(&masked) {
        let token = format!("__ABBR{}__", holders.len());
        let orig = m.as_str().to_string();
        masked.replace_range(m.range(), &token);
        holders.push((token, orig));
    }

    let mut raw_parts: Vec<String> = Vec::new();
    let mut start = 0usize;
    let bytes = masked.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\n' {
            if i > start {
                raw_parts.push(masked[start..i].to_string());
            }
            while i < bytes.len() && bytes[i] == b'\n' {
                i += 1;
            }
            start = i;
            continue;
        }
        if matches!(b, b'.' | b'!' | b'?') {
            if let Some(next_b) = bytes.get(i + 1) {
                if next_b.is_ascii_whitespace() {
                    raw_parts.push(masked[start..=i].to_string());
                    i += 1;
                    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                        i += 1;
                    }
                    start = i;
                    continue;
                }
            }
        }
        i += 1;
    }
    if start < masked.len() {
        raw_parts.push(masked[start..].to_string());
    }

    raw_parts
        .into_iter()
        .filter_map(|mut part| {
            for (tok, orig) in &holders {
                if part.contains(tok) {
                    part = part.replace(tok, orig);
                }
            }
            let trimmed = part.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        })
        .collect()
}

/// Extract normalized structured propositions from a single document.
pub fn extract_propositions_doc(
    text: &str,
    include_extended: bool,
    max_len: usize,
) -> Vec<ExtractedPropRaw> {
    let mut found: Vec<ExtractedPropRaw> = Vec::new();
    let mut seen: HashSet<(String, String, String, bool)> = HashSet::new();

    let mut add_prop = |s_raw: &str,
                        r_raw: &str,
                        o_raw: &str,
                        sentence: &str,
                        polarity: bool,
                        modifiers: Vec<(String, String)>,
                        p_idx: usize,
                        s_idx: usize|
     -> bool {
        let subj = clean_term(s_raw);
        let obj = clean_term(o_raw);
        let mut rel = clean_term(r_raw);
        if subj.is_empty()
            || obj.is_empty()
            || rel.is_empty()
            || subj == obj
            || !is_valid_concept_term(&subj)
            || !is_valid_concept_term(&obj)
        {
            return false;
        }
        if !polarity && !rel.starts_with("not_") {
            rel = format!("not_{rel}");
        }
        let key = (subj.clone(), rel.clone(), obj.clone(), polarity);
        if !seen.insert(key) {
            return false;
        }
        let sent_trunc: String = sentence.trim().chars().take(240).collect();
        found.push(ExtractedPropRaw {
            subject: subj,
            relation: rel,
            obj,
            sentence: sent_trunc,
            polarity,
            modifiers,
            paragraph_idx: p_idx,
            sentence_idx: s_idx,
        });
        true
    };

    let raw_paras: Vec<&str> = RE_PARA_SPLIT
        .split(text)
        .filter(|p| !p.trim().is_empty())
        .collect();
    let paras: Vec<&str> = if raw_paras.is_empty() {
        vec![text]
    } else {
        raw_paras
    };

    let mut current_topic = String::new();
    let mut prev_topic = String::new();
    let mut prev_para_subject = String::new();
    let mut prev_para_plural = String::new();

    for (p_idx, para) in paras.iter().enumerate() {
        let mut body_lines: Vec<&str> = Vec::new();
        for line in para.lines() {
            let trimmed = line.trim();
            if let Some(caps) = RE_HEADING.captures(trimmed) {
                current_topic = caps
                    .get(1)
                    .map(|m| m.as_str().trim().to_string())
                    .unwrap_or_default();
            } else {
                body_lines.push(line);
            }
        }
        if current_topic != prev_topic {
            prev_topic = current_topic.clone();
            prev_para_subject.clear();
            prev_para_plural.clear();
        }
        let fallback_topic =
            if !current_topic.is_empty() && current_topic.split_whitespace().count() <= 4 {
                current_topic.clone()
            } else {
                String::new()
            };
        let mut last_subject_raw = if !prev_para_subject.is_empty() {
            prev_para_subject.clone()
        } else {
            fallback_topic.clone()
        };
        let mut last_plural_subject_raw = prev_para_plural.clone();

        let block_text = body_lines.join("\n");
        let sentences = split_sentences_safe(&block_text);
        for (s_idx, raw_trimmed) in sentences.iter().enumerate() {
            if has_non_ascii_script(raw_trimmed)
                || is_noisy_prose_line(raw_trimmed)
                || RE_HEDGE.is_match(raw_trimmed)
            {
                continue;
            }

            if let Some(gm) = RE_GLOSSARY_IS_A.captures(raw_trimmed) {
                let term = gm.get(1).map(|m| m.as_str().trim()).unwrap_or("");
                let body = gm.get(2).map(|m| m.as_str().trim()).unwrap_or("");
                if !term.is_empty() {
                    last_subject_raw = term.to_string();
                    if let Some(last_w) = term.split_whitespace().last() {
                        let lw = last_w.to_ascii_lowercase();
                        if lw.ends_with('s') && !is_invariant_s_noun(&lw) {
                            last_plural_subject_raw = term.to_string();
                        }
                    }
                }
                if let Some(m_def) = RE_GLOSSARY_BODY.captures(body) {
                    let obj = extract_head_from_np(m_def.get(1).map(|m| m.as_str()).unwrap_or(""));
                    if !obj.is_empty() && !is_garbage_obj(&obj) {
                        let excerpt: String = raw_trimmed.chars().take(120).collect();
                        add_prop(
                            &singularize_basic(&clean_term(term)),
                            "is_a",
                            &obj,
                            &excerpt,
                            true,
                            Vec::new(),
                            p_idx,
                            s_idx,
                        );
                    }
                }
                continue;
            }

            let sent = raw_trimmed.trim_start_matches(&['#', '>', '-', '*', '`', ' '][..]);
            if sent.len() < 10 || sent.len() > max_len {
                continue;
            }

            let mut sent_clean = RE_INTRO_STRIP.replace(sent, "").into_owned();
            if include_extended {
                if let Some(caps) = RE_PRON.captures(&sent_clean) {
                    let pron = caps
                        .get(1)
                        .map(|m| m.as_str().to_ascii_lowercase())
                        .unwrap_or_default();
                    let rest = caps.get(2).map(|m| m.as_str()).unwrap_or("");
                    let ant = if pron == "they" {
                        if !last_plural_subject_raw.is_empty() {
                            &last_plural_subject_raw
                        } else {
                            &last_subject_raw
                        }
                    } else {
                        &last_subject_raw
                    };
                    if !ant.is_empty() {
                        sent_clean = format!("{ant} {rest}");
                    }
                } else if let Some(caps) = RE_DEM.captures(&sent_clean) {
                    let det = caps
                        .get(1)
                        .map(|m| m.as_str().to_ascii_lowercase())
                        .unwrap_or_default();
                    let rest = caps.get(3).map(|m| m.as_str()).unwrap_or("");
                    let ant = if det == "these" {
                        if !last_plural_subject_raw.is_empty() {
                            last_plural_subject_raw.as_str()
                        } else {
                            last_subject_raw.as_str()
                        }
                    } else if !last_subject_raw.is_empty() {
                        last_subject_raw.as_str()
                    } else {
                        fallback_topic.as_str()
                    };
                    if !ant.is_empty() {
                        sent_clean = format!("{ant} {rest}");
                    }
                }
            }

            let mut matched = false;
            if let Some(caps) = RE_REL_WHO.captures(&sent_clean) {
                let subj_phrase = caps.get(1).map(|m| m.as_str().trim()).unwrap_or("");
                let head_np = caps.get(2).map(|m| m.as_str().trim()).unwrap_or("");
                let no_det = RE_LEADING_DET.replace(subj_phrase, "");
                let subj_clean = singularize_basic(&clean_term(&no_det));
                let obj_head = extract_head_from_np(head_np);
                if !subj_clean.is_empty() && !obj_head.is_empty() && !is_garbage_obj(&obj_head) {
                    let mods = extract_np_modifiers(head_np);
                    if add_prop(
                        &subj_clean,
                        "is_a",
                        &obj_head,
                        sent,
                        true,
                        mods,
                        p_idx,
                        s_idx,
                    ) {
                        last_subject_raw = subj_phrase.to_string();
                        matched = true;
                    }
                }
            }

            let negated = RE_NEGATION.is_match(&sent_clean);
            if !matched && !negated {
                if let Some(m_isa) = RE_IS_A.captures(&sent_clean) {
                    let s_raw = m_isa.get(1).map(|m| m.as_str().trim()).unwrap_or("");
                    let o_raw = m_isa.get(2).map(|m| m.as_str()).unwrap_or("");
                    let subj_words: Vec<String> = RE_SUBJ_WORD
                        .find_iter(s_raw)
                        .map(|m| m.as_str().to_ascii_lowercase())
                        .collect();
                    let subj = singularize_basic(&clean_term(s_raw));
                    let obj = extract_head_from_np(o_raw);
                    if !subj.is_empty()
                        && !obj.is_empty()
                        && subj != obj
                        && !is_garbage_obj(&obj)
                        && subj_words.len() <= 4
                        && !subj_words.iter().any(|w| is_isa_subj_noise(w))
                    {
                        let mods = extract_np_modifiers(o_raw);
                        if add_prop(&subj, "is_a", &obj, sent, true, mods, p_idx, s_idx) {
                            matched = true;
                            last_subject_raw = s_raw.to_string();
                        }
                    }
                }

                if !matched {
                    for (rel, re) in [
                        ("causes", &*RE_CAUSES),
                        ("requires", &*RE_REQUIRES),
                        ("enables", &*RE_ENABLES),
                    ] {
                        if let Some(m) = re.captures(&sent_clean) {
                            let s_m = m.get(1).map(|g| g.as_str()).unwrap_or("");
                            let o_m = m.get(2).map(|g| g.as_str()).unwrap_or("");
                            if add_prop(s_m, rel, o_m, sent, true, Vec::new(), p_idx, s_idx) {
                                matched = true;
                                last_subject_raw = s_m.to_string();
                                break;
                            }
                        }
                    }
                }
            }

            if !include_extended {
                continue;
            }

            if !matched {
                if let Some(m_rel) = RE_REL_CLAUSE_ENABLES.captures(&sent_clean) {
                    add_prop(
                        m_rel.get(1).map(|g| g.as_str()).unwrap_or(""),
                        "enables",
                        m_rel.get(2).map(|g| g.as_str()).unwrap_or(""),
                        sent,
                        true,
                        Vec::new(),
                        p_idx,
                        s_idx,
                    );
                } else if let Some(m_en) = RE_ENABLES.captures(&sent_clean) {
                    add_prop(
                        m_en.get(1).map(|g| g.as_str()).unwrap_or(""),
                        "enables",
                        m_en.get(2).map(|g| g.as_str()).unwrap_or(""),
                        sent,
                        true,
                        Vec::new(),
                        p_idx,
                        s_idx,
                    );
                }
            }

            for m_ex in RE_EXEMPLIFY.captures_iter(&sent_clean) {
                let raw_head = m_ex.get(1).map(|g| g.as_str().trim()).unwrap_or("");
                let raw_list = m_ex.get(2).map(|g| g.as_str()).unwrap_or("");
                let head_words: Vec<&str> = raw_head
                    .split_whitespace()
                    .filter(|w| {
                        !matches!(
                            w.to_ascii_lowercase().as_str(),
                            "many"
                                | "several"
                                | "various"
                                | "some"
                                | "these"
                                | "those"
                                | "the"
                                | "other"
                        )
                    })
                    .collect();
                if head_words.is_empty() {
                    continue;
                }
                let head_singular = singularize_basic(&head_words.join("_").to_ascii_lowercase());
                let head_tail = singularize_basic(&head_words.last().unwrap().to_ascii_lowercase());
                for item_raw in RE_LIST_SPLIT.split(raw_list) {
                    let trimmed = item_raw.trim().trim_matches(&['.', ',', ';', ':'][..]);
                    let iw: Vec<&str> = trimmed
                        .split_whitespace()
                        .filter(|w| {
                            !matches!(
                                w.to_ascii_lowercase().as_str(),
                                "a" | "an" | "the" | "both" | "such" | "other"
                            )
                        })
                        .collect();
                    if iw.is_empty() || iw.len() > 4 {
                        continue;
                    }
                    let iterm = iw.join("_").to_ascii_lowercase();
                    add_prop(
                        &iterm,
                        "is_a",
                        &head_singular,
                        sent,
                        true,
                        Vec::new(),
                        p_idx,
                        s_idx,
                    );
                    if head_tail != head_singular {
                        add_prop(
                            &iterm,
                            "is_a",
                            &head_tail,
                            sent,
                            true,
                            Vec::new(),
                            p_idx,
                            s_idx,
                        );
                    }
                }
            }

            for m_purp in RE_PURPOSE.captures_iter(&sent_clean) {
                let mw: Vec<&str> = m_purp
                    .get(1)
                    .map(|g| g.as_str().trim())
                    .unwrap_or("")
                    .split_whitespace()
                    .filter(|w| {
                        !matches!(
                            w.to_ascii_lowercase().as_str(),
                            "a" | "an" | "the" | "many" | "several" | "design" | "use" | "apply"
                        )
                    })
                    .collect();
                if !mw.is_empty() {
                    let subj_p = singularize_basic(&mw.join("_").to_ascii_lowercase());
                    let obj_p = m_purp.get(2).map(|g| g.as_str()).unwrap_or("");
                    add_prop(
                        &subj_p,
                        "enables",
                        obj_p,
                        sent,
                        true,
                        Vec::new(),
                        p_idx,
                        s_idx,
                    );
                }
            }

            if let Some(m_bec) = RE_BECAUSE.captures(sent.trim()) {
                let c1w: Vec<String> = RE_ALPHA
                    .find_iter(m_bec.get(1).map(|g| g.as_str()).unwrap_or(""))
                    .map(|m| m.as_str().to_ascii_lowercase())
                    .filter(|lw| {
                        !is_skip_subject(lw)
                            && !matches!(lw.as_str(), "can" | "may" | "will" | "be" | "is" | "are")
                    })
                    .collect();
                let c2w: Vec<String> = RE_ALPHA
                    .find_iter(m_bec.get(2).map(|g| g.as_str()).unwrap_or(""))
                    .map(|m| m.as_str().to_ascii_lowercase())
                    .filter(|lw| {
                        !is_skip_subject(lw)
                            && !matches!(
                                lw.as_str(),
                                "can"
                                    | "may"
                                    | "will"
                                    | "be"
                                    | "is"
                                    | "are"
                                    | "to"
                                    | "like"
                                    | "and"
                            )
                    })
                    .collect();
                if let (Some(c1), true) = (c1w.first(), c2w.len() >= 2) {
                    let target = if c2w.len() > 2 { &c2w[1] } else { &c2w[0] };
                    add_prop(c1, "causes", target, sent, true, Vec::new(), p_idx, s_idx);
                }
            }
        }

        if !last_subject_raw.is_empty() {
            prev_para_subject = last_subject_raw;
            prev_para_plural = last_plural_subject_raw;
        }
    }

    found
}

/// Extract propositions across an entire batch of `(doc_id, text)` items in parallel across CPU cores.
pub fn extract_propositions_parallel(
    docs: &[(&str, &str)],
    include_extended: bool,
    max_len: usize,
) -> Vec<Vec<ExtractedPropRaw>> {
    docs.par_iter()
        .map(|&(_doc_id, text)| extract_propositions_doc(text, include_extended, max_len))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extract_taxonomic_causal_dependency_and_exemplify() {
        let text = "\
Photosynthesis is a biochemical process that converts light into glucose.
Rust triggers memory safety. Enzymes such as amylase and catalase break down polymers.
Compilers require lexing to ensure correctness.
";
        let props = extract_propositions_doc(text, true, 600);
        assert!(props
            .iter()
            .any(|p| p.subject == "photosynthesis" && p.relation == "is_a" && p.obj == "process"));
        assert!(props
            .iter()
            .any(|p| p.subject == "rust" && p.relation == "causes" && p.obj == "memory"));
        assert!(props
            .iter()
            .any(|p| p.subject == "amylase" && p.relation == "is_a" && p.obj == "enzyme"));
        assert!(props
            .iter()
            .any(|p| p.subject == "compilers" && p.relation == "requires" && p.obj == "lexing"));
    }

    #[test]
    fn test_parallel_batch_preserves_order() {
        let docs = vec![
            ("d1", "A whale is a mammal."),
            ("d2", "Friction causes heat."),
        ];
        let batch = extract_propositions_parallel(&docs, true, 600);
        assert_eq!(batch.len(), 2);
        assert_eq!(batch[0][0].subject, "whale");
        assert_eq!(batch[1][0].relation, "causes");
    }
}
