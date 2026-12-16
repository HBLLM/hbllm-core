//! Word-blind, script-agnostic construction template matcher and Plotkin-style
//! surface anti-unifier for Pure-HCIR conversational pragmatics.
//!
//! Zero natural-language lexical tables, stopwords, or word lists exist here.
//! All surface tokens, templates, and responses come exclusively from graph
//! `ConstructionNode`s hydrated from `.hcir` seeds or learned bottom-up.

use std::collections::{BTreeMap, HashMap, HashSet};

#[derive(Debug, Clone, PartialEq, Eq)]
struct TokenSpan {
    norm: String,
    raw: String,
}

#[inline]
fn is_strip_punct(ch: char) -> bool {
    ch.is_ascii_punctuation()
        || matches!(
            ch,
            '؟' | '。'
                | '、'
                | '！'
                | '？'
                | '…'
                | '—'
                | '–'
                | '“'
                | '”'
                | '‘'
                | '’'
                | '«'
                | '»'
                | '¿'
                | '¡'
                | '।'
        )
}

/// Tokenize arbitrary Unicode script while preserving Indic combining vowel signs (Mn/Mc).
fn tokenize_surface(text: &str) -> Vec<TokenSpan> {
    let mut out = Vec::new();
    for part in text.split_whitespace() {
        let trimmed = part.trim_matches(is_strip_punct);
        if trimmed.is_empty() {
            continue;
        }
        out.push(TokenSpan {
            norm: trimmed.to_lowercase(),
            raw: trimmed.to_string(),
        });
    }
    out
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TemplatePart {
    Literal(String),
    Slot { name: String, optional: bool },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MatchBudget {
    pub max_input_bytes: usize,
    pub max_tokens: usize,
    pub max_template_parts: usize,
    pub max_slots: usize,
    pub max_templates: usize,
    pub max_steps: usize,
    pub max_pairs: usize,
}

impl Default for MatchBudget {
    fn default() -> Self {
        Self {
            max_input_bytes: 32_768,
            max_tokens: 128,
            max_template_parts: 32,
            max_slots: 8,
            max_templates: 1_000,
            max_steps: 4_096,
            max_pairs: 2_000,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MatchStats {
    pub budget_exceeded: bool,
    pub reason: String,
    pub steps_used: usize,
    pub templates_evaluated: usize,
    pub truncated_templates: usize,
    pub rejected_duplicate_slot_templates: usize,
    pub truncated_tokens: bool,
}

fn parse_template_parts_checked(template: &str) -> (Vec<TemplatePart>, bool, usize) {
    let mut parts = Vec::new();
    let mut seen_slots: HashSet<String> = HashSet::new();
    let mut has_duplicate_slot = false;
    let mut slot_count = 0usize;
    for raw_part in template.split_whitespace() {
        let trimmed = raw_part.trim();
        if trimmed.starts_with('{') && trimmed.ends_with('}') && trimmed.len() > 2 {
            let inner = &trimmed[1..trimmed.len() - 1];
            let (name, optional) = if let Some(stripped) = inner.strip_suffix('?') {
                (stripped.trim().to_string(), true)
            } else {
                (inner.trim().to_string(), false)
            };
            if !name.is_empty() {
                let norm_slot = name.to_lowercase();
                if !seen_slots.insert(norm_slot) {
                    has_duplicate_slot = true;
                }
                slot_count += 1;
                parts.push(TemplatePart::Slot { name, optional });
                continue;
            }
        }
        for tok in tokenize_surface(trimmed) {
            parts.push(TemplatePart::Literal(tok.norm));
        }
    }
    (parts, has_duplicate_slot, slot_count)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MatchStatus {
    Matched(usize),
    NoMatch,
    StepBudgetExceeded,
}

/// Align utterance tokens against template parts using memoized failed-state chart DP
/// within explicit step bounds (eliminates exponential backtracking on optional/multi slots).
#[allow(clippy::too_many_arguments)]
fn match_parts_memoized(
    parts: &[TemplatePart],
    p_idx: usize,
    tokens: &[TokenSpan],
    t_idx: usize,
    bindings: &mut Vec<(String, String)>,
    failed_states: &mut HashSet<(usize, usize)>,
    steps: &mut usize,
    max_steps: usize,
) -> MatchStatus {
    if *steps >= max_steps {
        return MatchStatus::StepBudgetExceeded;
    }
    *steps += 1;

    if p_idx == parts.len() {
        return if t_idx == tokens.len() {
            MatchStatus::Matched(bindings.len())
        } else {
            MatchStatus::NoMatch
        };
    }

    if failed_states.contains(&(p_idx, t_idx)) {
        return MatchStatus::NoMatch;
    }

    // Early pruning using minimum remaining required tokens (literals + required slots).
    let remaining_min_tokens: usize = parts[p_idx..]
        .iter()
        .map(|p| match p {
            TemplatePart::Literal(_) => 1,
            TemplatePart::Slot { optional, .. } => usize::from(!*optional),
        })
        .sum();
    if t_idx + remaining_min_tokens > tokens.len() {
        failed_states.insert((p_idx, t_idx));
        return MatchStatus::NoMatch;
    }

    match &parts[p_idx] {
        TemplatePart::Literal(lit) => {
            if t_idx < tokens.len() && tokens[t_idx].norm == *lit {
                let res = match_parts_memoized(
                    parts,
                    p_idx + 1,
                    tokens,
                    t_idx + 1,
                    bindings,
                    failed_states,
                    steps,
                    max_steps,
                );
                if matches!(res, MatchStatus::NoMatch) {
                    failed_states.insert((p_idx, t_idx));
                }
                return res;
            }
            failed_states.insert((p_idx, t_idx));
            MatchStatus::NoMatch
        }
        TemplatePart::Slot { name, optional } => {
            let remaining_min_after = parts[p_idx + 1..]
                .iter()
                .filter(|p| matches!(p, TemplatePart::Literal(_)))
                .count();
            let max_end = tokens.len().saturating_sub(remaining_min_after);

            let try_lengths: Vec<usize> = if p_idx + 1 == parts.len() {
                let len = tokens.len().saturating_sub(t_idx);
                if *optional && len == 0 {
                    vec![0]
                } else if len >= 1 {
                    vec![len]
                } else {
                    vec![]
                }
            } else {
                let mut v = Vec::new();
                for end in (t_idx + 1)..=max_end {
                    v.push(end - t_idx);
                }
                if *optional {
                    v.push(0);
                }
                v
            };

            for span_len in try_lengths {
                let saved_len = bindings.len();
                if span_len > 0 {
                    let captured = tokens[t_idx..t_idx + span_len]
                        .iter()
                        .map(|t| t.raw.as_str())
                        .collect::<Vec<_>>()
                        .join(" ");
                    bindings.push((name.clone(), captured));
                }
                match match_parts_memoized(
                    parts,
                    p_idx + 1,
                    tokens,
                    t_idx + span_len,
                    bindings,
                    failed_states,
                    steps,
                    max_steps,
                ) {
                    MatchStatus::Matched(res) => return MatchStatus::Matched(res),
                    MatchStatus::StepBudgetExceeded => {
                        bindings.truncate(saved_len);
                        return MatchStatus::StepBudgetExceeded;
                    }
                    MatchStatus::NoMatch => {
                        bindings.truncate(saved_len);
                    }
                }
            }
            failed_states.insert((p_idx, t_idx));
            MatchStatus::NoMatch
        }
    }
}

fn contains_contiguous(haystack: &[TokenSpan], needle: &[TokenSpan]) -> bool {
    if needle.is_empty() || needle.len() > haystack.len() {
        return false;
    }
    haystack
        .windows(needle.len())
        .any(|win| win.iter().zip(needle.iter()).all(|(a, b)| a.norm == b.norm))
}

pub type MatchResult = (String, f64, bool, Vec<(String, String)>);
type AnchorItem<'a> = &'a (Vec<TokenSpan>, String);
type AnchorBuckets<'a> = HashMap<(usize, String), Vec<AnchorItem<'a>>>;

/// Bounded, memoized template matcher returning both ranked matches and budget telemetry.
pub fn match_construction_templates_bounded(
    utterance: &str,
    templates: &[(String, String, Vec<String>, f64)],
    min_score: f64,
    budget: MatchBudget,
) -> (Vec<MatchResult>, MatchStats) {
    let mut stats = MatchStats::default();
    if utterance.len() > budget.max_input_bytes {
        stats.budget_exceeded = true;
        stats.reason = format!(
            "input_bytes_exceeded:{}>{}",
            utterance.len(),
            budget.max_input_bytes
        );
        return (Vec::new(), stats);
    }

    let mut utt_tokens = tokenize_surface(utterance);
    if utt_tokens.is_empty() {
        return (Vec::new(), stats);
    }
    if utt_tokens.len() > budget.max_tokens {
        stats.budget_exceeded = true;
        stats.truncated_tokens = true;
        stats.reason = format!(
            "input_tokens_exceeded:{}>{}",
            utt_tokens.len(),
            budget.max_tokens
        );
        utt_tokens.truncate(budget.max_tokens);
        return (Vec::new(), stats);
    }

    let utt_set: HashSet<&str> = utt_tokens.iter().map(|t| t.norm.as_str()).collect();
    let mut results: Vec<MatchResult> = Vec::new();
    let eval_limit = templates.len().min(budget.max_templates);
    if templates.len() > budget.max_templates {
        stats.budget_exceeded = true;
        stats.truncated_templates = templates.len() - budget.max_templates;
        if stats.reason.is_empty() {
            stats.reason = format!(
                "templates_exceeded:{}>{}",
                templates.len(),
                budget.max_templates
            );
        }
    }

    for (cxn_id, syntactic_template, triggers, prior_weight) in &templates[..eval_limit] {
        stats.templates_evaluated += 1;
        let mut best_base: f64 = 0.0;
        let mut best_exact = false;
        let mut best_bindings: Vec<(String, String)> = Vec::new();

        // 1. Check syntactic template match if non-empty and within structural bounds
        let (parts, has_duplicate_slot, slot_count) =
            parse_template_parts_checked(syntactic_template);
        if has_duplicate_slot {
            stats.rejected_duplicate_slot_templates += 1;
            continue;
        }
        if !parts.is_empty() {
            if parts.len() > budget.max_template_parts || slot_count > budget.max_slots {
                stats.budget_exceeded = true;
                stats.truncated_templates += 1;
                if stats.reason.is_empty() {
                    stats.reason = format!(
                        "template_complexity_exceeded:parts={}/slots={}",
                        parts.len(),
                        slot_count
                    );
                }
                continue;
            }
            let literal_count = parts
                .iter()
                .filter(|p| matches!(p, TemplatePart::Literal(_)))
                .count();
            let mut bindings = Vec::new();
            let mut failed_states: HashSet<(usize, usize)> = HashSet::new();
            let mut steps = 0usize;
            let status = match_parts_memoized(
                &parts,
                0,
                &utt_tokens,
                0,
                &mut bindings,
                &mut failed_states,
                &mut steps,
                budget.max_steps,
            );
            stats.steps_used = stats.steps_used.saturating_add(steps);
            match status {
                MatchStatus::Matched(_) => {
                    if literal_count > 0 {
                        best_base = if slot_count == 0 { 1.0 } else { 0.96 };
                        best_exact = true;
                        best_bindings = bindings;
                    } else if slot_count > 0 && triggers.is_empty() {
                        // Catch-all slot template such as "{utterance}" (used by fallback probes)
                        best_base = 0.58;
                        best_exact = false;
                        best_bindings = bindings;
                    }
                }
                MatchStatus::StepBudgetExceeded => {
                    stats.budget_exceeded = true;
                    stats.truncated_templates += 1;
                    if stats.reason.is_empty() {
                        stats.reason = format!("dp_step_budget_exceeded:{}", budget.max_steps);
                    }
                }
                MatchStatus::NoMatch => {}
            }
        }

        // 2. Check bounded trigger phrases (exact full match vs contiguous subspan vs token overlap)
        for trig in triggers.iter().take(64) {
            let trig_tokens = tokenize_surface(trig);
            if trig_tokens.is_empty() || trig_tokens.len() > budget.max_tokens {
                continue;
            }
            if utt_tokens.len() == trig_tokens.len()
                && utt_tokens
                    .iter()
                    .zip(trig_tokens.iter())
                    .all(|(a, b)| a.norm == b.norm)
            {
                if 1.0 > best_base {
                    best_base = 1.0;
                    best_exact = true;
                    best_bindings.clear();
                }
            } else if contains_contiguous(&utt_tokens, &trig_tokens) {
                let coverage = (trig_tokens.len() as f64) / (utt_tokens.len() as f64);
                let subspan_score = (0.72 + 0.16 * coverage).min(0.88);
                if subspan_score > best_base {
                    best_base = subspan_score;
                    best_exact = false;
                }
            } else {
                let trig_set: HashSet<&str> = trig_tokens.iter().map(|t| t.norm.as_str()).collect();
                let inter = utt_set.intersection(&trig_set).count();
                if inter > 0 {
                    let union = utt_set.union(&trig_set).count().max(1);
                    let jaccard = (inter as f64) / (union as f64);
                    let score = (0.50 + 0.35 * jaccard).min(0.84);
                    if score > best_base {
                        best_base = score;
                    }
                }
            }
        }

        if best_base >= min_score {
            let prior_factor = 0.85 + 0.15 * prior_weight.clamp(0.0, 1.0);
            let final_score = if best_exact && (best_base - 1.0).abs() < 1e-9 {
                0.95 + 0.05 * prior_weight.clamp(0.0, 1.0)
            } else {
                best_base * prior_factor
            };
            results.push((cxn_id.clone(), final_score, best_exact, best_bindings));
        }
    }

    results.sort_by(|a, b| {
        b.2.cmp(&a.2)
            .then_with(|| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal))
            .then_with(|| a.0.cmp(&b.0))
    });
    (results, stats)
}

/// Match an utterance against construction templates `(id, syntactic_template, trigger_tokens, prior_weight)`.
pub fn match_construction_templates(
    utterance: &str,
    templates: &[(String, String, Vec<String>, f64)],
    min_score: f64,
) -> Vec<MatchResult> {
    match_construction_templates_bounded(utterance, templates, min_score, MatchBudget::default()).0
}

/// Plotkin LGG-style surface anti-unifier over `(input_turn, reply_turn)` pairs.
/// Returns `(input_template, ranked_response_templates, support_count)` sorted descending.
pub fn anti_unify_surface_pairs(
    pairs: &[(String, String)],
    min_support: usize,
) -> Vec<(String, Vec<String>, usize)> {
    let threshold = min_support.max(1);
    let max_pairs = MatchBudget::default().max_pairs;
    let bounded_slice = if pairs.len() > max_pairs {
        &pairs[..max_pairs]
    } else {
        pairs
    };

    // Phase A: Exact normalized input clusters
    let mut exact_clusters: HashMap<String, Vec<(String, String)>> = HashMap::new();
    // Phase B: Fixed-length pattern bucket (len, first_token) & (len, last_token) for slot generalization
    let mut tokenized_pairs: Vec<(Vec<TokenSpan>, String)> =
        Vec::with_capacity(bounded_slice.len());

    for (inp, rep) in bounded_slice {
        if inp.len() > 8_192 || rep.len() > 8_192 {
            continue;
        }
        let inp_toks = tokenize_surface(inp);
        let rep_trimmed = rep.trim();
        if inp_toks.is_empty() || inp_toks.len() > 64 || rep_trimmed.is_empty() {
            continue;
        }
        let norm_key = inp_toks
            .iter()
            .map(|t| t.norm.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        exact_clusters.entry(norm_key).or_default().push((
            inp_toks
                .iter()
                .map(|t| t.raw.as_str())
                .collect::<Vec<_>>()
                .join(" "),
            rep_trimmed.to_string(),
        ));
        tokenized_pairs.push((inp_toks, rep_trimmed.to_string()));
    }

    let mut out: Vec<(String, Vec<String>, usize)> = Vec::new();
    let mut covered_exact_keys: HashSet<String> = HashSet::new();

    for (norm_key, group) in &exact_clusters {
        if group.len() < threshold {
            continue;
        }
        covered_exact_keys.insert(norm_key.clone());
        let mut reply_counts: HashMap<&str, usize> = HashMap::new();
        for (_, rep) in group {
            *reply_counts.entry(rep.as_str()).or_insert(0) += 1;
        }
        let mut ranked_replies: Vec<(&str, usize)> = reply_counts.into_iter().collect();
        ranked_replies.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
        out.push((
            norm_key.clone(),
            ranked_replies
                .into_iter()
                .take(6)
                .map(|(r, _)| r.to_string())
                .collect(),
            group.len(),
        ));
    }

    // Phase B: Generalized slot patterns by grouping uncovered same-length turns sharing >= 1 anchor token
    let mut by_len: BTreeMap<usize, Vec<&(Vec<TokenSpan>, String)>> = BTreeMap::new();
    for item in &tokenized_pairs {
        if item.0.len() >= 2 && item.0.len() <= 12 {
            by_len.entry(item.0.len()).or_default().push(item);
        }
    }

    let mut seen_templates: HashSet<String> = exact_clusters
        .iter()
        .filter(|(_, v)| v.len() >= threshold)
        .map(|(k, _)| k.clone())
        .collect();

    for (_len, items) in by_len {
        if items.len() < threshold {
            continue;
        }
        // Bucket by (position_0_norm) and by (last_pos_norm)
        let mut anchor_buckets: AnchorBuckets<'_> = HashMap::new();
        for &item in &items {
            anchor_buckets
                .entry((0, item.0[0].norm.clone()))
                .or_default()
                .push(item);
            let last_idx = item.0.len() - 1;
            if last_idx > 0 {
                anchor_buckets
                    .entry((last_idx, item.0[last_idx].norm.clone()))
                    .or_default()
                    .push(item);
            }
        }

        for (_anchor_key, bucket) in anchor_buckets {
            if bucket.len() < threshold {
                continue;
            }
            // Check distinct surface variations inside this bucket
            let distinct_inputs: HashSet<String> = bucket
                .iter()
                .map(|(toks, _)| {
                    toks.iter()
                        .map(|t| t.norm.as_str())
                        .collect::<Vec<_>>()
                        .join(" ")
                })
                .collect();
            if distinct_inputs.len() < 2 {
                continue;
            }

            let tok_len = bucket[0].0.len();
            let mut slot_positions: Vec<usize> = Vec::new();
            let mut tpl_parts: Vec<String> = Vec::with_capacity(tok_len);
            let mut literal_count = 0usize;

            for pos in 0..tok_len {
                let first = &bucket[0].0[pos].norm;
                if bucket.iter().all(|(toks, _)| toks[pos].norm == *first) {
                    tpl_parts.push(first.clone());
                    literal_count += 1;
                } else {
                    let slot_idx = slot_positions.len();
                    slot_positions.push(pos);
                    tpl_parts.push(format!("{{slot_{slot_idx}}}"));
                }
            }

            if literal_count == 0 || slot_positions.is_empty() || slot_positions.len() > 2 {
                continue;
            }
            let input_tpl = tpl_parts.join(" ");
            if !seen_templates.insert(input_tpl.clone()) {
                continue;
            }

            // Generalize replies if a varying input slot token appears inside the paired reply
            let mut rep_counts: HashMap<String, usize> = HashMap::new();
            for (toks, rep) in &bucket {
                let mut gen_rep = rep.clone();
                let rep_toks = tokenize_surface(rep);
                for (slot_idx, &pos) in slot_positions.iter().enumerate() {
                    let val_norm = &toks[pos].norm;
                    let val_raw = &toks[pos].raw;
                    if let Some(matched) = rep_toks.iter().find(|rt| rt.norm == *val_norm) {
                        gen_rep = gen_rep.replacen(
                            matched.raw.as_str(),
                            &format!("{{slot_{slot_idx}}}"),
                            1,
                        );
                    } else if let Some(idx) =
                        gen_rep.to_lowercase().find(val_raw.to_lowercase().as_str())
                    {
                        let end = idx + val_raw.len();
                        if end <= gen_rep.len()
                            && gen_rep.is_char_boundary(idx)
                            && gen_rep.is_char_boundary(end)
                        {
                            gen_rep.replace_range(idx..end, &format!("{{slot_{slot_idx}}}"));
                        }
                    }
                }
                *rep_counts.entry(gen_rep).or_insert(0) += 1;
            }

            let mut ranked_reps: Vec<(String, usize)> = rep_counts.into_iter().collect();
            ranked_reps.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            out.push((
                input_tpl,
                ranked_reps.into_iter().take(6).map(|(r, _)| r).collect(),
                bucket.len(),
            ));
        }
    }

    out.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sinhala_tamil_combining_marks_preserved() {
        let si_toks = tokenize_surface("ආයුබෝවන්! කොහොමද?");
        assert_eq!(si_toks.len(), 2);
        assert_eq!(si_toks[0].raw, "ආයුබෝවන්");
        assert_eq!(si_toks[1].raw, "කොහොමද");

        let ta_toks = tokenize_surface("வணக்கம், எப்படி இருக்கிறீர்கள்?");
        assert_eq!(ta_toks.len(), 3);
        assert_eq!(ta_toks[0].raw, "வணக்கம்");
        assert_eq!(ta_toks[1].raw, "எப்படி");
        assert_eq!(ta_toks[2].raw, "இருக்கிறீர்கள்");
    }

    #[test]
    fn test_match_slot_template_and_invented_language() {
        let templates = vec![
            (
                "cxn_zorp".to_string(),
                "zorp".to_string(),
                vec!["zorp".to_string()],
                0.9,
            ),
            (
                "cxn_blim".to_string(),
                "blim {slot_0}".to_string(),
                vec!["blim".to_string()],
                0.8,
            ),
        ];

        let m1 = match_construction_templates("zorp!", &templates, 0.55);
        assert_eq!(m1[0].0, "cxn_zorp");
        assert!(m1[0].2);

        let m2 = match_construction_templates("blim koro?", &templates, 0.55);
        assert_eq!(m2[0].0, "cxn_blim");
        assert!(m2[0].2);
        assert_eq!(m2[0].3, vec![("slot_0".to_string(), "koro".to_string())]);
    }

    #[test]
    fn test_anti_unify_surface_pairs_generalizes_slots() {
        let pairs = vec![
            ("blim koro?".to_string(), "floo koro!".to_string()),
            ("blim tara?".to_string(), "floo tara!".to_string()),
            ("zorp!".to_string(), "krax!".to_string()),
            ("zorp!".to_string(), "krax!".to_string()),
        ];
        let induced = anti_unify_surface_pairs(&pairs, 2);
        assert!(induced.iter().any(|(tpl, reps, sup)| {
            tpl == "zorp" && reps == &vec!["krax!".to_string()] && *sup == 2
        }));
        assert!(induced.iter().any(|(tpl, reps, sup)| {
            tpl == "blim {slot_0}" && reps == &vec!["floo {slot_0}!".to_string()] && *sup == 2
        }));
    }

    #[test]
    fn test_memoized_matcher_handles_adversarial_near_miss_and_duplicate_slots() {
        // Adversarial 22-token utterance with 7 optional/multi slots and mismatch on last token
        let adv_tpl = "{s0?} {s1?} {s2?} {s3?} {s4?} {s5?} {s6?} anchor_end".to_string();
        let long_utt = (0..22)
            .map(|i| format!("tok{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        let (res, stats) = match_construction_templates_bounded(
            &long_utt,
            &[("adv".to_string(), adv_tpl, vec![], 0.9)],
            0.55,
            MatchBudget::default(),
        );
        assert!(res.is_empty());
        assert!(!stats.budget_exceeded);
        assert!(stats.steps_used < 2_500);

        // Duplicate slot name rejected deterministically
        let dup_tpl = "hello {x} and {x}".to_string();
        let (dup_res, dup_stats) = match_construction_templates_bounded(
            "hello world and moon",
            &[("dup".to_string(), dup_tpl, vec![], 0.9)],
            0.55,
            MatchBudget::default(),
        );
        assert!(dup_res.is_empty());
        assert_eq!(dup_stats.rejected_duplicate_slot_templates, 1);
    }
}
