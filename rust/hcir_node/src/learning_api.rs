//! Authenticated HTTP surface over HBLLM's existing Rust learning system
//! (`ConstructionGrammar`, `anti_unify_tokens`, `induce_repeated_skills` traces,
//! `PromotionGovernor`/`promote_skill`, `fold_trace_with_library`, `resolve_4_step`)
//! plus language-blind dialogue/slot helpers shared with `/v1/chat/completions`.
//!
//! Zero Python, zero new Cargo deps, zero hardcoded natural-language strings, `#![forbid(unsafe_code)]`.

use std::collections::{BTreeMap, BTreeSet};

use hbllm_hcir_codec::{
    detect_unicode_script_name, normalize_language_tag, tokenize_with_spans, verify_stream,
    Instruction, InstructionStream, LexicalIndex, Opcode, StreamLimits,
};
use hbllm_hcir_cognition::{
    anti_unify_lcs, anti_unify_tokens, construction_to_graph_ops, episode_to_node,
    fold_trace_with_library, hydrate_construction_grammar_from_graph, hydrate_promotion_governor,
    hydrate_reasoning_engine, hydrate_world_model, is_permitted_experience_source,
    lookup_concepts_for_form, node_to_form, split_unicode_clauses, ConstructionGrammar,
    ConstructionTemplate, EvidenceRetriever, InducedSkill, MultimodalCycleLearner,
    MultimodalLearnerConfig, RoleBoundClaim, SensorSample, TemplatePart, UnknownResolution,
    NODE_TYPE_FORM, VALIDITY_ACTIVE,
};
use hbllm_hcir_kernel::CandidatePromotion;

use crate::auth::{require_permission, OperationPermission, VerifiedGrant};
use crate::hcir_handlers::{base64_decode, HttpReply};
use crate::language_pack::MatchedIntent;
use crate::server::NodeServerState;
use crate::state_persist::{LearnedConstructionMeta, PendingActionDraft};

const MAX_TRAIN_BATCH_EPISODES: usize = 500;
const MAX_TRAIN_BATCH_CONSTRUCTIONS: usize = 200;
const MAX_ID_LEN: usize = 128;
const MAX_TEMPLATE_PARTS: usize = 64;
const MAX_VISION_RGBA_BYTES: usize = 4 * 1024 * 1024;
const MAX_AUDIO_WAV_BYTES: usize = 2 * 1024 * 1024;

/// Validate a capability identifier used in declarative constructions.
/// Returns `Err((status, msg))`: `403` for `code.python_ast` or non-declarative/privileged
/// capability namespaces so learned constructions can never silently mint executable capability
/// traces; `400` for empty/oversized/malformed identifiers.
fn validate_target_capability(cap: &str) -> Result<(), (u16, String)> {
    let trimmed = cap.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_ID_LEN {
        return Err((
            400,
            format!("target_capability must be 1..={MAX_ID_LEN} chars"),
        ));
    }
    if trimmed == "code.python_ast" {
        return Err((
            403,
            "code.python_ast is intentionally disabled in pure-Rust runtime".to_string(),
        ));
    }
    if !trimmed.bytes().all(|b| {
        b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'.' | b'_' | b':' | b'-')
    }) {
        return Err((
            400,
            format!("target_capability contains disallowed characters: {trimmed:?}"),
        ));
    }
    let declarative = trimmed.starts_with("action.")
        || trimmed.starts_with("dialogue.")
        || trimmed.starts_with("knowledge.")
        || trimmed.starts_with("memory.")
        || trimmed.starts_with("massive.")
        || trimmed.starts_with("concept:");
    if !declarative {
        return Err((
            403,
            format!(
                "learned construction target_capability must use declarative namespace (action.*, dialogue.*, knowledge.*, memory.*, massive.*, concept:*), got {trimmed:?}"
            ),
        ));
    }
    Ok(())
}

fn mark_evicted_episode_nodes(
    graph: &mut hbllm_hcir_cognition::hbllm_hcir_graph::GraphState,
    evicted_ids: &[String],
) {
    for ev_id in evicted_ids {
        let nid = hbllm_hcir_cognition::episode_node_id(ev_id);
        if let Some(mut node) = graph.get_node(&nid).cloned() {
            node.lifecycle = hbllm_hcir_cognition::VALIDITY_FORGOTTEN.to_string();
            node.properties.insert(
                "forgotten_reason".to_string(),
                "capacity_evicted".to_string(),
            );
            *graph = graph.with_node_added(node);
        }
    }
}

fn normalize_and_validate_parts(raw_parts: Vec<TemplatePart>) -> Result<Vec<TemplatePart>, String> {
    if raw_parts.is_empty() || raw_parts.len() > MAX_TEMPLATE_PARTS {
        return Err(format!(
            "parts must contain 1..={MAX_TEMPLATE_PARTS} TemplatePart items"
        ));
    }
    let mut norm_parts = Vec::with_capacity(raw_parts.len());
    let mut literal_count = 0usize;
    for pt in raw_parts {
        match pt {
            TemplatePart::Literal { token } => {
                let norm = word_tokens(&token).into_iter().next().unwrap_or_default();
                if norm.is_empty() {
                    return Err("literal part token must contain an indexable word".to_string());
                }
                literal_count += 1;
                norm_parts.push(TemplatePart::Literal { token: norm });
            }
            TemplatePart::Slot { name } => {
                let n = name.trim();
                if n.is_empty() || n.len() > 64 {
                    return Err("slot name must be 1..=64 chars".to_string());
                }
                norm_parts.push(TemplatePart::Slot {
                    name: n.to_string(),
                });
            }
        }
    }
    if literal_count == 0 {
        return Err("construction template must contain at least 1 literal anchor".to_string());
    }
    Ok(norm_parts)
}

fn upsert_graph_node_and_edges(
    graph: &mut hbllm_hcir_cognition::hbllm_hcir_graph::GraphState,
    node: hbllm_hcir_cognition::hbllm_hcir_graph::FastNode,
    edges: Vec<hbllm_hcir_cognition::hbllm_hcir_graph::FastEdge>,
) {
    let mut next = graph.with_node_added(node);
    for edge in edges {
        next = next.with_edge_added(edge);
    }
    *graph = next;
}

fn build_trace_node(
    trace_id: &str,
    stream_json: String,
) -> hbllm_hcir_cognition::hbllm_hcir_graph::FastNode {
    hbllm_hcir_cognition::hbllm_hcir_graph::FastNode {
        id: format!("trace:{trace_id}"),
        node_type: "instruction_trace".to_string(),
        lifecycle: VALIDITY_ACTIVE.to_string(),
        properties: std::collections::HashMap::from([("stream_json".to_string(), stream_json)]),
        created_at: 1.0,
    }
}

/// Resolve language tag strictly from explicit hint, pack manifest script defaults,
/// session active language, or pack default locale — zero hardcoded locale table in Rust.
pub fn resolve_chat_language(
    explicit_hint: Option<&str>,
    session_active_lang: Option<&str>,
    text: &str,
    pack: Option<&crate::language_pack::LanguagePackStore>,
) -> String {
    if let Some(hint) = explicit_hint {
        let norm = normalize_language_tag(hint);
        if !norm.is_empty() && norm != "und" {
            return norm;
        }
    }
    if let Some(p) = pack {
        let mut counts: BTreeMap<&'static str, usize> = BTreeMap::new();
        for ch in text.chars().filter(|c| c.is_alphabetic()) {
            let s = detect_unicode_script_name(ch);
            if !matches!(s, "other" | "numeric" | "punctuation") {
                *counts.entry(s).or_insert(0) += 1;
            }
        }
        if let Some((detected, _)) = counts.into_iter().max_by_key(|(_, n)| *n) {
            if let Some(mapped) = p.infer_locale_for_script(detected) {
                return mapped.to_string();
            }
        }
    }
    if let Some(prev) = session_active_lang {
        let norm = normalize_language_tag(prev);
        if !norm.is_empty() && norm != "und" {
            return norm;
        }
    }
    pack.and_then(|p| p.default_locale())
        .unwrap_or("und")
        .to_string()
}

/// Tokenize text into Unicode-folded word tokens using `hcir_codec`.
pub fn word_tokens(text: &str) -> Vec<String> {
    tokenize_with_spans(text)
        .into_iter()
        .filter(|t| t.is_word && !t.normalized.is_empty())
        .map(|t| t.normalized)
        .collect()
}

/// Match workspace-learned `ConstructionGrammar` templates (tenant-trained rules win over base pack).
pub fn match_workspace_construction(
    grammar: &ConstructionGrammar,
    meta: &BTreeMap<String, LearnedConstructionMeta>,
    lang: &str,
    tokens: &[String],
    stripped_tokens: &[String],
) -> Option<MatchedIntent> {
    let norm_lang = normalize_language_tag(lang);
    let primary = norm_lang.split('-').next().unwrap_or(&norm_lang);
    let try_seq = |seq: &[String]| -> Option<MatchedIntent> {
        if seq.is_empty() {
            return None;
        }
        let mut best: Option<(usize, u8, MatchedIntent)> = None;
        for tmpl in grammar.templates() {
            let tlang = normalize_language_tag(&tmpl.language_tag);
            if tlang != "*" && tlang != norm_lang && tlang != primary {
                continue;
            }
            if tmpl.parts.len() != seq.len() {
                continue;
            }
            let mut matched = true;
            let mut lit_count = 0usize;
            let mut has_slot = false;
            let mut bindings = BTreeMap::new();
            for (part, tok) in tmpl.parts.iter().zip(seq.iter()) {
                match part {
                    TemplatePart::Literal { token } => {
                        if token == tok {
                            lit_count += 1;
                        } else {
                            matched = false;
                            break;
                        }
                    }
                    TemplatePart::Slot { name } => {
                        has_slot = true;
                        bindings.insert(name.clone(), tok.clone());
                    }
                }
            }
            if !matched {
                continue;
            }
            let m = meta.get(&tmpl.id);
            let exact_full = m.is_some_and(|x| x.exact_full_match);
            let allowed = if exact_full || has_slot {
                lit_count >= 1
            } else {
                lit_count >= 2
            };
            if !allowed {
                continue;
            }
            let rank =
                u8::from(exact_full) + u8::from(tmpl.target_capability.starts_with("action."));
            let cand = MatchedIntent {
                template_id: tmpl.id.clone(),
                target_capability: tmpl.target_capability.clone(),
                intent: m.map(|x| x.intent.clone()).unwrap_or_default(),
                domain: m.map(|x| x.domain.clone()).unwrap_or_default(),
                bindings,
                exact_full_match: exact_full,
            };
            if best
                .as_ref()
                .is_none_or(|(bl, br, _)| (lit_count, rank) > (*bl, *br))
            {
                best = Some((lit_count, rank, cand));
            }
        }
        best.map(|(_, _, m)| m)
    };
    try_seq(tokens).or_else(|| {
        if stripped_tokens != tokens {
            try_seq(stripped_tokens)
        } else {
            None
        }
    })
}

/// Language-blind structural slot extractor for email, ISO/slash dates, and ASCII quantities.
pub fn extract_structural_slots(text: &str) -> BTreeMap<String, String> {
    let mut slots = BTreeMap::new();
    for raw in text.split_whitespace() {
        let tok = raw.trim_matches(|c: char| {
            matches!(
                c,
                ',' | ';' | ':' | '(' | ')' | '[' | ']' | '"' | '\'' | '?' | '!'
            )
        });
        if tok.is_empty() {
            continue;
        }
        if !slots.contains_key("email")
            && tok.contains('@')
            && tok
                .split_once('@')
                .is_some_and(|(l, r)| !l.is_empty() && r.contains('.'))
        {
            slots.insert("email".to_string(), tok.trim_end_matches('.').to_string());
            continue;
        }
        if !slots.contains_key("date") && is_date_token(tok) {
            slots.insert("date".to_string(), tok.to_string());
            continue;
        }
        if !slots.contains_key("quantity")
            && tok.chars().all(|c| c.is_ascii_digit())
            && !tok.is_empty()
            && tok.len() <= 6
        {
            slots.insert("quantity".to_string(), tok.to_string());
        }
    }
    slots
}

fn is_date_token(tok: &str) -> bool {
    let b = tok.as_bytes();
    if b.len() == 10
        && b[4] == b'-'
        && b[7] == b'-'
        && b.iter()
            .enumerate()
            .all(|(i, c)| i == 4 || i == 7 || c.is_ascii_digit())
    {
        return true;
    }
    if b.len() == 10
        && b[2] == b'/'
        && b[5] == b'/'
        && b.iter()
            .enumerate()
            .all(|(i, c)| i == 2 || i == 5 || c.is_ascii_digit())
    {
        return true;
    }
    false
}

/// Format missing required slots from a `PendingActionDraft`.
pub fn missing_required_slots(draft: &PendingActionDraft) -> Vec<String> {
    draft
        .required_slots
        .iter()
        .filter(|s| draft.slots.get(*s).is_none_or(|v| v.trim().is_empty()))
        .cloned()
        .collect()
}

/// Build a concise deterministic slot summary (`date=2026-12-31, quantity=2`).
pub fn format_slot_summary(draft: &PendingActionDraft) -> String {
    draft
        .slots
        .iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn make_capability_trace(trace_id: &str, capability: &str) -> Result<InstructionStream, String> {
    let stream = InstructionStream {
        id: trace_id.to_string(),
        author: "learning_api".to_string(),
        description: format!("execution trace for {capability}"),
        instructions: vec![
            Instruction {
                id: "exec_0".to_string(),
                opcode: Opcode::Execute,
                params: BTreeMap::from([("capability".to_string(), serde_json::json!(capability))]),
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
    verify_stream(&stream, StreamLimits::default())
        .map_err(|e| format!("invalid generated instruction stream: {e:?}"))?;
    Ok(stream)
}

/// `POST /v1/learning/teach-construction`
/// Trains the workspace's `hcir_cognition::ConstructionGrammar` directly from explicit `parts`
/// OR automatically generalizes 2+ equal-length `examples` via `hcir_cognition::anti_unify_tokens`.
/// Note: `action.*` and `dialogue.*` `target_capability` values are declarative conversational
/// intents resolved in `/v1/chat/completions`, NOT live executable VM capability matrix targets.
pub fn handle_teach_construction(
    state: &NodeServerState,
    grant: &VerifiedGrant,
    payload: &serde_json::Value,
) -> HttpReply {
    if let Err(e) = require_permission(grant, OperationPermission::LearningWrite) {
        return HttpReply::json(403, "Forbidden", &serde_json::json!({"error": e}));
    }
    let lang = payload
        .get("language_tag")
        .and_then(|v| v.as_str())
        .map(normalize_language_tag)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "*".to_string());
    let Some(target_capability) = payload
        .get("target_capability")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return HttpReply::json(
            400,
            "Bad Request",
            &serde_json::json!({"error": "target_capability is required"}),
        );
    };
    if let Err((code, msg)) = validate_target_capability(target_capability) {
        let reason = if code == 403 {
            "Forbidden"
        } else {
            "Bad Request"
        };
        return HttpReply::json(code, reason, &serde_json::json!({"error": msg}));
    }
    let intent = payload
        .get("intent")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let domain = payload
        .get("domain")
        .and_then(|v| v.as_str())
        .unwrap_or("workspace")
        .to_string();
    let exact_full_match = payload
        .get("exact_full_match")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let slot_names_override: Vec<String> = payload
        .get("slot_names")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();

    let (parts, anti_unified_pattern, example_count, alignment_mode) = if let Some(raw_parts) =
        payload.get("parts")
    {
        match serde_json::from_value::<Vec<TemplatePart>>(raw_parts.clone()) {
            Ok(p) => match normalize_and_validate_parts(p) {
                Ok(norm_parts) => (norm_parts, Vec::new(), 1u64, "explicit_parts"),
                Err(msg) => {
                    return HttpReply::json(400, "Bad Request", &serde_json::json!({"error": msg}));
                }
            },
            _ => {
                return HttpReply::json(
                    400,
                    "Bad Request",
                    &serde_json::json!({"error": "parts must be a non-empty array of TemplatePart"}),
                );
            }
        }
    } else if let Some(ex_arr) = payload.get("examples").and_then(|v| v.as_array()) {
        let tokenized: Vec<Vec<String>> = ex_arr
            .iter()
            .filter_map(|x| x.as_str())
            .map(word_tokens)
            .filter(|v| !v.is_empty())
            .collect();
        if tokenized.len() < 2 {
            return HttpReply::json(
                400,
                "Bad Request",
                &serde_json::json!({"error": "examples requires at least 2 non-empty utterances"}),
            );
        }
        let ref_len = tokenized[0].len();
        let equal_len = tokenized.iter().all(|t| t.len() == ref_len);
        let a_refs: Vec<&str> = tokenized[0].iter().map(String::as_str).collect();
        let b_refs: Vec<&str> = tokenized[1].iter().map(String::as_str).collect();
        let (unified, mode) = if equal_len {
            let mut acc = anti_unify_tokens(&a_refs, &b_refs);
            for extra in tokenized.iter().skip(2) {
                let u_refs: Vec<&str> = acc.iter().map(String::as_str).collect();
                let e_refs: Vec<&str> = extra.iter().map(String::as_str).collect();
                let next = anti_unify_tokens(&u_refs, &e_refs);
                acc = acc
                    .into_iter()
                    .zip(next)
                    .map(|(prev, cur)| if prev.starts_with("?v") { prev } else { cur })
                    .collect();
            }
            if acc
                .iter()
                .all(|t| t.starts_with("?v") || t.starts_with("?*v"))
            {
                return HttpReply::json(
                    400,
                    "Bad Request",
                    &serde_json::json!({"error": "anti_unify_tokens found no common anchor tokens across examples"}),
                );
            }
            (acc, "exact_length")
        } else {
            let mut acc = anti_unify_lcs(&a_refs, &b_refs);
            for extra in tokenized.iter().skip(2) {
                let u_refs: Vec<&str> = acc.iter().map(String::as_str).collect();
                let e_refs: Vec<&str> = extra.iter().map(String::as_str).collect();
                let next = anti_unify_lcs(&u_refs, &e_refs);
                if next.is_empty() {
                    acc.clear();
                    break;
                }
                acc = next;
            }
            if acc.is_empty() {
                return HttpReply::json(
                    400,
                    "Bad Request",
                    &serde_json::json!({"error": "anti_unify_lcs found no common anchor tokens across examples"}),
                );
            }
            (acc, "lcs_variable")
        };
        let mut slot_idx = 0usize;
        let built: Vec<TemplatePart> = unified
            .iter()
            .map(|tok| {
                if tok.starts_with("?v") || tok.starts_with("?*v") {
                    let sname = slot_names_override
                        .get(slot_idx)
                        .cloned()
                        .unwrap_or_else(|| format!("slot{slot_idx}"));
                    slot_idx += 1;
                    TemplatePart::Slot { name: sname }
                } else {
                    TemplatePart::Literal { token: tok.clone() }
                }
            })
            .collect();
        (built, unified, tokenized.len() as u64, mode)
    } else {
        return HttpReply::json(
            400,
            "Bad Request",
            &serde_json::json!({"error": "either parts or examples (>=2) is required"}),
        );
    };

    let sig = serde_json::to_string(&parts).unwrap_or_default();
    let template_id = payload
        .get("id")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| {
            let h = blake3::hash(format!("{lang}|{target_capability}|{sig}").as_bytes()).to_hex();
            format!("wcxn:{}", &h[..16])
        });
    if parts.len() > MAX_TEMPLATE_PARTS {
        return HttpReply::json(
            400,
            "Bad Request",
            &serde_json::json!({"error": format!("parts exceeds MAX_TEMPLATE_PARTS ({MAX_TEMPLATE_PARTS})")}),
        );
    }
    if template_id.len() > MAX_ID_LEN {
        return HttpReply::json(
            400,
            "Bad Request",
            &serde_json::json!({"error": format!("template id exceeds MAX_ID_LEN ({MAX_ID_LEN})")}),
        );
    }

    let want_trace = payload
        .get("record_trace")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let trace_entry: Option<(String, String)> = if want_trace {
        let trace_id = format!(
            "cxn_{}",
            &blake3::hash(template_id.as_bytes()).to_hex()[..12]
        );
        let stream = match make_capability_trace(&trace_id, target_capability) {
            Ok(s) => s,
            Err(e) => {
                return HttpReply::json(
                    500,
                    "Internal Server Error",
                    &serde_json::json!({"error": e}),
                );
            }
        };
        let raw = match serde_json::to_string(&stream) {
            Ok(r) => r,
            Err(e) => {
                return HttpReply::json(
                    500,
                    "Internal Server Error",
                    &serde_json::json!({"error": format!("serialize trace failed: {e}")}),
                );
            }
        };
        Some((trace_id, raw))
    } else {
        None
    };

    let mut port = match state.open_workspace_for_grant(grant) {
        Ok(p) => p,
        Err(e) => {
            return HttpReply::json(
                500,
                "Internal Server Error",
                &serde_json::json!({"error": e}),
            );
        }
    };

    let template = ConstructionTemplate {
        id: template_id.clone(),
        language_tag: lang.clone(),
        parts: parts.clone(),
        target_capability: target_capability.to_string(),
    };
    let meta = LearnedConstructionMeta {
        intent: intent.clone(),
        domain: domain.clone(),
        source: "rust_learning_api".to_string(),
        exact_full_match,
        example_count,
        anti_unified_pattern: anti_unified_pattern.clone(),
    };
    let tid_c = template_id.clone();
    let tmpl_c = template.clone();
    let meta_c = meta.clone();
    let trace_recorded = trace_entry.is_some();
    let graph_node_id = hbllm_hcir_cognition::construction_node_id(&template_id);
    // Single atomic transaction commits construction_node + optional trace node + operational mirror.
    // Works cleanly for LearningWrite-only principals without requiring GraphWrite.
    if let Err(e) = port.mutate_graph_and_operational_checked(
        OperationPermission::LearningWrite,
        move |rev, graph, ops| {
            let (node, edges) = construction_to_graph_ops(&tmpl_c, &meta_c, rev)?;
            upsert_graph_node_and_edges(graph, node, edges);
            if let Some((tr_id, tr_raw)) = trace_entry {
                *graph = graph.with_node_added(build_trace_node(&tr_id, tr_raw));
            }
            ops.construction_grammar.learn(tmpl_c);
            ops.construction_meta.insert(tid_c, meta_c);
            Ok(())
        },
    ) {
        return HttpReply::json(
            500,
            "Internal Server Error",
            &serde_json::json!({"error": e}),
        );
    }

    HttpReply::json(
        200,
        "OK",
        &serde_json::json!({
            "learned": true,
            "template_id": template_id,
            "language_tag": lang,
            "target_capability": target_capability,
            "intent": intent,
            "domain": domain,
            "parts": parts,
            "anti_unified_pattern": anti_unified_pattern,
            "alignment": alignment_mode,
            "example_count": example_count,
            "graph_node_id": graph_node_id,
            "trace_recorded": trace_recorded,
        }),
    )
}

/// `GET /v1/learning/constructions`
pub fn handle_list_constructions(state: &NodeServerState, grant: &VerifiedGrant) -> HttpReply {
    if let Err(e) = require_permission(grant, OperationPermission::StateRead) {
        return HttpReply::json(403, "Forbidden", &serde_json::json!({"error": e}));
    }
    let port = match state.open_workspace_for_grant(grant) {
        Ok(p) => p,
        Err(e) => {
            return HttpReply::json(
                500,
                "Internal Server Error",
                &serde_json::json!({"error": e}),
            );
        }
    };
    let ops = match port.read_operational() {
        Ok(o) => o,
        Err(e) => {
            return HttpReply::json(
                500,
                "Internal Server Error",
                &serde_json::json!({"error": e}),
            );
        }
    };
    let snap = match port.read_view().snapshot() {
        Ok(s) => s,
        Err(e) => {
            return HttpReply::json(
                500,
                "Internal Server Error",
                &serde_json::json!({"error": format!("snapshot failed: {e:?}")}),
            );
        }
    };
    let (graph_grammar, graph_meta) = match hydrate_construction_grammar_from_graph(&snap) {
        Ok(res) => res,
        Err(e) => {
            return HttpReply::json(
                500,
                "Internal Server Error",
                &serde_json::json!({"error": format!("hydrate constructions failed: {e:?}")}),
            );
        }
    };
    let mut suspended_ids: BTreeSet<String> = BTreeSet::new();
    for node in snap.nodes_of_type(hbllm_hcir_cognition::NODE_TYPE_CONSTRUCTION) {
        if node.lifecycle != VALIDITY_ACTIVE {
            if let Some(tid) = node.properties.get("template_id") {
                suspended_ids.insert(tid.clone());
            }
        }
    }
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut items: Vec<serde_json::Value> = Vec::new();
    let graph_backed_count = graph_grammar.templates().len();
    for t in graph_grammar.templates() {
        seen.insert(t.id.clone());
        items.push(serde_json::json!({
            "id": t.id,
            "graph_node_id": hbllm_hcir_cognition::construction_node_id(&t.id),
            "language_tag": t.language_tag,
            "parts": t.parts,
            "target_capability": t.target_capability,
            "meta": graph_meta.get(&t.id),
            "storage": "hcir.mind.v2",
        }));
    }
    for t in ops.construction_grammar.templates() {
        if seen.contains(&t.id) || suspended_ids.contains(&t.id) {
            continue;
        }
        items.push(serde_json::json!({
            "id": t.id,
            "language_tag": t.language_tag,
            "parts": t.parts,
            "target_capability": t.target_capability,
            "meta": ops.construction_meta.get(&t.id),
            "storage": "legacy_operational",
        }));
    }
    HttpReply::json(
        200,
        "OK",
        &serde_json::json!({
            "count": items.len(),
            "graph_backed_count": graph_backed_count,
            "suspended_count": suspended_ids.len(),
            "items": items
        }),
    )
}

/// `POST /v1/learning/trace` — verify & durably persist an ISA v2 `instruction_trace` node.
pub fn handle_record_trace(
    state: &NodeServerState,
    grant: &VerifiedGrant,
    payload: &serde_json::Value,
) -> HttpReply {
    if let Err(e) = require_permission(grant, OperationPermission::LearningWrite) {
        return HttpReply::json(403, "Forbidden", &serde_json::json!({"error": e}));
    }
    let Some(stream_val) = payload.get("stream") else {
        return HttpReply::json(
            400,
            "Bad Request",
            &serde_json::json!({"error": "stream (ISA v2 InstructionStream) is required"}),
        );
    };
    let stream: InstructionStream = match serde_json::from_value(stream_val.clone()) {
        Ok(s) => s,
        Err(e) => {
            return HttpReply::json(
                400,
                "Bad Request",
                &serde_json::json!({"error": format!("invalid InstructionStream: {e}")}),
            );
        }
    };
    if let Err(errs) = verify_stream(&stream, StreamLimits::default()) {
        return HttpReply::json(
            400,
            "Bad Request",
            &serde_json::json!({"error": format!("stream verification failed: {errs:?}")}),
        );
    }
    let trace_id = payload
        .get("trace_id")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(&stream.id)
        .to_string();
    let digest = match stream.semantic_digest() {
        Ok(d) => d,
        Err(e) => {
            return HttpReply::json(
                400,
                "Bad Request",
                &serde_json::json!({"error": format!("digest failed: {e:?}")}),
            );
        }
    };
    let raw = match serde_json::to_string(&stream) {
        Ok(r) => r,
        Err(e) => {
            return HttpReply::json(
                500,
                "Internal Server Error",
                &serde_json::json!({"error": e.to_string()}),
            );
        }
    };
    let mut port = match state.open_workspace_for_grant(grant) {
        Ok(p) => p,
        Err(e) => {
            return HttpReply::json(
                500,
                "Internal Server Error",
                &serde_json::json!({"error": e}),
            );
        }
    };
    let tr_id = trace_id.clone();
    if let Err(e) = port.mutate_graph_and_operational_checked(
        OperationPermission::LearningWrite,
        move |_rev, graph, _ops| {
            *graph = graph.with_node_added(build_trace_node(&tr_id, raw));
            Ok(())
        },
    ) {
        return HttpReply::json(
            500,
            "Internal Server Error",
            &serde_json::json!({"error": e}),
        );
    }
    HttpReply::json(
        200,
        "OK",
        &serde_json::json!({
            "recorded": true,
            "trace_id": trace_id,
            "semantic_digest": digest,
            "instruction_count": stream.instructions.len(),
        }),
    )
}

/// `POST /v1/learning/promote-skill` — promote a `PROVISIONAL` `skill_candidate` created by
/// `sleep_consolidate` (`induce_repeated_skills`) through `ScopedWorkspacePort::promote_skill`.
pub fn handle_promote_skill(
    state: &NodeServerState,
    grant: &VerifiedGrant,
    payload: &serde_json::Value,
) -> HttpReply {
    if let Err(e) = require_permission(grant, OperationPermission::LearningWrite) {
        return HttpReply::json(403, "Forbidden", &serde_json::json!({"error": e}));
    }
    let Some(skill_id) = payload
        .get("skill_id")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return HttpReply::json(
            400,
            "Bad Request",
            &serde_json::json!({"error": "skill_id is required"}),
        );
    };
    let approved = payload
        .get("approved")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let synthetic_only = payload
        .get("synthetic_only")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let deps: BTreeSet<String> = payload
        .get("dependencies")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();

    let mut port = match state.open_workspace_for_grant(grant) {
        Ok(p) => p,
        Err(e) => {
            return HttpReply::json(
                500,
                "Internal Server Error",
                &serde_json::json!({"error": e}),
            );
        }
    };
    let cand_nid = format!("skill:cand:{skill_id}");
    let cand_node = match port.read_view().get_node(&cand_nid) {
        Ok(Some(n)) => n,
        Ok(None) => {
            return HttpReply::json(
                404,
                "Not Found",
                &serde_json::json!({"error": format!("provisional skill candidate {cand_nid:?} not found")}),
            );
        }
        Err(e) => {
            return HttpReply::json(
                500,
                "Internal Server Error",
                &serde_json::json!({"error": format!("{e:?}")}),
            );
        }
    };
    let Some(stream_json) = cand_node.properties.get("stream_json") else {
        return HttpReply::json(
            400,
            "Bad Request",
            &serde_json::json!({"error": "candidate missing stream_json"}),
        );
    };
    let stream: InstructionStream = match serde_json::from_str(stream_json) {
        Ok(s) => s,
        Err(e) => {
            return HttpReply::json(
                400,
                "Bad Request",
                &serde_json::json!({"error": format!("corrupt candidate stream_json: {e}")}),
            );
        }
    };
    let semantic_digest = match stream.semantic_digest() {
        Ok(d) => d,
        Err(e) => {
            return HttpReply::json(
                400,
                "Bad Request",
                &serde_json::json!({"error": format!("stream digest failed: {e:?}")}),
            );
        }
    };
    let support_count = cand_node
        .properties
        .get("support")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(1);
    let Some(base_generation) = payload.get("expected_generation").and_then(|v| v.as_u64()) else {
        return HttpReply::json(
            400,
            "Bad Request",
            &serde_json::json!({"error": "expected_generation (observed workspace revision) is required for optimistic concurrency"}),
        );
    };

    let induced = InducedSkill {
        skill_id: skill_id.to_string(),
        support_count,
        source_trace_ids: Vec::new(),
        verified: verify_stream(&stream, StreamLimits::default()).is_ok(),
        auto_activated: false,
        stream,
        semantic_digest,
    };
    let meta = CandidatePromotion {
        candidate_id: skill_id.to_string(),
        base_generation,
        synthetic_only,
        approved,
    };
    match port.promote_skill(&induced, &meta, deps) {
        Ok(promoted) => HttpReply::json(
            200,
            "OK",
            &serde_json::json!({
                "promoted": true,
                "skill_id": promoted.skill_id,
                "base_generation": promoted.base_generation,
                "active": promoted.active,
                "dependencies": promoted.dependencies,
            }),
        ),
        Err(e) if e.contains("StaleRevision") || e.contains("Conflict") => {
            HttpReply::json(409, "Conflict", &serde_json::json!({"error": e}))
        }
        Err(e) if e.contains("Denied") => {
            HttpReply::json(403, "Forbidden", &serde_json::json!({"error": e}))
        }
        Err(e) => HttpReply::json(400, "Bad Request", &serde_json::json!({"error": e})),
    }
}

/// `POST /v1/learning/fold-trace` — fold an ISA v2 `InstructionStream` through
/// `hcir_cognition::fold_trace_with_library` using active promoted `skill_node`s.
pub fn handle_fold_trace(
    state: &NodeServerState,
    grant: &VerifiedGrant,
    payload: &serde_json::Value,
) -> HttpReply {
    if let Err(e) = require_permission(grant, OperationPermission::StateRead) {
        return HttpReply::json(403, "Forbidden", &serde_json::json!({"error": e}));
    }
    let Some(stream_val) = payload.get("stream") else {
        return HttpReply::json(
            400,
            "Bad Request",
            &serde_json::json!({"error": "stream is required"}),
        );
    };
    let stream: InstructionStream = match serde_json::from_value(stream_val.clone()) {
        Ok(s) => s,
        Err(e) => {
            return HttpReply::json(
                400,
                "Bad Request",
                &serde_json::json!({"error": format!("invalid InstructionStream: {e}")}),
            );
        }
    };
    let port = match state.open_workspace_for_grant(grant) {
        Ok(p) => p,
        Err(e) => {
            return HttpReply::json(
                500,
                "Internal Server Error",
                &serde_json::json!({"error": e}),
            );
        }
    };
    let gov = match hydrate_promotion_governor(&port.read_view()) {
        Ok(g) => g,
        Err(e) => {
            return HttpReply::json(
                500,
                "Internal Server Error",
                &serde_json::json!({"error": format!("{e:?}")}),
            );
        }
    };
    match fold_trace_with_library(&stream, &gov) {
        Ok(folded) => {
            let calls_folded = folded
                .instructions
                .iter()
                .filter(|ins| ins.opcode == Opcode::Call)
                .count();
            HttpReply::json(
                200,
                "OK",
                &serde_json::json!({
                    "original_len": stream.instructions.len(),
                    "folded_len": folded.instructions.len(),
                    "calls_folded": calls_folded,
                    "folded_stream": folded,
                }),
            )
        }
        Err(e) => HttpReply::json(400, "Bad Request", &serde_json::json!({"error": e})),
    }
}

/// `POST /v1/learning/resolve-unknown` — run Pattern F 4-step
/// `ConstructionGrammar::resolve_4_step` against workspace graph claims, world model,
/// and learned `form_node` lexical entries. Persists `ResolvedAndLearn` commits durably.
pub fn handle_resolve_unknown(
    state: &NodeServerState,
    grant: &VerifiedGrant,
    payload: &serde_json::Value,
) -> HttpReply {
    if let Err(e) = require_permission(grant, OperationPermission::LearningWrite) {
        return HttpReply::json(403, "Forbidden", &serde_json::json!({"error": e}));
    }
    let text = payload
        .get("text")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    let tokens = word_tokens(text);
    if tokens.is_empty() {
        return HttpReply::json(
            400,
            "Bad Request",
            &serde_json::json!({"error": "non-empty text is required"}),
        );
    }
    let lang = resolve_chat_language(
        payload.get("language_tag").and_then(|v| v.as_str()),
        None,
        text,
        state.language_pack.as_deref(),
    );
    let mut port = match state.open_workspace_for_grant(grant) {
        Ok(p) => p,
        Err(e) => {
            return HttpReply::json(
                500,
                "Internal Server Error",
                &serde_json::json!({"error": e}),
            );
        }
    };
    let ops = match port.read_operational() {
        Ok(o) => o,
        Err(e) => {
            return HttpReply::json(
                500,
                "Internal Server Error",
                &serde_json::json!({"error": e}),
            );
        }
    };
    let rv = port.read_view();
    let mut lex = LexicalIndex::new();
    // Seed LexicalIndex from active workspace `form_node` -> `NAMED_BY` concepts.
    let snap = match rv.snapshot() {
        Ok(s) => s,
        Err(e) => {
            return HttpReply::json(
                500,
                "Internal Server Error",
                &serde_json::json!({"error": format!("snapshot failed: {e:?}")}),
            );
        }
    };
    let mut phrase_forms: BTreeMap<String, Vec<(String, f64, String)>> = BTreeMap::new();
    for fnode in snap.nodes_of_type(NODE_TYPE_FORM) {
        if fnode.lifecycle != VALIDITY_ACTIVE {
            continue;
        }
        let form = match node_to_form(fnode) {
            Ok(f) => f,
            Err(e) => {
                return HttpReply::json(
                    500,
                    "Internal Server Error",
                    &serde_json::json!({"error": format!("corrupt form_node {}: {e}", fnode.id)}),
                );
            }
        };
        if form.modality == "text" {
            let surf_tokens = word_tokens(&form.surface);
            if surf_tokens.is_empty() || surf_tokens.len() > 3 {
                continue;
            }
            let matches = lookup_concepts_for_form(&snap, &form.surface, None);
            if surf_tokens.len() == 1 {
                let surface_norm = surf_tokens[0].clone();
                for (cid, conf, _) in matches.into_iter().take(2) {
                    let entry = hbllm_hcir_codec::LexicalSenseEntry {
                        language_tag: if form.language_tag.is_empty() {
                            lang.clone()
                        } else {
                            form.language_tag.clone()
                        },
                        surface_normalized: surface_norm.clone(),
                        sense_id: format!("mm:{}:{cid}", form.form_id),
                        symbol_id: cid,
                        confidence: conf,
                        prior_weight: conf,
                        ..Default::default()
                    };
                    if let Err(e) = lex.try_insert_sense(entry) {
                        return HttpReply::json(
                            500,
                            "Internal Server Error",
                            &serde_json::json!({"error": format!("lexical index insert failed: {e:?}")}),
                        );
                    }
                }
            } else {
                // Multi-word form phrase (2..=3 tokens): store full joined key without truncating.
                let phrase_key = surf_tokens.join(" ");
                let slot = phrase_forms.entry(phrase_key).or_default();
                for (cid, conf, _) in matches.into_iter().take(2) {
                    if !slot.iter().any(|(c, _, _)| c == &cid) {
                        slot.push((cid, conf, form.surface.clone()));
                    }
                }
            }
        }
    }
    // Check 3-word and 2-word contiguous phrase matches across input tokens (zero truncation).
    let mut phrase_matches: Vec<serde_json::Value> = Vec::new();
    let mut unique_phrase_concept: Option<(String, String, f64)> = None;
    let mut phrase_ambiguous = false;
    for win_len in [3usize, 2usize] {
        if tokens.len() < win_len {
            continue;
        }
        for win in tokens.windows(win_len) {
            let key = win.join(" ");
            if let Some(hits) = phrase_forms.get(&key) {
                for (cid, conf, surf) in hits {
                    phrase_matches.push(serde_json::json!({
                        "phrase": key,
                        "surface": surf,
                        "concept_id": cid,
                        "confidence": conf,
                    }));
                    if let Some((ref existing, _, _)) = unique_phrase_concept {
                        if existing != cid {
                            phrase_ambiguous = true;
                        }
                    } else {
                        unique_phrase_concept = Some((cid.clone(), key.clone(), *conf));
                    }
                }
            }
        }
    }
    // Optional multimodal grounding for unnamed visual/audio/sensor concepts (Pattern F).
    let mm_cfg = MultimodalLearnerConfig::default();
    let mut multimodal_matches: Vec<serde_json::Value> = Vec::new();
    if let (Some(b64), Some(w), Some(h)) = (
        payload.get("vision_rgba_base64").and_then(|v| v.as_str()),
        payload
            .get("vision_width")
            .and_then(|v| v.as_u64())
            .map(|x| x as u32),
        payload
            .get("vision_height")
            .and_then(|v| v.as_u64())
            .map(|x| x as u32),
    ) {
        let expected_len = (w as usize)
            .checked_mul(h as usize)
            .and_then(|px| px.checked_mul(4));
        if expected_len.is_none_or(|n| n == 0 || n > MAX_VISION_RGBA_BYTES) {
            return HttpReply::json(
                400,
                "Bad Request",
                &serde_json::json!({"error": format!("vision dimensions exceed MAX_VISION_RGBA_BYTES ({MAX_VISION_RGBA_BYTES})")}),
            );
        }
        let rgba = match base64_decode(b64) {
            Ok(b) if b.len() <= MAX_VISION_RGBA_BYTES => b,
            Ok(_) => {
                return HttpReply::json(
                    400,
                    "Bad Request",
                    &serde_json::json!({"error": format!("vision payload exceeds MAX_VISION_RGBA_BYTES ({MAX_VISION_RGBA_BYTES})")}),
                );
            }
            Err(e) => {
                return HttpReply::json(
                    400,
                    "Bad Request",
                    &serde_json::json!({"error": format!("invalid vision_rgba_base64: {e}")}),
                );
            }
        };
        match MultimodalCycleLearner::query_visual(&rv, "resolve-unknown-vis", &rgba, w, h, &mm_cfg)
        {
            Ok(pred) => {
                multimodal_matches.push(serde_json::to_value(pred).unwrap_or_default());
            }
            Err(e) => {
                return HttpReply::json(
                    400,
                    "Bad Request",
                    &serde_json::json!({"error": format!("visual query failed: {e}")}),
                );
            }
        }
    }
    if let Some(b64) = payload.get("audio_base64").and_then(|v| v.as_str()) {
        let wav = match base64_decode(b64) {
            Ok(b) if b.len() <= MAX_AUDIO_WAV_BYTES => b,
            Ok(_) => {
                return HttpReply::json(
                    400,
                    "Bad Request",
                    &serde_json::json!({"error": format!("audio payload exceeds MAX_AUDIO_WAV_BYTES ({MAX_AUDIO_WAV_BYTES})")}),
                );
            }
            Err(e) => {
                return HttpReply::json(
                    400,
                    "Bad Request",
                    &serde_json::json!({"error": format!("invalid audio_base64: {e}")}),
                );
            }
        };
        match MultimodalCycleLearner::query_audio_only(&rv, "resolve-unknown-aud", &wav, &mm_cfg) {
            Ok(pred) => {
                multimodal_matches.push(serde_json::to_value(pred).unwrap_or_default());
            }
            Err(e) => {
                return HttpReply::json(
                    400,
                    "Bad Request",
                    &serde_json::json!({"error": format!("audio query failed: {e}")}),
                );
            }
        }
    }
    if let Some(sv) = payload.get("sensor") {
        let unit = sv.get("unit").and_then(|v| v.as_str()).unwrap_or("");
        let value = sv.get("value").and_then(|v| v.as_f64());
        let uncertainty = sv
            .get("uncertainty")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.1);
        let sample = SensorSample {
            sample_id: "resolve-unknown-sample".to_string(),
            sensor_id: "resolve-unknown-sensor".to_string(),
            unit: unit.to_string(),
            value,
            uncertainty,
            timestamp_ms: 0,
            reference_frame: "default".to_string(),
            calibration_rev: 0,
        };
        match MultimodalCycleLearner::query_sensor_only(&rv, "resolve-unknown-sen", &sample) {
            Ok(pred) => {
                multimodal_matches.push(serde_json::to_value(pred).unwrap_or_default());
            }
            Err(e) => {
                return HttpReply::json(
                    400,
                    "Bad Request",
                    &serde_json::json!({"error": format!("sensor query failed: {e}")}),
                );
            }
        }
    }
    let mut retriever = EvidenceRetriever::new();
    let allowed = BTreeSet::from(["workspace".to_string()]);
    if let Ok(re) = hydrate_reasoning_engine(&rv) {
        for clm in re.claims().values() {
            retriever.index(RoleBoundClaim {
                claim_id: clm.claim_id.clone(),
                subject: clm.subject.to_lowercase(),
                relation: clm.predicate.clone(),
                object: clm.object.clone(),
                polarity: if clm.negated { "negative" } else { "positive" }.into(),
                timestamp_ms: None,
                unit: None,
                provenance: clm.source_id.clone(),
                scope: "workspace".into(),
                entailed: clm.epistemic_confidence >= 0.8,
                uncertainty: Some((1.0 - clm.epistemic_confidence).clamp(0.0, 1.0)),
            });
        }
    }
    let world = hydrate_world_model(&rv).unwrap_or_default();
    let sim_facts: BTreeSet<String> = payload
        .get("sim_facts")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();

    let (mut active_grammar, _) = match hydrate_construction_grammar_from_graph(&snap) {
        Ok(res) => res,
        Err(e) => {
            return HttpReply::json(
                500,
                "Internal Server Error",
                &serde_json::json!({"error": format!("hydrate constructions failed: {e:?}")}),
            );
        }
    };
    let suspended_cxns: BTreeSet<String> = snap
        .nodes_of_type(hbllm_hcir_cognition::NODE_TYPE_CONSTRUCTION)
        .into_iter()
        .filter(|n| n.lifecycle != VALIDITY_ACTIVE)
        .filter_map(|n| n.properties.get("template_id").cloned())
        .collect();
    let active_ids: BTreeSet<String> = active_grammar
        .templates()
        .iter()
        .map(|t| t.id.clone())
        .collect();
    for t in ops.construction_grammar.templates() {
        if !active_ids.contains(&t.id) && !suspended_cxns.contains(&t.id) {
            active_grammar.learn(t.clone());
        }
    }
    let tok_refs: Vec<&str> = tokens.iter().map(String::as_str).collect();
    let res = active_grammar.resolve_4_step(
        &lang, &tok_refs, &lex, &retriever, &allowed, None, &world, &sim_facts,
    );

    let mut persisted = false;
    let mut bound_concept_id: Option<String> = None;
    let mut bound_via: Option<String> = None;
    if let UnknownResolution::ResolvedAndLearn { ref commit, .. } = res {
        let tmpl_c = commit.template.clone();
        let meta_c = LearnedConstructionMeta {
            intent: String::new(),
            domain: "resolved_4_step".to_string(),
            source: commit.resolved_via.clone(),
            exact_full_match: false,
            example_count: 1,
            anti_unified_pattern: Vec::new(),
        };
        let raw = match serde_json::to_string(&commit.skill_stream) {
            Ok(r) => r,
            Err(e) => {
                return HttpReply::json(
                    500,
                    "Internal Server Error",
                    &serde_json::json!({"error": format!("serialize skill_stream failed: {e}")}),
                );
            }
        };
        let trace_id = format!(
            "pF_{}",
            &blake3::hash(commit.template.id.as_bytes()).to_hex()[..12]
        );
        let tid = tmpl_c.id.clone();
        if let Err(e) = port.mutate_graph_and_operational_checked(
            OperationPermission::LearningWrite,
            move |rev, graph, st| {
                let (node, edges) = construction_to_graph_ops(&tmpl_c, &meta_c, rev)?;
                upsert_graph_node_and_edges(graph, node, edges);
                *graph = graph.with_node_added(build_trace_node(&trace_id, raw));
                st.construction_grammar.learn(tmpl_c);
                st.construction_meta.insert(tid, meta_c);
                Ok(())
            },
        ) {
            return HttpReply::json(
                500,
                "Internal Server Error",
                &serde_json::json!({"error": format!("persist resolved construction failed: {e}")}),
            );
        }
        persisted = true;
    } else if payload
        .get("bind_concept_on_match")
        .and_then(|v| v.as_bool())
        .unwrap_or(true)
    {
        // Unambiguous multi-word phrase or multimodal concept binding creates a graph-backed
        // `construction_node` with a `DEPENDS_ON` edge to `concept:*`.
        let mm_unique: Option<(String, String)> = {
            let hits: Vec<(String, String)> = multimodal_matches
                .iter()
                .filter_map(|m| {
                    let cid = m.get("concept_id").and_then(|v| v.as_str())?;
                    let mod_name = m
                        .get("modality")
                        .and_then(|v| v.as_str())
                        .unwrap_or("multimodal");
                    Some((cid.to_string(), format!("multimodal:{mod_name}")))
                })
                .collect();
            let distinct: BTreeSet<&str> = hits.iter().map(|(c, _)| c.as_str()).collect();
            if distinct.len() == 1 {
                hits.into_iter().next()
            } else {
                None
            }
        };
        let target_opt = if let Some((cid, via)) = mm_unique {
            Some((cid, via))
        } else if !phrase_ambiguous {
            unique_phrase_concept.map(|(cid, _, _)| (cid, "phrase_form_match".to_string()))
        } else {
            None
        };
        if let Some((cid, via)) = target_opt {
            let parts: Vec<TemplatePart> = tokens
                .iter()
                .map(|t| TemplatePart::Literal { token: t.clone() })
                .collect();
            let tid = format!(
                "pfmm:{}",
                &blake3::hash(format!("{lang}|{}|{cid}", tokens.join(" ")).as_bytes()).to_hex()
                    [..16]
            );
            let tmpl = ConstructionTemplate {
                id: tid.clone(),
                language_tag: lang.clone(),
                parts,
                target_capability: cid.clone(),
            };
            let meta = LearnedConstructionMeta {
                intent: String::new(),
                domain: "resolved_multimodal".to_string(),
                source: via.clone(),
                exact_full_match: true,
                example_count: 1,
                anti_unified_pattern: Vec::new(),
            };
            if let Err(e) = port.mutate_graph_and_operational_checked(
                OperationPermission::LearningWrite,
                move |rev, graph, st| {
                    let (node, edges) = construction_to_graph_ops(&tmpl, &meta, rev)?;
                    upsert_graph_node_and_edges(graph, node, edges);
                    st.construction_grammar.learn(tmpl);
                    st.construction_meta.insert(tid, meta);
                    Ok(())
                },
            ) {
                return HttpReply::json(
                    500,
                    "Internal Server Error",
                    &serde_json::json!({"error": format!("persist multimodal construction failed: {e}")}),
                );
            }
            persisted = true;
            bound_concept_id = Some(cid);
            bound_via = Some(via);
        }
    }

    HttpReply::json(
        200,
        "OK",
        &serde_json::json!({
            "language_tag": lang,
            "persisted": persisted,
            "bound_concept_id": bound_concept_id,
            "bound_via": bound_via,
            "phrase_matches": phrase_matches,
            "multimodal_matches": multimodal_matches,
            "resolution": res,
        }),
    )
}

/// Clause-aware wrapper over [`match_workspace_construction`].
pub fn match_workspace_construction_clauses(
    grammar: &ConstructionGrammar,
    meta: &BTreeMap<String, LearnedConstructionMeta>,
    lang: &str,
    text: &str,
    tokens: &[String],
    stripped_tokens: &[String],
) -> Option<MatchedIntent> {
    if let Some(hit) = match_workspace_construction(grammar, meta, lang, tokens, stripped_tokens) {
        return Some(hit);
    }
    let clauses = split_unicode_clauses(text);
    if clauses.len() > 1 {
        for cl in clauses {
            if let Some(hit) = match_workspace_construction(grammar, meta, lang, &cl, &cl) {
                return Some(hit);
            }
        }
    }
    None
}

/// `POST /v1/learning/teach-reply` — admit one verified `(utterance <-> verified_response)`
/// episode into the workspace's `ExperienceMemory` (blocks `self*` / `model_output` / `unverified`).
pub fn handle_teach_reply(
    state: &NodeServerState,
    grant: &VerifiedGrant,
    payload: &serde_json::Value,
) -> HttpReply {
    if let Err(e) = require_permission(grant, OperationPermission::LearningWrite) {
        return HttpReply::json(403, "Forbidden", &serde_json::json!({"error": e}));
    }
    let utterance = payload
        .get("utterance")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    let verified_response = payload
        .get("verified_response")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    let source_kind = payload
        .get("source_kind")
        .and_then(|v| v.as_str())
        .unwrap_or("human_agent")
        .trim();
    let reward = payload
        .get("reward")
        .and_then(|v| v.as_f64())
        .unwrap_or(1.0);
    if !hbllm_hcir_cognition::is_permitted_experience_source(source_kind) {
        return HttpReply::json(
            403,
            "Forbidden",
            &serde_json::json!({"error": format!("policy_denied: source_kind={source_kind:?} cannot reinforce experience memory")}),
        );
    }
    if utterance.is_empty() || verified_response.is_empty() {
        return HttpReply::json(
            400,
            "Bad Request",
            &serde_json::json!({"error": "utterance and verified_response are required"}),
        );
    }
    let lang = resolve_chat_language(
        payload.get("language_tag").and_then(|v| v.as_str()),
        None,
        utterance,
        state.language_pack.as_deref(),
    );
    let episode_id = payload
        .get("episode_id")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| {
            let h =
                blake3::hash(format!("{lang}|{utterance}|{verified_response}").as_bytes()).to_hex();
            format!("ep:{}", &h[..16])
        });

    let mut port = match state.open_workspace_for_grant(grant) {
        Ok(p) => p,
        Err(e) => {
            return HttpReply::json(
                500,
                "Internal Server Error",
                &serde_json::json!({"error": e}),
            );
        }
    };
    let rev = match port.current_revision() {
        Ok(r) => r,
        Err(e) => {
            return HttpReply::json(
                500,
                "Internal Server Error",
                &serde_json::json!({"error": format!("{e:?}")}),
            );
        }
    };
    let eid = episode_id.clone();
    let lang_c = lang.clone();
    let utt_c = utterance.to_string();
    let resp_c = verified_response.to_string();
    let src_c = source_kind.to_string();
    let graph_ep_id = hbllm_hcir_cognition::episode_node_id(&episode_id);
    match port.mutate_graph_and_operational_checked(
        OperationPermission::LearningWrite,
        move |rev_live, graph, ops| {
            let (added, evicted) = ops.experience_memory.record_episode_input_evicting(
                hbllm_hcir_cognition::EpisodeRecordInput {
                    episode_id: &eid,
                    language_tag: &lang_c,
                    utterance: &utt_c,
                    verified_response: &resp_c,
                    source_kind: &src_c,
                    reward,
                    revision: rev_live.max(rev),
                },
            )?;
            if !evicted.is_empty() {
                mark_evicted_episode_nodes(graph, &evicted);
            }
            if added {
                if let Some(ep) = ops
                    .experience_memory
                    .episodes
                    .last()
                    .filter(|e| e.episode_id == eid)
                {
                    let node = episode_to_node(ep)?;
                    *graph = graph.with_node_added(node);
                }
            }
            Ok((added, ops.experience_memory.episodes.len()))
        },
    ) {
        Ok((added, total)) => HttpReply::json(
            200,
            "OK",
            &serde_json::json!({
                "recorded": added,
                "episode_id": episode_id,
                "graph_node_id": graph_ep_id,
                "language_tag": lang,
                "total_episodes": total,
            }),
        ),
        Err(e) if e.contains("policy_denied") => {
            HttpReply::json(403, "Forbidden", &serde_json::json!({"error": e}))
        }
        Err(e) => HttpReply::json(400, "Bad Request", &serde_json::json!({"error": e})),
    }
}

/// `POST /v1/learning/consolidate-experience` — run variable-length LCS template induction
/// across admitted `(utterance <-> verified_response)` episodes in `ExperienceMemory`.
pub fn handle_consolidate_experience(
    state: &NodeServerState,
    grant: &VerifiedGrant,
    payload: &serde_json::Value,
) -> HttpReply {
    if let Err(e) = require_permission(grant, OperationPermission::LearningWrite) {
        return HttpReply::json(403, "Forbidden", &serde_json::json!({"error": e}));
    }
    let min_support = payload
        .get("min_support")
        .and_then(|v| v.as_u64())
        .unwrap_or(2) as usize;
    let mut port = match state.open_workspace_for_grant(grant) {
        Ok(p) => p,
        Err(e) => {
            return HttpReply::json(
                500,
                "Internal Server Error",
                &serde_json::json!({"error": e}),
            );
        }
    };
    match port.mutate_graph_and_operational_checked(
        OperationPermission::LearningWrite,
        move |_rev, _graph, ops| {
            let induced = ops.experience_memory.induce_variable_templates(min_support);
            Ok((
                induced,
                ops.experience_memory.idf_index.doc_count,
                ops.experience_memory.idf_index.df.len(),
            ))
        },
    ) {
        Ok((induced, doc_count, vocab_size)) => HttpReply::json(
            200,
            "OK",
            &serde_json::json!({
                "induced_count": induced.len(),
                "induced_templates": induced,
                "idf_doc_count": doc_count,
                "idf_vocab_size": vocab_size,
            }),
        ),
        Err(e) => HttpReply::json(
            500,
            "Internal Server Error",
            &serde_json::json!({"error": e}),
        ),
    }
}

/// `POST /v1/learning/experience-feedback` — apply verified positive/negative feedback
/// to demote bad learned episodes automatically (`E3`).
pub fn handle_experience_feedback(
    state: &NodeServerState,
    grant: &VerifiedGrant,
    payload: &serde_json::Value,
) -> HttpReply {
    if let Err(e) = require_permission(grant, OperationPermission::LearningWrite) {
        return HttpReply::json(403, "Forbidden", &serde_json::json!({"error": e}));
    }
    let Some(episode_id) = payload
        .get("episode_id")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
    else {
        return HttpReply::json(
            400,
            "Bad Request",
            &serde_json::json!({"error": "episode_id is required"}),
        );
    };
    let positive = payload
        .get("positive")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let weight = payload
        .get("weight")
        .and_then(|v| v.as_f64())
        .unwrap_or(1.0);
    let mut port = match state.open_workspace_for_grant(grant) {
        Ok(p) => p,
        Err(e) => {
            return HttpReply::json(
                500,
                "Internal Server Error",
                &serde_json::json!({"error": e}),
            );
        }
    };
    let eid = episode_id.to_string();
    match port.mutate_graph_and_operational_checked(
        OperationPermission::LearningWrite,
        move |_rev, graph, ops| {
            let ok = ops.experience_memory.apply_feedback(&eid, positive, weight);
            if ok {
                if let Some(ep) = ops
                    .experience_memory
                    .episodes
                    .iter()
                    .find(|e| e.episode_id == eid)
                {
                    let node = episode_to_node(ep)?;
                    *graph = graph.with_node_added(node);
                }
            }
            Ok(ok)
        },
    ) {
        Ok(true) => HttpReply::json(
            200,
            "OK",
            &serde_json::json!({"updated": true, "episode_id": episode_id, "positive": positive}),
        ),
        Ok(false) => HttpReply::json(
            404,
            "Not Found",
            &serde_json::json!({"error": "episode_not_found_or_invalid_weight"}),
        ),
        Err(e) => HttpReply::json(
            500,
            "Internal Server Error",
            &serde_json::json!({"error": e}),
        ),
    }
}

/// `POST /v1/learning/train-batch` — atomically ingest up to `500` verified conversational
/// episodes and `200` constructions as typed `hcir.mind.v2` `episode_node`/`construction_node`
/// entries inside ONE M1 transaction, optionally running LCS template induction.
pub fn handle_train_batch(
    state: &NodeServerState,
    grant: &VerifiedGrant,
    payload: &serde_json::Value,
) -> HttpReply {
    if let Err(e) = require_permission(grant, OperationPermission::LearningWrite) {
        return HttpReply::json(403, "Forbidden", &serde_json::json!({"error": e}));
    }
    let raw_eps = payload
        .get("episodes")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let raw_cxns = payload
        .get("constructions")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    if raw_eps.is_empty() && raw_cxns.is_empty() {
        return HttpReply::json(
            400,
            "Bad Request",
            &serde_json::json!({"error": "episodes or constructions must be non-empty"}),
        );
    }
    if raw_eps.len() > MAX_TRAIN_BATCH_EPISODES {
        return HttpReply::json(
            400,
            "Bad Request",
            &serde_json::json!({"error": format!("too many episodes (max {MAX_TRAIN_BATCH_EPISODES})")}),
        );
    }
    if raw_cxns.len() > MAX_TRAIN_BATCH_CONSTRUCTIONS {
        return HttpReply::json(
            400,
            "Bad Request",
            &serde_json::json!({"error": format!("too many constructions (max {MAX_TRAIN_BATCH_CONSTRUCTIONS})")}),
        );
    }
    struct BatchEpisode {
        episode_id: String,
        language_tag: String,
        utterance: String,
        verified_response: String,
        source_kind: String,
        reward: f64,
    }
    let mut parsed_eps: Vec<BatchEpisode> = Vec::with_capacity(raw_eps.len());
    for (idx, item) in raw_eps.iter().enumerate() {
        let source_kind = item
            .get("source_kind")
            .and_then(|v| v.as_str())
            .unwrap_or("human_agent")
            .trim();
        if !is_permitted_experience_source(source_kind) {
            return HttpReply::json(
                403,
                "Forbidden",
                &serde_json::json!({
                    "error": format!("policy_denied: episodes[{idx}].source_kind={source_kind:?} cannot reinforce experience memory")
                }),
            );
        }
        let utterance = item
            .get("utterance")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        let verified_response = item
            .get("verified_response")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        if utterance.is_empty() || verified_response.is_empty() {
            return HttpReply::json(
                400,
                "Bad Request",
                &serde_json::json!({"error": format!("episodes[{idx}] requires non-empty utterance and verified_response")}),
            );
        }
        let reward = item.get("reward").and_then(|v| v.as_f64()).unwrap_or(1.0);
        if !reward.is_finite() {
            return HttpReply::json(
                400,
                "Bad Request",
                &serde_json::json!({"error": format!("episodes[{idx}].reward must be finite")}),
            );
        }
        let language_tag = resolve_chat_language(
            item.get("language_tag").and_then(|v| v.as_str()),
            None,
            utterance,
            state.language_pack.as_deref(),
        );
        let episode_id = item
            .get("episode_id")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| {
                let h = blake3::hash(
                    format!("{language_tag}|{utterance}|{verified_response}").as_bytes(),
                )
                .to_hex();
                format!("ep:{}", &h[..16])
            });
        parsed_eps.push(BatchEpisode {
            episode_id,
            language_tag,
            utterance: utterance.to_string(),
            verified_response: verified_response.to_string(),
            source_kind: source_kind.to_string(),
            reward,
        });
    }

    let mut parsed_cxns: Vec<(ConstructionTemplate, LearnedConstructionMeta)> =
        Vec::with_capacity(raw_cxns.len());
    for (idx, item) in raw_cxns.iter().enumerate() {
        let lang = item
            .get("language_tag")
            .and_then(|v| v.as_str())
            .map(normalize_language_tag)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "*".to_string());
        let Some(target_capability) = item
            .get("target_capability")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            return HttpReply::json(
                400,
                "Bad Request",
                &serde_json::json!({"error": format!("constructions[{idx}] requires target_capability")}),
            );
        };
        if let Err((code, msg)) = validate_target_capability(target_capability) {
            let reason = if code == 403 {
                "Forbidden"
            } else {
                "Bad Request"
            };
            return HttpReply::json(
                code,
                reason,
                &serde_json::json!({"error": format!("constructions[{idx}].{msg}")}),
            );
        }
        let Some(raw_parts) = item.get("parts") else {
            return HttpReply::json(
                400,
                "Bad Request",
                &serde_json::json!({"error": format!("constructions[{idx}] requires parts")}),
            );
        };
        let parts: Vec<TemplatePart> = match serde_json::from_value::<Vec<TemplatePart>>(
            raw_parts.clone(),
        ) {
            Ok(p) => match normalize_and_validate_parts(p) {
                Ok(norm) => norm,
                Err(msg) => {
                    return HttpReply::json(
                        400,
                        "Bad Request",
                        &serde_json::json!({"error": format!("constructions[{idx}].{msg}")}),
                    );
                }
            },
            _ => {
                return HttpReply::json(
                    400,
                    "Bad Request",
                    &serde_json::json!({"error": format!("constructions[{idx}].parts must have 1..={MAX_TEMPLATE_PARTS} valid items")}),
                );
            }
        };
        let sig = serde_json::to_string(&parts).unwrap_or_default();
        let tid = item
            .get("id")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| {
                let h =
                    blake3::hash(format!("{lang}|{target_capability}|{sig}").as_bytes()).to_hex();
                format!("wcxn:{}", &h[..16])
            });
        if tid.len() > MAX_ID_LEN {
            return HttpReply::json(
                400,
                "Bad Request",
                &serde_json::json!({"error": format!("constructions[{idx}].id exceeds MAX_ID_LEN ({MAX_ID_LEN})")}),
            );
        }
        let tmpl = ConstructionTemplate {
            id: tid,
            language_tag: lang,
            parts,
            target_capability: target_capability.to_string(),
        };
        let meta = LearnedConstructionMeta {
            intent: item
                .get("intent")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
            domain: item
                .get("domain")
                .and_then(|v| v.as_str())
                .unwrap_or("batch_train")
                .to_string(),
            source: item
                .get("source")
                .and_then(|v| v.as_str())
                .unwrap_or("verified_corpus")
                .to_string(),
            exact_full_match: item
                .get("exact_full_match")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
            example_count: item
                .get("example_count")
                .and_then(|v| v.as_u64())
                .unwrap_or(1),
            anti_unified_pattern: Vec::new(),
        };
        parsed_cxns.push((tmpl, meta));
    }

    let consolidate = payload
        .get("consolidate")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let min_support = payload
        .get("min_support")
        .and_then(|v| v.as_u64())
        .unwrap_or(2) as usize;
    let mirror_graph_nodes = payload
        .get("mirror_graph_nodes")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);

    let mut port = match state.open_workspace_for_grant(grant) {
        Ok(p) => p,
        Err(e) => {
            return HttpReply::json(
                500,
                "Internal Server Error",
                &serde_json::json!({"error": e}),
            );
        }
    };
    match port.mutate_graph_and_operational_checked(
        OperationPermission::LearningWrite,
        move |rev, graph, ops| {
            let mut ep_added = 0usize;
            let mut ep_deduped = 0usize;
            let mut mirrored_nodes: Vec<hbllm_hcir_cognition::hbllm_hcir_graph::FastNode> =
                Vec::new();
            for be in parsed_eps {
                let (added, evicted) = ops.experience_memory.record_episode_input_evicting(
                    hbllm_hcir_cognition::EpisodeRecordInput {
                        episode_id: &be.episode_id,
                        language_tag: &be.language_tag,
                        utterance: &be.utterance,
                        verified_response: &be.verified_response,
                        source_kind: &be.source_kind,
                        reward: be.reward,
                        revision: rev,
                    },
                )?;
                if mirror_graph_nodes && !evicted.is_empty() {
                    if !mirrored_nodes.is_empty() {
                        graph.insert_nodes_batch(std::mem::take(&mut mirrored_nodes));
                    }
                    mark_evicted_episode_nodes(graph, &evicted);
                }
                if added {
                    ep_added += 1;
                    if mirror_graph_nodes {
                        if let Some(ep) = ops
                            .experience_memory
                            .episodes
                            .last()
                            .filter(|e| e.episode_id == be.episode_id)
                        {
                            mirrored_nodes.push(episode_to_node(ep)?);
                        }
                    }
                } else {
                    ep_deduped += 1;
                }
            }
            if !mirrored_nodes.is_empty() {
                graph.insert_nodes_batch(mirrored_nodes);
            }
            let cxn_added = parsed_cxns.len();
            for (tmpl, meta) in parsed_cxns {
                if mirror_graph_nodes {
                    let (node, edges) = construction_to_graph_ops(&tmpl, &meta, rev)?;
                    upsert_graph_node_and_edges(graph, node, edges);
                }
                let tid = tmpl.id.clone();
                ops.construction_grammar.learn(tmpl);
                ops.construction_meta.insert(tid, meta);
            }
            let induced_count = if consolidate {
                ops.experience_memory
                    .induce_variable_templates(min_support)
                    .len()
            } else {
                ops.experience_memory.induced_templates.len()
            };
            Ok((
                rev,
                ep_added,
                ep_deduped,
                cxn_added,
                induced_count,
                ops.experience_memory.episodes.len(),
                ops.experience_memory.idf_index.doc_count,
                ops.experience_memory.idf_index.df.len(),
            ))
        },
    ) {
        Ok((rev, ep_added, ep_deduped, cxn_added, induced_count, total_eps, docs, vocab)) => {
            HttpReply::json(
                200,
                "OK",
                &serde_json::json!({
                    "ok": true,
                    "revision": rev,
                    "episodes_added": ep_added,
                    "episodes_deduped": ep_deduped,
                    "constructions_added": cxn_added,
                    "induced_count": induced_count,
                    "total_episodes": total_eps,
                    "idf_doc_count": docs,
                    "idf_vocab_size": vocab,
                    "graph_mirrored": mirror_graph_nodes,
                }),
            )
        }
        Err(e) if e.contains("policy_denied") => {
            HttpReply::json(403, "Forbidden", &serde_json::json!({"error": e}))
        }
        Err(e) => HttpReply::json(400, "Bad Request", &serde_json::json!({"error": e})),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_chat_language_is_pack_driven_and_defaults_to_und() {
        assert_eq!(resolve_chat_language(None, None, "වයි-ෆයි", None), "und");
        assert_eq!(
            resolve_chat_language(None, Some("fr"), "bonjour", None),
            "fr"
        );
        assert_eq!(
            resolve_chat_language(Some("de-DE"), Some("fr"), "වයි-ෆයි", None),
            "de-de"
        );
    }

    #[test]
    fn extract_structural_slots_and_workspace_match() {
        let slots = extract_structural_slots("contact user@example.com on 2026-12-31 for 3");
        assert_eq!(
            slots.get("email").map(String::as_str),
            Some("user@example.com")
        );
        assert_eq!(slots.get("date").map(String::as_str), Some("2026-12-31"));
        assert_eq!(slots.get("quantity").map(String::as_str), Some("3"));

        let mut g = ConstructionGrammar::new();
        g.learn(ConstructionTemplate {
            id: "w1".into(),
            language_tag: "en".into(),
            parts: vec![
                TemplatePart::Literal {
                    token: "quote".into(),
                },
                TemplatePart::Literal {
                    token: "for".into(),
                },
                TemplatePart::Slot {
                    name: "target".into(),
                },
            ],
            target_capability: "action.rfq_draft".into(),
        });
        let meta = BTreeMap::from([(
            "w1".into(),
            LearnedConstructionMeta {
                intent: "rfq_draft".into(),
                domain: "commerce".into(),
                ..Default::default()
            },
        )]);
        let raw = word_tokens("please quote for cinnamon");
        let stripped = word_tokens("quote for cinnamon");
        let hit = match_workspace_construction(&g, &meta, "en", &raw, &stripped).unwrap();
        assert_eq!(hit.target_capability, "action.rfq_draft");
        assert_eq!(
            hit.bindings.get("target").map(String::as_str),
            Some("cinnamon")
        );
    }
}
