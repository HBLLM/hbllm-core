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
    anti_unify_lcs, anti_unify_tokens, fold_trace_with_library, hydrate_promotion_governor,
    hydrate_reasoning_engine, hydrate_world_model, node_to_form, split_unicode_clauses,
    ConstructionGrammar, ConstructionTemplate, EvidenceRetriever, InducedSkill, RoleBoundClaim,
    TemplatePart, UnknownResolution, NODE_TYPE_FORM, VALIDITY_ACTIVE,
};
use hbllm_hcir_kernel::CandidatePromotion;

use crate::auth::{require_permission, OperationPermission, VerifiedGrant};
use crate::hcir_handlers::HttpReply;
use crate::language_pack::MatchedIntent;
use crate::server::NodeServerState;
use crate::state_persist::{LearnedConstructionMeta, PendingActionDraft};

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
            Ok(p) if !p.is_empty() => {
                let norm_parts: Vec<TemplatePart> = p
                    .into_iter()
                    .map(|pt| match pt {
                        TemplatePart::Literal { token } => TemplatePart::Literal {
                            token: word_tokens(&token)
                                .into_iter()
                                .next()
                                .unwrap_or_else(|| token.to_lowercase()),
                        },
                        slot => slot,
                    })
                    .collect();
                (norm_parts, Vec::new(), 1u64, "explicit_parts")
            }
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
    if let Err(e) = port.mutate_operational(move |ops| {
        ops.construction_grammar.learn(tmpl_c);
        ops.construction_meta.insert(tid_c, meta_c);
        Ok(())
    }) {
        return HttpReply::json(
            500,
            "Internal Server Error",
            &serde_json::json!({"error": e}),
        );
    }

    let mut trace_recorded = false;
    if payload
        .get("record_trace")
        .and_then(|v| v.as_bool())
        .unwrap_or(true)
    {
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
        if let Err(e) = port.record_instruction_trace(&trace_id, &raw) {
            return HttpReply::json(
                500,
                "Internal Server Error",
                &serde_json::json!({"error": format!("record_instruction_trace failed: {e}")}),
            );
        }
        trace_recorded = true;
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
    let items: Vec<serde_json::Value> = ops
        .construction_grammar
        .templates()
        .iter()
        .map(|t| {
            let m = ops.construction_meta.get(&t.id);
            serde_json::json!({
                "id": t.id,
                "language_tag": t.language_tag,
                "parts": t.parts,
                "target_capability": t.target_capability,
                "meta": m,
            })
        })
        .collect();
    HttpReply::json(
        200,
        "OK",
        &serde_json::json!({"count": items.len(), "items": items}),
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
    if let Err(e) = port.record_instruction_trace(&trace_id, &raw) {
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
            // Pattern F's `LexicalIndex` path resolves single-token text spans only
            // (unnamed audio/visual concepts require `/v1/multimodal/query`). Skip
            // multi-word surfaces rather than truncating them onto their first token.
            let surf_tokens = word_tokens(&form.surface);
            if surf_tokens.len() != 1 {
                continue;
            }
            let surface_norm = surf_tokens.into_iter().next().unwrap_or_default();
            let matches =
                hbllm_hcir_cognition::lookup_concepts_for_form(&snap, &form.surface, None);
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

    let tok_refs: Vec<&str> = tokens.iter().map(String::as_str).collect();
    let res = ops.construction_grammar.resolve_4_step(
        &lang, &tok_refs, &lex, &retriever, &allowed, None, &world, &sim_facts,
    );

    let mut persisted = false;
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
        let tid = tmpl_c.id.clone();
        if let Err(e) = port.mutate_operational(move |st| {
            st.construction_grammar.learn(tmpl_c);
            st.construction_meta.insert(tid, meta_c);
            Ok(())
        }) {
            return HttpReply::json(
                500,
                "Internal Server Error",
                &serde_json::json!({"error": format!("persist resolved construction failed: {e}")}),
            );
        }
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
        if let Err(e) = port.record_instruction_trace(&trace_id, &raw) {
            return HttpReply::json(
                500,
                "Internal Server Error",
                &serde_json::json!({"error": format!("record resolved trace failed: {e}")}),
            );
        }
        persisted = true;
    }

    HttpReply::json(
        200,
        "OK",
        &serde_json::json!({
            "language_tag": lang,
            "persisted": persisted,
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
    match port.mutate_operational(move |ops| {
        let added = ops
            .experience_memory
            .record_episode(&eid, &lang_c, &utt_c, &resp_c, &src_c, reward, rev)?;
        Ok((added, ops.experience_memory.episodes.len()))
    }) {
        Ok((added, total)) => HttpReply::json(
            200,
            "OK",
            &serde_json::json!({
                "recorded": added,
                "episode_id": episode_id,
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
    match port.mutate_operational(move |ops| {
        let induced = ops.experience_memory.induce_variable_templates(min_support);
        Ok((
            induced,
            ops.experience_memory.idf_index.doc_count,
            ops.experience_memory.idf_index.df.len(),
        ))
    }) {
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
    match port.mutate_operational(move |ops| {
        Ok(ops.experience_memory.apply_feedback(&eid, positive, weight))
    }) {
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
