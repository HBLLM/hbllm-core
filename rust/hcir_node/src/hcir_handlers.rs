//! Real pure-Rust HTTP & WebSocket handlers for all `RequiredHcirCore` (80) and
//! `ConsolidatedAlias` (28) entrypoints, plus structured HTTP `410 Gone` retirement
//! responses for all `RetiredNonCore` (103) endpoints.
//!
//! Zero generic placeholder `200 OK` responses, zero external network sockets,
//! zero Python fallback, `#![forbid(unsafe_code)]`.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::Ordering;

use hbllm_hcir_codec::{
    decode_hcir_document, document_semantic_digest, encode_hcir_document, lower_to_meaning_ir,
    HcirBody, HcirDocument, HcirNodeKind, HcirNodeRecord, ParseLimits,
};
use hbllm_hcir_cognition::hbllm_hcir_graph::{FastEdge, FastNode};
use hbllm_hcir_cognition::hbllm_perception_rs::ffi::NativePerceptionCore;
use hbllm_hcir_cognition::{
    hydrate_reasoning_engine, AnswerPlanner, ClaimEntry, DialogueState, EvidenceRetriever,
    FeedbackOutcome, IntegratedRequest, MultimodalCycleLearner, MultimodalLearnerConfig,
    PendingIntent, RoleBoundClaim,
};
use hbllm_hcir_vm::{
    BranchMode, CognitiveMode, CognitiveStatus, EffectIntent, EpistemicSupport, TransportOutcome,
};
use serde::{Deserialize, Serialize};

use crate::auth::{require_permission, route_permission, VerifiedGrant};
use crate::entrypoints::{base64_encode, EntrypointDescriptor, EntrypointDisposition};
use crate::plugins::adapter_disposition_manifest;
use crate::server::NodeServerState;
use crate::state_persist::{ScopedWorkspacePort, WORKSPACE_STATE_EXT_KEY};

/// Record tracked in `NodeServerState::interventions` (`ADR 009`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InterventionRecord {
    pub intervention_id: String,
    pub tenant_id: String,
    pub workspace_id: String,
    pub principal_id: String,
    pub reason: String,
    pub resolved: bool,
    pub resolution: Option<String>,
}

/// Structured result of handling one catalog HTTP request.
pub struct HttpReply {
    pub code: u16,
    pub reason: &'static str,
    pub content_type: &'static str,
    pub body: String,
}

impl HttpReply {
    pub fn json(code: u16, reason: &'static str, val: &serde_json::Value) -> Self {
        Self {
            code,
            reason,
            content_type: "application/json",
            body: serde_json::to_string(val).unwrap_or_else(|_| "{}".to_string()),
        }
    }

    pub fn text(code: u16, reason: &'static str, content_type: &'static str, body: String) -> Self {
        Self {
            code,
            reason,
            content_type,
            body,
        }
    }
}

fn open_port(
    state: &NodeServerState,
    grant: &VerifiedGrant,
) -> Result<ScopedWorkspacePort, String> {
    state.open_workspace_for_grant(grant)
}

fn parse_catalog_json_body(body: &[u8]) -> Result<serde_json::Value, String> {
    if body.is_empty() {
        return Ok(serde_json::json!({}));
    }
    let val: serde_json::Value =
        serde_json::from_slice(body).map_err(|e| format!("invalid JSON body: {e}"))?;
    if !val.is_object() {
        return Err("JSON body must be an object".to_string());
    }
    Ok(val)
}

fn extract_str<'a>(v: &'a serde_json::Value, keys: &[&str]) -> Option<&'a str> {
    keys.iter().find_map(|k| v.get(*k).and_then(|x| x.as_str()))
}

pub(crate) fn base64_decode(input: &str) -> Result<Vec<u8>, String> {
    let clean: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if clean.is_empty() {
        return Ok(Vec::new());
    }
    if !clean.len().is_multiple_of(4) {
        return Err("invalid base64 length".to_string());
    }
    let val = |b: u8| -> Result<u8, String> {
        match b {
            b'A'..=b'Z' => Ok(b - b'A'),
            b'a'..=b'z' => Ok(b - b'a' + 26),
            b'0'..=b'9' => Ok(b - b'0' + 52),
            b'+' => Ok(62),
            b'/' => Ok(63),
            _ => Err("invalid base64 byte".to_string()),
        }
    };
    let mut out = Vec::with_capacity(clean.len() / 4 * 3);
    for chunk in clean.as_chunks::<4>().0 {
        let a = val(chunk[0])?;
        let b = val(chunk[1])?;
        out.push((a << 2) | (b >> 4));
        if chunk[2] != b'=' {
            let c = val(chunk[2])?;
            out.push((b << 4) | (c >> 2));
            if chunk[3] != b'=' {
                let d = val(chunk[3])?;
                out.push((c << 6) | d);
            }
        }
    }
    Ok(out)
}

fn parse_query_params(query: Option<&str>) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    let Some(q) = query else {
        return out;
    };
    for pair in q.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            if !k.is_empty() {
                out.insert(k.to_string(), v.to_string());
            }
        }
    }
    out
}

pub fn extract_chat_request(
    payload: &serde_json::Value,
    fallback_prefix: &str,
) -> IntegratedRequest {
    if let Ok(full) = serde_json::from_value::<IntegratedRequest>(payload.clone()) {
        return full;
    }
    let session_id = extract_str(payload, &["session_id"]).unwrap_or("default");
    let messages_val = payload.get("messages").and_then(|v| v.as_array());
    let text = extract_str(payload, &["text_query", "text", "message", "prompt"])
        .map(str::to_string)
        .or_else(|| {
            messages_val
                .and_then(|arr| arr.last())
                .and_then(|last| last.get("content"))
                .and_then(|c| c.as_str())
                .map(str::to_string)
        })
        .unwrap_or_default();
    // W06: bind derived idempotency identity to session_id + full ordered message
    // transcript (role, content, turn order), never just the last message text!
    let context_digest = if let Some(msgs) = messages_val {
        let mut h = blake3::Hasher::new();
        h.update(session_id.as_bytes());
        h.update(&[0u8]);
        for (idx, m) in msgs.iter().enumerate() {
            h.update(idx.to_string().as_bytes());
            h.update(b":");
            h.update(
                m.get("role")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .as_bytes(),
            );
            h.update(b":");
            h.update(
                m.get("content")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .as_bytes(),
            );
            h.update(&[0u8]);
        }
        h.finalize().to_hex().to_string()
    } else {
        blake3::hash(format!("{session_id}:{text}").as_bytes())
            .to_hex()
            .to_string()
    };
    let key = extract_str(payload, &["idempotency_key", "request_id"])
        .map(str::to_string)
        .unwrap_or_else(|| {
            let h = blake3::hash(format!("{fallback_prefix}:{context_digest}").as_bytes()).to_hex();
            format!("{fallback_prefix}:{}", &h[..16])
        });
    IntegratedRequest {
        idempotency_key: key,
        text_query: text,
        language_tag: extract_str(payload, &["language_tag", "lang"]).map(str::to_string),
        ..IntegratedRequest::default()
    }
}

/// Dispatch any catalog HTTP entrypoint, enforcing `410 Gone` on all `RetiredNonCore`
/// routes and executing real pure-Rust HCIR logic for every `RequiredHcirCore` and
/// `ConsolidatedAlias` route.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_catalog_http_real(
    state: &NodeServerState,
    ep: &EntrypointDescriptor,
    path_params: BTreeMap<String, String>,
    query: Option<&str>,
    claims: Option<&VerifiedGrant>,
    body: &[u8],
    now_ms: u64,
) -> HttpReply {
    dispatch_catalog_http_real_with_content_type(
        state,
        ep,
        path_params,
        query,
        claims,
        None,
        body,
        now_ms,
    )
}

/// Same as [`dispatch_catalog_http_real`] with the HTTP `Content-Type` header preserved
/// for bounded `multipart/form-data` document uploads (`W02`).
#[allow(clippy::too_many_arguments)]
pub fn dispatch_catalog_http_real_with_content_type(
    state: &NodeServerState,
    ep: &EntrypointDescriptor,
    path_params: BTreeMap<String, String>,
    query: Option<&str>,
    claims: Option<&VerifiedGrant>,
    content_type_header: Option<&str>,
    body: &[u8],
    now_ms: u64,
) -> HttpReply {
    // Explicitly retired non-core endpoints return 410 Gone (never fake 200 OK).
    if let EntrypointDisposition::RetiredNonCore { reason } = ep.disposition {
        return HttpReply::json(
            410,
            "Gone",
            &serde_json::json!({
                "error": "endpoint_retired",
                "disposition": "retired_non_core",
                "entrypoint_id": ep.entrypoint_id,
                "path": ep.path_or_symbol,
                "reason": reason,
            }),
        );
    }

    let is_multipart = content_type_header
        .is_some_and(|ct| ct.to_ascii_lowercase().starts_with("multipart/form-data"));
    let payload = if is_multipart {
        serde_json::json!({})
    } else {
        match parse_catalog_json_body(body) {
            Ok(v) => v,
            Err(e) => {
                return HttpReply::json(400, "Bad Request", &serde_json::json!({"error": e}));
            }
        }
    };
    let qparams = parse_query_params(query);
    let canonical_path = match ep.disposition {
        EntrypointDisposition::ConsolidatedAlias { canonical } => canonical,
        _ => ep.path_or_symbol,
    };

    // ── Public Health & Metrics ─────────────────────────────────────────────
    if matches!(
        canonical_path,
        "/health"
            | "/health/live"
            | "/health/ready"
            | "/metrics"
            | "/routing/stats"
            | "/v1/cognitive/telemetry"
    ) {
        if canonical_path == "/metrics" {
            let count = state.requests_served.load(Ordering::Relaxed);
            let docs = state
                .docs
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .index_doc_count();
            let txt = format!(
                "hbllm_requests_total {count}\nhbllm_indexed_spans {docs}\nhbllm_python_required 0\n"
            );
            return HttpReply::text(200, "OK", "text/plain; version=0.0.4", txt);
        }
        let reqs = state.requests_served.load(Ordering::Relaxed);
        return HttpReply::json(
            200,
            "OK",
            &serde_json::json!({
                "status": "ok",
                "ready": true,
                "runtime": "pure-rust",
                "python_required": false,
                "requests_served": reqs,
                "capabilities": state.capabilities.len(),
                "entrypoint_id": ep.entrypoint_id,
            }),
        );
    }

    // All non-health routes require authenticated, live (non-revoked/non-expired) claims
    // plus the centralized permission gate.
    let Some(grant) = claims else {
        return HttpReply::json(
            401,
            "Unauthorized",
            &serde_json::json!({"error": "unauthorized"}),
        );
    };
    if let Err(e) = state.verify_grant_live(grant, now_ms) {
        return HttpReply::json(
            401,
            "Unauthorized",
            &serde_json::json!({"error": format!("{e:?}")}),
        );
    }
    let required_perm = route_permission(ep.method, canonical_path);
    if let Err(e) = require_permission(grant, required_perm) {
        return HttpReply::json(403, "Forbidden", &serde_json::json!({"error": e}));
    }
    let key = grant.key();

    // ── W02 Exact-Path Overrides (prevent unsafe alias collapse) ────────────
    match (ep.method, ep.path_or_symbol) {
        ("GET", "/api/memory/stats") => {
            return crate::collection_handlers::handle_memory_stats(state, grant)
        }
        ("POST", "/api/memory/browse") => {
            let sf = extract_str(&payload, &["session_id"]);
            return crate::collection_handlers::handle_memory_browse(
                state, grant, sf, &qparams, &payload, 20,
            );
        }
        ("POST", "/api/memory/search") => {
            return crate::collection_handlers::handle_memory_search(state, grant, &payload);
        }
        ("POST", "/api/memory/forget") => {
            return crate::collection_handlers::handle_memory_forget_isolated(
                state, grant, &payload,
            );
        }
        ("GET", "/api/memory/export") => {
            let sf = qparams.get("session_id").map(String::as_str);
            return crate::collection_handlers::handle_memory_browse(
                state, grant, sf, &qparams, &payload, 1000,
            );
        }
        ("GET", "/api/knowledge-graph/entities") => {
            return crate::collection_handlers::handle_kg_entities(state, grant, &qparams);
        }
        ("GET", "/api/knowledge-graph/stats") => {
            return crate::collection_handlers::handle_kg_stats(state, grant);
        }
        ("POST", "/api/knowledge-graph/neighbors") => {
            return crate::collection_handlers::handle_kg_neighbors(state, grant, &payload);
        }
        // W08: destructive weight reset MUST fail closed with 403 instead of aliasing to GET status!
        ("POST", "/studio/learning/reset_weights") => {
            return HttpReply::json(
                403,
                "Forbidden",
                &serde_json::json!({
                    "error": "weight_reset_disabled",
                    "detail": "Synaptic weight reset is disabled by default; requires explicit opt-in and admin authority."
                }),
            );
        }
        _ => {}
    }

    match (ep.method, canonical_path) {
        // ── Chat / Turn / Streaming Aliases ─────────────────────────────────
        ("POST", "/v1/turn") => {
            let req = extract_chat_request(&payload, "chat");
            match state.process_dialogue(grant, &req) {
                Ok(receipt) => {
                    if ep.path_or_symbol == "/v1/chat/completions" {
                        let session_id =
                            extract_str(&payload, &["session_id"]).unwrap_or("default");
                        // P1.2: If this exact idempotency_key was already answered in this session,
                        // return the frozen committed answer + response_plan EVEN if workspace
                        // evidence changed afterwards!
                        let prior_ops = open_port(state, grant)
                            .ok()
                            .and_then(|p| p.read_operational().ok())
                            .unwrap_or_default();
                        let prior_hist = prior_ops
                            .session_history
                            .get(session_id)
                            .cloned()
                            .unwrap_or_default();
                        if let Some(frozen) = prior_hist.iter().find(|e| {
                            e.get("idempotency_key").and_then(|v| v.as_str())
                                == Some(req.idempotency_key.as_str())
                        }) {
                            let frozen_answer =
                                frozen.get("assistant").and_then(|v| v.as_str()).unwrap_or(
                                    "I do not have sufficient grounded evidence to answer that.",
                                );
                            let frozen_plan = frozen
                                .get("response_plan")
                                .cloned()
                                .unwrap_or(serde_json::Value::Null);
                            return HttpReply::json(
                                200,
                                "OK",
                                &serde_json::json!({
                                    "id": format!("chatcmpl-{}", &receipt.turn.receipt_digest[..12.min(receipt.turn.receipt_digest.len())]),
                                    "object": "chat.completion",
                                    "model": "hbllm-hcir-pure-rust",
                                    "session_id": session_id,
                                    "session_turns": prior_hist.len(),
                                    "idempotency_key": req.idempotency_key,
                                    "replayed_frozen_answer": true,
                                    "choices": [{
                                        "index": 0,
                                        "message": {"role": "assistant", "content": frozen_answer},
                                        "finish_reason": "stop"
                                    }],
                                    "response_plan": frozen_plan,
                                    "hcir_receipt": receipt,
                                    "durable": true,
                                }),
                            );
                        }
                        // Hydrate persistent DialogueState, PendingActionDraft & workspace ConstructionGrammar.
                        let mut dialogue = prior_ops
                            .dialogue_states
                            .get(session_id)
                            .cloned()
                            .unwrap_or_else(DialogueState::new);
                        let mut pending_action = prior_ops.pending_actions.get(session_id).cloned();
                        let active_lang = crate::learning_api::resolve_chat_language(
                            req.language_tag.as_deref(),
                            dialogue.active_language.as_deref(),
                            &req.text_query,
                            state.language_pack.as_deref(),
                        );
                        let raw_words = crate::learning_api::word_tokens(&req.text_query);
                        let stripped_words = match state.language_pack.as_ref() {
                            Some(p) => {
                                match p.strip_polite_tokens_checked(&active_lang, &raw_words) {
                                    Ok(w) => w,
                                    Err(e) => {
                                        return HttpReply::json(
                                            500,
                                            "Internal Server Error",
                                            &serde_json::json!({"error": format!("language_pack_integrity_error: {e}")}),
                                        );
                                    }
                                }
                            }
                            None => raw_words.clone(),
                        };

                        // Construction matching priority: active graph-backed `construction_node`s
                        // (excluding SUSPENDED nodes whose dependent concept was forgotten) win over
                        // legacy operational templates and the shared language pack.
                        let (active_cxn_grammar, active_cxn_meta, graph_exp_fallback) =
                            if let Ok(port_g) = open_port(state, grant) {
                                if let Ok(snap_g) = port_g.read_view().snapshot() {
                                    let (mut g_cxn, mut g_meta) =
                                    hbllm_hcir_cognition::hydrate_construction_grammar_from_graph(
                                        &snap_g,
                                    )
                                    .unwrap_or_else(|_| {
                                        (
                                            hbllm_hcir_cognition::ConstructionGrammar::new(),
                                            std::collections::BTreeMap::new(),
                                        )
                                    });
                                    let suspended: std::collections::BTreeSet<String> = snap_g
                                        .nodes_of_type(hbllm_hcir_cognition::NODE_TYPE_CONSTRUCTION)
                                        .into_iter()
                                        .filter(|n| {
                                            n.lifecycle != hbllm_hcir_cognition::VALIDITY_ACTIVE
                                        })
                                        .filter_map(|n| n.properties.get("template_id").cloned())
                                        .collect();
                                    let active_ids: std::collections::BTreeSet<String> =
                                        g_cxn.templates().iter().map(|t| t.id.clone()).collect();
                                    for t in prior_ops.construction_grammar.templates() {
                                        if !active_ids.contains(&t.id) && !suspended.contains(&t.id)
                                        {
                                            g_cxn.learn(t.clone());
                                            if let Some(m) = prior_ops.construction_meta.get(&t.id)
                                            {
                                                g_meta.insert(t.id.clone(), m.clone());
                                            }
                                        }
                                    }
                                    let exp_fb = if prior_ops.experience_memory.episodes.is_empty()
                                        && !snap_g
                                            .nodes_of_type(hbllm_hcir_cognition::NODE_TYPE_EPISODE)
                                            .is_empty()
                                    {
                                        hbllm_hcir_cognition::hydrate_experience_memory_from_graph(
                                            &snap_g,
                                        )
                                        .ok()
                                    } else {
                                        None
                                    };
                                    (g_cxn, g_meta, exp_fb)
                                } else {
                                    (
                                        prior_ops.construction_grammar.clone(),
                                        prior_ops.construction_meta.clone(),
                                        None,
                                    )
                                }
                            } else {
                                (
                                    prior_ops.construction_grammar.clone(),
                                    prior_ops.construction_meta.clone(),
                                    None,
                                )
                            };
                        let (matched_intent, mut matched_source) = if let Some(wm) =
                            crate::learning_api::match_workspace_construction_clauses(
                                &active_cxn_grammar,
                                &active_cxn_meta,
                                &active_lang,
                                &req.text_query,
                                &raw_words,
                                &stripped_words,
                            ) {
                            (Some(wm), Some("workspace_construction_grammar"))
                        } else if let Some(p) = state.language_pack.as_ref() {
                            match p.match_construction_checked(&active_lang, &req.text_query) {
                                Ok(Some(pm)) => (Some(pm), Some("language_pack")),
                                Ok(None) => (None, None),
                                Err(e) => {
                                    return HttpReply::json(
                                        500,
                                        "Internal Server Error",
                                        &serde_json::json!({"error": format!("language_pack_integrity_error: {e}")}),
                                    );
                                }
                            }
                        } else {
                            (None, None)
                        };
                        let expanded_terms = match state.language_pack.as_ref() {
                            Some(p) => {
                                match p.expand_terms_checked(&active_lang, &req.text_query) {
                                    Ok(t) => t,
                                    Err(e) => {
                                        return HttpReply::json(
                                            500,
                                            "Internal Server Error",
                                            &serde_json::json!({"error": format!("language_pack_integrity_error: {e}")}),
                                        );
                                    }
                                }
                            }
                            None => Vec::new(),
                        };

                        // MM4/P1.2: synthesize grounded answer text from ACTIVE workspace claims &
                        // learned multimodal bindings via AnswerPlanner, with language-independent
                        // multi-turn session referent continuity and cross-lingual pack expansion.
                        let mut answer_text =
                            "I do not have sufficient grounded evidence to answer that."
                                .to_string();
                        let mut response_plan_json = serde_json::Value::Null;
                        let mut context_resolved = false;
                        let mut resolved_referents: std::collections::BTreeSet<String> =
                            std::collections::BTreeSet::new();
                        let mut matched_count = 0usize;
                        let mut uncertain_reference = false;
                        let mut topic_changed = false;
                        let mut correction_applied = false;
                        let mut new_ambiguities: Vec<String> = Vec::new();
                        let mut new_correction: Option<(String, String)> = None;
                        let mut new_negation: Option<String> = None;
                        let mut pending_delta: u8 = 0; // 0 = no change, 1 = set, 2 = clear
                        let mut draft_status: Option<&'static str> = None;
                        let mut matched_role_claims_out: Vec<RoleBoundClaim> = Vec::new();
                        let prior_hist_snapshot: Vec<serde_json::Value> = prior_hist.clone();
                        let prev_referent: Option<String> = dialogue
                            .resolve_referent("last_symbol")
                            .map(str::to_string)
                            .or_else(|| dialogue.salient_referent().map(str::to_string))
                            .or_else(|| {
                                prior_hist_snapshot
                                    .last()
                                    .and_then(|h| h.get("resolved_referent"))
                                    .and_then(|v| v.as_str())
                                    .map(str::to_string)
                            });
                        let is_pure_dialogue_act = matched_intent.as_ref().is_some_and(|m| {
                            if m.target_capability == "dialogue.greet" && raw_words.len() > 4 {
                                return false;
                            }
                            m.target_capability.starts_with("dialogue.")
                                || m.target_capability.starts_with("action.")
                                || m.target_capability.starts_with("knowledge.")
                                || m.target_capability.starts_with("memory.")
                        });
                        if let Ok(port) = open_port(state, grant) {
                            let rv = port.read_view();
                            let query_tokens: Vec<String> = req
                                .text_query
                                .split(|c: char| !c.is_alphanumeric())
                                .filter(|t| !t.is_empty())
                                .map(str::to_lowercase)
                                .collect();
                            let active_profile = state.language_profiles.get(&active_lang);
                            let mut token_set: std::collections::BTreeSet<String> =
                                query_tokens.iter().cloned().collect();
                            if let Some(prof) = active_profile {
                                let q_refs: Vec<&str> =
                                    query_tokens.iter().map(String::as_str).collect();
                                token_set.extend(
                                    hbllm_hcir_cognition::expand_tokens_with_profile_synonyms(
                                        &q_refs, prof,
                                    ),
                                );
                            }
                            for exp in &expanded_terms {
                                for tok in exp
                                    .split(|c: char| !c.is_alphanumeric())
                                    .filter(|t| !t.is_empty())
                                {
                                    token_set.insert(tok.to_lowercase());
                                }
                            }
                            let mut retriever = EvidenceRetriever::new();
                            let mut matched_role_claims: Vec<RoleBoundClaim> = Vec::new();
                            let allowed =
                                std::collections::BTreeSet::from(["workspace".to_string()]);
                            let mut contradiction_notes: Vec<String> = Vec::new();
                            // Build unsupervised IDF index over workspace claims + experience memory
                            // (automatically suppresses ubiquitous filler words like "is"/"are"/"you" in any language!).
                            let mut live_idf = prior_ops.experience_memory.idf_index.clone();
                            if let Ok(re_idf) = hydrate_reasoning_engine(&rv) {
                                for clm in re_idf.claims().values() {
                                    let ctoks: Vec<String> = [
                                        clm.subject.as_str(),
                                        clm.predicate.as_str(),
                                        clm.object.as_str(),
                                    ]
                                    .into_iter()
                                    .flat_map(|f| {
                                        f.split(|c: char| !c.is_alphanumeric())
                                            .filter(|t| !t.is_empty())
                                            .map(str::to_lowercase)
                                    })
                                    .collect();
                                    live_idf.observe_document(&ctoks);
                                }
                            }
                            let mut query_mentions_known_subject = false;
                            let mut gather = |toks: &std::collections::BTreeSet<String>,
                                              ret: &mut EvidenceRetriever,
                                              all_claims: &mut Vec<RoleBoundClaim>,
                                              cnotes: &mut Vec<String>,
                                              refs: &mut std::collections::BTreeSet<String>,
                                              named_subj: &mut bool|
                             -> usize {
                                let mut cnt = 0usize;
                                if let Ok(re) = hydrate_reasoning_engine(&rv) {
                                    let contras = re.detect_contradictions();
                                    let q_informative: Vec<String> = toks
                                        .iter()
                                        .filter(|t| live_idf.is_informative(t))
                                        .cloned()
                                        .collect();
                                    // Multi-entity relational bridging gate (language-blind):
                                    // count DISTINCT whole claim subjects (preserving `_` so
                                    // `boiler_alpha` is ONE entity, never split into two!).
                                    // If a query mentions 2+ distinct known workspace subjects
                                    // with NO non-taxonomic claim path linking any pair, abstain
                                    // honestly rather than returning an unrelated single-entity claim.
                                    let q_entity_units: std::collections::BTreeSet<String> = req
                                        .text_query
                                        .split(|c: char| !c.is_alphanumeric() && c != '_')
                                        .filter(|t| !t.is_empty())
                                        .map(str::to_lowercase)
                                        .collect();
                                    let known_subjects: std::collections::BTreeSet<String> = re
                                        .claims()
                                        .values()
                                        .map(|clm| clm.subject.trim().to_lowercase())
                                        .filter(|s| !s.is_empty())
                                        .filter(|s| {
                                            // Avoid treating common stopword subjects as entities.
                                            s.contains('_')
                                                || s.contains(' ')
                                                || live_idf.is_informative(s)
                                        })
                                        .collect();
                                    let q_subjects: Vec<String> = known_subjects
                                        .iter()
                                        .filter(|subj| {
                                            if subj.contains(' ') {
                                                let s_lo = req.text_query.to_lowercase();
                                                s_lo.contains(subj.as_str())
                                            } else {
                                                q_entity_units.contains(*subj)
                                            }
                                        })
                                        .cloned()
                                        .collect();
                                    if !q_subjects.is_empty() {
                                        *named_subj = true;
                                    }
                                    if q_subjects.len() >= 2 {
                                        let mut any_linked = false;
                                        'pair: for i in 0..q_subjects.len() {
                                            for j in (i + 1)..q_subjects.len() {
                                                if re.are_entities_connected_excluding(
                                                    &q_subjects[i],
                                                    &q_subjects[j],
                                                    3,
                                                    &["is_a", "hypernym", "definition", "gloss"],
                                                ) {
                                                    any_linked = true;
                                                    break 'pair;
                                                }
                                            }
                                        }
                                        if !any_linked {
                                            return 0;
                                        }
                                    }
                                    for clm in re.claims().values() {
                                        let subj_toks: Vec<String> = clm
                                            .subject
                                            .split(|c: char| !c.is_alphanumeric())
                                            .filter(|t| !t.is_empty())
                                            .map(str::to_lowercase)
                                            .collect();
                                        let mut pred_obj_toks = Vec::new();
                                        let mut doc_toks = Vec::new();
                                        doc_toks.extend(subj_toks.iter().cloned());
                                        doc_toks.extend(subj_toks.iter().cloned());
                                        for f in [clm.predicate.as_str(), clm.object.as_str()] {
                                            for t in f
                                                .split(|c: char| !c.is_alphanumeric())
                                                .filter(|t| !t.is_empty())
                                                .map(str::to_lowercase)
                                            {
                                                pred_obj_toks.push(t.clone());
                                                doc_toks.push(t);
                                            }
                                        }
                                        // Prevent generic words like "in"/"from"/"all" in claim objects
                                        // from hijacking unrelated queries: require either an informative
                                        // subject token hit (spec >= 0.25) or strong BM25 overlap (>= 0.45)
                                        // on high-specificity tokens (spec >= 0.35).
                                        let subj_hit = subj_toks.iter().any(|st| {
                                            q_informative.contains(st)
                                                && live_idf.specificity(st) >= 0.25
                                        });
                                        let pred_obj_hit = pred_obj_toks
                                            .iter()
                                            .any(|pt| q_informative.contains(pt));
                                        let spec_q: Vec<String> = q_informative
                                            .iter()
                                            .filter(|t| live_idf.specificity(t) >= 0.35)
                                            .cloned()
                                            .collect();
                                        let bm25_hit = !spec_q.is_empty()
                                            && live_idf.bm25_normalized(&spec_q, &doc_toks) >= 0.45;
                                        // Reject spurious subject-only fallback on long unaligned
                                        // comparative/relational queries (0 predicate/object overlap,
                                        // >=4 unmatched low-df tokens, <20% query token coverage).
                                        if subj_hit && !pred_obj_hit && !bm25_hit {
                                            let claim_tok_set: std::collections::BTreeSet<&str> =
                                                doc_toks.iter().map(String::as_str).collect();
                                            let matched_n = query_tokens
                                                .iter()
                                                .filter(|qt| {
                                                    live_idf.is_informative(qt)
                                                        && claim_tok_set.contains(qt.as_str())
                                                })
                                                .count();
                                            let unmatched_low_df: std::collections::BTreeSet<&str> =
                                                query_tokens
                                                    .iter()
                                                    .filter(|qt| {
                                                        !claim_tok_set.contains(qt.as_str())
                                                    })
                                                    .filter(|qt| {
                                                        live_idf.doc_count < 5
                                                            || (live_idf
                                                                .df
                                                                .get(qt.as_str())
                                                                .copied()
                                                                .unwrap_or(0)
                                                                as f64
                                                                / live_idf.doc_count as f64)
                                                                < 0.25
                                                    })
                                                    .map(String::as_str)
                                                    .collect();
                                            if unmatched_low_df.len() >= 4
                                                && matched_n.saturating_mul(5) < query_tokens.len()
                                            {
                                                continue;
                                            }
                                        }
                                        let fields_match = subj_hit || bm25_hit;
                                        if fields_match {
                                            refs.insert(clm.subject.clone());
                                            let is_contradicted = contras.iter().any(|p| {
                                                p.positive_claim_id == clm.claim_id
                                                    || p.negative_claim_id == clm.claim_id
                                            });
                                            if is_contradicted {
                                                cnotes.push(format!(
                                                    "contradiction_detected:{}",
                                                    clm.claim_id
                                                ));
                                            }
                                            let realized_pred = active_profile
                                                .and_then(|prof| {
                                                    prof.preferred_adposition_surface(
                                                        &clm.predicate,
                                                    )
                                                })
                                                .unwrap_or(clm.predicate.as_str());
                                            let rc = RoleBoundClaim {
                                                claim_id: clm.claim_id.clone(),
                                                subject: clm.subject.clone(),
                                                relation: if clm.negated {
                                                    format!("not {realized_pred}")
                                                } else {
                                                    realized_pred.to_string()
                                                },
                                                object: clm.object.clone(),
                                                polarity: if clm.negated {
                                                    "negative".into()
                                                } else {
                                                    "positive".into()
                                                },
                                                timestamp_ms: None,
                                                unit: None,
                                                provenance: clm.source_id.clone(),
                                                scope: "workspace".into(),
                                                entailed: clm.epistemic_confidence >= 0.8
                                                    && !is_contradicted,
                                                uncertainty: Some(if is_contradicted {
                                                    1.0
                                                } else {
                                                    (1.0 - clm.epistemic_confidence).clamp(0.0, 1.0)
                                                }),
                                            };
                                            all_claims.push(rc.clone());
                                            ret.index(rc);
                                            cnt += 1;
                                        }
                                    }
                                }
                                // Ground active multimodal concept names matching exact Unicode tokens.
                                for tok in toks {
                                    if let Ok(pred) = MultimodalCycleLearner::query_text_only(
                                        &rv, "chat-q", tok, None,
                                    ) {
                                        if let Some(cid) = pred.concept_id {
                                            let label_list = if pred.names.is_empty() {
                                                tok.clone()
                                            } else {
                                                pred.names.join(", ")
                                            };
                                            let rc = RoleBoundClaim {
                                                claim_id: format!("mm:{tok}"),
                                                subject: tok.clone(),
                                                relation: "denotes".into(),
                                                object: format!("{cid} ({label_list})"),
                                                polarity: "positive".into(),
                                                timestamp_ms: None,
                                                unit: None,
                                                provenance: "hcir.mind.v2:NAMED_BY".into(),
                                                scope: "workspace".into(),
                                                entailed: false,
                                                uncertainty: Some(
                                                    (1.0 - pred.confidence).clamp(0.0, 1.0),
                                                ),
                                            };
                                            all_claims.push(rc.clone());
                                            ret.index(rc);
                                            cnt += 1;
                                        } else if !pred.ambiguous_candidates.is_empty() {
                                            if !dialogue.unresolved_ambiguities.contains(tok) {
                                                dialogue.unresolved_ambiguities.push(tok.clone());
                                            }
                                            if !new_ambiguities.contains(tok) {
                                                new_ambiguities.push(tok.clone());
                                            }
                                            let rc = RoleBoundClaim {
                                                claim_id: format!("mm-amb:{tok}"),
                                                subject: tok.clone(),
                                                relation: "is_ambiguous_among".into(),
                                                object: pred.ambiguous_candidates.join(", "),
                                                polarity: "uncertain".into(),
                                                timestamp_ms: None,
                                                unit: None,
                                                provenance: "hcir.mind.v2:NAMED_BY".into(),
                                                scope: "workspace".into(),
                                                entailed: false,
                                                uncertainty: Some(1.0),
                                            };
                                            all_claims.push(rc.clone());
                                            ret.index(rc);
                                            cnt += 1;
                                        }
                                    }
                                }
                                cnt
                            };
                            let structural_slots =
                                crate::learning_api::extract_structural_slots(&req.text_query);
                            let awaiting_slot_reply = pending_action
                                .as_ref()
                                .is_some_and(|d| !d.awaiting_confirmation)
                                && !structural_slots.is_empty()
                                && matched_intent.is_none();
                            // R08/MM4: empty or punctuation-only queries MUST NOT admit all claims.
                            if !query_tokens.is_empty() && !is_pure_dialogue_act {
                                matched_count = gather(
                                    &token_set,
                                    &mut retriever,
                                    &mut matched_role_claims,
                                    &mut contradiction_notes,
                                    &mut resolved_referents,
                                    &mut query_mentions_known_subject,
                                );
                                // S7: explicit referent/correction/topic continuity — only follow
                                // the most recent referent (never pool unrelated older turns!).
                                if matched_count > 0 {
                                    if let Some(ref prev_ref) = prev_referent {
                                        if resolved_referents.len() == 1
                                            && !resolved_referents.contains(prev_ref)
                                        {
                                            topic_changed = true;
                                            if payload
                                                .get("correction")
                                                .and_then(|v| v.as_bool())
                                                .unwrap_or(false)
                                            {
                                                correction_applied = true;
                                            }
                                        }
                                    }
                                } else if !awaiting_slot_reply && !query_mentions_known_subject {
                                    let mut prior_toks: std::collections::BTreeSet<String> =
                                        std::collections::BTreeSet::new();
                                    if let Some(arr) =
                                        payload.get("messages").and_then(|v| v.as_array())
                                    {
                                        if arr.len() > 1 {
                                            for m in arr.iter().take(arr.len() - 1).rev() {
                                                if m.get("role").and_then(|v| v.as_str())
                                                    == Some("user")
                                                {
                                                    if let Some(c) =
                                                        m.get("content").and_then(|v| v.as_str())
                                                    {
                                                        prior_toks.extend(
                                                            c.split(|ch: char| {
                                                                !ch.is_alphanumeric()
                                                            })
                                                            .filter(|t| t.len() >= 2)
                                                            .map(str::to_lowercase),
                                                        );
                                                        break;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    if prior_toks.is_empty() {
                                        if let Some(ref prev_ref) = prev_referent {
                                            prior_toks.extend(
                                                prev_ref
                                                    .split(|ch: char| !ch.is_alphanumeric())
                                                    .filter(|t| t.len() >= 2)
                                                    .map(str::to_lowercase),
                                            );
                                        } else if let Some(last_hist) = prior_hist_snapshot.last() {
                                            if let Some(u) =
                                                last_hist.get("user").and_then(|v| v.as_str())
                                            {
                                                prior_toks.extend(
                                                    u.split(|ch: char| !ch.is_alphanumeric())
                                                        .filter(|t| t.len() >= 2)
                                                        .map(str::to_lowercase),
                                                );
                                            }
                                        }
                                    }
                                    if !prior_toks.is_empty() {
                                        token_set.extend(prior_toks);
                                        let mut ignored_named = false;
                                        let m2 = gather(
                                            &token_set,
                                            &mut retriever,
                                            &mut matched_role_claims,
                                            &mut contradiction_notes,
                                            &mut resolved_referents,
                                            &mut ignored_named,
                                        );
                                        if m2 > 0 {
                                            matched_count = m2;
                                            context_resolved = true;
                                        }
                                    }
                                }
                                uncertain_reference = resolved_referents.len() > 1;
                            }
                            let want_corr = payload
                                .get("correction")
                                .and_then(|v| v.as_bool())
                                .unwrap_or(false);
                            let want_neg = payload
                                .get("negation")
                                .and_then(|v| v.as_bool())
                                .unwrap_or(false);
                            if want_corr || want_neg {
                                if let Some(cid) = payload.get("claim_id").and_then(|v| v.as_str())
                                {
                                    let exists = hydrate_reasoning_engine(&rv)
                                        .ok()
                                        .is_some_and(|re| re.claims().contains_key(cid));
                                    if !exists {
                                        return HttpReply::json(
                                            404,
                                            "Not Found",
                                            &serde_json::json!({"error": "unknown_claim_id", "claim_id": cid}),
                                        );
                                    }
                                    if want_corr {
                                        let val = payload
                                            .get("corrected_value")
                                            .and_then(|v| v.as_str())
                                            .unwrap_or(&req.text_query);
                                        dialogue.record_correction(cid, val);
                                        new_correction = Some((cid.to_string(), val.to_string()));
                                        correction_applied = true;
                                    }
                                    if want_neg {
                                        dialogue.record_negation(cid);
                                        new_negation = Some(cid.to_string());
                                    }
                                }
                            }
                            matched_role_claims_out = matched_role_claims.clone();
                            dialogue.detect_conflicts(&matched_role_claims);

                            let hits = if matched_count > 0 {
                                retriever.retrieve(&allowed, None)
                            } else {
                                Vec::new()
                            };
                            if let Ok(plan) = AnswerPlanner::new().plan(
                                &req.idempotency_key,
                                &receipt.turn.receipt_digest,
                                &hits,
                                &dialogue,
                                &format!("{:?}", receipt.turn.action_status),
                            ) {
                                let abstained = plan
                                    .claims
                                    .iter()
                                    .all(|c| c.support == EpistemicSupport::Abstained);
                                if !abstained {
                                    let body_text = plan
                                        .claims
                                        .iter()
                                        .map(|c| c.text.as_str())
                                        .collect::<Vec<_>>()
                                        .join("; ");
                                    answer_text = if contradiction_notes.is_empty() {
                                        body_text
                                    } else {
                                        format!(
                                            "{body_text} [contradictions: {}]",
                                            contradiction_notes.join(", ")
                                        )
                                    };
                                }
                                response_plan_json =
                                    serde_json::to_value(&plan).unwrap_or(serde_json::Value::Null);
                            }
                            let mut realized_reply = matched_count > 0;

                            // Declarative dialogue-act, action slot-filling, and pack frame realization.
                            let pack_err = |e: String| {
                                HttpReply::json(
                                    500,
                                    "Internal Server Error",
                                    &serde_json::json!({"error": format!("language_pack_integrity_error: {e}")}),
                                )
                            };
                            let pack_render =
                                |key: &str,
                                 vars: &[(&str, &str)]|
                                 -> Result<Option<String>, String> {
                                    match state.language_pack.as_ref() {
                                        Some(p) => p.render_frame_checked(&active_lang, key, vars),
                                        None => Ok(None),
                                    }
                                };
                            let pack_action_label = |cap: &str| -> Result<Option<String>, String> {
                                match state.language_pack.as_ref() {
                                    Some(p) => p.action_label_checked(&active_lang, cap),
                                    None => Ok(None),
                                }
                            };
                            let pack_slot_label = |slot: &str| -> Result<Option<String>, String> {
                                match state.language_pack.as_ref() {
                                    Some(p) => p.slot_label_checked(&active_lang, slot),
                                    None => Ok(None),
                                }
                            };
                            let render_action_msg =
                                |draft: &crate::state_persist::PendingActionDraft| -> Result<String, String> {
                                    let missing =
                                        crate::learning_api::missing_required_slots(draft);
                                    let action_lbl = pack_action_label(&draft.capability)?
                                        .unwrap_or_else(|| draft.capability.clone());
                                    if !missing.is_empty() {
                                        let mut localized_missing = Vec::with_capacity(missing.len());
                                        for s in &missing {
                                            localized_missing.push(
                                                pack_slot_label(s)?.unwrap_or_else(|| s.clone()),
                                            );
                                        }
                                        let m_str = localized_missing.join(", ");
                                        Ok(pack_render(
                                            "clarify_slot",
                                            &[("action", &action_lbl), ("missing_slots", &m_str)],
                                        )?
                                        .unwrap_or_else(|| {
                                            format!("missing_slots:{action_lbl}:{m_str}")
                                        }))
                                    } else {
                                        let summary =
                                            crate::learning_api::format_slot_summary(draft);
                                        Ok(pack_render(
                                            "action_confirm",
                                            &[("action", &action_lbl), ("summary", &summary)],
                                        )?
                                        .unwrap_or_else(|| {
                                            format!("awaiting_confirmation:{action_lbl}:{summary}")
                                        }))
                                    }
                                };

                            if let Some(ref mi) = matched_intent {
                                let cap = mi.target_capability.as_str();
                                if cap == "dialogue.confirm_yes" && pending_action.is_some() {
                                    let done = pending_action.take().unwrap();
                                    let summary = crate::learning_api::format_slot_summary(&done);
                                    let action_lbl = match pack_action_label(&done.capability) {
                                        Ok(v) => v.unwrap_or_else(|| done.capability.clone()),
                                        Err(e) => return pack_err(e),
                                    };
                                    let base_msg = match pack_render("confirm_yes", &[]) {
                                        Ok(v) => v.unwrap_or_else(|| "confirmed_draft".to_string()),
                                        Err(e) => return pack_err(e),
                                    };
                                    answer_text = if summary.is_empty() {
                                        base_msg
                                    } else {
                                        format!("{base_msg} [{action_lbl}: {summary}]")
                                    };
                                    draft_status = Some("confirmed_draft");
                                    pending_delta = 2;
                                    realized_reply = true;
                                } else if cap == "dialogue.confirm_no" && pending_action.is_some() {
                                    pending_action = None;
                                    answer_text = match pack_render("confirm_no", &[]) {
                                        Ok(v) => v.unwrap_or_else(|| "cancelled_draft".to_string()),
                                        Err(e) => return pack_err(e),
                                    };
                                    draft_status = Some("cancelled_draft");
                                    pending_delta = 2;
                                    realized_reply = true;
                                } else if cap.starts_with("action.") {
                                    let spec = match state.language_pack.as_ref() {
                                        Some(p) => match p.action_spec_checked(&active_lang, cap) {
                                            Ok(s) => s,
                                            Err(e) => return pack_err(e),
                                        },
                                        None => None,
                                    };
                                    let mut slots = mi.bindings.clone();
                                    for (k, v) in structural_slots {
                                        slots.insert(k, v);
                                    }
                                    let mut draft = crate::state_persist::PendingActionDraft {
                                        action_id: format!(
                                            "draft:{}",
                                            &receipt.turn.receipt_digest
                                                [..12.min(receipt.turn.receipt_digest.len())]
                                        ),
                                        template_id: mi.template_id.clone(),
                                        intent: mi.intent.clone(),
                                        capability: cap.to_string(),
                                        language_tag: active_lang.clone(),
                                        slots,
                                        required_slots: spec
                                            .as_ref()
                                            .map(|s| s.required_slots.clone())
                                            .unwrap_or_else(|| vec!["target".to_string()]),
                                        optional_slots: spec
                                            .as_ref()
                                            .map(|s| s.optional_slots.clone())
                                            .unwrap_or_default(),
                                        awaiting_confirmation: false,
                                        status: "collecting_slots".to_string(),
                                    };
                                    let missing =
                                        crate::learning_api::missing_required_slots(&draft);
                                    if missing.is_empty() {
                                        draft.awaiting_confirmation = true;
                                        draft.status = "awaiting_confirmation".to_string();
                                        draft_status = Some("awaiting_confirmation");
                                    } else {
                                        draft_status = Some("collecting_slots");
                                    }
                                    answer_text = match render_action_msg(&draft) {
                                        Ok(m) => m,
                                        Err(e) => return pack_err(e),
                                    };
                                    pending_action = Some(draft);
                                    pending_delta = 1;
                                    realized_reply = true;
                                } else if cap.starts_with("knowledge.") {
                                    let explicit_target = mi.bindings.get("target").cloned();
                                    let resolved_from_ctx = explicit_target.is_none();
                                    let target_opt =
                                        explicit_target.or_else(|| prev_referent.clone());
                                    if let Some(target) = target_opt {
                                        if let Ok(re) = hydrate_reasoning_engine(&rv) {
                                            let rendered_opt = match cap {
                                                "knowledge.explain_why" => {
                                                    let chain =
                                                        re.trace_backward_chain("causes", &target, 8);
                                                    if !chain.is_empty() {
                                                        Some(hbllm_hcir_cognition::ReasoningEngine::format_backward_chain(&target, &chain))
                                                    } else {
                                                        re.explain_entity(&target, 4).map(|exp| {
                                                            hbllm_hcir_cognition::ReasoningEngine::format_explanation(&exp)
                                                        })
                                                    }
                                                }
                                                "knowledge.explain_how" => {
                                                    let chain =
                                                        re.trace_forward_chain("requires", &target, 8);
                                                    if !chain.is_empty() {
                                                        Some(hbllm_hcir_cognition::ReasoningEngine::format_forward_chain(&chain))
                                                    } else {
                                                        re.explain_entity(&target, 4).map(|exp| {
                                                            hbllm_hcir_cognition::ReasoningEngine::format_explanation(&exp)
                                                        })
                                                    }
                                                }
                                                _ => re.explain_entity(&target, 4).map(|exp| {
                                                    hbllm_hcir_cognition::ReasoningEngine::format_explanation(&exp)
                                                }),
                                            };
                                            if let Some(txt) = rendered_opt {
                                                answer_text = txt;
                                                resolved_referents.insert(target);
                                                if resolved_from_ctx {
                                                    context_resolved = true;
                                                }
                                            } else {
                                                answer_text = format!(
                                                    "I do not know; I do not have sufficient grounded evidence about {target}."
                                                );
                                            }
                                        }
                                    } else {
                                        answer_text =
                                            "I do not have sufficient grounded evidence to answer that."
                                                .to_string();
                                    }
                                    realized_reply = true;
                                } else if cap.starts_with("memory.") {
                                    match cap {
                                        "memory.recall" => {
                                            let explicit_target =
                                                mi.bindings.get("target").cloned();
                                            let resolved_from_ctx = explicit_target.is_none();
                                            if let Some(target) =
                                                explicit_target.or_else(|| prev_referent.clone())
                                            {
                                                if let Ok(re) = hydrate_reasoning_engine(&rv) {
                                                    if let Some(exp) = re.explain_entity(&target, 2)
                                                    {
                                                        answer_text = hbllm_hcir_cognition::ReasoningEngine::format_explanation(&exp);
                                                        resolved_referents.insert(exp.entity);
                                                        if resolved_from_ctx {
                                                            context_resolved = true;
                                                        }
                                                    } else {
                                                        answer_text = format!(
                                                            "I do not have sufficient grounded evidence about {target}."
                                                        );
                                                    }
                                                }
                                            }
                                            realized_reply = true;
                                        }
                                        "memory.forget" => {
                                            if let Err(e) = require_permission(
                                                grant,
                                                crate::auth::OperationPermission::GraphWrite,
                                            ) {
                                                return HttpReply::json(
                                                    403,
                                                    "Forbidden",
                                                    &serde_json::json!({"error": e}),
                                                );
                                            }
                                            let target_opt = mi
                                                .bindings
                                                .get("target")
                                                .cloned()
                                                .or_else(|| prev_referent.clone());
                                            if let Some(target) = target_opt {
                                                let mut retracted = Vec::new();
                                                if let Ok(mut mut_port) = open_port(state, grant) {
                                                    let verifier = mut_port.auth_verifier();
                                                    let grant_c = grant.clone();
                                                    let target_c = target.clone();
                                                    let tx_res = mut_port
                                                        .runtime_mut()
                                                        .transact_graph_and_extension_with_rev(
                                                            crate::state_persist::WORKSPACE_STATE_EXT_KEY,
                                                            |rev, graph, _prev| {
                                                                verifier(
                                                                    &grant_c,
                                                                    crate::auth::OperationPermission::GraphWrite,
                                                                )?;
                                                                let (next_g, ids) = hbllm_hcir_cognition::retract_claims_for_subject_in_graph(
                                                                    graph,
                                                                    &target_c,
                                                                    "user_forget",
                                                                    rev,
                                                                )
                                                                .map_err(hbllm_hcir_kernel::KernelError::Codec)?;
                                                                *graph = next_g;
                                                                Ok((None, ids))
                                                            },
                                                        );
                                                    match tx_res {
                                                        Ok(ids) => retracted = ids,
                                                        Err(e) => {
                                                            return HttpReply::json(
                                                                500,
                                                                "Internal Server Error",
                                                                &serde_json::json!({"error": format!("forget_failed: {e:?}")}),
                                                            );
                                                        }
                                                    }
                                                }
                                                let n = retracted.len();
                                                answer_text = format!(
                                                    "Acknowledged. Forgotten {n} memories for {target}."
                                                );
                                                draft_status = Some("memory_forgotten");
                                            } else {
                                                answer_text =
                                                    "I do not know which memory to forget."
                                                        .to_string();
                                            }
                                            realized_reply = true;
                                        }
                                        "memory.store" | "memory.assert" => {
                                            if let Err(e) = require_permission(
                                                grant,
                                                crate::auth::OperationPermission::GraphWrite,
                                            ) {
                                                return HttpReply::json(
                                                    403,
                                                    "Forbidden",
                                                    &serde_json::json!({"error": e}),
                                                );
                                            }
                                            let subj = mi
                                                .bindings
                                                .get("subject")
                                                .cloned()
                                                .unwrap_or_default();
                                            let obj = mi
                                                .bindings
                                                .get("object")
                                                .cloned()
                                                .unwrap_or_default();
                                            let pred = mi
                                                .bindings
                                                .get("predicate")
                                                .cloned()
                                                .unwrap_or_else(|| "is".to_string());
                                            let negated = mi
                                                .bindings
                                                .get("negated")
                                                .is_some_and(|v| v == "true")
                                                || mi.intent == "assert_negated"
                                                || mi.intent == "store_negated";
                                            if !subj.is_empty() && !obj.is_empty() {
                                                let cid = format!(
                                                    "chat:{}:{}:{}:{}",
                                                    subj,
                                                    pred,
                                                    obj,
                                                    if negated { "neg" } else { "pos" }
                                                );
                                                let claim = hbllm_hcir_cognition::ClaimEntry {
                                                    claim_id: cid,
                                                    subject: subj.clone(),
                                                    predicate: pred.clone(),
                                                    object: obj.clone(),
                                                    negated,
                                                    epistemic_confidence: 0.9,
                                                    source_id: format!("chat:{session_id}"),
                                                };
                                                let mut contra_count = 0usize;
                                                if let Ok(mut mut_port) = open_port(state, grant) {
                                                    if let Err(e) = mut_port.add_claim(claim) {
                                                        return HttpReply::json(
                                                            500,
                                                            "Internal Server Error",
                                                            &serde_json::json!({"error": format!("store_claim_failed: {e}")}),
                                                        );
                                                    }
                                                    if let Ok(re_after) = hydrate_reasoning_engine(
                                                        &mut_port.read_view(),
                                                    ) {
                                                        let s_lo = subj.to_lowercase();
                                                        let p_lo = pred.to_lowercase();
                                                        let o_lo = obj.to_lowercase();
                                                        contra_count = re_after
                                                            .detect_contradictions()
                                                            .into_iter()
                                                            .filter(|pair| {
                                                                re_after
                                                                    .claims()
                                                                    .get(&pair.positive_claim_id)
                                                                    .is_some_and(|c| {
                                                                        c.subject.to_lowercase()
                                                                            == s_lo
                                                                            && c.predicate
                                                                                .to_lowercase()
                                                                                == p_lo
                                                                            && c.object
                                                                                .to_lowercase()
                                                                                == o_lo
                                                                    })
                                                            })
                                                            .count();
                                                    }
                                                }
                                                resolved_referents.insert(subj.clone());
                                                let rel_str = if negated {
                                                    format!("not {pred}")
                                                } else {
                                                    pred
                                                };
                                                answer_text = if contra_count > 0 {
                                                    format!(
                                                        "Understood. Remembered {subj} {rel_str} {obj} [contradiction_detected: {contra_count}]."
                                                    )
                                                } else {
                                                    format!(
                                                        "Understood. Remembered {subj} {rel_str} {obj}."
                                                    )
                                                };
                                                draft_status = Some("memory_stored");
                                            }
                                            realized_reply = true;
                                        }
                                        _ => {}
                                    }
                                } else if let Some(frame_key) = cap.strip_prefix("dialogue.") {
                                    if cap == "dialogue.greet" && raw_words.len() > 4 {
                                        // Do not let a clause-level "hey"/"hi" swallow a long question.
                                    } else {
                                        match pack_render(frame_key, &[]) {
                                            Ok(Some(rendered)) => {
                                                answer_text = rendered;
                                                realized_reply = true;
                                            }
                                            Ok(None) => {}
                                            Err(e) => return pack_err(e),
                                        }
                                    }
                                }
                            } else if matched_count == 0 && !structural_slots.is_empty() {
                                if let Some(mut draft) = pending_action.take() {
                                    for (k, v) in structural_slots {
                                        draft.slots.insert(k, v);
                                    }
                                    let missing =
                                        crate::learning_api::missing_required_slots(&draft);
                                    if missing.is_empty() {
                                        draft.awaiting_confirmation = true;
                                        draft.status = "awaiting_confirmation".to_string();
                                        draft_status = Some("awaiting_confirmation");
                                    } else {
                                        draft.status = "collecting_slots".to_string();
                                        draft_status = Some("collecting_slots");
                                    }
                                    answer_text = match render_action_msg(&draft) {
                                        Ok(m) => m,
                                        Err(e) => return pack_err(e),
                                    };
                                    pending_action = Some(draft);
                                    pending_delta = 1;
                                    realized_reply = true;
                                }
                            }
                            // If neither KB claims nor a declarative dialogue/action frame realized a reply
                            // (including unmatched intents or MASSIVE intents without a response frame),
                            // consult learned ExperienceMemory before falling back to `clarify_missing`.
                            if !realized_reply && !query_tokens.is_empty() {
                                let exp_mem = graph_exp_fallback
                                    .as_ref()
                                    .unwrap_or(&prior_ops.experience_memory);
                                let lookup = exp_mem.retrieve_best_response_checked(
                                    &req.text_query,
                                    0.35,
                                    Some(&active_lang),
                                );
                                if let Some(exp_hit) = lookup.best {
                                    answer_text = exp_hit.response;
                                    matched_source = Some("experience_memory");
                                } else {
                                    match pack_render("clarify_missing", &[]) {
                                        Ok(Some(rendered)) => {
                                            answer_text = rendered;
                                        }
                                        Ok(None) => {}
                                        Err(e) => return pack_err(e),
                                    }
                                }
                            }
                        }

                        // Update DialogueState before persisting atomically.
                        dialogue.active_language = Some(active_lang.clone());
                        dialogue.turns.push(req.text_query.clone());
                        if dialogue.turns.len() > 32 {
                            let drop_n = dialogue.turns.len() - 32;
                            dialogue.turns.drain(0..drop_n);
                        }
                        if dialogue.unresolved_ambiguities.len() > 32 {
                            let drop_n = dialogue.unresolved_ambiguities.len() - 32;
                            dialogue.unresolved_ambiguities.drain(0..drop_n);
                        }
                        let mut session_turns = 0usize;
                        let mut history_persisted = false;
                        let mut dialogue_state_persisted = false;
                        let can_persist_history =
                            require_permission(grant, crate::auth::OperationPermission::GraphWrite)
                                .is_ok();
                        let resolved_referent_opt: Option<String> = if resolved_referents.len() == 1
                        {
                            resolved_referents.iter().next().cloned()
                        } else {
                            None
                        };
                        if let Some(ref rref) = resolved_referent_opt {
                            dialogue.bind_referent("last_symbol", rref);
                            let _ = dialogue.set_topic(rref);
                        }
                        if can_persist_history {
                            if let Ok(mut port) = open_port(state, grant) {
                                let idem = req.idempotency_key.clone();
                                let user_txt = req.text_query.clone();
                                let asst_txt = answer_text.clone();
                                let plan_c = response_plan_json.clone();
                                let rev_after = receipt.turn.revision_after;
                                let sid = session_id.to_string();
                                let rref = resolved_referent_opt.clone();
                                let active_lang_c = active_lang.clone();
                                let turn_q = req.text_query.clone();
                                let pending_c = pending_action.clone();
                                let rref_tx = rref.clone();
                                match port.mutate_operational(|ops| {
                                    let hist = ops.session_history.entry(sid.clone()).or_default();
                                    let is_new_turn = !hist.iter().any(|e| {
                                        e.get("idempotency_key").and_then(|v| v.as_str())
                                            == Some(idem.as_str())
                                    });
                                    if is_new_turn {
                                        hist.push(serde_json::json!({
                                            "idempotency_key": idem,
                                            "user": user_txt,
                                            "assistant": asst_txt,
                                            "response_plan": plan_c,
                                            "revision_after": rev_after,
                                            "context_resolved": context_resolved,
                                            "resolved_referent": rref,
                                            "uncertain_reference": uncertain_reference,
                                            "topic_changed": topic_changed,
                                            "correction_applied": correction_applied,
                                        }));
                                        if hist.len() > 32 {
                                            let drop_n = hist.len() - 32;
                                            hist.drain(0..drop_n);
                                        }
                                    }
                                    let hist_len = hist.len();
                                    // Merge turn deltas into the latest live DialogueState (prevents lost updates).
                                    let live_dlg = ops
                                        .dialogue_states
                                        .entry(sid.clone())
                                        .or_insert_with(DialogueState::new);
                                    live_dlg.active_language = Some(active_lang_c);
                                    if is_new_turn {
                                        live_dlg.turns.push(turn_q);
                                        if live_dlg.turns.len() > 32 {
                                            let drop_n = live_dlg.turns.len() - 32;
                                            live_dlg.turns.drain(0..drop_n);
                                        }
                                    }
                                    for amb in new_ambiguities {
                                        if !live_dlg.unresolved_ambiguities.contains(&amb) {
                                            live_dlg.unresolved_ambiguities.push(amb);
                                        }
                                    }
                                    if live_dlg.unresolved_ambiguities.len() > 32 {
                                        let drop_n = live_dlg.unresolved_ambiguities.len() - 32;
                                        live_dlg.unresolved_ambiguities.drain(0..drop_n);
                                    }
                                    if let Some((cid, val)) = new_correction {
                                        live_dlg.record_correction(&cid, &val);
                                    }
                                    if let Some(cid) = new_negation {
                                        live_dlg.record_negation(&cid);
                                    }
                                    if !matched_role_claims_out.is_empty() {
                                        live_dlg.detect_conflicts(&matched_role_claims_out);
                                    }
                                    if let Some(ref rr) = rref_tx {
                                        live_dlg.bind_referent("last_symbol", rr);
                                        let _ = live_dlg.set_topic(rr);
                                        live_dlg.discourse.observe_turn(&[rr.as_str()]);
                                    }
                                    // True LRU eviction order for bounded 64-session cache.
                                    ops.dialogue_session_order.retain(|k| k != &sid);
                                    ops.dialogue_session_order.push(sid.clone());
                                    while ops.dialogue_states.len() > 64 {
                                        let evict_key = ops
                                            .dialogue_session_order
                                            .iter()
                                            .position(|k| k != &sid)
                                            .map(|idx| ops.dialogue_session_order.remove(idx))
                                            .or_else(|| {
                                                ops.dialogue_states
                                                    .keys()
                                                    .find(|k| *k != &sid)
                                                    .cloned()
                                            });
                                        let Some(ek) = evict_key else {
                                            break;
                                        };
                                        ops.dialogue_states.remove(&ek);
                                        ops.pending_actions.remove(&ek);
                                        ops.session_history.remove(&ek);
                                    }
                                    match pending_delta {
                                        1 => {
                                            if let Some(p) = pending_c {
                                                ops.pending_actions.insert(sid, p);
                                            }
                                        }
                                        2 => {
                                            ops.pending_actions.remove(&sid);
                                        }
                                        _ => {}
                                    }
                                    Ok(hist_len)
                                }) {
                                    Ok(n) => {
                                        session_turns = n;
                                        history_persisted = true;
                                        dialogue_state_persisted = true;
                                    }
                                    Err(e) => {
                                        return HttpReply::json(
                                            500,
                                            "Internal Server Error",
                                            &serde_json::json!({
                                                "error": format!("session history persist failed: {e}"),
                                                "history_persisted": false,
                                            }),
                                        );
                                    }
                                }
                            }
                        }
                        HttpReply::json(
                            200,
                            "OK",
                            &serde_json::json!({
                                "id": format!("chatcmpl-{}", &receipt.turn.receipt_digest[..12.min(receipt.turn.receipt_digest.len())]),
                                "object": "chat.completion",
                                "model": "hbllm-hcir-pure-rust",
                                "session_id": session_id,
                                "session_turns": session_turns,
                                "history_persisted": history_persisted,
                                "dialogue_state_persisted": dialogue_state_persisted,
                                "language_tag": active_lang,
                                "matched_intent": matched_intent,
                                "matched_source": matched_source,
                                "language_pack_expanded_terms": expanded_terms,
                                "pending_action": pending_action,
                                "draft_status": draft_status,
                                "context_resolved_from_session": context_resolved,
                                "resolved_referent": resolved_referent_opt,
                                "uncertain_reference": uncertain_reference,
                                "topic_changed": topic_changed,
                                "correction_applied": correction_applied,
                                "idempotency_key": req.idempotency_key,
                                "choices": [{
                                    "index": 0,
                                    "message": {"role": "assistant", "content": answer_text},
                                    "finish_reason": "stop"
                                }],
                                "response_plan": response_plan_json,
                                "hcir_receipt": receipt,
                                "durable": true,
                            }),
                        )
                    } else {
                        HttpReply::json(
                            200,
                            "OK",
                            &serde_json::json!({
                                "receipt": receipt,
                                "durable": true,
                                "canonical": "/v1/turn",
                            }),
                        )
                    }
                }
                Err(e) => HttpReply::json(409, "Conflict", &serde_json::json!({"error": e})),
            }
        }
        ("POST", "/v1/turn/stream") => {
            let req = extract_chat_request(&payload, "stream");
            match state.process_dialogue(grant, &req) {
                Ok(receipt) => {
                    if let Err(e) = state.verify_grant_live(grant, now_ms) {
                        return HttpReply::json(
                            401,
                            "Unauthorized",
                            &serde_json::json!({"error": format!("grant revoked before stream delivery: {e:?}")}),
                        );
                    }
                    // Note: catalog alias dispatcher returns a complete HttpReply buffer;
                    // true incremental wire-level SSE delivery lives on NodeServer POST /v1/turn/stream.
                    let ev = format!(
                        "id: 1\nevent: started\ndata: {}\n\nid: 2\nevent: partial\ndata: {}\n\nid: 3\nevent: receipt\ndata: {}\n\nid: 4\nevent: done\ndata: {{\"complete\":true,\"streaming_mode\":\"buffered_alias\"}}\n\n",
                        serde_json::json!({"idempotency_key": req.idempotency_key, "streaming_mode": "buffered_alias"}),
                        serde_json::json!({"status": "processed", "revision_after": receipt.turn.revision_after}),
                        serde_json::to_string(&receipt).unwrap_or_default(),
                    );
                    HttpReply::text(200, "OK", "text/event-stream", ev)
                }
                Err(e) => HttpReply::json(409, "Conflict", &serde_json::json!({"error": e})),
            }
        }

        // ── Admin Revoke Alias (`/studio/rbac/revoke` -> `/v1/admin/revoke`) ─
        ("POST", "/v1/admin/revoke") => {
            if !grant.is_admin() {
                return HttpReply::json(
                    403,
                    "Forbidden",
                    &serde_json::json!({"error": "admin role required"}),
                );
            }
            let target = crate::auth::SessionKey {
                tenant_id: extract_str(&payload, &["tenant_id"])
                    .unwrap_or(&key.tenant_id)
                    .to_string(),
                workspace_id: extract_str(&payload, &["workspace_id"])
                    .unwrap_or(&key.workspace_id)
                    .to_string(),
                principal_id: extract_str(&payload, &["principal_id"])
                    .unwrap_or("")
                    .to_string(),
            };
            if let Err(e) = state.revoke_principal_now(target.clone()) {
                return HttpReply::json(
                    500,
                    "Internal Server Error",
                    &serde_json::json!({"error": e}),
                );
            }
            HttpReply::json(
                200,
                "OK",
                &serde_json::json!({"revoked": true, "key": target}),
            )
        }

        // ── Large-I/O, Collections, Memory Search/Forget (`ADR 008`) ────────
        ("POST", "/v1/large-io/ingest") => {
            let doc_id = extract_str(&payload, &["doc_id", "id"]).unwrap_or("");
            if doc_id.is_empty() {
                return HttpReply::json(
                    400,
                    "Bad Request",
                    &serde_json::json!({"error": "doc_id required"}),
                );
            }
            let spans: Vec<String> = payload
                .get("spans")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|x| x.as_str().map(str::to_string))
                        .collect()
                })
                .or_else(|| {
                    extract_str(&payload, &["text", "content"]).map(|t| vec![t.to_string()])
                })
                .unwrap_or_default();
            let claims_list: Vec<String> = payload
                .get("claims")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|x| x.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default();
            let expected = payload.get("expected_generation").and_then(|v| v.as_u64());
            let port = match open_port(state, grant) {
                Ok(p) => p,
                Err(e) => {
                    return HttpReply::json(
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            let mut docs_guard = state.docs.lock().unwrap_or_else(|e| e.into_inner());
            let mut scoped = docs_guard.scoped(port.workspace());
            match scoped.publish(doc_id, expected, spans, claims_list, None) {
                Ok(gen) => HttpReply::json(
                    200,
                    "OK",
                    &serde_json::json!({"doc_id": doc_id, "generation": gen, "tenant_id": key.tenant_id}),
                ),
                Err(e) => HttpReply::json(409, "Conflict", &serde_json::json!({"error": e})),
            }
        }
        ("POST", "/v1/large-io/query") => {
            let query_text = extract_str(&payload, &["query", "q", "text"]).unwrap_or("");
            let top_k = payload
                .get("top_k")
                .and_then(|v| v.as_u64())
                .unwrap_or(5)
                .min(100) as usize;
            let doc_ids: Option<Vec<String>> =
                payload.get("doc_ids").and_then(|v| v.as_array()).map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_str().map(str::to_string))
                        .collect()
                });
            let port = match open_port(state, grant) {
                Ok(p) => p,
                Err(e) => {
                    return HttpReply::json(
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            let view = port.read_view();
            let docs_guard = state.docs.lock().unwrap_or_else(|e| e.into_inner());
            let hits = docs_guard
                .read_scoped(&view)
                .query_spans(query_text, top_k, doc_ids);
            HttpReply::json(
                200,
                "OK",
                &serde_json::json!({"hits": hits, "count": hits.len(), "query": query_text}),
            )
        }
        ("POST", "/v1/large-io/compile") => {
            if let Some(src) = extract_str(&payload, &["hcir", "source"]) {
                match decode_hcir_document(src, ParseLimits::default(), &[]) {
                    Ok(doc) => {
                        let canonical = encode_hcir_document(&doc, false).unwrap_or_default();
                        let digest = document_semantic_digest(&doc).unwrap_or_default();
                        return HttpReply::json(
                            200,
                            "OK",
                            &serde_json::json!({"compiled": true, "canonical": canonical, "semantic_digest": digest}),
                        );
                    }
                    Err(e) => {
                        return HttpReply::json(
                            400,
                            "Bad Request",
                            &serde_json::json!({"error": e.to_string()}),
                        );
                    }
                }
            }
            let id = extract_str(&payload, &["id"]).unwrap_or("compiled_doc");
            let label = extract_str(&payload, &["label", "text"]).unwrap_or("");
            let doc = HcirDocument::new(HcirBody::Node(HcirNodeRecord {
                id: id.to_string(),
                kind: HcirNodeKind::Concept,
                label: label.to_string(),
                tags: Vec::new(),
                confidence: None,
                properties: BTreeMap::new(),
                extra_fields: BTreeMap::new(),
            }));
            let canonical = encode_hcir_document(&doc, false).unwrap_or_default();
            let digest = document_semantic_digest(&doc).unwrap_or_default();
            HttpReply::json(
                200,
                "OK",
                &serde_json::json!({"compiled": true, "canonical": canonical, "semantic_digest": digest}),
            )
        }
        ("POST", "/v1/large-io/discover-math") => {
            let out = state.execute_capability(
                grant,
                "math.discover",
                BranchMode::Live,
                CognitiveMode::Propose,
                &payload,
            );
            let code = if out.status == CognitiveStatus::Denied {
                403
            } else {
                200
            };
            HttpReply::json(code, "OK", &serde_json::to_value(out).unwrap_or_default())
        }
        ("POST", "/v1/math/eval") => {
            let cap = extract_str(&payload, &["capability"]).unwrap_or("math.eval");
            if !cap.starts_with("math.") {
                return HttpReply::json(
                    400,
                    "Bad Request",
                    &serde_json::json!({"error": "only math.* capabilities allowed on /v1/math/eval"}),
                );
            }
            let out = state.execute_capability(
                grant,
                cap,
                BranchMode::Live,
                CognitiveMode::ReadOnly,
                &payload,
            );
            let code = if matches!(
                out.status,
                CognitiveStatus::Ok | CognitiveStatus::ProposalOnly
            ) {
                200
            } else if out.status == CognitiveStatus::Denied {
                403
            } else {
                400
            };
            HttpReply::json(code, "OK", &serde_json::to_value(out).unwrap_or_default())
        }
        ("POST", "/v1/documents/forget") => {
            let doc_id = extract_str(&payload, &["doc_id", "id"]).unwrap_or("");
            let port = match open_port(state, grant) {
                Ok(p) => p,
                Err(e) => {
                    return HttpReply::json(
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            let mut docs_guard = state.docs.lock().unwrap_or_else(|e| e.into_inner());
            let mut scoped = docs_guard.scoped(port.workspace());
            match scoped.forget(doc_id) {
                Ok(removed) => HttpReply::json(
                    200,
                    "OK",
                    &serde_json::json!({"doc_id": doc_id, "forgotten": true, "removed": removed}),
                ),
                Err(e) => HttpReply::json(403, "Forbidden", &serde_json::json!({"error": e})),
            }
        }
        ("POST", "/collections") => {
            let cid = extract_str(&payload, &["collection_id", "id", "name"]).unwrap_or("default");
            let mut port = match open_port(state, grant) {
                Ok(p) => p,
                Err(e) => {
                    return HttpReply::json(
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            if let Err(e) = port.mutate_operational(|ops| {
                ops.collections.entry(cid.to_string()).or_default();
                Ok(())
            }) {
                return HttpReply::json(
                    500,
                    "Internal Server Error",
                    &serde_json::json!({"error": e}),
                );
            }
            HttpReply::json(
                200,
                "OK",
                &serde_json::json!({"collection_id": cid, "tenant_id": key.tenant_id, "created": true}),
            )
        }
        ("GET", "/collections") => {
            let port = match open_port(state, grant) {
                Ok(p) => p,
                Err(e) => {
                    return HttpReply::json(
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            let ops = match port.read_operational() {
                Ok(o) => o,
                Err(e) => {
                    return HttpReply::json(
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            let ids: Vec<String> = ops.collections.keys().cloned().collect();
            HttpReply::json(
                200,
                "OK",
                &serde_json::json!({"collections": ids, "count": ids.len()}),
            )
        }
        ("POST", "/collections/{collection_id}/documents") => {
            let cid = path_params
                .get("collection_id")
                .map(String::as_str)
                .unwrap_or("default");
            crate::collection_handlers::handle_collection_document_upload(
                state,
                grant,
                cid,
                content_type_header,
                body,
                if is_multipart { None } else { Some(&payload) },
            )
        }
        ("GET", "/collections/{collection_id}/documents") => {
            let cid = path_params
                .get("collection_id")
                .map(String::as_str)
                .unwrap_or("default");
            let port = match open_port(state, grant) {
                Ok(p) => p,
                Err(e) => {
                    return HttpReply::json(
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            let ops = match port.read_operational() {
                Ok(o) => o,
                Err(e) => {
                    return HttpReply::json(
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            let members = crate::collection_handlers::resolved_collection_members(&ops, cid);
            let view = port.read_view();
            let docs_guard = state.docs.lock().unwrap_or_else(|e| e.into_inner());
            let reader = docs_guard.read_scoped(&view);
            let mut doc_ids = Vec::new();
            let mut memberships = Vec::new();
            for (d, pinned_gen, expected_dig) in members {
                if reader.is_forgotten(&d) {
                    continue;
                }
                let verified_gen = match (pinned_gen, expected_dig) {
                    (Some(g), Some(dig)) => reader
                        .read_pinned(&d, g)
                        .filter(|p| p.generation == g && p.digest == dig)
                        .map(|p| p.generation),
                    _ => reader.pin_active(&d).map(|p| p.generation),
                };
                if let Some(g) = verified_gen {
                    doc_ids.push(d.clone());
                    memberships.push(serde_json::json!({"doc_id": d, "generation": g}));
                }
            }
            drop(docs_guard);
            HttpReply::json(
                200,
                "OK",
                &serde_json::json!({
                    "collection_id": cid,
                    "documents": doc_ids,
                    "memberships": memberships,
                    "count": doc_ids.len(),
                }),
            )
        }
        ("POST", "/collections/{collection_id}/query") => {
            let cid = path_params
                .get("collection_id")
                .map(String::as_str)
                .unwrap_or("default");
            let port = match open_port(state, grant) {
                Ok(p) => p,
                Err(e) => {
                    return HttpReply::json(
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            let ops = match port.read_operational() {
                Ok(o) => o,
                Err(e) => {
                    return HttpReply::json(
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            let members = crate::collection_handlers::resolved_collection_members(&ops, cid);
            let q = extract_str(&payload, &["query", "q", "text"]).unwrap_or("");
            let top_k = payload
                .get("top_k")
                .and_then(|v| v.as_u64())
                .unwrap_or(5)
                .min(100) as usize;
            let hits = if members.is_empty() || q.trim().is_empty() || top_k == 0 {
                Vec::new()
            } else {
                let view = port.read_view();
                let docs_guard = state.docs.lock().unwrap_or_else(|e| e.into_inner());
                let reader = docs_guard.read_scoped(&view);
                let mut indexed_docs = Vec::new();
                let mut pinned_fallback = Vec::new();
                let mut expected_gens: BTreeMap<String, (u64, String)> = BTreeMap::new();
                for (d, pinned_gen, expected_dig) in members {
                    if reader.is_forgotten(&d) {
                        continue;
                    }
                    match (pinned_gen, expected_dig) {
                        (Some(g), Some(dig)) => {
                            let Some(pinned) = reader
                                .read_pinned(&d, g)
                                .filter(|p| p.generation == g && p.digest == dig)
                            else {
                                continue;
                            };
                            expected_gens.insert(d.clone(), (g, dig));
                            if reader.active_generation(&d) == Some(g) {
                                indexed_docs.push(d);
                            } else {
                                pinned_fallback.push(pinned);
                            }
                        }
                        _ => indexed_docs.push(d),
                    }
                }
                let mut collected = if indexed_docs.is_empty() {
                    Vec::new()
                } else {
                    reader
                        .query_spans(q, top_k, Some(indexed_docs))
                        .into_iter()
                        .filter(|h| {
                            expected_gens
                                .get(&h.doc_id)
                                .is_none_or(|(eg, _)| h.generation == *eg)
                        })
                        .collect::<Vec<_>>()
                };
                // Exact pinned-generation fallback when a direct publish advanced active_gen
                // beyond a collection's pinned generation (never leaks newer gen!).
                let q_tokens: std::collections::BTreeSet<String> = q
                    .to_lowercase()
                    .split(|c: char| !c.is_alphanumeric())
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .collect();
                for pinned in pinned_fallback {
                    for (ord, span) in pinned.spans.iter().enumerate() {
                        let sl = span.to_lowercase();
                        let matched = q_tokens.iter().filter(|t| sl.contains(t.as_str())).count();
                        if matched > 0 {
                            let score = matched as f64 / q_tokens.len().max(1) as f64;
                            collected.push(crate::large_io::SpanSearchHit {
                                doc_id: pinned.doc_id.clone(),
                                span_id: format!(
                                    "{}#g{}#s{}",
                                    pinned.doc_id, pinned.generation, ord
                                ),
                                ordinal: ord,
                                score,
                                text: span.clone(),
                                generation: pinned.generation,
                            });
                        }
                    }
                }
                collected.sort_by(|a, b| {
                    b.score
                        .partial_cmp(&a.score)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.doc_id.cmp(&b.doc_id))
                        .then_with(|| a.ordinal.cmp(&b.ordinal))
                });
                collected.truncate(top_k);
                collected
            };
            HttpReply::json(
                200,
                "OK",
                &serde_json::json!({"collection_id": cid, "hits": hits, "count": hits.len()}),
            )
        }
        ("GET", "/collections/{collection_id}/conflicts") => {
            let cid = path_params
                .get("collection_id")
                .map(String::as_str)
                .unwrap_or("default");
            crate::collection_handlers::handle_collection_conflicts(state, grant, cid, &qparams)
        }
        ("POST", "/conflicts/{conflict_id}/escalate") => {
            let cid = path_params.get("conflict_id").cloned().unwrap_or_default();
            let rec = InterventionRecord {
                intervention_id: format!("esc:{cid}"),
                tenant_id: key.tenant_id.clone(),
                workspace_id: key.workspace_id.clone(),
                principal_id: key.principal_id.clone(),
                reason: extract_str(&payload, &["reason"])
                    .unwrap_or("conflict_escalation")
                    .to_string(),
                resolved: false,
                resolution: None,
            };
            let mut port = match open_port(state, grant) {
                Ok(p) => p,
                Err(e) => {
                    return HttpReply::json(
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            let rec_clone = rec.clone();
            if let Err(e) = port.mutate_operational(|ops| {
                ops.interventions
                    .insert(rec_clone.intervention_id.clone(), rec_clone);
                Ok(())
            }) {
                return HttpReply::json(
                    500,
                    "Internal Server Error",
                    &serde_json::json!({"error": e}),
                );
            }
            HttpReply::json(200, "OK", &serde_json::to_value(rec).unwrap_or_default())
        }
        ("GET", "/executions/{execution_id}") => {
            let eid = path_params
                .get("execution_id")
                .or_else(|| path_params.get("trace_id"))
                .map(String::as_str)
                .unwrap_or("");
            let rec = if eid.is_empty() {
                None
            } else {
                state.device_owner.record(eid)
            };
            HttpReply::json(
                200,
                "OK",
                &serde_json::json!({"execution_id": eid, "found": rec.is_some(), "record": rec}),
            )
        }

        // ── Kernel Agents (real NativeCapabilityRegistry calls) ─────────────
        ("GET", "/v1/kernel/agents") => {
            let out = state.execute_capability(
                grant,
                "agents.list",
                BranchMode::Live,
                CognitiveMode::ReadOnly,
                &payload,
            );
            let code = if out.status == CognitiveStatus::Denied {
                403
            } else {
                200
            };
            HttpReply::json(code, "OK", &serde_json::to_value(out).unwrap_or_default())
        }
        ("POST", "/v1/kernel/agents/register") => {
            let out = state.execute_capability(
                grant,
                "agents.register",
                BranchMode::Live,
                CognitiveMode::Execute,
                &payload,
            );
            let code = if out.status == CognitiveStatus::Denied {
                403
            } else {
                200
            };
            HttpReply::json(code, "OK", &serde_json::to_value(out).unwrap_or_default())
        }
        ("POST", "/v1/kernel/agents/delegate") => {
            let mut args = payload.clone();
            if let (Some(aid), Some(obj)) = (path_params.get("agent_id"), args.as_object_mut()) {
                obj.entry("agent_id".to_string())
                    .or_insert_with(|| serde_json::json!(aid));
            }
            let out = state.execute_capability(
                grant,
                "agents.delegate",
                BranchMode::Live,
                CognitiveMode::Execute,
                &args,
            );
            let code = if out.status == CognitiveStatus::Denied {
                403
            } else {
                200
            };
            HttpReply::json(code, "OK", &serde_json::to_value(out).unwrap_or_default())
        }
        ("DELETE", "/v1/kernel/agents/{agent_id}") => {
            let aid = path_params.get("agent_id").cloned().unwrap_or_default();
            let out = state.execute_capability(
                grant,
                "agents.remove",
                BranchMode::Live,
                CognitiveMode::Execute,
                &serde_json::json!({"agent_id": aid}),
            );
            let code = if out.status == CognitiveStatus::Denied {
                403
            } else {
                200
            };
            HttpReply::json(code, "OK", &serde_json::to_value(out).unwrap_or_default())
        }

        // ── Audio / Speech Perception (`hbllm_perception_rs`) ───────────────
        ("GET", "/v1/audio/voices") => HttpReply::json(
            200,
            "OK",
            &serde_json::json!({
                "voices": [{"id": "articulatory-default", "sample_rate": 16000, "engine": "pure-rust"}],
                "count": 1,
            }),
        ),
        ("POST", "/v1/audio/synthesize") => {
            let text = extract_str(&payload, &["text"]).unwrap_or("");
            if text.trim().is_empty() || text.len() > 4096 {
                return HttpReply::json(
                    400,
                    "Bad Request",
                    &serde_json::json!({"error": "text required (max 4096 bytes)"}),
                );
            }
            let sr_raw = payload
                .get("sample_rate")
                .and_then(|v| v.as_u64())
                .unwrap_or(16_000);
            if !(8_000..=96_000).contains(&sr_raw) {
                return HttpReply::json(
                    400,
                    "Bad Request",
                    &serde_json::json!({"error": "sample_rate must be within 8000..=96000"}),
                );
            }
            let sr = sr_raw as u32;
            match NativePerceptionCore.synthesize_text_wav(text, sr, 130.0, 0.06) {
                Ok(wav) => HttpReply::json(
                    200,
                    "OK",
                    &serde_json::json!({
                        "format": "wav",
                        "sample_rate": sr,
                        "bytes_len": wav.len(),
                        "audio_base64": base64_encode(&wav),
                    }),
                ),
                Err(e) => HttpReply::json(400, "Bad Request", &serde_json::json!({"error": e})),
            }
        }
        ("POST", "/v1/audio/transcribe") => {
            let Some(b64) = extract_str(&payload, &["audio_base64", "wav_base64"]) else {
                return HttpReply::json(
                    400,
                    "Bad Request",
                    &serde_json::json!({"error": "audio_base64 required"}),
                );
            };
            let wav = match base64_decode(b64) {
                Ok(bytes) => bytes,
                Err(e) => {
                    return HttpReply::json(400, "Bad Request", &serde_json::json!({"error": e}))
                }
            };
            match NativePerceptionCore.speech_frames_from_wav_robust(&wav, true) {
                Ok(frames) => {
                    let diag = serde_json::json!({
                        "frame_count": frames.len(),
                        "engine": "pure-rust-cochlear",
                    });
                    // R08/MM3: NEVER return frame_count pretending to be a transcript,
                    // and NEVER return an unrelated synonym as the spoken form!
                    let port = match open_port(state, grant) {
                        Ok(p) => p,
                        Err(e) => {
                            return HttpReply::json(
                                500,
                                "Internal Server Error",
                                &serde_json::json!({"error": e}),
                            );
                        }
                    };
                    let rv = port.read_view();
                    if let Ok(pred) = MultimodalCycleLearner::query_audio_only(
                        &rv,
                        "audio-transcribe",
                        &wav,
                        &MultimodalLearnerConfig::default(),
                    ) {
                        if !pred.abstained {
                            if let Some(spoken_form) = pred.matched_form {
                                return HttpReply::json(
                                    200,
                                    "OK",
                                    &serde_json::json!({
                                        "recognition_kind": "spoken_form",
                                        "text": spoken_form,
                                        "semantic_labels": pred.names,
                                        "concept_id": pred.concept_id,
                                        "confidence": pred.confidence,
                                        "source": "learned_acoustic_dtw",
                                        "diagnostics": diag,
                                    }),
                                );
                            }
                            return HttpReply::json(
                                200,
                                "OK",
                                &serde_json::json!({
                                    "recognition_kind": "environmental_sound",
                                    "concept_id": pred.concept_id,
                                    "semantic_labels": pred.names,
                                    "confidence": pred.confidence,
                                    "source": "learned_unnamed_audio_prototype",
                                    "diagnostics": diag,
                                }),
                            );
                        }
                    }
                    HttpReply::json(
                        503,
                        "Service Unavailable",
                        &serde_json::json!({
                            "error": "provider_unavailable",
                            "reason": "no external speech recognizer configured and no learned acoustic prototype matched",
                            "diagnostics": diag,
                        }),
                    )
                }
                Err(e) => HttpReply::json(400, "Bad Request", &serde_json::json!({"error": e})),
            }
        }

        // ── Devices (`G04` single-owner dispatch) & Synapse/WebRTC ──────────
        ("POST", "/v1/devices/{device_id}/action") => {
            let dev_id = path_params
                .get("device_id")
                .map(String::as_str)
                .unwrap_or("");
            if dev_id.is_empty() {
                return HttpReply::json(
                    400,
                    "Bad Request",
                    &serde_json::json!({"error": "device_id required"}),
                );
            }
            let port = match open_port(state, grant) {
                Ok(p) => p,
                Err(e) => {
                    return HttpReply::json(
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            let part_key = port.workspace().partition().canonical_id();
            let op_id = extract_str(&payload, &["operation_id"])
                .map(str::to_string)
                .unwrap_or_else(|| format!("devop:{dev_id}:{now_ms}"));
            let pjson = payload.to_string();
            let intent = EffectIntent {
                operation_id: op_id,
                actuator_id: dev_id.to_string(),
                partition_key: part_key,
                principal_id: key.principal_id.clone(),
                payload_digest: EffectIntent::compute_payload_digest(&pjson),
                payload_json: pjson,
                deadline_ms: now_ms + 30_000,
                simulated: payload
                    .get("simulated")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
            };
            let transport_opt = state
                .device_transport
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            let expected_post = extract_str(&payload, &["expected_postcondition_digest"]);
            let dispatch_res = if intent.simulated {
                state.device_owner.dispatch_with_postcondition(
                    &intent,
                    expected_post,
                    now_ms,
                    None,
                    &|_| TransportOutcome::LostAck,
                )
            } else if let Some(transport) = transport_opt {
                state.device_owner.dispatch_with_postcondition(
                    &intent,
                    expected_post,
                    now_ms,
                    None,
                    &|i| transport(i),
                )
            } else {
                return HttpReply::json(
                    503,
                    "Service Unavailable",
                    &serde_json::json!({
                        "error": "device_transport_unavailable",
                        "status": "unavailable_provider",
                        "actuator_id": dev_id,
                    }),
                );
            };
            match dispatch_res {
                Ok(rec) => {
                    HttpReply::json(200, "OK", &serde_json::to_value(rec).unwrap_or_default())
                }
                Err(e) => HttpReply::json(409, "Conflict", &serde_json::json!({"error": e})),
            }
        }
        ("POST", "/v1/synapse/webrtc/offer") => {
            let sid = extract_str(&payload, &["session_id"]).unwrap_or("default-rtc");
            let op = extract_str(&payload, &["op"]).unwrap_or("offer");
            // Injective tenant+workspace scoping prevents cross-tenant signaling collisions.
            let scoped_sid = format!(
                "{}:{}:{}:{}:{}",
                key.tenant_id.len(),
                key.tenant_id,
                key.workspace_id.len(),
                key.workspace_id,
                sid
            );
            let err_reply = |e: String| {
                if e.contains("limit reached") {
                    HttpReply::json(429, "Too Many Requests", &serde_json::json!({"error": e}))
                } else {
                    HttpReply::json(409, "Conflict", &serde_json::json!({"error": e}))
                }
            };
            let mut fed = state.federation.lock().unwrap_or_else(|e| e.into_inner());
            match op {
                "answer" => match fed.signaling_transition(
                    &scoped_sid,
                    crate::network::SignalingState::AnswerReceived,
                ) {
                    Ok(st) => HttpReply::json(
                        200,
                        "OK",
                        &serde_json::json!({"session_id": sid, "state": st, "transport_mode": "loopback_controlled"}),
                    ),
                    Err(e) => err_reply(e),
                },
                "connect" => match fed
                    .signaling_transition(&scoped_sid, crate::network::SignalingState::Connected)
                {
                    Ok(st) => HttpReply::json(
                        200,
                        "OK",
                        &serde_json::json!({"session_id": sid, "state": st, "transport_mode": "loopback_controlled"}),
                    ),
                    Err(e) => err_reply(e),
                },
                "close" => match fed
                    .signaling_transition(&scoped_sid, crate::network::SignalingState::Closed)
                {
                    Ok(st) => HttpReply::json(
                        200,
                        "OK",
                        &serde_json::json!({"session_id": sid, "state": st}),
                    ),
                    Err(e) => err_reply(e),
                },
                "loopback_transfer" => {
                    let offer = extract_str(&payload, &["offer_sdp", "sdp"]).unwrap_or("");
                    let answer = extract_str(&payload, &["answer_sdp"]).unwrap_or("");
                    let data = extract_str(&payload, &["payload"]).unwrap_or("");
                    match fed.negotiate_loopback(&scoped_sid, offer, answer, data.as_bytes()) {
                        Ok(mut res) => {
                            if let Some(obj) = res.as_object_mut() {
                                obj.insert("session_id".to_string(), serde_json::json!(sid));
                            }
                            HttpReply::json(200, "OK", &res)
                        }
                        Err(e) => {
                            if e.contains("limit reached") {
                                HttpReply::json(
                                    429,
                                    "Too Many Requests",
                                    &serde_json::json!({"error": e}),
                                )
                            } else {
                                HttpReply::json(
                                    400,
                                    "Bad Request",
                                    &serde_json::json!({"error": e}),
                                )
                            }
                        }
                    }
                }
                "external" => HttpReply::json(
                    501,
                    "Not Implemented",
                    &serde_json::json!({"error": "external ICE/TURN WebRTC provider unavailable", "status": "unavailable_provider"}),
                ),
                _ => match fed
                    .signaling_transition(&scoped_sid, crate::network::SignalingState::OfferSent)
                {
                    Ok(st) => HttpReply::json(
                        200,
                        "OK",
                        &serde_json::json!({"session_id": sid, "state": st, "transport_mode": "loopback_controlled"}),
                    ),
                    Err(e) => err_reply(e),
                },
            }
        }
        // ── W04 Presence Leases, Heartbeats, Selection & Single-Owner Handoff ─
        ("POST", "/v1/devices/presence/register") => {
            crate::presence_registry::handle_presence_register(state, grant, &payload, now_ms)
        }
        ("POST", "/v1/devices/presence/{device_id}/heartbeat") => {
            let dev_id = path_params
                .get("device_id")
                .map(String::as_str)
                .unwrap_or("");
            crate::presence_registry::handle_presence_heartbeat(
                state, grant, dev_id, &payload, now_ms,
            )
        }
        ("GET", "/v1/devices/presence/active") => {
            crate::presence_registry::handle_presence_active(state, grant, now_ms)
        }
        ("GET", "/v1/devices/presence/best") => {
            crate::presence_registry::handle_presence_best(state, grant, &qparams, now_ms)
        }
        ("POST", "/v1/devices/presence/handoff") => {
            crate::presence_registry::handle_presence_handoff(state, grant, &payload, now_ms)
        }
        ("DELETE", "/v1/devices/{device_id}") => {
            let dev_id = path_params
                .get("device_id")
                .map(String::as_str)
                .unwrap_or("");
            let mut port = match open_port(state, grant) {
                Ok(p) => p,
                Err(e) => {
                    return HttpReply::json(
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            let removed =
                match port.mutate_operational(|ops| Ok(ops.devices.remove(dev_id).is_some())) {
                    Ok(r) => r,
                    Err(e) => {
                        return HttpReply::json(
                            500,
                            "Internal Server Error",
                            &serde_json::json!({"error": e}),
                        )
                    }
                };
            // Never let a non-admin caller revoke a device belonging to another tenant.
            if !removed && !grant.is_admin() {
                return HttpReply::json(
                    404,
                    "Not Found",
                    &serde_json::json!({"error": "device not found in caller workspace"}),
                );
            }
            let gen = state.device_owner.revoke_device(dev_id);
            HttpReply::json(
                200,
                "OK",
                &serde_json::json!({"device_id": dev_id, "removed": removed, "revoked_gen": gen}),
            )
        }
        ("GET", p) if p.starts_with("/v1/devices") => {
            let port = match open_port(state, grant) {
                Ok(p) => p,
                Err(e) => {
                    return HttpReply::json(
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            let ops = match port.read_operational() {
                Ok(o) => o,
                Err(e) => {
                    return HttpReply::json(
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            if let Some(dev_id) = path_params.get("device_id") {
                let d = ops.devices.get(dev_id).cloned();
                HttpReply::json(
                    if d.is_some() { 200 } else { 404 },
                    "OK",
                    &serde_json::json!({"device_id": dev_id, "device": d}),
                )
            } else {
                let list: Vec<&serde_json::Value> = ops.devices.values().collect();
                HttpReply::json(
                    200,
                    "OK",
                    &serde_json::json!({"devices": list, "count": list.len()}),
                )
            }
        }
        ("POST", p) if p.starts_with("/v1/devices") => {
            let dev_id = path_params
                .get("device_id")
                .cloned()
                .or_else(|| extract_str(&payload, &["device_id"]).map(str::to_string))
                .unwrap_or_else(|| "default-device".to_string());
            match state.dispatch_device_event(grant, &dev_id, payload) {
                Ok(v) => HttpReply::json(200, "OK", &v),
                Err(e) => HttpReply::json(400, "Bad Request", &serde_json::json!({"error": e})),
            }
        }

        // ── Federation Mailbox ──────────────────────────────────────────────
        ("POST", "/v1/federation/mailbox") => match state.coordinate_agents(grant, payload) {
            Ok(depth) => HttpReply::json(
                200,
                "OK",
                &serde_json::json!({"queued": true, "depth": depth}),
            ),
            Err(e) => HttpReply::json(400, "Bad Request", &serde_json::json!({"error": e})),
        },

        // ── Language Detection (pure Unicode script profiling) ──────────────
        ("POST", "/v1/detect-language") => {
            let text = extract_str(&payload, &["text"]).unwrap_or("");
            let ir = lower_to_meaning_ir(text, None);
            HttpReply::json(
                200,
                "OK",
                &serde_json::json!({"language_tag": ir.language_tag, "token_count": ir.tokens.len()}),
            )
        }
        ("GET", "/v1/languages") => HttpReply::json(
            200,
            "OK",
            &serde_json::json!({"languages": ["en", "si", "ta", "und"], "script_blind_core": true}),
        ),

        // ── Interventions (`ADR 009`) ───────────────────────────────────────
        ("GET", "/interventions/delegations") => {
            let port = match open_port(state, grant) {
                Ok(p) => p,
                Err(e) => {
                    return HttpReply::json(
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            let ops = match port.read_operational() {
                Ok(o) => o,
                Err(e) => {
                    return HttpReply::json(
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            let delegations: Vec<_> = ops.agent_jobs.values().cloned().collect();
            HttpReply::json(
                200,
                "OK",
                &serde_json::json!({"delegations": delegations, "count": delegations.len()}),
            )
        }
        ("GET", "/interventions") | ("GET", "/interventions/stream") => {
            let port = match open_port(state, grant) {
                Ok(p) => p,
                Err(e) => {
                    return HttpReply::json(
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            let ops = match port.read_operational() {
                Ok(o) => o,
                Err(e) => {
                    return HttpReply::json(
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            let items: Vec<InterventionRecord> = ops.interventions.values().cloned().collect();
            if canonical_path == "/interventions/stream" {
                let mut stream_body = String::new();
                for (idx, item) in items.iter().enumerate() {
                    stream_body.push_str(&format!(
                        "id: {}\nevent: intervention\ndata: {}\n\n",
                        idx + 1,
                        serde_json::to_string(item).unwrap_or_default()
                    ));
                }
                stream_body.push_str(&format!(
                    "id: {}\nevent: done\ndata: {{\"count\":{}}}\n\n",
                    items.len() + 1,
                    items.len()
                ));
                HttpReply::text(200, "OK", "text/event-stream", stream_body)
            } else {
                HttpReply::json(
                    200,
                    "OK",
                    &serde_json::json!({"items": items, "count": items.len()}),
                )
            }
        }
        ("GET", "/interventions/{intervention_id}") => {
            let iid = path_params
                .get("intervention_id")
                .map(String::as_str)
                .unwrap_or("");
            let port = match open_port(state, grant) {
                Ok(p) => p,
                Err(e) => {
                    return HttpReply::json(
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            let ops = match port.read_operational() {
                Ok(o) => o,
                Err(e) => {
                    return HttpReply::json(
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            let item = ops.interventions.get(iid).cloned();
            HttpReply::json(
                if item.is_some() { 200 } else { 404 },
                "OK",
                &serde_json::json!({"intervention": item}),
            )
        }
        ("POST", "/interventions/{intervention_id}/resolve") => {
            let iid = path_params
                .get("intervention_id")
                .map(String::as_str)
                .unwrap_or("");
            let res_txt = extract_str(&payload, &["resolution", "decision"])
                .unwrap_or("approved")
                .to_string();
            let mut port = match open_port(state, grant) {
                Ok(p) => p,
                Err(e) => {
                    return HttpReply::json(
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            match port.mutate_operational(|ops| {
                let Some(rec) = ops.interventions.get_mut(iid) else {
                    return Ok(None);
                };
                rec.resolved = true;
                rec.resolution = Some(res_txt);
                Ok(Some(rec.clone()))
            }) {
                Ok(Some(rec)) => {
                    HttpReply::json(200, "OK", &serde_json::to_value(rec).unwrap_or_default())
                }
                Ok(None) => HttpReply::json(
                    404,
                    "Not Found",
                    &serde_json::json!({"error": "intervention not found"}),
                ),
                Err(e) => HttpReply::json(
                    500,
                    "Internal Server Error",
                    &serde_json::json!({"error": e}),
                ),
            }
        }
        ("DELETE", "/interventions/delegations/{grant_id}") => {
            if !grant.is_admin() {
                return HttpReply::json(
                    403,
                    "Forbidden",
                    &serde_json::json!({"error": "admin role required to revoke delegation grants"}),
                );
            }
            let gid = path_params.get("grant_id").cloned().unwrap_or_default();
            state
                .auth
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .revoke_token(&gid);
            if let Err(e) = state.persist_auth() {
                return HttpReply::json(
                    500,
                    "Internal Server Error",
                    &serde_json::json!({"error": e}),
                );
            }
            HttpReply::json(200, "OK", &serde_json::json!({"revoked_grant_id": gid}))
        }

        // ── Knowledge Graph, Sync, Feedback, Rules, Epistemics ──────────────
        ("POST", "/sync/semantic") | ("POST", "/sync/episodic") => {
            let mut port = match open_port(state, grant) {
                Ok(p) => p,
                Err(e) => {
                    return HttpReply::json(
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            let claim_ops = if let Some(claim) = payload.get("claim") {
                match serde_json::from_value::<ClaimEntry>(claim.clone()) {
                    Ok(entry) => match hbllm_hcir_cognition::claim_to_graph_ops(&entry) {
                        Ok(ops) => Some(ops),
                        Err(e) => {
                            return HttpReply::json(
                                400,
                                "Bad Request",
                                &serde_json::json!({"error": e}),
                            )
                        }
                    },
                    Err(e) => {
                        return HttpReply::json(
                            400,
                            "Bad Request",
                            &serde_json::json!({"error": format!("invalid claim: {e}")}),
                        )
                    }
                }
            } else {
                None
            };
            let res = port.runtime_mut().transact_graph_and_extension(
                WORKSPACE_STATE_EXT_KEY,
                |graph, _prev_ext| {
                    let mut nodes_added = 0usize;
                    let mut edges_added = 0usize;
                    if let Some(nodes) = payload.get("nodes").and_then(|v| v.as_array()) {
                        for n in nodes {
                            if let Some(id) = n.get("id").and_then(|v| v.as_str()) {
                                let mut props = HashMap::new();
                                if let Some(lbl) = n.get("label").and_then(|v| v.as_str()) {
                                    props.insert("label".to_string(), lbl.to_string());
                                }
                                *graph = graph.with_node_added(FastNode {
                                    id: id.to_string(),
                                    node_type: n
                                        .get("node_type")
                                        .and_then(|v| v.as_str())
                                        .unwrap_or("concept")
                                        .to_string(),
                                    lifecycle: "ACTIVE".to_string(),
                                    properties: props,
                                    created_at: 1.0,
                                });
                                nodes_added += 1;
                            }
                        }
                    }
                    if let Some(edges) = payload.get("edges").and_then(|v| v.as_array()) {
                        for (i, e) in edges.iter().enumerate() {
                            if let (Some(src), Some(tgt)) = (
                                e.get("source").and_then(|v| v.as_str()),
                                e.get("target").and_then(|v| v.as_str()),
                            ) {
                                let eid = e
                                    .get("id")
                                    .and_then(|v| v.as_str())
                                    .map(str::to_string)
                                    .unwrap_or_else(|| format!("edge:{src}:{tgt}:{i}"));
                                *graph = graph.with_edge_added(FastEdge {
                                    id: eid,
                                    edge_type: e
                                        .get("edge_type")
                                        .and_then(|v| v.as_str())
                                        .unwrap_or("relates")
                                        .to_string(),
                                    sources: vec![src.to_string()],
                                    targets: vec![tgt.to_string()],
                                    weight: e.get("weight").and_then(|v| v.as_f64()).unwrap_or(1.0),
                                    properties: HashMap::new(),
                                    created_at: 1.0,
                                });
                                edges_added += 1;
                            }
                        }
                    }
                    if let Some((cn, c_edges)) = claim_ops {
                        *graph = graph.with_node_added(cn);
                        for ce in c_edges {
                            *graph = graph.with_edge_added(ce);
                        }
                    }
                    Ok((None, (nodes_added, edges_added)))
                },
            );
            match res {
                Ok((nodes_added, edges_added)) => HttpReply::json(
                    200,
                    "OK",
                    &serde_json::json!({"synced": true, "nodes_added": nodes_added, "edges_added": edges_added}),
                ),
                Err(e) => HttpReply::json(
                    500,
                    "Internal Server Error",
                    &serde_json::json!({"error": format!("{e:?}")}),
                ),
            }
        }
        ("GET", "/knowledge/path") => {
            let start = qparams
                .get("start")
                .or_else(|| qparams.get("from"))
                .map(String::as_str)
                .unwrap_or("");
            let end = qparams
                .get("end")
                .or_else(|| qparams.get("to"))
                .map(String::as_str)
                .unwrap_or("");
            let max_depth = qparams
                .get("max_depth")
                .and_then(|s| s.parse().ok())
                .unwrap_or(6usize)
                .min(16);
            let port = match open_port(state, grant) {
                Ok(p) => p,
                Err(e) => {
                    return HttpReply::json(
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            let snap = match port.read_view().snapshot() {
                Ok(s) => s,
                Err(e) => {
                    return HttpReply::json(
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": format!("{e:?}")}),
                    )
                }
            };
            let path = snap.bfs_path(start, end, max_depth);
            HttpReply::json(
                200,
                "OK",
                &serde_json::json!({"start": start, "end": end, "path": path}),
            )
        }
        ("GET", "/knowledge/stats") => {
            let port = match open_port(state, grant) {
                Ok(p) => p,
                Err(e) => {
                    return HttpReply::json(
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            let view = port.read_view();
            let snap = match view.snapshot() {
                Ok(s) => s,
                Err(e) => {
                    return HttpReply::json(
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": format!("{e:?}")}),
                    )
                }
            };
            let docs = state
                .docs
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .read_scoped(&view)
                .doc_count();
            HttpReply::json(
                200,
                "OK",
                &serde_json::json!({"node_count": snap.node_count(), "edge_count": snap.edge_count(), "indexed_docs": docs}),
            )
        }
        (_, "/knowledge/subgraph/{entity}") => {
            let entity = path_params
                .get("entity")
                .map(String::as_str)
                .or_else(|| extract_str(&payload, &["entity", "id"]))
                .unwrap_or("");
            let depth = payload
                .get("depth")
                .and_then(|v| v.as_u64())
                .unwrap_or(2)
                .min(4) as usize;
            let port = match open_port(state, grant) {
                Ok(p) => p,
                Err(e) => {
                    return HttpReply::json(
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            let snap = match port.read_view().snapshot() {
                Ok(s) => s,
                Err(e) => {
                    return HttpReply::json(
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": format!("{e:?}")}),
                    )
                }
            };
            let (nodes, edges) = snap.subgraph_bfs(entity, depth);
            HttpReply::json(
                200,
                "OK",
                &serde_json::json!({"entity": entity, "nodes": nodes, "edges": edges}),
            )
        }
        ("GET", "/knowledge/{entity}") => {
            let entity = path_params.get("entity").map(String::as_str).unwrap_or("");
            let port = match open_port(state, grant) {
                Ok(p) => p,
                Err(e) => {
                    return HttpReply::json(
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            let node = port.read_view().get_node(entity).ok().flatten();
            HttpReply::json(
                if node.is_some() { 200 } else { 404 },
                "OK",
                &serde_json::json!({"entity": entity, "node": node}),
            )
        }
        ("GET", "/rules") => {
            let port = match open_port(state, grant) {
                Ok(p) => p,
                Err(e) => {
                    return HttpReply::json(
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            let snap = match port.read_view().snapshot() {
                Ok(s) => s,
                Err(e) => {
                    return HttpReply::json(
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": format!("{e:?}")}),
                    )
                }
            };
            let rules: Vec<FastNode> = snap.nodes_of_type("rule").into_iter().cloned().collect();
            HttpReply::json(
                200,
                "OK",
                &serde_json::json!({"rules": rules, "count": rules.len()}),
            )
        }
        (_, "/memory/{session_id}") => {
            let sid = path_params.get("session_id").map(String::as_str);
            crate::collection_handlers::handle_memory_browse(
                state, grant, sid, &qparams, &payload, 100,
            )
        }
        ("POST", "/feedback") => {
            let intent = serde_json::from_value::<PendingIntent>(
                payload
                    .get("intent")
                    .cloned()
                    .unwrap_or(serde_json::json!(null)),
            )
            .ok();
            let outcome = match serde_json::from_value::<FeedbackOutcome>(payload.clone()) {
                Ok(o) => o,
                Err(e) => {
                    return HttpReply::json(
                        400,
                        "Bad Request",
                        &serde_json::json!({"error": e.to_string()}),
                    )
                }
            };
            let mut port = match open_port(state, grant) {
                Ok(p) => p,
                Err(e) => {
                    return HttpReply::json(
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            match port.admit_feedback(intent, &outcome) {
                Ok((disp, total_reward)) => HttpReply::json(
                    200,
                    "OK",
                    &serde_json::json!({"disposition": disp, "total_reward": total_reward}),
                ),
                Err(e) => HttpReply::json(
                    500,
                    "Internal Server Error",
                    &serde_json::json!({"error": e}),
                ),
            }
        }
        ("GET", "/studio/hcir/workspaces") => HttpReply::json(
            200,
            "OK",
            &serde_json::json!({"workspaces": [{"tenant_id": key.tenant_id, "workspace_id": key.workspace_id}]}),
        ),
        ("GET", "/studio/hcir/tier/{tier_name}") => {
            let tier = path_params
                .get("tier_name")
                .map(String::as_str)
                .unwrap_or("persistent");
            let port = match open_port(state, grant) {
                Ok(p) => p,
                Err(e) => {
                    return HttpReply::json(
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            let snap = match port.read_view().snapshot() {
                Ok(s) => s,
                Err(e) => {
                    return HttpReply::json(
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": format!("{e:?}")}),
                    )
                }
            };
            HttpReply::json(
                200,
                "OK",
                &serde_json::json!({"tier": tier, "node_count": snap.node_count(), "edge_count": snap.edge_count()}),
            )
        }
        ("GET", "/studio/epistemics/status") => {
            let port = match open_port(state, grant) {
                Ok(p) => p,
                Err(e) => {
                    return HttpReply::json(
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            let claims_n = match port.reasoning_engine() {
                Ok(r) => r.claims().len(),
                Err(e) => {
                    return HttpReply::json(
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            let runs = match port.read_operational() {
                Ok(o) => o.consolidation_runs,
                Err(e) => {
                    return HttpReply::json(
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            HttpReply::json(
                200,
                "OK",
                &serde_json::json!({"claims": claims_n, "consolidation_runs": runs}),
            )
        }
        ("GET", "/studio/epistemics/contradictions")
        | ("POST", "/studio/epistemics/contradictions/scan") => {
            let port = match open_port(state, grant) {
                Ok(p) => p,
                Err(e) => {
                    return HttpReply::json(
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            let engine = match port.reasoning_engine() {
                Ok(r) => r,
                Err(e) => {
                    return HttpReply::json(
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            let pairs = engine.detect_contradictions();
            HttpReply::json(
                200,
                "OK",
                &serde_json::json!({"contradictions": pairs, "count": pairs.len()}),
            )
        }
        ("POST", "sleep_consolidate") => {
            let run_id = extract_str(&payload, &["run_id"]);
            let min_support = payload
                .get("min_support")
                .and_then(|v| v.as_u64())
                .unwrap_or(2) as usize;
            let window_len = payload
                .get("window_len")
                .and_then(|v| v.as_u64())
                .unwrap_or(2) as usize;
            match state.sleep_consolidate_detailed(grant, run_id, min_support, window_len) {
                Ok(summary) => {
                    let runs = open_port(state, grant)
                        .and_then(|p| p.read_operational())
                        .map(|o| o.consolidation_runs)
                        .unwrap_or(0);
                    HttpReply::json(
                        200,
                        "OK",
                        &serde_json::json!({
                            "consolidation_runs": runs,
                            "summary": summary,
                        }),
                    )
                }
                Err(e) if e.contains("conflict") => {
                    HttpReply::json(409, "Conflict", &serde_json::json!({"error": e}))
                }
                Err(e) if e.contains("must be >= 1") => {
                    HttpReply::json(400, "Bad Request", &serde_json::json!({"error": e}))
                }
                Err(e) => HttpReply::json(
                    500,
                    "Internal Server Error",
                    &serde_json::json!({"error": e}),
                ),
            }
        }

        // ── Personalization & Task Proposals ────────────────────────────────
        ("GET", "/personalization/profile") => {
            crate::collection_handlers::handle_profile_get(state, grant, &qparams)
        }
        ("PATCH", "/personalization/profile") => {
            let pref_key = extract_str(&payload, &["key"]).unwrap_or("default");
            let pref_val = extract_str(&payload, &["value"]).unwrap_or("");
            let mut port = match open_port(state, grant) {
                Ok(p) => p,
                Err(e) => {
                    return HttpReply::json(
                        500,
                        "Internal Server Error",
                        &serde_json::json!({"error": e}),
                    )
                }
            };
            match port.set_preference(pref_key, pref_val, BTreeMap::new()) {
                Ok(entry) => {
                    HttpReply::json(200, "OK", &serde_json::to_value(entry).unwrap_or_default())
                }
                Err(e) => HttpReply::json(
                    403,
                    "Forbidden",
                    &serde_json::json!({"error": format!("{e:?}")}),
                ),
            }
        }
        ("DELETE", "/personalization/profile") => {
            crate::collection_handlers::handle_profile_reset(state, grant, &qparams, &payload)
        }
        ("POST", "/v1/tasks/propose") => {
            crate::cognition_api::handle_cognition_propose(state, grant, &payload, now_ms)
        }

        // ── Plugins (`.hbpkg` quarantine + real owner-bound uninstall; W09) ─
        ("GET", "/v1/plugins") => {
            let installed = match state
                .plugins
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .list_installed_for_namespace_checked(&key.tenant_id)
            {
                Ok(list) => list,
                Err(pe) => {
                    return HttpReply::json(
                        503,
                        "Service Unavailable",
                        &serde_json::json!({"error": pe.to_string(), "stage": pe.stage}),
                    )
                }
            };
            HttpReply::json(
                200,
                "OK",
                &serde_json::json!({
                    "adapters": adapter_disposition_manifest(),
                    "plugin_groups": crate::plugins::all_41_plugin_groups(),
                    "installed": installed,
                }),
            )
        }
        ("POST", "/api/plugins/install") => {
            let requested_ns = extract_str(&payload, &["namespace"]).unwrap_or(&key.tenant_id);
            if requested_ns != key.tenant_id && !grant.is_admin() {
                return HttpReply::json(
                    403,
                    "Forbidden",
                    &serde_json::json!({"error": "cross-tenant plugin install denied"}),
                );
            }
            let bundle_val = payload
                .get("bundle")
                .cloned()
                .unwrap_or_else(|| payload.clone());
            let bundle: hbllm_hcir_codec::HBPkgBundle = match serde_json::from_value(bundle_val) {
                Ok(b) => b,
                Err(e) => {
                    return HttpReply::json(
                        400,
                        "Bad Request",
                        &serde_json::json!({"error": e.to_string()}),
                    )
                }
            };
            match state
                .plugins
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .install_bundle(&bundle, requested_ns)
            {
                Ok(import_id) => HttpReply::json(
                    200,
                    "OK",
                    &serde_json::json!({
                        "installed": true,
                        "name": bundle.manifest.name,
                        "namespace": requested_ns,
                        "import_id": import_id,
                    }),
                ),
                Err(crate::plugins::PluginHostError::Persistence(pe))
                | Err(crate::plugins::PluginHostError::Unavailable(pe)) => HttpReply::json(
                    503,
                    "Service Unavailable",
                    &serde_json::json!({"error": pe.to_string(), "stage": pe.stage}),
                ),
                Err(e) => HttpReply::json(
                    403,
                    "Forbidden",
                    &serde_json::json!({"error": e.to_string()}),
                ),
            }
        }
        ("DELETE", "/api/plugins/uninstall") => {
            let Some(name) = extract_str(&payload, &["name", "package_name"])
                .or_else(|| qparams.get("name").map(String::as_str))
            else {
                return HttpReply::json(
                    400,
                    "Bad Request",
                    &serde_json::json!({"error": "plugin name required"}),
                );
            };
            let requested_ns = extract_str(&payload, &["namespace"])
                .or_else(|| qparams.get("namespace").map(String::as_str))
                .unwrap_or(&key.tenant_id);
            if requested_ns != key.tenant_id && !grant.is_admin() {
                return HttpReply::json(
                    403,
                    "Forbidden",
                    &serde_json::json!({"error": "cross-tenant plugin uninstall denied"}),
                );
            }
            let expected_import = extract_str(&payload, &["import_id"])
                .or_else(|| qparams.get("import_id").map(String::as_str));
            match state
                .plugins
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .uninstall_by_owner(name, requested_ns, expected_import)
            {
                Ok(removed) => HttpReply::json(
                    200,
                    "OK",
                    &serde_json::json!({
                        "uninstalled": true,
                        "name": removed.package_name,
                        "namespace": removed.namespace,
                        "import_id": removed.import_id,
                    }),
                ),
                Err(crate::plugins::PluginUninstallError::NotFound(m)) => {
                    HttpReply::json(404, "Not Found", &serde_json::json!({"error": m}))
                }
                Err(crate::plugins::PluginUninstallError::CrossOwner(m)) => {
                    HttpReply::json(403, "Forbidden", &serde_json::json!({"error": m}))
                }
                Err(crate::plugins::PluginUninstallError::StaleImport(m)) => {
                    HttpReply::json(409, "Conflict", &serde_json::json!({"error": m}))
                }
                Err(crate::plugins::PluginUninstallError::Persistence(pe))
                | Err(crate::plugins::PluginUninstallError::Unavailable(pe)) => HttpReply::json(
                    503,
                    "Service Unavailable",
                    &serde_json::json!({"error": pe.to_string(), "stage": pe.stage}),
                ),
                Err(crate::plugins::PluginUninstallError::Internal(m)) => HttpReply::json(
                    500,
                    "Internal Server Error",
                    &serde_json::json!({"error": m}),
                ),
            }
        }

        // ── MCP Tools Alias (`/v1/agents/tools` -> `/mcp`) ──────────────────
        (_, "/mcp") => {
            let tools: Vec<serde_json::Value> = state
                .capabilities
                .names()
                .into_iter()
                .filter(|n| *n != "code.python_ast")
                .map(|n| serde_json::json!({"name": n}))
                .collect();
            HttpReply::json(
                200,
                "OK",
                &serde_json::json!({"tools": tools, "count": tools.len()}),
            )
        }

        _ => HttpReply::json(
            404,
            "Not Found",
            &serde_json::json!({"error": "unmapped_entrypoint", "entrypoint_id": ep.entrypoint_id}),
        ),
    }
}
