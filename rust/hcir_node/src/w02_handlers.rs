//! Modular W02 HTTP handlers for profile reset, typed memory isolation
//! (never aliasing to document deletion!), collection-scoped conflict listing,
//! bounded document upload/extraction, and knowledge browser APIs.

use std::collections::{BTreeMap, BTreeSet};

use hbllm_hcir_cognition::hbllm_hcir_graph::FastNode;
use hbllm_hcir_kernel::KernelError;

use crate::auth::{require_permission, OperationPermission, VerifiedGrant};
use crate::doc_extract::{extract_document_bytes, parse_multipart};
use crate::hcir_handlers::{base64_decode, HttpReply};
use crate::server::NodeServerState;
use crate::state_persist::{ScopedWorkspacePort, WORKSPACE_STATE_EXT_KEY};

fn is_memory_node(id: &str, node: &FastNode) -> bool {
    id.starts_with("cap_mem:")
        || matches!(
            node.node_type.as_str(),
            "capability_memory" | "memory" | "turn_memory"
        )
}

fn memory_node_to_json(id: &str, node: &FastNode) -> serde_json::Value {
    let local_id = id.strip_prefix("cap_mem:").unwrap_or(id);
    let session_id = node
        .properties
        .get("session_id")
        .map(String::as_str)
        .unwrap_or("default");
    let value_str = node
        .properties
        .get("value_json")
        .or_else(|| node.properties.get("value"))
        .or_else(|| node.properties.get("text"))
        .cloned()
        .unwrap_or_default();
    let value = serde_json::from_str::<serde_json::Value>(&value_str)
        .unwrap_or(serde_json::Value::String(value_str));
    serde_json::json!({
        "id": local_id,
        "node_id": id,
        "memory_type": node.node_type,
        "session_id": session_id,
        "label": node.properties.get("label").cloned().unwrap_or_default(),
        "value": value,
        "lifecycle": node.lifecycle,
        "created_at": node.created_at,
    })
}

fn open_port(
    state: &NodeServerState,
    grant: &VerifiedGrant,
) -> Result<ScopedWorkspacePort, HttpReply> {
    state.open_workspace_for_grant(grant).map_err(|e| {
        HttpReply::json(
            500,
            "Internal Server Error",
            &serde_json::json!({"error": e}),
        )
    })
}

/// `GET /personalization/profile`: returns active preferences map, optional keyed
/// preference, emotion state, and current workspace revision.
pub fn handle_profile_get(
    state: &NodeServerState,
    grant: &VerifiedGrant,
    qparams: &BTreeMap<String, String>,
) -> HttpReply {
    let pref_key = qparams.get("key").map(String::as_str).unwrap_or("default");
    let port = match open_port(state, grant) {
        Ok(p) => p,
        Err(r) => return r,
    };
    let pref = match port.get_preference(pref_key) {
        Ok(p) => p,
        Err(e) => {
            return HttpReply::json(
                500,
                "Internal Server Error",
                &serde_json::json!({"error": e}),
            )
        }
    };
    let all_prefs = match port.list_preferences() {
        Ok(v) => v,
        Err(e) => {
            return HttpReply::json(
                500,
                "Internal Server Error",
                &serde_json::json!({"error": e}),
            )
        }
    };
    let mut pref_map = BTreeMap::new();
    for p in &all_prefs {
        pref_map.insert(p.key.clone(), p.value.clone());
    }
    let emotion = match port.get_emotion() {
        Ok(em) => em,
        Err(e) => {
            return HttpReply::json(
                500,
                "Internal Server Error",
                &serde_json::json!({"error": e}),
            )
        }
    };
    let revision = port.current_revision().unwrap_or(0);
    HttpReply::json(
        200,
        "OK",
        &serde_json::json!({
            "preference": pref,
            "preferences": pref_map,
            "emotion": emotion,
            "revision": revision,
        }),
    )
}

/// `DELETE /personalization/profile`: scoped preference reset respecting revision CAS
/// and keeping emotion disposition explicit (`clear_emotion`, default `false`).
pub fn handle_profile_reset(
    state: &NodeServerState,
    grant: &VerifiedGrant,
    qparams: &BTreeMap<String, String>,
    payload: &serde_json::Value,
) -> HttpReply {
    let dimension = qparams
        .get("dimension")
        .or_else(|| qparams.get("key"))
        .map(String::as_str)
        .or_else(|| {
            payload
                .get("dimension")
                .or_else(|| payload.get("key"))
                .and_then(|v| v.as_str())
        })
        .filter(|s| !s.trim().is_empty());
    let expected_revision = qparams
        .get("expected_revision")
        .and_then(|s| s.parse::<u64>().ok())
        .or_else(|| payload.get("expected_revision").and_then(|v| v.as_u64()));
    let clear_emotion = qparams
        .get("clear_emotion")
        .map(|s| s == "true" || s == "1")
        .or_else(|| payload.get("clear_emotion").and_then(|v| v.as_bool()))
        .unwrap_or(false);

    let mut port = match open_port(state, grant) {
        Ok(p) => p,
        Err(r) => return r,
    };
    let (removed_count, rev_after) = match port.reset_preferences(dimension, expected_revision) {
        Ok(pair) => pair,
        Err(KernelError::StaleRevision) => {
            return HttpReply::json(
                409,
                "Conflict",
                &serde_json::json!({"error": "stale_revision", "status": "stale_revision"}),
            );
        }
        Err(KernelError::Denied) => {
            return HttpReply::json(403, "Forbidden", &serde_json::json!({"error": "forbidden"}));
        }
        Err(e) => {
            return HttpReply::json(
                500,
                "Internal Server Error",
                &serde_json::json!({"error": format!("{e:?}")}),
            );
        }
    };
    let mut emotion_cleared = false;
    if clear_emotion {
        match port.mutate_operational(|ops| {
            let had = ops.emotion.is_some();
            ops.emotion = None;
            Ok(had)
        }) {
            Ok(had) => emotion_cleared = had,
            Err(e) => {
                return HttpReply::json(
                    500,
                    "Internal Server Error",
                    &serde_json::json!({"error": e}),
                );
            }
        }
    }
    let remaining = port.list_preferences().unwrap_or_default();
    let mut pref_map = BTreeMap::new();
    for p in remaining {
        pref_map.insert(p.key, p.value);
    }
    let emotion = port.get_emotion().unwrap_or(None);
    HttpReply::json(
        200,
        "OK",
        &serde_json::json!({
            "status": "reset",
            "dimension": dimension,
            "removed_count": removed_count,
            "emotion_cleared": emotion_cleared,
            "revision_after": rev_after,
            "profile": {
                "preferences": pref_map,
                "emotion": emotion,
            }
        }),
    )
}

/// Typed memory endpoints (`stats`, `browse`, `search`, `forget`, `export`, `/memory/{session_id}`).
/// Strictly isolated from `AtomicDocumentStore` — forgetting memory NEVER deletes documents!
pub fn handle_memory_stats(state: &NodeServerState, grant: &VerifiedGrant) -> HttpReply {
    let port = match open_port(state, grant) {
        Ok(p) => p,
        Err(r) => return r,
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
    let mut active = 0usize;
    let mut retracted = 0usize;
    let mut sessions = BTreeSet::new();
    let mut by_type: BTreeMap<String, usize> = BTreeMap::new();
    for (id, n) in snap.nodes.iter() {
        if !is_memory_node(id, n) {
            continue;
        }
        if n.lifecycle == "ACTIVE" {
            active += 1;
            *by_type.entry(n.node_type.clone()).or_insert(0) += 1;
            sessions.insert(
                n.properties
                    .get("session_id")
                    .cloned()
                    .unwrap_or_else(|| "default".into()),
            );
        } else {
            retracted += 1;
        }
    }
    HttpReply::json(
        200,
        "OK",
        &serde_json::json!({
            "total_memories": active,
            "active_memories": active,
            "retracted_memories": retracted,
            "session_count": sessions.len(),
            "by_type": by_type,
        }),
    )
}

pub fn handle_memory_browse(
    state: &NodeServerState,
    grant: &VerifiedGrant,
    session_filter: Option<&str>,
    qparams: &BTreeMap<String, String>,
    payload: &serde_json::Value,
    default_limit: usize,
) -> HttpReply {
    let offset = payload
        .get("offset")
        .and_then(|v| v.as_u64())
        .map(|u| u as usize)
        .or_else(|| qparams.get("offset").and_then(|s| s.parse().ok()))
        .unwrap_or(0);
    let limit = payload
        .get("limit")
        .and_then(|v| v.as_u64())
        .map(|u| u as usize)
        .or_else(|| qparams.get("limit").and_then(|s| s.parse().ok()))
        .unwrap_or(default_limit)
        .clamp(1, 1000);
    let mem_type = payload
        .get("memory_type")
        .and_then(|v| v.as_str())
        .or_else(|| qparams.get("memory_type").map(String::as_str))
        .unwrap_or("all");

    let port = match open_port(state, grant) {
        Ok(p) => p,
        Err(r) => return r,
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
    let mut rows: Vec<(&String, &FastNode)> = snap
        .nodes
        .iter()
        .filter(|(id, n)| {
            if n.lifecycle != "ACTIVE" || !is_memory_node(id, n) {
                return false;
            }
            if mem_type != "all" && n.node_type != mem_type {
                return false;
            }
            if let Some(sf) = session_filter.filter(|s| !s.is_empty() && *s != "all") {
                let s = n
                    .properties
                    .get("session_id")
                    .map(String::as_str)
                    .unwrap_or("default");
                if s != sf {
                    return false;
                }
            }
            true
        })
        .collect();
    rows.sort_by(|a, b| {
        b.1.created_at
            .total_cmp(&a.1.created_at)
            .then_with(|| a.0.cmp(b.0))
    });
    let total = rows.len();
    let entries: Vec<serde_json::Value> = rows
        .into_iter()
        .skip(offset)
        .take(limit)
        .map(|(id, n)| memory_node_to_json(id, n))
        .collect();
    let next_cursor = if offset + entries.len() < total {
        Some((offset + entries.len()).to_string())
    } else {
        None
    };
    HttpReply::json(
        200,
        "OK",
        &serde_json::json!({
            "entries": entries,
            "total": total,
            "offset": offset,
            "limit": limit,
            "next_cursor": next_cursor,
            "session_id": session_filter,
        }),
    )
}

pub fn handle_memory_search(
    state: &NodeServerState,
    grant: &VerifiedGrant,
    payload: &serde_json::Value,
) -> HttpReply {
    let query = payload
        .get("query")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    let top_k = payload
        .get("top_k")
        .and_then(|v| v.as_u64())
        .unwrap_or(10)
        .clamp(1, 200) as usize;
    let mem_type = payload
        .get("memory_type")
        .and_then(|v| v.as_str())
        .unwrap_or("all");
    let query_lower = query.to_lowercase();
    let q_tokens: Vec<&str> = query_lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .collect();

    let port = match open_port(state, grant) {
        Ok(p) => p,
        Err(r) => return r,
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
    if q_tokens.is_empty() {
        return HttpReply::json(
            200,
            "OK",
            &serde_json::json!({"results": [], "count": 0, "query": query}),
        );
    }
    let mut scored: Vec<(usize, serde_json::Value)> = Vec::new();
    for (id, n) in snap.nodes.iter() {
        if n.lifecycle != "ACTIVE" || !is_memory_node(id, n) {
            continue;
        }
        if mem_type != "all" && n.node_type != mem_type {
            continue;
        }
        let hay = format!(
            "{} {} {} {}",
            id,
            n.properties.get("label").map(String::as_str).unwrap_or(""),
            n.properties
                .get("value_json")
                .map(String::as_str)
                .unwrap_or(""),
            n.properties.get("text").map(String::as_str).unwrap_or(""),
        )
        .to_lowercase();
        let hits = q_tokens.iter().filter(|tok| hay.contains(**tok)).count();
        if hits > 0 {
            scored.push((hits, memory_node_to_json(id, n)));
        }
    }
    scored.sort_by_key(|a| std::cmp::Reverse(a.0));
    let results: Vec<serde_json::Value> =
        scored.into_iter().take(top_k).map(|(_, val)| val).collect();
    let count = results.len();
    HttpReply::json(
        200,
        "OK",
        &serde_json::json!({"results": results, "count": count, "query": query}),
    )
}

/// Selectively retract memory nodes ONLY. Never touches `AtomicDocumentStore`!
pub fn handle_memory_forget_isolated(
    state: &NodeServerState,
    grant: &VerifiedGrant,
    payload: &serde_json::Value,
) -> HttpReply {
    if let Err(e) = require_permission(grant, OperationPermission::GraphWrite) {
        return HttpReply::json(403, "Forbidden", &serde_json::json!({"error": e}));
    }
    let mut target_ids: BTreeSet<String> = BTreeSet::new();
    if let Some(arr) = payload.get("entry_ids").and_then(|v| v.as_array()) {
        for x in arr {
            if let Some(s) = x.as_str() {
                target_ids.insert(s.to_string());
                target_ids.insert(format!("cap_mem:{s}"));
            }
        }
    }
    if let Some(single) = payload
        .get("id")
        .or_else(|| payload.get("doc_id"))
        .and_then(|v| v.as_str())
    {
        target_ids.insert(single.to_string());
        target_ids.insert(format!("cap_mem:{single}"));
    }
    let session_filter = payload
        .get("session_id")
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let query_filter = payload
        .get("query")
        .and_then(|v| v.as_str())
        .map(str::to_lowercase);

    if target_ids.is_empty() && session_filter.is_none() && query_filter.is_none() {
        return HttpReply::json(
            400,
            "Bad Request",
            &serde_json::json!({"error": "specify entry_ids, id, session_id, or query"}),
        );
    }

    let mut port = match open_port(state, grant) {
        Ok(p) => p,
        Err(r) => return r,
    };
    let grant_c = grant.clone();
    let verifier = port.auth_verifier();
    let forgotten = port.runtime_mut().transact_graph_and_extension(
        WORKSPACE_STATE_EXT_KEY,
        move |graph, _prev_ext| {
            verifier(&grant_c, OperationPermission::GraphWrite)?;
            let matches: Vec<String> = graph
                .nodes
                .iter()
                .filter(|(id, n)| {
                    if n.lifecycle != "ACTIVE" || !is_memory_node(id, n) {
                        return false;
                    }
                    if target_ids.contains(*id) {
                        return true;
                    }
                    if let Some(ref sf) = session_filter {
                        if n.properties.get("session_id").map(String::as_str) == Some(sf.as_str()) {
                            return true;
                        }
                    }
                    if let Some(ref q) = query_filter {
                        if !q.is_empty() {
                            let hay = format!(
                                "{} {}",
                                n.properties.get("label").map(String::as_str).unwrap_or(""),
                                n.properties
                                    .get("value_json")
                                    .map(String::as_str)
                                    .unwrap_or(""),
                            )
                            .to_lowercase();
                            if hay.contains(q.as_str()) {
                                return true;
                            }
                        }
                    }
                    false
                })
                .map(|(id, _)| id.clone())
                .collect();
            let mut next = graph.clone();
            let count = matches.len();
            for mid in matches {
                if let Some(mut node) = next.nodes.get(&mid).cloned() {
                    node.lifecycle = "RETRACTED".to_string();
                    next = next.with_node_added(node);
                }
            }
            if count > 0 {
                *graph = next;
            }
            Ok((None, count))
        },
    );

    match forgotten {
        Ok(count) => HttpReply::json(
            200,
            "OK",
            &serde_json::json!({
                "forgotten_count": count,
                "status": "success",
                "documents_deleted": 0,
            }),
        ),
        Err(KernelError::Denied) => {
            HttpReply::json(403, "Forbidden", &serde_json::json!({"error": "forbidden"}))
        }
        Err(e) => HttpReply::json(
            500,
            "Internal Server Error",
            &serde_json::json!({"error": format!("{e:?}")}),
        ),
    }
}

/// Collection-scoped contradiction listing (`GET /collections/{collection_id}/conflicts`).
/// Excludes claims belonging to other collections or erased/tombstoned documents.
pub fn handle_collection_conflicts(
    state: &NodeServerState,
    grant: &VerifiedGrant,
    cid: &str,
    qparams: &BTreeMap<String, String>,
) -> HttpReply {
    if grant.scopes().contains("kb.write") || grant.scopes().contains("state.write") {
        let _ = recover_pending_collection_uploads(state, grant);
    }
    let port = match open_port(state, grant) {
        Ok(p) => p,
        Err(r) => return r,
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
    let member_docs: BTreeSet<String> = ops.collections.get(cid).cloned().unwrap_or_default();
    let view = port.read_view();
    let docs_guard = state.docs.lock().unwrap_or_else(|e| e.into_inner());
    let reader = docs_guard.read_scoped(&view);
    let active_docs: BTreeSet<String> = member_docs
        .into_iter()
        .filter(|d| !reader.is_forgotten(d))
        .collect();
    drop(docs_guard);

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
    let doc_filter = qparams.get("doc_id").map(String::as_str);
    let workspace_rev = port.current_revision().unwrap_or(0);
    let claims = engine.claims();
    let mut conflicts = Vec::new();
    for pair in engine.detect_contradictions() {
        let (Some(pos), Some(neg)) = (
            claims.get(&pair.positive_claim_id),
            claims.get(&pair.negative_claim_id),
        ) else {
            continue;
        };
        if !active_docs.contains(&pos.source_id) || !active_docs.contains(&neg.source_id) {
            continue;
        }
        if let Some(df) = doc_filter {
            if pos.source_id != df && neg.source_id != df {
                continue;
            }
        }
        conflicts.push(serde_json::json!({
            "positive_claim_id": pair.positive_claim_id,
            "negative_claim_id": pair.negative_claim_id,
            "subject": pos.subject,
            "predicate": pos.predicate,
            "object": pos.object,
            "positive_source_id": pos.source_id,
            "negative_source_id": neg.source_id,
            "source_ids": [pos.source_id, neg.source_id],
            "workspace_revision": workspace_rev,
        }));
    }
    HttpReply::json(
        200,
        "OK",
        &serde_json::json!({
            "collection_id": cid,
            "conflicts": conflicts,
            "count": conflicts.len(),
            "workspace_revision": workspace_rev,
        }),
    )
}

/// Bounded document upload supporting both `multipart/form-data` and JSON payloads.
/// Rejects malformed input or unsupported binary codecs with zero partial publication.
pub fn handle_collection_document_upload(
    state: &NodeServerState,
    grant: &VerifiedGrant,
    cid: &str,
    content_type_header: Option<&str>,
    raw_body: &[u8],
    parsed_json: Option<&serde_json::Value>,
) -> HttpReply {
    let extracted_opt = if let Some(ct) = content_type_header {
        if ct.to_ascii_lowercase().starts_with("multipart/form-data") {
            let mp = match parse_multipart(ct, raw_body) {
                Ok(m) => m,
                Err(e) => {
                    let (code, reason) = e.http_status();
                    return HttpReply::json(
                        code,
                        reason,
                        &serde_json::json!({"error": e.message()}),
                    );
                }
            };
            let doc_id = mp
                .fields
                .get("doc_id")
                .or_else(|| mp.fields.get("id"))
                .cloned()
                .unwrap_or_default();
            let Some(file_bytes) = mp.file_bytes else {
                return HttpReply::json(
                    400,
                    "Bad Request",
                    &serde_json::json!({"error": "missing uploaded file part"}),
                );
            };
            let fname = mp.file_name.unwrap_or_else(|| format!("{doc_id}.txt"));
            let fct = mp.file_content_type.unwrap_or_default();
            match extract_document_bytes(&doc_id, &file_bytes, &fname, &fct) {
                Ok(doc) => Some(doc),
                Err(e) => {
                    let (code, reason) = e.http_status();
                    return HttpReply::json(
                        code,
                        reason,
                        &serde_json::json!({"error": e.message(), "status": if code == 501 { "unavailable_provider" } else { "invalid_input" }}),
                    );
                }
            }
        } else {
            None
        }
    } else {
        None
    };

    let (doc_id, spans, meta_json) = if let Some(doc) = extracted_opt {
        (
            doc.doc_id.clone(),
            doc.spans.clone(),
            serde_json::json!({
                "source_format": doc.source_format,
                "source_filename": doc.source_filename,
                "source_digest": doc.source_digest,
                "language_tag": doc.language_tag,
                "headings": doc.headings,
                "page_count": doc.page_count,
                "byte_len": doc.byte_len,
            }),
        )
    } else {
        let Some(payload) = parsed_json else {
            return HttpReply::json(
                400,
                "Bad Request",
                &serde_json::json!({"error": "JSON object or multipart/form-data required"}),
            );
        };
        let doc_id = payload
            .get("doc_id")
            .or_else(|| payload.get("id"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if doc_id.is_empty() {
            return HttpReply::json(
                400,
                "Bad Request",
                &serde_json::json!({"error": "doc_id required"}),
            );
        }
        if let Some(b64) = payload.get("file_base64").and_then(|v| v.as_str()) {
            let bytes = match base64_decode(b64) {
                Ok(b) => b,
                Err(e) => {
                    return HttpReply::json(400, "Bad Request", &serde_json::json!({"error": e}));
                }
            };
            let fname = payload
                .get("filename")
                .and_then(|v| v.as_str())
                .unwrap_or("upload.txt");
            let fct = payload
                .get("content_type")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            match extract_document_bytes(doc_id, &bytes, fname, fct) {
                Ok(doc) => (
                    doc.doc_id.clone(),
                    doc.spans.clone(),
                    serde_json::json!({
                        "source_format": doc.source_format,
                        "source_filename": doc.source_filename,
                        "source_digest": doc.source_digest,
                        "language_tag": doc.language_tag,
                        "headings": doc.headings,
                        "page_count": doc.page_count,
                        "byte_len": doc.byte_len,
                    }),
                ),
                Err(e) => {
                    let (code, reason) = e.http_status();
                    return HttpReply::json(
                        code,
                        reason,
                        &serde_json::json!({"error": e.message(), "status": if code == 501 { "unavailable_provider" } else { "invalid_input" }}),
                    );
                }
            }
        } else {
            let spans: Vec<String> = payload
                .get("spans")
                .and_then(|v| v.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_str().map(str::to_string))
                        .collect()
                })
                .or_else(|| {
                    payload
                        .get("text")
                        .or_else(|| payload.get("content"))
                        .and_then(|v| v.as_str())
                        .map(|t| vec![t.to_string()])
                })
                .unwrap_or_default();
            (
                doc_id.to_string(),
                spans,
                serde_json::json!({"source_format": "json"}),
            )
        }
    };

    let mut port = match open_port(state, grant) {
        Ok(p) => p,
        Err(r) => return r,
    };
    let span_digest = {
        let mut h = blake3::Hasher::new();
        for s in &spans {
            h.update(s.as_bytes());
            h.update(&[0u8]);
        }
        h.finalize().to_hex().to_string()
    };
    // P0.2 Step 1: durable prepare record binding owner + collection before file publication.
    let prep = crate::state_persist::PendingCollectionUpload {
        doc_id: doc_id.clone(),
        collection_id: cid.to_string(),
        span_digest,
        prepared_at_ms: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_millis() as u64),
    };
    let prep_doc = doc_id.clone();
    if let Err(e) = port.mutate_operational(move |ops| {
        ops.pending_collection_uploads.insert(prep_doc, prep);
        Ok(())
    }) {
        return HttpReply::json(
            500,
            "Internal Server Error",
            &serde_json::json!({"error": e}),
        );
    }

    // P0.2 Step 2: publish document spans. On failure, clear prepare record so no ghost entry persists.
    let gen = {
        let mut docs_guard = state.docs.lock().unwrap_or_else(|e| e.into_inner());
        let mut scoped = docs_guard.scoped(port.workspace());
        match scoped.publish(&doc_id, None, spans, vec![], None) {
            Ok(g) => g,
            Err(e) => {
                let clear_doc = doc_id.clone();
                let _ = port.mutate_operational(move |ops| {
                    ops.pending_collection_uploads.remove(&clear_doc);
                    Ok(())
                });
                return HttpReply::json(409, "Conflict", &serde_json::json!({"error": e}));
            }
        }
    };

    // P0.2 Step 3: atomically attach collection membership & clear prepare record.
    // If membership commit fails (e.g. revoked grant / disk error), withdraw the unpublished
    // generation best-effort so no orphaned document becomes visible outside the collection.
    let cid_s = cid.to_string();
    let doc_id_s = doc_id.clone();
    if let Err(e) = port.mutate_operational(move |ops| {
        ops.collections
            .entry(cid_s)
            .or_default()
            .insert(doc_id_s.clone());
        ops.pending_collection_uploads.remove(&doc_id_s);
        Ok(())
    }) {
        let mut docs_guard = state.docs.lock().unwrap_or_else(|e| e.into_inner());
        let mut scoped = docs_guard.scoped(port.workspace());
        let _ = scoped.forget(&doc_id);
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
            "collection_id": cid,
            "doc_id": doc_id,
            "generation": gen,
            "extraction": meta_json,
        }),
    )
}

/// Recover interrupted collection uploads (`P0.2`) using durable `pending_collection_uploads`
/// records: attaches documents proven active in `AtomicDocumentStore` and drops stale prepares
/// whose document publication never completed.
pub fn recover_pending_collection_uploads(
    state: &NodeServerState,
    grant: &VerifiedGrant,
) -> Result<usize, String> {
    let mut port = state.open_workspace_for_grant(grant)?;
    let pending = port.read_operational()?.pending_collection_uploads;
    if pending.is_empty() {
        return Ok(0);
    }
    let mut recovered = 0usize;
    for (doc_id, prep) in pending {
        let is_active = {
            let docs_guard = state.docs.lock().unwrap_or_else(|e| e.into_inner());
            let rv = port.read_view();
            let scoped = docs_guard.read_scoped(&rv);
            scoped.pin_active(&doc_id).is_some()
        };
        let cid = prep.collection_id;
        let d = doc_id.clone();
        port.mutate_operational(move |ops| {
            if is_active {
                ops.collections.entry(cid).or_default().insert(d.clone());
            }
            ops.pending_collection_uploads.remove(&d);
            Ok(())
        })?;
        if is_active {
            recovered += 1;
        }
    }
    Ok(recovered)
}

/// Knowledge browser adapters (`entities`, `stats`, `neighbors`).
pub fn handle_kg_entities(
    state: &NodeServerState,
    grant: &VerifiedGrant,
    qparams: &BTreeMap<String, String>,
) -> HttpReply {
    let limit = qparams
        .get("limit")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(100)
        .clamp(1, 500);
    let offset = qparams
        .get("offset")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0);
    let type_filter = qparams.get("node_type").map(String::as_str);

    let port = match open_port(state, grant) {
        Ok(p) => p,
        Err(r) => return r,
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
    let mut rows: Vec<&FastNode> = snap
        .nodes
        .values()
        .filter(|n| n.lifecycle == "ACTIVE" && type_filter.is_none_or(|tf| n.node_type == tf))
        .collect();
    rows.sort_by(|a, b| a.id.cmp(&b.id));
    let total = rows.len();
    let entities: Vec<serde_json::Value> = rows
        .into_iter()
        .skip(offset)
        .take(limit)
        .map(|n| {
            serde_json::json!({
                "id": n.id,
                "node_type": n.node_type,
                "label": n.properties.get("label").cloned().unwrap_or_else(|| n.id.clone()),
                "lifecycle": n.lifecycle,
                "properties": n.properties,
            })
        })
        .collect();
    HttpReply::json(
        200,
        "OK",
        &serde_json::json!({
            "entities": entities,
            "total": total,
            "offset": offset,
            "limit": limit,
        }),
    )
}

pub fn handle_kg_stats(state: &NodeServerState, grant: &VerifiedGrant) -> HttpReply {
    let port = match open_port(state, grant) {
        Ok(p) => p,
        Err(r) => return r,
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
    let mut node_types: BTreeMap<String, usize> = BTreeMap::new();
    let mut active = 0usize;
    for n in snap.nodes.values() {
        if n.lifecycle == "ACTIVE" {
            active += 1;
            *node_types.entry(n.node_type.clone()).or_insert(0) += 1;
        }
    }
    let mut edge_types: BTreeMap<String, usize> = BTreeMap::new();
    for e in snap.edges.values() {
        *edge_types.entry(e.edge_type.clone()).or_insert(0) += 1;
    }
    HttpReply::json(
        200,
        "OK",
        &serde_json::json!({
            "node_count": snap.node_count(),
            "active_entity_count": active,
            "edge_count": snap.edge_count(),
            "node_type_counts": node_types,
            "edge_type_counts": edge_types,
        }),
    )
}

pub fn handle_kg_neighbors(
    state: &NodeServerState,
    grant: &VerifiedGrant,
    payload: &serde_json::Value,
) -> HttpReply {
    let entity = payload
        .get("entity")
        .or_else(|| payload.get("id"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let direction = payload
        .get("direction")
        .and_then(|v| v.as_str())
        .unwrap_or("both");
    let port = match open_port(state, grant) {
        Ok(p) => p,
        Err(r) => return r,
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
    let mut neighbors = Vec::new();
    for e in snap.edges.values() {
        let is_src = e.sources.iter().any(|s| s == entity);
        let is_tgt = e.targets.iter().any(|t| t == entity);
        if is_src && matches!(direction, "both" | "out" | "outgoing") {
            for t in &e.targets {
                neighbors.push(serde_json::json!({
                    "label": t,
                    "entity": t,
                    "relation_type": e.edge_type,
                    "weight": e.weight,
                    "direction": "outgoing",
                }));
            }
        }
        if is_tgt && matches!(direction, "both" | "in" | "incoming") {
            for s in &e.sources {
                neighbors.push(serde_json::json!({
                    "label": s,
                    "entity": s,
                    "relation_type": e.edge_type,
                    "weight": e.weight,
                    "direction": "incoming",
                }));
            }
        }
    }
    let count = neighbors.len();
    HttpReply::json(
        200,
        "OK",
        &serde_json::json!({"entity": entity, "neighbors": neighbors, "count": count}),
    )
}
