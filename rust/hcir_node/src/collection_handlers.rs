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
use crate::state_persist::{
    canonical_upload_digest, CollectionMembershipEntry, CollectionPinPolicy, CollectionUploadPhase,
    ScopedWorkspacePort, WorkspaceOperationalState, WORKSPACE_STATE_EXT_KEY,
};

/// Deterministic stop points for crash-boundary testing (compiled strictly under `failpoints`).
#[cfg(feature = "failpoints")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CollectionUploadStop {
    BeforePrepare,
    AfterPrepare,
    AfterContentWrite,
    AfterPublish,
    AfterMembershipCommit,
    BeforeAck,
}

/// Structured result of idempotent collection upload reconciliation (`S2`).
#[derive(Clone, Debug, Default, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CollectionRecoveryReport {
    pub recovered: usize,
    pub unresolved: usize,
    pub skipped_stale: usize,
    pub conflicts: Vec<String>,
}

/// Resolve committed collection members from the authoritative `collection_memberships`
/// manifest, falling back to legacy `ops.collections` only when no versioned entry exists.
/// Returns `(doc_id, pinned_generation, expected_content_digest)`.
pub fn resolved_collection_members(
    ops: &WorkspaceOperationalState,
    cid: &str,
) -> Vec<(String, Option<u64>, Option<String>)> {
    if ops.deleted_collections.contains(cid) {
        return Vec::new();
    }
    let mut out: BTreeMap<String, (Option<u64>, Option<String>)> = BTreeMap::new();
    if let Some(legacy_set) = ops.collections.get(cid) {
        for d in legacy_set {
            out.insert(d.clone(), (None, None));
        }
    }
    if let Some(entries) = ops.collection_memberships.get(cid) {
        for (d, e) in entries {
            out.insert(
                d.clone(),
                (Some(e.pinned_generation), Some(e.content_digest.clone())),
            );
        }
    }
    out.into_iter().map(|(d, (g, dig))| (d, g, dig)).collect()
}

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
    // S2: GET handlers are strictly read-only and never swallow recovery errors.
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
    let pending_upload_count = ops
        .pending_collection_uploads
        .values()
        .filter(|p| p.collection_id == cid)
        .count();
    let members = resolved_collection_members(&ops, cid);
    let view = port.read_view();
    let docs_guard = state.docs.lock().unwrap_or_else(|e| e.into_inner());
    let reader = docs_guard.read_scoped(&view);
    let active_docs: BTreeSet<String> = members
        .into_iter()
        .filter(|(d, pinned_gen, expected_dig)| {
            if reader.is_forgotten(d) {
                return false;
            }
            match (pinned_gen, expected_dig) {
                (Some(g), Some(dig)) => reader
                    .read_pinned(d, *g)
                    .is_some_and(|p| p.generation == *g && p.digest == *dig),
                _ => reader.pin_active(d).is_some(),
            }
        })
        .map(|(d, _, _)| d)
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
            "pending_upload_count": pending_upload_count,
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
    handle_collection_document_upload_inner(
        state,
        grant,
        cid,
        content_type_header,
        raw_body,
        parsed_json,
        #[cfg(feature = "failpoints")]
        None,
    )
}

/// Collection upload implementation with deterministic stop injection (strictly `failpoints`).
#[cfg(feature = "failpoints")]
pub fn handle_collection_document_upload_with_stop(
    state: &NodeServerState,
    grant: &VerifiedGrant,
    cid: &str,
    content_type_header: Option<&str>,
    raw_body: &[u8],
    parsed_json: Option<&serde_json::Value>,
    stop_at: Option<CollectionUploadStop>,
) -> HttpReply {
    handle_collection_document_upload_inner(
        state,
        grant,
        cid,
        content_type_header,
        raw_body,
        parsed_json,
        stop_at,
    )
}

fn handle_collection_document_upload_inner(
    state: &NodeServerState,
    grant: &VerifiedGrant,
    cid: &str,
    content_type_header: Option<&str>,
    raw_body: &[u8],
    parsed_json: Option<&serde_json::Value>,
    #[cfg(feature = "failpoints")] stop_at: Option<CollectionUploadStop>,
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
    #[cfg(feature = "failpoints")]
    if stop_at == Some(CollectionUploadStop::BeforePrepare) {
        return HttpReply::json(
            503,
            "Service Unavailable",
            &serde_json::json!({"error": "interrupted_before_prepare"}),
        );
    }

    let policy = match parsed_json
        .and_then(|v| v.get("replace_policy"))
        .and_then(|v| v.as_str())
    {
        Some("follow_approved_replacement") => CollectionPinPolicy::FollowApprovedReplacement,
        Some("pin_generation") | None => CollectionPinPolicy::PinGeneration,
        Some(other) => {
            return HttpReply::json(
                400,
                "Bad Request",
                &serde_json::json!({"error": format!("unsupported replace_policy {other:?}")}),
            );
        }
    };
    let explicit_expected_gen = parsed_json
        .and_then(|v| v.get("expected_generation"))
        .and_then(|v| v.as_u64());
    let explicit_key = parsed_json
        .and_then(|v| v.get("idempotency_key").or_else(|| v.get("upload_id")))
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let ops_snap = match port.read_operational() {
        Ok(o) => o,
        Err(e) => {
            return HttpReply::json(
                500,
                "Internal Server Error",
                &serde_json::json!({"error": e}),
            )
        }
    };
    if ops_snap.deleted_collections.contains(cid) {
        return HttpReply::json(
            409,
            "Conflict",
            &serde_json::json!({"error": format!("collection {cid:?} has been deleted")}),
        );
    }

    // Reject ambiguous cross-collection overwrites unless policy explicitly allows replacement.
    for (other_cid, entries) in &ops_snap.collection_memberships {
        if other_cid == cid {
            continue;
        }
        if let Some(existing) = entries.get(&doc_id) {
            if existing.policy == CollectionPinPolicy::PinGeneration
                || policy != CollectionPinPolicy::FollowApprovedReplacement
            {
                return HttpReply::json(
                    409,
                    "Conflict",
                    &serde_json::json!({
                        "error": format!(
                            "cross_collection_overwrite_rejected: doc {doc_id:?} belongs to collection {other_cid:?} at generation {} (policy {:?})",
                            existing.pinned_generation, existing.policy
                        )
                    }),
                );
            }
        }
    }
    for (other_cid, legacy_set) in &ops_snap.collections {
        if other_cid == cid {
            continue;
        }
        if legacy_set.contains(&doc_id)
            && !ops_snap
                .collection_memberships
                .get(other_cid)
                .is_some_and(|m| m.contains_key(&doc_id))
            && policy != CollectionPinPolicy::FollowApprovedReplacement
        {
            return HttpReply::json(
                409,
                "Conflict",
                &serde_json::json!({
                    "error": format!(
                        "ambiguous_cross_collection_overwrite: doc {doc_id:?} belongs to legacy collection {other_cid:?}"
                    )
                }),
            );
        }
    }

    let part_key = port.workspace().partition().canonical_id();
    let meta_canonical = serde_json::to_string(&meta_json).unwrap_or_else(|_| "{}".into());
    let (active_gen, expected_doc_digest_for_gen) = {
        let view = port.read_view();
        let docs_guard = state.docs.lock().unwrap_or_else(|e| e.into_inner());
        let reader = docs_guard.read_scoped(&view);
        if reader.is_forgotten(&doc_id) {
            return HttpReply::json(
                409,
                "Conflict",
                &serde_json::json!({"error": format!("document {doc_id:?} is forgotten (tombstone active)")}),
            );
        }
        let ag = reader.active_generation(&doc_id);
        let exp_pred = if let Some(req_exp) = explicit_expected_gen {
            if ag != Some(req_exp) && !(req_exp == 0 && ag.is_none()) {
                return HttpReply::json(
                    409,
                    "Conflict",
                    &serde_json::json!({"error": format!("expected_generation mismatch: expected {req_exp}, active {ag:?}")}),
                );
            }
            if req_exp == 0 {
                None
            } else {
                Some(req_exp)
            }
        } else {
            ag
        };
        let intended = exp_pred.unwrap_or(0).saturating_add(1);
        let cdig = reader.expected_doc_digest(&doc_id, intended, &spans, &[]);
        (exp_pred, (intended, cdig))
    };
    let (intended_generation, content_digest) = expected_doc_digest_for_gen;
    let span_digest = canonical_upload_digest(
        &doc_id,
        cid,
        intended_generation,
        &spans,
        &[],
        policy,
        &meta_canonical,
    );
    let upload_id = if let Some(k) = explicit_key {
        let h = blake3::hash(format!("{part_key}|{cid}|{doc_id}|{k}").as_bytes()).to_hex();
        format!("upl_{}", &h[..24])
    } else {
        let h = blake3::hash(
            format!("{part_key}|{cid}|{doc_id}|{intended_generation}|{span_digest}").as_bytes(),
        )
        .to_hex();
        format!("upl_{}", &h[..24])
    };

    // Exact retry check against committed membership BEFORE mutating anything!
    if let Some(committed) = ops_snap
        .collection_memberships
        .get(cid)
        .and_then(|m| m.get(&doc_id))
    {
        if committed.upload_id == upload_id {
            let mut body_check_dig = span_digest.clone();
            if explicit_key.is_some() {
                body_check_dig = canonical_upload_digest(
                    &doc_id,
                    cid,
                    committed.pinned_generation,
                    &spans,
                    &[],
                    policy,
                    &meta_canonical,
                );
            }
            if committed.canonical_digest != body_check_dig {
                return HttpReply::json(
                    409,
                    "Conflict",
                    &serde_json::json!({"error": "upload_id reused with different payload"}),
                );
            }
            return HttpReply::json(
                200,
                "OK",
                &serde_json::json!({
                    "collection_id": cid,
                    "doc_id": doc_id,
                    "upload_id": upload_id,
                    "generation": committed.pinned_generation,
                    "replayed": true,
                    "extraction": meta_json,
                }),
            );
        }
    }

    // Step 1: CAS-reserve scoped immutable upload_id before document publication.
    let prep = crate::state_persist::PendingCollectionUpload {
        upload_id: upload_id.clone(),
        doc_id: doc_id.clone(),
        collection_id: cid.to_string(),
        expected_predecessor_gen: active_gen,
        intended_generation,
        span_digest: span_digest.clone(),
        content_digest: content_digest.clone(),
        phase: CollectionUploadPhase::Prepared,
        policy,
        last_error: None,
        prepared_at_ms: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_millis() as u64),
    };
    let uid_c = upload_id.clone();
    let cid_chk = cid.to_string();
    let doc_chk = doc_id.clone();
    let dig_chk = span_digest.clone();
    let prep_res = port.mutate_operational_or_noop(move |ops| {
        if let Some(existing) = ops.pending_collection_uploads.get(&uid_c) {
            if existing.span_digest != dig_chk
                || existing.collection_id != cid_chk
                || existing.doc_id != doc_chk
            {
                return Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit(Err(
                    "upload_id conflict with existing pending upload".to_string(),
                )));
            }
            return Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit(Ok(())));
        }
        if let Some(conflicting) = ops.pending_collection_uploads.values().find(|p| {
            p.collection_id == cid_chk
                && p.doc_id == doc_chk
                && matches!(
                    p.phase,
                    CollectionUploadPhase::Prepared | CollectionUploadPhase::ContentPublished
                )
        }) {
            return Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit(Err(
                format!(
                    "pending upload conflict: {} already active for ({cid_chk}, {doc_chk})",
                    conflicting.upload_id
                ),
            )));
        }
        ops.pending_collection_uploads.insert(uid_c, prep);
        Ok(hbllm_hcir_kernel::TxOutcome::Commit(Ok(())))
    });
    match prep_res {
        Ok(Ok(())) => {}
        Ok(Err(msg)) => {
            return HttpReply::json(409, "Conflict", &serde_json::json!({"error": msg}));
        }
        Err(e) => {
            return HttpReply::json(
                500,
                "Internal Server Error",
                &serde_json::json!({"error": e}),
            );
        }
    }
    #[cfg(feature = "failpoints")]
    if stop_at == Some(CollectionUploadStop::AfterPrepare) {
        return HttpReply::json(
            503,
            "Service Unavailable",
            &serde_json::json!({"error": "interrupted_after_prepare", "upload_id": upload_id}),
        );
    }

    // Step 2: publish document spans at intended_generation (or verify exact existing receipt).
    let already_published = {
        let view = port.read_view();
        let docs_guard = state.docs.lock().unwrap_or_else(|e| e.into_inner());
        let reader = docs_guard.read_scoped(&view);
        reader
            .read_pinned(&doc_id, intended_generation)
            .is_some_and(|p| p.generation == intended_generation && p.digest == content_digest)
    };
    let gen = if already_published {
        intended_generation
    } else {
        let mut docs_guard = state.docs.lock().unwrap_or_else(|e| e.into_inner());
        let mut scoped = docs_guard.scoped(port.workspace());
        match scoped.publish(&doc_id, active_gen, spans, vec![], None) {
            Ok(g) => g,
            Err(e) => {
                let maybe_written = scoped
                    .read_pinned(&doc_id, intended_generation)
                    .is_some_and(|p| {
                        p.generation == intended_generation && p.digest == content_digest
                    });
                drop(docs_guard);
                if maybe_written {
                    let uid_u = upload_id.clone();
                    let dig_u = span_digest.clone();
                    let err_s = e.clone();
                    let _ = port.mutate_operational(move |ops| {
                        if let Some(cur) = ops.pending_collection_uploads.get_mut(&uid_u) {
                            if cur.upload_id == uid_u && cur.span_digest == dig_u {
                                cur.phase = CollectionUploadPhase::ContentPublished;
                                cur.last_error = Some(err_s);
                            }
                        }
                        Ok(())
                    });
                    return HttpReply::json(
                        503,
                        "Service Unavailable",
                        &serde_json::json!({"error": format!("publish uncertain; pending preserved: {e}"), "upload_id": upload_id}),
                    );
                }
                let uid_rm = upload_id.clone();
                let dig_rm = span_digest.clone();
                let _ = port.mutate_operational(move |ops| {
                    if ops
                        .pending_collection_uploads
                        .get(&uid_rm)
                        .is_some_and(|cur| cur.upload_id == uid_rm && cur.span_digest == dig_rm)
                    {
                        ops.pending_collection_uploads.remove(&uid_rm);
                    }
                    Ok(())
                });
                return HttpReply::json(409, "Conflict", &serde_json::json!({"error": e}));
            }
        }
    };
    if gen != intended_generation {
        let uid_cf = upload_id.clone();
        let dig_cf = span_digest.clone();
        let msg = format!("published generation {gen} != intended {intended_generation}");
        let msg_c = msg.clone();
        let _ = port.mutate_operational(move |ops| {
            if let Some(cur) = ops.pending_collection_uploads.get_mut(&uid_cf) {
                if cur.upload_id == uid_cf && cur.span_digest == dig_cf {
                    cur.phase = CollectionUploadPhase::ConflictUnresolved;
                    cur.last_error = Some(msg_c);
                }
            }
            Ok(())
        });
        return HttpReply::json(409, "Conflict", &serde_json::json!({"error": msg}));
    }
    #[cfg(feature = "failpoints")]
    if stop_at == Some(CollectionUploadStop::AfterContentWrite) {
        return HttpReply::json(
            503,
            "Service Unavailable",
            &serde_json::json!({"error": "interrupted_after_content_write", "upload_id": upload_id, "generation": gen}),
        );
    }

    // Mark durable ContentPublished phase before final membership swap.
    {
        let uid_p = upload_id.clone();
        let dig_p = span_digest.clone();
        if let Err(e) = port.mutate_operational(move |ops| {
            if let Some(cur) = ops.pending_collection_uploads.get_mut(&uid_p) {
                if cur.upload_id == uid_p && cur.span_digest == dig_p {
                    cur.phase = CollectionUploadPhase::ContentPublished;
                }
            }
            Ok(())
        }) {
            return HttpReply::json(
                500,
                "Internal Server Error",
                &serde_json::json!({"error": e, "upload_id": upload_id}),
            );
        }
    }
    #[cfg(feature = "failpoints")]
    if stop_at == Some(CollectionUploadStop::AfterPublish) {
        return HttpReply::json(
            503,
            "Service Unavailable",
            &serde_json::json!({"error": "interrupted_after_publish", "upload_id": upload_id, "generation": gen}),
        );
    }

    // Step 3: atomically commit generation-pinned membership & clear ONLY the matching upload_id.
    // Hold `state.docs` lock continuously across the `is_forgotten` check AND the operational
    // commit so a concurrent `forget` cannot interleave and resurrect a forgotten document!
    let cid_s = cid.to_string();
    let doc_id_s = doc_id.clone();
    let uid_fin = upload_id.clone();
    let dig_fin = span_digest.clone();
    let cdig_fin = content_digest.clone();
    let step3_docs = state.docs.lock().unwrap_or_else(|e| e.into_inner());
    let step3_forgotten = step3_docs
        .read_scoped(&port.read_view())
        .is_forgotten(&doc_id);
    if step3_forgotten {
        let uid_fg = upload_id.clone();
        let dig_fg = span_digest.clone();
        let _ = port.mutate_operational(move |ops| {
            if let Some(cur) = ops.pending_collection_uploads.get_mut(&uid_fg) {
                if cur.upload_id == uid_fg && cur.span_digest == dig_fg {
                    cur.phase = CollectionUploadPhase::ConflictUnresolved;
                    cur.last_error = Some("target document was forgotten before commit".into());
                }
            }
            Ok(())
        });
        drop(step3_docs);
        return HttpReply::json(
            409,
            "Conflict",
            &serde_json::json!({"error": "target document was forgotten before commit", "upload_id": upload_id}),
        );
    }
    if let Err(e) = port.mutate_operational(move |ops| {
        if ops.deleted_collections.contains(&cid_s) {
            return Err(format!("collection {cid_s:?} was deleted before commit"));
        }
        ops.collection_memberships
            .entry(cid_s.clone())
            .or_default()
            .insert(
                doc_id_s.clone(),
                CollectionMembershipEntry {
                    doc_id: doc_id_s.clone(),
                    pinned_generation: gen,
                    upload_id: uid_fin.clone(),
                    canonical_digest: dig_fin.clone(),
                    content_digest: cdig_fin,
                    policy,
                },
            );
        ops.collections.entry(cid_s).or_default().insert(doc_id_s);
        if ops
            .pending_collection_uploads
            .get(&uid_fin)
            .is_some_and(|cur| cur.upload_id == uid_fin && cur.span_digest == dig_fin)
        {
            ops.pending_collection_uploads.remove(&uid_fin);
        }
        Ok(())
    }) {
        drop(step3_docs);
        return HttpReply::json(
            500,
            "Internal Server Error",
            &serde_json::json!({"error": e, "upload_id": upload_id}),
        );
    }
    drop(step3_docs);
    #[cfg(feature = "failpoints")]
    if matches!(
        stop_at,
        Some(CollectionUploadStop::AfterMembershipCommit | CollectionUploadStop::BeforeAck)
    ) {
        return HttpReply::json(
            503,
            "Service Unavailable",
            &serde_json::json!({"error": "interrupted_after_membership_commit", "upload_id": upload_id, "generation": gen}),
        );
    }
    HttpReply::json(
        200,
        "OK",
        &serde_json::json!({
            "collection_id": cid,
            "doc_id": doc_id,
            "upload_id": upload_id,
            "generation": gen,
            "policy": policy,
            "extraction": meta_json,
        }),
    )
}

/// Exact generation- & digest-verified collection upload reconciliation (`S2`).
///
/// Guarantees:
/// - Never guesses target versions from `pin_active(&doc_id)`.
/// - Leaves legacy prepares lacking `upload_id`/`intended_generation`/`content_digest`
///   untouched as `UnresolvedLegacy`.
/// - Compares persisted `AtomicDocumentStore::read_pinned(doc_id, intended_generation)`
///   against the prepare's exact `content_digest` and verifies collection survival.
/// - Performs CAS removal keyed strictly by `(pending_key, upload_id, span_digest)` so a
///   stale worker can never erase a newer prepare.
pub fn reconcile_collection_uploads(
    state: &NodeServerState,
    grant: &VerifiedGrant,
) -> Result<CollectionRecoveryReport, String> {
    let mut port = state.open_workspace_for_grant(grant)?;
    let ops_snap = port.read_operational()?;
    if ops_snap.pending_collection_uploads.is_empty() {
        return Ok(CollectionRecoveryReport::default());
    }
    let mut report = CollectionRecoveryReport::default();
    for (pending_key, prep) in ops_snap.pending_collection_uploads {
        // Legacy or incomplete prepare record: preserve as unresolved, never guess!
        if prep.upload_id.is_empty()
            || prep.intended_generation == 0
            || prep.content_digest.is_empty()
            || prep.span_digest.is_empty()
        {
            let pk = pending_key.clone();
            port.mutate_operational_or_noop(move |ops| {
                let Some(cur) = ops.pending_collection_uploads.get_mut(&pk) else {
                    return Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit(()));
                };
                if cur.phase == CollectionUploadPhase::UnresolvedLegacy {
                    return Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit(()));
                }
                if cur.upload_id.is_empty() && cur.span_digest == prep.span_digest {
                    cur.phase = CollectionUploadPhase::UnresolvedLegacy;
                    cur.last_error = Some(
                        "legacy prepare lacks upload_id/intended_generation/content_digest".into(),
                    );
                    return Ok(hbllm_hcir_kernel::TxOutcome::Commit(()));
                }
                Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit(()))
            })?;
            report.unresolved += 1;
            report
                .conflicts
                .push(format!("{pending_key}: unresolved_legacy_prepare"));
            continue;
        }

        // Hold `state.docs` lock continuously across the receipt/erasure check AND the
        // operational membership commit so a concurrent `forget` cannot interleave and
        // resurrect a forgotten document into collection listings or search!
        let docs_guard = state.docs.lock().unwrap_or_else(|e| e.into_inner());
        let (receipt_matches, active_gen, is_forgotten) = {
            let rv = port.read_view();
            let scoped = docs_guard.read_scoped(&rv);
            let forgotten = scoped.is_forgotten(&prep.doc_id);
            let active = scoped.active_generation(&prep.doc_id);
            let matched = !forgotten
                && scoped
                    .read_pinned(&prep.doc_id, prep.intended_generation)
                    .is_some_and(|p| {
                        p.generation == prep.intended_generation && p.digest == prep.content_digest
                    });
            (matched, active, forgotten)
        };

        let pk = pending_key.clone();
        let prep_c = prep.clone();
        let outcome = port.mutate_operational_or_noop(move |ops| {
            // CAS guard: ensure stale recovery worker never touches a newer prepare!
            let Some(cur) = ops.pending_collection_uploads.get(&pk).cloned() else {
                return Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit("stale"));
            };
            if cur.upload_id != prep_c.upload_id || cur.span_digest != prep_c.span_digest {
                return Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit("stale"));
            }
            if is_forgotten || ops.deleted_collections.contains(&prep_c.collection_id) {
                if cur.phase == CollectionUploadPhase::ConflictUnresolved {
                    return Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit(
                        "unresolved",
                    ));
                }
                if let Some(m) = ops.pending_collection_uploads.get_mut(&pk) {
                    m.phase = CollectionUploadPhase::ConflictUnresolved;
                    m.last_error = Some(if is_forgotten {
                        "target document is forgotten".into()
                    } else {
                        "target collection was deleted".into()
                    });
                }
                return Ok(hbllm_hcir_kernel::TxOutcome::Commit("conflict"));
            }
            if let Some(existing) = ops
                .collection_memberships
                .get(&prep_c.collection_id)
                .and_then(|m| m.get(&prep_c.doc_id))
            {
                if existing.upload_id == prep_c.upload_id
                    && existing.pinned_generation == prep_c.intended_generation
                    && existing.content_digest == prep_c.content_digest
                {
                    ops.pending_collection_uploads.remove(&pk);
                    return Ok(hbllm_hcir_kernel::TxOutcome::Commit("already_committed"));
                }
                if existing.pinned_generation >= prep_c.intended_generation {
                    if cur.phase == CollectionUploadPhase::ConflictUnresolved {
                        return Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit(
                            "unresolved",
                        ));
                    }
                    if let Some(m) = ops.pending_collection_uploads.get_mut(&pk) {
                        m.phase = CollectionUploadPhase::ConflictUnresolved;
                        m.last_error = Some(format!(
                            "collection already committed generation {} >= intended {}",
                            existing.pinned_generation, prep_c.intended_generation
                        ));
                    }
                    return Ok(hbllm_hcir_kernel::TxOutcome::Commit("conflict"));
                }
            }
            if receipt_matches {
                // Reject cross-collection overwrite of a pinned doc during recovery too.
                let cross_pinned = ops.collection_memberships.iter().any(|(ocid, entries)| {
                    ocid != &prep_c.collection_id
                        && entries.get(&prep_c.doc_id).is_some_and(|e| {
                            e.policy == CollectionPinPolicy::PinGeneration
                                || prep_c.policy != CollectionPinPolicy::FollowApprovedReplacement
                        })
                });
                if cross_pinned {
                    if let Some(m) = ops.pending_collection_uploads.get_mut(&pk) {
                        m.phase = CollectionUploadPhase::ConflictUnresolved;
                        m.last_error =
                            Some("cross-collection pin conflict during recovery".into());
                    }
                    return Ok(hbllm_hcir_kernel::TxOutcome::Commit("conflict"));
                }
                ops.collection_memberships
                    .entry(prep_c.collection_id.clone())
                    .or_default()
                    .insert(
                        prep_c.doc_id.clone(),
                        CollectionMembershipEntry {
                            doc_id: prep_c.doc_id.clone(),
                            pinned_generation: prep_c.intended_generation,
                            upload_id: prep_c.upload_id.clone(),
                            canonical_digest: prep_c.span_digest.clone(),
                            content_digest: prep_c.content_digest.clone(),
                            policy: prep_c.policy,
                        },
                    );
                ops.collections
                    .entry(prep_c.collection_id)
                    .or_default()
                    .insert(prep_c.doc_id);
                ops.pending_collection_uploads.remove(&pk);
                return Ok(hbllm_hcir_kernel::TxOutcome::Commit("recovered"));
            }
            if active_gen.is_some_and(|ag| ag >= prep_c.intended_generation) {
                if cur.phase == CollectionUploadPhase::ConflictUnresolved {
                    return Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit(
                        "unresolved",
                    ));
                }
                if let Some(m) = ops.pending_collection_uploads.get_mut(&pk) {
                    m.phase = CollectionUploadPhase::ConflictUnresolved;
                    m.last_error = Some(format!(
                        "active generation {active_gen:?} occupies/passes intended {} with different digest",
                        prep_c.intended_generation
                    ));
                }
                return Ok(hbllm_hcir_kernel::TxOutcome::Commit("conflict"));
            }
            // Content for intended_generation was never published: keep unresolved, never attach older gen!
            Ok(hbllm_hcir_kernel::TxOutcome::ReturnWithoutCommit(
                "unresolved",
            ))
        })?;
        drop(docs_guard);
        match outcome {
            "recovered" => report.recovered += 1,
            "already_committed" => {}
            "stale" => report.skipped_stale += 1,
            "conflict" => {
                report.unresolved += 1;
                report
                    .conflicts
                    .push(format!("{}: recovery_conflict", prep.upload_id));
            }
            _ => report.unresolved += 1,
        }
    }
    Ok(report)
}

/// Recover interrupted collection uploads (`P0.2`/`S2`), returning the count of newly attached
/// verified generations while preserving unresolved/legacy/conflicting prepares intact.
pub fn recover_pending_collection_uploads(
    state: &NodeServerState,
    grant: &VerifiedGrant,
) -> Result<usize, String> {
    Ok(reconcile_collection_uploads(state, grant)?.recovered)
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
