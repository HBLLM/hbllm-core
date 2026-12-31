//! Domain-agnostic, language-blind cognitive proposal and receipt-verified outcome API.
//!
//! Upholds `hbllm/AGENTS.md` Invariants #7 & #9: Layer-0 stays strictly task-agnostic,
//! ontology-blind, and language-blind (zero domain keywords, zero locale hacks, zero
//! prompt-injection regex rules). Proposals are read-only, bounded by caller-supplied
//! compute budgets and backpressure limits, and never mutate durable workspace state
//! (`state_mutated: false`).

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::sync::atomic::Ordering;
use std::time::Instant;

use hbllm_hcir_codec::{lower_to_meaning_ir, tokenize_with_spans};
use hbllm_hcir_kernel::TxOutcome;
use hbllm_hcir_vm::{BranchMode, CognitiveMode, CognitiveStatus};
use hbllm_semantic_search::NativeHybridSpanIndex;
use serde::{Deserialize, Serialize};

use crate::auth::{require_permission, OperationPermission, VerifiedGrant};
use crate::hcir_handlers::HttpReply;
use crate::server::NodeServerState;
use crate::state_persist::VerifiedOutcomeRecord;

pub const PROTOCOL_VERSION: &str = "1.0";
pub const ENGINE_ID: &str = "pure-hcir-rust";

const DEFAULT_WALL_MS: u64 = 1500;
const MAX_WALL_MS: u64 = 10_000;
const DEFAULT_MAX_STEPS: u64 = 150;
const MAX_STEPS_CEILING: u64 = 10_000;
const DEFAULT_MAX_OUTPUT_BYTES: usize = 8192;
const MAX_OUTPUT_BYTES_CEILING: usize = 262_144;
const MIN_OUTPUT_BYTES: usize = 64;
const MAX_IDEM_CACHE_ENTRIES: usize = 1024;
const MAX_DOC_HITS: usize = 4;
const MAX_HISTORY_TURNS: usize = 16;
const MAX_HISTORY_CONTENT_BYTES: usize = 1000;

fn truncate_utf8(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn parse_history(val: Option<&serde_json::Value>) -> Vec<(String, String)> {
    let Some(arr) = val.and_then(|v| v.as_array()) else {
        return Vec::new();
    };
    let mut parsed: Vec<(String, String)> = Vec::new();
    for item in arr {
        let Some(role_raw) = item.get("role").and_then(|v| v.as_str()) else {
            continue;
        };
        let role = match role_raw.trim().to_ascii_lowercase().as_str() {
            "user" | "visitor" => "user",
            "assistant" => "assistant",
            _ => continue,
        };
        let Some(content_raw) = item.get("content").and_then(|v| v.as_str()) else {
            continue;
        };
        let trimmed = content_raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let bounded = truncate_utf8(trimmed, MAX_HISTORY_CONTENT_BYTES);
        parsed.push((role.to_string(), bounded.to_string()));
    }
    if parsed.len() > MAX_HISTORY_TURNS {
        let start = parsed.len() - MAX_HISTORY_TURNS;
        parsed.drain(0..start);
    }
    parsed
}

#[derive(Clone, Debug)]
struct CachedProposal {
    payload_digest: String,
    response: serde_json::Value,
}

/// Bounded in-memory idempotency cache keyed strictly by `(partition_key, request_id)` so
/// read-only cognitive proposals never perform durable disk writes.
#[derive(Clone, Debug, Default)]
pub struct ProposalIdemCache {
    entries: HashMap<(String, String), CachedProposal>,
    order: VecDeque<(String, String)>,
}

impl ProposalIdemCache {
    pub fn get(&self, partition_key: &str, request_id: &str) -> Option<(&str, &serde_json::Value)> {
        let entry = self
            .entries
            .get(&(partition_key.to_string(), request_id.to_string()))?;
        Some((&entry.payload_digest, &entry.response))
    }

    pub fn insert(
        &mut self,
        partition_key: String,
        request_id: String,
        digest: String,
        resp: serde_json::Value,
    ) {
        let key = (partition_key, request_id);
        if self.entries.contains_key(&key) {
            self.order.retain(|k| k != &key);
        } else if self.entries.len() >= MAX_IDEM_CACHE_ENTRIES {
            if let Some(evicted) = self.order.pop_front() {
                self.entries.remove(&evicted);
            }
        }
        self.order.push_back(key.clone());
        self.entries.insert(
            key,
            CachedProposal {
                payload_digest: digest,
                response: resp,
            },
        );
    }
}

struct ProposalSlotGuard<'a> {
    counter: &'a std::sync::atomic::AtomicUsize,
}

impl<'a> ProposalSlotGuard<'a> {
    fn try_acquire(counter: &'a std::sync::atomic::AtomicUsize, limit: usize) -> Option<Self> {
        loop {
            let cur = counter.load(Ordering::Relaxed);
            if cur >= limit {
                return None;
            }
            if counter
                .compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                return Some(Self { counter });
            }
        }
    }
}

impl Drop for ProposalSlotGuard<'_> {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CandidateRole {
    Primary,
    Fallback,
    Abstain,
}

#[derive(Clone, Debug)]
struct ActionCandidate {
    id: String,
    role: CandidateRole,
    description: Option<String>,
    output_field: String,
    static_arguments: serde_json::Map<String, serde_json::Value>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct EvidenceItem {
    id: String,
    content: String,
    surface_form: Option<String>,
    attributes: Option<serde_json::Value>,
    revision: Option<u64>,
    confidence: Option<f64>,
}

fn canonical_partition_key(grant: &VerifiedGrant) -> String {
    let k = grant.key();
    format!(
        "{}:{}:{}:{}:{}:{}",
        k.tenant_id.len(),
        k.tenant_id,
        k.workspace_id.len(),
        k.workspace_id,
        k.principal_id.len(),
        k.principal_id
    )
}

fn unix_ms_to_iso_utc(ms: u64) -> String {
    let total_secs = ms / 1000;
    let secs_of_day = total_secs % 86_400;
    let hour = secs_of_day / 3600;
    let minute = (secs_of_day % 3600) / 60;
    let second = secs_of_day % 60;

    let z = (total_secs / 86_400) as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let mut y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    if m <= 2 {
        y += 1;
    }
    format!("{y:04}-{m:02}-{d:02}T{hour:02}:{minute:02}:{second:02}Z")
}

fn is_valid_hex64(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

fn is_valid_disposition(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 64
        && s.bytes().all(|b| {
            b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'_' | b'.' | b'-')
        })
}

fn parse_budget(val: Option<&serde_json::Value>) -> (u64, u64, usize) {
    let obj = val.and_then(|v| v.as_object());
    let wall_ms = obj
        .and_then(|m| m.get("wall_ms"))
        .and_then(|x| x.as_u64())
        .unwrap_or(DEFAULT_WALL_MS)
        .min(MAX_WALL_MS);
    let max_steps = obj
        .and_then(|m| m.get("max_steps"))
        .and_then(|x| x.as_u64())
        .unwrap_or(DEFAULT_MAX_STEPS)
        .min(MAX_STEPS_CEILING);
    let max_output_bytes = obj
        .and_then(|m| m.get("max_output_bytes"))
        .and_then(|x| x.as_u64())
        .map(|n| (n as usize).min(MAX_OUTPUT_BYTES_CEILING))
        .unwrap_or(DEFAULT_MAX_OUTPUT_BYTES);
    (wall_ms, max_steps, max_output_bytes)
}

fn normalized_word_set(text: &str) -> BTreeSet<String> {
    let toks = tokenize_with_spans(text);
    let mut set: BTreeSet<String> = toks
        .iter()
        .filter(|t| t.is_word && !t.normalized.is_empty())
        .map(|t| t.normalized.clone())
        .collect();
    // Language-blind hyphen join (e.g. "Wi-Fi" -> "wifi", "check-in" -> "checkin")
    // so compound concepts match seamlessly across hyphenated and joined spellings.
    for w in toks.windows(3) {
        if w[0].is_word
            && w[1].surface == "-"
            && w[2].is_word
            && w[0].byte_end == w[1].byte_start
            && w[1].byte_end == w[2].byte_start
        {
            set.insert(format!("{}{}", w[0].normalized, w[2].normalized));
        }
    }
    set
}

fn compute_request_digest(payload: &serde_json::Value) -> String {
    let mut h = blake3::Hasher::new();
    for field in [
        "protocol_version",
        "stimulus",
        "language_tag",
        "evidence",
        "include_workspace_documents",
        "document_ids",
        "candidates",
        "budget",
    ] {
        h.update(field.as_bytes());
        h.update(&[0u8]);
        let canon = payload
            .get(field)
            .map(|v| serde_json::to_string(v).unwrap_or_default())
            .unwrap_or_default();
        h.update(&(canon.len() as u64).to_le_bytes());
        h.update(canon.as_bytes());
    }
    // Hash optional multi-turn fields only when supplied so single-turn digests remain stable.
    for opt_field in ["conversation_id", "history"] {
        if let Some(v) = payload.get(opt_field) {
            h.update(opt_field.as_bytes());
            h.update(&[0u8]);
            let canon = serde_json::to_string(v).unwrap_or_default();
            h.update(&(canon.len() as u64).to_le_bytes());
            h.update(canon.as_bytes());
        }
    }
    h.finalize().to_hex().to_string()
}

fn build_action_json(
    candidate: &ActionCandidate,
    output_text: Option<&str>,
    attributes: Option<&serde_json::Value>,
) -> serde_json::Value {
    let mut args = candidate.static_arguments.clone();
    if let Some(text) = output_text {
        args.insert(candidate.output_field.clone(), serde_json::json!(text));
    }
    let mut action = serde_json::json!({
        "action_id": candidate.id,
        "arguments": args,
    });
    if let Some(attrs) = attributes {
        if !attrs.is_null() {
            action["attributes"] = attrs.clone();
        }
    }
    action
}

fn pick_fallback_candidate(candidates: &[ActionCandidate]) -> Option<&ActionCandidate> {
    candidates
        .iter()
        .find(|c| matches!(c.role, CandidateRole::Fallback | CandidateRole::Abstain))
}

fn rank_texts_ephemeral(
    query: &str,
    items: &[(String, String)],
    max_steps: u64,
    started: &Instant,
    wall_budget_ms: u64,
    steps: &mut u64,
) -> Result<Vec<(f64, usize)>, ()> {
    let mut idx = NativeHybridSpanIndex::new();
    for (pos, (id, text)) in items.iter().enumerate() {
        *steps = steps.saturating_add(1);
        if *steps > max_steps || (started.elapsed().as_millis() as u64) > wall_budget_ms {
            return Err(());
        }
        idx.upsert_span(
            "ctx".to_string(),
            id.clone(),
            id.clone(),
            pos,
            text.clone(),
            vec![],
            vec![],
            None,
        );
    }
    let hits = idx.query("ctx", query, items.len().clamp(1, 4), None, None, None);
    let q_toks = normalized_word_set(query);
    let mut scored: Vec<(f64, usize)> = Vec::with_capacity(items.len());
    for (pos, (id, text)) in items.iter().enumerate() {
        let mut sc = 0.0f64;
        for h in &hits {
            if h.0 == *id {
                sc = sc.max(h.3.max(0.0));
            }
        }
        if !q_toks.is_empty() {
            let t_toks = normalized_word_set(text);
            let overlap = q_toks.intersection(&t_toks).count();
            if overlap > 0 {
                sc += overlap as f64 / q_toks.len() as f64;
            }
        }
        scored.push((sc, pos));
    }
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    Ok(scored)
}

#[allow(clippy::too_many_arguments)]
fn make_envelope(
    request_id: &str,
    status: &str,
    confidence: Option<f64>,
    selected_action: serde_json::Value,
    supporting_evidence: Vec<String>,
    diagnostics: Vec<&str>,
    missing_inputs: Vec<&str>,
    requires_verification: bool,
    meaning: &serde_json::Value,
    observed_revisions: &BTreeMap<String, u64>,
    wall_ms: u64,
    steps: u64,
) -> serde_json::Value {
    let conf_val = match confidence {
        Some(c) if c.is_finite() && (0.0..=1.0).contains(&c) => serde_json::json!(c),
        _ => serde_json::Value::Null,
    };
    let rev_val: serde_json::Map<String, serde_json::Value> = observed_revisions
        .iter()
        .map(|(k, v)| (k.clone(), serde_json::json!(v)))
        .collect();
    serde_json::json!({
        "protocol_version": PROTOCOL_VERSION,
        "request_id": request_id,
        "status": status,
        "engine": ENGINE_ID,
        "confidence": conf_val,
        "selected_action": selected_action,
        "supporting_evidence": supporting_evidence,
        "diagnostics": diagnostics,
        "missing_inputs": missing_inputs,
        "requires_verification": requires_verification,
        "stale_evidence": status == "stale_evidence",
        "state_mutated": false,
        "meaning": meaning,
        "observed_revisions": rev_val,
        "telemetry": {
            "wall_ms": wall_ms,
            "steps": steps,
            "external_tokens": 0
        }
    })
}

/// Authenticated, non-sensitive runtime health and cognitive pool telemetry (`GET /v1/health`).
pub fn handle_v1_health(state: &NodeServerState, grant: &VerifiedGrant) -> HttpReply {
    if let Err(e) = require_permission(grant, OperationPermission::StateRead) {
        return HttpReply::json(403, "Forbidden", &serde_json::json!({"error": e}));
    }
    let inflight = state.inflight_proposals.load(Ordering::Relaxed);
    let pack_info = state
        .language_pack
        .as_ref()
        .map(|p| p.summary())
        .unwrap_or(serde_json::Value::Null);
    HttpReply::json(
        200,
        "OK",
        &serde_json::json!({
            "status": "ok",
            "runtime": "hbllm-node",
            "build_sha": env!("HBLLM_BUILD_SHA"),
            "abi_version": "1.0.0",
            "protocol_version": PROTOCOL_VERSION,
            "mode": "native_only",
            "python_required": false,
            "llm_dependency": "none",
            "language_pack": pack_info,
            "pool": {
                "inflight_proposals": inflight,
                "max_inflight_proposals": state.max_inflight_proposals
            }
        }),
    )
}

/// Read-only epistemic grounding and candidate action proposal (`POST /v1/cognition/propose`
/// and `POST /v1/tasks/propose`).
pub fn handle_cognition_propose(
    state: &NodeServerState,
    grant: &VerifiedGrant,
    payload: &serde_json::Value,
    now_ms: u64,
) -> HttpReply {
    // Preserve internal `planning.expand` capability call when caller passes goal/steps
    // without the cognition proposal envelope fields.
    if payload.get("protocol_version").is_none()
        && payload.get("candidates").is_none()
        && (payload.get("goal").is_some() || payload.get("steps").is_some())
    {
        let out = state.execute_capability(
            grant,
            "planning.expand",
            BranchMode::Live,
            CognitiveMode::Propose,
            payload,
        );
        let code = if out.status == CognitiveStatus::Denied {
            403
        } else {
            200
        };
        return HttpReply::json(code, "OK", &serde_json::to_value(out).unwrap_or_default());
    }

    if state.verify_grant_live(grant, now_ms).is_err() {
        return HttpReply::json(
            401,
            "Unauthorized",
            &serde_json::json!({"error": "grant expired or revoked"}),
        );
    }
    if let Err(e) = require_permission(grant, OperationPermission::TurnExecute) {
        return HttpReply::json(403, "Forbidden", &serde_json::json!({"error": e}));
    }

    let Some(_slot) =
        ProposalSlotGuard::try_acquire(&state.inflight_proposals, state.max_inflight_proposals)
    else {
        return HttpReply::json(
            429,
            "Too Many Requests",
            &serde_json::json!({"error": "proposal_backpressure_exceeded"}),
        );
    };

    // Strict partition match against the verified grant (no magic wildcard IDs).
    if let Some(body_tid) = payload.get("tenant_id").and_then(|v| v.as_str()) {
        if !body_tid.is_empty() && body_tid != grant.key().tenant_id {
            return HttpReply::json(
                403,
                "Forbidden",
                &serde_json::json!({"error": "tenant_id mismatch with verified grant"}),
            );
        }
    }
    if let Some(body_ws) = payload.get("workspace_id").and_then(|v| v.as_str()) {
        if !body_ws.is_empty() && body_ws != grant.key().workspace_id {
            return HttpReply::json(
                403,
                "Forbidden",
                &serde_json::json!({"error": "workspace_id mismatch with verified grant"}),
            );
        }
    }

    let Some(pv) = payload.get("protocol_version").and_then(|v| v.as_str()) else {
        return HttpReply::json(
            422,
            "Unprocessable Entity",
            &serde_json::json!({"error": "protocol_version '1.0' is required"}),
        );
    };
    if pv != PROTOCOL_VERSION {
        return HttpReply::json(
            422,
            "Unprocessable Entity",
            &serde_json::json!({"error": "unsupported protocol_version; expected '1.0'"}),
        );
    }
    let Some(request_id) = payload
        .get("request_id")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty() && s.len() <= 120)
    else {
        return HttpReply::json(
            422,
            "Unprocessable Entity",
            &serde_json::json!({"error": "request_id (1..=120 chars) is required"}),
        );
    };

    let Some(cands_arr) = payload.get("candidates").and_then(|v| v.as_array()) else {
        return HttpReply::json(
            422,
            "Unprocessable Entity",
            &serde_json::json!({"error": "candidates must be a non-empty array"}),
        );
    };
    let mut candidates: Vec<ActionCandidate> = Vec::with_capacity(cands_arr.len());
    for item in cands_arr {
        let Some(id) = item
            .get("id")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty() && s.len() <= 120)
        else {
            return HttpReply::json(
                422,
                "Unprocessable Entity",
                &serde_json::json!({"error": "each candidate requires a non-empty id"}),
            );
        };
        let role = match item
            .get("role")
            .and_then(|v| v.as_str())
            .unwrap_or("primary")
        {
            "primary" => CandidateRole::Primary,
            "fallback" => CandidateRole::Fallback,
            "abstain" => CandidateRole::Abstain,
            _ => {
                return HttpReply::json(
                    422,
                    "Unprocessable Entity",
                    &serde_json::json!({"error": "candidate role must be primary, fallback, or abstain"}),
                );
            }
        };
        let description = item
            .get("description")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let output_field = item
            .get("output_field")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty() && s.len() <= 64)
            .unwrap_or("output")
            .to_string();
        let static_arguments = item
            .get("static_arguments")
            .and_then(|v| v.as_object())
            .cloned()
            .unwrap_or_default();
        candidates.push(ActionCandidate {
            id: id.to_string(),
            role,
            description,
            output_field,
            static_arguments,
        });
    }
    if candidates.is_empty() {
        return HttpReply::json(
            422,
            "Unprocessable Entity",
            &serde_json::json!({"error": "candidates must be non-empty"}),
        );
    }

    let part_key = canonical_partition_key(grant);
    let req_digest = compute_request_digest(payload);
    {
        let cache = state
            .proposal_idem_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some((cached_digest, cached_resp)) = cache.get(&part_key, request_id) {
            if cached_digest == req_digest {
                return HttpReply::json(200, "OK", cached_resp);
            }
            return HttpReply::json(
                409,
                "Conflict",
                &serde_json::json!({"error": "request_id already used with different request payload"}),
            );
        }
    }

    let started = Instant::now();
    let (wall_budget_ms, max_steps, max_output_bytes) = parse_budget(payload.get("budget"));
    let fallback_action = pick_fallback_candidate(&candidates)
        .map(|c| build_action_json(c, None, None))
        .unwrap_or(serde_json::Value::Null);
    let empty_revs = BTreeMap::new();
    let empty_meaning = serde_json::json!(null);

    if wall_budget_ms == 0 || max_steps == 0 || max_output_bytes < MIN_OUTPUT_BYTES {
        let resp = make_envelope(
            request_id,
            "budget_exceeded",
            None,
            fallback_action,
            vec![],
            vec!["budget_exceeded"],
            vec![],
            false,
            &empty_meaning,
            &empty_revs,
            started.elapsed().as_millis() as u64,
            0,
        );
        state
            .proposal_idem_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(part_key, request_id.to_string(), req_digest, resp.clone());
        return HttpReply::json(200, "OK", &resp);
    }

    let stimulus = payload
        .get("stimulus")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let language_tag = payload
        .get("language_tag")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let history = parse_history(payload.get("history"));
    let history_turns_used = history.len();

    let mut steps: u64 = 1;
    let ir = lower_to_meaning_ir(stimulus, language_tag);
    let meaning_json = serde_json::json!({
        "language_tag": ir.language_tag,
        "dominant_script": format!("{:?}", ir.dominant_script),
        "token_count": ir.tokens.len(),
        "text_digest": ir.original_text_digest,
    });

    if stimulus.trim().is_empty() {
        let resp = make_envelope(
            request_id,
            "clarify",
            Some(0.0),
            fallback_action,
            vec![],
            vec!["empty_stimulus"],
            vec!["stimulus"],
            false,
            &meaning_json,
            &empty_revs,
            started.elapsed().as_millis() as u64,
            steps,
        );
        state
            .proposal_idem_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(part_key, request_id.to_string(), req_digest, resp.clone());
        return HttpReply::json(200, "OK", &resp);
    }

    // Parse inline caller-supplied evidence with revision & expiry semantics.
    let now_iso = unix_ms_to_iso_utc(now_ms);
    let mut raw_evidence_count = 0usize;
    let mut active_evidence: Vec<EvidenceItem> = Vec::new();
    let mut observed_revisions: BTreeMap<String, u64> = BTreeMap::new();
    if let Some(arr) = payload.get("evidence").and_then(|v| v.as_array()) {
        for item in arr {
            raw_evidence_count += 1;
            let Some(id) = item
                .get("id")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty() && s.len() <= 120)
            else {
                continue;
            };
            let content = item
                .get("content")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let surface_form = item
                .get("surface_form")
                .and_then(|v| v.as_str())
                .map(str::to_string);
            let attributes = item.get("attributes").filter(|v| !v.is_null()).cloned();
            let revision = item.get("revision").and_then(|v| v.as_u64());
            if let Some(rev) = revision {
                observed_revisions.insert(id.to_string(), rev);
            }
            let confidence = match item.get("confidence") {
                Some(v) if !v.is_null() => v
                    .as_f64()
                    .filter(|c| c.is_finite() && (0.0..=1.0).contains(c)),
                _ => None,
            };
            let mut expired = item
                .get("expired")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            if !expired {
                if let Some(exp_ms) = item.get("expires_at_ms").and_then(|v| v.as_u64()) {
                    if exp_ms < now_ms {
                        expired = true;
                    }
                }
            }
            if !expired {
                if let Some(exp_iso) = item.get("expires_at").and_then(|v| v.as_str()) {
                    if exp_iso.len() >= 20 && exp_iso.ends_with('Z') && exp_iso < now_iso.as_str() {
                        expired = true;
                    }
                }
            }
            if !expired {
                active_evidence.push(EvidenceItem {
                    id: id.to_string(),
                    content,
                    surface_form,
                    attributes,
                    revision,
                    confidence,
                });
            }
        }
    }

    let expanded_terms = match state.language_pack.as_ref() {
        Some(pack) => match pack.expand_terms_checked(&ir.language_tag, stimulus) {
            Ok(terms) => terms,
            Err(e) => {
                return HttpReply::json(
                    500,
                    "Internal Server Error",
                    &serde_json::json!({"error": format!("language_pack_integrity_error: {e}")}),
                );
            }
        },
        None => Vec::new(),
    };
    let matched_intent = match state.language_pack.as_ref() {
        Some(pack) => match pack.match_construction_checked(&ir.language_tag, stimulus) {
            Ok(m) => m,
            Err(e) => {
                return HttpReply::json(
                    500,
                    "Internal Server Error",
                    &serde_json::json!({"error": format!("language_pack_integrity_error: {e}")}),
                );
            }
        },
        None => None,
    };
    let ranking_query = if expanded_terms.is_empty() {
        stimulus.to_string()
    } else {
        format!("{stimulus} {}", expanded_terms.join(" "))
    };

    // Optional read-only workspace document grounding (only opens workspace when requested).
    if payload
        .get("include_workspace_documents")
        .and_then(|v| v.as_bool())
        == Some(true)
    {
        if let Err(e) = require_permission(grant, OperationPermission::DocsRead) {
            return HttpReply::json(403, "Forbidden", &serde_json::json!({"error": e}));
        }
        let doc_filter: Option<Vec<String>> = payload
            .get("document_ids")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(str::to_string))
                    .collect::<Vec<_>>()
            })
            .filter(|v| !v.is_empty());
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
        let hits = state
            .docs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .read_scoped(&port.read_view())
            .query_spans(&ranking_query, MAX_DOC_HITS, doc_filter);
        for hit in hits {
            steps = steps.saturating_add(1);
            let ev_id = format!("doc:{}:span:{}", hit.doc_id, hit.ordinal);
            observed_revisions.insert(ev_id.clone(), hit.generation);
            active_evidence.push(EvidenceItem {
                id: ev_id,
                content: hit.text,
                surface_form: None,
                attributes: Some(serde_json::json!({
                    "doc_id": hit.doc_id,
                    "span_id": hit.span_id,
                    "ordinal": hit.ordinal,
                    "generation": hit.generation,
                })),
                revision: Some(hit.generation),
                confidence: None,
            });
        }
    }

    let mut resp = if raw_evidence_count > 0 && active_evidence.is_empty() {
        make_envelope(
            request_id,
            "stale_evidence",
            None,
            fallback_action,
            vec![],
            vec!["all_evidence_expired"],
            vec![],
            true,
            &meaning_json,
            &observed_revisions,
            started.elapsed().as_millis() as u64,
            steps,
        )
    } else if active_evidence.is_empty() {
        make_envelope(
            request_id,
            "clarify",
            None,
            fallback_action,
            vec![],
            vec!["insufficient_evidence"],
            vec!["supporting_evidence"],
            false,
            &meaning_json,
            &observed_revisions,
            started.elapsed().as_millis() as u64,
            steps,
        )
    } else {
        let ev_pairs: Vec<(String, String)> = active_evidence
            .iter()
            .map(|e| (e.id.clone(), e.content.clone()))
            .collect();
        match rank_texts_ephemeral(
            &ranking_query,
            &ev_pairs,
            max_steps,
            &started,
            wall_budget_ms,
            &mut steps,
        ) {
            Err(()) => make_envelope(
                request_id,
                "budget_exceeded",
                None,
                fallback_action,
                vec![],
                vec!["budget_exceeded"],
                vec![],
                false,
                &meaning_json,
                &observed_revisions,
                started.elapsed().as_millis() as u64,
                steps,
            ),
            Ok(scored) => {
                let (mut top_score, mut top_pos) = scored[0];
                let mut active_scored = scored;
                let mut history_disambiguated = false;
                let require_match = payload
                    .get("require_lexical_match")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(
                        active_evidence.len() > 1
                            || active_evidence[top_pos].surface_form.is_none(),
                    );
                // Multi-turn context fallback: when the current stimulus alone has zero overlap
                // (e.g. anaphoric follow-ups), re-rank against the last 2 prior user turns.
                if top_score <= 0.0 && require_match && !history.is_empty() {
                    let prior_users: Vec<&str> = history
                        .iter()
                        .rev()
                        .filter(|(role, _)| role == "user")
                        .take(2)
                        .map(|(_, content)| content.as_str())
                        .collect();
                    if !prior_users.is_empty() {
                        let mut ctx_parts: Vec<String> = Vec::with_capacity(prior_users.len() * 2);
                        for turn in &prior_users {
                            ctx_parts.push((*turn).to_string());
                            if let Some(pack) = state.language_pack.as_ref() {
                                match pack.expand_terms_checked(&ir.language_tag, turn) {
                                    Ok(mut extra) => ctx_parts.append(&mut extra),
                                    Err(e) => {
                                        return HttpReply::json(
                                            500,
                                            "Internal Server Error",
                                            &serde_json::json!({"error": format!("language_pack_integrity_error: {e}")}),
                                        );
                                    }
                                }
                            }
                        }
                        let ctx_query = ctx_parts.join(" ");
                        if let Ok(ctx_scored) = rank_texts_ephemeral(
                            &ctx_query,
                            &ev_pairs,
                            max_steps,
                            &started,
                            wall_budget_ms,
                            &mut steps,
                        ) {
                            if ctx_scored[0].0 > 0.0 {
                                top_score = ctx_scored[0].0;
                                top_pos = ctx_scored[0].1;
                                active_scored = ctx_scored;
                                history_disambiguated = true;
                            }
                        }
                    }
                }
                let top_ev = &active_evidence[top_pos];
                if top_score <= 0.0 && require_match {
                    // Fail-closed abstention: never claim "proposed" when zero lexical/concept overlap exists.
                    let mut diags = vec!["zero_lexical_overlap"];
                    if !expanded_terms.is_empty() {
                        diags.push("language_pack_expanded");
                    }
                    make_envelope(
                        request_id,
                        "clarify",
                        None,
                        fallback_action,
                        vec![],
                        diags,
                        vec!["supporting_evidence"],
                        false,
                        &meaning_json,
                        &observed_revisions,
                        started.elapsed().as_millis() as u64,
                        steps,
                    )
                } else {
                    let mut diagnostics = vec!["grounded_in_evidence"];
                    if top_score <= 0.0 {
                        diagnostics.push("zero_lexical_overlap");
                    }
                    if !expanded_terms.is_empty() {
                        diagnostics.push("language_pack_expanded");
                    }
                    if history_disambiguated {
                        diagnostics.push("history_context_disambiguated");
                    }
                    let mut supporting_evidence = vec![top_ev.id.clone()];
                    if let Some(&(sec_score, sec_pos)) = active_scored.get(1) {
                        if sec_score >= top_score * 0.5 {
                            supporting_evidence.push(active_evidence[sec_pos].id.clone());
                        }
                    }

                    // Language-blind surface output selection (no locale branches).
                    let output_text = top_ev.surface_form.as_deref().unwrap_or(&top_ev.content);

                    if output_text.len() > max_output_bytes {
                        make_envelope(
                            request_id,
                            "budget_exceeded",
                            None,
                            fallback_action,
                            vec![],
                            vec!["output_byte_budget_exceeded"],
                            vec![],
                            false,
                            &meaning_json,
                            &observed_revisions,
                            started.elapsed().as_millis() as u64,
                            steps,
                        )
                    } else {
                        // General multi-candidate action selection over primary candidates.
                        let primaries: Vec<&ActionCandidate> = candidates
                            .iter()
                            .filter(|c| c.role == CandidateRole::Primary)
                            .collect();
                        let chosen = if primaries.is_empty() {
                            &candidates[0]
                        } else if primaries.len() > 1
                            && primaries.iter().any(|c| c.description.is_some())
                        {
                            let desc_pairs: Vec<(String, String)> = primaries
                                .iter()
                                .map(|c| {
                                    (
                                        c.id.clone(),
                                        c.description.clone().unwrap_or_else(|| c.id.clone()),
                                    )
                                })
                                .collect();
                            let ctx_query = format!("{ranking_query} {}", top_ev.content);
                            match rank_texts_ephemeral(
                                &ctx_query,
                                &desc_pairs,
                                max_steps,
                                &started,
                                wall_budget_ms,
                                &mut steps,
                            ) {
                                Ok(c_scored) if c_scored[0].0 > 0.0 => {
                                    diagnostics.push("candidate_matched_by_description");
                                    primaries[c_scored[0].1]
                                }
                                _ => primaries[0],
                            }
                        } else {
                            primaries[0]
                        };

                        let _ = top_ev.revision;
                        let selected_action = build_action_json(
                            chosen,
                            Some(output_text),
                            top_ev.attributes.as_ref(),
                        );
                        make_envelope(
                            request_id,
                            "proposed",
                            top_ev.confidence,
                            selected_action,
                            supporting_evidence,
                            diagnostics,
                            vec![],
                            false,
                            &meaning_json,
                            &observed_revisions,
                            started.elapsed().as_millis() as u64,
                            steps,
                        )
                    }
                }
            }
        }
    };

    if let Some(intent_hit) = matched_intent {
        if let Some(obj) = resp.as_object_mut() {
            obj.insert(
                "matched_intent".to_string(),
                serde_json::to_value(intent_hit).unwrap_or(serde_json::Value::Null),
            );
        }
    }
    if history_turns_used > 0 {
        if let Some(tel) = resp.get_mut("telemetry").and_then(|v| v.as_object_mut()) {
            tel.insert(
                "history_turns_used".to_string(),
                serde_json::json!(history_turns_used),
            );
        }
    }

    state
        .proposal_idem_cache
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(part_key, request_id.to_string(), req_digest, resp.clone());
    HttpReply::json(200, "OK", &resp)
}

/// Idempotent, receipt-verified external outcome ingestion (`POST /v1/cognition/outcomes`).
pub fn handle_cognition_outcome(
    state: &NodeServerState,
    grant: &VerifiedGrant,
    payload: &serde_json::Value,
    now_ms: u64,
) -> HttpReply {
    if state.verify_grant_live(grant, now_ms).is_err() {
        return HttpReply::json(
            401,
            "Unauthorized",
            &serde_json::json!({"error": "grant expired or revoked"}),
        );
    }
    if let Err(e) = require_permission(grant, OperationPermission::LearningWrite) {
        return HttpReply::json(403, "Forbidden", &serde_json::json!({"error": e}));
    }
    if let Err(e) = require_permission(grant, OperationPermission::GraphWrite) {
        return HttpReply::json(403, "Forbidden", &serde_json::json!({"error": e}));
    }

    if payload.get("protocol_version").and_then(|v| v.as_str()) != Some(PROTOCOL_VERSION) {
        return HttpReply::json(
            422,
            "Unprocessable Entity",
            &serde_json::json!({"error": "protocol_version '1.0' is required"}),
        );
    }
    let req_str = |k: &str, max_len: usize| {
        payload
            .get(k)
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty() && s.len() <= max_len)
    };
    let (
        Some(outcome_id),
        Some(request_id),
        Some(disposition),
        Some(receipt_digest),
        Some(recorded_at),
    ) = (
        req_str("outcome_id", 120),
        req_str("request_id", 120),
        req_str("disposition", 64),
        req_str("receipt_digest", 64),
        req_str("recorded_at", 64),
    )
    else {
        return HttpReply::json(
            422,
            "Unprocessable Entity",
            &serde_json::json!({"error": "missing required outcome fields"}),
        );
    };
    if !is_valid_disposition(disposition) {
        return HttpReply::json(
            422,
            "Unprocessable Entity",
            &serde_json::json!({"error": "disposition must match [a-z0-9_.-]+"}),
        );
    }
    if !is_valid_hex64(receipt_digest) {
        return HttpReply::json(
            422,
            "Unprocessable Entity",
            &serde_json::json!({"error": "receipt_digest must be 64 lowercase hex characters"}),
        );
    }
    let utility = match payload.get("utility") {
        None | Some(serde_json::Value::Null) => None,
        Some(v) => match v.as_f64() {
            Some(u) if u.is_finite() && (-1.0..=1.0).contains(&u) => Some(u),
            _ => {
                return HttpReply::json(
                    422,
                    "Unprocessable Entity",
                    &serde_json::json!({"error": "utility must be a finite number in [-1.0, 1.0]"}),
                );
            }
        },
    };
    let domain_tag = match payload.get("domain_tag") {
        None | Some(serde_json::Value::Null) => None,
        Some(v) => match v.as_str().map(str::trim).filter(|s| s.len() <= 64) {
            Some(s) if !s.is_empty() => Some(s.to_string()),
            _ => None,
        },
    };
    if let Some(body_ws) = payload.get("workspace_id").and_then(|v| v.as_str()) {
        if !body_ws.is_empty() && body_ws != grant.key().workspace_id {
            return HttpReply::json(
                403,
                "Forbidden",
                &serde_json::json!({"error": "workspace_id mismatch with verified grant"}),
            );
        }
    }

    let annotation_count = payload
        .get("annotations")
        .and_then(|v| v.as_array())
        .map_or(0, Vec::len);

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

    let outcome_id_s = outcome_id.to_string();
    let request_id_s = request_id.to_string();
    let workspace_id_s = grant.key().workspace_id.clone();
    let disposition_s = disposition.to_string();
    let digest_s = receipt_digest.to_string();
    let recorded_at_s = recorded_at.to_string();

    let res = port.mutate_operational_or_noop(move |ops| {
        if let Some(existing) = ops.verified_outcomes.get(&outcome_id_s) {
            if existing.receipt_digest == digest_s
                && existing.disposition == disposition_s
                && existing.request_id == request_id_s
                && existing.utility == utility
            {
                return Ok(TxOutcome::ReturnWithoutCommit(Ok(true)));
            }
            return Ok(TxOutcome::ReturnWithoutCommit(Err(
                "conflict: outcome_id already recorded with different digest, disposition, or utility"
                    .to_string(),
            )));
        }
        ops.verified_outcomes.insert(
            outcome_id_s.clone(),
            VerifiedOutcomeRecord {
                outcome_id: outcome_id_s,
                request_id: request_id_s,
                workspace_id: workspace_id_s,
                disposition: disposition_s,
                utility,
                domain_tag,
                receipt_digest: digest_s,
                recorded_at: recorded_at_s,
                annotation_count,
            },
        );
        Ok(TxOutcome::Commit(Ok(false)))
    });

    match res {
        Ok(Ok(replayed)) => HttpReply::json(
            200,
            "OK",
            &serde_json::json!({
                "protocol_version": PROTOCOL_VERSION,
                "outcome_id": outcome_id,
                "accepted": true,
                "replayed": replayed
            }),
        ),
        Ok(Err(msg)) => HttpReply::json(409, "Conflict", &serde_json::json!({"error": msg})),
        Err(msg) => HttpReply::json(
            500,
            "Internal Server Error",
            &serde_json::json!({"error": msg}),
        ),
    }
}
