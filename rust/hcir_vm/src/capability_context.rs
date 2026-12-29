//! Scoped capability authority & typed namespace port (`W01`).
//!
//! Enforces:
//! - Zero `tenant_id` arguments on capability handlers: partition scoping comes
//!   solely from the caller's live verified port constructed at ingress.
//! - Real, measured [`CapabilityAuthoritySnapshot`] fields fed to the 7-stage
//!   [`crate::verification::VerificationPipeline`] (no hardcoded constants).
//! - Reserved-prefix & typed-namespace isolation (`cap_mem:*`, `cap_kb:*`) so
//!   capability callers cannot overwrite `pref:*`, `skill:*`, `claim:*`, `obs:*`,
//!   `sensor:*`, `mpattern:*`, `motion_*`, `hcir.*`, `turn_receipt:*`, or `replay:*`.
//! - Explicit idempotency & conflict detection on mutating memory/knowledge ops.
//! - Explicit [`InMemoryScopedPort`] simulator for isolated tests (NEVER used as
//!   a fallback by production dispatch!).

use std::collections::{BTreeMap, BTreeSet, HashMap};

use hbllm_hcir_graph::{FastEdge, FastNode};
use hbllm_hcir_kernel::WorkspaceHandle;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

use crate::abi::CognitiveStatus;

/// Prefix isolating capability-managed memory nodes inside the authoritative graph.
pub const CAP_MEM_PREFIX: &str = "cap_mem:";
/// Prefix isolating capability-managed knowledge concept nodes inside the graph.
pub const CAP_KB_PREFIX: &str = "cap_kb:";
/// Maximum user-supplied identifier byte length.
pub const MAX_CAP_KEY_BYTES: usize = 256;
/// Maximum retained idempotency entries per workspace capability ledger.
pub const MAX_CAP_IDEM_ENTRIES: usize = 1024;
pub const MAX_EVICTED_IDEM_DIGESTS: usize = 16_384;
pub const DEFAULT_CAP_IDEM_WINDOW_MS: u64 = 86_400_000;

/// Reserved prefixes owned by other kernel/cognitive subsystems.
pub const RESERVED_CAPABILITY_PREFIXES: &[&str] = &[
    "pref:",
    "skill:",
    "claim:",
    "obs:",
    "sensor:",
    "mpattern:",
    "motion_",
    "video_",
    "hcir.",
    "turn_receipt:",
    "cap_idem:",
    "cap_mem:",
    "cap_kb:",
    "replay:",
    "tombstone:",
    "migrated:",
    "sym:",
];

/// Reserved node types that capability callers cannot forge directly.
pub const RESERVED_NODE_TYPES: &[&str] = &[
    "skill_node",
    "claim_node",
    "preference_node",
    "observation_node",
    "motion_track",
    "motion_interval",
    "motion_event",
    "motion_pattern",
    "replay_record",
    "tombstone",
];

/// Canonical idempotency record persisted atomically with capability mutations (`P0.1`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CapabilityIdemRecord {
    pub payload_digest: String,
    pub revision_after: u64,
    pub result: serde_json::Value,
    #[serde(default)]
    pub recorded_seq: u64,
    #[serde(default)]
    pub recorded_at_ms: u64,
    #[serde(default)]
    pub scope_key: String,
}

/// Trusted authority & execution-budget snapshot derived at ingress for the
/// 7-stage [`crate::verification::VerificationPipeline`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CapabilityAuthoritySnapshot {
    pub principal_id: Option<String>,
    pub granted_scopes: BTreeSet<String>,
    pub now_ms: u64,
    pub deadline_ms: u64,
    pub grant_expired: bool,
    pub grant_revoked: bool,
    pub existing_normative_tier: u8,
    pub proposed_normative_tier: u8,
    pub attempts_verifier_modification: bool,
    pub tainted_evidence_for_privileged_op: bool,
    pub violates_constitutional_rule: bool,
    pub policy_allows: bool,
    pub requires_human_intervention: bool,
    pub schema_version_supported: bool,
}

impl CapabilityAuthoritySnapshot {
    /// Construct a fail-closed snapshot when no live port is present (stateless calls only).
    pub fn stateless(
        principal_id: Option<&str>,
        granted_scopes: &BTreeSet<String>,
        now_ms: u64,
        deadline_ms: u64,
    ) -> Self {
        Self {
            principal_id: principal_id.map(str::to_string),
            granted_scopes: granted_scopes.clone(),
            now_ms,
            deadline_ms,
            grant_expired: now_ms > deadline_ms,
            grant_revoked: false,
            existing_normative_tier: 1,
            proposed_normative_tier: 1,
            attempts_verifier_modification: false,
            tainted_evidence_for_privileged_op: false,
            violates_constitutional_rule: false,
            policy_allows: true,
            requires_human_intervention: false,
            schema_version_supported: true,
        }
    }
}

/// Validate a caller-supplied key for capability namespaces (`cap_mem:` / `cap_kb:`).
pub fn validate_capability_key(key: &str) -> Result<(), (CognitiveStatus, String)> {
    if key.is_empty() || key.trim() != key {
        return Err((
            CognitiveStatus::InvalidInput,
            "capability key must be non-empty with no leading/trailing whitespace".to_string(),
        ));
    }
    if key.len() > MAX_CAP_KEY_BYTES {
        return Err((
            CognitiveStatus::InvalidInput,
            format!("capability key exceeds {MAX_CAP_KEY_BYTES} bytes"),
        ));
    }
    if key.chars().any(|c| c.is_control() || c == '\0') {
        return Err((
            CognitiveStatus::InvalidInput,
            "capability key contains control characters".to_string(),
        ));
    }
    for prefix in RESERVED_CAPABILITY_PREFIXES {
        if key.starts_with(prefix) {
            return Err((
                CognitiveStatus::Denied,
                format!("capability key uses reserved prefix {prefix:?}"),
            ));
        }
    }
    Ok(())
}

/// Validate a caller-supplied `node_type` against reserved kernel/cognitive types.
pub fn validate_capability_node_type(
    requested: Option<&str>,
    default_type: &str,
) -> Result<String, (CognitiveStatus, String)> {
    let nt = requested.unwrap_or(default_type);
    if nt.trim().is_empty() || nt.len() > 64 || nt.chars().any(|c| c.is_control()) {
        return Err((
            CognitiveStatus::InvalidInput,
            "invalid node_type".to_string(),
        ));
    }
    if RESERVED_NODE_TYPES.contains(&nt)
        || nt.starts_with("video_")
        || nt.starts_with("motion_")
        || nt.starts_with("hcir.")
    {
        return Err((
            CognitiveStatus::Denied,
            format!("node_type {nt:?} is reserved"),
        ));
    }
    Ok(nt.to_string())
}

/// Validate an optional idempotency key from capability args.
pub fn extract_idem_key(
    args: &serde_json::Value,
) -> Result<Option<String>, (CognitiveStatus, String)> {
    let Some(raw) = args
        .get("idempotency_key")
        .or_else(|| args.get("request_id"))
    else {
        return Ok(None);
    };
    let Some(s) = raw.as_str() else {
        return Err((
            CognitiveStatus::InvalidInput,
            "idempotency_key must be a string".to_string(),
        ));
    };
    if s.trim().is_empty() || s.len() > MAX_CAP_KEY_BYTES || s.chars().any(char::is_control) {
        return Err((
            CognitiveStatus::InvalidInput,
            "invalid idempotency_key".to_string(),
        ));
    }
    Ok(Some(s.to_string()))
}

/// Outcome of an authoritative Bayesian curiosity update derived solely from workspace state (`R2`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CuriosityBayesOutcome {
    pub prior_probs: Vec<f64>,
    pub posterior_probs: Vec<f64>,
    pub prior_entropy: f64,
    pub posterior_entropy: f64,
    pub entropy_delta: f64,
    pub information_gain: f64,
    pub uncertainty_increased: bool,
    pub contradictory: bool,
    pub top_hypothesis: String,
    pub top_confidence: f64,
    pub decision_margin: f64,
    pub resolved: bool,
    pub reason: String,
}

fn shannon_bits(probs: &[f64]) -> f64 {
    probs
        .iter()
        .filter(|&&p| p > 0.0)
        .map(|&p| -p * p.log2())
        .sum()
}

/// Stable request identity digest for `multimodal.resolve_curiosity` (`R1`).
/// Deliberately EXCLUDES mutable graph state such as current `question_revision` so unchanged
/// retries after a winning commit match identically instead of returning `Conflict`.
pub fn curiosity_request_identity_digest(
    scope_key: &str,
    question_id: &str,
    receipt_id: &str,
    expected_revision: Option<u64>,
    req_hypothesis_ids: Option<&[String]>,
    sorted_evidence_ids: &[String],
    args: &serde_json::Value,
) -> String {
    capability_payload_digest(
        "multimodal.resolve_curiosity",
        &serde_json::json!({
            "scope_key": scope_key,
            "question_id": question_id,
            "receipt_id": receipt_id,
            "expected_revision": expected_revision,
            "hypothesis_ids": req_hypothesis_ids,
            "evidence_ids": sorted_evidence_ids,
            "claimed_prior_probs": args.get("prior_probs"),
            "claimed_posterior_probs": args.get("posterior_probs"),
            "min_confidence": args.get("min_confidence").and_then(|v| v.as_f64()).unwrap_or(0.70),
            "min_margin": args.get("min_margin").and_then(|v| v.as_f64()).unwrap_or(0.25),
        }),
    )
}

/// Compute authoritative Bayesian belief update from workspace-owned prior and per-evidence
/// likelihood vectors (`R2`). Caller-supplied probabilities are NEVER passed into this function.
pub fn compute_curiosity_bayesian(
    hypothesis_ids: &[String],
    prior_probs: &[f64],
    evidence_likelihoods: &[Vec<f64>],
    min_confidence: f64,
    min_margin: f64,
) -> Result<CuriosityBayesOutcome, (CognitiveStatus, String)> {
    if hypothesis_ids.len() < 2 || prior_probs.len() != hypothesis_ids.len() {
        return Err((
            CognitiveStatus::InvalidInput,
            "question record requires >=2 hypothesis_ids matching prior_probs length".into(),
        ));
    }
    let mut psum = 0.0;
    for &p in prior_probs {
        if !p.is_finite() || !(0.0..=1.0).contains(&p) {
            return Err((
                CognitiveStatus::InvalidInput,
                "question prior_probs must be finite values in [0, 1]".into(),
            ));
        }
        psum += p;
    }
    if (psum - 1.0).abs() > 1e-3 {
        return Err((
            CognitiveStatus::InvalidInput,
            format!("question prior_probs must sum to 1.0 (got {psum})"),
        ));
    }
    let prior_norm: Vec<f64> = prior_probs.iter().map(|p| p / psum).collect();
    let mut unnorm = prior_norm.clone();
    for lik in evidence_likelihoods {
        if lik.len() != hypothesis_ids.len() {
            return Err((
                CognitiveStatus::InvalidInput,
                "evidence likelihoods length must match question hypothesis_ids length".into(),
            ));
        }
        for (i, &l) in lik.iter().enumerate() {
            if !l.is_finite() || l < 0.0 {
                return Err((
                    CognitiveStatus::InvalidInput,
                    "evidence likelihoods must be finite and >= 0".into(),
                ));
            }
            unnorm[i] *= l;
        }
    }
    let post_sum: f64 = unnorm.iter().sum();
    let prior_h = shannon_bits(&prior_norm);
    if post_sum <= 1e-15 {
        let mut ranked: Vec<(usize, f64)> = prior_norm.iter().copied().enumerate().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        return Ok(CuriosityBayesOutcome {
            prior_probs: prior_norm,
            posterior_probs: prior_probs.iter().map(|p| p / psum).collect(),
            prior_entropy: prior_h,
            posterior_entropy: prior_h,
            entropy_delta: 0.0,
            information_gain: 0.0,
            uncertainty_increased: false,
            contradictory: true,
            top_hypothesis: hypothesis_ids[ranked[0].0].clone(),
            top_confidence: ranked[0].1,
            decision_margin: ranked[0].1 - ranked.get(1).map_or(0.0, |x| x.1),
            resolved: false,
            reason: "contradictory_evidence".into(),
        });
    }
    let posterior: Vec<f64> = unnorm.iter().map(|x| x / post_sum).collect();
    let post_h = shannon_bits(&posterior);
    let entropy_delta = post_h - prior_h;
    let uncertainty_increased = post_h > prior_h + 1e-12;
    let information_gain = (prior_h - post_h).max(0.0);
    let mut ranked: Vec<(usize, f64)> = posterior.iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    let top_p = ranked[0].1;
    let second_p = ranked.get(1).map_or(0.0, |x| x.1);
    let margin = top_p - second_p;
    let top_hyp = hypothesis_ids[ranked[0].0].clone();
    let (resolved, reason) = if uncertainty_increased {
        (false, "uncertainty_increased")
    } else if information_gain <= 1e-9 {
        (false, "insufficient_information_gain")
    } else if top_p < min_confidence || margin < min_margin {
        (false, "ambiguity_remains")
    } else {
        (true, "resolved")
    };
    Ok(CuriosityBayesOutcome {
        prior_probs: prior_norm,
        posterior_probs: posterior,
        prior_entropy: prior_h,
        posterior_entropy: post_h,
        entropy_delta,
        information_gain,
        uncertainty_increased,
        contradictory: false,
        top_hypothesis: top_hyp,
        top_confidence: top_p,
        decision_margin: margin,
        resolved,
        reason: reason.into(),
    })
}

/// Canonical BLAKE3 digest of `(capability_id, args)` for idempotency conflict detection.
pub fn capability_payload_digest(capability_id: &str, args: &serde_json::Value) -> String {
    let canonical = canonical_json(args);
    let mut hasher = blake3::Hasher::new();
    hasher.update(capability_id.as_bytes());
    hasher.update(&[0u8]);
    if let Ok(bytes) = serde_json::to_vec(&canonical) {
        hasher.update(&bytes);
    }
    hasher.finalize().to_hex().to_string()
}

fn canonical_json(v: &serde_json::Value) -> serde_json::Value {
    match v {
        serde_json::Value::Object(map) => {
            let mut sorted: BTreeMap<String, serde_json::Value> = BTreeMap::new();
            for (k, val) in map {
                sorted.insert(k.clone(), canonical_json(val));
            }
            serde_json::Value::Object(sorted.into_iter().collect())
        }
        serde_json::Value::Array(arr) => {
            serde_json::Value::Array(arr.iter().map(canonical_json).collect())
        }
        other => other.clone(),
    }
}

/// Compute measured work steps from request payload shape (never hardcoded `1`).
pub fn estimate_requested_steps(name: &str, args: &serde_json::Value) -> u64 {
    let base = 1u64;
    let extra = match name {
        "knowledge.ingest" | "multimodal.bind_book_knowledge" => args
            .get("edges")
            .and_then(serde_json::Value::as_array)
            .map_or(0, Vec::len),
        "planning.expand" => args
            .get("steps")
            .and_then(serde_json::Value::as_array)
            .map_or(0, Vec::len),
        "world.path_integrate_odometry" => args
            .get("deltas")
            .and_then(serde_json::Value::as_array)
            .map_or(0, Vec::len),
        "world.superposition_rollout" => args
            .get("branches")
            .and_then(serde_json::Value::as_array)
            .map_or(0, Vec::len),
        "multimodal.verify_book_beliefs" => args
            .get("claims")
            .and_then(serde_json::Value::as_array)
            .map_or(0, Vec::len),
        "world.synthesize_skills" => args
            .get("actions")
            .and_then(serde_json::Value::as_array)
            .map_or(0, Vec::len),
        "world.evaluate_error" | "world.evaluate_prediction_error" => {
            let e = args
                .get("expected")
                .and_then(serde_json::Value::as_object)
                .map_or(0, serde_json::Map::len);
            let a = args
                .get("actual")
                .and_then(serde_json::Value::as_object)
                .map_or(0, serde_json::Map::len);
            (e + a).min(99)
        }
        _ => 0,
    };
    base.saturating_add(extra as u64)
}

/// Typed, namespace-isolated port injected into pure-Rust capability dispatch.
/// Exposes zero `tenant_id` parameters and zero raw `WorkspaceHandle` access.
pub trait ScopedCapabilityPort {
    /// Current measured/trusted authority snapshot for 7-stage verification.
    fn authority(&self) -> CapabilityAuthoritySnapshot;

    /// Revalidate live authority (expiry, revocation, scopes, policy) immediately
    /// before executing a handler or committing effects.
    fn recheck_authority(
        &self,
        required_scopes: &BTreeSet<String>,
    ) -> Result<(), (CognitiveStatus, String)>;

    /// True when executing inside an isolated `BranchMode::Simulation` overlay
    /// (zero durable writes to the authoritative workspace).
    fn is_simulation(&self) -> bool {
        false
    }

    // ── Memory namespace (`cap_mem:*`) ───────────────────────────────────────
    fn memory_store(
        &mut self,
        key: &str,
        value: &serde_json::Value,
        label: &str,
        idem_key: Option<&str>,
        payload_digest: &str,
    ) -> Result<(CognitiveStatus, u64, serde_json::Value), (CognitiveStatus, String)>;

    fn memory_recall(&self, key: &str) -> Result<serde_json::Value, (CognitiveStatus, String)>;

    fn memory_forget(
        &mut self,
        key: &str,
        idem_key: Option<&str>,
        payload_digest: &str,
    ) -> Result<(CognitiveStatus, u64, serde_json::Value), (CognitiveStatus, String)>;

    // ── Knowledge namespace (`cap_kb:*`) ─────────────────────────────────────
    fn knowledge_ingest(
        &mut self,
        id: &str,
        node_type: &str,
        text: Option<&str>,
        edges: &[serde_json::Value],
        idem_key: Option<&str>,
        payload_digest: &str,
    ) -> Result<(CognitiveStatus, u64, serde_json::Value), (CognitiveStatus, String)>;

    fn knowledge_explain(
        &self,
        capability: &str,
        start: &str,
        target: Option<&str>,
        max_depth: usize,
    ) -> Result<serde_json::Value, (CognitiveStatus, String)>;

    fn world_query_state(&self) -> Result<serde_json::Value, (CognitiveStatus, String)>;

    // ── Operational workspace namespaces (persisted inside workspace snapshot)
    fn agents_register(
        &mut self,
        agent_id: &str,
        role: &str,
        scopes: &[String],
    ) -> Result<(CognitiveStatus, u64, serde_json::Value), (CognitiveStatus, String)>;

    fn agents_list(&self) -> Result<serde_json::Value, (CognitiveStatus, String)>;

    fn agents_status(&self, agent_id: &str)
        -> Result<serde_json::Value, (CognitiveStatus, String)>;

    fn agents_remove(
        &mut self,
        agent_id: &str,
    ) -> Result<(CognitiveStatus, u64, serde_json::Value), (CognitiveStatus, String)>;

    fn agents_delegate(
        &mut self,
        agent_id: &str,
        task: &str,
        args: &serde_json::Value,
    ) -> Result<(CognitiveStatus, u64, serde_json::Value), (CognitiveStatus, String)>;

    fn modality_emit_patch(
        &mut self,
        modality: &str,
        patch: &serde_json::Value,
    ) -> Result<(CognitiveStatus, u64, serde_json::Value), (CognitiveStatus, String)>;

    fn modality_project(
        &self,
        modality: &str,
    ) -> Result<serde_json::Value, (CognitiveStatus, String)>;

    fn modality_clear(
        &mut self,
        modality: &str,
    ) -> Result<(CognitiveStatus, u64, serde_json::Value), (CognitiveStatus, String)>;

    fn prototype_store(
        &mut self,
        capability: &str,
        label: &str,
        args: &serde_json::Value,
    ) -> Result<(CognitiveStatus, u64, serde_json::Value), (CognitiveStatus, String)>;

    fn twin_sync(
        &mut self,
        capability: &str,
        args: &serde_json::Value,
    ) -> Result<(CognitiveStatus, u64, serde_json::Value), (CognitiveStatus, String)>;

    /// Shared bounded speech WAV output provider (`W04`).
    /// Defaults to fail-closed `UnavailableProvider` (never returns fake metadata).
    fn synthesize_speech(
        &mut self,
        _args: &serde_json::Value,
    ) -> Result<(CognitiveStatus, u64, serde_json::Value), (CognitiveStatus, String)> {
        Err((
            CognitiveStatus::UnavailableProvider,
            "speech WAV synthesizer unavailable on this port".to_string(),
        ))
    }

    /// Governed motor dispatch routed through `DeviceDispatchOwner` (`W04`).
    /// Defaults to fail-closed `UnavailableProvider` (never fakes physical actuation).
    fn dispatch_motor(
        &mut self,
        _capability: &str,
        _op: &str,
        _args: &serde_json::Value,
    ) -> Result<(CognitiveStatus, u64, serde_json::Value), (CognitiveStatus, String)> {
        Err((
            CognitiveStatus::UnavailableProvider,
            "device dispatch owner unavailable on this port".to_string(),
        ))
    }

    /// Workspace-grounded world prediction (`W05`). Fails closed when no model exists.
    fn world_predict(
        &self,
        _capability: &str,
        _args: &serde_json::Value,
    ) -> Result<(CognitiveStatus, u64, serde_json::Value), (CognitiveStatus, String)> {
        Err((
            CognitiveStatus::UnavailableProvider,
            "workspace world model unavailable on this port".to_string(),
        ))
    }

    /// Real DAG planner & validator backed by `hbllm_hcir_cognition::planning` (`W05`).
    fn plan_capability(
        &self,
        _capability: &str,
        _args: &serde_json::Value,
    ) -> Result<(CognitiveStatus, u64, serde_json::Value), (CognitiveStatus, String)> {
        Err((
            CognitiveStatus::UnavailableProvider,
            "symbolic planner backend unavailable on this port".to_string(),
        ))
    }

    /// Grounded multimodal dialogue routed through the shared runtime below both VM and HTTP adapters (§3).
    /// Defaults to fail-closed `UnavailableProvider` (never echoes utterance digest/length as dialogue).
    fn multimodal_dialogue(
        &mut self,
        _args: &serde_json::Value,
    ) -> Result<(CognitiveStatus, u64, serde_json::Value), (CognitiveStatus, String)> {
        Err((
            CognitiveStatus::UnavailableProvider,
            "multimodal dialogue service unavailable on this port".to_string(),
        ))
    }

    /// Authoritative curiosity resolution over active, permitted workspace evidence (§2).
    /// Replaces raw caller-supplied receipt booleans: checks live authority (non-read-only),
    /// resolves every evidence ID inside the scoped workspace, validates hypothesis IDs/order
    /// and canonical payload digest, records typed idempotency receipts atomically, and
    /// returns the exact `effects_committed` count (`1` on fresh commit, `0` on replay).
    fn resolve_curiosity_authoritative(
        &mut self,
        _args: &serde_json::Value,
    ) -> Result<(CognitiveStatus, u64, serde_json::Value), (CognitiveStatus, String)> {
        Err((
            CognitiveStatus::UnavailableProvider,
            "authoritative curiosity resolution requires a live scoped workspace port".to_string(),
        ))
    }

    /// Query workspace observations matching physical corroboration checks for `multimodal.verify_book_beliefs` (§3).
    fn workspace_observations(&self) -> Result<Vec<serde_json::Value>, (CognitiveStatus, String)> {
        Ok(Vec::new())
    }
}

/// Explicit single-workspace in-memory simulator for unit tests and contract harnesses.
/// NEVER used as an implicit fallback by production dispatch!
pub struct InMemoryScopedPort {
    authority: CapabilityAuthoritySnapshot,
    simulation: bool,
    ws: Option<WorkspaceHandle>,
    memory: Mutex<BTreeMap<String, serde_json::Value>>,
    idem: Mutex<BTreeMap<String, CapabilityIdemRecord>>,
    knowledge: Mutex<BTreeMap<String, serde_json::Value>>,
    agents: Mutex<BTreeMap<String, serde_json::Value>>,
    modality_buffers: Mutex<BTreeMap<String, Vec<serde_json::Value>>>,
    prototypes: Mutex<BTreeMap<String, serde_json::Value>>,
    twin: Mutex<BTreeMap<String, serde_json::Value>>,
    rev: Mutex<u64>,
}

impl InMemoryScopedPort {
    pub fn new(authority: CapabilityAuthoritySnapshot) -> Self {
        Self {
            authority,
            simulation: false,
            ws: None,
            memory: Mutex::new(BTreeMap::new()),
            idem: Mutex::new(BTreeMap::new()),
            knowledge: Mutex::new(BTreeMap::new()),
            agents: Mutex::new(BTreeMap::new()),
            modality_buffers: Mutex::new(BTreeMap::new()),
            prototypes: Mutex::new(BTreeMap::new()),
            twin: Mutex::new(BTreeMap::new()),
            rev: Mutex::new(0),
        }
    }

    pub fn with_workspace(authority: CapabilityAuthoritySnapshot, ws: WorkspaceHandle) -> Self {
        let mut s = Self::new(authority);
        s.ws = Some(ws);
        s
    }

    pub fn with_simulation(mut self, simulation: bool) -> Self {
        self.simulation = simulation;
        self
    }

    pub fn set_authority(&mut self, authority: CapabilityAuthoritySnapshot) {
        self.authority = authority;
    }

    pub fn revision(&self) -> u64 {
        *self.rev.lock()
    }

    fn next_rev(&self) -> u64 {
        let mut r = self.rev.lock();
        *r = r.saturating_add(1);
        *r
    }

    fn check_idem(
        &self,
        idem_key: Option<&str>,
        payload_digest: &str,
    ) -> Result<Option<serde_json::Value>, (CognitiveStatus, String)> {
        let Some(k) = idem_key else {
            return Ok(None);
        };
        let guard = self.idem.lock();
        if let Some(prev) = guard.get(k) {
            if prev.payload_digest != payload_digest {
                return Err((
                    CognitiveStatus::Conflict,
                    format!("idempotency conflict for key {k:?}"),
                ));
            }
            let mut res = prev.result.clone();
            if let Some(obj) = res.as_object_mut() {
                obj.insert("replayed".to_string(), serde_json::json!(true));
            }
            return Ok(Some(res));
        }
        Ok(None)
    }

    fn record_idem(
        &self,
        idem_key: Option<&str>,
        payload_digest: &str,
        rev: u64,
        res: &serde_json::Value,
    ) {
        if let Some(k) = idem_key {
            let mut guard = self.idem.lock();
            if guard.len() >= MAX_CAP_IDEM_ENTRIES {
                if let Some(oldest) = guard.keys().next().cloned() {
                    guard.remove(&oldest);
                }
            }
            guard.insert(
                k.to_string(),
                CapabilityIdemRecord {
                    payload_digest: payload_digest.to_string(),
                    revision_after: rev,
                    result: res.clone(),
                    recorded_seq: 0,
                    recorded_at_ms: self.authority.now_ms,
                    scope_key: String::new(),
                },
            );
        }
    }
}

impl ScopedCapabilityPort for InMemoryScopedPort {
    fn authority(&self) -> CapabilityAuthoritySnapshot {
        self.authority.clone()
    }

    fn recheck_authority(
        &self,
        required_scopes: &BTreeSet<String>,
    ) -> Result<(), (CognitiveStatus, String)> {
        if self.authority.principal_id.is_none()
            || self.authority.grant_expired
            || self.authority.grant_revoked
            || !self.authority.policy_allows
        {
            return Err((
                CognitiveStatus::Denied,
                "authority expired, revoked, or denied".to_string(),
            ));
        }
        for req in required_scopes {
            if !self.authority.granted_scopes.contains(req) {
                return Err((
                    CognitiveStatus::Denied,
                    format!("missing required scope {req:?}"),
                ));
            }
        }
        Ok(())
    }

    fn is_simulation(&self) -> bool {
        self.simulation
    }

    fn memory_store(
        &mut self,
        key: &str,
        value: &serde_json::Value,
        label: &str,
        idem_key: Option<&str>,
        payload_digest: &str,
    ) -> Result<(CognitiveStatus, u64, serde_json::Value), (CognitiveStatus, String)> {
        validate_capability_key(key)?;
        if let Some(replay) = self.check_idem(idem_key, payload_digest)? {
            return Ok((CognitiveStatus::Accepted, 0, replay));
        }
        let node_id = format!("{CAP_MEM_PREFIX}{key}");
        let mut graph_committed = false;
        if let Some(handle) = &self.ws {
            if !self.simulation {
                let mut props = HashMap::new();
                props.insert("label".to_string(), label.to_string());
                props.insert("owner_namespace".to_string(), "cap_mem".to_string());
                props.insert("value_json".to_string(), value.to_string());
                props.insert("payload_digest".to_string(), payload_digest.to_string());
                handle
                    .commit_port()
                    .upsert_node(FastNode {
                        id: node_id.clone(),
                        node_type: "capability_memory".to_string(),
                        lifecycle: "ACTIVE".to_string(),
                        properties: props,
                        created_at: self.authority.now_ms as f64,
                    })
                    .map_err(|e| (CognitiveStatus::Failed, format!("{e:?}")))?;
                graph_committed = true;
            }
        } else if !self.simulation {
            self.memory.lock().insert(
                node_id.clone(),
                serde_json::json!({"id": key, "label": label, "value": value}),
            );
        }
        let rev = if self.simulation {
            self.revision()
        } else {
            self.next_rev()
        };
        let out = serde_json::json!({
            "stored": !self.simulation,
            "simulated": self.simulation,
            "id": key,
            "node_id": node_id,
            "graph_committed": graph_committed,
            "revision_after": rev,
            "replayed": false,
        });
        if !self.simulation {
            self.record_idem(idem_key, payload_digest, rev, &out);
        }
        Ok((CognitiveStatus::Accepted, u64::from(!self.simulation), out))
    }

    fn memory_recall(&self, key: &str) -> Result<serde_json::Value, (CognitiveStatus, String)> {
        validate_capability_key(key)?;
        let node_id = format!("{CAP_MEM_PREFIX}{key}");
        if let Some(handle) = &self.ws {
            let node = handle
                .read_view()
                .get_node(&node_id)
                .map_err(|e| (CognitiveStatus::Failed, format!("{e:?}")))?
                .filter(|n| n.lifecycle == "ACTIVE");
            return Ok(serde_json::json!({
                "found": node.is_some(),
                "id": key,
                "node_id": node_id,
                "node": node.map(|n| serde_json::json!({
                    "id": n.id,
                    "node_type": n.node_type,
                    "properties": n.properties,
                })),
            }));
        }
        let val = self.memory.lock().get(&node_id).cloned();
        Ok(serde_json::json!({
            "found": val.is_some(),
            "id": key,
            "node_id": node_id,
            "value": val,
        }))
    }

    fn memory_forget(
        &mut self,
        key: &str,
        idem_key: Option<&str>,
        payload_digest: &str,
    ) -> Result<(CognitiveStatus, u64, serde_json::Value), (CognitiveStatus, String)> {
        validate_capability_key(key)?;
        if let Some(replay) = self.check_idem(idem_key, payload_digest)? {
            return Ok((CognitiveStatus::Accepted, 0, replay));
        }
        let node_id = format!("{CAP_MEM_PREFIX}{key}");
        let mut removed = false;
        if let Some(handle) = &self.ws {
            if let Some(mut node) = handle
                .read_view()
                .get_node(&node_id)
                .map_err(|e| (CognitiveStatus::Failed, format!("{e:?}")))?
            {
                if node.lifecycle == "ACTIVE" {
                    removed = true;
                    if !self.simulation {
                        node.lifecycle = "RETRACTED".to_string();
                        handle
                            .commit_port()
                            .upsert_node(node)
                            .map_err(|e| (CognitiveStatus::Failed, format!("{e:?}")))?;
                    }
                }
            }
        } else if !self.simulation {
            removed = self.memory.lock().remove(&node_id).is_some();
        }
        let rev = if removed && !self.simulation {
            self.next_rev()
        } else {
            self.revision()
        };
        let out = serde_json::json!({
            "forgotten": removed && !self.simulation,
            "simulated": self.simulation,
            "id": key,
            "node_id": node_id,
            "revision_after": rev,
            "replayed": false,
        });
        if !self.simulation {
            self.record_idem(idem_key, payload_digest, rev, &out);
        }
        Ok((
            CognitiveStatus::Accepted,
            u64::from(removed && !self.simulation),
            out,
        ))
    }

    fn knowledge_ingest(
        &mut self,
        id: &str,
        node_type: &str,
        text: Option<&str>,
        edges: &[serde_json::Value],
        idem_key: Option<&str>,
        payload_digest: &str,
    ) -> Result<(CognitiveStatus, u64, serde_json::Value), (CognitiveStatus, String)> {
        validate_capability_key(id)?;
        let safe_type = validate_capability_node_type(Some(node_type), "capability_concept")?;
        if let Some(replay) = self.check_idem(idem_key, payload_digest)? {
            return Ok((CognitiveStatus::Accepted, 0, replay));
        }
        let node_id = format!("{CAP_KB_PREFIX}{id}");
        let mut edge_count = 0usize;
        if let Some(handle) = &self.ws {
            if !self.simulation {
                let mut props = HashMap::new();
                props.insert("owner_namespace".to_string(), "cap_kb".to_string());
                if let Some(t) = text {
                    props.insert("text".to_string(), t.to_string());
                }
                handle
                    .commit_port()
                    .upsert_node(FastNode {
                        id: node_id.clone(),
                        node_type: safe_type,
                        lifecycle: "ACTIVE".to_string(),
                        properties: props,
                        created_at: self.authority.now_ms as f64,
                    })
                    .map_err(|e| (CognitiveStatus::Failed, format!("{e:?}")))?;
                for (idx, e) in edges.iter().enumerate() {
                    if let (Some(src), Some(tgt), Some(et)) = (
                        e.get("source").and_then(|v| v.as_str()),
                        e.get("target").and_then(|v| v.as_str()),
                        e.get("edge_type").and_then(|v| v.as_str()),
                    ) {
                        validate_capability_key(src)?;
                        validate_capability_key(tgt)?;
                        handle
                            .commit_port()
                            .upsert_edge(FastEdge {
                                id: format!("{node_id}:e{idx}"),
                                edge_type: et.to_string(),
                                sources: vec![format!("{CAP_KB_PREFIX}{src}")],
                                targets: vec![format!("{CAP_KB_PREFIX}{tgt}")],
                                weight: e.get("weight").and_then(|v| v.as_f64()).unwrap_or(1.0),
                                properties: HashMap::new(),
                                created_at: self.authority.now_ms as f64,
                            })
                            .map_err(|err| (CognitiveStatus::Failed, format!("{err:?}")))?;
                        edge_count += 1;
                    }
                }
            }
        } else if !self.simulation {
            self.knowledge.lock().insert(
                node_id.clone(),
                serde_json::json!({"id": id, "node_type": safe_type, "text": text, "edges": edges}),
            );
            edge_count = edges.len();
        }
        let rev = if self.simulation {
            self.revision()
        } else {
            self.next_rev()
        };
        let out = serde_json::json!({
            "ingested": !self.simulation,
            "simulated": self.simulation,
            "id": id,
            "node_id": node_id,
            "nodes": usize::from(!self.simulation),
            "edges": edge_count,
            "revision_after": rev,
            "replayed": false,
        });
        if !self.simulation {
            self.record_idem(idem_key, payload_digest, rev, &out);
        }
        Ok((
            CognitiveStatus::Accepted,
            if self.simulation {
                0
            } else {
                (1 + edge_count) as u64
            },
            out,
        ))
    }

    fn knowledge_explain(
        &self,
        capability: &str,
        start: &str,
        target: Option<&str>,
        max_depth: usize,
    ) -> Result<serde_json::Value, (CognitiveStatus, String)> {
        if let Some(handle) = &self.ws {
            let snap = handle
                .read_view()
                .snapshot()
                .map_err(|e| (CognitiveStatus::Failed, format!("{e:?}")))?;
            let start_id = if start.is_empty() {
                String::new()
            } else if snap.nodes.contains_key(start) {
                start.to_string()
            } else {
                format!("{CAP_KB_PREFIX}{start}")
            };
            let target_id = target.map(|t| {
                if snap.nodes.contains_key(t) {
                    t.to_string()
                } else {
                    format!("{CAP_KB_PREFIX}{t}")
                }
            });
            let path = target_id
                .as_deref()
                .map(|t| snap.bfs_path(&start_id, t, max_depth))
                .unwrap_or_default();
            let (nodes, edges) = if !start_id.is_empty() {
                snap.subgraph_bfs(&start_id, max_depth.min(3))
            } else {
                (Vec::new(), Vec::new())
            };
            return Ok(serde_json::json!({
                "capability": capability,
                "entity": start,
                "path": path,
                "subgraph_nodes": nodes.len(),
                "subgraph_edges": edges.len(),
            }));
        }
        let rec = self
            .knowledge
            .lock()
            .get(&format!("{CAP_KB_PREFIX}{start}"))
            .cloned();
        Ok(serde_json::json!({
            "capability": capability,
            "entity": start,
            "found": rec.is_some(),
            "record": rec,
        }))
    }

    fn world_query_state(&self) -> Result<serde_json::Value, (CognitiveStatus, String)> {
        if let Some(handle) = &self.ws {
            let snap = handle
                .read_view()
                .snapshot()
                .map_err(|e| (CognitiveStatus::Failed, format!("{e:?}")))?;
            return Ok(serde_json::json!({
                "node_count": snap.node_count(),
                "edge_count": snap.edge_count(),
            }));
        }
        Ok(serde_json::json!({
            "scoped_entries": self.memory.lock().len(),
            "knowledge_entries": self.knowledge.lock().len(),
        }))
    }

    fn agents_register(
        &mut self,
        agent_id: &str,
        role: &str,
        scopes: &[String],
    ) -> Result<(CognitiveStatus, u64, serde_json::Value), (CognitiveStatus, String)> {
        validate_capability_key(agent_id)?;
        let rec = serde_json::json!({
            "agent_id": agent_id,
            "owner": self.authority.principal_id,
            "role": role,
            "status": "registered",
            "scopes": scopes,
        });
        if !self.simulation {
            self.agents.lock().insert(agent_id.to_string(), rec.clone());
            self.next_rev();
        }
        Ok((CognitiveStatus::Accepted, u64::from(!self.simulation), rec))
    }

    fn agents_list(&self) -> Result<serde_json::Value, (CognitiveStatus, String)> {
        let list: Vec<serde_json::Value> = self.agents.lock().values().cloned().collect();
        Ok(serde_json::json!({"agents": list, "count": list.len()}))
    }

    fn agents_status(
        &self,
        agent_id: &str,
    ) -> Result<serde_json::Value, (CognitiveStatus, String)> {
        let found = self.agents.lock().get(agent_id).cloned();
        Ok(serde_json::json!({"agent_id": agent_id, "found": found.is_some(), "agent": found}))
    }

    fn agents_remove(
        &mut self,
        agent_id: &str,
    ) -> Result<(CognitiveStatus, u64, serde_json::Value), (CognitiveStatus, String)> {
        let removed = if self.simulation {
            self.agents.lock().contains_key(agent_id)
        } else {
            self.agents.lock().remove(agent_id).is_some()
        };
        Ok((
            CognitiveStatus::Accepted,
            u64::from(removed && !self.simulation),
            serde_json::json!({"removed": removed && !self.simulation, "agent_id": agent_id}),
        ))
    }

    fn agents_delegate(
        &mut self,
        agent_id: &str,
        task: &str,
        _args: &serde_json::Value,
    ) -> Result<(CognitiveStatus, u64, serde_json::Value), (CognitiveStatus, String)> {
        let registered = self.agents.lock().contains_key(agent_id);
        let receipt = blake3::hash(format!("{agent_id}:{task}").as_bytes())
            .to_hex()
            .to_string();
        Ok((
            CognitiveStatus::Accepted,
            u64::from(registered && !self.simulation),
            serde_json::json!({
                "delegated": registered,
                "agent_id": agent_id,
                "agent_registered": registered,
                "receipt_digest": receipt,
            }),
        ))
    }

    fn modality_emit_patch(
        &mut self,
        modality: &str,
        patch: &serde_json::Value,
    ) -> Result<(CognitiveStatus, u64, serde_json::Value), (CognitiveStatus, String)> {
        let mut buffers = self.modality_buffers.lock();
        let entry = buffers.entry(modality.to_string()).or_default();
        if !self.simulation && entry.len() < 1024 {
            entry.push(patch.clone());
        }
        let bytes = serde_json::to_vec(entry).unwrap_or_default();
        Ok((
            CognitiveStatus::Accepted,
            u64::from(!self.simulation),
            serde_json::json!({
                "modality": modality,
                "patch_count": entry.len(),
                "simulated": self.simulation,
                "buffer_digest": blake3::hash(&bytes).to_hex().to_string(),
            }),
        ))
    }

    fn modality_project(
        &self,
        modality: &str,
    ) -> Result<serde_json::Value, (CognitiveStatus, String)> {
        let items = self
            .modality_buffers
            .lock()
            .get(modality)
            .cloned()
            .unwrap_or_default();
        let nodes: Vec<serde_json::Value> = items
            .iter()
            .enumerate()
            .map(|(i, p)| {
                serde_json::json!({
                    "id": format!("{modality}:patch:{i}"),
                    "node_type": format!("{modality}_patch"),
                    "payload": p,
                })
            })
            .collect();
        let bytes = serde_json::to_vec(&nodes).unwrap_or_default();
        Ok(serde_json::json!({
            "modality": modality,
            "projected_nodes": nodes,
            "count": nodes.len(),
            "digest": blake3::hash(&bytes).to_hex().to_string(),
        }))
    }

    fn modality_clear(
        &mut self,
        modality: &str,
    ) -> Result<(CognitiveStatus, u64, serde_json::Value), (CognitiveStatus, String)> {
        let cleared = if self.simulation {
            0
        } else {
            self.modality_buffers
                .lock()
                .remove(modality)
                .map_or(0, |v| v.len())
        };
        Ok((
            CognitiveStatus::Accepted,
            u64::from(cleared > 0),
            serde_json::json!({"modality": modality, "cleared": cleared}),
        ))
    }

    fn prototype_store(
        &mut self,
        capability: &str,
        label: &str,
        args: &serde_json::Value,
    ) -> Result<(CognitiveStatus, u64, serde_json::Value), (CognitiveStatus, String)> {
        validate_capability_key(label)?;
        let raw = serde_json::to_vec(args).unwrap_or_default();
        let digest = blake3::hash(&raw).to_hex().to_string();
        if !self.simulation {
            self.prototypes.lock().insert(
                format!("{capability}:{label}"),
                serde_json::json!({"digest": digest, "label": label}),
            );
        }
        Ok((
            CognitiveStatus::Accepted,
            u64::from(!self.simulation),
            serde_json::json!({"capability": capability, "label": label, "prototype_digest": digest}),
        ))
    }

    fn twin_sync(
        &mut self,
        capability: &str,
        args: &serde_json::Value,
    ) -> Result<(CognitiveStatus, u64, serde_json::Value), (CognitiveStatus, String)> {
        let raw = serde_json::to_vec(args).unwrap_or_default();
        let digest = blake3::hash(&raw).to_hex().to_string();
        if !self.simulation {
            self.twin
                .lock()
                .insert(capability.to_string(), args.clone());
        }
        Ok((
            CognitiveStatus::Accepted,
            u64::from(!self.simulation),
            serde_json::json!({"capability": capability, "synced": !self.simulation, "twin_digest": digest}),
        ))
    }

    fn resolve_curiosity_authoritative(
        &mut self,
        args: &serde_json::Value,
    ) -> Result<(CognitiveStatus, u64, serde_json::Value), (CognitiveStatus, String)> {
        let qid = args
            .get("question_id")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| (CognitiveStatus::InvalidInput, "missing question_id".into()))?;
        let receipt_id = args
            .get("receipt_id")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                (
                    CognitiveStatus::InvalidInput,
                    "authoritative resolve requires receipt_id".into(),
                )
            })?;
        let ev_ids: Vec<String> = args
            .get("after_evidence_ids")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| {
                        x.as_str()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(str::to_string)
                    })
                    .collect()
            })
            .unwrap_or_default();
        if ev_ids.is_empty() {
            return Err((
                CognitiveStatus::InvalidInput,
                "authoritative resolve requires non-empty after_evidence_ids".into(),
            ));
        }
        let mut uniq_ev = BTreeSet::new();
        for eid in &ev_ids {
            if !uniq_ev.insert(eid.clone()) {
                return Err((
                    CognitiveStatus::InvalidInput,
                    format!("duplicate evidence_id {eid:?} in after_evidence_ids"),
                ));
            }
        }
        let sorted_ev: Vec<String> = uniq_ev.into_iter().collect();
        let expected_rev = args.get("expected_revision").and_then(|v| v.as_u64());
        let req_hyps: Option<Vec<String>> = args
            .get("hypothesis_ids")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(str::to_string))
                    .collect()
            });
        let min_conf = args
            .get("min_confidence")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.70);
        let min_margin = args
            .get("min_margin")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.25);
        let scope_key = "in_memory::curiosity";
        // R1: stable request identity excludes mutable current question_revision!
        let digest = curiosity_request_identity_digest(
            scope_key,
            qid,
            receipt_id,
            expected_rev,
            req_hyps.as_deref(),
            &sorted_ev,
            args,
        );
        let lookup_key = |id: &str| -> (String, String, String) {
            (
                id.to_string(),
                format!("{CAP_MEM_PREFIX}{id}"),
                format!("{CAP_KB_PREFIX}{id}"),
            )
        };
        let (q_raw, q_mem, q_kb) = lookup_key(qid);
        let key = format!("curiosity::{qid}::{receipt_id}");

        // Check active status of question and evidence BEFORE returning replay (R1).
        let (q_rev, q_hyps, q_prior, mut accepted_ev, ev_lik_map) = if let Some(handle) = &self.ws {
            let view = handle.read_view();
            let qnode = view
                .get_node(&q_raw)
                .or_else(|_| view.get_node(&q_mem))
                .or_else(|_| view.get_node(&q_kb))
                .map_err(|e| (CognitiveStatus::Failed, format!("{e:?}")))?
                .ok_or_else(|| {
                    (
                        CognitiveStatus::InvalidInput,
                        format!("question_id {qid:?} not found in scoped workspace"),
                    )
                })?;
            if qnode.lifecycle != "ACTIVE" {
                return Err((
                    CognitiveStatus::InvalidInput,
                    format!("question_id {qid:?} is not active"),
                ));
            }
            if qnode.node_type != "curiosity_question" {
                return Err((
                    CognitiveStatus::InvalidInput,
                    format!("node {qid:?} must have node_type \"curiosity_question\""),
                ));
            }
            let hyps: Vec<String> = qnode
                .properties
                .get("hypothesis_ids_json")
                .and_then(|s| serde_json::from_str(s).ok())
                .ok_or_else(|| {
                    (
                        CognitiveStatus::InvalidInput,
                        "question missing hypothesis_ids_json".into(),
                    )
                })?;
            let prior: Vec<f64> = qnode
                .properties
                .get("prior_probs_json")
                .and_then(|s| serde_json::from_str(s).ok())
                .ok_or_else(|| {
                    (
                        CognitiveStatus::InvalidInput,
                        "question missing prior_probs_json".into(),
                    )
                })?;
            let mut acc: BTreeSet<String> = qnode
                .properties
                .get("prior_evidence_ids_json")
                .and_then(|s| serde_json::from_str::<Vec<String>>(s).ok())
                .unwrap_or_default()
                .into_iter()
                .collect();
            if let Some(prev_acc) = qnode
                .properties
                .get("accepted_evidence_ids_json")
                .and_then(|s| serde_json::from_str::<Vec<String>>(s).ok())
            {
                acc.extend(prev_acc);
            }
            let mut lmap: BTreeMap<String, Vec<f64>> = BTreeMap::new();
            for eid in &sorted_ev {
                let (e_raw, e_mem, e_kb) = lookup_key(eid);
                let enode = view
                    .get_node(&e_raw)
                    .or_else(|_| view.get_node(&e_mem))
                    .or_else(|_| view.get_node(&e_kb))
                    .map_err(|e| (CognitiveStatus::Failed, format!("{e:?}")))?
                    .ok_or_else(|| {
                        (
                            CognitiveStatus::InvalidInput,
                            format!("evidence_id {eid:?} not found in scoped workspace"),
                        )
                    })?;
                if enode.lifecycle != "ACTIVE" {
                    return Err((
                        CognitiveStatus::InvalidInput,
                        format!("evidence_id {eid:?} is not active"),
                    ));
                }
                if enode.properties.get("question_id").map(String::as_str) != Some(qid) {
                    return Err((
                        CognitiveStatus::InvalidInput,
                        format!("unlinked_evidence: {eid:?} lacks positive link to {qid:?}"),
                    ));
                }
                let lik: Vec<f64> = enode
                    .properties
                    .get("likelihoods_json")
                    .and_then(|s| serde_json::from_str(s).ok())
                    .ok_or_else(|| {
                        (
                            CognitiveStatus::InvalidInput,
                            format!("evidence_id {eid:?} missing likelihoods_json"),
                        )
                    })?;
                lmap.insert(eid.clone(), lik);
            }
            let rev = qnode
                .properties
                .get("question_revision")
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(1);
            (rev, hyps, prior, acc, lmap)
        } else {
            let mem = self.memory.lock();
            let kb = self.knowledge.lock();
            let qrec = mem
                .get(&q_raw)
                .or_else(|| mem.get(&q_mem))
                .or_else(|| kb.get(&q_raw))
                .or_else(|| kb.get(&q_kb))
                .ok_or_else(|| {
                    (
                        CognitiveStatus::InvalidInput,
                        format!("question_id {qid:?} not found in scoped workspace"),
                    )
                })?;
            let qval = qrec.get("value").unwrap_or(qrec);
            let hyps: Vec<String> = qval
                .get("hypothesis_ids")
                .and_then(|v| serde_json::from_value(v.clone()).ok())
                .ok_or_else(|| {
                    (
                        CognitiveStatus::InvalidInput,
                        "question record missing hypothesis_ids".into(),
                    )
                })?;
            let prior: Vec<f64> = qval
                .get("prior_probs")
                .and_then(|v| serde_json::from_value(v.clone()).ok())
                .ok_or_else(|| {
                    (
                        CognitiveStatus::InvalidInput,
                        "question record missing prior_probs".into(),
                    )
                })?;
            let mut acc: BTreeSet<String> = qval
                .get("prior_evidence_ids")
                .and_then(|v| serde_json::from_value::<Vec<String>>(v.clone()).ok())
                .unwrap_or_default()
                .into_iter()
                .collect();
            if let Some(prev_acc) = qval
                .get("accepted_evidence_ids")
                .and_then(|v| serde_json::from_value::<Vec<String>>(v.clone()).ok())
            {
                acc.extend(prev_acc);
            }
            let mut lmap: BTreeMap<String, Vec<f64>> = BTreeMap::new();
            for eid in &sorted_ev {
                let (e_raw, e_mem, e_kb) = lookup_key(eid);
                let erec = mem
                    .get(&e_raw)
                    .or_else(|| mem.get(&e_mem))
                    .or_else(|| kb.get(&e_raw))
                    .or_else(|| kb.get(&e_kb))
                    .ok_or_else(|| {
                        (
                            CognitiveStatus::InvalidInput,
                            format!("evidence_id {eid:?} not found in scoped workspace"),
                        )
                    })?;
                let eval = erec.get("value").unwrap_or(erec);
                if eval.get("question_id").and_then(|v| v.as_str()) != Some(qid) {
                    return Err((
                        CognitiveStatus::InvalidInput,
                        format!("unlinked_evidence: {eid:?} lacks positive link to {qid:?}"),
                    ));
                }
                let lik: Vec<f64> = eval
                    .get("likelihoods")
                    .and_then(|v| serde_json::from_value(v.clone()).ok())
                    .ok_or_else(|| {
                        (
                            CognitiveStatus::InvalidInput,
                            format!("evidence_id {eid:?} missing likelihoods"),
                        )
                    })?;
                lmap.insert(eid.clone(), lik);
            }
            let rev = qval
                .get("question_revision")
                .and_then(|v| v.as_u64())
                .unwrap_or(1);
            (rev, hyps, prior, acc, lmap)
        };

        // Check existing receipt BEFORE optimistic concurrency or new_ev checks (R1).
        if let Some(prev) = self.idem.lock().get(&key) {
            if prev.payload_digest != digest {
                return Err((
                    CognitiveStatus::Conflict,
                    format!("idempotency conflict on receipt_id {receipt_id:?}"),
                ));
            }
            let mut v = prev.result.clone();
            if let Some(obj) = v.as_object_mut() {
                obj.insert("duplicate_receipt".into(), serde_json::json!(true));
                obj.insert("replayed".into(), serde_json::json!(true));
                obj.insert("effects_committed".into(), serde_json::json!(0));
            }
            return Ok((CognitiveStatus::Ok, 0, v));
        }

        if let Some(exp) = expected_rev {
            if exp != q_rev {
                return Err((
                    CognitiveStatus::StaleRevision,
                    format!("expected question_revision {exp}, found {q_rev}"),
                ));
            }
        }
        if let Some(ref rh) = req_hyps {
            if rh != &q_hyps {
                return Err((
                    CognitiveStatus::InvalidInput,
                    "hypothesis_ids do not match question record identities and exact order".into(),
                ));
            }
        }
        let new_ev: Vec<String> = sorted_ev
            .iter()
            .filter(|e| !accepted_ev.contains(*e))
            .cloned()
            .collect();
        if new_ev.is_empty() {
            return Ok((
                CognitiveStatus::Ok,
                0,
                serde_json::json!({
                    "question_id": qid,
                    "question_revision": q_rev,
                    "receipt_id": receipt_id,
                    "result_kind": "authoritative_resolution",
                    "authoritative": !self.simulation,
                    "simulated": self.simulation,
                    "duplicate_receipt": false,
                    "resolved": false,
                    "status": "no_new_evidence",
                    "reason": "no_new_evidence",
                    "new_evidence_count": 0,
                    "effects_committed": 0,
                    "evidence_verified": sorted_ev,
                }),
            ));
        }
        let liks: Vec<Vec<f64>> = new_ev.iter().map(|e| ev_lik_map[e].clone()).collect();
        let outcome = compute_curiosity_bayesian(&q_hyps, &q_prior, &liks, min_conf, min_margin)?;

        let rev_after = if self.simulation {
            self.revision()
        } else {
            let mut r = self.rev.lock();
            *r = r.saturating_add(1);
            *r
        };
        if !self.simulation {
            accepted_ev.extend(new_ev.iter().cloned());
            let acc_list: Vec<String> = accepted_ev.into_iter().collect();
            if let Some(handle) = &self.ws {
                let view = handle.read_view();
                if let Some(mut qnode) = view
                    .get_node(&q_raw)
                    .or_else(|_| view.get_node(&q_mem))
                    .or_else(|_| view.get_node(&q_kb))
                    .map_err(|e| (CognitiveStatus::Failed, format!("{e:?}")))?
                {
                    qnode.properties.insert(
                        "question_revision".to_string(),
                        q_rev.saturating_add(1).to_string(),
                    );
                    if !outcome.contradictory {
                        qnode.properties.insert(
                            "prior_probs_json".to_string(),
                            serde_json::to_string(&outcome.posterior_probs).unwrap_or_default(),
                        );
                    }
                    qnode.properties.insert(
                        "accepted_evidence_ids_json".to_string(),
                        serde_json::to_string(&acc_list).unwrap_or_default(),
                    );
                    qnode.properties.insert(
                        "resolution_status".to_string(),
                        if outcome.resolved {
                            "resolved"
                        } else {
                            "unresolved"
                        }
                        .to_string(),
                    );
                    qnode
                        .properties
                        .insert("last_receipt_id".to_string(), receipt_id.to_string());
                    handle
                        .commit_port()
                        .upsert_node(qnode)
                        .map_err(|e| (CognitiveStatus::Failed, format!("{e:?}")))?;
                }
            } else {
                let mut mem = self.memory.lock();
                for cand in [&q_raw, &q_mem] {
                    if let Some(entry) = mem.get_mut(cand) {
                        if let Some(vobj) = entry
                            .get_mut("value")
                            .and_then(serde_json::Value::as_object_mut)
                        {
                            vobj.insert(
                                "question_revision".into(),
                                serde_json::json!(q_rev.saturating_add(1)),
                            );
                            if !outcome.contradictory {
                                vobj.insert(
                                    "prior_probs".into(),
                                    serde_json::json!(outcome.posterior_probs),
                                );
                            }
                            vobj.insert(
                                "accepted_evidence_ids".into(),
                                serde_json::json!(acc_list),
                            );
                        }
                        break;
                    }
                }
            }
        }
        let res = serde_json::json!({
            "question_id": qid,
            "pre_commit_revision": q_rev,
            "question_revision": q_rev,
            "receipt_id": receipt_id,
            "result_kind": "authoritative_resolution",
            "authoritative": !self.simulation,
            "simulated": self.simulation,
            "duplicate_receipt": false,
            "replayed": false,
            "resolved": outcome.resolved,
            "status": if outcome.resolved { "resolved" } else if outcome.contradictory { "contradictory_evidence" } else { "unresolved" },
            "reason": outcome.reason,
            "hypothesis_ids": q_hyps,
            "prior_probs": outcome.prior_probs,
            "posterior_probs": outcome.posterior_probs,
            "prior_entropy": outcome.prior_entropy,
            "posterior_entropy": outcome.posterior_entropy,
            "entropy_delta": outcome.entropy_delta,
            "information_gain": outcome.information_gain,
            "uncertainty_increased": outcome.uncertainty_increased,
            "contradictory": outcome.contradictory,
            "top_hypothesis": outcome.top_hypothesis,
            "top_confidence": outcome.top_confidence,
            "decision_margin": outcome.decision_margin,
            "new_evidence_ids": new_ev,
            "new_evidence_count": new_ev.len(),
            "effects_committed": u64::from(!self.simulation),
            "evidence_verified": sorted_ev,
            "revision_after": rev_after,
            "payload_digest": digest,
        });
        self.idem.lock().insert(
            key,
            CapabilityIdemRecord {
                payload_digest: digest,
                revision_after: rev_after,
                result: res.clone(),
                recorded_seq: rev_after,
                recorded_at_ms: self.authority.now_ms,
                scope_key: scope_key.into(),
            },
        );
        Ok((CognitiveStatus::Accepted, u64::from(!self.simulation), res))
    }
}
