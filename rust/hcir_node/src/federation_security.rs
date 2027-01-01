//! Pure-Rust Wave 7 federation envelope security, firewall, rate limiting, and mailbox:
//! - `ReplayLedger`, `EnvelopeAlgorithm`, `EnvelopeSignatureVerifier`, & `EnvelopeMacCipher`
//!   (`hbllm/network/federation/cipher.py`).
//!   NOTE: Uses symmetric keyed **BLAKE3 MAC** with constant-time compare (`auth::ct_eq`)
//!   because adding asymmetric Ed25519 requires an ADR-approved `ed25519-dalek` dependency
//!   (not present in `Cargo.lock` or local Cargo cache). `EnvelopeSignatureVerifier` provides
//!   the exact drop-in port boundary without hand-rolling elliptic-curve cryptography.
//! - `FederatedFirewall` (`hbllm/network/federation/firewall.py`).
//! - `TenantRateLimiter` (`hbllm/network/rate_limiter.py`).
//! - `BusAdmissionStatus`, `BusAdmissionResult`, `FederationBusPort`, `EventBusAdmissionAdapter`,
//!   & `FederatedMailbox` (`hbllm/network/federation/mailbox.py`).
//!
//! Zero Python, zero PyO3, zero ambient I/O, zero new Cargo deps, `#![forbid(unsafe_code)]`.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use hbllm_hcir_vm::{BusEvent, EventBus};
use serde::{Deserialize, Serialize};

use crate::auth::ct_eq;

/// Cryptographic envelope authentication algorithm tag.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EnvelopeAlgorithm {
    /// Available natively with zero external dependencies (shared per-peer key).
    Blake3KeyedMac,
    /// Reserved pluggable boundary for an ADR-approved Ed25519 crate.
    Ed25519External,
}

/// Pluggable envelope signature verifier boundary so asymmetric Ed25519 can be plugged
/// in cleanly once an ADR-approved crate is added to `Cargo.toml`.
pub trait EnvelopeSignatureVerifier: Send + Sync {
    fn algorithm(&self) -> EnvelopeAlgorithm;
    fn verify(&self, sender: &str, canonical_bytes: &[u8], signature_hex: &str) -> bool;
}

/// Replay admission status lifecycle matching `SQLiteReplayLedger`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReplayStatus {
    Claimed,
    Accepted,
    Unknown,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct ReplayEntry {
    expires_at_sec: f64,
    status: ReplayStatus,
}

/// Bounded TTL replay ledger that never evicts live unexpired tokens.
#[derive(Clone, Debug)]
pub struct ReplayLedger {
    max_entries: usize,
    entries: BTreeMap<String, ReplayEntry>,
}

impl ReplayLedger {
    pub fn new(max_entries: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            entries: BTreeMap::new(),
        }
    }

    pub fn prune_expired(&mut self, now_sec: f64) {
        self.entries.retain(|_, e| e.expires_at_sec >= now_sec);
    }

    /// Atomically admit an unseen replay key; returns `false` on replay or live saturation.
    pub fn check_and_record(&mut self, replay_key: &str, now_sec: f64, ttl_sec: f64) -> bool {
        if !now_sec.is_finite() || !ttl_sec.is_finite() || ttl_sec < 0.0 {
            return false;
        }
        self.prune_expired(now_sec);
        if self.entries.contains_key(replay_key) || self.entries.len() >= self.max_entries {
            return false;
        }
        self.entries.insert(
            replay_key.to_string(),
            ReplayEntry {
                expires_at_sec: now_sec + ttl_sec,
                status: ReplayStatus::Claimed,
            },
        );
        true
    }

    /// Release a claimed replay token strictly for pre-enqueue rejection.
    pub fn release_claimed(&mut self, replay_key: &str) {
        if self
            .entries
            .get(replay_key)
            .is_some_and(|e| e.status == ReplayStatus::Claimed)
        {
            self.entries.remove(replay_key);
        }
    }

    pub fn mark_status(&mut self, replay_key: &str, status: ReplayStatus) -> bool {
        if let Some(e) = self.entries.get_mut(replay_key) {
            e.status = status;
            true
        } else {
            false
        }
    }

    pub fn status(&self, replay_key: &str) -> Option<ReplayStatus> {
        self.entries.get(replay_key).map(|e| e.status)
    }

    pub fn list_pending_recovery(&self) -> Vec<(String, ReplayStatus)> {
        self.entries
            .iter()
            .filter(|(_, e)| matches!(e.status, ReplayStatus::Claimed | ReplayStatus::Unknown))
            .map(|(k, e)| (k.clone(), e.status))
            .collect()
    }
}

/// Authenticated federated envelope carrying timestamp freshness, sender/recipient, and payload.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SignedFederationEnvelope {
    pub sender: String,
    pub recipient: String,
    pub topic: String,
    pub tenant_id: String,
    pub timestamp_sec: f64,
    pub nonce: String,
    pub data: serde_json::Value,
    pub mac_hex: String,
}

/// Symmetric keyed-BLAKE3 envelope authenticator with bidirectional freshness & replay ledger.
///
/// Explicitly **symmetric MAC** (shared per-peer key); asymmetric Ed25519 requires adding an
/// ADR-approved Ed25519 crate.
pub struct EnvelopeMacCipher {
    pub local_peer_id: String,
    pub max_age_sec: f64,
    pub max_future_skew_sec: f64,
    pub replay_ledger: ReplayLedger,
}

impl EnvelopeMacCipher {
    pub fn new(
        local_peer_id: impl Into<String>,
        max_age_sec: f64,
        max_future_skew_sec: f64,
        max_seen_envelopes: usize,
    ) -> Self {
        Self {
            local_peer_id: local_peer_id.into(),
            max_age_sec: max_age_sec.max(1.0),
            max_future_skew_sec: max_future_skew_sec.max(0.0),
            replay_ledger: ReplayLedger::new(max_seen_envelopes),
        }
    }

    fn canonical_bytes(env: &SignedFederationEnvelope) -> Vec<u8> {
        let canonical = serde_json::json!({
            "sender": env.sender,
            "recipient": env.recipient,
            "topic": env.topic,
            "tenant_id": env.tenant_id,
            "timestamp_sec": env.timestamp_sec,
            "nonce": env.nonce,
            "data": env.data,
        });
        serde_json::to_vec(&canonical).unwrap_or_default()
    }

    pub fn compute_mac_hex(shared_key: &[u8; 32], env: &SignedFederationEnvelope) -> String {
        let bytes = Self::canonical_bytes(env);
        blake3::keyed_hash(shared_key, &bytes).to_hex().to_string()
    }

    pub fn sign(
        shared_key: &[u8; 32],
        mut env: SignedFederationEnvelope,
    ) -> SignedFederationEnvelope {
        env.mac_hex = Self::compute_mac_hex(shared_key, &env);
        env
    }

    pub fn envelope_id(env: &SignedFederationEnvelope) -> String {
        let mut h = blake3::Hasher::new();
        h.update(env.sender.as_bytes());
        h.update(b"|");
        h.update(env.nonce.as_bytes());
        h.update(b"|");
        h.update(env.mac_hex.as_bytes());
        h.finalize().to_hex()[..32].to_string()
    }

    pub fn verify_freshness_recipient_and_mac(
        &self,
        shared_key: &[u8; 32],
        env: &SignedFederationEnvelope,
        now_sec: f64,
    ) -> Result<(), &'static str> {
        if !env.timestamp_sec.is_finite() || !now_sec.is_finite() {
            return Err("non_finite_timestamp");
        }
        let age = now_sec - env.timestamp_sec;
        if age > self.max_age_sec || age < -self.max_future_skew_sec {
            return Err("timestamp_out_of_bounds");
        }
        if env.recipient != self.local_peer_id {
            return Err("recipient_mismatch");
        }
        if env.nonce.trim().is_empty() {
            return Err("missing_nonce");
        }
        let expected = Self::compute_mac_hex(shared_key, env);
        if !ct_eq(expected.as_bytes(), env.mac_hex.as_bytes()) {
            return Err("invalid_mac");
        }
        Ok(())
    }
}

/// Quarantine filter gateway for untrusted external intent envelopes (`firewall.py`).
pub struct FederatedFirewall;

impl FederatedFirewall {
    /// Strip any keys outside `allowed_keys` to block prototype/dictionary injection.
    pub fn sanitize_payload_structure(
        raw: &serde_json::Value,
        allowed_keys: &BTreeSet<String>,
    ) -> Result<serde_json::Map<String, serde_json::Value>, &'static str> {
        let obj = raw.as_object().ok_or("payload_must_be_object")?;
        let mut out = serde_json::Map::new();
        for k in allowed_keys {
            if let Some(v) = obj.get(k) {
                out.insert(k.clone(), v.clone());
            }
        }
        Ok(out)
    }

    /// Audit an untrusted text field against XML breakout tags, path traversal,
    /// shell-command injection indicators, and caller-provided forbidden patterns.
    pub fn audit_text_field(
        text: &str,
        extra_forbidden_substrings: &[&str],
    ) -> Result<(), &'static str> {
        let lower = text.to_lowercase();
        for tag in [
            "</task_description>",
            "</context_query>",
            "</user_intent>",
            "</system_prompt>",
        ] {
            if lower.contains(tag) {
                return Err("xml_containment_breakout");
            }
        }
        if lower.contains("../") || lower.contains("..\\") {
            return Err("path_traversal_detected");
        }
        let has_sep = text.contains(';') || text.contains('|') || text.contains('&');
        if has_sep && (lower.contains("sudo") || lower.contains("rm ") || lower.contains("cat ")) {
            return Err("command_injection_indicator");
        }
        for &pat in extra_forbidden_substrings {
            if !pat.is_empty() && lower.contains(&pat.to_lowercase()) {
                return Err("forbidden_pattern_detected");
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
struct TenantBucket {
    tokens: f64,
    last_refill_sec: f64,
}

/// Deterministic per-tenant token-bucket QoS limiter with LRU eviction (`rate_limiter.py`).
#[derive(Clone, Debug)]
pub struct TenantRateLimiter {
    target_rpm: f64,
    burst_limit: f64,
    max_tracked_tenants: usize,
    exempt_topic_prefixes: Vec<String>,
    buckets: BTreeMap<String, TenantBucket>,
    lru_order: VecDeque<String>,
}

impl TenantRateLimiter {
    pub fn new(
        target_rpm: f64,
        burst_multiplier: f64,
        max_tracked_tenants: usize,
        exempt_topic_prefixes: Vec<String>,
    ) -> Self {
        let rpm = target_rpm.max(1.0);
        Self {
            target_rpm: rpm,
            burst_limit: (rpm * burst_multiplier.max(1.0)).max(1.0),
            max_tracked_tenants: max_tracked_tenants.max(1),
            exempt_topic_prefixes,
            buckets: BTreeMap::new(),
            lru_order: VecDeque::new(),
        }
    }

    pub fn allow(&mut self, tenant_id: &str, topic: &str, now_sec: f64) -> bool {
        if tenant_id.is_empty() || tenant_id == "system" {
            return true;
        }
        if self
            .exempt_topic_prefixes
            .iter()
            .any(|p| topic.starts_with(p.as_str()))
        {
            return true;
        }
        if !self.buckets.contains_key(tenant_id) {
            while self.lru_order.len() >= self.max_tracked_tenants {
                if let Some(evicted) = self.lru_order.pop_front() {
                    self.buckets.remove(&evicted);
                }
            }
            self.buckets.insert(
                tenant_id.to_string(),
                TenantBucket {
                    tokens: self.burst_limit,
                    last_refill_sec: now_sec,
                },
            );
            self.lru_order.push_back(tenant_id.to_string());
        } else {
            self.lru_order.retain(|t| t != tenant_id);
            self.lru_order.push_back(tenant_id.to_string());
        }
        let b = self.buckets.get_mut(tenant_id).expect("bucket exists");
        let elapsed = (now_sec - b.last_refill_sec).max(0.0);
        b.tokens = (b.tokens + elapsed * (self.target_rpm / 60.0)).min(self.burst_limit);
        b.last_refill_sec = now_sec;
        if b.tokens >= 1.0 {
            b.tokens -= 1.0;
            true
        } else {
            false
        }
    }
}

#[derive(Clone, Debug)]
struct RegisteredPeer {
    shared_key: [u8; 32],
    allowed_topics: Option<BTreeSet<String>>,
    allowed_tenants: Option<BTreeSet<String>>,
}

/// Sovereign mailbox gateway enforcing peer auth, MAC, freshness, topic/tenant scopes,
/// firewall sanitization, QoS rate limiting, and atomic replay admission (`mailbox.py`).
pub struct FederatedMailbox {
    pub cipher: EnvelopeMacCipher,
    pub rate_limiter: TenantRateLimiter,
    allowed_topics: BTreeSet<String>,
    allowed_topic_prefixes: Vec<String>,
    intent_schema_keys: BTreeSet<String>,
    peers: BTreeMap<String, RegisteredPeer>,
    max_inbox_len: usize,
    inbox: VecDeque<(String, String, serde_json::Map<String, serde_json::Value>)>,
}

impl FederatedMailbox {
    pub fn new(
        local_peer_id: impl Into<String>,
        max_age_sec: f64,
        max_seen: usize,
        rate_limiter: TenantRateLimiter,
        max_inbox_len: usize,
    ) -> Self {
        Self {
            cipher: EnvelopeMacCipher::new(local_peer_id, max_age_sec, 30.0, max_seen),
            rate_limiter,
            allowed_topics: BTreeSet::from(["external.event".to_string()]),
            allowed_topic_prefixes: vec!["federation.".to_string(), "external.".to_string()],
            intent_schema_keys: BTreeSet::from([
                "task_description".to_string(),
                "context_query".to_string(),
            ]),
            peers: BTreeMap::new(),
            max_inbox_len: max_inbox_len.max(1),
            inbox: VecDeque::new(),
        }
    }

    pub fn register_peer(
        &mut self,
        alias: impl Into<String>,
        shared_key: [u8; 32],
        allowed_topics: Option<BTreeSet<String>>,
        allowed_tenants: Option<BTreeSet<String>>,
    ) {
        self.peers.insert(
            alias.into(),
            RegisteredPeer {
                shared_key,
                allowed_topics,
                allowed_tenants,
            },
        );
    }

    pub fn revoke_peer(&mut self, alias: &str) -> bool {
        self.peers.remove(alias).is_some()
    }

    fn topic_allowed(&self, topic: &str) -> bool {
        !topic.is_empty()
            && (self.allowed_topics.contains(topic)
                || self
                    .allowed_topic_prefixes
                    .iter()
                    .any(|p| topic.starts_with(p.as_str())))
    }

    fn validate_and_claim(
        &mut self,
        env: &SignedFederationEnvelope,
        now_sec: f64,
        extra_forbidden_substrings: &[&str],
    ) -> Result<(String, serde_json::Map<String, serde_json::Value>), &'static str> {
        let Some(peer) = self.peers.get(&env.sender) else {
            return Err("unregistered_or_revoked_peer");
        };
        self.cipher
            .verify_freshness_recipient_and_mac(&peer.shared_key, env, now_sec)?;
        if !self.topic_allowed(&env.topic) {
            return Err("disallowed_topic");
        }
        if peer
            .allowed_topics
            .as_ref()
            .is_some_and(|ts| !ts.contains(&env.topic))
        {
            return Err("peer_topic_forbidden");
        }
        if peer
            .allowed_tenants
            .as_ref()
            .is_some_and(|tn| env.tenant_id.is_empty() || !tn.contains(&env.tenant_id))
        {
            return Err("peer_tenant_forbidden");
        }
        let sanitized =
            FederatedFirewall::sanitize_payload_structure(&env.data, &self.intent_schema_keys)?;
        for field in ["task_description", "context_query"] {
            if let Some(txt) = sanitized.get(field).and_then(|v| v.as_str()) {
                FederatedFirewall::audit_text_field(txt, extra_forbidden_substrings)?;
            }
        }
        if !self.rate_limiter.allow(&env.tenant_id, &env.topic, now_sec) {
            return Err("rate_limited");
        }
        let env_id = EnvelopeMacCipher::envelope_id(env);
        let ttl = self.cipher.max_age_sec + self.cipher.max_future_skew_sec;
        if !self
            .cipher
            .replay_ledger
            .check_and_record(&env_id, now_sec, ttl)
        {
            return Err("replay_or_saturated");
        }
        Ok((env_id, sanitized))
    }

    /// Authenticate, authorize, filter, rate-limit, replay-guard, and enqueue an envelope.
    pub fn receive_envelope(
        &mut self,
        env: &SignedFederationEnvelope,
        now_sec: f64,
        extra_forbidden_substrings: &[&str],
    ) -> Result<String, &'static str> {
        let (env_id, sanitized) =
            self.validate_and_claim(env, now_sec, extra_forbidden_substrings)?;
        if self.inbox.len() >= self.max_inbox_len {
            self.cipher.replay_ledger.release_claimed(&env_id);
            return Err("inbox_full");
        }
        self.inbox
            .push_back((env_id.clone(), env.topic.clone(), sanitized));
        self.cipher
            .replay_ledger
            .mark_status(&env_id, ReplayStatus::Accepted);
        Ok(env_id)
    }

    pub fn drain_inbox(
        &mut self,
    ) -> Vec<(String, String, serde_json::Map<String, serde_json::Value>)> {
        self.inbox.drain(..).collect()
    }

    /// Authenticate, authorize, filter, rate-limit, replay-guard, and dispatch directly
    /// onto a [`FederationBusPort`], honoring `BusAdmissionStatus` replay semantics:
    /// - `Accepted` -> mark replay entry `Accepted`.
    /// - `DefinitelyRejected` -> release claimed replay entry so safe retries proceed.
    /// - `Unknown` -> preserve replay claim as `Unknown` (prevents duplicate side effects).
    pub fn receive_and_dispatch(
        &mut self,
        env: &SignedFederationEnvelope,
        principal_id: &str,
        now_sec: f64,
        extra_forbidden_substrings: &[&str],
        bus: &mut dyn FederationBusPort,
    ) -> Result<(String, BusAdmissionResult), &'static str> {
        let (env_id, sanitized) =
            self.validate_and_claim(env, now_sec, extra_forbidden_substrings)?;
        let ev = BusEvent {
            event_id: env_id.clone(),
            topic: env.topic.clone(),
            tenant_id: if env.tenant_id.is_empty() {
                "default".to_string()
            } else {
                env.tenant_id.clone()
            },
            principal_id: principal_id.to_string(),
            payload: serde_json::json!({
                "sender": env.sender,
                "envelope_id": env_id,
                "data": sanitized,
                "timestamp_sec": env.timestamp_sec,
            }),
            sequence: now_sec.max(0.0) as u64,
        };
        let admission = bus.admit_federated(ev);
        match admission.status {
            BusAdmissionStatus::Accepted => {
                self.cipher
                    .replay_ledger
                    .mark_status(&env_id, ReplayStatus::Accepted);
            }
            BusAdmissionStatus::DefinitelyRejected => {
                self.cipher.replay_ledger.release_claimed(&env_id);
            }
            BusAdmissionStatus::Unknown => {
                self.cipher
                    .replay_ledger
                    .mark_status(&env_id, ReplayStatus::Unknown);
            }
        }
        Ok((env_id, admission))
    }
}

/// Typed local-bus admission outcome matching Python `BusAdmissionStatus`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BusAdmissionStatus {
    Accepted,
    DefinitelyRejected,
    Unknown,
}

/// Structured admission result returned by [`FederationBusPort::admit_federated`].
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct BusAdmissionResult {
    pub status: BusAdmissionStatus,
    pub reason: String,
    pub delivered: usize,
}

/// Port forwarding verified federated envelopes onto the canonical internal event bus.
pub trait FederationBusPort {
    fn admit_federated(&mut self, event: BusEvent) -> BusAdmissionResult;
}

/// Adapter routing verified federated events onto [`hbllm_hcir_vm::EventBus`].
pub struct EventBusAdmissionAdapter<'a> {
    pub bus: &'a mut EventBus,
    pub require_subscriber: bool,
}

impl FederationBusPort for EventBusAdmissionAdapter<'_> {
    fn admit_federated(&mut self, event: BusEvent) -> BusAdmissionResult {
        if self.require_subscriber
            && !self
                .bus
                .has_active_subscriber(&event.topic, &event.tenant_id, &event.principal_id)
        {
            return BusAdmissionResult {
                status: BusAdmissionStatus::DefinitelyRejected,
                reason: "no active matching subscriber on EventBus".to_string(),
                delivered: 0,
            };
        }
        let delivered = self.bus.publish(event);
        if delivered > 0 || !self.require_subscriber {
            BusAdmissionResult {
                status: BusAdmissionStatus::Accepted,
                reason: String::new(),
                delivered,
            }
        } else {
            BusAdmissionResult {
                status: BusAdmissionStatus::DefinitelyRejected,
                reason: "duplicate event_id already seen on EventBus".to_string(),
                delivered: 0,
            }
        }
    }
}
