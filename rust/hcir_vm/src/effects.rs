//! Single-owner effect lifecycle, durable `EffectOperationLedger`, and
//! generation-fenced `DeviceDispatchOwner` / `ActionValidationGateway` (`G04`, `A08`).
//!
//! Guarantees:
//! - Reservation is durably persisted (write + fsync + rename + dir sync) BEFORE send.
//! - Revocation / reassignment increments `device_generation`.
//! - Re-validation runs AFTER reservation and BEFORE transport send (with optional
//!   deterministic pause hook for pause-after-reserve tests).
//! - Lost ACK or ambiguous crash after send transitions to `EffectLifecycleState::Unknown`,
//!   blocking blind retries until explicitly reconciled.
//! - Restart restores default-deny ownership until explicitly re-granted.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

/// Exact effect lifecycle states (`A08`, Section 6 effect protocol).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EffectLifecycleState {
    Validated,
    Authorized,
    Reserved,
    Sent,
    Reported,
    Verified,
    Failed,
    Unknown,
    Denied,
    Simulated,
}

/// Immutable intent submitted to [`ActionValidationGateway`].
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct EffectIntent {
    pub operation_id: String,
    pub actuator_id: String,
    pub partition_key: String,
    pub principal_id: String,
    pub payload_json: String,
    pub payload_digest: String,
    pub deadline_ms: u64,
    pub simulated: bool,
}

impl EffectIntent {
    pub fn compute_payload_digest(payload_json: &str) -> String {
        blake3::hash(payload_json.as_bytes()).to_hex().to_string()
    }
}

/// Durable persisted effect operation record.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct EffectRecord {
    pub operation_id: String,
    pub actuator_id: String,
    pub partition_key: String,
    pub principal_id: String,
    pub payload_digest: String,
    pub device_generation: u64,
    pub deadline_ms: u64,
    pub state: EffectLifecycleState,
    pub send_attempts: u32,
    pub reward_emitted: bool,
    pub detail: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence_id: Option<String>,
    #[serde(default)]
    pub sent_at_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_postcondition_digest: Option<String>,
}

/// Trusted runtime observation record (`Phase 5 #39–45`) from which `DeviceDispatchOwner`
/// derives postcondition verification INTERNALLY (zero caller-supplied `verified: bool`!).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct TrustedObservationRecord {
    pub observation_id: String,
    pub partition_key: String,
    pub actuator_id: String,
    pub device_generation: u64,
    pub source_id: String,
    pub observed_at_ms: u64,
    pub allowed_use: String,
    pub observed_postcondition_digest: String,
    pub simulated: bool,
}

/// Typed independent observation evidence required to verify a real-world effect
/// and authorize reward emission (`R04`). Bare description strings are insufficient.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct IndependentOutcomeEvidence {
    pub operation_id: String,
    pub intent_digest: String,
    pub actuator_id: String,
    pub device_generation: u64,
    pub observation_id: String,
    pub source_id: String,
    pub observed_at_ms: u64,
    pub allowed_use: String,
    pub expected_postcondition_digest: String,
    pub postcondition_verified: bool,
    pub simulated: bool,
}

/// Persistent single-writer ledger storing effect reservations & outcomes.
pub struct EffectOperationLedger {
    path: PathBuf,
    records: BTreeMap<String, EffectRecord>,
}

impl EffectOperationLedger {
    pub fn open_or_create(path: impl Into<PathBuf>) -> Result<Self, String> {
        let path = path.into();
        let records = if path.exists() {
            let raw = fs::read_to_string(&path).map_err(|e| e.to_string())?;
            serde_json::from_str(&raw).map_err(|e| e.to_string())?
        } else {
            BTreeMap::new()
        };
        Ok(Self { path, records })
    }

    pub fn get(&self, operation_id: &str) -> Option<&EffectRecord> {
        self.records.get(operation_id)
    }

    pub fn records(&self) -> &BTreeMap<String, EffectRecord> {
        &self.records
    }

    /// Stage candidate map privately and persist + sync parent dir BEFORE exposing in memory (`C2`).
    pub fn upsert_and_persist(&mut self, record: EffectRecord) -> Result<(), String> {
        let mut candidate = self.records.clone();
        candidate.insert(record.operation_id.clone(), record);
        self.persist_map_atomic(&candidate)?;
        self.records = candidate;
        Ok(())
    }

    fn persist_map_atomic(&self, map: &BTreeMap<String, EffectRecord>) -> Result<(), String> {
        if let Some(parent) = self.path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
        }
        let tmp = self
            .path
            .with_extension(format!("tmp.{}", std::process::id()));
        let bytes = serde_json::to_vec_pretty(map).map_err(|e| e.to_string())?;
        {
            let mut f = File::create(&tmp).map_err(|e| e.to_string())?;
            f.write_all(&bytes).map_err(|e| e.to_string())?;
            f.sync_all().map_err(|e| e.to_string())?;
        }
        fs::rename(&tmp, &self.path).map_err(|e| e.to_string())?;
        sync_parent(&self.path)?;
        Ok(())
    }
}

#[cfg(unix)]
fn sync_parent(path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            let dir = File::open(parent).map_err(|e| format!("open parent dir: {e}"))?;
            dir.sync_all()
                .map_err(|e| format!("sync parent dir: {e}"))?;
        }
    }
    Ok(())
}

#[cfg(not(unix))]
fn sync_parent(_path: &Path) -> Result<(), String> {
    Ok(())
}

/// Device ownership grant held strictly in memory (defaults to DENY on restart!).
#[derive(Clone, Debug, Eq, PartialEq)]
struct OwnershipGrant {
    partition_key: String,
    principal_id: String,
    generation: u64,
    active: bool,
}

/// Optional test/policy hook invoked after durable reservation and before send.
pub type AfterReserveHook = Arc<dyn Fn(&EffectRecord) + Send + Sync>;

/// Transport delivery result returned by a physical/mock actuator adapter.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TransportOutcome {
    AckReported(String),
    VerifiedEffect(String),
    Failed(String),
    LostAck,
}

/// Single authoritative dispatch owner for all actuator paths (`G04`).
pub struct DeviceDispatchOwner {
    inner: Mutex<DispatchState>,
}

struct DispatchState {
    ledger: EffectOperationLedger,
    ownership: BTreeMap<String, OwnershipGrant>,
}

impl DeviceDispatchOwner {
    /// Open durable ledger with default-deny ownership (no grants restored implicitly).
    pub fn open(ledger_path: impl Into<PathBuf>) -> Result<Self, String> {
        let ledger = EffectOperationLedger::open_or_create(ledger_path)?;
        Ok(Self {
            inner: Mutex::new(DispatchState {
                ledger,
                ownership: BTreeMap::new(),
            }),
        })
    }

    /// Explicitly grant/assign an actuator to `(partition_key, principal_id)`,
    /// advancing its generation fence.
    pub fn grant_device(&self, actuator_id: &str, partition_key: &str, principal_id: &str) -> u64 {
        let mut st = self.inner.lock();
        let next_gen = st
            .ownership
            .get(actuator_id)
            .map(|g| g.generation + 1)
            .unwrap_or(1);
        st.ownership.insert(
            actuator_id.to_string(),
            OwnershipGrant {
                partition_key: partition_key.to_string(),
                principal_id: principal_id.to_string(),
                generation: next_gen,
                active: true,
            },
        );
        next_gen
    }

    /// Revoke an actuator immediately, advancing its generation fence so any
    /// in-flight reservation pauses and aborts before sending.
    pub fn revoke_device(&self, actuator_id: &str) -> u64 {
        let mut st = self.inner.lock();
        let next_gen = st
            .ownership
            .get(actuator_id)
            .map(|g| g.generation + 1)
            .unwrap_or(1);
        st.ownership.insert(
            actuator_id.to_string(),
            OwnershipGrant {
                partition_key: String::new(),
                principal_id: String::new(),
                generation: next_gen,
                active: false,
            },
        );
        next_gen
    }

    pub fn record(&self, operation_id: &str) -> Option<EffectRecord> {
        self.inner.lock().ledger.get(operation_id).cloned()
    }

    /// Reconcile an `Unknown`, `Sent`, or `Reported` operation into a non-rewarded
    /// terminal outcome (`Failed`, `Denied`, or `Unknown`). `Verified` MUST go through
    /// [`Self::reconcile_with_evidence`] with typed [`IndependentOutcomeEvidence`] (`R04`).
    pub fn reconcile_unknown(
        &self,
        operation_id: &str,
        outcome: EffectLifecycleState,
        detail: &str,
    ) -> Result<EffectRecord, String> {
        if detail.trim().is_empty() {
            return Err("reconciliation requires non-empty independent evidence".to_string());
        }
        if outcome == EffectLifecycleState::Verified {
            return Err(
                "bare detail string cannot establish Verified/reward; use reconcile_with_evidence"
                    .to_string(),
            );
        }
        let mut st = self.inner.lock();
        let Some(mut rec) = st.ledger.get(operation_id).cloned() else {
            return Err(format!("unknown operation_id {operation_id:?}"));
        };
        if rec.state != EffectLifecycleState::Unknown
            && rec.state != EffectLifecycleState::Sent
            && rec.state != EffectLifecycleState::Reported
        {
            return Err(format!(
                "operation {operation_id:?} in state {:?} does not require reconciliation",
                rec.state
            ));
        }
        if matches!(
            outcome,
            EffectLifecycleState::Validated
                | EffectLifecycleState::Authorized
                | EffectLifecycleState::Reserved
                | EffectLifecycleState::Sent
                | EffectLifecycleState::Simulated
        ) {
            return Err(format!("invalid reconciliation target state {outcome:?}"));
        }
        rec.state = outcome;
        rec.reward_emitted = false;
        rec.detail = Some(detail.to_string());
        st.ledger.upsert_and_persist(rec.clone())?;
        Ok(rec)
    }

    /// Reconcile an `Unknown`, `Sent`, or `Reported` operation into `Verified` (single
    /// reward emission) strictly after validating typed [`IndependentOutcomeEvidence`] (`R04`).
    pub fn reconcile_with_evidence(
        &self,
        evidence: &IndependentOutcomeEvidence,
    ) -> Result<EffectRecord, String> {
        if evidence.simulated {
            return Err("simulated evidence cannot verify real-world effect or emit reward".into());
        }
        if evidence.observation_id.trim().is_empty()
            || evidence.source_id.trim().is_empty()
            || evidence.expected_postcondition_digest.trim().is_empty()
        {
            return Err(
                "evidence requires non-empty observation_id, source_id, and postcondition digest"
                    .into(),
            );
        }
        if evidence.allowed_use == "simulated" || evidence.allowed_use == "non_executable" {
            return Err(format!(
                "evidence allowed_use {:?} cannot verify live reward",
                evidence.allowed_use
            ));
        }
        let mut st = self.inner.lock();
        let dup_used = st
            .ledger
            .records()
            .values()
            .any(|r| r.evidence_id.as_deref() == Some(evidence.observation_id.as_str()));
        if dup_used {
            return Err(format!(
                "duplicate observation_id {:?} already bound to another effect",
                evidence.observation_id
            ));
        }
        let Some(mut rec) = st.ledger.get(&evidence.operation_id).cloned() else {
            return Err(format!("unknown operation_id {:?}", evidence.operation_id));
        };
        if rec.state != EffectLifecycleState::Unknown
            && rec.state != EffectLifecycleState::Sent
            && rec.state != EffectLifecycleState::Reported
        {
            return Err(format!(
                "operation {:?} in state {:?} cannot transition to Verified",
                rec.operation_id, rec.state
            ));
        }
        if rec.payload_digest != evidence.intent_digest
            || rec.actuator_id != evidence.actuator_id
            || rec.device_generation != evidence.device_generation
        {
            return Err(
                "evidence binding mismatch (digest, actuator, or device_generation)".into(),
            );
        }
        if evidence.observed_at_ms > rec.deadline_ms {
            return Err("evidence observation arrived after command deadline".into());
        }
        if !evidence.postcondition_verified {
            rec.state = EffectLifecycleState::Failed;
            rec.reward_emitted = false;
            rec.evidence_id = Some(evidence.observation_id.clone());
            rec.detail = Some(format!(
                "postcondition_failed source={} obs={}",
                evidence.source_id, evidence.observation_id
            ));
            st.ledger.upsert_and_persist(rec.clone())?;
            return Ok(rec);
        }
        rec.state = EffectLifecycleState::Verified;
        rec.reward_emitted = true;
        rec.evidence_id = Some(evidence.observation_id.clone());
        rec.detail = Some(format!(
            "verified source={} obs={} post={}",
            evidence.source_id, evidence.observation_id, evidence.expected_postcondition_digest
        ));
        st.ledger.upsert_and_persist(rec.clone())?;
        Ok(rec)
    }

    /// Derive postcondition verification internally from a trusted runtime observation
    /// (`Phase 5 #39–45`): accepts NO caller boolean, rejects observations predating `sent_at_ms`,
    /// rejects mismatched partition/device/gen/allowed_use/simulated, and binds the expected
    /// postcondition digest recorded on the original effect intent.
    pub fn reconcile_from_trusted_observation(
        &self,
        operation_id: &str,
        obs: &TrustedObservationRecord,
        expected_postcondition_digest: &str,
    ) -> Result<EffectRecord, String> {
        if obs.simulated
            || matches!(
                obs.allowed_use.as_str(),
                "simulated" | "self_output" | "non_executable" | "fictional" | "tainted"
            )
        {
            return Err("observation ineligible for live effect verification".into());
        }
        if obs.observation_id.trim().is_empty()
            || obs.source_id.trim().is_empty()
            || expected_postcondition_digest.trim().is_empty()
        {
            return Err("observation_id, source_id, and expected digest required".into());
        }
        let mut st = self.inner.lock();
        if st
            .ledger
            .records()
            .values()
            .any(|r| r.evidence_id.as_deref() == Some(obs.observation_id.as_str()))
        {
            return Err(format!("duplicate observation_id {:?}", obs.observation_id));
        }
        let Some(mut rec) = st.ledger.get(operation_id).cloned() else {
            return Err(format!("unknown operation_id {operation_id:?}"));
        };
        if !matches!(
            rec.state,
            EffectLifecycleState::Unknown
                | EffectLifecycleState::Sent
                | EffectLifecycleState::Reported
        ) {
            return Err(format!(
                "operation {operation_id:?} in state {:?} cannot transition to Verified",
                rec.state
            ));
        }
        if rec.partition_key != obs.partition_key
            || rec.actuator_id != obs.actuator_id
            || rec.device_generation != obs.device_generation
        {
            return Err("observation partition/device/generation mismatch".into());
        }
        let Some(ref bound) = rec.expected_postcondition_digest else {
            return Err(
                "effect intent has no bound expected_postcondition_digest; use dispatch_with_postcondition"
                    .into(),
            );
        };
        if bound != expected_postcondition_digest {
            return Err("expected postcondition digest does not match bound intent".into());
        }
        if obs.observed_at_ms < rec.sent_at_ms || obs.observed_at_ms > rec.deadline_ms {
            return Err("observation timestamp outside [sent_at_ms, deadline_ms] window".into());
        }
        let matched = obs.observed_postcondition_digest == *bound;
        rec.evidence_id = Some(obs.observation_id.clone());
        rec.state = if matched {
            EffectLifecycleState::Verified
        } else {
            EffectLifecycleState::Failed
        };
        rec.reward_emitted = matched;
        rec.detail = Some(format!(
            "runtime_derived_match={matched} source={} obs={}",
            obs.source_id, obs.observation_id
        ));
        st.ledger.upsert_and_persist(rec.clone())?;
        Ok(rec)
    }

    /// Single guarded dispatch path used by EVERY actuator caller (`C2`):
    /// 1. Validate payload digest.
    /// 2. Look up existing `operation_id` FIRST (before deadline/simulated checks) and verify
    ///    full intent identity `(partition_key, principal_id, actuator_id, payload_digest,
    ///    simulated)`; never overwrite `Sent`, `Unknown`, `Reported`, `Verified`, or `Failed`.
    /// 3. Check deadline and simulation mode for genuinely new operations only.
    /// 4. Verify active ownership grant & capture `device_generation`.
    /// 5. Durably persist `Reserved` state BEFORE calling transport.
    /// 6. Invoke optional `after_reserve_hook` (for deterministic revoke/handoff tests).
    /// 7. Re-check ownership grant & exact `device_generation` BEFORE calling transport.
    /// 8. Send once; convert `LostAck` into `Unknown` (zero reward, blocks retry).
    pub fn dispatch(
        &self,
        intent: &EffectIntent,
        now_ms: u64,
        after_reserve_hook: Option<&AfterReserveHook>,
        transport: &dyn Fn(&EffectIntent) -> TransportOutcome,
    ) -> Result<EffectRecord, String> {
        self.dispatch_with_postcondition(intent, None, now_ms, after_reserve_hook, transport)
    }

    /// Guarded dispatch binding an expected postcondition digest directly to the reserved
    /// effect record persisted BEFORE transport send (`Phase 5 #39`).
    pub fn dispatch_with_postcondition(
        &self,
        intent: &EffectIntent,
        expected_postcondition_digest: Option<&str>,
        now_ms: u64,
        after_reserve_hook: Option<&AfterReserveHook>,
        transport: &dyn Fn(&EffectIntent) -> TransportOutcome,
    ) -> Result<EffectRecord, String> {
        if let Some(d) = expected_postcondition_digest {
            if d.trim().is_empty() {
                return Err("expected_postcondition_digest must be non-empty when provided".into());
            }
        }
        if EffectIntent::compute_payload_digest(&intent.payload_json) != intent.payload_digest {
            return Err("payload digest mismatch".to_string());
        }

        let expected_opt = expected_postcondition_digest.map(str::to_string);
        let reserved = {
            let mut st = self.inner.lock();
            if let Some(existing) = st.ledger.get(&intent.operation_id) {
                let existing_is_sim = existing.state == EffectLifecycleState::Simulated;
                if existing.partition_key != intent.partition_key
                    || existing.principal_id != intent.principal_id
                    || existing.actuator_id != intent.actuator_id
                    || existing.payload_digest != intent.payload_digest
                    || existing.expected_postcondition_digest != expected_opt
                    || existing_is_sim != intent.simulated
                {
                    return Err(format!(
                        "idempotency mismatch: operation {:?} reused with different intent",
                        intent.operation_id
                    ));
                }
                if existing.state == EffectLifecycleState::Unknown
                    || existing.state == EffectLifecycleState::Sent
                {
                    return Err(format!(
                        "operation {:?} is {:?}; reconcile before retry",
                        intent.operation_id, existing.state
                    ));
                }
                return Ok(existing.clone());
            }

            if now_ms > intent.deadline_ms {
                let rec = EffectRecord {
                    operation_id: intent.operation_id.clone(),
                    actuator_id: intent.actuator_id.clone(),
                    partition_key: intent.partition_key.clone(),
                    principal_id: intent.principal_id.clone(),
                    payload_digest: intent.payload_digest.clone(),
                    device_generation: 0,
                    deadline_ms: intent.deadline_ms,
                    state: EffectLifecycleState::Denied,
                    send_attempts: 0,
                    reward_emitted: false,
                    detail: Some("deadline expired".to_string()),
                    evidence_id: None,
                    sent_at_ms: 0,
                    expected_postcondition_digest: None,
                };
                st.ledger.upsert_and_persist(rec.clone())?;
                return Ok(rec);
            }

            if intent.simulated {
                let rec = EffectRecord {
                    operation_id: intent.operation_id.clone(),
                    actuator_id: intent.actuator_id.clone(),
                    partition_key: intent.partition_key.clone(),
                    principal_id: intent.principal_id.clone(),
                    payload_digest: intent.payload_digest.clone(),
                    device_generation: 0,
                    deadline_ms: intent.deadline_ms,
                    state: EffectLifecycleState::Simulated,
                    send_attempts: 0,
                    reward_emitted: false,
                    detail: Some("simulated; zero live send".to_string()),
                    evidence_id: None,
                    sent_at_ms: now_ms,
                    expected_postcondition_digest: None,
                };
                st.ledger.upsert_and_persist(rec.clone())?;
                return Ok(rec);
            }

            let grant = match st.ownership.get(&intent.actuator_id) {
                Some(g)
                    if g.active
                        && g.partition_key == intent.partition_key
                        && g.principal_id == intent.principal_id =>
                {
                    g.clone()
                }
                _ => {
                    let denied = EffectRecord {
                        operation_id: intent.operation_id.clone(),
                        actuator_id: intent.actuator_id.clone(),
                        partition_key: intent.partition_key.clone(),
                        principal_id: intent.principal_id.clone(),
                        payload_digest: intent.payload_digest.clone(),
                        device_generation: 0,
                        deadline_ms: intent.deadline_ms,
                        state: EffectLifecycleState::Denied,
                        send_attempts: 0,
                        reward_emitted: false,
                        detail: Some("missing or mismatched device ownership grant".to_string()),
                        evidence_id: None,
                        sent_at_ms: 0,
                        expected_postcondition_digest: None,
                    };
                    st.ledger.upsert_and_persist(denied.clone())?;
                    return Ok(denied);
                }
            };

            let rec = EffectRecord {
                operation_id: intent.operation_id.clone(),
                actuator_id: intent.actuator_id.clone(),
                partition_key: intent.partition_key.clone(),
                principal_id: intent.principal_id.clone(),
                payload_digest: intent.payload_digest.clone(),
                device_generation: grant.generation,
                deadline_ms: intent.deadline_ms,
                state: EffectLifecycleState::Reserved,
                send_attempts: 0,
                reward_emitted: false,
                detail: None,
                evidence_id: None,
                sent_at_ms: now_ms,
                expected_postcondition_digest: expected_opt,
            };
            st.ledger.upsert_and_persist(rec.clone())?;
            rec
        };

        // Pause hook runs WITHOUT holding lock so concurrent revoke/handoff can execute!
        if let Some(hook) = after_reserve_hook {
            hook(&reserved);
        }

        // Mandatory generation-fenced re-check AFTER reservation and BEFORE send.
        {
            let mut st = self.inner.lock();
            let still_valid = st.ownership.get(&intent.actuator_id).is_some_and(|g| {
                g.active
                    && g.generation == reserved.device_generation
                    && g.partition_key == intent.partition_key
                    && g.principal_id == intent.principal_id
            });
            if !still_valid {
                let mut denied = reserved;
                denied.state = EffectLifecycleState::Denied;
                denied.reward_emitted = false;
                denied.detail =
                    Some("generation fence invalidated after reservation; zero send".to_string());
                st.ledger.upsert_and_persist(denied.clone())?;
                return Ok(denied);
            }
            let mut sending = reserved.clone();
            sending.state = EffectLifecycleState::Sent;
            sending.send_attempts = 1;
            st.ledger.upsert_and_persist(sending)?;
        }

        let outcome = transport(intent);
        let mut final_rec = reserved;
        final_rec.send_attempts = 1;
        match outcome {
            TransportOutcome::AckReported(msg) => {
                // ACK alone is NOT proof of verified real-world effect.
                final_rec.state = EffectLifecycleState::Reported;
                final_rec.reward_emitted = false;
                final_rec.detail = Some(msg);
            }
            TransportOutcome::VerifiedEffect(msg) => {
                // R04: transport claim alone NEVER emits reward; independent outcome
                // verification must call `reconcile_with_evidence(...)`.
                final_rec.state = EffectLifecycleState::Reported;
                final_rec.reward_emitted = false;
                final_rec.detail = Some(format!("awaiting_independent_evidence: {msg}"));
            }
            TransportOutcome::Failed(msg) => {
                final_rec.state = EffectLifecycleState::Failed;
                final_rec.reward_emitted = false;
                final_rec.detail = Some(msg);
            }
            TransportOutcome::LostAck => {
                final_rec.state = EffectLifecycleState::Unknown;
                final_rec.reward_emitted = false;
                final_rec.detail = Some("lost ACK; reconcile before retry".to_string());
            }
        }
        self.inner
            .lock()
            .ledger
            .upsert_and_persist(final_rec.clone())?;
        Ok(final_rec)
    }
}

/// Thin gateway facade routing all actuator requests through [`DeviceDispatchOwner`].
pub struct ActionValidationGateway {
    owner: Arc<DeviceDispatchOwner>,
}

impl ActionValidationGateway {
    pub fn new(owner: Arc<DeviceDispatchOwner>) -> Self {
        Self { owner }
    }

    pub fn submit(
        &self,
        intent: &EffectIntent,
        now_ms: u64,
        after_reserve_hook: Option<&AfterReserveHook>,
        transport: &dyn Fn(&EffectIntent) -> TransportOutcome,
    ) -> Result<EffectRecord, String> {
        self.owner
            .dispatch(intent, now_ms, after_reserve_hook, transport)
    }
}
