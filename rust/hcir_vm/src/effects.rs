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

use std::collections::{BTreeMap, BTreeSet};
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

/// Single-owner durable reward outbox state stored atomically inside `EffectRecord` (`P0.7`).
/// Eliminates the two-file crash window between `effects.json` and legacy `.rewards.json`!
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RewardOutboxState {
    #[default]
    None,
    Queued,
    Applied,
    Acknowledged,
    Quarantined,
}

/// Canonical versioned reward derivation policy (`S4`).
pub const REWARD_POLICY_VERSION_V1: &str = "hbllm.reward_policy.v1";
/// Fixed policy-derived reward for a verified non-simulated effect (+1.000, in milli-units).
pub const VERIFIED_SUCCESS_REWARD_MILLI: i64 = 1_000;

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
    #[serde(default)]
    pub reward_state: RewardOutboxState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reward_op_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reward_issued_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reward_policy_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reward_decision_milli: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reward_evidence_digest: Option<String>,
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
        let tmp = sibling_ledger_path(&self.path, &format!(".tmp.{}", std::process::id()));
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

/// Single authoritative dispatch owner for all actuator paths (`G04`, `A4`).
pub struct DeviceDispatchOwner {
    inner: Mutex<DispatchState>,
}

struct DispatchState {
    ledger: EffectOperationLedger,
    observations_path: PathBuf,
    observations: BTreeMap<String, TrustedObservationRecord>,
    rewards_path: PathBuf,
    rewards_issued: BTreeMap<String, u64>,
    trusted_sources: BTreeSet<String>,
    ownership: BTreeMap<String, OwnershipGrant>,
}

/// Unforgeable separated capability handle: action dispatch ONLY (`Phase 2 #8`).
/// Cannot register sources, ingest observations, reconcile outcomes, or issue rewards.
#[derive(Clone)]
pub struct ActionDispatchHandle {
    owner: Arc<DeviceDispatchOwner>,
}

impl ActionDispatchHandle {
    pub fn dispatch_with_postcondition(
        &self,
        intent: &EffectIntent,
        expected_postcondition_digest: Option<&str>,
        now_ms: u64,
        after_reserve_hook: Option<&AfterReserveHook>,
        transport: &dyn Fn(&EffectIntent) -> TransportOutcome,
    ) -> Result<EffectRecord, String> {
        self.owner.dispatch_with_postcondition(
            intent,
            expected_postcondition_digest,
            now_ms,
            after_reserve_hook,
            transport,
        )
    }
}

/// Unforgeable separated capability handle: trusted source registration ONLY (`Phase 2 #8`).
#[derive(Clone)]
pub struct SourceAdminHandle {
    owner: Arc<DeviceDispatchOwner>,
}

impl SourceAdminHandle {
    pub fn register_source(&self, source_id: &str) -> Result<(), String> {
        self.owner.register_trusted_source(source_id)
    }

    pub fn revoke_source(&self, source_id: &str) {
        self.owner.revoke_trusted_source(source_id);
    }
}

/// Unforgeable separated capability handle: independent sensor observation ingestion ONLY (`Phase 2 #8`).
#[derive(Clone)]
pub struct ObservationIngestorHandle {
    owner: Arc<DeviceDispatchOwner>,
    allowed_partition_key: Option<String>,
}

impl ObservationIngestorHandle {
    pub fn ingest(&self, obs: TrustedObservationRecord) -> Result<(), String> {
        if let Some(ref pk) = self.allowed_partition_key {
            if &obs.partition_key != pk {
                return Err(format!(
                    "observation partition mismatch: handle scoped to {pk:?}, got {:?}",
                    obs.partition_key
                ));
            }
        }
        self.owner.record_trusted_observation(obs)
    }
}

/// Unforgeable separated capability handle: outcome reconciliation by scoped observation ID ONLY (`Phase 2 #8`).
#[derive(Clone)]
pub struct ReconciliationHandle {
    owner: Arc<DeviceDispatchOwner>,
}

impl ReconciliationHandle {
    pub fn reconcile_by_ref(
        &self,
        partition_key: &str,
        operation_id: &str,
        observation_id: &str,
    ) -> Result<EffectRecord, String> {
        self.owner
            .reconcile_scoped_observation_id(partition_key, operation_id, observation_id)
    }
}

/// Unforgeable separated capability handle: exactly-once reward issuance ONLY (`Phase 2 #8`, `V25`).
#[derive(Clone)]
pub struct RewardIssuanceHandle {
    owner: Arc<DeviceDispatchOwner>,
}

impl RewardIssuanceHandle {
    pub fn issue_once(
        &self,
        partition_key: &str,
        operation_id: &str,
        now_ms: u64,
    ) -> Result<bool, String> {
        self.owner
            .issue_verified_reward_once(partition_key, operation_id, now_ms)
    }
}

fn is_eligible_verification_use(allowed_use: &str) -> bool {
    matches!(
        allowed_use,
        "live_verification" | "sensor_verification" | "independent_observation"
    )
}

/// Derive an unambiguous sibling path by appending `suffix` to the full ledger filename.
/// Avoids `Path::with_extension()` stripping version/timestamp suffixes and colliding across ledgers!
fn sibling_ledger_path(ledger_path: &Path, suffix: &str) -> PathBuf {
    let mut s = ledger_path.as_os_str().to_os_string();
    s.push(suffix);
    PathBuf::from(s)
}

impl DeviceDispatchOwner {
    /// Open durable ledger and sibling trusted observation store with default-deny
    /// device ownership and default-deny trusted source registration on restart (`A4`).
    pub fn open(ledger_path: impl Into<PathBuf>) -> Result<Self, String> {
        let lp = ledger_path.into();
        let observations_path = sibling_ledger_path(&lp, ".observations.json");
        let observations = if observations_path.exists() {
            let raw = fs::read_to_string(&observations_path).map_err(|e| e.to_string())?;
            serde_json::from_str(&raw).map_err(|e| e.to_string())?
        } else {
            BTreeMap::new()
        };
        let rewards_path = sibling_ledger_path(&lp, ".rewards.json");
        let rewards_issued: BTreeMap<String, u64> = if rewards_path.exists() {
            let raw = fs::read_to_string(&rewards_path).map_err(|e| e.to_string())?;
            serde_json::from_str(&raw).map_err(|e| e.to_string())?
        } else {
            BTreeMap::new()
        };
        let mut ledger = EffectOperationLedger::open_or_create(lp)?;
        // P0.7: Reconcile any legacy two-file inconsistency conservatively!
        // Verified op present in legacy `.rewards.json` with `reward_emitted == false` is
        // quarantined (never silently dropped or auto-replayed!) until explicit consumer ack.
        let mut reconcile_ids: Vec<(String, u64)> = Vec::new();
        for (op_id, ts) in &rewards_issued {
            if let Some(rec) = ledger.get(op_id) {
                if !rec.reward_emitted && rec.reward_state == RewardOutboxState::None {
                    reconcile_ids.push((op_id.clone(), *ts));
                }
            }
        }
        for (op_id, ts) in reconcile_ids {
            if let Some(mut rec) = ledger.get(&op_id).cloned() {
                rec.reward_state = RewardOutboxState::Quarantined;
                rec.reward_op_key = Some(Self::compute_reward_op_key(&rec.partition_key, &op_id));
                rec.reward_issued_ms = Some(ts);
                ledger.upsert_and_persist(rec)?;
            }
        }
        Ok(Self {
            inner: Mutex::new(DispatchState {
                ledger,
                observations_path,
                observations,
                rewards_path,
                rewards_issued,
                trusted_sources: BTreeSet::new(),
                ownership: BTreeMap::new(),
            }),
        })
    }

    /// Issue separated capability handles (`Phase 2 #8`).
    pub fn action_dispatch_handle(self: &Arc<Self>) -> ActionDispatchHandle {
        ActionDispatchHandle {
            owner: Arc::clone(self),
        }
    }

    pub fn source_admin_handle(self: &Arc<Self>) -> SourceAdminHandle {
        SourceAdminHandle {
            owner: Arc::clone(self),
        }
    }

    pub fn observation_ingestor_handle(
        self: &Arc<Self>,
        partition_key: Option<String>,
    ) -> ObservationIngestorHandle {
        ObservationIngestorHandle {
            owner: Arc::clone(self),
            allowed_partition_key: partition_key,
        }
    }

    pub fn reconciliation_handle(self: &Arc<Self>) -> ReconciliationHandle {
        ReconciliationHandle {
            owner: Arc::clone(self),
        }
    }

    pub fn reward_issuance_handle(self: &Arc<Self>) -> RewardIssuanceHandle {
        RewardIssuanceHandle {
            owner: Arc::clone(self),
        }
    }

    fn persist_rewards_atomic(path: &Path, map: &BTreeMap<String, u64>) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
        }
        let tmp = sibling_ledger_path(path, &format!(".rew.tmp.{}", std::process::id()));
        let bytes = serde_json::to_vec_pretty(map).map_err(|e| e.to_string())?;
        {
            let mut f = File::create(&tmp).map_err(|e| e.to_string())?;
            f.write_all(&bytes).map_err(|e| e.to_string())?;
            f.sync_all().map_err(|e| e.to_string())?;
        }
        fs::rename(&tmp, path).map_err(|e| e.to_string())?;
        sync_parent(path)?;
        Ok(())
    }

    /// Revoke a previously authorized observation source identity (`Phase 2 #8`).
    pub fn revoke_trusted_source(&self, source_id: &str) {
        self.inner.lock().trusted_sources.remove(source_id);
    }

    /// Reconcile strictly within `partition_key` resolving evidence by `observation_id`,
    /// transitioning matching effects to `Verified` WITHOUT issuing reward yet.
    /// Reward emission requires [`Self::issue_verified_reward_once`] via `RewardIssuanceHandle`.
    pub fn reconcile_scoped_observation_id(
        &self,
        partition_key: &str,
        operation_id: &str,
        observation_id: &str,
    ) -> Result<EffectRecord, String> {
        {
            let st = self.inner.lock();
            let rec = st
                .ledger
                .get(operation_id)
                .ok_or_else(|| format!("unknown operation_id {operation_id:?}"))?;
            if rec.partition_key != partition_key {
                return Err("cross-partition reconciliation denied".into());
            }
        }
        self.reconcile_from_trusted_observation_id(operation_id, observation_id)
    }

    fn compute_reward_op_key(partition_key: &str, operation_id: &str) -> String {
        let mut h = blake3::Hasher::new();
        h.update(b"hbllm.reward_op.v1\n");
        h.update(partition_key.as_bytes());
        h.update(b"\0");
        h.update(operation_id.as_bytes());
        h.finalize().to_hex().to_string()
    }

    /// Issue reward strictly ONCE per verified non-simulated effect across restarts (`P0.7`, `V25`).
    /// Single atomic write to `EffectOperationLedger` (`effects.json`) — zero two-file crash window!
    /// Returns `Ok(true)` on first issuance, `Ok(false)` on duplicate/replay attempt.
    pub fn issue_verified_reward_once(
        &self,
        partition_key: &str,
        operation_id: &str,
        now_ms: u64,
    ) -> Result<bool, String> {
        let mut st = self.inner.lock();
        let Some(mut rec) = st.ledger.get(operation_id).cloned() else {
            return Err(format!("unknown operation_id {operation_id:?}"));
        };
        if rec.partition_key != partition_key {
            return Err("cross-partition reward issuance denied".into());
        }
        if rec.state != EffectLifecycleState::Verified {
            return Err(format!(
                "reward denied: operation {operation_id:?} in state {:?} is not Verified",
                rec.state
            ));
        }
        if rec.reward_state == RewardOutboxState::Quarantined {
            return Err(format!(
                "reward_quarantined: operation {operation_id:?} had inconsistent legacy two-file state; reconcile explicitly"
            ));
        }
        if rec.reward_emitted || st.rewards_issued.contains_key(operation_id) {
            return Ok(false);
        }
        // Single atomic durable commit binding reward flag, scoped outbox key, policy version,
        // derived decision, evidence digest, state, and timestamp (`S4`).
        let _ = &st.rewards_path;
        let _ = Self::persist_rewards_atomic;
        let ev_digest = blake3::hash(
            format!(
                "{REWARD_POLICY_VERSION_V1}|{partition_key}|{operation_id}|{}|{}",
                rec.payload_digest,
                rec.evidence_id.as_deref().unwrap_or("")
            )
            .as_bytes(),
        )
        .to_hex()
        .to_string();
        rec.reward_emitted = true;
        rec.reward_state = RewardOutboxState::Applied;
        rec.reward_op_key = Some(Self::compute_reward_op_key(partition_key, operation_id));
        rec.reward_issued_ms = Some(now_ms);
        rec.reward_policy_version = Some(REWARD_POLICY_VERSION_V1.to_string());
        rec.reward_decision_milli = Some(VERIFIED_SUCCESS_REWARD_MILLI);
        rec.reward_evidence_digest = Some(ev_digest);
        st.ledger.upsert_and_persist(rec)?;
        st.rewards_issued.insert(operation_id.to_string(), now_ms);
        Ok(true)
    }

    /// Acknowledge durable consumer receipt of an issued reward (`P0.7` outbox lifecycle).
    pub fn acknowledge_reward(
        &self,
        partition_key: &str,
        operation_id: &str,
    ) -> Result<(), String> {
        let mut st = self.inner.lock();
        let Some(mut rec) = st.ledger.get(operation_id).cloned() else {
            return Err(format!("unknown operation_id {operation_id:?}"));
        };
        if rec.partition_key != partition_key {
            return Err("cross-partition reward ack denied".into());
        }
        if !matches!(
            rec.reward_state,
            RewardOutboxState::Applied
                | RewardOutboxState::Queued
                | RewardOutboxState::Quarantined
                | RewardOutboxState::Acknowledged
        ) {
            return Err(format!(
                "cannot acknowledge reward in state {:?}",
                rec.reward_state
            ));
        }
        rec.reward_emitted = true;
        rec.reward_state = RewardOutboxState::Acknowledged;
        st.ledger.upsert_and_persist(rec)?;
        Ok(())
    }

    fn persist_observations_atomic(
        path: &Path,
        map: &BTreeMap<String, TrustedObservationRecord>,
    ) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
        }
        let tmp = sibling_ledger_path(path, &format!(".obs.tmp.{}", std::process::id()));
        let bytes = serde_json::to_vec_pretty(map).map_err(|e| e.to_string())?;
        {
            let mut f = File::create(&tmp).map_err(|e| e.to_string())?;
            f.write_all(&bytes).map_err(|e| e.to_string())?;
            f.sync_all().map_err(|e| e.to_string())?;
        }
        fs::rename(&tmp, path).map_err(|e| e.to_string())?;
        sync_parent(path)?;
        Ok(())
    }

    /// Explicitly authorize a physical/independent observation source identity (`A4`).
    /// Defaults to deny after restart until re-registered.
    pub fn register_trusted_source(&self, source_id: &str) -> Result<(), String> {
        if source_id.trim().is_empty() {
            return Err("source_id must be non-empty".to_string());
        }
        self.inner
            .lock()
            .trusted_sources
            .insert(source_id.to_string());
        Ok(())
    }

    /// Record an observation inside the trusted observation owner (`A4`).
    /// Rejects duplicate `observation_id` with conflicting contents and requires
    /// registered source authority for non-simulated observations.
    pub fn record_trusted_observation(&self, obs: TrustedObservationRecord) -> Result<(), String> {
        if obs.observation_id.trim().is_empty()
            || obs.source_id.trim().is_empty()
            || obs.observed_postcondition_digest.trim().is_empty()
        {
            return Err(
                "observation_id, source_id, and observed_postcondition_digest required".into(),
            );
        }
        let mut st = self.inner.lock();
        if !obs.simulated && !st.trusted_sources.contains(&obs.source_id) {
            return Err(format!(
                "untrusted observation source {:?}; register source before live verification",
                obs.source_id
            ));
        }
        if let Some(existing) = st.observations.get(&obs.observation_id) {
            if existing != &obs {
                return Err(format!(
                    "observation_id conflict: {:?} already recorded with different content",
                    obs.observation_id
                ));
            }
            return Ok(());
        }
        let mut candidate = st.observations.clone();
        candidate.insert(obs.observation_id.clone(), obs);
        Self::persist_observations_atomic(&st.observations_path, &candidate)?;
        st.observations = candidate;
        Ok(())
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

    /// Disabled for live verification/reward (`A4`): caller-supplied booleans cannot
    /// establish real-world effect success or emit rewards. Use
    /// [`Self::record_trusted_observation`] + [`Self::reconcile_from_trusted_observation_id`].
    #[deprecated(
        note = "caller-supplied boolean evidence is disabled for live reward; use reconcile_from_trusted_observation_id"
    )]
    pub fn reconcile_with_evidence(
        &self,
        _evidence: &IndependentOutcomeEvidence,
    ) -> Result<EffectRecord, String> {
        Err(
            "reconcile_with_evidence is disabled for live reward; record trusted observation and call reconcile_from_trusted_observation_id"
                .to_string(),
        )
    }

    /// Resolve outcome evidence strictly by `observation_id` from the trusted scoped
    /// observation owner (`A4`). Accepts NO caller boolean, NO caller expected digest,
    /// and enforces registered source authority + strict `allowed_use` allowlist.
    pub fn reconcile_from_trusted_observation_id(
        &self,
        operation_id: &str,
        observation_id: &str,
    ) -> Result<EffectRecord, String> {
        if observation_id.trim().is_empty() {
            return Err("observation_id must be non-empty".into());
        }
        let mut st = self.inner.lock();
        let Some(obs) = st.observations.get(observation_id).cloned() else {
            return Err(format!("unknown trusted observation_id {observation_id:?}"));
        };
        if obs.simulated || !is_eligible_verification_use(&obs.allowed_use) {
            return Err(format!(
                "observation ineligible for live effect verification (simulated={}, allowed_use={:?})",
                obs.simulated, obs.allowed_use
            ));
        }
        if !st.trusted_sources.contains(&obs.source_id) {
            return Err(format!(
                "untrusted observation source {:?}; source not authorized",
                obs.source_id
            ));
        }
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
        // Phase 2 #8: reconciliation NEVER auto-issues reward; caller must hold RewardIssuanceHandle!
        rec.reward_emitted = false;
        rec.detail = Some(format!(
            "runtime_derived_match={matched} source={} obs={}",
            obs.source_id, obs.observation_id
        ));
        st.ledger.upsert_and_persist(rec.clone())?;
        Ok(rec)
    }

    /// Disabled combined insert+verify method (`Phase 2 #8`): production callers must
    /// separate `ObservationIngestorHandle::ingest` -> `ReconciliationHandle::reconcile_by_ref`
    /// -> `RewardIssuanceHandle::issue_once`.
    #[deprecated(
        note = "combined insert+verify disabled; use separated ObservationIngestorHandle + ReconciliationHandle + RewardIssuanceHandle"
    )]
    pub fn reconcile_from_trusted_observation(
        &self,
        _operation_id: &str,
        _obs: &TrustedObservationRecord,
        _expected_postcondition_digest: &str,
    ) -> Result<EffectRecord, String> {
        Err(
            "combined insert+verify disabled; use separated ObservationIngestorHandle, ReconciliationHandle, and RewardIssuanceHandle"
                .to_string(),
        )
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
                    expected_postcondition_digest: expected_opt,
                    reward_state: RewardOutboxState::None,
                    reward_op_key: None,
                    reward_issued_ms: None,
                    reward_policy_version: None,
                    reward_decision_milli: None,
                    reward_evidence_digest: None,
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
                    expected_postcondition_digest: expected_opt,
                    reward_state: RewardOutboxState::None,
                    reward_op_key: None,
                    reward_issued_ms: None,
                    reward_policy_version: None,
                    reward_decision_milli: None,
                    reward_evidence_digest: None,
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
                        expected_postcondition_digest: expected_opt,
                        reward_state: RewardOutboxState::None,
                        reward_op_key: None,
                        reward_issued_ms: None,
                        reward_policy_version: None,
                        reward_decision_milli: None,
                        reward_evidence_digest: None,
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
                reward_state: RewardOutboxState::None,
                reward_op_key: None,
                reward_issued_ms: None,
                reward_policy_version: None,
                reward_decision_milli: None,
                reward_evidence_digest: None,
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
