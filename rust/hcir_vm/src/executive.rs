//! M3/R2 `EventBus`, `Scheduler`, `ExecutiveRuntime` (`G06`), and verified
//! `ResponsePlan` / `StreamSession` (`A06`, `A11`).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use crate::abi::CognitiveStatus;

static NEXT_EXEC_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

// ── Scoped EventBus ─────────────────────────────────────────────────────────

/// Delivery class governing bounded-queue overflow behavior on [`EventBus`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MessageClass {
    /// High-frequency lossy telemetry (drop-oldest allowed on full queue).
    Telemetry,
    /// Ordered state transition (reject newest on overflow; never punch holes).
    StateTransition,
    /// Command requiring explicit admission acknowledgement or rejection.
    Command,
    /// Safety-critical event (evict telemetry first; never silently discard).
    Safety,
    /// Learning feedback (durable admission or explicit rejection; never silently dropped).
    LearningFeedback,
}

/// Structured admission outcome returned by [`EventBus::publish_classified`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum PublishOutcome {
    Delivered { subscribers: usize },
    Duplicate,
    NoSubscriber,
    QueueFull { rejected_subscribers: usize },
    SafetyOverflow { rejected_subscribers: usize },
}

/// Security-scoped deduplication key: `(tenant_id, principal_id, topic, event_id)`.
type ScopedEventKey = (String, String, String, String);

/// Default bounded cap on deduplicated event identities kept per [`EventBus`].
pub const DEFAULT_MAX_SEEN_EVENTS: usize = 4096;

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct BusEvent {
    pub event_id: String,
    pub topic: String,
    pub tenant_id: String,
    pub principal_id: String,
    pub payload: serde_json::Value,
    pub sequence: u64,
}

#[derive(Clone, Debug)]
struct Subscription {
    topic: String,
    tenant_id: String,
    principal_id: String,
    active: bool,
    queue: VecDeque<(BusEvent, MessageClass)>,
}

/// Scoped, bounded-queue, security-scoped deduplicating event bus enforcing audience
/// isolation and message-class-aware overflow policies.
pub struct EventBus {
    max_queue_len: usize,
    max_seen_events: usize,
    subs: BTreeMap<String, Subscription>,
    seen_event_keys: BTreeSet<ScopedEventKey>,
    seen_order: VecDeque<ScopedEventKey>,
    pub dropped_telemetry_count: u64,
}

impl EventBus {
    pub fn new(max_queue_len: usize) -> Self {
        Self::with_dedup_limit(max_queue_len, DEFAULT_MAX_SEEN_EVENTS)
    }

    pub fn with_dedup_limit(max_queue_len: usize, max_seen_events: usize) -> Self {
        Self {
            max_queue_len: max_queue_len.max(1),
            max_seen_events: max_seen_events.max(1),
            subs: BTreeMap::new(),
            seen_event_keys: BTreeSet::new(),
            seen_order: VecDeque::new(),
            dropped_telemetry_count: 0,
        }
    }

    pub fn subscribe(
        &mut self,
        sub_id: impl Into<String>,
        topic: impl Into<String>,
        tenant_id: impl Into<String>,
        principal_id: impl Into<String>,
    ) {
        self.subs.insert(
            sub_id.into(),
            Subscription {
                topic: topic.into(),
                tenant_id: tenant_id.into(),
                principal_id: principal_id.into(),
                active: true,
                queue: VecDeque::new(),
            },
        );
    }

    pub fn revoke_subscriber(&mut self, sub_id: &str) {
        if let Some(sub) = self.subs.get_mut(sub_id) {
            sub.active = false;
            sub.queue.clear();
        }
    }

    pub fn has_active_subscriber(&self, topic: &str, tenant_id: &str, principal_id: &str) -> bool {
        self.subs.values().any(|sub| {
            sub.active
                && sub.topic == topic
                && sub.tenant_id == tenant_id
                && sub.principal_id == principal_id
        })
    }

    fn record_seen_scoped(&mut self, key: ScopedEventKey) -> bool {
        if !self.seen_event_keys.insert(key.clone()) {
            return false;
        }
        self.seen_order.push_back(key);
        while self.seen_order.len() > self.max_seen_events {
            if let Some(old) = self.seen_order.pop_front() {
                self.seen_event_keys.remove(&old);
            }
        }
        true
    }

    pub fn seen_count(&self) -> usize {
        self.seen_event_keys.len()
    }

    /// Publish with explicit [`MessageClass`] overflow policy and tenant+principal-scoped dedup.
    pub fn publish_classified(&mut self, ev: BusEvent, class: MessageClass) -> PublishOutcome {
        let key = (
            ev.tenant_id.clone(),
            ev.principal_id.clone(),
            ev.topic.clone(),
            ev.event_id.clone(),
        );
        if self.seen_event_keys.contains(&key) {
            return PublishOutcome::Duplicate;
        }
        let matching_ids: Vec<String> = self
            .subs
            .iter()
            .filter(|(_, sub)| {
                sub.active
                    && sub.topic == ev.topic
                    && sub.tenant_id == ev.tenant_id
                    && sub.principal_id == ev.principal_id
            })
            .map(|(id, _)| id.clone())
            .collect();
        if matching_ids.is_empty() {
            return PublishOutcome::NoSubscriber;
        }
        let mut delivered = 0usize;
        let mut rejected = 0usize;
        for id in matching_ids {
            let sub = self.subs.get_mut(&id).expect("sub exists");
            if sub.queue.len() >= self.max_queue_len {
                match class {
                    MessageClass::Telemetry => {
                        sub.queue.pop_front();
                        self.dropped_telemetry_count =
                            self.dropped_telemetry_count.saturating_add(1);
                        sub.queue.push_back((ev.clone(), class));
                        delivered += 1;
                    }
                    MessageClass::Safety => {
                        if let Some(idx) = sub
                            .queue
                            .iter()
                            .position(|(_, c)| *c == MessageClass::Telemetry)
                        {
                            sub.queue.remove(idx);
                            self.dropped_telemetry_count =
                                self.dropped_telemetry_count.saturating_add(1);
                            sub.queue.push_back((ev.clone(), class));
                            delivered += 1;
                        } else {
                            rejected += 1;
                        }
                    }
                    MessageClass::StateTransition
                    | MessageClass::Command
                    | MessageClass::LearningFeedback => {
                        rejected += 1;
                    }
                }
            } else {
                sub.queue.push_back((ev.clone(), class));
                delivered += 1;
            }
        }
        if delivered > 0 {
            self.record_seen_scoped(key);
        }
        if rejected > 0 {
            if class == MessageClass::Safety {
                PublishOutcome::SafetyOverflow {
                    rejected_subscribers: rejected,
                }
            } else {
                PublishOutcome::QueueFull {
                    rejected_subscribers: rejected,
                }
            }
        } else {
            PublishOutcome::Delivered {
                subscribers: delivered,
            }
        }
    }

    /// Publish an event strictly to active subscribers matching `(topic, tenant, principal)`.
    /// Deduplicates within `(tenant_id, principal_id, topic, event_id)` (never cross-tenant).
    pub fn publish(&mut self, ev: BusEvent) -> usize {
        match self.publish_classified(ev, MessageClass::Telemetry) {
            PublishOutcome::Delivered { subscribers } => subscribers,
            _ => 0,
        }
    }

    pub fn drain(&mut self, sub_id: &str) -> Vec<BusEvent> {
        let Some(sub) = self.subs.get_mut(sub_id) else {
            return Vec::new();
        };
        if !sub.active {
            return Vec::new();
        }
        sub.queue.drain(..).map(|(ev, _)| ev).collect()
    }
}

// ── Scoped Scheduler ────────────────────────────────────────────────────────

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ScheduledJob {
    pub job_id: String,
    pub tenant_id: String,
    pub principal_id: String,
    pub due_ms: u64,
    pub max_retries: u32,
    pub attempts: u32,
    pub payload: serde_json::Value,
    pub cancelled: bool,
    pub completed: bool,
}

/// Deterministic scoped job scheduler with revoke-while-queued, bounded attempts,
/// and non-idempotent uncertain-outcome hold.
///
/// **Contract for `ScheduledJob::max_retries`:** represents the **maximum total number
/// of execution attempts** (`attempts <= max_retries`; e.g. `max_retries = 1` runs once,
/// `max_retries = 2` allows 1 retry after failure, `max_retries = 0` runs zero times).
/// Non-idempotent jobs registered via [`Self::enqueue_non_idempotent`] that return `Err`
/// transition to `held_unknown` and are NEVER executed a second time.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Scheduler {
    jobs: BTreeMap<String, ScheduledJob>,
    executed_ids: BTreeSet<String>,
    #[serde(default)]
    non_idempotent_ids: BTreeSet<String>,
    #[serde(default)]
    held_unknown_ids: BTreeSet<String>,
}

impl Default for Scheduler {
    fn default() -> Self {
        Self::new()
    }
}

impl Scheduler {
    pub fn new() -> Self {
        Self {
            jobs: BTreeMap::new(),
            executed_ids: BTreeSet::new(),
            non_idempotent_ids: BTreeSet::new(),
            held_unknown_ids: BTreeSet::new(),
        }
    }

    pub fn enqueue(&mut self, job: ScheduledJob) -> Result<(), String> {
        if self.jobs.contains_key(&job.job_id) || self.executed_ids.contains(&job.job_id) {
            return Err(format!("duplicate job_id {:?}", job.job_id));
        }
        self.jobs.insert(job.job_id.clone(), job);
        Ok(())
    }

    /// Enqueue a non-idempotent job: if an attempt returns `Err` (uncertain outcome),
    /// the job is held permanently (`held_unknown`) rather than automatically retried.
    pub fn enqueue_non_idempotent(&mut self, job: ScheduledJob) -> Result<(), String> {
        let jid = job.job_id.clone();
        self.enqueue(job)?;
        self.non_idempotent_ids.insert(jid);
        Ok(())
    }

    pub fn is_held_unknown(&self, job_id: &str) -> bool {
        self.held_unknown_ids.contains(job_id)
    }

    pub fn revoke_principal(&mut self, tenant_id: &str, principal_id: &str) {
        for job in self.jobs.values_mut() {
            if job.tenant_id == tenant_id && job.principal_id == principal_id && !job.completed {
                job.cancelled = true;
            }
        }
    }

    /// Run all due, non-cancelled jobs deterministically; never executes a completed
    /// or non-idempotent `held_unknown` job twice.
    pub fn tick(
        &mut self,
        now_ms: u64,
        mut handler: impl FnMut(&ScheduledJob) -> Result<(), String>,
    ) -> Vec<(String, CognitiveStatus)> {
        let due_ids: Vec<String> = self
            .jobs
            .values()
            .filter(|j| {
                j.due_ms <= now_ms
                    && !j.cancelled
                    && !j.completed
                    && !self.held_unknown_ids.contains(&j.job_id)
            })
            .map(|j| j.job_id.clone())
            .collect();
        let mut results = Vec::new();
        for id in due_ids {
            if let Some(job) = self.jobs.get_mut(&id) {
                if job.attempts >= job.max_retries {
                    job.cancelled = true;
                    results.push((id, CognitiveStatus::BudgetExhausted));
                    continue;
                }
                job.attempts += 1;
                match handler(job) {
                    Ok(()) => {
                        job.completed = true;
                        self.executed_ids.insert(id.clone());
                        results.push((id, CognitiveStatus::Ok));
                    }
                    Err(_) => {
                        if self.non_idempotent_ids.contains(&id) {
                            job.cancelled = true;
                            self.held_unknown_ids.insert(id.clone());
                            results.push((id, CognitiveStatus::UnknownOutcome));
                        } else if job.attempts >= job.max_retries {
                            job.cancelled = true;
                            results.push((id, CognitiveStatus::Failed));
                        } else {
                            results.push((id, CognitiveStatus::UnknownOutcome));
                        }
                    }
                }
            }
        }
        results
    }
}

// ── G06 · ExecutiveRuntime consolidation quarantine ─────────────────────────

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConsolidationState {
    Running,
    Committed,
    QuarantinedUncertain,
    Failed,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ConsolidationBatch {
    pub batch_seq: u64,
    pub tx_digest: String,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ConsolidationRun {
    pub run_id: String,
    pub expected_batches: u64,
    pub recorded_batches: BTreeMap<u64, String>,
    pub state: ConsolidationState,
    pub promoted: bool,
    pub quarantine_reason: Option<String>,
}

/// Durable executive runtime guaranteeing `G06` uncertainty quarantine without
/// global rollback or duplicate promotion across restarts.
pub struct ExecutiveRuntime {
    path: PathBuf,
    runs: BTreeMap<String, ConsolidationRun>,
}

impl ExecutiveRuntime {
    pub fn open_or_create(path: impl Into<PathBuf>) -> Result<Self, String> {
        let path = path.into();
        let runs = if path.exists() {
            let raw = fs::read_to_string(&path).map_err(|e| e.to_string())?;
            serde_json::from_str(&raw).map_err(|e| e.to_string())?
        } else {
            BTreeMap::new()
        };
        Ok(Self { path, runs })
    }

    pub fn run_state(&self, run_id: &str) -> Option<&ConsolidationRun> {
        self.runs.get(run_id)
    }

    pub fn begin_run(&mut self, run_id: &str, expected_batches: u64) -> Result<(), String> {
        if expected_batches == 0 {
            return Err("expected_batches must be > 0".to_string());
        }
        if self.runs.contains_key(run_id) {
            return Ok(()); // idempotent across retries/restarts
        }
        self.runs.insert(
            run_id.to_string(),
            ConsolidationRun {
                run_id: run_id.to_string(),
                expected_batches,
                recorded_batches: BTreeMap::new(),
                state: ConsolidationState::Running,
                promoted: false,
                quarantine_reason: None,
            },
        );
        self.persist()
    }

    /// Record a batch commit; conflicting digests, duplicate promotions, or late completions
    /// after quarantine/commit are quarantined explicitly without erasing prior batches.
    pub fn record_batch(&mut self, run_id: &str, batch: ConsolidationBatch) -> Result<(), String> {
        let Some(run) = self.runs.get_mut(run_id) else {
            return Err(format!("unknown consolidation run {run_id:?}"));
        };
        if run.state == ConsolidationState::Committed {
            // Late completion after commit cannot trigger a second promotion.
            return Ok(());
        }
        if batch.batch_seq == 0 || batch.batch_seq > run.expected_batches {
            run.state = ConsolidationState::QuarantinedUncertain;
            run.quarantine_reason = Some(format!(
                "out-of-range batch sequence {} (expected 1..={})",
                batch.batch_seq, run.expected_batches
            ));
            return self.persist();
        }
        if let Some(existing) = run.recorded_batches.get(&batch.batch_seq) {
            if existing != &batch.tx_digest {
                run.state = ConsolidationState::QuarantinedUncertain;
                run.quarantine_reason = Some(format!(
                    "conflicting tx_digest on batch {}: {} vs {}",
                    batch.batch_seq, existing, batch.tx_digest
                ));
            }
            return self.persist();
        }
        if run.recorded_batches.values().any(|d| d == &batch.tx_digest) {
            run.state = ConsolidationState::QuarantinedUncertain;
            run.quarantine_reason = Some(format!(
                "duplicate tx_digest {} reused on batch {}",
                batch.tx_digest, batch.batch_seq
            ));
            return self.persist();
        }
        if run.state == ConsolidationState::QuarantinedUncertain {
            run.recorded_batches
                .insert(batch.batch_seq, batch.tx_digest);
            return self.persist();
        }
        run.recorded_batches
            .insert(batch.batch_seq, batch.tx_digest);
        self.persist()
    }

    /// Verify contiguous batch coverage `1..=expected_batches` against the durable log
    /// before finalizing terminal status. Missing batches quarantine the run without rollback.
    pub fn finalize_run(
        &mut self,
        run_id: &str,
        durable_tx_digests: &BTreeSet<String>,
    ) -> Result<ConsolidationState, String> {
        let Some(run) = self.runs.get_mut(run_id) else {
            return Err(format!("unknown consolidation run {run_id:?}"));
        };
        if run.state == ConsolidationState::Committed && run.promoted {
            return Ok(ConsolidationState::Committed); // idempotent; never promotes twice
        }
        if run.state == ConsolidationState::QuarantinedUncertain {
            return Ok(ConsolidationState::QuarantinedUncertain);
        }
        for seq in 1..=run.expected_batches {
            match run.recorded_batches.get(&seq) {
                None => {
                    run.state = ConsolidationState::QuarantinedUncertain;
                    run.quarantine_reason = Some(format!("missing batch {seq}"));
                    self.persist()?;
                    return Ok(ConsolidationState::QuarantinedUncertain);
                }
                Some(digest) if !durable_tx_digests.contains(digest) => {
                    run.state = ConsolidationState::QuarantinedUncertain;
                    run.quarantine_reason = Some(format!(
                        "batch {seq} digest {digest} absent from durable tx log"
                    ));
                    self.persist()?;
                    return Ok(ConsolidationState::QuarantinedUncertain);
                }
                _ => {}
            }
        }
        run.state = ConsolidationState::Committed;
        run.promoted = true;
        self.persist()?;
        Ok(ConsolidationState::Committed)
    }

    fn persist(&self) -> Result<(), String> {
        if let Some(parent) = self.path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
        }
        let seq = NEXT_EXEC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = self
            .path
            .with_extension(format!("tmp.{}.{seq}", std::process::id()));
        let bytes = serde_json::to_vec_pretty(&self.runs).map_err(|e| e.to_string())?;
        let write_res = (|| -> Result<(), String> {
            let mut f = File::create(&tmp).map_err(|e| e.to_string())?;
            f.write_all(&bytes).map_err(|e| e.to_string())?;
            f.sync_all().map_err(|e| e.to_string())?;
            Ok(())
        })();
        if let Err(err) = write_res {
            let _ = fs::remove_file(&tmp);
            return Err(err);
        }
        if let Err(e) = fs::rename(&tmp, &self.path) {
            let _ = fs::remove_file(&tmp);
            return Err(e.to_string());
        }
        sync_dir(&self.path);
        Ok(())
    }
}

#[cfg(unix)]
fn sync_dir(path: &Path) {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            if let Ok(dir) = File::open(parent) {
                let _ = dir.sync_all();
            }
        }
    }
}

#[cfg(not(unix))]
fn sync_dir(_path: &Path) {}

// ── A11 · Verified ResponsePlan & streaming with mid-stream revocation ──────

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EpistemicSupport {
    RetrievedOnly,
    Entailed,
    Uncertain,
    Abstained,
    Conflicting,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResponseClaim {
    pub text: String,
    pub support: EpistemicSupport,
    pub polarity: String,
    #[serde(default)]
    pub unit: Option<String>,
    #[serde(default)]
    pub citations: Vec<String>,
    #[serde(default)]
    pub uncertainty: Option<f64>,
}

/// Verified immutable `ResponsePlan` rendered identically across non-stream & SSE/WS transports.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResponsePlan {
    pub turn_id: String,
    pub receipt_digest: String,
    pub status: CognitiveStatus,
    pub claims: Vec<ResponseClaim>,
    pub action_status: String,
    pub plan_digest: String,
}

impl ResponsePlan {
    pub fn build(
        turn_id: impl Into<String>,
        receipt_digest: impl Into<String>,
        status: CognitiveStatus,
        claims: Vec<ResponseClaim>,
        action_status: impl Into<String>,
    ) -> Result<Self, String> {
        let turn_id = turn_id.into();
        let receipt_digest = receipt_digest.into();
        let action_status = action_status.into();
        let raw = serde_json::to_vec(&serde_json::json!({
            "turn_id": turn_id,
            "receipt_digest": receipt_digest,
            "status": status,
            "claims": claims,
            "action_status": action_status,
        }))
        .map_err(|e| e.to_string())?;
        Ok(Self {
            turn_id,
            receipt_digest,
            status,
            claims,
            action_status,
            plan_digest: blake3::hash(&raw).to_hex().to_string(),
        })
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResponseStreamChunk {
    pub seq: usize,
    pub text: Option<String>,
    pub is_final: bool,
    pub terminal_status: Option<CognitiveStatus>,
    pub plan_digest: String,
}

/// Renders an already-verified `ResponsePlan` without re-executing cognition (`A11`).
/// Checks live scope on every emitted chunk so mid-stream revocation terminates with `Denied`.
pub struct StreamSession {
    plan: ResponsePlan,
    cursor: usize,
    terminated: bool,
}

impl StreamSession {
    pub fn new(plan: ResponsePlan) -> Self {
        Self {
            plan,
            cursor: 0,
            terminated: false,
        }
    }

    pub fn next_chunk(&mut self, scope_still_valid: bool) -> Option<ResponseStreamChunk> {
        if self.terminated {
            return None;
        }
        if !scope_still_valid {
            self.terminated = true;
            return Some(ResponseStreamChunk {
                seq: self.cursor,
                text: None,
                is_final: true,
                terminal_status: Some(CognitiveStatus::Denied),
                plan_digest: self.plan.plan_digest.clone(),
            });
        }
        if let Some(claim) = self.plan.claims.get(self.cursor) {
            let seq = self.cursor;
            self.cursor += 1;
            Some(ResponseStreamChunk {
                seq,
                text: Some(claim.text.clone()),
                is_final: false,
                terminal_status: None,
                plan_digest: self.plan.plan_digest.clone(),
            })
        } else {
            self.terminated = true;
            Some(ResponseStreamChunk {
                seq: self.cursor,
                text: None,
                is_final: true,
                terminal_status: Some(self.plan.status),
                plan_digest: self.plan.plan_digest.clone(),
            })
        }
    }
}
