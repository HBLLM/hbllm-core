//! M3/R2 durable, workspace-scoped, atomic cognitive turn coordinator (`R29-01`–`R29-07`).
//!
//! Shared source of truth for turn identity, sensor/memory validation, protected
//! `"sensor:"` namespace checks, graph staging, cancellation checkpoints, receipt
//! construction, and precise typed error translation (reused by `hbllm_hcir_cognition`).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use hbllm_hcir_codec::{lower_to_meaning_ir, MeaningIr};
use hbllm_hcir_graph::FastNode;
use hbllm_hcir_kernel::{Host, KernelError, WorkspaceHandle, WorkspaceRuntime};
use serde::{Deserialize, Serialize};

/// Protected prefix reserved for measured sensor observation node IDs (`E02`).
pub const SENSOR_NODE_PREFIX: &str = "sensor:";

/// Receipt kind tag for `TurnEngine` receipts (`R29-03`).
pub const VM_TURN_RECEIPT_KIND: &str = "vm_turn";

/// Measured sensor reading admitted during a turn.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SensorObservation {
    pub sensor_id: String,
    pub value: f64,
    pub unit: String,
}

/// Optional memory update requested by a turn.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct MemoryUpdate {
    pub node_id: String,
    pub label: String,
}

/// Terminal actuator decision (never executed without explicit authority).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionStatus {
    None,
    Denied,
}

/// Request payload for a single deterministic cognitive turn.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TurnRequest {
    pub idempotency_key: String,
    pub text_query: String,
    pub language_tag: Option<String>,
    pub sensor: Option<SensorObservation>,
    pub memory_update: Option<MemoryUpdate>,
    pub requested_actuator: Option<String>,
}

impl TurnRequest {
    /// Strict canonical payload digest (never substitutes a default digest on error).
    pub fn payload_digest(&self) -> Result<String, TurnError> {
        let bytes = serde_json::to_vec(self).map_err(|e| TurnError::Codec(e.to_string()))?;
        Ok(blake3::hash(&bytes).to_hex().to_string())
    }
}

/// Verified response emitted by [`TurnEngine`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TurnResponse {
    pub idempotency_key: String,
    pub payload_digest: String,
    pub meaning: MeaningIr,
    pub retrieved_node_count: usize,
    pub memory_committed: bool,
    pub sensor_recorded: bool,
    pub action_status: ActionStatus,
    pub revision_after: u64,
    pub receipt_digest: String,
    pub replayed: bool,
}

/// Precise typed errors preserved across `Kernel -> VM -> Cognition -> Node` (`R29-07`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TurnError {
    EmptyIdempotencyKey,
    IdempotencyPayloadMismatch,
    ReceiptKindMismatch,
    InvalidReceipt(String),
    UnsupportedReceiptVersion(u32),
    ReplayCapacityExceeded,
    StaleRevision,
    DirtyLocalState,
    StorageConflict,
    RecoveryConflict,
    OwnershipMismatch,
    IdentityCollision(String),
    CancellationBeforeCommit,
    CancellationAfterCommit(String),
    UncertainCommit(String),
    InvalidSensorValue,
    Codec(String),
    Kernel(KernelError),
}

/// Translate `KernelError` into precise typed `TurnError` without blanket `Conflict` collapse (`R29-07`).
pub fn map_kernel_error(err: KernelError) -> TurnError {
    match err {
        KernelError::IdempotencyMismatch => TurnError::IdempotencyPayloadMismatch,
        KernelError::ReceiptKindMismatch => TurnError::ReceiptKindMismatch,
        KernelError::InvalidReceipt(m) => TurnError::InvalidReceipt(m),
        KernelError::UnsupportedReceiptVersion(v) => TurnError::UnsupportedReceiptVersion(v),
        KernelError::ReplayCapacityExceeded => TurnError::ReplayCapacityExceeded,
        KernelError::StaleRevision => TurnError::StaleRevision,
        KernelError::DirtyLocalState => TurnError::DirtyLocalState,
        KernelError::Denied => TurnError::OwnershipMismatch,
        KernelError::Cancelled => TurnError::CancellationBeforeCommit,
        KernelError::UncertainCommit(m) => TurnError::UncertainCommit(m),
        KernelError::Conflict => TurnError::StorageConflict,
        other => TurnError::Kernel(other),
    }
}

impl From<KernelError> for TurnError {
    fn from(e: KernelError) -> Self {
        map_kernel_error(e)
    }
}

/// Deterministic staging phase hooks for mid-execution cancellation tests (`B04`, `R29-07`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TurnStageHook {
    BeforeStaging,
    AfterSensorStaging,
    AfterMemoryStaging,
    BeforeDurableCommit,
    AfterDurableCommitBeforeReturn,
}

/// Shared canonical request identity calculator (reused by `hbllm_hcir_cognition`).
pub fn compute_combined_digest(
    req: &TurnRequest,
    extra_context_digest: Option<&str>,
) -> Result<String, TurnError> {
    let base = req.payload_digest()?;
    Ok(match extra_context_digest {
        Some(ctx) => {
            let mut h = blake3::Hasher::new();
            h.update(base.as_bytes());
            h.update(b"::");
            h.update(ctx.as_bytes());
            h.finalize().to_hex().to_string()
        }
        None => base,
    })
}

/// Shared validation & staging helper (sensor bounds, `"sensor:"` namespace protection,
/// cancellation checkpoints). Reused by `hbllm_hcir_cognition` (`Phase E`).
pub fn stage_turn_nodes(
    req: &TurnRequest,
    meaning: &MeaningIr,
    cancel_token: Option<&Arc<AtomicBool>>,
    hook: Option<&dyn Fn(TurnStageHook)>,
) -> Result<(Vec<FastNode>, bool, bool), TurnError> {
    if let Some(s) = &req.sensor {
        if !s.value.is_finite() || s.sensor_id.is_empty() {
            return Err(TurnError::InvalidSensorValue);
        }
    }
    if let Some(m) = &req.memory_update {
        if m.node_id.starts_with(SENSOR_NODE_PREFIX) {
            return Err(TurnError::IdentityCollision(m.node_id.clone()));
        }
    }
    if let Some(cb) = hook {
        cb(TurnStageHook::BeforeStaging);
    }
    if cancel_token.is_some_and(|c| c.load(Ordering::SeqCst)) {
        return Err(TurnError::CancellationBeforeCommit);
    }

    let mut staged = Vec::new();
    let mut sensor_recorded = false;
    if let Some(s) = &req.sensor {
        let mut props = HashMap::new();
        props.insert("value".to_string(), s.value.to_string());
        props.insert("unit".to_string(), s.unit.clone());
        staged.push(FastNode {
            id: format!("{SENSOR_NODE_PREFIX}{}", s.sensor_id),
            node_type: "observation".to_string(),
            lifecycle: "ACTIVE".to_string(),
            properties: props,
            created_at: 0.0,
        });
        sensor_recorded = true;
        if let Some(cb) = hook {
            cb(TurnStageHook::AfterSensorStaging);
        }
        if cancel_token.is_some_and(|c| c.load(Ordering::SeqCst)) {
            return Err(TurnError::CancellationBeforeCommit);
        }
    }

    let mut memory_committed = false;
    if let Some(m) = &req.memory_update {
        let mut props = HashMap::new();
        props.insert("label".to_string(), m.label.clone());
        props.insert("lang".to_string(), meaning.language_tag.clone());
        staged.push(FastNode {
            id: m.node_id.clone(),
            node_type: "concept".to_string(),
            lifecycle: "ACTIVE".to_string(),
            properties: props,
            created_at: 0.0,
        });
        memory_committed = true;
        if let Some(cb) = hook {
            cb(TurnStageHook::AfterMemoryStaging);
        }
        if cancel_token.is_some_and(|c| c.load(Ordering::SeqCst)) {
            return Err(TurnError::CancellationBeforeCommit);
        }
    }

    Ok((staged, sensor_recorded, memory_committed))
}

/// Shared canonical `TurnResponse` builder (reused by `hbllm_hcir_cognition`).
pub fn build_turn_response(
    req: &TurnRequest,
    digest: &str,
    meaning: &MeaningIr,
    retrieved_node_count: usize,
    memory_committed: bool,
    sensor_recorded: bool,
    revision_after: u64,
) -> Result<TurnResponse, TurnError> {
    let action_status = if req.requested_actuator.is_some() {
        ActionStatus::Denied
    } else {
        ActionStatus::None
    };
    let receipt_bytes = serde_json::to_vec(&serde_json::json!({
        "key": req.idempotency_key,
        "payload": digest,
        "rev": revision_after,
        "action": action_status,
    }))
    .map_err(|e| TurnError::Codec(e.to_string()))?;
    Ok(TurnResponse {
        idempotency_key: req.idempotency_key.clone(),
        payload_digest: digest.to_string(),
        meaning: meaning.clone(),
        retrieved_node_count,
        memory_committed,
        sensor_recorded,
        action_status,
        revision_after,
        receipt_digest: blake3::hash(&receipt_bytes).to_hex().to_string(),
        replayed: false,
    })
}

/// Stateless workspace-scoped turn coordinator backed by kernel-owned replay state.
#[derive(Default)]
pub struct TurnEngine;

impl TurnEngine {
    pub fn new() -> Self {
        Self
    }

    /// **Authoritative durable production turn execution (`R29-01`–`R29-07`).**
    /// Checks durable replay BEFORE running `lower_to_meaning_ir` or staging!
    pub fn execute_durable_turn(
        &self,
        runtime: &mut WorkspaceRuntime,
        req: &TurnRequest,
        extra_context_digest: Option<&str>,
        cancel_token: Option<&Arc<AtomicBool>>,
        stage_hook: Option<&dyn Fn(TurnStageHook)>,
    ) -> Result<TurnResponse, TurnError> {
        if req.idempotency_key.is_empty() {
            return Err(TurnError::EmptyIdempotencyKey);
        }
        let digest = compute_combined_digest(req, extra_context_digest)?;

        // Phase C / R29-06: Check durable replay BEFORE any cognitive lowering or staging!
        if let Some(existing) = runtime.lookup_durable_replay_if_clean(
            VM_TURN_RECEIPT_KIND,
            &req.idempotency_key,
            &digest,
        )? {
            let mut replay: TurnResponse = serde_json::from_str(&existing.response_json)
                .map_err(|e| TurnError::InvalidReceipt(e.to_string()))?;
            replay.replayed = true;
            return Ok(replay);
        }

        // Only evaluate meaning & stage mutations for genuinely NEW requests!
        let meaning = lower_to_meaning_ir(&req.text_query, req.language_tag.as_deref());
        let (staged, sensor_recorded, memory_committed) =
            stage_turn_nodes(req, &meaning, cancel_token, stage_hook)?;

        let (rec, replayed) = runtime.execute_durable_turn(
            VM_TURN_RECEIPT_KIND,
            &req.idempotency_key,
            &digest,
            staged,
            |next_rev, predicted_count| {
                let resp = build_turn_response(
                    req,
                    &digest,
                    &meaning,
                    predicted_count,
                    memory_committed,
                    sensor_recorded,
                    next_rev,
                )
                .map_err(|e| KernelError::InvalidReceipt(format!("{e:?}")))?;
                serde_json::to_string(&resp).map_err(|e| KernelError::InvalidReceipt(e.to_string()))
            },
            || {
                if let Some(cb) = stage_hook {
                    cb(TurnStageHook::BeforeDurableCommit);
                }
                if cancel_token.is_some_and(|c| c.load(Ordering::SeqCst)) {
                    return Err(KernelError::Cancelled);
                }
                Ok(())
            },
        )?;

        let mut resp: TurnResponse = serde_json::from_str(&rec.response_json)
            .map_err(|e| TurnError::InvalidReceipt(e.to_string()))?;
        resp.replayed = replayed;

        if !replayed {
            if let Some(cb) = stage_hook {
                cb(TurnStageHook::AfterDurableCommitBeforeReturn);
            }
            if cancel_token.is_some_and(|c| c.load(Ordering::SeqCst)) {
                return Err(TurnError::CancellationAfterCommit(resp.receipt_digest));
            }
        }
        Ok(resp)
    }

    /// **Volatile / in-memory-only** workspace-scoped turn (NEVER persisted as durable truth).
    pub fn handle_turn(
        &self,
        host: &Host,
        ws: &WorkspaceHandle,
        req: &TurnRequest,
        cancel_token: Option<&Arc<AtomicBool>>,
    ) -> Result<TurnResponse, TurnError> {
        self.handle_turn_with_context(host, ws, req, None, cancel_token)
    }

    /// **Volatile / in-memory-only** variant folding an extra caller context digest.
    pub fn handle_turn_with_context(
        &self,
        host: &Host,
        ws: &WorkspaceHandle,
        req: &TurnRequest,
        extra_context_digest: Option<&str>,
        cancel_token: Option<&Arc<AtomicBool>>,
    ) -> Result<TurnResponse, TurnError> {
        if req.idempotency_key.is_empty() {
            return Err(TurnError::EmptyIdempotencyKey);
        }
        let digest = compute_combined_digest(req, extra_context_digest)?;

        if let Some(existing) =
            host.get_volatile_or_durable_replay_record(ws, &req.idempotency_key)?
        {
            if existing.receipt_kind != VM_TURN_RECEIPT_KIND {
                return Err(TurnError::ReceiptKindMismatch);
            }
            if existing.payload_digest != digest {
                return Err(TurnError::IdempotencyPayloadMismatch);
            }
            let mut replay: TurnResponse = serde_json::from_str(&existing.response_json)
                .map_err(|e| TurnError::InvalidReceipt(e.to_string()))?;
            replay.replayed = true;
            return Ok(replay);
        }

        let base_rev = host.tx_revision(ws)?;
        let meaning = lower_to_meaning_ir(&req.text_query, req.language_tag.as_deref());
        let (staged, sensor_recorded, memory_committed) =
            stage_turn_nodes(req, &meaning, cancel_token, None)?;

        let mut preview = ws.read_view().snapshot()?;
        for n in &staged {
            preview = preview.with_node_added(n.clone());
        }
        let expected_rev_after = base_rev.checked_add(1).ok_or(KernelError::Exhausted)?;
        let resp = build_turn_response(
            req,
            &digest,
            &meaning,
            preview.node_count(),
            memory_committed,
            sensor_recorded,
            expected_rev_after,
        )?;
        let resp_json =
            serde_json::to_string(&resp).map_err(|e| TurnError::Codec(e.to_string()))?;
        ws.commit_port().commit_turn_atomic(
            Some(base_rev),
            staged,
            VM_TURN_RECEIPT_KIND,
            req.idempotency_key.clone(),
            digest,
            resp_json,
        )?;
        Ok(resp)
    }
}
