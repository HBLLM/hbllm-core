//! M3/R2 durable, workspace-scoped, atomic cognitive turn coordinator (`B01`–`B04`, `E02`).
//!
//! - Production path: [`TurnEngine::execute_durable_turn`] routes through M1's
//!   `WorkspaceRuntime::execute_durable_turn` (single write-ahead durable transaction
//!   boundary storing kernel-owned `DurableReplayRecord`s — zero `optional_extensions`,
//!   zero commit-then-persist gap).
//! - In-memory path: [`TurnEngine::handle_turn`] / [`TurnEngine::handle_turn_with_context`]
//!   are explicitly **in-memory-only** convenience operations backed by kernel-owned
//!   `CommitPort::commit_turn_atomic` (no disk durability claim).
//! - Sensor observations live in the protected `"sensor:"` namespace and cannot collide
//!   with user `memory_update.node_id` (`E02`, `R28-18`).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use hbllm_hcir_codec::{lower_to_meaning_ir, MeaningIr};
use hbllm_hcir_graph::FastNode;
use hbllm_hcir_kernel::{Host, KernelError, WorkspaceHandle, WorkspaceRuntime};
use serde::{Deserialize, Serialize};

/// Protected prefix reserved for measured sensor observation node IDs (`E02`).
pub const SENSOR_NODE_PREFIX: &str = "sensor:";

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

/// Errors emitted by [`TurnEngine`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TurnError {
    EmptyIdempotencyKey,
    IdempotencyPayloadMismatch,
    IdentityCollision(String),
    Cancelled,
    InvalidSensorValue,
    Codec(String),
    Kernel(KernelError),
}

impl From<KernelError> for TurnError {
    fn from(e: KernelError) -> Self {
        match e {
            KernelError::Conflict => TurnError::IdempotencyPayloadMismatch,
            other => TurnError::Kernel(other),
        }
    }
}

/// Deterministic staging phase hooks for mid-execution cancellation tests (`B04`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TurnStageHook {
    BeforeStaging,
    AfterSensorStaging,
    AfterMemoryStaging,
    BeforeDurableCommit,
    AfterDurableCommitBeforeReturn,
}

fn compute_combined_digest(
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

fn stage_turn_nodes(
    req: &TurnRequest,
    meaning: &MeaningIr,
    cancel_token: Option<&Arc<AtomicBool>>,
    hook: Option<&dyn Fn(TurnStageHook)>,
) -> Result<(Vec<FastNode>, bool, bool), TurnError> {
    if let Some(s) = &req.sensor {
        if !s.value.is_finite() {
            return Err(TurnError::InvalidSensorValue);
        }
        if s.sensor_id.is_empty() {
            return Err(TurnError::InvalidSensorValue);
        }
    }
    // Reject sensor/memory namespace collision explicitly (`E02`, `R28-18`).
    if let Some(m) = &req.memory_update {
        if m.node_id.starts_with(SENSOR_NODE_PREFIX) {
            return Err(TurnError::IdentityCollision(m.node_id.clone()));
        }
    }
    if let Some(cb) = hook {
        cb(TurnStageHook::BeforeStaging);
    }
    if cancel_token.is_some_and(|c| c.load(Ordering::SeqCst)) {
        return Err(TurnError::Cancelled);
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
            return Err(TurnError::Cancelled);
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
            return Err(TurnError::Cancelled);
        }
    }

    Ok((staged, sensor_recorded, memory_committed))
}

fn build_response(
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

    /// **Authoritative durable production turn execution (`B01`–`B04`).**
    /// Persists staged nodes + kernel-owned replay record through M1's write-ahead
    /// private candidate architecture BEFORE exposing live state or returning `Ok`.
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
        let meaning = lower_to_meaning_ir(&req.text_query, req.language_tag.as_deref());
        let (staged, sensor_recorded, memory_committed) =
            stage_turn_nodes(req, &meaning, cancel_token, stage_hook)?;

        let (rec, replayed) = runtime
            .execute_durable_turn(
                &req.idempotency_key,
                &digest,
                staged,
                |next_rev, predicted_count| {
                    let resp = build_response(
                        req,
                        &digest,
                        &meaning,
                        predicted_count,
                        memory_committed,
                        sensor_recorded,
                        next_rev,
                    )
                    .map_err(|e| KernelError::Codec(format!("{e:?}")))?;
                    serde_json::to_string(&resp).map_err(|e| KernelError::Codec(e.to_string()))
                },
                || {
                    if let Some(cb) = stage_hook {
                        cb(TurnStageHook::BeforeDurableCommit);
                    }
                    if cancel_token.is_some_and(|c| c.load(Ordering::SeqCst)) {
                        return Err(KernelError::Codec("TURN_CANCELLED".to_string()));
                    }
                    Ok(())
                },
            )
            .map_err(|e| match e {
                KernelError::Codec(msg) if msg == "TURN_CANCELLED" => TurnError::Cancelled,
                KernelError::Conflict => TurnError::IdempotencyPayloadMismatch,
                other => TurnError::Kernel(other),
            })?;
        let mut resp: TurnResponse = serde_json::from_str(&rec.response_json)
            .map_err(|e| TurnError::Codec(e.to_string()))?;
        resp.replayed = replayed;

        if !replayed {
            if let Some(cb) = stage_hook {
                cb(TurnStageHook::AfterDurableCommitBeforeReturn);
            }
            if cancel_token.is_some_and(|c| c.load(Ordering::SeqCst)) {
                return Err(TurnError::Cancelled);
            }
        }
        Ok(resp)
    }

    /// **In-memory-only** workspace-scoped turn (does NOT persist to disk; use
    /// [`Self::execute_durable_turn`] for durable production execution).
    pub fn handle_turn(
        &self,
        host: &Host,
        ws: &WorkspaceHandle,
        req: &TurnRequest,
        cancel_token: Option<&Arc<AtomicBool>>,
    ) -> Result<TurnResponse, TurnError> {
        self.handle_turn_with_context(host, ws, req, None, cancel_token)
    }

    /// **In-memory-only** variant folding an extra caller context digest (`E01`).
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

        if let Some(existing) = host.get_replay_record(ws, &req.idempotency_key)? {
            if existing.payload_digest != digest {
                return Err(TurnError::IdempotencyPayloadMismatch);
            }
            let mut replay: TurnResponse = serde_json::from_str(&existing.response_json)
                .map_err(|e| TurnError::Codec(e.to_string()))?;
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
        let resp = build_response(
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
            req.idempotency_key.clone(),
            digest,
            resp_json,
        )?;
        Ok(resp)
    }
}
