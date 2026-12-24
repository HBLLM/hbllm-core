//! M3/R2 durable, workspace-scoped, atomic cognitive turn coordinator (`D01`–`D03`).
//!
//! Replay state lives exclusively inside the authoritative M1 workspace
//! (`optional_extensions["turn_receipt:<key>"]`) committed atomically alongside
//! staged sensor/memory mutations via `CommitPort::commit_turn_atomic`.
//! Zero process-local replay caches, zero duplicate databases.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use hbllm_hcir_codec::{lower_to_meaning_ir, MeaningIr};
use hbllm_hcir_graph::FastNode;
use hbllm_hcir_kernel::{Host, KernelError, WorkspaceHandle};
use serde::{Deserialize, Serialize};

/// Prefix used inside authoritative workspace `optional_extensions` for durable turn receipts.
pub const TURN_RECEIPT_EXT_PREFIX: &str = "turn_receipt:";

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
    pub fn payload_digest(&self) -> String {
        let bytes = serde_json::to_vec(self).unwrap_or_default();
        blake3::hash(&bytes).to_hex().to_string()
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

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct DurableTurnRecord {
    payload_digest: String,
    response: TurnResponse,
}

/// Errors emitted by [`TurnEngine`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TurnError {
    EmptyIdempotencyKey,
    IdempotencyPayloadMismatch,
    Cancelled,
    InvalidSensorValue,
    Codec(String),
    Kernel(KernelError),
}

impl From<KernelError> for TurnError {
    fn from(e: KernelError) -> Self {
        TurnError::Kernel(e)
    }
}

/// Stateless workspace-scoped turn coordinator backed by durable M1 workspace state.
#[derive(Default)]
pub struct TurnEngine;

impl TurnEngine {
    pub fn new() -> Self {
        Self
    }

    pub fn receipt_key(idempotency_key: &str) -> String {
        format!("{TURN_RECEIPT_EXT_PREFIX}{idempotency_key}")
    }

    /// Execute one atomic, workspace-scoped, durable cognitive turn.
    pub fn handle_turn(
        &self,
        host: &Host,
        ws: &WorkspaceHandle,
        req: &TurnRequest,
        cancel_token: Option<&Arc<AtomicBool>>,
    ) -> Result<TurnResponse, TurnError> {
        self.handle_turn_with_context(host, ws, req, None, cancel_token)
    }

    /// Same as [`Self::handle_turn`] but folds an extra caller payload digest (e.g., M4
    /// integrated SNN/fuzzy/planning/policy inputs) into the authoritative replay identity (`E01`).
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
        if cancel_token.is_some_and(|c| c.load(Ordering::SeqCst)) {
            return Err(TurnError::Cancelled);
        }

        let digest = match extra_context_digest {
            Some(ctx) => {
                let mut h = blake3::Hasher::new();
                h.update(req.payload_digest().as_bytes());
                h.update(b"::");
                h.update(ctx.as_bytes());
                h.finalize().to_hex().to_string()
            }
            None => req.payload_digest(),
        };

        // Check scope authority & durable workspace replay ledger BEFORE mutating anything!
        let rkey = Self::receipt_key(&req.idempotency_key);
        let exts = host.optional_extensions(ws)?;
        if let Some(raw) = exts.get(&rkey) {
            let rec: DurableTurnRecord =
                serde_json::from_str(raw).map_err(|e| TurnError::Codec(e.to_string()))?;
            if rec.payload_digest != digest {
                return Err(TurnError::IdempotencyPayloadMismatch);
            }
            let mut replay = rec.response;
            replay.replayed = true;
            return Ok(replay);
        }

        if let Some(ref s) = req.sensor {
            if !s.value.is_finite() {
                return Err(TurnError::InvalidSensorValue);
            }
        }

        let base_rev = host.tx_revision(ws)?;
        let meaning = lower_to_meaning_ir(&req.text_query, req.language_tag.as_deref());

        // Stage ALL mutations privately before touching live workspace state (`D03`).
        let mut staged_nodes = Vec::new();
        let mut sensor_recorded = false;
        if let Some(ref s) = req.sensor {
            let mut props = HashMap::new();
            props.insert("value".to_string(), s.value.to_string());
            props.insert("unit".to_string(), s.unit.clone());
            staged_nodes.push(FastNode {
                id: format!("sensor:{}", s.sensor_id),
                node_type: "observation".to_string(),
                lifecycle: "ACTIVE".to_string(),
                properties: props,
                created_at: 0.0,
            });
            sensor_recorded = true;
        }

        // Cancellation check AFTER staging, BEFORE single atomic commit boundary (`D03`).
        if cancel_token.is_some_and(|c| c.load(Ordering::SeqCst)) {
            return Err(TurnError::Cancelled);
        }

        let mut memory_committed = false;
        if let Some(ref m) = req.memory_update {
            let mut props = HashMap::new();
            props.insert("label".to_string(), m.label.clone());
            props.insert("lang".to_string(), meaning.language_tag.clone());
            staged_nodes.push(FastNode {
                id: m.node_id.clone(),
                node_type: "concept".to_string(),
                lifecycle: "ACTIVE".to_string(),
                properties: props,
                created_at: 0.0,
            });
            memory_committed = true;
        }

        // Predict final node count cleanly from snapshot + staged additions.
        let mut preview = ws.read_view().snapshot()?;
        for n in &staged_nodes {
            preview = preview.with_node_added(n.clone());
        }
        let retrieved_node_count = preview.node_count();

        let action_status = if req.requested_actuator.is_some() {
            ActionStatus::Denied
        } else {
            ActionStatus::None
        };

        let expected_rev_after = base_rev.checked_add(1).ok_or(KernelError::Exhausted)?;
        let receipt_bytes = serde_json::to_vec(&serde_json::json!({
            "key": req.idempotency_key,
            "payload": digest,
            "rev": expected_rev_after,
            "action": action_status,
        }))
        .map_err(|e| TurnError::Codec(e.to_string()))?;
        let resp = TurnResponse {
            idempotency_key: req.idempotency_key.clone(),
            payload_digest: digest.clone(),
            meaning,
            retrieved_node_count,
            memory_committed,
            sensor_recorded,
            action_status,
            revision_after: expected_rev_after,
            receipt_digest: blake3::hash(&receipt_bytes).to_hex().to_string(),
            replayed: false,
        };
        let dur_rec = DurableTurnRecord {
            payload_digest: digest,
            response: resp.clone(),
        };
        let dur_json =
            serde_json::to_string(&dur_rec).map_err(|e| TurnError::Codec(e.to_string()))?;

        // Single atomic transaction committing staged nodes + durable replay receipt together!
        let (committed_rev, _hash) =
            ws.commit_port()
                .commit_turn_atomic(Some(base_rev), staged_nodes, rkey, dur_json)?;
        debug_assert_eq!(committed_rev, expected_rev_after);
        Ok(resp)
    }
}
