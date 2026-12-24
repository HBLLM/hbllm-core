//! First complete M3/R2 application turn slice:
//! idempotency ledger, multilingual `MeaningIr` lowering, measured sensor admission,
//! scoped memory commit through `hbllm_hcir_kernel`, and denied actuator gating.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use hbllm_hcir_codec::{lower_to_meaning_ir, MeaningIr};
use hbllm_hcir_graph::FastNode;
use hbllm_hcir_kernel::{Host, KernelError, WorkspaceHandle};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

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

/// Errors emitted by [`TurnEngine`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TurnError {
    IdempotencyPayloadMismatch,
    Cancelled,
    InvalidSensorValue,
    Kernel(KernelError),
}

impl From<KernelError> for TurnError {
    fn from(e: KernelError) -> Self {
        TurnError::Kernel(e)
    }
}

/// Thread-safe turn coordinator enforcing exactly-once durable execution per idempotency key.
pub struct TurnEngine {
    ledger: Mutex<BTreeMap<String, (String, TurnResponse)>>,
}

impl Default for TurnEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl TurnEngine {
    pub fn new() -> Self {
        Self {
            ledger: Mutex::new(BTreeMap::new()),
        }
    }

    /// Execute one end-to-end cognitive turn through `host`/`ws` authority.
    pub fn handle_turn(
        &self,
        host: &Host,
        ws: &WorkspaceHandle,
        req: &TurnRequest,
        cancel_token: Option<&Arc<AtomicBool>>,
    ) -> Result<TurnResponse, TurnError> {
        if cancel_token.is_some_and(|c| c.load(Ordering::SeqCst)) {
            return Err(TurnError::Cancelled);
        }
        let digest = req.payload_digest();
        // Verify scope & read authority before returning any cached idempotency hit!
        let _rev_check = host.tx_revision(ws)?;

        let mut ledger = self.ledger.lock();
        if let Some((stored_digest, cached)) = ledger.get(&req.idempotency_key) {
            if stored_digest != &digest {
                return Err(TurnError::IdempotencyPayloadMismatch);
            }
            let mut replay = cached.clone();
            replay.replayed = true;
            return Ok(replay);
        }

        if let Some(ref s) = req.sensor {
            if !s.value.is_finite() {
                return Err(TurnError::InvalidSensorValue);
            }
        }

        let meaning = lower_to_meaning_ir(&req.text_query, req.language_tag.as_deref());
        let port = ws.commit_port();

        let mut sensor_recorded = false;
        if let Some(ref s) = req.sensor {
            let mut props = HashMap::new();
            props.insert("value".to_string(), s.value.to_string());
            props.insert("unit".to_string(), s.unit.clone());
            port.upsert_node(FastNode {
                id: format!("sensor:{}", s.sensor_id),
                node_type: "observation".to_string(),
                lifecycle: "ACTIVE".to_string(),
                properties: props,
                created_at: 1.0,
            })?;
            sensor_recorded = true;
        }

        if cancel_token.is_some_and(|c| c.load(Ordering::SeqCst)) {
            return Err(TurnError::Cancelled);
        }

        let mut memory_committed = false;
        if let Some(ref m) = req.memory_update {
            let mut props = HashMap::new();
            props.insert("label".to_string(), m.label.clone());
            props.insert("lang".to_string(), meaning.language_tag.clone());
            port.upsert_node(FastNode {
                id: m.node_id.clone(),
                node_type: "concept".to_string(),
                lifecycle: "ACTIVE".to_string(),
                properties: props,
                created_at: 1.0,
            })?;
            memory_committed = true;
        }

        let retrieved_node_count = ws.read_view().node_count()?;
        let revision_after = host.tx_revision(ws)?;
        // Actuators are denied by default unless explicitly authorized by a separate capability.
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
        .unwrap_or_default();
        let resp = TurnResponse {
            idempotency_key: req.idempotency_key.clone(),
            payload_digest: digest.clone(),
            meaning,
            retrieved_node_count,
            memory_committed,
            sensor_recorded,
            action_status,
            revision_after,
            receipt_digest: blake3::hash(&receipt_bytes).to_hex().to_string(),
            replayed: false,
        };
        ledger.insert(req.idempotency_key.clone(), (digest, resp.clone()));
        Ok(resp)
    }
}
