//! Integrated M4/R3 multimodal cognitive turn (`E01`–`E04`).
//!
//! - Production durable execution: [`IntegratedRuntime::execute_durable_turn`] persists
//!   staged observations, memory updates, and the **exact complete `IntegratedReceipt`**
//!   inside M1's kernel-owned replay state through `WorkspaceRuntime::execute_durable_turn`.
//! - Replay never recomputes or substitutes a default digest (`E01`).
//! - Sensor observations stay isolated in `"sensor:"` namespace (`E02`).
//! - `plan_steps` actively gate commit; `snn_spike_count` and `fuzzy_combined_grade`
//!   are deterministic receipt fields (full world-model arbitration remains future M4 work).

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use hbllm_compute::kernels::snn_step_lif_core;
use hbllm_hcir_kernel::{Host, KernelError, WorkspaceRuntime};
use hbllm_hcir_vm::{
    MemoryUpdate, SensorObservation, TurnEngine, TurnError, TurnRequest, TurnResponse,
    TurnStageHook,
};
use serde::{Deserialize, Serialize};

use crate::fuzzy::{apply_hedge, fuzzy_and, Hedge, TNorm};
use crate::planning::{validate_and_order_plan, PlanError, PlanStep};

/// Single multimodal integrated turn request.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IntegratedRequest {
    pub idempotency_key: String,
    pub text_query: String,
    pub language_tag: Option<String>,
    pub sensor: Option<SensorObservation>,
    pub memory_update: Option<MemoryUpdate>,
    pub requested_actuator: Option<String>,
    #[serde(default)]
    pub snn_stimulus: Vec<f32>,
    #[serde(default)]
    pub fuzzy_grades: Option<(f64, f64)>,
    #[serde(default = "default_tnorm")]
    pub tnorm: TNorm,
    #[serde(default = "default_hedge")]
    pub hedge: Hedge,
    #[serde(default)]
    pub plan_steps: Vec<PlanStep>,
    #[serde(default)]
    pub plan_budget_limit: u64,
    #[serde(default)]
    pub policy_version: String,
    #[serde(default)]
    pub knowledge_version: String,
}

fn default_tnorm() -> TNorm {
    TNorm::Product
}

fn default_hedge() -> Hedge {
    Hedge::Somewhat
}

impl IntegratedRequest {
    /// Strict canonical BLAKE3 digest covering ALL integrated inputs (`E01`).
    /// Never substitutes a default digest on serialization error!
    pub fn context_digest(
        &self,
        satisfied_facts: &BTreeSet<String>,
    ) -> Result<String, IntegratedError> {
        let bytes = serde_json::to_vec(&serde_json::json!({
            "snn_stimulus": self.snn_stimulus,
            "fuzzy_grades": self.fuzzy_grades,
            "tnorm": self.tnorm,
            "hedge": self.hedge,
            "plan_steps": self.plan_steps,
            "plan_budget_limit": self.plan_budget_limit,
            "policy_version": self.policy_version,
            "knowledge_version": self.knowledge_version,
            "satisfied_facts": satisfied_facts,
        }))
        .map_err(|e| IntegratedError::Codec(e.to_string()))?;
        Ok(blake3::hash(&bytes).to_hex().to_string())
    }
}

/// Verified integrated receipt linking every subsystem under one turn identity.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IntegratedReceipt {
    pub turn: TurnResponse,
    pub snn_spike_count: Option<usize>,
    pub fuzzy_combined_grade: Option<f64>,
    pub plan_order: Vec<String>,
    pub plan_total_cost: u64,
    pub integrated_digest: String,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum IntegratedError {
    Snn(&'static str),
    Fuzzy(&'static str),
    Plan(PlanError),
    Turn(TurnError),
    Codec(String),
}

impl From<PlanError> for IntegratedError {
    fn from(e: PlanError) -> Self {
        IntegratedError::Plan(e)
    }
}

impl From<TurnError> for IntegratedError {
    fn from(e: TurnError) -> Self {
        IntegratedError::Turn(e)
    }
}

struct SubsystemEval {
    snn_spike_count: Option<usize>,
    fuzzy_combined_grade: Option<f64>,
    plan_order: Vec<String>,
    plan_total_cost: u64,
}

fn evaluate_subsystems(
    req: &IntegratedRequest,
    satisfied_facts: &BTreeSet<String>,
) -> Result<SubsystemEval, IntegratedError> {
    let fuzzy_combined_grade = match req.fuzzy_grades {
        Some((a, b)) => {
            let base_and = fuzzy_and(a, b, req.tnorm).map_err(IntegratedError::Fuzzy)?;
            Some(apply_hedge(base_and, req.hedge).map_err(IntegratedError::Fuzzy)?)
        }
        None => None,
    };
    let (plan_order, plan_total_cost) = if req.plan_steps.is_empty() {
        (Vec::new(), 0)
    } else {
        validate_and_order_plan(&req.plan_steps, satisfied_facts, req.plan_budget_limit)?
    };
    let snn_spike_count = if req.snn_stimulus.is_empty() {
        None
    } else {
        let width = req.snn_stimulus.len();
        let mem = vec![0.0f32; width];
        let refrac = vec![0i32; width];
        let lif = snn_step_lif_core(1, width, &mem, &refrac, &req.snn_stimulus, 1.0, 0.0, 0.9, 2)
            .map_err(IntegratedError::Snn)?;
        Some(lif.spikes.iter().filter(|&&s| s > 0).count())
    };
    Ok(SubsystemEval {
        snn_spike_count,
        fuzzy_combined_grade,
        plan_order,
        plan_total_cost,
    })
}

/// Stateless pure-Rust integrated cognitive orchestrator backed by durable M1 state.
#[derive(Default)]
pub struct IntegratedRuntime {
    turn_engine: TurnEngine,
}

impl IntegratedRuntime {
    pub fn new() -> Self {
        Self {
            turn_engine: TurnEngine::new(),
        }
    }

    /// **Authoritative durable production turn (`B01`, `E01`, `E03`).**
    /// Stores and replays the **exact complete `IntegratedReceipt`** inside M1's
    /// kernel-owned replay state in ONE write-ahead durable transaction!
    pub fn execute_durable_turn(
        &self,
        runtime: &mut WorkspaceRuntime,
        req: &IntegratedRequest,
        satisfied_facts: &BTreeSet<String>,
        cancel_token: Option<&Arc<AtomicBool>>,
        stage_hook: Option<&dyn Fn(TurnStageHook)>,
    ) -> Result<IntegratedReceipt, IntegratedError> {
        if req.idempotency_key.is_empty() {
            return Err(IntegratedError::Turn(TurnError::EmptyIdempotencyKey));
        }
        let ctx_digest = req.context_digest(satisfied_facts)?;
        let turn_req = TurnRequest {
            idempotency_key: req.idempotency_key.clone(),
            text_query: req.text_query.clone(),
            language_tag: req.language_tag.clone(),
            sensor: req.sensor.clone(),
            memory_update: req.memory_update.clone(),
            requested_actuator: req.requested_actuator.clone(),
        };
        let combined_digest = {
            let base = turn_req.payload_digest()?;
            let mut h = blake3::Hasher::new();
            h.update(base.as_bytes());
            h.update(b"::");
            h.update(ctx_digest.as_bytes());
            h.finalize().to_hex().to_string()
        };

        // Pre-validate subsystems cleanly before touching workspace state.
        let SubsystemEval {
            snn_spike_count,
            fuzzy_combined_grade,
            plan_order,
            plan_total_cost,
        } = evaluate_subsystems(req, satisfied_facts)?;
        let meaning =
            hbllm_hcir_codec::lower_to_meaning_ir(&req.text_query, req.language_tag.as_deref());
        if let Some(s) = &req.sensor {
            if !s.value.is_finite() || s.sensor_id.is_empty() {
                return Err(IntegratedError::Turn(TurnError::InvalidSensorValue));
            }
        }
        if let Some(m) = &req.memory_update {
            if m.node_id.starts_with(hbllm_hcir_vm::SENSOR_NODE_PREFIX) {
                return Err(IntegratedError::Turn(TurnError::IdentityCollision(
                    m.node_id.clone(),
                )));
            }
        }

        if let Some(cb) = stage_hook {
            cb(TurnStageHook::BeforeStaging);
        }
        if cancel_token.is_some_and(|c| c.load(Ordering::SeqCst)) {
            return Err(IntegratedError::Turn(TurnError::Cancelled));
        }

        let mut staged = Vec::new();
        let mut sensor_recorded = false;
        if let Some(s) = &req.sensor {
            let mut props = std::collections::HashMap::new();
            props.insert("value".to_string(), s.value.to_string());
            props.insert("unit".to_string(), s.unit.clone());
            staged.push(hbllm_hcir_graph::FastNode {
                id: format!("{}{}", hbllm_hcir_vm::SENSOR_NODE_PREFIX, s.sensor_id),
                node_type: "observation".to_string(),
                lifecycle: "ACTIVE".to_string(),
                properties: props,
                created_at: 0.0,
            });
            sensor_recorded = true;
            if let Some(cb) = stage_hook {
                cb(TurnStageHook::AfterSensorStaging);
            }
            if cancel_token.is_some_and(|c| c.load(Ordering::SeqCst)) {
                return Err(IntegratedError::Turn(TurnError::Cancelled));
            }
        }

        let mut memory_committed = false;
        if let Some(m) = &req.memory_update {
            let mut props = std::collections::HashMap::new();
            props.insert("label".to_string(), m.label.clone());
            props.insert("lang".to_string(), meaning.language_tag.clone());
            staged.push(hbllm_hcir_graph::FastNode {
                id: m.node_id.clone(),
                node_type: "concept".to_string(),
                lifecycle: "ACTIVE".to_string(),
                properties: props,
                created_at: 0.0,
            });
            memory_committed = true;
            if let Some(cb) = stage_hook {
                cb(TurnStageHook::AfterMemoryStaging);
            }
            if cancel_token.is_some_and(|c| c.load(Ordering::SeqCst)) {
                return Err(IntegratedError::Turn(TurnError::Cancelled));
            }
        }

        let (rec, replayed) = runtime
            .execute_durable_turn(
                &req.idempotency_key,
                &combined_digest,
                staged,
                |next_rev, predicted_count| {
                    let action_status = if req.requested_actuator.is_some() {
                        hbllm_hcir_vm::ActionStatus::Denied
                    } else {
                        hbllm_hcir_vm::ActionStatus::None
                    };
                    let r_bytes = serde_json::to_vec(&serde_json::json!({
                        "key": req.idempotency_key,
                        "payload": combined_digest,
                        "rev": next_rev,
                        "action": action_status,
                    }))
                    .map_err(|e| KernelError::Codec(e.to_string()))?;
                    let turn = TurnResponse {
                        idempotency_key: req.idempotency_key.clone(),
                        payload_digest: combined_digest.clone(),
                        meaning: meaning.clone(),
                        retrieved_node_count: predicted_count,
                        memory_committed,
                        sensor_recorded,
                        action_status,
                        revision_after: next_rev,
                        receipt_digest: blake3::hash(&r_bytes).to_hex().to_string(),
                        replayed: false,
                    };
                    let i_bytes = serde_json::to_vec(&serde_json::json!({
                        "turn_receipt": turn.receipt_digest,
                        "snn_spikes": snn_spike_count,
                        "fuzzy": fuzzy_combined_grade,
                        "plan_order": plan_order,
                        "plan_cost": plan_total_cost,
                    }))
                    .map_err(|e| KernelError::Codec(e.to_string()))?;
                    let receipt = IntegratedReceipt {
                        turn,
                        snn_spike_count,
                        fuzzy_combined_grade,
                        plan_order: plan_order.clone(),
                        plan_total_cost,
                        integrated_digest: blake3::hash(&i_bytes).to_hex().to_string(),
                    };
                    serde_json::to_string(&receipt).map_err(|e| KernelError::Codec(e.to_string()))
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
                KernelError::Codec(msg) if msg == "TURN_CANCELLED" => {
                    IntegratedError::Turn(TurnError::Cancelled)
                }
                KernelError::Conflict => {
                    IntegratedError::Turn(TurnError::IdempotencyPayloadMismatch)
                }
                other => IntegratedError::Turn(TurnError::Kernel(other)),
            })?;

        let mut receipt: IntegratedReceipt = serde_json::from_str(&rec.response_json)
            .map_err(|e| IntegratedError::Codec(e.to_string()))?;
        receipt.turn.replayed = replayed;

        if !replayed {
            if let Some(cb) = stage_hook {
                cb(TurnStageHook::AfterDurableCommitBeforeReturn);
            }
            if cancel_token.is_some_and(|c| c.load(Ordering::SeqCst)) {
                return Err(IntegratedError::Turn(TurnError::Cancelled));
            }
        }
        Ok(receipt)
    }

    /// **In-memory-only** integrated turn (does NOT persist to disk).
    pub fn execute_turn(
        &self,
        host: &Host,
        ws: &hbllm_hcir_kernel::WorkspaceHandle,
        req: &IntegratedRequest,
        satisfied_facts: &BTreeSet<String>,
        cancel_token: Option<&Arc<AtomicBool>>,
    ) -> Result<IntegratedReceipt, IntegratedError> {
        let SubsystemEval {
            snn_spike_count,
            fuzzy_combined_grade,
            plan_order,
            plan_total_cost,
        } = evaluate_subsystems(req, satisfied_facts)?;
        let ctx_digest = req.context_digest(satisfied_facts)?;
        let turn_req = TurnRequest {
            idempotency_key: req.idempotency_key.clone(),
            text_query: req.text_query.clone(),
            language_tag: req.language_tag.clone(),
            sensor: req.sensor.clone(),
            memory_update: req.memory_update.clone(),
            requested_actuator: req.requested_actuator.clone(),
        };
        let turn = self.turn_engine.handle_turn_with_context(
            host,
            ws,
            &turn_req,
            Some(&ctx_digest),
            cancel_token,
        )?;
        let bytes = serde_json::to_vec(&serde_json::json!({
            "turn_receipt": turn.receipt_digest,
            "snn_spikes": snn_spike_count,
            "fuzzy": fuzzy_combined_grade,
            "plan_order": plan_order,
            "plan_cost": plan_total_cost,
        }))
        .map_err(|e| IntegratedError::Codec(e.to_string()))?;
        Ok(IntegratedReceipt {
            turn,
            snn_spike_count,
            fuzzy_combined_grade,
            plan_order,
            plan_total_cost,
            integrated_digest: blake3::hash(&bytes).to_hex().to_string(),
        })
    }
}
