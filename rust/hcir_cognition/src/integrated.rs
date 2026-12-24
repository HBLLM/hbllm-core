//! Integrated M4/R3 multimodal cognitive turn combining:
//! - Layer-0 fuzzy membership checks (strictly orthogonal to epistemic confidence)
//! - Symbolic DAG plan validation (gates commit on cycles, preconditions, and budget)
//! - Deterministic Layer-0 SNN LIF update (`hbllm_compute::kernels::snn_step_lif_core`)
//! - Atomic durable commit via `hbllm_hcir_vm::TurnEngine`
//!
//! **E01:** Full integrated payload (SNN, fuzzy, plan, satisfied facts, policy version)
//! is hashed into the replay identity so reusing an `idempotency_key` with any changed
//! integrated input fails closed with `TurnError::IdempotencyPayloadMismatch`.
//! **E02:** Plan DAG validation directly gates execution; `snn_spike_count` and
//! `fuzzy_combined_grade` are currently deterministic receipt observations (full
//! arbitration/world-model integration remains future M4 work).

use std::collections::BTreeSet;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use hbllm_compute::kernels::snn_step_lif_core;
use hbllm_hcir_kernel::Host;
use hbllm_hcir_vm::{
    MemoryUpdate, SensorObservation, TurnEngine, TurnError, TurnRequest, TurnResponse,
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
    /// Optional fuzzy inputs (strictly separate from epistemic confidence / reliability).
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
}

fn default_tnorm() -> TNorm {
    TNorm::Product
}

fn default_hedge() -> Hedge {
    Hedge::Somewhat
}

impl IntegratedRequest {
    /// Canonical BLAKE3 digest covering ALL integrated subsystem inputs (`E01`).
    pub fn context_digest(&self, satisfied_facts: &BTreeSet<String>) -> String {
        let bytes = serde_json::to_vec(&serde_json::json!({
            "snn_stimulus": self.snn_stimulus,
            "fuzzy_grades": self.fuzzy_grades,
            "tnorm": self.tnorm,
            "hedge": self.hedge,
            "plan_steps": self.plan_steps,
            "plan_budget_limit": self.plan_budget_limit,
            "policy_version": self.policy_version,
            "satisfied_facts": satisfied_facts,
        }))
        .unwrap_or_default();
        blake3::hash(&bytes).to_hex().to_string()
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

    pub fn execute_turn(
        &self,
        host: &Host,
        ws: &hbllm_hcir_kernel::WorkspaceHandle,
        req: &IntegratedRequest,
        satisfied_facts: &BTreeSet<String>,
        cancel_token: Option<&Arc<AtomicBool>>,
    ) -> Result<IntegratedReceipt, IntegratedError> {
        // 1. Optional fuzzy membership grade (orthogonal to epistemic confidence).
        let fuzzy_combined_grade = match req.fuzzy_grades {
            Some((a, b)) => {
                let base_and = fuzzy_and(a, b, req.tnorm).map_err(IntegratedError::Fuzzy)?;
                Some(apply_hedge(base_and, req.hedge).map_err(IntegratedError::Fuzzy)?)
            }
            None => None,
        };

        // 2. Plan DAG validation (actively gates turn commit!).
        let (plan_order, plan_total_cost) = if req.plan_steps.is_empty() {
            (Vec::new(), 0)
        } else {
            validate_and_order_plan(&req.plan_steps, satisfied_facts, req.plan_budget_limit)?
        };

        // 3. Optional deterministic Layer-0 SNN LIF update (omitted when no stimulus supplied).
        let snn_spike_count = if req.snn_stimulus.is_empty() {
            None
        } else {
            let width = req.snn_stimulus.len();
            let mem = vec![0.0f32; width];
            let refrac = vec![0i32; width];
            let lif =
                snn_step_lif_core(1, width, &mem, &refrac, &req.snn_stimulus, 1.0, 0.0, 0.9, 2)
                    .map_err(IntegratedError::Snn)?;
            Some(lif.spikes.iter().filter(|&&s| s > 0).count())
        };

        // 4. Commit atomically with FULL integrated context digest in replay identity (`E01`).
        let ctx_digest = req.context_digest(satisfied_facts);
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
        .unwrap_or_default();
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
