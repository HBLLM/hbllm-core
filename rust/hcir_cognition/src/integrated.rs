//! Integrated M4/R3 multimodal cognitive turn combining:
//! - Layer-0 SNN LIF update (`hbllm_compute::kernels::snn_step_lif_core`)
//! - Multilingual text lowering (`hbllm_hcir_codec`)
//! - Fuzzy grade evaluation (orthogonal to epistemic belief)
//! - Quantitative value checking & DAG plan validation
//! - Scoped idempotent commit & denied actuator gating (`hbllm_hcir_vm::TurnEngine`)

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

/// Single multimodal integrated turn request spanning language, sensory, SNN, fuzzy,
/// quantitative planning, and denied actuator checks.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IntegratedRequest {
    pub idempotency_key: String,
    pub text_query: String,
    pub language_tag: Option<String>,
    pub sensor: Option<SensorObservation>,
    pub memory_update: Option<MemoryUpdate>,
    pub requested_actuator: Option<String>,
    /// Minimal 1×N sensory stimulus fed through pure-Rust LIF ALU.
    pub snn_stimulus: Vec<f32>,
    /// Two orthogonal fuzzy membership grades combined via t-norm + hedge.
    pub fuzzy_grades: (f64, f64),
    pub tnorm: TNorm,
    pub hedge: Hedge,
    /// Candidate symbolic plan DAG validated before committing.
    pub plan_steps: Vec<PlanStep>,
    pub plan_budget_limit: u64,
}

/// Verified integrated receipt linking every subsystem under one turn identity.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IntegratedReceipt {
    pub turn: TurnResponse,
    pub snn_spike_count: usize,
    pub fuzzy_combined_grade: f64,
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

/// Pure-Rust integrated cognitive orchestrator.
pub struct IntegratedRuntime {
    turn_engine: TurnEngine,
}

impl Default for IntegratedRuntime {
    fn default() -> Self {
        Self::new()
    }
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
        // 1. Validate fuzzy grades orthogonally to epistemic belief.
        let base_and = fuzzy_and(req.fuzzy_grades.0, req.fuzzy_grades.1, req.tnorm)
            .map_err(IntegratedError::Fuzzy)?;
        let fuzzy_combined_grade =
            apply_hedge(base_and, req.hedge).map_err(IntegratedError::Fuzzy)?;

        // 2. Validate symbolic plan DAG (cycles, missing deps, preconditions, budget).
        let (plan_order, plan_total_cost) =
            validate_and_order_plan(&req.plan_steps, satisfied_facts, req.plan_budget_limit)?;

        // 3. Run deterministic Layer-0 SNN LIF membrane update.
        let width = req.snn_stimulus.len().max(1);
        let stim = if req.snn_stimulus.is_empty() {
            vec![0.0f32]
        } else {
            req.snn_stimulus.clone()
        };
        let mem = vec![0.0f32; width];
        let refrac = vec![0i32; width];
        let lif = snn_step_lif_core(1, width, &mem, &refrac, &stim, 1.0, 0.0, 0.9, 2)
            .map_err(IntegratedError::Snn)?;
        let snn_spike_count = lif.spikes.iter().filter(|&&s| s > 0).count();

        // 4. Commit through idempotent `TurnEngine` + `hbllm_hcir_kernel` authority.
        let turn_req = TurnRequest {
            idempotency_key: req.idempotency_key.clone(),
            text_query: req.text_query.clone(),
            language_tag: req.language_tag.clone(),
            sensor: req.sensor.clone(),
            memory_update: req.memory_update.clone(),
            requested_actuator: req.requested_actuator.clone(),
        };
        let turn = self
            .turn_engine
            .handle_turn(host, ws, &turn_req, cancel_token)?;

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
