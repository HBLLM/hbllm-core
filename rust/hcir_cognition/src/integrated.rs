//! Integrated M4/R3 multimodal cognitive turn (`R29-03`, `R29-06`, `R29-07`, `Phase E`).
//!
//! - Checks durable replay BEFORE running `evaluate_subsystems`, `lower_to_meaning_ir`,
//!   SNN, fuzzy, or DAG planning (`R29-06`).
//! - Reuses shared turn validation, staging, digest, response, and typed error helpers
//!   from `hbllm_hcir_vm::turn` (`Phase E`).
//! - Distinct `INTEGRATED_TURN_RECEIPT_KIND = "integrated_turn"` prevents ambiguous
//!   collisions with `VM_TURN_RECEIPT_KIND = "vm_turn"` (`R29-03`).

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use hbllm_compute::kernels::snn_step_lif_core;
use hbllm_hcir_kernel::{Host, KernelError, WorkspaceRuntime};
use hbllm_hcir_vm::{
    build_turn_response, compute_combined_digest, stage_turn_nodes, TurnEngine, TurnError,
    TurnRequest, TurnResponse, TurnStageHook,
};
use serde::{Deserialize, Serialize};

use crate::fuzzy::{apply_hedge, fuzzy_and, Hedge, TNorm};
use crate::planning::{validate_and_order_plan, PlanError, PlanStep};

/// Distinct receipt kind tag for `IntegratedRuntime` receipts (`R29-03`).
pub const INTEGRATED_TURN_RECEIPT_KIND: &str = "integrated_turn";

/// Single multimodal integrated turn request.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IntegratedRequest {
    pub idempotency_key: String,
    pub text_query: String,
    pub language_tag: Option<String>,
    pub sensor: Option<hbllm_hcir_vm::SensorObservation>,
    pub memory_update: Option<hbllm_hcir_vm::MemoryUpdate>,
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
    pub fn to_turn_request(&self) -> TurnRequest {
        TurnRequest {
            idempotency_key: self.idempotency_key.clone(),
            text_query: self.text_query.clone(),
            language_tag: self.language_tag.clone(),
            sensor: self.sensor.clone(),
            memory_update: self.memory_update.clone(),
            requested_actuator: self.requested_actuator.clone(),
        }
    }

    /// Strict canonical BLAKE3 digest covering ALL integrated inputs (`E01`).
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

fn wrap_integrated_receipt(
    turn: TurnResponse,
    eval: &SubsystemEval,
) -> Result<IntegratedReceipt, IntegratedError> {
    let i_bytes = serde_json::to_vec(&serde_json::json!({
        "turn_receipt": turn.receipt_digest,
        "snn_spikes": eval.snn_spike_count,
        "fuzzy": eval.fuzzy_combined_grade,
        "plan_order": eval.plan_order,
        "plan_cost": eval.plan_total_cost,
    }))
    .map_err(|e| IntegratedError::Codec(e.to_string()))?;
    Ok(IntegratedReceipt {
        turn,
        snn_spike_count: eval.snn_spike_count,
        fuzzy_combined_grade: eval.fuzzy_combined_grade,
        plan_order: eval.plan_order.clone(),
        plan_total_cost: eval.plan_total_cost,
        integrated_digest: blake3::hash(&i_bytes).to_hex().to_string(),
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

    /// **Authoritative durable production turn (`R29-06`, `R29-07`, `Phase E`).**
    /// Checks durable replay BEFORE running cognitive evaluation (`on_eval` instrumentation
    /// proves replay skips meaning lowering, SNN, fuzzy, planning, and staging!).
    pub fn execute_durable_turn(
        &self,
        runtime: &mut WorkspaceRuntime,
        req: &IntegratedRequest,
        satisfied_facts: &BTreeSet<String>,
        cancel_token: Option<&Arc<AtomicBool>>,
        stage_hook: Option<&dyn Fn(TurnStageHook)>,
    ) -> Result<IntegratedReceipt, IntegratedError> {
        self.execute_durable_turn_with_observer(
            runtime,
            req,
            satisfied_facts,
            cancel_token,
            stage_hook,
            None,
        )
    }

    /// Same as [`Self::execute_durable_turn`] with an optional observer invoked ONLY
    /// when cognitive evaluation executes (never invoked on durable replay; `R29-06`).
    pub fn execute_durable_turn_with_observer(
        &self,
        runtime: &mut WorkspaceRuntime,
        req: &IntegratedRequest,
        satisfied_facts: &BTreeSet<String>,
        cancel_token: Option<&Arc<AtomicBool>>,
        stage_hook: Option<&dyn Fn(TurnStageHook)>,
        on_cognitive_eval: Option<&dyn Fn()>,
    ) -> Result<IntegratedReceipt, IntegratedError> {
        if req.idempotency_key.is_empty() {
            return Err(IntegratedError::Turn(TurnError::EmptyIdempotencyKey));
        }
        let ctx_digest = req.context_digest(satisfied_facts)?;
        let turn_req = req.to_turn_request();
        let combined_digest = compute_combined_digest(&turn_req, Some(&ctx_digest))?;

        // R29-06: Authorize & check durable replay BEFORE running any cognitive evaluator!
        if let Some(existing) = runtime
            .lookup_durable_replay_if_clean(
                INTEGRATED_TURN_RECEIPT_KIND,
                &req.idempotency_key,
                &combined_digest,
            )
            .map_err(|e| IntegratedError::Turn(TurnError::from(e)))?
        {
            let mut receipt: IntegratedReceipt = serde_json::from_str(&existing.response_json)
                .map_err(|e| IntegratedError::Turn(TurnError::InvalidReceipt(e.to_string())))?;
            receipt.turn.replayed = true;
            return Ok(receipt);
        }

        // Cognitive evaluation executes ONLY for genuinely new requests!
        if let Some(cb) = on_cognitive_eval {
            cb();
        }
        let eval = evaluate_subsystems(req, satisfied_facts)?;
        let meaning =
            hbllm_hcir_codec::lower_to_meaning_ir(&req.text_query, req.language_tag.as_deref());
        let (staged, sensor_recorded, memory_committed) =
            stage_turn_nodes(&turn_req, &meaning, cancel_token, stage_hook)?;

        let (rec, replayed) = runtime
            .execute_durable_turn(
                INTEGRATED_TURN_RECEIPT_KIND,
                &req.idempotency_key,
                &combined_digest,
                staged,
                |next_rev, predicted_count| {
                    let turn = build_turn_response(
                        &turn_req,
                        &combined_digest,
                        &meaning,
                        predicted_count,
                        memory_committed,
                        sensor_recorded,
                        next_rev,
                    )
                    .map_err(|e| KernelError::InvalidReceipt(format!("{e:?}")))?;
                    let receipt = wrap_integrated_receipt(turn, &eval)
                        .map_err(|e| KernelError::InvalidReceipt(format!("{e:?}")))?;
                    serde_json::to_string(&receipt)
                        .map_err(|e| KernelError::InvalidReceipt(e.to_string()))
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
            )
            .map_err(|e| IntegratedError::Turn(TurnError::from(e)))?;

        let mut receipt: IntegratedReceipt = serde_json::from_str(&rec.response_json)
            .map_err(|e| IntegratedError::Turn(TurnError::InvalidReceipt(e.to_string())))?;
        receipt.turn.replayed = replayed;

        if !replayed {
            if let Some(cb) = stage_hook {
                cb(TurnStageHook::AfterDurableCommitBeforeReturn);
            }
            if cancel_token.is_some_and(|c| c.load(Ordering::SeqCst)) {
                return Err(IntegratedError::Turn(TurnError::CancellationAfterCommit(
                    receipt.integrated_digest,
                )));
            }
        }
        Ok(receipt)
    }

    /// **Volatile / in-memory-only** integrated turn (does NOT persist to disk).
    pub fn execute_turn(
        &self,
        host: &Host,
        ws: &hbllm_hcir_kernel::WorkspaceHandle,
        req: &IntegratedRequest,
        satisfied_facts: &BTreeSet<String>,
        cancel_token: Option<&Arc<AtomicBool>>,
    ) -> Result<IntegratedReceipt, IntegratedError> {
        let eval = evaluate_subsystems(req, satisfied_facts)?;
        let ctx_digest = req.context_digest(satisfied_facts)?;
        let turn_req = req.to_turn_request();
        let turn = self.turn_engine.handle_turn_with_context(
            host,
            ws,
            &turn_req,
            Some(&ctx_digest),
            cancel_token,
        )?;
        wrap_integrated_receipt(turn, &eval)
    }
}
