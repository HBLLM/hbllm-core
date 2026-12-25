//! Integrated M4/R3 multimodal cognitive turn (`R29-03`, `R29-06`, `R29-07`, `Phase E`, M4 Integrated).
//!
//! - Checks durable replay BEFORE running `evaluate_subsystems`, `lower_to_meaning_ir`,
//!   SNN, fuzzy, DAG planning, vision, audio, sensor-delta, quantitative reasoning,
//!   evidence/answer planning, or `CorticalPipeline::run_cycle` (`R29-06`).
//! - Stages `CorticalPipeline` `ProposedGraphOp`s into the exact same single atomic
//!   durable transaction as sensor/memory mutations (zero direct mutation, zero split commits).
//! - Reuses shared turn validation, staging, digest, response, and typed error helpers
//!   from `hbllm_hcir_vm::turn` (`Phase E`).
//! - Preserves byte-identical serialization & digests for legacy 6-field `integrated_turn`
//!   receipts via `#[serde(default, skip_serializing_if = "Option::is_none")]` on `fused`.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use hbllm_compute::kernels::snn_step_lif_core;
use hbllm_hcir_graph::FastNode;
use hbllm_hcir_kernel::{Host, KernelError, ReceiptFusedSummary, WorkspaceRuntime};
use hbllm_hcir_vm::{
    build_turn_response, compute_combined_digest, stage_turn_nodes, ScopedBudgetEnforcer,
    TurnEngine, TurnError, TurnRequest, TurnResponse, TurnStageHook,
};
use serde::{Deserialize, Serialize};

use crate::cortical::{CorticalInput, CorticalPipeline};
use crate::fuzzy::{apply_hedge, fuzzy_and, Hedge, TNorm};
use crate::language::{AnswerPlanner, DialogueState, EvidenceRetriever, RoleBoundClaim};
use crate::modalities::{
    AudioError, AudioPipeline, SensorFusionEngine, SensorSample, VisionPipeline,
};
use crate::planning::{validate_and_order_plan, PlanError, PlanStep};
use crate::world::{QuantitativeReasoner, Quantity, ReasoningEngine, WorldModel};

/// Distinct receipt kind tag for `IntegratedRuntime` receipts (`R29-03`).
pub const INTEGRATED_TURN_RECEIPT_KIND: &str = "integrated_turn";

/// Optional vision-tracking payload fused into an integrated turn.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IntegratedVisionInput {
    pub max_width: usize,
    pub max_height: usize,
    pub frame_width: usize,
    pub frame_height: usize,
    pub channels: usize,
    pub frame_index: u64,
    pub frame_digest: String,
    pub tracks: Vec<(String, [f32; 4], bool)>,
}

/// Optional audio/speech payload fused into an integrated turn (`G07` echo filtering).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IntegratedAudioInput {
    pub model_available: bool,
    pub sample_rate_hz: u32,
    pub channels: u8,
    pub utterance_id: String,
    pub speaker_id: String,
    pub text: String,
    pub is_final: bool,
    #[serde(default)]
    pub self_output_history: Vec<String>,
}

/// Optional unit-aware quantitative conflict check fused into an integrated turn.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IntegratedQuantityCheck {
    pub lhs: Quantity,
    pub rhs: Quantity,
    pub tolerance: f64,
}

/// Optional scoped evidence + correction input compiled via `AnswerPlanner` (`A11`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IntegratedEvidenceInput {
    pub claims: Vec<RoleBoundClaim>,
    pub allowed_scopes: BTreeSet<String>,
    #[serde(default)]
    pub subject: Option<String>,
    #[serde(default)]
    pub corrections: BTreeMap<String, String>,
}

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
    #[serde(default)]
    pub vision_input: Option<IntegratedVisionInput>,
    #[serde(default)]
    pub audio_input: Option<IntegratedAudioInput>,
    #[serde(default)]
    pub sensor_pair: Option<(SensorSample, SensorSample)>,
    #[serde(default)]
    pub quantity_check: Option<IntegratedQuantityCheck>,
    #[serde(default)]
    pub evidence_input: Option<IntegratedEvidenceInput>,
    #[serde(default)]
    pub cortical_input: Option<CorticalInput>,
}

impl Default for IntegratedRequest {
    fn default() -> Self {
        Self {
            idempotency_key: String::new(),
            text_query: String::new(),
            language_tag: None,
            sensor: None,
            memory_update: None,
            requested_actuator: None,
            snn_stimulus: Vec::new(),
            fuzzy_grades: None,
            tnorm: TNorm::Product,
            hedge: Hedge::Somewhat,
            plan_steps: Vec::new(),
            plan_budget_limit: 0,
            policy_version: String::new(),
            knowledge_version: String::new(),
            vision_input: None,
            audio_input: None,
            sensor_pair: None,
            quantity_check: None,
            evidence_input: None,
            cortical_input: None,
        }
    }
}

fn default_tnorm() -> TNorm {
    TNorm::Product
}

fn default_hedge() -> Hedge {
    Hedge::Somewhat
}

impl IntegratedRequest {
    pub fn has_fused_inputs(&self) -> bool {
        self.vision_input.is_some()
            || self.audio_input.is_some()
            || self.sensor_pair.is_some()
            || self.quantity_check.is_some()
            || self.evidence_input.is_some()
            || self.cortical_input.is_some()
    }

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
    /// When no optional fused subsystem inputs are set, preserves the exact legacy digest.
    pub fn context_digest(
        &self,
        satisfied_facts: &BTreeSet<String>,
    ) -> Result<String, IntegratedError> {
        let mut obj = serde_json::json!({
            "snn_stimulus": self.snn_stimulus,
            "fuzzy_grades": self.fuzzy_grades,
            "tnorm": self.tnorm,
            "hedge": self.hedge,
            "plan_steps": self.plan_steps,
            "plan_budget_limit": self.plan_budget_limit,
            "policy_version": self.policy_version,
            "knowledge_version": self.knowledge_version,
            "satisfied_facts": satisfied_facts,
        });
        if self.has_fused_inputs() {
            let map = obj.as_object_mut().expect("json object");
            map.insert(
                "vision_input".into(),
                serde_json::to_value(&self.vision_input)
                    .map_err(|e| IntegratedError::Codec(e.to_string()))?,
            );
            map.insert(
                "audio_input".into(),
                serde_json::to_value(&self.audio_input)
                    .map_err(|e| IntegratedError::Codec(e.to_string()))?,
            );
            map.insert(
                "sensor_pair".into(),
                serde_json::to_value(&self.sensor_pair)
                    .map_err(|e| IntegratedError::Codec(e.to_string()))?,
            );
            map.insert(
                "quantity_check".into(),
                serde_json::to_value(&self.quantity_check)
                    .map_err(|e| IntegratedError::Codec(e.to_string()))?,
            );
            map.insert(
                "evidence_input".into(),
                serde_json::to_value(&self.evidence_input)
                    .map_err(|e| IntegratedError::Codec(e.to_string()))?,
            );
            map.insert(
                "cortical_input".into(),
                serde_json::to_value(&self.cortical_input)
                    .map_err(|e| IntegratedError::Codec(e.to_string()))?,
            );
        }
        let bytes = serde_json::to_vec(&obj).map_err(|e| IntegratedError::Codec(e.to_string()))?;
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fused: Option<ReceiptFusedSummary>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum IntegratedError {
    Snn(&'static str),
    Fuzzy(&'static str),
    Vision(&'static str),
    Audio(AudioError),
    Sensor(&'static str),
    Quantity(&'static str),
    Cortical(&'static str),
    AnswerPlan(String),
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
    fused: Option<ReceiptFusedSummary>,
    extra_nodes: Vec<FastNode>,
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

    let mut extra_nodes = Vec::new();
    let fused = if req.has_fused_inputs() {
        let mut summary = ReceiptFusedSummary::default();

        // 1. VisionPipeline frame validation + object tracking across occlusion.
        if let Some(ref vis) = req.vision_input {
            let mut vp = VisionPipeline::new(vis.max_width, vis.max_height);
            vp.validate_frame(vis.frame_width, vis.frame_height, vis.channels)
                .map_err(IntegratedError::Vision)?;
            for (oid, bbox, occ) in &vis.tracks {
                vp.update_track(oid, *bbox, *occ, vis.frame_index, &vis.frame_digest);
            }
            summary.vision_tracked_objects = vis.tracks.len();
        }

        // 2. AudioPipeline PCM validation + self-echo rejection (`G07`).
        if let Some(ref aud) = req.audio_input {
            let mut ap = AudioPipeline::new(aud.model_available);
            ap.validate_pcm(aud.sample_rate_hz, aud.channels)
                .map_err(IntegratedError::Audio)?;
            for prev_out in &aud.self_output_history {
                ap.register_self_output(prev_out);
            }
            let evt = ap
                .emit_transcript(&aud.utterance_id, &aud.speaker_id, &aud.text, aud.is_final)
                .map_err(IntegratedError::Audio)?;
            summary.audio_transcript_corroborated = Some(evt.corroborates_evidence);
        }

        // 3. SensorFusionEngine delta + rate computation (`G07` missing != 0).
        if let Some((ref prev, ref curr)) = req.sensor_pair {
            let mut sf = SensorFusionEngine::new();
            sf.record_sample(prev.clone());
            sf.record_sample(curr.clone());
            let delta = sf
                .compute_delta(prev, curr)
                .map_err(IntegratedError::Sensor)?;
            summary.sensor_delta = Some(delta.delta);
            summary.sensor_rate_per_sec = Some(delta.rate_per_sec);
        }

        // 4. QuantitativeReasoner unit-aware conflict check.
        if let Some(ref qc) = req.quantity_check {
            let conflict = QuantitativeReasoner::new()
                .detect_conflict(&qc.lhs, &qc.rhs, qc.tolerance)
                .map_err(IntegratedError::Quantity)?;
            summary.quantitative_conflict = Some(conflict);
        }

        // 5. EvidenceRetriever + DialogueState corrections + AnswerPlanner (`A11`).
        if let Some(ref evi) = req.evidence_input {
            let mut retriever = EvidenceRetriever::new();
            for c in &evi.claims {
                retriever.index(c.clone());
            }
            let mut dialogue = DialogueState::new();
            for (cid, txt) in &evi.corrections {
                dialogue.record_correction(cid, txt);
            }
            let hits = retriever.retrieve(&evi.allowed_scopes, evi.subject.as_deref());
            let action_status = if req.requested_actuator.is_some() {
                "denied"
            } else {
                "none"
            };
            let plan = AnswerPlanner::new()
                .plan(
                    &req.idempotency_key,
                    "pending",
                    &hits,
                    &dialogue,
                    action_status,
                )
                .map_err(IntegratedError::AnswerPlan)?;
            summary.response_plan_digest = Some(plan.plan_digest);
        }

        // 6. CorticalPipeline 5-stage epistemic cycle staged into the same atomic commit.
        if let Some(ref ci) = req.cortical_input {
            let pipeline = CorticalPipeline::new(
                ci.width.max(ci.height).max(64),
                ci.raw_observation.len().max(4096),
                60_000,
            );
            let mut vp = VisionPipeline::new(
                ci.width.max(ci.height).max(64),
                ci.width.max(ci.height).max(64),
            );
            let mut wm = WorldModel::new();
            let re = ReasoningEngine::new();
            let mut budget = ScopedBudgetEnforcer::new(64, 8, 65_536, 10_000, false);
            let res = pipeline
                .run_cycle(ci, &mut vp, &mut wm, &re, &mut budget)
                .map_err(IntegratedError::Cortical)?;
            summary.cortical_approved = Some(res.motor.approved);
            summary.cortical_proposed_ops = res.proposed_ops.len();
            for op in res.proposed_ops {
                let mut props: HashMap<String, String> = op.properties.into_iter().collect();
                props.insert("op_id".to_string(), op.op_id);
                props.insert("op_kind".to_string(), op.kind);
                extra_nodes.push(FastNode {
                    id: op.node_id,
                    node_type: "cortical_proposal".to_string(),
                    lifecycle: "ACTIVE".to_string(),
                    properties: props,
                    created_at: ci.now_ms as f64,
                });
            }
        }

        Some(summary)
    } else {
        None
    };

    Ok(SubsystemEval {
        snn_spike_count,
        fuzzy_combined_grade,
        plan_order,
        plan_total_cost,
        fused,
        extra_nodes,
    })
}

fn wrap_integrated_receipt(
    turn: TurnResponse,
    eval: &SubsystemEval,
) -> Result<IntegratedReceipt, IntegratedError> {
    let mut i_val = serde_json::json!({
        "turn_receipt": turn.receipt_digest,
        "snn_spikes": eval.snn_spike_count,
        "fuzzy": eval.fuzzy_combined_grade,
        "plan_order": eval.plan_order,
        "plan_cost": eval.plan_total_cost,
    });
    if let Some(ref f) = eval.fused {
        i_val.as_object_mut().expect("json object").insert(
            "fused".into(),
            serde_json::to_value(f).map_err(|e| IntegratedError::Codec(e.to_string()))?,
        );
    }
    let i_bytes = serde_json::to_vec(&i_val).map_err(|e| IntegratedError::Codec(e.to_string()))?;
    Ok(IntegratedReceipt {
        turn,
        snn_spike_count: eval.snn_spike_count,
        fuzzy_combined_grade: eval.fuzzy_combined_grade,
        plan_order: eval.plan_order.clone(),
        plan_total_cost: eval.plan_total_cost,
        integrated_digest: blake3::hash(&i_bytes).to_hex().to_string(),
        fused: eval.fused.clone(),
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
    /// proves replay skips meaning lowering, SNN, fuzzy, planning, vision, audio, cortical, and staging!).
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
        let (mut staged, sensor_recorded, memory_committed) =
            stage_turn_nodes(&turn_req, &meaning, cancel_token, stage_hook)?;
        staged.extend(eval.extra_nodes.iter().cloned());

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
