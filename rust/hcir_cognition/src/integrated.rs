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

use hbllm_hcir_graph::FastNode;
use hbllm_hcir_kernel::{Host, KernelError, ReadView, ReceiptFusedSummary, WorkspaceRuntime};
use hbllm_hcir_vm::{
    build_turn_response, compute_combined_digest, stage_turn_nodes, BranchMode, CapabilityClass,
    CognitiveMode, CognitiveStatus, ScopedBudgetEnforcer, TurnEngine, TurnError, TurnRequest,
    TurnResponse, TurnStageHook, VerificationContext, VerificationPipeline,
};
use serde::{Deserialize, Serialize};

use crate::cortical::{CorticalInput, CorticalPipeline};
use crate::fuzzy::{apply_hedge, fuzzy_and, Hedge, TNorm};
use crate::language::{AnswerPlanner, DialogueState, EvidenceRetriever, RoleBoundClaim};
use crate::mind_graph::{
    hydrate_reasoning_engine, hydrate_vision_pipeline, hydrate_world_model, tracked_object_to_node,
};
use crate::modalities::{
    AudioError, AudioPipeline, SensorFusionEngine, SensorSample, VisionPipeline,
};
use crate::planning::{validate_and_order_plan, PlanError, PlanStep};
use crate::planning_alus::SimpleTemporalNetwork;
use crate::world::{
    QuantitativeReasoner, Quantity, ReasoningEngine, SnnCognitiveBridge, WorldModel,
};

/// Distinct receipt kind tag for `IntegratedRuntime` receipts (`R29-03`).
pub const INTEGRATED_TURN_RECEIPT_KIND: &str = "integrated_turn";

/// Trusted runtime-owned verification context separated strictly from untrusted
/// `CorticalInput` / `IntegratedRequest` observations (`B2`).
///
/// Never deserialize this struct from client JSON: populate it strictly from the
/// authenticated `VerifiedGrant`, trusted server clock, and admitted service limits.
#[derive(Clone, Debug, PartialEq)]
pub struct TrustedVerificationEnv {
    pub principal: Option<String>,
    pub granted_scopes: BTreeSet<String>,
    pub authority_epoch: u64,
    pub grant_expired: bool,
    pub grant_revoked: bool,
    pub now_ms: u64,
    pub deadline_ms: u64,
    pub policy_version: String,
    pub policy_allows: bool,
    pub schema_version_supported: bool,
    pub max_frame_dim: usize,
    pub max_observation_bytes: usize,
    pub max_proposed_ops: usize,
    pub max_bytes: usize,
    pub requires_human_intervention: bool,
    pub tainted_source_override: bool,
}

impl Default for TrustedVerificationEnv {
    /// Default-deny verification environment: empty principal/scopes, `policy_allows = false`,
    /// zero clock/deadline, and bounded allocation limits.
    fn default() -> Self {
        Self {
            principal: None,
            granted_scopes: BTreeSet::new(),
            authority_epoch: 0,
            grant_expired: false,
            grant_revoked: false,
            now_ms: 0,
            deadline_ms: 0,
            policy_version: String::new(),
            policy_allows: false,
            schema_version_supported: false,
            max_frame_dim: 256,
            max_observation_bytes: 4 * 1024 * 1024,
            max_proposed_ops: 64,
            max_bytes: 65_536,
            requires_human_intervention: false,
            tainted_source_override: false,
        }
    }
}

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

/// Simple Temporal Network (STN) precedence constraint: `min_lag <= t(dst) - t(src) <= max_lag`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TemporalConstraintSpec {
    pub src: String,
    pub dst: String,
    pub min_lag: f64,
    pub max_lag: f64,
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
    #[serde(default)]
    pub temporal_constraints: Vec<TemporalConstraintSpec>,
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
            temporal_constraints: Vec::new(),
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
        if !self.temporal_constraints.is_empty() {
            obj.as_object_mut().expect("json object").insert(
                "temporal_constraints".into(),
                serde_json::to_value(&self.temporal_constraints)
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snn_topk_indices: Option<Vec<usize>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stn_windows: Option<BTreeMap<String, (f64, f64)>>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum IntegratedError {
    Snn(&'static str),
    TemporalInfeasible(&'static str),
    Fuzzy(&'static str),
    Vision(&'static str),
    Audio(AudioError),
    Sensor(&'static str),
    Quantity(&'static str),
    Cortical(&'static str),
    CorticalVerificationDenied(CognitiveStatus),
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
    snn_topk_indices: Option<Vec<usize>>,
    stn_windows: Option<BTreeMap<String, (f64, f64)>>,
    fuzzy_combined_grade: Option<f64>,
    plan_order: Vec<String>,
    plan_total_cost: u64,
    fused: Option<ReceiptFusedSummary>,
    extra_nodes: Vec<FastNode>,
}

fn evaluate_subsystems(
    req: &IntegratedRequest,
    satisfied_facts: &BTreeSet<String>,
    read_view: Option<&ReadView>,
    env: &TrustedVerificationEnv,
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
    let stn_windows = if req.temporal_constraints.is_empty() {
        None
    } else {
        let mut stn = SimpleTemporalNetwork::new();
        for c in &req.temporal_constraints {
            stn.add_precedence(&c.src, &c.dst, c.min_lag, c.max_lag);
        }
        let windows = stn
            .solve_windows()
            .ok_or(IntegratedError::TemporalInfeasible(
                "stn_negative_cycle_or_inconsistent_window",
            ))?;
        Some(windows)
    };
    let (snn_spike_count, snn_topk_indices) = if req.snn_stimulus.is_empty() {
        (None, None)
    } else {
        let report = SnnCognitiveBridge::new()
            .step_and_select(&req.snn_stimulus, 0.0, 4)
            .map_err(IntegratedError::Snn)?;
        (Some(report.spike_indices.len()), Some(report.topk_indices))
    };

    let mut extra_nodes = Vec::new();
    let fused = if req.has_fused_inputs() {
        let mut summary = ReceiptFusedSummary::default();

        // 1. VisionPipeline frame validation + object tracking across occlusion (hydrated from ReadView).
        if let Some(ref vis) = req.vision_input {
            if vis.max_width > env.max_frame_dim
                || vis.max_height > env.max_frame_dim
                || vis.frame_width > env.max_frame_dim
                || vis.frame_height > env.max_frame_dim
            {
                return Err(IntegratedError::CorticalVerificationDenied(
                    CognitiveStatus::BudgetExhausted,
                ));
            }
            let mut vp = match read_view {
                Some(rv) => hydrate_vision_pipeline(rv, vis.max_width, vis.max_height)
                    .map_err(|e| IntegratedError::Codec(format!("{e:?}")))?,
                None => VisionPipeline::new(vis.max_width, vis.max_height),
            };
            vp.validate_frame(vis.frame_width, vis.frame_height, vis.channels)
                .map_err(IntegratedError::Vision)?;
            for (oid, bbox, occ) in &vis.tracks {
                let updated = vp.update_track(oid, *bbox, *occ, vis.frame_index, &vis.frame_digest);
                extra_nodes.push(tracked_object_to_node(&updated).map_err(IntegratedError::Codec)?);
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

        // 6. CorticalPipeline 5-stage epistemic cycle hydrated from ReadView and gated
        //    strictly by the trusted runtime `TrustedVerificationEnv` (`B2`).
        //    Untrusted `ci.principal`, `ci.granted_scopes`, `ci.now_ms`, and `ci.deadline_ms`
        //    are NEVER consulted for authorization, clock, or allocation limits!
        if let Some(ref ci) = req.cortical_input {
            if ci.width == 0
                || ci.height == 0
                || ci.width > env.max_frame_dim
                || ci.height > env.max_frame_dim
                || ci.raw_observation.len() > env.max_observation_bytes
            {
                return Err(IntegratedError::CorticalVerificationDenied(
                    CognitiveStatus::BudgetExhausted,
                ));
            }
            if !env.schema_version_supported {
                return Err(IntegratedError::CorticalVerificationDenied(
                    CognitiveStatus::UnsupportedSchema,
                ));
            }
            let dim = ci.width.max(ci.height).max(64).min(env.max_frame_dim);
            let pipeline = CorticalPipeline::new(dim, env.max_observation_bytes, 60_000);
            let mut vp = match read_view {
                Some(rv) => hydrate_vision_pipeline(rv, dim, dim)
                    .map_err(|e| IntegratedError::Codec(format!("{e:?}")))?,
                None => VisionPipeline::new(dim, dim),
            };
            let mut wm = match read_view {
                Some(rv) => {
                    hydrate_world_model(rv).map_err(|e| IntegratedError::Codec(format!("{e:?}")))?
                }
                None => WorldModel::new(),
            };
            let re = match read_view {
                Some(rv) => hydrate_reasoning_engine(rv)
                    .map_err(|e| IntegratedError::Codec(format!("{e:?}")))?,
                None => ReasoningEngine::new(),
            };
            let mut budget = ScopedBudgetEnforcer::new(
                env.max_proposed_ops as u64,
                8,
                env.max_bytes,
                10_000,
                false,
            );
            // Supply trusted runtime authority/clock fields into the inner pipeline so
            // deliberation and motor gating cannot observe forged caller claims.
            let mut bounded_ci = ci.clone();
            bounded_ci.principal = env.principal.clone();
            bounded_ci.granted_scopes = env.granted_scopes.clone();
            bounded_ci.now_ms = env.now_ms;
            bounded_ci.deadline_ms = env.deadline_ms;
            let res = pipeline
                .run_cycle(&bounded_ci, &mut vp, &mut wm, &re, &mut budget)
                .map_err(IntegratedError::Cortical)?;
            if !res.proposed_ops.is_empty() {
                let tainted = env.tainted_source_override
                    || ci.envelope.allowed_use == "non_executable"
                    || ci.envelope.allowed_use == "fictional"
                    || ci.envelope.allowed_use == "tainted"
                    || ci
                        .envelope
                        .metadata
                        .get("epistemic_modality")
                        .is_some_and(|m| m == "fictional")
                    || ci
                        .envelope
                        .metadata
                        .get("tainted")
                        .is_some_and(|t| t == "true");
                let attempts_verifier_mod = res.proposed_ops.iter().any(|op| {
                    let k = op.kind.to_ascii_lowercase();
                    let n = op.node_id.to_ascii_lowercase();
                    k.contains("verifier")
                        || k.contains("constitutional_rule")
                        || n.contains("verifier")
                        || n.contains("constitutional_rule")
                });
                let vctx = VerificationContext {
                    branch_mode: BranchMode::Live,
                    cognitive_mode: CognitiveMode::Execute,
                    capability_class: CapabilityClass::StateWrite,
                    authenticated_principal: env.principal.clone(),
                    granted_scopes: env.granted_scopes.clone(),
                    required_scopes: BTreeSet::from(["state.write".to_string()]),
                    grant_expired: env.grant_expired,
                    grant_revoked: env.grant_revoked,
                    schema_valid: env.schema_version_supported,
                    schema_version_supported: env.schema_version_supported,
                    existing_normative_tier: 1,
                    proposed_normative_tier: 1,
                    attempts_verifier_modification: attempts_verifier_mod,
                    requested_steps: res.proposed_ops.len() as u64,
                    max_steps: env.max_proposed_ops as u64,
                    requested_bytes: res.proposed_ops.len().saturating_mul(256),
                    max_bytes: env.max_bytes,
                    deadline_ms: env.deadline_ms,
                    now_ms: env.now_ms,
                    tainted_evidence_for_privileged_op: tainted,
                    violates_constitutional_rule: attempts_verifier_mod,
                    policy_allows: env.policy_allows,
                    requires_human_intervention: env.requires_human_intervention,
                };
                let verdict = VerificationPipeline::new().verify(&vctx);
                if !verdict.approved {
                    return Err(IntegratedError::CorticalVerificationDenied(verdict.status));
                }
            }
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
            for track in vp.all_tracks() {
                extra_nodes.push(tracked_object_to_node(track).map_err(IntegratedError::Codec)?);
            }
        }

        Some(summary)
    } else {
        None
    };

    Ok(SubsystemEval {
        snn_spike_count,
        snn_topk_indices,
        stn_windows,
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
    if let Some(ref w) = eval.stn_windows {
        i_val.as_object_mut().expect("json object").insert(
            "stn_windows".into(),
            serde_json::to_value(w).map_err(|e| IntegratedError::Codec(e.to_string()))?,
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
        snn_topk_indices: eval.snn_topk_indices.clone(),
        stn_windows: eval.stn_windows.clone(),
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
    /// Uses default-deny [`TrustedVerificationEnv::default`] for privileged cortical writes;
    /// callers executing authorized cortical cycles must use [`Self::execute_durable_turn_with_env`].
    pub fn execute_durable_turn(
        &self,
        runtime: &mut WorkspaceRuntime,
        req: &IntegratedRequest,
        satisfied_facts: &BTreeSet<String>,
        cancel_token: Option<&Arc<AtomicBool>>,
        stage_hook: Option<&dyn Fn(TurnStageHook)>,
    ) -> Result<IntegratedReceipt, IntegratedError> {
        let default_env = TrustedVerificationEnv::default();
        self.execute_durable_turn_with_env(
            runtime,
            req,
            satisfied_facts,
            &default_env,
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
        let default_env = TrustedVerificationEnv::default();
        self.execute_durable_turn_with_env(
            runtime,
            req,
            satisfied_facts,
            &default_env,
            cancel_token,
            stage_hook,
            on_cognitive_eval,
        )
    }

    /// Authoritative durable turn accepting a runtime-owned [`TrustedVerificationEnv`] and
    /// enforcing exact `expected_base_revision` inside the atomic commit lock (`B2`).
    #[allow(clippy::too_many_arguments)]
    pub fn execute_durable_turn_with_env(
        &self,
        runtime: &mut WorkspaceRuntime,
        req: &IntegratedRequest,
        satisfied_facts: &BTreeSet<String>,
        env: &TrustedVerificationEnv,
        cancel_token: Option<&Arc<AtomicBool>>,
        stage_hook: Option<&dyn Fn(TurnStageHook)>,
        on_cognitive_eval: Option<&dyn Fn()>,
    ) -> Result<IntegratedReceipt, IntegratedError> {
        self.execute_durable_turn_with_commit_guard(
            runtime,
            req,
            satisfied_facts,
            env,
            cancel_token,
            stage_hook,
            on_cognitive_eval,
            None,
        )
    }

    /// Same as [`Self::execute_durable_turn_with_env`], additionally running `pre_commit_guard`
    /// right inside the authoritative M1 commit lock (for live authority epoch/revocation checks).
    #[allow(clippy::too_many_arguments)]
    pub fn execute_durable_turn_with_commit_guard(
        &self,
        runtime: &mut WorkspaceRuntime,
        req: &IntegratedRequest,
        satisfied_facts: &BTreeSet<String>,
        env: &TrustedVerificationEnv,
        cancel_token: Option<&Arc<AtomicBool>>,
        stage_hook: Option<&dyn Fn(TurnStageHook)>,
        on_cognitive_eval: Option<&dyn Fn()>,
        pre_commit_guard: Option<&dyn Fn() -> Result<(), KernelError>>,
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
            if let Some(guard) = pre_commit_guard {
                guard().map_err(|e| IntegratedError::Turn(TurnError::from(e)))?;
            }
            let mut receipt: IntegratedReceipt = serde_json::from_str(&existing.response_json)
                .map_err(|e| IntegratedError::Turn(TurnError::InvalidReceipt(e.to_string())))?;
            receipt.turn.replayed = true;
            return Ok(receipt);
        }

        // Cognitive evaluation executes ONLY for genuinely new requests!
        if let Some(cb) = on_cognitive_eval {
            cb();
        }
        let eval_base_rev = runtime
            .tx_revision()
            .map_err(|e| IntegratedError::Turn(TurnError::from(e)))?;
        let view = runtime.workspace().read_view();
        let eval = evaluate_subsystems(req, satisfied_facts, Some(&view), env)?;
        let meaning =
            hbllm_hcir_codec::lower_to_meaning_ir(&req.text_query, req.language_tag.as_deref());
        let (mut staged, sensor_recorded, memory_committed) =
            stage_turn_nodes(&turn_req, &meaning, cancel_token, stage_hook)?;
        staged.extend(eval.extra_nodes.iter().cloned());

        let (rec, replayed) = runtime
            .execute_durable_turn_checked(
                INTEGRATED_TURN_RECEIPT_KIND,
                &req.idempotency_key,
                &combined_digest,
                Some(eval_base_rev),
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
                    if let Some(guard) = pre_commit_guard {
                        guard()?;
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
        let view = ws.read_view();
        let default_env = TrustedVerificationEnv::default();
        let eval = evaluate_subsystems(req, satisfied_facts, Some(&view), &default_env)?;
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

/// Typed 13-stage cognitive cycle contract unifying request, security context,
/// belief revision, planning, authorization, execution outcome, feedback, and learning
/// over the single canonical [`IntegratedRuntime`] lifecycle (zero duplicate pipeline).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CognitiveCycleContract {
    pub cycle_id: String,
    pub tenant_principal: Option<String>,
    pub authority_epoch: u64,
    pub belief_revision_after: u64,
    pub observation_present: bool,
    pub selected_goals: Vec<String>,
    pub reasoning_digest: String,
    pub proposed_actions: Vec<String>,
    pub cortical_proposed_ops: usize,
    pub authorization_approved: bool,
    pub execution_status: String,
    pub feedback_summary: Option<String>,
    pub learning_updated: bool,
}

impl CognitiveCycleContract {
    pub fn from_integrated_cycle(
        req: &IntegratedRequest,
        env: &TrustedVerificationEnv,
        receipt: &IntegratedReceipt,
        selected_goals: Vec<String>,
        feedback_summary: Option<String>,
        learning_updated: bool,
    ) -> Self {
        let mut proposed_actions = Vec::new();
        if let Some(ref act) = req.requested_actuator {
            proposed_actions.push(act.clone());
        }
        proposed_actions.extend(receipt.plan_order.iter().cloned());
        let cortical_proposed_ops = receipt
            .fused
            .as_ref()
            .map(|f| f.cortical_proposed_ops)
            .unwrap_or(0);
        let authorization_approved = !env.grant_revoked
            && !env.grant_expired
            && receipt
                .fused
                .as_ref()
                .and_then(|f| f.cortical_approved)
                .unwrap_or(env.policy_allows);
        Self {
            cycle_id: req.idempotency_key.clone(),
            tenant_principal: env.principal.clone(),
            authority_epoch: env.authority_epoch,
            belief_revision_after: receipt.turn.revision_after,
            observation_present: req.sensor.is_some()
                || req.vision_input.is_some()
                || req.audio_input.is_some()
                || req.cortical_input.is_some()
                || !req.text_query.is_empty(),
            selected_goals,
            reasoning_digest: receipt.integrated_digest.clone(),
            proposed_actions,
            cortical_proposed_ops,
            authorization_approved,
            execution_status: format!("{:?}", receipt.turn.action_status),
            feedback_summary,
            learning_updated,
        }
    }
}
