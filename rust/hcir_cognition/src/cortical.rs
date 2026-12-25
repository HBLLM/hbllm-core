//! Pure 5-stage Cortical Epistemic Loop (`PerceptionStage -> AssimilationStage ->
//! SimulationStage -> DeliberationStage -> MotorStage`).
//!
//! Enforces the Reasoning & State Ownership invariants:
//! *"Operators calculate. HCIR decides what becomes reality."*
//! Every stage receives immutable inputs and returns pure result structures
//! (`ProposedGraphOp` + `MotorProposal`), performing zero direct graph mutation.
//! Zero Python, zero PyO3, zero LLM dependencies, `#![forbid(unsafe_code)]`.

use std::collections::{BTreeMap, BTreeSet};

use hbllm_compute::kernels::{
    bitboard_simulate_rollout_core, fast_astar_search_core, forecast_hazard_density_core,
};
use hbllm_hcir_vm::{
    BranchMode, CapabilityClass, CognitiveMode, CognitiveStatus, ScopedBudgetEnforcer,
    VerificationContext, VerificationPipeline,
};
use serde::{Deserialize, Serialize};

use crate::modalities::{ObservationEnvelope, TrackedObject, VisionPipeline};
use crate::world::{ReasoningEngine, WorldModel};

/// Pure graph mutation proposal emitted by cortical stages (never applied directly).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProposedGraphOp {
    pub op_id: String,
    pub kind: String,
    pub node_id: String,
    pub properties: BTreeMap<String, String>,
}

/// Motor action proposal produced by Stage 5 (`MotorStage`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MotorProposal {
    pub step_index: u64,
    pub action: String,
    pub target: Option<(usize, usize)>,
    pub planned_path: Vec<(usize, usize)>,
    pub approved: bool,
    pub status: CognitiveStatus,
    pub reason: Option<String>,
}

/// Immutable sensory input bundle for one epistemic cycle.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CorticalInput {
    pub frame_index: u64,
    pub height: usize,
    pub width: usize,
    pub start: (usize, usize),
    pub goal: (usize, usize),
    pub static_barriers: Vec<(usize, usize)>,
    /// Dynamic hazard tracks `(row, col, dr, dc)`.
    pub hazard_tracks: Vec<(i32, i32, i32, i32)>,
    pub hazard_horizon: usize,
    pub hazard_threshold: f32,
    pub observed_objects: Vec<(String, [f32; 4], bool)>,
    pub raw_observation: Vec<u8>,
    pub envelope: ObservationEnvelope,
    pub principal: Option<String>,
    pub granted_scopes: BTreeSet<String>,
    pub now_ms: u64,
    pub deadline_ms: u64,
}

/// Outputs of each individual cortical stage (auditable pure trace).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PerceptionOutput {
    pub verified_envelope: bool,
    pub tracked_objects: Vec<TrackedObject>,
    pub proposed_ops: Vec<ProposedGraphOp>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AssimilationOutput {
    pub prediction_error: f64,
    pub contradiction_count: usize,
    pub hazard_density: Vec<f32>,
    pub hazard_barriers: Vec<(usize, usize)>,
    pub proposed_ops: Vec<ProposedGraphOp>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SimulationOutput {
    pub planned_path: Vec<(usize, usize)>,
    pub rollout_reached_goal: bool,
    pub rollout_steps: usize,
    pub final_pos: (usize, usize),
    pub action_deltas: Vec<(isize, isize)>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DeliberationOutput {
    pub approved: bool,
    pub status: CognitiveStatus,
    pub reason: Option<String>,
    pub chosen_action: String,
    pub budget_remaining_steps: u64,
}

/// Complete pure result of one 5-stage epistemic cycle.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CorticalCycleResult {
    pub perception: PerceptionOutput,
    pub assimilation: AssimilationOutput,
    pub simulation: SimulationOutput,
    pub deliberation: DeliberationOutput,
    pub motor: MotorProposal,
    pub proposed_ops: Vec<ProposedGraphOp>,
}

/// Pure 5-stage cortical pipeline (`Perception -> Assimilation -> Simulation -> Deliberation -> Motor`).
pub struct CorticalPipeline {
    max_frame_dim: usize,
    max_payload_bytes: usize,
    max_clock_drift_ms: i64,
    verifier: VerificationPipeline,
}

impl Default for CorticalPipeline {
    fn default() -> Self {
        Self::new(256, 1_048_576, 60_000)
    }
}

impl CorticalPipeline {
    pub fn new(max_frame_dim: usize, max_payload_bytes: usize, max_clock_drift_ms: i64) -> Self {
        Self {
            max_frame_dim,
            max_payload_bytes,
            max_clock_drift_ms,
            verifier: VerificationPipeline::new(),
        }
    }

    /// Stage 1: Sensory perception, envelope integrity check, and object tracking.
    pub fn perception_stage(
        &self,
        input: &CorticalInput,
        vision: &mut VisionPipeline,
    ) -> Result<PerceptionOutput, &'static str> {
        vision.validate_frame(input.width, input.height, 1)?;
        input.envelope.verify(
            &input.raw_observation,
            self.max_payload_bytes,
            input.now_ms as i64,
            self.max_clock_drift_ms,
        )?;
        let mut tracked_objects = Vec::with_capacity(input.observed_objects.len());
        let mut proposed_ops = Vec::with_capacity(input.observed_objects.len());
        for (obj_id, bbox, occluded) in &input.observed_objects {
            let track = vision.update_track(
                obj_id,
                *bbox,
                *occluded,
                input.frame_index,
                &input.envelope.payload_digest,
            );
            let mut props = BTreeMap::new();
            props.insert("occluded".to_string(), occluded.to_string());
            props.insert("frame".to_string(), input.frame_index.to_string());
            props.insert(
                "lineage".to_string(),
                track.rendering_lineage_digest.clone(),
            );
            proposed_ops.push(ProposedGraphOp {
                op_id: format!("perc:{}:{}", input.frame_index, obj_id),
                kind: "UPSERT_NODE".to_string(),
                node_id: format!("obj:{obj_id}"),
                properties: props,
            });
            tracked_objects.push(track);
        }
        Ok(PerceptionOutput {
            verified_envelope: true,
            tracked_objects,
            proposed_ops,
        })
    }

    /// Stage 2: Assimilation, prediction error, contradiction scan, and hazard forecasting.
    pub fn assimilation_stage(
        &self,
        input: &CorticalInput,
        perception: &PerceptionOutput,
        world: &mut WorldModel,
        reasoning: &ReasoningEngine,
    ) -> Result<AssimilationOutput, &'static str> {
        let hazard_density = forecast_hazard_density_core(
            input.height,
            input.width,
            &input.hazard_tracks,
            input.hazard_horizon,
        )?;
        let mut hazard_barriers = Vec::new();
        for r in 0..input.height {
            for c in 0..input.width {
                let idx = r * input.width + c;
                if hazard_density.get(idx).copied().unwrap_or(0.0) >= input.hazard_threshold
                    && (r, c) != input.start
                    && (r, c) != input.goal
                {
                    hazard_barriers.push((r, c));
                }
            }
        }
        let observed_match = perception.verified_envelope && !perception.tracked_objects.is_empty();
        let prediction_error = world.observe_transition(
            "law:frame_observation",
            "observe",
            "sensor_online",
            "envelope_verified",
            false,
            observed_match,
        );
        let contradiction_count = reasoning.detect_contradictions().len();
        let mut proposed_ops = Vec::new();
        if prediction_error > 0.0 || !hazard_barriers.is_empty() {
            let mut props = BTreeMap::new();
            props.insert(
                "prediction_error".to_string(),
                format!("{prediction_error:.4}"),
            );
            props.insert(
                "hazard_cells".to_string(),
                hazard_barriers.len().to_string(),
            );
            props.insert(
                "contradictions".to_string(),
                contradiction_count.to_string(),
            );
            proposed_ops.push(ProposedGraphOp {
                op_id: format!("assim:{}", input.frame_index),
                kind: "UPSERT_NODE".to_string(),
                node_id: format!("epistemic:frame:{}", input.frame_index),
                properties: props,
            });
        }
        Ok(AssimilationOutput {
            prediction_error,
            contradiction_count,
            hazard_density,
            hazard_barriers,
            proposed_ops,
        })
    }

    /// Stage 3: Counterfactual simulation (`fast_astar_search_core` + `bitboard_simulate_rollout_core`).
    pub fn simulation_stage(
        &self,
        input: &CorticalInput,
        assimilation: &AssimilationOutput,
    ) -> SimulationOutput {
        let mut combined_barriers = input.static_barriers.clone();
        combined_barriers.extend_from_slice(&assimilation.hazard_barriers);
        combined_barriers.sort();
        combined_barriers.dedup();

        let planned_path = fast_astar_search_core(
            input.height,
            input.width,
            input.start,
            input.goal,
            &combined_barriers,
        )
        .unwrap_or_default();

        let mut action_deltas = Vec::new();
        for pair in planned_path.windows(2) {
            let dr = pair[1].0 as isize - pair[0].0 as isize;
            let dc = pair[1].1 as isize - pair[0].1 as isize;
            action_deltas.push((dr, dc));
        }

        let (rollout_reached_goal, rollout_steps, final_pos) = if action_deltas.is_empty() {
            (input.start == input.goal, 0, input.start)
        } else {
            bitboard_simulate_rollout_core(
                input.height,
                input.width,
                input.start,
                input.goal,
                &combined_barriers,
                &action_deltas,
            )
        };

        SimulationOutput {
            planned_path,
            rollout_reached_goal,
            rollout_steps,
            final_pos,
            action_deltas,
        }
    }

    /// Stage 4: Prefrontal deliberation, scoped budget gating, and 7-stage verification.
    pub fn deliberation_stage(
        &self,
        input: &CorticalInput,
        assimilation: &AssimilationOutput,
        sim: &SimulationOutput,
        budget: &mut ScopedBudgetEnforcer,
    ) -> DeliberationOutput {
        if let Err(status) =
            budget.enter_node(&format!("delib:{}", input.frame_index), input.now_ms)
        {
            return DeliberationOutput {
                approved: false,
                status,
                reason: Some("budget exhausted or deadline exceeded".to_string()),
                chosen_action: "hold".to_string(),
                budget_remaining_steps: budget.remaining_steps(),
            };
        }
        let chosen_action = match sim.action_deltas.first().copied() {
            Some((-1, 0)) => "move_north",
            Some((1, 0)) => "move_south",
            Some((0, -1)) => "move_west",
            Some((0, 1)) => "move_east",
            Some(_) => "move_step",
            None if input.start == input.goal => "goal_reached",
            None => "hold_blocked",
        }
        .to_string();

        let vctx = VerificationContext {
            branch_mode: BranchMode::Live,
            cognitive_mode: CognitiveMode::Execute,
            capability_class: CapabilityClass::ExternalAction,
            authenticated_principal: input.principal.clone(),
            granted_scopes: input.granted_scopes.clone(),
            required_scopes: BTreeSet::from(["motor.actuate".to_string()]),
            grant_expired: false,
            grant_revoked: false,
            schema_valid: sim.planned_path.is_empty() || sim.rollout_reached_goal,
            schema_version_supported: true,
            existing_normative_tier: 1,
            proposed_normative_tier: 1,
            attempts_verifier_modification: false,
            requested_steps: 1,
            max_steps: 100,
            requested_bytes: 64,
            max_bytes: 65_536,
            deadline_ms: input.deadline_ms,
            now_ms: input.now_ms,
            tainted_evidence_for_privileged_op: false,
            violates_constitutional_rule: assimilation.contradiction_count > 0
                && !sim.rollout_reached_goal,
            policy_allows: true,
            requires_human_intervention: false,
        };
        let verdict = self.verifier.verify(&vctx);
        DeliberationOutput {
            approved: verdict.approved,
            status: verdict.status,
            reason: verdict.reason,
            chosen_action,
            budget_remaining_steps: budget.remaining_steps(),
        }
    }

    /// Stage 5: Pure motor intent emission (zero direct actuator or graph side effect).
    pub fn motor_stage(
        &self,
        input: &CorticalInput,
        sim: &SimulationOutput,
        delib: &DeliberationOutput,
    ) -> MotorProposal {
        let target = sim.planned_path.get(1).copied().or(Some(input.start));
        MotorProposal {
            step_index: input.frame_index,
            action: if delib.approved {
                delib.chosen_action.clone()
            } else {
                "veto".to_string()
            },
            target,
            planned_path: sim.planned_path.clone(),
            approved: delib.approved,
            status: delib.status,
            reason: delib.reason.clone(),
        }
    }

    /// Execute the full 5-stage active inference cycle purely.
    pub fn run_cycle(
        &self,
        input: &CorticalInput,
        vision: &mut VisionPipeline,
        world: &mut WorldModel,
        reasoning: &ReasoningEngine,
        budget: &mut ScopedBudgetEnforcer,
    ) -> Result<CorticalCycleResult, &'static str> {
        if input.height == 0
            || input.width == 0
            || input.height > self.max_frame_dim
            || input.width > self.max_frame_dim
        {
            return Err("cortical grid dimensions out of bounds");
        }
        let perception = self.perception_stage(input, vision)?;
        let assimilation = self.assimilation_stage(input, &perception, world, reasoning)?;
        let simulation = self.simulation_stage(input, &assimilation);
        let deliberation = self.deliberation_stage(input, &assimilation, &simulation, budget);
        let motor = self.motor_stage(input, &simulation, &deliberation);

        let mut proposed_ops =
            Vec::with_capacity(perception.proposed_ops.len() + assimilation.proposed_ops.len());
        proposed_ops.extend(perception.proposed_ops.iter().cloned());
        proposed_ops.extend(assimilation.proposed_ops.iter().cloned());

        Ok(CorticalCycleResult {
            perception,
            assimilation,
            simulation,
            deliberation,
            motor,
            proposed_ops,
        })
    }
}
