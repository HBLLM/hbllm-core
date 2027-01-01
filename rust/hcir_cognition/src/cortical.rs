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
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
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

    /// Execute the full 5-stage active inference cycle paired with the named
    /// cortical faculty ALUs (`AGENTS.md` §2) and ensemble disagreement analysis
    /// (`predictive_reality.py`), preserving pure stage outputs (zero direct graph mutations).
    #[allow(clippy::too_many_arguments)]
    pub fn run_cycle_with_faculties(
        &self,
        input: &CorticalInput,
        vision: &mut VisionPipeline,
        world: &mut WorldModel,
        reasoning: &ReasoningEngine,
        budget: &mut ScopedBudgetEnforcer,
        faculties: &mut CorticalFaculties,
        predictor_outputs: &BTreeMap<String, crate::reasoning_ops::PredictorOutput>,
    ) -> Result<
        (
            CorticalCycleResult,
            crate::reasoning_ops::DisagreementReport,
        ),
        &'static str,
    > {
        let cycle = self.run_cycle(input, vision, world, reasoning, budget)?;
        let _acc_conflict = faculties
            .acc_conflict_monitor
            .observe_error(cycle.assimilation.prediction_error);
        for &cell in &cycle.assimilation.hazard_barriers {
            faculties.hazard_tracker.observe_outcome(
                "dynamic_hazard",
                (cell.0 as i32, cell.1 as i32),
                true,
            );
        }
        let _ = faculties.prediction_budget.consume(1);
        let _ = faculties.budget_governor.try_spend(1, false);
        let disagreement = crate::reasoning_ops::analyze_disagreement(predictor_outputs);
        Ok((cycle, disagreement))
    }
}

/// Named cortical faculty ALU state bundle matching `AGENTS.md` §2 (zero ad-hoc engine attributes).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CorticalFaculties {
    pub body_schema: crate::cortical_faculties::BodySchema,
    pub acc_conflict_monitor: crate::cortical_faculties::AccConflictMonitor,
    pub hazard_tracker: crate::cortical_faculties::HazardTracker,
    pub budget_governor: crate::cortical_faculties::BudgetGovernor,
    pub prediction_budget: crate::cortical_faculties::PredictionBudget,
    pub remote_causal: crate::cortical_faculties::RemoteCausalTracker,
}

impl Default for CorticalFaculties {
    fn default() -> Self {
        Self {
            body_schema: crate::cortical_faculties::BodySchema::new(),
            acc_conflict_monitor: crate::cortical_faculties::AccConflictMonitor::new(0.3, 0.5),
            hazard_tracker: crate::cortical_faculties::HazardTracker::default(),
            budget_governor: crate::cortical_faculties::BudgetGovernor::new(1000, 100),
            prediction_budget: crate::cortical_faculties::PredictionBudget::new(64),
            remote_causal: crate::cortical_faculties::RemoteCausalTracker::new(),
        }
    }
}

// ── Pattern D: TransitionKnowledgeBase, HabenularIOR, & SubgoalStack ────────

/// Causal hypothesis kind enforcing strict actuator isolation (`AGENTS.md` Pattern D).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HypothesisType {
    LocalTransition,
    RemoteMechanism,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TransitionHypothesis {
    pub hypothesis_type: HypothesisType,
    pub premise_feature: String,
    pub action: String,
    pub predicted_outcome: String,
    pub verified: bool,
}

/// Domain-agnostic Dirichlet/Laplace transition KB separating avatar/walkable
/// affordances from verified distal `actuator_features` (`AGENTS.md` Pattern D).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct TransitionKnowledgeBase {
    counts: BTreeMap<(String, String), BTreeMap<String, u64>>,
    pub avatar_features: BTreeSet<String>,
    pub walkable_features: BTreeSet<String>,
    pub actuator_features: BTreeSet<String>,
}

impl TransitionKnowledgeBase {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn observe(&mut self, state_sig: &str, action: &str, outcome_sig: &str) {
        let entry = self
            .counts
            .entry((state_sig.to_string(), action.to_string()))
            .or_default();
        *entry.entry(outcome_sig.to_string()).or_insert(0) += 1;
    }

    /// Laplace-smoothed posterior probability $P(\text{outcome} \mid s, a)$.
    pub fn posterior_prob(&self, state_sig: &str, action: &str, outcome_sig: &str) -> f64 {
        let Some(outcomes) = self
            .counts
            .get(&(state_sig.to_string(), action.to_string()))
        else {
            return 0.0;
        };
        let total: u64 = outcomes.values().sum();
        let k = outcomes.len().max(1) as f64;
        let hit = outcomes.get(outcome_sig).copied().unwrap_or(0) as f64;
        (hit + 1.0) / (total as f64 + k)
    }

    /// Admit a hypothesis strictly enforcing Pattern D via the single canonical guard:
    /// ONLY verified `RemoteMechanism` features that are neither avatar nor walkable
    /// may enter `actuator_features`.
    pub fn admit_hypothesis(&mut self, hyp: &TransitionHypothesis) -> bool {
        if !hyp.verified
            || !crate::cortical_faculties::is_valid_remote_mechanism(
                hyp.hypothesis_type == HypothesisType::RemoteMechanism,
                self.avatar_features.contains(&hyp.premise_feature),
                self.walkable_features.contains(&hyp.premise_feature),
            )
        {
            return false;
        }
        self.actuator_features.insert(hyp.premise_feature.clone())
    }
}

/// Habenular Inhibition of Return (IOR): suppresses failed/surprising `(state, action)` pairs
/// with per-step exponential decay.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HabenularIOR {
    penalties: BTreeMap<(String, String), f64>,
    pub threshold: f64,
    pub decay_factor: f64,
}

impl Default for HabenularIOR {
    fn default() -> Self {
        Self::new(1.0, 0.85)
    }
}

impl HabenularIOR {
    pub fn new(threshold: f64, decay_factor: f64) -> Self {
        Self {
            penalties: BTreeMap::new(),
            threshold: threshold.max(0.0),
            decay_factor: decay_factor.clamp(0.0, 1.0),
        }
    }

    pub fn record_failure(&mut self, state_sig: &str, action: &str, penalty: f64) {
        if !penalty.is_finite() || penalty <= 0.0 {
            return;
        }
        let key = (state_sig.to_string(), action.to_string());
        *self.penalties.entry(key).or_insert(0.0) += penalty;
    }

    pub fn is_inhibited(&self, state_sig: &str, action: &str) -> bool {
        self.penalties
            .get(&(state_sig.to_string(), action.to_string()))
            .is_some_and(|&p| p >= self.threshold)
    }

    pub fn decay_step(&mut self) {
        let factor = self.decay_factor;
        self.penalties.retain(|_, v| {
            *v *= factor;
            *v > 1e-4
        });
    }
}

/// Bounded subgoal stack invalidating stale plans on world surprise / divergence.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SubgoalStack {
    stack: Vec<String>,
    max_depth: usize,
}

impl Default for SubgoalStack {
    fn default() -> Self {
        Self::new(32)
    }
}

impl SubgoalStack {
    pub fn new(max_depth: usize) -> Self {
        Self {
            stack: Vec::new(),
            max_depth: max_depth.max(1),
        }
    }

    pub fn push(&mut self, goal: impl Into<String>) -> Result<(), &'static str> {
        if self.stack.len() >= self.max_depth {
            return Err("subgoal stack full");
        }
        self.stack.push(goal.into());
        Ok(())
    }

    pub fn pop(&mut self) -> Option<String> {
        self.stack.pop()
    }

    pub fn peek(&self) -> Option<&str> {
        self.stack.last().map(String::as_str)
    }

    pub fn len(&self) -> usize {
        self.stack.len()
    }

    pub fn is_empty(&self) -> bool {
        self.stack.is_empty()
    }

    /// Clear stale queued subgoals whenever `prediction_error >= threshold`.
    pub fn invalidate_on_surprise(&mut self, prediction_error: f64, threshold: f64) -> usize {
        if prediction_error.is_finite() && prediction_error >= threshold {
            let cleared = self.stack.len();
            self.stack.clear();
            cleared
        } else {
            0
        }
    }
}
