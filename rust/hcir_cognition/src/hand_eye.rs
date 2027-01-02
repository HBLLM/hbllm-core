//! Universal cross-modal closed-loop perception-action-feedback coordinator
//! ("hand-eye coordination" generalized across EVERY input and output modality):
//!
//! `Input Observation (any ModalityKind) -> HCIR Graph Representation -> State Estimation ->`
//! `Goal -> STRIPS Planning (penalty-weighted) -> Action Authorization ->`
//! `Output Command (any ModalityKind, idempotent) -> Feedback (any ModalityKind) -> Learning`.
//!
//! Applies identically across:
//! - Vision -> Actuator (feedback: Vision / Sensor)
//! - Audio -> Audio / Speech (feedback: Audio self-echo / intelligibility error)
//! - Text -> Text (feedback: Text user correction / contradiction)
//! - Sensor -> Actuator (feedback: Sensor delta / calibration error)
//! - Video -> Text / Audio / Actuator (feedback: subsequent frame / operator response)
//! - Any cross-modal pairing (e.g. Vision -> Audio, Text -> Actuator)
//!
//! Physical actuation stays strictly behind [`ActionAuthorizationGate`] + [`EmergencyStop`]
//! and a pluggable transport (simulated in CI — never claims physical hardware validation).

use std::collections::{BTreeMap, BTreeSet, HashMap};

use hbllm_compute::snn_core::{
    NeuromodulationEngine, NeuromodulatorSnapshot, ReasoningNetwork, ReflexArcSnapshot,
    SpikingReflexArc, StdpRule,
};
use hbllm_hcir_graph::{FastEdge, FastNode, GraphState};
use serde::{Deserialize, Serialize};

use crate::planning::{solve_strips_plan, StripsOperator};
use crate::planning_alus::SimpleTemporalNetwork;
use crate::world::WorldModel;

/// Any sensory input, output emission, or feedback channel participating in closed-loop control.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModalityKind {
    Text,
    Audio,
    Vision,
    Video,
    Sensor,
    Actuator,
    Symbolic,
}

impl ModalityKind {
    pub fn as_str(self) -> &'static str {
        match self {
            ModalityKind::Text => "text",
            ModalityKind::Audio => "audio",
            ModalityKind::Vision => "vision",
            ModalityKind::Video => "video",
            ModalityKind::Sensor => "sensor",
            ModalityKind::Actuator => "actuator",
            ModalityKind::Symbolic => "symbolic",
        }
    }
}

/// Modality-agnostic sensory input observation lifted into HCIR.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SensoryInputEvent {
    pub event_id: String,
    pub modality: ModalityKind,
    pub subject_id: String,
    #[serde(default)]
    pub features: BTreeMap<String, f64>,
    #[serde(default)]
    pub symbols: BTreeSet<String>,
    pub confidence: f64,
    pub timestamp_ms: u64,
}

/// Modality-agnostic output command emitted by the closed loop.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OutputCommand {
    pub idempotency_key: String,
    pub input_modalities: BTreeSet<ModalityKind>,
    pub output_modality: ModalityKind,
    pub action: String,
    pub target_id: String,
    #[serde(default)]
    pub params: BTreeMap<String, f64>,
    #[serde(default)]
    pub symbols: BTreeSet<String>,
    pub authorization_token: String,
}

/// Feedback observed on ANY modality verifying whether the emitted output achieved its goal.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OutputFeedback {
    pub idempotency_key: String,
    pub feedback_modality: ModalityKind,
    pub executed: bool,
    pub error_magnitude: f64,
    #[serde(default)]
    pub achieved_facts: BTreeSet<String>,
    pub lost_ack: bool,
    pub detail: String,
}

/// Authorization gate invoked before EVERY output emission across any modality.
pub trait CrossModalAuthorizationGate {
    fn authorize(&self, cmd: &OutputCommand) -> Result<(), String>;
}

/// Pluggable output + feedback transport (simulated in CI; physical rigs required for hardware).
pub trait CrossModalTransport {
    fn dispatch(&mut self, cmd: &OutputCommand) -> Result<OutputFeedback, String>;
    fn is_simulated(&self) -> bool;
}

/// Audit record of one closed-loop cycle across any input -> output -> feedback modality triple.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CrossModalCycleTrace {
    pub validation_level: String,
    pub input_modalities: Vec<ModalityKind>,
    pub output_modality: ModalityKind,
    pub feedback_modalities: Vec<ModalityKind>,
    pub observed_subjects: Vec<String>,
    pub derived_relations: Vec<SpatialRelation>,
    pub selected_target: String,
    pub planned_actions: Vec<String>,
    pub executed_commands: Vec<String>,
    pub corrective_replan_count: usize,
    pub learned_failure_penalties: BTreeMap<String, u64>,
    pub goal_achieved: bool,
    pub aborted_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reflex_vetoed_actions: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reflex_habit_action: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_confidence: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_stdp_updates: Option<u64>,
}

/// Serializable snapshot of [`SpikingReflexArc`] learned Go/No-Go memory.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SerializableReflexState {
    pub habit_threshold: usize,
    pub max_entries: usize,
    pub clock: f64,
    pub nogo: Vec<(Vec<u8>, String, f64)>,
    pub go: Vec<(Vec<u8>, String, String, usize, f64)>,
}

impl From<ReflexArcSnapshot> for SerializableReflexState {
    fn from(s: ReflexArcSnapshot) -> Self {
        Self {
            habit_threshold: s.habit_threshold,
            max_entries: s.max_entries,
            clock: s.clock,
            nogo: s.nogo,
            go: s.go,
        }
    }
}

impl From<SerializableReflexState> for ReflexArcSnapshot {
    fn from(s: SerializableReflexState) -> Self {
        Self {
            habit_threshold: s.habit_threshold,
            max_entries: s.max_entries,
            clock: s.clock,
            nogo: s.nogo,
            go: s.go,
        }
    }
}

/// Serializable snapshot of [`NeuromodulationEngine`] state.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SerializableNeuromodulatorState {
    pub dopamine: f64,
    pub serotonin: f64,
    pub norepinephrine: f64,
    pub acetylcholine: f64,
    pub gaba: f64,
    pub glutamate: f64,
    pub last_update: f64,
    pub decay_half_life: f64,
    pub signal_count: u64,
}

impl From<NeuromodulatorSnapshot> for SerializableNeuromodulatorState {
    fn from(s: NeuromodulatorSnapshot) -> Self {
        Self {
            dopamine: s.dopamine,
            serotonin: s.serotonin,
            norepinephrine: s.norepinephrine,
            acetylcholine: s.acetylcholine,
            gaba: s.gaba,
            glutamate: s.glutamate,
            last_update: s.last_update,
            decay_half_life: s.decay_half_life,
            signal_count: s.signal_count,
        }
    }
}

impl From<SerializableNeuromodulatorState> for NeuromodulatorSnapshot {
    fn from(s: SerializableNeuromodulatorState) -> Self {
        Self {
            dopamine: s.dopamine,
            serotonin: s.serotonin,
            norepinephrine: s.norepinephrine,
            acetylcholine: s.acetylcholine,
            gaba: s.gaba,
            glutamate: s.glutamate,
            last_update: s.last_update,
            decay_half_life: s.decay_half_life,
            signal_count: s.signal_count,
        }
    }
}

/// Serializable snapshot of [`ReasoningNetwork`] synaptic weights and STDP counter.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SerializableReasoningState {
    pub weights: Vec<Vec<Vec<f64>>>,
    pub stdp_updates: u64,
}

/// Durable state exported across restarts so unresolved executions and clock monotonicity survive.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CrossModalCoordinatorState {
    pub failure_penalties: BTreeMap<String, u64>,
    pub executed_keys: BTreeSet<String>,
    pub unresolved_keys: BTreeSet<String>,
    #[serde(default)]
    pub unresolved_actions: BTreeMap<String, String>,
    pub seen_feedback_keys: BTreeSet<String>,
    pub last_clock_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reflex_snapshot: Option<SerializableReflexState>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub neuromodulator_snapshot: Option<SerializableNeuromodulatorState>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_snapshot: Option<SerializableReasoningState>,
}

/// Universal closed-loop coordinator applying hand-eye coordination between EVERY input & output.
#[derive(Clone, Debug)]
pub struct CrossModalLoopCoordinator {
    pub graph: GraphState,
    pub world: WorldModel,
    pub estop: EmergencyStop,
    pub failure_penalties: BTreeMap<String, u64>,
    /// System-1 basal-ganglia Go/No-Go spiking reflex layer fed strictly by verified outcomes.
    pub reflex_arc: SpikingReflexArc,
    /// Deterministic neuromodulator state modulating System-1 caution & habit gating.
    pub neuromodulator: NeuromodulationEngine,
    /// Reward-modulated STDP 3-layer spiking network evaluating causal chain confidence.
    pub reasoning_net: ReasoningNetwork,
    executed_keys: BTreeSet<String>,
    unresolved_keys: BTreeSet<String>,
    unresolved_actions: BTreeMap<String, String>,
    seen_feedback_keys: BTreeSet<String>,
    last_clock_ms: Option<u64>,
}

impl Default for CrossModalLoopCoordinator {
    fn default() -> Self {
        Self {
            graph: GraphState::default(),
            world: WorldModel::default(),
            estop: EmergencyStop::default(),
            failure_penalties: BTreeMap::new(),
            reflex_arc: SpikingReflexArc::new(2, 128),
            neuromodulator: NeuromodulationEngine::new(30.0, 0.0),
            reasoning_net: ReasoningNetwork::new(3, Some(StdpRule::default())),
            executed_keys: BTreeSet::new(),
            unresolved_keys: BTreeSet::new(),
            unresolved_actions: BTreeMap::new(),
            seen_feedback_keys: BTreeSet::new(),
            last_clock_ms: None,
        }
    }
}

/// Temporal freshness & confidence guard for closed-loop sensorimotor cycles.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TemporalAlignmentPolicy {
    pub now_ms: u64,
    pub max_observation_age_ms: u64,
    pub min_confidence: f64,
    pub max_feedback_lag_ms: u64,
}

/// Audit summary returned by [`CrossModalLoopCoordinator::execute_cross_modal_cycle_timed`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TemporalCycleReport {
    pub trace: CrossModalCycleTrace,
    pub stale_observations_rejected: usize,
    pub low_confidence_rejected: usize,
    pub command_sent_ms: Option<u64>,
    pub feedback_received_ms: Option<u64>,
    pub temporal_alignment_ok: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stn_windows: Option<BTreeMap<String, (f64, f64)>>,
}

impl CrossModalLoopCoordinator {
    pub fn new() -> Self {
        Self::default()
    }

    /// Export learned failure penalties for durable persistence across restarts.
    pub fn export_failure_penalties(&self) -> BTreeMap<String, u64> {
        self.failure_penalties.clone()
    }

    /// Restore previously persisted failure penalties after process restart.
    pub fn restore_failure_penalties(&mut self, penalties: BTreeMap<String, u64>) {
        self.failure_penalties = penalties;
    }

    /// Export full coordinator state (penalties, executed/unresolved keys, feedback dedup, clock,
    /// SNN reflex arc, neuromodulator, and STDP reasoning weights).
    pub fn export_state(&self) -> CrossModalCoordinatorState {
        CrossModalCoordinatorState {
            failure_penalties: self.failure_penalties.clone(),
            executed_keys: self.executed_keys.clone(),
            unresolved_keys: self.unresolved_keys.clone(),
            unresolved_actions: self.unresolved_actions.clone(),
            seen_feedback_keys: self.seen_feedback_keys.clone(),
            last_clock_ms: self.last_clock_ms,
            reflex_snapshot: Some(self.reflex_arc.export_snapshot().into()),
            neuromodulator_snapshot: Some(self.neuromodulator.export_snapshot().into()),
            reasoning_snapshot: Some(SerializableReasoningState {
                weights: self.reasoning_net.export_weights(),
                stdp_updates: self.reasoning_net.stdp_updates(),
            }),
        }
    }

    /// Restore full coordinator state after restart so unresolved executions cannot be re-dispatched,
    /// monotonic clock checks remain active, and learned SNN state persists.
    pub fn restore_state(&mut self, state: CrossModalCoordinatorState) {
        self.failure_penalties = state.failure_penalties;
        self.executed_keys = state.executed_keys;
        self.unresolved_keys = state.unresolved_keys;
        self.unresolved_actions = state.unresolved_actions;
        self.seen_feedback_keys = state.seen_feedback_keys;
        self.last_clock_ms = state.last_clock_ms;
        if let Some(rs) = state.reflex_snapshot {
            self.reflex_arc = SpikingReflexArc::from_snapshot(rs.into());
        }
        if let Some(ns) = state.neuromodulator_snapshot {
            self.neuromodulator = NeuromodulationEngine::from_snapshot(ns.into());
        }
        if let Some(rns) = state.reasoning_snapshot {
            self.reasoning_net.restore_weights(&rns.weights);
        }
    }

    /// Keys whose execution outcome is uncertain and must not be blindly retried until reconciled.
    pub fn unresolved_keys(&self) -> &BTreeSet<String> {
        &self.unresolved_keys
    }

    /// Explicitly reconcile an uncertain command after external verification.
    /// Increments the action's learned failure penalty only when `confirmed_failure` is `true`.
    pub fn reconcile_unresolved_key(&mut self, idem_key: &str, confirmed_failure: bool) -> bool {
        if !self.unresolved_keys.remove(idem_key) {
            return false;
        }
        let action_opt = self.unresolved_actions.remove(idem_key);
        if confirmed_failure {
            if let Some(action) = action_opt {
                *self.failure_penalties.entry(action).or_insert(0) += 1;
            }
        }
        true
    }

    /// Temporally gated cross-modal cycle rejecting E-stop, clock rollback, timestamp overflow/sentinel,
    /// stale/future/low-confidence observations before actuation, and pre-command or excessively delayed feedback.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_cross_modal_cycle_timed(
        &mut self,
        inputs: &[SensoryInputEvent],
        output_modality: ModalityKind,
        goal_facts: &BTreeSet<String>,
        operators: &[StripsOperator],
        initial_facts: &BTreeSet<String>,
        target_id: &str,
        output_params: &BTreeMap<String, f64>,
        max_error_tolerance: f64,
        auth_token: &str,
        policy: &TemporalAlignmentPolicy,
        feedback_received_ms: u64,
        auth_gate: &dyn CrossModalAuthorizationGate,
        transport: &mut dyn CrossModalTransport,
        max_replans: usize,
    ) -> TemporalCycleReport {
        let validation_level = if transport.is_simulated() {
            "SIMULATED_TRANSPORT_HARDWARE_BLOCKED".to_string()
        } else {
            "LIVE_DEVICE_OR_CHANNEL".to_string()
        };
        let abort_timed = |reason: String,
                           stale: usize,
                           low_conf: usize,
                           sent: Option<u64>,
                           recv: Option<u64>,
                           penalties: &BTreeMap<String, u64>,
                           fresh: &[SensoryInputEvent]| {
            TemporalCycleReport {
                trace: CrossModalCycleTrace {
                    validation_level: validation_level.clone(),
                    input_modalities: fresh
                        .iter()
                        .map(|e| e.modality)
                        .collect::<BTreeSet<_>>()
                        .into_iter()
                        .collect(),
                    output_modality,
                    feedback_modalities: Vec::new(),
                    observed_subjects: fresh
                        .iter()
                        .map(|e| e.subject_id.clone())
                        .collect::<BTreeSet<_>>()
                        .into_iter()
                        .collect(),
                    derived_relations: Vec::new(),
                    selected_target: target_id.into(),
                    planned_actions: Vec::new(),
                    executed_commands: Vec::new(),
                    corrective_replan_count: 0,
                    learned_failure_penalties: penalties.clone(),
                    goal_achieved: false,
                    aborted_reason: Some(reason),
                    reflex_vetoed_actions: Vec::new(),
                    reflex_habit_action: None,
                    reasoning_confidence: None,
                    reasoning_stdp_updates: None,
                },
                stale_observations_rejected: stale,
                low_confidence_rejected: low_conf,
                command_sent_ms: sent,
                feedback_received_ms: recv,
                temporal_alignment_ok: false,
                stn_windows: None,
            }
        };

        if self.estop.is_latched() {
            return abort_timed(
                format!(
                    "emergency_stop_latched: {}",
                    self.estop.reason().unwrap_or("unknown")
                ),
                0,
                0,
                None,
                None,
                &self.failure_penalties,
                &[],
            );
        }
        if policy.now_ms == u64::MAX
            || feedback_received_ms == u64::MAX
            || inputs.iter().any(|e| e.timestamp_ms == u64::MAX)
        {
            return abort_timed(
                "timestamp_overflow_or_sentinel".into(),
                0,
                0,
                None,
                Some(feedback_received_ms),
                &self.failure_penalties,
                &[],
            );
        }
        if let Some(prev) = self.last_clock_ms {
            if policy.now_ms < prev {
                return abort_timed(
                    "clock_rollback_detected".into(),
                    0,
                    0,
                    None,
                    Some(feedback_received_ms),
                    &self.failure_penalties,
                    &[],
                );
            }
        }
        self.last_clock_ms = Some(policy.now_ms);

        let mut stale_rejected = 0usize;
        let mut low_conf_rejected = 0usize;
        let mut fresh_inputs = Vec::with_capacity(inputs.len());
        for ev in inputs {
            if !ev.confidence.is_finite() || ev.confidence < policy.min_confidence {
                low_conf_rejected += 1;
                continue;
            }
            if ev.timestamp_ms > policy.now_ms
                || policy.now_ms.saturating_sub(ev.timestamp_ms) > policy.max_observation_age_ms
            {
                stale_rejected += 1;
                continue;
            }
            fresh_inputs.push(ev.clone());
        }
        let command_sent_ms = Some(policy.now_ms);
        // Reject out-of-order (pre-command) or excessively delayed feedback BEFORE dispatching.
        let temporal_ok = feedback_received_ms >= policy.now_ms
            && feedback_received_ms.saturating_sub(policy.now_ms) <= policy.max_feedback_lag_ms;
        if !temporal_ok {
            return abort_timed(
                if feedback_received_ms < policy.now_ms {
                    "feedback_precedes_command_dispatch".into()
                } else {
                    "feedback_latency_exceeded".into()
                },
                stale_rejected,
                low_conf_rejected,
                command_sent_ms,
                Some(feedback_received_ms),
                &self.failure_penalties,
                &fresh_inputs,
            );
        }
        // Verify observation freshness and feedback lag jointly via SimpleTemporalNetwork (STN)
        // using relative offsets from `policy.now_ms` so epoch-ms values stay exact.
        let mut stn = SimpleTemporalNetwork::new();
        stn.add_window("dispatch", 0.0, 0.0);
        stn.add_precedence(
            "dispatch",
            "feedback",
            0.0,
            policy.max_feedback_lag_ms as f64,
        );
        let fb_lag = (feedback_received_ms as i128 - policy.now_ms as i128) as f64;
        stn.add_window("feedback", fb_lag, fb_lag);
        for (i, ev) in fresh_inputs.iter().enumerate() {
            let obs_node = format!("obs:{i}");
            let age = (policy.now_ms - ev.timestamp_ms) as f64;
            stn.add_window(&obs_node, -age, -age);
            stn.add_precedence(
                &obs_node,
                "dispatch",
                0.0,
                policy.max_observation_age_ms as f64,
            );
        }
        let Some(stn_windows) = stn.solve_windows() else {
            return abort_timed(
                "stn_temporal_constraint_infeasible".into(),
                stale_rejected,
                low_conf_rejected,
                command_sent_ms,
                Some(feedback_received_ms),
                &self.failure_penalties,
                &fresh_inputs,
            );
        };
        let trace = self.execute_cross_modal_cycle(
            &fresh_inputs,
            output_modality,
            goal_facts,
            operators,
            initial_facts,
            target_id,
            output_params,
            max_error_tolerance,
            auth_token,
            auth_gate,
            transport,
            max_replans,
        );
        TemporalCycleReport {
            trace,
            stale_observations_rejected: stale_rejected,
            low_confidence_rejected: low_conf_rejected,
            command_sent_ms,
            feedback_received_ms: Some(feedback_received_ms),
            temporal_alignment_ok: true,
            stn_windows: Some(stn_windows),
        }
    }

    /// Execute the 9-step closed loop for any `(inputs -> output_modality -> feedback_modality)`.
    /// Rejects non-finite/non-positive confidence inputs, unauthorized outputs, latched E-stop,
    /// and lost acknowledgements (never blindly resends!).
    #[allow(clippy::too_many_arguments)]
    pub fn execute_cross_modal_cycle(
        &mut self,
        inputs: &[SensoryInputEvent],
        output_modality: ModalityKind,
        goal_facts: &BTreeSet<String>,
        operators: &[StripsOperator],
        initial_facts: &BTreeSet<String>,
        target_id: &str,
        output_params: &BTreeMap<String, f64>,
        max_error_tolerance: f64,
        auth_token: &str,
        auth_gate: &dyn CrossModalAuthorizationGate,
        transport: &mut dyn CrossModalTransport,
        max_replans: usize,
    ) -> CrossModalCycleTrace {
        let validation_level = if transport.is_simulated() {
            "SIMULATED_TRANSPORT_HARDWARE_BLOCKED".to_string()
        } else {
            "LIVE_DEVICE_OR_CHANNEL".to_string()
        };
        let tol = if max_error_tolerance.is_finite() && max_error_tolerance >= 0.0 {
            max_error_tolerance
        } else {
            0.05
        };

        // 1–2. Input observations (any modality) -> shared HCIR GraphState.
        let mut input_mods: BTreeSet<ModalityKind> = BTreeSet::new();
        let mut spatial_positions: BTreeMap<String, [f64; 3]> = BTreeMap::new();
        let mut seen_subjects: BTreeSet<String> = BTreeSet::new();
        for ev in inputs {
            if !ev.confidence.is_finite()
                || ev.confidence <= 0.0
                || ev.features.values().any(|v| !v.is_finite())
            {
                continue;
            }
            input_mods.insert(ev.modality);
            seen_subjects.insert(ev.subject_id.clone());
            let nid = format!("entity:{}", ev.subject_id);
            let mut props = HashMap::new();
            props.insert("event_id".into(), ev.event_id.clone());
            props.insert("modality".into(), ev.modality.as_str().into());
            props.insert("confidence".into(), ev.confidence.to_string());
            props.insert("timestamp_ms".into(), ev.timestamp_ms.to_string());
            for (fk, fv) in &ev.features {
                props.insert(format!("feat.{fk}"), fv.to_string());
            }
            if !ev.symbols.is_empty() {
                let joined: Vec<&str> = ev.symbols.iter().map(String::as_str).collect();
                props.insert("symbols".into(), joined.join(","));
            }
            self.graph = self.graph.with_node_added(FastNode {
                id: nid,
                node_type: "cross_modal_entity".into(),
                lifecycle: "ACTIVE".into(),
                properties: props,
                created_at: ev.timestamp_ms as f64,
            });
            if let (Some(&x), Some(&y), Some(&z)) = (
                ev.features.get("x"),
                ev.features.get("y"),
                ev.features.get("z"),
            ) {
                spatial_positions.insert(ev.subject_id.clone(), [x, y, z]);
            }
        }

        // 3. State estimation: derive cross-modal spatial & shared-symbol relations.
        let mut relations = Vec::new();
        let objs: Vec<(&String, &[f64; 3])> = spatial_positions.iter().collect();
        for (a_id, a_pos) in &objs {
            for (b_id, b_pos) in &objs {
                if a_id == b_id {
                    continue;
                }
                let mut preds = Vec::with_capacity(2);
                if a_pos[2] > b_pos[2] + 0.05 {
                    preds.push("above");
                }
                if a_pos[0] + 0.05 < b_pos[0] {
                    preds.push("left_of");
                }
                for p in preds {
                    relations.push(SpatialRelation {
                        subject: (*a_id).clone(),
                        predicate: p.into(),
                        object: (*b_id).clone(),
                    });
                    self.graph = self.graph.with_edge_added(FastEdge {
                        id: format!("edge:rel:{a_id}:{p}:{b_id}"),
                        edge_type: p.to_ascii_uppercase(),
                        sources: vec![format!("entity:{a_id}")],
                        targets: vec![format!("entity:{b_id}")],
                        weight: 1.0,
                        properties: HashMap::new(),
                        created_at: 1.0,
                    });
                }
            }
        }
        // Cross-modal association edge whenever two modalities reference the same subject_id.
        for subj in &seen_subjects {
            let mods: BTreeSet<ModalityKind> = inputs
                .iter()
                .filter(|e| e.subject_id == *subj && e.confidence.is_finite() && e.confidence > 0.0)
                .map(|e| e.modality)
                .collect();
            if mods.len() >= 2 {
                let mut iter = mods.iter();
                if let (Some(m1), Some(m2)) = (iter.next(), iter.next()) {
                    relations.push(SpatialRelation {
                        subject: subj.clone(),
                        predicate: format!("aligned_{}_{}", m1.as_str(), m2.as_str()),
                        object: output_modality.as_str().into(),
                    });
                }
            }
        }

        let input_mod_vec: Vec<ModalityKind> = input_mods.iter().copied().collect();
        let subject_vec: Vec<String> = seen_subjects.iter().cloned().collect();

        if self.estop.is_latched() {
            return CrossModalCycleTrace {
                validation_level,
                input_modalities: input_mod_vec,
                output_modality,
                feedback_modalities: Vec::new(),
                observed_subjects: subject_vec,
                derived_relations: relations,
                selected_target: target_id.into(),
                planned_actions: Vec::new(),
                executed_commands: Vec::new(),
                corrective_replan_count: 0,
                learned_failure_penalties: self.failure_penalties.clone(),
                goal_achieved: false,
                aborted_reason: Some(format!(
                    "emergency_stop_latched: {}",
                    self.estop.reason().unwrap_or("unknown")
                )),
                reflex_vetoed_actions: Vec::new(),
                reflex_habit_action: None,
                reasoning_confidence: None,
                reasoning_stdp_updates: None,
            };
        }
        if !seen_subjects.contains(target_id) {
            return CrossModalCycleTrace {
                validation_level,
                input_modalities: input_mod_vec,
                output_modality,
                feedback_modalities: Vec::new(),
                observed_subjects: subject_vec,
                derived_relations: relations,
                selected_target: target_id.into(),
                planned_actions: Vec::new(),
                executed_commands: Vec::new(),
                corrective_replan_count: 0,
                learned_failure_penalties: self.failure_penalties.clone(),
                goal_achieved: false,
                aborted_reason: Some(format!("target_not_observed: {target_id}")),
                reflex_vetoed_actions: Vec::new(),
                reflex_habit_action: None,
                reasoning_confidence: None,
                reasoning_stdp_updates: None,
            };
        }

        // 4–9. Goal -> SNN Reasoning/Reflex Gate -> Planning -> Auth -> Output -> Feedback -> Learning.
        let state_sig =
            blake3::hash(format!("{target_id}|{}", output_modality.as_str()).as_bytes());
        let valid_confs: Vec<f64> = inputs
            .iter()
            .filter(|e| e.confidence.is_finite() && e.confidence > 0.0)
            .map(|e| e.confidence.clamp(0.0, 1.0))
            .collect();
        let chain_prob = if valid_confs.is_empty() {
            0.5
        } else {
            valid_confs.iter().sum::<f64>() / valid_confs.len() as f64
        };
        let chain_len = (1.0 - (operators.len() as f64 / 16.0).min(0.8)).clamp(0.2, 1.0);
        let chain_recency = 0.9;
        let chain_diversity = ((input_mod_vec.len() as f64) / 5.0).clamp(0.2, 1.0);
        let read_ts = self.last_clock_ms.unwrap_or(0) as f64 / 1000.0;
        let reasoning_confidence = Some(self.reasoning_net.evaluate_with_reward(
            chain_prob,
            chain_len,
            chain_recency,
            chain_diversity,
            false,
            0.0,
            read_ts,
        ));
        let mut cur_facts = initial_facts.clone();
        let mut executed = Vec::new();
        let mut planned_actions = Vec::new();
        let mut feedback_mods: Vec<ModalityKind> = Vec::new();
        let mut reflex_vetoed_actions: Vec<String> = Vec::new();
        let mut reflex_habit_action: Option<String> = None;
        let mut replans = 0usize;

        loop {
            let avail_names: Vec<&str> = operators.iter().map(|op| op.id.as_str()).collect();
            let nm = &self.neuromodulator.state;
            let caution_factor =
                (1.0 + (nm.norepinephrine - 0.5) * 0.5 + (0.5 - nm.dopamine) * 0.5)
                    .clamp(0.75, 1.5);
            let reflex = self.reflex_arc.evaluate(
                state_sig.as_bytes(),
                &avail_names,
                target_id,
                caution_factor,
            );
            for v in &reflex.vetoed_actions {
                if !reflex_vetoed_actions.contains(v) {
                    reflex_vetoed_actions.push(v.clone());
                }
            }
            if reflex.habit_action.is_some() {
                reflex_habit_action = reflex.habit_action.clone();
            }
            let build_weighted = |skip_vetoed: bool| -> Vec<StripsOperator> {
                operators
                    .iter()
                    .filter(|op| !skip_vetoed || !reflex.vetoed_actions.contains(&op.id))
                    .map(|op| {
                        let mut o = op.clone();
                        let pen = self.failure_penalties.get(&op.id).copied().unwrap_or(0);
                        o.cost = o.cost.saturating_add(pen.saturating_mul(10));
                        o
                    })
                    .collect()
            };
            // Prefer System-1 reflex-safe alternatives first; fall back to deliberative retry
            // only if vetoing leaves zero feasible plans (EmergencyStop remains unconditional).
            let primary_ops = build_weighted(true);
            let plan_res = match solve_strips_plan(&cur_facts, goal_facts, &primary_ops, 2_000) {
                Ok(p) if p.simulated_verified => Ok(p),
                _ if !reflex.vetoed_actions.is_empty() => {
                    let fallback_ops = build_weighted(false);
                    solve_strips_plan(&cur_facts, goal_facts, &fallback_ops, 2_000)
                }
                other => other,
            };
            let plan = match plan_res {
                Ok(p) if p.simulated_verified => p,
                Ok(_) => {
                    return CrossModalCycleTrace {
                        validation_level,
                        input_modalities: input_mod_vec,
                        output_modality,
                        feedback_modalities: feedback_mods,
                        observed_subjects: subject_vec,
                        derived_relations: relations,
                        selected_target: target_id.into(),
                        planned_actions,
                        executed_commands: executed,
                        corrective_replan_count: replans,
                        learned_failure_penalties: self.failure_penalties.clone(),
                        goal_achieved: false,
                        aborted_reason: Some("plan_unverified".into()),
                        reflex_vetoed_actions,
                        reflex_habit_action,
                        reasoning_confidence,
                        reasoning_stdp_updates: Some(self.reasoning_net.stdp_updates()),
                    };
                }
                Err(e) => {
                    return CrossModalCycleTrace {
                        validation_level,
                        input_modalities: input_mod_vec,
                        output_modality,
                        feedback_modalities: feedback_mods,
                        observed_subjects: subject_vec,
                        derived_relations: relations,
                        selected_target: target_id.into(),
                        planned_actions,
                        executed_commands: executed,
                        corrective_replan_count: replans,
                        learned_failure_penalties: self.failure_penalties.clone(),
                        goal_achieved: false,
                        aborted_reason: Some(format!("planning_error: {e:?}")),
                        reflex_vetoed_actions,
                        reflex_habit_action,
                        reasoning_confidence,
                        reasoning_stdp_updates: Some(self.reasoning_net.stdp_updates()),
                    };
                }
            };

            planned_actions = plan.steps.iter().map(|s| s.id.clone()).collect();
            let mut needs_replan = false;

            for step in &plan.steps {
                if self.estop.is_latched() {
                    return CrossModalCycleTrace {
                        validation_level,
                        input_modalities: input_mod_vec,
                        output_modality,
                        feedback_modalities: feedback_mods,
                        observed_subjects: subject_vec,
                        derived_relations: relations,
                        selected_target: target_id.into(),
                        planned_actions,
                        executed_commands: executed,
                        corrective_replan_count: replans,
                        learned_failure_penalties: self.failure_penalties.clone(),
                        goal_achieved: false,
                        aborted_reason: Some(format!(
                            "emergency_stop_latched: {}",
                            self.estop.reason().unwrap_or("unknown")
                        )),
                        reflex_vetoed_actions,
                        reflex_habit_action,
                        reasoning_confidence,
                        reasoning_stdp_updates: Some(self.reasoning_net.stdp_updates()),
                    };
                }
                let idem_key = format!(
                    "cm:{}:{target_id}:{}:{replans}",
                    output_modality.as_str(),
                    step.id
                );
                let cmd = OutputCommand {
                    idempotency_key: idem_key.clone(),
                    input_modalities: input_mods.clone(),
                    output_modality,
                    action: step.id.clone(),
                    target_id: target_id.into(),
                    params: output_params.clone(),
                    symbols: BTreeSet::new(),
                    authorization_token: auth_token.into(),
                };
                if let Err(e) = auth_gate.authorize(&cmd) {
                    return CrossModalCycleTrace {
                        validation_level,
                        input_modalities: input_mod_vec,
                        output_modality,
                        feedback_modalities: feedback_mods,
                        observed_subjects: subject_vec,
                        derived_relations: relations,
                        selected_target: target_id.into(),
                        planned_actions,
                        executed_commands: executed,
                        corrective_replan_count: replans,
                        learned_failure_penalties: self.failure_penalties.clone(),
                        goal_achieved: false,
                        aborted_reason: Some(format!("authorization_denied: {e}")),
                        reflex_vetoed_actions,
                        reflex_habit_action,
                        reasoning_confidence,
                        reasoning_stdp_updates: Some(self.reasoning_net.stdp_updates()),
                    };
                }
                if self.unresolved_keys.contains(&idem_key) {
                    return CrossModalCycleTrace {
                        validation_level,
                        input_modalities: input_mod_vec,
                        output_modality,
                        feedback_modalities: feedback_mods,
                        observed_subjects: subject_vec,
                        derived_relations: relations,
                        selected_target: target_id.into(),
                        planned_actions,
                        executed_commands: executed,
                        corrective_replan_count: replans,
                        learned_failure_penalties: self.failure_penalties.clone(),
                        goal_achieved: false,
                        aborted_reason: Some("unresolved_command_pending_reconciliation".into()),
                        reflex_vetoed_actions,
                        reflex_habit_action,
                        reasoning_confidence,
                        reasoning_stdp_updates: Some(self.reasoning_net.stdp_updates()),
                    };
                }
                if !self.executed_keys.insert(idem_key.clone()) {
                    continue;
                }
                let fb = match transport.dispatch(&cmd) {
                    Ok(f) => f,
                    Err(e) => {
                        self.unresolved_keys.insert(idem_key.clone());
                        self.unresolved_actions.insert(idem_key, step.id.clone());
                        return CrossModalCycleTrace {
                            validation_level,
                            input_modalities: input_mod_vec,
                            output_modality,
                            feedback_modalities: feedback_mods,
                            observed_subjects: subject_vec,
                            derived_relations: relations,
                            selected_target: target_id.into(),
                            planned_actions,
                            executed_commands: executed,
                            corrective_replan_count: replans,
                            learned_failure_penalties: self.failure_penalties.clone(),
                            goal_achieved: false,
                            aborted_reason: Some(format!("transport_error: {e}")),
                            reflex_vetoed_actions,
                            reflex_habit_action,
                            reasoning_confidence,
                            reasoning_stdp_updates: Some(self.reasoning_net.stdp_updates()),
                        };
                    }
                };
                executed.push(step.id.clone());
                if !feedback_mods.contains(&fb.feedback_modality) {
                    feedback_mods.push(fb.feedback_modality);
                }
                if fb.lost_ack {
                    self.unresolved_keys.insert(idem_key.clone());
                    self.unresolved_actions.insert(idem_key, step.id.clone());
                    return CrossModalCycleTrace {
                        validation_level,
                        input_modalities: input_mod_vec,
                        output_modality,
                        feedback_modalities: feedback_mods,
                        observed_subjects: subject_vec,
                        derived_relations: relations,
                        selected_target: target_id.into(),
                        planned_actions,
                        executed_commands: executed,
                        corrective_replan_count: replans,
                        learned_failure_penalties: self.failure_penalties.clone(),
                        goal_achieved: false,
                        aborted_reason: Some("lost_ack_pending_reconciliation".into()),
                        reflex_vetoed_actions,
                        reflex_habit_action,
                        reasoning_confidence,
                        reasoning_stdp_updates: Some(self.reasoning_net.stdp_updates()),
                    };
                }
                if fb.idempotency_key != cmd.idempotency_key {
                    self.unresolved_keys.insert(idem_key.clone());
                    self.unresolved_actions.insert(idem_key, step.id.clone());
                    return CrossModalCycleTrace {
                        validation_level,
                        input_modalities: input_mod_vec,
                        output_modality,
                        feedback_modalities: feedback_mods,
                        observed_subjects: subject_vec,
                        derived_relations: relations,
                        selected_target: target_id.into(),
                        planned_actions,
                        executed_commands: executed,
                        corrective_replan_count: replans,
                        learned_failure_penalties: self.failure_penalties.clone(),
                        goal_achieved: false,
                        aborted_reason: Some("feedback_command_id_mismatch".into()),
                        reflex_vetoed_actions,
                        reflex_habit_action,
                        reasoning_confidence,
                        reasoning_stdp_updates: Some(self.reasoning_net.stdp_updates()),
                    };
                }
                if !self.seen_feedback_keys.insert(fb.idempotency_key.clone()) {
                    self.unresolved_keys.insert(idem_key.clone());
                    self.unresolved_actions.insert(idem_key, step.id.clone());
                    return CrossModalCycleTrace {
                        validation_level,
                        input_modalities: input_mod_vec,
                        output_modality,
                        feedback_modalities: feedback_mods,
                        observed_subjects: subject_vec,
                        derived_relations: relations,
                        selected_target: target_id.into(),
                        planned_actions,
                        executed_commands: executed,
                        corrective_replan_count: replans,
                        learned_failure_penalties: self.failure_penalties.clone(),
                        goal_achieved: false,
                        aborted_reason: Some("duplicate_feedback_rejected".into()),
                        reflex_vetoed_actions,
                        reflex_habit_action,
                        reasoning_confidence,
                        reasoning_stdp_updates: Some(self.reasoning_net.stdp_updates()),
                    };
                }
                let ok = fb.executed && fb.error_magnitude.is_finite() && fb.error_magnitude <= tol;
                let _ = self.world.observe_transition_checked(
                    &format!(
                        "cm_law:{}:{}:{target_id}",
                        output_modality.as_str(),
                        step.id
                    ),
                    &step.id,
                    target_id,
                    "achieved",
                    true,
                    ok,
                );
                // Record feedback event into HCIR graph so every modality shares outcome lineage.
                self.graph = self.graph.with_node_added(FastNode {
                    id: format!("fb:{}:{}", step.id, replans),
                    node_type: "cross_modal_feedback".into(),
                    lifecycle: "ACTIVE".into(),
                    properties: HashMap::from([
                        ("action".into(), step.id.clone()),
                        ("out_modality".into(), output_modality.as_str().into()),
                        ("fb_modality".into(), fb.feedback_modality.as_str().into()),
                        ("ok".into(), ok.to_string()),
                        ("error".into(), fb.error_magnitude.to_string()),
                        ("detail".into(), fb.detail.clone()),
                    ]),
                    created_at: (replans + 1) as f64,
                });
                // Update System-1 SNN reflex arc, neuromodulator & STDP ReasoningNetwork strictly
                // from verified feedback (never invoked on lost acks, mismatched IDs, or duplicates).
                let now_sec = self.last_clock_ms.unwrap_or(0) as f64 / 1000.0;
                let stdp_ts = now_sec.max(0.01) + (replans as f64) * 0.05;
                self.reflex_arc.observe_outcome(
                    state_sig.as_bytes(),
                    &step.id,
                    target_id,
                    ok,
                    !ok,
                    false,
                );
                let _ = self.reasoning_net.evaluate_with_reward(
                    chain_prob,
                    chain_len,
                    chain_recency,
                    chain_diversity,
                    true,
                    if ok { 1.0 } else { -1.0 },
                    stdp_ts,
                );
                if ok {
                    self.neuromodulator.signal_reward(0.4, now_sec);
                    cur_facts.extend(fb.achieved_facts);
                } else {
                    self.neuromodulator.signal_reward(-0.5, now_sec);
                    self.neuromodulator.signal_stress(0.7, now_sec);
                    *self.failure_penalties.entry(step.id.clone()).or_insert(0) += 1;
                    needs_replan = true;
                    break;
                }
            }

            if goal_facts.is_subset(&cur_facts) {
                return CrossModalCycleTrace {
                    validation_level,
                    input_modalities: input_mod_vec,
                    output_modality,
                    feedback_modalities: feedback_mods,
                    observed_subjects: subject_vec,
                    derived_relations: relations,
                    selected_target: target_id.into(),
                    planned_actions,
                    executed_commands: executed,
                    corrective_replan_count: replans,
                    learned_failure_penalties: self.failure_penalties.clone(),
                    goal_achieved: true,
                    aborted_reason: None,
                    reflex_vetoed_actions,
                    reflex_habit_action,
                    reasoning_confidence,
                    reasoning_stdp_updates: Some(self.reasoning_net.stdp_updates()),
                };
            }
            if !needs_replan || replans >= max_replans {
                return CrossModalCycleTrace {
                    validation_level,
                    input_modalities: input_mod_vec,
                    output_modality,
                    feedback_modalities: feedback_mods,
                    observed_subjects: subject_vec,
                    derived_relations: relations,
                    selected_target: target_id.into(),
                    planned_actions,
                    executed_commands: executed,
                    corrective_replan_count: replans,
                    learned_failure_penalties: self.failure_penalties.clone(),
                    goal_achieved: false,
                    aborted_reason: Some("replan_budget_exhausted".into()),
                    reflex_vetoed_actions,
                    reflex_habit_action,
                    reasoning_confidence,
                    reasoning_stdp_updates: Some(self.reasoning_net.stdp_updates()),
                };
            }
            replans += 1;
        }
    }
}

// ── Spatial 3D embodied specialization (backward-compatible HandEye API) ───

/// Observed 3D workspace object from vision/depth/sensor fusion.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorkspaceObservation {
    pub obs_id: String,
    pub object_id: String,
    pub position: [f64; 3],
    pub confidence: f64,
    pub timestamp_ms: u64,
}

/// Spatial or cross-modal relation derived from estimated state.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SpatialRelation {
    pub subject: String,
    pub predicate: String,
    pub object: String,
}

/// Authorized motor command issued after planning + safety gate.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HandEyeCommand {
    pub idempotency_key: String,
    pub action: String,
    pub target_object: String,
    pub destination: [f64; 3],
    pub authorization_token: String,
}

/// Outcome returned by a hardware or simulated [`HandEyeTransport`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HandEyeFeedback {
    pub idempotency_key: String,
    pub executed: bool,
    pub position_error: f64,
    pub achieved_facts: BTreeSet<String>,
    pub lost_ack: bool,
    pub detail: String,
}

/// Pluggable authorization boundary — physical/simulated actions fail closed without approval.
pub trait ActionAuthorizationGate {
    fn authorize(&self, cmd: &HandEyeCommand) -> Result<(), String>;
}

/// Pluggable actuator transport (simulated in CI; physical hardware rig required for production).
pub trait HandEyeTransport {
    fn dispatch(&mut self, cmd: &HandEyeCommand) -> Result<HandEyeFeedback, String>;
    fn is_simulated(&self) -> bool;
}

/// Hardware-independent emergency stop latch.
#[derive(Clone, Debug, Default)]
pub struct EmergencyStop {
    latched: bool,
    reason: Option<String>,
}

impl EmergencyStop {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn trigger(&mut self, reason: impl Into<String>) {
        self.latched = true;
        self.reason = Some(reason.into());
    }

    pub fn is_latched(&self) -> bool {
        self.latched
    }

    pub fn reason(&self) -> Option<&str> {
        self.reason.as_deref()
    }

    pub fn reset(&mut self) {
        self.latched = false;
        self.reason = None;
    }
}

/// Step-by-step audit trace of one spatial hand-eye coordination cycle.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HandEyeCycleTrace {
    pub validation_level: String,
    pub localized_objects: BTreeMap<String, [f64; 3]>,
    pub spatial_relations: Vec<SpatialRelation>,
    pub selected_target: String,
    pub planned_actions: Vec<String>,
    pub executed_commands: Vec<String>,
    pub corrective_replan_count: usize,
    pub learned_failure_penalties: BTreeMap<String, u64>,
    pub goal_achieved: bool,
    pub aborted_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reflex_vetoed_actions: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reflex_habit_action: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_confidence: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_stdp_updates: Option<u64>,
}

/// Embodied 3D spatial wrapper delegating directly to [`CrossModalLoopCoordinator`].
#[derive(Clone, Debug, Default)]
pub struct HandEyeCoordinator {
    pub inner: CrossModalLoopCoordinator,
    pub estop: EmergencyStop,
}

impl HandEyeCoordinator {
    pub fn new() -> Self {
        Self::default()
    }

    /// Run all 9 loop stages for Vision -> Actuator (feedback: Vision/Actuator).
    #[allow(clippy::too_many_arguments)]
    pub fn execute_cycle(
        &mut self,
        observations: &[WorkspaceObservation],
        goal_facts: &BTreeSet<String>,
        operators: &[StripsOperator],
        initial_facts: &BTreeSet<String>,
        target_object: &str,
        destination: [f64; 3],
        auth_token: &str,
        auth_gate: &dyn ActionAuthorizationGate,
        transport: &mut dyn HandEyeTransport,
        max_replans: usize,
    ) -> HandEyeCycleTrace {
        self.inner.estop = self.estop.clone();
        let mut localized: BTreeMap<String, [f64; 3]> = BTreeMap::new();
        let inputs: Vec<SensoryInputEvent> = observations
            .iter()
            .filter(|o| {
                o.confidence.is_finite()
                    && o.confidence > 0.0
                    && o.position.iter().all(|p| p.is_finite())
            })
            .map(|o| {
                localized.insert(o.object_id.clone(), o.position);
                SensoryInputEvent {
                    event_id: o.obs_id.clone(),
                    modality: ModalityKind::Vision,
                    subject_id: o.object_id.clone(),
                    features: BTreeMap::from([
                        ("x".into(), o.position[0]),
                        ("y".into(), o.position[1]),
                        ("z".into(), o.position[2]),
                    ]),
                    symbols: BTreeSet::new(),
                    confidence: o.confidence,
                    timestamp_ms: o.timestamp_ms,
                }
            })
            .collect();
        let params = BTreeMap::from([
            ("dst_x".into(), destination[0]),
            ("dst_y".into(), destination[1]),
            ("dst_z".into(), destination[2]),
        ]);

        struct GateBridge<'a>(&'a dyn ActionAuthorizationGate, [f64; 3]);
        impl<'a> CrossModalAuthorizationGate for GateBridge<'a> {
            fn authorize(&self, cmd: &OutputCommand) -> Result<(), String> {
                self.0.authorize(&HandEyeCommand {
                    idempotency_key: cmd.idempotency_key.clone(),
                    action: cmd.action.clone(),
                    target_object: cmd.target_id.clone(),
                    destination: self.1,
                    authorization_token: cmd.authorization_token.clone(),
                })
            }
        }
        struct TransportBridge<'a>(&'a mut dyn HandEyeTransport, [f64; 3]);
        impl<'a> CrossModalTransport for TransportBridge<'a> {
            fn is_simulated(&self) -> bool {
                self.0.is_simulated()
            }
            fn dispatch(&mut self, cmd: &OutputCommand) -> Result<OutputFeedback, String> {
                let fb = self.0.dispatch(&HandEyeCommand {
                    idempotency_key: cmd.idempotency_key.clone(),
                    action: cmd.action.clone(),
                    target_object: cmd.target_id.clone(),
                    destination: self.1,
                    authorization_token: cmd.authorization_token.clone(),
                })?;
                Ok(OutputFeedback {
                    idempotency_key: fb.idempotency_key,
                    feedback_modality: ModalityKind::Vision,
                    executed: fb.executed,
                    error_magnitude: fb.position_error,
                    achieved_facts: fb.achieved_facts,
                    lost_ack: fb.lost_ack,
                    detail: fb.detail,
                })
            }
        }

        let gate_b = GateBridge(auth_gate, destination);
        let mut tr_b = TransportBridge(transport, destination);
        let trace = self.inner.execute_cross_modal_cycle(
            &inputs,
            ModalityKind::Actuator,
            goal_facts,
            operators,
            initial_facts,
            target_object,
            &params,
            0.05,
            auth_token,
            &gate_b,
            &mut tr_b,
            max_replans,
        );
        self.estop = self.inner.estop.clone();
        HandEyeCycleTrace {
            validation_level: trace.validation_level,
            localized_objects: localized,
            spatial_relations: trace.derived_relations,
            selected_target: trace.selected_target,
            planned_actions: trace.planned_actions,
            executed_commands: trace.executed_commands,
            corrective_replan_count: trace.corrective_replan_count,
            learned_failure_penalties: trace.learned_failure_penalties,
            goal_achieved: trace.goal_achieved,
            aborted_reason: trace.aborted_reason,
            reflex_vetoed_actions: trace.reflex_vetoed_actions,
            reflex_habit_action: trace.reflex_habit_action,
            reasoning_confidence: trace.reasoning_confidence,
            reasoning_stdp_updates: trace.reasoning_stdp_updates,
        }
    }
}
