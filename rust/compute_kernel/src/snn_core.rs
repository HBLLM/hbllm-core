//! Pure-Rust SNN substrate matching `hbllm/hcir/snn/` (`neurons`, `lif`, `plasticity`,
//! `neuromodulation`, `reflex`, `network`, `perception/gate`, `perception/audio_signals`,
//! `perception/visual_signals`, `reasoning/reasoning_network`).
//!
//! Zero PyO3, zero `numpy`, zero external dependencies, deterministic explicit timestamps.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Universal output type for spiking neuron steps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpikeEvent {
    pub fired: bool,
    pub strength: f64,
    pub timestamp: f64,
}

/// Configuration for a time-dependent Leaky Integrate-and-Fire neuron.
#[derive(Clone, Debug, PartialEq)]
pub struct LifConfig {
    pub threshold: f64,
    pub decay_half_life: f64,
    pub reset_potential: f64,
    pub refractory_period: f64,
    pub is_inhibitory: bool,
    pub target_firing_rate: f64,
    pub adaptation_rate: f64,
}

impl Default for LifConfig {
    fn default() -> Self {
        Self {
            threshold: 1.0,
            decay_half_life: 1.0,
            reset_potential: 0.0,
            refractory_period: 0.0,
            is_inhibitory: false,
            target_firing_rate: 0.0,
            adaptation_rate: 0.01,
        }
    }
}

impl LifConfig {
    pub fn validate(&self) -> Result<(), &'static str> {
        if !self.threshold.is_finite() || self.threshold <= 0.0 {
            return Err("LIFConfig.threshold must be finite > 0");
        }
        if !self.decay_half_life.is_finite() || self.decay_half_life < 0.0 {
            return Err("LIFConfig.decay_half_life must be finite >= 0");
        }
        if !self.reset_potential.is_finite() {
            return Err("LIFConfig.reset_potential must be finite");
        }
        if !self.refractory_period.is_finite() || self.refractory_period < 0.0 {
            return Err("LIFConfig.refractory_period must be finite >= 0");
        }
        if !self.adaptation_rate.is_finite() || self.adaptation_rate < 0.0 {
            return Err("LIFConfig.adaptation_rate must be finite >= 0");
        }
        if !self.target_firing_rate.is_finite() || !(0.0..=1.0).contains(&self.target_firing_rate) {
            return Err("LIFConfig.target_firing_rate must be in [0, 1]");
        }
        Ok(())
    }
}

/// Time-dependent LIF neuron with monotonic clock handling, pure projection,
/// refractory cooldown, hyperpolarization floor, and homeostatic plasticity.
#[derive(Clone, Debug)]
pub struct LifNeuron {
    pub config: LifConfig,
    pub neuron_id: String,
    pub v: f64,
    pub last_update_time: Option<f64>,
    pub refractory_time_remaining: f64,
    firing_history: VecDeque<bool>,
    homeostatic_window: usize,
    effective_threshold: f64,
}

impl LifNeuron {
    pub fn new(config: LifConfig, neuron_id: impl Into<String>) -> Result<Self, &'static str> {
        config.validate()?;
        let v = config.reset_potential;
        let eff = config.threshold;
        Ok(Self {
            config,
            neuron_id: neuron_id.into(),
            v,
            last_update_time: None,
            refractory_time_remaining: 0.0,
            firing_history: VecDeque::new(),
            homeostatic_window: 50,
            effective_threshold: eff,
        })
    }

    pub fn effective_threshold(&self) -> f64 {
        self.effective_threshold
    }

    /// Purely project decayed membrane potential at `timestamp` without mutating state.
    pub fn project_potential(&self, timestamp: f64) -> Result<f64, &'static str> {
        if !timestamp.is_finite() {
            return Err("timestamp must be finite");
        }
        let Some(last_t) = self.last_update_time else {
            return Ok(self.v);
        };
        if timestamp <= last_t {
            return Ok(self.v);
        }
        let dt = timestamp - last_t;
        let decay = if self.config.decay_half_life <= 0.0 {
            0.0
        } else {
            2.0_f64.powf(-dt / self.config.decay_half_life)
        };
        let rest = self.config.reset_potential;
        Ok(rest + (self.v - rest) * decay)
    }

    pub fn step(&mut self, current: f64, timestamp: f64) -> Result<SpikeEvent, &'static str> {
        if !current.is_finite() || !timestamp.is_finite() {
            return Err("LIFNeuron.step requires finite current and timestamp");
        }
        let dt = match self.last_update_time {
            None => {
                self.last_update_time = Some(timestamp);
                0.0
            }
            Some(last_t) if timestamp < last_t => {
                return Ok(SpikeEvent {
                    fired: false,
                    strength: 0.0,
                    timestamp: last_t,
                });
            }
            Some(last_t) => {
                self.last_update_time = Some(timestamp);
                timestamp - last_t
            }
        };

        if self.refractory_time_remaining > 0.0 {
            self.refractory_time_remaining = (self.refractory_time_remaining - dt).max(0.0);
        }
        if dt > 0.0 {
            let decay = if self.config.decay_half_life <= 0.0 {
                0.0
            } else {
                2.0_f64.powf(-dt / self.config.decay_half_life)
            };
            let rest = self.config.reset_potential;
            self.v = rest + (self.v - rest) * decay;
        }
        if self.refractory_time_remaining <= 0.0 {
            self.v += current;
            let v_floor = self.config.reset_potential - self.effective_threshold.abs() * 2.0;
            if self.v < v_floor {
                self.v = v_floor;
            }
        }

        let mut fired = false;
        let mut strength = 0.0;
        if self.v >= self.effective_threshold {
            fired = true;
            strength = self.v / self.effective_threshold;
            self.v = self.config.reset_potential;
            self.refractory_time_remaining = self.config.refractory_period;
        }

        if self.config.target_firing_rate > 0.0 {
            self.firing_history.push_back(fired);
            while self.firing_history.len() > self.homeostatic_window {
                self.firing_history.pop_front();
            }
            if self.firing_history.len() >= self.homeostatic_window {
                let actual = self.firing_history.iter().filter(|&&f| f).count() as f64
                    / self.firing_history.len() as f64;
                let err = actual - self.config.target_firing_rate;
                self.effective_threshold = (self.effective_threshold
                    + err * self.config.adaptation_rate)
                    .clamp(self.config.threshold * 0.5, self.config.threshold * 2.0);
            }
        }

        Ok(SpikeEvent {
            fired,
            strength,
            timestamp,
        })
    }

    pub fn reset_state(&mut self) {
        self.v = self.config.reset_potential;
        self.last_update_time = None;
        self.refractory_time_remaining = 0.0;
        self.firing_history.clear();
        self.effective_threshold = self.config.threshold;
    }
}

/// Generic accumulator primitive wrapping a [`LifNeuron`].
#[derive(Clone, Debug)]
pub struct SpikingAccumulator {
    pub neuron: LifNeuron,
}

impl SpikingAccumulator {
    pub fn new(config: LifConfig, neuron_id: impl Into<String>) -> Result<Self, &'static str> {
        Ok(Self {
            neuron: LifNeuron::new(config, neuron_id)?,
        })
    }

    pub fn stimulate(&mut self, value: f64, timestamp: f64) -> Result<SpikeEvent, &'static str> {
        self.neuron.step(value, timestamp)
    }

    pub fn get_potential(&self, timestamp: f64) -> Result<f64, &'static str> {
        self.neuron.project_potential(timestamp)
    }

    pub fn reset(&mut self) {
        self.neuron.reset_state();
    }
}

/// Configuration and biological presets for the 2-variable Izhikevich neuron model.
#[derive(Clone, Debug, PartialEq)]
pub struct IzhikevichConfig {
    pub a: f64,
    pub b: f64,
    pub c: f64,
    pub d: f64,
    pub v_peak: f64,
    pub is_inhibitory: bool,
    pub target_firing_rate: f64,
    pub adaptation_rate: f64,
    pub dt_substeps: usize,
}

impl IzhikevichConfig {
    pub fn regular_spiking() -> Self {
        Self {
            a: 0.02,
            b: 0.2,
            c: -65.0,
            d: 8.0,
            v_peak: 30.0,
            is_inhibitory: false,
            target_firing_rate: 0.0,
            adaptation_rate: 0.01,
            dt_substeps: 4,
        }
    }
    pub fn fast_spiking() -> Self {
        Self {
            a: 0.1,
            b: 0.2,
            c: -65.0,
            d: 2.0,
            v_peak: 30.0,
            is_inhibitory: true,
            target_firing_rate: 0.0,
            adaptation_rate: 0.01,
            dt_substeps: 4,
        }
    }
    pub fn intrinsically_bursting() -> Self {
        Self {
            a: 0.02,
            b: 0.2,
            c: -55.0,
            d: 4.0,
            v_peak: 30.0,
            is_inhibitory: false,
            target_firing_rate: 0.0,
            adaptation_rate: 0.01,
            dt_substeps: 4,
        }
    }
    pub fn chattering() -> Self {
        Self {
            a: 0.02,
            b: 0.2,
            c: -50.0,
            d: 2.0,
            v_peak: 30.0,
            is_inhibitory: false,
            target_firing_rate: 0.0,
            adaptation_rate: 0.01,
            dt_substeps: 4,
        }
    }
    pub fn low_threshold_spiking() -> Self {
        Self {
            a: 0.02,
            b: 0.25,
            c: -65.0,
            d: 2.0,
            v_peak: 30.0,
            is_inhibitory: false,
            target_firing_rate: 0.0,
            adaptation_rate: 0.01,
            dt_substeps: 4,
        }
    }
    pub fn resonator() -> Self {
        Self {
            a: 0.1,
            b: 0.26,
            c: -60.0,
            d: -1.0,
            v_peak: 30.0,
            is_inhibitory: false,
            target_firing_rate: 0.0,
            adaptation_rate: 0.01,
            dt_substeps: 4,
        }
    }
    pub fn thalamo_cortical() -> Self {
        Self {
            a: 0.02,
            b: 0.25,
            c: -65.0,
            d: 0.05,
            v_peak: 30.0,
            is_inhibitory: false,
            target_firing_rate: 0.0,
            adaptation_rate: 0.01,
            dt_substeps: 4,
        }
    }
}

/// 2-variable Izhikevich spiking neuron model matching `hbllm/hcir/snn/neurons.py`.
#[derive(Clone, Debug)]
pub struct IzhikevichNeuron {
    pub config: IzhikevichConfig,
    pub neuron_id: String,
    pub v: f64,
    pub u: f64,
    pub last_update_time: Option<f64>,
    firing_history: VecDeque<bool>,
    homeostatic_window: usize,
    effective_v_peak: f64,
}

impl IzhikevichNeuron {
    pub fn new(config: IzhikevichConfig, neuron_id: impl Into<String>) -> Self {
        let v = config.c;
        let u = config.b * config.c;
        let peak = config.v_peak;
        Self {
            config,
            neuron_id: neuron_id.into(),
            v,
            u,
            last_update_time: None,
            firing_history: VecDeque::new(),
            homeostatic_window: 50,
            effective_v_peak: peak,
        }
    }

    pub fn step(&mut self, current: f64, timestamp: f64) -> SpikeEvent {
        if !current.is_finite() || !timestamp.is_finite() {
            return SpikeEvent {
                fired: false,
                strength: 0.0,
                timestamp: self.last_update_time.unwrap_or(0.0),
            };
        }
        let last_t = match self.last_update_time {
            Some(t) => t,
            None => {
                self.last_update_time = Some(timestamp);
                timestamp
            }
        };
        let dt = (timestamp - last_t).max(0.0);
        self.last_update_time = Some(timestamp);
        if dt <= 0.0 {
            return SpikeEvent {
                fired: false,
                strength: 0.0,
                timestamp,
            };
        }
        let dt_ms = dt * 1000.0;
        let n_sub = self.config.dt_substeps.max(1);
        let sub_dt = dt_ms / (n_sub as f64);
        let mut fired = false;
        let mut strength = 0.0_f64;

        let v_min = self.config.c - 100.0;
        let v_max = self.config.v_peak + 50.0;
        for _ in 0..n_sub {
            if self.v >= self.effective_v_peak {
                fired = true;
                strength = strength.max(self.v / self.effective_v_peak);
                self.v = self.config.c;
                self.u += self.config.d;
            }
            let dv = 0.04 * self.v * self.v + 5.0 * self.v + 140.0 - self.u + current;
            let du = self.config.a * (self.config.b * self.v - self.u);
            let nv = self.v + dv * sub_dt;
            let nu = self.u + du * sub_dt;
            if !nv.is_finite() || !nu.is_finite() {
                self.v = self.config.c;
                self.u = self.config.b * self.config.c;
                break;
            }
            self.v = nv.clamp(v_min, v_max);
            self.u = nu;
        }
        if self.v >= self.effective_v_peak {
            fired = true;
            strength = strength.max(self.v / self.effective_v_peak);
            self.v = self.config.c;
            self.u += self.config.d;
        }
        if self.config.target_firing_rate > 0.0 {
            self.firing_history.push_back(fired);
            while self.firing_history.len() > self.homeostatic_window {
                self.firing_history.pop_front();
            }
            if self.firing_history.len() >= self.homeostatic_window {
                let actual = self.firing_history.iter().filter(|&&f| f).count() as f64
                    / self.firing_history.len() as f64;
                let err = actual - self.config.target_firing_rate;
                self.effective_v_peak = (self.effective_v_peak + err * self.config.adaptation_rate)
                    .clamp(self.config.v_peak * 0.5, self.config.v_peak * 2.0);
            }
        }
        SpikeEvent {
            fired,
            strength,
            timestamp,
        }
    }

    pub fn reset_state(&mut self) {
        self.v = self.config.c;
        self.u = self.config.b * self.config.c;
        self.last_update_time = None;
        self.firing_history.clear();
        self.effective_v_peak = self.config.v_peak;
    }
}

/// Learnable synaptic weight tracking spike timing for STDP updates.
#[derive(Clone, Debug, PartialEq)]
pub struct SynapticConnection {
    pub source: String,
    pub target: String,
    pub weight: f64,
    pub base_weight: f64,
    pub last_pre_time: f64,
    pub last_post_time: f64,
    pub update_count: u64,
    pub last_reinforced_step: u64,
}

impl SynapticConnection {
    pub fn new(source: impl Into<String>, target: impl Into<String>, weight: f64) -> Self {
        Self {
            source: source.into(),
            target: target.into(),
            weight,
            base_weight: weight,
            last_pre_time: 0.0,
            last_post_time: 0.0,
            update_count: 0,
            last_reinforced_step: 0,
        }
    }
}

/// Reward-modulated Spike-Timing Dependent Plasticity rule (`ADLI-021` bounds-checked).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StdpRule {
    pub learning_rate: f64,
    pub time_constant: f64,
    pub w_min: f64,
    pub w_max: f64,
    pub pre_threshold: f64,
}

impl Default for StdpRule {
    fn default() -> Self {
        Self {
            learning_rate: 0.01,
            time_constant: 0.5,
            w_min: 0.0,
            w_max: 2.0,
            pre_threshold: 0.1,
        }
    }
}

impl StdpRule {
    pub fn update(
        &self,
        conn: &mut SynapticConnection,
        pre_active: bool,
        post_fired: bool,
        timestamp: f64,
        global_step: u64,
        reward_signal: f64,
    ) -> f64 {
        if !timestamp.is_finite() || !reward_signal.is_finite() {
            return 0.0;
        }
        let reward = reward_signal.clamp(-1.0, 2.0);
        if pre_active {
            conn.last_pre_time = timestamp;
        }
        if post_fired {
            conn.last_post_time = timestamp;
        }
        if !(pre_active || post_fired) {
            return 0.0;
        }
        if conn.last_pre_time == 0.0 || conn.last_post_time == 0.0 {
            return 0.0;
        }
        let dt = conn.last_post_time - conn.last_pre_time;
        if dt.abs() > self.time_constant * 5.0 {
            return 0.0;
        }
        let mut delta = if dt > 0.0 {
            self.learning_rate * (-dt.abs() / self.time_constant).exp()
        } else if dt < 0.0 {
            -self.learning_rate * (-dt.abs() / self.time_constant).exp()
        } else {
            self.learning_rate * 0.5
        };
        delta *= reward;
        let old = conn.weight;
        conn.weight = (conn.weight + delta).clamp(self.w_min, self.w_max);
        let actual = conn.weight - old;
        if actual != 0.0 {
            conn.update_count += 1;
            conn.last_reinforced_step = global_step;
        }
        actual
    }
}

/// Six-modulator global brain-state vector (neutral baseline `0.5`).
#[derive(Clone, Debug, PartialEq)]
pub struct NeuromodulatorState {
    pub dopamine: f64,
    pub serotonin: f64,
    pub norepinephrine: f64,
    pub acetylcholine: f64,
    pub gaba: f64,
    pub glutamate: f64,
    pub last_update: f64,
}

impl NeuromodulatorState {
    pub fn neutral(now_sec: f64) -> Self {
        Self {
            dopamine: 0.5,
            serotonin: 0.5,
            norepinephrine: 0.5,
            acetylcholine: 0.5,
            gaba: 0.5,
            glutamate: 0.5,
            last_update: now_sec,
        }
    }
}

/// Serializable-free snapshot of [`NeuromodulationEngine`] state for durable persistence.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NeuromodulatorSnapshot {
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

/// Serializable-free snapshot of [`SpikingReflexArc`] learned Go/No-Go memory.
#[derive(Clone, Debug, PartialEq)]
pub struct ReflexArcSnapshot {
    pub habit_threshold: usize,
    pub max_entries: usize,
    pub clock: f64,
    pub nogo: Vec<(Vec<u8>, String, f64)>,
    pub go: Vec<(Vec<u8>, String, String, usize, f64)>,
}

/// Deterministic neuromodulation manager (caller passes explicit `now_sec` timestamps).
#[derive(Clone, Debug)]
pub struct NeuromodulationEngine {
    pub state: NeuromodulatorState,
    pub decay_half_life: f64,
    pub dopamine_sens: f64,
    pub serotonin_sens: f64,
    pub ne_sens: f64,
    pub ach_sens: f64,
    pub gaba_sens: f64,
    pub glutamate_sens: f64,
    pub signal_count: u64,
}

impl NeuromodulationEngine {
    pub fn new(decay_half_life: f64, now_sec: f64) -> Self {
        Self {
            state: NeuromodulatorState::neutral(now_sec),
            decay_half_life: decay_half_life.max(1.0),
            dopamine_sens: 0.3,
            serotonin_sens: 0.25,
            ne_sens: 0.2,
            ach_sens: 0.25,
            gaba_sens: 0.2,
            glutamate_sens: 0.2,
            signal_count: 0,
        }
    }

    fn apply_decay(&mut self, now_sec: f64) {
        let dt = now_sec - self.state.last_update;
        if dt < 0.1 {
            return;
        }
        self.state.last_update = now_sec;
        let factor = 2.0_f64.powf(-dt / self.decay_half_life);
        let decay = |v: f64| 0.5 + (v - 0.5) * factor;
        self.state.dopamine = decay(self.state.dopamine);
        self.state.serotonin = decay(self.state.serotonin);
        self.state.norepinephrine = decay(self.state.norepinephrine);
        self.state.acetylcholine = decay(self.state.acetylcholine);
        self.state.gaba = decay(self.state.gaba);
        self.state.glutamate = decay(self.state.glutamate);
    }

    pub fn signal_reward(&mut self, reward: f64, now_sec: f64) {
        self.apply_decay(now_sec);
        let r = reward.clamp(-1.0, 1.0);
        self.state.dopamine = (self.state.dopamine + r * self.dopamine_sens).clamp(0.0, 1.0);
        self.signal_count += 1;
    }

    pub fn signal_stress(&mut self, stress_level: f64, now_sec: f64) {
        self.apply_decay(now_sec);
        let target = 1.0 - stress_level.clamp(0.0, 1.0);
        let delta = (target - self.state.serotonin) * self.serotonin_sens;
        self.state.serotonin = (self.state.serotonin + delta).clamp(0.0, 1.0);
        self.signal_count += 1;
    }

    pub fn signal_novelty(&mut self, novelty: f64, now_sec: f64) {
        self.apply_decay(now_sec);
        let delta = (novelty - 0.5) * self.ne_sens * 2.0;
        self.state.norepinephrine = (self.state.norepinephrine + delta).clamp(0.0, 1.0);
        self.signal_count += 1;
    }

    pub fn signal_attention_focus(&mut self, focus: f64, now_sec: f64) {
        self.apply_decay(now_sec);
        let delta = (focus - 0.5) * self.ach_sens * 2.0;
        self.state.acetylcholine = (self.state.acetylcholine + delta).clamp(0.0, 1.0);
        self.signal_count += 1;
    }

    pub fn signal_inhibition(&mut self, inhibition: f64, now_sec: f64) {
        self.apply_decay(now_sec);
        let delta = (inhibition - 0.5) * self.gaba_sens * 2.0;
        self.state.gaba = (self.state.gaba + delta).clamp(0.0, 1.0);
        self.signal_count += 1;
    }

    pub fn signal_excitation(&mut self, excitation: f64, now_sec: f64) {
        self.apply_decay(now_sec);
        let delta = (excitation - 0.5) * self.glutamate_sens * 2.0;
        self.state.glutamate = (self.state.glutamate + delta).clamp(0.0, 1.0);
        self.signal_count += 1;
    }

    pub fn get_learning_rate_factor(&mut self, now_sec: f64) -> f64 {
        self.apply_decay(now_sec);
        0.5 + 1.5 * self.state.dopamine
    }
    pub fn get_threshold_factor(&mut self, now_sec: f64) -> f64 {
        self.apply_decay(now_sec);
        1.2 - 0.4 * self.state.serotonin
    }
    pub fn get_attention_factor(&mut self, now_sec: f64) -> f64 {
        self.apply_decay(now_sec);
        0.7 + 0.8 * self.state.norepinephrine
    }
    pub fn get_excitatory_gain(&mut self, now_sec: f64) -> f64 {
        self.apply_decay(now_sec);
        (self.state.glutamate * 1.5) * (self.state.acetylcholine * 1.5)
    }
    pub fn get_inhibition_factor(&mut self, now_sec: f64) -> f64 {
        self.apply_decay(now_sec);
        0.5 + self.state.gaba
    }
    pub fn get_encoding_priority(&mut self, now_sec: f64) -> f64 {
        self.apply_decay(now_sec);
        0.3 + 0.7 * self.state.acetylcholine
    }
    pub fn get_retrieval_bias(&mut self, now_sec: f64) -> f64 {
        self.apply_decay(now_sec);
        0.5 + self.state.serotonin
    }
    pub fn get_planning_depth(&mut self, now_sec: f64) -> f64 {
        self.apply_decay(now_sec);
        0.5 + self.state.serotonin
    }
    pub fn get_exploration_rate(&mut self, now_sec: f64) -> f64 {
        self.apply_decay(now_sec);
        0.3 + 0.7 * self.state.dopamine
    }
    pub fn get_reasoning_persistence(&mut self, now_sec: f64) -> f64 {
        self.apply_decay(now_sec);
        0.3 + self.state.norepinephrine * 0.6 + self.state.serotonin * 0.6
    }
    pub fn get_consolidation_aggressiveness(&mut self, now_sec: f64) -> f64 {
        self.apply_decay(now_sec);
        0.5 + 1.5 * self.state.gaba
    }

    pub fn enter_sleep_mode(&mut self, now_sec: f64) {
        self.state.acetylcholine = 0.1;
        self.state.gaba = 0.9;
        self.state.serotonin = 0.8;
        self.state.norepinephrine = 0.1;
        self.state.last_update = now_sec;
    }

    pub fn exit_sleep_mode(&mut self, now_sec: f64) {
        self.state = NeuromodulatorState::neutral(now_sec);
    }

    pub fn export_snapshot(&self) -> NeuromodulatorSnapshot {
        NeuromodulatorSnapshot {
            dopamine: self.state.dopamine,
            serotonin: self.state.serotonin,
            norepinephrine: self.state.norepinephrine,
            acetylcholine: self.state.acetylcholine,
            gaba: self.state.gaba,
            glutamate: self.state.glutamate,
            last_update: self.state.last_update,
            decay_half_life: self.decay_half_life,
            signal_count: self.signal_count,
        }
    }

    pub fn from_snapshot(snap: NeuromodulatorSnapshot) -> Self {
        let clamp01_or_half = |v: f64| {
            if v.is_finite() {
                v.clamp(0.0, 1.0)
            } else {
                0.5
            }
        };
        let half_life = if snap.decay_half_life.is_finite() {
            snap.decay_half_life.max(1.0)
        } else {
            30.0
        };
        let last_update = if snap.last_update.is_finite() {
            snap.last_update
        } else {
            0.0
        };
        let mut engine = Self::new(half_life, last_update);
        engine.state = NeuromodulatorState {
            dopamine: clamp01_or_half(snap.dopamine),
            serotonin: clamp01_or_half(snap.serotonin),
            norepinephrine: clamp01_or_half(snap.norepinephrine),
            acetylcholine: clamp01_or_half(snap.acetylcholine),
            gaba: clamp01_or_half(snap.gaba),
            glutamate: clamp01_or_half(snap.glutamate),
            last_update,
        };
        engine.signal_count = snap.signal_count;
        engine
    }
}

/// Output of a single System-1 basal ganglia reflex evaluation.
#[derive(Clone, Debug, PartialEq)]
pub struct ReflexDecision {
    pub vetoed_actions: BTreeSet<String>,
    pub habit_action: Option<String>,
    pub habit_confidence: f64,
    pub firing_potentials: BTreeMap<String, f64>,
}

#[derive(Clone, Debug)]
struct GoSynapse {
    action_id: String,
    streak: usize,
    weight: f64,
}

/// Basal-ganglia Go/No-Go spiking reflex layer backed by [`LifNeuron`].
#[derive(Clone, Debug)]
pub struct SpikingReflexArc {
    habit_threshold: usize,
    max_entries: usize,
    nogo_neurons: BTreeMap<(Vec<u8>, String), (f64, LifNeuron)>,
    go_synapses: BTreeMap<(Vec<u8>, String), GoSynapse>,
    go_neurons: BTreeMap<(Vec<u8>, String), LifNeuron>,
    clock: f64,
}

impl SpikingReflexArc {
    pub fn new(habit_threshold: usize, max_entries: usize) -> Self {
        Self {
            habit_threshold: habit_threshold.max(2),
            max_entries: max_entries.max(16),
            nogo_neurons: BTreeMap::new(),
            go_synapses: BTreeMap::new(),
            go_neurons: BTreeMap::new(),
            clock: 0.0,
        }
    }

    pub fn observe_outcome(
        &mut self,
        state_sig: &[u8],
        action_id: &str,
        goal_sig: &str,
        is_success: bool,
        is_failure: bool,
        is_surprising: bool,
    ) {
        let nogo_key = (state_sig.to_vec(), action_id.to_string());
        let go_key = (state_sig.to_vec(), goal_sig.to_string());
        if is_failure {
            if self.nogo_neurons.len() >= self.max_entries
                && !self.nogo_neurons.contains_key(&nogo_key)
            {
                if let Some(first) = self.nogo_neurons.keys().next().cloned() {
                    self.nogo_neurons.remove(&first);
                }
            }
            let entry = self.nogo_neurons.entry(nogo_key).or_insert_with(|| {
                (
                    0.0,
                    LifNeuron::new(
                        LifConfig {
                            threshold: 0.85,
                            decay_half_life: 5.0,
                            ..LifConfig::default()
                        },
                        format!("nogo_{action_id}"),
                    )
                    .unwrap(),
                )
            });
            entry.0 = (entry.0 + 1.05).clamp(1.05, 2.0);
            self.go_synapses.remove(&go_key);
            self.go_neurons.remove(&go_key);
            return;
        }
        if is_surprising {
            if let Some(syn) = self.go_synapses.get_mut(&go_key) {
                syn.streak = 0;
                syn.weight = (syn.weight * 0.25).max(0.0);
            }
            return;
        }
        if is_success {
            self.nogo_neurons.remove(&nogo_key);
            if self.go_synapses.len() >= self.max_entries && !self.go_synapses.contains_key(&go_key)
            {
                if let Some(first) = self.go_synapses.keys().next().cloned() {
                    self.go_synapses.remove(&first);
                    self.go_neurons.remove(&first);
                }
            }
            let syn = self.go_synapses.entry(go_key).or_insert_with(|| GoSynapse {
                action_id: action_id.to_string(),
                streak: 0,
                weight: 0.0,
            });
            if syn.action_id != action_id {
                syn.action_id = action_id.to_string();
                syn.streak = 1;
                syn.weight = 0.25;
            } else {
                syn.streak += 1;
                syn.weight = if syn.streak >= self.habit_threshold {
                    (0.35 + 0.22 * syn.streak as f64).clamp(0.95, 1.5)
                } else {
                    (0.25 * syn.streak as f64).min(0.75)
                };
            }
        }
    }

    pub fn evaluate(
        &mut self,
        state_sig: &[u8],
        available_actions: &[&str],
        goal_sig: &str,
        caution_factor: f64,
    ) -> ReflexDecision {
        self.clock += 0.05;
        let ts = self.clock;
        let mut vetoed = BTreeSet::new();
        let mut potentials = BTreeMap::new();

        for &act in available_actions {
            let key = (state_sig.to_vec(), act.to_string());
            if let Some((w, neuron)) = self.nogo_neurons.get_mut(&key) {
                neuron.reset_state();
                let drive = *w * caution_factor.max(0.8);
                if let Ok(spk) = neuron.step(drive, ts) {
                    potentials.insert(
                        format!("nogo:{act}"),
                        if spk.fired { spk.strength } else { neuron.v },
                    );
                    if spk.fired {
                        vetoed.insert(act.to_string());
                    }
                }
            }
        }

        let mut habit_action = None;
        let mut habit_confidence = 0.0;
        let go_key = (state_sig.to_vec(), goal_sig.to_string());
        if let Some(syn) = self.go_synapses.get(&go_key) {
            if syn.streak >= self.habit_threshold
                && available_actions.contains(&syn.action_id.as_str())
                && !vetoed.contains(&syn.action_id)
            {
                let neuron = self.go_neurons.entry(go_key.clone()).or_insert_with(|| {
                    LifNeuron::new(
                        LifConfig {
                            threshold: 0.85,
                            decay_half_life: 2.0,
                            ..LifConfig::default()
                        },
                        "go_habit",
                    )
                    .unwrap()
                });
                neuron.reset_state();
                let drive = syn.weight / caution_factor.max(0.75);
                if let Ok(spk) = neuron.step(drive, ts) {
                    potentials.insert(
                        "go_habit".to_string(),
                        if spk.fired { spk.strength } else { neuron.v },
                    );
                    if spk.fired {
                        habit_action = Some(syn.action_id.clone());
                        habit_confidence = (0.72 + 0.06 * syn.streak.min(4) as f64).min(0.96);
                    }
                }
            }
        }

        ReflexDecision {
            vetoed_actions: vetoed,
            habit_action,
            habit_confidence,
            firing_potentials: potentials,
        }
    }

    pub fn reset(&mut self, retain_knowledge: bool) {
        if !retain_knowledge {
            self.nogo_neurons.clear();
            self.go_synapses.clear();
            self.go_neurons.clear();
        } else {
            for (_, n) in self.nogo_neurons.values_mut() {
                n.reset_state();
            }
            for n in self.go_neurons.values_mut() {
                n.reset_state();
            }
        }
    }

    pub fn export_snapshot(&self) -> ReflexArcSnapshot {
        let nogo = self
            .nogo_neurons
            .iter()
            .map(|((sig, act), (w, _))| (sig.clone(), act.clone(), *w))
            .collect();
        let go = self
            .go_synapses
            .iter()
            .map(|((sig, goal), syn)| {
                (
                    sig.clone(),
                    goal.clone(),
                    syn.action_id.clone(),
                    syn.streak,
                    syn.weight,
                )
            })
            .collect();
        ReflexArcSnapshot {
            habit_threshold: self.habit_threshold,
            max_entries: self.max_entries,
            clock: self.clock,
            nogo,
            go,
        }
    }

    pub fn from_snapshot(snap: ReflexArcSnapshot) -> Self {
        let mut arc = Self::new(snap.habit_threshold, snap.max_entries);
        arc.clock = if snap.clock.is_finite() && snap.clock >= 0.0 {
            snap.clock
        } else {
            0.0
        };
        for (sig, act, w) in snap.nogo.into_iter().take(arc.max_entries) {
            if !w.is_finite() {
                continue;
            }
            let neuron = LifNeuron::new(
                LifConfig {
                    threshold: 0.85,
                    decay_half_life: 5.0,
                    ..LifConfig::default()
                },
                format!("nogo_{act}"),
            )
            .unwrap();
            arc.nogo_neurons
                .insert((sig, act), (w.clamp(0.0, 2.0), neuron));
        }
        for (sig, goal, action_id, streak, weight) in snap.go.into_iter().take(arc.max_entries) {
            if !weight.is_finite() {
                continue;
            }
            arc.go_synapses.insert(
                (sig, goal),
                GoSynapse {
                    action_id,
                    streak,
                    weight: weight.clamp(0.0, 1.5),
                },
            );
        }
        arc
    }
}

/// Layer of homogeneous [`LifNeuron`]s inside a [`SpikingNetwork`].
#[derive(Clone, Debug)]
pub struct NeuronLayer {
    pub name: String,
    pub config: LifConfig,
    pub neurons: Vec<LifNeuron>,
    last_spikes: Vec<SpikeEvent>,
}

impl NeuronLayer {
    pub fn new(
        name: impl Into<String>,
        neuron_count: usize,
        config: LifConfig,
    ) -> Result<Self, &'static str> {
        let name = name.into();
        let mut neurons = Vec::with_capacity(neuron_count);
        for i in 0..neuron_count {
            neurons.push(LifNeuron::new(config.clone(), format!("{name}_{i}"))?);
        }
        Ok(Self {
            name,
            config,
            neurons,
            last_spikes: Vec::new(),
        })
    }

    pub fn neuron_count(&self) -> usize {
        self.neurons.len()
    }

    pub fn step(&mut self, currents: &[f64], timestamp: f64) -> Result<Vec<SpikeEvent>, String> {
        if currents.len() != self.neurons.len() {
            return Err(format!(
                "layer '{}' expects {} currents, got {}",
                self.name,
                self.neurons.len(),
                currents.len()
            ));
        }
        let mut spikes = Vec::with_capacity(self.neurons.len());
        for (n, &c) in self.neurons.iter_mut().zip(currents.iter()) {
            let s = n.step(c, timestamp).map_err(str::to_string)?;
            spikes.push(s);
        }
        self.last_spikes = spikes.clone();
        Ok(spikes)
    }

    pub fn get_spike_vector(&self) -> Vec<bool> {
        self.last_spikes.iter().map(|s| s.fired).collect()
    }

    pub fn get_strength_vector(&self) -> Vec<f64> {
        self.last_spikes
            .iter()
            .map(|s| if s.fired { s.strength } else { 0.0 })
            .collect()
    }

    pub fn get_potential_vector(&self) -> Vec<f64> {
        self.neurons.iter().map(|n| n.v).collect()
    }

    pub fn fired_count(&self) -> usize {
        self.last_spikes.iter().filter(|s| s.fired).count()
    }

    pub fn reset(&mut self) {
        self.last_spikes.clear();
        for n in &mut self.neurons {
            n.reset_state();
        }
    }
}

/// Weighted inter-layer projection with optional online R-STDP plasticity.
#[derive(Clone, Debug)]
pub struct LayerProjection {
    pub source_name: String,
    pub target_name: String,
    pub source_size: usize,
    pub target_size: usize,
    pub conns: Vec<Vec<SynapticConnection>>,
    pub stdp_rule: Option<StdpRule>,
    pub total_updates: u64,
}

impl LayerProjection {
    pub fn new(
        source_name: impl Into<String>,
        target_name: impl Into<String>,
        source_size: usize,
        target_size: usize,
        initial_weights: Option<Vec<Vec<f64>>>,
        stdp_rule: Option<StdpRule>,
    ) -> Result<Self, &'static str> {
        let src = source_name.into();
        let tgt = target_name.into();
        let default_w = if source_size > 0 {
            1.0 / (source_size as f64)
        } else {
            0.0
        };
        let mut conns = Vec::with_capacity(source_size);
        for i in 0..source_size {
            if let Some(ref mat) = initial_weights {
                if mat.len() != source_size || mat[i].len() != target_size {
                    return Err("initial_weights shape mismatch");
                }
            }
            let mut row = Vec::with_capacity(target_size);
            for j in 0..target_size {
                let w = initial_weights
                    .as_ref()
                    .map(|m| m[i][j])
                    .unwrap_or(default_w);
                row.push(SynapticConnection::new(
                    format!("{src}_{i}"),
                    format!("{tgt}_{j}"),
                    w,
                ));
            }
            conns.push(row);
        }
        Ok(Self {
            source_name: src,
            target_name: tgt,
            source_size,
            target_size,
            conns,
            stdp_rule,
            total_updates: 0,
        })
    }

    pub fn get_weight_matrix(&self) -> Vec<Vec<f64>> {
        self.conns
            .iter()
            .map(|r| r.iter().map(|c| c.weight).collect())
            .collect()
    }

    pub fn project(&self, source_spikes: &[SpikeEvent]) -> Vec<f64> {
        let mut currents = vec![0.0_f64; self.target_size];
        for (i, spk) in source_spikes.iter().enumerate().take(self.source_size) {
            if spk.fired {
                for (j, cur) in currents.iter_mut().enumerate().take(self.target_size) {
                    *cur += spk.strength * self.conns[i][j].weight;
                }
            }
        }
        currents
    }

    pub fn apply_stdp(
        &mut self,
        source_spikes: &[SpikeEvent],
        target_spikes: &[SpikeEvent],
        timestamp: f64,
        global_step: u64,
        reward_signal: f64,
    ) -> u64 {
        let Some(rule) = self.stdp_rule else {
            return 0;
        };
        let mut updates = 0u64;
        for (i, src_s) in source_spikes.iter().enumerate().take(self.source_size) {
            for (j, tgt_s) in target_spikes.iter().enumerate().take(self.target_size) {
                let d = rule.update(
                    &mut self.conns[i][j],
                    src_s.fired,
                    tgt_s.fired,
                    timestamp,
                    global_step,
                    reward_signal,
                );
                if d != 0.0 {
                    updates += 1;
                }
            }
        }
        self.total_updates += updates;
        updates
    }
}

/// Multi-layer spiking neural network with topological propagation.
#[derive(Clone, Debug)]
pub struct SpikingNetwork {
    pub name: String,
    layers: BTreeMap<String, NeuronLayer>,
    layer_order: Vec<String>,
    projections: Vec<LayerProjection>,
    pub step_count: u64,
}

impl SpikingNetwork {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            layers: BTreeMap::new(),
            layer_order: Vec::new(),
            projections: Vec::new(),
            step_count: 0,
        }
    }

    pub fn add_layer(&mut self, layer: NeuronLayer) -> Result<(), String> {
        if self.layers.contains_key(&layer.name) {
            return Err(format!("layer '{}' already exists", layer.name));
        }
        self.layer_order.push(layer.name.clone());
        self.layers.insert(layer.name.clone(), layer);
        Ok(())
    }

    pub fn connect(
        &mut self,
        source: &str,
        target: &str,
        initial_weights: Option<Vec<Vec<f64>>>,
        stdp_rule: Option<StdpRule>,
    ) -> Result<(), String> {
        let src_sz = self
            .layers
            .get(source)
            .ok_or_else(|| format!("source layer '{source}' not found"))?
            .neuron_count();
        let tgt_sz = self
            .layers
            .get(target)
            .ok_or_else(|| format!("target layer '{target}' not found"))?
            .neuron_count();
        let proj = LayerProjection::new(source, target, src_sz, tgt_sz, initial_weights, stdp_rule)
            .map_err(str::to_string)?;
        self.projections.push(proj);
        self.recompute_order();
        Ok(())
    }

    fn recompute_order(&mut self) {
        let mut in_deg: BTreeMap<String, usize> =
            self.layers.keys().map(|k| (k.clone(), 0)).collect();
        let mut adj: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for p in &self.projections {
            adj.entry(p.source_name.clone())
                .or_default()
                .push(p.target_name.clone());
            *in_deg.get_mut(&p.target_name).unwrap() += 1;
        }
        let mut q: VecDeque<String> = in_deg
            .iter()
            .filter_map(|(k, &d)| if d == 0 { Some(k.clone()) } else { None })
            .collect();
        let mut order = Vec::with_capacity(self.layers.len());
        while let Some(u) = q.pop_front() {
            order.push(u.clone());
            if let Some(nbrs) = adj.get(&u) {
                for v in nbrs {
                    let d = in_deg.get_mut(v).unwrap();
                    *d -= 1;
                    if *d == 0 {
                        q.push_back(v.clone());
                    }
                }
            }
        }
        if order.len() == self.layers.len() {
            self.layer_order = order;
        }
    }

    pub fn layer_names(&self) -> &[String] {
        &self.layer_order
    }

    pub fn get_layer(&self, name: &str) -> Option<&NeuronLayer> {
        self.layers.get(name)
    }

    pub fn step(
        &mut self,
        external_inputs: &BTreeMap<String, Vec<f64>>,
        timestamp: f64,
        learn: bool,
        reward_signal: f64,
    ) -> Result<BTreeMap<String, Vec<SpikeEvent>>, String> {
        let mut results: BTreeMap<String, Vec<SpikeEvent>> = BTreeMap::new();
        let order = self.layer_order.clone();
        for name in &order {
            let n_count = self.layers[name].neuron_count();
            let mut currents = external_inputs
                .get(name)
                .cloned()
                .unwrap_or_else(|| vec![0.0; n_count]);
            if currents.len() != n_count {
                return Err(format!("layer '{name}' expects {n_count} currents"));
            }
            for p in &self.projections {
                if p.target_name == *name {
                    if let Some(src_spikes) = results.get(&p.source_name) {
                        let proj_c = p.project(src_spikes);
                        for (c, pc) in currents.iter_mut().zip(proj_c.iter()) {
                            *c += *pc;
                        }
                    }
                }
            }
            let spikes = self
                .layers
                .get_mut(name)
                .unwrap()
                .step(&currents, timestamp)?;
            results.insert(name.clone(), spikes);
        }
        if learn {
            let step_no = self.step_count + 1;
            for p in &mut self.projections {
                if let (Some(src), Some(tgt)) =
                    (results.get(&p.source_name), results.get(&p.target_name))
                {
                    p.apply_stdp(src, tgt, timestamp, step_no, reward_signal);
                }
            }
        }
        self.step_count += 1;
        Ok(results)
    }

    pub fn reset(&mut self) {
        for layer in self.layers.values_mut() {
            layer.reset();
        }
    }

    pub fn total_stdp_updates(&self) -> u64 {
        self.projections.iter().map(|p| p.total_updates).sum()
    }

    pub fn export_weights(&self) -> Vec<Vec<Vec<f64>>> {
        self.projections
            .iter()
            .map(LayerProjection::get_weight_matrix)
            .collect()
    }

    pub fn restore_weights(&mut self, weights: &[Vec<Vec<f64>>]) {
        for (proj, mat) in self.projections.iter_mut().zip(weights.iter()) {
            let (w_min, w_max) = proj
                .stdp_rule
                .map(|r| (r.w_min, r.w_max))
                .unwrap_or((0.0, 2.0));
            for (i, row) in mat.iter().enumerate().take(proj.source_size) {
                for (j, &w) in row.iter().enumerate().take(proj.target_size) {
                    if w.is_finite() {
                        proj.conns[i][j].weight = w.clamp(w_min, w_max);
                    }
                }
            }
        }
    }
}

/// Processing budget levels emitted by [`PerceptionGateDecision`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PerceptionProcessingLevel {
    None,
    Low,
    Standard,
    High,
    Urgent,
}

/// Primary salience trigger for [`PerceptionGateDecision`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PerceptionEventType {
    SceneChange,
    NovelAppearance,
    EntityChange,
    MotionEvent,
    StabilityShift,
    SpeechOnset,
    AcousticEvent,
    AmbientChange,
    TransientBurst,
    Heartbeat,
}

/// Typed salience decision emitted by SNN perception gating.
#[derive(Clone, Debug, PartialEq)]
pub struct PerceptionGateDecision {
    pub should_process: bool,
    pub processing_level: PerceptionProcessingLevel,
    pub urgency: f64,
    pub event_type: PerceptionEventType,
    pub channels_fired: BTreeMap<String, f64>,
    pub novelty: f64,
    pub temporal_significance: f64,
    pub frame_index: usize,
}

impl PerceptionGateDecision {
    pub fn no_action(frame_index: usize) -> Self {
        Self {
            should_process: false,
            processing_level: PerceptionProcessingLevel::None,
            urgency: 0.0,
            event_type: PerceptionEventType::SceneChange,
            channels_fired: BTreeMap::new(),
            novelty: 0.0,
            temporal_significance: 0.0,
            frame_index,
        }
    }

    pub fn heartbeat(frame_index: usize) -> Self {
        Self {
            should_process: true,
            processing_level: PerceptionProcessingLevel::Low,
            urgency: 0.1,
            event_type: PerceptionEventType::Heartbeat,
            channels_fired: BTreeMap::new(),
            novelty: 0.0,
            temporal_significance: 0.0,
            frame_index,
        }
    }

    pub fn from_spikes(fired: &[(&str, SpikeEvent)], frame_index: usize) -> Self {
        if fired.is_empty() {
            return Self::no_action(frame_index);
        }
        let mut channels = BTreeMap::new();
        for &(ch, spk) in fired {
            channels.insert(ch.to_string(), spk.strength);
        }
        let event_type = if channels.contains_key("scene") {
            PerceptionEventType::SceneChange
        } else if channels.contains_key("novelty") {
            PerceptionEventType::NovelAppearance
        } else if channels.contains_key("entity") {
            PerceptionEventType::EntityChange
        } else if channels.contains_key("motion") {
            PerceptionEventType::MotionEvent
        } else {
            PerceptionEventType::StabilityShift
        };
        let urgency = channels.values().copied().fold(0.0_f64, f64::max);
        let n = channels.len();
        let has_nov = channels.contains_key("novelty");
        let level = if n >= 3 || (has_nov && urgency > 0.8) {
            PerceptionProcessingLevel::Urgent
        } else if channels.contains_key("scene") || (has_nov && urgency > 0.5) {
            PerceptionProcessingLevel::High
        } else if has_nov || channels.contains_key("entity") {
            PerceptionProcessingLevel::Standard
        } else {
            PerceptionProcessingLevel::Low
        };
        let novelty = channels.get("novelty").copied().unwrap_or(0.0);
        let sig = channels.values().sum::<f64>() / (n as f64);
        Self {
            should_process: true,
            processing_level: level,
            urgency,
            event_type,
            channels_fired: channels,
            novelty,
            temporal_significance: sig,
            frame_index,
        }
    }
}

/// Cheap normalized audio gating signals (`hbllm/hcir/snn/perception/audio_signals.py`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AudioSignals {
    pub energy: f32,
    pub spectral_centroid: f32,
    pub spectral_flux: f32,
    pub zero_crossing_rate: f32,
    pub speech_likelihood: f32,
}

pub fn extract_audio_signals(
    audio: &[f32],
    sample_rate: usize,
    prev_spectrum: Option<&[f32]>,
) -> (AudioSignals, Vec<f32>) {
    if audio.is_empty() || sample_rate == 0 {
        return (AudioSignals::default(), Vec::new());
    }
    let rms =
        (audio.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / audio.len() as f64).sqrt();
    let energy_db = 20.0 * rms.max(1e-10).log10();
    let energy = ((energy_db + 60.0) / 60.0).clamp(0.0, 1.0) as f32;

    // Bounded DFT for lightweight gating (caps at 256 samples for O(N^2) deterministic speed).
    let n = audio.len().min(256);
    let mut windowed = Vec::with_capacity(n);
    for (i, &s) in audio.iter().take(n).enumerate() {
        let w = if n > 1 {
            0.5 * (1.0 - (2.0 * std::f64::consts::PI * (i as f64) / ((n - 1) as f64)).cos())
        } else {
            1.0
        };
        windowed.push((s as f64) * w);
    }
    let bins = n / 2 + 1;
    let mut spectrum = Vec::with_capacity(bins);
    let mut total_mag = 0.0_f64;
    let mut weighted_freq = 0.0_f64;
    let mut speech_mag = 0.0_f64;
    let nyquist = (sample_rate as f64) / 2.0;

    for k in 0..bins {
        let mut re = 0.0_f64;
        let mut im = 0.0_f64;
        let angle_base = -2.0 * std::f64::consts::PI * (k as f64) / (n as f64);
        for (idx, &x) in windowed.iter().enumerate() {
            let a = angle_base * (idx as f64);
            re += x * a.cos();
            im += x * a.sin();
        }
        let mag = (re * re + im * im).sqrt();
        let freq = (k as f64) * (sample_rate as f64) / (n as f64);
        total_mag += mag;
        weighted_freq += freq * mag;
        if (300.0..=3400.0).contains(&freq) {
            speech_mag += mag;
        }
        spectrum.push(mag as f32);
    }

    let spectral_centroid = if total_mag > 0.0 && nyquist > 0.0 {
        ((weighted_freq / total_mag) / nyquist).clamp(0.0, 1.0) as f32
    } else {
        0.0
    };
    let spectral_flux = match prev_spectrum {
        Some(prev) if prev.len() == spectrum.len() => {
            let flux: f64 = spectrum
                .iter()
                .zip(prev.iter())
                .map(|(&a, &b)| ((a - b) as f64).powi(2))
                .sum();
            let energy_sum: f64 = spectrum.iter().map(|&a| (a as f64).powi(2)).sum::<f64>() + 1e-10;
            (flux / energy_sum).clamp(0.0, 1.0) as f32
        }
        _ => 0.0,
    };
    let zcr = if audio.len() > 1 {
        let crossings = audio
            .windows(2)
            .filter(|w| w[0].partial_cmp(&0.0) != w[1].partial_cmp(&0.0))
            .count();
        crossings as f32 / (audio.len() - 1) as f32
    } else {
        0.0
    };
    let speech_likelihood = if total_mag > 0.0 {
        (speech_mag / total_mag).clamp(0.0, 1.0) as f32
    } else {
        0.0
    };

    (
        AudioSignals {
            energy,
            spectral_centroid,
            spectral_flux,
            zero_crossing_rate: zcr,
            speech_likelihood,
        },
        spectrum,
    )
}

/// Cheap normalized frame features (`hbllm/hcir/snn/perception/visual_signals.py`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VisualSignals {
    pub motion: f32,
    pub intensity: f32,
    pub edge: f32,
    pub color: f32,
    pub texture: f32,
}

/// Stateful extractor of pixel-level visual gating signals (zero `numpy`/OpenCV).
#[derive(Clone, Debug)]
pub struct VisualSignalExtractor {
    downsample: usize,
    prev_gray: Option<(usize, usize, Vec<f32>)>,
    prev_edges: f32,
    prev_variance: f32,
    prev_hist: Option<Vec<f32>>,
}

impl VisualSignalExtractor {
    pub fn new(downsample: usize) -> Self {
        Self {
            downsample: downsample.max(1),
            prev_gray: None,
            prev_edges: 0.0,
            prev_variance: 0.0,
            prev_hist: None,
        }
    }

    pub fn extract_gray(&mut self, width: usize, height: usize, gray_u8: &[u8]) -> VisualSignals {
        if width == 0 || height == 0 || gray_u8.len() != width * height {
            return VisualSignals::default();
        }
        let step = self.downsample;
        let dw = width.div_ceil(step);
        let dh = height.div_ceil(step);
        let mut gray = Vec::with_capacity(dw * dh);
        let mut r = 0;
        while r < height {
            let mut c = 0;
            while c < width {
                gray.push(gray_u8[r * width + c] as f32);
                c += step;
            }
            r += step;
        }
        let mut sig = VisualSignals::default();
        let edges = edge_density(dw, dh, &gray);
        let mean_curr = gray.iter().sum::<f32>() / (gray.len() as f32);
        let var_curr = gray
            .iter()
            .map(|&v| (v - mean_curr) * (v - mean_curr))
            .sum::<f32>()
            / (gray.len() as f32)
            / (255.0 * 255.0);

        if let Some((pw, ph, ref prev)) = self.prev_gray {
            if pw == dw && ph == dh {
                let mad = gray
                    .iter()
                    .zip(prev.iter())
                    .map(|(&a, &b)| (a - b).abs())
                    .sum::<f32>()
                    / (gray.len() as f32)
                    / 255.0;
                sig.motion = (mad * 5.0).min(1.0);
                let mean_prev = prev.iter().sum::<f32>() / (prev.len() as f32);
                sig.intensity = (((mean_curr - mean_prev).abs() / 255.0) * 10.0).min(1.0);
                sig.edge = ((edges - self.prev_edges).abs() * 20.0).min(1.0);
                sig.texture = ((var_curr - self.prev_variance).abs() * 50.0).min(1.0);
            }
        }
        self.prev_edges = edges;
        self.prev_variance = var_curr;
        self.prev_gray = Some((dw, dh, gray));
        sig
    }

    pub fn reset(&mut self) {
        self.prev_gray = None;
        self.prev_edges = 0.0;
        self.prev_variance = 0.0;
        self.prev_hist = None;
    }
}

fn edge_density(w: usize, h: usize, gray: &[f32]) -> f32 {
    if w < 2 || h < 2 {
        return 0.0;
    }
    let mut gx_sum = 0.0_f32;
    let mut gx_n = 0usize;
    for r in 0..h {
        for c in 0..(w - 1) {
            gx_sum += (gray[r * w + c + 1] - gray[r * w + c]).abs();
            gx_n += 1;
        }
    }
    let mut gy_sum = 0.0_f32;
    let mut gy_n = 0usize;
    for r in 0..(h - 1) {
        for c in 0..w {
            gy_sum += (gray[(r + 1) * w + c] - gray[r * w + c]).abs();
            gy_n += 1;
        }
    }
    ((gx_sum / gx_n as f32) + (gy_sum / gy_n as f32)) / (2.0 * 255.0)
}

/// 3-layer SNN for evaluating causal reasoning chain quality (`reasoning_network.py`).
#[derive(Clone, Debug)]
pub struct ReasoningNetwork {
    network: SpikingNetwork,
    settle_steps: usize,
}

impl ReasoningNetwork {
    pub fn new(settle_steps: usize, stdp_rule: Option<StdpRule>) -> Self {
        let mut net = SpikingNetwork::new("reasoning");
        net.add_layer(
            NeuronLayer::new(
                "evidence",
                4,
                LifConfig {
                    threshold: 0.3,
                    decay_half_life: 0.3,
                    reset_potential: 0.0,
                    refractory_period: 0.01,
                    ..LifConfig::default()
                },
            )
            .unwrap(),
        )
        .unwrap();
        net.add_layer(
            NeuronLayer::new(
                "evaluation",
                6,
                LifConfig {
                    threshold: 0.4,
                    decay_half_life: 0.5,
                    reset_potential: 0.0,
                    refractory_period: 0.02,
                    ..LifConfig::default()
                },
            )
            .unwrap(),
        )
        .unwrap();
        net.add_layer(
            NeuronLayer::new(
                "confidence",
                2,
                LifConfig {
                    threshold: 0.35,
                    decay_half_life: 0.4,
                    reset_potential: 0.0,
                    refractory_period: 0.01,
                    ..LifConfig::default()
                },
            )
            .unwrap(),
        )
        .unwrap();

        let e2ev = vec![
            vec![0.6, 0.5, 0.4, 0.3, 0.1, 0.1],
            vec![0.5, 0.4, 0.1, 0.1, 0.2, 0.1],
            vec![0.2, 0.1, 0.6, 0.5, 0.1, 0.2],
            vec![0.1, 0.2, 0.1, 0.2, 0.5, 0.6],
        ];
        net.connect("evidence", "evaluation", Some(e2ev), stdp_rule)
            .unwrap();
        let ev2c = vec![
            vec![0.6, 0.1],
            vec![0.5, 0.1],
            vec![0.4, 0.1],
            vec![0.3, 0.2],
            vec![0.3, 0.2],
            vec![0.2, 0.3],
        ];
        net.connect("evaluation", "confidence", Some(ev2c), stdp_rule)
            .unwrap();
        Self {
            network: net,
            settle_steps: settle_steps.max(1),
        }
    }

    /// Evaluate chain features (`chain_probability`, `chain_length`, `recency`, `diversity`).
    /// Read-side defaults to `learn = false`.
    pub fn evaluate(
        &mut self,
        chain_probability: f64,
        chain_length: f64,
        recency: f64,
        diversity: f64,
        learn: bool,
        base_timestamp: f64,
    ) -> f64 {
        self.evaluate_with_reward(
            chain_probability,
            chain_length,
            recency,
            diversity,
            learn,
            1.0,
            base_timestamp,
        )
    }

    /// Evaluate chain features with an explicit reward-modulation signal for STDP plasticity.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_with_reward(
        &mut self,
        chain_probability: f64,
        chain_length: f64,
        recency: f64,
        diversity: f64,
        learn: bool,
        reward_signal: f64,
        base_timestamp: f64,
    ) -> f64 {
        self.network.reset();
        let mut inputs = BTreeMap::new();
        inputs.insert(
            "evidence".to_string(),
            vec![chain_probability, chain_length, recency, diversity],
        );
        let mut high = 0.0_f64;
        let mut low = 0.0_f64;
        for s in 0..self.settle_steps {
            if let Ok(res) = self.network.step(
                &inputs,
                base_timestamp + (s as f64) * 0.001,
                learn,
                reward_signal,
            ) {
                if let Some(conf) = res.get("confidence") {
                    if conf[0].fired {
                        high += conf[0].strength;
                    }
                    if conf[1].fired {
                        low += conf[1].strength;
                    }
                }
            }
        }
        if high == 0.0 && low == 0.0 {
            if let Some(layer) = self.network.get_layer("confidence") {
                let pot = layer.get_potential_vector();
                let thr = layer.config.threshold.max(0.01);
                high = (pot[0] / thr).min(1.0);
                low = (pot[1] / thr).min(1.0);
            }
        }
        let total = high + low;
        if total > 0.0 {
            high / total
        } else {
            0.5
        }
    }

    pub fn stdp_updates(&self) -> u64 {
        self.network.total_stdp_updates()
    }

    pub fn export_weights(&self) -> Vec<Vec<Vec<f64>>> {
        self.network.export_weights()
    }

    pub fn restore_weights(&mut self, weights: &[Vec<Vec<f64>>]) {
        self.network.restore_weights(weights);
    }

    pub fn network(&self) -> &SpikingNetwork {
        &self.network
    }

    pub fn reset(&mut self) {
        self.network.reset();
    }
}

/// 4-channel SNN ensemble for audio perception gating (`audio_ensemble.py`).
#[derive(Clone, Debug)]
pub struct AudioPerceptionEnsemble {
    neurons: BTreeMap<String, LifNeuron>,
    weights: BTreeMap<String, [f64; 5]>,
    sample_count: usize,
    current_time: f64,
}

impl Default for AudioPerceptionEnsemble {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioPerceptionEnsemble {
    pub fn new() -> Self {
        let cfgs = [
            ("speech", 0.5, 1.0, 0.3),
            ("event", 0.6, 0.4, 0.2),
            ("change", 0.7, 3.0, 1.0),
            ("transient", 0.5, 0.2, 0.1),
        ];
        let mut neurons = BTreeMap::new();
        for (name, threshold, half_life, refractory) in cfgs {
            neurons.insert(
                name.to_string(),
                LifNeuron::new(
                    LifConfig {
                        threshold,
                        decay_half_life: half_life,
                        reset_potential: 0.0,
                        refractory_period: refractory,
                        ..LifConfig::default()
                    },
                    format!("aud_{name}"),
                )
                .unwrap(),
            );
        }
        let weights = BTreeMap::from([
            ("speech".to_string(), [0.2, 0.1, 0.1, 0.2, 0.8]),
            ("event".to_string(), [0.5, 0.3, 0.6, 0.2, 0.1]),
            ("change".to_string(), [0.2, 0.6, 0.7, 0.1, 0.0]),
            ("transient".to_string(), [0.8, 0.2, 0.8, 0.3, 0.0]),
        ]);
        Self {
            neurons,
            weights,
            sample_count: 0,
            current_time: 0.0,
        }
    }

    pub fn step(
        &mut self,
        signals: &AudioSignals,
        dt_s: f64,
        sample_index: Option<usize>,
    ) -> PerceptionGateDecision {
        self.sample_count += 1;
        self.current_time += dt_s.max(0.0);
        let idx = sample_index.unwrap_or(self.sample_count);
        let sig = [
            signals.energy as f64,
            signals.spectral_centroid as f64,
            signals.spectral_flux as f64,
            signals.zero_crossing_rate as f64,
            signals.speech_likelihood as f64,
        ];
        let mut channels = BTreeMap::new();
        for (name, neuron) in &mut self.neurons {
            let w = self.weights.get(name).copied().unwrap_or([0.2; 5]);
            let cur = w
                .iter()
                .zip(sig.iter())
                .map(|(a, b)| a * b)
                .sum::<f64>()
                .max(0.0);
            if let Ok(spk) = neuron.step(cur, self.current_time) {
                if spk.fired {
                    channels.insert(name.clone(), spk.strength);
                }
            }
        }
        if channels.is_empty() {
            return PerceptionGateDecision::no_action(idx);
        }
        let event_type = if channels.contains_key("speech") {
            PerceptionEventType::SpeechOnset
        } else if channels.contains_key("event") {
            PerceptionEventType::AcousticEvent
        } else if channels.contains_key("transient") {
            PerceptionEventType::TransientBurst
        } else {
            PerceptionEventType::AmbientChange
        };
        let urgency = channels.values().copied().fold(0.0_f64, f64::max);
        let n = channels.len();
        let level = if n >= 3 || (channels.contains_key("event") && urgency > 0.8) {
            PerceptionProcessingLevel::Urgent
        } else if channels.contains_key("speech")
            || (channels.contains_key("event") && urgency > 0.5)
        {
            PerceptionProcessingLevel::High
        } else if channels.contains_key("transient") || channels.contains_key("change") {
            PerceptionProcessingLevel::Standard
        } else {
            PerceptionProcessingLevel::Low
        };
        let novelty = channels.get("change").copied().unwrap_or(0.0);
        let sig_avg = channels.values().sum::<f64>() / (n as f64);
        PerceptionGateDecision {
            should_process: true,
            processing_level: level,
            urgency,
            event_type,
            channels_fired: channels,
            novelty,
            temporal_significance: sig_avg,
            frame_index: idx,
        }
    }

    pub fn reset(&mut self) {
        for n in self.neurons.values_mut() {
            n.reset_state();
        }
        self.sample_count = 0;
        self.current_time = 0.0;
    }
}

/// 5-channel SNN ensemble for visual perception gating (`visual_ensemble.py`).
#[derive(Clone, Debug)]
pub struct VisualPerceptionEnsemble {
    neurons: BTreeMap<String, LifNeuron>,
    weights: BTreeMap<String, [f64; 5]>,
    frame_count: usize,
}

impl Default for VisualPerceptionEnsemble {
    fn default() -> Self {
        Self::new()
    }
}

impl VisualPerceptionEnsemble {
    pub fn new() -> Self {
        let cfgs = [
            ("scene", 0.8, 5.0, 2.0),
            ("entity", 0.6, 2.0, 1.0),
            ("motion", 0.4, 0.5, 0.3),
            ("novelty", 0.7, 3.0, 1.5),
            ("stability", 0.9, 10.0, 5.0),
        ];
        let mut neurons = BTreeMap::new();
        for (name, threshold, half_life, refractory) in cfgs {
            neurons.insert(
                name.to_string(),
                LifNeuron::new(
                    LifConfig {
                        threshold,
                        decay_half_life: half_life,
                        reset_potential: 0.0,
                        refractory_period: refractory,
                        ..LifConfig::default()
                    },
                    format!("vis_{name}"),
                )
                .unwrap(),
            );
        }
        let weights = BTreeMap::from([
            ("scene".to_string(), [0.3, 0.4, 0.2, 0.3, 0.1]),
            ("entity".to_string(), [0.2, 0.1, 0.4, 0.2, 0.3]),
            ("motion".to_string(), [0.8, 0.1, 0.1, 0.0, 0.0]),
            ("novelty".to_string(), [0.1, 0.2, 0.2, 0.3, 0.3]),
            ("stability".to_string(), [-0.5, -0.2, -0.1, -0.1, -0.1]),
        ]);
        Self {
            neurons,
            weights,
            frame_count: 0,
        }
    }

    pub fn step(
        &mut self,
        signals: &VisualSignals,
        frame_index: Option<usize>,
    ) -> PerceptionGateDecision {
        self.frame_count += 1;
        let idx = frame_index.unwrap_or(self.frame_count);
        let ts = (self.frame_count as f64) * 0.033;
        let sig = [
            signals.motion as f64,
            signals.intensity as f64,
            signals.edge as f64,
            signals.color as f64,
            signals.texture as f64,
        ];
        let mut fired: Vec<(&str, SpikeEvent)> = Vec::new();
        let names: Vec<String> = self.neurons.keys().cloned().collect();
        for name in &names {
            let w = self.weights[name];
            let cur = w.iter().zip(sig.iter()).map(|(a, b)| a * b).sum::<f64>();
            if let Ok(spk) = self.neurons.get_mut(name).unwrap().step(cur, ts) {
                if spk.fired {
                    fired.push((name.as_str(), spk));
                }
            }
        }
        PerceptionGateDecision::from_spikes(&fired, idx)
    }

    pub fn state(&self) -> BTreeMap<String, f64> {
        self.neurons.iter().map(|(k, n)| (k.clone(), n.v)).collect()
    }

    pub fn reset(&mut self) {
        for n in self.neurons.values_mut() {
            n.reset_state();
        }
        self.frame_count = 0;
    }
}
