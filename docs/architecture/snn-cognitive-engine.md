---
title: "SNN Cognitive Engine — Neuromorphic Substrate & Spiking Perception"
description: "Architecture of HBLLM's Spiking Neural Network subsystem (hbllm.hcir.snn): LIF/Izhikevich neurons, R-STDP plasticity, neuromodulation, spiking causal chain reasoning, and SNN perception gating."
---

# SNN Cognitive Engine (`hbllm.hcir.snn`)

> **Core Thesis:** Continuous temporal integration, salience gating, and online reward modulation require sub-millisecond spiking dynamics — not autoregressive LLM forward passes.

The core **SNN Cognitive Engine** lives directly inside **`hbllm.hcir.snn`** (backed by Rust SIMD ALUs in `hbllm_compute`). It powers:
1. **`ReasoningNetwork`** inside `SNNReasoningOperator` (causal chain confidence scoring with neuromodulated R-STDP),
2. **`NeuromodulationEngine`** inside `build_cognitive_system()` (modulating R-STDP learning/gain, `EpistemicCuriosityController`, `ExecutiveRuntime` offline consolidation, and closed-loop `AutonomousEpistemicEngine`/`UniversalSymbolicPlanner` caution & exploration),
3. **Spiking Perception Gating & Feature Extraction** (`PerceptionEnsemble`, `AudioPerceptionEnsemble`, and `SNNPerceptualFeatureExtractor` via Rust `snn_patch_forward_simd` & `snn_continuous_encode_simd`),
4. **`SpikingEligibilityTracker`** (`snn_eligibility_step_simd`) for continuous-time delayed causal attribution into `TransitionKnowledgeBase`,
5. **`SpikingReflexArc`** (`LIFNeuron` Go/No-Go basal ganglia habits & hazard vetoes in `UniversalSymbolicPlanner`), and
6. **`SpikingAssociativeIndex`** (`snn_sparse_wta_topk`) pre-activating candidate `SkillNode`s inside `HCIRInterpreter` (`Opcode.CALL`).

---

## 1. Architecture Overview

```mermaid
graph TB
    subgraph "Perception Gating & Extraction"
        Input["Sensory / Visual / Audio Stream"]
        VisSig["VisualSignalExtractor + PerceptionEnsemble"]
        AudSig["extract_audio_signals + AudioPerceptionEnsemble"]
        Fuser["PerceptionFuser / AudioPerceptionRuntime"]
        SNNFeat["SNNPerceptualFeatureExtractor<br/>(hcir.grounding.features)"]
    end

    subgraph "Neuromorphic Core (hbllm.hcir.snn + hbllm_compute SIMD)"
        LIF["LIFNeuron / IzhikevichNeuron (snn_step_lif_simd)"]
        Net["SpikingNetwork & LayerProjection"]
        STDP["STDPRule & SpikingEligibilityTracker (snn_eligibility_step_simd)"]
        Mod["NeuromodulationEngine (DA, 5-HT, NE, ACh, GABA, Glu)"]
        Reflex["SpikingReflexArc & SpikingAssociativeIndex (snn_sparse_wta_topk)"]
    end

    subgraph "HCIR Cognitive Consumers"
        Reason["SNNReasoningOperator (ReasoningNetwork)"]
        World["AutonomousEpistemicEngine & UniversalSymbolicPlanner"]
        VM["HCIRInterpreter (Opcode.CALL Pre-Filter)"]
        Curiosity["EpistemicCuriosityController & ExecutiveRuntime"]
    end

    Input --> VisSig & AudSig & SNNFeat
    VisSig & AudSig --> Fuser
    LIF --> Net --> STDP
    Mod --> Reason & World & Curiosity
    Net --> Reason
    STDP --> World
    Reflex --> World & VM
```

---

## 2. Core Neuromorphic Modules (`hbllm.hcir.snn`)

| Module | Key Classes | Role |
|---|---|---|
| `lif.py` | `LIFConfig`, `LIFNeuron`, `SpikingAccumulator` | Leaky Integrate-and-Fire neuron dynamics and spike accumulation |
| `neurons.py` | `SpikeEvent`, `BaseNeuron`, `IzhikevichConfig`, `IzhikevichNeuron` | Rich bursting/chattering spiking dynamics |
| `network.py` | `SpikingNetwork`, `NeuronLayer`, `LayerProjection` | Multi-layer recurrent/feedforward spiking network with R-STDP (`reward_signal`) |
| `plasticity.py` | `STDPRule`, `SynapticConnection`, `PlasticWeightMatrix` | Spike-Timing-Dependent Plasticity weight updates |
| `neuromodulation.py` | `NeuromodulationEngine`, `NeuromodulatorState` | Global 6-modulator engine wired into `build_cognitive_system()`, reasoning, curiosity, planning, and consolidation |
| `eligibility.py` | `SpikingEligibilityTracker`, `DelayedCausalCandidate` | Continuous-time delayed causal attribution into `TransitionKnowledgeBase` (`snn_eligibility_step_simd`) |
| `reflex.py` | `SpikingReflexArc`, `ReflexDecision` | Basal ganglia `LIFNeuron` Go/No-Go habits and hazard vetoes in `UniversalSymbolicPlanner` |
| `associative_index.py` | `SpikingAssociativeIndex` | CSR sparse k-WTA (`snn_sparse_wta_topk`) candidate pre-activation for `HCIRInterpreter` `Opcode.CALL` |
| `reasoning/reasoning_network.py` | `ReasoningNetwork` | 3-layer `SpikingNetwork` scoring causal chains for `SNNReasoningOperator` |
| `perception/gate.py` | `PerceptionProcessingLevel`, `PerceptionEventType`, `PerceptionGateDecision` | Graded salience decision output (`NONE` → `URGENT`) |
| `perception/visual_signals.py` & `visual_ensemble.py` | `VisualSignalExtractor`, `PerceptionEnsemble` | 5-channel visual gating wired into `PerceptionFuser` |
| `perception/audio_signals.py` & `audio_ensemble.py` | `AudioSignals`, `extract_audio_signals`, `AudioPerceptionEnsemble` | 4-channel audio gating wired into `PerceptionFuser` & `AudioPerceptionRuntime` |

---

## 3. Reasoning, Neuromodulation, Planning, VM & Perception Integration

### Spiking Causal Reasoning (`SNNReasoningOperator` + `ReasoningNetwork`)

`SNNReasoningOperator` extracts normalized causal chain features (`chain_probability`, `chain_length`, `recency`, `diversity`) and evaluates them through `ReasoningNetwork`, a 3-layer `SpikingNetwork` (`evidence[4] → evaluation[6] → confidence[2]`) with neuromodulated R-STDP (`STDPRule`).

### Closed-Loop Neuromodulation (`NeuromodulationEngine`)

- **`ReasoningNetwork`:** reads `get_learning_rate_factor()` (dopaminergic R-STDP scaling) and `get_threshold_factor()` (serotonergic input gain).
- **`AutonomousEpistemicEngine` & `UniversalSymbolicPlanner`:** neuromodulatory meta-control signals reward, hazard stress, and surprise across episodes, dynamically modulating planning caution vs. exploratory drive (`get_threshold_factor()`, `get_attention_factor()`).
- **`EpistemicCuriosityController`:** modulates uncertainty research threshold via `get_attention_factor()` and signals `signal_reward()`, `signal_attention_focus()`, and `signal_novelty()` on web research outcomes.
- **`ExecutiveRuntime`:** enters sleep mode during `run_offline_consolidation()`, scales hippocampal replay window via `get_consolidation_aggressiveness()`, and restores waking baseline in `finally`.

### Delayed Attribution, System-1 Reflexes & Associative VM Lookup

- **`SpikingEligibilityTracker`:** maintains decaying continuous-time eligibility traces (`snn_eligibility_step_simd`) over recent motor/symbol events so multi-step delayed outcomes (`TransitionKnowledgeBase`) promote coincidences into `CausalEffectRule`s.
- **`SpikingReflexArc`:** steps `LIFNeuron` Go/No-Go circuits over compact `(state_sig, action_id)` signatures to veto recently hazardous actions and fast-track proven habits.
- **`SpikingAssociativeIndex`:** indexes `SkillNode` / `ConstructionNode` / `ConceptNode` buffers in CSR form (`snn_sparse_wta_topk`) so `HCIRInterpreter` pre-filters candidate callees before exact `Opcode.CALL` / `Opcode.UNIFY` matching.

### Perception Gating & SNN Grounding

- **Cross-Modal & Audio Gating:** `PerceptionFuser(enable_snn_gating=True)` and `AudioPerceptionRuntime(snn_gate=AudioPerceptionEnsemble())` suppress low-salience frames (`PerceptionProcessingLevel.NONE`) before buffering or running expensive providers.
- **Spatial Grounding (`perception_mode="snn"`):** `SNNPerceptualFeatureExtractor` in `hbllm.hcir.grounding.features.feature_extractor` runs Rust `snn_patch_forward_simd` and `snn_continuous_encode_simd` receptive fields with persistent membrane traces for `CorticalGroundingBridge` (`100%` solve/transfer parity with `handcrafted` on `benchmarks/suites/dev.yaml` at `e22ab96f`).

---

## 4. Biological Dynamics

### Leaky Integrate-and-Fire (`LIFNeuron`)

$$\tau_m \frac{dV_m}{dt} = -(V_m - V_{\text{rest}}) + R \cdot I(t)$$

When $V_m \ge V_{\text{thresh}}$, a spike is emitted and $V_m$ resets to $V_{\text{reset}}$ for refractory period $\tau_{\text{ref}}$.

### Reward-Modulated STDP (`STDPRule` / `LayerProjection`)

$$\Delta w = \text{reward} \times \begin{cases} \eta \exp(-\Delta t / \tau), & \Delta t > 0 \text{ (LTP)} \\ -\eta \exp(-|\Delta t| / \tau), & \Delta t < 0 \text{ (LTD)} \end{cases}$$

---

## 5. Integration Example

```python
from hbllm.hcir.snn import NeuromodulationEngine, PerceptionEnsemble, ReasoningNetwork, STDPRule
from hbllm.hcir.snn.perception.visual_signals import VisualSignals

neuro = NeuromodulationEngine()
neuro.signal_novelty(0.7)
neuro.signal_reward(0.4)

net = ReasoningNetwork(stdp_rule=STDPRule(learning_rate=0.005), neuromodulation=neuro)
score = net.evaluate(
    {
        "chain_probability": 0.85,
        "chain_length": 0.77,
        "recency": 0.83,
        "diversity": 1.0,
    }
)

gate = PerceptionEnsemble().step(VisualSignals(motion=0.8, intensity=0.5, edge=0.6))
```
