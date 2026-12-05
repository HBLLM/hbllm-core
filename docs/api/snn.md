---
title: "API Reference — Neuromorphic SNN Subsystem"
description: "API reference for HBLLM's Spiking Neural Network modules (hbllm.hcir.snn): LIFNeuron, IzhikevichNeuron, SpikingNetwork, STDPRule, NeuromodulationEngine, ReasoningNetwork, SpikingEligibilityTracker, SpikingReflexArc, SpikingAssociativeIndex, and SNN perception gating."
---

# SNN Neuromorphic Engine API

The **SNN Neuromorphic Engine** provides spike-rate neural computation, low-power continuous perception gating, neuromodulation, delayed eligibility attribution, System-1 reflex vetoes, sparse k-WTA associative pre-activation, and R-STDP plasticity inside the LLM-free HCIR substrate (accelerated by Rust SIMD ALUs in `hbllm_compute`).

**Canonical Package:** `hbllm.hcir.snn`

---

## Subsystem Index

| Class / Function | Module | Role |
|---|---|---|
| `LIFConfig` / `LIFNeuron` / `SpikeEvent` / `SpikingAccumulator` | `hbllm.hcir.snn.lif` | Leaky Integrate-and-Fire neuron dynamics and spike accumulation |
| `BaseNeuron` / `IzhikevichConfig` / `IzhikevichNeuron` | `hbllm.hcir.snn.neurons` | Bursting/chattering neuron models and dynamic neuron registry |
| `SpikingNetwork` / `NeuronLayer` / `LayerProjection` | `hbllm.hcir.snn.network` | Multi-layer recurrent/feedforward spiking network with R-STDP |
| `STDPRule` / `PlasticWeightMatrix` / `SynapticConnection` | `hbllm.hcir.snn.plasticity` | Spike-Timing-Dependent Plasticity weight updates |
| `NeuromodulationEngine` / `NeuromodulatorState` | `hbllm.hcir.snn.neuromodulation` | Global 6-modulator engine (DA, 5-HT, NE, ACh, GABA, Glu) |
| `ReasoningNetwork` | `hbllm.hcir.snn.reasoning.reasoning_network` | 3-layer spiking causal-chain scorer for `SNNReasoningOperator` |
| `SpikingEligibilityTracker` / `DelayedCausalCandidate` | `hbllm.hcir.snn.eligibility` | Continuous-time delayed causal attribution (`TransitionKnowledgeBase`) |
| `SpikingReflexArc` / `ReflexDecision` | `hbllm.hcir.snn.reflex` | Basal ganglia `LIFNeuron` Go/No-Go habit & hazard veto circuit |
| `SpikingAssociativeIndex` | `hbllm.hcir.snn.associative_index` | CSR sparse k-WTA pre-activation for `SkillNode` / `ConstructionNode` lookup |
| `PerceptionEnsemble` / `PerceptionGateDecision` | `hbllm.hcir.snn.perception.visual_ensemble` | 5-channel visual perception SNN gating |
| `VisualSignalExtractor` / `VisualSignals` | `hbllm.hcir.snn.perception.visual_signals` | Fast NumPy visual frame feature extraction |
| `AudioPerceptionEnsemble` / `extract_audio_signals` | `hbllm.hcir.snn.perception.audio_ensemble` | 4-channel acoustic perception gating ensemble |
| `SNNPerceptualFeatureExtractor` | `hbllm.hcir.grounding.features.feature_extractor` | Spiking receptive-field extractor for `perception_mode="snn"` |
| `snn_*_simd` (`5` ALUs) | `hbllm_compute` (Rust PyO3) | `snn_step_lif_simd`, `snn_patch_forward_simd`, `snn_continuous_encode_simd`, `snn_eligibility_step_simd`, `snn_sparse_wta_topk` |

---

## Key Interfaces

### `LIFNeuron` & `NeuromodulationEngine`

```python
from hbllm.hcir.snn import LIFConfig, LIFNeuron, NeuromodulationEngine

neuro = NeuromodulationEngine()
neuro.signal_novelty(0.5)
neuro.signal_reward(0.3)

neuron = LIFNeuron(config=LIFConfig(threshold=0.85, decay_half_life=5.0, refractory_period=0.0))
spike = neuron.step(input_current=1.1, timestamp=1.0)
print(f"Fired: {spike.fired}, V_m={neuron.v:.2f}")
```

### `SpikingEligibilityTracker`

```python
from hbllm.hcir.snn import SpikingEligibilityTracker

tracker = SpikingEligibilityTracker(max_traces=64, tau_steps=3.0)
tracker.record_action("interact:switch_3", step=1, gain=1.0)
candidates = tracker.attribute_effect("barrier_opened", step=3, min_trace=0.25)
```

### `SpikingReflexArc` & `SpikingAssociativeIndex`

```python
from hbllm.hcir.snn import SpikingAssociativeIndex, SpikingReflexArc

reflex = SpikingReflexArc(habit_threshold=3)
reflex.observe_outcome(b"sig", action_id=2, is_failure=True)
decision = reflex.evaluate(b"sig", available_actions=[1, 2, 3, 4], neuromodulation=neuro)

index = SpikingAssociativeIndex()
index.build(skill_nodes)
hits = index.retrieve({"intent": "navigate_to", "target": "exit"}, top_k=16)
```

### Visual Perception Gating

```python
from hbllm.hcir.snn.perception.visual_ensemble import PerceptionEnsemble
from hbllm.hcir.snn.perception.visual_signals import VisualSignalExtractor

extractor = VisualSignalExtractor(downsample=4)
ensemble = PerceptionEnsemble()

signals = extractor.extract(frame)
decision = ensemble.step(signals)
if decision.should_process:
    print("High-salience frame -> forward to grounding")
```
