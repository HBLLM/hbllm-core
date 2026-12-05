"""
Spiking Neural Network (SNN) modules for Pure-HCIR neuromorphic cognition.
"""

from __future__ import annotations

from hbllm.hcir.snn.associative_index import SpikingAssociativeIndex
from hbllm.hcir.snn.eligibility import DelayedCausalCandidate, SpikingEligibilityTracker
from hbllm.hcir.snn.lif import LIFConfig, LIFNeuron, SpikeEvent, SpikingAccumulator
from hbllm.hcir.snn.network import LayerProjection, NeuronLayer, ProjectionType, SpikingNetwork
from hbllm.hcir.snn.neuromodulation import NeuromodulationEngine, NeuromodulatorState
from hbllm.hcir.snn.neurons import (
    BaseNeuron,
    IzhikevichConfig,
    IzhikevichNeuron,
    create_neuron_from_dict,
    register_neuron_type,
)
from hbllm.hcir.snn.perception import (
    AudioPerceptionEnsemble,
    PerceptionEnsemble,
    PerceptionGateDecision,
)
from hbllm.hcir.snn.plasticity import PlasticWeightMatrix, STDPRule, SynapticConnection
from hbllm.hcir.snn.reasoning import ReasoningNetwork
from hbllm.hcir.snn.reflex import ReflexDecision, SpikingReflexArc

__all__ = [
    # Base neuron interface
    "BaseNeuron",
    "create_neuron_from_dict",
    "register_neuron_type",
    # LIF & Izhikevich models
    "LIFConfig",
    "LIFNeuron",
    "SpikeEvent",
    "SpikingAccumulator",
    "IzhikevichConfig",
    "IzhikevichNeuron",
    # Multi-layer network framework
    "NeuronLayer",
    "LayerProjection",
    "ProjectionType",
    "SpikingNetwork",
    # Plasticity (STDP / R-STDP) & Delayed Eligibility Traces
    "SynapticConnection",
    "STDPRule",
    "PlasticWeightMatrix",
    "DelayedCausalCandidate",
    "SpikingEligibilityTracker",
    # Neuromodulation & System-1 Reflexes
    "NeuromodulationEngine",
    "NeuromodulatorState",
    "ReflexDecision",
    "SpikingReflexArc",
    # Associative Memory & SNN Reasoning & Perception Gating
    "SpikingAssociativeIndex",
    "ReasoningNetwork",
    "PerceptionEnsemble",
    "AudioPerceptionEnsemble",
    "PerceptionGateDecision",
]
