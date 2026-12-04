"""
Spiking Neural Network (SNN) modules for Pure-HCIR neuromorphic cognition.
"""

from __future__ import annotations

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
    # Plasticity (STDP / R-STDP)
    "SynapticConnection",
    "STDPRule",
    "PlasticWeightMatrix",
    # Neuromodulation
    "NeuromodulationEngine",
    "NeuromodulatorState",
    # SNN Reasoning & Perception Gating
    "ReasoningNetwork",
    "PerceptionEnsemble",
    "AudioPerceptionEnsemble",
    "PerceptionGateDecision",
]
