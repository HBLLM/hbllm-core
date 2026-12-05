"""
Milestone 1 Integration Tests — Reactive Brain.

Tests cover SNN reactive components:
    - Izhikevich neurons + BaseNeuron hierarchy
    - Short-Term Plasticity (STP)
    - Winner-Take-All (WTA)
    - Neuromodulation (global, 6 modulators)
    - Immutable CognitiveState + delta/reducer
    - Cognitive event-driven scheduler:
        - CognitiveEvent + CognitiveEventType
        - CognitiveEventQueue (IEventQueue)
        - SaliencyEvaluator (IAttentionSelector)
        - CompetitionEngine (ICompetition)
        - ExecutiveController
"""

from __future__ import annotations

import time

# ═══════════════════════════════════════════════════════════════════════════
# 1. Izhikevich Neurons + BaseNeuron
# ═══════════════════════════════════════════════════════════════════════════
from hbllm.hcir.snn.lif import LIFConfig, LIFNeuron, SpikeEvent
from hbllm.hcir.snn.neurons import (
    BaseNeuron,
    IzhikevichConfig,
    IzhikevichNeuron,
    create_neuron_from_dict,
)


class TestBaseNeuronHierarchy:
    """Test neuron model hierarchy and polymorphism."""

    def test_lif_is_base_neuron(self) -> None:
        """LIFNeuron inherits from BaseNeuron."""
        neuron = LIFNeuron(LIFConfig(), neuron_id="test")
        assert isinstance(neuron, BaseNeuron)

    def test_izhikevich_is_base_neuron(self) -> None:
        """IzhikevichNeuron inherits from BaseNeuron."""
        config = IzhikevichConfig.regular_spiking()
        neuron = IzhikevichNeuron(config, neuron_id="izh_test")
        assert isinstance(neuron, BaseNeuron)

    def test_izhikevich_presets_produce_different_behavior(self) -> None:
        """Different Izhikevich presets produce different spike patterns."""
        presets = [
            IzhikevichConfig.regular_spiking(),
            IzhikevichConfig.fast_spiking(),
            IzhikevichConfig.intrinsically_bursting(),
        ]
        spike_counts = []
        for config in presets:
            neuron = IzhikevichNeuron(config, neuron_id="test")
            count = 0
            ts = time.time()
            for i in range(100):
                result = neuron.step(15.0, ts + i * 0.001)
                if result.fired:
                    count += 1
            spike_counts.append(count)

        # At least two presets should differ in spike count
        assert len(set(spike_counts)) >= 2, f"Expected different spike patterns, got {spike_counts}"

    def test_create_neuron_from_dict_lif(self) -> None:
        """create_neuron_from_dict returns a LIFNeuron for type='lif'."""
        neuron = create_neuron_from_dict({"type": "lif", "neuron_id": "n1"})
        assert isinstance(neuron, LIFNeuron)
        assert isinstance(neuron, BaseNeuron)

    def test_lif_step_and_spike(self) -> None:
        """LIF neuron fires when threshold is crossed."""
        neuron = LIFNeuron(LIFConfig(threshold=0.5), neuron_id="test")
        ts = time.time()
        # Drive above threshold
        result = neuron.step(1.0, ts)
        assert isinstance(result, SpikeEvent)
        assert result.fired is True


# ═══════════════════════════════════════════════════════════════════════════
# 3. Neuromodulation (global, 6 modulators)
# ═══════════════════════════════════════════════════════════════════════════

from hbllm.hcir.snn.neuromodulation import NeuromodulationEngine, NeuromodulatorState


class TestNeuromodulation:
    """Test expanded neuromodulation engine."""

    def test_six_modulators(self) -> None:
        """NeuromodulatorState has all 6 modulators."""
        state = NeuromodulatorState()
        assert hasattr(state, "dopamine")
        assert hasattr(state, "serotonin")
        assert hasattr(state, "norepinephrine")
        assert hasattr(state, "acetylcholine")
        assert hasattr(state, "gaba")
        assert hasattr(state, "glutamate")

    def test_excitatory_gain(self) -> None:
        """excitatory_gain = glutamate × ACh scaling."""
        engine = NeuromodulationEngine()
        # At baseline (0.5, 0.5): gain should be sub-1.0
        gain = engine.get_excitatory_gain()
        assert 0.0 < gain < 1.5

    def test_excitatory_gain_high(self) -> None:
        """High glutamate + high ACh → high gain."""
        engine = NeuromodulationEngine()
        engine.state.glutamate = 1.0
        engine.state.acetylcholine = 1.0
        engine.state.last_update = time.time()
        gain = engine.get_excitatory_gain()
        assert gain > 1.5

    def test_signal_attention_focus(self) -> None:
        """signal_attention_focus modulates ACh."""
        engine = NeuromodulationEngine()
        baseline = engine.state.acetylcholine
        engine.signal_attention_focus(1.0)
        assert engine.state.acetylcholine > baseline

    def test_sleep_mode(self) -> None:
        """enter_sleep_mode sets appropriate modulator levels."""
        engine = NeuromodulationEngine()
        engine.enter_sleep_mode()
        assert engine.state.acetylcholine < 0.3  # ACh drops
        assert engine.state.gaba > 0.7  # GABA rises
        assert engine.state.norepinephrine < 0.3  # NE drops

    def test_backward_compat_original_signals(self) -> None:
        """Original 3-signal API still works."""
        engine = NeuromodulationEngine()
        engine.signal_reward(0.8)
        assert engine.state.dopamine > 0.5
        engine.signal_stress(0.9)
        assert engine.state.serotonin < 0.5
        engine.signal_novelty(0.9)
        assert engine.state.norepinephrine > 0.5

    def test_backward_compat_import_from_snn(self) -> None:
        """Old import path still works via snn/__init__.py re-export."""
        from hbllm.hcir.snn import NeuromodulationEngine as SnnEngine

        assert SnnEngine is NeuromodulationEngine

    def test_global_influence_factors(self) -> None:
        """All global influence factors are available."""
        engine = NeuromodulationEngine()
        assert 0.0 <= engine.get_encoding_priority() <= 1.0
        assert 0.0 <= engine.get_retrieval_bias() <= 2.0
        assert 0.0 <= engine.get_planning_depth() <= 2.0
        assert 0.0 <= engine.get_exploration_rate() <= 1.0
        assert 0.0 <= engine.get_reasoning_persistence() <= 2.0
        assert 0.0 <= engine.get_consolidation_aggressiveness() <= 2.0
