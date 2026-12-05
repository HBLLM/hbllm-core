"""
Tests for Multi-Layer Spiking Neural Network Framework.

Tests cover:
  - NeuronLayer: creation, step, spike vectors, reset
  - LayerProjection: weight matrix, projection, STDP
  - SpikingNetwork: multi-layer propagation, topological ordering, serialization
"""

from __future__ import annotations

import json
import time

import pytest

from hbllm.hcir.snn.lif import LIFConfig
from hbllm.hcir.snn.network import (
    LayerProjection,
    NeuronLayer,
    SpikingNetwork,
)

# ═══════════════════════════════════════════════════════════════════════════
# NeuronLayer Tests
# ═══════════════════════════════════════════════════════════════════════════


class TestNeuronLayer:
    """Test the NeuronLayer building block."""

    def test_creation(self) -> None:
        config = LIFConfig(threshold=0.5, decay_half_life=0.3)
        layer = NeuronLayer("test", 4, config)

        assert layer.name == "test"
        assert layer.neuron_count == 4
        assert len(layer.neurons) == 4

    def test_step_returns_spike_events(self) -> None:
        config = LIFConfig(threshold=0.3, decay_half_life=0.5)
        layer = NeuronLayer("test", 3, config)

        t = time.time()
        spikes = layer.step([0.5, 0.1, 0.8], t)

        assert len(spikes) == 3
        # High currents should fire (0.5 > 0.3 threshold, 0.8 > 0.3)
        assert spikes[0].fired is True
        assert spikes[2].fired is True

    def test_spike_vector(self) -> None:
        config = LIFConfig(threshold=0.5)
        layer = NeuronLayer("test", 3, config)

        layer.step([1.0, 0.1, 1.0], time.time())
        vec = layer.get_spike_vector()

        assert vec == [True, False, True]

    def test_strength_vector(self) -> None:
        config = LIFConfig(threshold=0.5)
        layer = NeuronLayer("test", 2, config)

        layer.step([1.0, 0.1], time.time())
        strengths = layer.get_strength_vector()

        assert strengths[0] > 0.0  # fired
        assert strengths[1] == 0.0  # didn't fire

    def test_fired_count(self) -> None:
        config = LIFConfig(threshold=0.5)
        layer = NeuronLayer("test", 4, config)

        layer.step([1.0, 0.1, 1.0, 0.1], time.time())
        assert layer.fired_count() == 2

    def test_wrong_current_count_raises(self) -> None:
        layer = NeuronLayer("test", 3, LIFConfig())

        with pytest.raises(ValueError, match="expects 3 currents"):
            layer.step([0.1, 0.2], time.time())

    def test_reset(self) -> None:
        config = LIFConfig(threshold=0.5)
        layer = NeuronLayer("test", 2, config)

        layer.step([1.0, 1.0], time.time())
        layer.reset()

        assert layer.get_spike_vector() == []
        assert all(n.v == 0.0 for n in layer.neurons)


# ═══════════════════════════════════════════════════════════════════════════
# LayerProjection Tests
# ═══════════════════════════════════════════════════════════════════════════


class TestLayerProjection:
    """Test weighted inter-layer connections."""

    def test_projection_with_explicit_weights(self) -> None:
        proj = LayerProjection(
            source_name="a",
            target_name="b",
            source_size=2,
            target_size=3,
            initial_weights=[[0.5, 0.3, 0.1], [0.2, 0.6, 0.4]],
        )

        mat = proj.get_weight_matrix()
        assert mat[0][0] == 0.5
        assert mat[1][1] == 0.6

    def test_projection_default_uniform_weights(self) -> None:
        proj = LayerProjection(
            source_name="a",
            target_name="b",
            source_size=4,
            target_size=3,
        )

        mat = proj.get_weight_matrix()
        assert mat[0][0] == pytest.approx(0.25)  # 1.0 / 4

    def test_project_computes_currents(self) -> None:
        from hbllm.hcir.snn.lif import SpikeEvent

        proj = LayerProjection(
            source_name="a",
            target_name="b",
            source_size=2,
            target_size=2,
            initial_weights=[[1.0, 0.0], [0.0, 1.0]],
        )

        spikes = [
            SpikeEvent(fired=True, strength=1.5, timestamp=0.0),
            SpikeEvent(fired=False, strength=0.0, timestamp=0.0),
        ]

        currents = proj.project(spikes, time.time())
        assert currents[0] == pytest.approx(1.5)  # source 0 → target 0
        assert currents[1] == pytest.approx(0.0)  # source 1 didn't fire

    def test_stdp_updates_weights(self) -> None:
        from hbllm.hcir.snn.lif import SpikeEvent
        from hbllm.hcir.snn.plasticity import STDPRule

        rule = STDPRule(learning_rate=0.1, time_constant=1.0)
        proj = LayerProjection(
            source_name="a",
            target_name="b",
            source_size=1,
            target_size=1,
            initial_weights=[[0.5]],
            stdp_rule=rule,
        )

        t = time.time()
        src = [SpikeEvent(fired=True, strength=1.0, timestamp=t)]
        tgt = [SpikeEvent(fired=True, strength=1.0, timestamp=t + 0.1)]

        updates = proj.apply_stdp(src, tgt, t + 0.1)
        assert updates > 0
        assert proj.get_weight_matrix()[0][0] != 0.5

    def test_serialization_roundtrip(self) -> None:
        proj = LayerProjection(
            source_name="a",
            target_name="b",
            source_size=2,
            target_size=3,
            initial_weights=[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
        )

        data = proj.to_dict()
        restored = LayerProjection.from_dict(data)

        assert restored.get_weight_matrix() == proj.get_weight_matrix()


# ═══════════════════════════════════════════════════════════════════════════
# SpikingNetwork Tests
# ═══════════════════════════════════════════════════════════════════════════


class TestSpikingNetwork:
    """Test multi-layer network orchestration."""

    def _make_network(self) -> SpikingNetwork:
        net = SpikingNetwork("test")
        net.add_layer(NeuronLayer("input", 3, LIFConfig(threshold=0.3)))
        net.add_layer(NeuronLayer("hidden", 4, LIFConfig(threshold=0.5)))
        net.add_layer(NeuronLayer("output", 2, LIFConfig(threshold=0.4)))
        net.connect("input", "hidden")
        net.connect("hidden", "output")
        return net

    def test_layer_ordering(self) -> None:
        net = self._make_network()
        order = net.layer_names
        assert order.index("input") < order.index("hidden")
        assert order.index("hidden") < order.index("output")

    def test_step_propagates_spikes(self) -> None:
        net = self._make_network()
        t = time.time()

        # Strong input should propagate through layers
        results = net.step({"input": [1.0, 1.0, 1.0]}, t)

        assert "input" in results
        assert "hidden" in results
        assert "output" in results
        assert len(results["input"]) == 3
        assert len(results["hidden"]) == 4
        assert len(results["output"]) == 2

    def test_no_input_no_spikes(self) -> None:
        net = self._make_network()
        results = net.step({"input": [0.0, 0.0, 0.0]}, time.time())

        # No input → no propagation
        assert all(not s.fired for s in results["input"])

    def test_step_count_increments(self) -> None:
        net = self._make_network()
        assert net.step_count == 0

        net.step({"input": [0.5, 0.5, 0.5]}, time.time())
        assert net.step_count == 1

    def test_duplicate_layer_raises(self) -> None:
        net = SpikingNetwork("test")
        net.add_layer(NeuronLayer("layer1", 2, LIFConfig()))

        with pytest.raises(ValueError, match="already exists"):
            net.add_layer(NeuronLayer("layer1", 3, LIFConfig()))

    def test_connect_unknown_layer_raises(self) -> None:
        net = SpikingNetwork("test")
        net.add_layer(NeuronLayer("a", 2, LIFConfig()))

        with pytest.raises(ValueError, match="not found"):
            net.connect("a", "nonexistent")

    def test_serialization_roundtrip(self) -> None:
        net = self._make_network()
        net.step({"input": [0.5, 0.5, 0.5]}, time.time())

        data = net.to_dict()
        json_str = json.dumps(data)
        restored = SpikingNetwork.from_dict(json.loads(json_str))

        assert restored.name == "test"
        assert len(restored.layer_names) == 3
        assert restored.step_count == 1

    def test_reset_clears_state(self) -> None:
        net = self._make_network()
        net.step({"input": [1.0, 1.0, 1.0]}, time.time())

        net.reset()
        assert net.step_count == 0

    def test_get_layer(self) -> None:
        net = self._make_network()
        layer = net.get_layer("hidden")
        assert layer.neuron_count == 4

    def test_get_layer_unknown_raises(self) -> None:
        net = self._make_network()
        with pytest.raises(KeyError):
            net.get_layer("nonexistent")

    def test_file_persistence(self, tmp_path) -> None:
        net = self._make_network()
        net.step({"input": [0.5, 0.5, 0.5]}, time.time())

        path = tmp_path / "network.json"
        net.save(path)
        assert path.exists()

        loaded = SpikingNetwork.load(path)
        assert loaded.name == "test"
        assert loaded.step_count == 1
