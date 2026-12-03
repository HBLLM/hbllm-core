"""
Unit and integration tests for SNN Telemetry Caching.
"""

from __future__ import annotations

import pytest

from hbllm.network.metrics import MetricsCollector


class TestSNNTelemetryCaching:
    """Verifies MetricsCollector potential history caching and deque limit truncation."""

    def test_potential_history_caching_and_truncation(self):
        # Reset to ensure fresh instance
        MetricsCollector.reset()
        collector = MetricsCollector.get_instance()

        # Cache rolling potentials for a test neuron
        neuron_id = "test_rolling_neuron"
        for val in range(120):
            collector.record_snn_potential(neuron_id, val * 0.01)

        history = collector.get_snn_history(neuron_id)
        # Deque capacity is capped at 100
        assert len(history) == 100

        # Assert correct order (oldest popped, newest kept)
        assert history[0]["potential"] == pytest.approx(0.20)
        assert history[-1]["potential"] == pytest.approx(1.19)
