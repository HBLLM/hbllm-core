"""
Leaky Integrate-and-Fire (LIF) Neuron Model and Accumulator.

Implements a time-dependent spiking neural model where decay is computed
relative to real elapsed time (dt in seconds) rather than discrete cycles,
making it suitable for asynchronous event-driven pipelines.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass

from hbllm.hcir.snn.neurons import BaseNeuron, SpikeEvent

# Re-export SpikeEvent so existing imports from lif.py still work:
#   from hbllm.hcir.snn.lif import SpikeEvent
__all__ = ["LIFConfig", "LIFNeuron", "SpikeEvent", "SpikingAccumulator"]


@dataclass
class LIFConfig:
    """Configuration parameter set for a LIF neuron."""

    threshold: float = 1.0
    decay_half_life: float = 1.0  # seconds; time for potential to decay by 50%
    reset_potential: float = 0.0
    refractory_period: float = 0.0  # seconds; cooldown period after firing
    is_inhibitory: bool = False  # If True, this neuron's output current is inverted

    # Homeostatic plasticity: auto-adjust threshold to maintain target firing rate
    target_firing_rate: float = 0.0  # 0.0 = disabled; e.g., 0.1 = fire 10% of steps
    adaptation_rate: float = 0.01  # How fast threshold adapts per step

    def __post_init__(self) -> None:
        if (
            isinstance(self.threshold, bool)
            or not isinstance(self.threshold, (int, float))
            or not math.isfinite(float(self.threshold))
            or float(self.threshold) <= 0.0
        ):
            raise ValueError(f"LIFConfig.threshold must be finite > 0, got {self.threshold!r}")
        for fname, val in (
            ("decay_half_life", self.decay_half_life),
            ("reset_potential", self.reset_potential),
            ("refractory_period", self.refractory_period),
            ("adaptation_rate", self.adaptation_rate),
        ):
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(float(val))
            ):
                raise ValueError(f"LIFConfig.{fname} must be finite, got {val!r}")
        if self.decay_half_life < 0.0:
            raise ValueError(
                f"LIFConfig.decay_half_life must be >= 0, got {self.decay_half_life!r}"
            )
        if self.refractory_period < 0.0:
            raise ValueError(
                f"LIFConfig.refractory_period must be >= 0, got {self.refractory_period!r}"
            )
        if self.adaptation_rate < 0.0:
            raise ValueError(
                f"LIFConfig.adaptation_rate must be >= 0, got {self.adaptation_rate!r}"
            )
        if (
            isinstance(self.target_firing_rate, bool)
            or not isinstance(self.target_firing_rate, (int, float))
            or not math.isfinite(float(self.target_firing_rate))
            or not (0.0 <= float(self.target_firing_rate) <= 1.0)
        ):
            raise ValueError(
                f"LIFConfig.target_firing_rate must be in [0, 1], got {self.target_firing_rate!r}"
            )


class LIFNeuron(BaseNeuron):
    """Leaky Integrate-and-Fire (LIF) Neuron with monotonic time and pure projection support."""

    def __init__(
        self,
        config: LIFConfig,
        neuron_id: str = "unknown",
        *,
        telemetry_sink: Callable[[str, float, bool, float], None] | None = None,
    ) -> None:
        self.config = config
        self.neuron_id = neuron_id
        self._telemetry_sink = telemetry_sink
        self.v = config.reset_potential
        self.last_reported_v = self.v
        self.last_update_time: float | None = None
        self.refractory_time_remaining: float = 0.0

        # Homeostatic state
        self._firing_history: list[bool] = []
        self._homeostatic_window: int = 50
        self._effective_threshold: float = config.threshold

    def get_type(self) -> str:
        """Return ``"lif"`` — identifies this neuron model for serialization."""
        return "lif"

    def project_potential(self, timestamp: float) -> float:
        """Return decayed membrane potential at `timestamp` purely without mutating state."""
        if not math.isfinite(timestamp):
            raise ValueError(f"timestamp must be finite, got {timestamp!r}")
        if self.last_update_time is None or timestamp <= self.last_update_time:
            return self.v
        dt = timestamp - self.last_update_time
        if self.config.decay_half_life <= 0.0:
            decay_factor = 0.0
        else:
            decay_factor = 2.0 ** (-dt / self.config.decay_half_life)
        rest = self.config.reset_potential
        return rest + (self.v - rest) * decay_factor

    def step(self, current: float, timestamp: float) -> SpikeEvent:
        """Advance the state of the neuron by applying monotonic decay and input current."""
        if not math.isfinite(current) or not math.isfinite(timestamp):
            raise ValueError(
                f"LIFNeuron.step requires finite current and timestamp, got ({current!r}, {timestamp!r})"
            )

        if self.last_update_time is None:
            self.last_update_time = timestamp
            dt = 0.0
        elif timestamp < self.last_update_time:
            # Out-of-order sample: ignore backward clock jump without rewinding last_update_time
            return SpikeEvent(fired=False, strength=0.0, timestamp=self.last_update_time)
        else:
            dt = timestamp - self.last_update_time
            self.last_update_time = timestamp

        # 1. Update refractory timer
        if self.refractory_time_remaining > 0.0:
            self.refractory_time_remaining = max(0.0, self.refractory_time_remaining - dt)

        # 2. Decay membrane potential toward reset_potential
        if dt > 0.0:
            if self.config.decay_half_life <= 0.0:
                decay_factor = 0.0
            else:
                decay_factor = 2.0 ** (-dt / self.config.decay_half_life)
            rest = self.config.reset_potential
            self.v = rest + (self.v - rest) * decay_factor

        # 3. Accumulate current if not in refractory period (floor prevents runaway silencing)
        if self.refractory_time_remaining <= 0.0:
            self.v += current
            v_floor = self.config.reset_potential - abs(self._effective_threshold) * 2.0
            if self.v < v_floor:
                self.v = v_floor

        # 4. Check threshold crossing
        fired = False
        strength = 0.0
        if self.v >= self._effective_threshold:
            fired = True
            strength = self.v / self._effective_threshold
            self.v = self.config.reset_potential
            self.refractory_time_remaining = self.config.refractory_period

        # 5. Homeostatic plasticity
        if self.config.target_firing_rate > 0.0:
            self._firing_history.append(fired)
            if len(self._firing_history) > self._homeostatic_window:
                self._firing_history = self._firing_history[-self._homeostatic_window :]
            if len(self._firing_history) >= self._homeostatic_window:
                actual_rate = sum(self._firing_history) / len(self._firing_history)
                error = actual_rate - self.config.target_firing_rate
                self._effective_threshold += error * self.config.adaptation_rate
                self._effective_threshold = max(
                    self.config.threshold * 0.5,
                    min(self.config.threshold * 2.0, self._effective_threshold),
                )

        # 6. Optional decoupled telemetry sink
        if self._telemetry_sink is not None and (
            abs(self.v - self.last_reported_v) >= 0.05
            or fired
            or (self.v == 0.0 and self.last_reported_v != 0.0)
        ):
            self._telemetry_sink(self.neuron_id, self.v, fired, strength)
            self.last_reported_v = self.v

        return SpikeEvent(fired=fired, strength=strength, timestamp=timestamp)

    def reset_state(self) -> None:
        """Reset the dynamic states of the neuron."""
        self.v = self.config.reset_potential
        self.last_reported_v = self.v
        self.last_update_time = None
        self.refractory_time_remaining = 0.0
        self._firing_history = []
        self._effective_threshold = self.config.threshold

    def reset(self) -> None:
        """Alias for reset_state()."""
        self.reset_state()


class SpikingAccumulator:
    """Generic accumulator primitive wrapping a LIFNeuron."""

    def __init__(
        self,
        config: LIFConfig,
        neuron_id: str = "unknown",
        *,
        telemetry_sink: Callable[[str, float, bool, float], None] | None = None,
    ) -> None:
        self.neuron = LIFNeuron(config, neuron_id=neuron_id, telemetry_sink=telemetry_sink)

    def stimulate(self, value: float, timestamp: float | None = None) -> SpikeEvent:
        """Inject charge/stimulus into the accumulator."""
        if timestamp is None:
            timestamp = time.time()
        return self.neuron.step(value, timestamp)

    def get_potential(self, timestamp: float | None = None) -> float:
        """Purely inspect the decayed membrane potential without mutating neuron state."""
        if timestamp is None:
            timestamp = time.time()
        return self.neuron.project_potential(timestamp)

    def reset(self) -> None:
        """Reset the accumulator state."""
        self.neuron.reset_state()
