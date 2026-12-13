"""System-1 Spiking Reflex Arc — Basal Ganglia Go / No-Go Habit & Veto Circuit.

Uses ``LIFNeuron`` circuits over compact state-action signatures to provide:
  - Fast No-Go inhibitory vetoes on actions that recently led to failure/hazard.
  - Fast Go habitual execution once a state-goal transition succeeds consecutively,
    immediately suppressed when a surprise or failure occurs.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from hbllm.hcir.snn.lif import LIFConfig, LIFNeuron


@dataclass(frozen=True)
class ReflexDecision:
    """Output of a single System-1 basal ganglia reflex evaluation."""

    vetoed_actions: frozenset[Any]
    habit_action: Any | None = None
    habit_params: dict[str, Any] | None = None
    habit_confidence: float = 0.0
    firing_potentials: dict[str, float] | None = None


@dataclass
class _GoSynapse:
    action_id: Any
    params: dict[str, Any] | None
    streak: int = 0
    weight: float = 0.0


class SpikingReflexArc:
    """Basal-ganglia-inspired Go/No-Go spiking reflex layer backed by ``LIFNeuron``."""

    def __init__(
        self,
        *,
        habit_threshold: int = 3,
        max_entries: int = 512,
    ) -> None:
        self._habit_threshold = max(2, int(habit_threshold))
        self._max_entries = max(16, int(max_entries))
        self._nogo_neurons: dict[tuple[bytes, Any], tuple[float, LIFNeuron]] = {}
        self._lifted_nogo: dict[tuple[frozenset[int], Any], float] = {}
        self._go_synapses: dict[tuple[bytes, str], _GoSynapse] = {}
        self._go_neurons: dict[tuple[bytes, str], LIFNeuron] = {}
        self._clock: float = time.monotonic()

    def _tick(self) -> float:
        self._clock += 0.05
        return self._clock

    def observe_outcome(
        self,
        state_sig: bytes,
        action_id: Any,
        *,
        params: Mapping[str, Any] | None = None,
        goal_sig: str = "",
        context_features: frozenset[int] | None = None,
        is_success: bool = False,
        is_failure: bool = False,
        is_surprising: bool = False,
    ) -> None:
        """Update Go/No-Go synaptic weights from an observed transition outcome."""
        nogo_key = (state_sig, action_id)
        go_key = (state_sig, goal_sig)
        l_key = (context_features, action_id) if context_features else None

        if is_failure:
            if len(self._nogo_neurons) >= self._max_entries and nogo_key not in self._nogo_neurons:
                self._nogo_neurons.pop(next(iter(self._nogo_neurons)))
            prev_w, neuron = self._nogo_neurons.get(
                nogo_key,
                (
                    0.0,
                    LIFNeuron(
                        LIFConfig(threshold=0.85, decay_half_life=5.0, refractory_period=0.0),
                        neuron_id=f"nogo_{action_id}",
                    ),
                ),
            )
            self._nogo_neurons[nogo_key] = (min(2.0, max(1.05, prev_w + 1.05)), neuron)
            if l_key is not None:
                if len(self._lifted_nogo) >= self._max_entries and l_key not in self._lifted_nogo:
                    self._lifted_nogo.pop(next(iter(self._lifted_nogo)))
                self._lifted_nogo[l_key] = min(2.0, self._lifted_nogo.get(l_key, 0.0) + 0.65)
            self._go_synapses.pop(go_key, None)
            self._go_neurons.pop(go_key, None)
            return

        if l_key is not None and l_key in self._lifted_nogo and not is_surprising:
            decayed = self._lifted_nogo[l_key] - 0.70
            if decayed <= 0.0:
                self._lifted_nogo.pop(l_key, None)
            else:
                self._lifted_nogo[l_key] = decayed

        if is_surprising:
            syn = self._go_synapses.get(go_key)
            if syn is not None:
                syn.streak = 0
                syn.weight = max(0.0, syn.weight * 0.25)
            return

        if is_success:
            if nogo_key in self._nogo_neurons:
                del self._nogo_neurons[nogo_key]
            if len(self._go_synapses) >= self._max_entries and go_key not in self._go_synapses:
                evict_key = next(iter(self._go_synapses))
                self._go_synapses.pop(evict_key, None)
                self._go_neurons.pop(evict_key, None)

            p_copy = dict(params) if params else None
            syn = self._go_synapses.get(go_key)
            if syn is None or syn.action_id != action_id or syn.params != p_copy:
                self._go_synapses[go_key] = _GoSynapse(
                    action_id=action_id,
                    params=p_copy,
                    streak=1,
                    weight=0.25,
                )
            else:
                syn.streak += 1
                if syn.streak >= self._habit_threshold:
                    syn.weight = min(1.5, max(0.95, 0.35 + 0.22 * syn.streak))
                else:
                    syn.weight = min(0.75, 0.25 * syn.streak)

    def evaluate(
        self,
        state_sig: bytes,
        available_actions: Sequence[Any],
        *,
        goal_sig: str = "",
        context_features: frozenset[int] | None = None,
        neuromodulation: Any | None = None,
    ) -> ReflexDecision:
        """Step No-Go veto neurons and Go habit neurons for the current state."""
        ts = self._tick()
        caution_factor = (
            float(neuromodulation.get_threshold_factor()) if neuromodulation is not None else 1.0
        )
        potentials: dict[str, float] = {}
        vetoed: set[Any] = set()

        for act in available_actions:
            entry = self._nogo_neurons.get((state_sig, act))
            if entry is not None:
                weight, neuron = entry
                neuron.reset_state()
                drive = weight * max(0.8, caution_factor)
                spike = neuron.step(drive, ts)
                potentials[f"nogo:{act}"] = round(spike.strength if spike.fired else neuron.v, 4)
                if spike.fired:
                    vetoed.add(act)
                    continue
            if context_features and self._lifted_nogo:
                lifted_w = max(
                    (
                        w
                        for (ctx_f, a_id), w in self._lifted_nogo.items()
                        if a_id == act and ctx_f and ctx_f.issubset(context_features)
                    ),
                    default=0.0,
                )
                lifted_drive = lifted_w * max(0.8, caution_factor)
                if lifted_drive >= 0.85:
                    potentials[f"lifted_nogo:{act}"] = round(min(2.0, lifted_drive), 4)
                    vetoed.add(act)

        habit_action: Any | None = None
        habit_params: dict[str, Any] | None = None
        habit_conf = 0.0

        go_key = (state_sig, goal_sig)
        syn = self._go_synapses.get(go_key)
        if (
            syn is not None
            and syn.streak >= self._habit_threshold
            and syn.action_id in available_actions
            and syn.action_id not in vetoed
        ):
            go_neuron = self._go_neurons.get(go_key)
            if go_neuron is None:
                go_neuron = LIFNeuron(
                    LIFConfig(threshold=0.85, decay_half_life=2.0, refractory_period=0.0),
                    neuron_id="go_habit",
                )
                self._go_neurons[go_key] = go_neuron
            go_neuron.reset_state()
            drive = syn.weight / max(0.75, caution_factor)
            spike = go_neuron.step(drive, ts)
            potentials["go_habit"] = round(spike.strength if spike.fired else go_neuron.v, 4)
            if spike.fired:
                habit_action = syn.action_id
                habit_params = dict(syn.params) if syn.params else None
                habit_conf = min(0.96, 0.72 + 0.06 * min(syn.streak, 4))

        return ReflexDecision(
            vetoed_actions=frozenset(vetoed),
            habit_action=habit_action,
            habit_params=habit_params,
            habit_confidence=round(habit_conf, 4),
            firing_potentials=potentials or None,
        )

    def reset(self, *, retain_knowledge: bool = True) -> None:
        """Reset transient neuron potentials; optionally wipe learned Go/No-Go weights."""
        if not retain_knowledge:
            self._nogo_neurons.clear()
            self._lifted_nogo.clear()
            self._go_synapses.clear()
            self._go_neurons.clear()
            return
        for _, neuron in self._nogo_neurons.values():
            neuron.reset_state()
        for neuron in self._go_neurons.values():
            neuron.reset_state()
