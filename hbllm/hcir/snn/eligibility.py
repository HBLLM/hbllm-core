"""Continuous-Time Spiking Eligibility Traces for Delayed Causal Discovery.

Implements Layer-0 / Layer-2 temporal credit assignment across arbitrary
action-effect lags (in discrete steps or wall-clock seconds) and promotes
repeated delayed coincidences into ``TransitionKnowledgeBase`` causal rules.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any

try:
    from hbllm_compute import snn_eligibility_step_simd as _RUST_ELIGIBILITY_STEP
except ImportError:
    _RUST_ELIGIBILITY_STEP = None


_MAX_WITNESSES_PER_PAIR = 64


@dataclass(frozen=True)
class DelayedCausalCandidate:
    """Scored action-to-effect attribution across a variable temporal delay."""

    action_key: str
    effect_signature: str
    trace_strength: float
    lag_steps: int
    lag_seconds: float
    coincidences: int
    confidence: float


@dataclass
class _TraceEntry:
    action_key: str
    strength: float
    last_step: int
    last_timestamp: float


def _python_eligibility_step(
    traces: list[float],
    dt: float,
    tau: float,
    fired_indices: list[int],
    spike_gain: float,
    prune_floor: float,
) -> list[float]:
    decay = math.exp(-max(0.0, dt) / max(1e-6, tau))
    out = [float(val) * decay for val in traces]
    for idx in fired_indices:
        if 0 <= idx < len(out):
            out[idx] = max(0.0, min(4.0, out[idx] + spike_gain))
    return [0.0 if val < prune_floor else val for val in out]


class SpikingEligibilityTracker:
    """Maintains decaying spiking eligibility traces over recent motor/symbol events."""

    def __init__(
        self,
        *,
        max_traces: int = 64,
        max_coincidences: int = 1024,
        tau_steps: float = 3.0,
        tau_sec: float = 3.0,
        prune_floor: float = 0.05,
    ) -> None:
        self._max_traces = max(1, int(max_traces))
        self._max_coincidences = max(1, int(max_coincidences))
        self._tau_steps = max(0.1, float(tau_steps))
        self._tau_sec = max(0.1, float(tau_sec))
        self._prune_floor = max(0.0, float(prune_floor))
        self._traces: dict[str, _TraceEntry] = {}
        self._coincidences: dict[tuple[str, str], tuple[int, float]] = {}
        self._seen_events: deque[tuple[str, str]] = deque(maxlen=max(64, self._max_coincidences))
        self._seen_event_set: set[tuple[str, str]] = set()
        self._pair_witnesses: dict[tuple[str, str], set[Any]] = {}
        self._pair_witness_order: dict[tuple[str, str], deque[Any]] = {}
        self._episode_epoch: int = 0
        self._last_step: int | None = None
        self._last_timestamp: float | None = None

    def _advance_all(self, *, step: int | None, timestamp: float | None) -> tuple[int, float]:
        cur_step = (
            step
            if step is not None
            else ((self._last_step + 1) if self._last_step is not None else 0)
        )
        cur_ts = (
            timestamp
            if timestamp is not None
            else (float(cur_step) if self._last_timestamp is None else self._last_timestamp)
        )
        if not self._traces:
            self._last_step = cur_step
            self._last_timestamp = cur_ts
            return cur_step, cur_ts

        if timestamp is not None and self._last_timestamp is not None and step is None:
            dt = max(0.0, cur_ts - self._last_timestamp)
            tau = self._tau_sec
        else:
            dt = float(max(0, cur_step - self._last_step)) if self._last_step is not None else 1.0
            tau = self._tau_steps

        keys = list(self._traces.keys())
        vals = [self._traces[k].strength for k in keys]
        if _RUST_ELIGIBILITY_STEP is not None:
            decayed = _RUST_ELIGIBILITY_STEP(
                vals, float(dt), float(tau), [], 0.0, self._prune_floor
            )
        else:
            decayed = _python_eligibility_step(
                vals, float(dt), float(tau), [], 0.0, self._prune_floor
            )

        for k, val in zip(keys, decayed):
            if val <= 0.0:
                del self._traces[k]
            else:
                self._traces[k].strength = float(val)

        self._last_step = cur_step
        self._last_timestamp = cur_ts
        return cur_step, cur_ts

    def record_action(
        self,
        action_key: str,
        *,
        step: int | None = None,
        timestamp: float | None = None,
        gain: float = 1.0,
    ) -> None:
        """Advance existing traces and inject an eligibility spike for ``action_key``."""
        cur_step, cur_ts = self._advance_all(step=step, timestamp=timestamp)
        clean_key = str(action_key)
        entry = self._traces.get(clean_key)
        if entry is None:
            if len(self._traces) >= self._max_traces:
                weakest = min(self._traces, key=lambda k: self._traces[k].strength)
                del self._traces[weakest]
            self._traces[clean_key] = _TraceEntry(
                action_key=clean_key,
                strength=max(0.0, min(4.0, float(gain))),
                last_step=cur_step,
                last_timestamp=cur_ts,
            )
        else:
            entry.strength = max(0.0, min(4.0, entry.strength + float(gain)))
            entry.last_step = cur_step
            entry.last_timestamp = cur_ts

    def attribute_effect(
        self,
        effect_signature: str,
        *,
        step: int | None = None,
        timestamp: float | None = None,
        min_trace: float = 0.25,
        promote_coincidences: int = 2,
        transition_kb: Any | None = None,
        event_id: str | None = None,
        episode_id: str | None = None,
    ) -> list[DelayedCausalCandidate]:
        """Attribute an observed effect across currently active eligibility traces."""
        cur_step, cur_ts = self._advance_all(step=step, timestamp=timestamp)
        if event_id is not None:
            ev_key = (str(event_id), str(effect_signature))
            if ev_key in self._seen_event_set:
                return []
            if len(self._seen_events) == self._seen_events.maxlen:
                evicted = self._seen_events.popleft()
                self._seen_event_set.discard(evicted)
            self._seen_events.append(ev_key)
            self._seen_event_set.add(ev_key)

        witness_key = (
            f"ep:{episode_id}"
            if episode_id is not None
            else f"epoch:{self._episode_epoch}:step:{cur_step}"
        )
        candidates: list[DelayedCausalCandidate] = []
        for entry in self._traces.values():
            if entry.strength < min_trace:
                continue
            pair = (entry.action_key, effect_signature)
            witnesses = self._pair_witnesses.get(pair)
            w_order = self._pair_witness_order.get(pair)
            if witnesses is None or w_order is None:
                if len(self._coincidences) >= self._max_coincidences:
                    oldest_pair = next(iter(self._coincidences))
                    self._coincidences.pop(oldest_pair, None)
                    self._pair_witnesses.pop(oldest_pair, None)
                    self._pair_witness_order.pop(oldest_pair, None)
                witnesses = set()
                w_order = deque()
                self._pair_witnesses[pair] = witnesses
                self._pair_witness_order[pair] = w_order
            is_new_witness = witness_key not in witnesses
            if not is_new_witness:
                # Duplicate call for the same episode/step witness does not inflate support.
                prev_n, prev_mean = self._coincidences.get(pair, (len(witnesses), entry.strength))
                new_n, new_mean = prev_n, prev_mean
            else:
                if len(w_order) >= _MAX_WITNESSES_PER_PAIR:
                    evicted_w = w_order.popleft()
                    witnesses.discard(evicted_w)
                witnesses.add(witness_key)
                w_order.append(witness_key)
                prev_n, prev_mean = self._coincidences.get(pair, (0, 0.0))
                new_n = prev_n + 1
                new_mean = ((prev_mean * prev_n) + entry.strength) / new_n
                self._coincidences[pair] = (new_n, new_mean)

            conf = max(0.05, min(0.98, 1.0 - math.exp(-0.75 * new_mean * min(new_n, 4))))
            lag_steps = max(0, cur_step - entry.last_step)
            lag_seconds = max(0.0, cur_ts - entry.last_timestamp)
            cand = DelayedCausalCandidate(
                action_key=entry.action_key,
                effect_signature=effect_signature,
                trace_strength=round(entry.strength, 4),
                lag_steps=lag_steps,
                lag_seconds=round(lag_seconds, 4),
                coincidences=new_n,
                confidence=round(conf, 4),
            )
            candidates.append(cand)
            distinct_episodes = len({str(w).split(":step:", 1)[0] for w in witnesses})
            if (
                is_new_witness
                and new_n >= promote_coincidences
                and distinct_episodes >= promote_coincidences
                and transition_kb is not None
            ):
                transition_kb.record_causal_rule(
                    entry.action_key,
                    effect_signature,
                    evidence="snn_eligibility_trace",
                    confidence=conf,
                )

        candidates.sort(key=lambda c: (-c.trace_strength, c.lag_steps, c.action_key))
        return candidates

    def active_traces(self) -> dict[str, float]:
        """Return snapshot of currently active trace strengths keyed by action."""
        return {k: round(v.strength, 4) for k, v in self._traces.items()}

    def reset(self, *, retain_coincidences: bool = True) -> None:
        """Clear transient eligibility traces on episode boundary."""
        self._traces.clear()
        self._last_step = None
        self._last_timestamp = None
        self._episode_epoch += 1
        if not retain_coincidences:
            self._coincidences.clear()
            self._pair_witnesses.clear()
            self._pair_witness_order.clear()
            self._seen_events.clear()
            self._seen_event_set.clear()
