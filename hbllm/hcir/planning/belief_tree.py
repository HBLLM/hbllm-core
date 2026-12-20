"""Domain-Blind Belief-Space POMCP/MCTS Planner & Bayesian Theory-of-Mind Intent Predictor.

Implements Class-3 universal stochastic, partially observable (POMDP), and
interactive multi-agent planning per ``priors.md`` §2.3.2 & §2.5:
1. ``StochasticTransitionModel``: empirical Dirichlet outcome distributions over
   non-deterministic transitions ``P(s', r, terminal | s, a)``.
2. ``BeliefTreePlanner``: Sparse UCB1 Monte-Carlo Tree Search (POMCP-style belief
   rollouts) handling stochasticity and hidden-state uncertainty cleanly.
3. ``InteractiveAgentPredictor``: Bayesian Theory-of-Mind intention & acceleration
   estimator (``priors.md`` §2.3.2) predicting whether other moving agents converge,
   yield, or maintain momentum.

Zero environment names, domain vocabulary, or LLM imports.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class OutcomeBucket:
    """Empirical Dirichlet transition counts for one ``(state_sig, action_key) -> next_sig``."""

    next_sig: bytes
    next_facts: dict[str, Any]
    count: int = 0
    reward_sum: float = 0.0
    success_count: int = 0
    failure_count: int = 0

    @property
    def mean_value(self) -> float:
        base = self.reward_sum / max(1, self.count)
        win_p = self.success_count / max(1, self.count)
        fail_p = self.failure_count / max(1, self.count)
        return base + 8.0 * win_p - 10.0 * fail_p


class StochasticTransitionModel:
    """Tracks empirical transition outcome distributions across stochastic/POMDP runs."""

    def __init__(
        self,
        *,
        max_states: int = 2048,
        max_outcomes_per_state: int = 32,
        max_action_priors: int = 512,
    ) -> None:
        if isinstance(max_states, bool) or int(max_states) < 1:
            raise ValueError(f"max_states must be >= 1, got {max_states!r}")
        if isinstance(max_outcomes_per_state, bool) or int(max_outcomes_per_state) < 1:
            raise ValueError(f"max_outcomes_per_state must be >= 1, got {max_outcomes_per_state!r}")
        if isinstance(max_action_priors, bool) or int(max_action_priors) < 1:
            raise ValueError(f"max_action_priors must be >= 1, got {max_action_priors!r}")
        self.max_states = int(max_states)
        self.max_outcomes_per_state = int(max_outcomes_per_state)
        self.max_action_priors = int(max_action_priors)
        self.outcomes: dict[tuple[bytes, str | int, str], dict[bytes, OutcomeBucket]] = {}
        self.action_priors: dict[tuple[str | int, str], dict[str, float]] = {}
        self.non_deterministic_count: int = 0

    def clear(self) -> None:
        self.outcomes.clear()
        self.action_priors.clear()
        self.non_deterministic_count = 0

    @property
    def is_stochastic(self) -> bool:
        return self.non_deterministic_count >= 1

    def record(
        self,
        *,
        prev_sig: bytes,
        action_id: str | int,
        pkey: str,
        curr_sig: bytes,
        curr_facts: Mapping[str, Any],
        step_reward: float,
        is_success: bool,
        is_failure: bool,
    ) -> None:
        """Record one observed empirical transition sample into Dirichlet outcome counts."""
        key = (prev_sig, action_id, pkey)
        buckets = self.outcomes.get(key)
        if buckets is None:
            if len(self.outcomes) >= self.max_states:
                self.outcomes.pop(next(iter(self.outcomes)), None)
            buckets = {}
            self.outcomes[key] = buckets

        is_new_branch = curr_sig not in buckets and len(buckets) >= 1
        b = buckets.get(curr_sig)
        if b is None:
            if len(buckets) >= self.max_outcomes_per_state:
                lowest_sig = min(buckets, key=lambda sig: buckets[sig].count)
                buckets.pop(lowest_sig, None)
            b = OutcomeBucket(
                next_sig=curr_sig,
                next_facts={
                    k: v for k, v in curr_facts.items() if isinstance(v, (int, float, bool, str))
                },
            )
            buckets[curr_sig] = b
        b.count += 1
        b.reward_sum += float(step_reward)
        if is_success:
            b.success_count += 1
        if is_failure:
            b.failure_count += 1

        if is_new_branch:
            self.non_deterministic_count += 1

        ak = (action_id, pkey)
        ap = self.action_priors.get(ak)
        if ap is None:
            if len(self.action_priors) >= self.max_action_priors:
                oldest_ak = next(iter(self.action_priors))
                self.action_priors.pop(oldest_ak, None)
            ap = {"count": 0.0, "val": 0.0, "fail": 0.0, "win": 0.0}
            self.action_priors[ak] = ap
        ap["count"] += 1.0
        ap["val"] += float(step_reward)
        if is_failure:
            ap["fail"] += 1.0
        if is_success:
            ap["win"] += 1.0

    def sample_outcome(
        self,
        state_sig: bytes,
        action_id: str | int,
        pkey: str,
        rng: np.random.Generator,
    ) -> OutcomeBucket | None:
        """Sample a transition outcome proportionally from empirical Dirichlet counts."""
        buckets = self.outcomes.get((state_sig, action_id, pkey))
        if not buckets:
            return None
        if len(buckets) == 1:
            return next(iter(buckets.values()))
        vals = list(buckets.values())
        total_w = 0.0
        for b in vals:
            total_w += b.count + 0.1
        target = float(rng.random()) * total_w
        acc = 0.0
        for b in vals:
            acc += b.count + 0.1
            if target <= acc:
                return b
        return vals[-1]

    def prior_value(self, action_id: str | int, pkey: str) -> float:
        ap = self.action_priors.get((action_id, pkey))
        if not ap or ap["count"] <= 0.0:
            return 0.0
        c = ap["count"]
        return (ap["val"] / c) + 8.0 * (ap["win"] / c) - 10.0 * (ap["fail"] / c)


@dataclass
class _TreeStats:
    visits: int = 0
    action_visits: dict[tuple[str | int, str], int] = field(default_factory=dict)
    action_values: dict[tuple[str | int, str], float] = field(default_factory=dict)


class BeliefTreePlanner:
    """Sparse UCB1 / POMCP belief-tree planner over learned stochastic distributions."""

    def __init__(self, *, seed: int = 0) -> None:
        self.model = StochasticTransitionModel()
        self._rng = np.random.default_rng(seed)

    def clear(self) -> None:
        self.model.clear()

    def plan(
        self,
        *,
        state_sig: bytes,
        candidates: Sequence[tuple[str | int, dict[str, Any] | None, str]],
        belief_particles: Sequence[bytes] = (),
        goal_evaluator: Any | None = None,
        num_simulations: int = 96,
        max_depth: int = 8,
        gamma: float = 0.92,
        uct_c: float = 1.4,
        action_priors: Mapping[tuple[str | int, str], float] | None = None,
    ) -> tuple[str | int, dict[str, Any] | None, float] | None:
        """Run UCB1 belief-tree rollouts and return `(action_id, params, confidence)`."""
        if not candidates:
            return None
        cand_list = list(candidates)
        cand_keys = [(aid, pk) for aid, _prm, pk in cand_list]
        cand_map = {(aid, pk): (aid, prm) for aid, prm, pk in cand_list}

        tree: dict[bytes, _TreeStats] = {}
        root_particles = list(belief_particles) if belief_particles else [state_sig]

        def _simulate(sig: bytes, depth: int) -> float:
            if depth >= max_depth:
                return 0.0
            node = tree.get(sig)
            if node is None:
                node = _TreeStats()
                tree[sig] = node

            # Pick untried action at this tree node first (biased by VOI priors if supplied), else UCB1
            untried = [k for k in cand_keys if node.action_visits.get(k, 0) == 0]
            if untried:
                if action_priors:
                    chosen_k = max(
                        untried,
                        key=lambda k: (float(action_priors.get(k, 0.0)), self._rng.random()),
                    )
                else:
                    pick_idx = min(len(untried) - 1, int(self._rng.random() * len(untried)))
                    chosen_k = untried[pick_idx]
            else:
                log_n = math.log(max(1, node.visits))
                best_score = -float("inf")
                chosen_k = cand_keys[0]
                for k in cand_keys:
                    nv = node.action_visits.get(k, 0)
                    q = node.action_values.get(k, 0.0)
                    prior_term = (
                        float(action_priors.get(k, 0.0)) if action_priors is not None else 0.0
                    ) / float(1 + nv)
                    ucb = q + prior_term + uct_c * math.sqrt(log_n / max(1, nv))
                    if ucb > best_score:
                        best_score = ucb
                        chosen_k = k

            aid, pk = chosen_k
            sample = self.model.sample_outcome(sig, aid, pk, self._rng)
            if sample is None:
                # Leaf prior evaluation from aggregate action statistics + world-model VOI priors
                ap_val = (
                    float(action_priors.get((aid, pk), 0.0)) if action_priors is not None else 0.0
                )
                ret = (
                    self.model.prior_value(aid, pk)
                    + ap_val
                    + (
                        0.35
                        if sig == state_sig and node.action_visits.get(chosen_k, 0) == 0
                        else 0.0
                    )
                )
            else:
                imm = sample.mean_value
                if goal_evaluator is not None and sample.next_facts:
                    try:
                        d_g = float(goal_evaluator(sample.next_facts))
                        if math.isfinite(d_g):
                            imm += max(-2.0, 1.5 / (1.0 + d_g))
                    except (TypeError, ValueError, KeyError, ZeroDivisionError):
                        continue_imm = 0.0
                        imm += continue_imm
                # Only treat a transition as terminal when every observation in this bucket terminated
                is_term = (sample.success_count + sample.failure_count) >= sample.count and (
                    sample.count > 0
                )
                future = 0.0 if is_term else _simulate(sample.next_sig, depth + 1)
                ret = imm + gamma * future

            node.visits += 1
            nv_new = node.action_visits.get(chosen_k, 0) + 1
            node.action_visits[chosen_k] = nv_new
            old_q = node.action_values.get(chosen_k, 0.0)
            node.action_values[chosen_k] = old_q + (ret - old_q) / float(nv_new)
            return ret

        # Explicit zero/negative simulation budget must be honored (never inflated to 16)
        eff_sims = int(num_simulations)
        if eff_sims <= 0:
            return None
        for sim in range(eff_sims):
            p_sig = root_particles[sim % len(root_particles)]
            _simulate(p_sig, 0)

        root_stats = tree.get(state_sig)
        if root_stats is None or not root_stats.action_visits:
            # Aggregate across belief particles if root particle itself lacked direct stats
            agg_v: dict[tuple[str | int, str], list[float]] = {}
            for p_sig in root_particles:
                st = tree.get(p_sig)
                if st is None:
                    continue
                for k, qv in st.action_values.items():
                    agg_v.setdefault(k, []).append(qv)
            if not agg_v:
                return None
            best_k = max(agg_v, key=lambda k: sum(agg_v[k]) / len(agg_v[k]))
            aid, prm = cand_map[best_k]
            return aid, prm, 0.72

        best_k = max(
            cand_keys,
            key=lambda k: (
                root_stats.action_values.get(k, -1e9),
                root_stats.action_visits.get(k, 0),
            ),
        )
        aid, prm = cand_map[best_k]
        visits = root_stats.action_visits.get(best_k, 0)
        conf = max(
            0.55, min(0.95, 0.55 + 0.4 * (visits / max(1, sum(root_stats.action_visits.values()))))
        )
        return aid, prm, conf


@dataclass
class AgentIntentEstimate:
    """Bayesian Theory-of-Mind intention estimate for one external tracked entity."""

    vel: tuple[float, float] = (0.0, 0.0)
    accel: tuple[float, float] = (0.0, 0.0)
    converging_prob: float = 0.5  # Posterior P(entity intentionally converges vs yields)
    speed_variance: float = 0.0
    observations: int = 0


class InteractiveAgentPredictor:
    """Infers external agents' acceleration and reactive convergence per ``priors.md`` §2.3.2."""

    def __init__(self) -> None:
        self.estimates: dict[int, AgentIntentEstimate] = {}

    def clear(self) -> None:
        self.estimates.clear()

    def observe(
        self,
        track_id: int,
        pos: tuple[float, float],
        vel: tuple[float, float],
        *,
        ego_pos: tuple[float, float] | None = None,
    ) -> AgentIntentEstimate:
        """Update smoothed acceleration & Bayesian converging-vs-yielding posterior."""
        est = self.estimates.get(track_id)
        if est is None:
            est = AgentIntentEstimate(vel=vel)
            self.estimates[track_id] = est
            return est

        ax = vel[0] - est.vel[0]
        ay = vel[1] - est.vel[1]
        alpha = 0.45
        new_ax = (1.0 - alpha) * est.accel[0] + alpha * ax
        new_ay = (1.0 - alpha) * est.accel[1] + alpha * ay
        spd_dv = math.hypot(ax, ay)
        est.speed_variance = (1.0 - alpha) * est.speed_variance + alpha * (spd_dv * spd_dv)

        if ego_pos is not None:
            rx = ego_pos[0] - pos[0]
            ry = ego_pos[1] - pos[1]
            dist = math.hypot(rx, ry)
            if dist > 1e-4:
                # Cosine similarity between entity velocity/accel and vector toward ego
                cos_v = (vel[0] * rx + vel[1] * ry) / max(1e-4, math.hypot(vel[0], vel[1]) * dist)
                cos_a = (new_ax * rx + new_ay * ry) / max(1e-4, math.hypot(new_ax, new_ay) * dist)
                evidence = 0.5 + 0.35 * max(-1.0, min(1.0, 0.7 * cos_v + 0.3 * cos_a))
                est.converging_prob = (1.0 - 0.35) * est.converging_prob + 0.35 * evidence

        est.vel = vel
        est.accel = (new_ax, new_ay)
        est.observations += 1
        return est

    def project_threat(
        self,
        track_id: int,
        x: float,
        y: float,
        vx: float,
        vy: float,
        base_radius: float,
    ) -> tuple[float, float, float, float, float]:
        """Return ToM-adjusted threat `(x, y, vx_eff, vy_eff, inflated_radius)`."""
        est = self.estimates.get(track_id)
        if est is None or est.observations < 2:
            return (x, y, vx, vy, base_radius)
        # Include bounded half-step acceleration and expand uncertainty radius by intent spread
        ax = max(-0.4, min(0.4, est.accel[0]))
        ay = max(-0.4, min(0.4, est.accel[1]))
        scale = 0.5 + 0.7 * est.converging_prob
        vx_eff = vx + 0.5 * scale * ax
        vy_eff = vy + 0.5 * scale * ay
        rad_eff = base_radius + min(
            0.65, 0.3 * math.sqrt(est.speed_variance) + 0.25 * est.converging_prob
        )
        return (x, y, vx_eff, vy_eff, rad_eff)


__all__ = [
    "AgentIntentEstimate",
    "BeliefTreePlanner",
    "InteractiveAgentPredictor",
    "OutcomeBucket",
    "StochasticTransitionModel",
]
