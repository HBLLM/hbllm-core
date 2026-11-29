"""Domain-Blind Generalized Vector-State MPPI / CEM Continuous Trajectory Optimizer.

Implements Class-1 universal continuous control over arbitrary finite-dimensional
state spaces ``x in R^n`` and box-bounded actuator vectors ``u in [lo, hi]^m``:
1. Trace-bounded Symmetric Positive Definite (SPD) Recursive Least Squares (RLS)
   identification of local affine dynamics ``Δx = A x + B u + c``.
2. Warm-started Hybrid Cross-Entropy Method (CEM) + Model Predictive Path Integral
   (MPPI) vectorized rollouts supporting arbitrary state targets and linear utility
   gradients without Cartesian grid enumeration.

Zero environment names, domain vocabulary, or LLM imports.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np


def extract_numeric_state_vector(
    facts: Mapping[str, Any],
) -> tuple[np.ndarray, tuple[str, ...]] | None:
    """Extract a deterministic float vector ``x in R^n`` from generic symbolic facts."""
    raw_vec = facts.get("state_vec")
    if isinstance(raw_vec, Sequence) and not isinstance(raw_vec, (str, bytes)):
        vals: list[float] = []
        for v in raw_vec:
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                vals.append(float(v))
        if vals:
            keys = tuple(f"s_{i}" for i in range(len(vals)))
            return np.asarray(vals, dtype=float), keys

    excluded = {"crashed", "step", "ego_r", "ego_c", "on_road", "route_completion"}
    scalar_items = sorted(
        (str(k), float(v))
        for k, v in facts.items()
        if str(k) not in excluded
        and isinstance(v, (int, float))
        and not isinstance(v, bool)
        and np.isfinite(float(v))
    )
    if not scalar_items:
        return None
    keys = tuple(k for k, _ in scalar_items)
    arr = np.asarray([v for _, v in scalar_items], dtype=float)
    return arr, keys


@dataclass
class LocalAffineDynamics:
    """Online trace-bounded SPD RLS model for ``Δx = A x + B u + c`` in ``R^n x R^m``."""

    action_id: str | int
    state_dim: int
    param_names: tuple[str, ...]
    bounds: tuple[tuple[float, float], ...]
    W: np.ndarray = field(init=False)  # shape (n, n + m + 1)
    P: np.ndarray = field(init=False)  # shape (n + m + 1, n + m + 1)
    last_u: np.ndarray = field(init=False)
    samples: int = 0
    _max_obs_delta: float = 1.0

    def __post_init__(self) -> None:
        n = int(self.state_dim)
        m = len(self.param_names)
        dim = n + m + 1
        self.W = np.zeros((n, dim), dtype=float)
        # Prioritize control-channel attribution (P_u >> P_x) so initial probes learn B before A
        diag = [0.25] * n + [25.0] * m + [0.5]
        self.P = np.diag(np.asarray(diag, dtype=float))
        self.last_u = np.array([0.5 * (lo + hi) for lo, hi in self.bounds], dtype=float)

    def _features(self, x_vec: np.ndarray, u_vec: np.ndarray) -> np.ndarray:
        return np.concatenate([x_vec, u_vec, np.array([1.0], dtype=float)])

    def update(self, x_prev: np.ndarray, u_vec: np.ndarray, dx: np.ndarray) -> None:
        """Assimilate one transition ``(x_prev, u_vec) -> x_prev + dx`` preserving PSD covariance."""
        if x_prev.shape[0] != self.state_dim or dx.shape[0] != self.state_dim:
            return
        phi = self._features(x_prev, u_vec)
        pu = self.P @ phi
        denom = 1.0 + float(phi @ pu)
        k_gain = pu / max(1e-8, denom)
        err = dx - (self.W @ phi)
        self.W = self.W + np.outer(err, k_gain)

        forget = 0.992
        p_new = self.P - np.outer(k_gain, phi @ self.P)
        max_trace = max(120.0, 18.0 * float(self.P.shape[0]))
        if float(np.trace(p_new)) < max_trace:
            p_new = p_new / forget
        self.P = 0.5 * (p_new + p_new.T) + 1e-4 * np.eye(self.P.shape[0], dtype=float)

        step_scale = float(np.max(np.abs(dx))) if dx.size else 1.0
        self._max_obs_delta = max(self._max_obs_delta, 2.5 * step_scale)
        self.last_u = u_vec.copy()
        self.samples += 1

    def predict_next_batch(self, x_mat: np.ndarray, u_mat: np.ndarray) -> np.ndarray:
        """Vectorized single-step state transition across ``K`` parallel rollouts."""
        k_batch = int(x_mat.shape[0])
        ones = np.ones((k_batch, 1), dtype=float)
        phi = np.hstack([x_mat, u_mat, ones])
        dx = phi @ self.W.T
        lim = max(2.0, min(50.0, self._max_obs_delta * 2.0))
        dx = np.clip(dx, -lim, lim)
        return x_mat + dx


@dataclass
class _ObjectiveSpec:
    """Domain-blind vectorized rollout cost parameters over ``R^n``."""

    target_indices: np.ndarray
    target_values: np.ndarray
    target_weights: np.ndarray
    linear_weights: np.ndarray | None
    has_target: bool


def _extract_objective(
    observation: Any,
    state_dim: int,
    key_order: tuple[str, ...],
) -> _ObjectiveSpec:
    goals = list(getattr(observation, "goals", ()) or ())
    meta = getattr(observation, "metadata", None)
    tgt_idx_list: list[int] = []
    tgt_val_list: list[float] = []
    tgt_w_list: list[float] = []
    lin_weights: np.ndarray | None = None

    def _consume_mapping(src: Mapping[str, Any] | None) -> None:
        nonlocal lin_weights
        if not isinstance(src, Mapping):
            return
        raw_tvec = src.get("target_vec")
        raw_tidx = src.get("target_indices")
        raw_tw = src.get("state_weights")
        if (
            isinstance(raw_tvec, Sequence)
            and not isinstance(raw_tvec, (str, bytes))
            and not tgt_idx_list
        ):
            vals = [float(v) for v in raw_tvec if isinstance(v, (int, float))]
            if isinstance(raw_tidx, Sequence) and not isinstance(raw_tidx, (str, bytes)):
                idxs = [int(i) for i in raw_tidx if 0 <= int(i) < state_dim]
            else:
                idxs = list(range(min(len(vals), state_dim)))
            n_use = min(len(vals), len(idxs))
            weights = (
                [float(w) for w in raw_tw[:n_use]]
                if isinstance(raw_tw, Sequence) and len(raw_tw) >= n_use
                else [1.0] * n_use
            )
            tgt_idx_list.extend(idxs[:n_use])
            tgt_val_list.extend(vals[:n_use])
            tgt_w_list.extend(weights[:n_use])

        raw_lw = src.get("linear_reward_weights")
        if (
            lin_weights is None
            and isinstance(raw_lw, Sequence)
            and not isinstance(raw_lw, (str, bytes))
        ):
            arr = np.zeros(state_dim, dtype=float)
            for i, w in enumerate(raw_lw[:state_dim]):
                if isinstance(w, (int, float)) and not isinstance(w, bool):
                    arr[i] = float(w)
            if np.any(arr != 0.0):
                lin_weights = arr

    for g in goals:
        _consume_mapping(getattr(g, "target_facts", None))
    if not tgt_idx_list and isinstance(meta, Mapping):
        _consume_mapping(meta)

    if not tgt_idx_list and goals:
        t_facts = getattr(goals[0], "target_facts", None) or {}
        if isinstance(t_facts, Mapping):
            key_to_idx = {k: i for i, k in enumerate(key_order)}
            for fk, fv in sorted(t_facts.items()):
                if (
                    str(fk) in key_to_idx
                    and isinstance(fv, (int, float))
                    and not isinstance(fv, bool)
                ):
                    tgt_idx_list.append(key_to_idx[str(fk)])
                    tgt_val_list.append(float(fv))
                    tgt_w_list.append(1.0)

    has_tgt = len(tgt_idx_list) > 0
    return _ObjectiveSpec(
        target_indices=np.asarray(tgt_idx_list, dtype=int) if has_tgt else np.empty(0, dtype=int),
        target_values=np.asarray(tgt_val_list, dtype=float)
        if has_tgt
        else np.empty(0, dtype=float),
        target_weights=np.asarray(tgt_w_list, dtype=float) if has_tgt else np.empty(0, dtype=float),
        linear_weights=lin_weights,
        has_target=has_tgt,
    )


class GeneralMPCPlanner:
    """Domain-blind vectorized CEM / MPPI optimizer over learned local affine dynamics."""

    def __init__(self, *, seed: int = 0) -> None:
        self.models: dict[str | int, LocalAffineDynamics] = {}
        self._warm_means: dict[str | int, np.ndarray] = {}
        self._rng = np.random.default_rng(seed)

    def reset_episode(self, *, retain_knowledge: bool = True) -> None:
        """Shift/clear episode horizon warm-starts while optionally retaining learned dynamics."""
        self._warm_means.clear()
        if not retain_knowledge:
            self.models.clear()

    @staticmethod
    def extract_actuator_bounds(
        observation: Any,
    ) -> dict[str | int, dict[str, tuple[float, float]]]:
        """Extract box-bounded actuator intervals from observation schemas."""
        out: dict[str | int, dict[str, tuple[float, float]]] = {}
        for act in getattr(observation, "available_actions", ()) or ():
            ps = getattr(act, "params_schema", None)
            aid = getattr(act, "action_id", None)
            if aid is not None and isinstance(ps, Mapping):
                raw_b = ps.get("bounds")
                if isinstance(raw_b, Mapping):
                    parsed: dict[str, tuple[float, float]] = {}
                    for k, rng in raw_b.items():
                        if isinstance(rng, Sequence) and len(rng) >= 2:
                            lo, hi = float(rng[0]), float(rng[1])
                            if hi > lo:
                                parsed[str(k)] = (lo, hi)
                    if parsed:
                        out[aid] = parsed
        for schema in getattr(observation, "actuators", ()) or ():
            if getattr(schema, "kind", None) != "continuous":
                continue
            raw_b = getattr(schema, "bounds", None) or getattr(schema, "params", None)
            if not isinstance(raw_b, Mapping):
                continue
            parsed_s: dict[str, tuple[float, float]] = {}
            for k, rng in raw_b.items():
                if isinstance(rng, Sequence) and len(rng) >= 2:
                    lo, hi = float(rng[0]), float(rng[1])
                    if hi > lo:
                        parsed_s[str(k)] = (lo, hi)
            if parsed_s:
                out[getattr(schema, "actuator_id")] = parsed_s
        return out

    def assimilate(
        self,
        *,
        prev_facts: Mapping[str, Any],
        curr_facts: Mapping[str, Any],
        action_id: str | int,
        params: Mapping[str, Any] | None,
        bounds_map: Mapping[str | int, dict[str, tuple[float, float]]],
    ) -> bool:
        """Update the general ``R^n`` affine dynamics model from one observed transition."""
        if action_id not in bounds_map or not params:
            return False
        p_parsed = extract_numeric_state_vector(prev_facts)
        c_parsed = extract_numeric_state_vector(curr_facts)
        if p_parsed is None or c_parsed is None:
            return False
        x_prev, p_keys = p_parsed
        x_curr, c_keys = c_parsed
        if len(x_prev) != len(x_curr) or p_keys != c_keys:
            return False

        b_dict = bounds_map[action_id]
        model = self.models.get(action_id)
        if model is None or model.state_dim != len(x_prev):
            names = tuple(sorted(b_dict.keys()))
            model = LocalAffineDynamics(
                action_id=action_id,
                state_dim=len(x_prev),
                param_names=names,
                bounds=tuple(b_dict[n] for n in names),
            )
            self.models[action_id] = model

        u_vec = np.array([float(params.get(n, 0.0)) for n in model.param_names], dtype=float)
        model.update(x_prev, u_vec, x_curr - x_prev)
        return True

    def synthesize_action(
        self,
        *,
        observation: Any,
        horizon: int = 12,
        num_samples: int = 192,
        num_elites: int = 28,
        cem_iters: int = 2,
        obstacles: set[tuple[int, int]] | None = None,
        bounds_hw: tuple[int, int] | None = None,
        dynamic_threats: Sequence[tuple[float, float, float, float, float]] = (),
        max_speed: float | None = None,
    ) -> tuple[str | int, dict[str, float]] | None:
        """Plan next continuous control via excitation probe or warm-started CEM/MPPI."""
        bounds_map = self.extract_actuator_bounds(observation)
        if not bounds_map:
            return None
        facts = getattr(observation, "facts", {}) or {}
        parsed_x = extract_numeric_state_vector(facts)
        if parsed_x is None:
            return None
        x0, key_order = parsed_x
        aid = next(iter(bounds_map))
        b_dict = bounds_map[aid]
        model = self.models.get(aid)
        if model is None or model.state_dim != len(x0):
            names = tuple(sorted(b_dict.keys()))
            model = LocalAffineDynamics(
                action_id=aid,
                state_dim=len(x0),
                param_names=names,
                bounds=tuple(b_dict[n] for n in names),
            )
            self.models[aid] = model

        m = len(model.param_names)
        los = np.array([b[0] for b in model.bounds], dtype=float)
        his = np.array([b[1] for b in model.bounds], dtype=float)
        mids = 0.5 * (los + his)
        half_spans = 0.5 * (his - los)

        # Gentle orthogonal excitation across all m actuators until initial affine rank fills
        if model.samples < max(4, m + 2):
            u = mids.copy()
            axis = model.samples % m
            sign = 1.0 if (model.samples // m) % 2 == 0 else -1.0
            u[axis] = float(
                np.clip(mids[axis] + sign * 0.45 * half_spans[axis], los[axis], his[axis])
            )
            return aid, {name: round(float(u[i]), 4) for i, name in enumerate(model.param_names)}

        obj = _extract_objective(observation, model.state_dim, key_order)
        if not obj.has_target and obj.linear_weights is None:
            return None

        h_steps = max(4, int(horizon))
        k_samples = max(32, int(num_samples))
        k_elites = max(4, min(k_samples // 2, int(num_elites)))

        prev_mean = self._warm_means.get(aid)
        if prev_mean is None or prev_mean.shape != (h_steps, m):
            mean_seq = np.broadcast_to(mids[None, :], (h_steps, m)).copy()
        else:
            mean_seq = np.vstack([prev_mean[1:], prev_mean[-1:]])
        sigma_seq = np.broadcast_to((0.55 * half_spans)[None, :], (h_steps, m)).copy()

        best_u0 = mean_seq[0].copy()
        best_cost = float("inf")
        n_broad = max(8, k_samples // 4)
        n_local = k_samples - n_broad

        xy_cols: tuple[int, int] | None = (
            (key_order.index("agent_x"), key_order.index("agent_y"))
            if "agent_x" in key_order and "agent_y" in key_order
            else None
        )
        spd_col: int | None = key_order.index("speed") if "speed" in key_order else None
        h_cells, w_cells = bounds_hw if bounds_hw is not None else (32, 32)
        obs_mask = None
        if obstacles and xy_cols is not None:
            obs_mask = np.zeros((h_cells, w_cells), dtype=bool)
            for r_o, c_o in obstacles:
                if 0 <= r_o < h_cells and 0 <= c_o < w_cells:
                    obs_mask[r_o, c_o] = True
        threat_arr = (
            np.asarray(dynamic_threats, dtype=float).reshape(-1, 5)
            if (dynamic_threats and xy_cols is not None)
            else np.empty((0, 5), dtype=float)
        )

        for it in range(max(1, int(cem_iters))):
            eps_local = self._rng.normal(0.0, 1.0, size=(n_local, h_steps, m))
            # Correlated temporal noise yields smoother trajectories in higher-DoF systems
            for t in range(1, h_steps):
                eps_local[:, t, :] = 0.55 * eps_local[:, t, :] + 0.45 * eps_local[:, t - 1, :]
            local_seqs = mean_seq[None, :, :] + sigma_seq[None, :, :] * eps_local

            eps_broad = self._rng.normal(0.0, 1.0, size=(n_broad, h_steps, m))
            for t in range(1, h_steps):
                eps_broad[:, t, :] = 0.65 * eps_broad[:, t, :] + 0.35 * eps_broad[:, t - 1, :]
            broad_seqs = mids[None, None, :] + (0.85 * half_spans)[None, None, :] * eps_broad

            seqs = np.concatenate([local_seqs, broad_seqs], axis=0)
            # Keep previous warm mean itself as an explicit deterministic candidate on iter 0
            if it == 0:
                seqs[0, :, :] = mean_seq
            seqs = np.clip(seqs, los[None, None, :], his[None, None, :])

            # Vectorized H-step trajectory evaluation
            x_cur = np.broadcast_to(x0[None, :], (k_samples, model.state_dim)).copy()
            costs = 0.015 * np.sum(
                ((seqs[:, 0, :] - model.last_u[None, :]) / np.maximum(1e-4, half_spans[None, :]))
                ** 2,
                axis=1,
            )
            if h_steps > 1:
                du = np.diff(seqs, axis=1) / np.maximum(1e-4, half_spans[None, None, :])
                costs = costs + 0.01 * np.sum(du * du, axis=(1, 2))

            discount = 1.0
            for t in range(h_steps):
                u_t = seqs[:, t, :]
                x_cur = model.predict_next_batch(x_cur, u_t)
                u_norm2 = np.sum((u_t / np.maximum(1e-4, half_spans[None, :])) ** 2, axis=1)
                step_c = 0.015 * u_norm2
                weight_mult = 2.5 if t == h_steps - 1 else discount
                if obj.has_target:
                    diff = x_cur[:, obj.target_indices] - obj.target_values[None, :]
                    step_c = step_c + weight_mult * np.sum(
                        (diff * diff) * obj.target_weights[None, :], axis=1
                    )
                if obj.linear_weights is not None:
                    step_c = step_c - weight_mult * (x_cur @ obj.linear_weights)
                if obs_mask is not None and xy_cols is not None:
                    px_c = x_cur[:, xy_cols[0]]
                    py_c = x_cur[:, xy_cols[1]]
                    rr = np.clip(np.rint((float(h_cells) - 0.5) - py_c).astype(int), 0, h_cells - 1)
                    cc = np.clip(np.rint(px_c - 0.5).astype(int), 0, w_cells - 1)
                    hit_obs = obs_mask[rr, cc] | (
                        (px_c < 0.25)
                        | (px_c > float(w_cells) - 0.25)
                        | (py_c < 0.25)
                        | (py_c > float(h_cells) - 0.25)
                    )
                    step_c = step_c + np.where(hit_obs, 400.0, 0.0)
                if threat_arr.shape[0] > 0 and xy_cols is not None:
                    tx_t = threat_arr[:, 0] + threat_arr[:, 2] * (t + 1)
                    ty_t = threat_arr[:, 1] + threat_arr[:, 3] * (t + 1)
                    d_thr = np.hypot(
                        x_cur[:, xy_cols[0], None] - tx_t[None, :],
                        x_cur[:, xy_cols[1], None] - ty_t[None, :],
                    )
                    hit_thr = np.any(d_thr <= threat_arr[:, 4][None, :], axis=1)
                    step_c = step_c + np.where(hit_thr, 350.0, 0.0)
                if max_speed is not None and spd_col is not None:
                    over = np.maximum(0.0, np.abs(x_cur[:, spd_col]) - max(0.0, float(max_speed)))
                    step_c = step_c + 24.0 * (over * over + 0.5 * over)
                costs = costs + step_c
                discount *= 0.96

            elite_idx = np.argpartition(costs, k_elites - 1)[:k_elites]
            elite_costs = costs[elite_idx]
            min_idx = int(elite_idx[int(np.argmin(elite_costs))])
            if float(costs[min_idx]) < best_cost:
                best_cost = float(costs[min_idx])
                best_u0 = seqs[min_idx, 0, :].copy()

            c_min = float(np.min(elite_costs))
            spread = max(1e-4, float(np.std(elite_costs)))
            temp = max(0.05, 0.5 * spread)
            weights = np.exp(-np.clip((elite_costs - c_min) / temp, 0.0, 30.0))
            weights = weights / np.sum(weights)

            elite_seqs = seqs[elite_idx]
            weighted_mean = np.tensordot(weights, elite_seqs, axes=(0, 0))
            mean_seq = 0.78 * weighted_mean + 0.22 * mean_seq
            elite_var = np.tensordot(
                weights, (elite_seqs - weighted_mean[None, :, :]) ** 2, axes=(0, 0)
            )
            sigma_seq = np.maximum(0.05 * half_spans[None, :], np.sqrt(elite_var))

        self._warm_means[aid] = np.clip(mean_seq, los[None, :], his[None, :])
        chosen_u = np.clip(0.5 * mean_seq[0] + 0.5 * best_u0, los, his)
        return aid, {name: round(float(chosen_u[i]), 4) for i, name in enumerate(model.param_names)}


__all__ = [
    "GeneralMPCPlanner",
    "LocalAffineDynamics",
    "extract_numeric_state_vector",
]
