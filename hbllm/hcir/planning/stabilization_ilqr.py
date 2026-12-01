"""Domain-Blind Iterative LQR (iLQR) Feedback Controller & 3D SE(3) Kinematics.

Implements Class-2 universal feedback stabilization and 3D rigid-body spatial control:
1. ``extract_se3_pose`` & ``rotation_matrix_zyx``: yaw-pitch-roll SE(3) frame transform
   per ``priors.md`` §2.2 (Manifold & coordinate-invariant kinematics).
2. ``SE3AffineDynamics``: body-frame SE(3) + generalized ``R^n`` trace-bounded SPD RLS
   dynamics identification (rotates world translations into body coordinates).
3. ``IterativeLQRPlanner``: finite-horizon Riccati backward pass computing time-varying
   feedback gains ``K_t`` + feedforward corrections ``k_t`` with box-clamped line search.

Zero environment names, domain vocabulary, or LLM imports.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from hbllm.hcir.planning.general_mpc import (
    GeneralMPCPlanner,
    LocalAffineDynamics,
    _extract_objective,
    extract_numeric_state_vector,
)
from hbllm.hcir.planning.spatiotemporal import wrap_angle_rad


def rotation_matrix_zyx(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Return 3x3 body-to-world rotation matrix ``R_z(yaw) R_y(pitch) R_x(roll)``."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=float,
    )


def extract_se3_pose(
    facts: Mapping[str, Any],
) -> tuple[float, float, float, float, float, float, tuple[float, float, float]] | None:
    """Extract ``(x, y, z, roll, pitch, yaw, (vx, vy, vz))`` if 3D pose keys exist."""
    ax = facts.get("agent_x")
    ay = facts.get("agent_y")
    az = facts.get("agent_z")
    if not (
        isinstance(ax, (int, float))
        and not isinstance(ax, bool)
        and isinstance(ay, (int, float))
        and not isinstance(ay, bool)
        and isinstance(az, (int, float))
        and not isinstance(az, bool)
    ):
        return None
    roll = 0.0
    pitch = 0.0
    yaw = 0.0
    for k in ("agent_roll", "roll"):
        v = facts.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            roll = wrap_angle_rad(float(v))
            break
    for k in ("agent_pitch", "pitch"):
        v = facts.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            pitch = wrap_angle_rad(float(v))
            break
    for k in ("agent_yaw", "yaw", "agent_theta", "theta", "heading"):
        v = facts.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            yaw = wrap_angle_rad(float(v))
            break
    vx = float(facts.get("agent_vx", facts.get("vx", 0.0)) or 0.0)
    vy = float(facts.get("agent_vy", facts.get("vy", 0.0)) or 0.0)
    vz = float(facts.get("agent_vz", facts.get("vz", 0.0)) or 0.0)
    return float(ax), float(ay), float(az), roll, pitch, yaw, (vx, vy, vz)


@dataclass
class SE3BodyDynamics:
    """Yaw-invariant 9-state local affine dynamics for 3D SE(3) rigid bodies.

    State vector in local error/body frame (dim 9):
      ``[dx_b, dy_b, dz_b, vx_b, vy_b, vz_b, roll, pitch, yaw_err]``
    where ``[dx_b, dy_b, dz_b]`` and ``[vx_b, vy_b, vz_b]`` are rotated by ``R_z(-yaw)``
    so learned pitch/roll thrust dynamics transfer seamlessly across arbitrary 3D headings.
    """

    action_id: str | int
    param_names: tuple[str, ...]
    bounds: tuple[tuple[float, float], ...]
    dynamics: LocalAffineDynamics = field(init=False)

    def __post_init__(self) -> None:
        self.dynamics = LocalAffineDynamics(
            action_id=self.action_id,
            state_dim=9,
            param_names=self.param_names,
            bounds=self.bounds,
        )

    @property
    def samples(self) -> int:
        return self.dynamics.samples

    @property
    def last_u(self) -> np.ndarray:
        return self.dynamics.last_u

    @staticmethod
    def _rotate_xy(x: float, y: float, yaw: float) -> tuple[float, float]:
        cy, sy = math.cos(yaw), math.sin(yaw)
        return x * cy + y * sy, -x * sy + y * cy

    def to_local_state(
        self,
        pose: tuple[float, float, float, float, float, float, tuple[float, float, float]],
        goal_xyz: tuple[float, float, float],
        goal_yaw: float,
    ) -> np.ndarray:
        """Express 3D pose + velocity in horizontal yaw-aligned goal-relative error coordinates."""
        px, py, pz, roll, pitch, yaw, (vx, vy, vz) = pose
        ex_w, ey_w, ez_w = px - goal_xyz[0], py - goal_xyz[1], pz - goal_xyz[2]
        ex_b, ey_b = self._rotate_xy(ex_w, ey_w, yaw)
        vx_b, vy_b = self._rotate_xy(vx, vy, yaw)
        yaw_err = wrap_angle_rad(yaw - goal_yaw)
        return np.array([ex_b, ey_b, ez_w, vx_b, vy_b, vz, roll, pitch, yaw_err], dtype=float)

    def update_from_poses(
        self,
        prev_pose: tuple[float, float, float, float, float, float, tuple[float, float, float]],
        curr_pose: tuple[float, float, float, float, float, float, tuple[float, float, float]],
        u_vec: np.ndarray,
    ) -> None:
        """Assimilate body-rotated SE(3) step transition into ``LocalAffineDynamics``."""
        px, py, pz, p_r, p_p, p_y, (pvx, pvy, pvz) = prev_pose
        cx, cy, cz, c_r, c_p, c_y, (cvx, cvy, cvz) = curr_pose
        mid_y = wrap_angle_rad(p_y + 0.5 * wrap_angle_rad(c_y - p_y))
        dp_x, dp_y = self._rotate_xy(cx - px, cy - py, mid_y)
        dp_z = cz - pz
        pvx_b, pvy_b = self._rotate_xy(pvx, pvy, p_y)
        cvx_b, cvy_b = self._rotate_xy(cvx, cvy, c_y)

        x_prev = np.array([0.0, 0.0, 0.0, pvx_b, pvy_b, pvz, p_r, p_p, 0.0], dtype=float)
        dx = np.array(
            [
                dp_x,
                dp_y,
                dp_z,
                cvx_b - pvx_b,
                cvy_b - pvy_b,
                cvz - pvz,
                wrap_angle_rad(c_r - p_r),
                wrap_angle_rad(c_p - p_p),
                wrap_angle_rad(c_y - p_y),
            ],
            dtype=float,
        )
        self.dynamics.update(x_prev, u_vec, dx)


def _solve_ilqr(
    F_x: np.ndarray,
    F_u: np.ndarray,
    f_c: np.ndarray,
    x0: np.ndarray,
    x_ref: np.ndarray,
    Q: np.ndarray,
    Q_f: np.ndarray,
    R: np.ndarray,
    q_lin: np.ndarray,
    los: np.ndarray,
    his: np.ndarray,
    u_init: np.ndarray,
    *,
    iters: int = 4,
) -> np.ndarray:
    """Solve finite-horizon box-constrained iLQR around learned affine transition `(F_x, F_u, f_c)`."""
    h_steps, m = u_init.shape
    n = x0.shape[0]
    u_seq = np.clip(u_init.copy(), los[None, :], his[None, :])

    def _rollout(u_s: np.ndarray) -> tuple[np.ndarray, float]:
        xs = np.empty((h_steps + 1, n), dtype=float)
        xs[0] = x0
        cost = 0.0
        for t in range(h_steps):
            dx = xs[t] - x_ref
            du = u_s[t]
            cost += 0.5 * float(dx @ (Q @ dx)) + float(q_lin @ xs[t]) + 0.5 * float(du @ (R @ du))
            xs[t + 1] = (F_x @ xs[t]) + (F_u @ du) + f_c
        dxf = xs[h_steps] - x_ref
        cost += 0.5 * float(dxf @ (Q_f @ dxf)) + float(q_lin @ xs[h_steps])
        return xs, cost

    x_seq, total_cost = _rollout(u_seq)
    mu = 1e-2

    for _ in range(max(1, int(iters))):
        dxf = x_seq[h_steps] - x_ref
        v_x = Q_f @ dxf + q_lin
        v_xx = Q_f.copy()

        ks = np.zeros((h_steps, m), dtype=float)
        Ks = np.zeros((h_steps, m, n), dtype=float)
        reg_eye = np.eye(m, dtype=float)
        ok_backward = True

        for t in range(h_steps - 1, -1, -1):
            dx = x_seq[t] - x_ref
            l_x = Q @ dx + q_lin
            l_u = R @ u_seq[t]
            q_x = l_x + F_x.T @ v_x
            q_u = l_u + F_u.T @ v_x
            q_xx = Q + F_x.T @ v_xx @ F_x
            q_uu = R + F_u.T @ v_xx @ F_u + mu * reg_eye
            q_ux = F_u.T @ v_xx @ F_x
            try:
                q_uu_inv = np.linalg.inv(q_uu)
            except np.linalg.LinAlgError:
                ok_backward = False
                break
            k_t = -q_uu_inv @ q_u
            K_t = -q_uu_inv @ q_ux
            ks[t] = k_t
            Ks[t] = K_t

            v_x = q_x + K_t.T @ q_uu @ k_t + K_t.T @ q_u + q_ux.T @ k_t
            v_xx = 0.5 * (
                (q_xx + K_t.T @ q_uu @ K_t + K_t.T @ q_ux + q_ux.T @ K_t)
                + (q_xx + K_t.T @ q_uu @ K_t + K_t.T @ q_ux + q_ux.T @ K_t).T
            )

        if not ok_backward:
            mu = min(1e4, mu * 10.0)
            continue

        accepted = False
        for alpha in (1.0, 0.5, 0.25, 0.1):
            u_cand = np.empty_like(u_seq)
            x_cur = x0.copy()
            for t in range(h_steps):
                du_step = alpha * ks[t] + Ks[t] @ (x_cur - x_seq[t])
                u_cand[t] = np.clip(u_seq[t] + du_step, los, his)
                x_cur = (F_x @ x_cur) + (F_u @ u_cand[t]) + f_c
            x_cand, c_cand = _rollout(u_cand)
            if c_cand < total_cost - 1e-9:
                u_seq = u_cand
                x_seq = x_cand
                total_cost = c_cand
                mu = max(1e-4, mu * 0.5)
                accepted = True
                break
        if not accepted:
            mu = min(1e4, mu * 4.0)
            if mu >= 1e3:
                break

    return u_seq


class IterativeLQRPlanner:
    """Feedback Riccati iLQR controller for unstable balancing & 3D SE(3) rigid-body worlds."""

    def __init__(self, *, seed: int = 0) -> None:
        self.models: dict[str | int, LocalAffineDynamics] = {}
        self.se3_models: dict[str | int, SE3BodyDynamics] = {}
        self._warm_u: dict[str | int, np.ndarray] = {}
        self._rng = np.random.default_rng(seed)

    def reset_episode(self, *, retain_knowledge: bool = True) -> None:
        self._warm_u.clear()
        if not retain_knowledge:
            self.models.clear()
            self.se3_models.clear()

    def assimilate(
        self,
        *,
        prev_facts: Mapping[str, Any],
        curr_facts: Mapping[str, Any],
        action_id: str | int,
        params: Mapping[str, Any] | None,
        bounds_map: Mapping[str | int, dict[str, tuple[float, float]]],
    ) -> bool:
        """Assimilate either 3D SE(3) body-rotated step or general ``R^n`` affine dynamics."""
        if action_id not in bounds_map or not params:
            return False
        b_dict = bounds_map[action_id]
        names = tuple(sorted(b_dict.keys()))
        bounds = tuple(b_dict[n] for n in names)
        u_vec = np.array([float(params.get(n, 0.0)) for n in names], dtype=float)

        p_se3 = extract_se3_pose(prev_facts)
        c_se3 = extract_se3_pose(curr_facts)
        if p_se3 is not None and c_se3 is not None:
            m3 = self.se3_models.get(action_id)
            if m3 is None or m3.param_names != names:
                m3 = SE3BodyDynamics(action_id=action_id, param_names=names, bounds=bounds)
                self.se3_models[action_id] = m3
            m3.update_from_poses(p_se3, c_se3, u_vec)
            return True

        p_parsed = extract_numeric_state_vector(prev_facts)
        c_parsed = extract_numeric_state_vector(curr_facts)
        if p_parsed is None or c_parsed is None:
            return False
        x_prev, pk = p_parsed
        x_curr, ck = c_parsed
        if len(x_prev) != len(x_curr) or pk != ck:
            return False
        mod = self.models.get(action_id)
        if mod is None or mod.state_dim != len(x_prev) or mod.param_names != names:
            mod = LocalAffineDynamics(
                action_id=action_id,
                state_dim=len(x_prev),
                param_names=names,
                bounds=bounds,
            )
            diag = [4.0] * len(x_prev) + [25.0] * len(names) + [0.05]
            mod.P = np.diag(np.asarray(diag, dtype=float))
            self.models[action_id] = mod
        mod.update(x_prev, u_vec, x_curr - x_prev)
        return True

    def synthesize_action(
        self,
        *,
        observation: Any,
        horizon: int = 16,
    ) -> tuple[str | int, dict[str, float]] | None:
        """Compute feedback-stabilizing control action via SE(3) or ``R^n`` iLQR."""
        bounds_map = GeneralMPCPlanner.extract_actuator_bounds(observation)
        if not bounds_map:
            return None
        facts = getattr(observation, "facts", {}) or {}
        aid = next(iter(bounds_map))
        b_dict = bounds_map[aid]
        names = tuple(sorted(b_dict.keys()))
        bounds = tuple(b_dict[n] for n in names)
        los = np.array([b[0] for b in bounds], dtype=float)
        his = np.array([b[1] for b in bounds], dtype=float)
        mids = 0.5 * (los + his)
        half_spans = 0.5 * (his - los)
        m = len(names)

        # Path A: 3D SE(3) attitude/position stabilization
        se3_pose = extract_se3_pose(facts)
        if se3_pose is not None:
            m3 = self.se3_models.get(aid)
            if m3 is None or m3.param_names != names:
                m3 = SE3BodyDynamics(action_id=aid, param_names=names, bounds=bounds)
                self.se3_models[aid] = m3
            if m3.samples < max(5, m + 3):
                u = mids.copy()
                axis = m3.samples % m
                sign = 1.0 if (m3.samples // m) % 2 == 0 else -1.0
                # Gentle perturbation keeps unstable attitude crafts within linear neighborhood
                u[axis] = float(
                    np.clip(mids[axis] + sign * 0.14 * half_spans[axis], los[axis], his[axis])
                )
                return aid, {nm: round(float(u[i]), 4) for i, nm in enumerate(names)}

            gx, gy, gz = self._extract_goal_xyz(observation, facts, se3_pose[:3])
            gyaw = self._extract_goal_yaw(observation, se3_pose[5])
            x0 = m3.to_local_state(se3_pose, (gx, gy, gz), gyaw)
            x_ref = np.zeros(9, dtype=float)
            q_diag = np.array([3.5, 3.5, 6.0, 0.6, 0.6, 0.9, 1.5, 1.5, 1.0], dtype=float)
            Q = np.diag(q_diag)
            Q_f = np.diag(q_diag * 3.0)
            R = np.diag(0.05 / np.maximum(1e-3, half_spans**2))
            q_lin = np.zeros(9, dtype=float)
            dyn = m3.dynamics
        else:
            parsed_x = extract_numeric_state_vector(facts)
            if parsed_x is None:
                return None
            x0, key_order = parsed_x
            n_dim = len(x0)
            mod = self.models.get(aid)
            if mod is None or mod.state_dim != n_dim or mod.param_names != names:
                mod = LocalAffineDynamics(
                    action_id=aid, state_dim=n_dim, param_names=names, bounds=bounds
                )
                diag = [4.0] * n_dim + [25.0] * len(names) + [0.05]
                mod.P = np.diag(np.asarray(diag, dtype=float))
                self.models[aid] = mod
            if mod.samples < max(6, m + 4):
                u = mids.copy()
                axis = mod.samples % m
                sign = 1.0 if (mod.samples // m) % 2 == 0 else -1.0
                scale = 0.22 if mod.samples < 2 * m else 0.14
                u[axis] = float(
                    np.clip(mids[axis] + sign * scale * half_spans[axis], los[axis], his[axis])
                )
                return aid, {nm: round(float(u[i]), 4) for i, nm in enumerate(names)}

            obj = _extract_objective(observation, n_dim, key_order)
            if not obj.has_target and obj.linear_weights is None:
                return None
            q_diag = np.full(n_dim, 1e-4, dtype=float)
            x_ref = x0.copy()
            if obj.has_target:
                for k, idx in enumerate(obj.target_indices):
                    q_diag[idx] = max(1e-3, float(obj.target_weights[k]))
                    x_ref[idx] = float(obj.target_values[k])
            Q = np.diag(q_diag)
            Q_f = np.diag(q_diag * 3.0)
            R = np.diag(0.02 / np.maximum(1e-3, half_spans**2))
            q_lin = -0.5 * obj.linear_weights if obj.linear_weights is not None else np.zeros(n_dim)
            dyn = mod

        n_s = dyn.state_dim
        F_x = np.eye(n_s, dtype=float) + dyn.W[:, :n_s]
        F_u = dyn.W[:, n_s : n_s + m]
        f_c = dyn.W[:, -1]

        h_steps = max(6, int(horizon))
        prev_u = self._warm_u.get(aid)
        if prev_u is None or prev_u.shape != (h_steps, m):
            u_init = np.broadcast_to(mids[None, :], (h_steps, m)).copy()
        else:
            u_init = np.vstack([prev_u[1:], prev_u[-1:]])

        u_opt = _solve_ilqr(F_x, F_u, f_c, x0, x_ref, Q, Q_f, R, q_lin, los, his, u_init)
        self._warm_u[aid] = u_opt
        chosen = np.clip(u_opt[0], los, his)
        return aid, {nm: round(float(chosen[i]), 4) for i, nm in enumerate(names)}

    @staticmethod
    def _extract_goal_xyz(
        observation: Any, facts: Mapping[str, Any], fallback_xyz: tuple[float, float, float]
    ) -> tuple[float, float, float]:
        for g in getattr(observation, "goals", ()) or ():
            tf = getattr(g, "target_facts", None) or {}
            gx = tf.get("agent_x", tf.get("goal_x"))
            gy = tf.get("agent_y", tf.get("goal_y"))
            gz = tf.get("agent_z", tf.get("goal_z"))
            if (
                isinstance(gx, (int, float))
                and not isinstance(gx, bool)
                and isinstance(gy, (int, float))
                and not isinstance(gy, bool)
                and isinstance(gz, (int, float))
                and not isinstance(gz, bool)
            ):
                return float(gx), float(gy), float(gz)
        fx = facts.get("goal_x")
        fy = facts.get("goal_y")
        fz = facts.get("goal_z")
        if (
            isinstance(fx, (int, float))
            and not isinstance(fx, bool)
            and isinstance(fy, (int, float))
            and not isinstance(fy, bool)
            and isinstance(fz, (int, float))
            and not isinstance(fz, bool)
        ):
            return float(fx), float(fy), float(fz)
        return fallback_xyz

    @staticmethod
    def _extract_goal_yaw(observation: Any, fallback_yaw: float) -> float:
        for g in getattr(observation, "goals", ()) or ():
            tf = getattr(g, "target_facts", None) or {}
            gy = tf.get("agent_yaw", tf.get("goal_yaw"))
            if isinstance(gy, (int, float)) and not isinstance(gy, bool):
                return wrap_angle_rad(float(gy))
        return fallback_yaw


def prefers_ilqr_stabilization(
    observation: Any,
    facts: Mapping[str, Any],
    *,
    has_continuous_actuators: bool,
) -> bool:
    """Domain-blind routing predicate selecting feedback iLQR over sampling MPC."""
    if not has_continuous_actuators:
        return False
    if extract_se3_pose(facts) is not None:
        return True
    meta = getattr(observation, "metadata", None)
    return isinstance(meta, Mapping) and str(meta.get("control_mode", "")).lower() == "stabilize"


__all__ = [
    "IterativeLQRPlanner",
    "SE3BodyDynamics",
    "extract_se3_pose",
    "prefers_ilqr_stabilization",
    "rotation_matrix_zyx",
]
