//! Pure-Rust Wave 7 continuous & task-and-motion planning ALUs:
//! - `wrap_angle_rad` & `rotation_matrix_zyx` (`stabilization_ilqr.py`).
//! - `ContinuousWorkspaceGeometry` & `ContinuousRRTStarPlanner` (`tamp_rrt.py`).
//! - `LocalAffineDynamics` trace-bounded SPD RLS (`general_mpc.py`).
//! - `solve_cem_mppi_action` box-bounded continuous rollout optimizer (`general_mpc.py`).
//!
//! Zero Python, zero PyO3, zero `rand`/`ndarray` deps, zero domain terms, `#![forbid(unsafe_code)]`.

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

/// Deterministic SplitMix64 PRNG (zero external Cargo dependency).
#[derive(Clone, Debug)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        // Uniform in [0.0, 1.0).
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    fn next_normal(&mut self) -> f64 {
        // Box-Muller transform clamped away from 0 to avoid -inf.
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }
}

/// Wrap angle in radians to `(-pi, pi]`.
pub fn wrap_angle_rad(theta: f64) -> f64 {
    let mut a = (theta + PI).rem_euclid(2.0 * PI) - PI;
    if a <= -PI {
        a += 2.0 * PI;
    }
    a
}

/// Return 3x3 body-to-world rotation matrix `R_z(yaw) R_y(pitch) R_x(roll)`.
pub fn rotation_matrix_zyx(roll: f64, pitch: f64, yaw: f64) -> [[f64; 3]; 3] {
    let (sr, cr) = roll.sin_cos();
    let (sp, cp) = pitch.sin_cos();
    let (sy, cy) = yaw.sin_cos();
    [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]
}

fn dist_point_to_segment(px: f64, py: f64, ax: f64, ay: f64, bx: f64, by: f64) -> f64 {
    let vx = bx - ax;
    let vy = by - ay;
    let len2 = vx * vx + vy * vy;
    if len2 <= 1e-12 {
        return (px - ax).hypot(py - ay);
    }
    let t = (((px - ax) * vx + (py - ay) * vy) / len2).clamp(0.0, 1.0);
    (px - (ax + t * vx)).hypot(py - (ay + t * vy))
}

#[allow(clippy::too_many_arguments)]
fn segment_intersects_aabb(
    ax: f64,
    ay: f64,
    bx: f64,
    by: f64,
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    margin: f64,
) -> bool {
    let rx0 = x0 - margin;
    let ry0 = y0 - margin;
    let rx1 = x1 + margin;
    let ry1 = y1 + margin;
    let dx = bx - ax;
    let dy = by - ay;
    let mut t0 = 0.0_f64;
    let mut t1 = 1.0_f64;
    for (p, q) in [
        (-dx, ax - rx0),
        (dx, rx1 - ax),
        (-dy, ay - ry0),
        (dy, ry1 - ay),
    ] {
        if p.abs() <= 1e-12 {
            if q < 0.0 {
                return false;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > t1 {
                    return false;
                }
                t0 = t0.max(r);
            } else {
                if r < t0 {
                    return false;
                }
                t1 = t1.min(r);
            }
        }
    }
    t0 <= t1
}

/// Analytic 2D continuous collision workspace over spheres `(cx, cy, r)` and AABBs `(x0, y0, x1, y1)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContinuousWorkspaceGeometry {
    pub bounds_xy: (f64, f64, f64, f64),
    pub spheres: Vec<(f64, f64, f64)>,
    pub boxes: Vec<(f64, f64, f64, f64)>,
    pub clearance: f64,
}

impl Default for ContinuousWorkspaceGeometry {
    fn default() -> Self {
        Self {
            bounds_xy: (0.0, 0.0, 20.0, 20.0),
            spheres: Vec::new(),
            boxes: Vec::new(),
            clearance: 0.35,
        }
    }
}

impl ContinuousWorkspaceGeometry {
    pub fn point_free(&self, x: f64, y: f64, clearance: Option<f64>) -> bool {
        if !x.is_finite() || !y.is_finite() {
            return false;
        }
        let c = clearance.unwrap_or(self.clearance).max(0.0);
        let (x0, y0, x1, y1) = self.bounds_xy;
        if !(x0 + c <= x && x <= x1 - c && y0 + c <= y && y <= y1 - c) {
            return false;
        }
        for &(sx, sy, sr) in &self.spheres {
            if (x - sx).hypot(y - sy) <= sr + c {
                return false;
            }
        }
        for &(bx0, by0, bx1, by1) in &self.boxes {
            if (bx0 - c) <= x && x <= (bx1 + c) && (by0 - c) <= y && y <= (by1 + c) {
                return false;
            }
        }
        true
    }

    pub fn segment_free(&self, p0: (f64, f64), p1: (f64, f64), clearance: Option<f64>) -> bool {
        let c = clearance.unwrap_or(self.clearance).max(0.0);
        if !self.point_free(p0.0, p0.1, Some(c)) || !self.point_free(p1.0, p1.1, Some(c)) {
            return false;
        }
        for &(sx, sy, sr) in &self.spheres {
            if dist_point_to_segment(sx, sy, p0.0, p0.1, p1.0, p1.1) <= sr + c {
                return false;
            }
        }
        for &(rx0, ry0, rx1, ry1) in &self.boxes {
            if segment_intersects_aabb(p0.0, p0.1, p1.0, p1.1, rx0, ry0, rx1, ry1, c) {
                return false;
            }
        }
        true
    }
}

#[derive(Clone, Debug)]
struct RrtNode {
    x: f64,
    y: f64,
    parent: Option<usize>,
    cost: f64,
}

/// Configuration for [`ContinuousRRTStarPlanner::plan`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RrtStarConfig {
    pub max_iters: usize,
    pub step_size: f64,
    pub rewire_radius: f64,
    pub goal_tol: f64,
    pub goal_bias: f64,
}

impl Default for RrtStarConfig {
    fn default() -> Self {
        Self {
            max_iters: 360,
            step_size: 1.6,
            rewire_radius: 3.5,
            goal_tol: 1.0,
            goal_bias: 0.22,
        }
    }
}

/// Sampling-based RRT* with neighbor rewiring and greedy line-of-sight shortcut smoothing.
#[derive(Clone, Debug)]
pub struct ContinuousRRTStarPlanner {
    rng: SplitMix64,
}

impl ContinuousRRTStarPlanner {
    pub fn new(seed: u64) -> Self {
        Self {
            rng: SplitMix64(seed),
        }
    }

    pub fn plan(
        &mut self,
        start_xy: (f64, f64),
        goal_xy: (f64, f64),
        geom: &ContinuousWorkspaceGeometry,
        cfg: &RrtStarConfig,
    ) -> Option<Vec<(f64, f64)>> {
        let (sx, sy) = start_xy;
        let (gx, gy) = goal_xy;
        if !sx.is_finite() || !sy.is_finite() || !gx.is_finite() || !gy.is_finite() {
            return None;
        }
        if (gx - sx).hypot(gy - sy) <= 1e-4 {
            return Some(vec![(gx, gy)]);
        }
        if geom.segment_free((sx, sy), (gx, gy), None) {
            return Some(vec![(sx, sy), (gx, gy)]);
        }
        let c_eff = if geom.point_free(sx, sy, None) {
            geom.clearance
        } else {
            0.05
        };
        let (x0, y0, x1, y1) = geom.bounds_xy;
        if x1 - x0 <= 2.0 * c_eff || y1 - y0 <= 2.0 * c_eff {
            return None;
        }

        let mut nodes = vec![RrtNode {
            x: sx,
            y: sy,
            parent: None,
            cost: 0.0,
        }];
        let mut goal_node_idx: Option<usize> = None;
        let mut best_goal_cost = f64::INFINITY;
        let max_iters = cfg.max_iters.max(40);
        let step_size = cfg.step_size.max(0.05);
        let rewire_radius = cfg.rewire_radius.max(step_size);
        let goal_tol = cfg.goal_tol.max(0.05);
        let goal_bias = cfg.goal_bias.clamp(0.0, 0.9);

        for _ in 0..max_iters {
            let (rx, ry) = if self.rng.next_f64() < goal_bias {
                (gx, gy)
            } else {
                (
                    x0 + c_eff + self.rng.next_f64() * (x1 - x0 - 2.0 * c_eff),
                    y0 + c_eff + self.rng.next_f64() * (y1 - y0 - 2.0 * c_eff),
                )
            };

            let (nearest_i, ni_x, ni_y) = nodes
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    let da = (a.x - rx).powi(2) + (a.y - ry).powi(2);
                    let db = (b.x - rx).powi(2) + (b.y - ry).powi(2);
                    da.total_cmp(&db)
                })
                .map(|(i, n)| (i, n.x, n.y))?;
            let dx = rx - ni_x;
            let dy = ry - ni_y;
            let d = dx.hypot(dy);
            if d < 1e-6 {
                continue;
            }
            let scale = (step_size / d).min(1.0);
            let nx = ni_x + dx * scale;
            let ny = ni_y + dy * scale;
            if !geom.segment_free((ni_x, ni_y), (nx, ny), Some(c_eff)) {
                continue;
            }

            let near_ids: Vec<usize> = nodes
                .iter()
                .enumerate()
                .filter(|(_, nd)| (nd.x - nx).hypot(nd.y - ny) <= rewire_radius)
                .map(|(i, _)| i)
                .collect();

            let mut best_parent = nearest_i;
            let mut best_cost = nodes[nearest_i].cost + (nx - ni_x).hypot(ny - ni_y);
            for &j in &near_ids {
                let nd = &nodes[j];
                let cand = nd.cost + (nx - nd.x).hypot(ny - nd.y);
                if cand < best_cost && geom.segment_free((nd.x, nd.y), (nx, ny), Some(c_eff)) {
                    best_parent = j;
                    best_cost = cand;
                }
            }

            let new_idx = nodes.len();
            nodes.push(RrtNode {
                x: nx,
                y: ny,
                parent: Some(best_parent),
                cost: best_cost,
            });

            for &j in &near_ids {
                let (jx, jy, jcost) = (nodes[j].x, nodes[j].y, nodes[j].cost);
                let via = best_cost + (jx - nx).hypot(jy - ny);
                if via + 1e-6 < jcost && geom.segment_free((nx, ny), (jx, jy), Some(c_eff)) {
                    nodes[j].parent = Some(new_idx);
                    nodes[j].cost = via;
                }
            }

            let dg = (gx - nx).hypot(gy - ny);
            if dg <= goal_tol
                || (dg <= 2.2 * step_size && geom.segment_free((nx, ny), (gx, gy), Some(c_eff)))
            {
                let tot = best_cost + dg;
                if tot < best_goal_cost {
                    best_goal_cost = tot;
                    goal_node_idx = Some(new_idx);
                }
            }
        }

        let mut cur = goal_node_idx?;
        let mut raw_path = vec![(gx, gy)];
        loop {
            let nd = &nodes[cur];
            raw_path.push((nd.x, nd.y));
            match nd.parent {
                Some(p) => cur = p,
                None => break,
            }
        }
        raw_path.reverse();

        // Greedy line-of-sight shortcut smoothing.
        let mut smoothed = vec![raw_path[0]];
        let mut idx = 0usize;
        while idx < raw_path.len() - 1 {
            let mut far = raw_path.len() - 1;
            while far > idx + 1 {
                if geom.segment_free(raw_path[idx], raw_path[far], Some(c_eff)) {
                    break;
                }
                far -= 1;
            }
            smoothed.push(raw_path[far]);
            idx = far;
        }
        Some(smoothed)
    }
}

/// Online trace-bounded SPD Recursive Least Squares model for `dx = A x + B u + c` in `R^n x R^m`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LocalAffineDynamics {
    pub state_dim: usize,
    pub action_dim: usize,
    pub bounds: Vec<(f64, f64)>,
    /// Row-major `n x (n + m + 1)`.
    pub weights: Vec<f64>,
    /// Row-major `(n + m + 1) x (n + m + 1)` symmetric positive-definite covariance.
    pub cov: Vec<f64>,
    pub last_u: Vec<f64>,
    pub samples: u64,
    max_obs_delta: f64,
}

impl LocalAffineDynamics {
    pub fn new(state_dim: usize, bounds: Vec<(f64, f64)>) -> Result<Self, &'static str> {
        if state_dim == 0 || bounds.is_empty() {
            return Err("state_dim and bounds must be non-empty");
        }
        if bounds
            .iter()
            .any(|&(lo, hi)| !lo.is_finite() || !hi.is_finite() || hi < lo)
        {
            return Err("invalid actuator bounds");
        }
        let m = bounds.len();
        let dim = state_dim + m + 1;
        let mut cov = vec![0.0; dim * dim];
        for i in 0..dim {
            let diag = if i < state_dim {
                0.25
            } else if i < state_dim + m {
                25.0
            } else {
                0.5
            };
            cov[i * dim + i] = diag;
        }
        let last_u = bounds.iter().map(|&(lo, hi)| 0.5 * (lo + hi)).collect();
        Ok(Self {
            state_dim,
            action_dim: m,
            bounds,
            weights: vec![0.0; state_dim * dim],
            cov,
            last_u,
            samples: 0,
            max_obs_delta: 1.0,
        })
    }

    fn feat_dim(&self) -> usize {
        self.state_dim + self.action_dim + 1
    }

    fn build_phi(&self, x: &[f64], u: &[f64]) -> Vec<f64> {
        let mut phi = Vec::with_capacity(self.feat_dim());
        phi.extend_from_slice(x);
        phi.extend_from_slice(u);
        phi.push(1.0);
        phi
    }

    /// Assimilate one transition `(x_prev, u_vec) -> x_prev + dx` preserving PSD covariance.
    pub fn update(
        &mut self,
        x_prev: &[f64],
        u_vec: &[f64],
        dx: &[f64],
    ) -> Result<(), &'static str> {
        if x_prev.len() != self.state_dim
            || u_vec.len() != self.action_dim
            || dx.len() != self.state_dim
        {
            return Err("transition vector dimension mismatch");
        }
        if x_prev
            .iter()
            .chain(u_vec.iter())
            .chain(dx.iter())
            .any(|v| !v.is_finite())
        {
            return Err("non-finite transition operand");
        }
        let dim = self.feat_dim();
        let phi = self.build_phi(x_prev, u_vec);

        // pu = P @ phi
        let mut pu = vec![0.0; dim];
        for (i, out) in pu.iter_mut().enumerate() {
            let row = &self.cov[i * dim..(i + 1) * dim];
            *out = row.iter().zip(phi.iter()).map(|(a, b)| a * b).sum();
        }
        let phi_pu: f64 = phi.iter().zip(pu.iter()).map(|(a, b)| a * b).sum();
        let denom = (1.0 + phi_pu).max(1e-8);
        let k_gain: Vec<f64> = pu.iter().map(|v| v / denom).collect();

        // Update W = W + outer(dx - W @ phi, k_gain)
        for (r, &dx_r) in dx.iter().enumerate().take(self.state_dim) {
            let w_row = &mut self.weights[r * dim..(r + 1) * dim];
            let pred: f64 = w_row.iter().zip(phi.iter()).map(|(a, b)| a * b).sum();
            let err = dx_r - pred;
            for (wj, &kj) in w_row.iter_mut().zip(k_gain.iter()) {
                *wj += err * kj;
            }
        }

        // phi_p = phi^T @ P (since P is symmetric, equals pu)
        let mut p_new = vec![0.0; dim * dim];
        let mut trace = 0.0;
        for i in 0..dim {
            for j in 0..dim {
                let v = self.cov[i * dim + j] - k_gain[i] * pu[j];
                p_new[i * dim + j] = v;
                if i == j {
                    trace += v;
                }
            }
        }
        let max_trace = (18.0 * dim as f64).max(120.0);
        let inv_forget = if trace < max_trace { 1.0 / 0.992 } else { 1.0 };
        for i in 0..dim {
            for j in i..dim {
                let sym = 0.5 * (p_new[i * dim + j] + p_new[j * dim + i]) * inv_forget
                    + if i == j { 1e-4 } else { 0.0 };
                self.cov[i * dim + j] = sym;
                self.cov[j * dim + i] = sym;
            }
        }

        let step_scale = dx.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
        self.max_obs_delta = self.max_obs_delta.max(2.5 * step_scale);
        self.last_u.copy_from_slice(u_vec);
        self.samples += 1;
        Ok(())
    }

    /// Predict `x_next = x + clamp(W @ [x, u, 1])`.
    pub fn predict_next(&self, x: &[f64], u: &[f64]) -> Vec<f64> {
        let dim = self.feat_dim();
        let phi = self.build_phi(x, u);
        let lim = (self.max_obs_delta * 2.0).clamp(2.0, 50.0);
        let mut next = Vec::with_capacity(self.state_dim);
        for (r, &x_r) in x.iter().enumerate().take(self.state_dim) {
            let w_row = &self.weights[r * dim..(r + 1) * dim];
            let dx: f64 = w_row.iter().zip(phi.iter()).map(|(a, b)| a * b).sum();
            next.push(x_r + dx.clamp(-lim, lim));
        }
        next
    }
}

/// Deterministic box-bounded CEM/MPPI single-step continuous action optimizer minimizing
/// squared distance to `target` over horizon `horizon`.
pub fn solve_cem_mppi_action(
    dynamics: &LocalAffineDynamics,
    x0: &[f64],
    target: &[f64],
    horizon: usize,
    samples: usize,
    elites: usize,
    seed: u64,
) -> Result<Vec<f64>, &'static str> {
    if x0.len() != dynamics.state_dim || target.len() != dynamics.state_dim {
        return Err("state/target dimension mismatch");
    }
    let m = dynamics.action_dim;
    let h = horizon.max(1);
    let k = samples.max(8);
    let e = elites.clamp(2, k);
    let mut rng = SplitMix64(seed);
    let mut mean: Vec<f64> = dynamics
        .bounds
        .iter()
        .map(|&(lo, hi)| 0.5 * (lo + hi))
        .collect();
    let mut std: Vec<f64> = dynamics
        .bounds
        .iter()
        .map(|&(lo, hi)| (0.5 * (hi - lo)).max(1e-3))
        .collect();

    for _iter in 0..3 {
        let mut scored: Vec<(f64, Vec<f64>)> = Vec::with_capacity(k);
        for _ in 0..k {
            let u0: Vec<f64> = (0..m)
                .map(|j| {
                    let (lo, hi) = dynamics.bounds[j];
                    (mean[j] + std[j] * rng.next_normal()).clamp(lo, hi)
                })
                .collect();
            let mut x = x0.to_vec();
            let mut cost = 0.0;
            for _ in 0..h {
                x = dynamics.predict_next(&x, &u0);
                cost += x
                    .iter()
                    .zip(target.iter())
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f64>();
            }
            scored.push((cost, u0));
        }
        scored.sort_by(|a, b| a.0.total_cmp(&b.0));
        for j in 0..m {
            let mu = scored.iter().take(e).map(|(_, u)| u[j]).sum::<f64>() / (e as f64);
            let var = scored
                .iter()
                .take(e)
                .map(|(_, u)| (u[j] - mu).powi(2))
                .sum::<f64>()
                / (e as f64);
            mean[j] = mu;
            std[j] = var.sqrt().max(1e-3);
        }
    }
    Ok(mean)
}
