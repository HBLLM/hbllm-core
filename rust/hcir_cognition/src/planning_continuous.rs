//! Pure-Rust Wave 7 continuous & task-and-motion planning ALUs:
//! - `wrap_angle_rad`, `rotation_matrix_zyx`, `SE3Pose`, `SE3BodyDynamics`, `solve_ilqr`,
//!   & `IterativeLQRPlanner` (`stabilization_ilqr.py`).
//! - `ContinuousWorkspaceGeometry`, `ContinuousRRTStarPlanner`, `SymbolicOperatorSpec`,
//!   `TampDecision`, & `BilevelTAMPPlanner` (`tamp_rrt.py`).
//! - `LocalAffineDynamics` trace-bounded SPD RLS, `solve_cem_mppi_action`, `MpcObjective`,
//!   & multi-action warm-started `GeneralMPCPlanner` (`general_mpc.py`).
//!
//! Zero Python, zero PyO3, zero `rand`/`ndarray` deps, zero domain terms, `#![forbid(unsafe_code)]`.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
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
        let c_eff = if geom.point_free(sx, sy, None) {
            geom.clearance
        } else {
            0.05
        };
        if !geom.point_free(gx, gy, Some(c_eff)) {
            return None;
        }
        if (gx - sx).hypot(gy - sy) <= 1e-4 {
            return if geom.point_free(sx, sy, Some(c_eff)) {
                Some(vec![(gx, gy)])
            } else {
                None
            };
        }
        if geom.segment_free((sx, sy), (gx, gy), None) {
            return Some(vec![(sx, sy), (gx, gy)]);
        }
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

// ═══════════════════════════════════════════════════════════════════════════
// Bilevel Task-and-Motion Planner (tamp_rrt.py)
// ═══════════════════════════════════════════════════════════════════════════

/// Grounded hybrid task-and-motion operator with preconditions, effects, and optional anchor.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SymbolicOperatorSpec {
    pub op_id: String,
    pub action_id: String,
    #[serde(default)]
    pub params: BTreeMap<String, String>,
    #[serde(default)]
    pub preconditions: BTreeMap<String, String>,
    #[serde(default)]
    pub effects: BTreeMap<String, String>,
    #[serde(default)]
    pub anchor_xy: Option<(f64, f64)>,
    #[serde(default = "default_anchor_radius")]
    pub anchor_radius: f64,
    #[serde(default)]
    pub requires_anchor: bool,
}

fn default_anchor_radius() -> f64 {
    1.0
}

/// Decision returned by [`BilevelTAMPPlanner::plan_task_and_motion`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum TampDecision {
    SymbolicAction {
        action_id: String,
        params: BTreeMap<String, String>,
        branch: String,
    },
    MotionWaypoints {
        waypoints: Vec<(f64, f64)>,
        subgoal_xy: (f64, f64),
        branch: String,
    },
}

/// Cached geometry key quantized to 0.01 units so minor float noise reuses paths safely.
type GeomCacheKey = (i64, i64, Vec<(i64, i64, i64, i64)>, Vec<(i64, i64, i64)>);

fn quantize(v: f64) -> i64 {
    (v * 100.0).round() as i64
}

fn build_cache_key(goal_xy: (f64, f64), geom: &ContinuousWorkspaceGeometry) -> GeomCacheKey {
    (
        quantize(goal_xy.0),
        quantize(goal_xy.1),
        geom.boxes
            .iter()
            .map(|&(a, b, c, d)| (quantize(a), quantize(b), quantize(c), quantize(d)))
            .collect(),
        geom.spheres
            .iter()
            .map(|&(a, b, c)| (quantize(a), quantize(b), quantize(c)))
            .collect(),
    )
}

/// Couples bounded symbolic precondition search (depth <= 6) with cached RRT*
/// geometric feasibility verification (`tamp_rrt.py`).
#[derive(Clone, Debug)]
pub struct BilevelTAMPPlanner {
    pub rrt: ContinuousRRTStarPlanner,
    cached_key: Option<GeomCacheKey>,
    cached_path: Option<Vec<(f64, f64)>>,
}

impl BilevelTAMPPlanner {
    pub fn new(seed: u64) -> Self {
        Self {
            rrt: ContinuousRRTStarPlanner::new(seed),
            cached_key: None,
            cached_path: None,
        }
    }

    pub fn plan_cached(
        &mut self,
        start_xy: (f64, f64),
        goal_xy: (f64, f64),
        geom: &ContinuousWorkspaceGeometry,
        goal_tol: f64,
    ) -> Option<Vec<(f64, f64)>> {
        let key = build_cache_key(goal_xy, geom);
        if self.cached_key.as_ref() == Some(&key) {
            if let Some(path) = self.cached_path.as_ref() {
                if path.len() >= 2 {
                    let best_idx = (1..path.len())
                        .rev()
                        .find(|&idx| geom.segment_free(start_xy, path[idx], Some(0.15)));
                    if let Some(idx) = best_idx {
                        let mut spliced = vec![start_xy];
                        spliced.extend_from_slice(&path[idx..]);
                        return Some(spliced);
                    }
                }
            }
        }
        let cfg = RrtStarConfig {
            max_iters: 520,
            step_size: 1.8,
            rewire_radius: 3.8,
            goal_tol: goal_tol.max(0.05),
            goal_bias: 0.22,
        };
        let path = self.rrt.plan(start_xy, goal_xy, geom, &cfg)?;
        self.cached_key = Some(key);
        self.cached_path = Some(path.clone());
        Some(path)
    }

    fn goal_satisfied(
        facts: &BTreeMap<String, String>,
        goal_facts: &BTreeMap<String, String>,
    ) -> bool {
        goal_facts
            .iter()
            .all(|(k, v)| facts.get(k).is_some_and(|fv| fv == v))
    }

    /// Compute the next hybrid TAMP decision: symbolic action execution if anchored & ready,
    /// RRT* motion waypoints to the first operator anchor, or pure geometric navigation.
    #[allow(clippy::too_many_arguments)]
    pub fn plan_task_and_motion(
        &mut self,
        facts: &BTreeMap<String, String>,
        goal_facts: &BTreeMap<String, String>,
        goal_xy: Option<(f64, f64)>,
        operators: &[SymbolicOperatorSpec],
        available_actions: &BTreeSet<String>,
        start_xy: (f64, f64),
        geom: &ContinuousWorkspaceGeometry,
    ) -> Option<TampDecision> {
        let ops: Vec<&SymbolicOperatorSpec> = operators
            .iter()
            .filter(|op| available_actions.contains(&op.action_id))
            .collect();
        let has_unmet_symbolic = !goal_facts.is_empty() && !Self::goal_satisfied(facts, goal_facts);

        // Case A: symbolic operators present and symbolic goals unmet.
        if !ops.is_empty() && has_unmet_symbolic {
            let mut key_set: BTreeSet<String> = goal_facts.keys().cloned().collect();
            for op in &ops {
                key_set.extend(op.preconditions.keys().cloned());
                key_set.extend(op.effects.keys().cloned());
            }
            let key_list: Vec<String> = key_set.into_iter().collect();
            let state_key = |f: &BTreeMap<String, String>| -> Vec<Option<String>> {
                key_list.iter().map(|k| f.get(k).cloned()).collect()
            };

            let start_k = state_key(facts);
            let mut queue: VecDeque<(BTreeMap<String, String>, Vec<usize>)> = VecDeque::new();
            let mut visited: BTreeSet<Vec<Option<String>>> = BTreeSet::new();
            visited.insert(start_k);
            queue.push_back((facts.clone(), Vec::new()));

            let mut chosen: Option<Vec<usize>> = None;
            while let Some((cur_f, seq)) = queue.pop_front() {
                if Self::goal_satisfied(&cur_f, goal_facts) && !seq.is_empty() {
                    chosen = Some(seq);
                    break;
                }
                if seq.len() >= 6 {
                    continue;
                }
                for (op_idx, op) in ops.iter().enumerate() {
                    if op.requires_anchor && op.anchor_xy.is_none() {
                        continue;
                    }
                    if !op
                        .preconditions
                        .iter()
                        .all(|(k, v)| cur_f.get(k).is_some_and(|fv| fv == v))
                    {
                        continue;
                    }
                    let mut nxt_f = cur_f.clone();
                    for (k, v) in &op.effects {
                        nxt_f.insert(k.clone(), v.clone());
                    }
                    let nk = state_key(&nxt_f);
                    if visited.contains(&nk) {
                        continue;
                    }
                    // Verify continuous reachability via RRT* on the first anchored step.
                    if seq.is_empty() {
                        if let Some(anc) = op.anchor_xy {
                            if (anc.0 - start_xy.0).hypot(anc.1 - start_xy.1) > op.anchor_radius
                                && self.plan_cached(start_xy, anc, geom, 1.0).is_none()
                            {
                                continue;
                            }
                        }
                    }
                    visited.insert(nk);
                    let mut next_seq = seq.clone();
                    next_seq.push(op_idx);
                    queue.push_back((nxt_f, next_seq));
                }
            }

            if let Some(seq) = chosen {
                let first_op = ops[seq[0]];
                let within_anchor = first_op.anchor_xy.is_none_or(|anc| {
                    (anc.0 - start_xy.0).hypot(anc.1 - start_xy.1) <= first_op.anchor_radius
                });
                if within_anchor {
                    return Some(TampDecision::SymbolicAction {
                        action_id: first_op.action_id.clone(),
                        params: first_op.params.clone(),
                        branch: "tamp_symbolic_action".to_string(),
                    });
                }
                if let Some(anc) = first_op.anchor_xy {
                    let tol = (0.7 * first_op.anchor_radius).max(0.5);
                    if let Some(wp_path) = self.plan_cached(start_xy, anc, geom, tol) {
                        let subgoal_xy = wp_path[1.min(wp_path.len() - 1)];
                        return Some(TampDecision::MotionWaypoints {
                            waypoints: wp_path,
                            subgoal_xy,
                            branch: "tamp_bilevel_rrt_mpc".to_string(),
                        });
                    }
                }
            }
            return None;
        }

        // Case B: pure geometric goal with continuous obstacles.
        if let Some(gxy) = goal_xy {
            if (!geom.spheres.is_empty() || !geom.boxes.is_empty())
                && (gxy.0 - start_xy.0).hypot(gxy.1 - start_xy.1) > 0.35
            {
                if let Some(wp_path) = self.plan_cached(start_xy, gxy, geom, 1.0) {
                    if wp_path.len() >= 2 {
                        let subgoal_xy = wp_path[1];
                        return Some(TampDecision::MotionWaypoints {
                            waypoints: wp_path,
                            subgoal_xy,
                            branch: "tamp_bilevel_rrt_mpc".to_string(),
                        });
                    }
                }
            }
        }
        None
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Multi-Action Warm-Started CEM/MPPI Planner (general_mpc.py)
// ═══════════════════════════════════════════════════════════════════════════

/// Domain-blind continuous MPC objective over `R^n`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MpcObjective {
    pub target_indices: Vec<usize>,
    pub target_values: Vec<f64>,
    pub target_weights: Vec<f64>,
    pub linear_weights: Option<Vec<f64>>,
    pub obstacle_cells: Vec<(usize, usize)>,
    pub bounds_hw: (usize, usize),
    pub xy_cols: Option<(usize, usize)>,
    /// `(x, y, vx, vy, radius)` moving threats.
    pub dynamic_threats: Vec<(f64, f64, f64, f64, f64)>,
    pub speed_col: Option<usize>,
    pub max_speed: Option<f64>,
}

/// Configuration for [`GeneralMPCPlanner::synthesize_action`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MpcConfig {
    pub horizon: usize,
    pub num_samples: usize,
    pub num_elites: usize,
    pub cem_iters: usize,
}

impl Default for MpcConfig {
    fn default() -> Self {
        Self {
            horizon: 12,
            num_samples: 128,
            num_elites: 20,
            cem_iters: 2,
        }
    }
}

/// Multi-action warm-started hybrid CEM/MPPI continuous controller over learned
/// [`LocalAffineDynamics`] models (`general_mpc.py`).
#[derive(Clone, Debug)]
pub struct GeneralMPCPlanner {
    pub models: BTreeMap<String, LocalAffineDynamics>,
    warm_means: BTreeMap<String, Vec<Vec<f64>>>,
    rng: SplitMix64,
}

impl GeneralMPCPlanner {
    pub fn new(seed: u64) -> Self {
        Self {
            models: BTreeMap::new(),
            warm_means: BTreeMap::new(),
            rng: SplitMix64(seed),
        }
    }

    pub fn reset_episode(&mut self, retain_knowledge: bool) {
        self.warm_means.clear();
        if !retain_knowledge {
            self.models.clear();
        }
    }

    pub fn warm_mean(&self, action_id: &str) -> Option<&[Vec<f64>]> {
        self.warm_means.get(action_id).map(Vec::as_slice)
    }

    pub fn assimilate(
        &mut self,
        action_id: &str,
        bounds: &[(f64, f64)],
        x_prev: &[f64],
        u_vec: &[f64],
        x_curr: &[f64],
    ) -> Result<(), &'static str> {
        if x_prev.len() != x_curr.len() || x_prev.is_empty() {
            return Err("state dimension mismatch");
        }
        let n = x_prev.len();
        if !self
            .models
            .get(action_id)
            .is_some_and(|m| m.state_dim == n && m.action_dim == bounds.len())
        {
            let model = LocalAffineDynamics::new(n, bounds.to_vec())?;
            self.models.insert(action_id.to_string(), model);
        }
        let dx: Vec<f64> = x_curr
            .iter()
            .zip(x_prev.iter())
            .map(|(c, p)| c - p)
            .collect();
        self.models
            .get_mut(action_id)
            .expect("inserted above")
            .update(x_prev, u_vec, &dx)
    }

    /// Plan the next continuous control vector for `action_id` using orthogonal excitation
    /// until affine rank fills, followed by warm-started correlated-noise MPPI/CEM.
    pub fn synthesize_action(
        &mut self,
        action_id: &str,
        bounds: &[(f64, f64)],
        x0: &[f64],
        obj: &MpcObjective,
        cfg: &MpcConfig,
    ) -> Result<Vec<f64>, &'static str> {
        let n = x0.len();
        let m = bounds.len();
        if n == 0 || m == 0 {
            return Err("empty state or bounds");
        }
        if !self
            .models
            .get(action_id)
            .is_some_and(|md| md.state_dim == n && md.action_dim == m)
        {
            self.models.insert(
                action_id.to_string(),
                LocalAffineDynamics::new(n, bounds.to_vec())?,
            );
        }
        let model = self.models[action_id].clone();
        let mids: Vec<f64> = bounds.iter().map(|&(lo, hi)| 0.5 * (lo + hi)).collect();
        let half_spans: Vec<f64> = bounds.iter().map(|&(lo, hi)| 0.5 * (hi - lo)).collect();

        // Orthogonal excitation probing until initial affine rank fills.
        if (model.samples as usize) < (m + 2).max(4) {
            let mut u = mids.clone();
            let axis = (model.samples as usize) % m;
            let sign = if ((model.samples as usize) / m).is_multiple_of(2) {
                1.0
            } else {
                -1.0
            };
            let (lo, hi) = bounds[axis];
            u[axis] = (mids[axis] + sign * 0.45 * half_spans[axis]).clamp(lo, hi);
            return Ok(u);
        }

        if obj.target_indices.is_empty() && obj.linear_weights.is_none() {
            return Err("objective requires target or linear_weights");
        }

        let h_steps = cfg.horizon.max(4);
        let k_samples = cfg.num_samples.max(16);
        let k_elites = cfg.num_elites.clamp(4, k_samples / 2);
        let n_broad = (k_samples / 4).max(4);
        let n_local = k_samples - n_broad;

        let mut mean_seq: Vec<Vec<f64>> = match self.warm_means.get(action_id) {
            Some(prev) if prev.len() == h_steps && prev[0].len() == m => {
                let mut shifted = prev[1..].to_vec();
                shifted.push(prev[h_steps - 1].clone());
                shifted
            }
            _ => vec![mids.clone(); h_steps],
        };
        let mut sigma_seq: Vec<Vec<f64>> = (0..h_steps)
            .map(|_| half_spans.iter().map(|&hs| 0.55 * hs).collect())
            .collect();

        let (h_cells, w_cells) = obj.bounds_hw;
        let obs_set: BTreeSet<(usize, usize)> = obj.obstacle_cells.iter().copied().collect();
        let mut best_u0 = mean_seq[0].clone();
        let mut best_cost = f64::INFINITY;

        for it in 0..cfg.cem_iters.max(1) {
            let mut seqs: Vec<Vec<Vec<f64>>> = Vec::with_capacity(k_samples);
            for s in 0..k_samples {
                if it == 0 && s == 0 {
                    seqs.push(mean_seq.clone());
                    continue;
                }
                let is_local = s < n_local;
                let mut seq = Vec::with_capacity(h_steps);
                let mut prev_eps = vec![0.0; m];
                for t in 0..h_steps {
                    let mut u_t = Vec::with_capacity(m);
                    for j in 0..m {
                        let raw_e = self.rng.next_normal();
                        let e = if t == 0 {
                            raw_e
                        } else if is_local {
                            0.55 * raw_e + 0.45 * prev_eps[j]
                        } else {
                            0.65 * raw_e + 0.35 * prev_eps[j]
                        };
                        prev_eps[j] = e;
                        let cand = if is_local {
                            mean_seq[t][j] + sigma_seq[t][j] * e
                        } else {
                            mids[j] + 0.85 * half_spans[j] * e
                        };
                        let (lo, hi) = bounds[j];
                        u_t.push(cand.clamp(lo, hi));
                    }
                    seq.push(u_t);
                }
                seqs.push(seq);
            }

            let mut costs = vec![0.0_f64; k_samples];
            for (s, seq) in seqs.iter().enumerate() {
                let mut x_cur = x0.to_vec();
                let mut cost: f64 = seq[0]
                    .iter()
                    .enumerate()
                    .map(|(j, &u)| {
                        let d = (u - model.last_u[j]) / half_spans[j].max(1e-4);
                        0.015 * d * d
                    })
                    .sum();
                for t in 1..h_steps {
                    for (j, &hs) in half_spans.iter().enumerate() {
                        let du = (seq[t][j] - seq[t - 1][j]) / hs.max(1e-4);
                        cost += 0.01 * du * du;
                    }
                }
                let mut discount = 1.0_f64;
                for (t, u_t) in seq.iter().enumerate() {
                    x_cur = model.predict_next(&x_cur, u_t);
                    let u_norm2: f64 = u_t
                        .iter()
                        .zip(half_spans.iter())
                        .map(|(&u, &hs)| (u / hs.max(1e-4)).powi(2))
                        .sum();
                    let w_mult = if t == h_steps - 1 { 2.5 } else { discount };
                    cost += 0.015 * u_norm2;
                    for (k_i, &idx) in obj.target_indices.iter().enumerate() {
                        if idx < n {
                            let tv = obj.target_values.get(k_i).copied().unwrap_or(0.0);
                            let tw = obj.target_weights.get(k_i).copied().unwrap_or(1.0);
                            let d = x_cur[idx] - tv;
                            cost += w_mult * tw * d * d;
                        }
                    }
                    if let Some(ref lw) = obj.linear_weights {
                        let lin: f64 = x_cur.iter().zip(lw.iter()).map(|(a, b)| a * b).sum();
                        cost -= w_mult * lin;
                    }
                    if let Some((xc, yc)) = obj.xy_cols {
                        if xc < n && yc < n {
                            let px = x_cur[xc];
                            let py = x_cur[yc];
                            if !obs_set.is_empty() && h_cells > 0 && w_cells > 0 {
                                let rr = ((h_cells as f64 - 0.5) - py)
                                    .round()
                                    .clamp(0.0, (h_cells - 1) as f64)
                                    as usize;
                                let cc =
                                    (px - 0.5).round().clamp(0.0, (w_cells - 1) as f64) as usize;
                                let out = px < 0.25
                                    || px > w_cells as f64 - 0.25
                                    || py < 0.25
                                    || py > h_cells as f64 - 0.25;
                                if out || obs_set.contains(&(rr, cc)) {
                                    cost += 400.0;
                                }
                            }
                            if obj.dynamic_threats.iter().any(|&(tx, ty, vx, vy, rad)| {
                                let tf = (t + 1) as f64;
                                (px - (tx + vx * tf)).hypot(py - (ty + vy * tf)) <= rad
                            }) {
                                cost += 350.0;
                            }
                        }
                    }
                    if let (Some(sc), Some(ms)) = (obj.speed_col, obj.max_speed) {
                        if sc < n {
                            let over = (x_cur[sc].abs() - ms.max(0.0)).max(0.0);
                            cost += 24.0 * (over * over + 0.5 * over);
                        }
                    }
                    discount *= 0.96;
                }
                costs[s] = cost;
            }

            let mut order: Vec<usize> = (0..k_samples).collect();
            order.sort_by(|&a, &b| costs[a].total_cmp(&costs[b]));
            if costs[order[0]] < best_cost {
                best_cost = costs[order[0]];
                best_u0 = seqs[order[0]][0].clone();
            }
            let elite_ids = &order[..k_elites];
            let c_min = costs[elite_ids[0]];
            let c_mean = elite_ids.iter().map(|&i| costs[i]).sum::<f64>() / (k_elites as f64);
            let spread = (elite_ids
                .iter()
                .map(|&i| (costs[i] - c_mean).powi(2))
                .sum::<f64>()
                / (k_elites as f64))
                .sqrt()
                .max(1e-4);
            let temp = (0.5 * spread).max(0.05);
            let mut weights: Vec<f64> = elite_ids
                .iter()
                .map(|&i| (-((costs[i] - c_min) / temp).clamp(0.0, 30.0)).exp())
                .collect();
            let w_sum: f64 = weights.iter().sum::<f64>().max(1e-12);
            for w in &mut weights {
                *w /= w_sum;
            }

            for t in 0..h_steps {
                for j in 0..m {
                    let w_mean: f64 = elite_ids
                        .iter()
                        .zip(weights.iter())
                        .map(|(&idx, &w)| w * seqs[idx][t][j])
                        .sum();
                    let w_var: f64 = elite_ids
                        .iter()
                        .zip(weights.iter())
                        .map(|(&idx, &w)| w * (seqs[idx][t][j] - w_mean).powi(2))
                        .sum();
                    let (lo, hi) = bounds[j];
                    mean_seq[t][j] = (0.78 * w_mean + 0.22 * mean_seq[t][j]).clamp(lo, hi);
                    sigma_seq[t][j] = (0.05 * half_spans[j]).max(w_var.sqrt());
                }
            }
        }

        self.warm_means
            .insert(action_id.to_string(), mean_seq.clone());
        Ok((0..m)
            .map(|j| {
                let (lo, hi) = bounds[j];
                (0.5 * mean_seq[0][j] + 0.5 * best_u0[j]).clamp(lo, hi)
            })
            .collect())
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Full Riccati iLQR & 3D SE(3) Body-Frame Dynamics (stabilization_ilqr.py)
// ═══════════════════════════════════════════════════════════════════════════

/// 3D rigid-body pose `(x, y, z, roll, pitch, yaw, vx, vy, vz)`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SE3Pose {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub roll: f64,
    pub pitch: f64,
    pub yaw: f64,
    pub vx: f64,
    pub vy: f64,
    pub vz: f64,
}

fn rotate_xy(x: f64, y: f64, yaw: f64) -> (f64, f64) {
    let (sy, cy) = yaw.sin_cos();
    (x * cy + y * sy, -x * sy + y * cy)
}

/// Yaw-invariant 9-state local affine dynamics for 3D SE(3) rigid bodies.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SE3BodyDynamics {
    pub dynamics: LocalAffineDynamics,
}

impl SE3BodyDynamics {
    pub fn new(bounds: Vec<(f64, f64)>) -> Result<Self, &'static str> {
        Ok(Self {
            dynamics: LocalAffineDynamics::new(9, bounds)?,
        })
    }

    pub fn to_local_state(pose: &SE3Pose, goal_xyz: (f64, f64, f64), goal_yaw: f64) -> [f64; 9] {
        let (ex_b, ey_b) = rotate_xy(pose.x - goal_xyz.0, pose.y - goal_xyz.1, pose.yaw);
        let (vx_b, vy_b) = rotate_xy(pose.vx, pose.vy, pose.yaw);
        let yaw_err = wrap_angle_rad(pose.yaw - goal_yaw);
        [
            ex_b,
            ey_b,
            pose.z - goal_xyz.2,
            vx_b,
            vy_b,
            pose.vz,
            pose.roll,
            pose.pitch,
            yaw_err,
        ]
    }

    pub fn update_from_poses(
        &mut self,
        prev: &SE3Pose,
        curr: &SE3Pose,
        u_vec: &[f64],
    ) -> Result<(), &'static str> {
        let mid_y = wrap_angle_rad(prev.yaw + 0.5 * wrap_angle_rad(curr.yaw - prev.yaw));
        let (dp_x, dp_y) = rotate_xy(curr.x - prev.x, curr.y - prev.y, mid_y);
        let (pvx_b, pvy_b) = rotate_xy(prev.vx, prev.vy, prev.yaw);
        let (cvx_b, cvy_b) = rotate_xy(curr.vx, curr.vy, curr.yaw);
        let x_prev = [
            0.0, 0.0, 0.0, pvx_b, pvy_b, prev.vz, prev.roll, prev.pitch, 0.0,
        ];
        let dx = [
            dp_x,
            dp_y,
            curr.z - prev.z,
            cvx_b - pvx_b,
            cvy_b - pvy_b,
            curr.vz - prev.vz,
            wrap_angle_rad(curr.roll - prev.roll),
            wrap_angle_rad(curr.pitch - prev.pitch),
            wrap_angle_rad(curr.yaw - prev.yaw),
        ];
        self.dynamics.update(&x_prev, u_vec, &dx)
    }
}

/// Dense row-major matrix helper (small dimensions, zero external BLAS dep).
fn mat_vec(rows: usize, cols: usize, a: &[f64], x: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; rows];
    for (r, out_r) in out.iter_mut().enumerate() {
        let row = &a[r * cols..(r + 1) * cols];
        *out_r = row.iter().zip(x.iter()).map(|(v, xi)| v * xi).sum();
    }
    out
}

fn mat_mul(r: usize, k: usize, c: usize, a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; r * c];
    for i in 0..r {
        for p in 0..k {
            let a_ip = a[i * k + p];
            let b_row = &b[p * c..(p + 1) * c];
            let o_row = &mut out[i * c..(i + 1) * c];
            for (o, &bv) in o_row.iter_mut().zip(b_row.iter()) {
                *o += a_ip * bv;
            }
        }
    }
    out
}

fn mat_transpose(rows: usize, cols: usize, a: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; rows * cols];
    for i in 0..rows {
        for j in 0..cols {
            out[j * rows + i] = a[i * cols + j];
        }
    }
    out
}

/// Gauss-Jordan matrix inversion with partial pivoting for small `m x m` regularized `Q_uu`.
fn invert_matrix(n: usize, a: &[f64]) -> Option<Vec<f64>> {
    let mut aug = vec![0.0; n * 2 * n];
    for i in 0..n {
        for j in 0..n {
            aug[i * 2 * n + j] = a[i * n + j];
        }
        aug[i * 2 * n + n + i] = 1.0;
    }
    for col in 0..n {
        let mut pivot_row = col;
        let mut best = aug[col * 2 * n + col].abs();
        for row in (col + 1)..n {
            let val = aug[row * 2 * n + col].abs();
            if val > best {
                best = val;
                pivot_row = row;
            }
        }
        if best <= 1e-12 || !best.is_finite() {
            return None;
        }
        if pivot_row != col {
            for j in 0..(2 * n) {
                aug.swap(col * 2 * n + j, pivot_row * 2 * n + j);
            }
        }
        let piv = aug[col * 2 * n + col];
        for j in 0..(2 * n) {
            aug[col * 2 * n + j] /= piv;
        }
        for row in 0..n {
            if row == col {
                continue;
            }
            let factor = aug[row * 2 * n + col];
            for j in 0..(2 * n) {
                let sub = factor * aug[col * 2 * n + j];
                aug[row * 2 * n + j] -= sub;
            }
        }
    }
    let mut inv = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            inv[i * n + j] = aug[i * 2 * n + n + j];
        }
    }
    Some(inv)
}

/// Finite-horizon box-constrained Riccati iLQR solver around affine transition `(F_x, F_u, f_c)`.
pub struct IlqrProblem<'a> {
    pub state_dim: usize,
    pub action_dim: usize,
    pub f_x: &'a [f64],
    pub f_u: &'a [f64],
    pub f_c: &'a [f64],
    pub x0: &'a [f64],
    pub x_ref: &'a [f64],
    pub q_diag: &'a [f64],
    pub q_f_diag: &'a [f64],
    pub r_diag: &'a [f64],
    pub q_lin: &'a [f64],
    pub bounds: &'a [(f64, f64)],
    pub iters: usize,
}

/// Explicit error contract distinguishing invalid inputs from numerical failure in iLQR.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum IlqrError {
    InvalidDimensions(&'static str),
    InvalidBounds,
    NonPositiveControlCost,
    NonFiniteInput(&'static str),
    NumericalFailure { iteration: usize, mu: f64 },
}

/// Explicit stopping reason returned by [`solve_ilqr_checked`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum IlqrTerminationReason {
    /// Line search terminated with projected feedforward step within scale-aware tolerance
    /// (`<= 1e-6 * (1.0 + max_abs_u)`).
    Converged,
    /// Line search accepted no improving step while the projected feedforward step remained above tolerance
    /// (possible conditioning issue, step-size stall, floating-point cancellation, or active constraint).
    LineSearchStalled,
    /// Exhausted `prob.iters` while still accepting improving steps (not verified converged).
    IterationBudgetExhausted,
}

/// Verified optimization outcome returned by [`solve_ilqr_checked`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IlqrSolution {
    pub controls: Vec<Vec<f64>>,
    pub initial_cost: f64,
    pub final_cost: f64,
    pub iterations_run: usize,
    pub final_mu: f64,
    pub max_projected_step: f64,
    pub termination_reason: IlqrTerminationReason,
    pub converged: bool,
}

/// Run the full Riccati backward pass with explicit error/convergence status so callers
/// never mistake a clamped fallback for an optimized control sequence.
pub fn solve_ilqr_checked(
    prob: &IlqrProblem<'_>,
    u_init: &[Vec<f64>],
) -> Result<IlqrSolution, IlqrError> {
    let n = prob.state_dim;
    let m = prob.action_dim;
    let h_steps = u_init.len();
    if prob.iters == 0 {
        return Err(IlqrError::InvalidDimensions("iters must be > 0"));
    }
    if h_steps == 0 || n == 0 || m == 0 {
        return Err(IlqrError::InvalidDimensions(
            "horizon, state_dim, and action_dim must be > 0",
        ));
    }
    if prob.f_x.len() != n * n
        || prob.f_u.len() != n * m
        || prob.f_c.len() != n
        || prob.x0.len() != n
        || prob.x_ref.len() != n
        || prob.q_diag.len() != n
        || prob.q_f_diag.len() != n
        || prob.r_diag.len() != m
        || prob.q_lin.len() != n
        || prob.bounds.len() != m
        || u_init.iter().any(|u| u.len() != m)
    {
        return Err(IlqrError::InvalidDimensions(
            "problem vector/matrix length mismatch",
        ));
    }
    if prob
        .bounds
        .iter()
        .any(|&(lo, hi)| !lo.is_finite() || !hi.is_finite() || lo > hi)
    {
        return Err(IlqrError::InvalidBounds);
    }
    if prob.r_diag.iter().any(|&r| !r.is_finite() || r <= 0.0) {
        return Err(IlqrError::NonPositiveControlCost);
    }
    let check_fin = |s: &[f64], label: &'static str| -> Result<(), IlqrError> {
        if s.iter().all(|v| v.is_finite()) {
            Ok(())
        } else {
            Err(IlqrError::NonFiniteInput(label))
        }
    };
    check_fin(prob.x0, "x0")?;
    check_fin(prob.x_ref, "x_ref")?;
    check_fin(prob.f_x, "f_x")?;
    check_fin(prob.f_u, "f_u")?;
    check_fin(prob.f_c, "f_c")?;
    check_fin(prob.q_diag, "q_diag")?;
    check_fin(prob.q_f_diag, "q_f_diag")?;
    check_fin(prob.q_lin, "q_lin")?;
    if prob.q_diag.iter().any(|&q| q < 0.0) || prob.q_f_diag.iter().any(|&q| q < 0.0) {
        return Err(IlqrError::InvalidDimensions(
            "state cost weights must be non-negative",
        ));
    }
    for u_t in u_init {
        check_fin(u_t, "u_init")?;
    }

    let clamp_u = |u: &[f64]| -> Vec<f64> {
        u.iter()
            .zip(prob.bounds.iter())
            .map(|(&v, &(lo, hi))| v.clamp(lo, hi))
            .collect()
    };
    let mut q_mat = vec![0.0; n * n];
    let mut q_f_mat = vec![0.0; n * n];
    let mut r_mat = vec![0.0; m * m];
    for i in 0..n {
        q_mat[i * n + i] = prob.q_diag[i];
        q_f_mat[i * n + i] = prob.q_f_diag[i];
    }
    for j in 0..m {
        r_mat[j * m + j] = prob.r_diag[j];
    }
    let f_x_t = mat_transpose(n, n, prob.f_x);
    let f_u_t = mat_transpose(n, m, prob.f_u);

    let rollout = |u_s: &[Vec<f64>]| -> (Vec<Vec<f64>>, f64) {
        let mut xs = Vec::with_capacity(h_steps + 1);
        xs.push(prob.x0.to_vec());
        let mut cost = 0.0_f64;
        for (t, u_t) in u_s.iter().enumerate() {
            let x_t = &xs[t];
            for (i, &xt_i) in x_t.iter().enumerate().take(n) {
                let d = xt_i - prob.x_ref[i];
                cost += 0.5 * prob.q_diag[i] * d * d + prob.q_lin[i] * xt_i;
            }
            for (j, &uj) in u_t.iter().enumerate() {
                cost += 0.5 * prob.r_diag[j] * uj * uj;
            }
            let ax = mat_vec(n, n, prob.f_x, x_t);
            let bu = mat_vec(n, m, prob.f_u, u_t);
            let nxt: Vec<f64> = (0..n).map(|i| ax[i] + bu[i] + prob.f_c[i]).collect();
            xs.push(nxt);
        }
        let xf = &xs[h_steps];
        for (i, &xf_i) in xf.iter().enumerate().take(n) {
            let d = xf_i - prob.x_ref[i];
            cost += 0.5 * prob.q_f_diag[i] * d * d + prob.q_lin[i] * xf_i;
        }
        (xs, cost)
    };

    let mut u_seq: Vec<Vec<f64>> = u_init.iter().map(|u| clamp_u(u)).collect();
    let (mut x_seq, initial_cost) = rollout(&u_seq);
    if !initial_cost.is_finite() {
        return Err(IlqrError::NumericalFailure {
            iteration: 0,
            mu: 0.0,
        });
    }
    const STEP_TOL: f64 = 1e-6;
    let mut total_cost = initial_cost;
    let mut mu = 1e-2_f64;
    let mut iterations_run = 0usize;
    let mut last_max_proj_step = 0.0_f64;
    let mut had_valid_backward = false;
    let mut termination_reason = IlqrTerminationReason::IterationBudgetExhausted;

    for iter in 0..prob.iters {
        iterations_run = iter + 1;
        let mut v_x: Vec<f64> = (0..n)
            .map(|i| prob.q_f_diag[i] * (x_seq[h_steps][i] - prob.x_ref[i]) + prob.q_lin[i])
            .collect();
        let mut v_xx = q_f_mat.clone();
        let mut ks = vec![vec![0.0; m]; h_steps];
        let mut big_ks = vec![vec![0.0; m * n]; h_steps];
        let mut ok_backward = true;

        for t in (0..h_steps).rev() {
            let l_x: Vec<f64> = (0..n)
                .map(|i| prob.q_diag[i] * (x_seq[t][i] - prob.x_ref[i]) + prob.q_lin[i])
                .collect();
            let l_u: Vec<f64> = (0..m).map(|j| prob.r_diag[j] * u_seq[t][j]).collect();
            let fxt_vx = mat_vec(n, n, &f_x_t, &v_x);
            let fut_vx = mat_vec(m, n, &f_u_t, &v_x);
            let q_x: Vec<f64> = l_x.iter().zip(fxt_vx.iter()).map(|(a, b)| a + b).collect();
            let q_u: Vec<f64> = l_u.iter().zip(fut_vx.iter()).map(|(a, b)| a + b).collect();

            let vxx_fx = mat_mul(n, n, n, &v_xx, prob.f_x);
            let vxx_fu = mat_mul(n, n, m, &v_xx, prob.f_u);
            let fxt_vxx_fx = mat_mul(n, n, n, &f_x_t, &vxx_fx);
            let fut_vxx_fu = mat_mul(m, n, m, &f_u_t, &vxx_fu);
            let q_xx: Vec<f64> = q_mat
                .iter()
                .zip(fxt_vxx_fx.iter())
                .map(|(a, b)| a + b)
                .collect();
            let mut q_uu: Vec<f64> = r_mat
                .iter()
                .zip(fut_vxx_fu.iter())
                .map(|(a, b)| a + b)
                .collect();
            for j in 0..m {
                q_uu[j * m + j] += mu;
            }
            let q_ux = mat_mul(m, n, n, &f_u_t, &vxx_fx);
            let Some(q_uu_inv) = invert_matrix(m, &q_uu) else {
                ok_backward = false;
                break;
            };
            let neg_qu: Vec<f64> = q_u.iter().map(|v| -v).collect();
            let k_t = mat_vec(m, m, &q_uu_inv, &neg_qu);
            let mut big_k_t = mat_mul(m, m, n, &q_uu_inv, &q_ux);
            for v in &mut big_k_t {
                *v = -*v;
            }

            let kt_t = mat_transpose(m, n, &big_k_t);
            let quu_k = mat_vec(m, m, &q_uu, &k_t);
            let ktt_quu_k = mat_vec(n, m, &kt_t, &quu_k);
            let ktt_qu = mat_vec(n, m, &kt_t, &q_u);
            let qux_t = mat_transpose(m, n, &q_ux);
            let quxt_k = mat_vec(n, m, &qux_t, &k_t);
            v_x = (0..n)
                .map(|i| q_x[i] + ktt_quu_k[i] + ktt_qu[i] + quxt_k[i])
                .collect();

            let quu_bigk = mat_mul(m, m, n, &q_uu, &big_k_t);
            let ktt_quu_bigk = mat_mul(n, m, n, &kt_t, &quu_bigk);
            let ktt_qux = mat_mul(n, m, n, &kt_t, &q_ux);
            let quxt_bigk = mat_mul(n, m, n, &qux_t, &big_k_t);
            let mut raw_vxx = vec![0.0; n * n];
            for i in 0..(n * n) {
                raw_vxx[i] = q_xx[i] + ktt_quu_bigk[i] + ktt_qux[i] + quxt_bigk[i];
            }
            for i in 0..n {
                for j in i..n {
                    let sym = 0.5 * (raw_vxx[i * n + j] + raw_vxx[j * n + i]);
                    v_xx[i * n + j] = sym;
                    v_xx[j * n + i] = sym;
                }
            }
            if v_x.iter().any(|v| !v.is_finite())
                || v_xx.iter().any(|v| !v.is_finite())
                || k_t.iter().any(|v| !v.is_finite())
                || big_k_t.iter().any(|v| !v.is_finite())
            {
                ok_backward = false;
                break;
            }
            ks[t] = k_t;
            big_ks[t] = big_k_t;
        }

        if !ok_backward {
            mu = (mu * 10.0).min(1e4);
            if mu >= 1e4 {
                return Err(IlqrError::NumericalFailure {
                    iteration: iterations_run,
                    mu,
                });
            }
            continue;
        }

        had_valid_backward = true;
        let mut max_projected_step = 0.0_f64;
        let mut u_scale = 0.0_f64;
        for t in 0..h_steps {
            for j in 0..m {
                let (lo, hi) = prob.bounds[j];
                let u_tj = u_seq[t][j];
                u_scale = u_scale.max(u_tj.abs());
                let proj = (u_tj + ks[t][j]).clamp(lo, hi);
                let step = (proj - u_tj).abs();
                if !step.is_finite() {
                    return Err(IlqrError::NumericalFailure {
                        iteration: iterations_run,
                        mu,
                    });
                }
                if step > max_projected_step {
                    max_projected_step = step;
                }
            }
        }
        last_max_proj_step = max_projected_step;
        let step_tol = STEP_TOL * (1.0 + u_scale);

        let mut accepted = false;
        for alpha in [1.0, 0.5, 0.25, 0.1] {
            let mut u_cand = Vec::with_capacity(h_steps);
            let mut x_cur = prob.x0.to_vec();
            for t in 0..h_steps {
                let dx: Vec<f64> = x_cur
                    .iter()
                    .zip(x_seq[t].iter())
                    .map(|(a, b)| a - b)
                    .collect();
                let fb = mat_vec(m, n, &big_ks[t], &dx);
                let mut u_next = Vec::with_capacity(m);
                for j in 0..m {
                    let (lo, hi) = prob.bounds[j];
                    let cand = u_seq[t][j] + alpha * ks[t][j] + fb[j];
                    u_next.push(if cand.is_finite() {
                        cand.clamp(lo, hi)
                    } else {
                        u_seq[t][j]
                    });
                }
                let ax = mat_vec(n, n, prob.f_x, &x_cur);
                let bu = mat_vec(n, m, prob.f_u, &u_next);
                x_cur = (0..n).map(|i| ax[i] + bu[i] + prob.f_c[i]).collect();
                u_cand.push(u_next);
            }
            let (x_cand, c_cand) = rollout(&u_cand);
            // Reject 1-8 ULP floating-point noise while preserving quadratic O(delta^2) progress near optimum.
            let noise_floor = 8.0 * f64::EPSILON * total_cost.abs().max(1.0);
            let x_finite = x_cand.iter().all(|x| x.iter().all(|v| v.is_finite()));
            if x_finite && c_cand.is_finite() && total_cost - c_cand > noise_floor {
                u_seq = u_cand;
                x_seq = x_cand;
                total_cost = c_cand;
                mu = (mu * 0.5).max(1e-4);
                accepted = true;
                break;
            }
        }
        if !accepted {
            termination_reason = if max_projected_step <= step_tol {
                IlqrTerminationReason::Converged
            } else {
                IlqrTerminationReason::LineSearchStalled
            };
            break;
        }
    }
    if !had_valid_backward || !last_max_proj_step.is_finite() || !total_cost.is_finite() {
        return Err(IlqrError::NumericalFailure {
            iteration: iterations_run,
            mu,
        });
    }
    Ok(IlqrSolution {
        controls: u_seq,
        initial_cost,
        final_cost: total_cost,
        iterations_run,
        final_mu: mu,
        max_projected_step: last_max_proj_step,
        termination_reason,
        converged: termination_reason == IlqrTerminationReason::Converged,
    })
}

fn safe_clamp_control(v: f64, lo: f64, hi: f64) -> f64 {
    if lo.is_finite() && hi.is_finite() && lo <= hi {
        if v.is_finite() {
            v.clamp(lo, hi)
        } else {
            // Avoid intermediate overflow on extreme finite bounds such as (-f64::MAX, f64::MAX).
            0.5 * lo + 0.5 * hi
        }
    } else {
        // Malformed bounds (NaN, Inf, or lo > hi): never call f64::clamp, which panics.
        0.0
    }
}

/// Backward-compatible wrapper returning a panic-free finite fallback on error:
/// - Entries with valid finite bounds (`lo <= hi`) clamp finite controls to `[lo, hi]`
///   and replace non-finite controls with the overflow-safe midpoint `0.5 * lo + 0.5 * hi`.
/// - Entries with malformed bounds (`NaN`, `Inf`, or `lo > hi`) return `0.0` without panicking.
/// - Mismatched row/bound lengths truncate cleanly to `u.len().min(prob.bounds.len())`.
///
/// Prefer [`solve_ilqr_checked`] in safety-critical callers so invalid inputs,
/// stalled line searches, and exhausted iteration budgets are never mistaken for
/// converged optimized actions.
pub fn solve_ilqr(prob: &IlqrProblem<'_>, u_init: &[Vec<f64>]) -> Vec<Vec<f64>> {
    match solve_ilqr_checked(prob, u_init) {
        Ok(sol) => sol.controls,
        Err(_) => u_init
            .iter()
            .map(|u| {
                u.iter()
                    .zip(prob.bounds.iter())
                    .map(|(&v, &(lo, hi))| safe_clamp_control(v, lo, hi))
                    .collect()
            })
            .collect(),
    }
}

/// Feedback Riccati iLQR controller for unstable balancing & 3D SE(3) rigid-body worlds.
#[derive(Clone, Debug, Default)]
pub struct IterativeLQRPlanner {
    pub models: BTreeMap<String, LocalAffineDynamics>,
    pub se3_models: BTreeMap<String, SE3BodyDynamics>,
    warm_u: BTreeMap<String, Vec<Vec<f64>>>,
}

impl IterativeLQRPlanner {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset_episode(&mut self, retain_knowledge: bool) {
        self.warm_u.clear();
        if !retain_knowledge {
            self.models.clear();
            self.se3_models.clear();
        }
    }

    /// Assimilate one `R^n` transition step into the action's local affine model.
    pub fn assimilate_vector(
        &mut self,
        action_id: &str,
        bounds: &[(f64, f64)],
        x_prev: &[f64],
        u_vec: &[f64],
        x_curr: &[f64],
    ) -> Result<(), &'static str> {
        let n = x_prev.len();
        if n == 0 || x_curr.len() != n {
            return Err("state dimension mismatch");
        }
        if !self
            .models
            .get(action_id)
            .is_some_and(|md| md.state_dim == n && md.action_dim == bounds.len())
        {
            self.models.insert(
                action_id.to_string(),
                LocalAffineDynamics::new(n, bounds.to_vec())?,
            );
        }
        let dx: Vec<f64> = x_curr
            .iter()
            .zip(x_prev.iter())
            .map(|(c, p)| c - p)
            .collect();
        self.models
            .get_mut(action_id)
            .expect("inserted above")
            .update(x_prev, u_vec, &dx)
    }

    /// Synthesize the next stabilizing feedback action via Riccati iLQR around the learned affine model.
    #[allow(clippy::too_many_arguments)]
    pub fn synthesize_vector(
        &mut self,
        action_id: &str,
        bounds: &[(f64, f64)],
        x0: &[f64],
        x_ref: &[f64],
        q_diag: &[f64],
        horizon: usize,
        iters: usize,
    ) -> Result<Vec<f64>, &'static str> {
        let n = x0.len();
        let m = bounds.len();
        if n == 0 || m == 0 || x_ref.len() != n || q_diag.len() != n {
            return Err("iLQR dimension mismatch");
        }
        let dyn_model = self
            .models
            .get(action_id)
            .ok_or("missing dynamics model for action_id")?;
        if dyn_model.state_dim != n || dyn_model.action_dim != m {
            return Err("iLQR model dimension mismatch");
        }
        let dim = n + m + 1;
        let mut f_x = vec![0.0; n * n];
        let mut f_u = vec![0.0; n * m];
        let mut f_c = vec![0.0; n];
        for i in 0..n {
            f_x[i * n + i] = 1.0;
            for j in 0..n {
                f_x[i * n + j] += dyn_model.weights[i * dim + j];
            }
            for j in 0..m {
                f_u[i * m + j] = dyn_model.weights[i * dim + n + j];
            }
            f_c[i] = dyn_model.weights[i * dim + n + m];
        }
        let q_f_diag: Vec<f64> = q_diag.iter().map(|&q| q * 3.0).collect();
        let r_diag: Vec<f64> = bounds
            .iter()
            .map(|&(lo, hi)| {
                let hs = (0.5 * (hi - lo)).max(1e-3);
                0.02 / (hs * hs)
            })
            .collect();
        let q_lin = vec![0.0; n];
        let h_steps = horizon.max(6);
        let mids: Vec<f64> = bounds.iter().map(|&(lo, hi)| 0.5 * (lo + hi)).collect();
        let u_init = match self.warm_u.get(action_id) {
            Some(prev) if prev.len() == h_steps && prev[0].len() == m => {
                let mut shifted = prev[1..].to_vec();
                shifted.push(prev[h_steps - 1].clone());
                shifted
            }
            _ => vec![mids; h_steps],
        };
        let prob = IlqrProblem {
            state_dim: n,
            action_dim: m,
            f_x: &f_x,
            f_u: &f_u,
            f_c: &f_c,
            x0,
            x_ref,
            q_diag,
            q_f_diag: &q_f_diag,
            r_diag: &r_diag,
            q_lin: &q_lin,
            bounds,
            iters: iters.max(1),
        };
        let sol = solve_ilqr_checked(&prob, &u_init).map_err(|e| match e {
            IlqrError::InvalidDimensions(m) => m,
            IlqrError::InvalidBounds => "invalid iLQR bounds",
            IlqrError::NonPositiveControlCost => "iLQR control cost must be strictly positive",
            IlqrError::NonFiniteInput(f) => f,
            IlqrError::NumericalFailure { .. } => "iLQR numerical failure",
        })?;
        let first = sol.controls[0].clone();
        self.warm_u.insert(action_id.to_string(), sol.controls);
        Ok(first)
    }
}
