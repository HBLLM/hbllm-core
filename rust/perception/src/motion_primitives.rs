//! Layer-0 pure-Rust kinematic segmentation, fitting, synthesis, and residual ALUs.

use std::f64::consts::PI;

pub type SynthesizedPose = (f64, f64, f64, f64, f64);

#[derive(Debug, Clone, PartialEq)]
pub struct ExtractedMotionSegment {
    pub kind: String,
    pub start_s: f64,
    pub duration_s: f64,
    pub x0: f64,
    pub y0: f64,
    pub z0: f64,
    pub vx: f64,
    pub vy: f64,
    pub vz: f64,
    pub ax: f64,
    pub ay: f64,
    pub az: f64,
    pub rot0: f64,
    pub omega: f64,
    pub amplitude: f64,
    pub freq_hz: f64,
    pub phase_rad: f64,
    pub axis_x: f64,
    pub axis_y: f64,
    pub radius: f64,
    pub confidence: f64,
}

fn solve_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Option<[f64; 3]> {
    for col in 0..3 {
        let mut piv = col;
        let mut best = a[col][col].abs();
        for (row, r_vals) in a.iter().enumerate().skip(col + 1) {
            if r_vals[col].abs() > best {
                best = r_vals[col].abs();
                piv = row;
            }
        }
        if best < 1e-12 {
            return None;
        }
        if piv != col {
            a.swap(piv, col);
            b.swap(piv, col);
        }
        let div = a[col][col];
        for val in &mut a[col][col..3] {
            *val /= div;
        }
        b[col] /= div;
        let piv_row = a[col];
        for row in 0..3 {
            if row == col {
                continue;
            }
            let factor = a[row][col];
            for (elem, &pv) in a[row][col..3].iter_mut().zip(&piv_row[col..3]) {
                *elem -= factor * pv;
            }
            b[row] -= factor * b[col];
        }
    }
    Some(b)
}

fn fit_linear_1d(ts: &[f64], vs: &[f64]) -> (f64, f64, f64) {
    let n = ts.len();
    if n == 0 {
        return (0.0, 0.0, 0.0);
    }
    if n == 1 {
        return (vs[0], 0.0, 0.0);
    }
    let nf = n as f64;
    let mt = ts.iter().sum::<f64>() / nf;
    let mv = vs.iter().sum::<f64>() / nf;
    let mut den = 0.0;
    let mut num = 0.0;
    for i in 0..n {
        let dt = ts[i] - mt;
        den += dt * dt;
        num += dt * (vs[i] - mv);
    }
    let v = if den > 1e-12 { num / den } else { 0.0 };
    let x0 = mv - v * mt;
    let mse = (0..n)
        .map(|i| {
            let err = vs[i] - (x0 + v * ts[i]);
            err * err
        })
        .sum::<f64>()
        / nf;
    (x0, v, mse.sqrt())
}

fn fit_quad_1d(ts: &[f64], vs: &[f64]) -> Option<(f64, f64, f64, f64)> {
    if ts.len() < 4 {
        return None;
    }
    let mut s0 = 0.0;
    let mut s1 = 0.0;
    let mut s2 = 0.0;
    let mut s3 = 0.0;
    let mut s4 = 0.0;
    let mut b0 = 0.0;
    let mut b1 = 0.0;
    let mut b2 = 0.0;
    for (&t, &y) in ts.iter().zip(vs.iter()) {
        let t2 = t * t;
        s0 += 1.0;
        s1 += t;
        s2 += t2;
        s3 += t2 * t;
        s4 += t2 * t2;
        b0 += y;
        b1 += t * y;
        b2 += t2 * y;
    }
    let mat = [[s0, s1, s2], [s1, s2, s3], [s2, s3, s4]];
    let coef = solve_3x3(mat, [b0, b1, b2])?;
    let c0 = coef[0];
    let c1 = coef[1];
    let a_val = coef[2] * 2.0;
    let mse = ts
        .iter()
        .zip(vs.iter())
        .map(|(&t, &y)| {
            let err = y - (c0 + c1 * t + 0.5 * a_val * t * t);
            err * err
        })
        .sum::<f64>()
        / (ts.len() as f64);
    Some((c0, c1, a_val, mse.sqrt()))
}

fn finite_diff_kinematics(
    ts: &[f64],
    xs: &[f64],
    ys: &[f64],
    zs: &[f64],
) -> (Vec<[f64; 3]>, Vec<[f64; 3]>) {
    let n = ts.len();
    let mut vel = vec![[0.0; 3]; n];
    if n >= 2 {
        for i in 0..n {
            if i == 0 {
                let dt = (ts[1] - ts[0]).max(1e-4);
                vel[i] = [
                    (xs[1] - xs[0]) / dt,
                    (ys[1] - ys[0]) / dt,
                    (zs[1] - zs[0]) / dt,
                ];
            } else if i == n - 1 {
                let dt = (ts[n - 1] - ts[n - 2]).max(1e-4);
                vel[i] = [
                    (xs[n - 1] - xs[n - 2]) / dt,
                    (ys[n - 1] - ys[n - 2]) / dt,
                    (zs[n - 1] - zs[n - 2]) / dt,
                ];
            } else {
                let dt = (ts[i + 1] - ts[i - 1]).max(1e-4);
                vel[i] = [
                    (xs[i + 1] - xs[i - 1]) / dt,
                    (ys[i + 1] - ys[i - 1]) / dt,
                    (zs[i + 1] - zs[i - 1]) / dt,
                ];
            }
        }
    }
    let mut acc = vec![[0.0; 3]; n];
    if n >= 2 {
        for i in 0..n {
            if i == 0 {
                let dt = (ts[1] - ts[0]).max(1e-4);
                acc[i] = [
                    (vel[1][0] - vel[0][0]) / dt,
                    (vel[1][1] - vel[0][1]) / dt,
                    (vel[1][2] - vel[0][2]) / dt,
                ];
            } else if i == n - 1 {
                let dt = (ts[n - 1] - ts[n - 2]).max(1e-4);
                acc[i] = [
                    (vel[n - 1][0] - vel[n - 2][0]) / dt,
                    (vel[n - 1][1] - vel[n - 2][1]) / dt,
                    (vel[n - 1][2] - vel[n - 2][2]) / dt,
                ];
            } else {
                let dt = (ts[i + 1] - ts[i - 1]).max(1e-4);
                acc[i] = [
                    (vel[i + 1][0] - vel[i - 1][0]) / dt,
                    (vel[i + 1][1] - vel[i - 1][1]) / dt,
                    (vel[i + 1][2] - vel[i - 1][2]) / dt,
                ];
            }
        }
    }
    (vel, acc)
}

fn try_fit_orbit(ts: &[f64], xs: &[f64], ys: &[f64], z0: f64) -> Option<ExtractedMotionSegment> {
    let n = ts.len();
    if n < 8 {
        return None;
    }
    let dur = (ts[n - 1] - ts[0]).max(0.0);
    if dur <= 1e-6 {
        return None;
    }
    let nf = n as f64;
    // Algebraic Kåsa circle fit: (2*cx)*x + (2*cy)*y + d = x^2 + y^2
    let mut sx = 0.0;
    let mut sy = 0.0;
    let mut sxx = 0.0;
    let mut syy = 0.0;
    let mut sxy = 0.0;
    let mut sxr = 0.0;
    let mut syr = 0.0;
    let mut sr = 0.0;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let r2 = x * x + y * y;
        sx += x;
        sy += y;
        sxx += x * x;
        syy += y * y;
        sxy += x * y;
        sxr += x * r2;
        syr += y * r2;
        sr += r2;
    }
    let coef = solve_3x3(
        [[sxx, sxy, sx], [sxy, syy, sy], [sx, sy, nf]],
        [sxr, syr, sr],
    )?;
    let cx = 0.5 * coef[0];
    let cy = 0.5 * coef[1];

    let radii: Vec<f64> = (0..n).map(|i| (xs[i] - cx).hypot(ys[i] - cy)).collect();
    let mean_r = radii.iter().sum::<f64>() / nf;
    if mean_r < 4.0 || !mean_r.is_finite() {
        return None;
    }
    let r_var = radii
        .iter()
        .map(|&r| (r - mean_r) * (r - mean_r))
        .sum::<f64>()
        / nf;
    let r_cv = r_var.sqrt() / mean_r;
    if r_cv > 0.14 {
        return None;
    }

    // Unwrap angles cleanly to verify steady orbital angular velocity
    let mut angles = Vec::with_capacity(n);
    angles.push((ys[0] - cy).atan2(xs[0] - cx));
    for i in 1..n {
        let raw = (ys[i] - cy).atan2(xs[i] - cx);
        let prev = angles[i - 1];
        let mut diff = raw - prev;
        while diff > PI {
            diff -= 2.0 * PI;
        }
        while diff < -PI {
            diff += 2.0 * PI;
        }
        angles.push(prev + diff);
    }
    let sweep = angles[n - 1] - angles[0];
    if sweep.abs() < 1.2 {
        return None;
    }

    let dt_arr: Vec<f64> = ts.iter().map(|&t| t - ts[0]).collect();
    let (phase_fit, omega_fit, ang_rmse) = fit_linear_1d(&dt_arr, &angles);
    if ang_rmse > 0.25 {
        return None;
    }
    Some(ExtractedMotionSegment {
        kind: "orbit".to_string(),
        start_s: ts[0],
        duration_s: dur,
        x0: cx,
        y0: cy,
        z0,
        vx: 0.0,
        vy: 0.0,
        vz: 0.0,
        ax: 0.0,
        ay: 0.0,
        az: 0.0,
        rot0: 0.0,
        omega: omega_fit,
        amplitude: 0.0,
        freq_hz: omega_fit.abs() / (2.0 * PI),
        phase_rad: phase_fit,
        axis_x: 1.0,
        axis_y: 0.0,
        radius: mean_r,
        confidence: (0.95 - r_cv).clamp(0.7, 0.98),
    })
}

fn try_fit_oscillate(
    ts: &[f64],
    xs: &[f64],
    ys: &[f64],
    zs: &[f64],
) -> Option<ExtractedMotionSegment> {
    let n = ts.len();
    if n < 6 {
        return None;
    }
    let dur = (ts[n - 1] - ts[0]).max(0.0);
    if dur <= 1e-6 {
        return None;
    }
    let disp =
        ((xs[n - 1] - xs[0]).powi(2) + (ys[n - 1] - ys[0]).powi(2) + (zs[n - 1] - zs[0]).powi(2))
            .sqrt();
    let span_x = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max)
        - xs.iter().copied().fold(f64::INFINITY, f64::min);
    let span_y = ys.iter().copied().fold(f64::NEG_INFINITY, f64::max)
        - ys.iter().copied().fold(f64::INFINITY, f64::min);
    let span_dom = span_x.max(span_y);
    if span_dom < 3.0 || disp >= span_dom * 0.85 {
        return None;
    }

    let (dom_vals, ax_u, ay_u) = if span_x >= span_y {
        (xs, 1.0, 0.0)
    } else {
        (ys, 0.0, 1.0)
    };
    let dom_mean = dom_vals.iter().sum::<f64>() / (n as f64);
    let centered: Vec<f64> = dom_vals.iter().map(|&v| v - dom_mean).collect();
    let zero_crossings = (1..n)
        .filter(|&i| centered[i - 1] * centered[i] < 0.0)
        .count();
    if zero_crossings < 3 {
        return None;
    }

    let amp = span_dom * 0.5;
    let est_freq = ((zero_crossings as f64) * 0.5 / dur.max(1e-4)).max(0.1);
    let ratio = (centered[0] / amp.max(1e-6)).clamp(-1.0, 1.0);
    let mut phase = ratio.asin();
    if n >= 2 && centered[1] < centered[0] && centered[0] >= 0.0 {
        phase = PI - phase;
    }
    let nf = n as f64;
    Some(ExtractedMotionSegment {
        kind: "oscillate".to_string(),
        start_s: ts[0],
        duration_s: dur,
        x0: xs.iter().sum::<f64>() / nf,
        y0: ys.iter().sum::<f64>() / nf,
        z0: zs.iter().sum::<f64>() / nf,
        vx: 0.0,
        vy: 0.0,
        vz: 0.0,
        ax: 0.0,
        ay: 0.0,
        az: 0.0,
        rot0: 0.0,
        omega: 0.0,
        amplitude: amp,
        freq_hz: est_freq,
        phase_rad: phase,
        axis_x: ax_u,
        axis_y: ay_u,
        radius: 0.0,
        confidence: 0.90,
    })
}

fn classify_segment(
    ts: &[f64],
    xs: &[f64],
    ys: &[f64],
    zs: &[f64],
    rots: &[f64],
    speed_threshold: f64,
    accel_threshold: f64,
) -> ExtractedMotionSegment {
    let n = ts.len();
    let t0 = ts[0];
    let dur = (ts[n - 1] - t0).max(0.0);
    if n <= 1 || dur <= 1e-9 {
        return ExtractedMotionSegment {
            kind: "rest".to_string(),
            start_s: t0,
            duration_s: dur,
            x0: xs[0],
            y0: ys[0],
            z0: zs[0],
            vx: 0.0,
            vy: 0.0,
            vz: 0.0,
            ax: 0.0,
            ay: 0.0,
            az: 0.0,
            rot0: rots[0],
            omega: 0.0,
            amplitude: 0.0,
            freq_hz: 0.0,
            phase_rad: 0.0,
            axis_x: 1.0,
            axis_y: 0.0,
            radius: 0.0,
            confidence: 0.90,
        };
    }

    if let Some(orb) = try_fit_orbit(ts, xs, ys, zs[0]) {
        return orb;
    }
    if let Some(osc) = try_fit_oscillate(ts, xs, ys, zs) {
        return osc;
    }

    let (vel, acc) = finite_diff_kinematics(ts, xs, ys, zs);
    let speeds: Vec<f64> = vel
        .iter()
        .map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt())
        .collect();
    let accs: Vec<f64> = acc
        .iter()
        .map(|a| (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt())
        .collect();
    let mean_spd = speeds.iter().sum::<f64>() / (n as f64);
    let max_spd = speeds.iter().copied().fold(0.0, f64::max);
    let max_acc = accs.iter().copied().fold(0.0, f64::max);

    let disp =
        ((xs[n - 1] - xs[0]).powi(2) + (ys[n - 1] - ys[0]).powi(2) + (zs[n - 1] - zs[0]).powi(2))
            .sqrt();
    let rot_delta = rots[n - 1] - rots[0];

    if rot_delta.abs() >= 0.25 && disp < 8.0 {
        return ExtractedMotionSegment {
            kind: "rotate".to_string(),
            start_s: t0,
            duration_s: dur,
            x0: xs[0],
            y0: ys[0],
            z0: zs[0],
            vx: 0.0,
            vy: 0.0,
            vz: 0.0,
            ax: 0.0,
            ay: 0.0,
            az: 0.0,
            rot0: rots[0],
            omega: rot_delta / dur,
            amplitude: 0.0,
            freq_hz: 0.0,
            phase_rad: 0.0,
            axis_x: 1.0,
            axis_y: 0.0,
            radius: 0.0,
            confidence: 0.90,
        };
    }

    let dt_arr: Vec<f64> = ts.iter().map(|&t| t - t0).collect();
    let (x0_l, vx_l, ex_l) = fit_linear_1d(&dt_arr, xs);
    let (y0_l, vy_l, ey_l) = fit_linear_1d(&dt_arr, ys);
    let (z0_l, vz_l, ez_l) = fit_linear_1d(&dt_arr, zs);
    let lin_rmse = (ex_l * ex_l + ey_l * ey_l + ez_l * ez_l).sqrt();

    if let (
        Some((x0_q, vx_q, ax_q, ex_q)),
        Some((y0_q, vy_q, ay_q, ey_q)),
        Some((z0_q, vz_q, az_q, ez_q)),
    ) = (
        fit_quad_1d(&dt_arr, xs),
        fit_quad_1d(&dt_arr, ys),
        fit_quad_1d(&dt_arr, zs),
    ) {
        let quad_rmse = (ex_q * ex_q + ey_q * ey_q + ez_q * ez_q).sqrt();
        let a_mag = (ax_q * ax_q + ay_q * ay_q + az_q * az_q).sqrt();
        if a_mag >= accel_threshold && quad_rmse < lin_rmse * 0.65 && quad_rmse < 3.0 {
            return ExtractedMotionSegment {
                kind: "translate".to_string(),
                start_s: t0,
                duration_s: dur,
                x0: x0_q,
                y0: y0_q,
                z0: z0_q,
                vx: vx_q,
                vy: vy_q,
                vz: vz_q,
                ax: ax_q,
                ay: ay_q,
                az: az_q,
                rot0: rots[0],
                omega: rot_delta / dur,
                amplitude: 0.0,
                freq_hz: 0.0,
                phase_rad: 0.0,
                axis_x: 1.0,
                axis_y: 0.0,
                radius: 0.0,
                confidence: 0.92,
            };
        }
    }

    if n >= 4 && max_acc > 3.0 * mean_spd.max(1.0) && max_spd >= 4.0 && lin_rmse > 1.5 {
        let mut peak_idx = 0;
        let mut best_a = -1.0;
        for (i, &a) in accs.iter().enumerate() {
            if a > best_a {
                best_a = a;
                peak_idx = i;
            }
        }
        return ExtractedMotionSegment {
            kind: "impulse".to_string(),
            start_s: t0,
            duration_s: dur,
            x0: xs[0],
            y0: ys[0],
            z0: zs[0],
            vx: vel[peak_idx][0],
            vy: vel[peak_idx][1],
            vz: vel[peak_idx][2],
            ax: acc[peak_idx][0],
            ay: acc[peak_idx][1],
            az: acc[peak_idx][2],
            rot0: rots[0],
            omega: 0.0,
            amplitude: 0.0,
            freq_hz: 0.0,
            phase_rad: 0.0,
            axis_x: 1.0,
            axis_y: 0.0,
            radius: 0.0,
            confidence: 0.84,
        };
    }

    if disp >= 2.0 || mean_spd >= speed_threshold {
        return ExtractedMotionSegment {
            kind: "translate".to_string(),
            start_s: t0,
            duration_s: dur,
            x0: x0_l,
            y0: y0_l,
            z0: z0_l,
            vx: vx_l,
            vy: vy_l,
            vz: vz_l,
            ax: 0.0,
            ay: 0.0,
            az: 0.0,
            rot0: rots[0],
            omega: rot_delta / dur,
            amplitude: 0.0,
            freq_hz: 0.0,
            phase_rad: 0.0,
            axis_x: 1.0,
            axis_y: 0.0,
            radius: 0.0,
            confidence: 0.92,
        };
    }

    ExtractedMotionSegment {
        kind: "rest".to_string(),
        start_s: t0,
        duration_s: dur,
        x0: xs[0],
        y0: ys[0],
        z0: zs[0],
        vx: 0.0,
        vy: 0.0,
        vz: 0.0,
        ax: 0.0,
        ay: 0.0,
        az: 0.0,
        rot0: rots[0],
        omega: 0.0,
        amplitude: 0.0,
        freq_hz: 0.0,
        phase_rad: 0.0,
        axis_x: 1.0,
        axis_y: 0.0,
        radius: 0.0,
        confidence: 0.91,
    }
}

pub fn extract_motion_segments(
    timestamps: &[f64],
    xs: &[f64],
    ys: &[f64],
    zs: &[f64],
    rots: &[f64],
    speed_threshold: f64,
    accel_threshold: f64,
) -> Result<Vec<ExtractedMotionSegment>, String> {
    let n = timestamps.len();
    if n == 0 {
        return Err("timestamps must be non-empty".to_string());
    }
    if xs.len() != n || ys.len() != n || zs.len() != n || rots.len() != n {
        return Err("timestamps, xs, ys, zs, and rots must have identical length".to_string());
    }
    if speed_threshold < 0.0 || accel_threshold < 0.0 {
        return Err("thresholds must be non-negative".to_string());
    }

    // Check smooth global models first so orbit/oscillate/smooth parabolas stay atomic
    if let Some(orb) = try_fit_orbit(timestamps, xs, ys, zs[0]) {
        return Ok(vec![orb]);
    }
    if let Some(osc) = try_fit_oscillate(timestamps, xs, ys, zs) {
        return Ok(vec![osc]);
    }

    let (vel, _) = finite_diff_kinematics(timestamps, xs, ys, zs);
    let speeds: Vec<f64> = vel
        .iter()
        .map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt())
        .collect();

    // Check global quadratic fit cleanly before piecewise splitting
    if n >= 5 {
        let dt_arr: Vec<f64> = timestamps.iter().map(|&t| t - timestamps[0]).collect();
        let (_, _, ex_l) = fit_linear_1d(&dt_arr, xs);
        let (_, _, ey_l) = fit_linear_1d(&dt_arr, ys);
        let (_, _, ez_l) = fit_linear_1d(&dt_arr, zs);
        let lin_rmse = (ex_l * ex_l + ey_l * ey_l + ez_l * ez_l).sqrt();
        if let (Some((_, _, ax_q, ex_q)), Some((_, _, ay_q, ey_q)), Some((_, _, az_q, ez_q))) = (
            fit_quad_1d(&dt_arr, xs),
            fit_quad_1d(&dt_arr, ys),
            fit_quad_1d(&dt_arr, zs),
        ) {
            let quad_rmse = (ex_q * ex_q + ey_q * ey_q + ez_q * ez_q).sqrt();
            let a_mag = (ax_q * ax_q + ay_q * ay_q + az_q * az_q).sqrt();
            if a_mag >= accel_threshold && quad_rmse < lin_rmse * 0.55 && quad_rmse < 2.0 {
                return Ok(vec![classify_segment(
                    timestamps,
                    xs,
                    ys,
                    zs,
                    rots,
                    speed_threshold,
                    accel_threshold,
                )]);
            }
        }
    }

    // Piecewise split indices for multi-phase trajectories (min segment length = 3)
    let mut split_pts: Vec<usize> = vec![0];
    if n >= 7 {
        let mut last_split = 0usize;
        let moving: Vec<bool> = speeds.iter().map(|&s| s >= speed_threshold).collect();
        for i in 3..(n.saturating_sub(2)) {
            if i - last_split < 3 {
                continue;
            }
            let regime_change = moving[i] != moving[i - 1]
                && (i + 1 < n && moving[i + 1] == moving[i])
                && (i + 2 < n && moving[i + 2] == moving[i]);
            let mut sharp_turn = false;
            if moving[i - 1]
                && moving[i]
                && speeds[i - 1] >= speed_threshold * 1.5
                && speeds[i] >= speed_threshold * 1.5
            {
                let va = vel[i - 1];
                let vb = vel[i];
                let dot = va[0] * vb[0] + va[1] * vb[1] + va[2] * vb[2];
                let cos_a = dot / (speeds[i - 1] * speeds[i]).max(1e-9);
                if cos_a < 0.35 {
                    sharp_turn = true;
                }
            }
            if regime_change || sharp_turn {
                split_pts.push(i);
                last_split = i;
            }
        }
    }
    split_pts.push(n);

    let mut out = Vec::new();
    for w in split_pts.windows(2) {
        let a = w[0];
        let b = w[1];
        if b <= a {
            continue;
        }
        out.push(classify_segment(
            &timestamps[a..b],
            &xs[a..b],
            &ys[a..b],
            &zs[a..b],
            &rots[a..b],
            speed_threshold,
            accel_threshold,
        ));
    }
    if out.is_empty() {
        out.push(classify_segment(
            timestamps,
            xs,
            ys,
            zs,
            rots,
            speed_threshold,
            accel_threshold,
        ));
    }
    Ok(out)
}

pub fn synthesize_motion_track(
    segments: &[ExtractedMotionSegment],
    timestamps: &[f64],
) -> Result<Vec<SynthesizedPose>, String> {
    if segments.is_empty() {
        return Err("segments must be non-empty".to_string());
    }
    let mut sorted = segments.to_vec();
    sorted.sort_by(|a, b| {
        a.start_s
            .partial_cmp(&b.start_s)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut out = Vec::with_capacity(timestamps.len());
    for &t in timestamps {
        let mut chosen = sorted.last().expect("non-empty segments");
        for seg in &sorted {
            if t >= seg.start_s - 1e-9 && t <= seg.start_s + seg.duration_s + 1e-9 {
                chosen = seg;
                break;
            }
            if t < seg.start_s {
                chosen = seg;
                break;
            }
        }
        let dt = (t - chosen.start_s).max(0.0);
        let pose = match chosen.kind.as_str() {
            "rest" => (t, chosen.x0, chosen.y0, chosen.z0, chosen.rot0),
            "rotate" => (
                t,
                chosen.x0,
                chosen.y0,
                chosen.z0,
                chosen.rot0 + chosen.omega * dt,
            ),
            "oscillate" => {
                let ang = 2.0 * PI * chosen.freq_hz * dt + chosen.phase_rad;
                let disp = chosen.amplitude * ang.sin();
                let ax_n = chosen.axis_x.hypot(chosen.axis_y).max(1e-9);
                (
                    t,
                    chosen.x0 + disp * (chosen.axis_x / ax_n),
                    chosen.y0 + disp * (chosen.axis_y / ax_n),
                    chosen.z0,
                    chosen.rot0,
                )
            }
            "orbit" => {
                let ang = chosen.omega * dt + chosen.phase_rad;
                (
                    t,
                    chosen.x0 + chosen.radius * ang.cos(),
                    chosen.y0 + chosen.radius * ang.sin(),
                    chosen.z0,
                    chosen.rot0,
                )
            }
            _ => (
                t,
                chosen.x0 + chosen.vx * dt + 0.5 * chosen.ax * dt * dt,
                chosen.y0 + chosen.vy * dt + 0.5 * chosen.ay * dt * dt,
                chosen.z0 + chosen.vz * dt + 0.5 * chosen.az * dt * dt,
                chosen.rot0 + chosen.omega * dt,
            ),
        };
        out.push(pose);
    }
    Ok(out)
}

pub fn compute_trajectory_residual(
    orig: &[(f64, f64, f64, f64)],
    recon: &[(f64, f64, f64, f64)],
    spatial_scale: f64,
) -> Result<(f64, f64), String> {
    if orig.is_empty() || recon.is_empty() {
        return Err("orig and recon trajectories must be non-empty".to_string());
    }
    let scale = spatial_scale.max(1.0);
    let orig_ts: Vec<f64> = orig.iter().map(|p| p.0).collect();
    let orig_xs: Vec<f64> = orig.iter().map(|p| p.1).collect();
    let orig_ys: Vec<f64> = orig.iter().map(|p| p.2).collect();
    let orig_zs: Vec<f64> = orig.iter().map(|p| p.3).collect();
    let (ov, _) = finite_diff_kinematics(&orig_ts, &orig_xs, &orig_ys, &orig_zs);

    let r_ts: Vec<f64> = recon.iter().map(|p| p.0).collect();
    let r_xs: Vec<f64> = recon.iter().map(|p| p.1).collect();
    let r_ys: Vec<f64> = recon.iter().map(|p| p.2).collect();
    let r_zs: Vec<f64> = recon.iter().map(|p| p.3).collect();
    let (rv, _) = finite_diff_kinematics(&r_ts, &r_xs, &r_ys, &r_zs);

    let v_scale = ov
        .iter()
        .map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt())
        .fold(10.0, f64::max);

    let mut pos_sum = 0.0;
    let mut vel_sum = 0.0;
    for (idx, ko) in orig.iter().enumerate() {
        let mut best_ri = 0;
        let mut best_dt = f64::INFINITY;
        for (ri, kr) in recon.iter().enumerate() {
            let dt = (kr.0 - ko.0).abs();
            if dt < best_dt {
                best_dt = dt;
                best_ri = ri;
            }
        }
        let kr = recon[best_ri];
        let dp = ((ko.1 - kr.1).powi(2) + (ko.2 - kr.2).powi(2) + (ko.3 - kr.3).powi(2)).sqrt();
        pos_sum += (dp / scale).min(1.0);

        let dv = ((ov[idx][0] - rv[best_ri][0]).powi(2)
            + (ov[idx][1] - rv[best_ri][1]).powi(2)
            + (ov[idx][2] - rv[best_ri][2]).powi(2))
        .sqrt();
        vel_sum += (dv / v_scale).min(1.0);
    }

    let nf = orig.len() as f64;
    Ok((pos_sum / nf, vel_sum / nf))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ballistic_quadratic_fit_and_synthesis() {
        let ts: Vec<f64> = (0..12).map(|i| i as f64 * 0.1).collect();
        let xs: Vec<f64> = ts.iter().map(|&t| 10.0 + 30.0 * t).collect();
        let ys: Vec<f64> = ts
            .iter()
            .map(|&t| 20.0 + 10.0 * t + 0.5 * 98.0 * t * t)
            .collect();
        let zs = vec![0.0; ts.len()];
        let rots = vec![0.0; ts.len()];

        let segs = extract_motion_segments(&ts, &xs, &ys, &zs, &rots, 1.5, 5.0).unwrap();
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0].kind, "translate");
        assert!((segs[0].ay - 98.0).abs() < 1.0);

        let syn = synthesize_motion_track(&segs, &ts).unwrap();
        let orig: Vec<_> = ts
            .iter()
            .enumerate()
            .map(|(i, &t)| (t, xs[i], ys[i], zs[i]))
            .collect();
        let rec: Vec<_> = syn.iter().map(|p| (p.0, p.1, p.2, p.3)).collect();
        let (te, ke) = compute_trajectory_residual(&orig, &rec, 200.0).unwrap();
        assert!(te < 1e-6);
        assert!(ke < 1e-6);
    }

    #[test]
    fn test_circular_orbit_and_piecewise_stop_go() {
        let ts_o: Vec<f64> = (0..16).map(|i| i as f64 * 0.1).collect();
        let xs_o: Vec<f64> = ts_o
            .iter()
            .map(|&t| 100.0 + 40.0 * (2.0 * t).cos())
            .collect();
        let ys_o: Vec<f64> = ts_o
            .iter()
            .map(|&t| 80.0 + 40.0 * (2.0 * t).sin())
            .collect();
        let zs_o = vec![0.0; ts_o.len()];
        let rots_o = vec![0.0; ts_o.len()];
        let segs_o =
            extract_motion_segments(&ts_o, &xs_o, &ys_o, &zs_o, &rots_o, 1.5, 5.0).unwrap();
        assert_eq!(segs_o[0].kind, "orbit");
        assert!((segs_o[0].radius - 40.0).abs() < 1.0);

        // Piecewise rest -> translate -> rest
        let mut ts = Vec::new();
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        for i in 0..15 {
            let t = i as f64 * 0.1;
            ts.push(t);
            if i < 5 {
                xs.push(20.0);
            } else if i < 10 {
                xs.push(20.0 + 50.0 * (t - 0.4));
            } else {
                xs.push(20.0 + 50.0 * 0.5);
            }
            ys.push(50.0);
        }
        let zs = vec![0.0; ts.len()];
        let rots = vec![0.0; ts.len()];
        let segs = extract_motion_segments(&ts, &xs, &ys, &zs, &rots, 2.0, 5.0).unwrap();
        assert!(segs.len() >= 2);
        assert_eq!(segs[0].kind, "rest");
    }
}
