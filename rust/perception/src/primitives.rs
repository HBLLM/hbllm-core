//! Pure-Rust Layer-0 visual primitive extraction and synthesis residual ALU.
//!
//! Operates strictly on raw RGBA buffers with zero Python/GIL dependencies
//! and zero domain-specific semantic assumptions (Spelke cohesion & geometry only).

use std::collections::VecDeque;

/// Domain-blind geometric primitive extracted from a contiguous visual region.
#[derive(Debug, Clone, PartialEq)]
pub struct ExtractedPrimitive {
    pub kind: String,
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub cx: f32,
    pub cy: f32,
    pub area: u32,
    pub fill_ratio: f32,
    pub rgba: [u8; 4],
    pub points: Vec<(f32, f32)>,
    pub confidence: f32,
}

#[inline]
fn l1_rgb(a: [u8; 3], b: [u8; 3]) -> i32 {
    (a[0] as i32 - b[0] as i32).abs()
        + (a[1] as i32 - b[1] as i32).abs()
        + (a[2] as i32 - b[2] as i32).abs()
}

fn estimate_background_rgb(rgba: &[u8], width: u32, height: u32) -> [u8; 3] {
    let w = width as usize;
    let h = height as usize;
    // Quantize RGB into 16x16x16 bins (4096 buckets).
    let mut counts = vec![0u32; 4096];
    let mut sum_r = vec![0u64; 4096];
    let mut sum_g = vec![0u64; 4096];
    let mut sum_b = vec![0u64; 4096];

    let mut sample = |x: usize, y: usize| {
        let idx = (y * w + x) * 4;
        let r = rgba[idx];
        let g = rgba[idx + 1];
        let b = rgba[idx + 2];
        let bucket = (((r >> 4) as usize) << 8) | (((g >> 4) as usize) << 4) | ((b >> 4) as usize);
        counts[bucket] += 1;
        sum_r[bucket] += r as u64;
        sum_g[bucket] += g as u64;
        sum_b[bucket] += b as u64;
    };

    for x in 0..w {
        sample(x, 0);
        if h > 1 {
            sample(x, h - 1);
        }
    }
    for y in 1..h.saturating_sub(1) {
        sample(0, y);
        if w > 1 {
            sample(w - 1, y);
        }
    }

    let mut best_bucket = 0usize;
    let mut best_count = 0u32;
    for (bucket, &count) in counts.iter().enumerate() {
        if count > best_count {
            best_count = count;
            best_bucket = bucket;
        }
    }

    if best_count == 0 {
        return [rgba[0], rgba[1], rgba[2]];
    }

    let c = best_count as u64;
    [
        (sum_r[best_bucket] / c) as u8,
        (sum_g[best_bucket] / c) as u8,
        (sum_b[best_bucket] / c) as u8,
    ]
}

fn cross(o: (f32, f32), a: (f32, f32), b: (f32, f32)) -> f32 {
    (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
}

fn convex_hull(mut pts: Vec<(f32, f32)>) -> Vec<(f32, f32)> {
    if pts.len() <= 2 {
        return pts;
    }
    pts.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    pts.dedup_by(|a, b| (a.0 - b.0).abs() < 1e-4 && (a.1 - b.1).abs() < 1e-4);
    if pts.len() <= 2 {
        return pts;
    }

    let mut lower: Vec<(f32, f32)> = Vec::new();
    for &p in &pts {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0 {
            lower.pop();
        }
        lower.push(p);
    }

    let mut upper: Vec<(f32, f32)> = Vec::new();
    for &p in pts.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0 {
            upper.pop();
        }
        upper.push(p);
    }

    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

fn point_to_segment_dist(p: (f32, f32), a: (f32, f32), b: (f32, f32)) -> f32 {
    let dx = b.0 - a.0;
    let dy = b.1 - a.1;
    let len_sq = dx * dx + dy * dy;
    if len_sq < 1e-6 {
        return ((p.0 - a.0).powi(2) + (p.1 - a.1).powi(2)).sqrt();
    }
    let t = (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / len_sq).clamp(0.0, 1.0);
    let proj_x = a.0 + t * dx;
    let proj_y = a.1 + t * dy;
    ((p.0 - proj_x).powi(2) + (p.1 - proj_y).powi(2)).sqrt()
}

fn simplify_closed_polygon(hull: &[(f32, f32)], tolerance: f32) -> Vec<(f32, f32)> {
    if hull.len() <= 3 {
        return hull.to_vec();
    }
    let mut pts = hull.to_vec();
    loop {
        if pts.len() <= 3 {
            break;
        }
        let n = pts.len();
        let mut min_dist = f32::MAX;
        let mut min_idx = 0usize;
        for i in 0..n {
            let prev = pts[(i + n - 1) % n];
            let curr = pts[i];
            let next = pts[(i + 1) % n];
            let d = point_to_segment_dist(curr, prev, next);
            if d < min_dist {
                min_dist = d;
                min_idx = i;
            }
        }
        if min_dist <= tolerance {
            pts.remove(min_idx);
        } else {
            break;
        }
    }
    pts
}

fn farthest_pair(pts: &[(f32, f32)]) -> ((f32, f32), (f32, f32), f32) {
    if pts.is_empty() {
        return ((0.0, 0.0), (0.0, 0.0), 0.0);
    }
    if pts.len() == 1 {
        return (pts[0], pts[0], 0.0);
    }
    let mut best_a = pts[0];
    let mut best_b = pts[1];
    let mut best_d2 = -1.0f32;
    for i in 0..pts.len() {
        for j in (i + 1)..pts.len() {
            let dx = pts[j].0 - pts[i].0;
            let dy = pts[j].1 - pts[i].1;
            let d2 = dx * dx + dy * dy;
            if d2 > best_d2 {
                best_d2 = d2;
                best_a = pts[i];
                best_b = pts[j];
            }
        }
    }
    (best_a, best_b, best_d2.max(0.0).sqrt())
}

/// Extract contiguous geometric primitives from an RGBA8 pixel buffer.
pub fn extract_primitives_from_rgba(
    rgba: &[u8],
    width: u32,
    height: u32,
    color_tolerance: u8,
    min_area: u32,
    max_regions: usize,
) -> Result<Vec<ExtractedPrimitive>, String> {
    if width == 0 || height == 0 {
        return Err("width and height must be positive".to_string());
    }
    let expected_len = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| "image dimensions overflow".to_string())?;
    if rgba.len() != expected_len {
        return Err(format!(
            "rgba buffer length {} does not match {}x{}x4 ({})",
            rgba.len(),
            width,
            height,
            expected_len
        ));
    }
    if min_area == 0 {
        return Err("min_area must be >= 1".to_string());
    }
    if max_regions == 0 {
        return Err("max_regions must be >= 1".to_string());
    }

    let bg = estimate_background_rgb(rgba, width, height);
    let tol = color_tolerance as i32;
    let w = width as usize;
    let h = height as usize;
    let total = w * h;

    let mut is_fg = vec![false; total];
    for (fg, px) in is_fg.iter_mut().zip(rgba.as_chunks::<4>().0.iter()) {
        if px[3] >= 16 && l1_rgb([px[0], px[1], px[2]], bg) > tol {
            *fg = true;
        }
    }

    let mut region_map = vec![0u32; total];
    let mut current_region_id = 0u32;
    let mut queue: VecDeque<usize> = VecDeque::new();
    let mut raw_regions: Vec<(u32, Vec<usize>)> = Vec::new();

    for start in 0..total {
        if !is_fg[start] || region_map[start] != 0 {
            continue;
        }
        current_region_id += 1;
        let seed_off = start * 4;
        let seed_rgb = [rgba[seed_off], rgba[seed_off + 1], rgba[seed_off + 2]];
        region_map[start] = current_region_id;
        queue.push_back(start);

        let mut pixels: Vec<usize> = Vec::new();
        while let Some(idx) = queue.pop_front() {
            pixels.push(idx);
            let px = idx % w;
            let py = idx / w;

            let neighbors = [
                if px > 0 { Some(idx - 1) } else { None },
                if px + 1 < w { Some(idx + 1) } else { None },
                if py > 0 { Some(idx - w) } else { None },
                if py + 1 < h { Some(idx + w) } else { None },
            ];
            for n_idx in neighbors.into_iter().flatten() {
                if !is_fg[n_idx] || region_map[n_idx] != 0 {
                    continue;
                }
                let n_off = n_idx * 4;
                let n_rgb = [rgba[n_off], rgba[n_off + 1], rgba[n_off + 2]];
                if l1_rgb(n_rgb, seed_rgb) <= tol {
                    region_map[n_idx] = current_region_id;
                    queue.push_back(n_idx);
                }
            }
        }

        if (pixels.len() as u32) >= min_area {
            raw_regions.push((current_region_id, pixels));
        }
    }

    raw_regions.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| a.1[0].cmp(&b.1[0])));
    raw_regions.truncate(max_regions);

    let mut primitives = Vec::with_capacity(raw_regions.len());

    for (reg_id, pixels) in raw_regions {
        let area = pixels.len() as u32;
        let mut min_x = w;
        let mut max_x = 0usize;
        let mut min_y = h;
        let mut max_y = 0usize;
        let mut sum_x = 0u64;
        let mut sum_y = 0u64;
        let mut sum_r = 0u64;
        let mut sum_g = 0u64;
        let mut sum_b = 0u64;
        let mut sum_a = 0u64;

        let mut boundary_pts: Vec<(f32, f32)> = Vec::new();

        for &idx in &pixels {
            let px = idx % w;
            let py = idx / w;
            min_x = min_x.min(px);
            max_x = max_x.max(px);
            min_y = min_y.min(py);
            max_y = max_y.max(py);
            sum_x += px as u64;
            sum_y += py as u64;

            let off = idx * 4;
            sum_r += rgba[off] as u64;
            sum_g += rgba[off + 1] as u64;
            sum_b += rgba[off + 2] as u64;
            sum_a += rgba[off + 3] as u64;

            let is_boundary = px == 0
                || px + 1 == w
                || py == 0
                || py + 1 == h
                || region_map[idx - 1] != reg_id
                || region_map[idx + 1] != reg_id
                || region_map[idx - w] != reg_id
                || region_map[idx + w] != reg_id;

            if is_boundary {
                boundary_pts.push((px as f32 + 0.5, py as f32 + 0.5));
            }
        }

        let x = min_x as f32;
        let y = min_y as f32;
        let bw = (max_x - min_x + 1) as f32;
        let bh = (max_y - min_y + 1) as f32;
        let area_f = area as f32;
        let cx = (sum_x as f32 / area_f) + 0.5;
        let cy = (sum_y as f32 / area_f) + 0.5;
        let fill_ratio = (area_f / (bw * bh).max(1.0)).min(1.0);
        let aspect = bw.max(bh) / bw.min(bh).max(1.0);

        let mean_rgba = [
            (sum_r / area as u64) as u8,
            (sum_g / area as u64) as u8,
            (sum_b / area as u64) as u8,
            (sum_a / area as u64) as u8,
        ];

        // Evaluate radial fit against inscribed ellipse centered in bounding box.
        let box_cx = x + bw * 0.5;
        let box_cy = y + bh * 0.5;
        let rx = (bw * 0.5).max(0.5);
        let ry = (bh * 0.5).max(0.5);

        let mut radial_sq_err = 0.0f32;
        for &(bx, by) in &boundary_pts {
            let dx = (bx - box_cx) / rx;
            let dy = (by - box_cy) / ry;
            let r_norm = (dx * dx + dy * dy).sqrt();
            let diff = r_norm - 1.0;
            radial_sq_err += diff * diff;
        }
        let radial_rmse = if boundary_pts.is_empty() {
            1.0
        } else {
            (radial_sq_err / boundary_pts.len() as f32).sqrt()
        };

        let hull = convex_hull(boundary_pts);
        let (p_start, p_end, hull_span) = farthest_pair(&hull);
        let minor_thickness = area_f / hull_span.max(1.0);

        let (kind, points, confidence) = if (aspect >= 5.0 && bw.min(bh) <= 10.0)
            || (fill_ratio < 0.35 && hull_span >= 8.0 && minor_thickness <= 12.0)
        {
            (
                "line".to_string(),
                vec![p_start, p_end],
                (1.0 - (minor_thickness / 16.0).min(0.4)).clamp(0.5, 1.0),
            )
        } else if fill_ratio >= 0.88 {
            (
                "rect".to_string(),
                vec![(x, y), (x + bw, y), (x + bw, y + bh), (x, y + bh)],
                fill_ratio.clamp(0.5, 1.0),
            )
        } else if (0.68..0.88).contains(&fill_ratio) && radial_rmse <= 0.22 {
            let sampled = simplify_closed_polygon(&hull, 1.0);
            (
                "ellipse".to_string(),
                sampled,
                (1.0 - radial_rmse).clamp(0.5, 1.0),
            )
        } else {
            let simplified = simplify_closed_polygon(&hull, 1.75);
            ("polygon".to_string(), simplified, 0.85)
        };

        primitives.push(ExtractedPrimitive {
            kind,
            x,
            y,
            w: bw,
            h: bh,
            cx,
            cy,
            area,
            fill_ratio,
            rgba: mean_rgba,
            points,
            confidence,
        });
    }

    Ok(primitives)
}

/// Mean absolute RGB error normalized to `[0.0, 1.0]` across two equal-length RGBA buffers.
pub fn compute_rgba_residual(rgba_a: &[u8], rgba_b: &[u8]) -> Result<f32, String> {
    if rgba_a.is_empty() || rgba_b.is_empty() {
        return Err("rgba buffers must be non-empty".to_string());
    }
    if rgba_a.len() != rgba_b.len() {
        return Err(format!(
            "rgba buffer lengths must match ({} vs {})",
            rgba_a.len(),
            rgba_b.len()
        ));
    }
    if !rgba_a.len().is_multiple_of(4) {
        return Err("rgba buffer length must be a multiple of 4".to_string());
    }

    let pixel_count = rgba_a.len() / 4;
    let mut total_abs_diff = 0u64;
    for i in 0..pixel_count {
        let off = i * 4;
        total_abs_diff += (rgba_a[off] as i32 - rgba_b[off] as i32).unsigned_abs() as u64;
        total_abs_diff += (rgba_a[off + 1] as i32 - rgba_b[off + 1] as i32).unsigned_abs() as u64;
        total_abs_diff += (rgba_a[off + 2] as i32 - rgba_b[off + 2] as i32).unsigned_abs() as u64;
    }

    let denom = (pixel_count as f64) * 3.0 * 255.0;
    Ok((total_abs_diff as f64 / denom) as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn new_canvas(w: u32, h: u32, bg: [u8; 4]) -> Vec<u8> {
        let mut buf = vec![0u8; (w * h * 4) as usize];
        for px in buf.as_chunks_mut::<4>().0 {
            px.copy_from_slice(&bg);
        }
        buf
    }

    fn set_px(buf: &mut [u8], w: u32, h: u32, x: i32, y: i32, rgba: [u8; 4]) {
        if x >= 0 && y >= 0 && (x as u32) < w && (y as u32) < h {
            let off = ((y as u32 * w + x as u32) * 4) as usize;
            buf[off..off + 4].copy_from_slice(&rgba);
        }
    }

    fn draw_rect(buf: &mut [u8], w: u32, h: u32, rect: [i32; 4], c: [u8; 4]) {
        let [rx, ry, rw, rh] = rect;
        for y in ry..(ry + rh) {
            for x in rx..(rx + rw) {
                set_px(buf, w, h, x, y, c);
            }
        }
    }

    fn draw_circle(buf: &mut [u8], w: u32, h: u32, cx: i32, cy: i32, r: i32, c: [u8; 4]) {
        for y in (cy - r)..=(cy + r) {
            for x in (cx - r)..=(cx + r) {
                let dx = (x - cx) as f32;
                let dy = (y - cy) as f32;
                if dx * dx + dy * dy <= (r as f32) * (r as f32) {
                    set_px(buf, w, h, x, y, c);
                }
            }
        }
    }

    fn draw_triangle(
        buf: &mut [u8],
        w: u32,
        h: u32,
        p0: (f32, f32),
        p1: (f32, f32),
        p2: (f32, f32),
        c: [u8; 4],
    ) {
        let min_x = p0.0.min(p1.0).min(p2.0).floor() as i32;
        let max_x = p0.0.max(p1.0).max(p2.0).ceil() as i32;
        let min_y = p0.1.min(p1.1).min(p2.1).floor() as i32;
        let max_y = p0.1.max(p1.1).max(p2.1).ceil() as i32;
        for y in min_y..=max_y {
            for x in min_x..=max_x {
                let p = (x as f32 + 0.5, y as f32 + 0.5);
                let c1 = cross(p0, p1, p);
                let c2 = cross(p1, p2, p);
                let c3 = cross(p2, p0, p);
                if (c1 >= 0.0 && c2 >= 0.0 && c3 >= 0.0) || (c1 <= 0.0 && c2 <= 0.0 && c3 <= 0.0) {
                    set_px(buf, w, h, x, y, c);
                }
            }
        }
    }

    #[test]
    fn extracts_rect_ellipse_line_and_polygon() {
        let w = 240u32;
        let h = 160u32;
        let mut buf = new_canvas(w, h, [15, 23, 42, 255]);

        // 1. Rectangle
        draw_rect(&mut buf, w, h, [16, 20, 60, 36], [37, 99, 235, 255]);
        // 2. Circle / Ellipse
        draw_circle(&mut buf, w, h, 140, 45, 22, [34, 197, 94, 255]);
        // 3. Horizontal Line
        draw_rect(&mut buf, w, h, [20, 100, 80, 3], [248, 250, 252, 255]);
        // 4. Triangle Polygon
        draw_triangle(
            &mut buf,
            w,
            h,
            (180.0, 90.0),
            (150.0, 145.0),
            (215.0, 145.0),
            [245, 158, 11, 255],
        );

        let prims = extract_primitives_from_rgba(&buf, w, h, 20, 16, 32).unwrap();
        let kinds: Vec<&str> = prims.iter().map(|p| p.kind.as_str()).collect();
        assert!(kinds.contains(&"rect"), "missing rect in {:?}", kinds);
        assert!(kinds.contains(&"ellipse"), "missing ellipse in {:?}", kinds);
        assert!(kinds.contains(&"line"), "missing line in {:?}", kinds);
        assert!(kinds.contains(&"polygon"), "missing polygon in {:?}", kinds);
    }

    #[test]
    fn residual_checks_exact_and_mismatched_buffers() {
        let a = new_canvas(16, 16, [10, 20, 30, 255]);
        let mut b = a.clone();
        assert_eq!(compute_rgba_residual(&a, &b).unwrap(), 0.0);

        b[0] = 255;
        let res = compute_rgba_residual(&a, &b).unwrap();
        assert!(res > 0.0);

        assert!(compute_rgba_residual(&a, &[0u8; 4]).is_err());
    }
}
