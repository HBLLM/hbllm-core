//! Pure-Rust Layer-0 natural visual region proposal & 64-D appearance descriptor ALU.
//!
//! Operates strictly on raw RGBA buffers with zero Python/GIL dependencies,
//! zero `unsafe` blocks, and zero hardcoded object classes.

use std::collections::VecDeque;

/// Salient visual region and its L2-normalized 64-D appearance descriptor.
#[derive(Debug, Clone, PartialEq)]
pub struct ExtractedVisualRegion {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub cx: f32,
    pub cy: f32,
    pub area: u32,
    pub saliency: f32,
    pub descriptor: Vec<f32>,
}

/// Viewpoint-, scale-, and occlusion-invariant local patch + LIF-SNN descriptor (32-D).
#[derive(Debug, Clone, PartialEq)]
pub struct VisualPatchDescriptor {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub scale_idx: u8,
    pub saliency: f32,
    pub descriptor: Vec<f32>,
    pub spike_rates: Vec<f32>,
}

fn l2_normalize_slice(vals: &mut [f32]) -> bool {
    let sq: f64 = vals.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let norm = sq.sqrt();
    if norm > 1e-9 {
        let inv = (1.0 / norm) as f32;
        for v in vals.iter_mut() {
            *v *= inv;
        }
        true
    } else {
        false
    }
}

#[inline]
fn rgb_to_luma_rg_yb(r: u8, g: u8, b: u8) -> (f32, f32, f32) {
    let rf = r as f32 / 255.0;
    let gf = g as f32 / 255.0;
    let bf = b as f32 / 255.0;
    let luma = 0.299 * rf + 0.587 * gf + 0.114 * bf;
    let rg = rf - gf;
    let yb = 0.5 * (rf + gf) - bf;
    (luma, rg, yb)
}

#[inline]
fn rgb_saturation_and_hue_sector(r: u8, g: u8, b: u8) -> (f32, f32, usize) {
    let max_c = r.max(g).max(b) as f32;
    let min_c = r.min(g).min(b) as f32;
    let chroma = (max_c - min_c) / 255.0;
    let sat = if max_c > 1e-6 {
        (max_c - min_c) / max_c
    } else {
        0.0
    };
    if chroma < 1e-4 {
        return (sat, 0.0, 0);
    }
    let rf = r as f32 / 255.0;
    let gf = g as f32 / 255.0;
    let bf = b as f32 / 255.0;
    let d = chroma;
    let h6 = if (r >= g) && (r >= b) {
        ((gf - bf) / d).rem_euclid(6.0)
    } else if g >= r && g >= b {
        ((bf - rf) / d) + 2.0
    } else {
        ((rf - gf) / d) + 4.0
    };
    let sector = (h6.floor() as usize).min(5);
    (sat, chroma, sector)
}

/// Extract an L2-normalized 64-D natural appearance descriptor from an RGBA image buffer:
///   - Dims 0..32:  2x2 spatial cells x 8 unsigned Sobel orientation bins (HOG)
///   - Dims 32..48: Opponent-color (L, rg, yb), saturation, 6 hue sectors, 3 luma bands
///   - Dims 48..64: 8-dir LBP-like local contrast, edge density, anisotropy, Laplacian texture,
///     center/periphery contrast, aspect ratio, multi-freq alternation
pub fn extract_visual_descriptor_rgba(
    rgba: &[u8],
    width: u32,
    height: u32,
) -> Result<Vec<f32>, String> {
    if width == 0 || height == 0 {
        return Err("image dimensions must be non-zero".to_string());
    }
    let w = width as usize;
    let h = height as usize;
    let expected = w.saturating_mul(h).saturating_mul(4);
    if rgba.len() != expected {
        return Err(format!(
            "rgba buffer length mismatch: expected {}, got {}",
            expected,
            rgba.len()
        ));
    }

    let n = w * h;
    let mut luma = Vec::with_capacity(n);
    let mut rg_vec = Vec::with_capacity(n);
    let mut yb_vec = Vec::with_capacity(n);

    let mut desc = vec![0.0_f32; 64];

    let mut sum_l = 0.0_f64;
    let mut sum_l2 = 0.0_f64;
    let mut sum_rg = 0.0_f64;
    let mut sum_rg2 = 0.0_f64;
    let mut sum_yb = 0.0_f64;
    let mut sum_yb2 = 0.0_f64;
    let mut sum_sat = 0.0_f64;
    let mut hue_bins = [0.0_f64; 6];
    let mut luma_bins = [0.0_f64; 3];

    for px in rgba.as_chunks::<4>().0 {
        let (r, g, b) = (px[0], px[1], px[2]);
        let (l, rg, yb) = rgb_to_luma_rg_yb(r, g, b);
        luma.push(l);
        rg_vec.push(rg);
        yb_vec.push(yb);

        let lf = l as f64;
        let rgf = rg as f64;
        let ybf = yb as f64;
        sum_l += lf;
        sum_l2 += lf * lf;
        sum_rg += rgf;
        sum_rg2 += rgf * rgf;
        sum_yb += ybf;
        sum_yb2 += ybf * ybf;

        let (_, chroma, sector) = rgb_saturation_and_hue_sector(r, g, b);
        if chroma > 1e-4 {
            hue_bins[sector] += chroma as f64;
        }
        sum_sat += chroma as f64;
    }

    let nf = n as f64;
    let mean_l = sum_l / nf;
    let std_l = (sum_l2 / nf - mean_l * mean_l).max(0.0).sqrt();
    let mean_rg = sum_rg / nf;
    let std_rg = (sum_rg2 / nf - mean_rg * mean_rg).max(0.0).sqrt();
    let mean_yb = sum_yb / nf;
    let std_yb = (sum_yb2 / nf - mean_yb * mean_yb).max(0.0).sqrt();

    let mean_lf = mean_l as f32;
    for &l in &luma {
        let dl = l - mean_lf;
        if dl < -0.06 {
            luma_bins[0] += 1.0;
        } else if dl <= 0.06 {
            luma_bins[1] += 1.0;
        } else {
            luma_bins[2] += 1.0;
        }
    }

    // Block 1 (32..48): Opponent-color & chroma statistics (brightness-shift invariant)
    desc[32] = (0.3 * mean_l) as f32;
    desc[33] = std_l as f32;
    desc[34] = mean_rg as f32;
    desc[35] = std_rg as f32;
    desc[36] = mean_yb as f32;
    desc[37] = std_yb as f32;
    desc[38] = (sum_sat / nf) as f32;
    for k in 0..6 {
        desc[39 + k] = (hue_bins[k] / nf) as f32;
    }
    for k in 0..3 {
        desc[45 + k] = (luma_bins[k] / nf) as f32;
    }

    // Spatial HOG + Texture cues across gradients
    let mut sum_gx_abs = 0.0_f64;
    let mut sum_gy_abs = 0.0_f64;
    let mut edge_count = 0.0_f64;
    let mut lap_sum = 0.0_f64;
    let mut center_grad_sum = 0.0_f64;
    let mut periph_grad_sum = 0.0_f64;

    let x_c0 = w / 4;
    let x_c1 = (3 * w) / 4;
    let y_c0 = h / 4;
    let y_c1 = (3 * h) / 4;

    let at_l = |x: usize, y: usize| -> f32 { luma[y * w + x] };

    for y in 0..h {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(h - 1);
        let cy_idx = if y * 2 < h { 0 } else { 1 };
        let in_cy = y >= y_c0 && y < y_c1;

        for x in 0..w {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            let cx_idx = if x * 2 < w { 0 } else { 1 };

            let gx = -at_l(xm, ym) - 2.0 * at_l(xm, y) - at_l(xm, yp)
                + at_l(xp, ym)
                + 2.0 * at_l(xp, y)
                + at_l(xp, yp);
            let gy = -at_l(xm, ym) - 2.0 * at_l(x, ym) - at_l(xp, ym)
                + at_l(xm, yp)
                + 2.0 * at_l(x, yp)
                + at_l(xp, yp);

            let mag = (gx * gx + gy * gy).sqrt();
            sum_gx_abs += gx.abs() as f64;
            sum_gy_abs += gy.abs() as f64;
            if mag > 0.12 {
                edge_count += 1.0;
            }
            if in_cy && x >= x_c0 && x < x_c1 {
                center_grad_sum += mag as f64;
            } else {
                periph_grad_sum += mag as f64;
            }

            let lap =
                (4.0 * at_l(x, y) - at_l(xm, y) - at_l(xp, y) - at_l(x, ym) - at_l(x, yp)).abs();
            lap_sum += lap as f64;

            if mag > 1e-6 {
                let mut angle = gy.atan2(gx);
                if angle < 0.0 {
                    angle += std::f32::consts::PI;
                }
                if angle >= std::f32::consts::PI {
                    angle -= std::f32::consts::PI;
                }
                let bin_f = angle * (8.0 / std::f32::consts::PI);
                let bin = (bin_f.floor() as usize).min(7);
                let cell = cy_idx * 2 + cx_idx;
                desc[cell * 8 + bin] += mag;
            }
        }
    }

    // LBP-like 8-direction local contrast histogram (dims 48..56)
    let dirs: [(isize, isize); 8] = [
        (-1, -1),
        (0, -1),
        (1, -1),
        (1, 0),
        (1, 1),
        (0, 1),
        (-1, 1),
        (-1, 0),
    ];
    let mut lbp_bins = [0.0_f64; 8];
    let mut center_l_sum = 0.0_f64;
    let mut center_l_cnt = 0.0_f64;
    let mut periph_l_sum = 0.0_f64;
    let mut periph_l_cnt = 0.0_f64;

    for y in 0..h {
        let in_cy = y >= y_c0 && y < y_c1;
        for x in 0..w {
            let center = at_l(x, y);
            if in_cy && x >= x_c0 && x < x_c1 {
                center_l_sum += center as f64;
                center_l_cnt += 1.0;
            } else {
                periph_l_sum += center as f64;
                periph_l_cnt += 1.0;
            }
            if y > 0 && y + 1 < h && x > 0 && x + 1 < w {
                for (d_idx, &(dx, dy)) in dirs.iter().enumerate() {
                    let nx = (x as isize + dx) as usize;
                    let ny = (y as isize + dy) as usize;
                    if at_l(nx, ny) > center + 0.02 {
                        lbp_bins[d_idx] += 1.0;
                    }
                }
            }
        }
    }

    let interior = ((w.saturating_sub(2)) * (h.saturating_sub(2))).max(1) as f64;
    for d in 0..8 {
        desc[48 + d] = (lbp_bins[d] / interior) as f32;
    }

    let alt_step_x = (w / 10).clamp(1, 4);
    let alt_step_y = (h / 10).clamp(1, 4);
    let mut alt_x = 0.0_f64;
    let mut alt_x_cnt = 0.0_f64;
    let mut alt_y = 0.0_f64;
    let mut alt_y_cnt = 0.0_f64;
    for y in 0..h {
        for x in 0..w {
            if x + alt_step_x < w {
                alt_x += (at_l(x, y) - at_l(x + alt_step_x, y)).abs() as f64;
                alt_x_cnt += 1.0;
            }
            if y + alt_step_y < h {
                alt_y += (at_l(x, y) - at_l(x, y + alt_step_y)).abs() as f64;
                alt_y_cnt += 1.0;
            }
        }
    }

    desc[56] = (edge_count / nf) as f32;
    desc[57] = ((sum_gx_abs - sum_gy_abs) / (sum_gx_abs + sum_gy_abs + 1e-6)) as f32;
    desc[58] = (lap_sum / nf) as f32;
    desc[59] = (center_grad_sum / (center_grad_sum + periph_grad_sum + 1e-6)) as f32;
    desc[60] = (w as f64 / (w as f64 + h as f64)) as f32;
    let center_mean = center_l_sum / center_l_cnt.max(1.0);
    let periph_mean = periph_l_sum / periph_l_cnt.max(1.0);
    desc[61] = (center_mean - periph_mean) as f32;
    desc[62] = (alt_x / alt_x_cnt.max(1.0)) as f32;
    desc[63] = (alt_y / alt_y_cnt.max(1.0)) as f32;

    // Individually L2-normalize blocks and apply weighted fusion
    l2_normalize_slice(&mut desc[0..32]);
    l2_normalize_slice(&mut desc[32..48]);
    l2_normalize_slice(&mut desc[48..64]);

    for v in &mut desc[0..32] {
        *v *= 0.50;
    }
    for v in &mut desc[32..48] {
        *v *= 0.30;
    }
    for v in &mut desc[48..64] {
        *v *= 0.20;
    }

    if !l2_normalize_slice(&mut desc) {
        let uniform = 1.0 / (desc.len() as f32).sqrt();
        desc.fill(uniform);
    }
    Ok(desc)
}

fn box_blur_5x5(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut tmp = vec![0.0_f32; w * h];
    let mut dst = vec![0.0_f32; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut acc = 0.0_f32;
            let mut cnt = 0.0_f32;
            let x0 = x.saturating_sub(2);
            let x1 = (x + 2).min(w - 1);
            for xx in x0..=x1 {
                acc += src[row + xx];
                cnt += 1.0;
            }
            tmp[row + x] = acc / cnt;
        }
    }
    for y in 0..h {
        let y0 = y.saturating_sub(2);
        let y1 = (y + 2).min(h - 1);
        for x in 0..w {
            let mut acc = 0.0_f32;
            let mut cnt = 0.0_f32;
            for yy in y0..=y1 {
                acc += tmp[yy * w + x];
                cnt += 1.0;
            }
            dst[y * w + x] = acc / cnt;
        }
    }
    dst
}

fn crop_rgba(rgba: &[u8], src_w: usize, x0: usize, y0: usize, cw: usize, ch: usize) -> Vec<u8> {
    let mut out = vec![0u8; cw * ch * 4];
    for dy in 0..ch {
        let src_start = ((y0 + dy) * src_w + x0) * 4;
        let dst_start = dy * cw * 4;
        out[dst_start..dst_start + cw * 4].copy_from_slice(&rgba[src_start..src_start + cw * 4]);
    }
    out
}

/// Propose salient foreground regions on arbitrary / textured backgrounds and compute
/// a 64-D visual appearance descriptor for each region crop.
pub fn extract_natural_regions_from_rgba(
    rgba: &[u8],
    width: u32,
    height: u32,
    min_area: u32,
    max_regions: usize,
) -> Result<Vec<ExtractedVisualRegion>, String> {
    if width == 0 || height == 0 {
        return Err("image dimensions must be non-zero".to_string());
    }
    let w = width as usize;
    let h = height as usize;
    let expected = w.saturating_mul(h).saturating_mul(4);
    if rgba.len() != expected {
        return Err(format!(
            "rgba buffer length mismatch: expected {}, got {}",
            expected,
            rgba.len()
        ));
    }

    let n = w * h;
    let mut luma = Vec::with_capacity(n);
    let mut rg = Vec::with_capacity(n);
    let mut yb = Vec::with_capacity(n);
    for px in rgba.as_chunks::<4>().0 {
        let (l, c1, c2) = rgb_to_luma_rg_yb(px[0], px[1], px[2]);
        luma.push(l);
        rg.push(c1);
        yb.push(c2);
    }

    let mut grad = vec![0.0_f32; n];
    for y in 0..h {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(h - 1);
        for x in 0..w {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            let gx = luma[y * w + xp] - luma[y * w + xm];
            let gy = luma[yp * w + x] - luma[ym * w + x];
            grad[y * w + x] = (gx * gx + gy * gy).sqrt();
        }
    }

    let l_s = box_blur_5x5(&luma, w, h);
    let rg_s = box_blur_5x5(&rg, w, h);
    let yb_s = box_blur_5x5(&yb, w, h);
    let g_s = box_blur_5x5(&grad, w, h);

    let margin = (w.min(h) / 10).clamp(2, 6);
    let mut border_indices = Vec::new();
    for y in 0..h {
        for x in 0..w {
            if x < margin || x >= w - margin || y < margin || y >= h - margin {
                border_indices.push(y * w + x);
            }
        }
    }
    let bn = border_indices.len().max(1) as f64;
    let stats_for = |arr: &[f32]| -> (f32, f32) {
        let mean: f64 = border_indices
            .iter()
            .map(|&idx| arr[idx] as f64)
            .sum::<f64>()
            / bn;
        let var: f64 = border_indices
            .iter()
            .map(|&idx| {
                let d = arr[idx] as f64 - mean;
                d * d
            })
            .sum::<f64>()
            / bn;
        (mean as f32, (var.sqrt() as f32).max(0.04))
    };

    let (mu_l, std_l) = stats_for(&l_s);
    let (mu_rg, std_rg) = stats_for(&rg_s);
    let (mu_yb, std_yb) = stats_for(&yb_s);
    let (mu_g, std_g) = stats_for(&g_s);

    let mut sal = vec![0.0_f32; n];
    for i in 0..n {
        let dl = (l_s[i] - mu_l) / std_l;
        let drg = (rg_s[i] - mu_rg) / std_rg;
        let dyb = (yb_s[i] - mu_yb) / std_yb;
        let dg = (g_s[i] - mu_g) / std_g;
        sal[i] = (dl * dl + drg * drg + dyb * dyb + 0.9 * dg * dg).sqrt();
    }

    let mut border_sal: Vec<f32> = border_indices.iter().map(|&idx| sal[idx]).collect();
    border_sal.sort_by(|a, b| a.total_cmp(b));
    let p92_idx = ((border_sal.len() as f32) * 0.92) as usize;
    let border_p92 = border_sal
        .get(p92_idx.min(border_sal.len().saturating_sub(1)))
        .copied()
        .unwrap_or(1.5);
    let sal_thresh = (border_p92 + 0.65).max(2.1);

    let raw_mask: Vec<bool> = sal.iter().map(|&v| v >= sal_thresh).collect();

    // 3x3 morphological closing to bridge textured object interiors
    let mut dilated = vec![false; n];
    for y in 0..h {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(h - 1);
        for x in 0..w {
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            let mut hit = false;
            'dil: for yy in y0..=y1 {
                for xx in x0..=x1 {
                    if raw_mask[yy * w + xx] {
                        hit = true;
                        break 'dil;
                    }
                }
            }
            dilated[y * w + x] = hit;
        }
    }

    let mut closed = vec![false; n];
    for y in 0..h {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(h - 1);
        for x in 0..w {
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            let mut all_on = true;
            'ero: for yy in y0..=y1 {
                for xx in x0..=x1 {
                    if !dilated[yy * w + xx] {
                        all_on = false;
                        break 'ero;
                    }
                }
            }
            closed[y * w + x] = all_on;
        }
    }

    let mut visited = vec![false; n];
    let mut queue = VecDeque::new();
    let mut regions: Vec<ExtractedVisualRegion> = Vec::new();
    let effective_min_area = min_area.max(4);

    for sy in 0..h {
        for sx in 0..w {
            let sidx = sy * w + sx;
            if !closed[sidx] || visited[sidx] {
                continue;
            }
            visited[sidx] = true;
            queue.clear();
            queue.push_back((sx, sy));

            let mut min_x = sx;
            let mut max_x = sx;
            let mut min_y = sy;
            let mut max_y = sy;
            let mut sum_x = 0.0_f64;
            let mut sum_y = 0.0_f64;
            let mut sum_sal = 0.0_f64;
            let mut count = 0_u32;

            while let Some((cx, cy)) = queue.pop_front() {
                let idx = cy * w + cx;
                count += 1;
                sum_x += cx as f64;
                sum_y += cy as f64;
                sum_sal += sal[idx] as f64;
                min_x = min_x.min(cx);
                max_x = max_x.max(cx);
                min_y = min_y.min(cy);
                max_y = max_y.max(cy);

                if cx > 0 {
                    let ni = idx - 1;
                    if closed[ni] && !visited[ni] {
                        visited[ni] = true;
                        queue.push_back((cx - 1, cy));
                    }
                }
                if cx + 1 < w {
                    let ni = idx + 1;
                    if closed[ni] && !visited[ni] {
                        visited[ni] = true;
                        queue.push_back((cx + 1, cy));
                    }
                }
                if cy > 0 {
                    let ni = idx - w;
                    if closed[ni] && !visited[ni] {
                        visited[ni] = true;
                        queue.push_back((cx, cy - 1));
                    }
                }
                if cy + 1 < h {
                    let ni = idx + w;
                    if closed[ni] && !visited[ni] {
                        visited[ni] = true;
                        queue.push_back((cx, cy + 1));
                    }
                }
            }

            if count < effective_min_area {
                continue;
            }

            let x0 = min_x.saturating_sub(2);
            let y0 = min_y.saturating_sub(2);
            let x1 = (max_x + 2).min(w - 1);
            let y1 = (max_y + 2).min(h - 1);
            let cw = x1 - x0 + 1;
            let ch = y1 - y0 + 1;
            let cropped = crop_rgba(rgba, w, x0, y0, cw, ch);
            let descriptor = extract_visual_descriptor_rgba(&cropped, cw as u32, ch as u32)?;

            regions.push(ExtractedVisualRegion {
                x: x0 as f32,
                y: y0 as f32,
                w: cw as f32,
                h: ch as f32,
                cx: (sum_x / count as f64) as f32,
                cy: (sum_y / count as f64) as f32,
                area: count,
                saliency: (sum_sal / count as f64) as f32,
                descriptor,
            });
        }
    }

    if regions.is_empty() {
        let descriptor = extract_visual_descriptor_rgba(rgba, width, height)?;
        regions.push(ExtractedVisualRegion {
            x: 0.0,
            y: 0.0,
            w: width as f32,
            h: height as f32,
            cx: (width as f32) * 0.5,
            cy: (height as f32) * 0.5,
            area: width * height,
            saliency: 0.25,
            descriptor,
        });
    } else {
        regions.sort_by(|a, b| {
            let sa = (a.area as f32) * a.saliency;
            let sb = (b.area as f32) * b.saliency;
            sb.total_cmp(&sa)
        });
        if regions.len() > max_regions {
            regions.truncate(max_regions);
        }
    }

    Ok(regions)
}

fn single_patch_32d_snn(rgba: &[u8], w: usize, h: usize) -> (f32, Vec<f32>, Vec<f32>) {
    let n = w * h;
    let mut luma = Vec::with_capacity(n);
    let mut rg_v = Vec::with_capacity(n);
    let mut yb_v = Vec::with_capacity(n);

    let mut sum_rg = 0.0_f64;
    let mut sum_rg2 = 0.0_f64;
    let mut sum_yb = 0.0_f64;
    let mut sum_yb2 = 0.0_f64;
    let mut sum_sat = 0.0_f64;
    let mut sum_sat2 = 0.0_f64;
    let mut hue_bins = [0.0_f64; 6];
    let mut luma_sum = 0.0_f64;
    let mut luma_sq = 0.0_f64;

    for px in rgba.as_chunks::<4>().0 {
        let (r, g, b) = (px[0], px[1], px[2]);
        let (l, rg, yb) = rgb_to_luma_rg_yb(r, g, b);
        luma.push(l);
        rg_v.push(rg);
        yb_v.push(yb);
        luma_sum += l as f64;
        luma_sq += (l as f64) * (l as f64);
        sum_rg += rg as f64;
        sum_rg2 += (rg as f64) * (rg as f64);
        sum_yb += yb as f64;
        sum_yb2 += (yb as f64) * (yb as f64);
        let (sat, chroma, sec) = rgb_saturation_and_hue_sector(r, g, b);
        sum_sat += sat as f64;
        sum_sat2 += (sat as f64) * (sat as f64);
        if chroma > 1e-4 {
            hue_bins[sec] += chroma as f64;
        }
    }

    let nf = n.max(1) as f64;
    let l_mean = luma_sum / nf;
    let l_std = ((luma_sq / nf) - l_mean * l_mean).max(0.0).sqrt() as f32;
    let rg_mean = (sum_rg / nf) as f32;
    let yb_mean = (sum_yb / nf) as f32;
    let rg_std = ((sum_rg2 / nf) - (sum_rg / nf).powi(2)).max(0.0).sqrt() as f32;
    let yb_std = ((sum_yb2 / nf) - (sum_yb / nf).powi(2)).max(0.0).sqrt() as f32;
    let sat_mean = (sum_sat / nf) as f32;
    let sat_std = ((sum_sat2 / nf) - (sum_sat / nf).powi(2)).max(0.0).sqrt() as f32;

    // Rotation-invariant concentric radial rings + dominant-orientation-aligned Sobel HOG
    let cx = (w as f32 - 1.0) * 0.5;
    let cy = (h as f32 - 1.0) * 0.5;
    let max_r = cx.hypot(cy).max(1.0);
    let mut inner_sum = 0.0_f64;
    let mut inner_cnt = 0.0_f64;
    let mut outer_sum = 0.0_f64;
    let mut outer_cnt = 0.0_f64;
    let mut inner_ch = 0.0_f64;
    let mut outer_ch = 0.0_f64;
    let mut orient_bins = [0.0_f64; 8];
    let mut edge_sum = 0.0_f64;
    let mut lap_sum = 0.0_f64;

    if w >= 3 && h >= 3 {
        for y in 1..(h - 1) {
            for x in 1..(w - 1) {
                let idx = y * w + x;
                let gx = -luma[(y - 1) * w + (x - 1)] + luma[(y - 1) * w + (x + 1)]
                    - 2.0 * luma[y * w + (x - 1)]
                    + 2.0 * luma[y * w + (x + 1)]
                    - luma[(y + 1) * w + (x - 1)]
                    + luma[(y + 1) * w + (x + 1)];
                let gy = -luma[(y - 1) * w + (x - 1)]
                    - 2.0 * luma[(y - 1) * w + x]
                    - luma[(y - 1) * w + (x + 1)]
                    + luma[(y + 1) * w + (x - 1)]
                    + 2.0 * luma[(y + 1) * w + x]
                    + luma[(y + 1) * w + (x + 1)];
                let mag = gx.hypot(gy);
                let theta = gy.atan2(gx).rem_euclid(std::f32::consts::PI);
                let b_idx = ((theta * 8.0 / std::f32::consts::PI).floor() as usize).min(7);
                orient_bins[b_idx] += mag as f64;
                edge_sum += mag as f64;

                let lap = (4.0 * luma[idx]
                    - luma[idx - 1]
                    - luma[idx + 1]
                    - luma[idx - w]
                    - luma[idx + w])
                    .abs();
                lap_sum += lap as f64;
            }
        }
    }

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let rad = ((x as f32) - cx).hypot((y as f32) - cy) / max_r;
            let ch_mag = rg_v[idx].hypot(yb_v[idx]) as f64;
            if rad <= 0.45 {
                inner_sum += (luma[idx] - l_mean as f32).abs() as f64;
                inner_ch += ch_mag;
                inner_cnt += 1.0;
            } else {
                outer_sum += (luma[idx] - l_mean as f32).abs() as f64;
                outer_ch += ch_mag;
                outer_cnt += 1.0;
            }
        }
    }

    // Align 8-bin HOG to its peak orientation bin for 2D viewpoint/rotation invariance
    let peak_bin = orient_bins
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0);
    let orient_total = orient_bins.iter().sum::<f64>().max(1e-6);

    let mut desc = vec![0.0_f32; 32];
    for i in 0..8 {
        desc[i] = (orient_bins[(peak_bin + i) % 8] / orient_total) as f32;
    }

    let in_c = (inner_sum / inner_cnt.max(1.0)) as f32;
    let out_c = (outer_sum / outer_cnt.max(1.0)) as f32;
    let in_ch_m = (inner_ch / inner_cnt.max(1.0)) as f32;
    let out_ch_m = (outer_ch / outer_cnt.max(1.0)) as f32;
    desc[8] = in_c * 3.0;
    desc[9] = out_c * 3.0;
    desc[10] = (in_c - out_c) * 3.0;
    desc[11] = (in_ch_m - out_ch_m) * 2.5;

    let hue_sum = hue_bins.iter().sum::<f64>().max(1e-6);
    desc[12] = rg_mean * 1.4;
    desc[13] = yb_mean * 1.4;
    desc[14] = rg_std * 2.5;
    desc[15] = yb_std * 2.5;
    desc[16] = sat_mean;
    desc[17] = sat_std * 2.0;
    for s_idx in 0..6 {
        desc[18 + s_idx] = (hue_bins[s_idx] / hue_sum) as f32;
    }

    let interior = ((w.saturating_sub(2)) * (h.saturating_sub(2))).max(1) as f64;
    let edge_mean = (edge_sum / interior) as f32;
    let lap_mean = (lap_sum / interior) as f32;
    let aniso = (orient_bins[peak_bin] / orient_total) as f32;
    let dog_mag = (in_ch_m - out_ch_m).abs() + (in_c - out_c).abs();

    // 8-channel deterministic 4-step Leaky Integrate-and-Fire SNN neuromorphic code
    let lif_currents = [
        (dog_mag * 3.2).clamp(0.0, 1.0),
        (edge_mean * 1.8).clamp(0.0, 1.0),
        aniso.clamp(0.0, 1.0),
        (lap_mean * 2.4).clamp(0.0, 1.0),
        (l_std * 2.8).clamp(0.0, 1.0),
        ((rg_std + yb_std) * 2.2).clamp(0.0, 1.0),
        (sat_mean * 1.3).clamp(0.0, 1.0),
        (out_c * 3.0).clamp(0.0, 1.0),
    ];
    let mut spike_rates = Vec::with_capacity(8);
    for (c_idx, &curr) in lif_currents.iter().enumerate() {
        let mut v = 0.0_f32;
        let mut spikes = 0usize;
        for _step in 0..4 {
            v = 0.72 * v + curr;
            if v >= 0.45 {
                spikes += 1;
                v -= 0.45;
            }
        }
        let rate = (spikes as f32) / 4.0;
        spike_rates.push(rate);
        desc[24 + c_idx] = rate;
    }

    l2_normalize_slice(&mut desc);
    let saliency = (0.45 * l_std + 0.35 * (rg_std + yb_std) + 0.20 * edge_mean).max(0.01);
    (saliency, desc, spike_rates)
}

/// Extract multi-scale rotation/occlusion-invariant patch + LIF-SNN visual descriptors.
pub fn extract_multiscale_patch_descriptors_rgba(
    rgba: &[u8],
    width: u32,
    height: u32,
    max_patches: usize,
) -> Result<Vec<VisualPatchDescriptor>, String> {
    if width == 0 || height == 0 {
        return Err("image dimensions must be non-zero".to_string());
    }
    let w = width as usize;
    let h = height as usize;
    let expected = w.saturating_mul(h).saturating_mul(4);
    if rgba.len() != expected {
        return Err(format!(
            "rgba buffer length mismatch: expected {}, got {}",
            expected,
            rgba.len()
        ));
    }

    let mut windows: Vec<(usize, usize, usize, usize, u8)> = vec![(0, 0, w, h, 0)];

    if w >= 16 && h >= 16 {
        let hw = (w / 2).max(8);
        let hh = (h / 2).max(8);
        windows.push((0, 0, hw, hh, 1));
        windows.push((w - hw, 0, hw, hh, 1));
        windows.push((0, h - hh, hw, hh, 1));
        windows.push((w - hw, h - hh, hw, hh, 1));
        windows.push(((w - hw) / 2, (h - hh) / 2, hw, hh, 1));
    }

    if w >= 24 && h >= 24 {
        let gw = (w / 3).max(8);
        let gh = (h / 3).max(8);
        for gy in 0..3 {
            let y0 = if gy == 2 { h - gh } else { gy * (h / 3) };
            for gx in 0..3 {
                let x0 = if gx == 2 { w - gw } else { gx * (w / 3) };
                windows.push((x0, y0, gw, gh, 2));
            }
        }
    }

    let mut out = Vec::with_capacity(windows.len());
    for (x0, y0, cw, ch, sc) in windows {
        let cropped = crop_rgba(rgba, w, x0, y0, cw, ch);
        let (saliency, descriptor, spike_rates) = single_patch_32d_snn(&cropped, cw, ch);
        out.push(VisualPatchDescriptor {
            x: x0 as f32,
            y: y0 as f32,
            w: cw as f32,
            h: ch as f32,
            scale_idx: sc,
            saliency,
            descriptor,
            spike_rates,
        });
    }

    out.sort_by(|a, b| b.saliency.total_cmp(&a.saliency));
    let cap = max_patches.clamp(1, 16);
    if out.len() > cap {
        out.truncate(cap);
    }
    Ok(out)
}

/// Trimmed bidirectional Chamfer-like bag-of-patches cosine matcher (handles partial crops & occlusion).
pub fn match_multiscale_patch_bags_rs(
    query: &[Vec<f32>],
    proto: &[Vec<f32>],
    top_k_ratio: f32,
) -> Result<f32, String> {
    if query.is_empty() || proto.is_empty() {
        return Err("patch descriptor bags must be non-empty".to_string());
    }
    if !top_k_ratio.is_finite() || top_k_ratio <= 0.0 || top_k_ratio > 1.0 {
        return Err(format!("top_k_ratio must be in (0, 1], got {top_k_ratio}"));
    }

    let cos_sim = |a: &[f32], b: &[f32]| -> f32 {
        let k = a.len().min(b.len());
        if k == 0 {
            return 0.0;
        }
        let mut dot = 0.0_f64;
        let mut na = 0.0_f64;
        let mut nb = 0.0_f64;
        for i in 0..k {
            let va = a[i] as f64;
            let vb = b[i] as f64;
            dot += va * vb;
            na += va * va;
            nb += vb * vb;
        }
        if na <= 1e-9 || nb <= 1e-9 {
            return 0.0;
        }
        (dot / (na.sqrt() * nb.sqrt())).clamp(-1.0, 1.0) as f32
    };

    let mut q2p: Vec<f32> = query
        .iter()
        .map(|qv| {
            proto
                .iter()
                .map(|pv| cos_sim(qv, pv))
                .fold(-1.0_f32, f32::max)
        })
        .collect();
    let mut p2q: Vec<f32> = proto
        .iter()
        .map(|pv| {
            query
                .iter()
                .map(|qv| cos_sim(qv, pv))
                .fold(-1.0_f32, f32::max)
        })
        .collect();

    q2p.sort_by(|a, b| b.total_cmp(a));
    p2q.sort_by(|a, b| b.total_cmp(a));

    let kq = (((q2p.len() as f32) * top_k_ratio).ceil() as usize)
        .max(1)
        .min(q2p.len());
    let kp = (((p2q.len() as f32) * top_k_ratio).ceil() as usize)
        .max(1)
        .min(p2q.len());

    let mean_q = q2p.iter().take(kq).sum::<f32>() / (kq as f32);
    let mean_p = p2q.iter().take(kp).sum::<f32>() / (kp as f32);
    Ok((0.60 * mean_q + 0.40 * mean_p).clamp(0.0, 1.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
    }

    fn make_rgba(w: usize, h: usize, f: impl Fn(usize, usize) -> [u8; 4]) -> Vec<u8> {
        let mut buf = Vec::with_capacity(w * h * 4);
        for y in 0..h {
            for x in 0..w {
                buf.extend_from_slice(&f(x, y));
            }
        }
        buf
    }

    #[test]
    fn test_descriptor_normalized_and_illumination_robust() {
        let w = 64;
        let h = 64;
        let stripes_a = make_rgba(w, h, |x, _y| {
            if (x / 4) % 2 == 0 {
                [210, 90, 40, 255]
            } else {
                [140, 60, 30, 255]
            }
        });
        let stripes_bright = make_rgba(w, h, |x, _y| {
            if (x / 4) % 2 == 0 {
                [240, 120, 70, 255]
            } else {
                [170, 90, 60, 255]
            }
        });
        let blue_checker = make_rgba(w, h, |x, y| {
            if ((x / 4) + (y / 4)) % 2 == 0 {
                [35, 95, 220, 255]
            } else {
                [20, 50, 150, 255]
            }
        });

        let da = extract_visual_descriptor_rgba(&stripes_a, w as u32, h as u32).unwrap();
        let db = extract_visual_descriptor_rgba(&stripes_bright, w as u32, h as u32).unwrap();
        let dc = extract_visual_descriptor_rgba(&blue_checker, w as u32, h as u32).unwrap();

        assert_eq!(da.len(), 64);
        let norm_a: f32 = da.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm_a - 1.0).abs() < 1e-4);

        let sim_same = cosine(&da, &db);
        let sim_diff = cosine(&da, &dc);
        assert!(sim_same > 0.90, "sim_same={sim_same}");
        assert!(
            sim_same > sim_diff + 0.15,
            "same={sim_same}, diff={sim_diff}"
        );
    }

    #[test]
    fn test_natural_regions_on_textured_background() {
        let w = 128;
        let h = 96;
        let buf = make_rgba(w, h, |x, y| {
            let grain = (((x * 17 + y * 31) % 19) as u8).saturating_sub(9);
            if (40..84).contains(&x) && (24..68).contains(&y) {
                if (x + y) % 6 < 3 {
                    [225, 110, 35, 255]
                } else {
                    [165, 70, 25, 255]
                }
            } else {
                [
                    65u8.saturating_add(grain),
                    85u8.saturating_add(grain),
                    70u8.saturating_add(grain),
                    255,
                ]
            }
        });

        let regs = extract_natural_regions_from_rgba(&buf, w as u32, h as u32, 64, 8).unwrap();
        assert!(!regs.is_empty());
        let top = &regs[0];
        assert!(top.x >= 35.0 && top.x <= 45.0, "top.x={}", top.x);
        assert!(top.y >= 19.0 && top.y <= 29.0, "top.y={}", top.y);
        assert!(top.area >= 900, "top.area={}", top.area);
    }

    #[test]
    fn test_multiscale_patch_snn_rotation_and_occlusion_invariance() {
        let w = 64usize;
        let h = 64usize;
        let stripes_h = make_rgba(w, h, |x, _y| {
            if (x / 4) % 2 == 0 {
                [215, 95, 35, 255]
            } else {
                [145, 55, 20, 255]
            }
        });
        let rotated_occluded = make_rgba(w, h, |x, y| {
            if x < 24 && y < 38 {
                [25, 25, 25, 255]
            } else if (y / 4) % 2 == 0 {
                [215, 95, 35, 255]
            } else {
                [145, 55, 20, 255]
            }
        });
        let blue_checker = make_rgba(w, h, |x, y| {
            if ((x / 4) + (y / 4)) % 2 == 0 {
                [35, 95, 220, 255]
            } else {
                [20, 50, 150, 255]
            }
        });

        let p_base: Vec<Vec<f32>> =
            extract_multiscale_patch_descriptors_rgba(&stripes_h, w as u32, h as u32, 12)
                .unwrap()
                .into_iter()
                .map(|p| p.descriptor)
                .collect();
        let p_rot_occ: Vec<Vec<f32>> =
            extract_multiscale_patch_descriptors_rgba(&rotated_occluded, w as u32, h as u32, 12)
                .unwrap()
                .into_iter()
                .map(|p| p.descriptor)
                .collect();
        let p_diff: Vec<Vec<f32>> =
            extract_multiscale_patch_descriptors_rgba(&blue_checker, w as u32, h as u32, 12)
                .unwrap()
                .into_iter()
                .map(|p| p.descriptor)
                .collect();

        let sim_same = match_multiscale_patch_bags_rs(&p_rot_occ, &p_base, 0.55).unwrap();
        let sim_diff = match_multiscale_patch_bags_rs(&p_diff, &p_base, 0.55).unwrap();
        assert!(sim_same >= 0.78, "sim_same={sim_same}");
        assert!(
            sim_same > sim_diff + 0.12,
            "same={sim_same}, diff={sim_diff}"
        );
    }
}
