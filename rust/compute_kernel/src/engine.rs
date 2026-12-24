//! Pure-Rust SIMD 4-bit dequantization and fused GEMV engine (`UniversalEngineCore`).
//!
//! Zero PyO3, zero `numpy`, zero Python dependencies. Callable directly from
//! standalone Rust binaries and tests compiled with `--no-default-features`.

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;

/// Pure-Rust universal SIMD compute engine.
#[derive(Clone, Debug)]
pub struct UniversalEngineCore {
    pub arch: String,
}

impl Default for UniversalEngineCore {
    fn default() -> Self {
        Self::new()
    }
}

impl UniversalEngineCore {
    pub fn new() -> Self {
        #[cfg(target_arch = "aarch64")]
        let arch = "aarch64".to_string();
        #[cfg(target_arch = "x86_64")]
        let arch = "x86_64".to_string();
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        let arch = "unknown".to_string();

        Self { arch }
    }

    /// 4-bit dequantization with per-block scaling over row-major flat slices.
    #[allow(clippy::too_many_arguments)]
    pub fn dequantize_4bit(
        &self,
        packed: &[u8],
        out_features: usize,
        packed_in: usize,
        scale: &[f32],
        scale_cols: usize,
        bias: &[f32],
        bias_cols: usize,
        group_size: usize,
    ) -> Result<Vec<f32>, &'static str> {
        if group_size == 0 {
            return Err("group_size must be > 0");
        }
        let packed_total = out_features
            .checked_mul(packed_in)
            .ok_or("packed shape overflow")?;
        if packed.len() != packed_total {
            return Err("packed slice length must equal out_features * packed_in");
        }
        let scale_min = out_features
            .checked_mul(scale_cols)
            .ok_or("scale shape overflow")?;
        let bias_min = out_features
            .checked_mul(bias_cols)
            .ok_or("bias shape overflow")?;
        if scale.len() < scale_min || bias.len() < bias_min {
            return Err("scale and bias must have at least out_features rows");
        }

        let in_features = packed_in.checked_mul(2).ok_or("in_features overflow")?;
        let total = out_features
            .checked_mul(in_features)
            .ok_or("output shape overflow")?;
        let mut out = vec![0.0f32; total];

        for row in 0..out_features {
            let row_packed = &packed[row * packed_in..(row + 1) * packed_in];
            let row_scale = &scale[row * scale_cols..(row + 1) * scale_cols];
            let row_bias = &bias[row * bias_cols..(row + 1) * bias_cols];
            let out_slice = &mut out[row * in_features..(row + 1) * in_features];

            #[cfg(target_arch = "aarch64")]
            unsafe {
                Self::dequantize_row_neon(row_packed, out_slice, row_scale, row_bias, group_size);
            }

            #[cfg(target_arch = "x86_64")]
            unsafe {
                Self::dequantize_row_x86(row_packed, out_slice, row_scale, row_bias, group_size);
            }

            #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
            {
                Self::dequantize_row_scalar(row_packed, out_slice, row_scale, row_bias, group_size);
            }
        }

        Ok(out)
    }

    /// Fused 4-bit Matrix-Vector Multiplication with per-block scaling.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_4bit(
        &self,
        x: &[f32],
        packed: &[u8],
        out_features: usize,
        packed_in: usize,
        scale: &[f32],
        scale_cols: usize,
        bias: &[f32],
        bias_cols: usize,
        group_size: usize,
    ) -> Result<Vec<f32>, &'static str> {
        if group_size == 0 {
            return Err("group_size must be > 0");
        }
        let in_features = packed_in.checked_mul(2).ok_or("in_features overflow")?;
        if x.len() != in_features {
            return Err("Dimension mismatch: x length must equal packed_in * 2");
        }
        let packed_total = out_features
            .checked_mul(packed_in)
            .ok_or("packed shape overflow")?;
        if packed.len() != packed_total {
            return Err("packed slice length must equal out_features * packed_in");
        }
        let scale_min = out_features
            .checked_mul(scale_cols)
            .ok_or("scale shape overflow")?;
        let bias_min = out_features
            .checked_mul(bias_cols)
            .ok_or("bias shape overflow")?;
        if scale.len() < scale_min || bias.len() < bias_min {
            return Err("scale and bias must have at least out_features rows");
        }

        let mut out = vec![0.0f32; out_features];
        for (row, out_val) in out.iter_mut().enumerate() {
            let row_packed = &packed[row * packed_in..(row + 1) * packed_in];
            let row_scale = &scale[row * scale_cols..(row + 1) * scale_cols];
            let row_bias = &bias[row * bias_cols..(row + 1) * bias_cols];

            #[cfg(target_arch = "aarch64")]
            let sum =
                unsafe { Self::gemv_row_neon(x, row_packed, row_scale, row_bias, group_size) };

            #[cfg(target_arch = "x86_64")]
            let sum = unsafe { Self::gemv_row_x86(x, row_packed, row_scale, row_bias, group_size) };

            #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
            let sum = Self::gemv_row_scalar(x, row_packed, row_scale, row_bias, group_size);

            *out_val = sum;
        }

        Ok(out)
    }

    #[inline]
    pub fn gemv_row_scalar(
        x: &[f32],
        packed: &[u8],
        scale: &[f32],
        bias: &[f32],
        group_size: usize,
    ) -> f32 {
        let mut sum = 0.0f32;
        for (i, &byte) in packed.iter().enumerate() {
            let w_idx_low = i * 2;
            let w_idx_high = i * 2 + 1;
            let grp_low = w_idx_low / group_size;
            let grp_high = w_idx_high / group_size;
            let s_low = scale.get(grp_low).copied().unwrap_or(1.0);
            let b_low = bias.get(grp_low).copied().unwrap_or(0.0);
            let s_high = scale.get(grp_high).copied().unwrap_or(1.0);
            let b_high = bias.get(grp_high).copied().unwrap_or(0.0);
            let w_low = ((byte & 0x0F) as f32) * s_low + b_low;
            let w_high = ((byte >> 4) as f32) * s_high + b_high;
            sum += w_low * x[w_idx_low] + w_high * x[w_idx_high];
        }
        sum
    }

    #[inline]
    pub fn dequantize_row_scalar(
        packed: &[u8],
        out: &mut [f32],
        scale: &[f32],
        bias: &[f32],
        group_size: usize,
    ) {
        for (i, &byte) in packed.iter().enumerate() {
            let w_idx_low = i * 2;
            let w_idx_high = i * 2 + 1;
            let grp_low = w_idx_low / group_size;
            let grp_high = w_idx_high / group_size;
            let s_low = scale.get(grp_low).copied().unwrap_or(1.0);
            let b_low = bias.get(grp_low).copied().unwrap_or(0.0);
            let s_high = scale.get(grp_high).copied().unwrap_or(1.0);
            let b_high = bias.get(grp_high).copied().unwrap_or(0.0);
            out[w_idx_low] = ((byte & 0x0F) as f32) * s_low + b_low;
            out[w_idx_high] = ((byte >> 4) as f32) * s_high + b_high;
        }
    }

    #[cfg(target_arch = "aarch64")]
    unsafe fn gemv_row_neon(
        x: &[f32],
        packed: &[u8],
        scale: &[f32],
        bias: &[f32],
        group_size: usize,
    ) -> f32 {
        let mask_4bit = vdupq_n_u8(0x0F);
        let n = packed.len();
        let mut i = 0usize;
        let mut sum_v = vdupq_n_f32(0.0);

        while i + 16 <= n {
            let w_start = i * 2;
            let w_end = w_start + 32;
            let grp_start = w_start / group_size;
            let grp_end = (w_end - 1) / group_size;

            if grp_start == grp_end {
                let s = *scale.get(grp_start).unwrap_or(&1.0);
                let b = *bias.get(grp_start).unwrap_or(&0.0);
                let v_scale = vdupq_n_f32(s);
                let v_bias = vdupq_n_f32(b);
                let chunk = vld1q_u8(packed.as_ptr().add(i));
                let low_u8 = vandq_u8(chunk, mask_4bit);
                let high_u8 = vshrq_n_u8::<4>(chunk);

                let lo16 = vmovl_u8(vget_low_u8(low_u8));
                let f_a = vfmaq_f32(
                    v_bias,
                    vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16))),
                    v_scale,
                );
                let f_b = vfmaq_f32(
                    v_bias,
                    vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16))),
                    v_scale,
                );
                let hi16 = vmovl_u8(vget_low_u8(high_u8));
                let hf_a = vfmaq_f32(
                    v_bias,
                    vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16))),
                    v_scale,
                );
                let hf_b = vfmaq_f32(
                    v_bias,
                    vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16))),
                    v_scale,
                );

                let x_ptr = x.as_ptr().add(w_start);
                sum_v = vfmaq_f32(sum_v, vzip1q_f32(f_a, hf_a), vld1q_f32(x_ptr));
                sum_v = vfmaq_f32(sum_v, vzip2q_f32(f_a, hf_a), vld1q_f32(x_ptr.add(4)));
                sum_v = vfmaq_f32(sum_v, vzip1q_f32(f_b, hf_b), vld1q_f32(x_ptr.add(8)));
                sum_v = vfmaq_f32(sum_v, vzip2q_f32(f_b, hf_b), vld1q_f32(x_ptr.add(12)));

                let lo16_hi = vmovl_u8(vget_high_u8(low_u8));
                let f_c = vfmaq_f32(
                    v_bias,
                    vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16_hi))),
                    v_scale,
                );
                let f_d = vfmaq_f32(
                    v_bias,
                    vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16_hi))),
                    v_scale,
                );
                let hi16_hi = vmovl_u8(vget_high_u8(high_u8));
                let hf_c = vfmaq_f32(
                    v_bias,
                    vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16_hi))),
                    v_scale,
                );
                let hf_d = vfmaq_f32(
                    v_bias,
                    vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16_hi))),
                    v_scale,
                );

                let x_ptr_hi = x.as_ptr().add(w_start + 16);
                sum_v = vfmaq_f32(sum_v, vzip1q_f32(f_c, hf_c), vld1q_f32(x_ptr_hi));
                sum_v = vfmaq_f32(sum_v, vzip2q_f32(f_c, hf_c), vld1q_f32(x_ptr_hi.add(4)));
                sum_v = vfmaq_f32(sum_v, vzip1q_f32(f_d, hf_d), vld1q_f32(x_ptr_hi.add(8)));
                sum_v = vfmaq_f32(sum_v, vzip2q_f32(f_d, hf_d), vld1q_f32(x_ptr_hi.add(12)));
                i += 16;
            } else {
                for k in 0..16 {
                    let byte = packed[i + k];
                    let idx = (i + k) * 2;
                    let g0 = idx / group_size;
                    let g1 = (idx + 1) / group_size;
                    let w_low = ((byte & 0x0F) as f32) * scale.get(g0).copied().unwrap_or(1.0)
                        + bias.get(g0).copied().unwrap_or(0.0);
                    let w_high = ((byte >> 4) as f32) * scale.get(g1).copied().unwrap_or(1.0)
                        + bias.get(g1).copied().unwrap_or(0.0);
                    sum_v = vsetq_lane_f32(
                        vgetq_lane_f32::<0>(sum_v) + w_low * x[idx] + w_high * x[idx + 1],
                        sum_v,
                        0,
                    );
                }
                i += 16;
            }
        }

        let mut total_sum = vgetq_lane_f32::<0>(sum_v)
            + vgetq_lane_f32::<1>(sum_v)
            + vgetq_lane_f32::<2>(sum_v)
            + vgetq_lane_f32::<3>(sum_v);
        while i < n {
            let byte = packed[i];
            let idx = i * 2;
            let g0 = idx / group_size;
            let g1 = (idx + 1) / group_size;
            let w_low = ((byte & 0x0F) as f32) * scale.get(g0).copied().unwrap_or(1.0)
                + bias.get(g0).copied().unwrap_or(0.0);
            let w_high = ((byte >> 4) as f32) * scale.get(g1).copied().unwrap_or(1.0)
                + bias.get(g1).copied().unwrap_or(0.0);
            total_sum += w_low * x[idx] + w_high * x[idx + 1];
            i += 1;
        }
        total_sum
    }

    #[cfg(target_arch = "x86_64")]
    unsafe fn gemv_row_x86(
        x: &[f32],
        packed: &[u8],
        scale: &[f32],
        bias: &[f32],
        group_size: usize,
    ) -> f32 {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            Self::gemv_row_avx2(x, packed, scale, bias, group_size)
        } else {
            Self::gemv_row_scalar(x, packed, scale, bias, group_size)
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn gemv_row_avx2(
        x: &[f32],
        packed: &[u8],
        scale: &[f32],
        bias: &[f32],
        group_size: usize,
    ) -> f32 {
        Self::gemv_row_scalar(x, packed, scale, bias, group_size)
    }

    #[cfg(target_arch = "aarch64")]
    unsafe fn dequantize_row_neon(
        packed: &[u8],
        out: &mut [f32],
        scale: &[f32],
        bias: &[f32],
        group_size: usize,
    ) {
        let mask_4bit = vdupq_n_u8(0x0F);
        let n = packed.len();
        let mut i = 0usize;

        while i + 16 <= n {
            let w_start = i * 2;
            let w_end = w_start + 32;
            let grp_start = w_start / group_size;
            let grp_end = (w_end - 1) / group_size;

            if grp_start == grp_end {
                let s = *scale.get(grp_start).unwrap_or(&1.0);
                let b = *bias.get(grp_start).unwrap_or(&0.0);
                let v_scale = vdupq_n_f32(s);
                let v_bias = vdupq_n_f32(b);
                let chunk = vld1q_u8(packed.as_ptr().add(i));
                let low_u8 = vandq_u8(chunk, mask_4bit);
                let high_u8 = vshrq_n_u8::<4>(chunk);

                let lo16 = vmovl_u8(vget_low_u8(low_u8));
                let f_a = vfmaq_f32(
                    v_bias,
                    vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16))),
                    v_scale,
                );
                let f_b = vfmaq_f32(
                    v_bias,
                    vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16))),
                    v_scale,
                );
                let hi16 = vmovl_u8(vget_low_u8(high_u8));
                let hf_a = vfmaq_f32(
                    v_bias,
                    vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16))),
                    v_scale,
                );
                let hf_b = vfmaq_f32(
                    v_bias,
                    vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16))),
                    v_scale,
                );

                vst1q_f32(out.as_mut_ptr().add(w_start), vzip1q_f32(f_a, hf_a));
                vst1q_f32(out.as_mut_ptr().add(w_start + 4), vzip2q_f32(f_a, hf_a));
                vst1q_f32(out.as_mut_ptr().add(w_start + 8), vzip1q_f32(f_b, hf_b));
                vst1q_f32(out.as_mut_ptr().add(w_start + 12), vzip2q_f32(f_b, hf_b));

                let lo16_hi = vmovl_u8(vget_high_u8(low_u8));
                let f_c = vfmaq_f32(
                    v_bias,
                    vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16_hi))),
                    v_scale,
                );
                let f_d = vfmaq_f32(
                    v_bias,
                    vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16_hi))),
                    v_scale,
                );
                let hi16_hi = vmovl_u8(vget_high_u8(high_u8));
                let hf_c = vfmaq_f32(
                    v_bias,
                    vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16_hi))),
                    v_scale,
                );
                let hf_d = vfmaq_f32(
                    v_bias,
                    vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16_hi))),
                    v_scale,
                );

                vst1q_f32(out.as_mut_ptr().add(w_start + 16), vzip1q_f32(f_c, hf_c));
                vst1q_f32(out.as_mut_ptr().add(w_start + 20), vzip2q_f32(f_c, hf_c));
                vst1q_f32(out.as_mut_ptr().add(w_start + 24), vzip1q_f32(f_d, hf_d));
                vst1q_f32(out.as_mut_ptr().add(w_start + 28), vzip2q_f32(f_d, hf_d));
                i += 16;
            } else {
                for k in 0..16 {
                    let byte = packed[i + k];
                    let idx = (i + k) * 2;
                    let g0 = idx / group_size;
                    let g1 = (idx + 1) / group_size;
                    out[idx] = ((byte & 0x0F) as f32) * scale.get(g0).copied().unwrap_or(1.0)
                        + bias.get(g0).copied().unwrap_or(0.0);
                    out[idx + 1] = ((byte >> 4) as f32) * scale.get(g1).copied().unwrap_or(1.0)
                        + bias.get(g1).copied().unwrap_or(0.0);
                }
                i += 16;
            }
        }

        while i < n {
            let byte = packed[i];
            let idx = i * 2;
            let g0 = idx / group_size;
            let g1 = (idx + 1) / group_size;
            out[idx] = ((byte & 0x0F) as f32) * scale.get(g0).copied().unwrap_or(1.0)
                + bias.get(g0).copied().unwrap_or(0.0);
            out[idx + 1] = ((byte >> 4) as f32) * scale.get(g1).copied().unwrap_or(1.0)
                + bias.get(g1).copied().unwrap_or(0.0);
            i += 1;
        }
    }

    #[cfg(target_arch = "x86_64")]
    unsafe fn dequantize_row_x86(
        packed: &[u8],
        out: &mut [f32],
        scale: &[f32],
        bias: &[f32],
        group_size: usize,
    ) {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            Self::dequantize_row_avx2(packed, out, scale, bias, group_size);
        } else {
            Self::dequantize_row_scalar(packed, out, scale, bias, group_size);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn dequantize_row_avx2(
        packed: &[u8],
        out: &mut [f32],
        scale: &[f32],
        bias: &[f32],
        group_size: usize,
    ) {
        Self::dequantize_row_scalar(packed, out, scale, bias, group_size);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dequantize_and_gemv_match_scalar_reference() {
        let eng = UniversalEngineCore::new();
        let packed = vec![0x32u8, 0x54, 0x10, 0x76]; // 2 rows x 2 packed bytes (4 weights/row)
        let scale = vec![0.5f32, 1.0];
        let bias = vec![-1.0f32, 0.0];
        let x = vec![1.0f32, 2.0, 3.0, 4.0];

        let deq = eng
            .dequantize_4bit(&packed, 2, 2, &scale, 1, &bias, 1, 4)
            .unwrap();
        assert_eq!(deq.len(), 8);
        assert!((deq[0] - 0.0).abs() < 1e-6); // 2 * 0.5 - 1.0
        assert!((deq[1] - 0.5).abs() < 1e-6); // 3 * 0.5 - 1.0

        let y = eng
            .gemv_4bit(&x, &packed, 2, 2, &scale, 1, &bias, 1, 4)
            .unwrap();
        assert_eq!(y.len(), 2);
        let expected0: f32 = (0..4).map(|i| deq[i] * x[i]).sum();
        let expected1: f32 = (0..4).map(|i| deq[4 + i] * x[i]).sum();
        assert!((y[0] - expected0).abs() < 1e-5);
        assert!((y[1] - expected1).abs() < 1e-5);
    }

    #[test]
    fn validates_group_size_and_shape_mismatches() {
        let eng = UniversalEngineCore::new();
        assert!(eng
            .dequantize_4bit(&[0u8], 1, 1, &[1.0], 1, &[0.0], 1, 0)
            .is_err());
        assert!(eng
            .gemv_4bit(&[1.0], &[0u8], 1, 1, &[1.0], 1, &[0.0], 1, 4)
            .is_err());
    }
}
