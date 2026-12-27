//! Channels-last (`[L, C]`) AVX-512F, AVX2+FMA, and scalar kernels for `BoundaryNet`.
//!
//! Executing internal `BoundaryNet` layers in `[L, C]` (`C = 64` or `C = 32`) eliminates
//! power-of-2 stride L1d set-conflict thrashing (e.g., `len=1024 -> 4096B` stride) and
//! maps `C=64` to 4 contiguous 512-bit `ZMM` registers (`C=32` to 2 `ZMM` registers).

use crate::nn::simd;
#[cfg(target_arch = "x86_64")]
use crate::nn::simd::has_avx2_fma;
#[cfg(target_arch = "x86_64")]
use std::sync::OnceLock;

#[cfg(target_arch = "x86_64")]
#[inline]
pub fn has_avx512f_fma() -> bool {
    static DETECTED: OnceLock<bool> = OnceLock::new();
    *DETECTED.get_or_init(|| {
        std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("fma")
    })
}

/// Transpose `[in_c, len]` -> `[len, in_c]` for contiguous `[L, C]` entry.
pub fn transpose_cxl_to_lxc(in_c: usize, src: &[f32], len: usize, dst: &mut [f32]) {
    let need = in_c.checked_mul(len).expect("size overflow");
    assert_eq!(src.len(), need);
    assert_eq!(dst.len(), need);
    for t in 0..len {
        let out = &mut dst[t * in_c..(t + 1) * in_c];
        for c in 0..in_c {
            out[c] = src[c * len + t];
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn conv1d_stem_lc(
    in_c: usize,
    out_c: usize,
    kernel_size: usize,
    padding: usize,
    len: usize,
    weight_k_ic_oc: &[f32],
    input_lc: &[f32],
    out_lc: &mut [f32],
) {
    let w_need = kernel_size
        .checked_mul(in_c)
        .and_then(|v| v.checked_mul(out_c))
        .expect("size overflow");
    assert!(weight_k_ic_oc.len() >= w_need);
    assert!(input_lc.len() >= len.checked_mul(in_c).expect("size overflow"));
    assert!(out_lc.len() >= len.checked_mul(out_c).expect("size overflow"));
    assert!(len.checked_add(padding).is_some(), "len + padding overflow");
    #[cfg(target_arch = "x86_64")]
    if has_avx512f_fma() && out_c > 0 && out_c.is_multiple_of(16) {
        // SAFETY: AVX-512F + FMA verified at runtime, `out_c % 16 == 0`, and slice lengths asserted above.
        unsafe {
            avx512::conv1d_stem_lc(
                in_c,
                out_c,
                kernel_size,
                padding,
                len,
                weight_k_ic_oc,
                input_lc,
                out_lc,
            )
        };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && out_c > 0 && out_c.is_multiple_of(8) {
        // SAFETY: AVX2+FMA verified at runtime, `out_c % 8 == 0`, and slice lengths asserted above.
        unsafe {
            avx2::conv1d_stem_lc(
                in_c,
                out_c,
                kernel_size,
                padding,
                len,
                weight_k_ic_oc,
                input_lc,
                out_lc,
            )
        };
        return;
    }
    scalar_lc::conv1d_stem_lc(
        in_c,
        out_c,
        kernel_size,
        padding,
        len,
        weight_k_ic_oc,
        input_lc,
        out_lc,
    );
}

pub fn conv1d_pw_lc(
    in_c: usize,
    out_c: usize,
    len: usize,
    weight_ic_oc: &[f32],
    bias: &[f32],
    input_lc: &[f32],
    out_lc: &mut [f32],
) {
    assert!(weight_ic_oc.len() >= in_c.checked_mul(out_c).expect("size overflow"));
    assert!(bias.len() >= out_c);
    assert!(input_lc.len() >= len.checked_mul(in_c).expect("size overflow"));
    assert!(out_lc.len() >= len.checked_mul(out_c).expect("size overflow"));
    #[cfg(target_arch = "x86_64")]
    if has_avx512f_fma() && (out_c == 64 || out_c == 32) {
        // SAFETY: AVX-512F + FMA verified at runtime, `out_c` is 32 or 64, and slice lengths asserted above.
        unsafe {
            avx512::conv1d_pw_lc(in_c, out_c, len, weight_ic_oc, bias, input_lc, out_lc);
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && out_c > 0 && out_c.is_multiple_of(8) {
        // SAFETY: AVX2+FMA verified at runtime, `out_c % 8 == 0`, and slice lengths asserted above.
        unsafe {
            avx2::conv1d_pw_lc(in_c, out_c, len, weight_ic_oc, bias, input_lc, out_lc);
        }
        return;
    }
    scalar_lc::conv1d_pw_lc(in_c, out_c, len, weight_ic_oc, bias, input_lc, out_lc);
}

pub fn conv1d_dw_k5_lc(
    channels: usize,
    len: usize,
    padding: usize,
    dilation: usize,
    weight_k_c: &[f32],
    input_lc: &[f32],
    out_lc: &mut [f32],
) {
    assert!(weight_k_c.len() >= 5_usize.checked_mul(channels).expect("size overflow"));
    let buf_need = len.checked_mul(channels).expect("size overflow");
    assert!(input_lc.len() >= buf_need);
    assert!(out_lc.len() >= buf_need);
    assert!(len.checked_add(padding).is_some(), "len + padding overflow");
    assert!(4_usize.checked_mul(dilation).is_some(), "dilation overflow");
    #[cfg(target_arch = "x86_64")]
    if has_avx512f_fma() && (channels == 64 || channels == 32) {
        // SAFETY: AVX-512F + FMA verified at runtime, `channels` is 32 or 64, and slice lengths asserted above.
        unsafe {
            avx512::conv1d_dw_k5_lc(
                channels, len, padding, dilation, weight_k_c, input_lc, out_lc,
            );
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && channels > 0 && channels.is_multiple_of(8) {
        // SAFETY: AVX2+FMA verified at runtime, `channels % 8 == 0`, and slice lengths asserted above.
        unsafe {
            avx2::conv1d_dw_k5_lc(
                channels, len, padding, dilation, weight_k_c, input_lc, out_lc,
            );
        }
        return;
    }
    scalar_lc::conv1d_dw_k5_lc(
        channels, len, padding, dilation, weight_k_c, input_lc, out_lc,
    );
}

/// Pointwise LayerNorm over channel axis `C` independently at each position `t`, fused with SiLU.
pub fn layer_norm_lc_silu(
    num_channels: usize,
    eps: f32,
    weight: &[f32],
    bias: &[f32],
    data_lc: &mut [f32],
    len: usize,
) {
    assert!(num_channels > 0);
    assert!(weight.len() >= num_channels && bias.len() >= num_channels);
    assert!(data_lc.len() >= len.checked_mul(num_channels).expect("size overflow"));
    if len == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx512f_fma() && (num_channels == 64 || num_channels == 32) {
        // SAFETY: AVX-512F + FMA verified at runtime, `num_channels` is 32 or 64, and slice lengths asserted above.
        unsafe {
            avx512::layer_norm_lc_silu(num_channels, eps, weight, bias, data_lc, len);
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && num_channels.is_multiple_of(8) {
        // SAFETY: AVX2+FMA verified at runtime, `num_channels % 8 == 0`, and slice lengths asserted above.
        unsafe {
            avx2::layer_norm_lc_silu(num_channels, eps, weight, bias, data_lc, len);
        }
        return;
    }
    scalar_lc::layer_norm_lc_silu(num_channels, eps, weight, bias, data_lc, len);
}

/// Pointwise LayerNorm over channel axis `C` independently at each position `t`, fused with residual add + SiLU.
#[allow(clippy::too_many_arguments)]
pub fn layer_norm_lc_add_silu(
    num_channels: usize,
    eps: f32,
    weight: &[f32],
    bias: &[f32],
    data_lc: &mut [f32],
    res_lc: &[f32],
    len: usize,
) {
    assert!(num_channels > 0);
    assert!(weight.len() >= num_channels && bias.len() >= num_channels);
    let need = len.checked_mul(num_channels).expect("size overflow");
    assert!(data_lc.len() >= need && res_lc.len() >= need);
    if len == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx512f_fma() && (num_channels == 64 || num_channels == 32) {
        // SAFETY: AVX-512F + FMA verified at runtime, `num_channels` is 32 or 64, and slice lengths asserted above.
        unsafe {
            avx512::layer_norm_lc_add_silu(num_channels, eps, weight, bias, data_lc, res_lc, len);
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && num_channels.is_multiple_of(8) {
        // SAFETY: AVX2+FMA verified at runtime, `num_channels % 8 == 0`, and slice lengths asserted above.
        unsafe {
            avx2::layer_norm_lc_add_silu(num_channels, eps, weight, bias, data_lc, res_lc, len);
        }
        return;
    }
    scalar_lc::layer_norm_lc_add_silu(num_channels, eps, weight, bias, data_lc, res_lc, len);
}

#[allow(clippy::too_many_arguments)]
pub fn conv1d_dw_k5_ln_silu_lc(
    channels: usize,
    len: usize,
    padding: usize,
    dilation: usize,
    dw_weight_k_c: &[f32],
    eps: f32,
    ln_weight: &[f32],
    ln_bias: &[f32],
    input_lc: &[f32],
    out_lc: &mut [f32],
) {
    if len == 0 || channels == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512f_fma() && channels == 32 {
            unsafe {
                avx512::conv1d_dw_k5_ln_silu_lc(
                    channels,
                    len,
                    padding,
                    dilation,
                    dw_weight_k_c,
                    eps,
                    ln_weight,
                    ln_bias,
                    input_lc,
                    out_lc,
                );
            }
            return;
        }
    }
    conv1d_dw_k5_lc(
        channels,
        len,
        padding,
        dilation,
        dw_weight_k_c,
        input_lc,
        out_lc,
    );
    layer_norm_lc_silu(channels, eps, ln_weight, ln_bias, out_lc, len);
}

#[allow(clippy::too_many_arguments)]
pub fn conv1d_pw_ln_add_silu_lc(
    channels: usize,
    len: usize,
    pw_weight_ic_oc: &[f32],
    pw_bias: &[f32],
    eps: f32,
    ln_weight: &[f32],
    ln_bias: &[f32],
    input_lc: &[f32],
    res_lc: &[f32],
    out_lc: &mut [f32],
) {
    if len == 0 || channels == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512f_fma() && channels == 32 {
            unsafe {
                avx512::conv1d_pw_ln_add_silu_lc(
                    channels,
                    len,
                    pw_weight_ic_oc,
                    pw_bias,
                    eps,
                    ln_weight,
                    ln_bias,
                    input_lc,
                    res_lc,
                    out_lc,
                );
            }
            return;
        }
    }
    conv1d_pw_lc(
        channels,
        channels,
        len,
        pw_weight_ic_oc,
        pw_bias,
        input_lc,
        out_lc,
    );
    layer_norm_lc_add_silu(channels, eps, ln_weight, ln_bias, out_lc, res_lc, len);
}

#[allow(dead_code)]
pub fn group_norm_lc_silu(
    num_groups: usize,
    num_channels: usize,
    eps: f32,
    weight: &[f32],
    bias: &[f32],
    data_lc: &mut [f32],
    len: usize,
) {
    assert!(num_groups > 0 && num_channels.is_multiple_of(num_groups));
    assert!(weight.len() >= num_channels && bias.len() >= num_channels);
    assert!(data_lc.len() >= len.checked_mul(num_channels).expect("size overflow"));
    #[cfg(target_arch = "x86_64")]
    if has_avx512f_fma()
        && (num_channels == 64 || num_channels == 32)
        && (num_channels / num_groups) == 8
    {
        // SAFETY: AVX-512F + FMA verified at runtime; `(num_channels, num_groups)` is `(64, 8)` or `(32, 4)`, and slice lengths asserted above.
        unsafe {
            avx512::group_norm_lc_silu(num_groups, num_channels, eps, weight, bias, data_lc, len);
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma()
        && num_groups <= 8
        && num_channels > 0
        && num_channels.is_multiple_of(8)
        && (num_channels / num_groups) == 8
    {
        // SAFETY: AVX2+FMA verified at runtime; `num_groups <= 8`, `c_per_g == 8`, and slice lengths asserted above.
        unsafe {
            avx2::group_norm_lc_silu(num_groups, num_channels, eps, weight, bias, data_lc, len);
        }
        return;
    }
    scalar_lc::group_norm_lc_silu(num_groups, num_channels, eps, weight, bias, data_lc, len);
}

#[allow(dead_code, clippy::too_many_arguments)]
pub fn group_norm_lc_add_silu(
    num_groups: usize,
    num_channels: usize,
    eps: f32,
    weight: &[f32],
    bias: &[f32],
    data_lc: &mut [f32],
    res_lc: &[f32],
    len: usize,
) {
    assert!(num_groups > 0 && num_channels.is_multiple_of(num_groups));
    assert!(weight.len() >= num_channels && bias.len() >= num_channels);
    let need = len.checked_mul(num_channels).expect("size overflow");
    assert!(data_lc.len() >= need && res_lc.len() >= need);
    #[cfg(target_arch = "x86_64")]
    if has_avx512f_fma()
        && (num_channels == 64 || num_channels == 32)
        && (num_channels / num_groups) == 8
    {
        // SAFETY: AVX-512F + FMA verified at runtime; `(num_channels, num_groups)` is `(64, 8)` or `(32, 4)`, and slice lengths asserted above.
        unsafe {
            avx512::group_norm_lc_add_silu(
                num_groups,
                num_channels,
                eps,
                weight,
                bias,
                data_lc,
                res_lc,
                len,
            );
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma()
        && num_groups <= 8
        && num_channels > 0
        && num_channels.is_multiple_of(8)
        && (num_channels / num_groups) == 8
    {
        // SAFETY: AVX2+FMA verified at runtime; `num_groups <= 8`, `c_per_g == 8`, and slice lengths asserted above.
        unsafe {
            avx2::group_norm_lc_add_silu(
                num_groups,
                num_channels,
                eps,
                weight,
                bias,
                data_lc,
                res_lc,
                len,
            );
        }
        return;
    }
    scalar_lc::group_norm_lc_add_silu(
        num_groups,
        num_channels,
        eps,
        weight,
        bias,
        data_lc,
        res_lc,
        len,
    );
}

#[inline]
pub fn silu_lc_inplace(xs: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx512f_fma() && xs.len() >= 16 {
        // SAFETY: AVX-512F + FMA verified at runtime.
        unsafe { avx512::silu_inplace(xs) };
        return;
    }
    simd::silu_inplace(xs);
}

#[inline]
pub fn add_lc_inplace(dst: &mut [f32], src: &[f32]) {
    assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx512f_fma() && dst.len() >= 16 {
        // SAFETY: AVX-512F + FMA verified at runtime and `dst.len() == src.len()`.
        unsafe { avx512::add_inplace(dst, src) };
        return;
    }
    simd::add_inplace(dst, src);
}

#[allow(clippy::too_many_arguments)]
pub fn heads_64_to_8_lc(
    len: usize,
    weight_ic_oc8: &[f32],
    bias8: &[f32; 8],
    input_lc: &[f32],
    tss: &mut [f32],
    tes: &mut [f32],
    ttz: &mut [f32],
    split: &mut [f32],
    state_logits: &mut [f32],
) {
    assert!(weight_ic_oc8.len() >= 64 * 8);
    assert!(input_lc.len() >= len.checked_mul(64).expect("size overflow"));
    assert!(tss.len() >= len && tes.len() >= len && ttz.len() >= len && split.len() >= len);
    assert!(state_logits.len() >= 4_usize.checked_mul(len).expect("size overflow"));
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: AVX2+FMA verified at runtime (8 outputs fit in 1 YMM register) and all slice lengths asserted above.
        unsafe {
            avx2::heads_64_to_8_lc(
                len,
                weight_ic_oc8,
                bias8,
                input_lc,
                tss,
                tes,
                ttz,
                split,
                state_logits,
            );
        }
        return;
    }
    scalar_lc::heads_64_to_8_lc(
        len,
        weight_ic_oc8,
        bias8,
        input_lc,
        tss,
        tes,
        ttz,
        split,
        state_logits,
    );
}

pub fn heads_32_to_3_lc(
    len: usize,
    weight_ic_oc4: &[f32],
    bias4: &[f32; 4],
    input_lc: &[f32],
    tss: &mut [f32],
    tes: &mut [f32],
    split: &mut [f32],
) {
    assert!(weight_ic_oc4.len() >= 32 * 4);
    assert!(input_lc.len() >= len.checked_mul(32).expect("size overflow"));
    assert!(tss.len() >= len && tes.len() >= len && split.len() >= len);
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: AVX2+FMA verified at runtime and all slice lengths asserted above.
        unsafe {
            avx2::heads_32_to_3_lc(len, weight_ic_oc4, bias4, input_lc, tss, tes, split);
        }
        return;
    }
    scalar_lc::heads_32_to_3_lc(len, weight_ic_oc4, bias4, input_lc, tss, tes, split);
}

// ===========================================================================
// Scalar [L, C] reference implementations
// ===========================================================================

pub mod scalar_lc {
    use crate::nn::simd::scalar;

    #[allow(clippy::too_many_arguments)]
    pub fn conv1d_stem_lc(
        in_c: usize,
        out_c: usize,
        kernel_size: usize,
        padding: usize,
        len: usize,
        weight_k_ic_oc: &[f32],
        input_lc: &[f32],
        out_lc: &mut [f32],
    ) {
        out_lc.fill(0.0);
        for t in 0..len {
            let out_row = &mut out_lc[t * out_c..(t + 1) * out_c];
            for k in 0..kernel_size {
                let in_pos = (t + k) as isize - padding as isize;
                if in_pos < 0 || (in_pos as usize) >= len {
                    continue;
                }
                let in_row = &input_lc[(in_pos as usize) * in_c..((in_pos as usize) + 1) * in_c];
                let w_k = &weight_k_ic_oc[k * in_c * out_c..(k + 1) * in_c * out_c];
                for ic in 0..in_c {
                    let x = in_row[ic];
                    let w_row = &w_k[ic * out_c..(ic + 1) * out_c];
                    for oc in 0..out_c {
                        out_row[oc] += w_row[oc] * x;
                    }
                }
            }
        }
    }

    pub fn conv1d_pw_lc(
        in_c: usize,
        out_c: usize,
        len: usize,
        weight_ic_oc: &[f32],
        bias: &[f32],
        input_lc: &[f32],
        out_lc: &mut [f32],
    ) {
        for t in 0..len {
            let in_row = &input_lc[t * in_c..(t + 1) * in_c];
            let out_row = &mut out_lc[t * out_c..(t + 1) * out_c];
            out_row.copy_from_slice(&bias[..out_c]);
            for ic in 0..in_c {
                let x = in_row[ic];
                let w_row = &weight_ic_oc[ic * out_c..(ic + 1) * out_c];
                for oc in 0..out_c {
                    out_row[oc] += w_row[oc] * x;
                }
            }
        }
    }

    pub fn conv1d_dw_k5_lc(
        channels: usize,
        len: usize,
        padding: usize,
        dilation: usize,
        weight_k_c: &[f32],
        input_lc: &[f32],
        out_lc: &mut [f32],
    ) {
        for t in 0..len {
            let out_row = &mut out_lc[t * channels..(t + 1) * channels];
            out_row.fill(0.0);
            for k in 0..5 {
                let in_pos = (t + k * dilation) as isize - padding as isize;
                if in_pos < 0 || (in_pos as usize) >= len {
                    continue;
                }
                let in_row =
                    &input_lc[(in_pos as usize) * channels..((in_pos as usize) + 1) * channels];
                let w_row = &weight_k_c[k * channels..(k + 1) * channels];
                for c in 0..channels {
                    out_row[c] += w_row[c] * in_row[c];
                }
            }
        }
    }

    pub fn layer_norm_lc_silu(
        num_channels: usize,
        eps: f32,
        weight: &[f32],
        bias: &[f32],
        data_lc: &mut [f32],
        len: usize,
    ) {
        if len == 0 || num_channels == 0 {
            return;
        }
        let inv_c = 1.0_f64 / (num_channels as f64);
        let eps64 = eps as f64;
        for t in 0..len {
            let row = &mut data_lc[t * num_channels..(t + 1) * num_channels];
            let mut sum = 0.0_f64;
            for &v in row.iter() {
                sum += v as f64;
            }
            let mean = sum * inv_c;
            let mut var_sum = 0.0_f64;
            for &v in row.iter() {
                let d = (v as f64) - mean;
                var_sum += d * d;
            }
            let inv_std = (1.0 / (var_sum * inv_c + eps64).sqrt()) as f32;
            let mean_f32 = mean as f32;
            for c in 0..num_channels {
                let y = (row[c] - mean_f32) * inv_std * weight[c] + bias[c];
                row[c] = scalar::silu(y);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn layer_norm_lc_add_silu(
        num_channels: usize,
        eps: f32,
        weight: &[f32],
        bias: &[f32],
        data_lc: &mut [f32],
        res_lc: &[f32],
        len: usize,
    ) {
        if len == 0 || num_channels == 0 {
            return;
        }
        let inv_c = 1.0_f64 / (num_channels as f64);
        let eps64 = eps as f64;
        for t in 0..len {
            let row = &mut data_lc[t * num_channels..(t + 1) * num_channels];
            let res = &res_lc[t * num_channels..(t + 1) * num_channels];
            let mut sum = 0.0_f64;
            for &v in row.iter() {
                sum += v as f64;
            }
            let mean = sum * inv_c;
            let mut var_sum = 0.0_f64;
            for &v in row.iter() {
                let d = (v as f64) - mean;
                var_sum += d * d;
            }
            let inv_std = (1.0 / (var_sum * inv_c + eps64).sqrt()) as f32;
            let mean_f32 = mean as f32;
            for c in 0..num_channels {
                let y = (row[c] - mean_f32) * inv_std * weight[c] + bias[c];
                row[c] = scalar::silu(y + res[c]);
            }
        }
    }

    #[allow(dead_code)]
    pub fn group_norm_lc_silu(
        num_groups: usize,
        num_channels: usize,
        eps: f32,
        weight: &[f32],
        bias: &[f32],
        data_lc: &mut [f32],
        len: usize,
    ) {
        if len == 0 {
            return;
        }
        let c_per_g = num_channels / num_groups;
        let elems = (c_per_g * len) as f64;
        let mut sums = vec![0.0_f64; num_groups];
        for t in 0..len {
            let row = &data_lc[t * num_channels..(t + 1) * num_channels];
            for g in 0..num_groups {
                let g_slice = &row[g * c_per_g..(g + 1) * c_per_g];
                let mut s = 0.0_f64;
                for &v in g_slice {
                    s += v as f64;
                }
                sums[g] += s;
            }
        }
        let mut means = vec![0.0_f64; num_groups];
        for g in 0..num_groups {
            means[g] = sums[g] / elems;
        }

        let mut vars = vec![0.0_f64; num_groups];
        for t in 0..len {
            let row = &data_lc[t * num_channels..(t + 1) * num_channels];
            for g in 0..num_groups {
                let m = means[g];
                let g_slice = &row[g * c_per_g..(g + 1) * c_per_g];
                let mut vs = 0.0_f64;
                for &v in g_slice {
                    let d = (v as f64) - m;
                    vs += d * d;
                }
                vars[g] += vs;
            }
        }

        let mut inv_stds = vec![0.0_f32; num_groups];
        let mut mean_f32 = vec![0.0_f32; num_groups];
        for g in 0..num_groups {
            let v = vars[g] / elems;
            inv_stds[g] = (1.0 / (v + eps as f64).sqrt()) as f32;
            mean_f32[g] = means[g] as f32;
        }

        for t in 0..len {
            let row = &mut data_lc[t * num_channels..(t + 1) * num_channels];
            for c in 0..num_channels {
                let g = c / c_per_g;
                let y = (row[c] - mean_f32[g]) * (weight[c] * inv_stds[g]) + bias[c];
                row[c] = scalar::silu(y);
            }
        }
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub fn group_norm_lc_add_silu(
        num_groups: usize,
        num_channels: usize,
        eps: f32,
        weight: &[f32],
        bias: &[f32],
        data_lc: &mut [f32],
        res_lc: &[f32],
        len: usize,
    ) {
        if len == 0 {
            return;
        }
        let c_per_g = num_channels / num_groups;
        let elems = (c_per_g * len) as f64;
        let mut sums = vec![0.0_f64; num_groups];
        for t in 0..len {
            let row = &data_lc[t * num_channels..(t + 1) * num_channels];
            for g in 0..num_groups {
                let g_slice = &row[g * c_per_g..(g + 1) * c_per_g];
                let mut s = 0.0_f64;
                for &v in g_slice {
                    s += v as f64;
                }
                sums[g] += s;
            }
        }
        let mut means = vec![0.0_f64; num_groups];
        for g in 0..num_groups {
            means[g] = sums[g] / elems;
        }

        let mut vars = vec![0.0_f64; num_groups];
        for t in 0..len {
            let row = &data_lc[t * num_channels..(t + 1) * num_channels];
            for g in 0..num_groups {
                let m = means[g];
                let g_slice = &row[g * c_per_g..(g + 1) * c_per_g];
                let mut vs = 0.0_f64;
                for &v in g_slice {
                    let d = (v as f64) - m;
                    vs += d * d;
                }
                vars[g] += vs;
            }
        }

        let mut inv_stds = vec![0.0_f32; num_groups];
        let mut mean_f32 = vec![0.0_f32; num_groups];
        for g in 0..num_groups {
            let v = vars[g] / elems;
            inv_stds[g] = (1.0 / (v + eps as f64).sqrt()) as f32;
            mean_f32[g] = means[g] as f32;
        }

        for t in 0..len {
            let row = &mut data_lc[t * num_channels..(t + 1) * num_channels];
            let res = &res_lc[t * num_channels..(t + 1) * num_channels];
            for c in 0..num_channels {
                let g = c / c_per_g;
                let y = (row[c] - mean_f32[g]) * (weight[c] * inv_stds[g]) + bias[c];
                row[c] = scalar::silu(y + res[c]);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn heads_64_to_8_lc(
        len: usize,
        weight_ic_oc8: &[f32],
        bias8: &[f32; 8],
        input_lc: &[f32],
        tss: &mut [f32],
        tes: &mut [f32],
        ttz: &mut [f32],
        split: &mut [f32],
        state_logits: &mut [f32],
    ) {
        for t in 0..len {
            let in_row = &input_lc[t * 64..(t + 1) * 64];
            let mut acc = *bias8;
            for ic in 0..64 {
                let x = in_row[ic];
                let w = &weight_ic_oc8[ic * 8..(ic + 1) * 8];
                for oc in 0..8 {
                    acc[oc] += w[oc] * x;
                }
            }
            tss[t] = acc[0];
            tes[t] = acc[1];
            ttz[t] = acc[2];
            split[t] = acc[3];
            state_logits[t] = acc[4];
            state_logits[len + t] = acc[5];
            state_logits[2 * len + t] = acc[6];
            state_logits[3 * len + t] = acc[7];
        }
    }

    pub fn heads_32_to_3_lc(
        len: usize,
        weight_ic_oc4: &[f32],
        bias4: &[f32; 4],
        input_lc: &[f32],
        tss: &mut [f32],
        tes: &mut [f32],
        split: &mut [f32],
    ) {
        for t in 0..len {
            let in_row = &input_lc[t * 32..(t + 1) * 32];
            let mut acc = *bias4;
            for ic in 0..32 {
                let x = in_row[ic];
                let w = &weight_ic_oc4[ic * 4..(ic + 1) * 4];
                for oc in 0..3 {
                    acc[oc] += w[oc] * x;
                }
            }
            tss[t] = acc[0];
            tes[t] = acc[1];
            split[t] = acc[2];
        }
    }
}

// ===========================================================================
// AVX2 + FMA [L, C] fallback kernels (for CPUs without AVX-512F)
// ===========================================================================

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::scalar_lc;
    use crate::nn::simd::avx2::fast_exp_ps;
    use crate::nn::simd::scalar;
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn hsum_pd(v: __m256d) -> f64 {
        let hi = _mm256_extractf128_pd::<1>(v);
        let lo = _mm256_castpd256_pd128(v);
        let sum128 = _mm_add_pd(lo, hi);
        let shuf = _mm_unpackhi_pd(sum128, sum128);
        _mm_cvtsd_f64(_mm_add_sd(sum128, shuf))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn silu_ps(x: __m256) -> __m256 {
        let neg_x = _mm256_sub_ps(_mm256_setzero_ps(), x);
        let e = fast_exp_ps(neg_x);
        _mm256_div_ps(x, _mm256_add_ps(_mm256_set1_ps(1.0), e))
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn conv1d_stem_lc(
        in_c: usize,
        out_c: usize,
        kernel_size: usize,
        padding: usize,
        len: usize,
        weight_k_ic_oc: &[f32],
        input_lc: &[f32],
        out_lc: &mut [f32],
    ) {
        let oc_chunks = out_c / 8;
        let in_ptr = input_lc.as_ptr();
        let out_ptr = out_lc.as_mut_ptr();
        let w_ptr = weight_k_ic_oc.as_ptr();

        for t in 0..len {
            let mut oc_b = 0;
            while oc_b < oc_chunks {
                let oc = oc_b * 8;
                let mut acc = _mm256_setzero_ps();
                for k in 0..kernel_size {
                    let in_pos = (t + k) as isize - padding as isize;
                    if in_pos < 0 || (in_pos as usize) >= len {
                        continue;
                    }
                    let in_row = in_ptr.add((in_pos as usize) * in_c);
                    let wk = w_ptr.add(k * in_c * out_c + oc);
                    for ic in 0..in_c {
                        let x = _mm256_set1_ps(*in_row.add(ic));
                        let w = _mm256_loadu_ps(wk.add(ic * out_c));
                        acc = _mm256_fmadd_ps(w, x, acc);
                    }
                }
                _mm256_storeu_ps(out_ptr.add(t * out_c + oc), acc);
                oc_b += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn conv1d_pw_lc(
        in_c: usize,
        out_c: usize,
        len: usize,
        weight_ic_oc: &[f32],
        bias: &[f32],
        input_lc: &[f32],
        out_lc: &mut [f32],
    ) {
        let in_ptr = input_lc.as_ptr();
        let out_ptr = out_lc.as_mut_ptr();
        let w_ptr = weight_ic_oc.as_ptr();
        let b_ptr = bias.as_ptr();

        if out_c == 64 {
            for t in 0..len {
                let in_row = in_ptr.add(t * in_c);
                let out_row = out_ptr.add(t * 64);
                let mut a0 = _mm256_loadu_ps(b_ptr);
                let mut a1 = _mm256_loadu_ps(b_ptr.add(8));
                let mut a2 = _mm256_loadu_ps(b_ptr.add(16));
                let mut a3 = _mm256_loadu_ps(b_ptr.add(24));
                let mut a4 = _mm256_loadu_ps(b_ptr.add(32));
                let mut a5 = _mm256_loadu_ps(b_ptr.add(40));
                let mut a6 = _mm256_loadu_ps(b_ptr.add(48));
                let mut a7 = _mm256_loadu_ps(b_ptr.add(56));
                for ic in 0..in_c {
                    let x = _mm256_set1_ps(*in_row.add(ic));
                    let wr = w_ptr.add(ic * 64);
                    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(wr), x, a0);
                    a1 = _mm256_fmadd_ps(_mm256_loadu_ps(wr.add(8)), x, a1);
                    a2 = _mm256_fmadd_ps(_mm256_loadu_ps(wr.add(16)), x, a2);
                    a3 = _mm256_fmadd_ps(_mm256_loadu_ps(wr.add(24)), x, a3);
                    a4 = _mm256_fmadd_ps(_mm256_loadu_ps(wr.add(32)), x, a4);
                    a5 = _mm256_fmadd_ps(_mm256_loadu_ps(wr.add(40)), x, a5);
                    a6 = _mm256_fmadd_ps(_mm256_loadu_ps(wr.add(48)), x, a6);
                    a7 = _mm256_fmadd_ps(_mm256_loadu_ps(wr.add(56)), x, a7);
                }
                _mm256_storeu_ps(out_row, a0);
                _mm256_storeu_ps(out_row.add(8), a1);
                _mm256_storeu_ps(out_row.add(16), a2);
                _mm256_storeu_ps(out_row.add(24), a3);
                _mm256_storeu_ps(out_row.add(32), a4);
                _mm256_storeu_ps(out_row.add(40), a5);
                _mm256_storeu_ps(out_row.add(48), a6);
                _mm256_storeu_ps(out_row.add(56), a7);
            }
            return;
        }

        if out_c == 32 {
            let mut t = 0;
            while t + 2 <= len {
                let ir0 = in_ptr.add(t * in_c);
                let ir1 = in_ptr.add((t + 1) * in_c);
                let or0 = out_ptr.add(t * 32);
                let or1 = out_ptr.add((t + 1) * 32);
                let mut a0 = _mm256_loadu_ps(b_ptr);
                let mut a1 = _mm256_loadu_ps(b_ptr.add(8));
                let mut a2 = _mm256_loadu_ps(b_ptr.add(16));
                let mut a3 = _mm256_loadu_ps(b_ptr.add(24));
                let mut b0 = a0;
                let mut b1 = a1;
                let mut b2 = a2;
                let mut b3 = a3;
                for ic in 0..in_c {
                    let x0 = _mm256_set1_ps(*ir0.add(ic));
                    let x1 = _mm256_set1_ps(*ir1.add(ic));
                    let wr = w_ptr.add(ic * 32);
                    let w0 = _mm256_loadu_ps(wr);
                    let w1 = _mm256_loadu_ps(wr.add(8));
                    let w2 = _mm256_loadu_ps(wr.add(16));
                    let w3 = _mm256_loadu_ps(wr.add(24));
                    a0 = _mm256_fmadd_ps(w0, x0, a0);
                    a1 = _mm256_fmadd_ps(w1, x0, a1);
                    a2 = _mm256_fmadd_ps(w2, x0, a2);
                    a3 = _mm256_fmadd_ps(w3, x0, a3);
                    b0 = _mm256_fmadd_ps(w0, x1, b0);
                    b1 = _mm256_fmadd_ps(w1, x1, b1);
                    b2 = _mm256_fmadd_ps(w2, x1, b2);
                    b3 = _mm256_fmadd_ps(w3, x1, b3);
                }
                _mm256_storeu_ps(or0, a0);
                _mm256_storeu_ps(or0.add(8), a1);
                _mm256_storeu_ps(or0.add(16), a2);
                _mm256_storeu_ps(or0.add(24), a3);
                _mm256_storeu_ps(or1, b0);
                _mm256_storeu_ps(or1.add(8), b1);
                _mm256_storeu_ps(or1.add(16), b2);
                _mm256_storeu_ps(or1.add(24), b3);
                t += 2;
            }
            if t < len {
                let ir0 = in_ptr.add(t * in_c);
                let or0 = out_ptr.add(t * 32);
                let mut a0 = _mm256_loadu_ps(b_ptr);
                let mut a1 = _mm256_loadu_ps(b_ptr.add(8));
                let mut a2 = _mm256_loadu_ps(b_ptr.add(16));
                let mut a3 = _mm256_loadu_ps(b_ptr.add(24));
                for ic in 0..in_c {
                    let x0 = _mm256_set1_ps(*ir0.add(ic));
                    let wr = w_ptr.add(ic * 32);
                    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(wr), x0, a0);
                    a1 = _mm256_fmadd_ps(_mm256_loadu_ps(wr.add(8)), x0, a1);
                    a2 = _mm256_fmadd_ps(_mm256_loadu_ps(wr.add(16)), x0, a2);
                    a3 = _mm256_fmadd_ps(_mm256_loadu_ps(wr.add(24)), x0, a3);
                }
                _mm256_storeu_ps(or0, a0);
                _mm256_storeu_ps(or0.add(8), a1);
                _mm256_storeu_ps(or0.add(16), a2);
                _mm256_storeu_ps(or0.add(24), a3);
            }
            return;
        }

        scalar_lc::conv1d_pw_lc(in_c, out_c, len, weight_ic_oc, bias, input_lc, out_lc);
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn conv1d_dw_k5_lc(
        channels: usize,
        len: usize,
        padding: usize,
        dilation: usize,
        weight_k_c: &[f32],
        input_lc: &[f32],
        out_lc: &mut [f32],
    ) {
        let in_ptr = input_lc.as_ptr();
        let out_ptr = out_lc.as_mut_ptr();
        let w_ptr = weight_k_c.as_ptr();
        let t_mid_start = padding.min(len);
        let t_mid_end = len
            .saturating_add(padding)
            .saturating_sub(4_usize.saturating_mul(dilation))
            .min(len)
            .max(t_mid_start);

        let dw_border = |t: usize| {
            let out_row = out_ptr.add(t * channels);
            let mut c_off = 0;
            while c_off < channels {
                let mut acc = _mm256_setzero_ps();
                for k in 0..5 {
                    let in_pos = (t + k * dilation) as isize - padding as isize;
                    if in_pos >= 0 && (in_pos as usize) < len {
                        let x = _mm256_loadu_ps(in_ptr.add((in_pos as usize) * channels + c_off));
                        let w = _mm256_loadu_ps(w_ptr.add(k * channels + c_off));
                        acc = _mm256_fmadd_ps(w, x, acc);
                    }
                }
                _mm256_storeu_ps(out_row.add(c_off), acc);
                c_off += 8;
            }
        };

        for t in 0..t_mid_start {
            dw_border(t);
        }
        let d1 = dilation * channels;
        let d2 = 2 * d1;
        let d3 = 3 * d1;
        let d4 = 4 * d1;
        let pad_off = padding * channels;
        for t in t_mid_start..t_mid_end {
            let p0 = in_ptr.add(t * channels - pad_off);
            let out_row = out_ptr.add(t * channels);
            let mut c_off = 0;
            while c_off < channels {
                let w0 = _mm256_loadu_ps(w_ptr.add(c_off));
                let w1 = _mm256_loadu_ps(w_ptr.add(channels + c_off));
                let w2 = _mm256_loadu_ps(w_ptr.add(2 * channels + c_off));
                let w3 = _mm256_loadu_ps(w_ptr.add(3 * channels + c_off));
                let w4 = _mm256_loadu_ps(w_ptr.add(4 * channels + c_off));
                let mut acc = _mm256_mul_ps(w0, _mm256_loadu_ps(p0.add(c_off)));
                acc = _mm256_fmadd_ps(w1, _mm256_loadu_ps(p0.add(d1 + c_off)), acc);
                acc = _mm256_fmadd_ps(w2, _mm256_loadu_ps(p0.add(d2 + c_off)), acc);
                acc = _mm256_fmadd_ps(w3, _mm256_loadu_ps(p0.add(d3 + c_off)), acc);
                acc = _mm256_fmadd_ps(w4, _mm256_loadu_ps(p0.add(d4 + c_off)), acc);
                _mm256_storeu_ps(out_row.add(c_off), acc);
                c_off += 8;
            }
        }
        for t in t_mid_end..len {
            dw_border(t);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn sum_ps_to_pd(v: __m256) -> __m256d {
        _mm256_add_pd(
            _mm256_cvtps_pd(_mm256_castps256_ps128(v)),
            _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v)),
        )
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn var_ps_to_pd(v: __m256, mean_pd: __m256d) -> __m256d {
        let d_lo = _mm256_sub_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(v)), mean_pd);
        let d_hi = _mm256_sub_pd(_mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v)), mean_pd);
        _mm256_fmadd_pd(d_hi, d_hi, _mm256_mul_pd(d_lo, d_lo))
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn layer_norm_lc_silu(
        num_channels: usize,
        eps: f32,
        weight: &[f32],
        bias: &[f32],
        data_lc: &mut [f32],
        len: usize,
    ) {
        if len == 0 || num_channels == 0 {
            return;
        }
        let ptr = data_lc.as_mut_ptr();
        let w_ptr = weight.as_ptr();
        let b_ptr = bias.as_ptr();
        let inv_c64 = 1.0_f64 / (num_channels as f64);
        let eps64 = eps as f64;

        if num_channels == 64 {
            for t in 0..len {
                let row = ptr.add(t * 64);
                let x0 = _mm256_loadu_ps(row);
                let x1 = _mm256_loadu_ps(row.add(8));
                let x2 = _mm256_loadu_ps(row.add(16));
                let x3 = _mm256_loadu_ps(row.add(24));
                let x4 = _mm256_loadu_ps(row.add(32));
                let x5 = _mm256_loadu_ps(row.add(40));
                let x6 = _mm256_loadu_ps(row.add(48));
                let x7 = _mm256_loadu_ps(row.add(56));

                let sp0 = _mm256_add_pd(sum_ps_to_pd(x0), sum_ps_to_pd(x1));
                let sp1 = _mm256_add_pd(sum_ps_to_pd(x2), sum_ps_to_pd(x3));
                let sp2 = _mm256_add_pd(sum_ps_to_pd(x4), sum_ps_to_pd(x5));
                let sp3 = _mm256_add_pd(sum_ps_to_pd(x6), sum_ps_to_pd(x7));
                let mean = hsum_pd(_mm256_add_pd(
                    _mm256_add_pd(sp0, sp1),
                    _mm256_add_pd(sp2, sp3),
                )) * inv_c64;
                let mean_pd = _mm256_set1_pd(mean);

                let vp0 = _mm256_add_pd(var_ps_to_pd(x0, mean_pd), var_ps_to_pd(x1, mean_pd));
                let vp1 = _mm256_add_pd(var_ps_to_pd(x2, mean_pd), var_ps_to_pd(x3, mean_pd));
                let vp2 = _mm256_add_pd(var_ps_to_pd(x4, mean_pd), var_ps_to_pd(x5, mean_pd));
                let vp3 = _mm256_add_pd(var_ps_to_pd(x6, mean_pd), var_ps_to_pd(x7, mean_pd));
                let var = hsum_pd(_mm256_add_pd(
                    _mm256_add_pd(vp0, vp1),
                    _mm256_add_pd(vp2, vp3),
                )) * inv_c64;
                let vm = _mm256_set1_ps(mean as f32);
                let vi = _mm256_set1_ps((1.0_f64 / (var + eps64).sqrt()) as f32);

                let y0 = _mm256_fmadd_ps(
                    _mm256_mul_ps(_mm256_sub_ps(x0, vm), vi),
                    _mm256_loadu_ps(w_ptr),
                    _mm256_loadu_ps(b_ptr),
                );
                let y1 = _mm256_fmadd_ps(
                    _mm256_mul_ps(_mm256_sub_ps(x1, vm), vi),
                    _mm256_loadu_ps(w_ptr.add(8)),
                    _mm256_loadu_ps(b_ptr.add(8)),
                );
                let y2 = _mm256_fmadd_ps(
                    _mm256_mul_ps(_mm256_sub_ps(x2, vm), vi),
                    _mm256_loadu_ps(w_ptr.add(16)),
                    _mm256_loadu_ps(b_ptr.add(16)),
                );
                let y3 = _mm256_fmadd_ps(
                    _mm256_mul_ps(_mm256_sub_ps(x3, vm), vi),
                    _mm256_loadu_ps(w_ptr.add(24)),
                    _mm256_loadu_ps(b_ptr.add(24)),
                );
                let y4 = _mm256_fmadd_ps(
                    _mm256_mul_ps(_mm256_sub_ps(x4, vm), vi),
                    _mm256_loadu_ps(w_ptr.add(32)),
                    _mm256_loadu_ps(b_ptr.add(32)),
                );
                let y5 = _mm256_fmadd_ps(
                    _mm256_mul_ps(_mm256_sub_ps(x5, vm), vi),
                    _mm256_loadu_ps(w_ptr.add(40)),
                    _mm256_loadu_ps(b_ptr.add(40)),
                );
                let y6 = _mm256_fmadd_ps(
                    _mm256_mul_ps(_mm256_sub_ps(x6, vm), vi),
                    _mm256_loadu_ps(w_ptr.add(48)),
                    _mm256_loadu_ps(b_ptr.add(48)),
                );
                let y7 = _mm256_fmadd_ps(
                    _mm256_mul_ps(_mm256_sub_ps(x7, vm), vi),
                    _mm256_loadu_ps(w_ptr.add(56)),
                    _mm256_loadu_ps(b_ptr.add(56)),
                );

                _mm256_storeu_ps(row, silu_ps(y0));
                _mm256_storeu_ps(row.add(8), silu_ps(y1));
                _mm256_storeu_ps(row.add(16), silu_ps(y2));
                _mm256_storeu_ps(row.add(24), silu_ps(y3));
                _mm256_storeu_ps(row.add(32), silu_ps(y4));
                _mm256_storeu_ps(row.add(40), silu_ps(y5));
                _mm256_storeu_ps(row.add(48), silu_ps(y6));
                _mm256_storeu_ps(row.add(56), silu_ps(y7));
            }
            return;
        }

        if num_channels == 32 {
            let w0 = _mm256_loadu_ps(w_ptr);
            let w1 = _mm256_loadu_ps(w_ptr.add(8));
            let w2 = _mm256_loadu_ps(w_ptr.add(16));
            let w3 = _mm256_loadu_ps(w_ptr.add(24));
            let b0 = _mm256_loadu_ps(b_ptr);
            let b1 = _mm256_loadu_ps(b_ptr.add(8));
            let b2 = _mm256_loadu_ps(b_ptr.add(16));
            let b3 = _mm256_loadu_ps(b_ptr.add(24));

            for t in 0..len {
                let row = ptr.add(t * 32);
                let x0 = _mm256_loadu_ps(row);
                let x1 = _mm256_loadu_ps(row.add(8));
                let x2 = _mm256_loadu_ps(row.add(16));
                let x3 = _mm256_loadu_ps(row.add(24));

                let mean = hsum_pd(_mm256_add_pd(
                    _mm256_add_pd(sum_ps_to_pd(x0), sum_ps_to_pd(x1)),
                    _mm256_add_pd(sum_ps_to_pd(x2), sum_ps_to_pd(x3)),
                )) * inv_c64;
                let mean_pd = _mm256_set1_pd(mean);
                let var = hsum_pd(_mm256_add_pd(
                    _mm256_add_pd(var_ps_to_pd(x0, mean_pd), var_ps_to_pd(x1, mean_pd)),
                    _mm256_add_pd(var_ps_to_pd(x2, mean_pd), var_ps_to_pd(x3, mean_pd)),
                )) * inv_c64;
                let vm = _mm256_set1_ps(mean as f32);
                let vi = _mm256_set1_ps((1.0_f64 / (var + eps64).sqrt()) as f32);

                _mm256_storeu_ps(
                    row,
                    silu_ps(_mm256_fmadd_ps(
                        _mm256_mul_ps(_mm256_sub_ps(x0, vm), vi),
                        w0,
                        b0,
                    )),
                );
                _mm256_storeu_ps(
                    row.add(8),
                    silu_ps(_mm256_fmadd_ps(
                        _mm256_mul_ps(_mm256_sub_ps(x1, vm), vi),
                        w1,
                        b1,
                    )),
                );
                _mm256_storeu_ps(
                    row.add(16),
                    silu_ps(_mm256_fmadd_ps(
                        _mm256_mul_ps(_mm256_sub_ps(x2, vm), vi),
                        w2,
                        b2,
                    )),
                );
                _mm256_storeu_ps(
                    row.add(24),
                    silu_ps(_mm256_fmadd_ps(
                        _mm256_mul_ps(_mm256_sub_ps(x3, vm), vi),
                        w3,
                        b3,
                    )),
                );
            }
            return;
        }

        for t in 0..len {
            let row = ptr.add(t * num_channels);
            let mut s = _mm256_setzero_pd();
            let mut c = 0;
            while c < num_channels {
                s = _mm256_add_pd(s, sum_ps_to_pd(_mm256_loadu_ps(row.add(c))));
                c += 8;
            }
            let mean = hsum_pd(s) * inv_c64;
            let mean_pd = _mm256_set1_pd(mean);
            let mut v = _mm256_setzero_pd();
            let mut c = 0;
            while c < num_channels {
                v = _mm256_add_pd(v, var_ps_to_pd(_mm256_loadu_ps(row.add(c)), mean_pd));
                c += 8;
            }
            let vm = _mm256_set1_ps(mean as f32);
            let vi = _mm256_set1_ps((1.0_f64 / (hsum_pd(v) * inv_c64 + eps64).sqrt()) as f32);
            let mut c = 0;
            while c < num_channels {
                let d = _mm256_sub_ps(_mm256_loadu_ps(row.add(c)), vm);
                let y = _mm256_fmadd_ps(
                    _mm256_mul_ps(d, vi),
                    _mm256_loadu_ps(w_ptr.add(c)),
                    _mm256_loadu_ps(b_ptr.add(c)),
                );
                _mm256_storeu_ps(row.add(c), silu_ps(y));
                c += 8;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn layer_norm_lc_add_silu(
        num_channels: usize,
        eps: f32,
        weight: &[f32],
        bias: &[f32],
        data_lc: &mut [f32],
        res_lc: &[f32],
        len: usize,
    ) {
        if len == 0 || num_channels == 0 {
            return;
        }
        let ptr = data_lc.as_mut_ptr();
        let r_ptr = res_lc.as_ptr();
        let w_ptr = weight.as_ptr();
        let b_ptr = bias.as_ptr();
        let inv_c64 = 1.0_f64 / (num_channels as f64);
        let eps64 = eps as f64;

        if num_channels == 64 {
            for t in 0..len {
                let row = ptr.add(t * 64);
                let r_row = r_ptr.add(t * 64);
                let x0 = _mm256_loadu_ps(row);
                let x1 = _mm256_loadu_ps(row.add(8));
                let x2 = _mm256_loadu_ps(row.add(16));
                let x3 = _mm256_loadu_ps(row.add(24));
                let x4 = _mm256_loadu_ps(row.add(32));
                let x5 = _mm256_loadu_ps(row.add(40));
                let x6 = _mm256_loadu_ps(row.add(48));
                let x7 = _mm256_loadu_ps(row.add(56));

                let sp0 = _mm256_add_pd(sum_ps_to_pd(x0), sum_ps_to_pd(x1));
                let sp1 = _mm256_add_pd(sum_ps_to_pd(x2), sum_ps_to_pd(x3));
                let sp2 = _mm256_add_pd(sum_ps_to_pd(x4), sum_ps_to_pd(x5));
                let sp3 = _mm256_add_pd(sum_ps_to_pd(x6), sum_ps_to_pd(x7));
                let mean = hsum_pd(_mm256_add_pd(
                    _mm256_add_pd(sp0, sp1),
                    _mm256_add_pd(sp2, sp3),
                )) * inv_c64;
                let mean_pd = _mm256_set1_pd(mean);

                let vp0 = _mm256_add_pd(var_ps_to_pd(x0, mean_pd), var_ps_to_pd(x1, mean_pd));
                let vp1 = _mm256_add_pd(var_ps_to_pd(x2, mean_pd), var_ps_to_pd(x3, mean_pd));
                let vp2 = _mm256_add_pd(var_ps_to_pd(x4, mean_pd), var_ps_to_pd(x5, mean_pd));
                let vp3 = _mm256_add_pd(var_ps_to_pd(x6, mean_pd), var_ps_to_pd(x7, mean_pd));
                let var = hsum_pd(_mm256_add_pd(
                    _mm256_add_pd(vp0, vp1),
                    _mm256_add_pd(vp2, vp3),
                )) * inv_c64;
                let vm = _mm256_set1_ps(mean as f32);
                let vi = _mm256_set1_ps((1.0_f64 / (var + eps64).sqrt()) as f32);

                let y0 = _mm256_add_ps(
                    _mm256_fmadd_ps(
                        _mm256_mul_ps(_mm256_sub_ps(x0, vm), vi),
                        _mm256_loadu_ps(w_ptr),
                        _mm256_loadu_ps(b_ptr),
                    ),
                    _mm256_loadu_ps(r_row),
                );
                let y1 = _mm256_add_ps(
                    _mm256_fmadd_ps(
                        _mm256_mul_ps(_mm256_sub_ps(x1, vm), vi),
                        _mm256_loadu_ps(w_ptr.add(8)),
                        _mm256_loadu_ps(b_ptr.add(8)),
                    ),
                    _mm256_loadu_ps(r_row.add(8)),
                );
                let y2 = _mm256_add_ps(
                    _mm256_fmadd_ps(
                        _mm256_mul_ps(_mm256_sub_ps(x2, vm), vi),
                        _mm256_loadu_ps(w_ptr.add(16)),
                        _mm256_loadu_ps(b_ptr.add(16)),
                    ),
                    _mm256_loadu_ps(r_row.add(16)),
                );
                let y3 = _mm256_add_ps(
                    _mm256_fmadd_ps(
                        _mm256_mul_ps(_mm256_sub_ps(x3, vm), vi),
                        _mm256_loadu_ps(w_ptr.add(24)),
                        _mm256_loadu_ps(b_ptr.add(24)),
                    ),
                    _mm256_loadu_ps(r_row.add(24)),
                );
                let y4 = _mm256_add_ps(
                    _mm256_fmadd_ps(
                        _mm256_mul_ps(_mm256_sub_ps(x4, vm), vi),
                        _mm256_loadu_ps(w_ptr.add(32)),
                        _mm256_loadu_ps(b_ptr.add(32)),
                    ),
                    _mm256_loadu_ps(r_row.add(32)),
                );
                let y5 = _mm256_add_ps(
                    _mm256_fmadd_ps(
                        _mm256_mul_ps(_mm256_sub_ps(x5, vm), vi),
                        _mm256_loadu_ps(w_ptr.add(40)),
                        _mm256_loadu_ps(b_ptr.add(40)),
                    ),
                    _mm256_loadu_ps(r_row.add(40)),
                );
                let y6 = _mm256_add_ps(
                    _mm256_fmadd_ps(
                        _mm256_mul_ps(_mm256_sub_ps(x6, vm), vi),
                        _mm256_loadu_ps(w_ptr.add(48)),
                        _mm256_loadu_ps(b_ptr.add(48)),
                    ),
                    _mm256_loadu_ps(r_row.add(48)),
                );
                let y7 = _mm256_add_ps(
                    _mm256_fmadd_ps(
                        _mm256_mul_ps(_mm256_sub_ps(x7, vm), vi),
                        _mm256_loadu_ps(w_ptr.add(56)),
                        _mm256_loadu_ps(b_ptr.add(56)),
                    ),
                    _mm256_loadu_ps(r_row.add(56)),
                );

                _mm256_storeu_ps(row, silu_ps(y0));
                _mm256_storeu_ps(row.add(8), silu_ps(y1));
                _mm256_storeu_ps(row.add(16), silu_ps(y2));
                _mm256_storeu_ps(row.add(24), silu_ps(y3));
                _mm256_storeu_ps(row.add(32), silu_ps(y4));
                _mm256_storeu_ps(row.add(40), silu_ps(y5));
                _mm256_storeu_ps(row.add(48), silu_ps(y6));
                _mm256_storeu_ps(row.add(56), silu_ps(y7));
            }
            return;
        }

        if num_channels == 32 {
            let w0 = _mm256_loadu_ps(w_ptr);
            let w1 = _mm256_loadu_ps(w_ptr.add(8));
            let w2 = _mm256_loadu_ps(w_ptr.add(16));
            let w3 = _mm256_loadu_ps(w_ptr.add(24));
            let b0 = _mm256_loadu_ps(b_ptr);
            let b1 = _mm256_loadu_ps(b_ptr.add(8));
            let b2 = _mm256_loadu_ps(b_ptr.add(16));
            let b3 = _mm256_loadu_ps(b_ptr.add(24));

            for t in 0..len {
                let row = ptr.add(t * 32);
                let r_row = r_ptr.add(t * 32);
                let x0 = _mm256_loadu_ps(row);
                let x1 = _mm256_loadu_ps(row.add(8));
                let x2 = _mm256_loadu_ps(row.add(16));
                let x3 = _mm256_loadu_ps(row.add(24));

                let mean = hsum_pd(_mm256_add_pd(
                    _mm256_add_pd(sum_ps_to_pd(x0), sum_ps_to_pd(x1)),
                    _mm256_add_pd(sum_ps_to_pd(x2), sum_ps_to_pd(x3)),
                )) * inv_c64;
                let mean_pd = _mm256_set1_pd(mean);
                let var = hsum_pd(_mm256_add_pd(
                    _mm256_add_pd(var_ps_to_pd(x0, mean_pd), var_ps_to_pd(x1, mean_pd)),
                    _mm256_add_pd(var_ps_to_pd(x2, mean_pd), var_ps_to_pd(x3, mean_pd)),
                )) * inv_c64;
                let vm = _mm256_set1_ps(mean as f32);
                let vi = _mm256_set1_ps((1.0_f64 / (var + eps64).sqrt()) as f32);

                let y0 = _mm256_add_ps(
                    _mm256_fmadd_ps(_mm256_mul_ps(_mm256_sub_ps(x0, vm), vi), w0, b0),
                    _mm256_loadu_ps(r_row),
                );
                let y1 = _mm256_add_ps(
                    _mm256_fmadd_ps(_mm256_mul_ps(_mm256_sub_ps(x1, vm), vi), w1, b1),
                    _mm256_loadu_ps(r_row.add(8)),
                );
                let y2 = _mm256_add_ps(
                    _mm256_fmadd_ps(_mm256_mul_ps(_mm256_sub_ps(x2, vm), vi), w2, b2),
                    _mm256_loadu_ps(r_row.add(16)),
                );
                let y3 = _mm256_add_ps(
                    _mm256_fmadd_ps(_mm256_mul_ps(_mm256_sub_ps(x3, vm), vi), w3, b3),
                    _mm256_loadu_ps(r_row.add(24)),
                );

                _mm256_storeu_ps(row, silu_ps(y0));
                _mm256_storeu_ps(row.add(8), silu_ps(y1));
                _mm256_storeu_ps(row.add(16), silu_ps(y2));
                _mm256_storeu_ps(row.add(24), silu_ps(y3));
            }
            return;
        }

        for t in 0..len {
            let row = ptr.add(t * num_channels);
            let r_row = r_ptr.add(t * num_channels);
            let mut s = _mm256_setzero_pd();
            let mut c = 0;
            while c < num_channels {
                s = _mm256_add_pd(s, sum_ps_to_pd(_mm256_loadu_ps(row.add(c))));
                c += 8;
            }
            let mean = hsum_pd(s) * inv_c64;
            let mean_pd = _mm256_set1_pd(mean);
            let mut v = _mm256_setzero_pd();
            let mut c = 0;
            while c < num_channels {
                v = _mm256_add_pd(v, var_ps_to_pd(_mm256_loadu_ps(row.add(c)), mean_pd));
                c += 8;
            }
            let vm = _mm256_set1_ps(mean as f32);
            let vi = _mm256_set1_ps((1.0_f64 / (hsum_pd(v) * inv_c64 + eps64).sqrt()) as f32);
            let mut c = 0;
            while c < num_channels {
                let d = _mm256_sub_ps(_mm256_loadu_ps(row.add(c)), vm);
                let y = _mm256_add_ps(
                    _mm256_fmadd_ps(
                        _mm256_mul_ps(d, vi),
                        _mm256_loadu_ps(w_ptr.add(c)),
                        _mm256_loadu_ps(b_ptr.add(c)),
                    ),
                    _mm256_loadu_ps(r_row.add(c)),
                );
                _mm256_storeu_ps(row.add(c), silu_ps(y));
                c += 8;
            }
        }
    }

    #[allow(dead_code)]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn group_stats_lc(
        num_groups: usize,
        num_channels: usize,
        eps: f32,
        data_lc: &[f32],
        len: usize,
        means_out: &mut [f32; 8],
        inv_stds_out: &mut [f32; 8],
    ) {
        let ptr = data_lc.as_ptr();
        let elems = (8 * len) as f64;
        let mut sums_lo = [_mm256_setzero_pd(); 8];
        let mut sums_hi = [_mm256_setzero_pd(); 8];
        for t in 0..len {
            let row = ptr.add(t * num_channels);
            for g in 0..num_groups {
                let v = _mm256_loadu_ps(row.add(g * 8));
                sums_lo[g] = _mm256_add_pd(sums_lo[g], _mm256_cvtps_pd(_mm256_castps256_ps128(v)));
                sums_hi[g] =
                    _mm256_add_pd(sums_hi[g], _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v)));
            }
        }
        let mut means_f64 = [0.0_f64; 8];
        for g in 0..num_groups {
            means_f64[g] = hsum_pd(_mm256_add_pd(sums_lo[g], sums_hi[g])) / elems;
            means_out[g] = means_f64[g] as f32;
        }

        let mut vars_lo = [_mm256_setzero_pd(); 8];
        let mut vars_hi = [_mm256_setzero_pd(); 8];
        for t in 0..len {
            let row = ptr.add(t * num_channels);
            for g in 0..num_groups {
                let vm = _mm256_set1_pd(means_f64[g]);
                let v = _mm256_loadu_ps(row.add(g * 8));
                let d_lo = _mm256_sub_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(v)), vm);
                let d_hi = _mm256_sub_pd(_mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v)), vm);
                vars_lo[g] = _mm256_fmadd_pd(d_lo, d_lo, vars_lo[g]);
                vars_hi[g] = _mm256_fmadd_pd(d_hi, d_hi, vars_hi[g]);
            }
        }
        for g in 0..num_groups {
            let var = hsum_pd(_mm256_add_pd(vars_lo[g], vars_hi[g])) / elems;
            inv_stds_out[g] = (1.0 / (var + eps as f64).sqrt()) as f32;
        }
    }

    #[allow(dead_code)]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn group_norm_lc_silu(
        num_groups: usize,
        num_channels: usize,
        eps: f32,
        weight: &[f32],
        bias: &[f32],
        data_lc: &mut [f32],
        len: usize,
    ) {
        if len == 0 {
            return;
        }
        let mut means = [0.0_f32; 8];
        let mut inv_stds = [0.0_f32; 8];
        group_stats_lc(
            num_groups,
            num_channels,
            eps,
            data_lc,
            len,
            &mut means,
            &mut inv_stds,
        );
        let ptr = data_lc.as_mut_ptr();
        for t in 0..len {
            let row = ptr.add(t * num_channels);
            for g in 0..num_groups {
                let off = g * 8;
                let x = _mm256_loadu_ps(row.add(off));
                let vm = _mm256_set1_ps(means[g]);
                let vs = _mm256_mul_ps(
                    _mm256_loadu_ps(weight.as_ptr().add(off)),
                    _mm256_set1_ps(inv_stds[g]),
                );
                let vb = _mm256_loadu_ps(bias.as_ptr().add(off));
                let y = _mm256_fmadd_ps(_mm256_sub_ps(x, vm), vs, vb);
                _mm256_storeu_ps(row.add(off), silu_ps(y));
            }
        }
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn group_norm_lc_add_silu(
        num_groups: usize,
        num_channels: usize,
        eps: f32,
        weight: &[f32],
        bias: &[f32],
        data_lc: &mut [f32],
        res_lc: &[f32],
        len: usize,
    ) {
        if len == 0 {
            return;
        }
        let mut means = [0.0_f32; 8];
        let mut inv_stds = [0.0_f32; 8];
        group_stats_lc(
            num_groups,
            num_channels,
            eps,
            data_lc,
            len,
            &mut means,
            &mut inv_stds,
        );
        let ptr = data_lc.as_mut_ptr();
        let r_ptr = res_lc.as_ptr();
        for t in 0..len {
            let row = ptr.add(t * num_channels);
            let r_row = r_ptr.add(t * num_channels);
            for g in 0..num_groups {
                let off = g * 8;
                let x = _mm256_loadu_ps(row.add(off));
                let r = _mm256_loadu_ps(r_row.add(off));
                let vm = _mm256_set1_ps(means[g]);
                let vs = _mm256_mul_ps(
                    _mm256_loadu_ps(weight.as_ptr().add(off)),
                    _mm256_set1_ps(inv_stds[g]),
                );
                let vb = _mm256_loadu_ps(bias.as_ptr().add(off));
                let y = _mm256_add_ps(_mm256_fmadd_ps(_mm256_sub_ps(x, vm), vs, vb), r);
                _mm256_storeu_ps(row.add(off), silu_ps(y));
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn heads_64_to_8_lc(
        len: usize,
        weight_ic_oc8: &[f32],
        bias8: &[f32; 8],
        input_lc: &[f32],
        tss: &mut [f32],
        tes: &mut [f32],
        ttz: &mut [f32],
        split: &mut [f32],
        state_logits: &mut [f32],
    ) {
        assert!(weight_ic_oc8.len() >= 64 * 8);
        assert!(input_lc.len() >= len * 64);
        assert!(tss.len() >= len && tes.len() >= len && ttz.len() >= len && split.len() >= len);
        assert!(state_logits.len() >= 4 * len);
        let vb = _mm256_loadu_ps(bias8.as_ptr());
        let w_ptr = weight_ic_oc8.as_ptr();
        let in_ptr = input_lc.as_ptr();
        let mut tmp = [0.0_f32; 8];
        for t in 0..len {
            let in_row = in_ptr.add(t * 64);
            let mut acc0 = vb;
            let mut acc1 = _mm256_setzero_ps();
            let mut ic = 0;
            while ic < 64 {
                let x0 = _mm256_set1_ps(*in_row.add(ic));
                let x1 = _mm256_set1_ps(*in_row.add(ic + 1));
                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w_ptr.add(ic * 8)), x0, acc0);
                acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(w_ptr.add((ic + 1) * 8)), x1, acc1);
                ic += 2;
            }
            _mm256_storeu_ps(tmp.as_mut_ptr(), _mm256_add_ps(acc0, acc1));
            *tss.get_unchecked_mut(t) = tmp[0];
            *tes.get_unchecked_mut(t) = tmp[1];
            *ttz.get_unchecked_mut(t) = tmp[2];
            *split.get_unchecked_mut(t) = tmp[3];
            *state_logits.get_unchecked_mut(t) = tmp[4];
            *state_logits.get_unchecked_mut(len + t) = tmp[5];
            *state_logits.get_unchecked_mut(2 * len + t) = tmp[6];
            *state_logits.get_unchecked_mut(3 * len + t) = tmp[7];
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn heads_32_to_3_lc(
        len: usize,
        weight_ic_oc4: &[f32],
        bias4: &[f32; 4],
        input_lc: &[f32],
        tss: &mut [f32],
        tes: &mut [f32],
        split: &mut [f32],
    ) {
        assert!(weight_ic_oc4.len() >= 32 * 4);
        assert!(input_lc.len() >= len * 32);
        assert!(tss.len() >= len && tes.len() >= len && split.len() >= len);
        let vb = _mm_loadu_ps(bias4.as_ptr());
        let w_ptr = weight_ic_oc4.as_ptr();
        let in_ptr = input_lc.as_ptr();
        let mut tmp = [0.0_f32; 4];
        for t in 0..len {
            let in_row = in_ptr.add(t * 32);
            let mut acc0 = vb;
            let mut acc1 = _mm_setzero_ps();
            let mut ic = 0;
            while ic < 32 {
                let x0 = _mm_set1_ps(*in_row.add(ic));
                let x1 = _mm_set1_ps(*in_row.add(ic + 1));
                acc0 = _mm_fmadd_ps(_mm_loadu_ps(w_ptr.add(ic * 4)), x0, acc0);
                acc1 = _mm_fmadd_ps(_mm_loadu_ps(w_ptr.add((ic + 1) * 4)), x1, acc1);
                ic += 2;
            }
            _mm_storeu_ps(tmp.as_mut_ptr(), _mm_add_ps(acc0, acc1));
            *tss.get_unchecked_mut(t) = tmp[0];
            *tes.get_unchecked_mut(t) = tmp[1];
            *split.get_unchecked_mut(t) = tmp[2];
        }
    }

    #[allow(dead_code)]
    #[inline]
    fn _unused_scalar_silu_ref(x: f32) -> f32 {
        scalar::silu(x)
    }
}

// ===========================================================================
// AVX-512F + FMA [L, C] kernels (16 floats / ZMM, 32 ZMM registers)
// ===========================================================================

#[cfg(target_arch = "x86_64")]
mod avx512 {
    use crate::nn::simd::scalar;
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn fast_exp_ps_512(x: __m512) -> __m512 {
        let clamp_hi = _mm512_set1_ps(88.0);
        let clamp_lo = _mm512_set1_ps(-88.0);
        let xc = _mm512_max_ps(_mm512_min_ps(x, clamp_hi), clamp_lo);

        let log2e = _mm512_set1_ps(std::f32::consts::LOG2_E);
        #[allow(clippy::excessive_precision)]
        let ln2_hi = _mm512_set1_ps(0.693145751953125_f32);
        #[allow(clippy::excessive_precision)]
        let ln2_lo = _mm512_set1_ps(1.4286068203094172e-6_f32);

        let k = _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
            _mm512_mul_ps(xc, log2e),
        );
        let r = _mm512_fnmadd_ps(k, ln2_lo, _mm512_fnmadd_ps(k, ln2_hi, xc));

        let c6 = _mm512_set1_ps(1.0 / 720.0);
        let c5 = _mm512_set1_ps(1.0 / 120.0);
        let c4 = _mm512_set1_ps(1.0 / 24.0);
        let c3 = _mm512_set1_ps(1.0 / 6.0);
        let c2 = _mm512_set1_ps(0.5);
        let one = _mm512_set1_ps(1.0);

        let mut p = _mm512_fmadd_ps(c6, r, c5);
        p = _mm512_fmadd_ps(p, r, c4);
        p = _mm512_fmadd_ps(p, r, c3);
        p = _mm512_fmadd_ps(p, r, c2);
        p = _mm512_fmadd_ps(p, r, one);
        p = _mm512_fmadd_ps(p, r, one);

        let ki = _mm512_cvtps_epi32(k);
        let bias = _mm512_set1_epi32(127);
        let pow2k = _mm512_castsi512_ps(_mm512_slli_epi32::<23>(_mm512_add_epi32(ki, bias)));
        _mm512_mul_ps(p, pow2k)
    }

    #[inline]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn rcp_nr_ps_512(d: __m512) -> __m512 {
        let two = _mm512_set1_ps(2.0);
        let r = _mm512_rcp14_ps(d);
        _mm512_mul_ps(r, _mm512_fnmadd_ps(d, r, two))
    }

    #[inline]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn silu_ps_512(x: __m512) -> __m512 {
        let neg_x = _mm512_sub_ps(_mm512_setzero_ps(), x);
        let e = fast_exp_ps_512(neg_x);
        let denom = _mm512_add_ps(_mm512_set1_ps(1.0), e);
        _mm512_mul_ps(x, rcp_nr_ps_512(denom))
    }

    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn silu_inplace(xs: &mut [f32]) {
        let n = xs.len();
        let ptr = xs.as_mut_ptr();
        let mut i = 0;
        while i + 16 <= n {
            let v = _mm512_loadu_ps(ptr.add(i));
            _mm512_storeu_ps(ptr.add(i), silu_ps_512(v));
            i += 16;
        }
        while i < n {
            *ptr.add(i) = scalar::silu(*ptr.add(i));
            i += 1;
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn add_inplace(dst: &mut [f32], src: &[f32]) {
        let n = dst.len();
        let pd = dst.as_mut_ptr();
        let ps = src.as_ptr();
        let mut i = 0;
        while i + 64 <= n {
            let d0 = _mm512_loadu_ps(pd.add(i));
            let d1 = _mm512_loadu_ps(pd.add(i + 16));
            let d2 = _mm512_loadu_ps(pd.add(i + 32));
            let d3 = _mm512_loadu_ps(pd.add(i + 48));
            _mm512_storeu_ps(pd.add(i), _mm512_add_ps(d0, _mm512_loadu_ps(ps.add(i))));
            _mm512_storeu_ps(
                pd.add(i + 16),
                _mm512_add_ps(d1, _mm512_loadu_ps(ps.add(i + 16))),
            );
            _mm512_storeu_ps(
                pd.add(i + 32),
                _mm512_add_ps(d2, _mm512_loadu_ps(ps.add(i + 32))),
            );
            _mm512_storeu_ps(
                pd.add(i + 48),
                _mm512_add_ps(d3, _mm512_loadu_ps(ps.add(i + 48))),
            );
            i += 64;
        }
        while i + 16 <= n {
            let d0 = _mm512_loadu_ps(pd.add(i));
            _mm512_storeu_ps(pd.add(i), _mm512_add_ps(d0, _mm512_loadu_ps(ps.add(i))));
            i += 16;
        }
        while i < n {
            *pd.add(i) += *ps.add(i);
            i += 1;
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn conv1d_stem_lc(
        in_c: usize,
        out_c: usize,
        kernel_size: usize,
        padding: usize,
        len: usize,
        weight_k_ic_oc: &[f32],
        input_lc: &[f32],
        out_lc: &mut [f32],
    ) {
        let in_ptr = input_lc.as_ptr();
        let out_ptr = out_lc.as_mut_ptr();
        let w_ptr = weight_k_ic_oc.as_ptr();
        let t_mid_start = padding.min(len);
        let t_mid_end = len
            .saturating_add(padding)
            .saturating_sub(kernel_size.saturating_sub(1))
            .min(len)
            .max(t_mid_start);

        if out_c == 64 {
            let border = |t: usize| {
                let mut a0 = _mm512_setzero_ps();
                let mut a1 = _mm512_setzero_ps();
                let mut a2 = _mm512_setzero_ps();
                let mut a3 = _mm512_setzero_ps();
                for k in 0..kernel_size {
                    let in_pos = (t + k) as isize - padding as isize;
                    if in_pos < 0 || (in_pos as usize) >= len {
                        continue;
                    }
                    let ir = in_ptr.add((in_pos as usize) * in_c);
                    let wk = w_ptr.add(k * in_c * 64);
                    for ic in 0..in_c {
                        let x = _mm512_set1_ps(*ir.add(ic));
                        let wr = wk.add(ic * 64);
                        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(wr), x, a0);
                        a1 = _mm512_fmadd_ps(_mm512_loadu_ps(wr.add(16)), x, a1);
                        a2 = _mm512_fmadd_ps(_mm512_loadu_ps(wr.add(32)), x, a2);
                        a3 = _mm512_fmadd_ps(_mm512_loadu_ps(wr.add(48)), x, a3);
                    }
                }
                let or = out_ptr.add(t * 64);
                _mm512_storeu_ps(or, a0);
                _mm512_storeu_ps(or.add(16), a1);
                _mm512_storeu_ps(or.add(32), a2);
                _mm512_storeu_ps(or.add(48), a3);
            };
            for t in 0..t_mid_start {
                border(t);
            }
            // Interior: 6 time steps x 64 outputs (24 ZMM accumulators + 4 weight ZMMs = 28 <= 32)
            let mut t = t_mid_start;
            while t + 6 <= t_mid_end {
                let mut a00 = _mm512_setzero_ps();
                let mut a01 = _mm512_setzero_ps();
                let mut a02 = _mm512_setzero_ps();
                let mut a03 = _mm512_setzero_ps();
                let mut a10 = _mm512_setzero_ps();
                let mut a11 = _mm512_setzero_ps();
                let mut a12 = _mm512_setzero_ps();
                let mut a13 = _mm512_setzero_ps();
                let mut a20 = _mm512_setzero_ps();
                let mut a21 = _mm512_setzero_ps();
                let mut a22 = _mm512_setzero_ps();
                let mut a23 = _mm512_setzero_ps();
                let mut a30 = _mm512_setzero_ps();
                let mut a31 = _mm512_setzero_ps();
                let mut a32 = _mm512_setzero_ps();
                let mut a33 = _mm512_setzero_ps();
                let mut a40 = _mm512_setzero_ps();
                let mut a41 = _mm512_setzero_ps();
                let mut a42 = _mm512_setzero_ps();
                let mut a43 = _mm512_setzero_ps();
                let mut a50 = _mm512_setzero_ps();
                let mut a51 = _mm512_setzero_ps();
                let mut a52 = _mm512_setzero_ps();
                let mut a53 = _mm512_setzero_ps();

                for k in 0..kernel_size {
                    let base = t + k - padding;
                    let ir0 = in_ptr.add(base * in_c);
                    let ir1 = in_ptr.add((base + 1) * in_c);
                    let ir2 = in_ptr.add((base + 2) * in_c);
                    let ir3 = in_ptr.add((base + 3) * in_c);
                    let ir4 = in_ptr.add((base + 4) * in_c);
                    let ir5 = in_ptr.add((base + 5) * in_c);
                    let wk = w_ptr.add(k * in_c * 64);
                    for ic in 0..in_c {
                        let wr = wk.add(ic * 64);
                        let w0 = _mm512_loadu_ps(wr);
                        let w1 = _mm512_loadu_ps(wr.add(16));
                        let w2 = _mm512_loadu_ps(wr.add(32));
                        let w3 = _mm512_loadu_ps(wr.add(48));

                        let x0 = _mm512_set1_ps(*ir0.add(ic));
                        let x1 = _mm512_set1_ps(*ir1.add(ic));
                        let x2 = _mm512_set1_ps(*ir2.add(ic));
                        let x3 = _mm512_set1_ps(*ir3.add(ic));
                        let x4 = _mm512_set1_ps(*ir4.add(ic));
                        let x5 = _mm512_set1_ps(*ir5.add(ic));

                        a00 = _mm512_fmadd_ps(w0, x0, a00);
                        a01 = _mm512_fmadd_ps(w1, x0, a01);
                        a02 = _mm512_fmadd_ps(w2, x0, a02);
                        a03 = _mm512_fmadd_ps(w3, x0, a03);

                        a10 = _mm512_fmadd_ps(w0, x1, a10);
                        a11 = _mm512_fmadd_ps(w1, x1, a11);
                        a12 = _mm512_fmadd_ps(w2, x1, a12);
                        a13 = _mm512_fmadd_ps(w3, x1, a13);

                        a20 = _mm512_fmadd_ps(w0, x2, a20);
                        a21 = _mm512_fmadd_ps(w1, x2, a21);
                        a22 = _mm512_fmadd_ps(w2, x2, a22);
                        a23 = _mm512_fmadd_ps(w3, x2, a23);

                        a30 = _mm512_fmadd_ps(w0, x3, a30);
                        a31 = _mm512_fmadd_ps(w1, x3, a31);
                        a32 = _mm512_fmadd_ps(w2, x3, a32);
                        a33 = _mm512_fmadd_ps(w3, x3, a33);

                        a40 = _mm512_fmadd_ps(w0, x4, a40);
                        a41 = _mm512_fmadd_ps(w1, x4, a41);
                        a42 = _mm512_fmadd_ps(w2, x4, a42);
                        a43 = _mm512_fmadd_ps(w3, x4, a43);

                        a50 = _mm512_fmadd_ps(w0, x5, a50);
                        a51 = _mm512_fmadd_ps(w1, x5, a51);
                        a52 = _mm512_fmadd_ps(w2, x5, a52);
                        a53 = _mm512_fmadd_ps(w3, x5, a53);
                    }
                }
                let or0 = out_ptr.add(t * 64);
                _mm512_storeu_ps(or0, a00);
                _mm512_storeu_ps(or0.add(16), a01);
                _mm512_storeu_ps(or0.add(32), a02);
                _mm512_storeu_ps(or0.add(48), a03);
                _mm512_storeu_ps(or0.add(64), a10);
                _mm512_storeu_ps(or0.add(80), a11);
                _mm512_storeu_ps(or0.add(96), a12);
                _mm512_storeu_ps(or0.add(112), a13);
                _mm512_storeu_ps(or0.add(128), a20);
                _mm512_storeu_ps(or0.add(144), a21);
                _mm512_storeu_ps(or0.add(160), a22);
                _mm512_storeu_ps(or0.add(176), a23);
                _mm512_storeu_ps(or0.add(192), a30);
                _mm512_storeu_ps(or0.add(208), a31);
                _mm512_storeu_ps(or0.add(224), a32);
                _mm512_storeu_ps(or0.add(240), a33);
                _mm512_storeu_ps(or0.add(256), a40);
                _mm512_storeu_ps(or0.add(272), a41);
                _mm512_storeu_ps(or0.add(288), a42);
                _mm512_storeu_ps(or0.add(304), a43);
                _mm512_storeu_ps(or0.add(320), a50);
                _mm512_storeu_ps(or0.add(336), a51);
                _mm512_storeu_ps(or0.add(352), a52);
                _mm512_storeu_ps(or0.add(368), a53);
                t += 6;
            }
            // Tail: 4 time steps x 64 outputs
            while t + 4 <= t_mid_end {
                let mut a00 = _mm512_setzero_ps();
                let mut a01 = _mm512_setzero_ps();
                let mut a02 = _mm512_setzero_ps();
                let mut a03 = _mm512_setzero_ps();
                let mut a10 = _mm512_setzero_ps();
                let mut a11 = _mm512_setzero_ps();
                let mut a12 = _mm512_setzero_ps();
                let mut a13 = _mm512_setzero_ps();
                let mut a20 = _mm512_setzero_ps();
                let mut a21 = _mm512_setzero_ps();
                let mut a22 = _mm512_setzero_ps();
                let mut a23 = _mm512_setzero_ps();
                let mut a30 = _mm512_setzero_ps();
                let mut a31 = _mm512_setzero_ps();
                let mut a32 = _mm512_setzero_ps();
                let mut a33 = _mm512_setzero_ps();

                for k in 0..kernel_size {
                    let base = t + k - padding;
                    let ir0 = in_ptr.add(base * in_c);
                    let ir1 = in_ptr.add((base + 1) * in_c);
                    let ir2 = in_ptr.add((base + 2) * in_c);
                    let ir3 = in_ptr.add((base + 3) * in_c);
                    let wk = w_ptr.add(k * in_c * 64);
                    for ic in 0..in_c {
                        let wr = wk.add(ic * 64);
                        let w0 = _mm512_loadu_ps(wr);
                        let w1 = _mm512_loadu_ps(wr.add(16));
                        let w2 = _mm512_loadu_ps(wr.add(32));
                        let w3 = _mm512_loadu_ps(wr.add(48));

                        let x0 = _mm512_set1_ps(*ir0.add(ic));
                        let x1 = _mm512_set1_ps(*ir1.add(ic));
                        let x2 = _mm512_set1_ps(*ir2.add(ic));
                        let x3 = _mm512_set1_ps(*ir3.add(ic));

                        a00 = _mm512_fmadd_ps(w0, x0, a00);
                        a01 = _mm512_fmadd_ps(w1, x0, a01);
                        a02 = _mm512_fmadd_ps(w2, x0, a02);
                        a03 = _mm512_fmadd_ps(w3, x0, a03);

                        a10 = _mm512_fmadd_ps(w0, x1, a10);
                        a11 = _mm512_fmadd_ps(w1, x1, a11);
                        a12 = _mm512_fmadd_ps(w2, x1, a12);
                        a13 = _mm512_fmadd_ps(w3, x1, a13);

                        a20 = _mm512_fmadd_ps(w0, x2, a20);
                        a21 = _mm512_fmadd_ps(w1, x2, a21);
                        a22 = _mm512_fmadd_ps(w2, x2, a22);
                        a23 = _mm512_fmadd_ps(w3, x2, a23);

                        a30 = _mm512_fmadd_ps(w0, x3, a30);
                        a31 = _mm512_fmadd_ps(w1, x3, a31);
                        a32 = _mm512_fmadd_ps(w2, x3, a32);
                        a33 = _mm512_fmadd_ps(w3, x3, a33);
                    }
                }
                let or0 = out_ptr.add(t * 64);
                _mm512_storeu_ps(or0, a00);
                _mm512_storeu_ps(or0.add(16), a01);
                _mm512_storeu_ps(or0.add(32), a02);
                _mm512_storeu_ps(or0.add(48), a03);
                _mm512_storeu_ps(or0.add(64), a10);
                _mm512_storeu_ps(or0.add(80), a11);
                _mm512_storeu_ps(or0.add(96), a12);
                _mm512_storeu_ps(or0.add(112), a13);
                _mm512_storeu_ps(or0.add(128), a20);
                _mm512_storeu_ps(or0.add(144), a21);
                _mm512_storeu_ps(or0.add(160), a22);
                _mm512_storeu_ps(or0.add(176), a23);
                _mm512_storeu_ps(or0.add(192), a30);
                _mm512_storeu_ps(or0.add(208), a31);
                _mm512_storeu_ps(or0.add(224), a32);
                _mm512_storeu_ps(or0.add(240), a33);
                t += 4;
            }
            while t < t_mid_end {
                border(t);
                t += 1;
            }
            for t in t_mid_end..len {
                border(t);
            }
            return;
        }

        // out_c == 32 (or general multiples of 16)
        if out_c == 32 {
            let border32 = |t: usize| {
                let mut a0 = _mm512_setzero_ps();
                let mut a1 = _mm512_setzero_ps();
                for k in 0..kernel_size {
                    let in_pos = (t + k) as isize - padding as isize;
                    if in_pos < 0 || (in_pos as usize) >= len {
                        continue;
                    }
                    let ir = in_ptr.add((in_pos as usize) * in_c);
                    let wk = w_ptr.add(k * in_c * 32);
                    for ic in 0..in_c {
                        let x = _mm512_set1_ps(*ir.add(ic));
                        let wr = wk.add(ic * 32);
                        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(wr), x, a0);
                        a1 = _mm512_fmadd_ps(_mm512_loadu_ps(wr.add(16)), x, a1);
                    }
                }
                let or = out_ptr.add(t * 32);
                _mm512_storeu_ps(or, a0);
                _mm512_storeu_ps(or.add(16), a1);
            };
            for t in 0..t_mid_start {
                border32(t);
            }
            let mut t = t_mid_start;
            // Interior: 8 time steps x 32 outputs (16 ZMM accumulators + 2 weight ZMMs)
            while t + 8 <= t_mid_end {
                let mut a00 = _mm512_setzero_ps();
                let mut a01 = _mm512_setzero_ps();
                let mut a10 = _mm512_setzero_ps();
                let mut a11 = _mm512_setzero_ps();
                let mut a20 = _mm512_setzero_ps();
                let mut a21 = _mm512_setzero_ps();
                let mut a30 = _mm512_setzero_ps();
                let mut a31 = _mm512_setzero_ps();
                let mut a40 = _mm512_setzero_ps();
                let mut a41 = _mm512_setzero_ps();
                let mut a50 = _mm512_setzero_ps();
                let mut a51 = _mm512_setzero_ps();
                let mut a60 = _mm512_setzero_ps();
                let mut a61 = _mm512_setzero_ps();
                let mut a70 = _mm512_setzero_ps();
                let mut a71 = _mm512_setzero_ps();

                for k in 0..kernel_size {
                    let base = t + k - padding;
                    let ir = in_ptr.add(base * in_c);
                    let wk = w_ptr.add(k * in_c * 32);
                    for ic in 0..in_c {
                        let wr = wk.add(ic * 32);
                        let w0 = _mm512_loadu_ps(wr);
                        let w1 = _mm512_loadu_ps(wr.add(16));

                        let x0 = _mm512_set1_ps(*ir.add(ic));
                        let x1 = _mm512_set1_ps(*ir.add(in_c + ic));
                        let x2 = _mm512_set1_ps(*ir.add(2 * in_c + ic));
                        let x3 = _mm512_set1_ps(*ir.add(3 * in_c + ic));
                        let x4 = _mm512_set1_ps(*ir.add(4 * in_c + ic));
                        let x5 = _mm512_set1_ps(*ir.add(5 * in_c + ic));
                        let x6 = _mm512_set1_ps(*ir.add(6 * in_c + ic));
                        let x7 = _mm512_set1_ps(*ir.add(7 * in_c + ic));

                        a00 = _mm512_fmadd_ps(w0, x0, a00);
                        a01 = _mm512_fmadd_ps(w1, x0, a01);
                        a10 = _mm512_fmadd_ps(w0, x1, a10);
                        a11 = _mm512_fmadd_ps(w1, x1, a11);
                        a20 = _mm512_fmadd_ps(w0, x2, a20);
                        a21 = _mm512_fmadd_ps(w1, x2, a21);
                        a30 = _mm512_fmadd_ps(w0, x3, a30);
                        a31 = _mm512_fmadd_ps(w1, x3, a31);
                        a40 = _mm512_fmadd_ps(w0, x4, a40);
                        a41 = _mm512_fmadd_ps(w1, x4, a41);
                        a50 = _mm512_fmadd_ps(w0, x5, a50);
                        a51 = _mm512_fmadd_ps(w1, x5, a51);
                        a60 = _mm512_fmadd_ps(w0, x6, a60);
                        a61 = _mm512_fmadd_ps(w1, x6, a61);
                        a70 = _mm512_fmadd_ps(w0, x7, a70);
                        a71 = _mm512_fmadd_ps(w1, x7, a71);
                    }
                }
                let or = out_ptr.add(t * 32);
                _mm512_storeu_ps(or, a00);
                _mm512_storeu_ps(or.add(16), a01);
                _mm512_storeu_ps(or.add(32), a10);
                _mm512_storeu_ps(or.add(48), a11);
                _mm512_storeu_ps(or.add(64), a20);
                _mm512_storeu_ps(or.add(80), a21);
                _mm512_storeu_ps(or.add(96), a30);
                _mm512_storeu_ps(or.add(112), a31);
                _mm512_storeu_ps(or.add(128), a40);
                _mm512_storeu_ps(or.add(144), a41);
                _mm512_storeu_ps(or.add(160), a50);
                _mm512_storeu_ps(or.add(176), a51);
                _mm512_storeu_ps(or.add(192), a60);
                _mm512_storeu_ps(or.add(208), a61);
                _mm512_storeu_ps(or.add(224), a70);
                _mm512_storeu_ps(or.add(240), a71);
                t += 8;
            }
            while t < t_mid_end {
                border32(t);
                t += 1;
            }
            for t in t_mid_end..len {
                border32(t);
            }
            return;
        }

        // General multiples of 16
        for t in 0..len {
            let mut oc = 0;
            while oc + 16 <= out_c {
                let mut acc = _mm512_setzero_ps();
                for k in 0..kernel_size {
                    let in_pos = (t + k) as isize - padding as isize;
                    if in_pos < 0 || (in_pos as usize) >= len {
                        continue;
                    }
                    let ir = in_ptr.add((in_pos as usize) * in_c);
                    let wk = w_ptr.add(k * in_c * out_c + oc);
                    for ic in 0..in_c {
                        let x = _mm512_set1_ps(*ir.add(ic));
                        acc = _mm512_fmadd_ps(_mm512_loadu_ps(wk.add(ic * out_c)), x, acc);
                    }
                }
                _mm512_storeu_ps(out_ptr.add(t * out_c + oc), acc);
                oc += 16;
            }
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn conv1d_pw_lc(
        in_c: usize,
        out_c: usize,
        len: usize,
        weight_ic_oc: &[f32],
        bias: &[f32],
        input_lc: &[f32],
        out_lc: &mut [f32],
    ) {
        let in_ptr = input_lc.as_ptr();
        let out_ptr = out_lc.as_mut_ptr();
        let w_ptr = weight_ic_oc.as_ptr();
        let b_ptr = bias.as_ptr();

        if out_c == 64 {
            let vb0 = _mm512_loadu_ps(b_ptr);
            let vb1 = _mm512_loadu_ps(b_ptr.add(16));
            let vb2 = _mm512_loadu_ps(b_ptr.add(32));
            let vb3 = _mm512_loadu_ps(b_ptr.add(48));

            let mut t = 0;
            // 6 time steps x 64 outputs (24 ZMM accumulators + 4 weight ZMMs + 2 broadcasts -> fits in 32 ZMMs)
            while t + 6 <= len {
                let mut a00 = vb0;
                let mut a01 = vb1;
                let mut a02 = vb2;
                let mut a03 = vb3;
                let mut a10 = vb0;
                let mut a11 = vb1;
                let mut a12 = vb2;
                let mut a13 = vb3;
                let mut a20 = vb0;
                let mut a21 = vb1;
                let mut a22 = vb2;
                let mut a23 = vb3;
                let mut a30 = vb0;
                let mut a31 = vb1;
                let mut a32 = vb2;
                let mut a33 = vb3;
                let mut a40 = vb0;
                let mut a41 = vb1;
                let mut a42 = vb2;
                let mut a43 = vb3;
                let mut a50 = vb0;
                let mut a51 = vb1;
                let mut a52 = vb2;
                let mut a53 = vb3;

                let ir0 = in_ptr.add(t * in_c);
                let ir1 = in_ptr.add((t + 1) * in_c);
                let ir2 = in_ptr.add((t + 2) * in_c);
                let ir3 = in_ptr.add((t + 3) * in_c);
                let ir4 = in_ptr.add((t + 4) * in_c);
                let ir5 = in_ptr.add((t + 5) * in_c);

                for ic in 0..in_c {
                    let wr = w_ptr.add(ic * 64);
                    let w0 = _mm512_loadu_ps(wr);
                    let w1 = _mm512_loadu_ps(wr.add(16));
                    let w2 = _mm512_loadu_ps(wr.add(32));
                    let w3 = _mm512_loadu_ps(wr.add(48));

                    let x0 = _mm512_set1_ps(*ir0.add(ic));
                    a00 = _mm512_fmadd_ps(w0, x0, a00);
                    a01 = _mm512_fmadd_ps(w1, x0, a01);
                    a02 = _mm512_fmadd_ps(w2, x0, a02);
                    a03 = _mm512_fmadd_ps(w3, x0, a03);

                    let x1 = _mm512_set1_ps(*ir1.add(ic));
                    a10 = _mm512_fmadd_ps(w0, x1, a10);
                    a11 = _mm512_fmadd_ps(w1, x1, a11);
                    a12 = _mm512_fmadd_ps(w2, x1, a12);
                    a13 = _mm512_fmadd_ps(w3, x1, a13);

                    let x2 = _mm512_set1_ps(*ir2.add(ic));
                    a20 = _mm512_fmadd_ps(w0, x2, a20);
                    a21 = _mm512_fmadd_ps(w1, x2, a21);
                    a22 = _mm512_fmadd_ps(w2, x2, a22);
                    a23 = _mm512_fmadd_ps(w3, x2, a23);

                    let x3 = _mm512_set1_ps(*ir3.add(ic));
                    a30 = _mm512_fmadd_ps(w0, x3, a30);
                    a31 = _mm512_fmadd_ps(w1, x3, a31);
                    a32 = _mm512_fmadd_ps(w2, x3, a32);
                    a33 = _mm512_fmadd_ps(w3, x3, a33);

                    let x4 = _mm512_set1_ps(*ir4.add(ic));
                    a40 = _mm512_fmadd_ps(w0, x4, a40);
                    a41 = _mm512_fmadd_ps(w1, x4, a41);
                    a42 = _mm512_fmadd_ps(w2, x4, a42);
                    a43 = _mm512_fmadd_ps(w3, x4, a43);

                    let x5 = _mm512_set1_ps(*ir5.add(ic));
                    a50 = _mm512_fmadd_ps(w0, x5, a50);
                    a51 = _mm512_fmadd_ps(w1, x5, a51);
                    a52 = _mm512_fmadd_ps(w2, x5, a52);
                    a53 = _mm512_fmadd_ps(w3, x5, a53);
                }

                let or0 = out_ptr.add(t * 64);
                _mm512_storeu_ps(or0, a00);
                _mm512_storeu_ps(or0.add(16), a01);
                _mm512_storeu_ps(or0.add(32), a02);
                _mm512_storeu_ps(or0.add(48), a03);
                _mm512_storeu_ps(or0.add(64), a10);
                _mm512_storeu_ps(or0.add(80), a11);
                _mm512_storeu_ps(or0.add(96), a12);
                _mm512_storeu_ps(or0.add(112), a13);
                _mm512_storeu_ps(or0.add(128), a20);
                _mm512_storeu_ps(or0.add(144), a21);
                _mm512_storeu_ps(or0.add(160), a22);
                _mm512_storeu_ps(or0.add(176), a23);
                _mm512_storeu_ps(or0.add(192), a30);
                _mm512_storeu_ps(or0.add(208), a31);
                _mm512_storeu_ps(or0.add(224), a32);
                _mm512_storeu_ps(or0.add(240), a33);
                _mm512_storeu_ps(or0.add(256), a40);
                _mm512_storeu_ps(or0.add(272), a41);
                _mm512_storeu_ps(or0.add(288), a42);
                _mm512_storeu_ps(or0.add(304), a43);
                _mm512_storeu_ps(or0.add(320), a50);
                _mm512_storeu_ps(or0.add(336), a51);
                _mm512_storeu_ps(or0.add(352), a52);
                _mm512_storeu_ps(or0.add(368), a53);
                t += 6;
            }
            while t < len {
                let mut a0 = vb0;
                let mut a1 = vb1;
                let mut a2 = vb2;
                let mut a3 = vb3;
                let ir = in_ptr.add(t * in_c);
                for ic in 0..in_c {
                    let x = _mm512_set1_ps(*ir.add(ic));
                    let wr = w_ptr.add(ic * 64);
                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(wr), x, a0);
                    a1 = _mm512_fmadd_ps(_mm512_loadu_ps(wr.add(16)), x, a1);
                    a2 = _mm512_fmadd_ps(_mm512_loadu_ps(wr.add(32)), x, a2);
                    a3 = _mm512_fmadd_ps(_mm512_loadu_ps(wr.add(48)), x, a3);
                }
                let or = out_ptr.add(t * 64);
                _mm512_storeu_ps(or, a0);
                _mm512_storeu_ps(or.add(16), a1);
                _mm512_storeu_ps(or.add(32), a2);
                _mm512_storeu_ps(or.add(48), a3);
                t += 1;
            }
            return;
        }

        // out_c == 32: process 8 time steps simultaneously (16 ZMM accumulators)
        let vb0 = _mm512_loadu_ps(b_ptr);
        let vb1 = _mm512_loadu_ps(b_ptr.add(16));
        let mut t = 0;
        while t + 8 <= len {
            let mut a00 = vb0;
            let mut a01 = vb1;
            let mut a10 = vb0;
            let mut a11 = vb1;
            let mut a20 = vb0;
            let mut a21 = vb1;
            let mut a30 = vb0;
            let mut a31 = vb1;
            let mut a40 = vb0;
            let mut a41 = vb1;
            let mut a50 = vb0;
            let mut a51 = vb1;
            let mut a60 = vb0;
            let mut a61 = vb1;
            let mut a70 = vb0;
            let mut a71 = vb1;

            let ir = in_ptr.add(t * in_c);
            for ic in 0..in_c {
                let wr = w_ptr.add(ic * 32);
                let w0 = _mm512_loadu_ps(wr);
                let w1 = _mm512_loadu_ps(wr.add(16));
                let x0 = _mm512_set1_ps(*ir.add(ic));
                let x1 = _mm512_set1_ps(*ir.add(in_c + ic));
                let x2 = _mm512_set1_ps(*ir.add(2 * in_c + ic));
                let x3 = _mm512_set1_ps(*ir.add(3 * in_c + ic));
                let x4 = _mm512_set1_ps(*ir.add(4 * in_c + ic));
                let x5 = _mm512_set1_ps(*ir.add(5 * in_c + ic));
                let x6 = _mm512_set1_ps(*ir.add(6 * in_c + ic));
                let x7 = _mm512_set1_ps(*ir.add(7 * in_c + ic));

                a00 = _mm512_fmadd_ps(w0, x0, a00);
                a01 = _mm512_fmadd_ps(w1, x0, a01);
                a10 = _mm512_fmadd_ps(w0, x1, a10);
                a11 = _mm512_fmadd_ps(w1, x1, a11);
                a20 = _mm512_fmadd_ps(w0, x2, a20);
                a21 = _mm512_fmadd_ps(w1, x2, a21);
                a30 = _mm512_fmadd_ps(w0, x3, a30);
                a31 = _mm512_fmadd_ps(w1, x3, a31);
                a40 = _mm512_fmadd_ps(w0, x4, a40);
                a41 = _mm512_fmadd_ps(w1, x4, a41);
                a50 = _mm512_fmadd_ps(w0, x5, a50);
                a51 = _mm512_fmadd_ps(w1, x5, a51);
                a60 = _mm512_fmadd_ps(w0, x6, a60);
                a61 = _mm512_fmadd_ps(w1, x6, a61);
                a70 = _mm512_fmadd_ps(w0, x7, a70);
                a71 = _mm512_fmadd_ps(w1, x7, a71);
            }
            let or = out_ptr.add(t * 32);
            _mm512_storeu_ps(or, a00);
            _mm512_storeu_ps(or.add(16), a01);
            _mm512_storeu_ps(or.add(32), a10);
            _mm512_storeu_ps(or.add(48), a11);
            _mm512_storeu_ps(or.add(64), a20);
            _mm512_storeu_ps(or.add(80), a21);
            _mm512_storeu_ps(or.add(96), a30);
            _mm512_storeu_ps(or.add(112), a31);
            _mm512_storeu_ps(or.add(128), a40);
            _mm512_storeu_ps(or.add(144), a41);
            _mm512_storeu_ps(or.add(160), a50);
            _mm512_storeu_ps(or.add(176), a51);
            _mm512_storeu_ps(or.add(192), a60);
            _mm512_storeu_ps(or.add(208), a61);
            _mm512_storeu_ps(or.add(224), a70);
            _mm512_storeu_ps(or.add(240), a71);
            t += 8;
        }
        while t < len {
            let mut a0 = vb0;
            let mut a1 = vb1;
            let ir = in_ptr.add(t * in_c);
            for ic in 0..in_c {
                let x = _mm512_set1_ps(*ir.add(ic));
                let wr = w_ptr.add(ic * 32);
                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(wr), x, a0);
                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(wr.add(16)), x, a1);
            }
            let or = out_ptr.add(t * 32);
            _mm512_storeu_ps(or, a0);
            _mm512_storeu_ps(or.add(16), a1);
            t += 1;
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn conv1d_dw_k5_lc(
        channels: usize,
        len: usize,
        padding: usize,
        dilation: usize,
        weight_k_c: &[f32],
        input_lc: &[f32],
        out_lc: &mut [f32],
    ) {
        let in_ptr = input_lc.as_ptr();
        let out_ptr = out_lc.as_mut_ptr();
        let w_ptr = weight_k_c.as_ptr();
        let t_mid_start = padding.min(len);
        let t_mid_end = len
            .saturating_add(padding)
            .saturating_sub(4_usize.saturating_mul(dilation))
            .min(len)
            .max(t_mid_start);

        if channels == 64 {
            let dw_border = |t: usize| {
                let mut a0 = _mm512_setzero_ps();
                let mut a1 = _mm512_setzero_ps();
                let mut a2 = _mm512_setzero_ps();
                let mut a3 = _mm512_setzero_ps();
                for k in 0..5 {
                    let in_pos = (t + k * dilation) as isize - padding as isize;
                    if in_pos >= 0 && (in_pos as usize) < len {
                        let ir = in_ptr.add((in_pos as usize) * 64);
                        let wr = w_ptr.add(k * 64);
                        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(wr), _mm512_loadu_ps(ir), a0);
                        a1 = _mm512_fmadd_ps(
                            _mm512_loadu_ps(wr.add(16)),
                            _mm512_loadu_ps(ir.add(16)),
                            a1,
                        );
                        a2 = _mm512_fmadd_ps(
                            _mm512_loadu_ps(wr.add(32)),
                            _mm512_loadu_ps(ir.add(32)),
                            a2,
                        );
                        a3 = _mm512_fmadd_ps(
                            _mm512_loadu_ps(wr.add(48)),
                            _mm512_loadu_ps(ir.add(48)),
                            a3,
                        );
                    }
                }
                let or = out_ptr.add(t * 64);
                _mm512_storeu_ps(or, a0);
                _mm512_storeu_ps(or.add(16), a1);
                _mm512_storeu_ps(or.add(32), a2);
                _mm512_storeu_ps(or.add(48), a3);
            };

            for t in 0..t_mid_start {
                dw_border(t);
            }
            if t_mid_start < t_mid_end {
                // Pin all 5 x 4 = 20 ZMM weight vectors in registers!
                let w00 = _mm512_loadu_ps(w_ptr);
                let w01 = _mm512_loadu_ps(w_ptr.add(16));
                let w02 = _mm512_loadu_ps(w_ptr.add(32));
                let w03 = _mm512_loadu_ps(w_ptr.add(48));

                let w10 = _mm512_loadu_ps(w_ptr.add(64));
                let w11 = _mm512_loadu_ps(w_ptr.add(80));
                let w12 = _mm512_loadu_ps(w_ptr.add(96));
                let w13 = _mm512_loadu_ps(w_ptr.add(112));

                let w20 = _mm512_loadu_ps(w_ptr.add(128));
                let w21 = _mm512_loadu_ps(w_ptr.add(144));
                let w22 = _mm512_loadu_ps(w_ptr.add(160));
                let w23 = _mm512_loadu_ps(w_ptr.add(176));

                let w30 = _mm512_loadu_ps(w_ptr.add(192));
                let w31 = _mm512_loadu_ps(w_ptr.add(208));
                let w32 = _mm512_loadu_ps(w_ptr.add(224));
                let w33 = _mm512_loadu_ps(w_ptr.add(240));

                let w40 = _mm512_loadu_ps(w_ptr.add(256));
                let w41 = _mm512_loadu_ps(w_ptr.add(272));
                let w42 = _mm512_loadu_ps(w_ptr.add(288));
                let w43 = _mm512_loadu_ps(w_ptr.add(304));

                let d1 = dilation * 64;
                let d2 = 2 * d1;
                let d3 = 3 * d1;
                let d4 = 4 * d1;
                let pad_off = padding * 64;

                let mut t = t_mid_start;
                // 2-timestep unroll: 8 accumulators + 20 weight ZMMs = 28 ZMMs (hides FMA latency)
                while t + 2 <= t_mid_end {
                    let p0_a = in_ptr.add(t * 64 - pad_off);
                    let p0_b = p0_a.add(64);
                    let mut a0 = _mm512_mul_ps(w00, _mm512_loadu_ps(p0_a));
                    let mut a1 = _mm512_mul_ps(w01, _mm512_loadu_ps(p0_a.add(16)));
                    let mut a2 = _mm512_mul_ps(w02, _mm512_loadu_ps(p0_a.add(32)));
                    let mut a3 = _mm512_mul_ps(w03, _mm512_loadu_ps(p0_a.add(48)));
                    let mut b0 = _mm512_mul_ps(w00, _mm512_loadu_ps(p0_b));
                    let mut b1 = _mm512_mul_ps(w01, _mm512_loadu_ps(p0_b.add(16)));
                    let mut b2 = _mm512_mul_ps(w02, _mm512_loadu_ps(p0_b.add(32)));
                    let mut b3 = _mm512_mul_ps(w03, _mm512_loadu_ps(p0_b.add(48)));

                    let p1_a = p0_a.add(d1);
                    let p1_b = p0_b.add(d1);
                    a0 = _mm512_fmadd_ps(w10, _mm512_loadu_ps(p1_a), a0);
                    a1 = _mm512_fmadd_ps(w11, _mm512_loadu_ps(p1_a.add(16)), a1);
                    a2 = _mm512_fmadd_ps(w12, _mm512_loadu_ps(p1_a.add(32)), a2);
                    a3 = _mm512_fmadd_ps(w13, _mm512_loadu_ps(p1_a.add(48)), a3);
                    b0 = _mm512_fmadd_ps(w10, _mm512_loadu_ps(p1_b), b0);
                    b1 = _mm512_fmadd_ps(w11, _mm512_loadu_ps(p1_b.add(16)), b1);
                    b2 = _mm512_fmadd_ps(w12, _mm512_loadu_ps(p1_b.add(32)), b2);
                    b3 = _mm512_fmadd_ps(w13, _mm512_loadu_ps(p1_b.add(48)), b3);

                    let p2_a = p0_a.add(d2);
                    let p2_b = p0_b.add(d2);
                    a0 = _mm512_fmadd_ps(w20, _mm512_loadu_ps(p2_a), a0);
                    a1 = _mm512_fmadd_ps(w21, _mm512_loadu_ps(p2_a.add(16)), a1);
                    a2 = _mm512_fmadd_ps(w22, _mm512_loadu_ps(p2_a.add(32)), a2);
                    a3 = _mm512_fmadd_ps(w23, _mm512_loadu_ps(p2_a.add(48)), a3);
                    b0 = _mm512_fmadd_ps(w20, _mm512_loadu_ps(p2_b), b0);
                    b1 = _mm512_fmadd_ps(w21, _mm512_loadu_ps(p2_b.add(16)), b1);
                    b2 = _mm512_fmadd_ps(w22, _mm512_loadu_ps(p2_b.add(32)), b2);
                    b3 = _mm512_fmadd_ps(w23, _mm512_loadu_ps(p2_b.add(48)), b3);

                    let p3_a = p0_a.add(d3);
                    let p3_b = p0_b.add(d3);
                    a0 = _mm512_fmadd_ps(w30, _mm512_loadu_ps(p3_a), a0);
                    a1 = _mm512_fmadd_ps(w31, _mm512_loadu_ps(p3_a.add(16)), a1);
                    a2 = _mm512_fmadd_ps(w32, _mm512_loadu_ps(p3_a.add(32)), a2);
                    a3 = _mm512_fmadd_ps(w33, _mm512_loadu_ps(p3_a.add(48)), a3);
                    b0 = _mm512_fmadd_ps(w30, _mm512_loadu_ps(p3_b), b0);
                    b1 = _mm512_fmadd_ps(w31, _mm512_loadu_ps(p3_b.add(16)), b1);
                    b2 = _mm512_fmadd_ps(w32, _mm512_loadu_ps(p3_b.add(32)), b2);
                    b3 = _mm512_fmadd_ps(w33, _mm512_loadu_ps(p3_b.add(48)), b3);

                    let p4_a = p0_a.add(d4);
                    let p4_b = p0_b.add(d4);
                    a0 = _mm512_fmadd_ps(w40, _mm512_loadu_ps(p4_a), a0);
                    a1 = _mm512_fmadd_ps(w41, _mm512_loadu_ps(p4_a.add(16)), a1);
                    a2 = _mm512_fmadd_ps(w42, _mm512_loadu_ps(p4_a.add(32)), a2);
                    a3 = _mm512_fmadd_ps(w43, _mm512_loadu_ps(p4_a.add(48)), a3);
                    b0 = _mm512_fmadd_ps(w40, _mm512_loadu_ps(p4_b), b0);
                    b1 = _mm512_fmadd_ps(w41, _mm512_loadu_ps(p4_b.add(16)), b1);
                    b2 = _mm512_fmadd_ps(w42, _mm512_loadu_ps(p4_b.add(32)), b2);
                    b3 = _mm512_fmadd_ps(w43, _mm512_loadu_ps(p4_b.add(48)), b3);

                    let or = out_ptr.add(t * 64);
                    _mm512_storeu_ps(or, a0);
                    _mm512_storeu_ps(or.add(16), a1);
                    _mm512_storeu_ps(or.add(32), a2);
                    _mm512_storeu_ps(or.add(48), a3);
                    _mm512_storeu_ps(or.add(64), b0);
                    _mm512_storeu_ps(or.add(80), b1);
                    _mm512_storeu_ps(or.add(96), b2);
                    _mm512_storeu_ps(or.add(112), b3);
                    t += 2;
                }
                while t < t_mid_end {
                    let p0 = in_ptr.add(t * 64 - pad_off);
                    let mut a0 = _mm512_mul_ps(w00, _mm512_loadu_ps(p0));
                    let mut a1 = _mm512_mul_ps(w01, _mm512_loadu_ps(p0.add(16)));
                    let mut a2 = _mm512_mul_ps(w02, _mm512_loadu_ps(p0.add(32)));
                    let mut a3 = _mm512_mul_ps(w03, _mm512_loadu_ps(p0.add(48)));

                    let p1 = p0.add(d1);
                    a0 = _mm512_fmadd_ps(w10, _mm512_loadu_ps(p1), a0);
                    a1 = _mm512_fmadd_ps(w11, _mm512_loadu_ps(p1.add(16)), a1);
                    a2 = _mm512_fmadd_ps(w12, _mm512_loadu_ps(p1.add(32)), a2);
                    a3 = _mm512_fmadd_ps(w13, _mm512_loadu_ps(p1.add(48)), a3);

                    let p2 = p0.add(d2);
                    a0 = _mm512_fmadd_ps(w20, _mm512_loadu_ps(p2), a0);
                    a1 = _mm512_fmadd_ps(w21, _mm512_loadu_ps(p2.add(16)), a1);
                    a2 = _mm512_fmadd_ps(w22, _mm512_loadu_ps(p2.add(32)), a2);
                    a3 = _mm512_fmadd_ps(w23, _mm512_loadu_ps(p2.add(48)), a3);

                    let p3 = p0.add(d3);
                    a0 = _mm512_fmadd_ps(w30, _mm512_loadu_ps(p3), a0);
                    a1 = _mm512_fmadd_ps(w31, _mm512_loadu_ps(p3.add(16)), a1);
                    a2 = _mm512_fmadd_ps(w32, _mm512_loadu_ps(p3.add(32)), a2);
                    a3 = _mm512_fmadd_ps(w33, _mm512_loadu_ps(p3.add(48)), a3);

                    let p4 = p0.add(d4);
                    a0 = _mm512_fmadd_ps(w40, _mm512_loadu_ps(p4), a0);
                    a1 = _mm512_fmadd_ps(w41, _mm512_loadu_ps(p4.add(16)), a1);
                    a2 = _mm512_fmadd_ps(w42, _mm512_loadu_ps(p4.add(32)), a2);
                    a3 = _mm512_fmadd_ps(w43, _mm512_loadu_ps(p4.add(48)), a3);

                    let or = out_ptr.add(t * 64);
                    _mm512_storeu_ps(or, a0);
                    _mm512_storeu_ps(or.add(16), a1);
                    _mm512_storeu_ps(or.add(32), a2);
                    _mm512_storeu_ps(or.add(48), a3);
                    t += 1;
                }
            }
            for t in t_mid_end..len {
                dw_border(t);
            }
            return;
        }

        // channels == 32
        let dw_border = |t: usize| {
            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            for k in 0..5 {
                let in_pos = (t + k * dilation) as isize - padding as isize;
                if in_pos >= 0 && (in_pos as usize) < len {
                    let ir = in_ptr.add((in_pos as usize) * 32);
                    let wr = w_ptr.add(k * 32);
                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(wr), _mm512_loadu_ps(ir), a0);
                    a1 = _mm512_fmadd_ps(
                        _mm512_loadu_ps(wr.add(16)),
                        _mm512_loadu_ps(ir.add(16)),
                        a1,
                    );
                }
            }
            let or = out_ptr.add(t * 32);
            _mm512_storeu_ps(or, a0);
            _mm512_storeu_ps(or.add(16), a1);
        };
        for t in 0..t_mid_start {
            dw_border(t);
        }
        if t_mid_start < t_mid_end {
            let w00 = _mm512_loadu_ps(w_ptr);
            let w01 = _mm512_loadu_ps(w_ptr.add(16));
            let w10 = _mm512_loadu_ps(w_ptr.add(32));
            let w11 = _mm512_loadu_ps(w_ptr.add(48));
            let w20 = _mm512_loadu_ps(w_ptr.add(64));
            let w21 = _mm512_loadu_ps(w_ptr.add(80));
            let w30 = _mm512_loadu_ps(w_ptr.add(96));
            let w31 = _mm512_loadu_ps(w_ptr.add(112));
            let w40 = _mm512_loadu_ps(w_ptr.add(128));
            let w41 = _mm512_loadu_ps(w_ptr.add(144));
            let d1 = dilation * 32;
            let d2 = 2 * d1;
            let d3 = 3 * d1;
            let d4 = 4 * d1;
            let pad_off = padding * 32;
            let mut t = t_mid_start;
            while t + 6 <= t_mid_end {
                let p0_0 = in_ptr.add(t * 32 - pad_off);
                let p0_1 = p0_0.add(32);
                let p0_2 = p0_0.add(64);
                let p0_3 = p0_0.add(96);
                let p0_4 = p0_0.add(128);
                let p0_5 = p0_0.add(160);

                let mut a00 = _mm512_mul_ps(w00, _mm512_loadu_ps(p0_0));
                let mut a01 = _mm512_mul_ps(w01, _mm512_loadu_ps(p0_0.add(16)));
                let mut a10 = _mm512_mul_ps(w00, _mm512_loadu_ps(p0_1));
                let mut a11 = _mm512_mul_ps(w01, _mm512_loadu_ps(p0_1.add(16)));
                let mut a20 = _mm512_mul_ps(w00, _mm512_loadu_ps(p0_2));
                let mut a21 = _mm512_mul_ps(w01, _mm512_loadu_ps(p0_2.add(16)));
                let mut a30 = _mm512_mul_ps(w00, _mm512_loadu_ps(p0_3));
                let mut a31 = _mm512_mul_ps(w01, _mm512_loadu_ps(p0_3.add(16)));
                let mut a40 = _mm512_mul_ps(w00, _mm512_loadu_ps(p0_4));
                let mut a41 = _mm512_mul_ps(w01, _mm512_loadu_ps(p0_4.add(16)));
                let mut a50 = _mm512_mul_ps(w00, _mm512_loadu_ps(p0_5));
                let mut a51 = _mm512_mul_ps(w01, _mm512_loadu_ps(p0_5.add(16)));

                macro_rules! step_dw32 {
                    ($off:expr, $wk0:expr, $wk1:expr) => {
                        a00 = _mm512_fmadd_ps($wk0, _mm512_loadu_ps(p0_0.add($off)), a00);
                        a01 = _mm512_fmadd_ps($wk1, _mm512_loadu_ps(p0_0.add($off + 16)), a01);
                        a10 = _mm512_fmadd_ps($wk0, _mm512_loadu_ps(p0_1.add($off)), a10);
                        a11 = _mm512_fmadd_ps($wk1, _mm512_loadu_ps(p0_1.add($off + 16)), a11);
                        a20 = _mm512_fmadd_ps($wk0, _mm512_loadu_ps(p0_2.add($off)), a20);
                        a21 = _mm512_fmadd_ps($wk1, _mm512_loadu_ps(p0_2.add($off + 16)), a21);
                        a30 = _mm512_fmadd_ps($wk0, _mm512_loadu_ps(p0_3.add($off)), a30);
                        a31 = _mm512_fmadd_ps($wk1, _mm512_loadu_ps(p0_3.add($off + 16)), a31);
                        a40 = _mm512_fmadd_ps($wk0, _mm512_loadu_ps(p0_4.add($off)), a40);
                        a41 = _mm512_fmadd_ps($wk1, _mm512_loadu_ps(p0_4.add($off + 16)), a41);
                        a50 = _mm512_fmadd_ps($wk0, _mm512_loadu_ps(p0_5.add($off)), a50);
                        a51 = _mm512_fmadd_ps($wk1, _mm512_loadu_ps(p0_5.add($off + 16)), a51);
                    };
                }
                step_dw32!(d1, w10, w11);
                step_dw32!(d2, w20, w21);
                step_dw32!(d3, w30, w31);
                step_dw32!(d4, w40, w41);

                let or = out_ptr.add(t * 32);
                _mm512_storeu_ps(or, a00);
                _mm512_storeu_ps(or.add(16), a01);
                _mm512_storeu_ps(or.add(32), a10);
                _mm512_storeu_ps(or.add(48), a11);
                _mm512_storeu_ps(or.add(64), a20);
                _mm512_storeu_ps(or.add(80), a21);
                _mm512_storeu_ps(or.add(96), a30);
                _mm512_storeu_ps(or.add(112), a31);
                _mm512_storeu_ps(or.add(128), a40);
                _mm512_storeu_ps(or.add(144), a41);
                _mm512_storeu_ps(or.add(160), a50);
                _mm512_storeu_ps(or.add(176), a51);
                t += 6;
            }
            while t < t_mid_end {
                let p0 = in_ptr.add(t * 32 - pad_off);
                let mut a0 = _mm512_mul_ps(w00, _mm512_loadu_ps(p0));
                let mut a1 = _mm512_mul_ps(w01, _mm512_loadu_ps(p0.add(16)));
                a0 = _mm512_fmadd_ps(w10, _mm512_loadu_ps(p0.add(d1)), a0);
                a1 = _mm512_fmadd_ps(w11, _mm512_loadu_ps(p0.add(d1 + 16)), a1);
                a0 = _mm512_fmadd_ps(w20, _mm512_loadu_ps(p0.add(d2)), a0);
                a1 = _mm512_fmadd_ps(w21, _mm512_loadu_ps(p0.add(d2 + 16)), a1);
                a0 = _mm512_fmadd_ps(w30, _mm512_loadu_ps(p0.add(d3)), a0);
                a1 = _mm512_fmadd_ps(w31, _mm512_loadu_ps(p0.add(d3 + 16)), a1);
                a0 = _mm512_fmadd_ps(w40, _mm512_loadu_ps(p0.add(d4)), a0);
                a1 = _mm512_fmadd_ps(w41, _mm512_loadu_ps(p0.add(d4 + 16)), a1);
                let or = out_ptr.add(t * 32);
                _mm512_storeu_ps(or, a0);
                _mm512_storeu_ps(or.add(16), a1);
                t += 1;
            }
        }
        for t in t_mid_end..len {
            dw_border(t);
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn sum_sum2_ps512_to_pd512(v: __m512) -> (__m512d, __m512d) {
        let lo = _mm512_cvtps_pd(_mm512_castps512_ps256(v));
        let hi = _mm512_cvtps_pd(_mm512_castps512_ps256(_mm512_shuffle_f32x4::<0xEE>(v, v)));
        (
            _mm512_add_pd(lo, hi),
            _mm512_fmadd_pd(hi, hi, _mm512_mul_pd(lo, lo)),
        )
    }

    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn layer_norm_lc_silu(
        num_channels: usize,
        eps: f32,
        weight: &[f32],
        bias: &[f32],
        data_lc: &mut [f32],
        len: usize,
    ) {
        if len == 0 || num_channels == 0 {
            return;
        }
        let ptr = data_lc.as_mut_ptr();
        let w_ptr = weight.as_ptr();
        let b_ptr = bias.as_ptr();
        let eps64 = eps as f64;

        if num_channels == 64 {
            let inv_c64 = 1.0_f64 / 64.0_f64;
            let w0 = _mm512_loadu_ps(w_ptr);
            let w1 = _mm512_loadu_ps(w_ptr.add(16));
            let w2 = _mm512_loadu_ps(w_ptr.add(32));
            let w3 = _mm512_loadu_ps(w_ptr.add(48));
            let b0 = _mm512_loadu_ps(b_ptr);
            let b1 = _mm512_loadu_ps(b_ptr.add(16));
            let b2 = _mm512_loadu_ps(b_ptr.add(32));
            let b3 = _mm512_loadu_ps(b_ptr.add(48));

            let mut t = 0;
            while t + 2 <= len {
                let row0 = ptr.add(t * 64);
                let row1 = row0.add(64);
                let x00 = _mm512_loadu_ps(row0);
                let x01 = _mm512_loadu_ps(row0.add(16));
                let x02 = _mm512_loadu_ps(row0.add(32));
                let x03 = _mm512_loadu_ps(row0.add(48));
                let x10 = _mm512_loadu_ps(row1);
                let x11 = _mm512_loadu_ps(row1.add(16));
                let x12 = _mm512_loadu_ps(row1.add(32));
                let x13 = _mm512_loadu_ps(row1.add(48));

                let (s00, q00) = sum_sum2_ps512_to_pd512(x00);
                let (s01, q01) = sum_sum2_ps512_to_pd512(x01);
                let (s02, q02) = sum_sum2_ps512_to_pd512(x02);
                let (s03, q03) = sum_sum2_ps512_to_pd512(x03);
                let (s10, q10) = sum_sum2_ps512_to_pd512(x10);
                let (s11, q11) = sum_sum2_ps512_to_pd512(x11);
                let (s12, q12) = sum_sum2_ps512_to_pd512(x12);
                let (s13, q13) = sum_sum2_ps512_to_pd512(x13);

                let mean0 = _mm512_reduce_add_pd(_mm512_add_pd(
                    _mm512_add_pd(s00, s01),
                    _mm512_add_pd(s02, s03),
                )) * inv_c64;
                let var0 = (_mm512_reduce_add_pd(_mm512_add_pd(
                    _mm512_add_pd(q00, q01),
                    _mm512_add_pd(q02, q03),
                )) * inv_c64
                    - mean0 * mean0)
                    .max(0.0);
                let mean1 = _mm512_reduce_add_pd(_mm512_add_pd(
                    _mm512_add_pd(s10, s11),
                    _mm512_add_pd(s12, s13),
                )) * inv_c64;
                let var1 = (_mm512_reduce_add_pd(_mm512_add_pd(
                    _mm512_add_pd(q10, q11),
                    _mm512_add_pd(q12, q13),
                )) * inv_c64
                    - mean1 * mean1)
                    .max(0.0);

                let vm0 = _mm512_set1_ps(mean0 as f32);
                let vi0 = _mm512_set1_ps((1.0_f64 / (var0 + eps64).sqrt()) as f32);
                let vm1 = _mm512_set1_ps(mean1 as f32);
                let vi1 = _mm512_set1_ps((1.0_f64 / (var1 + eps64).sqrt()) as f32);

                let y00 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(x00, vm0), vi0), w0, b0);
                let y01 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(x01, vm0), vi0), w1, b1);
                let y02 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(x02, vm0), vi0), w2, b2);
                let y03 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(x03, vm0), vi0), w3, b3);
                let y10 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(x10, vm1), vi1), w0, b0);
                let y11 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(x11, vm1), vi1), w1, b1);
                let y12 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(x12, vm1), vi1), w2, b2);
                let y13 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(x13, vm1), vi1), w3, b3);

                _mm512_storeu_ps(row0, silu_ps_512(y00));
                _mm512_storeu_ps(row0.add(16), silu_ps_512(y01));
                _mm512_storeu_ps(row0.add(32), silu_ps_512(y02));
                _mm512_storeu_ps(row0.add(48), silu_ps_512(y03));
                _mm512_storeu_ps(row1, silu_ps_512(y10));
                _mm512_storeu_ps(row1.add(16), silu_ps_512(y11));
                _mm512_storeu_ps(row1.add(32), silu_ps_512(y12));
                _mm512_storeu_ps(row1.add(48), silu_ps_512(y13));
                t += 2;
            }
            while t < len {
                let row = ptr.add(t * 64);
                let x0 = _mm512_loadu_ps(row);
                let x1 = _mm512_loadu_ps(row.add(16));
                let x2 = _mm512_loadu_ps(row.add(32));
                let x3 = _mm512_loadu_ps(row.add(48));

                let (s0, q0) = sum_sum2_ps512_to_pd512(x0);
                let (s1, q1) = sum_sum2_ps512_to_pd512(x1);
                let (s2, q2) = sum_sum2_ps512_to_pd512(x2);
                let (s3, q3) = sum_sum2_ps512_to_pd512(x3);
                let sum_pd = _mm512_add_pd(_mm512_add_pd(s0, s1), _mm512_add_pd(s2, s3));
                let sum2_pd = _mm512_add_pd(_mm512_add_pd(q0, q1), _mm512_add_pd(q2, q3));
                let mean = _mm512_reduce_add_pd(sum_pd) * inv_c64;
                let var = (_mm512_reduce_add_pd(sum2_pd) * inv_c64 - mean * mean).max(0.0);
                let vm = _mm512_set1_ps(mean as f32);
                let vi = _mm512_set1_ps((1.0_f64 / (var + eps64).sqrt()) as f32);

                let y0 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(x0, vm), vi), w0, b0);
                let y1 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(x1, vm), vi), w1, b1);
                let y2 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(x2, vm), vi), w2, b2);
                let y3 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(x3, vm), vi), w3, b3);

                _mm512_storeu_ps(row, silu_ps_512(y0));
                _mm512_storeu_ps(row.add(16), silu_ps_512(y1));
                _mm512_storeu_ps(row.add(32), silu_ps_512(y2));
                _mm512_storeu_ps(row.add(48), silu_ps_512(y3));
                t += 1;
            }
            return;
        }

        // num_channels == 32 (2 ZMM registers)
        let inv_c64 = 1.0_f64 / 32.0_f64;
        let w0 = _mm512_loadu_ps(w_ptr);
        let w1 = _mm512_loadu_ps(w_ptr.add(16));
        let b0 = _mm512_loadu_ps(b_ptr);
        let b1 = _mm512_loadu_ps(b_ptr.add(16));

        for t in 0..len {
            let row = ptr.add(t * 32);
            let x0 = _mm512_loadu_ps(row);
            let x1 = _mm512_loadu_ps(row.add(16));

            let (s0, q0) = sum_sum2_ps512_to_pd512(x0);
            let (s1, q1) = sum_sum2_ps512_to_pd512(x1);
            let mean = _mm512_reduce_add_pd(_mm512_add_pd(s0, s1)) * inv_c64;
            let var =
                (_mm512_reduce_add_pd(_mm512_add_pd(q0, q1)) * inv_c64 - mean * mean).max(0.0);
            let vm = _mm512_set1_ps(mean as f32);
            let vi = _mm512_set1_ps((1.0_f64 / (var + eps64).sqrt()) as f32);

            let y0 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(x0, vm), vi), w0, b0);
            let y1 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(x1, vm), vi), w1, b1);

            _mm512_storeu_ps(row, silu_ps_512(y0));
            _mm512_storeu_ps(row.add(16), silu_ps_512(y1));
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn layer_norm_lc_add_silu(
        num_channels: usize,
        eps: f32,
        weight: &[f32],
        bias: &[f32],
        data_lc: &mut [f32],
        res_lc: &[f32],
        len: usize,
    ) {
        if len == 0 || num_channels == 0 {
            return;
        }
        let ptr = data_lc.as_mut_ptr();
        let r_ptr = res_lc.as_ptr();
        let w_ptr = weight.as_ptr();
        let b_ptr = bias.as_ptr();
        let eps64 = eps as f64;

        if num_channels == 64 {
            let inv_c64 = 1.0_f64 / 64.0_f64;
            let w0 = _mm512_loadu_ps(w_ptr);
            let w1 = _mm512_loadu_ps(w_ptr.add(16));
            let w2 = _mm512_loadu_ps(w_ptr.add(32));
            let w3 = _mm512_loadu_ps(w_ptr.add(48));
            let b0 = _mm512_loadu_ps(b_ptr);
            let b1 = _mm512_loadu_ps(b_ptr.add(16));
            let b2 = _mm512_loadu_ps(b_ptr.add(32));
            let b3 = _mm512_loadu_ps(b_ptr.add(48));

            for t in 0..len {
                let row = ptr.add(t * 64);
                let r_row = r_ptr.add(t * 64);
                let x0 = _mm512_loadu_ps(row);
                let x1 = _mm512_loadu_ps(row.add(16));
                let x2 = _mm512_loadu_ps(row.add(32));
                let x3 = _mm512_loadu_ps(row.add(48));

                let (s0, q0) = sum_sum2_ps512_to_pd512(x0);
                let (s1, q1) = sum_sum2_ps512_to_pd512(x1);
                let (s2, q2) = sum_sum2_ps512_to_pd512(x2);
                let (s3, q3) = sum_sum2_ps512_to_pd512(x3);
                let sum_pd = _mm512_add_pd(_mm512_add_pd(s0, s1), _mm512_add_pd(s2, s3));
                let sum2_pd = _mm512_add_pd(_mm512_add_pd(q0, q1), _mm512_add_pd(q2, q3));
                let mean = _mm512_reduce_add_pd(sum_pd) * inv_c64;
                let var = (_mm512_reduce_add_pd(sum2_pd) * inv_c64 - mean * mean).max(0.0);
                let vm = _mm512_set1_ps(mean as f32);
                let vi = _mm512_set1_ps((1.0_f64 / (var + eps64).sqrt()) as f32);

                let y0 = _mm512_add_ps(
                    _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(x0, vm), vi), w0, b0),
                    _mm512_loadu_ps(r_row),
                );
                let y1 = _mm512_add_ps(
                    _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(x1, vm), vi), w1, b1),
                    _mm512_loadu_ps(r_row.add(16)),
                );
                let y2 = _mm512_add_ps(
                    _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(x2, vm), vi), w2, b2),
                    _mm512_loadu_ps(r_row.add(32)),
                );
                let y3 = _mm512_add_ps(
                    _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(x3, vm), vi), w3, b3),
                    _mm512_loadu_ps(r_row.add(48)),
                );

                _mm512_storeu_ps(row, silu_ps_512(y0));
                _mm512_storeu_ps(row.add(16), silu_ps_512(y1));
                _mm512_storeu_ps(row.add(32), silu_ps_512(y2));
                _mm512_storeu_ps(row.add(48), silu_ps_512(y3));
            }
            return;
        }

        // num_channels == 32 (2 ZMM registers)
        let inv_c64 = 1.0_f64 / 32.0_f64;
        let w0 = _mm512_loadu_ps(w_ptr);
        let w1 = _mm512_loadu_ps(w_ptr.add(16));
        let b0 = _mm512_loadu_ps(b_ptr);
        let b1 = _mm512_loadu_ps(b_ptr.add(16));

        for t in 0..len {
            let row = ptr.add(t * 32);
            let r_row = r_ptr.add(t * 32);
            let x0 = _mm512_loadu_ps(row);
            let x1 = _mm512_loadu_ps(row.add(16));

            let (s0, q0) = sum_sum2_ps512_to_pd512(x0);
            let (s1, q1) = sum_sum2_ps512_to_pd512(x1);
            let mean = _mm512_reduce_add_pd(_mm512_add_pd(s0, s1)) * inv_c64;
            let var =
                (_mm512_reduce_add_pd(_mm512_add_pd(q0, q1)) * inv_c64 - mean * mean).max(0.0);
            let vm = _mm512_set1_ps(mean as f32);
            let vi = _mm512_set1_ps((1.0_f64 / (var + eps64).sqrt()) as f32);

            let y0 = _mm512_add_ps(
                _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(x0, vm), vi), w0, b0),
                _mm512_loadu_ps(r_row),
            );
            let y1 = _mm512_add_ps(
                _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(x1, vm), vi), w1, b1),
                _mm512_loadu_ps(r_row.add(16)),
            );

            _mm512_storeu_ps(row, silu_ps_512(y0));
            _mm512_storeu_ps(row.add(16), silu_ps_512(y1));
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn ln_silu_row_64(
        x0: __m512,
        x1: __m512,
        x2: __m512,
        x3: __m512,
        lnw_ptr: *const f32,
        lnb_ptr: *const f32,
        eps: f32,
        out_row: *mut f32,
    ) {
        let sum = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(x0, x1), _mm512_add_ps(x2, x3)));
        let mean = ((sum as f64) * (1.0_f64 / 64.0_f64)) as f32;
        let vm = _mm512_set1_ps(mean);
        let d0 = _mm512_sub_ps(x0, vm);
        let d1 = _mm512_sub_ps(x1, vm);
        let d2 = _mm512_sub_ps(x2, vm);
        let d3 = _mm512_sub_ps(x3, vm);
        let sum2 = _mm512_reduce_add_ps(_mm512_fmadd_ps(
            d0,
            d0,
            _mm512_fmadd_ps(d1, d1, _mm512_fmadd_ps(d2, d2, _mm512_mul_ps(d3, d3))),
        ));
        let vi = _mm512_set1_ps(
            (1.0_f64 / ((sum2 as f64) * (1.0_f64 / 64.0_f64) + eps as f64).sqrt()) as f32,
        );
        let y0 = _mm512_fmadd_ps(
            _mm512_mul_ps(d0, vi),
            _mm512_loadu_ps(lnw_ptr),
            _mm512_loadu_ps(lnb_ptr),
        );
        let y1 = _mm512_fmadd_ps(
            _mm512_mul_ps(d1, vi),
            _mm512_loadu_ps(lnw_ptr.add(16)),
            _mm512_loadu_ps(lnb_ptr.add(16)),
        );
        let y2 = _mm512_fmadd_ps(
            _mm512_mul_ps(d2, vi),
            _mm512_loadu_ps(lnw_ptr.add(32)),
            _mm512_loadu_ps(lnb_ptr.add(32)),
        );
        let y3 = _mm512_fmadd_ps(
            _mm512_mul_ps(d3, vi),
            _mm512_loadu_ps(lnw_ptr.add(48)),
            _mm512_loadu_ps(lnb_ptr.add(48)),
        );
        _mm512_storeu_ps(out_row, silu_ps_512(y0));
        _mm512_storeu_ps(out_row.add(16), silu_ps_512(y1));
        _mm512_storeu_ps(out_row.add(32), silu_ps_512(y2));
        _mm512_storeu_ps(out_row.add(48), silu_ps_512(y3));
    }

    #[inline]
    #[target_feature(enable = "avx512f,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn ln_silu_row_32(
        x0: __m512,
        x1: __m512,
        w0: __m512,
        w1: __m512,
        b0: __m512,
        b1: __m512,
        eps: f32,
        out_row: *mut f32,
    ) {
        let sum = _mm512_reduce_add_ps(_mm512_add_ps(x0, x1));
        let mean = ((sum as f64) * (1.0_f64 / 32.0_f64)) as f32;
        let vm = _mm512_set1_ps(mean);
        let d0 = _mm512_sub_ps(x0, vm);
        let d1 = _mm512_sub_ps(x1, vm);
        let sum2 = _mm512_reduce_add_ps(_mm512_fmadd_ps(d0, d0, _mm512_mul_ps(d1, d1)));
        let vi = _mm512_set1_ps(
            (1.0_f64 / ((sum2 as f64) * (1.0_f64 / 32.0_f64) + eps as f64).sqrt()) as f32,
        );
        let y0 = _mm512_fmadd_ps(_mm512_mul_ps(d0, vi), w0, b0);
        let y1 = _mm512_fmadd_ps(_mm512_mul_ps(d1, vi), w1, b1);
        _mm512_storeu_ps(out_row, silu_ps_512(y0));
        _mm512_storeu_ps(out_row.add(16), silu_ps_512(y1));
    }

    #[inline]
    #[target_feature(enable = "avx512f,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn ln_add_silu_row_64(
        x0: __m512,
        x1: __m512,
        x2: __m512,
        x3: __m512,
        w0: __m512,
        w1: __m512,
        w2: __m512,
        w3: __m512,
        b0: __m512,
        b1: __m512,
        b2: __m512,
        b3: __m512,
        eps: f32,
        res_row: *const f32,
        out_row: *mut f32,
    ) {
        let sum = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(x0, x1), _mm512_add_ps(x2, x3)));
        let mean = ((sum as f64) * (1.0_f64 / 64.0_f64)) as f32;
        let vm = _mm512_set1_ps(mean);
        let d0 = _mm512_sub_ps(x0, vm);
        let d1 = _mm512_sub_ps(x1, vm);
        let d2 = _mm512_sub_ps(x2, vm);
        let d3 = _mm512_sub_ps(x3, vm);
        let sum2 = _mm512_reduce_add_ps(_mm512_fmadd_ps(
            d0,
            d0,
            _mm512_fmadd_ps(d1, d1, _mm512_fmadd_ps(d2, d2, _mm512_mul_ps(d3, d3))),
        ));
        let vi = _mm512_set1_ps(
            (1.0_f64 / ((sum2 as f64) * (1.0_f64 / 64.0_f64) + eps as f64).sqrt()) as f32,
        );
        let y0 = _mm512_add_ps(
            _mm512_fmadd_ps(_mm512_mul_ps(d0, vi), w0, b0),
            _mm512_loadu_ps(res_row),
        );
        let y1 = _mm512_add_ps(
            _mm512_fmadd_ps(_mm512_mul_ps(d1, vi), w1, b1),
            _mm512_loadu_ps(res_row.add(16)),
        );
        let y2 = _mm512_add_ps(
            _mm512_fmadd_ps(_mm512_mul_ps(d2, vi), w2, b2),
            _mm512_loadu_ps(res_row.add(32)),
        );
        let y3 = _mm512_add_ps(
            _mm512_fmadd_ps(_mm512_mul_ps(d3, vi), w3, b3),
            _mm512_loadu_ps(res_row.add(48)),
        );
        _mm512_storeu_ps(out_row, silu_ps_512(y0));
        _mm512_storeu_ps(out_row.add(16), silu_ps_512(y1));
        _mm512_storeu_ps(out_row.add(32), silu_ps_512(y2));
        _mm512_storeu_ps(out_row.add(48), silu_ps_512(y3));
    }

    #[inline]
    #[target_feature(enable = "avx512f,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn ln_add_silu_row_32(
        x0: __m512,
        x1: __m512,
        w0: __m512,
        w1: __m512,
        b0: __m512,
        b1: __m512,
        eps: f32,
        res_row: *const f32,
        out_row: *mut f32,
    ) {
        let sum = _mm512_reduce_add_ps(_mm512_add_ps(x0, x1));
        let mean = ((sum as f64) * (1.0_f64 / 32.0_f64)) as f32;
        let vm = _mm512_set1_ps(mean);
        let d0 = _mm512_sub_ps(x0, vm);
        let d1 = _mm512_sub_ps(x1, vm);
        let sum2 = _mm512_reduce_add_ps(_mm512_fmadd_ps(d0, d0, _mm512_mul_ps(d1, d1)));
        let vi = _mm512_set1_ps(
            (1.0_f64 / ((sum2 as f64) * (1.0_f64 / 32.0_f64) + eps as f64).sqrt()) as f32,
        );
        let y0 = _mm512_add_ps(
            _mm512_fmadd_ps(_mm512_mul_ps(d0, vi), w0, b0),
            _mm512_loadu_ps(res_row),
        );
        let y1 = _mm512_add_ps(
            _mm512_fmadd_ps(_mm512_mul_ps(d1, vi), w1, b1),
            _mm512_loadu_ps(res_row.add(16)),
        );
        _mm512_storeu_ps(out_row, silu_ps_512(y0));
        _mm512_storeu_ps(out_row.add(16), silu_ps_512(y1));
    }

    #[target_feature(enable = "avx512f,fma")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn conv1d_dw_k5_ln_silu_lc(
        channels: usize,
        len: usize,
        padding: usize,
        dilation: usize,
        dw_weight_k_c: &[f32],
        eps: f32,
        ln_weight: &[f32],
        ln_bias: &[f32],
        input_lc: &[f32],
        out_lc: &mut [f32],
    ) {
        let in_ptr = input_lc.as_ptr();
        let out_ptr = out_lc.as_mut_ptr();
        let w_ptr = dw_weight_k_c.as_ptr();
        let lnw_ptr = ln_weight.as_ptr();
        let lnb_ptr = ln_bias.as_ptr();

        let t_mid_start = padding.min(len);
        let t_mid_end = len
            .saturating_add(padding)
            .saturating_sub(4_usize.saturating_mul(dilation))
            .min(len)
            .max(t_mid_start);

        if channels == 64 {
            let dw_border_64 = |t: usize| {
                let mut a0 = _mm512_setzero_ps();
                let mut a1 = _mm512_setzero_ps();
                let mut a2 = _mm512_setzero_ps();
                let mut a3 = _mm512_setzero_ps();
                for k in 0..5 {
                    let in_pos = (t + k * dilation) as isize - padding as isize;
                    if in_pos >= 0 && (in_pos as usize) < len {
                        let ip = in_ptr.add((in_pos as usize) * 64);
                        let wp = w_ptr.add(k * 64);
                        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(wp), _mm512_loadu_ps(ip), a0);
                        a1 = _mm512_fmadd_ps(
                            _mm512_loadu_ps(wp.add(16)),
                            _mm512_loadu_ps(ip.add(16)),
                            a1,
                        );
                        a2 = _mm512_fmadd_ps(
                            _mm512_loadu_ps(wp.add(32)),
                            _mm512_loadu_ps(ip.add(32)),
                            a2,
                        );
                        a3 = _mm512_fmadd_ps(
                            _mm512_loadu_ps(wp.add(48)),
                            _mm512_loadu_ps(ip.add(48)),
                            a3,
                        );
                    }
                }
                ln_silu_row_64(a0, a1, a2, a3, lnw_ptr, lnb_ptr, eps, out_ptr.add(t * 64));
            };

            for t in 0..t_mid_start {
                dw_border_64(t);
            }

            let d1 = dilation * 64;
            let d2 = 2 * d1;
            let d3 = 3 * d1;
            let d4 = 4 * d1;
            let pad_off = padding * 64;

            let w00 = _mm512_loadu_ps(w_ptr);
            let w01 = _mm512_loadu_ps(w_ptr.add(16));
            let w02 = _mm512_loadu_ps(w_ptr.add(32));
            let w03 = _mm512_loadu_ps(w_ptr.add(48));
            let w10 = _mm512_loadu_ps(w_ptr.add(64));
            let w11 = _mm512_loadu_ps(w_ptr.add(80));
            let w12 = _mm512_loadu_ps(w_ptr.add(96));
            let w13 = _mm512_loadu_ps(w_ptr.add(112));
            let w20 = _mm512_loadu_ps(w_ptr.add(128));
            let w21 = _mm512_loadu_ps(w_ptr.add(144));
            let w22 = _mm512_loadu_ps(w_ptr.add(160));
            let w23 = _mm512_loadu_ps(w_ptr.add(176));
            let w30 = _mm512_loadu_ps(w_ptr.add(192));
            let w31 = _mm512_loadu_ps(w_ptr.add(208));
            let w32 = _mm512_loadu_ps(w_ptr.add(224));
            let w33 = _mm512_loadu_ps(w_ptr.add(240));
            let w40 = _mm512_loadu_ps(w_ptr.add(256));
            let w41 = _mm512_loadu_ps(w_ptr.add(272));
            let w42 = _mm512_loadu_ps(w_ptr.add(288));
            let w43 = _mm512_loadu_ps(w_ptr.add(304));

            for t in t_mid_start..t_mid_end {
                let p0 = in_ptr.add(t * 64 - pad_off);
                let p1 = p0.add(d1);
                let p2 = p0.add(d2);
                let p3 = p0.add(d3);
                let p4 = p0.add(d4);
                let mut a0 = _mm512_mul_ps(w00, _mm512_loadu_ps(p0));
                let mut a1 = _mm512_mul_ps(w01, _mm512_loadu_ps(p0.add(16)));
                let mut a2 = _mm512_mul_ps(w02, _mm512_loadu_ps(p0.add(32)));
                let mut a3 = _mm512_mul_ps(w03, _mm512_loadu_ps(p0.add(48)));
                a0 = _mm512_fmadd_ps(w10, _mm512_loadu_ps(p1), a0);
                a1 = _mm512_fmadd_ps(w11, _mm512_loadu_ps(p1.add(16)), a1);
                a2 = _mm512_fmadd_ps(w12, _mm512_loadu_ps(p1.add(32)), a2);
                a3 = _mm512_fmadd_ps(w13, _mm512_loadu_ps(p1.add(48)), a3);
                a0 = _mm512_fmadd_ps(w20, _mm512_loadu_ps(p2), a0);
                a1 = _mm512_fmadd_ps(w21, _mm512_loadu_ps(p2.add(16)), a1);
                a2 = _mm512_fmadd_ps(w22, _mm512_loadu_ps(p2.add(32)), a2);
                a3 = _mm512_fmadd_ps(w23, _mm512_loadu_ps(p2.add(48)), a3);
                a0 = _mm512_fmadd_ps(w30, _mm512_loadu_ps(p3), a0);
                a1 = _mm512_fmadd_ps(w31, _mm512_loadu_ps(p3.add(16)), a1);
                a2 = _mm512_fmadd_ps(w32, _mm512_loadu_ps(p3.add(32)), a2);
                a3 = _mm512_fmadd_ps(w33, _mm512_loadu_ps(p3.add(48)), a3);
                a0 = _mm512_fmadd_ps(w40, _mm512_loadu_ps(p4), a0);
                a1 = _mm512_fmadd_ps(w41, _mm512_loadu_ps(p4.add(16)), a1);
                a2 = _mm512_fmadd_ps(w42, _mm512_loadu_ps(p4.add(32)), a2);
                a3 = _mm512_fmadd_ps(w43, _mm512_loadu_ps(p4.add(48)), a3);
                ln_silu_row_64(a0, a1, a2, a3, lnw_ptr, lnb_ptr, eps, out_ptr.add(t * 64));
            }

            for t in t_mid_end..len {
                dw_border_64(t);
            }
            return;
        }

        if channels == 32 {
            let lnw0 = _mm512_loadu_ps(lnw_ptr);
            let lnw1 = _mm512_loadu_ps(lnw_ptr.add(16));
            let lnb0 = _mm512_loadu_ps(lnb_ptr);
            let lnb1 = _mm512_loadu_ps(lnb_ptr.add(16));

            let dw_border_32 = |t: usize| {
                let mut a0 = _mm512_setzero_ps();
                let mut a1 = _mm512_setzero_ps();
                for k in 0..5 {
                    let in_pos = (t + k * dilation) as isize - padding as isize;
                    if in_pos >= 0 && (in_pos as usize) < len {
                        let ip = in_ptr.add((in_pos as usize) * 32);
                        let wp = w_ptr.add(k * 32);
                        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(wp), _mm512_loadu_ps(ip), a0);
                        a1 = _mm512_fmadd_ps(
                            _mm512_loadu_ps(wp.add(16)),
                            _mm512_loadu_ps(ip.add(16)),
                            a1,
                        );
                    }
                }
                ln_silu_row_32(a0, a1, lnw0, lnw1, lnb0, lnb1, eps, out_ptr.add(t * 32));
            };

            for t in 0..t_mid_start {
                dw_border_32(t);
            }

            let d1 = dilation * 32;
            let d2 = 2 * d1;
            let d3 = 3 * d1;
            let d4 = 4 * d1;
            let pad_off = padding * 32;

            let w00 = _mm512_loadu_ps(w_ptr);
            let w01 = _mm512_loadu_ps(w_ptr.add(16));
            let w10 = _mm512_loadu_ps(w_ptr.add(32));
            let w11 = _mm512_loadu_ps(w_ptr.add(48));
            let w20 = _mm512_loadu_ps(w_ptr.add(64));
            let w21 = _mm512_loadu_ps(w_ptr.add(80));
            let w30 = _mm512_loadu_ps(w_ptr.add(96));
            let w31 = _mm512_loadu_ps(w_ptr.add(112));
            let w40 = _mm512_loadu_ps(w_ptr.add(128));
            let w41 = _mm512_loadu_ps(w_ptr.add(144));

            for t in t_mid_start..t_mid_end {
                let p0 = in_ptr.add(t * 32 - pad_off);
                let p1 = p0.add(d1);
                let p2 = p0.add(d2);
                let p3 = p0.add(d3);
                let p4 = p0.add(d4);
                let mut a0 = _mm512_mul_ps(w00, _mm512_loadu_ps(p0));
                let mut a1 = _mm512_mul_ps(w01, _mm512_loadu_ps(p0.add(16)));
                a0 = _mm512_fmadd_ps(w10, _mm512_loadu_ps(p1), a0);
                a1 = _mm512_fmadd_ps(w11, _mm512_loadu_ps(p1.add(16)), a1);
                a0 = _mm512_fmadd_ps(w20, _mm512_loadu_ps(p2), a0);
                a1 = _mm512_fmadd_ps(w21, _mm512_loadu_ps(p2.add(16)), a1);
                a0 = _mm512_fmadd_ps(w30, _mm512_loadu_ps(p3), a0);
                a1 = _mm512_fmadd_ps(w31, _mm512_loadu_ps(p3.add(16)), a1);
                a0 = _mm512_fmadd_ps(w40, _mm512_loadu_ps(p4), a0);
                a1 = _mm512_fmadd_ps(w41, _mm512_loadu_ps(p4.add(16)), a1);
                ln_silu_row_32(a0, a1, lnw0, lnw1, lnb0, lnb1, eps, out_ptr.add(t * 32));
            }

            for t in t_mid_end..len {
                dw_border_32(t);
            }
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn conv1d_pw_ln_add_silu_lc(
        channels: usize,
        len: usize,
        pw_weight_ic_oc: &[f32],
        pw_bias: &[f32],
        eps: f32,
        ln_weight: &[f32],
        ln_bias: &[f32],
        input_lc: &[f32],
        res_lc: &[f32],
        out_lc: &mut [f32],
    ) {
        let in_ptr = input_lc.as_ptr();
        let res_ptr = res_lc.as_ptr();
        let out_ptr = out_lc.as_mut_ptr();
        let w_ptr = pw_weight_ic_oc.as_ptr();
        let pb_ptr = pw_bias.as_ptr();
        let lnw_ptr = ln_weight.as_ptr();
        let lnb_ptr = ln_bias.as_ptr();

        if channels == 64 {
            let pb0 = _mm512_loadu_ps(pb_ptr);
            let pb1 = _mm512_loadu_ps(pb_ptr.add(16));
            let pb2 = _mm512_loadu_ps(pb_ptr.add(32));
            let pb3 = _mm512_loadu_ps(pb_ptr.add(48));
            let lnw0 = _mm512_loadu_ps(lnw_ptr);
            let lnw1 = _mm512_loadu_ps(lnw_ptr.add(16));
            let lnw2 = _mm512_loadu_ps(lnw_ptr.add(32));
            let lnw3 = _mm512_loadu_ps(lnw_ptr.add(48));
            let lnb0 = _mm512_loadu_ps(lnb_ptr);
            let lnb1 = _mm512_loadu_ps(lnb_ptr.add(16));
            let lnb2 = _mm512_loadu_ps(lnb_ptr.add(32));
            let lnb3 = _mm512_loadu_ps(lnb_ptr.add(48));

            let mut t = 0;
            // 6 time steps x 64 outputs (24 ZMM accumulators + 4 weight ZMMs + broadcasts -> fits in 32 ZMMs)
            while t + 6 <= len {
                let ir0 = in_ptr.add(t * 64);
                let ir1 = ir0.add(64);
                let ir2 = ir0.add(128);
                let ir3 = ir0.add(192);
                let ir4 = ir0.add(256);
                let ir5 = ir0.add(320);

                let mut a00 = pb0;
                let mut a01 = pb1;
                let mut a02 = pb2;
                let mut a03 = pb3;
                let mut a10 = pb0;
                let mut a11 = pb1;
                let mut a12 = pb2;
                let mut a13 = pb3;
                let mut a20 = pb0;
                let mut a21 = pb1;
                let mut a22 = pb2;
                let mut a23 = pb3;
                let mut a30 = pb0;
                let mut a31 = pb1;
                let mut a32 = pb2;
                let mut a33 = pb3;
                let mut a40 = pb0;
                let mut a41 = pb1;
                let mut a42 = pb2;
                let mut a43 = pb3;
                let mut a50 = pb0;
                let mut a51 = pb1;
                let mut a52 = pb2;
                let mut a53 = pb3;

                for ic in 0..64 {
                    let wr = w_ptr.add(ic * 64);
                    let w0 = _mm512_loadu_ps(wr);
                    let w1 = _mm512_loadu_ps(wr.add(16));
                    let w2 = _mm512_loadu_ps(wr.add(32));
                    let w3 = _mm512_loadu_ps(wr.add(48));

                    let x0 = _mm512_set1_ps(*ir0.add(ic));
                    a00 = _mm512_fmadd_ps(w0, x0, a00);
                    a01 = _mm512_fmadd_ps(w1, x0, a01);
                    a02 = _mm512_fmadd_ps(w2, x0, a02);
                    a03 = _mm512_fmadd_ps(w3, x0, a03);

                    let x1 = _mm512_set1_ps(*ir1.add(ic));
                    a10 = _mm512_fmadd_ps(w0, x1, a10);
                    a11 = _mm512_fmadd_ps(w1, x1, a11);
                    a12 = _mm512_fmadd_ps(w2, x1, a12);
                    a13 = _mm512_fmadd_ps(w3, x1, a13);

                    let x2 = _mm512_set1_ps(*ir2.add(ic));
                    a20 = _mm512_fmadd_ps(w0, x2, a20);
                    a21 = _mm512_fmadd_ps(w1, x2, a21);
                    a22 = _mm512_fmadd_ps(w2, x2, a22);
                    a23 = _mm512_fmadd_ps(w3, x2, a23);

                    let x3 = _mm512_set1_ps(*ir3.add(ic));
                    a30 = _mm512_fmadd_ps(w0, x3, a30);
                    a31 = _mm512_fmadd_ps(w1, x3, a31);
                    a32 = _mm512_fmadd_ps(w2, x3, a32);
                    a33 = _mm512_fmadd_ps(w3, x3, a33);

                    let x4 = _mm512_set1_ps(*ir4.add(ic));
                    a40 = _mm512_fmadd_ps(w0, x4, a40);
                    a41 = _mm512_fmadd_ps(w1, x4, a41);
                    a42 = _mm512_fmadd_ps(w2, x4, a42);
                    a43 = _mm512_fmadd_ps(w3, x4, a43);

                    let x5 = _mm512_set1_ps(*ir5.add(ic));
                    a50 = _mm512_fmadd_ps(w0, x5, a50);
                    a51 = _mm512_fmadd_ps(w1, x5, a51);
                    a52 = _mm512_fmadd_ps(w2, x5, a52);
                    a53 = _mm512_fmadd_ps(w3, x5, a53);
                }

                ln_add_silu_row_64(
                    a00,
                    a01,
                    a02,
                    a03,
                    lnw0,
                    lnw1,
                    lnw2,
                    lnw3,
                    lnb0,
                    lnb1,
                    lnb2,
                    lnb3,
                    eps,
                    res_ptr.add(t * 64),
                    out_ptr.add(t * 64),
                );
                ln_add_silu_row_64(
                    a10,
                    a11,
                    a12,
                    a13,
                    lnw0,
                    lnw1,
                    lnw2,
                    lnw3,
                    lnb0,
                    lnb1,
                    lnb2,
                    lnb3,
                    eps,
                    res_ptr.add((t + 1) * 64),
                    out_ptr.add((t + 1) * 64),
                );
                ln_add_silu_row_64(
                    a20,
                    a21,
                    a22,
                    a23,
                    lnw0,
                    lnw1,
                    lnw2,
                    lnw3,
                    lnb0,
                    lnb1,
                    lnb2,
                    lnb3,
                    eps,
                    res_ptr.add((t + 2) * 64),
                    out_ptr.add((t + 2) * 64),
                );
                ln_add_silu_row_64(
                    a30,
                    a31,
                    a32,
                    a33,
                    lnw0,
                    lnw1,
                    lnw2,
                    lnw3,
                    lnb0,
                    lnb1,
                    lnb2,
                    lnb3,
                    eps,
                    res_ptr.add((t + 3) * 64),
                    out_ptr.add((t + 3) * 64),
                );
                ln_add_silu_row_64(
                    a40,
                    a41,
                    a42,
                    a43,
                    lnw0,
                    lnw1,
                    lnw2,
                    lnw3,
                    lnb0,
                    lnb1,
                    lnb2,
                    lnb3,
                    eps,
                    res_ptr.add((t + 4) * 64),
                    out_ptr.add((t + 4) * 64),
                );
                ln_add_silu_row_64(
                    a50,
                    a51,
                    a52,
                    a53,
                    lnw0,
                    lnw1,
                    lnw2,
                    lnw3,
                    lnb0,
                    lnb1,
                    lnb2,
                    lnb3,
                    eps,
                    res_ptr.add((t + 5) * 64),
                    out_ptr.add((t + 5) * 64),
                );
                t += 6;
            }
            while t < len {
                let ir0 = in_ptr.add(t * 64);
                let mut a0 = pb0;
                let mut a1 = pb1;
                let mut a2 = pb2;
                let mut a3 = pb3;
                for ic in 0..64 {
                    let wr = w_ptr.add(ic * 64);
                    let x0 = _mm512_set1_ps(*ir0.add(ic));
                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(wr), x0, a0);
                    a1 = _mm512_fmadd_ps(_mm512_loadu_ps(wr.add(16)), x0, a1);
                    a2 = _mm512_fmadd_ps(_mm512_loadu_ps(wr.add(32)), x0, a2);
                    a3 = _mm512_fmadd_ps(_mm512_loadu_ps(wr.add(48)), x0, a3);
                }
                ln_add_silu_row_64(
                    a0,
                    a1,
                    a2,
                    a3,
                    lnw0,
                    lnw1,
                    lnw2,
                    lnw3,
                    lnb0,
                    lnb1,
                    lnb2,
                    lnb3,
                    eps,
                    res_ptr.add(t * 64),
                    out_ptr.add(t * 64),
                );
                t += 1;
            }
            return;
        }

        if channels == 32 {
            let pb0 = _mm512_loadu_ps(pb_ptr);
            let pb1 = _mm512_loadu_ps(pb_ptr.add(16));
            let lnw0 = _mm512_loadu_ps(lnw_ptr);
            let lnw1 = _mm512_loadu_ps(lnw_ptr.add(16));
            let lnb0 = _mm512_loadu_ps(lnb_ptr);
            let lnb1 = _mm512_loadu_ps(lnb_ptr.add(16));

            let mut t = 0;
            // 12 time steps x 32 outputs (24 ZMM accumulators + 2 weight ZMMs -> fits in 32 ZMMs)
            while t + 12 <= len {
                let ir0 = in_ptr.add(t * 32);
                let ir1 = ir0.add(32);
                let ir2 = ir0.add(64);
                let ir3 = ir0.add(96);
                let ir4 = ir0.add(128);
                let ir5 = ir0.add(160);
                let ir6 = ir0.add(192);
                let ir7 = ir0.add(224);
                let ir8 = ir0.add(256);
                let ir9 = ir0.add(288);
                let ir10 = ir0.add(320);
                let ir11 = ir0.add(352);

                let mut a00 = pb0;
                let mut a01 = pb1;
                let mut a10 = pb0;
                let mut a11 = pb1;
                let mut a20 = pb0;
                let mut a21 = pb1;
                let mut a30 = pb0;
                let mut a31 = pb1;
                let mut a40 = pb0;
                let mut a41 = pb1;
                let mut a50 = pb0;
                let mut a51 = pb1;
                let mut a60 = pb0;
                let mut a61 = pb1;
                let mut a70 = pb0;
                let mut a71 = pb1;
                let mut a80 = pb0;
                let mut a81 = pb1;
                let mut a90 = pb0;
                let mut a91 = pb1;
                let mut a100 = pb0;
                let mut a101 = pb1;
                let mut a110 = pb0;
                let mut a111 = pb1;

                for ic in 0..32 {
                    let wr = w_ptr.add(ic * 32);
                    let w0 = _mm512_loadu_ps(wr);
                    let w1 = _mm512_loadu_ps(wr.add(16));

                    let x0 = _mm512_set1_ps(*ir0.add(ic));
                    a00 = _mm512_fmadd_ps(w0, x0, a00);
                    a01 = _mm512_fmadd_ps(w1, x0, a01);
                    let x1 = _mm512_set1_ps(*ir1.add(ic));
                    a10 = _mm512_fmadd_ps(w0, x1, a10);
                    a11 = _mm512_fmadd_ps(w1, x1, a11);
                    let x2 = _mm512_set1_ps(*ir2.add(ic));
                    a20 = _mm512_fmadd_ps(w0, x2, a20);
                    a21 = _mm512_fmadd_ps(w1, x2, a21);
                    let x3 = _mm512_set1_ps(*ir3.add(ic));
                    a30 = _mm512_fmadd_ps(w0, x3, a30);
                    a31 = _mm512_fmadd_ps(w1, x3, a31);
                    let x4 = _mm512_set1_ps(*ir4.add(ic));
                    a40 = _mm512_fmadd_ps(w0, x4, a40);
                    a41 = _mm512_fmadd_ps(w1, x4, a41);
                    let x5 = _mm512_set1_ps(*ir5.add(ic));
                    a50 = _mm512_fmadd_ps(w0, x5, a50);
                    a51 = _mm512_fmadd_ps(w1, x5, a51);
                    let x6 = _mm512_set1_ps(*ir6.add(ic));
                    a60 = _mm512_fmadd_ps(w0, x6, a60);
                    a61 = _mm512_fmadd_ps(w1, x6, a61);
                    let x7 = _mm512_set1_ps(*ir7.add(ic));
                    a70 = _mm512_fmadd_ps(w0, x7, a70);
                    a71 = _mm512_fmadd_ps(w1, x7, a71);
                    let x8 = _mm512_set1_ps(*ir8.add(ic));
                    a80 = _mm512_fmadd_ps(w0, x8, a80);
                    a81 = _mm512_fmadd_ps(w1, x8, a81);
                    let x9 = _mm512_set1_ps(*ir9.add(ic));
                    a90 = _mm512_fmadd_ps(w0, x9, a90);
                    a91 = _mm512_fmadd_ps(w1, x9, a91);
                    let x10 = _mm512_set1_ps(*ir10.add(ic));
                    a100 = _mm512_fmadd_ps(w0, x10, a100);
                    a101 = _mm512_fmadd_ps(w1, x10, a101);
                    let x11 = _mm512_set1_ps(*ir11.add(ic));
                    a110 = _mm512_fmadd_ps(w0, x11, a110);
                    a111 = _mm512_fmadd_ps(w1, x11, a111);
                }

                ln_add_silu_row_32(
                    a00,
                    a01,
                    lnw0,
                    lnw1,
                    lnb0,
                    lnb1,
                    eps,
                    res_ptr.add(t * 32),
                    out_ptr.add(t * 32),
                );
                ln_add_silu_row_32(
                    a10,
                    a11,
                    lnw0,
                    lnw1,
                    lnb0,
                    lnb1,
                    eps,
                    res_ptr.add((t + 1) * 32),
                    out_ptr.add((t + 1) * 32),
                );
                ln_add_silu_row_32(
                    a20,
                    a21,
                    lnw0,
                    lnw1,
                    lnb0,
                    lnb1,
                    eps,
                    res_ptr.add((t + 2) * 32),
                    out_ptr.add((t + 2) * 32),
                );
                ln_add_silu_row_32(
                    a30,
                    a31,
                    lnw0,
                    lnw1,
                    lnb0,
                    lnb1,
                    eps,
                    res_ptr.add((t + 3) * 32),
                    out_ptr.add((t + 3) * 32),
                );
                ln_add_silu_row_32(
                    a40,
                    a41,
                    lnw0,
                    lnw1,
                    lnb0,
                    lnb1,
                    eps,
                    res_ptr.add((t + 4) * 32),
                    out_ptr.add((t + 4) * 32),
                );
                ln_add_silu_row_32(
                    a50,
                    a51,
                    lnw0,
                    lnw1,
                    lnb0,
                    lnb1,
                    eps,
                    res_ptr.add((t + 5) * 32),
                    out_ptr.add((t + 5) * 32),
                );
                ln_add_silu_row_32(
                    a60,
                    a61,
                    lnw0,
                    lnw1,
                    lnb0,
                    lnb1,
                    eps,
                    res_ptr.add((t + 6) * 32),
                    out_ptr.add((t + 6) * 32),
                );
                ln_add_silu_row_32(
                    a70,
                    a71,
                    lnw0,
                    lnw1,
                    lnb0,
                    lnb1,
                    eps,
                    res_ptr.add((t + 7) * 32),
                    out_ptr.add((t + 7) * 32),
                );
                ln_add_silu_row_32(
                    a80,
                    a81,
                    lnw0,
                    lnw1,
                    lnb0,
                    lnb1,
                    eps,
                    res_ptr.add((t + 8) * 32),
                    out_ptr.add((t + 8) * 32),
                );
                ln_add_silu_row_32(
                    a90,
                    a91,
                    lnw0,
                    lnw1,
                    lnb0,
                    lnb1,
                    eps,
                    res_ptr.add((t + 9) * 32),
                    out_ptr.add((t + 9) * 32),
                );
                ln_add_silu_row_32(
                    a100,
                    a101,
                    lnw0,
                    lnw1,
                    lnb0,
                    lnb1,
                    eps,
                    res_ptr.add((t + 10) * 32),
                    out_ptr.add((t + 10) * 32),
                );
                ln_add_silu_row_32(
                    a110,
                    a111,
                    lnw0,
                    lnw1,
                    lnb0,
                    lnb1,
                    eps,
                    res_ptr.add((t + 11) * 32),
                    out_ptr.add((t + 11) * 32),
                );
                t += 12;
            }
            while t + 4 <= len {
                let ir0 = in_ptr.add(t * 32);
                let ir1 = ir0.add(32);
                let ir2 = ir0.add(64);
                let ir3 = ir0.add(96);

                let mut a00 = pb0;
                let mut a01 = pb1;
                let mut a10 = pb0;
                let mut a11 = pb1;
                let mut a20 = pb0;
                let mut a21 = pb1;
                let mut a30 = pb0;
                let mut a31 = pb1;

                for ic in 0..32 {
                    let wr = w_ptr.add(ic * 32);
                    let w0 = _mm512_loadu_ps(wr);
                    let w1 = _mm512_loadu_ps(wr.add(16));

                    let x0 = _mm512_set1_ps(*ir0.add(ic));
                    let x1 = _mm512_set1_ps(*ir1.add(ic));
                    let x2 = _mm512_set1_ps(*ir2.add(ic));
                    let x3 = _mm512_set1_ps(*ir3.add(ic));

                    a00 = _mm512_fmadd_ps(w0, x0, a00);
                    a01 = _mm512_fmadd_ps(w1, x0, a01);
                    a10 = _mm512_fmadd_ps(w0, x1, a10);
                    a11 = _mm512_fmadd_ps(w1, x1, a11);
                    a20 = _mm512_fmadd_ps(w0, x2, a20);
                    a21 = _mm512_fmadd_ps(w1, x2, a21);
                    a30 = _mm512_fmadd_ps(w0, x3, a30);
                    a31 = _mm512_fmadd_ps(w1, x3, a31);
                }

                ln_add_silu_row_32(
                    a00,
                    a01,
                    lnw0,
                    lnw1,
                    lnb0,
                    lnb1,
                    eps,
                    res_ptr.add(t * 32),
                    out_ptr.add(t * 32),
                );
                ln_add_silu_row_32(
                    a10,
                    a11,
                    lnw0,
                    lnw1,
                    lnb0,
                    lnb1,
                    eps,
                    res_ptr.add((t + 1) * 32),
                    out_ptr.add((t + 1) * 32),
                );
                ln_add_silu_row_32(
                    a20,
                    a21,
                    lnw0,
                    lnw1,
                    lnb0,
                    lnb1,
                    eps,
                    res_ptr.add((t + 2) * 32),
                    out_ptr.add((t + 2) * 32),
                );
                ln_add_silu_row_32(
                    a30,
                    a31,
                    lnw0,
                    lnw1,
                    lnb0,
                    lnb1,
                    eps,
                    res_ptr.add((t + 3) * 32),
                    out_ptr.add((t + 3) * 32),
                );
                t += 4;
            }
            while t < len {
                let ir0 = in_ptr.add(t * 32);
                let mut a0 = pb0;
                let mut a1 = pb1;
                for ic in 0..32 {
                    let wr = w_ptr.add(ic * 32);
                    let x0 = _mm512_set1_ps(*ir0.add(ic));
                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(wr), x0, a0);
                    a1 = _mm512_fmadd_ps(_mm512_loadu_ps(wr.add(16)), x0, a1);
                }
                ln_add_silu_row_32(
                    a0,
                    a1,
                    lnw0,
                    lnw1,
                    lnb0,
                    lnb1,
                    eps,
                    res_ptr.add(t * 32),
                    out_ptr.add(t * 32),
                );
                t += 1;
            }
        }
    }

    #[allow(dead_code)]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn group_stats_lc(
        num_groups: usize,
        num_channels: usize,
        eps: f32,
        data_lc: &[f32],
        len: usize,
        means_64: &mut [f32; 64],
        inv_stds_64: &mut [f32; 64],
    ) {
        // Chunked f32 -> f64 reduction: accumulate 64 time steps in f32 (zero vcvtps2pd in inner loop!)
        // then flush to f64 accumulators for < 1e-6 precision even on huge len.
        let ptr = data_lc.as_ptr();
        let elems = (8 * len) as f64;
        let mut sums = [_mm512_setzero_pd(); 8];
        let mut t = 0;
        while t < len {
            let t_end = (t + 64).min(len);
            let mut s0 = _mm256_setzero_ps();
            let mut s1 = _mm256_setzero_ps();
            let mut s2 = _mm256_setzero_ps();
            let mut s3 = _mm256_setzero_ps();
            let mut s4 = _mm256_setzero_ps();
            let mut s5 = _mm256_setzero_ps();
            let mut s6 = _mm256_setzero_ps();
            let mut s7 = _mm256_setzero_ps();
            if num_groups == 8 {
                for tt in t..t_end {
                    let row = ptr.add(tt * 64);
                    s0 = _mm256_add_ps(s0, _mm256_loadu_ps(row));
                    s1 = _mm256_add_ps(s1, _mm256_loadu_ps(row.add(8)));
                    s2 = _mm256_add_ps(s2, _mm256_loadu_ps(row.add(16)));
                    s3 = _mm256_add_ps(s3, _mm256_loadu_ps(row.add(24)));
                    s4 = _mm256_add_ps(s4, _mm256_loadu_ps(row.add(32)));
                    s5 = _mm256_add_ps(s5, _mm256_loadu_ps(row.add(40)));
                    s6 = _mm256_add_ps(s6, _mm256_loadu_ps(row.add(48)));
                    s7 = _mm256_add_ps(s7, _mm256_loadu_ps(row.add(56)));
                }
                sums[0] = _mm512_add_pd(sums[0], _mm512_cvtps_pd(s0));
                sums[1] = _mm512_add_pd(sums[1], _mm512_cvtps_pd(s1));
                sums[2] = _mm512_add_pd(sums[2], _mm512_cvtps_pd(s2));
                sums[3] = _mm512_add_pd(sums[3], _mm512_cvtps_pd(s3));
                sums[4] = _mm512_add_pd(sums[4], _mm512_cvtps_pd(s4));
                sums[5] = _mm512_add_pd(sums[5], _mm512_cvtps_pd(s5));
                sums[6] = _mm512_add_pd(sums[6], _mm512_cvtps_pd(s6));
                sums[7] = _mm512_add_pd(sums[7], _mm512_cvtps_pd(s7));
            } else {
                for tt in t..t_end {
                    let row = ptr.add(tt * num_channels);
                    s0 = _mm256_add_ps(s0, _mm256_loadu_ps(row));
                    s1 = _mm256_add_ps(s1, _mm256_loadu_ps(row.add(8)));
                    s2 = _mm256_add_ps(s2, _mm256_loadu_ps(row.add(16)));
                    s3 = _mm256_add_ps(s3, _mm256_loadu_ps(row.add(24)));
                }
                sums[0] = _mm512_add_pd(sums[0], _mm512_cvtps_pd(s0));
                sums[1] = _mm512_add_pd(sums[1], _mm512_cvtps_pd(s1));
                sums[2] = _mm512_add_pd(sums[2], _mm512_cvtps_pd(s2));
                sums[3] = _mm512_add_pd(sums[3], _mm512_cvtps_pd(s3));
            }
            t = t_end;
        }
        let mut means_f32 = [0.0_f32; 8];
        for g in 0..num_groups {
            means_f32[g] = (_mm512_reduce_add_pd(sums[g]) / elems) as f32;
        }

        let mut vars = [_mm512_setzero_pd(); 8];
        let mut t = 0;
        if num_groups == 8 {
            let vm0 = _mm256_set1_ps(means_f32[0]);
            let vm1 = _mm256_set1_ps(means_f32[1]);
            let vm2 = _mm256_set1_ps(means_f32[2]);
            let vm3 = _mm256_set1_ps(means_f32[3]);
            let vm4 = _mm256_set1_ps(means_f32[4]);
            let vm5 = _mm256_set1_ps(means_f32[5]);
            let vm6 = _mm256_set1_ps(means_f32[6]);
            let vm7 = _mm256_set1_ps(means_f32[7]);
            while t < len {
                let t_end = (t + 64).min(len);
                let mut v0 = _mm256_setzero_ps();
                let mut v1 = _mm256_setzero_ps();
                let mut v2 = _mm256_setzero_ps();
                let mut v3 = _mm256_setzero_ps();
                let mut v4 = _mm256_setzero_ps();
                let mut v5 = _mm256_setzero_ps();
                let mut v6 = _mm256_setzero_ps();
                let mut v7 = _mm256_setzero_ps();
                for tt in t..t_end {
                    let row = ptr.add(tt * 64);
                    let d0 = _mm256_sub_ps(_mm256_loadu_ps(row), vm0);
                    let d1 = _mm256_sub_ps(_mm256_loadu_ps(row.add(8)), vm1);
                    let d2 = _mm256_sub_ps(_mm256_loadu_ps(row.add(16)), vm2);
                    let d3 = _mm256_sub_ps(_mm256_loadu_ps(row.add(24)), vm3);
                    let d4 = _mm256_sub_ps(_mm256_loadu_ps(row.add(32)), vm4);
                    let d5 = _mm256_sub_ps(_mm256_loadu_ps(row.add(40)), vm5);
                    let d6 = _mm256_sub_ps(_mm256_loadu_ps(row.add(48)), vm6);
                    let d7 = _mm256_sub_ps(_mm256_loadu_ps(row.add(56)), vm7);
                    v0 = _mm256_fmadd_ps(d0, d0, v0);
                    v1 = _mm256_fmadd_ps(d1, d1, v1);
                    v2 = _mm256_fmadd_ps(d2, d2, v2);
                    v3 = _mm256_fmadd_ps(d3, d3, v3);
                    v4 = _mm256_fmadd_ps(d4, d4, v4);
                    v5 = _mm256_fmadd_ps(d5, d5, v5);
                    v6 = _mm256_fmadd_ps(d6, d6, v6);
                    v7 = _mm256_fmadd_ps(d7, d7, v7);
                }
                vars[0] = _mm512_add_pd(vars[0], _mm512_cvtps_pd(v0));
                vars[1] = _mm512_add_pd(vars[1], _mm512_cvtps_pd(v1));
                vars[2] = _mm512_add_pd(vars[2], _mm512_cvtps_pd(v2));
                vars[3] = _mm512_add_pd(vars[3], _mm512_cvtps_pd(v3));
                vars[4] = _mm512_add_pd(vars[4], _mm512_cvtps_pd(v4));
                vars[5] = _mm512_add_pd(vars[5], _mm512_cvtps_pd(v5));
                vars[6] = _mm512_add_pd(vars[6], _mm512_cvtps_pd(v6));
                vars[7] = _mm512_add_pd(vars[7], _mm512_cvtps_pd(v7));
                t = t_end;
            }
        } else {
            let vm0 = _mm256_set1_ps(means_f32[0]);
            let vm1 = _mm256_set1_ps(means_f32[1]);
            let vm2 = _mm256_set1_ps(means_f32[2]);
            let vm3 = _mm256_set1_ps(means_f32[3]);
            while t < len {
                let t_end = (t + 64).min(len);
                let mut v0 = _mm256_setzero_ps();
                let mut v1 = _mm256_setzero_ps();
                let mut v2 = _mm256_setzero_ps();
                let mut v3 = _mm256_setzero_ps();
                for tt in t..t_end {
                    let row = ptr.add(tt * num_channels);
                    let d0 = _mm256_sub_ps(_mm256_loadu_ps(row), vm0);
                    let d1 = _mm256_sub_ps(_mm256_loadu_ps(row.add(8)), vm1);
                    let d2 = _mm256_sub_ps(_mm256_loadu_ps(row.add(16)), vm2);
                    let d3 = _mm256_sub_ps(_mm256_loadu_ps(row.add(24)), vm3);
                    v0 = _mm256_fmadd_ps(d0, d0, v0);
                    v1 = _mm256_fmadd_ps(d1, d1, v1);
                    v2 = _mm256_fmadd_ps(d2, d2, v2);
                    v3 = _mm256_fmadd_ps(d3, d3, v3);
                }
                vars[0] = _mm512_add_pd(vars[0], _mm512_cvtps_pd(v0));
                vars[1] = _mm512_add_pd(vars[1], _mm512_cvtps_pd(v1));
                vars[2] = _mm512_add_pd(vars[2], _mm512_cvtps_pd(v2));
                vars[3] = _mm512_add_pd(vars[3], _mm512_cvtps_pd(v3));
                t = t_end;
            }
        }
        for g in 0..num_groups {
            let var = _mm512_reduce_add_pd(vars[g]) / elems;
            let inv_std = (1.0 / (var + eps as f64).sqrt()) as f32;
            let m = means_f32[g];
            for k in 0..8 {
                means_64[g * 8 + k] = m;
                inv_stds_64[g * 8 + k] = inv_std;
            }
        }
    }

    #[allow(dead_code)]
    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn group_norm_lc_silu(
        num_groups: usize,
        num_channels: usize,
        eps: f32,
        weight: &[f32],
        bias: &[f32],
        data_lc: &mut [f32],
        len: usize,
    ) {
        if len == 0 {
            return;
        }
        let mut means = [0.0_f32; 64];
        let mut inv_stds = [0.0_f32; 64];
        group_stats_lc(
            num_groups,
            num_channels,
            eps,
            data_lc,
            len,
            &mut means,
            &mut inv_stds,
        );

        let ptr = data_lc.as_mut_ptr();
        let n_chunks = num_channels / 16;
        let mut vm = [_mm512_setzero_ps(); 4];
        let mut vs = [_mm512_setzero_ps(); 4];
        let mut vb = [_mm512_setzero_ps(); 4];
        for c in 0..n_chunks {
            let off = c * 16;
            vm[c] = _mm512_loadu_ps(means.as_ptr().add(off));
            vs[c] = _mm512_mul_ps(
                _mm512_loadu_ps(weight.as_ptr().add(off)),
                _mm512_loadu_ps(inv_stds.as_ptr().add(off)),
            );
            vb[c] = _mm512_loadu_ps(bias.as_ptr().add(off));
        }

        for t in 0..len {
            let row = ptr.add(t * num_channels);
            for c in 0..n_chunks {
                let off = c * 16;
                let x = _mm512_loadu_ps(row.add(off));
                let y = _mm512_fmadd_ps(_mm512_sub_ps(x, vm[c]), vs[c], vb[c]);
                _mm512_storeu_ps(row.add(off), silu_ps_512(y));
            }
        }
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn group_norm_lc_add_silu(
        num_groups: usize,
        num_channels: usize,
        eps: f32,
        weight: &[f32],
        bias: &[f32],
        data_lc: &mut [f32],
        res_lc: &[f32],
        len: usize,
    ) {
        if len == 0 {
            return;
        }
        let mut means = [0.0_f32; 64];
        let mut inv_stds = [0.0_f32; 64];
        group_stats_lc(
            num_groups,
            num_channels,
            eps,
            data_lc,
            len,
            &mut means,
            &mut inv_stds,
        );

        let ptr = data_lc.as_mut_ptr();
        let r_ptr = res_lc.as_ptr();
        let n_chunks = num_channels / 16;
        let mut vm = [_mm512_setzero_ps(); 4];
        let mut vs = [_mm512_setzero_ps(); 4];
        let mut vb = [_mm512_setzero_ps(); 4];
        for c in 0..n_chunks {
            let off = c * 16;
            vm[c] = _mm512_loadu_ps(means.as_ptr().add(off));
            vs[c] = _mm512_mul_ps(
                _mm512_loadu_ps(weight.as_ptr().add(off)),
                _mm512_loadu_ps(inv_stds.as_ptr().add(off)),
            );
            vb[c] = _mm512_loadu_ps(bias.as_ptr().add(off));
        }

        for t in 0..len {
            let row = ptr.add(t * num_channels);
            let r_row = r_ptr.add(t * num_channels);
            for c in 0..n_chunks {
                let off = c * 16;
                let x = _mm512_loadu_ps(row.add(off));
                let r = _mm512_loadu_ps(r_row.add(off));
                let y = _mm512_add_ps(_mm512_fmadd_ps(_mm512_sub_ps(x, vm[c]), vs[c], vb[c]), r);
                _mm512_storeu_ps(row.add(off), silu_ps_512(y));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::layers::NORM_EPS;

    #[test]
    fn transpose_cxl_to_lxc_supports_16_and_24() {
        for &in_c in &[16usize, 24usize] {
            for &len in &[0usize, 1, 7, 137] {
                let src: Vec<f32> = (0..in_c * len).map(|i| (i as f32) * 0.25 - 3.0).collect();
                let mut dst = vec![0.0_f32; in_c * len];
                transpose_cxl_to_lxc(in_c, &src, len, &mut dst);
                for c in 0..in_c {
                    for t in 0..len {
                        assert_eq!(dst[t * in_c + c], src[c * len + t]);
                    }
                }
            }
        }
    }

    #[test]
    fn layer_norm_lc_simd_matches_scalar_within_1e_5() {
        for &c in &[16usize, 32usize, 64usize] {
            for &len in &[0usize, 1, 7, 259, 513] {
                let w: Vec<f32> = (0..c).map(|i| 0.75 + (i as f32) * 0.013).collect();
                let b: Vec<f32> = (0..c).map(|i| -0.3 + (i as f32) * 0.007).collect();
                let input: Vec<f32> = (0..c * len)
                    .map(|i| ((i as f32) * 0.037).sin() * 3.0 + ((i / c) as f32) * 0.15)
                    .collect();
                let res: Vec<f32> = (0..c * len)
                    .map(|i| ((i as f32) * 0.023).cos() * 1.4 - 0.2)
                    .collect();

                let mut ref_silu = input.clone();
                scalar_lc::layer_norm_lc_silu(c, NORM_EPS, &w, &b, &mut ref_silu, len);

                let mut ref_add = input.clone();
                scalar_lc::layer_norm_lc_add_silu(c, NORM_EPS, &w, &b, &mut ref_add, &res, len);

                // Dispatched public entrypoints
                let mut got_silu = input.clone();
                layer_norm_lc_silu(c, NORM_EPS, &w, &b, &mut got_silu, len);
                let max_d = got_silu
                    .iter()
                    .zip(ref_silu.iter())
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_d < 1e-5,
                    "layer_norm_lc_silu C={c} len={len} max_diff={max_d}"
                );

                let mut got_add = input.clone();
                layer_norm_lc_add_silu(c, NORM_EPS, &w, &b, &mut got_add, &res, len);
                let max_da = got_add
                    .iter()
                    .zip(ref_add.iter())
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_da < 1e-5,
                    "layer_norm_lc_add_silu C={c} len={len} max_diff={max_da}"
                );

                // Explicitly test AVX2 backend when supported (even on AVX-512 hosts!)
                #[cfg(target_arch = "x86_64")]
                if has_avx2_fma() {
                    let mut avx2_silu = input.clone();
                    let mut avx2_add = input.clone();
                    unsafe {
                        avx2::layer_norm_lc_silu(c, NORM_EPS, &w, &b, &mut avx2_silu, len);
                        avx2::layer_norm_lc_add_silu(c, NORM_EPS, &w, &b, &mut avx2_add, &res, len);
                    }
                    let d2 = avx2_silu
                        .iter()
                        .zip(ref_silu.iter())
                        .map(|(x, y)| (x - y).abs())
                        .fold(0.0_f32, f32::max);
                    let d2a = avx2_add
                        .iter()
                        .zip(ref_add.iter())
                        .map(|(x, y)| (x - y).abs())
                        .fold(0.0_f32, f32::max);
                    assert!(
                        d2 < 1e-5,
                        "avx2 layer_norm_lc_silu C={c} len={len} diff={d2}"
                    );
                    assert!(
                        d2a < 1e-5,
                        "avx2 layer_norm_lc_add_silu C={c} len={len} diff={d2a}"
                    );
                }

                // Explicitly test AVX-512 backend when supported
                #[cfg(target_arch = "x86_64")]
                if has_avx512f_fma() && (c == 32 || c == 64) {
                    let mut avx512_silu = input.clone();
                    let mut avx512_add = input.clone();
                    unsafe {
                        avx512::layer_norm_lc_silu(c, NORM_EPS, &w, &b, &mut avx512_silu, len);
                        avx512::layer_norm_lc_add_silu(
                            c,
                            NORM_EPS,
                            &w,
                            &b,
                            &mut avx512_add,
                            &res,
                            len,
                        );
                    }
                    let d5 = avx512_silu
                        .iter()
                        .zip(ref_silu.iter())
                        .map(|(x, y)| (x - y).abs())
                        .fold(0.0_f32, f32::max);
                    let d5a = avx512_add
                        .iter()
                        .zip(ref_add.iter())
                        .map(|(x, y)| (x - y).abs())
                        .fold(0.0_f32, f32::max);
                    assert!(
                        d5 < 1e-5,
                        "avx512 layer_norm_lc_silu C={c} len={len} diff={d5}"
                    );
                    assert!(
                        d5a < 1e-5,
                        "avx512 layer_norm_lc_add_silu C={c} len={len} diff={d5a}"
                    );
                }
            }
        }
    }

    #[test]
    fn fused_dw_pw_ln_silu_matches_unfused_within_1e_5() {
        for &c in &[32_usize, 64] {
            for &len in &[1_usize, 7, 16, 41, 129] {
                let dw_w: Vec<f32> = (0..5 * c)
                    .map(|i| (((i * 19 + 5) % 41) as f32 - 20.0) * 0.05)
                    .collect();
                let pw_w: Vec<f32> = (0..c * c)
                    .map(|i| (((i * 23 + 7) % 47) as f32 - 23.0) * 0.04)
                    .collect();
                let pw_b: Vec<f32> = (0..c)
                    .map(|i| (((i * 11 + 3) % 19) as f32 - 9.0) * 0.05)
                    .collect();
                let ln_w: Vec<f32> = (0..c).map(|i| 0.7 + 0.01 * (i % 17) as f32).collect();
                let ln_b: Vec<f32> = (0..c).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
                let input: Vec<f32> = (0..len * c)
                    .map(|i| ((i * 29 + 1) % 53) as f32 * 0.1 - 2.5)
                    .collect();
                let res: Vec<f32> = (0..len * c)
                    .map(|i| ((i * 31 + 3) % 43) as f32 * 0.1 - 2.0)
                    .collect();

                for &dil in &[1_usize, 4] {
                    let pad = 2 * dil;
                    let mut ref_dw = vec![0.0_f32; len * c];
                    conv1d_dw_k5_lc(c, len, pad, dil, &dw_w, &input, &mut ref_dw);
                    layer_norm_lc_silu(c, NORM_EPS, &ln_w, &ln_b, &mut ref_dw, len);

                    let mut got_dw = vec![0.0_f32; len * c];
                    conv1d_dw_k5_ln_silu_lc(
                        c,
                        len,
                        pad,
                        dil,
                        &dw_w,
                        NORM_EPS,
                        &ln_w,
                        &ln_b,
                        &input,
                        &mut got_dw,
                    );
                    let max_d1 = got_dw
                        .iter()
                        .zip(ref_dw.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0_f32, f32::max);
                    assert!(
                        max_d1 < 1e-5,
                        "conv1d_dw_k5_ln_silu_lc C={c} len={len} dil={dil} diff={max_d1}"
                    );
                }

                let mut ref_pw = vec![0.0_f32; len * c];
                conv1d_pw_lc(c, c, len, &pw_w, &pw_b, &input, &mut ref_pw);
                layer_norm_lc_add_silu(c, NORM_EPS, &ln_w, &ln_b, &mut ref_pw, &res, len);

                let mut got_pw = vec![0.0_f32; len * c];
                conv1d_pw_ln_add_silu_lc(
                    c,
                    len,
                    &pw_w,
                    &pw_b,
                    NORM_EPS,
                    &ln_w,
                    &ln_b,
                    &input,
                    &res,
                    &mut got_pw,
                );
                let max_d2 = got_pw
                    .iter()
                    .zip(ref_pw.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_d2 < 1e-5,
                    "conv1d_pw_ln_add_silu_lc C={c} len={len} diff={max_d2}"
                );
            }
        }
    }
}
