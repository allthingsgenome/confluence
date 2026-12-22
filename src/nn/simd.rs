//! Portable SIMD neural kernels with runtime AVX2+FMA dispatch and scalar fallbacks.
//!
//! All public functions in this module are safe and dispatch at runtime on x86_64
//! (`is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")`) to
//! `#[target_feature(enable = "avx2,fma")]` micro-kernels, falling back to
//! identical scalar implementations on non-AVX2 targets or for parity tests.

#[cfg(target_arch = "x86_64")]
use std::sync::OnceLock;

#[inline]
pub fn has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static DETECTED: OnceLock<bool> = OnceLock::new();
        *DETECTED.get_or_init(|| {
            std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && a.len() >= 8 {
        // SAFETY: AVX2+FMA verified at runtime and `a.len() == b.len()`.
        return unsafe { avx2::dot_f32(a, b) };
    }
    scalar::dot_f32(a, b)
}

#[inline]
pub fn silu_inplace(xs: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && xs.len() >= 8 {
        // SAFETY: AVX2+FMA verified at runtime.
        unsafe { avx2::silu_inplace(xs) };
        return;
    }
    scalar::silu_inplace(xs);
}

#[inline]
pub fn sigmoid_into(xs: &[f32], out: &mut [f32]) {
    assert_eq!(xs.len(), out.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && xs.len() >= 8 {
        // SAFETY: AVX2+FMA verified at runtime and `xs.len() == out.len()`.
        unsafe { avx2::sigmoid_into(xs, out) };
        return;
    }
    scalar::sigmoid_into(xs, out);
}

#[inline]
pub fn add_inplace(dst: &mut [f32], src: &[f32]) {
    assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && dst.len() >= 8 {
        // SAFETY: AVX2+FMA verified at runtime and `dst.len() == src.len()`.
        unsafe { avx2::add_inplace(dst, src) };
        return;
    }
    scalar::add_inplace(dst, src);
}

pub fn conv1d_pointwise_into(
    in_c: usize,
    out_c: usize,
    len: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    input: &[f32],
    out: &mut [f32],
) {
    assert!(weight.len() >= out_c.checked_mul(in_c).expect("size overflow"));
    if let Some(b) = bias {
        assert!(b.len() >= out_c);
    }
    assert!(input.len() >= in_c.checked_mul(len).expect("size overflow"));
    assert!(out.len() >= out_c.checked_mul(len).expect("size overflow"));
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && len >= 8 {
        // SAFETY: AVX2+FMA verified at runtime and buffer lengths asserted above.
        unsafe { avx2::conv1d_pointwise_into(in_c, out_c, len, weight, bias, input, out) };
        return;
    }
    scalar::conv1d_pointwise_into(in_c, out_c, len, weight, bias, input, out);
}

#[allow(clippy::too_many_arguments)]
pub fn conv1d_depthwise_k5_into(
    channels: usize,
    in_len: usize,
    out_len: usize,
    padding: usize,
    dilation: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    input: &[f32],
    out: &mut [f32],
) {
    assert!(weight.len() >= channels.checked_mul(5).expect("size overflow"));
    if let Some(b) = bias {
        assert!(b.len() >= channels);
    }
    assert!(input.len() >= channels.checked_mul(in_len).expect("size overflow"));
    assert!(out.len() >= channels.checked_mul(out_len).expect("size overflow"));
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && out_len >= 8 {
        // SAFETY: AVX2+FMA verified at runtime and buffer lengths asserted above.
        unsafe {
            avx2::conv1d_depthwise_k5_into(
                channels, in_len, out_len, padding, dilation, weight, bias, input, out,
            )
        };
        return;
    }
    scalar::conv1d_depthwise_k5_into(
        channels, in_len, out_len, padding, dilation, weight, bias, input, out,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn conv1d_general_into(
    in_c: usize,
    out_c: usize,
    kernel_size: usize,
    padding: usize,
    dilation: usize,
    groups: usize,
    in_len: usize,
    out_len: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    input: &[f32],
    out: &mut [f32],
) {
    assert!(kernel_size >= 1, "kernel_size must be >= 1");
    assert!(groups > 0 && in_c.is_multiple_of(groups) && out_c.is_multiple_of(groups));
    let w_need = out_c
        .checked_mul(in_c / groups)
        .and_then(|v| v.checked_mul(kernel_size))
        .expect("size overflow");
    assert!(weight.len() >= w_need);
    if let Some(b) = bias {
        assert!(b.len() >= out_c);
    }
    assert!(input.len() >= in_c.checked_mul(in_len).expect("size overflow"));
    assert!(out.len() >= out_c.checked_mul(out_len).expect("size overflow"));
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && out_len >= 8 && groups == 1 && dilation == 1 {
        // SAFETY: AVX2+FMA verified at runtime and buffer lengths asserted above.
        unsafe {
            avx2::conv1d_dense_d1_into(
                in_c,
                out_c,
                kernel_size,
                padding,
                in_len,
                out_len,
                weight,
                bias,
                input,
                out,
            )
        };
        return;
    }
    scalar::conv1d_general_into(
        in_c,
        out_c,
        kernel_size,
        padding,
        dilation,
        groups,
        in_len,
        out_len,
        weight,
        bias,
        input,
        out,
    );
}

pub fn group_norm_inplace(
    num_groups: usize,
    num_channels: usize,
    eps: f32,
    weight: &[f32],
    bias: &[f32],
    data: &mut [f32],
    len: usize,
) {
    assert!(num_groups > 0 && num_channels.is_multiple_of(num_groups));
    assert!(weight.len() >= num_channels && bias.len() >= num_channels);
    assert!(data.len() >= num_channels.checked_mul(len).expect("size overflow"));
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && len >= 8 {
        // SAFETY: AVX2+FMA verified at runtime and buffer lengths asserted above.
        unsafe { avx2::group_norm_inplace(num_groups, num_channels, eps, weight, bias, data, len) };
        return;
    }
    scalar::group_norm_inplace(num_groups, num_channels, eps, weight, bias, data, len);
}

pub fn group_norm_inplace_silu(
    num_groups: usize,
    num_channels: usize,
    eps: f32,
    weight: &[f32],
    bias: &[f32],
    data: &mut [f32],
    len: usize,
) {
    assert!(num_groups > 0 && num_channels.is_multiple_of(num_groups));
    assert!(weight.len() >= num_channels && bias.len() >= num_channels);
    assert!(data.len() >= num_channels.checked_mul(len).expect("size overflow"));
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && len >= 8 {
        // SAFETY: AVX2+FMA verified at runtime and buffer lengths asserted above.
        unsafe {
            avx2::group_norm_inplace_silu(num_groups, num_channels, eps, weight, bias, data, len)
        };
        return;
    }
    scalar::group_norm_inplace_silu(num_groups, num_channels, eps, weight, bias, data, len);
}

#[allow(clippy::too_many_arguments)]
pub fn group_norm_inplace_add_silu(
    num_groups: usize,
    num_channels: usize,
    eps: f32,
    weight: &[f32],
    bias: &[f32],
    data: &mut [f32],
    residual: &[f32],
    len: usize,
) {
    assert!(num_groups > 0 && num_channels.is_multiple_of(num_groups));
    assert!(weight.len() >= num_channels && bias.len() >= num_channels);
    let need = num_channels.checked_mul(len).expect("size overflow");
    assert!(data.len() >= need && residual.len() >= need);
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && len >= 8 {
        // SAFETY: AVX2+FMA verified at runtime and buffer lengths asserted above.
        unsafe {
            avx2::group_norm_inplace_add_silu(
                num_groups,
                num_channels,
                eps,
                weight,
                bias,
                data,
                residual,
                len,
            )
        };
        return;
    }
    scalar::group_norm_inplace_add_silu(
        num_groups,
        num_channels,
        eps,
        weight,
        bias,
        data,
        residual,
        len,
    );
}

// ===========================================================================
// Scalar reference implementations (also used directly in parity tests)
// ===========================================================================

pub mod scalar {
    #[inline]
    pub fn silu(x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }

    #[inline]
    pub fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    #[inline]
    pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
        debug_assert_eq!(a.len(), b.len());
        let n = a.len();
        let chunks = n / 4;
        let mut s0 = 0.0_f32;
        let mut s1 = 0.0_f32;
        let mut s2 = 0.0_f32;
        let mut s3 = 0.0_f32;
        for i in 0..chunks {
            let base = i * 4;
            s0 += a[base] * b[base];
            s1 += a[base + 1] * b[base + 1];
            s2 += a[base + 2] * b[base + 2];
            s3 += a[base + 3] * b[base + 3];
        }
        let mut tail = 0.0_f32;
        for i in (chunks * 4)..n {
            tail += a[i] * b[i];
        }
        (s0 + s1) + (s2 + s3) + tail
    }

    #[inline]
    pub fn silu_inplace(xs: &mut [f32]) {
        for x in xs.iter_mut() {
            *x = silu(*x);
        }
    }

    #[inline]
    pub fn sigmoid_into(xs: &[f32], out: &mut [f32]) {
        debug_assert_eq!(xs.len(), out.len());
        for (dst, &x) in out.iter_mut().zip(xs.iter()) {
            *dst = sigmoid(x);
        }
    }

    #[inline]
    pub fn add_inplace(dst: &mut [f32], src: &[f32]) {
        debug_assert_eq!(dst.len(), src.len());
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d += s;
        }
    }

    pub fn conv1d_pointwise_into(
        in_c: usize,
        out_c: usize,
        len: usize,
        weight: &[f32],
        bias: Option<&[f32]>,
        input: &[f32],
        out: &mut [f32],
    ) {
        const PW_T_BLK: usize = 512;
        let oc_chunks = out_c / 4;
        let oc_rem_start = oc_chunks * 4;
        let ic_chunks = in_c / 4;
        let ic_rem_start = ic_chunks * 4;

        for oc_blk in 0..oc_chunks {
            let oc0 = oc_blk * 4;
            let out_blk = &mut out[oc0 * len..(oc0 + 4) * len];
            let (o0_all, rest) = out_blk.split_at_mut(len);
            let (o1_all, rest) = rest.split_at_mut(len);
            let (o2_all, o3_all) = rest.split_at_mut(len);

            let w0_row = &weight[oc0 * in_c..(oc0 + 1) * in_c];
            let w1_row = &weight[(oc0 + 1) * in_c..(oc0 + 2) * in_c];
            let w2_row = &weight[(oc0 + 2) * in_c..(oc0 + 3) * in_c];
            let w3_row = &weight[(oc0 + 3) * in_c..(oc0 + 4) * in_c];

            let (b0, b1, b2, b3) = match bias {
                Some(b) => (b[oc0], b[oc0 + 1], b[oc0 + 2], b[oc0 + 3]),
                None => (0.0, 0.0, 0.0, 0.0),
            };

            let mut t_start = 0;
            while t_start < len {
                let t_end = (t_start + PW_T_BLK).min(len);
                let t_len = t_end - t_start;
                let t4_end = (t_len / 4) * 4;

                let o0 = &mut o0_all[t_start..t_end];
                let o1 = &mut o1_all[t_start..t_end];
                let o2 = &mut o2_all[t_start..t_end];
                let o3 = &mut o3_all[t_start..t_end];

                let mut t = 0;
                while t < t4_end {
                    let mut acc0 = [b0; 4];
                    let mut acc1 = [b1; 4];
                    let mut acc2 = [b2; 4];
                    let mut acc3 = [b3; 4];
                    let pos = t_start + t;

                    for c_blk in 0..ic_chunks {
                        let ic0 = c_blk * 4;
                        let in0 = &input[ic0 * len + pos..ic0 * len + pos + 4];
                        let in1 = &input[(ic0 + 1) * len + pos..(ic0 + 1) * len + pos + 4];
                        let in2 = &input[(ic0 + 2) * len + pos..(ic0 + 2) * len + pos + 4];
                        let in3 = &input[(ic0 + 3) * len + pos..(ic0 + 3) * len + pos + 4];

                        let w00 = w0_row[ic0];
                        let w01 = w0_row[ic0 + 1];
                        let w02 = w0_row[ic0 + 2];
                        let w03 = w0_row[ic0 + 3];

                        let w10 = w1_row[ic0];
                        let w11 = w1_row[ic0 + 1];
                        let w12 = w1_row[ic0 + 2];
                        let w13 = w1_row[ic0 + 3];

                        let w20 = w2_row[ic0];
                        let w21 = w2_row[ic0 + 1];
                        let w22 = w2_row[ic0 + 2];
                        let w23 = w2_row[ic0 + 3];

                        let w30 = w3_row[ic0];
                        let w31 = w3_row[ic0 + 1];
                        let w32 = w3_row[ic0 + 2];
                        let w33 = w3_row[ic0 + 3];

                        for j in 0..4 {
                            let x0 = in0[j];
                            let x1 = in1[j];
                            let x2 = in2[j];
                            let x3 = in3[j];
                            acc0[j] += (w00 * x0 + w01 * x1) + (w02 * x2 + w03 * x3);
                            acc1[j] += (w10 * x0 + w11 * x1) + (w12 * x2 + w13 * x3);
                            acc2[j] += (w20 * x0 + w21 * x1) + (w22 * x2 + w23 * x3);
                            acc3[j] += (w30 * x0 + w31 * x1) + (w32 * x2 + w33 * x3);
                        }
                    }

                    for ic in ic_rem_start..in_c {
                        let in_r = &input[ic * len + pos..ic * len + pos + 4];
                        let w0 = w0_row[ic];
                        let w1 = w1_row[ic];
                        let w2 = w2_row[ic];
                        let w3 = w3_row[ic];
                        for j in 0..4 {
                            let x = in_r[j];
                            acc0[j] += w0 * x;
                            acc1[j] += w1 * x;
                            acc2[j] += w2 * x;
                            acc3[j] += w3 * x;
                        }
                    }

                    o0[t..t + 4].copy_from_slice(&acc0);
                    o1[t..t + 4].copy_from_slice(&acc1);
                    o2[t..t + 4].copy_from_slice(&acc2);
                    o3[t..t + 4].copy_from_slice(&acc3);
                    t += 4;
                }

                for tt in t4_end..t_len {
                    let mut a0 = b0;
                    let mut a1 = b1;
                    let mut a2 = b2;
                    let mut a3 = b3;
                    let pos = t_start + tt;
                    for c_blk in 0..ic_chunks {
                        let ic0 = c_blk * 4;
                        let x0 = input[ic0 * len + pos];
                        let x1 = input[(ic0 + 1) * len + pos];
                        let x2 = input[(ic0 + 2) * len + pos];
                        let x3 = input[(ic0 + 3) * len + pos];
                        a0 += (w0_row[ic0] * x0 + w0_row[ic0 + 1] * x1)
                            + (w0_row[ic0 + 2] * x2 + w0_row[ic0 + 3] * x3);
                        a1 += (w1_row[ic0] * x0 + w1_row[ic0 + 1] * x1)
                            + (w1_row[ic0 + 2] * x2 + w1_row[ic0 + 3] * x3);
                        a2 += (w2_row[ic0] * x0 + w2_row[ic0 + 1] * x1)
                            + (w2_row[ic0 + 2] * x2 + w2_row[ic0 + 3] * x3);
                        a3 += (w3_row[ic0] * x0 + w3_row[ic0 + 1] * x1)
                            + (w3_row[ic0 + 2] * x2 + w3_row[ic0 + 3] * x3);
                    }
                    for ic in ic_rem_start..in_c {
                        let x = input[ic * len + pos];
                        a0 += w0_row[ic] * x;
                        a1 += w1_row[ic] * x;
                        a2 += w2_row[ic] * x;
                        a3 += w3_row[ic] * x;
                    }
                    o0[tt] = a0;
                    o1[tt] = a1;
                    o2[tt] = a2;
                    o3[tt] = a3;
                }

                t_start = t_end;
            }
        }

        for oc in oc_rem_start..out_c {
            let init_val = bias.map_or(0.0, |b| b[oc]);
            let out_row = &mut out[oc * len..(oc + 1) * len];
            let w_row = &weight[oc * in_c..(oc + 1) * in_c];

            let mut t_start = 0;
            while t_start < len {
                let t_end = (t_start + PW_T_BLK).min(len);
                let t_len = t_end - t_start;
                let t4_end = (t_len / 4) * 4;
                let o = &mut out_row[t_start..t_end];

                let mut t = 0;
                while t < t4_end {
                    let mut acc = [init_val; 4];
                    let pos = t_start + t;
                    for c_blk in 0..ic_chunks {
                        let ic0 = c_blk * 4;
                        let w0 = w_row[ic0];
                        let w1 = w_row[ic0 + 1];
                        let w2 = w_row[ic0 + 2];
                        let w3 = w_row[ic0 + 3];
                        let in0 = &input[ic0 * len + pos..ic0 * len + pos + 4];
                        let in1 = &input[(ic0 + 1) * len + pos..(ic0 + 1) * len + pos + 4];
                        let in2 = &input[(ic0 + 2) * len + pos..(ic0 + 2) * len + pos + 4];
                        let in3 = &input[(ic0 + 3) * len + pos..(ic0 + 3) * len + pos + 4];
                        for j in 0..4 {
                            acc[j] += (w0 * in0[j] + w1 * in1[j]) + (w2 * in2[j] + w3 * in3[j]);
                        }
                    }
                    for ic in ic_rem_start..in_c {
                        let w = w_row[ic];
                        let in_r = &input[ic * len + pos..ic * len + pos + 4];
                        for j in 0..4 {
                            acc[j] += w * in_r[j];
                        }
                    }
                    o[t..t + 4].copy_from_slice(&acc);
                    t += 4;
                }

                for (dst, tt) in o[t4_end..t_len].iter_mut().zip(t4_end..t_len) {
                    let mut acc = init_val;
                    let pos = t_start + tt;
                    for c_blk in 0..ic_chunks {
                        let ic0 = c_blk * 4;
                        acc += (w_row[ic0] * input[ic0 * len + pos]
                            + w_row[ic0 + 1] * input[(ic0 + 1) * len + pos])
                            + (w_row[ic0 + 2] * input[(ic0 + 2) * len + pos]
                                + w_row[ic0 + 3] * input[(ic0 + 3) * len + pos]);
                    }
                    for ic in ic_rem_start..in_c {
                        acc += w_row[ic] * input[ic * len + pos];
                    }
                    *dst = acc;
                }

                t_start = t_end;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn conv1d_depthwise_k5_into(
        channels: usize,
        in_len: usize,
        out_len: usize,
        padding: usize,
        dilation: usize,
        weight: &[f32],
        bias: Option<&[f32]>,
        input: &[f32],
        out: &mut [f32],
    ) {
        let t_mid_start = padding.min(out_len);
        let t_mid_end = in_len
            .saturating_add(padding)
            .saturating_sub(4_usize.saturating_mul(dilation))
            .min(out_len)
            .max(t_mid_start);

        for c in 0..channels {
            let init_val = bias.map_or(0.0, |b| b[c]);
            let in_row = &input[c * in_len..(c + 1) * in_len];
            let out_row = &mut out[c * out_len..(c + 1) * out_len];
            let w_base = c * 5;
            let w0 = weight[w_base];
            let w1 = weight[w_base + 1];
            let w2 = weight[w_base + 2];
            let w3 = weight[w_base + 3];
            let w4 = weight[w_base + 4];
            let ws = [w0, w1, w2, w3, w4];

            if t_mid_start < t_mid_end {
                if t_mid_start > 0 {
                    let left = &mut out_row[0..t_mid_start];
                    left.fill(init_val);
                    for (k, &w) in ws.iter().enumerate() {
                        if w == 0.0 {
                            continue;
                        }
                        let offset = k * dilation;
                        let ts = padding.saturating_sub(offset).min(t_mid_start);
                        let te = (in_len + padding).saturating_sub(offset).min(t_mid_start);
                        if ts < te {
                            let in_s = ts + offset - padding;
                            let src = &in_row[in_s..in_s + (te - ts)];
                            let dst = &mut left[ts..te];
                            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                                *d += w * s;
                            }
                        }
                    }
                }

                let count = t_mid_end - t_mid_start;
                let in0 = t_mid_start - padding;
                let s0 = &in_row[in0..in0 + count];
                let s1 = &in_row[in0 + dilation..in0 + dilation + count];
                let s2 = &in_row[in0 + 2 * dilation..in0 + 2 * dilation + count];
                let s3 = &in_row[in0 + 3 * dilation..in0 + 3 * dilation + count];
                let s4 = &in_row[in0 + 4 * dilation..in0 + 4 * dilation + count];
                let dst = &mut out_row[t_mid_start..t_mid_end];
                for t in 0..count {
                    dst[t] = init_val
                        + ((w0 * s0[t] + w1 * s1[t]) + (w2 * s2[t] + w3 * s3[t]))
                        + w4 * s4[t];
                }

                if t_mid_end < out_len {
                    let right = &mut out_row[t_mid_end..out_len];
                    right.fill(init_val);
                    for (k, &w) in ws.iter().enumerate() {
                        if w == 0.0 {
                            continue;
                        }
                        let offset = k * dilation;
                        let ts = padding.saturating_sub(offset).max(t_mid_end).min(out_len);
                        let te = (in_len + padding).saturating_sub(offset).min(out_len);
                        if ts < te {
                            let in_s = ts + offset - padding;
                            let src = &in_row[in_s..in_s + (te - ts)];
                            let dst = &mut right[ts - t_mid_end..ts - t_mid_end + (te - ts)];
                            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                                *d += w * s;
                            }
                        }
                    }
                }
            } else {
                out_row.fill(init_val);
                for (k, &w) in ws.iter().enumerate() {
                    if w == 0.0 {
                        continue;
                    }
                    let offset = k * dilation;
                    let ts = padding.saturating_sub(offset);
                    let te = (in_len + padding).saturating_sub(offset).min(out_len);
                    if ts < te {
                        let in_s = ts + offset - padding;
                        let src = &in_row[in_s..in_s + (te - ts)];
                        let dst = &mut out_row[ts..te];
                        for (d, &s) in dst.iter_mut().zip(src.iter()) {
                            *d += w * s;
                        }
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn conv1d_general_into(
        in_c: usize,
        out_c: usize,
        kernel_size: usize,
        padding: usize,
        dilation: usize,
        groups: usize,
        in_len: usize,
        out_len: usize,
        weight: &[f32],
        bias: Option<&[f32]>,
        input: &[f32],
        out: &mut [f32],
    ) {
        const GEN_T_BLK: usize = 512;
        let ic_per_group = in_c / groups;
        let oc_per_group = out_c / groups;

        for g in 0..groups {
            let ic_base = g * ic_per_group;
            let oc_base = g * oc_per_group;
            for oc_local in 0..oc_per_group {
                let oc = oc_base + oc_local;
                let init_val = bias.map_or(0.0, |b| b[oc]);
                let out_row = &mut out[oc * out_len..(oc + 1) * out_len];

                let mut blk_start = 0;
                while blk_start < out_len {
                    let blk_end = (blk_start + GEN_T_BLK).min(out_len);
                    let out_tile = &mut out_row[blk_start..blk_end];
                    out_tile.fill(init_val);

                    for ic_local in 0..ic_per_group {
                        let ic = ic_base + ic_local;
                        let in_row = &input[ic * in_len..(ic + 1) * in_len];
                        let w_base = (oc * ic_per_group + ic_local) * kernel_size;

                        for k in 0..kernel_size {
                            let w = weight[w_base + k];
                            if w == 0.0 {
                                continue;
                            }
                            let offset = k * dilation;
                            let t_start = padding.saturating_sub(offset).max(blk_start);
                            let t_end = (in_len + padding).saturating_sub(offset).min(blk_end);
                            if t_start >= t_end {
                                continue;
                            }
                            let in_start = t_start + offset - padding;
                            let count = t_end - t_start;
                            let src = &in_row[in_start..in_start + count];
                            let dst = &mut out_tile[t_start - blk_start..t_end - blk_start];
                            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                                *d += w * s;
                            }
                        }
                    }

                    blk_start = blk_end;
                }
            }
        }
    }

    pub fn group_norm_inplace(
        num_groups: usize,
        num_channels: usize,
        eps: f32,
        weight: &[f32],
        bias: &[f32],
        data: &mut [f32],
        len: usize,
    ) {
        if len == 0 {
            return;
        }
        let c_per_g = num_channels / num_groups;
        let group_elems = (c_per_g * len) as f64;
        let group_span = c_per_g * len;

        for g in 0..num_groups {
            let start = g * group_span;
            let group_slice = &mut data[start..start + group_span];

            let mut sum = 0.0_f64;
            for &v in group_slice.iter() {
                sum += v as f64;
            }
            let mean = sum / group_elems;

            let mut var_sum = 0.0_f64;
            for &v in group_slice.iter() {
                let d = (v as f64) - mean;
                var_sum += d * d;
            }
            let var = var_sum / group_elems;
            let inv_std = (1.0 / (var + (eps as f64)).sqrt()) as f32;
            let mean_f32 = mean as f32;

            for c_local in 0..c_per_g {
                let c = g * c_per_g + c_local;
                let scale = weight[c] * inv_std;
                let beta = bias[c];
                let ch_slice = &mut group_slice[c_local * len..(c_local + 1) * len];
                for x in ch_slice.iter_mut() {
                    *x = (*x - mean_f32) * scale + beta;
                }
            }
        }
    }

    pub fn group_norm_inplace_silu(
        num_groups: usize,
        num_channels: usize,
        eps: f32,
        weight: &[f32],
        bias: &[f32],
        data: &mut [f32],
        len: usize,
    ) {
        if len == 0 {
            return;
        }
        let c_per_g = num_channels / num_groups;
        let group_elems = (c_per_g * len) as f64;
        let group_span = c_per_g * len;

        for g in 0..num_groups {
            let start = g * group_span;
            let group_slice = &mut data[start..start + group_span];

            let mut sum = 0.0_f64;
            for &v in group_slice.iter() {
                sum += v as f64;
            }
            let mean = sum / group_elems;

            let mut var_sum = 0.0_f64;
            for &v in group_slice.iter() {
                let d = (v as f64) - mean;
                var_sum += d * d;
            }
            let var = var_sum / group_elems;
            let inv_std = (1.0 / (var + (eps as f64)).sqrt()) as f32;
            let mean_f32 = mean as f32;

            for c_local in 0..c_per_g {
                let c = g * c_per_g + c_local;
                let scale = weight[c] * inv_std;
                let beta = bias[c];
                let ch_slice = &mut group_slice[c_local * len..(c_local + 1) * len];
                for x in ch_slice.iter_mut() {
                    *x = silu((*x - mean_f32) * scale + beta);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn group_norm_inplace_add_silu(
        num_groups: usize,
        num_channels: usize,
        eps: f32,
        weight: &[f32],
        bias: &[f32],
        data: &mut [f32],
        residual: &[f32],
        len: usize,
    ) {
        if len == 0 {
            return;
        }
        let c_per_g = num_channels / num_groups;
        let group_elems = (c_per_g * len) as f64;
        let group_span = c_per_g * len;

        for g in 0..num_groups {
            let start = g * group_span;
            let group_slice = &mut data[start..start + group_span];
            let res_group = &residual[start..start + group_span];

            let mut sum = 0.0_f64;
            for &v in group_slice.iter() {
                sum += v as f64;
            }
            let mean = sum / group_elems;

            let mut var_sum = 0.0_f64;
            for &v in group_slice.iter() {
                let d = (v as f64) - mean;
                var_sum += d * d;
            }
            let var = var_sum / group_elems;
            let inv_std = (1.0 / (var + (eps as f64)).sqrt()) as f32;
            let mean_f32 = mean as f32;

            for c_local in 0..c_per_g {
                let c = g * c_per_g + c_local;
                let scale = weight[c] * inv_std;
                let beta = bias[c];
                let ch_slice = &mut group_slice[c_local * len..(c_local + 1) * len];
                let res_slice = &res_group[c_local * len..(c_local + 1) * len];
                for (x, &r) in ch_slice.iter_mut().zip(res_slice.iter()) {
                    *x = silu(((*x - mean_f32) * scale + beta) + r);
                }
            }
        }
    }
}

// ===========================================================================
// AVX2 + FMA x86_64 Micro-Kernels
// ===========================================================================

#[cfg(target_arch = "x86_64")]
pub mod avx2 {
    use super::scalar;
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn hsum_ps(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps::<1>(v);
        let lo = _mm256_castps256_ps128(v);
        let sum128 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(sum128);
        let sums = _mm_add_ps(sum128, shuf);
        let shuf2 = _mm_movehl_ps(sums, sums);
        let res = _mm_add_ss(sums, shuf2);
        _mm_cvtss_f32(res)
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn hsum_pd(v: __m256d) -> f64 {
        let hi = _mm256_extractf128_pd::<1>(v);
        let lo = _mm256_castpd256_pd128(v);
        let sum128 = _mm_add_pd(lo, hi);
        let shuf = _mm_unpackhi_pd(sum128, sum128);
        let res = _mm_add_sd(sum128, shuf);
        _mm_cvtsd_f64(res)
    }

    /// Vectorized `exp(x)` on 8 `f32` lanes using Cody-Waite reduction and a degree-6
    /// Taylor polynomial on `[-ln(2)/2, ln(2)/2]`, giving `< 2e-7` relative error.
    ///
    /// # Safety
    /// Caller must ensure the CPU supports `avx2` and `fma`.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn fast_exp_ps(x: __m256) -> __m256 {
        let clamp_hi = _mm256_set1_ps(88.0);
        let clamp_lo = _mm256_set1_ps(-88.0);
        let xc = _mm256_max_ps(_mm256_min_ps(x, clamp_hi), clamp_lo);

        let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
        #[allow(clippy::excessive_precision)]
        let ln2_hi = _mm256_set1_ps(0.693145751953125_f32);
        #[allow(clippy::excessive_precision)]
        let ln2_lo = _mm256_set1_ps(1.4286068203094172e-6_f32);

        let k = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
            _mm256_mul_ps(xc, log2e),
        );
        // r = xc - k * ln2_hi - k * ln2_lo
        let r = _mm256_fnmadd_ps(k, ln2_lo, _mm256_fnmadd_ps(k, ln2_hi, xc));

        let c6 = _mm256_set1_ps(1.0 / 720.0);
        let c5 = _mm256_set1_ps(1.0 / 120.0);
        let c4 = _mm256_set1_ps(1.0 / 24.0);
        let c3 = _mm256_set1_ps(1.0 / 6.0);
        let c2 = _mm256_set1_ps(0.5);
        let one = _mm256_set1_ps(1.0);

        let mut p = _mm256_fmadd_ps(c6, r, c5);
        p = _mm256_fmadd_ps(p, r, c4);
        p = _mm256_fmadd_ps(p, r, c3);
        p = _mm256_fmadd_ps(p, r, c2);
        p = _mm256_fmadd_ps(p, r, one);
        p = _mm256_fmadd_ps(p, r, one);

        let ki = _mm256_cvtps_epi32(k);
        let bias = _mm256_set1_epi32(127);
        let pow2k = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(ki, bias)));
        _mm256_mul_ps(p, pow2k)
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn silu_ps(x: __m256) -> __m256 {
        let neg_x = _mm256_sub_ps(_mm256_setzero_ps(), x);
        let e = fast_exp_ps(neg_x);
        let denom = _mm256_add_ps(_mm256_set1_ps(1.0), e);
        _mm256_div_ps(x, denom)
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn sigmoid_ps(x: __m256) -> __m256 {
        let neg_x = _mm256_sub_ps(_mm256_setzero_ps(), x);
        let e = fast_exp_ps(neg_x);
        let one = _mm256_set1_ps(1.0);
        let denom = _mm256_add_ps(one, e);
        _mm256_div_ps(one, denom)
    }

    /// # Safety
    /// Caller must ensure `avx2`+`fma` and `a.len() == b.len()`.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len();
        let pa = a.as_ptr();
        let pb = b.as_ptr();
        let mut s0 = _mm256_setzero_ps();
        let mut s1 = _mm256_setzero_ps();
        let mut i = 0;
        while i + 16 <= n {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), s0);
            s1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(pa.add(i + 8)),
                _mm256_loadu_ps(pb.add(i + 8)),
                s1,
            );
            i += 16;
        }
        if i + 8 <= n {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), s0);
            i += 8;
        }
        let mut total = hsum_ps(_mm256_add_ps(s0, s1));
        while i < n {
            total += *pa.add(i) * *pb.add(i);
            i += 1;
        }
        total
    }

    /// # Safety
    /// Caller must ensure `avx2`+`fma`.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn silu_inplace(xs: &mut [f32]) {
        let n = xs.len();
        let ptr = xs.as_mut_ptr();
        let mut i = 0;
        while i + 8 <= n {
            let v = _mm256_loadu_ps(ptr.add(i));
            _mm256_storeu_ps(ptr.add(i), silu_ps(v));
            i += 8;
        }
        while i < n {
            *ptr.add(i) = scalar::silu(*ptr.add(i));
            i += 1;
        }
    }

    /// # Safety
    /// Caller must ensure `avx2`+`fma` and `xs.len() == out.len()`.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn sigmoid_into(xs: &[f32], out: &mut [f32]) {
        let n = xs.len();
        let px = xs.as_ptr();
        let po = out.as_mut_ptr();
        let mut i = 0;
        while i + 8 <= n {
            let v = _mm256_loadu_ps(px.add(i));
            _mm256_storeu_ps(po.add(i), sigmoid_ps(v));
            i += 8;
        }
        while i < n {
            *po.add(i) = scalar::sigmoid(*px.add(i));
            i += 1;
        }
    }

    /// # Safety
    /// Caller must ensure `avx2`+`fma` and `dst.len() == src.len()`.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn add_inplace(dst: &mut [f32], src: &[f32]) {
        let n = dst.len();
        let pd = dst.as_mut_ptr();
        let ps = src.as_ptr();
        let mut i = 0;
        while i + 16 <= n {
            let d0 = _mm256_loadu_ps(pd.add(i));
            let s0 = _mm256_loadu_ps(ps.add(i));
            let d1 = _mm256_loadu_ps(pd.add(i + 8));
            let s1 = _mm256_loadu_ps(ps.add(i + 8));
            _mm256_storeu_ps(pd.add(i), _mm256_add_ps(d0, s0));
            _mm256_storeu_ps(pd.add(i + 8), _mm256_add_ps(d1, s1));
            i += 16;
        }
        while i + 8 <= n {
            let d0 = _mm256_loadu_ps(pd.add(i));
            let s0 = _mm256_loadu_ps(ps.add(i));
            _mm256_storeu_ps(pd.add(i), _mm256_add_ps(d0, s0));
            i += 8;
        }
        while i < n {
            *pd.add(i) += *ps.add(i);
            i += 1;
        }
    }

    /// AVX2+FMA 8x8 register-blocked 1x1 pointwise convolution:
    /// Holds 8 output channels x 8 contiguous `t` positions (`8` `ymm` accumulators)
    /// across all `in_c`, loading each input vector once and broadcasting `w[oc, ic]`.
    ///
    /// # Safety
    /// Caller must ensure `avx2`+`fma` and valid buffer lengths for `(in_c, out_c, len)`.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn conv1d_pointwise_into(
        in_c: usize,
        out_c: usize,
        len: usize,
        weight: &[f32],
        bias: Option<&[f32]>,
        input: &[f32],
        out: &mut [f32],
    ) {
        const PW_T_BLK: usize = 512;
        let in_ptr = input.as_ptr();
        let out_ptr = out.as_mut_ptr();
        let w_ptr = weight.as_ptr();

        let mut oc = 0;

        // 8 output channels x 8 contiguous time positions
        while oc + 8 <= out_c {
            let (b0, b1, b2, b3, b4, b5, b6, b7) = match bias {
                Some(b) => (
                    b[oc],
                    b[oc + 1],
                    b[oc + 2],
                    b[oc + 3],
                    b[oc + 4],
                    b[oc + 5],
                    b[oc + 6],
                    b[oc + 7],
                ),
                None => (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            };
            let vb0 = _mm256_set1_ps(b0);
            let vb1 = _mm256_set1_ps(b1);
            let vb2 = _mm256_set1_ps(b2);
            let vb3 = _mm256_set1_ps(b3);
            let vb4 = _mm256_set1_ps(b4);
            let vb5 = _mm256_set1_ps(b5);
            let vb6 = _mm256_set1_ps(b6);
            let vb7 = _mm256_set1_ps(b7);

            let wr0 = w_ptr.add(oc * in_c);
            let wr1 = w_ptr.add((oc + 1) * in_c);
            let wr2 = w_ptr.add((oc + 2) * in_c);
            let wr3 = w_ptr.add((oc + 3) * in_c);
            let wr4 = w_ptr.add((oc + 4) * in_c);
            let wr5 = w_ptr.add((oc + 5) * in_c);
            let wr6 = w_ptr.add((oc + 6) * in_c);
            let wr7 = w_ptr.add((oc + 7) * in_c);

            let or0 = out_ptr.add(oc * len);
            let or1 = out_ptr.add((oc + 1) * len);
            let or2 = out_ptr.add((oc + 2) * len);
            let or3 = out_ptr.add((oc + 3) * len);
            let or4 = out_ptr.add((oc + 4) * len);
            let or5 = out_ptr.add((oc + 5) * len);
            let or6 = out_ptr.add((oc + 6) * len);
            let or7 = out_ptr.add((oc + 7) * len);

            let mut t_start = 0;
            while t_start < len {
                let t_end = (t_start + PW_T_BLK).min(len);
                let mut pos = t_start;

                while pos + 8 <= t_end {
                    let mut a0 = vb0;
                    let mut a1 = vb1;
                    let mut a2 = vb2;
                    let mut a3 = vb3;
                    let mut a4 = vb4;
                    let mut a5 = vb5;
                    let mut a6 = vb6;
                    let mut a7 = vb7;

                    let mut ic = 0;
                    while ic + 2 <= in_c {
                        let x0 = _mm256_loadu_ps(in_ptr.add(ic * len + pos));
                        let x1 = _mm256_loadu_ps(in_ptr.add((ic + 1) * len + pos));

                        a0 = _mm256_fmadd_ps(_mm256_set1_ps(*wr0.add(ic)), x0, a0);
                        a1 = _mm256_fmadd_ps(_mm256_set1_ps(*wr1.add(ic)), x0, a1);
                        a2 = _mm256_fmadd_ps(_mm256_set1_ps(*wr2.add(ic)), x0, a2);
                        a3 = _mm256_fmadd_ps(_mm256_set1_ps(*wr3.add(ic)), x0, a3);
                        a4 = _mm256_fmadd_ps(_mm256_set1_ps(*wr4.add(ic)), x0, a4);
                        a5 = _mm256_fmadd_ps(_mm256_set1_ps(*wr5.add(ic)), x0, a5);
                        a6 = _mm256_fmadd_ps(_mm256_set1_ps(*wr6.add(ic)), x0, a6);
                        a7 = _mm256_fmadd_ps(_mm256_set1_ps(*wr7.add(ic)), x0, a7);

                        a0 = _mm256_fmadd_ps(_mm256_set1_ps(*wr0.add(ic + 1)), x1, a0);
                        a1 = _mm256_fmadd_ps(_mm256_set1_ps(*wr1.add(ic + 1)), x1, a1);
                        a2 = _mm256_fmadd_ps(_mm256_set1_ps(*wr2.add(ic + 1)), x1, a2);
                        a3 = _mm256_fmadd_ps(_mm256_set1_ps(*wr3.add(ic + 1)), x1, a3);
                        a4 = _mm256_fmadd_ps(_mm256_set1_ps(*wr4.add(ic + 1)), x1, a4);
                        a5 = _mm256_fmadd_ps(_mm256_set1_ps(*wr5.add(ic + 1)), x1, a5);
                        a6 = _mm256_fmadd_ps(_mm256_set1_ps(*wr6.add(ic + 1)), x1, a6);
                        a7 = _mm256_fmadd_ps(_mm256_set1_ps(*wr7.add(ic + 1)), x1, a7);

                        ic += 2;
                    }
                    if ic < in_c {
                        let x0 = _mm256_loadu_ps(in_ptr.add(ic * len + pos));
                        a0 = _mm256_fmadd_ps(_mm256_set1_ps(*wr0.add(ic)), x0, a0);
                        a1 = _mm256_fmadd_ps(_mm256_set1_ps(*wr1.add(ic)), x0, a1);
                        a2 = _mm256_fmadd_ps(_mm256_set1_ps(*wr2.add(ic)), x0, a2);
                        a3 = _mm256_fmadd_ps(_mm256_set1_ps(*wr3.add(ic)), x0, a3);
                        a4 = _mm256_fmadd_ps(_mm256_set1_ps(*wr4.add(ic)), x0, a4);
                        a5 = _mm256_fmadd_ps(_mm256_set1_ps(*wr5.add(ic)), x0, a5);
                        a6 = _mm256_fmadd_ps(_mm256_set1_ps(*wr6.add(ic)), x0, a6);
                        a7 = _mm256_fmadd_ps(_mm256_set1_ps(*wr7.add(ic)), x0, a7);
                    }

                    _mm256_storeu_ps(or0.add(pos), a0);
                    _mm256_storeu_ps(or1.add(pos), a1);
                    _mm256_storeu_ps(or2.add(pos), a2);
                    _mm256_storeu_ps(or3.add(pos), a3);
                    _mm256_storeu_ps(or4.add(pos), a4);
                    _mm256_storeu_ps(or5.add(pos), a5);
                    _mm256_storeu_ps(or6.add(pos), a6);
                    _mm256_storeu_ps(or7.add(pos), a7);
                    pos += 8;
                }

                // Scalar tail 0..7
                while pos < t_end {
                    let mut s0 = b0;
                    let mut s1 = b1;
                    let mut s2 = b2;
                    let mut s3 = b3;
                    let mut s4 = b4;
                    let mut s5 = b5;
                    let mut s6 = b6;
                    let mut s7 = b7;
                    for ic in 0..in_c {
                        let x = *in_ptr.add(ic * len + pos);
                        s0 += *wr0.add(ic) * x;
                        s1 += *wr1.add(ic) * x;
                        s2 += *wr2.add(ic) * x;
                        s3 += *wr3.add(ic) * x;
                        s4 += *wr4.add(ic) * x;
                        s5 += *wr5.add(ic) * x;
                        s6 += *wr6.add(ic) * x;
                        s7 += *wr7.add(ic) * x;
                    }
                    *or0.add(pos) = s0;
                    *or1.add(pos) = s1;
                    *or2.add(pos) = s2;
                    *or3.add(pos) = s3;
                    *or4.add(pos) = s4;
                    *or5.add(pos) = s5;
                    *or6.add(pos) = s6;
                    *or7.add(pos) = s7;
                    pos += 1;
                }

                t_start = t_end;
            }

            oc += 8;
        }

        // Optional 4-oc block (e.g. coarse.head_state with out_c = 4)
        if oc + 4 <= out_c {
            let (b0, b1, b2, b3) = match bias {
                Some(b) => (b[oc], b[oc + 1], b[oc + 2], b[oc + 3]),
                None => (0.0, 0.0, 0.0, 0.0),
            };
            let vb0 = _mm256_set1_ps(b0);
            let vb1 = _mm256_set1_ps(b1);
            let vb2 = _mm256_set1_ps(b2);
            let vb3 = _mm256_set1_ps(b3);

            let wr0 = w_ptr.add(oc * in_c);
            let wr1 = w_ptr.add((oc + 1) * in_c);
            let wr2 = w_ptr.add((oc + 2) * in_c);
            let wr3 = w_ptr.add((oc + 3) * in_c);

            let or0 = out_ptr.add(oc * len);
            let or1 = out_ptr.add((oc + 1) * len);
            let or2 = out_ptr.add((oc + 2) * len);
            let or3 = out_ptr.add((oc + 3) * len);

            let mut t_start = 0;
            while t_start < len {
                let t_end = (t_start + PW_T_BLK).min(len);
                let mut pos = t_start;
                while pos + 8 <= t_end {
                    let mut a0 = vb0;
                    let mut a1 = vb1;
                    let mut a2 = vb2;
                    let mut a3 = vb3;
                    for ic in 0..in_c {
                        let x = _mm256_loadu_ps(in_ptr.add(ic * len + pos));
                        a0 = _mm256_fmadd_ps(_mm256_set1_ps(*wr0.add(ic)), x, a0);
                        a1 = _mm256_fmadd_ps(_mm256_set1_ps(*wr1.add(ic)), x, a1);
                        a2 = _mm256_fmadd_ps(_mm256_set1_ps(*wr2.add(ic)), x, a2);
                        a3 = _mm256_fmadd_ps(_mm256_set1_ps(*wr3.add(ic)), x, a3);
                    }
                    _mm256_storeu_ps(or0.add(pos), a0);
                    _mm256_storeu_ps(or1.add(pos), a1);
                    _mm256_storeu_ps(or2.add(pos), a2);
                    _mm256_storeu_ps(or3.add(pos), a3);
                    pos += 8;
                }
                while pos < t_end {
                    let mut s0 = b0;
                    let mut s1 = b1;
                    let mut s2 = b2;
                    let mut s3 = b3;
                    for ic in 0..in_c {
                        let x = *in_ptr.add(ic * len + pos);
                        s0 += *wr0.add(ic) * x;
                        s1 += *wr1.add(ic) * x;
                        s2 += *wr2.add(ic) * x;
                        s3 += *wr3.add(ic) * x;
                    }
                    *or0.add(pos) = s0;
                    *or1.add(pos) = s1;
                    *or2.add(pos) = s2;
                    *or3.add(pos) = s3;
                    pos += 1;
                }
                t_start = t_end;
            }
            oc += 4;
        }

        // Remaining 0..3 output channels (e.g. head_tss=1, fine.head=3)
        while oc < out_c {
            let init_val = bias.map_or(0.0, |b| b[oc]);
            let vinit = _mm256_set1_ps(init_val);
            let wr = w_ptr.add(oc * in_c);
            let or = out_ptr.add(oc * len);

            let mut t_start = 0;
            while t_start < len {
                let t_end = (t_start + PW_T_BLK).min(len);
                let mut pos = t_start;
                while pos + 8 <= t_end {
                    let mut a0 = vinit;
                    let mut a1 = _mm256_setzero_ps();
                    let mut ic = 0;
                    while ic + 4 <= in_c {
                        let x0 = _mm256_loadu_ps(in_ptr.add(ic * len + pos));
                        let x1 = _mm256_loadu_ps(in_ptr.add((ic + 1) * len + pos));
                        let x2 = _mm256_loadu_ps(in_ptr.add((ic + 2) * len + pos));
                        let x3 = _mm256_loadu_ps(in_ptr.add((ic + 3) * len + pos));
                        a0 = _mm256_fmadd_ps(_mm256_set1_ps(*wr.add(ic)), x0, a0);
                        a1 = _mm256_fmadd_ps(_mm256_set1_ps(*wr.add(ic + 1)), x1, a1);
                        a0 = _mm256_fmadd_ps(_mm256_set1_ps(*wr.add(ic + 2)), x2, a0);
                        a1 = _mm256_fmadd_ps(_mm256_set1_ps(*wr.add(ic + 3)), x3, a1);
                        ic += 4;
                    }
                    a0 = _mm256_add_ps(a0, a1);
                    while ic < in_c {
                        let x = _mm256_loadu_ps(in_ptr.add(ic * len + pos));
                        a0 = _mm256_fmadd_ps(_mm256_set1_ps(*wr.add(ic)), x, a0);
                        ic += 1;
                    }
                    _mm256_storeu_ps(or.add(pos), a0);
                    pos += 8;
                }
                while pos < t_end {
                    let mut acc = init_val;
                    for ic in 0..in_c {
                        acc += *wr.add(ic) * *in_ptr.add(ic * len + pos);
                    }
                    *or.add(pos) = acc;
                    pos += 1;
                }
                t_start = t_end;
            }
            oc += 1;
        }
    }

    /// AVX2+FMA `k=5` dilated depthwise convolution:
    /// Interior `[t_mid_start..t_mid_end]` executes 8 contiguous `t` positions per iteration
    /// (unrolled 2x = 16 floats when available) in a single write pass.
    ///
    /// # Safety
    /// Caller must ensure `avx2`+`fma` and valid buffer lengths for `(channels, in_len, out_len)`.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn conv1d_depthwise_k5_into(
        channels: usize,
        in_len: usize,
        out_len: usize,
        padding: usize,
        dilation: usize,
        weight: &[f32],
        bias: Option<&[f32]>,
        input: &[f32],
        out: &mut [f32],
    ) {
        let t_mid_start = padding.min(out_len);
        let t_mid_end = in_len
            .saturating_add(padding)
            .saturating_sub(4_usize.saturating_mul(dilation))
            .min(out_len)
            .max(t_mid_start);

        for c in 0..channels {
            let init_val = bias.map_or(0.0, |b| b[c]);
            let in_row = &input[c * in_len..(c + 1) * in_len];
            let out_row = &mut out[c * out_len..(c + 1) * out_len];
            let w_base = c * 5;
            let w0 = weight[w_base];
            let w1 = weight[w_base + 1];
            let w2 = weight[w_base + 2];
            let w3 = weight[w_base + 3];
            let w4 = weight[w_base + 4];
            let ws = [w0, w1, w2, w3, w4];

            if t_mid_start < t_mid_end {
                if t_mid_start > 0 {
                    let left = &mut out_row[0..t_mid_start];
                    left.fill(init_val);
                    for (k, &w) in ws.iter().enumerate() {
                        if w == 0.0 {
                            continue;
                        }
                        let offset = k * dilation;
                        let ts = padding.saturating_sub(offset).min(t_mid_start);
                        let te = (in_len + padding).saturating_sub(offset).min(t_mid_start);
                        if ts < te {
                            let in_s = ts + offset - padding;
                            let src = &in_row[in_s..in_s + (te - ts)];
                            let dst = &mut left[ts..te];
                            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                                *d += w * s;
                            }
                        }
                    }
                }

                let count = t_mid_end - t_mid_start;
                let in0 = t_mid_start - padding;
                let p0 = in_row.as_ptr().add(in0);
                let p1 = in_row.as_ptr().add(in0 + dilation);
                let p2 = in_row.as_ptr().add(in0 + 2 * dilation);
                let p3 = in_row.as_ptr().add(in0 + 3 * dilation);
                let p4 = in_row.as_ptr().add(in0 + 4 * dilation);
                let pdst = out_row.as_mut_ptr().add(t_mid_start);

                let vinit = _mm256_set1_ps(init_val);
                let vw0 = _mm256_set1_ps(w0);
                let vw1 = _mm256_set1_ps(w1);
                let vw2 = _mm256_set1_ps(w2);
                let vw3 = _mm256_set1_ps(w3);
                let vw4 = _mm256_set1_ps(w4);

                let mut t = 0;
                while t + 16 <= count {
                    let mut a0 = _mm256_fmadd_ps(vw0, _mm256_loadu_ps(p0.add(t)), vinit);
                    let mut b0 = _mm256_fmadd_ps(vw0, _mm256_loadu_ps(p0.add(t + 8)), vinit);
                    a0 = _mm256_fmadd_ps(vw1, _mm256_loadu_ps(p1.add(t)), a0);
                    b0 = _mm256_fmadd_ps(vw1, _mm256_loadu_ps(p1.add(t + 8)), b0);
                    a0 = _mm256_fmadd_ps(vw2, _mm256_loadu_ps(p2.add(t)), a0);
                    b0 = _mm256_fmadd_ps(vw2, _mm256_loadu_ps(p2.add(t + 8)), b0);
                    a0 = _mm256_fmadd_ps(vw3, _mm256_loadu_ps(p3.add(t)), a0);
                    b0 = _mm256_fmadd_ps(vw3, _mm256_loadu_ps(p3.add(t + 8)), b0);
                    a0 = _mm256_fmadd_ps(vw4, _mm256_loadu_ps(p4.add(t)), a0);
                    b0 = _mm256_fmadd_ps(vw4, _mm256_loadu_ps(p4.add(t + 8)), b0);
                    _mm256_storeu_ps(pdst.add(t), a0);
                    _mm256_storeu_ps(pdst.add(t + 8), b0);
                    t += 16;
                }
                while t + 8 <= count {
                    let mut a0 = _mm256_fmadd_ps(vw0, _mm256_loadu_ps(p0.add(t)), vinit);
                    a0 = _mm256_fmadd_ps(vw1, _mm256_loadu_ps(p1.add(t)), a0);
                    a0 = _mm256_fmadd_ps(vw2, _mm256_loadu_ps(p2.add(t)), a0);
                    a0 = _mm256_fmadd_ps(vw3, _mm256_loadu_ps(p3.add(t)), a0);
                    a0 = _mm256_fmadd_ps(vw4, _mm256_loadu_ps(p4.add(t)), a0);
                    _mm256_storeu_ps(pdst.add(t), a0);
                    t += 8;
                }
                while t < count {
                    *pdst.add(t) = init_val
                        + ((*p0.add(t) * w0 + *p1.add(t) * w1)
                            + (*p2.add(t) * w2 + *p3.add(t) * w3))
                        + *p4.add(t) * w4;
                    t += 1;
                }

                if t_mid_end < out_len {
                    let right = &mut out_row[t_mid_end..out_len];
                    right.fill(init_val);
                    for (k, &w) in ws.iter().enumerate() {
                        if w == 0.0 {
                            continue;
                        }
                        let offset = k * dilation;
                        let ts = padding.saturating_sub(offset).max(t_mid_end).min(out_len);
                        let te = (in_len + padding).saturating_sub(offset).min(out_len);
                        if ts < te {
                            let in_s = ts + offset - padding;
                            let src = &in_row[in_s..in_s + (te - ts)];
                            let dst = &mut right[ts - t_mid_end..ts - t_mid_end + (te - ts)];
                            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                                *d += w * s;
                            }
                        }
                    }
                }
            } else {
                out_row.fill(init_val);
                for (k, &w) in ws.iter().enumerate() {
                    if w == 0.0 {
                        continue;
                    }
                    let offset = k * dilation;
                    let ts = padding.saturating_sub(offset);
                    let te = (in_len + padding).saturating_sub(offset).min(out_len);
                    if ts < te {
                        let in_s = ts + offset - padding;
                        let src = &in_row[in_s..in_s + (te - ts)];
                        let dst = &mut out_row[ts..te];
                        for (d, &s) in dst.iter_mut().zip(src.iter()) {
                            *d += w * s;
                        }
                    }
                }
            }
        }
    }

    /// AVX2+FMA dense `groups=1, dilation=1` Conv1d (e.g., coarse stem `16->64, k=7` and fine stem `16->32, k=5`).
    ///
    /// # Safety
    /// Caller must ensure `avx2`+`fma`, `kernel_size >= 1`, and valid buffer lengths.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn conv1d_dense_d1_into(
        in_c: usize,
        out_c: usize,
        kernel_size: usize,
        padding: usize,
        in_len: usize,
        out_len: usize,
        weight: &[f32],
        bias: Option<&[f32]>,
        input: &[f32],
        out: &mut [f32],
    ) {
        let t_mid_start = padding.min(out_len);
        let t_mid_end = in_len
            .saturating_add(padding)
            .saturating_sub(kernel_size.saturating_sub(1))
            .min(out_len)
            .max(t_mid_start);

        if t_mid_start >= t_mid_end {
            scalar::conv1d_general_into(
                in_c,
                out_c,
                kernel_size,
                padding,
                1,
                1,
                in_len,
                out_len,
                weight,
                bias,
                input,
                out,
            );
            return;
        }

        // Borders via exact scalar pass on tiny edge regions [0..t_mid_start) & [t_mid_end..out_len)
        for oc in 0..out_c {
            let init_val = bias.map_or(0.0, |b| b[oc]);
            let out_row = &mut out[oc * out_len..(oc + 1) * out_len];
            if t_mid_start > 0 {
                out_row[0..t_mid_start].fill(init_val);
            }
            if t_mid_end < out_len {
                out_row[t_mid_end..out_len].fill(init_val);
            }
            for ic in 0..in_c {
                let in_row = &input[ic * in_len..(ic + 1) * in_len];
                let w_base = (oc * in_c + ic) * kernel_size;
                for k in 0..kernel_size {
                    let w = weight[w_base + k];
                    if w == 0.0 {
                        continue;
                    }
                    if t_mid_start > 0 {
                        let ts = padding.saturating_sub(k).min(t_mid_start);
                        let te = (in_len + padding).saturating_sub(k).min(t_mid_start);
                        if ts < te {
                            let in_s = ts + k - padding;
                            for (d, &s) in out_row[ts..te]
                                .iter_mut()
                                .zip(in_row[in_s..in_s + (te - ts)].iter())
                            {
                                *d += w * s;
                            }
                        }
                    }
                    if t_mid_end < out_len {
                        let ts = padding.saturating_sub(k).max(t_mid_end).min(out_len);
                        let te = (in_len + padding).saturating_sub(k).min(out_len);
                        if ts < te {
                            let in_s = ts + k - padding;
                            for (d, &s) in out_row[ts..te]
                                .iter_mut()
                                .zip(in_row[in_s..in_s + (te - ts)].iter())
                            {
                                *d += w * s;
                            }
                        }
                    }
                }
            }
        }

        // Interior [t_mid_start..t_mid_end): 8 output channels x 8 contiguous t positions
        const STEM_T_BLK: usize = 512;
        let in_ptr = input.as_ptr();
        let out_ptr = out.as_mut_ptr();
        let w_ptr = weight.as_ptr();
        let stride_oc = in_c * kernel_size;

        let mut oc = 0;
        while oc + 8 <= out_c {
            let vb0 = _mm256_set1_ps(bias.map_or(0.0, |b| b[oc]));
            let vb1 = _mm256_set1_ps(bias.map_or(0.0, |b| b[oc + 1]));
            let vb2 = _mm256_set1_ps(bias.map_or(0.0, |b| b[oc + 2]));
            let vb3 = _mm256_set1_ps(bias.map_or(0.0, |b| b[oc + 3]));
            let vb4 = _mm256_set1_ps(bias.map_or(0.0, |b| b[oc + 4]));
            let vb5 = _mm256_set1_ps(bias.map_or(0.0, |b| b[oc + 5]));
            let vb6 = _mm256_set1_ps(bias.map_or(0.0, |b| b[oc + 6]));
            let vb7 = _mm256_set1_ps(bias.map_or(0.0, |b| b[oc + 7]));

            let wr0 = w_ptr.add(oc * stride_oc);
            let wr1 = w_ptr.add((oc + 1) * stride_oc);
            let wr2 = w_ptr.add((oc + 2) * stride_oc);
            let wr3 = w_ptr.add((oc + 3) * stride_oc);
            let wr4 = w_ptr.add((oc + 4) * stride_oc);
            let wr5 = w_ptr.add((oc + 5) * stride_oc);
            let wr6 = w_ptr.add((oc + 6) * stride_oc);
            let wr7 = w_ptr.add((oc + 7) * stride_oc);

            let or0 = out_ptr.add(oc * out_len);
            let or1 = out_ptr.add((oc + 1) * out_len);
            let or2 = out_ptr.add((oc + 2) * out_len);
            let or3 = out_ptr.add((oc + 3) * out_len);
            let or4 = out_ptr.add((oc + 4) * out_len);
            let or5 = out_ptr.add((oc + 5) * out_len);
            let or6 = out_ptr.add((oc + 6) * out_len);
            let or7 = out_ptr.add((oc + 7) * out_len);

            let mut t_start = t_mid_start;
            while t_start < t_mid_end {
                let t_end = (t_start + STEM_T_BLK).min(t_mid_end);
                let mut pos = t_start;
                while pos + 8 <= t_end {
                    let mut a0 = vb0;
                    let mut a1 = vb1;
                    let mut a2 = vb2;
                    let mut a3 = vb3;
                    let mut a4 = vb4;
                    let mut a5 = vb5;
                    let mut a6 = vb6;
                    let mut a7 = vb7;

                    for ic in 0..in_c {
                        let in_base = in_ptr.add(ic * in_len + pos - padding);
                        let w_off = ic * kernel_size;
                        for k in 0..kernel_size {
                            let x = _mm256_loadu_ps(in_base.add(k));
                            let wk = w_off + k;
                            a0 = _mm256_fmadd_ps(_mm256_set1_ps(*wr0.add(wk)), x, a0);
                            a1 = _mm256_fmadd_ps(_mm256_set1_ps(*wr1.add(wk)), x, a1);
                            a2 = _mm256_fmadd_ps(_mm256_set1_ps(*wr2.add(wk)), x, a2);
                            a3 = _mm256_fmadd_ps(_mm256_set1_ps(*wr3.add(wk)), x, a3);
                            a4 = _mm256_fmadd_ps(_mm256_set1_ps(*wr4.add(wk)), x, a4);
                            a5 = _mm256_fmadd_ps(_mm256_set1_ps(*wr5.add(wk)), x, a5);
                            a6 = _mm256_fmadd_ps(_mm256_set1_ps(*wr6.add(wk)), x, a6);
                            a7 = _mm256_fmadd_ps(_mm256_set1_ps(*wr7.add(wk)), x, a7);
                        }
                    }

                    _mm256_storeu_ps(or0.add(pos), a0);
                    _mm256_storeu_ps(or1.add(pos), a1);
                    _mm256_storeu_ps(or2.add(pos), a2);
                    _mm256_storeu_ps(or3.add(pos), a3);
                    _mm256_storeu_ps(or4.add(pos), a4);
                    _mm256_storeu_ps(or5.add(pos), a5);
                    _mm256_storeu_ps(or6.add(pos), a6);
                    _mm256_storeu_ps(or7.add(pos), a7);
                    pos += 8;
                }
                while pos < t_end {
                    let b_vals = [
                        bias.map_or(0.0, |b| b[oc]),
                        bias.map_or(0.0, |b| b[oc + 1]),
                        bias.map_or(0.0, |b| b[oc + 2]),
                        bias.map_or(0.0, |b| b[oc + 3]),
                        bias.map_or(0.0, |b| b[oc + 4]),
                        bias.map_or(0.0, |b| b[oc + 5]),
                        bias.map_or(0.0, |b| b[oc + 6]),
                        bias.map_or(0.0, |b| b[oc + 7]),
                    ];
                    let mut s = b_vals;
                    for ic in 0..in_c {
                        let in_base = in_ptr.add(ic * in_len + pos - padding);
                        let w_off = ic * kernel_size;
                        for k in 0..kernel_size {
                            let x = *in_base.add(k);
                            let wk = w_off + k;
                            s[0] += *wr0.add(wk) * x;
                            s[1] += *wr1.add(wk) * x;
                            s[2] += *wr2.add(wk) * x;
                            s[3] += *wr3.add(wk) * x;
                            s[4] += *wr4.add(wk) * x;
                            s[5] += *wr5.add(wk) * x;
                            s[6] += *wr6.add(wk) * x;
                            s[7] += *wr7.add(wk) * x;
                        }
                    }
                    *or0.add(pos) = s[0];
                    *or1.add(pos) = s[1];
                    *or2.add(pos) = s[2];
                    *or3.add(pos) = s[3];
                    *or4.add(pos) = s[4];
                    *or5.add(pos) = s[5];
                    *or6.add(pos) = s[6];
                    *or7.add(pos) = s[7];
                    pos += 1;
                }
                t_start = t_end;
            }

            oc += 8;
        }

        // Remaining 0..7 output channels interior
        while oc < out_c {
            let init_val = bias.map_or(0.0, |b| b[oc]);
            let vinit = _mm256_set1_ps(init_val);
            let wr = w_ptr.add(oc * stride_oc);
            let or = out_ptr.add(oc * out_len);
            let mut pos = t_mid_start;
            while pos + 8 <= t_mid_end {
                let mut acc = vinit;
                for ic in 0..in_c {
                    let in_base = in_ptr.add(ic * in_len + pos - padding);
                    let w_off = ic * kernel_size;
                    for k in 0..kernel_size {
                        let x = _mm256_loadu_ps(in_base.add(k));
                        acc = _mm256_fmadd_ps(_mm256_set1_ps(*wr.add(w_off + k)), x, acc);
                    }
                }
                _mm256_storeu_ps(or.add(pos), acc);
                pos += 8;
            }
            while pos < t_mid_end {
                let mut acc = init_val;
                for ic in 0..in_c {
                    let in_base = in_ptr.add(ic * in_len + pos - padding);
                    let w_off = ic * kernel_size;
                    for k in 0..kernel_size {
                        acc += *wr.add(w_off + k) * *in_base.add(k);
                    }
                }
                *or.add(pos) = acc;
                pos += 1;
            }
            oc += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn group_mean_inv_std(group_slice: &[f32], eps: f32) -> (f32, f32) {
        let n = group_slice.len();
        let ptr = group_slice.as_ptr();
        let mut sum_lo = _mm256_setzero_pd();
        let mut sum_hi = _mm256_setzero_pd();
        let mut i = 0;
        while i + 8 <= n {
            let v = _mm256_loadu_ps(ptr.add(i));
            let lo = _mm256_cvtps_pd(_mm256_castps256_ps128(v));
            let hi = _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v));
            sum_lo = _mm256_add_pd(sum_lo, lo);
            sum_hi = _mm256_add_pd(sum_hi, hi);
            i += 8;
        }
        let mut sum = hsum_pd(_mm256_add_pd(sum_lo, sum_hi));
        while i < n {
            sum += (*ptr.add(i)) as f64;
            i += 1;
        }
        let mean = sum / (n as f64);

        let vmean = _mm256_set1_pd(mean);
        let mut var_lo = _mm256_setzero_pd();
        let mut var_hi = _mm256_setzero_pd();
        let mut j = 0;
        while j + 8 <= n {
            let v = _mm256_loadu_ps(ptr.add(j));
            let lo = _mm256_sub_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(v)), vmean);
            let hi = _mm256_sub_pd(_mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v)), vmean);
            var_lo = _mm256_fmadd_pd(lo, lo, var_lo);
            var_hi = _mm256_fmadd_pd(hi, hi, var_hi);
            j += 8;
        }
        let mut var_sum = hsum_pd(_mm256_add_pd(var_lo, var_hi));
        while j < n {
            let d = ((*ptr.add(j)) as f64) - mean;
            var_sum += d * d;
            j += 1;
        }
        let var = var_sum / (n as f64);
        let inv_std = (1.0 / (var + (eps as f64)).sqrt()) as f32;
        (mean as f32, inv_std)
    }

    /// # Safety
    /// Caller must ensure `avx2`+`fma`, `num_groups > 0`, `num_channels % num_groups == 0`, and valid lengths.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn group_norm_inplace(
        num_groups: usize,
        num_channels: usize,
        eps: f32,
        weight: &[f32],
        bias: &[f32],
        data: &mut [f32],
        len: usize,
    ) {
        if len == 0 {
            return;
        }
        let c_per_g = num_channels / num_groups;
        let group_span = c_per_g * len;

        for g in 0..num_groups {
            let start = g * group_span;
            let group_slice = &mut data[start..start + group_span];
            let (mean_f32, inv_std) = group_mean_inv_std(group_slice, eps);
            let vmean = _mm256_set1_ps(mean_f32);

            for c_local in 0..c_per_g {
                let c = g * c_per_g + c_local;
                let scale = weight[c] * inv_std;
                let beta = bias[c];
                let vscale = _mm256_set1_ps(scale);
                let vbeta = _mm256_set1_ps(beta);
                let ch_ptr = group_slice.as_mut_ptr().add(c_local * len);
                let mut i = 0;
                while i + 8 <= len {
                    let x = _mm256_loadu_ps(ch_ptr.add(i));
                    let y = _mm256_fmadd_ps(_mm256_sub_ps(x, vmean), vscale, vbeta);
                    _mm256_storeu_ps(ch_ptr.add(i), y);
                    i += 8;
                }
                while i < len {
                    let p = ch_ptr.add(i);
                    *p = (*p - mean_f32) * scale + beta;
                    i += 1;
                }
            }
        }
    }

    /// # Safety
    /// Caller must ensure `avx2`+`fma`, `num_groups > 0`, `num_channels % num_groups == 0`, and valid lengths.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn group_norm_inplace_silu(
        num_groups: usize,
        num_channels: usize,
        eps: f32,
        weight: &[f32],
        bias: &[f32],
        data: &mut [f32],
        len: usize,
    ) {
        if len == 0 {
            return;
        }
        let c_per_g = num_channels / num_groups;
        let group_span = c_per_g * len;

        for g in 0..num_groups {
            let start = g * group_span;
            let group_slice = &mut data[start..start + group_span];
            let (mean_f32, inv_std) = group_mean_inv_std(group_slice, eps);
            let vmean = _mm256_set1_ps(mean_f32);

            for c_local in 0..c_per_g {
                let c = g * c_per_g + c_local;
                let scale = weight[c] * inv_std;
                let beta = bias[c];
                let vscale = _mm256_set1_ps(scale);
                let vbeta = _mm256_set1_ps(beta);
                let ch_ptr = group_slice.as_mut_ptr().add(c_local * len);
                let mut i = 0;
                while i + 8 <= len {
                    let x = _mm256_loadu_ps(ch_ptr.add(i));
                    let y = _mm256_fmadd_ps(_mm256_sub_ps(x, vmean), vscale, vbeta);
                    _mm256_storeu_ps(ch_ptr.add(i), silu_ps(y));
                    i += 8;
                }
                while i < len {
                    let p = ch_ptr.add(i);
                    *p = scalar::silu((*p - mean_f32) * scale + beta);
                    i += 1;
                }
            }
        }
    }

    /// # Safety
    /// Caller must ensure `avx2`+`fma`, `num_groups > 0`, `num_channels % num_groups == 0`, and valid lengths.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn group_norm_inplace_add_silu(
        num_groups: usize,
        num_channels: usize,
        eps: f32,
        weight: &[f32],
        bias: &[f32],
        data: &mut [f32],
        residual: &[f32],
        len: usize,
    ) {
        if len == 0 {
            return;
        }
        let c_per_g = num_channels / num_groups;
        let group_span = c_per_g * len;

        for g in 0..num_groups {
            let start = g * group_span;
            let group_slice = &mut data[start..start + group_span];
            let res_group = &residual[start..start + group_span];
            let (mean_f32, inv_std) = group_mean_inv_std(group_slice, eps);
            let vmean = _mm256_set1_ps(mean_f32);

            for c_local in 0..c_per_g {
                let c = g * c_per_g + c_local;
                let scale = weight[c] * inv_std;
                let beta = bias[c];
                let vscale = _mm256_set1_ps(scale);
                let vbeta = _mm256_set1_ps(beta);
                let ch_ptr = group_slice.as_mut_ptr().add(c_local * len);
                let r_ptr = res_group.as_ptr().add(c_local * len);
                let mut i = 0;
                while i + 8 <= len {
                    let x = _mm256_loadu_ps(ch_ptr.add(i));
                    let r = _mm256_loadu_ps(r_ptr.add(i));
                    let y =
                        _mm256_add_ps(_mm256_fmadd_ps(_mm256_sub_ps(x, vmean), vscale, vbeta), r);
                    _mm256_storeu_ps(ch_ptr.add(i), silu_ps(y));
                    i += 8;
                }
                while i < len {
                    let p = ch_ptr.add(i);
                    let r = *r_ptr.add(i);
                    *p = scalar::silu(((*p - mean_f32) * scale + beta) + r);
                    i += 1;
                }
            }
        }
    }
}
