//! Portable SIMD neural kernels with runtime AVX2+FMA dispatch and scalar fallbacks.
//!
//! All public functions in this module are safe and dispatch at runtime on x86_64
//! (`is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")`) to
//! `#[target_feature(enable = "avx2,fma")]` micro-kernels, falling back to
//! identical scalar implementations on non-AVX2 targets or for parity tests.

#[cfg(target_arch = "x86_64")]
use std::sync::OnceLock;

#[cfg(target_arch = "x86_64")]
#[inline]
pub fn has_avx2_fma() -> bool {
    static DETECTED: OnceLock<bool> = OnceLock::new();
    *DETECTED.get_or_init(|| {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    })
}

#[cfg(target_arch = "x86_64")]
#[inline]
pub fn has_avx512f_fma() -> bool {
    static DETECTED512: OnceLock<bool> = OnceLock::new();
    *DETECTED512.get_or_init(|| {
        std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("fma")
    })
}

#[cfg(not(target_arch = "x86_64"))]
#[inline]
pub fn has_avx512f_fma() -> bool {
    false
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
    if has_avx512f_fma() && xs.len() >= 16 {
        // SAFETY: AVX-512F+FMA verified at runtime.
        unsafe { avx512::silu_inplace(xs) };
        return;
    }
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
    if has_avx512f_fma() && dst.len() >= 16 {
        // SAFETY: AVX-512F verified at runtime and `dst.len() == src.len()`.
        unsafe { add_inplace_avx512(dst, src) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && dst.len() >= 8 {
        // SAFETY: AVX2+FMA verified at runtime and `dst.len() == src.len()`.
        unsafe { avx2::add_inplace(dst, src) };
        return;
    }
    scalar::add_inplace(dst, src);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn add_inplace_avx512(dst: &mut [f32], src: &[f32]) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let mut i = 0usize;
    while i + 64 <= n {
        let a0 = _mm512_loadu_ps(dp.add(i));
        let a1 = _mm512_loadu_ps(dp.add(i + 16));
        let a2 = _mm512_loadu_ps(dp.add(i + 32));
        let a3 = _mm512_loadu_ps(dp.add(i + 48));
        let b0 = _mm512_loadu_ps(sp.add(i));
        let b1 = _mm512_loadu_ps(sp.add(i + 16));
        let b2 = _mm512_loadu_ps(sp.add(i + 32));
        let b3 = _mm512_loadu_ps(sp.add(i + 48));
        _mm512_storeu_ps(dp.add(i), _mm512_add_ps(a0, b0));
        _mm512_storeu_ps(dp.add(i + 16), _mm512_add_ps(a1, b1));
        _mm512_storeu_ps(dp.add(i + 32), _mm512_add_ps(a2, b2));
        _mm512_storeu_ps(dp.add(i + 48), _mm512_add_ps(a3, b3));
        i += 64;
    }
    while i + 16 <= n {
        let a = _mm512_loadu_ps(dp.add(i));
        let b = _mm512_loadu_ps(sp.add(i));
        _mm512_storeu_ps(dp.add(i), _mm512_add_ps(a, b));
        i += 16;
    }
    while i < n {
        *dp.add(i) += *sp.add(i);
        i += 1;
    }
}

/// Weighted sum over row-major `[weights.len(), dim]` matrix into `out[..dim]`.
#[inline]
pub fn weighted_sum_rows_into(weights: &[f32], rows: &[f32], dim: usize, out: &mut [f32]) {
    assert_eq!(out.len(), dim);
    assert!(rows.len() >= weights.len() * dim);
    if weights.is_empty() || dim == 0 {
        out.fill(0.0);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx512f_fma() && dim == 64 {
        // SAFETY: AVX-512F verified at runtime and `rows.len() >= weights.len() * 64`, `out.len() == 64`.
        unsafe { weighted_sum_rows_64_avx512(weights, rows, out) };
        return;
    }
    out.fill(0.0);
    for (pos, &w) in weights.iter().enumerate() {
        let row = &rows[pos * dim..(pos + 1) * dim];
        for (dst, &val) in out.iter_mut().zip(row.iter()) {
            *dst += w * val;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn weighted_sum_rows_64_avx512(weights: &[f32], rows: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut acc2 = _mm512_setzero_ps();
    let mut acc3 = _mm512_setzero_ps();
    let rp = rows.as_ptr();
    for (pos, &w) in weights.iter().enumerate() {
        let vw = _mm512_set1_ps(w);
        let row_ptr = rp.add(pos * 64);
        acc0 = _mm512_add_ps(acc0, _mm512_mul_ps(vw, _mm512_loadu_ps(row_ptr)));
        acc1 = _mm512_add_ps(acc1, _mm512_mul_ps(vw, _mm512_loadu_ps(row_ptr.add(16))));
        acc2 = _mm512_add_ps(acc2, _mm512_mul_ps(vw, _mm512_loadu_ps(row_ptr.add(32))));
        acc3 = _mm512_add_ps(acc3, _mm512_mul_ps(vw, _mm512_loadu_ps(row_ptr.add(48))));
    }
    let op = out.as_mut_ptr();
    _mm512_storeu_ps(op, acc0);
    _mm512_storeu_ps(op.add(16), acc1);
    _mm512_storeu_ps(op.add(32), acc2);
    _mm512_storeu_ps(op.add(48), acc3);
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

#[inline]
pub fn layer_norm_into(
    dim: usize,
    eps: f32,
    weight: &[f32],
    bias: &[f32],
    input: &[f32],
    out: &mut [f32],
) {
    if dim == 0 {
        return;
    }
    assert!(weight.len() >= dim && bias.len() >= dim);
    assert!(input.len() >= dim && out.len() >= dim);
    #[cfg(target_arch = "x86_64")]
    if has_avx512f_fma() && (dim == 64 || dim == 128) {
        // SAFETY: AVX-512F+FMA verified at runtime and buffer lengths asserted above.
        unsafe {
            avx512::layer_norm_batch(
                dim,
                eps,
                weight,
                bias,
                input.as_ptr(),
                out.as_mut_ptr(),
                1,
                false,
            )
        };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && dim >= 8 {
        // SAFETY: AVX2+FMA verified at runtime and buffer lengths asserted above.
        unsafe { avx2::layer_norm_into(dim, eps, weight, bias, input, out) };
        return;
    }
    scalar::layer_norm_into(dim, eps, weight, bias, input, out);
}

#[inline]
pub fn layer_norm_inplace(dim: usize, eps: f32, weight: &[f32], bias: &[f32], data: &mut [f32]) {
    if dim == 0 {
        return;
    }
    assert!(weight.len() >= dim && bias.len() >= dim);
    assert!(data.len() >= dim);
    #[cfg(target_arch = "x86_64")]
    if has_avx512f_fma() && (dim == 64 || dim == 128) {
        // SAFETY: AVX-512F+FMA verified at runtime and buffer lengths asserted above.
        unsafe {
            let p = data.as_mut_ptr();
            avx512::layer_norm_batch(dim, eps, weight, bias, p, p, 1, false);
        };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && dim >= 8 {
        // SAFETY: AVX2+FMA verified at runtime and buffer lengths asserted above.
        unsafe { avx2::layer_norm_inplace(dim, eps, weight, bias, data) };
        return;
    }
    scalar::layer_norm_inplace(dim, eps, weight, bias, data);
}

#[inline]
pub fn linear_into(
    in_dim: usize,
    out_dim: usize,
    weight: &[f32],
    bias: &[f32],
    input: &[f32],
    out: &mut [f32],
) {
    assert!(weight.len() >= out_dim.checked_mul(in_dim).expect("size overflow"));
    assert!(bias.len() >= out_dim);
    assert!(input.len() >= in_dim);
    assert!(out.len() >= out_dim);
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && in_dim >= 8 {
        // SAFETY: AVX2+FMA verified at runtime and buffer lengths asserted above.
        unsafe { avx2::linear_into(in_dim, out_dim, weight, bias, input, out) };
        return;
    }
    scalar::linear_into(in_dim, out_dim, weight, bias, input, out);
}

#[inline]
pub fn linear_batch_into(
    in_dim: usize,
    out_dim: usize,
    n_tokens: usize,
    weight: &[f32],
    bias: &[f32],
    inputs: &[f32],
    outs: &mut [f32],
) {
    if n_tokens == 0 || out_dim == 0 {
        return;
    }
    assert!(weight.len() >= out_dim.checked_mul(in_dim).expect("size overflow"));
    assert!(bias.len() >= out_dim);
    assert!(inputs.len() >= n_tokens.checked_mul(in_dim).expect("size overflow"));
    assert!(outs.len() >= n_tokens.checked_mul(out_dim).expect("size overflow"));
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && in_dim >= 8 {
        // SAFETY: AVX2+FMA verified at runtime and buffer lengths asserted above.
        unsafe { avx2::linear_batch_into(in_dim, out_dim, n_tokens, weight, bias, inputs, outs) };
        return;
    }
    scalar::linear_batch_into(in_dim, out_dim, n_tokens, weight, bias, inputs, outs);
}

#[inline]
pub fn linear_packed16_batch_into(
    in_dim: usize,
    out_dim: usize,
    n_tokens: usize,
    packed_w: &[f32],
    bias: &[f32],
    inputs: &[f32],
    outs: &mut [f32],
) {
    if n_tokens == 0 || out_dim == 0 {
        return;
    }
    assert!(out_dim.is_multiple_of(16));
    assert!(packed_w.len() >= out_dim.checked_mul(in_dim).expect("size overflow"));
    assert!(bias.len() >= out_dim);
    assert!(inputs.len() >= n_tokens.checked_mul(in_dim).expect("size overflow"));
    assert!(outs.len() >= n_tokens.checked_mul(out_dim).expect("size overflow"));
    #[cfg(target_arch = "x86_64")]
    if has_avx512f_fma() {
        // SAFETY: AVX-512F+FMA verified at runtime and buffer bounds asserted above.
        unsafe {
            avx512::linear_packed16_batch_into::<0>(
                in_dim, out_dim, n_tokens, packed_w, bias, inputs, outs,
            )
        };
        return;
    }
    unreachable!("linear_packed16_batch_into called without AVX-512F");
}

#[inline]
pub fn linear_packed16_batch_silu_into(
    in_dim: usize,
    out_dim: usize,
    n_tokens: usize,
    packed_w: &[f32],
    bias: &[f32],
    inputs: &[f32],
    outs: &mut [f32],
) {
    if n_tokens == 0 || out_dim == 0 {
        return;
    }
    assert!(out_dim.is_multiple_of(16));
    assert!(packed_w.len() >= out_dim.checked_mul(in_dim).expect("size overflow"));
    assert!(bias.len() >= out_dim);
    assert!(inputs.len() >= n_tokens.checked_mul(in_dim).expect("size overflow"));
    assert!(outs.len() >= n_tokens.checked_mul(out_dim).expect("size overflow"));
    #[cfg(target_arch = "x86_64")]
    if has_avx512f_fma() {
        // SAFETY: AVX-512F+FMA verified at runtime and buffer bounds asserted above.
        unsafe {
            avx512::linear_packed16_batch_into::<1>(
                in_dim, out_dim, n_tokens, packed_w, bias, inputs, outs,
            )
        };
        return;
    }
    unreachable!("linear_packed16_batch_silu_into called without AVX-512F");
}

#[inline]
pub fn linear_packed16_batch_add_into(
    in_dim: usize,
    out_dim: usize,
    n_tokens: usize,
    packed_w: &[f32],
    bias: &[f32],
    inputs: &[f32],
    outs: &mut [f32],
) {
    if n_tokens == 0 || out_dim == 0 {
        return;
    }
    assert!(out_dim.is_multiple_of(16));
    assert!(packed_w.len() >= out_dim.checked_mul(in_dim).expect("size overflow"));
    assert!(bias.len() >= out_dim);
    assert!(inputs.len() >= n_tokens.checked_mul(in_dim).expect("size overflow"));
    assert!(outs.len() >= n_tokens.checked_mul(out_dim).expect("size overflow"));
    #[cfg(target_arch = "x86_64")]
    if has_avx512f_fma() {
        // SAFETY: AVX-512F+FMA verified at runtime and buffer bounds asserted above.
        unsafe {
            avx512::linear_packed16_batch_into::<2>(
                in_dim, out_dim, n_tokens, packed_w, bias, inputs, outs,
            )
        };
        return;
    }
    unreachable!("linear_packed16_batch_add_into called without AVX-512F");
}

#[inline]
pub fn layer_norm_batch_into(
    dim: usize,
    eps: f32,
    weight: &[f32],
    bias: &[f32],
    inputs: &[f32],
    outs: &mut [f32],
    n_tokens: usize,
) {
    if dim == 0 || n_tokens == 0 {
        return;
    }
    assert!(weight.len() >= dim && bias.len() >= dim);
    assert!(inputs.len() >= n_tokens * dim && outs.len() >= n_tokens * dim);
    #[cfg(target_arch = "x86_64")]
    if has_avx512f_fma() && (dim == 64 || dim == 128) {
        // SAFETY: AVX-512F+FMA verified at runtime and buffer bounds asserted above.
        unsafe {
            avx512::layer_norm_batch(
                dim,
                eps,
                weight,
                bias,
                inputs.as_ptr(),
                outs.as_mut_ptr(),
                n_tokens,
                false,
            )
        };
        return;
    }
    for t in 0..n_tokens {
        layer_norm_into(
            dim,
            eps,
            weight,
            bias,
            &inputs[t * dim..(t + 1) * dim],
            &mut outs[t * dim..(t + 1) * dim],
        );
    }
}

#[inline]
pub fn layer_norm_batch_silu_into(
    dim: usize,
    eps: f32,
    weight: &[f32],
    bias: &[f32],
    inputs: &[f32],
    outs: &mut [f32],
    n_tokens: usize,
) {
    if dim == 0 || n_tokens == 0 {
        return;
    }
    assert!(weight.len() >= dim && bias.len() >= dim);
    assert!(inputs.len() >= n_tokens * dim && outs.len() >= n_tokens * dim);
    #[cfg(target_arch = "x86_64")]
    if has_avx512f_fma() && (dim == 64 || dim == 128) {
        // SAFETY: AVX-512F+FMA verified at runtime and buffer bounds asserted above.
        unsafe {
            avx512::layer_norm_batch(
                dim,
                eps,
                weight,
                bias,
                inputs.as_ptr(),
                outs.as_mut_ptr(),
                n_tokens,
                true,
            )
        };
        return;
    }
    for t in 0..n_tokens {
        let out_t = &mut outs[t * dim..(t + 1) * dim];
        layer_norm_into(
            dim,
            eps,
            weight,
            bias,
            &inputs[t * dim..(t + 1) * dim],
            out_t,
        );
        silu_inplace(out_t);
    }
}

#[inline]
pub fn layer_norm_batch_silu_inplace(
    dim: usize,
    eps: f32,
    weight: &[f32],
    bias: &[f32],
    data: &mut [f32],
    n_tokens: usize,
) {
    if dim == 0 || n_tokens == 0 {
        return;
    }
    assert!(weight.len() >= dim && bias.len() >= dim);
    assert!(data.len() >= n_tokens * dim);
    #[cfg(target_arch = "x86_64")]
    if has_avx512f_fma() && (dim == 64 || dim == 128) {
        // SAFETY: AVX-512F+FMA verified at runtime and buffer bounds asserted above.
        unsafe {
            let p = data.as_mut_ptr();
            avx512::layer_norm_batch(dim, eps, weight, bias, p, p, n_tokens, true);
        };
        return;
    }
    for t in 0..n_tokens {
        let row = &mut data[t * dim..(t + 1) * dim];
        layer_norm_inplace(dim, eps, weight, bias, row);
        silu_inplace(row);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn mha_attend_head16_strided_into(
    q_len: usize,
    k_len: usize,
    d_model: usize,
    n_heads: usize,
    scale: f32,
    q: &[f32],
    q_stride: usize,
    k: &[f32],
    k_stride: usize,
    v: &[f32],
    v_stride: usize,
    pb_weight: Option<&[f32]>,
    pair_rel: Option<&[[f32; 4]]>,
    attn_out: &mut [f32],
    scores_scratch: &mut [f32],
) {
    if q_len == 0 || k_len == 0 {
        return;
    }
    assert!(n_heads > 0 && d_model.is_multiple_of(n_heads));
    let d_head = d_model / n_heads;
    assert!(q.len() >= (q_len - 1) * q_stride + d_model);
    assert!(k.len() >= (k_len - 1) * k_stride + d_model);
    assert!(v.len() >= (k_len - 1) * v_stride + d_model);
    assert!(attn_out.len() >= q_len * d_model);
    assert!(scores_scratch.len() >= k_len);
    #[cfg(target_arch = "x86_64")]
    if has_avx512f_fma() && (d_head == 16 || d_head == 32) {
        // SAFETY: AVX-512F+FMA verified at runtime, d_head is 16 or 32, and bounds asserted above.
        unsafe {
            if d_head == 16 {
                avx512::mha_attend_head16_strided_into(
                    q_len,
                    k_len,
                    d_model,
                    n_heads,
                    scale,
                    q,
                    q_stride,
                    k,
                    k_stride,
                    v,
                    v_stride,
                    pb_weight,
                    pair_rel,
                    attn_out,
                    scores_scratch,
                );
            } else {
                avx512::mha_attend_head32_strided_into(
                    q_len,
                    k_len,
                    d_model,
                    n_heads,
                    scale,
                    q,
                    q_stride,
                    k,
                    k_stride,
                    v,
                    v_stride,
                    pb_weight,
                    pair_rel,
                    attn_out,
                    scores_scratch,
                );
            }
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma()
        && d_head == 16
        && q_stride == d_model
        && k_stride == d_model
        && v_stride == d_model
    {
        // SAFETY: AVX2+FMA verified at runtime and contiguous strides match.
        unsafe {
            avx2::mha_attend_head16_into(
                q_len,
                k_len,
                d_model,
                n_heads,
                scale,
                q,
                k,
                v,
                pb_weight,
                pair_rel,
                attn_out,
                scores_scratch,
            );
        }
        return;
    }
    for i in 0..q_len {
        let qi = &q[i * q_stride..i * q_stride + d_model];
        let oi = &mut attn_out[i * d_model..(i + 1) * d_model];
        for h in 0..n_heads {
            let h_off = h * d_head;
            let qh = &qi[h_off..h_off + d_head];
            let mut max_s = f32::NEG_INFINITY;
            for j in 0..k_len {
                let kh = &k[j * k_stride + h_off..j * k_stride + h_off + d_head];
                let mut s = dot_f32(qh, kh) * scale;
                if let (Some(pb), Some(pr)) = (pb_weight, pair_rel) {
                    let wh = &pb[h * 4..(h + 1) * 4];
                    let p = &pr[i * k_len + j];
                    s += wh[0] * p[0] + wh[1] * p[1] + wh[2] * p[2] + wh[3] * p[3];
                }
                scores_scratch[j] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum_exp = 0.0_f32;
            for slot in scores_scratch.iter_mut().take(k_len) {
                let e = (*slot - max_s).exp();
                *slot = e;
                sum_exp += e;
            }
            let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
            let oh = &mut oi[h_off..h_off + d_head];
            oh.fill(0.0);
            for (jj, &s) in scores_scratch[..k_len].iter().enumerate() {
                let w = s * inv_sum;
                let vh = &v[jj * v_stride + h_off..jj * v_stride + h_off + d_head];
                for c in 0..d_head {
                    oh[c] += w * vh[c];
                }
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

    pub fn linear_into(
        in_dim: usize,
        out_dim: usize,
        weight: &[f32],
        bias: &[f32],
        input: &[f32],
        out: &mut [f32],
    ) {
        for o in 0..out_dim {
            let w_row = &weight[o * in_dim..(o + 1) * in_dim];
            out[o] = dot_f32(w_row, &input[..in_dim]) + bias[o];
        }
    }

    pub fn linear_batch_into(
        in_dim: usize,
        out_dim: usize,
        n_tokens: usize,
        weight: &[f32],
        bias: &[f32],
        inputs: &[f32],
        outs: &mut [f32],
    ) {
        for t in 0..n_tokens {
            let inp = &inputs[t * in_dim..(t + 1) * in_dim];
            let out = &mut outs[t * out_dim..(t + 1) * out_dim];
            linear_into(in_dim, out_dim, weight, bias, inp, out);
        }
    }

    pub fn layer_norm_into(
        dim: usize,
        eps: f32,
        weight: &[f32],
        bias: &[f32],
        input: &[f32],
        out: &mut [f32],
    ) {
        let dim_f = dim as f64;
        let mut sum = 0.0_f64;
        for &v in &input[..dim] {
            sum += v as f64;
        }
        let mean = sum / dim_f;
        let mut var_sum = 0.0_f64;
        for &v in &input[..dim] {
            let d = (v as f64) - mean;
            var_sum += d * d;
        }
        let inv_std = (1.0 / (var_sum / dim_f + (eps as f64)).sqrt()) as f32;
        let mean_f32 = mean as f32;
        for i in 0..dim {
            out[i] = (input[i] - mean_f32) * inv_std * weight[i] + bias[i];
        }
    }

    pub fn layer_norm_inplace(
        dim: usize,
        eps: f32,
        weight: &[f32],
        bias: &[f32],
        data: &mut [f32],
    ) {
        let dim_f = dim as f64;
        let mut sum = 0.0_f64;
        for &v in &data[..dim] {
            sum += v as f64;
        }
        let mean = sum / dim_f;
        let mut var_sum = 0.0_f64;
        for &v in &data[..dim] {
            let d = (v as f64) - mean;
            var_sum += d * d;
        }
        let inv_std = (1.0 / (var_sum / dim_f + (eps as f64)).sqrt()) as f32;
        let mean_f32 = mean as f32;
        for i in 0..dim {
            data[i] = (data[i] - mean_f32) * inv_std * weight[i] + bias[i];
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
    pub(super) unsafe fn hsum_ps(v: __m256) -> f32 {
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

    /// # Safety
    /// Caller must ensure `avx2`+`fma` and valid buffer lengths for `(in_dim, out_dim)`.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn linear_into(
        in_dim: usize,
        out_dim: usize,
        weight: &[f32],
        bias: &[f32],
        input: &[f32],
        out: &mut [f32],
    ) {
        let w_ptr = weight.as_ptr();
        let x_ptr = input.as_ptr();
        let mut oc = 0;

        while oc + 4 <= out_dim {
            let wr0 = w_ptr.add(oc * in_dim);
            let wr1 = w_ptr.add((oc + 1) * in_dim);
            let wr2 = w_ptr.add((oc + 2) * in_dim);
            let wr3 = w_ptr.add((oc + 3) * in_dim);

            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            let mut b0 = _mm256_setzero_ps();
            let mut b1 = _mm256_setzero_ps();
            let mut b2 = _mm256_setzero_ps();
            let mut b3 = _mm256_setzero_ps();

            let mut ic = 0;
            while ic + 16 <= in_dim {
                let x0 = _mm256_loadu_ps(x_ptr.add(ic));
                let x1 = _mm256_loadu_ps(x_ptr.add(ic + 8));
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(wr0.add(ic)), x0, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(wr1.add(ic)), x0, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(wr2.add(ic)), x0, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(wr3.add(ic)), x0, a3);
                b0 = _mm256_fmadd_ps(_mm256_loadu_ps(wr0.add(ic + 8)), x1, b0);
                b1 = _mm256_fmadd_ps(_mm256_loadu_ps(wr1.add(ic + 8)), x1, b1);
                b2 = _mm256_fmadd_ps(_mm256_loadu_ps(wr2.add(ic + 8)), x1, b2);
                b3 = _mm256_fmadd_ps(_mm256_loadu_ps(wr3.add(ic + 8)), x1, b3);
                ic += 16;
            }
            if ic + 8 <= in_dim {
                let x0 = _mm256_loadu_ps(x_ptr.add(ic));
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(wr0.add(ic)), x0, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(wr1.add(ic)), x0, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(wr2.add(ic)), x0, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(wr3.add(ic)), x0, a3);
                ic += 8;
            }

            let mut s0 = hsum_ps(_mm256_add_ps(a0, b0)) + bias[oc];
            let mut s1 = hsum_ps(_mm256_add_ps(a1, b1)) + bias[oc + 1];
            let mut s2 = hsum_ps(_mm256_add_ps(a2, b2)) + bias[oc + 2];
            let mut s3 = hsum_ps(_mm256_add_ps(a3, b3)) + bias[oc + 3];
            while ic < in_dim {
                let xv = *x_ptr.add(ic);
                s0 += *wr0.add(ic) * xv;
                s1 += *wr1.add(ic) * xv;
                s2 += *wr2.add(ic) * xv;
                s3 += *wr3.add(ic) * xv;
                ic += 1;
            }
            *out.get_unchecked_mut(oc) = s0;
            *out.get_unchecked_mut(oc + 1) = s1;
            *out.get_unchecked_mut(oc + 2) = s2;
            *out.get_unchecked_mut(oc + 3) = s3;
            oc += 4;
        }

        while oc < out_dim {
            let w_row = std::slice::from_raw_parts(w_ptr.add(oc * in_dim), in_dim);
            *out.get_unchecked_mut(oc) = dot_f32(w_row, &input[..in_dim]) + bias[oc];
            oc += 1;
        }
    }

    /// # Safety
    /// Caller must ensure `avx2`+`fma` and valid buffer lengths for `(in_dim, out_dim, n_tokens)`.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn linear_batch_into(
        in_dim: usize,
        out_dim: usize,
        n_tokens: usize,
        weight: &[f32],
        bias: &[f32],
        inputs: &[f32],
        outs: &mut [f32],
    ) {
        if n_tokens == 1 {
            linear_into(in_dim, out_dim, weight, bias, inputs, outs);
            return;
        }
        let w_ptr = weight.as_ptr();
        let x_ptr = inputs.as_ptr();
        let o_ptr = outs.as_mut_ptr();
        let mut oc = 0;

        while oc + 4 <= out_dim {
            let wr0 = w_ptr.add(oc * in_dim);
            let wr1 = w_ptr.add((oc + 1) * in_dim);
            let wr2 = w_ptr.add((oc + 2) * in_dim);
            let wr3 = w_ptr.add((oc + 3) * in_dim);
            let b0 = bias[oc];
            let b1 = bias[oc + 1];
            let b2 = bias[oc + 2];
            let b3 = bias[oc + 3];

            let mut t = 0;
            while t + 2 <= n_tokens {
                let xt0 = x_ptr.add(t * in_dim);
                let xt1 = x_ptr.add((t + 1) * in_dim);

                let mut a00 = _mm256_setzero_ps();
                let mut a01 = _mm256_setzero_ps();
                let mut a02 = _mm256_setzero_ps();
                let mut a03 = _mm256_setzero_ps();
                let mut a10 = _mm256_setzero_ps();
                let mut a11 = _mm256_setzero_ps();
                let mut a12 = _mm256_setzero_ps();
                let mut a13 = _mm256_setzero_ps();

                let mut ic = 0;
                while ic + 8 <= in_dim {
                    let vx0 = _mm256_loadu_ps(xt0.add(ic));
                    let vx1 = _mm256_loadu_ps(xt1.add(ic));
                    let vw0 = _mm256_loadu_ps(wr0.add(ic));
                    let vw1 = _mm256_loadu_ps(wr1.add(ic));
                    let vw2 = _mm256_loadu_ps(wr2.add(ic));
                    let vw3 = _mm256_loadu_ps(wr3.add(ic));

                    a00 = _mm256_fmadd_ps(vw0, vx0, a00);
                    a01 = _mm256_fmadd_ps(vw1, vx0, a01);
                    a02 = _mm256_fmadd_ps(vw2, vx0, a02);
                    a03 = _mm256_fmadd_ps(vw3, vx0, a03);

                    a10 = _mm256_fmadd_ps(vw0, vx1, a10);
                    a11 = _mm256_fmadd_ps(vw1, vx1, a11);
                    a12 = _mm256_fmadd_ps(vw2, vx1, a12);
                    a13 = _mm256_fmadd_ps(vw3, vx1, a13);
                    ic += 8;
                }

                let mut s00 = hsum_ps(a00) + b0;
                let mut s01 = hsum_ps(a01) + b1;
                let mut s02 = hsum_ps(a02) + b2;
                let mut s03 = hsum_ps(a03) + b3;
                let mut s10 = hsum_ps(a10) + b0;
                let mut s11 = hsum_ps(a11) + b1;
                let mut s12 = hsum_ps(a12) + b2;
                let mut s13 = hsum_ps(a13) + b3;

                while ic < in_dim {
                    let xv0 = *xt0.add(ic);
                    let xv1 = *xt1.add(ic);
                    let wv0 = *wr0.add(ic);
                    let wv1 = *wr1.add(ic);
                    let wv2 = *wr2.add(ic);
                    let wv3 = *wr3.add(ic);
                    s00 += wv0 * xv0;
                    s01 += wv1 * xv0;
                    s02 += wv2 * xv0;
                    s03 += wv3 * xv0;
                    s10 += wv0 * xv1;
                    s11 += wv1 * xv1;
                    s12 += wv2 * xv1;
                    s13 += wv3 * xv1;
                    ic += 1;
                }

                let ot0 = o_ptr.add(t * out_dim + oc);
                let ot1 = o_ptr.add((t + 1) * out_dim + oc);
                *ot0 = s00;
                *ot0.add(1) = s01;
                *ot0.add(2) = s02;
                *ot0.add(3) = s03;
                *ot1 = s10;
                *ot1.add(1) = s11;
                *ot1.add(2) = s12;
                *ot1.add(3) = s13;
                t += 2;
            }

            if t < n_tokens {
                let xt0 = x_ptr.add(t * in_dim);
                let mut a0 = _mm256_setzero_ps();
                let mut a1 = _mm256_setzero_ps();
                let mut a2 = _mm256_setzero_ps();
                let mut a3 = _mm256_setzero_ps();
                let mut ic = 0;
                while ic + 8 <= in_dim {
                    let vx = _mm256_loadu_ps(xt0.add(ic));
                    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(wr0.add(ic)), vx, a0);
                    a1 = _mm256_fmadd_ps(_mm256_loadu_ps(wr1.add(ic)), vx, a1);
                    a2 = _mm256_fmadd_ps(_mm256_loadu_ps(wr2.add(ic)), vx, a2);
                    a3 = _mm256_fmadd_ps(_mm256_loadu_ps(wr3.add(ic)), vx, a3);
                    ic += 8;
                }
                let mut s0 = hsum_ps(a0) + b0;
                let mut s1 = hsum_ps(a1) + b1;
                let mut s2 = hsum_ps(a2) + b2;
                let mut s3 = hsum_ps(a3) + b3;
                while ic < in_dim {
                    let xv = *xt0.add(ic);
                    s0 += *wr0.add(ic) * xv;
                    s1 += *wr1.add(ic) * xv;
                    s2 += *wr2.add(ic) * xv;
                    s3 += *wr3.add(ic) * xv;
                    ic += 1;
                }
                let ot = o_ptr.add(t * out_dim + oc);
                *ot = s0;
                *ot.add(1) = s1;
                *ot.add(2) = s2;
                *ot.add(3) = s3;
            }
            oc += 4;
        }

        while oc < out_dim {
            let w_row = std::slice::from_raw_parts(w_ptr.add(oc * in_dim), in_dim);
            let bo = bias[oc];
            for t in 0..n_tokens {
                let xt = std::slice::from_raw_parts(x_ptr.add(t * in_dim), in_dim);
                *o_ptr.add(t * out_dim + oc) = dot_f32(w_row, xt) + bo;
            }
            oc += 1;
        }
    }

    /// # Safety
    /// Caller must ensure `avx2`+`fma` and valid buffer lengths for `dim`.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn layer_norm_into(
        dim: usize,
        eps: f32,
        weight: &[f32],
        bias: &[f32],
        input: &[f32],
        out: &mut [f32],
    ) {
        let (mean_f32, inv_std) = group_mean_inv_std(&input[..dim], eps);
        let vmean = _mm256_set1_ps(mean_f32);
        let vinv = _mm256_set1_ps(inv_std);
        let px = input.as_ptr();
        let pw = weight.as_ptr();
        let pb = bias.as_ptr();
        let po = out.as_mut_ptr();
        let mut i = 0;
        while i + 8 <= dim {
            let x = _mm256_loadu_ps(px.add(i));
            let n = _mm256_mul_ps(_mm256_sub_ps(x, vmean), vinv);
            let y = _mm256_fmadd_ps(n, _mm256_loadu_ps(pw.add(i)), _mm256_loadu_ps(pb.add(i)));
            _mm256_storeu_ps(po.add(i), y);
            i += 8;
        }
        while i < dim {
            *po.add(i) = (*px.add(i) - mean_f32) * inv_std * *pw.add(i) + *pb.add(i);
            i += 1;
        }
    }

    /// # Safety
    /// Caller must ensure `avx2`+`fma` and valid buffer lengths for `dim`.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn layer_norm_inplace(
        dim: usize,
        eps: f32,
        weight: &[f32],
        bias: &[f32],
        data: &mut [f32],
    ) {
        let (mean_f32, inv_std) = group_mean_inv_std(&data[..dim], eps);
        let vmean = _mm256_set1_ps(mean_f32);
        let vinv = _mm256_set1_ps(inv_std);
        let pd = data.as_mut_ptr();
        let pw = weight.as_ptr();
        let pb = bias.as_ptr();
        let mut i = 0;
        while i + 8 <= dim {
            let x = _mm256_loadu_ps(pd.add(i));
            let n = _mm256_mul_ps(_mm256_sub_ps(x, vmean), vinv);
            let y = _mm256_fmadd_ps(n, _mm256_loadu_ps(pw.add(i)), _mm256_loadu_ps(pb.add(i)));
            _mm256_storeu_ps(pd.add(i), y);
            i += 8;
        }
        while i < dim {
            *pd.add(i) = (*pd.add(i) - mean_f32) * inv_std * *pw.add(i) + *pb.add(i);
            i += 1;
        }
    }

    /// # Safety
    /// Caller must ensure `avx2`+`fma`, `d_model == n_heads * 16`, and valid buffer bounds.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn mha_attend_head16_into(
        q_len: usize,
        k_len: usize,
        d_model: usize,
        n_heads: usize,
        scale: f32,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        pb_weight: Option<&[f32]>,
        pair_rel: Option<&[[f32; 4]]>,
        attn_out: &mut [f32],
        scores: &mut [f32],
    ) {
        let qp = q.as_ptr();
        let kp = k.as_ptr();
        let vp = v.as_ptr();
        let op = attn_out.as_mut_ptr();
        let sp = scores.as_mut_ptr();

        for i in 0..q_len {
            let qi = qp.add(i * d_model);
            let oi = op.add(i * d_model);
            for h in 0..n_heads {
                let h_off = h * 16;
                let vq0 = _mm256_loadu_ps(qi.add(h_off));
                let vq1 = _mm256_loadu_ps(qi.add(h_off + 8));

                let mut max_s = f32::NEG_INFINITY;
                if let (Some(pb), Some(pr)) = (pb_weight, pair_rel) {
                    let wh = &pb[h * 4..(h + 1) * 4];
                    let (w0, w1, w2, w3) = (wh[0], wh[1], wh[2], wh[3]);
                    let pr_base = i * k_len;
                    for j in 0..k_len {
                        let kj = kp.add(j * d_model + h_off);
                        let acc = _mm256_fmadd_ps(
                            vq1,
                            _mm256_loadu_ps(kj.add(8)),
                            _mm256_mul_ps(vq0, _mm256_loadu_ps(kj)),
                        );
                        let p = pr.get_unchecked(pr_base + j);
                        let s =
                            hsum_ps(acc) * scale + (w0 * p[0] + w1 * p[1] + w2 * p[2] + w3 * p[3]);
                        *sp.add(j) = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                } else {
                    for j in 0..k_len {
                        let kj = kp.add(j * d_model + h_off);
                        let acc = _mm256_fmadd_ps(
                            vq1,
                            _mm256_loadu_ps(kj.add(8)),
                            _mm256_mul_ps(vq0, _mm256_loadu_ps(kj)),
                        );
                        let s = hsum_ps(acc) * scale;
                        *sp.add(j) = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                }

                let vmax = _mm256_set1_ps(max_s);
                let mut vsum = _mm256_setzero_ps();
                let mut j = 0;
                while j + 8 <= k_len {
                    let e = fast_exp_ps(_mm256_sub_ps(_mm256_loadu_ps(sp.add(j)), vmax));
                    _mm256_storeu_ps(sp.add(j), e);
                    vsum = _mm256_add_ps(vsum, e);
                    j += 8;
                }
                let mut sum_exp = hsum_ps(vsum);
                while j < k_len {
                    let e = (*sp.add(j) - max_s).exp();
                    *sp.add(j) = e;
                    sum_exp += e;
                    j += 1;
                }
                let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };

                let mut vo0 = _mm256_setzero_ps();
                let mut vo1 = _mm256_setzero_ps();
                for jj in 0..k_len {
                    let w = _mm256_set1_ps(*sp.add(jj) * inv_sum);
                    let vj = vp.add(jj * d_model + h_off);
                    vo0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vj), vo0);
                    vo1 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vj.add(8)), vo1);
                }
                _mm256_storeu_ps(oi.add(h_off), vo0);
                _mm256_storeu_ps(oi.add(h_off + 8), vo1);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx512 {
    use super::avx2::fast_exp_ps;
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
        _mm512_scalef_ps(p, k)
    }

    #[inline]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn silu_ps_512(x: __m512) -> __m512 {
        let neg_x = _mm512_sub_ps(_mm512_setzero_ps(), x);
        let e = fast_exp_ps_512(neg_x);
        let denom = _mm512_add_ps(_mm512_set1_ps(1.0), e);
        let two = _mm512_set1_ps(2.0);
        let r = _mm512_rcp14_ps(denom);
        let rcp = _mm512_mul_ps(r, _mm512_fnmadd_ps(denom, r, two));
        _mm512_mul_ps(x, rcp)
    }

    #[inline]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn silu_4x_512(
        a: __m512,
        b: __m512,
        c: __m512,
        d: __m512,
    ) -> (__m512, __m512, __m512, __m512) {
        let clamp_hi = _mm512_set1_ps(88.0);
        let clamp_lo = _mm512_set1_ps(-88.0);
        let zero = _mm512_setzero_ps();
        let xa = _mm512_max_ps(_mm512_min_ps(_mm512_sub_ps(zero, a), clamp_hi), clamp_lo);
        let xb = _mm512_max_ps(_mm512_min_ps(_mm512_sub_ps(zero, b), clamp_hi), clamp_lo);
        let xc = _mm512_max_ps(_mm512_min_ps(_mm512_sub_ps(zero, c), clamp_hi), clamp_lo);
        let xd = _mm512_max_ps(_mm512_min_ps(_mm512_sub_ps(zero, d), clamp_hi), clamp_lo);

        let log2e = _mm512_set1_ps(std::f32::consts::LOG2_E);
        #[allow(clippy::excessive_precision)]
        let ln2_hi = _mm512_set1_ps(0.693145751953125_f32);
        #[allow(clippy::excessive_precision)]
        let ln2_lo = _mm512_set1_ps(1.4286068203094172e-6_f32);

        let ka = _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
            _mm512_mul_ps(xa, log2e),
        );
        let kb = _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
            _mm512_mul_ps(xb, log2e),
        );
        let kc = _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
            _mm512_mul_ps(xc, log2e),
        );
        let kd = _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
            _mm512_mul_ps(xd, log2e),
        );
        let ra = _mm512_fnmadd_ps(ka, ln2_lo, _mm512_fnmadd_ps(ka, ln2_hi, xa));
        let rb = _mm512_fnmadd_ps(kb, ln2_lo, _mm512_fnmadd_ps(kb, ln2_hi, xb));
        let rc = _mm512_fnmadd_ps(kc, ln2_lo, _mm512_fnmadd_ps(kc, ln2_hi, xc));
        let rd = _mm512_fnmadd_ps(kd, ln2_lo, _mm512_fnmadd_ps(kd, ln2_hi, xd));

        let c6 = _mm512_set1_ps(1.0 / 720.0);
        let c5 = _mm512_set1_ps(1.0 / 120.0);
        let c4 = _mm512_set1_ps(1.0 / 24.0);
        let c3 = _mm512_set1_ps(1.0 / 6.0);
        let c2 = _mm512_set1_ps(0.5);
        let one = _mm512_set1_ps(1.0);

        let mut pa = _mm512_fmadd_ps(c6, ra, c5);
        let mut pb = _mm512_fmadd_ps(c6, rb, c5);
        let mut pc = _mm512_fmadd_ps(c6, rc, c5);
        let mut pd = _mm512_fmadd_ps(c6, rd, c5);
        pa = _mm512_fmadd_ps(pa, ra, c4);
        pb = _mm512_fmadd_ps(pb, rb, c4);
        pc = _mm512_fmadd_ps(pc, rc, c4);
        pd = _mm512_fmadd_ps(pd, rd, c4);
        pa = _mm512_fmadd_ps(pa, ra, c3);
        pb = _mm512_fmadd_ps(pb, rb, c3);
        pc = _mm512_fmadd_ps(pc, rc, c3);
        pd = _mm512_fmadd_ps(pd, rd, c3);
        pa = _mm512_fmadd_ps(pa, ra, c2);
        pb = _mm512_fmadd_ps(pb, rb, c2);
        pc = _mm512_fmadd_ps(pc, rc, c2);
        pd = _mm512_fmadd_ps(pd, rd, c2);
        pa = _mm512_fmadd_ps(pa, ra, one);
        pb = _mm512_fmadd_ps(pb, rb, one);
        pc = _mm512_fmadd_ps(pc, rc, one);
        pd = _mm512_fmadd_ps(pd, rd, one);
        pa = _mm512_fmadd_ps(pa, ra, one);
        pb = _mm512_fmadd_ps(pb, rb, one);
        pc = _mm512_fmadd_ps(pc, rc, one);
        pd = _mm512_fmadd_ps(pd, rd, one);

        let da = _mm512_add_ps(_mm512_scalef_ps(pa, ka), one);
        let db = _mm512_add_ps(_mm512_scalef_ps(pb, kb), one);
        let dc = _mm512_add_ps(_mm512_scalef_ps(pc, kc), one);
        let dd = _mm512_add_ps(_mm512_scalef_ps(pd, kd), one);

        let two = _mm512_set1_ps(2.0);
        let r0 = _mm512_rcp14_ps(da);
        let r1 = _mm512_rcp14_ps(db);
        let r2 = _mm512_rcp14_ps(dc);
        let r3 = _mm512_rcp14_ps(dd);
        let ia = _mm512_mul_ps(r0, _mm512_fnmadd_ps(da, r0, two));
        let ib = _mm512_mul_ps(r1, _mm512_fnmadd_ps(db, r1, two));
        let ic = _mm512_mul_ps(r2, _mm512_fnmadd_ps(dc, r2, two));
        let id = _mm512_mul_ps(r3, _mm512_fnmadd_ps(dd, r3, two));
        (
            _mm512_mul_ps(a, ia),
            _mm512_mul_ps(b, ib),
            _mm512_mul_ps(c, ic),
            _mm512_mul_ps(d, id),
        )
    }

    #[inline]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn hsum4_512_ps(v0: __m512, v1: __m512, v2: __m512, v3: __m512) -> __m128 {
        let h0 = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(v0)));
        let h1 = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(v1)));
        let h2 = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(v2)));
        let h3 = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(v3)));
        let a0 = _mm256_add_ps(_mm512_castps512_ps256(v0), h0);
        let a1 = _mm256_add_ps(_mm512_castps512_ps256(v1), h1);
        let a2 = _mm256_add_ps(_mm512_castps512_ps256(v2), h2);
        let a3 = _mm256_add_ps(_mm512_castps512_ps256(v3), h3);
        let q0 = _mm_add_ps(_mm256_castps256_ps128(a0), _mm256_extractf128_ps::<1>(a0));
        let q1 = _mm_add_ps(_mm256_castps256_ps128(a1), _mm256_extractf128_ps::<1>(a1));
        let q2 = _mm_add_ps(_mm256_castps256_ps128(a2), _mm256_extractf128_ps::<1>(a2));
        let q3 = _mm_add_ps(_mm256_castps256_ps128(a3), _mm256_extractf128_ps::<1>(a3));
        let t0 = _mm_unpacklo_ps(q0, q1);
        let t1 = _mm_unpackhi_ps(q0, q1);
        let t2 = _mm_unpacklo_ps(q2, q3);
        let t3 = _mm_unpackhi_ps(q2, q3);
        let c0 = _mm_movelh_ps(t0, t2);
        let c1 = _mm_movehl_ps(t2, t0);
        let c2 = _mm_movelh_ps(t1, t3);
        let c3 = _mm_movehl_ps(t3, t1);
        _mm_add_ps(_mm_add_ps(c0, c1), _mm_add_ps(c2, c3))
    }

    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn silu_inplace(xs: &mut [f32]) {
        let len = xs.len();
        let ptr = xs.as_mut_ptr();
        let mut i = 0usize;
        while i + 16 <= len {
            let v = _mm512_loadu_ps(ptr.add(i));
            _mm512_storeu_ps(ptr.add(i), silu_ps_512(v));
            i += 16;
        }
        if i + 8 <= len {
            let v = _mm256_loadu_ps(ptr.add(i));
            let neg_v = _mm256_sub_ps(_mm256_setzero_ps(), v);
            let denom = _mm256_add_ps(_mm256_set1_ps(1.0), fast_exp_ps(neg_v));
            _mm256_storeu_ps(ptr.add(i), _mm256_div_ps(v, denom));
            i += 8;
        }
        while i < len {
            let x = *ptr.add(i);
            *ptr.add(i) = x / (1.0 + (-x).exp());
            i += 1;
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn emit_linear16<const FUSE: u8>(ptr: *mut f32, v: __m512) {
        if FUSE == 1 {
            _mm512_storeu_ps(ptr, silu_ps_512(v));
        } else if FUSE == 2 {
            _mm512_storeu_ps(ptr, _mm512_add_ps(_mm512_loadu_ps(ptr), v));
        } else {
            _mm512_storeu_ps(ptr, v);
        }
    }

    /// AVX-512F batched linear layer for `[out_dim / 16, in_dim, 16]` packed weights.
    /// `FUSE`: 0 = overwrite, 1 = overwrite with SiLU, 2 = accumulate (`+=`) into `outs`.
    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn linear_packed16_batch_into<const FUSE: u8>(
        in_dim: usize,
        out_dim: usize,
        n_tokens: usize,
        packed_w: &[f32],
        bias: &[f32],
        inputs: &[f32],
        outs: &mut [f32],
    ) {
        let pw = packed_w.as_ptr();
        let bp = bias.as_ptr();
        let xp = inputs.as_ptr();
        let op = outs.as_mut_ptr();
        let n_blk = out_dim / 16;

        let mut ob = 0usize;
        while ob + 4 <= n_blk {
            let w0_base = pw.add(ob * in_dim * 16);
            let w1_base = w0_base.add(in_dim * 16);
            let w2_base = w1_base.add(in_dim * 16);
            let w3_base = w2_base.add(in_dim * 16);
            let oc0 = ob * 16;

            let mut t = 0usize;
            while t + 6 <= n_tokens {
                let b0 = _mm512_loadu_ps(bp.add(oc0));
                let b1 = _mm512_loadu_ps(bp.add(oc0 + 16));
                let b2 = _mm512_loadu_ps(bp.add(oc0 + 32));
                let b3 = _mm512_loadu_ps(bp.add(oc0 + 48));
                let mut a00 = b0;
                let mut a01 = b1;
                let mut a02 = b2;
                let mut a03 = b3;
                let mut a10 = b0;
                let mut a11 = b1;
                let mut a12 = b2;
                let mut a13 = b3;
                let mut a20 = b0;
                let mut a21 = b1;
                let mut a22 = b2;
                let mut a23 = b3;
                let mut a30 = b0;
                let mut a31 = b1;
                let mut a32 = b2;
                let mut a33 = b3;
                let mut a40 = b0;
                let mut a41 = b1;
                let mut a42 = b2;
                let mut a43 = b3;
                let mut a50 = b0;
                let mut a51 = b1;
                let mut a52 = b2;
                let mut a53 = b3;
                let xt0 = xp.add(t * in_dim);
                let xt1 = xt0.add(in_dim);
                let xt2 = xt1.add(in_dim);
                let xt3 = xt2.add(in_dim);
                let xt4 = xt3.add(in_dim);
                let xt5 = xt4.add(in_dim);
                // 24 acc + 4 w + 2 pipelined x = 30 ZMM <= 32 ZMM (zero stack spills).
                for ic in 0..in_dim {
                    let w_off = ic * 16;
                    let w0 = _mm512_loadu_ps(w0_base.add(w_off));
                    let w1 = _mm512_loadu_ps(w1_base.add(w_off));
                    let w2 = _mm512_loadu_ps(w2_base.add(w_off));
                    let w3 = _mm512_loadu_ps(w3_base.add(w_off));
                    let x0 = _mm512_set1_ps(*xt0.add(ic));
                    let x1 = _mm512_set1_ps(*xt1.add(ic));
                    a00 = _mm512_fmadd_ps(w0, x0, a00);
                    a01 = _mm512_fmadd_ps(w1, x0, a01);
                    a02 = _mm512_fmadd_ps(w2, x0, a02);
                    a03 = _mm512_fmadd_ps(w3, x0, a03);
                    a10 = _mm512_fmadd_ps(w0, x1, a10);
                    a11 = _mm512_fmadd_ps(w1, x1, a11);
                    a12 = _mm512_fmadd_ps(w2, x1, a12);
                    a13 = _mm512_fmadd_ps(w3, x1, a13);
                    let x2 = _mm512_set1_ps(*xt2.add(ic));
                    let x3 = _mm512_set1_ps(*xt3.add(ic));
                    a20 = _mm512_fmadd_ps(w0, x2, a20);
                    a21 = _mm512_fmadd_ps(w1, x2, a21);
                    a22 = _mm512_fmadd_ps(w2, x2, a22);
                    a23 = _mm512_fmadd_ps(w3, x2, a23);
                    a30 = _mm512_fmadd_ps(w0, x3, a30);
                    a31 = _mm512_fmadd_ps(w1, x3, a31);
                    a32 = _mm512_fmadd_ps(w2, x3, a32);
                    a33 = _mm512_fmadd_ps(w3, x3, a33);
                    let x4 = _mm512_set1_ps(*xt4.add(ic));
                    let x5 = _mm512_set1_ps(*xt5.add(ic));
                    a40 = _mm512_fmadd_ps(w0, x4, a40);
                    a41 = _mm512_fmadd_ps(w1, x4, a41);
                    a42 = _mm512_fmadd_ps(w2, x4, a42);
                    a43 = _mm512_fmadd_ps(w3, x4, a43);
                    a50 = _mm512_fmadd_ps(w0, x5, a50);
                    a51 = _mm512_fmadd_ps(w1, x5, a51);
                    a52 = _mm512_fmadd_ps(w2, x5, a52);
                    a53 = _mm512_fmadd_ps(w3, x5, a53);
                }
                let ot0 = op.add(t * out_dim + oc0);
                let ot1 = ot0.add(out_dim);
                let ot2 = ot1.add(out_dim);
                let ot3 = ot2.add(out_dim);
                let ot4 = ot3.add(out_dim);
                let ot5 = ot4.add(out_dim);
                if FUSE == 1 {
                    let (y00, y01, y02, y03) = silu_4x_512(a00, a01, a02, a03);
                    _mm512_storeu_ps(ot0, y00);
                    _mm512_storeu_ps(ot0.add(16), y01);
                    _mm512_storeu_ps(ot0.add(32), y02);
                    _mm512_storeu_ps(ot0.add(48), y03);
                    let (y10, y11, y12, y13) = silu_4x_512(a10, a11, a12, a13);
                    _mm512_storeu_ps(ot1, y10);
                    _mm512_storeu_ps(ot1.add(16), y11);
                    _mm512_storeu_ps(ot1.add(32), y12);
                    _mm512_storeu_ps(ot1.add(48), y13);
                    let (y20, y21, y22, y23) = silu_4x_512(a20, a21, a22, a23);
                    _mm512_storeu_ps(ot2, y20);
                    _mm512_storeu_ps(ot2.add(16), y21);
                    _mm512_storeu_ps(ot2.add(32), y22);
                    _mm512_storeu_ps(ot2.add(48), y23);
                    let (y30, y31, y32, y33) = silu_4x_512(a30, a31, a32, a33);
                    _mm512_storeu_ps(ot3, y30);
                    _mm512_storeu_ps(ot3.add(16), y31);
                    _mm512_storeu_ps(ot3.add(32), y32);
                    _mm512_storeu_ps(ot3.add(48), y33);
                    let (y40, y41, y42, y43) = silu_4x_512(a40, a41, a42, a43);
                    _mm512_storeu_ps(ot4, y40);
                    _mm512_storeu_ps(ot4.add(16), y41);
                    _mm512_storeu_ps(ot4.add(32), y42);
                    _mm512_storeu_ps(ot4.add(48), y43);
                    let (y50, y51, y52, y53) = silu_4x_512(a50, a51, a52, a53);
                    _mm512_storeu_ps(ot5, y50);
                    _mm512_storeu_ps(ot5.add(16), y51);
                    _mm512_storeu_ps(ot5.add(32), y52);
                    _mm512_storeu_ps(ot5.add(48), y53);
                } else {
                    emit_linear16::<FUSE>(ot0, a00);
                    emit_linear16::<FUSE>(ot0.add(16), a01);
                    emit_linear16::<FUSE>(ot0.add(32), a02);
                    emit_linear16::<FUSE>(ot0.add(48), a03);
                    emit_linear16::<FUSE>(ot1, a10);
                    emit_linear16::<FUSE>(ot1.add(16), a11);
                    emit_linear16::<FUSE>(ot1.add(32), a12);
                    emit_linear16::<FUSE>(ot1.add(48), a13);
                    emit_linear16::<FUSE>(ot2, a20);
                    emit_linear16::<FUSE>(ot2.add(16), a21);
                    emit_linear16::<FUSE>(ot2.add(32), a22);
                    emit_linear16::<FUSE>(ot2.add(48), a23);
                    emit_linear16::<FUSE>(ot3, a30);
                    emit_linear16::<FUSE>(ot3.add(16), a31);
                    emit_linear16::<FUSE>(ot3.add(32), a32);
                    emit_linear16::<FUSE>(ot3.add(48), a33);
                    emit_linear16::<FUSE>(ot4, a40);
                    emit_linear16::<FUSE>(ot4.add(16), a41);
                    emit_linear16::<FUSE>(ot4.add(32), a42);
                    emit_linear16::<FUSE>(ot4.add(48), a43);
                    emit_linear16::<FUSE>(ot5, a50);
                    emit_linear16::<FUSE>(ot5.add(16), a51);
                    emit_linear16::<FUSE>(ot5.add(32), a52);
                    emit_linear16::<FUSE>(ot5.add(48), a53);
                }
                t += 6;
            }
            if t < n_tokens {
                let b0 = _mm512_loadu_ps(bp.add(oc0));
                let b1 = _mm512_loadu_ps(bp.add(oc0 + 16));
                let b2 = _mm512_loadu_ps(bp.add(oc0 + 32));
                let b3 = _mm512_loadu_ps(bp.add(oc0 + 48));
                while t + 4 <= n_tokens {
                    let mut a00 = b0;
                    let mut a01 = b1;
                    let mut a02 = b2;
                    let mut a03 = b3;
                    let mut a10 = b0;
                    let mut a11 = b1;
                    let mut a12 = b2;
                    let mut a13 = b3;
                    let mut a20 = b0;
                    let mut a21 = b1;
                    let mut a22 = b2;
                    let mut a23 = b3;
                    let mut a30 = b0;
                    let mut a31 = b1;
                    let mut a32 = b2;
                    let mut a33 = b3;
                    let xt0 = xp.add(t * in_dim);
                    let xt1 = xt0.add(in_dim);
                    let xt2 = xt1.add(in_dim);
                    let xt3 = xt2.add(in_dim);
                    for ic in 0..in_dim {
                        let w_off = ic * 16;
                        let w0 = _mm512_loadu_ps(w0_base.add(w_off));
                        let w1 = _mm512_loadu_ps(w1_base.add(w_off));
                        let w2 = _mm512_loadu_ps(w2_base.add(w_off));
                        let w3 = _mm512_loadu_ps(w3_base.add(w_off));
                        let x0 = _mm512_set1_ps(*xt0.add(ic));
                        let x1 = _mm512_set1_ps(*xt1.add(ic));
                        let x2 = _mm512_set1_ps(*xt2.add(ic));
                        let x3 = _mm512_set1_ps(*xt3.add(ic));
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
                    let ot0 = op.add(t * out_dim + oc0);
                    let ot1 = ot0.add(out_dim);
                    let ot2 = ot1.add(out_dim);
                    let ot3 = ot2.add(out_dim);
                    if FUSE == 1 {
                        let (y00, y01, y02, y03) = silu_4x_512(a00, a01, a02, a03);
                        _mm512_storeu_ps(ot0, y00);
                        _mm512_storeu_ps(ot0.add(16), y01);
                        _mm512_storeu_ps(ot0.add(32), y02);
                        _mm512_storeu_ps(ot0.add(48), y03);
                        let (y10, y11, y12, y13) = silu_4x_512(a10, a11, a12, a13);
                        _mm512_storeu_ps(ot1, y10);
                        _mm512_storeu_ps(ot1.add(16), y11);
                        _mm512_storeu_ps(ot1.add(32), y12);
                        _mm512_storeu_ps(ot1.add(48), y13);
                        let (y20, y21, y22, y23) = silu_4x_512(a20, a21, a22, a23);
                        _mm512_storeu_ps(ot2, y20);
                        _mm512_storeu_ps(ot2.add(16), y21);
                        _mm512_storeu_ps(ot2.add(32), y22);
                        _mm512_storeu_ps(ot2.add(48), y23);
                        let (y30, y31, y32, y33) = silu_4x_512(a30, a31, a32, a33);
                        _mm512_storeu_ps(ot3, y30);
                        _mm512_storeu_ps(ot3.add(16), y31);
                        _mm512_storeu_ps(ot3.add(32), y32);
                        _mm512_storeu_ps(ot3.add(48), y33);
                    } else {
                        emit_linear16::<FUSE>(ot0, a00);
                        emit_linear16::<FUSE>(ot0.add(16), a01);
                        emit_linear16::<FUSE>(ot0.add(32), a02);
                        emit_linear16::<FUSE>(ot0.add(48), a03);
                        emit_linear16::<FUSE>(ot1, a10);
                        emit_linear16::<FUSE>(ot1.add(16), a11);
                        emit_linear16::<FUSE>(ot1.add(32), a12);
                        emit_linear16::<FUSE>(ot1.add(48), a13);
                        emit_linear16::<FUSE>(ot2, a20);
                        emit_linear16::<FUSE>(ot2.add(16), a21);
                        emit_linear16::<FUSE>(ot2.add(32), a22);
                        emit_linear16::<FUSE>(ot2.add(48), a23);
                        emit_linear16::<FUSE>(ot3, a30);
                        emit_linear16::<FUSE>(ot3.add(16), a31);
                        emit_linear16::<FUSE>(ot3.add(32), a32);
                        emit_linear16::<FUSE>(ot3.add(48), a33);
                    }
                    t += 4;
                }
                while t + 2 <= n_tokens {
                    let mut a00 = b0;
                    let mut a01 = b1;
                    let mut a02 = b2;
                    let mut a03 = b3;
                    let mut a10 = b0;
                    let mut a11 = b1;
                    let mut a12 = b2;
                    let mut a13 = b3;
                    let xt0 = xp.add(t * in_dim);
                    let xt1 = xt0.add(in_dim);
                    for ic in 0..in_dim {
                        let w_off = ic * 16;
                        let w0 = _mm512_loadu_ps(w0_base.add(w_off));
                        let w1 = _mm512_loadu_ps(w1_base.add(w_off));
                        let w2 = _mm512_loadu_ps(w2_base.add(w_off));
                        let w3 = _mm512_loadu_ps(w3_base.add(w_off));
                        let x0 = _mm512_set1_ps(*xt0.add(ic));
                        let x1 = _mm512_set1_ps(*xt1.add(ic));
                        a00 = _mm512_fmadd_ps(w0, x0, a00);
                        a01 = _mm512_fmadd_ps(w1, x0, a01);
                        a02 = _mm512_fmadd_ps(w2, x0, a02);
                        a03 = _mm512_fmadd_ps(w3, x0, a03);
                        a10 = _mm512_fmadd_ps(w0, x1, a10);
                        a11 = _mm512_fmadd_ps(w1, x1, a11);
                        a12 = _mm512_fmadd_ps(w2, x1, a12);
                        a13 = _mm512_fmadd_ps(w3, x1, a13);
                    }
                    let ot0 = op.add(t * out_dim + oc0);
                    let ot1 = ot0.add(out_dim);
                    if FUSE == 1 {
                        let (y00, y01, y02, y03) = silu_4x_512(a00, a01, a02, a03);
                        _mm512_storeu_ps(ot0, y00);
                        _mm512_storeu_ps(ot0.add(16), y01);
                        _mm512_storeu_ps(ot0.add(32), y02);
                        _mm512_storeu_ps(ot0.add(48), y03);
                        let (y10, y11, y12, y13) = silu_4x_512(a10, a11, a12, a13);
                        _mm512_storeu_ps(ot1, y10);
                        _mm512_storeu_ps(ot1.add(16), y11);
                        _mm512_storeu_ps(ot1.add(32), y12);
                        _mm512_storeu_ps(ot1.add(48), y13);
                    } else {
                        emit_linear16::<FUSE>(ot0, a00);
                        emit_linear16::<FUSE>(ot0.add(16), a01);
                        emit_linear16::<FUSE>(ot0.add(32), a02);
                        emit_linear16::<FUSE>(ot0.add(48), a03);
                        emit_linear16::<FUSE>(ot1, a10);
                        emit_linear16::<FUSE>(ot1.add(16), a11);
                        emit_linear16::<FUSE>(ot1.add(32), a12);
                        emit_linear16::<FUSE>(ot1.add(48), a13);
                    }
                    t += 2;
                }
                if t < n_tokens {
                    let mut a0 = b0;
                    let mut a1 = b1;
                    let mut a2 = b2;
                    let mut a3 = b3;
                    let xt = xp.add(t * in_dim);
                    for ic in 0..in_dim {
                        let w_off = ic * 16;
                        let x = _mm512_set1_ps(*xt.add(ic));
                        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(w0_base.add(w_off)), x, a0);
                        a1 = _mm512_fmadd_ps(_mm512_loadu_ps(w1_base.add(w_off)), x, a1);
                        a2 = _mm512_fmadd_ps(_mm512_loadu_ps(w2_base.add(w_off)), x, a2);
                        a3 = _mm512_fmadd_ps(_mm512_loadu_ps(w3_base.add(w_off)), x, a3);
                    }
                    let ot = op.add(t * out_dim + oc0);
                    if FUSE == 1 {
                        let (y0, y1, y2, y3) = silu_4x_512(a0, a1, a2, a3);
                        _mm512_storeu_ps(ot, y0);
                        _mm512_storeu_ps(ot.add(16), y1);
                        _mm512_storeu_ps(ot.add(32), y2);
                        _mm512_storeu_ps(ot.add(48), y3);
                    } else {
                        emit_linear16::<FUSE>(ot, a0);
                        emit_linear16::<FUSE>(ot.add(16), a1);
                        emit_linear16::<FUSE>(ot.add(32), a2);
                        emit_linear16::<FUSE>(ot.add(48), a3);
                    }
                }
            }
            ob += 4;
        }
        // Register-blocked 2-block (32-col) microkernel for out_dim % 64 >= 32 (e.g. out_dim = 32, 96, 160).
        while ob + 2 <= n_blk {
            let w0_base = pw.add(ob * in_dim * 16);
            let w1_base = w0_base.add(in_dim * 16);
            let oc0 = ob * 16;
            let b0 = _mm512_loadu_ps(bp.add(oc0));
            let b1 = _mm512_loadu_ps(bp.add(oc0 + 16));
            let mut t = 0usize;
            while t + 8 <= n_tokens {
                let mut a00 = b0;
                let mut a01 = b1;
                let mut a10 = b0;
                let mut a11 = b1;
                let mut a20 = b0;
                let mut a21 = b1;
                let mut a30 = b0;
                let mut a31 = b1;
                let mut a40 = b0;
                let mut a41 = b1;
                let mut a50 = b0;
                let mut a51 = b1;
                let mut a60 = b0;
                let mut a61 = b1;
                let mut a70 = b0;
                let mut a71 = b1;
                let xt0 = xp.add(t * in_dim);
                let xt1 = xt0.add(in_dim);
                let xt2 = xt1.add(in_dim);
                let xt3 = xt2.add(in_dim);
                let xt4 = xt3.add(in_dim);
                let xt5 = xt4.add(in_dim);
                let xt6 = xt5.add(in_dim);
                let xt7 = xt6.add(in_dim);
                for ic in 0..in_dim {
                    let w_off = ic * 16;
                    let w0 = _mm512_loadu_ps(w0_base.add(w_off));
                    let w1 = _mm512_loadu_ps(w1_base.add(w_off));
                    let x0 = _mm512_set1_ps(*xt0.add(ic));
                    let x1 = _mm512_set1_ps(*xt1.add(ic));
                    a00 = _mm512_fmadd_ps(w0, x0, a00);
                    a01 = _mm512_fmadd_ps(w1, x0, a01);
                    a10 = _mm512_fmadd_ps(w0, x1, a10);
                    a11 = _mm512_fmadd_ps(w1, x1, a11);
                    let x2 = _mm512_set1_ps(*xt2.add(ic));
                    let x3 = _mm512_set1_ps(*xt3.add(ic));
                    a20 = _mm512_fmadd_ps(w0, x2, a20);
                    a21 = _mm512_fmadd_ps(w1, x2, a21);
                    a30 = _mm512_fmadd_ps(w0, x3, a30);
                    a31 = _mm512_fmadd_ps(w1, x3, a31);
                    let x4 = _mm512_set1_ps(*xt4.add(ic));
                    let x5 = _mm512_set1_ps(*xt5.add(ic));
                    a40 = _mm512_fmadd_ps(w0, x4, a40);
                    a41 = _mm512_fmadd_ps(w1, x4, a41);
                    a50 = _mm512_fmadd_ps(w0, x5, a50);
                    a51 = _mm512_fmadd_ps(w1, x5, a51);
                    let x6 = _mm512_set1_ps(*xt6.add(ic));
                    let x7 = _mm512_set1_ps(*xt7.add(ic));
                    a60 = _mm512_fmadd_ps(w0, x6, a60);
                    a61 = _mm512_fmadd_ps(w1, x6, a61);
                    a70 = _mm512_fmadd_ps(w0, x7, a70);
                    a71 = _mm512_fmadd_ps(w1, x7, a71);
                }
                let ot0 = op.add(t * out_dim + oc0);
                let ot1 = ot0.add(out_dim);
                let ot2 = ot1.add(out_dim);
                let ot3 = ot2.add(out_dim);
                let ot4 = ot3.add(out_dim);
                let ot5 = ot4.add(out_dim);
                let ot6 = ot5.add(out_dim);
                let ot7 = ot6.add(out_dim);
                if FUSE == 1 {
                    let (y00, y01, y10, y11) = silu_4x_512(a00, a01, a10, a11);
                    _mm512_storeu_ps(ot0, y00);
                    _mm512_storeu_ps(ot0.add(16), y01);
                    _mm512_storeu_ps(ot1, y10);
                    _mm512_storeu_ps(ot1.add(16), y11);
                    let (y20, y21, y30, y31) = silu_4x_512(a20, a21, a30, a31);
                    _mm512_storeu_ps(ot2, y20);
                    _mm512_storeu_ps(ot2.add(16), y21);
                    _mm512_storeu_ps(ot3, y30);
                    _mm512_storeu_ps(ot3.add(16), y31);
                    let (y40, y41, y50, y51) = silu_4x_512(a40, a41, a50, a51);
                    _mm512_storeu_ps(ot4, y40);
                    _mm512_storeu_ps(ot4.add(16), y41);
                    _mm512_storeu_ps(ot5, y50);
                    _mm512_storeu_ps(ot5.add(16), y51);
                    let (y60, y61, y70, y71) = silu_4x_512(a60, a61, a70, a71);
                    _mm512_storeu_ps(ot6, y60);
                    _mm512_storeu_ps(ot6.add(16), y61);
                    _mm512_storeu_ps(ot7, y70);
                    _mm512_storeu_ps(ot7.add(16), y71);
                } else {
                    emit_linear16::<FUSE>(ot0, a00);
                    emit_linear16::<FUSE>(ot0.add(16), a01);
                    emit_linear16::<FUSE>(ot1, a10);
                    emit_linear16::<FUSE>(ot1.add(16), a11);
                    emit_linear16::<FUSE>(ot2, a20);
                    emit_linear16::<FUSE>(ot2.add(16), a21);
                    emit_linear16::<FUSE>(ot3, a30);
                    emit_linear16::<FUSE>(ot3.add(16), a31);
                    emit_linear16::<FUSE>(ot4, a40);
                    emit_linear16::<FUSE>(ot4.add(16), a41);
                    emit_linear16::<FUSE>(ot5, a50);
                    emit_linear16::<FUSE>(ot5.add(16), a51);
                    emit_linear16::<FUSE>(ot6, a60);
                    emit_linear16::<FUSE>(ot6.add(16), a61);
                    emit_linear16::<FUSE>(ot7, a70);
                    emit_linear16::<FUSE>(ot7.add(16), a71);
                }
                t += 8;
            }
            while t + 4 <= n_tokens {
                let mut a00 = b0;
                let mut a01 = b1;
                let mut a10 = b0;
                let mut a11 = b1;
                let mut a20 = b0;
                let mut a21 = b1;
                let mut a30 = b0;
                let mut a31 = b1;
                let xt0 = xp.add(t * in_dim);
                let xt1 = xt0.add(in_dim);
                let xt2 = xt1.add(in_dim);
                let xt3 = xt2.add(in_dim);
                for ic in 0..in_dim {
                    let w_off = ic * 16;
                    let w0 = _mm512_loadu_ps(w0_base.add(w_off));
                    let w1 = _mm512_loadu_ps(w1_base.add(w_off));
                    let x0 = _mm512_set1_ps(*xt0.add(ic));
                    let x1 = _mm512_set1_ps(*xt1.add(ic));
                    let x2 = _mm512_set1_ps(*xt2.add(ic));
                    let x3 = _mm512_set1_ps(*xt3.add(ic));
                    a00 = _mm512_fmadd_ps(w0, x0, a00);
                    a01 = _mm512_fmadd_ps(w1, x0, a01);
                    a10 = _mm512_fmadd_ps(w0, x1, a10);
                    a11 = _mm512_fmadd_ps(w1, x1, a11);
                    a20 = _mm512_fmadd_ps(w0, x2, a20);
                    a21 = _mm512_fmadd_ps(w1, x2, a21);
                    a30 = _mm512_fmadd_ps(w0, x3, a30);
                    a31 = _mm512_fmadd_ps(w1, x3, a31);
                }
                let ot0 = op.add(t * out_dim + oc0);
                let ot1 = ot0.add(out_dim);
                let ot2 = ot1.add(out_dim);
                let ot3 = ot2.add(out_dim);
                if FUSE == 1 {
                    let (y00, y01, y10, y11) = silu_4x_512(a00, a01, a10, a11);
                    _mm512_storeu_ps(ot0, y00);
                    _mm512_storeu_ps(ot0.add(16), y01);
                    _mm512_storeu_ps(ot1, y10);
                    _mm512_storeu_ps(ot1.add(16), y11);
                    let (y20, y21, y30, y31) = silu_4x_512(a20, a21, a30, a31);
                    _mm512_storeu_ps(ot2, y20);
                    _mm512_storeu_ps(ot2.add(16), y21);
                    _mm512_storeu_ps(ot3, y30);
                    _mm512_storeu_ps(ot3.add(16), y31);
                } else {
                    emit_linear16::<FUSE>(ot0, a00);
                    emit_linear16::<FUSE>(ot0.add(16), a01);
                    emit_linear16::<FUSE>(ot1, a10);
                    emit_linear16::<FUSE>(ot1.add(16), a11);
                    emit_linear16::<FUSE>(ot2, a20);
                    emit_linear16::<FUSE>(ot2.add(16), a21);
                    emit_linear16::<FUSE>(ot3, a30);
                    emit_linear16::<FUSE>(ot3.add(16), a31);
                }
                t += 4;
            }
            while t < n_tokens {
                let mut a0 = b0;
                let mut a1 = b1;
                let xt = xp.add(t * in_dim);
                for ic in 0..in_dim {
                    let w_off = ic * 16;
                    let x = _mm512_set1_ps(*xt.add(ic));
                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(w0_base.add(w_off)), x, a0);
                    a1 = _mm512_fmadd_ps(_mm512_loadu_ps(w1_base.add(w_off)), x, a1);
                }
                let ot = op.add(t * out_dim + oc0);
                emit_linear16::<FUSE>(ot, a0);
                emit_linear16::<FUSE>(ot.add(16), a1);
                t += 1;
            }
            ob += 2;
        }
        while ob < n_blk {
            let w_base = pw.add(ob * in_dim * 16);
            let oc0 = ob * 16;
            let b0 = _mm512_loadu_ps(bp.add(oc0));
            let mut t = 0usize;
            while t + 4 <= n_tokens {
                let mut a0 = b0;
                let mut a1 = b0;
                let mut a2 = b0;
                let mut a3 = b0;
                let xt0 = xp.add(t * in_dim);
                let xt1 = xt0.add(in_dim);
                let xt2 = xt1.add(in_dim);
                let xt3 = xt2.add(in_dim);
                for ic in 0..in_dim {
                    let w0 = _mm512_loadu_ps(w_base.add(ic * 16));
                    a0 = _mm512_fmadd_ps(w0, _mm512_set1_ps(*xt0.add(ic)), a0);
                    a1 = _mm512_fmadd_ps(w0, _mm512_set1_ps(*xt1.add(ic)), a1);
                    a2 = _mm512_fmadd_ps(w0, _mm512_set1_ps(*xt2.add(ic)), a2);
                    a3 = _mm512_fmadd_ps(w0, _mm512_set1_ps(*xt3.add(ic)), a3);
                }
                let ot0 = op.add(t * out_dim + oc0);
                let ot1 = ot0.add(out_dim);
                let ot2 = ot1.add(out_dim);
                let ot3 = ot2.add(out_dim);
                if FUSE == 1 {
                    let (y0, y1, y2, y3) = silu_4x_512(a0, a1, a2, a3);
                    _mm512_storeu_ps(ot0, y0);
                    _mm512_storeu_ps(ot1, y1);
                    _mm512_storeu_ps(ot2, y2);
                    _mm512_storeu_ps(ot3, y3);
                } else {
                    emit_linear16::<FUSE>(ot0, a0);
                    emit_linear16::<FUSE>(ot1, a1);
                    emit_linear16::<FUSE>(ot2, a2);
                    emit_linear16::<FUSE>(ot3, a3);
                }
                t += 4;
            }
            while t < n_tokens {
                let mut a0 = b0;
                let xt = xp.add(t * in_dim);
                for ic in 0..in_dim {
                    a0 = _mm512_fmadd_ps(
                        _mm512_loadu_ps(w_base.add(ic * 16)),
                        _mm512_set1_ps(*xt.add(ic)),
                        a0,
                    );
                }
                emit_linear16::<FUSE>(op.add(t * out_dim + oc0), a0);
                t += 1;
            }
            ob += 1;
        }
    }

    /// Batched AVX-512F LayerNorm (+ optional fused SiLU) for dim = 64 or 128.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn layer_norm_batch(
        dim: usize,
        eps: f32,
        weight: &[f32],
        bias: &[f32],
        in_ptr: *const f32,
        out_ptr: *mut f32,
        n_tokens: usize,
        apply_silu: bool,
    ) {
        let wp = weight.as_ptr();
        let bp = bias.as_ptr();
        if dim == 64 {
            let lw0 = _mm512_loadu_ps(wp);
            let lw1 = _mm512_loadu_ps(wp.add(16));
            let lw2 = _mm512_loadu_ps(wp.add(32));
            let lw3 = _mm512_loadu_ps(wp.add(48));
            let lb0 = _mm512_loadu_ps(bp);
            let lb1 = _mm512_loadu_ps(bp.add(16));
            let lb2 = _mm512_loadu_ps(bp.add(32));
            let lb3 = _mm512_loadu_ps(bp.add(48));
            let inv64 = _mm_set1_ps(1.0_f32 / 64.0_f32);
            let eps4 = _mm_set1_ps(eps);
            let one4 = _mm_set1_ps(1.0_f32);

            let mut t = 0usize;
            while t + 4 <= n_tokens {
                let p0 = in_ptr.add(t * 64);
                let p1 = p0.add(64);
                let p2 = p0.add(128);
                let p3 = p0.add(192);
                let a00 = _mm512_loadu_ps(p0);
                let a01 = _mm512_loadu_ps(p0.add(16));
                let a02 = _mm512_loadu_ps(p0.add(32));
                let a03 = _mm512_loadu_ps(p0.add(48));
                let a10 = _mm512_loadu_ps(p1);
                let a11 = _mm512_loadu_ps(p1.add(16));
                let a12 = _mm512_loadu_ps(p1.add(32));
                let a13 = _mm512_loadu_ps(p1.add(48));
                let a20 = _mm512_loadu_ps(p2);
                let a21 = _mm512_loadu_ps(p2.add(16));
                let a22 = _mm512_loadu_ps(p2.add(32));
                let a23 = _mm512_loadu_ps(p2.add(48));
                let a30 = _mm512_loadu_ps(p3);
                let a31 = _mm512_loadu_ps(p3.add(16));
                let a32 = _mm512_loadu_ps(p3.add(32));
                let a33 = _mm512_loadu_ps(p3.add(48));

                let sum4 = hsum4_512_ps(
                    _mm512_add_ps(_mm512_add_ps(a00, a01), _mm512_add_ps(a02, a03)),
                    _mm512_add_ps(_mm512_add_ps(a10, a11), _mm512_add_ps(a12, a13)),
                    _mm512_add_ps(_mm512_add_ps(a20, a21), _mm512_add_ps(a22, a23)),
                    _mm512_add_ps(_mm512_add_ps(a30, a31), _mm512_add_ps(a32, a33)),
                );
                let bm = _mm512_broadcast_f32x4(_mm_mul_ps(sum4, inv64));
                let m0 = _mm512_permute_ps::<0x00>(bm);
                let m1 = _mm512_permute_ps::<0x55>(bm);
                let m2 = _mm512_permute_ps::<0xAA>(bm);
                let m3 = _mm512_permute_ps::<0xFF>(bm);

                let vsum_p = |x0, x1, x2, x3, m| {
                    let d0 = _mm512_sub_ps(x0, m);
                    let d1 = _mm512_sub_ps(x1, m);
                    let d2 = _mm512_sub_ps(x2, m);
                    let d3 = _mm512_sub_ps(x3, m);
                    _mm512_add_ps(
                        _mm512_fmadd_ps(d0, d0, _mm512_mul_ps(d1, d1)),
                        _mm512_fmadd_ps(d2, d2, _mm512_mul_ps(d3, d3)),
                    )
                };
                let vsum4 = hsum4_512_ps(
                    vsum_p(a00, a01, a02, a03, m0),
                    vsum_p(a10, a11, a12, a13, m1),
                    vsum_p(a20, a21, a22, a23, m2),
                    vsum_p(a30, a31, a32, a33, m3),
                );
                let var4 = _mm_fmadd_ps(vsum4, inv64, eps4);
                let bi = _mm512_broadcast_f32x4(_mm_div_ps(one4, _mm_sqrt_ps(var4)));

                let emit = |pos: usize, x0, x1, x2, x3, m, vi| {
                    let mut y0 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(x0, m), vi), lw0, lb0);
                    let mut y1 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(x1, m), vi), lw1, lb1);
                    let mut y2 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(x2, m), vi), lw2, lb2);
                    let mut y3 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(x3, m), vi), lw3, lb3);
                    if apply_silu {
                        let (s0, s1, s2, s3) = silu_4x_512(y0, y1, y2, y3);
                        y0 = s0;
                        y1 = s1;
                        y2 = s2;
                        y3 = s3;
                    }
                    let op = out_ptr.add((t + pos) * 64);
                    _mm512_storeu_ps(op, y0);
                    _mm512_storeu_ps(op.add(16), y1);
                    _mm512_storeu_ps(op.add(32), y2);
                    _mm512_storeu_ps(op.add(48), y3);
                };
                emit(0, a00, a01, a02, a03, m0, _mm512_permute_ps::<0x00>(bi));
                emit(1, a10, a11, a12, a13, m1, _mm512_permute_ps::<0x55>(bi));
                emit(2, a20, a21, a22, a23, m2, _mm512_permute_ps::<0xAA>(bi));
                emit(3, a30, a31, a32, a33, m3, _mm512_permute_ps::<0xFF>(bi));
                t += 4;
            }
            while t < n_tokens {
                let p = in_ptr.add(t * 64);
                let x0 = _mm512_loadu_ps(p);
                let x1 = _mm512_loadu_ps(p.add(16));
                let x2 = _mm512_loadu_ps(p.add(32));
                let x3 = _mm512_loadu_ps(p.add(48));
                let mean = _mm512_reduce_add_ps(_mm512_add_ps(
                    _mm512_add_ps(x0, x1),
                    _mm512_add_ps(x2, x3),
                )) * (1.0_f32 / 64.0_f32);
                let vm = _mm512_set1_ps(mean);
                let d0 = _mm512_sub_ps(x0, vm);
                let d1 = _mm512_sub_ps(x1, vm);
                let d2 = _mm512_sub_ps(x2, vm);
                let d3 = _mm512_sub_ps(x3, vm);
                let vsum = _mm512_reduce_add_ps(_mm512_add_ps(
                    _mm512_fmadd_ps(d0, d0, _mm512_mul_ps(d1, d1)),
                    _mm512_fmadd_ps(d2, d2, _mm512_mul_ps(d3, d3)),
                ));
                let vi = _mm512_set1_ps(1.0_f32 / (vsum * (1.0_f32 / 64.0_f32) + eps).sqrt());
                let mut y0 = _mm512_fmadd_ps(_mm512_mul_ps(d0, vi), lw0, lb0);
                let mut y1 = _mm512_fmadd_ps(_mm512_mul_ps(d1, vi), lw1, lb1);
                let mut y2 = _mm512_fmadd_ps(_mm512_mul_ps(d2, vi), lw2, lb2);
                let mut y3 = _mm512_fmadd_ps(_mm512_mul_ps(d3, vi), lw3, lb3);
                if apply_silu {
                    let (s0, s1, s2, s3) = silu_4x_512(y0, y1, y2, y3);
                    y0 = s0;
                    y1 = s1;
                    y2 = s2;
                    y3 = s3;
                }
                let op = out_ptr.add(t * 64);
                _mm512_storeu_ps(op, y0);
                _mm512_storeu_ps(op.add(16), y1);
                _mm512_storeu_ps(op.add(32), y2);
                _mm512_storeu_ps(op.add(48), y3);
                t += 1;
            }
            return;
        }

        // dim == 128 (8 ZMMs kept in registers across mean/var/scale/silu)
        let lw0 = _mm512_loadu_ps(wp);
        let lw1 = _mm512_loadu_ps(wp.add(16));
        let lw2 = _mm512_loadu_ps(wp.add(32));
        let lw3 = _mm512_loadu_ps(wp.add(48));
        let lw4 = _mm512_loadu_ps(wp.add(64));
        let lw5 = _mm512_loadu_ps(wp.add(80));
        let lw6 = _mm512_loadu_ps(wp.add(96));
        let lw7 = _mm512_loadu_ps(wp.add(112));
        let lb0 = _mm512_loadu_ps(bp);
        let lb1 = _mm512_loadu_ps(bp.add(16));
        let lb2 = _mm512_loadu_ps(bp.add(32));
        let lb3 = _mm512_loadu_ps(bp.add(48));
        let lb4 = _mm512_loadu_ps(bp.add(64));
        let lb5 = _mm512_loadu_ps(bp.add(80));
        let lb6 = _mm512_loadu_ps(bp.add(96));
        let lb7 = _mm512_loadu_ps(bp.add(112));

        let mut t128 = 0usize;
        let inv128 = _mm_set1_ps(1.0_f32 / 128.0_f32);
        let eps4 = _mm_set1_ps(eps);
        let one4 = _mm_set1_ps(1.0_f32);
        let z512 = _mm512_setzero_ps();
        while t128 + 2 <= n_tokens {
            let pa = in_ptr.add(t128 * 128);
            let pb = pa.add(128);
            let ax0 = _mm512_loadu_ps(pa);
            let ax1 = _mm512_loadu_ps(pa.add(16));
            let ax2 = _mm512_loadu_ps(pa.add(32));
            let ax3 = _mm512_loadu_ps(pa.add(48));
            let ax4 = _mm512_loadu_ps(pa.add(64));
            let ax5 = _mm512_loadu_ps(pa.add(80));
            let ax6 = _mm512_loadu_ps(pa.add(96));
            let ax7 = _mm512_loadu_ps(pa.add(112));
            let bx0 = _mm512_loadu_ps(pb);
            let bx1 = _mm512_loadu_ps(pb.add(16));
            let bx2 = _mm512_loadu_ps(pb.add(32));
            let bx3 = _mm512_loadu_ps(pb.add(48));
            let bx4 = _mm512_loadu_ps(pb.add(64));
            let bx5 = _mm512_loadu_ps(pb.add(80));
            let bx6 = _mm512_loadu_ps(pb.add(96));
            let bx7 = _mm512_loadu_ps(pb.add(112));
            let sa = _mm512_add_ps(
                _mm512_add_ps(_mm512_add_ps(ax0, ax1), _mm512_add_ps(ax2, ax3)),
                _mm512_add_ps(_mm512_add_ps(ax4, ax5), _mm512_add_ps(ax6, ax7)),
            );
            let sb = _mm512_add_ps(
                _mm512_add_ps(_mm512_add_ps(bx0, bx1), _mm512_add_ps(bx2, bx3)),
                _mm512_add_ps(_mm512_add_ps(bx4, bx5), _mm512_add_ps(bx6, bx7)),
            );
            let sum2 = hsum4_512_ps(sa, sb, z512, z512);
            let bm = _mm512_broadcast_f32x4(_mm_mul_ps(sum2, inv128));
            let ma = _mm512_permute_ps::<0x00>(bm);
            let mb = _mm512_permute_ps::<0x55>(bm);

            let da0 = _mm512_sub_ps(ax0, ma);
            let da1 = _mm512_sub_ps(ax1, ma);
            let da2 = _mm512_sub_ps(ax2, ma);
            let da3 = _mm512_sub_ps(ax3, ma);
            let da4 = _mm512_sub_ps(ax4, ma);
            let da5 = _mm512_sub_ps(ax5, ma);
            let da6 = _mm512_sub_ps(ax6, ma);
            let da7 = _mm512_sub_ps(ax7, ma);
            let db0 = _mm512_sub_ps(bx0, mb);
            let db1 = _mm512_sub_ps(bx1, mb);
            let db2 = _mm512_sub_ps(bx2, mb);
            let db3 = _mm512_sub_ps(bx3, mb);
            let db4 = _mm512_sub_ps(bx4, mb);
            let db5 = _mm512_sub_ps(bx5, mb);
            let db6 = _mm512_sub_ps(bx6, mb);
            let db7 = _mm512_sub_ps(bx7, mb);

            let va = _mm512_add_ps(
                _mm512_add_ps(
                    _mm512_fmadd_ps(da0, da0, _mm512_mul_ps(da1, da1)),
                    _mm512_fmadd_ps(da2, da2, _mm512_mul_ps(da3, da3)),
                ),
                _mm512_add_ps(
                    _mm512_fmadd_ps(da4, da4, _mm512_mul_ps(da5, da5)),
                    _mm512_fmadd_ps(da6, da6, _mm512_mul_ps(da7, da7)),
                ),
            );
            let vb = _mm512_add_ps(
                _mm512_add_ps(
                    _mm512_fmadd_ps(db0, db0, _mm512_mul_ps(db1, db1)),
                    _mm512_fmadd_ps(db2, db2, _mm512_mul_ps(db3, db3)),
                ),
                _mm512_add_ps(
                    _mm512_fmadd_ps(db4, db4, _mm512_mul_ps(db5, db5)),
                    _mm512_fmadd_ps(db6, db6, _mm512_mul_ps(db7, db7)),
                ),
            );
            let vsum2 = hsum4_512_ps(va, vb, z512, z512);
            let var2 = _mm_fmadd_ps(vsum2, inv128, eps4);
            let bi = _mm512_broadcast_f32x4(_mm_div_ps(one4, _mm_sqrt_ps(var2)));
            let via = _mm512_permute_ps::<0x00>(bi);
            let vib = _mm512_permute_ps::<0x55>(bi);

            let mut ya0 = _mm512_fmadd_ps(_mm512_mul_ps(da0, via), lw0, lb0);
            let mut ya1 = _mm512_fmadd_ps(_mm512_mul_ps(da1, via), lw1, lb1);
            let mut ya2 = _mm512_fmadd_ps(_mm512_mul_ps(da2, via), lw2, lb2);
            let mut ya3 = _mm512_fmadd_ps(_mm512_mul_ps(da3, via), lw3, lb3);
            let mut ya4 = _mm512_fmadd_ps(_mm512_mul_ps(da4, via), lw4, lb4);
            let mut ya5 = _mm512_fmadd_ps(_mm512_mul_ps(da5, via), lw5, lb5);
            let mut ya6 = _mm512_fmadd_ps(_mm512_mul_ps(da6, via), lw6, lb6);
            let mut ya7 = _mm512_fmadd_ps(_mm512_mul_ps(da7, via), lw7, lb7);
            let mut yb0 = _mm512_fmadd_ps(_mm512_mul_ps(db0, vib), lw0, lb0);
            let mut yb1 = _mm512_fmadd_ps(_mm512_mul_ps(db1, vib), lw1, lb1);
            let mut yb2 = _mm512_fmadd_ps(_mm512_mul_ps(db2, vib), lw2, lb2);
            let mut yb3 = _mm512_fmadd_ps(_mm512_mul_ps(db3, vib), lw3, lb3);
            let mut yb4 = _mm512_fmadd_ps(_mm512_mul_ps(db4, vib), lw4, lb4);
            let mut yb5 = _mm512_fmadd_ps(_mm512_mul_ps(db5, vib), lw5, lb5);
            let mut yb6 = _mm512_fmadd_ps(_mm512_mul_ps(db6, vib), lw6, lb6);
            let mut yb7 = _mm512_fmadd_ps(_mm512_mul_ps(db7, vib), lw7, lb7);
            if apply_silu {
                let (s0, s1, s2, s3) = silu_4x_512(ya0, ya1, ya2, ya3);
                let (s4, s5, s6, s7) = silu_4x_512(ya4, ya5, ya6, ya7);
                let (u0, u1, u2, u3) = silu_4x_512(yb0, yb1, yb2, yb3);
                let (u4, u5, u6, u7) = silu_4x_512(yb4, yb5, yb6, yb7);
                ya0 = s0;
                ya1 = s1;
                ya2 = s2;
                ya3 = s3;
                ya4 = s4;
                ya5 = s5;
                ya6 = s6;
                ya7 = s7;
                yb0 = u0;
                yb1 = u1;
                yb2 = u2;
                yb3 = u3;
                yb4 = u4;
                yb5 = u5;
                yb6 = u6;
                yb7 = u7;
            }
            let opa = out_ptr.add(t128 * 128);
            let opb = opa.add(128);
            _mm512_storeu_ps(opa, ya0);
            _mm512_storeu_ps(opa.add(16), ya1);
            _mm512_storeu_ps(opa.add(32), ya2);
            _mm512_storeu_ps(opa.add(48), ya3);
            _mm512_storeu_ps(opa.add(64), ya4);
            _mm512_storeu_ps(opa.add(80), ya5);
            _mm512_storeu_ps(opa.add(96), ya6);
            _mm512_storeu_ps(opa.add(112), ya7);
            _mm512_storeu_ps(opb, yb0);
            _mm512_storeu_ps(opb.add(16), yb1);
            _mm512_storeu_ps(opb.add(32), yb2);
            _mm512_storeu_ps(opb.add(48), yb3);
            _mm512_storeu_ps(opb.add(64), yb4);
            _mm512_storeu_ps(opb.add(80), yb5);
            _mm512_storeu_ps(opb.add(96), yb6);
            _mm512_storeu_ps(opb.add(112), yb7);
            t128 += 2;
        }
        for t in t128..n_tokens {
            let p = in_ptr.add(t * 128);
            let x0 = _mm512_loadu_ps(p);
            let x1 = _mm512_loadu_ps(p.add(16));
            let x2 = _mm512_loadu_ps(p.add(32));
            let x3 = _mm512_loadu_ps(p.add(48));
            let x4 = _mm512_loadu_ps(p.add(64));
            let x5 = _mm512_loadu_ps(p.add(80));
            let x6 = _mm512_loadu_ps(p.add(96));
            let x7 = _mm512_loadu_ps(p.add(112));
            let s01 = _mm512_add_ps(_mm512_add_ps(x0, x1), _mm512_add_ps(x2, x3));
            let s23 = _mm512_add_ps(_mm512_add_ps(x4, x5), _mm512_add_ps(x6, x7));
            let mean = _mm512_reduce_add_ps(_mm512_add_ps(s01, s23)) * (1.0_f32 / 128.0_f32);
            let vm = _mm512_set1_ps(mean);
            let d0 = _mm512_sub_ps(x0, vm);
            let d1 = _mm512_sub_ps(x1, vm);
            let d2 = _mm512_sub_ps(x2, vm);
            let d3 = _mm512_sub_ps(x3, vm);
            let d4 = _mm512_sub_ps(x4, vm);
            let d5 = _mm512_sub_ps(x5, vm);
            let d6 = _mm512_sub_ps(x6, vm);
            let d7 = _mm512_sub_ps(x7, vm);
            let v0 = _mm512_add_ps(
                _mm512_fmadd_ps(d0, d0, _mm512_mul_ps(d1, d1)),
                _mm512_fmadd_ps(d2, d2, _mm512_mul_ps(d3, d3)),
            );
            let v1 = _mm512_add_ps(
                _mm512_fmadd_ps(d4, d4, _mm512_mul_ps(d5, d5)),
                _mm512_fmadd_ps(d6, d6, _mm512_mul_ps(d7, d7)),
            );
            let vsum = _mm512_reduce_add_ps(_mm512_add_ps(v0, v1));
            let vi = _mm512_set1_ps(1.0_f32 / (vsum * (1.0_f32 / 128.0_f32) + eps).sqrt());
            let mut y0 = _mm512_fmadd_ps(_mm512_mul_ps(d0, vi), lw0, lb0);
            let mut y1 = _mm512_fmadd_ps(_mm512_mul_ps(d1, vi), lw1, lb1);
            let mut y2 = _mm512_fmadd_ps(_mm512_mul_ps(d2, vi), lw2, lb2);
            let mut y3 = _mm512_fmadd_ps(_mm512_mul_ps(d3, vi), lw3, lb3);
            let mut y4 = _mm512_fmadd_ps(_mm512_mul_ps(d4, vi), lw4, lb4);
            let mut y5 = _mm512_fmadd_ps(_mm512_mul_ps(d5, vi), lw5, lb5);
            let mut y6 = _mm512_fmadd_ps(_mm512_mul_ps(d6, vi), lw6, lb6);
            let mut y7 = _mm512_fmadd_ps(_mm512_mul_ps(d7, vi), lw7, lb7);
            if apply_silu {
                let (s0, s1, s2, s3) = silu_4x_512(y0, y1, y2, y3);
                let (s4, s5, s6, s7) = silu_4x_512(y4, y5, y6, y7);
                y0 = s0;
                y1 = s1;
                y2 = s2;
                y3 = s3;
                y4 = s4;
                y5 = s5;
                y6 = s6;
                y7 = s7;
            }
            let op = out_ptr.add(t * 128);
            _mm512_storeu_ps(op, y0);
            _mm512_storeu_ps(op.add(16), y1);
            _mm512_storeu_ps(op.add(32), y2);
            _mm512_storeu_ps(op.add(48), y3);
            _mm512_storeu_ps(op.add(64), y4);
            _mm512_storeu_ps(op.add(80), y5);
            _mm512_storeu_ps(op.add(96), y6);
            _mm512_storeu_ps(op.add(112), y7);
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn fast_exp_4x_512(
        a: __m512,
        b: __m512,
        c: __m512,
        d: __m512,
    ) -> (__m512, __m512, __m512, __m512) {
        let clamp_hi = _mm512_set1_ps(88.0);
        let clamp_lo = _mm512_set1_ps(-88.0);
        let xa = _mm512_max_ps(_mm512_min_ps(a, clamp_hi), clamp_lo);
        let xb = _mm512_max_ps(_mm512_min_ps(b, clamp_hi), clamp_lo);
        let xc = _mm512_max_ps(_mm512_min_ps(c, clamp_hi), clamp_lo);
        let xd = _mm512_max_ps(_mm512_min_ps(d, clamp_hi), clamp_lo);

        let log2e = _mm512_set1_ps(std::f32::consts::LOG2_E);
        #[allow(clippy::excessive_precision)]
        let ln2_hi = _mm512_set1_ps(0.693145751953125_f32);
        #[allow(clippy::excessive_precision)]
        let ln2_lo = _mm512_set1_ps(1.4286068203094172e-6_f32);
        let ka = _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
            _mm512_mul_ps(xa, log2e),
        );
        let kb = _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
            _mm512_mul_ps(xb, log2e),
        );
        let kc = _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
            _mm512_mul_ps(xc, log2e),
        );
        let kd = _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
            _mm512_mul_ps(xd, log2e),
        );
        let ra = _mm512_fnmadd_ps(ka, ln2_lo, _mm512_fnmadd_ps(ka, ln2_hi, xa));
        let rb = _mm512_fnmadd_ps(kb, ln2_lo, _mm512_fnmadd_ps(kb, ln2_hi, xb));
        let rc = _mm512_fnmadd_ps(kc, ln2_lo, _mm512_fnmadd_ps(kc, ln2_hi, xc));
        let rd = _mm512_fnmadd_ps(kd, ln2_lo, _mm512_fnmadd_ps(kd, ln2_hi, xd));

        let c6 = _mm512_set1_ps(1.0 / 720.0);
        let c5 = _mm512_set1_ps(1.0 / 120.0);
        let c4 = _mm512_set1_ps(1.0 / 24.0);
        let c3 = _mm512_set1_ps(1.0 / 6.0);
        let c2 = _mm512_set1_ps(0.5);
        let one = _mm512_set1_ps(1.0);
        let mut pa = _mm512_fmadd_ps(c6, ra, c5);
        let mut pb = _mm512_fmadd_ps(c6, rb, c5);
        let mut pc = _mm512_fmadd_ps(c6, rc, c5);
        let mut pd = _mm512_fmadd_ps(c6, rd, c5);
        pa = _mm512_fmadd_ps(pa, ra, c4);
        pb = _mm512_fmadd_ps(pb, rb, c4);
        pc = _mm512_fmadd_ps(pc, rc, c4);
        pd = _mm512_fmadd_ps(pd, rd, c4);
        pa = _mm512_fmadd_ps(pa, ra, c3);
        pb = _mm512_fmadd_ps(pb, rb, c3);
        pc = _mm512_fmadd_ps(pc, rc, c3);
        pd = _mm512_fmadd_ps(pd, rd, c3);
        pa = _mm512_fmadd_ps(pa, ra, c2);
        pb = _mm512_fmadd_ps(pb, rb, c2);
        pc = _mm512_fmadd_ps(pc, rc, c2);
        pd = _mm512_fmadd_ps(pd, rd, c2);
        pa = _mm512_fmadd_ps(pa, ra, one);
        pb = _mm512_fmadd_ps(pb, rb, one);
        pc = _mm512_fmadd_ps(pc, rc, one);
        pd = _mm512_fmadd_ps(pd, rd, one);
        pa = _mm512_fmadd_ps(pa, ra, one);
        pb = _mm512_fmadd_ps(pb, rb, one);
        pc = _mm512_fmadd_ps(pc, rc, one);
        pd = _mm512_fmadd_ps(pd, rd, one);
        (
            _mm512_scalef_ps(pa, ka),
            _mm512_scalef_ps(pb, kb),
            _mm512_scalef_ps(pc, kc),
            _mm512_scalef_ps(pd, kd),
        )
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn transpose4x4_ps(
        r0: __m128,
        r1: __m128,
        r2: __m128,
        r3: __m128,
    ) -> (__m128, __m128, __m128, __m128) {
        let t0 = _mm_unpacklo_ps(r0, r1);
        let t1 = _mm_unpackhi_ps(r0, r1);
        let t2 = _mm_unpacklo_ps(r2, r3);
        let t3 = _mm_unpackhi_ps(r2, r3);
        (
            _mm_movelh_ps(t0, t2),
            _mm_movehl_ps(t2, t0),
            _mm_movelh_ps(t1, t3),
            _mm_movehl_ps(t3, t1),
        )
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn pack4_m128_512(a: __m128, b: __m128, c: __m128, d: __m128) -> __m512 {
        let mut z = _mm512_castps128_ps512(a);
        z = _mm512_insertf32x4::<1>(z, b);
        z = _mm512_insertf32x4::<2>(z, c);
        _mm512_insertf32x4::<3>(z, d)
    }

    /// AVX-512F strided Multi-Head Attention for `d_head == 16` (1 ZMM per head).
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn mha_attend_head16_strided_into(
        q_len: usize,
        k_len: usize,
        d_model: usize,
        n_heads: usize,
        scale: f32,
        q: &[f32],
        q_stride: usize,
        k: &[f32],
        k_stride: usize,
        v: &[f32],
        v_stride: usize,
        pb_weight: Option<&[f32]>,
        pair_rel: Option<&[[f32; 4]]>,
        attn_out: &mut [f32],
        scores: &mut [f32],
    ) {
        let qp = q.as_ptr();
        let kp = k.as_ptr();
        let vp = v.as_ptr();
        let op = attn_out.as_mut_ptr();
        let sp = scores.as_mut_ptr();
        let vscale = _mm_set1_ps(scale);

        for h in 0..n_heads {
            let h_off = h * 16;
            let mut i = 0usize;
            if k_len <= 16 {
                let mask = ((1u32 << k_len) - 1) as __mmask16;
                let zero512 = _mm512_setzero_ps();
                let one4 = _mm_set1_ps(1.0_f32);
                let zero4 = _mm_setzero_ps();
                while i + 4 <= q_len {
                    let vq0 = _mm512_loadu_ps(qp.add(i * q_stride + h_off));
                    let vq1 = _mm512_loadu_ps(qp.add((i + 1) * q_stride + h_off));
                    let vq2 = _mm512_loadu_ps(qp.add((i + 2) * q_stride + h_off));
                    let vq3 = _mm512_loadu_ps(qp.add((i + 3) * q_stride + h_off));
                    let mut col = [_mm_setzero_ps(); 16];
                    let mut vmax4 = _mm_set1_ps(f32::NEG_INFINITY);
                    if let (Some(pb), Some(pr)) = (pb_weight, pair_rel) {
                        let wh = &pb[h * 4..(h + 1) * 4];
                        let (w0, w1, w2, w3) = (wh[0], wh[1], wh[2], wh[3]);
                        let pr0 = i * k_len;
                        let pr1 = (i + 1) * k_len;
                        let pr2 = (i + 2) * k_len;
                        let pr3 = (i + 3) * k_len;
                        for (j, col_slot) in col.iter_mut().enumerate().take(k_len) {
                            let vk = _mm512_loadu_ps(kp.add(j * k_stride + h_off));
                            let d4 = hsum4_512_ps(
                                _mm512_mul_ps(vq0, vk),
                                _mm512_mul_ps(vq1, vk),
                                _mm512_mul_ps(vq2, vk),
                                _mm512_mul_ps(vq3, vk),
                            );
                            let p0 = pr.get_unchecked(pr0 + j);
                            let p1 = pr.get_unchecked(pr1 + j);
                            let p2 = pr.get_unchecked(pr2 + j);
                            let p3 = pr.get_unchecked(pr3 + j);
                            let pb4 = _mm_set_ps(
                                w0 * p3[0] + w1 * p3[1] + w2 * p3[2] + w3 * p3[3],
                                w0 * p2[0] + w1 * p2[1] + w2 * p2[2] + w3 * p2[3],
                                w0 * p1[0] + w1 * p1[1] + w2 * p1[2] + w3 * p1[3],
                                w0 * p0[0] + w1 * p0[1] + w2 * p0[2] + w3 * p0[3],
                            );
                            let s4 = _mm_fmadd_ps(d4, vscale, pb4);
                            *col_slot = s4;
                            vmax4 = _mm_max_ps(vmax4, s4);
                        }
                    } else {
                        for (j, col_slot) in col.iter_mut().enumerate().take(k_len) {
                            let vk = _mm512_loadu_ps(kp.add(j * k_stride + h_off));
                            let d4 = hsum4_512_ps(
                                _mm512_mul_ps(vq0, vk),
                                _mm512_mul_ps(vq1, vk),
                                _mm512_mul_ps(vq2, vk),
                                _mm512_mul_ps(vq3, vk),
                            );
                            let s4 = _mm_mul_ps(d4, vscale);
                            *col_slot = s4;
                            vmax4 = _mm_max_ps(vmax4, s4);
                        }
                    }
                    let (a0, a1, a2, a3) = transpose4x4_ps(col[0], col[1], col[2], col[3]);
                    let (b0, b1, b2, b3) = transpose4x4_ps(col[4], col[5], col[6], col[7]);
                    let (c0, c1, c2, c3) = transpose4x4_ps(col[8], col[9], col[10], col[11]);
                    let (d0, d1, d2, d3) = transpose4x4_ps(col[12], col[13], col[14], col[15]);
                    let s0 = pack4_m128_512(a0, b0, c0, d0);
                    let s1 = pack4_m128_512(a1, b1, c1, d1);
                    let s2 = pack4_m128_512(a2, b2, c2, d2);
                    let s3 = pack4_m128_512(a3, b3, c3, d3);

                    let bm = _mm512_broadcast_f32x4(vmax4);
                    let (e0r, e1r, e2r, e3r) = fast_exp_4x_512(
                        _mm512_sub_ps(s0, _mm512_permute_ps::<0x00>(bm)),
                        _mm512_sub_ps(s1, _mm512_permute_ps::<0x55>(bm)),
                        _mm512_sub_ps(s2, _mm512_permute_ps::<0xAA>(bm)),
                        _mm512_sub_ps(s3, _mm512_permute_ps::<0xFF>(bm)),
                    );
                    let e0 = _mm512_mask_mov_ps(zero512, mask, e0r);
                    let e1 = _mm512_mask_mov_ps(zero512, mask, e1r);
                    let e2 = _mm512_mask_mov_ps(zero512, mask, e2r);
                    let e3 = _mm512_mask_mov_ps(zero512, mask, e3r);
                    let sum4 = hsum4_512_ps(e0, e1, e2, e3);
                    let inv4 = _mm_and_ps(_mm_cmpgt_ps(sum4, zero4), _mm_div_ps(one4, sum4));
                    let bi = _mm512_broadcast_f32x4(inv4);
                    let p0 = _mm512_mul_ps(e0, _mm512_permute_ps::<0x00>(bi));
                    let p1 = _mm512_mul_ps(e1, _mm512_permute_ps::<0x55>(bi));
                    let p2 = _mm512_mul_ps(e2, _mm512_permute_ps::<0xAA>(bi));
                    let p3 = _mm512_mul_ps(e3, _mm512_permute_ps::<0xFF>(bi));

                    let mut vo0 = zero512;
                    let mut vo1 = zero512;
                    let mut vo2 = zero512;
                    let mut vo3 = zero512;
                    let mut accum_block =
                        |base_j: usize, r0: __m128, r1: __m128, r2: __m128, r3: __m128| {
                            let (w0, w1, w2, w3) = transpose4x4_ps(r0, r1, r2, r3);
                            let ws = [w0, w1, w2, w3];
                            let n = (k_len - base_j).min(4);
                            for (sub, &w_sub) in ws.iter().take(n).enumerate() {
                                let w4 = _mm512_broadcast_f32x4(w_sub);
                                let vv = _mm512_loadu_ps(vp.add((base_j + sub) * v_stride + h_off));
                                vo0 = _mm512_fmadd_ps(_mm512_permute_ps::<0x00>(w4), vv, vo0);
                                vo1 = _mm512_fmadd_ps(_mm512_permute_ps::<0x55>(w4), vv, vo1);
                                vo2 = _mm512_fmadd_ps(_mm512_permute_ps::<0xAA>(w4), vv, vo2);
                                vo3 = _mm512_fmadd_ps(_mm512_permute_ps::<0xFF>(w4), vv, vo3);
                            }
                        };
                    accum_block(
                        0,
                        _mm512_castps512_ps128(p0),
                        _mm512_castps512_ps128(p1),
                        _mm512_castps512_ps128(p2),
                        _mm512_castps512_ps128(p3),
                    );
                    if k_len > 4 {
                        accum_block(
                            4,
                            _mm512_extractf32x4_ps::<1>(p0),
                            _mm512_extractf32x4_ps::<1>(p1),
                            _mm512_extractf32x4_ps::<1>(p2),
                            _mm512_extractf32x4_ps::<1>(p3),
                        );
                    }
                    if k_len > 8 {
                        accum_block(
                            8,
                            _mm512_extractf32x4_ps::<2>(p0),
                            _mm512_extractf32x4_ps::<2>(p1),
                            _mm512_extractf32x4_ps::<2>(p2),
                            _mm512_extractf32x4_ps::<2>(p3),
                        );
                    }
                    if k_len > 12 {
                        accum_block(
                            12,
                            _mm512_extractf32x4_ps::<3>(p0),
                            _mm512_extractf32x4_ps::<3>(p1),
                            _mm512_extractf32x4_ps::<3>(p2),
                            _mm512_extractf32x4_ps::<3>(p3),
                        );
                    }
                    _mm512_storeu_ps(op.add(i * d_model + h_off), vo0);
                    _mm512_storeu_ps(op.add((i + 1) * d_model + h_off), vo1);
                    _mm512_storeu_ps(op.add((i + 2) * d_model + h_off), vo2);
                    _mm512_storeu_ps(op.add((i + 3) * d_model + h_off), vo3);
                    i += 4;
                }
            }
            while i < q_len {
                let qi = qp.add(i * q_stride + h_off);
                let oi = op.add(i * d_model + h_off);
                let vq = _mm512_loadu_ps(qi);
                let mut vmax4 = _mm_set1_ps(f32::NEG_INFINITY);
                let mut j = 0usize;
                let mut max_s: f32;

                if let (Some(pb), Some(pr)) = (pb_weight, pair_rel) {
                    let wh = &pb[h * 4..(h + 1) * 4];
                    let (w0, w1, w2, w3) = (wh[0], wh[1], wh[2], wh[3]);
                    let pr_base = i * k_len;
                    while j + 4 <= k_len {
                        let d4 = hsum4_512_ps(
                            _mm512_mul_ps(vq, _mm512_loadu_ps(kp.add(j * k_stride + h_off))),
                            _mm512_mul_ps(vq, _mm512_loadu_ps(kp.add((j + 1) * k_stride + h_off))),
                            _mm512_mul_ps(vq, _mm512_loadu_ps(kp.add((j + 2) * k_stride + h_off))),
                            _mm512_mul_ps(vq, _mm512_loadu_ps(kp.add((j + 3) * k_stride + h_off))),
                        );
                        let p0 = pr.get_unchecked(pr_base + j);
                        let p1 = pr.get_unchecked(pr_base + j + 1);
                        let p2 = pr.get_unchecked(pr_base + j + 2);
                        let p3 = pr.get_unchecked(pr_base + j + 3);
                        let pb4 = _mm_set_ps(
                            w0 * p3[0] + w1 * p3[1] + w2 * p3[2] + w3 * p3[3],
                            w0 * p2[0] + w1 * p2[1] + w2 * p2[2] + w3 * p2[3],
                            w0 * p1[0] + w1 * p1[1] + w2 * p1[2] + w3 * p1[3],
                            w0 * p0[0] + w1 * p0[1] + w2 * p0[2] + w3 * p0[3],
                        );
                        let s4 = _mm_fmadd_ps(d4, vscale, pb4);
                        _mm_storeu_ps(sp.add(j), s4);
                        vmax4 = _mm_max_ps(vmax4, s4);
                        j += 4;
                    }
                    let m2 = _mm_max_ps(vmax4, _mm_shuffle_ps::<0x4E>(vmax4, vmax4));
                    max_s = _mm_cvtss_f32(_mm_max_ps(m2, _mm_shuffle_ps::<0xB1>(m2, m2)));
                    while j < k_len {
                        let d = _mm512_reduce_add_ps(_mm512_mul_ps(
                            vq,
                            _mm512_loadu_ps(kp.add(j * k_stride + h_off)),
                        ));
                        let p = pr.get_unchecked(pr_base + j);
                        let s = d * scale + (w0 * p[0] + w1 * p[1] + w2 * p[2] + w3 * p[3]);
                        *sp.add(j) = s;
                        if s > max_s {
                            max_s = s;
                        }
                        j += 1;
                    }
                } else {
                    while j + 4 <= k_len {
                        let d4 = hsum4_512_ps(
                            _mm512_mul_ps(vq, _mm512_loadu_ps(kp.add(j * k_stride + h_off))),
                            _mm512_mul_ps(vq, _mm512_loadu_ps(kp.add((j + 1) * k_stride + h_off))),
                            _mm512_mul_ps(vq, _mm512_loadu_ps(kp.add((j + 2) * k_stride + h_off))),
                            _mm512_mul_ps(vq, _mm512_loadu_ps(kp.add((j + 3) * k_stride + h_off))),
                        );
                        let s4 = _mm_mul_ps(d4, vscale);
                        _mm_storeu_ps(sp.add(j), s4);
                        vmax4 = _mm_max_ps(vmax4, s4);
                        j += 4;
                    }
                    let m2 = _mm_max_ps(vmax4, _mm_shuffle_ps::<0x4E>(vmax4, vmax4));
                    max_s = _mm_cvtss_f32(_mm_max_ps(m2, _mm_shuffle_ps::<0xB1>(m2, m2)));
                    while j < k_len {
                        let d = _mm512_reduce_add_ps(_mm512_mul_ps(
                            vq,
                            _mm512_loadu_ps(kp.add(j * k_stride + h_off)),
                        ));
                        let s = d * scale;
                        *sp.add(j) = s;
                        if s > max_s {
                            max_s = s;
                        }
                        j += 1;
                    }
                }

                let vmax = _mm512_set1_ps(max_s);
                let mut vsum = _mm512_setzero_ps();
                let mut jj = 0usize;
                while jj + 16 <= k_len {
                    let e = fast_exp_ps_512(_mm512_sub_ps(_mm512_loadu_ps(sp.add(jj)), vmax));
                    _mm512_storeu_ps(sp.add(jj), e);
                    vsum = _mm512_add_ps(vsum, e);
                    jj += 16;
                }
                if jj < k_len {
                    let mask = (1u32 << (k_len - jj)).wrapping_sub(1) as __mmask16;
                    let e = fast_exp_ps_512(_mm512_sub_ps(
                        _mm512_maskz_loadu_ps(mask, sp.add(jj)),
                        vmax,
                    ));
                    _mm512_mask_storeu_ps(sp.add(jj), mask, e);
                    vsum = _mm512_mask_add_ps(vsum, mask, vsum, e);
                }
                let sum_exp = _mm512_reduce_add_ps(vsum);
                let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };

                let mut vo = _mm512_setzero_ps();
                let mut vo2 = _mm512_setzero_ps();
                let vinv = _mm_set1_ps(inv_sum);
                let mut k_idx = 0usize;
                while k_idx + 4 <= k_len {
                    let w4 = _mm512_broadcast_f32x4(_mm_mul_ps(_mm_loadu_ps(sp.add(k_idx)), vinv));
                    vo = _mm512_fmadd_ps(
                        _mm512_permute_ps::<0x00>(w4),
                        _mm512_loadu_ps(vp.add(k_idx * v_stride + h_off)),
                        vo,
                    );
                    vo2 = _mm512_fmadd_ps(
                        _mm512_permute_ps::<0x55>(w4),
                        _mm512_loadu_ps(vp.add((k_idx + 1) * v_stride + h_off)),
                        vo2,
                    );
                    vo = _mm512_fmadd_ps(
                        _mm512_permute_ps::<0xAA>(w4),
                        _mm512_loadu_ps(vp.add((k_idx + 2) * v_stride + h_off)),
                        vo,
                    );
                    vo2 = _mm512_fmadd_ps(
                        _mm512_permute_ps::<0xFF>(w4),
                        _mm512_loadu_ps(vp.add((k_idx + 3) * v_stride + h_off)),
                        vo2,
                    );
                    k_idx += 4;
                }
                vo = _mm512_add_ps(vo, vo2);
                while k_idx < k_len {
                    let w = _mm512_set1_ps(*sp.add(k_idx) * inv_sum);
                    vo = _mm512_fmadd_ps(w, _mm512_loadu_ps(vp.add(k_idx * v_stride + h_off)), vo);
                    k_idx += 1;
                }
                _mm512_storeu_ps(oi, vo);
                i += 1;
            }
        }
    }

    /// AVX-512F strided Multi-Head Attention for `d_head == 32` (2 ZMMs per head, `locus_enc`).
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn mha_attend_head32_strided_into(
        q_len: usize,
        k_len: usize,
        d_model: usize,
        n_heads: usize,
        scale: f32,
        q: &[f32],
        q_stride: usize,
        k: &[f32],
        k_stride: usize,
        v: &[f32],
        v_stride: usize,
        pb_weight: Option<&[f32]>,
        pair_rel: Option<&[[f32; 4]]>,
        attn_out: &mut [f32],
        scores: &mut [f32],
    ) {
        let qp = q.as_ptr();
        let kp = k.as_ptr();
        let vp = v.as_ptr();
        let op = attn_out.as_mut_ptr();
        let sp = scores.as_mut_ptr();
        let vscale = _mm_set1_ps(scale);

        for h in 0..n_heads {
            let h_off = h * 32;
            let mut i = 0usize;
            if k_len <= 16 {
                let mask = ((1u32 << k_len) - 1) as __mmask16;
                let zero512 = _mm512_setzero_ps();
                let one4 = _mm_set1_ps(1.0_f32);
                let zero4 = _mm_setzero_ps();
                while i + 4 <= q_len {
                    let vq0a = _mm512_loadu_ps(qp.add(i * q_stride + h_off));
                    let vq0b = _mm512_loadu_ps(qp.add(i * q_stride + h_off + 16));
                    let vq1a = _mm512_loadu_ps(qp.add((i + 1) * q_stride + h_off));
                    let vq1b = _mm512_loadu_ps(qp.add((i + 1) * q_stride + h_off + 16));
                    let vq2a = _mm512_loadu_ps(qp.add((i + 2) * q_stride + h_off));
                    let vq2b = _mm512_loadu_ps(qp.add((i + 2) * q_stride + h_off + 16));
                    let vq3a = _mm512_loadu_ps(qp.add((i + 3) * q_stride + h_off));
                    let vq3b = _mm512_loadu_ps(qp.add((i + 3) * q_stride + h_off + 16));
                    let mut col = [_mm_setzero_ps(); 16];
                    let mut vmax4 = _mm_set1_ps(f32::NEG_INFINITY);
                    if let (Some(pb), Some(pr)) = (pb_weight, pair_rel) {
                        let wh = &pb[h * 4..(h + 1) * 4];
                        let (w0, w1, w2, w3) = (wh[0], wh[1], wh[2], wh[3]);
                        let pr0 = i * k_len;
                        let pr1 = (i + 1) * k_len;
                        let pr2 = (i + 2) * k_len;
                        let pr3 = (i + 3) * k_len;
                        for (j, col_slot) in col.iter_mut().enumerate().take(k_len) {
                            let k_row = kp.add(j * k_stride + h_off);
                            let vka = _mm512_loadu_ps(k_row);
                            let vkb = _mm512_loadu_ps(k_row.add(16));
                            let d4 = hsum4_512_ps(
                                _mm512_fmadd_ps(vq0b, vkb, _mm512_mul_ps(vq0a, vka)),
                                _mm512_fmadd_ps(vq1b, vkb, _mm512_mul_ps(vq1a, vka)),
                                _mm512_fmadd_ps(vq2b, vkb, _mm512_mul_ps(vq2a, vka)),
                                _mm512_fmadd_ps(vq3b, vkb, _mm512_mul_ps(vq3a, vka)),
                            );
                            let p0 = pr.get_unchecked(pr0 + j);
                            let p1 = pr.get_unchecked(pr1 + j);
                            let p2 = pr.get_unchecked(pr2 + j);
                            let p3 = pr.get_unchecked(pr3 + j);
                            let pb4 = _mm_set_ps(
                                w0 * p3[0] + w1 * p3[1] + w2 * p3[2] + w3 * p3[3],
                                w0 * p2[0] + w1 * p2[1] + w2 * p2[2] + w3 * p2[3],
                                w0 * p1[0] + w1 * p1[1] + w2 * p1[2] + w3 * p1[3],
                                w0 * p0[0] + w1 * p0[1] + w2 * p0[2] + w3 * p0[3],
                            );
                            let s4 = _mm_fmadd_ps(d4, vscale, pb4);
                            *col_slot = s4;
                            vmax4 = _mm_max_ps(vmax4, s4);
                        }
                    } else {
                        for (j, col_slot) in col.iter_mut().enumerate().take(k_len) {
                            let k_row = kp.add(j * k_stride + h_off);
                            let vka = _mm512_loadu_ps(k_row);
                            let vkb = _mm512_loadu_ps(k_row.add(16));
                            let d4 = hsum4_512_ps(
                                _mm512_fmadd_ps(vq0b, vkb, _mm512_mul_ps(vq0a, vka)),
                                _mm512_fmadd_ps(vq1b, vkb, _mm512_mul_ps(vq1a, vka)),
                                _mm512_fmadd_ps(vq2b, vkb, _mm512_mul_ps(vq2a, vka)),
                                _mm512_fmadd_ps(vq3b, vkb, _mm512_mul_ps(vq3a, vka)),
                            );
                            let s4 = _mm_mul_ps(d4, vscale);
                            *col_slot = s4;
                            vmax4 = _mm_max_ps(vmax4, s4);
                        }
                    }
                    let (a0, a1, a2, a3) = transpose4x4_ps(col[0], col[1], col[2], col[3]);
                    let (b0, b1, b2, b3) = transpose4x4_ps(col[4], col[5], col[6], col[7]);
                    let (c0, c1, c2, c3) = transpose4x4_ps(col[8], col[9], col[10], col[11]);
                    let (d0, d1, d2, d3) = transpose4x4_ps(col[12], col[13], col[14], col[15]);
                    let s0 = pack4_m128_512(a0, b0, c0, d0);
                    let s1 = pack4_m128_512(a1, b1, c1, d1);
                    let s2 = pack4_m128_512(a2, b2, c2, d2);
                    let s3 = pack4_m128_512(a3, b3, c3, d3);

                    let bm = _mm512_broadcast_f32x4(vmax4);
                    let (e0r, e1r, e2r, e3r) = fast_exp_4x_512(
                        _mm512_sub_ps(s0, _mm512_permute_ps::<0x00>(bm)),
                        _mm512_sub_ps(s1, _mm512_permute_ps::<0x55>(bm)),
                        _mm512_sub_ps(s2, _mm512_permute_ps::<0xAA>(bm)),
                        _mm512_sub_ps(s3, _mm512_permute_ps::<0xFF>(bm)),
                    );
                    let e0 = _mm512_mask_mov_ps(zero512, mask, e0r);
                    let e1 = _mm512_mask_mov_ps(zero512, mask, e1r);
                    let e2 = _mm512_mask_mov_ps(zero512, mask, e2r);
                    let e3 = _mm512_mask_mov_ps(zero512, mask, e3r);
                    let sum4 = hsum4_512_ps(e0, e1, e2, e3);
                    let inv4 = _mm_and_ps(_mm_cmpgt_ps(sum4, zero4), _mm_div_ps(one4, sum4));
                    let bi = _mm512_broadcast_f32x4(inv4);
                    let p0 = _mm512_mul_ps(e0, _mm512_permute_ps::<0x00>(bi));
                    let p1 = _mm512_mul_ps(e1, _mm512_permute_ps::<0x55>(bi));
                    let p2 = _mm512_mul_ps(e2, _mm512_permute_ps::<0xAA>(bi));
                    let p3 = _mm512_mul_ps(e3, _mm512_permute_ps::<0xFF>(bi));

                    let mut vo0a = zero512;
                    let mut vo0b = zero512;
                    let mut vo1a = zero512;
                    let mut vo1b = zero512;
                    let mut vo2a = zero512;
                    let mut vo2b = zero512;
                    let mut vo3a = zero512;
                    let mut vo3b = zero512;
                    let mut accum_block =
                        |base_j: usize, r0: __m128, r1: __m128, r2: __m128, r3: __m128| {
                            let (w0, w1, w2, w3) = transpose4x4_ps(r0, r1, r2, r3);
                            let ws = [w0, w1, w2, w3];
                            let n = (k_len - base_j).min(4);
                            for (sub, &w_sub) in ws.iter().take(n).enumerate() {
                                let w4 = _mm512_broadcast_f32x4(w_sub);
                                let v_row = vp.add((base_j + sub) * v_stride + h_off);
                                let vva = _mm512_loadu_ps(v_row);
                                let vvb = _mm512_loadu_ps(v_row.add(16));
                                let pw0 = _mm512_permute_ps::<0x00>(w4);
                                let pw1 = _mm512_permute_ps::<0x55>(w4);
                                let pw2 = _mm512_permute_ps::<0xAA>(w4);
                                let pw3 = _mm512_permute_ps::<0xFF>(w4);
                                vo0a = _mm512_fmadd_ps(pw0, vva, vo0a);
                                vo0b = _mm512_fmadd_ps(pw0, vvb, vo0b);
                                vo1a = _mm512_fmadd_ps(pw1, vva, vo1a);
                                vo1b = _mm512_fmadd_ps(pw1, vvb, vo1b);
                                vo2a = _mm512_fmadd_ps(pw2, vva, vo2a);
                                vo2b = _mm512_fmadd_ps(pw2, vvb, vo2b);
                                vo3a = _mm512_fmadd_ps(pw3, vva, vo3a);
                                vo3b = _mm512_fmadd_ps(pw3, vvb, vo3b);
                            }
                        };
                    accum_block(
                        0,
                        _mm512_castps512_ps128(p0),
                        _mm512_castps512_ps128(p1),
                        _mm512_castps512_ps128(p2),
                        _mm512_castps512_ps128(p3),
                    );
                    if k_len > 4 {
                        accum_block(
                            4,
                            _mm512_extractf32x4_ps::<1>(p0),
                            _mm512_extractf32x4_ps::<1>(p1),
                            _mm512_extractf32x4_ps::<1>(p2),
                            _mm512_extractf32x4_ps::<1>(p3),
                        );
                    }
                    if k_len > 8 {
                        accum_block(
                            8,
                            _mm512_extractf32x4_ps::<2>(p0),
                            _mm512_extractf32x4_ps::<2>(p1),
                            _mm512_extractf32x4_ps::<2>(p2),
                            _mm512_extractf32x4_ps::<2>(p3),
                        );
                    }
                    if k_len > 12 {
                        accum_block(
                            12,
                            _mm512_extractf32x4_ps::<3>(p0),
                            _mm512_extractf32x4_ps::<3>(p1),
                            _mm512_extractf32x4_ps::<3>(p2),
                            _mm512_extractf32x4_ps::<3>(p3),
                        );
                    }
                    let op0 = op.add(i * d_model + h_off);
                    _mm512_storeu_ps(op0, vo0a);
                    _mm512_storeu_ps(op0.add(16), vo0b);
                    let op1 = op.add((i + 1) * d_model + h_off);
                    _mm512_storeu_ps(op1, vo1a);
                    _mm512_storeu_ps(op1.add(16), vo1b);
                    let op2 = op.add((i + 2) * d_model + h_off);
                    _mm512_storeu_ps(op2, vo2a);
                    _mm512_storeu_ps(op2.add(16), vo2b);
                    let op3 = op.add((i + 3) * d_model + h_off);
                    _mm512_storeu_ps(op3, vo3a);
                    _mm512_storeu_ps(op3.add(16), vo3b);
                    i += 4;
                }
            } else if k_len <= 64 {
                let zero512 = _mm512_setzero_ps();
                let one4 = _mm_set1_ps(1.0_f32);
                let zero4 = _mm_setzero_ps();
                while i + 4 <= q_len {
                    let vq0a = _mm512_loadu_ps(qp.add(i * q_stride + h_off));
                    let vq0b = _mm512_loadu_ps(qp.add(i * q_stride + h_off + 16));
                    let vq1a = _mm512_loadu_ps(qp.add((i + 1) * q_stride + h_off));
                    let vq1b = _mm512_loadu_ps(qp.add((i + 1) * q_stride + h_off + 16));
                    let vq2a = _mm512_loadu_ps(qp.add((i + 2) * q_stride + h_off));
                    let vq2b = _mm512_loadu_ps(qp.add((i + 2) * q_stride + h_off + 16));
                    let vq3a = _mm512_loadu_ps(qp.add((i + 3) * q_stride + h_off));
                    let vq3b = _mm512_loadu_ps(qp.add((i + 3) * q_stride + h_off + 16));
                    let mut col = [_mm_setzero_ps(); 64];
                    let mut vmax4 = _mm_set1_ps(f32::NEG_INFINITY);
                    if let (Some(pb), Some(pr)) = (pb_weight, pair_rel) {
                        let wh = &pb[h * 4..(h + 1) * 4];
                        let (w0, w1, w2, w3) = (wh[0], wh[1], wh[2], wh[3]);
                        let pr0 = i * k_len;
                        let pr1 = (i + 1) * k_len;
                        let pr2 = (i + 2) * k_len;
                        let pr3 = (i + 3) * k_len;
                        for (j, col_slot) in col.iter_mut().enumerate().take(k_len) {
                            let k_row = kp.add(j * k_stride + h_off);
                            let vka = _mm512_loadu_ps(k_row);
                            let vkb = _mm512_loadu_ps(k_row.add(16));
                            let d4 = hsum4_512_ps(
                                _mm512_fmadd_ps(vq0b, vkb, _mm512_mul_ps(vq0a, vka)),
                                _mm512_fmadd_ps(vq1b, vkb, _mm512_mul_ps(vq1a, vka)),
                                _mm512_fmadd_ps(vq2b, vkb, _mm512_mul_ps(vq2a, vka)),
                                _mm512_fmadd_ps(vq3b, vkb, _mm512_mul_ps(vq3a, vka)),
                            );
                            let p0 = pr.get_unchecked(pr0 + j);
                            let p1 = pr.get_unchecked(pr1 + j);
                            let p2 = pr.get_unchecked(pr2 + j);
                            let p3 = pr.get_unchecked(pr3 + j);
                            let pb4 = _mm_set_ps(
                                w0 * p3[0] + w1 * p3[1] + w2 * p3[2] + w3 * p3[3],
                                w0 * p2[0] + w1 * p2[1] + w2 * p2[2] + w3 * p2[3],
                                w0 * p1[0] + w1 * p1[1] + w2 * p1[2] + w3 * p1[3],
                                w0 * p0[0] + w1 * p0[1] + w2 * p0[2] + w3 * p0[3],
                            );
                            let s4 = _mm_fmadd_ps(d4, vscale, pb4);
                            *col_slot = s4;
                            vmax4 = _mm_max_ps(vmax4, s4);
                        }
                    } else {
                        for (j, col_slot) in col.iter_mut().enumerate().take(k_len) {
                            let k_row = kp.add(j * k_stride + h_off);
                            let vka = _mm512_loadu_ps(k_row);
                            let vkb = _mm512_loadu_ps(k_row.add(16));
                            let d4 = hsum4_512_ps(
                                _mm512_fmadd_ps(vq0b, vkb, _mm512_mul_ps(vq0a, vka)),
                                _mm512_fmadd_ps(vq1b, vkb, _mm512_mul_ps(vq1a, vka)),
                                _mm512_fmadd_ps(vq2b, vkb, _mm512_mul_ps(vq2a, vka)),
                                _mm512_fmadd_ps(vq3b, vkb, _mm512_mul_ps(vq3a, vka)),
                            );
                            let s4 = _mm_mul_ps(d4, vscale);
                            *col_slot = s4;
                            vmax4 = _mm_max_ps(vmax4, s4);
                        }
                    }
                    let bm = _mm512_broadcast_f32x4(vmax4);
                    let m0 = _mm512_permute_ps::<0x00>(bm);
                    let m1 = _mm512_permute_ps::<0x55>(bm);
                    let m2 = _mm512_permute_ps::<0xAA>(bm);
                    let m3 = _mm512_permute_ps::<0xFF>(bm);
                    let mut vsum0 = zero512;
                    let mut vsum1 = zero512;
                    let mut vsum2 = zero512;
                    let mut vsum3 = zero512;
                    let mut b = 0usize;
                    while b < k_len {
                        let (a0, a1, a2, a3) =
                            transpose4x4_ps(col[b], col[b + 1], col[b + 2], col[b + 3]);
                        let (b0, b1, b2, b3) =
                            transpose4x4_ps(col[b + 4], col[b + 5], col[b + 6], col[b + 7]);
                        let (c0, c1, c2, c3) =
                            transpose4x4_ps(col[b + 8], col[b + 9], col[b + 10], col[b + 11]);
                        let (d0, d1, d2, d3) =
                            transpose4x4_ps(col[b + 12], col[b + 13], col[b + 14], col[b + 15]);
                        let s0 = pack4_m128_512(a0, b0, c0, d0);
                        let s1 = pack4_m128_512(a1, b1, c1, d1);
                        let s2 = pack4_m128_512(a2, b2, c2, d2);
                        let s3 = pack4_m128_512(a3, b3, c3, d3);
                        let (e0r, e1r, e2r, e3r) = fast_exp_4x_512(
                            _mm512_sub_ps(s0, m0),
                            _mm512_sub_ps(s1, m1),
                            _mm512_sub_ps(s2, m2),
                            _mm512_sub_ps(s3, m3),
                        );
                        let n_rem = k_len - b;
                        let cmask = if n_rem >= 16 {
                            0xFFFFu16
                        } else {
                            ((1u32 << n_rem) - 1) as __mmask16
                        };
                        let e0 = _mm512_mask_mov_ps(zero512, cmask, e0r);
                        let e1 = _mm512_mask_mov_ps(zero512, cmask, e1r);
                        let e2 = _mm512_mask_mov_ps(zero512, cmask, e2r);
                        let e3 = _mm512_mask_mov_ps(zero512, cmask, e3r);
                        vsum0 = _mm512_add_ps(vsum0, e0);
                        vsum1 = _mm512_add_ps(vsum1, e1);
                        vsum2 = _mm512_add_ps(vsum2, e2);
                        vsum3 = _mm512_add_ps(vsum3, e3);
                        let (ea0, ea1, ea2, ea3) = transpose4x4_ps(
                            _mm512_castps512_ps128(e0),
                            _mm512_castps512_ps128(e1),
                            _mm512_castps512_ps128(e2),
                            _mm512_castps512_ps128(e3),
                        );
                        col[b] = ea0;
                        col[b + 1] = ea1;
                        col[b + 2] = ea2;
                        col[b + 3] = ea3;
                        if n_rem > 4 {
                            let (eb0, eb1, eb2, eb3) = transpose4x4_ps(
                                _mm512_extractf32x4_ps::<1>(e0),
                                _mm512_extractf32x4_ps::<1>(e1),
                                _mm512_extractf32x4_ps::<1>(e2),
                                _mm512_extractf32x4_ps::<1>(e3),
                            );
                            col[b + 4] = eb0;
                            col[b + 5] = eb1;
                            col[b + 6] = eb2;
                            col[b + 7] = eb3;
                        }
                        if n_rem > 8 {
                            let (ec0, ec1, ec2, ec3) = transpose4x4_ps(
                                _mm512_extractf32x4_ps::<2>(e0),
                                _mm512_extractf32x4_ps::<2>(e1),
                                _mm512_extractf32x4_ps::<2>(e2),
                                _mm512_extractf32x4_ps::<2>(e3),
                            );
                            col[b + 8] = ec0;
                            col[b + 9] = ec1;
                            col[b + 10] = ec2;
                            col[b + 11] = ec3;
                        }
                        if n_rem > 12 {
                            let (ed0, ed1, ed2, ed3) = transpose4x4_ps(
                                _mm512_extractf32x4_ps::<3>(e0),
                                _mm512_extractf32x4_ps::<3>(e1),
                                _mm512_extractf32x4_ps::<3>(e2),
                                _mm512_extractf32x4_ps::<3>(e3),
                            );
                            col[b + 12] = ed0;
                            col[b + 13] = ed1;
                            col[b + 14] = ed2;
                            col[b + 15] = ed3;
                        }
                        b += 16;
                    }
                    let sum4 = hsum4_512_ps(vsum0, vsum1, vsum2, vsum3);
                    let inv4 = _mm_and_ps(_mm_cmpgt_ps(sum4, zero4), _mm_div_ps(one4, sum4));
                    let mut vo0a = zero512;
                    let mut vo0b = zero512;
                    let mut vo1a = zero512;
                    let mut vo1b = zero512;
                    let mut vo2a = zero512;
                    let mut vo2b = zero512;
                    let mut vo3a = zero512;
                    let mut vo3b = zero512;
                    for (j, &c_val) in col.iter().enumerate().take(k_len) {
                        let w4 = _mm512_broadcast_f32x4(_mm_mul_ps(c_val, inv4));
                        let v_row = vp.add(j * v_stride + h_off);
                        let vva = _mm512_loadu_ps(v_row);
                        let vvb = _mm512_loadu_ps(v_row.add(16));
                        let pw0 = _mm512_permute_ps::<0x00>(w4);
                        let pw1 = _mm512_permute_ps::<0x55>(w4);
                        let pw2 = _mm512_permute_ps::<0xAA>(w4);
                        let pw3 = _mm512_permute_ps::<0xFF>(w4);
                        vo0a = _mm512_fmadd_ps(pw0, vva, vo0a);
                        vo0b = _mm512_fmadd_ps(pw0, vvb, vo0b);
                        vo1a = _mm512_fmadd_ps(pw1, vva, vo1a);
                        vo1b = _mm512_fmadd_ps(pw1, vvb, vo1b);
                        vo2a = _mm512_fmadd_ps(pw2, vva, vo2a);
                        vo2b = _mm512_fmadd_ps(pw2, vvb, vo2b);
                        vo3a = _mm512_fmadd_ps(pw3, vva, vo3a);
                        vo3b = _mm512_fmadd_ps(pw3, vvb, vo3b);
                    }
                    let op0 = op.add(i * d_model + h_off);
                    _mm512_storeu_ps(op0, vo0a);
                    _mm512_storeu_ps(op0.add(16), vo0b);
                    let op1 = op.add((i + 1) * d_model + h_off);
                    _mm512_storeu_ps(op1, vo1a);
                    _mm512_storeu_ps(op1.add(16), vo1b);
                    let op2 = op.add((i + 2) * d_model + h_off);
                    _mm512_storeu_ps(op2, vo2a);
                    _mm512_storeu_ps(op2.add(16), vo2b);
                    let op3 = op.add((i + 3) * d_model + h_off);
                    _mm512_storeu_ps(op3, vo3a);
                    _mm512_storeu_ps(op3.add(16), vo3b);
                    i += 4;
                }
            }
            while i < q_len {
                let qi = qp.add(i * q_stride + h_off);
                let oi = op.add(i * d_model + h_off);
                let vq0 = _mm512_loadu_ps(qi);
                let vq1 = _mm512_loadu_ps(qi.add(16));
                let mut vmax4 = _mm_set1_ps(f32::NEG_INFINITY);
                let mut j = 0usize;
                let mut max_s: f32;

                let dot1 = |kp_row: *const f32| -> __m512 {
                    _mm512_fmadd_ps(
                        vq1,
                        _mm512_loadu_ps(kp_row.add(16)),
                        _mm512_mul_ps(vq0, _mm512_loadu_ps(kp_row)),
                    )
                };

                if let (Some(pb), Some(pr)) = (pb_weight, pair_rel) {
                    let wh = &pb[h * 4..(h + 1) * 4];
                    let (w0, w1, w2, w3) = (wh[0], wh[1], wh[2], wh[3]);
                    let pr_base = i * k_len;
                    while j + 4 <= k_len {
                        let d4 = hsum4_512_ps(
                            dot1(kp.add(j * k_stride + h_off)),
                            dot1(kp.add((j + 1) * k_stride + h_off)),
                            dot1(kp.add((j + 2) * k_stride + h_off)),
                            dot1(kp.add((j + 3) * k_stride + h_off)),
                        );
                        let p0 = pr.get_unchecked(pr_base + j);
                        let p1 = pr.get_unchecked(pr_base + j + 1);
                        let p2 = pr.get_unchecked(pr_base + j + 2);
                        let p3 = pr.get_unchecked(pr_base + j + 3);
                        let pb4 = _mm_set_ps(
                            w0 * p3[0] + w1 * p3[1] + w2 * p3[2] + w3 * p3[3],
                            w0 * p2[0] + w1 * p2[1] + w2 * p2[2] + w3 * p2[3],
                            w0 * p1[0] + w1 * p1[1] + w2 * p1[2] + w3 * p1[3],
                            w0 * p0[0] + w1 * p0[1] + w2 * p0[2] + w3 * p0[3],
                        );
                        let s4 = _mm_fmadd_ps(d4, vscale, pb4);
                        _mm_storeu_ps(sp.add(j), s4);
                        vmax4 = _mm_max_ps(vmax4, s4);
                        j += 4;
                    }
                    let m2 = _mm_max_ps(vmax4, _mm_shuffle_ps::<0x4E>(vmax4, vmax4));
                    max_s = _mm_cvtss_f32(_mm_max_ps(m2, _mm_shuffle_ps::<0xB1>(m2, m2)));
                    while j < k_len {
                        let d = _mm512_reduce_add_ps(dot1(kp.add(j * k_stride + h_off)));
                        let p = pr.get_unchecked(pr_base + j);
                        let s = d * scale + (w0 * p[0] + w1 * p[1] + w2 * p[2] + w3 * p[3]);
                        *sp.add(j) = s;
                        if s > max_s {
                            max_s = s;
                        }
                        j += 1;
                    }
                } else {
                    while j + 4 <= k_len {
                        let d4 = hsum4_512_ps(
                            dot1(kp.add(j * k_stride + h_off)),
                            dot1(kp.add((j + 1) * k_stride + h_off)),
                            dot1(kp.add((j + 2) * k_stride + h_off)),
                            dot1(kp.add((j + 3) * k_stride + h_off)),
                        );
                        let s4 = _mm_mul_ps(d4, vscale);
                        _mm_storeu_ps(sp.add(j), s4);
                        vmax4 = _mm_max_ps(vmax4, s4);
                        j += 4;
                    }
                    let m2 = _mm_max_ps(vmax4, _mm_shuffle_ps::<0x4E>(vmax4, vmax4));
                    max_s = _mm_cvtss_f32(_mm_max_ps(m2, _mm_shuffle_ps::<0xB1>(m2, m2)));
                    while j < k_len {
                        let d = _mm512_reduce_add_ps(dot1(kp.add(j * k_stride + h_off)));
                        let s = d * scale;
                        *sp.add(j) = s;
                        if s > max_s {
                            max_s = s;
                        }
                        j += 1;
                    }
                }

                let vmax = _mm512_set1_ps(max_s);
                let mut vsum = _mm512_setzero_ps();
                let mut jj = 0usize;
                while jj + 16 <= k_len {
                    let e = fast_exp_ps_512(_mm512_sub_ps(_mm512_loadu_ps(sp.add(jj)), vmax));
                    _mm512_storeu_ps(sp.add(jj), e);
                    vsum = _mm512_add_ps(vsum, e);
                    jj += 16;
                }
                if jj < k_len {
                    let mask = (1u32 << (k_len - jj)).wrapping_sub(1) as __mmask16;
                    let e = fast_exp_ps_512(_mm512_sub_ps(
                        _mm512_maskz_loadu_ps(mask, sp.add(jj)),
                        vmax,
                    ));
                    _mm512_mask_storeu_ps(sp.add(jj), mask, e);
                    vsum = _mm512_mask_add_ps(vsum, mask, vsum, e);
                }
                let sum_exp = _mm512_reduce_add_ps(vsum);
                let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };

                let mut vo0a = _mm512_setzero_ps();
                let mut vo1a = _mm512_setzero_ps();
                let mut vo0b = _mm512_setzero_ps();
                let mut vo1b = _mm512_setzero_ps();
                let vinv = _mm_set1_ps(inv_sum);
                let mut k_idx = 0usize;
                while k_idx + 2 <= k_len {
                    let w2 = _mm512_broadcast_f32x4(_mm_mul_ps(
                        _mm_castpd_ps(_mm_load_sd(sp.add(k_idx) as *const f64)),
                        vinv,
                    ));
                    let wa = _mm512_permute_ps::<0x00>(w2);
                    let wb = _mm512_permute_ps::<0x55>(w2);
                    let vja = vp.add(k_idx * v_stride + h_off);
                    let vjb = vp.add((k_idx + 1) * v_stride + h_off);
                    vo0a = _mm512_fmadd_ps(wa, _mm512_loadu_ps(vja), vo0a);
                    vo1a = _mm512_fmadd_ps(wa, _mm512_loadu_ps(vja.add(16)), vo1a);
                    vo0b = _mm512_fmadd_ps(wb, _mm512_loadu_ps(vjb), vo0b);
                    vo1b = _mm512_fmadd_ps(wb, _mm512_loadu_ps(vjb.add(16)), vo1b);
                    k_idx += 2;
                }
                let mut vo0 = _mm512_add_ps(vo0a, vo0b);
                let mut vo1 = _mm512_add_ps(vo1a, vo1b);
                if k_idx < k_len {
                    let w = _mm512_set1_ps(*sp.add(k_idx) * inv_sum);
                    let vj = vp.add(k_idx * v_stride + h_off);
                    vo0 = _mm512_fmadd_ps(w, _mm512_loadu_ps(vj), vo0);
                    vo1 = _mm512_fmadd_ps(w, _mm512_loadu_ps(vj.add(16)), vo1);
                }
                _mm512_storeu_ps(oi, vo0);
                _mm512_storeu_ps(oi.add(16), vo1);
                i += 1;
            }
        }
    }
}
