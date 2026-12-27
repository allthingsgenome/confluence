//! Fused AVX-512F + FMA execution kernels for `BoundaryNet` (`[L, C]` channels-last).
//!
//! Eliminates intermediate L1d round-trips by fusing:
//! - AVX2 8x8 tiled `[24, L] -> [L, 24]` input transpose
//! - Stem Conv1d + LayerNorm + SiLU (+ FiLM in fine) in ZMM registers
//! - Dilated Depthwise k=5 Conv1d + LayerNorm1 + SiLU in ZMM registers
//! - Pointwise Conv1d + LayerNorm2 + Residual Add + SiLU (+ skip accumulation) in ZMM registers
//! - Coarse `64 -> 8` and Fine `32 -> 3` heads with inline sigmoid / softmax4

#[cfg(target_arch = "x86_64")]
use crate::nn::boundary_net::{
    BoundaryNet, PackedDWResBlockLN, BOUNDARY_COARSE_CHANNELS, BOUNDARY_FINE_CHANNELS,
};
#[cfg(target_arch = "x86_64")]
use crate::nn::layers::NORM_EPS;
#[cfg(target_arch = "x86_64")]
use crate::nn::lc_kernels::has_avx512f_fma;
#[cfg(target_arch = "x86_64")]
use crate::types::NUM_BOUNDARY_CHANNELS;

#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn is_avx512_available() -> bool {
    has_avx512f_fma()
}

#[cfg(target_arch = "x86_64")]
mod avx512_fused {
    use super::*;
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
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn rcp_nr_ps_512(d: __m512) -> __m512 {
        let two = _mm512_set1_ps(2.0);
        let r = _mm512_rcp14_ps(d);
        _mm512_mul_ps(r, _mm512_fnmadd_ps(d, r, two))
    }

    #[inline]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn rsqrt_nr_broadcast_512(v: f32) -> __m512 {
        let vs = _mm_set_ss(v);
        let r = _mm_rsqrt_ss(vs);
        let half_v = _mm_mul_ss(_mm_set_ss(0.5), vs);
        let r2 = _mm_mul_ss(r, r);
        let nr = _mm_mul_ss(r, _mm_fnmadd_ss(half_v, r2, _mm_set_ss(1.5)));
        _mm512_broadcastss_ps(nr)
    }

    #[inline]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn silu_ps_512(x: __m512) -> __m512 {
        let neg_x = _mm512_sub_ps(_mm512_setzero_ps(), x);
        let e = fast_exp_ps_512(neg_x);
        let denom = _mm512_add_ps(_mm512_set1_ps(1.0), e);
        _mm512_mul_ps(x, rcp_nr_ps_512(denom))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn transpose_8x8_store(
        src: *const f32,
        len: usize,
        t: usize,
        c_base: usize,
        dst: *mut f32,
        stride: usize,
    ) {
        let r0 = _mm256_loadu_ps(src.add(c_base * len + t));
        let r1 = _mm256_loadu_ps(src.add((c_base + 1) * len + t));
        let r2 = _mm256_loadu_ps(src.add((c_base + 2) * len + t));
        let r3 = _mm256_loadu_ps(src.add((c_base + 3) * len + t));
        let r4 = _mm256_loadu_ps(src.add((c_base + 4) * len + t));
        let r5 = _mm256_loadu_ps(src.add((c_base + 5) * len + t));
        let r6 = _mm256_loadu_ps(src.add((c_base + 6) * len + t));
        let r7 = _mm256_loadu_ps(src.add((c_base + 7) * len + t));

        let t0 = _mm256_unpacklo_ps(r0, r1);
        let t1 = _mm256_unpackhi_ps(r0, r1);
        let t2 = _mm256_unpacklo_ps(r2, r3);
        let t3 = _mm256_unpackhi_ps(r2, r3);
        let t4 = _mm256_unpacklo_ps(r4, r5);
        let t5 = _mm256_unpackhi_ps(r4, r5);
        let t6 = _mm256_unpacklo_ps(r6, r7);
        let t7 = _mm256_unpackhi_ps(r6, r7);

        let s0 = _mm256_shuffle_ps::<0x44>(t0, t2);
        let s1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
        let s2 = _mm256_shuffle_ps::<0x44>(t1, t3);
        let s3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
        let s4 = _mm256_shuffle_ps::<0x44>(t4, t6);
        let s5 = _mm256_shuffle_ps::<0xEE>(t4, t6);
        let s6 = _mm256_shuffle_ps::<0x44>(t5, t7);
        let s7 = _mm256_shuffle_ps::<0xEE>(t5, t7);

        let o0 = _mm256_permute2f128_ps::<0x20>(s0, s4);
        let o1 = _mm256_permute2f128_ps::<0x20>(s1, s5);
        let o2 = _mm256_permute2f128_ps::<0x20>(s2, s6);
        let o3 = _mm256_permute2f128_ps::<0x20>(s3, s7);
        let o4 = _mm256_permute2f128_ps::<0x31>(s0, s4);
        let o5 = _mm256_permute2f128_ps::<0x31>(s1, s5);
        let o6 = _mm256_permute2f128_ps::<0x31>(s2, s6);
        let o7 = _mm256_permute2f128_ps::<0x31>(s3, s7);

        _mm256_storeu_ps(dst.add(t * stride + c_base), o0);
        _mm256_storeu_ps(dst.add((t + 1) * stride + c_base), o1);
        _mm256_storeu_ps(dst.add((t + 2) * stride + c_base), o2);
        _mm256_storeu_ps(dst.add((t + 3) * stride + c_base), o3);
        _mm256_storeu_ps(dst.add((t + 4) * stride + c_base), o4);
        _mm256_storeu_ps(dst.add((t + 5) * stride + c_base), o5);
        _mm256_storeu_ps(dst.add((t + 6) * stride + c_base), o6);
        _mm256_storeu_ps(dst.add((t + 7) * stride + c_base), o7);
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn transpose_24xl_to_lxc(src: &[f32], len: usize, dst: &mut [f32]) {
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut t = 0;
        while t + 8 <= len {
            transpose_8x8_store(sp, len, t, 0, dp, 24);
            transpose_8x8_store(sp, len, t, 8, dp, 24);
            transpose_8x8_store(sp, len, t, 16, dp, 24);
            t += 8;
        }
        while t < len {
            let out = dp.add(t * 24);
            for c in 0..24 {
                *out.add(c) = *sp.add(c * len + t);
            }
            t += 1;
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn ln64_silu_regs(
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
    ) -> (__m512, __m512, __m512, __m512) {
        let sum = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(x0, x1), _mm512_add_ps(x2, x3)));
        let mean = sum * (1.0_f32 / 64.0_f32);
        let vm = _mm512_set1_ps(mean);
        let d0 = _mm512_sub_ps(x0, vm);
        let d1 = _mm512_sub_ps(x1, vm);
        let d2 = _mm512_sub_ps(x2, vm);
        let d3 = _mm512_sub_ps(x3, vm);
        let vsum = _mm512_reduce_add_ps(_mm512_add_ps(
            _mm512_fmadd_ps(d0, d0, _mm512_mul_ps(d1, d1)),
            _mm512_fmadd_ps(d2, d2, _mm512_mul_ps(d3, d3)),
        ));
        let vi = rsqrt_nr_broadcast_512(vsum * (1.0_f32 / 64.0_f32) + NORM_EPS);
        let (y0, y1) = silu_2x_512(
            _mm512_fmadd_ps(_mm512_mul_ps(d0, vi), w0, b0),
            _mm512_fmadd_ps(_mm512_mul_ps(d1, vi), w1, b1),
        );
        let (y2, y3) = silu_2x_512(
            _mm512_fmadd_ps(_mm512_mul_ps(d2, vi), w2, b2),
            _mm512_fmadd_ps(_mm512_mul_ps(d3, vi), w3, b3),
        );
        (y0, y1, y2, y3)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn ln64_add_silu_regs(
        x0: __m512,
        x1: __m512,
        x2: __m512,
        x3: __m512,
        r_row: *const f32,
        w0: __m512,
        w1: __m512,
        w2: __m512,
        w3: __m512,
        b0: __m512,
        b1: __m512,
        b2: __m512,
        b3: __m512,
    ) -> (__m512, __m512, __m512, __m512) {
        let sum = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(x0, x1), _mm512_add_ps(x2, x3)));
        let mean = sum * (1.0_f32 / 64.0_f32);
        let vm = _mm512_set1_ps(mean);
        let d0 = _mm512_sub_ps(x0, vm);
        let d1 = _mm512_sub_ps(x1, vm);
        let d2 = _mm512_sub_ps(x2, vm);
        let d3 = _mm512_sub_ps(x3, vm);
        let vsum = _mm512_reduce_add_ps(_mm512_add_ps(
            _mm512_fmadd_ps(d0, d0, _mm512_mul_ps(d1, d1)),
            _mm512_fmadd_ps(d2, d2, _mm512_mul_ps(d3, d3)),
        ));
        let vi = rsqrt_nr_broadcast_512(vsum * (1.0_f32 / 64.0_f32) + NORM_EPS);
        let (y0, y1) = silu_2x_512(
            _mm512_add_ps(
                _mm512_fmadd_ps(_mm512_mul_ps(d0, vi), w0, b0),
                _mm512_loadu_ps(r_row),
            ),
            _mm512_add_ps(
                _mm512_fmadd_ps(_mm512_mul_ps(d1, vi), w1, b1),
                _mm512_loadu_ps(r_row.add(16)),
            ),
        );
        let (y2, y3) = silu_2x_512(
            _mm512_add_ps(
                _mm512_fmadd_ps(_mm512_mul_ps(d2, vi), w2, b2),
                _mm512_loadu_ps(r_row.add(32)),
            ),
            _mm512_add_ps(
                _mm512_fmadd_ps(_mm512_mul_ps(d3, vi), w3, b3),
                _mm512_loadu_ps(r_row.add(48)),
            ),
        );
        (y0, y1, y2, y3)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn ln48_silu_regs(
        x0: __m512,
        x1: __m512,
        x2: __m512,
        w0: __m512,
        w1: __m512,
        w2: __m512,
        b0: __m512,
        b1: __m512,
        b2: __m512,
    ) -> (__m512, __m512, __m512) {
        let sum = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(x0, x1), x2));
        let vm = _mm512_set1_ps(sum * (1.0_f32 / 48.0_f32));
        let d0 = _mm512_sub_ps(x0, vm);
        let d1 = _mm512_sub_ps(x1, vm);
        let d2 = _mm512_sub_ps(x2, vm);
        let vsum = _mm512_reduce_add_ps(_mm512_fmadd_ps(
            d0,
            d0,
            _mm512_fmadd_ps(d1, d1, _mm512_mul_ps(d2, d2)),
        ));
        let vi = rsqrt_nr_broadcast_512(vsum * (1.0_f32 / 48.0_f32) + NORM_EPS);
        let (y0, y1) = silu_2x_512(
            _mm512_fmadd_ps(_mm512_mul_ps(d0, vi), w0, b0),
            _mm512_fmadd_ps(_mm512_mul_ps(d1, vi), w1, b1),
        );
        let y2 = silu_ps_512(_mm512_fmadd_ps(_mm512_mul_ps(d2, vi), w2, b2));
        (y0, y1, y2)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn ln48_add_silu_regs(
        x0: __m512,
        x1: __m512,
        x2: __m512,
        r_row: *const f32,
        w0: __m512,
        w1: __m512,
        w2: __m512,
        b0: __m512,
        b1: __m512,
        b2: __m512,
    ) -> (__m512, __m512, __m512) {
        let sum = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(x0, x1), x2));
        let vm = _mm512_set1_ps(sum * (1.0_f32 / 48.0_f32));
        let d0 = _mm512_sub_ps(x0, vm);
        let d1 = _mm512_sub_ps(x1, vm);
        let d2 = _mm512_sub_ps(x2, vm);
        let vsum = _mm512_reduce_add_ps(_mm512_fmadd_ps(
            d0,
            d0,
            _mm512_fmadd_ps(d1, d1, _mm512_mul_ps(d2, d2)),
        ));
        let vi = rsqrt_nr_broadcast_512(vsum * (1.0_f32 / 48.0_f32) + NORM_EPS);
        let (y0, y1) = silu_2x_512(
            _mm512_add_ps(
                _mm512_fmadd_ps(_mm512_mul_ps(d0, vi), w0, b0),
                _mm512_loadu_ps(r_row),
            ),
            _mm512_add_ps(
                _mm512_fmadd_ps(_mm512_mul_ps(d1, vi), w1, b1),
                _mm512_loadu_ps(r_row.add(16)),
            ),
        );
        let y2 = silu_ps_512(_mm512_add_ps(
            _mm512_fmadd_ps(_mm512_mul_ps(d2, vi), w2, b2),
            _mm512_loadu_ps(r_row.add(32)),
        ));
        (y0, y1, y2)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn ln48_silu_4x_store(
        a00: __m512,
        a01: __m512,
        a02: __m512,
        a10: __m512,
        a11: __m512,
        a12: __m512,
        a20: __m512,
        a21: __m512,
        a22: __m512,
        a30: __m512,
        a31: __m512,
        a32: __m512,
        o_base: *mut f32,
        lw0: __m512,
        lw1: __m512,
        lw2: __m512,
        lb0: __m512,
        lb1: __m512,
        lb2: __m512,
    ) {
        let inv48 = _mm_set1_ps(1.0_f32 / 48.0_f32);
        let sum4 = hsum4_512_ps(
            _mm512_add_ps(_mm512_add_ps(a00, a01), a02),
            _mm512_add_ps(_mm512_add_ps(a10, a11), a12),
            _mm512_add_ps(_mm512_add_ps(a20, a21), a22),
            _mm512_add_ps(_mm512_add_ps(a30, a31), a32),
        );
        let bm = _mm512_broadcast_f32x4(_mm_mul_ps(sum4, inv48));
        let m0 = _mm512_permute_ps::<0x00>(bm);
        let m1 = _mm512_permute_ps::<0x55>(bm);
        let m2 = _mm512_permute_ps::<0xAA>(bm);
        let m3 = _mm512_permute_ps::<0xFF>(bm);

        let vsum_p = |x0: __m512, x1: __m512, x2: __m512, m: __m512| -> __m512 {
            let d0 = _mm512_sub_ps(x0, m);
            let d1 = _mm512_sub_ps(x1, m);
            let d2 = _mm512_sub_ps(x2, m);
            _mm512_fmadd_ps(d0, d0, _mm512_fmadd_ps(d1, d1, _mm512_mul_ps(d2, d2)))
        };
        let vsum4 = hsum4_512_ps(
            vsum_p(a00, a01, a02, m0),
            vsum_p(a10, a11, a12, m1),
            vsum_p(a20, a21, a22, m2),
            vsum_p(a30, a31, a32, m3),
        );
        let var4 = _mm_fmadd_ps(vsum4, inv48, _mm_set1_ps(NORM_EPS));
        let r4 = _mm_rsqrt_ps(var4);
        let nr4 = _mm_mul_ps(
            r4,
            _mm_fnmadd_ps(
                _mm_mul_ps(_mm_set1_ps(0.5_f32), var4),
                _mm_mul_ps(r4, r4),
                _mm_set1_ps(1.5_f32),
            ),
        );
        let bi = _mm512_broadcast_f32x4(nr4);
        let vi0 = _mm512_permute_ps::<0x00>(bi);
        let vi1 = _mm512_permute_ps::<0x55>(bi);
        let vi2 = _mm512_permute_ps::<0xAA>(bi);
        let vi3 = _mm512_permute_ps::<0xFF>(bi);

        let z00 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(a00, m0), vi0), lw0, lb0);
        let z01 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(a01, m0), vi0), lw1, lb1);
        let z02 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(a02, m0), vi0), lw2, lb2);
        let z10 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(a10, m1), vi1), lw0, lb0);
        let z11 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(a11, m1), vi1), lw1, lb1);
        let z12 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(a12, m1), vi1), lw2, lb2);
        let z20 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(a20, m2), vi2), lw0, lb0);
        let z21 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(a21, m2), vi2), lw1, lb1);
        let z22 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(a22, m2), vi2), lw2, lb2);
        let z30 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(a30, m3), vi3), lw0, lb0);
        let z31 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(a31, m3), vi3), lw1, lb1);
        let z32 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(a32, m3), vi3), lw2, lb2);

        let (y00, y01) = silu_2x_512(z00, z01);
        let (y02, y10) = silu_2x_512(z02, z10);
        let (y11, y12) = silu_2x_512(z11, z12);
        let (y20, y21) = silu_2x_512(z20, z21);
        let (y22, y30) = silu_2x_512(z22, z30);
        let (y31, y32) = silu_2x_512(z31, z32);
        _mm512_storeu_ps(o_base, y00);
        _mm512_storeu_ps(o_base.add(16), y01);
        _mm512_storeu_ps(o_base.add(32), y02);
        _mm512_storeu_ps(o_base.add(48), y10);
        _mm512_storeu_ps(o_base.add(64), y11);
        _mm512_storeu_ps(o_base.add(80), y12);
        _mm512_storeu_ps(o_base.add(96), y20);
        _mm512_storeu_ps(o_base.add(112), y21);
        _mm512_storeu_ps(o_base.add(128), y22);
        _mm512_storeu_ps(o_base.add(144), y30);
        _mm512_storeu_ps(o_base.add(160), y31);
        _mm512_storeu_ps(o_base.add(176), y32);
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn ln48_add_silu_4x_store(
        a00: __m512,
        a01: __m512,
        a02: __m512,
        a10: __m512,
        a11: __m512,
        a12: __m512,
        a20: __m512,
        a21: __m512,
        a22: __m512,
        a30: __m512,
        a31: __m512,
        a32: __m512,
        r_base: *const f32,
        o_base: *mut f32,
        lw0: __m512,
        lw1: __m512,
        lw2: __m512,
        lb0: __m512,
        lb1: __m512,
        lb2: __m512,
        skip_ptr: Option<*mut f32>,
        skip_overwrite: bool,
    ) {
        let inv48 = _mm_set1_ps(1.0_f32 / 48.0_f32);
        let sum4 = hsum4_512_ps(
            _mm512_add_ps(_mm512_add_ps(a00, a01), a02),
            _mm512_add_ps(_mm512_add_ps(a10, a11), a12),
            _mm512_add_ps(_mm512_add_ps(a20, a21), a22),
            _mm512_add_ps(_mm512_add_ps(a30, a31), a32),
        );
        let bm = _mm512_broadcast_f32x4(_mm_mul_ps(sum4, inv48));
        let m0 = _mm512_permute_ps::<0x00>(bm);
        let m1 = _mm512_permute_ps::<0x55>(bm);
        let m2 = _mm512_permute_ps::<0xAA>(bm);
        let m3 = _mm512_permute_ps::<0xFF>(bm);

        let vsum_p = |x0: __m512, x1: __m512, x2: __m512, m: __m512| -> __m512 {
            let d0 = _mm512_sub_ps(x0, m);
            let d1 = _mm512_sub_ps(x1, m);
            let d2 = _mm512_sub_ps(x2, m);
            _mm512_fmadd_ps(d0, d0, _mm512_fmadd_ps(d1, d1, _mm512_mul_ps(d2, d2)))
        };
        let vsum4 = hsum4_512_ps(
            vsum_p(a00, a01, a02, m0),
            vsum_p(a10, a11, a12, m1),
            vsum_p(a20, a21, a22, m2),
            vsum_p(a30, a31, a32, m3),
        );
        let var4 = _mm_fmadd_ps(vsum4, inv48, _mm_set1_ps(NORM_EPS));
        let r4 = _mm_rsqrt_ps(var4);
        let nr4 = _mm_mul_ps(
            r4,
            _mm_fnmadd_ps(
                _mm_mul_ps(_mm_set1_ps(0.5_f32), var4),
                _mm_mul_ps(r4, r4),
                _mm_set1_ps(1.5_f32),
            ),
        );
        let bi = _mm512_broadcast_f32x4(nr4);
        let vi0 = _mm512_permute_ps::<0x00>(bi);
        let vi1 = _mm512_permute_ps::<0x55>(bi);
        let vi2 = _mm512_permute_ps::<0xAA>(bi);
        let vi3 = _mm512_permute_ps::<0xFF>(bi);

        let z00 = _mm512_add_ps(
            _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(a00, m0), vi0), lw0, lb0),
            _mm512_loadu_ps(r_base),
        );
        let z01 = _mm512_add_ps(
            _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(a01, m0), vi0), lw1, lb1),
            _mm512_loadu_ps(r_base.add(16)),
        );
        let z02 = _mm512_add_ps(
            _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(a02, m0), vi0), lw2, lb2),
            _mm512_loadu_ps(r_base.add(32)),
        );
        let z10 = _mm512_add_ps(
            _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(a10, m1), vi1), lw0, lb0),
            _mm512_loadu_ps(r_base.add(48)),
        );
        let z11 = _mm512_add_ps(
            _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(a11, m1), vi1), lw1, lb1),
            _mm512_loadu_ps(r_base.add(64)),
        );
        let z12 = _mm512_add_ps(
            _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(a12, m1), vi1), lw2, lb2),
            _mm512_loadu_ps(r_base.add(80)),
        );
        let z20 = _mm512_add_ps(
            _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(a20, m2), vi2), lw0, lb0),
            _mm512_loadu_ps(r_base.add(96)),
        );
        let z21 = _mm512_add_ps(
            _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(a21, m2), vi2), lw1, lb1),
            _mm512_loadu_ps(r_base.add(112)),
        );
        let z22 = _mm512_add_ps(
            _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(a22, m2), vi2), lw2, lb2),
            _mm512_loadu_ps(r_base.add(128)),
        );
        let z30 = _mm512_add_ps(
            _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(a30, m3), vi3), lw0, lb0),
            _mm512_loadu_ps(r_base.add(144)),
        );
        let z31 = _mm512_add_ps(
            _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(a31, m3), vi3), lw1, lb1),
            _mm512_loadu_ps(r_base.add(160)),
        );
        let z32 = _mm512_add_ps(
            _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(a32, m3), vi3), lw2, lb2),
            _mm512_loadu_ps(r_base.add(176)),
        );

        let (y00, y01) = silu_2x_512(z00, z01);
        let (y02, y10) = silu_2x_512(z02, z10);
        let (y11, y12) = silu_2x_512(z11, z12);
        let (y20, y21) = silu_2x_512(z20, z21);
        let (y22, y30) = silu_2x_512(z22, z30);
        let (y31, y32) = silu_2x_512(z31, z32);
        _mm512_storeu_ps(o_base, y00);
        _mm512_storeu_ps(o_base.add(16), y01);
        _mm512_storeu_ps(o_base.add(32), y02);
        _mm512_storeu_ps(o_base.add(48), y10);
        _mm512_storeu_ps(o_base.add(64), y11);
        _mm512_storeu_ps(o_base.add(80), y12);
        _mm512_storeu_ps(o_base.add(96), y20);
        _mm512_storeu_ps(o_base.add(112), y21);
        _mm512_storeu_ps(o_base.add(128), y22);
        _mm512_storeu_ps(o_base.add(144), y30);
        _mm512_storeu_ps(o_base.add(160), y31);
        _mm512_storeu_ps(o_base.add(176), y32);

        if let Some(sp) = skip_ptr {
            if skip_overwrite {
                _mm512_storeu_ps(sp, y00);
                _mm512_storeu_ps(sp.add(16), y01);
                _mm512_storeu_ps(sp.add(32), y02);
                _mm512_storeu_ps(sp.add(48), y10);
                _mm512_storeu_ps(sp.add(64), y11);
                _mm512_storeu_ps(sp.add(80), y12);
                _mm512_storeu_ps(sp.add(96), y20);
                _mm512_storeu_ps(sp.add(112), y21);
                _mm512_storeu_ps(sp.add(128), y22);
                _mm512_storeu_ps(sp.add(144), y30);
                _mm512_storeu_ps(sp.add(160), y31);
                _mm512_storeu_ps(sp.add(176), y32);
            } else {
                _mm512_storeu_ps(sp, _mm512_add_ps(_mm512_loadu_ps(sp), y00));
                _mm512_storeu_ps(sp.add(16), _mm512_add_ps(_mm512_loadu_ps(sp.add(16)), y01));
                _mm512_storeu_ps(sp.add(32), _mm512_add_ps(_mm512_loadu_ps(sp.add(32)), y02));
                _mm512_storeu_ps(sp.add(48), _mm512_add_ps(_mm512_loadu_ps(sp.add(48)), y10));
                _mm512_storeu_ps(sp.add(64), _mm512_add_ps(_mm512_loadu_ps(sp.add(64)), y11));
                _mm512_storeu_ps(sp.add(80), _mm512_add_ps(_mm512_loadu_ps(sp.add(80)), y12));
                _mm512_storeu_ps(sp.add(96), _mm512_add_ps(_mm512_loadu_ps(sp.add(96)), y20));
                _mm512_storeu_ps(
                    sp.add(112),
                    _mm512_add_ps(_mm512_loadu_ps(sp.add(112)), y21),
                );
                _mm512_storeu_ps(
                    sp.add(128),
                    _mm512_add_ps(_mm512_loadu_ps(sp.add(128)), y22),
                );
                _mm512_storeu_ps(
                    sp.add(144),
                    _mm512_add_ps(_mm512_loadu_ps(sp.add(144)), y30),
                );
                _mm512_storeu_ps(
                    sp.add(160),
                    _mm512_add_ps(_mm512_loadu_ps(sp.add(160)), y31),
                );
                _mm512_storeu_ps(
                    sp.add(176),
                    _mm512_add_ps(_mm512_loadu_ps(sp.add(176)), y32),
                );
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn ln32_silu_regs(
        x0: __m512,
        x1: __m512,
        w0: __m512,
        w1: __m512,
        b0: __m512,
        b1: __m512,
    ) -> (__m512, __m512) {
        let sum = _mm512_reduce_add_ps(_mm512_add_ps(x0, x1));
        let mean = sum * (1.0_f32 / 32.0_f32);
        let vm = _mm512_set1_ps(mean);
        let d0 = _mm512_sub_ps(x0, vm);
        let d1 = _mm512_sub_ps(x1, vm);
        let vsum = _mm512_reduce_add_ps(_mm512_fmadd_ps(d0, d0, _mm512_mul_ps(d1, d1)));
        let vi = rsqrt_nr_broadcast_512(vsum * (1.0_f32 / 32.0_f32) + NORM_EPS);
        let y0 = silu_ps_512(_mm512_fmadd_ps(_mm512_mul_ps(d0, vi), w0, b0));
        let y1 = silu_ps_512(_mm512_fmadd_ps(_mm512_mul_ps(d1, vi), w1, b1));
        (y0, y1)
    }

    #[inline]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn ln32_add_silu_regs(
        x0: __m512,
        x1: __m512,
        r_row: *const f32,
        w0: __m512,
        w1: __m512,
        b0: __m512,
        b1: __m512,
    ) -> (__m512, __m512) {
        let sum = _mm512_reduce_add_ps(_mm512_add_ps(x0, x1));
        let mean = sum * (1.0_f32 / 32.0_f32);
        let vm = _mm512_set1_ps(mean);
        let d0 = _mm512_sub_ps(x0, vm);
        let d1 = _mm512_sub_ps(x1, vm);
        let vsum = _mm512_reduce_add_ps(_mm512_fmadd_ps(d0, d0, _mm512_mul_ps(d1, d1)));
        let vi = rsqrt_nr_broadcast_512(vsum * (1.0_f32 / 32.0_f32) + NORM_EPS);
        let y0 = silu_ps_512(_mm512_add_ps(
            _mm512_fmadd_ps(_mm512_mul_ps(d0, vi), w0, b0),
            _mm512_loadu_ps(r_row),
        ));
        let y1 = silu_ps_512(_mm512_add_ps(
            _mm512_fmadd_ps(_mm512_mul_ps(d1, vi), w1, b1),
            _mm512_loadu_ps(r_row.add(16)),
        ));
        (y0, y1)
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

    #[inline]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn silu_2x_512(a: __m512, b: __m512) -> (__m512, __m512) {
        let clamp_hi = _mm512_set1_ps(88.0);
        let clamp_lo = _mm512_set1_ps(-88.0);
        let zero = _mm512_setzero_ps();
        let xa = _mm512_max_ps(_mm512_min_ps(_mm512_sub_ps(zero, a), clamp_hi), clamp_lo);
        let xb = _mm512_max_ps(_mm512_min_ps(_mm512_sub_ps(zero, b), clamp_hi), clamp_lo);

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
        let ra = _mm512_fnmadd_ps(ka, ln2_lo, _mm512_fnmadd_ps(ka, ln2_hi, xa));
        let rb = _mm512_fnmadd_ps(kb, ln2_lo, _mm512_fnmadd_ps(kb, ln2_hi, xb));

        let c6 = _mm512_set1_ps(1.0 / 720.0);
        let c5 = _mm512_set1_ps(1.0 / 120.0);
        let c4 = _mm512_set1_ps(1.0 / 24.0);
        let c3 = _mm512_set1_ps(1.0 / 6.0);
        let c2 = _mm512_set1_ps(0.5);
        let one = _mm512_set1_ps(1.0);

        let mut pa = _mm512_fmadd_ps(c6, ra, c5);
        let mut pb = _mm512_fmadd_ps(c6, rb, c5);
        pa = _mm512_fmadd_ps(pa, ra, c4);
        pb = _mm512_fmadd_ps(pb, rb, c4);
        pa = _mm512_fmadd_ps(pa, ra, c3);
        pb = _mm512_fmadd_ps(pb, rb, c3);
        pa = _mm512_fmadd_ps(pa, ra, c2);
        pb = _mm512_fmadd_ps(pb, rb, c2);
        pa = _mm512_fmadd_ps(pa, ra, one);
        pb = _mm512_fmadd_ps(pb, rb, one);
        pa = _mm512_fmadd_ps(pa, ra, one);
        pb = _mm512_fmadd_ps(pb, rb, one);

        let pow2ka = _mm512_scalef_ps(pa, ka);
        let pow2kb = _mm512_scalef_ps(pb, kb);
        let da = _mm512_add_ps(pow2ka, one);
        let db = _mm512_add_ps(pow2kb, one);
        (
            _mm512_mul_ps(a, rcp_nr_ps_512(da)),
            _mm512_mul_ps(b, rcp_nr_ps_512(db)),
        )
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
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn ln32_silu_4x_store(
        x00: __m512,
        x01: __m512,
        x10: __m512,
        x11: __m512,
        x20: __m512,
        x21: __m512,
        x30: __m512,
        x31: __m512,
        o_base: *mut f32,
        w0: __m512,
        w1: __m512,
        b0: __m512,
        b1: __m512,
    ) {
        let inv32 = _mm_set1_ps(1.0_f32 / 32.0_f32);
        let sum4 = hsum4_512_ps(
            _mm512_add_ps(x00, x01),
            _mm512_add_ps(x10, x11),
            _mm512_add_ps(x20, x21),
            _mm512_add_ps(x30, x31),
        );
        let bm = _mm512_broadcast_f32x4(_mm_mul_ps(sum4, inv32));
        let m0 = _mm512_permute_ps::<0x00>(bm);
        let m1 = _mm512_permute_ps::<0x55>(bm);
        let m2 = _mm512_permute_ps::<0xAA>(bm);
        let m3 = _mm512_permute_ps::<0xFF>(bm);

        let d00 = _mm512_sub_ps(x00, m0);
        let d01 = _mm512_sub_ps(x01, m0);
        let d10 = _mm512_sub_ps(x10, m1);
        let d11 = _mm512_sub_ps(x11, m1);
        let d20 = _mm512_sub_ps(x20, m2);
        let d21 = _mm512_sub_ps(x21, m2);
        let d30 = _mm512_sub_ps(x30, m3);
        let d31 = _mm512_sub_ps(x31, m3);

        let vsum4 = hsum4_512_ps(
            _mm512_fmadd_ps(d00, d00, _mm512_mul_ps(d01, d01)),
            _mm512_fmadd_ps(d10, d10, _mm512_mul_ps(d11, d11)),
            _mm512_fmadd_ps(d20, d20, _mm512_mul_ps(d21, d21)),
            _mm512_fmadd_ps(d30, d30, _mm512_mul_ps(d31, d31)),
        );
        let var4 = _mm_fmadd_ps(vsum4, inv32, _mm_set1_ps(NORM_EPS));
        let r4 = _mm_rsqrt_ps(var4);
        let nr4 = _mm_mul_ps(
            r4,
            _mm_fnmadd_ps(
                _mm_mul_ps(_mm_set1_ps(0.5_f32), var4),
                _mm_mul_ps(r4, r4),
                _mm_set1_ps(1.5_f32),
            ),
        );
        let bi = _mm512_broadcast_f32x4(nr4);

        let vi0 = _mm512_permute_ps::<0x00>(bi);
        let vi1 = _mm512_permute_ps::<0x55>(bi);
        let (y00, y01, y10, y11) = silu_4x_512(
            _mm512_fmadd_ps(_mm512_mul_ps(d00, vi0), w0, b0),
            _mm512_fmadd_ps(_mm512_mul_ps(d01, vi0), w1, b1),
            _mm512_fmadd_ps(_mm512_mul_ps(d10, vi1), w0, b0),
            _mm512_fmadd_ps(_mm512_mul_ps(d11, vi1), w1, b1),
        );
        _mm512_storeu_ps(o_base, y00);
        _mm512_storeu_ps(o_base.add(16), y01);
        _mm512_storeu_ps(o_base.add(32), y10);
        _mm512_storeu_ps(o_base.add(48), y11);

        let vi2 = _mm512_permute_ps::<0xAA>(bi);
        let vi3 = _mm512_permute_ps::<0xFF>(bi);
        let (y20, y21, y30, y31) = silu_4x_512(
            _mm512_fmadd_ps(_mm512_mul_ps(d20, vi2), w0, b0),
            _mm512_fmadd_ps(_mm512_mul_ps(d21, vi2), w1, b1),
            _mm512_fmadd_ps(_mm512_mul_ps(d30, vi3), w0, b0),
            _mm512_fmadd_ps(_mm512_mul_ps(d31, vi3), w1, b1),
        );
        _mm512_storeu_ps(o_base.add(64), y20);
        _mm512_storeu_ps(o_base.add(80), y21);
        _mm512_storeu_ps(o_base.add(96), y30);
        _mm512_storeu_ps(o_base.add(112), y31);
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn ln32_silu_film_4x_store(
        x00: __m512,
        x01: __m512,
        x10: __m512,
        x11: __m512,
        x20: __m512,
        x21: __m512,
        x30: __m512,
        x31: __m512,
        o_base: *mut f32,
        w0: __m512,
        w1: __m512,
        b0: __m512,
        b1: __m512,
        fs0: __m512,
        fs1: __m512,
        fh0: __m512,
        fh1: __m512,
    ) {
        let inv32 = _mm_set1_ps(1.0_f32 / 32.0_f32);
        let sum4 = hsum4_512_ps(
            _mm512_add_ps(x00, x01),
            _mm512_add_ps(x10, x11),
            _mm512_add_ps(x20, x21),
            _mm512_add_ps(x30, x31),
        );
        let bm = _mm512_broadcast_f32x4(_mm_mul_ps(sum4, inv32));
        let m0 = _mm512_permute_ps::<0x00>(bm);
        let m1 = _mm512_permute_ps::<0x55>(bm);
        let m2 = _mm512_permute_ps::<0xAA>(bm);
        let m3 = _mm512_permute_ps::<0xFF>(bm);

        let d00 = _mm512_sub_ps(x00, m0);
        let d01 = _mm512_sub_ps(x01, m0);
        let d10 = _mm512_sub_ps(x10, m1);
        let d11 = _mm512_sub_ps(x11, m1);
        let d20 = _mm512_sub_ps(x20, m2);
        let d21 = _mm512_sub_ps(x21, m2);
        let d30 = _mm512_sub_ps(x30, m3);
        let d31 = _mm512_sub_ps(x31, m3);

        let vsum4 = hsum4_512_ps(
            _mm512_fmadd_ps(d00, d00, _mm512_mul_ps(d01, d01)),
            _mm512_fmadd_ps(d10, d10, _mm512_mul_ps(d11, d11)),
            _mm512_fmadd_ps(d20, d20, _mm512_mul_ps(d21, d21)),
            _mm512_fmadd_ps(d30, d30, _mm512_mul_ps(d31, d31)),
        );
        let var4 = _mm_fmadd_ps(vsum4, inv32, _mm_set1_ps(NORM_EPS));
        let r4 = _mm_rsqrt_ps(var4);
        let nr4 = _mm_mul_ps(
            r4,
            _mm_fnmadd_ps(
                _mm_mul_ps(_mm_set1_ps(0.5_f32), var4),
                _mm_mul_ps(r4, r4),
                _mm_set1_ps(1.5_f32),
            ),
        );
        let bi = _mm512_broadcast_f32x4(nr4);

        let vi0 = _mm512_permute_ps::<0x00>(bi);
        let vi1 = _mm512_permute_ps::<0x55>(bi);
        let (y00, y01, y10, y11) = silu_4x_512(
            _mm512_fmadd_ps(_mm512_mul_ps(d00, vi0), w0, b0),
            _mm512_fmadd_ps(_mm512_mul_ps(d01, vi0), w1, b1),
            _mm512_fmadd_ps(_mm512_mul_ps(d10, vi1), w0, b0),
            _mm512_fmadd_ps(_mm512_mul_ps(d11, vi1), w1, b1),
        );
        _mm512_storeu_ps(o_base, _mm512_fmadd_ps(y00, fs0, fh0));
        _mm512_storeu_ps(o_base.add(16), _mm512_fmadd_ps(y01, fs1, fh1));
        _mm512_storeu_ps(o_base.add(32), _mm512_fmadd_ps(y10, fs0, fh0));
        _mm512_storeu_ps(o_base.add(48), _mm512_fmadd_ps(y11, fs1, fh1));

        let vi2 = _mm512_permute_ps::<0xAA>(bi);
        let vi3 = _mm512_permute_ps::<0xFF>(bi);
        let (y20, y21, y30, y31) = silu_4x_512(
            _mm512_fmadd_ps(_mm512_mul_ps(d20, vi2), w0, b0),
            _mm512_fmadd_ps(_mm512_mul_ps(d21, vi2), w1, b1),
            _mm512_fmadd_ps(_mm512_mul_ps(d30, vi3), w0, b0),
            _mm512_fmadd_ps(_mm512_mul_ps(d31, vi3), w1, b1),
        );
        _mm512_storeu_ps(o_base.add(64), _mm512_fmadd_ps(y20, fs0, fh0));
        _mm512_storeu_ps(o_base.add(80), _mm512_fmadd_ps(y21, fs1, fh1));
        _mm512_storeu_ps(o_base.add(96), _mm512_fmadd_ps(y30, fs0, fh0));
        _mm512_storeu_ps(o_base.add(112), _mm512_fmadd_ps(y31, fs1, fh1));
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn ln32_add_silu_4x_store(
        x00: __m512,
        x01: __m512,
        x10: __m512,
        x11: __m512,
        x20: __m512,
        x21: __m512,
        x30: __m512,
        x31: __m512,
        r_base: *const f32,
        o_base: *mut f32,
        w0: __m512,
        w1: __m512,
        b0: __m512,
        b1: __m512,
    ) {
        let inv32 = _mm_set1_ps(1.0_f32 / 32.0_f32);
        let sum4 = hsum4_512_ps(
            _mm512_add_ps(x00, x01),
            _mm512_add_ps(x10, x11),
            _mm512_add_ps(x20, x21),
            _mm512_add_ps(x30, x31),
        );
        let bm = _mm512_broadcast_f32x4(_mm_mul_ps(sum4, inv32));
        let m0 = _mm512_permute_ps::<0x00>(bm);
        let m1 = _mm512_permute_ps::<0x55>(bm);
        let m2 = _mm512_permute_ps::<0xAA>(bm);
        let m3 = _mm512_permute_ps::<0xFF>(bm);

        let d00 = _mm512_sub_ps(x00, m0);
        let d01 = _mm512_sub_ps(x01, m0);
        let d10 = _mm512_sub_ps(x10, m1);
        let d11 = _mm512_sub_ps(x11, m1);
        let d20 = _mm512_sub_ps(x20, m2);
        let d21 = _mm512_sub_ps(x21, m2);
        let d30 = _mm512_sub_ps(x30, m3);
        let d31 = _mm512_sub_ps(x31, m3);

        let vsum4 = hsum4_512_ps(
            _mm512_fmadd_ps(d00, d00, _mm512_mul_ps(d01, d01)),
            _mm512_fmadd_ps(d10, d10, _mm512_mul_ps(d11, d11)),
            _mm512_fmadd_ps(d20, d20, _mm512_mul_ps(d21, d21)),
            _mm512_fmadd_ps(d30, d30, _mm512_mul_ps(d31, d31)),
        );
        let var4 = _mm_fmadd_ps(vsum4, inv32, _mm_set1_ps(NORM_EPS));
        let r4 = _mm_rsqrt_ps(var4);
        let nr4 = _mm_mul_ps(
            r4,
            _mm_fnmadd_ps(
                _mm_mul_ps(_mm_set1_ps(0.5_f32), var4),
                _mm_mul_ps(r4, r4),
                _mm_set1_ps(1.5_f32),
            ),
        );
        let bi = _mm512_broadcast_f32x4(nr4);

        let vi0 = _mm512_permute_ps::<0x00>(bi);
        let vi1 = _mm512_permute_ps::<0x55>(bi);
        let (y00, y01, y10, y11) = silu_4x_512(
            _mm512_add_ps(
                _mm512_fmadd_ps(_mm512_mul_ps(d00, vi0), w0, b0),
                _mm512_loadu_ps(r_base),
            ),
            _mm512_add_ps(
                _mm512_fmadd_ps(_mm512_mul_ps(d01, vi0), w1, b1),
                _mm512_loadu_ps(r_base.add(16)),
            ),
            _mm512_add_ps(
                _mm512_fmadd_ps(_mm512_mul_ps(d10, vi1), w0, b0),
                _mm512_loadu_ps(r_base.add(32)),
            ),
            _mm512_add_ps(
                _mm512_fmadd_ps(_mm512_mul_ps(d11, vi1), w1, b1),
                _mm512_loadu_ps(r_base.add(48)),
            ),
        );
        _mm512_storeu_ps(o_base, y00);
        _mm512_storeu_ps(o_base.add(16), y01);
        _mm512_storeu_ps(o_base.add(32), y10);
        _mm512_storeu_ps(o_base.add(48), y11);

        let vi2 = _mm512_permute_ps::<0xAA>(bi);
        let vi3 = _mm512_permute_ps::<0xFF>(bi);
        let (y20, y21, y30, y31) = silu_4x_512(
            _mm512_add_ps(
                _mm512_fmadd_ps(_mm512_mul_ps(d20, vi2), w0, b0),
                _mm512_loadu_ps(r_base.add(64)),
            ),
            _mm512_add_ps(
                _mm512_fmadd_ps(_mm512_mul_ps(d21, vi2), w1, b1),
                _mm512_loadu_ps(r_base.add(80)),
            ),
            _mm512_add_ps(
                _mm512_fmadd_ps(_mm512_mul_ps(d30, vi3), w0, b0),
                _mm512_loadu_ps(r_base.add(96)),
            ),
            _mm512_add_ps(
                _mm512_fmadd_ps(_mm512_mul_ps(d31, vi3), w1, b1),
                _mm512_loadu_ps(r_base.add(112)),
            ),
        );
        _mm512_storeu_ps(o_base.add(64), y20);
        _mm512_storeu_ps(o_base.add(80), y21);
        _mm512_storeu_ps(o_base.add(96), y30);
        _mm512_storeu_ps(o_base.add(112), y31);
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn active_channels_24(features_24xl: &[f32], len: usize) -> ([usize; 24], usize) {
        let mut active = [0usize; 24];
        let mut n_act = 0usize;
        let abs_mask = _mm512_set1_epi32(0x7FFF_FFFFu32 as i32);
        let fp = features_24xl.as_ptr();
        for c in 0..24usize {
            let cp = fp.add(c * len);
            let mut nz = false;
            let mut i = 0usize;
            while i + 64 <= len {
                let v0 = _mm512_loadu_si512(cp.add(i) as *const __m512i);
                let v1 = _mm512_loadu_si512(cp.add(i + 16) as *const __m512i);
                let v2 = _mm512_loadu_si512(cp.add(i + 32) as *const __m512i);
                let v3 = _mm512_loadu_si512(cp.add(i + 48) as *const __m512i);
                let acc = _mm512_or_si512(_mm512_or_si512(v0, v1), _mm512_or_si512(v2, v3));
                if _mm512_test_epi32_mask(acc, abs_mask) != 0 {
                    nz = true;
                    break;
                }
                i += 64;
            }
            if !nz {
                while i + 16 <= len {
                    let v = _mm512_loadu_si512(cp.add(i) as *const __m512i);
                    if _mm512_test_epi32_mask(v, abs_mask) != 0 {
                        nz = true;
                        break;
                    }
                    i += 16;
                }
            }
            if !nz {
                while i < len {
                    if (*cp.add(i)).to_bits() & 0x7FFF_FFFF != 0 {
                        nz = true;
                        break;
                    }
                    i += 1;
                }
            }
            if nz {
                active[n_act] = c;
                n_act += 1;
            }
        }
        (active, n_act)
    }

    #[target_feature(enable = "avx512f,fma")]
    unsafe fn coarse_stem_ln_silu_64(
        len: usize,
        w_stem: &[f32],
        ln_w: &[f32],
        ln_b: &[f32],
        features_24xl: &[f32],
        out_lc: &mut [f32],
        active_ics: &[usize],
    ) {
        let fp = features_24xl.as_ptr();
        let out_ptr = out_lc.as_mut_ptr();
        let w_ptr = w_stem.as_ptr();
        let lw0 = _mm512_loadu_ps(ln_w.as_ptr());
        let lw1 = _mm512_loadu_ps(ln_w.as_ptr().add(16));
        let lw2 = _mm512_loadu_ps(ln_w.as_ptr().add(32));
        let lw3 = _mm512_loadu_ps(ln_w.as_ptr().add(48));
        let lb0 = _mm512_loadu_ps(ln_b.as_ptr());
        let lb1 = _mm512_loadu_ps(ln_b.as_ptr().add(16));
        let lb2 = _mm512_loadu_ps(ln_b.as_ptr().add(32));
        let lb3 = _mm512_loadu_ps(ln_b.as_ptr().add(48));

        let t_mid_start = 3usize.min(len);
        let t_mid_end = len
            .saturating_add(3)
            .saturating_sub(6)
            .min(len)
            .max(t_mid_start);

        let border = |t: usize| {
            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            let mut a2 = _mm512_setzero_ps();
            let mut a3 = _mm512_setzero_ps();
            for k in 0..7usize {
                let in_pos = (t + k) as isize - 3;
                if in_pos < 0 || (in_pos as usize) >= len {
                    continue;
                }
                let p_off = in_pos as usize;
                let wk = w_ptr.add(k * 24 * 64);
                for &ic in active_ics {
                    let x = _mm512_set1_ps(*fp.add(ic * len + p_off));
                    let wr = wk.add(ic * 64);
                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(wr), x, a0);
                    a1 = _mm512_fmadd_ps(_mm512_loadu_ps(wr.add(16)), x, a1);
                    a2 = _mm512_fmadd_ps(_mm512_loadu_ps(wr.add(32)), x, a2);
                    a3 = _mm512_fmadd_ps(_mm512_loadu_ps(wr.add(48)), x, a3);
                }
            }
            let (y0, y1, y2, y3) =
                ln64_silu_regs(a0, a1, a2, a3, lw0, lw1, lw2, lw3, lb0, lb1, lb2, lb3);
            let or = out_ptr.add(t * 64);
            _mm512_storeu_ps(or, y0);
            _mm512_storeu_ps(or.add(16), y1);
            _mm512_storeu_ps(or.add(32), y2);
            _mm512_storeu_ps(or.add(48), y3);
        };

        for t in 0..t_mid_start {
            border(t);
        }
        let mut t = t_mid_start;
        let abs_mask = _mm512_set1_epi32(0x7FFF_FFFFu32 as i32);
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

            let base0 = t - 3;
            for &ic in active_ics {
                let f_ic = fp.add(ic * len + base0);
                let z_win = _mm512_maskz_loadu_epi32(0x03FF, f_ic as *const i32);
                if _mm512_test_epi32_mask(z_win, abs_mask) == 0 {
                    continue;
                }
                let ic64 = ic * 64;
                for k in 0..7usize {
                    let wr = w_ptr.add(k * 24 * 64 + ic64);
                    let w0 = _mm512_loadu_ps(wr);
                    let w1 = _mm512_loadu_ps(wr.add(16));
                    let w2 = _mm512_loadu_ps(wr.add(32));
                    let w3 = _mm512_loadu_ps(wr.add(48));
                    let bx = _mm512_broadcast_f32x4(_mm_loadu_ps(f_ic.add(k)));
                    let x0 = _mm512_permute_ps::<0x00>(bx);
                    let x1 = _mm512_permute_ps::<0x55>(bx);
                    let x2 = _mm512_permute_ps::<0xAA>(bx);
                    let x3 = _mm512_permute_ps::<0xFF>(bx);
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
            ln64_silu_4x_store(
                a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33,
                or0, lw0, lw1, lw2, lw3, lb0, lb1, lb2, lb3,
            );
            t += 4;
        }
        while t < len {
            border(t);
            t += 1;
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn ln64_silu_4x_store(
        a00: __m512,
        a01: __m512,
        a02: __m512,
        a03: __m512,
        a10: __m512,
        a11: __m512,
        a12: __m512,
        a13: __m512,
        a20: __m512,
        a21: __m512,
        a22: __m512,
        a23: __m512,
        a30: __m512,
        a31: __m512,
        a32: __m512,
        a33: __m512,
        o_base: *mut f32,
        lw0: __m512,
        lw1: __m512,
        lw2: __m512,
        lw3: __m512,
        lb0: __m512,
        lb1: __m512,
        lb2: __m512,
        lb3: __m512,
    ) {
        let inv64 = _mm_set1_ps(1.0_f32 / 64.0_f32);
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

        let vsum_p = |x0: __m512, x1: __m512, x2: __m512, x3: __m512, m: __m512| -> __m512 {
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
        let var4 = _mm_fmadd_ps(vsum4, inv64, _mm_set1_ps(NORM_EPS));
        let inv4 = _mm_div_ps(_mm_set1_ps(1.0_f32), _mm_sqrt_ps(var4));
        let bi = _mm512_broadcast_f32x4(inv4);

        let emit_one =
            |pos: usize, x0: __m512, x1: __m512, x2: __m512, x3: __m512, m: __m512, vi: __m512| {
                let op = o_base.add(pos * 64);
                let (y0, y1, y2, y3) = silu_4x_512(
                    _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(x0, m), vi), lw0, lb0),
                    _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(x1, m), vi), lw1, lb1),
                    _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(x2, m), vi), lw2, lb2),
                    _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(x3, m), vi), lw3, lb3),
                );
                _mm512_storeu_ps(op, y0);
                _mm512_storeu_ps(op.add(16), y1);
                _mm512_storeu_ps(op.add(32), y2);
                _mm512_storeu_ps(op.add(48), y3);
            };

        emit_one(0, a00, a01, a02, a03, m0, _mm512_permute_ps::<0x00>(bi));
        emit_one(1, a10, a11, a12, a13, m1, _mm512_permute_ps::<0x55>(bi));
        emit_one(2, a20, a21, a22, a23, m2, _mm512_permute_ps::<0xAA>(bi));
        emit_one(3, a30, a31, a32, a33, m3, _mm512_permute_ps::<0xFF>(bi));
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn ln64_silu_2x_store(
        a00: __m512,
        a01: __m512,
        a02: __m512,
        a03: __m512,
        a10: __m512,
        a11: __m512,
        a12: __m512,
        a13: __m512,
        o_base: *mut f32,
        lw0: __m512,
        lw1: __m512,
        lw2: __m512,
        lw3: __m512,
        lb0: __m512,
        lb1: __m512,
        lb2: __m512,
        lb3: __m512,
    ) {
        let inv64 = _mm_set1_ps(1.0_f32 / 64.0_f32);
        let z = _mm512_setzero_ps();
        let sum4 = hsum4_512_ps(
            _mm512_add_ps(_mm512_add_ps(a00, a01), _mm512_add_ps(a02, a03)),
            _mm512_add_ps(_mm512_add_ps(a10, a11), _mm512_add_ps(a12, a13)),
            z,
            z,
        );
        let bm = _mm512_broadcast_f32x4(_mm_mul_ps(sum4, inv64));
        let m0 = _mm512_permute_ps::<0x00>(bm);
        let m1 = _mm512_permute_ps::<0x55>(bm);

        let vsum_p = |x0: __m512, x1: __m512, x2: __m512, x3: __m512, m: __m512| -> __m512 {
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
            z,
            z,
        );
        let var4 = _mm_fmadd_ps(vsum4, inv64, _mm_set1_ps(NORM_EPS));
        let inv4 = _mm_div_ps(_mm_set1_ps(1.0_f32), _mm_sqrt_ps(var4));
        let bi = _mm512_broadcast_f32x4(inv4);

        let emit_one =
            |pos: usize, x0: __m512, x1: __m512, x2: __m512, x3: __m512, m: __m512, vi: __m512| {
                let op = o_base.add(pos * 64);
                let (y0, y1, y2, y3) = silu_4x_512(
                    _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(x0, m), vi), lw0, lb0),
                    _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(x1, m), vi), lw1, lb1),
                    _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(x2, m), vi), lw2, lb2),
                    _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(x3, m), vi), lw3, lb3),
                );
                _mm512_storeu_ps(op, y0);
                _mm512_storeu_ps(op.add(16), y1);
                _mm512_storeu_ps(op.add(32), y2);
                _mm512_storeu_ps(op.add(48), y3);
            };
        emit_one(0, a00, a01, a02, a03, m0, _mm512_permute_ps::<0x00>(bi));
        emit_one(1, a10, a11, a12, a13, m1, _mm512_permute_ps::<0x55>(bi));
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn ln64_add_silu_4x_store(
        a00: __m512,
        a01: __m512,
        a02: __m512,
        a03: __m512,
        a10: __m512,
        a11: __m512,
        a12: __m512,
        a13: __m512,
        a20: __m512,
        a21: __m512,
        a22: __m512,
        a23: __m512,
        a30: __m512,
        a31: __m512,
        a32: __m512,
        a33: __m512,
        r_base: *const f32,
        o_base: *mut f32,
        lw0: __m512,
        lw1: __m512,
        lw2: __m512,
        lw3: __m512,
        lb0: __m512,
        lb1: __m512,
        lb2: __m512,
        lb3: __m512,
        skip_ptr: Option<*mut f32>,
        skip_overwrite: bool,
    ) {
        let inv64 = _mm_set1_ps(1.0_f32 / 64.0_f32);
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

        let vsum_p = |x0: __m512, x1: __m512, x2: __m512, x3: __m512, m: __m512| -> __m512 {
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
        let var4 = _mm_fmadd_ps(vsum4, inv64, _mm_set1_ps(NORM_EPS));
        let inv4 = _mm_div_ps(_mm_set1_ps(1.0_f32), _mm_sqrt_ps(var4));
        let bi = _mm512_broadcast_f32x4(inv4);

        let emit_one =
            |pos: usize, x0: __m512, x1: __m512, x2: __m512, x3: __m512, m: __m512, vi: __m512| {
                let off = pos * 64;
                let rp = r_base.add(off);
                let op = o_base.add(off);
                let (y0, y1, y2, y3) = silu_4x_512(
                    _mm512_add_ps(
                        _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(x0, m), vi), lw0, lb0),
                        _mm512_loadu_ps(rp),
                    ),
                    _mm512_add_ps(
                        _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(x1, m), vi), lw1, lb1),
                        _mm512_loadu_ps(rp.add(16)),
                    ),
                    _mm512_add_ps(
                        _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(x2, m), vi), lw2, lb2),
                        _mm512_loadu_ps(rp.add(32)),
                    ),
                    _mm512_add_ps(
                        _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(x3, m), vi), lw3, lb3),
                        _mm512_loadu_ps(rp.add(48)),
                    ),
                );
                _mm512_storeu_ps(op, y0);
                _mm512_storeu_ps(op.add(16), y1);
                _mm512_storeu_ps(op.add(32), y2);
                _mm512_storeu_ps(op.add(48), y3);
                if let Some(sp) = skip_ptr {
                    let s = sp.add(off);
                    if skip_overwrite {
                        _mm512_storeu_ps(s, y0);
                        _mm512_storeu_ps(s.add(16), y1);
                        _mm512_storeu_ps(s.add(32), y2);
                        _mm512_storeu_ps(s.add(48), y3);
                    } else {
                        _mm512_storeu_ps(s, _mm512_add_ps(_mm512_loadu_ps(s), y0));
                        _mm512_storeu_ps(s.add(16), _mm512_add_ps(_mm512_loadu_ps(s.add(16)), y1));
                        _mm512_storeu_ps(s.add(32), _mm512_add_ps(_mm512_loadu_ps(s.add(32)), y2));
                        _mm512_storeu_ps(s.add(48), _mm512_add_ps(_mm512_loadu_ps(s.add(48)), y3));
                    }
                }
            };

        emit_one(0, a00, a01, a02, a03, m0, _mm512_permute_ps::<0x00>(bi));
        emit_one(1, a10, a11, a12, a13, m1, _mm512_permute_ps::<0x55>(bi));
        emit_one(2, a20, a21, a22, a23, m2, _mm512_permute_ps::<0xAA>(bi));
        emit_one(3, a30, a31, a32, a33, m3, _mm512_permute_ps::<0xFF>(bi));
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn ln64_add_silu_2x_store(
        a00: __m512,
        a01: __m512,
        a02: __m512,
        a03: __m512,
        a10: __m512,
        a11: __m512,
        a12: __m512,
        a13: __m512,
        r_base: *const f32,
        o_base: *mut f32,
        lw0: __m512,
        lw1: __m512,
        lw2: __m512,
        lw3: __m512,
        lb0: __m512,
        lb1: __m512,
        lb2: __m512,
        lb3: __m512,
        skip_ptr: Option<*mut f32>,
        skip_overwrite: bool,
    ) {
        let inv64 = _mm_set1_ps(1.0_f32 / 64.0_f32);
        let z = _mm512_setzero_ps();
        let sum4 = hsum4_512_ps(
            _mm512_add_ps(_mm512_add_ps(a00, a01), _mm512_add_ps(a02, a03)),
            _mm512_add_ps(_mm512_add_ps(a10, a11), _mm512_add_ps(a12, a13)),
            z,
            z,
        );
        let bm = _mm512_broadcast_f32x4(_mm_mul_ps(sum4, inv64));
        let m0 = _mm512_permute_ps::<0x00>(bm);
        let m1 = _mm512_permute_ps::<0x55>(bm);

        let vsum_p = |x0: __m512, x1: __m512, x2: __m512, x3: __m512, m: __m512| -> __m512 {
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
            z,
            z,
        );
        let var4 = _mm_fmadd_ps(vsum4, inv64, _mm_set1_ps(NORM_EPS));
        let inv4 = _mm_div_ps(_mm_set1_ps(1.0_f32), _mm_sqrt_ps(var4));
        let bi = _mm512_broadcast_f32x4(inv4);

        let emit_one = |pos: usize, x0, x1, x2, x3, m, vi| {
            let off = pos * 64;
            let rp = r_base.add(off);
            let op = o_base.add(off);
            let (y0, y1, y2, y3) = silu_4x_512(
                _mm512_add_ps(
                    _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(x0, m), vi), lw0, lb0),
                    _mm512_loadu_ps(rp),
                ),
                _mm512_add_ps(
                    _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(x1, m), vi), lw1, lb1),
                    _mm512_loadu_ps(rp.add(16)),
                ),
                _mm512_add_ps(
                    _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(x2, m), vi), lw2, lb2),
                    _mm512_loadu_ps(rp.add(32)),
                ),
                _mm512_add_ps(
                    _mm512_fmadd_ps(_mm512_mul_ps(_mm512_sub_ps(x3, m), vi), lw3, lb3),
                    _mm512_loadu_ps(rp.add(48)),
                ),
            );
            _mm512_storeu_ps(op, y0);
            _mm512_storeu_ps(op.add(16), y1);
            _mm512_storeu_ps(op.add(32), y2);
            _mm512_storeu_ps(op.add(48), y3);
            if let Some(sp) = skip_ptr {
                let s = sp.add(off);
                if skip_overwrite {
                    _mm512_storeu_ps(s, y0);
                    _mm512_storeu_ps(s.add(16), y1);
                    _mm512_storeu_ps(s.add(32), y2);
                    _mm512_storeu_ps(s.add(48), y3);
                } else {
                    _mm512_storeu_ps(s, _mm512_add_ps(_mm512_loadu_ps(s), y0));
                    _mm512_storeu_ps(s.add(16), _mm512_add_ps(_mm512_loadu_ps(s.add(16)), y1));
                    _mm512_storeu_ps(s.add(32), _mm512_add_ps(_mm512_loadu_ps(s.add(32)), y2));
                    _mm512_storeu_ps(s.add(48), _mm512_add_ps(_mm512_loadu_ps(s.add(48)), y3));
                }
            }
        };
        emit_one(0, a00, a01, a02, a03, m0, _mm512_permute_ps::<0x00>(bi));
        emit_one(1, a10, a11, a12, a13, m1, _mm512_permute_ps::<0x55>(bi));
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn pw_ln_add_silu_64(
        len: usize,
        pw_w: &[f32],
        pw_b: &[f32],
        ln_w: &[f32],
        ln_b: &[f32],
        in_lc: &[f32],
        res_lc: &[f32],
        out_lc: &mut [f32],
        skip_lc: Option<(&mut [f32], bool)>,
    ) {
        let in_ptr = in_lc.as_ptr();
        let res_ptr = res_lc.as_ptr();
        let out_ptr = out_lc.as_mut_ptr();
        let w_ptr = pw_w.as_ptr();

        let skip_overwrite = skip_lc.as_ref().map(|(_, ow)| *ow).unwrap_or(false);
        let skip_ptr = skip_lc.map(|(s, _)| s.as_mut_ptr());
        let vb0 = _mm512_loadu_ps(pw_b.as_ptr());
        let vb1 = _mm512_loadu_ps(pw_b.as_ptr().add(16));
        let vb2 = _mm512_loadu_ps(pw_b.as_ptr().add(32));
        let vb3 = _mm512_loadu_ps(pw_b.as_ptr().add(48));
        let lw0 = _mm512_loadu_ps(ln_w.as_ptr());
        let lw1 = _mm512_loadu_ps(ln_w.as_ptr().add(16));
        let lw2 = _mm512_loadu_ps(ln_w.as_ptr().add(32));
        let lw3 = _mm512_loadu_ps(ln_w.as_ptr().add(48));
        let lb0 = _mm512_loadu_ps(ln_b.as_ptr());
        let lb1 = _mm512_loadu_ps(ln_b.as_ptr().add(16));
        let lb2 = _mm512_loadu_ps(ln_b.as_ptr().add(32));
        let lb3 = _mm512_loadu_ps(ln_b.as_ptr().add(48));

        let mut t = 0;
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

            let ir0 = in_ptr.add(t * 64);
            let ir1 = ir0.add(64);
            let ir2 = ir0.add(128);
            let ir3 = ir0.add(192);
            let ir4 = ir0.add(256);
            let ir5 = ir0.add(320);
            for ic in 0..64usize {
                let wr = w_ptr.add(ic * 64);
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
            let rr0 = res_ptr.add(t * 64);
            let or0 = out_ptr.add(t * 64);
            ln64_add_silu_4x_store(
                a00,
                a01,
                a02,
                a03,
                a10,
                a11,
                a12,
                a13,
                a20,
                a21,
                a22,
                a23,
                a30,
                a31,
                a32,
                a33,
                rr0,
                or0,
                lw0,
                lw1,
                lw2,
                lw3,
                lb0,
                lb1,
                lb2,
                lb3,
                skip_ptr.map(|sp| sp.add(t * 64)),
                skip_overwrite,
            );
            ln64_add_silu_2x_store(
                a40,
                a41,
                a42,
                a43,
                a50,
                a51,
                a52,
                a53,
                rr0.add(256),
                or0.add(256),
                lw0,
                lw1,
                lw2,
                lw3,
                lb0,
                lb1,
                lb2,
                lb3,
                skip_ptr.map(|sp| sp.add(t * 64 + 256)),
                skip_overwrite,
            );
            t += 6;
        }
        while t + 4 <= len {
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

            let ir0 = in_ptr.add(t * 64);
            let ir1 = ir0.add(64);
            let ir2 = ir0.add(128);
            let ir3 = ir0.add(192);
            for ic in 0..64usize {
                let wr = w_ptr.add(ic * 64);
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

            let rr0 = res_ptr.add(t * 64);
            let or0 = out_ptr.add(t * 64);
            ln64_add_silu_4x_store(
                a00,
                a01,
                a02,
                a03,
                a10,
                a11,
                a12,
                a13,
                a20,
                a21,
                a22,
                a23,
                a30,
                a31,
                a32,
                a33,
                rr0,
                or0,
                lw0,
                lw1,
                lw2,
                lw3,
                lb0,
                lb1,
                lb2,
                lb3,
                skip_ptr.map(|sp| sp.add(t * 64)),
                skip_overwrite,
            );
            t += 4;
        }
        if t < len {
            while t < len {
                let mut a0 = vb0;
                let mut a1 = vb1;
                let mut a2 = vb2;
                let mut a3 = vb3;
                let ir = in_ptr.add(t * 64);
                for ic in 0..64usize {
                    let x = _mm512_set1_ps(*ir.add(ic));
                    let wr = w_ptr.add(ic * 64);
                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(wr), x, a0);
                    a1 = _mm512_fmadd_ps(_mm512_loadu_ps(wr.add(16)), x, a1);
                    a2 = _mm512_fmadd_ps(_mm512_loadu_ps(wr.add(32)), x, a2);
                    a3 = _mm512_fmadd_ps(_mm512_loadu_ps(wr.add(48)), x, a3);
                }
                let rr = res_ptr.add(t * 64);
                let or = out_ptr.add(t * 64);
                let (y0, y1, y2, y3) =
                    ln64_add_silu_regs(a0, a1, a2, a3, rr, lw0, lw1, lw2, lw3, lb0, lb1, lb2, lb3);
                _mm512_storeu_ps(or, y0);
                _mm512_storeu_ps(or.add(16), y1);
                _mm512_storeu_ps(or.add(32), y2);
                _mm512_storeu_ps(or.add(48), y3);
                if let Some(sp) = skip_ptr {
                    let sr = sp.add(t * 64);
                    if skip_overwrite {
                        _mm512_storeu_ps(sr, y0);
                        _mm512_storeu_ps(sr.add(16), y1);
                        _mm512_storeu_ps(sr.add(32), y2);
                        _mm512_storeu_ps(sr.add(48), y3);
                    } else {
                        _mm512_storeu_ps(sr, _mm512_add_ps(_mm512_loadu_ps(sr), y0));
                        _mm512_storeu_ps(
                            sr.add(16),
                            _mm512_add_ps(_mm512_loadu_ps(sr.add(16)), y1),
                        );
                        _mm512_storeu_ps(
                            sr.add(32),
                            _mm512_add_ps(_mm512_loadu_ps(sr.add(32)), y2),
                        );
                        _mm512_storeu_ps(
                            sr.add(48),
                            _mm512_add_ps(_mm512_loadu_ps(sr.add(48)), y3),
                        );
                    }
                }
                t += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    unsafe fn pw_silu_64(
        len: usize,
        pw_w: &[f32],
        pw_b: &[f32],
        in_lc: &[f32],
        out_lc: &mut [f32],
    ) {
        let in_ptr = in_lc.as_ptr();
        let out_ptr = out_lc.as_mut_ptr();
        let w_ptr = pw_w.as_ptr();
        let vb0 = _mm512_loadu_ps(pw_b.as_ptr());
        let vb1 = _mm512_loadu_ps(pw_b.as_ptr().add(16));
        let vb2 = _mm512_loadu_ps(pw_b.as_ptr().add(32));
        let vb3 = _mm512_loadu_ps(pw_b.as_ptr().add(48));

        let mut t = 0;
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

            let ir0 = in_ptr.add(t * 64);
            let ir1 = ir0.add(64);
            let ir2 = ir0.add(128);
            let ir3 = ir0.add(192);
            let ir4 = ir0.add(256);
            let ir5 = ir0.add(320);
            for ic in 0..64usize {
                let wr = w_ptr.add(ic * 64);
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
            let or0 = out_ptr.add(t * 64);
            let (y00, y01, y02, y03) = silu_4x_512(a00, a01, a02, a03);
            let (y10, y11, y12, y13) = silu_4x_512(a10, a11, a12, a13);
            let (y20, y21, y22, y23) = silu_4x_512(a20, a21, a22, a23);
            let (y30, y31, y32, y33) = silu_4x_512(a30, a31, a32, a33);
            let (y40, y41, y42, y43) = silu_4x_512(a40, a41, a42, a43);
            let (y50, y51, y52, y53) = silu_4x_512(a50, a51, a52, a53);
            _mm512_storeu_ps(or0, y00);
            _mm512_storeu_ps(or0.add(16), y01);
            _mm512_storeu_ps(or0.add(32), y02);
            _mm512_storeu_ps(or0.add(48), y03);
            _mm512_storeu_ps(or0.add(64), y10);
            _mm512_storeu_ps(or0.add(80), y11);
            _mm512_storeu_ps(or0.add(96), y12);
            _mm512_storeu_ps(or0.add(112), y13);
            _mm512_storeu_ps(or0.add(128), y20);
            _mm512_storeu_ps(or0.add(144), y21);
            _mm512_storeu_ps(or0.add(160), y22);
            _mm512_storeu_ps(or0.add(176), y23);
            _mm512_storeu_ps(or0.add(192), y30);
            _mm512_storeu_ps(or0.add(208), y31);
            _mm512_storeu_ps(or0.add(224), y32);
            _mm512_storeu_ps(or0.add(240), y33);
            _mm512_storeu_ps(or0.add(256), y40);
            _mm512_storeu_ps(or0.add(272), y41);
            _mm512_storeu_ps(or0.add(288), y42);
            _mm512_storeu_ps(or0.add(304), y43);
            _mm512_storeu_ps(or0.add(320), y50);
            _mm512_storeu_ps(or0.add(336), y51);
            _mm512_storeu_ps(or0.add(352), y52);
            _mm512_storeu_ps(or0.add(368), y53);
            t += 6;
        }
        while t + 4 <= len {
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

            let ir0 = in_ptr.add(t * 64);
            let ir1 = ir0.add(64);
            let ir2 = ir0.add(128);
            let ir3 = ir0.add(192);
            for ic in 0..64usize {
                let wr = w_ptr.add(ic * 64);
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
            let or0 = out_ptr.add(t * 64);
            let (y00, y01, y02, y03) = silu_4x_512(a00, a01, a02, a03);
            let (y10, y11, y12, y13) = silu_4x_512(a10, a11, a12, a13);
            let (y20, y21, y22, y23) = silu_4x_512(a20, a21, a22, a23);
            let (y30, y31, y32, y33) = silu_4x_512(a30, a31, a32, a33);
            _mm512_storeu_ps(or0, y00);
            _mm512_storeu_ps(or0.add(16), y01);
            _mm512_storeu_ps(or0.add(32), y02);
            _mm512_storeu_ps(or0.add(48), y03);
            _mm512_storeu_ps(or0.add(64), y10);
            _mm512_storeu_ps(or0.add(80), y11);
            _mm512_storeu_ps(or0.add(96), y12);
            _mm512_storeu_ps(or0.add(112), y13);
            _mm512_storeu_ps(or0.add(128), y20);
            _mm512_storeu_ps(or0.add(144), y21);
            _mm512_storeu_ps(or0.add(160), y22);
            _mm512_storeu_ps(or0.add(176), y23);
            _mm512_storeu_ps(or0.add(192), y30);
            _mm512_storeu_ps(or0.add(208), y31);
            _mm512_storeu_ps(or0.add(224), y32);
            _mm512_storeu_ps(or0.add(240), y33);
            t += 4;
        }
        while t < len {
            let mut a0 = vb0;
            let mut a1 = vb1;
            let mut a2 = vb2;
            let mut a3 = vb3;
            let ir = in_ptr.add(t * 64);
            for ic in 0..64usize {
                let x = _mm512_set1_ps(*ir.add(ic));
                let wr = w_ptr.add(ic * 64);
                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(wr), x, a0);
                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(wr.add(16)), x, a1);
                a2 = _mm512_fmadd_ps(_mm512_loadu_ps(wr.add(32)), x, a2);
                a3 = _mm512_fmadd_ps(_mm512_loadu_ps(wr.add(48)), x, a3);
            }
            let or = out_ptr.add(t * 64);
            let (y0, y1, y2, y3) = silu_4x_512(a0, a1, a2, a3);
            _mm512_storeu_ps(or, y0);
            _mm512_storeu_ps(or.add(16), y1);
            _mm512_storeu_ps(or.add(32), y2);
            _mm512_storeu_ps(or.add(48), y3);
            t += 1;
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn fine_stem_ln_silu_film_32(
        len: usize,
        w_stem: &[f32],
        ln_w: &[f32],
        ln_b: &[f32],
        film_scale: &[f32; 32],
        film_shift: &[f32; 32],
        features_24xl: &[f32],
        out_lc: &mut [f32],
        active_ics: &[usize],
    ) {
        let fp = features_24xl.as_ptr();
        let out_ptr = out_lc.as_mut_ptr();
        let w_ptr = w_stem.as_ptr();
        let lw0 = _mm512_loadu_ps(ln_w.as_ptr());
        let lw1 = _mm512_loadu_ps(ln_w.as_ptr().add(16));
        let lb0 = _mm512_loadu_ps(ln_b.as_ptr());
        let lb1 = _mm512_loadu_ps(ln_b.as_ptr().add(16));
        let fs0 = _mm512_loadu_ps(film_scale.as_ptr());
        let fs1 = _mm512_loadu_ps(film_scale.as_ptr().add(16));
        let fh0 = _mm512_loadu_ps(film_shift.as_ptr());
        let fh1 = _mm512_loadu_ps(film_shift.as_ptr().add(16));

        let t_mid_start = 2usize.min(len);
        let t_mid_end = len
            .saturating_add(2)
            .saturating_sub(4)
            .min(len)
            .max(t_mid_start);

        let border = |t: usize| {
            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            for k in 0..5usize {
                let in_pos = (t + k) as isize - 2;
                if in_pos < 0 || (in_pos as usize) >= len {
                    continue;
                }
                let p_off = in_pos as usize;
                let wk = w_ptr.add(k * 24 * 32);
                for &ic in active_ics {
                    let x = _mm512_set1_ps(*fp.add(ic * len + p_off));
                    let wr = wk.add(ic * 32);
                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(wr), x, a0);
                    a1 = _mm512_fmadd_ps(_mm512_loadu_ps(wr.add(16)), x, a1);
                }
            }
            let (y0, y1) = ln32_silu_regs(a0, a1, lw0, lw1, lb0, lb1);
            let or = out_ptr.add(t * 32);
            _mm512_storeu_ps(or, _mm512_fmadd_ps(y0, fs0, fh0));
            _mm512_storeu_ps(or.add(16), _mm512_fmadd_ps(y1, fs1, fh1));
        };

        for t in 0..t_mid_start {
            border(t);
        }
        let mut t = t_mid_start;
        let abs_mask = _mm512_set1_epi32(0x7FFF_FFFFu32 as i32);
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

            let base0 = t - 2;
            for &ic in active_ics {
                let f_ic = fp.add(ic * len + base0);
                let z_win = _mm512_maskz_loadu_epi32(0x0FFF, f_ic as *const i32);
                if _mm512_test_epi32_mask(z_win, abs_mask) == 0 {
                    continue;
                }
                let ic32 = ic * 32;
                for k in 0..5usize {
                    let wr = w_ptr.add(k * 24 * 32 + ic32);
                    let w0 = _mm512_loadu_ps(wr);
                    let w1 = _mm512_loadu_ps(wr.add(16));
                    let bx0 = _mm512_broadcast_f32x4(_mm_loadu_ps(f_ic.add(k)));
                    let bx1 = _mm512_broadcast_f32x4(_mm_loadu_ps(f_ic.add(k + 4)));
                    let x0 = _mm512_permute_ps::<0x00>(bx0);
                    let x1 = _mm512_permute_ps::<0x55>(bx0);
                    let x2 = _mm512_permute_ps::<0xAA>(bx0);
                    let x3 = _mm512_permute_ps::<0xFF>(bx0);
                    let x4 = _mm512_permute_ps::<0x00>(bx1);
                    let x5 = _mm512_permute_ps::<0x55>(bx1);
                    let x6 = _mm512_permute_ps::<0xAA>(bx1);
                    let x7 = _mm512_permute_ps::<0xFF>(bx1);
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
            let or0 = out_ptr.add(t * 32);
            ln32_silu_film_4x_store(
                a00, a01, a10, a11, a20, a21, a30, a31, or0, lw0, lw1, lb0, lb1, fs0, fs1, fh0, fh1,
            );
            ln32_silu_film_4x_store(
                a40,
                a41,
                a50,
                a51,
                a60,
                a61,
                a70,
                a71,
                or0.add(128),
                lw0,
                lw1,
                lb0,
                lb1,
                fs0,
                fs1,
                fh0,
                fh1,
            );
            t += 8;
        }
        while t < len {
            border(t);
            t += 1;
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn dw_k5_ln_silu_32_tile(
        t0: usize,
        t1: usize,
        len: usize,
        dilation: usize,
        dw_w: &[f32],
        ln_w: &[f32],
        ln_b: &[f32],
        in_lc: &[f32],
        out_tile_lc: &mut [f32],
    ) {
        let padding = 2 * dilation;
        let in_ptr = in_lc.as_ptr();
        let out_ptr = out_tile_lc.as_mut_ptr();
        let w_ptr = dw_w.as_ptr();

        let t_mid_start = padding.min(len);
        let t_mid_end = len
            .saturating_add(padding)
            .saturating_sub(4 * dilation)
            .min(len)
            .max(t_mid_start);
        let mid_a = t_mid_start.max(t0).min(t1);
        let mid_b = t_mid_end.max(mid_a).min(t1);
        let lw0 = _mm512_loadu_ps(ln_w.as_ptr());
        let lw1 = _mm512_loadu_ps(ln_w.as_ptr().add(16));
        let lb0 = _mm512_loadu_ps(ln_b.as_ptr());
        let lb1 = _mm512_loadu_ps(ln_b.as_ptr().add(16));

        let dw_border = |t: usize| {
            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            for k in 0..5usize {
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
            let (y0, y1) = ln32_silu_regs(a0, a1, lw0, lw1, lb0, lb1);
            let or = out_ptr.add((t - t0) * 32);
            _mm512_storeu_ps(or, y0);
            _mm512_storeu_ps(or.add(16), y1);
        };

        let dw_border_4x = |t: usize| {
            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            let mut b0 = _mm512_setzero_ps();
            let mut b1 = _mm512_setzero_ps();
            let mut c0 = _mm512_setzero_ps();
            let mut c1 = _mm512_setzero_ps();
            let mut d0 = _mm512_setzero_ps();
            let mut d1 = _mm512_setzero_ps();
            for k in 0..5usize {
                let wr = w_ptr.add(k * 32);
                let wk0 = _mm512_loadu_ps(wr);
                let wk1 = _mm512_loadu_ps(wr.add(16));
                let p0_s = (t + k * dilation) as isize - padding as isize;
                if p0_s >= 0 && ((p0_s as usize) + 3) < len {
                    let base = in_ptr.add((p0_s as usize) * 32);
                    a0 = _mm512_fmadd_ps(wk0, _mm512_loadu_ps(base), a0);
                    a1 = _mm512_fmadd_ps(wk1, _mm512_loadu_ps(base.add(16)), a1);
                    b0 = _mm512_fmadd_ps(wk0, _mm512_loadu_ps(base.add(32)), b0);
                    b1 = _mm512_fmadd_ps(wk1, _mm512_loadu_ps(base.add(48)), b1);
                    c0 = _mm512_fmadd_ps(wk0, _mm512_loadu_ps(base.add(64)), c0);
                    c1 = _mm512_fmadd_ps(wk1, _mm512_loadu_ps(base.add(80)), c1);
                    d0 = _mm512_fmadd_ps(wk0, _mm512_loadu_ps(base.add(96)), d0);
                    d1 = _mm512_fmadd_ps(wk1, _mm512_loadu_ps(base.add(112)), d1);
                } else {
                    if p0_s >= 0 && (p0_s as usize) < len {
                        let ir = in_ptr.add((p0_s as usize) * 32);
                        a0 = _mm512_fmadd_ps(wk0, _mm512_loadu_ps(ir), a0);
                        a1 = _mm512_fmadd_ps(wk1, _mm512_loadu_ps(ir.add(16)), a1);
                    }
                    let p1_s = p0_s + 1;
                    if p1_s >= 0 && (p1_s as usize) < len {
                        let ir = in_ptr.add((p1_s as usize) * 32);
                        b0 = _mm512_fmadd_ps(wk0, _mm512_loadu_ps(ir), b0);
                        b1 = _mm512_fmadd_ps(wk1, _mm512_loadu_ps(ir.add(16)), b1);
                    }
                    let p2_s = p0_s + 2;
                    if p2_s >= 0 && (p2_s as usize) < len {
                        let ir = in_ptr.add((p2_s as usize) * 32);
                        c0 = _mm512_fmadd_ps(wk0, _mm512_loadu_ps(ir), c0);
                        c1 = _mm512_fmadd_ps(wk1, _mm512_loadu_ps(ir.add(16)), c1);
                    }
                    let p3_s = p0_s + 3;
                    if p3_s >= 0 && (p3_s as usize) < len {
                        let ir = in_ptr.add((p3_s as usize) * 32);
                        d0 = _mm512_fmadd_ps(wk0, _mm512_loadu_ps(ir), d0);
                        d1 = _mm512_fmadd_ps(wk1, _mm512_loadu_ps(ir.add(16)), d1);
                    }
                }
            }
            ln32_silu_4x_store(
                a0,
                a1,
                b0,
                b1,
                c0,
                c1,
                d0,
                d1,
                out_ptr.add((t - t0) * 32),
                lw0,
                lw1,
                lb0,
                lb1,
            );
        };

        let mut t = t0;
        while t + 4 <= mid_a {
            dw_border_4x(t);
            t += 4;
        }
        while t < mid_a {
            dw_border(t);
            t += 1;
        }

        if mid_a < mid_b {
            let d1 = dilation * 32;
            let d2 = 2 * d1;
            let d3 = 3 * d1;
            let d4 = 4 * d1;
            let pad_off = padding * 32;

            t = mid_a;
            while t + 4 <= mid_b {
                let p0 = in_ptr.add(t * 32 - pad_off);
                let p1 = p0.add(32);
                let p2 = p0.add(64);
                let p3 = p0.add(96);
                let w00 = _mm512_loadu_ps(w_ptr);
                let w01 = _mm512_loadu_ps(w_ptr.add(16));
                let mut a0 = _mm512_mul_ps(w00, _mm512_loadu_ps(p0));
                let mut a1 = _mm512_mul_ps(w01, _mm512_loadu_ps(p0.add(16)));
                let mut b0 = _mm512_mul_ps(w00, _mm512_loadu_ps(p1));
                let mut b1 = _mm512_mul_ps(w01, _mm512_loadu_ps(p1.add(16)));
                let mut c0 = _mm512_mul_ps(w00, _mm512_loadu_ps(p2));
                let mut c1 = _mm512_mul_ps(w01, _mm512_loadu_ps(p2.add(16)));
                let mut d0_acc = _mm512_mul_ps(w00, _mm512_loadu_ps(p3));
                let mut d1_acc = _mm512_mul_ps(w01, _mm512_loadu_ps(p3.add(16)));

                for (woff, doff) in [(32, d1), (64, d2), (96, d3), (128, d4)] {
                    let wr = w_ptr.add(woff);
                    let wk0 = _mm512_loadu_ps(wr);
                    let wk1 = _mm512_loadu_ps(wr.add(16));
                    a0 = _mm512_fmadd_ps(wk0, _mm512_loadu_ps(p0.add(doff)), a0);
                    a1 = _mm512_fmadd_ps(wk1, _mm512_loadu_ps(p0.add(doff + 16)), a1);
                    b0 = _mm512_fmadd_ps(wk0, _mm512_loadu_ps(p1.add(doff)), b0);
                    b1 = _mm512_fmadd_ps(wk1, _mm512_loadu_ps(p1.add(doff + 16)), b1);
                    c0 = _mm512_fmadd_ps(wk0, _mm512_loadu_ps(p2.add(doff)), c0);
                    c1 = _mm512_fmadd_ps(wk1, _mm512_loadu_ps(p2.add(doff + 16)), c1);
                    d0_acc = _mm512_fmadd_ps(wk0, _mm512_loadu_ps(p3.add(doff)), d0_acc);
                    d1_acc = _mm512_fmadd_ps(wk1, _mm512_loadu_ps(p3.add(doff + 16)), d1_acc);
                }

                ln32_silu_4x_store(
                    a0,
                    a1,
                    b0,
                    b1,
                    c0,
                    c1,
                    d0_acc,
                    d1_acc,
                    out_ptr.add((t - t0) * 32),
                    lw0,
                    lw1,
                    lb0,
                    lb1,
                );
                t += 4;
            }
            while t < mid_b {
                dw_border(t);
                t += 1;
            }
        }
        t = mid_b;
        while t + 4 <= t1 {
            dw_border_4x(t);
            t += 4;
        }
        while t < t1 {
            dw_border(t);
            t += 1;
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn pw_ln_add_silu_32(
        len: usize,
        pw_w: &[f32],
        pw_b: &[f32],
        ln_w: &[f32],
        ln_b: &[f32],
        in_lc: &[f32],
        res_lc: &[f32],
        out_lc: &mut [f32],
    ) {
        let in_ptr = in_lc.as_ptr();
        let res_ptr = res_lc.as_ptr();
        let out_ptr = out_lc.as_mut_ptr();
        let w_ptr = pw_w.as_ptr();

        let mut t = 0;
        while t + 8 <= len {
            let vb0 = _mm512_loadu_ps(pw_b.as_ptr());
            let vb1 = _mm512_loadu_ps(pw_b.as_ptr().add(16));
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

            let ir = in_ptr.add(t * 32);
            for ic in 0..32usize {
                let wr = w_ptr.add(ic * 32);
                let w0 = _mm512_loadu_ps(wr);
                let w1 = _mm512_loadu_ps(wr.add(16));
                let x0 = _mm512_set1_ps(*ir.add(ic));
                let x1 = _mm512_set1_ps(*ir.add(32 + ic));
                let x2 = _mm512_set1_ps(*ir.add(64 + ic));
                let x3 = _mm512_set1_ps(*ir.add(96 + ic));
                let x4 = _mm512_set1_ps(*ir.add(128 + ic));
                let x5 = _mm512_set1_ps(*ir.add(160 + ic));
                let x6 = _mm512_set1_ps(*ir.add(192 + ic));
                let x7 = _mm512_set1_ps(*ir.add(224 + ic));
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
            let lw0 = _mm512_loadu_ps(ln_w.as_ptr());
            let lw1 = _mm512_loadu_ps(ln_w.as_ptr().add(16));
            let lb0 = _mm512_loadu_ps(ln_b.as_ptr());
            let lb1 = _mm512_loadu_ps(ln_b.as_ptr().add(16));
            let rr0 = res_ptr.add(t * 32);
            let or0 = out_ptr.add(t * 32);
            ln32_add_silu_4x_store(
                a00, a01, a10, a11, a20, a21, a30, a31, rr0, or0, lw0, lw1, lb0, lb1,
            );
            ln32_add_silu_4x_store(
                a40,
                a41,
                a50,
                a51,
                a60,
                a61,
                a70,
                a71,
                rr0.add(128),
                or0.add(128),
                lw0,
                lw1,
                lb0,
                lb1,
            );
            t += 8;
        }
        while t + 4 <= len {
            let vb0 = _mm512_loadu_ps(pw_b.as_ptr());
            let vb1 = _mm512_loadu_ps(pw_b.as_ptr().add(16));
            let mut a00 = vb0;
            let mut a01 = vb1;
            let mut a10 = vb0;
            let mut a11 = vb1;
            let mut a20 = vb0;
            let mut a21 = vb1;
            let mut a30 = vb0;
            let mut a31 = vb1;
            let ir = in_ptr.add(t * 32);
            for ic in 0..32usize {
                let wr = w_ptr.add(ic * 32);
                let w0 = _mm512_loadu_ps(wr);
                let w1 = _mm512_loadu_ps(wr.add(16));
                let x0 = _mm512_set1_ps(*ir.add(ic));
                let x1 = _mm512_set1_ps(*ir.add(32 + ic));
                let x2 = _mm512_set1_ps(*ir.add(64 + ic));
                let x3 = _mm512_set1_ps(*ir.add(96 + ic));
                a00 = _mm512_fmadd_ps(w0, x0, a00);
                a01 = _mm512_fmadd_ps(w1, x0, a01);
                a10 = _mm512_fmadd_ps(w0, x1, a10);
                a11 = _mm512_fmadd_ps(w1, x1, a11);
                a20 = _mm512_fmadd_ps(w0, x2, a20);
                a21 = _mm512_fmadd_ps(w1, x2, a21);
                a30 = _mm512_fmadd_ps(w0, x3, a30);
                a31 = _mm512_fmadd_ps(w1, x3, a31);
            }
            let lw0 = _mm512_loadu_ps(ln_w.as_ptr());
            let lw1 = _mm512_loadu_ps(ln_w.as_ptr().add(16));
            let lb0 = _mm512_loadu_ps(ln_b.as_ptr());
            let lb1 = _mm512_loadu_ps(ln_b.as_ptr().add(16));
            ln32_add_silu_4x_store(
                a00,
                a01,
                a10,
                a11,
                a20,
                a21,
                a30,
                a31,
                res_ptr.add(t * 32),
                out_ptr.add(t * 32),
                lw0,
                lw1,
                lb0,
                lb1,
            );
            t += 4;
        }
        if t < len {
            let vb0 = _mm512_loadu_ps(pw_b.as_ptr());
            let vb1 = _mm512_loadu_ps(pw_b.as_ptr().add(16));
            let lw0 = _mm512_loadu_ps(ln_w.as_ptr());
            let lw1 = _mm512_loadu_ps(ln_w.as_ptr().add(16));
            let lb0 = _mm512_loadu_ps(ln_b.as_ptr());
            let lb1 = _mm512_loadu_ps(ln_b.as_ptr().add(16));
            while t < len {
                let mut a0 = vb0;
                let mut a1 = vb1;
                let ir = in_ptr.add(t * 32);
                for ic in 0..32usize {
                    let x = _mm512_set1_ps(*ir.add(ic));
                    let wr = w_ptr.add(ic * 32);
                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(wr), x, a0);
                    a1 = _mm512_fmadd_ps(_mm512_loadu_ps(wr.add(16)), x, a1);
                }
                let (y0, y1) = ln32_add_silu_regs(a0, a1, res_ptr.add(t * 32), lw0, lw1, lb0, lb1);
                let or = out_ptr.add(t * 32);
                _mm512_storeu_ps(or, y0);
                _mm512_storeu_ps(or.add(16), y1);
                t += 1;
            }
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn dw_k5_ln_silu_64_tile(
        t0: usize,
        t1: usize,
        len: usize,
        dilation: usize,
        dw_w: &[f32],
        ln_w: &[f32],
        ln_b: &[f32],
        in_lc: &[f32],
        out_tile_lc: &mut [f32],
    ) {
        let padding = 2 * dilation;
        let in_ptr = in_lc.as_ptr();
        let out_ptr = out_tile_lc.as_mut_ptr();
        let w_ptr = dw_w.as_ptr();
        let lw0 = _mm512_loadu_ps(ln_w.as_ptr());
        let lw1 = _mm512_loadu_ps(ln_w.as_ptr().add(16));
        let lw2 = _mm512_loadu_ps(ln_w.as_ptr().add(32));
        let lw3 = _mm512_loadu_ps(ln_w.as_ptr().add(48));
        let lb0 = _mm512_loadu_ps(ln_b.as_ptr());
        let lb1 = _mm512_loadu_ps(ln_b.as_ptr().add(16));
        let lb2 = _mm512_loadu_ps(ln_b.as_ptr().add(32));
        let lb3 = _mm512_loadu_ps(ln_b.as_ptr().add(48));

        let t_mid_start = padding.min(len);
        let t_mid_end = len
            .saturating_add(padding)
            .saturating_sub(4 * dilation)
            .min(len)
            .max(t_mid_start);
        let mid_a = t_mid_start.max(t0).min(t1);
        let mid_b = t_mid_end.max(mid_a).min(t1);

        let dw_border = |t: usize| {
            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            let mut a2 = _mm512_setzero_ps();
            let mut a3 = _mm512_setzero_ps();
            for k in 0..5usize {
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
            let (y0, y1, y2, y3) =
                ln64_silu_regs(a0, a1, a2, a3, lw0, lw1, lw2, lw3, lb0, lb1, lb2, lb3);
            let or = out_ptr.add((t - t0) * 64);
            _mm512_storeu_ps(or, y0);
            _mm512_storeu_ps(or.add(16), y1);
            _mm512_storeu_ps(or.add(32), y2);
            _mm512_storeu_ps(or.add(48), y3);
        };

        let dw_border_4x = |t: usize| {
            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            let mut a2 = _mm512_setzero_ps();
            let mut a3 = _mm512_setzero_ps();
            let mut b0 = _mm512_setzero_ps();
            let mut b1 = _mm512_setzero_ps();
            let mut b2 = _mm512_setzero_ps();
            let mut b3 = _mm512_setzero_ps();
            let mut c0 = _mm512_setzero_ps();
            let mut c1 = _mm512_setzero_ps();
            let mut c2 = _mm512_setzero_ps();
            let mut c3 = _mm512_setzero_ps();
            let mut d0 = _mm512_setzero_ps();
            let mut d1 = _mm512_setzero_ps();
            let mut d2 = _mm512_setzero_ps();
            let mut d3 = _mm512_setzero_ps();
            for k in 0..5usize {
                let wk = w_ptr.add(k * 64);
                let wk0 = _mm512_loadu_ps(wk);
                let wk1 = _mm512_loadu_ps(wk.add(16));
                let wk2 = _mm512_loadu_ps(wk.add(32));
                let wk3 = _mm512_loadu_ps(wk.add(48));
                let p0_s = (t + k * dilation) as isize - padding as isize;
                if p0_s >= 0 && ((p0_s as usize) + 3) < len {
                    let base = in_ptr.add((p0_s as usize) * 64);
                    a0 = _mm512_fmadd_ps(wk0, _mm512_loadu_ps(base), a0);
                    a1 = _mm512_fmadd_ps(wk1, _mm512_loadu_ps(base.add(16)), a1);
                    a2 = _mm512_fmadd_ps(wk2, _mm512_loadu_ps(base.add(32)), a2);
                    a3 = _mm512_fmadd_ps(wk3, _mm512_loadu_ps(base.add(48)), a3);
                    b0 = _mm512_fmadd_ps(wk0, _mm512_loadu_ps(base.add(64)), b0);
                    b1 = _mm512_fmadd_ps(wk1, _mm512_loadu_ps(base.add(80)), b1);
                    b2 = _mm512_fmadd_ps(wk2, _mm512_loadu_ps(base.add(96)), b2);
                    b3 = _mm512_fmadd_ps(wk3, _mm512_loadu_ps(base.add(112)), b3);
                    c0 = _mm512_fmadd_ps(wk0, _mm512_loadu_ps(base.add(128)), c0);
                    c1 = _mm512_fmadd_ps(wk1, _mm512_loadu_ps(base.add(144)), c1);
                    c2 = _mm512_fmadd_ps(wk2, _mm512_loadu_ps(base.add(160)), c2);
                    c3 = _mm512_fmadd_ps(wk3, _mm512_loadu_ps(base.add(176)), c3);
                    d0 = _mm512_fmadd_ps(wk0, _mm512_loadu_ps(base.add(192)), d0);
                    d1 = _mm512_fmadd_ps(wk1, _mm512_loadu_ps(base.add(208)), d1);
                    d2 = _mm512_fmadd_ps(wk2, _mm512_loadu_ps(base.add(224)), d2);
                    d3 = _mm512_fmadd_ps(wk3, _mm512_loadu_ps(base.add(240)), d3);
                } else {
                    if p0_s >= 0 && (p0_s as usize) < len {
                        let ir = in_ptr.add((p0_s as usize) * 64);
                        a0 = _mm512_fmadd_ps(wk0, _mm512_loadu_ps(ir), a0);
                        a1 = _mm512_fmadd_ps(wk1, _mm512_loadu_ps(ir.add(16)), a1);
                        a2 = _mm512_fmadd_ps(wk2, _mm512_loadu_ps(ir.add(32)), a2);
                        a3 = _mm512_fmadd_ps(wk3, _mm512_loadu_ps(ir.add(48)), a3);
                    }
                    let p1_s = p0_s + 1;
                    if p1_s >= 0 && (p1_s as usize) < len {
                        let ir = in_ptr.add((p1_s as usize) * 64);
                        b0 = _mm512_fmadd_ps(wk0, _mm512_loadu_ps(ir), b0);
                        b1 = _mm512_fmadd_ps(wk1, _mm512_loadu_ps(ir.add(16)), b1);
                        b2 = _mm512_fmadd_ps(wk2, _mm512_loadu_ps(ir.add(32)), b2);
                        b3 = _mm512_fmadd_ps(wk3, _mm512_loadu_ps(ir.add(48)), b3);
                    }
                    let p2_s = p0_s + 2;
                    if p2_s >= 0 && (p2_s as usize) < len {
                        let ir = in_ptr.add((p2_s as usize) * 64);
                        c0 = _mm512_fmadd_ps(wk0, _mm512_loadu_ps(ir), c0);
                        c1 = _mm512_fmadd_ps(wk1, _mm512_loadu_ps(ir.add(16)), c1);
                        c2 = _mm512_fmadd_ps(wk2, _mm512_loadu_ps(ir.add(32)), c2);
                        c3 = _mm512_fmadd_ps(wk3, _mm512_loadu_ps(ir.add(48)), c3);
                    }
                    let p3_s = p0_s + 3;
                    if p3_s >= 0 && (p3_s as usize) < len {
                        let ir = in_ptr.add((p3_s as usize) * 64);
                        d0 = _mm512_fmadd_ps(wk0, _mm512_loadu_ps(ir), d0);
                        d1 = _mm512_fmadd_ps(wk1, _mm512_loadu_ps(ir.add(16)), d1);
                        d2 = _mm512_fmadd_ps(wk2, _mm512_loadu_ps(ir.add(32)), d2);
                        d3 = _mm512_fmadd_ps(wk3, _mm512_loadu_ps(ir.add(48)), d3);
                    }
                }
            }
            ln64_silu_4x_store(
                a0,
                a1,
                a2,
                a3,
                b0,
                b1,
                b2,
                b3,
                c0,
                c1,
                c2,
                c3,
                d0,
                d1,
                d2,
                d3,
                out_ptr.add((t - t0) * 64),
                lw0,
                lw1,
                lw2,
                lw3,
                lb0,
                lb1,
                lb2,
                lb3,
            );
        };

        let mut t = t0;
        while t + 4 <= mid_a {
            dw_border_4x(t);
            t += 4;
        }
        while t < mid_a {
            dw_border(t);
            t += 1;
        }
        if mid_a < mid_b {
            let d1 = dilation * 64;
            let d2 = 2 * d1;
            let d3 = 3 * d1;
            let d4 = 4 * d1;
            let pad_off = padding * 64;
            t = mid_a;
            while t + 6 <= mid_b {
                let p0 = in_ptr.add(t * 64 - pad_off);
                let p1 = p0.add(64);
                let p2 = p0.add(128);
                let p3 = p0.add(192);
                let p4 = p0.add(256);
                let p5 = p0.add(320);

                let wk0 = _mm512_loadu_ps(w_ptr);
                let wk1 = _mm512_loadu_ps(w_ptr.add(16));
                let wk2 = _mm512_loadu_ps(w_ptr.add(32));
                let wk3 = _mm512_loadu_ps(w_ptr.add(48));
                let mut a0 = _mm512_mul_ps(wk0, _mm512_loadu_ps(p0));
                let mut a1 = _mm512_mul_ps(wk1, _mm512_loadu_ps(p0.add(16)));
                let mut a2 = _mm512_mul_ps(wk2, _mm512_loadu_ps(p0.add(32)));
                let mut a3 = _mm512_mul_ps(wk3, _mm512_loadu_ps(p0.add(48)));
                let mut b0 = _mm512_mul_ps(wk0, _mm512_loadu_ps(p1));
                let mut b1 = _mm512_mul_ps(wk1, _mm512_loadu_ps(p1.add(16)));
                let mut b2 = _mm512_mul_ps(wk2, _mm512_loadu_ps(p1.add(32)));
                let mut b3 = _mm512_mul_ps(wk3, _mm512_loadu_ps(p1.add(48)));
                let mut c0 = _mm512_mul_ps(wk0, _mm512_loadu_ps(p2));
                let mut c1 = _mm512_mul_ps(wk1, _mm512_loadu_ps(p2.add(16)));
                let mut c2 = _mm512_mul_ps(wk2, _mm512_loadu_ps(p2.add(32)));
                let mut c3 = _mm512_mul_ps(wk3, _mm512_loadu_ps(p2.add(48)));
                let mut d0 = _mm512_mul_ps(wk0, _mm512_loadu_ps(p3));
                let mut d1_acc = _mm512_mul_ps(wk1, _mm512_loadu_ps(p3.add(16)));
                let mut d2_acc = _mm512_mul_ps(wk2, _mm512_loadu_ps(p3.add(32)));
                let mut d3_acc = _mm512_mul_ps(wk3, _mm512_loadu_ps(p3.add(48)));
                let mut e0 = _mm512_mul_ps(wk0, _mm512_loadu_ps(p4));
                let mut e1 = _mm512_mul_ps(wk1, _mm512_loadu_ps(p4.add(16)));
                let mut e2 = _mm512_mul_ps(wk2, _mm512_loadu_ps(p4.add(32)));
                let mut e3 = _mm512_mul_ps(wk3, _mm512_loadu_ps(p4.add(48)));
                let mut f0 = _mm512_mul_ps(wk0, _mm512_loadu_ps(p5));
                let mut f1 = _mm512_mul_ps(wk1, _mm512_loadu_ps(p5.add(16)));
                let mut f2 = _mm512_mul_ps(wk2, _mm512_loadu_ps(p5.add(32)));
                let mut f3 = _mm512_mul_ps(wk3, _mm512_loadu_ps(p5.add(48)));

                for (woff, doff) in [(64, d1), (128, d2), (192, d3), (256, d4)] {
                    let wk = w_ptr.add(woff);
                    let wk0 = _mm512_loadu_ps(wk);
                    let wk1 = _mm512_loadu_ps(wk.add(16));
                    let wk2 = _mm512_loadu_ps(wk.add(32));
                    let wk3 = _mm512_loadu_ps(wk.add(48));
                    let q0 = p0.add(doff);
                    let q1 = p1.add(doff);
                    let q2 = p2.add(doff);
                    let q3 = p3.add(doff);
                    let q4 = p4.add(doff);
                    let q5 = p5.add(doff);
                    a0 = _mm512_fmadd_ps(wk0, _mm512_loadu_ps(q0), a0);
                    a1 = _mm512_fmadd_ps(wk1, _mm512_loadu_ps(q0.add(16)), a1);
                    a2 = _mm512_fmadd_ps(wk2, _mm512_loadu_ps(q0.add(32)), a2);
                    a3 = _mm512_fmadd_ps(wk3, _mm512_loadu_ps(q0.add(48)), a3);
                    b0 = _mm512_fmadd_ps(wk0, _mm512_loadu_ps(q1), b0);
                    b1 = _mm512_fmadd_ps(wk1, _mm512_loadu_ps(q1.add(16)), b1);
                    b2 = _mm512_fmadd_ps(wk2, _mm512_loadu_ps(q1.add(32)), b2);
                    b3 = _mm512_fmadd_ps(wk3, _mm512_loadu_ps(q1.add(48)), b3);
                    c0 = _mm512_fmadd_ps(wk0, _mm512_loadu_ps(q2), c0);
                    c1 = _mm512_fmadd_ps(wk1, _mm512_loadu_ps(q2.add(16)), c1);
                    c2 = _mm512_fmadd_ps(wk2, _mm512_loadu_ps(q2.add(32)), c2);
                    c3 = _mm512_fmadd_ps(wk3, _mm512_loadu_ps(q2.add(48)), c3);
                    d0 = _mm512_fmadd_ps(wk0, _mm512_loadu_ps(q3), d0);
                    d1_acc = _mm512_fmadd_ps(wk1, _mm512_loadu_ps(q3.add(16)), d1_acc);
                    d2_acc = _mm512_fmadd_ps(wk2, _mm512_loadu_ps(q3.add(32)), d2_acc);
                    d3_acc = _mm512_fmadd_ps(wk3, _mm512_loadu_ps(q3.add(48)), d3_acc);
                    e0 = _mm512_fmadd_ps(wk0, _mm512_loadu_ps(q4), e0);
                    e1 = _mm512_fmadd_ps(wk1, _mm512_loadu_ps(q4.add(16)), e1);
                    e2 = _mm512_fmadd_ps(wk2, _mm512_loadu_ps(q4.add(32)), e2);
                    e3 = _mm512_fmadd_ps(wk3, _mm512_loadu_ps(q4.add(48)), e3);
                    f0 = _mm512_fmadd_ps(wk0, _mm512_loadu_ps(q5), f0);
                    f1 = _mm512_fmadd_ps(wk1, _mm512_loadu_ps(q5.add(16)), f1);
                    f2 = _mm512_fmadd_ps(wk2, _mm512_loadu_ps(q5.add(32)), f2);
                    f3 = _mm512_fmadd_ps(wk3, _mm512_loadu_ps(q5.add(48)), f3);
                }

                let or0 = out_ptr.add((t - t0) * 64);
                ln64_silu_4x_store(
                    a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3, d0, d1_acc, d2_acc, d3_acc,
                    or0, lw0, lw1, lw2, lw3, lb0, lb1, lb2, lb3,
                );
                ln64_silu_2x_store(
                    e0,
                    e1,
                    e2,
                    e3,
                    f0,
                    f1,
                    f2,
                    f3,
                    or0.add(256),
                    lw0,
                    lw1,
                    lw2,
                    lw3,
                    lb0,
                    lb1,
                    lb2,
                    lb3,
                );
                t += 6;
            }
            while t + 4 <= mid_b {
                let p0 = in_ptr.add(t * 64 - pad_off);
                let p1 = p0.add(64);
                let p2 = p0.add(128);
                let p3 = p0.add(192);

                let wk0 = _mm512_loadu_ps(w_ptr);
                let wk1 = _mm512_loadu_ps(w_ptr.add(16));
                let wk2 = _mm512_loadu_ps(w_ptr.add(32));
                let wk3 = _mm512_loadu_ps(w_ptr.add(48));
                let mut a0 = _mm512_mul_ps(wk0, _mm512_loadu_ps(p0));
                let mut a1 = _mm512_mul_ps(wk1, _mm512_loadu_ps(p0.add(16)));
                let mut a2 = _mm512_mul_ps(wk2, _mm512_loadu_ps(p0.add(32)));
                let mut a3 = _mm512_mul_ps(wk3, _mm512_loadu_ps(p0.add(48)));
                let mut b0 = _mm512_mul_ps(wk0, _mm512_loadu_ps(p1));
                let mut b1 = _mm512_mul_ps(wk1, _mm512_loadu_ps(p1.add(16)));
                let mut b2 = _mm512_mul_ps(wk2, _mm512_loadu_ps(p1.add(32)));
                let mut b3 = _mm512_mul_ps(wk3, _mm512_loadu_ps(p1.add(48)));
                let mut c0 = _mm512_mul_ps(wk0, _mm512_loadu_ps(p2));
                let mut c1 = _mm512_mul_ps(wk1, _mm512_loadu_ps(p2.add(16)));
                let mut c2 = _mm512_mul_ps(wk2, _mm512_loadu_ps(p2.add(32)));
                let mut c3 = _mm512_mul_ps(wk3, _mm512_loadu_ps(p2.add(48)));
                let mut d0 = _mm512_mul_ps(wk0, _mm512_loadu_ps(p3));
                let mut d1_acc = _mm512_mul_ps(wk1, _mm512_loadu_ps(p3.add(16)));
                let mut d2_acc = _mm512_mul_ps(wk2, _mm512_loadu_ps(p3.add(32)));
                let mut d3_acc = _mm512_mul_ps(wk3, _mm512_loadu_ps(p3.add(48)));

                for (woff, doff) in [(64, d1), (128, d2), (192, d3), (256, d4)] {
                    let wk = w_ptr.add(woff);
                    let wk0 = _mm512_loadu_ps(wk);
                    let wk1 = _mm512_loadu_ps(wk.add(16));
                    let wk2 = _mm512_loadu_ps(wk.add(32));
                    let wk3 = _mm512_loadu_ps(wk.add(48));
                    let q0 = p0.add(doff);
                    let q1 = p1.add(doff);
                    let q2 = p2.add(doff);
                    let q3 = p3.add(doff);
                    a0 = _mm512_fmadd_ps(wk0, _mm512_loadu_ps(q0), a0);
                    a1 = _mm512_fmadd_ps(wk1, _mm512_loadu_ps(q0.add(16)), a1);
                    a2 = _mm512_fmadd_ps(wk2, _mm512_loadu_ps(q0.add(32)), a2);
                    a3 = _mm512_fmadd_ps(wk3, _mm512_loadu_ps(q0.add(48)), a3);
                    b0 = _mm512_fmadd_ps(wk0, _mm512_loadu_ps(q1), b0);
                    b1 = _mm512_fmadd_ps(wk1, _mm512_loadu_ps(q1.add(16)), b1);
                    b2 = _mm512_fmadd_ps(wk2, _mm512_loadu_ps(q1.add(32)), b2);
                    b3 = _mm512_fmadd_ps(wk3, _mm512_loadu_ps(q1.add(48)), b3);
                    c0 = _mm512_fmadd_ps(wk0, _mm512_loadu_ps(q2), c0);
                    c1 = _mm512_fmadd_ps(wk1, _mm512_loadu_ps(q2.add(16)), c1);
                    c2 = _mm512_fmadd_ps(wk2, _mm512_loadu_ps(q2.add(32)), c2);
                    c3 = _mm512_fmadd_ps(wk3, _mm512_loadu_ps(q2.add(48)), c3);
                    d0 = _mm512_fmadd_ps(wk0, _mm512_loadu_ps(q3), d0);
                    d1_acc = _mm512_fmadd_ps(wk1, _mm512_loadu_ps(q3.add(16)), d1_acc);
                    d2_acc = _mm512_fmadd_ps(wk2, _mm512_loadu_ps(q3.add(32)), d2_acc);
                    d3_acc = _mm512_fmadd_ps(wk3, _mm512_loadu_ps(q3.add(48)), d3_acc);
                }

                ln64_silu_4x_store(
                    a0,
                    a1,
                    a2,
                    a3,
                    b0,
                    b1,
                    b2,
                    b3,
                    c0,
                    c1,
                    c2,
                    c3,
                    d0,
                    d1_acc,
                    d2_acc,
                    d3_acc,
                    out_ptr.add((t - t0) * 64),
                    lw0,
                    lw1,
                    lw2,
                    lw3,
                    lb0,
                    lb1,
                    lb2,
                    lb3,
                );
                t += 4;
            }
            while t < mid_b {
                dw_border(t);
                t += 1;
            }
        }
        t = mid_b;
        while t + 4 <= t1 {
            dw_border_4x(t);
            t += 4;
        }
        while t < t1 {
            dw_border(t);
            t += 1;
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    unsafe fn block_64_fused(
        block: &PackedDWResBlockLN,
        x_slice: &[f32],
        len: usize,
        _dw_buf: &mut [f32],
        out_slice: &mut [f32],
        mut skip_opt: Option<(&mut [f32], bool)>,
    ) {
        #[repr(align(64))]
        struct Tile64(std::mem::MaybeUninit<[f32; 48 * 64]>);
        let mut dw_tile = Tile64(std::mem::MaybeUninit::uninit());
        const TILE_T: usize = 48;
        let mut t0 = 0usize;
        while t0 < len {
            let t1 = (t0 + TILE_T).min(len);
            let len_t = t1 - t0;
            let row0 = t0 * 64;
            let row1 = t1 * 64;
            // SAFETY: dw_k5_ln_silu_64_tile writes every element of tile[..len_t * 64] before pw reads it.
            let tile_slice =
                std::slice::from_raw_parts_mut(dw_tile.0.as_mut_ptr() as *mut f32, len_t * 64);
            dw_k5_ln_silu_64_tile(
                t0,
                t1,
                len,
                block.dilation,
                &block.dw_weight,
                &block.ln1_weight,
                &block.ln1_bias,
                x_slice,
                tile_slice,
            );
            let skip_tile = skip_opt.as_mut().map(|(s, ow)| (&mut s[row0..row1], *ow));
            pw_ln_add_silu_64(
                len_t,
                &block.pw_weight,
                &block.pw_bias,
                &block.ln2_weight,
                &block.ln2_bias,
                tile_slice,
                &x_slice[row0..row1],
                &mut out_slice[row0..row1],
                skip_tile,
            );
            t0 = t1;
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    unsafe fn block_32_fused(
        block: &PackedDWResBlockLN,
        x_slice: &[f32],
        len: usize,
        dw_buf: &mut [f32],
        out_slice: &mut [f32],
    ) {
        if len <= 513 {
            dw_k5_ln_silu_32_tile(
                0,
                len,
                len,
                block.dilation,
                &block.dw_weight,
                &block.ln1_weight,
                &block.ln1_bias,
                x_slice,
                dw_buf,
            );
            pw_ln_add_silu_32(
                len,
                &block.pw_weight,
                &block.pw_bias,
                &block.ln2_weight,
                &block.ln2_bias,
                dw_buf,
                x_slice,
                out_slice,
            );
            return;
        }
        #[repr(align(64))]
        struct Tile32(std::mem::MaybeUninit<[f32; 256 * 32]>);
        let mut dw_tile = Tile32(std::mem::MaybeUninit::uninit());
        const TILE_T: usize = 256;
        let mut t0 = 0usize;
        while t0 < len {
            let t1 = (t0 + TILE_T).min(len);
            let len_t = t1 - t0;
            let row0 = t0 * 32;
            let row1 = t1 * 32;
            // SAFETY: dw_k5_ln_silu_32_tile writes every element of tile[..len_t * 32] before pw reads it.
            let tile_slice =
                std::slice::from_raw_parts_mut(dw_tile.0.as_mut_ptr() as *mut f32, len_t * 32);
            dw_k5_ln_silu_32_tile(
                t0,
                t1,
                len,
                block.dilation,
                &block.dw_weight,
                &block.ln1_weight,
                &block.ln1_bias,
                x_slice,
                tile_slice,
            );
            pw_ln_add_silu_32(
                len_t,
                &block.pw_weight,
                &block.pw_bias,
                &block.ln2_weight,
                &block.ln2_bias,
                tile_slice,
                &x_slice[row0..row1],
                &mut out_slice[row0..row1],
            );
            t0 = t1;
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn coarse_forward_avx512(
        net: &BoundaryNet,
        features_24xl: &[f32],
        len: usize,
        in_lc: &mut [f32],
        x_slice: &mut [f32],
        y_slice: &mut [f32],
        skip_slice: &mut [f32],
        fused_lc: &mut [f32],
    ) {
        let (active_ics, n_act) = active_channels_24(features_24xl, len);

        coarse_stem_ln_silu_64(
            len,
            &net.coarse_stem_weight,
            &net.coarse_stem_ln_weight,
            &net.coarse_stem_ln_bias,
            features_24xl,
            x_slice,
            &active_ics[..n_act],
        );

        let dw_buf = &mut in_lc[..BOUNDARY_COARSE_CHANNELS * len];
        let mut x_is_primary = true;
        for (idx, block) in net.coarse_blocks.iter().enumerate() {
            let skip_opt = if idx == 1 {
                Some((&mut *skip_slice, true))
            } else if idx == 3 || idx == 5 || idx == 7 {
                Some((&mut *skip_slice, false))
            } else {
                None
            };
            if x_is_primary {
                block_64_fused(block, x_slice, len, dw_buf, y_slice, skip_opt);
            } else {
                block_64_fused(block, y_slice, len, dw_buf, x_slice, skip_opt);
            }
            x_is_primary = !x_is_primary;
        }

        pw_silu_64(
            len,
            &net.coarse_fuse_weight,
            &net.coarse_fuse_bias,
            skip_slice,
            fused_lc,
        );
    }

    #[target_feature(enable = "avx512f,fma")]
    unsafe fn coarse_stem_ln_silu_48(
        len: usize,
        w_stem: &[f32],
        ln_w: &[f32],
        ln_b: &[f32],
        in_lc: &[f32],
        out_lc: &mut [f32],
        active_ics: &[usize],
    ) {
        let in_ptr = in_lc.as_ptr();
        let out_ptr = out_lc.as_mut_ptr();
        let w_ptr = w_stem.as_ptr();
        let lw0 = _mm512_loadu_ps(ln_w.as_ptr());
        let lw1 = _mm512_loadu_ps(ln_w.as_ptr().add(16));
        let lw2 = _mm512_loadu_ps(ln_w.as_ptr().add(32));
        let lb0 = _mm512_loadu_ps(ln_b.as_ptr());
        let lb1 = _mm512_loadu_ps(ln_b.as_ptr().add(16));
        let lb2 = _mm512_loadu_ps(ln_b.as_ptr().add(32));

        let t_mid_start = 3usize.min(len);
        let t_mid_end = len.saturating_sub(3).max(t_mid_start);

        let border = |t: usize| {
            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            let mut a2 = _mm512_setzero_ps();
            for k in 0..7usize {
                let in_pos = t as isize + k as isize - 3;
                if in_pos >= 0 && (in_pos as usize) < len {
                    let ir = in_ptr.add((in_pos as usize) * 24);
                    let wk = w_ptr.add(k * 24 * 48);
                    for &ic in active_ics {
                        let wr = wk.add(ic * 48);
                        let x = _mm512_set1_ps(*ir.add(ic));
                        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(wr), x, a0);
                        a1 = _mm512_fmadd_ps(_mm512_loadu_ps(wr.add(16)), x, a1);
                        a2 = _mm512_fmadd_ps(_mm512_loadu_ps(wr.add(32)), x, a2);
                    }
                }
            }
            let (y0, y1, y2) = ln48_silu_regs(a0, a1, a2, lw0, lw1, lw2, lb0, lb1, lb2);
            let or = out_ptr.add(t * 48);
            _mm512_storeu_ps(or, y0);
            _mm512_storeu_ps(or.add(16), y1);
            _mm512_storeu_ps(or.add(32), y2);
        };

        for t in 0..t_mid_start {
            border(t);
        }
        let mut t = t_mid_start;
        while t + 4 <= t_mid_end {
            let mut a00 = _mm512_setzero_ps();
            let mut a01 = _mm512_setzero_ps();
            let mut a02 = _mm512_setzero_ps();
            let mut a10 = _mm512_setzero_ps();
            let mut a11 = _mm512_setzero_ps();
            let mut a12 = _mm512_setzero_ps();
            let mut a20 = _mm512_setzero_ps();
            let mut a21 = _mm512_setzero_ps();
            let mut a22 = _mm512_setzero_ps();
            let mut a30 = _mm512_setzero_ps();
            let mut a31 = _mm512_setzero_ps();
            let mut a32 = _mm512_setzero_ps();

            for k in 0..7usize {
                let base = t + k - 3;
                let ir0 = in_ptr.add(base * 24);
                let ir1 = in_ptr.add((base + 1) * 24);
                let ir2 = in_ptr.add((base + 2) * 24);
                let ir3 = in_ptr.add((base + 3) * 24);
                let wk = w_ptr.add(k * 24 * 48);
                for &ic in active_ics {
                    let wr = wk.add(ic * 48);
                    let w0 = _mm512_loadu_ps(wr);
                    let w1 = _mm512_loadu_ps(wr.add(16));
                    let w2 = _mm512_loadu_ps(wr.add(32));
                    let x0 = _mm512_set1_ps(*ir0.add(ic));
                    let x1 = _mm512_set1_ps(*ir1.add(ic));
                    let x2 = _mm512_set1_ps(*ir2.add(ic));
                    let x3 = _mm512_set1_ps(*ir3.add(ic));
                    a00 = _mm512_fmadd_ps(w0, x0, a00);
                    a01 = _mm512_fmadd_ps(w1, x0, a01);
                    a02 = _mm512_fmadd_ps(w2, x0, a02);
                    a10 = _mm512_fmadd_ps(w0, x1, a10);
                    a11 = _mm512_fmadd_ps(w1, x1, a11);
                    a12 = _mm512_fmadd_ps(w2, x1, a12);
                    a20 = _mm512_fmadd_ps(w0, x2, a20);
                    a21 = _mm512_fmadd_ps(w1, x2, a21);
                    a22 = _mm512_fmadd_ps(w2, x2, a22);
                    a30 = _mm512_fmadd_ps(w0, x3, a30);
                    a31 = _mm512_fmadd_ps(w1, x3, a31);
                    a32 = _mm512_fmadd_ps(w2, x3, a32);
                }
            }
            ln48_silu_4x_store(
                a00,
                a01,
                a02,
                a10,
                a11,
                a12,
                a20,
                a21,
                a22,
                a30,
                a31,
                a32,
                out_ptr.add(t * 48),
                lw0,
                lw1,
                lw2,
                lb0,
                lb1,
                lb2,
            );
            t += 4;
        }
        while t < len {
            border(t);
            t += 1;
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    unsafe fn dw_k5_ln_silu_48(
        len: usize,
        dilation: usize,
        dw_w: &[f32],
        ln_w: &[f32],
        ln_b: &[f32],
        in_lc: &[f32],
        out_lc: &mut [f32],
    ) {
        let padding = 2 * dilation;
        let in_ptr = in_lc.as_ptr();
        let out_ptr = out_lc.as_mut_ptr();
        let w_ptr = dw_w.as_ptr();
        let lw0 = _mm512_loadu_ps(ln_w.as_ptr());
        let lw1 = _mm512_loadu_ps(ln_w.as_ptr().add(16));
        let lw2 = _mm512_loadu_ps(ln_w.as_ptr().add(32));
        let lb0 = _mm512_loadu_ps(ln_b.as_ptr());
        let lb1 = _mm512_loadu_ps(ln_b.as_ptr().add(16));
        let lb2 = _mm512_loadu_ps(ln_b.as_ptr().add(32));

        let t_mid_start = padding.min(len);
        let t_mid_end = len
            .saturating_add(padding)
            .saturating_sub(4 * dilation)
            .min(len)
            .max(t_mid_start);

        let dw_border = |t: usize| {
            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            let mut a2 = _mm512_setzero_ps();
            for k in 0..5usize {
                let in_pos = (t + k * dilation) as isize - padding as isize;
                if in_pos >= 0 && (in_pos as usize) < len {
                    let ir = in_ptr.add((in_pos as usize) * 48);
                    let wr = w_ptr.add(k * 48);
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
                }
            }
            let (y0, y1, y2) = ln48_silu_regs(a0, a1, a2, lw0, lw1, lw2, lb0, lb1, lb2);
            let or = out_ptr.add(t * 48);
            _mm512_storeu_ps(or, y0);
            _mm512_storeu_ps(or.add(16), y1);
            _mm512_storeu_ps(or.add(32), y2);
        };

        for t in 0..t_mid_start {
            dw_border(t);
        }
        if t_mid_end > t_mid_start {
            let w00 = _mm512_loadu_ps(w_ptr);
            let w01 = _mm512_loadu_ps(w_ptr.add(16));
            let w02 = _mm512_loadu_ps(w_ptr.add(32));
            let w10 = _mm512_loadu_ps(w_ptr.add(48));
            let w11 = _mm512_loadu_ps(w_ptr.add(64));
            let w12 = _mm512_loadu_ps(w_ptr.add(80));
            let w20 = _mm512_loadu_ps(w_ptr.add(96));
            let w21 = _mm512_loadu_ps(w_ptr.add(112));
            let w22 = _mm512_loadu_ps(w_ptr.add(128));
            let w30 = _mm512_loadu_ps(w_ptr.add(144));
            let w31 = _mm512_loadu_ps(w_ptr.add(160));
            let w32 = _mm512_loadu_ps(w_ptr.add(176));
            let w40 = _mm512_loadu_ps(w_ptr.add(192));
            let w41 = _mm512_loadu_ps(w_ptr.add(208));
            let w42 = _mm512_loadu_ps(w_ptr.add(224));
            let d1 = dilation * 48;
            let d2 = 2 * d1;
            let d3 = 3 * d1;
            let d4 = 4 * d1;
            let pad_off = padding * 48;

            for t in t_mid_start..t_mid_end {
                let p0 = in_ptr.add(t * 48 - pad_off);
                let mut a0 = _mm512_mul_ps(w00, _mm512_loadu_ps(p0));
                let mut a1 = _mm512_mul_ps(w01, _mm512_loadu_ps(p0.add(16)));
                let mut a2 = _mm512_mul_ps(w02, _mm512_loadu_ps(p0.add(32)));
                let p1 = p0.add(d1);
                a0 = _mm512_fmadd_ps(w10, _mm512_loadu_ps(p1), a0);
                a1 = _mm512_fmadd_ps(w11, _mm512_loadu_ps(p1.add(16)), a1);
                a2 = _mm512_fmadd_ps(w12, _mm512_loadu_ps(p1.add(32)), a2);
                let p2 = p0.add(d2);
                a0 = _mm512_fmadd_ps(w20, _mm512_loadu_ps(p2), a0);
                a1 = _mm512_fmadd_ps(w21, _mm512_loadu_ps(p2.add(16)), a1);
                a2 = _mm512_fmadd_ps(w22, _mm512_loadu_ps(p2.add(32)), a2);
                let p3 = p0.add(d3);
                a0 = _mm512_fmadd_ps(w30, _mm512_loadu_ps(p3), a0);
                a1 = _mm512_fmadd_ps(w31, _mm512_loadu_ps(p3.add(16)), a1);
                a2 = _mm512_fmadd_ps(w32, _mm512_loadu_ps(p3.add(32)), a2);
                let p4 = p0.add(d4);
                a0 = _mm512_fmadd_ps(w40, _mm512_loadu_ps(p4), a0);
                a1 = _mm512_fmadd_ps(w41, _mm512_loadu_ps(p4.add(16)), a1);
                a2 = _mm512_fmadd_ps(w42, _mm512_loadu_ps(p4.add(32)), a2);
                let (y0, y1, y2) = ln48_silu_regs(a0, a1, a2, lw0, lw1, lw2, lb0, lb1, lb2);
                let or = out_ptr.add(t * 48);
                _mm512_storeu_ps(or, y0);
                _mm512_storeu_ps(or.add(16), y1);
                _mm512_storeu_ps(or.add(32), y2);
            }
        }
        for t in t_mid_end..len {
            dw_border(t);
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn pw_ln_add_silu_48(
        len: usize,
        pw_w: &[f32],
        pw_b: &[f32],
        ln_w: &[f32],
        ln_b: &[f32],
        in_lc: &[f32],
        res_lc: &[f32],
        out_lc: &mut [f32],
        skip_lc: Option<(&mut [f32], bool)>,
    ) {
        let in_ptr = in_lc.as_ptr();
        let res_ptr = res_lc.as_ptr();
        let out_ptr = out_lc.as_mut_ptr();
        let w_ptr = pw_w.as_ptr();
        let vb0 = _mm512_loadu_ps(pw_b.as_ptr());
        let vb1 = _mm512_loadu_ps(pw_b.as_ptr().add(16));
        let vb2 = _mm512_loadu_ps(pw_b.as_ptr().add(32));
        let lw0 = _mm512_loadu_ps(ln_w.as_ptr());
        let lw1 = _mm512_loadu_ps(ln_w.as_ptr().add(16));
        let lw2 = _mm512_loadu_ps(ln_w.as_ptr().add(32));
        let lb0 = _mm512_loadu_ps(ln_b.as_ptr());
        let lb1 = _mm512_loadu_ps(ln_b.as_ptr().add(16));
        let lb2 = _mm512_loadu_ps(ln_b.as_ptr().add(32));
        let skip_overwrite = skip_lc.as_ref().map(|(_, ow)| *ow).unwrap_or(false);
        let skip_ptr = skip_lc.map(|(s, _)| s.as_mut_ptr());

        let mut t = 0usize;
        while t + 4 <= len {
            let mut a00 = vb0;
            let mut a01 = vb1;
            let mut a02 = vb2;
            let mut a10 = vb0;
            let mut a11 = vb1;
            let mut a12 = vb2;
            let mut a20 = vb0;
            let mut a21 = vb1;
            let mut a22 = vb2;
            let mut a30 = vb0;
            let mut a31 = vb1;
            let mut a32 = vb2;
            let ir0 = in_ptr.add(t * 48);
            let ir1 = ir0.add(48);
            let ir2 = ir0.add(96);
            let ir3 = ir0.add(144);
            for ic in 0..48usize {
                let wr = w_ptr.add(ic * 48);
                let w0 = _mm512_loadu_ps(wr);
                let w1 = _mm512_loadu_ps(wr.add(16));
                let w2 = _mm512_loadu_ps(wr.add(32));
                let x0 = _mm512_set1_ps(*ir0.add(ic));
                let x1 = _mm512_set1_ps(*ir1.add(ic));
                let x2 = _mm512_set1_ps(*ir2.add(ic));
                let x3 = _mm512_set1_ps(*ir3.add(ic));
                a00 = _mm512_fmadd_ps(w0, x0, a00);
                a01 = _mm512_fmadd_ps(w1, x0, a01);
                a02 = _mm512_fmadd_ps(w2, x0, a02);
                a10 = _mm512_fmadd_ps(w0, x1, a10);
                a11 = _mm512_fmadd_ps(w1, x1, a11);
                a12 = _mm512_fmadd_ps(w2, x1, a12);
                a20 = _mm512_fmadd_ps(w0, x2, a20);
                a21 = _mm512_fmadd_ps(w1, x2, a21);
                a22 = _mm512_fmadd_ps(w2, x2, a22);
                a30 = _mm512_fmadd_ps(w0, x3, a30);
                a31 = _mm512_fmadd_ps(w1, x3, a31);
                a32 = _mm512_fmadd_ps(w2, x3, a32);
            }
            ln48_add_silu_4x_store(
                a00,
                a01,
                a02,
                a10,
                a11,
                a12,
                a20,
                a21,
                a22,
                a30,
                a31,
                a32,
                res_ptr.add(t * 48),
                out_ptr.add(t * 48),
                lw0,
                lw1,
                lw2,
                lb0,
                lb1,
                lb2,
                skip_ptr.map(|sp| sp.add(t * 48)),
                skip_overwrite,
            );
            t += 4;
        }
        while t < len {
            let mut a0 = vb0;
            let mut a1 = vb1;
            let mut a2 = vb2;
            let ir = in_ptr.add(t * 48);
            for ic in 0..48usize {
                let x = _mm512_set1_ps(*ir.add(ic));
                let wr = w_ptr.add(ic * 48);
                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(wr), x, a0);
                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(wr.add(16)), x, a1);
                a2 = _mm512_fmadd_ps(_mm512_loadu_ps(wr.add(32)), x, a2);
            }
            let rr = res_ptr.add(t * 48);
            let or = out_ptr.add(t * 48);
            let (y0, y1, y2) = ln48_add_silu_regs(a0, a1, a2, rr, lw0, lw1, lw2, lb0, lb1, lb2);
            _mm512_storeu_ps(or, y0);
            _mm512_storeu_ps(or.add(16), y1);
            _mm512_storeu_ps(or.add(32), y2);
            if let Some(sp) = skip_ptr {
                let sr = sp.add(t * 48);
                if skip_overwrite {
                    _mm512_storeu_ps(sr, y0);
                    _mm512_storeu_ps(sr.add(16), y1);
                    _mm512_storeu_ps(sr.add(32), y2);
                } else {
                    _mm512_storeu_ps(sr, _mm512_add_ps(_mm512_loadu_ps(sr), y0));
                    _mm512_storeu_ps(sr.add(16), _mm512_add_ps(_mm512_loadu_ps(sr.add(16)), y1));
                    _mm512_storeu_ps(sr.add(32), _mm512_add_ps(_mm512_loadu_ps(sr.add(32)), y2));
                }
            }
            t += 1;
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    unsafe fn pw_silu_48(
        len: usize,
        pw_w: &[f32],
        pw_b: &[f32],
        in_lc: &[f32],
        out_lc: &mut [f32],
    ) {
        let in_ptr = in_lc.as_ptr();
        let out_ptr = out_lc.as_mut_ptr();
        let w_ptr = pw_w.as_ptr();
        let vb0 = _mm512_loadu_ps(pw_b.as_ptr());
        let vb1 = _mm512_loadu_ps(pw_b.as_ptr().add(16));
        let vb2 = _mm512_loadu_ps(pw_b.as_ptr().add(32));
        let mut t = 0usize;
        while t + 4 <= len {
            let mut a00 = vb0;
            let mut a01 = vb1;
            let mut a02 = vb2;
            let mut a10 = vb0;
            let mut a11 = vb1;
            let mut a12 = vb2;
            let mut a20 = vb0;
            let mut a21 = vb1;
            let mut a22 = vb2;
            let mut a30 = vb0;
            let mut a31 = vb1;
            let mut a32 = vb2;
            let ir0 = in_ptr.add(t * 48);
            let ir1 = ir0.add(48);
            let ir2 = ir0.add(96);
            let ir3 = ir0.add(144);
            for ic in 0..48usize {
                let wr = w_ptr.add(ic * 48);
                let w0 = _mm512_loadu_ps(wr);
                let w1 = _mm512_loadu_ps(wr.add(16));
                let w2 = _mm512_loadu_ps(wr.add(32));
                let x0 = _mm512_set1_ps(*ir0.add(ic));
                let x1 = _mm512_set1_ps(*ir1.add(ic));
                let x2 = _mm512_set1_ps(*ir2.add(ic));
                let x3 = _mm512_set1_ps(*ir3.add(ic));
                a00 = _mm512_fmadd_ps(w0, x0, a00);
                a01 = _mm512_fmadd_ps(w1, x0, a01);
                a02 = _mm512_fmadd_ps(w2, x0, a02);
                a10 = _mm512_fmadd_ps(w0, x1, a10);
                a11 = _mm512_fmadd_ps(w1, x1, a11);
                a12 = _mm512_fmadd_ps(w2, x1, a12);
                a20 = _mm512_fmadd_ps(w0, x2, a20);
                a21 = _mm512_fmadd_ps(w1, x2, a21);
                a22 = _mm512_fmadd_ps(w2, x2, a22);
                a30 = _mm512_fmadd_ps(w0, x3, a30);
                a31 = _mm512_fmadd_ps(w1, x3, a31);
                a32 = _mm512_fmadd_ps(w2, x3, a32);
            }
            let or0 = out_ptr.add(t * 48);
            let (y00, y01) = silu_2x_512(a00, a01);
            let (y02, y10) = silu_2x_512(a02, a10);
            let (y11, y12) = silu_2x_512(a11, a12);
            let (y20, y21) = silu_2x_512(a20, a21);
            let (y22, y30) = silu_2x_512(a22, a30);
            let (y31, y32) = silu_2x_512(a31, a32);
            _mm512_storeu_ps(or0, y00);
            _mm512_storeu_ps(or0.add(16), y01);
            _mm512_storeu_ps(or0.add(32), y02);
            _mm512_storeu_ps(or0.add(48), y10);
            _mm512_storeu_ps(or0.add(64), y11);
            _mm512_storeu_ps(or0.add(80), y12);
            _mm512_storeu_ps(or0.add(96), y20);
            _mm512_storeu_ps(or0.add(112), y21);
            _mm512_storeu_ps(or0.add(128), y22);
            _mm512_storeu_ps(or0.add(144), y30);
            _mm512_storeu_ps(or0.add(160), y31);
            _mm512_storeu_ps(or0.add(176), y32);
            t += 4;
        }
        while t < len {
            let mut a0 = vb0;
            let mut a1 = vb1;
            let mut a2 = vb2;
            let ir = in_ptr.add(t * 48);
            for ic in 0..48usize {
                let x = _mm512_set1_ps(*ir.add(ic));
                let wr = w_ptr.add(ic * 48);
                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(wr), x, a0);
                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(wr.add(16)), x, a1);
                a2 = _mm512_fmadd_ps(_mm512_loadu_ps(wr.add(32)), x, a2);
            }
            let or = out_ptr.add(t * 48);
            let (y0, y1) = silu_2x_512(a0, a1);
            _mm512_storeu_ps(or, y0);
            _mm512_storeu_ps(or.add(16), y1);
            _mm512_storeu_ps(or.add(32), silu_ps_512(a2));
            t += 1;
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    unsafe fn block_48_fused(
        b: &PackedDWResBlockLN,
        x_lc: &[f32],
        len: usize,
        dw_buf: &mut [f32],
        out_lc: &mut [f32],
        skip_lc: Option<(&mut [f32], bool)>,
    ) {
        dw_k5_ln_silu_48(
            len,
            b.dilation,
            &b.dw_weight,
            &b.ln1_weight,
            &b.ln1_bias,
            x_lc,
            dw_buf,
        );
        pw_ln_add_silu_48(
            len,
            &b.pw_weight,
            &b.pw_bias,
            &b.ln2_weight,
            &b.ln2_bias,
            dw_buf,
            x_lc,
            out_lc,
            skip_lc,
        );
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn coarse_forward_48_avx512(
        net: &BoundaryNet,
        features_24xl: &[f32],
        len: usize,
        in_lc: &mut [f32],
        x_slice: &mut [f32],
        y_slice: &mut [f32],
        skip_slice: &mut [f32],
        fused_lc: &mut [f32],
    ) {
        let (active_ics, n_act) = active_channels_24(features_24xl, len);
        transpose_24xl_to_lxc(
            features_24xl,
            len,
            &mut in_lc[..NUM_BOUNDARY_CHANNELS * len],
        );

        coarse_stem_ln_silu_48(
            len,
            &net.coarse_stem_weight,
            &net.coarse_stem_ln_weight,
            &net.coarse_stem_ln_bias,
            &in_lc[..NUM_BOUNDARY_CHANNELS * len],
            x_slice,
            &active_ics[..n_act],
        );

        let dw_buf = &mut in_lc[..48 * len];
        let mut x_is_primary = true;
        let n_blocks = net.coarse_blocks.len();
        for (idx, block) in net.coarse_blocks.iter().enumerate() {
            let skip_opt = if idx == 1 {
                Some((&mut *skip_slice, true))
            } else if idx % 2 == 1 || idx + 1 == n_blocks {
                Some((&mut *skip_slice, false))
            } else {
                None
            };
            if x_is_primary {
                block_48_fused(block, x_slice, len, dw_buf, y_slice, skip_opt);
            } else {
                block_48_fused(block, y_slice, len, dw_buf, x_slice, skip_opt);
            }
            x_is_primary = !x_is_primary;
        }

        pw_silu_48(
            len,
            &net.coarse_fuse_weight,
            &net.coarse_fuse_bias,
            skip_slice,
            fused_lc,
        );
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn fine_forward_avx512(
        net: &BoundaryNet,
        features_24xl: &[f32],
        len: usize,
        film_scale: &[f32; BOUNDARY_FINE_CHANNELS],
        film_shift: &[f32; BOUNDARY_FINE_CHANNELS],
        in_lc: &mut [f32],
        x_slice: &mut [f32],
        y_slice: &mut [f32],
    ) -> bool {
        let (active_ics, n_act) = active_channels_24(features_24xl, len);

        fine_stem_ln_silu_film_32(
            len,
            &net.fine_stem_weight,
            &net.fine_stem_ln_weight,
            &net.fine_stem_ln_bias,
            film_scale,
            film_shift,
            features_24xl,
            x_slice,
            &active_ics[..n_act],
        );

        let dw_buf = &mut in_lc[..BOUNDARY_FINE_CHANNELS * len];
        let mut x_is_primary = true;
        for block in &net.fine_blocks {
            if x_is_primary {
                block_32_fused(block, x_slice, len, dw_buf, y_slice);
            } else {
                block_32_fused(block, y_slice, len, dw_buf, x_slice);
            }
            x_is_primary = !x_is_primary;
        }
        x_is_primary
    }

    #[inline]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn sigmoid_4x_512(
        a: __m512,
        b: __m512,
        c: __m512,
        d: __m512,
    ) -> (__m512, __m512, __m512, __m512) {
        let zero = _mm512_setzero_ps();
        let (ea, eb, ec, ed) = fast_exp_4x_512(
            _mm512_sub_ps(zero, a),
            _mm512_sub_ps(zero, b),
            _mm512_sub_ps(zero, c),
            _mm512_sub_ps(zero, d),
        );
        let one = _mm512_set1_ps(1.0);
        let da = _mm512_add_ps(one, ea);
        let db = _mm512_add_ps(one, eb);
        let dc = _mm512_add_ps(one, ec);
        let dd = _mm512_add_ps(one, ed);
        let two = _mm512_set1_ps(2.0);
        let ra = _mm512_rcp14_ps(da);
        let rb = _mm512_rcp14_ps(db);
        let rc = _mm512_rcp14_ps(dc);
        let rd = _mm512_rcp14_ps(dd);
        (
            _mm512_mul_ps(ra, _mm512_fnmadd_ps(da, ra, two)),
            _mm512_mul_ps(rb, _mm512_fnmadd_ps(db, rb, two)),
            _mm512_mul_ps(rc, _mm512_fnmadd_ps(dc, rc, two)),
            _mm512_mul_ps(rd, _mm512_fnmadd_ps(dd, rd, two)),
        )
    }

    #[inline]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn sigmoid_3x_512(a: __m512, b: __m512, c: __m512) -> (__m512, __m512, __m512) {
        let (sa, sb, sc, _) = sigmoid_4x_512(a, b, c, _mm512_setzero_ps());
        (sa, sb, sc)
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn fine_heads_32_to_3_avx512_impl<const WRITE_LOGITS: bool>(
        len: usize,
        weight_ic_oc4: &[f32],
        bias4: &[f32; 4],
        input_lc: &[f32],
        tss_logits: *mut f32,
        tes_logits: *mut f32,
        spl_logits: *mut f32,
        tss_out: &mut [f32],
        tes_out: &mut [f32],
        split_out: &mut [f32],
    ) {
        let mut w_tss = [0.0_f32; 32];
        let mut w_tes = [0.0_f32; 32];
        let mut w_spl = [0.0_f32; 32];
        for ic in 0..32usize {
            let base = ic * 4;
            w_tss[ic] = weight_ic_oc4[base];
            w_tes[ic] = weight_ic_oc4[base + 1];
            w_spl[ic] = weight_ic_oc4[base + 2];
        }
        let wt0 = _mm512_loadu_ps(w_tss.as_ptr());
        let wt1 = _mm512_loadu_ps(w_tss.as_ptr().add(16));
        let we0 = _mm512_loadu_ps(w_tes.as_ptr());
        let we1 = _mm512_loadu_ps(w_tes.as_ptr().add(16));
        let ws0 = _mm512_loadu_ps(w_spl.as_ptr());
        let ws1 = _mm512_loadu_ps(w_spl.as_ptr().add(16));
        let bt = _mm512_set1_ps(bias4[0]);
        let be = _mm512_set1_ps(bias4[1]);
        let bs = _mm512_set1_ps(bias4[2]);

        let in_ptr = input_lc.as_ptr();
        let tss_ptr = tss_out.as_mut_ptr();
        let tes_ptr = tes_out.as_mut_ptr();
        let spl_ptr = split_out.as_mut_ptr();

        let eval4 = |base_t: usize| -> (__m128, __m128, __m128) {
            let p0 = in_ptr.add(base_t * 32);
            let x00 = _mm512_loadu_ps(p0);
            let x01 = _mm512_loadu_ps(p0.add(16));
            let x10 = _mm512_loadu_ps(p0.add(32));
            let x11 = _mm512_loadu_ps(p0.add(48));
            let x20 = _mm512_loadu_ps(p0.add(64));
            let x21 = _mm512_loadu_ps(p0.add(80));
            let x30 = _mm512_loadu_ps(p0.add(96));
            let x31 = _mm512_loadu_ps(p0.add(112));
            let vt = hsum4_512_ps(
                _mm512_fmadd_ps(x00, wt0, _mm512_mul_ps(x01, wt1)),
                _mm512_fmadd_ps(x10, wt0, _mm512_mul_ps(x11, wt1)),
                _mm512_fmadd_ps(x20, wt0, _mm512_mul_ps(x21, wt1)),
                _mm512_fmadd_ps(x30, wt0, _mm512_mul_ps(x31, wt1)),
            );
            let ve = hsum4_512_ps(
                _mm512_fmadd_ps(x00, we0, _mm512_mul_ps(x01, we1)),
                _mm512_fmadd_ps(x10, we0, _mm512_mul_ps(x11, we1)),
                _mm512_fmadd_ps(x20, we0, _mm512_mul_ps(x21, we1)),
                _mm512_fmadd_ps(x30, we0, _mm512_mul_ps(x31, we1)),
            );
            let vs = hsum4_512_ps(
                _mm512_fmadd_ps(x00, ws0, _mm512_mul_ps(x01, ws1)),
                _mm512_fmadd_ps(x10, ws0, _mm512_mul_ps(x11, ws1)),
                _mm512_fmadd_ps(x20, ws0, _mm512_mul_ps(x21, ws1)),
                _mm512_fmadd_ps(x30, ws0, _mm512_mul_ps(x31, ws1)),
            );
            (vt, ve, vs)
        };

        let mut t = 0usize;
        while t + 16 <= len {
            let (vt0, ve0, vs0) = eval4(t);
            let (vt1, ve1, vs1) = eval4(t + 4);
            let (vt2, ve2, vs2) = eval4(t + 8);
            let (vt3, ve3, vs3) = eval4(t + 12);
            let mut zt = _mm512_insertf32x4::<0>(_mm512_setzero_ps(), vt0);
            let mut ze = _mm512_insertf32x4::<0>(_mm512_setzero_ps(), ve0);
            let mut zs = _mm512_insertf32x4::<0>(_mm512_setzero_ps(), vs0);
            zt = _mm512_insertf32x4::<1>(zt, vt1);
            ze = _mm512_insertf32x4::<1>(ze, ve1);
            zs = _mm512_insertf32x4::<1>(zs, vs1);
            zt = _mm512_insertf32x4::<2>(zt, vt2);
            ze = _mm512_insertf32x4::<2>(ze, ve2);
            zs = _mm512_insertf32x4::<2>(zs, vs2);
            zt = _mm512_insertf32x4::<3>(zt, vt3);
            ze = _mm512_insertf32x4::<3>(ze, ve3);
            zs = _mm512_insertf32x4::<3>(zs, vs3);
            let lt_v = _mm512_add_ps(zt, bt);
            let le_v = _mm512_add_ps(ze, be);
            let ls_v = _mm512_add_ps(zs, bs);
            if WRITE_LOGITS {
                _mm512_storeu_ps(tss_logits.add(t), lt_v);
                _mm512_storeu_ps(tes_logits.add(t), le_v);
                _mm512_storeu_ps(spl_logits.add(t), ls_v);
            }
            let (st, se, ss) = sigmoid_3x_512(lt_v, le_v, ls_v);
            _mm512_storeu_ps(tss_ptr.add(t), st);
            _mm512_storeu_ps(tes_ptr.add(t), se);
            _mm512_storeu_ps(spl_ptr.add(t), ss);
            t += 16;
        }
        while t < len {
            let q = in_ptr.add(t * 32);
            let x0 = _mm512_loadu_ps(q);
            let x1 = _mm512_loadu_ps(q.add(16));
            let lt =
                _mm512_reduce_add_ps(_mm512_fmadd_ps(x0, wt0, _mm512_mul_ps(x1, wt1))) + bias4[0];
            let le =
                _mm512_reduce_add_ps(_mm512_fmadd_ps(x0, we0, _mm512_mul_ps(x1, we1))) + bias4[1];
            let ls =
                _mm512_reduce_add_ps(_mm512_fmadd_ps(x0, ws0, _mm512_mul_ps(x1, ws1))) + bias4[2];
            if WRITE_LOGITS {
                *tss_logits.add(t) = lt;
                *tes_logits.add(t) = le;
                *spl_logits.add(t) = ls;
            }
            *tss_ptr.add(t) = 1.0_f32 / (1.0_f32 + (-lt).exp());
            *tes_ptr.add(t) = 1.0_f32 / (1.0_f32 + (-le).exp());
            *spl_ptr.add(t) = 1.0_f32 / (1.0_f32 + (-ls).exp());
            t += 1;
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn fine_heads_sigmoid_32_to_3_avx512(
        len: usize,
        weight_ic_oc4: &[f32],
        bias4: &[f32; 4],
        input_lc: &[f32],
        tss_out: &mut [f32],
        tes_out: &mut [f32],
        split_out: &mut [f32],
    ) {
        fine_heads_32_to_3_avx512_impl::<false>(
            len,
            weight_ic_oc4,
            bias4,
            input_lc,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            tss_out,
            tes_out,
            split_out,
        );
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn fine_heads_logits_sigmoid_32_to_3_avx512(
        len: usize,
        weight_ic_oc4: &[f32],
        bias4: &[f32; 4],
        input_lc: &[f32],
        tss_logits: &mut [f32],
        tes_logits: &mut [f32],
        split_logits: &mut [f32],
        tss_out: &mut [f32],
        tes_out: &mut [f32],
        split_out: &mut [f32],
    ) {
        fine_heads_32_to_3_avx512_impl::<true>(
            len,
            weight_ic_oc4,
            bias4,
            input_lc,
            tss_logits.as_mut_ptr(),
            tes_logits.as_mut_ptr(),
            split_logits.as_mut_ptr(),
            tss_out,
            tes_out,
            split_out,
        );
    }

    #[inline]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn store_4x4_transposed(
        dst: *mut [f32; 4],
        r0: __m128,
        r1: __m128,
        r2: __m128,
        r3: __m128,
    ) {
        let t0 = _mm_unpacklo_ps(r0, r1);
        let t1 = _mm_unpackhi_ps(r0, r1);
        let t2 = _mm_unpacklo_ps(r2, r3);
        let t3 = _mm_unpackhi_ps(r2, r3);
        let p0 = _mm_movelh_ps(t0, t2);
        let p1 = _mm_movehl_ps(t2, t0);
        let p2 = _mm_movelh_ps(t1, t3);
        let p3 = _mm_movehl_ps(t3, t1);
        let raw = dst as *mut f32;
        _mm_storeu_ps(raw, p0);
        _mm_storeu_ps(raw.add(4), p1);
        _mm_storeu_ps(raw.add(8), p2);
        _mm_storeu_ps(raw.add(12), p3);
    }

    #[inline]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn eval_8pos_c_to_8<const C: usize>(
        w_ptr: *const f32,
        in_row: *const f32,
        vb: __m256,
    ) -> (
        __m256,
        __m256,
        __m256,
        __m256,
        __m256,
        __m256,
        __m256,
        __m256,
    ) {
        let mut a0 = vb;
        let mut a1 = vb;
        let mut a2 = vb;
        let mut a3 = vb;
        let mut a4 = vb;
        let mut a5 = vb;
        let mut a6 = vb;
        let mut a7 = vb;
        for ic in 0..C {
            let w = _mm256_loadu_ps(w_ptr.add(ic * 8));
            let x0 = _mm256_set1_ps(*in_row.add(ic));
            let x1 = _mm256_set1_ps(*in_row.add(C + ic));
            let x2 = _mm256_set1_ps(*in_row.add(2 * C + ic));
            let x3 = _mm256_set1_ps(*in_row.add(3 * C + ic));
            let x4 = _mm256_set1_ps(*in_row.add(4 * C + ic));
            let x5 = _mm256_set1_ps(*in_row.add(5 * C + ic));
            let x6 = _mm256_set1_ps(*in_row.add(6 * C + ic));
            let x7 = _mm256_set1_ps(*in_row.add(7 * C + ic));
            a0 = _mm256_fmadd_ps(w, x0, a0);
            a1 = _mm256_fmadd_ps(w, x1, a1);
            a2 = _mm256_fmadd_ps(w, x2, a2);
            a3 = _mm256_fmadd_ps(w, x3, a3);
            a4 = _mm256_fmadd_ps(w, x4, a4);
            a5 = _mm256_fmadd_ps(w, x5, a5);
            a6 = _mm256_fmadd_ps(w, x6, a6);
            a7 = _mm256_fmadd_ps(w, x7, a7);
        }
        let t0 = _mm256_unpacklo_ps(a0, a1);
        let t1 = _mm256_unpackhi_ps(a0, a1);
        let t2 = _mm256_unpacklo_ps(a2, a3);
        let t3 = _mm256_unpackhi_ps(a2, a3);
        let t4 = _mm256_unpacklo_ps(a4, a5);
        let t5 = _mm256_unpackhi_ps(a4, a5);
        let t6 = _mm256_unpacklo_ps(a6, a7);
        let t7 = _mm256_unpackhi_ps(a6, a7);

        let s0 = _mm256_shuffle_ps::<0x44>(t0, t2);
        let s1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
        let s2 = _mm256_shuffle_ps::<0x44>(t1, t3);
        let s3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
        let s4 = _mm256_shuffle_ps::<0x44>(t4, t6);
        let s5 = _mm256_shuffle_ps::<0xEE>(t4, t6);
        let s6 = _mm256_shuffle_ps::<0x44>(t5, t7);
        let s7 = _mm256_shuffle_ps::<0xEE>(t5, t7);

        let c0 = _mm256_permute2f128_ps::<0x20>(s0, s4);
        let c1 = _mm256_permute2f128_ps::<0x20>(s1, s5);
        let c2 = _mm256_permute2f128_ps::<0x20>(s2, s6);
        let c3 = _mm256_permute2f128_ps::<0x20>(s3, s7);
        let c4 = _mm256_permute2f128_ps::<0x31>(s0, s4);
        let c5 = _mm256_permute2f128_ps::<0x31>(s1, s5);
        let c6 = _mm256_permute2f128_ps::<0x31>(s2, s6);
        let c7 = _mm256_permute2f128_ps::<0x31>(s3, s7);
        (c0, c1, c2, c3, c4, c5, c6, c7)
    }

    #[inline]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn join_256_pair_512(lo: __m256, hi: __m256) -> __m512 {
        _mm512_castpd_ps(_mm512_insertf64x4::<1>(
            _mm512_castps_pd(_mm512_castps256_ps512(lo)),
            _mm256_castps_pd(hi),
        ))
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn coarse_heads_c_to_8_avx512_impl<const C: usize, const WRITE_LOGITS: bool>(
        len: usize,
        weight_ic_oc8: &[f32],
        bias8: &[f32; 8],
        input_lc: &[f32],
        tss_logits: *mut f32,
        tes_logits: *mut f32,
        ttz_logits: *mut f32,
        spl_logits: *mut f32,
        state_logits: *mut f32,
        tss_out: &mut [f32],
        tes_out: &mut [f32],
        ttz_out: &mut [f32],
        split_out: &mut [f32],
        state_out: &mut [[f32; 4]],
    ) {
        let w_ptr = weight_ic_oc8.as_ptr();
        let in_ptr = input_lc.as_ptr();
        let vb = _mm256_loadu_ps(bias8.as_ptr());

        let tss_p = tss_out.as_mut_ptr();
        let tes_p = tes_out.as_mut_ptr();
        let ttz_p = ttz_out.as_mut_ptr();
        let spl_p = split_out.as_mut_ptr();
        let st_p = state_out.as_mut_ptr();

        let mut t = 0usize;
        while t + 16 <= len {
            let (l0, l1, l2, l3, l4, l5, l6, l7) =
                eval_8pos_c_to_8::<C>(w_ptr, in_ptr.add(t * C), vb);
            let (h0, h1, h2, h3, h4, h5, h6, h7) =
                eval_8pos_c_to_8::<C>(w_ptr, in_ptr.add((t + 8) * C), vb);
            let z_tss = join_256_pair_512(l0, h0);
            let z_tes = join_256_pair_512(l1, h1);
            let z_ttz = join_256_pair_512(l2, h2);
            let z_spl = join_256_pair_512(l3, h3);
            let z_s0 = join_256_pair_512(l4, h4);
            let z_s1 = join_256_pair_512(l5, h5);
            let z_s2 = join_256_pair_512(l6, h6);
            let z_s3 = join_256_pair_512(l7, h7);

            if WRITE_LOGITS {
                _mm512_storeu_ps(tss_logits.add(t), z_tss);
                _mm512_storeu_ps(tes_logits.add(t), z_tes);
                _mm512_storeu_ps(ttz_logits.add(t), z_ttz);
                _mm512_storeu_ps(spl_logits.add(t), z_spl);
                _mm512_storeu_ps(state_logits.add(t), z_s0);
                _mm512_storeu_ps(state_logits.add(len + t), z_s1);
                _mm512_storeu_ps(state_logits.add(2 * len + t), z_s2);
                _mm512_storeu_ps(state_logits.add(3 * len + t), z_s3);
            }

            let (ptss, ptes, pttz, pspl) = sigmoid_4x_512(z_tss, z_tes, z_ttz, z_spl);
            _mm512_storeu_ps(tss_p.add(t), ptss);
            _mm512_storeu_ps(tes_p.add(t), ptes);
            _mm512_storeu_ps(ttz_p.add(t), pttz);
            _mm512_storeu_ps(spl_p.add(t), pspl);

            let m = _mm512_max_ps(_mm512_max_ps(z_s0, z_s1), _mm512_max_ps(z_s2, z_s3));
            let (e0, e1, e2, e3) = fast_exp_4x_512(
                _mm512_sub_ps(z_s0, m),
                _mm512_sub_ps(z_s1, m),
                _mm512_sub_ps(z_s2, m),
                _mm512_sub_ps(z_s3, m),
            );
            let inv = rcp_nr_ps_512(_mm512_add_ps(_mm512_add_ps(e0, e1), _mm512_add_ps(e2, e3)));
            let p0 = _mm512_mul_ps(e0, inv);
            let p1 = _mm512_mul_ps(e1, inv);
            let p2 = _mm512_mul_ps(e2, inv);
            let p3 = _mm512_mul_ps(e3, inv);

            store_4x4_transposed(
                st_p.add(t),
                _mm512_castps512_ps128(p0),
                _mm512_castps512_ps128(p1),
                _mm512_castps512_ps128(p2),
                _mm512_castps512_ps128(p3),
            );
            store_4x4_transposed(
                st_p.add(t + 4),
                _mm512_extractf32x4_ps::<1>(p0),
                _mm512_extractf32x4_ps::<1>(p1),
                _mm512_extractf32x4_ps::<1>(p2),
                _mm512_extractf32x4_ps::<1>(p3),
            );
            store_4x4_transposed(
                st_p.add(t + 8),
                _mm512_extractf32x4_ps::<2>(p0),
                _mm512_extractf32x4_ps::<2>(p1),
                _mm512_extractf32x4_ps::<2>(p2),
                _mm512_extractf32x4_ps::<2>(p3),
            );
            store_4x4_transposed(
                st_p.add(t + 12),
                _mm512_extractf32x4_ps::<3>(p0),
                _mm512_extractf32x4_ps::<3>(p1),
                _mm512_extractf32x4_ps::<3>(p2),
                _mm512_extractf32x4_ps::<3>(p3),
            );
            t += 16;
        }
        let mut tmp = [0.0_f32; 8];
        while t < len {
            let row = in_ptr.add(t * C);
            let mut acc0 = vb;
            let mut acc1 = _mm256_setzero_ps();
            let mut ic = 0usize;
            while ic < C {
                let x0 = _mm256_set1_ps(*row.add(ic));
                let x1 = _mm256_set1_ps(*row.add(ic + 1));
                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w_ptr.add(ic * 8)), x0, acc0);
                acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(w_ptr.add((ic + 1) * 8)), x1, acc1);
                ic += 2;
            }
            _mm256_storeu_ps(tmp.as_mut_ptr(), _mm256_add_ps(acc0, acc1));
            if WRITE_LOGITS {
                *tss_logits.add(t) = tmp[0];
                *tes_logits.add(t) = tmp[1];
                *ttz_logits.add(t) = tmp[2];
                *spl_logits.add(t) = tmp[3];
                *state_logits.add(t) = tmp[4];
                *state_logits.add(len + t) = tmp[5];
                *state_logits.add(2 * len + t) = tmp[6];
                *state_logits.add(3 * len + t) = tmp[7];
            }
            *tss_p.add(t) = 1.0_f32 / (1.0_f32 + (-tmp[0]).exp());
            *tes_p.add(t) = 1.0_f32 / (1.0_f32 + (-tmp[1]).exp());
            *ttz_p.add(t) = 1.0_f32 / (1.0_f32 + (-tmp[2]).exp());
            *spl_p.add(t) = 1.0_f32 / (1.0_f32 + (-tmp[3]).exp());
            let m = tmp[4].max(tmp[5]).max(tmp[6]).max(tmp[7]);
            if m.is_finite() {
                let e0 = (tmp[4] - m).exp();
                let e1 = (tmp[5] - m).exp();
                let e2 = (tmp[6] - m).exp();
                let e3 = (tmp[7] - m).exp();
                let s = e0 + e1 + e2 + e3;
                let inv = if s > 0.0 { 1.0_f32 / s } else { 0.0 };
                *st_p.add(t) = [e0 * inv, e1 * inv, e2 * inv, e3 * inv];
            } else {
                *st_p.add(t) = [0.25_f32; 4];
            }
            t += 1;
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn coarse_heads_probs_c_to_8_avx512<const C: usize>(
        len: usize,
        weight_ic_oc8: &[f32],
        bias8: &[f32; 8],
        input_lc: &[f32],
        tss_out: &mut [f32],
        tes_out: &mut [f32],
        ttz_out: &mut [f32],
        split_out: &mut [f32],
        state_out: &mut [[f32; 4]],
    ) {
        coarse_heads_c_to_8_avx512_impl::<C, false>(
            len,
            weight_ic_oc8,
            bias8,
            input_lc,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            tss_out,
            tes_out,
            ttz_out,
            split_out,
            state_out,
        );
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn coarse_heads_all_c_to_8_avx512<const C: usize>(
        len: usize,
        weight_ic_oc8: &[f32],
        bias8: &[f32; 8],
        input_lc: &[f32],
        tss_logits: &mut [f32],
        tes_logits: &mut [f32],
        ttz_logits: &mut [f32],
        split_logits: &mut [f32],
        state_logits: &mut [f32],
        tss_out: &mut [f32],
        tes_out: &mut [f32],
        ttz_out: &mut [f32],
        split_out: &mut [f32],
        state_out: &mut [[f32; 4]],
    ) {
        coarse_heads_c_to_8_avx512_impl::<C, true>(
            len,
            weight_ic_oc8,
            bias8,
            input_lc,
            tss_logits.as_mut_ptr(),
            tes_logits.as_mut_ptr(),
            ttz_logits.as_mut_ptr(),
            split_logits.as_mut_ptr(),
            state_logits.as_mut_ptr(),
            tss_out,
            tes_out,
            ttz_out,
            split_out,
            state_out,
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_coarse_forward_avx512(
    net: &BoundaryNet,
    features_24xl: &[f32],
    len: usize,
    in_lc: &mut [f32],
    x_slice: &mut [f32],
    y_slice: &mut [f32],
    skip_slice: &mut [f32],
    fused_lc: &mut [f32],
) -> bool {
    if !is_avx512_available() {
        return false;
    }
    let c = net.coarse_channels;
    if c != 64 && c != 48 {
        return false;
    }
    let in_total = NUM_BOUNDARY_CHANNELS * len;
    let total = c * len;
    assert!(features_24xl.len() >= in_total);
    assert!(in_lc.len() >= in_total.max(total));
    assert!(x_slice.len() >= total && y_slice.len() >= total && skip_slice.len() >= total);
    assert!(fused_lc.len() >= total);
    assert!(net.coarse_stem_weight.len() >= 7 * 24 * c);
    assert!(net.coarse_stem_ln_weight.len() >= c && net.coarse_stem_ln_bias.len() >= c);
    assert!(net.coarse_fuse_weight.len() >= c * c && net.coarse_fuse_bias.len() >= c);
    for b in &net.coarse_blocks {
        assert_eq!(b.channels, c);
        assert!(b.dw_weight.len() >= 5 * c && b.pw_weight.len() >= c * c);
        assert!(b.pw_bias.len() >= c && b.ln1_weight.len() >= c && b.ln1_bias.len() >= c);
        assert!(b.ln2_weight.len() >= c && b.ln2_bias.len() >= c);
    }
    // SAFETY: AVX-512F + FMA verified at runtime and all tensor/slice lengths asserted above.
    unsafe {
        if c == 48 {
            avx512_fused::coarse_forward_48_avx512(
                net,
                features_24xl,
                len,
                in_lc,
                x_slice,
                y_slice,
                skip_slice,
                fused_lc,
            );
        } else {
            avx512_fused::coarse_forward_avx512(
                net,
                features_24xl,
                len,
                in_lc,
                x_slice,
                y_slice,
                skip_slice,
                fused_lc,
            );
        }
    }
    true
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_coarse_heads_probs_avx512(
    len: usize,
    weight_ic_oc8: &[f32],
    bias8: &[f32; 8],
    input_lc: &[f32],
    tss_out: &mut [f32],
    tes_out: &mut [f32],
    ttz_out: &mut [f32],
    split_out: &mut [f32],
    state_out: &mut [[f32; 4]],
) -> bool {
    if !is_avx512_available() {
        return false;
    }
    let c = weight_ic_oc8.len() / 8;
    if (c != 64 && c != 48) || weight_ic_oc8.len() < c * 8 {
        return false;
    }
    assert!(input_lc.len() >= len * c);
    assert!(
        tss_out.len() >= len
            && tes_out.len() >= len
            && ttz_out.len() >= len
            && split_out.len() >= len
            && state_out.len() >= len
    );
    // SAFETY: AVX-512F + FMA verified and slice lengths asserted above.
    unsafe {
        if c == 48 {
            avx512_fused::coarse_heads_probs_c_to_8_avx512::<48>(
                len,
                weight_ic_oc8,
                bias8,
                input_lc,
                tss_out,
                tes_out,
                ttz_out,
                split_out,
                state_out,
            );
        } else {
            avx512_fused::coarse_heads_probs_c_to_8_avx512::<64>(
                len,
                weight_ic_oc8,
                bias8,
                input_lc,
                tss_out,
                tes_out,
                ttz_out,
                split_out,
                state_out,
            );
        }
    }
    true
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_coarse_heads_all_avx512(
    len: usize,
    weight_ic_oc8: &[f32],
    bias8: &[f32; 8],
    input_lc: &[f32],
    tss_logits: &mut [f32],
    tes_logits: &mut [f32],
    ttz_logits: &mut [f32],
    split_logits: &mut [f32],
    state_logits: &mut [f32],
    tss_out: &mut [f32],
    tes_out: &mut [f32],
    ttz_out: &mut [f32],
    split_out: &mut [f32],
    state_out: &mut [[f32; 4]],
) -> bool {
    if !is_avx512_available() {
        return false;
    }
    let c = weight_ic_oc8.len() / 8;
    if (c != 64 && c != 48) || weight_ic_oc8.len() < c * 8 {
        return false;
    }
    assert!(input_lc.len() >= len * c);
    assert!(
        tss_logits.len() >= len
            && tes_logits.len() >= len
            && ttz_logits.len() >= len
            && split_logits.len() >= len
            && state_logits.len() >= 4 * len
    );
    assert!(
        tss_out.len() >= len
            && tes_out.len() >= len
            && ttz_out.len() >= len
            && split_out.len() >= len
            && state_out.len() >= len
    );
    // SAFETY: AVX-512F + FMA verified and slice lengths asserted above.
    unsafe {
        if c == 48 {
            avx512_fused::coarse_heads_all_c_to_8_avx512::<48>(
                len,
                weight_ic_oc8,
                bias8,
                input_lc,
                tss_logits,
                tes_logits,
                ttz_logits,
                split_logits,
                state_logits,
                tss_out,
                tes_out,
                ttz_out,
                split_out,
                state_out,
            );
        } else {
            avx512_fused::coarse_heads_all_c_to_8_avx512::<64>(
                len,
                weight_ic_oc8,
                bias8,
                input_lc,
                tss_logits,
                tes_logits,
                ttz_logits,
                split_logits,
                state_logits,
                tss_out,
                tes_out,
                ttz_out,
                split_out,
                state_out,
            );
        }
    }
    true
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_fine_heads_all_avx512(
    len: usize,
    weight_ic_oc4: &[f32],
    bias4: &[f32; 4],
    input_lc: &[f32],
    tss_logits: &mut [f32],
    tes_logits: &mut [f32],
    split_logits: &mut [f32],
    tss_out: &mut [f32],
    tes_out: &mut [f32],
    split_out: &mut [f32],
) -> bool {
    if !is_avx512_available() {
        return false;
    }
    assert!(weight_ic_oc4.len() >= 32 * 4);
    assert!(input_lc.len() >= len * 32);
    assert!(tss_logits.len() >= len && tes_logits.len() >= len && split_logits.len() >= len);
    assert!(tss_out.len() >= len && tes_out.len() >= len && split_out.len() >= len);
    // SAFETY: AVX-512F + FMA verified and slice lengths asserted above.
    unsafe {
        avx512_fused::fine_heads_logits_sigmoid_32_to_3_avx512(
            len,
            weight_ic_oc4,
            bias4,
            input_lc,
            tss_logits,
            tes_logits,
            split_logits,
            tss_out,
            tes_out,
            split_out,
        );
    }
    true
}

#[cfg(target_arch = "x86_64")]
pub(crate) fn try_fine_heads_sigmoid_avx512(
    len: usize,
    weight_ic_oc4: &[f32],
    bias4: &[f32; 4],
    input_lc: &[f32],
    tss_out: &mut [f32],
    tes_out: &mut [f32],
    split_out: &mut [f32],
) -> bool {
    if !is_avx512_available() {
        return false;
    }
    assert!(weight_ic_oc4.len() >= 32 * 4);
    assert!(input_lc.len() >= len * 32);
    assert!(tss_out.len() >= len && tes_out.len() >= len && split_out.len() >= len);
    // SAFETY: AVX-512F + FMA verified and slice lengths asserted above.
    unsafe {
        avx512_fused::fine_heads_sigmoid_32_to_3_avx512(
            len,
            weight_ic_oc4,
            bias4,
            input_lc,
            tss_out,
            tes_out,
            split_out,
        );
    }
    true
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_fine_forward_avx512(
    net: &BoundaryNet,
    features_24xl: &[f32],
    len: usize,
    film_scale: &[f32; BOUNDARY_FINE_CHANNELS],
    film_shift: &[f32; BOUNDARY_FINE_CHANNELS],
    in_lc: &mut [f32],
    x_slice: &mut [f32],
    y_slice: &mut [f32],
) -> Option<bool> {
    if !is_avx512_available() {
        return None;
    }
    let in_total = NUM_BOUNDARY_CHANNELS * len;
    let total = BOUNDARY_FINE_CHANNELS * len;
    assert!(features_24xl.len() >= in_total);
    assert!(in_lc.len() >= in_total.max(total));
    assert!(x_slice.len() >= total && y_slice.len() >= total);
    assert!(net.fine_stem_weight.len() >= 5 * 24 * 32);
    assert!(net.fine_stem_ln_weight.len() >= 32 && net.fine_stem_ln_bias.len() >= 32);
    for b in &net.fine_blocks {
        assert_eq!(b.channels, 32);
        assert!(b.dw_weight.len() >= 5 * 32 && b.pw_weight.len() >= 32 * 32);
        assert!(b.pw_bias.len() >= 32 && b.ln1_weight.len() >= 32 && b.ln1_bias.len() >= 32);
        assert!(b.ln2_weight.len() >= 32 && b.ln2_bias.len() >= 32);
    }
    // SAFETY: AVX-512F + FMA verified at runtime and all tensor/slice lengths asserted above.
    Some(unsafe {
        avx512_fused::fine_forward_avx512(
            net,
            features_24xl,
            len,
            film_scale,
            film_shift,
            in_lc,
            x_slice,
            y_slice,
        )
    })
}

#[cfg(not(target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_coarse_forward_avx512(
    _net: &crate::nn::boundary_net::BoundaryNet,
    _features_24xl: &[f32],
    _len: usize,
    _in_lc: &mut [f32],
    _x_slice: &mut [f32],
    _y_slice: &mut [f32],
    _skip_slice: &mut [f32],
    _fused_lc: &mut [f32],
) -> bool {
    false
}

#[cfg(not(target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_coarse_heads_probs_avx512(
    _len: usize,
    _weight_ic_oc8: &[f32],
    _bias8: &[f32; 8],
    _input_lc: &[f32],
    _tss_out: &mut [f32],
    _tes_out: &mut [f32],
    _ttz_out: &mut [f32],
    _split_out: &mut [f32],
    _state_out: &mut [[f32; 4]],
) -> bool {
    false
}

#[cfg(not(target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_coarse_heads_all_avx512(
    _len: usize,
    _weight_ic_oc8: &[f32],
    _bias8: &[f32; 8],
    _input_lc: &[f32],
    _tss_logits: &mut [f32],
    _tes_logits: &mut [f32],
    _ttz_logits: &mut [f32],
    _split_logits: &mut [f32],
    _state_logits: &mut [f32],
    _tss_out: &mut [f32],
    _tes_out: &mut [f32],
    _ttz_out: &mut [f32],
    _split_out: &mut [f32],
    _state_out: &mut [[f32; 4]],
) -> bool {
    false
}

#[cfg(not(target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_fine_heads_all_avx512(
    _len: usize,
    _weight_ic_oc4: &[f32],
    _bias4: &[f32; 4],
    _input_lc: &[f32],
    _tss_logits: &mut [f32],
    _tes_logits: &mut [f32],
    _split_logits: &mut [f32],
    _tss_out: &mut [f32],
    _tes_out: &mut [f32],
    _split_out: &mut [f32],
) -> bool {
    false
}

#[cfg(not(target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_fine_heads_sigmoid_avx512(
    _len: usize,
    _weight_ic_oc4: &[f32],
    _bias4: &[f32; 4],
    _input_lc: &[f32],
    _tss_out: &mut [f32],
    _tes_out: &mut [f32],
    _split_out: &mut [f32],
) -> bool {
    false
}

#[cfg(not(target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_fine_forward_avx512(
    _net: &crate::nn::boundary_net::BoundaryNet,
    _features_24xl: &[f32],
    _len: usize,
    _film_scale: &[f32; crate::nn::boundary_net::BOUNDARY_FINE_CHANNELS],
    _film_shift: &[f32; crate::nn::boundary_net::BOUNDARY_FINE_CHANNELS],
    _in_lc: &mut [f32],
    _x_slice: &mut [f32],
    _y_slice: &mut [f32],
) -> Option<bool> {
    None
}
