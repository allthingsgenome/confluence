//! Ensemble of 99-dim + 115-dim bounded residual MLPs on PathScorerNet.
//! Weights are stored in `weights/residual_cal.bin` (`CFRC` v1) and materialized once into
//! a `OnceLock<ResidualCalWeights>` for zero heap allocations per candidate in steady state.

use std::sync::OnceLock;

use rayon::prelude::*;

use crate::nn::layers::pack_linear_16;
use crate::nn::simd;
use crate::nn::PATH_GLOBAL_DIM_FULL;
use crate::types::{CandidateTranscript, PATH_TOKEN_DIM};

const FEAT_99: usize = 99;
const FEAT_115: usize = 115;
const H_ME_99: usize = 128;
const H_SE_99: usize = 64;
const H_ME_115: usize = 144;
const H_SE_115: usize = 80;
const N_ME_99: usize = 4;
const N_SE_99: usize = 3;
const N_ME_115: usize = 4;
const N_SE_115: usize = 4;

const RESIDUAL_SCALE: f32 = 0.9000;
const ME_LOGIT_OFFSET: f32 = 0.6500;
const SE_LOGIT_OFFSET: f32 = -0.0500;

const CFRC_MAGIC: [u8; 4] = *b"CFRC";
const CFRC_VERSION: u16 = 1;
const CFRC_HEADER_LEN: usize = 12;

const fn ensemble_f32_count(d: usize, h: usize, n: usize) -> usize {
    2 * d + n * (h * d + h + h * h + h + h + 1)
}

const TOTAL_RESIDUAL_F32: usize = ensemble_f32_count(FEAT_99, H_ME_99, N_ME_99)
    + ensemble_f32_count(FEAT_99, H_SE_99, N_SE_99)
    + ensemble_f32_count(FEAT_115, H_ME_115, N_ME_115)
    + ensemble_f32_count(FEAT_115, H_SE_115, N_SE_115);

static EMBEDDED_RESIDUAL_CAL_BYTES: &[u8] = include_bytes!("../../weights/residual_cal.bin");

struct ResMlpMember<const D: usize, const H: usize> {
    w1: Box<[f32]>,
    w1_packed: Box<[f32]>,
    b1: [f32; H],
    w2: Box<[f32]>,
    w2_packed: Box<[f32]>,
    b2: [f32; H],
    w3: [f32; H],
    b3: f32,
}

struct ResMlpEnsemble<const D: usize, const H: usize, const N: usize> {
    mu: [f32; D],
    inv_sd: [f32; D],
    members: [ResMlpMember<D, H>; N],
    bound: f32,
    residual: bool,
}

struct ResidualCalWeights {
    me_99: ResMlpEnsemble<FEAT_99, H_ME_99, N_ME_99>,
    se_99: ResMlpEnsemble<FEAT_99, H_SE_99, N_SE_99>,
    me_115: ResMlpEnsemble<FEAT_115, H_ME_115, N_ME_115>,
    se_115: ResMlpEnsemble<FEAT_115, H_SE_115, N_SE_115>,
}

struct F32Cursor<'a> {
    chunks: &'a [[u8; 4]],
    pos: usize,
}

impl<'a> F32Cursor<'a> {
    fn take_f32(&mut self) -> Result<f32, String> {
        if self.pos >= self.chunks.len() {
            return Err(format!("CFRC payload truncated at f32 index {}", self.pos));
        }
        let v = f32::from_le_bytes(self.chunks[self.pos]);
        self.pos += 1;
        Ok(v)
    }

    fn take_array<const N: usize>(&mut self) -> Result<[f32; N], String> {
        if self.pos + N > self.chunks.len() {
            return Err(format!(
                "CFRC payload truncated: needed {} f32s at {}, total {}",
                N,
                self.pos,
                self.chunks.len()
            ));
        }
        let mut arr = [0.0_f32; N];
        for (dst, ch) in arr.iter_mut().zip(&self.chunks[self.pos..self.pos + N]) {
            *dst = f32::from_le_bytes(*ch);
        }
        self.pos += N;
        Ok(arr)
    }

    fn take_boxed_slice(&mut self, len: usize) -> Result<Box<[f32]>, String> {
        if self.pos + len > self.chunks.len() {
            return Err(format!(
                "CFRC payload truncated: needed {} f32s at {}, total {}",
                len,
                self.pos,
                self.chunks.len()
            ));
        }
        let mut v = Vec::with_capacity(len);
        for ch in &self.chunks[self.pos..self.pos + len] {
            v.push(f32::from_le_bytes(*ch));
        }
        self.pos += len;
        Ok(v.into_boxed_slice())
    }
}

impl<const D: usize, const H: usize, const N: usize> ResMlpEnsemble<D, H, N> {
    fn read(cur: &mut F32Cursor<'_>, bound: f32, residual: bool) -> Result<Self, String> {
        let mu = cur.take_array::<D>()?;
        let inv_sd = cur.take_array::<D>()?;
        let mut members_vec = Vec::with_capacity(N);
        for _ in 0..N {
            let w1 = cur.take_boxed_slice(H * D)?;
            let w1_packed = pack_linear_16(&w1, D, H).into_boxed_slice();
            let b1 = cur.take_array::<H>()?;
            let w2 = cur.take_boxed_slice(H * H)?;
            let w2_packed = pack_linear_16(&w2, H, H).into_boxed_slice();
            let b2 = cur.take_array::<H>()?;
            let w3 = cur.take_array::<H>()?;
            let b3 = cur.take_f32()?;
            members_vec.push(ResMlpMember {
                w1,
                w1_packed,
                b1,
                w2,
                w2_packed,
                b2,
                w3,
                b3,
            });
        }
        let members: [ResMlpMember<D, H>; N] = members_vec
            .try_into()
            .map_err(|_| "CFRC member count mismatch".to_string())?;
        Ok(Self {
            mu,
            inv_sd,
            members,
            bound,
            residual,
        })
    }

    #[cfg(test)]
    fn eval_mean(&self, x: &[f32; D]) -> f32 {
        let mut s = 0.0_f32;
        for m in &self.members {
            s += eval_mlp(&self.mu, &self.inv_sd, m, self.bound, self.residual, x);
        }
        s / (self.members.len() as f32)
    }

    /// Evaluates the ensemble on a batch of `n` feature vectors (strided by `in_stride >= D`,
    /// reading the first `D` features of each row) using SIMD register-blocked GEMM + fused SiLU.
    #[allow(clippy::too_many_arguments)]
    fn eval_batch_into(
        &self,
        xs_flat: &[f32],
        in_stride: usize,
        n: usize,
        out: &mut [f32],
        xn_buf: &mut Vec<f32>,
        h1_buf: &mut Vec<f32>,
        h2_buf: &mut Vec<f32>,
    ) {
        debug_assert!(in_stride >= D);
        debug_assert!(xs_flat.len() >= n * in_stride);
        debug_assert!(out.len() >= n);
        if n == 0 {
            return;
        }
        let xn_len = n * D;
        let h_len = n * H;
        xn_buf.resize(xn_len, 0.0);
        h1_buf.resize(h_len, 0.0);
        h2_buf.resize(h_len, 0.0);

        for t in 0..n {
            let src = &xs_flat[t * in_stride..t * in_stride + D];
            let dst = &mut xn_buf[t * D..(t + 1) * D];
            for i in 0..D {
                dst[i] = (src[i] - self.mu[i]) * self.inv_sd[i];
            }
        }

        let xn = &xn_buf[..xn_len];
        let h1 = &mut h1_buf[..h_len];
        let h2 = &mut h2_buf[..h_len];
        out[..n].fill(0.0);

        let use_avx512 = simd::has_avx512f_fma() && H.is_multiple_of(16);
        let inv_bound = 1.0_f32 / self.bound;

        for m in &self.members {
            if use_avx512 {
                simd::linear_packed16_batch_silu_into(D, H, n, &m.w1_packed, &m.b1, xn, h1);
                simd::linear_packed16_batch_silu_into(H, H, n, &m.w2_packed, &m.b2, h1, h2);
            } else {
                simd::linear_batch_into(D, H, n, &m.w1, &m.b1, xn, h1);
                simd::silu_inplace(h1);
                simd::linear_batch_into(H, H, n, &m.w2, &m.b2, h1, h2);
                simd::silu_inplace(h2);
            }
            if self.residual {
                simd::add_inplace(h2, h1);
            }
            for (t, out_t) in out[..n].iter_mut().enumerate() {
                let row = &h2[t * H..(t + 1) * H];
                let raw = m.b3 + simd::dot_f32(&m.w3, row);
                *out_t += self.bound * (raw * inv_bound).tanh();
            }
        }

        let inv_n = 1.0_f32 / (N as f32);
        for v in &mut out[..n] {
            *v *= inv_n;
        }
    }
}

impl ResidualCalWeights {
    fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < CFRC_HEADER_LEN {
            return Err(format!(
                "CFRC archive too short: {} bytes (need at least {})",
                bytes.len(),
                CFRC_HEADER_LEN
            ));
        }
        if bytes[0..4] != CFRC_MAGIC {
            return Err(format!("invalid CFRC magic: {:?}", &bytes[0..4]));
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != CFRC_VERSION {
            return Err(format!("unsupported CFRC version: {version}"));
        }
        let reserved = u16::from_le_bytes([bytes[6], bytes[7]]);
        if reserved != 0 {
            return Err(format!("unexpected CFRC reserved header field: {reserved}"));
        }
        let num_f32 = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        if num_f32 != TOTAL_RESIDUAL_F32 {
            return Err(format!(
                "CFRC f32 count mismatch: expected {TOTAL_RESIDUAL_F32}, got {num_f32}"
            ));
        }
        let expected_bytes = CFRC_HEADER_LEN + TOTAL_RESIDUAL_F32 * 4;
        if bytes.len() != expected_bytes {
            return Err(format!(
                "CFRC byte length mismatch: expected {expected_bytes}, got {}",
                bytes.len()
            ));
        }
        let payload = &bytes[CFRC_HEADER_LEN..];
        let (chunks, rem) = payload.as_chunks::<4>();
        debug_assert!(rem.is_empty());
        let mut cur = F32Cursor { chunks, pos: 0 };

        let me_99 = ResMlpEnsemble::read(&mut cur, 4.5_f32, true)?;
        let se_99 = ResMlpEnsemble::read(&mut cur, 3.5_f32, false)?;
        let me_115 = ResMlpEnsemble::read(&mut cur, 4.5_f32, true)?;
        let se_115 = ResMlpEnsemble::read(&mut cur, 3.5_f32, false)?;
        if cur.pos != TOTAL_RESIDUAL_F32 {
            return Err(format!(
                "CFRC trailing f32s: consumed {}, expected {TOTAL_RESIDUAL_F32}",
                cur.pos
            ));
        }
        Ok(Self {
            me_99,
            se_99,
            me_115,
            se_115,
        })
    }
}

static RESIDUAL_CAL_WEIGHTS: OnceLock<ResidualCalWeights> = OnceLock::new();

fn residual_cal_weights() -> &'static ResidualCalWeights {
    RESIDUAL_CAL_WEIGHTS.get_or_init(|| {
        ResidualCalWeights::from_bytes(EMBEDDED_RESIDUAL_CAL_BYTES)
            .expect("embedded weights/residual_cal.bin must be valid CFRC v1")
    })
}

#[cfg(test)]
#[inline(always)]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[cfg(test)]
fn eval_mlp<const D: usize, const H: usize>(
    mu: &[f32; D],
    inv_sd: &[f32; D],
    w: &ResMlpMember<D, H>,
    bound: f32,
    residual: bool,
    x: &[f32; D],
) -> f32 {
    let mut xn = [0.0_f32; D];
    for i in 0..D {
        xn[i] = (x[i] - mu[i]) * inv_sd[i];
    }
    let mut h1 = [0.0_f32; H];
    for (o, h1_o) in h1.iter_mut().enumerate() {
        let row = &w.w1[o * D..(o + 1) * D];
        let mut acc = w.b1[o];
        for i in 0..D {
            acc += row[i] * xn[i];
        }
        *h1_o = silu(acc);
    }
    let mut out = w.b3;
    for o in 0..H {
        let row = &w.w2[o * H..(o + 1) * H];
        let mut acc = w.b2[o];
        for i in 0..H {
            acc += row[i] * h1[i];
        }
        let act = silu(acc);
        let h2_o = if residual { h1[o] + act } else { act };
        out += w.w3[o] * h2_o;
    }
    bound * (out / bound).tanh()
}

struct ResCalItem {
    pre_idx: usize,
    is_se: bool,
    orig_a: f32,
    fixed_offset: f32,
    feat: [f32; FEAT_115],
}

fn extract_group_items(
    grp: &[usize],
    pre: &[(CandidateTranscript, f32, f32, f32, bool)],
) -> Vec<ResCalItem> {
    let m_grp = grp.len();
    let mut max1 = f32::NEG_INFINITY;
    let mut max2 = f32::NEG_INFINITY;
    let mut max1_pos = 0_usize;
    let mut sum_a = 0.0_f32;
    for (pos, &idx) in grp.iter().enumerate() {
        let a = pre[idx].2;
        sum_a += a;
        if a > max1 {
            max2 = max1;
            max1 = a;
            max1_pos = pos;
        } else if a > max2 {
            max2 = a;
        }
    }
    let mean_a = sum_a / (m_grp as f32);
    let mut sum_exp = 0.0_f32;
    for &idx in grp {
        sum_exp += (pre[idx].2 - max1).clamp(-30.0, 0.0).exp();
    }
    let inv_sum_exp = 1.0_f32 / sum_exp.max(1e-12_f32);
    let ln_m = (m_grp as f32).ln();
    let mut orig_adj = Vec::with_capacity(m_grp);
    for &idx in grp {
        orig_adj.push(pre[idx].2);
    }
    let (med_a, p75_a, adj_ranks) = if m_grp <= 1 {
        (orig_adj[0], orig_adj[0], vec![0.0_f32; m_grp])
    } else {
        let mut sorted_a = orig_adj.clone();
        sorted_a.sort_by(|x, y| x.total_cmp(y));
        let med = if (m_grp & 1) == 1 {
            sorted_a[m_grp / 2]
        } else {
            0.5_f32 * (sorted_a[m_grp / 2 - 1] + sorted_a[m_grp / 2])
        };
        let p75 = sorted_a[(3 * (m_grp - 1)) / 4];
        let mut desc_idx: Vec<usize> = (0..m_grp).collect();
        desc_idx.sort_by(|&i, &j| orig_adj[j].total_cmp(&orig_adj[i]).then_with(|| i.cmp(&j)));
        let mut ranks = vec![0.0_f32; m_grp];
        let denom = (m_grp - 1) as f32;
        for (r, &pos_i) in desc_idx.iter().enumerate() {
            ranks[pos_i] = (r as f32) / denom;
        }
        (med, p75, ranks)
    };

    let mut out = Vec::with_capacity(m_grp);
    for (pos, &idx) in grp.iter().enumerate() {
        let c = &pre[idx].0;
        if c.token_features.is_empty() {
            continue;
        }
        let a = orig_adj[pos];
        let margin_other = if m_grp <= 1 {
            2.0_f32
        } else if pos == max1_pos {
            (a - max2).clamp(-10.0, 10.0)
        } else {
            (a - max1).clamp(-10.0, 10.0)
        };
        let sm_prob = (a - max1).clamp(-30.0, 0.0).exp() * inv_sum_exp;
        let diff_mean = (a - mean_a).clamp(-10.0, 10.0);
        let bgr = if c.locus_bg_ratio.is_finite() {
            c.locus_bg_ratio.max(1.0_f32)
        } else {
            1.0_f32
        };
        let mut feat = [0.0_f32; FEAT_115];
        feat[0] = a;
        feat[1] = bgr.ln();
        feat[2] = a - max1;
        feat[75] = margin_other;
        feat[76] = sm_prob;
        feat[77] = ln_m;
        feat[78] = diff_mean;
        if m_grp > 1 {
            let gf27 = if c.global_features[27].is_finite() {
                c.global_features[27]
            } else {
                0.0_f32
            };
            feat[79] = (a - med_a).clamp(-10.0, 10.0);
            feat[80] = adj_ranks[pos];
            feat[81] = adj_ranks[pos] - gf27;
            feat[82] = (a - p75_a).clamp(-10.0, 10.0);
        }
        for j in 0..PATH_GLOBAL_DIM_FULL {
            let v = c.global_features[j];
            feat[3 + j] = if v.is_finite() { v } else { 0.0_f32 };
        }
        let n_tok_usize = c.token_features.len();
        let n_tok = n_tok_usize as f32;
        let mut tmean = [0.0_f32; PATH_TOKEN_DIM];
        let mut tmax = [f32::NEG_INFINITY; PATH_TOKEN_DIM];
        let mut tmin = [f32::INFINITY; PATH_TOKEN_DIM];
        let mut jmin = [f32::INFINITY; 5];
        for (ei, tok) in c.token_features.iter().enumerate() {
            for j in 0..PATH_TOKEN_DIM {
                let v = if tok[j].is_finite() { tok[j] } else { 0.0_f32 };
                tmean[j] += v;
                if v > tmax[j] {
                    tmax[j] = v;
                }
                if v < tmin[j] {
                    tmin[j] = v;
                }
            }
            if ei + 1 < n_tok_usize {
                for jj in 0..5 {
                    let v = if tok[7 + jj].is_finite() {
                        tok[7 + jj]
                    } else {
                        0.0_f32
                    };
                    if v < jmin[jj] {
                        jmin[jj] = v;
                    }
                }
            }
        }
        for j in 0..PATH_TOKEN_DIM {
            feat[39 + j] = tmean[j] / n_tok;
            feat[51 + j] = tmax[j];
            feat[63 + j] = tmin[j];
        }
        if n_tok_usize >= 2 {
            for jj in 0..5 {
                feat[83 + jj] = if jmin[jj].is_finite() {
                    jmin[jj]
                } else {
                    0.0_f32
                };
            }
        }
        if let (Some(first), Some(last)) = (c.token_features.first(), c.token_features.last()) {
            for j in 0..4 {
                feat[88 + j] = if first[j].is_finite() {
                    first[j]
                } else {
                    0.0_f32
                };
                feat[92 + j] = if last[j].is_finite() {
                    last[j]
                } else {
                    0.0_f32
                };
            }
        }
        feat[96] = n_tok.max(1.0).ln();
        feat[97] = if n_tok_usize == 2 { 1.0 } else { 0.0 };
        feat[98] = if n_tok_usize == 1 { 1.0 } else { 0.0 };
        feat[99] = feat[12] * feat[13];
        feat[100] = feat[12].min(feat[13]);
        feat[101] = feat[88] - feat[92];
        feat[102] = feat[88].min(feat[92]);
        feat[103] = feat[83] / feat[46].max(0.05_f32);
        feat[104] = feat[51] - feat[63];
        feat[105] = feat[35] * feat[9];
        feat[106] = feat[5] * feat[12];
        feat[107] = feat[7] * feat[13];
        feat[108] = feat[75] * feat[76];
        feat[109] = feat[28] * feat[2];
        feat[110] = feat[29] * feat[2];
        feat[111] = feat[7] * feat[9];
        feat[112] = feat[26] * feat[27];
        feat[113] = feat[84] / feat[47].max(0.05_f32);
        feat[114] = feat[87] - feat[50];

        let is_se = c.exons.len() <= 1;
        let n_rna = c.weights_per_sample.len() as f32;
        let dil_scale = ((n_rna - 5.0_f32) / 7.0_f32).clamp(0.0_f32, 1.0_f32);
        let pool_dil_boost = if !is_se {
            let base = if c.samples_active == 1 {
                0.5200_f32
            } else {
                0.2600_f32
            };
            base * dil_scale
        } else {
            0.0_f32
        };
        let mod_boost = if !is_se {
            let b_hlr = if feat[36] > 0.5_f32 {
                0.3000_f32
            } else {
                0.0_f32
            };
            let b_nasc = if feat[20] > 0.5_f32 {
                0.1500_f32 * (1.0_f32 - dil_scale)
            } else {
                0.0_f32
            };
            b_hlr + b_nasc
        } else {
            0.0_f32
        };
        let fixed_offset = if is_se {
            SE_LOGIT_OFFSET
        } else {
            ME_LOGIT_OFFSET + pool_dil_boost + mod_boost
        };

        out.push(ResCalItem {
            pre_idx: idx,
            is_se,
            orig_a: a,
            fixed_offset,
            feat,
        });
    }
    out
}

#[derive(Default)]
struct ResCalChunkScratch {
    flat_115: Vec<f32>,
    xn: Vec<f32>,
    h1: Vec<f32>,
    h2: Vec<f32>,
    s99: Vec<f32>,
    s115: Vec<f32>,
}

fn eval_res_cal_chunk<const H99: usize, const N99: usize, const H115: usize, const N115: usize>(
    chunk: &[ResCalItem],
    ens99: &ResMlpEnsemble<FEAT_99, H99, N99>,
    ens115: &ResMlpEnsemble<FEAT_115, H115, N115>,
    sc: &mut ResCalChunkScratch,
) -> Vec<(usize, f32, f32)> {
    let n = chunk.len();
    sc.flat_115.clear();
    sc.flat_115.reserve(n * FEAT_115);
    for item in chunk {
        sc.flat_115.extend_from_slice(&item.feat);
    }
    sc.s99.resize(n, 0.0);
    sc.s115.resize(n, 0.0);
    ens99.eval_batch_into(
        &sc.flat_115,
        FEAT_115,
        n,
        &mut sc.s99,
        &mut sc.xn,
        &mut sc.h1,
        &mut sc.h2,
    );
    ens115.eval_batch_into(
        &sc.flat_115,
        FEAT_115,
        n,
        &mut sc.s115,
        &mut sc.xn,
        &mut sc.h1,
        &mut sc.h2,
    );
    let mut updates = Vec::with_capacity(n);
    for i in 0..n {
        let delta = (0.7500_f32 * sc.s99[i] + 0.2500_f32 * sc.s115[i]) * RESIDUAL_SCALE
            + chunk[i].fixed_offset;
        let new_logit = (chunk[i].orig_a + delta).clamp(-40.0_f32, 40.0_f32);
        let new_p = 1.0_f32 / (1.0_f32 + (-new_logit).exp());
        updates.push((chunk[i].pre_idx, new_logit, new_p));
    }
    updates
}

pub fn apply_residual_calibration_pre(pre: &mut [(CandidateTranscript, f32, f32, f32, bool)]) {
    if pre.is_empty() {
        return;
    }
    let weights = residual_cal_weights();
    let mut order: Vec<usize> = (0..pre.len()).collect();
    order.sort_by(|&a, &b| {
        let ca = &pre[a].0;
        let cb = &pre[b].0;
        ca.chrom_id
            .cmp(&cb.chrom_id)
            .then_with(|| ca.strand.cmp(&cb.strand))
            .then_with(|| ca.start.cmp(&cb.start))
            .then_with(|| ca.end.cmp(&cb.end))
            .then_with(|| ca.exons.cmp(&cb.exons))
            .then_with(|| a.cmp(&b))
    });

    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut cur: Vec<usize> = Vec::new();
    let mut cur_chrom = usize::MAX;
    let mut cur_strand = crate::types::Strand::Unstranded;
    let mut cur_end = 0_u32;

    for idx in order {
        let c = &pre[idx].0;
        let cs = c.start;
        let ce = c.end.max(cs.saturating_add(1));
        if cur.is_empty() {
            cur_chrom = c.chrom_id;
            cur_strand = c.strand;
            cur_end = ce;
            cur.push(idx);
        } else if c.chrom_id == cur_chrom && c.strand == cur_strand && cs < cur_end {
            cur_end = cur_end.max(ce);
            cur.push(idx);
        } else {
            groups.push(core::mem::take(&mut cur));
            cur_chrom = c.chrom_id;
            cur_strand = c.strand;
            cur_end = ce;
            cur.push(idx);
        }
    }
    if !cur.is_empty() {
        groups.push(cur);
    }

    let extracted_groups: Vec<Vec<ResCalItem>> = if groups.len() >= 128 {
        groups
            .par_iter()
            .map(|grp| extract_group_items(grp, pre))
            .collect()
    } else {
        groups
            .iter()
            .map(|grp| extract_group_items(grp, pre))
            .collect()
    };

    let mut me_items: Vec<ResCalItem> = Vec::new();
    let mut se_items: Vec<ResCalItem> = Vec::new();
    for g_items in extracted_groups {
        for item in g_items {
            if item.is_se {
                se_items.push(item);
            } else {
                me_items.push(item);
            }
        }
    }

    const CHUNK: usize = 64;
    let eval_slice = |items: &[ResCalItem], is_se: bool| -> Vec<(usize, f32, f32)> {
        if items.is_empty() {
            return Vec::new();
        }
        if items.len() >= CHUNK * 2 && rayon::current_num_threads() > 1 {
            let chunks_out: Vec<Vec<(usize, f32, f32)>> = items
                .par_chunks(CHUNK)
                .map_init(ResCalChunkScratch::default, |sc, ch| {
                    if is_se {
                        eval_res_cal_chunk(ch, &weights.se_99, &weights.se_115, sc)
                    } else {
                        eval_res_cal_chunk(ch, &weights.me_99, &weights.me_115, sc)
                    }
                })
                .collect();
            chunks_out.into_iter().flatten().collect()
        } else {
            let mut sc = ResCalChunkScratch::default();
            let mut out = Vec::with_capacity(items.len());
            for ch in items.chunks(CHUNK) {
                let u = if is_se {
                    eval_res_cal_chunk(ch, &weights.se_99, &weights.se_115, &mut sc)
                } else {
                    eval_res_cal_chunk(ch, &weights.me_99, &weights.me_115, &mut sc)
                };
                out.extend(u);
            }
            out
        }
    };

    let (me_updates, se_updates) = if !me_items.is_empty() && !se_items.is_empty() {
        rayon::join(|| eval_slice(&me_items, false), || eval_slice(&se_items, true))
    } else {
        (eval_slice(&me_items, false), eval_slice(&se_items, true))
    };

    for (idx, new_logit, new_p) in me_updates.into_iter().chain(se_updates) {
        pre[idx].2 = new_logit;
        pre[idx].3 = new_p;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_residual_cal_loads_and_is_finite() {
        assert_eq!(TOTAL_RESIDUAL_F32, 364_775);
        assert_eq!(
            EMBEDDED_RESIDUAL_CAL_BYTES.len(),
            CFRC_HEADER_LEN + TOTAL_RESIDUAL_F32 * 4
        );
        let w = residual_cal_weights();
        let check_ensemble = |mu: &[f32], inv_sd: &[f32]| {
            assert!(mu.iter().all(|v| v.is_finite()));
            assert!(inv_sd.iter().all(|v| v.is_finite()));
        };
        check_ensemble(&w.me_99.mu, &w.me_99.inv_sd);
        check_ensemble(&w.se_99.mu, &w.se_99.inv_sd);
        check_ensemble(&w.me_115.mu, &w.me_115.inv_sd);
        check_ensemble(&w.se_115.mu, &w.se_115.inv_sd);

        let x99 = [0.1_f32; FEAT_99];
        let x115 = [0.1_f32; FEAT_115];
        let y99_me = w.me_99.eval_mean(&x99);
        let y99_se = w.se_99.eval_mean(&x99);
        let y115_me = w.me_115.eval_mean(&x115);
        let y115_se = w.se_115.eval_mean(&x115);
        assert!(y99_me.is_finite() && y99_me.abs() <= 4.5);
        assert!(y99_se.is_finite() && y99_se.abs() <= 3.5);
        assert!(y115_me.is_finite() && y115_me.abs() <= 4.5);
        assert!(y115_se.is_finite() && y115_se.abs() <= 3.5);
    }

    #[test]
    fn batched_simd_residual_cal_matches_scalar_reference() {
        let w = residual_cal_weights();
        let n = 19usize;
        let mut flat = vec![0.0_f32; n * FEAT_115];
        for t in 0..n {
            for i in 0..FEAT_115 {
                let v = (((t * 37 + i * 13 + 7) % 97) as f32 - 48.0) * 0.07;
                flat[t * FEAT_115 + i] = v;
            }
        }
        let mut xn = Vec::new();
        let mut h1 = Vec::new();
        let mut h2 = Vec::new();
        let mut out_me99 = vec![0.0_f32; n];
        let mut out_se99 = vec![0.0_f32; n];
        let mut out_me115 = vec![0.0_f32; n];
        let mut out_se115 = vec![0.0_f32; n];
        w.me_99
            .eval_batch_into(&flat, FEAT_115, n, &mut out_me99, &mut xn, &mut h1, &mut h2);
        w.se_99
            .eval_batch_into(&flat, FEAT_115, n, &mut out_se99, &mut xn, &mut h1, &mut h2);
        w.me_115.eval_batch_into(
            &flat,
            FEAT_115,
            n,
            &mut out_me115,
            &mut xn,
            &mut h1,
            &mut h2,
        );
        w.se_115.eval_batch_into(
            &flat,
            FEAT_115,
            n,
            &mut out_se115,
            &mut xn,
            &mut h1,
            &mut h2,
        );

        let mut max_err = 0.0_f32;
        for t in 0..n {
            let mut x99 = [0.0_f32; FEAT_99];
            let mut x115 = [0.0_f32; FEAT_115];
            x99.copy_from_slice(&flat[t * FEAT_115..t * FEAT_115 + FEAT_99]);
            x115.copy_from_slice(&flat[t * FEAT_115..(t + 1) * FEAT_115]);
            max_err = max_err
                .max((out_me99[t] - w.me_99.eval_mean(&x99)).abs())
                .max((out_se99[t] - w.se_99.eval_mean(&x99)).abs())
                .max((out_me115[t] - w.me_115.eval_mean(&x115)).abs())
                .max((out_se115[t] - w.se_115.eval_mean(&x115)).abs());
        }
        assert!(
            max_err < 1e-4,
            "batched residual_cal vs scalar max_err={max_err}"
        );
    }

    #[test]
    fn cfrc_rejects_malformed_archives() {
        assert!(ResidualCalWeights::from_bytes(b"SHORT").is_err());

        let mut bad_magic = EMBEDDED_RESIDUAL_CAL_BYTES[..CFRC_HEADER_LEN].to_vec();
        bad_magic[0] = b'X';
        assert!(ResidualCalWeights::from_bytes(&bad_magic).is_err());

        let mut bad_ver = EMBEDDED_RESIDUAL_CAL_BYTES.to_vec();
        bad_ver[4] = 2;
        assert!(ResidualCalWeights::from_bytes(&bad_ver).is_err());

        let mut bad_count = EMBEDDED_RESIDUAL_CAL_BYTES.to_vec();
        bad_count[8..12].copy_from_slice(&123_u32.to_le_bytes());
        assert!(ResidualCalWeights::from_bytes(&bad_count).is_err());

        let truncated = &EMBEDDED_RESIDUAL_CAL_BYTES[..EMBEDDED_RESIDUAL_CAL_BYTES.len() - 4];
        assert!(ResidualCalWeights::from_bytes(truncated).is_err());

        let mut trailing = EMBEDDED_RESIDUAL_CAL_BYTES.to_vec();
        trailing.extend_from_slice(&[0_u8; 4]);
        assert!(ResidualCalWeights::from_bytes(&trailing).is_err());
    }
}
