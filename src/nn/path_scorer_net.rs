use crate::nn::cflw::{CflwWeights, NnError};
use crate::nn::layers::{silu_inplace, softmax_inplace, LayerNorm, Linear};
use crate::types::PATH_TOKEN_DIM;
use std::cell::RefCell;
use std::sync::OnceLock;

pub const SCORER_D_MODEL: usize = 64;
pub const SCORER_N_HEADS: usize = 4;
pub const SCORER_D_HEAD: usize = 16;
pub const SCORER_D_FF: usize = 128;
pub const SCORER_MLP_DIM: usize = 128;
pub const SCORER_SE_HEAD_HIDDEN: usize = 64;
pub const SCORER_MV_PROJ_DIM: usize = 32;
pub const SCORER_MULTIVIEW_POOL_DIM: usize = SCORER_D_MODEL + 3 * SCORER_MV_PROJ_DIM + 20;
pub const LOCUS_N_HEADS: usize = 4;
pub const LOCUS_D_FF: usize = 256;
pub const LOCUS_MAX_KEYS: usize = 128;
pub const LOCUS_COMP_FEAT_DIM: usize = 6;
pub const LOCUS_COMP_IN_DIM: usize = SCORER_MLP_DIM + LOCUS_COMP_FEAT_DIM;
pub const LOCUS_COMP_ME_HIDDEN: usize = 64;
pub const LOCUS_COMP_SE_HIDDEN: usize = 32;
pub const LOCUS_COMP_BOUND: f32 = 4.0;
pub const PATH_GLOBAL_DIM_BASE: usize = 22;
pub const PATH_GLOBAL_DIM_LOCUS: usize = 29;
pub const PATH_GLOBAL_DIM_FULL: usize = 36;
pub const PATH_GLOBAL_DIM_EXTENDED: usize = 48;
pub const PAIR_REL_DIM: usize = 4;
pub const SCORER_PE_BASE: f64 = 10000.0;
pub const MIN_TEMPERATURE: f32 = 1e-3;

const MAX_LAYER_D_MODEL: usize = 128;
const MAX_LAYER_D_FF: usize = 256;
const PE_LUT_LEN: usize = 128;

#[derive(Default)]
struct ScorerWorkspace {
    h: Vec<f32>,
    attn_logits: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_concat: Vec<f32>,
    scores: Vec<f32>,
}

thread_local! {
    static SCORER_WS: RefCell<ScorerWorkspace> = RefCell::new(ScorerWorkspace::default());
}

fn pe_lut() -> &'static [[f32; SCORER_D_MODEL]; PE_LUT_LEN] {
    static LUT: OnceLock<[[f32; SCORER_D_MODEL]; PE_LUT_LEN]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut arr = [[0.0_f32; SCORER_D_MODEL]; PE_LUT_LEN];
        let d_f = SCORER_D_MODEL as f64;
        let half_d = SCORER_D_MODEL / 2;
        for (pos, row) in arr.iter_mut().enumerate() {
            let pos_f = pos as f64;
            for i in 0..half_d {
                let exponent = ((2 * i) as f64) / d_f;
                let div_term = SCORER_PE_BASE.powf(exponent);
                let angle = pos_f / div_term;
                row[2 * i] = angle.sin() as f32;
                row[2 * i + 1] = angle.cos() as f32;
            }
        }
        arr
    })
}

#[derive(Clone, Debug)]
struct TransformerEncoderLayer {
    d_model: usize,
    n_heads: usize,
    d_head: usize,
    d_ff: usize,
    ln1: LayerNorm,
    qkv: Linear,
    pair_bias: Option<Linear>,
    out_proj: Linear,
    ln2: LayerNorm,
    ff1: Linear,
    ff2: Linear,
}

impl TransformerEncoderLayer {
    fn from_cflw(
        w: &CflwWeights,
        prefix: &str,
        d_model: usize,
        n_heads: usize,
        d_ff: usize,
    ) -> Result<Self, NnError> {
        if n_heads == 0 || !d_model.is_multiple_of(n_heads) {
            return Err(NnError::InvalidConfig(format!(
                "TransformerEncoderLayer '{prefix}': d_model={d_model} not divisible by n_heads={n_heads}"
            )));
        }
        if d_model > MAX_LAYER_D_MODEL || d_ff > MAX_LAYER_D_FF {
            return Err(NnError::InvalidConfig(format!(
                "TransformerEncoderLayer '{prefix}': unsupported dims d_model={d_model}, d_ff={d_ff}"
            )));
        }
        let d_head = d_model / n_heads;
        let pb_weight_name = format!("{prefix}.pair_bias.weight");
        let pair_bias = if w.tensors.contains_key(&pb_weight_name) {
            Some(Linear::from_cflw_no_bias(
                w,
                &format!("{prefix}.pair_bias"),
                PAIR_REL_DIM,
                n_heads,
            )?)
        } else {
            None
        };
        Ok(Self {
            d_model,
            n_heads,
            d_head,
            d_ff,
            ln1: LayerNorm::from_cflw(w, &format!("{prefix}.ln1"), d_model)?,
            qkv: Linear::from_cflw(w, &format!("{prefix}.qkv"), d_model, 3 * d_model)?,
            pair_bias,
            out_proj: Linear::from_cflw(w, &format!("{prefix}.out_proj"), d_model, d_model)?,
            ln2: LayerNorm::from_cflw(w, &format!("{prefix}.ln2"), d_model)?,
            ff1: Linear::from_cflw(w, &format!("{prefix}.ff1"), d_model, d_ff)?,
            ff2: Linear::from_cflw(w, &format!("{prefix}.ff2"), d_ff, d_model)?,
        })
    }

    fn forward_inplace_with_ws(
        &self,
        x: &mut [f32],
        seq_len: usize,
        pair_rel: Option<&[[f32; PAIR_REL_DIM]]>,
        ws: &mut ScorerWorkspace,
    ) {
        if seq_len == 0 {
            return;
        }
        let d = self.d_model;
        let scale = 1.0_f32 / (self.d_head as f32).sqrt();
        assert_eq!(x.len(), seq_len * d);
        if let Some(pr) = pair_rel {
            assert_eq!(pr.len(), seq_len * seq_len);
        }

        // 1. Pre-LN Multi-Head Self-Attention
        if seq_len == 1 {
            // Single token/candidate: attention weight is identically 1.0 * v.
            let mut normed_buf = [0.0_f32; MAX_LAYER_D_MODEL];
            let mut qkv_buf = [0.0_f32; 3 * MAX_LAYER_D_MODEL];
            let normed = &mut normed_buf[..d];
            let qkv_out = &mut qkv_buf[..3 * d];
            self.ln1.forward_into(&x[..d], normed);
            self.qkv.forward_into(normed, qkv_out);
            let mut attn_one = [0.0_f32; MAX_LAYER_D_MODEL];
            attn_one[..d].copy_from_slice(&qkv_out[2 * d..3 * d]);
            self.finish_attn_and_ffn(x, &attn_one[..d], 1);
            return;
        }

        if ws.attn_concat.len() < seq_len * d {
            ws.attn_concat.resize(seq_len * d, 0.0);
        }
        if ws.scores.len() < seq_len {
            ws.scores.resize(seq_len, 0.0);
        }
        let attn_concat = &mut ws.attn_concat[..seq_len * d];
        let scores = &mut ws.scores[..seq_len];

        thread_local! {
            static QKV_SEQ_WS: std::cell::RefCell<(Vec<f32>, Vec<f32>)> =
                const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
        }
        QKV_SEQ_WS.with(|cell| {
            let mut b = cell.borrow_mut();
            let n_in = seq_len * d;
            let n_qkv = seq_len * 3 * d;
            if b.0.len() < n_in {
                b.0.resize(n_in, 0.0);
            }
            if b.1.len() < n_qkv {
                b.1.resize(n_qkv, 0.0);
            }
            let (ref mut normed_seq, ref mut qkv_seq) = *b;
            self.ln1
                .forward_batch_into(&x[..n_in], seq_len, &mut normed_seq[..n_in]);
            self.qkv
                .forward_batch_into(&normed_seq[..n_in], seq_len, &mut qkv_seq[..n_qkv]);

            crate::nn::simd::mha_attend_head16_strided_into(
                seq_len,
                seq_len,
                d,
                self.n_heads,
                scale,
                &qkv_seq[..n_qkv],
                3 * d,
                &qkv_seq[d..n_qkv],
                3 * d,
                &qkv_seq[2 * d..n_qkv],
                3 * d,
                self.pair_bias.as_ref().map(|pb| pb.weight.as_slice()),
                pair_rel,
                attn_concat,
                scores,
            );
        });

        self.finish_attn_and_ffn(x, attn_concat, seq_len);
    }

    #[cfg(test)]
    fn forward_inplace(&self, x: &mut [f32], seq_len: usize) {
        self.forward_inplace_with_pair_rel(x, seq_len, None);
    }

    fn forward_inplace_with_pair_rel(
        &self,
        x: &mut [f32],
        seq_len: usize,
        pair_rel: Option<&[[f32; PAIR_REL_DIM]]>,
    ) {
        SCORER_WS.with(|cell| {
            let mut ws = cell.borrow_mut();
            self.forward_inplace_with_ws(x, seq_len, pair_rel, &mut ws);
        });
    }

    /// Bounded `O(m * key_indices.len())` Pre-LN Transformer pass where all `m` queries
    /// attend over `key_indices` (used for pathological mega-loci with `m > LOCUS_MAX_KEYS`).
    fn forward_with_key_subset_inplace(
        &self,
        x: &mut [f32],
        m: usize,
        key_indices: &[usize],
        pair_rel: Option<&[[f32; PAIR_REL_DIM]]>,
    ) {
        if m == 0 || key_indices.is_empty() {
            return;
        }
        let d = self.d_model;
        let k_len = key_indices.len();
        let scale = 1.0_f32 / (self.d_head as f32).sqrt();
        assert_eq!(x.len(), m * d);
        if let Some(pr) = pair_rel {
            assert_eq!(pr.len(), m * k_len);
        }

        SCORER_WS.with(|cell| {
            let mut ws = cell.borrow_mut();
            if ws.q.len() < m * 3 * d {
                ws.q.resize(m * 3 * d, 0.0);
            }
            if ws.k.len() < k_len * 3 * d {
                ws.k.resize(k_len * 3 * d, 0.0);
            }
            if ws.v.len() < m * d {
                ws.v.resize(m * d, 0.0);
            }
            if ws.attn_concat.len() < m * d {
                ws.attn_concat.resize(m * d, 0.0);
            }
            if ws.scores.len() < k_len {
                ws.scores.resize(k_len, 0.0);
            }

            let ScorerWorkspace {
                q: ref mut qkv_all,
                k: ref mut kv_sub,
                v: ref mut normed_all,
                attn_concat: ref mut ac_buf,
                scores: ref mut sc_buf,
                ..
            } = *ws;
            let qkv_q = &mut qkv_all[..m * 3 * d];
            let qkv_k = &mut kv_sub[..k_len * 3 * d];
            let normed = &mut normed_all[..m * d];
            let attn_concat = &mut ac_buf[..m * d];
            let scores = &mut sc_buf[..k_len];

            self.ln1.forward_batch_into(&x[..m * d], m, normed);
            self.qkv.forward_batch_into(normed, m, qkv_q);
            for (kj, &idx) in key_indices.iter().enumerate() {
                qkv_k[kj * 3 * d..(kj + 1) * 3 * d]
                    .copy_from_slice(&qkv_q[idx * 3 * d..(idx + 1) * 3 * d]);
            }

            crate::nn::simd::mha_attend_head16_strided_into(
                m,
                k_len,
                d,
                self.n_heads,
                scale,
                qkv_q,
                3 * d,
                &qkv_k[d..],
                3 * d,
                &qkv_k[2 * d..],
                3 * d,
                self.pair_bias.as_ref().map(|pb| pb.weight.as_slice()),
                pair_rel,
                attn_concat,
                scores,
            );

            self.finish_attn_and_ffn(x, attn_concat, m);
        });
    }

    fn finish_attn_and_ffn(&self, x: &mut [f32], attn_concat: &[f32], seq_len: usize) {
        let d = self.d_model;
        if seq_len == 1 {
            let mut proj_buf = [0.0_f32; MAX_LAYER_D_MODEL];
            let mut normed_buf = [0.0_f32; MAX_LAYER_D_MODEL];
            let mut ff_hidden_buf = [0.0_f32; MAX_LAYER_D_FF];
            let mut ff_out_buf = [0.0_f32; MAX_LAYER_D_MODEL];

            let proj = &mut proj_buf[..d];
            let normed = &mut normed_buf[..d];
            let ff_hidden = &mut ff_hidden_buf[..self.d_ff];
            let ff_out = &mut ff_out_buf[..d];

            self.out_proj.forward_into(&attn_concat[..d], proj);
            for (dst, &p) in x[..d].iter_mut().zip(proj.iter()) {
                *dst += p;
            }
            self.ln2.forward_into(&x[..d], normed);
            self.ff1.forward_into(normed, ff_hidden);
            silu_inplace(ff_hidden);
            self.ff2.forward_into(ff_hidden, ff_out);
            for (dst, &f) in x[..d].iter_mut().zip(ff_out.iter()) {
                *dst += f;
            }
            return;
        }

        thread_local! {
            static FFN_SEQ_WS: std::cell::RefCell<(Vec<f32>, Vec<f32>)> =
                const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
        }
        FFN_SEQ_WS.with(|cell| {
            let mut b = cell.borrow_mut();
            let n_d = seq_len * d;
            let n_ff = seq_len * self.d_ff;
            if b.0.len() < n_d {
                b.0.resize(n_d, 0.0);
            }
            if b.1.len() < n_ff {
                b.1.resize(n_ff, 0.0);
            }
            let (ref mut normed_seq, ref mut ff_seq) = *b;

            self.out_proj
                .forward_batch_add_into(&attn_concat[..n_d], seq_len, &mut x[..n_d]);

            self.ln2
                .forward_batch_into(&x[..n_d], seq_len, &mut normed_seq[..n_d]);
            self.ff1
                .forward_batch_silu_into(&normed_seq[..n_d], seq_len, &mut ff_seq[..n_ff]);
            self.ff2
                .forward_batch_add_into(&ff_seq[..n_ff], seq_len, &mut x[..n_d]);
        });
    }
}

#[derive(Clone, Debug)]
struct ResMlpBlock {
    ln1: LayerNorm,
    fc1: Linear,
    ln2: LayerNorm,
    fc2: Linear,
}

impl ResMlpBlock {
    fn from_cflw(w: &CflwWeights, prefix: &str) -> Result<Self, NnError> {
        let d = SCORER_MLP_DIM;
        Ok(Self {
            ln1: LayerNorm::from_cflw(w, &format!("{prefix}.ln1"), d)?,
            fc1: Linear::from_cflw(w, &format!("{prefix}.fc1"), d, d)?,
            ln2: LayerNorm::from_cflw(w, &format!("{prefix}.ln2"), d)?,
            fc2: Linear::from_cflw(w, &format!("{prefix}.fc2"), d, d)?,
        })
    }

    #[inline]
    fn apply(&self, x: &mut [f32; SCORER_MLP_DIM]) {
        let mut h = [0.0_f32; SCORER_MLP_DIM];
        let mut tmp = [0.0_f32; SCORER_MLP_DIM];
        // silu(ln1(x))
        self.ln1.forward_into(x, &mut h);
        silu_inplace(&mut h);
        // silu(ln2(fc1(...)))
        self.fc1.forward_into(&h, &mut tmp);
        self.ln2.forward_inplace(&mut tmp);
        silu_inplace(&mut tmp);
        // fc2(...)
        self.fc2.forward_into(&tmp, &mut h);
        for (dst, &r) in x.iter_mut().zip(h.iter()) {
            *dst += r;
        }
    }

    fn apply_batch(&self, x: &mut [f32], m: usize, h_buf: &mut [f32], tmp_buf: &mut [f32]) {
        if m == 1 {
            let arr: &mut [f32; SCORER_MLP_DIM] = (&mut x[..SCORER_MLP_DIM]).try_into().unwrap();
            self.apply(arr);
            return;
        }
        let n = m * SCORER_MLP_DIM;
        self.ln1
            .forward_batch_silu_into(&x[..n], m, &mut h_buf[..n]);
        self.fc1
            .forward_batch_into(&h_buf[..n], m, &mut tmp_buf[..n]);
        self.ln2.forward_batch_silu_inplace(&mut tmp_buf[..n], m);
        self.fc2
            .forward_batch_add_into(&tmp_buf[..n], m, &mut x[..n]);
    }
}

#[derive(Clone, Debug)]
struct SeHead {
    ln: LayerNorm,
    fc1: Linear,
    out: Linear,
}

impl SeHead {
    fn from_cflw(w: &CflwWeights, prefix: &str) -> Result<Self, NnError> {
        Ok(Self {
            ln: LayerNorm::from_cflw(w, &format!("{prefix}.ln"), SCORER_MLP_DIM)?,
            fc1: Linear::from_cflw(
                w,
                &format!("{prefix}.fc1"),
                SCORER_MLP_DIM,
                SCORER_SE_HEAD_HIDDEN,
            )?,
            out: Linear::from_cflw(w, &format!("{prefix}.out"), SCORER_SE_HEAD_HIDDEN, 1)?,
        })
    }

    #[inline]
    fn forward(&self, emb: &[f32]) -> f32 {
        let mut normed = [0.0_f32; SCORER_MLP_DIM];
        let mut hidden = [0.0_f32; SCORER_SE_HEAD_HIDDEN];
        let mut out = [0.0_f32; 1];
        self.ln.forward_into(emb, &mut normed);
        self.fc1.forward_into(&normed, &mut hidden);
        silu_inplace(&mut hidden);
        self.out.forward_into(&hidden, &mut out);
        out[0]
    }

    fn forward_batch_into(&self, embs: &[f32], n: usize, out: &mut [f32]) {
        if n == 0 {
            return;
        }
        if n == 1 {
            out[0] = self.forward(&embs[..SCORER_MLP_DIM]);
            return;
        }
        let mut normed = vec![0.0_f32; n * SCORER_MLP_DIM];
        let mut hidden = vec![0.0_f32; n * SCORER_SE_HEAD_HIDDEN];
        self.ln
            .forward_batch_into(&embs[..n * SCORER_MLP_DIM], n, &mut normed);
        self.fc1.forward_batch_silu_into(&normed, n, &mut hidden);
        self.out.forward_batch_into(&hidden, n, &mut out[..n]);
    }
}

#[derive(Clone, Debug)]
struct MultiViewPool {
    junc_proj: Linear,
    first_proj: Linear,
    last_proj: Linear,
}

impl MultiViewPool {
    fn from_cflw(w: &CflwWeights) -> Result<Self, NnError> {
        Ok(Self {
            junc_proj: Linear::from_cflw(w, "pool.junc_proj", SCORER_D_MODEL, SCORER_MV_PROJ_DIM)?,
            first_proj: Linear::from_cflw(
                w,
                "pool.first_proj",
                SCORER_D_MODEL,
                SCORER_MV_PROJ_DIM,
            )?,
            last_proj: Linear::from_cflw(w, "pool.last_proj", SCORER_D_MODEL, SCORER_MV_PROJ_DIM)?,
        })
    }
}

#[derive(Clone, Debug)]
struct LocusCompHead {
    ln: LayerNorm,
    fc1: Linear,
    out: Linear,
    post_bias: f32,
}

impl LocusCompHead {
    fn from_cflw(w: &CflwWeights, prefix: &str, hidden_dim: usize) -> Result<Self, NnError> {
        let post_bias_key = format!("{prefix}.post_bias");
        let post_bias = if w.tensors.contains_key(&post_bias_key) {
            w.get_scalar(&post_bias_key)?
        } else {
            0.0
        };
        Ok(Self {
            ln: LayerNorm::from_cflw(w, &format!("{prefix}.ln"), LOCUS_COMP_IN_DIM)?,
            fc1: Linear::from_cflw(w, &format!("{prefix}.fc1"), LOCUS_COMP_IN_DIM, hidden_dim)?,
            out: Linear::from_cflw(w, &format!("{prefix}.out"), hidden_dim, 1)?,
            post_bias,
        })
    }

    #[inline]
    fn forward(&self, comp_in: &[f32; LOCUS_COMP_IN_DIM]) -> f32 {
        let mut normed = [0.0_f32; LOCUS_COMP_IN_DIM];
        let mut hidden_buf = [0.0_f32; LOCUS_COMP_ME_HIDDEN];
        let hidden = &mut hidden_buf[..self.fc1.out_dim];
        let mut out = [0.0_f32; 1];
        self.ln.forward_into(comp_in, &mut normed);
        self.fc1.forward_into(&normed, hidden);
        silu_inplace(hidden);
        self.out.forward_into(hidden, &mut out);
        LOCUS_COMP_BOUND * (out[0] / LOCUS_COMP_BOUND).tanh() + self.post_bias
    }
}

/// Fill direct raw token summary views into `dst[0..20]` for multi-view pooling:
/// `[junc_min_raw(5), junc_mean_raw(5), exon_min_raw(4), exon_max_raw(4), ln(K), is_2ex]`.
#[inline]
fn fill_multiview_raw_summary(flat_tokens: &[f32], seq_len: usize, dst: &mut [f32]) {
    debug_assert_eq!(dst.len(), 20);
    if seq_len == 0 {
        dst.fill(0.0);
        return;
    }

    let mut e_min = [f32::INFINITY; 4];
    let mut e_max = [f32::NEG_INFINITY; 4];
    for pos in 0..seq_len {
        let tok = &flat_tokens[pos * PATH_TOKEN_DIM..(pos + 1) * PATH_TOKEN_DIM];
        for j in 0..4 {
            let v = tok[j];
            if v < e_min[j] {
                e_min[j] = v;
            }
            if v > e_max[j] {
                e_max[j] = v;
            }
        }
    }

    if seq_len >= 2 {
        let n_int = seq_len - 1;
        let mut j_min = [f32::INFINITY; 5];
        let mut j_sum = [0.0_f32; 5];
        for pos in 0..n_int {
            let tok = &flat_tokens[pos * PATH_TOKEN_DIM..(pos + 1) * PATH_TOKEN_DIM];
            for j in 0..5 {
                let v = tok[7 + j];
                if v < j_min[j] {
                    j_min[j] = v;
                }
                j_sum[j] += v;
            }
        }
        let inv_n_int = 1.0_f32 / (n_int as f32);
        for j in 0..5 {
            dst[j] = j_min[j];
            dst[5 + j] = j_sum[j] * inv_n_int;
        }
    } else {
        dst[0..10].fill(0.0);
    }

    dst[10..14].copy_from_slice(&e_min);
    dst[14..18].copy_from_slice(&e_max);
    dst[18] = (seq_len as f32).ln();
    dst[19] = if seq_len == 2 { 1.0 } else { 0.0 };
}

/// Pure-Rust calibrated exon-chain & locus-level cross-candidate transcript scorer.
///
/// Architecture contract (must match `training/models.py` bit-for-bit):
/// - Token stem: `tok_proj(12 -> 64)` -> `tok_ln(64)` -> `SiLU` + sinusoidal PE (`base=10000.0`,
///   interleaved `pe[2*i] = sin(pos / 10000^(2*i/64))`, `pe[2*i+1] = cos(...)`)
/// - 2-layer Pre-LN Transformer encoder (`d_model=64, n_heads=4, d_head=16, d_ff=128`, `SiLU`)
/// - Exon/junction pooling:
///   - Standard: attention pooling (`pool.attn(64 -> 1)` -> `64`)
///   - Unified multi-view (`has_multiview_pool()`): `concat[attn_pool(64), junc_min_h(32),
///     first_h(32), last_h(32), junc_min_raw(5), junc_mean_raw(5), exon_min_raw(4),
///     exon_max_raw(4), ln(K), is_2ex]` (`180`)
/// - Fusion: `concat[path_embed(64 or 180), global(22, 29, 36, or 48)]` -> `mlp_in` -> `mlp_in_ln(128)` -> `SiLU`
/// - 2x `ResMlpBlock`: `x + fc2(silu(ln2(fc1(silu(ln1(x))))))`
/// - Stacked locus Set-Transformer `locus_enc.0..L` (`d_model=128, n_heads=4, d_ff=256`, no PE, unmasked),
///   each with optional pairwise structural attention bias `locus_enc.<i>.pair_bias.weight [4, 4]`
/// - Multi-exon head: `head(128 -> 1)` and optional single-exon head (`K <= 1`):
///   `se_head.{ln(128) -> fc1(128->64) -> SiLU -> out(64->1)}`
/// - Optional end-to-end residual locus-relative competition (`comp_head` / `se_comp_head`)
///   over `[h_locus(128), c_locus(6)]` with bounded `4*tanh` refinement + linear `post_bias`
#[derive(Clone, Debug)]
pub struct PathScorerNet {
    tok_proj: Linear,
    tok_ln: LayerNorm,
    enc: [TransformerEncoderLayer; 2],
    pool_attn: Linear,
    multiview_pool: Option<MultiViewPool>,
    global_dim: usize,
    mlp_in: Linear,
    mlp_in_ln: LayerNorm,
    res: [ResMlpBlock; 2],
    locus_enc: Vec<TransformerEncoderLayer>,
    head: Linear,
    temperature: f32,
    se_head: Option<SeHead>,
    se_temperature: f32,
    comp_head: Option<LocusCompHead>,
    se_comp_head: Option<LocusCompHead>,
}

impl PathScorerNet {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, NnError> {
        let cflw = CflwWeights::from_bytes(bytes)?;
        Self::from_cflw(&cflw)
    }

    pub fn from_cflw(w: &CflwWeights) -> Result<Self, NnError> {
        let d = SCORER_D_MODEL;
        let mlp_d = SCORER_MLP_DIM;

        let has_mv = w.tensors.contains_key("pool.junc_proj.weight");
        let multiview_pool = if has_mv {
            Some(MultiViewPool::from_cflw(w)?)
        } else {
            None
        };
        let pool_dim = if has_mv { SCORER_MULTIVIEW_POOL_DIM } else { d };

        let mlp_in_t = w
            .tensors
            .get("mlp_in.weight")
            .ok_or_else(|| NnError::MissingTensor("mlp_in.weight".to_owned()))?;
        let fusion_in = if mlp_in_t.shape.len() == 2
            && mlp_in_t.shape[0] == mlp_d
            && mlp_in_t.shape[1] >= pool_dim
            && matches!(
                mlp_in_t.shape[1] - pool_dim,
                PATH_GLOBAL_DIM_BASE
                    | PATH_GLOBAL_DIM_LOCUS
                    | PATH_GLOBAL_DIM_FULL
                    | PATH_GLOBAL_DIM_EXTENDED
            ) {
            mlp_in_t.shape[1]
        } else {
            return Err(NnError::ShapeMismatch {
                name: "mlp_in.weight".to_owned(),
                expected: vec![mlp_d, pool_dim + PATH_GLOBAL_DIM_FULL],
                actual: mlp_in_t.shape.clone(),
            });
        };
        let global_dim = fusion_in - pool_dim;

        let tok_proj = Linear::from_cflw(w, "tok_proj", PATH_TOKEN_DIM, d)?;
        let tok_ln = LayerNorm::from_cflw(w, "tok_ln", d)?;
        let enc0 = TransformerEncoderLayer::from_cflw(w, "enc.0", d, SCORER_N_HEADS, SCORER_D_FF)?;
        let enc1 = TransformerEncoderLayer::from_cflw(w, "enc.1", d, SCORER_N_HEADS, SCORER_D_FF)?;
        let pool_attn = Linear::from_cflw(w, "pool.attn", d, 1)?;
        let mlp_in = Linear::from_cflw(w, "mlp_in", fusion_in, mlp_d)?;
        let mlp_in_ln = LayerNorm::from_cflw(w, "mlp_in_ln", mlp_d)?;
        let res0 = ResMlpBlock::from_cflw(w, "res.0")?;
        let res1 = ResMlpBlock::from_cflw(w, "res.1")?;

        let mut locus_enc = Vec::new();
        let mut layer_idx = 0usize;
        while w
            .tensors
            .keys()
            .any(|k| k.starts_with(&format!("locus_enc.{layer_idx}.")))
        {
            locus_enc.push(TransformerEncoderLayer::from_cflw(
                w,
                &format!("locus_enc.{layer_idx}"),
                mlp_d,
                LOCUS_N_HEADS,
                LOCUS_D_FF,
            )?);
            layer_idx += 1;
        }

        let head = Linear::from_cflw(w, "head", mlp_d, 1)?;
        let temperature = w.get_scalar("temperature")?;

        let has_se_head = w.tensors.keys().any(|k| k.starts_with("se_head."));
        let (se_head, se_temperature) = if has_se_head {
            let se_h = SeHead::from_cflw(w, "se_head")?;
            let se_t = w.get_scalar("se_temperature")?;
            (Some(se_h), se_t)
        } else {
            (None, temperature)
        };

        let has_comp_head = w.tensors.keys().any(|k| k.starts_with("comp_head."));
        let comp_head = if has_comp_head {
            Some(LocusCompHead::from_cflw(
                w,
                "comp_head",
                LOCUS_COMP_ME_HIDDEN,
            )?)
        } else {
            None
        };
        let has_se_comp_head = w.tensors.keys().any(|k| k.starts_with("se_comp_head."));
        let se_comp_head = if has_se_comp_head {
            Some(LocusCompHead::from_cflw(
                w,
                "se_comp_head",
                LOCUS_COMP_SE_HIDDEN,
            )?)
        } else {
            None
        };

        Ok(Self {
            tok_proj,
            tok_ln,
            enc: [enc0, enc1],
            pool_attn,
            multiview_pool,
            global_dim,
            mlp_in,
            mlp_in_ln,
            res: [res0, res1],
            locus_enc,
            head,
            temperature,
            se_head,
            se_temperature,
            comp_head,
            se_comp_head,
        })
    }

    #[inline]
    pub fn global_dim(&self) -> usize {
        self.global_dim
    }

    #[inline]
    pub fn has_multiview_pool(&self) -> bool {
        self.multiview_pool.is_some()
    }

    #[inline]
    pub fn num_locus_layers(&self) -> usize {
        self.locus_enc.len()
    }

    #[inline]
    pub fn has_locus_encoder(&self) -> bool {
        !self.locus_enc.is_empty()
    }

    #[inline]
    pub fn has_pair_bias(&self) -> bool {
        self.locus_enc.iter().any(|layer| layer.pair_bias.is_some())
    }

    #[inline]
    pub fn has_se_head(&self) -> bool {
        self.se_head.is_some()
    }

    #[inline]
    pub fn has_locus_comp(&self) -> bool {
        self.comp_head.is_some()
    }

    #[inline]
    pub fn is_unified(&self) -> bool {
        self.has_multiview_pool() || self.num_locus_layers() >= 2 || self.has_locus_comp()
    }

    #[inline]
    fn pool_dim(&self) -> usize {
        if self.multiview_pool.is_some() {
            SCORER_MULTIVIEW_POOL_DIM
        } else {
            SCORER_D_MODEL
        }
    }

    /// Deterministically select up to `LOCUS_MAX_KEYS` key indices ranked descending by
    /// `global[0]` (`log1p_max_tpm`, tie-broken by ascending local index).
    pub fn select_locus_key_indices(global_tpm0: &[f32]) -> Vec<usize> {
        let m = global_tpm0.len();
        let mut order: Vec<usize> = (0..m).collect();
        if m > LOCUS_MAX_KEYS {
            order.sort_by(|&a, &b| {
                let va = if global_tpm0[a].is_finite() {
                    global_tpm0[a]
                } else {
                    f32::NEG_INFINITY
                };
                let vb = if global_tpm0[b].is_finite() {
                    global_tpm0[b]
                } else {
                    f32::NEG_INFINITY
                };
                vb.total_cmp(&va).then_with(|| a.cmp(&b))
            });
            order.truncate(LOCUS_MAX_KEYS);
        }
        order
    }

    #[inline]
    pub fn temperature(&self) -> f32 {
        self.temperature.max(MIN_TEMPERATURE)
    }

    #[inline]
    pub fn se_temperature(&self) -> f32 {
        self.se_temperature.max(MIN_TEMPERATURE)
    }

    fn encode_candidate_flat(
        &self,
        flat_tokens: &[f32],
        global: &[f32],
        out: &mut [f32; SCORER_MLP_DIM],
    ) -> Result<(), NnError> {
        if !flat_tokens.len().is_multiple_of(PATH_TOKEN_DIM) {
            return Err(NnError::InvalidConfig(format!(
                "flat_tokens length {} is not a multiple of PATH_TOKEN_DIM={PATH_TOKEN_DIM}",
                flat_tokens.len()
            )));
        }
        if global.len() < self.global_dim {
            return Err(NnError::InvalidConfig(format!(
                "global feature slice length {} < required model global_dim {}",
                global.len(),
                self.global_dim
            )));
        }

        let seq_len = flat_tokens.len() / PATH_TOKEN_DIM;
        let d = SCORER_D_MODEL;
        let pool_dim = self.pool_dim();
        let mut fused_buf = [0.0_f32; SCORER_MULTIVIEW_POOL_DIM + PATH_GLOBAL_DIM_EXTENDED];
        let fused = &mut fused_buf[..pool_dim + self.global_dim];

        if seq_len > 0 {
            SCORER_WS.with(|cell| {
                let mut ws = cell.borrow_mut();
                let need_h = seq_len * d;
                if ws.h.len() < need_h {
                    ws.h.resize(need_h, 0.0);
                }
                if ws.attn_logits.len() < seq_len {
                    ws.attn_logits.resize(seq_len, 0.0);
                }
                let mut h_buf = std::mem::take(&mut ws.h);
                let h_slice = &mut h_buf[..need_h];
                self.tok_proj
                    .forward_batch_into(flat_tokens, seq_len, h_slice);
                self.tok_ln.forward_batch_silu_inplace(h_slice, seq_len);
                for pos in 0..seq_len {
                    add_sinusoidal_pe(&mut h_slice[pos * d..(pos + 1) * d], pos);
                }

                self.enc[0].forward_inplace_with_ws(h_slice, seq_len, None, &mut ws);
                self.enc[1].forward_inplace_with_ws(h_slice, seq_len, None, &mut ws);

                if seq_len == 1 {
                    fused[..d].copy_from_slice(&h_slice[..d]);
                } else {
                    let attn_logits = &mut ws.attn_logits[..seq_len];
                    self.pool_attn
                        .forward_batch_into(h_slice, seq_len, attn_logits);
                    softmax_inplace(attn_logits);

                    crate::nn::simd::weighted_sum_rows_into(
                        attn_logits,
                        &h_slice[..seq_len * d],
                        d,
                        &mut fused[..d],
                    );
                }

                if let Some(ref mv) = self.multiview_pool {
                    if seq_len >= 2 {
                        let mut jmin = [f32::INFINITY; SCORER_MV_PROJ_DIM];
                        let mut jp_tmp = [0.0_f32; SCORER_MV_PROJ_DIM];
                        for pos in 0..(seq_len - 1) {
                            mv.junc_proj
                                .forward_into(&h_slice[pos * d..(pos + 1) * d], &mut jp_tmp);
                            for k in 0..SCORER_MV_PROJ_DIM {
                                if jp_tmp[k] < jmin[k] {
                                    jmin[k] = jp_tmp[k];
                                }
                            }
                        }
                        fused[d..d + SCORER_MV_PROJ_DIM].copy_from_slice(&jmin);
                    }
                    mv.first_proj.forward_into(
                        &h_slice[..d],
                        &mut fused[d + SCORER_MV_PROJ_DIM..d + 2 * SCORER_MV_PROJ_DIM],
                    );
                    mv.last_proj.forward_into(
                        &h_slice[(seq_len - 1) * d..seq_len * d],
                        &mut fused[d + 2 * SCORER_MV_PROJ_DIM..d + 3 * SCORER_MV_PROJ_DIM],
                    );
                    fill_multiview_raw_summary(
                        flat_tokens,
                        seq_len,
                        &mut fused[d + 3 * SCORER_MV_PROJ_DIM..pool_dim],
                    );
                }
                ws.h = h_buf;
            });
        }

        // Fusion + ResMLP (uses &[..self.global_dim] so narrower checkpoints work cleanly with wider inputs)
        fused[pool_dim..].copy_from_slice(&global[..self.global_dim]);

        self.mlp_in.forward_into(fused, out);
        self.mlp_in_ln.forward_inplace(out);
        silu_inplace(out);

        self.res[0].apply(out);
        self.res[1].apply(out);
        Ok(())
    }

    fn finish_locus_batch(
        &self,
        h_cand: &mut [f32],
        global_tpm0: &[f32],
        is_se: &[bool],
        m: usize,
        key_indices: Option<&[usize]>,
        pair_rel: Option<&[[f32; PAIR_REL_DIM]]>,
    ) -> Result<Vec<(f32, f32)>, NnError> {
        if m == 0 {
            return Ok(Vec::new());
        }
        assert_eq!(is_se.len(), m);
        if !self.locus_enc.is_empty() {
            if let Some(keys) = key_indices {
                if keys.iter().any(|&idx| idx >= m) {
                    return Err(NnError::InvalidConfig(format!(
                        "locus key_indices contains index >= m={m}"
                    )));
                }
                if let Some(pr) = pair_rel {
                    if pr.len() != m * keys.len() {
                        return Err(NnError::InvalidConfig(format!(
                            "pair_rel length {} != m * key_indices.len() ({} * {})",
                            pr.len(),
                            m,
                            keys.len()
                        )));
                    }
                }
                for locus_layer in &self.locus_enc {
                    locus_layer.forward_with_key_subset_inplace(h_cand, m, keys, pair_rel);
                }
            } else if m <= LOCUS_MAX_KEYS {
                if let Some(pr) = pair_rel {
                    if pr.len() != m * m {
                        return Err(NnError::InvalidConfig(format!(
                            "pair_rel length {} != m * m ({} * {})",
                            pr.len(),
                            m,
                            m
                        )));
                    }
                }
                for locus_layer in &self.locus_enc {
                    locus_layer.forward_inplace_with_pair_rel(h_cand, m, pair_rel);
                }
            } else {
                // Pathological mega-locus safeguard: rank descending by global[0] (log1p_max_tpm),
                // select top LOCUS_MAX_KEYS keys/values, and let all M queries attend to them.
                let order = Self::select_locus_key_indices(global_tpm0);
                let subset_pr: Option<Vec<[f32; PAIR_REL_DIM]>> = match pair_rel {
                    Some(pr) => {
                        if pr.len() == m * order.len() {
                            Some(pr.to_vec())
                        } else if pr.len() == m * m {
                            let mut sub = Vec::with_capacity(m * order.len());
                            for i in 0..m {
                                for &j in &order {
                                    sub.push(pr[i * m + j]);
                                }
                            }
                            Some(sub)
                        } else {
                            return Err(NnError::InvalidConfig(format!(
                                "pair_rel length {} invalid for mega-locus m={m}, k_len={}",
                                pr.len(),
                                order.len()
                            )));
                        }
                    }
                    None => None,
                };
                for locus_layer in &self.locus_enc {
                    locus_layer.forward_with_key_subset_inplace(
                        h_cand,
                        m,
                        &order,
                        subset_pr.as_deref(),
                    );
                }
            }
        }

        let temp = self.temperature();
        let se_temp = self.se_temperature();
        let se_count = if self.se_head.is_some() {
            is_se.iter().filter(|&&v| v).count()
        } else {
            0
        };

        // Compute base raw logits for all M candidates in the locus (batched ME & SE paths)
        let mut base_logits = vec![0.0_f32; m];
        if se_count == 0 {
            self.head
                .forward_batch_into(&h_cand[..m * SCORER_MLP_DIM], m, &mut base_logits);
        } else if se_count == m {
            let se_h = self.se_head.as_ref().unwrap();
            se_h.forward_batch_into(&h_cand[..m * SCORER_MLP_DIM], m, &mut base_logits);
        } else {
            let se_h = self.se_head.as_ref().unwrap();
            let me_count = m - se_count;
            let mut se_embs = Vec::with_capacity(se_count * SCORER_MLP_DIM);
            let mut me_embs = Vec::with_capacity(me_count * SCORER_MLP_DIM);
            for i in 0..m {
                let emb = &h_cand[i * SCORER_MLP_DIM..(i + 1) * SCORER_MLP_DIM];
                if is_se[i] {
                    se_embs.extend_from_slice(emb);
                } else {
                    me_embs.extend_from_slice(emb);
                }
            }
            let mut se_logits = vec![0.0_f32; se_count];
            let mut me_logits = vec![0.0_f32; me_count];
            se_h.forward_batch_into(&se_embs, se_count, &mut se_logits);
            self.head
                .forward_batch_into(&me_embs, me_count, &mut me_logits);
            let mut se_i = 0usize;
            let mut me_i = 0usize;
            for i in 0..m {
                if is_se[i] {
                    base_logits[i] = se_logits[se_i];
                    se_i += 1;
                } else {
                    base_logits[i] = me_logits[me_i];
                    me_i += 1;
                }
            }
        }

        // Optional end-to-end residual locus-relative competition head
        let mut results = Vec::with_capacity(m);
        if let Some(ref comp_h) = self.comp_head {
            let mut max1 = f32::NEG_INFINITY;
            let mut max2 = f32::NEG_INFINITY;
            let mut max1_pos = 0usize;
            let mut sum_s = 0.0_f32;
            for (i, &s) in base_logits.iter().enumerate() {
                sum_s += s;
                if s > max1 {
                    max2 = max1;
                    max1 = s;
                    max1_pos = i;
                } else if s > max2 {
                    max2 = s;
                }
            }
            let mean_s = sum_s / (m as f32);
            let mut sum_exp = 0.0_f32;
            for &s in &base_logits {
                sum_exp += (s - max1).clamp(-30.0, 0.0).exp();
            }
            let inv_sum_exp = 1.0_f32 / sum_exp.max(1e-12_f32);
            let ln_m = (m as f32).ln();

            let mut comp_in = [0.0_f32; LOCUS_COMP_IN_DIM];
            for i in 0..m {
                let s = base_logits[i];
                let diff_max1 = (s - max1).clamp(-10.0, 10.0);
                let margin_other = if m <= 1 {
                    2.0_f32
                } else if i == max1_pos {
                    (s - max2).clamp(-10.0, 10.0)
                } else {
                    (s - max1).clamp(-10.0, 10.0)
                };
                let sm_prob = (s - max1).clamp(-30.0, 0.0).exp() * inv_sum_exp;
                let diff_mean = (s - mean_s).clamp(-10.0, 10.0);

                comp_in[..SCORER_MLP_DIM]
                    .copy_from_slice(&h_cand[i * SCORER_MLP_DIM..(i + 1) * SCORER_MLP_DIM]);
                comp_in[SCORER_MLP_DIM] = s.clamp(-15.0, 15.0);
                comp_in[SCORER_MLP_DIM + 1] = diff_max1;
                comp_in[SCORER_MLP_DIM + 2] = margin_other;
                comp_in[SCORER_MLP_DIM + 3] = sm_prob;
                comp_in[SCORER_MLP_DIM + 4] = diff_mean;
                comp_in[SCORER_MLP_DIM + 5] = ln_m;

                let use_se_comp = is_se[i] && self.se_head.is_some();
                let delta = if use_se_comp {
                    if let Some(ref se_ch) = self.se_comp_head {
                        se_ch.forward(&comp_in)
                    } else {
                        comp_h.forward(&comp_in)
                    }
                } else {
                    comp_h.forward(&comp_in)
                };
                let raw_logit = s + delta;
                let t = if use_se_comp { se_temp } else { temp };
                results.push((raw_logit, raw_logit / t));
            }
            return Ok(results);
        }
        let inv_temp = 1.0_f32 / temp;
        let inv_se_temp = 1.0_f32 / se_temp;
        for (i, raw_logit) in base_logits.into_iter().enumerate() {
            let inv_t = if is_se[i] && self.se_head.is_some() {
                inv_se_temp
            } else {
                inv_temp
            };
            results.push((raw_logit, raw_logit * inv_t));
        }
        Ok(results)
    }

    fn encode_locus_candidates_batch<'a, I>(
        &self,
        m: usize,
        items: I,
        h_cand: &mut [f32],
        global_tpm0: &mut Vec<f32>,
        is_se: &mut Vec<bool>,
    ) -> Result<(), NnError>
    where
        I: IntoIterator<Item = (&'a [f32], &'a [f32])>,
    {
        if m == 1 {
            if let Some((flat_tokens, global)) = items.into_iter().next() {
                let out_slice: &mut [f32; SCORER_MLP_DIM] = (&mut h_cand[..SCORER_MLP_DIM])
                    .try_into()
                    .expect("SCORER_MLP_DIM slice");
                self.encode_candidate_flat(flat_tokens, global, out_slice)?;
                global_tpm0.push(global[0]);
                is_se.push(flat_tokens.len() / PATH_TOKEN_DIM <= 1);
            }
            return Ok(());
        }

        let d = SCORER_D_MODEL;
        let pool_dim = self.pool_dim();
        let fusion_in = pool_dim + self.global_dim;
        let scale = 1.0_f32 / (SCORER_D_HEAD as f32).sqrt();

        #[derive(Default)]
        struct BatchEncWs {
            spans: Vec<(usize, usize)>,
            tok_flat: Vec<f32>,
            h_tok: Vec<f32>,
            normed: Vec<f32>,
            qkv: Vec<f32>,
            attn: Vec<f32>,
            ff: Vec<f32>,
            pool_logits: Vec<f32>,
            mv_junc: Vec<f32>,
            scores: Vec<f32>,
            fused: Vec<f32>,
            res_h: Vec<f32>,
            res_tmp: Vec<f32>,
        }
        thread_local! {
            static BATCH_ENC_WS: RefCell<BatchEncWs> = RefCell::new(BatchEncWs::default());
        }

        BATCH_ENC_WS.with(|cell| -> Result<(), NnError> {
            let mut ws = cell.borrow_mut();
            ws.spans.clear();
            ws.tok_flat.clear();
            let total_fused = m * fusion_in;
            if ws.fused.len() < total_fused {
                ws.fused.resize(total_fused, 0.0);
            }

            for (i, (flat_tokens, global)) in items.into_iter().enumerate() {
                if !flat_tokens.len().is_multiple_of(PATH_TOKEN_DIM) {
                    return Err(NnError::InvalidConfig(format!(
                        "flat_tokens length {} is not a multiple of PATH_TOKEN_DIM={PATH_TOKEN_DIM}",
                        flat_tokens.len()
                    )));
                }
                if global.len() < self.global_dim {
                    return Err(NnError::InvalidConfig(format!(
                        "global feature slice length {} < required model global_dim {}",
                        global.len(),
                        self.global_dim
                    )));
                }
                let seq_len = flat_tokens.len() / PATH_TOKEN_DIM;
                let off = ws.tok_flat.len() / PATH_TOKEN_DIM;
                ws.spans.push((off, seq_len));
                ws.tok_flat.extend_from_slice(flat_tokens);
                ws.fused[i * fusion_in + pool_dim..(i + 1) * fusion_in]
                    .copy_from_slice(&global[..self.global_dim]);
                global_tpm0.push(global[0]);
                is_se.push(seq_len <= 1);
            }

            let n_tok_total = ws.tok_flat.len() / PATH_TOKEN_DIM;
            if n_tok_total > 0 {
                let n_d = n_tok_total * d;
                let n_qkv = n_tok_total * 3 * d;
                let n_ff = n_tok_total * SCORER_D_FF;
                let max_seq = ws.spans.iter().map(|&(_, s)| s).max().unwrap_or(0);
                if ws.h_tok.len() < n_d {
                    ws.h_tok.resize(n_d, 0.0);
                }
                if ws.normed.len() < n_d {
                    ws.normed.resize(n_d, 0.0);
                }
                if ws.qkv.len() < n_qkv {
                    ws.qkv.resize(n_qkv, 0.0);
                }
                if ws.attn.len() < n_d {
                    ws.attn.resize(n_d, 0.0);
                }
                if ws.ff.len() < n_ff {
                    ws.ff.resize(n_ff, 0.0);
                }
                if ws.pool_logits.len() < n_tok_total {
                    ws.pool_logits.resize(n_tok_total, 0.0);
                }
                if self.multiview_pool.is_some() {
                    let n_mv = n_tok_total * SCORER_MV_PROJ_DIM;
                    if ws.mv_junc.len() < n_mv {
                        ws.mv_junc.resize(n_mv, 0.0);
                    }
                }
                if ws.scores.len() < max_seq {
                    ws.scores.resize(max_seq, 0.0);
                }

                let BatchEncWs {
                    ref spans,
                    ref tok_flat,
                    ref mut h_tok,
                    ref mut normed,
                    ref mut qkv,
                    ref mut attn,
                    ref mut ff,
                    ref mut pool_logits,
                    ref mut mv_junc,
                    ref mut scores,
                    ref mut fused,
                    ..
                } = *ws;

                self.tok_proj
                    .forward_batch_into(tok_flat, n_tok_total, &mut h_tok[..n_d]);
                self.tok_ln
                    .forward_batch_silu_inplace(&mut h_tok[..n_d], n_tok_total);
                for &(off, seq_len) in spans.iter() {
                    for pos in 0..seq_len {
                        let idx = (off + pos) * d;
                        add_sinusoidal_pe(&mut h_tok[idx..idx + d], pos);
                    }
                }

                for layer in &self.enc {
                    layer
                        .ln1
                        .forward_batch_into(&h_tok[..n_d], n_tok_total, &mut normed[..n_d]);
                    layer
                        .qkv
                        .forward_batch_into(&normed[..n_d], n_tok_total, &mut qkv[..n_qkv]);

                    for &(off, seq_len) in spans.iter() {
                        if seq_len == 0 {
                            continue;
                        }
                        if seq_len == 1 {
                            let q_off = off * 3 * d + 2 * d;
                            attn[off * d..(off + 1) * d].copy_from_slice(&qkv[q_off..q_off + d]);
                        } else {
                            let q_base = off * 3 * d;
                            crate::nn::simd::mha_attend_head16_strided_into(
                                seq_len,
                                seq_len,
                                d,
                                layer.n_heads,
                                scale,
                                &qkv[q_base..],
                                3 * d,
                                &qkv[q_base + d..],
                                3 * d,
                                &qkv[q_base + 2 * d..],
                                3 * d,
                                None,
                                None,
                                &mut attn[off * d..(off + seq_len) * d],
                                &mut scores[..seq_len],
                            );
                        }
                    }

                    layer
                        .out_proj
                        .forward_batch_add_into(&attn[..n_d], n_tok_total, &mut h_tok[..n_d]);

                    layer
                        .ln2
                        .forward_batch_into(&h_tok[..n_d], n_tok_total, &mut normed[..n_d]);
                    layer
                        .ff1
                        .forward_batch_silu_into(&normed[..n_d], n_tok_total, &mut ff[..n_ff]);
                    layer
                        .ff2
                        .forward_batch_add_into(&ff[..n_ff], n_tok_total, &mut h_tok[..n_d]);
                }

                self.pool_attn
                    .forward_batch_into(&h_tok[..n_d], n_tok_total, &mut pool_logits[..n_tok_total]);
                if let Some(ref mv) = self.multiview_pool {
                    mv.junc_proj.forward_batch_into(
                        &h_tok[..n_d],
                        n_tok_total,
                        &mut mv_junc[..n_tok_total * SCORER_MV_PROJ_DIM],
                    );
                }
                for (i, &(off, seq_len)) in spans.iter().enumerate() {
                    let pe_out = &mut fused[i * fusion_in..i * fusion_in + pool_dim];
                    if seq_len == 0 {
                        pe_out.fill(0.0);
                    } else {
                        if seq_len == 1 {
                            pe_out[..d].copy_from_slice(&h_tok[off * d..(off + 1) * d]);
                        } else {
                            let al = &mut pool_logits[off..off + seq_len];
                            softmax_inplace(al);
                            crate::nn::simd::weighted_sum_rows_into(
                                al,
                                &h_tok[off * d..(off + seq_len) * d],
                                d,
                                &mut pe_out[..d],
                            );
                        }
                        if let Some(ref mv) = self.multiview_pool {
                            if seq_len >= 2 {
                                let mut jmin = [f32::INFINITY; SCORER_MV_PROJ_DIM];
                                for pos in 0..(seq_len - 1) {
                                    let row = &mv_junc[(off + pos) * SCORER_MV_PROJ_DIM
                                        ..(off + pos + 1) * SCORER_MV_PROJ_DIM];
                                    for k in 0..SCORER_MV_PROJ_DIM {
                                        if row[k] < jmin[k] {
                                            jmin[k] = row[k];
                                        }
                                    }
                                }
                                pe_out[d..d + SCORER_MV_PROJ_DIM].copy_from_slice(&jmin);
                            } else {
                                pe_out[d..d + SCORER_MV_PROJ_DIM].fill(0.0);
                            }
                            mv.first_proj.forward_into(
                                &h_tok[off * d..(off + 1) * d],
                                &mut pe_out[d + SCORER_MV_PROJ_DIM..d + 2 * SCORER_MV_PROJ_DIM],
                            );
                            mv.last_proj.forward_into(
                                &h_tok[(off + seq_len - 1) * d..(off + seq_len) * d],
                                &mut pe_out[d + 2 * SCORER_MV_PROJ_DIM..d + 3 * SCORER_MV_PROJ_DIM],
                            );
                            fill_multiview_raw_summary(
                                &tok_flat[off * PATH_TOKEN_DIM..(off + seq_len) * PATH_TOKEN_DIM],
                                seq_len,
                                &mut pe_out[d + 3 * SCORER_MV_PROJ_DIM..pool_dim],
                            );
                        }
                    }
                }
            } else {
                for i in 0..m {
                    ws.fused[i * fusion_in..i * fusion_in + pool_dim].fill(0.0);
                }
            }

            let n_mlp = m * SCORER_MLP_DIM;
            if ws.res_h.len() < n_mlp {
                ws.res_h.resize(n_mlp, 0.0);
            }
            if ws.res_tmp.len() < n_mlp {
                ws.res_tmp.resize(n_mlp, 0.0);
            }
            let BatchEncWs {
                ref fused,
                ref mut res_h,
                ref mut res_tmp,
                ..
            } = *ws;
            self.mlp_in
                .forward_batch_into(&fused[..total_fused], m, &mut h_cand[..n_mlp]);
            self.mlp_in_ln
                .forward_batch_silu_inplace(&mut h_cand[..n_mlp], m);
            self.res[0].apply_batch(&mut h_cand[..n_mlp], m, res_h, res_tmp);
            self.res[1].apply_batch(&mut h_cand[..n_mlp], m, res_h, res_tmp);
            Ok(())
        })
    }

    /// Jointly score all candidate transcripts of a single locus with optional pairwise
    /// structural relations `pair_rel` (`[M * M]` row-major `[i * M + j]`), returning
    /// `(raw_logit, scaled_logit)` per candidate in input order.
    pub fn predict_locus_batch_with_relations(
        &self,
        locus_candidates: &[(&[f32], &[f32])],
        pair_rel: Option<&[[f32; PAIR_REL_DIM]]>,
    ) -> Result<Vec<(f32, f32)>, NnError> {
        let m = locus_candidates.len();
        if m == 0 {
            return Ok(Vec::new());
        }
        let mut h_cand = vec![0.0_f32; m * SCORER_MLP_DIM];
        let mut global_tpm0 = Vec::with_capacity(m);
        let mut is_se = Vec::with_capacity(m);
        self.encode_locus_candidates_batch(
            m,
            locus_candidates.iter().copied(),
            &mut h_cand,
            &mut global_tpm0,
            &mut is_se,
        )?;
        self.finish_locus_batch(&mut h_cand, &global_tpm0, &is_se, m, None, pair_rel)
    }

    /// Jointly score all candidate transcripts of a single locus, returning
    /// `(raw_logit, scaled_logit)` per candidate in input order.
    ///
    /// Each candidate tuple is `(flat_tokens_Kx12, global_features)` where `flat_tokens_Kx12`
    /// contains `K * 12` row-major floats (`[K, 12]`).
    pub fn predict_locus_batch_with_raw(
        &self,
        locus_candidates: &[(&[f32], &[f32])],
    ) -> Result<Vec<(f32, f32)>, NnError> {
        self.predict_locus_batch_with_relations(locus_candidates, None)
    }

    /// Jointly score all candidate transcripts of a single locus, returning `scaled_logit`
    /// (`raw_logit / temperature.max(1e-3)`) per candidate in input order.
    ///
    /// Each candidate tuple is `(flat_tokens_Kx12, global_features)` where `flat_tokens_Kx12`
    /// contains `K * 12` row-major floats (`[K, 12]`).
    pub fn predict_locus_batch(
        &self,
        locus_candidates: &[(&[f32], &[f32])],
    ) -> Result<Vec<f32>, NnError> {
        let pairs = self.predict_locus_batch_with_raw(locus_candidates)?;
        Ok(pairs.into_iter().map(|(_, scaled)| scaled).collect())
    }

    /// Zero-copy batch scorer accepting `&[[f32; PATH_TOKEN_DIM]]` slices and optional
    /// pairwise structural relations `pair_rel` (`[M * M]` row-major `[i * M + j]`),
    /// returning `(raw_logit, scaled_logit)` per candidate.
    pub fn forward_locus_batch_with_relations(
        &self,
        locus_candidates: &[(&[[f32; PATH_TOKEN_DIM]], &[f32])],
        pair_rel: Option<&[[f32; PAIR_REL_DIM]]>,
    ) -> Result<Vec<(f32, f32)>, NnError> {
        let m = locus_candidates.len();
        if m == 0 {
            return Ok(Vec::new());
        }
        let mut h_cand = vec![0.0_f32; m * SCORER_MLP_DIM];
        let mut global_tpm0 = Vec::with_capacity(m);
        let mut is_se = Vec::with_capacity(m);
        self.encode_locus_candidates_batch(
            m,
            locus_candidates
                .iter()
                .map(|&(tokens, global)| (tokens.as_flattened(), global)),
            &mut h_cand,
            &mut global_tpm0,
            &mut is_se,
        )?;
        self.finish_locus_batch(&mut h_cand, &global_tpm0, &is_se, m, None, pair_rel)
    }

    /// Bounded mega-locus zero-copy batch scorer accepting an explicit `key_indices` subset
    /// and matching `[M * key_indices.len()]` row-major `pair_rel` relations.
    pub fn forward_locus_batch_with_key_relations(
        &self,
        locus_candidates: &[(&[[f32; PATH_TOKEN_DIM]], &[f32])],
        key_indices: &[usize],
        pair_rel: Option<&[[f32; PAIR_REL_DIM]]>,
    ) -> Result<Vec<(f32, f32)>, NnError> {
        let m = locus_candidates.len();
        if m == 0 {
            return Ok(Vec::new());
        }
        let mut h_cand = vec![0.0_f32; m * SCORER_MLP_DIM];
        let mut global_tpm0 = Vec::with_capacity(m);
        let mut is_se = Vec::with_capacity(m);
        self.encode_locus_candidates_batch(
            m,
            locus_candidates
                .iter()
                .map(|&(tokens, global)| (tokens.as_flattened(), global)),
            &mut h_cand,
            &mut global_tpm0,
            &mut is_se,
        )?;
        self.finish_locus_batch(
            &mut h_cand,
            &global_tpm0,
            &is_se,
            m,
            Some(key_indices),
            pair_rel,
        )
    }

    /// Convenience zero-copy batch scorer accepting `&[[f32; PATH_TOKEN_DIM]]` slices directly,
    /// returning `(raw_logit, scaled_logit)` per candidate.
    pub fn forward_locus_batch(
        &self,
        locus_candidates: &[(&[[f32; PATH_TOKEN_DIM]], &[f32])],
    ) -> Result<Vec<(f32, f32)>, NnError> {
        self.forward_locus_batch_with_relations(locus_candidates, None)
    }

    /// Score a single candidate (`M=1`) from flat tokens `[K * 12]` and global features,
    /// returning `scaled_logit`.
    pub fn predict_logits(&self, tokens: &[f32], global: &[f32]) -> Result<f32, NnError> {
        let out = self.predict_locus_batch(&[(tokens, global)])?;
        Ok(out[0])
    }

    /// Score a single candidate transcript path (`M=1`) returning `(raw_logit, temperature_scaled_logit)`.
    pub fn forward(&self, tokens: &[[f32; PATH_TOKEN_DIM]], global: &[f32]) -> (f32, f32) {
        let res = self
            .forward_locus_batch(&[(tokens, global)])
            .expect("PathScorerNet::forward global feature length mismatch");
        res[0]
    }
}

/// Dynamic sinusoidal positional encoding (`base = 10000.0`, `d_model = 64`):
/// `pe[2*i] = sin(pos / 10000^(2*i / d_model))`, `pe[2*i + 1] = cos(pos / 10000^(2*i / d_model))`.
#[inline]
fn add_sinusoidal_pe(dst: &mut [f32], pos: usize) {
    let d = dst.len();
    if d == SCORER_D_MODEL && pos < PE_LUT_LEN {
        crate::nn::simd::add_inplace(dst, &pe_lut()[pos]);
        return;
    }
    let half_d = d / 2;
    let pos_f = pos as f64;
    let d_f = d as f64;
    for i in 0..half_d {
        let exponent = ((2 * i) as f64) / d_f;
        let div_term = SCORER_PE_BASE.powf(exponent);
        let angle = pos_f / div_term;
        dst[2 * i] += angle.sin() as f32;
        dst[2 * i + 1] += angle.cos() as f32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::f16;

    fn append_cflw_tensor(blob: &mut Vec<u8>, name: &str, shape: &[usize], vals: &[f32]) {
        let nb = name.as_bytes();
        blob.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        blob.extend_from_slice(nb);
        blob.push(shape.len() as u8);
        for &d in shape {
            blob.extend_from_slice(&(d as u32).to_le_bytes());
        }
        blob.push(1); // f16
        for &v in vals {
            blob.extend_from_slice(&f16::from_f32(v).to_le_bytes());
        }
    }

    fn build_synthetic_locus_cflw_bytes(temp: f32) -> Vec<u8> {
        let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        let det_weights = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i + seed * 37) as f32) * 0.13).sin() * 0.15)
                .collect()
        };

        tensors.push((
            "tok_proj.weight".into(),
            vec![64, 12],
            det_weights(64 * 12, 1),
        ));
        tensors.push(("tok_proj.bias".into(), vec![64], vec![0.0; 64]));
        tensors.push(("tok_ln.weight".into(), vec![64], vec![1.0; 64]));
        tensors.push(("tok_ln.bias".into(), vec![64], vec![0.0; 64]));

        for i in 0..2 {
            let p = format!("enc.{i}");
            tensors.push((format!("{p}.ln1.weight"), vec![64], vec![1.0; 64]));
            tensors.push((format!("{p}.ln1.bias"), vec![64], vec![0.0; 64]));
            tensors.push((
                format!("{p}.qkv.weight"),
                vec![192, 64],
                det_weights(192 * 64, 2 + i * 4),
            ));
            tensors.push((format!("{p}.qkv.bias"), vec![192], vec![0.0; 192]));
            tensors.push((
                format!("{p}.out_proj.weight"),
                vec![64, 64],
                det_weights(64 * 64, 3 + i * 4),
            ));
            tensors.push((format!("{p}.out_proj.bias"), vec![64], vec![0.0; 64]));
            tensors.push((format!("{p}.ln2.weight"), vec![64], vec![1.0; 64]));
            tensors.push((format!("{p}.ln2.bias"), vec![64], vec![0.0; 64]));
            tensors.push((
                format!("{p}.ff1.weight"),
                vec![128, 64],
                det_weights(128 * 64, 4 + i * 4),
            ));
            tensors.push((format!("{p}.ff1.bias"), vec![128], vec![0.0; 128]));
            tensors.push((
                format!("{p}.ff2.weight"),
                vec![64, 128],
                det_weights(64 * 128, 5 + i * 4),
            ));
            tensors.push((format!("{p}.ff2.bias"), vec![64], vec![0.0; 64]));
        }

        tensors.push(("pool.attn.weight".into(), vec![1, 64], det_weights(64, 11)));
        tensors.push(("pool.attn.bias".into(), vec![1], vec![0.0]));

        tensors.push((
            "mlp_in.weight".into(),
            vec![128, 93],
            det_weights(128 * 93, 12),
        ));
        tensors.push(("mlp_in.bias".into(), vec![128], vec![0.0; 128]));
        tensors.push(("mlp_in_ln.weight".into(), vec![128], vec![1.0; 128]));
        tensors.push(("mlp_in_ln.bias".into(), vec![128], vec![0.0; 128]));

        for i in 0..2 {
            let p = format!("res.{i}");
            tensors.push((format!("{p}.ln1.weight"), vec![128], vec![1.0; 128]));
            tensors.push((format!("{p}.ln1.bias"), vec![128], vec![0.0; 128]));
            tensors.push((
                format!("{p}.fc1.weight"),
                vec![128, 128],
                det_weights(128 * 128, 13 + i * 2),
            ));
            tensors.push((format!("{p}.fc1.bias"), vec![128], vec![0.0; 128]));
            tensors.push((format!("{p}.ln2.weight"), vec![128], vec![1.0; 128]));
            tensors.push((format!("{p}.ln2.bias"), vec![128], vec![0.0; 128]));
            tensors.push((
                format!("{p}.fc2.weight"),
                vec![128, 128],
                det_weights(128 * 128, 14 + i * 2),
            ));
            tensors.push((format!("{p}.fc2.bias"), vec![128], vec![0.0; 128]));
        }

        // locus_enc.0: d_model=128, n_heads=4, d_ff=256
        let lp = "locus_enc.0";
        tensors.push((format!("{lp}.ln1.weight"), vec![128], vec![1.0; 128]));
        tensors.push((format!("{lp}.ln1.bias"), vec![128], vec![0.0; 128]));
        tensors.push((
            format!("{lp}.qkv.weight"),
            vec![384, 128],
            det_weights(384 * 128, 21),
        ));
        tensors.push((format!("{lp}.qkv.bias"), vec![384], vec![0.0; 384]));
        tensors.push((
            format!("{lp}.out_proj.weight"),
            vec![128, 128],
            det_weights(128 * 128, 22),
        ));
        tensors.push((format!("{lp}.out_proj.bias"), vec![128], vec![0.0; 128]));
        tensors.push((format!("{lp}.ln2.weight"), vec![128], vec![1.0; 128]));
        tensors.push((format!("{lp}.ln2.bias"), vec![128], vec![0.0; 128]));
        tensors.push((
            format!("{lp}.ff1.weight"),
            vec![256, 128],
            det_weights(256 * 128, 23),
        ));
        tensors.push((format!("{lp}.ff1.bias"), vec![256], vec![0.0; 256]));
        tensors.push((
            format!("{lp}.ff2.weight"),
            vec![128, 256],
            det_weights(128 * 256, 24),
        ));
        tensors.push((format!("{lp}.ff2.bias"), vec![128], vec![0.0; 128]));

        tensors.push(("head.weight".into(), vec![1, 128], det_weights(128, 30)));
        tensors.push(("head.bias".into(), vec![1], vec![0.1]));
        tensors.push(("temperature".into(), vec![1], vec![temp]));

        let mut blob = Vec::new();
        blob.extend_from_slice(b"CFLW");
        blob.extend_from_slice(&1_u16.to_le_bytes());
        blob.extend_from_slice(&(tensors.len() as u32).to_le_bytes());
        for (name, shape, data) in &tensors {
            append_cflw_tensor(&mut blob, name, shape, data);
        }
        blob
    }

    #[test]
    fn locus_enc_equivalences_and_mega_locus_cap() {
        let blob = build_synthetic_locus_cflw_bytes(0.75);
        let net = PathScorerNet::from_bytes(&blob).expect("load synthetic locus PathScorerNet");
        assert_eq!(net.global_dim(), PATH_GLOBAL_DIM_LOCUS);
        assert!(net.has_locus_encoder());

        let tok_a = vec![0.2_f32; 2 * PATH_TOKEN_DIM];
        let tok_b = vec![0.8_f32; 3 * PATH_TOKEN_DIM];
        let tok_c = vec![-0.4_f32; PATH_TOKEN_DIM];
        let mut g_a = [0.1_f32; PATH_GLOBAL_DIM_LOCUS];
        let mut g_b = [0.5_f32; PATH_GLOBAL_DIM_LOCUS];
        let mut g_c = [-0.2_f32; PATH_GLOBAL_DIM_LOCUS];
        g_a[0] = 3.0;
        g_b[0] = 1.0;
        g_c[0] = 5.0;

        // 1. Empty batch
        assert!(net.predict_locus_batch(&[]).unwrap().is_empty());

        // 2. M=1 matches predict_logits and forward
        let m1_batch = net.predict_locus_batch(&[(&tok_a, &g_a)]).unwrap();
        let m1_single = net.predict_logits(&tok_a, &g_a).unwrap();
        assert!((m1_batch[0] - m1_single).abs() < 1e-6);
        let tok_a_arr: Vec<[f32; PATH_TOKEN_DIM]> = tok_a.as_chunks::<PATH_TOKEN_DIM>().0.to_vec();
        let (_, m1_fwd) = net.forward(&tok_a_arr, &g_a);
        assert!((m1_batch[0] - m1_fwd).abs() < 1e-6);

        // 3. M=3 permutation equivariance (no PE on locus_enc)
        let out_abc = net
            .predict_locus_batch(&[(&tok_a, &g_a), (&tok_b, &g_b), (&tok_c, &g_c)])
            .unwrap();
        let out_cab = net
            .predict_locus_batch(&[(&tok_c, &g_c), (&tok_a, &g_a), (&tok_b, &g_b)])
            .unwrap();
        assert_eq!(out_abc.len(), 3);
        assert!((out_abc[0] - out_cab[1]).abs() < 1e-5);
        assert!((out_abc[1] - out_cab[2]).abs() < 1e-5);
        assert!((out_abc[2] - out_cab[0]).abs() < 1e-5);

        // Cross-candidate attention actually couples candidates (M=3 != M=1)
        assert!(
            (out_abc[0] - m1_batch[0]).abs() > 1e-6,
            "expected locus_enc cross-attention to shift logits"
        );

        // 4. Key-subset kernel matches full forward_inplace when key_indices == 0..M
        let layer = &net.locus_enc[0];
        let mut x_full: Vec<f32> = (0..4 * SCORER_MLP_DIM)
            .map(|i| ((i as f32) * 0.05).sin())
            .collect();
        let mut x_sub = x_full.clone();
        layer.forward_inplace(&mut x_full, 4);
        layer.forward_with_key_subset_inplace(&mut x_sub, 4, &[0, 1, 2, 3], None);
        for (a, b) in x_full.iter().zip(x_sub.iter()) {
            assert!((a - b).abs() < 1e-6);
        }

        // 5. Pathological mega-locus M = 140 > LOCUS_MAX_KEYS (128) runs cleanly & deterministically
        let mut mega_toks = Vec::with_capacity(140);
        let mut mega_globs = Vec::with_capacity(140);
        for i in 0..140 {
            mega_toks.push(vec![((i as f32) * 0.01).sin(); PATH_TOKEN_DIM]);
            let mut g = [0.2_f32; PATH_GLOBAL_DIM_LOCUS];
            g[0] = (140 - i) as f32;
            mega_globs.push(g);
        }
        let mega_refs: Vec<(&[f32], &[f32])> = mega_toks
            .iter()
            .zip(mega_globs.iter())
            .map(|(t, g)| (t.as_slice(), g.as_slice()))
            .collect();
        let mega_out = net.predict_locus_batch(&mega_refs).unwrap();
        assert_eq!(mega_out.len(), 140);
        assert!(mega_out.iter().all(|v| v.is_finite()));

        // 6. Embedded PathScorerNet weights accept its native global_dim (36 or 48) seamlessly
        let embedded = crate::nn::load_embedded_path_scorer_net().unwrap();
        let emb_gdim = embedded.global_dim();
        let mut g_a_emb = vec![0.0_f32; emb_gdim];
        g_a_emb[..PATH_GLOBAL_DIM_LOCUS].copy_from_slice(&g_a);
        let mut g_b_emb = vec![0.0_f32; emb_gdim];
        g_b_emb[..PATH_GLOBAL_DIM_LOCUS].copy_from_slice(&g_b);
        let emb_out = embedded
            .predict_locus_batch(&[(&tok_a, g_a_emb.as_slice()), (&tok_b, g_b_emb.as_slice())])
            .unwrap();
        assert_eq!(emb_out.len(), 2);
        assert!(emb_out.iter().all(|v| v.is_finite()));
    }

    fn build_synthetic_dual_head_cflw_bytes(temp: f32, se_temp: f32, se_seed: usize) -> Vec<u8> {
        let base_bytes = build_synthetic_locus_cflw_bytes(temp);
        let orig = CflwWeights::from_bytes(&base_bytes).unwrap();
        let det_weights = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i + seed * 37) as f32) * 0.13).sin() * 0.2)
                .collect()
        };

        let extra: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
            (
                "se_head.ln.weight".into(),
                vec![SCORER_MLP_DIM],
                vec![1.0; SCORER_MLP_DIM],
            ),
            (
                "se_head.ln.bias".into(),
                vec![SCORER_MLP_DIM],
                vec![0.0; SCORER_MLP_DIM],
            ),
            (
                "se_head.fc1.weight".into(),
                vec![64, SCORER_MLP_DIM],
                det_weights(64 * SCORER_MLP_DIM, se_seed),
            ),
            (
                "se_head.fc1.bias".into(),
                vec![64],
                det_weights(64, se_seed + 1),
            ),
            (
                "se_head.out.weight".into(),
                vec![1, 64],
                det_weights(64, se_seed + 2),
            ),
            (
                "se_head.out.bias".into(),
                vec![1],
                vec![0.35 + (se_seed as f32) * 0.1],
            ),
            ("se_temperature".into(), vec![1], vec![se_temp]),
        ];

        let mut blob = Vec::new();
        blob.extend_from_slice(b"CFLW");
        blob.extend_from_slice(&1_u16.to_le_bytes());
        blob.extend_from_slice(&((orig.num_tensors() + extra.len()) as u32).to_le_bytes());
        for name in orig.tensor_names() {
            let t = &orig.tensors[name];
            append_cflw_tensor(&mut blob, name, &t.shape, &t.data);
        }
        for (name, shape, vals) in &extra {
            append_cflw_tensor(&mut blob, name, shape, vals);
        }
        blob
    }

    #[test]
    fn dual_head_routes_k1_to_se_head_and_k2_to_main_head_including_mega_locus() {
        let blob_a = build_synthetic_dual_head_cflw_bytes(2.0, 0.5, 101);
        let blob_b = build_synthetic_dual_head_cflw_bytes(2.0, 0.25, 202);
        let net_a = PathScorerNet::from_bytes(&blob_a).expect("load synthetic dual-head net_a");
        let net_b = PathScorerNet::from_bytes(&blob_b).expect("load synthetic dual-head net_b");

        assert!(net_a.has_se_head());
        assert!(net_b.has_se_head());
        assert!((net_a.temperature() - 2.0).abs() < 1e-6);
        assert!((net_a.se_temperature() - 0.5).abs() < 1e-6);
        assert!((net_b.se_temperature() - 0.25).abs() < 1e-6);

        // M = 140 (> LOCUS_MAX_KEYS = 128) mixed K=0, K=1, K=2, K=3 locus
        let mut toks_flat: Vec<Vec<f32>> = Vec::with_capacity(140);
        let mut globs: Vec<[f32; PATH_GLOBAL_DIM_LOCUS]> = Vec::with_capacity(140);
        let mut is_se_expected: Vec<bool> = Vec::with_capacity(140);
        for i in 0..140 {
            let k = match i % 4 {
                0 => 1,
                1 => 3,
                2 => 2,
                _ => {
                    if i == 139 {
                        0
                    } else {
                        1
                    }
                }
            };
            is_se_expected.push(k <= 1);
            let t: Vec<f32> = (0..k * PATH_TOKEN_DIM)
                .map(|j| (((i * 7 + j) as f32) * 0.05).sin())
                .collect();
            toks_flat.push(t);
            let mut g = [0.25_f32; PATH_GLOBAL_DIM_LOCUS];
            // Reverse TPM ordering so candidates 128..140 are outside top-128 keys
            g[0] = (140 - i) as f32;
            g[19] = if k <= 1 { 1.0 } else { 0.0 };
            globs.push(g);
        }

        let refs_a: Vec<(&[f32], &[f32])> = toks_flat
            .iter()
            .zip(globs.iter())
            .map(|(t, g)| (t.as_slice(), g.as_slice()))
            .collect();
        let out_a = net_a.predict_locus_batch_with_raw(&refs_a).unwrap();
        let out_b = net_b.predict_locus_batch_with_raw(&refs_a).unwrap();

        let toks_chunks: Vec<Vec<[f32; PATH_TOKEN_DIM]>> = toks_flat
            .iter()
            .map(|t| t.as_chunks::<PATH_TOKEN_DIM>().0.to_vec())
            .collect();
        let refs_fwd: Vec<(&[[f32; PATH_TOKEN_DIM]], &[f32])> = toks_chunks
            .iter()
            .zip(globs.iter())
            .map(|(t, g)| (t.as_slice(), g.as_slice()))
            .collect();
        let out_a_fwd = net_a.forward_locus_batch(&refs_fwd).unwrap();

        assert_eq!(out_a.len(), 140);
        assert_eq!(out_b.len(), 140);
        assert_eq!(out_a_fwd.len(), 140);

        for i in 0..140 {
            let (raw_a, scaled_a) = out_a[i];
            let (raw_b, scaled_b) = out_b[i];
            let (raw_af, scaled_af) = out_a_fwd[i];
            assert!((raw_a - raw_af).abs() < 1e-6);
            assert!((scaled_a - scaled_af).abs() < 1e-6);
            if is_se_expected[i] {
                assert!(
                    (scaled_a - raw_a / 0.5).abs() < 1e-5,
                    "candidate {i} (SE) expected se_temp=0.5 scaling: raw={raw_a}, scaled={scaled_a}"
                );
                assert!(
                    (scaled_b - raw_b / 0.25).abs() < 1e-5,
                    "candidate {i} (SE) expected se_temp=0.25 scaling: raw={raw_b}, scaled={scaled_b}"
                );
                assert!(
                    (raw_a - raw_b).abs() > 1e-4,
                    "candidate {i} (SE) should use se_head weights, got raw_a={raw_a}, raw_b={raw_b}"
                );
            } else {
                assert!(
                    (scaled_a - raw_a / 2.0).abs() < 1e-5,
                    "candidate {i} (multi-exon) expected temp=2.0 scaling: raw={raw_a}, scaled={scaled_a}"
                );
                assert!(
                    (raw_a - raw_b).abs() < 1e-6 && (scaled_a - scaled_b).abs() < 1e-6,
                    "candidate {i} (multi-exon) must be unaffected by se_head changes"
                );
            }
        }
    }

    #[test]
    fn single_head_cflw_without_se_head_falls_back_cleanly() {
        let synth_single = build_synthetic_locus_cflw_bytes(0.75);
        let net_single = PathScorerNet::from_bytes(&synth_single).unwrap();
        assert!(!net_single.has_se_head());
        assert!((net_single.se_temperature() - net_single.temperature()).abs() < 1e-6);

        let tok_se = vec![0.3_f32; PATH_TOKEN_DIM];
        let tok_me = vec![0.3_f32; 3 * PATH_TOKEN_DIM];
        let g = [0.2_f32; PATH_GLOBAL_DIM_LOCUS];
        let out_single = net_single
            .predict_locus_batch_with_raw(&[(&tok_se, &g), (&tok_me, &g)])
            .unwrap();
        for (raw, scaled) in out_single {
            assert!((scaled - raw / net_single.temperature()).abs() < 1e-5);
        }

        // Embedded PathScorerNet carries se_head + distinct se_temperature + 36/48-dim globals
        let embedded = crate::nn::load_embedded_path_scorer_net().unwrap();
        assert!(embedded.has_se_head());
        assert!((embedded.se_temperature() - embedded.temperature()).abs() > 1e-3);
        let g_emb = vec![0.2_f32; embedded.global_dim()];
        let out_emb = embedded
            .predict_locus_batch_with_raw(&[
                (&tok_se, g_emb.as_slice()),
                (&tok_me, g_emb.as_slice()),
            ])
            .unwrap();
        assert!((out_emb[0].1 - out_emb[0].0 / embedded.se_temperature()).abs() < 1e-5);
        assert!((out_emb[1].1 - out_emb[1].0 / embedded.temperature()).abs() < 1e-5);
    }

    fn build_synthetic_pair_bias_cflw_bytes(
        temp: f32,
        se_temp: f32,
        with_pair_bias: bool,
    ) -> Vec<u8> {
        let base_bytes = build_synthetic_dual_head_cflw_bytes(temp, se_temp, 303);
        let orig = CflwWeights::from_bytes(&base_bytes).unwrap();
        let det_weights = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i + seed * 41) as f32) * 0.11).sin() * 0.18)
                .collect()
        };

        let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        for name in orig.tensor_names() {
            if name == "mlp_in.weight" {
                tensors.push((
                    "mlp_in.weight".into(),
                    vec![SCORER_MLP_DIM, SCORER_D_MODEL + PATH_GLOBAL_DIM_FULL],
                    det_weights(SCORER_MLP_DIM * (SCORER_D_MODEL + PATH_GLOBAL_DIM_FULL), 91),
                ));
            } else {
                let t = &orig.tensors[name];
                tensors.push((name.clone(), t.shape.clone(), t.data.clone()));
            }
        }
        if with_pair_bias {
            tensors.push((
                "locus_enc.0.pair_bias.weight".into(),
                vec![LOCUS_N_HEADS, PAIR_REL_DIM],
                vec![
                    0.8, -0.6, 0.5, 0.4, -0.3, 0.9, -0.5, 0.2, 0.5, 0.4, -0.8, -0.3, -0.2, 0.3,
                    0.6, 0.7,
                ],
            ));
        }

        let mut blob = Vec::new();
        blob.extend_from_slice(b"CFLW");
        blob.extend_from_slice(&1_u16.to_le_bytes());
        blob.extend_from_slice(&(tensors.len() as u32).to_le_bytes());
        for (name, shape, vals) in &tensors {
            append_cflw_tensor(&mut blob, name, shape, vals);
        }
        blob
    }

    #[test]
    fn full_36dim_pair_bias_equivariance_and_mega_locus_key_relations() {
        let blob = build_synthetic_pair_bias_cflw_bytes(1.25, 0.5, true);
        let net = PathScorerNet::from_bytes(&blob).expect("load synthetic pair-bias PathScorerNet");
        assert_eq!(net.global_dim(), PATH_GLOBAL_DIM_FULL);
        assert!(net.has_locus_encoder());
        assert!(net.has_se_head());
        assert!(net.has_pair_bias());

        let tok_a = [[0.2_f32; PATH_TOKEN_DIM], [0.4_f32; PATH_TOKEN_DIM]];
        let tok_b = [
            [0.8_f32; PATH_TOKEN_DIM],
            [0.3_f32; PATH_TOKEN_DIM],
            [0.1_f32; PATH_TOKEN_DIM],
        ];
        let tok_c = [[-0.4_f32; PATH_TOKEN_DIM]];

        let mut g_a = [0.1_f32; PATH_GLOBAL_DIM_FULL];
        let mut g_b = [0.5_f32; PATH_GLOBAL_DIM_FULL];
        let mut g_c = [-0.2_f32; PATH_GLOBAL_DIM_FULL];
        g_a[0] = 3.0;
        g_b[0] = 1.0;
        g_c[0] = 5.0;
        g_a[29] = 0.9;
        g_b[32] = 2.1;
        g_c[35] = 1.4;

        let rel_abc: Vec<[f32; PAIR_REL_DIM]> = vec![
            // row 0 (a -> a, b, c)
            [1.0, 0.0, 0.0, 0.0],
            [0.5, 1.0, 0.0, 0.4],
            [0.0, 0.0, 1.0, -0.3],
            // row 1 (b -> a, b, c)
            [0.5, 0.0, 1.0, -0.4],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, -0.7],
            // row 2 (c -> a, b, c)
            [0.0, 1.0, 0.0, 0.3],
            [0.0, 1.0, 0.0, 0.7],
            [1.0, 0.0, 0.0, 0.0],
        ];

        let batch_abc: Vec<(&[[f32; PATH_TOKEN_DIM]], &[f32])> =
            vec![(&tok_a, &g_a), (&tok_b, &g_b), (&tok_c, &g_c)];
        let out_with_rel = net
            .forward_locus_batch_with_relations(&batch_abc, Some(&rel_abc))
            .unwrap();
        let out_no_rel = net.forward_locus_batch(&batch_abc).unwrap();

        // Pairwise structural attention bias shifts logits vs None
        let max_shift = out_with_rel
            .iter()
            .zip(out_no_rel.iter())
            .map(|(a, b)| (a.0 - b.0).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_shift > 1e-4,
            "expected pair_bias + pair_rel to alter logits, max_shift={max_shift}"
        );

        // Permutation equivariance under (a, b, c) -> (c, a, b) with matching permuted pair_rel
        let perm = [2usize, 0, 1];
        let mut rel_cab = Vec::with_capacity(9);
        for &pi in &perm {
            for &pj in &perm {
                rel_cab.push(rel_abc[pi * 3 + pj]);
            }
        }
        let batch_cab: Vec<(&[[f32; PATH_TOKEN_DIM]], &[f32])> =
            vec![(&tok_c, &g_c), (&tok_a, &g_a), (&tok_b, &g_b)];
        let out_cab = net
            .forward_locus_batch_with_relations(&batch_cab, Some(&rel_cab))
            .unwrap();
        assert!((out_with_rel[0].0 - out_cab[1].0).abs() < 1e-5);
        assert!((out_with_rel[1].0 - out_cab[2].0).abs() < 1e-5);
        assert!((out_with_rel[2].0 - out_cab[0].0).abs() < 1e-5);

        // Key-subset kernel with full key_indices == 0..3 matches full pair_rel forward
        let out_key_full = net
            .forward_locus_batch_with_key_relations(&batch_abc, &[0, 1, 2], Some(&rel_abc))
            .unwrap();
        for (a, b) in out_with_rel.iter().zip(out_key_full.iter()) {
            assert!((a.0 - b.0).abs() < 1e-6);
            assert!((a.1 - b.1).abs() < 1e-6);
        }

        // Mega-locus M=140 > LOCUS_MAX_KEYS matches between full pair_rel slice and explicit key_relations
        let mut mega_toks: Vec<Vec<[f32; PATH_TOKEN_DIM]>> = Vec::with_capacity(140);
        let mut mega_globs: Vec<[f32; PATH_GLOBAL_DIM_FULL]> = Vec::with_capacity(140);
        let mut g0_vals: Vec<f32> = Vec::with_capacity(140);
        for i in 0..140 {
            let k = if i % 3 == 0 { 1 } else { 2 };
            mega_toks.push(vec![[((i as f32) * 0.02).sin(); PATH_TOKEN_DIM]; k]);
            let mut g = [0.2_f32; PATH_GLOBAL_DIM_FULL];
            g[0] = ((i * 37) % 140) as f32;
            g[4] = (i as f32) * 0.05;
            g0_vals.push(g[0]);
            mega_globs.push(g);
        }
        let keys = PathScorerNet::select_locus_key_indices(&g0_vals);
        assert_eq!(keys.len(), LOCUS_MAX_KEYS);
        let mut sub_pr = Vec::with_capacity(140 * keys.len());
        let mut full_pr = Vec::with_capacity(140 * 140);
        for i in 0..140 {
            for j in 0..140 {
                let d = ((mega_globs[i][4] - mega_globs[j][4]) / 5.0).clamp(-1.0, 1.0);
                full_pr.push([if i == j { 1.0 } else { 0.0 }, 0.0, 0.0, d]);
            }
            for &j in &keys {
                let d = ((mega_globs[i][4] - mega_globs[j][4]) / 5.0).clamp(-1.0, 1.0);
                sub_pr.push([if i == j { 1.0 } else { 0.0 }, 0.0, 0.0, d]);
            }
        }
        let mega_refs: Vec<(&[[f32; PATH_TOKEN_DIM]], &[f32])> = mega_toks
            .iter()
            .zip(mega_globs.iter())
            .map(|(t, g)| (t.as_slice(), g.as_slice()))
            .collect();
        let out_mega_key = net
            .forward_locus_batch_with_key_relations(&mega_refs, &keys, Some(&sub_pr))
            .unwrap();
        let out_mega_full = net
            .forward_locus_batch_with_relations(&mega_refs, Some(&full_pr))
            .unwrap();
        assert_eq!(out_mega_key.len(), 140);
        for (a, b) in out_mega_key.iter().zip(out_mega_full.iter()) {
            assert!((a.0 - b.0).abs() < 1e-6);
            assert!((a.1 - b.1).abs() < 1e-6);
        }

        // 36-dim PathScorerNet without pair_bias ignores pair_rel cleanly
        let blob_no_pb = build_synthetic_pair_bias_cflw_bytes(1.25, 0.5, false);
        let net_no_pb = PathScorerNet::from_bytes(&blob_no_pb).unwrap();
        assert!(!net_no_pb.has_pair_bias());
        let out_a = net_no_pb
            .forward_locus_batch_with_relations(&batch_abc, Some(&rel_abc))
            .unwrap();
        let out_b = net_no_pb.forward_locus_batch(&batch_abc).unwrap();
        for (a, b) in out_a.iter().zip(out_b.iter()) {
            assert!((a.0 - b.0).abs() < 1e-6);
        }
    }

    fn lcg_exact_f16_vals(n: usize, seed: u32, center: f32) -> Vec<f32> {
        let mut s = seed;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let k = ((s >> 23) as i32) - 256;
            out.push(center + (k as f32) / 1024.0);
        }
        out
    }

    fn build_synthetic_unified_cflw_bytes(
        global_dim: usize,
        temp: f32,
        se_temp: f32,
        me_post_bias: f32,
        se_post_bias: f32,
    ) -> Vec<u8> {
        let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        let seed = std::cell::Cell::new(100_u32);
        let next_w = |n: usize| -> Vec<f32> {
            let s = seed.get().wrapping_add(17);
            seed.set(s);
            lcg_exact_f16_vals(n, s, 0.0)
        };
        let next_ln = |n: usize| -> Vec<f32> {
            let s = seed.get().wrapping_add(17);
            seed.set(s);
            lcg_exact_f16_vals(n, s, 1.0)
        };

        tensors.push(("tok_proj.weight".into(), vec![64, 12], next_w(64 * 12)));
        tensors.push(("tok_proj.bias".into(), vec![64], next_w(64)));
        tensors.push(("tok_ln.weight".into(), vec![64], next_ln(64)));
        tensors.push(("tok_ln.bias".into(), vec![64], next_w(64)));

        for i in 0..2 {
            let p = format!("enc.{i}");
            tensors.push((format!("{p}.ln1.weight"), vec![64], next_ln(64)));
            tensors.push((format!("{p}.ln1.bias"), vec![64], next_w(64)));
            tensors.push((format!("{p}.qkv.weight"), vec![192, 64], next_w(192 * 64)));
            tensors.push((format!("{p}.qkv.bias"), vec![192], next_w(192)));
            tensors.push((
                format!("{p}.out_proj.weight"),
                vec![64, 64],
                next_w(64 * 64),
            ));
            tensors.push((format!("{p}.out_proj.bias"), vec![64], next_w(64)));
            tensors.push((format!("{p}.ln2.weight"), vec![64], next_ln(64)));
            tensors.push((format!("{p}.ln2.bias"), vec![64], next_w(64)));
            tensors.push((format!("{p}.ff1.weight"), vec![128, 64], next_w(128 * 64)));
            tensors.push((format!("{p}.ff1.bias"), vec![128], next_w(128)));
            tensors.push((format!("{p}.ff2.weight"), vec![64, 128], next_w(64 * 128)));
            tensors.push((format!("{p}.ff2.bias"), vec![64], next_w(64)));
        }

        tensors.push(("pool.attn.weight".into(), vec![1, 64], next_w(64)));
        tensors.push(("pool.attn.bias".into(), vec![1], next_w(1)));
        tensors.push((
            "pool.junc_proj.weight".into(),
            vec![SCORER_MV_PROJ_DIM, 64],
            next_w(SCORER_MV_PROJ_DIM * 64),
        ));
        tensors.push((
            "pool.junc_proj.bias".into(),
            vec![SCORER_MV_PROJ_DIM],
            next_w(SCORER_MV_PROJ_DIM),
        ));
        tensors.push((
            "pool.first_proj.weight".into(),
            vec![SCORER_MV_PROJ_DIM, 64],
            next_w(SCORER_MV_PROJ_DIM * 64),
        ));
        tensors.push((
            "pool.first_proj.bias".into(),
            vec![SCORER_MV_PROJ_DIM],
            next_w(SCORER_MV_PROJ_DIM),
        ));
        tensors.push((
            "pool.last_proj.weight".into(),
            vec![SCORER_MV_PROJ_DIM, 64],
            next_w(SCORER_MV_PROJ_DIM * 64),
        ));
        tensors.push((
            "pool.last_proj.bias".into(),
            vec![SCORER_MV_PROJ_DIM],
            next_w(SCORER_MV_PROJ_DIM),
        ));

        let fusion_in = SCORER_MULTIVIEW_POOL_DIM + global_dim;
        tensors.push((
            "mlp_in.weight".into(),
            vec![128, fusion_in],
            next_w(128 * fusion_in),
        ));
        tensors.push(("mlp_in.bias".into(), vec![128], next_w(128)));
        tensors.push(("mlp_in_ln.weight".into(), vec![128], next_ln(128)));
        tensors.push(("mlp_in_ln.bias".into(), vec![128], next_w(128)));

        for i in 0..2 {
            let p = format!("res.{i}");
            tensors.push((format!("{p}.ln1.weight"), vec![128], next_ln(128)));
            tensors.push((format!("{p}.ln1.bias"), vec![128], next_w(128)));
            tensors.push((format!("{p}.fc1.weight"), vec![128, 128], next_w(128 * 128)));
            tensors.push((format!("{p}.fc1.bias"), vec![128], next_w(128)));
            tensors.push((format!("{p}.ln2.weight"), vec![128], next_ln(128)));
            tensors.push((format!("{p}.ln2.bias"), vec![128], next_w(128)));
            tensors.push((format!("{p}.fc2.weight"), vec![128, 128], next_w(128 * 128)));
            tensors.push((format!("{p}.fc2.bias"), vec![128], next_w(128)));
        }

        for li in 0..2 {
            let lp = format!("locus_enc.{li}");
            tensors.push((format!("{lp}.ln1.weight"), vec![128], next_ln(128)));
            tensors.push((format!("{lp}.ln1.bias"), vec![128], next_w(128)));
            tensors.push((
                format!("{lp}.qkv.weight"),
                vec![384, 128],
                next_w(384 * 128),
            ));
            tensors.push((format!("{lp}.qkv.bias"), vec![384], next_w(384)));
            tensors.push((
                format!("{lp}.pair_bias.weight"),
                vec![LOCUS_N_HEADS, PAIR_REL_DIM],
                next_w(LOCUS_N_HEADS * PAIR_REL_DIM),
            ));
            tensors.push((
                format!("{lp}.out_proj.weight"),
                vec![128, 128],
                next_w(128 * 128),
            ));
            tensors.push((format!("{lp}.out_proj.bias"), vec![128], next_w(128)));
            tensors.push((format!("{lp}.ln2.weight"), vec![128], next_ln(128)));
            tensors.push((format!("{lp}.ln2.bias"), vec![128], next_w(128)));
            tensors.push((
                format!("{lp}.ff1.weight"),
                vec![256, 128],
                next_w(256 * 128),
            ));
            tensors.push((format!("{lp}.ff1.bias"), vec![256], next_w(256)));
            tensors.push((
                format!("{lp}.ff2.weight"),
                vec![128, 256],
                next_w(128 * 256),
            ));
            tensors.push((format!("{lp}.ff2.bias"), vec![128], next_w(128)));
        }

        tensors.push(("head.weight".into(), vec![1, 128], next_w(128)));
        tensors.push(("head.bias".into(), vec![1], next_w(1)));
        tensors.push(("temperature".into(), vec![1], vec![temp]));

        tensors.push(("se_head.ln.weight".into(), vec![128], next_ln(128)));
        tensors.push(("se_head.ln.bias".into(), vec![128], next_w(128)));
        tensors.push(("se_head.fc1.weight".into(), vec![64, 128], next_w(64 * 128)));
        tensors.push(("se_head.fc1.bias".into(), vec![64], next_w(64)));
        tensors.push(("se_head.out.weight".into(), vec![1, 64], next_w(64)));
        tensors.push(("se_head.out.bias".into(), vec![1], next_w(1)));
        tensors.push(("se_temperature".into(), vec![1], vec![se_temp]));

        tensors.push((
            "comp_head.ln.weight".into(),
            vec![LOCUS_COMP_IN_DIM],
            next_ln(LOCUS_COMP_IN_DIM),
        ));
        tensors.push((
            "comp_head.ln.bias".into(),
            vec![LOCUS_COMP_IN_DIM],
            next_w(LOCUS_COMP_IN_DIM),
        ));
        tensors.push((
            "comp_head.fc1.weight".into(),
            vec![LOCUS_COMP_ME_HIDDEN, LOCUS_COMP_IN_DIM],
            next_w(LOCUS_COMP_ME_HIDDEN * LOCUS_COMP_IN_DIM),
        ));
        tensors.push((
            "comp_head.fc1.bias".into(),
            vec![LOCUS_COMP_ME_HIDDEN],
            next_w(LOCUS_COMP_ME_HIDDEN),
        ));
        tensors.push((
            "comp_head.out.weight".into(),
            vec![1, LOCUS_COMP_ME_HIDDEN],
            next_w(LOCUS_COMP_ME_HIDDEN),
        ));
        tensors.push(("comp_head.out.bias".into(), vec![1], next_w(1)));
        tensors.push(("comp_head.post_bias".into(), vec![1], vec![me_post_bias]));

        tensors.push((
            "se_comp_head.ln.weight".into(),
            vec![LOCUS_COMP_IN_DIM],
            next_ln(LOCUS_COMP_IN_DIM),
        ));
        tensors.push((
            "se_comp_head.ln.bias".into(),
            vec![LOCUS_COMP_IN_DIM],
            next_w(LOCUS_COMP_IN_DIM),
        ));
        tensors.push((
            "se_comp_head.fc1.weight".into(),
            vec![LOCUS_COMP_SE_HIDDEN, LOCUS_COMP_IN_DIM],
            next_w(LOCUS_COMP_SE_HIDDEN * LOCUS_COMP_IN_DIM),
        ));
        tensors.push((
            "se_comp_head.fc1.bias".into(),
            vec![LOCUS_COMP_SE_HIDDEN],
            next_w(LOCUS_COMP_SE_HIDDEN),
        ));
        tensors.push((
            "se_comp_head.out.weight".into(),
            vec![1, LOCUS_COMP_SE_HIDDEN],
            next_w(LOCUS_COMP_SE_HIDDEN),
        ));
        tensors.push(("se_comp_head.out.bias".into(), vec![1], next_w(1)));
        tensors.push(("se_comp_head.post_bias".into(), vec![1], vec![se_post_bias]));

        let mut blob = Vec::new();
        blob.extend_from_slice(b"CFLW");
        blob.extend_from_slice(&1_u16.to_le_bytes());
        blob.extend_from_slice(&(tensors.len() as u32).to_le_bytes());
        for (name, shape, vals) in &tensors {
            append_cflw_tensor(&mut blob, name, shape, vals);
        }
        blob
    }

    #[test]
    fn unified_multiview_2layer_comp_equivariance_post_bias_and_mega_locus() {
        let blob_a =
            build_synthetic_unified_cflw_bytes(PATH_GLOBAL_DIM_EXTENDED, 1.25, 0.625, 0.125, -0.25);
        let blob_b =
            build_synthetic_unified_cflw_bytes(PATH_GLOBAL_DIM_EXTENDED, 1.25, 0.625, 0.625, 0.25);
        let net_a = PathScorerNet::from_bytes(&blob_a).expect("load unified 48-dim PathScorerNet");
        let net_b = PathScorerNet::from_bytes(&blob_b).expect("load shifted unified PathScorerNet");

        assert_eq!(net_a.global_dim(), PATH_GLOBAL_DIM_EXTENDED);
        assert!(net_a.has_multiview_pool());
        assert_eq!(net_a.num_locus_layers(), 2);
        assert!(net_a.has_pair_bias());
        assert!(net_a.has_se_head());
        assert!(net_a.has_locus_comp());
        assert!(net_a.is_unified());

        // Legacy 73-tensor v1.0 checkpoint must report !is_unified()
        let legacy_73 =
            PathScorerNet::from_bytes(&build_synthetic_pair_bias_cflw_bytes(1.1, 0.9, true))
                .unwrap();
        assert!(!legacy_73.has_multiview_pool());
        assert_eq!(legacy_73.num_locus_layers(), 1);
        assert!(!legacy_73.has_locus_comp());
        assert!(!legacy_73.is_unified());

        // Embedded checkpoint metadata must be self-consistent (either legacy 36-dim or unified 48-dim)
        let embedded = crate::nn::load_embedded_path_scorer_net().unwrap();
        assert_eq!(
            embedded.is_unified(),
            embedded.has_multiview_pool()
                && embedded.num_locus_layers() >= 2
                && embedded.has_locus_comp()
        );

        let tok_se = [[0.4_f32; PATH_TOKEN_DIM]];
        let tok_2ex = [[0.2_f32; PATH_TOKEN_DIM], [0.9_f32; PATH_TOKEN_DIM]];
        let tok_4ex = [
            [0.3_f32; PATH_TOKEN_DIM],
            [0.7_f32; PATH_TOKEN_DIM],
            [-0.2_f32; PATH_TOKEN_DIM],
            [0.5_f32; PATH_TOKEN_DIM],
        ];
        let mut g_se = [0.15_f32; PATH_GLOBAL_DIM_EXTENDED];
        let mut g_2ex = [0.45_f32; PATH_GLOBAL_DIM_EXTENDED];
        let mut g_4ex = [-0.10_f32; PATH_GLOBAL_DIM_EXTENDED];
        g_se[0] = 2.0;
        g_se[19] = 1.0;
        g_2ex[0] = 4.0;
        g_4ex[0] = 5.5;
        g_4ex[47] = 1.5;

        // M=1 matches across forward / predict_logits / batch
        let (r1, s1) = net_a.forward(&tok_4ex, &g_4ex);
        let b1 = net_a.forward_locus_batch(&[(&tok_4ex, &g_4ex)]).unwrap();
        assert!((r1 - b1[0].0).abs() < 1e-6 && (s1 - b1[0].1).abs() < 1e-6);

        // Linear post_bias invariance: shifting post_bias by +0.5 shifts raw_logit by exact +0.5
        let rel3: Vec<[f32; PAIR_REL_DIM]> = vec![
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, -0.4],
            [0.0, 1.0, 0.0, -0.6],
            [0.0, 0.0, 1.0, 0.4],
            [1.0, 0.0, 0.0, 0.0],
            [0.5, 1.0, 0.0, -0.2],
            [0.0, 0.0, 1.0, 0.6],
            [0.5, 0.0, 1.0, 0.2],
            [1.0, 0.0, 0.0, 0.0],
        ];
        let batch_abc: Vec<(&[[f32; PATH_TOKEN_DIM]], &[f32])> =
            vec![(&tok_se, &g_se), (&tok_2ex, &g_2ex), (&tok_4ex, &g_4ex)];
        let out_a = net_a
            .forward_locus_batch_with_relations(&batch_abc, Some(&rel3))
            .unwrap();
        let out_b = net_b
            .forward_locus_batch_with_relations(&batch_abc, Some(&rel3))
            .unwrap();
        for i in 0..3 {
            assert!(
                ((out_b[i].0 - out_a[i].0) - 0.5).abs() < 1e-5,
                "post_bias shift should be exact linear +0.5 at cand {i}: a={}, b={}",
                out_a[i].0,
                out_b[i].0
            );
        }

        // Permutation equivariance under (0, 1, 2) -> (2, 0, 1)
        let perm = [2usize, 0, 1];
        let mut rel_perm = Vec::with_capacity(9);
        for &pi in &perm {
            for &pj in &perm {
                rel_perm.push(rel3[pi * 3 + pj]);
            }
        }
        let batch_perm: Vec<(&[[f32; PATH_TOKEN_DIM]], &[f32])> =
            vec![(&tok_4ex, &g_4ex), (&tok_se, &g_se), (&tok_2ex, &g_2ex)];
        let out_perm = net_a
            .forward_locus_batch_with_relations(&batch_perm, Some(&rel_perm))
            .unwrap();
        assert!((out_a[0].0 - out_perm[1].0).abs() < 1e-5);
        assert!((out_a[1].0 - out_perm[2].0).abs() < 1e-5);
        assert!((out_a[2].0 - out_perm[0].0).abs() < 1e-5);

        // Weakest internal junction min-pool sensitivity: altering a single internal junction
        // token shifts logits cleanly even in a 4-exon chain
        let mut tok_4ex_weak = tok_4ex;
        tok_4ex_weak[1][7] = -3.5; // drop junction 1 support sharply
        let out_weak = net_a
            .forward_locus_batch_with_relations(
                &[
                    (&tok_se, &g_se),
                    (&tok_2ex, &g_2ex),
                    (&tok_4ex_weak, &g_4ex),
                ],
                Some(&rel3),
            )
            .unwrap();
        assert!((out_weak[2].0 - out_a[2].0).abs() > 1e-4);

        // Mega-locus M=140 > LOCUS_MAX_KEYS with 2-layer pair-biased locus encoder + comp_head
        let mut mega_toks: Vec<Vec<[f32; PATH_TOKEN_DIM]>> = Vec::with_capacity(140);
        let mut mega_globs: Vec<[f32; PATH_GLOBAL_DIM_EXTENDED]> = Vec::with_capacity(140);
        let mut g0_vals: Vec<f32> = Vec::with_capacity(140);
        for i in 0..140 {
            let k = (i % 4) + 1;
            mega_toks.push(vec![[((i as f32) * 0.03).sin(); PATH_TOKEN_DIM]; k]);
            let mut g = [0.2_f32; PATH_GLOBAL_DIM_EXTENDED];
            g[0] = ((i * 53) % 140) as f32;
            g[19] = if k <= 1 { 1.0 } else { 0.0 };
            g0_vals.push(g[0]);
            mega_globs.push(g);
        }
        let keys = PathScorerNet::select_locus_key_indices(&g0_vals);
        let mut sub_pr = Vec::with_capacity(140 * keys.len());
        let mut full_pr = Vec::with_capacity(140 * 140);
        for i in 0..140 {
            for j in 0..140 {
                full_pr.push([if i == j { 1.0 } else { 0.0 }, 0.0, 0.0, 0.1]);
            }
            for &j in &keys {
                sub_pr.push([if i == j { 1.0 } else { 0.0 }, 0.0, 0.0, 0.1]);
            }
        }
        let mega_refs: Vec<(&[[f32; PATH_TOKEN_DIM]], &[f32])> = mega_toks
            .iter()
            .zip(mega_globs.iter())
            .map(|(t, g)| (t.as_slice(), g.as_slice()))
            .collect();
        let out_mega_key = net_a
            .forward_locus_batch_with_key_relations(&mega_refs, &keys, Some(&sub_pr))
            .unwrap();
        let out_mega_full = net_a
            .forward_locus_batch_with_relations(&mega_refs, Some(&full_pr))
            .unwrap();
        assert_eq!(out_mega_key.len(), 140);
        for (a, b) in out_mega_key.iter().zip(out_mega_full.iter()) {
            assert!(a.0.is_finite() && a.1.is_finite());
            assert!((a.0 - b.0).abs() < 1e-6);
            assert!((a.1 - b.1).abs() < 1e-6);
        }
    }
}
