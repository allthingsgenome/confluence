use crate::nn::cflw::{CflwWeights, NnError};
use crate::nn::layers::{dot_f32, silu_inplace, softmax_inplace, LayerNorm, Linear};
use crate::types::PATH_TOKEN_DIM;

pub const SCORER_D_MODEL: usize = 64;
pub const SCORER_N_HEADS: usize = 4;
pub const SCORER_D_HEAD: usize = 16;
pub const SCORER_D_FF: usize = 128;
pub const SCORER_MLP_DIM: usize = 128;
pub const SCORER_SE_HEAD_HIDDEN: usize = 64;
pub const LOCUS_N_HEADS: usize = 4;
pub const LOCUS_D_FF: usize = 256;
pub const LOCUS_MAX_KEYS: usize = 128;
pub const PATH_GLOBAL_DIM_V6: usize = 22;
pub const PATH_GLOBAL_DIM_V7: usize = 29;
pub const PATH_GLOBAL_DIM_V9: usize = 36;
pub const PAIR_REL_DIM: usize = 4;
pub const SCORER_PE_BASE: f64 = 10000.0;
pub const MIN_TEMPERATURE: f32 = 1e-3;

const MAX_LAYER_D_MODEL: usize = 128;
const MAX_LAYER_D_FF: usize = 256;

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

    fn forward_inplace(&self, x: &mut [f32], seq_len: usize) {
        self.forward_inplace_with_pair_rel(x, seq_len, None);
    }

    fn forward_inplace_with_pair_rel(
        &self,
        x: &mut [f32],
        seq_len: usize,
        pair_rel: Option<&[[f32; PAIR_REL_DIM]]>,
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
        let mut q = vec![0.0_f32; seq_len * d];
        let mut k = vec![0.0_f32; seq_len * d];
        let mut v = vec![0.0_f32; seq_len * d];
        let mut normed_buf = [0.0_f32; MAX_LAYER_D_MODEL];
        let mut qkv_buf = [0.0_f32; 3 * MAX_LAYER_D_MODEL];
        let normed = &mut normed_buf[..d];
        let qkv_out = &mut qkv_buf[..3 * d];

        for t in 0..seq_len {
            self.ln1.forward_into(&x[t * d..(t + 1) * d], normed);
            self.qkv.forward_into(normed, qkv_out);
            q[t * d..(t + 1) * d].copy_from_slice(&qkv_out[0..d]);
            k[t * d..(t + 1) * d].copy_from_slice(&qkv_out[d..2 * d]);
            v[t * d..(t + 1) * d].copy_from_slice(&qkv_out[2 * d..3 * d]);
        }

        let mut attn_concat = vec![0.0_f32; seq_len * d];
        let mut scores = vec![0.0_f32; seq_len];

        for i in 0..seq_len {
            let q_i = &q[i * d..(i + 1) * d];
            let out_i = &mut attn_concat[i * d..(i + 1) * d];

            for h in 0..self.n_heads {
                let h_off = h * self.d_head;
                let q_ih = &q_i[h_off..h_off + self.d_head];
                let pb_w_h = self
                    .pair_bias
                    .as_ref()
                    .map(|pb| &pb.weight[h * PAIR_REL_DIM..(h + 1) * PAIR_REL_DIM]);

                for j in 0..seq_len {
                    let k_jh = &k[j * d + h_off..j * d + h_off + self.d_head];
                    let mut s = dot_f32(q_ih, k_jh) * scale;
                    if let (Some(w_h), Some(pr)) = (pb_w_h, pair_rel) {
                        s += dot_f32(w_h, &pr[i * seq_len + j]);
                    }
                    scores[j] = s;
                }
                softmax_inplace(&mut scores);

                let out_ih = &mut out_i[h_off..h_off + self.d_head];
                for j in 0..seq_len {
                    let w = scores[j];
                    let v_jh = &v[j * d + h_off..j * d + h_off + self.d_head];
                    for (dst, &vj) in out_ih.iter_mut().zip(v_jh.iter()) {
                        *dst += w * vj;
                    }
                }
            }
        }

        self.finish_attn_and_ffn(x, &attn_concat, seq_len);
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

        let mut q = vec![0.0_f32; m * d];
        let mut k = vec![0.0_f32; k_len * d];
        let mut v = vec![0.0_f32; k_len * d];
        let mut normed_buf = [0.0_f32; MAX_LAYER_D_MODEL];
        let mut qkv_buf = [0.0_f32; 3 * MAX_LAYER_D_MODEL];
        let normed = &mut normed_buf[..d];
        let qkv_out = &mut qkv_buf[..3 * d];

        // Compute Q for all m candidates
        for t in 0..m {
            self.ln1.forward_into(&x[t * d..(t + 1) * d], normed);
            self.qkv.forward_into(normed, qkv_out);
            q[t * d..(t + 1) * d].copy_from_slice(&qkv_out[0..d]);
        }

        // Compute K, V for selected key_indices
        for (kj, &idx) in key_indices.iter().enumerate() {
            self.ln1.forward_into(&x[idx * d..(idx + 1) * d], normed);
            self.qkv.forward_into(normed, qkv_out);
            k[kj * d..(kj + 1) * d].copy_from_slice(&qkv_out[d..2 * d]);
            v[kj * d..(kj + 1) * d].copy_from_slice(&qkv_out[2 * d..3 * d]);
        }

        let mut attn_concat = vec![0.0_f32; m * d];
        let mut scores = vec![0.0_f32; k_len];

        for i in 0..m {
            let q_i = &q[i * d..(i + 1) * d];
            let out_i = &mut attn_concat[i * d..(i + 1) * d];

            for h in 0..self.n_heads {
                let h_off = h * self.d_head;
                let q_ih = &q_i[h_off..h_off + self.d_head];
                let pb_w_h = self
                    .pair_bias
                    .as_ref()
                    .map(|pb| &pb.weight[h * PAIR_REL_DIM..(h + 1) * PAIR_REL_DIM]);

                for j in 0..k_len {
                    let k_jh = &k[j * d + h_off..j * d + h_off + self.d_head];
                    let mut s = dot_f32(q_ih, k_jh) * scale;
                    if let (Some(w_h), Some(pr)) = (pb_w_h, pair_rel) {
                        s += dot_f32(w_h, &pr[i * k_len + j]);
                    }
                    scores[j] = s;
                }
                softmax_inplace(&mut scores);

                let out_ih = &mut out_i[h_off..h_off + self.d_head];
                for j in 0..k_len {
                    let w = scores[j];
                    let v_jh = &v[j * d + h_off..j * d + h_off + self.d_head];
                    for (dst, &vj) in out_ih.iter_mut().zip(v_jh.iter()) {
                        *dst += w * vj;
                    }
                }
            }
        }

        self.finish_attn_and_ffn(x, &attn_concat, m);
    }

    fn finish_attn_and_ffn(&self, x: &mut [f32], attn_concat: &[f32], seq_len: usize) {
        let d = self.d_model;
        let mut proj_buf = [0.0_f32; MAX_LAYER_D_MODEL];
        let mut normed_buf = [0.0_f32; MAX_LAYER_D_MODEL];
        let mut ff_hidden_buf = [0.0_f32; MAX_LAYER_D_FF];
        let mut ff_out_buf = [0.0_f32; MAX_LAYER_D_MODEL];

        let proj = &mut proj_buf[..d];
        let normed = &mut normed_buf[..d];
        let ff_hidden = &mut ff_hidden_buf[..self.d_ff];
        let ff_out = &mut ff_out_buf[..d];

        for t in 0..seq_len {
            self.out_proj
                .forward_into(&attn_concat[t * d..(t + 1) * d], proj);
            let x_t = &mut x[t * d..(t + 1) * d];
            for (dst, &p) in x_t.iter_mut().zip(proj.iter()) {
                *dst += p;
            }
        }

        for t in 0..seq_len {
            let x_t = &mut x[t * d..(t + 1) * d];
            self.ln2.forward_into(x_t, normed);
            self.ff1.forward_into(normed, ff_hidden);
            silu_inplace(ff_hidden);
            self.ff2.forward_into(ff_hidden, ff_out);
            for (dst, &f) in x_t.iter_mut().zip(ff_out.iter()) {
                *dst += f;
            }
        }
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
}

/// Pure-Rust calibrated exon-chain & locus-level cross-candidate transcript scorer (`v6`, `v7`, `v8`, `v9`).
///
/// Architecture contract (must match `training/models.py` bit-for-bit):
/// - Token stem: `tok_proj(12 -> 64)` -> `tok_ln(64)` -> `SiLU` + sinusoidal PE (`base=10000.0`,
///   interleaved `pe[2*i] = sin(pos / 10000^(2*i/64))`, `pe[2*i+1] = cos(...)`)
/// - 2-layer Pre-LN Transformer encoder (`d_model=64, n_heads=4, d_head=16, d_ff=128`, `SiLU`)
/// - Attention pooling (`pool.attn(64 -> 1)` -> `softmax` over tokens -> weighted sum)
/// - Fusion: `concat[path_embed(64), global(22, 29, or 36)]` (`86` for `v6`, `93` for `v7`/`v8`, `100` for `v9`) -> `mlp_in` -> `mlp_in_ln(128)` -> `SiLU`
/// - 2x `ResMlpBlock`: `x + fc2(silu(ln2(fc1(silu(ln1(x))))))`
/// - Optional `v7+` locus Set-Transformer `locus_enc.0` (`d_model=128, n_heads=4, d_ff=256`, no PE, unmasked),
///   with optional `v9` pairwise structural attention bias `locus_enc.0.pair_bias.weight [4, 4]`
/// - Multi-exon head: `head(128 -> 1)` -> `(raw_logit, raw_logit / temperature.max(1e-3))`
/// - Optional `v8+` single-exon head (`K <= 1`): `se_head.{ln(128) -> fc1(128->64) -> SiLU -> out(64->1)}` -> `(raw_logit, raw_logit / se_temperature.max(1e-3))`
#[derive(Clone, Debug)]
pub struct PathScorerNet {
    tok_proj: Linear,
    tok_ln: LayerNorm,
    enc: [TransformerEncoderLayer; 2],
    pool_attn: Linear,
    global_dim: usize,
    mlp_in: Linear,
    mlp_in_ln: LayerNorm,
    res: [ResMlpBlock; 2],
    locus_enc: Option<TransformerEncoderLayer>,
    head: Linear,
    temperature: f32,
    se_head: Option<SeHead>,
    se_temperature: f32,
}

impl PathScorerNet {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, NnError> {
        let cflw = CflwWeights::from_bytes(bytes)?;
        Self::from_cflw(&cflw)
    }

    pub fn from_cflw(w: &CflwWeights) -> Result<Self, NnError> {
        let d = SCORER_D_MODEL;
        let mlp_d = SCORER_MLP_DIM;

        let mlp_in_t = w
            .tensors
            .get("mlp_in.weight")
            .ok_or_else(|| NnError::MissingTensor("mlp_in.weight".to_owned()))?;
        let fusion_in = if mlp_in_t.shape == [mlp_d, d + PATH_GLOBAL_DIM_V9] {
            d + PATH_GLOBAL_DIM_V9
        } else if mlp_in_t.shape == [mlp_d, d + PATH_GLOBAL_DIM_V7] {
            d + PATH_GLOBAL_DIM_V7
        } else if mlp_in_t.shape == [mlp_d, d + PATH_GLOBAL_DIM_V6] {
            d + PATH_GLOBAL_DIM_V6
        } else {
            return Err(NnError::ShapeMismatch {
                name: "mlp_in.weight".to_owned(),
                expected: vec![mlp_d, d + PATH_GLOBAL_DIM_V9],
                actual: mlp_in_t.shape.clone(),
            });
        };
        let global_dim = fusion_in - d;

        let tok_proj = Linear::from_cflw(w, "tok_proj", PATH_TOKEN_DIM, d)?;
        let tok_ln = LayerNorm::from_cflw(w, "tok_ln", d)?;
        let enc0 = TransformerEncoderLayer::from_cflw(w, "enc.0", d, SCORER_N_HEADS, SCORER_D_FF)?;
        let enc1 = TransformerEncoderLayer::from_cflw(w, "enc.1", d, SCORER_N_HEADS, SCORER_D_FF)?;
        let pool_attn = Linear::from_cflw(w, "pool.attn", d, 1)?;
        let mlp_in = Linear::from_cflw(w, "mlp_in", fusion_in, mlp_d)?;
        let mlp_in_ln = LayerNorm::from_cflw(w, "mlp_in_ln", mlp_d)?;
        let res0 = ResMlpBlock::from_cflw(w, "res.0")?;
        let res1 = ResMlpBlock::from_cflw(w, "res.1")?;

        let has_locus_enc = w.tensors.keys().any(|k| k.starts_with("locus_enc.0."));
        let locus_enc = if has_locus_enc {
            Some(TransformerEncoderLayer::from_cflw(
                w,
                "locus_enc.0",
                mlp_d,
                LOCUS_N_HEADS,
                LOCUS_D_FF,
            )?)
        } else {
            None
        };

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

        Ok(Self {
            tok_proj,
            tok_ln,
            enc: [enc0, enc1],
            pool_attn,
            global_dim,
            mlp_in,
            mlp_in_ln,
            res: [res0, res1],
            locus_enc,
            head,
            temperature,
            se_head,
            se_temperature,
        })
    }

    #[inline]
    pub fn global_dim(&self) -> usize {
        self.global_dim
    }

    #[inline]
    pub fn has_locus_encoder(&self) -> bool {
        self.locus_enc.is_some()
    }

    #[inline]
    pub fn has_pair_bias(&self) -> bool {
        self.locus_enc
            .as_ref()
            .is_some_and(|layer| layer.pair_bias.is_some())
    }

    #[inline]
    pub fn has_se_head(&self) -> bool {
        self.se_head.is_some()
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
        let mut path_embed = [0.0_f32; SCORER_D_MODEL];

        if seq_len > 0 {
            let mut h = vec![0.0_f32; seq_len * d];
            let mut proj_buf = [0.0_f32; SCORER_D_MODEL];

            for pos in 0..seq_len {
                let tok = &flat_tokens[pos * PATH_TOKEN_DIM..(pos + 1) * PATH_TOKEN_DIM];
                self.tok_proj.forward_into(tok, &mut proj_buf);
                let out_slice = &mut h[pos * d..(pos + 1) * d];
                self.tok_ln.forward_into(&proj_buf, out_slice);
                silu_inplace(out_slice);
                add_sinusoidal_pe(out_slice, pos);
            }

            self.enc[0].forward_inplace(&mut h, seq_len);
            self.enc[1].forward_inplace(&mut h, seq_len);

            // Attention pooling
            let mut attn_logits = vec![0.0_f32; seq_len];
            let mut scalar_buf = [0.0_f32; 1];
            for pos in 0..seq_len {
                self.pool_attn
                    .forward_into(&h[pos * d..(pos + 1) * d], &mut scalar_buf);
                attn_logits[pos] = scalar_buf[0];
            }
            softmax_inplace(&mut attn_logits);

            for pos in 0..seq_len {
                let w = attn_logits[pos];
                let tok_h = &h[pos * d..(pos + 1) * d];
                for (dst, &val) in path_embed.iter_mut().zip(tok_h.iter()) {
                    *dst += w * val;
                }
            }
        }

        // Fusion + ResMLP (uses &[..self.global_dim] so legacy v6/v7/v8 weights work cleanly with 36-dim inputs)
        let mut fused_buf = [0.0_f32; SCORER_D_MODEL + PATH_GLOBAL_DIM_V9];
        let fused = &mut fused_buf[..d + self.global_dim];
        fused[..d].copy_from_slice(&path_embed);
        fused[d..].copy_from_slice(&global[..self.global_dim]);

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
        if let Some(ref locus_layer) = self.locus_enc {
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
                locus_layer.forward_with_key_subset_inplace(h_cand, m, keys, pair_rel);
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
                locus_layer.forward_inplace_with_pair_rel(h_cand, m, pair_rel);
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
                locus_layer.forward_with_key_subset_inplace(
                    h_cand,
                    m,
                    &order,
                    subset_pr.as_deref(),
                );
            }
        }

        let temp = self.temperature();
        let se_temp = self.se_temperature();
        let mut results = Vec::with_capacity(m);
        let mut out = [0.0_f32; 1];
        for i in 0..m {
            let emb = &h_cand[i * SCORER_MLP_DIM..(i + 1) * SCORER_MLP_DIM];
            if let Some(ref se_h) = self.se_head {
                if is_se[i] {
                    let raw_logit = se_h.forward(emb);
                    results.push((raw_logit, raw_logit / se_temp));
                    continue;
                }
            }
            self.head.forward_into(emb, &mut out);
            let raw_logit = out[0];
            results.push((raw_logit, raw_logit / temp));
        }
        Ok(results)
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

        for (i, &(flat_tokens, global)) in locus_candidates.iter().enumerate() {
            let out_slice: &mut [f32; SCORER_MLP_DIM] = (&mut h_cand
                [i * SCORER_MLP_DIM..(i + 1) * SCORER_MLP_DIM])
                .try_into()
                .expect("SCORER_MLP_DIM slice");
            self.encode_candidate_flat(flat_tokens, global, out_slice)?;
            global_tpm0.push(global[0]);
            is_se.push(flat_tokens.len() / PATH_TOKEN_DIM <= 1);
        }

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

        for (i, &(tokens, global)) in locus_candidates.iter().enumerate() {
            let flat_tokens = tokens.as_flattened();
            let out_slice: &mut [f32; SCORER_MLP_DIM] = (&mut h_cand
                [i * SCORER_MLP_DIM..(i + 1) * SCORER_MLP_DIM])
                .try_into()
                .expect("SCORER_MLP_DIM slice");
            self.encode_candidate_flat(flat_tokens, global, out_slice)?;
            global_tpm0.push(global[0]);
            is_se.push(tokens.len() <= 1);
        }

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

        for (i, &(tokens, global)) in locus_candidates.iter().enumerate() {
            let flat_tokens = tokens.as_flattened();
            let out_slice: &mut [f32; SCORER_MLP_DIM] = (&mut h_cand
                [i * SCORER_MLP_DIM..(i + 1) * SCORER_MLP_DIM])
                .try_into()
                .expect("SCORER_MLP_DIM slice");
            self.encode_candidate_flat(flat_tokens, global, out_slice)?;
            global_tpm0.push(global[0]);
            is_se.push(tokens.len() <= 1);
        }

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

    fn build_synthetic_v7_cflw_bytes(temp: f32) -> Vec<u8> {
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
    fn v7_locus_enc_equivalences_and_mega_locus_cap() {
        let blob = build_synthetic_v7_cflw_bytes(0.75);
        let net = PathScorerNet::from_bytes(&blob).expect("load synthetic v7 PathScorerNet");
        assert_eq!(net.global_dim(), PATH_GLOBAL_DIM_V7);
        assert!(net.has_locus_encoder());

        let tok_a = vec![0.2_f32; 2 * PATH_TOKEN_DIM];
        let tok_b = vec![0.8_f32; 3 * PATH_TOKEN_DIM];
        let tok_c = vec![-0.4_f32; PATH_TOKEN_DIM];
        let mut g_a = [0.1_f32; PATH_GLOBAL_DIM_V7];
        let mut g_b = [0.5_f32; PATH_GLOBAL_DIM_V7];
        let mut g_c = [-0.2_f32; PATH_GLOBAL_DIM_V7];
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
        let layer = net.locus_enc.as_ref().unwrap();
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
            let mut g = [0.2_f32; PATH_GLOBAL_DIM_V7];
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

        // 6. Embedded PathScorerNet v9 weights accept 36-dim global slices seamlessly
        let embedded = crate::nn::load_embedded_path_scorer_net().unwrap();
        let mut g_a_emb = [0.0_f32; PATH_GLOBAL_DIM_V9];
        g_a_emb[..PATH_GLOBAL_DIM_V7].copy_from_slice(&g_a);
        let mut g_b_emb = [0.0_f32; PATH_GLOBAL_DIM_V9];
        g_b_emb[..PATH_GLOBAL_DIM_V7].copy_from_slice(&g_b);
        let emb_out = embedded
            .predict_locus_batch(&[(&tok_a, &g_a_emb), (&tok_b, &g_b_emb)])
            .unwrap();
        assert_eq!(emb_out.len(), 2);
        assert!(emb_out.iter().all(|v| v.is_finite()));
    }

    fn build_synthetic_v8_cflw_bytes(temp: f32, se_temp: f32, se_seed: usize) -> Vec<u8> {
        let base_bytes = build_synthetic_v7_cflw_bytes(temp);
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
    fn v8_dual_head_routes_k1_to_se_head_and_k2_to_main_head_including_mega_locus() {
        let blob_a = build_synthetic_v8_cflw_bytes(2.0, 0.5, 101);
        let blob_b = build_synthetic_v8_cflw_bytes(2.0, 0.25, 202);
        let net_a = PathScorerNet::from_bytes(&blob_a).expect("load synthetic v8 net_a");
        let net_b = PathScorerNet::from_bytes(&blob_b).expect("load synthetic v8 net_b");

        assert!(net_a.has_se_head());
        assert!(net_b.has_se_head());
        assert!((net_a.temperature() - 2.0).abs() < 1e-6);
        assert!((net_a.se_temperature() - 0.5).abs() < 1e-6);
        assert!((net_b.se_temperature() - 0.25).abs() < 1e-6);

        // M = 140 (> LOCUS_MAX_KEYS = 128) mixed K=0, K=1, K=2, K=3 locus
        let mut toks_flat: Vec<Vec<f32>> = Vec::with_capacity(140);
        let mut globs: Vec<[f32; PATH_GLOBAL_DIM_V7]> = Vec::with_capacity(140);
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
            let mut g = [0.25_f32; PATH_GLOBAL_DIM_V7];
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
    fn v7_legacy_cflw_without_se_head_falls_back_cleanly() {
        let synth_v7 = build_synthetic_v7_cflw_bytes(0.75);
        let net_v7 = PathScorerNet::from_bytes(&synth_v7).unwrap();
        assert!(!net_v7.has_se_head());
        assert!((net_v7.se_temperature() - net_v7.temperature()).abs() < 1e-6);

        let tok_se = vec![0.3_f32; PATH_TOKEN_DIM];
        let tok_me = vec![0.3_f32; 3 * PATH_TOKEN_DIM];
        let g = [0.2_f32; PATH_GLOBAL_DIM_V7];
        let out_v7 = net_v7
            .predict_locus_batch_with_raw(&[(&tok_se, &g), (&tok_me, &g)])
            .unwrap();
        for (raw, scaled) in out_v7 {
            assert!((scaled - raw / net_v7.temperature()).abs() < 1e-5);
        }

        // Embedded PathScorerNet v9 carries se_head + distinct se_temperature + 36-dim globals
        let embedded = crate::nn::load_embedded_path_scorer_net().unwrap();
        assert!(embedded.has_se_head());
        assert!((embedded.se_temperature() - embedded.temperature()).abs() > 1e-3);
        let g_emb = [0.2_f32; PATH_GLOBAL_DIM_V9];
        let out_emb = embedded
            .predict_locus_batch_with_raw(&[(&tok_se, &g_emb), (&tok_me, &g_emb)])
            .unwrap();
        assert!((out_emb[0].1 - out_emb[0].0 / embedded.se_temperature()).abs() < 1e-5);
        assert!((out_emb[1].1 - out_emb[1].0 / embedded.temperature()).abs() < 1e-5);
    }

    fn build_synthetic_v9_cflw_bytes(temp: f32, se_temp: f32, with_pair_bias: bool) -> Vec<u8> {
        let base_bytes = build_synthetic_v8_cflw_bytes(temp, se_temp, 303);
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
                    vec![SCORER_MLP_DIM, SCORER_D_MODEL + PATH_GLOBAL_DIM_V9],
                    det_weights(SCORER_MLP_DIM * (SCORER_D_MODEL + PATH_GLOBAL_DIM_V9), 91),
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
    fn v9_36dim_pair_bias_equivariance_and_mega_locus_key_relations() {
        let blob = build_synthetic_v9_cflw_bytes(1.25, 0.5, true);
        let net = PathScorerNet::from_bytes(&blob).expect("load synthetic v9 PathScorerNet");
        assert_eq!(net.global_dim(), PATH_GLOBAL_DIM_V9);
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

        let mut g_a = [0.1_f32; PATH_GLOBAL_DIM_V9];
        let mut g_b = [0.5_f32; PATH_GLOBAL_DIM_V9];
        let mut g_c = [-0.2_f32; PATH_GLOBAL_DIM_V9];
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
        let mut mega_globs: Vec<[f32; PATH_GLOBAL_DIM_V9]> = Vec::with_capacity(140);
        let mut g0_vals: Vec<f32> = Vec::with_capacity(140);
        for i in 0..140 {
            let k = if i % 3 == 0 { 1 } else { 2 };
            mega_toks.push(vec![[((i as f32) * 0.02).sin(); PATH_TOKEN_DIM]; k]);
            let mut g = [0.2_f32; PATH_GLOBAL_DIM_V9];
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

        // v9 without pair_bias ignores pair_rel cleanly
        let blob_no_pb = build_synthetic_v9_cflw_bytes(1.25, 0.5, false);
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
}
