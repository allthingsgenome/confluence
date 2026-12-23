use crate::nn::cflw::{CflwWeights, NnError};
use crate::nn::layers::{sigmoid_slice, softmax_inplace, Linear, NORM_EPS};
use crate::nn::lc_kernels::{
    add_lc_inplace, conv1d_dw_k5_lc, conv1d_pw_lc, conv1d_stem_lc, heads_32_to_3_lc,
    heads_64_to_8_lc, layer_norm_lc_add_silu, layer_norm_lc_silu, silu_lc_inplace,
    transpose_cxl_to_lxc,
};
use crate::types::{FINE_WINDOW_LEN, NUM_BOUNDARY_CHANNELS};
use std::cell::RefCell;

pub const BOUNDARY_COARSE_CHANNELS: usize = 64;
pub const BOUNDARY_COARSE_DILATIONS: [usize; 8] = [1, 2, 4, 8, 16, 32, 64, 128];

pub const BOUNDARY_FINE_CHANNELS: usize = 32;
pub const BOUNDARY_FINE_DILATIONS: [usize; 6] = [1, 2, 4, 8, 16, 32];

const MAX_RETAINED_WORKSPACE_FLOATS: usize = BOUNDARY_COARSE_CHANNELS * 2048;

#[derive(Default)]
struct BoundaryWorkspace {
    in_lc: Vec<f32>,
    x: Vec<f32>,
    y: Vec<f32>,
    skip_sum: Vec<f32>,
}

impl BoundaryWorkspace {
    fn prepare_coarse(&mut self, in_total: usize, total: usize) {
        if self.in_lc.len() < in_total {
            self.in_lc.resize(in_total, 0.0);
        }
        if self.x.len() < total {
            self.x.resize(total, 0.0);
        }
        if self.y.len() < total {
            self.y.resize(total, 0.0);
        }
        if self.skip_sum.len() < total {
            self.skip_sum.resize(total, 0.0);
        }
        self.skip_sum[..total].fill(0.0);
    }

    fn prepare_fine(&mut self, in_total: usize, total: usize) {
        if self.in_lc.len() < in_total {
            self.in_lc.resize(in_total, 0.0);
        }
        if self.x.len() < total {
            self.x.resize(total, 0.0);
        }
        if self.y.len() < total {
            self.y.resize(total, 0.0);
        }
    }

    fn trim_if_oversized(&mut self) {
        for buf in [
            &mut self.in_lc,
            &mut self.x,
            &mut self.y,
            &mut self.skip_sum,
        ] {
            if buf.capacity() > MAX_RETAINED_WORKSPACE_FLOATS {
                buf.truncate(MAX_RETAINED_WORKSPACE_FLOATS);
                buf.shrink_to(MAX_RETAINED_WORKSPACE_FLOATS);
            }
        }
    }
}

thread_local! {
    static WORKSPACE: RefCell<BoundaryWorkspace> = RefCell::new(BoundaryWorkspace::default());
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct CoarseBoundaryOut {
    pub len: usize,
    pub tss_logits: Vec<f32>,
    pub tes_logits: Vec<f32>,
    pub ttz_logits: Vec<f32>,
    pub split_logits: Vec<f32>,
    pub tss_probs: Vec<f32>,
    pub tes_probs: Vec<f32>,
    pub ttz_probs: Vec<f32>,
    pub split_probs: Vec<f32>,
    /// Raw logits `[4, len]` (row-major by state class).
    pub state_logits: Vec<f32>,
    /// Per-position 4-class softmax probabilities (`len` entries).
    pub state_probs: Vec<[f32; 4]>,
    /// Post-fuse hidden features `[len, 64]` in canonical `5' -> 3'` order for fine FiLM conditioning.
    pub fused_lc: Vec<f32>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct FineBoundaryOut {
    pub len: usize,
    pub tss_logits: Vec<f32>,
    pub tes_logits: Vec<f32>,
    pub split_logits: Vec<f32>,
    pub tss_probs: Vec<f32>,
    pub tes_probs: Vec<f32>,
    pub split_probs: Vec<f32>,
}

#[derive(Clone, Debug)]
struct PackedDWResBlockLN {
    channels: usize,
    dilation: usize,
    /// Packed `[5, C]`
    dw_weight: Vec<f32>,
    ln1_weight: Vec<f32>,
    ln1_bias: Vec<f32>,
    /// Packed `[C, C]` (`[ic, oc]`)
    pw_weight: Vec<f32>,
    pw_bias: Vec<f32>,
    ln2_weight: Vec<f32>,
    ln2_bias: Vec<f32>,
}

impl PackedDWResBlockLN {
    fn from_cflw(
        w: &CflwWeights,
        prefix: &str,
        channels: usize,
        dilation: usize,
    ) -> Result<Self, NnError> {
        let dw_raw = w.get_tensor(&format!("{prefix}.dw.weight"), &[channels, 1, 5])?;
        let dw_weight = pack_dw_k5(&dw_raw, channels);
        let ln1_weight = w.get_tensor(&format!("{prefix}.ln1.weight"), &[channels])?;
        let ln1_bias = w.get_tensor(&format!("{prefix}.ln1.bias"), &[channels])?;
        let pw_raw = w.get_tensor(&format!("{prefix}.pw.weight"), &[channels, channels, 1])?;
        let pw_weight = pack_pw(&pw_raw, channels, channels);
        let pw_bias = w.get_tensor(&format!("{prefix}.pw.bias"), &[channels])?;
        let ln2_weight = w.get_tensor(&format!("{prefix}.ln2.weight"), &[channels])?;
        let ln2_bias = w.get_tensor(&format!("{prefix}.ln2.bias"), &[channels])?;
        Ok(Self {
            channels,
            dilation,
            dw_weight,
            ln1_weight,
            ln1_bias,
            pw_weight,
            pw_bias,
            ln2_weight,
            ln2_bias,
        })
    }

    /// Executes `DilatedDWResBlockLN` in `[L, C]`:
    /// - `dw_buf = silu(ln1(dw(x)))`
    /// - `out = silu(ln2(pw(dw_buf)) + x)`
    #[inline]
    fn forward_lc_into(&self, x: &[f32], len: usize, dw_buf: &mut [f32], out: &mut [f32]) {
        let c = self.channels;
        conv1d_dw_k5_lc(
            c,
            len,
            2 * self.dilation,
            self.dilation,
            &self.dw_weight,
            x,
            dw_buf,
        );
        layer_norm_lc_silu(c, NORM_EPS, &self.ln1_weight, &self.ln1_bias, dw_buf, len);
        conv1d_pw_lc(c, c, len, &self.pw_weight, &self.pw_bias, dw_buf, out);
        layer_norm_lc_add_silu(c, NORM_EPS, &self.ln2_weight, &self.ln2_bias, out, x, len);
    }
}

fn pack_stem(w: &[f32], out_c: usize, in_c: usize, k: usize) -> Vec<f32> {
    let mut dst = vec![0.0_f32; k * in_c * out_c];
    for oc in 0..out_c {
        for ic in 0..in_c {
            for kk in 0..k {
                dst[(kk * in_c + ic) * out_c + oc] = w[(oc * in_c + ic) * k + kk];
            }
        }
    }
    dst
}

fn pack_dw_k5(w: &[f32], c: usize) -> Vec<f32> {
    let mut dst = vec![0.0_f32; 5 * c];
    for ch in 0..c {
        for kk in 0..5 {
            dst[kk * c + ch] = w[ch * 5 + kk];
        }
    }
    dst
}

fn pack_pw(w: &[f32], out_c: usize, in_c: usize) -> Vec<f32> {
    let mut dst = vec![0.0_f32; in_c * out_c];
    for oc in 0..out_c {
        for ic in 0..in_c {
            dst[ic * out_c + oc] = w[oc * in_c + ic];
        }
    }
    dst
}

/// Pure-Rust BoundaryNet v5: 1D multi-scale dilated depthwise-separable ResNet with pointwise
/// LayerNorm and coarse-to-fine FiLM conditioning.
///
/// Architecture contract (must match `training/models.py` bit-for-bit):
/// - Coarse stem: `Conv1d(24 -> 64, k=7, pad=3, bias=false)` -> pointwise `LayerNorm(64)` -> `SiLU`
/// - Coarse blocks `0..8`: `DilatedDWResBlockLN(64, k=5, d=[1,2,4,8,16,32,64,128])`
/// - Multi-scale skip sum: `s = blocks[1] + blocks[3] + blocks[5] + blocks[7]`
///   -> `Conv1d(64 -> 64, k=1, bias=true)` -> `SiLU` -> `fused_lc [len * 64]`
/// - Coarse heads (`Conv1d(64 -> out_c, k=1, bias=true)`): `head_tss`, `head_tes`, `head_ttz`,
///   `head_split`, `head_state(4)`
/// - Fine stem: `Conv1d(24 -> 32, k=5, pad=2, bias=false)` -> pointwise `LayerNorm(32)` -> `SiLU`
/// - Fine FiLM: `fine.ctx_proj: Linear(64 -> 64, bias=true)` on center `coarse_ctx` (zeros if `None`),
///   `gamma = tanh(gb[..32]), beta = gb[32..]`, `h = h * (1 + gamma) + beta`
/// - Fine blocks `0..6`: `DilatedDWResBlockLN(32, k=5, d=[1,2,4,8,16,32])`
/// - Fine head: `Conv1d(32 -> 3, k=1, bias=true)` producing `[tss, tes, split]`
///
/// Weights are pre-packed at load time for channels-last `[L, C]` AVX-512F / AVX2+FMA execution.
#[derive(Clone, Debug)]
pub struct BoundaryNet {
    coarse_stem_weight: Vec<f32>,
    coarse_stem_ln_weight: Vec<f32>,
    coarse_stem_ln_bias: Vec<f32>,
    coarse_blocks: Vec<PackedDWResBlockLN>,
    coarse_fuse_weight: Vec<f32>,
    coarse_fuse_bias: Vec<f32>,
    coarse_heads_weight: Vec<f32>,
    coarse_heads_bias: [f32; 8],

    fine_stem_weight: Vec<f32>,
    fine_stem_ln_weight: Vec<f32>,
    fine_stem_ln_bias: Vec<f32>,
    fine_ctx_proj: Linear,
    fine_blocks: Vec<PackedDWResBlockLN>,
    fine_head_weight: Vec<f32>,
    fine_head_bias: [f32; 4],
}

impl BoundaryNet {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, NnError> {
        let cflw = CflwWeights::from_bytes(bytes)?;
        Self::from_cflw(&cflw)
    }

    pub fn from_cflw(w: &CflwWeights) -> Result<Self, NnError> {
        let c_coarse = BOUNDARY_COARSE_CHANNELS;

        let coarse_stem_raw = w.get_tensor(
            "coarse.stem.conv.weight",
            &[c_coarse, NUM_BOUNDARY_CHANNELS, 7],
        )?;
        let coarse_stem_weight = pack_stem(&coarse_stem_raw, c_coarse, NUM_BOUNDARY_CHANNELS, 7);
        let coarse_stem_ln_weight = w.get_tensor("coarse.stem.ln.weight", &[c_coarse])?;
        let coarse_stem_ln_bias = w.get_tensor("coarse.stem.ln.bias", &[c_coarse])?;

        let mut coarse_blocks = Vec::with_capacity(BOUNDARY_COARSE_DILATIONS.len());
        for (i, &d) in BOUNDARY_COARSE_DILATIONS.iter().enumerate() {
            coarse_blocks.push(PackedDWResBlockLN::from_cflw(
                w,
                &format!("coarse.blocks.{i}"),
                c_coarse,
                d,
            )?);
        }

        let coarse_fuse_raw = w.get_tensor("coarse.fuse.weight", &[c_coarse, c_coarse, 1])?;
        let coarse_fuse_weight = pack_pw(&coarse_fuse_raw, c_coarse, c_coarse);
        let coarse_fuse_bias = w.get_tensor("coarse.fuse.bias", &[c_coarse])?;

        let hw_tss = w.get_tensor("coarse.head_tss.weight", &[1, c_coarse, 1])?;
        let hb_tss = w.get_scalar("coarse.head_tss.bias")?;
        let hw_tes = w.get_tensor("coarse.head_tes.weight", &[1, c_coarse, 1])?;
        let hb_tes = w.get_scalar("coarse.head_tes.bias")?;
        let hw_ttz = w.get_tensor("coarse.head_ttz.weight", &[1, c_coarse, 1])?;
        let hb_ttz = w.get_scalar("coarse.head_ttz.bias")?;
        let hw_split = w.get_tensor("coarse.head_split.weight", &[1, c_coarse, 1])?;
        let hb_split = w.get_scalar("coarse.head_split.bias")?;
        let hw_state = w.get_tensor("coarse.head_state.weight", &[4, c_coarse, 1])?;
        let hb_state = w.get_tensor("coarse.head_state.bias", &[4])?;

        let mut coarse_heads_weight = vec![0.0_f32; c_coarse * 8];
        for ic in 0..c_coarse {
            let base = ic * 8;
            coarse_heads_weight[base] = hw_tss[ic];
            coarse_heads_weight[base + 1] = hw_tes[ic];
            coarse_heads_weight[base + 2] = hw_ttz[ic];
            coarse_heads_weight[base + 3] = hw_split[ic];
            coarse_heads_weight[base + 4] = hw_state[ic];
            coarse_heads_weight[base + 5] = hw_state[c_coarse + ic];
            coarse_heads_weight[base + 6] = hw_state[2 * c_coarse + ic];
            coarse_heads_weight[base + 7] = hw_state[3 * c_coarse + ic];
        }
        let coarse_heads_bias = [
            hb_tss,
            hb_tes,
            hb_ttz,
            hb_split,
            hb_state[0],
            hb_state[1],
            hb_state[2],
            hb_state[3],
        ];

        let c_fine = BOUNDARY_FINE_CHANNELS;

        let fine_stem_raw =
            w.get_tensor("fine.stem.conv.weight", &[c_fine, NUM_BOUNDARY_CHANNELS, 5])?;
        let fine_stem_weight = pack_stem(&fine_stem_raw, c_fine, NUM_BOUNDARY_CHANNELS, 5);
        let fine_stem_ln_weight = w.get_tensor("fine.stem.ln.weight", &[c_fine])?;
        let fine_stem_ln_bias = w.get_tensor("fine.stem.ln.bias", &[c_fine])?;
        let fine_ctx_proj = Linear::from_cflw(w, "fine.ctx_proj", c_coarse, 2 * c_fine)?;

        let mut fine_blocks = Vec::with_capacity(BOUNDARY_FINE_DILATIONS.len());
        for (i, &d) in BOUNDARY_FINE_DILATIONS.iter().enumerate() {
            fine_blocks.push(PackedDWResBlockLN::from_cflw(
                w,
                &format!("fine.blocks.{i}"),
                c_fine,
                d,
            )?);
        }

        let hw_fine = w.get_tensor("fine.head.weight", &[3, c_fine, 1])?;
        let hb_fine = w.get_tensor("fine.head.bias", &[3])?;
        let mut fine_head_weight = vec![0.0_f32; c_fine * 4];
        for ic in 0..c_fine {
            let base = ic * 4;
            fine_head_weight[base] = hw_fine[ic];
            fine_head_weight[base + 1] = hw_fine[c_fine + ic];
            fine_head_weight[base + 2] = hw_fine[2 * c_fine + ic];
        }
        let fine_head_bias = [hb_fine[0], hb_fine[1], hb_fine[2], 0.0];

        Ok(Self {
            coarse_stem_weight,
            coarse_stem_ln_weight,
            coarse_stem_ln_bias,
            coarse_blocks,
            coarse_fuse_weight,
            coarse_fuse_bias,
            coarse_heads_weight,
            coarse_heads_bias,
            fine_stem_weight,
            fine_stem_ln_weight,
            fine_stem_ln_bias,
            fine_ctx_proj,
            fine_blocks,
            fine_head_weight,
            fine_head_bias,
        })
    }

    /// Run coarse 10-bp boundary encoder on `[24, len]` features using reusable thread-local
    /// scratch buffers and channels-last `[L, C]` AVX-512F / AVX2+FMA kernels.
    pub fn forward_coarse(&self, features_24xl: &[f32], len: usize) -> CoarseBoundaryOut {
        assert_eq!(
            features_24xl.len(),
            NUM_BOUNDARY_CHANNELS * len,
            "expected {} features for len={len}, got {}",
            NUM_BOUNDARY_CHANNELS * len,
            features_24xl.len()
        );
        if len == 0 {
            return CoarseBoundaryOut::default();
        }

        let mut tss_logits = vec![0.0_f32; len];
        let mut tes_logits = vec![0.0_f32; len];
        let mut ttz_logits = vec![0.0_f32; len];
        let mut split_logits = vec![0.0_f32; len];
        let mut state_logits = vec![0.0_f32; 4 * len];
        let mut fused_lc = vec![0.0_f32; len * BOUNDARY_COARSE_CHANNELS];

        WORKSPACE.with(|cell| {
            let mut ws = cell.borrow_mut();
            let in_total = NUM_BOUNDARY_CHANNELS * len;
            let total = BOUNDARY_COARSE_CHANNELS * len;
            ws.prepare_coarse(total.max(in_total), total);
            let BoundaryWorkspace {
                ref mut in_lc,
                ref mut x,
                ref mut y,
                ref mut skip_sum,
            } = *ws;

            let x_slice = &mut x[..total];
            let y_slice = &mut y[..total];
            let skip_slice = &mut skip_sum[..total];

            transpose_cxl_to_lxc(NUM_BOUNDARY_CHANNELS, features_24xl, len, &mut in_lc[..in_total]);

            // Stem: conv -> ln -> silu (into x_slice)
            conv1d_stem_lc(
                NUM_BOUNDARY_CHANNELS,
                BOUNDARY_COARSE_CHANNELS,
                7,
                3,
                len,
                &self.coarse_stem_weight,
                &in_lc[..in_total],
                x_slice,
            );
            layer_norm_lc_silu(
                BOUNDARY_COARSE_CHANNELS,
                NORM_EPS,
                &self.coarse_stem_ln_weight,
                &self.coarse_stem_ln_bias,
                x_slice,
                len,
            );

            // Reuse in_lc as dw_buf across blocks 0..8
            let dw_buf = &mut in_lc[..total];
            let mut x_is_primary = true;
            for (idx, block) in self.coarse_blocks.iter().enumerate() {
                if x_is_primary {
                    block.forward_lc_into(x_slice, len, dw_buf, y_slice);
                    if idx == 1 || idx == 3 || idx == 5 || idx == 7 {
                        add_lc_inplace(skip_slice, y_slice);
                    }
                } else {
                    block.forward_lc_into(y_slice, len, dw_buf, x_slice);
                    if idx == 1 || idx == 3 || idx == 5 || idx == 7 {
                        add_lc_inplace(skip_slice, x_slice);
                    }
                }
                x_is_primary = !x_is_primary;
            }

            // Fuse: 1x1 conv + SiLU (into x_slice)
            conv1d_pw_lc(
                BOUNDARY_COARSE_CHANNELS,
                BOUNDARY_COARSE_CHANNELS,
                len,
                &self.coarse_fuse_weight,
                &self.coarse_fuse_bias,
                skip_slice,
                x_slice,
            );
            silu_lc_inplace(x_slice);

            fused_lc.copy_from_slice(x_slice);

            // All 5 heads fused in one streaming pass
            heads_64_to_8_lc(
                len,
                &self.coarse_heads_weight,
                &self.coarse_heads_bias,
                x_slice,
                &mut tss_logits,
                &mut tes_logits,
                &mut ttz_logits,
                &mut split_logits,
                &mut state_logits,
            );

            ws.trim_if_oversized();
        });

        let tss_probs = sigmoid_slice(&tss_logits);
        let tes_probs = sigmoid_slice(&tes_logits);
        let ttz_probs = sigmoid_slice(&ttz_logits);
        let split_probs = sigmoid_slice(&split_logits);

        let mut state_probs = Vec::with_capacity(len);
        for t in 0..len {
            let mut p = [
                state_logits[t],
                state_logits[len + t],
                state_logits[2 * len + t],
                state_logits[3 * len + t],
            ];
            softmax_inplace(&mut p);
            state_probs.push(p);
        }

        CoarseBoundaryOut {
            len,
            tss_logits,
            tes_logits,
            ttz_logits,
            split_logits,
            tss_probs,
            tes_probs,
            ttz_probs,
            split_probs,
            state_logits,
            state_probs,
            fused_lc,
        }
    }

    /// Run 1-bp fine refiner on standard 513-bp (`FINE_WINDOW_LEN`) `[24, 513]` window,
    /// optionally conditioned via FiLM on the center coarse fused vector (`[64]`, zeros if `None`).
    pub fn forward_fine(
        &self,
        features_24x513: &[f32],
        coarse_ctx: Option<&[f32]>,
    ) -> FineBoundaryOut {
        assert_eq!(
            features_24x513.len(),
            NUM_BOUNDARY_CHANNELS * FINE_WINDOW_LEN,
            "expected {} features for FINE_WINDOW_LEN={}, got {}",
            NUM_BOUNDARY_CHANNELS * FINE_WINDOW_LEN,
            FINE_WINDOW_LEN,
            features_24x513.len()
        );
        self.forward_fine_with_len(features_24x513, FINE_WINDOW_LEN, coarse_ctx)
    }

    /// Run 1-bp fine refiner on an arbitrary-length `[24, len]` window using reusable
    /// thread-local scratch buffers and channels-last `[L, C]` AVX-512F / AVX2+FMA kernels.
    pub fn forward_fine_with_len(
        &self,
        features_24xl: &[f32],
        len: usize,
        coarse_ctx: Option<&[f32]>,
    ) -> FineBoundaryOut {
        assert_eq!(
            features_24xl.len(),
            NUM_BOUNDARY_CHANNELS * len,
            "expected {} features for len={len}, got {}",
            NUM_BOUNDARY_CHANNELS * len,
            features_24xl.len()
        );
        if len == 0 {
            return FineBoundaryOut::default();
        }

        let zeros_ctx = [0.0_f32; BOUNDARY_COARSE_CHANNELS];
        let ctx = coarse_ctx.unwrap_or(&zeros_ctx);
        assert_eq!(
            ctx.len(),
            BOUNDARY_COARSE_CHANNELS,
            "expected coarse_ctx len={}, got {}",
            BOUNDARY_COARSE_CHANNELS,
            ctx.len()
        );
        let mut gb = [0.0_f32; 2 * BOUNDARY_FINE_CHANNELS];
        self.fine_ctx_proj.forward_into(ctx, &mut gb);
        let mut film_scale = [0.0_f32; BOUNDARY_FINE_CHANNELS];
        let mut film_shift = [0.0_f32; BOUNDARY_FINE_CHANNELS];
        for c in 0..BOUNDARY_FINE_CHANNELS {
            film_scale[c] = 1.0 + gb[c].tanh();
            film_shift[c] = gb[BOUNDARY_FINE_CHANNELS + c];
        }

        let mut tss_logits = vec![0.0_f32; len];
        let mut tes_logits = vec![0.0_f32; len];
        let mut split_logits = vec![0.0_f32; len];

        WORKSPACE.with(|cell| {
            let mut ws = cell.borrow_mut();
            let in_total = NUM_BOUNDARY_CHANNELS * len;
            let total = BOUNDARY_FINE_CHANNELS * len;
            ws.prepare_fine(total.max(in_total), total);
            let BoundaryWorkspace {
                ref mut in_lc,
                ref mut x,
                ref mut y,
                ..
            } = *ws;

            transpose_cxl_to_lxc(
                NUM_BOUNDARY_CHANNELS,
                features_24xl,
                len,
                &mut in_lc[..in_total],
            );

            let x_slice = &mut x[..total];
            let y_slice = &mut y[..total];

            // Stem: conv -> ln -> silu (into x_slice)
            conv1d_stem_lc(
                NUM_BOUNDARY_CHANNELS,
                BOUNDARY_FINE_CHANNELS,
                5,
                2,
                len,
                &self.fine_stem_weight,
                &in_lc[..in_total],
                x_slice,
            );
            layer_norm_lc_silu(
                BOUNDARY_FINE_CHANNELS,
                NORM_EPS,
                &self.fine_stem_ln_weight,
                &self.fine_stem_ln_bias,
                x_slice,
                len,
            );

            // Coarse-to-fine FiLM modulation immediately after fine stem
            for t in 0..len {
                let row = &mut x_slice[t * BOUNDARY_FINE_CHANNELS..(t + 1) * BOUNDARY_FINE_CHANNELS];
                for c in 0..BOUNDARY_FINE_CHANNELS {
                    row[c] = row[c] * film_scale[c] + film_shift[c];
                }
            }

            // Reuse in_lc as dw_buf across blocks 0..6
            let dw_buf = &mut in_lc[..total];
            let mut x_is_primary = true;
            for block in &self.fine_blocks {
                if x_is_primary {
                    block.forward_lc_into(x_slice, len, dw_buf, y_slice);
                } else {
                    block.forward_lc_into(y_slice, len, dw_buf, x_slice);
                }
                x_is_primary = !x_is_primary;
            }

            let final_feats = if x_is_primary { x_slice } else { y_slice };
            heads_32_to_3_lc(
                len,
                &self.fine_head_weight,
                &self.fine_head_bias,
                final_feats,
                &mut tss_logits,
                &mut tes_logits,
                &mut split_logits,
            );

            ws.trim_if_oversized();
        });

        let tss_probs = sigmoid_slice(&tss_logits);
        let tes_probs = sigmoid_slice(&tes_logits);
        let split_probs = sigmoid_slice(&split_logits);

        FineBoundaryOut {
            len,
            tss_logits,
            tes_logits,
            split_logits,
            tss_probs,
            tes_probs,
            split_probs,
        }
    }
}

#[cfg(test)]
pub(crate) fn build_synthetic_v5_cflw_bytes(seed_offset: usize) -> Vec<u8> {
    use half::f16;

    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let gen_vals = |n: usize, tag: usize, scale: f32, bias: f32| -> Vec<f32> {
        (0..n)
            .map(|i| {
                let x = ((i + 1) as f32) * 0.137 + ((tag + seed_offset + 1) as f32) * 0.713;
                x.sin() * scale + bias
            })
            .collect()
    };

    let mut tag = 0usize;
    let mut push = |name: String, shape: Vec<usize>, data: Vec<f32>| {
        let numel: usize = shape.iter().product();
        assert_eq!(numel, data.len(), "shape mismatch for {name}");
        tensors.push((name, shape, data));
    };

    let c_c = BOUNDARY_COARSE_CHANNELS;
    let c_f = BOUNDARY_FINE_CHANNELS;
    let in_c = NUM_BOUNDARY_CHANNELS;

    // Coarse stem
    push(
        "coarse.stem.conv.weight".into(),
        vec![c_c, in_c, 7],
        gen_vals(c_c * in_c * 7, { tag += 1; tag }, 0.08, 0.0),
    );
    push(
        "coarse.stem.ln.weight".into(),
        vec![c_c],
        gen_vals(c_c, { tag += 1; tag }, 0.15, 1.0),
    );
    push(
        "coarse.stem.ln.bias".into(),
        vec![c_c],
        gen_vals(c_c, { tag += 1; tag }, 0.1, 0.0),
    );

    // Coarse blocks 0..8
    for i in 0..BOUNDARY_COARSE_DILATIONS.len() {
        let p = format!("coarse.blocks.{i}");
        push(
            format!("{p}.dw.weight"),
            vec![c_c, 1, 5],
            gen_vals(c_c * 5, { tag += 1; tag }, 0.12, 0.0),
        );
        push(
            format!("{p}.ln1.weight"),
            vec![c_c],
            gen_vals(c_c, { tag += 1; tag }, 0.15, 1.0),
        );
        push(
            format!("{p}.ln1.bias"),
            vec![c_c],
            gen_vals(c_c, { tag += 1; tag }, 0.1, 0.0),
        );
        push(
            format!("{p}.pw.weight"),
            vec![c_c, c_c, 1],
            gen_vals(c_c * c_c, { tag += 1; tag }, 0.06, 0.0),
        );
        push(
            format!("{p}.pw.bias"),
            vec![c_c],
            gen_vals(c_c, { tag += 1; tag }, 0.05, 0.0),
        );
        push(
            format!("{p}.ln2.weight"),
            vec![c_c],
            gen_vals(c_c, { tag += 1; tag }, 0.15, 1.0),
        );
        push(
            format!("{p}.ln2.bias"),
            vec![c_c],
            gen_vals(c_c, { tag += 1; tag }, 0.1, 0.0),
        );
    }

    // Coarse fuse + 5 heads (keep split bias negative so synthetic tests do not spuriously split)
    push(
        "coarse.fuse.weight".into(),
        vec![c_c, c_c, 1],
        gen_vals(c_c * c_c, { tag += 1; tag }, 0.06, 0.0),
    );
    push(
        "coarse.fuse.bias".into(),
        vec![c_c],
        gen_vals(c_c, { tag += 1; tag }, 0.05, 0.0),
    );
    for (hname, b_val) in [
        ("head_tss", -0.5_f32),
        ("head_tes", 0.0_f32),
        ("head_ttz", -2.5_f32),
        ("head_split", -4.0_f32),
    ] {
        push(
            format!("coarse.{hname}.weight"),
            vec![1, c_c, 1],
            gen_vals(c_c, { tag += 1; tag }, 0.08, 0.0),
        );
        push(format!("coarse.{hname}.bias"), vec![1], vec![b_val]);
    }
    push(
        "coarse.head_state.weight".into(),
        vec![4, c_c, 1],
        gen_vals(4 * c_c, { tag += 1; tag }, 0.08, 0.0),
    );
    push(
        "coarse.head_state.bias".into(),
        vec![4],
        vec![0.4, -0.2, -0.1, -0.3],
    );

    // Fine stem + FiLM ctx_proj
    push(
        "fine.stem.conv.weight".into(),
        vec![c_f, in_c, 5],
        gen_vals(c_f * in_c * 5, { tag += 1; tag }, 0.08, 0.0),
    );
    push(
        "fine.stem.ln.weight".into(),
        vec![c_f],
        gen_vals(c_f, { tag += 1; tag }, 0.15, 1.0),
    );
    push(
        "fine.stem.ln.bias".into(),
        vec![c_f],
        gen_vals(c_f, { tag += 1; tag }, 0.1, 0.0),
    );
    push(
        "fine.ctx_proj.weight".into(),
        vec![2 * c_f, c_c],
        gen_vals(2 * c_f * c_c, { tag += 1; tag }, 0.08, 0.0),
    );
    push(
        "fine.ctx_proj.bias".into(),
        vec![2 * c_f],
        gen_vals(2 * c_f, { tag += 1; tag }, 0.12, 0.0),
    );

    // Fine blocks 0..6
    for i in 0..BOUNDARY_FINE_DILATIONS.len() {
        let p = format!("fine.blocks.{i}");
        push(
            format!("{p}.dw.weight"),
            vec![c_f, 1, 5],
            gen_vals(c_f * 5, { tag += 1; tag }, 0.12, 0.0),
        );
        push(
            format!("{p}.ln1.weight"),
            vec![c_f],
            gen_vals(c_f, { tag += 1; tag }, 0.15, 1.0),
        );
        push(
            format!("{p}.ln1.bias"),
            vec![c_f],
            gen_vals(c_f, { tag += 1; tag }, 0.1, 0.0),
        );
        push(
            format!("{p}.pw.weight"),
            vec![c_f, c_f, 1],
            gen_vals(c_f * c_f, { tag += 1; tag }, 0.06, 0.0),
        );
        push(
            format!("{p}.pw.bias"),
            vec![c_f],
            gen_vals(c_f, { tag += 1; tag }, 0.05, 0.0),
        );
        push(
            format!("{p}.ln2.weight"),
            vec![c_f],
            gen_vals(c_f, { tag += 1; tag }, 0.15, 1.0),
        );
        push(
            format!("{p}.ln2.bias"),
            vec![c_f],
            gen_vals(c_f, { tag += 1; tag }, 0.1, 0.0),
        );
    }

    // Fine head
    push(
        "fine.head.weight".into(),
        vec![3, c_f, 1],
        gen_vals(3 * c_f, { tag += 1; tag }, 0.08, 0.0),
    );
    push("fine.head.bias".into(), vec![3], vec![-0.5, 0.0, -4.0]);

    assert_eq!(tensors.len(), 120);

    let mut blob = Vec::new();
    blob.extend_from_slice(b"CFLW");
    blob.extend_from_slice(&1_u16.to_le_bytes());
    blob.extend_from_slice(&(tensors.len() as u32).to_le_bytes());
    for (name, shape, data) in &tensors {
        let nb = name.as_bytes();
        blob.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        blob.extend_from_slice(nb);
        blob.push(shape.len() as u8);
        for &d in shape {
            blob.extend_from_slice(&(d as u32).to_le_bytes());
        }
        blob.push(1); // f16
        for &v in data {
            blob.extend_from_slice(&f16::from_f32(v).to_le_bytes());
        }
    }
    blob
}

#[cfg(test)]
pub(crate) fn synthetic_v5_boundary_net() -> BoundaryNet {
    let bytes = build_synthetic_v5_cflw_bytes(0);
    BoundaryNet::from_bytes(&bytes).expect("load synthetic BoundaryNet v5")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v5_loads_synthetic_cflw_and_film_modulates_fine_output() {
        let bytes = build_synthetic_v5_cflw_bytes(7);
        let cflw = CflwWeights::from_bytes(&bytes).unwrap();
        assert_eq!(cflw.num_tensors(), 120);

        let net = BoundaryNet::from_bytes(&bytes).unwrap();
        assert_eq!(net.coarse_blocks.len(), 8);
        assert_eq!(net.fine_blocks.len(), 6);

        let len = 128;
        let feats: Vec<f32> = (0..NUM_BOUNDARY_CHANNELS * len)
            .map(|i| ((i as f32) * 0.073).sin() + 0.25)
            .collect();
        let out_c = net.forward_coarse(&feats, len);
        assert_eq!(out_c.len, len);
        assert_eq!(out_c.fused_lc.len(), len * BOUNDARY_COARSE_CHANNELS);
        assert!(out_c.fused_lc.iter().all(|v| v.is_finite()));

        let fine_feats: Vec<f32> = (0..NUM_BOUNDARY_CHANNELS * FINE_WINDOW_LEN)
            .map(|i| ((i as f32) * 0.041).cos() * 0.8)
            .collect();
        let out_f_none = net.forward_fine(&fine_feats, None);
        let zeros = [0.0_f32; BOUNDARY_COARSE_CHANNELS];
        let out_f_zeros = net.forward_fine(&fine_feats, Some(&zeros));
        assert_eq!(out_f_none.tss_logits, out_f_zeros.tss_logits);
        assert_eq!(out_f_none.tes_logits, out_f_zeros.tes_logits);
        assert_eq!(out_f_none.split_logits, out_f_zeros.split_logits);

        // Non-zero coarse context from center bin must genuinely modulate fine logits via FiLM!
        let ctx = &out_c.fused_lc[64 * BOUNDARY_COARSE_CHANNELS..65 * BOUNDARY_COARSE_CHANNELS];
        let out_f_ctx = net.forward_fine(&fine_feats, Some(ctx));
        let max_delta = out_f_ctx
            .tss_logits
            .iter()
            .zip(out_f_none.tss_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_delta > 1e-3,
            "expected coarse_ctx FiLM conditioning to change fine logits, got max_delta={max_delta}"
        );
    }

    #[test]
    fn v5_pointwise_layernorm_is_length_invariant_beyond_receptive_field() {
        // Because BoundaryNet v5 uses pointwise LayerNorm (no global spatial pooling across L),
        // an identical signal inside the interior of a shorter vs longer sequence (far from padding)
        // must produce identical coarse logits & fused_lc!
        // Fine RF is 257 bp (±128 bp), so compare len=400 vs len=700 at interior position t=200.
        let net = synthetic_v5_boundary_net();
        let len_short = 400;
        let len_long = 700;
        let mut f_short = vec![0.0_f32; NUM_BOUNDARY_CHANNELS * len_short];
        let mut f_long = vec![0.0_f32; NUM_BOUNDARY_CHANNELS * len_long];
        for c in 0..NUM_BOUNDARY_CHANNELS {
            for t in 0..len_short {
                let v = ((c as f32) * 0.21 + (t as f32) * 0.09).sin();
                f_short[c * len_short + t] = v;
                f_long[c * len_long + t] = v;
            }
            for t in len_short..len_long {
                // Vastly different signal in the tail (> 128 bp away from t=200)!
                f_long[c * len_long + t] = 50.0 * ((c as f32) + 1.0);
            }
        }
        let out_s = net.forward_fine_with_len(&f_short, len_short, None);
        let out_l = net.forward_fine_with_len(&f_long, len_long, None);
        // RF half-width = 2 (stem k=5) + 2*(1+2+4+8+16+32) = 128 bp; at t=200, 200+128 = 328 < 400!
        for t in 150..250 {
            assert!(
                (out_s.tss_logits[t] - out_l.tss_logits[t]).abs() < 1e-5,
                "length-invariance violated at t={t}: {} vs {}",
                out_s.tss_logits[t],
                out_l.tss_logits[t]
            );
        }
    }

    #[test]
    fn v5_cflw_pytorch_parity_check() {
        // Always runs synthetic roundtrip; if CONFLUENCE_V5_PARITY_DIR is set by pytest,
        // also loads PyTorch-exported v5 CFLW binary + golden outputs and verifies < 1e-4 parity.
        let dir_env = match std::env::var("CONFLUENCE_V5_PARITY_DIR") {
            Ok(v) if !v.is_empty() => std::path::PathBuf::from(v),
            _ => {
                let net = synthetic_v5_boundary_net();
                let x = vec![0.1_f32; NUM_BOUNDARY_CHANNELS * 32];
                let out = net.forward_coarse(&x, 32);
                assert_eq!(out.fused_lc.len(), 32 * BOUNDARY_COARSE_CHANNELS);
                return;
            }
        };

        let bin_bytes = std::fs::read(dir_env.join("bnet_v5.bin")).expect("read bnet_v5.bin");
        let net = BoundaryNet::from_bytes(&bin_bytes).expect("load PyTorch-exported v5 CFLW");
        let txt = std::fs::read_to_string(dir_env.join("golden_v5.txt")).expect("read golden");
        let lines: Vec<&str> = txt
            .lines()
            .map(|l| l.trim())
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .collect();

        let parse = |line: &str, prefix: &str| -> Vec<f32> {
            line.strip_prefix(prefix)
                .unwrap_or_else(|| panic!("expected prefix {prefix} in {line}"))
                .split_whitespace()
                .map(|t| t.parse::<f32>().unwrap())
                .collect()
        };
        let check = |label: &str, a: &[f32], b: &[f32]| {
            assert_eq!(a.len(), b.len(), "{label}: len mismatch");
            let max_d = a
                .iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0_f32, f32::max);
            assert!(max_d < 1e-4, "{label}: max_diff={max_d} >= 1e-4");
        };

        let mut i = 0usize;
        let mut last_fused: Option<(usize, Vec<f32>)> = None;
        while i < lines.len() {
            let parts: Vec<&str> = lines[i].split_whitespace().collect();
            match parts[0] {
                "COARSE" => {
                    let name = parts[1];
                    let len: usize = parts[2].parse().unwrap();
                    let inp = parse(lines[i + 1], "IN ");
                    let exp_tss = parse(lines[i + 2], "TSS ");
                    let exp_tes = parse(lines[i + 3], "TES ");
                    let exp_ttz = parse(lines[i + 4], "TTZ ");
                    let exp_split = parse(lines[i + 5], "SPLIT ");
                    let exp_state = parse(lines[i + 6], "STATE ");
                    let exp_fused = parse(lines[i + 7], "FUSED_LC ");

                    let out = net.forward_coarse(&inp, len);
                    check(&format!("{name}.tss"), &out.tss_logits, &exp_tss);
                    check(&format!("{name}.tes"), &out.tes_logits, &exp_tes);
                    check(&format!("{name}.ttz"), &out.ttz_logits, &exp_ttz);
                    check(&format!("{name}.split"), &out.split_logits, &exp_split);
                    let got_state: Vec<f32> = out
                        .state_probs
                        .iter()
                        .flat_map(|s| s.iter().copied())
                        .collect();
                    check(&format!("{name}.state"), &got_state, &exp_state);
                    check(&format!("{name}.fused_lc"), &out.fused_lc, &exp_fused);
                    last_fused = Some((len, out.fused_lc));
                    i += 8;
                }
                "FINE" => {
                    let name = parts[1];
                    let ctx_mode = parts[2];
                    let inp = parse(lines[i + 1], "IN ");
                    let exp_tss = parse(lines[i + 2], "TSS ");
                    let exp_tes = parse(lines[i + 3], "TES ");
                    let exp_split = parse(lines[i + 4], "SPLIT ");

                    let out = if ctx_mode == "none" {
                        net.forward_fine(&inp, None)
                    } else {
                        let bin_idx: usize = ctx_mode.parse().unwrap();
                        let (_clen, ref flc) = last_fused.as_ref().expect("COARSE before FINE");
                        let ctx = &flc[bin_idx * BOUNDARY_COARSE_CHANNELS
                            ..(bin_idx + 1) * BOUNDARY_COARSE_CHANNELS];
                        net.forward_fine(&inp, Some(ctx))
                    };
                    check(&format!("{name}.tss"), &out.tss_logits, &exp_tss);
                    check(&format!("{name}.tes"), &out.tes_logits, &exp_tes);
                    check(&format!("{name}.split"), &out.split_logits, &exp_split);
                    i += 5;
                }
                other => panic!("unexpected directive {other}"),
            }
        }
    }
}
