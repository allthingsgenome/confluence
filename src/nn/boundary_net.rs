use crate::nn::cflw::{CflwWeights, NnError};
use crate::nn::layers::{sigmoid_slice, softmax_inplace, NORM_EPS};
use crate::nn::lc_kernels::{
    add_lc_inplace, conv1d_dw_k5_lc, conv1d_pw_lc, conv1d_stem_lc, group_norm_lc_add_silu,
    group_norm_lc_silu, heads_32_to_3_lc, heads_64_to_8_lc, silu_lc_inplace,
    transpose_16xl_to_lx16,
};
use crate::types::{FINE_WINDOW_LEN, NUM_BOUNDARY_CHANNELS};
use std::cell::RefCell;

pub const BOUNDARY_COARSE_CHANNELS: usize = 64;
pub const BOUNDARY_COARSE_GROUPS: usize = 8;
pub const BOUNDARY_COARSE_DILATIONS: [usize; 6] = [1, 2, 4, 8, 16, 32];

pub const BOUNDARY_FINE_CHANNELS: usize = 32;
pub const BOUNDARY_FINE_GROUPS: usize = 4;
pub const BOUNDARY_FINE_DILATIONS: [usize; 3] = [1, 2, 4];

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
struct PackedDWResBlock {
    channels: usize,
    groups: usize,
    dilation: usize,
    /// Packed `[5, C]`
    dw_weight: Vec<f32>,
    gn1_weight: Vec<f32>,
    gn1_bias: Vec<f32>,
    /// Packed `[C, C]` (`[ic, oc]`)
    pw_weight: Vec<f32>,
    pw_bias: Vec<f32>,
    gn2_weight: Vec<f32>,
    gn2_bias: Vec<f32>,
}

impl PackedDWResBlock {
    fn from_cflw(
        w: &CflwWeights,
        prefix: &str,
        channels: usize,
        dilation: usize,
        groups: usize,
    ) -> Result<Self, NnError> {
        let dw_raw = w.get_tensor(&format!("{prefix}.dw.weight"), &[channels, 1, 5])?;
        let dw_weight = pack_dw_k5(&dw_raw, channels);
        let gn1_weight = w.get_tensor(&format!("{prefix}.gn1.weight"), &[channels])?;
        let gn1_bias = w.get_tensor(&format!("{prefix}.gn1.bias"), &[channels])?;
        let pw_raw = w.get_tensor(&format!("{prefix}.pw.weight"), &[channels, channels, 1])?;
        let pw_weight = pack_pw(&pw_raw, channels, channels);
        let pw_bias = w.get_tensor(&format!("{prefix}.pw.bias"), &[channels])?;
        let gn2_weight = w.get_tensor(&format!("{prefix}.gn2.weight"), &[channels])?;
        let gn2_bias = w.get_tensor(&format!("{prefix}.gn2.bias"), &[channels])?;
        Ok(Self {
            channels,
            groups,
            dilation,
            dw_weight,
            gn1_weight,
            gn1_bias,
            pw_weight,
            pw_bias,
            gn2_weight,
            gn2_bias,
        })
    }

    /// Executes `ResBlock` in `[L, C]`:
    /// - `y = silu(gn1(dw(x)))` (in `y`, then in-place `gn1+silu`)
    /// - `x_next = silu(gn2(pw(y)) + x)` (wait: we write `pw(y)` into a second buffer?
    ///   Notice `x` is needed for residual add `pw(y) + x`! Since `dw(x)` is written into `y`,
    ///   we can NOT overwrite `x` before `gn2(pw(y)) + x`, UNLESS we use `scratch` or write `pw(y)`
    ///   into `scratch`! Wait: `y` holds `dw(x)`, `scratch` holds `pw(y)`, and `out` can be `scratch`
    ///   after `gn2+add(x)+silu`! So 3 buffers (`x`, `y`, `scratch`) suffice with zero extra copies!)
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
        group_norm_lc_silu(
            self.groups,
            c,
            NORM_EPS,
            &self.gn1_weight,
            &self.gn1_bias,
            dw_buf,
            len,
        );
        conv1d_pw_lc(c, c, len, &self.pw_weight, &self.pw_bias, dw_buf, out);
        group_norm_lc_add_silu(
            self.groups,
            c,
            NORM_EPS,
            &self.gn2_weight,
            &self.gn2_bias,
            out,
            x,
            len,
        );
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

/// Pure-Rust 1D multi-scale dilated depthwise-separable ResNet.
///
/// Architecture contract (must match `training/models.py` bit-for-bit):
/// - Coarse stem: `Conv1d(16 -> 64, k=7, pad=3, bias=false)` -> `GroupNorm(8, 64)` -> `SiLU`
/// - Coarse blocks `0..6`: `DilatedDWResBlock(64, k=5, d=[1,2,4,8,16,32], groups=8)`
/// - Multi-scale skip sum: `s = blocks[1] + blocks[3] + blocks[5]` -> `Conv1d(64 -> 64, k=1, bias=true)` -> `SiLU`
/// - Coarse heads (`Conv1d(64 -> out_c, k=1, bias=true)`): `head_tss`, `head_tes`, `head_ttz`, `head_split`, `head_state(4)`
/// - Fine stem: `Conv1d(16 -> 32, k=5, pad=2, bias=false)` -> `GroupNorm(4, 32)` -> `SiLU`
/// - Fine blocks `0..3`: `DilatedDWResBlock(32, k=5, d=[1,2,4], groups=4)`
/// - Fine head: `Conv1d(32 -> 3, k=1, bias=true)` producing `[tss, tes, split]`
///
/// Weights are pre-packed at load time for channels-last `[L, C]` AVX-512F / AVX2+FMA execution.
#[derive(Clone, Debug)]
pub struct BoundaryNet {
    coarse_stem_weight: Vec<f32>,
    coarse_stem_gn_weight: Vec<f32>,
    coarse_stem_gn_bias: Vec<f32>,
    coarse_blocks: Vec<PackedDWResBlock>,
    coarse_fuse_weight: Vec<f32>,
    coarse_fuse_bias: Vec<f32>,
    coarse_heads_weight: Vec<f32>,
    coarse_heads_bias: [f32; 8],

    fine_stem_weight: Vec<f32>,
    fine_stem_gn_weight: Vec<f32>,
    fine_stem_gn_bias: Vec<f32>,
    fine_blocks: Vec<PackedDWResBlock>,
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
        let g_coarse = BOUNDARY_COARSE_GROUPS;

        let coarse_stem_raw = w.get_tensor(
            "coarse.stem.conv.weight",
            &[c_coarse, NUM_BOUNDARY_CHANNELS, 7],
        )?;
        let coarse_stem_weight = pack_stem(&coarse_stem_raw, c_coarse, NUM_BOUNDARY_CHANNELS, 7);
        let coarse_stem_gn_weight = w.get_tensor("coarse.stem.gn.weight", &[c_coarse])?;
        let coarse_stem_gn_bias = w.get_tensor("coarse.stem.gn.bias", &[c_coarse])?;

        let mut coarse_blocks = Vec::with_capacity(BOUNDARY_COARSE_DILATIONS.len());
        for (i, &d) in BOUNDARY_COARSE_DILATIONS.iter().enumerate() {
            coarse_blocks.push(PackedDWResBlock::from_cflw(
                w,
                &format!("coarse.blocks.{i}"),
                c_coarse,
                d,
                g_coarse,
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
        let g_fine = BOUNDARY_FINE_GROUPS;

        let fine_stem_raw =
            w.get_tensor("fine.stem.conv.weight", &[c_fine, NUM_BOUNDARY_CHANNELS, 5])?;
        let fine_stem_weight = pack_stem(&fine_stem_raw, c_fine, NUM_BOUNDARY_CHANNELS, 5);
        let fine_stem_gn_weight = w.get_tensor("fine.stem.gn.weight", &[c_fine])?;
        let fine_stem_gn_bias = w.get_tensor("fine.stem.gn.bias", &[c_fine])?;

        let mut fine_blocks = Vec::with_capacity(BOUNDARY_FINE_DILATIONS.len());
        for (i, &d) in BOUNDARY_FINE_DILATIONS.iter().enumerate() {
            fine_blocks.push(PackedDWResBlock::from_cflw(
                w,
                &format!("fine.blocks.{i}"),
                c_fine,
                d,
                g_fine,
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
            coarse_stem_gn_weight,
            coarse_stem_gn_bias,
            coarse_blocks,
            coarse_fuse_weight,
            coarse_fuse_bias,
            coarse_heads_weight,
            coarse_heads_bias,
            fine_stem_weight,
            fine_stem_gn_weight,
            fine_stem_gn_bias,
            fine_blocks,
            fine_head_weight,
            fine_head_bias,
        })
    }

    /// Run coarse 10-bp boundary encoder on `[16, len]` features using reusable thread-local
    /// scratch buffers and channels-last `[L, C]` AVX-512F / AVX2+FMA kernels.
    pub fn forward_coarse(&self, features_16xl: &[f32], len: usize) -> CoarseBoundaryOut {
        assert_eq!(
            features_16xl.len(),
            NUM_BOUNDARY_CHANNELS * len,
            "expected {} features for len={len}, got {}",
            NUM_BOUNDARY_CHANNELS * len,
            features_16xl.len()
        );
        if len == 0 {
            return CoarseBoundaryOut::default();
        }

        let mut tss_logits = vec![0.0_f32; len];
        let mut tes_logits = vec![0.0_f32; len];
        let mut ttz_logits = vec![0.0_f32; len];
        let mut split_logits = vec![0.0_f32; len];
        let mut state_logits = vec![0.0_f32; 4 * len];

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

            transpose_16xl_to_lx16(features_16xl, len, &mut in_lc[..in_total]);

            // Stem: conv -> gn -> silu (into x_slice)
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
            group_norm_lc_silu(
                BOUNDARY_COARSE_GROUPS,
                BOUNDARY_COARSE_CHANNELS,
                NORM_EPS,
                &self.coarse_stem_gn_weight,
                &self.coarse_stem_gn_bias,
                x_slice,
                len,
            );

            // Reuse in_lc as dw_buf across blocks 0..6
            let dw_buf = &mut in_lc[..total];
            let mut x_is_primary = true;
            for (idx, block) in self.coarse_blocks.iter().enumerate() {
                if x_is_primary {
                    block.forward_lc_into(x_slice, len, dw_buf, y_slice);
                    if idx == 1 || idx == 3 || idx == 5 {
                        add_lc_inplace(skip_slice, y_slice);
                    }
                } else {
                    block.forward_lc_into(y_slice, len, dw_buf, x_slice);
                    if idx == 1 || idx == 3 || idx == 5 {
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
        }
    }

    /// Run 1-bp fine refiner on standard 513-bp (`FINE_WINDOW_LEN`) `[16, 513]` window.
    pub fn forward_fine(&self, features_16x513: &[f32]) -> FineBoundaryOut {
        assert_eq!(
            features_16x513.len(),
            NUM_BOUNDARY_CHANNELS * FINE_WINDOW_LEN,
            "expected {} features for FINE_WINDOW_LEN={}, got {}",
            NUM_BOUNDARY_CHANNELS * FINE_WINDOW_LEN,
            FINE_WINDOW_LEN,
            features_16x513.len()
        );
        self.forward_fine_with_len(features_16x513, FINE_WINDOW_LEN)
    }

    /// Run 1-bp fine refiner on an arbitrary-length `[16, len]` window using reusable
    /// thread-local scratch buffers and channels-last `[L, C]` AVX-512F / AVX2+FMA kernels.
    pub fn forward_fine_with_len(&self, features_16xl: &[f32], len: usize) -> FineBoundaryOut {
        assert_eq!(
            features_16xl.len(),
            NUM_BOUNDARY_CHANNELS * len,
            "expected {} features for len={len}, got {}",
            NUM_BOUNDARY_CHANNELS * len,
            features_16xl.len()
        );
        if len == 0 {
            return FineBoundaryOut::default();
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

            transpose_16xl_to_lx16(features_16xl, len, &mut in_lc[..in_total]);

            let x_slice = &mut x[..total];
            let y_slice = &mut y[..total];

            // Stem: conv -> gn -> silu (into x_slice)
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
            group_norm_lc_silu(
                BOUNDARY_FINE_GROUPS,
                BOUNDARY_FINE_CHANNELS,
                NORM_EPS,
                &self.fine_stem_gn_weight,
                &self.fine_stem_gn_bias,
                x_slice,
                len,
            );

            // Reuse in_lc as dw_buf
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
