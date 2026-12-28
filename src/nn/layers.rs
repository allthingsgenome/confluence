use crate::nn::cflw::{CflwWeights, NnError};
use crate::nn::simd;

pub const NORM_EPS: f32 = 1e-5;

#[inline]
pub fn silu(x: f32) -> f32 {
    simd::scalar::silu(x)
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    simd::scalar::sigmoid(x)
}

#[inline]
pub fn silu_inplace(xs: &mut [f32]) {
    simd::silu_inplace(xs);
}

#[inline]
pub fn sigmoid_into(xs: &[f32], out: &mut [f32]) {
    simd::sigmoid_into(xs, out);
}

#[inline]
pub fn sigmoid_slice(xs: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0_f32; xs.len()];
    simd::sigmoid_into(xs, &mut out);
    out
}

pub fn softmax_inplace(xs: &mut [f32]) {
    if xs.is_empty() {
        return;
    }
    let mut max_val = f32::NEG_INFINITY;
    for &x in xs.iter() {
        if x > max_val {
            max_val = x;
        }
    }
    if !max_val.is_finite() {
        let uniform = 1.0 / (xs.len() as f32);
        xs.fill(uniform);
        return;
    }
    let mut sum = 0.0_f64;
    for x in xs.iter_mut() {
        let e = ((*x - max_val) as f64).exp();
        *x = e as f32;
        sum += e;
    }
    let inv_sum = if sum > 0.0 { (1.0 / sum) as f32 } else { 0.0 };
    for x in xs.iter_mut() {
        *x *= inv_sum;
    }
}

/// Fast dot product with AVX2+FMA dispatch and 4-way unrolled scalar fallback.
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    simd::dot_f32(a, b)
}

/// Unbatched 1D convolution operating on contiguous `[C, L]` buffers.
#[derive(Clone, Debug)]
pub struct Conv1d {
    pub in_c: usize,
    pub out_c: usize,
    pub kernel_size: usize,
    pub padding: usize,
    pub dilation: usize,
    pub groups: usize,
    /// Shape `[out_c, in_c / groups, kernel_size]`
    pub weight: Vec<f32>,
    /// Optional shape `[out_c]`
    pub bias: Option<Vec<f32>>,
}

impl Conv1d {
    #[allow(clippy::too_many_arguments)]
    pub fn from_cflw(
        weights: &CflwWeights,
        weight_name: &str,
        bias_name: Option<&str>,
        in_c: usize,
        out_c: usize,
        kernel_size: usize,
        padding: usize,
        dilation: usize,
        groups: usize,
    ) -> Result<Self, NnError> {
        if groups == 0 || !in_c.is_multiple_of(groups) || !out_c.is_multiple_of(groups) {
            return Err(NnError::InvalidConfig(format!(
                "Conv1d '{weight_name}': invalid groups={groups} for in_c={in_c}, out_c={out_c}"
            )));
        }
        let ic_per_group = in_c / groups;
        let weight = weights.get_tensor(weight_name, &[out_c, ic_per_group, kernel_size])?;
        let bias = match bias_name {
            Some(bn) => Some(weights.get_tensor(bn, &[out_c])?),
            None => None,
        };
        Ok(Self {
            in_c,
            out_c,
            kernel_size,
            padding,
            dilation,
            groups,
            weight,
            bias,
        })
    }

    #[inline]
    pub fn out_len(&self, in_len: usize) -> usize {
        if in_len == 0 || self.kernel_size == 0 {
            return 0;
        }
        let eff_k = self.dilation * (self.kernel_size - 1) + 1;
        let padded = in_len + 2 * self.padding;
        if padded < eff_k {
            0
        } else {
            padded - eff_k + 1
        }
    }

    pub fn forward(&self, input: &[f32], in_len: usize) -> Vec<f32> {
        let out_len = self.out_len(in_len);
        let mut out = vec![0.0_f32; self.out_c * out_len];
        self.forward_into(input, in_len, &mut out);
        out
    }

    pub fn forward_into(&self, input: &[f32], in_len: usize, out: &mut [f32]) {
        let out_len = self.out_len(in_len);
        assert_eq!(input.len(), self.in_c * in_len);
        assert_eq!(out.len(), self.out_c * out_len);
        if out_len == 0 {
            return;
        }

        let bias = self.bias.as_deref();

        // Fast path 1: Pointwise 1x1 dense convolution (k=1, pad=0, dil=1, groups=1)
        if self.kernel_size == 1 && self.padding == 0 && self.dilation == 1 && self.groups == 1 {
            simd::conv1d_pointwise_into(
                self.in_c,
                self.out_c,
                in_len,
                &self.weight,
                bias,
                input,
                out,
            );
            return;
        }

        // Fast path 2: Depthwise convolution (groups == in_c == out_c)
        if self.groups == self.in_c && self.groups == self.out_c {
            if self.kernel_size == 5 {
                simd::conv1d_depthwise_k5_into(
                    self.out_c,
                    in_len,
                    out_len,
                    self.padding,
                    self.dilation,
                    &self.weight,
                    bias,
                    input,
                    out,
                );
            } else {
                simd::conv1d_general_into(
                    self.in_c,
                    self.out_c,
                    self.kernel_size,
                    self.padding,
                    self.dilation,
                    self.groups,
                    in_len,
                    out_len,
                    &self.weight,
                    bias,
                    input,
                    out,
                );
            }
            return;
        }

        // General grouped / dense Conv1d (AVX2+FMA fast path for dense d=1 stems)
        simd::conv1d_general_into(
            self.in_c,
            self.out_c,
            self.kernel_size,
            self.padding,
            self.dilation,
            self.groups,
            in_len,
            out_len,
            &self.weight,
            bias,
            input,
            out,
        );
    }
}

/// GroupNorm over `[num_channels, len]` with `eps = 1e-5` and affine `weight`, `bias`.
#[derive(Clone, Debug)]
pub struct GroupNorm {
    pub num_groups: usize,
    pub num_channels: usize,
    pub eps: f32,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

impl GroupNorm {
    pub fn from_cflw(
        weights: &CflwWeights,
        prefix: &str,
        num_groups: usize,
        num_channels: usize,
    ) -> Result<Self, NnError> {
        if num_groups == 0 || !num_channels.is_multiple_of(num_groups) {
            return Err(NnError::InvalidConfig(format!(
                "GroupNorm '{prefix}': num_channels={num_channels} not divisible by num_groups={num_groups}"
            )));
        }
        let weight = weights.get_tensor(&format!("{prefix}.weight"), &[num_channels])?;
        let bias = weights.get_tensor(&format!("{prefix}.bias"), &[num_channels])?;
        Ok(Self {
            num_groups,
            num_channels,
            eps: NORM_EPS,
            weight,
            bias,
        })
    }

    pub fn forward_inplace(&self, data: &mut [f32], len: usize) {
        assert_eq!(data.len(), self.num_channels * len);
        simd::group_norm_inplace(
            self.num_groups,
            self.num_channels,
            self.eps,
            &self.weight,
            &self.bias,
            data,
            len,
        );
    }

    pub fn forward_inplace_silu(&self, data: &mut [f32], len: usize) {
        assert_eq!(data.len(), self.num_channels * len);
        simd::group_norm_inplace_silu(
            self.num_groups,
            self.num_channels,
            self.eps,
            &self.weight,
            &self.bias,
            data,
            len,
        );
    }

    pub fn forward_inplace_add_silu(&self, data: &mut [f32], residual: &[f32], len: usize) {
        assert_eq!(data.len(), self.num_channels * len);
        assert_eq!(residual.len(), self.num_channels * len);
        simd::group_norm_inplace_add_silu(
            self.num_groups,
            self.num_channels,
            self.eps,
            &self.weight,
            &self.bias,
            data,
            residual,
            len,
        );
    }
}

/// LayerNorm over trailing `[dim]` vector with `eps = 1e-5` and affine `weight`, `bias`.
#[derive(Clone, Debug)]
pub struct LayerNorm {
    pub dim: usize,
    pub eps: f32,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

impl LayerNorm {
    pub fn from_cflw(weights: &CflwWeights, prefix: &str, dim: usize) -> Result<Self, NnError> {
        let weight = weights.get_tensor(&format!("{prefix}.weight"), &[dim])?;
        let bias = weights.get_tensor(&format!("{prefix}.bias"), &[dim])?;
        Ok(Self {
            dim,
            eps: NORM_EPS,
            weight,
            bias,
        })
    }

    pub fn forward_into(&self, input: &[f32], out: &mut [f32]) {
        assert_eq!(input.len(), self.dim);
        assert_eq!(out.len(), self.dim);
        simd::layer_norm_into(self.dim, self.eps, &self.weight, &self.bias, input, out);
    }

    pub fn forward_inplace(&self, data: &mut [f32]) {
        assert_eq!(data.len(), self.dim);
        simd::layer_norm_inplace(self.dim, self.eps, &self.weight, &self.bias, data);
    }

    #[inline]
    pub fn forward_batch_into(&self, inputs: &[f32], n_tokens: usize, outs: &mut [f32]) {
        simd::layer_norm_batch_into(
            self.dim,
            self.eps,
            &self.weight,
            &self.bias,
            inputs,
            outs,
            n_tokens,
        );
    }

    #[inline]
    pub fn forward_batch_silu_into(&self, inputs: &[f32], n_tokens: usize, outs: &mut [f32]) {
        simd::layer_norm_batch_silu_into(
            self.dim,
            self.eps,
            &self.weight,
            &self.bias,
            inputs,
            outs,
            n_tokens,
        );
    }

    #[inline]
    pub fn forward_batch_silu_inplace(&self, data: &mut [f32], n_tokens: usize) {
        simd::layer_norm_batch_silu_inplace(
            self.dim,
            self.eps,
            &self.weight,
            &self.bias,
            data,
            n_tokens,
        );
    }
}

/// Dense Linear layer `y = x W^T + b` with `weight [out_dim, in_dim]`, `bias [out_dim]`.
#[derive(Clone, Debug)]
pub struct Linear {
    pub in_dim: usize,
    pub out_dim: usize,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
    pub(crate) packed_avx512: Vec<f32>,
}

pub(crate) fn pack_linear_16(weight: &[f32], in_dim: usize, out_dim: usize) -> Vec<f32> {
    if !out_dim.is_multiple_of(16) || out_dim == 0 || in_dim == 0 {
        return Vec::new();
    }
    let n_blk = out_dim / 16;
    let mut packed = vec![0.0_f32; out_dim * in_dim];
    for ob in 0..n_blk {
        let dst_blk = &mut packed[ob * in_dim * 16..(ob + 1) * in_dim * 16];
        for ic in 0..in_dim {
            let dst = &mut dst_blk[ic * 16..(ic + 1) * 16];
            for k in 0..16 {
                dst[k] = weight[(ob * 16 + k) * in_dim + ic];
            }
        }
    }
    packed
}

impl Linear {
    pub fn from_cflw(
        weights: &CflwWeights,
        prefix: &str,
        in_dim: usize,
        out_dim: usize,
    ) -> Result<Self, NnError> {
        let weight = weights.get_tensor(&format!("{prefix}.weight"), &[out_dim, in_dim])?;
        let bias = weights.get_tensor(&format!("{prefix}.bias"), &[out_dim])?;
        let packed_avx512 = pack_linear_16(&weight, in_dim, out_dim);
        Ok(Self {
            in_dim,
            out_dim,
            weight,
            bias,
            packed_avx512,
        })
    }

    pub fn from_cflw_no_bias(
        weights: &CflwWeights,
        prefix: &str,
        in_dim: usize,
        out_dim: usize,
    ) -> Result<Self, NnError> {
        let weight = weights.get_tensor(&format!("{prefix}.weight"), &[out_dim, in_dim])?;
        let packed_avx512 = pack_linear_16(&weight, in_dim, out_dim);
        Ok(Self {
            in_dim,
            out_dim,
            weight,
            bias: vec![0.0_f32; out_dim],
            packed_avx512,
        })
    }

    #[inline]
    pub fn forward_into(&self, input: &[f32], out: &mut [f32]) {
        assert_eq!(input.len(), self.in_dim);
        assert_eq!(out.len(), self.out_dim);
        if !self.packed_avx512.is_empty() && simd::has_avx512f_fma() {
            simd::linear_packed16_batch_into(
                self.in_dim,
                self.out_dim,
                1,
                &self.packed_avx512,
                &self.bias,
                input,
                out,
            );
            return;
        }
        simd::linear_into(
            self.in_dim,
            self.out_dim,
            &self.weight,
            &self.bias,
            input,
            out,
        );
    }

    #[inline]
    pub fn forward_batch_into(&self, inputs: &[f32], n_tokens: usize, outs: &mut [f32]) {
        assert_eq!(inputs.len(), n_tokens * self.in_dim);
        assert_eq!(outs.len(), n_tokens * self.out_dim);
        if !self.packed_avx512.is_empty() && simd::has_avx512f_fma() {
            simd::linear_packed16_batch_into(
                self.in_dim,
                self.out_dim,
                n_tokens,
                &self.packed_avx512,
                &self.bias,
                inputs,
                outs,
            );
            return;
        }
        simd::linear_batch_into(
            self.in_dim,
            self.out_dim,
            n_tokens,
            &self.weight,
            &self.bias,
            inputs,
            outs,
        );
    }

    #[inline]
    pub fn forward_batch_silu_into(&self, inputs: &[f32], n_tokens: usize, outs: &mut [f32]) {
        assert_eq!(inputs.len(), n_tokens * self.in_dim);
        assert_eq!(outs.len(), n_tokens * self.out_dim);
        if !self.packed_avx512.is_empty() && simd::has_avx512f_fma() {
            simd::linear_packed16_batch_silu_into(
                self.in_dim,
                self.out_dim,
                n_tokens,
                &self.packed_avx512,
                &self.bias,
                inputs,
                outs,
            );
            return;
        }
        simd::linear_batch_into(
            self.in_dim,
            self.out_dim,
            n_tokens,
            &self.weight,
            &self.bias,
            inputs,
            outs,
        );
        silu_inplace(outs);
    }

    #[inline]
    pub fn forward_batch_add_into(&self, inputs: &[f32], n_tokens: usize, outs: &mut [f32]) {
        assert_eq!(inputs.len(), n_tokens * self.in_dim);
        assert_eq!(outs.len(), n_tokens * self.out_dim);
        if !self.packed_avx512.is_empty() && simd::has_avx512f_fma() {
            simd::linear_packed16_batch_add_into(
                self.in_dim,
                self.out_dim,
                n_tokens,
                &self.packed_avx512,
                &self.bias,
                inputs,
                outs,
            );
            return;
        }
        for t in 0..n_tokens {
            let inp = &inputs[t * self.in_dim..(t + 1) * self.in_dim];
            let out_row = &mut outs[t * self.out_dim..(t + 1) * self.out_dim];
            for (oc, dst) in out_row.iter_mut().enumerate() {
                let wr = &self.weight[oc * self.in_dim..(oc + 1) * self.in_dim];
                *dst += self.bias[oc] + dot_f32(wr, inp);
            }
        }
    }

    pub fn forward(&self, input: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0_f32; self.out_dim];
        self.forward_into(input, &mut out);
        out
    }
}

/// Dilated Depthwise-Separable Residual Block:
///
/// `y = silu(gn1(dw_conv(x, k=5, pad=2*d, dil=d, groups=C, bias=false)))`
/// `y = gn2(pw_conv1x1(y, bias=true))`
/// `out = silu(x + y)`
#[derive(Clone, Debug)]
pub struct DilatedDWResBlock {
    pub channels: usize,
    pub dilation: usize,
    pub dw: Conv1d,
    pub gn1: GroupNorm,
    pub pw: Conv1d,
    pub gn2: GroupNorm,
}

impl DilatedDWResBlock {
    pub fn from_cflw(
        weights: &CflwWeights,
        prefix: &str,
        channels: usize,
        dilation: usize,
        groups: usize,
    ) -> Result<Self, NnError> {
        let dw = Conv1d::from_cflw(
            weights,
            &format!("{prefix}.dw.weight"),
            None,
            channels,
            channels,
            5,
            2 * dilation,
            dilation,
            channels,
        )?;
        let gn1 = GroupNorm::from_cflw(weights, &format!("{prefix}.gn1"), groups, channels)?;
        let pw = Conv1d::from_cflw(
            weights,
            &format!("{prefix}.pw.weight"),
            Some(&format!("{prefix}.pw.bias")),
            channels,
            channels,
            1,
            0,
            1,
            1,
        )?;
        let gn2 = GroupNorm::from_cflw(weights, &format!("{prefix}.gn2"), groups, channels)?;
        Ok(Self {
            channels,
            dilation,
            dw,
            gn1,
            pw,
            gn2,
        })
    }

    pub fn forward_into(&self, x: &[f32], len: usize, scratch: &mut [f32], out: &mut [f32]) {
        let total = self.channels * len;
        assert_eq!(x.len(), total);
        assert_eq!(scratch.len(), total);
        assert_eq!(out.len(), total);
        if len == 0 {
            return;
        }

        // 1. Depthwise dilated conv -> gn1 -> silu (into scratch)
        self.dw.forward_into(x, len, scratch);
        self.gn1.forward_inplace_silu(scratch, len);

        // 2. Pointwise 1x1 conv -> gn2 + residual add + SiLU (into out)
        self.pw.forward_into(scratch, len, out);
        self.gn2.forward_inplace_add_silu(out, x, len);
    }
}
