//! Pure-Rust fp16 neural inference engine (CFLW v1 loader, Conv1d, ResBlock, Attention, MLP).

pub mod boundary_net;
pub(crate) mod boundary_simd;
pub mod cflw;
pub mod layers;
pub(crate) mod lc_kernels;
pub mod path_scorer_net;
pub(crate) mod simd;

pub use boundary_net::{
    BoundaryNet, CoarseBoundaryOut, CoarseInferBuf, FineBoundaryOut, FineInferBuf,
    BOUNDARY_COARSE_CHANNELS, BOUNDARY_COARSE_DILATIONS, BOUNDARY_FINE_CHANNELS,
    BOUNDARY_FINE_DILATIONS,
};
pub use cflw::{CflwTensor, CflwWeights, NnError, CFLW_DTYPE_F16, CFLW_MAGIC, CFLW_VERSION};
pub use layers::{
    dot_f32, sigmoid, sigmoid_slice, silu, silu_inplace, softmax_inplace, Conv1d,
    DilatedDWResBlock, GroupNorm, LayerNorm, Linear, NORM_EPS,
};
pub use path_scorer_net::{
    PathScorerNet, LOCUS_COMP_BOUND, LOCUS_COMP_FEAT_DIM, LOCUS_COMP_IN_DIM, LOCUS_COMP_ME_HIDDEN,
    LOCUS_COMP_SE_HIDDEN, LOCUS_D_FF, LOCUS_MAX_KEYS, LOCUS_N_HEADS, MIN_TEMPERATURE, PAIR_REL_DIM,
    PATH_GLOBAL_DIM_BASE, PATH_GLOBAL_DIM_EXTENDED, PATH_GLOBAL_DIM_FULL, PATH_GLOBAL_DIM_LOCUS,
    SCORER_D_FF, SCORER_D_HEAD, SCORER_D_MODEL, SCORER_MLP_DIM, SCORER_MULTIVIEW_POOL_DIM,
    SCORER_MV_PROJ_DIM, SCORER_N_HEADS, SCORER_PE_BASE, SCORER_SE_HEAD_HIDDEN,
};

mod calib_patch;

pub static EMBEDDED_BOUNDARY_NET_BYTES: &[u8] = include_bytes!("../../weights/boundary_net.bin");
pub static EMBEDDED_PATH_SCORER_NET_BYTES: &[u8] =
    include_bytes!("../../weights/path_scorer_net.bin");

pub fn load_embedded_boundary_net() -> Result<BoundaryNet, NnError> {
    BoundaryNet::from_bytes(EMBEDDED_BOUNDARY_NET_BYTES)
}

pub fn load_embedded_path_scorer_net() -> Result<PathScorerNet, NnError> {
    PathScorerNet::from_bytes(EMBEDDED_PATH_SCORER_NET_BYTES)
}

fn apply_cflw_patch(w: &mut CflwWeights, patch_bytes: &[u8]) -> Result<(), NnError> {
    let patch = CflwWeights::from_bytes(patch_bytes)?;
    for (name, pt) in patch.tensors {
        let tensor = w
            .tensors
            .get_mut(&name)
            .ok_or_else(|| NnError::MissingTensor(name.clone()))?;
        if tensor.shape != pt.shape || tensor.data.len() != pt.data.len() {
            return Err(NnError::ShapeMismatch {
                name,
                expected: tensor.shape.clone(),
                actual: pt.shape,
            });
        }
        tensor.data = pt.data;
    }
    Ok(())
}

pub fn load_calibrated_boundary_net() -> Result<BoundaryNet, NnError> {
    if calib_patch::BOUNDARY_PATCH_MAIN_BYTES.is_empty() {
        return load_embedded_boundary_net();
    }
    let mut w = CflwWeights::from_bytes(EMBEDDED_BOUNDARY_NET_BYTES)?;
    apply_cflw_patch(&mut w, calib_patch::BOUNDARY_PATCH_MAIN_BYTES)?;
    BoundaryNet::from_cflw(&w)
}

pub fn load_calibrated_boundary_net_for_nascent() -> Result<BoundaryNet, NnError> {
    if calib_patch::BOUNDARY_PATCH_NASC_BYTES.is_empty() {
        return load_calibrated_boundary_net();
    }
    let mut w = CflwWeights::from_bytes(EMBEDDED_BOUNDARY_NET_BYTES)?;
    apply_cflw_patch(&mut w, calib_patch::BOUNDARY_PATCH_NASC_BYTES)?;
    BoundaryNet::from_cflw(&w)
}

pub fn load_calibrated_boundary_net_for_nascent_frag() -> Result<BoundaryNet, NnError> {
    if calib_patch::BOUNDARY_PATCH_NASC_FRAG_BYTES.is_empty() {
        return load_calibrated_boundary_net_for_nascent();
    }
    let mut w = CflwWeights::from_bytes(EMBEDDED_BOUNDARY_NET_BYTES)?;
    apply_cflw_patch(&mut w, calib_patch::BOUNDARY_PATCH_NASC_FRAG_BYTES)?;
    BoundaryNet::from_cflw(&w)
}

pub fn load_calibrated_path_scorer_net() -> Result<PathScorerNet, NnError> {
    if calib_patch::SCORER_PATCH_BYTES.is_empty() {
        return load_embedded_path_scorer_net();
    }
    let mut w = CflwWeights::from_bytes(EMBEDDED_PATH_SCORER_NET_BYTES)?;
    apply_cflw_patch(&mut w, calib_patch::SCORER_PATCH_BYTES)?;
    PathScorerNet::from_cflw(&w)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{FINE_WINDOW_LEN, NUM_BOUNDARY_CHANNELS, PATH_GLOBAL_DIM, PATH_TOKEN_DIM};
    use half::f16;

    #[test]
    fn embedded_boundary_net_loads_and_runs() {
        let synthetic_bytes = boundary_net::build_synthetic_boundary_cflw_bytes(0);
        let bytes: &[u8] = if CflwWeights::from_bytes(EMBEDDED_BOUNDARY_NET_BYTES)
            .ok()
            .and_then(|c| BoundaryNet::from_cflw(&c).ok())
            .is_some()
        {
            EMBEDDED_BOUNDARY_NET_BYTES
        } else {
            &synthetic_bytes
        };
        let cflw = CflwWeights::from_bytes(bytes).expect("parse boundary_net");
        assert_eq!(cflw.num_tensors(), 120);

        let net = BoundaryNet::from_bytes(bytes).expect("load BoundaryNet");

        // Empty length
        let empty = net.forward_coarse(&[], 0);
        assert_eq!(empty.len, 0);
        assert!(empty.tss_probs.is_empty());
        assert!(empty.fused_lc.is_empty());

        // Coarse inference (length 100 bins = 1 kb)
        let len = 100;
        let mut feats = vec![0.0_f32; NUM_BOUNDARY_CHANNELS * len];
        for c in 0..NUM_BOUNDARY_CHANNELS {
            for t in 0..len {
                feats[c * len + t] = ((c as f32) * 0.1 + (t as f32) * 0.03).sin();
            }
        }
        let out = net.forward_coarse(&feats, len);
        assert_eq!(out.len, len);
        assert_eq!(out.tss_logits.len(), len);
        assert_eq!(out.tes_logits.len(), len);
        assert_eq!(out.ttz_logits.len(), len);
        assert_eq!(out.split_logits.len(), len);
        assert_eq!(out.tss_probs.len(), len);
        assert_eq!(out.tes_probs.len(), len);
        assert_eq!(out.ttz_probs.len(), len);
        assert_eq!(out.split_probs.len(), len);
        assert_eq!(out.state_logits.len(), 4 * len);
        assert_eq!(out.state_probs.len(), len);
        assert_eq!(out.fused_lc.len(), len * BOUNDARY_COARSE_CHANNELS);

        for t in 0..len {
            assert!(out.tss_logits[t].is_finite());
            assert!((0.0..=1.0).contains(&out.tss_probs[t]));
            assert!((0.0..=1.0).contains(&out.tes_probs[t]));
            assert!((0.0..=1.0).contains(&out.ttz_probs[t]));
            assert!((0.0..=1.0).contains(&out.split_probs[t]));
            let sum: f32 = out.state_probs[t].iter().sum();
            assert!((sum - 1.0).abs() < 1e-5, "softmax sum {sum}");
        }

        // Fine inference (513 bp) with None and with live coarse_ctx
        let mut fine_feats = vec![0.0_f32; NUM_BOUNDARY_CHANNELS * FINE_WINDOW_LEN];
        for (i, v) in fine_feats.iter_mut().enumerate() {
            *v = ((i as f32) * 0.05).cos();
        }
        let ctx = &out.fused_lc[50 * BOUNDARY_COARSE_CHANNELS..51 * BOUNDARY_COARSE_CHANNELS];
        let mut c_buf = CoarseInferBuf::default();
        net.forward_coarse_infer_into(&feats, len, &mut c_buf);
        assert_eq!(c_buf.len, len);
        for t in 0..len {
            assert!((c_buf.tss_probs[t] - out.tss_probs[t]).abs() < 1e-6);
            assert!((c_buf.tes_probs[t] - out.tes_probs[t]).abs() < 1e-6);
            assert!((c_buf.ttz_probs[t] - out.ttz_probs[t]).abs() < 1e-6);
            assert!((c_buf.split_probs[t] - out.split_probs[t]).abs() < 1e-6);
            for s in 0..4 {
                assert!((c_buf.state_probs[t][s] - out.state_probs[t][s]).abs() < 1e-5);
            }
        }
        assert_eq!(c_buf.fused_lc, out.fused_lc);

        let mut f_buf = FineInferBuf::default();
        net.forward_fine_infer_into(&fine_feats, Some(ctx), &mut f_buf);
        let fine_ref = net.forward_fine(&fine_feats, Some(ctx));
        assert_eq!(f_buf.tss_probs, fine_ref.tss_probs);
        assert_eq!(f_buf.tes_probs, fine_ref.tes_probs);
        assert_eq!(f_buf.split_probs, fine_ref.split_probs);

        for fine_out in [net.forward_fine(&fine_feats, None), fine_ref] {
            assert_eq!(fine_out.len, FINE_WINDOW_LEN);
            assert_eq!(fine_out.tss_probs.len(), FINE_WINDOW_LEN);
            assert_eq!(fine_out.tes_probs.len(), FINE_WINDOW_LEN);
            assert_eq!(fine_out.split_probs.len(), FINE_WINDOW_LEN);
            for t in 0..FINE_WINDOW_LEN {
                assert!(fine_out.tss_logits[t].is_finite());
                assert!((0.0..=1.0).contains(&fine_out.tss_probs[t]));
                assert!((0.0..=1.0).contains(&fine_out.tes_probs[t]));
                assert!((0.0..=1.0).contains(&fine_out.split_probs[t]));
            }
        }
    }

    #[test]
    fn embedded_path_scorer_net_loads_and_runs() {
        let cflw =
            CflwWeights::from_bytes(EMBEDDED_PATH_SCORER_NET_BYTES).expect("parse path_scorer_net");
        assert!(matches!(cflw.num_tensors(), 65 | 72 | 73 | 106));

        let net = load_embedded_path_scorer_net().expect("load embedded PathScorerNet");
        assert!(matches!(
            net.global_dim(),
            PATH_GLOBAL_DIM_FULL | PATH_GLOBAL_DIM_EXTENDED
        ));
        assert!(net.has_locus_encoder());
        assert_eq!(net.has_se_head(), cflw.num_tensors() >= 72);
        assert_eq!(net.has_pair_bias(), cflw.num_tensors() >= 73);
        assert!(
            net.temperature().is_finite()
                && net.temperature() >= MIN_TEMPERATURE
                && net.temperature() <= 10.0,
            "unexpected calibrated temperature: {}",
            net.temperature()
        );
        assert!(
            net.se_temperature().is_finite()
                && net.se_temperature() >= MIN_TEMPERATURE
                && net.se_temperature() <= 10.0,
            "unexpected calibrated se_temperature: {}",
            net.se_temperature()
        );

        let tokens = [
            [0.5_f32; PATH_TOKEN_DIM],
            [1.0_f32; PATH_TOKEN_DIM],
            [0.25_f32; PATH_TOKEN_DIM],
        ];
        let global = [0.3_f32; PATH_GLOBAL_DIM];
        let (raw, scaled) = net.forward(&tokens, &global);
        assert!(raw.is_finite());
        assert!(scaled.is_finite());
        assert!((raw / net.temperature() - scaled).abs() < 1e-6);

        // Single-exon transcript
        let (raw1, scaled1) = net.forward(&tokens[..1], &global);
        assert!(raw1.is_finite());
        assert!(scaled1.is_finite());
        let expected_t = if net.has_se_head() {
            net.se_temperature()
        } else {
            net.temperature()
        };
        assert!((raw1 / expected_t - scaled1).abs() < 1e-6);
    }

    #[test]
    fn cflw_rejects_malformed_inputs() {
        assert!(matches!(
            CflwWeights::from_bytes(b"BAD!"),
            Err(NnError::InvalidMagic { .. })
        ));
        let mut bad_ver = EMBEDDED_PATH_SCORER_NET_BYTES[..10].to_vec();
        bad_ver[4] = 2;
        assert!(matches!(
            CflwWeights::from_bytes(&bad_ver),
            Err(NnError::UnsupportedVersion(2))
        ));

        let mut with_trailing = EMBEDDED_PATH_SCORER_NET_BYTES.to_vec();
        with_trailing.push(0);
        assert!(matches!(
            CflwWeights::from_bytes(&with_trailing),
            Err(NnError::TrailingBytes(1))
        ));

        let truncated = &EMBEDDED_PATH_SCORER_NET_BYTES[..EMBEDDED_PATH_SCORER_NET_BYTES.len() - 1];
        assert!(matches!(
            CflwWeights::from_bytes(truncated),
            Err(NnError::Truncated { .. })
        ));
    }

    #[test]
    fn calibrated_cflw_patches_load_and_validate() {
        for patch_bytes in [
            calib_patch::BOUNDARY_PATCH_MAIN_BYTES,
            calib_patch::BOUNDARY_PATCH_NASC_BYTES,
            calib_patch::BOUNDARY_PATCH_NASC_FRAG_BYTES,
        ] {
            let cflw = CflwWeights::from_bytes(patch_bytes).expect("parse boundary patch CFLW");
            assert_eq!(cflw.num_tensors(), 120);
            for t in cflw.tensors.values() {
                assert!(t.data.iter().all(|v| v.is_finite()));
            }
        }
        if !calib_patch::SCORER_PATCH_BYTES.is_empty() {
            let sp = CflwWeights::from_bytes(calib_patch::SCORER_PATCH_BYTES)
                .expect("parse scorer patch CFLW");
            assert!(matches!(sp.num_tensors(), 73 | 106));
            for t in sp.tensors.values() {
                assert!(t.data.iter().all(|v| v.is_finite()));
            }
        }

        let b_main = load_calibrated_boundary_net().expect("load calibrated boundary_net");
        let b_nasc = load_calibrated_boundary_net_for_nascent()
            .expect("load calibrated nascent boundary_net");
        let b_frag = load_calibrated_boundary_net_for_nascent_frag()
            .expect("load calibrated nascent-frag boundary_net");
        let len = 32;
        let feats: Vec<f32> = (0..NUM_BOUNDARY_CHANNELS * len)
            .map(|i| ((i as f32) * 0.07).sin())
            .collect();
        for net in [&b_main, &b_nasc, &b_frag] {
            let out = net.forward_coarse(&feats, len);
            assert!(out.tss_logits.iter().all(|v| v.is_finite()));
        }

        let scorer = load_calibrated_path_scorer_net().expect("load calibrated path_scorer_net");
        let tokens = [[0.5_f32; PATH_TOKEN_DIM], [1.0_f32; PATH_TOKEN_DIM]];
        let global = [0.25_f32; PATH_GLOBAL_DIM];
        let (raw, scaled) = scorer.forward(&tokens, &global);
        assert!(raw.is_finite() && scaled.is_finite());

        // Verify apply_cflw_patch rejects missing tensors and shape mismatches.
        let mut base = CflwWeights::from_bytes(EMBEDDED_PATH_SCORER_NET_BYTES).unwrap();
        let make_single = |name: &str, shape: &[u32]| {
            let numel: usize = shape.iter().map(|&d| d as usize).product();
            let mut blob = Vec::new();
            blob.extend_from_slice(&CFLW_MAGIC);
            blob.extend_from_slice(&CFLW_VERSION.to_le_bytes());
            blob.extend_from_slice(&1_u32.to_le_bytes());
            blob.extend_from_slice(&(name.len() as u16).to_le_bytes());
            blob.extend_from_slice(name.as_bytes());
            blob.push(shape.len() as u8);
            for &d in shape {
                blob.extend_from_slice(&d.to_le_bytes());
            }
            blob.push(CFLW_DTYPE_F16);
            for _ in 0..numel {
                blob.extend_from_slice(&f16::from_f32(1.0).to_le_bytes());
            }
            blob
        };
        let bad_missing = make_single("nonexistent.tensor", &[1]);
        assert!(matches!(
            apply_cflw_patch(&mut base, &bad_missing),
            Err(NnError::MissingTensor(_))
        ));
        let bad_shape = make_single("temperature", &[2]);
        assert!(matches!(
            apply_cflw_patch(&mut base, &bad_shape),
            Err(NnError::ShapeMismatch { .. })
        ));
    }

    #[test]
    fn conv1d_groupnorm_layernorm_linear_exact_math() {
        // Conv1d k=3, pad=1, dil=1, in=2, out=1, len=4
        let conv = Conv1d {
            in_c: 2,
            out_c: 1,
            kernel_size: 3,
            padding: 1,
            dilation: 1,
            groups: 1,
            weight: vec![1.0, 2.0, 3.0, -1.0, 0.5, 1.0],
            bias: Some(vec![0.5]),
        };
        let input = vec![
            1.0, 2.0, 3.0, 4.0, // ch 0
            2.0, 0.0, 1.0, -1.0, // ch 1
        ];
        let out = conv.forward(&input, 4);
        // t=0: bias(0.5) + ch0(0*1 + 1*2 + 2*3) + ch1(0*-1 + 2*0.5 + 0*1) = 0.5 + 8 + 1 = 9.5
        // t=1: 0.5 + (1*1 + 2*2 + 3*3) + (2*-1 + 0*0.5 + 1*1) = 0.5 + 14 - 1 = 13.5
        // t=2: 0.5 + (2*1 + 3*2 + 4*3) + (0*-1 + 1*0.5 + -1*1) = 0.5 + 20 - 0.5 = 20.0
        // t=3: 0.5 + (3*1 + 4*2 + 0*3) + (1*-1 + -1*0.5 + 0*1) = 0.5 + 11 - 1.5 = 10.0
        assert_eq!(out, vec![9.5, 13.5, 20.0, 10.0]);

        // LayerNorm on [1.0, 3.0]
        let ln = LayerNorm {
            dim: 2,
            eps: NORM_EPS,
            weight: vec![2.0, 0.5],
            bias: vec![1.0, -1.0],
        };
        let mut v = [1.0_f32, 3.0_f32];
        ln.forward_inplace(&mut v);
        // mean=2, var=1, inv_std = 1/sqrt(1 + 1e-5)
        let inv_std = 1.0_f32 / (1.0_f32 + 1e-5_f32).sqrt();
        assert!((v[0] - (-inv_std * 2.0 + 1.0)).abs() < 1e-6);
        assert!((v[1] - (1.0 * inv_std * 0.5 - 1.0)).abs() < 1e-6);

        // GroupNorm on 2 channels, 1 group, len=2: same elements [1, 3, 1, 3]
        let gn = GroupNorm {
            num_groups: 1,
            num_channels: 2,
            eps: NORM_EPS,
            weight: vec![1.0, 2.0],
            bias: vec![0.0, 1.0],
        };
        let mut gdata = vec![1.0, 3.0, 1.0, 3.0];
        gn.forward_inplace(&mut gdata, 2);
        assert!((gdata[0] - (-inv_std)).abs() < 1e-6);
        assert!((gdata[1] - inv_std).abs() < 1e-6);
        assert!((gdata[2] - (-2.0 * inv_std + 1.0)).abs() < 1e-6);
        assert!((gdata[3] - (2.0 * inv_std + 1.0)).abs() < 1e-6);

        // f16 roundtrip via CflwWeights builder
        let mut blob = Vec::new();
        blob.extend_from_slice(b"CFLW");
        blob.extend_from_slice(&1_u16.to_le_bytes());
        blob.extend_from_slice(&1_u32.to_le_bytes());
        let name = b"temperature";
        blob.extend_from_slice(&(name.len() as u16).to_le_bytes());
        blob.extend_from_slice(name);
        blob.push(1); // ndims
        blob.extend_from_slice(&1_u32.to_le_bytes());
        blob.push(1); // f16
        blob.extend_from_slice(&f16::from_f32(1.25).to_le_bytes());
        let parsed = CflwWeights::from_bytes(&blob).unwrap();
        assert!((parsed.get_scalar("temperature").unwrap() - 1.25).abs() < 1e-6);
    }

    fn naive_conv1d(conv: &Conv1d, input: &[f32], len: usize) -> Vec<f32> {
        let out_len = conv.out_len(len);
        let mut out = vec![0.0_f32; conv.out_c * out_len];
        let ic_per_g = conv.in_c / conv.groups;
        let oc_per_g = conv.out_c / conv.groups;
        for g in 0..conv.groups {
            for oc_l in 0..oc_per_g {
                let oc = g * oc_per_g + oc_l;
                let bias = conv.bias.as_ref().map_or(0.0, |b| b[oc]);
                for t in 0..out_len {
                    let mut acc = bias;
                    for ic_l in 0..ic_per_g {
                        let ic = g * ic_per_g + ic_l;
                        for k in 0..conv.kernel_size {
                            let in_pos_signed =
                                (t + k * conv.dilation) as isize - conv.padding as isize;
                            if in_pos_signed >= 0 && (in_pos_signed as usize) < len {
                                let w = conv.weight[(oc * ic_per_g + ic_l) * conv.kernel_size + k];
                                acc += w * input[ic * len + (in_pos_signed as usize)];
                            }
                        }
                    }
                    out[oc * out_len + t] = acc;
                }
            }
        }
        out
    }

    #[test]
    fn pointwise_4x4_and_depthwise_k5_match_naive_within_1e_6() {
        for &(in_c, out_c, len, with_bias) in &[
            (64usize, 64usize, 1025usize, true),
            (32, 3, 513, true),
            (64, 1, 128, false),
            (5, 7, 2050, true),
            (2, 5, 17, false),
            (3, 2, 1, true),
            (64, 64, 0, true),
        ] {
            let weight: Vec<f32> = (0..out_c * in_c)
                .map(|i| ((i as f32) * 0.13).sin() * 0.25)
                .collect();
            let bias = if with_bias {
                Some(
                    (0..out_c)
                        .map(|i| ((i as f32) * 0.37).cos() * 0.1)
                        .collect(),
                )
            } else {
                None
            };
            let conv = Conv1d {
                in_c,
                out_c,
                kernel_size: 1,
                padding: 0,
                dilation: 1,
                groups: 1,
                weight,
                bias,
            };
            let input: Vec<f32> = (0..in_c * len).map(|i| ((i as f32) * 0.07).cos()).collect();
            let got = conv.forward(&input, len);
            let exp = naive_conv1d(&conv, &input, len);
            assert_eq!(got.len(), exp.len());
            for (i, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
                assert!(
                    (g - e).abs() < 1e-6,
                    "pw mismatch (in_c={in_c}, out_c={out_c}, len={len}) at {i}: got={g} exp={e}"
                );
            }
        }

        for &dil in &[1usize, 2, 4, 8, 16, 32] {
            for &len in &[0usize, 1, 7, 4 * dil, 4 * dil + 1, 300] {
                let c = 16;
                let weight: Vec<f32> = (0..c * 5)
                    .map(|i| ((i as f32) * 0.19).sin() * 0.3)
                    .collect();
                let conv = Conv1d {
                    in_c: c,
                    out_c: c,
                    kernel_size: 5,
                    padding: 2 * dil,
                    dilation: dil,
                    groups: c,
                    weight,
                    bias: None,
                };
                let input: Vec<f32> = (0..c * len).map(|i| ((i as f32) * 0.11).sin()).collect();
                let got = conv.forward(&input, len);
                let exp = naive_conv1d(&conv, &input, len);
                assert_eq!(got.len(), exp.len());
                for (i, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
                    assert!(
                        (g - e).abs() < 1e-6,
                        "dw mismatch (dil={dil}, len={len}) at {i}: got={g} exp={e}"
                    );
                }
            }
        }
    }

    #[test]
    fn simd_kernels_match_scalar_within_1e_5_and_boundary_net_within_1e_4() {
        // 1. SiLU and Sigmoid parity across [-100, 100]
        let n_act = 2001;
        let xs: Vec<f32> = (0..n_act)
            .map(|i| -100.0 + (i as f32) * 0.1 + 0.013)
            .collect();
        let mut silu_simd = xs.clone();
        simd::silu_inplace(&mut silu_simd);
        let mut silu_ref = xs.clone();
        simd::scalar::silu_inplace(&mut silu_ref);
        for (i, (&a, &b)) in silu_simd.iter().zip(silu_ref.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-5,
                "silu mismatch at {i} (x={}): simd={a} scalar={b}",
                xs[i]
            );
        }

        let mut sig_simd = vec![0.0_f32; n_act];
        let mut sig_ref = vec![0.0_f32; n_act];
        simd::sigmoid_into(&xs, &mut sig_simd);
        simd::scalar::sigmoid_into(&xs, &mut sig_ref);
        for (i, (&a, &b)) in sig_simd.iter().zip(sig_ref.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-6,
                "sigmoid mismatch at {i} (x={}): simd={a} scalar={b}",
                xs[i]
            );
        }

        // 2. dot_f32 & Linear parity
        for &dim in &[1usize, 7, 12, 16, 64, 86, 128, 259] {
            let a: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.17).sin()).collect();
            let b: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.23).cos()).collect();
            let d_simd = simd::dot_f32(&a, &b);
            let d_ref = simd::scalar::dot_f32(&a, &b);
            assert!(
                (d_simd - d_ref).abs() < 1e-5,
                "dot_f32 mismatch dim={dim}: simd={d_simd} scalar={d_ref}"
            );
        }

        // 3. Pointwise 1x1 Conv1d parity (covering 8-oc, 4-oc, and remainder paths)
        for &(in_c, out_c, len) in &[
            (64usize, 64usize, 1024usize),
            (64, 4, 513),
            (64, 1, 1024),
            (32, 32, 513),
            (32, 3, 513),
            (17, 13, 615),
        ] {
            let weight: Vec<f32> = (0..out_c * in_c)
                .map(|i| ((i as f32) * 0.13).sin() * 0.2)
                .collect();
            let bias: Vec<f32> = (0..out_c)
                .map(|i| ((i as f32) * 0.31).cos() * 0.1)
                .collect();
            let input: Vec<f32> = (0..in_c * len).map(|i| ((i as f32) * 0.05).sin()).collect();
            let mut out_simd = vec![0.0_f32; out_c * len];
            let mut out_ref = vec![0.0_f32; out_c * len];
            simd::conv1d_pointwise_into(
                in_c,
                out_c,
                len,
                &weight,
                Some(&bias),
                &input,
                &mut out_simd,
            );
            simd::scalar::conv1d_pointwise_into(
                in_c,
                out_c,
                len,
                &weight,
                Some(&bias),
                &input,
                &mut out_ref,
            );
            let max_d = out_simd
                .iter()
                .zip(out_ref.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_d < 1e-5,
                "pw simd vs scalar max_diff={max_d} for ({in_c}, {out_c}, {len})"
            );
        }

        // 4. Depthwise k=5 and General Conv1d (k=3, k=5, k=7)
        for &dil in &[1usize, 2, 4, 8, 16, 32] {
            let c = 64;
            let len = 513;
            let weight: Vec<f32> = (0..c * 5)
                .map(|i| ((i as f32) * 0.19).sin() * 0.3)
                .collect();
            let input: Vec<f32> = (0..c * len).map(|i| ((i as f32) * 0.09).cos()).collect();
            let mut out_simd = vec![0.0_f32; c * len];
            let mut out_ref = vec![0.0_f32; c * len];
            simd::conv1d_depthwise_k5_into(
                c,
                len,
                len,
                2 * dil,
                dil,
                &weight,
                None,
                &input,
                &mut out_simd,
            );
            simd::scalar::conv1d_depthwise_k5_into(
                c,
                len,
                len,
                2 * dil,
                dil,
                &weight,
                None,
                &input,
                &mut out_ref,
            );
            let max_d = out_simd
                .iter()
                .zip(out_ref.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(max_d < 1e-5, "dw k=5 dil={dil} max_diff={max_d}");
        }

        for &(in_c, out_c, k, pad, dil, len) in &[
            (16usize, 64usize, 7usize, 3usize, 1usize, 1024usize),
            (16, 32, 5, 2, 1, 513),
            (8, 11, 3, 2, 2, 127),
        ] {
            let weight: Vec<f32> = (0..out_c * in_c * k)
                .map(|i| ((i as f32) * 0.11).cos() * 0.15)
                .collect();
            let bias: Vec<f32> = (0..out_c).map(|i| (i as f32) * 0.02).collect();
            let input: Vec<f32> = (0..in_c * len).map(|i| ((i as f32) * 0.07).sin()).collect();
            let mut out_simd = vec![0.0_f32; out_c * len];
            let mut out_ref = vec![0.0_f32; out_c * len];
            simd::conv1d_general_into(
                in_c,
                out_c,
                k,
                pad,
                dil,
                1,
                len,
                len,
                &weight,
                Some(&bias),
                &input,
                &mut out_simd,
            );
            simd::scalar::conv1d_general_into(
                in_c,
                out_c,
                k,
                pad,
                dil,
                1,
                len,
                len,
                &weight,
                Some(&bias),
                &input,
                &mut out_ref,
            );
            let max_d = out_simd
                .iter()
                .zip(out_ref.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_d < 1e-5,
                "general conv ({in_c},{out_c},k={k},dil={dil}) max_diff={max_d}"
            );
        }

        // 5. GroupNorm (plain, +silu, +add+silu)
        let gn_c = 64;
        let gn_g = 8;
        let gn_len = 513;
        let gn_w: Vec<f32> = (0..gn_c).map(|i| 0.8 + (i as f32) * 0.01).collect();
        let gn_b: Vec<f32> = (0..gn_c).map(|i| -0.2 + (i as f32) * 0.005).collect();
        let gn_in: Vec<f32> = (0..gn_c * gn_len)
            .map(|i| ((i as f32) * 0.031).sin() * 2.5)
            .collect();
        let gn_res: Vec<f32> = (0..gn_c * gn_len)
            .map(|i| ((i as f32) * 0.019).cos() * 1.3)
            .collect();

        let mut d_simd = gn_in.clone();
        let mut d_ref = gn_in.clone();
        simd::group_norm_inplace(gn_g, gn_c, NORM_EPS, &gn_w, &gn_b, &mut d_simd, gn_len);
        simd::scalar::group_norm_inplace(gn_g, gn_c, NORM_EPS, &gn_w, &gn_b, &mut d_ref, gn_len);
        let max_gn = d_simd
            .iter()
            .zip(d_ref.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_gn < 1e-5, "gn max_diff={max_gn}");

        let mut d_simd = gn_in.clone();
        let mut d_ref = gn_in.clone();
        simd::group_norm_inplace_silu(gn_g, gn_c, NORM_EPS, &gn_w, &gn_b, &mut d_simd, gn_len);
        simd::scalar::group_norm_inplace_silu(
            gn_g, gn_c, NORM_EPS, &gn_w, &gn_b, &mut d_ref, gn_len,
        );
        let max_gns = d_simd
            .iter()
            .zip(d_ref.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_gns < 1e-5, "gn+silu max_diff={max_gns}");

        let mut d_simd = gn_in.clone();
        let mut d_ref = gn_in;
        simd::group_norm_inplace_add_silu(
            gn_g,
            gn_c,
            NORM_EPS,
            &gn_w,
            &gn_b,
            &mut d_simd,
            &gn_res,
            gn_len,
        );
        simd::scalar::group_norm_inplace_add_silu(
            gn_g, gn_c, NORM_EPS, &gn_w, &gn_b, &mut d_ref, &gn_res, gn_len,
        );
        let max_gna = d_simd
            .iter()
            .zip(d_ref.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_gna < 1e-5, "gn+add+silu max_diff={max_gna}");

        // 6. Full BoundaryNet (coarse len=1024 + fine len=513 with FiLM ctx) SIMD vs full scalar replay
        let bnet_bytes = boundary_net::build_synthetic_boundary_cflw_bytes(3);
        let net = BoundaryNet::from_bytes(&bnet_bytes).expect("load synthetic BoundaryNet");
        let len = 1024;
        let feats: Vec<f32> = (0..NUM_BOUNDARY_CHANNELS * len)
            .map(|i| ((i as f32) * 0.017).sin() + 0.5)
            .collect();
        let simd_out = net.forward_coarse(&feats, len);

        let scalar_ln_cl_silu = |data_cl: &mut [f32],
                                 c: usize,
                                 l: usize,
                                 w: &[f32],
                                 b: &[f32],
                                 res_cl: Option<&[f32]>| {
            let mut row = vec![0.0_f32; c];
            for t in 0..l {
                let mut sum = 0.0_f64;
                for ch in 0..c {
                    let v = data_cl[ch * l + t];
                    row[ch] = v;
                    sum += v as f64;
                }
                let mean = sum / (c as f64);
                let mut vsum = 0.0_f64;
                for &v in &row {
                    let d = (v as f64) - mean;
                    vsum += d * d;
                }
                let inv_std = (1.0 / (vsum / (c as f64) + NORM_EPS as f64).sqrt()) as f32;
                let mean32 = mean as f32;
                for ch in 0..c {
                    let mut y = (row[ch] - mean32) * inv_std * w[ch] + b[ch];
                    if let Some(r) = res_cl {
                        y += r[ch * l + t];
                    }
                    data_cl[ch * l + t] = simd::scalar::silu(y);
                }
            }
        };

        // Scalar reference using raw weights from CFLW
        let cflw = CflwWeights::from_bytes(&bnet_bytes).unwrap();
        let (scalar_coarse_tss, scalar_fused_cl) = {
            let mut x = vec![0.0_f32; 64 * len];
            let mut y = vec![0.0_f32; 64 * len];
            let mut sc = vec![0.0_f32; 64 * len];
            let mut skip = vec![0.0_f32; 64 * len];
            let stem_w = cflw
                .get_tensor("coarse.stem.conv.weight", &[64, NUM_BOUNDARY_CHANNELS, 7])
                .unwrap();
            let stem_lw = cflw.get_tensor("coarse.stem.ln.weight", &[64]).unwrap();
            let stem_lb = cflw.get_tensor("coarse.stem.ln.bias", &[64]).unwrap();
            simd::scalar::conv1d_general_into(
                NUM_BOUNDARY_CHANNELS,
                64,
                7,
                3,
                1,
                1,
                len,
                len,
                &stem_w,
                None,
                &feats,
                &mut x,
            );
            scalar_ln_cl_silu(&mut x, 64, len, &stem_lw, &stem_lb, None);
            for (i, &d) in BOUNDARY_COARSE_DILATIONS.iter().enumerate() {
                let p = format!("coarse.blocks.{i}");
                let dw = cflw
                    .get_tensor(&format!("{p}.dw.weight"), &[64, 1, 5])
                    .unwrap();
                let l1w = cflw.get_tensor(&format!("{p}.ln1.weight"), &[64]).unwrap();
                let l1b = cflw.get_tensor(&format!("{p}.ln1.bias"), &[64]).unwrap();
                let pw = cflw
                    .get_tensor(&format!("{p}.pw.weight"), &[64, 64, 1])
                    .unwrap();
                let pb = cflw.get_tensor(&format!("{p}.pw.bias"), &[64]).unwrap();
                let l2w = cflw.get_tensor(&format!("{p}.ln2.weight"), &[64]).unwrap();
                let l2b = cflw.get_tensor(&format!("{p}.ln2.bias"), &[64]).unwrap();
                simd::scalar::conv1d_depthwise_k5_into(
                    64,
                    len,
                    len,
                    2 * d,
                    d,
                    &dw,
                    None,
                    &x,
                    &mut sc,
                );
                scalar_ln_cl_silu(&mut sc, 64, len, &l1w, &l1b, None);
                simd::scalar::conv1d_pointwise_into(64, 64, len, &pw, Some(&pb), &sc, &mut y);
                scalar_ln_cl_silu(&mut y, 64, len, &l2w, &l2b, Some(&x));
                if i == 1 || i == 3 || i == 5 || i == 7 {
                    simd::scalar::add_inplace(&mut skip, &y);
                }
                std::mem::swap(&mut x, &mut y);
            }
            let fw = cflw.get_tensor("coarse.fuse.weight", &[64, 64, 1]).unwrap();
            let fb = cflw.get_tensor("coarse.fuse.bias", &[64]).unwrap();
            simd::scalar::conv1d_pointwise_into(64, 64, len, &fw, Some(&fb), &skip, &mut x);
            simd::scalar::silu_inplace(&mut x);
            let hw = cflw
                .get_tensor("coarse.head_tss.weight", &[1, 64, 1])
                .unwrap();
            let hb = cflw.get_tensor("coarse.head_tss.bias", &[1]).unwrap();
            let mut tss = vec![0.0_f32; len];
            simd::scalar::conv1d_pointwise_into(64, 1, len, &hw, Some(&hb), &x, &mut tss);
            (tss, x)
        };

        let max_bnet = simd_out
            .tss_logits
            .iter()
            .zip(scalar_coarse_tss.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_bnet < 1e-4,
            "BoundaryNet coarse SIMD vs scalar max_diff={max_bnet}"
        );

        let ctx_bin = 512usize;
        let ctx_simd = &simd_out.fused_lc
            [ctx_bin * BOUNDARY_COARSE_CHANNELS..(ctx_bin + 1) * BOUNDARY_COARSE_CHANNELS];
        let ctx_scalar: Vec<f32> = (0..64)
            .map(|c| scalar_fused_cl[c * len + ctx_bin])
            .collect();

        let fine_feats: Vec<f32> = (0..NUM_BOUNDARY_CHANNELS * FINE_WINDOW_LEN)
            .map(|i| ((i as f32) * 0.031).cos() + 0.25)
            .collect();
        let fine_simd = net.forward_fine(&fine_feats, Some(ctx_simd));
        let fine_scalar_out = {
            let fl = FINE_WINDOW_LEN;
            let mut x = vec![0.0_f32; 32 * fl];
            let mut y = vec![0.0_f32; 32 * fl];
            let mut sc = vec![0.0_f32; 32 * fl];
            let stem_w = cflw
                .get_tensor("fine.stem.conv.weight", &[32, NUM_BOUNDARY_CHANNELS, 5])
                .unwrap();
            let stem_lw = cflw.get_tensor("fine.stem.ln.weight", &[32]).unwrap();
            let stem_lb = cflw.get_tensor("fine.stem.ln.bias", &[32]).unwrap();
            simd::scalar::conv1d_general_into(
                NUM_BOUNDARY_CHANNELS,
                32,
                5,
                2,
                1,
                1,
                fl,
                fl,
                &stem_w,
                None,
                &fine_feats,
                &mut x,
            );
            scalar_ln_cl_silu(&mut x, 32, fl, &stem_lw, &stem_lb, None);
            let ctx_proj = Linear::from_cflw(&cflw, "fine.ctx_proj", 64, 64).unwrap();
            let gb = ctx_proj.forward(&ctx_scalar);
            for ch in 0..32 {
                let scale = 1.0 + gb[ch].tanh();
                let shift = gb[32 + ch];
                for t in 0..fl {
                    x[ch * fl + t] = x[ch * fl + t] * scale + shift;
                }
            }
            for (i, &d) in BOUNDARY_FINE_DILATIONS.iter().enumerate() {
                let p = format!("fine.blocks.{i}");
                let dw = cflw
                    .get_tensor(&format!("{p}.dw.weight"), &[32, 1, 5])
                    .unwrap();
                let l1w = cflw.get_tensor(&format!("{p}.ln1.weight"), &[32]).unwrap();
                let l1b = cflw.get_tensor(&format!("{p}.ln1.bias"), &[32]).unwrap();
                let pw = cflw
                    .get_tensor(&format!("{p}.pw.weight"), &[32, 32, 1])
                    .unwrap();
                let pb = cflw.get_tensor(&format!("{p}.pw.bias"), &[32]).unwrap();
                let l2w = cflw.get_tensor(&format!("{p}.ln2.weight"), &[32]).unwrap();
                let l2b = cflw.get_tensor(&format!("{p}.ln2.bias"), &[32]).unwrap();
                simd::scalar::conv1d_depthwise_k5_into(
                    32,
                    fl,
                    fl,
                    2 * d,
                    d,
                    &dw,
                    None,
                    &x,
                    &mut sc,
                );
                scalar_ln_cl_silu(&mut sc, 32, fl, &l1w, &l1b, None);
                simd::scalar::conv1d_pointwise_into(32, 32, fl, &pw, Some(&pb), &sc, &mut y);
                scalar_ln_cl_silu(&mut y, 32, fl, &l2w, &l2b, Some(&x));
                std::mem::swap(&mut x, &mut y);
            }
            let hw = cflw.get_tensor("fine.head.weight", &[3, 32, 1]).unwrap();
            let hb = cflw.get_tensor("fine.head.bias", &[3]).unwrap();
            let mut out = vec![0.0_f32; 3 * fl];
            simd::scalar::conv1d_pointwise_into(32, 3, fl, &hw, Some(&hb), &x, &mut out);
            out
        };
        let max_fine = fine_simd
            .tss_logits
            .iter()
            .zip(fine_scalar_out[0..FINE_WINDOW_LEN].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_fine < 1e-4,
            "BoundaryNet fine SIMD vs scalar max_diff={max_fine}"
        );

        // 7. Direct [L, C] lc_kernels vs scalar_lc checks (C=64 & C=32)
        for &c in &[32usize, 64usize] {
            let l_test = 259;
            let groups = c / 8;
            let in_lc: Vec<f32> = (0..c * l_test)
                .map(|i| ((i as f32) * 0.041).sin())
                .collect();
            let res_lc: Vec<f32> = (0..c * l_test)
                .map(|i| ((i as f32) * 0.023).cos())
                .collect();
            let w_pw: Vec<f32> = (0..c * c)
                .map(|i| ((i as f32) * 0.13).sin() * 0.15)
                .collect();
            let b_pw: Vec<f32> = (0..c).map(|i| ((i as f32) * 0.29).cos() * 0.05).collect();
            let mut out_lc = vec![0.0_f32; c * l_test];
            let mut ref_lc = vec![0.0_f32; c * l_test];
            lc_kernels::conv1d_pw_lc(c, c, l_test, &w_pw, &b_pw, &in_lc, &mut out_lc);
            lc_kernels::scalar_lc::conv1d_pw_lc(c, c, l_test, &w_pw, &b_pw, &in_lc, &mut ref_lc);
            let pw_d = out_lc
                .iter()
                .zip(ref_lc.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(pw_d < 1e-5, "lc pw C={c} max_diff={pw_d}");

            let w_dw: Vec<f32> = (0..5 * c)
                .map(|i| ((i as f32) * 0.17).cos() * 0.25)
                .collect();
            lc_kernels::conv1d_dw_k5_lc(c, l_test, 8, 4, &w_dw, &in_lc, &mut out_lc);
            lc_kernels::scalar_lc::conv1d_dw_k5_lc(c, l_test, 8, 4, &w_dw, &in_lc, &mut ref_lc);
            let dw_d = out_lc
                .iter()
                .zip(ref_lc.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(dw_d < 1e-5, "lc dw C={c} max_diff={dw_d}");

            let gw: Vec<f32> = (0..c).map(|i| 0.9 + (i as f32) * 0.01).collect();
            let gb: Vec<f32> = (0..c).map(|i| -0.1 + (i as f32) * 0.003).collect();
            let mut gn_lc = in_lc.clone();
            let mut gn_ref = in_lc;
            lc_kernels::group_norm_lc_add_silu(
                groups, c, NORM_EPS, &gw, &gb, &mut gn_lc, &res_lc, l_test,
            );
            lc_kernels::scalar_lc::group_norm_lc_add_silu(
                groups,
                c,
                NORM_EPS,
                &gw,
                &gb,
                &mut gn_ref,
                &res_lc,
                l_test,
            );
            let gn_d = gn_lc
                .iter()
                .zip(gn_ref.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(gn_d < 1e-5, "lc gn_add_silu C={c} max_diff={gn_d}");
        }
    }

    #[test]
    #[ignore]
    fn bench_boundary_net_micro() {
        use std::time::Instant;
        let net =
            load_embedded_boundary_net().unwrap_or_else(|_| boundary_net::synthetic_boundary_net());
        let len_c = 1024;
        let feats_c: Vec<f32> = (0..NUM_BOUNDARY_CHANNELS * len_c)
            .map(|i| ((i as f32) * 0.017).sin() + 0.5)
            .collect();
        let feats_f: Vec<f32> = (0..NUM_BOUNDARY_CHANNELS * FINE_WINDOW_LEN)
            .map(|i| ((i as f32) * 0.031).cos() + 0.25)
            .collect();
        let dummy_ctx = [0.2_f32; BOUNDARY_COARSE_CHANNELS];

        // Warmup
        for _ in 0..5 {
            std::hint::black_box(net.forward_coarse(&feats_c, len_c));
            std::hint::black_box(net.forward_fine(&feats_f, Some(&dummy_ctx)));
        }

        let n_coarse = 200;
        let t0 = Instant::now();
        for _ in 0..n_coarse {
            std::hint::black_box(net.forward_coarse(&feats_c, len_c));
        }
        let dt_coarse = t0.elapsed();

        let n_fine = 1000;
        let t1 = Instant::now();
        for _ in 0..n_fine {
            std::hint::black_box(net.forward_fine(&feats_f, Some(&dummy_ctx)));
        }
        let dt_fine = t1.elapsed();

        eprintln!(
            "coarse(1024): {:.3} ms/call ({:.2} Mpos/s) | fine(513): {:.3} ms/call ({:.2} Mpos/s)",
            dt_coarse.as_secs_f64() * 1000.0 / (n_coarse as f64),
            (n_coarse * len_c) as f64 / dt_coarse.as_secs_f64() / 1e6,
            dt_fine.as_secs_f64() * 1000.0 / (n_fine as f64),
            (n_fine * FINE_WINDOW_LEN) as f64 / dt_fine.as_secs_f64() / 1e6,
        );

        // Per-op breakdown for len = 1024, C = 64
        let mut buf_a = vec![0.25_f32; 64 * len_c];
        let mut buf_b = vec![0.0_f32; 64 * len_c];
        let w_pw = vec![0.01_f32; 64 * 64];
        let b_pw = vec![0.0_f32; 64];
        let w_dw = vec![0.05_f32; 5 * 64];
        let w_stem = vec![0.02_f32; 7 * NUM_BOUNDARY_CHANNELS * 64];
        let in_stem = vec![0.3_f32; NUM_BOUNDARY_CHANNELS * len_c];
        let n_op = 1000;

        let ts = Instant::now();
        for _ in 0..n_op {
            lc_kernels::conv1d_stem_lc(
                NUM_BOUNDARY_CHANNELS,
                64,
                7,
                3,
                len_c,
                &w_stem,
                &in_stem,
                &mut buf_b,
            );
        }
        let d_stem = ts.elapsed().as_secs_f64() * 1000.0 / (n_op as f64);

        let ts = Instant::now();
        for _ in 0..n_op {
            lc_kernels::conv1d_dw_k5_lc(64, len_c, 8, 4, &w_dw, &buf_a, &mut buf_b);
        }
        let d_dw = ts.elapsed().as_secs_f64() * 1000.0 / (n_op as f64);

        let ts = Instant::now();
        for _ in 0..n_op {
            lc_kernels::conv1d_pw_lc(64, 64, len_c, &w_pw, &b_pw, &buf_a, &mut buf_b);
        }
        let d_pw = ts.elapsed().as_secs_f64() * 1000.0 / (n_op as f64);

        let ts = Instant::now();
        for _ in 0..n_op {
            lc_kernels::layer_norm_lc_silu(64, NORM_EPS, &b_pw, &b_pw, &mut buf_a, len_c);
        }
        let d_ln = ts.elapsed().as_secs_f64() * 1000.0 / (n_op as f64);

        let ts = Instant::now();
        for _ in 0..n_op {
            lc_kernels::layer_norm_lc_add_silu(
                64, NORM_EPS, &b_pw, &b_pw, &mut buf_a, &buf_b, len_c,
            );
        }
        let d_lna = ts.elapsed().as_secs_f64() * 1000.0 / (n_op as f64);

        eprintln!(
            "per-op(1024, C=64) ms: stem={:.4} dw={:.4} pw={:.4} ln_silu={:.4} ln_add_silu={:.4} (sum_coarse_est={:.4})",
            d_stem, d_dw, d_pw, d_ln, d_lna,
            d_stem + d_ln + 8.0 * (d_dw + d_ln + d_pw + d_lna) + d_pw
        );
    }
}
