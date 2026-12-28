use confluence::nn::{
    load_embedded_boundary_net, load_embedded_path_scorer_net, CflwWeights, PathScorerNet,
    EMBEDDED_PATH_SCORER_NET_BYTES, LOCUS_COMP_IN_DIM, LOCUS_COMP_ME_HIDDEN, LOCUS_COMP_SE_HIDDEN,
    LOCUS_N_HEADS, PAIR_REL_DIM, PATH_GLOBAL_DIM_EXTENDED, PATH_GLOBAL_DIM_FULL,
    PATH_GLOBAL_DIM_LOCUS, SCORER_D_MODEL, SCORER_MLP_DIM, SCORER_MULTIVIEW_POOL_DIM,
    SCORER_MV_PROJ_DIM,
};
use confluence::types::{FINE_WINDOW_LEN, NUM_BOUNDARY_CHANNELS, PATH_GLOBAL_DIM, PATH_TOKEN_DIM};
use half::f16;
use std::path::PathBuf;

const MAX_ABS_TOL: f32 = 1e-3;

fn parse_floats(line: &str, prefix: &str) -> Vec<f32> {
    let rest = line
        .strip_prefix(prefix)
        .unwrap_or_else(|| panic!("expected prefix '{}' in '{}'", prefix, line))
        .trim();
    if rest.is_empty() {
        return Vec::new();
    }
    rest.split_whitespace()
        .map(|tok| tok.parse::<f32>().expect("valid f32"))
        .collect()
}

fn assert_slice_close(label: &str, rust: &[f32], pytorch: &[f32]) {
    assert_eq!(
        rust.len(),
        pytorch.len(),
        "{}: length mismatch {} vs {}",
        label,
        rust.len(),
        pytorch.len()
    );
    let mut max_diff = 0.0_f32;
    let mut max_idx = 0usize;
    for (i, (&r, &p)) in rust.iter().zip(pytorch.iter()).enumerate() {
        let d = (r - p).abs();
        if d > max_diff {
            max_diff = d;
            max_idx = i;
        }
    }
    assert!(
        max_diff < MAX_ABS_TOL,
        "{}: max |rust - pytorch| = {} >= {} at idx {} (rust={}, pytorch={})",
        label,
        max_diff,
        MAX_ABS_TOL,
        max_idx,
        rust[max_idx],
        pytorch[max_idx]
    );
}

#[test]
fn rust_vs_pytorch_golden_parity_under_1e_3() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let fixture_path = manifest_dir.join("tests/fixtures/nn_parity_golden.txt");
    let raw = std::fs::read_to_string(&fixture_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {}", fixture_path.display(), e));
    let lines: Vec<&str> = raw
        .lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .collect();

    let bnet = load_embedded_boundary_net().expect("load BoundaryNet");
    let pnet = load_embedded_path_scorer_net().expect("load PathScorerNet");
    let embedded_gdim = pnet.global_dim();
    assert!(matches!(
        embedded_gdim,
        PATH_GLOBAL_DIM_LOCUS | PATH_GLOBAL_DIM_FULL | PATH_GLOBAL_DIM_EXTENDED
    ));
    assert!(pnet.has_locus_encoder());

    let mut i = 0usize;
    let mut coarse_cases = 0usize;
    let mut fine_cases = 0usize;
    let mut scorer_cases = 0usize;
    let mut locus_cases = 0usize;
    let mut dual_head_locus_cases = 0usize;
    let mut pair_bias_locus_cases = 0usize;
    let mut unified_locus_cases = 0usize;
    let mut pnet_dual_blob: Option<Vec<u8>> = None;
    let mut pnet_dual: Option<PathScorerNet> = None;
    let mut pnet_pair: Option<PathScorerNet> = None;

    while i < lines.len() {
        let parts: Vec<&str> = lines[i].split_whitespace().collect();
        match parts[0] {
            "BOUNDARY_COARSE" => {
                let name = parts[1];
                let len: usize = parts[2].parse().unwrap();
                let inp = parse_floats(lines[i + 1], "IN ");
                assert_eq!(inp.len(), NUM_BOUNDARY_CHANNELS * len);
                let exp_tss = parse_floats(lines[i + 2], "OUT_TSS_LOGITS ");
                let exp_tes = parse_floats(lines[i + 3], "OUT_TES_LOGITS ");
                let exp_ttz = parse_floats(lines[i + 4], "OUT_TTZ_LOGITS ");
                let exp_split = parse_floats(lines[i + 5], "OUT_SPLIT_LOGITS ");
                let exp_state = parse_floats(lines[i + 6], "OUT_STATE_PROBS ");

                let out = bnet.forward_coarse(&inp, len);
                assert_slice_close(&format!("{name}.tss_logits"), &out.tss_logits, &exp_tss);
                assert_slice_close(&format!("{name}.tes_logits"), &out.tes_logits, &exp_tes);
                assert_slice_close(&format!("{name}.ttz_logits"), &out.ttz_logits, &exp_ttz);
                assert_slice_close(
                    &format!("{name}.split_logits"),
                    &out.split_logits,
                    &exp_split,
                );

                let got_state: Vec<f32> = out
                    .state_probs
                    .iter()
                    .flat_map(|s| s.iter().copied())
                    .collect();
                assert_slice_close(&format!("{name}.state_probs"), &got_state, &exp_state);

                coarse_cases += 1;
                i += 7;
            }
            "BOUNDARY_FINE" => {
                let name = parts[1];
                let len: usize = parts[2].parse().unwrap();
                assert_eq!(len, FINE_WINDOW_LEN);
                let inp = parse_floats(lines[i + 1], "IN ");
                let exp_tss = parse_floats(lines[i + 2], "OUT_TSS_LOGITS ");
                let exp_tes = parse_floats(lines[i + 3], "OUT_TES_LOGITS ");
                let exp_split = parse_floats(lines[i + 4], "OUT_SPLIT_LOGITS ");

                let out = bnet.forward_fine(&inp, None);
                assert_slice_close(&format!("{name}.tss_logits"), &out.tss_logits, &exp_tss);
                assert_slice_close(&format!("{name}.tes_logits"), &out.tes_logits, &exp_tes);
                assert_slice_close(
                    &format!("{name}.split_logits"),
                    &out.split_logits,
                    &exp_split,
                );

                fine_cases += 1;
                i += 5;
            }
            "PATH_SCORER" => {
                let name = parts[1];
                let seq_len: usize = parts[2].parse().unwrap();
                let tok_flat = parse_floats(lines[i + 1], "TOKENS ");
                let glob_flat = parse_floats(lines[i + 2], "GLOBAL ");
                let exp_out = parse_floats(lines[i + 3], "OUT ");

                assert_eq!(tok_flat.len(), seq_len * PATH_TOKEN_DIM);
                assert_eq!(glob_flat.len(), embedded_gdim);
                assert_eq!(exp_out.len(), 2);

                let tokens: Vec<[f32; PATH_TOKEN_DIM]> =
                    tok_flat.as_chunks::<PATH_TOKEN_DIM>().0.to_vec();

                let (raw_logit, scaled_logit) = pnet.forward(&tokens, &glob_flat);
                assert_slice_close(
                    &format!("{name}.logits"),
                    &[raw_logit, scaled_logit],
                    &exp_out,
                );

                scorer_cases += 1;
                i += 4;
            }
            "PATH_LOCUS" => {
                let name = parts[1];
                let m: usize = parts[2].parse().unwrap();
                let mut cand_tokens: Vec<Vec<[f32; PATH_TOKEN_DIM]>> = Vec::with_capacity(m);
                let mut cand_globals: Vec<Vec<f32>> = Vec::with_capacity(m);
                let mut exp_outs: Vec<Vec<f32>> = Vec::with_capacity(m);

                let mut cursor = i + 1;
                for _ in 0..m {
                    let c_parts: Vec<&str> = lines[cursor].split_whitespace().collect();
                    assert_eq!(c_parts[0], "CAND");
                    let seq_len: usize = c_parts[1].parse().unwrap();
                    let tok_flat = parse_floats(lines[cursor + 1], "TOKENS ");
                    let glob_flat = parse_floats(lines[cursor + 2], "GLOBAL ");
                    let exp_out = parse_floats(lines[cursor + 3], "OUT ");
                    assert_eq!(tok_flat.len(), seq_len * PATH_TOKEN_DIM);
                    assert_eq!(glob_flat.len(), embedded_gdim);
                    assert_eq!(exp_out.len(), 2);

                    let tokens: Vec<[f32; PATH_TOKEN_DIM]> =
                        tok_flat.as_chunks::<PATH_TOKEN_DIM>().0.to_vec();
                    cand_tokens.push(tokens);
                    cand_globals.push(glob_flat);
                    exp_outs.push(exp_out);
                    cursor += 4;
                }

                let refs: Vec<(&[[f32; PATH_TOKEN_DIM]], &[f32])> = cand_tokens
                    .iter()
                    .zip(cand_globals.iter())
                    .map(|(t, g)| (t.as_slice(), g.as_slice()))
                    .collect();
                let got_locus = pnet
                    .forward_locus_batch(&refs)
                    .expect("forward_locus_batch");
                assert_eq!(got_locus.len(), m);

                let mut any_differs_from_singleton = false;
                for (ci, (&(raw, scaled), exp_out)) in
                    got_locus.iter().zip(exp_outs.iter()).enumerate()
                {
                    assert_slice_close(&format!("{name}[{ci}].logits"), &[raw, scaled], exp_out);
                    let (raw_s, _) = pnet.forward(&cand_tokens[ci], &cand_globals[ci]);
                    if (raw - raw_s).abs() > 1e-4 {
                        any_differs_from_singleton = true;
                    }
                }
                assert!(
                    any_differs_from_singleton,
                    "M=3 locus Set-Transformer should yield cross-candidate context different from M=1"
                );

                locus_cases += 1;
                i = cursor;
            }
            "SE_HEAD_PATCH" => {
                let dual_temp: f32 = parts[1].parse().unwrap();
                let dual_se_temp: f32 = parts[2].parse().unwrap();
                let orig = CflwWeights::from_bytes(EMBEDDED_PATH_SCORER_NET_BYTES).unwrap();
                let mut patch_tensors: std::collections::HashMap<String, (Vec<usize>, Vec<f32>)> =
                    std::collections::HashMap::new();
                for offset in 1..=6 {
                    let t_parts: Vec<&str> = lines[i + offset].split_whitespace().collect();
                    assert_eq!(t_parts[0], "SE_HEAD_TENSOR");
                    let tname = t_parts[1].to_owned();
                    let vals: Vec<f32> = t_parts[2..]
                        .iter()
                        .map(|tok| tok.parse::<f32>().expect("valid f32"))
                        .collect();
                    let shape = match tname.as_str() {
                        "se_head.ln.weight" | "se_head.ln.bias" => vec![128],
                        "se_head.fc1.weight" => vec![64, 128],
                        "se_head.fc1.bias" => vec![64],
                        "se_head.out.weight" => vec![1, 64],
                        "se_head.out.bias" => vec![1],
                        other => panic!("unexpected SE_HEAD_TENSOR '{other}'"),
                    };
                    patch_tensors.insert(tname, (shape, vals));
                }

                let emb_pool_dim = if pnet.has_multiview_pool() {
                    SCORER_MULTIVIEW_POOL_DIM
                } else {
                    SCORER_D_MODEL
                };
                let dual_gdim = PATH_GLOBAL_DIM_FULL;
                let mut merged: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
                for name in orig.tensor_names() {
                    if name.starts_with("se_head.")
                        || name == "se_temperature"
                        || name == "locus_enc.0.pair_bias.weight"
                        || name.starts_with("locus_enc.1.")
                        || name.starts_with("comp_head.")
                        || name.starts_with("se_comp_head.")
                        || name.starts_with("pool.junc_proj.")
                        || name.starts_with("pool.first_proj.")
                        || name.starts_with("pool.last_proj.")
                    {
                        continue;
                    }
                    let t = &orig.tensors[name];
                    if name == "temperature" {
                        merged.push((name.clone(), vec![1], vec![dual_temp]));
                    } else if name == "mlp_in.weight"
                        && (emb_pool_dim != SCORER_D_MODEL || embedded_gdim != dual_gdim)
                    {
                        let old_cols = t.shape[1];
                        let new_cols = SCORER_D_MODEL + dual_gdim;
                        let mut sliced = Vec::with_capacity(SCORER_MLP_DIM * new_cols);
                        for r in 0..SCORER_MLP_DIM {
                            let row = &t.data[r * old_cols..(r + 1) * old_cols];
                            sliced.extend_from_slice(&row[..SCORER_D_MODEL]);
                            sliced.extend_from_slice(&row[emb_pool_dim..emb_pool_dim + dual_gdim]);
                        }
                        merged.push((name.clone(), vec![SCORER_MLP_DIM, new_cols], sliced));
                    } else {
                        merged.push((name.clone(), t.shape.clone(), t.data.clone()));
                    }
                }
                for tname in [
                    "se_head.ln.weight",
                    "se_head.ln.bias",
                    "se_head.fc1.weight",
                    "se_head.fc1.bias",
                    "se_head.out.weight",
                    "se_head.out.bias",
                ] {
                    let (shape, vals) = patch_tensors.remove(tname).unwrap();
                    merged.push((tname.to_owned(), shape, vals));
                }
                merged.push(("se_temperature".to_owned(), vec![1], vec![dual_se_temp]));

                let mut blob = Vec::new();
                blob.extend_from_slice(b"CFLW");
                blob.extend_from_slice(&1_u16.to_le_bytes());
                blob.extend_from_slice(&(merged.len() as u32).to_le_bytes());
                for (name, shape, vals) in &merged {
                    let nb = name.as_bytes();
                    blob.extend_from_slice(&(nb.len() as u16).to_le_bytes());
                    blob.extend_from_slice(nb);
                    blob.push(shape.len() as u8);
                    for &d in shape {
                        blob.extend_from_slice(&(d as u32).to_le_bytes());
                    }
                    blob.push(1);
                    for &v in vals {
                        blob.extend_from_slice(&f16::from_f32(v).to_le_bytes());
                    }
                }
                let built =
                    PathScorerNet::from_bytes(&blob).expect("build dual-head PathScorerNet");
                assert!(built.has_se_head());
                assert!((built.temperature() - dual_temp).abs() < 1e-3);
                assert!((built.se_temperature() - dual_se_temp).abs() < 1e-3);
                pnet_dual_blob = Some(blob);
                pnet_dual = Some(built);
                i += 7;
            }
            "PATH_LOCUS_DUAL_HEAD" => {
                let net_dual = pnet_dual
                    .as_ref()
                    .expect("SE_HEAD_PATCH must precede PATH_LOCUS_DUAL_HEAD");
                let name = parts[1];
                let m: usize = parts[2].parse().unwrap();
                let mut cand_tokens: Vec<Vec<[f32; PATH_TOKEN_DIM]>> = Vec::with_capacity(m);
                let mut cand_globals: Vec<Vec<f32>> = Vec::with_capacity(m);
                let mut exp_outs: Vec<Vec<f32>> = Vec::with_capacity(m);

                let mut cursor = i + 1;
                for _ in 0..m {
                    let c_parts: Vec<&str> = lines[cursor].split_whitespace().collect();
                    assert_eq!(c_parts[0], "CAND");
                    let seq_len: usize = c_parts[1].parse().unwrap();
                    let tok_flat = parse_floats(lines[cursor + 1], "TOKENS ");
                    let glob_flat = parse_floats(lines[cursor + 2], "GLOBAL ");
                    let exp_out = parse_floats(lines[cursor + 3], "OUT ");
                    assert_eq!(tok_flat.len(), seq_len * PATH_TOKEN_DIM);
                    assert_eq!(glob_flat.len(), PATH_GLOBAL_DIM_FULL);
                    assert_eq!(exp_out.len(), 2);

                    let tokens: Vec<[f32; PATH_TOKEN_DIM]> =
                        tok_flat.as_chunks::<PATH_TOKEN_DIM>().0.to_vec();
                    cand_tokens.push(tokens);
                    cand_globals.push(glob_flat);
                    exp_outs.push(exp_out);
                    cursor += 4;
                }

                let refs: Vec<(&[[f32; PATH_TOKEN_DIM]], &[f32])> = cand_tokens
                    .iter()
                    .zip(cand_globals.iter())
                    .map(|(t, g)| (t.as_slice(), g.as_slice()))
                    .collect();
                let got_locus = net_dual
                    .forward_locus_batch(&refs)
                    .expect("dual-head forward_locus_batch");
                assert_eq!(got_locus.len(), m);

                for (ci, (&(raw, scaled), exp_out)) in
                    got_locus.iter().zip(exp_outs.iter()).enumerate()
                {
                    assert_slice_close(&format!("{name}[{ci}].logits"), &[raw, scaled], exp_out);
                }

                dual_head_locus_cases += 1;
                i = cursor;
            }
            "PAIR_BIAS_PATCH" => {
                let gdim: usize = parts[1].parse().unwrap();
                assert_eq!(gdim, PATH_GLOBAL_DIM_FULL);
                let base_blob = pnet_dual_blob
                    .as_ref()
                    .expect("SE_HEAD_PATCH must precede PAIR_BIAS_PATCH");
                let orig = CflwWeights::from_bytes(base_blob).unwrap();

                let mut pair_mlp_w: Option<Vec<f32>> = None;
                let mut pair_pb_w: Option<Vec<f32>> = None;
                for offset in 1..=2 {
                    let t_parts: Vec<&str> = lines[i + offset].split_whitespace().collect();
                    assert_eq!(t_parts[0], "PAIR_BIAS_TENSOR");
                    let tname = t_parts[1];
                    let vals: Vec<f32> = t_parts[2..]
                        .iter()
                        .map(|tok| tok.parse::<f32>().expect("valid f32"))
                        .collect();
                    match tname {
                        "mlp_in.weight" => pair_mlp_w = Some(vals),
                        "locus_enc.0.pair_bias.weight" => pair_pb_w = Some(vals),
                        other => panic!("unexpected PAIR_BIAS_TENSOR '{other}'"),
                    }
                }
                let mlp_w = pair_mlp_w.expect("mlp_in.weight");
                let pb_w = pair_pb_w.expect("locus_enc.0.pair_bias.weight");

                let mut merged: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
                for name in orig.tensor_names() {
                    if name == "mlp_in.weight" {
                        merged.push((
                            "mlp_in.weight".to_owned(),
                            vec![SCORER_MLP_DIM, SCORER_D_MODEL + PATH_GLOBAL_DIM_FULL],
                            mlp_w.clone(),
                        ));
                    } else if name != "locus_enc.0.pair_bias.weight" {
                        let t = &orig.tensors[name];
                        merged.push((name.clone(), t.shape.clone(), t.data.clone()));
                    }
                }
                merged.push((
                    "locus_enc.0.pair_bias.weight".to_owned(),
                    vec![LOCUS_N_HEADS, PAIR_REL_DIM],
                    pb_w,
                ));

                let mut blob = Vec::new();
                blob.extend_from_slice(b"CFLW");
                blob.extend_from_slice(&1_u16.to_le_bytes());
                blob.extend_from_slice(&(merged.len() as u32).to_le_bytes());
                for (name, shape, vals) in &merged {
                    let nb = name.as_bytes();
                    blob.extend_from_slice(&(nb.len() as u16).to_le_bytes());
                    blob.extend_from_slice(nb);
                    blob.push(shape.len() as u8);
                    for &d in shape {
                        blob.extend_from_slice(&(d as u32).to_le_bytes());
                    }
                    blob.push(1);
                    for &v in vals {
                        blob.extend_from_slice(&f16::from_f32(v).to_le_bytes());
                    }
                }
                let built =
                    PathScorerNet::from_bytes(&blob).expect("build pair-bias PathScorerNet");
                assert_eq!(built.global_dim(), PATH_GLOBAL_DIM_FULL);
                assert!(built.has_se_head());
                assert!(built.has_pair_bias());
                pnet_pair = Some(built);
                i += 3;
            }
            "PATH_LOCUS_PAIR_BIAS" => {
                let net_pair = pnet_pair
                    .as_ref()
                    .expect("PAIR_BIAS_PATCH must precede PATH_LOCUS_PAIR_BIAS");
                let name = parts[1];
                let m: usize = parts[2].parse().unwrap();
                let pr_flat = parse_floats(lines[i + 1], "PAIR_REL ");
                assert_eq!(pr_flat.len(), m * m * PAIR_REL_DIM);
                let pair_rel: Vec<[f32; PAIR_REL_DIM]> =
                    pr_flat.as_chunks::<PAIR_REL_DIM>().0.to_vec();

                let mut cand_tokens: Vec<Vec<[f32; PATH_TOKEN_DIM]>> = Vec::with_capacity(m);
                let mut cand_globals: Vec<[f32; PATH_GLOBAL_DIM_FULL]> = Vec::with_capacity(m);
                let mut exp_outs: Vec<Vec<f32>> = Vec::with_capacity(m);

                let mut cursor = i + 2;
                for _ in 0..m {
                    let c_parts: Vec<&str> = lines[cursor].split_whitespace().collect();
                    assert_eq!(c_parts[0], "CAND");
                    let seq_len: usize = c_parts[1].parse().unwrap();
                    let tok_flat = parse_floats(lines[cursor + 1], "TOKENS ");
                    let glob_flat = parse_floats(lines[cursor + 2], "GLOBAL ");
                    let exp_out = parse_floats(lines[cursor + 3], "OUT ");
                    assert_eq!(tok_flat.len(), seq_len * PATH_TOKEN_DIM);
                    assert_eq!(glob_flat.len(), PATH_GLOBAL_DIM_FULL);
                    assert_eq!(exp_out.len(), 2);

                    let tokens: Vec<[f32; PATH_TOKEN_DIM]> =
                        tok_flat.as_chunks::<PATH_TOKEN_DIM>().0.to_vec();
                    let global: [f32; PATH_GLOBAL_DIM_FULL] = glob_flat.try_into().unwrap();
                    cand_tokens.push(tokens);
                    cand_globals.push(global);
                    exp_outs.push(exp_out);
                    cursor += 4;
                }

                let refs: Vec<(&[[f32; PATH_TOKEN_DIM]], &[f32])> = cand_tokens
                    .iter()
                    .zip(cand_globals.iter())
                    .map(|(t, g)| (t.as_slice(), g.as_slice()))
                    .collect();
                let got_locus = net_pair
                    .forward_locus_batch_with_relations(&refs, Some(&pair_rel))
                    .expect("pair-bias forward_locus_batch_with_relations");
                assert_eq!(got_locus.len(), m);

                // Strictly verify synthetic pair-bias PyTorch<->Rust parity < 1e-4!
                for (ci, (&(raw, scaled), exp_out)) in
                    got_locus.iter().zip(exp_outs.iter()).enumerate()
                {
                    assert!(
                        (raw - exp_out[0]).abs() < 1e-4 && (scaled - exp_out[1]).abs() < 1e-4,
                        "{name}[{ci}]: pair-bias parity > 1e-4: rust=({raw}, {scaled}) vs pytorch=({}, {})",
                        exp_out[0],
                        exp_out[1]
                    );
                }

                pair_bias_locus_cases += 1;
                i = cursor;
            }
            "PATH_LOCUS_UNIFIED" => {
                let name = parts[1];
                let gdim: usize = parts[2].parse().unwrap();
                let m: usize = parts[3].parse().unwrap();
                assert_eq!(gdim, PATH_GLOBAL_DIM_EXTENDED);

                let uni_blob =
                    build_deterministic_unified_cflw_blob(gdim, 1.25, 0.625, 0.125, -0.1875);
                let net_uni =
                    PathScorerNet::from_bytes(&uni_blob).expect("build unified PathScorerNet");
                assert_eq!(net_uni.global_dim(), PATH_GLOBAL_DIM_EXTENDED);
                assert!(net_uni.has_multiview_pool());
                assert_eq!(net_uni.num_locus_layers(), 2);
                assert!(net_uni.has_pair_bias());
                assert!(net_uni.has_se_head());
                assert!(net_uni.has_locus_comp());
                assert!(net_uni.is_unified());

                let pr_flat = parse_floats(lines[i + 1], "PAIR_REL ");
                assert_eq!(pr_flat.len(), m * m * PAIR_REL_DIM);
                let pair_rel: Vec<[f32; PAIR_REL_DIM]> =
                    pr_flat.as_chunks::<PAIR_REL_DIM>().0.to_vec();

                let mut cand_tokens: Vec<Vec<[f32; PATH_TOKEN_DIM]>> = Vec::with_capacity(m);
                let mut cand_globals: Vec<Vec<f32>> = Vec::with_capacity(m);
                let mut exp_outs: Vec<Vec<f32>> = Vec::with_capacity(m);

                let mut cursor = i + 2;
                for _ in 0..m {
                    let c_parts: Vec<&str> = lines[cursor].split_whitespace().collect();
                    assert_eq!(c_parts[0], "CAND");
                    let seq_len: usize = c_parts[1].parse().unwrap();
                    let tok_flat = parse_floats(lines[cursor + 1], "TOKENS ");
                    let glob_flat = parse_floats(lines[cursor + 2], "GLOBAL ");
                    let exp_out = parse_floats(lines[cursor + 3], "OUT ");
                    assert_eq!(tok_flat.len(), seq_len * PATH_TOKEN_DIM);
                    assert_eq!(glob_flat.len(), gdim);
                    assert_eq!(exp_out.len(), 2);

                    let tokens: Vec<[f32; PATH_TOKEN_DIM]> =
                        tok_flat.as_chunks::<PATH_TOKEN_DIM>().0.to_vec();
                    cand_tokens.push(tokens);
                    cand_globals.push(glob_flat);
                    exp_outs.push(exp_out);
                    cursor += 4;
                }
                let exp_s1 = parse_floats(lines[cursor], "OUT_SINGLETON2 ");
                assert_eq!(exp_s1.len(), 2);
                cursor += 1;

                let refs: Vec<(&[[f32; PATH_TOKEN_DIM]], &[f32])> = cand_tokens
                    .iter()
                    .zip(cand_globals.iter())
                    .map(|(t, g)| (t.as_slice(), g.as_slice()))
                    .collect();
                let got_locus = net_uni
                    .forward_locus_batch_with_relations(&refs, Some(&pair_rel))
                    .expect("unified forward_locus_batch_with_relations");
                assert_eq!(got_locus.len(), m);

                // Strictly verify unified PyTorch<->Rust fp16 parity < 1e-4 across all new layers
                for (ci, (&(raw, scaled), exp_out)) in
                    got_locus.iter().zip(exp_outs.iter()).enumerate()
                {
                    assert!(
                        (raw - exp_out[0]).abs() < 1e-4 && (scaled - exp_out[1]).abs() < 1e-4,
                        "{name}[{ci}]: unified parity > 1e-4: rust=({raw}, {scaled}) vs pytorch=({}, {})",
                        exp_out[0],
                        exp_out[1]
                    );
                }

                // Also verify key_subset path with full keys == 0..m matches < 1e-4
                let all_keys: Vec<usize> = (0..m).collect();
                let got_key_sub = net_uni
                    .forward_locus_batch_with_key_relations(&refs, &all_keys, Some(&pair_rel))
                    .expect("unified key_subset");
                for (ci, (&(raw, scaled), exp_out)) in
                    got_key_sub.iter().zip(exp_outs.iter()).enumerate()
                {
                    assert!(
                        (raw - exp_out[0]).abs() < 1e-4 && (scaled - exp_out[1]).abs() < 1e-4,
                        "{name}[{ci}] key_subset parity > 1e-4: rust=({raw}, {scaled}) vs pytorch=({}, {})",
                        exp_out[0],
                        exp_out[1]
                    );
                }

                // Verify M=1 singleton parity < 1e-4
                let (s1_raw, s1_scaled) = net_uni.forward(&cand_tokens[2], &cand_globals[2]);
                assert!(
                    (s1_raw - exp_s1[0]).abs() < 1e-4 && (s1_scaled - exp_s1[1]).abs() < 1e-4,
                    "{name}.singleton2 parity > 1e-4: rust=({s1_raw}, {s1_scaled}) vs pytorch=({}, {})",
                    exp_s1[0],
                    exp_s1[1]
                );

                unified_locus_cases += 1;
                i = cursor;
            }
            other => panic!("unexpected golden directive '{}'", other),
        }
    }

    assert_eq!(coarse_cases, 2);
    assert_eq!(fine_cases, 1);
    assert_eq!(scorer_cases, 4);
    assert_eq!(locus_cases, 1);
    assert_eq!(dual_head_locus_cases, 1);
    assert_eq!(pair_bias_locus_cases, 1);
    assert_eq!(unified_locus_cases, 1);
}

fn build_deterministic_unified_cflw_blob(
    global_dim: usize,
    temp: f32,
    se_temp: f32,
    me_post_bias: f32,
    se_post_bias: f32,
) -> Vec<u8> {
    let lcg_vals = |n: usize, seed: u32, center: f32| -> Vec<f32> {
        let mut s = seed;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let k = ((s >> 23) as i32) - 256;
            out.push(center + (k as f32) / 1024.0);
        }
        out
    };

    let seed = std::cell::Cell::new(2026_u32);
    let next_w = |n: usize| -> Vec<f32> {
        let s = seed.get().wrapping_add(31);
        seed.set(s);
        lcg_vals(n, s, 0.0)
    };
    let next_ln = |n: usize| -> Vec<f32> {
        let s = seed.get().wrapping_add(31);
        seed.set(s);
        lcg_vals(n, s, 1.0)
    };

    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
        ("tok_proj.weight".into(), vec![64, 12], next_w(64 * 12)),
        ("tok_proj.bias".into(), vec![64], next_w(64)),
        ("tok_ln.weight".into(), vec![64], next_ln(64)),
        ("tok_ln.bias".into(), vec![64], next_w(64)),
    ];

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
        let nb = name.as_bytes();
        blob.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        blob.extend_from_slice(nb);
        blob.push(shape.len() as u8);
        for &d in shape {
            blob.extend_from_slice(&(d as u32).to_le_bytes());
        }
        blob.push(1);
        for &v in vals {
            blob.extend_from_slice(&f16::from_f32(v).to_le_bytes());
        }
    }
    blob
}

#[test]
fn path_scorer_temperature_clamping_and_scaling() {
    // Rebuild a CFLW blob from embedded PathScorerNet with custom temperature T=0.5 and T=0.0
    let make_with_temp = |temp: f32| -> PathScorerNet {
        let orig = CflwWeights::from_bytes(EMBEDDED_PATH_SCORER_NET_BYTES).unwrap();
        let mut blob = Vec::new();
        blob.extend_from_slice(b"CFLW");
        blob.extend_from_slice(&1_u16.to_le_bytes());
        blob.extend_from_slice(&(orig.num_tensors() as u32).to_le_bytes());
        for name in orig.tensor_names() {
            let t = &orig.tensors[name];
            let nb = name.as_bytes();
            blob.extend_from_slice(&(nb.len() as u16).to_le_bytes());
            blob.extend_from_slice(nb);
            blob.push(t.shape.len() as u8);
            for &d in &t.shape {
                blob.extend_from_slice(&(d as u32).to_le_bytes());
            }
            blob.push(1); // f16
            if name == "temperature" {
                blob.extend_from_slice(&f16::from_f32(temp).to_le_bytes());
            } else {
                for &v in &t.data {
                    blob.extend_from_slice(&f16::from_f32(v).to_le_bytes());
                }
            }
        }
        PathScorerNet::from_bytes(&blob).unwrap()
    };

    let tokens = [[0.4_f32; PATH_TOKEN_DIM], [1.1_f32; PATH_TOKEN_DIM]];
    let global = [0.2_f32; PATH_GLOBAL_DIM];

    let net_half = make_with_temp(0.5);
    let (raw, scaled) = net_half.forward(&tokens, &global);
    assert!((scaled - raw / 0.5).abs() < 1e-5);

    // Zero or negative temperature must clamp safely to >= 1e-3 (never NaN/Inf)
    let net_zero = make_with_temp(0.0);
    let (raw_z, scaled_z) = net_zero.forward(&tokens, &global);
    assert!(raw_z.is_finite());
    assert!(scaled_z.is_finite());
    assert!((net_zero.temperature() - 1e-3).abs() < 1e-7);
}

#[test]
fn se_temperature_clamping_and_dual_head_scaling() {
    let orig = CflwWeights::from_bytes(EMBEDDED_PATH_SCORER_NET_BYTES).unwrap();
    let make_dual = |temp: f32, se_temp: f32| -> PathScorerNet {
        let mut extra: Vec<(&str, Vec<usize>, Vec<f32>)> = vec![
            ("se_head.ln.weight", vec![128], vec![1.0; 128]),
            ("se_head.ln.bias", vec![128], vec![0.0; 128]),
            ("se_head.fc1.weight", vec![64, 128], vec![0.0; 64 * 128]),
            ("se_head.fc1.bias", vec![64], vec![0.0; 64]),
            ("se_head.out.weight", vec![1, 64], vec![0.0; 64]),
            ("se_head.out.bias", vec![1], vec![1.25]),
            ("se_temperature", vec![1], vec![se_temp]),
        ];
        let base_names: Vec<&String> = orig
            .tensor_names()
            .iter()
            .filter(|name| !name.starts_with("se_head.") && *name != "se_temperature")
            .collect();
        let mut blob = Vec::new();
        blob.extend_from_slice(b"CFLW");
        blob.extend_from_slice(&1_u16.to_le_bytes());
        blob.extend_from_slice(&((base_names.len() + extra.len()) as u32).to_le_bytes());
        let write_t = |buf: &mut Vec<u8>, name: &str, shape: &[usize], data: &[f32]| {
            let nb = name.as_bytes();
            buf.extend_from_slice(&(nb.len() as u16).to_le_bytes());
            buf.extend_from_slice(nb);
            buf.push(shape.len() as u8);
            for &d in shape {
                buf.extend_from_slice(&(d as u32).to_le_bytes());
            }
            buf.push(1);
            for &v in data {
                buf.extend_from_slice(&f16::from_f32(v).to_le_bytes());
            }
        };
        for name in base_names {
            let t = &orig.tensors[name];
            if name == "temperature" {
                write_t(&mut blob, name, &t.shape, &[temp]);
            } else {
                write_t(&mut blob, name, &t.shape, &t.data);
            }
        }
        for (name, shape, data) in extra.drain(..) {
            write_t(&mut blob, name, &shape, &data);
        }
        PathScorerNet::from_bytes(&blob).unwrap()
    };

    let tok_se = [[0.4_f32; PATH_TOKEN_DIM]];
    let tok_me = [[0.4_f32; PATH_TOKEN_DIM], [1.1_f32; PATH_TOKEN_DIM]];
    let global_se = [0.2_f32; PATH_GLOBAL_DIM];
    let global_me = [0.2_f32; PATH_GLOBAL_DIM];

    let net_clamped = make_dual(0.75, 0.0);
    assert!(net_clamped.has_se_head());
    assert!((net_clamped.temperature() - 0.75).abs() < 1e-6);
    assert!((net_clamped.se_temperature() - 1e-3).abs() < 1e-7);

    let out = net_clamped
        .forward_locus_batch(&[(&tok_se, &global_se), (&tok_me, &global_me)])
        .unwrap();
    assert!(out[0].0.is_finite() && out[0].1.is_finite());
    assert!((out[0].1 - out[0].0 / 1e-3).abs() < 1e-2);
    assert!((out[1].1 - out[1].0 / 0.75).abs() < 1e-5);
}
