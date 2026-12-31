//! PathScorerNet feature extraction, inference, and calibrated Empirical Bayes cutoff.

pub mod features;
#[rustfmt::skip]
#[allow(clippy::excessive_precision, clippy::needless_range_loop)]
pub mod residual_cal;
pub mod scorer;

pub use features::{
    compute_depth_normalized_features, compute_locus_pair_relations,
    compute_locus_pair_relations_subset, compute_se_host_intron_readthrough_frac,
    compute_se_specificity_features, compute_snv_phasing_features, fasta_atract_penalty,
    fasta_pas_vs_atract_contrast, fasta_polya_logodds, fasta_splice_dinuc_logodds,
    is_contiguous_intron_subchain, partition_candidates_loci, populate_locus_path_features,
    populate_locus_relative_features, populate_locus_relative_features_group,
    populate_path_features, PATH_DEPTH_NORM_DIM,
};
pub use scorer::{
    bayes_expected_f1_threshold, bayes_expected_f1_threshold_with_alpha,
    refresh_cohort_tpm_features, renormalize_passed_tpm, score_candidates, score_nascent_tus,
    ScoredNascentTu, BAYES_EF1_ALPHA, SE_MIN_TAU,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::FastaStore;
    use crate::nn::load_embedded_path_scorer_net;
    use crate::types::{
        CandidateTranscript, ChromRegistry, CohortCalibration, EdgeKind, ExonNode, GraphEdge,
        NascentTu, RnaCalibration, ScoredTranscript, SpliceGraph, Strand, TssSupport, TuClass,
        PATH_GLOBAL_DIM, PATH_TOKEN_DIM,
    };
    use std::fs;
    use tempfile::TempDir;

    fn make_base_calib(n: usize) -> CohortCalibration {
        let rna = (0..n)
            .map(|i| RnaCalibration {
                sample_name: format!("s{i}"),
                norm_factor: 10.0,
                mu_bg: 0.5,
                mapped_bp: 1_000_000.0,
                ..RnaCalibration::default()
            })
            .collect();
        CohortCalibration {
            rna,
            ..CohortCalibration::default()
        }
    }

    fn make_base_candidate(
        chrom_id: usize,
        start: u32,
        end: u32,
        strand: Strand,
        exons: Vec<(u32, u32)>,
        weights: Vec<f32>,
        probs: Vec<f32>,
    ) -> CandidateTranscript {
        let introns: Vec<(u32, u32)> = exons.windows(2).map(|w| (w[0].1, w[1].0)).collect();
        let samples_active = probs.iter().filter(|&&p| p >= 0.5).count();
        CandidateTranscript {
            chrom_id,
            start,
            end,
            strand,
            exons,
            introns,
            weights_per_sample: weights,
            present_prob_per_sample: probs,
            samples_active,
            delta_mdl_on_removal: -12.0,
            p_tss: 0.9,
            p_tes: 0.85,
            alt_tss: Vec::new(),
            alt_tes: Vec::new(),
            is_guide_seeded: false,
            reference_id: None,
            ref_gene_name: None,
            nascent_matched: false,
            nascent_rate: 0.0,
            pause_index: 0.0,
            ttz_end: None,
            tss_support: TssSupport::RnaOnly,
            nascent_tss: None,
            token_features: Vec::new(),
            global_features: [0.0; PATH_GLOBAL_DIM],
            locus_bg_ratio: 1.0,
            cov_mean: 0.0,
            fpkm: 0.0,
            tpm_mean: 0.0,
            tpm_per_sample: Vec::new(),
            ..Default::default()
        }
    }

    fn write_test_fasta(dir: &TempDir, seq: &[u8]) -> FastaStore {
        let fa_path = dir.path().join("ref.fa");
        let fai_path = dir.path().join("ref.fa.fai");
        let seq_str = std::str::from_utf8(seq).unwrap();
        fs::write(&fa_path, format!(">chr1\n{seq_str}\n")).unwrap();
        // FAI columns: name, length, offset (after ">chr1\n" = 6), line_bases, line_width
        let len = seq.len();
        fs::write(&fai_path, format!("chr1\t{len}\t6\t{len}\t{}\n", len + 1)).unwrap();
        let mut reg = ChromRegistry::new();
        reg.get_or_insert("chr1", len as u32);
        FastaStore::open_with_registry(&fa_path, &reg).unwrap()
    }

    #[test]
    fn populate_features_and_fasta_priors_plus_and_minus() {
        let dir = TempDir::new().unwrap();
        let mut seq = vec![b'C'; 400];
        // Plus-strand intron [100, 200): GT at 100..102, AG at 198..200
        seq[100] = b'G';
        seq[101] = b'T';
        seq[198] = b'A';
        seq[199] = b'G';
        // Plus-strand polyA AATAAA in [-40, -10] before end=300 => [260, 290)
        seq[270..276].copy_from_slice(b"AATAAA");
        // Plus-strand A-tract downstream [300, 325) (ignored because polyA hexamer exists)
        seq[302..310].copy_from_slice(b"AAAAAAAA");

        let fasta = write_test_fasta(&dir, &seq);
        let calib = make_base_calib(2);

        let graph = SpliceGraph {
            chrom_id: 0,
            start: 50,
            end: 300,
            strand: Strand::Plus,
            source_node: 2,
            sink_node: 3,
            exons: vec![
                ExonNode {
                    id: 0,
                    start: 50,
                    end: 100,
                    is_tss_candidate: true,
                    is_tes_candidate: false,
                    p_tss: 0.9,
                    p_tes: 0.0,
                    cov_per_sample: vec![50.0, 0.0],
                    cov_cv_per_sample: vec![0.2, 0.0],
                    adj_intron_cov_per_sample: vec![1.0, 0.5],
                },
                ExonNode {
                    id: 1,
                    start: 200,
                    end: 300,
                    is_tss_candidate: false,
                    is_tes_candidate: true,
                    p_tss: 0.0,
                    p_tes: 0.85,
                    cov_per_sample: vec![100.0, 0.0],
                    cov_cv_per_sample: vec![0.1, 0.0],
                    adj_intron_cov_per_sample: vec![1.0, 0.5],
                },
            ],
            edges: vec![GraphEdge {
                id: 0,
                from: 0,
                to: 1,
                kind: EdgeKind::Splice,
                cov_per_sample: vec![40.0, 0.0],
                eff_len: 1.0,
                overhang_entropy: 0.85,
                junc_canonical_logodds: 0.0,
                junc_active_sample_frac: 0.5,
                junc_support: 40.0,
                junc_phasing_ratio: 0.75,
            }],
            phased_subpaths: Vec::new(),
            guide_transcripts: Vec::new(),
            has_nascent_locus: true,
            locus_bg_per_sample: vec![1.0, 0.5],
            nascent_rate_locus: 4.0,
            pause_index_locus: 6.0,
            ttz_end_locus: Some(360),
            tss_pause_dist_locus: 45.0,
            ..Default::default()
        };

        let mut cand = make_base_candidate(
            0,
            50,
            300,
            Strand::Plus,
            vec![(50, 100), (200, 300)],
            vec![60.0, 0.0],
            vec![0.99, 0.01],
        );
        cand.nascent_matched = true;
        cand.nascent_rate = 4.0;
        cand.pause_index = 6.0;
        cand.ttz_end = Some(360);
        cand.nascent_tss = Some(90); // 40 bp from TSS 50

        // Without FASTA: zero leakage priors
        populate_path_features(&graph, &mut cand, &calib, None);
        assert_eq!(cand.token_features.len(), 2);
        assert_eq!(cand.token_features[0][9], 0.0);
        assert_eq!(cand.global_features[11], 0.0);
        assert_eq!(cand.global_features[12], 0.0);
        assert_eq!(cand.global_features[18], 0.0);

        // With FASTA: exact priors
        populate_path_features(&graph, &mut cand, &calib, Some(&fasta));
        assert!((cand.token_features[0][0] - 50.0_f32.ln_1p()).abs() < 1e-6);
        assert!((cand.token_features[0][1] - 5.0_f32.ln_1p()).abs() < 1e-6);
        assert!((cand.token_features[0][2] - 0.2).abs() < 1e-6);
        assert!((cand.token_features[0][4] - 1.0).abs() < 1e-6); // is_first
        assert!((cand.token_features[0][6] - 1.0).abs() < 1e-6); // has_next
        assert!((cand.token_features[0][7] - 40.0_f32.ln_1p()).abs() < 1e-6);
        assert!((cand.token_features[0][8] - 0.85).abs() < 1e-6);
        assert!((cand.token_features[0][9] - 2.5).abs() < 1e-6); // GT-AG
        assert!((cand.token_features[0][10] - 0.75).abs() < 1e-6);
        assert!((cand.token_features[0][11] - 0.5).abs() < 1e-6);

        assert!((cand.token_features[1][5] - 1.0).abs() < 1e-6); // is_last
        assert_eq!(cand.token_features[1][6], 0.0);
        assert_eq!(cand.token_features[1][9], 0.0);

        // Global features
        assert!((cand.global_features[2] - 0.5).abs() < 1e-6); // 1 of 2 active
        assert!((cand.global_features[3] - (6.0_f32.ln_1p() * 0.99)).abs() < 1e-5);
        assert!((cand.global_features[5] - 1.0).abs() < 1e-6); // active_samples < 2 -> 1.0
        assert!((cand.global_features[6] - 6.0_f32.asinh()).abs() < 1e-6); // asinh(-(-12) / 2)
        assert!((cand.global_features[7] - 0.5).abs() < 1e-6); // 2-exon neutral 0.5
        assert!((cand.global_features[11] - 2.2).abs() < 1e-6); // AATAAA
        assert_eq!(cand.global_features[12], 0.0); // suppressed by polyA
        assert!((cand.global_features[15] - 1.0).abs() < 1e-6); // ttz >= end
        assert!((cand.global_features[16] - 40.0_f32.ln_1p()).abs() < 1e-6);
        assert_eq!(cand.global_features[17], 1.0); // has_nascent_locus
        assert_eq!(cand.global_features[18], 1.0); // has_fasta
        assert_eq!(cand.global_features[19], 0.0); // multi-exon
        assert_eq!(cand.global_features[20], 1.0); // multi-sample
        assert_eq!(cand.global_features[21], 0.0); // not guide
        assert_eq!(cand.global_features[22], 0.0);
        assert!((cand.global_features[23] - 1.0).abs() < 1e-6);
        assert_eq!(cand.global_features[24], 1.0);
        assert_eq!(cand.global_features[25], 0.0);
        assert_eq!(cand.global_features[26], 0.0);
        assert_eq!(cand.global_features[27], 0.0);
        assert!((cand.global_features[28] - 2.0_f32.ln()).abs() < 1e-6);
        assert_eq!(cand.global_features[29], 1.0); // default identifiability_score
        assert_eq!(cand.global_features[30], 1.0); // default safe_core_frac
        assert_eq!(cand.global_features[31], 1.0); // default phased_bubble_frac (0 bubbles)
        assert_eq!(cand.global_features[32], 0.0); // no long read support
        assert_eq!(cand.global_features[33], 0.0); // no long read cohort
        assert_eq!(cand.global_features[34], 0.0); // no kinetics
        assert_eq!(cand.global_features[35], 0.0); // no kinetics

        // Minus-strand internal priming A-tract (no polyA hexamer)
        let mut seq_m = vec![b'G'; 300];
        // Minus-strand intron [100, 200): revcomp(GT..AG) = CT at 100..102, AC at 198..200
        seq_m[100..102].copy_from_slice(b"CT");
        seq_m[198..200].copy_from_slice(b"AC");
        // Downstream of minus TES=50 is [25, 50); revcomp(T-tract) = A-tract
        seq_m[30..38].copy_from_slice(b"TTTTTTTT");
        let dir2 = TempDir::new().unwrap();
        let fasta_m = write_test_fasta(&dir2, &seq_m);
        assert!(
            (fasta_splice_dinuc_logodds(&fasta_m, 0, 100, 200, Strand::Minus) - 2.5).abs() < 1e-6
        );
        let polya_m = fasta_polya_logodds(&fasta_m, 0, 50, 250, Strand::Minus);
        assert_eq!(polya_m, 0.0);
        let atract_m = fasta_atract_penalty(&fasta_m, 0, 50, 250, Strand::Minus, polya_m);
        assert_eq!(atract_m, -4.0);
    }

    fn make_bias_scorer_net(bias: f32, temp: f32) -> crate::nn::PathScorerNet {
        use crate::nn::{
            CflwWeights, PATH_GLOBAL_DIM_LOCUS, SCORER_D_FF, SCORER_D_MODEL, SCORER_MLP_DIM,
        };
        use half::f16;
        let d = SCORER_D_MODEL;
        let ff = SCORER_D_FF;
        let mlp = SCORER_MLP_DIM;
        let fusion = d + PATH_GLOBAL_DIM_LOCUS;

        let mut tensors: Vec<(&str, Vec<u32>, Vec<f32>)> = vec![
            (
                "tok_proj.weight",
                vec![d as u32, PATH_TOKEN_DIM as u32],
                vec![0.0; d * PATH_TOKEN_DIM],
            ),
            ("tok_proj.bias", vec![d as u32], vec![0.0; d]),
            ("tok_ln.weight", vec![d as u32], vec![1.0; d]),
            ("tok_ln.bias", vec![d as u32], vec![0.0; d]),
            ("pool.attn.weight", vec![1, d as u32], vec![0.0; d]),
            ("pool.attn.bias", vec![1], vec![0.0]),
            (
                "mlp_in.weight",
                vec![mlp as u32, fusion as u32],
                vec![0.0; mlp * fusion],
            ),
            ("mlp_in.bias", vec![mlp as u32], vec![0.0; mlp]),
            ("mlp_in_ln.weight", vec![mlp as u32], vec![1.0; mlp]),
            ("mlp_in_ln.bias", vec![mlp as u32], vec![0.0; mlp]),
            ("head.weight", vec![1, mlp as u32], vec![0.0; mlp]),
            ("head.bias", vec![1], vec![bias]),
            ("temperature", vec![1], vec![temp]),
        ];

        let mut owned_names: Vec<String> = Vec::new();
        for i in 0..2 {
            owned_names.extend([
                format!("enc.{i}.ln1.weight"),
                format!("enc.{i}.ln1.bias"),
                format!("enc.{i}.qkv.weight"),
                format!("enc.{i}.qkv.bias"),
                format!("enc.{i}.out_proj.weight"),
                format!("enc.{i}.out_proj.bias"),
                format!("enc.{i}.ln2.weight"),
                format!("enc.{i}.ln2.bias"),
                format!("enc.{i}.ff1.weight"),
                format!("enc.{i}.ff1.bias"),
                format!("enc.{i}.ff2.weight"),
                format!("enc.{i}.ff2.bias"),
                format!("res.{i}.ln1.weight"),
                format!("res.{i}.ln1.bias"),
                format!("res.{i}.fc1.weight"),
                format!("res.{i}.fc1.bias"),
                format!("res.{i}.ln2.weight"),
                format!("res.{i}.ln2.bias"),
                format!("res.{i}.fc2.weight"),
                format!("res.{i}.fc2.bias"),
            ]);
        }

        let mut blob = Vec::new();
        let total = tensors.len() + owned_names.len();
        blob.extend_from_slice(b"CFLW");
        blob.extend_from_slice(&1_u16.to_le_bytes());
        blob.extend_from_slice(&(total as u32).to_le_bytes());

        let write_tensor = |buf: &mut Vec<u8>, name: &str, shape: &[u32], vals: &[f32]| {
            let nb = name.as_bytes();
            buf.extend_from_slice(&(nb.len() as u16).to_le_bytes());
            buf.extend_from_slice(nb);
            buf.push(shape.len() as u8);
            for &dim in shape {
                buf.extend_from_slice(&dim.to_le_bytes());
            }
            buf.push(1); // f16
            for &v in vals {
                buf.extend_from_slice(&f16::from_f32(v).to_le_bytes());
            }
        };

        for (name, shape, vals) in tensors.drain(..) {
            write_tensor(&mut blob, name, &shape, &vals);
        }

        for name in &owned_names {
            if name.starts_with("enc.") {
                if name.ends_with("ln1.weight") || name.ends_with("ln2.weight") {
                    write_tensor(&mut blob, name, &[d as u32], &vec![1.0; d]);
                } else if name.ends_with("ln1.bias")
                    || name.ends_with("ln2.bias")
                    || name.ends_with("out_proj.bias")
                    || name.ends_with("ff2.bias")
                {
                    write_tensor(&mut blob, name, &[d as u32], &vec![0.0; d]);
                } else if name.ends_with("qkv.weight") {
                    write_tensor(
                        &mut blob,
                        name,
                        &[(3 * d) as u32, d as u32],
                        &vec![0.0; 3 * d * d],
                    );
                } else if name.ends_with("qkv.bias") {
                    write_tensor(&mut blob, name, &[(3 * d) as u32], &vec![0.0; 3 * d]);
                } else if name.ends_with("out_proj.weight") {
                    write_tensor(&mut blob, name, &[d as u32, d as u32], &vec![0.0; d * d]);
                } else if name.ends_with("ff1.weight") {
                    write_tensor(&mut blob, name, &[ff as u32, d as u32], &vec![0.0; ff * d]);
                } else if name.ends_with("ff1.bias") {
                    write_tensor(&mut blob, name, &[ff as u32], &vec![0.0; ff]);
                } else if name.ends_with("ff2.weight") {
                    write_tensor(&mut blob, name, &[d as u32, ff as u32], &vec![0.0; d * ff]);
                }
            } else if name.starts_with("res.") {
                if name.ends_with("ln1.weight") || name.ends_with("ln2.weight") {
                    write_tensor(&mut blob, name, &[mlp as u32], &vec![1.0; mlp]);
                } else if name.ends_with(".bias") {
                    write_tensor(&mut blob, name, &[mlp as u32], &vec![0.0; mlp]);
                } else {
                    write_tensor(
                        &mut blob,
                        name,
                        &[mlp as u32, mlp as u32],
                        &vec![0.0; mlp * mlp],
                    );
                }
            }
        }

        let w = CflwWeights::from_bytes(&blob).unwrap();
        crate::nn::PathScorerNet::from_cflw(&w).unwrap()
    }

    #[test]
    fn score_candidates_deterministic_ids_and_tpm_renorm() {
        // Also verify embedded PathScorerNet runs cleanly with score_candidates.
        let embedded = load_embedded_path_scorer_net().unwrap();
        let calib = make_base_calib(2);
        let probe = make_base_candidate(
            0,
            100,
            200,
            Strand::Plus,
            vec![(100, 200)],
            vec![10.0, 10.0],
            vec![0.9, 0.9],
        );
        let probe_out = score_candidates(vec![probe], &embedded, &calib);
        assert_eq!(probe_out.len(), 1);
        assert!(probe_out[0].conf.is_finite());

        let net = make_bias_scorer_net(2.0, 1.0);

        // Two overlapping plus-strand isoforms, one nested intronic plus-strand gene, one minus-strand gene
        let mut c1 = make_base_candidate(
            0,
            100,
            500,
            Strand::Plus,
            vec![(100, 200), (400, 500)],
            vec![30.0, 10.0],
            vec![0.95, 0.90],
        );
        c1.token_features = vec![[1.0; PATH_TOKEN_DIM], [1.0; PATH_TOKEN_DIM]];
        c1.global_features = [1.0; PATH_GLOBAL_DIM];

        let mut c2 = make_base_candidate(
            0,
            100,
            550,
            Strand::Plus,
            vec![(100, 200), (450, 550)],
            vec![70.0, 30.0],
            vec![0.99, 0.99],
        );
        c2.token_features = vec![[1.0; PATH_TOKEN_DIM], [1.0; PATH_TOKEN_DIM]];
        c2.global_features = [1.0; PATH_GLOBAL_DIM];

        // Nested inside intron [200, 400) of c1 without overlapping exons or introns -> separate gene!
        let mut c_nested = make_base_candidate(
            0,
            250,
            350,
            Strand::Plus,
            vec![(250, 350)],
            vec![0.0, 60.0],
            vec![0.01, 0.99],
        );
        c_nested.token_features = vec![[1.0; PATH_TOKEN_DIM]];
        c_nested.global_features = [1.0; PATH_GLOBAL_DIM];

        // Opposite strand overlapping c1 -> separate gene!
        let mut c_minus = make_base_candidate(
            0,
            120,
            480,
            Strand::Minus,
            vec![(120, 480)],
            vec![100.0, 0.0],
            vec![0.99, 0.01],
        );
        c_minus.token_features = vec![[1.0; PATH_TOKEN_DIM]];
        c_minus.global_features = [1.0; PATH_GLOBAL_DIM];

        // Force one candidate below cutoff via huge locus_bg_ratio
        let mut c_fail = make_base_candidate(
            0,
            1000,
            1200,
            Strand::Plus,
            vec![(1000, 1200)],
            vec![5.0, 5.0],
            vec![0.5, 0.5],
        );
        c_fail.token_features = vec![[0.1; PATH_TOKEN_DIM]];
        c_fail.locus_bg_ratio = 1.0e9;

        // Run in forward and reversed input orders -> must yield identical sorted IDs & scores
        let out_a = score_candidates(
            vec![
                c_fail.clone(),
                c_minus.clone(),
                c_nested.clone(),
                c2.clone(),
                c1.clone(),
            ],
            &net,
            &calib,
        );
        let out_b = score_candidates(vec![c1, c2, c_nested, c_minus, c_fail], &net, &calib);
        assert_eq!(out_a, out_b);

        let passed: Vec<&ScoredTranscript> = out_a.iter().filter(|s| s.passed_cutoff).collect();
        let failed: Vec<&ScoredTranscript> = out_a.iter().filter(|s| !s.passed_cutoff).collect();
        assert_eq!(failed.len(), 1);
        assert!(!failed[0].passed_cutoff);

        // Verify c1 and c2 share CONF.G1, c_minus is CONF.G2, c_nested is CONF.G3
        assert_eq!(passed[0].gene_id, "CONF.G1");
        assert_eq!(passed[0].transcript_id, "CONF.G1.1");
        assert_eq!(passed[1].gene_id, "CONF.G1");
        assert_eq!(passed[1].transcript_id, "CONF.G1.2");
        assert_eq!(passed[2].gene_id, "CONF.G2");
        assert_eq!(passed[2].transcript_id, "CONF.G2.1");
        assert_eq!(passed[3].gene_id, "CONF.G3");
        assert_eq!(passed[3].transcript_id, "CONF.G3.1");

        // Verify post-cutoff TPM sums to 1e6 in each sample across passed transcripts
        for s in 0..2 {
            let sum_tpm: f32 = passed.iter().map(|st| st.candidate.tpm_per_sample[s]).sum();
            assert!(
                (sum_tpm - 1_000_000.0).abs() < 1.0,
                "sample {s} TPM sum = {sum_tpm}"
            );
        }
        // Failed transcript keeps separate non-colliding ID
        assert_eq!(failed[0].gene_id, "CONF.G4");
        assert_eq!(failed[0].transcript_id, "CONF.G4.1");
    }

    #[test]
    fn score_nascent_tus_links_divergent_prompts_and_bidirectional_ernas() {
        let mut mature = ScoredTranscript {
            candidate: make_base_candidate(
                0,
                2000,
                5000,
                Strand::Plus,
                vec![(2000, 5000)],
                vec![10.0],
                vec![0.99],
            ),
            raw_logit: 2.0,
            adj_logit: 2.0,
            conf: 0.88,
            passed_cutoff: true,
            gene_id: "CONF.G1".to_string(),
            transcript_id: "CONF.G1.1".to_string(),
        };
        mature.candidate.chrom_id = 0;

        let prompt_tu = NascentTu {
            chrom_id: 0,
            start: 1200,
            end: 1850, // 150 bp upstream of Plus TSS 2000
            strand: Strand::Minus,
            tu_class: TuClass::NascentTu,
            nascent_rate: 3.5,
            pause_index: 5.0,
            ttz_end: Some(1200),
            conf: 0.91,
            paired_gene_id: None,
            per_sample_rate: vec![3.5],
            per_sample_prob: vec![0.95],
            samples_active: 1,
            ..Default::default()
        };
        let distal_tu = NascentTu {
            chrom_id: 0,
            start: 10_000,
            end: 11_000,
            strand: Strand::Plus,
            tu_class: TuClass::NascentTu,
            nascent_rate: 1.5,
            pause_index: 2.0,
            ttz_end: Some(11_000),
            conf: 0.80,
            paired_gene_id: None,
            per_sample_rate: vec![1.5],
            per_sample_prob: vec![0.85],
            samples_active: 1,
            ..Default::default()
        };

        let scored = score_nascent_tus(vec![distal_tu.clone(), prompt_tu.clone()], &[mature]);
        assert_eq!(scored.len(), 2);
        assert_eq!(scored[0].gene_id, "CONF.NG1");
        assert_eq!(scored[0].transcript_id, "CONF.NG1.1");
        assert_eq!(scored[0].tu.paired_gene_id.as_deref(), Some("CONF.G1"));
        assert_eq!(scored[0].tu.tu_class, TuClass::DivergentPrompt);
        assert_eq!(scored[1].tu.paired_gene_id, None);
        assert_eq!(scored[1].tu.tu_class, TuClass::IntergenicTu);

        // N = 0 bidirectional eRNA pairing
        let left_m = NascentTu {
            chrom_id: 0,
            start: 1000,
            end: 1600,
            strand: Strand::Minus,
            tu_class: TuClass::NascentTu,
            nascent_rate: 2.0,
            pause_index: 2.0,
            ttz_end: Some(1000),
            conf: 0.9,
            paired_gene_id: None,
            per_sample_rate: vec![2.0],
            per_sample_prob: vec![0.9],
            samples_active: 1,
            ..Default::default()
        };
        let right_p = NascentTu {
            chrom_id: 0,
            start: 1850,
            end: 2600,
            strand: Strand::Plus,
            tu_class: TuClass::NascentTu,
            nascent_rate: 2.2,
            pause_index: 2.1,
            ttz_end: Some(2600),
            conf: 0.92,
            paired_gene_id: None,
            per_sample_rate: vec![2.2],
            per_sample_prob: vec![0.92],
            samples_active: 1,
            ..Default::default()
        };
        let n0 = score_nascent_tus(vec![left_m, right_p, distal_tu], &[]);
        assert_eq!(n0[0].tu.tu_class, TuClass::BidirectionalErna);
        assert_eq!(n0[1].tu.tu_class, TuClass::BidirectionalErna);
        assert_eq!(n0[2].tu.tu_class, TuClass::UnidirectionalErna);
    }

    #[test]
    fn score_nascent_tus_clears_mature_placeholders_and_filters_same_strand_mature_overlap() {
        let mature = ScoredTranscript {
            candidate: make_base_candidate(
                0,
                2000,
                5000,
                Strand::Plus,
                vec![(2000, 5000)],
                vec![10.0],
                vec![0.99],
            ),
            raw_logit: 2.0,
            adj_logit: 2.0,
            conf: 0.88,
            passed_cutoff: true,
            gene_id: "CONF.G1".to_string(),
            transcript_id: "CONF.G1.1".to_string(),
        };

        // 1. Same-strand TU overlapping >= 50% of its length with active mature -> filtered out
        let same_strand_full = NascentTu {
            chrom_id: 0,
            start: 2000,
            end: 5200,
            strand: Strand::Plus,
            tu_class: TuClass::NascentTu,
            nascent_rate: 4.0,
            pause_index: 5.0,
            ttz_end: Some(5200),
            conf: 0.9,
            paired_gene_id: Some("MATURE_0_2000_+".to_string()),
            per_sample_rate: vec![4.0],
            per_sample_prob: vec![0.95],
            samples_active: 1,
            ..Default::default()
        };

        // 2. Distal TU carrying a stale MATURE_ placeholder -> kept, placeholder cleared
        let stale_placeholder_tu = NascentTu {
            chrom_id: 0,
            start: 10_000,
            end: 11_000,
            strand: Strand::Minus,
            tu_class: TuClass::NascentTu,
            nascent_rate: 2.0,
            pause_index: 2.0,
            ttz_end: Some(10_000),
            conf: 0.85,
            paired_gene_id: Some("MATURE_11_31985_-".to_string()),
            per_sample_rate: vec![2.0],
            per_sample_prob: vec![0.9],
            samples_active: 1,
            ..Default::default()
        };

        // 3. Opposite-strand TU overlapping >= 50% of active mature -> kept as AntisenseTu, placeholder cleared
        let antisense_overlap = NascentTu {
            chrom_id: 0,
            start: 2500,
            end: 4500,
            strand: Strand::Minus,
            tu_class: TuClass::NascentTu,
            nascent_rate: 2.5,
            pause_index: 3.0,
            ttz_end: Some(2500),
            conf: 0.88,
            paired_gene_id: Some("MATURE_0_2500_-".to_string()),
            per_sample_rate: vec![2.5],
            per_sample_prob: vec![0.9],
            samples_active: 1,
            ..Default::default()
        };

        // 4. Divergent PROMPT with stale placeholder -> kept, placeholder replaced by CONF.G1
        let prompt_tu = NascentTu {
            chrom_id: 0,
            start: 1200,
            end: 1850,
            strand: Strand::Minus,
            tu_class: TuClass::NascentTu,
            nascent_rate: 3.0,
            pause_index: 4.0,
            ttz_end: Some(1200),
            conf: 0.9,
            paired_gene_id: Some("MATURE_0_2000_+".to_string()),
            per_sample_rate: vec![3.0],
            per_sample_prob: vec![0.95],
            samples_active: 1,
            ..Default::default()
        };

        let out = score_nascent_tus(
            vec![
                same_strand_full,
                stale_placeholder_tu.clone(),
                antisense_overlap,
                prompt_tu,
            ],
            &[mature],
        );

        assert_eq!(
            out.len(),
            3,
            "same-strand mature-overlapping TU must be filtered out"
        );
        for snt in &out {
            assert!(
                !snt.tu
                    .paired_gene_id
                    .as_deref()
                    .is_some_and(|s| s.starts_with("MATURE_")),
                "MATURE_ placeholder leaked: {:?}",
                snt
            );
        }
        assert_eq!(out[0].tu.start, 1200);
        assert_eq!(out[0].tu.paired_gene_id.as_deref(), Some("CONF.G1"));
        assert_eq!(out[0].tu.tu_class, TuClass::DivergentPrompt);

        assert_eq!(out[1].tu.start, 2500);
        assert_eq!(out[1].tu.paired_gene_id, None);
        assert_eq!(out[1].tu.tu_class, TuClass::AntisenseTu);

        assert_eq!(out[2].tu.start, 10_000);
        assert_eq!(out[2].tu.paired_gene_id, None);
        assert_eq!(out[2].tu.tu_class, TuClass::IntergenicTu);

        // Also when no mature transcripts pass cutoff (empty active_mature), MATURE_ must be cleared
        let out_empty = score_nascent_tus(vec![stale_placeholder_tu], &[]);
        assert_eq!(out_empty.len(), 1);
        assert_eq!(out_empty[0].tu.paired_gene_id, None);
    }

    #[test]
    fn compute_locus_bg_ratio_respects_floor_and_snr_gate() {
        let mut calib = make_base_calib(1);
        calib.rna[0].mu_bg = 1e-4; // sparse ENCODE-like background

        let mut graph = SpliceGraph {
            chrom_id: 0,
            start: 100,
            end: 500,
            strand: Strand::Plus,
            source_node: 1,
            sink_node: 2,
            exons: vec![ExonNode {
                id: 0,
                start: 100,
                end: 500,
                is_tss_candidate: true,
                is_tes_candidate: true,
                p_tss: 0.9,
                p_tes: 0.9,
                cov_per_sample: vec![10.0],
                cov_cv_per_sample: vec![0.1],
                adj_intron_cov_per_sample: vec![0.05],
            }],
            edges: Vec::new(),
            phased_subpaths: Vec::new(),
            guide_transcripts: Vec::new(),
            has_nascent_locus: false,
            locus_bg_per_sample: vec![0.08], // <= 2.0 * max(1e-4, 0.05) = 0.10
            nascent_rate_locus: 0.0,
            pause_index_locus: 0.0,
            ttz_end_locus: None,
            tss_pause_dist_locus: 0.0,
            ..Default::default()
        };

        // Case 1: loc_bg <= 2 * 0.05 -> 1.0 even though mu_bg = 1e-4
        let mut c1 = make_base_candidate(
            0,
            100,
            500,
            Strand::Plus,
            vec![(100, 500)],
            vec![0.1],
            vec![0.6],
        );
        c1.locus_bg_ratio = 0.0;
        populate_path_features(&graph, &mut c1, &calib, None);
        assert!((c1.locus_bg_ratio - 1.0).abs() < 1e-6);

        // Case 2: high loc_bg = 0.50, but strong signal w_s = 2.5 >= 4 * 0.50 -> 1.0
        graph.locus_bg_per_sample[0] = 0.50;
        let mut c2 = make_base_candidate(
            0,
            100,
            500,
            Strand::Plus,
            vec![(100, 500)],
            vec![2.5],
            vec![0.95],
        );
        c2.locus_bg_ratio = 0.0;
        populate_path_features(&graph, &mut c2, &calib, None);
        assert!((c2.locus_bg_ratio - 1.0).abs() < 1e-6);

        // Case 3: high loc_bg = 0.50 and low SNR w_s = 0.5 < 4 * 0.50 -> 0.50 / 0.05 = 10.0
        let mut c3 = make_base_candidate(
            0,
            100,
            500,
            Strand::Plus,
            vec![(100, 500)],
            vec![0.5],
            vec![0.6],
        );
        c3.locus_bg_ratio = 0.0;
        populate_path_features(&graph, &mut c3, &calib, None);
        assert!((c3.locus_bg_ratio - 10.0).abs() < 1e-5);

        // Case 4: Spliced multi-exon stranded transcript (>= 1 Splice edge) with high loc_bg -> 1.0
        let mut spliced_graph = SpliceGraph {
            chrom_id: 0,
            start: 100,
            end: 600,
            strand: Strand::Plus,
            source_node: 2,
            sink_node: 3,
            exons: vec![
                ExonNode {
                    id: 0,
                    start: 100,
                    end: 200,
                    is_tss_candidate: true,
                    is_tes_candidate: false,
                    p_tss: 0.9,
                    p_tes: 0.0,
                    cov_per_sample: vec![205.0],
                    cov_cv_per_sample: vec![0.1],
                    adj_intron_cov_per_sample: vec![1.0],
                },
                ExonNode {
                    id: 1,
                    start: 400,
                    end: 600,
                    is_tss_candidate: false,
                    is_tes_candidate: true,
                    p_tss: 0.0,
                    p_tes: 0.9,
                    cov_per_sample: vec![205.0],
                    cov_cv_per_sample: vec![0.1],
                    adj_intron_cov_per_sample: vec![1.0],
                },
            ],
            edges: vec![GraphEdge {
                id: 0,
                from: 0,
                to: 1,
                kind: EdgeKind::Splice,
                cov_per_sample: vec![150.0],
                eff_len: 1.0,
                overhang_entropy: 1.5,
                junc_canonical_logodds: 2.5,
                junc_active_sample_frac: 1.0,
                junc_support: 150.0,
                junc_phasing_ratio: 0.5,
            }],
            phased_subpaths: Vec::new(),
            guide_transcripts: Vec::new(),
            has_nascent_locus: false,
            locus_bg_per_sample: vec![93.4355], // adjacent/antisense overlap
            nascent_rate_locus: 0.0,
            pause_index_locus: 0.0,
            ttz_end_locus: None,
            tss_pause_dist_locus: 0.0,
            ..Default::default()
        };
        let mut c4 = make_base_candidate(
            0,
            100,
            600,
            Strand::Plus,
            vec![(100, 200), (400, 600)],
            vec![205.0],
            vec![0.99],
        );
        c4.locus_bg_ratio = 0.0;
        populate_path_features(&spliced_graph, &mut c4, &calib, None);
        assert!((c4.locus_bg_ratio - 1.0).abs() < 1e-6);

        // Case 5: Multi-exon with 0 Splice edges (RetainedIntron only) still applies SNR gating
        spliced_graph.edges[0].kind = EdgeKind::RetainedIntron;
        spliced_graph.locus_bg_per_sample[0] = 0.50;
        let mut c5 = make_base_candidate(
            0,
            100,
            600,
            Strand::Plus,
            vec![(100, 200), (400, 600)],
            vec![0.5],
            vec![0.6],
        );
        c5.locus_bg_ratio = 0.0;
        populate_path_features(&spliced_graph, &mut c5, &calib, None);
        assert!((c5.locus_bg_ratio - 10.0).abs() < 1e-5);

        // Case 6: Unstranded transcript even with Splice edge still applies SNR gating
        spliced_graph.edges[0].kind = EdgeKind::Splice;
        spliced_graph.strand = Strand::Unstranded;
        let mut c6 = make_base_candidate(
            0,
            100,
            600,
            Strand::Unstranded,
            vec![(100, 200), (400, 600)],
            vec![0.5],
            vec![0.6],
        );
        c6.locus_bg_ratio = 0.0;
        populate_path_features(&spliced_graph, &mut c6, &calib, None);
        assert!((c6.locus_bg_ratio - 10.0).abs() < 1e-5);
    }

    #[test]
    fn populate_locus_relative_features_m1_and_m3_parity() {
        // M = 1 singleton: matches populate_path_features defaults
        let mut singleton = make_base_candidate(
            0,
            100,
            600,
            Strand::Plus,
            vec![(100, 200), (400, 600)],
            vec![20.0],
            vec![0.99],
        );
        singleton.global_features[0] = 500.0_f32.ln_1p();
        singleton.global_features[4] = 10.0_f32.ln_1p();
        singleton.global_features[6] = 5.0_f32.ln_1p();
        let mut single_vec = vec![singleton];
        populate_locus_relative_features(&mut single_vec);
        let gs = &single_vec[0].global_features;
        assert_eq!(gs[22], 0.0);
        assert!((gs[23] - 1.0).abs() < 1e-6);
        assert_eq!(gs[24], 1.0);
        assert_eq!(gs[25], 0.0);
        assert_eq!(gs[26], 0.0);
        assert_eq!(gs[27], 0.0);
        assert!((gs[28] - 2.0_f32.ln()).abs() < 1e-6);

        // M = 3 connected locus: top (3 exons), subchain (2 exons), superchain (4 exons)
        let mut c_top = make_base_candidate(
            0,
            100,
            600,
            Strand::Plus,
            vec![(100, 200), (300, 400), (500, 600)],
            vec![20.0],
            vec![0.99],
        );
        c_top.global_features[0] = 1000.0_f32.ln_1p();
        c_top.global_features[4] = 20.0_f32.ln_1p();
        c_top.global_features[6] = 10.0_f32.ln_1p();

        let mut c_sub = make_base_candidate(
            0,
            100,
            400,
            Strand::Plus,
            vec![(100, 200), (300, 400)],
            vec![5.0],
            vec![0.8],
        );
        c_sub.global_features[0] = 200.0_f32.ln_1p();
        c_sub.global_features[4] = 5.0_f32.ln_1p();
        c_sub.global_features[6] = 4.0_f32.ln_1p();

        let mut c_sup = make_base_candidate(
            0,
            50,
            800,
            Strand::Plus,
            vec![(50, 200), (300, 400), (500, 600), (700, 800)],
            vec![2.0],
            vec![0.6],
        );
        c_sup.global_features[0] = 100.0_f32.ln_1p();
        c_sup.global_features[4] = 2.0_f32.ln_1p();
        c_sup.global_features[6] = 2.0_f32.ln_1p();

        // Separate single-exon candidate overlapping a 2-exon locus on chr2
        let mut c_se = make_base_candidate(
            1,
            120,
            180,
            Strand::Minus,
            vec![(120, 180)],
            vec![1.0],
            vec![0.5],
        );
        c_se.global_features[0] = 10.0_f32.ln_1p();
        c_se.global_features[4] = 1.0_f32.ln_1p();

        let mut c_host = make_base_candidate(
            1,
            100,
            500,
            Strand::Minus,
            vec![(100, 200), (400, 500)],
            vec![10.0],
            vec![0.99],
        );
        c_host.global_features[0] = 300.0_f32.ln_1p();
        c_host.global_features[4] = 10.0_f32.ln_1p();

        let mut batch = vec![c_sup, c_sub, c_top, c_se, c_host];
        populate_locus_relative_features(&mut batch);

        // batch[2] = c_top (rank 0)
        assert!((batch[2].global_features[22] - 0.0).abs() < 1e-6);
        assert!((batch[2].global_features[23] - 1.0).abs() < 1e-6);
        assert!((batch[2].global_features[24] - 1.0).abs() < 1e-6);
        assert_eq!(batch[2].global_features[25], 0.0);
        assert_eq!(batch[2].global_features[26], 0.0);
        assert_eq!(batch[2].global_features[27], 0.0);
        assert!((batch[2].global_features[28] - 4.0_f32.ln()).abs() < 1e-6);

        // batch[1] = c_sub (rank 1 -> 0.5, jaccard = 1/2 = 0.5, is_sub = 1.0)
        let exp_g22_sub = 200.0_f32.ln_1p() - 1000.0_f32.ln_1p();
        assert!((batch[1].global_features[22] - exp_g22_sub).abs() < 1e-5);
        assert!((batch[1].global_features[23] - 0.25).abs() < 1e-5);
        assert!((batch[1].global_features[24] - 0.5).abs() < 1e-6);
        assert_eq!(batch[1].global_features[25], 1.0);
        assert_eq!(batch[1].global_features[26], 0.0);
        assert!((batch[1].global_features[27] - 0.5).abs() < 1e-6);
        assert!((batch[1].global_features[28] - 4.0_f32.ln()).abs() < 1e-6);

        // batch[0] = c_sup (rank 2 -> 1.0, jaccard = 2/3, is_sup = 1.0)
        let exp_g22_sup = 100.0_f32.ln_1p() - 1000.0_f32.ln_1p();
        assert!((batch[0].global_features[22] - exp_g22_sup).abs() < 1e-5);
        assert!((batch[0].global_features[23] - 0.1).abs() < 1e-5);
        assert!((batch[0].global_features[24] - (2.0 / 3.0)).abs() < 1e-5);
        assert_eq!(batch[0].global_features[25], 0.0);
        assert_eq!(batch[0].global_features[26], 1.0);
        assert!((batch[0].global_features[27] - 1.0).abs() < 1e-6);
        assert!((batch[0].global_features[28] - 4.0_f32.ln()).abs() < 1e-6);

        // batch[3] = c_se (single-exon overlapping c_host -> jaccard=0.0, is_sub=1.0)
        assert_eq!(batch[3].global_features[24], 0.0);
        assert_eq!(batch[3].global_features[25], 1.0);
        assert_eq!(batch[3].global_features[26], 0.0);
        assert!((batch[3].global_features[28] - 3.0_f32.ln()).abs() < 1e-6);
    }

    #[test]
    fn bayes_expected_f1_threshold_cases() {
        assert!((bayes_expected_f1_threshold(&[]) - 0.50).abs() < 1e-6);
        assert!((bayes_expected_f1_threshold(&[0.3, 0.2, 0.1]) - 0.50).abs() < 1e-6); // sum_p = 0.6 < 1.0

        // Small pool: sum_p = 1.92, alpha ~ 0.99989, best k=2 => tau ~ 0.47191
        let tau_hi = bayes_expected_f1_threshold(&[0.95, 0.90, 0.05, 0.02]);
        let alpha_hi = 0.5_f64 + 0.5_f64 / (1.0_f64 + (1.92_f64 / 128.0_f64).powi(2));
        let expected_hi = (2.0 * 1.85_f64 / (2.0 + 1.92_f64 / alpha_hi)) as f32 * 0.5;
        assert!((tau_hi - expected_hi).abs() < 1e-5);
        assert!(tau_hi < 0.50 && tau_hi > 0.45);

        // Uniform moderate small pool: [0.35; 6] => sum_p = 2.1, alpha ~ 0.99987 => tau ~ 0.2592
        let tau_mid = bayes_expected_f1_threshold(&[0.35; 6]);
        let alpha_mid = 0.5_f64 + 0.5_f64 / (1.0_f64 + (2.1_f64 / 128.0_f64).powi(2));
        let expected_mid = (2.0 * 2.1_f64 / (6.0 + 2.1_f64 / alpha_mid)) as f32 * 0.5;
        assert!((tau_mid - expected_mid).abs() < 1e-5);

        // Large chromosome-scale pool (sum_p >> 128 => alpha -> 0.50, adj_sum_p -> 2 * sum_p):
        // 1000 at 0.80, 2000 at 0.30, 15000 at 0.04 => sum_p = 2000.0, alpha = 0.50204
        let mut large_pool = Vec::with_capacity(18_000);
        large_pool.extend(std::iter::repeat_n(0.80_f32, 1000));
        large_pool.extend(std::iter::repeat_n(0.30_f32, 2000));
        large_pool.extend(std::iter::repeat_n(0.04_f32, 15_000));
        let sum_large: f64 = 1000.0 * 0.80 + 2000.0 * 0.30 + 15_000.0 * 0.04;
        let alpha_large = 0.5_f64 + 0.5_f64 / (1.0_f64 + (sum_large / 128.0_f64).powi(2));
        assert!((alpha_large - 0.50204).abs() < 1e-4);
        let tau_large = bayes_expected_f1_threshold(&large_pool);
        assert!(
            (0.18..=0.23).contains(&tau_large),
            "expected large-pool tau_star in [0.18, 0.23], got {tau_large}"
        );

        // Lower clamp 0.15: [0.12; 10] => sum_p = 1.2, max ef1 <= 0.2143 => half = 0.107 => clamped 0.15
        let tau_lo = bayes_expected_f1_threshold(&[0.12; 10]);
        assert!((tau_lo - 0.15).abs() < 1e-6);
    }

    #[test]
    fn score_candidates_high_snr_caps_bg_penalty_and_ignores_trace_or_unstranded_noise() {
        use crate::types::StrandMode;
        let mut calib = make_base_calib(2);
        calib.rna[0].strand_mode = StrandMode::Rf;
        calib.rna[0].mu_bg = 0.05;
        calib.rna[1].strand_mode = StrandMode::Unstranded;
        calib.rna[1].mu_bg = 0.05;
        let net = make_bias_scorer_net(4.0, 1.0);

        // 1. Stranded active high-cov (w=25 >= 20, SNR=25/0.05=500 >= 20, p=0.95 >= 0.5)
        //    -> bg_penalty capped at 2.5 -> adj_logit = 1.5 -> passes
        let mut c_high_snr = make_base_candidate(
            0,
            100,
            300,
            Strand::Plus,
            vec![(100, 300)],
            vec![25.0, 0.0],
            vec![0.95, 0.0],
        );
        c_high_snr.locus_bg_ratio = 1.0e6;

        // 2. Unstranded bleed-through (w=200 in Unstranded lib, only w=2 in stranded lib)
        //    must NOT trigger cap -> uncapped -> fails
        let mut c_unstranded_bleed = make_base_candidate(
            0,
            1000,
            1300,
            Strand::Plus,
            vec![(1000, 1300)],
            vec![2.0, 200.0],
            vec![0.90, 0.95],
        );
        c_unstranded_bleed.locus_bg_ratio = 1.0e6;

        // 3. Stranded sample below 20x abs cov (w=10 < 20) OR inactive (p=0.2 < 0.5) -> uncapped -> fails
        let mut c_low_cov = make_base_candidate(
            0,
            2000,
            2300,
            Strand::Plus,
            vec![(2000, 2300)],
            vec![10.0, 0.0],
            vec![0.95, 0.0],
        );
        c_low_cov.locus_bg_ratio = 1.0e6;

        let mut c_inactive = make_base_candidate(
            0,
            2500,
            2800,
            Strand::Plus,
            vec![(2500, 2800)],
            vec![50.0, 0.0],
            vec![0.20, 0.0],
        );
        c_inactive.locus_bg_ratio = 1.0e6;

        let out = score_candidates(
            vec![c_high_snr, c_unstranded_bleed, c_low_cov, c_inactive],
            &net,
            &calib,
        );
        assert_eq!(out.len(), 4);
        let st_hi = out.iter().find(|s| s.candidate.start == 100).unwrap();
        let st_unstr = out.iter().find(|s| s.candidate.start == 1000).unwrap();
        let st_low = out.iter().find(|s| s.candidate.start == 2000).unwrap();
        let st_inact = out.iter().find(|s| s.candidate.start == 2500).unwrap();
        assert!((st_hi.adj_logit - 1.5).abs() < 1e-4);
        assert!(st_hi.passed_cutoff);
        assert!(st_unstr.adj_logit < -9.0);
        assert!(!st_unstr.passed_cutoff);
        assert!(st_low.adj_logit < -9.0);
        assert!(!st_low.passed_cutoff);
        assert!(st_inact.adj_logit < -9.0);
        assert!(!st_inact.passed_cutoff);

        // 4. Empty weights_per_sample fallback requires cov_mean >= 20 and SNR >= 20
        let mut calib_uniform = make_base_calib(2); // mean_mu_bg = 0.5
        calib_uniform.rna[0].strand_mode = StrandMode::Rf;
        calib_uniform.rna[1].strand_mode = StrandMode::Rf;
        let mut c_empty_hi = make_base_candidate(
            0,
            3000,
            3300,
            Strand::Plus,
            vec![(3000, 3300)],
            Vec::new(),
            Vec::new(),
        );
        c_empty_hi.cov_mean = 25.0; // 25 / 0.5 = 50 >= 20
        c_empty_hi.locus_bg_ratio = 1.0e6;

        let mut c_empty_lo = make_base_candidate(
            0,
            4000,
            4300,
            Strand::Plus,
            vec![(4000, 4300)],
            Vec::new(),
            Vec::new(),
        );
        c_empty_lo.cov_mean = 6.0; // < 20
        c_empty_lo.locus_bg_ratio = 1.0e6;

        let out_empty_w = score_candidates(vec![c_empty_hi, c_empty_lo], &net, &calib_uniform);
        let st_ehi = out_empty_w
            .iter()
            .find(|s| s.candidate.start == 3000)
            .unwrap();
        let st_elo = out_empty_w
            .iter()
            .find(|s| s.candidate.start == 4000)
            .unwrap();
        assert!((st_ehi.adj_logit - 1.5).abs() < 1e-4);
        assert!(st_ehi.passed_cutoff);
        assert!(st_elo.adj_logit < -9.0);
        assert!(!st_elo.passed_cutoff);

        // 5. Empty calib.rna fallback uses 0.5 denominator with abs cov >= 20
        let calib_empty = CohortCalibration::default();
        let mut c_no_calib_hi = make_base_candidate(
            0,
            5000,
            5300,
            Strand::Plus,
            vec![(5000, 5300)],
            vec![25.0],
            vec![0.95],
        );
        c_no_calib_hi.locus_bg_ratio = 1.0e6;
        let mut c_no_calib_lo = make_base_candidate(
            0,
            6000,
            6300,
            Strand::Plus,
            vec![(6000, 6300)],
            vec![6.0],
            vec![0.95],
        );
        c_no_calib_lo.locus_bg_ratio = 1.0e6;
        let out_no_calib = score_candidates(vec![c_no_calib_hi, c_no_calib_lo], &net, &calib_empty);
        assert!((out_no_calib[0].adj_logit - 1.5).abs() < 1e-4);
        assert!(out_no_calib[0].passed_cutoff);
        assert!(out_no_calib[1].adj_logit < -9.0);
        assert!(!out_no_calib[1].passed_cutoff);
    }

    #[test]
    fn score_candidates_stratified_lipton_thresholds_and_2ex_mdl_guard() {
        let calib = make_base_calib(1);
        let bias = 4.0_f32;
        let net = make_bias_scorer_net(bias, 1.0);
        let make_cand_with_target_p =
            |idx: u32, n_exons: usize, target_p: f32, delta_mdl: f32| -> CandidateTranscript {
                let base = idx * 10_000;
                let exons: Vec<(u32, u32)> = (0..n_exons)
                    .map(|e| (base + (e as u32) * 300, base + (e as u32) * 300 + 100))
                    .collect();
                let mut c = make_base_candidate(
                    0,
                    exons[0].0,
                    exons.last().unwrap().1,
                    Strand::Plus,
                    exons,
                    vec![2.0], // < 20.0 => uncapped bg_ratio, cov_mean = 2.0 >= 1.0
                    vec![0.9],
                );
                c.delta_mdl_on_removal = delta_mdl;
                let target_logit = (target_p / (1.0_f32 - target_p)).ln();
                c.locus_bg_ratio = (bias - target_logit).exp();
                c
            };

        // Part A: >= 50 high-scoring 3+ex candidates pull tau_global near ~0.49;
        // a >= 50-candidate 2ex stratum computes tau_2ex floored at 0.19 so a p=0.28 2ex candidate
        // passes while a p=0.28 3+ex candidate and a p=0.28 1ex candidate (anchored at tau_global) fail.
        let mut batch_a = Vec::new();
        for i in 0..60_u32 {
            batch_a.push(make_cand_with_target_p(i, 3, 0.95, -20.0));
        }
        batch_a.push(make_cand_with_target_p(60, 3, 0.28, -3.0)); // 3+ex probe: FAIL
        batch_a.push(make_cand_with_target_p(61, 1, 0.28, -3.0)); // 1ex probe: FAIL (anchored at tau_global)
        for i in 0..5_u32 {
            batch_a.push(make_cand_with_target_p(100 + i, 2, 0.35, -3.0));
        }
        for i in 0..50_u32 {
            batch_a.push(make_cand_with_target_p(110 + i, 2, 0.08, -3.0));
        }
        batch_a.push(make_cand_with_target_p(160, 2, 0.28, -3.0)); // 2ex probe: PASS via tau_2ex

        let out_a = score_candidates(batch_a, &net, &calib);
        let probe_3ex = out_a
            .iter()
            .find(|s| s.candidate.start == 60 * 10_000)
            .unwrap();
        let probe_1ex = out_a
            .iter()
            .find(|s| s.candidate.start == 61 * 10_000)
            .unwrap();
        let probe_2ex = out_a
            .iter()
            .find(|s| s.candidate.start == 160 * 10_000)
            .unwrap();
        assert!(!probe_3ex.passed_cutoff, "3+ex probe p=0.28 should fail");
        assert!(
            !probe_1ex.passed_cutoff,
            "1ex probe p=0.28 should fail (anchored at tau_global)"
        );
        assert!(
            probe_2ex.passed_cutoff,
            "2ex probe p=0.28 should pass via tau_2ex"
        );

        // Part B: < 50 2ex candidates (tau_2ex == tau_global ~ 0.49), testing delta_mdl < -25.0 guard
        let mut batch_b = Vec::new();
        for i in 0..60_u32 {
            batch_b.push(make_cand_with_target_p(i, 3, 0.95, -20.0));
        }
        batch_b.push(make_cand_with_target_p(200, 2, 0.20, -30.0)); // strong MDL -> floor 0.18 -> PASS
        batch_b.push(make_cand_with_target_p(201, 2, 0.20, -12.0)); // moderate MDL >= -25 -> FAIL
        batch_b.push(make_cand_with_target_p(202, 2, 0.16, -30.0)); // below 0.18 floor -> FAIL

        let out_b = score_candidates(batch_b, &net, &calib);
        let guard_pass = out_b
            .iter()
            .find(|s| s.candidate.start == 200 * 10_000)
            .unwrap();
        let guard_weak_mdl = out_b
            .iter()
            .find(|s| s.candidate.start == 201 * 10_000)
            .unwrap();
        let guard_low_p = out_b
            .iter()
            .find(|s| s.candidate.start == 202 * 10_000)
            .unwrap();
        assert!(
            guard_pass.passed_cutoff,
            "2ex with delta_mdl < -25 and p=0.20 should pass"
        );
        assert!(
            !guard_weak_mdl.passed_cutoff,
            "2ex with delta_mdl >= -25 and p=0.20 should fail"
        );
        assert!(
            !guard_low_p.passed_cutoff,
            "2ex with p=0.16 < 0.18 floor should fail"
        );

        // Part C: 1ex anchored at tau_global must NOT spike to 0.50 when 1ex sum_p < 1.0
        let mut batch_c = Vec::new();
        for i in 0..60_u32 {
            batch_c.push(make_cand_with_target_p(i, 3, 0.35, -12.0)); // pulls tau_global ~ 0.23
        }
        for i in 0..59_u32 {
            batch_c.push(make_cand_with_target_p(300 + i, 1, 0.005, -2.0));
        }
        batch_c.push(make_cand_with_target_p(360, 1, 0.40, -2.0));

        let out_c = score_candidates(batch_c, &net, &calib);
        let se_probe = out_c
            .iter()
            .find(|s| s.candidate.start == 360 * 10_000)
            .unwrap();
        assert!(
            se_probe.passed_cutoff,
            "1ex probe p=0.40 must pass when anchored at tau_global (~0.23)"
        );
    }

    #[test]
    fn score_nascent_tus_exonic_overlap_and_divergent_200bp_tolerance() {
        let mature = ScoredTranscript {
            candidate: make_base_candidate(
                0,
                1000,
                5200,
                Strand::Plus,
                vec![(1000, 1200), (5000, 5200)],
                vec![10.0],
                vec![0.99],
            ),
            raw_logit: 2.0,
            adj_logit: 2.0,
            conf: 0.88,
            passed_cutoff: true,
            gene_id: "CONF.G1".to_string(),
            transcript_id: "CONF.G1.1".to_string(),
        };

        let mk_tu = |start: u32, end: u32, strand: Strand| NascentTu {
            chrom_id: 0,
            start,
            end,
            strand,
            tu_class: TuClass::NascentTu,
            nascent_rate: 3.0,
            pause_index: 4.0,
            ttz_end: Some(end),
            conf: 0.90,
            paired_gene_id: None,
            per_sample_rate: vec![3.0],
            per_sample_prob: vec![0.95],
            samples_active: 1,
            ..Default::default()
        };

        // 1. Intronic TU completely inside intron [1200, 5000): exonic_ov == 0 -> preserved
        let intronic_tu = mk_tu(2000, 3000, Strand::Plus);
        // 2. Exonic TU overlapping >= 50% (200 / 300 = 0.667) of exon (1000, 1200) -> suppressed
        let exonic_ge50_tu = mk_tu(900, 1200, Strand::Plus);
        // 3. Exonic TU overlapping < 50% (100 / 400 = 0.25) -> preserved
        let exonic_lt50_tu = mk_tu(700, 1100, Strand::Plus);
        // 4. Divergent minus TU overlapping Plus TSS 1000 by 180 bp (<= 200 bp) -> DivergentPrompt
        let div_180 = mk_tu(400, 1180, Strand::Minus);
        // 5. Divergent minus TU overlapping Plus TSS 1000 by 220 bp (> 200 bp) -> AntisenseTu
        let div_220 = mk_tu(500, 1220, Strand::Minus);

        let scored = score_nascent_tus(
            vec![
                intronic_tu,
                exonic_ge50_tu,
                exonic_lt50_tu,
                div_180,
                div_220,
            ],
            &[mature],
        );

        // exonic_ge50_tu [900, 1200) suppressed; remaining 4 preserved
        assert_eq!(scored.len(), 4);
        assert!(scored
            .iter()
            .any(|s| s.tu.start == 2000 && s.tu.end == 3000));
        assert!(!scored.iter().any(|s| s.tu.start == 900 && s.tu.end == 1200));
        assert!(scored.iter().any(|s| s.tu.start == 700 && s.tu.end == 1100));

        let st_180 = scored
            .iter()
            .find(|s| s.tu.start == 400 && s.tu.end == 1180)
            .unwrap();
        assert_eq!(st_180.tu.tu_class, TuClass::DivergentPrompt);
        assert_eq!(st_180.tu.paired_gene_id.as_deref(), Some("CONF.G1"));

        let st_220 = scored
            .iter()
            .find(|s| s.tu.start == 500 && s.tu.end == 1220)
            .unwrap();
        assert_eq!(st_220.tu.tu_class, TuClass::AntisenseTu);
        assert_eq!(st_220.tu.paired_gene_id, None);
    }

    #[test]
    fn g25_distinct_endpoint_single_exon_not_marked_subchain() {
        let host_exons = vec![(1000, 1200), (2000, 2300)];
        let mut host = make_base_candidate(
            0,
            1000,
            2300,
            Strand::Plus,
            host_exons,
            vec![100.0],
            vec![0.99],
        );
        host.global_features[0] = 10.0_f32.ln_1p();
        host.global_features[4] = 100.0_f32.ln_1p();

        // (a) Non-overlapping intronic SE -> g[25] = 0.0
        let mut intronic_se = make_base_candidate(
            0,
            1400,
            1800,
            Strand::Plus,
            vec![(1400, 1800)],
            vec![10.0],
            vec![0.9],
        );
        intronic_se.global_features[0] = 2.0_f32.ln_1p();
        intronic_se.global_features[4] = 10.0_f32.ln_1p();
        intronic_se.global_features[9] = 0.10;
        intronic_se.global_features[10] = 0.10;

        // (b) Overlapping SE with distinct endpoints (>=50 bp outside host exon) and strong bounds (>=0.40) -> g[25] = 0.0
        let mut distinct_se = make_base_candidate(
            0,
            900,
            1300,
            Strand::Plus,
            vec![(900, 1300)],
            vec![10.0],
            vec![0.9],
        );
        distinct_se.global_features[0] = 2.0_f32.ln_1p();
        distinct_se.global_features[4] = 10.0_f32.ln_1p();
        distinct_se.global_features[9] = 0.65;
        distinct_se.global_features[10] = 0.70;

        // (c) Overlapping SE with distinct endpoints BUT weak bounds (<0.40) -> g[25] = 1.0
        let mut weak_bounds_se = make_base_candidate(
            0,
            900,
            1300,
            Strand::Plus,
            vec![(900, 1300)],
            vec![10.0],
            vec![0.9],
        );
        weak_bounds_se.global_features[0] = 2.0_f32.ln_1p();
        weak_bounds_se.global_features[4] = 10.0_f32.ln_1p();
        weak_bounds_se.global_features[9] = 0.20;
        weak_bounds_se.global_features[10] = 0.70;

        // (d) Truncated fragment contained inside host exon (even with strong bounds) -> g[25] = 1.0
        let mut contained_frag = make_base_candidate(
            0,
            1050,
            1180,
            Strand::Plus,
            vec![(1050, 1180)],
            vec![10.0],
            vec![0.9],
        );
        contained_frag.global_features[0] = 2.0_f32.ln_1p();
        contained_frag.global_features[4] = 10.0_f32.ln_1p();
        contained_frag.global_features[9] = 0.85;
        contained_frag.global_features[10] = 0.85;

        let mut cands = vec![
            host,
            intronic_se,
            distinct_se,
            weak_bounds_se,
            contained_frag,
        ];
        populate_locus_relative_features(&mut cands);

        assert_eq!(
            cands[1].global_features[25], 0.0,
            "non-overlapping intronic SE must have g[25] == 0.0"
        );
        assert_eq!(
            cands[2].global_features[25], 0.0,
            "distinct-endpoint SE with p_tss>=0.40 && p_tes>=0.40 must NOT be marked subchain"
        );
        assert_eq!(
            cands[3].global_features[25], 1.0,
            "distinct-endpoint SE without p_tss>=0.40 && p_tes>=0.40 must remain subchain"
        );
        assert_eq!(
            cands[4].global_features[25], 1.0,
            "fragment contained inside host exon must remain g[25] == 1.0"
        );
    }

    fn make_dual_head_bias_scorer_net(
        head_bias: f32,
        temp: f32,
        se_bias: f32,
        se_temp: f32,
    ) -> crate::nn::PathScorerNet {
        use crate::nn::{
            CflwWeights, PATH_GLOBAL_DIM_LOCUS, SCORER_D_FF, SCORER_D_MODEL, SCORER_MLP_DIM,
        };
        use half::f16;
        let d = SCORER_D_MODEL;
        let ff = SCORER_D_FF;
        let mlp = SCORER_MLP_DIM;
        let fusion = d + PATH_GLOBAL_DIM_LOCUS;

        let mut tensors: Vec<(&str, Vec<u32>, Vec<f32>)> = vec![
            (
                "tok_proj.weight",
                vec![d as u32, PATH_TOKEN_DIM as u32],
                vec![0.0; d * PATH_TOKEN_DIM],
            ),
            ("tok_proj.bias", vec![d as u32], vec![0.0; d]),
            ("tok_ln.weight", vec![d as u32], vec![1.0; d]),
            ("tok_ln.bias", vec![d as u32], vec![0.0; d]),
            ("pool.attn.weight", vec![1, d as u32], vec![0.0; d]),
            ("pool.attn.bias", vec![1], vec![0.0]),
            (
                "mlp_in.weight",
                vec![mlp as u32, fusion as u32],
                vec![0.0; mlp * fusion],
            ),
            ("mlp_in.bias", vec![mlp as u32], vec![0.0; mlp]),
            ("mlp_in_ln.weight", vec![mlp as u32], vec![1.0; mlp]),
            ("mlp_in_ln.bias", vec![mlp as u32], vec![0.0; mlp]),
            ("head.weight", vec![1, mlp as u32], vec![0.0; mlp]),
            ("head.bias", vec![1], vec![head_bias]),
            ("temperature", vec![1], vec![temp]),
            ("se_head.ln.weight", vec![mlp as u32], vec![1.0; mlp]),
            ("se_head.ln.bias", vec![mlp as u32], vec![0.0; mlp]),
            (
                "se_head.fc1.weight",
                vec![64, mlp as u32],
                vec![0.0; 64 * mlp],
            ),
            ("se_head.fc1.bias", vec![64], vec![0.0; 64]),
            ("se_head.out.weight", vec![1, 64], vec![0.0; 64]),
            ("se_head.out.bias", vec![1], vec![se_bias]),
            ("se_temperature", vec![1], vec![se_temp]),
        ];

        let mut owned_names: Vec<String> = Vec::new();
        for i in 0..2 {
            owned_names.extend([
                format!("enc.{i}.ln1.weight"),
                format!("enc.{i}.ln1.bias"),
                format!("enc.{i}.qkv.weight"),
                format!("enc.{i}.qkv.bias"),
                format!("enc.{i}.out_proj.weight"),
                format!("enc.{i}.out_proj.bias"),
                format!("enc.{i}.ln2.weight"),
                format!("enc.{i}.ln2.bias"),
                format!("enc.{i}.ff1.weight"),
                format!("enc.{i}.ff1.bias"),
                format!("enc.{i}.ff2.weight"),
                format!("enc.{i}.ff2.bias"),
                format!("res.{i}.ln1.weight"),
                format!("res.{i}.ln1.bias"),
                format!("res.{i}.fc1.weight"),
                format!("res.{i}.fc1.bias"),
                format!("res.{i}.ln2.weight"),
                format!("res.{i}.ln2.bias"),
                format!("res.{i}.fc2.weight"),
                format!("res.{i}.fc2.bias"),
            ]);
        }

        let mut blob = Vec::new();
        let total = tensors.len() + owned_names.len();
        blob.extend_from_slice(b"CFLW");
        blob.extend_from_slice(&1_u16.to_le_bytes());
        blob.extend_from_slice(&(total as u32).to_le_bytes());

        let write_tensor = |buf: &mut Vec<u8>, name: &str, shape: &[u32], vals: &[f32]| {
            let nb = name.as_bytes();
            buf.extend_from_slice(&(nb.len() as u16).to_le_bytes());
            buf.extend_from_slice(nb);
            buf.push(shape.len() as u8);
            for &dim in shape {
                buf.extend_from_slice(&dim.to_le_bytes());
            }
            buf.push(1); // f16
            for &v in vals {
                buf.extend_from_slice(&f16::from_f32(v).to_le_bytes());
            }
        };

        for (name, shape, vals) in tensors.drain(..) {
            write_tensor(&mut blob, name, &shape, &vals);
        }

        for name in &owned_names {
            if name.starts_with("enc.") {
                if name.ends_with("ln1.weight") || name.ends_with("ln2.weight") {
                    write_tensor(&mut blob, name, &[d as u32], &vec![1.0; d]);
                } else if name.ends_with("ln1.bias")
                    || name.ends_with("ln2.bias")
                    || name.ends_with("out_proj.bias")
                    || name.ends_with("ff2.bias")
                {
                    write_tensor(&mut blob, name, &[d as u32], &vec![0.0; d]);
                } else if name.ends_with("qkv.weight") {
                    write_tensor(
                        &mut blob,
                        name,
                        &[(3 * d) as u32, d as u32],
                        &vec![0.0; 3 * d * d],
                    );
                } else if name.ends_with("qkv.bias") {
                    write_tensor(&mut blob, name, &[(3 * d) as u32], &vec![0.0; 3 * d]);
                } else if name.ends_with("out_proj.weight") {
                    write_tensor(&mut blob, name, &[d as u32, d as u32], &vec![0.0; d * d]);
                } else if name.ends_with("ff1.weight") {
                    write_tensor(&mut blob, name, &[ff as u32, d as u32], &vec![0.0; ff * d]);
                } else if name.ends_with("ff1.bias") {
                    write_tensor(&mut blob, name, &[ff as u32], &vec![0.0; ff]);
                } else if name.ends_with("ff2.weight") {
                    write_tensor(&mut blob, name, &[d as u32, ff as u32], &vec![0.0; d * ff]);
                }
            } else if name.starts_with("res.") {
                if name.ends_with("ln1.weight") || name.ends_with("ln2.weight") {
                    write_tensor(&mut blob, name, &[mlp as u32], &vec![1.0; mlp]);
                } else if name.ends_with(".bias") {
                    write_tensor(&mut blob, name, &[mlp as u32], &vec![0.0; mlp]);
                } else {
                    write_tensor(
                        &mut blob,
                        name,
                        &[mlp as u32, mlp as u32],
                        &vec![0.0; mlp * mlp],
                    );
                }
            }
        }

        let w = CflwWeights::from_bytes(&blob).unwrap();
        crate::nn::PathScorerNet::from_cflw(&w).unwrap()
    }

    #[test]
    fn g7_two_exon_phased_junc_frac_is_neutral_0_5() {
        let calib = make_base_calib(1);
        let mk_graph = |exons: &[(u32, u32)], phased: &[f32]| -> SpliceGraph {
            let exon_nodes: Vec<ExonNode> = exons
                .iter()
                .enumerate()
                .map(|(i, &(s, e))| ExonNode {
                    id: i,
                    start: s,
                    end: e,
                    is_tss_candidate: i == 0,
                    is_tes_candidate: i + 1 == exons.len(),
                    p_tss: 0.8,
                    p_tes: 0.8,
                    cov_per_sample: vec![20.0],
                    cov_cv_per_sample: vec![0.1],
                    adj_intron_cov_per_sample: vec![0.5],
                })
                .collect();
            let edges: Vec<GraphEdge> = phased
                .iter()
                .enumerate()
                .map(|(i, &ph)| GraphEdge {
                    id: i,
                    from: i,
                    to: i + 1,
                    kind: EdgeKind::Splice,
                    cov_per_sample: vec![10.0],
                    eff_len: 1.0,
                    overhang_entropy: 1.2,
                    junc_canonical_logodds: 2.5,
                    junc_active_sample_frac: 1.0,
                    junc_support: 10.0,
                    junc_phasing_ratio: ph,
                })
                .collect();
            SpliceGraph {
                chrom_id: 0,
                start: exons[0].0,
                end: exons.last().unwrap().1,
                strand: Strand::Plus,
                source_node: exons.len(),
                sink_node: exons.len() + 1,
                exons: exon_nodes,
                edges,
                phased_subpaths: Vec::new(),
                guide_transcripts: Vec::new(),
                has_nascent_locus: false,
                locus_bg_per_sample: vec![0.5],
                nascent_rate_locus: 0.0,
                pause_index_locus: 0.0,
                ttz_end_locus: None,
                tss_pause_dist_locus: 0.0,
                ..Default::default()
            }
        };

        // k == 1 -> g[7] == 1.0
        let g1 = mk_graph(&[(100, 300)], &[]);
        let mut c1 = make_base_candidate(
            0,
            100,
            300,
            Strand::Plus,
            vec![(100, 300)],
            vec![20.0],
            vec![0.9],
        );
        populate_path_features(&g1, &mut c1, &calib, None);
        assert!((c1.global_features[7] - 1.0).abs() < 1e-6);

        // k == 2 -> g[7] == 0.5 (regardless of edge phasing)
        let g2 = mk_graph(&[(100, 200), (400, 500)], &[0.0]);
        let mut c2 = make_base_candidate(
            0,
            100,
            500,
            Strand::Plus,
            vec![(100, 200), (400, 500)],
            vec![20.0],
            vec![0.9],
        );
        populate_path_features(&g2, &mut c2, &calib, None);
        assert!((c2.global_features[7] - 0.5).abs() < 1e-6);

        // k == 3 -> phased_frac (1/2 = 0.5, 2/2 = 1.0, 0/2 = 0.0)
        let g3 = mk_graph(&[(100, 200), (300, 400), (500, 600)], &[0.5, 0.0]);
        let mut c3 = make_base_candidate(
            0,
            100,
            600,
            Strand::Plus,
            vec![(100, 200), (300, 400), (500, 600)],
            vec![20.0],
            vec![0.9],
        );
        populate_path_features(&g3, &mut c3, &calib, None);
        assert!((c3.global_features[7] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn score_candidates_decoupled_tau_1ex_with_se_head_and_legacy_fallback() {
        let calib = make_base_calib(1);
        let bias = 4.0_f32;
        let net_dual = make_dual_head_bias_scorer_net(bias, 1.0, bias, 1.0);
        let net_single = make_bias_scorer_net(bias, 1.0);
        assert!(net_dual.has_se_head());
        assert!(!net_single.has_se_head());

        let make_cand_with_target_p =
            |idx: u32, n_exons: usize, target_p: f32| -> CandidateTranscript {
                let base = idx * 10_000;
                let exons: Vec<(u32, u32)> = (0..n_exons)
                    .map(|e| (base + (e as u32) * 300, base + (e as u32) * 300 + 100))
                    .collect();
                let mut c = make_base_candidate(
                    0,
                    exons[0].0,
                    exons.last().unwrap().1,
                    Strand::Plus,
                    exons,
                    vec![2.0], // < 20.0 => uncapped bg_ratio
                    vec![0.9],
                );
                let target_logit = (target_p / (1.0_f32 - target_p)).ln();
                c.locus_bg_ratio = (bias - target_logit).exp();
                c
            };

        let mut batch = Vec::new();
        // 60 moderate-scoring 3+ex candidates + low 1ex pool yield tau_global ~ 0.36 (> SE_MIN_TAU = 0.18)
        for i in 0..60_u32 {
            batch.push(make_cand_with_target_p(i, 3, 0.65));
        }
        // >= 50 1ex candidates with moderate/low probs so bayes_expected_f1(probs_1ex) <= SE_MIN_TAU -> clamped to SE_MIN_TAU (0.18)
        for i in 0..5_u32 {
            batch.push(make_cand_with_target_p(100 + i, 1, 0.35));
        }
        for i in 0..50_u32 {
            batch.push(make_cand_with_target_p(110 + i, 1, 0.08));
        }
        let p_pass = SE_MIN_TAU + 0.02;
        let p_fail = (SE_MIN_TAU - 0.04).max(0.05);
        batch.push(make_cand_with_target_p(160, 1, p_pass)); // >= SE_MIN_TAU, < tau_global (~0.36)
        batch.push(make_cand_with_target_p(161, 1, p_fail)); // < SE_MIN_TAU

        let out_dual = score_candidates(batch.clone(), &net_dual, &calib);
        let pass_dual = out_dual
            .iter()
            .find(|s| s.candidate.start == 160 * 10_000)
            .unwrap();
        let fail_dual = out_dual
            .iter()
            .find(|s| s.candidate.start == 161 * 10_000)
            .unwrap();
        assert!(pass_dual.passed_cutoff, "dual-head scorer should decouple tau_1ex down to SE_MIN_TAU={SE_MIN_TAU}, passing p={p_pass:.2}");
        assert!(
            !fail_dual.passed_cutoff,
            "dual-head scorer must still reject p={p_fail:.2} < SE_MIN_TAU={SE_MIN_TAU}"
        );

        let out_single = score_candidates(batch, &net_single, &calib);
        let pass_single = out_single
            .iter()
            .find(|s| s.candidate.start == 160 * 10_000)
            .unwrap();
        assert!(!pass_single.passed_cutoff, "single-head scorer without se_head anchors tau_1ex at tau_global (~0.36), rejecting p={p_pass:.2}");
    }

    #[test]
    fn bayes_expected_f1_threshold_with_alpha_monotonic_and_clamped() {
        let mut probs = vec![0.85_f32; 40];
        probs.extend(vec![0.15_f32; 60]);
        let tau_low_alpha = bayes_expected_f1_threshold_with_alpha(&probs, 0.50);
        let tau_mid_alpha = bayes_expected_f1_threshold_with_alpha(&probs, 0.75);
        let tau_hi_alpha = bayes_expected_f1_threshold_with_alpha(&probs, 1.00);
        let tau_default_alpha = bayes_expected_f1_threshold_with_alpha(&probs, BAYES_EF1_ALPHA);
        assert!(tau_low_alpha < tau_mid_alpha && tau_mid_alpha < tau_hi_alpha);
        assert!((0.50..=1.00).contains(&BAYES_EF1_ALPHA));
        assert!((0.15..=0.50).contains(&tau_low_alpha));
        assert!((0.15..=0.50).contains(&tau_mid_alpha));
        assert!((0.15..=0.50).contains(&tau_hi_alpha));
        assert!((0.15..=0.50).contains(&tau_default_alpha));
    }

    #[test]
    fn snv_phasing_stage2_feature_helper_handles_zero_partial_and_nonfinite() {
        use crate::types::IdentifiabilityCert;
        let zero = IdentifiabilityCert::default();
        assert_eq!(compute_snv_phasing_features(&zero), [0.0, 0.0]);

        let phased = IdentifiabilityCert {
            total_bubbles: 4,
            phased_bubbles: 3,
            snv_phased_bubbles: 2,
            snv_haplotype_support: 15.0,
            ..IdentifiabilityCert::default()
        };
        let [f0, f1] = compute_snv_phasing_features(&phased);
        assert!((f0 - 0.5).abs() < 1e-6);
        assert!((f1 - 16.0_f32.ln()).abs() < 1e-6);

        let weird = IdentifiabilityCert {
            total_bubbles: 2,
            snv_phased_bubbles: 5,
            snv_haplotype_support: f32::NAN,
            ..IdentifiabilityCert::default()
        };
        assert_eq!(compute_snv_phasing_features(&weird), [1.0, 0.0]);
    }

    #[test]
    fn shallow_legacy_scorer_projection_preserves_exact_raw_token_features() {
        let net = load_embedded_path_scorer_net().unwrap();
        let mut calib = make_base_calib(1);
        calib.rna[0].mapped_bp = 5_000_000.0;
        calib.rna[0].active_chrom_bp = 100_000_000.0; // depth = 0.05 bp/bp (shallow!)
        assert!(calib.low_depth_deficit() > 2.0);

        let mut cand = make_base_candidate(
            0,
            1_000,
            3_200,
            Strand::Plus,
            vec![(1_000, 1_200), (2_000, 2_200), (3_000, 3_200)],
            vec![1.5],
            vec![0.85],
        );
        let mut tok0 = [0.0_f32; PATH_TOKEN_DIM];
        tok0[0] = 200.0_f32.ln_1p();
        tok0[1] = 0.5_f32.ln_1p();
        tok0[3] = 5.0_f32.ln_1p();
        tok0[4] = 1.0;
        tok0[6] = 1.0;
        tok0[7] = 1.0_f32.ln_1p(); // 1-read canonical junction
        tok0[8] = 0.0; // zero overhang entropy on 1 read
        tok0[9] = 2.5; // GT-AG canonical
        let mut tok1 = tok0;
        tok1[4] = 0.0;
        let mut tok2 = [0.0_f32; PATH_TOKEN_DIM];
        tok2[0] = 200.0_f32.ln_1p();
        tok2[1] = 0.5_f32.ln_1p();
        tok2[5] = 1.0;
        let orig_tokens = vec![tok0, tok1, tok2];
        cand.token_features = orig_tokens.clone();
        cand.global_features[18] = 1.0; // has_fasta

        let scored = score_candidates(vec![cand], &net, &calib);
        assert_eq!(scored.len(), 1);
        assert_eq!(
            scored[0].candidate.token_features, orig_tokens,
            "legacy low-depth projection must restore exact raw token_features after inference"
        );
    }

    #[test]
    fn pure_long_read_tpm_refresh_and_features_work_when_rna_empty() {
        use crate::types::LongReadCalibration;

        let calib = CohortCalibration {
            rna: Vec::new(),
            long_reads: vec![LongReadCalibration {
                sample_name: "lr0".into(),
                read_count: 50_000,
                median_read_len: 1800.0,
                ..Default::default()
            }],
            ..Default::default()
        };
        assert!(calib.is_pure_long_read());

        let mut cands = vec![
            make_base_candidate(
                0,
                1_000,
                2_400,
                Strand::Plus,
                vec![(1_000, 1_300), (2_000, 2_400)],
                vec![30.0],
                vec![0.99],
            ),
            make_base_candidate(
                0,
                10_000,
                11_400,
                Strand::Plus,
                vec![(10_000, 10_300), (11_000, 11_400)],
                vec![10.0],
                vec![0.95],
            ),
        ];

        refresh_cohort_tpm_features(&mut cands, &calib);
        assert!(
            (cands[0].tpm_mean - 750_000.0).abs() < 1.0,
            "expected 750k TPM for 30/40 reads when rna is empty, got {}",
            cands[0].tpm_mean
        );
        assert!(
            (cands[1].tpm_mean - 250_000.0).abs() < 1.0,
            "expected 250k TPM for 10/40 reads when rna is empty, got {}",
            cands[1].tpm_mean
        );
        assert!((cands[0].global_features[0] - 750_000.0_f32.ln_1p()).abs() < 1e-3);
        assert!((cands[0].cov_mean - 30.0).abs() < 1e-4);

        // Also check populate_path_features when calib.rna is empty in pure long-read mode
        let graph = SpliceGraph {
            chrom_id: 0,
            start: 1_000,
            end: 2_400,
            strand: Strand::Plus,
            exons: vec![
                ExonNode {
                    id: 0,
                    start: 1_000,
                    end: 1_300,
                    is_tss_candidate: true,
                    is_tes_candidate: false,
                    p_tss: 0.9,
                    p_tes: 0.1,
                    cov_per_sample: vec![30.0],
                    cov_cv_per_sample: vec![0.1],
                    adj_intron_cov_per_sample: vec![0.05],
                },
                ExonNode {
                    id: 1,
                    start: 2_000,
                    end: 2_400,
                    is_tss_candidate: false,
                    is_tes_candidate: true,
                    p_tss: 0.1,
                    p_tes: 0.9,
                    cov_per_sample: vec![30.0],
                    cov_cv_per_sample: vec![0.1],
                    adj_intron_cov_per_sample: vec![0.05],
                },
            ],
            edges: vec![GraphEdge {
                id: 0,
                from: 0,
                to: 1,
                kind: EdgeKind::Splice,
                cov_per_sample: vec![30.0],
                eff_len: 1.0,
                overhang_entropy: 0.85,
                junc_canonical_logodds: 2.5,
                junc_active_sample_frac: 1.0,
                junc_support: 30.0,
                junc_phasing_ratio: 1.0,
            }],
            locus_bg_per_sample: vec![0.01],
            ..Default::default()
        };
        let mut c_feat = cands[0].clone();
        populate_path_features(&graph, &mut c_feat, &calib, None);
        assert!(
            c_feat.global_features[3] > 0.0 && c_feat.global_features[4] > 0.0,
            "pure long-read populate_path_features must populate coverage features when rna is empty"
        );
        assert!(
            c_feat.global_features[39] > 0.0,
            "pure long-read depth-normalized SNR g[39] must be populated when rna is empty"
        );
    }

    #[test]
    fn pure_long_read_sparse_vs_deep_locus_and_guide_protection() {
        use crate::types::LongReadCalibration;

        let net = make_bias_scorer_net(1.0, 1.0);
        let mut calib = make_base_calib(1);
        calib.is_pure_long_read = true;
        calib.long_reads = vec![LongReadCalibration {
            sample_name: "hifi0".into(),
            read_count: 200_000,
            median_read_len: 2000.0,
            mean_error_rate: 0.003,
            mean_indel_rate: 0.002,
            ..Default::default()
        }];

        // Locus 1 (sparse, D = 2 reads): 2-read isoform must incur ZERO locus-depth penalty.
        let mut sparse_tx = make_base_candidate(
            0,
            1_000,
            4_200,
            Strand::Plus,
            vec![(1_000, 1_200), (2_000, 2_200), (4_000, 4_200)],
            vec![2.0],
            vec![0.95],
        );
        sparse_tx.long_read_support = 2.0;

        // Locus 2 (deep, D = 412 reads):
        // - dominant full-length 4-exon isoform (cov=300, lrs=300) -> minimal penalty, passes
        // - real 15%-share full-length alternative (cov=60, lrs=60) -> minimal penalty, passes
        // - 1-read strict sub-chain truncation (cov=1, lrs=1) -> heavily penalized, pruned
        // - unphased recombinant stealing flow (cov=50, lrs=0) -> heavily penalized, pruned
        // - expressed -G guide candidate (cov=1, lrs=1) -> unpenalized & passes
        let mut dom = make_base_candidate(
            0,
            50_000,
            55_200,
            Strand::Plus,
            vec![
                (50_000, 50_200),
                (51_000, 51_200),
                (53_000, 53_200),
                (55_000, 55_200),
            ],
            vec![300.0],
            vec![0.99],
        );
        dom.long_read_support = 300.0;

        let mut alt = make_base_candidate(
            0,
            50_000,
            55_200,
            Strand::Plus,
            vec![
                (50_000, 50_200),
                (51_000, 51_200),
                (53_500, 53_700),
                (55_000, 55_200),
            ],
            vec![60.0],
            vec![0.99],
        );
        alt.long_read_support = 60.0;

        let mut sub_frag = make_base_candidate(
            0,
            51_000,
            55_200,
            Strand::Plus,
            vec![(51_000, 51_200), (53_000, 53_200), (55_000, 55_200)],
            vec![1.0],
            vec![0.80],
        );
        sub_frag.long_read_support = 1.0;

        let mut unphased = make_base_candidate(
            0,
            50_000,
            55_200,
            Strand::Plus,
            vec![
                (50_000, 50_200),
                (52_000, 52_200),
                (53_000, 53_200),
                (55_000, 55_200),
            ],
            vec![50.0],
            vec![0.95],
        );
        unphased.long_read_support = 0.0;

        let mut guide = make_base_candidate(
            0,
            50_000,
            55_200,
            Strand::Plus,
            vec![(50_000, 50_200), (52_500, 52_700), (55_000, 55_200)],
            vec![1.0],
            vec![0.90],
        );
        guide.long_read_support = 1.0;
        guide.is_guide_seeded = true;
        guide.reference_id = Some("ENST_GUIDE_1".into());

        let scored = score_candidates(
            vec![sparse_tx, dom, alt, sub_frag, unphased, guide],
            &net,
            &calib,
        );
        let find_by_exons = |ex: &[(u32, u32)]| {
            scored
                .iter()
                .find(|st| st.candidate.exons.as_slice() == ex)
                .unwrap()
        };

        let s_sparse = find_by_exons(&[(1_000, 1_200), (2_000, 2_200), (4_000, 4_200)]);
        let s_dom = find_by_exons(&[
            (50_000, 50_200),
            (51_000, 51_200),
            (53_000, 53_200),
            (55_000, 55_200),
        ]);
        let s_alt = find_by_exons(&[
            (50_000, 50_200),
            (51_000, 51_200),
            (53_500, 53_700),
            (55_000, 55_200),
        ]);
        let s_sub = find_by_exons(&[(51_000, 51_200), (53_000, 53_200), (55_000, 55_200)]);
        let s_unph = find_by_exons(&[
            (50_000, 50_200),
            (52_000, 52_200),
            (53_000, 53_200),
            (55_000, 55_200),
        ]);
        let s_guide = find_by_exons(&[(50_000, 50_200), (52_500, 52_700), (55_000, 55_200)]);

        assert!(
            (s_sparse.adj_logit - 1.0).abs() < 1e-5 && s_sparse.passed_cutoff,
            "sparse locus (D=2) must incur zero depth penalty; got adj_logit={}",
            s_sparse.adj_logit
        );
        assert!(s_dom.passed_cutoff && s_dom.conf > 0.70);
        assert!(s_alt.passed_cutoff && s_alt.conf > 0.65);
        assert!(
            !s_sub.passed_cutoff && s_sub.adj_logit < -3.0,
            "deep-locus 1-read strict sub-chain must be strongly penalized & pruned; got adj={} conf={}",
            s_sub.adj_logit,
            s_sub.conf
        );
        assert!(
            !s_unph.passed_cutoff && s_unph.adj_logit < -4.0,
            "deep-locus unphased lrs==0 flow-stealing path must be strongly penalized & pruned; got adj={} conf={}",
            s_unph.adj_logit,
            s_unph.conf
        );
        assert!(
            s_guide.passed_cutoff && (s_guide.adj_logit - 1.0).abs() < 1e-5,
            "expressed -G guide must remain unpenalized and pass in pure --long mode"
        );
    }

    #[test]
    fn pure_long_read_multisample_1ofn_protection_and_ont_noise_gating() {
        use crate::types::LongReadCalibration;

        let net = make_bias_scorer_net(1.5, 1.0);
        // Sample 0: noisy ONT (excess_noise_weight = 1.0); Sample 1: clean PacBio HiFi (0.0)
        let ont_lc = LongReadCalibration {
            sample_name: "ont0".into(),
            read_count: 500_000,
            median_read_len: 1100.0,
            mean_error_rate: 0.035,
            mean_indel_rate: 0.025,
            ..Default::default()
        };
        let pb_lc = LongReadCalibration {
            sample_name: "pb1".into(),
            read_count: 100_000,
            median_read_len: 2000.0,
            mean_error_rate: 0.002,
            mean_indel_rate: 0.002,
            ..Default::default()
        };
        let drna_lc = LongReadCalibration {
            sample_name: "drna_rna004".into(),
            read_count: 500_000,
            median_read_len: 970.0,
            polya_frac: 0.89,
            is_direct_rna: true,
            mean_error_rate: 0.0133,
            mean_indel_rate: 0.0107,
            ..Default::default()
        };
        assert!((ont_lc.excess_noise_weight() - 1.0).abs() < 1e-6);
        assert!(pb_lc.excess_noise_weight().abs() < 1e-6);
        assert!((drna_lc.excess_noise_weight() - 0.50).abs() < 1e-6);

        let mut calib = make_base_calib(1);
        calib.is_pure_long_read = true;
        calib.long_reads = vec![ont_lc, pb_lc];

        // Same gene locus: Sample 0 (ONT) has 300 reads on dominant isoform + 2 noisy ONT artifact
        // reads; Sample 1 (clean PacBio) expresses a distinct 1-of-N cell-type-specific isoform
        // with 4 reads out of 6 total reads in Sample 1!
        let mut dom = make_base_candidate(
            0,
            10_000,
            15_200,
            Strand::Plus,
            vec![(10_000, 10_200), (12_000, 12_200), (15_000, 15_200)],
            vec![302.0],
            vec![0.99],
        );
        dom.long_read_support = 302.0;
        dom.lr_support_per_sample = vec![300.0, 2.0];
        dom.lr_locus_depth_per_sample = vec![302.0, 6.0];

        let mut cell_specific = make_base_candidate(
            0,
            10_000,
            15_200,
            Strand::Plus,
            vec![(10_000, 10_200), (13_000, 13_200), (15_000, 15_200)],
            vec![4.0],
            vec![0.95],
        );
        cell_specific.long_read_support = 4.0;
        cell_specific.lr_support_per_sample = vec![0.0, 4.0];
        cell_specific.lr_locus_depth_per_sample = vec![302.0, 6.0];

        let mut ont_artifact = make_base_candidate(
            0,
            10_000,
            15_200,
            Strand::Plus,
            vec![(10_000, 10_200), (12_500, 12_700), (15_000, 15_200)],
            vec![2.0],
            vec![0.90],
        );
        ont_artifact.long_read_support = 2.0;
        ont_artifact.lr_support_per_sample = vec![2.0, 0.0];
        ont_artifact.lr_locus_depth_per_sample = vec![302.0, 6.0];

        let scored = score_candidates(vec![dom, cell_specific, ont_artifact], &net, &calib);
        let s_spec = scored
            .iter()
            .find(|st| st.candidate.exons[1] == (13_000, 13_200))
            .unwrap();
        let s_art = scored
            .iter()
            .find(|st| st.candidate.exons[1] == (12_500, 12_700))
            .unwrap();

        assert!(
            s_spec.passed_cutoff && s_spec.adj_logit > 1.2,
            "1-of-N cell-type-specific isoform (4/6 reads in clean Sample 1) must be protected; got adj={} conf={}",
            s_spec.adj_logit,
            s_spec.conf
        );
        assert!(
            !s_art.passed_cutoff && s_art.adj_logit < -2.0,
            "2-read ONT-only artifact in 302-read noisy ONT Sample 0 must be pruned; got adj={} conf={}",
            s_art.adj_logit,
            s_art.conf
        );
    }

    #[test]
    fn short_read_and_hybrid_scoring_remain_bit_for_bit_invariant() {
        use crate::types::LongReadCalibration;

        let net = make_bias_scorer_net(1.0, 1.0);
        let calib_sr = make_base_calib(1);
        assert!(!calib_sr.is_pure_long_read());

        // Hybrid cohort (`n_rna > 0` AND `!long_reads.is_empty()` with `is_pure_long_read == false`)
        let mut calib_hybrid = calib_sr.clone();
        calib_hybrid.long_reads = vec![LongReadCalibration {
            sample_name: "ont_hyb".into(),
            read_count: 300_000,
            median_read_len: 1000.0,
            mean_error_rate: 0.04,
            mean_indel_rate: 0.03,
            ..Default::default()
        }];
        assert!(!calib_hybrid.is_pure_long_read());

        let mut dom = make_base_candidate(
            0,
            1_000,
            5_200,
            Strand::Plus,
            vec![(1_000, 1_200), (3_000, 3_200), (5_000, 5_200)],
            vec![300.0],
            vec![0.99],
        );
        dom.long_read_support = 300.0;
        let mut minor = make_base_candidate(
            0,
            3_000,
            5_200,
            Strand::Plus,
            vec![(3_000, 3_200), (5_000, 5_200)],
            vec![1.0],
            vec![0.85],
        );
        minor.long_read_support = 1.0;

        let batch = vec![dom, minor];
        let out_sr = score_candidates(batch.clone(), &net, &calib_sr);
        let out_hyb = score_candidates(batch, &net, &calib_hybrid);

        assert_eq!(out_sr.len(), out_hyb.len());
        for (a, b) in out_sr.iter().zip(out_hyb.iter()) {
            assert_eq!(a.raw_logit.to_bits(), b.raw_logit.to_bits());
            assert_eq!(a.adj_logit.to_bits(), b.adj_logit.to_bits());
            assert_eq!(a.conf.to_bits(), b.conf.to_bits());
            assert_eq!(a.passed_cutoff, b.passed_cutoff);
            assert_eq!(a.gene_id, b.gene_id);
            assert_eq!(a.transcript_id, b.transcript_id);
            assert_eq!(
                a.candidate.tpm_mean.to_bits(),
                b.candidate.tpm_mean.to_bits()
            );
            assert_eq!(
                a.candidate.cov_mean.to_bits(),
                b.candidate.cov_mean.to_bits()
            );
        }
        // Verify neither SR nor hybrid received pure-LR locus-depth penalty on `minor`
        assert!(
            (out_sr[1].adj_logit - 1.0).abs() < 1e-6,
            "short-read/hybrid minor transcript must never receive pure-LR calibration penalty"
        );
    }

    #[test]
    fn pure_lr_ss_clip_subchain_and_micro_shift_calibration() {
        use crate::types::LongReadCalibration;

        let net = make_bias_scorer_net(3.0, 1.0);
        let mut calib = make_base_calib(1);
        calib.is_pure_long_read = true;
        calib.long_reads = vec![LongReadCalibration {
            sample_name: "hifi".into(),
            read_count: 500_000,
            median_read_len: 2000.0,
            mean_error_rate: 0.002,
            mean_indel_rate: 0.002,
            ..Default::default()
        }];

        // Dominant full-length 3-intron parent (1000 reads):
        // Exons: (1000, 1100), (2000, 2200), (3000, 3200), (4000, 4400)
        // Introns: (1100, 2000), (2200, 3000), (3200, 4000)
        let mut parent = make_base_candidate(
            0,
            1_000,
            4_400,
            Strand::Plus,
            vec![
                (1_000, 1_100),
                (2_000, 2_200),
                (3_000, 3_200),
                (4_000, 4_400),
            ],
            vec![1000.0],
            vec![0.99],
        );
        parent.long_read_support = 1000.0;

        // 1) Splice-boundary soft-clip sub-chain (200 reads = 20% of parent!): starts at 1998
        //    (2 bp from parent's skipped splice acceptor 2000!) -> MUST be strongly penalized!
        let mut ss_clip = make_base_candidate(
            0,
            1_998,
            4_400,
            Strand::Plus,
            vec![(1_998, 2_200), (3_000, 3_200), (4_000, 4_400)],
            vec![200.0],
            vec![0.98],
        );
        ss_clip.long_read_support = 200.0;

        // 2) Biological interior alternative-promoter sub-chain (200 reads): starts at 2120
        //    (120 bp inside exon 2, well away from splice acceptor 2000) -> MUST be preserved!
        let mut alt_prom = make_base_candidate(
            0,
            2_120,
            4_400,
            Strand::Plus,
            vec![(2_120, 2_200), (3_000, 3_200), (4_000, 4_400)],
            vec![200.0],
            vec![0.98],
        );
        alt_prom.long_read_support = 200.0;

        // 3) Frameshifting +4 bp non-3n micro-shift artifact (12 reads = 1.2% of parent) -> pruned!
        let mut shift_4bp = make_base_candidate(
            0,
            1_000,
            4_400,
            Strand::Plus,
            vec![
                (1_000, 1_104),
                (2_000, 2_200),
                (3_000, 3_200),
                (4_000, 4_400),
            ],
            vec![12.0],
            vec![0.95],
        );
        shift_4bp.long_read_support = 12.0;

        // 4) Real biological +3 bp in-frame NAGNAG isoform (80 reads = 8% of parent) -> preserved!
        let mut nagnag_3bp = make_base_candidate(
            0,
            1_000,
            4_400,
            Strand::Plus,
            vec![
                (1_000, 1_100),
                (2_003, 2_200),
                (3_000, 3_200),
                (4_000, 4_400),
            ],
            vec![80.0],
            vec![0.98],
        );
        nagnag_3bp.long_read_support = 80.0;

        // 5) Expressed -G guide sub-chain at splice boundary -> NEVER penalized!
        let mut guide_sub = make_base_candidate(
            0,
            2_000,
            4_400,
            Strand::Plus,
            vec![(2_000, 2_200), (3_000, 3_200), (4_000, 4_400)],
            vec![150.0],
            vec![0.98],
        );
        guide_sub.long_read_support = 150.0;
        guide_sub.reference_id = Some("ENST_GUIDE_SUB".into());

        let scored = score_candidates(
            vec![parent, ss_clip, alt_prom, shift_4bp, nagnag_3bp, guide_sub],
            &net,
            &calib,
        );
        let find_start_ex1 = |s0: u32, e0: u32, is_g: bool| {
            scored
                .iter()
                .find(|st| {
                    st.candidate.exons[0] == (s0, e0)
                        && (st.candidate.reference_id.is_some() == is_g)
                })
                .unwrap()
        };

        let s_ss = find_start_ex1(1_998, 2_200, false);
        let s_alt = find_start_ex1(2_120, 2_200, false);
        let s_sh4 = find_start_ex1(1_000, 1_104, false);
        let s_nag = scored
            .iter()
            .find(|st| st.candidate.exons.get(1) == Some(&(2_003, 2_200)))
            .unwrap();
        let s_g = find_start_ex1(2_000, 2_200, true);

        assert!(
            !s_ss.passed_cutoff && s_ss.adj_logit < -2.0,
            "splice-boundary soft-clip subchain must be pruned; got adj={} conf={}",
            s_ss.adj_logit,
            s_ss.conf
        );
        assert!(
            s_alt.passed_cutoff && s_alt.adj_logit > 2.0,
            "interior alternative-promoter subchain must be preserved; got adj={} conf={}",
            s_alt.adj_logit,
            s_alt.conf
        );
        assert!(
            !s_sh4.passed_cutoff && s_sh4.adj_logit < -2.0,
            "1.2% frameshifting +4bp micro-shift must be pruned; got adj={} conf={}",
            s_sh4.adj_logit,
            s_sh4.conf
        );
        assert!(
            s_nag.passed_cutoff && s_nag.adj_logit > 2.0,
            "8% biological +3bp NAGNAG isoform must be preserved; got adj={} conf={}",
            s_nag.adj_logit,
            s_nag.conf
        );
        assert!(
            s_g.passed_cutoff && (s_g.adj_logit - 3.0).abs() < 1e-4,
            "expressed -G guide subchain must remain unpenalized; got adj={}",
            s_g.adj_logit
        );
    }

    #[test]
    fn pure_lr_relaxed_ont_depth_curve_and_rt_deletion_guard() {
        use crate::types::LongReadCalibration;

        let net = make_bias_scorer_net(2.0, 1.0);
        let mut calib_ont = make_base_calib(1);
        calib_ont.is_pure_long_read = true;
        calib_ont.long_reads = vec![LongReadCalibration {
            sample_name: "ont_r10".into(),
            read_count: 500_000,
            median_read_len: 1200.0,
            mean_error_rate: 0.035,
            mean_indel_rate: 0.025,
            ..Default::default()
        }];
        assert!((calib_ont.pure_lr_pooled_noise_weight() - 1.0).abs() < 1e-6);

        let mut calib_hifi = calib_ont.clone();
        calib_hifi.long_reads[0].mean_error_rate = 0.002;
        calib_hifi.long_reads[0].mean_indel_rate = 0.002;
        assert!(calib_hifi.pure_lr_pooled_noise_weight().abs() < 1e-6);

        // Locus 1 (moderate depth D = 20): 17-read major + 3-read real minor ONT isoform.
        // Under smooth Michaelis-Menten onset (`d^2/(d+55)`), 3-read minor isoform MUST pass.
        let mut mod_dom = make_base_candidate(
            0,
            1_000,
            5_200,
            Strand::Plus,
            vec![(1_000, 1_200), (3_000, 3_200), (5_000, 5_200)],
            vec![17.0],
            vec![0.99],
        );
        mod_dom.long_read_support = 17.0;
        let mut mod_minor = make_base_candidate(
            0,
            1_000,
            5_200,
            Strand::Plus,
            vec![(1_000, 1_200), (3_500, 3_700), (5_000, 5_200)],
            vec![3.0],
            vec![0.95],
        );
        mod_minor.long_read_support = 3.0;

        // Locus 2 (deep ONT locus D = 301): 300-read major + 1-read noisy artifact -> pruned.
        let mut deep_dom = make_base_candidate(
            0,
            20_000,
            25_200,
            Strand::Plus,
            vec![(20_000, 20_200), (22_000, 22_200), (25_000, 25_200)],
            vec![300.0],
            vec![0.99],
        );
        deep_dom.long_read_support = 300.0;
        let mut deep_art = make_base_candidate(
            0,
            20_000,
            25_200,
            Strand::Plus,
            vec![(20_000, 20_200), (23_000, 23_200), (25_000, 25_200)],
            vec![1.0],
            vec![0.85],
        );
        deep_art.long_read_support = 1.0;

        // Locus 3 (RT template-switching deletion inside single 120-read exon [50_000, 52_000)):
        // a 2-read cryptic 150 bp intron (50_600, 50_750) strictly interior to [50_000, 52_000)
        // must be strongly pruned on noisy ONT (`sev == 1.0`), while preserved on clean HiFi
        // (`sev == 0.0`) and unpenalized when annotated as an expressed `-G` guide.
        let mut mono_dom = make_base_candidate(
            0,
            50_000,
            52_000,
            Strand::Plus,
            vec![(50_000, 52_000)],
            vec![120.0],
            vec![0.99],
        );
        mono_dom.long_read_support = 120.0;
        let mut rt_del_nov = make_base_candidate(
            0,
            50_000,
            52_000,
            Strand::Plus,
            vec![(50_000, 50_600), (50_750, 52_000)],
            vec![2.0],
            vec![0.95],
        );
        rt_del_nov.long_read_support = 2.0;
        let mut rt_del_guide = make_base_candidate(
            0,
            50_000,
            52_000,
            Strand::Plus,
            vec![(50_000, 51_000), (51_150, 52_000)],
            vec![2.0],
            vec![0.95],
        );
        rt_del_guide.long_read_support = 2.0;
        rt_del_guide.reference_id = Some("ENST_REAL_EXITRON".into());

        let batch = vec![
            mod_dom,
            mod_minor,
            deep_dom,
            deep_art,
            mono_dom,
            rt_del_nov,
            rt_del_guide,
        ];
        let out_ont = score_candidates(batch.clone(), &net, &calib_ont);
        let out_hifi = score_candidates(batch, &net, &calib_hifi);

        fn find_ex<'a>(out: &'a [ScoredTranscript], ex: &[(u32, u32)]) -> &'a ScoredTranscript {
            out.iter()
                .find(|st| st.candidate.exons.as_slice() == ex)
                .unwrap()
        }

        let s_mod = find_ex(&out_ont, &[(1_000, 1_200), (3_500, 3_700), (5_000, 5_200)]);
        let s_deep_art = find_ex(
            &out_ont,
            &[(20_000, 20_200), (23_000, 23_200), (25_000, 25_200)],
        );
        let s_rt_ont = find_ex(&out_ont, &[(50_000, 50_600), (50_750, 52_000)]);
        let s_rt_hifi = find_ex(&out_hifi, &[(50_000, 50_600), (50_750, 52_000)]);
        let s_rt_guide = find_ex(&out_ont, &[(50_000, 51_000), (51_150, 52_000)]);

        assert!(
            s_mod.passed_cutoff && s_mod.adj_logit > 0.5,
            "moderate-depth (D=20) 3-read ONT isoform must be preserved; got adj={} conf={}",
            s_mod.adj_logit,
            s_mod.conf
        );
        assert!(
            !s_deep_art.passed_cutoff && s_deep_art.adj_logit < -2.0,
            "deep-locus (D=301) 1-read ONT artifact must be pruned; got adj={} conf={}",
            s_deep_art.adj_logit,
            s_deep_art.conf
        );
        assert!(
            !s_rt_ont.passed_cutoff && s_rt_ont.adj_logit < -5.0,
            "2-read ONT exon-internal RT-deletion artifact must be crushed; got adj={} conf={}",
            s_rt_ont.adj_logit,
            s_rt_ont.conf
        );
        assert!(
            s_rt_hifi.adj_logit > s_rt_ont.adj_logit + 6.0,
            "clean HiFi must incur zero RT-deletion penalty; hifi={} vs ont={}",
            s_rt_hifi.adj_logit,
            s_rt_ont.adj_logit
        );
        assert!(
            s_rt_guide.passed_cutoff && (s_rt_guide.adj_logit - 2.0).abs() < 1e-4,
            "expressed -G guide must incur zero RT-deletion penalty; got adj={}",
            s_rt_guide.adj_logit
        );
    }

    #[test]
    fn pure_lr_locus_local_guided_prior_preserves_unannotated_novel_genes() {
        use crate::types::LongReadCalibration;

        let net = make_bias_scorer_net(2.5, 1.0);
        let mut calib = make_base_calib(1);
        calib.is_pure_long_read = true;
        calib.long_reads = vec![LongReadCalibration {
            sample_name: "hifi".into(),
            read_count: 300_000,
            median_read_len: 2000.0,
            mean_error_rate: 0.002,
            mean_indel_rate: 0.002,
            ..Default::default()
        }];

        // Locus A: Wholly unannotated / masked novel gene (e.g. `tusco_novel`):
        // `!locus_has_expressed_guide && !overlaps_guide_locus`.
        // Must receive EXACTLY ZERO guided penalty (bit-identical `adj_logit` to de novo!).
        let mut novel_gene_major = make_base_candidate(
            0,
            1_000,
            5_200,
            Strand::Plus,
            vec![(1_000, 1_200), (3_000, 3_200), (5_000, 5_200)],
            vec![20.0],
            vec![0.99],
        );
        novel_gene_major.long_read_support = 20.0;
        let mut novel_gene_minor = make_base_candidate(
            0,
            1_000,
            5_200,
            Strand::Plus,
            vec![(1_000, 1_200), (3_400, 3_600), (5_000, 5_200)],
            vec![2.0],
            vec![0.90],
        );
        novel_gene_minor.long_read_support = 2.0;

        // Score Locus A standalone (pure de novo reference)
        let out_denovo_a = score_candidates(
            vec![novel_gene_major.clone(), novel_gene_minor.clone()],
            &net,
            &calib,
        );
        let dn_minor_logit = out_denovo_a
            .iter()
            .find(|st| st.candidate.exons[1] == (3_400, 3_600))
            .unwrap()
            .adj_logit;

        // Locus B: Annotated gene locus WITH an expressed `-G` guide (`cov = 100`).
        let mut g_exp = make_base_candidate(
            0,
            50_000,
            55_400,
            Strand::Plus,
            vec![
                (50_000, 50_200),
                (51_000, 51_200),
                (53_000, 53_200),
                (55_000, 55_400),
            ],
            vec![100.0],
            vec![0.99],
        );
        g_exp.long_read_support = 100.0;
        g_exp.reference_id = Some("ENST_LOCUS_B".into());
        g_exp.overlaps_guide_locus = true;

        // B1: Low-support 2-read unannotated splice artifact in expressed guide locus -> pruned
        let mut b_low_art = make_base_candidate(
            0,
            50_000,
            55_400,
            Strand::Plus,
            vec![
                (50_000, 50_200),
                (51_500, 51_700),
                (53_000, 53_200),
                (55_000, 55_400),
            ],
            vec![2.0],
            vec![0.90],
        );
        b_low_art.long_read_support = 2.0;
        b_low_art.overlaps_guide_locus = true;

        // B2: Splice-boundary soft-clip subchain of expressed guide -> strongly pruned
        let mut b_ss_clip = make_base_candidate(
            0,
            51_002,
            55_400,
            Strand::Plus,
            vec![(51_002, 51_200), (53_000, 53_200), (55_000, 55_400)],
            vec![15.0],
            vec![0.95],
        );
        b_ss_clip.long_read_support = 15.0;
        b_ss_clip.overlaps_guide_locus = true;

        // B3: Genuine high-support withheld novel isoform (40 reads) -> passes cleanly!
        let mut b_real_nov = make_base_candidate(
            0,
            50_000,
            55_400,
            Strand::Plus,
            vec![
                (50_000, 50_200),
                (52_000, 52_200),
                (53_000, 53_200),
                (55_000, 55_400),
            ],
            vec![40.0],
            vec![0.99],
        );
        b_real_nov.long_read_support = 40.0;
        b_real_nov.overlaps_guide_locus = true;

        // B4: Biological intronic-promoter subchain protruding 300 bp into guide's skipped
        //     intron (50_200..51_000) -> NOT a truncation subchain, passes cleanly!
        let mut b_intronic_prom = make_base_candidate(
            0,
            50_700,
            55_400,
            Strand::Plus,
            vec![(50_700, 51_200), (53_000, 53_200), (55_000, 55_400)],
            vec![40.0],
            vec![0.99],
        );
        b_intronic_prom.long_read_support = 40.0;
        b_intronic_prom.overlaps_guide_locus = true;

        // Locus C: Annotated gene locus (`overlaps_guide_locus == true`) with NO exact admitted
        // guide: 1-read artifact pruned while strong 20-read novel isoform passes!
        let mut c_low = make_base_candidate(
            0,
            90_000,
            93_200,
            Strand::Plus,
            vec![(90_000, 90_200), (93_000, 93_200)],
            vec![1.0],
            vec![0.85],
        );
        c_low.long_read_support = 1.0;
        c_low.overlaps_guide_locus = true;
        let mut c_strong = make_base_candidate(
            0,
            95_000,
            98_200,
            Strand::Plus,
            vec![(95_000, 95_200), (98_000, 98_200)],
            vec![20.0],
            vec![0.99],
        );
        c_strong.long_read_support = 20.0;
        c_strong.overlaps_guide_locus = true;

        let scored = score_candidates(
            vec![
                novel_gene_major,
                novel_gene_minor,
                g_exp,
                b_low_art,
                b_ss_clip,
                b_real_nov,
                b_intronic_prom,
                c_low,
                c_strong,
            ],
            &net,
            &calib,
        );
        let find_ex = |ex: &[(u32, u32)]| {
            scored
                .iter()
                .find(|st| st.candidate.exons.as_slice() == ex)
                .unwrap()
        };

        let s_a_minor = find_ex(&[(1_000, 1_200), (3_400, 3_600), (5_000, 5_200)]);
        let s_b_guide = find_ex(&[
            (50_000, 50_200),
            (51_000, 51_200),
            (53_000, 53_200),
            (55_000, 55_400),
        ]);
        let s_b_low = find_ex(&[
            (50_000, 50_200),
            (51_500, 51_700),
            (53_000, 53_200),
            (55_000, 55_400),
        ]);
        let s_b_clip = find_ex(&[(51_002, 51_200), (53_000, 53_200), (55_000, 55_400)]);
        let s_b_real = find_ex(&[
            (50_000, 50_200),
            (52_000, 52_200),
            (53_000, 53_200),
            (55_000, 55_400),
        ]);
        let s_b_prom = find_ex(&[(50_700, 51_200), (53_000, 53_200), (55_000, 55_400)]);
        let s_c_low = find_ex(&[(90_000, 90_200), (93_000, 93_200)]);
        let s_c_strong = find_ex(&[(95_000, 95_200), (98_000, 98_200)]);

        assert_eq!(
            s_a_minor.adj_logit.to_bits(),
            dn_minor_logit.to_bits(),
            "unannotated novel gene (!locus_has_expressed_guide && !overlaps_guide_locus) must incur EXACT ZERO guided penalty"
        );
        assert!(s_a_minor.passed_cutoff);
        assert!(s_b_guide.passed_cutoff && (s_b_guide.adj_logit - 2.5).abs() < 1e-4);
        assert!(
            !s_b_low.passed_cutoff && s_b_low.conf < 0.50,
            "low-support 2-read artifact in expressed guide locus must be pruned; got adj={} conf={}",
            s_b_low.adj_logit,
            s_b_low.conf
        );
        assert!(
            !s_b_clip.passed_cutoff && s_b_clip.adj_logit < -2.0,
            "guide splice-boundary soft-clip subchain must be crushed; got adj={}",
            s_b_clip.adj_logit
        );
        assert!(
            s_b_real.passed_cutoff && s_b_real.conf >= 0.50,
            "well-supported 40-read withheld novel isoform must pass in guide locus; got adj={} conf={}",
            s_b_real.adj_logit,
            s_b_real.conf
        );
        assert!(
            s_b_prom.passed_cutoff && s_b_prom.conf >= 0.50,
            "intronic-promoter isoform protruding >50bp into guide intron must pass; got adj={} conf={}",
            s_b_prom.adj_logit,
            s_b_prom.conf
        );
        assert!(
            !s_c_low.passed_cutoff,
            "1-read artifact overlapping annotated guide locus must be pruned; got adj={} conf={}",
            s_c_low.adj_logit, s_c_low.conf
        );
        assert!(
            s_c_strong.passed_cutoff,
            "20-read novel isoform overlapping annotated guide locus must pass; got adj={} conf={}",
            s_c_strong.adj_logit, s_c_strong.conf
        );
    }

    #[test]
    fn pure_lr_opposite_strand_cdna_shadow_penalty() {
        use crate::types::LongReadCalibration;

        let net = make_bias_scorer_net(2.0, 1.0);
        let mut calib_ont = make_base_calib(1);
        calib_ont.is_pure_long_read = true;
        calib_ont.long_reads = vec![LongReadCalibration {
            sample_name: "ont_cdna".into(),
            read_count: 500_000,
            median_read_len: 1200.0,
            mean_error_rate: 0.035,
            mean_indel_rate: 0.025,
            ..Default::default()
        }];
        let mut calib_hifi = calib_ont.clone();
        calib_hifi.long_reads[0].mean_error_rate = 0.002;
        calib_hifi.long_reads[0].mean_indel_rate = 0.002;

        // Locus 1: Ultra-deep sense gene (500 reads) on Plus strand + trace (< 2% = 0.4%)
        // opposite-strand cDNA shadow on Minus strand -> pruned on ONT, unpenalized on clean HiFi.
        let mut sense_dom_1 = make_base_candidate(
            0,
            10_000,
            15_200,
            Strand::Plus,
            vec![(10_000, 10_200), (12_000, 12_200), (15_000, 15_200)],
            vec![500.0],
            vec![0.99],
        );
        sense_dom_1.long_read_support = 500.0;

        let mut opp_shadow = make_base_candidate(
            0,
            10_100,
            15_100,
            Strand::Minus,
            vec![(10_100, 10_300), (14_900, 15_100)],
            vec![2.0],
            vec![0.90],
        );
        opp_shadow.long_read_support = 2.0;

        // Locus 2: Separate ultra-deep sense gene (500 reads) on Plus strand + genuine
        // antisense lncRNA (>= 2% = 4%) on Minus strand -> preserved on ONT with zero penalty!
        let mut sense_dom_2 = make_base_candidate(
            0,
            50_000,
            55_200,
            Strand::Plus,
            vec![(50_000, 50_200), (52_000, 52_200), (55_000, 55_200)],
            vec![500.0],
            vec![0.99],
        );
        sense_dom_2.long_read_support = 500.0;

        let mut true_antisense = make_base_candidate(
            0,
            50_500,
            54_800,
            Strand::Minus,
            vec![(50_500, 50_700), (54_600, 54_800)],
            vec![20.0],
            vec![0.98],
        );
        true_antisense.long_read_support = 20.0;

        let batch = vec![sense_dom_1, opp_shadow, sense_dom_2, true_antisense];
        let out_ont = score_candidates(batch.clone(), &net, &calib_ont);
        let out_hifi = score_candidates(batch, &net, &calib_hifi);

        fn find_ex<'a>(out: &'a [ScoredTranscript], ex: &[(u32, u32)]) -> &'a ScoredTranscript {
            out.iter()
                .find(|st| st.candidate.exons.as_slice() == ex)
                .unwrap()
        }
        let s_shad_ont = find_ex(&out_ont, &[(10_100, 10_300), (14_900, 15_100)]);
        let s_shad_hifi = find_ex(&out_hifi, &[(10_100, 10_300), (14_900, 15_100)]);
        let s_lnc_ont = find_ex(&out_ont, &[(50_500, 50_700), (54_600, 54_800)]);

        assert!(
            !s_shad_ont.passed_cutoff && s_shad_ont.adj_logit < -2.0,
            "trace (<2%) opposite-strand ONT cDNA shadow must be pruned; got adj={} conf={}",
            s_shad_ont.adj_logit,
            s_shad_ont.conf
        );
        assert!(
            s_shad_hifi.passed_cutoff && (s_shad_hifi.adj_logit - 2.0).abs() < 1e-4,
            "clean HiFi must incur zero opposite-strand shadow penalty; got adj={}",
            s_shad_hifi.adj_logit
        );
        assert!(
            s_lnc_ont.passed_cutoff && (s_lnc_ont.adj_logit - 2.0).abs() < 1e-4,
            "genuine >=2% antisense lncRNA must incur zero shadow penalty; got adj={}",
            s_lnc_ont.adj_logit
        );
    }

    #[test]
    fn pure_lr_promoted_multi_utr_guide_sibling_bypasses_novel_penalty_while_sr_stays_invariant() {
        use crate::types::LongReadCalibration;

        let net = make_bias_scorer_net(0.0, 1.0);
        let mut calib_lr = make_base_calib(1);
        calib_lr.is_pure_long_read = true;
        calib_lr.long_reads = vec![LongReadCalibration {
            sample_name: "pb".into(),
            read_count: 1_000_000,
            ..Default::default()
        }];

        let mut pri = make_base_candidate(
            0,
            100,
            1800,
            Strand::Plus,
            vec![(100, 200), (400, 1800)],
            vec![10.0],
            vec![0.99],
        );
        pri.is_guide_seeded = true;
        pri.reference_id = Some("ENST_APA_1".into());
        pri.ref_gene_name = Some("GENE_APA".into());
        pri.long_read_support = 10.0;
        pri.overlaps_guide_locus = true;

        // Promoted co-existing APA sibling: `is_guide_seeded = true`, `reference_id = None`!
        let mut promoted = make_base_candidate(
            0,
            100,
            1100,
            Strand::Plus,
            vec![(100, 200), (400, 1100)],
            vec![20.0],
            vec![0.99],
        );
        promoted.is_guide_seeded = true;
        promoted.reference_id = None;
        promoted.ref_gene_name = Some("GENE_APA".into());
        promoted.long_read_support = 20.0;
        promoted.overlaps_guide_locus = true;

        // Under pure `--long`, promoted sibling is recognized as an expressed guide (bypasses
        // guided novel penalty and survives cutoff with shared gene_id & distinct transcript_id).
        let out_lr = score_candidates(vec![pri, promoted.clone()], &net, &calib_lr);
        let p_lr = out_lr
            .iter()
            .find(|s| s.candidate.end == 1100)
            .expect("promoted APA sibling");
        let d_lr = out_lr
            .iter()
            .find(|s| s.candidate.end == 1800)
            .expect("distal primary guide");
        assert!(
            p_lr.passed_cutoff && d_lr.passed_cutoff,
            "both primary and promoted APA sibling must pass in pure --long"
        );
        assert_eq!(
            p_lr.gene_id, d_lr.gene_id,
            "same-gene multi-UTR siblings share gene_id"
        );
        assert_ne!(
            p_lr.transcript_id, d_lr.transcript_id,
            "multi-UTR siblings must receive unique transcript_ids"
        );
        assert_eq!(d_lr.candidate.reference_id.as_deref(), Some("ENST_APA_1"));
        assert_eq!(p_lr.candidate.reference_id, None);

        // Under short-read (`!is_pure_lr`), `is_guide_seeded && reference_id.is_none()` MUST NOT
        // be treated as an expressed guide (bit-exact short-read invariance).
        assert!(
            !scorer::is_expressed_guide_candidate_for_test(&promoted, false),
            "short-read/hybrid must keep reference_id.is_some() requirement unchanged"
        );
        assert!(
            scorer::is_expressed_guide_candidate_for_test(&promoted, true),
            "pure-LR must admit is_guide_seeded promoted siblings with post-NNLS flow >= 1.0"
        );

        // Sub-1.0 post-NNLS residual on a promoted sibling (`reference_id == None`) must be
        // rejected even if raw `long_read_support >= 1.0`, whereas an annotated primary guide
        // (`reference_id.is_some()`) with `long_read_support >= 1.0` stays protected.
        let mut promoted_low_flow = promoted.clone();
        promoted_low_flow.weights_per_sample = vec![0.45];
        promoted_low_flow.cov_mean = 0.45;
        promoted_low_flow.long_read_support = 3.0;
        assert!(
            !scorer::is_expressed_guide_candidate_for_test(&promoted_low_flow, true),
            "promoted sibling with post-NNLS flow < 1.0 must not bypass guided prior"
        );
        let mut annotated_low_flow = promoted_low_flow.clone();
        annotated_low_flow.reference_id = Some("ENST_APA_1".into());
        assert!(
            scorer::is_expressed_guide_candidate_for_test(&annotated_low_flow, true),
            "annotated primary guide with direct lrs >= 1.0 stays protected"
        );
    }
}
