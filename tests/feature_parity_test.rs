mod common;

use common::write_fasta_with_fai;
use confluence::boundary::{reverse_features_time_axis, BoundaryFeatureExtractor};
use confluence::io::FastaStore;
use confluence::nn::PATH_GLOBAL_DIM_FULL;
use confluence::score::{
    compute_locus_pair_relations, populate_locus_path_features, populate_path_features,
};
use confluence::types::{
    CandidateTranscript, ChromRegistry, CohortCalibration, EdgeKind, ExonNode, GraphEdge,
    IdentifiabilityCert, IsoformKineticMetrics, JunctionStats, LongReadCalibration,
    NascentCalibration, NascentPolarity, NascentResolution, NascentTileSketch, RawJunctionKey,
    RawOrient, RnaCalibration, SampleAffinityMatrix, SampleTileSketch, SpliceGraph, Strand,
    StrandMode, TileGroup, TssSupport, PATH_GLOBAL_DIM, PATH_TOKEN_DIM,
};
use std::collections::HashMap;
use std::path::PathBuf;
use tempfile::TempDir;

const MAX_ABS_TOL: f32 = 1e-4;

fn parse_floats(line: &str, prefix: &str) -> Vec<f32> {
    line.strip_prefix(prefix)
        .unwrap_or_else(|| panic!("expected prefix '{}' in '{}'", prefix, line))
        .split_whitespace()
        .map(|tok| tok.parse::<f32>().expect("valid f32"))
        .collect()
}

fn assert_close(label: &str, rust: &[f32], py: &[f32]) {
    assert_eq!(
        rust.len(),
        py.len(),
        "{}: len mismatch {} vs {}",
        label,
        rust.len(),
        py.len()
    );
    let mut max_diff = 0.0_f32;
    let mut max_idx = 0usize;
    for (i, (&r, &p)) in rust.iter().zip(py.iter()).enumerate() {
        let d = (r - p).abs();
        if d > max_diff {
            max_diff = d;
            max_idx = i;
        }
    }
    assert!(
        max_diff < MAX_ABS_TOL,
        "{}: max |rust - python| = {} >= {} at idx {} (rust={}, python={})",
        label,
        max_diff,
        MAX_ABS_TOL,
        max_idx,
        rust[max_idx],
        py[max_idx]
    );
}

fn build_synthetic_fasta_seq() -> String {
    let mut seq = vec![b'C'; 12_000];
    // Plus-strand multi-exon gene: (1000,1300), (2000,2300), (3500,4000)
    seq[1300..1302].copy_from_slice(b"GT");
    seq[1998..2000].copy_from_slice(b"AG");
    seq[2300..2302].copy_from_slice(b"GC");
    seq[3498..3500].copy_from_slice(b"AG");
    seq[3970..3976].copy_from_slice(b"AATAAA");
    seq[4002..4010].copy_from_slice(b"AAAAAAAA");

    // Minus-strand multi-exon gene: (5000,5300), (6000,6300), (7500,8000)
    seq[5300..5302].copy_from_slice(b"CT");
    seq[5998..6000].copy_from_slice(b"AC");
    seq[6300..6302].copy_from_slice(b"GT");
    seq[7498..7500].copy_from_slice(b"AT");
    seq[5020..5026].copy_from_slice(b"TTTAAT");

    // Minus-strand single-exon gene [9000,9500) downstream A-tract on minus -> TTTTTTTT at 8985..8993
    seq[8985..8993].copy_from_slice(b"TTTTTTTT");
    String::from_utf8(seq).unwrap()
}

fn make_junc_stats(orient: RawOrient, weight: f32) -> JunctionStats {
    let mut orient_counts = [0.0; 4];
    orient_counts[orient.as_index()] = weight;
    JunctionStats {
        unique_cnt: weight,
        orient_counts,
        read_count: 1,
        ..Default::default()
    }
}

fn build_parity_tile_group_and_calib() -> (TileGroup, CohortCalibration) {
    // Sample 0 (Rf, norm=10.0, mu_bg=0.2): R1Rev => Plus, R1Fwd => Minus
    let mut s0 = SampleTileSketch::default();
    s0.cov_rle[RawOrient::R1Rev.as_index()] = vec![(4800, 5187, 12.0), (5203, 5500, 20.0)];
    s0.cov_rle[RawOrient::R1Fwd.as_index()] = vec![(4900, 5350, 8.0)];
    s0.starts_5p = vec![
        (4800, RawOrient::R1Rev, 6.0),
        (4900, RawOrient::R1Fwd, 3.0), // Minus 3' end!
        (5203, RawOrient::R1Rev, 4.0),
    ];
    s0.ends_3p = vec![
        (5186, RawOrient::R1Rev, 5.0),
        (5349, RawOrient::R1Fwd, 7.0), // Minus 5' start!
        (5499, RawOrient::R1Rev, 8.0),
    ];
    s0.junctions = vec![
        (
            RawJunctionKey {
                donor: 5050,
                acceptor: 5150,
                xs_strand: Some(Strand::Minus),
            },
            make_junc_stats(RawOrient::R1Fwd, 4.0),
        ),
        (
            RawJunctionKey {
                donor: 5187,
                acceptor: 5203,
                xs_strand: Some(Strand::Plus),
            },
            make_junc_stats(RawOrient::R1Rev, 9.0),
        ),
    ];

    // Sample 1 (Fr, norm=20.0, mu_bg=0.5): R1Fwd => Plus, R1Rev => Minus
    let mut s1 = SampleTileSketch::default();
    s1.cov_rle[RawOrient::R1Fwd.as_index()] = vec![(4950, 5420, 30.0)];
    s1.cov_rle[RawOrient::R1Rev.as_index()] = vec![(5000, 5600, 25.0)];
    s1.starts_5p = vec![
        (4950, RawOrient::R1Fwd, 10.0),
        (5000, RawOrient::R1Rev, 5.0), // Minus 3' end!
    ];
    s1.ends_3p = vec![
        (5419, RawOrient::R1Fwd, 11.0),
        (5599, RawOrient::R1Rev, 6.0), // Minus 5' start!
    ];
    s1.junctions = vec![
        (
            RawJunctionKey {
                donor: 5050,
                acceptor: 5150,
                xs_strand: Some(Strand::Minus),
            },
            make_junc_stats(RawOrient::R1Rev, 12.0),
        ),
        (
            RawJunctionKey {
                donor: 5187,
                acceptor: 5203,
                xs_strand: Some(Strand::Plus),
            },
            make_junc_stats(RawOrient::R1Fwd, 14.0),
        ),
    ];

    // Nascent 0: PairedTrack, SingleNt3Prime, norm=4.0
    let plus_3p_1bp = vec![
        (3500, 8.0),
        (4805, 16.0),
        (5200, 12.0),
        (5203, 6.0),
        (6200, 4.0),
    ];
    let minus_3p_1bp = vec![
        (3600, 4.0),
        (5055, 7.0),
        (5345, 10.0),
        (5348, 5.0),
        (7500, 3.0),
    ];
    let mut p0_bins: HashMap<u32, f32> = HashMap::new();
    for &(pos, val) in &plus_3p_1bp {
        *p0_bins.entry((pos / 10) * 10).or_insert(0.0) += val;
    }
    let mut m0_bins: HashMap<u32, f32> = HashMap::new();
    for &(pos, val) in &minus_3p_1bp {
        *m0_bins.entry((pos / 10) * 10).or_insert(0.0) += val;
    }
    let mut plus_3p_10bp: Vec<(u32, f32)> = p0_bins.into_iter().collect();
    plus_3p_10bp.sort_unstable_by_key(|x| x.0);
    let mut minus_3p_10bp: Vec<(u32, f32)> = m0_bins.into_iter().collect();
    minus_3p_10bp.sort_unstable_by_key(|x| x.0);
    let n0 = NascentTileSketch {
        plus_3p_1bp,
        minus_3p_1bp,
        plus_3p_10bp,
        minus_3p_10bp,
        ..Default::default()
    };

    // Nascent 1: Sense, FragmentBody, norm=2.0
    let mut n1 = NascentTileSketch::default();
    let plus_ivs = [
        (3200_u32, 3400_u32, 2.0_f32),
        (4800, 5600, 3.5),
        (6000, 6800, 1.5),
    ];
    let minus_ivs = [
        (3000_u32, 3300_u32, 1.0_f32),
        (4700, 5400, 2.5),
        (6500, 7200, 1.2),
    ];
    for &(s, e, v) in &plus_ivs {
        for p in s..e {
            n1.plus_body_1bp.push((p, v));
        }
    }
    for &(s, e, v) in &minus_ivs {
        for p in s..e {
            n1.minus_body_1bp.push((p, v));
        }
    }
    let build_body_10bp = |ivs: &[(u32, u32, f32)]| -> Vec<(u32, f32)> {
        let mut bins: HashMap<u32, f32> = HashMap::new();
        for &(s, e, v) in ivs {
            for b in (s / 10)..=((e - 1) / 10) {
                let bs = b * 10;
                let ov = e.min(bs + 10) - s.max(bs);
                *bins.entry(bs).or_insert(0.0) += (ov as f32) * v / 10.0;
            }
        }
        let mut out: Vec<(u32, f32)> = bins.into_iter().collect();
        out.sort_unstable_by_key(|x| x.0);
        out
    };
    n1.plus_body_10bp = build_body_10bp(&plus_ivs);
    n1.minus_body_10bp = build_body_10bp(&minus_ivs);

    let tg = TileGroup {
        chrom_id: 0,
        start: 0,
        end: 12_000,
        tile_indices: vec![0],
        rna_samples: vec![s0, s1],
        nascent_samples: vec![n0, n1],
        ..Default::default()
    };

    let mut affinity = SampleAffinityMatrix::new(2, 2);
    affinity.matched[0][0] = true;
    affinity.matched[0][1] = true;

    let calib = CohortCalibration {
        long_reads: Vec::new(),
        rna: vec![
            RnaCalibration {
                sample_name: "s0".into(),
                strand_mode: StrandMode::Rf,
                mu_bg: 0.2,
                norm_factor: 10.0,
                ..Default::default()
            },
            RnaCalibration {
                sample_name: "s1".into(),
                strand_mode: StrandMode::Fr,
                mu_bg: 0.5,
                norm_factor: 20.0,
                ..Default::default()
            },
        ],
        nascent: vec![
            NascentCalibration {
                sample_name: "n0".into(),
                polarity: NascentPolarity::PairedTrack,
                resolution: NascentResolution::SingleNt3Prime,
                noise_floor: 0.001,
                active_uq_norm: 4.0,
                total_signal: 100.0,
            },
            NascentCalibration {
                sample_name: "n1".into(),
                polarity: NascentPolarity::Sense,
                resolution: NascentResolution::FragmentBody,
                noise_floor: 0.001,
                active_uq_norm: 2.0,
                total_signal: 1000.0,
            },
        ],
        affinity,
        ..Default::default()
    };

    (tg, calib)
}

#[allow(clippy::too_many_arguments)]
fn build_path_case(
    strand: Strand,
    exons: Vec<(u32, u32)>,
    exon_cov: Vec<Vec<f32>>,
    exon_cov_cv: Vec<Vec<f32>>,
    exon_adj: Vec<Vec<f32>>,
    junc_sup: Vec<f32>,
    junc_ent: Vec<f32>,
    junc_ph: Vec<f32>,
    junc_act: Vec<f32>,
    weights: Vec<f32>,
    probs: Vec<f32>,
    tpm: Vec<f32>,
    norms: Vec<f32>,
    locus_bg: Vec<f32>,
    delta_mdl: f32,
    p_tss: f32,
    p_tes: f32,
    has_nascent: bool,
    nascent_rate: f32,
    pause_index: f32,
    ttz_end: Option<u32>,
    locus_start: u32,
    locus_end: u32,
    tss_pause_dist: f32,
    is_guide_seeded: bool,
) -> (SpliceGraph, CandidateTranscript, CohortCalibration) {
    let k = exons.len();
    let exon_nodes: Vec<ExonNode> = (0..k)
        .map(|ei| ExonNode {
            id: ei,
            start: exons[ei].0,
            end: exons[ei].1,
            is_tss_candidate: ei == 0,
            is_tes_candidate: ei + 1 == k,
            p_tss,
            p_tes,
            cov_per_sample: exon_cov[ei].clone(),
            cov_cv_per_sample: exon_cov_cv[ei].clone(),
            adj_intron_cov_per_sample: exon_adj[ei].clone(),
        })
        .collect();

    let edges: Vec<GraphEdge> = (0..k.saturating_sub(1))
        .map(|ei| GraphEdge {
            id: ei,
            from: ei,
            to: ei + 1,
            kind: EdgeKind::Splice,
            cov_per_sample: vec![junc_sup[ei]; norms.len()],
            eff_len: 1.0,
            overhang_entropy: junc_ent[ei],
            junc_canonical_logodds: 0.0,
            junc_active_sample_frac: junc_act[ei],
            junc_support: junc_sup[ei],
            junc_phasing_ratio: junc_ph[ei],
        })
        .collect();

    let graph = SpliceGraph {
        chrom_id: 0,
        start: locus_start,
        end: locus_end,
        strand,
        source_node: k,
        sink_node: k + 1,
        exons: exon_nodes,
        edges,
        phased_subpaths: Vec::new(),
        guide_transcripts: Vec::new(),
        has_nascent_locus: has_nascent,
        locus_bg_per_sample: locus_bg.clone(),
        nascent_rate_locus: nascent_rate,
        pause_index_locus: pause_index,
        ttz_end_locus: ttz_end,
        tss_pause_dist_locus: tss_pause_dist,
        ..Default::default()
    };

    let introns: Vec<(u32, u32)> = exons.windows(2).map(|w| (w[0].1, w[1].0)).collect();
    let samples_active = probs.iter().filter(|&&p| p >= 0.5).count();
    let cand = CandidateTranscript {
        chrom_id: 0,
        start: exons[0].0,
        end: exons[k - 1].1,
        strand,
        exons,
        introns,
        weights_per_sample: weights,
        present_prob_per_sample: probs,
        samples_active,
        delta_mdl_on_removal: delta_mdl,
        p_tss,
        p_tes,
        alt_tss: Vec::new(),
        alt_tes: Vec::new(),
        is_guide_seeded,
        reference_id: None,
        ref_gene_name: None,
        nascent_matched: has_nascent,
        nascent_rate,
        pause_index,
        ttz_end,
        tss_support: if has_nascent {
            TssSupport::NascentPause
        } else {
            TssSupport::RnaOnly
        },
        nascent_tss: None,
        token_features: Vec::new(),
        global_features: [0.0; PATH_GLOBAL_DIM],
        locus_bg_ratio: 1.0,
        cov_mean: 0.0,
        fpkm: 0.0,
        tpm_mean: 0.0,
        tpm_per_sample: tpm,
        ..Default::default()
    };

    let mut calib = CohortCalibration::default();
    for (s, &n) in norms.iter().enumerate() {
        calib.rna.push(RnaCalibration {
            sample_name: format!("s{s}"),
            norm_factor: n,
            mu_bg: locus_bg[s],
            ..Default::default()
        });
    }
    (graph, cand, calib)
}

fn build_locus_m3_case() -> (SpliceGraph, Vec<CandidateTranscript>, CohortCalibration) {
    let shared_exons = [(500, 800), (1000, 1300), (2000, 2300), (3500, 4000)];
    let exon_cov = [
        vec![20.0, 40.0],
        vec![90.0, 180.0],
        vec![120.0, 220.0],
        vec![100.0, 200.0],
    ];
    let exon_cv = [
        vec![0.18, 0.22],
        vec![0.25, 0.15],
        vec![0.20, 0.10],
        vec![0.30, 0.20],
    ];
    let exon_adj = [
        vec![1.0, 2.0],
        vec![2.0, 4.0],
        vec![1.5, 3.0],
        vec![2.5, 5.0],
    ];
    let junc_sup = [12.0, 32.0, 28.0];
    let junc_ent = [0.53, 0.77, 0.67];
    let junc_ph = [0.25, 0.75, 0.0];
    let junc_act = [0.5, 1.0, 0.5];
    let norms = [10.0, 20.0];
    let locus_bg = vec![0.3, 0.8];

    let exon_nodes: Vec<ExonNode> = (0..shared_exons.len())
        .map(|ei| ExonNode {
            id: ei,
            start: shared_exons[ei].0,
            end: shared_exons[ei].1,
            is_tss_candidate: ei <= 2,
            is_tes_candidate: ei == 3,
            p_tss: 0.8,
            p_tes: 0.8,
            cov_per_sample: exon_cov[ei].clone(),
            cov_cv_per_sample: exon_cv[ei].clone(),
            adj_intron_cov_per_sample: exon_adj[ei].clone(),
        })
        .collect();
    let edges: Vec<GraphEdge> = (0..shared_exons.len() - 1)
        .map(|ei| GraphEdge {
            id: ei,
            from: ei,
            to: ei + 1,
            kind: EdgeKind::Splice,
            cov_per_sample: vec![junc_sup[ei]; norms.len()],
            eff_len: 1.0,
            overhang_entropy: junc_ent[ei],
            junc_canonical_logodds: 0.0,
            junc_active_sample_frac: junc_act[ei],
            junc_support: junc_sup[ei],
            junc_phasing_ratio: junc_ph[ei],
        })
        .collect();
    let graph = SpliceGraph {
        chrom_id: 0,
        start: 500,
        end: 4000,
        strand: Strand::Plus,
        source_node: shared_exons.len(),
        sink_node: shared_exons.len() + 1,
        exons: exon_nodes,
        edges,
        phased_subpaths: Vec::new(),
        guide_transcripts: Vec::new(),
        has_nascent_locus: true,
        locus_bg_per_sample: locus_bg.clone(),
        nascent_rate_locus: 3.2,
        pause_index_locus: 6.4,
        ttz_end_locus: Some(4500),
        tss_pause_dist_locus: 45.0,
        ..Default::default()
    };

    let specs = [
        (
            1usize,
            vec![120.0, 240.0],
            vec![0.95, 0.90],
            vec![600000.0, 720000.0],
            -24.0,
            0.88,
            0.81,
            true,
        ),
        (
            2usize,
            vec![30.0, 60.0],
            vec![0.80, 0.75],
            vec![150000.0, 180000.0],
            -8.0,
            0.62,
            0.78,
            false,
        ),
        (
            0usize,
            vec![20.0, 40.0],
            vec![0.70, 0.60],
            vec![100000.0, 120000.0],
            -4.0,
            0.55,
            0.75,
            false,
        ),
    ];
    let cands = specs
        .into_iter()
        .map(
            |(s_idx, weights, probs, tpm, delta_mdl, p_tss, p_tes, is_guide_seeded)| {
                let exons = shared_exons[s_idx..].to_vec();
                let introns = exons.windows(2).map(|w| (w[0].1, w[1].0)).collect();
                let samples_active = probs.iter().filter(|&&p| p >= 0.5).count();
                CandidateTranscript {
                    chrom_id: 0,
                    start: exons[0].0,
                    end: exons[exons.len() - 1].1,
                    strand: Strand::Plus,
                    exons,
                    introns,
                    weights_per_sample: weights,
                    present_prob_per_sample: probs,
                    samples_active,
                    delta_mdl_on_removal: delta_mdl,
                    p_tss,
                    p_tes,
                    alt_tss: Vec::new(),
                    alt_tes: Vec::new(),
                    is_guide_seeded,
                    reference_id: None,
                    ref_gene_name: None,
                    nascent_matched: true,
                    nascent_rate: 3.2,
                    pause_index: 6.4,
                    ttz_end: Some(4500),
                    tss_support: TssSupport::NascentPause,
                    nascent_tss: None,
                    token_features: Vec::new(),
                    global_features: [0.0; PATH_GLOBAL_DIM],
                    locus_bg_ratio: 1.0,
                    cov_mean: 0.0,
                    fpkm: 0.0,
                    tpm_mean: 0.0,
                    tpm_per_sample: tpm,
                    ..Default::default()
                }
            },
        )
        .collect();

    let mut calib = CohortCalibration::default();
    for (s, &n) in norms.iter().enumerate() {
        calib.rna.push(RnaCalibration {
            sample_name: format!("s{s}"),
            norm_factor: n,
            mu_bg: locus_bg[s],
            ..Default::default()
        });
    }
    (graph, cands, calib)
}

#[test]
fn rust_vs_python_feature_extraction_parity_under_1e_4() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let fixture_path = manifest_dir.join("tests/fixtures/feature_parity_golden.txt");
    let raw = std::fs::read_to_string(&fixture_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {}", fixture_path.display(), e));
    let lines: Vec<&str> = raw
        .lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .collect();

    let (tg, calib) = build_parity_tile_group_and_calib();
    let mut tg_n0 = tg.clone();
    tg_n0.rna_samples.clear();
    let mut calib_n0 = calib.clone();
    calib_n0.rna.clear();

    let mut calib_no_nasc = calib.clone();
    calib_no_nasc.nascent.clear();
    calib_no_nasc.affinity = SampleAffinityMatrix::new(2, 0);

    let dir = TempDir::new().unwrap();
    let fa_path = dir.path().join("genome.fa");
    let seq = build_synthetic_fasta_seq();
    write_fasta_with_fai(&fa_path, &[("chr1", &seq)]);
    let mut reg = ChromRegistry::new();
    reg.get_or_insert("chr1", seq.len() as u32);
    let fasta = FastaStore::open_with_registry(&fa_path, &reg).unwrap();

    let mut i = 0usize;
    let mut coarse_count = 0usize;
    let mut fine_count = 0usize;
    let mut path_count = 0usize;
    let mut locus_path_count = 0usize;
    let mut pair_rel_count = 0usize;

    while i < lines.len() {
        let parts: Vec<&str> = lines[i].split_whitespace().collect();
        match parts[0] {
            "COARSE" => {
                let name = parts[1];
                let n_bins: usize = parts[2].parse().unwrap();
                let exp = parse_floats(lines[i + 1], "FEATS ");
                let got = match name {
                    "coarse_plus_joint" => BoundaryFeatureExtractor::new(&tg, Strand::Plus, &calib)
                        .extract_coarse(4000, 7000),
                    "coarse_minus_joint" => {
                        let raw_m = BoundaryFeatureExtractor::new(&tg, Strand::Minus, &calib)
                            .extract_coarse(4000, 7000);
                        reverse_features_time_axis(&raw_m, n_bins)
                    }
                    "coarse_plus_no_nascent" => {
                        BoundaryFeatureExtractor::new(&tg, Strand::Plus, &calib_no_nasc)
                            .extract_coarse(4000, 7000)
                    }
                    "coarse_plus_nascent_only" => {
                        BoundaryFeatureExtractor::new(&tg_n0, Strand::Plus, &calib_n0)
                            .extract_coarse(4000, 7000)
                    }
                    other => panic!("unknown coarse case {other}"),
                };
                assert_close(name, &got, &exp);
                coarse_count += 1;
                i += 2;
            }
            "FINE" => {
                let name = parts[1];
                let win_len: usize = parts[2].parse().unwrap();
                let exp = parse_floats(lines[i + 1], "FEATS ");
                let got = match name {
                    "fine_plus_joint" => BoundaryFeatureExtractor::new(&tg, Strand::Plus, &calib)
                        .extract_fine_window(5200),
                    "fine_minus_joint" => {
                        let raw_m = BoundaryFeatureExtractor::new(&tg, Strand::Minus, &calib)
                            .extract_fine_window(5200);
                        reverse_features_time_axis(&raw_m, win_len)
                    }
                    "fine_plus_no_nascent" => {
                        BoundaryFeatureExtractor::new(&tg, Strand::Plus, &calib_no_nasc)
                            .extract_fine_window(5200)
                    }
                    other => panic!("unknown fine case {other}"),
                };
                assert_close(name, &got, &exp);
                fine_count += 1;
                i += 2;
            }
            "PATH" => {
                let name = parts[1];
                let k: usize = parts[2].parse().unwrap();
                let exp_toks = parse_floats(lines[i + 1], "TOKENS ");
                let exp_glob = parse_floats(lines[i + 2], "GLOBAL ");
                assert_eq!(exp_toks.len(), k * PATH_TOKEN_DIM);
                assert_eq!(exp_glob.len(), PATH_GLOBAL_DIM_FULL);

                let ((graph, mut cand, p_calib), fa_opt) = match name {
                    "path_plus_multi_fasta_nascent" => (
                        build_path_case(
                            Strand::Plus,
                            vec![(1000, 1300), (2000, 2300), (3500, 4000)],
                            vec![vec![45.0, 90.0], vec![60.0, 110.0], vec![50.0, 100.0]],
                            vec![vec![0.25, 0.15], vec![0.20, 0.10], vec![0.30, 0.20]],
                            vec![vec![2.0, 4.0], vec![1.5, 3.0], vec![2.5, 5.0]],
                            vec![32.0, 28.0],
                            vec![0.77, 0.67],
                            vec![0.75, 0.0],
                            vec![1.0, 0.5],
                            vec![40.0, 80.0],
                            vec![0.95, 0.90],
                            vec![350000.0, 420000.0],
                            vec![10.0, 20.0],
                            vec![0.3, 0.8],
                            -18.0,
                            0.88,
                            0.81,
                            true,
                            3.2,
                            6.4,
                            Some(4500),
                            1000,
                            4000,
                            45.0,
                            true,
                        ),
                        Some(&fasta),
                    ),
                    "path_minus_multi_fasta_nascent" => (
                        build_path_case(
                            Strand::Minus,
                            vec![(5000, 5300), (6000, 6300), (7500, 8000)],
                            vec![vec![30.0, 15.0], vec![55.0, 20.0], vec![70.0, 35.0]],
                            vec![vec![0.3, 0.4], vec![0.1, 0.2], vec![0.15, 0.25]],
                            vec![vec![1.0, 0.5], vec![2.0, 1.0], vec![1.5, 1.0]],
                            vec![22.0, 19.0],
                            vec![0.58, 0.86],
                            vec![0.5, 0.8],
                            vec![1.0, 1.0],
                            vec![35.0, 10.0],
                            vec![0.92, 0.40],
                            vec![500000.0, 120000.0],
                            vec![10.0, 20.0],
                            vec![0.3, 0.8],
                            -12.6,
                            0.91,
                            0.74,
                            true,
                            2.1,
                            4.5,
                            Some(4600),
                            5000,
                            8000,
                            60.0,
                            false,
                        ),
                        Some(&fasta),
                    ),
                    "path_plus_multi_nofasta_nonascent" => (
                        build_path_case(
                            Strand::Plus,
                            vec![(1000, 1300), (2000, 2300), (3500, 4000)],
                            vec![vec![45.0, 90.0], vec![60.0, 110.0], vec![50.0, 100.0]],
                            vec![vec![0.25, 0.15], vec![0.20, 0.10], vec![0.30, 0.20]],
                            vec![vec![2.0, 4.0], vec![1.5, 3.0], vec![2.5, 5.0]],
                            vec![32.0, 28.0],
                            vec![0.77, 0.67],
                            vec![0.75, 0.0],
                            vec![1.0, 0.5],
                            vec![40.0, 80.0],
                            vec![0.95, 0.90],
                            vec![350000.0, 420000.0],
                            vec![10.0, 20.0],
                            vec![0.3, 0.8],
                            -18.0,
                            0.88,
                            0.81,
                            false,
                            0.0,
                            0.0,
                            None,
                            1000,
                            4000,
                            0.0,
                            false,
                        ),
                        None,
                    ),
                    "path_minus_single_exon_atract" => {
                        let (g, c, mut cal) = build_path_case(
                            Strand::Minus,
                            vec![(9000, 9500)],
                            vec![vec![25.0]],
                            vec![vec![0.22]],
                            vec![vec![0.5]],
                            vec![],
                            vec![],
                            vec![],
                            vec![],
                            vec![25.0],
                            vec![0.85],
                            vec![1000000.0],
                            vec![10.0],
                            vec![0.4],
                            -6.5,
                            0.70,
                            0.65,
                            true,
                            1.8,
                            3.0,
                            None,
                            9000,
                            9500,
                            30.0,
                            true,
                        );
                        cal.rna[0].pre_mrna_ratio = 0.02;
                        ((g, c, cal), Some(&fasta))
                    }
                    "path_minus_single_exon_atract_ttz" => {
                        let (g, c, mut cal) = build_path_case(
                            Strand::Minus,
                            vec![(9000, 9500)],
                            vec![vec![25.0]],
                            vec![vec![0.22]],
                            vec![vec![0.5]],
                            vec![],
                            vec![],
                            vec![],
                            vec![],
                            vec![25.0],
                            vec![0.85],
                            vec![1000000.0],
                            vec![10.0],
                            vec![0.4],
                            -6.5,
                            0.70,
                            0.65,
                            true,
                            1.8,
                            3.0,
                            Some(8700),
                            9000,
                            9500,
                            30.0,
                            true,
                        );
                        cal.rna[0].pre_mrna_ratio = 0.02;
                        ((g, c, cal), Some(&fasta))
                    }
                    "path_minus_single_exon_atract_total_rna" => {
                        let (g, c, mut cal) = build_path_case(
                            Strand::Minus,
                            vec![(9000, 9500)],
                            vec![vec![25.0]],
                            vec![vec![0.22]],
                            vec![vec![0.5]],
                            vec![],
                            vec![],
                            vec![],
                            vec![],
                            vec![25.0],
                            vec![0.85],
                            vec![1000000.0],
                            vec![10.0],
                            vec![0.4],
                            -6.5,
                            0.70,
                            0.65,
                            true,
                            1.8,
                            3.0,
                            None,
                            9000,
                            9500,
                            30.0,
                            true,
                        );
                        cal.rna[0].pre_mrna_ratio = 0.25;
                        ((g, c, cal), Some(&fasta))
                    }
                    "path_plus_low_bg_decoupled_eps" => {
                        let (g, c, mut cal) = build_path_case(
                            Strand::Plus,
                            vec![(1000, 1300)],
                            vec![vec![10.0]],
                            vec![vec![0.15]],
                            vec![vec![0.0]],
                            vec![],
                            vec![],
                            vec![],
                            vec![],
                            vec![10.0],
                            vec![0.9],
                            vec![100000.0],
                            vec![100.0],
                            vec![0.05],
                            -5.0,
                            0.80,
                            0.75,
                            false,
                            0.0,
                            0.0,
                            None,
                            1000,
                            1300,
                            0.0,
                            false,
                        );
                        cal.rna[0].pre_mrna_ratio = 0.02;
                        ((g, c, cal), None)
                    }
                    "path_track_c_signed_mdl" => {
                        let (g, mut c, mut cal) = build_path_case(
                            Strand::Plus,
                            vec![(1000, 1300), (2000, 2300)],
                            vec![vec![45.0, 90.0], vec![60.0, 110.0]],
                            vec![vec![0.25, 0.15], vec![0.20, 0.10]],
                            vec![vec![2.0, 4.0], vec![1.5, 3.0]],
                            vec![32.0],
                            vec![0.82],
                            vec![0.75],
                            vec![1.0],
                            vec![40.0, 80.0],
                            vec![0.95, 0.90],
                            vec![350000.0, 420000.0],
                            vec![10.0, 20.0],
                            vec![0.3, 0.8],
                            14.0,
                            0.88,
                            0.81,
                            true,
                            3.2,
                            6.4,
                            Some(2600),
                            1000,
                            2300,
                            45.0,
                            false,
                        );
                        c.identifiability = IdentifiabilityCert {
                            identifiability_score: 0.73,
                            safe_core_frac: 0.84,
                            phased_bubbles: 2,
                            total_bubbles: 3,
                            solver_exact: true,
                            ..Default::default()
                        };
                        c.long_read_support = 19.5;
                        c.kinetics = Some(IsoformKineticMetrics {
                            synthesis_rate: 3.2,
                            relative_half_life: 5.2,
                            cotx_splicing_eff: 0.78,
                            pause_release_ratio: 0.5,
                            ..Default::default()
                        });
                        cal.long_reads.push(LongReadCalibration {
                            sample_name: "lr0".into(),
                            read_count: 500,
                            ..Default::default()
                        });
                        ((g, c, cal), Some(&fasta))
                    }
                    other => panic!("unknown path case {other}"),
                };

                populate_path_features(&graph, &mut cand, &p_calib, fa_opt);
                let got_toks: Vec<f32> = cand
                    .token_features
                    .iter()
                    .flat_map(|t| t.iter().copied())
                    .collect();
                assert_close(&format!("{name}.tokens"), &got_toks, &exp_toks);
                assert_close(
                    &format!("{name}.global"),
                    &cand.global_features[..exp_glob.len()],
                    &exp_glob,
                );

                path_count += 1;
                i += 3;
            }
            "LOCUS_PATH" => {
                let name = parts[1];
                let m: usize = parts[2].parse().unwrap();
                assert_eq!(name, "locus_m3_relative");
                assert_eq!(m, 3);
                let (graph, mut cands, p_calib) = build_locus_m3_case();
                assert_eq!(cands.len(), m);
                populate_locus_path_features(&graph, &mut cands, &p_calib, Some(&fasta));

                // Non-trivial sanity check on g[22..29] across M=3 siblings
                assert!(cands[1].global_features[22] < 0.0, "c1 TPM < locus max");
                assert!(
                    (cands[1].global_features[25] - 1.0).abs() < 1e-6,
                    "c1 is subchain"
                );
                assert!(
                    (cands[2].global_features[26] - 1.0).abs() < 1e-6,
                    "c2 is superchain"
                );

                let mut cursor = i + 1;
                for (ci, cand) in cands.iter().enumerate() {
                    let c_parts: Vec<&str> = lines[cursor].split_whitespace().collect();
                    assert_eq!(c_parts[0], "CAND");
                    let cname = c_parts[1];
                    let k: usize = c_parts[2].parse().unwrap();
                    let exp_toks = parse_floats(lines[cursor + 1], "TOKENS ");
                    let exp_glob = parse_floats(lines[cursor + 2], "GLOBAL ");
                    assert_eq!(exp_toks.len(), k * PATH_TOKEN_DIM);
                    assert_eq!(exp_glob.len(), PATH_GLOBAL_DIM_FULL);
                    let got_toks: Vec<f32> = cand
                        .token_features
                        .iter()
                        .flat_map(|t| t.iter().copied())
                        .collect();
                    assert_close(
                        &format!("{name}[{ci}:{cname}].tokens"),
                        &got_toks,
                        &exp_toks,
                    );
                    assert_close(
                        &format!("{name}[{ci}:{cname}].global"),
                        &cand.global_features[..exp_glob.len()],
                        &exp_glob,
                    );
                    cursor += 3;
                }

                locus_path_count += 1;
                i = cursor;
            }
            "PAIR_REL" => {
                let name = parts[1];
                let m: usize = parts[2].parse().unwrap();
                assert_eq!(name, "pair_rel_m4_mixed");
                assert_eq!(m, 4);
                let exp_rel = parse_floats(lines[i + 1], "REL ");
                assert_eq!(exp_rel.len(), m * m * 4);

                let specs: [(Vec<(u32, u32)>, f32); 4] = [
                    (
                        vec![(500, 800), (1000, 1300), (2000, 2300), (3500, 4000)],
                        4.5,
                    ),
                    (vec![(1000, 1300), (2000, 2300), (3500, 4000)], 2.2),
                    (vec![(1050, 1280)], 1.1),
                    (vec![(1150, 1450)], 0.4),
                ];
                let cands: Vec<CandidateTranscript> = specs
                    .into_iter()
                    .map(|(exons, g4)| {
                        let introns = exons.windows(2).map(|w| (w[0].1, w[1].0)).collect();
                        let mut c = CandidateTranscript {
                            start: exons[0].0,
                            end: exons.last().unwrap().1,
                            exons,
                            introns,
                            ..Default::default()
                        };
                        c.global_features[4] = g4;
                        c
                    })
                    .collect();
                let grp = [0usize, 1, 2, 3];
                let got_rel: Vec<f32> = compute_locus_pair_relations(&cands, &grp)
                    .into_iter()
                    .flat_map(|r| r.into_iter())
                    .collect();
                assert_eq!(got_rel.len(), exp_rel.len());
                for (idx, (&g, &e)) in got_rel.iter().zip(exp_rel.iter()).enumerate() {
                    assert!(
                        (g - e).abs() < 1e-5,
                        "{name}[{idx}]: pair_rel parity mismatch rust={g} vs python={e}"
                    );
                }

                pair_rel_count += 1;
                i += 2;
            }
            other => panic!("unexpected golden directive {other}"),
        }
    }

    assert_eq!(coarse_count, 4);
    assert_eq!(fine_count, 3);
    assert_eq!(path_count, 8);
    assert_eq!(locus_path_count, 1);
    assert_eq!(pair_rel_count, 1);
}
