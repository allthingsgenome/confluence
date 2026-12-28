//! BoundaryNet feature extraction, optional FASTA Bayes priors, gene splitter, and nascent HSMM.

pub mod features;
pub mod hsmm;
pub mod hsmm_joint;
pub mod infer;
pub mod priors;
pub mod split;

pub use features::{
    extract_coarse_features, extract_fine_window_features, reverse_features_time_axis,
    BoundaryFeatureExtractor,
};
pub use hsmm::{
    decode_nascent_tus, decode_nascent_tus_with_loci, decode_nascent_tus_with_mature, MatureGeneRef,
};
pub use hsmm_joint::{decode_joint_two_strand_hsmm, JointNascentState};
pub use infer::{
    apply_long_read_tes_bayes_prior_to_output, predict_strand_boundaries,
    predict_strand_boundaries_with_fine, predict_tile_boundaries,
};
pub use priors::FastaPriors;
pub use split::{
    partition_and_split_loci, partition_and_split_loci_mut,
    partition_and_split_loci_with_junctions, PartitionedLocus,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::FastaStore;
    use crate::nn::load_embedded_boundary_net;
    use crate::sketch::{NascentTileBuilder, RnaTileBuilder, SketchStore};
    use crate::types::{
        AlignedRead, BoundaryOutput, BoundaryStrandPreds, ChromRegistry, CohortCalibration,
        NascentCalibration, NascentPolarity, NascentResolution, RawOrient, RnaCalibration,
        SampleAffinityMatrix, Strand, StrandMode, TuClass, BOUNDARY_PEAK_THRESHOLD,
        COARSE_BIN_SIZE, FINE_WINDOW_LEN, NUM_BOUNDARY_CHANNELS, TILE_SIZE,
    };
    use smallvec::smallvec;
    use std::io::Write;
    use tempfile::TempDir;

    fn make_read(
        chrom_id: usize,
        start: u32,
        end: u32,
        blocks: Vec<(u32, u32)>,
        introns: Vec<(u32, u32)>,
        raw_orient: RawOrient,
        nh: u16,
    ) -> AlignedRead {
        let n_i = introns.len();
        AlignedRead {
            chrom_id,
            start,
            end,
            blocks: blocks.into_iter().collect(),
            introns: introns.into_iter().collect(),
            left_overhangs: smallvec![10; n_i],
            right_overhangs: smallvec![10; n_i],
            raw_orient,
            is_paired: false,
            is_proper_pair: false,
            mate_chrom_id: None,
            mate_start: None,
            tlen: 0,
            mapq: 60,
            nh,
            is_secondary: false,
            xs_strand: None,
            mismatches: 0,
            ..Default::default()
        }
    }

    fn write_test_fasta(dir: &TempDir, seq: &[u8]) -> FastaStore {
        let fa_path = dir.path().join("genome.fa");
        let fai_path = dir.path().join("genome.fa.fai");
        {
            let mut f = std::fs::File::create(&fa_path).unwrap();
            writeln!(f, ">chr1").unwrap();
            f.write_all(seq).unwrap();
            writeln!(f).unwrap();
        }
        {
            let mut fai = std::fs::File::create(&fai_path).unwrap();
            // NAME LENGTH OFFSET LINEBASES LINEWIDTH
            writeln!(
                fai,
                "chr1\t{}\t6\t{}\t{}",
                seq.len(),
                seq.len(),
                seq.len() + 1
            )
            .unwrap();
        }
        let mut reg = ChromRegistry::new();
        reg.get_or_insert("chr1", seq.len() as u32);
        FastaStore::open_with_registry(&fa_path, &reg).unwrap()
    }

    fn revcomp(seq: &[u8]) -> Vec<u8> {
        seq.iter()
            .rev()
            .map(|&b| match b {
                b'A' => b'T',
                b'T' => b'A',
                b'C' => b'G',
                b'G' => b'C',
                _ => b'N',
            })
            .collect()
    }

    #[test]
    fn coarse_and_fine_16ch_features_exact_formulas() {
        let mut chrom_reg = ChromRegistry::new();
        let chr1 = chrom_reg.get_or_insert("chr1", TILE_SIZE);

        let mut store = SketchStore::new(2, 1).unwrap();
        store.register_chrom_lengths(&chrom_reg);

        // Sample 0: Rf mode, norm_factor=2.0, mu_bg=0.1; 10 reads across [1000, 1100) + spliced [1000..1100, 1500..1600]
        let mut rna0 = RnaTileBuilder::new(0);
        for _ in 0..4 {
            // R1Rev under Rf => Plus strand
            let r = make_read(
                chr1,
                1000,
                1600,
                vec![(1000, 1100), (1500, 1600)],
                vec![(1100, 1500)],
                RawOrient::R1Rev,
                1,
            );
            rna0.ingest_read(&r);
        }
        rna0.finish_into_store(&mut store).unwrap();

        // Sample 1: Rf mode, silent at [1000, 1600), has antisense read at [1000, 1020)
        let mut rna1 = RnaTileBuilder::new(1);
        let anti = make_read(
            chr1,
            1000,
            1020,
            vec![(1000, 1020)],
            vec![],
            RawOrient::R1Fwd, // Minus strand under Rf
            1,
        );
        rna1.ingest_read(&anti);
        rna1.finish_into_store(&mut store).unwrap();

        // Nascent 0: PairedTrack SingleNt3Prime on Plus at [1000, 1100) with val=10.0, [1100, 3000) with val=1.0
        let mut nasc0 = NascentTileBuilder::new(0);
        nasc0.ingest_nascent_track_interval(chr1, Strand::Plus, 1000, 1100, 10.0);
        nasc0.ingest_nascent_track_interval(chr1, Strand::Plus, 1100, 3000, 1.0);
        nasc0.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            sample_name: "s0".into(),
            strand_mode: StrandMode::Rf,
            norm_factor: 2.0,
            mu_bg: 0.1,
            ..Default::default()
        });
        calib.rna.push(RnaCalibration {
            sample_name: "s1".into(),
            strand_mode: StrandMode::Rf,
            norm_factor: 4.0,
            mu_bg: 0.1,
            ..Default::default()
        });
        calib.nascent.push(NascentCalibration {
            sample_name: "n0".into(),
            polarity: NascentPolarity::PairedTrack,
            resolution: NascentResolution::SingleNt3Prime,
            noise_floor: 0.05,
            active_uq_norm: 2.0,
            total_signal: 1000.0,
        });
        calib.affinity = SampleAffinityMatrix::new(2, 1);
        calib.affinity.matched[0][0] = true;

        let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();
        let reg_start = 900;
        let reg_end = 3100;
        let n_bins = ((reg_end - reg_start) / COARSE_BIN_SIZE) as usize;
        let feats = extract_coarse_features(&tg, reg_start, reg_end, Strand::Plus, &calib);
        assert_eq!(feats.len(), NUM_BOUNDARY_CHANNELS * n_bins);

        // Bin covering [1000, 1010) is index (1000 - 900) / 10 = 10
        let b1000 = 10;
        // Sample 0 sense cov = 4.0, norm = 2.0 -> 2.0; Sample 1 sense cov = 0 -> mean_s = 1.0, max_s = 2.0
        assert!((feats[b1000] - 1.0_f32.ln_1p()).abs() < 1e-5);
        assert!((feats[n_bins + b1000] - 2.0_f32.ln_1p()).abs() < 1e-5);
        // Antisense: Sample 0 = 0, Sample 1 = 1.0 / 4.0 = 0.25 -> mean = 0.125
        assert!((feats[2 * n_bins + b1000] - 0.125_f32.ln_1p()).abs() < 1e-5);
        // 5' starts at 1000: Sample 0 has 4.0 / 2.0 = 2.0, Sample 1 = 0 -> mean = 1.0
        assert!((feats[3 * n_bins + b1000] - 1.0_f32.ln_1p()).abs() < 1e-5);
        // Splice donor at 1100 (bin 20): Sample 0 has 4.0 / 2.0 = 2.0 -> mean = 1.0
        let b1100 = 20;
        assert!((feats[5 * n_bins + b1100] - 1.0_f32.ln_1p()).abs() < 1e-5);
        // Splice acceptor at 1500 (bin 60): Sample 0 has 4.0 / 2.0 = 2.0 -> mean = 1.0
        let b1500 = 60;
        assert!((feats[6 * n_bins + b1500] - 1.0_f32.ln_1p()).abs() < 1e-5);
        // Active sample fraction at 1000: 1 out of 2 samples -> 0.5
        assert!((feats[7 * n_bins + b1000] - 0.5).abs() < 1e-5);

        // Nascent Ch 9..16 at b1000: sense_nasc = 10.0 / 2.0 = 5.0
        assert!((feats[8 * n_bins + b1000] - 5.0_f32.ln_1p()).abs() < 1e-5);
        assert!((feats[9 * n_bins + b1000] - 5.0_f32.ln_1p()).abs() < 1e-5);
        assert!((feats[10 * n_bins + b1000] - 0.0).abs() < 1e-5);
        // Pause contrast at 1000: [1000..1100) mean = 5.0, [1100..3000) mean = 0.5
        let expected_pause = ((5.0_f64 + 0.05) / (0.5_f64 + 0.05)).ln() as f32;
        assert!((feats[11 * n_bins + b1000] - expected_pause).abs() < 1e-4);
        // Termination contrast at 3000 (bin 210): [2000..3000) mean = 0.5, [3000..4000) mean = 0.0
        let b3000 = 210;
        let expected_term = ((0.5_f64 + 0.05) / 0.05_f64).ln() as f32;
        assert!((feats[12 * n_bins + b3000] - expected_term).abs() < 1e-4);
        // Modality flags
        assert_eq!(feats[13 * n_bins + b1000], 1.0); // has_rna
        assert_eq!(feats[14 * n_bins + b1000], 1.0); // has_nascent
        assert_eq!(feats[15 * n_bins + b1000], 1.0); // is_single_nt_proseq

        // Unmatched nascent track -> Ch 9..13 & Ch 15 zeroed!
        let mut calib_unmatched = calib.clone();
        calib_unmatched.affinity.matched[0][0] = false;
        let feats_unmatched =
            extract_coarse_features(&tg, reg_start, reg_end, Strand::Plus, &calib_unmatched);
        assert_eq!(feats_unmatched[8 * n_bins + b1000], 0.0);
        assert_eq!(feats_unmatched[11 * n_bins + b1000], 0.0);
        assert_eq!(feats_unmatched[14 * n_bins + b1000], 0.0);
        assert_eq!(feats_unmatched[15 * n_bins + b1000], 0.0);

        // Fine window centered at 1000 (index 256 in 513-bp window)
        let fine = extract_fine_window_features(&tg, 1000, Strand::Plus, &calib);
        assert_eq!(fine.len(), NUM_BOUNDARY_CHANNELS * FINE_WINDOW_LEN);
        assert!((fine[3 * FINE_WINDOW_LEN + 256] - 1.0_f32.ln_1p()).abs() < 1e-5);
        assert!((fine[8 * FINE_WINDOW_LEN + 256] - 5.0_f32.ln_1p()).abs() < 1e-5);
    }

    #[test]
    fn fasta_priors_splice_polya_and_atract() {
        let dir = TempDir::new().unwrap();
        let mut seq = vec![b'C'; 1000];
        // Plus intron [100, 200): GT..AG
        seq[100] = b'G';
        seq[101] = b'T';
        seq[198] = b'A';
        seq[199] = b'G';
        // Plus intron [300, 400): GC..AG
        seq[300] = b'G';
        seq[301] = b'C';
        seq[398] = b'A';
        seq[399] = b'G';
        // Plus intron [500, 600): AT..AC
        seq[500] = b'A';
        seq[501] = b'T';
        seq[598] = b'A';
        seq[599] = b'C';
        // Minus intron [700, 800): CT..AC -> revcomp = GT..AG
        seq[700] = b'C';
        seq[701] = b'T';
        seq[798] = b'A';
        seq[799] = b'C';

        // Plus TES at 250 with AATAAA at 220..226 (inside [-40, -10] = [210, 240))
        seq[220..226].copy_from_slice(b"AATAAA");
        // Plus TES at 450 with ATTAAA at 420..426
        seq[420..426].copy_from_slice(b"ATTAAA");
        // Plus TES at 650 with AGTAAA variant at 625..631
        seq[625..631].copy_from_slice(b"AGTAAA");
        // Plus internal priming A-tract at 850 (no upstream polyA hexamer, 8 A's at [852, 860))
        seq[852..860].copy_from_slice(b"AAAAAAAA");
        // Minus TES at 900 with AATAAA in revcomp at [915, 921) (inside [+10, +40)) -> TTTATT
        let rc_poly = revcomp(b"AATAAA");
        seq[915..921].copy_from_slice(&rc_poly);
        // Minus internal priming A-tract at 960 (no upstream polyA, T-rich at [940, 948))
        seq[940..948].copy_from_slice(b"TTTTTTTT");

        let fasta = write_test_fasta(&dir, &seq);

        assert_eq!(
            FastaPriors::splice_dinucleotide_logodds(None, 0, 100, 200, Strand::Plus),
            0.0
        );
        assert_eq!(
            FastaPriors::splice_dinucleotide_logodds(Some(&fasta), 0, 100, 200, Strand::Plus),
            2.5
        );
        assert_eq!(
            FastaPriors::splice_dinucleotide_logodds(Some(&fasta), 0, 300, 400, Strand::Plus),
            1.0
        );
        assert_eq!(
            FastaPriors::splice_dinucleotide_logodds(Some(&fasta), 0, 500, 600, Strand::Plus),
            0.5
        );
        assert_eq!(
            FastaPriors::splice_dinucleotide_logodds(Some(&fasta), 0, 700, 800, Strand::Minus),
            2.5
        );
        assert_eq!(
            FastaPriors::splice_dinucleotide_logodds(Some(&fasta), 0, 50, 80, Strand::Plus),
            -3.5
        );

        assert_eq!(
            FastaPriors::polya_hexamer_logodds(Some(&fasta), 0, 250, Strand::Plus),
            2.2
        );
        assert_eq!(
            FastaPriors::polya_hexamer_logodds(Some(&fasta), 0, 450, Strand::Plus),
            1.6
        );
        assert_eq!(
            FastaPriors::polya_hexamer_logodds(Some(&fasta), 0, 650, Strand::Plus),
            0.8
        );
        assert_eq!(
            FastaPriors::polya_hexamer_logodds(Some(&fasta), 0, 900, Strand::Minus),
            2.2
        );

        assert_eq!(
            FastaPriors::internal_priming_atract_penalty(Some(&fasta), 0, 850, Strand::Plus),
            -4.0
        );
        assert_eq!(
            FastaPriors::internal_priming_atract_penalty(Some(&fasta), 0, 960, Strand::Minus),
            -4.0
        );
        // With upstream polyA hexamer at 250, downstream A-tract is NOT penalized
        assert_eq!(
            FastaPriors::internal_priming_atract_penalty(Some(&fasta), 0, 250, Strand::Plus),
            0.0
        );

        let boosted = FastaPriors::adjust_tes_prob(Some(&fasta), 0, 250, Strand::Plus, 0.5);
        assert!(boosted > 0.85, "expected polyA boost, got {boosted}");
        let penalized = FastaPriors::adjust_tes_prob(Some(&fasta), 0, 850, Strand::Plus, 0.5);
        assert!(
            penalized < 0.05,
            "expected A-tract penalty, got {penalized}"
        );
    }

    #[test]
    fn predict_tile_boundaries_runs_with_embedded_net_and_skips_empty() {
        let mut chrom_reg = ChromRegistry::new();
        let chr1 = chrom_reg.get_or_insert("chr1", 500_000);
        let mut store = SketchStore::new(1, 0).unwrap();
        store.register_chrom_lengths(&chrom_reg);

        let mut rna = RnaTileBuilder::new(0);
        for _ in 0..5 {
            let r = make_read(
                chr1,
                50_000,
                50_500,
                vec![(50_000, 50_200), (50_300, 50_500)],
                vec![(50_200, 50_300)],
                RawOrient::R1Rev,
                1,
            );
            rna.ingest_read(&r);
        }
        rna.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            strand_mode: StrandMode::Rf,
            norm_factor: 2.0,
            ..Default::default()
        });
        let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();
        let net = load_embedded_boundary_net()
            .unwrap_or_else(|_| crate::nn::boundary_net::synthetic_boundary_net());

        let out = predict_tile_boundaries(&tg, &calib, &net, None);
        let plus = out.plus.expect("expected active Plus predictions");
        // Empty desert skipped: active region is [49_000, 51_500) (±1 kb) rather than full 500 kb!
        assert_eq!(plus.start, 49_000);
        assert_eq!(plus.end, 51_500);
        assert_eq!(plus.p_tss_coarse.len(), 250);
        assert_eq!(plus.state_probs_coarse.len(), 250);
        for &(p, pr) in &plus.refined_tss {
            assert!(pr >= BOUNDARY_PEAK_THRESHOLD);
            assert!((49_000..51_500).contains(&p));
        }
        // Minus strand has only opposite-strand (antisense) coverage with zero sense signal ->
        // skipped by post-merge standalone region filter so ghost opposite-strand loci are not run.
        assert!(out.minus.is_none());
    }

    #[test]
    fn active_regions_keep_all_sense_reads_and_skip_pure_antisense_ghosts() {
        let mut chrom_reg = ChromRegistry::new();
        let chr1 = chrom_reg.get_or_insert("chr1", 100_000);
        let mut store = SketchStore::new(1, 0).unwrap();
        store.register_chrom_lengths(&chrom_reg);

        let mut rna = RnaTileBuilder::new(0);
        // 1) Low-depth single unspliced sense read at [10_000, 10_100): preserved (zero SE/lncRNA drift).
        rna.ingest_read(&make_read(
            chr1,
            10_000,
            10_100,
            vec![(10_000, 10_100)],
            vec![],
            RawOrient::R1Rev,
            1,
        ));
        // 2) Single spliced read at [30_000, 31_000): preserved.
        rna.ingest_read(&make_read(
            chr1,
            30_000,
            31_000,
            vec![(30_000, 30_080), (30_920, 31_000)],
            vec![(30_080, 30_920)],
            RawOrient::R1Rev,
            1,
        ));
        // 3) Multi-fragment unspliced exon at [60_000, 60_200): preserved.
        for _ in 0..3 {
            rna.ingest_read(&make_read(
                chr1,
                60_000,
                60_200,
                vec![(60_000, 60_200)],
                vec![],
                RawOrient::R1Rev,
                1,
            ));
        }
        rna.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            strand_mode: StrandMode::Rf,
            norm_factor: 1.0,
            ..Default::default()
        });
        let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();
        let ext_plus = BoundaryFeatureExtractor::new(&tg, Strand::Plus, &calib);
        let regs_plus = ext_plus.find_active_regions();
        assert_eq!(regs_plus.len(), 3);
        assert_eq!(regs_plus[0], (9_000, 11_100));
        assert_eq!(regs_plus[1], (29_000, 32_000));
        assert_eq!(regs_plus[2], (59_000, 61_200));

        // Disconnected pure-antisense strand must yield zero active regions.
        let ext_minus = BoundaryFeatureExtractor::new(&tg, Strand::Minus, &calib);
        assert!(ext_minus.find_active_regions().is_empty());
    }

    #[test]
    fn predict_tile_boundaries_chunked_large_active_region() {
        let mut chrom_reg = ChromRegistry::new();
        let chr1 = chrom_reg.get_or_insert("chr1", 100_000);
        let mut store = SketchStore::new(1, 0).unwrap();
        store.register_chrom_lengths(&chrom_reg);

        // Long spliced gene spanning 25 kb (> 1024 coarse bins = 10.24 kb)
        let mut rna = RnaTileBuilder::new(0);
        for _ in 0..5 {
            rna.ingest_read(&make_read(
                chr1,
                20_000,
                45_000,
                vec![(20_000, 20_300), (44_700, 45_000)],
                vec![(20_300, 44_700)],
                RawOrient::R1Rev,
                1,
            ));
            // Also add exon coverage across the middle so the active region is continuous > 20 kb
            for pos in (20_500..44_500).step_by(1_500) {
                rna.ingest_read(&make_read(
                    chr1,
                    pos,
                    pos + 100,
                    vec![(pos, pos + 100)],
                    vec![],
                    RawOrient::R1Rev,
                    1,
                ));
            }
        }
        rna.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            strand_mode: StrandMode::Rf,
            norm_factor: 2.0,
            ..Default::default()
        });
        let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();
        let net = load_embedded_boundary_net()
            .unwrap_or_else(|_| crate::nn::boundary_net::synthetic_boundary_net());

        let out = predict_tile_boundaries(&tg, &calib, &net, None);
        let plus = out.plus.expect("expected active Plus predictions");
        assert_eq!(plus.start, 19_000);
        assert_eq!(plus.end, 46_000);
        assert_eq!(plus.p_tss_coarse.len(), 2_700);
        assert_eq!(plus.state_probs_coarse.len(), 2_700);
        for b in 0..plus.p_tss_coarse.len() {
            assert!(plus.p_tss_coarse[b].is_finite());
            let sum: f32 = plus.state_probs_coarse[b].iter().sum();
            assert!((sum - 1.0).abs() < 1e-4);
        }
        for &(p, pr) in &plus.refined_tss {
            assert!(pr >= BOUNDARY_PEAK_THRESHOLD);
            assert!((19_000..46_000).contains(&p));
        }
    }

    #[test]
    fn locus_partitioning_unstranded_attachment_and_fusion_splitting() {
        let mut chrom_reg = ChromRegistry::new();
        let chr1 = chrom_reg.get_or_insert("chr1", 50_000);
        let mut store = SketchStore::new(2, 0).unwrap();
        store.register_chrom_lengths(&chrom_reg);

        // Sample 0 (Rf):
        // - Plus gene A+B bridged by low unspliced readthrough: [1000, 2000) cov=10, [2000, 2200) cov=1, [2200, 3200) cov=10
        // - Plus spliced gene C [5000, 6000) with junction (5200, 5800)
        // - Minus gene D [8000, 9500)
        let mut s0 = RnaTileBuilder::new(0);
        for _ in 0..10 {
            s0.ingest_read(&make_read(
                chr1,
                1000,
                2000,
                vec![(1000, 2000)],
                vec![],
                RawOrient::R1Rev,
                1,
            ));
            s0.ingest_read(&make_read(
                chr1,
                2200,
                3200,
                vec![(2200, 3200)],
                vec![],
                RawOrient::R1Rev,
                1,
            ));
        }
        s0.ingest_read(&make_read(
            chr1,
            1990,
            2210,
            vec![(1990, 2210)],
            vec![],
            RawOrient::R1Rev,
            1,
        ));
        s0.ingest_read(&make_read(
            chr1,
            5000,
            6000,
            vec![(5000, 5200), (5800, 6000)],
            vec![(5200, 5800)],
            RawOrient::R1Rev,
            1,
        ));
        // - Minus gene D1+D2 bridged by low readthrough: [8000, 8700) cov=10, [8700, 8800) cov=0.5 (nh=2), [8800, 9500) cov=10
        for _ in 0..10 {
            s0.ingest_read(&make_read(
                chr1,
                8000,
                8700,
                vec![(8000, 8700)],
                vec![],
                RawOrient::R1Fwd,
                1,
            ));
            s0.ingest_read(&make_read(
                chr1,
                8800,
                9500,
                vec![(8800, 9500)],
                vec![],
                RawOrient::R1Fwd,
                1,
            ));
        }
        s0.ingest_read(&make_read(
            chr1,
            8690,
            8810,
            vec![(8690, 8810)],
            vec![],
            RawOrient::R1Fwd,
            2,
        ));
        s0.finish_into_store(&mut store).unwrap();

        // Sample 1 (Unstranded):
        // - Reads overlapping Plus gene C [5050, 5150) -> should attach to Plus
        // - Isolated unstranded locus [12000, 12500) -> stays Strand::Unstranded
        let mut s1 = RnaTileBuilder::new(1);
        s1.ingest_read(&make_read(
            chr1,
            5050,
            5150,
            vec![(5050, 5150)],
            vec![],
            RawOrient::R1Fwd,
            1,
        ));
        s1.ingest_read(&make_read(
            chr1,
            12000,
            12500,
            vec![(12000, 12500)],
            vec![],
            RawOrient::R1Fwd,
            1,
        ));
        s1.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            strand_mode: StrandMode::Rf,
            norm_factor: 1.0,
            ..Default::default()
        });
        calib.rna.push(RnaCalibration {
            strand_mode: StrandMode::Unstranded,
            norm_factor: 1.0,
            ..Default::default()
        });
        let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();

        // Construct boundary predictions:
        // - TES at 2000 (0.9) + TSS at 2200 (0.9) on Plus (valley at [2000, 2200) has cov=1 < 0.25 * 10)
        // - False p_split = 0.9 at 5500 inside Plus junction (5200, 5800) -> MUST NOT split!
        // - Direct p_split = 0.9 at 8750 on Minus unspliced locus [8000, 9500) -> MUST split!
        let plus_preds = BoundaryStrandPreds {
            strand: Strand::Plus,
            start: 0,
            end: 15_000,
            bin_size: 10,
            p_tss_coarse: vec![0.0; 1500],
            p_tes_coarse: vec![0.0; 1500],
            p_ttz_coarse: vec![0.0; 1500],
            p_split_coarse: vec![0.0; 1500],
            state_probs_coarse: vec![[1.0, 0.0, 0.0, 0.0]; 1500],
            refined_tss: vec![(2200, 0.9)],
            refined_tes: vec![(2000, 0.9)],
            refined_split: vec![(5500, 0.9)], // inside junction (5200, 5800)
        };
        let minus_preds = BoundaryStrandPreds {
            strand: Strand::Minus,
            start: 0,
            end: 15_000,
            bin_size: 10,
            p_tss_coarse: vec![0.0; 1500],
            p_tes_coarse: vec![0.0; 1500],
            p_ttz_coarse: vec![0.0; 1500],
            p_split_coarse: vec![0.0; 1500],
            state_probs_coarse: vec![[1.0, 0.0, 0.0, 0.0]; 1500],
            refined_tss: vec![(8700, 0.85)],
            refined_tes: vec![(8800, 0.85)],
            refined_split: vec![(8750, 0.9)],
        };
        let mut boundary = BoundaryOutput {
            plus: Some(plus_preds),
            minus: Some(minus_preds),
            ..Default::default()
        };

        let loci = partition_and_split_loci_mut(&tg, &calib, &mut boundary);
        // Expected:
        // - Plus [1000, ~2100) & [~2100, 3200) (split in valley between 2000 and 2200)
        // - Plus [5000, 6000) (unsplit despite refined_split at 5500 because junction spans 5200..5800)
        // - Minus [8000, 8750) & [8750, 9500)
        // - Unstranded [12000, 12500)
        assert_eq!(loci.len(), 6, "got loci: {loci:?}");
        assert_eq!(loci[0].start, 1000);
        assert!(loci[0].end > 2000 && loci[0].end < 2200);
        assert_eq!(loci[0].strand, Strand::Plus);
        assert_eq!(loci[1].start, loci[0].end);
        assert_eq!(loci[1].end, 3200);
        assert_eq!(loci[1].strand, Strand::Plus);

        assert_eq!(
            loci[2],
            PartitionedLocus {
                chrom_id: chr1,
                start: 5000,
                end: 6000,
                strand: Strand::Plus,
            }
        );
        assert_eq!(
            loci[3],
            PartitionedLocus {
                chrom_id: chr1,
                start: 8000,
                end: 8750,
                strand: Strand::Minus,
            }
        );
        assert_eq!(
            loci[4],
            PartitionedLocus {
                chrom_id: chr1,
                start: 8750,
                end: 9500,
                strand: Strand::Minus,
            }
        );
        assert_eq!(
            loci[5],
            PartitionedLocus {
                chrom_id: chr1,
                start: 12000,
                end: 12500,
                strand: Strand::Unstranded,
            }
        );
    }

    #[test]
    fn nascent_hsmm_decodes_and_classifies_tus() {
        let mut chrom_reg = ChromRegistry::new();
        let chr1 = chrom_reg.get_or_insert("chr1", 50_000);
        let mut store = SketchStore::new(0, 1).unwrap();
        store.register_chrom_lengths(&chrom_reg);

        let mut nasc = NascentTileBuilder::new(0);
        // Plus gene TU at [5000, 6000): pause [5000, 5200) = 10.0, body [5200, 6000) = 2.0
        nasc.ingest_nascent_track_interval(chr1, Strand::Plus, 5000, 5200, 10.0);
        nasc.ingest_nascent_track_interval(chr1, Strand::Plus, 5200, 6000, 2.0);
        // Divergent PROMPT on Minus at [4300, 4800) (TSS at 4800, 200 bp upstream of Plus TSS 5000)
        nasc.ingest_nascent_track_interval(chr1, Strand::Minus, 4300, 4800, 3.0);
        // Bidirectional eRNA pair at [20000, 20500) Minus & [20700, 21200) Plus
        nasc.ingest_nascent_track_interval(chr1, Strand::Minus, 20_000, 20_500, 4.0);
        nasc.ingest_nascent_track_interval(chr1, Strand::Plus, 20_700, 21_200, 4.0);
        nasc.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.nascent.push(NascentCalibration {
            sample_name: "n0".into(),
            polarity: NascentPolarity::PairedTrack,
            resolution: NascentResolution::FragmentBody,
            noise_floor: 0.05,
            active_uq_norm: 2.0,
            total_signal: 5000.0,
        });
        let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();

        let mut plus_states = vec![[0.95, 0.02, 0.02, 0.01]; 2500];
        let mut plus_tss = vec![0.0_f32; 2500];
        let mut plus_ttz = vec![0.0_f32; 2500];
        // [5000, 5200) -> bins 500..520 PauseInitiation; [5200, 6000) -> bins 520..600 ElongatingBody
        plus_tss[500] = 0.9;
        for slot in &mut plus_states[500..520] {
            *slot = [0.02, 0.90, 0.06, 0.02];
        }
        for slot in &mut plus_states[520..600] {
            *slot = [0.02, 0.04, 0.92, 0.02];
        }
        plus_ttz[600] = 0.85;
        // [20700, 21200) -> bins 2070..2120 UnstableDivergentTu
        plus_tss[2070] = 0.85;
        for slot in &mut plus_states[2070..2120] {
            *slot = [0.02, 0.04, 0.04, 0.90];
        }

        let mut minus_states = vec![[0.95, 0.02, 0.02, 0.01]; 2500];
        let mut minus_tss = vec![0.0_f32; 2500];
        let minus_ttz = vec![0.0_f32; 2500];
        // [4300, 4800) -> bins 430..480 UnstableDivergentTu
        minus_tss[479] = 0.85;
        for slot in &mut minus_states[430..480] {
            *slot = [0.02, 0.04, 0.04, 0.90];
        }
        // [20000, 20500) -> bins 2000..2050 UnstableDivergentTu
        minus_tss[2049] = 0.85;
        for slot in &mut minus_states[2000..2050] {
            *slot = [0.02, 0.04, 0.04, 0.90];
        }

        let boundary = BoundaryOutput {
            plus: Some(BoundaryStrandPreds {
                strand: Strand::Plus,
                start: 0,
                end: 25_000,
                bin_size: 10,
                p_tss_coarse: plus_tss,
                p_tes_coarse: vec![0.0; 2500],
                p_ttz_coarse: plus_ttz,
                p_split_coarse: vec![0.0; 2500],
                state_probs_coarse: plus_states,
                refined_tss: Vec::new(),
                refined_tes: Vec::new(),
                refined_split: Vec::new(),
            }),
            minus: Some(BoundaryStrandPreds {
                strand: Strand::Minus,
                start: 0,
                end: 25_000,
                bin_size: 10,
                p_tss_coarse: minus_tss,
                p_tes_coarse: vec![0.0; 2500],
                p_ttz_coarse: minus_ttz,
                p_split_coarse: vec![0.0; 2500],
                state_probs_coarse: minus_states,
                refined_tss: Vec::new(),
                refined_tes: Vec::new(),
                refined_split: Vec::new(),
            }),
            ..Default::default()
        };

        // 1) Nascent-only mode (N=0): [20000, 20500) and [20700, 21200) are BidirectionalErna
        let tus_n0 = decode_nascent_tus(&tg, &calib, &boundary);
        assert_eq!(tus_n0.len(), 4, "got TUs: {tus_n0:?}");
        let erna_minus = tus_n0.iter().find(|t| t.start == 20_000).unwrap();
        let erna_plus = tus_n0.iter().find(|t| t.start == 20_700).unwrap();
        assert_eq!(erna_minus.tu_class, TuClass::BidirectionalErna);
        assert_eq!(erna_plus.tu_class, TuClass::BidirectionalErna);

        let gene_tu = tus_n0.iter().find(|t| t.start == 5000).unwrap();
        assert!(
            gene_tu.pause_index > 3.0,
            "expected pause_index > 3, got {}",
            gene_tu.pause_index
        );
        assert_eq!(gene_tu.ttz_end, Some(6010));
        assert_eq!(gene_tu.samples_active, 1);

        // 2) Joint mode with mature gene at [5000, 6000) Plus:
        //    [4300, 4800) Minus becomes DivergentPrompt paired with CONF.G1!
        let mut calib_joint = calib.clone();
        calib_joint.rna.push(RnaCalibration::default());
        let mature = vec![MatureGeneRef {
            gene_id: Some("CONF.G1".into()),
            chrom_id: chr1,
            start: 5000,
            end: 6000,
            strand: Strand::Plus,
            tss: 5000,
        }];
        let tus_joint = decode_nascent_tus_with_mature(&tg, &calib_joint, &boundary, &mature);
        let prompt = tus_joint.iter().find(|t| t.start == 4300).unwrap();
        assert_eq!(prompt.tu_class, TuClass::DivergentPrompt);
        assert_eq!(prompt.paired_gene_id.as_deref(), Some("CONF.G1"));
        let paired_gene_tu = tus_joint.iter().find(|t| t.start == 5000).unwrap();
        assert_eq!(paired_gene_tu.tu_class, TuClass::NascentTu);
        assert_eq!(paired_gene_tu.paired_gene_id.as_deref(), Some("CONF.G1"));
    }

    #[test]
    fn minus_strand_and_nascent_only_feature_symmetry() {
        let mut chrom_reg = ChromRegistry::new();
        let chr1 = chrom_reg.get_or_insert("chr1", 10_000);
        let mut store = SketchStore::new(0, 1).unwrap();
        store.register_chrom_lengths(&chrom_reg);

        // Minus-strand gene from 7000 (TSS) down to 5000 (TES):
        // pause peak at [6900, 7000) = 10.0, elongation body [5000, 6900) = 1.0
        let mut nasc = NascentTileBuilder::new(0);
        nasc.ingest_nascent_track_interval(chr1, Strand::Minus, 6900, 7000, 10.0);
        nasc.ingest_nascent_track_interval(chr1, Strand::Minus, 5000, 6900, 1.0);
        nasc.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.nascent.push(NascentCalibration {
            sample_name: "n0".into(),
            polarity: NascentPolarity::PairedTrack,
            resolution: NascentResolution::FragmentBody,
            noise_floor: 0.05,
            active_uq_norm: 2.0,
            total_signal: 1000.0,
        });
        let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();

        let reg_start = 4000;
        let reg_end = 8000;
        let n_bins = ((reg_end - reg_start) / COARSE_BIN_SIZE) as usize;
        let feats = extract_coarse_features(&tg, reg_start, reg_end, Strand::Minus, &calib);

        // N == 0: RNA channels 1..=8 and Ch 14 (has_rna) are strictly 0.0
        let b_pause = (6990 - reg_start) as usize / 10;
        for c in 0..8 {
            assert_eq!(feats[c * n_bins + b_pause], 0.0);
        }
        assert_eq!(feats[13 * n_bins + b_pause], 0.0);
        assert_eq!(feats[14 * n_bins + b_pause], 1.0);
        assert_eq!(feats[15 * n_bins + b_pause], 0.0); // FragmentBody

        // At 6990 (TSS of minus strand), local_pause_contrast compares [6900..7000) vs [5000..6900) -> positive!
        let expected_pause = ((5.0_f64 + 0.05) / (0.5_f64 + 0.05)).ln() as f32;
        assert!(
            (feats[11 * n_bins + b_pause] - expected_pause).abs() < 1e-4,
            "minus pause contrast: got {}, expected {}",
            feats[11 * n_bins + b_pause],
            expected_pause
        );

        // At 4990 (immediately 3' of TES 5000 on minus strand), termination_contrast compares [5000..6000) vs [4000..5000) -> ln(11.0)!
        let b_tes_out = (4990 - reg_start) as usize / 10;
        let expected_term = ((0.5_f64 + 0.05) / 0.05_f64).ln() as f32;
        assert!(
            (feats[12 * n_bins + b_tes_out] - expected_term).abs() < 1e-4,
            "minus term contrast: got {}, expected {}",
            feats[12 * n_bins + b_tes_out],
            expected_term
        );

        // Reversing along time puts TSS at index n_bins - 1 - b_pause
        let rev = reverse_features_time_axis(&feats, n_bins);
        assert_eq!(
            rev[11 * n_bins + (n_bins - 1 - b_pause)],
            feats[11 * n_bins + b_pause]
        );
    }

    #[test]
    fn embedded_net_does_not_split_synthetic_multi_exon_gene() {
        let mut chrom_reg = ChromRegistry::new();
        let chr1 = chrom_reg.get_or_insert("chr1", 50_000);
        let mut store = SketchStore::new(1, 0).unwrap();
        store.register_chrom_lengths(&chrom_reg);

        let mut rna = RnaTileBuilder::new(0);
        let e1_s = 10_000u32;
        let e1_e = 10_300u32;
        let e2_s = 11_500u32;
        let e2_e = 12_000u32;
        let depth = 30usize;
        for _ in 0..depth {
            rna.ingest_read(&make_read(
                chr1,
                e1_e - 40,
                e2_s + 40,
                vec![(e1_e - 40, e1_e), (e2_s, e2_s + 40)],
                vec![(e1_e, e2_s)],
                RawOrient::R1Rev,
                1,
            ));
        }
        for i in 0..depth {
            let off1 = (i as u32 * 11) % (e1_e - e1_s - 60);
            rna.ingest_read(&make_read(
                chr1,
                e1_s + off1,
                e1_s + off1 + 60,
                vec![(e1_s + off1, e1_s + off1 + 60)],
                vec![],
                RawOrient::R1Rev,
                1,
            ));
            let off2 = (i as u32 * 13) % (e2_e - e2_s - 60);
            rna.ingest_read(&make_read(
                chr1,
                e2_s + off2,
                e2_s + off2 + 60,
                vec![(e2_s + off2, e2_s + off2 + 60)],
                vec![],
                RawOrient::R2Fwd,
                1,
            ));
        }
        rna.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            strand_mode: StrandMode::Rf,
            norm_factor: 15.0,
            mu_bg: 0.05,
            ..Default::default()
        });
        let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();
        let net = load_embedded_boundary_net()
            .unwrap_or_else(|_| crate::nn::boundary_net::synthetic_boundary_net());
        let mut boundary = predict_tile_boundaries(&tg, &calib, &net, None);
        let loci = partition_and_split_loci_mut(&tg, &calib, &mut boundary);
        assert_eq!(loci.len(), 1, "expected 1 unsplit locus, got {loci:?}");
    }

    #[test]
    fn decode_nascent_tus_with_loci_and_spatial_index() {
        let mut chrom_reg = ChromRegistry::new();
        let chr1 = chrom_reg.get_or_insert("chr1", 50_000);
        let mut store = SketchStore::new(1, 1).unwrap();
        store.register_chrom_lengths(&chrom_reg);

        let mut rna = RnaTileBuilder::new(0);
        rna.ingest_read(&make_read(
            chr1,
            5000,
            6000,
            vec![(5000, 6000)],
            vec![],
            RawOrient::R1Rev,
            1,
        ));
        rna.finish_into_store(&mut store).unwrap();

        let mut nasc = NascentTileBuilder::new(0);
        nasc.ingest_nascent_track_interval(chr1, Strand::Plus, 5000, 6000, 5.0);
        nasc.ingest_nascent_track_interval(chr1, Strand::Minus, 4300, 4800, 4.0);
        nasc.ingest_nascent_track_interval(chr1, Strand::Minus, 5300, 5700, 4.0);
        nasc.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            strand_mode: StrandMode::Rf,
            norm_factor: 1.0,
            ..Default::default()
        });
        calib.nascent.push(NascentCalibration {
            sample_name: "n0".into(),
            polarity: NascentPolarity::PairedTrack,
            resolution: NascentResolution::FragmentBody,
            noise_floor: 0.05,
            active_uq_norm: 1.0,
            total_signal: 1000.0,
        });
        let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();

        let mut plus_states = vec![[0.95, 0.02, 0.02, 0.01]; 1000];
        for slot in &mut plus_states[500..600] {
            *slot = [0.02, 0.04, 0.92, 0.02];
        }
        let mut minus_states = vec![[0.95, 0.02, 0.02, 0.01]; 1000];
        for slot in &mut minus_states[430..480] {
            *slot = [0.02, 0.04, 0.04, 0.90];
        }
        for slot in &mut minus_states[530..570] {
            *slot = [0.02, 0.04, 0.04, 0.90];
        }
        let boundary = BoundaryOutput {
            plus: Some(BoundaryStrandPreds {
                strand: Strand::Plus,
                start: 0,
                end: 10_000,
                bin_size: 10,
                p_tss_coarse: vec![0.0; 1000],
                p_tes_coarse: vec![0.0; 1000],
                p_ttz_coarse: vec![0.0; 1000],
                p_split_coarse: vec![0.0; 1000],
                state_probs_coarse: plus_states,
                refined_tss: Vec::new(),
                refined_tes: Vec::new(),
                refined_split: Vec::new(),
            }),
            minus: Some(BoundaryStrandPreds {
                strand: Strand::Minus,
                start: 0,
                end: 10_000,
                bin_size: 10,
                p_tss_coarse: vec![0.0; 1000],
                p_tes_coarse: vec![0.0; 1000],
                p_ttz_coarse: vec![0.0; 1000],
                p_split_coarse: vec![0.0; 1000],
                state_probs_coarse: minus_states,
                refined_tss: Vec::new(),
                refined_tes: Vec::new(),
                refined_split: Vec::new(),
            }),
            ..Default::default()
        };

        let loci = partition_and_split_loci(&tg, &calib, &boundary);
        let tus_via_loci = decode_nascent_tus_with_loci(&tg, &calib, &boundary, &loci);
        let tus_direct = decode_nascent_tus(&tg, &calib, &boundary);
        assert_eq!(tus_via_loci, tus_direct);
        assert_eq!(tus_via_loci.len(), 3);
        assert_eq!(tus_via_loci[0].tu_class, TuClass::DivergentPrompt);
        assert_eq!(tus_via_loci[1].tu_class, TuClass::NascentTu);
        assert_eq!(tus_via_loci[2].tu_class, TuClass::AntisenseTu);
    }

    #[test]
    fn hsmm_recovers_paused_initiated_prompt_at_moderate_rate_while_rejecting_flat_noise() {
        let mut reg = ChromRegistry::new();
        let chr1 = reg.get_or_insert("chr1", 40_000);
        let mut store = SketchStore::new(1, 1).unwrap();
        store.register_chrom_lengths(&reg);

        // Mature Plus gene at [10_000, 15_000)
        let mut rna = RnaTileBuilder::new(0);
        for _ in 0..20 {
            rna.ingest_read(&make_read(
                chr1,
                10_000,
                15_000,
                vec![(10_000, 10_400), (14_600, 15_000)],
                vec![(10_400, 14_600)],
                RawOrient::R1Rev,
                1,
            ));
        }
        rna.finish_into_store(&mut store).unwrap();

        let mut nasc = NascentTileBuilder::new(0);
        // 1. Paused divergent PROMPT on Minus [9_300, 9_880):
        //    Pause peak [9_800, 9_860) with ~2.5/bin, body [9_300, 9_800) with ~0.22/bin
        //    -> overall mean_raw ~ 0.42 (< 0.63 * uq, but ~26x above noise_floor=0.016, pause_idx > 2.0)
        nasc.ingest_nascent_track_interval(chr1, Strand::Minus, 9_810, 9_850, 2.5);
        nasc.ingest_nascent_track_interval(chr1, Strand::Minus, 9_300, 9_810, 0.25);

        // 2. Flat unpaused diffuse readthrough noise on Minus [25_000, 25_600) at similar mean_raw ~ 0.35
        //    -> NO pause peak (pause_idx ~ 1.0, max_sig ~ 0.35, low p_tss) -> MUST stay rejected!
        nasc.ingest_nascent_track_interval(chr1, Strand::Minus, 25_000, 25_600, 0.35);
        nasc.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            strand_mode: StrandMode::Rf,
            norm_factor: 1.0,
            ..Default::default()
        });
        calib.nascent.push(NascentCalibration {
            sample_name: "pro0".into(),
            polarity: NascentPolarity::PairedTrack,
            resolution: NascentResolution::SingleNt3Prime,
            noise_floor: 0.016,
            active_uq_norm: 1.0,
            total_signal: 5000.0,
        });
        let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();

        let n_bins = 3000;
        let mut minus_states = vec![[0.95, 0.02, 0.02, 0.01]; n_bins];
        let mut minus_tss = vec![0.02; n_bins];
        minus_states[930..988].fill([0.05, 0.15, 0.75, 0.05]);
        minus_tss[986] = 0.55;
        minus_states[2500..2560].fill([0.08, 0.02, 0.88, 0.02]);
        minus_tss[2559] = 0.05;

        let boundary = BoundaryOutput {
            plus: Some(BoundaryStrandPreds {
                strand: Strand::Plus,
                start: 0,
                end: 30_000,
                bin_size: 10,
                p_tss_coarse: vec![0.0; n_bins],
                p_tes_coarse: vec![0.0; n_bins],
                p_ttz_coarse: vec![0.0; n_bins],
                p_split_coarse: vec![0.0; n_bins],
                state_probs_coarse: vec![[0.98, 0.01, 0.005, 0.005]; n_bins],
                refined_tss: vec![(10_000, 0.95)],
                refined_tes: Vec::new(),
                refined_split: Vec::new(),
            }),
            minus: Some(BoundaryStrandPreds {
                strand: Strand::Minus,
                start: 0,
                end: 30_000,
                bin_size: 10,
                p_tss_coarse: minus_tss,
                p_tes_coarse: vec![0.0; n_bins],
                p_ttz_coarse: vec![0.0; n_bins],
                p_split_coarse: vec![0.0; n_bins],
                state_probs_coarse: minus_states,
                refined_tss: Vec::new(),
                refined_tes: Vec::new(),
                refined_split: Vec::new(),
            }),
            ..Default::default()
        };

        let loci = partition_and_split_loci(&tg, &calib, &boundary);
        let tus = decode_nascent_tus_with_loci(&tg, &calib, &boundary, &loci);
        assert_eq!(
            tus.len(),
            1,
            "expected only the paused initiated PROMPT to pass and flat noise to be rejected; got {tus:?}"
        );
        assert_eq!(tus[0].tu_class, TuClass::DivergentPrompt);
        assert!(tus[0].start >= 9_250 && tus[0].end <= 9_920);
    }

    #[test]
    fn single_exon_cond1_preserves_015_notch_and_missing_local_peaks() {
        let mut chrom_reg = ChromRegistry::new();
        let chr1 = chrom_reg.get_or_insert("chr1", 50_000);
        let mut store = SketchStore::new(1, 0).unwrap();
        store.register_chrom_lengths(&chrom_reg);

        let mut s0 = RnaTileBuilder::new(0);
        // Single-exon Plus lncRNA [1000, 3000) with a 0.15 * flank_min notch [1975, 2025) (cov=3 vs cov=20)
        for _ in 0..20 {
            s0.ingest_read(&make_read(
                chr1,
                1000,
                1975,
                vec![(1000, 1975)],
                vec![],
                RawOrient::R1Rev,
                1,
            ));
            s0.ingest_read(&make_read(
                chr1,
                2025,
                3000,
                vec![(2025, 3000)],
                vec![],
                RawOrient::R1Rev,
                1,
            ));
        }
        for _ in 0..3 {
            s0.ingest_read(&make_read(
                chr1,
                1965,
                2035,
                vec![(1965, 2035)],
                vec![],
                RawOrient::R1Rev,
                1,
            ));
        }
        // Single-exon Minus lncRNA [10_000, 12_000) with deep 0.05 * flank_min notch [10_975, 11_025)
        // (cov=1 vs cov=20) and p_split=0.90, but ONLY outer gene endpoints (TSS=12_000, TES=10_000)
        for _ in 0..20 {
            s0.ingest_read(&make_read(
                chr1,
                10_000,
                10_975,
                vec![(10_000, 10_975)],
                vec![],
                RawOrient::R1Fwd,
                1,
            ));
            s0.ingest_read(&make_read(
                chr1,
                11_025,
                12_000,
                vec![(11_025, 12_000)],
                vec![],
                RawOrient::R1Fwd,
                1,
            ));
        }
        s0.ingest_read(&make_read(
            chr1,
            10_965,
            11_035,
            vec![(10_965, 11_035)],
            vec![],
            RawOrient::R1Fwd,
            1,
        ));
        s0.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            strand_mode: StrandMode::Rf,
            norm_factor: 1.0,
            ..Default::default()
        });
        let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();

        let boundary = BoundaryOutput {
            plus: Some(BoundaryStrandPreds {
                strand: Strand::Plus,
                start: 0,
                end: 15_000,
                bin_size: 10,
                p_tss_coarse: vec![0.0; 1500],
                p_tes_coarse: vec![0.0; 1500],
                p_ttz_coarse: vec![0.0; 1500],
                p_split_coarse: vec![0.0; 1500],
                state_probs_coarse: vec![[1.0, 0.0, 0.0, 0.0]; 1500],
                refined_tss: vec![(1000, 0.95)],
                refined_tes: vec![(3000, 0.95)],
                refined_split: vec![(2000, 0.90)],
            }),
            minus: Some(BoundaryStrandPreds {
                strand: Strand::Minus,
                start: 0,
                end: 15_000,
                bin_size: 10,
                p_tss_coarse: vec![0.0; 1500],
                p_tes_coarse: vec![0.0; 1500],
                p_ttz_coarse: vec![0.0; 1500],
                p_split_coarse: vec![0.0; 1500],
                state_probs_coarse: vec![[1.0, 0.0, 0.0, 0.0]; 1500],
                refined_tss: vec![(12_000, 0.95)],
                refined_tes: vec![(10_000, 0.95)],
                refined_split: vec![(11_000, 0.90)],
            }),
            ..Default::default()
        };

        let loci = partition_and_split_loci(&tg, &calib, &boundary);
        assert_eq!(
            loci,
            vec![
                PartitionedLocus {
                    chrom_id: chr1,
                    start: 1000,
                    end: 3000,
                    strand: Strand::Plus,
                },
                PartitionedLocus {
                    chrom_id: chr1,
                    start: 10_000,
                    end: 12_000,
                    strand: Strand::Minus,
                },
            ],
            "both intact single-exon lncRNAs must remain unsplit: {loci:?}"
        );
    }

    #[test]
    fn ch7_activates_at_decoupled_floor_when_norm_is_large() {
        let mut chrom_reg = ChromRegistry::new();
        let chr1 = chrom_reg.get_or_insert("chr1", TILE_SIZE);
        let mut store = SketchStore::new(1, 0).unwrap();
        store.register_chrom_lengths(&chrom_reg);

        // Read depth 1.5 across [1000, 1100) (cov = 1.5: 1 primary nh=1 + 1 nh=2)
        // and depth 0.25 across [2000, 2100) (cov = 0.25 < 0.5 floor)
        let mut rna = RnaTileBuilder::new(0);
        rna.ingest_read(&make_read(
            chr1,
            1000,
            1100,
            vec![(1000, 1100)],
            vec![],
            RawOrient::R1Rev,
            1,
        ));
        rna.ingest_read(&make_read(
            chr1,
            1000,
            1100,
            vec![(1000, 1100)],
            vec![],
            RawOrient::R1Rev,
            2,
        ));
        rna.ingest_read(&make_read(
            chr1,
            2000,
            2100,
            vec![(2000, 2100)],
            vec![],
            RawOrient::R1Rev,
            4,
        ));
        rna.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            sample_name: "s0".into(),
            strand_mode: StrandMode::Rf,
            norm_factor: 100.0,
            mu_bg: 0.05,
            ..Default::default()
        });

        let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();
        let ext = BoundaryFeatureExtractor::new(&tg, Strand::Plus, &calib);

        // Coarse ch[7]
        let coarse = ext.extract_coarse(900, 2200);
        let n_bins = 130;
        let b_1000 = (1000 - 900) / 10;
        let b_2000 = (2000 - 900) / 10;
        assert!(
            (coarse[7 * n_bins + b_1000] - 1.0).abs() < 1e-6,
            "coarse ch[7] must activate at cov=1.5 > max(2*0.05, 0.5)=0.5 even when norm_s=100; got {}",
            coarse[7 * n_bins + b_1000]
        );
        assert_eq!(coarse[7 * n_bins + b_2000], 0.0);

        // Direct fine ch[7]
        let fine = ext.extract_fine_window(1050);
        assert!(
            (fine[7 * FINE_WINDOW_LEN + 256] - 1.0).abs() < 1e-6,
            "fine ch[7] must activate at cov=1.5 > 0.5; got {}",
            fine[7 * FINE_WINDOW_LEN + 256]
        );

        // Cached fine ch[7]
        let mut scratch = crate::boundary::features::FeatureScratch::default();
        let mut cache = crate::boundary::features::ClusterFineCache::default();
        ext.prepare_cluster_fine_cache(700, 2300, &mut scratch, &mut cache);
        let mut cached_fine = Vec::new();
        ext.extract_fine_window_from_cluster_into(1050, &cache, &mut scratch, &mut cached_fine);
        assert!(
            (cached_fine[7 * FINE_WINDOW_LEN + 256] - 1.0).abs() < 1e-6,
            "cached fine ch[7] must activate at cov=1.5 > 0.5; got {}",
            cached_fine[7 * FINE_WINDOW_LEN + 256]
        );
    }

    #[test]
    fn b8a_single_nt_coalesces_600bp_repeat_dropout_and_respects_tandem_and_opp_tss_vetoes() {
        let mut reg = ChromRegistry::new();
        let chr1 = reg.get_or_insert("chr1", 80_000);
        let mut store = SketchStore::new(0, 1).unwrap();
        store.register_chrom_lengths(&reg);

        let mut nasc = NascentTileBuilder::new(0);
        // 1. Plus PRO-seq gene [5_000, 8_000) with a 600-bp zero-signal internal repeat dropout [6_000, 6_600)
        //    and a 30-bp shifted TSS peak at 5_030 (testing ±50 bp pooled p_tss + 600-bp coalescing!)
        nasc.ingest_nascent_track_interval(chr1, Strand::Plus, 5_020, 5_070, 5.0);
        nasc.ingest_nascent_track_interval(chr1, Strand::Plus, 5_070, 6_000, 0.85);
        nasc.ingest_nascent_track_interval(chr1, Strand::Plus, 6_600, 8_000, 0.85);

        // 2. Tandem Plus PRO-seq genes [15_000, 16_000) & [16_600, 18_000) separated by 600-bp gap
        //    WITH tandem TTZ (at 16_100) + downstream TSS (at 16_620) -> MUST STAY SPLIT!
        nasc.ingest_nascent_track_interval(chr1, Strand::Plus, 15_020, 15_070, 5.0);
        nasc.ingest_nascent_track_interval(chr1, Strand::Plus, 15_070, 16_000, 0.90);
        nasc.ingest_nascent_track_interval(chr1, Strand::Plus, 16_620, 16_670, 5.0);
        nasc.ingest_nascent_track_interval(chr1, Strand::Plus, 16_670, 18_000, 0.90);

        // 3. Plus PRO-seq chunks [25_000, 26_000) & [26_600, 28_000) separated by 600-bp gap
        //    WITH opposite-strand TSS peak at 26_300 -> MUST STAY SPLIT!
        nasc.ingest_nascent_track_interval(chr1, Strand::Plus, 25_020, 25_070, 5.0);
        nasc.ingest_nascent_track_interval(chr1, Strand::Plus, 25_070, 26_000, 0.90);
        nasc.ingest_nascent_track_interval(chr1, Strand::Plus, 26_620, 26_670, 5.0);
        nasc.ingest_nascent_track_interval(chr1, Strand::Plus, 26_670, 28_000, 0.90);

        // 4. Compact 580-bp Minus PROMPT [34_300, 34_880) with state switch (Pause -> Unstable)
        //    at 34_700 (no internal TSS) and 30-bp offset TSS peak at 34_850 -> MUST stay intact!
        nasc.ingest_nascent_track_interval(chr1, Strand::Minus, 34_800, 34_860, 4.5);
        nasc.ingest_nascent_track_interval(chr1, Strand::Minus, 34_300, 34_800, 0.30);
        nasc.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.nascent.push(NascentCalibration {
            sample_name: "pro0".into(),
            polarity: NascentPolarity::PairedTrack,
            resolution: NascentResolution::SingleNt3Prime,
            noise_floor: 0.02,
            active_uq_norm: 1.0,
            total_signal: 5000.0,
        });
        let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();

        let n_bins = 4000;
        let mut p_states = vec![[0.95, 0.02, 0.02, 0.01]; n_bins];
        let mut p_tss = vec![0.02; n_bins];
        let mut p_ttz = vec![0.0; n_bins];

        // Gene 1 (repeat dropout)
        p_states[500..515].fill([0.03, 0.85, 0.10, 0.02]);
        p_states[515..600].fill([0.03, 0.04, 0.91, 0.02]);
        p_states[660..800].fill([0.03, 0.04, 0.91, 0.02]);
        p_tss[503] = 0.85; // 30-bp offset from bin 500!

        // Gene 2a & 2b (tandem TTZ + TSS)
        p_states[1500..1515].fill([0.03, 0.85, 0.10, 0.02]);
        p_states[1515..1600].fill([0.03, 0.04, 0.91, 0.02]);
        p_tss[1502] = 0.85;
        p_ttz[1610] = 0.80;
        p_states[1660..1675].fill([0.03, 0.85, 0.10, 0.02]);
        p_states[1675..1800].fill([0.03, 0.04, 0.91, 0.02]);
        p_tss[1662] = 0.85;

        // Gene 3a & 3b (opposite-strand TSS veto)
        p_states[2500..2515].fill([0.03, 0.85, 0.10, 0.02]);
        p_states[2515..2600].fill([0.03, 0.04, 0.91, 0.02]);
        p_tss[2502] = 0.85;
        p_states[2660..2675].fill([0.03, 0.85, 0.10, 0.02]);
        p_states[2675..2800].fill([0.03, 0.04, 0.91, 0.02]);
        p_tss[2662] = 0.85;

        let mut m_states = vec![[0.95, 0.02, 0.02, 0.01]; n_bins];
        let mut m_tss = vec![0.02; n_bins];
        // Opposite-strand TSS inside Gene 3 gap
        m_tss[2630] = 0.80;
        // PROMPT 4 with Pause -> Unstable internal transition at 34_700 (no internal TSS)
        m_states[3470..3488].fill([0.04, 0.84, 0.08, 0.04]);
        m_states[3430..3470].fill([0.04, 0.05, 0.06, 0.85]);
        m_tss[3485] = 0.75; // 30-bp offset inside Minus TSS 3488!

        let boundary = BoundaryOutput {
            plus: Some(BoundaryStrandPreds {
                strand: Strand::Plus,
                start: 0,
                end: 40_000,
                bin_size: 10,
                p_tss_coarse: p_tss,
                p_tes_coarse: vec![0.0; n_bins],
                p_ttz_coarse: p_ttz,
                p_split_coarse: vec![0.0; n_bins],
                state_probs_coarse: p_states,
                refined_tss: Vec::new(),
                refined_tes: Vec::new(),
                refined_split: Vec::new(),
            }),
            minus: Some(BoundaryStrandPreds {
                strand: Strand::Minus,
                start: 0,
                end: 40_000,
                bin_size: 10,
                p_tss_coarse: m_tss,
                p_tes_coarse: vec![0.0; n_bins],
                p_ttz_coarse: vec![0.0; n_bins],
                p_split_coarse: vec![0.0; n_bins],
                state_probs_coarse: m_states,
                refined_tss: Vec::new(),
                refined_tes: Vec::new(),
                refined_split: Vec::new(),
            }),
            ..Default::default()
        };

        let tus = decode_nascent_tus(&tg, &calib, &boundary);

        // 1. Repeat dropout coalesced into single intact [5_000, 8_000) gene body (classified NascentTu!)
        let g1: Vec<_> = tus
            .iter()
            .filter(|t| t.strand == Strand::Plus && t.start >= 4_950 && t.end <= 8_050)
            .collect();
        assert_eq!(
            g1.len(),
            1,
            "600-bp PRO-seq repeat dropout must coalesce into 1 intact TU; got {g1:?}"
        );
        assert_eq!((g1[0].start, g1[0].end), (5_000, 8_000));
        assert_eq!(g1[0].tu_class, TuClass::NascentTu);

        // 2. Tandem TTZ + TSS stays split into 2 TUs
        let g2: Vec<_> = tus
            .iter()
            .filter(|t| t.strand == Strand::Plus && t.start >= 14_950 && t.end <= 18_050)
            .collect();
        assert_eq!(
            g2.len(),
            2,
            "tandem TTZ + TSS across 600-bp gap must stay split; got {g2:?}"
        );

        // 3. Opposite-strand TSS veto stays split into 2 TUs
        let g3: Vec<_> = tus
            .iter()
            .filter(|t| t.strand == Strand::Plus && t.start >= 24_950 && t.end <= 28_050)
            .collect();
        assert_eq!(
            g3.len(),
            2,
            "opposite-strand TSS inside 600-bp gap must veto coalescing; got {g3:?}"
        );

        // 4. Compact 580-bp Minus PROMPT with Pause->Unstable switch & 30-bp offset TSS recovered intact
        let p4: Vec<_> = tus
            .iter()
            .filter(|t| t.strand == Strand::Minus && t.start >= 34_250 && t.end <= 34_920)
            .collect();
        assert_eq!(
            p4.len(),
            1,
            "compact PRO-seq PROMPT with Pause->Unstable transition must be recovered intact; got {p4:?}"
        );
        assert_eq!((p4[0].start, p4[0].end), (34_300, 34_880));
    }
}
