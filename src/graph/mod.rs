//! Junction/intron filtering, `-G` guide seeding, and Cohort `SpliceGraph` construction.

pub mod builder;
pub mod filters;
pub mod hybrid;

pub use builder::{
    build_splice_graph, build_splice_graph_from_projected, build_tile_group_splice_graphs,
    ProjectedStrandSignals,
};
pub use filters::{
    bins_10bp_mean, compute_overhang_entropy, filter_junctions, filter_junctions_with_context,
    filter_retained_introns, nb_loglik_core, rle_mean, rle_mean_and_cv,
    splice_dinucleotide_logodds, FilteredJunction, RetainedIntronCandidate,
};
pub use hybrid::{
    build_long_read_splice_graphs, fuse_long_reads_into_graph, fuse_long_reads_into_graphs,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sketch::{NascentTileBuilder, RnaTileBuilder, SketchStore};
    use crate::types::{
        AlignedRead, BoundaryOutput, BoundaryStrandPreds, ChromRegistry, CohortCalibration,
        EdgeKind, GuideTranscript, JunctionErrorModel, JunctionKey, JunctionStats,
        NascentCalibration, NascentPolarity, NascentResolution, RawOrient, RnaCalibration,
        SampleAffinityMatrix, Strand, StrandMode,
    };

    #[allow(clippy::too_many_arguments)]
    fn make_read(
        chrom_id: usize,
        blocks: Vec<(u32, u32)>,
        introns: Vec<(u32, u32)>,
        left_ovh: Vec<u16>,
        right_ovh: Vec<u16>,
        raw_orient: RawOrient,
        mismatches: u16,
        nh: u16,
    ) -> AlignedRead {
        let start = blocks.first().map(|b| b.0).unwrap_or(0);
        let end = blocks.last().map(|b| b.1).unwrap_or(0);
        AlignedRead {
            chrom_id,
            start,
            end,
            blocks: blocks.into_iter().collect(),
            introns: introns.into_iter().collect(),
            left_overhangs: left_ovh.into_iter().collect(),
            right_overhangs: right_ovh.into_iter().collect(),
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
            mismatches,
            ..Default::default()
        }
    }

    #[test]
    fn junction_filter_rejects_1read_error_and_retains_supported_or_guide() {
        let mut calib = CohortCalibration::default();
        let mut err = JunctionErrorModel {
            fpr_by_overhang: [0.25; 16],
            ..Default::default()
        };
        err.fpr_by_overhang[8..].fill(0.01);
        calib.rna.push(RnaCalibration {
            junction_error_model: err,
            ..Default::default()
        });

        let good_j = JunctionKey {
            donor: 200,
            acceptor: 800,
            strand: Strand::Plus,
        };
        let mut good_st = JunctionStats {
            unique_cnt: 5.0,
            read_count: 5,
            max_left_overhang: 12,
            max_right_overhang: 12,
            ..Default::default()
        };
        good_st.overhang_hist[4] = 5;

        let err_j = JunctionKey {
            donor: 250,
            acceptor: 750,
            strand: Strand::Plus,
        };
        let mut err_st = JunctionStats {
            unique_cnt: 1.0,
            read_count: 1,
            max_left_overhang: 2,
            max_right_overhang: 2,
            mismatch_sum: 2.0,
            ..Default::default()
        };
        err_st.overhang_hist[1] = 1;

        let guide_j = JunctionKey {
            donor: 300,
            acceptor: 700,
            strand: Strand::Plus,
        };
        let mut guide_st = JunctionStats {
            unique_cnt: 1.0,
            read_count: 1,
            max_left_overhang: 3,
            max_right_overhang: 3,
            ..Default::default()
        };
        guide_st.overhang_hist[1] = 1;

        let guides = vec![GuideTranscript {
            chrom_id: 0,
            start: 100,
            end: 900,
            strand: Strand::Plus,
            reference_id: "G1".into(),
            ref_gene_name: "GENE1".into(),
            exons: vec![(100, 300), (700, 900)],
            introns: vec![(300, 700)],
        }];

        let retained = filter_junctions(
            &[vec![
                (good_j, good_st),
                (err_j, err_st),
                (guide_j, guide_st),
            ]],
            &calib,
            None,
            0,
            100,
            900,
            &guides,
        );
        let keys: Vec<JunctionKey> = retained.iter().map(|r| r.key).collect();
        assert!(keys.contains(&good_j));
        assert!(!keys.contains(&err_j));
        assert!(keys.contains(&guide_j));
    }

    #[test]
    fn nascent_calibrated_intron_filter_separates_pre_mrna_from_retention() {
        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            sample_name: "s0".into(),
            mu_bg: 0.05,
            alpha_bg: 0.5,
            pre_mrna_ratio: 0.20,
            ..Default::default()
        });
        calib.nascent.push(NascentCalibration {
            sample_name: "n0".into(),
            noise_floor: 0.05,
            ..Default::default()
        });
        let mut aff = SampleAffinityMatrix::new(1, 1);
        aff.matched[0][0] = true;
        aff.beta_nasc[0][0] = 2.0;
        calib.affinity = aff;

        // Intron 1 (200..700): high nascent signal (10.0) => expected pre-mRNA = 2.0 * 10 + 0.05 = 20.05;
        // observed RNA intron cov = 21.0 => NOT retained (pure co-transcriptional pre-mRNA!).
        // Intron 2 (800..1300): low nascent signal (1.0) => expected pre-mRNA = 2.05;
        // observed RNA intron cov = 30.0 => RETAINED!
        let rna_cov = vec![
            (100, 200, 40.0),
            (200, 700, 21.0),
            (700, 800, 40.0),
            (800, 1300, 30.0),
            (1300, 1400, 40.0),
        ];
        let mut nasc_10bp = Vec::new();
        for b in (200..700).step_by(10) {
            nasc_10bp.push((b, 10.0));
        }
        for b in (800..1300).step_by(10) {
            nasc_10bp.push((b, 1.0));
        }

        let retained = filter_retained_introns(
            &[(200, 700), (800, 1300)],
            &[&rna_cov],
            &[&nasc_10bp],
            true,
            &[true],
            &calib,
            6,
        );
        assert_eq!(retained.len(), 1);
        assert_eq!((retained[0].donor, retained[0].acceptor), (800, 1300));
    }

    #[test]
    fn build_splice_graph_partitions_exons_and_maps_phased_subpaths() {
        let mut reg = ChromRegistry::new();
        let chr1 = reg.get_or_insert("chr1", 100_000);

        let mut store = SketchStore::new(1, 1).unwrap();
        store.register_chrom_lengths(&reg);

        let mut rna = RnaTileBuilder::new(0);
        for _ in 0..8 {
            let r = make_read(
                chr1,
                vec![(100, 200), (400, 500), (800, 900)],
                vec![(200, 400), (500, 800)],
                vec![15, 15],
                vec![15, 15],
                RawOrient::R1Rev,
                0,
                1,
            );
            rna.ingest_read_streaming(&r, &mut store).unwrap();
        }
        rna.finish_into_store(&mut store).unwrap();

        let mut nasc = NascentTileBuilder::new(0);
        nasc.ingest_nascent_track_intervals(chr1, Strand::Plus, &[(100, 350, 5.0)]);
        nasc.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            strand_mode: StrandMode::Rf,
            mu_bg: 0.05,
            ..Default::default()
        });
        calib.nascent.push(NascentCalibration {
            polarity: NascentPolarity::PairedTrack,
            resolution: NascentResolution::FragmentBody,
            noise_floor: 0.01,
            active_uq_norm: 1.0,
            ..Default::default()
        });
        calib.affinity = SampleAffinityMatrix::new(1, 1);
        calib.affinity.matched[0][0] = true;
        calib.affinity.beta_nasc[0][0] = 0.5;

        let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();
        let b_preds = BoundaryStrandPreds {
            strand: Strand::Plus,
            start: 0,
            end: 2000,
            bin_size: 10,
            p_tss_coarse: vec![0.0; 200],
            p_tes_coarse: vec![0.0; 200],
            p_ttz_coarse: vec![0.0; 200],
            p_split_coarse: vec![0.0; 200],
            state_probs_coarse: vec![[1.0, 0.0, 0.0, 0.0]; 200],
            refined_tss: vec![(100, 0.9)],
            refined_tes: vec![(900, 0.9)],
            refined_split: vec![],
        };
        let b_out = BoundaryOutput {
            plus: Some(b_preds),
            ..Default::default()
        };
        let graphs = build_tile_group_splice_graphs(&tg, &b_out, &[], &calib, None);
        assert_eq!(graphs.len(), 1);
        let g = &graphs[0];
        assert_eq!(g.exons.len(), 3);
        assert_eq!(
            g.exons.iter().map(|e| (e.start, e.end)).collect::<Vec<_>>(),
            vec![(100, 200), (400, 500), (800, 900)]
        );
        assert_eq!(g.phased_subpaths.len(), 1);
        assert_eq!(g.phased_subpaths[0].counts_per_sample, vec![8.0]);
        assert!(g.has_nascent_locus);
        assert!(g
            .edges
            .iter()
            .filter(|e| e.kind == EdgeKind::Splice)
            .all(|e| (e.junc_phasing_ratio - 1.0).abs() < 1e-4));
    }

    #[test]
    fn fasta_dinucleotide_logodds_plus_minus_and_none() {
        use crate::io::fasta::FastaStore;
        use std::io::Write;

        let tmp = tempfile::tempdir().unwrap();
        let fa_path = tmp.path().join("test.fa");
        let fai_path = tmp.path().join("test.fa.fai");

        // Build 60 bp contig:
        // [10..20) = GT......AG (Plus GT-AG)
        // [20..30) = GC......AG (Plus GC-AG)
        // [30..40) = AT......AC (Plus AT-AC)
        // [40..50) = CT......AC (Minus GT-AG -> revcomp(AC)=GT, revcomp(CT)=AG)
        // [50..60) = AA......AA (Non-canonical)
        let mut seq = vec![b'N'; 60];
        seq[10..12].copy_from_slice(b"GT");
        seq[18..20].copy_from_slice(b"AG");
        seq[20..22].copy_from_slice(b"GC");
        seq[28..30].copy_from_slice(b"AG");
        seq[30..32].copy_from_slice(b"AT");
        seq[38..40].copy_from_slice(b"AC");
        seq[40..42].copy_from_slice(b"CT");
        seq[48..50].copy_from_slice(b"AC");
        seq[50..52].copy_from_slice(b"AA");
        seq[58..60].copy_from_slice(b"AA");

        {
            let mut f = std::fs::File::create(&fa_path).unwrap();
            writeln!(f, ">chr1").unwrap();
            f.write_all(&seq).unwrap();
            writeln!(f).unwrap();
        }
        {
            let mut f = std::fs::File::create(&fai_path).unwrap();
            writeln!(f, "chr1\t60\t6\t60\t61").unwrap();
        }

        let store = FastaStore::open(&fa_path).unwrap();
        assert_eq!(
            splice_dinucleotide_logodds(None, 0, 10, 20, Strand::Plus),
            0.0
        );
        assert_eq!(
            splice_dinucleotide_logodds(Some(&store), 0, 10, 20, Strand::Plus),
            2.5
        );
        assert_eq!(
            splice_dinucleotide_logodds(Some(&store), 0, 20, 30, Strand::Plus),
            1.0
        );
        assert_eq!(
            splice_dinucleotide_logodds(Some(&store), 0, 30, 40, Strand::Plus),
            0.5
        );
        assert_eq!(
            splice_dinucleotide_logodds(Some(&store), 0, 40, 50, Strand::Minus),
            2.5
        );
        assert_eq!(
            splice_dinucleotide_logodds(Some(&store), 0, 50, 60, Strand::Plus),
            -3.5
        );
    }

    #[test]
    fn split_points_break_unspliced_bridge_but_not_spanning_intron() {
        let mut reg = ChromRegistry::new();
        let chr1 = reg.get_or_insert("chr1", 50_000);
        let mut store = SketchStore::new(1, 0).unwrap();
        store.register_chrom_lengths(&reg);

        let mut rna = RnaTileBuilder::new(0);
        // Unspliced contiguous gene 1 (100..500) + bridge (500..600) + gene 2 (600..1000)
        for p in (100..950).step_by(20) {
            let r = make_read(
                chr1,
                vec![(p, p + 60)],
                vec![],
                vec![],
                vec![],
                RawOrient::R1Rev,
                0,
                1,
            );
            rna.ingest_read_streaming(&r, &mut store).unwrap();
        }
        // Separate spliced gene (2000..3000) with intron (2200..2800)
        for _ in 0..5 {
            let r = make_read(
                chr1,
                vec![(2000, 2200), (2800, 3000)],
                vec![(2200, 2800)],
                vec![15],
                vec![15],
                RawOrient::R1Rev,
                0,
                1,
            );
            rna.ingest_read_streaming(&r, &mut store).unwrap();
        }
        rna.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            strand_mode: StrandMode::Rf,
            ..Default::default()
        });
        let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();

        // Split point 550 splits unspliced bridge, while 2500 (inside intron 2200..2800) must NOT split!
        let b_out = BoundaryOutput {
            split_points_plus: vec![550, 2500],
            ..Default::default()
        };
        let graphs = build_tile_group_splice_graphs(&tg, &b_out, &[], &calib, None);
        assert_eq!(graphs.len(), 3);
        assert_eq!((graphs[0].start, graphs[0].end), (100, 550));
        assert_eq!((graphs[1].start, graphs[1].end), (550, 1000));
        assert_eq!((graphs[2].start, graphs[2].end), (2000, 3000));
    }

    #[test]
    fn guide_5p_3p_coverage_dropoff_retains_exact_guide_bounds() {
        let mut reg = ChromRegistry::new();
        let chr1 = reg.get_or_insert("chr1", 50_000);
        let mut store = SketchStore::new(1, 0).unwrap();
        store.register_chrom_lengths(&reg);

        let mut rna = RnaTileBuilder::new(0);
        // Reads drop off 20 bp after TSS (10020) and 63 bp before TES (11937)
        for _ in 0..8 {
            let r = make_read(
                chr1,
                vec![(10_020, 10_300), (11_500, 11_937)],
                vec![(10_300, 11_500)],
                vec![20],
                vec![20],
                RawOrient::R1Rev,
                0,
                1,
            );
            rna.ingest_read_streaming(&r, &mut store).unwrap();
        }
        rna.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            strand_mode: StrandMode::Rf,
            ..Default::default()
        });
        let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();

        let guide = GuideTranscript {
            chrom_id: chr1,
            start: 10_000,
            end: 12_000,
            strand: Strand::Plus,
            reference_id: "REF_EXP".into(),
            ref_gene_name: "EXP_GENE".into(),
            exons: vec![(10_000, 10_300), (11_500, 12_000)],
            introns: vec![(10_300, 11_500)],
        };

        // Direct build_splice_graph with read-only bounds (10020, 11937) must still include REF_EXP
        let g = build_splice_graph(
            &tg,
            chr1,
            10_020,
            11_937,
            Strand::Plus,
            None,
            &[],
            &[guide],
            &calib,
            None,
        );
        assert_eq!(g.start, 10_000);
        assert_eq!(g.end, 12_000);
        assert_eq!(g.guide_transcripts.len(), 1);

        let cands = crate::flow::solve_nmf_flow(&g, &calib);
        assert_eq!(cands.len(), 1);
        assert_eq!(cands[0].start, 10_000);
        assert_eq!(cands[0].end, 12_000);
        assert_eq!(cands[0].exons, vec![(10_000, 10_300), (11_500, 12_000)]);
        assert_eq!(cands[0].reference_id.as_deref(), Some("REF_EXP"));
    }

    #[test]
    fn high_depth_prem_rna_inside_intron_with_internal_cuts_never_merges_exons() {
        let mut reg = ChromRegistry::new();
        let chr12 = reg.get_or_insert("chr12", 50_000);
        let mut store = SketchStore::new(1, 0).unwrap();
        store.register_chrom_lengths(&reg);

        let mut rna = RnaTileBuilder::new(0);
        // Simulate GAPDH-like 2,000x spliced exons [1000, 1200) and [1600, 1800)
        // with 0.4% (8x) pre-mRNA noise inside intron [1200, 1600) having cov_start/cov_end
        for _ in 0..500 {
            let r = make_read(
                chr12,
                vec![(1000, 1200), (1600, 1800)],
                vec![(1200, 1600)],
                vec![20],
                vec![20],
                RawOrient::R1Rev,
                0,
                1,
            );
            rna.ingest_read_streaming(&r, &mut store).unwrap();
        }
        // Pre-mRNA noise clusters inside intron [1200, 1600): [1200, 1280) and [1380, 1520)
        for _ in 0..4 {
            let r1 = make_read(
                chr12,
                vec![(1200, 1280)],
                vec![],
                vec![],
                vec![],
                RawOrient::R1Rev,
                0,
                1,
            );
            let r2 = make_read(
                chr12,
                vec![(1380, 1520)],
                vec![],
                vec![],
                vec![],
                RawOrient::R1Rev,
                0,
                1,
            );
            rna.ingest_read_streaming(&r1, &mut store).unwrap();
            rna.ingest_read_streaming(&r2, &mut store).unwrap();
        }
        rna.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            strand_mode: StrandMode::Rf,
            pre_mrna_ratio: 0.02,
            mu_bg: 0.05,
            ..Default::default()
        });
        let tg = store.materialize_tile_group(chr12, &[0], &calib).unwrap();

        // Add spurious BoundaryNet TSS/TES peaks inside the intron [1200, 1600)
        let b_preds = BoundaryStrandPreds {
            strand: Strand::Plus,
            start: 0,
            end: 2000,
            bin_size: 10,
            p_tss_coarse: vec![0.0; 200],
            p_tes_coarse: vec![0.0; 200],
            p_ttz_coarse: vec![0.0; 200],
            p_split_coarse: vec![0.0; 200],
            state_probs_coarse: vec![[1.0, 0.0, 0.0, 0.0]; 200],
            refined_tss: vec![(1000, 0.9), (1380, 0.6)],
            refined_tes: vec![(1280, 0.6), (1800, 0.9)],
            refined_split: vec![],
        };

        let g = build_splice_graph(
            &tg,
            chr12,
            1000,
            1800,
            Strand::Plus,
            Some(&b_preds),
            &[],
            &[],
            &calib,
            None,
        );

        assert_eq!(
            g.exons.len(),
            2,
            "intronic pre-mRNA fragments must not enter ExonNodes: {:?}",
            g.exons
        );
        assert!(
            !g.edges
                .iter()
                .any(|e| e.kind == EdgeKind::Contiguous || e.kind == EdgeKind::RetainedIntron),
            "must not emit Contiguous or RetainedIntron across un-retained intron"
        );

        let cands = crate::flow::solve_nmf_flow(&g, &calib);
        assert_eq!(cands.len(), 1);
        assert_eq!(cands[0].exons, vec![(1000, 1200), (1600, 1800)]);
        assert_eq!(cands[0].introns, vec![(1200, 1600)]);
    }

    #[test]
    fn internal_tes_guard_prevents_overhang_bump_truncation_while_keeping_real_apa() {
        let mut reg = ChromRegistry::new();
        let chr1 = reg.get_or_insert("chr1", 50_000);
        let mut store = SketchStore::new(1, 0).unwrap();
        store.register_chrom_lengths(&reg);

        let mut rna = RnaTileBuilder::new(0);
        // Spliced exon 1 [100, 300) -> intron [300, 600) -> exon 2 [600, 800)
        // Add 10 spliced reads ending at 640 (creating a 25x vs 15x bump at 640)
        for _ in 0..10 {
            let r = make_read(
                chr1,
                vec![(260, 300), (600, 640)],
                vec![(300, 600)],
                vec![40],
                vec![40],
                RawOrient::R1Rev,
                0,
                1,
            );
            rna.ingest_read_streaming(&r, &mut store).unwrap();
        }
        // Continuous exon coverage from 600 to 800 at 15x
        for _ in 0..15 {
            let r1 = make_read(
                chr1,
                vec![(100, 300)],
                vec![],
                vec![],
                vec![],
                RawOrient::R1Rev,
                0,
                1,
            );
            let r2 = make_read(
                chr1,
                vec![(600, 800)],
                vec![],
                vec![],
                vec![],
                RawOrient::R1Rev,
                0,
                1,
            );
            rna.ingest_read_streaming(&r1, &mut store).unwrap();
            rna.ingest_read_streaming(&r2, &mut store).unwrap();
        }
        rna.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            strand_mode: StrandMode::Rf,
            mu_bg: 0.05,
            ..Default::default()
        });
        let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();

        // Spurious overhang bump peak at 640 (cov 25 -> 15, ratio 0.60 > 0.45): must NOT split!
        let b_bump = BoundaryStrandPreds {
            strand: Strand::Plus,
            start: 0,
            end: 1000,
            bin_size: 10,
            p_tss_coarse: vec![0.0; 100],
            p_tes_coarse: vec![0.0; 100],
            p_ttz_coarse: vec![0.0; 100],
            p_split_coarse: vec![0.0; 100],
            state_probs_coarse: vec![[1.0, 0.0, 0.0, 0.0]; 100],
            refined_tss: vec![(100, 0.9)],
            refined_tes: vec![(640, 0.45), (800, 0.9)],
            refined_split: vec![],
        };
        let g = build_splice_graph(
            &tg,
            chr1,
            100,
            800,
            Strand::Plus,
            Some(&b_bump),
            &[],
            &[],
            &calib,
            None,
        );
        assert_eq!(
            g.exons.len(),
            2,
            "must not split continuous exon at 640: {:?}",
            g.exons
        );
        assert_eq!((g.exons[1].start, g.exons[1].end), (600, 800));
    }

    #[test]
    fn isolated_short_or_intronic_fragments_filtered_while_capped_or_long_kept() {
        let mut reg = ChromRegistry::new();
        let chr1 = reg.get_or_insert("chr1", 50_000);
        let mut store = SketchStore::new(1, 0).unwrap();
        store.register_chrom_lengths(&reg);

        let mut rna = RnaTileBuilder::new(0);
        // 1) Short 80 bp isolated fragment [1000, 1080) -> must get no SourceToExon/ExonToSink
        for _ in 0..5 {
            let r = make_read(
                chr1,
                vec![(1000, 1080)],
                vec![],
                vec![],
                vec![],
                RawOrient::R1Rev,
                0,
                1,
            );
            rna.ingest_read_streaming(&r, &mut store).unwrap();
        }
        // 2) Short 120 bp capped + polyA RNA [2000, 2120) -> must be kept!
        for _ in 0..5 {
            let r = make_read(
                chr1,
                vec![(2000, 2120)],
                vec![],
                vec![],
                vec![],
                RawOrient::R1Rev,
                0,
                1,
            );
            rna.ingest_read_streaming(&r, &mut store).unwrap();
        }
        // 3) Standard 250 bp single-exon [3000, 3250) -> must be kept!
        for _ in 0..5 {
            let r = make_read(
                chr1,
                vec![(3000, 3250)],
                vec![],
                vec![],
                vec![],
                RawOrient::R1Rev,
                0,
                1,
            );
            rna.ingest_read_streaming(&r, &mut store).unwrap();
        }
        rna.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            strand_mode: StrandMode::Rf,
            mu_bg: 0.05,
            ..Default::default()
        });
        let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();

        let g_short = build_splice_graph(
            &tg,
            chr1,
            1000,
            1080,
            Strand::Plus,
            None,
            &[],
            &[],
            &calib,
            None,
        );
        assert!(
            !g_short
                .edges
                .iter()
                .any(|e| matches!(e.kind, EdgeKind::SourceToExon | EdgeKind::ExonToSink)),
            "80 bp un-capped fragment must not emit single-exon Source/Sink loop"
        );

        let b_capped = BoundaryStrandPreds {
            strand: Strand::Plus,
            start: 1900,
            end: 2200,
            bin_size: 10,
            p_tss_coarse: vec![0.0; 30],
            p_tes_coarse: vec![0.0; 30],
            p_ttz_coarse: vec![0.0; 30],
            p_split_coarse: vec![0.0; 30],
            state_probs_coarse: vec![[1.0, 0.0, 0.0, 0.0]; 30],
            refined_tss: vec![(2000, 0.85)],
            refined_tes: vec![(2120, 0.85)],
            refined_split: vec![],
        };
        let g_capped = build_splice_graph(
            &tg,
            chr1,
            2000,
            2120,
            Strand::Plus,
            Some(&b_capped),
            &[],
            &[],
            &calib,
            None,
        );
        assert!(g_capped
            .edges
            .iter()
            .any(|e| e.kind == EdgeKind::SourceToExon));
        assert!(g_capped
            .edges
            .iter()
            .any(|e| e.kind == EdgeKind::ExonToSink));

        let g_long = build_splice_graph(
            &tg,
            chr1,
            3000,
            3250,
            Strand::Plus,
            None,
            &[],
            &[],
            &calib,
            None,
        );
        assert!(g_long
            .edges
            .iter()
            .any(|e| e.kind == EdgeKind::SourceToExon));
        assert!(g_long.edges.iter().any(|e| e.kind == EdgeKind::ExonToSink));
    }

    #[test]
    fn continuous_internal_exon_single_sample_dip_does_not_fragment_4exon_cohort() {
        let mut reg = ChromRegistry::new();
        let chr12 = reg.get_or_insert("chr12", 50_000);
        let mut store = SketchStore::new(2, 0).unwrap();
        store.register_chrom_lengths(&reg);

        // Sample 0: continuous 4-exon transcript at 20x across (100..300, 500..700, 900..1100, 1300..1500)
        let mut rna0 = RnaTileBuilder::new(0);
        for _ in 0..20 {
            let r = make_read(
                chr12,
                vec![(100, 300), (500, 700), (900, 1100), (1300, 1500)],
                vec![(300, 500), (700, 900), (1100, 1300)],
                vec![30, 30, 30],
                vec![30, 30, 30],
                RawOrient::R1Rev,
                0,
                1,
            );
            rna0.ingest_read_streaming(&r, &mut store).unwrap();
        }
        rna0.finish_into_store(&mut store).unwrap();

        // Sample 1: low-depth sample with 2 reads only on [580..700) (dipping to 0 on [500..580))
        let mut rna1 = RnaTileBuilder::new(1);
        for _ in 0..2 {
            let r = make_read(
                chr12,
                vec![(580, 700), (900, 1100)],
                vec![(700, 900)],
                vec![20],
                vec![20],
                RawOrient::R1Rev,
                0,
                1,
            );
            rna1.ingest_read_streaming(&r, &mut store).unwrap();
        }
        rna1.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        for _ in 0..2 {
            calib.rna.push(RnaCalibration {
                strand_mode: StrandMode::Rf,
                mu_bg: 1e-4,
                alpha_bg: 0.2,
                ..Default::default()
            });
        }
        let tg = store.materialize_tile_group(chr12, &[0], &calib).unwrap();

        // Weak internal BoundaryNet TSS peak at 580 (prob=0.35) must NOT cut [500, 700) when sample 0 is continuous!
        let b_preds = BoundaryStrandPreds {
            strand: Strand::Plus,
            start: 0,
            end: 2000,
            bin_size: 10,
            p_tss_coarse: vec![0.0; 200],
            p_tes_coarse: vec![0.0; 200],
            p_ttz_coarse: vec![0.0; 200],
            p_split_coarse: vec![0.0; 200],
            state_probs_coarse: vec![[1.0, 0.0, 0.0, 0.0]; 200],
            refined_tss: vec![(100, 0.9), (580, 0.35)],
            refined_tes: vec![(1500, 0.9)],
            refined_split: vec![],
        };

        let g = build_splice_graph(
            &tg,
            chr12,
            100,
            1500,
            Strand::Plus,
            Some(&b_preds),
            &[],
            &[],
            &calib,
            None,
        );
        assert_eq!(
            g.exons.len(),
            4,
            "continuous exon [500, 700) must not split on single-sample dip: {:?}",
            g.exons
        );
        assert_eq!((g.exons[1].start, g.exons[1].end), (500, 700));

        let cands = crate::flow::solve_nmf_flow(&g, &calib);
        assert_eq!(cands.len(), 1);
        assert_eq!(
            cands[0].exons,
            vec![(100, 300), (500, 700), (900, 1100), (1300, 1500)]
        );
    }

    #[test]
    fn noisy_internal_splice_read_ends_do_not_truncate_5exon_path() {
        let mut reg = ChromRegistry::new();
        let chr12 = reg.get_or_insert("chr12", 50_000);
        let mut store = SketchStore::new(1, 0).unwrap();
        store.register_chrom_lengths(&reg);

        let mut rna = RnaTileBuilder::new(0);
        // 5-exon Minus-strand gene: exons (100..250, 500..650, 900..1050, 1300..1450, 1700..1850)
        for _ in 0..30 {
            let r = make_read(
                chr12,
                vec![
                    (100, 250),
                    (500, 650),
                    (900, 1050),
                    (1300, 1450),
                    (1700, 1850),
                ],
                vec![(250, 500), (650, 900), (1050, 1300), (1450, 1700)],
                vec![25, 25, 25, 25],
                vec![25, 25, 25, 25],
                RawOrient::R1Fwd, // Minus strand under Rf
                0,
                1,
            );
            rna.ingest_read_streaming(&r, &mut store).unwrap();
        }
        // Add random internal fragment starts/ends within +-10 bp of internal splice sites (exon 3)
        for _ in 0..4 {
            let r = make_read(
                chr12,
                vec![(902, 1048)],
                vec![],
                vec![],
                vec![],
                RawOrient::R1Fwd,
                0,
                1,
            );
            rna.ingest_read_streaming(&r, &mut store).unwrap();
        }
        rna.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            strand_mode: StrandMode::Rf,
            mu_bg: 0.05,
            alpha_bg: 0.2,
            ..Default::default()
        });
        let tg = store.materialize_tile_group(chr12, &[0], &calib).unwrap();

        // Coarse predictions give p=0.25 around internal exons, while real TSS=1850 and TES=100 have 0.90
        let mut p_tss_c = vec![0.25; 200];
        let mut p_tes_c = vec![0.25; 200];
        p_tss_c[185] = 0.90;
        p_tes_c[10] = 0.90;
        let b_preds = BoundaryStrandPreds {
            strand: Strand::Minus,
            start: 0,
            end: 2000,
            bin_size: 10,
            p_tss_coarse: p_tss_c,
            p_tes_coarse: p_tes_c,
            p_ttz_coarse: vec![0.0; 200],
            p_split_coarse: vec![0.0; 200],
            state_probs_coarse: vec![[1.0, 0.0, 0.0, 0.0]; 200],
            refined_tss: vec![(1850, 0.90)],
            refined_tes: vec![(100, 0.90)],
            refined_split: vec![],
        };

        let g = build_splice_graph(
            &tg,
            chr12,
            100,
            1850,
            Strand::Minus,
            Some(&b_preds),
            &[],
            &[],
            &calib,
            None,
        );
        // Internal exons (indices 1, 2, 3) must NOT get SourceToExon / ExonToSink edges from p=0.25 + 4 read ends!
        for e in &g.edges {
            if e.kind == EdgeKind::SourceToExon {
                assert_eq!(e.to, 0, "unexpected internal SourceToExon at node {}", e.to);
            }
            if e.kind == EdgeKind::ExonToSink {
                assert_eq!(
                    e.from, 4,
                    "unexpected internal ExonToSink at node {}",
                    e.from
                );
            }
        }

        let cands = crate::flow::solve_nmf_flow(&g, &calib);
        assert_eq!(cands.len(), 1);
        assert_eq!(
            cands[0].exons,
            vec![
                (100, 250),
                (500, 650),
                (900, 1050),
                (1300, 1450),
                (1700, 1850)
            ]
        );
    }

    #[test]
    fn intact_constitutive_exon_with_minor_exitron_preserves_contiguous_and_spliced() {
        let mut reg = ChromRegistry::new();
        let chr12 = reg.get_or_insert("chr12", 50_000);
        let mut store = SketchStore::new(1, 0).unwrap();
        store.register_chrom_lengths(&reg);

        let mut rna = RnaTileBuilder::new(0);
        // Major intact 2-exon gene: exon 1 [100, 300), exon 2 [420, 656) at 60x
        for _ in 0..60 {
            let r = make_read(
                chr12,
                vec![(100, 300), (420, 656)],
                vec![(300, 420)],
                vec![30],
                vec![30],
                RawOrient::R1Rev,
                0,
                1,
            );
            rna.ingest_read_streaming(&r, &mut store).unwrap();
        }
        // Minor exitron isoform splicing [462, 579) inside exon 2 at 10x
        for _ in 0..10 {
            let r = make_read(
                chr12,
                vec![(100, 300), (420, 462), (579, 656)],
                vec![(300, 420), (462, 579)],
                vec![25, 25],
                vec![25, 25],
                RawOrient::R1Rev,
                0,
                1,
            );
            rna.ingest_read_streaming(&r, &mut store).unwrap();
        }
        rna.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            strand_mode: StrandMode::Rf,
            mu_bg: 0.05,
            alpha_bg: 0.2,
            ..Default::default()
        });
        let tg = store.materialize_tile_group(chr12, &[0], &calib).unwrap();

        let g = build_splice_graph(
            &tg,
            chr12,
            100,
            656,
            Strand::Plus,
            None,
            &[],
            &[],
            &calib,
            None,
        );
        assert!(
            g.exons.iter().any(|e| e.start == 462 && e.end == 579),
            "constitutive middle segment [462, 579) must be preserved as ExonNode: {:?}",
            g.exons
        );
        assert!(
            !g.edges.iter().any(|e| e.kind == EdgeKind::RetainedIntron),
            "contiguous exitron segment must not emit redundant RetainedIntron edge"
        );

        let cands = crate::flow::solve_nmf_flow(&g, &calib);
        let chains: Vec<Vec<(u32, u32)>> = cands.iter().map(|t| t.exons.clone()).collect();
        assert!(
            chains.contains(&vec![(100, 300), (420, 656)]),
            "expected intact constitutive exon isoform, got {chains:?}"
        );
        assert!(
            chains.contains(&vec![(100, 300), (420, 462), (579, 656)]),
            "expected minor exitron spliced isoform, got {chains:?}"
        );
    }

    #[test]
    fn noncanonical_cryptic_splice_inside_high_depth_exon_rejected_while_real_kept() {
        use crate::io::fasta::FastaStore;
        use std::io::Write;

        let tmp = tempfile::tempdir().unwrap();
        let fa_path = tmp.path().join("noncanon.fa");
        let fai_path = tmp.path().join("noncanon.fa.fai");
        let seq = vec![b'C'; 2_000]; // CC-CC => non-canonical (-3.5)
        {
            let mut f = std::fs::File::create(&fa_path).unwrap();
            writeln!(f, ">chr1").unwrap();
            f.write_all(&seq).unwrap();
            writeln!(f).unwrap();
        }
        {
            let mut f = std::fs::File::create(&fai_path).unwrap();
            writeln!(f, "chr1\t2000\t6\t2000\t2001").unwrap();
        }
        let fasta = FastaStore::open(&fa_path).unwrap();

        let mut calib = CohortCalibration::default();
        let mut err = JunctionErrorModel {
            fpr_by_overhang: [0.25; 16],
            ..Default::default()
        };
        err.fpr_by_overhang[8..].fill(0.01);
        for s in 0..4 {
            calib.rna.push(RnaCalibration {
                sample_name: format!("s{s}"),
                junction_error_model: err.clone(),
                ..Default::default()
            });
        }

        // 300x exon depth across N=4 samples
        let cov_300: Vec<(u32, u32, f32)> = vec![(0, 2_000, 300.0)];
        let cov_slices: Vec<&[(u32, u32, f32)]> = vec![&cov_300, &cov_300, &cov_300, &cov_300];

        let mk_stats = |cnt: u32| -> JunctionStats {
            let mut st = JunctionStats {
                unique_cnt: cnt as f32,
                read_count: cnt,
                max_left_overhang: 20,
                max_right_overhang: 20,
                ..Default::default()
            };
            st.overhang_hist[6] = cnt as u16;
            st
        };

        // (a) 3-read non-canonical (-3.5) across 2 samples (support 3.0 < max(5.0, 0.015*300)=5.0) -> REJECTED
        let cryptic_j = JunctionKey {
            donor: 200,
            acceptor: 800,
            strand: Strand::Plus,
        };
        // (b) 10-read non-canonical (-3.5) across 2 samples (support 10.0 >= 5.0) -> KEPT
        let real_noncanon_j = JunctionKey {
            donor: 900,
            acceptor: 1_200,
            strand: Strand::Plus,
        };
        // (c) Guide-seeded non-canonical intron with 2 reads -> KEPT (is_guide exempt)
        let guide_noncanon_j = JunctionKey {
            donor: 1_300,
            acceptor: 1_600,
            strand: Strand::Plus,
        };

        let juncs_per_sample = vec![
            vec![
                (cryptic_j, mk_stats(2)),
                (real_noncanon_j, mk_stats(5)),
                (guide_noncanon_j, mk_stats(2)),
            ],
            vec![(cryptic_j, mk_stats(1)), (real_noncanon_j, mk_stats(5))],
            vec![],
            vec![],
        ];
        let guides = vec![GuideTranscript {
            chrom_id: 0,
            start: 1_250,
            end: 1_700,
            strand: Strand::Plus,
            reference_id: "G1".into(),
            ref_gene_name: "G1".into(),
            exons: vec![(1_250, 1_300), (1_600, 1_700)],
            introns: vec![(1_300, 1_600)],
        }];

        let retained = filter_junctions_with_context(
            &juncs_per_sample,
            &calib,
            Some(&fasta),
            0,
            0,
            2_000,
            &guides,
            4,
            Some(&cov_slices),
        );
        let keys: Vec<JunctionKey> = retained.iter().map(|r| r.key).collect();
        assert!(
            !keys.contains(&cryptic_j),
            "3-read cryptic non-canonical splice inside 300x exon must be rejected, got {keys:?}"
        );
        assert!(
            keys.contains(&real_noncanon_j),
            "10-read supported non-canonical splice must be kept, got {keys:?}"
        );
        assert!(
            keys.contains(&guide_noncanon_j),
            "guide-seeded non-canonical splice must be kept, got {keys:?}"
        );
    }

    #[test]
    fn canonical_high_overhang_singleton_uses_locus_active_samples_not_cohort_n() {
        use crate::io::fasta::FastaStore;
        use std::io::Write;

        let tmp = tempfile::tempdir().unwrap();
        let fa_path = tmp.path().join("canon_singleton.fa");
        let fai_path = tmp.path().join("canon_singleton.fa.fai");
        let mut seq = vec![b'C'; 100_000];
        // j_short [1000, 6000): GT-AG (+2.5)
        seq[1000..1002].copy_from_slice(b"GT");
        seq[5998..6000].copy_from_slice(b"AG");
        // j_low_ov [7000, 9000): GT-AG (+2.5)
        seq[7000..7002].copy_from_slice(b"GT");
        seq[8998..9000].copy_from_slice(b"AG");
        // j_long [10_000, 90_000): GT-AG (+2.5), len = 80_000 > 50_000
        seq[10_000..10_002].copy_from_slice(b"GT");
        seq[89_998..90_000].copy_from_slice(b"AG");
        {
            let mut f = std::fs::File::create(&fa_path).unwrap();
            writeln!(f, ">chr1").unwrap();
            f.write_all(&seq).unwrap();
            writeln!(f).unwrap();
        }
        {
            let mut f = std::fs::File::create(&fai_path).unwrap();
            writeln!(f, "chr1\t100000\t6\t100000\t100001").unwrap();
        }
        let fasta = FastaStore::open(&fa_path).unwrap();

        let mut calib = CohortCalibration::default();
        let mut err = JunctionErrorModel {
            fpr_by_overhang: [0.25; 16],
            ..Default::default()
        };
        err.fpr_by_overhang[8..].fill(0.005);
        for s in 0..12 {
            calib.rna.push(RnaCalibration {
                sample_name: format!("s{s}"),
                junction_error_model: err.clone(),
                ..Default::default()
            });
        }

        let j_short = JunctionKey {
            donor: 1_000,
            acceptor: 6_000,
            strand: Strand::Plus,
        };
        let mut st_short = JunctionStats {
            unique_cnt: 1.0,
            read_count: 1,
            max_left_overhang: 20,
            max_right_overhang: 20,
            ..Default::default()
        };
        st_short.overhang_hist[6] = 1;

        let j_low_ov = JunctionKey {
            donor: 7_000,
            acceptor: 9_000,
            strand: Strand::Plus,
        };
        let mut st_low_ov = JunctionStats {
            unique_cnt: 1.0,
            read_count: 1,
            max_left_overhang: 6,
            max_right_overhang: 6,
            ..Default::default()
        };
        st_low_ov.overhang_hist[3] = 1;

        let j_long = JunctionKey {
            donor: 10_000,
            acceptor: 90_000,
            strand: Strand::Plus,
        };
        let mut st_long = st_short.clone();
        st_long.overhang_hist[6] = 1;

        let mut juncs_per_sample = vec![Vec::new(); 12];
        juncs_per_sample[0] = vec![
            (j_short, st_short),
            (j_low_ov, st_low_ov),
            (j_long, st_long),
        ];

        // When locus_active_samples = 1 in an N=12 cohort: j_short passes, j_low_ov & j_long rejected
        let retained_active1 = filter_junctions_with_context(
            &juncs_per_sample,
            &calib,
            Some(&fasta),
            0,
            0,
            100_000,
            &[],
            1,
            None,
        );
        let keys1: Vec<JunctionKey> = retained_active1.iter().map(|r| r.key).collect();
        assert!(
            keys1.contains(&j_short),
            "canonical GT-AG high-overhang singleton in 1 active sample must pass even in N=12 cohort, got {keys1:?}"
        );
        assert!(
            !keys1.contains(&j_low_ov),
            "low-overhang singleton must still receive -4.5 penalty and be rejected, got {keys1:?}"
        );
        assert!(
            !keys1.contains(&j_long),
            ">50kb canonical singleton must still receive -4.5 penalty and be rejected, got {keys1:?}"
        );

        // When locus_active_samples = 4: j_short also receives -4.5 penalty and is rejected
        let retained_active4 = filter_junctions_with_context(
            &juncs_per_sample,
            &calib,
            Some(&fasta),
            0,
            0,
            100_000,
            &[],
            4,
            None,
        );
        let keys4: Vec<JunctionKey> = retained_active4.iter().map(|r| r.key).collect();
        assert!(
            !keys4.contains(&j_short),
            "canonical singleton when locus_active_samples=4 must receive -4.5 penalty and be rejected, got {keys4:?}"
        );
    }

    #[test]
    fn sense_intronic_exon_with_boundary_support_uses_005_flank_while_noise_keeps_025() {
        use crate::types::{NascentTu, TuClass};

        let mut reg = ChromRegistry::new();
        let chr12 = reg.get_or_insert("chr12", 50_000);
        let mut store = SketchStore::new(1, 1).unwrap();
        store.register_chrom_lengths(&reg);

        let mut rna = RnaTileBuilder::new(0);
        // Host gene at 100x: exons [1000, 1300) and [3000, 3300), intron (1300, 3000)
        for _ in 0..100 {
            let r = make_read(
                chr12,
                vec![(1000, 1300), (3000, 3300)],
                vec![(1300, 3000)],
                vec![30],
                vec![30],
                RawOrient::R1Rev,
                0,
                1,
            );
            rna.ingest_read_streaming(&r, &mut store).unwrap();
        }
        // Intronic SE at 10x (0.10 * flank = 10x, between 0.05*100=5x and 0.25*100=25x): [1600, 2100)
        for _ in 0..10 {
            let r = make_read(
                chr12,
                vec![(1600, 2100)],
                vec![],
                vec![],
                vec![],
                RawOrient::R1Rev,
                0,
                1,
            );
            rna.ingest_read_streaming(&r, &mut store).unwrap();
        }
        rna.finish_into_store(&mut store).unwrap();

        let mut nasc = NascentTileBuilder::new(0);
        nasc.ingest_nascent_track_intervals(chr12, Strand::Plus, &[(1000, 3300, 2.0)]);
        nasc.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            strand_mode: StrandMode::Rf,
            pre_mrna_ratio: 0.01,
            mu_bg: 0.05,
            ..Default::default()
        });
        calib.nascent.push(NascentCalibration {
            polarity: NascentPolarity::PairedTrack,
            resolution: NascentResolution::FragmentBody,
            noise_floor: 0.05,
            active_uq_norm: 2.0,
            ..Default::default()
        });
        calib.affinity = SampleAffinityMatrix::new(1, 1);
        calib.affinity.matched[0][0] = true;
        calib.affinity.beta_nasc[0][0] = 0.5; // expected pre-mRNA inside intron = 0.5 * 2.0 + 0.05 = 1.05 -> 3*mu_pre = 3.15

        let tg = store.materialize_tile_group(chr12, &[0], &calib).unwrap();

        // 1. No boundary support (p_tss=0.05, p_tes=0.05) and no nascent TU -> 0.25 * flank = 25.0 > 10.0 -> DROPPED
        let mut p_tss_noise = vec![0.0; 400];
        let mut p_tes_noise = vec![0.0; 400];
        p_tss_noise[160] = 0.05;
        p_tes_noise[210] = 0.05;
        let b_noise = BoundaryStrandPreds {
            strand: Strand::Plus,
            start: 0,
            end: 4000,
            bin_size: 10,
            p_tss_coarse: p_tss_noise.clone(),
            p_tes_coarse: p_tes_noise.clone(),
            p_ttz_coarse: vec![0.0; 400],
            p_split_coarse: vec![0.0; 400],
            state_probs_coarse: vec![[1.0, 0.0, 0.0, 0.0]; 400],
            refined_tss: vec![(1000, 0.9)],
            refined_tes: vec![(3300, 0.9)],
            refined_split: vec![],
        };
        let g_noise = build_splice_graph(
            &tg,
            chr12,
            1000,
            3300,
            Strand::Plus,
            Some(&b_noise),
            &[],
            &[],
            &calib,
            None,
        );
        let c_noise = crate::flow::solve_nmf_flow(&g_noise, &calib);
        assert!(
            !c_noise.iter().any(|c| c.exons == vec![(1600, 2100)]),
            "intronic noise without boundary/nascent signal must be dropped under 0.25 * flank, got {c_noise:?}"
        );

        // 2. With boundary support (p_tss=0.50, p_tes=0.50) -> 0.05 * flank = 5.0 <= 10.0 -> SURVIVES
        let mut b_bound = b_noise.clone();
        b_bound.refined_tss.push((1600, 0.50));
        b_bound.refined_tes.push((2100, 0.50));
        let g_bound = build_splice_graph(
            &tg,
            chr12,
            1000,
            3300,
            Strand::Plus,
            Some(&b_bound),
            &[],
            &[],
            &calib,
            None,
        );
        let c_bound = crate::flow::solve_nmf_flow(&g_bound, &calib);
        assert!(
            c_bound.iter().any(|c| c.exons == vec![(1600, 2100)]),
            "10x intronic SE with boundary support (>=0.40) must survive under 0.05 * flank, got {c_bound:?}"
        );

        // 3. With low boundary support (0.05/0.05) BUT overlapping NascentTu -> SURVIVES
        let tu = NascentTu {
            chrom_id: chr12,
            start: 1550,
            end: 2150,
            strand: Strand::Plus,
            tu_class: TuClass::NascentTu,
            nascent_rate: 2.0,
            pause_index: 3.0,
            ttz_end: Some(2150),
            conf: 0.9,
            paired_gene_id: None,
            per_sample_rate: vec![2.0],
            per_sample_prob: vec![0.95],
            samples_active: 1,
            ..Default::default()
        };
        let g_nasc = build_splice_graph(
            &tg,
            chr12,
            1000,
            3300,
            Strand::Plus,
            Some(&b_noise),
            &[tu],
            &[],
            &calib,
            None,
        );
        let c_nasc = crate::flow::solve_nmf_flow(&g_nasc, &calib);
        assert!(
            c_nasc.iter().any(|c| c.exons == vec![(1600, 2100)]),
            "10x intronic SE overlapping NascentTu must survive under 0.05 * flank, got {c_nasc:?}"
        );
    }

    #[test]
    fn dominant_unspliced_exitron_preserves_continuous_exon_despite_high_cv() {
        let mut reg = ChromRegistry::new();
        let chr1 = reg.get_or_insert("chr1", 10_000);
        let mut store = SketchStore::new(1, 0).unwrap();
        store.register_chrom_lengths(&reg);

        let mut rna = RnaTileBuilder::new(0);
        // Continuous deep exon [1000, 3000) (~320x flanks) with a narrow partial dip in [1800, 1840)
        // (~10x) and full depth (~360x) in [1840, 1920), giving seg_mean ~ 243x (0.76x flank) and
        // seg_cv ~ 0.68 (> 0.60), plus a kept 2.5% exitron (1800, 1920).
        for rep in 0..80 {
            let off = (rep % 10) as u32;
            for pos in (1000..1800).step_by(20) {
                let r = make_read(
                    chr1,
                    vec![(pos + off, (pos + off + 80).min(1800))],
                    vec![],
                    vec![],
                    vec![],
                    RawOrient::R1Rev,
                    0,
                    1,
                );
                rna.ingest_read_streaming(&r, &mut store).unwrap();
            }
            for _ in 0..4 {
                let r = make_read(
                    chr1,
                    vec![(1840, 1920)],
                    vec![],
                    vec![],
                    vec![],
                    RawOrient::R1Rev,
                    0,
                    1,
                );
                rna.ingest_read_streaming(&r, &mut store).unwrap();
            }
            for pos in (1920..2920).step_by(20) {
                let r = make_read(
                    chr1,
                    vec![(pos + off, (pos + off + 80).min(3000))],
                    vec![],
                    vec![],
                    vec![],
                    RawOrient::R1Rev,
                    0,
                    1,
                );
                rna.ingest_read_streaming(&r, &mut store).unwrap();
            }
        }
        // Small bridge across [1800, 1840) (~20x vs ~300x flanks -> seg_cv ~ 0.72 > 0.60)
        for _ in 0..10 {
            let r = make_read(
                chr1,
                vec![(1780, 1860)],
                vec![],
                vec![],
                vec![],
                RawOrient::R1Rev,
                0,
                1,
            );
            rna.ingest_read_streaming(&r, &mut store).unwrap();
        }
        // 8 spliced exitron reads (1800, 1920) (~2.5% of ~320x flanks)
        for _ in 0..8 {
            let r = make_read(
                chr1,
                vec![(1760, 1800), (1920, 1960)],
                vec![(1800, 1920)],
                vec![25],
                vec![25],
                RawOrient::R1Rev,
                0,
                1,
            );
            rna.ingest_read_streaming(&r, &mut store).unwrap();
        }
        rna.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            strand_mode: StrandMode::Rf,
            mu_bg: 0.05,
            pre_mrna_ratio: 0.05,
            ..Default::default()
        });
        let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();
        let g = build_splice_graph(
            &tg,
            chr1,
            1000,
            3000,
            Strand::Plus,
            None,
            &[],
            &[],
            &calib,
            None,
        );
        assert!(
            g.exons.iter().any(|e| e.start == 1800 && e.end == 1920),
            "dominantly unspliced exitron interior [1800, 1920) must remain an ExonNode despite CV > 0.60, exons={:?}",
            g.exons.iter().map(|e| (e.start, e.end)).collect::<Vec<_>>()
        );

        // Regression test: in a 2-sample cohort where sample 0 strongly splices a real intron [1800, 2100)
        // (50x junction, 0x interior) and sample 1 has moderate retained pre-mRNA (15x interior, 0x junction),
        // the real intron must NOT be misclassified as a constitutive exitron.
        let mut store2 = SketchStore::new(2, 0).unwrap();
        store2.register_chrom_lengths(&reg);
        let mut rna0 = RnaTileBuilder::new(0);
        for _ in 0..50 {
            let r = make_read(
                chr1,
                vec![(1600, 1800), (2100, 2300)],
                vec![(1800, 2100)],
                vec![30],
                vec![30],
                RawOrient::R1Rev,
                0,
                1,
            );
            rna0.ingest_read_streaming(&r, &mut store2).unwrap();
        }
        rna0.finish_into_store(&mut store2).unwrap();
        let mut rna1 = RnaTileBuilder::new(1);
        for _ in 0..15 {
            let r = make_read(
                chr1,
                vec![(1600, 2300)],
                vec![],
                vec![],
                vec![],
                RawOrient::R1Rev,
                0,
                1,
            );
            rna1.ingest_read_streaming(&r, &mut store2).unwrap();
        }
        rna1.finish_into_store(&mut store2).unwrap();
        let mut calib2 = CohortCalibration::default();
        for _ in 0..2 {
            calib2.rna.push(RnaCalibration {
                strand_mode: StrandMode::Rf,
                mu_bg: 0.05,
                pre_mrna_ratio: 0.05,
                ..Default::default()
            });
        }
        let tg2 = store2.materialize_tile_group(chr1, &[0], &calib2).unwrap();
        let g2 = build_splice_graph(
            &tg2,
            chr1,
            1600,
            2300,
            Strand::Plus,
            None,
            &[],
            &[],
            &calib2,
            None,
        );
        assert!(
            g2.edges.iter().any(|e| e.kind == EdgeKind::Splice),
            "sample-specific real intron must preserve its Splice edge"
        );
        // Verify the unspliced clause specifically requires cohort-wide total_junc (not junc_s == 0):
        // note the uniform 0.55*flank/cv<=0.60 clause would still fire on flat 15x; test uneven (CV ~ 0.72) 15x pre-mRNA!
        let mut store3 = SketchStore::new(2, 0).unwrap();
        store3.register_chrom_lengths(&reg);
        let mut rna0b = RnaTileBuilder::new(0);
        for _ in 0..50 {
            let r = make_read(
                chr1,
                vec![(1600, 1800), (2100, 2300)],
                vec![(1800, 2100)],
                vec![30],
                vec![30],
                RawOrient::R1Rev,
                0,
                1,
            );
            rna0b.ingest_read_streaming(&r, &mut store3).unwrap();
        }
        rna0b.finish_into_store(&mut store3).unwrap();
        let mut rna1b = RnaTileBuilder::new(1);
        for _ in 0..24 {
            let r1 = make_read(
                chr1,
                vec![(1600, 1800)],
                vec![],
                vec![],
                vec![],
                RawOrient::R1Rev,
                0,
                1,
            );
            let r2 = make_read(
                chr1,
                vec![(2100, 2300)],
                vec![],
                vec![],
                vec![],
                RawOrient::R1Rev,
                0,
                1,
            );
            let r3 = make_read(
                chr1,
                vec![(1900, 2100)],
                vec![],
                vec![],
                vec![],
                RawOrient::R1Rev,
                0,
                1,
            );
            rna1b.ingest_read_streaming(&r1, &mut store3).unwrap();
            rna1b.ingest_read_streaming(&r2, &mut store3).unwrap();
            rna1b.ingest_read_streaming(&r3, &mut store3).unwrap();
        }
        for _ in 0..2 {
            let rb = make_read(
                chr1,
                vec![(1800, 1900)],
                vec![],
                vec![],
                vec![],
                RawOrient::R1Rev,
                0,
                1,
            );
            rna1b.ingest_read_streaming(&rb, &mut store3).unwrap();
        }
        rna1b.finish_into_store(&mut store3).unwrap();
        let tg3 = store3.materialize_tile_group(chr1, &[0], &calib2).unwrap();
        let g3 = build_splice_graph(
            &tg3,
            chr1,
            1600,
            2300,
            Strand::Plus,
            None,
            &[],
            &[],
            &calib2,
            None,
        );
        assert!(
            !g3.exons.iter().any(|e| e.start == 1800 && e.end == 2100),
            "uneven 16x total-RNA intron with 50x spliced support in sample 0 must NOT be turned into constitutive exitron, exons={:?}",
            g3.exons.iter().map(|e| (e.start, e.end)).collect::<Vec<_>>()
        );
    }

    #[test]
    fn narrow_mappability_dip_bridged_without_boundary_peak_and_split_with_peak() {
        let mut reg = ChromRegistry::new();
        let chr1 = reg.get_or_insert("chr1", 10_000);
        let mut store = SketchStore::new(1, 0).unwrap();
        store.register_chrom_lengths(&reg);

        let mut rna = RnaTileBuilder::new(0);
        // Two 20x continuous bodies [1000, 2000) and [2040, 3000) separated by a 40 bp zero-cov dip
        for _ in 0..10 {
            for pos in (1000..=1920).step_by(40) {
                let r = make_read(
                    chr1,
                    vec![(pos, (pos + 80).min(2000))],
                    vec![],
                    vec![],
                    vec![],
                    RawOrient::R1Rev,
                    0,
                    1,
                );
                rna.ingest_read_streaming(&r, &mut store).unwrap();
            }
            for pos in (2040..=2920).step_by(40) {
                let r = make_read(
                    chr1,
                    vec![(pos, (pos + 80).min(3000))],
                    vec![],
                    vec![],
                    vec![],
                    RawOrient::R1Rev,
                    0,
                    1,
                );
                rna.ingest_read_streaming(&r, &mut store).unwrap();
            }
        }
        rna.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            strand_mode: StrandMode::Rf,
            mu_bg: 0.05,
            ..Default::default()
        });
        let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();

        // 1. No boundary peak near [2000, 2040) -> bridged into ONE single-exon locus [1000, 3000)
        let b_flat = BoundaryOutput {
            plus: Some(BoundaryStrandPreds {
                strand: Strand::Plus,
                start: 0,
                end: 4000,
                bin_size: 10,
                p_tss_coarse: vec![0.0; 400],
                p_tes_coarse: vec![0.0; 400],
                p_ttz_coarse: vec![0.0; 400],
                p_split_coarse: vec![0.0; 400],
                state_probs_coarse: vec![[1.0, 0.0, 0.0, 0.0]; 400],
                refined_tss: vec![(1000, 0.8)],
                refined_tes: vec![(3000, 0.8)],
                refined_split: vec![],
            }),
            ..Default::default()
        };
        let graphs_bridged = build_tile_group_splice_graphs(&tg, &b_flat, &[], &calib, None);
        assert_eq!(
            graphs_bridged.len(),
            1,
            "40 bp mappability dip inside 20x continuous body with no boundary peak must bridge into 1 locus, got {:?}",
            graphs_bridged.iter().map(|g| (g.start, g.end)).collect::<Vec<_>>()
        );
        assert_eq!(
            (graphs_bridged[0].start, graphs_bridged[0].end),
            (1000, 3000)
        );
        assert_eq!(graphs_bridged[0].exons.len(), 1);

        // 2. With a real TES peak (0.80) at 2000 -> MUST stay 2 distinct loci!
        let mut b_peak = b_flat.clone();
        b_peak.plus.as_mut().unwrap().refined_tes.push((2000, 0.80));
        let graphs_split = build_tile_group_splice_graphs(&tg, &b_peak, &[], &calib, None);
        assert_eq!(
            graphs_split.len(),
            2,
            "40 bp gap with TES boundary peak >= 0.35 must NOT merge distinct genes, got {:?}",
            graphs_split
                .iter()
                .map(|g| (g.start, g.end))
                .collect::<Vec<_>>()
        );
    }
}
