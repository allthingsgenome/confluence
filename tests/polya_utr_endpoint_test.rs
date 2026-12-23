use confluence::boundary::partition_and_split_loci_mut;
use confluence::flow::solve_nmf_flow;
use confluence::graph::{build_splice_graph, build_tile_group_splice_graphs};
use confluence::sketch::{RnaTileBuilder, SketchStore};
use confluence::types::{
    AlignedRead, BoundaryOutput, BoundaryStrandPreds, ChromRegistry, CohortCalibration,
    GuideTranscript, RawOrient, RnaCalibration, Strand, StrandMode,
};
use smallvec::smallvec;

fn make_read(
    chrom_id: usize,
    blocks: Vec<(u32, u32)>,
    introns: Vec<(u32, u32)>,
    raw_orient: RawOrient,
) -> AlignedRead {
    let start = blocks.first().map(|b| b.0).unwrap_or(0);
    let end = blocks.last().map(|b| b.1).unwrap_or(0);
    let n_i = introns.len();
    AlignedRead {
        chrom_id,
        start,
        end,
        blocks: blocks.into_iter().collect(),
        introns: introns.into_iter().collect(),
        left_overhangs: smallvec![20; n_i],
        right_overhangs: smallvec![20; n_i],
        raw_orient,
        is_paired: false,
        is_proper_pair: false,
        mate_chrom_id: None,
        mate_start: None,
        tlen: 0,
        mapq: 60,
        nh: 1,
        is_secondary: false,
        xs_strand: None,
        mismatches: 0,
        ..Default::default()
    }
}

fn ingest_span_reads(
    rna: &mut RnaTileBuilder,
    chrom_id: usize,
    start: u32,
    end: u32,
    depth: usize,
    orient: RawOrient,
) {
    for _ in 0..depth {
        rna.ingest_read(&make_read(chrom_id, vec![(start, end)], vec![], orient));
    }
}

fn ingest_spliced_reads(
    rna: &mut RnaTileBuilder,
    chrom_id: usize,
    exons: &[(u32, u32)],
    introns: &[(u32, u32)],
    depth: usize,
    orient: RawOrient,
) {
    for _ in 0..depth {
        rna.ingest_read(&make_read(
            chrom_id,
            exons.to_vec(),
            introns.to_vec(),
            orient,
        ));
    }
}

fn empty_boundary_preds(strand: Strand, start: u32, end: u32) -> BoundaryStrandPreds {
    let n_bins = ((end - start) / 10).max(1) as usize;
    BoundaryStrandPreds {
        strand,
        start,
        end,
        bin_size: 10,
        p_tss_coarse: vec![0.0; n_bins],
        p_tes_coarse: vec![0.0; n_bins],
        p_ttz_coarse: vec![0.0; n_bins],
        p_split_coarse: vec![0.0; n_bins],
        state_probs_coarse: vec![[1.0, 0.0, 0.0, 0.0]; n_bins],
        refined_tss: Vec::new(),
        refined_tes: Vec::new(),
        refined_split: Vec::new(),
    }
}

#[test]
fn mixed_polya_total_cohort_trims_outer_flanks_on_plus_minus_single_exon_and_guided() {
    let mut reg = ChromRegistry::new();
    let chr1 = reg.get_or_insert("chr1", 100_000);

    let mut store = SketchStore::new(2, 0).unwrap();
    store.register_chrom_lengths(&reg);

    // Sample 0: polyA-selected (pre_mrna_ratio = 0.01)
    let mut polya = RnaTileBuilder::new(0);
    // 1. Plus spliced gene: [10_000, 10_300) -> (10_300, 11_000) -> [11_000, 11_400)
    ingest_spliced_reads(
        &mut polya,
        chr1,
        &[(10_000, 10_300), (11_000, 11_400)],
        &[(10_300, 11_000)],
        24,
        RawOrient::R1Rev,
    );
    // 2. Minus spliced gene: [20_000, 20_400) -> (20_400, 21_000) -> [21_000, 21_300)
    ingest_spliced_reads(
        &mut polya,
        chr1,
        &[(20_000, 20_400), (21_000, 21_300)],
        &[(20_400, 21_000)],
        24,
        RawOrient::R1Fwd,
    );
    // 3. Plus single-exon gene: [30_000, 30_600)
    ingest_span_reads(&mut polya, chr1, 30_000, 30_600, 24, RawOrient::R1Rev);
    // 4. Minus single-exon gene: [40_000, 40_600)
    ingest_span_reads(&mut polya, chr1, 40_000, 40_600, 24, RawOrient::R1Fwd);
    polya.finish_into_store(&mut store).unwrap();

    // Sample 1: total RNA (pre_mrna_ratio = 0.30) with same core exons PLUS 5' bleed & 3' readthrough
    let mut total = RnaTileBuilder::new(1);
    // 1. Plus spliced + 5' bleed [9_750, 10_000) + 3' readthrough [11_400, 11_800)
    ingest_spliced_reads(
        &mut total,
        chr1,
        &[(10_000, 10_300), (11_000, 11_400)],
        &[(10_300, 11_000)],
        24,
        RawOrient::R1Rev,
    );
    ingest_span_reads(&mut total, chr1, 9_750, 10_000, 2, RawOrient::R1Rev);
    ingest_span_reads(&mut total, chr1, 11_400, 11_800, 2, RawOrient::R1Rev);

    // 2. Minus spliced + 3' readthrough [19_600, 20_000) + 5' bleed [21_300, 21_550)
    ingest_spliced_reads(
        &mut total,
        chr1,
        &[(20_000, 20_400), (21_000, 21_300)],
        &[(20_400, 21_000)],
        24,
        RawOrient::R1Fwd,
    );
    ingest_span_reads(&mut total, chr1, 19_600, 20_000, 2, RawOrient::R1Fwd);
    ingest_span_reads(&mut total, chr1, 21_300, 21_550, 2, RawOrient::R1Fwd);

    // 3. Plus single-exon + 5' bleed [29_750, 30_000) + 3' readthrough [30_600, 30_950)
    ingest_span_reads(&mut total, chr1, 30_000, 30_600, 24, RawOrient::R1Rev);
    ingest_span_reads(&mut total, chr1, 29_750, 30_000, 2, RawOrient::R1Rev);
    ingest_span_reads(&mut total, chr1, 30_600, 30_950, 2, RawOrient::R1Rev);

    // 4. Minus single-exon + 3' readthrough [39_650, 40_000) + 5' bleed [40_600, 40_850)
    ingest_span_reads(&mut total, chr1, 40_000, 40_600, 24, RawOrient::R1Fwd);
    ingest_span_reads(&mut total, chr1, 39_650, 40_000, 2, RawOrient::R1Fwd);
    ingest_span_reads(&mut total, chr1, 40_600, 40_850, 2, RawOrient::R1Fwd);
    total.finish_into_store(&mut store).unwrap();

    let mut calib = CohortCalibration::default();
    calib.rna.push(RnaCalibration {
        sample_name: "polya".into(),
        strand_mode: StrandMode::Rf,
        pre_mrna_ratio: 0.01,
        mu_bg: 0.05,
        norm_factor: 1.0,
        ..Default::default()
    });
    calib.rna.push(RnaCalibration {
        sample_name: "total".into(),
        strand_mode: StrandMode::Rf,
        pre_mrna_ratio: 0.30,
        mu_bg: 0.05,
        norm_factor: 1.0,
        ..Default::default()
    });

    let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();

    // Case A: Plus spliced locus
    let g_plus = build_splice_graph(
        &tg,
        chr1,
        9_750,
        11_800,
        Strand::Plus,
        None,
        &[],
        &[],
        &calib,
        None,
    );
    let c_plus = solve_nmf_flow(&g_plus, &calib);
    assert_eq!(c_plus.len(), 1);
    assert_eq!(c_plus[0].introns, vec![(10_300, 11_000)]);
    assert!(
        c_plus[0].start.abs_diff(10_000) <= 50,
        "Plus 5' bleed must be trimmed toward 10_000, got start={}",
        c_plus[0].start
    );
    assert!(
        c_plus[0].end.abs_diff(11_400) <= 50,
        "Plus 3' readthrough must be trimmed toward 11_400, got end={}",
        c_plus[0].end
    );

    // Case B: Minus spliced locus (left flank is 3' readthrough, right flank is 5' bleed)
    let g_minus = build_splice_graph(
        &tg,
        chr1,
        19_600,
        21_550,
        Strand::Minus,
        None,
        &[],
        &[],
        &calib,
        None,
    );
    let c_minus = solve_nmf_flow(&g_minus, &calib);
    assert_eq!(c_minus.len(), 1);
    assert_eq!(c_minus[0].introns, vec![(20_400, 21_000)]);
    assert!(
        c_minus[0].start.abs_diff(20_000) <= 50,
        "Minus 3' readthrough must be trimmed toward 20_000, got start={}",
        c_minus[0].start
    );
    assert!(
        c_minus[0].end.abs_diff(21_300) <= 50,
        "Minus 5' bleed must be trimmed toward 21_300, got end={}",
        c_minus[0].end
    );

    // Case C: Plus single-exon locus
    let g_single_p = build_splice_graph(
        &tg,
        chr1,
        29_750,
        30_950,
        Strand::Plus,
        None,
        &[],
        &[],
        &calib,
        None,
    );
    let c_single_p = solve_nmf_flow(&g_single_p, &calib);
    assert_eq!(c_single_p.len(), 1);
    assert!(
        c_single_p[0].start.abs_diff(30_000) <= 50 && c_single_p[0].end.abs_diff(30_600) <= 50,
        "Plus single-exon flanks should trim toward [30_000, 30_600), got {:?}",
        (c_single_p[0].start, c_single_p[0].end)
    );

    // Case D: Minus single-exon locus
    let g_single_m = build_splice_graph(
        &tg,
        chr1,
        39_650,
        40_850,
        Strand::Minus,
        None,
        &[],
        &[],
        &calib,
        None,
    );
    let c_single_m = solve_nmf_flow(&g_single_m, &calib);
    assert_eq!(c_single_m.len(), 1);
    assert!(
        c_single_m[0].start.abs_diff(40_000) <= 50 && c_single_m[0].end.abs_diff(40_600) <= 50,
        "Minus single-exon flanks should trim toward [40_000, 40_600), got {:?}",
        (c_single_m[0].start, c_single_m[0].end)
    );

    // Case E: Guided spliced locus preserves splice anchors and guide reference
    let guide = GuideTranscript {
        chrom_id: chr1,
        start: 10_000,
        end: 11_400,
        strand: Strand::Plus,
        reference_id: "REF_TX1".into(),
        ref_gene_name: "GENE_1".into(),
        exons: vec![(10_000, 10_300), (11_000, 11_400)],
        introns: vec![(10_300, 11_000)],
    };
    let g_guided = build_splice_graph(
        &tg,
        chr1,
        9_750,
        11_800,
        Strand::Plus,
        None,
        &[],
        &[guide],
        &calib,
        None,
    );
    let c_guided = solve_nmf_flow(&g_guided, &calib);
    assert_eq!(c_guided.len(), 1);
    assert_eq!(c_guided[0].reference_id.as_deref(), Some("REF_TX1"));
    assert_eq!(c_guided[0].exons, vec![(10_000, 10_300), (11_000, 11_400)]);
}

#[test]
fn homogeneous_cohort_is_invariant_without_mixed_polya_trimming() {
    let mut reg = ChromRegistry::new();
    let chr1 = reg.get_or_insert("chr1", 50_000);

    let mut store = SketchStore::new(2, 0).unwrap();
    store.register_chrom_lengths(&reg);

    let mut s0 = RnaTileBuilder::new(0);
    ingest_spliced_reads(
        &mut s0,
        chr1,
        &[(10_000, 10_300), (11_000, 11_400)],
        &[(10_300, 11_000)],
        24,
        RawOrient::R1Rev,
    );
    s0.finish_into_store(&mut store).unwrap();

    let mut s1 = RnaTileBuilder::new(1);
    ingest_spliced_reads(
        &mut s1,
        chr1,
        &[(10_000, 10_300), (11_000, 11_400)],
        &[(10_300, 11_000)],
        24,
        RawOrient::R1Rev,
    );
    ingest_span_reads(&mut s1, chr1, 11_400, 11_750, 2, RawOrient::R1Rev);
    s1.finish_into_store(&mut store).unwrap();

    // Both cohorts have similar pre_mrna_ratio (0.02 vs 0.03): !is_mixed_cohort
    let mut calib_homog = CohortCalibration::default();
    calib_homog.rna.push(RnaCalibration {
        sample_name: "s0".into(),
        strand_mode: StrandMode::Rf,
        pre_mrna_ratio: 0.02,
        mu_bg: 0.05,
        norm_factor: 1.0,
        ..Default::default()
    });
    calib_homog.rna.push(RnaCalibration {
        sample_name: "s1".into(),
        strand_mode: StrandMode::Rf,
        pre_mrna_ratio: 0.03,
        mu_bg: 0.05,
        norm_factor: 1.0,
        ..Default::default()
    });

    let tg = store
        .materialize_tile_group(chr1, &[0], &calib_homog)
        .unwrap();
    let g_homog = build_splice_graph(
        &tg,
        chr1,
        10_000,
        11_750,
        Strand::Plus,
        None,
        &[],
        &[],
        &calib_homog,
        None,
    );
    let c_homog = solve_nmf_flow(&g_homog, &calib_homog);
    assert_eq!(c_homog.len(), 1);
    // In homogeneous cohort, polyA trimming is an exact no-op so pooled [11_000, 11_750) remains intact.
    assert_eq!(
        c_homog[0].end, 11_750,
        "homogeneous cohort (!is_mixed_cohort) must preserve unweighted flank end=11_750, got {}",
        c_homog[0].end
    );
}

#[test]
fn one_of_n_total_rna_only_locus_preserved_despite_polya_background_noise() {
    let mut reg = ChromRegistry::new();
    let chr1 = reg.get_or_insert("chr1", 100_000);

    let mut store = SketchStore::new(2, 0).unwrap();
    store.register_chrom_lengths(&reg);

    // Sample 0 (polyA, pre_mrna_ratio=0.01, mu_bg=0.8, norm_factor=10.0):
    // Expresses an unrelated gene elsewhere, and only ~0.8x background noise (< 2.0 * mu_bg)
    // across the total-RNA-only loci!
    let mut polya = RnaTileBuilder::new(0);
    ingest_span_reads(&mut polya, chr1, 50_000, 51_500, 1, RawOrient::R1Rev);
    ingest_span_reads(&mut polya, chr1, 60_000, 60_800, 1, RawOrient::R1Rev);
    polya.finish_into_store(&mut store).unwrap();

    // Sample 1 (total RNA, pre_mrna_ratio=0.30, mu_bg=0.05, norm_factor=1.0):
    // Expresses BOTH a spliced gene and a single-exon gene absent from polyA!
    let mut total = RnaTileBuilder::new(1);
    ingest_spliced_reads(
        &mut total,
        chr1,
        &[(50_000, 50_300), (50_900, 51_500)],
        &[(50_300, 50_900)],
        18,
        RawOrient::R1Rev,
    );
    ingest_span_reads(&mut total, chr1, 60_000, 60_800, 18, RawOrient::R1Rev);
    total.finish_into_store(&mut store).unwrap();

    let mut calib = CohortCalibration::default();
    calib.rna.push(RnaCalibration {
        sample_name: "polya".into(),
        strand_mode: StrandMode::Rf,
        pre_mrna_ratio: 0.01,
        mu_bg: 0.8,
        norm_factor: 10.0,
        ..Default::default()
    });
    calib.rna.push(RnaCalibration {
        sample_name: "total".into(),
        strand_mode: StrandMode::Rf,
        pre_mrna_ratio: 0.30,
        mu_bg: 0.05,
        norm_factor: 1.0,
        ..Default::default()
    });

    let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();

    // 1. Spliced 1-of-N total-RNA-only locus must NOT be truncated or dropped
    let g_spliced = build_splice_graph(
        &tg,
        chr1,
        50_000,
        51_500,
        Strand::Plus,
        None,
        &[],
        &[],
        &calib,
        None,
    );
    let c_spliced = solve_nmf_flow(&g_spliced, &calib);
    assert_eq!(c_spliced.len(), 1);
    assert_eq!(
        c_spliced[0].exons,
        vec![(50_000, 50_300), (50_900, 51_500)],
        "1-of-N total-RNA-only spliced gene must not be truncated by polyA bg noise"
    );

    // 2. Single-exon 1-of-N total-RNA-only locus must NOT be truncated or dropped
    let g_single = build_splice_graph(
        &tg,
        chr1,
        60_000,
        60_800,
        Strand::Plus,
        None,
        &[],
        &[],
        &calib,
        None,
    );
    let c_single = solve_nmf_flow(&g_single, &calib);
    assert_eq!(c_single.len(), 1);
    assert_eq!(
        c_single[0].exons,
        vec![(60_000, 60_800)],
        "1-of-N total-RNA-only single-exon gene must not be truncated by polyA bg noise"
    );
}

#[test]
fn internal_tes_guard_protects_utr_micronotch_on_both_strands_while_splitting_tandem_loci() {
    let mut reg = ChromRegistry::new();
    let chr1 = reg.get_or_insert("chr1", 100_000);

    let mut store = SketchStore::new(1, 0).unwrap();
    store.register_chrom_lengths(&reg);

    let mut rna = RnaTileBuilder::new(0);

    // 1. Plus-strand spliced gene with continuous 3' UTR [1_600, 2_400) having a 50-bp micro-notch
    //    at [1_900, 1_950) where coverage dips from 20x to 6x (0.30x, triggering old allow_soft_drop),
    //    then resumes at 20x over [1_950, 2_400).
    ingest_spliced_reads(
        &mut rna,
        chr1,
        &[(1_000, 1_300), (1_600, 1_700)],
        &[(1_300, 1_600)],
        20,
        RawOrient::R1Rev,
    );
    ingest_span_reads(&mut rna, chr1, 1_600, 2_400, 6, RawOrient::R1Rev);
    ingest_span_reads(&mut rna, chr1, 1_600, 1_900, 14, RawOrient::R1Rev);
    ingest_span_reads(&mut rna, chr1, 1_950, 2_400, 14, RawOrient::R1Rev);

    // 2. Minus-strand spliced gene with continuous 3' UTR [11_000, 11_800) having a 50-bp micro-notch
    //    at [11_450, 11_500) where coverage dips from 20x to 6x, then resumes leftward at 20x over [11_000, 11_450).
    ingest_spliced_reads(
        &mut rna,
        chr1,
        &[(11_700, 11_800), (12_100, 12_400)],
        &[(11_800, 12_100)],
        20,
        RawOrient::R1Fwd,
    );
    ingest_span_reads(&mut rna, chr1, 11_000, 11_800, 6, RawOrient::R1Fwd);
    ingest_span_reads(&mut rna, chr1, 11_000, 11_450, 14, RawOrient::R1Fwd);
    ingest_span_reads(&mut rna, chr1, 11_500, 11_800, 14, RawOrient::R1Fwd);

    // 3. Plus-strand tandem GeneA [20_000, 20_600) -> 80-bp low trough [20_600, 20_680) at 1x -> GeneB [20_680, 21_300)
    ingest_span_reads(&mut rna, chr1, 20_000, 20_600, 20, RawOrient::R1Rev);
    ingest_span_reads(&mut rna, chr1, 20_600, 20_680, 1, RawOrient::R1Rev);
    ingest_span_reads(&mut rna, chr1, 20_680, 21_300, 20, RawOrient::R1Rev);

    // 4. Minus-strand tandem GeneC [30_000, 30_600) <- 80-bp low trough [30_600, 30_680) at 1x <- GeneD [30_680, 31_300)
    ingest_span_reads(&mut rna, chr1, 30_000, 30_600, 20, RawOrient::R1Fwd);
    ingest_span_reads(&mut rna, chr1, 30_600, 30_680, 1, RawOrient::R1Fwd);
    ingest_span_reads(&mut rna, chr1, 30_680, 31_300, 20, RawOrient::R1Fwd);
    rna.finish_into_store(&mut store).unwrap();

    // No nascent samples -> has_nascent_locus == false
    let mut calib = CohortCalibration::default();
    calib.rna.push(RnaCalibration {
        sample_name: "polya".into(),
        strand_mode: StrandMode::Rf,
        pre_mrna_ratio: 0.01,
        mu_bg: 0.05,
        norm_factor: 1.0,
        ..Default::default()
    });
    let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();

    // 1. Plus UTR micro-notch at 1_900 (prob=0.70, inside_anchor_dist=300 > 60): must NOT truncate!
    let mut bp_plus_utr = empty_boundary_preds(Strand::Plus, 900, 2_500);
    bp_plus_utr.refined_tss = vec![(1_000, 0.90)];
    bp_plus_utr.refined_tes = vec![(1_900, 0.70), (2_400, 0.90)];
    let g_plus_utr = build_splice_graph(
        &tg,
        chr1,
        1_000,
        2_400,
        Strand::Plus,
        Some(&bp_plus_utr),
        &[],
        &[],
        &calib,
        None,
    );
    assert!(
        !g_plus_utr.has_nascent_locus,
        "test requires !has_nascent_locus"
    );
    assert!(
        !g_plus_utr
            .exons
            .iter()
            .any(|e| e.end == 1_900 && e.is_tes_candidate),
        "Plus 3' UTR micro-notch at 1_900 must NOT become an internal TES candidate: {:?}",
        g_plus_utr.exons
    );
    let c_plus_utr = solve_nmf_flow(&g_plus_utr, &calib);
    assert_eq!(c_plus_utr.len(), 1);
    assert_eq!(
        c_plus_utr[0].exons,
        vec![(1_000, 1_300), (1_600, 2_400)],
        "Plus 3' UTR micro-notch must NOT falsely truncate at 1_900"
    );

    // 2. Minus UTR micro-notch at 11_500 (prob=0.70, inside_anchor_dist=300 > 60): must NOT truncate!
    let mut bp_minus_utr = empty_boundary_preds(Strand::Minus, 10_900, 12_500);
    bp_minus_utr.refined_tss = vec![(12_400, 0.90)];
    bp_minus_utr.refined_tes = vec![(11_000, 0.90), (11_500, 0.70)];
    let g_minus_utr = build_splice_graph(
        &tg,
        chr1,
        11_000,
        12_400,
        Strand::Minus,
        Some(&bp_minus_utr),
        &[],
        &[],
        &calib,
        None,
    );
    assert!(!g_minus_utr.has_nascent_locus);
    assert!(
        !g_minus_utr
            .exons
            .iter()
            .any(|e| e.start == 11_500 && e.is_tes_candidate),
        "Minus 3' UTR micro-notch at 11_500 must NOT become an internal TES candidate: {:?}",
        g_minus_utr.exons
    );
    let c_minus_utr = solve_nmf_flow(&g_minus_utr, &calib);
    assert_eq!(c_minus_utr.len(), 1);
    assert_eq!(
        c_minus_utr[0].exons,
        vec![(11_000, 11_800), (12_100, 12_400)],
        "Minus 3' UTR micro-notch must NOT falsely truncate at 11_500"
    );

    // 3 & 4. Tandem GeneA -> 80bp trough -> GeneB must split cleanly (0 chimeric fusions) on Plus & Minus!
    let mut bp_plus_tandem = empty_boundary_preds(Strand::Plus, 19_900, 21_400);
    bp_plus_tandem.refined_tss = vec![(20_000, 0.90), (20_680, 0.85)];
    bp_plus_tandem.refined_tes = vec![(20_600, 0.85), (21_300, 0.90)];

    let mut bp_minus_tandem = empty_boundary_preds(Strand::Minus, 29_900, 31_400);
    bp_minus_tandem.refined_tss = vec![(30_600, 0.85), (31_300, 0.90)];
    bp_minus_tandem.refined_tes = vec![(30_000, 0.90), (30_680, 0.85)];

    let mut b_out_plus = BoundaryOutput {
        plus: Some(bp_plus_tandem.clone()),
        ..Default::default()
    };
    let _ = partition_and_split_loci_mut(&tg, &calib, &mut b_out_plus);
    let graphs_plus = build_tile_group_splice_graphs(&tg, &b_out_plus, &[], &calib, None);
    let tandem_plus_cands: Vec<_> = graphs_plus
        .iter()
        .filter(|g| g.strand == Strand::Plus && g.start >= 20_000 && g.end <= 21_300)
        .flat_map(|g| solve_nmf_flow(g, &calib))
        .collect();
    assert!(
        tandem_plus_cands
            .iter()
            .all(|t| !(t.start <= 20_200 && t.end >= 21_100)),
        "Plus tandem GeneA->trough->GeneB must split cleanly with 0 chimeric fusion, got {:?}",
        tandem_plus_cands
            .iter()
            .map(|t| (t.start, t.end))
            .collect::<Vec<_>>()
    );
    assert!(
        tandem_plus_cands.iter().any(|t| t.end <= 20_680)
            && tandem_plus_cands.iter().any(|t| t.start >= 20_600),
        "Plus tandem genes must both be recovered separately, got {:?}",
        tandem_plus_cands
            .iter()
            .map(|t| (t.start, t.end))
            .collect::<Vec<_>>()
    );

    // Also verify internal TES cut at 20_600 is preserved even inside an unsplit [20_000, 21_300) graph
    let g_plus_unsplit = build_splice_graph(
        &tg,
        chr1,
        20_000,
        21_300,
        Strand::Plus,
        Some(&bp_plus_tandem),
        &[],
        &[],
        &calib,
        None,
    );
    assert!(
        g_plus_unsplit
            .exons
            .iter()
            .any(|e| e.end == 20_600 && e.is_tes_candidate),
        "Plus tandem internal TES cut at 20_600 must be kept by should_keep_internal_boundary_cut: {:?}",
        g_plus_unsplit.exons
    );

    let mut b_out_minus = BoundaryOutput {
        minus: Some(bp_minus_tandem.clone()),
        ..Default::default()
    };
    let _ = partition_and_split_loci_mut(&tg, &calib, &mut b_out_minus);
    let graphs_minus = build_tile_group_splice_graphs(&tg, &b_out_minus, &[], &calib, None);
    let tandem_minus_cands: Vec<_> = graphs_minus
        .iter()
        .filter(|g| g.strand == Strand::Minus && g.start >= 30_000 && g.end <= 31_300)
        .flat_map(|g| solve_nmf_flow(g, &calib))
        .collect();
    assert!(
        tandem_minus_cands
            .iter()
            .all(|t| !(t.start <= 30_200 && t.end >= 31_100)),
        "Minus tandem GeneC->trough->GeneD must split cleanly with 0 chimeric fusion, got {:?}",
        tandem_minus_cands
            .iter()
            .map(|t| (t.start, t.end))
            .collect::<Vec<_>>()
    );
    assert!(
        tandem_minus_cands.iter().any(|t| t.end <= 30_680)
            && tandem_minus_cands.iter().any(|t| t.start >= 30_600),
        "Minus tandem genes must both be recovered separately, got {:?}",
        tandem_minus_cands
            .iter()
            .map(|t| (t.start, t.end))
            .collect::<Vec<_>>()
    );

    let g_minus_unsplit = build_splice_graph(
        &tg,
        chr1,
        30_000,
        31_300,
        Strand::Minus,
        Some(&bp_minus_tandem),
        &[],
        &[],
        &calib,
        None,
    );
    assert!(
        g_minus_unsplit
            .exons
            .iter()
            .any(|e| e.start == 30_680 && e.is_tes_candidate),
        "Minus tandem internal TES cut at 30_680 must be kept by should_keep_internal_boundary_cut: {:?}",
        g_minus_unsplit.exons
    );
}

#[test]
fn unstranded_long_3p_utr_and_mixed_stranded_unstranded_exonic_dip_stay_intact() {
    use confluence::io::FastaStore;
    use std::io::Write;
    use tempfile::TempDir;

    let dir = TempDir::new().unwrap();
    let fa_path = dir.path().join("utr.fa");
    let fai_path = dir.path().join("utr.fa.fai");
    let mut seq = vec![b'C'; 40_000];
    // Minus intron [4000, 5000): CT-AC
    seq[4000] = b'C';
    seq[4001] = b'T';
    seq[4998] = b'A';
    seq[4999] = b'C';
    // Plus intron [8000, 9000): GT-AG
    seq[8000] = b'G';
    seq[8001] = b'T';
    seq[8998] = b'A';
    seq[8999] = b'G';
    // Mixed cohort Plus introns [20_300, 21_000) and [21_400, 22_000): GT-AG
    for (d, a) in [(20_300usize, 21_000usize), (21_400, 22_000)] {
        seq[d] = b'G';
        seq[d + 1] = b'T';
        seq[a - 2] = b'A';
        seq[a - 1] = b'G';
    }
    {
        let mut f = std::fs::File::create(&fa_path).unwrap();
        writeln!(f, ">chr1").unwrap();
        f.write_all(&seq).unwrap();
        writeln!(f).unwrap();
    }
    {
        let mut f = std::fs::File::create(&fai_path).unwrap();
        writeln!(
            f,
            "chr1\t{}\t6\t{}\t{}",
            seq.len(),
            seq.len(),
            seq.len() + 1
        )
        .unwrap();
    }

    let mut reg = ChromRegistry::new();
    let chr1 = reg.get_or_insert("chr1", 40_000);
    let fasta = FastaStore::open_with_registry(&fa_path, &reg).unwrap();

    // Part A: Purely unstranded overlapping opposite-strand genes where the Plus gene has a
    // 3,500 bp 3' UTR [9_000, 12_500) — must NOT be guillotined at 1,200 bp (10_200)!
    let mut store_u = SketchStore::new(1, 0).unwrap();
    store_u.register_chrom_lengths(&reg);
    let mut u0 = RnaTileBuilder::new(0);
    ingest_spliced_reads(
        &mut u0,
        chr1,
        &[(3_500, 4_000), (5_000, 5_600)],
        &[(4_000, 5_000)],
        16,
        RawOrient::R1Fwd,
    );
    // Low unstranded bridge connecting the two opposite-strand genes into one raw unstranded span
    ingest_span_reads(&mut u0, chr1, 5_550, 7_600, 4, RawOrient::R1Fwd);
    ingest_spliced_reads(
        &mut u0,
        chr1,
        &[(7_500, 8_000), (9_000, 9_500)],
        &[(8_000, 9_000)],
        16,
        RawOrient::R1Rev,
    );
    ingest_span_reads(&mut u0, chr1, 9_000, 12_500, 16, RawOrient::R1Rev);
    u0.finish_into_store(&mut store_u).unwrap();

    let mut calib_u = CohortCalibration::default();
    calib_u.rna.push(RnaCalibration {
        sample_name: "unstr0".into(),
        strand_mode: StrandMode::Unstranded,
        pre_mrna_ratio: 0.02,
        mu_bg: 0.05,
        norm_factor: 1.0,
        ..Default::default()
    });
    let tg_u = store_u
        .materialize_tile_group(chr1, &[0], &calib_u)
        .unwrap();
    let graphs_u = build_tile_group_splice_graphs(
        &tg_u,
        &BoundaryOutput::default(),
        &[],
        &calib_u,
        Some(&fasta),
    );
    let plus_cands_u: Vec<_> = graphs_u
        .iter()
        .filter(|g| g.strand == Strand::Plus)
        .flat_map(|g| solve_nmf_flow(g, &calib_u))
        .collect();
    assert!(
        plus_cands_u
            .iter()
            .any(|t| t.introns == vec![(8_000, 9_000)] && t.end >= 12_400),
        "Unstranded Plus gene 3,500 bp 3' UTR must extend to ~12_500 without 1,200 bp truncation; got {:?}",
        plus_cands_u
            .iter()
            .map(|t| (t.start, t.end, &t.introns))
            .collect::<Vec<_>>()
    );

    // Part B: Mixed RF + Unstranded cohort where RF sample dips to 0 coverage for 40 bp inside
    // internal exon [21_000, 21_400) while Unstranded sample maintains continuous coverage.
    let mut store_m = SketchStore::new(2, 0).unwrap();
    store_m.register_chrom_lengths(&reg);
    let mut s_rf = RnaTileBuilder::new(0);
    ingest_spliced_reads(
        &mut s_rf,
        chr1,
        &[(20_000, 20_300), (21_000, 21_180)],
        &[(20_300, 21_000)],
        10,
        RawOrient::R1Rev,
    );
    ingest_spliced_reads(
        &mut s_rf,
        chr1,
        &[(21_220, 21_400), (22_000, 22_300)],
        &[(21_400, 22_000)],
        10,
        RawOrient::R1Rev,
    );
    s_rf.finish_into_store(&mut store_m).unwrap();

    let mut s_un = RnaTileBuilder::new(1);
    ingest_spliced_reads(
        &mut s_un,
        chr1,
        &[(20_000, 20_300), (21_000, 21_400), (22_000, 22_300)],
        &[(20_300, 21_000), (21_400, 22_000)],
        20,
        RawOrient::R1Fwd,
    );
    s_un.finish_into_store(&mut store_m).unwrap();

    let mut calib_m = CohortCalibration::default();
    calib_m.rna.push(RnaCalibration {
        sample_name: "rf_polya".into(),
        strand_mode: StrandMode::Rf,
        pre_mrna_ratio: 0.01,
        mu_bg: 0.05,
        norm_factor: 1.0,
        ..Default::default()
    });
    calib_m.rna.push(RnaCalibration {
        sample_name: "unstr_total".into(),
        strand_mode: StrandMode::Unstranded,
        pre_mrna_ratio: 0.15,
        mu_bg: 0.05,
        norm_factor: 1.0,
        ..Default::default()
    });
    let tg_m = store_m
        .materialize_tile_group(chr1, &[0], &calib_m)
        .unwrap();
    let graphs_m = build_tile_group_splice_graphs(
        &tg_m,
        &BoundaryOutput::default(),
        &[],
        &calib_m,
        Some(&fasta),
    );
    let plus_cands_m: Vec<_> = graphs_m
        .iter()
        .filter(|g| g.strand == Strand::Plus)
        .flat_map(|g| solve_nmf_flow(g, &calib_m))
        .collect();
    assert!(
        plus_cands_m
            .iter()
            .any(|t| t.introns == vec![(20_300, 21_000), (21_400, 22_000)]),
        "Mixed RF+Unstranded cohort must bridge shallow RF exonic dip via unstranded coverage; got {:?}",
        plus_cands_m
            .iter()
            .map(|t| (t.start, t.end, &t.introns))
            .collect::<Vec<_>>()
    );
}

#[test]
fn mixed_polya_total_short_outer_flank_35bp_never_panics() {
    let mut reg = ChromRegistry::new();
    let chr1 = reg.get_or_insert("chr1", 50_000);
    let mut store = SketchStore::new(2, 0).unwrap();
    store.register_chrom_lengths(&reg);

    // Sample 0 (polyA): spliced exons [10_000, 10_300) -> [10_800, 11_000), exact ends
    let mut polya = RnaTileBuilder::new(0);
    ingest_spliced_reads(
        &mut polya,
        chr1,
        &[(10_000, 10_300), (10_800, 11_000)],
        &[(10_300, 10_800)],
        24,
        RawOrient::R1Rev,
    );
    polya.finish_into_store(&mut store).unwrap();

    // Sample 1 (total RNA): adds short 35-bp readthrough bleed on BOTH outer flanks
    // (25 <= 35 < 50), which previously triggered a clamp min > max panic.
    let mut total = RnaTileBuilder::new(1);
    ingest_spliced_reads(
        &mut total,
        chr1,
        &[(10_000, 10_300), (10_800, 11_000)],
        &[(10_300, 10_800)],
        24,
        RawOrient::R1Rev,
    );
    ingest_span_reads(&mut total, chr1, 9_965, 10_000, 3, RawOrient::R1Rev);
    ingest_span_reads(&mut total, chr1, 11_000, 11_035, 3, RawOrient::R1Rev);
    total.finish_into_store(&mut store).unwrap();

    let mut calib = CohortCalibration::default();
    calib.rna.push(RnaCalibration {
        sample_name: "polya".into(),
        strand_mode: StrandMode::Rf,
        pre_mrna_ratio: 0.01,
        mu_bg: 0.05,
        norm_factor: 1.0,
        ..Default::default()
    });
    calib.rna.push(RnaCalibration {
        sample_name: "total".into(),
        strand_mode: StrandMode::Rf,
        pre_mrna_ratio: 0.25,
        mu_bg: 0.05,
        norm_factor: 1.0,
        ..Default::default()
    });

    let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();
    let g = build_splice_graph(
        &tg,
        chr1,
        9_965,
        11_035,
        Strand::Plus,
        None,
        &[],
        &[],
        &calib,
        None,
    );
    let cands = solve_nmf_flow(&g, &calib);
    assert!(
        !cands.is_empty(),
        "short 35-bp total-RNA outer flanks must trim cleanly without panicking"
    );
    assert!(cands[0].start >= 9_965 && cands[0].end <= 11_035);
}

#[test]
fn mixed_polya_total_preserves_neat1_2_continuous_total_rna_tail_and_homogeneous_invariant() {
    let mut reg = ChromRegistry::new();
    let chr1 = reg.get_or_insert("chr1", 100_000);
    let mut store = SketchStore::new(2, 0).unwrap();
    store.register_chrom_lengths(&reg);

    let mut polya = RnaTileBuilder::new(0);
    let mut total = RnaTileBuilder::new(1);

    // 1. Single-exon NEAT1_1/NEAT1_2 on Plus:
    //    polyA+ stops at 12_000 ([10_000, 12_000) at 40x)
    //    total-RNA continues strongly for 2,000 bp ([10_000, 12_000) at 40x + [12_000, 14_000) at 14x >= 0.25*40=10x)
    ingest_span_reads(&mut polya, chr1, 10_000, 12_000, 40, RawOrient::R1Rev);
    ingest_span_reads(&mut total, chr1, 10_000, 12_000, 40, RawOrient::R1Rev);
    ingest_span_reads(&mut total, chr1, 12_000, 14_000, 14, RawOrient::R1Rev);

    // 2. Spliced Minus locus with continuous 3' non-polyA tail on left flank [18_500, 20_000)
    //    polyA+ exons [20_000, 20_400) -> [21_000, 21_300) at 40x
    //    total-RNA adds continuous 14x tail [18_500, 20_000) (3' flank on Minus) + 2x 5' bleed [21_300, 21_900)
    ingest_spliced_reads(
        &mut polya,
        chr1,
        &[(20_000, 20_400), (21_000, 21_300)],
        &[(20_400, 21_000)],
        40,
        RawOrient::R1Fwd,
    );
    ingest_spliced_reads(
        &mut total,
        chr1,
        &[(20_000, 20_400), (21_000, 21_300)],
        &[(20_400, 21_000)],
        40,
        RawOrient::R1Fwd,
    );
    ingest_span_reads(&mut total, chr1, 18_500, 20_000, 14, RawOrient::R1Fwd);
    ingest_span_reads(&mut total, chr1, 21_300, 21_900, 2, RawOrient::R1Fwd);

    // 3. Single-exon Plus gene with decaying pre-mRNA tail (< 0.25 * 40 = 10x) -> MUST STILL BE TRIMMED
    //    polyA+ [30_000, 31_000) at 40x, total-RNA [31_000, 32_000) at 6x (0.15 * 40 < 0.25 * 40)
    ingest_span_reads(&mut polya, chr1, 30_000, 31_000, 40, RawOrient::R1Rev);
    ingest_span_reads(&mut total, chr1, 30_000, 31_000, 40, RawOrient::R1Rev);
    ingest_span_reads(&mut total, chr1, 31_000, 32_000, 6, RawOrient::R1Rev);

    polya.finish_into_store(&mut store).unwrap();
    total.finish_into_store(&mut store).unwrap();

    // Mixed cohort calibration
    let mut calib_mixed = CohortCalibration::default();
    calib_mixed.rna.push(RnaCalibration {
        sample_name: "polya".into(),
        strand_mode: StrandMode::Rf,
        pre_mrna_ratio: 0.01,
        mu_bg: 0.05,
        norm_factor: 1.0,
        ..Default::default()
    });
    calib_mixed.rna.push(RnaCalibration {
        sample_name: "total".into(),
        strand_mode: StrandMode::Rf,
        pre_mrna_ratio: 0.25,
        mu_bg: 0.05,
        norm_factor: 1.0,
        ..Default::default()
    });
    let tg = store
        .materialize_tile_group(chr1, &[0], &calib_mixed)
        .unwrap();

    // Check 1: Single-exon Plus NEAT1_2 preserves continuous 14x tail up to 14_000
    let g_neat = build_splice_graph(
        &tg,
        chr1,
        10_000,
        14_000,
        Strand::Plus,
        None,
        &[],
        &[],
        &calib_mixed,
        None,
    );
    let c_neat = solve_nmf_flow(&g_neat, &calib_mixed);
    assert!(
        c_neat.iter().any(|c| c.end >= 13_950),
        "NEAT1_2 continuous total-RNA 3' tail to 14_000 must be preserved, got {:?}",
        c_neat.iter().map(|c| (c.start, c.end)).collect::<Vec<_>>()
    );

    // Check 2: Multi-anchor Minus locus preserves continuous 14x 3' tail to 18_500, while trimming 5' bleed
    let g_minus = build_splice_graph(
        &tg,
        chr1,
        18_500,
        21_900,
        Strand::Minus,
        None,
        &[],
        &[],
        &calib_mixed,
        None,
    );
    let c_minus = solve_nmf_flow(&g_minus, &calib_mixed);
    assert!(
        c_minus
            .iter()
            .any(|c| c.start <= 18_550 && c.end <= 21_350),
        "Minus multi-anchor continuous total-RNA 3' tail to 18_500 must be preserved while 5' bleed trims to ~21_300, got {:?}",
        c_minus.iter().map(|c| (c.start, c.end)).collect::<Vec<_>>()
    );

    // Check 3: Decaying 6x pre-mRNA tail (< 0.25 * 40) is STILL trimmed toward 31_000
    let g_decay = build_splice_graph(
        &tg,
        chr1,
        30_000,
        32_000,
        Strand::Plus,
        None,
        &[],
        &[],
        &calib_mixed,
        None,
    );
    let c_decay = solve_nmf_flow(&g_decay, &calib_mixed);
    assert_eq!(c_decay.len(), 1);
    assert!(
        c_decay[0].end <= 31_050,
        "decaying 6x pre-mRNA tail (< 0.25*anchor) must still be trimmed toward 31_000, got end={}",
        c_decay[0].end
    );

    // Check 4: Homogeneous cohort invariance (both samples pre_mrna_ratio=0.01 -> no outer trim)
    let mut calib_homog = calib_mixed.clone();
    calib_homog.rna[1].pre_mrna_ratio = 0.01;
    let g_homog = build_splice_graph(
        &tg,
        chr1,
        30_000,
        32_000,
        Strand::Plus,
        None,
        &[],
        &[],
        &calib_homog,
        None,
    );
    let c_homog = solve_nmf_flow(&g_homog, &calib_homog);
    assert_eq!(c_homog.len(), 1);
    assert!(
        c_homog[0].end >= 31_950,
        "homogeneous cohort must remain a no-op in trim_outer_flanks_polya, got end={}",
        c_homog[0].end
    );
}
