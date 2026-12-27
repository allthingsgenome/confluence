use confluence::boundary::{
    decode_nascent_tus, decode_nascent_tus_with_mature, BoundaryFeatureExtractor, MatureGeneRef,
};
use confluence::calibrate::NascentCalibAccumulator;
use confluence::sketch::{NascentTileBuilder, SketchStore};
use confluence::types::{
    AlignedRead, BoundaryOutput, BoundaryStrandPreds, ChromRegistry, CohortCalibration,
    NascentCalibration, NascentPolarity, NascentResolution, RawOrient, RnaCalibration, Strand,
};
use smallvec::smallvec;

type SegmentSpec = (u32, u32, [f32; 4], Option<(u32, f32)>);

fn make_boundary_preds(
    strand: Strand,
    start: u32,
    end: u32,
    active_segments: &[SegmentSpec],
) -> BoundaryStrandPreds {
    let n_bins = ((end - start) / 10) as usize;
    let mut state_probs_coarse = vec![[0.95, 0.02, 0.02, 0.01]; n_bins];
    let mut p_tss_coarse = vec![0.02; n_bins];
    for &(s, e, st_prob, tss_opt) in active_segments {
        let bs = ((s.saturating_sub(start)) / 10) as usize;
        let be = (((e.saturating_sub(start)) / 10) as usize).min(n_bins);
        for slot in &mut state_probs_coarse[bs..be] {
            *slot = st_prob;
        }
        if let Some((tp, p)) = tss_opt {
            let tb = ((tp.saturating_sub(start)) / 10) as usize;
            if tb < n_bins {
                p_tss_coarse[tb] = p;
            }
        }
    }
    BoundaryStrandPreds {
        strand,
        start,
        end,
        bin_size: 10,
        p_tss_coarse,
        p_tes_coarse: vec![0.0; n_bins],
        p_ttz_coarse: vec![0.0; n_bins],
        p_split_coarse: vec![0.0; n_bins],
        state_probs_coarse,
        refined_tss: Vec::new(),
        refined_tes: Vec::new(),
        refined_split: Vec::new(),
    }
}

fn make_bam_read(chrom_id: usize, start: u32, end: u32, raw_orient: RawOrient) -> AlignedRead {
    AlignedRead {
        chrom_id,
        start,
        end,
        blocks: smallvec![(start, end)],
        introns: smallvec![],
        left_overhangs: smallvec![],
        right_overhangs: smallvec![],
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

#[test]
fn fragmentbody_recovers_moderate_rate_and_low_depth_tus_while_rejecting_noise() {
    let mut reg = ChromRegistry::new();
    let chr1 = reg.get_or_insert("chr1", 50_000);

    // Part A: norm_m = 1.0, noise_floor = 0.02.
    // - High-conf FragmentBody eff_nf_m = (1.5 * nf_m).max(0.21 * norm_m) = 0.21, post-coalescing conf >= 0.815
    let mut store = SketchStore::new(0, 1).unwrap();
    store.register_chrom_lengths(&reg);
    let mut nasc = NascentTileBuilder::new(0);
    // 1. Plus TU [2_000, 3_000) at 0.60 (< 0.604 unpaused SingleNt3Prime floor) with high mean_non_bg_p >= 0.75
    nasc.ingest_nascent_track_interval(chr1, Strand::Plus, 2_000, 3_000, 0.60);
    // 2. 360-bp Plus TU [6_500, 6_860) (>= 350 bp, >3kb from #1) at 0.60 (max_sig < 1.5),
    //    mean_non_bg_p = 0.90 >= 0.75, p_tss peak 30 bp inside TSS [6_530, 6_540) = 0.65 -> MUST be recovered!
    nasc.ingest_nascent_track_interval(chr1, Strand::Plus, 6_500, 6_860, 0.60);
    // 3. Sub-350bp Plus TU [10_500, 10_680) (180 bp) at 0.60 (max_sig < 1.5) -> MUST be rejected!
    nasc.ingest_nascent_track_interval(chr1, Strand::Plus, 10_500, 10_680, 0.60);
    // 4. Uninitiated / sub-350bp chunk [14_000, 14_320) (320 bp < 350 bp, max_sig < 1.5) -> MUST be rejected!
    nasc.ingest_nascent_track_interval(chr1, Strand::Plus, 14_000, 14_320, 0.60);
    // 5. Initiated 280-bp low-sig chunk [18_000, 18_280) (< 350 bp, max_sig < 1.5) -> MUST be rejected (no < 350 bp relaxation)!
    nasc.ingest_nascent_track_interval(chr1, Strand::Plus, 18_000, 18_280, 0.60);
    // 6. Minus TU [10_000, 11_000) at 0.64 with mnb=0.80 + crisp TSS=0.55 -> MUST be recovered!
    nasc.ingest_nascent_track_interval(chr1, Strand::Minus, 10_000, 11_000, 0.64);
    // 7. Uninitiated low-conf Minus chunk [15_000, 16_000) at 0.58 (mnb=0.58, tss=0.22 -> conf < 0.815) -> MUST be rejected!
    nasc.ingest_nascent_track_interval(chr1, Strand::Minus, 15_000, 16_000, 0.58);
    // 8. Low-rate background noise on Plus [22_000, 23_000) at 0.25 (< 0.45) -> MUST be rejected!
    nasc.ingest_nascent_track_interval(chr1, Strand::Plus, 22_000, 23_000, 0.25);
    nasc.finish_into_store(&mut store).unwrap();

    let mut calib = CohortCalibration::default();
    calib.nascent.push(NascentCalibration {
        sample_name: "gro0".into(),
        polarity: NascentPolarity::PairedTrack,
        resolution: NascentResolution::FragmentBody,
        noise_floor: 0.02,
        active_uq_norm: 1.0,
        total_signal: 5000.0,
    });
    let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();

    let boundary = BoundaryOutput {
        plus: Some(make_boundary_preds(
            Strand::Plus,
            0,
            25_000,
            &[
                (2_000, 3_000, [0.12, 0.15, 0.70, 0.03], Some((2_000, 0.50))),
                (6_500, 6_860, [0.10, 0.25, 0.62, 0.03], Some((6_530, 0.65))),
                (
                    10_500,
                    10_680,
                    [0.10, 0.20, 0.67, 0.03],
                    Some((10_530, 0.65)),
                ),
                (
                    14_000,
                    14_320,
                    [0.12, 0.10, 0.75, 0.03],
                    Some((14_000, 0.20)),
                ),
                (
                    18_000,
                    18_280,
                    [0.12, 0.18, 0.67, 0.03],
                    Some((18_010, 0.40)),
                ),
                (
                    22_000,
                    23_000,
                    [0.12, 0.08, 0.78, 0.02],
                    Some((22_000, 0.30)),
                ),
            ],
        )),
        minus: Some(make_boundary_preds(
            Strand::Minus,
            0,
            25_000,
            &[
                (
                    10_000,
                    11_000,
                    [0.20, 0.14, 0.63, 0.03],
                    Some((10_960, 0.55)),
                ),
                (
                    15_000,
                    16_000,
                    [0.42, 0.08, 0.47, 0.03],
                    Some((15_960, 0.22)),
                ),
            ],
        )),
        ..Default::default()
    };

    let tus = decode_nascent_tus(&tg, &calib, &boundary);
    assert!(
        tus.iter()
            .any(|t| t.strand == Strand::Plus && t.start == 2_000 && t.end == 3_000),
        "expected moderate-rate (0.48 < 0.604) high-conf FragmentBody TU to be recovered; got {tus:?}"
    );
    assert!(
        tus.iter()
            .any(|t| t.strand == Strand::Plus && t.start == 6_500 && t.end == 6_860),
        "expected 360-bp (>= 350 bp) high-conf FragmentBody TU at 0.48 to be recovered; got {tus:?}"
    );
    assert!(
        !tus.iter().any(|t| t.start >= 10_400 && t.end <= 10_800),
        "expected 180-bp (< 350 bp, max_sig < 1.5) FragmentBody TU to be rejected; got {tus:?}"
    );
    assert!(
        !tus.iter().any(|t| t.start >= 13_900 && t.end <= 14_400),
        "expected 320-bp (< 350 bp, max_sig < 1.5) FragmentBody chunk to be rejected; got {tus:?}"
    );
    assert!(
        !tus.iter().any(|t| t.start >= 17_900 && t.end <= 18_400),
        "expected 280-bp (< 350 bp, max_sig < 1.5) FragmentBody chunk to be rejected without <350bp relaxation; got {tus:?}"
    );
    assert!(
        tus.iter()
            .any(|t| t.strand == Strand::Minus && t.start == 10_000 && t.end == 11_000),
        "expected moderate-rate (0.58 < 0.604) moderate-conf Minus FragmentBody TU to be recovered; got {tus:?}"
    );
    assert!(
        !tus.iter()
            .any(|t| t.strand == Strand::Minus && t.start >= 14_900 && t.end <= 16_100),
        "expected 0.35 moderate-conf Minus FragmentBody chunk (< 0.56) to be rejected; got {tus:?}"
    );
    assert!(
        !tus.iter().any(|t| t.start >= 21_500),
        "expected low-rate background noise (0.25) to be rejected; got {tus:?}"
    );

    // Part B: Low-depth FragmentBody (active_uq_norm = 0.15 < 1.0, noise_floor = 0.005, signal = 0.095).
    // eff_nf_m = (1.5 * 0.005).max(0.21 * 0.15) = 0.0315; under old .max(0.05) this (0.095 < 0.108) was dropped!
    let mut low_store = SketchStore::new(0, 1).unwrap();
    low_store.register_chrom_lengths(&reg);
    let mut low_nasc = NascentTileBuilder::new(0);
    low_nasc.ingest_nascent_track_interval(chr1, Strand::Plus, 4_000, 5_000, 0.095);
    low_nasc.finish_into_store(&mut low_store).unwrap();

    let mut low_calib = CohortCalibration::default();
    low_calib.nascent.push(NascentCalibration {
        sample_name: "gro_low".into(),
        polarity: NascentPolarity::PairedTrack,
        resolution: NascentResolution::FragmentBody,
        noise_floor: 0.005,
        active_uq_norm: 0.15,
        total_signal: 500.0,
    });
    let low_tg = low_store
        .materialize_tile_group(chr1, &[0], &low_calib)
        .unwrap();
    let low_boundary = BoundaryOutput {
        plus: Some(make_boundary_preds(
            Strand::Plus,
            0,
            10_000,
            &[(4_000, 5_000, [0.12, 0.15, 0.70, 0.03], Some((4_000, 0.55)))],
        )),
        ..Default::default()
    };
    let low_tus = decode_nascent_tus(&low_tg, &low_calib, &low_boundary);
    assert_eq!(
        low_tus.len(),
        1,
        "low-depth FragmentBody TU (uq=0.15, raw=0.08) must be recovered after removing .max(0.05); got {low_tus:?}"
    );
}

#[test]
fn fragmentbody_find_active_regions_prevents_singleton_flood_when_uq_below_16_7() {
    let mut reg = ChromRegistry::new();
    let chr1 = reg.get_or_insert("chr1", 100_000);

    let mut store = SketchStore::new(0, 1).unwrap();
    store.register_chrom_lengths(&reg);
    let mut nasc = NascentTileBuilder::new(0);

    // Track with uq = 10.0 (< 16.7), nf = 0.02:
    // - strong_thresh = (2 * nf).max(0.25 * uq) = 2.5
    // - nasc_thresh = (2 * nf).max(0.16 * uq).max(0.5) = 1.6
    // 1. Isolated singleton hits at val = 1.8 (>= 1.6, < 2.5), spaced 6_000 bp apart -> MUST NOT trigger
    for pos in [5_000, 11_000, 17_000, 23_000] {
        nasc.ingest_nascent_track_interval(chr1, Strand::Plus, pos, pos + 10, 1.8);
    }
    // 2. Clustered low-rate intergenic noise at [35_000, 35_400) with val = 1.2 (< 1.6) -> MUST NOT trigger
    for pos in (35_000..35_400).step_by(40) {
        nasc.ingest_nascent_track_interval(chr1, Strand::Plus, pos, pos + 10, 1.2);
    }
    // 3. Clustered moderate-rate TU at [50_000, 50_400) with bins at val = 1.8 (>= 1.6) spaced <= 200 bp -> MUST trigger
    for pos in (50_000..50_400).step_by(40) {
        nasc.ingest_nascent_track_interval(chr1, Strand::Plus, pos, pos + 10, 1.8);
    }
    nasc.finish_into_store(&mut store).unwrap();

    let mut calib = CohortCalibration::default();
    calib.nascent.push(NascentCalibration {
        sample_name: "gro_low_uq".into(),
        polarity: NascentPolarity::PairedTrack,
        resolution: NascentResolution::FragmentBody,
        noise_floor: 0.02,
        active_uq_norm: 10.0,
        total_signal: 1000.0,
    });
    let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();
    let ext = BoundaryFeatureExtractor::new(&tg, Strand::Plus, &calib);
    let regions = ext.find_active_regions();

    assert_eq!(
        regions.len(),
        1,
        "isolated singleton 1.8 hits and sub-threshold 1.2 clusters must not flood find_active_regions; got {regions:?}"
    );
    assert!(
        regions[0].0 <= 50_000 && regions[0].1 >= 50_400,
        "clustered TU must be included in active region, got {regions:?}"
    );
}

#[test]
fn fragmentbody_local_nascent_cluster_gating_uses_0_04_vs_0_08_for_single_nt() {
    let mut reg = ChromRegistry::new();
    let chr1 = reg.get_or_insert("chr1", 120_000);

    let mut store = SketchStore::new(0, 1).unwrap();
    store.register_chrom_lengths(&reg);
    let mut nasc = NascentTileBuilder::new(0);
    // Wide 35 kb region [50_000, 85_000) with a sparse 400-bp cluster at [60_000, 60_400):
    // 10 bins of 0.55 each -> 500-bp window sum = 5.5 (mean = 0.11 = 0.055 * uq when uq = 2.0),
    // cleanly between FragmentBody threshold (0.04 * uq = 0.08) and SingleNt3Prime threshold (0.08 * uq = 0.16),
    // while region-wide mean over 35 kb is 5.5 / 3500 = 0.00157 < noise_floor (0.01).
    for p in (60_000..60_400).step_by(40) {
        nasc.ingest_nascent_track_interval(chr1, Strand::Plus, p, p + 10, 0.55);
    }
    nasc.finish_into_store(&mut store).unwrap();

    let mut calib_fb = CohortCalibration::default();
    calib_fb.nascent.push(NascentCalibration {
        sample_name: "gro".into(),
        polarity: NascentPolarity::PairedTrack,
        resolution: NascentResolution::FragmentBody,
        noise_floor: 0.01,
        active_uq_norm: 2.0,
        total_signal: 500.0,
    });
    let tg_fb = store.materialize_tile_group(chr1, &[0], &calib_fb).unwrap();
    let ext_fb = BoundaryFeatureExtractor::new(&tg_fb, Strand::Plus, &calib_fb);
    let (has_fb, tracks_fb) = ext_fb.resolve_nascent_locus_tracks(50_000, 85_000);
    assert!(
        has_fb && tracks_fb == vec![0],
        "sparse FragmentBody cluster (0.055 * uq) must pass 0.04 * uq threshold, got ({has_fb}, {tracks_fb:?})"
    );

    let mut calib_snt = calib_fb.clone();
    calib_snt.nascent[0].resolution = NascentResolution::SingleNt3Prime;
    let tg_snt = store
        .materialize_tile_group(chr1, &[0], &calib_snt)
        .unwrap();
    let ext_snt = BoundaryFeatureExtractor::new(&tg_snt, Strand::Plus, &calib_snt);
    let (has_snt, tracks_snt) = ext_snt.resolve_nascent_locus_tracks(50_000, 85_000);
    assert!(
        !has_snt && tracks_snt.is_empty(),
        "SingleNt3Prime must keep strict 0.08 * uq threshold, got ({has_snt}, {tracks_snt:?})"
    );
}

#[test]
fn mixed_fragmentbody_singlent_cohort_and_single_nt_invariance() {
    let mut reg = ChromRegistry::new();
    let chr1 = reg.get_or_insert("chr1", 50_000);

    // Part A: Mixed cohort (track 0 = FragmentBody GRO-seq, track 1 = SingleNt3Prime PRO-seq)
    let mut store_mix = SketchStore::new(0, 2).unwrap();
    store_mix.register_chrom_lengths(&reg);
    let mut n_fb = NascentTileBuilder::new(0);
    let mut n_snt = NascentTileBuilder::new(1);
    // Both tracks have unpaused flat moderate signal = 0.60 (< 0.604 unpaused SingleNt3Prime floor) on [5_000, 5_600)
    n_fb.ingest_nascent_track_interval(chr1, Strand::Plus, 5_000, 5_600, 0.60);
    n_snt.ingest_nascent_track_interval(chr1, Strand::Plus, 5_000, 5_600, 0.60);
    // Also a 360-bp TU [12_000, 12_360) at 0.60 in FragmentBody only (mean_non_bg_p=0.88, tss_peak_p=0.65)
    n_fb.ingest_nascent_track_interval(chr1, Strand::Plus, 12_000, 12_360, 0.60);
    n_fb.finish_into_store(&mut store_mix).unwrap();
    n_snt.finish_into_store(&mut store_mix).unwrap();

    let mut calib_mix = CohortCalibration::default();
    calib_mix.nascent.push(NascentCalibration {
        sample_name: "gro".into(),
        polarity: NascentPolarity::PairedTrack,
        resolution: NascentResolution::FragmentBody,
        noise_floor: 0.016,
        active_uq_norm: 1.0,
        total_signal: 5000.0,
    });
    calib_mix.nascent.push(NascentCalibration {
        sample_name: "pro".into(),
        polarity: NascentPolarity::PairedTrack,
        resolution: NascentResolution::SingleNt3Prime,
        noise_floor: 0.016,
        active_uq_norm: 1.0,
        total_signal: 5000.0,
    });
    let tg_mix = store_mix
        .materialize_tile_group(chr1, &[0], &calib_mix)
        .unwrap();
    let b_mix = BoundaryOutput {
        plus: Some(make_boundary_preds(
            Strand::Plus,
            0,
            20_000,
            &[
                (5_000, 5_600, [0.10, 0.10, 0.78, 0.02], Some((5_000, 0.60))),
                (
                    12_000,
                    12_360,
                    [0.12, 0.22, 0.63, 0.03],
                    Some((12_000, 0.65)),
                ),
            ],
        )),
        ..Default::default()
    };

    let tus_mix = decode_nascent_tus(&tg_mix, &calib_mix, &b_mix);
    let tu_long = tus_mix
        .iter()
        .find(|t| t.start == 5_000 && t.end == 5_600)
        .expect("mixed cohort must recover FragmentBody TU at 0.48");
    assert!(
        tu_long.per_sample_prob[0] >= 0.5 && tu_long.per_sample_prob[1] < 0.5,
        "FragmentBody sample 0 must be active while unpaused SingleNt3Prime sample 1 at 0.48 stays inactive; got {:?}",
        tu_long.per_sample_prob
    );
    assert_eq!(tu_long.samples_active, 1);
    assert!(
        tus_mix.iter().any(|t| t.start == 12_000 && t.end == 12_360),
        "360-bp high-conf FragmentBody TU must also be recovered in mixed cohort; got {tus_mix:?}"
    );

    // Part B: Pure SingleNt3Prime invariance (unpaused 0.48 rejected, paused initiated TU recovered)
    let mut store_pro = SketchStore::new(0, 1).unwrap();
    store_pro.register_chrom_lengths(&reg);
    let mut n_pro = NascentTileBuilder::new(0);
    n_pro.ingest_nascent_track_interval(chr1, Strand::Plus, 5_000, 5_600, 0.48);
    n_pro.ingest_nascent_track_interval(chr1, Strand::Plus, 15_000, 15_040, 2.5);
    n_pro.ingest_nascent_track_interval(chr1, Strand::Plus, 15_040, 15_600, 0.25);
    n_pro.finish_into_store(&mut store_pro).unwrap();

    let mut calib_pro = CohortCalibration::default();
    calib_pro.nascent.push(NascentCalibration {
        sample_name: "pro".into(),
        polarity: NascentPolarity::PairedTrack,
        resolution: NascentResolution::SingleNt3Prime,
        noise_floor: 0.016,
        active_uq_norm: 1.0,
        total_signal: 5000.0,
    });
    let tg_pro = store_pro
        .materialize_tile_group(chr1, &[0], &calib_pro)
        .unwrap();
    let b_pro = BoundaryOutput {
        plus: Some(make_boundary_preds(
            Strand::Plus,
            0,
            20_000,
            &[
                (5_000, 5_600, [0.10, 0.10, 0.78, 0.02], Some((5_000, 0.05))),
                (
                    15_000,
                    15_600,
                    [0.05, 0.20, 0.70, 0.05],
                    Some((15_010, 0.65)),
                ),
            ],
        )),
        ..Default::default()
    };
    let tus_pro = decode_nascent_tus(&tg_pro, &calib_pro, &b_pro);
    assert_eq!(
        tus_pro.len(),
        1,
        "SingleNt3Prime must keep rejecting unpaused 0.48 while recovering paused initiated TU; got {tus_pro:?}"
    );
    assert!(tus_pro[0].start == 15_000 && tus_pro[0].end == 15_600);
}

#[test]
fn fragmentbody_post_decode_3kb_coalescing_on_plus_and_minus_splits_only_on_strong_tandem_or_opp_tss(
) {
    let mut reg = ChromRegistry::new();
    let chr1 = reg.get_or_insert("chr1", 80_000);

    let mut store = SketchStore::new(0, 1).unwrap();
    store.register_chrom_lengths(&reg);
    let mut nasc = NascentTileBuilder::new(0);

    // Plus Scenario 1 [2_000, 4_500): moderate p_ttz=0.45 (< 0.65) and low down_tss=0.15 -> MUST coalesce!
    nasc.ingest_nascent_track_interval(chr1, Strand::Plus, 2_000, 2_500, 0.60);
    nasc.ingest_nascent_track_interval(chr1, Strand::Plus, 4_000, 4_500, 0.50);

    // Plus Scenario 2 [10_000, 12_500): high p_ttz=0.70 (>= 0.65) ONLY, low down_tss=0.15 (< 0.65) -> MUST coalesce!
    nasc.ingest_nascent_track_interval(chr1, Strand::Plus, 10_000, 10_500, 0.60);
    nasc.ingest_nascent_track_interval(chr1, Strand::Plus, 12_000, 12_500, 0.50);

    // Plus Scenario 3 [20_000, 22_500): BOTH p_ttz=0.70 (>= 0.65) AND down_tss=0.70 (>= 0.65) -> MUST stay split!
    nasc.ingest_nascent_track_interval(chr1, Strand::Plus, 20_000, 20_500, 0.60);
    nasc.ingest_nascent_track_interval(chr1, Strand::Plus, 22_000, 22_500, 0.60);

    // Plus Scenario 4 [50_000, 52_500): no TTZ & low down_tss, BUT crosses opposite-strand mature TSS -> MUST stay split!
    nasc.ingest_nascent_track_interval(chr1, Strand::Plus, 50_000, 50_500, 0.62);
    nasc.ingest_nascent_track_interval(chr1, Strand::Plus, 52_000, 52_500, 0.65);

    // Minus Scenario 5 [30_000, 32_500): p_ttz=0.70, upstream [32_000, 32_500) TSS=0.70, downstream [30_000, 30_500) TSS=0.15 -> MUST coalesce!
    nasc.ingest_nascent_track_interval(chr1, Strand::Minus, 30_000, 30_500, 0.50);
    nasc.ingest_nascent_track_interval(chr1, Strand::Minus, 32_000, 32_500, 0.60);

    // Minus Scenario 6 [40_000, 42_500): BOTH p_ttz=0.70 (>= 0.65) AND downstream [40_000, 40_500) TSS=0.70 (>= 0.65) -> MUST stay split!
    nasc.ingest_nascent_track_interval(chr1, Strand::Minus, 40_000, 40_500, 0.60);
    nasc.ingest_nascent_track_interval(chr1, Strand::Minus, 42_000, 42_500, 0.60);
    nasc.finish_into_store(&mut store).unwrap();

    let mut calib = CohortCalibration::default();
    calib.nascent.push(NascentCalibration {
        sample_name: "gro".into(),
        polarity: NascentPolarity::PairedTrack,
        resolution: NascentResolution::FragmentBody,
        noise_floor: 0.02,
        active_uq_norm: 1.0,
        total_signal: 5000.0,
    });
    let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();

    let mut plus_preds = make_boundary_preds(
        Strand::Plus,
        0,
        55_000,
        &[
            (2_000, 2_500, [0.05, 0.10, 0.82, 0.03], Some((2_000, 0.60))),
            (4_000, 4_500, [0.05, 0.02, 0.90, 0.03], Some((4_000, 0.15))),
            (
                10_000,
                10_500,
                [0.05, 0.10, 0.82, 0.03],
                Some((10_000, 0.60)),
            ),
            (
                12_000,
                12_500,
                [0.05, 0.02, 0.90, 0.03],
                Some((12_000, 0.15)),
            ),
            (
                20_000,
                20_500,
                [0.05, 0.10, 0.82, 0.03],
                Some((20_000, 0.60)),
            ),
            (
                22_000,
                22_500,
                [0.05, 0.15, 0.77, 0.03],
                Some((22_000, 0.70)),
            ),
            (
                50_000,
                50_500,
                [0.05, 0.10, 0.82, 0.03],
                Some((50_000, 0.60)),
            ),
            (
                52_000,
                52_500,
                [0.05, 0.02, 0.90, 0.03],
                Some((52_000, 0.40)),
            ),
        ],
    );
    plus_preds.p_ttz_coarse[300] = 0.45; // moderate p_ttz < 0.65 in Scenario 1
    plus_preds.p_ttz_coarse[1100] = 0.70; // high p_ttz >= 0.65 (but low down_tss) in Scenario 2
    plus_preds.p_ttz_coarse[2100] = 0.70; // high p_ttz >= 0.65 + high down_tss in Scenario 3

    let mut minus_preds = make_boundary_preds(
        Strand::Minus,
        28_000,
        45_000,
        &[
            (
                30_000,
                30_500,
                [0.05, 0.02, 0.90, 0.03],
                Some((30_480, 0.15)),
            ),
            (
                32_000,
                32_500,
                [0.05, 0.10, 0.82, 0.03],
                Some((32_480, 0.70)),
            ),
            (
                40_000,
                40_500,
                [0.05, 0.15, 0.77, 0.03],
                Some((40_480, 0.70)),
            ),
            (
                42_000,
                42_500,
                [0.05, 0.10, 0.82, 0.03],
                Some((42_480, 0.60)),
            ),
        ],
    );
    minus_preds.p_ttz_coarse[(31_000 - 28_000) / 10] = 0.70;
    minus_preds.p_ttz_coarse[(41_000 - 28_000) / 10] = 0.70;

    let boundary = BoundaryOutput {
        plus: Some(plus_preds),
        minus: Some(minus_preds),
        ..Default::default()
    };

    // Pass an opposite-strand mature gene TSS inside Scenario 4 gap [50_500, 52_000)
    let mut calib_with_rna = calib.clone();
    calib_with_rna.rna.push(RnaCalibration::default());
    let mature = vec![MatureGeneRef {
        gene_id: Some("OPP_GENE".into()),
        chrom_id: chr1,
        start: 49_000,
        end: 51_000,
        strand: Strand::Minus,
        tss: 51_000,
    }];
    let tus = decode_nascent_tus_with_mature(&tg, &calib_with_rna, &boundary, &mature);

    let sc1: Vec<_> = tus
        .iter()
        .filter(|t| t.strand == Strand::Plus && t.start >= 2_000 && t.end <= 4_500)
        .collect();
    assert_eq!(
        sc1.len(),
        1,
        "Plus <= 3000 bp gap with moderate p_ttz < 0.65 must coalesce; got {sc1:?}"
    );
    assert_eq!((sc1[0].start, sc1[0].end), (2_000, 4_500));
    assert!(
        (sc1[0].nascent_rate - 0.55).abs() < 0.02,
        "coalesced nascent_rate must preserve active-length mean (~0.55), got {}",
        sc1[0].nascent_rate
    );

    let sc2: Vec<_> = tus
        .iter()
        .filter(|t| t.strand == Strand::Plus && t.start >= 10_000 && t.end <= 12_500)
        .collect();
    assert_eq!(
        sc2.len(),
        1,
        "Plus gap with p_ttz >= 0.65 alone (down_tss < 0.65) must coalesce; got {sc2:?}"
    );

    let sc3: Vec<_> = tus
        .iter()
        .filter(|t| t.strand == Strand::Plus && t.start >= 20_000 && t.end <= 22_500)
        .collect();
    assert_eq!(
        sc3.len(),
        2,
        "Plus gap with BOTH p_ttz >= 0.65 AND down_tss >= 0.65 must stay split; got {sc3:?}"
    );

    let sc4: Vec<_> = tus
        .iter()
        .filter(|t| t.strand == Strand::Plus && t.start >= 50_000 && t.end <= 52_500)
        .collect();
    assert_eq!(
        sc4.len(),
        2,
        "Plus gap crossing opposite-strand mature TSS must stay split; got {sc4:?}"
    );

    let sc5: Vec<_> = tus
        .iter()
        .filter(|t| t.strand == Strand::Minus && t.start >= 30_000 && t.end <= 32_500)
        .collect();
    assert_eq!(
        sc5.len(),
        1,
        "Minus gap with low downstream TSS (< 0.65) must coalesce even when upstream TSS is high; got {sc5:?}"
    );
    assert_eq!((sc5[0].start, sc5[0].end), (30_000, 32_500));

    let sc6: Vec<_> = tus
        .iter()
        .filter(|t| t.strand == Strand::Minus && t.start >= 40_000 && t.end <= 42_500)
        .collect();
    assert_eq!(
        sc6.len(),
        2,
        "Minus gap with BOTH p_ttz >= 0.65 AND downstream TSS >= 0.65 must stay split; got {sc6:?}"
    );

    // Verify GRO-seq FragmentBody BAM reads continue to classify as FragmentBody
    let mut gro_acc = NascentCalibAccumulator::new("gro_body", false);
    for w_idx in 0..12u32 {
        let base = 8_192 + w_idx * 4_096;
        for off in 100..1500 {
            gro_acc.observe_read(&make_bam_read(
                chr1,
                base + off,
                base + off + 50,
                RawOrient::R1Fwd,
            ));
        }
    }
    let gro_summary = gro_acc.finalize(&[], &reg);
    assert_eq!(
        gro_summary.calibration.resolution,
        NascentResolution::FragmentBody
    );
}

#[test]
fn state3_never_merges_into_state12_and_zero_signal_state3_is_penalized() {
    let mut reg = ChromRegistry::new();
    let chr1 = reg.get_or_insert("chr1", 30_000);

    let mut store = SketchStore::new(0, 1).unwrap();
    store.register_chrom_lengths(&reg);
    let mut nasc = NascentTileBuilder::new(0);
    // Sense gene body starts sharply at 5_000..7_000 (ZERO sense signal in upstream 4_100..5_000!)
    nasc.ingest_nascent_track_interval(chr1, Strand::Plus, 5_000, 5_150, 2.5);
    nasc.ingest_nascent_track_interval(chr1, Strand::Plus, 5_150, 7_000, 1.0);
    // Distinct true sense-strand unstable divergent TU at 15_000..15_500 followed immediately by
    // an elongating body at 15_500..17_500 (both with active sense signal).
    nasc.ingest_nascent_track_interval(chr1, Strand::Plus, 15_000, 15_500, 1.2);
    nasc.ingest_nascent_track_interval(chr1, Strand::Plus, 15_500, 17_500, 1.2);
    nasc.finish_into_store(&mut store).unwrap();

    let mut calib = CohortCalibration::default();
    calib.nascent.push(NascentCalibration {
        sample_name: "gro".into(),
        polarity: NascentPolarity::PairedTrack,
        resolution: NascentResolution::FragmentBody,
        noise_floor: 0.02,
        active_uq_norm: 1.0,
        total_signal: 5000.0,
    });
    let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();

    let boundary = BoundaryOutput {
        plus: Some(make_boundary_preds(
            Strand::Plus,
            0,
            20_000,
            &[
                // Spurious upstream State 3 with ZERO sense signal must NOT extend the 5_000 gene TSS upstream
                (4_100, 5_000, [0.05, 0.02, 0.03, 0.90], Some((4_100, 0.20))),
                (5_000, 5_150, [0.03, 0.85, 0.10, 0.02], Some((5_000, 0.85))),
                (5_150, 7_000, [0.03, 0.04, 0.91, 0.02], None),
                // Adjacent active State 3 + active State 1/2 must stay split as two separate TUs
                (
                    15_000,
                    15_500,
                    [0.04, 0.04, 0.04, 0.88],
                    Some((15_000, 0.80)),
                ),
                (
                    15_500,
                    15_650,
                    [0.03, 0.85, 0.10, 0.02],
                    Some((15_500, 0.85)),
                ),
                (15_650, 17_500, [0.03, 0.04, 0.91, 0.02], None),
            ],
        )),
        ..Default::default()
    };

    let tus = decode_nascent_tus(&tg, &calib, &boundary);
    let g1 = tus
        .iter()
        .find(|t| t.start <= 5_100 && t.end >= 6_900)
        .expect("expected main gene TU at [5000, 7000)");
    assert_eq!(
        g1.start, 5_000,
        "upstream zero-signal State 3 must not pull gene TSS upstream of 5_000; got {g1:?}"
    );
    let pair: Vec<_> = tus
        .iter()
        .filter(|t| t.start >= 14_900 && t.end <= 17_600)
        .collect();
    assert_eq!(
        pair.len(),
        2,
        "adjacent active State 3 and State 1/2 segments must stay separate; got {pair:?}"
    );
    assert_eq!((pair[0].start, pair[0].end), (15_000, 15_500));
    assert_eq!((pair[1].start, pair[1].end), (15_500, 17_500));
}
