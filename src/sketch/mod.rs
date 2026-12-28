//! Streaming fixed 2 Mb genomic tile sketches, CrossTileBridge merging, and zstd spill.

pub mod codec;
pub mod long_read;
pub mod nascent;
pub mod rna;
pub mod store;

pub use codec::{
    decode_nascent_tile_zst, decode_sample_tile_zst, decode_tile_sketch_zst,
    encode_nascent_tile_zst, encode_sample_tile_zst, encode_tile_sketch_zst,
    estimate_nascent_tile_bytes, estimate_sample_tile_bytes,
};
pub use long_read::{
    decode_long_read_tile_zst, encode_long_read_tile_zst, estimate_long_read_tile_bytes,
    extract_verified_lr_tes_clusters, merge_two_long_read_tiles, LongReadCalibAccumulator,
    LongReadTileBuilder, VerifiedLrTesCluster, LONG_READ_END_CLUSTER_TOL_BP,
};
pub use nascent::{merge_sorted_pos_vals, sum_sorted_pos_vals, NascentTileBuilder};
pub use rna::{
    compress_intervals_to_rle, concat_coalesce_rle, merge_sorted_read_ends, sum_rle_slices,
    RnaTileBuilder,
};
pub use store::{SketchStore, DEFAULT_SPILL_BYTES, MAX_JUNC_GROUP_TILES, MAX_TILES_PER_GROUP};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{
        AlignedRead, ChromRegistry, CohortCalibration, JunctionKey, NascentCalibration,
        NascentPolarity, NascentResolution, RawOrient, RnaCalibration, Strand, StrandMode,
        TILE_SIZE,
    };
    use smallvec::smallvec;

    fn make_read(
        chrom_id: usize,
        start: u32,
        end: u32,
        blocks: Vec<(u32, u32)>,
        introns: Vec<(u32, u32)>,
        raw_orient: RawOrient,
        nh: u16,
    ) -> AlignedRead {
        let n_introns = introns.len();
        AlignedRead {
            chrom_id,
            start,
            end,
            blocks: blocks.into_iter().collect(),
            introns: introns.into_iter().collect(),
            left_overhangs: smallvec![10; n_introns],
            right_overhangs: smallvec![10; n_introns],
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

    #[test]
    fn rle_compression_and_coalescing() {
        let intervals = vec![
            (100, 150, 1.0),
            (120, 180, 0.5),
            (180, 200, 1.5), // adjacent with 1.5 == (120..180? no: 120..150 is 1.5, 150..180 is 0.5)
            (150, 180, 1.0), // brings 150..180 up to 1.5 so 120..200 coalesces to 1.5!
        ];
        let rle = compress_intervals_to_rle(&intervals);
        assert_eq!(rle, vec![(100, 120, 1.0), (120, 200, 1.5)]);
    }

    #[test]
    fn rna_cross_tile_bridge_and_zero_clip_merging() {
        let mut chrom_reg = ChromRegistry::new();
        let chr1 = chrom_reg.get_or_insert("chr1", 6_500_000);

        let mut store = SketchStore::with_spill_limit(1, 0, 1_000_000).unwrap();
        store.register_chrom_lengths(&chrom_reg);

        let mut builder = RnaTileBuilder::new(0);

        // Read 1 in tile 0 (0..2_000_000) with a giant intron spanning into tile 2 (4_000_000+)!
        let r1 = make_read(
            chr1,
            1_999_900,
            4_000_100,
            vec![(1_999_900, 1_999_950), (4_000_050, 4_000_100)],
            vec![(1_999_950, 4_000_050)],
            RawOrient::R1Rev,
            1,
        );
        // Read 2 spanning tile 0 -> tile 1 boundary continuously.
        let r2 = make_read(
            chr1,
            1_999_980,
            2_000_020,
            vec![(1_999_980, 2_000_020)],
            vec![],
            RawOrient::R2Fwd,
            1,
        );
        // Disconnected read in tile 3 (6_000_000..6_500_000) should stay separate.
        let r3 = make_read(
            chr1,
            6_000_100,
            6_000_200,
            vec![(6_000_100, 6_000_200)],
            vec![],
            RawOrient::R1Fwd,
            2,
        );

        builder.ingest_read_streaming(&r1, &mut store).unwrap();
        builder.ingest_read_streaming(&r2, &mut store).unwrap();
        builder.ingest_read_streaming(&r3, &mut store).unwrap();
        builder.finish_into_store(&mut store).unwrap();

        let groups = store.build_tile_groups(&chrom_reg);
        assert_eq!(groups, vec![(chr1, vec![0, 1, 2]), (chr1, vec![3])]);

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            sample_name: "s0".into(),
            strand_mode: StrandMode::Rf,
            ..Default::default()
        });

        let tg0 = store
            .materialize_tile_group(chr1, &groups[0].1, &calib)
            .unwrap();
        assert_eq!(tg0.start, 0);
        assert_eq!(tg0.end, 3 * TILE_SIZE);

        let (sense_plus, anti_plus) = tg0.rna_sense_antisense_cov(0, Strand::Plus, &calib);
        assert!(anti_plus.is_empty());
        // r2 covered [1_999_980, 2_000_020) across boundary 2_000_000 -> coalesced into one segment!
        assert_eq!(
            sense_plus,
            vec![
                (1_999_900, 1_999_950, 1.0),
                (1_999_980, 2_000_020, 1.0),
                (4_000_050, 4_000_100, 1.0),
            ]
        );

        let juncs = tg0.rna_resolved_junctions(0, &calib);
        assert_eq!(juncs.len(), 1);
        assert_eq!(
            juncs[0].0,
            JunctionKey {
                donor: 1_999_950,
                acceptor: 4_000_050,
                strand: Strand::Plus,
            }
        );

        let tg1 = store
            .materialize_tile_group(chr1, &groups[1].1, &calib)
            .unwrap();
        assert_eq!(tg1.start, 3 * TILE_SIZE);
        assert_eq!(tg1.end, 6_500_000);
        let (sense_minus, _) = tg1.rna_sense_antisense_cov(0, Strand::Minus, &calib);
        assert_eq!(sense_minus, vec![(6_000_100, 6_000_200, 0.5)]);
    }

    #[test]
    fn zstd_spill_roundtrip_and_phased_mates() {
        let mut chrom_reg = ChromRegistry::new();
        let chr1 = chrom_reg.get_or_insert("chr1", 5_000_000);

        // Force aggressive spill with 64-byte limit!
        let mut store = SketchStore::with_spill_limit(1, 1, 64).unwrap();
        store.register_chrom_lengths(&chrom_reg);

        let mut rna = RnaTileBuilder::new(0);
        // Paired-end mates sharing 2 junctions (R1 has j0, R2 has j1) in tile 0.
        let mut m1 = make_read(
            chr1,
            100,
            300,
            vec![(100, 150), (250, 300)],
            vec![(150, 250)],
            RawOrient::R1Rev,
            1,
        );
        m1.is_paired = true;
        m1.is_proper_pair = true;
        m1.mate_chrom_id = Some(chr1);
        m1.mate_start = Some(400);

        let mut m2 = make_read(
            chr1,
            400,
            600,
            vec![(400, 450), (550, 600)],
            vec![(450, 550)],
            RawOrient::R2Fwd,
            1,
        );
        m2.is_paired = true;
        m2.is_proper_pair = true;
        m2.mate_chrom_id = Some(chr1);
        m2.mate_start = Some(100);

        // Tile 1 read to force flush of tile 0 during streaming.
        let r_t1 = make_read(
            chr1,
            2_500_000,
            2_500_100,
            vec![(2_500_000, 2_500_100)],
            vec![],
            RawOrient::R1Rev,
            1,
        );

        rna.ingest_read_streaming(&m1, &mut store).unwrap();
        rna.ingest_read_streaming(&m2, &mut store).unwrap();
        rna.ingest_read_streaming(&r_t1, &mut store).unwrap();
        rna.finish_into_store(&mut store).unwrap();

        // Nascent BAM + track ingestion + spill
        let mut nasc = NascentTileBuilder::new(0);
        let nr = make_read(
            chr1,
            120,
            160,
            vec![(120, 160)],
            vec![],
            RawOrient::R1Rev,
            1,
        );
        nasc.ingest_nascent_bam_read(&nr);
        nasc.finish_into_store(&mut store).unwrap();

        assert!(
            store.spilled_tile_count() >= 2,
            "expected spilled tiles, got {}",
            store.spilled_tile_count()
        );
        assert!(store.in_memory_bytes() <= 64);

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            strand_mode: StrandMode::Rf,
            ..Default::default()
        });
        calib.nascent.push(NascentCalibration {
            polarity: NascentPolarity::AntisenseR1,
            resolution: NascentResolution::SingleNt3Prime,
            ..Default::default()
        });

        let tg0 = store.materialize_tile_group(chr1, &[0], &calib).unwrap();
        assert_eq!(tg0.rna_samples[0].junctions.len(), 2);
        assert_eq!(tg0.rna_samples[0].phased_subpaths.len(), 1);
        assert_eq!(tg0.rna_samples[0].phased_subpaths[0].0.as_slice(), &[0, 1]);
        assert_eq!(tg0.rna_samples[0].phased_subpaths[0].1, 1);

        // AntisenseR1 + SingleNt3Prime for R1Rev over [120, 160) -> Plus strand active 3' at 159!
        let nasc_plus_1bp = tg0.nascent_active_1bp(0, Strand::Plus, &calib);
        assert_eq!(nasc_plus_1bp, vec![(159, 1.0)]);
        assert_eq!(
            tg0.nascent_active_1bp_slice(0, Strand::Plus, &calib),
            Some(nasc_plus_1bp.as_slice())
        );
        assert_eq!(
            tg0.nascent_active_1bp_slice(0, Strand::Unstranded, &calib),
            None
        );
        let nasc_plus_10bp = tg0.nascent_active_10bp(0, Strand::Plus, &calib);
        assert_eq!(nasc_plus_10bp, vec![(150, 0.1)]);
    }

    #[test]
    fn nascent_paired_track_boundary_margin_bridge() {
        let mut chrom_reg = ChromRegistry::new();
        let chr1 = chrom_reg.get_or_insert("chr1", 4_000_000);

        let mut store = SketchStore::new(0, 1).unwrap();
        store.register_chrom_lengths(&chrom_reg);

        let mut nasc = NascentTileBuilder::new(0);
        // Interval ends 5 bp before 2_000_000 (within BOUNDARY_BRIDGE_MARGIN = 10)
        // and another starts 4 bp after 2_000_000.
        nasc.ingest_nascent_track_intervals(
            chr1,
            Strand::Plus,
            &[(1_999_980, 1_999_995, -2.5), (2_000_004, 2_000_020, 3.0)],
        );
        nasc.finish_into_store(&mut store).unwrap();

        let groups = store.build_tile_groups(&chrom_reg);
        assert_eq!(groups, vec![(chr1, vec![0, 1])]);

        let mut calib = CohortCalibration::default();
        calib.nascent.push(NascentCalibration {
            polarity: NascentPolarity::PairedTrack,
            resolution: NascentResolution::FragmentBody,
            ..Default::default()
        });
        let tg = store
            .materialize_tile_group(chr1, &groups[0].1, &calib)
            .unwrap();
        let sig_1bp = tg.nascent_active_1bp(0, Strand::Plus, &calib);
        assert_eq!(sig_1bp.len(), 15 + 16);
        assert_eq!(sig_1bp[0], (1_999_980, 2.5));
        assert_eq!(*sig_1bp.last().unwrap(), (2_000_019, 3.0));
    }

    #[test]
    fn cross_tile_phased_subpath_and_tile_codec_roundtrip() {
        let mut chrom_reg = ChromRegistry::new();
        let chr1 = chrom_reg.get_or_insert("chr1", 4_500_000);

        let mut store = SketchStore::with_spill_limit(1, 0, 128).unwrap();
        store.register_chrom_lengths(&chrom_reg);

        let mut rna = RnaTileBuilder::new(0);
        // Single read spanning two introns where j0 donor is in tile 0 and j1 donor is in tile 1!
        let r = make_read(
            chr1,
            1_999_800,
            2_000_300,
            vec![
                (1_999_800, 1_999_850),
                (2_000_050, 2_000_100),
                (2_000_250, 2_000_300),
            ],
            vec![(1_999_850, 2_000_050), (2_000_100, 2_000_250)],
            RawOrient::R1Fwd,
            1,
        );
        rna.ingest_read_streaming(&r, &mut store).unwrap();
        rna.finish_into_store(&mut store).unwrap();

        let groups = store.build_tile_groups(&chrom_reg);
        assert_eq!(groups, vec![(chr1, vec![0, 1])]);

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            strand_mode: StrandMode::Fr,
            ..Default::default()
        });
        let tg = store
            .materialize_tile_group(chr1, &groups[0].1, &calib)
            .unwrap();
        assert_eq!(tg.rna_samples[0].junctions.len(), 2);
        assert_eq!(tg.rna_samples[0].phased_subpaths.len(), 1);
        assert_eq!(tg.rna_samples[0].phased_subpaths[0].0.as_slice(), &[0, 1]);
        assert_eq!(tg.rna_samples[0].phased_subpaths[0].1, 1);

        // Verify full TileSketch zstd codec roundtrip.
        let t0 = store.load_tile(chr1, 0).unwrap();
        let mut buf = Vec::new();
        encode_tile_sketch_zst(&mut buf, &t0).unwrap();
        let decoded = decode_tile_sketch_zst(buf.as_slice()).unwrap();
        assert_eq!(t0, decoded);
    }

    #[test]
    fn tile_group_caps_unspliced_chains_but_preserves_spanning_junctions() {
        let mut chrom_reg = ChromRegistry::new();
        let cap = MAX_TILES_PER_GROUP as u32;
        let num_tiles = cap * 3 + 1;
        let chr1 = chrom_reg.get_or_insert("chr1", num_tiles * TILE_SIZE);

        let mut store = SketchStore::new(1, 0).unwrap();
        assert_eq!(store.spill_bytes_limit(), DEFAULT_SPILL_BYTES);
        assert_eq!(store.spill_bytes_limit(), 16 * 1024 * 1024 * 1024);
        store.register_chrom_lengths(&chrom_reg);

        let mut rna = RnaTileBuilder::new(0);
        // Unspliced coverage crossing every 2 Mb boundary across all tiles.
        for k in 1..num_tiles {
            let b = k * TILE_SIZE;
            let r = make_read(
                chr1,
                b - 20,
                b + 20,
                vec![(b - 20, b + 20)],
                vec![],
                RawOrient::R1Fwd,
                1,
            );
            rna.ingest_read(&r);
        }
        rna.finish_into_store(&mut store).unwrap();

        let groups = store.build_tile_groups(&chrom_reg);
        assert_eq!(
            groups,
            vec![
                (chr1, (0..cap).collect()),
                (chr1, (cap..2 * cap).collect()),
                (chr1, (2 * cap..3 * cap).collect()),
                (chr1, vec![3 * cap]),
            ]
        );

        // Now add a spanning splice junction across boundary `cap * TILE_SIZE`:
        // tile `cap` must stay merged with `0..cap`, then break at boundary `cap + 1`
        // (since group len >= MAX_TILES_PER_GROUP and boundary `cap + 1` is unspliced)!
        let b_cap = cap * TILE_SIZE;
        let mut rna2 = RnaTileBuilder::new(0);
        let j_read = make_read(
            chr1,
            b_cap - 100,
            b_cap + 100,
            vec![(b_cap - 100, b_cap - 50), (b_cap + 50, b_cap + 100)],
            vec![(b_cap - 50, b_cap + 50)],
            RawOrient::R1Fwd,
            1,
        );
        rna2.ingest_read(&j_read);
        rna2.finish_into_store(&mut store).unwrap();

        let groups_with_junc = store.build_tile_groups(&chrom_reg);
        assert_eq!(
            groups_with_junc,
            vec![
                (chr1, (0..cap + 1).collect()),
                (chr1, (cap + 1..2 * cap + 1).collect()),
                (chr1, (2 * cap + 1..num_tiles).collect()),
            ]
        );

        // Verify flush_spill_to_budget(0) drains all in-memory tiles to disk.
        assert!(store.in_memory_bytes() > 0);
        store.flush_spill_to_budget(0).unwrap();
        assert_eq!(store.in_memory_bytes(), 0);
        assert_eq!(store.spilled_tile_count(), num_tiles as usize);
        let calib = CohortCalibration::default();
        let tg0 = store
            .materialize_tile_group(chr1, &groups_with_junc[0].1, &calib)
            .unwrap();
        assert_eq!(tg0.tile_indices, (0..cap + 1).collect::<Vec<u32>>());
    }

    #[test]
    fn tile_group_enforces_max_junc_group_tiles_hard_cap() {
        let mut chrom_reg = ChromRegistry::new();
        let num_tiles = (MAX_JUNC_GROUP_TILES as u32) + 3;
        let chr1 = chrom_reg.get_or_insert("chr1", num_tiles * TILE_SIZE);

        let mut store = SketchStore::new(1, 0).unwrap();
        assert_eq!(store.spill_bytes_limit(), DEFAULT_SPILL_BYTES);
        assert_eq!(store.spill_bytes_limit(), 16 * 1024 * 1024 * 1024);
        store.register_chrom_lengths(&chrom_reg);

        let mut rna = RnaTileBuilder::new(0);
        for k in 1..num_tiles {
            let b = k * TILE_SIZE;
            let r = make_read(
                chr1,
                b - 100,
                b + 100,
                vec![(b - 100, b - 50), (b + 50, b + 100)],
                vec![(b - 50, b + 50)],
                RawOrient::R1Fwd,
                1,
            );
            rna.ingest_read(&r);
        }
        rna.finish_into_store(&mut store).unwrap();

        let groups = store.build_tile_groups(&chrom_reg);
        assert_eq!(
            groups,
            vec![
                (chr1, (0..MAX_JUNC_GROUP_TILES as u32).collect()),
                (chr1, (MAX_JUNC_GROUP_TILES as u32..num_tiles).collect()),
            ]
        );
    }

    #[test]
    fn qname_hash_prevents_chimeric_mate_cross_pairing_at_identical_pileup_coords() {
        use crate::io::fnv1a_hash_64;

        let mut chrom_reg = ChromRegistry::new();
        let chr1 = chrom_reg.get_or_insert("chr1", 100_000);
        let mut store = SketchStore::new(1, 0).unwrap();
        store.register_chrom_lengths(&chrom_reg);

        let mut rna = RnaTileBuilder::new(0);

        // Two distinct isoforms sharing IDENTICAL (left=100, right=500) mate start pileup coordinates,
        // arriving in interleaved order: isoA_R1, isoB_R1, isoB_R2, isoA_R2!
        let make_mate = |qname: &str,
                         start: u32,
                         mate_start: u32,
                         blocks: Vec<(u32, u32)>,
                         introns: Vec<(u32, u32)>,
                         orient: RawOrient,
                         proper: bool| {
            let mut r = make_read(
                chr1,
                start,
                blocks.last().unwrap().1,
                blocks,
                introns,
                orient,
                1,
            );
            r.is_paired = true;
            r.is_proper_pair = proper;
            r.mate_chrom_id = Some(chr1);
            r.mate_start = Some(mate_start);
            r.qname_hash = fnv1a_hash_64(qname.as_bytes());
            r
        };

        // Isoform A: jA1=(150,250) + jA2=(550,650)
        // Isoform B: jB1=(150,300) + jB2=(550,700)
        let a_r1 = make_mate(
            "pair_A",
            100,
            500,
            vec![(100, 150), (250, 320)],
            vec![(150, 250)],
            RawOrient::R1Fwd,
            true,
        );
        let b_r1 = make_mate(
            "pair_B",
            100,
            500,
            vec![(100, 150), (300, 350)],
            vec![(150, 300)],
            RawOrient::R1Fwd,
            true,
        );
        let b_r2 = make_mate(
            "pair_B",
            500,
            100,
            vec![(500, 550), (700, 760)],
            vec![(550, 700)],
            RawOrient::R2Rev,
            true,
        );
        let a_r2 = make_mate(
            "pair_A",
            500,
            100,
            vec![(500, 550), (650, 710)],
            vec![(550, 650)],
            RawOrient::R2Rev,
            true,
        );

        for r in [&a_r1, &b_r1, &b_r2, &a_r2] {
            rna.ingest_read_streaming(r, &mut store).unwrap();
        }
        rna.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            strand_mode: StrandMode::Fr,
            ..Default::default()
        });
        let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();
        let sk = &tg.rna_samples[0];
        // Sorted junctions: 0=(150,250) [A1], 1=(150,300) [B1], 2=(550,650) [A2], 3=(550,700) [B2]
        assert_eq!(sk.junctions.len(), 4);
        assert_eq!(sk.phased_subpaths.len(), 2);
        let chains: Vec<&[u32]> = sk
            .phased_subpaths
            .iter()
            .map(|(c, _)| c.as_slice())
            .collect();
        // Exact true pairs ONLY: [0, 2] (A1+A2) and [1, 3] (B1+B2); zero chimeras [0,3] or [1,2]!
        assert_eq!(chains, vec![&[0u32, 2][..], &[1u32, 3][..]]);
    }

    #[test]
    fn long_intron_non_proper_convergent_mates_phase_while_discordant_rejected() {
        use crate::io::fnv1a_hash_64;

        let mut chrom_reg = ChromRegistry::new();
        let chr1 = chrom_reg.get_or_insert("chr1", 200_000);
        let mut store = SketchStore::new(1, 0).unwrap();
        store.register_chrom_lengths(&chrom_reg);

        let mut rna = RnaTileBuilder::new(0);
        // Convergent pair spanning 40 kb with is_proper_pair = false (aligner cleared 0x2 on long intron)
        let mut r1 = make_read(
            chr1,
            1000,
            1300,
            vec![(1000, 1050), (1250, 1300)],
            vec![(1050, 1250)],
            RawOrient::R1Fwd,
            1,
        );
        r1.is_paired = true;
        r1.is_proper_pair = false;
        r1.mate_chrom_id = Some(chr1);
        r1.mate_start = Some(41_000);
        r1.qname_hash = fnv1a_hash_64(b"long_conv");

        let mut r2 = make_read(
            chr1,
            41_000,
            41_300,
            vec![(41_000, 41_050), (41_250, 41_300)],
            vec![(41_050, 41_250)],
            RawOrient::R2Rev,
            1,
        );
        r2.is_paired = true;
        r2.is_proper_pair = false;
        r2.mate_chrom_id = Some(chr1);
        r2.mate_start = Some(1000);
        r2.qname_hash = fnv1a_hash_64(b"long_conv");

        // Discordant same-strand pair with is_proper_pair = false -> must NOT pair!
        let mut d1 = make_read(
            chr1,
            5000,
            5300,
            vec![(5000, 5050), (5250, 5300)],
            vec![(5050, 5250)],
            RawOrient::R1Fwd,
            1,
        );
        d1.is_paired = true;
        d1.is_proper_pair = false;
        d1.mate_chrom_id = Some(chr1);
        d1.mate_start = Some(45_000);
        d1.qname_hash = fnv1a_hash_64(b"disc_pair");

        let mut d2 = make_read(
            chr1,
            45_000,
            45_300,
            vec![(45_000, 45_050), (45_250, 45_300)],
            vec![(45_050, 45_250)],
            RawOrient::R2Fwd, // same strand as d1 -> not convergent!
            1,
        );
        d2.is_paired = true;
        d2.is_proper_pair = false;
        d2.mate_chrom_id = Some(chr1);
        d2.mate_start = Some(5000);
        d2.qname_hash = fnv1a_hash_64(b"disc_pair");

        for r in [&r1, &d1, &r2, &d2] {
            rna.ingest_read_streaming(r, &mut store).unwrap();
        }
        rna.finish_into_store(&mut store).unwrap();

        let calib = CohortCalibration::default();
        let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();
        let sk = &tg.rna_samples[0];
        assert_eq!(sk.phased_subpaths.len(), 1);
        // Junctions: 0=(1050,1250), 1=(5050,5250), 2=(41050,41250), 3=(45050,45250)
        assert_eq!(sk.phased_subpaths[0].0.as_slice(), &[0, 2]);
        assert_eq!(sk.phased_subpaths[0].1, 1);
    }

    #[test]
    fn long_read_tile_builder_and_sketch_store_roundtrip_deterministically_across_tiles_and_spill()
    {
        let mut chrom_reg = ChromRegistry::new();
        let chr1 = chrom_reg.get_or_insert("chr1", 6_500_000);

        let run_once = |reverse_tie_order: bool| {
            // Tiny 64-byte spill limit forces zstd spill of every tile!
            let mut store = SketchStore::with_spill_limit(0, 0, 64)
                .unwrap()
                .with_long_reads(1);
            store.register_chrom_lengths(&chrom_reg);

            let mut lr = LongReadTileBuilder::new(0);
            let mut calib_acc = LongReadCalibAccumulator::new("pb_sample");

            // Giant 2.1 Mb spliced long read spanning tile 0 -> tile 1 -> tile 2!
            let mut r_a = make_read(
                chr1,
                1_999_000,
                4_001_000,
                vec![(1_999_000, 1_999_500), (4_000_500, 4_001_000)],
                vec![(1_999_500, 4_000_500)],
                RawOrient::R1Fwd,
                1,
            );
            r_a.xs_strand = Some(Strand::Plus);
            r_a.polya_softclip_3p = 12;

            // Second read on same intron chain with slight 5'/3' jitter (within ±50 bp -> collapses!)
            let mut r_b = make_read(
                chr1,
                1_999_010,
                4_000_990,
                vec![(1_999_010, 1_999_500), (4_000_500, 4_000_990)],
                vec![(1_999_500, 4_000_500)],
                RawOrient::R1Fwd,
                1,
            );
            r_b.xs_strand = Some(Strand::Plus);

            // Disconnected minus-strand read in tile 3 (6_000_000..6_500_000)
            let mut r_t3 = make_read(
                chr1,
                6_000_100,
                6_001_500,
                vec![(6_000_100, 6_000_600), (6_001_000, 6_001_500)],
                vec![(6_000_600, 6_001_000)],
                RawOrient::R1Rev,
                1,
            );
            r_t3.xs_strand = Some(Strand::Minus);
            r_t3.polya_softclip_5p = 15;

            let seq_reads = if reverse_tie_order {
                vec![r_b, r_a, r_t3]
            } else {
                vec![r_a, r_b, r_t3]
            };
            for r in &seq_reads {
                calib_acc.observe_read(r);
                lr.ingest_read_streaming(r, &mut store).unwrap();
            }
            lr.finish_into_store(&mut store).unwrap();

            assert!(store.spilled_tile_count() >= 2);
            assert!(store.in_memory_bytes() <= 64);

            let lr_calib = calib_acc.finalize();
            let mut calib = CohortCalibration::default();
            calib.long_reads.push(lr_calib.clone());

            let groups = store.build_tile_groups(&chrom_reg);
            let tg0 = store
                .materialize_tile_group(chr1, &groups[0].1, &calib)
                .unwrap();
            let tg1 = store
                .materialize_tile_group(chr1, &groups[1].1, &calib)
                .unwrap();

            // Verify raw zstd codec byte-exact roundtrip
            let mut enc = Vec::new();
            encode_long_read_tile_zst(&mut enc, &tg0.long_read_samples[0]).unwrap();
            let dec = decode_long_read_tile_zst(enc.as_slice()).unwrap();
            assert_eq!(tg0.long_read_samples[0], dec);

            (lr_calib, groups, tg0, tg1, enc)
        };

        let (cal1, g1, tg0_1, tg1_1, enc1) = run_once(false);
        let (cal2, g2, tg0_2, tg1_2, enc2) = run_once(true);

        // Bit-identical determinism independent of tie ordering!
        assert_eq!(cal1, cal2);
        assert_eq!(g1, g2);
        assert_eq!(tg0_1, tg0_2);
        assert_eq!(tg1_1, tg1_2);
        assert_eq!(enc1, enc2);

        // Tiles 0, 1, 2 merged via cross-tile spanning intron bridge; tile 3 stayed separate.
        assert_eq!(g1, vec![(chr1, vec![0, 1, 2]), (chr1, vec![3])]);
        assert_eq!(cal1.read_count, 3);
        assert!((cal1.spliced_frac - 1.0).abs() < 1e-6);
        assert!((cal1.polya_frac - 2.0 / 3.0).abs() < 1e-5);
        assert!(cal1.median_read_len >= 980.0 && cal1.median_read_len <= 1010.0);

        let chains0 = &tg0_1.long_read_samples[0].chains;
        assert_eq!(chains0.len(), 1);
        assert_eq!(chains0[0].support, 2.0);
        assert_eq!(chains0[0].polya_support, 1.0);
        assert_eq!(chains0[0].start, 1_999_005);
        assert_eq!(chains0[0].end, 4_000_995);
        assert_eq!(chains0[0].introns.as_slice(), &[(1_999_500, 4_000_500)]);

        let chains1 = &tg1_1.long_read_samples[0].chains;
        assert_eq!(chains1.len(), 1);
        assert_eq!(chains1[0].strand, Strand::Minus);
        assert_eq!(chains1[0].polya_support, 1.0);
    }

    #[test]
    fn cross_tile_hashed_mate_pair_survives_tile_flush_without_dropping_subpath() {
        use crate::io::fnv1a_hash_64;

        let mut chrom_reg = ChromRegistry::new();
        let chr1 = chrom_reg.get_or_insert("chr1", 4_500_000);
        let mut store = SketchStore::new(1, 0).unwrap();
        store.register_chrom_lengths(&chrom_reg);

        let mut rna = RnaTileBuilder::new(0);
        // Mate 1 in tile 0 (near 2 Mb boundary) with junction J0; Mate 2 in tile 1 with junction J1.
        // Streaming Mate 2 triggers `flush_before(chr1, 1)` BEFORE Mate 2 pairs with Mate 1!
        let mut m1 = make_read(
            chr1,
            1_990_000,
            1_990_400,
            vec![(1_990_000, 1_990_100), (1_990_300, 1_990_400)],
            vec![(1_990_100, 1_990_300)],
            RawOrient::R1Fwd,
            1,
        );
        m1.is_paired = true;
        m1.is_proper_pair = false;
        m1.mate_chrom_id = Some(chr1);
        m1.mate_start = Some(2_010_000);
        m1.qname_hash = fnv1a_hash_64(b"cross_tile_pair");

        let mut m2 = make_read(
            chr1,
            2_010_000,
            2_010_400,
            vec![(2_010_000, 2_010_100), (2_010_300, 2_010_400)],
            vec![(2_010_100, 2_010_300)],
            RawOrient::R2Rev,
            1,
        );
        m2.is_paired = true;
        m2.is_proper_pair = false;
        m2.mate_chrom_id = Some(chr1);
        m2.mate_start = Some(1_990_000);
        m2.qname_hash = fnv1a_hash_64(b"cross_tile_pair");

        rna.ingest_read_streaming(&m1, &mut store).unwrap();
        rna.ingest_read_streaming(&m2, &mut store).unwrap();
        rna.finish_into_store(&mut store).unwrap();

        let groups = store.build_tile_groups(&chrom_reg);
        assert_eq!(groups, vec![(chr1, vec![0, 1])]);
        let calib = CohortCalibration::default();
        let tg = store
            .materialize_tile_group(chr1, &groups[0].1, &calib)
            .unwrap();
        assert_eq!(tg.rna_samples[0].junctions.len(), 2);
        assert_eq!(tg.rna_samples[0].phased_subpaths.len(), 1);
        assert_eq!(tg.rna_samples[0].phased_subpaths[0].0.as_slice(), &[0, 1]);
    }

    #[test]
    fn snv_pass1_bam_extraction_filters_artifacts_noop_without_fasta_and_codec_v3_roundtrip() {
        use crate::io::align::AlignmentStream;
        use crate::io::fasta::FastaStore;
        use crate::sketch::codec::{decode_sample_tile_zst_slice, encode_sample_tile_zst_vec};
        use noodles::bam;
        use noodles::core::Position;
        use noodles::sam;
        use noodles::sam::alignment::io::Write as AlignmentWrite;
        use noodles::sam::alignment::record::cigar::{op::Kind, Op};
        use noodles::sam::alignment::record::data::field::Tag;
        use noodles::sam::alignment::record::Flags;
        use noodles::sam::alignment::record_buf::{
            data::field::Value as BufValue, Cigar as BufCigar, Data as BufData,
            QualityScores as BufQuals, RecordBuf, Sequence as BufSeq,
        };
        use noodles::sam::header::record::value::map::header::tag::SORT_ORDER;
        use noodles::sam::header::record::value::map::{
            Header as SamHeaderRecord, Map, ReferenceSequence,
        };
        use std::fs::File;
        use std::io::Write as IoWrite;
        use std::num::NonZeroUsize;
        use std::sync::Arc;
        use tempfile::TempDir;

        let dir = TempDir::new().unwrap();
        let fa_path = dir.path().join("ref.fa");
        let fai_path = dir.path().join("ref.fa.fai");
        let bam_path = dir.path().join("snv_test.bam");

        // 4000 bp reference of 'A' bases (ref_base = 0 everywhere).
        let ref_len = 4000usize;
        let ref_seq = vec![b'A'; ref_len];
        {
            let mut f = File::create(&fa_path).unwrap();
            f.write_all(b">chr1\n").unwrap();
            f.write_all(&ref_seq).unwrap();
            f.write_all(b"\n").unwrap();
            let mut fi = File::create(&fai_path).unwrap();
            writeln!(fi, "chr1\t{ref_len}\t6\t{ref_len}\t{}", ref_len + 1).unwrap();
        }

        let mut hd = Map::<SamHeaderRecord>::default();
        hd.other_fields_mut()
            .insert(SORT_ORDER, "coordinate".into());
        let header = sam::Header::builder()
            .set_header(hd)
            .add_reference_sequence(
                "chr1",
                Map::<ReferenceSequence>::new(NonZeroUsize::new(ref_len).unwrap()),
            )
            .build();

        // Build paired-end coordinate-sorted records:
        // - True het SNV at 0-based pos 200 (A->G): 10 REF pairs + 10 ALT pairs, staggered starts
        //   170..190, BQ=35, MAPQ=60, NH=1; Mate 2 spliced across intron (500, 900)!
        // - Low-BQ sequencing error at pos 210 (A->C, BQ=10) on 10 ALT reads -> MUST BE REJECTED!
        // - Constant-qoff read-end artifact at pos 192 (only 2 bp from start=190) -> MUST BE REJECTED!
        // - Multi-mapper NH=3 artifact at pos 220 (A->T) -> MUST BE REJECTED!
        // - Overlapping-mate conflict at pos 230 (R1=G, R2=A) -> MUST BE MARKED AMBIG & REJECTED!
        let mut recs: Vec<(usize, RecordBuf)> = Vec::new();
        let mk_data = |nh: i32, nm: i32| {
            let mut d = BufData::default();
            d.insert(Tag::ALIGNMENT_HIT_COUNT, BufValue::from(nh));
            d.insert(Tag::EDIT_DISTANCE, BufValue::from(nm));
            d.insert(Tag::new(b'X', b'S'), BufValue::Character(b'+'));
            d
        };

        for i in 0..20usize {
            let is_alt = i >= 10;
            let start0 = 170 + (i % 10) * 2; // staggered 170..=188 -> pos 200 has qoff 12..=30
            let rlen = 60usize;
            let mut seq = vec![b'A'; rlen];
            let mut quals = vec![35u8; rlen];
            let mut nm = 0i32;
            if is_alt {
                seq[200 - start0] = b'G'; // True het SNV at 200
                nm += 1;
                // Low-BQ sequencing error at 210 (BQ=10 < 20)
                seq[210 - start0] = b'C';
                quals[210 - start0] = 10;
                nm += 1;
            }
            let m2_start0 = 470usize; // 30M 400N 30M -> intron (500, 900)
            let qname = format!("pair_{i:02}");
            let r1 = RecordBuf::builder()
                .set_name(qname.as_str())
                .set_flags(Flags::SEGMENTED | Flags::PROPERLY_SEGMENTED | Flags::FIRST_SEGMENT)
                .set_reference_sequence_id(0)
                .set_alignment_start(Position::try_from(start0 + 1).unwrap())
                .set_mapping_quality(
                    noodles::sam::alignment::record::MappingQuality::try_from(60).unwrap(),
                )
                .set_cigar(BufCigar::from(vec![Op::new(Kind::Match, rlen)]))
                .set_mate_reference_sequence_id(0)
                .set_mate_alignment_start(Position::try_from(m2_start0 + 1).unwrap())
                .set_sequence(BufSeq::from(seq))
                .set_quality_scores(BufQuals::from(quals))
                .set_data(mk_data(1, nm))
                .build();
            let r2 = RecordBuf::builder()
                .set_name(qname.as_str())
                .set_flags(
                    Flags::SEGMENTED
                        | Flags::PROPERLY_SEGMENTED
                        | Flags::LAST_SEGMENT
                        | Flags::REVERSE_COMPLEMENTED,
                )
                .set_reference_sequence_id(0)
                .set_alignment_start(Position::try_from(m2_start0 + 1).unwrap())
                .set_mapping_quality(
                    noodles::sam::alignment::record::MappingQuality::try_from(60).unwrap(),
                )
                .set_cigar(BufCigar::from(vec![
                    Op::new(Kind::Match, 30),
                    Op::new(Kind::Skip, 400),
                    Op::new(Kind::Match, 30),
                ]))
                .set_mate_reference_sequence_id(0)
                .set_mate_alignment_start(Position::try_from(start0 + 1).unwrap())
                .set_sequence(BufSeq::from(vec![b'A'; 60]))
                .set_quality_scores(BufQuals::from(vec![35u8; 60]))
                .set_data(mk_data(1, 0))
                .build();
            recs.push((start0, r1));
            recs.push((m2_start0, r2));
        }

        // Add 10 read-end artifact reads (mismatch at 192 with start0=190, dist=2 < 4bp)
        for i in 0..10usize {
            let start0 = 190usize;
            let mut seq = vec![b'A'; 50];
            seq[2] = b'C';
            let r = RecordBuf::builder()
                .set_name(format!("border_{i}"))
                .set_flags(Flags::empty())
                .set_reference_sequence_id(0)
                .set_alignment_start(Position::try_from(start0 + 1).unwrap())
                .set_mapping_quality(
                    noodles::sam::alignment::record::MappingQuality::try_from(60).unwrap(),
                )
                .set_cigar(BufCigar::from(vec![Op::new(Kind::Match, 50)]))
                .set_sequence(BufSeq::from(seq))
                .set_quality_scores(BufQuals::from(vec![35u8; 50]))
                .set_data(mk_data(1, 1))
                .build();
            recs.push((start0, r));
        }

        // Add 10 multi-mapper NH=3 reads with mismatch at pos 220
        for i in 0..10usize {
            let start0 = 195 + (i % 5) * 2;
            let mut seq = vec![b'A'; 50];
            seq[220 - start0] = b'T';
            let r = RecordBuf::builder()
                .set_name(format!("mm_{i}"))
                .set_flags(Flags::empty())
                .set_reference_sequence_id(0)
                .set_alignment_start(Position::try_from(start0 + 1).unwrap())
                .set_mapping_quality(
                    noodles::sam::alignment::record::MappingQuality::try_from(60).unwrap(),
                )
                .set_cigar(BufCigar::from(vec![Op::new(Kind::Match, 50)]))
                .set_sequence(BufSeq::from(seq))
                .set_quality_scores(BufQuals::from(vec![35u8; 50]))
                .set_data(mk_data(3, 1))
                .build();
            recs.push((start0, r));
        }

        recs.sort_by_key(|(s, _)| *s);
        {
            let file = File::create(&bam_path).unwrap();
            let mut writer = bam::io::Writer::new(file);
            writer.write_header(&header).unwrap();
            for (_, r) in recs {
                writer.write_alignment_record(&header, &r).unwrap();
            }
            writer.try_finish().unwrap();
        }

        // 1. Verify 100% NO-OP when FASTA is omitted
        let mut reg_nofa = ChromRegistry::new();
        let mut stream_nofa =
            AlignmentStream::open_with_multimap(&bam_path, &mut reg_nofa, None, true)
                .unwrap()
                .with_rna_fast_mode(true)
                .with_snv_fasta(None);
        let mut builder_nofa = RnaTileBuilder::new(0).with_snv_phasing(false);
        stream_nofa
            .stream_reads_reused(|r| {
                assert!(!r.snv_eligible);
                assert!(r.snv_calls.is_empty());
                builder_nofa.ingest_read(r);
                Ok(())
            })
            .unwrap();
        let (tiles_nofa, _) = builder_nofa.finish();
        assert!(tiles_nofa[0].2.snv_sites.is_empty());
        assert!(tiles_nofa[0].2.snv_junc_links.is_empty());
        assert!(tiles_nofa[0].2.snv_pair_links.is_empty());

        // 2. Verify with FASTA: ONLY true het SNV at pos 200 survives & links to intron (500, 900)
        let mut reg = ChromRegistry::new();
        let fa = Arc::new(FastaStore::open(&fa_path).unwrap());
        let mut stream = AlignmentStream::open_with_multimap(&bam_path, &mut reg, Some(&fa), true)
            .unwrap()
            .with_rna_fast_mode(true)
            .with_snv_fasta(Some(Arc::clone(&fa)));
        fa.bind_registry(&reg);
        let mut builder = RnaTileBuilder::new(0).with_snv_phasing(true);
        stream
            .stream_reads_reused(|r| {
                builder.ingest_read(r);
                Ok(())
            })
            .unwrap();
        let (tiles, _) = builder.finish();
        assert_eq!(tiles.len(), 1);
        let sk = &tiles[0].2;
        assert_eq!(
            sk.snv_sites.len(),
            1,
            "only true het SNV at 200 should survive (artifacts rejected), got {:?}",
            sk.snv_sites
        );
        assert_eq!(sk.snv_sites[0].pos, 200);
        assert_eq!(sk.snv_sites[0].ref_base, 0); // A
        assert_eq!(sk.snv_sites[0].alt_base, 2); // G
        assert_eq!(sk.snv_junc_links.len(), 1);
        assert_eq!(sk.snv_junc_links[0].snv_pos, 200);
        assert_eq!(sk.snv_junc_links[0].ref_cnt, 10);
        assert_eq!(sk.snv_junc_links[0].alt_cnt, 10);

        // 3. Verify codec v3 zstd roundtrip + SketchStore spill/reload bit-exactness
        let zst = encode_sample_tile_zst_vec(sk).unwrap();
        let decoded = decode_sample_tile_zst_slice(&zst).unwrap();
        assert_eq!(
            &decoded, sk,
            "codec v3 roundtrip must preserve SNV fields bit-for-bit"
        );

        let mut store = SketchStore::with_spill_limit(1, 0, 1).unwrap(); // force immediate spill!
        store.insert_rna_sample_tile(0, 0, 0, sk.clone()).unwrap();
        assert!(store.spilled_tile_count() >= 1);
        let tg = store
            .materialize_tile_group(0, &[0], &CohortCalibration::default())
            .unwrap();
        assert_eq!(&tg.rna_samples[0].snv_sites, &sk.snv_sites);
        assert_eq!(&tg.rna_samples[0].snv_junc_links, &sk.snv_junc_links);
    }

    #[test]
    fn frag_span_rle_and_polya_clips_codec_v3_spill_roundtrip() {
        let mut chrom_reg = ChromRegistry::new();
        let chr1 = chrom_reg.get_or_insert("chr1", 5_000_000);
        // Tiny RAM budget forces CFLT v3 zstd disk spill & reload
        let mut store = SketchStore::with_spill_limit(1, 0, 1).unwrap();
        store.register_chrom_lengths(&chrom_reg);

        let mut rna = RnaTileBuilder::new(0);
        // 1. Proper unspliced PE pair (start=10_005, tlen=300 => frag [10_005, 10_305),
        //    trimmed 20 bp each end => [10_025, 10_285), quantized inward 10 bp => [10_030, 10_280)).
        let mut pe_left = make_read(
            chr1,
            10_005,
            10_105,
            vec![(10_005, 10_105)],
            vec![],
            RawOrient::R1Rev,
            1,
        );
        pe_left.is_paired = true;
        pe_left.is_proper_pair = true;
        pe_left.mate_chrom_id = Some(chr1);
        pe_left.mate_start = Some(10_205);
        pe_left.tlen = 300;
        pe_left.polya_softclip_3p = 10; // trailing poly(A) at right_base 10_104
        rna.ingest_read_streaming(&pe_left, &mut store).unwrap();

        // 2. Mate with negative tlen must NOT double-count frag_span_rle
        let mut pe_right = make_read(
            chr1,
            10_205,
            10_305,
            vec![(10_205, 10_305)],
            vec![],
            RawOrient::R2Fwd,
            1,
        );
        pe_right.is_paired = true;
        pe_right.is_proper_pair = true;
        pe_right.mate_chrom_id = Some(chr1);
        pe_right.mate_start = Some(10_005);
        pe_right.tlen = -300;
        rna.ingest_read_streaming(&pe_right, &mut store).unwrap();

        // 3. Spliced proper pair must NOT enter unspliced frag_span_rle
        let mut spliced = make_read(
            chr1,
            20_000,
            20_500,
            vec![(20_000, 20_050), (20_450, 20_500)],
            vec![(20_050, 20_450)],
            RawOrient::R1Rev,
            1,
        );
        spliced.is_paired = true;
        spliced.is_proper_pair = true;
        spliced.mate_chrom_id = Some(chr1);
        spliced.mate_start = Some(20_450);
        spliced.tlen = 500;
        rna.ingest_read_streaming(&spliced, &mut store).unwrap();

        // 4. Minus-strand leading poly(T) soft-clip at start=15_000 (Rf: R1Fwd -> Minus)
        let mut minus_clip = make_read(
            chr1,
            15_000,
            15_100,
            vec![(15_000, 15_100)],
            vec![],
            RawOrient::R1Fwd,
            1,
        );
        minus_clip.polya_softclip_5p = 8;
        rna.ingest_read_streaming(&minus_clip, &mut store).unwrap();

        rna.finish_into_store(&mut store).unwrap();

        let mut calib = CohortCalibration::default();
        calib.rna.push(RnaCalibration {
            strand_mode: StrandMode::Rf,
            norm_factor: 1.0,
            ..Default::default()
        });
        let tg = store.materialize_tile_group(chr1, &[0], &calib).unwrap();

        // Stranded Plus frag_span has exact [10_030, 10_280, 1.0) and excludes spliced pair
        let plus_frags = tg.rna_sense_frag_span(0, Strand::Plus, &calib);
        assert_eq!(plus_frags, vec![(10_030, 10_280, 1.0)]);
        assert!(tg.rna_sense_frag_span(0, Strand::Minus, &calib).is_empty());

        // Sparse strand-resolved 3' poly(A)/poly(T) soft-clips roundtrip cleanly
        assert_eq!(
            tg.rna_resolved_polya_clips_3p(0, Strand::Plus, &calib),
            vec![(10_104, 1.0)]
        );
        assert_eq!(
            tg.rna_resolved_polya_clips_3p(0, Strand::Minus, &calib),
            vec![(15_000, 1.0)]
        );
        assert!(tg
            .rna_resolved_polya_clips_3p(0, Strand::Unstranded, &calib)
            .is_empty());
    }
}
