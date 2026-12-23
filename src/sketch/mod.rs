//! Streaming fixed 2 Mb genomic tile sketches, CrossTileBridge merging, and zstd spill.

pub mod codec;
pub mod nascent;
pub mod rna;
pub mod store;

pub use codec::{
    decode_nascent_tile_zst, decode_sample_tile_zst, decode_tile_sketch_zst,
    encode_nascent_tile_zst, encode_sample_tile_zst, encode_tile_sketch_zst,
    estimate_nascent_tile_bytes, estimate_sample_tile_bytes,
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
}
