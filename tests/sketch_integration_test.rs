mod common;

use common::{write_bam, write_bedgraph, write_minimal_bigwig, SamRecSpec};
use confluence::calibrate::{
    finalize_cohort_calibration, NascentCalibAccumulator, RnaCalibAccumulator,
};
use confluence::io::{
    build_chrom_registry, parse_nascent_specs, parse_rna_specs, AlignmentStream, NascentTrackReader,
};
use confluence::sketch::{NascentTileBuilder, RnaTileBuilder, SketchStore};
use confluence::types::{
    JunctionKey, NascentPolarity, NascentResolution, Strand, StrandMode, TILE_SIZE,
};
use noodles::sam::alignment::record::cigar::{op::Kind, Op};
use noodles::sam::alignment::record::Flags;
use tempfile::TempDir;

#[test]
fn streaming_bam_and_nascent_to_zstd_spill_and_cross_tile_zero_clip_merge() {
    let dir = TempDir::new().unwrap();
    let d = dir.path();

    let chr1_len = 7_000_000usize;
    let rna_s0_bam = d.join("rna_s0.bam");
    let rna_s1_bam = d.join("rna_s1.bam");
    let nasc_bw_p = d.join("nasc_plus.bw");
    let nasc_bw_m = d.join("nasc_minus.bw");
    let nasc_bg_p = d.join("nasc_bg_plus.bg.gz");
    let nasc_bg_m = d.join("nasc_bg_minus.bg.gz");

    // RF-stranded paired/spliced reads across a >2.2 Mb gene spanning tiles 0, 1, 2:
    // Exon1: [1_800_000, 1_800_200)
    // Intron1: [1_800_200, 2_050_000) -> 249,800 bp (>200 kb, crosses 2_000_000!)
    // Exon2: [2_050_000, 2_050_200)
    // Intron2: [2_050_200, 4_010_000) -> 1,959,800 bp (crosses 4_000_000!)
    // Exon3: [4_010_000, 4_010_200)
    // Plus isolated locus in tile 3: [6_200_000, 6_200_300)
    let rf_plus_r1 = Flags::SEGMENTED
        | Flags::PROPERLY_SEGMENTED
        | Flags::FIRST_SEGMENT
        | Flags::REVERSE_COMPLEMENTED;
    let rf_plus_r2 = Flags::SEGMENTED | Flags::PROPERLY_SEGMENTED | Flags::LAST_SEGMENT;
    let rf_minus_r1 = Flags::SEGMENTED | Flags::PROPERLY_SEGMENTED | Flags::FIRST_SEGMENT;

    let mut recs_s0: Vec<SamRecSpec> = Vec::new();
    // 6 copies of a 3-exon read spanning both giant introns (1800150..4010050)!
    for i in 0..6 {
        recs_s0.push(SamRecSpec {
            name: format!("giant_{i}"),
            flags: rf_plus_r1,
            ref_id: Some(0),
            pos_1based: Some(1_800_151),
            mapq: Some(60),
            cigar: vec![
                Op::new(Kind::Match, 50),
                Op::new(Kind::Skip, 249_800),
                Op::new(Kind::Match, 200),
                Op::new(Kind::Skip, 1_959_800),
                Op::new(Kind::Match, 50),
            ],
            xs: Some('+'),
            ..Default::default()
        });
    }
    // Exon body reads on tile 0, 1, 2
    recs_s0.push(SamRecSpec {
        name: "ex1_body".into(),
        flags: rf_plus_r2,
        ref_id: Some(0),
        pos_1based: Some(1_800_001),
        mapq: Some(60),
        cigar: vec![Op::new(Kind::Match, 150)],
        ..Default::default()
    });
    // Coverage directly crossing tile 2/3 boundary? No, keep tile 3 isolated:
    recs_s0.push(SamRecSpec {
        name: "tile3_iso".into(),
        flags: rf_minus_r1,
        ref_id: Some(0),
        pos_1based: Some(6_200_001),
        mapq: Some(60),
        cigar: vec![Op::new(Kind::Match, 100)],
        xs: Some('-'),
        ..Default::default()
    });
    recs_s0.sort_by_key(|r| r.pos_1based.unwrap());
    write_bam(
        &rna_s0_bam,
        &[("chr1", chr1_len)],
        Some("coordinate"),
        &recs_s0,
    );

    // Sample 1 has a read touching within BOUNDARY_BRIDGE_MARGIN of 2_000_000 and an isolated tile 3 read
    let recs_s1 = vec![
        SamRecSpec {
            name: "s1_bridge".into(),
            flags: rf_plus_r1,
            ref_id: Some(0),
            pos_1based: Some(1_999_995), // [1_999_994, 2_000_024) crosses 2_000_000
            mapq: Some(60),
            cigar: vec![Op::new(Kind::Match, 30)],
            xs: Some('+'),
            ..Default::default()
        },
        SamRecSpec {
            name: "s1_t3".into(),
            flags: rf_minus_r1,
            ref_id: Some(0),
            pos_1based: Some(6_200_101),
            mapq: Some(60),
            cigar: vec![Op::new(Kind::Match, 100)],
            xs: Some('-'),
            ..Default::default()
        },
    ];
    write_bam(
        &rna_s1_bam,
        &[("chr1", chr1_len)],
        Some("coordinate"),
        &recs_s1,
    );

    // Paired BigWig nascent track with 1-bp active sites around giant gene TSS and negative minus-strand signal
    write_minimal_bigwig(
        &nasc_bw_p,
        &[("chr1", chr1_len as u32)],
        &[
            ("chr1", 1_800_010, 1_800_011, 5.0),
            ("chr1", 2_050_020, 2_050_021, 3.0),
        ],
    );
    write_minimal_bigwig(
        &nasc_bw_m,
        &[("chr1", chr1_len as u32)],
        &[("chr1", 6_200_250, 6_200_251, -4.0)],
    );

    // Paired bedGraph.gz nascent track spanning tile 1->2 boundary at 4_000_000
    write_bedgraph(&nasc_bg_p, &[("chr1", 3_999_990, 4_000_020, 2.5)], true);
    write_bedgraph(&nasc_bg_m, &[("chr1", 6_200_200, 6_200_220, -1.5)], true);

    let rna_specs = parse_rna_specs(&[
        rna_s0_bam.to_string_lossy().into_owned(),
        rna_s1_bam.to_string_lossy().into_owned(),
    ])
    .unwrap();
    let nasc_specs = parse_nascent_specs(&[
        format!("{},{}", nasc_bw_p.display(), nasc_bw_m.display()),
        format!("{},{}", nasc_bg_p.display(), nasc_bg_m.display()),
    ])
    .unwrap();

    let mut reg = build_chrom_registry(&rna_specs, &nasc_specs, None).unwrap();
    let chr1 = reg.get_id("chr1").unwrap();

    // Run Pass 1 streaming: simultaneous Calibration + SketchStore ingestion with tiny 64-byte spill limit!
    let mut store = SketchStore::with_spill_limit(rna_specs.len(), nasc_specs.len(), 64).unwrap();
    store.register_chrom_lengths(&reg);

    let mut rna_calibs = Vec::new();
    for (s_idx, spec) in rna_specs.iter().enumerate() {
        let mut cal = RnaCalibAccumulator::new(&spec.sample_name);
        let mut builder = RnaTileBuilder::new(s_idx);
        let mut stream = AlignmentStream::open(&spec.path, &mut reg, None).unwrap();
        stream
            .stream_reads(|read| {
                cal.observe_read(&read);
                builder.ingest_read_streaming(&read, &mut store)?;
                Ok(())
            })
            .unwrap();
        builder.finish_into_store(&mut store).unwrap();
        rna_calibs.push(cal.finalize(&reg));
    }

    let mut nasc_calibs = Vec::new();
    for (m_idx, spec) in nasc_specs.iter().enumerate() {
        let mut reader = NascentTrackReader::open(&spec.kind, &mut reg, None).unwrap();
        let mut cal = NascentCalibAccumulator::new(&spec.sample_name, reader.is_paired_tracks());
        let mut builder = NascentTileBuilder::new(m_idx);
        if reader.is_paired_tracks() {
            reader
                .stream_all(
                    &mut reg,
                    |_| Ok(()),
                    |iv| {
                        cal.observe_track_interval(&iv);
                        builder.ingest_nascent_track_interval(
                            iv.chrom_id,
                            iv.strand,
                            iv.start,
                            iv.end,
                            iv.value,
                        );
                        Ok(())
                    },
                )
                .unwrap();
        } else {
            reader
                .stream_all(
                    &mut reg,
                    |read| {
                        cal.observe_read(&read);
                        builder.ingest_nascent_bam_read_streaming(&read, &mut store)?;
                        Ok(())
                    },
                    |_| Ok(()),
                )
                .unwrap();
        }
        builder.finish_into_store(&mut store).unwrap();
        nasc_calibs.push(cal.finalize(&rna_calibs, &reg));
    }

    let cohort = finalize_cohort_calibration(&mut rna_calibs, &mut nasc_calibs, &reg);
    assert_eq!(cohort.rna[0].strand_mode, StrandMode::Rf);
    assert_eq!(cohort.nascent[0].polarity, NascentPolarity::PairedTrack);
    assert_eq!(
        cohort.nascent[0].resolution,
        NascentResolution::SingleNt3Prime
    );
    assert_eq!(cohort.nascent[1].polarity, NascentPolarity::PairedTrack);
    assert_eq!(
        cohort.nascent[1].resolution,
        NascentResolution::FragmentBody
    );

    // Spill must have occurred and memory must stay <= 64 bytes!
    assert!(
        store.spilled_tile_count() >= 4,
        "expected >=4 spilled tiles, got {}",
        store.spilled_tile_count()
    );
    assert!(store.in_memory_bytes() <= 64);

    // Build tile groups: tiles [0, 1, 2] merge into one TileGroup (spanning 0..6_000_000),
    // while tile [3] stays separate (6_000_000..7_000_000)!
    let groups = store.build_tile_groups(&reg);
    assert_eq!(groups, vec![(chr1, vec![0, 1, 2]), (chr1, vec![3])]);

    let tg_giant = store
        .materialize_tile_group(chr1, &groups[0].1, &cohort)
        .unwrap();
    assert_eq!(tg_giant.start, 0);
    assert_eq!(tg_giant.end, 3 * TILE_SIZE);

    // Verify giant introns & phased subpaths preserved with zero clipping!
    let juncs = tg_giant.rna_resolved_junctions(0, &cohort);
    assert_eq!(juncs.len(), 2);
    assert_eq!(
        juncs[0].0,
        JunctionKey {
            donor: 1_800_200,
            acceptor: 2_050_000,
            strand: Strand::Plus,
        }
    );
    assert_eq!(
        juncs[1].0,
        JunctionKey {
            donor: 2_050_200,
            acceptor: 4_010_000,
            strand: Strand::Plus,
        }
    );
    assert!((juncs[0].1.total_weight() - 6.0).abs() < 1e-5);
    assert!((juncs[1].1.total_weight() - 6.0).abs() < 1e-5);

    assert_eq!(tg_giant.rna_samples[0].phased_subpaths.len(), 1);
    assert_eq!(
        tg_giant.rna_samples[0].phased_subpaths[0].0.as_slice(),
        &[0, 1]
    );
    assert_eq!(tg_giant.rna_samples[0].phased_subpaths[0].1, 6);

    // Sample 1 coverage crossing 2_000_000 coalesced cleanly across tile 0 and tile 1!
    let (s1_plus_cov, _) = tg_giant.rna_sense_antisense_cov(1, Strand::Plus, &cohort);
    assert_eq!(s1_plus_cov, vec![(1_999_994, 2_000_024, 1.0)]);

    // Nascent BigWig (m=0) & bedGraph.gz (m=1) signals preserved cleanly in TileGroup
    let n0_plus = tg_giant.nascent_active_1bp(0, Strand::Plus, &cohort);
    assert_eq!(n0_plus, vec![(1_800_010, 5.0), (2_050_020, 3.0)]);
    let n1_plus = tg_giant.nascent_active_1bp(1, Strand::Plus, &cohort);
    assert_eq!(n1_plus.len(), 30);
    assert_eq!(n1_plus[0], (3_999_990, 2.5));
    assert_eq!(n1_plus[29], (4_000_019, 2.5));

    // Isolated tile 3 group
    let tg_t3 = store
        .materialize_tile_group(chr1, &groups[1].1, &cohort)
        .unwrap();
    assert_eq!(tg_t3.start, 3 * TILE_SIZE);
    assert_eq!(tg_t3.end, chr1_len as u32);
    let n0_minus_t3 = tg_t3.nascent_active_1bp(0, Strand::Minus, &cohort);
    assert_eq!(n0_minus_t3, vec![(6_200_250, 4.0)]);
    let n1_minus_t3 = tg_t3.nascent_active_1bp(1, Strand::Minus, &cohort);
    assert_eq!(n1_minus_t3.len(), 20);
    assert_eq!(n1_minus_t3[0], (6_200_200, 1.5));

    // Determinism check: building a second store with reversed sample ingestion order (or different spill threshold)
    // yields identical per-sample TileGroup materialized content.
    let mut store2 =
        SketchStore::with_spill_limit(rna_specs.len(), nasc_specs.len(), 10_000_000).unwrap();
    store2.register_chrom_lengths(&reg);
    for (s_idx, spec) in rna_specs.iter().enumerate().rev() {
        let mut builder = RnaTileBuilder::new(s_idx);
        let mut stream = AlignmentStream::open_readonly(&spec.path, &reg, None).unwrap();
        stream
            .stream_reads(|read| {
                builder.ingest_read_streaming(&read, &mut store2)?;
                Ok(())
            })
            .unwrap();
        builder.finish_into_store(&mut store2).unwrap();
    }
    for (m_idx, spec) in nasc_specs.iter().enumerate().rev() {
        let mut reader = NascentTrackReader::open(&spec.kind, &mut reg, None).unwrap();
        let mut builder = NascentTileBuilder::new(m_idx);
        if reader.is_paired_tracks() {
            reader
                .stream_all(
                    &mut reg,
                    |_| Ok(()),
                    |iv| {
                        builder.ingest_nascent_track_interval(
                            iv.chrom_id,
                            iv.strand,
                            iv.start,
                            iv.end,
                            iv.value,
                        );
                        Ok(())
                    },
                )
                .unwrap();
        } else {
            reader
                .stream_all(
                    &mut reg,
                    |read| {
                        builder.ingest_nascent_bam_read_streaming(&read, &mut store2)?;
                        Ok(())
                    },
                    |_| Ok(()),
                )
                .unwrap();
        }
        builder.finish_into_store(&mut store2).unwrap();
    }
    let groups2 = store2.build_tile_groups(&reg);
    assert_eq!(groups, groups2);
    let tg_giant2 = store2
        .materialize_tile_group(chr1, &groups2[0].1, &cohort)
        .unwrap();
    assert_eq!(tg_giant, tg_giant2);
}
