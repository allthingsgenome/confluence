mod common;

use common::{
    make_aligned_read, write_bam, write_bedgraph, write_cram, write_fasta_with_fai,
    write_minimal_bigwig, SamRecSpec,
};
use confluence::calibrate::{
    compute_sample_affinity, finalize_cohort_calibration, NascentCalibAccumulator,
    RnaCalibAccumulator,
};
use confluence::io::{
    build_chrom_registry, load_guide_gtf, parse_nascent_specs, parse_rna_specs, AlignmentStream,
    FastaStore, NascentTrackReader,
};
use confluence::types::{
    ChromRegistry, NascentInputKind, NascentPolarity, NascentResolution, RawOrient, Strand,
    StrandMode,
};
use flate2::write::GzEncoder;
use flate2::Compression;
use noodles::sam::alignment::record::cigar::{op::Kind, Op};
use noodles::sam::alignment::record::Flags;
use std::fs::File;
use std::io::Write;
use tempfile::TempDir;

#[test]
fn spec_parsing_rna_and_nascent_formats_and_disambiguation() {
    let dir = TempDir::new().unwrap();
    let d = dir.path();

    // Create dummy files in two subdirectories with duplicate basenames
    let sub1 = d.join("sub1");
    let sub2 = d.join("sub2");
    std::fs::create_dir_all(&sub1).unwrap();
    std::fs::create_dir_all(&sub2).unwrap();

    let rna_a = sub1.join("sampleA.bam");
    let rna_b = sub2.join("sampleA.BAM");
    let rna_c = sub1.join("sampleC.cram");
    std::fs::write(&rna_a, b"").unwrap();
    std::fs::write(&rna_b, b"").unwrap();
    std::fs::write(&rna_c, b"").unwrap();

    let rna_list = d.join("rna_files.txt");
    std::fs::write(
        &rna_list,
        format!(
            "# comment line\n\n{},{}\n",
            rna_b.display(),
            rna_c.display()
        ),
    )
    .unwrap();

    let parsed_rna = parse_rna_specs(&[
        rna_a.to_string_lossy().into_owned(),
        format!("@{}", rna_list.display()),
    ])
    .unwrap();
    assert_eq!(parsed_rna.len(), 3);
    assert_eq!(parsed_rna[0].sample_name, "sampleA_1");
    assert_eq!(parsed_rna[1].sample_name, "sampleA_2");
    assert_eq!(parsed_rna[2].sample_name, "sampleC");

    // Nascent specs: BAM, paired BigWig, paired bedGraph, paired bedGraph.gz, duplicate names
    let nasc_bam = sub1.join("proseq.bam");
    let bw_p = sub1.join("gro_plus.bw");
    let bw_m = sub1.join("gro_minus.bw");
    let bg_p = sub1.join("gro_plus.bedGraph");
    let bg_m = sub1.join("gro_minus.bedGraph");
    let bggz_p = sub2.join("cellA.pos.bg.gz");
    let bggz_m = sub2.join("cellA.neg.bg.gz");
    for p in [&nasc_bam, &bw_p, &bw_m, &bg_p, &bg_m, &bggz_p, &bggz_m] {
        std::fs::write(p, b"").unwrap();
    }

    let nasc_list = d.join("nascent_files.txt");
    std::fs::write(
        &nasc_list,
        format!(
            "# nascent list\n{}\n{},{}\n{},{}\n{},{}\n",
            nasc_bam.display(),
            bw_p.display(),
            bw_m.display(),
            bg_p.display(),
            bg_m.display(),
            bggz_p.display(),
            bggz_m.display(),
        ),
    )
    .unwrap();

    let parsed_nasc = parse_nascent_specs(&[format!("@{}", nasc_list.display())]).unwrap();
    assert_eq!(parsed_nasc.len(), 4);
    assert_eq!(parsed_nasc[0].sample_name, "proseq");
    assert!(matches!(parsed_nasc[0].kind, NascentInputKind::Bam(_)));
    assert_eq!(parsed_nasc[1].sample_name, "gro_1");
    assert!(matches!(
        parsed_nasc[1].kind,
        NascentInputKind::PairedTracks { .. }
    ));
    assert_eq!(parsed_nasc[2].sample_name, "gro_2");
    assert!(matches!(
        parsed_nasc[2].kind,
        NascentInputKind::PairedTracks { .. }
    ));
    assert_eq!(parsed_nasc[3].sample_name, "cellA");

    // Unpaired single track must fail
    let err = parse_nascent_specs(&[bw_p.to_string_lossy().into_owned()]).unwrap_err();
    assert!(err.to_string().contains("strand pair"));

    // Invalid RNA extension must fail
    let err_rna = parse_rna_specs(&[bg_p.to_string_lossy().into_owned()]).unwrap_err();
    assert!(err_rna.to_string().contains("Unsupported RNA input"));
}

#[test]
fn bam_streaming_cigar_tags_filters_and_contig_reordering() {
    let dir = TempDir::new().unwrap();
    let bam1_path = dir.path().join("bam1.bam");
    let bam2_path = dir.path().join("bam2.bam");

    // BAM1 has contigs (chr1, chr2)
    let r1_flags = Flags::SEGMENTED
        | Flags::PROPERLY_SEGMENTED
        | Flags::FIRST_SEGMENT
        | Flags::REVERSE_COMPLEMENTED;
    let r2_flags = Flags::SEGMENTED | Flags::PROPERLY_SEGMENTED | Flags::LAST_SEGMENT;

    let bam1_recs = vec![
        // Spliced RF R1-reverse read on chr1: [100, 115), intron [115, 315), [315, 340)
        // Also has NM=2 and NH=2
        SamRecSpec {
            name: "spliced_r1".into(),
            flags: r1_flags,
            ref_id: Some(0),
            pos_1based: Some(101),
            mapq: Some(60),
            cigar: vec![
                Op::new(Kind::Match, 15),
                Op::new(Kind::Skip, 200),
                Op::new(Kind::Match, 25),
            ],
            mate_ref_id: Some(0),
            mate_pos_1based: Some(321),
            tlen: 240,
            nh: Some(2),
            xs: Some('+'),
            nm: Some(2),
            ..Default::default()
        },
        // Secondary read -> must be filtered out
        SamRecSpec {
            name: "sec".into(),
            flags: Flags::SECONDARY,
            ref_id: Some(0),
            pos_1based: Some(120),
            mapq: Some(60),
            cigar: vec![Op::new(Kind::Match, 50)],
            ..Default::default()
        },
        // MAPQ=0 read -> must be filtered out
        SamRecSpec {
            name: "low_mapq".into(),
            flags: Flags::empty(),
            ref_id: Some(0),
            pos_1based: Some(130),
            mapq: Some(0),
            cigar: vec![Op::new(Kind::Match, 50)],
            ..Default::default()
        },
        // Duplicate read -> must be filtered out
        SamRecSpec {
            name: "dup".into(),
            flags: Flags::DUPLICATE,
            ref_id: Some(0),
            pos_1based: Some(140),
            mapq: Some(60),
            cigar: vec![Op::new(Kind::Match, 50)],
            ..Default::default()
        },
        // Read on chr2 (ref_id 1 in bam1) without NM tag, using CIGAR X mismatch ops (3X)
        SamRecSpec {
            name: "cigar_x".into(),
            flags: r2_flags,
            ref_id: Some(1),
            pos_1based: Some(501),
            mapq: Some(50),
            cigar: vec![
                Op::new(Kind::SequenceMatch, 20),
                Op::new(Kind::SequenceMismatch, 3),
                Op::new(Kind::SequenceMatch, 17),
            ],
            mate_ref_id: Some(1),
            mate_pos_1based: Some(401),
            tlen: -140,
            ts: Some('+'),
            ..Default::default()
        },
    ];
    write_bam(
        &bam1_path,
        &[("chr1", 5000), ("chr2", 4000)],
        Some("coordinate"),
        &bam1_recs,
    );

    // BAM2 has REVERSED @SQ contig order: (chr2, chr1)
    let bam2_recs = vec![
        SamRecSpec {
            name: "b2_chr2".into(),
            flags: Flags::empty(),
            ref_id: Some(0), // chr2 in bam2
            pos_1based: Some(201),
            mapq: Some(60),
            cigar: vec![Op::new(Kind::Match, 40)],
            ..Default::default()
        },
        SamRecSpec {
            name: "b2_chr1".into(),
            flags: Flags::empty(),
            ref_id: Some(1), // chr1 in bam2
            pos_1based: Some(301),
            mapq: Some(60),
            cigar: vec![Op::new(Kind::Match, 40)],
            ..Default::default()
        },
    ];
    write_bam(
        &bam2_path,
        &[("chr2", 4000), ("chr1", 5000)],
        Some("coordinate"),
        &bam2_recs,
    );

    let rna_specs = parse_rna_specs(&[
        bam1_path.to_string_lossy().into_owned(),
        bam2_path.to_string_lossy().into_owned(),
    ])
    .unwrap();
    let mut reg = build_chrom_registry(&rna_specs, &[], None).unwrap();
    let chr1_id = reg.get_id("chr1").unwrap();
    let chr2_id = reg.get_id("chr2").unwrap();
    assert_eq!(chr1_id, 0);
    assert_eq!(chr2_id, 1);

    let mut reads1 = Vec::new();
    AlignmentStream::open(&bam1_path, &mut reg, None)
        .unwrap()
        .stream_reads(|r| {
            reads1.push(r);
            Ok(())
        })
        .unwrap();
    assert_eq!(reads1.len(), 2);

    assert_eq!(reads1[0].chrom_id, chr1_id);
    assert_eq!(reads1[0].start, 100);
    assert_eq!(reads1[0].end, 340);
    assert_eq!(reads1[0].blocks.as_slice(), &[(100, 115), (315, 340)]);
    assert_eq!(reads1[0].introns.as_slice(), &[(115, 315)]);
    assert_eq!(reads1[0].left_overhangs.as_slice(), &[15]);
    assert_eq!(reads1[0].right_overhangs.as_slice(), &[25]);
    assert_eq!(reads1[0].raw_orient, RawOrient::R1Rev);
    assert!(reads1[0].is_paired && reads1[0].is_proper_pair);
    assert_eq!(reads1[0].nh, 2);
    assert!((reads1[0].weight() - 0.5).abs() < 1e-6);
    assert_eq!(reads1[0].mismatches, 2);
    assert_eq!(reads1[0].xs_strand, Some(Strand::Plus));

    assert_eq!(reads1[1].chrom_id, chr2_id);
    assert_eq!(reads1[1].start, 500);
    assert_eq!(reads1[1].end, 540);
    assert_eq!(reads1[1].mismatches, 3); // CIGAR X fallback
    assert_eq!(reads1[1].xs_strand, Some(Strand::Plus)); // ts tag fallback
    assert_eq!(reads1[1].raw_orient, RawOrient::R2Fwd);

    // BAM2 contigs are reversed internally, but AlignmentStream maps them to canonical chr1/chr2!
    let mut reads2 = Vec::new();
    AlignmentStream::open_readonly(&bam2_path, &reg, None)
        .unwrap()
        .stream_reads(|r| {
            reads2.push(r);
            Ok(())
        })
        .unwrap();
    assert_eq!(reads2.len(), 2);
    assert_eq!(reads2[0].chrom_id, chr2_id);
    assert_eq!(reads2[0].start, 200);
    assert_eq!(reads2[1].chrom_id, chr1_id);
    assert_eq!(reads2[1].start, 300);
}

#[test]
fn bam_unsorted_and_cram_without_fasta_fail_fast() {
    let dir = TempDir::new().unwrap();
    let d = dir.path();

    // 1. @HD SO:queryname fails on open
    let qn_bam = d.join("qname.bam");
    write_bam(&qn_bam, &[("chr1", 1000)], Some("queryname"), &[]);
    let mut reg = ChromRegistry::new();
    let err = AlignmentStream::open(&qn_bam, &mut reg, None)
        .err()
        .unwrap();
    assert!(err.to_string().contains("queryname"));

    // 2. @HD SO:unsorted fails on open
    let us_bam = d.join("unsorted_hdr.bam");
    write_bam(&us_bam, &[("chr1", 1000)], Some("unsorted"), &[]);
    let err2 = AlignmentStream::open(&us_bam, &mut reg, None)
        .err()
        .unwrap();
    assert!(err2.to_string().contains("unsorted"));

    // 3. Out-of-order records fail during streaming
    let ooo_bam = d.join("out_of_order.bam");
    write_bam(
        &ooo_bam,
        &[("chr1", 1000)],
        Some("coordinate"),
        &[
            SamRecSpec {
                name: "r1".into(),
                ref_id: Some(0),
                pos_1based: Some(500),
                cigar: vec![Op::new(Kind::Match, 20)],
                ..Default::default()
            },
            SamRecSpec {
                name: "r2".into(),
                ref_id: Some(0),
                pos_1based: Some(100),
                cigar: vec![Op::new(Kind::Match, 20)],
                ..Default::default()
            },
        ],
    );
    let mut stream = AlignmentStream::open(&ooo_bam, &mut reg, None).unwrap();
    let err3 = stream.stream_reads(|_| Ok(())).unwrap_err();
    assert!(err3.to_string().contains("not coordinate-sorted"));

    // 4. CRAM without -f fails fast with clear -f diagnostic; with -f succeeds
    let fa_path = d.join("ref.fa");
    let seq = "ACGTACGTAC".repeat(40); // 400 bp
    write_fasta_with_fai(&fa_path, &[("chr1", &seq)]);

    let cram_path = d.join("test.cram");
    let mut read_seq = seq.as_bytes()[10..25].to_vec();
    read_seq.extend_from_slice(&seq.as_bytes()[35..50]);
    write_cram(
        &cram_path,
        &fa_path,
        &[("chr1", seq.len())],
        Some("coordinate"),
        &[SamRecSpec {
            name: "cram_r1".into(),
            ref_id: Some(0),
            pos_1based: Some(11),
            cigar: vec![
                Op::new(Kind::Match, 15),
                Op::new(Kind::Skip, 10),
                Op::new(Kind::Match, 15),
            ],
            seq: Some(read_seq),
            xs: Some('+'),
            ..Default::default()
        }],
    );

    let mut reg_no_fa = ChromRegistry::new();
    let mut cram_no_fa = AlignmentStream::open(&cram_path, &mut reg_no_fa, None).unwrap();
    let cram_err = cram_no_fa.stream_reads(|_| Ok(())).unwrap_err();
    let msg = format!("{:#}", cram_err);
    assert!(
        msg.contains("-f") || msg.contains("fasta") || msg.contains("reference"),
        "unexpected CRAM error without -f: {}",
        msg
    );

    // With -f, CRAM decodes cleanly
    let fasta_store = FastaStore::open(&fa_path).unwrap();
    let mut reg_fa = ChromRegistry::new();
    let mut cram_with_fa =
        AlignmentStream::open(&cram_path, &mut reg_fa, Some(&fasta_store)).unwrap();
    let mut cram_reads = Vec::new();
    cram_with_fa
        .stream_reads(|r| {
            cram_reads.push(r);
            Ok(())
        })
        .unwrap();
    assert_eq!(cram_reads.len(), 1);
    assert_eq!(cram_reads[0].start, 10);
    assert_eq!(cram_reads[0].end, 50);
    assert_eq!(cram_reads[0].introns.as_slice(), &[(25, 35)]);

    // Missing .fai fails fast
    let no_fai_fa = d.join("nofai.fa");
    std::fs::write(&no_fai_fa, b">chr1\nACGT\n").unwrap();
    let fai_err = FastaStore::open(&no_fai_fa).err().unwrap();
    assert!(fai_err.to_string().contains(".fai"));
}

#[test]
fn nascent_track_reader_abs_contig_tolerance_and_guide_gtf() {
    let dir = TempDir::new().unwrap();
    let d = dir.path();

    // 1. bedGraph.gz with negative minus-strand values + chrom_len inference (N=0, no -f)
    let plus_bg = d.join("sample_plus.bg.gz");
    let minus_bg = d.join("sample_minus.bg.gz");
    write_bedgraph(&plus_bg, &[("chr1", 100, 150, 4.5)], true);
    write_bedgraph(&minus_bg, &[("chr1", 200, 320, -7.25)], true);

    let specs =
        parse_nascent_specs(&[format!("{},{}", plus_bg.display(), minus_bg.display())]).unwrap();
    let mut reg = build_chrom_registry(&[], &specs, None).unwrap();
    let mut reader = NascentTrackReader::open(&specs[0].kind, &mut reg, None).unwrap();
    assert!(reader.is_paired_tracks());
    let mut intervals = Vec::new();
    reader
        .stream_all(
            &mut reg,
            |_| Ok(()),
            |iv| {
                intervals.push(iv);
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(intervals.len(), 2);
    assert_eq!(intervals[0].strand, Strand::Plus);
    assert!((intervals[0].value - 4.5).abs() < 1e-5);
    assert_eq!(intervals[1].strand, Strand::Minus);
    assert!((intervals[1].value - 7.25).abs() < 1e-5);
    assert_eq!(reg.len_of(reg.get_id("chr1").unwrap()), Some(320));

    // 2. BigWig paired track with negative minus values and missing-contig tolerance (chrUn absent from BW)
    let bw_plus = d.join("bw_plus.bw");
    let bw_minus = d.join("bw_minus.bw");
    write_minimal_bigwig(&bw_plus, &[("chr1", 1000)], &[("chr1", 50, 80, 2.0)]);
    write_minimal_bigwig(&bw_minus, &[("chr1", 1000)], &[("chr1", 100, 140, -5.5)]);

    let mut reg2 = ChromRegistry::new();
    let c1 = reg2.get_or_insert("chr1", 1000);
    let _c_un = reg2.get_or_insert("chrUn_decoy", 500);
    let bw_specs =
        parse_nascent_specs(&[format!("{},{}", bw_plus.display(), bw_minus.display())]).unwrap();
    let mut bw_reader = NascentTrackReader::open(&bw_specs[0].kind, &mut reg2, None).unwrap();
    let mut bw_ivs = Vec::new();
    bw_reader
        .stream_all(
            &mut reg2,
            |_| Ok(()),
            |iv| {
                bw_ivs.push(iv);
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(bw_ivs.len(), 2);
    assert_eq!(bw_ivs[0].chrom_id, c1);
    assert!((bw_ivs[0].value - 2.0).abs() < 1e-5);
    assert_eq!(bw_ivs[1].strand, Strand::Minus);
    assert!((bw_ivs[1].value - 5.5).abs() < 1e-5);

    // 3. Guide GTF (.gtf.gz) 1-based closed -> 0-based half-open
    let gtf_path = d.join("guide.gtf.gz");
    {
        let f = File::create(&gtf_path).unwrap();
        let mut gz = GzEncoder::new(f, Compression::default());
        writeln!(
            gz,
            "chr1\tHAVANA\texon\t101\t200\t.\t+\t.\tgene_id \"G1\"; transcript_id \"T1\"; gene_name \"GENE1\";"
        )
        .unwrap();
        writeln!(
            gz,
            "chr1\tHAVANA\texon\t501\t650\t.\t+\t.\tgene_id \"G1\"; transcript_id \"T1\"; gene_name \"GENE1\";"
        )
        .unwrap();
        gz.finish().unwrap();
    }
    let guides = load_guide_gtf(&gtf_path, &reg2).unwrap();
    assert_eq!(guides.len(), 1);
    assert_eq!(guides[0].reference_id, "T1");
    assert_eq!(guides[0].ref_gene_name, "GENE1");
    assert_eq!(guides[0].strand, Strand::Plus);
    assert_eq!(guides[0].exons, vec![(100, 200), (500, 650)]);
    assert_eq!(guides[0].introns, vec![(200, 500)]);
    assert_eq!(guides[0].start, 100);
    assert_eq!(guides[0].end, 650);
}

#[test]
fn rna_calibration_strand_insert_and_premrna_ratio() {
    let dir = TempDir::new().unwrap();
    let rf_bam = dir.path().join("rf_polya.bam");
    let fr_bam = dir.path().join("fr_total.bam");

    let contig_len = 50_000usize;
    let contigs = [("chr1", contig_len)];

    // Helper to build a proper-pair + spliced RF or FR dataset
    let make_cohort_bam = |path: &std::path::Path, is_rf: bool, intron_depth: usize| {
        let mut recs: Vec<SamRecSpec> = Vec::new();
        // 1. Insert size proper pairs inside exon [1000, 2500) with median ~250 bp
        for i in 0..40 {
            let tlen = 220 + (i % 7) * 10; // 220..280, median 250
            let pos = 1001 + (i as usize) * 10;
            let (f1, f2) = if is_rf {
                (
                    Flags::SEGMENTED
                        | Flags::PROPERLY_SEGMENTED
                        | Flags::FIRST_SEGMENT
                        | Flags::REVERSE_COMPLEMENTED,
                    Flags::SEGMENTED | Flags::PROPERLY_SEGMENTED | Flags::LAST_SEGMENT,
                )
            } else {
                (
                    Flags::SEGMENTED | Flags::PROPERLY_SEGMENTED | Flags::FIRST_SEGMENT,
                    Flags::SEGMENTED
                        | Flags::PROPERLY_SEGMENTED
                        | Flags::LAST_SEGMENT
                        | Flags::REVERSE_COMPLEMENTED,
                )
            };
            recs.push(SamRecSpec {
                name: format!("pp_{i}"),
                flags: f1,
                ref_id: Some(0),
                pos_1based: Some(pos),
                mapq: Some(60),
                cigar: vec![Op::new(Kind::Match, 50)],
                mate_ref_id: Some(0),
                mate_pos_1based: Some(pos + tlen as usize - 50),
                tlen,
                ..Default::default()
            });
            recs.push(SamRecSpec {
                name: format!("pp_{i}_m2"),
                flags: f2,
                ref_id: Some(0),
                pos_1based: Some(pos + tlen as usize - 50),
                mapq: Some(60),
                cigar: vec![Op::new(Kind::Match, 50)],
                mate_ref_id: Some(0),
                mate_pos_1based: Some(pos),
                tlen: -tlen,
                ..Default::default()
            });
        }

        // 2. High-depth spliced locus on + strand: exon1 [5000, 5200), intron [5200, 6200), exon2 [6200, 6400)
        // Plus flanking exon reads & optional intronic pre-mRNA reads
        let splice_flags = if is_rf {
            Flags::SEGMENTED | Flags::FIRST_SEGMENT | Flags::REVERSE_COMPLEMENTED
        } else {
            Flags::SEGMENTED | Flags::FIRST_SEGMENT
        };
        for i in 0..20 {
            recs.push(SamRecSpec {
                name: format!("j_{i}"),
                flags: splice_flags,
                ref_id: Some(0),
                pos_1based: Some(5176),
                mapq: Some(60),
                cigar: vec![
                    Op::new(Kind::Match, 25),
                    Op::new(Kind::Skip, 1000),
                    Op::new(Kind::Match, 25),
                ],
                xs: Some('+'),
                ..Default::default()
            });
        }
        // Dense exon coverage in [5000, 5200) and [6200, 6400)
        for _ in 0..20 {
            recs.push(SamRecSpec {
                name: "ex1".into(),
                flags: splice_flags,
                ref_id: Some(0),
                pos_1based: Some(5001),
                mapq: Some(60),
                cigar: vec![Op::new(Kind::Match, 190)],
                ..Default::default()
            });
            recs.push(SamRecSpec {
                name: "ex2".into(),
                flags: splice_flags,
                ref_id: Some(0),
                pos_1based: Some(6201),
                mapq: Some(60),
                cigar: vec![Op::new(Kind::Match, 190)],
                ..Default::default()
            });
        }
        // Optional intron coverage inside [5300, 6100)
        for _ in 0..intron_depth {
            recs.push(SamRecSpec {
                name: "intron".into(),
                flags: splice_flags,
                ref_id: Some(0),
                pos_1based: Some(5301),
                mapq: Some(60),
                cigar: vec![Op::new(Kind::Match, 800)],
                ..Default::default()
            });
        }

        // Sort records by pos_1based before writing BAM
        recs.sort_by_key(|r| r.pos_1based.unwrap_or(usize::MAX));
        write_bam(path, &contigs, Some("coordinate"), &recs);
    };

    make_cohort_bam(&rf_bam, true, 0); // low-intron polyA RF
    make_cohort_bam(&fr_bam, false, 10); // high-intron total RNA FR

    let mut reg = ChromRegistry::new();
    let _ = reg.get_or_insert("chr1", contig_len as u32);

    let mut acc_rf = RnaCalibAccumulator::new("polya");
    AlignmentStream::open(&rf_bam, &mut reg, None)
        .unwrap()
        .stream_reads(|r| {
            acc_rf.observe_read(&r);
            Ok(())
        })
        .unwrap();
    let sum_rf = acc_rf.finalize(&reg);

    let mut acc_fr = RnaCalibAccumulator::new("total");
    AlignmentStream::open(&fr_bam, &mut reg, None)
        .unwrap()
        .stream_reads(|r| {
            acc_fr.observe_read(&r);
            Ok(())
        })
        .unwrap();
    let sum_fr = acc_fr.finalize(&reg);

    assert_eq!(sum_rf.calibration.strand_mode, StrandMode::Rf);
    assert_eq!(sum_fr.calibration.strand_mode, StrandMode::Fr);
    assert!(sum_rf.calibration.is_paired_end);
    assert!((sum_rf.calibration.insert_median - 250.0).abs() <= 15.0);
    assert!(
        sum_rf.calibration.pre_mrna_ratio < sum_fr.calibration.pre_mrna_ratio * 0.25,
        "expected polyA pre_mrna_ratio ({}) << total RNA ({})",
        sum_rf.calibration.pre_mrna_ratio,
        sum_fr.calibration.pre_mrna_ratio
    );
    assert!(sum_fr.calibration.pre_mrna_ratio >= 0.3);
}

#[test]
fn nascent_calibration_and_anti_housekeeping_affinity_matching() {
    let mut reg = ChromRegistry::new();
    let chr1 = reg.get_or_insert("chr1", 500_000);

    // Construct 12 multi-exon genes on chr1:
    // - Genes 0..4 (5 housekeeping genes): HIGH flat expression (~40x) across ALL 3 RNA samples (A, B, C)
    //   and moderate flat nascent signal, so naive correlation without double-centering would match!
    // - Genes 4..8 (4 cell-A specific genes): HIGH in RNA_A & Nascent_A, ~0 in RNA_B & RNA_C
    // - Genes 8..12 (4 cell-B specific genes): HIGH in RNA_B, ~0 in RNA_A & RNA_C & Nascent_A
    let mut rna_a = RnaCalibAccumulator::new("cellA_rna");
    let mut rna_b = RnaCalibAccumulator::new("cellB_rna");
    let mut rna_c = RnaCalibAccumulator::new("cellC_rna");
    let mut nasc_a = NascentCalibAccumulator::new("cellA_nasc_bam", false);
    let mut nasc_paired = NascentCalibAccumulator::new("cellA_nasc_bw", true);

    let feed_rna_gene = |acc: &mut RnaCalibAccumulator, base: u32, copies: usize| {
        let e1 = (base, base + 200);
        let e2 = (base + 1200, base + 1400);
        for _ in 0..copies {
            // Spliced junction read
            acc.observe_read(&make_aligned_read(
                chr1,
                base + 170,
                &[(base + 170, base + 200), (base + 1200, base + 1230)],
                RawOrient::R1Rev,
                Some(Strand::Plus),
            ));
            // Exonic coverage
            acc.observe_read(&make_aligned_read(
                chr1,
                e1.0,
                &[e1],
                RawOrient::R1Rev,
                None,
            ));
            acc.observe_read(&make_aligned_read(
                chr1,
                e2.0,
                &[e2],
                RawOrient::R1Rev,
                None,
            ));
        }
    };

    let feed_rna_intron = |acc: &mut RnaCalibAccumulator, base: u32, copies: usize| {
        for _ in 0..copies {
            acc.observe_read(&make_aligned_read(
                chr1,
                base + 300,
                &[(base + 300, base + 1100)],
                RawOrient::R1Rev,
                None,
            ));
        }
    };

    // Housekeeping genes (0..4): identical high expression in A, B, C
    for g in 0..4 {
        let base = 10_000 + g * 10_000;
        feed_rna_gene(&mut rna_a, base, 40);
        feed_rna_gene(&mut rna_b, base, 40);
        feed_rna_gene(&mut rna_c, base, 40);
        // Intron reads + flat nascent
        feed_rna_intron(&mut rna_a, base, 4);
        feed_rna_intron(&mut rna_b, base, 4);
        feed_rna_intron(&mut rna_c, base, 4);
        for p in (base + 20..base + 1400).step_by(40) {
            // AntisenseR1 PRO-seq style (R1Rev maps to + strand gene!)
            nasc_a.observe_read(&make_aligned_read(
                chr1,
                p,
                &[(p, p + 30)],
                RawOrient::R1Rev,
                None,
            ));
            nasc_paired.observe_track_interval(&confluence::io::TrackInterval {
                chrom_id: chr1,
                strand: Strand::Plus,
                start: p,
                end: p + 1,
                value: 3.0,
            });
        }
    }

    // Cell-A specific genes (4..8): high in A, low/absent in B and C
    for g in 4..8 {
        let base = 10_000 + g * 10_000;
        feed_rna_gene(&mut rna_a, base, 30);
        feed_rna_intron(&mut rna_a, base, 5);
        feed_rna_gene(&mut rna_b, base, 2); // low basal expression
        feed_rna_gene(&mut rna_c, base, 2);
        for p in (base + 20..base + 1400).step_by(20) {
            nasc_a.observe_read(&make_aligned_read(
                chr1,
                p,
                &[(p, p + 30)],
                RawOrient::R1Rev,
                None,
            ));
            nasc_paired.observe_track_interval(&confluence::io::TrackInterval {
                chrom_id: chr1,
                strand: Strand::Plus,
                start: p,
                end: p + 1,
                value: 6.0,
            });
        }
    }

    // Cell-B specific genes (8..12): high in B, low/absent in A and C, NO nascent in cell A
    for g in 8..12 {
        let base = 10_000 + g * 10_000;
        feed_rna_gene(&mut rna_b, base, 35);
        feed_rna_intron(&mut rna_b, base, 4);
        feed_rna_gene(&mut rna_a, base, 2);
        feed_rna_gene(&mut rna_c, base, 2);
    }

    // Cell-C specific genes (12..16): high in C only
    for g in 12..16 {
        let base = 10_000 + g * 10_000;
        feed_rna_gene(&mut rna_c, base, 35);
        feed_rna_gene(&mut rna_a, base, 2);
        feed_rna_gene(&mut rna_b, base, 2);
    }

    let mut rna_sums = vec![
        rna_a.finalize(&reg),
        rna_b.finalize(&reg),
        rna_c.finalize(&reg),
    ];
    let nasc_a_sum = nasc_a.finalize(&rna_sums, &reg);
    let nasc_paired_sum = nasc_paired.finalize(&rna_sums, &reg);

    assert_eq!(
        nasc_a_sum.calibration.polarity,
        NascentPolarity::AntisenseR1
    );
    assert_eq!(
        nasc_paired_sum.calibration.polarity,
        NascentPolarity::PairedTrack
    );
    assert_eq!(
        nasc_paired_sum.calibration.resolution,
        NascentResolution::SingleNt3Prime
    );

    let mut nasc_sums = vec![nasc_a_sum, nasc_paired_sum];
    let cohort = finalize_cohort_calibration(&mut rna_sums, &mut nasc_sums, &reg);

    // Cell-A RNA (idx 0) MUST match both cell-A nascent tracks, while Cell-B (1) and Cell-C (2) MUST be rejected!
    assert!(
        cohort.affinity.is_matched(0, 0),
        "cellA RNA should match cellA BAM nascent; affinity={:?}, null_p99={}",
        cohort.affinity.affinity,
        cohort.affinity.null_p99
    );
    assert!(cohort.affinity.is_matched(0, 1));
    assert!(!cohort.affinity.is_matched(1, 0));
    assert!(!cohort.affinity.is_matched(1, 1));
    assert!(!cohort.affinity.is_matched(2, 0));
    assert!(!cohort.affinity.is_matched(2, 1));
    assert!(cohort.affinity.beta_nasc[0][0] > 0.0);

    // Locus gating: locus active in cellA with matched nascent -> true; locus active only in cellB -> false
    assert!(cohort.has_nascent_locus(&[30.0, 0.0, 0.0], &[2.0, 2.0]));
    assert!(!cohort.has_nascent_locus(&[0.0, 35.0, 0.0], &[2.0, 2.0]));
    // Unmatched nascent track shouldn't rescue cellA if nascent signal <= noise_floor
    assert!(!cohort.has_nascent_locus(&[30.0, 0.0, 0.0], &[0.0, 0.0]));
}

#[test]
fn nascent_only_pause_peak_polarity_and_fragment_body_resolution() {
    let mut reg = ChromRegistry::new();
    let chr1 = reg.get_or_insert("chr1", 200_000);

    let mut acc_sense = NascentCalibAccumulator::new("gro_sense", false);
    // Construct 10 genes with Sense polarity:
    // Pause peak around TSS (pos = base), high downstream body [base+20, base+2000) on fwd (R1Fwd),
    // and divergent upstream signal [base-1000, base-20) on rev (R1Rev).
    for g in 0..10 {
        let base = 10_000 + g * 10_000;
        // Pause peak + body on R1Fwd
        for p in (base..base + 40).step_by(2) {
            acc_sense.observe_read(&make_aligned_read(
                chr1,
                p,
                &[(p, p + 40)],
                RawOrient::R1Fwd,
                None,
            ));
        }
        for p in (base + 50..base + 1800).step_by(50) {
            acc_sense.observe_read(&make_aligned_read(
                chr1,
                p,
                &[(p, p + 45)],
                RawOrient::R1Fwd,
                None,
            ));
        }
        // Divergent PROMPT upstream [base-600, base-50) on R1Rev
        for p in (base - 600..base - 50).step_by(60) {
            acc_sense.observe_read(&make_aligned_read(
                chr1,
                p,
                &[(p, p + 40)],
                RawOrient::R1Rev,
                None,
            ));
        }
    }

    let summary = acc_sense.finalize(&[], &reg);
    assert_eq!(summary.calibration.polarity, NascentPolarity::Sense);
    assert_eq!(
        summary.calibration.resolution,
        NascentResolution::FragmentBody
    );
    assert!(summary.calibration.active_uq_norm >= 1e-3);
    assert!(summary.calibration.noise_floor > 0.0);

    // PairedTrack FragmentBody (multi-bp intervals)
    let mut acc_bw_body = NascentCalibAccumulator::new("gro_bw_body", true);
    for p in (1000..3000).step_by(100) {
        acc_bw_body.observe_track_interval(&confluence::io::TrackInterval {
            chrom_id: chr1,
            strand: Strand::Plus,
            start: p,
            end: p + 80,
            value: 4.0,
        });
    }
    let bw_body_sum = acc_bw_body.finalize(&[], &reg);
    assert_eq!(
        bw_body_sum.calibration.polarity,
        NascentPolarity::PairedTrack
    );
    assert_eq!(
        bw_body_sum.calibration.resolution,
        NascentResolution::FragmentBody
    );

    // Single-sample (N=1) affinity test
    let _ = compute_sample_affinity(&[], &[summary], &reg);
}

#[test]
fn small_locus_count_homogeneous_cohort_matches_and_rejects_uncorrelated() {
    let mut reg = ChromRegistry::new();
    let chr1 = reg.get_or_insert("chr1", 300_000);

    let mut rna0 = RnaCalibAccumulator::new("rna0");
    let mut rna1 = RnaCalibAccumulator::new("rna1");
    let mut nasc_matched = NascentCalibAccumulator::new("nasc_matched", true);
    let mut nasc_uncorr = NascentCalibAccumulator::new("nasc_uncorr", true);

    // 8 unified loci (k = 8, matching fusions_and_ttz): strongly monotonic expression across loci.
    // Even with k = 8 where the 99th-percentile permutation null can reach ~0.857, an additive
    // margin must not push the match threshold above 1.0 and reject strongly correlated tracks.
    let rna_depths = [10usize, 18, 28, 42, 60, 82, 110, 145];
    let nasc_matched_vals = [1.0f32, 2.5, 2.0, 4.0, 5.5, 7.0, 9.0, 11.0]; // Spearman rho ~ 0.976
    let nasc_uncorr_vals = [9.0f32, 2.0, 11.0, 1.0, 7.0, 4.0, 5.5, 2.5]; // uncorrelated / negative

    for g in 0..8 {
        let base = 10_000 + (g as u32) * 30_000;
        for rep in 0..rna_depths[g] {
            let off = (rep as u32) % 30;
            let read = make_aligned_read(
                chr1,
                base + off,
                &[(base + off, base + 200), (base + 500, base + 700 + off)],
                RawOrient::R1Rev,
                Some(Strand::Plus),
            );
            rna0.observe_read(&read);
            rna1.observe_read(&read);
        }
        for p in (base + 20..base + 1200).step_by(20) {
            nasc_matched.observe_track_interval(&confluence::io::TrackInterval {
                chrom_id: chr1,
                strand: Strand::Plus,
                start: p,
                end: p + 1,
                value: nasc_matched_vals[g],
            });
            nasc_uncorr.observe_track_interval(&confluence::io::TrackInterval {
                chrom_id: chr1,
                strand: Strand::Plus,
                start: p,
                end: p + 1,
                value: nasc_uncorr_vals[g],
            });
        }
    }

    let mut rna_sums = vec![rna0.finalize(&reg), rna1.finalize(&reg)];
    let mut nasc_sums = vec![
        nasc_matched.finalize(&rna_sums, &reg),
        nasc_uncorr.finalize(&rna_sums, &reg),
    ];
    let cohort = finalize_cohort_calibration(&mut rna_sums, &mut nasc_sums, &reg);

    assert!(
        cohort.affinity.is_matched(0, 0) && cohort.affinity.is_matched(1, 0),
        "small-k (k=8) homogeneous strongly correlated nascent track must match; affinity={:?}, null_p99={}",
        cohort.affinity.affinity,
        cohort.affinity.null_p99
    );
    assert!(
        !cohort.affinity.is_matched(0, 1) && !cohort.affinity.is_matched(1, 1),
        "small-k (k=8) uncorrelated nascent track must stay unmatched; affinity={:?}, null_p99={}",
        cohort.affinity.affinity,
        cohort.affinity.null_p99
    );
}

#[test]
fn rna_calibration_fasta_motif_strand_fallback_without_xs_tags() {
    let dir = TempDir::new().unwrap();
    let fa_path = dir.path().join("motif.fa");

    // 20 kb chr1 with canonical GT-AG (+) intron [2000, 3000) and CT-AC (-) intron [8000, 9000)
    let mut seq = vec![b'A'; 20_000];
    seq[2000] = b'G';
    seq[2001] = b'T';
    seq[2998] = b'A';
    seq[2999] = b'G';
    seq[8000] = b'C';
    seq[8001] = b'T';
    seq[8998] = b'A';
    seq[8999] = b'C';
    let seq_str = std::str::from_utf8(&seq).unwrap();
    write_fasta_with_fai(&fa_path, &[("chr1", seq_str)]);
    let fasta = FastaStore::open(&fa_path).unwrap();

    let mut reg = ChromRegistry::new();
    let chr1 = reg.get_or_insert("chr1", 20_000);

    let mut acc_rf = RnaCalibAccumulator::new("xs_less_rf");
    let mut acc_fr = RnaCalibAccumulator::new("xs_less_fr");
    let mut acc_unstr = RnaCalibAccumulator::new("xs_less_unstr");

    for i in 0..12usize {
        // Plus GT-AG intron [2000, 3000), NO XS tag (xs_strand = None)
        let rf_plus = if i % 2 == 0 {
            RawOrient::R1Rev
        } else {
            RawOrient::R2Fwd
        };
        let fr_plus = if i % 2 == 0 {
            RawOrient::R1Fwd
        } else {
            RawOrient::R2Rev
        };
        acc_rf.observe_read(&make_aligned_read(
            chr1,
            1950,
            &[(1950, 2000), (3000, 3050)],
            rf_plus,
            None,
        ));
        acc_fr.observe_read(&make_aligned_read(
            chr1,
            1950,
            &[(1950, 2000), (3000, 3050)],
            fr_plus,
            None,
        ));
        acc_unstr.observe_read(&make_aligned_read(
            chr1,
            1950,
            &[(1950, 2000), (3000, 3050)],
            if i % 2 == 0 { rf_plus } else { fr_plus },
            None,
        ));

        // Minus CT-AC intron [8000, 9000), NO XS tag (xs_strand = None)
        acc_rf.observe_read(&make_aligned_read(
            chr1,
            7950,
            &[(7950, 8000), (9000, 9050)],
            fr_plus,
            None,
        ));
        acc_fr.observe_read(&make_aligned_read(
            chr1,
            7950,
            &[(7950, 8000), (9000, 9050)],
            rf_plus,
            None,
        ));
        acc_unstr.observe_read(&make_aligned_read(
            chr1,
            7950,
            &[(7950, 8000), (9000, 9050)],
            if i % 2 == 0 { fr_plus } else { rf_plus },
            None,
        ));
    }

    let sum_rf = acc_rf.finalize_with_fasta(&reg, Some(&fasta));
    let sum_fr = acc_fr.finalize_with_fasta(&reg, Some(&fasta));
    let sum_unstr = acc_unstr.finalize_with_fasta(&reg, Some(&fasta));

    assert_eq!(sum_rf.calibration.strand_mode, StrandMode::Rf);
    assert_eq!(sum_fr.calibration.strand_mode, StrandMode::Fr);
    assert_eq!(sum_unstr.calibration.strand_mode, StrandMode::Unstranded);
    // Even for genuinely unstranded XS-less libraries, top_loci should recover Plus/Minus from FASTA.
    assert!(sum_unstr.top_loci.iter().any(|l| l.strand == Strand::Plus));
    assert!(sum_unstr.top_loci.iter().any(|l| l.strand == Strand::Minus));
}

#[test]
fn affinity_mixed_protocol_same_cell_line_recovers_via_single_centered_fallback() {
    let mut reg = ChromRegistry::new();
    let chr1 = reg.get_or_insert("chr1", 500_000);

    let mut rna_polya = RnaCalibAccumulator::new("cellA_polya");
    let mut rna_total = RnaCalibAccumulator::new("cellA_total");
    let mut nasc_proseq = NascentCalibAccumulator::new("cellA_proseq", true);

    let feed_rna_gene =
        |acc: &mut RnaCalibAccumulator, base: u32, copies: usize, intron_copies: usize| {
            let e1 = (base, base + 200);
            let e2 = (base + 1200, base + 1400);
            for _ in 0..copies {
                acc.observe_read(&make_aligned_read(
                    chr1,
                    base + 170,
                    &[(base + 170, base + 200), (base + 1200, base + 1230)],
                    RawOrient::R1Rev,
                    Some(Strand::Plus),
                ));
                acc.observe_read(&make_aligned_read(
                    chr1,
                    e1.0,
                    &[e1],
                    RawOrient::R1Rev,
                    None,
                ));
                acc.observe_read(&make_aligned_read(
                    chr1,
                    e2.0,
                    &[e2],
                    RawOrient::R1Rev,
                    None,
                ));
            }
            for _ in 0..intron_copies {
                acc.observe_read(&make_aligned_read(
                    chr1,
                    base + 300,
                    &[(base + 300, base + 1100)],
                    RawOrient::R1Rev,
                    None,
                ));
            }
        };

    // 16 multi-exon genes sharing an expression gradient from the same cell line,
    // with alternating polyA+ vs total-RNA protocol bias so min_pair_corr ~ 0.78 (< 0.85)
    // and within_sample_var >= 0.10 * between_gene_var (is_homogeneous_cohort == false).
    // Double-centering cancels the shared gradient into +/- alternating noise orthogonal to PRO-seq.
    let base_expr = [
        8usize, 10, 12, 15, 18, 21, 25, 29, 34, 39, 45, 52, 60, 69, 79, 90,
    ];
    for (g, &expr) in base_expr.iter().enumerate() {
        let base = 10_000 + (g as u32) * 10_000;
        let (polya_c, total_c) = if g % 2 == 0 {
            ((expr * 4) / 3, ((expr * 3) / 4).max(2))
        } else {
            (((expr * 3) / 4).max(2), (expr * 4) / 3)
        };
        feed_rna_gene(&mut rna_polya, base, polya_c, 1);
        feed_rna_gene(&mut rna_total, base, total_c, (polya_c / 4).max(1));

        let nasc_val = ((g + 1) as f32) * 1.5;
        for p in (base + 20..base + 1400).step_by(20) {
            nasc_proseq.observe_track_interval(&confluence::io::TrackInterval {
                chrom_id: chr1,
                strand: Strand::Plus,
                start: p,
                end: p + 1,
                value: nasc_val,
            });
        }
    }

    let rna_sums = vec![rna_polya.finalize(&reg), rna_total.finalize(&reg)];
    let nasc_sums = vec![nasc_proseq.finalize(&rna_sums, &reg)];
    let mat = compute_sample_affinity(&rna_sums, &nasc_sums, &reg);

    assert!(
        mat.matched[0][0] && mat.matched[1][0],
        "mixed-protocol same-cell-line cohort must recover via single-centered fallback; affinity={:?}, matched={:?}, null_p99={}",
        mat.affinity,
        mat.matched,
        mat.null_p99
    );
    assert!(mat.affinity[0][0] >= 0.30 && mat.affinity[1][0] >= 0.30);
    assert!(mat.beta_nasc[0][0] >= 0.0 && mat.beta_nasc[1][0] >= 0.0);
}

#[test]
fn affinity_heterogeneous_panel_unmatched_track_does_not_trigger_fallback() {
    let mut reg = ChromRegistry::new();
    let chr1 = reg.get_or_insert("chr1", 500_000);

    let mut rna_a = RnaCalibAccumulator::new("cellA_rna");
    let mut rna_b = RnaCalibAccumulator::new("cellB_rna");
    let mut rna_c = RnaCalibAccumulator::new("cellC_rna");
    let mut nasc_d = NascentCalibAccumulator::new("cellD_unmatched_nasc", true);

    let feed_rna_gene = |acc: &mut RnaCalibAccumulator, base: u32, copies: usize| {
        let e1 = (base, base + 200);
        let e2 = (base + 1200, base + 1400);
        for _ in 0..copies {
            acc.observe_read(&make_aligned_read(
                chr1,
                base + 170,
                &[(base + 170, base + 200), (base + 1200, base + 1230)],
                RawOrient::R1Rev,
                Some(Strand::Plus),
            ));
            acc.observe_read(&make_aligned_read(
                chr1,
                e1.0,
                &[e1],
                RawOrient::R1Rev,
                None,
            ));
            acc.observe_read(&make_aligned_read(
                chr1,
                e2.0,
                &[e2],
                RawOrient::R1Rev,
                None,
            ));
        }
    };

    // 3 distinct cell types (min_pair_corr < 0.50):
    // Genes 0..4: shared housekeeping across all 3 RNA samples and unrelated 4th cell type D
    for g in 0..4u32 {
        let base = 10_000 + g * 10_000;
        let copies = 30 + (g as usize) * 5;
        feed_rna_gene(&mut rna_a, base, copies);
        feed_rna_gene(&mut rna_b, base, copies);
        feed_rna_gene(&mut rna_c, base, copies);
        for p in (base + 20..base + 1400).step_by(20) {
            nasc_d.observe_track_interval(&confluence::io::TrackInterval {
                chrom_id: chr1,
                strand: Strand::Plus,
                start: p,
                end: p + 1,
                value: 4.0 + (g as f32),
            });
        }
    }

    // Cell-A specific genes (4..8)
    for g in 4..8u32 {
        let base = 10_000 + g * 10_000;
        feed_rna_gene(&mut rna_a, base, 45);
        feed_rna_gene(&mut rna_b, base, 2);
        feed_rna_gene(&mut rna_c, base, 2);
    }

    // Cell-B specific genes (8..12)
    for g in 8..12u32 {
        let base = 10_000 + g * 10_000;
        feed_rna_gene(&mut rna_a, base, 2);
        feed_rna_gene(&mut rna_b, base, 45);
        feed_rna_gene(&mut rna_c, base, 2);
    }

    // Cell-C specific genes (12..16)
    for g in 12..16u32 {
        let base = 10_000 + g * 10_000;
        feed_rna_gene(&mut rna_a, base, 2);
        feed_rna_gene(&mut rna_b, base, 2);
        feed_rna_gene(&mut rna_c, base, 45);
    }

    // Unrelated 4th cell type D genes (16..20): nascent active only in D, basal in A/B/C
    for g in 16..20u32 {
        let base = 10_000 + g * 10_000;
        feed_rna_gene(&mut rna_a, base, 2);
        feed_rna_gene(&mut rna_b, base, 2);
        feed_rna_gene(&mut rna_c, base, 2);
        for p in (base + 20..base + 1400).step_by(20) {
            nasc_d.observe_track_interval(&confluence::io::TrackInterval {
                chrom_id: chr1,
                strand: Strand::Plus,
                start: p,
                end: p + 1,
                value: 8.0,
            });
        }
    }

    let rna_sums = vec![
        rna_a.finalize(&reg),
        rna_b.finalize(&reg),
        rna_c.finalize(&reg),
    ];
    let nasc_sums = vec![nasc_d.finalize(&rna_sums, &reg)];
    let mat = compute_sample_affinity(&rna_sums, &nasc_sums, &reg);

    assert!(
        mat.matched.iter().all(|row| !row[0]),
        "heterogeneous panel with min_pair_corr < 0.65 must NOT match unrelated 4th cell type; affinity={:?}, matched={:?}",
        mat.affinity,
        mat.matched
    );
}

#[test]
fn affinity_high_variance_mixed_protocol_cohort_triggers_fallback() {
    let mut reg = ChromRegistry::new();
    let chr1 = reg.get_or_insert("chr1", 500_000);

    let mut rna_polya = RnaCalibAccumulator::new("cellA_polya_hv");
    let mut rna_total = RnaCalibAccumulator::new("cellA_total_hv");
    let mut nasc_gro = NascentCalibAccumulator::new("cellA_gro_hv", true);

    let feed_rna_gene =
        |acc: &mut RnaCalibAccumulator, base: u32, copies: usize, intron_copies: usize| {
            let e1 = (base, base + 200);
            let e2 = (base + 1200, base + 1400);
            for _ in 0..copies {
                acc.observe_read(&make_aligned_read(
                    chr1,
                    base + 170,
                    &[(base + 170, base + 200), (base + 1200, base + 1230)],
                    RawOrient::R1Rev,
                    Some(Strand::Plus),
                ));
                acc.observe_read(&make_aligned_read(
                    chr1,
                    e1.0,
                    &[e1],
                    RawOrient::R1Rev,
                    None,
                ));
                acc.observe_read(&make_aligned_read(
                    chr1,
                    e2.0,
                    &[e2],
                    RawOrient::R1Rev,
                    None,
                ));
            }
            for _ in 0..intron_copies {
                acc.observe_read(&make_aligned_read(
                    chr1,
                    base + 300,
                    &[(base + 300, base + 1100)],
                    RawOrient::R1Rev,
                    None,
                ));
            }
        };

    // 24 genes from the same cell line with polyA+ vs total-RNA protocol skew
    // so pairwise Spearman correlation sits in ~0.50-0.60 (< 0.65, >= 0.45), mimicking
    // gm12878_test_chrs with -f FASTA orientation.
    let base_expr = [
        4usize, 5, 7, 9, 12, 16, 21, 27, 34, 43, 54, 67, 83, 102, 125, 152, 184, 222, 267, 320,
        382, 455, 540, 640,
    ];
    for (g, &expr) in base_expr.iter().enumerate() {
        let base = 10_000 + (g as u32) * 10_000;
        let (polya_c, total_c) = if g % 2 == 0 {
            ((expr * 12) / 5, ((expr * 5) / 12).max(2))
        } else {
            (((expr * 5) / 12).max(2), (expr * 12) / 5)
        };
        feed_rna_gene(&mut rna_polya, base, polya_c, 1);
        feed_rna_gene(&mut rna_total, base, total_c, (polya_c / 4).max(1));

        let nasc_val = ((g + 1) as f32) * 1.5;
        for p in (base + 20..base + 1400).step_by(20) {
            nasc_gro.observe_track_interval(&confluence::io::TrackInterval {
                chrom_id: chr1,
                strand: Strand::Plus,
                start: p,
                end: p + 1,
                value: nasc_val,
            });
        }
    }

    let rna_sums = vec![rna_polya.finalize(&reg), rna_total.finalize(&reg)];
    let nasc_sums = vec![nasc_gro.finalize(&rna_sums, &reg)];
    let mat = compute_sample_affinity(&rna_sums, &nasc_sums, &reg);

    assert!(
        mat.matched[0][0] && mat.matched[1][0],
        "high-variance mixed-protocol same-cell-line cohort (min_pair_corr ~0.50-0.60) must recover via single-centered fallback; affinity={:?}, matched={:?}, null_p99={}",
        mat.affinity,
        mat.matched,
        mat.null_p99
    );
    assert!(mat.affinity[0][0] >= 0.30 && mat.affinity[1][0] >= 0.30);
    assert!(mat.beta_nasc[0][0] > 0.0 && mat.beta_nasc[1][0] > 0.0);
}

#[test]
fn multimapper_nh_le_10_secondary_admitted_with_1_over_nh_and_excluded_from_calib() {
    let dir = TempDir::new().unwrap();
    let bam_path = dir.path().join("multimap.bam");

    let prim_pair = Flags::SEGMENTED | Flags::PROPERLY_SEGMENTED | Flags::FIRST_SEGMENT;
    let sec_pair = prim_pair | Flags::SECONDARY;

    let mut recs = vec![
        // Baseline primary unique read
        SamRecSpec {
            name: "uniq".into(),
            flags: prim_pair | Flags::REVERSE_COMPLEMENTED,
            ref_id: Some(0),
            pos_1based: Some(101),
            mapq: Some(60),
            cigar: vec![
                Op::new(Kind::Match, 25),
                Op::new(Kind::Skip, 200),
                Op::new(Kind::Match, 25),
            ],
            mate_ref_id: Some(0),
            mate_pos_1based: Some(320),
            tlen: 240,
            nh: Some(1),
            xs: Some('+'),
            ..Default::default()
        },
        // (a) primary + 3 secondary alignments with NH=4, MAPQ=0
        SamRecSpec {
            name: "mm4".into(),
            flags: prim_pair,
            ref_id: Some(0),
            pos_1based: Some(501),
            mapq: Some(0),
            cigar: vec![
                Op::new(Kind::Match, 30),
                Op::new(Kind::Skip, 150),
                Op::new(Kind::Match, 30),
            ],
            mate_ref_id: Some(0),
            mate_pos_1based: Some(700),
            tlen: 230,
            nh: Some(4),
            xs: Some('+'),
            ..Default::default()
        },
        SamRecSpec {
            name: "mm4".into(),
            flags: sec_pair,
            ref_id: Some(0),
            pos_1based: Some(1001),
            mapq: Some(0),
            cigar: vec![
                Op::new(Kind::Match, 2),
                Op::new(Kind::Skip, 150),
                Op::new(Kind::Match, 48),
            ],
            mate_ref_id: Some(0),
            mate_pos_1based: Some(1300),
            tlen: 350,
            nh: Some(4),
            xs: Some('-'),
            ..Default::default()
        },
        SamRecSpec {
            name: "mm4".into(),
            flags: sec_pair,
            ref_id: Some(0),
            pos_1based: Some(2001),
            mapq: Some(0),
            cigar: vec![Op::new(Kind::Match, 50)],
            mate_ref_id: Some(0),
            mate_pos_1based: Some(2400),
            tlen: 450,
            nh: Some(4),
            ..Default::default()
        },
        SamRecSpec {
            name: "mm4".into(),
            flags: sec_pair | Flags::REVERSE_COMPLEMENTED,
            ref_id: Some(0),
            pos_1based: Some(3001),
            mapq: Some(0),
            cigar: vec![Op::new(Kind::Match, 50)],
            mate_ref_id: Some(0),
            mate_pos_1based: Some(3500),
            tlen: 550,
            nh: Some(4),
            ..Default::default()
        },
        // (b) NH=12, MAPQ=0 -> rejected
        SamRecSpec {
            name: "nh12_prim".into(),
            flags: Flags::empty(),
            ref_id: Some(0),
            pos_1based: Some(4001),
            mapq: Some(0),
            cigar: vec![Op::new(Kind::Match, 50)],
            nh: Some(12),
            ..Default::default()
        },
        SamRecSpec {
            name: "nh12_sec".into(),
            flags: Flags::SECONDARY,
            ref_id: Some(0),
            pos_1based: Some(4101),
            mapq: Some(0),
            cigar: vec![Op::new(Kind::Match, 50)],
            nh: Some(12),
            ..Default::default()
        },
        // (c) NH=1 or missing NH, MAPQ=0 -> rejected
        SamRecSpec {
            name: "nh1_mapq0".into(),
            flags: Flags::empty(),
            ref_id: Some(0),
            pos_1based: Some(4201),
            mapq: Some(0),
            cigar: vec![Op::new(Kind::Match, 50)],
            nh: Some(1),
            ..Default::default()
        },
        SamRecSpec {
            name: "no_nh_mapq0".into(),
            flags: Flags::empty(),
            ref_id: Some(0),
            pos_1based: Some(4301),
            mapq: Some(0),
            cigar: vec![Op::new(Kind::Match, 50)],
            nh: None,
            ..Default::default()
        },
        // (d) supplementary, NH=2, MAPQ=3 -> rejected
        SamRecSpec {
            name: "supp_nh2".into(),
            flags: Flags::SUPPLEMENTARY,
            ref_id: Some(0),
            pos_1based: Some(4401),
            mapq: Some(3),
            cigar: vec![Op::new(Kind::Match, 50)],
            nh: Some(2),
            ..Default::default()
        },
    ];
    recs.sort_by_key(|r| r.pos_1based.unwrap_or(usize::MAX));
    write_bam(&bam_path, &[("chr1", 10_000)], Some("coordinate"), &recs);

    let mut reg = ChromRegistry::new();
    let _ = reg.get_or_insert("chr1", 10_000);

    // 1. Default AlignmentStream::open (used by NascentTrackReader) MUST still reject secondary / MAPQ=0
    let mut default_reads = Vec::new();
    AlignmentStream::open(&bam_path, &mut reg, None)
        .unwrap()
        .stream_reads(|r| {
            default_reads.push(r);
            Ok(())
        })
        .unwrap();
    assert_eq!(default_reads.len(), 1);
    assert_eq!(default_reads[0].start, 100);
    assert!(!default_reads[0].is_secondary);

    let mut nasc_reader =
        NascentTrackReader::open(&NascentInputKind::Bam(bam_path.clone()), &mut reg, None).unwrap();
    let mut nasc_reads = Vec::new();
    nasc_reader
        .stream_all(
            &mut reg,
            |r| {
                nasc_reads.push(r);
                Ok(())
            },
            |_| Ok(()),
        )
        .unwrap();
    assert_eq!(nasc_reads.len(), 1);

    // 2. Opt-in RNA multi-mapper stream admits primary + secondary with 2 <= NH <= 10
    let mut mm_reads = Vec::new();
    AlignmentStream::open_readonly_with_multimap(&bam_path, &reg, None, true)
        .unwrap()
        .stream_reads(|r| {
            mm_reads.push(r);
            Ok(())
        })
        .unwrap();
    assert_eq!(mm_reads.len(), 5, "expected uniq + 4 mm4 alignments");

    let mm4: Vec<_> = mm_reads.iter().filter(|r| r.nh == 4).collect();
    assert_eq!(mm4.len(), 4);
    assert_eq!(mm4.iter().filter(|r| r.is_secondary).count(), 3);
    assert_eq!(mm4.iter().filter(|r| !r.is_secondary).count(), 1);
    for r in &mm4 {
        assert!((r.weight() - 0.25).abs() < 1e-6);
    }
    let wt_sum: f32 = mm4.iter().map(|r| r.weight()).sum();
    assert!((wt_sum - 1.0).abs() < 1e-6);
    // Rejected reads at 4000..4450 must not appear
    assert!(mm_reads.iter().all(|r| r.start < 4000));

    // 3. RnaCalibAccumulator::observe_read skips read.is_secondary completely
    let mut acc_prim_only = RnaCalibAccumulator::new("prim_only");
    let mut acc_with_sec = RnaCalibAccumulator::new("with_sec");
    for r in &mm_reads {
        if !r.is_secondary {
            acc_prim_only.observe_read(r);
        }
        acc_with_sec.observe_read(r);
    }
    let sum_prim = acc_prim_only.finalize(&reg);
    let sum_all = acc_with_sec.finalize(&reg);
    assert_eq!(
        sum_all.calibration.strand_mode,
        sum_prim.calibration.strand_mode
    );
    assert_eq!(
        sum_all.calibration.insert_median,
        sum_prim.calibration.insert_median
    );
    assert_eq!(
        sum_all.calibration.insert_p99,
        sum_prim.calibration.insert_p99
    );
    assert_eq!(
        sum_all.calibration.junction_error_model,
        sum_prim.calibration.junction_error_model
    );
    assert_eq!(
        sum_all.calibration.norm_factor,
        sum_prim.calibration.norm_factor
    );
    assert_eq!(sum_all.calibration.mu_bg, sum_prim.calibration.mu_bg);
    assert_eq!(
        sum_all.calibration.mapped_bp,
        sum_prim.calibration.mapped_bp
    );
}

#[test]
fn rna_norm_factor_uses_all_expressed_spliced_loci_and_handles_zero_spliced_fallback() {
    let mut reg = ChromRegistry::new();
    let chr1 = reg.get_or_insert("chr1", 50_000_000);

    let mut acc = RnaCalibAccumulator::new("all_spliced");
    let feed_spliced =
        |acc: &mut RnaCalibAccumulator, base: u32, cov_reads: usize, junc_reads: usize| {
            let e1 = (base, base + 200);
            let e2 = (base + 600, base + 800);
            for _ in 0..junc_reads {
                acc.observe_read(&make_aligned_read(
                    chr1,
                    base + 170,
                    &[(base + 170, base + 200), (base + 600, base + 630)],
                    RawOrient::R1Rev,
                    Some(Strand::Plus),
                ));
            }
            for _ in 0..cov_reads {
                acc.observe_read(&make_aligned_read(
                    chr1,
                    e1.0,
                    &[e1],
                    RawOrient::R1Rev,
                    None,
                ));
                acc.observe_read(&make_aligned_read(
                    chr1,
                    e2.0,
                    &[e2],
                    RawOrient::R1Rev,
                    None,
                ));
            }
        };

    // 500 high-expression 200x spliced loci
    for g in 0..500u32 {
        let base = 10_000 + g * 5_000;
        feed_spliced(&mut acc, base, 200, 30);
    }
    // 1,500 moderate 10x spliced loci
    for g in 500..2_000u32 {
        let base = 10_000 + g * 5_000;
        feed_spliced(&mut acc, base, 10, 5);
    }

    let sum = acc.finalize(&reg);
    assert_eq!(
        sum.top_loci.len(),
        500,
        "top_loci must stay truncated to 500"
    );
    assert!(
        sum.calibration.norm_factor < 30.0 && sum.calibration.norm_factor >= 5.0,
        "norm_factor should reflect all 2,000 expressed spliced loci (~10x), got {}",
        sum.calibration.norm_factor
    );

    // 0-spliced-loci library with active 50-bp bins -> falls back cleanly to active 50-bp median >= 1.0
    let mut acc_nosplice = RnaCalibAccumulator::new("zero_spliced");
    for _ in 0..8 {
        acc_nosplice.observe_read(&make_aligned_read(
            chr1,
            1_000,
            &[(1_000, 1_500)],
            RawOrient::R1Rev,
            None,
        ));
    }
    let sum_nosplice = acc_nosplice.finalize(&reg);
    assert!(sum_nosplice.top_loci.is_empty());
    assert!(
        (sum_nosplice.calibration.norm_factor - 8.0).abs() < 1.0
            && sum_nosplice.calibration.norm_factor >= 1.0,
        "zero-spliced fallback norm_factor expected ~8.0, got {}",
        sum_nosplice.calibration.norm_factor
    );

    // Completely empty library -> returns 1.0
    let acc_empty = RnaCalibAccumulator::new("empty");
    let sum_empty = acc_empty.finalize(&reg);
    assert_eq!(sum_empty.calibration.norm_factor, 1.0);
}

#[test]
fn rna_calibration_per_strand_mu_bg_avoids_opposite_strand_inflation() {
    let mut reg = ChromRegistry::new();
    let chr1 = reg.get_or_insert("chr1", 500_000);

    // Case 1: Stranded RF library with heavy transcription across 400 kb on + strand
    // and quiet low-background reads on - strand.
    let mut acc = RnaCalibAccumulator::new("asymmetric_strand");
    // Establish RF strand mode via + spliced junctions
    for _ in 0..20 {
        acc.observe_read(&make_aligned_read(
            chr1,
            1_950,
            &[(1_950, 2_000), (3_000, 3_050)],
            RawOrient::R1Rev,
            Some(Strand::Plus),
        ));
    }
    // Broad + strand (R1Rev under RF) expression across 400 of 500 1-kb windows
    for w in 0..400u32 {
        let start = w * 1_000;
        let copies = if w < 200 { 2 } else { 20 };
        for _ in 0..copies {
            acc.observe_read(&make_aligned_read(
                chr1,
                start,
                &[(start, start + 1_000)],
                RawOrient::R1Rev,
                None,
            ));
        }
    }
    // Quiet - strand (R1Fwd under RF): sparse single 50-bp reads in 20 1-kb windows -> 0.05 cov/1kb
    for w in 0..20u32 {
        let start = 10_000 + w * 20_000;
        acc.observe_read(&make_aligned_read(
            chr1,
            start,
            &[(start, start + 50)],
            RawOrient::R1Fwd,
            None,
        ));
    }
    let sum = acc.finalize(&reg);
    assert_eq!(sum.calibration.strand_mode, StrandMode::Rf);
    assert!(
        sum.calibration.mu_bg < 0.1,
        "opposite-strand expression inflated mu_bg to {}",
        sum.calibration.mu_bg
    );

    // Case 2: Stranded RF library with reads ONLY on + strand (empty - strand)
    // must use the populated + strand rather than returning hardcoded (0.05, 1.0).
    let mut acc_one_strand = RnaCalibAccumulator::new("single_populated_strand");
    for _ in 0..20 {
        acc_one_strand.observe_read(&make_aligned_read(
            chr1,
            1_950,
            &[(1_950, 2_000), (3_000, 3_050)],
            RawOrient::R1Rev,
            Some(Strand::Plus),
        ));
    }
    // Populate 450 of 500 1-kb windows on + strand with moderate background ~0.5..5.0
    for w in 0..450u32 {
        let start = w * 1_000;
        let copies = if w < 300 { 1 } else { 8 };
        for _ in 0..copies {
            acc_one_strand.observe_read(&make_aligned_read(
                chr1,
                start,
                &[(start, start + 500)],
                RawOrient::R1Rev,
                None,
            ));
        }
    }
    let sum_one = acc_one_strand.finalize(&reg);
    assert_eq!(sum_one.calibration.strand_mode, StrandMode::Rf);
    assert!(
        sum_one.calibration.mu_bg > 0.10,
        "populated-only strand should not fall back to empty-strand 0.05; got {}",
        sum_one.calibration.mu_bg
    );
}

#[test]
fn nascent_calibration_uniform_sampling_removes_16x_mrna_oversampling() {
    let mut reg = ChromRegistry::new();
    let chr1 = reg.get_or_insert("chr1", 15_000_000);

    // Build 500 spliced RNA loci (all top_loci) in [10_000 .. 2_510_000)
    let mut rna_acc = RnaCalibAccumulator::new("rna");
    for g in 0..500u32 {
        let base = 10_000 + g * 5_000;
        for _ in 0..5 {
            rna_acc.observe_read(&make_aligned_read(
                chr1,
                base + 170,
                &[(base + 170, base + 200), (base + 600, base + 630)],
                RawOrient::R1Rev,
                Some(Strand::Plus),
            ));
        }
        rna_acc.observe_read(&make_aligned_read(
            chr1,
            base,
            &[(base, base + 200), (base + 600, base + 800)],
            RawOrient::R1Rev,
            None,
        ));
    }
    let rna_sums = vec![rna_acc.finalize(&reg)];
    assert_eq!(rna_sums[0].top_loci.len(), 500);

    let mut nasc_acc = NascentCalibAccumulator::new_with_rna_targets("proseq", true, &rna_sums);
    // 500 high-signal mRNAs inside rna_targets: 200 bp each at signal 100.0
    for g in 0..500u32 {
        let base = 10_000 + g * 5_000;
        nasc_acc.observe_track_interval(&confluence::io::TrackInterval {
            chrom_id: chr1,
            strand: Strand::Plus,
            start: base,
            end: base + 200,
            value: 100.0,
        });
    }
    // 2,000 moderate eRNAs/lncRNAs outside rna_targets: 200 bp each at signal 2.0
    for e in 0..2_000u32 {
        let base = 3_000_000 + e * 5_000;
        nasc_acc.observe_track_interval(&confluence::io::TrackInterval {
            chrom_id: chr1,
            strand: Strand::Plus,
            start: base,
            end: base + 200,
            value: 2.0,
        });
    }

    let nasc_sum = nasc_acc.finalize(&rna_sums, &reg);
    assert!(
        nasc_sum.calibration.active_uq_norm < 10.0,
        "uniform sampling must not oversample top-500 mRNAs 16x; active_uq_norm={}",
        nasc_sum.calibration.active_uq_norm
    );
    // Dense 10-bp bins inside rna_targets must still be retained for affinity queries
    let sig = nasc_sum.query_sense_signal(chr1, 10_000, 10_200, Strand::Plus);
    assert!(
        (sig - 100.0).abs() < 1e-3,
        "expected dense target signal ~100.0, got {sig}"
    );
}
