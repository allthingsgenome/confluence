mod common;

use common::{write_bam, write_bedgraph, write_fasta_with_fai, write_minimal_bigwig, SamRecSpec};
use noodles::sam::alignment::record::cigar::{op::Kind, Op};
use noodles::sam::alignment::record::Flags;
use std::collections::HashSet;
use std::fs;
use std::path::Path;
use std::process::{Command, Output};
use tempfile::TempDir;

fn confluence_bin() -> &'static str {
    env!("CARGO_BIN_EXE_confluence")
}

fn run_confluence(args: &[String]) -> Output {
    Command::new(confluence_bin())
        .args(args)
        .output()
        .expect("execute confluence binary")
}

fn build_synthetic_multi_gene_bam(
    bam_path: &Path,
    chrom_len: usize,
    genes: &[(u32, u32, u32, u32, usize)], // (e1_s, e1_e, e2_s, e2_e, depth)
    include_single_exon: Option<(u32, u32, usize)>,
) {
    let rf_r1 = Flags::SEGMENTED
        | Flags::PROPERLY_SEGMENTED
        | Flags::FIRST_SEGMENT
        | Flags::REVERSE_COMPLEMENTED;
    let rf_r2 = Flags::SEGMENTED | Flags::PROPERLY_SEGMENTED | Flags::LAST_SEGMENT;

    let mut recs: Vec<SamRecSpec> = Vec::new();
    for (g_idx, &(e1_s, e1_e, e2_s, e2_e, depth)) in genes.iter().enumerate() {
        if depth == 0 {
            continue;
        }
        let intron_len = (e2_s - e1_e) as usize;
        // Spliced junction reads spanning e1 -> e2
        for i in 0..depth {
            let ov1 = 40usize;
            let ov2 = 40usize;
            let start0 = e1_e as usize - ov1;
            recs.push(SamRecSpec {
                name: format!("g{g_idx}_j_{i}"),
                flags: rf_r1,
                ref_id: Some(0),
                pos_1based: Some(start0 + 1),
                mapq: Some(60),
                cigar: vec![
                    Op::new(Kind::Match, ov1),
                    Op::new(Kind::Skip, intron_len),
                    Op::new(Kind::Match, ov2),
                ],
                mate_ref_id: Some(0),
                mate_pos_1based: Some(e2_s as usize + 1),
                tlen: (e2_e - e1_s) as i32,
                xs: Some('+'),
                nh: Some(1),
                nm: Some(0),
                ..Default::default()
            });
        }

        // Dense exon coverage across full [e1_s, e1_e) and [e2_s, e2_e) + proper-pair reads inside exons
        let e1_len = (e1_e - e1_s) as usize;
        let e2_len = (e2_e - e2_s) as usize;
        let span1 = e1_len.saturating_sub(60);
        let span2 = e2_len.saturating_sub(60);
        for i in 0..depth {
            let off1 = if depth <= 1 || span1 == 0 {
                0
            } else {
                (i * span1) / (depth - 1)
            };
            let rlen1 = 60.min(e1_len - off1);
            recs.push(SamRecSpec {
                name: format!("g{g_idx}_e1_{i}"),
                flags: rf_r1,
                ref_id: Some(0),
                pos_1based: Some(e1_s as usize + off1 + 1),
                mapq: Some(60),
                cigar: vec![Op::new(Kind::Match, rlen1)],
                mate_ref_id: Some(0),
                mate_pos_1based: Some(e1_s as usize + off1 + 1),
                tlen: 180,
                nh: Some(1),
                ..Default::default()
            });
            recs.push(SamRecSpec {
                name: format!("g{g_idx}_e1_{i}_m"),
                flags: rf_r2,
                ref_id: Some(0),
                pos_1based: Some(e1_s as usize + off1 + 1),
                mapq: Some(60),
                cigar: vec![Op::new(Kind::Match, rlen1)],
                mate_ref_id: Some(0),
                mate_pos_1based: Some(e1_s as usize + off1 + 1),
                tlen: -180,
                nh: Some(1),
                ..Default::default()
            });

            let off2 = if depth <= 1 || span2 == 0 {
                0
            } else {
                (i * span2) / (depth - 1)
            };
            let rlen2 = 60.min(e2_len - off2);
            recs.push(SamRecSpec {
                name: format!("g{g_idx}_e2_{i}"),
                flags: rf_r2,
                ref_id: Some(0),
                pos_1based: Some(e2_s as usize + off2 + 1),
                mapq: Some(60),
                cigar: vec![Op::new(Kind::Match, rlen2)],
                mate_ref_id: Some(0),
                mate_pos_1based: Some(e1_s as usize + 1),
                tlen: -((e2_e - e1_s) as i32),
                nh: Some(1),
                ..Default::default()
            });
        }
    }

    if let Some((se_s, se_e, depth)) = include_single_exon {
        let se_len = (se_e - se_s) as usize;
        for i in 0..depth {
            let off = (i * 7) % se_len.saturating_sub(80).max(1);
            let rlen = 80.min(se_len - off);
            recs.push(SamRecSpec {
                name: format!("se_{i}"),
                flags: rf_r1,
                ref_id: Some(0),
                pos_1based: Some(se_s as usize + off + 1),
                mapq: Some(60),
                cigar: vec![Op::new(Kind::Match, rlen)],
                nh: Some(1),
                ..Default::default()
            });
        }
    }

    recs.sort_by_key(|r| {
        (
            r.ref_id.unwrap_or(usize::MAX),
            r.pos_1based.unwrap_or(usize::MAX),
        )
    });
    write_bam(bam_path, &[("chr1", chrom_len)], Some("coordinate"), &recs);
}

fn build_genome_with_splice_and_polya(
    len: usize,
    genes: &[(u32, u32, u32, u32, usize)],
) -> Vec<u8> {
    let mut seq = vec![b'C'; len];
    for &(_e1_s, e1_e, e2_s, e2_e, _) in genes {
        // Canonical GT-AG intron [e1_e, e2_s)
        if (e1_e as usize + 2) <= len && (e2_s as usize) <= len && e2_s >= e1_e + 4 {
            seq[e1_e as usize] = b'G';
            seq[e1_e as usize + 1] = b'T';
            seq[e2_s as usize - 2] = b'A';
            seq[e2_s as usize - 1] = b'G';
        }
        // Canonical AATAAA polyA hexamer in [-40, -10] before e2_e
        if e2_e >= 30 && (e2_e as usize) <= len {
            let pa_pos = (e2_e - 25) as usize;
            seq[pa_pos..pa_pos + 6].copy_from_slice(b"AATAAA");
        }
    }
    seq
}

fn count_gtf_transcripts(gtf_text: &str) -> usize {
    gtf_text
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
        .filter(|l| l.split('\t').nth(2) == Some("transcript"))
        .count()
}

fn validate_gtf_basic_schema(gtf_text: &str, expect_nascent_attrs: bool) {
    for line in gtf_text.lines() {
        if line.trim().is_empty() || line.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        assert_eq!(cols.len(), 9, "GTF2 must have 9 tab columns: {line}");
        assert_eq!(cols[1], "confluence");
        let start_1: u32 = cols[3].parse().expect("valid 1-based start");
        let end_1: u32 = cols[4].parse().expect("valid 1-based end");
        assert!(start_1 >= 1 && end_1 >= start_1);
        assert!(matches!(cols[6], "+" | "-" | "."));
        assert_eq!(cols[7], ".");

        if cols[2] == "transcript" {
            let score: i32 = cols[5].parse().expect("transcript score must be integer");
            assert!((0..=1000).contains(&score));
            for req in [
                "gene_id \"CONF.G",
                "transcript_id \"CONF.G",
                "cov \"",
                "FPKM \"",
                "TPM \"",
                "conf \"",
                "samples_active \"",
            ] {
                assert!(cols[8].contains(req), "missing attr {req} in: {}", cols[8]);
            }
            if expect_nascent_attrs {
                assert!(
                    cols[8].contains("nascent_matched \""),
                    "missing nascent_matched: {}",
                    cols[8]
                );
                assert!(
                    cols[8].contains("tss_support \""),
                    "missing tss_support: {}",
                    cols[8]
                );
            } else {
                assert!(
                    !cols[8].contains("nascent_matched \""),
                    "unexpected nascent_matched: {}",
                    cols[8]
                );
            }
        } else {
            assert_eq!(cols[2], "exon");
            assert_eq!(cols[5], ".");
            assert!(cols[8].contains("exon_number \""));
        }
    }
}

#[test]
fn e2e_rna_only_determinism_fasta_and_write_candidates() {
    let dir = TempDir::new().unwrap();
    let d = dir.path();

    let chrom_len = 80_000usize;
    let genes = vec![
        (1_000, 1_300, 2_000, 2_400, 20),
        (5_000, 5_300, 6_000, 6_450, 30),
        (12_000, 12_350, 13_200, 13_600, 15),
        (20_000, 20_300, 21_500, 22_000, 25),
        (30_000, 30_400, 31_200, 31_700, 18),
    ];
    let genes_s2 = vec![
        (1_000, 1_300, 2_000, 2_400, 10),
        (5_000, 5_300, 6_000, 6_450, 40),
        (12_000, 12_350, 13_200, 13_600, 22),
        (20_000, 20_300, 21_500, 22_000, 5),
        (30_000, 30_400, 31_200, 31_700, 35),
    ];

    let bam1 = d.join("sample1.bam");
    let bam2 = d.join("sample2.bam");
    build_synthetic_multi_gene_bam(&bam1, chrom_len, &genes, Some((42_000, 42_500, 20)));
    build_synthetic_multi_gene_bam(&bam2, chrom_len, &genes_s2, Some((42_000, 42_500, 15)));

    let fa_path = d.join("genome.fa");
    let seq = build_genome_with_splice_and_polya(chrom_len, &genes);
    write_fasta_with_fai(&fa_path, &[("chr1", std::str::from_utf8(&seq).unwrap())]);

    // 1. RNA-only N=1 without -f
    let out_n1 = d.join("n1/out");
    let res_n1 = run_confluence(&[
        "--rna".into(),
        bam1.to_string_lossy().into_owned(),
        "-o".into(),
        out_n1.to_string_lossy().into_owned(),
    ]);
    assert!(
        res_n1.status.success(),
        "N=1 failed: {}",
        String::from_utf8_lossy(&res_n1.stderr)
    );
    assert!(d.join("n1/out.gtf").exists());
    assert!(d.join("n1/out.quant.tsv").exists());
    assert!(!d.join("n1/out.nascent.gtf").exists());

    // 2. RNA-only N=2 with -f, -t 1 vs -t 4 determinism + --write-candidates non-interference
    let out_t1 = d.join("n2_t1/cohort");
    let res_t1 = run_confluence(&[
        "--rna".into(),
        format!("{},{}", bam1.display(), bam2.display()),
        "-f".into(),
        fa_path.to_string_lossy().into_owned(),
        "-t".into(),
        "1".into(),
        "-o".into(),
        out_t1.to_string_lossy().into_owned(),
    ]);
    assert!(
        res_t1.status.success(),
        "N=2 -t 1 failed: {}",
        String::from_utf8_lossy(&res_t1.stderr)
    );

    let out_t4 = d.join("n2_t4/cohort");
    let cands_path = d.join("n2_t4/all_candidates.gtf");
    let res_t4 = run_confluence(&[
        "--rna".into(),
        bam1.to_string_lossy().into_owned(),
        "--rna".into(),
        bam2.to_string_lossy().into_owned(),
        "-f".into(),
        fa_path.to_string_lossy().into_owned(),
        "-t".into(),
        "4".into(),
        "--write-candidates".into(),
        cands_path.to_string_lossy().into_owned(),
        "-o".into(),
        out_t4.to_string_lossy().into_owned(),
    ]);
    assert!(
        res_t4.status.success(),
        "N=2 -t 4 failed: {}",
        String::from_utf8_lossy(&res_t4.stderr)
    );

    let gtf_t1 = fs::read_to_string(d.join("n2_t1/cohort.gtf")).unwrap();
    let gtf_t4 = fs::read_to_string(d.join("n2_t4/cohort.gtf")).unwrap();
    let quant_t1 = fs::read_to_string(d.join("n2_t1/cohort.quant.tsv")).unwrap();
    let quant_t4 = fs::read_to_string(d.join("n2_t4/cohort.quant.tsv")).unwrap();
    assert!(!d.join("n2_t4/cohort.nascent.gtf").exists());

    // Byte-identical across -t 1 and -t 4 AND unaffected by --write-candidates!
    assert_eq!(
        gtf_t1, gtf_t4,
        "GTF must be byte-identical across -t 1 and -t 4"
    );
    assert_eq!(
        quant_t1, quant_t4,
        "quant.tsv must be byte-identical across -t 1 and -t 4"
    );

    validate_gtf_basic_schema(&gtf_t4, false);
    let cands_text = fs::read_to_string(&cands_path).unwrap();
    validate_gtf_basic_schema(&cands_text, false);

    let n_passed = count_gtf_transcripts(&gtf_t4);
    let n_cands = count_gtf_transcripts(&cands_text);
    assert!(
        n_cands >= 5,
        "expected >= 5 pre-cutoff candidates, got {n_cands}"
    );
    assert!(n_cands >= n_passed);

    // Verify quant.tsv schema and TPM sum == 1e6 if passed transcripts > 0
    let q_lines: Vec<&str> = quant_t4.lines().collect();
    assert_eq!(
        q_lines[0],
        "transcript_id\tgene_id\tchrom\tstrand\tnum_exons\tlength\tcov_mean\ttpm_mean\tconf\tsamples_active\tsample1_tpm\tsample1_prob\tsample2_tpm\tsample2_prob"
    );
    assert_eq!(q_lines.len(), 1 + n_passed);
    if n_passed > 0 {
        let mut tpm0 = 0.0_f64;
        let mut tpm1 = 0.0_f64;
        for row in &q_lines[1..] {
            let cols: Vec<&str> = row.split('\t').collect();
            assert_eq!(cols.len(), 14);
            tpm0 += cols[10].parse::<f64>().unwrap();
            tpm1 += cols[12].parse::<f64>().unwrap();
        }
        assert!((tpm0 - 1_000_000.0).abs() < 10.0, "sample1 TPM sum={tpm0}");
        assert!((tpm1 - 1_000_000.0).abs() < 10.0, "sample2 TPM sum={tpm1}");
    }
}

#[test]
fn e2e_joint_rna_plus_nascent_and_nascent_only_modes() {
    let dir = TempDir::new().unwrap();
    let d = dir.path();

    let chrom_len = 280_000usize;
    let mut genes_a = Vec::new();
    let mut genes_b = Vec::new();
    let mut nasc_plus_ivs: Vec<(&str, u32, u32, f32)> = Vec::new();
    let mut nasc_minus_ivs: Vec<(&str, u32, u32, f32)> = Vec::new();

    for i in 0..16u32 {
        let base = 10_000 + i * 16_000;
        let d_a = if i < 8 { 35 } else { 3 };
        let d_b = if i >= 8 { 35 } else { 3 };
        genes_a.push((base, base + 300, base + 1_300, base + 1_700, d_a));
        genes_b.push((base, base + 300, base + 1_300, base + 1_700, d_b));
        if i < 8 {
            // Active pause peak + elongation body on + strand in sample A
            nasc_plus_ivs.push(("chr1", base, base + 80, 12.0));
            nasc_plus_ivs.push(("chr1", base + 80, base + 2_200, 3.0));
            // Divergent upstream PROMPT on - strand within 1 kb of TSS
            nasc_minus_ivs.push(("chr1", base - 600, base - 100, -5.0));
        }
    }

    let rna_a = d.join("cellA.bam");
    let rna_b = d.join("cellB.bam");
    build_synthetic_multi_gene_bam(&rna_a, chrom_len, &genes_a, None);
    build_synthetic_multi_gene_bam(&rna_b, chrom_len, &genes_b, None);

    let nasc_bw_p = d.join("cellA_plus.bw");
    let nasc_bw_m = d.join("cellA_minus.bw");
    write_minimal_bigwig(&nasc_bw_p, &[("chr1", chrom_len as u32)], &nasc_plus_ivs);
    write_minimal_bigwig(&nasc_bw_m, &[("chr1", chrom_len as u32)], &nasc_minus_ivs);

    // 1. Joint N=2, M=1
    let out_joint = d.join("joint/res");
    let cands_joint = d.join("joint/cands.gtf");
    let res_joint = run_confluence(&[
        "--rna".into(),
        format!("{},{}", rna_a.display(), rna_b.display()),
        "--nascent".into(),
        format!("{},{}", nasc_bw_p.display(), nasc_bw_m.display()),
        "--write-candidates".into(),
        cands_joint.to_string_lossy().into_owned(),
        "-o".into(),
        out_joint.to_string_lossy().into_owned(),
    ]);
    assert!(
        res_joint.status.success(),
        "Joint mode failed: {}",
        String::from_utf8_lossy(&res_joint.stderr)
    );
    let joint_gtf = fs::read_to_string(d.join("joint/res.gtf")).unwrap();
    let joint_cands = fs::read_to_string(&cands_joint).unwrap();
    let joint_nasc = fs::read_to_string(d.join("joint/res.nascent.gtf")).unwrap();
    assert!(d.join("joint/res.quant.tsv").exists());
    assert!(d.join("joint/res.nascent.gtf").exists());
    validate_gtf_basic_schema(&joint_gtf, true);
    validate_gtf_basic_schema(&joint_cands, true);
    assert!(count_gtf_transcripts(&joint_cands) >= 4);
    assert!(
        joint_cands.contains("nascent_matched \"true\";")
            || joint_gtf.contains("nascent_matched \"true\";"),
        "expected matched nascent attribute in joint mode"
    );
    // Validate nascent GTF schema if any TUs were decoded
    for line in joint_nasc.lines().filter(|l| !l.trim().is_empty()) {
        let cols: Vec<&str> = line.split('\t').collect();
        assert_eq!(cols.len(), 9);
        assert_eq!(cols[1], "confluence");
        if cols[2] == "transcript" {
            assert!(cols[8].contains("CONF.NG"));
            assert!(cols[8].contains("tu_class \""));
        }
    }

    // 2. Nascent-only N=0, M=1 (bedGraph.gz, no -f)
    let bg_p = d.join("nasc_only_plus.bedGraph.gz");
    let bg_m = d.join("nasc_only_minus.bedGraph.gz");
    write_bedgraph(
        &bg_p,
        &[
            ("chr1", 5_000, 5_080, 15.0),
            ("chr1", 5_080, 6_200, 4.0),
            ("chr1", 20_000, 20_100, 14.0),
            ("chr1", 20_100, 21_500, 3.5),
        ],
        true,
    );
    write_bedgraph(
        &bg_m,
        &[("chr1", 3_800, 4_720, -4.0), ("chr1", 4_720, 4_800, -15.0)],
        true,
    );

    let out_n0 = d.join("n0/only");
    let res_n0 = run_confluence(&[
        "--nascent".into(),
        format!("{},{}", bg_p.display(), bg_m.display()),
        "-o".into(),
        out_n0.to_string_lossy().into_owned(),
    ]);
    assert!(
        res_n0.status.success(),
        "N=0 nascent-only failed: {}",
        String::from_utf8_lossy(&res_n0.stderr)
    );
    assert!(d.join("n0/only.gtf").exists());
    assert!(d.join("n0/only.quant.tsv").exists());
    assert!(!d.join("n0/only.nascent.gtf").exists());

    let n0_quant = fs::read_to_string(d.join("n0/only.quant.tsv")).unwrap();
    let n0_q_lines: Vec<&str> = n0_quant.lines().collect();
    assert_eq!(
        n0_q_lines[0],
        "transcript_id\tgene_id\tchrom\tstrand\ttu_class\tlength\tnascent_rate_mean\tconf\tsamples_active\tnasc_only_rate\tnasc_only_prob"
    );
    let n0_gtf = fs::read_to_string(d.join("n0/only.gtf")).unwrap();
    for line in n0_gtf.lines().filter(|l| !l.trim().is_empty()) {
        let cols: Vec<&str> = line.split('\t').collect();
        assert_eq!(cols.len(), 9);
        if cols[2] == "transcript" {
            assert!(cols[8].contains("CONF.NG"));
            assert!(cols[8].contains("tu_class \""));
        }
    }
}

#[test]
fn e2e_guide_gtf_precedence_and_cross_2mb_tile_gene() {
    let dir = TempDir::new().unwrap();
    let d = dir.path();

    // Chrom length 2_500_000:
    // - Expressed guide transcript at [10_000, 12_000) -> exons (10_000, 10_300), (11_500, 12_000)
    // - Unexpressed guide transcript at [50_000, 52_000) -> 0 reads in BAM!
    // - Cross-2Mb-tile boundary gene at [1_999_500, 2_000_500) -> exons (1_999_500, 1_999_700), (2_000_300, 2_000_500)
    let chrom_len = 2_500_000usize;
    let genes = vec![
        (10_000, 10_300, 11_500, 12_000, 30),
        (1_999_500, 1_999_700, 2_000_300, 2_000_500, 30),
    ];

    let bam = d.join("guide_test.bam");
    build_synthetic_multi_gene_bam(&bam, chrom_len, &genes, None);

    let guide_gtf = d.join("ref.gtf");
    fs::write(
        &guide_gtf,
        concat!(
            "chr1\tREF\texon\t10001\t10300\t.\t+\t.\tgene_id \"G_EXP\"; transcript_id \"REF_EXP\"; gene_name \"EXP_GENE\";\n",
            "chr1\tREF\texon\t11501\t12000\t.\t+\t.\tgene_id \"G_EXP\"; transcript_id \"REF_EXP\"; gene_name \"EXP_GENE\";\n",
            "chr1\tREF\texon\t50001\t50300\t.\t+\t.\tgene_id \"G_UNEXP\"; transcript_id \"REF_UNEXP\"; gene_name \"UNEXP_GENE\";\n",
            "chr1\tREF\texon\t51501\t52000\t.\t+\t.\tgene_id \"G_UNEXP\"; transcript_id \"REF_UNEXP\"; gene_name \"UNEXP_GENE\";\n",
        ),
    )
    .unwrap();

    let out_prefix = d.join("guided/out");
    let cands_path = d.join("guided/cands.gtf");
    let res = run_confluence(&[
        "--rna".into(),
        bam.to_string_lossy().into_owned(),
        "-G".into(),
        guide_gtf.to_string_lossy().into_owned(),
        "--write-candidates".into(),
        cands_path.to_string_lossy().into_owned(),
        "-o".into(),
        out_prefix.to_string_lossy().into_owned(),
    ]);
    assert!(
        res.status.success(),
        "Guided + cross-tile failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );

    let cands_text = fs::read_to_string(&cands_path).unwrap();
    let out_text = fs::read_to_string(d.join("guided/out.gtf")).unwrap();
    validate_gtf_basic_schema(&cands_text, false);
    validate_gtf_basic_schema(&out_text, false);

    // Unexpressed guide MUST NOT appear in either <out>.gtf or --write-candidates
    assert!(
        !cands_text.contains("REF_UNEXP"),
        "unexpressed guide leaked into candidates"
    );
    assert!(
        !out_text.contains("REF_UNEXP"),
        "unexpressed guide leaked into out.gtf"
    );

    // Expressed guide MUST appear with exact ref.gtf coordinates and reference_id/ref_gene_name
    assert!(
        cands_text.contains("reference_id \"REF_EXP\";"),
        "expected expressed guide reference_id in candidates:\n{cands_text}"
    );
    assert!(cands_text.contains("ref_gene_name \"EXP_GENE\";"));

    let mut found_exp_10001_12000 = false;
    let mut found_cross_2mb_intact = false;
    let mut cross_exons: HashSet<(u32, u32)> = HashSet::new();

    for line in cands_text.lines() {
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() != 9 {
            continue;
        }
        let s1: u32 = cols[3].parse().unwrap();
        let e1: u32 = cols[4].parse().unwrap();
        if cols[2] == "transcript" && cols[8].contains("reference_id \"REF_EXP\";") {
            assert_eq!(s1, 10_001);
            assert_eq!(e1, 12_000);
            found_exp_10001_12000 = true;
        }
        if cols[2] == "transcript" && s1 <= 1_999_550 && e1 >= 2_000_450 {
            found_cross_2mb_intact = true;
        }
        if cols[2] == "exon" && s1 >= 1_999_400 && e1 <= 2_000_600 {
            cross_exons.insert((s1, e1));
        }
    }

    assert!(
        found_exp_10001_12000,
        "expressed guide coordinates not preserved"
    );
    assert!(
        found_cross_2mb_intact,
        "cross-2Mb-boundary gene clipped or missing in:\n{cands_text}"
    );
    assert!(
        cross_exons
            .iter()
            .any(|&(s, e)| s <= 1_999_550 && e == 1_999_700),
        "missing left exon across 2Mb boundary: {cross_exons:?}"
    );
    assert!(
        cross_exons
            .iter()
            .any(|&(s, e)| s == 2_000_301 && e >= 2_000_450),
        "missing right exon across 2Mb boundary: {cross_exons:?}"
    );
}

#[test]
fn e2e_cli_error_handling_cases() {
    let dir = TempDir::new().unwrap();
    let d = dir.path();

    // 1. Missing both --rna and --nascent
    let out1 = run_confluence(&[
        "-o".into(),
        d.join("err1/out").to_string_lossy().into_owned(),
    ]);
    assert!(!out1.status.success());

    // 2. Missing .fai with -f
    let bam = d.join("ok.bam");
    write_bam(
        &bam,
        &[("chr1", 5000)],
        Some("coordinate"),
        &[SamRecSpec {
            name: "r1".into(),
            ref_id: Some(0),
            pos_1based: Some(100),
            cigar: vec![Op::new(Kind::Match, 50)],
            ..Default::default()
        }],
    );
    let fa_nofai = d.join("nofai.fa");
    fs::write(&fa_nofai, b">chr1\nACGTACGT\n").unwrap();
    let out2 = run_confluence(&[
        "--rna".into(),
        bam.to_string_lossy().into_owned(),
        "-f".into(),
        fa_nofai.to_string_lossy().into_owned(),
        "-o".into(),
        d.join("err2/out").to_string_lossy().into_owned(),
    ]);
    assert!(!out2.status.success());
    let err2 = String::from_utf8_lossy(&out2.stderr);
    assert!(err2.contains(".fai"), "unexpected stderr: {err2}");

    // 3. Unsorted BAM fail-fast
    let unsorted_bam = d.join("unsorted.bam");
    write_bam(&unsorted_bam, &[("chr1", 5000)], Some("queryname"), &[]);
    let out3 = run_confluence(&[
        "--rna".into(),
        unsorted_bam.to_string_lossy().into_owned(),
        "-o".into(),
        d.join("err3/out").to_string_lossy().into_owned(),
    ]);
    assert!(!out3.status.success());
    let err3 = String::from_utf8_lossy(&out3.stderr);
    assert!(
        err3.contains("queryname") || err3.contains("coordinate-sorted"),
        "unexpected stderr: {err3}"
    );
}

#[test]
fn cli_dump_calib_writes_valid_cohort_calibration_json() {
    let dir = TempDir::new().unwrap();
    let d = dir.path();

    let chrom_len = 30_000usize;
    let genes = vec![
        (1_000, 1_300, 2_000, 2_400, 20),
        (8_000, 8_300, 9_200, 9_600, 15),
    ];
    let bam = d.join("sample1.bam");
    build_synthetic_multi_gene_bam(&bam, chrom_len, &genes, None);

    let calib_json_path = d.join("calib_out/nested/cohort_calib.json");
    let res = run_confluence(&[
        "--rna".into(),
        bam.to_string_lossy().into_owned(),
        "--dump-calib".into(),
        calib_json_path.to_string_lossy().into_owned(),
    ]);
    assert!(
        res.status.success(),
        "--dump-calib failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    assert!(calib_json_path.exists(), "expected JSON file to be written");
    assert!(!d.join("calib_out/nested/cohort_calib.gtf").exists());

    let raw = fs::read_to_string(&calib_json_path).unwrap();
    for key in [
        "\"rna\"",
        "\"nascent\"",
        "\"affinity\"",
        "\"sample_name\"",
        "\"strand_mode\"",
        "\"mu_bg\"",
        "\"pre_mrna_ratio\"",
        "\"norm_factor\"",
        "\"fpr_by_overhang\"",
    ] {
        assert!(raw.contains(key), "missing {key} in dumped JSON:\n{raw}");
    }
    // Verify strict JSON validity using python3 json.loads if available
    if let Ok(py_out) = Command::new("python3")
        .arg("-c")
        .arg("import json, sys; d = json.load(open(sys.argv[1])); assert len(d['rna']) == 1 and d['rna'][0]['norm_factor'] >= 1.0")
        .arg(&calib_json_path)
        .output()
    {
        assert!(
            py_out.status.success(),
            "python3 json validation failed: {}",
            String::from_utf8_lossy(&py_out.stderr)
        );
    }
}
