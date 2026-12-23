mod common;

use common::{write_bam, write_bedgraph, write_fasta_with_fai, SamRecSpec};
use noodles::sam::alignment::record::cigar::{op::Kind, Op};
use noodles::sam::alignment::record::Flags;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::process::{Command, Output};
use tempfile::TempDir;

const CHROM_NAME: &str = "chr1";
const CHROM_LEN: usize = 460_000;

fn confluence_bin() -> &'static str {
    env!("CARGO_BIN_EXE_confluence")
}

fn run_confluence(args: &[String]) -> Output {
    Command::new(confluence_bin())
        .args(args)
        .output()
        .expect("execute confluence binary")
}

/// Deterministic xorshift64* PRNG so synthetic fixtures are 100% reproducible across platforms.
struct DetRng(u64);

impl DetRng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1_u64 << 53) as f64)
    }

    fn range_usize(&mut self, lo: usize, hi_excl: usize) -> usize {
        if hi_excl <= lo {
            return lo;
        }
        lo + (self.next_u64() as usize) % (hi_excl - lo)
    }

    fn gauss(&mut self, mean: f64, sd: f64) -> f64 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
        mean + sd * z
    }
}

#[derive(Clone)]
struct SimTx {
    exons: Vec<(u32, u32)>, // 0-based half-open, sorted ascending
    strand: char,           // '+' or '-'
    ttz_len: u32,
}

impl SimTx {
    fn start(&self) -> u32 {
        self.exons[0].0
    }
    fn end(&self) -> u32 {
        self.exons.last().unwrap().1
    }
    fn tss(&self) -> u32 {
        if self.strand == '+' {
            self.start()
        } else {
            self.end()
        }
    }
    fn tes(&self) -> u32 {
        if self.strand == '+' {
            self.end()
        } else {
            self.start()
        }
    }
    fn introns(&self) -> Vec<(u32, u32)> {
        self.exons.windows(2).map(|w| (w[0].1, w[1].0)).collect()
    }
    fn spliced_len(&self) -> u32 {
        self.exons.iter().map(|&(s, e)| e - s).sum()
    }
}

fn make_multi_exon_tx(start: u32, strand: char, exon_lens: &[u32], intron_lens: &[u32]) -> SimTx {
    let mut exons = Vec::with_capacity(exon_lens.len());
    let mut cur = start;
    for (i, &elen) in exon_lens.iter().enumerate() {
        exons.push((cur, cur + elen));
        cur += elen;
        if i < intron_lens.len() {
            cur += intron_lens[i];
        }
    }
    SimTx {
        exons,
        strand,
        ttz_len: 1_200,
    }
}

fn write_motif(buf: &mut [u8], pos: usize, motif: &[u8]) {
    if pos + motif.len() <= buf.len() {
        buf[pos..pos + motif.len()].copy_from_slice(motif);
    }
}

fn build_genome(txs: &[&SimTx], atract_decoys: &[(u32, char)], rng: &mut DetRng) -> Vec<u8> {
    const BASES: [u8; 4] = *b"ACGT";
    let mut seq = vec![b'C'; CHROM_LEN];
    for b in &mut seq {
        *b = BASES[(rng.next_u64() & 3) as usize];
    }

    for tx in txs {
        for (isrc, iend) in tx.introns() {
            if iend >= isrc + 10 {
                if tx.strand == '+' {
                    write_motif(&mut seq, isrc as usize, b"GT");
                    write_motif(&mut seq, (iend - 2) as usize, b"AG");
                } else {
                    write_motif(&mut seq, isrc as usize, b"CT");
                    write_motif(&mut seq, (iend - 2) as usize, b"AC");
                }
            }
        }
        // Plant canonical AATAAA polyA hexamer 24 bp upstream of TES
        if tx.strand == '+' && tx.tes() >= 24 {
            write_motif(&mut seq, (tx.tes() - 24) as usize, b"AATAAA");
        } else if tx.strand == '-' {
            write_motif(&mut seq, (tx.tes() + 18) as usize, b"TTTATT");
        }
    }

    // Plant internal-priming A-tract decoys (GC-rich upstream -> zero PAS hexamer, strong A_14 downstream)
    for &(dpos, strand) in atract_decoys {
        if strand == '+' && dpos >= 40 {
            write_motif(
                &mut seq,
                (dpos - 36) as usize,
                b"CGCGCGCGCGCGCGCGCGCGCGCGCGCGCG",
            );
            write_motif(&mut seq, (dpos + 1) as usize, b"AAAAAAAAAAAAAA");
        } else if strand == '-' && dpos >= 20 {
            write_motif(
                &mut seq,
                (dpos + 6) as usize,
                b"CGCGCGCGCGCGCGCGCGCGCGCGCGCGCG",
            );
            write_motif(&mut seq, (dpos - 15) as usize, b"TTTTTTTTTTTTTT");
        }
    }

    seq
}

fn map_tx_interval(exons: &[(u32, u32)], tx_s: u32, tx_e: u32) -> Option<Vec<(u32, u32)>> {
    if tx_e <= tx_s {
        return None;
    }
    let mut blocks = Vec::new();
    let mut cur = 0_u32;
    for &(es, ee) in exons {
        let elen = ee - es;
        let bs = cur;
        let be = cur + elen;
        let ov_s = tx_s.max(bs);
        let ov_e = tx_e.min(be);
        if ov_e > ov_s {
            blocks.push((es + (ov_s - bs), es + (ov_e - bs)));
        }
        cur = be;
    }
    if blocks.is_empty() {
        None
    } else {
        Some(blocks)
    }
}

fn blocks_to_cigar_and_seq(genome: &[u8], blocks: &[(u32, u32)]) -> (Vec<Op>, Vec<u8>) {
    let mut cigar = Vec::with_capacity(blocks.len() * 2);
    let mut seq = Vec::new();
    for (i, &(gs, ge)) in blocks.iter().enumerate() {
        if i > 0 {
            let ilen = gs - blocks[i - 1].1;
            if ilen > 0 {
                cigar.push(Op::new(Kind::Skip, ilen as usize));
            }
        }
        let blen = (ge - gs) as usize;
        cigar.push(Op::new(Kind::Match, blen));
        seq.extend_from_slice(&genome[gs as usize..ge as usize]);
    }
    (cigar, seq)
}

fn emit_paired_rna_fragment(
    recs: &mut Vec<SamRecSpec>,
    genome: &[u8],
    tx: &SimTx,
    fs: u32,
    fe: u32,
    read_len: u32,
    qname: &str,
) {
    if fe <= fs + read_len {
        return;
    }
    let Some(l_blocks) = map_tx_interval(&tx.exons, fs, fs + read_len) else {
        return;
    };
    let Some(r_blocks) = map_tx_interval(&tx.exons, fe - read_len, fe) else {
        return;
    };
    let (l_cigar, l_seq) = blocks_to_cigar_and_seq(genome, &l_blocks);
    let (r_cigar, r_seq) = blocks_to_cigar_and_seq(genome, &r_blocks);
    if l_seq.len() != read_len as usize || r_seq.len() != read_len as usize {
        return;
    }

    let l_pos = l_blocks[0].0;
    let r_pos = r_blocks[0].0;
    let span = r_blocks.last().unwrap().1.saturating_sub(l_pos) as i32;
    if span <= 0 {
        return;
    }

    // Rf-stranded (TruSeq dUTP):
    //   + strand: R2 leftmost fwd (163), R1 rightmost rev (83)
    //   - strand: R1 leftmost fwd (99),  R2 rightmost rev (147)
    let (l_flags, r_flags) = if tx.strand == '+' {
        (
            Flags::SEGMENTED | Flags::PROPERLY_SEGMENTED | Flags::LAST_SEGMENT,
            Flags::SEGMENTED
                | Flags::PROPERLY_SEGMENTED
                | Flags::FIRST_SEGMENT
                | Flags::REVERSE_COMPLEMENTED,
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

    let l_spliced = l_blocks.len() > 1;
    let r_spliced = r_blocks.len() > 1;

    recs.push(SamRecSpec {
        name: qname.to_string(),
        flags: l_flags,
        ref_id: Some(0),
        pos_1based: Some(l_pos as usize + 1),
        mapq: Some(60),
        cigar: l_cigar,
        mate_ref_id: Some(0),
        mate_pos_1based: Some(r_pos as usize + 1),
        tlen: span,
        seq: Some(l_seq),
        nh: Some(1),
        xs: if l_spliced { Some(tx.strand) } else { None },
        nm: Some(0),
        ..Default::default()
    });
    recs.push(SamRecSpec {
        name: qname.to_string(),
        flags: r_flags,
        ref_id: Some(0),
        pos_1based: Some(r_pos as usize + 1),
        mapq: Some(60),
        cigar: r_cigar,
        mate_ref_id: Some(0),
        mate_pos_1based: Some(l_pos as usize + 1),
        tlen: -span,
        seq: Some(r_seq),
        nh: Some(1),
        xs: if r_spliced { Some(tx.strand) } else { None },
        nm: Some(0),
        ..Default::default()
    });
}

fn simulate_rna_bam(path: &Path, genome: &[u8], tx_densities: &[(&SimTx, f64)], rng: &mut DetRng) {
    let read_len = 75_u32;
    let mut recs: Vec<SamRecSpec> = Vec::new();
    let mut q_idx = 0_usize;

    for &(tx, density) in tx_densities {
        if density <= 0.0 {
            continue;
        }
        let slen = tx.spliced_len();
        let n_pairs = ((density * (slen as f64) / 1000.0).round() as usize).max(1);
        for _ in 0..n_pairs {
            let flen = rng
                .gauss(240.0, 35.0)
                .round()
                .clamp((read_len + 10) as f64, slen as f64) as u32;
            if slen <= flen {
                continue;
            }
            let fs = rng.range_usize(0, (slen - flen + 1) as usize) as u32;
            q_idx += 1;
            emit_paired_rna_fragment(
                &mut recs,
                genome,
                tx,
                fs,
                fs + flen,
                read_len,
                &format!("r{q_idx}"),
            );
        }

        // Low pre-mRNA background (2%) across gene body so calibration matches realistic polyA+ RNA
        let body_len = tx.end() - tx.start();
        let n_pre = (density * 0.02 * (body_len as f64) / 1000.0).round() as usize;
        for _ in 0..n_pre {
            let flen = 220_u32;
            if body_len <= flen {
                continue;
            }
            let gs = tx.start() + rng.range_usize(0, (body_len - flen) as usize) as u32;
            q_idx += 1;
            let (l_flags, r_flags) = if tx.strand == '+' {
                (
                    Flags::SEGMENTED | Flags::PROPERLY_SEGMENTED | Flags::LAST_SEGMENT,
                    Flags::SEGMENTED
                        | Flags::PROPERLY_SEGMENTED
                        | Flags::FIRST_SEGMENT
                        | Flags::REVERSE_COMPLEMENTED,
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
            let l_pos = gs;
            let r_pos = gs + flen - read_len;
            recs.push(SamRecSpec {
                name: format!("p{q_idx}"),
                flags: l_flags,
                ref_id: Some(0),
                pos_1based: Some(l_pos as usize + 1),
                mapq: Some(60),
                cigar: vec![Op::new(Kind::Match, read_len as usize)],
                mate_ref_id: Some(0),
                mate_pos_1based: Some(r_pos as usize + 1),
                tlen: flen as i32,
                seq: Some(genome[l_pos as usize..(l_pos + read_len) as usize].to_vec()),
                nh: Some(1),
                nm: Some(0),
                ..Default::default()
            });
            recs.push(SamRecSpec {
                name: format!("p{q_idx}"),
                flags: r_flags,
                ref_id: Some(0),
                pos_1based: Some(r_pos as usize + 1),
                mapq: Some(60),
                cigar: vec![Op::new(Kind::Match, read_len as usize)],
                mate_ref_id: Some(0),
                mate_pos_1based: Some(l_pos as usize + 1),
                tlen: -(flen as i32),
                seq: Some(genome[r_pos as usize..(r_pos + read_len) as usize].to_vec()),
                nh: Some(1),
                nm: Some(0),
                ..Default::default()
            });
        }
    }

    // Sparse background pairs for clean NB background calibration
    for _ in 0..40 {
        let flen = 220_u32;
        let gs = rng.range_usize(100, CHROM_LEN - 400) as u32;
        let plus = (rng.next_u64() & 1) == 0;
        q_idx += 1;
        let (l_flags, r_flags) = if plus {
            (
                Flags::SEGMENTED | Flags::PROPERLY_SEGMENTED | Flags::LAST_SEGMENT,
                Flags::SEGMENTED
                    | Flags::PROPERLY_SEGMENTED
                    | Flags::FIRST_SEGMENT
                    | Flags::REVERSE_COMPLEMENTED,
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
        let l_pos = gs;
        let r_pos = gs + flen - read_len;
        recs.push(SamRecSpec {
            name: format!("bg{q_idx}"),
            flags: l_flags,
            ref_id: Some(0),
            pos_1based: Some(l_pos as usize + 1),
            mapq: Some(60),
            cigar: vec![Op::new(Kind::Match, read_len as usize)],
            mate_ref_id: Some(0),
            mate_pos_1based: Some(r_pos as usize + 1),
            tlen: flen as i32,
            seq: Some(genome[l_pos as usize..(l_pos + read_len) as usize].to_vec()),
            nh: Some(1),
            nm: Some(0),
            ..Default::default()
        });
        recs.push(SamRecSpec {
            name: format!("bg{q_idx}"),
            flags: r_flags,
            ref_id: Some(0),
            pos_1based: Some(r_pos as usize + 1),
            mapq: Some(60),
            cigar: vec![Op::new(Kind::Match, read_len as usize)],
            mate_ref_id: Some(0),
            mate_pos_1based: Some(l_pos as usize + 1),
            tlen: -(flen as i32),
            seq: Some(genome[r_pos as usize..(r_pos + read_len) as usize].to_vec()),
            nh: Some(1),
            nm: Some(0),
            ..Default::default()
        });
    }

    recs.sort_by(|a, b| {
        a.pos_1based
            .cmp(&b.pos_1based)
            .then_with(|| a.name.cmp(&b.name))
    });
    write_bam(path, &[(CHROM_NAME, CHROM_LEN)], Some("coordinate"), &recs);
}

#[allow(clippy::too_many_arguments)]
fn push_long_reads(
    recs: &mut Vec<SamRecSpec>,
    genome: &[u8],
    prefix: &str,
    blocks: &[(u32, u32)],
    strand: char,
    count: usize,
    trailing_polya_len: usize,
) {
    let (mut cigar, mut seq) = blocks_to_cigar_and_seq(genome, blocks);
    if trailing_polya_len > 0 {
        if strand == '+' {
            cigar.push(Op::new(Kind::SoftClip, trailing_polya_len));
            seq.extend(std::iter::repeat_n(b'A', trailing_polya_len));
        } else {
            cigar.insert(0, Op::new(Kind::SoftClip, trailing_polya_len));
            let mut pref = vec![b'T'; trailing_polya_len];
            pref.extend_from_slice(&seq);
            seq = pref;
        }
    }
    let flags = if strand == '+' {
        Flags::empty()
    } else {
        Flags::REVERSE_COMPLEMENTED
    };
    let pos_1based = blocks[0].0 as usize + 1;
    for i in 0..count {
        recs.push(SamRecSpec {
            name: format!("{prefix}_{i}"),
            flags,
            ref_id: Some(0),
            pos_1based: Some(pos_1based),
            mapq: Some(60),
            cigar: cigar.clone(),
            seq: Some(seq.clone()),
            nh: Some(1),
            // minimap2 -ax splice -uf semantics: ts='+' means same strand as alignment
            ts: Some('+'),
            nm: Some(0),
            ..Default::default()
        });
    }
}

struct SimTu {
    start: u32,
    end: u32,
    strand: char,
    rate: f64,
    pause_strength: f64,
}

fn simulate_proseq_bedgraphs(
    plus_path: &Path,
    minus_path: &Path,
    gene_activities: &[(&SimTx, f64)],
    tus: &[SimTu],
    rng: &mut DetRng,
) {
    let mut plus_counts: HashMap<u32, f32> = HashMap::new();
    let mut minus_counts: HashMap<u32, f32> = HashMap::new();

    let mut add_1bp = |strand: char, pos: u32, val: f32| {
        if (pos as usize) >= CHROM_LEN || val <= 0.0 {
            return;
        }
        let map = if strand == '+' {
            &mut plus_counts
        } else {
            &mut minus_counts
        };
        *map.entry(pos).or_insert(0.0) += val;
    };

    // Deduplicate overlapping locus gene bodies by (strand, tss, tes)
    let mut seen: HashMap<(char, u32, u32), (f64, u32)> = HashMap::new();
    for &(tx, act) in gene_activities {
        if act <= 0.0 {
            continue;
        }
        let key = (tx.strand, tx.tss(), tx.tes());
        seen.entry(key)
            .and_modify(|e| {
                if act > e.0 {
                    e.0 = act;
                }
            })
            .or_insert((act, tx.ttz_len));
    }

    type GeneActEntry = ((char, u32, u32), (f64, u32));
    let mut seen_sorted: Vec<GeneActEntry> = seen.into_iter().collect();
    seen_sorted.sort_by_key(|&(k, _)| k);

    for ((strand, tss, tes), (act, ttz_len)) in seen_sorted {
        let scale = (act / 80.0).max(0.3);
        let span = tss.abs_diff(tes);

        // 1. Promoter-proximal pause spike [+25, +65] downstream of TSS
        let n_pause = (140.0 * scale).round() as usize;
        for _ in 0..n_pause {
            let off = rng.gauss(42.0, 8.0).round().clamp(15.0, 75.0) as u32;
            let pos = if strand == '+' {
                tss.saturating_add(off)
            } else {
                tss.saturating_sub(off)
            };
            add_1bp(strand, pos, 1.0);
        }

        // 2. Uniform gene-body elongation [TSS+75, TES]
        if span > 95 {
            let body_len = span - 75;
            let n_body = (0.28 * scale * (body_len as f64)).round() as usize;
            for _ in 0..n_body {
                let off = 75 + rng.range_usize(0, body_len as usize) as u32;
                let pos = if strand == '+' {
                    tss.saturating_add(off)
                } else {
                    tss.saturating_sub(off)
                };
                add_1bp(strand, pos, 1.0);
            }
        }

        // 3. Post-PAS readthrough TTZ [TES, TES + ttz_len] tapering smoothly to 0
        if ttz_len > 50 {
            let n_ttz = (0.35 * scale * (ttz_len as f64)).round() as usize;
            for _ in 0..n_ttz {
                let u = rng.next_f64().powf(1.4);
                let off = (u * (ttz_len as f64)) as u32;
                let pos = if strand == '+' {
                    tes.saturating_add(off)
                } else {
                    tes.saturating_sub(off)
                };
                add_1bp(strand, pos, 1.0);
            }
        }
    }

    // Nascent regulatory TUs (divergent PROMPTs, bidirectional eRNAs)
    for tu in tus {
        if tu.rate <= 0.0 || tu.end <= tu.start {
            continue;
        }
        let tu_len = tu.end - tu.start;
        let n_pause = (75.0 * tu.rate * (tu.pause_strength / 10.0)).round() as usize;
        for _ in 0..n_pause {
            let off = rng.gauss(40.0, 9.0).round().clamp(12.0, 75.0) as u32;
            let pos = if tu.strand == '+' {
                tu.start.saturating_add(off)
            } else {
                tu.end.saturating_sub(off)
            };
            add_1bp(tu.strand, pos, 1.0);
        }
        let n_body = (0.35 * tu.rate * (tu_len as f64)).round() as usize;
        for _ in 0..n_body {
            let off = rng.range_usize(0, tu_len as usize) as u32;
            add_1bp(tu.strand, tu.start + off, 1.0);
        }
    }

    // Sparse background hits for noise_floor calibration
    for _ in 0..90 {
        add_1bp('+', rng.range_usize(100, CHROM_LEN - 100) as u32, 1.0);
        add_1bp('-', rng.range_usize(100, CHROM_LEN - 100) as u32, 1.0);
    }

    let to_sorted_lines = |m: HashMap<u32, f32>| -> Vec<(&'static str, u32, u32, f32)> {
        let mut items: Vec<(u32, f32)> = m.into_iter().collect();
        items.sort_unstable_by_key(|&(p, _)| p);
        items
            .into_iter()
            .map(|(p, v)| (CHROM_NAME, p, p + 1, v))
            .collect()
    };

    write_bedgraph(plus_path, &to_sorted_lines(plus_counts), false);
    write_bedgraph(minus_path, &to_sorted_lines(minus_counts), false);
}

#[derive(Debug, Clone)]
struct ParsedGtfTx {
    start: u32, // 0-based
    end: u32,   // 0-based half-open
    strand: String,
    attrs: HashMap<String, String>,
    exons: Vec<(u32, u32)>, // 0-based half-open
}

impl ParsedGtfTx {
    fn introns(&self) -> Vec<(u32, u32)> {
        self.exons.windows(2).map(|w| (w[0].1, w[1].0)).collect()
    }
    fn attr_f64(&self, k: &str) -> Option<f64> {
        self.attrs.get(k)?.parse::<f64>().ok()
    }
}

fn parse_gtf_attrs(s: &str) -> HashMap<String, String> {
    let mut out = HashMap::new();
    for part in s.split(';') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        if let Some(sp) = p.find(' ') {
            let k = p[..sp].trim();
            let v = p[sp + 1..].trim().trim_matches('"');
            out.insert(k.to_string(), v.to_string());
        }
    }
    out
}

fn parse_gtf(text: &str) -> Vec<ParsedGtfTx> {
    let mut order: Vec<String> = Vec::new();
    let mut map: HashMap<String, ParsedGtfTx> = HashMap::new();
    for line in text.lines() {
        let l = line.trim();
        if l.is_empty() || l.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = l.split('\t').collect();
        assert_eq!(cols.len(), 9, "invalid GTF line: {l}");
        let start = cols[3].parse::<u32>().unwrap() - 1;
        let end = cols[4].parse::<u32>().unwrap();
        let attrs = parse_gtf_attrs(cols[8]);
        let tid = attrs["transcript_id"].clone();
        if cols[2] == "transcript" {
            order.push(tid.clone());
            map.insert(
                tid,
                ParsedGtfTx {
                    start,
                    end,
                    strand: cols[6].to_string(),
                    attrs,
                    exons: Vec::new(),
                },
            );
        } else if cols[2] == "exon" {
            if let Some(tx) = map.get_mut(&tid) {
                tx.exons.push((start, end));
            }
        }
    }
    let mut out = Vec::with_capacity(order.len());
    for tid in order {
        let mut tx = map.remove(&tid).unwrap();
        tx.exons.sort_unstable();
        out.push(tx);
    }
    out
}

#[test]
fn track_c_v1_end_to_end_trimodal_kinetics_safeflow_ndr_and_determinism() {
    let dir = TempDir::new().unwrap();
    let d = dir.path();
    let mut rng = DetRng::new(2_026_122_301);

    // -----------------------------------------------------------------------
    // Construct unified synthetic tri-modal genome with all 5 Track C test cases:
    //   1a. 2-bubble phased gene (long reads + cross-sample covariation) -> identifiability=1.000
    //   1b. 2-bubble unphased rank-degenerate control gene -> identifiability < 1.0
    //   2.  Canonical 4-exon gene with ONT ±6 bp jittered long reads + 5'-truncated long reads
    //       + internal A_14-primed long reads -> snaps cleanly & rejects both artifacts
    //   3.  Two stability genes with matched nascent synthesis but 10x mature RNA ratio
    //       -> relative_half_life(stable) >= 4x relative_half_life(unstable), TPM sum == 1e6
    //   4.  Target gene + divergent PROMPT + distal asymmetric bidirectional NDR eRNA
    //       (positively co-varying across M=3) + closer anti-correlated eRNA -> E-P ranking
    //   + 6 monotonic calibration anchor genes so cross-modality affinity matches all samples
    // -----------------------------------------------------------------------

    // Case 1a: 2-bubble phased gene (chr1:10_000..15_650, +, 1,250 bp constitutive E3)
    let phase_a = SimTx {
        exons: vec![
            (10_000, 10_220),
            (10_900, 11_100), // E2A
            (12_600, 13_850), // E3 (1,250 bp > paired insert length)
            (14_600, 14_850), // E4A
        ],
        strand: '+',
        ttz_len: 1_200,
    };
    let phase_b = SimTx {
        exons: vec![
            (10_000, 10_220),
            (11_600, 11_800), // E2B
            (12_600, 13_850), // E3 (1,250 bp)
            (15_400, 15_650), // E4B
        ],
        strand: '+',
        ttz_len: 1_200,
    };

    // Case 1b: 2-bubble unphased rank-degenerate control gene (chr1:28_000..33_650, +)
    let unphased_a = SimTx {
        exons: vec![
            (28_000, 28_220),
            (28_900, 29_100),
            (30_600, 31_850),
            (32_600, 32_850),
        ],
        strand: '+',
        ttz_len: 1_200,
    };
    let unphased_b = SimTx {
        exons: vec![
            (28_000, 28_220),
            (29_600, 29_800),
            (30_600, 31_850),
            (33_400, 33_650),
        ],
        strand: '+',
        ttz_len: 1_200,
    };

    // Case 2: Long-read nascent-physics gene (chr1:50_000..54_480, +) with intron-1 A_14 decoy at 50_950
    let lr_phys = make_multi_exon_tx(50_000, '+', &[240, 400, 260, 280], &[1_400, 1_000, 900]);
    let atract_pos = 50_950_u32;

    // Case 3: Matched nascent synthesis, 10x different mature stability
    let gene_stable = make_multi_exon_tx(72_000, '+', &[240, 220, 240, 300], &[800, 1_000, 1_000]);
    let gene_unstable =
        make_multi_exon_tx(92_000, '+', &[240, 220, 240, 300], &[800, 1_000, 1_000]);

    // Case 4: Target mature gene (chr1:120_000..123_800, +) + divergent PROMPT + 2 distal eRNAs
    let gene_target = make_multi_exon_tx(120_000, '+', &[240, 220, 240, 300], &[800, 1_000, 1_000]);

    // 16 monotonic calibration anchors (chr1:165_000..445_000) so SampleAffinityMatrix
    // has k=22 active loci (low permutation null_p99) and cleanly matches all (s, m) pairs.
    let anchors: Vec<SimTx> = (0..16u32)
        .map(|i| {
            let st = if i % 2 == 0 { '+' } else { '-' };
            make_multi_exon_tx(
                165_000 + i * 17_000,
                st,
                &[240, 220, 240, 280],
                &[800, 900, 850],
            )
        })
        .collect();
    let anchor_levels: [f64; 16] = [
        24.0, 34.0, 48.0, 64.0, 84.0, 108.0, 136.0, 168.0, 204.0, 244.0, 288.0, 336.0, 388.0,
        444.0, 504.0, 568.0,
    ];

    let mut all_tx_refs: Vec<&SimTx> = vec![
        &phase_a,
        &phase_b,
        &unphased_a,
        &unphased_b,
        &lr_phys,
        &gene_stable,
        &gene_unstable,
        &gene_target,
    ];
    for a in &anchors {
        all_tx_refs.push(a);
    }

    let genome = build_genome(&all_tx_refs, &[(atract_pos, '+')], &mut rng);
    let fa_path = d.join("genome.fa");
    write_fasta_with_fai(
        &fa_path,
        &[(CHROM_NAME, std::str::from_utf8(&genome).unwrap())],
    );

    // Build N=4 RNA-seq BAMs:
    //   S0, S1: phase_a high (180), phase_b low (20)
    //   S2, S3: phase_a low (20),  phase_b high (180)
    //   unphased_a / unphased_b: constant 90 / 90 in all 4 samples (rank-degenerate!)
    //   gene_stable: 240 vs gene_unstable: 24 (10x mature abundance ratio!)
    //   gene_target: varies across samples [80, 140, 220, 320]
    let rna_paths: Vec<_> = (0..4).map(|s| d.join(format!("rna_s{s}.bam"))).collect();
    let target_rna_levels = [80.0_f64, 150.0, 240.0, 340.0];
    for s in 0..4usize {
        let is_a_dom = s < 2;
        let mut dens: Vec<(&SimTx, f64)> = vec![
            (&phase_a, if is_a_dom { 180.0 } else { 20.0 }),
            (&phase_b, if is_a_dom { 20.0 } else { 180.0 }),
            (&unphased_a, 95.0),
            (&unphased_b, 95.0),
            (&lr_phys, 160.0),
            (&gene_stable, 260.0),
            (&gene_unstable, 26.0),
            (&gene_target, target_rna_levels[s]),
        ];
        for (i, a) in anchors.iter().enumerate() {
            let jitter = 0.94 + 0.04 * (s as f64);
            dens.push((a, anchor_levels[i] * jitter));
        }
        simulate_rna_bam(&rna_paths[s], &genome, &dens, &mut rng);
    }

    // Build L=1 Long-Read BAM (PacBio/ONT hybrid):
    //   - Full-length phased reads for phase_a & phase_b
    //   - Jittered (+6 bp on intron 1) full-length reads for lr_phys -> tests ONT snapping!
    //   - 5'-truncated reads on lr_phys (starting inside E2 at 51_720, no nascent pause) -> rejected!
    //   - Internal-A-tract-primed reads on lr_phys (50_000..50_950 + A_10 soft-clip) -> rejected!
    let long_bam = d.join("pacbio_ont.bam");
    let mut lr_recs: Vec<SamRecSpec> = Vec::new();
    push_long_reads(
        &mut lr_recs,
        &genome,
        "lr_phaseA",
        &phase_a.exons,
        '+',
        18,
        0,
    );
    push_long_reads(
        &mut lr_recs,
        &genome,
        "lr_phaseB",
        &phase_b.exons,
        '+',
        18,
        0,
    );

    // ONT ±6 bp jittered intron 1 on lr_phys: true E1=(50_000,50_240), E2=(51_640,52_040)
    let lr_phys_jittered = vec![
        (50_000, 50_246),
        (51_646, 52_040),
        (53_040, 53_300),
        (54_200, 54_480),
    ];
    push_long_reads(
        &mut lr_recs,
        &genome,
        "lr_phys_jitter",
        &lr_phys_jittered,
        '+',
        14,
        0,
    );
    // 5'-truncated cDNA artifact starting inside E2 (no nascent TSS pause)
    let lr_phys_5p_trunc = vec![(51_720, 52_040), (53_040, 53_300), (54_200, 54_480)];
    push_long_reads(
        &mut lr_recs,
        &genome,
        "lr_phys_5ptrunc",
        &lr_phys_5p_trunc,
        '+',
        10,
        0,
    );
    // Internal-primed artifact terminating at A_14 decoy at 50_950 with trailing A_10 soft-clip
    let lr_phys_atract = vec![(50_000, atract_pos)];
    push_long_reads(
        &mut lr_recs,
        &genome,
        "lr_phys_atract",
        &lr_phys_atract,
        '+',
        12,
        10,
    );

    lr_recs.sort_by(|a, b| {
        a.pos_1based
            .cmp(&b.pos_1based)
            .then_with(|| a.name.cmp(&b.name))
    });
    write_bam(
        &long_bam,
        &[(CHROM_NAME, CHROM_LEN)],
        Some("coordinate"),
        &lr_recs,
    );

    // Build M=3 matched PRO-seq bedGraph pairs (pro0, pro1, pro2):
    //   - gene_stable & gene_unstable get IDENTICAL nascent synthesis activity (140.0)
    //   - gene_target scales [75.0, 170.0, 340.0] across pro0..pro2
    //   - Divergent PROMPT upstream of gene_target: chr1:119_300..119_880 (-)
    //   - Distal (+22 kb) asymmetric bidirectional NDR eRNA at chr1:141_000..143_000:
    //       strong '+' arm [142_100..143_000] + moderate '-' arm [141_000..141_900],
    //       positively co-varying with gene_target ([0.55, 1.15, 2.35])
    //   - Closer (+10 kb) anti-correlated eRNA at chr1:129_000..131_000:
    //       negatively co-varying with gene_target ([2.35, 1.15, 0.55])
    let target_nasc_levels = [75.0_f64, 170.0, 340.0];
    let pos_erna_scales = [0.60_f64, 1.25, 2.40];
    let anti_erna_scales = [2.40_f64, 1.25, 0.60];

    let mut nasc_specs: Vec<String> = Vec::new();
    for m in 0..3usize {
        let p_bg = d.join(format!("pro{m}.plus.bg"));
        let m_bg = d.join(format!("pro{m}.minus.bg"));

        let mut gene_acts: Vec<(&SimTx, f64)> = vec![
            (&phase_a, 180.0),
            (&phase_b, 180.0),
            (&unphased_a, 170.0),
            (&unphased_b, 170.0),
            (&lr_phys, 160.0),
            // Identical synthesis rate on stable & unstable genes!
            (&gene_stable, 140.0),
            (&gene_unstable, 140.0),
            (&gene_target, target_nasc_levels[m]),
        ];
        for (i, a) in anchors.iter().enumerate() {
            gene_acts.push((a, anchor_levels[i]));
        }

        let tus = vec![
            // Upstream divergent PROMPT for gene_target (TSS=120_000 +)
            SimTu {
                start: 119_300,
                end: 119_880,
                strand: '-',
                rate: 1.0 * pos_erna_scales[m].max(0.8),
                pause_strength: 12.0,
            },
            // Closer (+10 kb) anti-correlated bidirectional eRNA (scales DOWN while target goes UP)
            SimTu {
                start: 129_000,
                end: 129_900,
                strand: '-',
                rate: 1.0 * anti_erna_scales[m],
                pause_strength: 10.0,
            },
            SimTu {
                start: 130_100,
                end: 131_000,
                strand: '+',
                rate: 1.0 * anti_erna_scales[m],
                pause_strength: 10.0,
            },
            // Distal (+22 kb) ASYMMETRIC bidirectional NDR eRNA (scales UP with target!)
            // Moderate '-' arm + strong '+' arm separated by 200-bp central NDR [141_900, 142_100)
            SimTu {
                start: 141_000,
                end: 141_900,
                strand: '-',
                rate: 0.72 * pos_erna_scales[m],
                pause_strength: 9.0,
            },
            SimTu {
                start: 142_100,
                end: 143_000,
                strand: '+',
                rate: 1.35 * pos_erna_scales[m],
                pause_strength: 11.0,
            },
        ];

        simulate_proseq_bedgraphs(&p_bg, &m_bg, &gene_acts, &tus, &mut rng);
        nasc_specs.push(format!("{},{}", p_bg.display(), m_bg.display()));
    }

    // -----------------------------------------------------------------------
    // Run full tri-modal pipeline under -t 1, -t 4, and -t 4 --write-candidates
    // -----------------------------------------------------------------------
    let build_args = |threads: &str, out_prefix: &Path, cands: Option<&Path>| -> Vec<String> {
        let mut args = vec!["--rna".to_string()];
        for rp in &rna_paths {
            args.push(rp.to_string_lossy().into_owned());
        }
        args.push("--long".to_string());
        args.push(long_bam.to_string_lossy().into_owned());
        args.push("--nascent".to_string());
        for ns in &nasc_specs {
            args.push(ns.clone());
        }
        args.push("-f".to_string());
        args.push(fa_path.to_string_lossy().into_owned());
        args.push("-t".to_string());
        args.push(threads.to_string());
        if let Some(cp) = cands {
            args.push("--write-candidates".to_string());
            args.push(cp.to_string_lossy().into_owned());
        }
        args.push("-o".to_string());
        args.push(out_prefix.to_string_lossy().into_owned());
        args
    };

    let p_t1 = d.join("run_t1/trimodal");
    let p_t4 = d.join("run_t4/trimodal");
    let p_wc = d.join("run_wc/trimodal");
    let cands_gtf = d.join("run_wc/trimodal.candidates.gtf");

    for (tag, args) in [
        ("t=1", build_args("1", &p_t1, None)),
        ("t=4", build_args("4", &p_t4, None)),
        ("t=4+wc", build_args("4", &p_wc, Some(&cands_gtf))),
    ] {
        let res = run_confluence(&args);
        assert!(
            res.status.success(),
            "Tri-modal run ({tag}) failed:\n{}",
            String::from_utf8_lossy(&res.stderr)
        );
    }

    // -----------------------------------------------------------------------
    // Check 5: Strict -t 1 vs -t 4 bit-determinism & --write-candidates invariance
    // across ALL 5 Track C output files!
    // -----------------------------------------------------------------------
    let all_five_exts = [
        ".gtf",
        ".quant.tsv",
        ".nascent.gtf",
        ".kinetics.tsv",
        ".ep_links.tsv",
    ];
    for ext in all_five_exts {
        let f1 = Path::new(&format!("{}{ext}", p_t1.display())).to_path_buf();
        let f4 = Path::new(&format!("{}{ext}", p_t4.display())).to_path_buf();
        let fc = Path::new(&format!("{}{ext}", p_wc.display())).to_path_buf();
        assert!(f1.exists(), "missing -t 1 output {ext}");
        assert!(f4.exists(), "missing -t 4 output {ext}");
        assert!(fc.exists(), "missing --write-candidates output {ext}");

        let b1 = fs::read(&f1).unwrap();
        let b4 = fs::read(&f4).unwrap();
        let bc = fs::read(&fc).unwrap();
        assert_eq!(
            b1,
            b4,
            "non-deterministic {ext} between -t 1 and -t 4 (len {} vs {})",
            b1.len(),
            b4.len()
        );
        assert_eq!(b4, bc, "--write-candidates altered {ext} output bytes");
    }

    let gtf_text = fs::read_to_string(format!("{}.gtf", p_t4.display())).unwrap();
    let quant_text = fs::read_to_string(format!("{}.quant.tsv", p_t4.display())).unwrap();
    let nascent_text = fs::read_to_string(format!("{}.nascent.gtf", p_t4.display())).unwrap();
    let kinetics_text = fs::read_to_string(format!("{}.kinetics.tsv", p_t4.display())).unwrap();
    let ep_links_text = fs::read_to_string(format!("{}.ep_links.tsv", p_t4.display())).unwrap();
    let cands_text = fs::read_to_string(&cands_gtf).unwrap();

    let emitted = parse_gtf(&gtf_text);
    let cands = parse_gtf(&cands_text);
    let emitted_chains: HashSet<Vec<(u32, u32)>> = emitted
        .iter()
        .filter(|t| !t.introns().is_empty())
        .map(|t| t.introns())
        .collect();
    let cand_chains: HashSet<Vec<(u32, u32)>> = cands
        .iter()
        .filter(|t| !t.introns().is_empty())
        .map(|t| t.introns())
        .collect();
    assert!(
        emitted_chains.is_subset(&cand_chains),
        "--write-candidates must be a superset of emitted intron chains"
    );

    // -----------------------------------------------------------------------
    // Check 1: 2-Bubble Phasing & IdentifiabilityCert (phased vs rank-degenerate)
    // -----------------------------------------------------------------------
    let phase_locus: Vec<&ParsedGtfTx> = emitted
        .iter()
        .filter(|t| t.start >= 9_500 && t.end <= 16_200)
        .collect();
    let chain_a = phase_a.introns();
    let chain_b = phase_b.introns();
    let chimera_ab = vec![(10_220, 10_900), (11_100, 12_600), (13_850, 15_400)];
    let chimera_ba = vec![(10_220, 11_600), (11_800, 12_600), (13_850, 14_600)];

    let phase_a_matches: Vec<&&ParsedGtfTx> = phase_locus
        .iter()
        .filter(|t| t.introns() == chain_a)
        .collect();
    let phase_b_matches: Vec<&&ParsedGtfTx> = phase_locus
        .iter()
        .filter(|t| t.introns() == chain_b)
        .collect();
    assert_eq!(
        phase_a_matches.len(),
        1,
        "expected exactly 1 phased isoform A (no duplicate long-read clones across intronic islands); got {phase_locus:#?}"
    );
    assert_eq!(
        phase_b_matches.len(),
        1,
        "expected exactly 1 phased isoform B (no duplicate long-read clones across intronic islands); got {phase_locus:#?}"
    );
    let tx_a = *phase_a_matches[0];
    let tx_b = *phase_b_matches[0];
    assert!(
        !phase_locus
            .iter()
            .any(|t| t.introns() == chimera_ab || t.introns() == chimera_ba),
        "crossover chimera emitted on phased 2-bubble locus: {phase_locus:#?}"
    );
    for (label, tx) in [("phase_a", tx_a), ("phase_b", tx_b)] {
        assert_eq!(
            tx.attrs.get("identifiability").map(String::as_str),
            Some("1.000"),
            "{label} must have identifiability=\"1.000\", got {:?}",
            tx.attrs
        );
        let lr_supp = tx.attr_f64("long_read_support").unwrap_or(0.0);
        assert!(
            lr_supp > 0.0,
            "{label} must carry positive long_read_support, got {lr_supp}"
        );
        let pb = tx
            .attrs
            .get("phased_bubbles")
            .expect("missing phased_bubbles attr");
        let (ph, tot): (u32, u32) = {
            let mut sp = pb.split('/');
            (
                sp.next().unwrap().parse().unwrap(),
                sp.next().unwrap().parse().unwrap(),
            )
        };
        assert!(
            tot >= 1 && ph == tot,
            "{label} expected all bubbles phased, got phased_bubbles={pb}"
        );
    }

    // Verify rank-degenerate unphased control locus reports identifiability < 1.0
    let unphased_locus: Vec<&ParsedGtfTx> = emitted
        .iter()
        .filter(|t| t.start >= 27_500 && t.end <= 34_200 && t.exons.len() >= 4)
        .collect();
    assert!(
        !unphased_locus.is_empty(),
        "expected emitted transcripts at unphased control locus"
    );
    assert!(
        unphased_locus
            .iter()
            .any(|t| t.attr_f64("identifiability").unwrap_or(1.0) < 0.999),
        "rank-degenerate unphased 2-bubble locus must report identifiability < 1.0; got: {unphased_locus:#?}"
    );

    // -----------------------------------------------------------------------
    // Check 2: Nascent-Physics Long-Read Artifact Rejection + ONT ±6 bp Snapping
    // -----------------------------------------------------------------------
    let lr_locus: Vec<&ParsedGtfTx> = emitted
        .iter()
        .filter(|t| t.start >= 49_500 && t.end <= 55_200)
        .collect();
    let canonical_lr_chain = lr_phys.introns();
    let jittered_intron = (50_246_u32, 51_646_u32);

    let lr_canon_matches: Vec<&&ParsedGtfTx> = lr_locus
        .iter()
        .filter(|t| t.introns() == canonical_lr_chain)
        .collect();
    assert_eq!(
        lr_canon_matches.len(),
        1,
        "expected exactly 1 canonical lr_phys chain (no duplicate clones); got {lr_locus:#?}"
    );
    let tx_lr_canon = *lr_canon_matches[0];
    assert!(
        tx_lr_canon.attr_f64("long_read_support").unwrap_or(0.0) > 0.0,
        "snapped ONT long reads should contribute long_read_support to canonical chain: {:?}",
        tx_lr_canon.attrs
    );
    assert!(
        !lr_locus
            .iter()
            .any(|t| t.introns().contains(&jittered_intron)),
        "unsnapped ±6 bp jittered intron emitted: {lr_locus:#?}"
    );
    assert!(
        !lr_locus
            .iter()
            .any(|t| t.start >= 51_500 && t.start <= 52_100),
        "5'-truncated long-read artifact starting inside E2 was falsely emitted: {lr_locus:#?}"
    );
    assert!(
        !lr_locus
            .iter()
            .any(|t| t.end >= 50_800 && t.end <= 51_150),
        "internal A-tract-primed long-read artifact ending near 50_950 was falsely emitted: {lr_locus:#?}"
    );

    // -----------------------------------------------------------------------
    // Check 3: Two-Compartment Stability (10x ratio) + Post-Cutoff TPM=1e6 Refit
    // -----------------------------------------------------------------------
    let tx_stable = emitted
        .iter()
        .find(|t| t.start >= 71_500 && t.end <= 76_300 && t.introns() == gene_stable.introns())
        .unwrap_or_else(|| panic!("missing GENE_STABLE in emitted GTF"));
    let tx_unstable = emitted
        .iter()
        .find(|t| t.start >= 91_500 && t.end <= 96_300 && t.introns() == gene_unstable.introns())
        .unwrap_or_else(|| panic!("missing GENE_UNSTABLE in emitted GTF"));

    let stable_tid = &tx_stable.attrs["transcript_id"];
    let unstable_tid = &tx_unstable.attrs["transcript_id"];

    // Validate GTF kinetic attributes
    for (label, tx) in [("stable", tx_stable), ("unstable", tx_unstable)] {
        assert_eq!(
            tx.attrs.get("nascent_matched").map(String::as_str),
            Some("true"),
            "{label} must be nascent_matched=true"
        );
        for attr in [
            "synthesis_rate",
            "relative_half_life",
            "cotx_splicing_eff",
            "pause_release_ratio",
        ] {
            let v = tx
                .attr_f64(attr)
                .unwrap_or_else(|| panic!("{label} missing numeric GTF attr {attr}"));
            assert!(v.is_finite(), "{label} non-finite {attr}={v}");
        }
    }

    // Validate <out>.kinetics.tsv schema & relative_half_life ordering
    let kin_lines: Vec<&str> = kinetics_text.lines().collect();
    assert_eq!(
        kin_lines.len(),
        1 + emitted.len(),
        "kinetics.tsv row count must match emitted GTF"
    );
    let kin_hdr: Vec<&str> = kin_lines[0].split('\t').collect();
    assert_eq!(
        &kin_hdr[..11],
        &[
            "transcript_id",
            "gene_id",
            "chrom",
            "strand",
            "num_exons",
            "length",
            "nascent_matched",
            "synthesis_rate",
            "relative_half_life",
            "cotx_splicing_eff",
            "pause_release_ratio",
        ]
    );
    assert_eq!(
        kin_hdr.len(),
        11 + 3 + 4,
        "expected 11 fixed + 3 nascent + 4 rna columns, got {kin_hdr:?}"
    );

    let mut kin_by_tid: HashMap<&str, Vec<&str>> = HashMap::new();
    for row in &kin_lines[1..] {
        let cols: Vec<&str> = row.split('\t').collect();
        assert_eq!(cols.len(), kin_hdr.len());
        kin_by_tid.insert(cols[0], cols);
    }
    let stable_hl: f64 = kin_by_tid[stable_tid.as_str()][8].parse().unwrap();
    let unstable_hl: f64 = kin_by_tid[unstable_tid.as_str()][8].parse().unwrap();
    let stable_synth: f64 = kin_by_tid[stable_tid.as_str()][7].parse().unwrap();
    let unstable_synth: f64 = kin_by_tid[unstable_tid.as_str()][7].parse().unwrap();
    assert!(
        stable_synth > 0.0 && unstable_synth > 0.0,
        "expected positive synthesis rates: stable={stable_synth}, unstable={unstable_synth}"
    );
    assert!(
        stable_hl >= 4.0 * unstable_hl && unstable_hl > 0.0,
        "expected stable relative_half_life ({stable_hl}) >= 4x unstable ({unstable_hl})"
    );

    // Validate post-cutoff TPM sum == 1e6 per active RNA sample in <out>.quant.tsv
    let q_lines: Vec<&str> = quant_text.lines().collect();
    assert_eq!(q_lines.len(), 1 + emitted.len());
    let mut tpm_sums = [0.0_f64; 4];
    for row in &q_lines[1..] {
        let cols: Vec<&str> = row.split('\t').collect();
        assert_eq!(cols.len(), 10 + 2 * 4);
        for s in 0..4 {
            tpm_sums[s] += cols[10 + 2 * s].parse::<f64>().unwrap();
        }
    }
    for (s, &tot) in tpm_sums.iter().enumerate() {
        assert!(
            (tot - 1_000_000.0).abs() < 15.0,
            "sample {s} post-cutoff TPM sum = {tot:.2} (expected 1e6)"
        );
    }

    // -----------------------------------------------------------------------
    // Check 4: Joint 2-Strand NDR Asymmetric Bidirectional eRNA + Divergent PROMPT + E-P Links
    // -----------------------------------------------------------------------
    let tx_target = emitted
        .iter()
        .find(|t| t.start >= 119_500 && t.end <= 124_300 && t.introns() == gene_target.introns())
        .unwrap_or_else(|| panic!("missing GENE_TARGET in emitted GTF"));
    let target_gid = tx_target.attrs["gene_id"].clone();

    let nascent_tus = parse_gtf(&nascent_text);
    // Mature gene bodies (e.g. GENE_TARGET, GENE_STABLE, GENE_UNSTABLE) must be suppressed
    assert!(
        !nascent_tus.iter().any(|tu| {
            tu.strand == "+"
                && ((tu.start <= 120_500 && tu.end >= 123_500)
                    || (tu.start <= 72_500 && tu.end >= 75_500)
                    || (tu.start <= 92_500 && tu.end >= 95_500))
        }),
        "same-strand mature gene body leaked into <out>.nascent.gtf: {nascent_tus:#?}"
    );

    // Divergent PROMPT upstream of GENE_TARGET must be emitted and paired with target_gid
    let prompt_tu = nascent_tus
        .iter()
        .find(|tu| {
            tu.strand == "-"
                && tu.start >= 119_000
                && tu.end <= 120_050
                && tu.attrs.get("tu_class").map(String::as_str) == Some("divergent_prompt")
        })
        .unwrap_or_else(|| {
            panic!(
                "missing divergent_prompt upstream of GENE_TARGET in nascent.gtf:\n{nascent_text}"
            )
        });
    assert_eq!(
        prompt_tu.attrs.get("paired_gene_id").map(String::as_str),
        Some(target_gid.as_str()),
        "divergent_prompt must link paired_gene_id to GENE_TARGET ({target_gid}), got {:?}",
        prompt_tu.attrs
    );

    // Both arms of distal (+22 kb) asymmetric bidirectional NDR eRNA must be rescued & typed
    let pos_erna_arms: Vec<&ParsedGtfTx> = nascent_tus
        .iter()
        .filter(|tu| {
            tu.start >= 140_700
                && tu.end <= 143_300
                && tu.attrs.get("tu_class").map(String::as_str) == Some("bidirectional_erna")
        })
        .collect();
    assert!(
        pos_erna_arms.iter().any(|tu| tu.strand == "+")
            && pos_erna_arms.iter().any(|tu| tu.strand == "-"),
        "expected both + and - arms of asymmetric bidirectional_erna at 141k..143k; got:\n{nascent_text}"
    );
    assert!(
        pos_erna_arms
            .iter()
            .any(|tu| tu.attrs.contains_key("ndr_center")),
        "bidirectional_erna arms should carry ndr_center attribute"
    );

    // Validate <out>.ep_links.tsv header, target links, and co-variation ranking
    let ep_lines: Vec<&str> = ep_links_text.lines().collect();
    assert_eq!(
        ep_lines[0],
        "tu_gene_id\ttu_transcript_id\ttu_class\ttarget_gene_id\ttarget_transcript_id\tchrom\ttu_tss\ttarget_tss\tdistance_bp\tcorr\tactivity_score\tn_samples"
    );
    let mut best_pos_erna_score = f64::NEG_INFINITY;
    let mut best_pos_erna_corr = f64::NEG_INFINITY;
    let mut best_anti_erna_score = f64::NEG_INFINITY;
    let mut best_anti_erna_corr = f64::INFINITY;
    let mut saw_prompt_link = false;

    for row in &ep_lines[1..] {
        let cols: Vec<&str> = row.split('\t').collect();
        assert_eq!(cols.len(), 12);
        if cols[3] != target_gid {
            continue;
        }
        let tu_tss: u32 = cols[6].parse().unwrap();
        let corr: f64 = cols[9].parse().unwrap();
        let score: f64 = cols[10].parse().unwrap();
        if (119_200..=120_050).contains(&tu_tss) {
            saw_prompt_link = true;
        } else if (140_700..=143_300).contains(&tu_tss) {
            best_pos_erna_score = best_pos_erna_score.max(score);
            best_pos_erna_corr = best_pos_erna_corr.max(corr);
        } else if (128_700..=131_300).contains(&tu_tss) {
            best_anti_erna_score = best_anti_erna_score.max(score);
            best_anti_erna_corr = best_anti_erna_corr.min(corr);
        }
    }

    assert!(
        saw_prompt_link,
        "expected E-P link from divergent_prompt to GENE_TARGET ({target_gid}) in ep_links.tsv:\n{ep_links_text}"
    );
    assert!(
        best_pos_erna_corr > 0.90,
        "expected distal co-varying eRNA corr > 0.90, got {best_pos_erna_corr}\n{ep_links_text}"
    );
    assert!(
        best_anti_erna_corr < -0.90,
        "expected closer anti-correlated eRNA corr < -0.90, got {best_anti_erna_corr}\n{ep_links_text}"
    );
    assert!(
        best_pos_erna_score > best_anti_erna_score,
        "distal co-varying eRNA (score={best_pos_erna_score:.4}, r={best_pos_erna_corr:.3}) must outrank closer anti-correlated eRNA (score={best_anti_erna_score:.4}, r={best_anti_erna_corr:.3})"
    );
}
