#!/usr/bin/env python3
"""
Synthetic multi-sample RNA-seq + Pol II nascent benchmark generator.

Generates reproducible synthetic datasets under an output directory for all 5 scenarios:
  A: n1_poly_total    - N=1 polyA+ AND N=1 rRNA-depleted total RNA-seq (pre-mRNA vs retained introns + mate-phased exons)
  B: n4_homogeneous   - N=4 homogeneous RNA replicates + M=2 matched PRO-seq (1-bp 3' pause spike + post-PAS TTZ)
  C: n8_hetero_partial - N=8 heterogeneous cohort (4 cellA, 4 cellB) + M=2 partial PRO-seq (cellA only)
                         + 1-of-N cell-specific multi-exon isoform + covariation-phased distant exons + housekeeping
  D: fusions_and_ttz  - Same-strand adjacent gene pairs bridged by low unspliced readthrough / TTZ
                         + AATAAA polyA vs internal-priming A-tract decoys + -f FASTA + -G guide GTF
  E: nascent_only_n0  - N=0, M=2 nascent-only (GRO-seq fragment-body BAM + PRO-seq 3'-end BAM)
                         with divergent bidirectional eRNA pairs, unidirectional TUs, and paused gene bodies

Uses pysam, pyBigWig, numpy, and Python stdlib.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyBigWig
import pysam

SCENARIOS = (
    "n1_poly_total",
    "n4_homogeneous",
    "n8_hetero_partial",
    "fusions_and_ttz",
    "nascent_only_n0",
)

BASES = ("A", "C", "G", "T")
COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def revcomp(seq: str) -> str:
    return seq.translate(COMP)[::-1]


@dataclass
class SimTranscript:
    chrom: str
    gene_id: str
    transcript_id: str
    strand: str  # '+' or '-'
    exons: List[Tuple[int, int]]  # 0-based half-open, sorted ascending
    role: str = "canonical"
    ttz_len: int = 1200  # post-PAS termination zone length (bp)
    atract_decoys: List[int] = field(default_factory=list)  # 0-based genomic positions
    in_guide: bool = False
    guide_expressed: bool = True

    @property
    def start(self) -> int:
        return self.exons[0][0]

    @property
    def end(self) -> int:
        return self.exons[-1][1]

    @property
    def tss(self) -> int:
        return self.start if self.strand == "+" else self.end

    @property
    def tes(self) -> int:
        return self.end if self.strand == "+" else self.start

    @property
    def ttz_end(self) -> int:
        if self.strand == "+":
            return self.end + self.ttz_len
        return max(0, self.start - self.ttz_len)

    @property
    def introns(self) -> List[Tuple[int, int]]:
        return [(self.exons[i][1], self.exons[i + 1][0]) for i in range(len(self.exons) - 1)]

    @property
    def spliced_len(self) -> int:
        return sum(e - s for s, e in self.exons)


@dataclass
class SimNascentTu:
    chrom: str
    tu_id: str
    strand: str  # '+' or '-'
    start: int  # 0-based half-open
    end: int
    tu_class: str  # 'divergent_prompt', 'bidirectional_erna', 'unidirectional_erna', 'gene_body'
    rate: float = 1.0
    pause_strength: float = 12.0
    paired_gene_id: Optional[str] = None

    @property
    def tss(self) -> int:
        return self.start if self.strand == "+" else self.end


def make_random_genome(chroms: Sequence[Tuple[str, int]], rng: random.Random) -> Dict[str, bytearray]:
    """Generate background random DNA sequence as mutable bytearrays."""
    # Fast vectorized generation using numpy seeded from rng
    np_rng = np.random.default_rng(rng.randrange(0, 2**31 - 1))
    alpha = np.frombuffer(b"ACGT", dtype=np.uint8)
    seq_map: Dict[str, bytearray] = {}
    for cname, clen in chroms:
        arr = alpha[np_rng.integers(0, 4, size=clen, dtype=np.uint8)]
        seq_map[cname] = bytearray(arr.tobytes())
    return seq_map


def _write_motif(buf: bytearray, pos: int, motif: str) -> None:
    if pos < 0 or pos + len(motif) > len(buf):
        return
    buf[pos : pos + len(motif)] = motif.encode("ascii")


def plant_transcript_motifs(seq_map: Dict[str, bytearray], transcripts: Sequence[SimTranscript]) -> None:
    """Plant canonical GT-AG splice sites, AATAAA polyA signals, and optional A-tract decoys."""
    for tx in transcripts:
        if tx.role == "unexpressed_guide":
            continue
        buf = seq_map[tx.chrom]
        for isrc, iend in tx.introns:
            if iend - isrc < 10:
                continue
            if tx.strand == "+":
                _write_motif(buf, isrc, "GT")
                _write_motif(buf, iend - 2, "AG")
            else:
                # Reverse complement of GT..AG is CT..AC
                _write_motif(buf, isrc, "CT")
                _write_motif(buf, iend - 2, "AC")

        # Plant AATAAA polyA signal in [-28, -22] upstream of cleavage TES
        if tx.strand == "+":
            _write_motif(buf, tx.tes - 24, "AATAAA")
        else:
            _write_motif(buf, tx.tes + 18, "TTTATT")

        # Plant internal-priming A-tract decoys (without upstream polyA hexamer)
        for dpos in tx.atract_decoys:
            if tx.strand == "+":
                _write_motif(buf, dpos - 30, "CGCGCGCGCGCGCGCGCGCG")
                _write_motif(buf, dpos + 2, "AAAAAAAAAAAAAA")
            else:
                _write_motif(buf, dpos + 10, "CGCGCGCGCGCGCGCGCGCG")
                _write_motif(buf, dpos - 16, "TTTTTTTTTTTTTT")


def write_fasta_and_fai(path: Path, seq_map: Dict[str, bytearray], chroms: Sequence[Tuple[str, int]]) -> Path:
    """Write FASTA (80-bp wrapped) and exact .fai index."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fai_path = Path(str(path) + ".fai")
    offset = 0
    line_bases = 80
    with path.open("wb") as f_fa, fai_path.open("w", encoding="utf-8") as f_fai:
        for cname, clen in chroms:
            header = f">{cname}\n".encode("ascii")
            f_fa.write(header)
            offset += len(header)
            seq_start = offset
            raw = bytes(seq_map[cname])
            for i in range(0, clen, line_bases):
                chunk = raw[i : i + line_bases] + b"\n"
                f_fa.write(chunk)
                offset += len(chunk)
            f_fai.write(f"{cname}\t{clen}\t{seq_start}\t{line_bases}\t{line_bases + 1}\n")
    return fai_path


def write_gtf(
    path: Path,
    transcripts: Sequence[SimTranscript],
    nascent_tus: Sequence[SimNascentTu] = (),
    source: str = "confluence_sim",
    include_guide_only: bool = False,
) -> None:
    """Write 1-based closed GTF2 truth or reference guide annotation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for tx in transcripts:
            if include_guide_only and not tx.in_guide:
                continue
            if not include_guide_only and tx.role == "unexpressed_guide":
                continue
            s1, e1 = tx.start + 1, tx.end
            attrs = (
                f'gene_id "{tx.gene_id}"; transcript_id "{tx.transcript_id}"; '
                f'gene_name "{tx.gene_id}"; role "{tx.role}"; '
                f'tss "{tx.tss + 1 if tx.strand == "+" else tx.tss}"; '
                f'tes "{tx.tes if tx.strand == "+" else tx.tes + 1}"; '
                f'ttz_end "{tx.ttz_end if tx.strand == "+" else tx.ttz_end + 1}";'
            )
            f.write(f"{tx.chrom}\t{source}\ttranscript\t{s1}\t{e1}\t.\t{tx.strand}\t.\t{attrs}\n")
            for idx, (es, ee) in enumerate(tx.exons, start=1):
                f.write(
                    f'{tx.chrom}\t{source}\texon\t{es + 1}\t{ee}\t.\t{tx.strand}\t.\t'
                    f'gene_id "{tx.gene_id}"; transcript_id "{tx.transcript_id}"; '
                    f'gene_name "{tx.gene_id}"; exon_number "{idx}";\n'
                )
        for tu in nascent_tus:
            s1, e1 = tu.start + 1, tu.end
            attrs = (
                f'gene_id "{tu.tu_id}"; transcript_id "{tu.tu_id}.1"; '
                f'tu_class "{tu.tu_class}";'
            )
            if tu.paired_gene_id:
                attrs += f' paired_gene_id "{tu.paired_gene_id}";'
            f.write(f"{tu.chrom}\t{source}\ttranscript\t{s1}\t{e1}\t.\t{tu.strand}\t.\t{attrs}\n")
            f.write(
                f'{tu.chrom}\t{source}\texon\t{s1}\t{e1}\t.\t{tu.strand}\t.\t'
                f'gene_id "{tu.tu_id}"; transcript_id "{tu.tu_id}.1"; exon_number "1";\n'
            )


def _map_tx_interval_to_genomic(
    exons: Sequence[Tuple[int, int]], tx_start: int, tx_end: int
) -> Optional[Tuple[int, List[Tuple[int, int]], str]]:
    """Map [tx_start, tx_end) in spliced transcript coords to genomic pos, CIGAR ops, and seq slices."""
    if tx_end <= tx_start:
        return None
    blocks: List[Tuple[int, int]] = []
    cur_tx = 0
    for es, ee in exons:
        elen = ee - es
        blk_tx_s = cur_tx
        blk_tx_e = cur_tx + elen
        ov_s = max(tx_start, blk_tx_s)
        ov_e = min(tx_end, blk_tx_e)
        if ov_e > ov_s:
            gs = es + (ov_s - blk_tx_s)
            ge = es + (ov_e - blk_tx_s)
            blocks.append((gs, ge))
        cur_tx = blk_tx_e
    if not blocks:
        return None
    return blocks[0][0], blocks, ""


def _blocks_to_cigar_and_seq(
    chrom_buf: bytearray, blocks: Sequence[Tuple[int, int]]
) -> Tuple[List[Tuple[int, int]], str]:
    cigar: List[Tuple[int, int]] = []
    seq_parts: List[str] = []
    for i, (gs, ge) in enumerate(blocks):
        if i > 0:
            intron_len = gs - blocks[i - 1][1]
            if intron_len > 0:
                cigar.append((3, intron_len))
        cigar.append((0, ge - gs))
        seq_parts.append(chrom_buf[gs:ge].decode("ascii"))
    return cigar, "".join(seq_parts)


def _make_paired_segment(
    qname: str,
    ref_id: int,
    pos0: int,
    mate_pos0: int,
    flag: int,
    tlen: int,
    cigar: List[Tuple[int, int]],
    seq: str,
    xs_strand: Optional[str],
    mapq: int = 60,
    nh: int = 1,
    nm: int = 0,
) -> pysam.AlignedSegment:
    seg = pysam.AlignedSegment()
    seg.query_name = qname
    seg.reference_id = ref_id
    seg.reference_start = pos0
    seg.next_reference_id = ref_id
    seg.next_reference_start = mate_pos0
    seg.flag = flag
    seg.template_length = tlen
    seg.mapping_quality = mapq
    seg.cigar = cigar
    seg.query_sequence = seq
    seg.query_qualities = pysam.qualitystring_to_array("I" * len(seq))
    seg.set_tag("NH", nh)
    seg.set_tag("NM", nm)
    if xs_strand is not None and any(op == 3 for op, _ in cigar):
        seg.set_tag("XS", xs_strand)
    return seg


def _emit_rna_fragment(
    records: List[pysam.AlignedSegment],
    ref_id: int,
    chrom_buf: bytearray,
    exons: Sequence[Tuple[int, int]],
    strand: str,
    frag_tx_s: int,
    frag_tx_e: int,
    read_len: int,
    qname: str,
    rng: random.Random,
) -> None:
    """Emit a proper Rf-stranded paired-end fragment along spliced `exons`."""
    spliced_len = sum(e - s for s, e in exons)
    if frag_tx_e > spliced_len:
        frag_tx_e = spliced_len
    if frag_tx_e - frag_tx_s < read_len:
        return

    l_res = _map_tx_interval_to_genomic(exons, frag_tx_s, frag_tx_s + read_len)
    r_res = _map_tx_interval_to_genomic(exons, frag_tx_e - read_len, frag_tx_e)
    if l_res is None or r_res is None:
        return

    l_pos, l_blocks, _ = l_res
    r_pos, r_blocks, _ = r_res
    l_cigar, l_seq = _blocks_to_cigar_and_seq(chrom_buf, l_blocks)
    r_cigar, r_seq = _blocks_to_cigar_and_seq(chrom_buf, r_blocks)
    if len(l_seq) != read_len or len(r_seq) != read_len:
        return

    span = r_blocks[-1][1] - l_blocks[0][0]
    if span <= 0:
        return

    # Optional rare sequencing mismatch (1% of reads) for realistic junction error model
    l_nm = 0
    r_nm = 0
    if rng.random() < 0.01:
        pos_m = rng.randrange(0, read_len)
        alt = [b for b in BASES if b != l_seq[pos_m]][0]
        l_seq = l_seq[:pos_m] + alt + l_seq[pos_m + 1 :]
        l_nm = 1

    # Rf (TruSeq dUTP):
    #   + strand: R2 leftmost fwd (163), R1 rightmost rev (83)
    #   - strand: R1 leftmost fwd (99),  R2 rightmost rev (147)
    if strand == "+":
        l_flag, r_flag = 163, 83
    else:
        l_flag, r_flag = 99, 147

    records.append(
        _make_paired_segment(qname, ref_id, l_pos, r_pos, l_flag, span, l_cigar, l_seq, strand, nm=l_nm)
    )
    records.append(
        _make_paired_segment(qname, ref_id, r_pos, l_pos, r_flag, -span, r_cigar, r_seq, strand, nm=r_nm)
    )


def _emit_unspliced_fragment(
    records: List[pysam.AlignedSegment],
    ref_id: int,
    chrom_buf: bytearray,
    strand: str,
    g_start: int,
    frag_len: int,
    read_len: int,
    qname: str,
) -> None:
    """Emit an unspliced Rf-stranded paired-end fragment in genomic coordinates."""
    clen = len(chrom_buf)
    if g_start < 0 or g_start + frag_len > clen or frag_len < read_len:
        return
    l_pos = g_start
    r_pos = g_start + frag_len - read_len
    l_seq = chrom_buf[l_pos : l_pos + read_len].decode("ascii")
    r_seq = chrom_buf[r_pos : r_pos + read_len].decode("ascii")
    cigar = [(0, read_len)]
    if strand == "+":
        l_flag, r_flag = 163, 83
    else:
        l_flag, r_flag = 99, 147
    records.append(
        _make_paired_segment(qname, ref_id, l_pos, r_pos, l_flag, frag_len, cigar, l_seq, None)
    )
    records.append(
        _make_paired_segment(qname, ref_id, r_pos, l_pos, r_flag, -frag_len, cigar, r_seq, None)
    )


def write_sorted_bam(
    out_bam: Path,
    chroms: Sequence[Tuple[str, int]],
    records: List[pysam.AlignedSegment],
) -> None:
    """Write, coordinate-sort, and BAI-index a BAM file via pysam."""
    out_bam.parent.mkdir(parents=True, exist_ok=True)
    tmp_bam = out_bam.with_suffix(".unsorted.bam")
    header = {
        "HD": {"VN": "1.6", "SO": "unsorted"},
        "SQ": [{"SN": cname, "LN": clen} for cname, clen in chroms],
    }
    with pysam.AlignmentFile(str(tmp_bam), "wb", header=header) as bam_out:
        for rec in records:
            bam_out.write(rec)
    pysam.sort("-o", str(out_bam), str(tmp_bam))
    pysam.index(str(out_bam))
    tmp_bam.unlink(missing_ok=True)


def simulate_rna_bam(
    out_bam: Path,
    chroms: Sequence[Tuple[str, int]],
    seq_map: Dict[str, bytearray],
    transcripts: Sequence[SimTranscript],
    expr_map: Dict[str, float],  # transcript_id -> expected read-pair density (pairs per kb)
    pre_mrna_frac_map: Dict[str, float],  # transcript_id -> pre-mRNA fraction (unspliced over [TSS, TES+TTZ])
    rng: random.Random,
    read_len: int = 75,
    frag_mean: float = 250.0,
    frag_sd: float = 40.0,
    bg_pairs_per_chrom: int = 40,
    junction_error_reads: int = 0,
    readthrough_bridges: Sequence[Tuple[str, str, int, int, float]] = (),
    atract_spurious_reads: Sequence[Tuple[str, str, int, float]] = (),
) -> None:
    """Simulate a coordinate-sorted Rf-stranded paired-end RNA-seq BAM."""
    chrom_to_id = {c: i for i, (c, _) in enumerate(chroms)}
    records: List[pysam.AlignedSegment] = []
    q_idx = 0

    for tx in transcripts:
        if tx.role == "unexpressed_guide":
            continue
        density = expr_map.get(tx.transcript_id, 0.0)
        if density <= 0.0:
            continue
        ref_id = chrom_to_id[tx.chrom]
        cbuf = seq_map[tx.chrom]
        slen = tx.spliced_len
        n_pairs = max(1, int(round(density * (slen / 1000.0))))

        # For mate-pair-phased isoforms, include a mix of longer fragments (up to 480 bp)
        local_frag_mean = 320.0 if "mate_phased" in tx.role else frag_mean
        local_frag_sd = 75.0 if "mate_phased" in tx.role else frag_sd

        for _ in range(n_pairs):
            flen = int(round(rng.gauss(local_frag_mean, local_frag_sd)))
            flen = max(read_len + 10, min(slen, flen))
            if slen <= read_len + 10:
                continue
            fs = rng.randint(0, max(0, slen - flen))
            fe = fs + flen
            q_idx += 1
            _emit_rna_fragment(
                records, ref_id, cbuf, tx.exons, tx.strand, fs, fe, read_len, f"r{q_idx}", rng
            )

        # Unspliced pre-mRNA across [start, end] + tapering into TTZ
        pre_frac = pre_mrna_frac_map.get(tx.transcript_id, 0.0)
        if pre_frac > 0.0:
            span_s = min(tx.start, tx.ttz_end) if tx.strand == "-" else tx.start
            span_e = tx.ttz_end if tx.strand == "+" else tx.end
            # Body unspliced across [tx.start, tx.end]
            body_len = tx.end - tx.start
            n_pre = int(round(density * pre_frac * (body_len / 1000.0)))
            for _ in range(n_pre):
                flen = int(round(rng.gauss(frag_mean, frag_sd)))
                flen = max(read_len + 10, min(500, flen))
                if body_len <= flen:
                    continue
                gs = rng.randint(tx.start, tx.end - flen)
                q_idx += 1
                _emit_unspliced_fragment(
                    records, ref_id, cbuf, tx.strand, gs, flen, read_len, f"p{q_idx}"
                )
            # Low tapering readthrough in TTZ (decays sharply after TES)
            if tx.ttz_len > 300:
                n_ttz = max(0, int(round(density * min(pre_frac, 0.12) * 0.4 * (tx.ttz_len / 1000.0))))
                for _ in range(n_ttz):
                    flen = int(round(rng.gauss(frag_mean, frag_sd)))
                    flen = max(read_len + 10, min(400, flen))
                    # Exponential bias near TES
                    u = rng.random() ** 2.0
                    offset = int(u * max(1, tx.ttz_len - flen))
                    gs = (tx.end + offset) if tx.strand == "+" else max(0, tx.start - flen - offset)
                    q_idx += 1
                    _emit_unspliced_fragment(
                        records, ref_id, cbuf, tx.strand, gs, flen, read_len, f"t{q_idx}"
                    )

    # Explicit low unspliced readthrough bridges between same-strand adjacent genes (Scenario D)
    for cname, strand, b_start, b_end, cov_density in readthrough_bridges:
        ref_id = chrom_to_id[cname]
        cbuf = seq_map[cname]
        blen = b_end - b_start
        n_br = max(2, int(round(cov_density * (blen / 1000.0))))
        for _ in range(n_br):
            flen = int(round(rng.gauss(220.0, 35.0)))
            flen = max(read_len + 10, min(max(read_len + 10, blen - 1), flen))
            if blen <= flen:
                continue
            gs = rng.randint(b_start, b_end - flen)
            q_idx += 1
            _emit_unspliced_fragment(
                records, ref_id, cbuf, strand, gs, flen, read_len, f"br{q_idx}"
            )

    # Spurious internal-priming reads terminating near A-tract decoys (Scenario D)
    for cname, strand, dpos, count in atract_spurious_reads:
        ref_id = chrom_to_id[cname]
        cbuf = seq_map[cname]
        for _ in range(int(count)):
            flen = rng.randint(150, 260)
            gs = max(0, dpos - flen) if strand == "+" else max(0, dpos)
            q_idx += 1
            _emit_unspliced_fragment(
                records, ref_id, cbuf, strand, gs, flen, read_len, f"at{q_idx}"
            )

    # Occasional 1-read sequencing error spurious junctions (to exercise junction FPR filter)
    if junction_error_reads > 0 and transcripts:
        cand_txs = [t for t in transcripts if len(t.exons) >= 2 and expr_map.get(t.transcript_id, 0) > 0]
        for _ in range(junction_error_reads):
            if not cand_txs:
                break
            tx = rng.choice(cand_txs)
            ref_id = chrom_to_id[tx.chrom]
            cbuf = seq_map[tx.chrom]
            d0 = tx.exons[0][1] - rng.randint(15, 35)
            a0 = tx.exons[1][0] + rng.randint(15, 35)
            if a0 > d0 + 50 and d0 > 10 and a0 + 70 < len(cbuf):
                # 2-bp left overhang (error!) + 73-bp right overhang, NM=2
                cigar = [(0, 2), (3, a0 - d0), (0, read_len - 2)]
                seq = (cbuf[d0 - 2 : d0] + cbuf[a0 : a0 + read_len - 2]).decode("ascii")
                q_idx += 1
                flag = 83 if tx.strand == "+" else 99
                records.append(
                    _make_paired_segment(
                        f"err{q_idx}", ref_id, d0 - 2, d0 - 2, flag, 0, cigar, seq, tx.strand, nm=2
                    )
                )

    # Random genomic background pairs so NB background model calibrates cleanly
    for cname, clen in chroms:
        ref_id = chrom_to_id[cname]
        cbuf = seq_map[cname]
        for _ in range(bg_pairs_per_chrom):
            flen = rng.randint(160, 280)
            if clen <= flen + 10:
                continue
            gs = rng.randint(0, clen - flen - 1)
            st = "+" if rng.random() < 0.5 else "-"
            q_idx += 1
            _emit_unspliced_fragment(records, ref_id, cbuf, st, gs, flen, read_len, f"bg{q_idx}")

    write_sorted_bam(out_bam, chroms, records)


def simulate_proseq_bigwigs(
    out_plus_bw: Path,
    out_minus_bw: Path,
    chroms: Sequence[Tuple[str, int]],
    transcripts: Sequence[SimTranscript],
    expr_map: Dict[str, float],  # transcript_id -> nascent activity multiplier (0 if off)
    nascent_tus: Sequence[SimNascentTu],
    tu_active: Dict[str, float],
    rng: random.Random,
) -> None:
    """
    Generate strand-paired 1-bp 3'-end PRO-seq BigWigs (<plus>.bw, <minus>.bw).
    Models promoter-proximal Pol II pause spikes [TSS+25, TSS+60], uniform gene-body
    elongation (including introns), post-PAS readthrough TTZ decay, and nascent TUs.
    """
    plus_counts: Dict[str, Dict[int, float]] = {c: {} for c, _ in chroms}
    minus_counts: Dict[str, Dict[int, float]] = {c: {} for c, _ in chroms}
    chrom_len_map = dict(chroms)

    def add_1bp(cname: str, strand: str, pos: int, val: float) -> None:
        if pos < 0 or pos >= chrom_len_map[cname] or val <= 0.0:
            return
        d = plus_counts[cname] if strand == "+" else minus_counts[cname]
        d[pos] = d.get(pos, 0.0) + val

    # Deduplicate nascent gene bodies by (chrom, strand, tss, tes) using max expression
    seen_loci: Dict[Tuple[str, str, int, int], float] = {}
    for tx in transcripts:
        if tx.role == "unexpressed_guide":
            continue
        act = expr_map.get(tx.transcript_id, 0.0)
        if act <= 0.0:
            continue
        key = (tx.chrom, tx.strand, tx.tss, tx.tes)
        if key not in seen_loci or act > seen_loci[key]:
            seen_loci[key] = act

    for (cname, strand, tss, tes), act in seen_loci.items():
        # Match back ttz_len from first matching tx
        ttz_len = 1200
        for tx in transcripts:
            if (tx.chrom, tx.strand, tx.tss, tx.tes) == (cname, strand, tss, tes):
                ttz_len = tx.ttz_len
                break

        scale = max(0.3, act / 80.0)
        # 1. Promoter-proximal pause spike [+25, +65] downstream of TSS
        n_pause = int(round(140 * scale))
        for _ in range(n_pause):
            offset = int(round(rng.gauss(42.0, 8.0)))
            offset = max(15, min(75, offset))
            pos = (tss + offset) if strand == "+" else (tss - offset)
            add_1bp(cname, strand, pos, 1.0)

        # 2. Gene body [TSS+75, TES] at 1-bp positions (sparse Poisson-like hits so width==1)
        body_len = abs(tes - tss) - 75
        if body_len > 20:
            n_body = int(round(0.28 * scale * body_len))
            for _ in range(n_body):
                off = rng.randint(75, abs(tes - tss))
                pos = (tss + off) if strand == "+" else (tss - off)
                add_1bp(cname, strand, pos, 1.0)

        # 3. Post-PAS readthrough TTZ [TES, TES + ttz_len] with decaying Pol II density
        if ttz_len > 50:
            n_ttz = int(round(0.35 * scale * ttz_len))
            for _ in range(n_ttz):
                # Higher right after TES (readthrough slowdown), tapering down to 0 at ttz_end
                u = rng.random() ** 1.4
                off = int(u * ttz_len)
                pos = (tes + off) if strand == "+" else (tes - off)
                add_1bp(cname, strand, pos, 1.0)

    # Nascent-only TUs (divergent PROMPTs, eRNAs, etc.)
    for tu in nascent_tus:
        act = tu_active.get(tu.tu_id, 0.0)
        if act <= 0.0:
            continue
        tu_len = tu.end - tu.start
        scale = act * tu.rate
        # Pause peak at [+20, +65] from TU TSS
        n_pause = int(round(65 * scale * (tu.pause_strength / 10.0)))
        for _ in range(n_pause):
            off = int(round(rng.gauss(40.0, 9.0)))
            off = max(12, min(75, off))
            pos = (tu.start + off) if tu.strand == "+" else (tu.end - off)
            add_1bp(tu.chrom, tu.strand, pos, 1.0)
        # Body
        n_body = int(round(0.30 * scale * tu_len))
        for _ in range(n_body):
            off = rng.randint(0, max(1, tu_len - 1))
            pos = tu.start + off
            add_1bp(tu.chrom, tu.strand, pos, 1.0)

    # Sparse single-bp background hits so noise_floor calibrates cleanly
    for cname, clen in chroms:
        n_bg = max(20, clen // 3000)
        for _ in range(n_bg):
            add_1bp(cname, "+", rng.randint(0, clen - 1), 1.0)
            add_1bp(cname, "-", rng.randint(0, clen - 1), 1.0)

    for path, counts in ((out_plus_bw, plus_counts), (out_minus_bw, minus_counts)):
        path.parent.mkdir(parents=True, exist_ok=True)
        bw = pyBigWig.open(str(path), "w")
        bw.addHeader([(c, int(L)) for c, L in chroms])
        for cname, _ in chroms:
            pos_map = counts[cname]
            if not pos_map:
                continue
            positions = sorted(pos_map.keys())
            vals = [float(pos_map[p]) for p in positions]
            bw.addEntries(
                [cname] * len(positions),
                positions,
                ends=[p + 1 for p in positions],
                values=vals,
            )
        bw.close()


def simulate_nascent_bam(
    out_bam: Path,
    chroms: Sequence[Tuple[str, int]],
    seq_map: Dict[str, bytearray],
    nascent_tus: Sequence[SimNascentTu],
    mode: str,  # 'gro_body' or 'pro_3p'
    rng: random.Random,
) -> None:
    """
    Simulate a coordinate-sorted nascent BAM (Sense single-end):
      - 'gro_body': GRO-seq fragment-body reads (50 bp uniform across TU body + gentle pause)
      - 'pro_3p':   PRO-seq 3'-end reads (variable length 22..55 bp terminating sharply at pause peaks)
    """
    chrom_to_id = {c: i for i, (c, _) in enumerate(chroms)}
    records: List[pysam.AlignedSegment] = []
    q_idx = 0

    for tu in nascent_tus:
        ref_id = chrom_to_id[tu.chrom]
        cbuf = seq_map[tu.chrom]
        clen = len(cbuf)
        tu_len = tu.end - tu.start
        flag = 0 if tu.strand == "+" else 16

        if mode == "gro_body":
            # Gentle pause peak near TSS + dense uniform fragment body
            n_pause = int(round(45 * tu.rate))
            for _ in range(n_pause):
                rlen = 50
                off = rng.randint(10, min(140, max(15, tu_len - rlen)))
                gs = (tu.start + off) if tu.strand == "+" else max(0, tu.end - off - rlen)
                if gs + rlen > clen:
                    continue
                q_idx += 1
                seq = cbuf[gs : gs + rlen].decode("ascii")
                seg = pysam.AlignedSegment()
                seg.query_name = f"gro{q_idx}"
                seg.reference_id = ref_id
                seg.reference_start = gs
                seg.flag = flag
                seg.mapping_quality = 60
                seg.cigar = [(0, rlen)]
                seg.query_sequence = seq
                seg.query_qualities = pysam.qualitystring_to_array("I" * rlen)
                seg.set_tag("NH", 1)
                seg.set_tag("NM", 0)
                records.append(seg)

            n_body = int(round(0.45 * tu.rate * tu_len))
            for _ in range(n_body):
                rlen = rng.randint(42, 58)
                if tu_len <= rlen:
                    continue
                gs = rng.randint(tu.start, tu.end - rlen)
                q_idx += 1
                seq = cbuf[gs : gs + rlen].decode("ascii")
                seg = pysam.AlignedSegment()
                seg.query_name = f"gro{q_idx}"
                seg.reference_id = ref_id
                seg.reference_start = gs
                seg.flag = flag
                seg.mapping_quality = 60
                seg.cigar = [(0, rlen)]
                seg.query_sequence = seq
                seg.query_qualities = pysam.qualitystring_to_array("I" * rlen)
                seg.set_tag("NH", 1)
                seg.set_tag("NM", 0)
                records.append(seg)
        else:
            # pro_3p: sharp 3'-end pause spike (3'-end = read.end on '+', read.start on '-')
            n_pause = int(round(120 * tu.rate * (tu.pause_strength / 10.0)))
            pause_center = 42
            for _ in range(n_pause):
                rlen = rng.randint(24, 52)
                # Tight 3'-end cluster around 3 discrete bases (+-2 bp) so 3' kurtosis >> 5' kurtosis
                p_off = pause_center + rng.choice((-2, 0, 2))
                if tu.strand == "+":
                    end_pos = min(clen, tu.start + p_off)
                    gs = max(0, end_pos - rlen)
                    rlen = end_pos - gs
                else:
                    gs = max(0, tu.end - p_off)
                    rlen = min(rlen, clen - gs)
                if rlen < 18:
                    continue
                q_idx += 1
                seq = cbuf[gs : gs + rlen].decode("ascii")
                seg = pysam.AlignedSegment()
                seg.query_name = f"pro{q_idx}"
                seg.reference_id = ref_id
                seg.reference_start = gs
                seg.flag = flag
                seg.mapping_quality = 60
                seg.cigar = [(0, rlen)]
                seg.query_sequence = seq
                seg.query_qualities = pysam.qualitystring_to_array("I" * rlen)
                seg.set_tag("NH", 1)
                seg.set_tag("NM", 0)
                records.append(seg)

            # Sparse body reads (1-bp staggered 3'-ends across body)
            n_body = int(round(0.18 * tu.rate * tu_len))
            for _ in range(n_body):
                rlen = rng.randint(25, 45)
                if tu_len <= rlen:
                    continue
                gs = rng.randint(tu.start, tu.end - rlen)
                q_idx += 1
                seq = cbuf[gs : gs + rlen].decode("ascii")
                seg = pysam.AlignedSegment()
                seg.query_name = f"pro{q_idx}"
                seg.reference_id = ref_id
                seg.reference_start = gs
                seg.flag = flag
                seg.mapping_quality = 60
                seg.cigar = [(0, rlen)]
                seg.query_sequence = seq
                seg.query_qualities = pysam.qualitystring_to_array("I" * rlen)
                seg.set_tag("NH", 1)
                seg.set_tag("NM", 0)
                records.append(seg)

    # Background reads
    for cname, clen in chroms:
        ref_id = chrom_to_id[cname]
        cbuf = seq_map[cname]
        for _ in range(40):
            rlen = 40
            gs = rng.randint(0, max(1, clen - rlen - 1))
            q_idx += 1
            seq = cbuf[gs : gs + rlen].decode("ascii")
            seg = pysam.AlignedSegment()
            seg.query_name = f"nbg{q_idx}"
            seg.reference_id = ref_id
            seg.reference_start = gs
            seg.flag = 0 if rng.random() < 0.5 else 16
            seg.mapping_quality = 60
            seg.cigar = [(0, rlen)]
            seg.query_sequence = seq
            seg.query_qualities = pysam.qualitystring_to_array("I" * rlen)
            seg.set_tag("NH", 1)
            seg.set_tag("NM", 0)
            records.append(seg)

    write_sorted_bam(out_bam, chroms, records)


# ---------------------------------------------------------------------------
# Scenario Builders (A..E)
# ---------------------------------------------------------------------------

def _make_multi_exon_tx(
    chrom: str,
    gid: str,
    tid: str,
    strand: str,
    start: int,
    exon_lens: Sequence[int],
    intron_lens: Sequence[int],
    role: str = "canonical",
    ttz_len: int = 1200,
    in_guide: bool = False,
) -> SimTranscript:
    exons: List[Tuple[int, int]] = []
    cur = start
    for i, elen in enumerate(exon_lens):
        exons.append((cur, cur + elen))
        cur += elen
        if i < len(intron_lens):
            cur += intron_lens[i]
    return SimTranscript(
        chrom=chrom,
        gene_id=gid,
        transcript_id=tid,
        strand=strand,
        exons=exons,
        role=role,
        ttz_len=ttz_len,
        in_guide=in_guide,
    )


def build_scenario_a(out_dir: Path, rng: random.Random) -> dict:
    """Scenario A (n1_poly_total): N=1 polyA+ AND N=1 rRNA-depleted total RNA-seq."""
    chroms = [("chr1", 260_000), ("chr2", 160_000)]
    txs: List[SimTranscript] = []

    # 8 canonical multi-exon genes across chr1 and chr2 (alternating strands)
    for i in range(6):
        cname = "chr1"
        base = 8_000 + i * 24_000
        st = "+" if i % 2 == 0 else "-"
        txs.append(
            _make_multi_exon_tx(
                cname, f"GENE_A{i+1}", f"GENE_A{i+1}.1", st, base,
                [240, 220, 260, 300], [900, 1100, 1000],
                role="canonical", in_guide=(i < 4),
            )
        )
        # Alternative exon-skipping isoform on first 2 genes
        if i < 2:
            e = txs[-1].exons
            txs.append(
                SimTranscript(
                    cname, f"GENE_A{i+1}", f"GENE_A{i+1}.2", st,
                    [e[0], e[2], e[3]], role="alt_skip", in_guide=False,
                )
            )

    # 2 retained-intron genes on chr2 (isoform 1 spliced, isoform 2 retains intron 2!)
    for i in range(2):
        base = 10_000 + i * 28_000
        st = "+" if i == 0 else "-"
        t_spl = _make_multi_exon_tx(
            "chr2", f"GENE_RI{i+1}", f"GENE_RI{i+1}.1", st, base,
            [250, 220, 240, 280], [800, 450, 850],
            role="canonical_with_ri", in_guide=True,
        )
        e = t_spl.exons
        # Retained intron merges e[1] and e[2]
        t_ri = SimTranscript(
            "chr2", f"GENE_RI{i+1}", f"GENE_RI{i+1}.ri", st,
            [e[0], (e[1][0], e[2][1]), e[3]], role="retained_intron", in_guide=False,
        )
        txs.extend([t_spl, t_ri])

    # 2 mate-pair-phased distant-exon genes on chr2 (middle exon ~320 bp so paired mates span 2A..4A and 2B..4B)
    for i in range(2):
        base = 75_000 + i * 30_000
        st = "+" if i == 0 else "-"
        # Coordinates: E1 [0,200], E2A [800,980], E2B [1300,1480], E3 [2000,2320], E4A [2900,3150], E4B [3500,3750]
        e1 = (base, base + 200)
        e2a = (base + 800, base + 980)
        e2b = (base + 1300, base + 1480)
        e3 = (base + 2000, base + 2320)
        e4a = (base + 2900, base + 3150)
        e4b = (base + 3500, base + 3750)
        txs.append(SimTranscript("chr2", f"GENE_PHASE{i+1}", f"GENE_PHASE{i+1}.A", st, [e1, e2a, e3, e4a], role="mate_phased"))
        txs.append(SimTranscript("chr2", f"GENE_PHASE{i+1}", f"GENE_PHASE{i+1}.B", st, [e1, e2b, e3, e4b], role="mate_phased"))

    seq_map = make_random_genome(chroms, rng)
    plant_transcript_motifs(seq_map, txs)

    fa_path = out_dir / "genome.fa"
    write_fasta_and_fai(fa_path, seq_map, chroms)
    truth_gtf = out_dir / "truth.gtf"
    guide_gtf = out_dir / "guide.gtf"
    write_gtf(truth_gtf, txs)
    write_gtf(guide_gtf, txs, include_guide_only=True)

    expr_poly = {}
    expr_total = {}
    pre_poly = {}
    pre_total = {}
    for idx, tx in enumerate(txs):
        base_d = 120.0 + (idx % 4) * 40.0
        if tx.role == "retained_intron":
            base_d = 90.0
        expr_poly[tx.transcript_id] = base_d
        expr_total[tx.transcript_id] = base_d
        pre_poly[tx.transcript_id] = 0.015
        pre_total[tx.transcript_id] = 0.30  # Abundant co-transcriptional pre-mRNA in total RNA!

    poly_bam = out_dir / "polyA.bam"
    total_bam = out_dir / "totalRNA.bam"
    simulate_rna_bam(poly_bam, chroms, seq_map, txs, expr_poly, pre_poly, rng, junction_error_reads=15)
    simulate_rna_bam(total_bam, chroms, seq_map, txs, expr_total, pre_total, rng, junction_error_reads=15)

    return {
        "scenario": "n1_poly_total",
        "fasta": str(fa_path),
        "guide_gtf": str(guide_gtf),
        "truth_gtf": str(truth_gtf),
        "runs": [
            {
                "name": "n1_poly",
                "rna": [str(poly_bam)],
                "nascent": [],
                "fasta": str(fa_path),
                "guide": None,
            },
            {
                "name": "n1_total",
                "rna": [str(total_bam)],
                "nascent": [],
                "fasta": str(fa_path),
                "guide": str(guide_gtf),
            },
        ],
    }


def build_scenario_b(out_dir: Path, rng: random.Random) -> dict:
    """Scenario B (n4_homogeneous): N=4 homogeneous RNA replicates + M=2 matched PRO-seq."""
    chroms = [("chr1", 320_000), ("chr2", 200_000)]
    txs: List[SimTranscript] = []
    tus: List[SimNascentTu] = []

    expr_levels = [60.0, 110.0, 180.0, 280.0, 90.0, 150.0, 240.0, 350.0, 75.0, 130.0, 210.0, 310.0]
    for i in range(12):
        cname = "chr1" if i < 8 else "chr2"
        idx_local = i if i < 8 else i - 8
        base = 10_000 + idx_local * 34_000
        st = "+" if i % 2 == 0 else "-"
        t1 = _make_multi_exon_tx(
            cname, f"GENE_B{i+1}", f"GENE_B{i+1}.1", st, base,
            [240, 200, 230, 320], [1000, 1200, 950],
            role="canonical", ttz_len=1500, in_guide=(i < 6),
        )
        txs.append(t1)
        if i % 3 == 0:
            e = t1.exons
            txs.append(
                SimTranscript(
                    cname, f"GENE_B{i+1}", f"GENE_B{i+1}.2", st,
                    [e[0], e[2], e[3]], role="alt_skip", ttz_len=1500,
                )
            )
        # Add divergent PROMPT upstream of TSS on 6 genes
        if i < 6:
            if st == "+":
                p_start, p_end = max(500, t1.tss - 700), max(600, t1.tss - 120)
                p_st = "-"
            else:
                p_start, p_end = t1.tss + 120, t1.tss + 700
                p_st = "+"
            tus.append(
                SimNascentTu(
                    cname, f"PROMPT_B{i+1}", p_st, p_start, p_end,
                    tu_class="divergent_prompt", rate=0.9, paired_gene_id=f"GENE_B{i+1}",
                )
            )

    seq_map = make_random_genome(chroms, rng)
    plant_transcript_motifs(seq_map, txs)
    fa_path = out_dir / "genome.fa"
    write_fasta_and_fai(fa_path, seq_map, chroms)
    truth_gtf = out_dir / "truth.gtf"
    write_gtf(truth_gtf, txs, tus)

    base_expr: Dict[str, float] = {}
    for idx, tx in enumerate(txs):
        g_idx = int(tx.gene_id.replace("GENE_B", "")) - 1
        lvl = expr_levels[g_idx]
        base_expr[tx.transcript_id] = lvl if tx.role == "canonical" else lvl * 0.45

    rna_bams: List[str] = []
    for rep in range(1, 5):
        rep_expr = {tid: v * rng.uniform(0.88, 1.12) for tid, v in base_expr.items()}
        pre_map = {tid: 0.04 for tid in base_expr}
        bam_p = out_dir / f"rna_rep{rep}.bam"
        simulate_rna_bam(bam_p, chroms, seq_map, txs, rep_expr, pre_map, rng, junction_error_reads=10)
        rna_bams.append(str(bam_p))

    nasc_specs: List[str] = []
    for rep in range(1, 3):
        p_bw = out_dir / f"pro_rep{rep}.plus.bw"
        m_bw = out_dir / f"pro_rep{rep}.minus.bw"
        rep_expr = {tid: v * rng.uniform(0.9, 1.1) for tid, v in base_expr.items()}
        tu_act = {tu.tu_id: rng.uniform(0.8, 1.2) for tu in tus}
        simulate_proseq_bigwigs(p_bw, m_bw, chroms, txs, rep_expr, tus, tu_act, rng)
        nasc_specs.append(f"{p_bw},{m_bw}")

    return {
        "scenario": "n4_homogeneous",
        "fasta": str(fa_path),
        "truth_gtf": str(truth_gtf),
        "runs": [
            {
                "name": "n4_homogeneous",
                "rna": rna_bams,
                "nascent": nasc_specs,
                "fasta": str(fa_path),
                "guide": None,
            }
        ],
    }


def build_scenario_c(out_dir: Path, rng: random.Random) -> dict:
    """
    Scenario C (n8_hetero_partial):
      - N=8 heterogeneous (4 cellA, 4 cellB) + M=2 partial PRO-seq (matching ONLY cellA!)
      - 1-of-N cell-specific multi-exon isoform (only in cellB_4)
      - Covariation-phased distant exon isoforms (>1.2 kb constitutive middle exon)
      - Housekeeping genes (constant across all 8 samples)
    """
    chroms = [("chr1", 420_000), ("chr2", 260_000)]
    txs: List[SimTranscript] = []
    tus: List[SimNascentTu] = []

    # 6 cellA-enriched multi-exon genes on chr1
    cellA_genes: List[str] = []
    for i in range(6):
        base = 8_000 + i * 28_000
        st = "+" if i % 2 == 0 else "-"
        t = _make_multi_exon_tx(
            "chr1", f"GENE_CA{i+1}", f"GENE_CA{i+1}.1", st, base,
            [240, 210, 230, 280], [900, 1000, 950], role="cellA_specific", ttz_len=1400,
        )
        txs.append(t)
        cellA_genes.append(t.transcript_id)
        if i < 3:
            if st == "+":
                ps, pe, pst = t.tss - 650, t.tss - 100, "-"
            else:
                ps, pe, pst = t.tss + 100, t.tss + 650, "+"
            tus.append(SimNascentTu("chr1", f"PROMPT_CA{i+1}", pst, ps, pe, "divergent_prompt", rate=0.9, paired_gene_id=f"GENE_CA{i+1}"))

    # 6 cellB-enriched multi-exon genes on chr1 (upper half)
    cellB_genes: List[str] = []
    for i in range(6):
        base = 190_000 + i * 32_000
        st = "+" if i % 2 == 0 else "-"
        t = _make_multi_exon_tx(
            "chr1", f"GENE_CB{i+1}", f"GENE_CB{i+1}.1", st, base,
            [240, 210, 230, 280], [900, 1000, 950], role="cellB_specific", ttz_len=1200,
        )
        txs.append(t)
        cellB_genes.append(t.transcript_id)

    # 4 housekeeping genes on chr2 (constant across cellA & cellB)
    hk_genes: List[str] = []
    for i in range(4):
        base = 10_000 + i * 28_000
        st = "+" if i % 2 == 0 else "-"
        t = _make_multi_exon_tx(
            "chr2", f"GENE_HK{i+1}", f"GENE_HK{i+1}.1", st, base,
            [250, 230, 250, 300], [800, 900, 850], role="housekeeping", ttz_len=1200,
        )
        txs.append(t)
        hk_genes.append(t.transcript_id)

    # 1-of-N rare multi-exon isoform expressed ONLY in cellB_4
    t_rare = _make_multi_exon_tx(
        "chr2", "GENE_RARE1", "GENE_RARE1.1", "+", 135_000,
        [240, 210, 240, 280], [900, 1000, 950], role="rare_1_of_N", ttz_len=1000,
    )
    txs.append(t_rare)

    # Covariation-phased distant exon gene on chr2:
    # Middle constitutive exon E3 is 1,250 bp (> mate insert length!), so (2A,4A) vs (2B,4B) can ONLY be phased by A/B covariation!
    base = 175_000
    e1 = (base, base + 220)
    e2a = (base + 900, base + 1100)
    e2b = (base + 1600, base + 1800)
    e3 = (base + 2600, base + 3850)  # 1,250 bp constitutive middle exon
    e4a = (base + 4600, base + 4850)
    e4b = (base + 5400, base + 5650)
    t_cov_a = SimTranscript("chr2", "GENE_COVPHASE", "GENE_COVPHASE.A", "+", [e1, e2a, e3, e4a], role="cov_phased_cellA")
    t_cov_b = SimTranscript("chr2", "GENE_COVPHASE", "GENE_COVPHASE.B", "+", [e1, e2b, e3, e4b], role="cov_phased_cellB")
    txs.extend([t_cov_a, t_cov_b])

    seq_map = make_random_genome(chroms, rng)
    plant_transcript_motifs(seq_map, txs)
    fa_path = out_dir / "genome.fa"
    write_fasta_and_fai(fa_path, seq_map, chroms)
    truth_gtf = out_dir / "truth.gtf"
    write_gtf(truth_gtf, txs, tus)

    rna_bams: List[str] = []
    # 4 cellA samples + 4 cellB samples
    for s_idx in range(8):
        is_A = s_idx < 4
        sname = f"cellA_{s_idx+1}" if is_A else f"cellB_{s_idx-3}"
        expr: Dict[str, float] = {}
        pre: Dict[str, float] = {}
        for k, tid in enumerate(cellA_genes):
            # Vary magnitudes across cellA genes so Spearman correlation across cellA genes is strong
            mag = (80.0 + k * 55.0) * rng.uniform(0.88, 1.12)
            expr[tid] = mag if is_A else 0.0
            pre[tid] = 0.05
        for k, tid in enumerate(cellB_genes):
            mag = (85.0 + k * 50.0) * rng.uniform(0.88, 1.12)
            expr[tid] = mag if not is_A else 0.0
            pre[tid] = 0.05
        for tid in hk_genes:
            expr[tid] = 160.0 * rng.uniform(0.92, 1.08)
            pre[tid] = 0.04
        # 1-of-N rare transcript ONLY in cellB_4 (s_idx == 7)
        expr[t_rare.transcript_id] = 220.0 if s_idx == 7 else 0.0
        pre[t_rare.transcript_id] = 0.04
        # Covariation-phased isoforms
        expr[t_cov_a.transcript_id] = 180.0 * rng.uniform(0.9, 1.1) if is_A else 20.0
        expr[t_cov_b.transcript_id] = 20.0 if is_A else 180.0 * rng.uniform(0.9, 1.1)
        pre[t_cov_a.transcript_id] = 0.04
        pre[t_cov_b.transcript_id] = 0.04

        bam_p = out_dir / f"{sname}.bam"
        simulate_rna_bam(bam_p, chroms, seq_map, txs, expr, pre, rng, junction_error_reads=8)
        rna_bams.append(str(bam_p))

    # M=2 partial PRO-seq matching ONLY cell type A!
    nasc_specs: List[str] = []
    for rep in range(1, 3):
        n_expr: Dict[str, float] = {}
        for k, tid in enumerate(cellA_genes):
            n_expr[tid] = (80.0 + k * 55.0) * rng.uniform(0.9, 1.1)
        for tid in hk_genes:
            n_expr[tid] = 150.0 * rng.uniform(0.9, 1.1)
        n_expr[t_cov_a.transcript_id] = 180.0
        p_bw = out_dir / f"pro_cellA_{rep}.plus.bw"
        m_bw = out_dir / f"pro_cellA_{rep}.minus.bw"
        tu_act = {tu.tu_id: rng.uniform(0.85, 1.15) for tu in tus}
        simulate_proseq_bigwigs(p_bw, m_bw, chroms, txs, n_expr, tus, tu_act, rng)
        nasc_specs.append(f"{p_bw},{m_bw}")

    return {
        "scenario": "n8_hetero_partial",
        "fasta": str(fa_path),
        "truth_gtf": str(truth_gtf),
        "runs": [
            {
                "name": "n8_hetero_partial",
                "rna": rna_bams,
                "nascent": nasc_specs,
                "fasta": str(fa_path),
                "guide": None,
            }
        ],
    }


def build_scenario_d(out_dir: Path, rng: random.Random) -> dict:
    """
    Scenario D (fusions_and_ttz):
      - Closely spaced same-strand adjacent genes bridged by low unspliced readthrough / TTZ
      - PolyA hexamer (AATAAA) vs internal-priming A-tract decoys
      - -f FASTA + -G guide GTF (with expressed & unexpressed guides + novel isoforms)
    """
    chroms = [("chr1", 300_000), ("chr2", 180_000)]
    txs: List[SimTranscript] = []
    bridges: List[Tuple[str, str, int, int, float]] = []
    atracts: List[Tuple[str, str, int, float]] = []

    # 4 same-strand adjacent gene pairs on chr1 bridged by low unspliced readthrough & TTZ
    for p in range(4):
        st = "+" if p % 2 == 0 else "-"
        base = 10_000 + p * 50_000
        g_up = _make_multi_exon_tx(
            "chr1", f"GENE_UP{p+1}", f"GENE_UP{p+1}.1", st, base,
            [240, 220, 260], [800, 900], role="fusion_upstream", ttz_len=1600, in_guide=True,
        )
        gap = 450
        down_start = g_up.end + gap
        g_dn = _make_multi_exon_tx(
            "chr1", f"GENE_DN{p+1}", f"GENE_DN{p+1}.1", st, down_start,
            [250, 220, 280], [850, 950], role="fusion_downstream", ttz_len=1200, in_guide=(p < 2),
        )
        txs.extend([g_up, g_dn])
        bridges.append(("chr1", st, g_up.end - 20, down_start + 20, 14.0))

    # 4 genes with internal-priming A-tract decoys inside long intron/exon on chr2
    for i in range(4):
        st = "+" if i % 2 == 0 else "-"
        base = 10_000 + i * 32_000
        t = _make_multi_exon_tx(
            "chr2", f"GENE_DECOY{i+1}", f"GENE_DECOY{i+1}.1", st, base,
            [240, 400, 260, 280], [1400, 1000, 900], role="atract_host", ttz_len=1200, in_guide=(i < 2),
        )
        dpos = t.exons[0][1] + 700
        t.atract_decoys.append(dpos)
        txs.append(t)
        atracts.append(("chr2", st, dpos, 18.0))

    # 2 unexpressed guide decoy transcripts (should NOT be falsely emitted as active)
    for i in range(2):
        ug = _make_multi_exon_tx(
            "chr2", f"GENE_UNEXPR{i+1}", f"GENE_UNEXPR{i+1}.1", "+", 145_000 + i * 12_000,
            [220, 220, 220], [600, 600], role="unexpressed_guide", in_guide=True,
        )
        ug.guide_expressed = False
        txs.append(ug)

    seq_map = make_random_genome(chroms, rng)
    plant_transcript_motifs(seq_map, txs)
    fa_path = out_dir / "genome.fa"
    write_fasta_and_fai(fa_path, seq_map, chroms)
    truth_gtf = out_dir / "truth.gtf"
    guide_gtf = out_dir / "guide.gtf"
    write_gtf(truth_gtf, txs)
    write_gtf(guide_gtf, txs, include_guide_only=True)

    rna_bams: List[str] = []
    nasc_specs: List[str] = []
    expr = {
        tx.transcript_id: (150.0 + (idx % 4) * 45.0)
        for idx, tx in enumerate(txs)
        if tx.role != "unexpressed_guide"
    }
    pre = {tid: 0.06 for tid in expr}

    for rep in range(1, 3):
        rep_expr = {tid: v * rng.uniform(0.9, 1.1) for tid, v in expr.items()}
        bam_p = out_dir / f"rna_{rep}.bam"
        simulate_rna_bam(
            bam_p, chroms, seq_map, txs, rep_expr, pre, rng,
            junction_error_reads=10,
            readthrough_bridges=bridges,
            atract_spurious_reads=atracts,
        )
        rna_bams.append(str(bam_p))

        p_bw = out_dir / f"pro_{rep}.plus.bw"
        m_bw = out_dir / f"pro_{rep}.minus.bw"
        simulate_proseq_bigwigs(p_bw, m_bw, chroms, txs, rep_expr, [], {}, rng)
        nasc_specs.append(f"{p_bw},{m_bw}")

    return {
        "scenario": "fusions_and_ttz",
        "fasta": str(fa_path),
        "guide_gtf": str(guide_gtf),
        "truth_gtf": str(truth_gtf),
        "runs": [
            {
                "name": "fusions_and_ttz",
                "rna": rna_bams,
                "nascent": nasc_specs,
                "fasta": str(fa_path),
                "guide": str(guide_gtf),
            }
        ],
    }


def build_scenario_e(out_dir: Path, rng: random.Random) -> dict:
    """
    Scenario E (nascent_only_n0):
      - N=0, M=2 nascent-only (GRO-seq fragment-body BAM + PRO-seq 3'-end BAM)
      - Divergent bidirectional eRNA pairs, unidirectional TUs, and gene bodies with pause peaks
    """
    chroms = [("chr1", 260_000), ("chr2", 180_000)]
    tus: List[SimNascentTu] = []

    # 5 divergent bidirectional eRNA pairs (head-to-head opposite-strand within 200-350 bp)
    for i in range(5):
        base = 12_000 + i * 24_000
        tus.append(SimNascentTu("chr1", f"E_BIDIR{i+1}_M", "-", base, base + 900, "bidirectional_erna", rate=1.1, pause_strength=8.0))
        tus.append(SimNascentTu("chr1", f"E_BIDIR{i+1}_P", "+", base + 1150, base + 2050, "bidirectional_erna", rate=1.1, pause_strength=8.0))

    # 4 unidirectional eRNAs / TUs on chr1
    for i in range(4):
        base = 140_000 + i * 22_000
        st = "+" if i % 2 == 0 else "-"
        tus.append(SimNascentTu("chr1", f"E_UNI{i+1}", st, base, base + 1200, "unidirectional_erna", rate=1.0, pause_strength=6.0))

    # 6 longer gene bodies with strong promoter-proximal pause peaks on chr2
    for i in range(6):
        base = 10_000 + i * 25_000
        st = "+" if i % 2 == 0 else "-"
        tus.append(SimNascentTu("chr2", f"E_BODY{i+1}", st, base, base + 5500, "gene_body", rate=1.2, pause_strength=16.0))

    seq_map = make_random_genome(chroms, rng)
    fa_path = out_dir / "genome.fa"
    write_fasta_and_fai(fa_path, seq_map, chroms)
    truth_gtf = out_dir / "truth.gtf"
    write_gtf(truth_gtf, [], tus)

    gro_bam = out_dir / "gro_rep1.bam"
    pro_bam = out_dir / "pro_rep1.bam"
    simulate_nascent_bam(gro_bam, chroms, seq_map, tus, mode="gro_body", rng=rng)
    simulate_nascent_bam(pro_bam, chroms, seq_map, tus, mode="pro_3p", rng=rng)

    return {
        "scenario": "nascent_only_n0",
        "fasta": str(fa_path),
        "truth_gtf": str(truth_gtf),
        "runs": [
            {
                "name": "nascent_only_n0",
                "rna": [],
                "nascent": [str(gro_bam), str(pro_bam)],
                "fasta": str(fa_path),
                "guide": None,
            }
        ],
    }


BUILDERS = {
    "n1_poly_total": build_scenario_a,
    "n4_homogeneous": build_scenario_b,
    "n8_hetero_partial": build_scenario_c,
    "fusions_and_ttz": build_scenario_d,
    "nascent_only_n0": build_scenario_e,
}


def generate_all(out_root: Path, scenarios: Sequence[str] = SCENARIOS, seed: int = 20261216) -> dict:
    out_root.mkdir(parents=True, exist_ok=True)
    manifest: Dict[str, dict] = {"seed": seed, "scenarios": {}}
    for idx, sc in enumerate(scenarios):
        if sc not in BUILDERS:
            raise ValueError(f"Unknown scenario '{sc}'. Expected one of {SCENARIOS}")
        sc_rng = random.Random(seed + idx * 1009)
        sc_dir = out_root / sc
        sc_dir.mkdir(parents=True, exist_ok=True)
        info = BUILDERS[sc](sc_dir, sc_rng)
        manifest["scenarios"][sc] = info
    manifest_path = out_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic confluence RNA+nascent benchmark scenarios.")
    parser.add_argument("--out-dir", type=Path, default=Path("sim/out/data"), help="Output directory")
    parser.add_argument("--scenarios", nargs="*", default=list(SCENARIOS), choices=list(SCENARIOS))
    parser.add_argument("--seed", type=int, default=20261216)
    args = parser.parse_args()

    manifest = generate_all(args.out_dir, args.scenarios, args.seed)
    print(f"Generated {len(manifest['scenarios'])} scenarios under {args.out_dir}")


if __name__ == "__main__":
    main()
