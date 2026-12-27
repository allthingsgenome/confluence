#!/usr/bin/env python3
"""
bench/eval_denovo_genes.py — Quantitative evaluation of GENCODE v46-unannotated (de novo)
genes across Confluence and SOTA assemblers (StringTie3, Scallop2, PsiCLASS, Aletsch)
on 12 human cohorts (9 core + 3 unseen tissue/stem-cell cohorts).

Outputs written to bench/reports/denovo_genes/:
  - denovo_per_cohort_summary.csv & .json
  - denovo_overlap_and_unique.csv & .json
  - denovo_cross_cohort_repro.csv & .json
  - denovo_candidate_loci_for_bio.tsv  (100% of ME loci all tools + 100% of SE loci
    for Confluence/StringTie3/Scallop2 + deterministic uniform SE sample [max 5,000/cohort]
    for PsiCLASS/Aletsch when exceeding 5,000, with exact sampling weight column)
  - denovo_candidate_loci_full.tsv.gz  (100% unsampled ME + SE loci across all tools/cohorts)
"""

from __future__ import annotations

import argparse
import bisect
import csv
import gzip
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pysam

# Import shared GTF/BED parsers from bench/eval_suite.py
BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from eval_suite import (  # noqa: E402
    SingleExonBucket,
    Transcript,
    _attach_sample_gtf_scores,
    _build_single_exon_bucket,
    _find_single_exon_match,
    _interval_overlaps_merged,
    _merge_intervals,
    load_peak_intervals,
    load_run_meta,
    min_dist_to_intervals,
    parse_gtf_transcripts,
)

# ---------------------------------------------------------------------------
# Constants & Cohort Specifications (100% repo-relative paths)
# ---------------------------------------------------------------------------

TEST_CHRS = ("chr1", "chr10", "chrX")
CANONICAL_GRCH38_CHRS = tuple([f"chr{i}" for i in range(1, 23)] + ["chrX", "chrY", "chrM"])

REF_DIR = BENCH_DIR / "data" / "references" / "grch38"
GENCODE_GTF = REF_DIR / "gencode.v46.annotation.gtf"
GENOME_FASTA = REF_DIR / "GRCh38.primary_assembly.genome.fa"
POLYASITE_BED = REF_DIR / "atlas.clusters.2.0.GRCh38.96.chr.bed.gz"

ENCODE_DIR = BENCH_DIR / "data" / "encode"
LIB_DATA_DIR = BENCH_DIR / "data" / "library_types"
RESULTS_DIR = BENCH_DIR / "results"
DEFAULT_OUT_DIR = BENCH_DIR / "reports" / "denovo_genes"

TOOLS_ORDER = [
    "confluence_joint",
    "confluence_rna",
    "stringtie_default",
    "stringtie_total",
    "scallop2",
    "psiclass",
    "aletsch",
]

TOOL_FAMILY: dict[str, str] = {
    "confluence_joint": "Confluence",
    "confluence_rna": "Confluence",
    "stringtie_default": "StringTie3",
    "stringtie_total": "StringTie3",
    "scallop2": "Scallop2",
    "psiclass": "PsiCLASS",
    "aletsch": "Aletsch",
}

FAMILIES_ORDER = ["Confluence", "StringTie3", "Scallop2", "PsiCLASS", "Aletsch"]

CANONICAL_SPLICE_MOTIFS = {("GT", "AG"), ("GC", "AG"), ("AT", "AC")}
REV_CANONICAL_SPLICE_MOTIFS = {("CT", "AC"), ("CT", "GC"), ("GT", "AT")}
RC_TABLE = str.maketrans("ACGTNacgtn", "TGCANtgcan")
STOP_CODONS = {"TAA", "TAG", "TGA"}

# 10 strictly independent biological cohorts (zero shared RNA BAMs) for cross-cohort reproducibility
INDEPENDENT_CHR1_10_X_COHORTS = [
    "gm12878_test_chrs",
    "hct116_test_chrs",
    "a549_test_chrs",
    "k562_test_chrs",
    "hepg2_full",
    "brain_cortex_test_chrs",
    "testis_test_chrs",
    "heart_test_chrs",
    "liver_test_chrs",
    "h1_hesc_test_chrs",
]


def _glob_sorted(base: Path, pattern: str) -> list[Path]:
    return sorted(base.glob(pattern)) if base.exists() else []


def build_cohort_specs() -> dict[str, dict[str, Any]]:
    """Build exact repo-relative specifications for all 12 human cohorts."""
    return {
        "gm12878_test_chrs": {
            "label": "GM12878",
            "group": "core",
            "results_dir": RESULTS_DIR / "gm12878_test_chrs",
            "chrs": set(TEST_CHRS),
            "pacbio_gtfs": _glob_sorted(ENCODE_DIR / "gm12878/GM12878/pacbio/ENCSR368UNC", "*.gtf.gz"),
            "lr_bams": [],
            "lr_type": "pacbio_gtf",
            "cap_beds": _glob_sorted(ENCODE_DIR / "gm12878/GM12878/cage/ENCSR000CKA", "*.bed.gz"),
            "cap_type": "CAGE",
            "nascent_bams": _glob_sorted(RESULTS_DIR / "gm12878_test_chrs/_chr_subset/chr1_chr10_chrX/nascent", "*.bam"),
            "nascent_assay": "grocap",
            "nascent_reverse": False,
        },
        "hct116_test_chrs": {
            "label": "HCT116",
            "group": "core",
            "results_dir": RESULTS_DIR / "hct116_test_chrs",
            "chrs": set(TEST_CHRS),
            "pacbio_gtfs": _glob_sorted(ENCODE_DIR / "hct116/HCT116/pacbio/ENCSR388RWE", "*.gtf.gz"),
            "lr_bams": [],
            "lr_type": "pacbio_gtf",
            "cap_beds": _glob_sorted(ENCODE_DIR / "hct116/HCT116/procap/ENCSR966RLG", "*.bed.gz"),
            "cap_type": "PRO-cap",
            "nascent_bams": _glob_sorted(RESULTS_DIR / "hct116_test_chrs/_chr_subset/chr1_chr10_chrX/nascent", "*.bam"),
            "nascent_assay": "proseq",
            "nascent_reverse": False,
        },
        "a549_test_chrs": {
            "label": "A549",
            "group": "core",
            "results_dir": RESULTS_DIR / "a549_test_chrs",
            "chrs": set(TEST_CHRS),
            "pacbio_gtfs": [],
            "lr_bams": [],
            "lr_type": "none",
            "cap_beds": (
                _glob_sorted(ENCODE_DIR / "a549/A549/cage/ENCSR000CKC", "*.bed.gz")
                + _glob_sorted(ENCODE_DIR / "a549/A549/procap/ENCSR219IHS", "*.bed.gz")
            ),
            "cap_type": "CAGE+PRO-cap",
            "nascent_bams": _glob_sorted(RESULTS_DIR / "a549_test_chrs/_chr_subset/chr1_chr10_chrX/nascent", "*.bam"),
            "nascent_assay": "proseq",
            "nascent_reverse": True,  # Empirically verified: ENCODE A549 PRO-seq BAMs align opposite to gene strand
        },
        "k562_test_chrs": {
            "label": "K562",
            "group": "core",
            "results_dir": RESULTS_DIR / "k562_test_chrs",
            "chrs": set(TEST_CHRS),
            "pacbio_gtfs": _glob_sorted(ENCODE_DIR / "k562/K562/pacbio/ENCSR917JIA", "*.gtf.gz"),
            "lr_bams": [],
            "lr_type": "pacbio_gtf",
            "cap_beds": (
                _glob_sorted(ENCODE_DIR / "k562/K562/cage/ENCSR000CJN", "*.bed.gz")
                + _glob_sorted(ENCODE_DIR / "k562/K562/procap/ENCSR220XSM", "*.bed.gz")
            ),
            "cap_type": "CAGE+PRO-cap",
            "nascent_bams": [],
            "nascent_assay": None,
            "nascent_reverse": False,
        },
        "hepg2_full": {
            "label": "HepG2 (Full)",
            "group": "core",
            "results_dir": RESULTS_DIR / "hepg2_full",
            "chrs": set(CANONICAL_GRCH38_CHRS),
            "pacbio_gtfs": _glob_sorted(ENCODE_DIR / "hepg2/HepG2/pacbio/ENCSR724HQB", "*.gtf.gz"),
            "lr_bams": [],
            "lr_type": "pacbio_gtf",
            "cap_beds": _glob_sorted(ENCODE_DIR / "hepg2/HepG2/cage/ENCSR000CJL", "*.bed.gz"),
            "cap_type": "CAGE",
            "nascent_bams": [],
            "nascent_assay": None,
            "nascent_reverse": False,
        },
        "brain_cortex_test_chrs": {
            "label": "Brain Cortex",
            "group": "core",
            "results_dir": RESULTS_DIR / "brain_cortex_test_chrs",
            "chrs": set(TEST_CHRS),
            "pacbio_gtfs": [],
            "lr_bams": [ENCODE_DIR / "hetero_panel/brain_cortex/pacbio/ENCSR307SHM/ENCFF959QZR.bam"],
            "lr_type": "ont_bam",
            "cap_beds": [],
            "cap_type": "none",
            "nascent_bams": [],
            "nascent_assay": None,
            "nascent_reverse": False,
        },
        "pure_total_rna_test_chrs": {
            "label": "Pure Total RNA",
            "group": "core",
            "results_dir": RESULTS_DIR / "pure_total_rna_test_chrs",
            "chrs": set(TEST_CHRS),
            "pacbio_gtfs": [RESULTS_DIR / "pure_total_rna_test_chrs/_truth/pacbio_union.gtf"],
            "lr_bams": [],
            "lr_type": "pacbio_gtf",
            "cap_beds": [],
            "cap_type": "none",
            "nascent_bams": [],
            "nascent_assay": None,
            "nascent_reverse": False,
        },
        "testis_test_chrs": {
            "label": "Testis",
            "group": "core",
            "results_dir": RESULTS_DIR / "testis_test_chrs",
            "chrs": set(TEST_CHRS),
            "pacbio_gtfs": [],
            "lr_bams": [],
            "lr_type": "none",
            "cap_beds": _glob_sorted(ENCODE_DIR / "testis/testis/procap/ENCSR679CMZ", "*.bed.gz"),
            "cap_type": "PRO-cap",
            "nascent_bams": [],
            "nascent_assay": None,
            "nascent_reverse": False,
        },
        "hetero_panel_n12": {
            "label": "Hetero Panel (N=12)",
            "group": "core",
            "results_dir": RESULTS_DIR / "hetero_panel_n12",
            "chrs": set(TEST_CHRS),
            "pacbio_gtfs": (
                _glob_sorted(ENCODE_DIR / "hetero_panel/GM12878/pacbio/ENCSR368UNC", "*.gtf.gz")
                + _glob_sorted(ENCODE_DIR / "hetero_panel/HepG2/pacbio/ENCSR724HQB", "*.gtf.gz")
                + _glob_sorted(ENCODE_DIR / "hetero_panel/MCF-7/pacbio/ENCSR810XLL", "*.gtf.gz")
                + _glob_sorted(ENCODE_DIR / "hetero_panel/IMR-90/pacbio/ENCSR113MEY", "*.gtf.gz")
                + _glob_sorted(ENCODE_DIR / "hetero_panel/H1-hESC/pacbio/ENCSR049AYR", "*.gtf.gz")
            ),
            "lr_bams": [LIB_DATA_DIR / "bams_test_chrs/heart_pacbio_ENCFF158WQN.chr1_chr10_chrX.bam"],
            "lr_type": "pacbio_gtf+bam",
            "cap_beds": (
                _glob_sorted(ENCODE_DIR / "hetero_panel/GM12878/cage/ENCSR000CKA", "*.bed.gz")
                + _glob_sorted(ENCODE_DIR / "hetero_panel/HepG2/cage/ENCSR000CJL", "*.bed.gz")
                + ([LIB_DATA_DIR / "truth/h1_hesc_cage.chr1_chr10_chrX.bed"]
                   if (LIB_DATA_DIR / "truth/h1_hesc_cage.chr1_chr10_chrX.bed").exists() else [])
            ),
            "cap_type": "CAGE_union",
            "nascent_bams": _glob_sorted(RESULTS_DIR / "hetero_panel_n12/_chr_subset/chr1_chr10_chrX/nascent", "*.bam"),
            "nascent_assay": "grocap",
            "nascent_reverse": False,
        },
        "heart_test_chrs": {
            "label": "Heart (Unseen)",
            "group": "unseen_tissue",
            "results_dir": RESULTS_DIR / "library_types" / "heart_test_chrs",
            "chrs": set(TEST_CHRS),
            "pacbio_gtfs": [],
            "lr_bams": [LIB_DATA_DIR / "bams_test_chrs/heart_pacbio_ENCFF158WQN.chr1_chr10_chrX.bam"],
            "lr_type": "pacbio_bam",
            "cap_beds": [],
            "cap_type": "none",
            "nascent_bams": [],
            "nascent_assay": None,
            "nascent_reverse": False,
        },
        "liver_test_chrs": {
            "label": "Liver (Unseen)",
            "group": "unseen_tissue",
            "results_dir": RESULTS_DIR / "library_types" / "liver_test_chrs",
            "chrs": set(TEST_CHRS),
            "pacbio_gtfs": [],
            "lr_bams": [],
            "lr_type": "none",
            "cap_beds": [],
            "cap_type": "none",
            "nascent_bams": [],
            "nascent_assay": None,
            "nascent_reverse": False,
        },
        "h1_hesc_test_chrs": {
            "label": "H1-hESC (Unseen)",
            "group": "unseen_tissue",
            "results_dir": RESULTS_DIR / "library_types" / "h1_hesc_test_chrs",
            "chrs": set(TEST_CHRS),
            "pacbio_gtfs": _glob_sorted(ENCODE_DIR / "hetero_panel/H1-hESC/pacbio/ENCSR049AYR", "*.gtf.gz"),
            "lr_bams": [],
            "lr_type": "pacbio_gtf",
            "cap_beds": (
                [LIB_DATA_DIR / "truth/h1_hesc_cage.chr1_chr10_chrX.bed"]
                if (LIB_DATA_DIR / "truth/h1_hesc_cage.chr1_chr10_chrX.bed").exists() else []
            ),
            "cap_type": "CAGE",
            "nascent_bams": [],
            "nascent_assay": None,
            "nascent_reverse": False,
        },
    }


# ---------------------------------------------------------------------------
# Fast Reference, Long-Read, Peak, Sequence, & Nascent Indexes
# ---------------------------------------------------------------------------

def revcomp(seq: str) -> str:
    return seq.translate(RC_TABLE)[::-1]


def longest_canonical_orf_nt(seq: str) -> int:
    """Return length (nt, including stop codon) of longest in-frame ATG..stop ORF in seq."""
    s = seq.upper()
    n = len(s)
    if n < 6:
        return 0
    best = 0
    for frame in range(3):
        pos = s.find("ATG", frame)
        while pos != -1 and pos <= n - 6:
            rem = (pos - frame) % 3
            if rem != 0:
                pos = s.find("ATG", pos + 1)
                continue
            # Scan codons in-frame from pos + 3 until stop
            j = pos + 3
            found_stop = False
            while j <= n - 3:
                codon = s[j : j + 3]
                if codon in STOP_CODONS:
                    length = j + 3 - pos
                    if length > best:
                        best = length
                    pos = s.find("ATG", j + 3)
                    found_stop = True
                    break
                j += 3
            if not found_stop:
                break
    return best


@dataclass
class GencodeRefIndex:
    chrs: set[str]
    multi_stranded: set[tuple[str, str, tuple[tuple[int, int], ...]]]
    multi_unstranded: set[tuple[str, tuple[tuple[int, int], ...]]]
    single_map: dict[tuple[str, str], SingleExonBucket]
    ref_junctions: set[tuple[str, str, tuple[int, int]]]
    exons_merged: dict[tuple[str, str], tuple[list[int], list[int]]]
    spans_merged: dict[tuple[str, str], tuple[list[int], list[int]]]
    introns_merged: dict[tuple[str, str], tuple[list[int], list[int]]]  # union of GENCODE intron intervals


def build_gencode_index(gtf_path: Path, chrs: set[str]) -> GencodeRefIndex:
    t0 = time.time()
    txs = parse_gtf_transcripts(gtf_path, chrs=chrs)
    multi_s: set[tuple[str, str, tuple[tuple[int, int], ...]]] = set()
    multi_u: set[tuple[str, tuple[tuple[int, int], ...]]] = set()
    single_raw: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    ref_juncs: set[tuple[str, str, tuple[int, int]]] = set()
    raw_exons: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    raw_spans: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    raw_introns: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)

    for tx in txs:
        raw_spans[(tx.chrom, tx.strand)].append((tx.start, tx.end))
        for est, een in tx.exons:
            raw_exons[(tx.chrom, tx.strand)].append((est, een))
        if tx.is_multi_exon:
            ic = tx.intron_chain
            multi_s.add((tx.chrom, tx.strand, ic))
            multi_u.add((tx.chrom, ic))
            for iv in ic:
                ref_juncs.add((tx.chrom, tx.strand, iv))
                if iv[1] - iv[0] > 1:
                    raw_introns[(tx.chrom, tx.strand)].append((iv[0] + 1, iv[1] - 1))
        else:
            single_raw[(tx.chrom, tx.strand)].append((tx.start, tx.end))

    single_map = {k: _build_single_exon_bucket(v) for k, v in single_raw.items()}
    exons_merged = {k: _merge_intervals(v) for k, v in raw_exons.items()}
    spans_merged = {k: _merge_intervals(v) for k, v in raw_spans.items()}
    introns_merged = {k: _merge_intervals(v) for k, v in raw_introns.items()}
    print(f"[gencode] indexed {len(txs):,} transcripts on {len(chrs)} chrs in {time.time()-t0:.1f}s", flush=True)
    return GencodeRefIndex(
        chrs=chrs,
        multi_stranded=multi_s,
        multi_unstranded=multi_u,
        single_map=single_map,
        ref_junctions=ref_juncs,
        exons_merged=exons_merged,
        spans_merged=spans_merged,
        introns_merged=introns_merged,
    )


def classify_tx_vs_gencode(tx: Transcript, gidx: GencodeRefIndex) -> str:
    """
    Mutually exclusive, exhaustive classification against GENCODE v46:
      - 'annotated_exact' (=)
      - 'annotated_novel_isoform' (j/k/m/n/c/o)
      - 'x' (Antisense de novo: opp-strand exon overlap, zero same-strand exon overlap)
      - 'i' (Intronic de novo: zero exon overlap either strand, overlaps GENCODE gene span)
      - 'u' (Intergenic de novo: zero overlap either strand with any GENCODE gene span)
    """
    ch = tx.chrom
    st = tx.strand

    def ov_exons(strand_k: str) -> bool:
        ms, me = gidx.exons_merged.get((ch, strand_k), ([], []))
        if not ms:
            return False
        for a, b in tx.exons:
            if _interval_overlaps_merged(a, b, ms, me):
                return True
        return False

    def ov_span(strand_k: str) -> bool:
        ms, me = gidx.spans_merged.get((ch, strand_k), ([], []))
        return _interval_overlaps_merged(tx.start, tx.end, ms, me)

    if st in ("+", "-"):
        if ov_exons(st):
            if tx.is_multi_exon:
                if (ch, st, tx.intron_chain) in gidx.multi_stranded:
                    return "annotated_exact"
                return "annotated_novel_isoform"
            else:
                if _find_single_exon_match(tx, gidx.single_map) is not None:
                    return "annotated_exact"
                return "annotated_novel_isoform"
        opp = "-" if st == "+" else "+"
        if ov_exons(opp):
            return "x"
        if ov_span(st) or ov_span(opp):
            return "i"
        return "u"
    else:
        # Unstranded transcript ("."): check both strands so fragments of known genes are not miscalled novel
        if ov_exons("+") or ov_exons("-"):
            if tx.is_multi_exon:
                if (ch, tx.intron_chain) in gidx.multi_unstranded:
                    return "annotated_exact"
                return "annotated_novel_isoform"
            else:
                tx_p = Transcript(ch, "+", tx.gene_id, tx.transcript_id, tx.exons)
                tx_m = Transcript(ch, "-", tx.gene_id, tx.transcript_id, tx.exons)
                if (_find_single_exon_match(tx_p, gidx.single_map) is not None
                        or _find_single_exon_match(tx_m, gidx.single_map) is not None):
                    return "annotated_exact"
                return "annotated_novel_isoform"
        if ov_span("+") or ov_span("-"):
            return "i"
        return "u"


@dataclass
class LongReadIndex:
    available: bool
    source_type: str
    chains: set[tuple[str, str, tuple[tuple[int, int], ...]]]
    chains_unstranded: set[tuple[str, tuple[tuple[int, int], ...]]]
    junctions: set[tuple[str, str, tuple[int, int]]]
    junctions_unstranded: set[tuple[str, tuple[int, int]]]
    exons_merged: dict[tuple[str, str], tuple[list[int], list[int]]]


def build_long_read_index(
    pacbio_gtfs: list[Path],
    lr_bams: list[Path],
    chrs: set[str],
    lr_type: str,
    bam_min_locus_reads: int = 2,
) -> LongReadIndex:
    """Index PacBio TALON GTFs and/or long-read BAMs (splitting exons strictly on CIGAR N=3)."""
    gtfs = [p for p in pacbio_gtfs if p.exists()]
    bams = [p for p in lr_bams if p.exists()]
    if not gtfs and not bams:
        return LongReadIndex(False, "none", set(), set(), set(), set(), {})

    t0 = time.time()
    chains: set[tuple[str, str, tuple[tuple[int, int], ...]]] = set()
    chains_u: set[tuple[str, tuple[tuple[int, int], ...]]] = set()
    juncs: set[tuple[str, str, tuple[int, int]]] = set()
    juncs_u: set[tuple[str, tuple[int, int]]] = set()
    raw_exons: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)

    n_gtf_tx = 0
    for g in gtfs:
        txs = parse_gtf_transcripts(g, chrs=chrs)
        n_gtf_tx += len(txs)
        for tx in txs:
            for a, b in tx.exons:
                raw_exons[(tx.chrom, tx.strand)].append((a, b))
            if tx.is_multi_exon:
                ic = tx.intron_chain
                chains.add((tx.chrom, tx.strand, ic))
                chains_u.add((tx.chrom, ic))
                for iv in ic:
                    juncs.add((tx.chrom, tx.strand, iv))
                    juncs_u.add((tx.chrom, iv))

    n_bam_reads = 0
    for bp in bams:
        # For raw long-read BAMs, count coverage of merged exon regions (require >= bam_min_locus_reads
        # for locus confirmation so stray single reads don't inflate confirmation; exact chains/juncs >= 1)
        bam_exon_events: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
        with pysam.AlignmentFile(str(bp), "rb") as bam:
            bam_refs = set(bam.references)
            for ch in sorted(chrs):
                if ch not in bam_refs:
                    continue
                for r in bam.fetch(ch):
                    if r.is_unmapped or r.is_secondary or r.is_supplementary or r.mapping_quality < 1:
                        continue
                    n_bam_reads += 1
                    ts = r.get_tag("ts") if r.has_tag("ts") else None
                    if ts in ("+", "-"):
                        strand = "+" if ((not r.is_reverse) == (ts == "+")) else "-"
                    else:
                        strand = "."
                    exons: list[tuple[int, int]] = []
                    cur_s = r.reference_start + 1  # 1-based closed
                    cur_e = r.reference_start
                    for op, ln in (r.cigartuples or ()):
                        if op in (0, 2, 7, 8):  # M, D, =, X stay inside exon
                            cur_e += ln
                        elif op == 3:  # N = splice intron
                            if cur_e >= cur_s:
                                exons.append((cur_s, cur_e))
                            cur_s = cur_e + ln + 1
                            cur_e = cur_s - 1
                    if cur_e >= cur_s:
                        exons.append((cur_s, cur_e))
                    if not exons:
                        continue
                    for a, b in exons:
                        bam_exon_events[(ch, strand)].append((a, 1))
                        bam_exon_events[(ch, strand)].append((b + 1, -1))
                    if len(exons) > 1:
                        ic = tuple((exons[i][1], exons[i + 1][0]) for i in range(len(exons) - 1))
                        chains.add((ch, strand, ic))
                        chains_u.add((ch, ic))
                        for iv in ic:
                            juncs.add((ch, strand, iv))
                            juncs_u.add((ch, iv))

        # Sweep events to extract intervals covered by >= bam_min_locus_reads
        for (ch, st), evs in bam_exon_events.items():
            evs.sort()
            cov = 0
            seg_start: int | None = None
            i = 0
            n_ev = len(evs)
            while i < n_ev:
                pos = evs[i][0]
                while i < n_ev and evs[i][0] == pos:
                    cov += evs[i][1]
                    i += 1
                if cov >= bam_min_locus_reads and seg_start is None:
                    seg_start = pos
                elif cov < bam_min_locus_reads and seg_start is not None:
                    if pos - 1 >= seg_start:
                        raw_exons[(ch, st)].append((seg_start, pos - 1))
                    seg_start = None

    exons_merged = {k: _merge_intervals(v) for k, v in raw_exons.items()}
    print(
        f"[long_read:{lr_type}] {n_gtf_tx:,} GTF txs + {n_bam_reads:,} BAM reads -> "
        f"{len(chains):,} chains, {len(juncs):,} juncs in {time.time()-t0:.1f}s",
        flush=True,
    )
    return LongReadIndex(True, lr_type, chains, chains_u, juncs, juncs_u, exons_merged)


def merge_peak_beds(bed_paths: list[Path], chrs: set[str], use_polyasite_rep: bool = False) -> dict[tuple[str, str], tuple[list[int], list[int]]]:
    raw: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    for bp in bed_paths:
        if not bp.exists():
            continue
        peaks = load_peak_intervals(bp, chrs=chrs, use_polyasite_rep=use_polyasite_rep)
        for k, (sts, ens) in peaks.items():
            raw[k].extend(zip(sts, ens))
    indexed: dict[tuple[str, str], tuple[list[int], list[int]]] = {}
    for k, ivs in raw.items():
        ivs.sort()
        indexed[k] = ([x[0] for x in ivs], [x[1] for x in ivs])
    return indexed


def query_peak_dist(
    chrom: str,
    strand: str,
    pos: int,
    peaks: dict[tuple[str, str], tuple[list[int], list[int]]],
) -> int | None:
    if not peaks:
        return None
    if strand in ("+", "-"):
        cands = [
            d
            for d in (
                min_dist_to_intervals(pos, *peaks.get((chrom, strand), ([], []))),
                min_dist_to_intervals(pos, *peaks.get((chrom, "."), ([], []))),
            )
            if d is not None
        ]
    else:
        cands = [
            d
            for d in (
                min_dist_to_intervals(pos, *peaks.get((chrom, "+"), ([], []))),
                min_dist_to_intervals(pos, *peaks.get((chrom, "-"), ([], []))),
                min_dist_to_intervals(pos, *peaks.get((chrom, "."), ([], []))),
            )
            if d is not None
        ]
    return min(cands) if cands else None


@dataclass
class NascentIndex:
    available: bool
    assay: str | None
    pos_by_cs: dict[tuple[str, str], list[int]]


def build_nascent_index(
    bam_paths: list[Path],
    chrs: set[str],
    assay: str | None,
    reverse_strand: bool,
) -> NascentIndex:
    bams = [p for p in bam_paths if p.exists()]
    if not bams:
        return NascentIndex(False, None, {})
    t0 = time.time()
    raw: dict[tuple[str, str], list[int]] = defaultdict(list)
    total_reads = 0
    for bp in bams:
        with pysam.AlignmentFile(str(bp), "rb") as bam:
            bam_refs = set(bam.references)
            for ch in sorted(chrs):
                if ch not in bam_refs:
                    continue
                for r in bam.fetch(ch):
                    if r.is_unmapped or r.is_secondary or r.is_supplementary or r.mapping_quality < 1:
                        continue
                    if r.is_paired and not r.is_read1:
                        continue
                    is_minus = r.is_reverse
                    if reverse_strand:
                        is_minus = not is_minus
                    strand = "-" if is_minus else "+"
                    # Use 5'-end for GRO-cap and read midpoint (1-based) for PRO-seq
                    if assay == "grocap":
                        pos = r.reference_end if is_minus else (r.reference_start + 1)
                    else:
                        pos = (r.reference_start + r.reference_end) // 2 + 1
                    raw[(ch, strand)].append(pos)
                    total_reads += 1
    pos_by_cs: dict[tuple[str, str], list[int]] = {}
    for k, vals in raw.items():
        vals.sort()
        pos_by_cs[k] = vals
    print(f"[nascent:{assay}] indexed {total_reads:,} reads from {len(bams)} BAMs in {time.time()-t0:.1f}s", flush=True)
    return NascentIndex(True, assay, pos_by_cs)


def count_nascent_reads(
    chrom: str,
    strand: str,
    start: int,
    end: int,
    tss: int,
    nidx: NascentIndex,
) -> int:
    if not nidx.available:
        return 0
    if nidx.assay == "grocap":
        lo, hi = tss - 250, tss + 250
    else:
        if strand == "+":
            lo, hi = start - 250, end
        elif strand == "-":
            lo, hi = start, end + 250
        else:
            lo, hi = start - 250, end + 250

    strands = (strand,) if strand in ("+", "-") else ("+", "-")
    cnt = 0
    for st in strands:
        arr = nidx.pos_by_cs.get((chrom, st))
        if arr:
            i0 = bisect.bisect_left(arr, lo)
            i1 = bisect.bisect_right(arr, hi)
            cnt += i1 - i0
    return cnt


class GenomeCache:
    """Fast per-chromosome in-memory FASTA cache."""

    def __init__(self, fasta_path: Path):
        self._fa = pysam.FastaFile(str(fasta_path))
        self._seqs: dict[str, str] = {}

    def get_chrom(self, chrom: str) -> str:
        seq = self._seqs.get(chrom)
        if seq is None:
            seq = self._fa.fetch(chrom).upper()
            self._seqs[chrom] = seq
        return seq

    def clear_except(self, keep: set[str]) -> None:
        for k in list(self._seqs.keys()):
            if k not in keep:
                del self._seqs[k]

    def close(self) -> None:
        self._fa.close()


# ---------------------------------------------------------------------------
# Data Structures for Annotated Novel Transcripts & Loci
# ---------------------------------------------------------------------------

@dataclass
class NovelTxEval:
    tx: Transcript
    class_code: str  # u, x, i
    is_me: bool
    n_exons: int
    spliced_len: int
    pb_exact: bool
    pb_junc: bool
    pb_locus: bool
    tss_dist: int | None
    tss_50: bool
    tss_100: bool
    tes_dist: int | None
    tes_50: bool
    tes_100: bool
    has_pas: bool
    is_atract: bool
    n_introns: int
    n_canonical_introns: int
    n_rev_canonical_introns: int
    all_canonical_splice: bool
    is_strand_flip_splice: bool
    longest_orf_nt: int
    has_orf_300nt: bool
    nascent_reads: int
    nascent_pol2: bool


@dataclass
class NovelLocus:
    cohort: str
    tool: str
    family: str
    locus_id: str
    chrom: str
    start: int
    end: int
    strand: str
    class_code: str  # priority x > i > u
    is_me: bool
    n_transcripts: int
    rep_tx: NovelTxEval
    all_txs: list[NovelTxEval]
    # Locus-level merged exon intervals (1-based closed sorted disjoint)
    merged_exons: tuple[tuple[int, int], ...]
    # Locus-level evidence flags
    pb_exact: bool
    pb_junc: bool
    pb_locus: bool
    tss_dist: int | None
    tss_50: bool
    tss_100: bool
    tes_dist: int | None
    tes_50: bool
    tes_100: bool
    has_pas: bool
    is_atract: bool
    all_canonical_splice: bool
    is_strand_flip_splice: bool
    longest_orf_nt: int
    has_orf_300nt: bool
    nascent_reads: int
    nascent_pol2: bool
    n_evidences: int  # Core 3-way: pb_locus + tss_50 + tes_50
    n_evidences_100: int  # pb_locus + tss_100 + tes_100
    n_evidences_4way: int  # Core 3-way + nascent_pol2
    # Filled during cross-assembler overlap step
    n_tools_supporting: int = 1
    supporting_families: str = ""
    is_unique: bool = True
    is_unique_strict_all: bool = True  # No other family even has a SE fragment overlapping any exon
    ic_n_tools_supporting: int = 0
    ic_is_unique: bool = False


def evaluate_novel_tx(
    tx: Transcript,
    cls: str,
    lr_idx: LongReadIndex,
    cap_peaks: dict[tuple[str, str], tuple[list[int], list[int]]],
    polya_peaks: dict[tuple[str, str], tuple[list[int], list[int]]],
    nasc_idx: NascentIndex,
    genome: GenomeCache,
    nascent_min_reads: int = 5,
) -> NovelTxEval:
    ch = tx.chrom
    st = tx.strand
    is_me = tx.is_multi_exon
    n_exons = len(tx.exons)
    spliced_len = sum(b - a + 1 for a, b in tx.exons)

    # Long-read confirmation
    pb_exact = False
    pb_junc = False
    pb_locus = False
    if lr_idx.available:
        if is_me:
            ic = tx.intron_chain
            if st in ("+", "-"):
                pb_exact = (ch, st, ic) in lr_idx.chains
                pb_junc = any((ch, st, iv) in lr_idx.junctions for iv in ic)
            else:
                pb_exact = (ch, ic) in lr_idx.chains_unstranded
                pb_junc = any((ch, iv) in lr_idx.junctions_unstranded for iv in ic)
        # Locus exon overlap
        strands_lr = (st, ".") if st in ("+", "-") else ("+", "-", ".")
        for lr_st in strands_lr:
            ms, me = lr_idx.exons_merged.get((ch, lr_st), ([], []))
            if ms:
                for a, b in tx.exons:
                    if _interval_overlaps_merged(a, b, ms, me):
                        pb_locus = True
                        break
            if pb_locus:
                break

    # 5' CAGE/PRO-cap
    tss_dist = query_peak_dist(ch, st, tx.tss, cap_peaks) if cap_peaks else None
    tss_50 = (tss_dist is not None) and (tss_dist <= 50)
    tss_100 = (tss_dist is not None) and (tss_dist <= 100)

    # 3' PolyASite 2.0
    tes_dist = query_peak_dist(ch, st, tx.tes, polya_peaks) if polya_peaks else None
    tes_50 = (tes_dist is not None) and (tes_dist <= 50)
    tes_100 = (tes_dist is not None) and (tes_dist <= 100)

    # Sequence-based features: PAS, A-tract, canonical splice sites, ORF
    cseq = genome.get_chrom(ch)
    clen = len(cseq)
    has_pas = False
    is_atract = False
    if st in ("+", "-"):
        tes = tx.tes
        if st == "+":
            up_s, up_e = max(0, tes - 41), max(0, tes - 10)
            dn_s, dn_e = min(clen, tes), min(clen, tes + 20)
            up = cseq[up_s:up_e]
            dn = cseq[dn_s:dn_e]
        else:
            up_s, up_e = min(clen, tes + 9), min(clen, tes + 40)
            dn_s, dn_e = max(0, tes - 21), max(0, tes - 1)
            up = revcomp(cseq[up_s:up_e])
            dn = revcomp(cseq[dn_s:dn_e])
        has_pas = ("AATAAA" in up) or ("ATTAAA" in up)
        is_atract = (dn.count("A") >= 12) or ("AAAAAA" in dn)

    n_introns = 0
    n_canon = 0
    n_rev_canon = 0
    if is_me:
        for i in range(n_exons - 1):
            int_s0 = tx.exons[i][1]  # 0-based start of intron (exon_end is 1-based closed -> 0-based next base)
            int_e0 = tx.exons[i + 1][0] - 1  # 0-based exclusive end of intron
            if int_e0 - int_s0 >= 4 and int_s0 >= 0 and int_e0 <= clen:
                n_introns += 1
                left2 = cseq[int_s0 : int_s0 + 2]
                right2 = cseq[int_e0 - 2 : int_e0]
                if st == "+":
                    motif = (left2, right2)
                    if motif in CANONICAL_SPLICE_MOTIFS:
                        n_canon += 1
                    elif motif in REV_CANONICAL_SPLICE_MOTIFS:
                        n_rev_canon += 1
                elif st == "-":
                    motif = (revcomp(right2), revcomp(left2))
                    if motif in CANONICAL_SPLICE_MOTIFS:
                        n_canon += 1
                    elif motif in REV_CANONICAL_SPLICE_MOTIFS:
                        n_rev_canon += 1
                else:
                    if (left2, right2) in CANONICAL_SPLICE_MOTIFS or (revcomp(right2), revcomp(left2)) in CANONICAL_SPLICE_MOTIFS:
                        n_canon += 1
    all_canon = is_me and (n_introns > 0) and (n_canon == n_introns)
    is_strand_flip = is_me and (st in ("+", "-")) and (n_introns > 0) and (n_canon == 0) and (n_rev_canon > 0)

    # ORF calculation (only for transcripts >= 300 nt to save time on tiny SE fragments)
    orf_nt = 0
    if spliced_len >= 300:
        parts = [cseq[max(0, a - 1) : min(clen, b)] for a, b in tx.exons]
        spliced_seq = "".join(parts)
        if st == "-":
            spliced_seq = revcomp(spliced_seq)
        orf_nt = longest_canonical_orf_nt(spliced_seq)
    has_orf = orf_nt >= 300

    # Nascent Pol II
    nasc_reads = count_nascent_reads(ch, st, tx.start, tx.end, tx.tss, nasc_idx) if nasc_idx.available else 0
    nasc_pol2 = nasc_reads >= nascent_min_reads

    return NovelTxEval(
        tx=tx,
        class_code=cls,
        is_me=is_me,
        n_exons=n_exons,
        spliced_len=spliced_len,
        pb_exact=pb_exact,
        pb_junc=pb_junc,
        pb_locus=pb_locus,
        tss_dist=tss_dist,
        tss_50=tss_50,
        tss_100=tss_100,
        tes_dist=tes_dist,
        tes_50=tes_50,
        tes_100=tes_100,
        has_pas=has_pas,
        is_atract=is_atract,
        n_introns=n_introns,
        n_canonical_introns=n_canon,
        n_rev_canonical_introns=n_rev_canon,
        all_canonical_splice=all_canon,
        is_strand_flip_splice=is_strand_flip,
        longest_orf_nt=orf_nt,
        has_orf_300nt=has_orf,
        nascent_reads=nasc_reads,
        nascent_pol2=nasc_pol2,
    )


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def cluster_txs_into_loci(
    cohort: str,
    tool: str,
    novel_txs: list[NovelTxEval],
    nasc_idx: NascentIndex,
    nascent_min_reads: int = 5,
) -> list[NovelLocus]:
    """Cluster novel transcripts into strand-specific exon-overlap connected components."""
    if not novel_txs:
        return []
    n = len(novel_txs)
    uf = UnionFind(n)
    by_cs: dict[tuple[str, str], list[tuple[int, int, int]]] = defaultdict(list)
    for i, nt in enumerate(novel_txs):
        k = (nt.tx.chrom, nt.tx.strand)
        for a, b in nt.tx.exons:
            by_cs[k].append((a, b, i))

    for _, exs in by_cs.items():
        exs.sort()
        cur_max = -1
        cur_idx = -1
        for a, b, idx in exs:
            if cur_idx != -1 and a <= cur_max:
                uf.union(cur_idx, idx)
                if b > cur_max:
                    cur_max = b
            else:
                cur_max = b
                cur_idx = idx

    groups: dict[int, list[NovelTxEval]] = defaultdict(list)
    for i, nt in enumerate(novel_txs):
        groups[uf.find(i)].append(nt)

    fam = TOOL_FAMILY[tool]
    loci: list[NovelLocus] = []
    # Sort clusters deterministically by (chrom, start, end, strand)
    ordered_groups = sorted(
        groups.values(),
        key=lambda g: (g[0].tx.chrom, min(x.tx.start for x in g), max(x.tx.end for x in g), g[0].tx.strand),
    )

    for li, grp in enumerate(ordered_groups, start=1):
        me_txs = [x for x in grp if x.is_me]
        is_me = len(me_txs) > 0
        pool = me_txs if is_me else grp
        rep = max(pool, key=lambda x: (x.tx.score, x.spliced_len, x.n_exons, x.tx.transcript_id))

        cls_set = {x.class_code for x in grp}
        if "x" in cls_set:
            cls = "x"
        elif "i" in cls_set:
            cls = "i"
        else:
            cls = "u"

        chrom = rep.tx.chrom
        strand = rep.tx.strand
        start = min(x.tx.start for x in grp)
        end = max(x.tx.end for x in grp)
        raw_ex = [(a, b) for x in grp for a, b in x.tx.exons]
        ms, me = _merge_intervals(raw_ex)
        merged_exons = tuple(zip(ms, me))

        # Locus-level long-read confirmation (any transcript in locus confirmed)
        pb_exact = any(x.pb_exact for x in me_txs) if is_me else False
        pb_junc = any(x.pb_junc for x in me_txs) if is_me else False
        pb_locus = any(x.pb_locus for x in grp)

        # Representative transcript boundaries for TSS / TES / PAS / A-tract / splice / ORF
        # (prevents multi-isoform inflation from gaming promoter/TES precision)
        tss_dist = rep.tss_dist
        tss_50 = rep.tss_50
        tss_100 = rep.tss_100
        tes_dist = rep.tes_dist
        tes_50 = rep.tes_50
        tes_100 = rep.tes_100
        has_pas = rep.has_pas
        is_atract = rep.is_atract
        all_canon = rep.all_canonical_splice
        is_strand_flip = rep.is_strand_flip_splice
        longest_orf = max(x.longest_orf_nt for x in pool)
        has_orf = longest_orf >= 300

        # Nascent Pol II across locus span / rep TSS (reuse rep_tx count for 1-tx loci!)
        if nasc_idx.available:
            if len(grp) == 1:
                nasc_reads = rep.nascent_reads
                nasc_pol2 = rep.nascent_pol2
            else:
                nasc_reads = count_nascent_reads(chrom, strand, start, end, rep.tx.tss, nasc_idx)
                nasc_pol2 = nasc_reads >= nascent_min_reads
        else:
            nasc_reads = 0
            nasc_pol2 = False

        n_ev = int(pb_locus) + int(tss_50) + int(tes_50)
        n_ev_100 = int(pb_locus) + int(tss_100) + int(tes_100)
        n_ev_4 = n_ev + int(nasc_pol2)

        loci.append(
            NovelLocus(
                cohort=cohort,
                tool=tool,
                family=fam,
                locus_id=f"{cohort}_{tool}_L{li:06d}",
                chrom=chrom,
                start=start,
                end=end,
                strand=strand,
                class_code=cls,
                is_me=is_me,
                n_transcripts=len(grp),
                rep_tx=rep,
                all_txs=grp,
                merged_exons=merged_exons,
                pb_exact=pb_exact,
                pb_junc=pb_junc,
                pb_locus=pb_locus,
                tss_dist=tss_dist,
                tss_50=tss_50,
                tss_100=tss_100,
                tes_dist=tes_dist,
                tes_50=tes_50,
                tes_100=tes_100,
                has_pas=has_pas,
                is_atract=is_atract,
                all_canonical_splice=all_canon,
                is_strand_flip_splice=is_strand_flip,
                longest_orf_nt=longest_orf,
                has_orf_300nt=has_orf,
                nascent_reads=nasc_reads,
                nascent_pol2=nasc_pol2,
                n_evidences=n_ev,
                n_evidences_100=n_ev_100,
                n_evidences_4way=n_ev_4,
            )
        )
    return loci


# ---------------------------------------------------------------------------
# Summary Metric Aggregation Helpers
# ---------------------------------------------------------------------------

def pct(num: int, den: int) -> float | None:
    if den <= 0:
        return None
    return round(num / den * 100.0, 2)


def summarize_loci_metrics(
    loci: list[NovelLocus],
    has_lr: bool,
    has_cap: bool,
    has_polya: bool,
    has_nascent: bool,
) -> dict[str, Any]:
    n = len(loci)
    if n == 0:
        return {"n_loci": 0}
    n_me = sum(1 for x in loci if x.is_me)
    n_stranded = sum(1 for x in loci if x.strand in ("+", "-"))
    n_mod = int(has_lr) + int(has_cap) + int(has_polya)

    out: dict[str, Any] = {
        "n_loci": n,
        "n_tx": sum(x.n_transcripts for x in loci),
        "n_stranded": n_stranded,
        "n_u": sum(1 for x in loci if x.class_code == "u"),
        "n_x": sum(1 for x in loci if x.class_code == "x"),
        "n_i": sum(1 for x in loci if x.class_code == "i"),
        "n_modalities_core": n_mod,
        # Long-read
        "pb_exact_n": sum(1 for x in loci if x.pb_exact) if has_lr else None,
        "pb_exact_pct": pct(sum(1 for x in loci if x.pb_exact), n_me) if (has_lr and n_me > 0) else None,
        "pb_junc_n": sum(1 for x in loci if x.pb_junc) if has_lr else None,
        "pb_junc_pct": pct(sum(1 for x in loci if x.pb_junc), n_me) if (has_lr and n_me > 0) else None,
        "pb_locus_n": sum(1 for x in loci if x.pb_locus) if has_lr else None,
        "pb_locus_pct": pct(sum(1 for x in loci if x.pb_locus), n) if has_lr else None,
        # 5' CAGE/PRO-cap
        "tss_50_n": sum(1 for x in loci if x.tss_50) if has_cap else None,
        "tss_50_pct": pct(sum(1 for x in loci if x.tss_50), n) if has_cap else None,
        "tss_100_n": sum(1 for x in loci if x.tss_100) if has_cap else None,
        "tss_100_pct": pct(sum(1 for x in loci if x.tss_100), n) if has_cap else None,
        # 3' PolyASite 2.0 + PAS + A-tract
        "tes_50_n": sum(1 for x in loci if x.tes_50) if has_polya else None,
        "tes_50_pct": pct(sum(1 for x in loci if x.tes_50), n) if has_polya else None,
        "tes_100_n": sum(1 for x in loci if x.tes_100) if has_polya else None,
        "tes_100_pct": pct(sum(1 for x in loci if x.tes_100), n) if has_polya else None,
        "has_pas_n": sum(1 for x in loci if x.has_pas),
        "has_pas_pct": pct(sum(1 for x in loci if x.has_pas), n_stranded) if n_stranded > 0 else None,
        "is_atract_n": sum(1 for x in loci if x.is_atract),
        "is_atract_pct": pct(sum(1 for x in loci if x.is_atract), n_stranded) if n_stranded > 0 else None,
        # Canonical splice & strand-flip & ORF
        "all_canon_splice_n": sum(1 for x in loci if x.all_canonical_splice) if n_me > 0 else None,
        "all_canon_splice_pct": pct(sum(1 for x in loci if x.all_canonical_splice), n_me) if n_me > 0 else None,
        "strand_flip_splice_n": sum(1 for x in loci if x.is_strand_flip_splice) if n_me > 0 else None,
        "strand_flip_splice_pct": pct(sum(1 for x in loci if x.is_strand_flip_splice), n_me) if n_me > 0 else None,
        "orf_300nt_n": sum(1 for x in loci if x.has_orf_300nt),
        "orf_300nt_pct": pct(sum(1 for x in loci if x.has_orf_300nt), n),
        # Nascent Pol II
        "nascent_pol2_n": sum(1 for x in loci if x.nascent_pol2) if has_nascent else None,
        "nascent_pol2_pct": pct(sum(1 for x in loci if x.nascent_pol2), n) if has_nascent else None,
        # Composite core 3-way (pb_locus + tss_50 + tes_50)
        "ev_ge1_n": sum(1 for x in loci if x.n_evidences >= 1),
        "ev_ge1_pct": pct(sum(1 for x in loci if x.n_evidences >= 1), n),
        "ev_ge2_n": sum(1 for x in loci if x.n_evidences >= 2) if n_mod >= 2 else None,
        "ev_ge2_pct": pct(sum(1 for x in loci if x.n_evidences >= 2), n) if n_mod >= 2 else None,
        "ev_ge3_n": sum(1 for x in loci if x.n_evidences >= 3) if n_mod >= 3 else None,
        "ev_ge3_pct": pct(sum(1 for x in loci if x.n_evidences >= 3), n) if n_mod >= 3 else None,
        # Composite core 3-way +/-100 bp
        "ev100_ge1_pct": pct(sum(1 for x in loci if x.n_evidences_100 >= 1), n),
        "ev100_ge2_pct": pct(sum(1 for x in loci if x.n_evidences_100 >= 2), n) if n_mod >= 2 else None,
        "ev100_ge3_pct": pct(sum(1 for x in loci if x.n_evidences_100 >= 3), n) if n_mod >= 3 else None,
        # Composite 4-way (including nascent Pol II)
        "ev4_ge1_pct": pct(sum(1 for x in loci if x.n_evidences_4way >= 1), n) if has_nascent else None,
        "ev4_ge2_pct": pct(sum(1 for x in loci if x.n_evidences_4way >= 2), n) if has_nascent else None,
        "ev4_ge3_pct": pct(sum(1 for x in loci if x.n_evidences_4way >= 3), n) if has_nascent else None,
    }

    # Intron-level canonical splice rate across unique introns of ME transcripts in these loci
    if n_me > 0:
        tot_int = 0
        tot_can = 0
        for loc in loci:
            if loc.is_me:
                tot_int += loc.rep_tx.n_introns
                tot_can += loc.rep_tx.n_canonical_introns
        out["intron_canon_pct"] = pct(tot_can, tot_int)
    else:
        out["intron_canon_pct"] = None

    return out


# ---------------------------------------------------------------------------
# Cross-Assembler Overlap & Tool-Unique Engine
# ---------------------------------------------------------------------------

def build_exon_interval_index(loci: list[NovelLocus]) -> dict[tuple[str, str], tuple[list[int], list[int]]]:
    raw: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    for loc in loci:
        k = (loc.chrom, loc.strand)
        raw[k].extend(loc.merged_exons)
    return {k: _merge_intervals(v) for k, v in raw.items()}


def locus_overlaps_index(
    loc: NovelLocus,
    idx: dict[tuple[str, str], tuple[list[int], list[int]]],
    allow_dot_match: bool = False,
) -> bool:
    ch = loc.chrom
    st = loc.strand
    if st in ("+", "-"):
        strands = (st, ".") if allow_dot_match else (st,)
    else:
        strands = ("+", "-", ".") if allow_dot_match else (".",)
    for s_k in strands:
        ms, me = idx.get((ch, s_k), ([], []))
        if ms:
            for a, b in loc.merged_exons:
                if _interval_overlaps_merged(a, b, ms, me):
                    return True
    return False


def compute_pairwise_jaccard(
    tool_loci_map: dict[str, list[NovelLocus]],
    allow_dot_match: bool = False,
) -> dict[str, Any]:
    """
    Compute symmetric pairwise Jaccard & overlap counts across tools via unified
    exon-overlap connected components (for stranded loci, plus strand-tolerant '.' matching if enabled).
    """
    tools = list(tool_loci_map.keys())
    # Build per-tool exon interval indexes for fast asymmetric overlap counts AND unified clusters
    idx_by_tool = {t: build_exon_interval_index(loci) for t, loci in tool_loci_map.items()}

    # Unified clustering across all tools in tool_loci_map
    all_items: list[tuple[str, NovelLocus]] = []
    for t in tools:
        for loc in tool_loci_map[t]:
            all_items.append((t, loc))

    # For SE when allow_dot_match is True, cluster by chrom regardless of strand ONLY if a tool has '.'
    # Actually, to stay strictly strand-specific for + vs -, cluster (chrom, strand) for ME;
    # for pairwise Jaccard with '.' present (SE), compute symmetric overlap directly via intervals!
    pairwise: dict[str, dict[str, Any]] = {}
    if not allow_dot_match:
        n = len(all_items)
        uf = UnionFind(n)
        by_cs: dict[tuple[str, str], list[tuple[int, int, int]]] = defaultdict(list)
        for i, (_, loc) in enumerate(all_items):
            for a, b in loc.merged_exons:
                by_cs[(loc.chrom, loc.strand)].append((a, b, i))
        for _, exs in by_cs.items():
            exs.sort()
            cur_max = -1
            cur_idx = -1
            for a, b, idx in exs:
                if cur_idx != -1 and a <= cur_max:
                    uf.union(cur_idx, idx)
                    if b > cur_max:
                        cur_max = b
                else:
                    cur_max = b
                    cur_idx = idx
        clusters: dict[int, set[str]] = defaultdict(set)
        for i, (t, _) in enumerate(all_items):
            clusters[uf.find(i)].add(t)

        tool_counts = {t: sum(1 for ts in clusters.values() if t in ts) for t in tools}
        for i, t1 in enumerate(tools):
            for j in range(i, len(tools)):
                t2 = tools[j]
                ov = sum(1 for ts in clusters.values() if t1 in ts and t2 in ts)
                u = tool_counts[t1] + tool_counts[t2] - ov
                jac = round(ov / u, 4) if u > 0 else 0.0
                pairwise[f"{t1}__vs__{t2}"] = {
                    "tool_a": t1,
                    "tool_b": t2,
                    "n_a": tool_counts[t1],
                    "n_b": tool_counts[t2],
                    "overlap": ov,
                    "union": u,
                    "jaccard": jac,
                }
    else:
        for i, t1 in enumerate(tools):
            loci1 = tool_loci_map[t1]
            for j in range(i, len(tools)):
                t2 = tools[j]
                loci2 = tool_loci_map[t2]
                if t1 == t2:
                    pairwise[f"{t1}__vs__{t2}"] = {
                        "tool_a": t1, "tool_b": t2,
                        "n_a": len(loci1), "n_b": len(loci2),
                        "overlap": len(loci1), "union": len(loci1), "jaccard": 1.0 if loci1 else 0.0,
                    }
                    continue
                ov_1in2 = sum(1 for loc in loci1 if locus_overlaps_index(loc, idx_by_tool[t2], allow_dot_match=True))
                ov_2in1 = sum(1 for loc in loci2 if locus_overlaps_index(loc, idx_by_tool[t1], allow_dot_match=True))
                ov = min(ov_1in2, ov_2in1)
                u = len(loci1) + len(loci2) - ov
                jac = round(ov / u, 4) if u > 0 else 0.0
                pairwise[f"{t1}__vs__{t2}"] = {
                    "tool_a": t1, "tool_b": t2,
                    "n_a": len(loci1), "n_b": len(loci2),
                    "overlap": ov, "ov_a_in_b": ov_1in2, "ov_b_in_a": ov_2in1,
                    "union": u, "jaccard": jac,
                }
    return pairwise


def annotate_cross_assembler_support(
    loci_by_tool: dict[str, list[NovelLocus]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Annotate every locus in loci_by_tool with:
      - supporting_families / n_tools_supporting (among 5 assembler families: Confluence, StringTie3, Scallop2, PsiCLASS, Aletsch)
        * For ME loci: checks ME exon overlap across other families (strict strand-specific)
        * For SE loci: checks SE exon overlap across other families (allowing '.' to match + / -)
      - is_unique: True iff n_tools_supporting == 1
      - is_unique_strict_all: True iff NO other family has ANY (ME or SE) exon overlap at this locus
      - ic_n_tools_supporting / ic_is_unique: exact ME intron-chain family support
    Returns (me_pairwise_jaccard, se_pairwise_jaccard).
    """
    # Build family-level exon indexes for ME, SE, and ALL (ME+SE)
    fam_me_loci: dict[str, list[NovelLocus]] = defaultdict(list)
    fam_se_loci: dict[str, list[NovelLocus]] = defaultdict(list)
    fam_all_loci: dict[str, list[NovelLocus]] = defaultdict(list)
    fam_me_chains: dict[str, set[tuple[str, str, tuple[tuple[int, int], ...]]]] = defaultdict(set)
    fam_me_chains_u: dict[str, set[tuple[str, tuple[tuple[int, int], ...]]]] = defaultdict(set)

    for tool, loci in loci_by_tool.items():
        fam = TOOL_FAMILY[tool]
        for loc in loci:
            fam_all_loci[fam].append(loc)
            if loc.is_me:
                fam_me_loci[fam].append(loc)
                for nt in loc.all_txs:
                    if nt.is_me:
                        fam_me_chains[fam].add((nt.tx.chrom, nt.tx.strand, nt.tx.intron_chain))
                        fam_me_chains_u[fam].add((nt.tx.chrom, nt.tx.intron_chain))
            else:
                fam_se_loci[fam].append(loc)

    active_fams = [f for f in FAMILIES_ORDER if f in fam_all_loci or any(TOOL_FAMILY[t] == f for t in loci_by_tool)]
    fam_me_idx = {f: build_exon_interval_index(fam_me_loci[f]) for f in active_fams}
    fam_se_idx = {f: build_exon_interval_index(fam_se_loci[f]) for f in active_fams}
    fam_all_idx = {f: build_exon_interval_index(fam_all_loci[f]) for f in active_fams}

    for tool, loci in loci_by_tool.items():
        own_fam = TOOL_FAMILY[tool]
        for loc in loci:
            sup_fams: list[str] = [own_fam]
            sup_all_fams: list[str] = [own_fam]
            if loc.is_me:
                for f in active_fams:
                    if f == own_fam:
                        continue
                    # allow_dot_match=True matches '+' with {'+','.'}, '-' with {'-','.'}, and '.' with {'+','-','.'}
                    # so unstranded PsiCLASS ME loci properly overlap stranded assemblies without merging '+' and '-'!
                    if locus_overlaps_index(loc, fam_me_idx[f], allow_dot_match=True):
                        sup_fams.append(f)
                    if locus_overlaps_index(loc, fam_all_idx[f], allow_dot_match=True):
                        sup_all_fams.append(f)
                # Exact intron-chain family support (best across isoforms in locus)
                best_ic_fams = 1
                for nt in loc.all_txs:
                    if not nt.is_me:
                        continue
                    if nt.tx.strand in ("+", "-"):
                        ck = (nt.tx.chrom, nt.tx.strand, nt.tx.intron_chain)
                        ck_dot = (nt.tx.chrom, ".", nt.tx.intron_chain)
                        cnt = sum(1 for f in active_fams if (ck in fam_me_chains[f] or ck_dot in fam_me_chains[f]))
                    else:
                        ck_u = (nt.tx.chrom, nt.tx.intron_chain)
                        cnt = sum(1 for f in active_fams if ck_u in fam_me_chains_u[f])
                    if cnt > best_ic_fams:
                        best_ic_fams = cnt
                loc.ic_n_tools_supporting = best_ic_fams
                loc.ic_is_unique = best_ic_fams == 1
            else:
                for f in active_fams:
                    if f == own_fam:
                        continue
                    if locus_overlaps_index(loc, fam_se_idx[f], allow_dot_match=True):
                        sup_fams.append(f)
                    if locus_overlaps_index(loc, fam_all_idx[f], allow_dot_match=True):
                        sup_all_fams.append(f)
                loc.ic_n_tools_supporting = 0
                loc.ic_is_unique = False

            sup_fams_sorted = [f for f in FAMILIES_ORDER if f in sup_fams]
            loc.supporting_families = ",".join(sup_fams_sorted)
            loc.n_tools_supporting = len(sup_fams_sorted)
            loc.is_unique = len(sup_fams_sorted) == 1
            loc.is_unique_strict_all = len(sup_all_fams) == 1

    # Compute pairwise Jaccard matrices across all individual tools
    me_tool_map = {t: [x for x in loci if x.is_me] for t, loci in loci_by_tool.items()}
    se_tool_map = {t: [x for x in loci if not x.is_me] for t, loci in loci_by_tool.items()}
    has_dot_me = any(loc.strand == "." for loci in me_tool_map.values() for loc in loci)
    me_pw = compute_pairwise_jaccard(me_tool_map, allow_dot_match=has_dot_me)
    se_pw = compute_pairwise_jaccard(se_tool_map, allow_dot_match=True)

    # Also compute exact ME intron-chain pairwise Jaccard across tools
    me_ic_sets: dict[str, set[tuple[str, str, tuple[tuple[int, int], ...]]]] = {}
    for t, loci in me_tool_map.items():
        s: set[tuple[str, str, tuple[tuple[int, int], ...]]] = set()
        for loc in loci:
            for nt in loc.all_txs:
                if nt.is_me:
                    s.add((nt.tx.chrom, nt.tx.strand, nt.tx.intron_chain))
        me_ic_sets[t] = s
    tools = list(loci_by_tool.keys())
    me_ic_pw: dict[str, Any] = {}
    for i, t1 in enumerate(tools):
        for j in range(i, len(tools)):
            t2 = tools[j]
            ov = len(me_ic_sets[t1] & me_ic_sets[t2])
            un = len(me_ic_sets[t1] | me_ic_sets[t2])
            me_ic_pw[f"{t1}__vs__{t2}"] = {
                "tool_a": t1, "tool_b": t2,
                "n_a": len(me_ic_sets[t1]), "n_b": len(me_ic_sets[t2]),
                "overlap": ov, "union": un, "jaccard": round(ov / un, 4) if un > 0 else 0.0,
            }

    return {"me_locus_pairwise": me_pw, "me_ic_pairwise": me_ic_pw}, {"se_locus_pairwise": se_pw}


def build_consensus_clusters_summary(
    loci_by_tool: dict[str, list[NovelLocus]],
    has_lr: bool,
    has_cap: bool,
    has_polya: bool,
    has_nascent: bool,
    is_me: bool,
) -> tuple[list[dict[str, Any]], dict[int, list[NovelLocus]]]:
    """
    Build unified consensus clusters across the primary 5-family panel
    (Confluence_primary [joint else rna], stringtie_default, scallop2, psiclass, aletsch)
    to report exact counts & orthogonal validation rates for support = 1, 2, 3, 4, 5 and >=2 families!
    """
    primary_tools: list[str] = []
    if "confluence_joint" in loci_by_tool:
        primary_tools.append("confluence_joint")
    elif "confluence_rna" in loci_by_tool:
        primary_tools.append("confluence_rna")
    for t in ("stringtie_default", "scallop2", "psiclass", "aletsch"):
        if t in loci_by_tool:
            primary_tools.append(t)

    # Also build family union (so consensus includes both stringtie_default/total or confluence_joint/rna?
    # Using the 5 primary representatives gives clean 1..5 non-redundant panel counts!)
    items: list[tuple[str, NovelLocus]] = []
    for t in primary_tools:
        for loc in loci_by_tool[t]:
            if loc.is_me == is_me:
                items.append((TOOL_FAMILY[t], loc))
    if not items:
        return [], {}

    n = len(items)
    uf = UnionFind(n)
    if is_me:
        # Cluster stranded ('+', '-') strictly by (chrom, strand) first
        by_cs: dict[tuple[str, str], list[tuple[int, int, int]]] = defaultdict(list)
        dot_indices: list[int] = []
        for i, (_, loc) in enumerate(items):
            if loc.strand in ("+", "-"):
                for a, b in loc.merged_exons:
                    by_cs[(loc.chrom, loc.strand)].append((a, b, i))
            else:
                dot_indices.append(i)
        for _, exs in by_cs.items():
            exs.sort()
            cur_max = -1
            cur_idx = -1
            for a, b, idx in exs:
                if cur_idx != -1 and a <= cur_max:
                    uf.union(cur_idx, idx)
                    if b > cur_max:
                        cur_max = b
                else:
                    cur_max = b
                    cur_idx = idx
        # Snap unstranded ('.') ME loci (e.g. PsiCLASS) onto the single best-overlapping stranded cluster
        # without transitively bridging '+' and '-' clusters!
        if dot_indices:
            # Build sorted exon list per chrom for stranded items
            stranded_by_chr: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
            for (ch, _), exs in by_cs.items():
                stranded_by_chr[ch].extend(exs)
            stranded_starts: dict[str, list[int]] = {}
            for ch, exs in stranded_by_chr.items():
                exs.sort()
                stranded_starts[ch] = [x[0] for x in exs]
            # Also cluster dot items among themselves if unmatched
            dot_by_chr: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
            for i in dot_indices:
                loc = items[i][1]
                ch = loc.chrom
                sexs = stranded_by_chr.get(ch)
                best_root = -1
                best_ov = 0
                if sexs:
                    sstarts = stranded_starts[ch]
                    ov_by_root: Counter[int] = Counter()
                    for a, b in loc.merged_exons:
                        hi = bisect.bisect_right(sstarts, b)
                        # Scan backward from hi while intervals could overlap (cap window safely)
                        for j in range(hi - 1, max(-1, hi - 400), -1):
                            sa, sb, sidx = sexs[j]
                            if sb >= a:
                                ov = min(b, sb) - max(a, sa) + 1
                                if ov > 0:
                                    ov_by_root[uf.find(sidx)] += ov
                    if ov_by_root:
                        best_root, best_ov = ov_by_root.most_common(1)[0]
                if best_root != -1 and best_ov > 0:
                    uf.union(best_root, i)
                else:
                    for a, b in loc.merged_exons:
                        dot_by_chr[ch].append((a, b, i))
            for _, exs in dot_by_chr.items():
                exs.sort()
                cur_max = -1
                cur_idx = -1
                for a, b, idx in exs:
                    if cur_idx != -1 and a <= cur_max:
                        uf.union(cur_idx, idx)
                        if b > cur_max:
                            cur_max = b
                    else:
                        cur_max = b
                        cur_idx = idx
    else:
        # For SE, cluster by chrom (strand-tolerant so PsiCLASS '.' merges with overlapping + / - SE loci)
        by_c: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
        for i, (_, loc) in enumerate(items):
            for a, b in loc.merged_exons:
                by_c[loc.chrom].append((a, b, i))
        for _, exs in by_c.items():
            exs.sort()
            cur_max = -1
            cur_idx = -1
            for a, b, idx in exs:
                if cur_idx != -1 and a <= cur_max:
                    uf.union(cur_idx, idx)
                    if b > cur_max:
                        cur_max = b
                else:
                    cur_max = b
                    cur_idx = idx

    clusters: dict[int, list[tuple[str, NovelLocus]]] = defaultdict(list)
    for i, item in enumerate(items):
        clusters[uf.find(i)].append(item)

    # Representative locus per consensus cluster (for cluster-level validation)
    # Pick highest-evidence / longest representative? NO — to avoid cherry-picking, pick by deterministic
    # family priority or cluster-level OR for PacBio and best-scoring transcript for TSS/TES?
    # Better: evaluate each cluster using deterministic priority (most common class; cluster has pb_exact if any
    # member matches; for TSS/TES check whether median/any? Using deterministic Confluence->ST3->Scallop2->PsiCLASS->Aletsch
    # or max-score rep gives unbiased single-shot boundary check; actually checking ANY member for pb_locus/pb_junc/pb_exact
    # and the highest-n_exons/longest-spliced member for TSS/TES is tool-agnostic!).
    by_k: dict[int, list[NovelLocus]] = defaultdict(list)
    for grp in clusters.values():
        fams = {f for f, _ in grp}
        k = len(fams)
        # Tool-agnostic cluster representative: longest spliced_len, then most exons, then chrom/start
        rep_loc = max((loc for _, loc in grp), key=lambda l: (l.rep_tx.n_exons, l.rep_tx.spliced_len, -l.start))
        # Create a lightweight merged cluster locus reflecting cluster-level LR confirmation & rep boundaries
        c_pb_exact = any(loc.pb_exact for _, loc in grp)
        c_pb_junc = any(loc.pb_junc for _, loc in grp)
        c_pb_locus = any(loc.pb_locus for _, loc in grp)
        c_tss_50 = any(loc.tss_50 for _, loc in grp)
        c_tss_100 = any(loc.tss_100 for _, loc in grp)
        c_tes_50 = any(loc.tes_50 for _, loc in grp)
        c_tes_100 = any(loc.tes_100 for _, loc in grp)
        c_nasc = any(loc.nascent_pol2 for _, loc in grp)
        c_ev = int(c_pb_locus) + int(c_tss_50) + int(c_tes_50)
        c_ev100 = int(c_pb_locus) + int(c_tss_100) + int(c_tes_100)
        c_ev4 = c_ev + int(c_nasc)
        merged_loc = NovelLocus(
            cohort=rep_loc.cohort,
            tool=f"consensus_k{k}",
            family=f"consensus_k{k}",
            locus_id=rep_loc.locus_id,
            chrom=rep_loc.chrom,
            start=min(loc.start for _, loc in grp),
            end=max(loc.end for _, loc in grp),
            strand=rep_loc.strand,
            class_code=rep_loc.class_code,
            is_me=is_me,
            n_transcripts=sum(loc.n_transcripts for _, loc in grp),
            rep_tx=rep_loc.rep_tx,
            all_txs=rep_loc.all_txs,
            merged_exons=rep_loc.merged_exons,
            pb_exact=c_pb_exact,
            pb_junc=c_pb_junc,
            pb_locus=c_pb_locus,
            tss_dist=rep_loc.tss_dist,
            tss_50=c_tss_50,
            tss_100=c_tss_100,
            tes_dist=rep_loc.tes_dist,
            tes_50=c_tes_50,
            tes_100=c_tes_100,
            has_pas=rep_loc.has_pas,
            is_atract=rep_loc.is_atract,
            all_canonical_splice=rep_loc.all_canonical_splice,
            is_strand_flip_splice=rep_loc.is_strand_flip_splice,
            longest_orf_nt=max(loc.longest_orf_nt for _, loc in grp),
            has_orf_300nt=any(loc.has_orf_300nt for _, loc in grp),
            nascent_reads=max(loc.nascent_reads for _, loc in grp),
            nascent_pol2=c_nasc,
            n_evidences=c_ev,
            n_evidences_100=c_ev100,
            n_evidences_4way=c_ev4,
            n_tools_supporting=k,
        )
        by_k[k].append(merged_loc)

    rows: list[dict[str, Any]] = []
    max_k = len(primary_tools)
    for k in range(1, max_k + 1):
        kloci = by_k.get(k, [])
        m = summarize_loci_metrics(kloci, has_lr, has_cap, has_polya, has_nascent)
        m["subset"] = f"consensus_exact_{k}_of_{max_k}"
        m["n_tools_supporting"] = k
        m["is_me"] = is_me
        rows.append(m)

    ge2 = [loc for k in range(2, max_k + 1) for loc in by_k.get(k, [])]
    m2 = summarize_loci_metrics(ge2, has_lr, has_cap, has_polya, has_nascent)
    m2["subset"] = "consensus_ge2"
    m2["n_tools_supporting"] = -2
    m2["is_me"] = is_me
    rows.append(m2)
    return rows, dict(by_k)


# ---------------------------------------------------------------------------
# Cross-Cohort Reproducibility Engine
# ---------------------------------------------------------------------------

def compute_cross_cohort_repro(
    cohort_tool_loci: dict[str, dict[str, list[NovelLocus]]],
    cohort_list: list[str],
    panel_name: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    For each tool mode (Confluence_Primary, confluence_rna, stringtie_default, stringtie_total,
    scallop2, psiclass, aletsch) restricted to chr1,chr10,chrX, cluster its novel loci across
    cohort_list by strand-specific exon overlap (strand-tolerant '.' for SE) to measure
    independent multi-cohort reproducibility (>=2, >=3, >=5 cohorts) and per-cohort specificity.
    """
    eval_modes = [
        ("confluence_primary", lambda c: "confluence_joint" if "confluence_joint" in cohort_tool_loci.get(c, {}) else "confluence_rna"),
        ("confluence_rna", lambda c: "confluence_rna"),
        ("stringtie_default", lambda c: "stringtie_default"),
        ("stringtie_total", lambda c: "stringtie_total"),
        ("scallop2", lambda c: "scallop2"),
        ("psiclass", lambda c: "psiclass"),
        ("aletsch", lambda c: "aletsch"),
    ]
    test_chrs_set = set(TEST_CHRS)
    rows: list[dict[str, Any]] = []
    details: dict[str, Any] = {}

    for mode_name, tool_fn in eval_modes:
        for is_me in (True, False):
            strat = "ME" if is_me else "SE"
            items: list[tuple[str, NovelLocus]] = []
            cohorts_present: list[str] = []
            for cname in cohort_list:
                tname = tool_fn(cname)
                loci = cohort_tool_loci.get(cname, {}).get(tname)
                if loci is None:
                    continue
                cohorts_present.append(cname)
                for loc in loci:
                    if loc.is_me == is_me and loc.chrom in test_chrs_set:
                        items.append((cname, loc))
            if not items:
                continue

            n = len(items)
            uf = UnionFind(n)
            if is_me:
                by_key: dict[Any, list[tuple[int, int, int]]] = defaultdict(list)
                for i, (_, loc) in enumerate(items):
                    for a, b in loc.merged_exons:
                        by_key[(loc.chrom, loc.strand)].append((a, b, i))
            else:
                by_key = defaultdict(list)
                for i, (_, loc) in enumerate(items):
                    # Strand-specific for stranded tools, chrom-only for unstranded PsiCLASS
                    k = loc.chrom if loc.strand == "." else (loc.chrom, loc.strand)
                    for a, b in loc.merged_exons:
                        by_key[k].append((a, b, i))

            for _, exs in by_key.items():
                exs.sort()
                cur_max = -1
                cur_idx = -1
                for a, b, idx in exs:
                    if cur_idx != -1 and a <= cur_max:
                        uf.union(cur_idx, idx)
                        if b > cur_max:
                            cur_max = b
                    else:
                        cur_max = b
                        cur_idx = idx

            clusters: dict[int, list[tuple[str, NovelLocus]]] = defaultdict(list)
            for i, item in enumerate(items):
                clusters[uf.find(i)].append(item)

            n_clusters = len(clusters)
            cluster_ncoh: dict[int, int] = {cid: len({c for c, _ in grp}) for cid, grp in clusters.items()}
            c_ge2 = sum(1 for v in cluster_ncoh.values() if v >= 2)
            c_ge3 = sum(1 for v in cluster_ncoh.values() if v >= 3)
            c_ge5 = sum(1 for v in cluster_ncoh.values() if v >= 5)

            # Also locus-instance level (what % of a cohort's calls are reproduced in >=2 cohorts?)
            inst_ge2 = 0
            inst_ge3 = 0
            per_cohort_repro: dict[str, dict[str, Any]] = {}
            by_coh_tot: Counter[str] = Counter()
            by_coh_repro: Counter[str] = Counter()
            repro_ev_ge1 = 0
            repro_ev_ge2 = 0
            repro_n_ev2_elig = 0
            spec_ev_ge1 = 0
            spec_ev_ge2 = 0
            spec_n_ev2_elig = 0
            repro_tot = 0
            spec_tot = 0

            for cid, grp in clusters.items():
                nc = cluster_ncoh[cid]
                for cname, loc in grp:
                    by_coh_tot[cname] += 1
                    if nc >= 2:
                        inst_ge2 += 1
                        by_coh_repro[cname] += 1
                        repro_tot += 1
                        if loc.n_evidences >= 1:
                            repro_ev_ge1 += 1
                        if loc.n_evidences >= 2:
                            repro_ev_ge2 += 1
                        repro_n_ev2_elig += 1
                    else:
                        spec_tot += 1
                        if loc.n_evidences >= 1:
                            spec_ev_ge1 += 1
                        if loc.n_evidences >= 2:
                            spec_ev_ge2 += 1
                        spec_n_ev2_elig += 1
                    if nc >= 3:
                        inst_ge3 += 1

            for cname in cohorts_present:
                tot_c = by_coh_tot[cname]
                rep_c = by_coh_repro[cname]
                per_cohort_repro[cname] = {
                    "n_loci": tot_c,
                    "n_repro_ge2": rep_c,
                    "pct_repro_ge2": pct(rep_c, tot_c),
                    "pct_cohort_specific": pct(tot_c - rep_c, tot_c),
                }

            row = {
                "panel": panel_name,
                "n_cohorts_evaluated": len(cohorts_present),
                "tool": mode_name,
                "stratum": strat,
                "total_locus_instances": n,
                "unique_merged_loci": n_clusters,
                "merged_ge2_cohorts_n": c_ge2,
                "merged_ge2_cohorts_pct": pct(c_ge2, n_clusters),
                "merged_ge3_cohorts_n": c_ge3,
                "merged_ge3_cohorts_pct": pct(c_ge3, n_clusters),
                "merged_ge5_cohorts_n": c_ge5,
                "merged_ge5_cohorts_pct": pct(c_ge5, n_clusters),
                "instance_repro_ge2_pct": pct(inst_ge2, n),
                "instance_repro_ge3_pct": pct(inst_ge3, n),
                "repro_ge2_ev_ge1_pct": pct(repro_ev_ge1, repro_tot),
                "spec_1coh_ev_ge1_pct": pct(spec_ev_ge1, spec_tot),
                "testis_n_loci": per_cohort_repro.get("testis_test_chrs", {}).get("n_loci"),
                "testis_specific_pct": per_cohort_repro.get("testis_test_chrs", {}).get("pct_cohort_specific"),
                "brain_n_loci": per_cohort_repro.get("brain_cortex_test_chrs", {}).get("n_loci"),
                "brain_specific_pct": per_cohort_repro.get("brain_cortex_test_chrs", {}).get("pct_cohort_specific"),
            }
            rows.append(row)
            details[f"{panel_name}__{mode_name}__{strat}"] = {
                "summary": row,
                "per_cohort": per_cohort_repro,
            }
    return rows, details


# ---------------------------------------------------------------------------
# Candidate Loci TSV Export (for @novalgene-bio)
# ---------------------------------------------------------------------------

CANDIDATE_TSV_COLS = [
    "cohort",
    "tool",
    "locus_id",
    "chrom",
    "start",
    "end",
    "strand",
    "class_code",
    "is_me",
    "n_exons",
    "spliced_len",
    "introns",
    "is_unique",
    "n_tools_supporting",
    "pb_exact",
    "pb_junc",
    "pb_locus",
    "tss_50",
    "tes_50",
    "has_pas",
    "is_atract",
    "n_evidences",
    "score_or_tpm",
    # Extra high-value columns for @novalgene-bio (exact exons, strict uniqueness, extra evidence)
    "exons",
    "supporting_families",
    "is_unique_strict_all",
    "ic_is_unique",
    "ic_n_tools_supporting",
    "n_transcripts",
    "rep_transcript_id",
    "tss_dist_bp",
    "tes_dist_bp",
    "tss_100",
    "tes_100",
    "all_canonical_splice",
    "is_strand_flip_splice",
    "longest_orf_nt",
    "has_orf_300nt",
    "nascent_reads",
    "nascent_pol2",
    "n_evidences_4way",
    "se_sample_weight",
]


def locus_to_tsv_row(loc: NovelLocus, se_sample_weight: float = 1.0) -> list[Any]:
    rep = loc.rep_tx
    if rep.is_me:
        introns_str = ";".join(f"{a + 1}-{b - 1}" for a, b in rep.tx.intron_chain)
    else:
        introns_str = "."
    exons_str = ";".join(f"{a}-{b}" for a, b in rep.tx.exons)
    return [
        loc.cohort,
        loc.tool,
        loc.locus_id,
        loc.chrom,
        loc.start,
        loc.end,
        loc.strand,
        loc.class_code,
        int(loc.is_me),
        rep.n_exons,
        rep.spliced_len,
        introns_str,
        int(loc.is_unique),
        loc.n_tools_supporting,
        int(loc.pb_exact),
        int(loc.pb_junc),
        int(loc.pb_locus),
        int(loc.tss_50),
        int(loc.tes_50),
        int(loc.has_pas),
        int(loc.is_atract),
        loc.n_evidences,
        round(rep.tx.score, 4),
        exons_str,
        loc.supporting_families,
        int(loc.is_unique_strict_all),
        int(loc.ic_is_unique),
        loc.ic_n_tools_supporting,
        loc.n_transcripts,
        rep.tx.transcript_id,
        "" if loc.tss_dist is None else loc.tss_dist,
        "" if loc.tes_dist is None else loc.tes_dist,
        int(loc.tss_100),
        int(loc.tes_100),
        int(loc.all_canonical_splice),
        int(loc.is_strand_flip_splice),
        loc.longest_orf_nt,
        int(loc.has_orf_300nt),
        loc.nascent_reads,
        int(loc.nascent_pol2),
        loc.n_evidences_4way,
        round(se_sample_weight, 4),
    ]


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate de novo GENCODE-unannotated genes across Confluence and SOTA assemblers.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--cohorts", nargs="*", default=None, help="Optional subset of cohorts to run")
    parser.add_argument("--se-cap-bio", type=int, default=5000, help="Deterministic uniform cap for SE loci per (cohort, tool) in bio TSV (only affects PsiCLASS/Aletsch SE flooding; full unsampled .tsv.gz always written)")
    args = parser.parse_args()

    t_start = time.time()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = build_cohort_specs()
    cohort_names = args.cohorts if args.cohorts else list(specs.keys())

    # Cache GENCODE & PolyASite indexes for test_chrs vs full genome
    gencode_cache: dict[tuple[str, ...], GencodeRefIndex] = {}
    polya_cache: dict[tuple[str, ...], dict[tuple[str, str], tuple[list[int], list[int]]]] = {}

    def get_gencode(chrs: set[str]) -> GencodeRefIndex:
        key = tuple(sorted(chrs))
        if key not in gencode_cache:
            gencode_cache[key] = build_gencode_index(GENCODE_GTF, chrs)
        return gencode_cache[key]

    def get_polya(chrs: set[str]) -> dict[tuple[str, str], tuple[list[int], list[int]]]:
        key = tuple(sorted(chrs))
        if key not in polya_cache:
            t0 = time.time()
            polya_cache[key] = load_peak_intervals(POLYASITE_BED, chrs=chrs, use_polyasite_rep=True)
            print(f"[polyasite] loaded on {len(chrs)} chrs in {time.time()-t0:.1f}s", flush=True)
        return polya_cache[key]

    genome = GenomeCache(GENOME_FASTA)

    per_cohort_rows: list[dict[str, Any]] = []
    per_cohort_json: dict[str, Any] = {}
    overlap_rows: list[dict[str, Any]] = []
    overlap_json: dict[str, Any] = {}
    cohort_tool_loci: dict[str, dict[str, list[NovelLocus]]] = {}
    cohort_consensus_by_k: dict[str, dict[str, dict[int, list[NovelLocus]]]] = {}
    cohort_meta: dict[str, dict[str, Any]] = {}

    # Write to .tmp and atomically os.replace() so concurrent readers (@novalgene-bio) never see partial files
    bio_tsv_path = out_dir / "denovo_candidate_loci_for_bio.tsv"
    full_tsv_gz_path = out_dir / "denovo_candidate_loci_full.tsv.gz"
    bio_tmp_path = out_dir / ".denovo_candidate_loci_for_bio.tsv.tmp"
    full_tmp_path = out_dir / ".denovo_candidate_loci_full.tsv.gz.tmp"
    rng = random.Random(42)

    bio_rows_written = 0
    full_rows_written = 0

    with bio_tmp_path.open("w", newline="") as f_bio, gzip.open(full_tmp_path, "wt", compresslevel=1, newline="") as f_full:
        w_bio = csv.writer(f_bio, delimiter="\t")
        w_full = csv.writer(f_full, delimiter="\t")
        w_bio.writerow(CANDIDATE_TSV_COLS)
        w_full.writerow(CANDIDATE_TSV_COLS)

        for cname in cohort_names:
            spec = specs[cname]
            c_t0 = time.time()
            chrs: set[str] = spec["chrs"]
            rdir: Path = spec["results_dir"]
            print(f"\n==================== {cname} ({spec['label']}, {len(chrs)} chrs) ====================", flush=True)

            gidx = get_gencode(chrs)
            polya_peaks = get_polya(chrs)
            lr_idx = build_long_read_index(spec["pacbio_gtfs"], spec["lr_bams"], chrs, spec["lr_type"])
            cap_peaks = merge_peak_beds(spec["cap_beds"], chrs) if spec["cap_beds"] else {}
            nasc_idx = build_nascent_index(
                spec["nascent_bams"], chrs, spec["nascent_assay"], spec["nascent_reverse"]
            )

            has_lr = lr_idx.available
            has_cap = bool(cap_peaks)
            has_polya = bool(polya_peaks)
            has_nascent = nasc_idx.available
            cohort_meta[cname] = {
                "label": spec["label"],
                "group": spec["group"],
                "n_chrs": len(chrs),
                "has_lr": has_lr,
                "lr_type": spec["lr_type"],
                "has_cap": has_cap,
                "cap_type": spec["cap_type"],
                "has_polya": has_polya,
                "has_nascent": has_nascent,
                "nascent_assay": spec["nascent_assay"],
            }

            loci_by_tool: dict[str, list[NovelLocus]] = {}
            tool_tx_counts: dict[str, dict[str, int]] = {}
            tool_tx_evals: dict[str, list[NovelTxEval]] = {}

            for tool in TOOLS_ORDER:
                tdir = rdir / tool
                gtf = tdir / ("confluence.gtf" if tool.startswith("confluence") else "assembly.gtf")
                if not gtf.exists():
                    continue
                meta = load_run_meta(tdir)
                if meta and meta.get("exit_code", 0) != 0:
                    print(f"  [skip] {tool}: exit_code={meta.get('exit_code')}", flush=True)
                    continue

                txs = parse_gtf_transcripts(gtf, chrs=chrs)
                _attach_sample_gtf_scores(gtf, txs, chrs=chrs)

                cls_counts: Counter[str] = Counter()
                novel_evals: list[NovelTxEval] = []

                for tx in txs:
                    cls = classify_tx_vs_gencode(tx, gidx)
                    strat = "ME" if tx.is_multi_exon else "SE"
                    cls_counts[f"{cls}_{strat}"] += 1
                    cls_counts[cls] += 1
                    cls_counts[f"total_{strat}"] += 1
                    if cls in ("u", "x", "i"):
                        ev = evaluate_novel_tx(tx, cls, lr_idx, cap_peaks, polya_peaks, nasc_idx, genome)
                        novel_evals.append(ev)

                loci = cluster_txs_into_loci(cname, tool, novel_evals, nasc_idx)
                loci_by_tool[tool] = loci
                tool_tx_counts[tool] = dict(cls_counts)
                tool_tx_evals[tool] = novel_evals

                me_loci = [x for x in loci if x.is_me]
                se_loci = [x for x in loci if not x.is_me]
                me_pb = pct(sum(1 for x in me_loci if x.pb_locus), len(me_loci)) if has_lr else None
                me_tss = pct(sum(1 for x in me_loci if x.tss_50), len(me_loci)) if has_cap else None
                me_tes = pct(sum(1 for x in me_loci if x.tes_50), len(me_loci))
                print(
                    f"  {tool:18s}: total_tx={len(txs):6d} | ME_loci={len(me_loci):4d} "
                    f"(u={sum(x.class_code=='u' for x in me_loci):3d} x={sum(x.class_code=='x' for x in me_loci):3d} i={sum(x.class_code=='i' for x in me_loci):3d}) "
                    f"PB={me_pb} TSS50={me_tss} TES50={me_tes} | SE_loci={len(se_loci):6d}",
                    flush=True,
                )

            # Cross-assembler overlap & uniqueness annotation
            me_pw_dict, se_pw_dict = annotate_cross_assembler_support(loci_by_tool)
            cohort_tool_loci[cname] = loci_by_tool

            # Stream candidate loci to bio TSV and full TSV.GZ immediately
            for tool, loci in loci_by_tool.items():
                me_loci = [x for x in loci if x.is_me]
                se_loci = [x for x in loci if not x.is_me]

                for loc in me_loci:
                    row_vals = locus_to_tsv_row(loc, se_sample_weight=1.0)
                    w_bio.writerow(row_vals)
                    w_full.writerow(row_vals)
                    bio_rows_written += 1
                    full_rows_written += 1

                # Always write 100% of SE loci to full TSV.GZ
                for loc in se_loci:
                    w_full.writerow(locus_to_tsv_row(loc, se_sample_weight=1.0))
                    full_rows_written += 1

                # For bio TSV: keep 100% of SE loci if <= se_cap_bio (covers 100% of Confluence/ST3/Scallop2),
                # else deterministic uniform random sample of size se_cap_bio with exact sampling weight
                if len(se_loci) <= args.se_cap_bio:
                    for loc in se_loci:
                        w_bio.writerow(locus_to_tsv_row(loc, se_sample_weight=1.0))
                        bio_rows_written += 1
                else:
                    wgt = len(se_loci) / float(args.se_cap_bio)
                    sampled = rng.sample(se_loci, args.se_cap_bio)
                    for loc in sampled:
                        w_bio.writerow(locus_to_tsv_row(loc, se_sample_weight=wgt))
                        bio_rows_written += 1

            f_bio.flush()

            # Build per-cohort summary rows (stratified by ME vs SE and class: all, u, x, i)
            cohort_tools_json: dict[str, Any] = {}
            for tool, loci in loci_by_tool.items():
                tc = tool_tx_counts[tool]
                tx_evs = tool_tx_evals[tool]
                total_tx = tc.get("total_ME", 0) + tc.get("total_SE", 0)

                # Transcript-level novel stats (ME and SE)
                tx_me = [e for e in tx_evs if e.is_me]
                tx_se = [e for e in tx_evs if not e.is_me]
                tx_introns_tot = sum(e.n_introns for e in tx_me)
                tx_introns_can = sum(e.n_canonical_introns for e in tx_me)

                cohort_tools_json[tool] = {
                    "transcript_counts": {
                        "total": total_tx,
                        "total_ME": tc.get("total_ME", 0),
                        "total_SE": tc.get("total_SE", 0),
                        "annotated_exact": tc.get("annotated_exact", 0),
                        "annotated_exact_ME": tc.get("annotated_exact_ME", 0),
                        "annotated_exact_SE": tc.get("annotated_exact_SE", 0),
                        "annotated_novel_isoform": tc.get("annotated_novel_isoform", 0),
                        "annotated_novel_isoform_ME": tc.get("annotated_novel_isoform_ME", 0),
                        "annotated_novel_isoform_SE": tc.get("annotated_novel_isoform_SE", 0),
                        "denovo_u_ME": tc.get("u_ME", 0),
                        "denovo_x_ME": tc.get("x_ME", 0),
                        "denovo_i_ME": tc.get("i_ME", 0),
                        "denovo_u_SE": tc.get("u_SE", 0),
                        "denovo_x_SE": tc.get("x_SE", 0),
                        "denovo_i_SE": tc.get("i_SE", 0),
                        "denovo_ME_tx_pb_exact_pct": pct(sum(e.pb_exact for e in tx_me), len(tx_me)) if has_lr else None,
                        "denovo_ME_tx_pb_junc_pct": pct(sum(e.pb_junc for e in tx_me), len(tx_me)) if has_lr else None,
                        "denovo_ME_tx_pb_locus_pct": pct(sum(e.pb_locus for e in tx_me), len(tx_me)) if has_lr else None,
                        "denovo_ME_tx_tss_50_pct": pct(sum(e.tss_50 for e in tx_me), len(tx_me)) if has_cap else None,
                        "denovo_ME_tx_tes_50_pct": pct(sum(e.tes_50 for e in tx_me), len(tx_me)),
                        "denovo_ME_tx_intron_canon_pct": pct(tx_introns_can, tx_introns_tot),
                        "denovo_SE_tx_pb_locus_pct": pct(sum(e.pb_locus for e in tx_se), len(tx_se)) if has_lr else None,
                        "denovo_SE_tx_tss_50_pct": pct(sum(e.tss_50 for e in tx_se), len(tx_se)) if has_cap else None,
                        "denovo_SE_tx_tes_50_pct": pct(sum(e.tes_50 for e in tx_se), len(tx_se)),
                    },
                    "loci": {},
                }

                for is_me, strat in ((True, "ME"), (False, "SE")):
                    strat_loci = [x for x in loci if x.is_me == is_me]
                    for cls_filter in ("all", "u", "x", "i"):
                        sub = strat_loci if cls_filter == "all" else [x for x in strat_loci if x.class_code == cls_filter]
                        m = summarize_loci_metrics(sub, has_lr, has_cap, has_polya, has_nascent)
                        row = {
                            "cohort": cname,
                            "cohort_label": spec["label"],
                            "cohort_group": spec["group"],
                            "tool": tool,
                            "family": TOOL_FAMILY[tool],
                            "stratum": strat,
                            "class_filter": cls_filter,
                            "lr_type": spec["lr_type"],
                            "cap_type": spec["cap_type"],
                            "nascent_assay": spec["nascent_assay"] or "none",
                            "total_assembled_tx": total_tx,
                            "annotated_exact_tx": tc.get(f"annotated_exact_{strat}", 0),
                            "annotated_novel_isoform_tx": tc.get(f"annotated_novel_isoform_{strat}", 0),
                            "denovo_tx": (
                                tc.get(f"u_{strat}", 0) + tc.get(f"x_{strat}", 0) + tc.get(f"i_{strat}", 0)
                                if cls_filter == "all"
                                else tc.get(f"{cls_filter}_{strat}", 0)
                            ),
                            **m,
                        }
                        if is_me and cls_filter == "all":
                            row["tx_intron_canon_pct"] = pct(tx_introns_can, tx_introns_tot)
                        per_cohort_rows.append(row)
                        cohort_tools_json[tool]["loci"][f"{strat}_{cls_filter}"] = m

            per_cohort_json[cname] = {
                "meta": cohort_meta[cname],
                "tools": cohort_tools_json,
            }

            # Overlap & Tool-Unique rows for this cohort
            cohort_ov_json: dict[str, Any] = {
                "meta": cohort_meta[cname],
                **me_pw_dict,
                **se_pw_dict,
                "consensus": {},
                "tool_unique_vs_shared": {},
            }

            cohort_consensus_by_k[cname] = {}
            for is_me, strat in ((True, "ME"), (False, "SE")):
                cons_rows, by_k_map = build_consensus_clusters_summary(
                    loci_by_tool, has_lr, has_cap, has_polya, has_nascent, is_me=is_me
                )
                cohort_consensus_by_k[cname][strat] = by_k_map
                cohort_ov_json["consensus"][strat] = cons_rows
                for cr in cons_rows:
                    overlap_rows.append({
                        "cohort": cname,
                        "cohort_label": spec["label"],
                        "stratum": strat,
                        "class_filter": "all",
                        "group_type": "consensus",
                        "tool": cr["subset"],
                        **cr,
                    })

                cohort_ov_json["tool_unique_vs_shared"][strat] = {}
                for tool, loci in loci_by_tool.items():
                    strat_loci = [x for x in loci if x.is_me == is_me]
                    cohort_ov_json["tool_unique_vs_shared"][strat][tool] = {}
                    for cls_filter in ("all", "u", "x", "i"):
                        sub = strat_loci if cls_filter == "all" else [x for x in strat_loci if x.class_code == cls_filter]
                        uniq_loci = [x for x in sub if x.is_unique]
                        uniq_strict = [x for x in sub if x.is_unique_strict_all]
                        shared_loci = [x for x in sub if not x.is_unique]

                        for grp_tag, grp_list in (
                            ("unique_family", uniq_loci),
                            ("unique_strict_all", uniq_strict),
                            ("shared_ge2_families", shared_loci),
                        ):
                            m = summarize_loci_metrics(grp_list, has_lr, has_cap, has_polya, has_nascent)
                            m["pct_of_tool_stratum"] = pct(len(grp_list), len(sub))
                            if cls_filter == "all":
                                cohort_ov_json["tool_unique_vs_shared"][strat][tool][grp_tag] = m
                            if grp_tag != "unique_strict_all" or cls_filter == "all":
                                overlap_rows.append({
                                    "cohort": cname,
                                    "cohort_label": spec["label"],
                                    "stratum": strat,
                                    "class_filter": cls_filter,
                                    "group_type": grp_tag,
                                    "tool": tool,
                                    **m,
                                })

                    # Also exact ME intron-chain unique vs shared
                    if is_me:
                        ic_uniq = [x for x in strat_loci if x.ic_is_unique]
                        ic_shared = [x for x in strat_loci if not x.ic_is_unique]
                        for grp_tag, grp_list in (("ic_unique_family", ic_uniq), ("ic_shared_ge2", ic_shared)):
                            m = summarize_loci_metrics(grp_list, has_lr, has_cap, has_polya, has_nascent)
                            m["pct_of_tool_stratum"] = pct(len(grp_list), len(strat_loci))
                            cohort_ov_json["tool_unique_vs_shared"][strat][tool][grp_tag] = m
                            overlap_rows.append({
                                "cohort": cname,
                                "cohort_label": spec["label"],
                                "stratum": strat,
                                "class_filter": "all",
                                "group_type": grp_tag,
                                "tool": tool,
                                **m,
                            })

            overlap_json[cname] = cohort_ov_json

            # Free non-test chromosomes from FASTA cache after hepg2_full to keep RAM lean
            if cname == "hepg2_full":
                genome.clear_except(set(TEST_CHRS))
            print(f"  [cohort done in {time.time()-c_t0:.1f}s]", flush=True)

    genome.close()
    bio_tmp_path.replace(bio_tsv_path)
    full_tmp_path.replace(full_tsv_gz_path)
    print(
        f"\n[tsv] wrote {bio_rows_written:,} rows -> {bio_tsv_path.name}; "
        f"{full_rows_written:,} unsampled rows -> {full_tsv_gz_path.name}",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # Aggregated Cross-Cohort Overlap & Tool-Unique Summary (Pooled across cohorts)
    # -----------------------------------------------------------------------
    agg_panels = [
        ("ALL_12_COHORTS", cohort_names),
        ("CORE_6_FULL_3MOD_PB_CAP_POLYA", [
            c for c in cohort_names
            if cohort_meta[c]["has_lr"] and cohort_meta[c]["has_cap"] and cohort_meta[c]["has_polya"]
        ]),
        ("ALL_8_PACBIO_COHORTS", [
            c for c in cohort_names if cohort_meta[c]["has_lr"] and cohort_meta[c]["lr_type"].startswith("pacbio")
        ]),
        ("ALL_8_CAP_COHORTS", [c for c in cohort_names if cohort_meta[c]["has_cap"]]),
        ("ALL_4_NASCENT_COHORTS", [c for c in cohort_names if cohort_meta[c]["has_nascent"]]),
    ]

    agg_overlap_json: dict[str, Any] = {}
    for pname, clist in agg_panels:
        if not clist:
            continue
        has_lr_p = all(cohort_meta[c]["has_lr"] for c in clist)
        has_cap_p = all(cohort_meta[c]["has_cap"] for c in clist)
        has_polya_p = all(cohort_meta[c]["has_polya"] for c in clist)
        has_nasc_p = all(cohort_meta[c]["has_nascent"] for c in clist)

        agg_overlap_json[pname] = {"cohorts": clist, "tools": {}, "consensus": {}, "mean_pairwise_jaccard": {}}
        # Pool consensus clusters by exact support k (1..5 and >=2) across clist
        for strat in ("ME", "SE"):
            pooled_by_k: dict[int, list[NovelLocus]] = defaultdict(list)
            for c in clist:
                for k_val, kloci in cohort_consensus_by_k.get(c, {}).get(strat, {}).items():
                    pooled_by_k[k_val].extend(kloci)
            cons_agg_rows: list[dict[str, Any]] = []
            for k_val in sorted(pooled_by_k.keys()):
                m = summarize_loci_metrics(pooled_by_k[k_val], has_lr_p, has_cap_p, has_polya_p, has_nasc_p)
                m["subset"] = f"consensus_exact_{k_val}"
                m["n_tools_supporting"] = k_val
                cons_agg_rows.append(m)
                overlap_rows.append({
                    "cohort": pname,
                    "cohort_label": pname,
                    "stratum": strat,
                    "class_filter": "all",
                    "group_type": "agg_consensus",
                    "tool": f"consensus_exact_{k_val}",
                    **m,
                })
            ge2_pool = [loc for k_val, kloci in pooled_by_k.items() if k_val >= 2 for loc in kloci]
            if ge2_pool:
                m2 = summarize_loci_metrics(ge2_pool, has_lr_p, has_cap_p, has_polya_p, has_nasc_p)
                m2["subset"] = "consensus_ge2"
                m2["n_tools_supporting"] = -2
                cons_agg_rows.append(m2)
                overlap_rows.append({
                    "cohort": pname,
                    "cohort_label": pname,
                    "stratum": strat,
                    "class_filter": "all",
                    "group_type": "agg_consensus",
                    "tool": "consensus_ge2",
                    **m2,
                })
            agg_overlap_json[pname]["consensus"][strat] = cons_agg_rows

        # Mean pairwise Jaccard across cohorts in clist (ME locus, ME exact IC, SE locus)
        for pw_key in ("me_locus_pairwise", "me_ic_pairwise", "se_locus_pairwise"):
            pair_vals: dict[str, list[float]] = defaultdict(list)
            pair_ov: dict[str, int] = defaultdict(int)
            pair_un: dict[str, int] = defaultdict(int)
            for c in clist:
                pw_d = overlap_json.get(c, {}).get(pw_key, {})
                for pk, rec in pw_d.items():
                    pair_vals[pk].append(float(rec["jaccard"]))
                    pair_ov[pk] += int(rec["overlap"])
                    pair_un[pk] += int(rec["union"])
            agg_overlap_json[pname]["mean_pairwise_jaccard"][pw_key] = {
                pk: {
                    "n_cohorts": len(vs),
                    "mean_jaccard": round(sum(vs) / len(vs), 4),
                    "pooled_overlap": pair_ov[pk],
                    "pooled_union": pair_un[pk],
                    "pooled_jaccard": round(pair_ov[pk] / pair_un[pk], 4) if pair_un[pk] > 0 else 0.0,
                }
                for pk, vs in sorted(pair_vals.items())
            }
        # Pool loci across clist for every tool (plus Confluence_primary = joint else rna)
        pool_tools = list(TOOLS_ORDER) + ["confluence_primary"]
        for tname in pool_tools:
            pooled: list[NovelLocus] = []
            for c in clist:
                t_use = (
                    ("confluence_joint" if "confluence_joint" in cohort_tool_loci[c] else "confluence_rna")
                    if tname == "confluence_primary"
                    else tname
                )
                pooled.extend(cohort_tool_loci[c].get(t_use, []))
            if not pooled:
                continue
            agg_overlap_json[pname]["tools"][tname] = {}
            for is_me, strat in ((True, "ME"), (False, "SE")):
                sp = [x for x in pooled if x.is_me == is_me]
                agg_overlap_json[pname]["tools"][tname][strat] = {}
                groups_to_run: list[tuple[str, list[NovelLocus]]] = [
                    ("all", sp),
                    ("unique_family", [x for x in sp if x.is_unique]),
                    ("unique_strict_all", [x for x in sp if x.is_unique_strict_all]),
                    ("shared_ge2_families", [x for x in sp if not x.is_unique]),
                ]
                if is_me:
                    groups_to_run.extend([
                        ("ic_unique_family", [x for x in sp if x.ic_is_unique]),
                        ("ic_shared_ge2", [x for x in sp if not x.ic_is_unique]),
                    ])
                for grp_tag, grp_list in groups_to_run:
                    for cls_filter in ("all", "u", "x", "i"):
                        if cls_filter != "all" and grp_tag not in ("all", "unique_family", "shared_ge2_families"):
                            continue
                        sub_all = sp if cls_filter == "all" else [x for x in sp if x.class_code == cls_filter]
                        sub_grp = grp_list if cls_filter == "all" else [x for x in grp_list if x.class_code == cls_filter]
                        m = summarize_loci_metrics(sub_grp, has_lr_p, has_cap_p, has_polya_p, has_nasc_p)
                        m["pct_of_tool_stratum"] = pct(len(sub_grp), len(sub_all))
                        if cls_filter == "all":
                            agg_overlap_json[pname]["tools"][tname][strat][grp_tag] = m
                        overlap_rows.append({
                            "cohort": pname,
                            "cohort_label": pname,
                            "stratum": strat,
                            "class_filter": cls_filter,
                            "group_type": f"agg_{grp_tag}",
                            "tool": tname,
                            **m,
                        })

    overlap_json["_AGGREGATED"] = agg_overlap_json

    # -----------------------------------------------------------------------
    # Cross-Cohort Reproducibility (10 Independent Cohorts + All 12 Cohorts)
    # -----------------------------------------------------------------------
    repro_rows: list[dict[str, Any]] = []
    repro_json: dict[str, Any] = {}
    indep_avail = [c for c in INDEPENDENT_CHR1_10_X_COHORTS if c in cohort_tool_loci]
    if len(indep_avail) >= 2:
        r1, d1 = compute_cross_cohort_repro(cohort_tool_loci, indep_avail, "independent_10_chr1_10_X")
        repro_rows.extend(r1)
        repro_json.update(d1)
    if len(cohort_names) >= 2:
        r2, d2 = compute_cross_cohort_repro(cohort_tool_loci, cohort_names, "all_12_chr1_10_X")
        repro_rows.extend(r2)
        repro_json.update(d2)

    # -----------------------------------------------------------------------
    # Save All CSV & JSON Outputs
    # -----------------------------------------------------------------------
    df_cohort = pd.DataFrame(per_cohort_rows)
    df_cohort.to_csv(out_dir / "denovo_per_cohort_summary.csv", index=False)
    (out_dir / "denovo_per_cohort_summary.json").write_text(json.dumps(per_cohort_json, indent=2))

    df_ov = pd.DataFrame(overlap_rows)
    df_ov.to_csv(out_dir / "denovo_overlap_and_unique.csv", index=False)
    (out_dir / "denovo_overlap_and_unique.json").write_text(json.dumps(overlap_json, indent=2))

    df_repro = pd.DataFrame(repro_rows)
    df_repro.to_csv(out_dir / "denovo_cross_cohort_repro.csv", index=False)
    (out_dir / "denovo_cross_cohort_repro.json").write_text(json.dumps(repro_json, indent=2))

    print(f"\n[DONE] All outputs written to {out_dir} in {time.time()-t_start:.1f}s!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
