#!/usr/bin/env python3
"""
bench/eval_denovo_bio_evidence.py

Independent genomic, regulatory, evolutionary conservation, nascent Pol II,
RefSeq, Confluence mechanistic kinetics, and case-study validation of
de novo (GENCODE v46-unannotated) genes assembled by Confluence vs. SOTA
assemblers (StringTie3, Scallop2, PsiCLASS, Aletsch).

All paths are repo-relative (no hardcoded machine paths).
Outputs under bench/reports/denovo_genes/:
  - bio_evidence_summary.csv
  - bio_evidence_summary.json
  - bio_evidence_kinetics.csv
  - bio_evidence_loci_enriched.tsv (optional/gitignored)
  - case_studies.json
  - case_studies.md
"""

from __future__ import annotations

import argparse
import bisect
import csv
import gzip
import json
import math
import os
import random
import re
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyBigWig
import pysam
from scipy.stats import fisher_exact, mannwhitneyu

REPO_ROOT = Path(__file__).resolve().parent.parent
REF_DIR = REPO_ROOT / "bench" / "data" / "references" / "grch38"
VAL_DIR = REF_DIR / "denovo_validation"
REPORT_DIR = REPO_ROOT / "bench" / "reports" / "denovo_genes"

GENCODE_GTF = REF_DIR / "gencode.v46.annotation.gtf"
GENOME_FA = REF_DIR / "GRCh38.primary_assembly.genome.fa"
POLYASITE_BED = REF_DIR / "atlas.clusters.2.0.GRCh38.96.chr.bed.gz"

REFSEQ_ALL_GTF = VAL_DIR / "hg38.ncbiRefSeq.gtf.gz"
REFSEQ_CURATED_TXT = VAL_DIR / "ncbiRefSeqCurated.txt.gz"
CCRE_V4_BED = VAL_DIR / "GRCh38-cCREs-V4.bed"
PHASTCONS_ELEM_TXT = VAL_DIR / "phastConsElements100way.txt.gz"
CONSERVATION_CACHE = VAL_DIR / "zoonomia_phylop241_cache.json"

# Zoonomia 241-way mammalian phyloP (Science 2023; Christmas et al. / Sullivan et al., GRCh38)
ZOONOMIA_PHYLOP241_BW_URL = (
    "https://cgl.gi.ucsc.edu/data/cactus/241-mammalian-2020v2-hub/Homo_sapiens/241-mammalian-2020v2.bigWig"
)
# Official UCSC Genome Browser REST API for exact base-level hg38 phyloP100way & phastCons100way (used on verified case studies)
UCSC_API_BASE = "https://api.genome.ucsc.edu/getData/track"

BIN_SIZE = 10_000
SOTA_TOOLS = ("stringtie_default", "stringtie_total", "scallop2", "psiclass", "aletsch")
ALL_TOOLS = (
    "confluence_joint",
    "confluence_rna",
    "stringtie_default",
    "stringtie_total",
    "scallop2",
    "psiclass",
    "aletsch",
)

# Empirically verified nascent BAM configurations per cohort.
# Strand polarity verified on 100 expressed GENCODE v46 protein-coding gene bodies:
#   sense=True  => read forward (+) aligns to '+' transcript, reverse (-) to '-' transcript
#   sense=False => antisense library (A549 ENCODE PRO-seq), read reverse (-) aligns to '+' transcript
NASCENT_COHORT_CONFIG: dict[str, dict[str, Any]] = {
    "gm12878_test_chrs": {
        "assay": "GRO-seq (GSM1480326, orthogonal to all assemblers)",
        "orthogonal_to_joint": True,
        "sense": True,
        "bams": [
            REPO_ROOT / "bench/data/seqout/human_geo_groseq/nascent/GSE60454/GSM1480326/GSM1480326.sorted.bam",
        ],
        "grocap_bams": [
            REPO_ROOT / "bench/results/gm12878_test_chrs/_chr_subset/chr1_chr10_chrX/nascent/ENCFF131IAM.chr1_chr10_chrX.bam",
        ],
        "grocap_sense": True,
    },
    "hct116_test_chrs": {
        "assay": "PRO-seq (ENCODE 6 BAMs; orthogonal to confluence_rna & all SOTA)",
        "orthogonal_to_joint": False,
        "sense": True,
        "bams": [
            REPO_ROOT / "bench/results/hct116_test_chrs/_chr_subset/chr1_chr10_chrX/nascent/ENCFF040VIQ.chr1_chr10_chrX.bam",
            REPO_ROOT / "bench/results/hct116_test_chrs/_chr_subset/chr1_chr10_chrX/nascent/ENCFF358VIW.chr1_chr10_chrX.bam",
            REPO_ROOT / "bench/results/hct116_test_chrs/_chr_subset/chr1_chr10_chrX/nascent/ENCFF372AOE.chr1_chr10_chrX.bam",
            REPO_ROOT / "bench/results/hct116_test_chrs/_chr_subset/chr1_chr10_chrX/nascent/ENCFF734UYU.chr1_chr10_chrX.bam",
            REPO_ROOT / "bench/results/hct116_test_chrs/_chr_subset/chr1_chr10_chrX/nascent/ENCFF832BGK.chr1_chr10_chrX.bam",
            REPO_ROOT / "bench/results/hct116_test_chrs/_chr_subset/chr1_chr10_chrX/nascent/ENCFF901ABK.chr1_chr10_chrX.bam",
        ],
    },
    "a549_test_chrs": {
        "assay": "PRO-seq (ENCODE 6 BAMs, reverse-complement; orthogonal to confluence_rna & all SOTA)",
        "orthogonal_to_joint": False,
        "sense": False,
        "bams": [
            REPO_ROOT / "bench/results/a549_test_chrs/_chr_subset/chr1_chr10_chrX/nascent/ENCFF182DOV.chr1_chr10_chrX.bam",
            REPO_ROOT / "bench/results/a549_test_chrs/_chr_subset/chr1_chr10_chrX/nascent/ENCFF251WTK.chr1_chr10_chrX.bam",
            REPO_ROOT / "bench/results/a549_test_chrs/_chr_subset/chr1_chr10_chrX/nascent/ENCFF396QBU.chr1_chr10_chrX.bam",
            REPO_ROOT / "bench/results/a549_test_chrs/_chr_subset/chr1_chr10_chrX/nascent/ENCFF710QMM.chr1_chr10_chrX.bam",
            REPO_ROOT / "bench/results/a549_test_chrs/_chr_subset/chr1_chr10_chrX/nascent/ENCFF857RTX.chr1_chr10_chrX.bam",
            REPO_ROOT / "bench/results/a549_test_chrs/_chr_subset/chr1_chr10_chrX/nascent/ENCFF933PEI.chr1_chr10_chrX.bam",
        ],
    },
    "k562_test_chrs": {
        "assay": "GRO-seq (GSM1480325, orthogonal to all assemblers)",
        "orthogonal_to_joint": True,
        "sense": True,
        "bams": [
            REPO_ROOT / "bench/data/seqout/human_geo_groseq/nascent/GSE60454/GSM1480325/GSM1480325.sorted.bam",
        ],
    },
}

COHORT_RESULT_DIRS: dict[str, Path] = {
    "gm12878_test_chrs": REPO_ROOT / "bench/results/gm12878_test_chrs",
    "hct116_test_chrs": REPO_ROOT / "bench/results/hct116_test_chrs",
    "a549_test_chrs": REPO_ROOT / "bench/results/a549_test_chrs",
    "k562_test_chrs": REPO_ROOT / "bench/results/k562_test_chrs",
    "hepg2_full": REPO_ROOT / "bench/results/hepg2_full",
    "brain_cortex_test_chrs": REPO_ROOT / "bench/results/brain_cortex_test_chrs",
    "pure_total_rna_test_chrs": REPO_ROOT / "bench/results/pure_total_rna_test_chrs",
    "testis_test_chrs": REPO_ROOT / "bench/results/testis_test_chrs",
    "hetero_panel_n12": REPO_ROOT / "bench/results/hetero_panel_n12",
    "h1_hesc_test_chrs": REPO_ROOT / "bench/results/library_types/h1_hesc_test_chrs",
    "heart_test_chrs": REPO_ROOT / "bench/results/library_types/heart_test_chrs",
    "liver_test_chrs": REPO_ROOT / "bench/results/library_types/liver_test_chrs",
}

COHORT_TRUTH_FILES: dict[str, dict[str, Any]] = {
    "gm12878_test_chrs": {
        "pacbio": [
            REPO_ROOT / "bench/data/encode/gm12878/GM12878/pacbio/ENCSR368UNC/ENCFF045QMA.gtf.gz",
            REPO_ROOT / "bench/data/encode/gm12878/GM12878/pacbio/ENCSR368UNC/ENCFF245IDR.gtf.gz",
            REPO_ROOT / "bench/data/encode/gm12878/GM12878/pacbio/ENCSR368UNC/ENCFF957IFS.gtf.gz",
        ],
        "pacbio_bam": [
            REPO_ROOT / "bench/data/encode/gm12878/GM12878/pacbio/ENCSR368UNC/ENCFF565CMC.bam",
        ],
        "tss": [
            REPO_ROOT / "bench/data/encode/gm12878/GM12878/cage/ENCSR000CKA/ENCFF016XXM.bed.gz",
            REPO_ROOT / "bench/data/encode/gm12878/GM12878/cage/ENCSR000CKA/ENCFF383NVJ.bed.gz",
            REPO_ROOT / "bench/data/encode/gm12878/GM12878/cage/ENCSR000CKA/ENCFF853HOH.bed.gz",
        ],
    },
    "hct116_test_chrs": {
        "pacbio": [
            REPO_ROOT / "bench/data/encode/hct116/HCT116/pacbio/ENCSR388RWE/ENCFF624KKQ.gtf.gz",
        ],
        "pacbio_bam": [
            REPO_ROOT / "bench/data/encode/hct116/HCT116/pacbio/ENCSR388RWE/ENCFF400LRT.bam",
        ],
        "tss": [
            REPO_ROOT / "bench/data/encode/hct116/HCT116/procap/ENCSR966RLG/ENCFF053RAL.bed.gz",
            REPO_ROOT / "bench/data/encode/hct116/HCT116/procap/ENCSR966RLG/ENCFF164MAE.bed.gz",
            REPO_ROOT / "bench/data/encode/hct116/HCT116/procap/ENCSR966RLG/ENCFF241DYI.bed.gz",
        ],
    },
    "a549_test_chrs": {
        "pacbio": [],
        "pacbio_bam": [],
        "tss": [
            REPO_ROOT / "bench/data/encode/a549/A549/cage/ENCSR000CKC/ENCFF217CRP.bed.gz",
            REPO_ROOT / "bench/data/encode/a549/A549/cage/ENCSR000CKC/ENCFF368QQU.bed.gz",
            REPO_ROOT / "bench/data/encode/a549/A549/cage/ENCSR000CKC/ENCFF554NVI.bed.gz",
            REPO_ROOT / "bench/data/encode/a549/A549/procap/ENCSR219IHS/ENCFF010QSO.bed.gz",
            REPO_ROOT / "bench/data/encode/a549/A549/procap/ENCSR219IHS/ENCFF387QAF.bed.gz",
            REPO_ROOT / "bench/data/encode/a549/A549/procap/ENCSR219IHS/ENCFF606DLZ.bed.gz",
        ],
    },
    "k562_test_chrs": {
        "pacbio": [
            REPO_ROOT / "bench/data/encode/k562/K562/pacbio/ENCSR917JIA/ENCFF207OOQ.gtf.gz",
            REPO_ROOT / "bench/data/encode/k562/K562/pacbio/ENCSR917JIA/ENCFF584GRG.gtf.gz",
        ],
        "pacbio_bam": [
            REPO_ROOT / "bench/data/encode/k562/K562/pacbio/ENCSR917JIA/ENCFF425GZN.bam",
            REPO_ROOT / "bench/data/encode/k562/K562/pacbio/ENCSR917JIA/ENCFF841LGU.bam",
        ],
        "tss": [
            REPO_ROOT / "bench/data/encode/k562/K562/cage/ENCSR000CJN/ENCFF370YBR.bed.gz",
            REPO_ROOT / "bench/data/encode/k562/K562/cage/ENCSR000CJN/ENCFF638ZUQ.bed.gz",
            REPO_ROOT / "bench/data/encode/k562/K562/cage/ENCSR000CJN/ENCFF698DQS.bed.gz",
            REPO_ROOT / "bench/data/encode/k562/K562/procap/ENCSR220XSM/ENCFF051LUE.bed.gz",
            REPO_ROOT / "bench/data/encode/k562/K562/procap/ENCSR220XSM/ENCFF963WTD.bed.gz",
        ],
    },
    "hepg2_full": {
        "pacbio": [
            REPO_ROOT / "bench/data/encode/hetero_panel/HepG2/pacbio/ENCSR724HQB/ENCFF231EVD.gtf.gz",
            REPO_ROOT / "bench/data/encode/hetero_panel/HepG2/pacbio/ENCSR724HQB/ENCFF382WAU.gtf.gz",
        ],
        "pacbio_bam": [
            REPO_ROOT / "bench/data/encode/hetero_panel/HepG2/pacbio/ENCSR724HQB/ENCFF246FMM.bam",
        ],
        "tss": [
            REPO_ROOT / "bench/data/encode/hetero_panel/HepG2/cage/ENCSR000CJL/ENCFF241CGD.bed.gz",
            REPO_ROOT / "bench/data/encode/hetero_panel/HepG2/cage/ENCSR000CJL/ENCFF373BNI.bed.gz",
            REPO_ROOT / "bench/data/encode/hetero_panel/HepG2/cage/ENCSR000CJL/ENCFF705ZBV.bed.gz",
        ],
    },
    "testis_test_chrs": {
        "pacbio": [],
        "pacbio_bam": [],
        "tss": [
            REPO_ROOT / "bench/data/encode/testis/testis/procap/ENCSR679CMZ/ENCFF408XKR.bed.gz",
            REPO_ROOT / "bench/data/encode/testis/testis/procap/ENCSR679CMZ/ENCFF447USZ.bed.gz",
            REPO_ROOT / "bench/data/encode/testis/testis/procap/ENCSR679CMZ/ENCFF569TXP.bed.gz",
        ],
    },
    "h1_hesc_test_chrs": {
        "pacbio": [
            REPO_ROOT / "bench/data/encode/hetero_panel/H1-hESC/pacbio/ENCSR049AYR/ENCFF708ZLN.gtf.gz",
            REPO_ROOT / "bench/data/encode/hetero_panel/H1-hESC/pacbio/ENCSR049AYR/ENCFF716SGF.gtf.gz",
        ],
        "pacbio_bam": [
            REPO_ROOT / "bench/data/encode/hetero_panel/H1-hESC/pacbio/ENCSR049AYR/ENCFF627FKX.bam",
        ],
        "tss": [
            REPO_ROOT / "bench/data/library_types/truth/h1_hesc_cage.chr1_chr10_chrX.bed",
        ],
    },
    "heart_test_chrs": {
        "pacbio": [],
        "pacbio_bam": [
            REPO_ROOT / "bench/data/encode/hetero_panel/heart/pacbio/ENCSR746FEO/ENCFF158WQN.bam",
        ],
        "tss": [],
    },
    "pure_total_rna_test_chrs": {
        "pacbio": [
            REPO_ROOT / "bench/results/pure_total_rna_test_chrs/_truth/pacbio_union.gtf",
        ],
        "pacbio_bam": [],
        "tss": [],
    },
    "hetero_panel_n12": {
        "pacbio": [
            REPO_ROOT / "bench/data/encode/hetero_panel/GM12878/pacbio/ENCSR368UNC/ENCFF045QMA.gtf.gz",
            REPO_ROOT / "bench/data/encode/hetero_panel/GM12878/pacbio/ENCSR368UNC/ENCFF245IDR.gtf.gz",
            REPO_ROOT / "bench/data/encode/hetero_panel/GM12878/pacbio/ENCSR368UNC/ENCFF957IFS.gtf.gz",
            REPO_ROOT / "bench/data/encode/hetero_panel/HepG2/pacbio/ENCSR724HQB/ENCFF231EVD.gtf.gz",
            REPO_ROOT / "bench/data/encode/hetero_panel/HepG2/pacbio/ENCSR724HQB/ENCFF382WAU.gtf.gz",
            REPO_ROOT / "bench/data/encode/hetero_panel/H1-hESC/pacbio/ENCSR049AYR/ENCFF708ZLN.gtf.gz",
            REPO_ROOT / "bench/data/encode/hetero_panel/H1-hESC/pacbio/ENCSR049AYR/ENCFF716SGF.gtf.gz",
            REPO_ROOT / "bench/data/encode/hetero_panel/IMR-90/pacbio/ENCSR113MEY/ENCFF461UXJ.gtf.gz",
            REPO_ROOT / "bench/data/encode/hetero_panel/MCF-7/pacbio/ENCSR810XLL/ENCFF742XDU.gtf.gz",
        ],
        "pacbio_bam": [],
        "tss": [
            REPO_ROOT / "bench/data/encode/hetero_panel/GM12878/cage/ENCSR000CKA/ENCFF016XXM.bed.gz",
            REPO_ROOT / "bench/data/encode/hetero_panel/GM12878/cage/ENCSR000CKA/ENCFF383NVJ.bed.gz",
            REPO_ROOT / "bench/data/encode/hetero_panel/GM12878/cage/ENCSR000CKA/ENCFF853HOH.bed.gz",
            REPO_ROOT / "bench/data/encode/hetero_panel/HepG2/cage/ENCSR000CJL/ENCFF241CGD.bed.gz",
            REPO_ROOT / "bench/data/encode/hetero_panel/HepG2/cage/ENCSR000CJL/ENCFF373BNI.bed.gz",
            REPO_ROOT / "bench/data/encode/hetero_panel/HepG2/cage/ENCSR000CJL/ENCFF705ZBV.bed.gz",
            REPO_ROOT / "bench/data/encode/hetero_panel/SK-N-SH/cage/ENCSR000CLC/ENCFF251ABO.bed.gz",
            REPO_ROOT / "bench/data/encode/hetero_panel/SK-N-SH/cage/ENCSR000CLC/ENCFF895WZF.bed.gz",
            REPO_ROOT / "bench/data/encode/hetero_panel/SK-N-SH/cage/ENCSR000CLC/ENCFF904YOR.bed.gz",
        ],
    },
    "brain_cortex_test_chrs": {
        "pacbio": [],
        "pacbio_bam": [
            REPO_ROOT / "bench/data/encode/hetero_panel/brain_cortex/pacbio/ENCSR307SHM/ENCFF959QZR.bam",
        ],
        "tss": [],
    },
}


def open_text(path: Path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt")
    return open(path, "r")


def parse_gtf_attrs(attr_str: str) -> dict[str, str]:
    return dict(re.findall(r'(\w+)\s+"([^"]+)"', attr_str))


def tool_gtf_path(cohort: str, tool: str) -> Path | None:
    cdir = COHORT_RESULT_DIRS.get(cohort)
    if cdir is None:
        return None
    if tool.startswith("confluence"):
        p = cdir / tool / "confluence.gtf"
    else:
        p = cdir / tool / "assembly.gtf"
    return p if p.exists() else None


def revcomp(seq: str) -> str:
    return seq.translate(str.maketrans("ACGTNacgtn", "TGCANtgcan"))[::-1]


def longest_canonical_orf(seq: str) -> tuple[int, int]:
    """Return (longest_orf_nt_incl_stop, longest_orf_aa) across 3 forward frames."""
    seq = seq.upper()
    stops = {"TAA", "TAG", "TGA"}
    best_nt = 0
    for frame in range(3):
        i = frame
        n = len(seq)
        while i + 3 <= n:
            if seq[i : i + 3] == "ATG":
                j = i + 3
                while j + 3 <= n:
                    if seq[j : j + 3] in stops:
                        orf_nt = (j + 3) - i
                        if orf_nt > best_nt:
                            best_nt = orf_nt
                        i = j + 3
                        break
                    j += 3
                else:
                    # Open ORF to end of transcript (not complete stop)
                    i += 3
            else:
                i += 3
    return best_nt, (best_nt // 3 - 1) if best_nt >= 6 else 0


def merge_intervals(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not spans:
        return []
    spans = sorted(spans)
    merged = [spans[0]]
    for s, e in spans[1:]:
        ps, pe = merged[-1]
        if s <= pe + 1:
            if e > pe:
                merged[-1] = (ps, e)
        else:
            merged.append((s, e))
    return merged


def overlap_bp_merged(exons: list[tuple[int, int]], m_starts: list[int], m_ends: list[int]) -> int:
    """Exact total base-pair overlap between 1-based closed exons and sorted non-overlapping merged intervals."""
    if not m_starts:
        return 0
    total = 0
    n = len(m_starts)
    for es, ee in exons:
        idx = bisect.bisect_left(m_starts, es)
        j = max(0, idx - 1)
        while j < n and m_starts[j] <= ee:
            os_ = max(es, m_starts[j])
            oe_ = min(ee, m_ends[j])
            if os_ <= oe_:
                total += oe_ - os_ + 1
            j += 1
    return total


# ---------------------------------------------------------------------------
# Reference Indexes: GENCODE v46, NCBI RefSeq, ENCODE cCRE V4, phastConsElem
# ---------------------------------------------------------------------------

class GencodeIndex:
    def __init__(self, gtf_path: Path, chrs: set[str] | None = None):
        self.loaded_chrs: set[str] | None = set(chrs) if chrs is not None else None
        self.exon_bins: dict[tuple[str, str, int], list[tuple[int, int, str, str]]] = defaultdict(list)
        self.gene_bins: dict[tuple[str, int], list[tuple[int, int, str, str, str]]] = defaultdict(list)
        self.gene_spans_by_chr: dict[str, list[tuple[int, int]]] = defaultdict(list)
        t0 = time.time()
        with open_text(gtf_path) as f:
            for line in f:
                if not line or line.startswith("#"):
                    continue
                p = line.split("\t")
                if len(p) < 9:
                    continue
                chrom = p[0]
                if chrs is not None and chrom not in chrs:
                    continue
                feat = p[2]
                if feat not in ("gene", "exon"):
                    continue
                s, e, st = int(p[3]), int(p[4]), p[6]
                attrs = parse_gtf_attrs(p[8])
                gtype = attrs.get("gene_type", "other")
                gname = attrs.get("gene_name", attrs.get("gene_id", ""))
                if feat == "gene":
                    self.gene_spans_by_chr[chrom].append((s, e))
                    for b in range(s // BIN_SIZE, e // BIN_SIZE + 1):
                        self.gene_bins[(chrom, b)].append((s, e, st, gtype, gname))
                else:
                    for b in range(s // BIN_SIZE, e // BIN_SIZE + 1):
                        self.exon_bins[(chrom, st, b)].append((s, e, gtype, gname))
        print(f"[GencodeIndex] loaded in {time.time() - t0:.2f}s (chrs={len(self.gene_spans_by_chr)})")

    def classify_transcript(self, chrom: str, strand: str, exons: list[tuple[int, int]]) -> tuple[str, str]:
        """Return (category, nearest_or_hit_gene_name)."""
        hit_gtypes: set[str] = set()
        hit_names: list[str] = []
        for s, e in exons:
            for b in range(s // BIN_SIZE, e // BIN_SIZE + 1):
                for rs, re_, gt, gn in self.exon_bins.get((chrom, strand, b), ()):
                    if rs <= e and re_ >= s:
                        hit_gtypes.add(gt)
                        hit_names.append(gn)
        if hit_gtypes:
            name = hit_names[0]
            if "protein_coding" in hit_gtypes:
                return "annot_pc", name
            if "lncRNA" in hit_gtypes:
                return "annot_lnc", name
            return "annot_other", name

        opp = "-" if strand == "+" else "+"
        opp_name = ""
        for s, e in exons:
            for b in range(s // BIN_SIZE, e // BIN_SIZE + 1):
                for rs, re_, gt, gn in self.exon_bins.get((chrom, opp, b), ()):
                    if rs <= e and re_ >= s:
                        opp_name = gn
                        break
                if opp_name:
                    break
            if opp_name:
                break
        if opp_name:
            return "novel_x", opp_name

        tx_s, tx_e = exons[0][0], exons[-1][1]
        for b in range(tx_s // BIN_SIZE, tx_e // BIN_SIZE + 1):
            for rs, re_, rst, gt, gn in self.gene_bins.get((chrom, b), ()):
                if rs <= tx_e and re_ >= tx_s:
                    return "novel_i", gn
        return "novel_u", ""

    def nearest_gene(self, chrom: str, start: int, end: int, same_strand: str | None = None) -> tuple[str, str, int]:
        """Return (gene_name, strand, min distance in bp) to closest GENCODE gene (optionally same-strand only)."""
        best_d = 10**9
        best_info = ("NONE", ".", -1)
        b_lo = max(0, (start - 2_000_000) // BIN_SIZE)
        b_hi = (end + 2_000_000) // BIN_SIZE
        seen = set()
        for b in range(b_lo, b_hi + 1):
            for rs, re_, rst, gt, gn in self.gene_bins.get((chrom, b), ()):
                if same_strand is not None and rst != same_strand:
                    continue
                key = (rs, re_, gn)
                if key in seen:
                    continue
                seen.add(key)
                if rs <= end and re_ >= start:
                    d = 0
                else:
                    d = min(abs(start - re_), abs(rs - end))
                if d < best_d:
                    best_d = d
                    best_info = (f"{gn}({gt})", rst, d)
        return best_info


class RefSeqIndex:
    """Indexes both all RefSeq (hg38.ncbiRefSeq.gtf.gz) and curated RefSeq (ncbiRefSeqCurated.txt.gz)."""

    def __init__(self, all_gtf: Path, curated_txt: Path, chrs: set[str] | None = None):
        self.all_exon_bins: dict[tuple[str, str, int], list[tuple[int, int, str, str]]] = defaultdict(list)
        self.all_introns: dict[tuple[str, str], set[tuple[int, int]]] = defaultdict(set)
        self.all_chains: dict[tuple[str, str, tuple[tuple[int, int], ...]], tuple[str, str]] = {}

        self.cur_exon_bins: dict[tuple[str, str, int], list[tuple[int, int, str, str]]] = defaultdict(list)
        self.cur_introns: dict[tuple[str, str], set[tuple[int, int]]] = defaultdict(set)
        self.cur_chains: dict[tuple[str, str, tuple[tuple[int, int], ...]], tuple[str, str]] = {}

        t0 = time.time()
        # 1) Parse all RefSeq GTF
        tx_exons: dict[str, list[tuple[int, int]]] = defaultdict(list)
        tx_meta: dict[str, tuple[str, str, str]] = {}
        with open_text(all_gtf) as f:
            for line in f:
                if not line or line.startswith("#"):
                    continue
                p = line.split("\t")
                if len(p) < 9 or p[2] != "exon":
                    continue
                chrom = p[0]
                if chrs is not None and chrom not in chrs:
                    continue
                s, e, st = int(p[3]), int(p[4]), p[6]
                attrs = parse_gtf_attrs(p[8])
                tid = attrs.get("transcript_id", "")
                gname = attrs.get("gene_name", attrs.get("gene_id", tid))
                if not tid:
                    continue
                tx_exons[tid].append((s, e))
                tx_meta[tid] = (chrom, st, gname)

        for tid, exs in tx_exons.items():
            chrom, st, gname = tx_meta[tid]
            exs.sort()
            for s, e in exs:
                for b in range(s // BIN_SIZE, e // BIN_SIZE + 1):
                    self.all_exon_bins[(chrom, st, b)].append((s, e, tid, gname))
            if len(exs) >= 2:
                chain = tuple((exs[i][1] + 1, exs[i + 1][0] - 1) for i in range(len(exs) - 1))
                for intr in chain:
                    self.all_introns[(chrom, st)].add(intr)
                self.all_chains.setdefault((chrom, st, chain), (tid, gname))

        # 2) Parse curated RefSeq genePredExt (ncbiRefSeqCurated.txt.gz)
        n_cur = 0
        with open_text(curated_txt) as f:
            for line in f:
                p = line.rstrip("\n").split("\t")
                if len(p) < 13:
                    continue
                tid, chrom, st = p[1], p[2], p[3]
                if chrs is not None and chrom not in chrs:
                    continue
                gname = p[12]
                starts = [int(x) + 1 for x in p[9].strip(",").split(",") if x]
                ends = [int(x) for x in p[10].strip(",").split(",") if x]
                exs = sorted(zip(starts, ends))
                if not exs:
                    continue
                n_cur += 1
                for s, e in exs:
                    for b in range(s // BIN_SIZE, e // BIN_SIZE + 1):
                        self.cur_exon_bins[(chrom, st, b)].append((s, e, tid, gname))
                if len(exs) >= 2:
                    chain = tuple((exs[i][1] + 1, exs[i + 1][0] - 1) for i in range(len(exs) - 1))
                    for intr in chain:
                        self.cur_introns[(chrom, st)].add(intr)
                    self.cur_chains.setdefault((chrom, st, chain), (tid, gname))

        print(f"[RefSeqIndex] loaded {len(tx_exons)} all tx, {n_cur} curated tx in {time.time() - t0:.2f}s")

    @staticmethod
    def _classify_tid(tid: str) -> str:
        if tid.startswith("NM_"):
            return "curated_coding"
        if tid.startswith("NR_"):
            return "curated_ncrna"
        if tid.startswith("XM_"):
            return "predicted_coding"
        if tid.startswith("XR_"):
            return "predicted_ncrna"
        return "other"

    def query(
        self, chrom: str, strand: str, exons: list[tuple[int, int]], introns: tuple[tuple[int, int], ...]
    ) -> dict[str, Any]:
        all_hit: tuple[str, str] | None = None
        cur_hit: tuple[str, str] | None = None

        # Exact intron chain first
        all_exact = False
        cur_exact = False
        all_junc = False
        cur_junc = False
        if introns:
            if (chrom, strand, introns) in self.all_chains:
                all_exact = True
                all_junc = True
                all_hit = self.all_chains[(chrom, strand, introns)]
            if (chrom, strand, introns) in self.cur_chains:
                cur_exact = True
                cur_junc = True
                cur_hit = self.cur_chains[(chrom, strand, introns)]
            if not all_junc:
                aset = self.all_introns.get((chrom, strand))
                if aset and any(iv in aset for iv in introns):
                    all_junc = True
            if not cur_junc:
                cset = self.cur_introns.get((chrom, strand))
                if cset and any(iv in cset for iv in introns):
                    cur_junc = True

        # Exon overlap (prioritize curated NM/NR if multiple hits)
        all_locus = False
        cur_locus = False
        for s, e in exons:
            for b in range(s // BIN_SIZE, e // BIN_SIZE + 1):
                for rs, re_, tid, gname in self.cur_exon_bins.get((chrom, strand, b), ()):
                    if rs <= e and re_ >= s:
                        cur_locus = True
                        if cur_hit is None:
                            cur_hit = (tid, gname)
                for rs, re_, tid, gname in self.all_exon_bins.get((chrom, strand, b), ()):
                    if rs <= e and re_ >= s:
                        all_locus = True
                        if all_hit is None:
                            all_hit = (tid, gname)

        best = cur_hit or all_hit
        return {
            "refseq_all_locus": int(all_locus or all_exact),
            "refseq_all_junc": int(all_junc),
            "refseq_all_exact_ic": int(all_exact),
            "refseq_cur_locus": int(cur_locus or cur_exact),
            "refseq_cur_junc": int(cur_junc),
            "refseq_cur_exact_ic": int(cur_exact),
            "refseq_tx_id": best[0] if best else "",
            "refseq_gene": best[1] if best else "",
            "refseq_class": self._classify_tid(best[0]) if best else "",
        }


class CcreIndex:
    """ENCODE Registry of cCREs V4 spatial index (1-based closed coordinates)."""

    PRIORITY = {
        "PLS": 0,
        "CA-H3K4me3": 1,
        "pELS": 2,
        "dELS": 3,
        "CA-CTCF": 4,
        "CA-TF": 5,
        "CA": 6,
        "TF": 7,
    }

    def __init__(self, bed_path: Path, chrs: set[str] | None = None):
        self.bins: dict[tuple[str, int], list[tuple[int, int, str, str]]] = defaultdict(list)
        t0 = time.time()
        n = 0
        with open_text(bed_path) as f:
            for line in f:
                if not line or line.startswith("#"):
                    continue
                p = line.rstrip("\n").split("\t")
                if len(p) < 6:
                    continue
                chrom = p[0]
                if chrs is not None and chrom not in chrs:
                    continue
                s = int(p[1]) + 1
                e = int(p[2])
                acc = p[4]
                ctype = p[5]
                n += 1
                for b in range(s // BIN_SIZE, e // BIN_SIZE + 1):
                    self.bins[(chrom, b)].append((s, e, acc, ctype))
        print(f"[CcreIndex] loaded {n} V4 cCREs in {time.time() - t0:.2f}s")

    def query_tss(self, chrom: str, tss: int) -> dict[str, Any]:
        seen = set()
        hits_250: set[str] = set()
        hits_500: set[str] = set()
        best_500: tuple[int, int, str, str, int, int] | None = None

        w_lo, w_hi = tss - 500, tss + 500
        for b in range(max(0, w_lo // BIN_SIZE), w_hi // BIN_SIZE + 1):
            for s, e, acc, ctype in self.bins.get((chrom, b), ()):
                if acc in seen:
                    continue
                if s <= w_hi and e >= w_lo:
                    seen.add(acc)
                    d = 0 if (s <= tss <= e) else min(abs(tss - s), abs(tss - e))
                    if d <= 500:
                        hits_500.add(ctype)
                        prio = self.PRIORITY.get(ctype, 9)
                        cand = (prio, d, acc, ctype, s, e)
                        if best_500 is None or cand < best_500:
                            best_500 = cand
                    if d <= 250:
                        hits_250.add(ctype)

        prom_set = {"PLS", "CA-H3K4me3"}
        enh_set = {"pELS", "dELS"}
        pe_set = prom_set | enh_set
        return {
            "ccre_pls_250": int("PLS" in hits_250),
            "ccre_pls_500": int("PLS" in hits_500),
            "ccre_prom_250": int(bool(hits_250 & prom_set)),
            "ccre_prom_500": int(bool(hits_500 & prom_set)),
            "ccre_pels_250": int("pELS" in hits_250),
            "ccre_pels_500": int("pELS" in hits_500),
            "ccre_dels_250": int("dELS" in hits_250),
            "ccre_dels_500": int("dELS" in hits_500),
            "ccre_enh_250": int(bool(hits_250 & enh_set)),
            "ccre_enh_500": int(bool(hits_500 & enh_set)),
            "ccre_prom_enh_250": int(bool(hits_250 & pe_set)),
            "ccre_prom_enh_500": int(bool(hits_500 & pe_set)),
            "ccre_any_250": int(bool(hits_250)),
            "ccre_any_500": int(bool(hits_500)),
            "ccre_best_type_500": best_500[3] if best_500 else "",
            "ccre_best_acc_500": best_500[2] if best_500 else "",
            "ccre_best_dist_500": best_500[1] if best_500 else -1,
            "ccre_best_span_500": f"{chrom}:{best_500[4]}-{best_500[5]}" if best_500 else "",
        }


class PhastConsElemIndex:
    """Merged 1-based closed intervals of UCSC phastConsElements100way."""

    def __init__(self, txt_gz: Path, chrs: set[str] | None = None):
        raw: dict[str, list[tuple[int, int]]] = defaultdict(list)
        t0 = time.time()
        n = 0
        with open_text(txt_gz) as f:
            for line in f:
                p = line.split("\t")
                if len(p) < 4:
                    continue
                chrom = p[1]
                if chrs is not None and chrom not in chrs:
                    continue
                raw[chrom].append((int(p[2]) + 1, int(p[3])))
                n += 1
        self.merged: dict[str, tuple[list[int], list[int]]] = {}
        for chrom, spans in raw.items():
            m = merge_intervals(spans)
            self.merged[chrom] = ([x[0] for x in m], [x[1] for x in m])
        print(f"[PhastConsElemIndex] loaded {n} elements in {time.time() - t0:.2f}s")

    def query_exons(self, chrom: str, exons: list[tuple[int, int]]) -> tuple[float, int]:
        """Return (fraction of exonic bp in conserved elements, has_elem>=10bp)."""
        ms, me = self.merged.get(chrom, ([], []))
        ex_bp = sum(e - s + 1 for s, e in exons)
        if ex_bp <= 0 or not ms:
            return 0.0, 0
        ov = overlap_bp_merged(exons, ms, me)
        return ov / ex_bp, int(ov >= 10)


# ---------------------------------------------------------------------------
# Callable Non-N Intergenic Space & Matched Random Controls
# ---------------------------------------------------------------------------

def build_callable_intergenic_intervals(
    gencode: GencodeIndex,
    fasta_path: Path,
    chrs: list[str],
    gene_pad: int = 1000,
    min_n_run: int = 50,
) -> dict[str, list[tuple[int, int]]]:
    """Return sorted 1-based closed non-N intergenic intervals outside padded GENCODE v46 genes."""
    t0 = time.time()
    fa = pysam.FastaFile(str(fasta_path))
    intergenic: dict[str, list[tuple[int, int]]] = {}
    n_pat = re.compile(r"[Nn]{" + str(min_n_run) + r",}")
    for chrom in chrs:
        if chrom not in fa.references:
            continue
        clen = fa.get_reference_length(chrom)
        seq = fa.fetch(chrom)
        blocked: list[tuple[int, int]] = []
        for m in n_pat.finditer(seq):
            blocked.append((m.start() + 1, m.end()))
        for gs, ge in gencode.gene_spans_by_chr.get(chrom, ()):
            blocked.append((max(1, gs - gene_pad), min(clen, ge + gene_pad)))
        m_blocked = merge_intervals(blocked)
        free: list[tuple[int, int]] = []
        cur = 1
        for bs, be in m_blocked:
            if bs > cur:
                free.append((cur, bs - 1))
            cur = max(cur, be + 1)
        if cur <= clen:
            free.append((cur, clen))
        # Filter to blocks >= 500 bp
        intergenic[chrom] = [(s, e) for s, e in free if (e - s + 1) >= 500]
    fa.close()
    tot_mb = sum(sum(e - s + 1 for s, e in ivs) for ivs in intergenic.values()) / 1e6
    print(f"[IntergenicMask] built across {len(intergenic)} chrs ({tot_mb:.1f} Mb callable intergenic) in {time.time() - t0:.2f}s")
    return intergenic


def sample_matched_intergenic_controls(
    intergenic_by_chr: dict[str, list[tuple[int, int]]],
    template_loci: list[dict[str, Any]],
    n_controls: int = 2000,
    seed: int = 42,
    is_me: bool = True,
) -> list[dict[str, Any]]:
    """Sample chromosome-, strand-, and exon-structure-matched random intergenic loci."""
    rng = random.Random(seed)
    # Precompute cumulative weights per chromosome for placement
    chr_blocks: dict[str, tuple[list[tuple[int, int]], list[int]]] = {}
    for chrom, ivs in intergenic_by_chr.items():
        if not ivs:
            continue
        cum = []
        tot = 0
        for s, e in ivs:
            tot += e - s + 1
            cum.append(tot)
        chr_blocks[chrom] = (ivs, cum)

    valid_templates = [t for t in template_loci if t["chrom"] in chr_blocks]
    if not valid_templates:
        return []

    controls: list[dict[str, Any]] = []
    attempts = 0
    max_attempts = n_controls * 20
    while len(controls) < n_controls and attempts < max_attempts:
        attempts += 1
        tmpl = valid_templates[rng.randrange(len(valid_templates))]
        chrom = tmpl["chrom"]
        strand = tmpl["strand"]
        exons = tmpl["exons"]
        span = exons[-1][1] - exons[0][0] + 1
        ivs, cum = chr_blocks[chrom]
        # Pick weighted random intergenic block that fits the span (if span huge, cap to feasible block)
        r = rng.randrange(cum[-1])
        bidx = bisect.bisect_right(cum, r)
        bs, be = ivs[bidx]
        blen = be - bs + 1
        if blen < span + 200:
            # Try a few blocks matching length
            eligible = [iv for iv in ivs if (iv[1] - iv[0] + 1) >= span + 200]
            if not eligible:
                continue
            bs, be = eligible[rng.randrange(len(eligible))]
        offset = rng.randint(bs + 100, be - span - 100)
        shift = offset - exons[0][0]
        new_exons = [(es + shift, ee + shift) for es, ee in exons]
        new_introns = (
            tuple((new_exons[i][1] + 1, new_exons[i + 1][0] - 1) for i in range(len(new_exons) - 1))
            if len(new_exons) >= 2
            else ()
        )
        controls.append(
            {
                "cohort": "random_intergenic_control",
                "tool": "random_control",
                "locus_id": f"CTRL_{'ME' if is_me else 'SE'}_{len(controls)+1}",
                "chrom": chrom,
                "start": new_exons[0][0],
                "end": new_exons[-1][1],
                "strand": strand,
                "class_code": "ctrl",
                "is_me": int(is_me),
                "n_exons": len(new_exons),
                "spliced_len": sum(e - s + 1 for s, e in new_exons),
                "exons": new_exons,
                "introns": new_introns,
                "is_unique": 0,
                "n_tools_supporting": 0,
            }
        )
    return controls


# ---------------------------------------------------------------------------
# Remote Base-Level Conservation (phyloP100way & phastCons100way) with Caching
# ---------------------------------------------------------------------------

def _bw_worker_batch(args: tuple[str, list[tuple[str, str, list[tuple[int, int]]]]]) -> dict[str, tuple[float | None, float | None]]:
    """
    Worker process: query one BigWig URL for a list of (key, chrom, exons) sorted by (chrom, start).
    Batches nearby exons into <= 50 kb genomic clusters to minimize HTTP range requests while
    preserving 100% exact base-level scores via bw.values(..., numpy=True).
    """
    url, items = args
    results: dict[str, tuple[float | None, float | None]] = {}
    if not items:
        return results

    # Group by chrom
    by_chr: dict[str, list[tuple[str, list[tuple[int, int]]]]] = defaultdict(list)
    for key, chrom, exons in items:
        by_chr[chrom].append((key, exons))

    bw = pyBigWig.open(url)
    try:
        chr_lens = bw.chroms()
        for chrom, clist in by_chr.items():
            clen = chr_lens.get(chrom)
            if not clen:
                for key, _ in clist:
                    results[key] = (None, None)
                continue
            # Flatten individual exons to cluster contiguous windows <= 40 kb
            all_ex: list[tuple[int, int, str]] = []
            for key, exons in clist:
                for es, ee in exons:
                    s0 = max(0, es - 1)
                    e0 = min(clen, ee)
                    if e0 > s0:
                        all_ex.append((s0, e0, key))
            all_ex.sort()
            # Cluster exons within 10 kb gap and max cluster width 80 kb
            clusters: list[tuple[int, int, list[tuple[int, int, str]]]] = []
            for s0, e0, key in all_ex:
                if (
                    clusters
                    and s0 - clusters[-1][1] <= 10_000
                    and (max(clusters[-1][1], e0) - clusters[-1][0]) <= 80_000
                ):
                    cs, ce, members = clusters[-1]
                    clusters[-1] = (cs, max(ce, e0), members)
                    members.append((s0, e0, key))
                else:
                    clusters.append((s0, e0, [(s0, e0, key)]))

            # Accumulate per-key base sum, valid bp count, and max exon mean
            key_sum: dict[str, float] = defaultdict(float)
            key_cnt: dict[str, int] = defaultdict(int)
            key_max_ex: dict[str, float] = {}

            for cs, ce, members in clusters:
                arr = None
                for attempt in range(3):
                    try:
                        arr = bw.values(chrom, cs, ce, numpy=True)
                        break
                    except Exception:
                        time.sleep(0.5 * (attempt + 1))
                        try:
                            bw.close()
                        except Exception:
                            pass
                        bw = pyBigWig.open(url)
                if arr is None or len(arr) == 0:
                    continue
                for s0, e0, key in members:
                    sub = arr[s0 - cs : e0 - cs]
                    valid = sub[~np.isnan(sub)]
                    nv = int(valid.size)
                    if nv > 0:
                        s_val = float(valid.sum())
                        ex_mean = s_val / nv
                        key_sum[key] += s_val
                        key_cnt[key] += nv
                        prev = key_max_ex.get(key)
                        if prev is None or ex_mean > prev:
                            key_max_ex[key] = ex_mean

            for key, _ in clist:
                cnt = key_cnt.get(key, 0)
                if cnt > 0:
                    results[key] = (round(key_sum[key] / cnt, 5), round(key_max_ex[key], 5))
                else:
                    results[key] = (None, None)
    finally:
        try:
            bw.close()
        except Exception:
            pass
    return results


def compute_conservation_scores(
    loci: list[dict[str, Any]],
    cache_path: Path = CONSERVATION_CACHE,
    workers: int = 2,
) -> dict[str, dict[str, float | None]]:
    """
    Compute exact base-level exonic Zoonomia 241-way mammalian phyloP scores for unique exon tuples,
    using a persistent disk cache and polite span-batched remote pyBigWig HTTP range queries.
    """
    cache: dict[str, dict[str, float | None]] = {}
    if cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text())
        except Exception:
            cache = {}

    unique_needed: dict[str, tuple[str, list[tuple[int, int]]]] = {}
    for loc in loci:
        exons = loc["exons"]
        key = f"{loc['chrom']}|" + ",".join(f"{s}-{e}" for s, e in exons)
        loc["_cons_key"] = key
        if key not in cache and key not in unique_needed:
            unique_needed[key] = (loc["chrom"], exons)

    if unique_needed:
        print(
            f"[Conservation] querying {len(unique_needed)} unique exon-chains on Zoonomia 241-way phyloP "
            f"({len(cache)} cached, workers={workers})...",
            flush=True,
        )
        t0 = time.time()
        sorted_items = sorted(
            [(k, c, exs) for k, (c, exs) in unique_needed.items()],
            key=lambda x: (x[1], x[2][0][0]),
        )
        # Process in batches of 4,000 items so cache is checkpointed incrementally
        batch_sz = 4000
        for b_start in range(0, len(sorted_items), batch_sz):
            batch = sorted_items[b_start : b_start + batch_sz]
            n_chunks = min(workers, max(1, len(batch) // 50))
            chunk_size = math.ceil(len(batch) / n_chunks)
            chunks = [batch[i : i + chunk_size] for i in range(0, len(batch), chunk_size)]
            phylop_res: dict[str, tuple[float | None, float | None]] = {}
            if workers <= 1 or len(chunks) == 1:
                phylop_res.update(_bw_worker_batch((ZOONOMIA_PHYLOP241_BW_URL, batch)))
            else:
                with ProcessPoolExecutor(max_workers=workers) as ex:
                    for d in ex.map(_bw_worker_batch, [(ZOONOMIA_PHYLOP241_BW_URL, ch) for ch in chunks]):
                        phylop_res.update(d)
            for key, _, _ in batch:
                pp_m, pp_x = phylop_res.get(key, (None, None))
                cache[key] = {
                    "mean_phylop241": pp_m,
                    "max_exon_phylop241": pp_x,
                }
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(cache))
            print(
                f"[Conservation] checkpoint {min(b_start + batch_sz, len(sorted_items))}/{len(sorted_items)} "
                f"in {time.time() - t0:.1f}s",
                flush=True,
            )
    else:
        print(f"[Conservation] 100% cache hit ({len(cache)} cached entries)", flush=True)

    return cache


def query_ucsc_api_100way_exons(chrom: str, exons: list[tuple[int, int]]) -> dict[str, float | None]:
    """
    Query official UCSC Genome Browser REST API (api.genome.ucsc.edu) for exact base-level
    hg38 phyloP100way and phastCons100way scores across a case-study transcript's exons.
    """
    out: dict[str, float | None] = {
        "mean_phylop100": None,
        "max_exon_phylop100": None,
        "mean_phastcons100": None,
        "max_exon_phastcons100": None,
    }
    for track, k_mean, k_max in [
        ("phyloP100way", "mean_phylop100", "max_exon_phylop100"),
        ("phastCons100way", "mean_phastcons100", "max_exon_phastcons100"),
    ]:
        tot_sum = 0.0
        tot_cnt = 0
        max_ex: float | None = None
        for es, ee in exons:
            url = f"{UCSC_API_BASE}?genome=hg38;track={track};chrom={chrom};start={es - 1};end={ee}"
            try:
                with urllib.request.urlopen(url, timeout=15) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                pts = data.get(track, [])
                if pts:
                    # Each record has start, end, value
                    ex_sum = 0.0
                    ex_cnt = 0
                    for pt in pts:
                        ln = int(pt["end"]) - int(pt["start"])
                        if ln > 0:
                            ex_sum += float(pt["value"]) * ln
                            ex_cnt += ln
                    if ex_cnt > 0:
                        ex_m = ex_sum / ex_cnt
                        tot_sum += ex_sum
                        tot_cnt += ex_cnt
                        if max_ex is None or ex_m > max_ex:
                            max_ex = ex_m
            except Exception:
                continue
        if tot_cnt > 0:
            out[k_mean] = round(tot_sum / tot_cnt, 5)
            out[k_max] = round(max_ex, 5) if max_ex is not None else None
    return out


# ---------------------------------------------------------------------------
# Matched Nascent Pol II Active Transcription Confirmation
# ---------------------------------------------------------------------------

def score_nascent_pol2_for_cohort(
    cohort: str,
    loci: list[dict[str, Any]],
    control_me: list[dict[str, Any]],
    control_se: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Measure strand-matched active RNA Pol II transcription (promoter & gene-body RPKM + read counts)
    for all loci on a nascent-paired cohort vs. matched random intergenic controls.
    """
    cfg = NASCENT_COHORT_CONFIG.get(cohort)
    if not cfg:
        return {}
    bams = [b for b in cfg["bams"] if b.exists()]
    if not bams:
        return {}
    sense = bool(cfg["sense"])

    # Determine chromosomes present in loci
    chrs = sorted({loc["chrom"] for loc in loci})
    # Open BAMs and sum mapped primary reads on target chrs for RPKM normalization
    bam_handles = [pysam.AlignmentFile(str(b), "rb") for b in bams]
    total_mapped = 0
    for bf in bam_handles:
        for c in chrs:
            if c in bf.references:
                total_mapped += bf.count(contig=c, read_callback="nofilter")
    # Effective library size in millions (estimate primary mapped; using total_mapped is exact for single-end)
    lib_m = max(1e-6, total_mapped / 1e6)

    def count_sense_reads(chrom: str, start: int, end: int, strand: str, handles, is_sense: bool) -> int:
        if end <= start:
            return 0
        # Want reads whose inferred transcription strand == strand
        # If is_sense: '+' => not is_reverse, '-' => is_reverse
        # If not is_sense: '+' => is_reverse, '-' => not is_reverse
        want_rev = (strand == "-") if is_sense else (strand == "+")
        cnt = 0
        for bf in handles:
            if chrom not in bf.references:
                continue
            for r in bf.fetch(chrom, max(0, start - 1), end):
                if r.is_unmapped or r.is_secondary or r.is_supplementary or r.is_duplicate:
                    continue
                if r.is_paired and r.is_read2:
                    continue
                if r.is_reverse == want_rev:
                    cnt += 1
        return cnt

    def score_list(items: list[dict[str, Any]], handles, is_sense: bool, prefix: str = "nasc") -> None:
        for loc in items:
            c, st = loc["chrom"], loc["strand"]
            s, e = loc["start"], loc["end"]
            if st not in ("+", "-"):
                loc[f"{prefix}_prom_reads"] = 0
                loc[f"{prefix}_prom_rpkm"] = 0.0
                loc[f"{prefix}_body_reads"] = 0
                loc[f"{prefix}_body_rpkm"] = 0.0
                loc[f"{prefix}_total_reads"] = 0
                continue
            tss = s if st == "+" else e
            if st == "+":
                ps, pe = max(1, tss - 100), tss + 400
                bs, be = (tss + 250, e) if (e - s >= 750) else (s, e)
            else:
                ps, pe = max(1, tss - 400), tss + 100
                bs, be = (s, tss - 250) if (e - s >= 750) else (s, e)

            pr = count_sense_reads(c, ps, pe, st, handles, is_sense)
            br = count_sense_reads(c, bs, be, st, handles, is_sense)
            plen_kb = max(0.1, (pe - ps + 1) / 1000.0)
            blen_kb = max(0.1, (be - bs + 1) / 1000.0)
            loc[f"{prefix}_prom_reads"] = pr
            loc[f"{prefix}_prom_rpkm"] = round(pr / (plen_kb * lib_m), 4)
            loc[f"{prefix}_body_reads"] = br
            loc[f"{prefix}_body_rpkm"] = round(br / (blen_kb * lib_m), 4)
            loc[f"{prefix}_total_reads"] = pr + br

    t0 = time.time()
    # Filter controls to target chrs
    ctrl_me_sub = [dict(x) for x in control_me if x["chrom"] in chrs]
    ctrl_se_sub = [dict(x) for x in control_se if x["chrom"] in chrs]

    score_list(ctrl_me_sub, bam_handles, sense, "nasc")
    score_list(ctrl_se_sub, bam_handles, sense, "nasc")
    score_list(loci, bam_handles, sense, "nasc")

    for bf in bam_handles:
        bf.close()

    # Calibrate 95th percentile random intergenic background thresholds separately for ME and SE
    p95_me_body = float(np.percentile([x["nasc_body_rpkm"] for x in ctrl_me_sub], 95)) if ctrl_me_sub else 0.1
    p95_me_prom = float(np.percentile([x["nasc_prom_rpkm"] for x in ctrl_me_sub], 95)) if ctrl_me_sub else 0.5
    p95_se_body = float(np.percentile([x["nasc_body_rpkm"] for x in ctrl_se_sub], 95)) if ctrl_se_sub else 0.1
    p95_se_prom = float(np.percentile([x["nasc_prom_rpkm"] for x in ctrl_se_sub], 95)) if ctrl_se_sub else 0.5

    def call_active(items: list[dict[str, Any]], p95_b: float, p95_p: float) -> None:
        for loc in items:
            active_bg95 = (
                (loc["nasc_body_reads"] >= 3 and loc["nasc_body_rpkm"] > p95_b)
                or (loc["nasc_prom_reads"] >= 3 and loc["nasc_prom_rpkm"] > p95_p)
            )
            active_5reads = (loc["nasc_total_reads"] >= 5)
            loc["nasc_active_pol2"] = int(active_bg95)
            loc["nasc_active_5reads"] = int(active_5reads)

    call_active(ctrl_me_sub, p95_me_body, p95_me_prom)
    call_active(ctrl_se_sub, p95_se_body, p95_se_prom)
    for loc in loci:
        p95_b, p95_p = (p95_me_body, p95_me_prom) if loc["is_me"] else (p95_se_body, p95_se_prom)
        call_active([loc], p95_b, p95_p)

    # Optional GRO-cap promoter signal for GM12878
    if "grocap_bams" in cfg:
        gc_bams = [b for b in cfg["grocap_bams"] if b.exists()]
        if gc_bams:
            gc_handles = [pysam.AlignmentFile(str(b), "rb") for b in gc_bams]
            gc_sense = bool(cfg.get("grocap_sense", True))
            for items in (ctrl_me_sub, ctrl_se_sub, loci):
                for loc in items:
                    c, st = loc["chrom"], loc["strand"]
                    tss = loc["start"] if st == "+" else loc["end"]
                    loc["grocap_tss250_reads"] = (
                        count_sense_reads(c, max(1, tss - 250), tss + 250, st, gc_handles, gc_sense)
                        if st in ("+", "-")
                        else 0
                    )
            for bf in gc_handles:
                bf.close()

    print(
        f"[NascentPol2] {cohort}: {len(loci)} loci scored in {time.time() - t0:.1f}s "
        f"(lib={lib_m:.2f}M, bg95 ME body={p95_me_body:.3f}/prom={p95_me_prom:.3f})"
    )
    return {
        "cohort": cohort,
        "assay": cfg["assay"],
        "orthogonal_to_joint": cfg["orthogonal_to_joint"],
        "total_mapped_reads_on_chrs": int(total_mapped),
        "bg95_me_body_rpkm": round(p95_me_body, 4),
        "bg95_me_prom_rpkm": round(p95_me_prom, 4),
        "bg95_se_body_rpkm": round(p95_se_body, 4),
        "bg95_se_prom_rpkm": round(p95_se_prom, 4),
        "ctrl_me": ctrl_me_sub,
        "ctrl_se": ctrl_se_sub,
    }


# ---------------------------------------------------------------------------
# Module E: Confluence Mechanistic Metadata & Kinetics
# ---------------------------------------------------------------------------

def eval_confluence_kinetics(gencode: GencodeIndex, chrs_test: set[str]) -> dict[str, Any]:
    """
    Evaluate Confluence's own mechanistic metadata (identifiability, safe_core_frac,
    nascent_matched, relative_half_life, cotx_splicing_eff, synthesis_rate, conf)
    on annotated protein-coding, annotated lncRNA, novel ME (u/x/i), and novel SE genes.
    """
    rows_out: list[dict[str, Any]] = []
    stats_out: dict[str, Any] = {"cohorts": {}, "pooled_nascent_paired": {}}

    pooled_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)

    cohort_modes = [
        ("gm12878_test_chrs", "confluence_joint", chrs_test),
        ("hct116_test_chrs", "confluence_joint", chrs_test),
        ("a549_test_chrs", "confluence_joint", chrs_test),
        ("gm12878_test_chrs", "confluence_rna", chrs_test),
        ("hct116_test_chrs", "confluence_rna", chrs_test),
        ("a549_test_chrs", "confluence_rna", chrs_test),
        ("k562_test_chrs", "confluence_rna", chrs_test),
        ("testis_test_chrs", "confluence_rna", chrs_test),
        ("brain_cortex_test_chrs", "confluence_rna", chrs_test),
        ("hetero_panel_n12", "confluence_joint", chrs_test),
        ("hetero_panel_n12", "confluence_rna", chrs_test),
        ("h1_hesc_test_chrs", "confluence_rna", chrs_test),
        ("heart_test_chrs", "confluence_rna", chrs_test),
        ("liver_test_chrs", "confluence_rna", chrs_test),
    ]

    for cohort, mode, target_chrs in cohort_modes:
        gtf = tool_gtf_path(cohort, mode)
        if gtf is None:
            continue
        tx_attrs: dict[str, tuple[str, str, dict[str, str]]] = {}
        tx_exons: dict[str, list[tuple[int, int]]] = defaultdict(list)
        with open_text(gtf) as f:
            for line in f:
                if not line or line.startswith("#"):
                    continue
                p = line.split("\t")
                if len(p) < 9 or p[0] not in target_chrs:
                    continue
                if p[2] not in ("transcript", "exon"):
                    continue
                a = parse_gtf_attrs(p[8])
                tid = a.get("transcript_id")
                if not tid:
                    continue
                if p[2] == "transcript":
                    tx_attrs[tid] = (p[0], p[6], a)
                else:
                    tx_exons[tid].append((int(p[3]), int(p[4])))

        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for tid, (chrom, strand, a) in tx_attrs.items():
            exs = sorted(tx_exons[tid])
            if not exs:
                continue
            cat, _ = gencode.classify_transcript(chrom, strand, exs)
            is_me = len(exs) >= 2
            rec = {
                "ident": float(a["identifiability"]) if "identifiability" in a else None,
                "safe_core": float(a["safe_core_frac"]) if "safe_core_frac" in a else None,
                "conf": float(a["conf"]) if "conf" in a else None,
                "tpm": float(a["TPM"]) if "TPM" in a else None,
                "nascent_matched": a.get("nascent_matched") == "true",
                "half_life": float(a["relative_half_life"]) if "relative_half_life" in a else None,
                "cotx_sp": float(a["cotx_splicing_eff"]) if "cotx_splicing_eff" in a else None,
                "synth": float(a["synthesis_rate"]) if "synthesis_rate" in a else None,
                "pause_idx": float(a["pause_index"]) if "pause_index" in a else None,
                "is_me": is_me,
                "cat": cat,
            }
            if cat == "annot_pc" and is_me:
                gkeys = ["annot_pc_ME"]
            elif cat == "annot_lnc" and is_me:
                gkeys = ["annot_lnc_ME"]
            elif cat.startswith("novel_") and is_me:
                gkeys = ["novel_ME", f"{cat}_ME"]
            elif cat.startswith("novel_") and not is_me:
                gkeys = ["novel_SE", f"{cat}_SE"]
            else:
                gkeys = []
            for gk in gkeys:
                groups[gk].append(rec)
                if mode == "confluence_joint" and cohort in ("gm12878_test_chrs", "hct116_test_chrs", "a549_test_chrs"):
                    pooled_groups[gk].append(rec)

        def summarize_group(recs: list[dict[str, Any]]) -> dict[str, Any]:
            if not recs:
                return {"n": 0}
            idents = [r["ident"] for r in recs if r["ident"] is not None]
            safes = [r["safe_core"] for r in recs if r["safe_core"] is not None]
            confs = [r["conf"] for r in recs if r["conf"] is not None]
            tpms = [r["tpm"] for r in recs if r["tpm"] is not None]
            nm = [r["nascent_matched"] for r in recs]
            hls = [r["half_life"] for r in recs if r["nascent_matched"] and r["half_life"] is not None and r["half_life"] > 0]
            cses = [
                r["cotx_sp"]
                for r in recs
                if r["is_me"] and r["nascent_matched"] and r["cotx_sp"] is not None and r["cotx_sp"] > 0
            ]
            synths = [r["synth"] for r in recs if r["nascent_matched"] and r["synth"] is not None and r["synth"] > 0]
            return {
                "n": len(recs),
                "ident_mean": round(float(np.mean(idents)), 4) if idents else None,
                "ident_median": round(float(np.median(idents)), 4) if idents else None,
                "ident_pct_exact1": round(float(np.mean(np.array(idents) >= 0.9999) * 100), 2) if idents else None,
                "safe_core_mean": round(float(np.mean(safes)), 4) if safes else None,
                "safe_core_pct_exact1": round(float(np.mean(np.array(safes) >= 0.9999) * 100), 2) if safes else None,
                "conf_median": round(float(np.median(confs)), 4) if confs else None,
                "tpm_median": round(float(np.median(tpms)), 3) if tpms else None,
                "nascent_matched_pct": round(float(np.mean(nm) * 100), 2),
                "half_life_n": len(hls),
                "half_life_median": round(float(np.median(hls)), 4) if hls else None,
                "half_life_iqr": (
                    [round(float(np.percentile(hls, 25)), 4), round(float(np.percentile(hls, 75)), 4)]
                    if hls
                    else None
                ),
                "cotx_sp_n": len(cses),
                "cotx_sp_median": round(float(np.median(cses)), 4) if cses else None,
                "cotx_sp_mean": round(float(np.mean(cses)), 4) if cses else None,
                "synth_n": len(synths),
                "synth_median": round(float(np.median(synths)), 4) if synths else None,
            }

        c_key = f"{cohort}__{mode}"
        c_dict: dict[str, Any] = {}
        for gk in ("annot_pc_ME", "annot_lnc_ME", "novel_ME", "novel_u_ME", "novel_x_ME", "novel_i_ME", "novel_SE"):
            sg = summarize_group(groups[gk])
            c_dict[gk] = sg
            rows_out.append({"cohort": cohort, "mode": mode, "group": gk, **{k: v for k, v in sg.items() if k != "half_life_iqr"}})

        # Statistical tests for half-life & cotx_sp on joint runs
        if mode == "confluence_joint":
            def get_vals(gk: str, field_name: str, require_me: bool = False) -> list[float]:
                return [
                    r[field_name]
                    for r in groups[gk]
                    if r["nascent_matched"]
                    and (not require_me or r["is_me"])
                    and r[field_name] is not None
                    and r[field_name] > 0
                ]

            pc_hl = get_vals("annot_pc_ME", "half_life")
            lnc_hl = get_vals("annot_lnc_ME", "half_life")
            nov_hl = get_vals("novel_ME", "half_life")
            if len(pc_hl) >= 10 and len(nov_hl) >= 10:
                c_dict["mwu_half_life_novelME_vs_pc_p"] = float(mannwhitneyu(nov_hl, pc_hl, alternative="two-sided").pvalue)
            if len(lnc_hl) >= 10 and len(nov_hl) >= 10:
                c_dict["mwu_half_life_novelME_vs_lnc_p"] = float(mannwhitneyu(nov_hl, lnc_hl, alternative="two-sided").pvalue)
            pc_sp = get_vals("annot_pc_ME", "cotx_sp", True)
            lnc_sp = get_vals("annot_lnc_ME", "cotx_sp", True)
            nov_sp = get_vals("novel_ME", "cotx_sp", True)
            if len(pc_sp) >= 10 and len(nov_sp) >= 10:
                c_dict["mwu_cotx_sp_novelME_vs_pc_p"] = float(mannwhitneyu(nov_sp, pc_sp, alternative="two-sided").pvalue)
            if len(lnc_sp) >= 10 and len(nov_sp) >= 10:
                c_dict["mwu_cotx_sp_novelME_vs_lnc_p"] = float(mannwhitneyu(nov_sp, lnc_sp, alternative="two-sided").pvalue)

        stats_out["cohorts"][c_key] = c_dict

    # Pooled summary across the 3 core nascent-paired cohorts (GM12878, HCT116, A549 confluence_joint)
    for gk in ("annot_pc_ME", "annot_lnc_ME", "novel_ME", "novel_u_ME", "novel_x_ME", "novel_i_ME", "novel_SE"):
        recs = pooled_groups[gk]
        if not recs:
            continue
        idents = [r["ident"] for r in recs if r["ident"] is not None]
        safes = [r["safe_core"] for r in recs if r["safe_core"] is not None]
        hls = [r["half_life"] for r in recs if r["nascent_matched"] and r["half_life"] is not None and r["half_life"] > 0]
        cses = [
            r["cotx_sp"]
            for r in recs
            if r["is_me"] and r["nascent_matched"] and r["cotx_sp"] is not None and r["cotx_sp"] > 0
        ]
        sg = {
            "n": len(recs),
            "ident_mean": round(float(np.mean(idents)), 4) if idents else None,
            "ident_pct_exact1": round(float(np.mean(np.array(idents) >= 0.9999) * 100), 2) if idents else None,
            "safe_core_mean": round(float(np.mean(safes)), 4) if safes else None,
            "safe_core_pct_exact1": round(float(np.mean(np.array(safes) >= 0.9999) * 100), 2) if safes else None,
            "nascent_matched_pct": round(float(np.mean([r["nascent_matched"] for r in recs]) * 100), 2),
            "half_life_n": len(hls),
            "half_life_median": round(float(np.median(hls)), 4) if hls else None,
            "cotx_sp_n": len(cses),
            "cotx_sp_median": round(float(np.median(cses)), 4) if cses else None,
            "cotx_sp_mean": round(float(np.mean(cses)), 4) if cses else None,
        }
        stats_out["pooled_nascent_paired"][gk] = sg
        rows_out.append({"cohort": "POOLED_3_NASCENT", "mode": "confluence_joint", "group": gk, **sg})

    # Pooled MWU tests
    pc_hl = [r["half_life"] for r in pooled_groups["annot_pc_ME"] if r["nascent_matched"] and r["half_life"] and r["half_life"] > 0]
    lnc_hl = [r["half_life"] for r in pooled_groups["annot_lnc_ME"] if r["nascent_matched"] and r["half_life"] and r["half_life"] > 0]
    nov_hl = [r["half_life"] for r in pooled_groups["novel_ME"] if r["nascent_matched"] and r["half_life"] and r["half_life"] > 0]
    if len(pc_hl) >= 10 and len(nov_hl) >= 10:
        stats_out["pooled_nascent_paired"]["mwu_half_life_novelME_vs_pc_p"] = float(
            mannwhitneyu(nov_hl, pc_hl, alternative="two-sided").pvalue
        )
        stats_out["pooled_nascent_paired"]["half_life_ratio_pc_over_novelME"] = round(
            float(np.median(pc_hl) / np.median(nov_hl)), 2
        )
    if len(lnc_hl) >= 10 and len(nov_hl) >= 10:
        stats_out["pooled_nascent_paired"]["mwu_half_life_novelME_vs_lnc_p"] = float(
            mannwhitneyu(nov_hl, lnc_hl, alternative="two-sided").pvalue
        )
    stats_out["rows"] = rows_out
    return stats_out


# ---------------------------------------------------------------------------
# Parse @novalgene-core's Candidate Loci TSV & Reconstruct Exact Exons
# ---------------------------------------------------------------------------

def parse_introns_field(raw: str) -> list[tuple[int, int]]:
    if not raw or raw in (".", "NA", "None", "[]"):
        return []
    out = []
    for tok in re.split(r"[;,]", raw.strip()):
        tok = tok.strip()
        if not tok:
            continue
        m = re.match(r"^\(?(\d+)\s*[-:]\s*(\d+)\)?$", tok)
        if m:
            out.append((int(m.group(1)), int(m.group(2))))
    out.sort()
    return out


def reconstruct_exons(start: int, end: int, introns: list[tuple[int, int]], expected_spliced_len: int | None) -> list[tuple[int, int]]:
    """
    Reconstruct 1-based closed exon intervals from (start, end, introns).
    Automatically detects whether introns are 1-based closed (e1_end+1, e2_start-1)
    or junction-boundary (e1_end, e2_start) by checking against expected_spliced_len.
    """
    if not introns:
        return [(start, end)]

    # Hypothesis 1: introns are 1-based closed [e1_end+1, e2_start-1] (standard GTF intron coords)
    ex1: list[tuple[int, int]] = []
    cur = start
    valid1 = True
    for is_, ie_ in introns:
        if is_ - 1 < cur:
            valid1 = False
            break
        ex1.append((cur, is_ - 1))
        cur = ie_ + 1
    if valid1 and cur <= end:
        ex1.append((cur, end))
    else:
        valid1 = False

    # Hypothesis 2: introns are 0-based or donor-acceptor [e1_end, e2_start]
    ex2: list[tuple[int, int]] = []
    cur = start
    valid2 = True
    for is_, ie_ in introns:
        if is_ < cur:
            valid2 = False
            break
        ex2.append((cur, is_))
        cur = ie_
    if valid2 and cur <= end:
        ex2.append((cur, end))
    else:
        valid2 = False

    if expected_spliced_len is not None and expected_spliced_len > 0:
        len1 = sum(e - s + 1 for s, e in ex1) if valid1 else -1
        len2 = sum(e - s + 1 for s, e in ex2) if valid2 else -1
        if len1 == expected_spliced_len:
            return ex1
        if len2 == expected_spliced_len:
            return ex2
        if valid1 and abs(len1 - expected_spliced_len) <= abs(len2 - expected_spliced_len):
            return ex1
        if valid2:
            return ex2
    return ex1 if valid1 else (ex2 if valid2 else [(start, end)])


def load_candidate_tsv(tsv_path: Path) -> list[dict[str, Any]]:
    loci: list[dict[str, Any]] = []
    with open_text(tsv_path) as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            chrom = row["chrom"]
            start = int(row["start"])
            end = int(row["end"])
            strand = row["strand"]
            is_me = int(str(row.get("is_me", "0")).lower() in ("1", "true", "yes"))
            spliced_len = int(float(row.get("spliced_len", end - start + 1)))
            introns_raw = parse_introns_field(row.get("introns", ""))
            # If explicit exons column exists, use it; otherwise reconstruct from start/end/introns
            if "exons" in row and row["exons"]:
                exons = parse_introns_field(row["exons"])
            else:
                exons = reconstruct_exons(start, end, introns_raw, spliced_len)
            introns = (
                tuple((exons[i][1] + 1, exons[i + 1][0] - 1) for i in range(len(exons) - 1))
                if len(exons) >= 2
                else ()
            )
            loci.append(
                {
                    "cohort": row["cohort"],
                    "tool": row["tool"],
                    "locus_id": row["locus_id"],
                    "chrom": chrom,
                    "start": start,
                    "end": end,
                    "strand": strand,
                    "class_code": row["class_code"],
                    "is_me": is_me,
                    "n_exons": int(row.get("n_exons", len(exons))),
                    "spliced_len": sum(e - s + 1 for s, e in exons),
                    "exons": exons,
                    "introns": introns,
                    "is_unique": int(str(row.get("is_unique", "0")).lower() in ("1", "true", "yes")),
                    "n_tools_supporting": int(row.get("n_tools_supporting", 1)),
                    "pb_exact": int(str(row.get("pb_exact", "0")).lower() in ("1", "true", "yes")),
                    "pb_junc": int(str(row.get("pb_junc", "0")).lower() in ("1", "true", "yes")),
                    "pb_locus": int(str(row.get("pb_locus", "0")).lower() in ("1", "true", "yes")),
                    "tss_50": int(str(row.get("tss_50", "0")).lower() in ("1", "true", "yes")),
                    "tes_50": int(str(row.get("tes_50", "0")).lower() in ("1", "true", "yes")),
                    "has_pas": int(str(row.get("has_pas", "0")).lower() in ("1", "true", "yes")),
                    "is_atract": int(str(row.get("is_atract", "0")).lower() in ("1", "true", "yes")),
                    "n_evidences": int(row.get("n_evidences", 0)),
                    "score_or_tpm": float(row.get("score_or_tpm", 0.0) or 0.0),
                    "is_unique_strict_all": int(str(row.get("is_unique_strict_all", row.get("is_unique", "0"))).lower() in ("1", "true", "yes")),
                    "ic_is_unique": int(str(row.get("ic_is_unique", "0")).lower() in ("1", "true", "yes")),
                    "is_strand_flip_splice": int(str(row.get("is_strand_flip_splice", "0")).lower() in ("1", "true", "yes")),
                    "se_sample_weight": float(row.get("se_sample_weight", 1.0) or 1.0),
                }
            )
    # Verify exon reconstruction accuracy on ME loci
    me_loci = [x for x in loci if x["is_me"]]
    exact_ex = sum(1 for x in me_loci if len(x["exons"]) == x["n_exons"])
    print(f"[LoadTSV] loaded {len(loci)} loci ({len(me_loci)} ME, exon-count exact={exact_ex}/{len(me_loci)})")
    return loci


# ---------------------------------------------------------------------------
# Aggregation & Statistical Testing
# ---------------------------------------------------------------------------

def summarize_stratum(
    items: list[dict[str, Any]],
    ctrl_items: list[dict[str, Any]] | None = None,
    has_nascent: bool = False,
) -> dict[str, Any]:
    n = len(items)
    if n == 0:
        return {"n_loci": 0}

    weights = np.array([float(x.get("se_sample_weight", 1.0)) for x in items], dtype=float)
    w_sum = float(weights.sum())
    is_weighted = bool(np.any(weights > 1.0001))

    def pct(key: str) -> float:
        vals = np.array([int(x.get(key, 0)) for x in items], dtype=float)
        return round(float((vals * weights).sum() / w_sum * 100.0), 2)

    def fisher_vs_ctrl(key: str) -> tuple[float | None, float | None]:
        if not ctrl_items:
            return None, None
        # Use unweighted observed counts for exact Fisher test (conservative on subsampled SE; exact on 100% ME)
        a = sum(int(x.get(key, 0)) for x in items)
        b = n - a
        c = sum(int(x.get(key, 0)) for x in ctrl_items)
        d = len(ctrl_items) - c
        rate_i = float((np.array([int(x.get(key, 0)) for x in items], dtype=float) * weights).sum() / w_sum)
        rate_c = c / len(ctrl_items)
        fe = round(rate_i / rate_c, 3) if rate_c > 0 else (None if rate_i == 0 else float("inf"))
        _, p = fisher_exact([[a, b], [c, d]], alternative="two-sided")
        return fe, float(p)

    # Conservation values (Zoonomia 241-way mammalian phyloP + local 100% phastConsElements100way)
    pp = [x["mean_phylop241"] for x in items if x.get("mean_phylop241") is not None]
    pp_max = [x["max_exon_phylop241"] for x in items if x.get("max_exon_phylop241") is not None]
    pce_frac = np.array([x["phastcons_elem_bp_frac"] for x in items], dtype=float)

    out: dict[str, Any] = {
        "n_loci": n,
        "n_loci_weighted": round(w_sum, 1) if is_weighted else n,
        # RefSeq
        "refseq_all_locus_pct": pct("refseq_all_locus"),
        "refseq_all_junc_pct": pct("refseq_all_junc"),
        "refseq_all_exact_ic_pct": pct("refseq_all_exact_ic"),
        "refseq_cur_locus_pct": pct("refseq_cur_locus"),
        "refseq_cur_junc_pct": pct("refseq_cur_junc"),
        # ENCODE cCRE V4
        "ccre_pls_250_pct": pct("ccre_pls_250"),
        "ccre_pls_500_pct": pct("ccre_pls_500"),
        "ccre_prom_250_pct": pct("ccre_prom_250"),
        "ccre_prom_500_pct": pct("ccre_prom_500"),
        "ccre_pels_250_pct": pct("ccre_pels_250"),
        "ccre_pels_500_pct": pct("ccre_pels_500"),
        "ccre_dels_250_pct": pct("ccre_dels_250"),
        "ccre_dels_500_pct": pct("ccre_dels_500"),
        "ccre_prom_enh_250_pct": pct("ccre_prom_enh_250"),
        "ccre_prom_enh_500_pct": pct("ccre_prom_enh_500"),
        "ccre_any_250_pct": pct("ccre_any_250"),
        "ccre_any_500_pct": pct("ccre_any_500"),
        # UCSC phastConsElements100way (100% coverage across all loci)
        "phastcons_elem_any_pct": pct("has_phastcons_elem"),
        "phastcons_elem_mean_bp_pct": round(float((pce_frac * weights).sum() / w_sum * 100.0), 2),
        # Exact base-level Zoonomia 241-way mammalian phyloP
        "n_phylop241_scored": len(pp),
        "phylop241_mean": round(float(np.mean(pp)), 4) if pp else None,
        "phylop241_median": round(float(np.median(pp)), 4) if pp else None,
        "phylop241_ge05_pct": round(float(np.mean(np.array(pp) >= 0.5) * 100.0), 2) if pp else None,
        "phylop241_ge1_pct": round(float(np.mean(np.array(pp) >= 1.0) * 100.0), 2) if pp else None,
        "max_exon_phylop241_ge1_pct": round(float(np.mean(np.array(pp_max) >= 1.0) * 100.0), 2) if pp_max else None,
        "max_exon_phylop241_ge15_pct": round(float(np.mean(np.array(pp_max) >= 1.5) * 100.0), 2) if pp_max else None,
    }

    if ctrl_items:
        for k, tag in [
            ("ccre_pls_250", "pls250"),
            ("ccre_prom_250", "prom250"),
            ("ccre_prom_enh_250", "pe250"),
            ("ccre_prom_enh_500", "pe500"),
            ("has_phastcons_elem", "pce"),
        ]:
            fe, pv = fisher_vs_ctrl(k)
            out[f"{tag}_fold_vs_ctrl"] = fe
            out[f"{tag}_fisher_p_vs_ctrl"] = pv

        ctrl_pp = [x["mean_phylop241"] for x in ctrl_items if x.get("mean_phylop241") is not None]
        ctrl_pce = [x["phastcons_elem_bp_frac"] for x in ctrl_items]
        if len(pp) >= 5 and len(ctrl_pp) >= 5:
            out["phylop241_mwu_p_vs_ctrl"] = float(mannwhitneyu(pp, ctrl_pp, alternative="two-sided").pvalue)
        if len(pce_frac) >= 5 and len(ctrl_pce) >= 5:
            out["pce_bp_mwu_p_vs_ctrl"] = float(mannwhitneyu(pce_frac, ctrl_pce, alternative="two-sided").pvalue)

    if has_nascent:
        n_nasc = [x for x in items if "nasc_active_pol2" in x]
        if n_nasc:
            nw = np.array([float(x.get("se_sample_weight", 1.0)) for x in n_nasc], dtype=float)
            nw_sum = float(nw.sum())
            out["nasc_n_eval"] = len(n_nasc)
            out["nasc_active_pol2_pct"] = round(
                float((np.array([x["nasc_active_pol2"] for x in n_nasc], dtype=float) * nw).sum() / nw_sum * 100.0), 2
            )
            out["nasc_active_5reads_pct"] = round(
                float((np.array([x["nasc_active_5reads"] for x in n_nasc], dtype=float) * nw).sum() / nw_sum * 100.0), 2
            )
            out["nasc_body_rpkm_median"] = round(float(np.median([x["nasc_body_rpkm"] for x in n_nasc])), 4)
            out["nasc_prom_rpkm_median"] = round(float(np.median([x["nasc_prom_rpkm"] for x in n_nasc])), 4)
            if "grocap_tss250_reads" in n_nasc[0]:
                out["grocap_tss250_ge3_pct"] = round(
                    float((np.array([int(x["grocap_tss250_reads"] >= 3) for x in n_nasc], dtype=float) * nw).sum() / nw_sum * 100.0),
                    2,
                )
            if ctrl_items and "nasc_active_pol2" in ctrl_items[0]:
                fe, pv = fisher_vs_ctrl("nasc_active_pol2")
                out["nasc_active_fold_vs_ctrl"] = fe
                out["nasc_active_fisher_p_vs_ctrl"] = pv
                out["nasc_body_rpkm_mwu_p_vs_ctrl"] = float(
                    mannwhitneyu(
                        [x["nasc_body_rpkm"] for x in n_nasc],
                        [x["nasc_body_rpkm"] for x in ctrl_items],
                        alternative="two-sided",
                    ).pvalue
                )
    return out


# ---------------------------------------------------------------------------
# Module F: Direct Raw-File Discovery & Verification of Confluence-Unique Case Studies
# ---------------------------------------------------------------------------

def parse_gtf_tx_map(gtf_path: Path, chrs: set[str] | None = None) -> list[dict[str, Any]]:
    tx_meta: dict[str, tuple[str, str, dict[str, str]]] = {}
    tx_exons: dict[str, list[tuple[int, int]]] = defaultdict(list)
    with open_text(gtf_path) as f:
        for line in f:
            if not line or line.startswith("#"):
                continue
            p = line.split("\t")
            if len(p) < 9:
                continue
            chrom = p[0]
            if chrs is not None and chrom not in chrs:
                continue
            if p[2] not in ("transcript", "exon"):
                continue
            a = parse_gtf_attrs(p[8])
            tid = a.get("transcript_id")
            if not tid:
                continue
            if p[2] == "transcript":
                tx_meta[tid] = (chrom, p[6], a)
            else:
                tx_exons[tid].append((int(p[3]), int(p[4])))
    out = []
    for tid, exs in tx_exons.items():
        exs.sort()
        if tid in tx_meta:
            chrom, strand, a = tx_meta[tid]
        else:
            continue
        introns = tuple((exs[i][1] + 1, exs[i + 1][0] - 1) for i in range(len(exs) - 1)) if len(exs) >= 2 else ()
        out.append(
            {
                "transcript_id": tid,
                "gene_id": a.get("gene_id", ""),
                "chrom": chrom,
                "strand": strand,
                "start": exs[0][0],
                "end": exs[-1][1],
                "exons": exs,
                "introns": introns,
                "attrs": a,
            }
        )
    return out


def verify_and_extract_case_studies(
    gencode: GencodeIndex,
    refseq: RefSeqIndex,
    ccre: CcreIndex,
    pce: PhastConsElemIndex,
    chrs_test: set[str],
    n_target: int = 8,
) -> list[dict[str, Any]]:
    """
    Directly scan Confluence assemblies across multiple human cohorts against RAW GENCODE v46,
    RAW SOTA assembler GTFs (requiring strictly ZERO same-strand exon overlap in all 5 SOTA
    baselines), RAW PacBio Iso-Seq GTFs/BAMs, RAW CAGE/PRO-cap BEDs, RAW PolyASite 2.0 BED,
    RAW ENCODE cCRE V4, RAW RefSeq, RAW GRCh38 FASTA (canonical splice motifs, PAS hexamer,
    non-A-tract, ORF), RAW nascent Pol II BAMs, and RAW remote phyloP100way/phastCons100way!
    """
    print("[CaseStudies] Scanning strictly Confluence-unique novel ME genes directly from raw files...")

    # Load PolyASite 2.0 indexed by (chrom, strand) with full cluster metadata
    all_case_chrs = (
        set(gencode.loaded_chrs)
        if gencode.loaded_chrs is not None
        else ({f"chr{i}" for i in range(1, 23)} | {"chrX"})
    )
    polya_bins: dict[tuple[str, str, int], list[tuple[int, int, int, str, str]]] = defaultdict(list)
    with open_text(POLYASITE_BED) as f:
        for line in f:
            if not line or line.startswith("#"):
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) < 6 or p[0] not in all_case_chrs:
                continue
            chrom = p[0]
            s, e = int(p[1]) + 1, int(p[2])
            cid = p[3]
            st = p[5]
            pas_info = p[10] if len(p) > 10 else ""
            rep = int(cid.split(":")[1]) if ":" in cid and cid.split(":")[1].isdigit() else (s + e) // 2
            for b in range(s // BIN_SIZE, e // BIN_SIZE + 1):
                polya_bins[(chrom, st, b)].append((s, e, rep, cid, pas_info))

    fa = pysam.FastaFile(str(GENOME_FA))

    # Candidate cohorts (prioritizing diverse cell lines & primary tissues with orthogonal truth)
    hepg2_chrs = all_case_chrs if len(all_case_chrs) > 3 else chrs_test
    scan_cohorts = [
        ("gm12878_test_chrs", "confluence_joint", chrs_test),
        ("hct116_test_chrs", "confluence_joint", chrs_test),
        ("k562_test_chrs", "confluence_rna", chrs_test),
        ("h1_hesc_test_chrs", "confluence_rna", chrs_test),
        ("a549_test_chrs", "confluence_joint", chrs_test),
        ("testis_test_chrs", "confluence_rna", chrs_test),
        ("hepg2_full", "confluence_rna", hepg2_chrs),
        ("hetero_panel_n12", "confluence_joint", chrs_test),
        ("pure_total_rna_test_chrs", "confluence_rna", chrs_test),
    ]

    # Preload Confluence novel ME transcripts across cohorts to check cross-cohort reproducibility!
    cohort_conf_chains: dict[str, set[tuple[str, str, tuple[tuple[int, int], ...]]]] = {}
    cohort_conf_exon_bins: dict[str, dict[tuple[str, str, int], list[tuple[int, int]]]] = {}
    for cname, cmode, cchrs in scan_cohorts:
        cgtf = tool_gtf_path(cname, cmode)
        if not cgtf:
            continue
        txs = parse_gtf_tx_map(cgtf, cchrs)
        chains = set()
        ebins: dict[tuple[str, str, int], list[tuple[int, int]]] = defaultdict(list)
        for tx in txs:
            if len(tx["exons"]) >= 2:
                chains.add((tx["chrom"], tx["strand"], tx["introns"]))
                for es, ee in tx["exons"]:
                    for b in range(es // BIN_SIZE, ee // BIN_SIZE + 1):
                        ebins[(tx["chrom"], tx["strand"], b)].append((es, ee))
        cohort_conf_chains[cname] = chains
        cohort_conf_exon_bins[cname] = ebins

    raw_candidates: list[dict[str, Any]] = []

    for cohort, conf_mode, cchrs in scan_cohorts:
        cgtf = tool_gtf_path(cohort, conf_mode)
        if not cgtf:
            continue

        # Build MULTI-EXON and SINGLE-EXON spatial bins for valid SOTA baselines on this cohort (exit_code == 0)
        sota_me_bins: dict[str, dict[tuple[str, str, int], list[tuple[int, int]]]] = {}
        sota_se_bins: dict[str, dict[tuple[str, str, int], list[tuple[int, int]]]] = {}
        for stool in SOTA_TOOLS:
            sgtf = tool_gtf_path(cohort, stool)
            if not sgtf:
                continue
            rm_path = sgtf.parent / "run_meta.json"
            if rm_path.exists():
                try:
                    if json.loads(rm_path.read_text()).get("exit_code", 0) != 0:
                        continue
                except Exception:
                    pass
            stxs = parse_gtf_tx_map(sgtf, cchrs)
            me_sb: dict[tuple[str, str, int], list[tuple[int, int]]] = defaultdict(list)
            se_sb: dict[tuple[str, str, int], list[tuple[int, int]]] = defaultdict(list)
            n_me = 0
            for stx in stxs:
                c, st = stx["chrom"], stx["strand"]
                if len(stx["exons"]) >= 2:
                    n_me += 1
                    for es, ee in stx["exons"]:
                        for b in range(es // BIN_SIZE, ee // BIN_SIZE + 1):
                            me_sb[(c, st, b)].append((es, ee))
                else:
                    for es, ee in stx["exons"]:
                        for b in range(es // BIN_SIZE, ee // BIN_SIZE + 1):
                            se_sb[(c, st, b)].append((es, ee))
            if n_me > 0:
                sota_me_bins[stool] = me_sb
            if se_sb:
                sota_se_bins[stool] = se_sb

        # Load PacBio truth GTFs for this cohort
        truth = COHORT_TRUTH_FILES.get(cohort, {})
        pb_chains: dict[tuple[str, str, tuple[tuple[int, int], ...]], tuple[str, str]] = {}
        pb_introns: dict[tuple[str, str], dict[tuple[int, int], str]] = defaultdict(dict)
        pb_exon_bins: dict[tuple[str, str, int], list[tuple[int, int, str, str]]] = defaultdict(list)
        for pbf in truth.get("pacbio", []):
            if not pbf.exists():
                continue
            pb_acc = pbf.name.split(".")[0]
            for ptx in parse_gtf_tx_map(pbf, cchrs):
                c, st, tid = ptx["chrom"], ptx["strand"], ptx["transcript_id"]
                if ptx["introns"]:
                    pb_chains.setdefault((c, st, ptx["introns"]), (pb_acc, tid))
                    for iv in ptx["introns"]:
                        pb_introns[(c, st)].setdefault(iv, f"{pb_acc}:{tid}")
                for es, ee in ptx["exons"]:
                    for b in range(es // BIN_SIZE, ee // BIN_SIZE + 1):
                        pb_exon_bins[(c, st, b)].append((es, ee, pb_acc, tid))

        # Load CAGE / PRO-cap BED peaks for this cohort
        tss_bins: dict[tuple[str, str, int], list[tuple[int, int, str]]] = defaultdict(list)
        for tf in truth.get("tss", []):
            if not tf.exists():
                continue
            tacc = tf.name.split(".")[0]
            with open_text(tf) as f:
                for line in f:
                    if not line or line.startswith("#") or line.startswith("track"):
                        continue
                    p = line.rstrip("\n").split("\t")
                    if len(p) < 3 or p[0] not in cchrs:
                        continue
                    c, s, e = p[0], int(p[1]) + 1, int(p[2])
                    st = p[5] if len(p) >= 6 and p[5] in ("+", "-") else "."
                    for b in range(s // BIN_SIZE, e // BIN_SIZE + 1):
                        tss_bins[(c, st, b)].append((s, e, tacc))

        # Scan Confluence ME transcripts
        conf_txs = parse_gtf_tx_map(cgtf, cchrs)
        for tx in conf_txs:
            if len(tx["exons"]) < 2 or tx["strand"] not in ("+", "-"):
                continue
            c, st, exs, intrs = tx["chrom"], tx["strand"], tx["exons"], tx["introns"]
            cat, gencode_ctx = gencode.classify_transcript(c, st, exs)
            if not cat.startswith("novel_"):
                continue
            class_code = cat.split("_")[1]  # u, x, i

            # Check STRICT zero same-strand MULTI-EXON overlap in ALL valid SOTA assemblers!
            sota_me_hit = False
            for stool, sb in sota_me_bins.items():
                for es, ee in exs:
                    for b in range(es // BIN_SIZE, ee // BIN_SIZE + 1):
                        for cand_st in (st, "."):
                            for rs, re_ in sb.get((c, cand_st, b), ()):
                                if rs <= ee and re_ >= es:
                                    sota_me_hit = True
                                    break
                            if sota_me_hit:
                                break
                        if sota_me_hit:
                            break
                    if sota_me_hit:
                        break
                if sota_me_hit:
                    break
            if sota_me_hit:
                continue

            # Also record whether any SOTA baseline had even a single-exon fragment overlapping this locus
            sota_se_hits: list[str] = []
            for stool, sb in sota_se_bins.items():
                hit = False
                for es, ee in exs:
                    for b in range(es // BIN_SIZE, ee // BIN_SIZE + 1):
                        for cand_st in (st, "."):
                            for rs, re_ in sb.get((c, cand_st, b), ()):
                                if rs <= ee and re_ >= es:
                                    hit = True
                                    break
                            if hit:
                                break
                        if hit:
                            break
                    if hit:
                        break
                if hit:
                    sota_se_hits.append(stool)

            # Check canonical splice sites & spliced sequence from GRCh38 FASTA
            motifs = []
            all_canon = True
            for is_, ie_ in intrs:
                if ie_ - is_ + 1 < 4:
                    all_canon = False
                    motifs.append("SHORT")
                    continue
                d_seq = fa.fetch(c, is_ - 1, is_ + 1).upper()
                a_seq = fa.fetch(c, ie_ - 2, ie_).upper()
                if st == "-":
                    motif = f"{revcomp(a_seq)}-{revcomp(d_seq)}"
                else:
                    motif = f"{d_seq}-{a_seq}"
                motifs.append(motif)
                if motif not in ("GT-AG", "GC-AG", "AT-AC"):
                    all_canon = False
            if not all_canon:
                continue

            # Check PacBio support
            pb_exact = (c, st, intrs) in pb_chains
            pb_exact_info = pb_chains.get((c, st, intrs))
            pb_junc_hits = [pb_introns[(c, st)][iv] for iv in intrs if iv in pb_introns.get((c, st), {})]
            pb_junc_frac = len(pb_junc_hits) / len(introns := intrs)
            pb_loc_hit = None
            if not pb_exact:
                for es, ee in exs:
                    for b in range(es // BIN_SIZE, ee // BIN_SIZE + 1):
                        for rs, re_, pacc, ptid in pb_exon_bins.get((c, st, b), ()):
                            if rs <= ee and re_ >= es:
                                pb_loc_hit = (pacc, ptid)
                                break
                        if pb_loc_hit:
                            break
                    if pb_loc_hit:
                        break

            # Check CAGE / PRO-cap TSS distance (strictly within <= 500 bp)
            tss = tx["start"] if st == "+" else tx["end"]
            tes = tx["end"] if st == "+" else tx["start"]
            best_tss = None
            for cand_st in (st, "."):
                for b in range(max(0, (tss - 500) // BIN_SIZE), (tss + 500) // BIN_SIZE + 1):
                    for ps, pe, tacc in tss_bins.get((c, cand_st, b), ()):
                        d = 0 if (ps <= tss <= pe) else min(abs(tss - ps), abs(tss - pe))
                        if d <= 500 and (best_tss is None or d < best_tss[0]):
                            best_tss = (d, tacc, f"{c}:{ps}-{pe}({cand_st})")

            # Check PolyASite 2.0 TES distance (strictly within <= 500 bp)
            best_tes = None
            for b in range(max(0, (tes - 500) // BIN_SIZE), (tes + 500) // BIN_SIZE + 1):
                for ps, pe, rep, cid, pas_info in polya_bins.get((c, st, b), ()):
                    d = abs(tes - rep)
                    if d <= 500 and (best_tes is None or d < best_tes[0]):
                        best_tes = (d, cid, f"{c}:{ps}-{pe}", pas_info)

            # Check upstream PAS hexamer & downstream A-tract in GRCh38 FASTA
            if st == "+":
                up_seq = fa.fetch(c, max(0, tes - 45), tes).upper()
                dn_seq = fa.fetch(c, tes, tes + 20).upper()
            else:
                up_seq = revcomp(fa.fetch(c, tes - 1, tes + 44).upper())
                dn_seq = revcomp(fa.fetch(c, max(0, tes - 21), tes - 1).upper())
            pas_hex = next((h for h in ("AATAAA", "ATTAAA") if h in up_seq), "")
            is_atract = (dn_seq[:10].count("A") >= 7) or ("AAAAAA" in dn_seq[:12]) or (dn_seq.count("A") >= 10)
            if is_atract:
                continue

            # ENCODE cCRE V4 & RefSeq & phastConsElements
            cc = ccre.query_tss(c, tss)
            rq = refseq.query(c, st, exs, intrs)
            pce_frac, pce_hit = pce.query_exons(c, exs)

            # Cross-cohort recovery across other Confluence runs
            other_cohorts_exact = [
                oc for oc, chset in cohort_conf_chains.items() if oc != cohort and (c, st, intrs) in chset
            ]
            other_cohorts_locus = []
            for oc, ebins in cohort_conf_exon_bins.items():
                if oc == cohort:
                    continue
                found = False
                for es, ee in exs:
                    for b in range(es // BIN_SIZE, ee // BIN_SIZE + 1):
                        for rs, re_ in ebins.get((c, st, b), ()):
                            if rs <= ee and re_ >= es:
                                found = True
                                break
                        if found:
                            break
                    if found:
                        break
                if found:
                    other_cohorts_locus.append(oc)

            # Evidence score for ranking candidate case studies
            ev_score = (
                (5.0 if pb_exact else (2.5 if pb_junc_frac >= 0.5 else (1.0 if pb_loc_hit else 0.0)))
                + (3.0 if (best_tss and best_tss[0] <= 50) else (1.5 if (best_tss and best_tss[0] <= 100) else 0.0))
                + (2.5 if (best_tes and best_tes[0] <= 50) else (1.0 if (best_tes and best_tes[0] <= 100) else 0.0))
                + (1.5 if pas_hex else 0.0)
                + (2.0 if cc["ccre_prom_250"] else (1.5 if cc["ccre_enh_250"] else (1.0 if cc["ccre_prom_enh_500"] else 0.0)))
                + (2.0 if rq["refseq_cur_locus"] else (1.5 if rq["refseq_all_locus"] else 0.0))
                + (2.0 * min(1.0, pce_frac * 4.0))
                + (0.5 * min(3, len(other_cohorts_exact)))
                + (0.4 * min(3, len(exs) - 1))
            )
            if ev_score < 3.5:
                continue

            # For intergenic ('u') showcase loci, strictly require >= 1,000 bp distance to any same-strand GENCODE gene
            # to exclude potential 5'-UTR or 3'-UTR extensions of adjacent annotated genes!
            nearest_gn, nearest_st, nearest_dist = gencode.nearest_gene(c, tx["start"], tx["end"])
            _, _, nearest_ss_dist = gencode.nearest_gene(c, tx["start"], tx["end"], same_strand=st)
            if class_code == "u" and 0 <= nearest_ss_dist < 1000:
                continue

            # Spliced transcript sequence & longest ORF
            seq_parts = [fa.fetch(c, es - 1, ee).upper() for es, ee in exs]
            tx_seq = revcomp("".join(seq_parts)) if st == "-" else "".join(seq_parts)
            orf_nt, orf_aa = longest_canonical_orf(tx_seq)

            # Exclude potential alternative-promoter extensions of a nearby same-strand RefSeq/GENCODE coding gene
            if rq["refseq_gene"] and not rq["refseq_gene"].startswith(("LOC", "LINC", "MIR", "SNOR")):
                if class_code == "u" and 0 <= nearest_ss_dist < 10000:
                    continue

            # Bonus in ranking for cohorts where all 5 SOTA baselines ran cleanly
            sota_valid_bonus = 1.5 if len(sota_me_bins) == 5 else (0.5 if len(sota_me_bins) == 4 else 0.0)
            ev_score = ev_score + sota_valid_bonus

            raw_candidates.append(
                {
                    "rank_score": round(ev_score, 3),
                    "cohort": cohort,
                    "confluence_mode": conf_mode,
                    "transcript_id": tx["transcript_id"],
                    "gene_id": tx["gene_id"],
                    "chrom": c,
                    "start": tx["start"],
                    "end": tx["end"],
                    "strand": st,
                    "tss": tss,
                    "tes": tes,
                    "class_code": class_code,
                    "gencode_context": gencode_ctx or f"nearest:{nearest_gn}({nearest_st},{nearest_dist}bp)",
                    "nearest_same_strand_gene": f"{gencode.nearest_gene(c, tx['start'], tx['end'], same_strand=st)[0]} ({nearest_ss_dist} bp)",
                    "n_exons": len(exs),
                    "spliced_len": sum(e - s + 1 for s, e in exs),
                    "genomic_span": tx["end"] - tx["start"] + 1,
                    "exons": exs,
                    "introns": list(intrs),
                    "splice_motifs": motifs,
                    "sota_me_overlap_count": 0,
                    "sota_valid_me_checked": list(sota_me_bins.keys()),
                    "sota_se_fragment_overlap": sota_se_hits,
                    "pb_exact": pb_exact,
                    "pb_exact_id": f"{pb_exact_info[0]}:{pb_exact_info[1]}" if pb_exact_info else "",
                    "pb_junc_ids": pb_junc_hits[:4],
                    "pb_junc_supported": len(pb_junc_hits),
                    "pb_junc_total": len(intrs),
                    "pb_locus_id": f"{pb_loc_hit[0]}:{pb_loc_hit[1]}" if pb_loc_hit else "",
                    "tss_dist_bp": best_tss[0] if best_tss else None,
                    "tss_peak": f"{best_tss[1]}:{best_tss[2]}" if best_tss else "",
                    "tes_dist_bp": best_tes[0] if best_tes else None,
                    "tes_cluster": f"{best_tes[1]} ({best_tes[2]})" if best_tes else "",
                    "tes_polyasite_pas": best_tes[3] if best_tes else "",
                    "upstream_pas_hexamer": pas_hex,
                    "downstream_20bp_a_count": dn_seq.count("A"),
                    "ccre_type_500": cc["ccre_best_type_500"],
                    "ccre_acc_500": cc["ccre_best_acc_500"],
                    "ccre_dist_500": cc["ccre_best_dist_500"],
                    "ccre_span_500": cc["ccre_best_span_500"],
                    "refseq_all_locus": bool(rq["refseq_all_locus"]),
                    "refseq_all_exact_ic": bool(rq["refseq_all_exact_ic"]),
                    "refseq_cur_locus": bool(rq["refseq_cur_locus"]),
                    "refseq_tx_id": rq["refseq_tx_id"],
                    "refseq_gene": rq["refseq_gene"],
                    "refseq_class": rq["refseq_class"],
                    "phastcons_elem_bp_frac": round(pce_frac, 4),
                    "longest_orf_nt": orf_nt,
                    "longest_orf_aa": orf_aa,
                    "other_cohorts_exact_ic": other_cohorts_exact,
                    "other_cohorts_locus": other_cohorts_locus,
                    "confluence_attrs": {
                        k: tx["attrs"][k]
                        for k in (
                            "cov",
                            "TPM",
                            "FPKM",
                            "conf",
                            "samples_active",
                            "identifiability",
                            "safe_core_frac",
                            "nascent_matched",
                            "relative_half_life",
                            "cotx_splicing_eff",
                            "tss_support",
                        )
                        if k in tx["attrs"]
                    },
                }
            )

    fa.close()
    print(f"[CaseStudies] found {len(raw_candidates)} high-scoring strictly Confluence-unique candidates before deduplication")

    # Sort by rank_score, deduplicate by genomic locus overlap, and select a diverse showcase of 8 loci:
    # - Mix of cohorts (GM12878, HCT116, K562, H1-hESC, A549, Testis, HepG2, hetero_panel)
    # - Mix of classes (u intergenic, x antisense, i intronic)
    # - Mix of RefSeq-confirmed (proving recovery of genuine GENCODE-missing RefSeq genes) AND
    #   truly novel-to-both-GENCODE-and-RefSeq genes confirmed by PacBio + CAGE/PRO-cap + PolyASite + cCRE!
    raw_candidates.sort(
        key=lambda x: (
            x["rank_score"],
            int(x["pb_exact"]),
            x["n_exons"],
            len(x["other_cohorts_exact_ic"]),
            float(x["confluence_attrs"].get("TPM", 0)),
        ),
        reverse=True,
    )

    # Query exact phyloP/phastCons on top 100 distinct candidates first so we can factor real conservation into selection
    dedup_top: list[dict[str, Any]] = []
    for cand in raw_candidates:
        overlaps = any(
            cand["chrom"] == k["chrom"]
            and cand["strand"] == k["strand"]
            and cand["start"] <= k["end"]
            and cand["end"] >= k["start"]
            for k in dedup_top
        )
        if not overlaps:
            dedup_top.append(cand)
        if len(dedup_top) >= 100:
            break

    if dedup_top:
        cons_cache = compute_conservation_scores(dedup_top, workers=2)
        for cand in dedup_top:
            cc = cons_cache.get(cand["_cons_key"], {})
            cand["mean_phylop241"] = cc.get("mean_phylop241")
            cand["max_exon_phylop241"] = cc.get("max_exon_phylop241")
            # Bonus for strong evolutionary conservation
            if (cand["max_exon_phylop241"] or 0) >= 1.0 or cand["phastcons_elem_bp_frac"] >= 0.2:
                cand["rank_score"] = round(cand["rank_score"] + 1.5, 3)

        # Also score raw PacBio BAM read counts & nascent Pol II reads for top 60 candidates
        for cand in dedup_top:
            cohort = cand["cohort"]
            # PacBio raw BAM supporting spliced reads
            pb_reads = 0
            for pb_bam in COHORT_TRUTH_FILES.get(cohort, {}).get("pacbio_bam", []):
                if not pb_bam.exists():
                    continue
                bf = pysam.AlignmentFile(str(pb_bam), "rb")
                if cand["chrom"] in bf.references:
                    for r in bf.fetch(cand["chrom"], cand["start"] - 1, cand["end"]):
                        if r.is_unmapped or r.is_secondary or r.is_supplementary:
                            continue
                        # Check if read shares at least 1 exact intron (splice junction) with transcript
                        r_introns = set()
                        pos = r.reference_start
                        for op, length in r.cigartuples or ():
                            if op == 3:  # N = intron
                                r_introns.add((pos + 1, pos + length))
                                pos += length
                            elif op in (0, 2, 7, 8):
                                pos += length
                        if any(iv in r_introns for iv in cand["introns"]):
                            pb_reads += 1
                bf.close()
            cand["pacbio_bam_spliced_reads"] = pb_reads

            # Nascent Pol II sense reads if cohort has nascent BAMs
            cfg = NASCENT_COHORT_CONFIG.get(cohort)
            if cfg:
                nbams = [b for b in cfg["bams"] if b.exists()]
                if nbams:
                    sense = bool(cfg["sense"])
                    want_rev = (cand["strand"] == "-") if sense else (cand["strand"] == "+")
                    n_cnt = 0
                    for nb in nbams:
                        bf = pysam.AlignmentFile(str(nb), "rb")
                        if cand["chrom"] in bf.references:
                            for r in bf.fetch(cand["chrom"], max(0, cand["start"] - 250), cand["end"] + 250):
                                if r.is_unmapped or r.is_secondary or r.is_supplementary or r.is_duplicate:
                                    continue
                                if r.is_paired and r.is_read2:
                                    continue
                                if r.is_reverse == want_rev:
                                    n_cnt += 1
                        bf.close()
                    cand["nascent_pol2_sense_reads"] = n_cnt
                    cand["nascent_pol2_assay"] = cfg["assay"]

    # Re-sort after adding conservation
    dedup_top.sort(
        key=lambda x: (
            x["rank_score"],
            int(x["pb_exact"]),
            int(x.get("pacbio_bam_spliced_reads", 0) > 0),
            (x.get("max_exon_phylop241") or 0.0),
        ),
        reverse=True,
    )

    # Diverse greedy selection: pick up to n_target cases ensuring class (u/x/i), cohort, and RefSeq vs truly-novel diversity
    selected: list[dict[str, Any]] = []
    cohort_cnt: Counter[str] = Counter()
    class_cnt: Counter[str] = Counter()

    def try_add(pool, max_per_cohort=2, max_per_class=4):
        for cand in pool:
            if len(selected) >= n_target:
                return
            if cand in selected:
                continue
            if cohort_cnt[cand["cohort"]] >= max_per_cohort:
                continue
            if class_cnt[cand["class_code"]] >= max_per_class:
                continue
            selected.append(cand)
            cohort_cnt[cand["cohort"]] += 1
            class_cnt[cand["class_code"]] += 1

    # Prioritize: (a) 5/5 valid SOTA ME missed + PacBio exact, (b) PacBio exact + RefSeq curated (u),
    # (c) PacBio exact + novel to RefSeq (u), (d) A549/Testis conserved + CAGE/PolyASite + nascent Pol II
    try_add([x for x in dedup_top if len(x["sota_valid_me_checked"]) == 5 and x["pb_exact"] and x["class_code"] == "u"], max_per_cohort=2, max_per_class=4)
    try_add([x for x in dedup_top if len(x["sota_valid_me_checked"]) == 5 and x["pb_exact"] and (x["tss_dist_bp"] is not None or x["tes_dist_bp"] is not None)], max_per_cohort=4, max_per_class=4)
    try_add([x for x in dedup_top if x["pb_exact"] and x["refseq_cur_locus"]], max_per_cohort=2, max_per_class=4)
    try_add([x for x in dedup_top if x["pb_exact"] and (not x["refseq_all_locus"]) and x["class_code"] == "u"], max_per_cohort=2, max_per_class=4)
    try_add([x for x in dedup_top if len(x["sota_valid_me_checked"]) >= 4 and (x["tss_dist_bp"] is not None and x["tss_dist_bp"] <= 60) and (x.get("max_exon_phylop241") or 0) >= 1.5], max_per_cohort=2, max_per_class=4)
    try_add([x for x in dedup_top if len(x["sota_valid_me_checked"]) >= 4 and x["class_code"] == "i" and x["tes_dist_bp"] is not None and x["tes_dist_bp"] <= 50], max_per_cohort=2, max_per_class=3)
    try_add(dedup_top, max_per_cohort=3, max_per_class=5)

    # Enrich final selected 8 case studies with exact UCSC REST API phyloP100way & phastCons100way!
    for i, s in enumerate(selected, 1):
        s.pop("_cons_key", None)
        s["case_id"] = f"CS{i}"
        s.update(query_ucsc_api_100way_exons(s["chrom"], s["exons"]))

    return selected


def write_case_studies_md(cases: list[dict[str, Any]], out_md: Path) -> None:
    lines = [
        "# Verified Confluence-Unique De Novo Gene Case Studies (GRCh38)",
        "",
        "Every locus below was verified directly against raw GENCODE v46 GTF (zero same-strand exon overlap),",
        "all valid SOTA baseline multi-exon assemblies on the cohort (`StringTie3` default & total, `Scallop2`,",
        "`PsiCLASS`, `Aletsch` — strictly **0** overlapping multi-exon transcripts in every valid baseline),",
        "raw PacBio Iso-Seq GTFs/BAMs, raw ENCODE CAGE/PRO-cap BEDs, PolyASite 2.0, ENCODE Registry of cCREs V4,",
        "Zoonomia 241-way mammalian `phyloP`, UCSC `hg38.phyloP100way`/`hg38.phastCons100way` + `phastConsElements100way`,",
        "NCBI RefSeq, GRCh38 genome FASTA (canonical splice motifs, upstream PAS hexamer, non-A-tract, ORF), and matched nascent Pol II BAMs.",
        "",
        "| Case | Cohort (SOTA ME Missed) | Locus (GRCh38) | Class | Exons / Len | PacBio Iso-Seq | CAGE/PRO-cap TSS | PolyASite TES / PAS | ENCODE cCRE V4 | phyloP100 (241w) / phastCons100 (max ex) | RefSeq | Nascent Pol II | Other Cohorts |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for c in cases:
        coord = f"`{c['chrom']}:{c['start']:,}-{c['end']:,} ({c['strand']})`"
        pb_str = (
            f"Exact IC (`{c['pb_exact_id']}`" + (f", {c['pacbio_bam_spliced_reads']} BAM reads)" if c["pacbio_bam_spliced_reads"] > 0 else ")")
            if c["pb_exact"]
            else (
                f"{c['pb_junc_supported']}/{c['pb_junc_total']} junc"
                + (f" ({c['pacbio_bam_spliced_reads']} reads)" if c["pacbio_bam_spliced_reads"] > 0 else "")
                if c["pb_junc_supported"] > 0
                else (f"Locus (`{c['pb_locus_id']}`)" if c["pb_locus_id"] else "n/a")
            )
        )
        tss_str = f"{c['tss_dist_bp']} bp" if c["tss_dist_bp"] is not None else "n/a"
        tes_str = (
            f"{c['tes_dist_bp']} bp" + (f" / `{c['upstream_pas_hexamer']}`" if c["upstream_pas_hexamer"] else "")
            if c["tes_dist_bp"] is not None
            else (f"`{c['upstream_pas_hexamer']}`" if c["upstream_pas_hexamer"] else "—")
        )
        ccre_str = f"`{c['ccre_type_500']}` ({c['ccre_dist_500']} bp)" if c["ccre_type_500"] else "—"
        pp100_s = f"{c['mean_phylop100']:.2f}" if c.get("mean_phylop100") is not None else "—"
        pp241_s = f"{c['mean_phylop241']:.2f}" if c.get("mean_phylop241") is not None else "—"
        pc_s = (
            f"{c['mean_phastcons100']:.2f} ({c['max_exon_phastcons100']:.2f})"
            if c.get("mean_phastcons100") is not None
            else f"{c['phastcons_elem_bp_frac']*100:.0f}% elem"
        )
        rq_str = (
            f"`{c['refseq_gene']}` (`{c['refseq_tx_id']}`)"
            if c["refseq_all_locus"]
            else "Novel to RefSeq"
        )
        nasc_str = f"{c['nascent_pol2_sense_reads']} sense reads" if "nascent_pol2_sense_reads" in c else "—"
        oc_str = f"{len(c['other_cohorts_exact_ic'])} exact / {len(c['other_cohorts_locus'])} locus"
        sota_lbl = f"0/{len(c['sota_valid_me_checked'])}"
        lines.append(
            f"| **{c['case_id']}** | `{c['cohort']}` ({sota_lbl}) | {coord} | `{c['class_code']}` | "
            f"{c['n_exons']} ex / {c['spliced_len']:,} nt | {pb_str} | {tss_str} | {tes_str} | "
            f"{ccre_str} | {pp100_s} (241w:{pp241_s}) / {pc_s} | {rq_str} | {nasc_str} | {oc_str} |"
        )

    lines.append("")
    for c in cases:
        lines.append(f"## {c['case_id']}: `{c['transcript_id']}` in `{c['cohort']}` ({c['chrom']}:{c['start']:,}-{c['end']:,} `{c['strand']}`, class `{c['class_code']}`)")
        lines.append("")
        lines.append(f"- **Genomic coordinates (1-based closed GRCh38)**: `{c['chrom']}:{c['start']}-{c['end']}` (`{c['strand']}`), {c['n_exons']} exons, spliced length {c['spliced_len']:,} nt, genomic span {c['genomic_span']:,} bp")
        lines.append(f"- **Exon chain**: `" + ", ".join(f"{s}-{e}" for s, e in c["exons"]) + "`")
        lines.append(f"- **Splice motifs (GRCh38 FASTA)**: `" + ", ".join(c["splice_motifs"]) + "` (100% canonical)")
        lines.append(f"- **GENCODE v46 context**: Zero same-strand exon overlap; `{c['gencode_context']}`")
        lines.append(
            f"- **SOTA baselines (`{', '.join(c['sota_valid_me_checked'])}`)**: Strictly **0/{len(c['sota_valid_me_checked'])}** valid SOTA assemblers reconstruct any overlapping multi-exon transcript (single-exon fragment overlap: `{c['sota_se_fragment_overlap'] or 'none'}`)"
        )
        if c["pb_exact"] or c["pb_junc_supported"] > 0 or c["pb_locus_id"]:
            lines.append(f"- **PacBio Iso-Seq**: exact_ic=`{c['pb_exact']}` (`{c['pb_exact_id']}`), junctions=`{c['pb_junc_supported']}/{c['pb_junc_total']}`, raw PacBio BAM spliced reads=`{c['pacbio_bam_spliced_reads']}`")
        if c["tss_dist_bp"] is not None:
            lines.append(f"- **5′ Cap (CAGE/PRO-cap)**: `{c['tss_dist_bp']} bp` from TSS (`{c['tss_peak']}`)")
        if c["tes_dist_bp"] is not None:
            lines.append(f"- **3′ PolyA (PolyASite 2.0)**: `{c['tes_dist_bp']} bp` from TES (`{c['tes_cluster']}`, PAS=`{c['upstream_pas_hexamer'] or 'none'}`, downstream 20bp A-count=`{c['downstream_20bp_a_count']}`)")
        if c["ccre_type_500"]:
            lines.append(f"- **ENCODE cCRE V4**: `{c['ccre_type_500']}` (`{c['ccre_acc_500']}`, `{c['ccre_span_500']}`, distance `{c['ccre_dist_500']} bp` to 5′ TSS)")
        lines.append(
            f"- **Evolutionary conservation**: Zoonomia 241-way mammalian mean phyloP=`{c.get('mean_phylop241')}` (max exon `{c.get('max_exon_phylop241')}`); "
            f"UCSC 100-way vertebrate mean phyloP=`{c.get('mean_phylop100')}` (max exon `{c.get('max_exon_phylop100')}`), "
            f"mean phastCons=`{c.get('mean_phastcons100')}` (max exon `{c.get('max_exon_phastcons100')}`), "
            f"phastConsElements100way exonic bp frac=`{c['phastcons_elem_bp_frac']*100:.1f}%`"
        )
        lines.append(
            f"- **NCBI RefSeq**: "
            + (
                f"Independently annotated as `{c['refseq_gene']}` (`{c['refseq_tx_id']}`, `{c['refseq_class']}`, exact_ic=`{c['refseq_all_exact_ic']}`)"
                if c["refseq_all_locus"]
                else "Unannotated in both GENCODE v46 and NCBI RefSeq"
            )
        )
        if "nascent_pol2_sense_reads" in c:
            lines.append(f"- **Matched Nascent Pol II**: `{c['nascent_pol2_sense_reads']}` strand-matched reads ({c['nascent_pol2_assay']})")
        lines.append(f"- **Coding potential**: longest canonical ORF = `{c['longest_orf_nt']} nt` (`{c['longest_orf_aa']} aa`)")
        lines.append(
            f"- **Cross-cohort expression**: exact intron chain in `{c['other_cohorts_exact_ic']}`; locus overlap in `{c['other_cohorts_locus']}`"
        )
        lines.append(f"- **Confluence assembly & kinetics metadata**: `{json.dumps(c['confluence_attrs'])}`")
        lines.append("")

    out_md.write_text("\n".join(lines))


# ---------------------------------------------------------------------------
# Main Stage 2 Pipeline
# ---------------------------------------------------------------------------

def run_full_bio_evaluation(
    candidate_tsv: Path,
    workers: int = 6,
    max_se_cons_per_group: int = 250,
    run_cases: bool = True,
) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    loci = load_candidate_tsv(candidate_tsv)
    all_chrs = sorted({loc["chrom"] for loc in loci})
    chrs_set = set(all_chrs)
    chrs_test = {"chr1", "chr10", "chrX"}
    print(f"[Main] target chromosomes in TSV: {all_chrs}")

    # Load reference indexes across all chromosomes present in TSV plus canonical chr1..22,chrX for full-genome HepG2 case studies
    canonical_chrs = {f"chr{i}" for i in range(1, 23)} | {"chrX"}
    idx_chrs = chrs_set | canonical_chrs
    gencode = GencodeIndex(GENCODE_GTF, chrs=idx_chrs)
    refseq = RefSeqIndex(REFSEQ_ALL_GTF, REFSEQ_CURATED_TXT, chrs=idx_chrs)
    ccre = CcreIndex(CCRE_V4_BED, chrs=idx_chrs)
    pce = PhastConsElemIndex(PHASTCONS_ELEM_TXT, chrs=idx_chrs)

    # Build callable non-N intergenic mask and matched random controls
    intergenic = build_callable_intergenic_intervals(gencode, GENOME_FA, sorted(chrs_set))
    me_u_templates = [x for x in loci if x["is_me"] and x["class_code"] == "u"] or [x for x in loci if x["is_me"]]
    se_u_templates = [x for x in loci if (not x["is_me"]) and x["class_code"] == "u"] or [x for x in loci if not x["is_me"]]

    # Controls matched to all chromosomes in TSV (for pooled_all_cohorts) AND strictly chr1,chr10,chrX (for test_chrs & nascent cohorts)
    ctrl_me_all = sample_matched_intergenic_controls(intergenic, me_u_templates, n_controls=2000, seed=42, is_me=True)
    ctrl_se_all = sample_matched_intergenic_controls(intergenic, se_u_templates, n_controls=2000, seed=43, is_me=False)

    me_test_tmpls = [x for x in me_u_templates if x["chrom"] in chrs_test]
    se_test_tmpls = [x for x in se_u_templates if x["chrom"] in chrs_test]
    ctrl_me = sample_matched_intergenic_controls(
        {k: v for k, v in intergenic.items() if k in chrs_test}, me_test_tmpls, n_controls=2000, seed=44, is_me=True
    )
    ctrl_se = sample_matched_intergenic_controls(
        {k: v for k, v in intergenic.items() if k in chrs_test}, se_test_tmpls, n_controls=2000, seed=45, is_me=False
    )
    all_ctrls = ctrl_me_all + ctrl_se_all + ctrl_me + ctrl_se
    print(f"[Controls] sampled {len(ctrl_me_all)}/{len(ctrl_se_all)} genome-matched and {len(ctrl_me)}/{len(ctrl_se)} test-chr controls")

    # Module A + B + local phastConsElements on 100% of ALL loci and controls!
    t0 = time.time()
    for loc in loci + all_ctrls:
        c, st, exs, intrs = loc["chrom"], loc["strand"], loc["exons"], loc["introns"]
        tss = loc["start"] if st == "+" else loc["end"]
        loc.update(refseq.query(c, st, exs, intrs))
        loc.update(ccre.query_tss(c, tss))
        frac, hit = pce.query_exons(c, exs)
        loc["phastcons_elem_bp_frac"] = round(frac, 4)
        loc["has_phastcons_elem"] = hit
    print(f"[RefSeq+cCRE+pceElem] annotated {len(loci) + len(all_ctrls)} intervals in {time.time() - t0:.1f}s")

    # Module C: Exact base-level Zoonomia 241-way mammalian phyloP (remote, polite workers=2)
    # Note: UCSC phastConsElements100way (conserved vertebrate elements) is ALREADY computed on 100% of ALL 222,535 loci + ALL 8,000 controls!
    # For Zoonomia 241-way phyloP: score 100% of ALL Confluence (joint+rna) & PsiCLASS ME loci,
    # up to 2,400 stratified ME loci for larger SOTA tools (StringTie3, Scallop2, Aletsch) preserving
    # balanced representation across cohorts, classes (u/x/i), and unique vs shared,
    # plus 1,000 controls per control set + up to 600 stratified SE loci per tool!
    me_loci = [x for x in loci if x["is_me"]]
    se_loci = [x for x in loci if not x["is_me"]]
    rng_cons = random.Random(101)

    me_for_cons: list[dict[str, Any]] = []
    me_by_tool: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for x in me_loci:
        me_by_tool[x["tool"]].append(x)
    for tool in sorted(me_by_tool):
        arr = me_by_tool[tool]
        if len(arr) <= 3000 or tool.startswith("confluence") or tool == "psiclass":
            me_for_cons.extend(arr)
        else:
            # Stratified across (class_code, is_unique, is_strand_flip_splice) -> up to 2,400 total
            sub_grps: dict[tuple[str, int, int], list[dict[str, Any]]] = defaultdict(list)
            for x in arr:
                sub_grps[(x["class_code"], x["is_unique"], x["is_strand_flip_splice"])].append(x)
            # Allocate proportionally with floor of 250 per cell where available
            chosen: list[dict[str, Any]] = []
            for gk in sorted(sub_grps):
                g_arr = sub_grps[gk]
                cap = min(len(g_arr), max(250, int(round(2400 * len(g_arr) / len(arr)))))
                chosen.extend(g_arr if len(g_arr) <= cap else rng_cons.sample(g_arr, cap))
            me_for_cons.extend(chosen)

    se_for_cons: list[dict[str, Any]] = []
    se_by_tool_cls: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for x in se_loci:
        se_by_tool_cls[(x["tool"], x["class_code"])].append(x)
    for gk in sorted(se_by_tool_cls):
        arr = se_by_tool_cls[gk]
        cap = min(len(arr), 200)
        se_for_cons.extend(arr if len(arr) <= cap else rng_cons.sample(arr, cap))

    ctrl_for_cons = ctrl_me_all[:1000] + ctrl_se_all[:1000] + ctrl_me[:1000] + ctrl_se[:1000]
    cons_note = (
        f"Zoonomia 241-way phyloP scored on 100% of Confluence & PsiCLASS ME + stratified high-power sample "
        f"for large SOTA tools ({len(me_for_cons)}/{len(me_loci)} ME, {len(se_for_cons)}/{len(se_loci)} SE, "
        f"{len(ctrl_for_cons)} controls); UCSC phastConsElements100way scored on 100% of all {len(loci)} loci + {len(all_ctrls)} controls"
    )
    print(f"[Conservation] {cons_note}", flush=True)

    cons_targets = me_for_cons + ctrl_for_cons + se_for_cons
    cons_cache = compute_conservation_scores(cons_targets, workers=workers)
    for loc in cons_targets:
        cc = cons_cache.get(loc["_cons_key"], {})
        loc["mean_phylop241"] = cc.get("mean_phylop241")
        loc["max_exon_phylop241"] = cc.get("max_exon_phylop241")

    # Module D: Matched Nascent Pol II Active Transcription on nascent-paired cohorts
    nascent_meta: dict[str, Any] = {}
    cohorts_in_tsv = sorted({x["cohort"] for x in loci})
    for cohort in cohorts_in_tsv:
        if cohort in NASCENT_COHORT_CONFIG:
            cloci = [x for x in loci if x["cohort"] == cohort]
            res = score_nascent_pol2_for_cohort(cohort, cloci, ctrl_me, ctrl_se)
            if res:
                nascent_meta[cohort] = res

    # Module E: Confluence mechanistic metadata & kinetics
    print("[Kinetics] Evaluating Confluence mechanistic metadata & kinetics...")
    kinetics_res = eval_confluence_kinetics(gencode, chrs_test)

    # Save kinetics CSV
    kin_csv = REPORT_DIR / "bio_evidence_kinetics.csv"
    if kinetics_res["rows"]:
        fieldnames = list(kinetics_res["rows"][0].keys())
        with open(kin_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(kinetics_res["rows"])

    # Aggregate bio-evidence summaries across all required stratifications!
    summary_rows: list[dict[str, Any]] = []
    summary_json: dict[str, Any] = {
        "metadata": {
            "candidate_tsv": str(candidate_tsv.relative_to(REPO_ROOT)),
            "n_total_loci": len(loci),
            "n_me_loci": len(me_loci),
            "n_se_loci": len(se_loci),
            "cohorts": cohorts_in_tsv,
            "tools": sorted({x["tool"] for x in loci}),
            "references": {
                "gencode": "GENCODE v46 (GRCh38)",
                "refseq_all": "UCSC hg38.ncbiRefSeq.gtf.gz (2025-08-13; NM/NR/XM/XR)",
                "refseq_curated": "UCSC ncbiRefSeqCurated.txt.gz (NM/NR curated only)",
                "encode_ccre": "ENCODE Registry of cCREs V4 (GRCh38-cCREs-V4.bed, 2,348,854 elements)",
                "conservation": "UCSC phastConsElements100way.txt.gz (100% of all loci) + Zoonomia 241-way mammalian phyloP (241-mammalian-2020v2.bigWig, exact base-level) + UCSC REST API phyloP100way/phastCons100way on case studies",
                "conservation_sampling": cons_note,
            },
            "controls": {
                "n_control_me": len(ctrl_me),
                "n_control_se": len(ctrl_se),
                "mask": "GRCh38 non-N (>=50bp N-runs excluded) strictly outside GENCODE v46 gene spans (+/-1kb)",
            },
            "nascent_cohorts": {
                k: {kk: vv for kk, vv in v.items() if kk not in ("ctrl_me", "ctrl_se")}
                for k, v in nascent_meta.items()
            },
        },
        "controls_summary": {
            "ME_genome_matched": summarize_stratum(ctrl_me_all, None, has_nascent=False),
            "SE_genome_matched": summarize_stratum(ctrl_se_all, None, has_nascent=False),
            "ME_test_chrs": summarize_stratum(ctrl_me, None, has_nascent=False),
            "SE_test_chrs": summarize_stratum(ctrl_se, None, has_nascent=False),
        },
        "pooled_by_tool_stratum": {},
        "pooled_by_tool_uniqueness": {},
        "pooled_by_tool_class": {},
        "consensus_by_n_tools": {},
        "by_orthogonal_evidence_tier": {},
        "per_cohort_tool_stratum": {},
        "nascent_pol2_summary": {},
        "pairwise_unique_tests": {},
        "kinetics": {k: v for k, v in kinetics_res.items() if k != "rows"},
    }

    tools_present = [t for t in ALL_TOOLS if any(x["tool"] == t for x in loci)]
    for t in sorted({x["tool"] for x in loci}):
        if t not in tools_present:
            tools_present.append(t)

    def add_row(scope: str, cohort: str, tool: str, exon_stratum: str, class_stratum: str, uniq_stratum: str, stats: dict[str, Any]):
        row = {
            "scope": scope,
            "cohort": cohort,
            "tool": tool,
            "exon_stratum": exon_stratum,
            "class_stratum": class_stratum,
            "uniqueness_stratum": uniq_stratum,
            **stats,
        }
        summary_rows.append(row)

    # 0) Add controls to CSV
    add_row("control", "genome_matched", "random_control", "ME", "ctrl", "control", summary_json["controls_summary"]["ME_genome_matched"])
    add_row("control", "genome_matched", "random_control", "SE", "ctrl", "control", summary_json["controls_summary"]["SE_genome_matched"])
    add_row("control", "chr1_chr10_chrX", "random_control", "ME", "ctrl", "control", summary_json["controls_summary"]["ME_test_chrs"])
    add_row("control", "chr1_chr10_chrX", "random_control", "SE", "ctrl", "control", summary_json["controls_summary"]["SE_test_chrs"])

    # Stratified bio-evidence by consensus support count (k = 1, 2, 3, 4, 5 families supporting)
    for is_me, ex_lab, cref in [(1, "ME", ctrl_me_all), (0, "SE", ctrl_se_all)]:
        for k_sup in (1, 2, 3, 4, 5):
            k_items = [x for x in loci if x["is_me"] == is_me and x["n_tools_supporting"] == k_sup]
            if k_items:
                stk = summarize_stratum(k_items, cref)
                summary_json["consensus_by_n_tools"][f"{ex_lab}__k{k_sup}"] = stk
                add_row("consensus_k", "ALL", "all_tools", ex_lab, "all", f"k={k_sup}", stk)

    # Stratified bio-evidence by orthogonal experimental evidence tier (0 vs >=1 vs >=2 evidences) for ME loci
    for tool in tools_present:
        t_me = [x for x in loci if x["tool"] == tool and x["is_me"] == 1]
        if not t_me:
            continue
        for tier_lab, pred in [("ev0", lambda x: x["n_evidences"] == 0), ("ev_ge1", lambda x: x["n_evidences"] >= 1), ("ev_ge2", lambda x: x["n_evidences"] >= 2)]:
            sub = [x for x in t_me if pred(x)]
            if sub:
                stt = summarize_stratum(sub, ctrl_me_all)
                summary_json["by_orthogonal_evidence_tier"][f"{tool}__ME__{tier_lab}"] = stt
                add_row("evidence_tier", "ALL", tool, "ME", "all", tier_lab, stt)

    for scope_name, subset_loci, cm_ref, cs_ref in [
        ("pooled_all_cohorts", loci, ctrl_me_all, ctrl_se_all),
        ("pooled_test_chrs", [x for x in loci if x["chrom"] in chrs_test], ctrl_me, ctrl_se),
    ]:
        for is_me, ex_lab, ctrl_ref in [(1, "ME", cm_ref), (0, "SE", cs_ref)]:
            for tool in tools_present:
                t_items = [x for x in subset_loci if x["tool"] == tool and x["is_me"] == is_me]
                if not t_items:
                    continue
                st_all = summarize_stratum(t_items, ctrl_ref)
                if scope_name == "pooled_all_cohorts":
                    summary_json["pooled_by_tool_stratum"][f"{tool}__{ex_lab}"] = st_all
                add_row(scope_name, "ALL", tool, ex_lab, "all", "all", st_all)

                # Stratify by uniqueness: shared (>=2 tools) vs unique (1 tool)
                for u_flag, u_lab in [(0, "shared"), (1, "unique")]:
                    u_items = [x for x in t_items if x["is_unique"] == u_flag]
                    if not u_items:
                        continue
                    st_u = summarize_stratum(u_items, ctrl_ref)
                    if scope_name == "pooled_all_cohorts":
                        summary_json["pooled_by_tool_uniqueness"][f"{tool}__{ex_lab}__{u_lab}"] = st_u
                    add_row(scope_name, "ALL", tool, ex_lab, "all", u_lab, st_u)

                # Stratify by strand-flip artifact status (non-flip vs CT-AC strand-flip!) for ME
                if is_me == 1 and scope_name == "pooled_all_cohorts":
                    for flip_flag, flip_lab in [(0, "non_strand_flip"), (1, "strand_flip_ctac")]:
                        f_items = [x for x in t_items if x["is_strand_flip_splice"] == flip_flag]
                        if f_items:
                            st_f = summarize_stratum(f_items, ctrl_ref)
                            summary_json["pooled_by_tool_stratum"][f"{tool}__ME__{flip_lab}"] = st_f
                            add_row("pooled_strand_flip", "ALL", tool, "ME", flip_lab, "all", st_f)

                # Stratify by class (u, x, i)
                for cls in ("u", "x", "i"):
                    c_items = [x for x in t_items if x["class_code"] == cls]
                    if not c_items:
                        continue
                    st_c = summarize_stratum(c_items, ctrl_ref)
                    if scope_name == "pooled_all_cohorts":
                        summary_json["pooled_by_tool_class"][f"{tool}__{ex_lab}__{cls}"] = st_c
                    add_row(scope_name, "ALL", tool, ex_lab, cls, "all", st_c)

                    # Also x-non-strand-flip (true antisense, excluding CT-AC coding-gene flip bleed-through!)
                    if cls == "x" and is_me == 1 and scope_name == "pooled_all_cohorts":
                        x_nf = [x for x in c_items if x["is_strand_flip_splice"] == 0]
                        if x_nf:
                            st_xnf = summarize_stratum(x_nf, ctrl_ref)
                            summary_json["pooled_by_tool_class"][f"{tool}__ME__x_non_flip"] = st_xnf
                            add_row("pooled_strand_flip", "ALL", tool, "ME", "x_non_flip", "all", st_xnf)

                    # Also u-intergenic unique vs shared! (Crucial confound-free test!)
                    if cls == "u" and scope_name == "pooled_all_cohorts":
                        for u_flag, u_lab in [(0, "shared"), (1, "unique")]:
                            cu_items = [x for x in c_items if x["is_unique"] == u_flag]
                            if cu_items:
                                st_cu = summarize_stratum(cu_items, ctrl_ref)
                                summary_json["pooled_by_tool_uniqueness"][f"{tool}__{ex_lab}__u_{u_lab}"] = st_cu
                                add_row(scope_name, "ALL", tool, ex_lab, "u", u_lab, st_cu)

    # Pairwise statistical tests: Confluence-unique ME vs each SOTA-unique ME (both all u+x+i AND u-only intergenic!)
    for cls_filter, cls_tag in [(None, "all"), ("u", "u_intergenic")]:
        for conf_tool in ("confluence_rna", "confluence_joint"):
            c_uniq_me = [
                x
                for x in loci
                if x["tool"] == conf_tool
                and x["is_me"] == 1
                and x["is_unique"] == 1
                and (cls_filter is None or x["class_code"] == cls_filter)
            ]
            if not c_uniq_me:
                continue
            pw: dict[str, Any] = {}
            for stool in SOTA_TOOLS:
                s_uniq_me = [
                    x
                    for x in loci
                    if x["tool"] == stool
                    and x["is_me"] == 1
                    and x["is_unique"] == 1
                    and (cls_filter is None or x["class_code"] == cls_filter)
                ]
                if not s_uniq_me:
                    continue
                entry: dict[str, Any] = {"n_conf": len(c_uniq_me), "n_sota": len(s_uniq_me)}
                for metric in ("refseq_all_locus", "refseq_cur_locus", "ccre_pls_250", "ccre_prom_250", "ccre_prom_enh_250", "ccre_prom_enh_500", "has_phastcons_elem"):
                    a = sum(x[metric] for x in c_uniq_me)
                    b = len(c_uniq_me) - a
                    c_ = sum(x[metric] for x in s_uniq_me)
                    d = len(s_uniq_me) - c_
                    _, pv = fisher_exact([[a, b], [c_, d]], alternative="two-sided")
                    entry[f"{metric}_conf_pct"] = round(a / len(c_uniq_me) * 100, 2)
                    entry[f"{metric}_sota_pct"] = round(c_ / len(s_uniq_me) * 100, 2)
                    entry[f"{metric}_fisher_p"] = float(pv)
                c_pp = [x["mean_phylop241"] for x in c_uniq_me if x.get("mean_phylop241") is not None]
                s_pp = [x["mean_phylop241"] for x in s_uniq_me if x.get("mean_phylop241") is not None]
                c_pce = [x["phastcons_elem_bp_frac"] for x in c_uniq_me]
                s_pce = [x["phastcons_elem_bp_frac"] for x in s_uniq_me]
                if len(c_pp) >= 5 and len(s_pp) >= 5:
                    entry["phylop241_conf_med"] = round(float(np.median(c_pp)), 4)
                    entry["phylop241_sota_med"] = round(float(np.median(s_pp)), 4)
                    entry["phylop241_mwu_p"] = float(mannwhitneyu(c_pp, s_pp, alternative="two-sided").pvalue)
                if len(c_pce) >= 5 and len(s_pce) >= 5:
                    entry["pce_bp_conf_mean_pct"] = round(float(np.mean(c_pce) * 100.0), 2)
                    entry["pce_bp_sota_mean_pct"] = round(float(np.mean(s_pce) * 100.0), 2)
                    entry["pce_bp_mwu_p"] = float(mannwhitneyu(c_pce, s_pce, alternative="two-sided").pvalue)
                pw[stool] = entry
            summary_json["pairwise_unique_tests"][f"{conf_tool}__{cls_tag}"] = pw

    # Per-cohort breakdown (including Nascent Pol II active transcription!)
    for cohort in cohorts_in_tsv:
        has_nasc = cohort in nascent_meta
        c_ctrl_me = nascent_meta[cohort]["ctrl_me"] if has_nasc else ctrl_me
        c_ctrl_se = nascent_meta[cohort]["ctrl_se"] if has_nasc else ctrl_se
        if has_nasc:
            # Store cohort nascent control stats
            summary_json["nascent_pol2_summary"][f"{cohort}__random_control__ME"] = summarize_stratum(c_ctrl_me, None, has_nascent=True)
            summary_json["nascent_pol2_summary"][f"{cohort}__random_control__SE"] = summarize_stratum(c_ctrl_se, None, has_nascent=True)
            add_row("per_cohort", cohort, "random_control", "ME", "ctrl", "control", summary_json["nascent_pol2_summary"][f"{cohort}__random_control__ME"])
            add_row("per_cohort", cohort, "random_control", "SE", "ctrl", "control", summary_json["nascent_pol2_summary"][f"{cohort}__random_control__SE"])

        for is_me, ex_lab, cref in [(1, "ME", c_ctrl_me), (0, "SE", c_ctrl_se)]:
            for tool in tools_present:
                ct_items = [x for x in loci if x["cohort"] == cohort and x["tool"] == tool and x["is_me"] == is_me]
                if not ct_items:
                    continue
                st = summarize_stratum(ct_items, cref, has_nascent=has_nasc)
                summary_json["per_cohort_tool_stratum"][f"{cohort}__{tool}__{ex_lab}"] = st
                add_row("per_cohort", cohort, tool, ex_lab, "all", "all", st)
                if has_nasc:
                    summary_json["nascent_pol2_summary"][f"{cohort}__{tool}__{ex_lab}"] = st
                    # Also unique & u-intergenic nascent Pol II per cohort
                    for u_flag, u_lab in [(0, "shared"), (1, "unique")]:
                        ui = [x for x in ct_items if x["is_unique"] == u_flag]
                        if ui:
                            stu = summarize_stratum(ui, cref, has_nascent=True)
                            summary_json["nascent_pol2_summary"][f"{cohort}__{tool}__{ex_lab}__{u_lab}"] = stu
                            add_row("per_cohort_nascent", cohort, tool, ex_lab, "all", u_lab, stu)
                    u_only = [x for x in ct_items if x["class_code"] == "u"]
                    if u_only:
                        stu_cls = summarize_stratum(u_only, cref, has_nascent=True)
                        summary_json["nascent_pol2_summary"][f"{cohort}__{tool}__{ex_lab}__class_u"] = stu_cls
                        add_row("per_cohort_nascent", cohort, tool, ex_lab, "u", "all", stu_cls)

    # Save summary CSV & JSON
    csv_path = REPORT_DIR / "bio_evidence_summary.csv"
    all_cols: list[str] = []
    seen_cols: set[str] = set()
    for r in summary_rows:
        for k in r.keys():
            if k not in seen_cols:
                seen_cols.add(k)
                all_cols.append(k)
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=all_cols)
        w.writeheader()
        w.writerows(summary_rows)
    print(f"[Output] wrote {csv_path} ({len(summary_rows)} rows)")

    json_path = REPORT_DIR / "bio_evidence_summary.json"
    json_path.write_text(json.dumps(summary_json, indent=2))
    print(f"[Output] wrote {json_path}")

    # Module F: Case studies
    if run_cases:
        cases = verify_and_extract_case_studies(gencode, refseq, ccre, pce, chrs_test, n_target=8)
        cs_json = REPORT_DIR / "case_studies.json"
        cs_md = REPORT_DIR / "case_studies.md"
        cs_json.write_text(json.dumps(cases, indent=2))
        write_case_studies_md(cases, cs_md)
        print(f"[Output] wrote {cs_json} and {cs_md} ({len(cases)} verified Confluence-unique case studies)")

    print(f"[Done] Total runtime: {time.time() - t_start:.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser(description="Independent biological validation of de novo assembled genes")
    ap.add_argument(
        "--stage",
        choices=["kinetics_and_cases", "cases_only", "all"],
        default="all",
        help="Run Stage 1 (kinetics + case studies), cases_only, or full Stage 2 on candidate TSV",
    )
    ap.add_argument(
        "--candidate-tsv",
        type=Path,
        default=REPORT_DIR / "denovo_candidate_loci_for_bio.tsv",
        help="Path to candidate loci TSV generated by eval_denovo_genes.py",
    )
    ap.add_argument("--workers", type=int, default=2, help="Polite parallel remote pyBigWig workers")
    ap.add_argument("--max-se-cons", type=int, default=250, help="Max SE loci per cohort x tool x class for remote BigWig conservation")
    ap.add_argument("--skip-cases", action="store_true", help="Skip case-study extraction")
    args = ap.parse_args()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    if args.stage in ("kinetics_and_cases", "cases_only"):
        chrs_test = {"chr1", "chr10", "chrX"}
        canonical_chrs = {f"chr{i}" for i in range(1, 23)} | {"chrX"}
        gencode = GencodeIndex(GENCODE_GTF, chrs=canonical_chrs)
        refseq = RefSeqIndex(REFSEQ_ALL_GTF, REFSEQ_CURATED_TXT, chrs=canonical_chrs)
        ccre = CcreIndex(CCRE_V4_BED, chrs=canonical_chrs)
        pce = PhastConsElemIndex(PHASTCONS_ELEM_TXT, chrs=canonical_chrs)

        if args.stage == "kinetics_and_cases":
            kin = eval_confluence_kinetics(gencode, chrs_test)
            kin_csv = REPORT_DIR / "bio_evidence_kinetics.csv"
            with open(kin_csv, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(kin["rows"][0].keys()))
                w.writeheader()
                w.writerows(kin["rows"])
            (REPORT_DIR / "bio_evidence_kinetics.json").write_text(
                json.dumps({k: v for k, v in kin.items() if k != "rows"}, indent=2)
            )
            print(f"[Stage1] wrote {kin_csv}")

        cases = verify_and_extract_case_studies(gencode, refseq, ccre, pce, chrs_test, n_target=8)
        (REPORT_DIR / "case_studies.json").write_text(json.dumps(cases, indent=2))
        write_case_studies_md(cases, REPORT_DIR / "case_studies.md")
        print(f"[Stage1] wrote case_studies.json and case_studies.md ({len(cases)} cases)")
    else:
        if not args.candidate_tsv.exists():
            print(f"ERROR: candidate TSV not found: {args.candidate_tsv}", file=sys.stderr)
            sys.exit(1)
        run_full_bio_evaluation(
            args.candidate_tsv,
            workers=args.workers,
            max_se_cons_per_group=args.max_se_cons,
            run_cases=not args.skip_cases,
        )


if __name__ == "__main__":
    main()
