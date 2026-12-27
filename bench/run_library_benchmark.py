#!/usr/bin/env python3
"""
bench/run_library_benchmark.py — Comprehensive Diverse RNA-seq Library Types & New Held-Out Datasets Benchmark.

Orchestrates:
  1. prepare-truths: Build deduplicated PacBio union GTFs, CAGE TSS BEDs, and BED12 refs for RSeQC.
  2. slice-and-audit: Slice newly downloaded ENCODE GRCh38 BAMs to held-out chr1,chr10,chrX,
     and audit every BAM (PE/SE, read length, pysam + RSeQC infer_experiment strandness,
     intronic read fraction, primary/spliced counts) into library_provenance.json.
  3. align-celegans: Build WBcel235 STAR index and align wild-type N2 RNA-seq + GRO-seq under flock.
  4. run-assemblers: Run Confluence (zero flags!) and SOTA baselines (StringTie3 default & -N,
     Scallop2, PsiCLASS, Aletsch; plus Confluence --long vs StringTie3 --mix/-L on hybrid cohorts)
     with every timed run serialized under `flock` and GNU `time -v`.
  5. evaluate: Evaluate all cohorts with bench/eval_suite.py and aggregate library_summary.csv,
     new_datasets_summary.csv, and nuclear-vs-cytosolic landmark metrics.
  6. plot: Generate publication-grade figures bench/reports/fig_library_benchmark.{png,pdf}
     and bench/reports/fig_new_datasets.{png,pdf}.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pysam

REPO = Path(__file__).resolve().parent.parent
BENCH_DIR = REPO / "bench"
DATA_DIR = BENCH_DIR / "data" / "library_types"
RAW_ENCODE_DIR = DATA_DIR / "encode_raw"
BAMS_TEST_DIR = DATA_DIR / "bams_test_chrs"
TRUTH_DIR = DATA_DIR / "truth"
CELEGANS_DIR = DATA_DIR / "celegans"
RESULTS_DIR = BENCH_DIR / "results" / "library_types"
REPORTS_DIR = BENCH_DIR / "reports" / "library_types"
TOP_REPORTS_DIR = BENCH_DIR / "reports"

CONFLUENCE_BIN = REPO / "target" / "release" / "confluence"
EVAL_SUITE_PY = BENCH_DIR / "eval_suite.py"
LOCK_FILE = Path(os.environ.get("CONFLUENCE_BENCH_LOCK", str(Path(tempfile.gettempdir()) / "confluence_bench_cpu.lock")))

APPTAINER_DIR = Path(os.environ["CONFLUENCE_APPTAINER_DIR"]) if os.environ.get("CONFLUENCE_APPTAINER_DIR") else None
SAMTOOLS_SIF = APPTAINER_DIR / "samtools_1.25.sif" if APPTAINER_DIR else None
STAR_SIF = APPTAINER_DIR / "star_2.7.11b.sif" if APPTAINER_DIR else None
RSEQC_SIF = APPTAINER_DIR / "rseqc_5.0.6.sif" if APPTAINER_DIR else None

GRCH38_FA = BENCH_DIR / "data" / "references" / "grch38" / "GRCh38.primary_assembly.genome.fa"
GRCH38_GTF = BENCH_DIR / "data" / "references" / "grch38" / "gencode.v46.annotation.gtf"
GRCH38_POLYA = BENCH_DIR / "data" / "references" / "grch38" / "atlas.clusters.2.0.GRCh38.96.chr.bed.gz"

CELEGANS_FA = CELEGANS_DIR / "ref" / "Caenorhabditis_elegans.WBcel235.dna.toplevel.fa"
CELEGANS_GTF = CELEGANS_DIR / "ref" / "Caenorhabditis_elegans.WBcel235.113.gtf"

TEST_CHRS = ["chr1", "chr10", "chrX"]
TEST_CHRS_STR = "chr1,chr10,chrX"

# Map of new downloaded ENCODE BAMs -> sliced test-chr tag
NEW_ENCODE_SLICES: dict[str, dict[str, str]] = {
    "polya_pe_unstranded_gm12878_ENCFF277QKF": {
        "src": str(RAW_ENCODE_DIR / "ENCSR077AZT_ENCFF277QKF.bam"),
        "experiment": "ENCSR077AZT",
        "file_accession": "ENCFF277QKF",
        "biosample": "GM12878",
        "assay": "polyA plus RNA-seq (PE unstranded)",
    },
    "total_pe_fr_dc_ENCFF199OVO": {
        "src": str(RAW_ENCODE_DIR / "ENCSR519NFO_ENCFF199OVO.bam"),
        "experiment": "ENCSR519NFO",
        "file_accession": "ENCFF199OVO",
        "biosample": "Dendritic cell (primary)",
        "assay": "total RNA-seq (PE forward-stranded)",
    },
    "polya_se_fr_gm12878_ENCFF494VHA": {
        "src": str(RAW_ENCODE_DIR / "ENCSR297UBP_ENCFF494VHA.bam"),
        "experiment": "ENCSR297UBP",
        "file_accession": "ENCFF494VHA",
        "biosample": "GM12878",
        "assay": "polyA plus RNA-seq (SE forward-stranded)",
    },
    "nuclear_total_pe_rf_hepg2_ENCFF552ETT": {
        "src": str(RAW_ENCODE_DIR / "ENCSR061SFU_ENCFF552ETT.bam"),
        "experiment": "ENCSR061SFU",
        "file_accession": "ENCFF552ETT",
        "biosample": "HepG2 (nuclear fraction)",
        "assay": "total RNA-seq (nuclear PE RF)",
    },
    "cytosolic_total_pe_rf_hepg2_ENCFF376ALQ": {
        "src": str(RAW_ENCODE_DIR / "ENCSR862HPO_ENCFF376ALQ.bam"),
        "experiment": "ENCSR862HPO",
        "file_accession": "ENCFF376ALQ",
        "biosample": "HepG2 (cytosolic fraction)",
        "assay": "total RNA-seq (cytosolic PE RF)",
    },
    "scrna_30cell_gm12878_ENCFF315HXX": {
        "src": str(RAW_ENCODE_DIR / "ENCSR000AIZ_ENCFF315HXX.bam"),
        "experiment": "ENCSR000AIZ",
        "file_accession": "ENCFF315HXX",
        "biosample": "GM12878 (30-cell scRNA-seq pool)",
        "assay": "scRNA-seq SMART-seq/Nextera pseudobulk",
    },
    "lowinput_10pg_gm12878_ENCFF053HTJ": {
        "src": str(RAW_ENCODE_DIR / "ENCSR889TRN_ENCFF053HTJ.bam"),
        "experiment": "ENCSR889TRN",
        "file_accession": "ENCFF053HTJ",
        "biosample": "GM12878 (10 pg ultra-low-input)",
        "assay": "polyA+ oligo-dT SMART-seq/Nextera (10 pg)",
    },
}


def get_dataset_specs() -> dict[str, dict[str, Any]]:
    """Canonical specification of Part 1 (Library Protocol Matrix) and Part 2 (New Datasets)."""
    b = BAMS_TEST_DIR
    t = TRUTH_DIR
    ce_bams = CELEGANS_DIR / "bams"
    return {
        # ------------------------------------------------------------------
        # PART 1: Diverse RNA-seq Library Protocol Matrix (chr1,chr10,chrX)
        # ------------------------------------------------------------------
        "lib_polya_pe_rf_gm12878": {
            "part": "library_types",
            "label": "GM12878 PolyA+ (PE RF)",
            "group": "PolyA+ vs Total",
            "organism": "Homo sapiens",
            "biosample": "GM12878",
            "accessions": ["ENCSR000COQ/ENCFF709IUX"],
            "rna": [b / "polya_pe_rf_gm12878_ENCFF709IUX.chr1_chr10_chrX.bam"],
            "nascent": [],
            "long": [],
            "fasta": GRCH38_FA,
            "ref_gtf": GRCH38_GTF,
            "pacbio_gtf": t / "gm12878_pacbio_union.chr1_chr10_chrX.gtf",
            "tss_bed": t / "gm12878_cage.chr1_chr10_chrX.bed",
            "polya_bed": GRCH38_POLYA,
            "chrs": TEST_CHRS_STR,
        },
        "lib_total_se_rf_gm12878": {
            "part": "library_types",
            "label": "GM12878 Total (SE RF)",
            "group": "PolyA+ vs Total / SE",
            "organism": "Homo sapiens",
            "biosample": "GM12878",
            "accessions": ["ENCSR820PHH/ENCFF800HIP"],
            "rna": [b / "total_se_rf_gm12878_ENCFF800HIP.chr1_chr10_chrX.bam"],
            "nascent": [],
            "long": [],
            "fasta": GRCH38_FA,
            "ref_gtf": GRCH38_GTF,
            "pacbio_gtf": t / "gm12878_pacbio_union.chr1_chr10_chrX.gtf",
            "tss_bed": t / "gm12878_cage.chr1_chr10_chrX.bed",
            "polya_bed": GRCH38_POLYA,
            "chrs": TEST_CHRS_STR,
        },
        "lib_polya_pe_rf_liver": {
            "part": "library_types",
            "label": "Liver PolyA+ (PE RF)",
            "group": "Matched PolyA+ vs Total",
            "organism": "Homo sapiens",
            "biosample": "Liver",
            "accessions": ["ENCSR714KDG/ENCFF131MIC"],
            "rna": [b / "polya_pe_rf_liver_ENCFF131MIC.chr1_chr10_chrX.bam"],
            "nascent": [],
            "long": [],
            "fasta": GRCH38_FA,
            "ref_gtf": GRCH38_GTF,
            "pacbio_gtf": None,
            "tss_bed": None,
            "polya_bed": GRCH38_POLYA,
            "chrs": TEST_CHRS_STR,
        },
        "lib_total_pe_rf_liver": {
            "part": "library_types",
            "label": "Liver Total (PE RF)",
            "group": "Matched PolyA+ vs Total",
            "organism": "Homo sapiens",
            "biosample": "Liver",
            "accessions": ["ENCSR000AEU/ENCFF584FBF"],
            "rna": [b / "total_pe_rf_liver_ENCFF584FBF.chr1_chr10_chrX.bam"],
            "nascent": [],
            "long": [],
            "fasta": GRCH38_FA,
            "ref_gtf": GRCH38_GTF,
            "pacbio_gtf": None,
            "tss_bed": None,
            "polya_bed": GRCH38_POLYA,
            "chrs": TEST_CHRS_STR,
        },
        "lib_total_pe_rf_heart": {
            "part": "library_types",
            "label": "Heart Total (PE RF)",
            "group": "PolyA+ vs Total",
            "organism": "Homo sapiens",
            "biosample": "Heart",
            "accessions": ["ENCSR000AHH/ENCFF331CGL"],
            "rna": [b / "total_pe_rf_heart_ENCFF331CGL.chr1_chr10_chrX.bam"],
            "nascent": [],
            "long": [],
            "fasta": GRCH38_FA,
            "ref_gtf": GRCH38_GTF,
            "pacbio_gtf": None,
            "tss_bed": None,
            "polya_bed": GRCH38_POLYA,
            "chrs": TEST_CHRS_STR,
        },
        "lib_polya_se36_unstranded_heart": {
            "part": "library_types",
            "label": "Heart PolyA+ (SE 36bp Unstr.)",
            "group": "Single-End & Short-Read",
            "organism": "Homo sapiens",
            "biosample": "Heart",
            "accessions": ["ENCSR047LLJ/ENCFF043IQL"],
            "rna": [b / "polya_se36_unstranded_heart_ENCFF043IQL.chr1_chr10_chrX.bam"],
            "nascent": [],
            "long": [],
            "fasta": GRCH38_FA,
            "ref_gtf": GRCH38_GTF,
            "pacbio_gtf": None,
            "tss_bed": None,
            "polya_bed": GRCH38_POLYA,
            "chrs": TEST_CHRS_STR,
        },
        "lib_polya_pe_unstranded_xs_gm12878": {
            "part": "library_types",
            "label": "GM12878 PolyA+ (PE Unstr. +XS)",
            "group": "Strand Polarity",
            "organism": "Homo sapiens",
            "biosample": "GM12878",
            "accessions": ["ENCSR077AZT/ENCFF277QKF(+XS)"],
            "rna": [b / "polya_pe_unstranded_xs_gm12878_ENCFF277QKF.chr1_chr10_chrX.bam"],
            "nascent": [],
            "long": [],
            "fasta": GRCH38_FA,
            "ref_gtf": GRCH38_GTF,
            "pacbio_gtf": t / "gm12878_pacbio_union.chr1_chr10_chrX.gtf",
            "tss_bed": t / "gm12878_cage.chr1_chr10_chrX.bed",
            "polya_bed": GRCH38_POLYA,
            "chrs": TEST_CHRS_STR,
        },
        "lib_polya_pe_unstranded_gm12878": {
            "part": "library_types",
            "label": "GM12878 PolyA+ (PE Unstr., no XS)",
            "group": "Strand Polarity",
            "organism": "Homo sapiens",
            "biosample": "GM12878",
            "accessions": ["ENCSR077AZT/ENCFF277QKF"],
            "rna": [b / "polya_pe_unstranded_gm12878_ENCFF277QKF.chr1_chr10_chrX.bam"],
            "nascent": [],
            "long": [],
            "fasta": GRCH38_FA,
            "ref_gtf": GRCH38_GTF,
            "pacbio_gtf": t / "gm12878_pacbio_union.chr1_chr10_chrX.gtf",
            "tss_bed": t / "gm12878_cage.chr1_chr10_chrX.bed",
            "polya_bed": GRCH38_POLYA,
            "chrs": TEST_CHRS_STR,
        },
        "lib_total_pe_fr_dc": {
            "part": "library_types",
            "label": "Dendritic Cell Total (PE FR)",
            "group": "Strand Polarity",
            "organism": "Homo sapiens",
            "biosample": "Dendritic cell",
            "accessions": ["ENCSR519NFO/ENCFF199OVO"],
            "rna": [b / "total_pe_fr_dc_ENCFF199OVO.chr1_chr10_chrX.bam"],
            "nascent": [],
            "long": [],
            "fasta": GRCH38_FA,
            "ref_gtf": GRCH38_GTF,
            "pacbio_gtf": None,
            "tss_bed": None,
            "polya_bed": GRCH38_POLYA,
            "chrs": TEST_CHRS_STR,
        },
        "lib_polya_se_fr_gm12878": {
            "part": "library_types",
            "label": "GM12878 PolyA+ (SE 76bp FR)",
            "group": "Strand Polarity",
            "organism": "Homo sapiens",
            "biosample": "GM12878",
            "accessions": ["ENCSR297UBP/ENCFF494VHA"],
            "rna": [b / "polya_se_fr_gm12878_ENCFF494VHA.chr1_chr10_chrX.bam"],
            "nascent": [],
            "long": [],
            "fasta": GRCH38_FA,
            "ref_gtf": GRCH38_GTF,
            "pacbio_gtf": t / "gm12878_pacbio_union.chr1_chr10_chrX.gtf",
            "tss_bed": t / "gm12878_cage.chr1_chr10_chrX.bed",
            "polya_bed": GRCH38_POLYA,
            "chrs": TEST_CHRS_STR,
        },
        "lib_nuclear_total_pe_rf_hepg2": {
            "part": "library_types",
            "label": "HepG2 Nuclear Total (PE RF)",
            "group": "Subcellular Fraction",
            "organism": "Homo sapiens",
            "biosample": "HepG2 nucleus",
            "accessions": ["ENCSR061SFU/ENCFF552ETT"],
            "rna": [b / "nuclear_total_pe_rf_hepg2_ENCFF552ETT.chr1_chr10_chrX.bam"],
            "nascent": [],
            "long": [],
            "fasta": GRCH38_FA,
            "ref_gtf": GRCH38_GTF,
            "pacbio_gtf": t / "hepg2_pacbio_union.chr1_chr10_chrX.gtf",
            "tss_bed": t / "hepg2_cage.chr1_chr10_chrX.bed",
            "polya_bed": GRCH38_POLYA,
            "chrs": TEST_CHRS_STR,
        },
        "lib_cytosolic_total_pe_rf_hepg2": {
            "part": "library_types",
            "label": "HepG2 Cytosolic Total (PE RF)",
            "group": "Subcellular Fraction",
            "organism": "Homo sapiens",
            "biosample": "HepG2 cytosol",
            "accessions": ["ENCSR862HPO/ENCFF376ALQ"],
            "rna": [b / "cytosolic_total_pe_rf_hepg2_ENCFF376ALQ.chr1_chr10_chrX.bam"],
            "nascent": [],
            "long": [],
            "fasta": GRCH38_FA,
            "ref_gtf": GRCH38_GTF,
            "pacbio_gtf": t / "hepg2_pacbio_union.chr1_chr10_chrX.gtf",
            "tss_bed": t / "hepg2_cage.chr1_chr10_chrX.bed",
            "polya_bed": GRCH38_POLYA,
            "chrs": TEST_CHRS_STR,
        },
        "lib_scrna_30cell_gm12878": {
            "part": "library_types",
            "label": "GM12878 30-Cell scRNA Pool",
            "group": "Low-Input / scRNA",
            "organism": "Homo sapiens",
            "biosample": "GM12878 (30-cell pool)",
            "accessions": ["ENCSR000AIZ/ENCFF315HXX"],
            "rna": [b / "scrna_30cell_gm12878_ENCFF315HXX.chr1_chr10_chrX.bam"],
            "nascent": [],
            "long": [],
            "fasta": GRCH38_FA,
            "ref_gtf": GRCH38_GTF,
            "pacbio_gtf": t / "gm12878_pacbio_union.chr1_chr10_chrX.gtf",
            "tss_bed": t / "gm12878_cage.chr1_chr10_chrX.bed",
            "polya_bed": GRCH38_POLYA,
            "chrs": TEST_CHRS_STR,
        },
        "lib_lowinput_10pg_gm12878": {
            "part": "library_types",
            "label": "GM12878 10 pg SMART-seq",
            "group": "Low-Input / scRNA",
            "organism": "Homo sapiens",
            "biosample": "GM12878 (10 pg)",
            "accessions": ["ENCSR889TRN/ENCFF053HTJ"],
            "rna": [b / "lowinput_10pg_gm12878_ENCFF053HTJ.chr1_chr10_chrX.bam"],
            "nascent": [],
            "long": [],
            "fasta": GRCH38_FA,
            "ref_gtf": GRCH38_GTF,
            "pacbio_gtf": t / "gm12878_pacbio_union.chr1_chr10_chrX.gtf",
            "tss_bed": t / "gm12878_cage.chr1_chr10_chrX.bed",
            "polya_bed": GRCH38_POLYA,
            "chrs": TEST_CHRS_STR,
        },
        # ------------------------------------------------------------------
        # PART 2: Brand-New Unseen Held-Out Biological Datasets & 4th Species
        # ------------------------------------------------------------------
        "heart_test_chrs": {
            "part": "new_datasets",
            "label": "Human Heart (Primary)",
            "group": "Unseen Human Tissue",
            "organism": "Homo sapiens",
            "biosample": "Heart (polyA+ + total + PacBio)",
            "accessions": ["ENCSR047LLJ/ENCFF043IQL", "ENCSR000AHH/ENCFF331CGL", "ENCSR746FEO/ENCFF158WQN"],
            "rna": [
                b / "polya_se36_unstranded_heart_ENCFF043IQL.chr1_chr10_chrX.bam",
                b / "total_pe_rf_heart_ENCFF331CGL.chr1_chr10_chrX.bam",
            ],
            "nascent": [],
            "long": [b / "heart_pacbio_ENCFF158WQN.chr1_chr10_chrX.bam"],
            "fasta": GRCH38_FA,
            "ref_gtf": GRCH38_GTF,
            "pacbio_gtf": None,
            "tss_bed": None,
            "polya_bed": GRCH38_POLYA,
            "chrs": TEST_CHRS_STR,
        },
        "liver_test_chrs": {
            "part": "new_datasets",
            "label": "Human Liver (Primary)",
            "group": "Unseen Human Tissue",
            "organism": "Homo sapiens",
            "biosample": "Liver (polyA+ + total)",
            "accessions": ["ENCSR714KDG/ENCFF131MIC", "ENCSR000AEU/ENCFF584FBF"],
            "rna": [
                b / "polya_pe_rf_liver_ENCFF131MIC.chr1_chr10_chrX.bam",
                b / "total_pe_rf_liver_ENCFF584FBF.chr1_chr10_chrX.bam",
            ],
            "nascent": [],
            "long": [],
            "fasta": GRCH38_FA,
            "ref_gtf": GRCH38_GTF,
            "pacbio_gtf": None,
            "tss_bed": None,
            "polya_bed": GRCH38_POLYA,
            "chrs": TEST_CHRS_STR,
        },
        "h1_hesc_test_chrs": {
            "part": "new_datasets",
            "label": "Human H1-hESC (Stem Cell)",
            "group": "Unseen Human Cell",
            "organism": "Homo sapiens",
            "biosample": "H1-hESC (polyA+ + total + PacBio)",
            "accessions": ["ENCSR670WQY/ENCFF365DFR", "ENCSR712GOC/ENCFF729LDK", "ENCSR049AYR/ENCFF627FKX"],
            "rna": [
                b / "h1_hesc_polya_ENCFF365DFR.chr1_chr10_chrX.bam",
                b / "h1_hesc_total_ENCFF729LDK.chr1_chr10_chrX.bam",
            ],
            "nascent": [],
            "long": [b / "h1_hesc_pacbio_ENCFF627FKX.chr1_chr10_chrX.bam"],
            "fasta": GRCH38_FA,
            "ref_gtf": GRCH38_GTF,
            "pacbio_gtf": t / "h1_hesc_pacbio_union.chr1_chr10_chrX.gtf",
            "tss_bed": t / "h1_hesc_cage.chr1_chr10_chrX.bed",
            "polya_bed": GRCH38_POLYA,
            "chrs": TEST_CHRS_STR,
        },
        "celegans_n2_full": {
            "part": "new_datasets",
            "label": "C. elegans N2 (Full, 4th Species)",
            "group": "Zero-Shot Cross-Phylum",
            "organism": "Caenorhabditis elegans",
            "biosample": "Wild-type N2 OP50 (RNA + GRO-seq)",
            "accessions": ["GSE153088/GSM4633950", "GSE153088/GSM4633951", "GSE155072/GSM4694757", "GSE155072/GSM4694758"],
            "rna": [
                ce_bams / "GSM4633950_rna.bam",
                ce_bams / "GSM4633951_rna.bam",
            ],
            "nascent": [
                ce_bams / "GSM4694757_groseq.bam",
                ce_bams / "GSM4694758_groseq.bam",
            ],
            "long": [],
            "fasta": CELEGANS_FA,
            "ref_gtf": CELEGANS_GTF,
            "pacbio_gtf": None,
            "tss_bed": None,
            "polya_bed": None,
            "chrs": None,
        },
    }


def _rel_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO.resolve()))
    except ValueError:
        return str(path)


def _find_gnu_time() -> str | None:
    for cand in (shutil.which("gtime"), "/usr/bin/time", shutil.which("time")):
        if not cand or not Path(cand).exists():
            continue
        try:
            chk = subprocess.run([cand, "--version"], capture_output=True, text=True, timeout=5)
            if "GNU" in (chk.stdout + chk.stderr):
                return cand
        except Exception:
            continue
    return None


_GNU_TIME_BIN: str | None = _find_gnu_time()


def apptainer_exec(sif: Path | None, inner: list[str], binds: list[Path] | None = None) -> list[str]:
    if sif is None or not sif.exists() or not shutil.which("apptainer"):
        return list(inner)
    cmd = ["apptainer", "exec"]
    seen: set[str] = set()
    for p in binds or []:
        rp = str(p.resolve())
        if rp not in seen:
            seen.add(rp)
            cmd.extend(["--bind", f"{rp}:{rp}"])
    cmd.append(str(sif))
    cmd.extend(inner)
    return cmd


def run_samtools(args: list[str], binds: list[Path] | None = None) -> subprocess.CompletedProcess[str]:
    cmd = apptainer_exec(SAMTOOLS_SIF, ["samtools", *args], binds=binds)
    return subprocess.run(cmd, check=True, capture_output=True, text=True)


def parse_time_v(stderr_text: str) -> dict[str, Any]:
    wall_sec = user_sec = sys_sec = None
    max_rss_kb = None
    for line in stderr_text.splitlines():
        s = line.strip()
        if s.startswith("User time (seconds):"):
            user_sec = float(s.split(":", 1)[1].strip())
        elif s.startswith("System time (seconds):"):
            sys_sec = float(s.split(":", 1)[1].strip())
        elif s.startswith("Elapsed (wall clock) time"):
            val = s.split(": ", 1)[-1].strip()
            parts = [float(p) for p in val.split(":")]
            if len(parts) == 2:
                wall_sec = parts[0] * 60.0 + parts[1]
            elif len(parts) == 3:
                wall_sec = parts[0] * 3600.0 + parts[1] * 60.0 + parts[2]
        elif s.startswith("Maximum resident set size (kbytes):"):
            max_rss_kb = int(s.split(":", 1)[1].strip())
    return {
        "wall_sec": round(wall_sec, 3) if wall_sec is not None else None,
        "user_sec": round(user_sec, 3) if user_sec is not None else None,
        "sys_sec": round(sys_sec, 3) if sys_sec is not None else None,
        "max_rss_kb": max_rss_kb,
        "max_rss_mb": round(max_rss_kb / 1024.0, 2) if max_rss_kb is not None else None,
        "max_rss_gb": round(max_rss_kb / (1024.0 * 1024.0), 4) if max_rss_kb is not None else None,
    }


def run_locked_timed(
    cmd: list[str],
    meta_path: Path,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run cmd serialized under `flock` and timed with GNU `time -v` (when available)."""
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    timed_cmd = [_GNU_TIME_BIN, "-v", *cmd] if _GNU_TIME_BIN else list(cmd)
    full_cmd = ["flock", str(LOCK_FILE), *timed_cmd] if shutil.which("flock") else timed_cmd
    print(f"[locked-run] {' '.join(cmd)}", flush=True)
    proc = subprocess.run(full_cmd, capture_output=True, text=True)
    metrics = parse_time_v(proc.stderr)
    record: dict[str, Any] = {
        "command": cmd,
        "exit_code": proc.returncode,
        **metrics,
    }
    if extra_meta:
        record.update(extra_meta)
    meta_path.write_text(json.dumps(record, indent=2))
    meta_path.with_suffix(".log").write_text(
        "=== STDOUT ===\n" + proc.stdout + "\n=== STDERR ===\n" + proc.stderr
    )
    if proc.returncode != 0:
        print(f"[warn] Command exited rc={proc.returncode}: {' '.join(cmd)}", file=sys.stderr, flush=True)
        print(proc.stderr[-800:], file=sys.stderr, flush=True)
    else:
        print(f"[done] rc=0 wall={metrics.get('wall_sec')}s rss={metrics.get('max_rss_mb')}MB", flush=True)
    return record


# ----------------------------------------------------------------------
# STEP 1: Prepare Deduplicated PacBio Union GTFs, CAGE BEDs & BED12
# ----------------------------------------------------------------------
def build_dedup_pacbio_union(src_paths: list[Path], out_gtf: Path, chrs: set[str] | None) -> int:
    """Deduplicate PacBio replicate GTFs by exact (chrom, strand, exon_chain) matching PBUNION format."""
    attr_re = re.compile(r'([A-Za-z0-9_]+)\s+"([^"]*)"')
    seen_chains: set[tuple[str, str, tuple[tuple[int, int], ...]]] = set()
    records: list[tuple[str, str, tuple[tuple[int, int], ...], dict[str, str]]] = []

    for p in src_paths:
        tx_exons: dict[tuple[str, str, str], list[tuple[int, int]]] = defaultdict(list)
        tx_attrs: dict[tuple[str, str, str], dict[str, str]] = {}
        opener = gzip.open if str(p).endswith(".gz") else open
        with opener(p, "rt") as fin:
            for line in fin:
                if not line or line.startswith("#"):
                    continue
                cols = line.rstrip("\n").split("\t")
                if len(cols) < 9:
                    continue
                chrom, _, feat, st_s, en_s, _, strand, _, attr_s = cols
                if chrs is not None and chrom not in chrs:
                    continue
                if feat not in ("exon", "transcript"):
                    continue
                attrs = dict(attr_re.findall(attr_s))
                tid = attrs.get("transcript_id")
                if not tid:
                    continue
                key = (chrom, strand, tid)
                if feat == "exon":
                    st, en = int(st_s), int(en_s)
                    if st > en:
                        st, en = en, st
                    tx_exons[key].append((st, en))
                if key not in tx_attrs or feat == "transcript":
                    tx_attrs[key] = attrs

        for (chrom, strand, tid), exs in tx_exons.items():
            chain = tuple(sorted(set(exs)))
            dedup_key = (chrom, strand, chain)
            if dedup_key in seen_chains:
                continue
            seen_chains.add(dedup_key)
            records.append((chrom, strand, chain, tx_attrs.get((chrom, strand, tid), {})))

    records.sort(key=lambda r: (r[0], r[2][0][0], r[2][-1][1], r[1]))
    out_gtf.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_gtf.with_suffix(".tmp.gtf")
    with tmp.open("w") as fout:
        for idx, (chrom, strand, chain, attrs) in enumerate(records, start=1):
            gid = attrs.get("gene_id") or f"PBUNION.G{idx:07d}"
            tid = f"PBUNION.T{idx:07d}"
            extra_parts = [f'gene_id "{gid}";', f'transcript_id "{tid}";']
            for k in ("gene_type", "transcript_type", "gene_name"):
                if attrs.get(k):
                    extra_parts.append(f'{k} "{attrs[k]}";')
            base_attr = " ".join(extra_parts)
            t0, t1 = chain[0][0], chain[-1][1]
            fout.write(f"{chrom}\tpacbio_union\ttranscript\t{t0}\t{t1}\t.\t{strand}\t.\t{base_attr}\n")
            for ex_i, (es, ee) in enumerate(chain, start=1):
                fout.write(f'{chrom}\tpacbio_union\texon\t{es}\t{ee}\t.\t{strand}\t.\t{base_attr} exon_number "{ex_i}";\n')
    tmp.replace(out_gtf)
    print(f"[truth] deduplicated {out_gtf.name}: {len(records)} unique transcripts", flush=True)
    return len(records)


def build_bed12_from_gtf(gtf_path: Path, out_bed12: Path, chrs: set[str] | None = None) -> int:
    """Build protein-coding multi-exon BED12 (excluding pseudogenes & chr1<1Mb MT-pseudogene cluster) for RSeQC."""
    exons: dict[str, list[tuple[int, int]]] = defaultdict(list)
    meta: dict[str, tuple[str, str]] = {}
    tid_re = re.compile(r'transcript_id "([^"]+)"')
    gt_re = re.compile(r'gene_(?:type|biotype) "([^"]+)"')
    with gtf_path.open() as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            c = line.rstrip("\n").split("\t")
            if len(c) < 9 or c[2] != "exon":
                continue
            if chrs is not None and c[0] not in chrs:
                continue
            if c[0] == "chr1" and int(c[3]) < 1_000_000:
                continue
            gm = gt_re.search(c[8])
            if gm and gm.group(1) != "protein_coding":
                continue
            m = tid_re.search(c[8])
            if not m:
                continue
            tid = m.group(1)
            exons[tid].append((int(c[3]) - 1, int(c[4])))
            meta[tid] = (c[0], c[6])
    out_bed12.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_bed12.with_suffix(".tmp.bed12")
    n = 0
    with tmp.open("w") as fout:
        for tid, exs in exons.items():
            chrom, strand = meta[tid]
            if strand not in ("+", "-"):
                continue
            exs = sorted(set(exs))
            if len(exs) < 2:
                continue
            t0, t1 = exs[0][0], exs[-1][1]
            sizes = ",".join(str(max(1, e - s)) for s, e in exs)
            starts = ",".join(str(s - t0) for s, e in exs)
            fout.write(f"{chrom}\t{t0}\t{t1}\t{tid}\t0\t{strand}\t{t0}\t{t1}\t0\t{len(exs)}\t{sizes}\t{starts}\n")
            n += 1
    tmp.replace(out_bed12)
    print(f"[truth] wrote {out_bed12.name}: {n} protein-coding multi-exon transcripts", flush=True)
    return n


def merge_cage_beds(src_paths: list[Path], out_bed: Path, chrs: set[str]) -> int:
    out_bed.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    tmp = out_bed.with_suffix(".tmp.bed")
    with tmp.open("w") as fout:
        for p in src_paths:
            if not p.exists():
                continue
            opener = gzip.open if str(p).endswith(".gz") else open
            with opener(p, "rt") as fin:
                for line in fin:
                    if not line or line.startswith("#"):
                        continue
                    if line.split("\t", 1)[0] in chrs:
                        fout.write(line)
                        n += 1
    tmp.replace(out_bed)
    print(f"[truth] wrote {out_bed.name}: {n} peaks", flush=True)
    return n


def cmd_prepare_truths() -> None:
    TRUTH_DIR.mkdir(parents=True, exist_ok=True)
    chrs = set(TEST_CHRS)
    build_dedup_pacbio_union([
        BENCH_DIR / "data/encode/gm12878/GM12878/pacbio/ENCSR368UNC/ENCFF045QMA.gtf.gz",
        BENCH_DIR / "data/encode/gm12878/GM12878/pacbio/ENCSR368UNC/ENCFF245IDR.gtf.gz",
        BENCH_DIR / "data/encode/gm12878/GM12878/pacbio/ENCSR368UNC/ENCFF957IFS.gtf.gz",
    ], TRUTH_DIR / "gm12878_pacbio_union.chr1_chr10_chrX.gtf", chrs)

    build_dedup_pacbio_union([
        BENCH_DIR / "data/encode/hepg2/HepG2/pacbio/ENCSR724HQB/ENCFF231EVD.gtf.gz",
        BENCH_DIR / "data/encode/hepg2/HepG2/pacbio/ENCSR724HQB/ENCFF382WAU.gtf.gz",
    ], TRUTH_DIR / "hepg2_pacbio_union.chr1_chr10_chrX.gtf", chrs)

    build_dedup_pacbio_union([
        BENCH_DIR / "data/encode/hetero_panel/H1-hESC/pacbio/ENCSR049AYR/ENCFF395UIU.gtf.gz",
        BENCH_DIR / "data/encode/hetero_panel/H1-hESC/pacbio/ENCSR049AYR/ENCFF708ZLN.gtf.gz",
        BENCH_DIR / "data/encode/hetero_panel/H1-hESC/pacbio/ENCSR049AYR/ENCFF716SGF.gtf.gz",
    ], TRUTH_DIR / "h1_hesc_pacbio_union.chr1_chr10_chrX.gtf", chrs)

    merge_cage_beds([
        BENCH_DIR / "data/encode/gm12878/GM12878/cage/ENCSR000CKA/ENCFF016XXM.bed.gz",
        BENCH_DIR / "data/encode/gm12878/GM12878/cage/ENCSR000CKA/ENCFF383NVJ.bed.gz",
        BENCH_DIR / "data/encode/gm12878/GM12878/cage/ENCSR000CKA/ENCFF853HOH.bed.gz",
    ], TRUTH_DIR / "gm12878_cage.chr1_chr10_chrX.bed", chrs)

    merge_cage_beds([
        BENCH_DIR / "data/encode/hepg2/HepG2/cage/ENCSR000CJL/ENCFF241CGD.bed.gz",
        BENCH_DIR / "data/encode/hepg2/HepG2/cage/ENCSR000CJL/ENCFF373BNI.bed.gz",
        BENCH_DIR / "data/encode/hepg2/HepG2/cage/ENCSR000CJL/ENCFF705ZBV.bed.gz",
    ], TRUTH_DIR / "hepg2_cage.chr1_chr10_chrX.bed", chrs)

    h1_cage_src = RAW_ENCODE_DIR / "ENCSR000CJB_ENCFF038OTF.bed.gz"
    if h1_cage_src.exists():
        merge_cage_beds([h1_cage_src], TRUTH_DIR / "h1_hesc_cage.chr1_chr10_chrX.bed", chrs)

    build_bed12_from_gtf(GRCH38_GTF, TRUTH_DIR / "gencode_v46.chr1_chr10_chrX.bed12", chrs)

    if CELEGANS_GTF.exists():
        build_bed12_from_gtf(CELEGANS_GTF, TRUTH_DIR / "celegans_wbcel235.bed12", None)


# ----------------------------------------------------------------------
# STEP 2: Slice New ENCODE BAMs & Audit Every BAM (pysam + RSeQC)
# ----------------------------------------------------------------------
def load_exon_intron_intervals(gtf_path: Path, chrs: set[str] | None) -> tuple[dict[str, list[tuple[int, int]]], dict[str, list[tuple[int, int]]]]:
    """Build merged exon and gene-body intervals per chromosome for fast intronic fraction estimation."""
    raw_exons: dict[str, list[tuple[int, int]]] = defaultdict(list)
    raw_genes: dict[str, list[tuple[int, int]]] = defaultdict(list)
    with gtf_path.open() as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            c = line.rstrip("\n").split("\t")
            if len(c) < 5:
                continue
            chrom = c[0]
            if chrs is not None and chrom not in chrs:
                continue
            feat = c[2]
            if feat == "exon":
                raw_exons[chrom].append((int(c[3]) - 1, int(c[4])))
            elif feat == "gene":
                raw_genes[chrom].append((int(c[3]) - 1, int(c[4])))

    def _merge(ivs: list[tuple[int, int]]) -> list[tuple[int, int]]:
        if not ivs:
            return []
        ivs.sort()
        out = [ivs[0]]
        for s, e in ivs[1:]:
            if s <= out[-1][1]:
                out[-1] = (out[-1][0], max(out[-1][1], e))
            else:
                out.append((s, e))
        return out

    return ({k: _merge(v) for k, v in raw_exons.items()}, {k: _merge(v) for k, v in raw_genes.items()})


def _overlaps_any(ivs: list[tuple[int, int]], start: int, end: int) -> bool:
    import bisect
    if not ivs:
        return False
    idx = bisect.bisect_right(ivs, (end, 10**12)) - 1
    if idx >= 0 and ivs[idx][1] > start:
        return True
    return False


def run_rseqc_infer_experiment(bam: Path, bed12: Path, sample_size: int = 200000) -> dict[str, Any]:
    if not bed12.exists():
        return {}
    cmd = apptainer_exec(
        RSEQC_SIF,
        ["infer_experiment.py", "-r", str(bed12), "-i", str(bam), "-s", str(sample_size)],
        binds=[bam.parent, bed12.parent],
    )
    proc = subprocess.run(cmd, capture_output=True, text=True)
    txt = proc.stdout + "\n" + proc.stderr
    repo_prefix = str(REPO.resolve()) + "/"
    out: dict[str, Any] = {
        "raw_lines": [l.strip().replace(repo_prefix, "") for l in txt.splitlines() if l.strip()][:8]
    }
    for line in txt.splitlines():
        ls = line.strip()
        if "PairEnd Data" in ls:
            out["rseqc_layout"] = "PE"
        elif "SingleEnd Data" in ls:
            out["rseqc_layout"] = "SE"
        m = re.search(r"Fraction of reads failed to determine:\s*([0-9.]+)", ls)
        if m:
            out["failed_frac"] = float(m.group(1))
        m = re.search(r'Fraction of reads explained by "(1\+\+,1--,2\+-,2-\+|\+\+,--)":\s*([0-9.]+)', ls)
        if m:
            out["fr_frac"] = float(m.group(2))
        m = re.search(r'Fraction of reads explained by "(1\+-,1-\+,2\+\+,2--|\+-,-\+)":\s*([0-9.]+)', ls)
        if m:
            out["rf_frac"] = float(m.group(2))
    return out


def audit_single_bam(
    bam: Path,
    fasta: Path,
    bed12: Path,
    exon_ivs: dict[str, list[tuple[int, int]]],
    gene_ivs: dict[str, list[tuple[int, int]]],
    max_sample: int = 100_000,
) -> dict[str, Any]:
    # Exact primary mapped read count via samtools view -c -F 2308
    cnt_res = run_samtools(["view", "-@", "4", "-c", "-F", "2308", str(bam)], binds=[bam.parent])
    mapped_primary = int(cnt_res.stdout.strip())

    fa_fh = pysam.FastaFile(str(fasta)) if fasta.exists() else None
    paired = single = spliced = rf = fr = 0
    in_exon = in_intron_only = in_intergenic = 0
    lengths: list[int] = []
    n_sampled = 0
    try:
        with pysam.AlignmentFile(str(bam), "rb") as sam:
            # Uniformly stride across BAM to avoid single-gene chr1 bias
            stride = max(1, mapped_primary // max_sample)
            seen_primary = 0
            for aln in sam.fetch(until_eof=True):
                if aln.is_unmapped or aln.is_secondary or aln.is_supplementary:
                    continue
                seen_primary += 1
                if (seen_primary - 1) % stride != 0:
                    continue
                n_sampled += 1
                if aln.is_paired:
                    paired += 1
                else:
                    single += 1
                if aln.query_length:
                    lengths.append(aln.query_length)

                chrom = aln.reference_name
                st, en = aln.reference_start, aln.reference_end
                if chrom and st is not None and en is not None:
                    if _overlaps_any(exon_ivs.get(chrom, []), st, en):
                        in_exon += 1
                    elif _overlaps_any(gene_ivs.get(chrom, []), st, en):
                        in_intron_only += 1
                    else:
                        in_intergenic += 1

                has_n = bool(aln.cigartuples and any(op == 3 for op, _ in aln.cigartuples))
                if has_n:
                    spliced += 1

                tx_strand: str | None = None
                if aln.has_tag("XS"):
                    xs = aln.get_tag("XS")
                    if xs in ("+", "-"):
                        tx_strand = xs
                elif aln.has_tag("ts"):
                    ts = aln.get_tag("ts")
                    if ts in ("+", "-"):
                        tx_strand = ts
                elif has_n and fa_fh is not None and chrom:
                    pos = st
                    for op, ln in aln.cigartuples:
                        if op in (0, 2, 7, 8):
                            pos += ln
                        elif op == 3:
                            if ln >= 4:
                                try:
                                    d = fa_fh.fetch(chrom, pos, pos + 2).upper()
                                    a = fa_fh.fetch(chrom, pos + ln - 2, pos + ln).upper()
                                    if (d, a) in (("GT", "AG"), ("GC", "AG"), ("AT", "AC")):
                                        tx_strand = "+"
                                    elif (d, a) in (("CT", "AC"), ("CT", "GC"), ("GT", "AT")):
                                        tx_strand = "-"
                                except Exception:
                                    pass
                            pos += ln
                            if tx_strand:
                                break
                if tx_strand:
                    is_r2 = aln.is_paired and aln.is_read2
                    read_fwd = not aln.is_reverse
                    sense = (read_fwd and tx_strand == "+") or ((not read_fwd) and tx_strand == "-")
                    if (not is_r2 and not sense) or (is_r2 and sense):
                        rf += 1
                    else:
                        fr += 1
                if n_sampled >= max_sample:
                    break
    finally:
        if fa_fh is not None:
            fa_fh.close()

    rseqc = run_rseqc_infer_experiment(bam, bed12)
    tot_s = rf + fr
    rf_pct = round(100.0 * rf / tot_s, 2) if tot_s else None
    fr_pct = round(100.0 * fr / tot_s, 2) if tot_s else None

    # Determine authoritative strand mode from uniform genome-wide strided pysam splice-motif votes
    # (RSeQC reads only the first 200k coordinate-sorted reads, which can be biased by chr1 head loci)
    r_rf = rseqc.get("rf_frac")
    r_fr = rseqc.get("fr_frac")
    if rf_pct is not None and tot_s >= 50:
        strand_mode = "rf" if rf_pct >= 80.0 else ("fr" if rf_pct <= 20.0 else "unstranded")
    elif r_rf is not None and r_fr is not None:
        strand_mode = "rf" if r_rf >= 0.80 else ("fr" if r_fr >= 0.80 else "unstranded")
    else:
        strand_mode = "unstranded"

    layout = "PE" if paired > single else "SE"
    lengths.sort()
    med_len = lengths[len(lengths) // 2] if lengths else 0
    genic_total = in_exon + in_intron_only
    return {
        "bam": _rel_path(bam),
        "size_mb": round(bam.stat().st_size / 1e6, 2),
        "mapped_primary_reads": mapped_primary,
        "sampled_reads": n_sampled,
        "layout": layout,
        "paired_frac": round(paired / max(1, paired + single), 4),
        "read_length_median": med_len,
        "read_length_min": lengths[0] if lengths else 0,
        "read_length_max": lengths[-1] if lengths else 0,
        "spliced_frac": round(spliced / max(1, n_sampled), 4),
        "exonic_frac": round(in_exon / max(1, n_sampled), 4),
        "intronic_only_frac": round(in_intron_only / max(1, n_sampled), 4),
        "intronic_of_genic_frac": round(in_intron_only / max(1, genic_total), 4),
        "intergenic_frac": round(in_intergenic / max(1, n_sampled), 4),
        "pysam_n_strand_votes": tot_s,
        "pysam_rf_pct": rf_pct,
        "pysam_fr_pct": fr_pct,
        "rseqc": rseqc,
        "strand_mode": strand_mode,
    }


def cmd_slice_and_audit(include_celegans: bool = True) -> None:
    BAMS_TEST_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Slice newly downloaded ENCODE BAMs to chr1,chr10,chrX
    for tag, meta in NEW_ENCODE_SLICES.items():
        src = Path(meta["src"])
        dst = BAMS_TEST_DIR / f"{tag}.chr1_chr10_chrX.bam"
        if not src.exists():
            print(f"[warn] missing raw BAM {src}, skipping slice", flush=True)
            continue
        if dst.exists() and Path(str(dst) + ".bai").exists():
            print(f"[ok] slice exists: {dst.name}", flush=True)
            continue
        if not Path(str(src) + ".bai").exists():
            print(f"[index] {src.name}", flush=True)
            run_samtools(["index", "-@", "4", str(src)], binds=[src.parent])
        print(f"[slice] {src.name} -> {dst.name}", flush=True)
        tmp = dst.with_suffix(".tmp.bam")
        run_samtools(["view", "-@", "4", "-b", "-o", str(tmp), str(src), *TEST_CHRS], binds=[src.parent, dst.parent])
        tmp.replace(dst)
        run_samtools(["index", "-@", "4", str(dst)], binds=[dst.parent])
        print(f"[sliced] {dst.name} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)

    # 2. Audit all BAMs across specs
    print("[audit] loading GRCh38 exon/gene intervals...", flush=True)
    grch38_ex, grch38_gn = load_exon_intron_intervals(GRCH38_GTF, set(TEST_CHRS))
    grch38_bed12 = TRUTH_DIR / "gencode_v46.chr1_chr10_chrX.bed12"

    ce_ex = ce_gn = None
    ce_bed12 = TRUTH_DIR / "celegans_wbcel235.bed12"
    if include_celegans and CELEGANS_GTF.exists():
        print("[audit] loading C. elegans exon/gene intervals...", flush=True)
        ce_ex, ce_gn = load_exon_intron_intervals(CELEGANS_GTF, None)

    specs = get_dataset_specs()
    bam_cache: dict[str, dict[str, Any]] = {}
    provenance: dict[str, Any] = {}

    for ds_name, spec in specs.items():
        if ds_name == "celegans_n2_full" and not include_celegans:
            continue
        is_ce = (ds_name == "celegans_n2_full")
        ex_ivs = ce_ex if is_ce else grch38_ex
        gn_ivs = ce_gn if is_ce else grch38_gn
        bed12 = ce_bed12 if is_ce else grch38_bed12
        fasta = spec["fasta"]

        rna_audits = []
        for bam in spec["rna"]:
            if not bam.exists():
                continue
            k = str(bam)
            if k not in bam_cache:
                print(f"[audit] {bam.name} ...", flush=True)
                bam_cache[k] = audit_single_bam(bam, fasta, bed12, ex_ivs or {}, gn_ivs or {})
            rna_audits.append(bam_cache[k])

        nascent_audits = []
        for bam in spec["nascent"]:
            if not bam.exists():
                continue
            k = str(bam)
            if k not in bam_cache:
                print(f"[audit] nascent {bam.name} ...", flush=True)
                bam_cache[k] = audit_single_bam(bam, fasta, bed12, ex_ivs or {}, gn_ivs or {})
            nascent_audits.append(bam_cache[k])

        long_audits = []
        for bam in spec["long"]:
            if not bam.exists():
                continue
            k = str(bam)
            if k not in bam_cache:
                print(f"[audit] long {bam.name} ...", flush=True)
                bam_cache[k] = audit_single_bam(bam, fasta, bed12, ex_ivs or {}, gn_ivs or {}, max_sample=50000)
            long_audits.append(bam_cache[k])

        provenance[ds_name] = {
            "part": spec["part"],
            "label": spec["label"],
            "group": spec["group"],
            "organism": spec["organism"],
            "biosample": spec["biosample"],
            "accessions": spec["accessions"],
            "chrs": spec["chrs"] or "full_genome",
            "rna_bams": rna_audits,
            "nascent_bams": nascent_audits,
            "long_bams": long_audits,
        }

    out_json = REPORTS_DIR / "library_provenance.json"
    out_json.write_text(json.dumps(provenance, indent=2))
    print(f"\n[audit] wrote {out_json}", flush=True)
    print(f"\n{'Dataset':<36} {'Lay':<3} {'Len':>4} {'Mode':<10} {'RSeQC_RF':>8} {'RSeQC_FR':>8} {'Intron%':>8} {'Reads(M)':>9}")
    for ds_name, rec in provenance.items():
        for b_rec in rec["rna_bams"]:
            r = b_rec.get("rseqc", {})
            rf_s = f"{r['rf_frac']*100:.1f}%" if "rf_frac" in r else "N/A"
            fr_s = f"{r['fr_frac']*100:.1f}%" if "fr_frac" in r else "N/A"
            print(
                f"{ds_name:<36} {b_rec['layout']:<3} {b_rec['read_length_median']:>4} "
                f"{b_rec['strand_mode']:<10} {rf_s:>8} {fr_s:>8} "
                f"{b_rec['intronic_of_genic_frac']*100:>7.1f}% {b_rec['mapped_primary_reads']/1e6:>9.2f}"
            )


# ----------------------------------------------------------------------
# STEP 3: Build C. elegans STAR Index & Align Wild-Type N2 RNA + GRO-seq
# ----------------------------------------------------------------------
def cmd_align_celegans(threads: int = 16) -> None:
    ref_fa = CELEGANS_FA
    ref_gtf = CELEGANS_GTF
    idx_dir = CELEGANS_DIR / "star_index"
    bam_dir = CELEGANS_DIR / "bams"
    bam_dir.mkdir(parents=True, exist_ok=True)

    # Index FASTA (.fai)
    fai = Path(str(ref_fa) + ".fai")
    if not fai.exists():
        run_samtools(["faidx", str(ref_fa)], binds=[ref_fa.parent])

    # Compute genomeSAindexNbases for ~100 Mb genome -> 12
    genome_len = sum(int(l.split("\t")[1]) for l in fai.read_text().splitlines() if l.strip())
    sa_nbases = min(14, max(4, int(math.floor(math.log2(genome_len) / 2.0) - 1)))

    if not (idx_dir / "SAindex").exists():
        idx_dir.mkdir(parents=True, exist_ok=True)
        cmd = apptainer_exec(
            STAR_SIF,
            [
                "STAR",
                "--runThreadN", str(threads),
                "--runMode", "genomeGenerate",
                "--genomeDir", str(idx_dir),
                "--genomeFastaFiles", str(ref_fa),
                "--sjdbGTFfile", str(ref_gtf),
                "--genomeSAindexNbases", str(sa_nbases),
            ],
            binds=[ref_fa.parent, ref_gtf.parent, idx_dir],
        )
        run_locked_timed(cmd, idx_dir / "star_index.run_meta.json")

    # Align RNA-seq replicates (PE)
    for gsm in ("GSM4633950", "GSM4633951"):
        out_bam = bam_dir / f"{gsm}_rna.bam"
        if out_bam.exists() and Path(str(out_bam) + ".bai").exists():
            print(f"[ok] {out_bam.name} already aligned", flush=True)
            continue
        fq_dir = CELEGANS_DIR / "fastq_rna" / gsm
        r1 = sorted(fq_dir.glob("*_1.fastq.gz"))
        r2 = sorted(fq_dir.glob("*_2.fastq.gz"))
        if not r1 or not r2:
            raise FileNotFoundError(f"Missing paired FASTQs in {fq_dir}")
        work_dir = CELEGANS_DIR / "star_work" / gsm
        work_dir.mkdir(parents=True, exist_ok=True)
        prefix = work_dir / f"{gsm}."
        cmd = apptainer_exec(
            STAR_SIF,
            [
                "STAR",
                "--runThreadN", str(threads),
                "--genomeDir", str(idx_dir),
                "--readFilesIn", ",".join(str(p) for p in r1), ",".join(str(p) for p in r2),
                "--readFilesCommand", "zcat",
                "--outSAMtype", "BAM", "SortedByCoordinate",
                "--outSAMstrandField", "intronMotif",
                "--outSAMattributes", "NH", "HI", "AS", "NM", "XS",
                "--twopassMode", "Basic",
                "--outFileNamePrefix", str(prefix),
            ],
            binds=[idx_dir, fq_dir, work_dir],
        )
        res = run_locked_timed(cmd, work_dir / "star_align.run_meta.json")
        if res["exit_code"] != 0:
            raise RuntimeError(f"STAR failed for {gsm}")
        sorted_bam = work_dir / f"{gsm}.Aligned.sortedByCoord.out.bam"
        sorted_bam.replace(out_bam)
        run_samtools(["index", "-@", "4", str(out_bam)], binds=[bam_dir])
        print(f"[aligned] {out_bam.name} ({out_bam.stat().st_size / 1e6:.1f} MB)", flush=True)

    # Align GRO-seq replicates (SE, unspliced STAR --alignIntronMax 1)
    for gsm in ("GSM4694757", "GSM4694758"):
        out_bam = bam_dir / f"{gsm}_groseq.bam"
        if out_bam.exists() and Path(str(out_bam) + ".bai").exists():
            print(f"[ok] {out_bam.name} already aligned", flush=True)
            continue
        fq_dir = CELEGANS_DIR / "fastq_groseq" / gsm
        fqs = sorted(fq_dir.glob("*.fastq.gz"))
        if not fqs:
            raise FileNotFoundError(f"Missing GRO-seq FASTQs in {fq_dir}")
        work_dir = CELEGANS_DIR / "star_work" / gsm
        work_dir.mkdir(parents=True, exist_ok=True)
        prefix = work_dir / f"{gsm}."
        cmd = apptainer_exec(
            STAR_SIF,
            [
                "STAR",
                "--runThreadN", str(threads),
                "--genomeDir", str(idx_dir),
                "--readFilesIn", ",".join(str(p) for p in fqs),
                "--readFilesCommand", "zcat",
                "--alignIntronMax", "1",
                "--alignEndsType", "Local",
                "--outFilterMultimapNmax", "10",
                "--outSAMtype", "BAM", "SortedByCoordinate",
                "--outSAMattributes", "NH", "HI", "AS", "NM",
                "--outFileNamePrefix", str(prefix),
            ],
            binds=[idx_dir, fq_dir, work_dir],
        )
        res = run_locked_timed(cmd, work_dir / "star_align.run_meta.json")
        if res["exit_code"] != 0:
            raise RuntimeError(f"STAR GRO-seq failed for {gsm}")
        sorted_bam = work_dir / f"{gsm}.Aligned.sortedByCoord.out.bam"
        sorted_bam.replace(out_bam)
        run_samtools(["index", "-@", "4", str(out_bam)], binds=[bam_dir])
        print(f"[aligned] {out_bam.name} ({out_bam.stat().st_size / 1e6:.1f} MB)", flush=True)


# ----------------------------------------------------------------------
# STEP 4: Run Assemblers (Confluence zero-flag + SOTA baselines under flock)
# ----------------------------------------------------------------------
def load_strand_modes(provenance: dict[str, Any], ds_name: str, n_bams: int) -> list[str]:
    rec = provenance.get(ds_name, {})
    bams = rec.get("rna_bams", [])
    if len(bams) == n_bams:
        return [b.get("strand_mode", "unstranded") for b in bams]
    return ["unstranded"] * n_bams


def run_confluence_mode(
    ds_out: Path,
    mode_name: str,
    rna_bams: list[Path],
    nascent_bams: list[Path],
    long_bams: list[Path],
    fasta: Path,
    threads: int,
    force: bool = False,
) -> None:
    out_dir = ds_out / mode_name
    out_prefix = out_dir / "confluence"
    gtf_path = out_dir / "confluence.gtf"
    meta_path = out_dir / "confluence.run_meta.json"
    if not force and gtf_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("exit_code") == 0:
            print(f"[skip] {ds_out.name}/{mode_name} already done", flush=True)
            return

    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [str(CONFLUENCE_BIN)]
    if rna_bams:
        cmd.append("--rna")
        cmd.extend(str(p) for p in rna_bams)
    if nascent_bams:
        cmd.append("--nascent")
        cmd.extend(str(p) for p in nascent_bams)
    if long_bams:
        cmd.append("--long")
        cmd.extend(str(p) for p in long_bams)
    cmd.extend(["-o", str(out_prefix), "-t", str(threads), "-f", str(fasta)])
    if rna_bams or long_bams:
        cmd.extend(["--write-candidates", f"{out_prefix}.candidates.gtf"])
    run_locked_timed(cmd, meta_path)

    # Also dump Pass-1 calibration JSON for provenance on RNA runs (fast Pass-1 only, unlocked or brief locked)
    calib_path = out_dir / "pass1_calib.json"
    if mode_name == "confluence_rna" and rna_bams and not calib_path.exists():
        c_cmd = [str(CONFLUENCE_BIN), "--rna", *[str(p) for p in rna_bams], "-f", str(fasta), "-t", str(threads), "--dump-calib", str(calib_path)]
        subprocess.run(["flock", str(LOCK_FILE), *c_cmd], capture_output=True, text=True)


def run_stringtie_mode(
    ds_out: Path,
    mode_name: str,
    rna_bams: list[Path],
    strand_modes: list[str],
    threads: int,
    is_total: bool = False,
    force: bool = False,
) -> None:
    out_dir = ds_out / mode_name
    out_gtf = out_dir / "assembly.gtf"
    meta_path = out_dir / "run_meta.json"
    if not force and out_gtf.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("exit_code") == 0:
            print(f"[skip] {ds_out.name}/{mode_name} already done", flush=True)
            return
    out_dir.mkdir(parents=True, exist_ok=True)

    def _sf(sm: str) -> list[str]:
        return ["--rf"] if sm == "rf" else (["--fr"] if sm == "fr" else [])

    extra = ["-N"] if is_total else []
    if len(rna_bams) == 1:
        cmd = ["stringtie", str(rna_bams[0]), "-o", str(out_gtf), "-p", str(threads), *_sf(strand_modes[0]), *extra]
        run_locked_timed(cmd, meta_path, extra_meta={"tool": mode_name, "strand_hint": strand_modes[0]})
        return

    per_gtfs: list[Path] = []
    total_wall = 0.0
    max_rss = 0
    for idx, (bam, sm) in enumerate(zip(rna_bams, strand_modes)):
        s_gtf = out_dir / f"sample_{idx}.gtf"
        per_gtfs.append(s_gtf)
        cmd = ["stringtie", str(bam), "-o", str(s_gtf), "-p", str(threads), *_sf(sm), *extra]
        res = run_locked_timed(cmd, out_dir / f"sample_{idx}.run_meta.json")
        total_wall += float(res.get("wall_sec") or 0.0)
        max_rss = max(max_rss, int(res.get("max_rss_kb") or 0))
    merge_cmd = ["stringtie", "--merge", "-o", str(out_gtf), "-p", str(threads), *[str(p) for p in per_gtfs]]
    mres = run_locked_timed(merge_cmd, out_dir / "merge.run_meta.json")
    total_wall += float(mres.get("wall_sec") or 0.0)
    max_rss = max(max_rss, int(mres.get("max_rss_kb") or 0))
    meta_path.write_text(json.dumps({
        "tool": mode_name,
        "wall_sec": round(total_wall, 3),
        "max_rss_kb": max_rss,
        "max_rss_mb": round(max_rss / 1024.0, 2),
        "exit_code": mres.get("exit_code", 0),
        "strand_hints": strand_modes,
    }, indent=2))


def run_stringtie_hybrid(
    ds_out: Path,
    rna_bams: list[Path],
    long_bam: Path,
    strand_modes: list[str],
    threads: int,
    force: bool = False,
) -> None:
    # 1. StringTie --mix (per short BAM with its strand flag + long BAM, then stringtie --merge if >1 short BAM)
    mix_dir = ds_out / "stringtie_mix"
    mix_gtf = mix_dir / "assembly.gtf"
    mix_meta = mix_dir / "run_meta.json"
    if force or not (mix_gtf.exists() and mix_meta.exists()):
        mix_dir.mkdir(parents=True, exist_ok=True)
        def _sf(sm: str) -> list[str]:
            return ["--rf"] if sm == "rf" else (["--fr"] if sm == "fr" else [])
        if len(rna_bams) == 1:
            cmd = ["stringtie", "--mix", str(rna_bams[0]), str(long_bam), "-o", str(mix_gtf), "-p", str(threads), *_sf(strand_modes[0])]
            run_locked_timed(cmd, mix_meta, extra_meta={"tool": "stringtie_mix"})
        else:
            per_gtfs: list[Path] = []
            total_wall = 0.0
            max_rss = 0
            for idx, (bam, sm) in enumerate(zip(rna_bams, strand_modes)):
                s_gtf = mix_dir / f"sample_{idx}.gtf"
                per_gtfs.append(s_gtf)
                cmd = ["stringtie", "--mix", str(bam), str(long_bam), "-o", str(s_gtf), "-p", str(threads), *_sf(sm)]
                res = run_locked_timed(cmd, mix_dir / f"sample_{idx}.run_meta.json")
                total_wall += float(res.get("wall_sec") or 0.0)
                max_rss = max(max_rss, int(res.get("max_rss_kb") or 0))
            merge_cmd = ["stringtie", "--merge", "-o", str(mix_gtf), "-p", str(threads), *[str(p) for p in per_gtfs]]
            mres = run_locked_timed(merge_cmd, mix_dir / "merge.run_meta.json")
            total_wall += float(mres.get("wall_sec") or 0.0)
            max_rss = max(max_rss, int(mres.get("max_rss_kb") or 0))
            mix_meta.write_text(json.dumps({
                "tool": "stringtie_mix",
                "wall_sec": round(total_wall, 3),
                "max_rss_kb": max_rss,
                "max_rss_mb": round(max_rss / 1024.0, 2),
                "exit_code": mres.get("exit_code", 0),
            }, indent=2))

    # 2. StringTie -L (long-read only)
    long_dir = ds_out / "stringtie_long"
    long_gtf = long_dir / "assembly.gtf"
    long_meta = long_dir / "run_meta.json"
    if force or not (long_gtf.exists() and long_meta.exists()):
        long_dir.mkdir(parents=True, exist_ok=True)
        cmd = ["stringtie", "-L", str(long_bam), "-o", str(long_gtf), "-p", str(threads)]
        run_locked_timed(cmd, long_meta, extra_meta={"tool": "stringtie_long"})


def run_scallop2_mode(
    ds_out: Path,
    rna_bams: list[Path],
    strand_modes: list[str],
    threads: int,
    force: bool = False,
) -> None:
    out_dir = ds_out / "scallop2"
    out_gtf = out_dir / "assembly.gtf"
    meta_path = out_dir / "run_meta.json"
    if not force and meta_path.exists():
        print(f"[skip] {ds_out.name}/scallop2 already attempted", flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    lib_map = {"rf": "first", "fr": "second", "unstranded": "unstranded"}

    if len(rna_bams) == 1:
        cmd = ["scallop2", "-i", str(rna_bams[0]), "-o", str(out_gtf), "--library_type", lib_map[strand_modes[0]]]
        res = run_locked_timed(cmd, meta_path, extra_meta={"tool": "scallop2", "strand_hint": strand_modes[0]})
        if not out_gtf.exists():
            out_gtf.write_text("# scallop2 produced no output\n")
        return

    per_gtfs: list[Path] = []
    total_wall = 0.0
    max_rss = 0
    skipped: list[str] = []
    for idx, (bam, sm) in enumerate(zip(rna_bams, strand_modes)):
        s_gtf = out_dir / f"sample_{idx}.gtf"
        cmd = ["scallop2", "-i", str(bam), "-o", str(s_gtf), "--library_type", lib_map[sm]]
        res = run_locked_timed(cmd, out_dir / f"sample_{idx}.run_meta.json")
        total_wall += float(res.get("wall_sec") or 0.0)
        max_rss = max(max_rss, int(res.get("max_rss_kb") or 0))
        if s_gtf.exists() and s_gtf.stat().st_size > 0:
            per_gtfs.append(s_gtf)
        else:
            skipped.append(bam.name)
    if not per_gtfs:
        out_gtf.write_text("# scallop2: no samples produced output\n")
        meta_path.write_text(json.dumps({
            "tool": "scallop2", "wall_sec": round(total_wall, 3),
            "max_rss_kb": max_rss, "max_rss_mb": round(max_rss / 1024.0, 2),
            "exit_code": 0, "skipped_samples": skipped,
        }, indent=2))
        return
    if len(per_gtfs) == 1:
        shutil.copyfile(per_gtfs[0], out_gtf)
        mres = {"exit_code": 0, "wall_sec": 0.0, "max_rss_kb": 0}
    else:
        merge_cmd = ["stringtie", "--merge", "-o", str(out_gtf), "-p", str(threads), *[str(p) for p in per_gtfs]]
        mres = run_locked_timed(merge_cmd, out_dir / "merge.run_meta.json")
        total_wall += float(mres.get("wall_sec") or 0.0)
        max_rss = max(max_rss, int(mres.get("max_rss_kb") or 0))
    meta_path.write_text(json.dumps({
        "tool": "scallop2", "wall_sec": round(total_wall, 3),
        "max_rss_kb": max_rss, "max_rss_mb": round(max_rss / 1024.0, 2),
        "exit_code": mres.get("exit_code", 0), "skipped_samples": skipped,
    }, indent=2))


def run_psiclass_mode(
    ds_out: Path,
    rna_bams: list[Path],
    strand_modes: list[str],
    threads: int,
    force: bool = False,
) -> None:
    out_dir = ds_out / "psiclass"
    out_gtf = out_dir / "assembly.gtf"
    meta_path = out_dir / "run_meta.json"
    if not force and meta_path.exists():
        print(f"[skip] {ds_out.name}/psiclass already attempted", flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    bam_list = out_dir / "bam_list.txt"
    bam_list.write_text("\n".join(str(b.resolve()) for b in rna_bams) + "\n")
    uniq = set(strand_modes)
    cohort_sm = strand_modes[0] if len(uniq) == 1 else "unstranded"
    prefix = out_dir / "psiclass"
    cmd = ["psiclass", "--lb", str(bam_list), "-o", str(prefix), "-p", str(threads)]
    if cohort_sm in ("rf", "fr"):
        cmd.extend(["--stranded", cohort_sm])
    res = run_locked_timed(cmd, meta_path, extra_meta={"tool": "psiclass", "strand_hint": cohort_sm})
    # Copy vote or sample_0 GTF to assembly.gtf
    for cand in (out_dir / "psiclass_vote.gtf", out_dir / "psiclass_sample_0.gtf"):
        if cand.exists() and cand.stat().st_size > 0:
            shutil.copyfile(cand, out_gtf)
            break
    if not out_gtf.exists():
        out_gtf.write_text("# psiclass produced no output\n")


def run_aletsch_mode(
    ds_out: Path,
    rna_bams: list[Path],
    threads: int,
    force: bool = False,
) -> None:
    out_dir = ds_out / "aletsch"
    out_gtf = out_dir / "assembly.gtf"
    meta_path = out_dir / "run_meta.json"
    if not force and meta_path.exists():
        print(f"[skip] {ds_out.name}/aletsch already attempted", flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    indiv_dir = out_dir / "indiv_gtf"
    indiv_dir.mkdir(parents=True, exist_ok=True)
    bam_list = out_dir / "bam_list.txt"
    lines = []
    for b in rna_bams:
        rb = b.resolve()
        bai = Path(str(rb) + ".bai")
        if not bai.exists():
            run_samtools(["index", "-@", "4", str(rb)], binds=[rb.parent])
        lines.append(f"{rb} {bai}")
    bam_list.write_text("\n".join(lines) + "\n")
    cmd = [
        "aletsch", "-i", str(bam_list), "-o", str(out_gtf), "-d", str(indiv_dir),
        "-t", str(threads), "--output_single_exon_transcripts",
    ]
    run_locked_timed(cmd, meta_path, extra_meta={"tool": "aletsch"})
    if not out_gtf.exists():
        out_gtf.write_text("# aletsch produced no output\n")


def cmd_run_assemblers(
    datasets: list[str],
    tool_groups: list[str],
    threads: int,
    force: bool = False,
) -> None:
    specs = get_dataset_specs()
    prov_path = REPORTS_DIR / "library_provenance.json"
    provenance = json.loads(prov_path.read_text()) if prov_path.exists() else {}

    # Expand dataset selectors
    selected_ds: list[str] = []
    for d in datasets:
        if d == "all":
            selected_ds.extend(specs.keys())
        elif d == "library_types":
            selected_ds.extend(k for k, v in specs.items() if v["part"] == "library_types")
        elif d == "new_datasets":
            selected_ds.extend(k for k, v in specs.items() if v["part"] == "new_datasets")
        elif d in specs:
            selected_ds.append(d)
        else:
            raise ValueError(f"Unknown dataset selector: {d}")
    # Preserve order, deduplicate
    seen_ds: set[str] = set()
    ordered_ds = []
    for d in selected_ds:
        if d not in seen_ds:
            seen_ds.add(d)
            ordered_ds.append(d)

    tools: set[str] = set()
    for tg in tool_groups:
        if tg == "all":
            tools.update({"confluence", "baselines", "hybrid"})
        elif tg == "baselines":
            tools.update({"stringtie_default", "stringtie_total", "scallop2", "psiclass", "aletsch", "stringtie_hybrid"})
        elif tg == "confluence":
            tools.update({"confluence_rna", "confluence_joint", "confluence_long"})
        else:
            tools.add(tg)

    for ds_name in ordered_ds:
        spec = specs[ds_name]
        rna_bams: list[Path] = spec["rna"]
        nascent_bams: list[Path] = spec["nascent"]
        long_bams: list[Path] = spec["long"]
        if not all(p.exists() for p in rna_bams):
            print(f"[skip-missing] {ds_name}: missing RNA BAM(s) {[str(p) for p in rna_bams if not p.exists()]}", flush=True)
            continue

        ds_out = RESULTS_DIR / ds_name
        ds_out.mkdir(parents=True, exist_ok=True)
        strand_modes = load_strand_modes(provenance, ds_name, len(rna_bams))
        print(f"\n=== Running {ds_name} ({spec['label']}) | strands={strand_modes} ===", flush=True)

        if "confluence_rna" in tools or "confluence" in tools:
            run_confluence_mode(ds_out, "confluence_rna", rna_bams, [], [], spec["fasta"], threads, force=force)
        if ("confluence_joint" in tools or "confluence" in tools) and nascent_bams and all(p.exists() for p in nascent_bams):
            run_confluence_mode(ds_out, "confluence_joint", rna_bams, nascent_bams, [], spec["fasta"], threads, force=force)
        if ("confluence_long" in tools or "confluence" in tools or "hybrid" in tools) and long_bams and all(p.exists() for p in long_bams):
            run_confluence_mode(ds_out, "confluence_long", rna_bams, [], long_bams, spec["fasta"], threads, force=force)

        if "stringtie_default" in tools:
            run_stringtie_mode(ds_out, "stringtie_default", rna_bams, strand_modes, threads, is_total=False, force=force)
        if "stringtie_total" in tools:
            run_stringtie_mode(ds_out, "stringtie_total", rna_bams, strand_modes, threads, is_total=True, force=force)
        if "scallop2" in tools:
            run_scallop2_mode(ds_out, rna_bams, strand_modes, threads, force=force)
        if "psiclass" in tools:
            run_psiclass_mode(ds_out, rna_bams, strand_modes, threads, force=force)
        if "aletsch" in tools:
            run_aletsch_mode(ds_out, rna_bams, threads, force=force)
        if ("stringtie_hybrid" in tools or "hybrid" in tools) and long_bams and all(p.exists() for p in long_bams):
            run_stringtie_hybrid(ds_out, rna_bams, long_bams[0], strand_modes, threads, force=force)


# ----------------------------------------------------------------------
# STEP 5: Evaluate All Datasets via bench/eval_suite.py & Aggregate Tables
# ----------------------------------------------------------------------
def cmd_evaluate(datasets: list[str]) -> None:
    specs = get_dataset_specs()
    prov_path = REPORTS_DIR / "library_provenance.json"
    provenance = json.loads(prov_path.read_text()) if prov_path.exists() else {}

    if "all" in datasets:
        target_ds = list(specs.keys())
    else:
        target_ds = [d for d in datasets if d in specs]

    for ds_name in target_ds:
        spec = specs[ds_name]
        ds_res = RESULTS_DIR / ds_name
        if not ds_res.exists():
            continue
        ds_rep = REPORTS_DIR / ds_name
        ds_rep.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable, str(EVAL_SUITE_PY),
            "--results-dir", str(ds_res),
            "--ref", str(spec["ref_gtf"]),
            "--report-dir", str(ds_rep),
        ]
        if spec.get("chrs"):
            cmd.extend(["--chrs", spec["chrs"]])
        if spec.get("pacbio_gtf") and Path(spec["pacbio_gtf"]).exists():
            cmd.extend(["--pacbio", str(spec["pacbio_gtf"])])
        if spec.get("tss_bed") and Path(spec["tss_bed"]).exists():
            cmd.extend(["--tss-bed", str(spec["tss_bed"])])
        if spec.get("polya_bed") and Path(spec["polya_bed"]).exists():
            cmd.extend(["--polya-bed", str(spec["polya_bed"])])
        # Explicitly supply stringtie_mix / stringtie_long as scored candidates for AUC-PR
        extra_cands = []
        for m in ("stringtie_mix", "stringtie_long"):
            g = ds_res / m / "assembly.gtf"
            if g.exists() and g.stat().st_size > 100:
                extra_cands.append(f"{m}={g}")
        if extra_cands:
            cmd.extend(["--candidates", *extra_cands])

        print(f"\n[eval] {ds_name} ...", flush=True)
        subprocess.run(cmd, check=True)

    # Aggregate into library_summary.csv and new_datasets_summary.csv
    lib_rows: list[dict[str, Any]] = []
    new_rows: list[dict[str, Any]] = []
    for ds_name, spec in specs.items():
        jp = REPORTS_DIR / ds_name / "summary_metrics.json"
        if not jp.exists():
            continue
        rows = json.loads(jp.read_text())
        prov_ds = provenance.get(ds_name, {})
        rna_aud = prov_ds.get("rna_bams", [])
        layout_str = "+".join(b.get("layout", "?") for b in rna_aud)
        strand_str = "+".join(b.get("strand_mode", "?") for b in rna_aud)
        rlen_str = "+".join(str(b.get("read_length_median", 0)) for b in rna_aud)
        tot_reads_m = round(sum(b.get("mapped_primary_reads", 0) for b in rna_aud) / 1e6, 2)
        intron_pct = round(100.0 * float(np.mean([b.get("intronic_of_genic_frac", 0.0) for b in rna_aud])), 1) if rna_aud else None

        # Check Confluence Pass-1 calibration JSON if present
        calib_path = RESULTS_DIR / ds_name / "confluence_rna" / "pass1_calib.json"
        calib_strand = None
        calib_pe = None
        calib_pre_mrna = None
        if calib_path.exists():
            try:
                cdata = json.loads(calib_path.read_text())
                if isinstance(cdata, dict):
                    samps = cdata.get("rna") or cdata.get("samples") or []
                    if samps and isinstance(samps, list):
                        calib_strand = "+".join(str(s.get("strand_mode", "?")).lower() for s in samps)
                        calib_pe = "+".join("PE" if s.get("is_paired_end") else "SE" for s in samps)
                        vals = [float(s["pre_mrna_ratio"]) for s in samps if s.get("pre_mrna_ratio") is not None]
                        if vals:
                            calib_pre_mrna = round(float(np.mean(vals)), 4)
            except Exception:
                pass

        for r in rows:
            rec = {
                "dataset": ds_name,
                "label": spec["label"],
                "group": spec["group"],
                "organism": spec["organism"],
                "biosample": spec["biosample"],
                "accessions": ";".join(spec["accessions"]),
                "layout": layout_str,
                "read_len": rlen_str,
                "strand_mode": strand_str,
                "confluence_inferred_strand": calib_strand,
                "confluence_inferred_layout": calib_pe,
                "confluence_pre_mrna_ratio": calib_pre_mrna,
                "mapped_reads_m": tot_reads_m,
                "intronic_of_genic_pct": intron_pct,
            }
            rec.update(r)
            if spec["part"] == "library_types":
                lib_rows.append(rec)
            else:
                new_rows.append(rec)

    if lib_rows:
        df_lib = pd.DataFrame(lib_rows)
        df_lib.to_csv(REPORTS_DIR / "library_summary.csv", index=False)
        print(f"[wrote] {REPORTS_DIR / 'library_summary.csv'} ({len(df_lib)} rows)", flush=True)
    if new_rows:
        df_new = pd.DataFrame(new_rows)
        df_new.to_csv(REPORTS_DIR / "new_datasets_summary.csv", index=False)
        print(f"[wrote] {REPORTS_DIR / 'new_datasets_summary.csv'} ({len(df_new)} rows)", flush=True)

    # Also update provenance JSON with Confluence Pass-1 calibration outputs
    if provenance:
        for ds_name in specs:
            cp = RESULTS_DIR / ds_name / "confluence_rna" / "pass1_calib.json"
            if cp.exists() and ds_name in provenance:
                try:
                    provenance[ds_name]["confluence_pass1_calib"] = json.loads(cp.read_text())
                except Exception:
                    pass
        prov_path.write_text(json.dumps(provenance, indent=2))


# ----------------------------------------------------------------------
# STEP 6: Publication-Grade Figures (Oceanic/Arctic Palette)
# ----------------------------------------------------------------------
def _apply_pub_rcparams() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Helvetica Neue", "Nimbus Sans", "Arial", "Liberation Sans", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "font.size": 9.3,
        "axes.titlesize": 10.4,
        "axes.titleweight": "semibold",
        "axes.labelsize": 9.2,
        "axes.edgecolor": "#2D3748",
        "axes.linewidth": 0.85,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.6,
        "xtick.color": "#2D3748",
        "ytick.color": "#2D3748",
        "text.color": "#1A202C",
        "legend.fontsize": 8.3,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.14,
        "figure.dpi": 150,
    })


def _fmt_hu(v: float, decimals: int = 1, signed: bool = False) -> str:
    q = Decimal("1") if decimals <= 0 else Decimal(f"1e-{decimals}")
    d = Decimal(str(float(v))).quantize(q, rounding=ROUND_HALF_UP)
    if d == 0:
        d = Decimal("0").quantize(q)
        s = f"{d:.{decimals}f}"
        if signed:
            return f"-{s}" if float(v) < -1e-12 else (f"+{s}" if float(v) > 1e-12 else s)
        return s
    s = f"{d:.{decimals}f}"
    if signed and not s.startswith("-"):
        return f"+{s}"
    return s


PALETTE = {
    "Confluence": "#0D4F8B",
    "Confluence (Joint)": "#2680C2",
    "Confluence (--long)": "#1E88E5",
    "StringTie3 (Best)": "#169873",
    "StringTie3 (Default)": "#169873",
    "StringTie3 (-N)": "#38B28F",
    "StringTie3 (--mix)": "#169873",
    "StringTie3 (-L)": "#81C784",
    "Scallop2": "#6F52B8",
    "PsiCLASS": "#6E7F91",
    "Aletsch": "#A63A79",
}


def _plot_dumbbell(
    ax,
    records: list[dict[str, Any]],
    xlabel: str,
    title: str,
    lower_is_better: bool = False,
    decimals: int = 1,
    panel_tag: str = "",
) -> None:
    recs = list(reversed(records))
    n = len(recs)
    y = np.arange(n, dtype=float)
    # Add visual group separators when group changes
    gaps = 0.0
    y_adj = []
    dividers = []
    for i, r in enumerate(recs):
        if i > 0 and r.get("group") != recs[i - 1].get("group"):
            dividers.append(y[i - 1] + gaps + 0.52)
            gaps += 0.45
        y_adj.append(y[i] + gaps)
    y = np.array(y_adj)

    method_keys = ["StringTie3 (Best)", "Scallop2", "PsiCLASS", "Aletsch", "Confluence"]
    all_vals = [r[m] for r in recs for m in method_keys if r.get(m) is not None and not pd.isna(r[m])]
    max_v = max(all_vals) if all_vals else 10.0

    for yi in y:
        ax.axhspan(yi - 0.36, yi + 0.36, color="#F7FAFC", alpha=0.85, zorder=0, lw=0)
    for dy in dividers:
        ax.axhline(dy, color="#CBD5E0", lw=0.8, ls=":", zorder=1)

    for yi, r in zip(y, recs):
        bvals = [r[m] for m in method_keys[:-1] if r.get(m) is not None and not pd.isna(r[m])]
        pf = r["Confluence"]
        if bvals:
            lo, hi = min(min(bvals), pf), max(max(bvals), pf)
            ax.plot([lo, hi], [yi, yi], color="#CBD5E0", lw=1.7, alpha=0.85, zorder=2, solid_capstyle="round")
            best_b = min(bvals) if lower_is_better else max(bvals)
            win = (pf <= best_b) if lower_is_better else (pf >= best_b)
            span_col = "#328BD4" if win else "#A63A79"
            ax.plot([best_b, pf], [yi, yi], color=span_col, lw=2.8, alpha=0.85, zorder=3, solid_capstyle="round")
        for m in method_keys[:-1]:
            v = r.get(m)
            if v is None or pd.isna(v):
                continue
            ax.scatter([v], [yi], s=50, marker="o", color=PALETTE[m], alpha=0.85, edgecolors="none", zorder=4)
        ax.scatter([pf], [yi], s=78, marker="o", color=PALETTE["Confluence"], alpha=0.95, edgecolors="white", linewidths=0.7, zorder=6)

    x_hi = max_v * 1.18 if max_v > 0 else 1.0
    ax.set_xlim(0.0, x_hi * 1.38)
    for yi, r in zip(y, recs):
        pf = r["Confluence"]
        bvals = [r[m] for m in method_keys[:-1] if r.get(m) is not None and not pd.isna(r[m])]
        if bvals:
            best_b = min(bvals) if lower_is_better else max(bvals)
            delta = (best_b - pf) if lower_is_better else (pf - best_b)
            d_str = _fmt_hu(pf - best_b, decimals, signed=True)
            col = "#0D4F8B" if delta >= -1e-9 else "#A63A79"
            txt = f"{_fmt_hu(pf, decimals)} ({d_str})"
        else:
            col = "#0D4F8B"
            txt = _fmt_hu(pf, decimals)
        ax.text(x_hi * 1.03, yi, txt, va="center", ha="left", fontsize=8.0, fontweight="bold", color=col)

    ax.set_yticks(y)
    ax.set_yticklabels([r["label"] for r in recs])
    ax.set_ylim(float(np.min(y)) - 0.6, float(np.max(y)) + 0.65)
    ax.set_xlabel(xlabel)
    ax.set_title(title, pad=10)
    ax.grid(axis="x", linestyle="--", color="#CBD5E0", linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    if panel_tag:
        ax.text(-0.28, 1.04, panel_tag, transform=ax.transAxes, fontsize=13.0, fontweight="bold", color="#1A202C", va="bottom", ha="left")


def cmd_plot() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.lines as mlines
    import matplotlib.pyplot as plt

    _apply_pub_rcparams()

    # ------------------------------------------------------------------
    # FIGURE 1: Diverse RNA-seq Library Protocol Matrix
    # ------------------------------------------------------------------
    lib_csv = REPORTS_DIR / "library_summary.csv"
    if lib_csv.exists():
        df_lib = pd.read_csv(lib_csv)
        specs = get_dataset_specs()
        lib_order = [k for k, v in specs.items() if v["part"] == "library_types" and k in set(df_lib["dataset"])]

        def _extract_records(col: str, lower_is_better: bool = False, require_multi_exon: bool = False) -> list[dict[str, Any]]:
            recs = []
            for ds in lib_order:
                sub = df_lib[df_lib["dataset"] == ds].set_index("method")
                if "confluence_rna" not in sub.index or pd.isna(sub.loc["confluence_rna"].get(col)):
                    continue
                def _valid_val(m: str) -> float | None:
                    if m not in sub.index:
                        return None
                    v = sub.loc[m].get(col)
                    if pd.isna(v):
                        return None
                    if float(sub.loc[m].get("pred_total", 0) or 0) <= 0:
                        return None
                    # Exclude collapsed baseline runs (IC-F1 < 1.0%) so 0-call crashes/no-XS failures
                    # do not masquerade as 0% fusion rates or pollute dumbbell spans
                    ic_v = sub.loc[m].get("intron_chain_f1")
                    if pd.isna(ic_v) or float(ic_v) < 1.0:
                        return None
                    if require_multi_exon and float(sub.loc[m].get("multi_exon_total", 0) or 0) <= 50:
                        return None
                    return float(v)
                def _pick(methods: list[str]) -> float | None:
                    vals = [x for m in methods if (x := _valid_val(m)) is not None]
                    if not vals:
                        return None
                    return min(vals) if lower_is_better else max(vals)
                st_v = _pick(["stringtie_default", "stringtie_total"])
                sc_v = _pick(["scallop2"])
                ps_v = _pick(["psiclass"])
                al_v = _pick(["aletsch"])
                short_lbl = f"{specs[ds]['label']}"
                recs.append({
                    "ds": ds,
                    "label": short_lbl,
                    "group": specs[ds]["group"],
                    "Confluence": float(sub.loc["confluence_rna", col]),
                    "StringTie3 (Best)": st_v,
                    "Scallop2": sc_v,
                    "PsiCLASS": ps_v,
                    "Aletsch": al_v,
                })
            return recs

        ic_recs = _extract_records("intron_chain_f1", require_multi_exon=True)
        ap_recs = _extract_records("auc_pr", require_multi_exon=True)
        tes_recs = _extract_records("tes_pct_within_50bp", require_multi_exon=True)
        fus_recs = _extract_records("chimeric_fusion_rate_pct", lower_is_better=True, require_multi_exon=True)

        fig, axes = plt.subplots(2, 2, figsize=(15.4, max(9.6, 0.50 * len(ic_recs) * 1.48)))
        _plot_dumbbell(axes[0, 0], ic_recs, "GENCODE v46 Intron-Chain F1 (%)", "Intron-Chain F1 Across Library Chemistries", decimals=1, panel_tag="a")
        _plot_dumbbell(axes[0, 1], ap_recs, "Full-Recall Area Under PR Curve (AUC-PR)", "Precision-Recall AUC Across Library Chemistries", decimals=3, panel_tag="b")
        _plot_dumbbell(axes[1, 0], tes_recs, "Cleavage TES Within ±50 bp of PolyASite 2.0 (%)", "3′ TES Precision Across Library Chemistries", decimals=1, panel_tag="c")
        _plot_dumbbell(axes[1, 1], fus_recs, "Chimeric Gene-Fusion Rate (%, Lower is Better)", "False Chimeric Fusions Across Library Chemistries", lower_is_better=True, decimals=2, panel_tag="d")

        handles = [
            mlines.Line2D([], [], color=PALETTE["Confluence"], marker="o", linestyle="None", markersize=8.5, label="Confluence (zero flags)"),
            mlines.Line2D([], [], color=PALETTE["StringTie3 (Best)"], marker="o", linestyle="None", markersize=7.0, label="StringTie 3.0.3 (best of default / -N)"),
            mlines.Line2D([], [], color=PALETTE["Scallop2"], marker="o", linestyle="None", markersize=7.0, label="Scallop2 1.1.2 (PE only)"),
            mlines.Line2D([], [], color=PALETTE["PsiCLASS"], marker="o", linestyle="None", markersize=7.0, label="PsiCLASS 1.0.3"),
            mlines.Line2D([], [], color=PALETTE["Aletsch"], marker="o", linestyle="None", markersize=7.0, label="Aletsch 1.1.3 (requires XS tags)"),
        ]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.008), ncol=5, frameon=False, fontsize=8.8)
        fig.suptitle("Parameter-Free Generalization Across Diverse RNA-seq Library Chemistries (Held-Out Human chr1, chr10, chrX)", fontsize=12.0, fontweight="bold", y=1.044)
        fig.text(
            0.5, -0.008,
            "Note: Collapsed baseline runs with IC-F1 < 1.0% (Scallop2 on SE BAMs; Aletsch on SE or no-XS ENCODE BAMs; StringTie3/PsiCLASS on native no-XS unstranded BAM) are omitted from dots and Δ margins.",
            ha="center", va="top", fontsize=7.8, color="#4A5568", style="italic",
        )
        fig.tight_layout(w_pad=3.6, h_pad=2.5)
        for ext in ("png", "pdf"):
            out_p = TOP_REPORTS_DIR / f"fig_library_benchmark.{ext}"
            fig.savefig(out_p, dpi=300)
            print(f"[plot] saved {out_p}", flush=True)
        plt.close(fig)

    # ------------------------------------------------------------------
    # FIGURE 2: Brand-New Unseen Biological Datasets & 4th Zero-Shot Species
    # ------------------------------------------------------------------
    new_csv = REPORTS_DIR / "new_datasets_summary.csv"
    if new_csv.exists():
        df_new = pd.read_csv(new_csv)
        specs = get_dataset_specs()
        new_order = [k for k in ("heart_test_chrs", "liver_test_chrs", "h1_hesc_test_chrs", "celegans_n2_full") if k in set(df_new["dataset"])]

        fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.2))

        # Panel a: Grouped bars of IC-F1 across the 4 brand-new cohorts (de novo RNA + Joint for C. elegans)
        ax = axes[0, 0]
        x = np.arange(len(new_order), dtype=float)
        methods_a = [
            ("confluence_rna", "Confluence (RNA)", PALETTE["Confluence"]),
            ("confluence_joint", "Confluence (Joint +GRO)", PALETTE["Confluence (Joint)"]),
            ("stringtie_default", "StringTie3 (Default)", PALETTE["StringTie3 (Default)"]),
            ("stringtie_total", "StringTie3 (-N)", PALETTE["StringTie3 (-N)"]),
            ("scallop2", "Scallop2", PALETTE["Scallop2"]),
            ("psiclass", "PsiCLASS", PALETTE["PsiCLASS"]),
            ("aletsch", "Aletsch", PALETTE["Aletsch"]),
        ]
        def _is_valid_new(sub_df: pd.DataFrame, m: str, col: str) -> bool:
            if m not in sub_df.index or pd.isna(sub_df.loc[m].get(col)):
                return False
            ic_v = sub_df.loc[m].get("intron_chain_f1")
            return pd.notna(ic_v) and float(ic_v) >= 1.0

        for ci, ds in enumerate(new_order):
            sub = df_new[df_new["dataset"] == ds].set_index("method")
            present = [(m, lbl, col) for m, lbl, col in methods_a if _is_valid_new(sub, m, "intron_chain_f1")]
            w = 0.80 / max(1, len(present))
            offsets = np.linspace(-(len(present) - 1) * w / 2, (len(present) - 1) * w / 2, len(present))
            for off, (m, lbl, col) in zip(offsets, present):
                v = float(sub.loc[m, "intron_chain_f1"])
                ax.bar(ci + off, v, width=w * 0.86, color=col, edgecolor="none", zorder=3)
                ax.text(ci + off, v + 0.8, _fmt_hu(v, 1), ha="center", va="bottom", fontsize=7.0,
                        fontweight="bold" if m.startswith("confluence") else "normal",
                        color="#0D4F8B" if m.startswith("confluence") else "#4A5568", rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels([specs[d]["label"].replace(" (", "\n(") for d in new_order], fontsize=8.4)
        ax.set_ylabel("Intron-Chain F1 (%)")
        ax.set_title("De Novo Intron-Chain F1 on New Held-Out Cohorts & 4th Species")
        ax.set_ylim(0, max(54.0, float(df_new["intron_chain_f1"].max()) * 1.24))
        ax.grid(axis="y", linestyle="--", color="#CBD5E0", lw=0.6, alpha=0.8)
        ax.set_axisbelow(True)
        ax.text(-0.14, 1.05, "a", transform=ax.transAxes, fontsize=13.0, fontweight="bold", color="#1A202C")

        # Panel b: Full-Recall AUC-PR across the 4 brand-new cohorts
        ax = axes[0, 1]
        for ci, ds in enumerate(new_order):
            sub = df_new[df_new["dataset"] == ds].set_index("method")
            present = [(m, lbl, col) for m, lbl, col in methods_a if _is_valid_new(sub, m, "auc_pr")]
            w = 0.80 / max(1, len(present))
            offsets = np.linspace(-(len(present) - 1) * w / 2, (len(present) - 1) * w / 2, len(present))
            for off, (m, lbl, col) in zip(offsets, present):
                v = float(sub.loc[m, "auc_pr"])
                ax.bar(ci + off, v, width=w * 0.86, color=col, edgecolor="none", zorder=3)
                ax.text(ci + off, v + 0.004, _fmt_hu(v, 3), ha="center", va="bottom", fontsize=6.9,
                        fontweight="bold" if m.startswith("confluence") else "normal",
                        color="#0D4F8B" if m.startswith("confluence") else "#4A5568", rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels([specs[d]["label"].replace(" (", "\n(") for d in new_order], fontsize=8.4)
        ax.set_ylabel("Full-Recall AUC-PR")
        ax.set_title("Precision-Recall AUC on New Held-Out Cohorts & 4th Species")
        ax.set_ylim(0, max(0.24, float(df_new["auc_pr"].max()) * 1.32))
        ax.grid(axis="y", linestyle="--", color="#CBD5E0", lw=0.6, alpha=0.8)
        ax.set_axisbelow(True)
        ax.text(-0.14, 1.05, "b", transform=ax.transAxes, fontsize=13.0, fontweight="bold", color="#1A202C")

        # Panel c: Hybrid Long-Read Comparison (--long vs StringTie3 --mix / -L) on Heart & H1-hESC
        ax = axes[1, 0]
        hyb_ds = [d for d in ("heart_test_chrs", "h1_hesc_test_chrs") if d in set(df_new["dataset"])]
        hyb_methods = [
            ("confluence_rna", "Confluence (Short)", "#0D4F8B"),
            ("confluence_long", "Confluence (--long)", "#1E88E5"),
            ("stringtie_default", "StringTie3 (Short)", "#169873"),
            ("stringtie_mix", "StringTie3 (--mix)", "#38B28F"),
            ("stringtie_long", "StringTie3 (-L)", "#81C784"),
        ]
        if hyb_ds:
            xh = np.arange(len(hyb_ds), dtype=float)
            for ci, ds in enumerate(hyb_ds):
                sub = df_new[df_new["dataset"] == ds].set_index("method")
                present = [(m, lbl, col) for m, lbl, col in hyb_methods if m in sub.index and pd.notna(sub.loc[m].get("intron_chain_f1"))]
                w = 0.74 / max(1, len(present))
                offsets = np.linspace(-(len(present) - 1) * w / 2, (len(present) - 1) * w / 2, len(present))
                for off, (m, lbl, col) in zip(offsets, present):
                    v = float(sub.loc[m, "intron_chain_f1"])
                    ax.bar(ci + off, v, width=w * 0.86, color=col, edgecolor="none", zorder=3)
                    ax.text(ci + off, v + 0.45, _fmt_hu(v, 1), ha="center", va="bottom", fontsize=7.8,
                            fontweight="bold" if m.startswith("confluence") else "normal",
                            color="#0D4F8B" if m.startswith("confluence") else "#4A5568")
            ax.set_xticks(xh)
            ax.set_xticklabels([specs[d]["label"] for d in hyb_ds], fontsize=8.8)
            ax.set_ylabel("GENCODE v46 Intron-Chain F1 (%)")
            ax.set_title("Hybrid Short+PacBio Assembly (Confluence --long vs StringTie3)")
            h_leg = [mlines.Line2D([], [], color=c, marker="s", linestyle="None", markersize=7.5, label=l) for _, l, c in hyb_methods]
            ax.legend(handles=h_leg, frameon=False, loc="upper center", fontsize=7.8, ncol=3)
            ax.set_ylim(0, 26.5)
            ax.grid(axis="y", linestyle="--", color="#CBD5E0", lw=0.6, alpha=0.8)
            ax.set_axisbelow(True)
        ax.text(-0.14, 1.05, "c", transform=ax.transAxes, fontsize=13.0, fontweight="bold", color="#1A202C")

        # Panel d: Chimeric Fusion Rate across all 4 cohorts
        ax = axes[1, 1]
        for ci, ds in enumerate(new_order):
            sub = df_new[df_new["dataset"] == ds].set_index("method")
            present = [(m, lbl, col) for m, lbl, col in methods_a if _is_valid_new(sub, m, "chimeric_fusion_rate_pct")]
            w = 0.80 / max(1, len(present))
            offsets = np.linspace(-(len(present) - 1) * w / 2, (len(present) - 1) * w / 2, len(present))
            for off, (m, lbl, col) in zip(offsets, present):
                v = float(sub.loc[m, "chimeric_fusion_rate_pct"])
                ax.bar(ci + off, v, width=w * 0.86, color=col, edgecolor="none", zorder=3)
                ax.text(ci + off, v + 0.14, _fmt_hu(v, 2), ha="center", va="bottom", fontsize=6.9,
                        fontweight="bold" if m.startswith("confluence") else "normal",
                        color="#0D4F8B" if m.startswith("confluence") else "#4A5568", rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels([specs[d]["label"].replace(" (", "\n(") for d in new_order], fontsize=8.4)
        ax.set_ylabel("Chimeric Fusion Rate (%, Lower is Better)")
        ax.set_title("False Chimeric Gene Fusions Across Tissues & C. elegans")
        ax.set_ylim(0, max(6.8, float(df_new["chimeric_fusion_rate_pct"].max()) * 1.28))
        ax.grid(axis="y", linestyle="--", color="#CBD5E0", lw=0.6, alpha=0.8)
        ax.set_axisbelow(True)
        ax.text(-0.14, 1.05, "d", transform=ax.transAxes, fontsize=13.0, fontweight="bold", color="#1A202C")

        top_leg = [mlines.Line2D([], [], color=c, marker="s", linestyle="None", markersize=8.0, label=l) for _, l, c in methods_a]
        fig.legend(handles=top_leg, loc="upper center", bbox_to_anchor=(0.5, 1.015), ncol=4, frameon=False, fontsize=8.6)
        fig.suptitle("Zero-Shot Generalization to Unseen Primary Human Tissues, Stem Cells & 4th Phylum (C. elegans)", fontsize=11.8, fontweight="bold", y=1.055)
        fig.text(
            0.5, -0.008,
            "Note: Aletsch collapsed (IC-F1 < 1%) on native no-XS ENCODE Heart/Liver BAMs and is omitted there. Hybrid runs in (c) are evaluated strictly vs GENCODE v46 (zero PacBio circularity).",
            ha="center", va="top", fontsize=7.8, color="#4A5568", style="italic",
        )
        fig.tight_layout(w_pad=2.4, h_pad=2.5)
        for ext in ("png", "pdf"):
            out_p = TOP_REPORTS_DIR / f"fig_new_datasets.{ext}"
            fig.savefig(out_p, dpi=300)
            print(f"[plot] saved {out_p}", flush=True)
        plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Diverse RNA-seq Library Types & New Datasets Benchmark")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare-truths")
    p_sa = sub.add_parser("slice-and-audit")
    p_sa.add_argument("--no-celegans", action="store_true")
    p_ce = sub.add_parser("align-celegans")
    p_ce.add_argument("--threads", type=int, default=16)
    p_run = sub.add_parser("run-assemblers")
    p_run.add_argument("--datasets", nargs="+", default=["all"])
    p_run.add_argument("--tools", nargs="+", default=["all"])
    p_run.add_argument("--threads", type=int, default=16)
    p_run.add_argument("--force", action="store_true")
    p_ev = sub.add_parser("evaluate")
    p_ev.add_argument("--datasets", nargs="+", default=["all"])
    sub.add_parser("plot")

    args = parser.parse_args()
    if args.cmd == "prepare-truths":
        cmd_prepare_truths()
    elif args.cmd == "slice-and-audit":
        cmd_slice_and_audit(include_celegans=not args.no_celegans)
    elif args.cmd == "align-celegans":
        cmd_align_celegans(threads=args.threads)
    elif args.cmd == "run-assemblers":
        cmd_run_assemblers(args.datasets, args.tools, threads=args.threads, force=args.force)
    elif args.cmd == "evaluate":
        cmd_evaluate(args.datasets)
    elif args.cmd == "plot":
        cmd_plot()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
