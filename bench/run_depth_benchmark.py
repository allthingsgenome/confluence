#!/usr/bin/env python3
"""
bench/run_depth_benchmark.py — Sequencing Depth Downsampling Benchmark (100% -> 1%) vs SOTA.

Evaluates Confluence (RNA-only and Joint RNA+fixed-nascent) against StringTie 3.0.3 (default & -N),
Scallop2 1.1.2, PsiCLASS 1.0.3, and Aletsch 1.1.3 across a 7-point logarithmic depth ladder
(100%, 50%, 25%, 10%, 5%, 2%, 1%) on strictly held-out human chromosomes (chr1, chr10, chrX).

Cohorts:
  1. gm12878_test_chrs        — N=2 held-out GM12878 (polyA+ ENCFF709IUX + total ENCFF800HIP),
                                plus fixed full GRO-cap ENCFF131IAM for confluence_joint rescue test.
  2. pure_total_rna_test_chrs — N=3 held-out pure rRNA-depleted total RNA
                                (GM12878 ENCFF800HIP + HepG2 ENCFF660EXG + brain_cortex ENCFF029BEL).
  3. gm12878_polya_single     — N=1 single-sample held-out GM12878 polyA+ (ENCFF709IUX),
                                plus fixed full GRO-cap ENCFF131IAM for single-sample nascent rescue.

All timed assembly runs are serialized with `flock` wrapping GNU `time -v`
so wall-clock timings are 100% uncontended.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import subprocess
import sys
import tempfile
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = REPO_ROOT / "bench"
sys.path.insert(0, str(BENCH_DIR))

import eval_suite as es  # noqa: E402
import run_baselines as rb  # noqa: E402

APPTAINER_DIR = Path(os.environ["CONFLUENCE_APPTAINER_DIR"]) if os.environ.get("CONFLUENCE_APPTAINER_DIR") else None
SAMTOOLS_SIF = APPTAINER_DIR / "samtools_1.25.sif" if APPTAINER_DIR else None
CPU_LOCK = Path(os.environ.get("CONFLUENCE_BENCH_LOCK", str(Path(tempfile.gettempdir()) / "confluence_bench_cpu.lock")))
DEFAULT_CONFLUENCE_BIN = REPO_ROOT / "target" / "release" / "confluence"

DATA_DIR = BENCH_DIR / "data" / "depth_downsampling"
RESULTS_DIR = BENCH_DIR / "results" / "depth_downsampling"
REPORTS_DIR = BENCH_DIR / "reports" / "depth_downsampling"
FIG_STEM = BENCH_DIR / "reports" / "fig_depth_downsampling"

FASTA_GRCH38 = BENCH_DIR / "data" / "references" / "grch38" / "GRCh38.primary_assembly.genome.fa"
GENCODE_V46_FULL = BENCH_DIR / "data" / "references" / "grch38" / "gencode.v46.annotation.gtf"
POLYASITE_FULL = BENCH_DIR / "data" / "references" / "grch38" / "atlas.clusters.2.0.GRCh38.96.chr.bed.gz"

TEST_CHRS = ["chr1", "chr10", "chrX"]
TEST_CHR_SET = set(TEST_CHRS)
DEPTH_LEVELS = [100, 50, 25, 10, 5, 2, 1]
SEED = 42

# Exact samtools view -s SEED.FRAC strings (strictly nested deterministic QNAME hash)
SAMTOOLS_S_ARG: dict[int, str | None] = {
    100: None,
    50: f"{SEED}.50",
    25: f"{SEED}.25",
    10: f"{SEED}.10",
    5: f"{SEED}.05",
    2: f"{SEED}.02",
    1: f"{SEED}.01",
}

BAM_SOURCES: dict[str, dict[str, Any]] = {
    "ENCFF709IUX": {
        "full_bam": BENCH_DIR / "data/encode/gm12878/GM12878/rna_polya/ENCSR000COQ/ENCFF709IUX.bam",
        "cached_chr_bam": BENCH_DIR / "results/gm12878_test_chrs/_chr_subset/chr1_chr10_chrX/rna/ENCFF709IUX.chr1_chr10_chrX.bam",
        "biosample": "GM12878",
        "assay": "rna_polya",
        "paired": True,
        "strand": "rf",
        "downsample": True,
        "full_genome_primary_reads": 224824984,
    },
    "ENCFF800HIP": {
        "full_bam": BENCH_DIR / "data/encode/gm12878/GM12878/rna_total/ENCSR820PHH/ENCFF800HIP.bam",
        "cached_chr_bam": BENCH_DIR / "results/gm12878_test_chrs/_chr_subset/chr1_chr10_chrX/rna/ENCFF800HIP.chr1_chr10_chrX.bam",
        "biosample": "GM12878",
        "assay": "rna_total",
        "paired": False,
        "strand": "rf",
        "downsample": True,
        "full_genome_primary_reads": 52318482,
    },
    "ENCFF660EXG": {
        "full_bam": BENCH_DIR / "data/encode/hetero_panel/HepG2/rna_total/ENCSR245ATJ/ENCFF660EXG.bam",
        "cached_chr_bam": BENCH_DIR / "results/pure_total_rna_test_chrs/_chr_subset/chr1_chr10_chrX/rna/ENCFF660EXG.chr1_chr10_chrX.bam",
        "biosample": "HepG2",
        "assay": "rna_total",
        "paired": False,
        "strand": "rf",
        "downsample": True,
        "full_genome_primary_reads": 76979905,
    },
    "ENCFF029BEL": {
        "full_bam": BENCH_DIR / "data/encode/hetero_panel/brain_cortex/rna_total/ENCSR000AEY/ENCFF029BEL.bam",
        "cached_chr_bam": BENCH_DIR / "results/pure_total_rna_test_chrs/_chr_subset/chr1_chr10_chrX/rna/ENCFF029BEL.chr1_chr10_chrX.bam",
        "biosample": "brain_cortex",
        "assay": "rna_total",
        "paired": True,
        "strand": "rf",
        "downsample": True,
        "full_genome_primary_reads": 274270318,
    },
    "ENCFF131IAM": {
        "full_bam": BENCH_DIR / "data/encode/gm12878/GM12878/grocap/ENCSR521SWL/ENCFF131IAM.bam",
        "cached_chr_bam": BENCH_DIR / "results/gm12878_test_chrs/_chr_subset/chr1_chr10_chrX/nascent/ENCFF131IAM.chr1_chr10_chrX.bam",
        "biosample": "GM12878",
        "assay": "grocap",
        "paired": False,
        "strand": "unstranded",
        "downsample": False,  # Kept fixed at 100% for nascent rescue test
        "full_genome_primary_reads": 9300001,
    },
}

COHORTS: dict[str, dict[str, Any]] = {
    "gm12878_test_chrs": {
        "label": "GM12878 (PolyA+ & Total, N=2)",
        "rna_accs": ["ENCFF709IUX", "ENCFF800HIP"],
        "nascent_accs": ["ENCFF131IAM"],
        "methods": [
            "confluence_rna",
            "confluence_joint",
            "stringtie_default",
            "stringtie_total",
            "scallop2",
            "psiclass",
            "aletsch",
        ],
        "pacbio_truth": "gm12878_pacbio_union.chr1_chr10_chrX.gtf",
        "tss_truth": "gm12878_cage_union.chr1_chr10_chrX.bed",
    },
    "pure_total_rna_test_chrs": {
        "label": "Pure Total RNA (N=3)",
        "rna_accs": ["ENCFF800HIP", "ENCFF660EXG", "ENCFF029BEL"],
        "nascent_accs": [],
        "methods": [
            "confluence_rna",
            "stringtie_default",
            "stringtie_total",
            "scallop2",
            "psiclass",
            "aletsch",
        ],
        "pacbio_truth": "pure_total_pacbio_union.chr1_chr10_chrX.gtf",
        "tss_truth": None,
    },
    "gm12878_polya_single": {
        "label": "GM12878 PolyA+ Single-Sample (N=1)",
        "rna_accs": ["ENCFF709IUX"],
        "nascent_accs": ["ENCFF131IAM"],
        "methods": [
            "confluence_rna",
            "confluence_joint",
            "stringtie_default",
            "stringtie_total",
            "scallop2",
            "psiclass",
            "aletsch",
        ],
        "pacbio_truth": "gm12878_pacbio_union.chr1_chr10_chrX.gtf",
        "tss_truth": "gm12878_cage_union.chr1_chr10_chrX.bed",
    },
}


def _rel_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return str(path)


def run_samtools(args: list[str], capture: bool = False) -> str:
    """Run samtools from $PATH or $CONFLUENCE_APPTAINER_DIR/samtools_1.25.sif."""
    if SAMTOOLS_SIF is not None and SAMTOOLS_SIF.exists() and shutil.which("apptainer"):
        cmd = ["apptainer", "exec", str(SAMTOOLS_SIF), "samtools", *args]
    else:
        cmd = ["samtools", *args]
    if capture:
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
        return proc.stdout.strip()
    subprocess.run(cmd, check=True)
    return ""


def count_primary_mapped(bam: Path, threads: int = 4) -> int:
    out = run_samtools(["view", "-@", str(threads), "-c", "-F", "2308", str(bam)], capture=True)
    return int(out)


def bam_path_for(acc: str, depth_pct: int) -> Path:
    return DATA_DIR / "bams" / acc / f"{depth_pct}pct.bam"


def prepare_truth_files() -> dict[str, Path]:
    """Create chr1,chr10,chrX-filtered ground-truth files inside DATA_DIR/truth/."""
    truth_dir = DATA_DIR / "truth"
    truth_dir.mkdir(parents=True, exist_ok=True)

    gencode_out = truth_dir / "gencode_v46.chr1_chr10_chrX.gtf"
    if not gencode_out.exists():
        print(f"[prep] Filtering GENCODE v46 -> {gencode_out}")
        tmp = gencode_out.with_suffix(".tmp.gtf")
        with GENCODE_V46_FULL.open() as fin, tmp.open("w") as fout:
            for line in fin:
                if line.startswith("#") or line.split("\t", 1)[0] in TEST_CHR_SET:
                    fout.write(line)
        tmp.replace(gencode_out)

    polya_out = truth_dir / "polyasite_2.0.chr1_chr10_chrX.bed"
    if not polya_out.exists():
        print(f"[prep] Filtering PolyASite 2.0 -> {polya_out}")
        tmp = polya_out.with_suffix(".tmp.bed")
        with gzip.open(POLYASITE_FULL, "rt") as fin, tmp.open("w") as fout:
            for line in fin:
                if line.startswith("#") or line.split("\t", 1)[0] in TEST_CHR_SET:
                    fout.write(line)
        tmp.replace(polya_out)

    cage_out = truth_dir / "gm12878_cage_union.chr1_chr10_chrX.bed"
    if not cage_out.exists():
        print(f"[prep] Building GM12878 CAGE union -> {cage_out}")
        cage_dir = BENCH_DIR / "data/encode/gm12878/GM12878/cage/ENCSR000CKA"
        tmp = cage_out.with_suffix(".tmp.bed")
        with tmp.open("w") as fout:
            for fn in ("ENCFF016XXM.bed.gz", "ENCFF383NVJ.bed.gz", "ENCFF853HOH.bed.gz"):
                with gzip.open(cage_dir / fn, "rt") as fin:
                    for line in fin:
                        if line.startswith("#") or line.split("\t", 1)[0] in TEST_CHR_SET:
                            fout.write(line)
        tmp.replace(cage_out)

    gm_pb_out = truth_dir / "gm12878_pacbio_union.chr1_chr10_chrX.gtf"
    if not gm_pb_out.exists():
        print(f"[prep] Building GM12878 PacBio union -> {gm_pb_out}")
        pb_dir = BENCH_DIR / "data/encode/gm12878/GM12878/pacbio/ENCSR368UNC"
        tmp = gm_pb_out.with_suffix(".tmp.gtf")
        with tmp.open("w") as fout:
            for idx, fn in enumerate(("ENCFF045QMA.gtf.gz", "ENCFF245IDR.gtf.gz", "ENCFF957IFS.gtf.gz")):
                with gzip.open(pb_dir / fn, "rt") as fin:
                    for line in fin:
                        if line.startswith("#"):
                            continue
                        if line.split("\t", 1)[0] in TEST_CHR_SET:
                            fout.write(
                                line.replace('transcript_id "', f'transcript_id "r{idx}_')
                                    .replace('gene_id "', f'gene_id "r{idx}_')
                            )
        tmp.replace(gm_pb_out)

    pt_pb_out = truth_dir / "pure_total_pacbio_union.chr1_chr10_chrX.gtf"
    if not pt_pb_out.exists():
        src_pt = BENCH_DIR / "results/pure_total_rna_test_chrs/_truth/pacbio_union.gtf"
        print(f"[prep] Filtering Pure Total RNA PacBio union -> {pt_pb_out}")
        tmp = pt_pb_out.with_suffix(".tmp.gtf")
        with src_pt.open() as fin, tmp.open("w") as fout:
            for line in fin:
                if line.startswith("#") or line.split("\t", 1)[0] in TEST_CHR_SET:
                    fout.write(line)
        tmp.replace(pt_pb_out)

    return {
        "gencode": gencode_out,
        "polya": polya_out,
        "gm12878_cage": cage_out,
        "gm12878_pacbio": gm_pb_out,
        "pure_total_pacbio": pt_pb_out,
    }


def stage_prep(threads: int = 4, force: bool = False) -> dict[str, Any]:
    """Extract test-chr BAMs, downsample deterministically across 7 depths, index, and verify counts."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    prepare_truth_files()

    manifest_path = DATA_DIR / "depth_manifest.json"
    existing_manifest: dict[str, Any] = {}
    if manifest_path.exists() and not force:
        existing_manifest = json.loads(manifest_path.read_text())

    bam_records: dict[str, Any] = {}

    for acc, info in BAM_SOURCES.items():
        acc_dir = DATA_DIR / "bams" / acc
        acc_dir.mkdir(parents=True, exist_ok=True)
        full_bam: Path = info["full_bam"]
        cached_chr: Path = info["cached_chr_bam"]

        prev_rec = existing_manifest.get("bams", {}).get(acc, {})
        if not force and prev_rec.get("full_genome_primary_reads"):
            full_genome_reads = int(prev_rec["full_genome_primary_reads"])
        elif info.get("full_genome_primary_reads"):
            full_genome_reads = int(info["full_genome_primary_reads"])
        else:
            print(f"[prep] Counting full-genome primary mapped reads (-F 2308) for {acc} ...")
            full_genome_reads = count_primary_mapped(full_bam, threads=threads)

        # 100% test-chr BAM
        bam100 = bam_path_for(acc, 100)
        bai100 = Path(str(bam100) + ".bai")
        if force or not (bam100.exists() and bai100.exists()):
            tmp = bam100.with_suffix(".tmp.bam")
            if cached_chr.exists() and Path(str(cached_chr) + ".bai").exists():
                print(f"[prep] Copying verified test-chr BAM for {acc} -> {bam100}")
                shutil.copy2(cached_chr, tmp)
                tmp.replace(bam100)
                shutil.copy2(Path(str(cached_chr) + ".bai"), bai100)
            else:
                print(f"[prep] Slicing {acc} to {','.join(TEST_CHRS)} -> {bam100}")
                run_samtools(["view", "-@", str(threads), "-b", "-o", str(tmp), str(full_bam), *TEST_CHRS])
                tmp.replace(bam100)
                run_samtools(["index", "-@", str(threads), str(bam100)])

        depths_to_make = DEPTH_LEVELS if info["downsample"] else [100]
        depth_counts: dict[str, Any] = {}

        # Count 100% first
        if not force and prev_rec.get("depths", {}).get("100", {}).get("test_chr_primary_reads"):
            reads_100 = int(prev_rec["depths"]["100"]["test_chr_primary_reads"])
        else:
            reads_100 = count_primary_mapped(bam100, threads=threads)
        assert reads_100 > 0, f"Zero reads in {bam100}!"

        chr_frac = reads_100 / full_genome_reads if full_genome_reads > 0 else 0.0
        depth_counts["100"] = {
            "bam": str(bam100),
            "test_chr_primary_reads": reads_100,
            "actual_fraction": 1.0,
            "genome_equiv_primary_reads": full_genome_reads,
            "genome_equiv_reads_m": round(full_genome_reads / 1e6, 3),
            "file_size_mb": round(bam100.stat().st_size / (1024 * 1024), 2),
        }

        for d in depths_to_make:
            if d == 100:
                continue
            out_bam = bam_path_for(acc, d)
            out_bai = Path(str(out_bam) + ".bai")
            s_arg = SAMTOOLS_S_ARG[d]
            if force or not (out_bam.exists() and out_bai.exists()):
                print(f"[prep] Downsampling {acc} @ {d}% (-s {s_arg}) -> {out_bam}")
                tmp = out_bam.with_suffix(".tmp.bam")
                run_samtools(["view", "-@", str(threads), "-b", "-s", s_arg, "-o", str(tmp), str(bam100)])
                tmp.replace(out_bam)
                run_samtools(["index", "-@", str(threads), str(out_bam)])

            prev_d = prev_rec.get("depths", {}).get(str(d), {})
            if not force and prev_d.get("test_chr_primary_reads"):
                cnt = int(prev_d["test_chr_primary_reads"])
            else:
                cnt = count_primary_mapped(out_bam, threads=threads)
            assert cnt > 0, f"Zero reads in {out_bam} at {d}%!"
            actual_frac = cnt / reads_100
            gw_equiv = int(round(full_genome_reads * actual_frac))
            depth_counts[str(d)] = {
                "bam": str(out_bam),
                "samtools_s": s_arg,
                "test_chr_primary_reads": cnt,
                "actual_fraction": round(actual_frac, 6),
                "genome_equiv_primary_reads": gw_equiv,
                "genome_equiv_reads_m": round(gw_equiv / 1e6, 3),
                "file_size_mb": round(out_bam.stat().st_size / (1024 * 1024), 2),
            }

        bam_records[acc] = {
            "biosample": info["biosample"],
            "assay": info["assay"],
            "paired": info["paired"],
            "strand": info["strand"],
            "full_bam": str(full_bam),
            "full_genome_primary_reads": full_genome_reads,
            "test_chr_fraction": round(chr_frac, 5),
            "depths": depth_counts,
        }

    # Build cohort-level depth table
    cohort_depths: dict[str, Any] = {}
    for cid, cinfo in COHORTS.items():
        c_tab: dict[str, Any] = {}
        for d in DEPTH_LEVELS:
            tc_sum = sum(bam_records[a]["depths"][str(d)]["test_chr_primary_reads"] for a in cinfo["rna_accs"])
            gw_sum = sum(bam_records[a]["depths"][str(d)]["genome_equiv_primary_reads"] for a in cinfo["rna_accs"])
            c_tab[str(d)] = {
                "depth_pct": d,
                "rna_bams": [bam_records[a]["depths"][str(d)]["bam"] for a in cinfo["rna_accs"]],
                "nascent_bams": [bam_records[a]["depths"]["100"]["bam"] for a in cinfo["nascent_accs"]],
                "test_chr_primary_reads": tc_sum,
                "test_chr_reads_m": round(tc_sum / 1e6, 4),
                "genome_equiv_primary_reads": gw_sum,
                "genome_equiv_reads_m": round(gw_sum / 1e6, 3),
            }
        cohort_depths[cid] = c_tab

    manifest = {
        "seed": SEED,
        "test_chrs": TEST_CHRS,
        "depth_levels": DEPTH_LEVELS,
        "bams": bam_records,
        "cohorts": cohort_depths,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"[prep] Wrote {manifest_path}")
    for cid, ctab in cohort_depths.items():
        print(f"  Cohort {cid}:")
        for d in DEPTH_LEVELS:
            e = ctab[str(d)]
            print(
                f"    {d:3d}%: test_chr={e['test_chr_primary_reads']:>10,} ({e['test_chr_reads_m']:6.3f}M) "
                f"| genome_equiv={e['genome_equiv_reads_m']:7.2f}M"
            )
    return manifest


def run_locked_timed(
    cmd: list[str],
    meta_path: Path,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run cmd serialized under flock and timed with GNU `time -v` (when available)."""
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    gnu_time = rb._GNU_TIME_BIN
    timed_cmd = [gnu_time, "-v", *cmd] if gnu_time else list(cmd)
    locked_cmd = ["flock", str(CPU_LOCK), *timed_cmd] if shutil.which("flock") else timed_cmd
    print(f"[locked-run] {' '.join(cmd)}", flush=True)
    proc = subprocess.run(locked_cmd, capture_output=True, text=True)
    metrics = rb.parse_time_v(proc.stderr)
    record: dict[str, Any] = {
        "command": cmd,
        "locked_with": str(CPU_LOCK),
        "exit_code": proc.returncode,
        **metrics,
    }
    if extra_meta:
        record.update(extra_meta)
    meta_path.write_text(json.dumps(record, indent=2))
    log_path = meta_path.with_suffix(".log")
    log_path.write_text("=== STDOUT ===\n" + proc.stdout + "\n=== STDERR ===\n" + proc.stderr)
    if proc.returncode != 0:
        print(f"[warn] Non-zero exit (rc={proc.returncode}) for {' '.join(cmd)}", file=sys.stderr, flush=True)
    return record


def run_one_method(
    cohort_id: str,
    depth_pct: int,
    method: str,
    rna_bams: list[Path],
    nascent_bams: list[Path],
    strand_modes: list[str],
    threads: int,
    confluence_bin: Path,
    force: bool = False,
) -> dict[str, Any]:
    """Run a single assembler at (cohort_id, depth_pct) under CPU lock with graceful failure handling."""
    out_dir = RESULTS_DIR / cohort_id / f"d{depth_pct:03d}" / method
    out_dir.mkdir(parents=True, exist_ok=True)

    meta_file = (out_dir / "confluence.run_meta.json") if method.startswith("confluence") else (out_dir / "run_meta.json")
    if not force and meta_file.exists():
        prev = json.loads(meta_file.read_text())
        # Skip if already completed cleanly (or already recorded as completed with status)
        if prev.get("completed") or prev.get("exit_code") == 0:
            return prev

    # Exact bit-identical single-sample reuse for gm12878_polya_single (ENCFF709IUX = sample_0 of gm12878_test_chrs)
    if (
        not force
        and cohort_id == "gm12878_polya_single"
        and method in ("stringtie_default", "stringtie_total", "scallop2")
    ):
        src_dir = RESULTS_DIR / "gm12878_test_chrs" / f"d{depth_pct:03d}" / method
        src_gtf = src_dir / "sample_0.gtf"
        src_meta = src_dir / "sample_0.run_meta.json"
        if src_gtf.exists() and src_meta.exists():
            sm_rec = json.loads(src_meta.read_text())
            if sm_rec.get("exit_code", 1) == 0:
                out_gtf = out_dir / "assembly.gtf"
                shutil.copy2(src_gtf, out_gtf)
                reused = dict(sm_rec)
                reused["tool"] = method
                reused["out_gtf"] = str(out_gtf)
                reused["reused_from"] = str(src_gtf)
                reused["completed"] = True
                meta_file.write_text(json.dumps(reused, indent=2))
                print(f"[reuse-exact] {cohort_id} d{depth_pct}% {method} <- {src_gtf}", flush=True)
                return reused

    cohort_strand = strand_modes[0] if len(set(strand_modes)) == 1 else "unstranded"

    if method == "confluence_rna":
        prefix = out_dir / "confluence"
        cmd = [
            str(confluence_bin),
            "--rna", *[str(b) for b in rna_bams],
            "-o", str(prefix),
            "-t", str(threads),
            "-f", str(FASTA_GRCH38),
            "--write-candidates", f"{prefix}.candidates.gtf",
        ]
        res = run_locked_timed(cmd, meta_file, extra_meta={"tool": method, "completed": True})
        return res

    if method == "confluence_joint":
        prefix = out_dir / "confluence"
        cmd = [
            str(confluence_bin),
            "--rna", *[str(b) for b in rna_bams],
            "--nascent", *[str(b) for b in nascent_bams],
            "-o", str(prefix),
            "-t", str(threads),
            "-f", str(FASTA_GRCH38),
            "--write-candidates", f"{prefix}.candidates.gtf",
        ]
        res = run_locked_timed(cmd, meta_file, extra_meta={"tool": method, "completed": True})
        return res

    if method in ("stringtie_default", "stringtie_total"):
        mode = "total" if method == "stringtie_total" else "default"
        extra_flags = ["-N"] if mode == "total" else []

        def _sflags(sm: str) -> list[str]:
            if sm == "rf":
                return ["--rf"]
            if sm == "fr":
                return ["--fr"]
            return []

        out_gtf = out_dir / "assembly.gtf"
        if len(rna_bams) == 1:
            cmd = ["stringtie", str(rna_bams[0]), "-o", str(out_gtf), "-p", str(threads), *_sflags(strand_modes[0]), *extra_flags]
            return run_locked_timed(cmd, meta_file, extra_meta={"tool": method, "out_gtf": str(out_gtf), "completed": True})

        per_sample_gtfs: list[Path] = []
        total_wall = 0.0
        max_rss = 0
        any_fail = 0
        for idx, (bam, sm) in enumerate(zip(rna_bams, strand_modes)):
            s_gtf = out_dir / f"sample_{idx}.gtf"
            per_sample_gtfs.append(s_gtf)
            cmd = ["stringtie", str(bam), "-o", str(s_gtf), "-p", str(threads), *_sflags(sm), *extra_flags]
            r = run_locked_timed(cmd, out_dir / f"sample_{idx}.run_meta.json")
            total_wall += float(r.get("wall_sec") or 0.0)
            max_rss = max(max_rss, int(r.get("max_rss_kb") or 0))
            if r.get("exit_code", 0) != 0:
                any_fail = r["exit_code"]

        valid_gtfs = [g for g in per_sample_gtfs if g.exists() and g.stat().st_size > 0 and any(
            not ln.startswith("#") and ln.strip() for ln in g.read_text().splitlines()[:50]
        )]
        if not valid_gtfs:
            out_gtf.write_text(f"# {method}: no non-empty sample GTFs at depth {depth_pct}%\n")
            summary = {
                "tool": method,
                "wall_sec": round(total_wall, 3),
                "max_rss_kb": max_rss,
                "max_rss_mb": round(max_rss / 1024.0, 2),
                "exit_code": any_fail,
                "note": "empty_sample_gtfs",
                "out_gtf": str(out_gtf),
                "completed": True,
            }
            meta_file.write_text(json.dumps(summary, indent=2))
            return summary

        merge_cmd = ["stringtie", "--merge", "-o", str(out_gtf), "-p", str(threads), *[str(g) for g in valid_gtfs]]
        mr = run_locked_timed(merge_cmd, out_dir / "merge.run_meta.json")
        total_wall += float(mr.get("wall_sec") or 0.0)
        max_rss = max(max_rss, int(mr.get("max_rss_kb") or 0))
        summary = {
            "tool": method,
            "wall_sec": round(total_wall, 3),
            "max_rss_kb": max_rss,
            "max_rss_mb": round(max_rss / 1024.0, 2),
            "exit_code": mr.get("exit_code", 0),
            "out_gtf": str(out_gtf),
            "completed": True,
        }
        meta_file.write_text(json.dumps(summary, indent=2))
        return summary

    if method == "scallop2":
        def _lib_flag(sm: str) -> list[str]:
            lib_type = {"rf": "first", "fr": "second", "unstranded": "unstranded"}[sm]
            return ["--library_type", lib_type]

        out_gtf = out_dir / "assembly.gtf"
        if len(rna_bams) == 1:
            cmd = ["scallop2", "-i", str(rna_bams[0]), "-o", str(out_gtf), *_lib_flag(strand_modes[0])]
            return run_locked_timed(cmd, meta_file, extra_meta={"tool": method, "out_gtf": str(out_gtf), "completed": True})

        per_sample_gtfs = []
        total_wall = 0.0
        max_rss = 0
        for idx, (bam, sm) in enumerate(zip(rna_bams, strand_modes)):
            s_gtf = out_dir / f"sample_{idx}.gtf"
            per_sample_gtfs.append(s_gtf)
            cmd = ["scallop2", "-i", str(bam), "-o", str(s_gtf), *_lib_flag(sm)]
            r = run_locked_timed(cmd, out_dir / f"sample_{idx}.run_meta.json")
            total_wall += float(r.get("wall_sec") or 0.0)
            max_rss = max(max_rss, int(r.get("max_rss_kb") or 0))

        valid_gtfs = []
        skipped = []
        for idx, (bam, s_gtf) in enumerate(zip(rna_bams, per_sample_gtfs)):
            if s_gtf.exists() and s_gtf.stat().st_size > 0 and any(
                not ln.startswith("#") and ln.strip() for ln in s_gtf.read_text().splitlines()[:50]
            ):
                valid_gtfs.append(s_gtf)
            else:
                skipped.append(f"sample_{idx}:{bam.name}")

        if not valid_gtfs:
            out_gtf.write_text(f"# scallop2: no samples produced output at depth {depth_pct}%\n")
            summary = {
                "tool": method,
                "wall_sec": round(total_wall, 3),
                "max_rss_kb": max_rss,
                "max_rss_mb": round(max_rss / 1024.0, 2),
                "exit_code": 0,
                "skipped_samples": skipped,
                "note": "empty_sample_gtfs",
                "out_gtf": str(out_gtf),
                "completed": True,
            }
            meta_file.write_text(json.dumps(summary, indent=2))
            return summary

        merge_cmd = ["stringtie", "--merge", "-o", str(out_gtf), "-p", str(threads), *[str(g) for g in valid_gtfs]]
        mr = run_locked_timed(merge_cmd, out_dir / "merge.run_meta.json")
        total_wall += float(mr.get("wall_sec") or 0.0)
        max_rss = max(max_rss, int(mr.get("max_rss_kb") or 0))
        summary = {
            "tool": method,
            "wall_sec": round(total_wall, 3),
            "max_rss_kb": max_rss,
            "max_rss_mb": round(max_rss / 1024.0, 2),
            "exit_code": mr.get("exit_code", 0),
            "skipped_samples": skipped,
            "out_gtf": str(out_gtf),
            "completed": True,
        }
        meta_file.write_text(json.dumps(summary, indent=2))
        return summary

    if method == "psiclass":
        bam_list = out_dir / "bam_list.txt"
        bam_list.write_text("\n".join(str(b.resolve()) for b in rna_bams) + "\n")
        prefix = out_dir / "psiclass"
        cmd = ["psiclass", "--lb", str(bam_list), "-o", str(prefix), "-p", str(threads)]
        if cohort_strand in ("rf", "fr"):
            cmd.extend(["--stranded", cohort_strand])
        res = run_locked_timed(cmd, meta_file, extra_meta={"tool": method, "completed": True})
        vote_gtf = out_dir / "psiclass_vote.gtf"
        sample0_gtf = out_dir / "psiclass_sample_0.gtf"
        out_gtf = out_dir / "assembly.gtf"
        if vote_gtf.exists() and vote_gtf.stat().st_size > 0:
            shutil.copyfile(vote_gtf, out_gtf)
        elif len(rna_bams) == 1 and sample0_gtf.exists() and sample0_gtf.stat().st_size > 0:
            shutil.copyfile(sample0_gtf, out_gtf)
        elif not out_gtf.exists():
            out_gtf.write_text(f"# psiclass: empty/failed output (rc={res.get('exit_code')})\n")
        return res

    if method == "aletsch":
        indiv_dir = out_dir / "indiv_gtf"
        indiv_dir.mkdir(parents=True, exist_ok=True)
        bam_list = out_dir / "bam_list.txt"
        lines = []
        for b in rna_bams:
            rb_p = b.resolve()
            bai = Path(str(rb_p) + ".bai")
            lines.append(f"{rb_p} {bai}")
        bam_list.write_text("\n".join(lines) + "\n")
        out_gtf = out_dir / "assembly.gtf"
        cmd = [
            "aletsch",
            "-i", str(bam_list),
            "-o", str(out_gtf),
            "-d", str(indiv_dir),
            "-t", str(threads),
            "--output_single_exon_transcripts",
        ]
        res = run_locked_timed(cmd, meta_file, extra_meta={"tool": method, "completed": True})
        if not out_gtf.exists():
            out_gtf.write_text(f"# aletsch: empty/failed output (rc={res.get('exit_code')})\n")
        return res

    raise ValueError(f"Unknown method: {method}")


def stage_run(
    which: str,
    cohorts_filter: list[str] | None,
    depths_filter: list[int] | None,
    methods_filter: list[str] | None,
    threads: int,
    confluence_bin: Path,
    force: bool = False,
) -> None:
    manifest_path = DATA_DIR / "depth_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Run --stage prep first ({manifest_path} missing)")
    manifest = json.loads(manifest_path.read_text())

    if which in ("confluence", "all") and not confluence_bin.exists():
        raise FileNotFoundError(f"Confluence binary not found at {confluence_bin}")

    target_cohorts = cohorts_filter or list(COHORTS.keys())
    target_depths = depths_filter or DEPTH_LEVELS

    for cid in target_cohorts:
        cinfo = COHORTS[cid]
        allowed_methods = list(cinfo["methods"])
        if which == "baselines":
            allowed_methods = [m for m in allowed_methods if not m.startswith("confluence")]
        elif which == "confluence":
            allowed_methods = [m for m in allowed_methods if m.startswith("confluence")]
        if methods_filter:
            allowed_methods = [m for m in allowed_methods if m in set(methods_filter)]

        strand_modes = [BAM_SOURCES[a]["strand"] for a in cinfo["rna_accs"]]

        for d in target_depths:
            entry = manifest["cohorts"][cid][str(d)]
            rna_bams = [Path(p) for p in entry["rna_bams"]]
            nascent_bams = [Path(p) for p in entry["nascent_bams"]]
            for m in allowed_methods:
                print(f"\n=== [{cid}] depth={d}% method={m} ===", flush=True)
                run_one_method(
                    cohort_id=cid,
                    depth_pct=d,
                    method=m,
                    rna_bams=rna_bams,
                    nascent_bams=nascent_bams,
                    strand_modes=strand_modes,
                    threads=threads,
                    confluence_bin=confluence_bin,
                    force=force,
                )


def _eval_me_only_boundary(
    pred_txs: list[es.Transcript],
    tss_peaks: dict[tuple[str, str], tuple[list[int], list[int]]] | None,
    polya_peaks: dict[tuple[str, str], tuple[list[int], list[int]]] | None,
) -> dict[str, Any]:
    """Diagnostic ME-only TSS and TES precision (excludes single-exon transcripts)."""
    me_txs = [t for t in pred_txs if t.is_multi_exon]
    out: dict[str, Any] = {"me_n_eval": len(me_txs)}
    if me_txs and tss_peaks:
        t = es.eval_tss_precision(me_txs, tss_peaks)
        out["me_tss_pct_within_50bp"] = t.get("tss_pct_within_50bp")
        out["me_tss_median_dist_bp"] = t.get("tss_median_dist_bp")
    if me_txs and polya_peaks:
        p = es.eval_tes_precision(me_txs, polya_peaks)
        out["me_tes_pct_within_50bp"] = p.get("tes_pct_within_50bp")
        out["me_tes_median_dist_bp"] = p.get("tes_median_dist_bp")
        out["me_tes_readthrough_drag_pct"] = p.get("tes_readthrough_drag_pct")
    return out


def stage_eval(cohorts_filter: list[str] | None = None) -> pd.DataFrame:
    """Evaluate all runs with exact bench/eval_suite.py metrics and compute degradation statistics."""
    manifest_path = DATA_DIR / "depth_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    truth_dir = DATA_DIR / "truth"

    gencode_gtf = truth_dir / "gencode_v46.chr1_chr10_chrX.gtf"
    polya_bed = truth_dir / "polyasite_2.0.chr1_chr10_chrX.bed"

    print("[eval] Loading reference GENCODE v46 and PolyASite 2.0 on chr1,chr10,chrX ...", flush=True)
    ref_txs = es.parse_gtf_transcripts(gencode_gtf, chrs=TEST_CHR_SET)
    ref_bio_index = es.build_biotype_ref_index(ref_txs)
    polya_peaks = es.load_peak_intervals(polya_bed, chrs=TEST_CHR_SET, use_polyasite_rep=True)

    # Cache cohort-specific truth objects
    pb_cache: dict[str, tuple[Path, list[es.Transcript]]] = {}
    tss_cache: dict[str, dict[tuple[str, str], tuple[list[int], list[int]]]] = {}

    target_cohorts = cohorts_filter or list(COHORTS.keys())
    rows: list[dict[str, Any]] = []

    for cid in target_cohorts:
        cinfo = COHORTS[cid]
        pb_name = cinfo.get("pacbio_truth")
        if pb_name and pb_name not in pb_cache:
            pb_p = truth_dir / pb_name
            print(f"[eval] Loading PacBio truth {pb_p.name} ...", flush=True)
            pb_cache[pb_name] = (pb_p, es.parse_gtf_transcripts(pb_p, chrs=TEST_CHR_SET))
        tss_name = cinfo.get("tss_truth")
        if tss_name and tss_name not in tss_cache:
            tss_p = truth_dir / tss_name
            print(f"[eval] Loading TSS truth {tss_p.name} ...", flush=True)
            tss_cache[tss_name] = es.load_peak_intervals(tss_p, chrs=TEST_CHR_SET)

        pb_gtf, pb_txs = pb_cache[pb_name] if pb_name else (None, [])
        tss_peaks = tss_cache[tss_name] if tss_name else None

        for d in DEPTH_LEVELS:
            d_entry = manifest["cohorts"][cid][str(d)]
            for m in cinfo["methods"]:
                out_dir = RESULTS_DIR / cid / f"d{d:03d}" / m
                if m.startswith("confluence"):
                    gtf_path = out_dir / "confluence.gtf"
                    cand_path = out_dir / "confluence.candidates.gtf"
                    meta_path = out_dir / "confluence.run_meta.json"
                else:
                    gtf_path = out_dir / "assembly.gtf"
                    cand_path = gtf_path
                    meta_path = out_dir / "run_meta.json"

                if not meta_path.exists() and not gtf_path.exists():
                    print(f"[eval] Skipping missing {cid} d{d}% {m}", flush=True)
                    continue

                meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
                rc = int(meta.get("exit_code", 0))

                row: dict[str, Any] = {
                    "cohort": cid,
                    "cohort_label": cinfo["label"],
                    "depth_pct": d,
                    "test_chr_primary_reads": d_entry["test_chr_primary_reads"],
                    "test_chr_reads_m": d_entry["test_chr_reads_m"],
                    "genome_equiv_primary_reads": d_entry["genome_equiv_primary_reads"],
                    "genome_equiv_reads_m": d_entry["genome_equiv_reads_m"],
                    "method": m,
                    "gtf": _rel_path(gtf_path),
                    "exit_code": rc,
                    "wall_sec": meta.get("wall_sec"),
                    "max_rss_mb": meta.get("max_rss_mb"),
                }

                if rc != 0:
                    row["status"] = f"failed_rc_{rc}"
                    row["failure_note"] = meta.get("note") or f"Non-zero exit code {rc}"
                    for zcol in (
                        "base_sn", "base_pr", "base_f1",
                        "exon_sn", "exon_pr", "exon_f1",
                        "intron_sn", "intron_pr", "intron_f1",
                        "intron_chain_sn", "intron_chain_pr", "intron_chain_f1",
                        "transcript_sn", "transcript_pr", "transcript_f1",
                        "locus_sn", "locus_pr", "locus_f1",
                        "matching_intron_chains", "pred_total",
                        "pacbio_intron_chain_sn", "pacbio_intron_chain_pr", "pacbio_intron_chain_f1",
                        "pacbio_transcript_f1", "pacbio_matching_intron_chains",
                        "auc_pr", "se_n_pred", "se_sn", "se_pr", "se_f1",
                        "lncrna_sn", "lncrna_pr", "lncrna_f1", "pc_sn", "pc_pr", "pc_f1",
                        "multi_exon_total", "chimeric_fusion_count",
                    ):
                        row[zcol] = 0.0
                    rows.append(row)
                    print(f"[eval] {cid} d{d:3d}% {m:18s} FAILED (rc={rc})", flush=True)
                    continue

                pred_txs = es.parse_gtf_transcripts(gtf_path, chrs=TEST_CHR_SET) if gtf_path.exists() else []
                if not pred_txs:
                    row["status"] = "empty_gtf"
                    row["failure_note"] = meta.get("note") or "0 transcripts assembled"
                    row.update({
                        "base_sn": 0.0, "base_pr": 0.0, "base_f1": 0.0,
                        "exon_sn": 0.0, "exon_pr": 0.0, "exon_f1": 0.0,
                        "intron_sn": 0.0, "intron_pr": 0.0, "intron_f1": 0.0,
                        "intron_chain_sn": 0.0, "intron_chain_pr": 0.0, "intron_chain_f1": 0.0,
                        "transcript_sn": 0.0, "transcript_pr": 0.0, "transcript_f1": 0.0,
                        "locus_sn": 0.0, "locus_pr": 0.0, "locus_f1": 0.0,
                        "matching_intron_chains": 0, "pred_total": 0,
                        "pacbio_intron_chain_sn": 0.0, "pacbio_intron_chain_pr": 0.0, "pacbio_intron_chain_f1": 0.0,
                        "pacbio_transcript_f1": 0.0, "pacbio_matching_intron_chains": 0,
                        "auc_pr": 0.0,
                        "se_n_pred": 0, "se_sn": 0.0, "se_pr": 0.0, "se_f1": 0.0,
                        "lncrna_sn": 0.0, "lncrna_pr": 0.0, "lncrna_f1": 0.0,
                        "pc_sn": 0.0, "pc_pr": 0.0, "pc_f1": 0.0,
                        "multi_exon_total": 0, "chimeric_fusion_count": 0,
                    })
                    rows.append(row)
                    print(f"[eval] {cid} d{d:3d}% {m:18s} EMPTY (0 tx)", flush=True)
                    continue

                row["status"] = "ok"
                row["failure_note"] = meta.get("note") or ""

                # 1. GENCODE v46 gffcompare
                row.update(es.run_gffcompare(gtf_path, gencode_gtf, chrs=TEST_CHR_SET))

                # 2. PacBio Iso-Seq gffcompare
                if pb_gtf is not None and pb_txs:
                    pb_stats = es.run_gffcompare(gtf_path, pb_gtf, chrs=TEST_CHR_SET)
                    row.update({f"pacbio_{k}": v for k, v in pb_stats.items()})

                # 3. AUC-PR (confluence uses --write-candidates; SOTA uses scored assembly.gtf)
                pr_src = cand_path if (m.startswith("confluence") and cand_path.exists()) else gtf_path
                _, _, area = es.compute_pr_curve_from_scored_gtf(pr_src, ref_txs, chrs=TEST_CHR_SET)
                row["auc_pr"] = area

                # 4. TSS & TES boundary precision
                if tss_peaks:
                    row.update(es.eval_tss_precision(pred_txs, tss_peaks))
                row.update(es.eval_tes_precision(pred_txs, polya_peaks))
                row.update(_eval_me_only_boundary(pred_txs, tss_peaks, polya_peaks))

                # 5. Chimeric fusions
                row.update(es.eval_chimeric_fusion_rate(pred_txs, ref_txs))

                # Fill 0.0 explicitly when gffcompare omits Intron chain level (0 multi-exon transcripts)
                if row.get("multi_exon_total", 0) == 0:
                    for zc in (
                        "intron_sn", "intron_pr", "intron_f1",
                        "intron_chain_sn", "intron_chain_pr", "intron_chain_f1",
                        "matching_intron_chains",
                        "pacbio_intron_sn", "pacbio_intron_pr", "pacbio_intron_f1",
                        "pacbio_intron_chain_sn", "pacbio_intron_chain_pr", "pacbio_intron_chain_f1",
                        "pacbio_matching_intron_chains",
                    ):
                        if row.get(zc) is None:
                            row[zc] = 0.0
                    if not row.get("failure_note"):
                        row["failure_note"] = "0 multi-exon transcripts assembled (missing strand/XS support)"

                # 6. Biotype & Single-exon stratification
                bio_flat, _ = es.eval_biotype_stratified_detailed(pred_txs, ref_txs, ref_index=ref_bio_index)
                row.update(bio_flat)

                rows.append(row)
                print(
                    f"[eval] {cid:24s} d{d:3d}% {m:18s} "
                    f"IC-F1={row.get('intron_chain_f1', 0):5.2f} "
                    f"(Sn={row.get('intron_chain_sn', 0):4.1f}/Pr={row.get('intron_chain_pr', 0):4.1f}) "
                    f"PB={row.get('pacbio_intron_chain_f1', 0):5.2f} "
                    f"AUC={row.get('auc_pr', 0):.4f} "
                    f"lncF1={row.get('lncrna_f1', 0):4.2f} "
                    f"TSS={str(row.get('tss_pct_within_50bp', '-')):>5s} "
                    f"TES={str(row.get('tes_pct_within_50bp', '-')):>5s} "
                    f"n={row.get('pred_total', 0)} t={row.get('wall_sec')}",
                    flush=True,
                )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    csv_path = REPORTS_DIR / "depth_summary.csv"
    json_path = REPORTS_DIR / "depth_summary.json"
    df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(rows, indent=2))
    print(f"\n[eval] Wrote {csv_path} ({len(df)} rows) and {json_path}")

    # Compute degradation retention ratios, Confluence-vs-StringTie3 margins, and nascent rescue deltas
    analysis = compute_degradation_analysis(df)
    deg_path = REPORTS_DIR / "degradation_analysis.json"
    deg_path.write_text(json.dumps(analysis, indent=2))
    print(f"[eval] Wrote {deg_path}")
    return df


def _safe_float(v: Any) -> float | None:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def compute_degradation_analysis(df: pd.DataFrame) -> dict[str, Any]:
    """Compute retention % vs 100% depth, Confluence-vs-StringTie3 margins, and Joint-vs-RNA nascent rescue."""
    out: dict[str, Any] = {"retention": {}, "margins_vs_stringtie3": {}, "nascent_rescue": {}}
    if df.empty:
        return out

    key_metrics = [
        "intron_chain_f1",
        "pacbio_intron_chain_f1",
        "transcript_f1",
        "auc_pr",
        "lncrna_f1",
        "se_f1",
        "tss_pct_within_50bp",
        "me_tss_pct_within_50bp",
        "tes_pct_within_50bp",
        "me_tes_pct_within_50bp",
    ]

    for cid, cdf in df.groupby("cohort"):
        # 1. Retention ratios (% of 100% depth retained)
        ret_c: dict[str, Any] = {}
        for m, mdf in cdf.groupby("method"):
            by_d = {int(r["depth_pct"]): r for _, r in mdf.iterrows()}
            base_row = by_d.get(100)
            if base_row is None:
                continue
            ret_m: dict[str, Any] = {}
            for col in key_metrics:
                if col not in cdf.columns:
                    continue
                v100 = _safe_float(base_row.get(col))
                if v100 is None or v100 <= 0.0:
                    continue
                pts: dict[str, Any] = {"val_100pct": round(v100, 4)}
                for d in DEPTH_LEVELS:
                    if d not in by_d:
                        continue
                    vd = _safe_float(by_d[d].get(col))
                    if vd is not None:
                        pts[f"val_{d}pct"] = round(vd, 4)
                        pts[f"retain_{d}pct"] = round(100.0 * vd / v100, 2)
                ret_m[col] = pts
            ret_c[m] = ret_m
        out["retention"][cid] = ret_c

        # 2. Confluence (RNA & Joint) vs Best StringTie3 (max of default & total) margin across depths
        margin_c: list[dict[str, Any]] = []
        for d in DEPTH_LEVELS:
            ddf = cdf[cdf["depth_pct"] == d]
            if ddf.empty:
                continue
            by_m = {r["method"]: r for _, r in ddf.iterrows()}
            st_ic = [
                v for v in (
                    _safe_float(by_m.get("stringtie_default", {}).get("intron_chain_f1")),
                    _safe_float(by_m.get("stringtie_total", {}).get("intron_chain_f1")),
                ) if v is not None
            ]
            st_pb = [
                v for v in (
                    _safe_float(by_m.get("stringtie_default", {}).get("pacbio_intron_chain_f1")),
                    _safe_float(by_m.get("stringtie_total", {}).get("pacbio_intron_chain_f1")),
                ) if v is not None
            ]
            st_lnc = [
                v for v in (
                    _safe_float(by_m.get("stringtie_default", {}).get("lncrna_f1")),
                    _safe_float(by_m.get("stringtie_total", {}).get("lncrna_f1")),
                ) if v is not None
            ]
            st_best_ic = max(st_ic) if st_ic else None
            st_best_pb = max(st_pb) if st_pb else None
            st_best_lnc = max(st_lnc) if st_lnc else None

            rec: dict[str, Any] = {
                "depth_pct": d,
                "genome_equiv_reads_m": float(ddf["genome_equiv_reads_m"].iloc[0]),
                "test_chr_reads_m": float(ddf["test_chr_reads_m"].iloc[0]),
                "stringtie3_best_ic_f1": st_best_ic,
                "stringtie3_best_pb_f1": st_best_pb,
                "stringtie3_best_lnc_f1": st_best_lnc,
            }
            for cm in ("confluence_rna", "confluence_joint"):
                if cm not in by_m:
                    continue
                cic = _safe_float(by_m[cm].get("intron_chain_f1"))
                cpb = _safe_float(by_m[cm].get("pacbio_intron_chain_f1"))
                clnc = _safe_float(by_m[cm].get("lncrna_f1"))
                rec[f"{cm}_ic_f1"] = cic
                if cic is not None and st_best_ic is not None:
                    rec[f"{cm}_delta_ic_pts"] = round(cic - st_best_ic, 2)
                    rec[f"{cm}_rel_ic_pct"] = round(100.0 * (cic - st_best_ic) / st_best_ic, 2) if st_best_ic > 0 else None
                if cpb is not None and st_best_pb is not None:
                    rec[f"{cm}_delta_pb_pts"] = round(cpb - st_best_pb, 2)
                    rec[f"{cm}_rel_pb_pct"] = round(100.0 * (cpb - st_best_pb) / st_best_pb, 2) if st_best_pb > 0 else None
                if clnc is not None and st_best_lnc is not None:
                    rec[f"{cm}_delta_lnc_pts"] = round(clnc - st_best_lnc, 2)
            margin_c.append(rec)
        out["margins_vs_stringtie3"][cid] = margin_c

        # 3. Nascent Rescue: confluence_joint - confluence_rna across depth ladder
        if "confluence_joint" in set(cdf["method"]) and "confluence_rna" in set(cdf["method"]):
            rescue_list: list[dict[str, Any]] = []
            for d in DEPTH_LEVELS:
                ddf = cdf[cdf["depth_pct"] == d]
                by_m = {r["method"]: r for _, r in ddf.iterrows()}
                if "confluence_joint" not in by_m or "confluence_rna" not in by_m:
                    continue
                rj, rr = by_m["confluence_joint"], by_m["confluence_rna"]
                rrec: dict[str, Any] = {
                    "depth_pct": d,
                    "genome_equiv_reads_m": float(ddf["genome_equiv_reads_m"].iloc[0]),
                }
                for col in (
                    "intron_chain_f1", "intron_chain_sn", "intron_chain_pr",
                    "pacbio_intron_chain_f1", "transcript_f1", "auc_pr",
                    "tss_pct_within_50bp", "tss_median_dist_bp",
                    "me_tss_pct_within_50bp",
                    "tes_pct_within_50bp", "tes_readthrough_drag_pct",
                    "chimeric_fusion_rate_pct", "lncrna_f1", "se_f1",
                ):
                    vj = _safe_float(rj.get(col))
                    vr = _safe_float(rr.get(col))
                    if vj is not None and vr is not None:
                        rrec[f"rna_{col}"] = round(vr, 4)
                        rrec[f"joint_{col}"] = round(vj, 4)
                        rrec[f"delta_{col}"] = round(vj - vr, 4)
                rescue_list.append(rrec)
            out["nascent_rescue"][cid] = rescue_list

    return out


# ==============================================================================
# Publication-grade 4-panel figure (matching bench/plot_cross_cohort.py style)
# ==============================================================================

def _fmt_hu(v: float, decimals: int = 1, signed: bool = False) -> str:
    q = Decimal("1") if decimals <= 0 else Decimal(f"1e-{decimals}")
    d = Decimal(str(float(v))).quantize(q, rounding=ROUND_HALF_UP)
    if d == 0:
        d = Decimal("0").quantize(q)
    s = f"{d:.{decimals}f}"
    if signed and not s.startswith("-"):
        return f"+{s}"
    return s


def stage_reanalyze() -> pd.DataFrame:
    """Clean 0-multi-exon NaNs in existing depth_summary.{json,csv} and recompute degradation_analysis.json."""
    json_path = REPORTS_DIR / "depth_summary.json"
    csv_path = REPORTS_DIR / "depth_summary.csv"
    rows = json.loads(json_path.read_text())
    for row in rows:
        if row.get("multi_exon_total", 0) == 0 and row.get("status") == "ok":
            for zc in (
                "intron_sn", "intron_pr", "intron_f1",
                "intron_chain_sn", "intron_chain_pr", "intron_chain_f1",
                "matching_intron_chains",
                "pacbio_intron_sn", "pacbio_intron_pr", "pacbio_intron_f1",
                "pacbio_intron_chain_sn", "pacbio_intron_chain_pr", "pacbio_intron_chain_f1",
                "pacbio_matching_intron_chains",
            ):
                if row.get(zc) is None:
                    row[zc] = 0.0
            if not row.get("failure_note"):
                row["failure_note"] = "0 multi-exon transcripts assembled (missing strand/XS support)"
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(rows, indent=2))
    analysis = compute_degradation_analysis(df)
    deg_path = REPORTS_DIR / "degradation_analysis.json"
    deg_path.write_text(json.dumps(analysis, indent=2))
    print(f"[reanalyze] Updated {csv_path}, {json_path}, and {deg_path} ({len(df)} rows)")
    return df


def stage_plot() -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.gridspec as gridspec
    import matplotlib.lines as mlines
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker

    csv_path = REPORTS_DIR / "depth_summary.csv"
    df = pd.read_csv(csv_path)

    # Oceanic / arctic palette consistent with bench/plot_cross_cohort.py
    STYLE: dict[str, dict[str, Any]] = {
        "confluence_rna":    {"label": "Confluence (RNA)",            "color": "#0D4F8B", "ls": "-",  "lw": 2.35, "marker": "o", "ms": 6.0, "zorder": 8},
        "confluence_joint":  {"label": "Confluence (Joint +Nascent)", "color": "#1E88C9", "ls": "--", "lw": 2.25, "marker": "D", "ms": 5.4, "zorder": 9},
        "stringtie_default": {"label": "StringTie3",                  "color": "#169873", "ls": "-",  "lw": 1.75, "marker": "s", "ms": 4.8, "zorder": 6},
        "stringtie_total":   {"label": "StringTie3 (−N)",             "color": "#5CC29F", "ls": ":",  "lw": 1.65, "marker": "^", "ms": 4.8, "zorder": 5},
        "scallop2":          {"label": "Scallop2",                    "color": "#6F52B8", "ls": "-",  "lw": 1.65, "marker": "v", "ms": 4.8, "zorder": 4},
        "psiclass":          {"label": "PsiCLASS",                    "color": "#6E7F91", "ls": "-",  "lw": 1.55, "marker": "P", "ms": 4.8, "zorder": 3},
        "aletsch":           {"label": "Aletsch",                     "color": "#A63A79", "ls": "-",  "lw": 1.65, "marker": "X", "ms": 4.8, "zorder": 4},
    }

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Helvetica Neue", "Nimbus Sans", "Arial", "Liberation Sans", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "font.size": 9.3,
        "axes.titlesize": 10.4,
        "axes.titleweight": "semibold",
        "axes.labelsize": 9.1,
        "axes.edgecolor": "#2D3748",
        "axes.linewidth": 0.85,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.4,
        "xtick.color": "#2D3748",
        "ytick.color": "#2D3748",
        "text.color": "#1A202C",
        "legend.fontsize": 8.4,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.14,
        "figure.dpi": 150,
    })

    fig = plt.figure(figsize=(14.0, 10.6))
    outer = gridspec.GridSpec(2, 2, figure=fig, hspace=0.34, wspace=0.25, height_ratios=[1.0, 1.08])
    ax_a = fig.add_subplot(outer[0, 0])
    ax_b = fig.add_subplot(outer[0, 1])
    ax_c = fig.add_subplot(outer[1, 0])
    inner_d = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1, 1], hspace=0.14)
    ax_d1 = fig.add_subplot(inner_d[0, 0])
    ax_d2 = fig.add_subplot(inner_d[1, 0], sharex=ax_d1)

    def _panel_tag(ax, tag: str, x: float = -0.11, y: float = 1.05) -> None:
        ax.text(x, y, tag, transform=ax.transAxes, fontsize=13.0, fontweight="bold", color="#1A202C", va="bottom", ha="left")

    def _format_depth_xaxis(ax, sub_df: pd.DataFrame, xlabel: str | None, show_ticklabels: bool = True) -> tuple[float, float]:
        ax.set_xscale("log")
        d_map = (
            sub_df[["depth_pct", "genome_equiv_reads_m"]]
            .drop_duplicates()
            .sort_values("depth_pct")
        )
        xs = d_map["genome_equiv_reads_m"].to_numpy(dtype=float)
        ds = d_map["depth_pct"].to_numpy(dtype=int)
        ax.set_xticks(xs)
        if show_ticklabels:
            ax.set_xticklabels([f"{x:.0f}M\n({d}%)" if x >= 10 else f"{x:.1f}M\n({d}%)" for x, d in zip(xs, ds)], fontsize=7.6)
        else:
            ax.tick_params(axis="x", labelbottom=False)
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        xlo, xhi = xs.min() * 0.76, xs.max() * 1.30
        ax.set_xlim(xlo, xhi)
        if xlabel:
            ax.set_xlabel(xlabel, labelpad=5)
        ax.grid(True, which="major", linestyle="--", color="#CBD5E0", linewidth=0.6, alpha=0.78)
        ax.set_axisbelow(True)
        return xlo, xhi

    # ------------------------------------------------------------------
    # Panel a: GM12878 (N=2) GENCODE v46 Intron-Chain F1 vs Depth
    # ------------------------------------------------------------------
    gm = df[df["cohort"] == "gm12878_test_chrs"].copy()
    xlo_a, xhi_a = _format_depth_xaxis(ax_a, gm, "Genome-Wide Equivalent Mapped Reads (Subsampling %)")
    # Subtle light shading for <10M ultra-shallow starvation regime
    ax_a.axvspan(xlo_a, 10.0, color="#EDF2F7", alpha=0.62, zorder=0, lw=0)
    ax_a.text(
        4.3, 18.2, "<10M reads\n(starvation)", ha="center", va="top",
        fontsize=7.1, color="#718096", style="italic", zorder=2,
    )

    for m in ["psiclass", "scallop2", "aletsch", "stringtie_total", "stringtie_default", "confluence_rna", "confluence_joint"]:
        sub = gm[gm["method"] == m].sort_values("genome_equiv_reads_m")
        if sub.empty:
            continue
        st = STYLE[m]
        ax_a.plot(
            sub["genome_equiv_reads_m"], sub["intron_chain_f1"],
            color=st["color"], ls=st["ls"], lw=st["lw"],
            marker=st["marker"], markersize=st["ms"],
            markeredgecolor="white", markeredgewidth=0.45,
            zorder=st["zorder"],
        )

    # 4x sequencing-depth efficiency reference line: StringTie3 (-N) @ 100% (12.84%) vs Confluence Joint @ 25% (13.29%)
    gm_100 = gm[gm["depth_pct"] == 100].set_index("method")
    gm_025 = gm[gm["depth_pct"] == 25].set_index("method")
    st100 = float(gm_100.loc["stringtie_total", "intron_chain_f1"])
    cj25 = float(gm_025.loc["confluence_joint", "intron_chain_f1"])
    x25 = float(gm_025.loc["confluence_joint", "genome_equiv_reads_m"])
    x100 = float(gm_100.loc["stringtie_total", "genome_equiv_reads_m"])
    ax_a.plot([x25, x100], [st100, st100], color="#169873", ls=":", lw=1.15, alpha=0.85, zorder=2)
    ax_a.annotate(
        f"4× read efficiency:\nConfluence @ 25% ({_fmt_hu(cj25, 1)}%)\n> StringTie3 @ 100% ({_fmt_hu(st100, 1)}%)",
        xy=(x25, cj25),
        xytext=(13.5, 15.6),
        fontsize=7.3, fontweight="semibold", color="#0D4F8B",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F0F7FC", edgecolor="#90CDF4", lw=0.75),
        arrowprops=dict(arrowstyle="-|>", color="#0D4F8B", lw=1.0, connectionstyle="arc3,rad=-0.16"),
        zorder=11,
    )
    # Direct right-edge end-labels at 100% depth for top 2 curves
    cj100 = float(gm_100.loc["confluence_joint", "intron_chain_f1"])
    ax_a.text(x100 * 1.07, cj100 + 0.15, f"{_fmt_hu(cj100, 1)}%", fontsize=7.6, fontweight="bold", color="#0D4F8B", va="center", ha="left")
    ax_a.text(x100 * 1.07, st100, f"{_fmt_hu(st100, 1)}%", fontsize=7.4, fontweight="semibold", color="#169873", va="center", ha="left")

    ax_a.set_ylabel("GENCODE v46 Intron-Chain F1 (%)")
    ax_a.set_ylim(0.0, 19.2)
    ax_a.set_title("GM12878 (PolyA+ & Total, N=2) — Isoform Assembly vs. Depth", pad=9)
    _panel_tag(ax_a, "a")

    # ------------------------------------------------------------------
    # Panel b: Pure Total RNA (N=3) GENCODE IC-F1 + PacBio Iso-Seq Inset
    # ------------------------------------------------------------------
    pt = df[df["cohort"] == "pure_total_rna_test_chrs"].copy()
    xlo_b, xhi_b = _format_depth_xaxis(ax_b, pt, "Genome-Wide Equivalent Mapped Reads (Subsampling %)")
    ax_b.axvspan(xlo_b, 10.0, color="#EDF2F7", alpha=0.62, zorder=0, lw=0)

    for m in ["psiclass", "scallop2", "aletsch", "stringtie_total", "stringtie_default", "confluence_rna"]:
        sub = pt[pt["method"] == m].sort_values("genome_equiv_reads_m")
        if sub.empty:
            continue
        st = STYLE[m]
        ax_b.plot(
            sub["genome_equiv_reads_m"], sub["intron_chain_f1"],
            color=st["color"], ls=st["ls"], lw=st["lw"],
            marker=st["marker"], markersize=st["ms"],
            markeredgecolor="white", markeredgewidth=0.45,
            zorder=st["zorder"],
        )

    pt_100 = pt[pt["depth_pct"] == 100].set_index("method")
    pt_c100 = float(pt_100.loc["confluence_rna", "intron_chain_f1"])
    pt_s100 = float(pt_100.loc["stringtie_total", "intron_chain_f1"])
    pt_x100 = float(pt_100.loc["confluence_rna", "genome_equiv_reads_m"])
    ax_b.text(pt_x100 * 1.07, pt_c100, f"{_fmt_hu(pt_c100, 1)}%", fontsize=7.6, fontweight="bold", color="#0D4F8B", va="center", ha="left")
    ax_b.text(pt_x100 * 1.07, pt_s100, f"{_fmt_hu(pt_s100, 1)}%", fontsize=7.4, fontweight="semibold", color="#169873", va="center", ha="left")

    ax_b.set_ylabel("GENCODE v46 Intron-Chain F1 (%)")
    ax_b.set_ylim(0.0, 23.2)
    ax_b.set_title("Pure Total RNA (N=3, rRNA-Depleted) — GENCODE & PacBio F1", pad=9)
    _panel_tag(ax_b, "b")

    # Clean upper-left inset: Matched PacBio Iso-Seq IC-F1 (1% -> 100%) — strictly clear of main curves
    ins = ax_b.inset_axes([0.08, 0.625, 0.37, 0.335])
    ins.set_xscale("log")
    for m in ["scallop2", "aletsch", "stringtie_total", "confluence_rna"]:
        sub = pt[pt["method"] == m].sort_values("genome_equiv_reads_m")
        st = STYLE[m]
        ins.plot(
            sub["genome_equiv_reads_m"], sub["pacbio_intron_chain_f1"],
            color=st["color"], ls="-" if m != "stringtie_total" else ":",
            lw=1.65 if m == "confluence_rna" else 1.25,
            marker=st["marker"], markersize=3.2,
            markeredgecolor="white", markeredgewidth=0.3,
            zorder=st["zorder"],
        )
    ins.set_title("Matched PacBio Iso-Seq IC-F1 (%)", fontsize=7.3, fontweight="semibold", color="#1A202C", pad=3)
    ins.set_xticks([4, 20, 100, 400])
    ins.set_xticklabels(["4M", "20M", "100M", "400M"], fontsize=6.4)
    ins.xaxis.set_minor_locator(mticker.NullLocator())
    ins.set_yticks([0, 5, 10, 15])
    ins.tick_params(axis="y", labelsize=6.6)
    ins.set_ylim(0, 16.5)
    ins.grid(True, linestyle="--", color="#E2E8F0", lw=0.5, alpha=0.85)
    ins.set_facecolor("#FAFDFE")
    for sp in ("top", "right"):
        ins.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ins.spines[sp].set_color("#A0AEC0")
        ins.spines[sp].set_linewidth(0.7)

    # ------------------------------------------------------------------
    # Panel c: Intron-Chain Precision vs Sensitivity Pareto Trajectory (GM12878)
    # ------------------------------------------------------------------
    # Light iso-F1 contours in background with collision-free labels
    sn_grid = np.linspace(0.6, 12.2, 300)
    iso_specs = [
        (5.0, 3.25),
        (10.0, 6.65),
        (15.0, 10.60),
    ]
    for f1_iso, lbl_sn in iso_specs:
        pr_iso = (f1_iso * sn_grid) / np.maximum(2.0 * sn_grid - f1_iso, 1e-6)
        mask = (2.0 * sn_grid > f1_iso) & (pr_iso <= 57.5) & (pr_iso >= 10.0)
        if np.any(mask):
            ax_c.plot(sn_grid[mask], pr_iso[mask], color="#E2E8F0", ls="--", lw=0.85, zorder=1)
            y_lbl = (f1_iso * lbl_sn) / (2.0 * lbl_sn - f1_iso)
            if 10.5 <= y_lbl <= 55.5:
                ax_c.text(
                    lbl_sn + 0.12, y_lbl + 0.6, f"F1={int(f1_iso)}%",
                    fontsize=6.9, color="#A0AEC0", va="bottom", ha="left", zorder=2,
                )

    for m in ["psiclass", "scallop2", "aletsch", "stringtie_default", "confluence_rna", "confluence_joint"]:
        sub = gm[gm["method"] == m].sort_values("depth_pct")  # 1% -> 100%
        if sub.empty:
            continue
        st = STYLE[m]
        sns = sub["intron_chain_sn"].to_numpy(dtype=float)
        prs = sub["intron_chain_pr"].to_numpy(dtype=float)
        ax_c.plot(
            sns, prs, color=st["color"], ls=st["ls"], lw=st["lw"], zorder=st["zorder"], alpha=0.92,
        )
        sizes = np.linspace(18, 56, len(sns))
        ax_c.scatter(
            sns, prs, s=sizes, color=st["color"], marker=st["marker"],
            edgecolors="white", linewidths=0.45, zorder=st["zorder"] + 1,
        )

    # Collision-free endpoint annotations on Confluence Joint, StringTie3, and Aletsch
    sub_cj = gm[gm["method"] == "confluence_joint"].set_index("depth_pct")
    sub_st = gm[gm["method"] == "stringtie_default"].set_index("depth_pct")
    sub_al = gm[gm["method"] == "aletsch"].set_index("depth_pct")
    ax_c.annotate("100%", xy=(sub_cj.loc[100, "intron_chain_sn"], sub_cj.loc[100, "intron_chain_pr"]),
                  xytext=(sub_cj.loc[100, "intron_chain_sn"] + 0.32, sub_cj.loc[100, "intron_chain_pr"] + 3.8),
                  fontsize=7.3, fontweight="bold", color="#0D4F8B",
                  arrowprops=dict(arrowstyle="-", color="#0D4F8B", lw=0.75))
    ax_c.annotate("10%", xy=(sub_cj.loc[10, "intron_chain_sn"], sub_cj.loc[10, "intron_chain_pr"]),
                  xytext=(sub_cj.loc[10, "intron_chain_sn"] + 1.35, sub_cj.loc[10, "intron_chain_pr"] + 4.4),
                  fontsize=7.2, fontweight="semibold", color="#1E88C9",
                  arrowprops=dict(arrowstyle="-", color="#1E88C9", lw=0.75))
    cj1_pr = float(sub_cj.loc[1, "intron_chain_pr"])
    cj1_f1 = float(sub_cj.loc[1, "intron_chain_f1"])
    st1_pr = float(sub_st.loc[1, "intron_chain_pr"])
    st1_f1 = float(sub_st.loc[1, "intron_chain_f1"])
    ax_c.annotate(f"1%\n(F1 {_fmt_hu(cj1_f1, 1)}%, Pr {_fmt_hu(cj1_pr, 1)}%)",
                  xy=(sub_cj.loc[1, "intron_chain_sn"], cj1_pr),
                  xytext=(sub_cj.loc[1, "intron_chain_sn"] + 1.15, cj1_pr - 6.8),
                  fontsize=7.0, fontweight="semibold", color="#1E88C9", ha="left",
                  arrowprops=dict(arrowstyle="-|>", color="#1E88C9", lw=0.8))
    ax_c.annotate(f"ST3 1%\n(F1 {_fmt_hu(st1_f1, 1)}%, Pr {_fmt_hu(st1_pr, 1)}%)",
                  xy=(sub_st.loc[1, "intron_chain_sn"], st1_pr),
                  xytext=(0.72, 12.2),
                  fontsize=6.9, color="#169873", ha="left",
                  arrowprops=dict(arrowstyle="-|>", color="#169873", lw=0.8))
    ax_c.annotate("Aletsch 100%\n(152k tx)", xy=(sub_al.loc[100, "intron_chain_sn"], sub_al.loc[100, "intron_chain_pr"]),
                  xytext=(9.05, 26.8),
                  fontsize=6.9, color="#A63A79", ha="center", va="bottom",
                  arrowprops=dict(arrowstyle="-|>", color="#A63A79", lw=0.7))

    # Compact lncRNA F1 & Single-Sample N=1 callout box in lower-right whitespace
    sp = df[df["cohort"] == "gm12878_polya_single"]
    sp100 = sp[sp["depth_pct"] == 100].set_index("method")
    sp10 = sp[sp["depth_pct"] == 10].set_index("method")
    ax_c.text(
        0.975, 0.04,
        f"GM12878 lncRNA F1 (Joint vs ST3):\n"
        f"  100%: {_fmt_hu(gm_100.loc['confluence_joint', 'lncrna_f1'], 1)}% vs {_fmt_hu(gm_100.loc['stringtie_default', 'lncrna_f1'], 1)}% | "
        f"25%: {_fmt_hu(gm_025.loc['confluence_joint', 'lncrna_f1'], 1)}% vs {_fmt_hu(gm_025.loc['stringtie_default', 'lncrna_f1'], 1)}%\n"
        f"Single-Sample PolyA+ (N=1) IC-F1:\n"
        f"  100%: {_fmt_hu(sp100.loc['confluence_joint', 'intron_chain_f1'], 1)}% vs {_fmt_hu(sp100.loc['stringtie_default', 'intron_chain_f1'], 1)}% ST3 | "
        f"10%: {_fmt_hu(sp10.loc['confluence_rna', 'intron_chain_f1'], 1)}% vs {_fmt_hu(sp10.loc['stringtie_default', 'intron_chain_f1'], 1)}%",
        transform=ax_c.transAxes, va="bottom", ha="right", fontsize=7.0,
        color="#1A202C",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F7FAFC", edgecolor="#CBD5E0", lw=0.75),
        zorder=11,
    )

    ax_c.set_xlim(0.5, 11.9)
    ax_c.set_ylim(10.0, 57.5)
    ax_c.set_xlabel("GENCODE v46 Intron-Chain Sensitivity (%) — 1% → 100% Depth")
    ax_c.set_ylabel("GENCODE v46 Intron-Chain Precision (%)")
    ax_c.set_title("Precision–Sensitivity Trajectory Across Depth (GM12878)", pad=9)
    ax_c.grid(True, linestyle="--", color="#EDF2F7", linewidth=0.6, alpha=0.85)
    ax_c.set_axisbelow(True)
    _panel_tag(ax_c, "c")

    # ------------------------------------------------------------------
    # Panel d (top & bottom): Multi-Exon 5' TSS Nascent Rescue & 3' TES Stability
    # ------------------------------------------------------------------
    xlo_d, xhi_d = _format_depth_xaxis(ax_d1, gm, xlabel=None, show_ticklabels=False)
    _format_depth_xaxis(ax_d2, gm, xlabel="Genome-Wide Equivalent Mapped Reads (Subsampling %)", show_ticklabels=True)
    ax_d1.axvspan(xlo_d, 10.0, color="#EDF2F7", alpha=0.55, zorder=0, lw=0)
    ax_d2.axvspan(xlo_d, 10.0, color="#EDF2F7", alpha=0.55, zorder=0, lw=0)

    boundary_methods = ["psiclass", "scallop2", "aletsch", "stringtie_default", "confluence_rna", "confluence_joint"]
    for m in boundary_methods:
        sub = gm[gm["method"] == m].sort_values("genome_equiv_reads_m")
        st = STYLE[m]
        ax_d1.plot(
            sub["genome_equiv_reads_m"], sub["me_tss_pct_within_50bp"],
            color=st["color"], ls=st["ls"], lw=st["lw"],
            marker=st["marker"], markersize=st["ms"] * 0.88,
            markeredgecolor="white", markeredgewidth=0.4,
            zorder=st["zorder"],
        )
        ax_d2.plot(
            sub["genome_equiv_reads_m"], sub["me_tes_pct_within_50bp"],
            color=st["color"], ls=st["ls"], lw=st["lw"],
            marker=st["marker"], markersize=st["ms"] * 0.88,
            markeredgecolor="white", markeredgewidth=0.4,
            zorder=st["zorder"],
        )

    # Shaded Nascent Pol II Rescue band on Panel d1
    sub_j = gm[gm["method"] == "confluence_joint"].sort_values("genome_equiv_reads_m")
    sub_r = gm[gm["method"] == "confluence_rna"].sort_values("genome_equiv_reads_m")
    ax_d1.fill_between(
        sub_j["genome_equiv_reads_m"].to_numpy(dtype=float),
        sub_r["me_tss_pct_within_50bp"].to_numpy(dtype=float),
        sub_j["me_tss_pct_within_50bp"].to_numpy(dtype=float),
        color="#1E88C9", alpha=0.18, zorder=2,
    )
    # Dynamic rescue callout inside Panel d1 (generous headroom above 58.8%)
    me_tss_deltas = (
        sub_j["me_tss_pct_within_50bp"].to_numpy(dtype=float)
        - sub_r["me_tss_pct_within_50bp"].to_numpy(dtype=float)
    )
    all_tss_deltas = (
        sub_j["tss_pct_within_50bp"].to_numpy(dtype=float)
        - sub_r["tss_pct_within_50bp"].to_numpy(dtype=float)
    )
    gm_001 = gm[gm["depth_pct"] == 1].set_index("method")
    d1_j1 = float(gm_001.loc["confluence_joint", "me_tss_pct_within_50bp"])
    d1_s1 = float(gm_001.loc["stringtie_default", "me_tss_pct_within_50bp"])
    d1_r1 = float(gm_001.loc["confluence_rna", "me_tss_pct_within_50bp"])
    d1_delta_s1 = d1_j1 - d1_s1
    ax_d1.text(
        0.025, 0.96,
        f"Nascent 5′ TSS rescue (Joint − RNA): +{_fmt_hu(float(me_tss_deltas.min()), 1)} to +{_fmt_hu(float(me_tss_deltas.max()), 1)} pp\n"
        f"@ 1% depth (2.8M): {_fmt_hu(d1_j1, 1)}% Joint vs {_fmt_hu(d1_r1, 1)}% RNA / {_fmt_hu(d1_s1, 1)}% ST3 ({d1_delta_s1:+.1f} pp)",
        transform=ax_d1.transAxes, va="top", ha="left", fontsize=6.9,
        color="#0D4F8B", fontweight="semibold",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F0F7FC", edgecolor="#90CDF4", lw=0.7),
        zorder=11,
    )
    # Direct right-edge values for Panel d1
    d1_j100 = float(gm_100.loc["confluence_joint", "me_tss_pct_within_50bp"])
    d1_r100 = float(gm_100.loc["confluence_rna", "me_tss_pct_within_50bp"])
    ax_d1.text(x100 * 1.07, d1_j100 + 0.5, f"{_fmt_hu(d1_j100, 1)}%", fontsize=7.2, fontweight="bold", color="#1E88C9", va="center", ha="left")
    ax_d1.text(x100 * 1.07, d1_r100, f"{_fmt_hu(d1_r100, 1)}%", fontsize=7.1, fontweight="semibold", color="#0D4F8B", va="center", ha="left")

    # Dynamic 3' TES retention callout inside Panel d2
    d2_r100 = float(gm_100.loc["confluence_rna", "me_tes_pct_within_50bp"])
    d2_s100 = float(gm_100.loc["stringtie_default", "me_tes_pct_within_50bp"])
    d2_r25 = float(gm_025.loc["confluence_rna", "me_tes_pct_within_50bp"])
    d2_s25 = float(gm_025.loc["stringtie_default", "me_tes_pct_within_50bp"])
    d2_r1 = float(gm_001.loc["confluence_rna", "me_tes_pct_within_50bp"])
    d2_s1 = float(gm_001.loc["stringtie_default", "me_tes_pct_within_50bp"])
    ax_d2.text(
        0.025, 0.96,
        f"ME 3′ TES ±50 bp (RNA): {_fmt_hu(d2_r100, 1)}% (100%) → {_fmt_hu(d2_r25, 1)}% (25%) → {_fmt_hu(d2_r1, 1)}% (1%)\n"
        f"Beats StringTie3 at 7/7 depths (+{_fmt_hu(d2_r100 - d2_s100, 1)} pp @ 100%, +{_fmt_hu(d2_r25 - d2_s25, 1)} pp @ 25%, +{_fmt_hu(d2_r1 - d2_s1, 1)} pp @ 1%)",
        transform=ax_d2.transAxes, va="top", ha="left", fontsize=6.8,
        color="#0D4F8B", fontweight="semibold",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F0F7FC", edgecolor="#90CDF4", lw=0.7),
        zorder=11,
    )
    ax_d2.text(x100 * 1.07, d2_r100 + 0.5, f"{_fmt_hu(d2_r100, 1)}%", fontsize=7.2, fontweight="bold", color="#0D4F8B", va="center", ha="left")
    ax_d2.text(x100 * 1.07, d2_s100, f"{_fmt_hu(d2_s100, 1)}%", fontsize=7.1, fontweight="semibold", color="#169873", va="center", ha="left")

    ax_d1.set_ylabel("ME 5′ TSS ±50 bp (%)")
    ax_d1.set_ylim(14.0, 77.0)
    ax_d1.set_yticks([20, 35, 50, 65])
    ax_d1.set_title("5′ TSS Nascent Rescue & 3′ Cleavage TES Stability (GM12878)", pad=9)

    ax_d2.set_ylabel("ME 3′ TES ±50 bp (%)")
    ax_d2.set_ylim(16.0, 86.0)
    ax_d2.set_yticks([20, 40, 60, 80])
    _panel_tag(ax_d1, "d", x=-0.11, y=1.10)

    # Shared figure title & legend
    fig.suptitle(
        "Sequencing Depth Downsampling Benchmark (100% → 1%) vs. State-of-the-Art Assemblers",
        fontsize=12.6, fontweight="bold", y=0.985,
    )
    legend_handles = [
        mlines.Line2D(
            [], [], color=STYLE[m]["color"], ls=STYLE[m]["ls"], lw=STYLE[m]["lw"],
            marker=STYLE[m]["marker"], markersize=STYLE[m]["ms"],
            markeredgecolor="white", markeredgewidth=0.45, label=STYLE[m]["label"],
        )
        for m in ("confluence_rna", "confluence_joint", "stringtie_default", "stringtie_total", "scallop2", "psiclass", "aletsch")
    ]
    fig.legend(
        handles=legend_handles,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.51, 0.952),
        ncol=4,
        fontsize=8.5,
        columnspacing=1.5,
        handlelength=2.2,
    )
    fig.text(
        0.51, 0.005,
        "Strictly held-out human chromosomes (chr1, chr10, chrX) deterministically downsampled via samtools view -s 42.<frac> (paired-end mates preserved).\n"
        f"Confluence Joint retains fixed GRO-cap nascent signal while RNA-seq drops 100% → 1%. Panel d shows multi-exon (ME) boundary precision (all-tx TSS rescue: +{_fmt_hu(float(all_tss_deltas.min()), 1)} to +{_fmt_hu(float(all_tss_deltas.max()), 1)} pp).",
        ha="center", va="top", fontsize=7.6, color="#718096", style="italic",
    )

    for ax in fig.get_axes():
        for sp in ax.spines.values():
            sp.set_zorder(10)

    fig.subplots_adjust(left=0.065, right=0.975, top=0.875, bottom=0.08)

    written: list[Path] = []
    for ext in ("png", "pdf"):
        out_p = FIG_STEM.with_suffix(f".{ext}")
        fig.savefig(out_p, dpi=300, bbox_inches="tight", pad_inches=0.14)
        written.append(out_p)
        print(f"[plot] Wrote {out_p}")
    plt.close(fig)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description="Sequencing depth downsampling benchmark (100% -> 1%).")
    parser.add_argument(
        "--stage",
        choices=["prep", "baselines", "confluence", "all_run", "eval", "reanalyze", "plot", "full"],
        required=True,
    )
    parser.add_argument("--cohorts", nargs="*", default=None, choices=list(COHORTS.keys()))
    parser.add_argument("--depths", nargs="*", type=int, default=None)
    parser.add_argument("--methods", nargs="*", default=None)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--prep-threads", type=int, default=4)
    parser.add_argument("--confluence-bin", type=Path, default=DEFAULT_CONFLUENCE_BIN)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.stage in ("prep", "full"):
        stage_prep(threads=args.prep_threads, force=args.force)
    if args.stage == "baselines":
        stage_run("baselines", args.cohorts, args.depths, args.methods, args.threads, args.confluence_bin, force=args.force)
    elif args.stage == "confluence":
        stage_run("confluence", args.cohorts, args.depths, args.methods, args.threads, args.confluence_bin, force=args.force)
    elif args.stage in ("all_run", "full"):
        stage_run("all", args.cohorts, args.depths, args.methods, args.threads, args.confluence_bin, force=args.force)
    if args.stage in ("eval", "full"):
        stage_eval(cohorts_filter=args.cohorts)
    if args.stage == "reanalyze":
        stage_reanalyze()
    if args.stage in ("plot", "full"):
        stage_plot()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
