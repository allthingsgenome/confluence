#!/usr/bin/env python3
"""
bench/run_baselines.py — Reproducibly run confluence and all SOTA RNA/nascent baselines under /usr/bin/time -v.

Supports:
  - confluence (RNA-only, joint RNA+nascent, nascent-only; -f, -G, --write-candidates)
  - stringtie 3.0.3 (default, -N total RNA, -G guided, --merge for cohorts, -c sweep for PR curves)
  - scallop2 1.1.2 (single-sample + stringtie --merge for cohorts, coverage sweep for PR curves)
  - aletsch 1.1.3 (cohort meta-assembly default + unfiltered sweep for fair AUC-PR)
  - psiclass 1.0.3 (cohort meta-assembly + --vd sweep for AUC-PR)
  - homer 5.1 (findPeaks -style groseq -> GTF2, from $PATH or $CONFLUENCE_APPTAINER_DIR/homer_5.1.sif)
  - bioconductor-grohmm 1.44.0 (bench/run_grohmm.R)
  - Clean chromosome-splitting helper (e.g., --chrs chr1,chr10,chrX) for strict anti-leakage evaluation
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import pysam

APPTAINER_DIR = Path(os.environ["CONFLUENCE_APPTAINER_DIR"]) if os.environ.get("CONFLUENCE_APPTAINER_DIR") else None
SAMTOOLS_SIF = APPTAINER_DIR / "samtools_1.25.sif" if APPTAINER_DIR else None
HOMER_SIF = APPTAINER_DIR / "homer_5.1.sif" if APPTAINER_DIR else None
GROHMM_R = Path(__file__).resolve().parent / "run_grohmm.R"
DEFAULT_CONFLUENCE_BIN = Path(__file__).resolve().parents[1] / "target" / "release" / "confluence"


def parse_time_v(stderr_text: str) -> dict[str, Any]:
    """Parse GNU /usr/bin/time -v output for wall-clock seconds, CPU times, and peak RSS KB."""
    wall_sec = None
    user_sec = None
    sys_sec = None
    max_rss_kb = None

    for line in stderr_text.splitlines():
        line_s = line.strip()
        if line_s.startswith("User time (seconds):"):
            user_sec = float(line_s.split(":", 1)[1].strip())
        elif line_s.startswith("System time (seconds):"):
            sys_sec = float(line_s.split(":", 1)[1].strip())
        elif line_s.startswith("Elapsed (wall clock) time"):
            val = line_s.split(": ", 1)[-1].strip()
            parts = [float(p) for p in val.split(":")]
            if len(parts) == 2:
                wall_sec = parts[0] * 60.0 + parts[1]
            elif len(parts) == 3:
                wall_sec = parts[0] * 3600.0 + parts[1] * 60.0 + parts[2]
        elif line_s.startswith("Maximum resident set size (kbytes):"):
            max_rss_kb = int(line_s.split(":", 1)[1].strip())

    return {
        "wall_sec": wall_sec,
        "user_sec": user_sec,
        "sys_sec": sys_sec,
        "max_rss_kb": max_rss_kb,
        "max_rss_mb": round(max_rss_kb / 1024.0, 2) if max_rss_kb is not None else None,
        "max_rss_gb": round(max_rss_kb / (1024.0 * 1024.0), 4) if max_rss_kb is not None else None,
    }


def _find_gnu_time() -> str | None:
    """Locate GNU time (`-v` capable), avoiding BSD `/usr/bin/time` on macOS."""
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


def run_timed(
    cmd: list[str],
    meta_path: Path,
    dry_run: bool = False,
    cwd: Path | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run a command wrapped with GNU `time -v` (when available) and save timing/memory JSON."""
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    full_cmd = [_GNU_TIME_BIN, "-v", *cmd] if _GNU_TIME_BIN else cmd

    if dry_run:
        print(f"[dry-run] {' '.join(cmd)}")
        return {"command": cmd, "dry_run": True}

    print(f"[run] {' '.join(cmd)}")
    proc = subprocess.run(full_cmd, cwd=cwd, capture_output=True, text=True)
    metrics = parse_time_v(proc.stderr)
    record: dict[str, Any] = {
        "command": cmd,
        "exit_code": proc.returncode,
        **metrics,
    }
    if extra_meta:
        record.update(extra_meta)

    with meta_path.open("w") as fh:
        json.dump(record, fh, indent=2)

    log_path = meta_path.with_suffix(".log")
    with log_path.open("w") as fh:
        fh.write("=== STDOUT ===\n" + proc.stdout + "\n=== STDERR ===\n" + proc.stderr)

    if proc.returncode != 0:
        print(f"[error] Command failed (rc={proc.returncode}): {' '.join(cmd)}", file=sys.stderr)
        print(proc.stderr[-1500:], file=sys.stderr)
    return record


def run_samtools(args: list[str], binds: list[Path] | None = None) -> None:
    if SAMTOOLS_SIF and SAMTOOLS_SIF.exists() and shutil.which("apptainer"):
        cmd = ["apptainer", "exec"]
        for b in set(str(p.resolve()) for p in (binds or [])):
            cmd.extend(["--bind", f"{b}:{b}"])
        cmd.extend([str(SAMTOOLS_SIF), "samtools", *args])
    elif shutil.which("samtools"):
        cmd = ["samtools", *args]
    else:
        raise RuntimeError(
            "samtools not found on PATH (or set CONFLUENCE_APPTAINER_DIR containing samtools_1.25.sif)"
        )
    subprocess.run(cmd, check=True)


def subset_bams_by_chrs(
    bams: list[Path],
    chrs: list[str],
    cache_dir: Path,
    threads: int = 4,
    dry_run: bool = False,
) -> list[Path]:
    """Slice BAM files to specified chromosomes (e.g. chr1,chr10,chrX) with .bai index."""
    if not chrs:
        return bams
    cache_dir.mkdir(parents=True, exist_ok=True)
    tag = "_".join(chrs)
    out_bams: list[Path] = []
    for bam in bams:
        out_bam = cache_dir / f"{bam.stem}.{tag}.bam"
        out_bams.append(out_bam)
        if dry_run or (out_bam.exists() and Path(str(out_bam) + ".bai").exists()):
            continue
        if not Path(str(bam) + ".bai").exists():
            run_samtools(["index", "-@", str(threads), str(bam)], binds=[bam.parent])
        tmp = out_bam.with_suffix(".tmp.bam")
        run_samtools(["view", "-@", str(threads), "-b", "-o", str(tmp), str(bam), *chrs], binds=[bam.parent, cache_dir])
        tmp.replace(out_bam)
        run_samtools(["index", "-@", str(threads), str(out_bam)], binds=[cache_dir])
    return out_bams


def subset_gtf_by_chrs(gtf_path: Path, chrs: list[str], out_gtf: Path, dry_run: bool = False) -> Path:
    """Filter a GTF file to a chromosome list for clean chromosome-split evaluation/guidance."""
    if not chrs:
        return gtf_path
    if dry_run or out_gtf.exists():
        return out_gtf
    out_gtf.parent.mkdir(parents=True, exist_ok=True)
    chr_set = set(chrs)
    tmp = out_gtf.with_suffix(".tmp.gtf")
    with gtf_path.open() as fin, tmp.open("w") as fout:
        for line in fin:
            if line.startswith("#"):
                fout.write(line)
                continue
            chrom = line.split("\t", 1)[0]
            if chrom in chr_set:
                fout.write(line)
    tmp.replace(out_gtf)
    return out_gtf


def infer_rna_strand_mode(
    bam_path: Path,
    max_reads: int = 200_000,
    fasta: Path | None = None,
) -> str:
    """Infer rf / fr / unstranded from XS/ts tags (or FASTA splice dinucleotides) up to max_reads."""
    rf_votes = 0
    fr_votes = 0
    fa_fh = pysam.FastaFile(str(fasta)) if (fasta is not None and fasta.exists()) else None
    try:
        with pysam.AlignmentFile(str(bam_path), "rb") as sam:
            for i, aln in enumerate(sam.fetch(until_eof=True)):
                if i >= max_reads or (rf_votes + fr_votes) >= 200:
                    break
                if aln.is_unmapped or aln.is_secondary or aln.is_supplementary:
                    continue

                tx_strand: str | None = None
                if aln.has_tag("XS"):
                    xs = aln.get_tag("XS")
                    if xs in ("+", "-"):
                        tx_strand = xs
                elif aln.has_tag("ts"):
                    ts = aln.get_tag("ts")
                    if ts in ("+", "-"):
                        tx_strand = ts
                elif fa_fh is not None and aln.cigartuples and aln.reference_name:
                    pos = aln.reference_start
                    chrom = aln.reference_name
                    for op, length in aln.cigartuples:
                        if op in (0, 2, 7, 8):
                            pos += length
                        elif op == 3:
                            if length >= 4:
                                try:
                                    d = fa_fh.fetch(chrom, pos, pos + 2).upper()
                                    ac = fa_fh.fetch(chrom, pos + length - 2, pos + length).upper()
                                    if (d, ac) in (("GT", "AG"), ("GC", "AG"), ("AT", "AC")):
                                        tx_strand = "+"
                                    elif (d, ac) in (("CT", "AC"), ("CT", "GC"), ("GT", "AT")):
                                        tx_strand = "-"
                                except Exception:
                                    pass
                            pos += length
                            if tx_strand is not None:
                                break

                if tx_strand is None:
                    continue
                is_r2 = aln.is_paired and aln.is_read2
                read_fwd = not aln.is_reverse
                # In RF (dUTP): R1 is reverse of transcript strand; R2 is sense of transcript strand
                # In FR: R1 is sense of transcript strand; R2 is reverse of transcript strand
                sense_match = (read_fwd and tx_strand == "+") or ((not read_fwd) and tx_strand == "-")
                if (not is_r2 and not sense_match) or (is_r2 and sense_match):
                    rf_votes += 1
                else:
                    fr_votes += 1
    finally:
        if fa_fh is not None:
            fa_fh.close()

    tot = rf_votes + fr_votes
    if tot < 20:
        return "unstranded"
    if rf_votes / tot >= 0.80:
        return "rf"
    if fr_votes / tot >= 0.80:
        return "fr"
    return "unstranded"


def infer_nascent_flip(bam_path: Path, max_reads: int = 20000) -> bool:
    """Heuristic check if nascent reads appear paired-end R1-antisense (typical PRO-seq dUTP) vs sense."""
    r1_cnt = 0
    r2_cnt = 0
    with pysam.AlignmentFile(str(bam_path), "rb") as sam:
        for i, aln in enumerate(sam.fetch(until_eof=True)):
            if i >= max_reads:
                break
            if aln.is_unmapped or aln.is_secondary or aln.is_supplementary:
                continue
            if aln.is_paired:
                if aln.is_read2:
                    r2_cnt += 1
                else:
                    r1_cnt += 1
    # Standard paired-end PRO-seq (e.g., ENCODE) has R1 antisense to RNA; single-end GRO-seq is sense
    return r2_cnt > 100 and r1_cnt > 100


def parse_nascent_specs(raw_specs: list[str]) -> tuple[list[Path], list[str]]:
    """Separate BAM/CRAM nascent inputs from BigWig/bedGraph specs."""
    bams: list[Path] = []
    all_specs: list[str] = []
    for s in raw_specs:
        all_specs.append(s)
        if "," not in s and s.lower().endswith((".bam", ".cram")):
            bams.append(Path(s))
    return bams, all_specs


def run_confluence(
    confluence_bin: Path,
    rna_bams: list[Path],
    nascent_specs: list[str],
    out_prefix: Path,
    threads: int,
    fasta: Path | None = None,
    guide: Path | None = None,
    write_candidates: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(confluence_bin)]
    if rna_bams:
        cmd.append("--rna")
        cmd.extend(str(p) for p in rna_bams)
    if nascent_specs:
        cmd.append("--nascent")
        cmd.extend(nascent_specs)
    cmd.extend(["-o", str(out_prefix), "-t", str(threads)])
    if fasta:
        cmd.extend(["-f", str(fasta)])
    if guide:
        cmd.extend(["-G", str(guide)])
    if write_candidates and rna_bams:
        cmd.extend(["--write-candidates", f"{out_prefix}.candidates.gtf"])
    return run_timed(cmd, Path(f"{out_prefix}.run_meta.json"), dry_run=dry_run)


def run_stringtie_baseline(
    rna_bams: list[Path],
    out_dir: Path,
    threads: int,
    strand_mode: str | list[str],
    mode: str = "default",
    guide: Path | None = None,
    cov_cutoff: float | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    modes = [strand_mode] * len(rna_bams) if isinstance(strand_mode, str) else list(strand_mode)

    def _strand_flags(sm: str) -> list[str]:
        if sm == "rf":
            return ["--rf"]
        if sm == "fr":
            return ["--fr"]
        return []

    extra_flags: list[str] = []
    if mode == "total":
        extra_flags.append("-N")
    if guide is not None:
        extra_flags.extend(["-G", str(guide)])
    if cov_cutoff is not None:
        extra_flags.extend(["-c", str(cov_cutoff), "-f", "0.0" if cov_cutoff < 1.0 else "0.01", "-s", str(max(1.0, cov_cutoff * 2.0))])

    out_gtf = out_dir / "assembly.gtf"
    if len(rna_bams) == 1:
        cmd = ["stringtie", str(rna_bams[0]), "-o", str(out_gtf), "-p", str(threads), *_strand_flags(modes[0]), *extra_flags]
        return run_timed(cmd, out_dir / "run_meta.json", dry_run=dry_run)

    # Multi-sample cohort: per-sample StringTie -> stringtie --merge (standard cohort protocol)
    per_sample_gtfs: list[Path] = []
    total_wall = 0.0
    max_rss = 0
    for idx, bam in enumerate(rna_bams):
        s_gtf = out_dir / f"sample_{idx}.gtf"
        per_sample_gtfs.append(s_gtf)
        cmd = ["stringtie", str(bam), "-o", str(s_gtf), "-p", str(threads), *_strand_flags(modes[idx]), *extra_flags]
        res = run_timed(cmd, out_dir / f"sample_{idx}.run_meta.json", dry_run=dry_run)
        total_wall += float(res.get("wall_sec") or 0.0)
        max_rss = max(max_rss, int(res.get("max_rss_kb") or 0))

    merge_cmd = ["stringtie", "--merge", "-o", str(out_gtf), "-p", str(threads)]
    if guide is not None:
        merge_cmd.extend(["-G", str(guide)])
    if cov_cutoff is not None:
        merge_cmd.extend(["-c", str(cov_cutoff), "-f", "0.0" if cov_cutoff < 1.0 else "0.01"])
    merge_cmd.extend(str(p) for p in per_sample_gtfs)
    mres = run_timed(merge_cmd, out_dir / "merge.run_meta.json", dry_run=dry_run)
    total_wall += float(mres.get("wall_sec") or 0.0)
    max_rss = max(max_rss, int(mres.get("max_rss_kb") or 0))
    summary = {
        "tool": f"stringtie_{mode}",
        "wall_sec": round(total_wall, 3),
        "max_rss_kb": max_rss,
        "max_rss_mb": round(max_rss / 1024.0, 2),
        "exit_code": mres.get("exit_code", 0),
        "out_gtf": str(out_gtf),
    }
    if not dry_run:
        with (out_dir / "run_meta.json").open("w") as fh:
            json.dump(summary, fh, indent=2)
    return summary


def run_scallop2_baseline(
    rna_bams: list[Path],
    out_dir: Path,
    threads: int,
    strand_mode: str | list[str],
    min_cov: float | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    modes = [strand_mode] * len(rna_bams) if isinstance(strand_mode, str) else list(strand_mode)

    def _scallop_extra(sm: str) -> list[str]:
        lib_type = {"rf": "first", "fr": "second", "unstranded": "unstranded"}[sm]
        ex: list[str] = ["--library_type", lib_type]
        if min_cov is not None:
            ex.extend(["--min_transcript_coverage", str(min_cov), "--min_single_exon_coverage", str(max(2.0, min_cov * 10.0))])
        return ex

    out_gtf = out_dir / "assembly.gtf"
    if len(rna_bams) == 1:
        cmd = ["scallop2", "-i", str(rna_bams[0]), "-o", str(out_gtf), *_scallop_extra(modes[0])]
        return run_timed(cmd, out_dir / "run_meta.json", dry_run=dry_run)

    per_sample_gtfs: list[Path] = []
    total_wall = 0.0
    max_rss = 0
    for idx, bam in enumerate(rna_bams):
        s_gtf = out_dir / f"sample_{idx}.gtf"
        per_sample_gtfs.append(s_gtf)
        cmd = ["scallop2", "-i", str(bam), "-o", str(s_gtf), *_scallop_extra(modes[idx])]
        res = run_timed(cmd, out_dir / f"sample_{idx}.run_meta.json", dry_run=dry_run)
        total_wall += float(res.get("wall_sec") or 0.0)
        max_rss = max(max_rss, int(res.get("max_rss_kb") or 0))

    if not dry_run:
        valid_gtfs: list[Path] = []
        skipped: list[str] = []
        for idx, (bam, s_gtf) in enumerate(zip(rna_bams, per_sample_gtfs)):
            if s_gtf.exists() and s_gtf.stat().st_size > 0:
                valid_gtfs.append(s_gtf)
            else:
                skipped.append(f"sample_{idx}:{bam.name}")
                print(f"[warn] scallop2 skipped empty/missing output for {bam.name} (likely single-end)", file=sys.stderr)
        if not valid_gtfs:
            out_gtf.write_text("# scallop2: no samples produced output\n")
            summary = {
                "tool": "scallop2",
                "wall_sec": round(total_wall, 3),
                "max_rss_kb": max_rss,
                "max_rss_mb": round(max_rss / 1024.0, 2),
                "exit_code": 0,
                "skipped_samples": skipped,
                "out_gtf": str(out_gtf),
            }
            with (out_dir / "run_meta.json").open("w") as fh:
                json.dump(summary, fh, indent=2)
            return summary
        merge_inputs = valid_gtfs
    else:
        skipped = []
        merge_inputs = per_sample_gtfs

    merge_cmd = ["stringtie", "--merge", "-o", str(out_gtf), "-p", str(threads)]
    if min_cov is not None:
        merge_cmd.extend(["-c", str(min_cov), "-f", "0.0"])
    merge_cmd.extend(str(p) for p in merge_inputs)
    mres = run_timed(merge_cmd, out_dir / "merge.run_meta.json", dry_run=dry_run)
    total_wall += float(mres.get("wall_sec") or 0.0)
    max_rss = max(max_rss, int(mres.get("max_rss_kb") or 0))
    summary = {
        "tool": "scallop2",
        "wall_sec": round(total_wall, 3),
        "max_rss_kb": max_rss,
        "max_rss_mb": round(max_rss / 1024.0, 2),
        "exit_code": mres.get("exit_code", 0),
        "skipped_samples": skipped,
        "out_gtf": str(out_gtf),
    }
    if not dry_run:
        with (out_dir / "run_meta.json").open("w") as fh:
            json.dump(summary, fh, indent=2)
    return summary


def run_aletsch_baseline(
    rna_bams: list[Path],
    out_dir: Path,
    threads: int,
    unfiltered: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    indiv_dir = out_dir / "indiv_gtf"
    indiv_dir.mkdir(parents=True, exist_ok=True)
    bam_list = out_dir / "bam_list.txt"
    if not dry_run:
        with bam_list.open("w") as fh:
            for b in rna_bams:
                rb = b.resolve()
                bai = Path(str(rb) + ".bai")
                if not bai.exists():
                    alt_bai = rb.with_suffix(".bai")
                    if alt_bai.exists():
                        bai = alt_bai
                    else:
                        run_samtools(["index", "-@", str(threads), str(rb)], binds=[rb.parent])
                fh.write(f"{rb} {bai}\n")
    out_gtf = out_dir / "assembly.gtf"
    cmd = [
        "aletsch",
        "-i", str(bam_list),
        "-o", str(out_gtf),
        "-d", str(indiv_dir),
        "-t", str(threads),
        "--output_single_exon_transcripts",
    ]
    if unfiltered:
        cmd.extend([
            "--min_transcript_coverage", "0.1",
            "--min_single_exon_coverage", "1.0",
            "--min_bridging_score", "0.5",
            "--min_num_hits_in_bundle", "5",
        ])
    return run_timed(cmd, out_dir / "run_meta.json", dry_run=dry_run)


def run_psiclass_baseline(
    rna_bams: list[Path],
    out_dir: Path,
    threads: int,
    strand_mode: str,
    vd: float | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    bam_list = out_dir / "bam_list.txt"
    if not dry_run:
        with bam_list.open("w") as fh:
            for b in rna_bams:
                fh.write(f"{b.resolve()}\n")
    prefix = out_dir / "psiclass"
    cmd = ["psiclass", "--lb", str(bam_list), "-o", str(prefix), "-p", str(threads)]
    if strand_mode in ("rf", "fr"):
        cmd.extend(["--stranded", strand_mode])
    if vd is not None:
        cmd.extend(["--vd", str(vd)])
    res = run_timed(cmd, out_dir / "run_meta.json", dry_run=dry_run)
    vote_gtf = out_dir / "psiclass_vote.gtf"
    assembly_gtf = out_dir / "assembly.gtf"
    if not dry_run and vote_gtf.exists() and not assembly_gtf.exists():
        shutil.copyfile(vote_gtf, assembly_gtf)
    return res


def bams_to_bed6(bams: list[Path], out_bed: Path, flip_strand: bool = False) -> int:
    """Convert primary alignments from nascent BAM(s) to BED6 for HOMER makeTagDirectory."""
    count = 0
    with out_bed.open("w") as fh:
        for bam in bams:
            with pysam.AlignmentFile(str(bam), "rb") as sam:
                for aln in sam.fetch(until_eof=True):
                    if (
                        aln.is_unmapped
                        or aln.is_secondary
                        or aln.is_supplementary
                        or aln.is_duplicate
                        or aln.is_qcfail
                        or aln.mapping_quality < 1
                    ):
                        continue
                    chrom = aln.reference_name
                    st = aln.reference_start
                    en = aln.reference_end
                    if chrom is None or st < 0 or en is None or en <= st:
                        continue
                    is_rev = aln.is_reverse
                    if aln.is_paired and aln.is_read2:
                        is_rev = not is_rev
                    if flip_strand:
                        is_rev = not is_rev
                    strand = "-" if is_rev else "+"
                    fh.write(f"{chrom}\t{st}\t{en}\t{aln.query_name}\t1\t{strand}\n")
                    count += 1
    return count


def homer_transcripts_to_gtf(tx_txt: Path, out_gtf: Path) -> int:
    """Convert HOMER findPeaks -style groseq transcripts.txt into standard GTF2."""
    n = 0
    with out_gtf.open("w") as fout:
        fout.write("# HOMER 5.1 findPeaks -style groseq\n")
        if not tx_txt.exists():
            return 0
        with tx_txt.open() as fin:
            for line in fin:
                if not line.strip() or line.startswith("#"):
                    continue
                cols = line.rstrip("\n").split("\t")
                if len(cols) < 5:
                    continue
                chrom = cols[1]
                try:
                    start = max(1, int(float(cols[2])) + 1)
                    end = max(start, int(float(cols[3])))
                except ValueError:
                    continue
                strand = cols[4] if cols[4] in ("+", "-") else "."
                score_val = float(cols[5]) if len(cols) > 5 and re.match(r"^-?\d+(\.\d+)?$", cols[5]) else 1.0
                n += 1
                gid = f"HOMER.G{n:06d}"
                tid = f"HOMER.G{n:06d}.1"
                sc_int = min(1000, max(0, int(round(score_val * 10.0))))
                attrs_tx = f'gene_id "{gid}"; transcript_id "{tid}"; cov "{score_val:.3f}";'
                attrs_ex = f'gene_id "{gid}"; transcript_id "{tid}"; exon_number "1"; cov "{score_val:.3f}";'
                fout.write(f"{chrom}\thomer_groseq\ttranscript\t{start}\t{end}\t{sc_int}\t{strand}\t.\t{attrs_tx}\n")
                fout.write(f"{chrom}\thomer_groseq\texon\t{start}\t{end}\t.\t{strand}\t.\t{attrs_ex}\n")
    return n


def run_homer_baseline(
    nascent_bams: list[Path],
    out_dir: Path,
    flip_strand: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    bed_path = out_dir / "nascent_reads.bed"
    tag_dir = out_dir / "tagdir"
    out_gtf = out_dir / "assembly.gtf"

    if not dry_run:
        n_reads = bams_to_bed6(nascent_bams, bed_path, flip_strand=flip_strand)
        if n_reads == 0:
            out_gtf.write_text("# HOMER empty input\n")
            return {"tool": "homer", "wall_sec": 0.0, "max_rss_kb": 0, "exit_code": 0}

    binds = [str(out_dir.resolve())]
    bind_args = ["--bind", f"{binds[0]}:{binds[0]}"]
    if HOMER_SIF and HOMER_SIF.exists() and shutil.which("apptainer"):
        homer_prefix = ["apptainer", "exec", "--env", "LD_LIBRARY_PATH=/usr/local/lib", *bind_args, str(HOMER_SIF)]
    elif shutil.which("makeTagDirectory") and shutil.which("findPeaks"):
        homer_prefix = []
    else:
        raise RuntimeError(
            "HOMER (makeTagDirectory/findPeaks) not found on PATH (or set CONFLUENCE_APPTAINER_DIR containing homer_5.1.sif)"
        )
    cmd_tag = [*homer_prefix, "makeTagDirectory", str(tag_dir), str(bed_path), "-format", "bed"]
    res1 = run_timed(cmd_tag, out_dir / "tagdir.run_meta.json", dry_run=dry_run)

    cmd_fp = [*homer_prefix, "findPeaks", str(tag_dir), "-style", "groseq", "-o", "auto"]
    res2 = run_timed(cmd_fp, out_dir / "findpeaks.run_meta.json", dry_run=dry_run)

    if not dry_run:
        homer_transcripts_to_gtf(tag_dir / "transcripts.txt", out_gtf)
        # Clean up large intermediate BED
        if bed_path.exists():
            bed_path.unlink()

    wall = float(res1.get("wall_sec") or 0.0) + float(res2.get("wall_sec") or 0.0)
    rss = max(int(res1.get("max_rss_kb") or 0), int(res2.get("max_rss_kb") or 0))
    summary = {
        "tool": "homer",
        "wall_sec": round(wall, 3),
        "max_rss_kb": rss,
        "max_rss_mb": round(rss / 1024.0, 2),
        "exit_code": res2.get("exit_code", 0),
        "out_gtf": str(out_gtf),
    }
    if not dry_run:
        with (out_dir / "run_meta.json").open("w") as fh:
            json.dump(summary, fh, indent=2)
    return summary


def run_grohmm_baseline(
    nascent_bams: list[Path],
    out_dir: Path,
    threads: int,
    chrs: list[str],
    flip_strand: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_gtf = out_dir / "assembly.gtf"
    cmd = [
        "Rscript", str(GROHMM_R),
        "--bams", ",".join(str(b) for b in nascent_bams),
        "--out", str(out_gtf),
        "--threads", str(threads),
    ]
    if chrs:
        cmd.extend(["--chroms", ",".join(chrs)])
    if flip_strand:
        cmd.append("--flip-strand")
    return run_timed(cmd, out_dir / "run_meta.json", dry_run=dry_run)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run confluence and SOTA baselines under /usr/bin/time -v.")
    parser.add_argument("--dataset", required=True, help="Dataset/cohort name for output subdirectory")
    parser.add_argument("--rna", nargs="*", default=[], help="RNA-seq BAM/CRAM paths")
    parser.add_argument("--nascent", nargs="*", default=[], help="Nascent BAM/CRAM or <plus>,<minus> BigWig specs")
    parser.add_argument("--fasta", type=Path, default=None, help="Reference genome FASTA (with .fai)")
    parser.add_argument("--guide", type=Path, default=None, help="Reference annotation GTF for -G guided runs")
    parser.add_argument("--chrs", type=str, default=None, help="Comma-separated chromosomes to slice BAMs/GTF (e.g., chr1,chr10,chrX)")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--confluence-bin", type=Path, default=DEFAULT_CONFLUENCE_BIN)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--strand", choices=["auto", "rf", "fr", "unstranded"], default="auto", help="Strand hint for baseline assemblers (never passed to confluence)")
    parser.add_argument("--nascent-flip", choices=["auto", "true", "false"], default="auto", help="Flip nascent BAM strand for HOMER/groHMM (never passed to confluence)")
    parser.add_argument(
        "--tools",
        nargs="+",
        default=["all"],
        help=(
            "Tools to run: all, confluence_rna, confluence_joint, confluence_rna_guided, "
            "confluence_joint_guided, confluence_joint_nofasta, confluence_nascent, "
            "stringtie_default, stringtie_total, stringtie_guided, stringtie_sweep, "
            "scallop2, scallop2_sweep, aletsch, aletsch_unfiltered, psiclass, psiclass_sweep, "
            "homer, grohmm"
        ),
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    chrs = [c.strip() for c in args.chrs.split(",") if c.strip()] if args.chrs else []
    ds_out = args.out_dir / args.dataset
    ds_out.mkdir(parents=True, exist_ok=True)

    rna_bams = [Path(p) for p in args.rna]
    nascent_bams, nascent_specs = parse_nascent_specs(args.nascent)

    if chrs:
        sub_cache = ds_out / "_chr_subset" / "_".join(chrs)
        if rna_bams:
            rna_bams = subset_bams_by_chrs(rna_bams, chrs, sub_cache / "rna", threads=args.threads, dry_run=args.dry_run)
        if nascent_bams:
            nascent_bams = subset_bams_by_chrs(nascent_bams, chrs, sub_cache / "nascent", threads=args.threads, dry_run=args.dry_run)
            # Rebuild nascent_specs with sliced BAMs while preserving any BigWig specs
            bw_specs = [s for s in nascent_specs if "," in s or not s.lower().endswith((".bam", ".cram"))]
            nascent_specs = [str(p) for p in nascent_bams] + bw_specs
        if args.guide:
            args.guide = subset_gtf_by_chrs(args.guide, chrs, sub_cache / f"guide.{args.guide.name}", dry_run=args.dry_run)

    tools = set(args.tools)
    run_all = "all" in tools

    if args.strand == "auto" and rna_bams and not args.dry_run:
        strand_modes = [
            infer_rna_strand_mode(b, fasta=args.fasta) if b.exists() else "unstranded"
            for b in rna_bams
        ]
        uniq_modes = set(strand_modes)
        cohort_strand_mode = strand_modes[0] if len(uniq_modes) == 1 else "unstranded"
        print(f"[auto-strand for baselines] per_sample={strand_modes} cohort={cohort_strand_mode}")
    elif args.strand == "auto":
        strand_modes = ["unstranded"] * max(1, len(rna_bams))
        cohort_strand_mode = "unstranded"
    else:
        strand_modes = [args.strand] * max(1, len(rna_bams))
        cohort_strand_mode = args.strand

    nasc_flip = False
    if args.nascent_flip == "true":
        nasc_flip = True
    elif args.nascent_flip == "auto" and nascent_bams and not args.dry_run and nascent_bams[0].exists():
        nasc_flip = infer_nascent_flip(nascent_bams[0])
        print(f"[auto-nascent-flip for HOMER/groHMM] {nasc_flip}")

    # 1. confluence modes (ab initio, -G guided, and -f ablation)
    if (run_all or "confluence_rna" in tools) and rna_bams:
        run_confluence(
            args.confluence_bin, rna_bams, [], ds_out / "confluence_rna" / "confluence",
            args.threads, fasta=args.fasta, guide=None, write_candidates=True, dry_run=args.dry_run,
        )
    if (run_all or "confluence_joint" in tools) and rna_bams and nascent_specs:
        run_confluence(
            args.confluence_bin, rna_bams, nascent_specs, ds_out / "confluence_joint" / "confluence",
            args.threads, fasta=args.fasta, guide=None, write_candidates=True, dry_run=args.dry_run,
        )
    if (run_all or "confluence_rna_guided" in tools) and rna_bams and args.guide:
        run_confluence(
            args.confluence_bin, rna_bams, [], ds_out / "confluence_rna_guided" / "confluence",
            args.threads, fasta=args.fasta, guide=args.guide, write_candidates=True, dry_run=args.dry_run,
        )
    if (run_all or "confluence_joint_guided" in tools) and rna_bams and nascent_specs and args.guide:
        run_confluence(
            args.confluence_bin, rna_bams, nascent_specs, ds_out / "confluence_joint_guided" / "confluence",
            args.threads, fasta=args.fasta, guide=args.guide, write_candidates=True, dry_run=args.dry_run,
        )
    if ("confluence_joint_nofasta" in tools) and rna_bams and nascent_specs:
        run_confluence(
            args.confluence_bin, rna_bams, nascent_specs, ds_out / "confluence_joint_nofasta" / "confluence",
            args.threads, fasta=None, guide=None, write_candidates=True, dry_run=args.dry_run,
        )
    if (run_all or "confluence_nascent" in tools) and nascent_specs:
        run_confluence(
            args.confluence_bin, [], nascent_specs, ds_out / "confluence_nascent" / "confluence",
            args.threads, fasta=args.fasta, guide=None, write_candidates=False, dry_run=args.dry_run,
        )

    # 2. StringTie3 modes
    if (run_all or "stringtie_default" in tools) and rna_bams:
        run_stringtie_baseline(rna_bams, ds_out / "stringtie_default", args.threads, strand_modes, mode="default", dry_run=args.dry_run)
    if (run_all or "stringtie_total" in tools) and rna_bams:
        run_stringtie_baseline(rna_bams, ds_out / "stringtie_total", args.threads, strand_modes, mode="total", dry_run=args.dry_run)
    if (run_all or "stringtie_guided" in tools) and rna_bams and args.guide:
        run_stringtie_baseline(rna_bams, ds_out / "stringtie_guided", args.threads, strand_modes, mode="guided", guide=args.guide, dry_run=args.dry_run)
    if "stringtie_sweep" in tools and rna_bams:
        for cov in (0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0):
            run_stringtie_baseline(
                rna_bams, ds_out / "stringtie_sweep" / f"cov_{cov}", args.threads, strand_modes,
                mode="default", cov_cutoff=cov, dry_run=args.dry_run,
            )

    # 3. Scallop2
    if (run_all or "scallop2" in tools) and rna_bams:
        run_scallop2_baseline(rna_bams, ds_out / "scallop2", args.threads, strand_modes, dry_run=args.dry_run)
    if "scallop2_sweep" in tools and rna_bams:
        for cov in (0.1, 0.25, 0.5, 1.0, 2.0, 5.0):
            run_scallop2_baseline(
                rna_bams, ds_out / "scallop2_sweep" / f"cov_{cov}", args.threads, strand_modes,
                min_cov=cov, dry_run=args.dry_run,
            )

    # 4. Aletsch (multi-sample cohort & unfiltered sweep)
    if (run_all or "aletsch" in tools) and rna_bams:
        run_aletsch_baseline(rna_bams, ds_out / "aletsch", args.threads, unfiltered=False, dry_run=args.dry_run)
    if (run_all or "aletsch_unfiltered" in tools) and rna_bams:
        run_aletsch_baseline(rna_bams, ds_out / "aletsch_unfiltered", args.threads, unfiltered=True, dry_run=args.dry_run)

    # 5. PsiCLASS
    if (run_all or "psiclass" in tools) and rna_bams:
        run_psiclass_baseline(rna_bams, ds_out / "psiclass", args.threads, cohort_strand_mode, dry_run=args.dry_run)
    if "psiclass_sweep" in tools and rna_bams:
        for vd in (0.1, 0.5, 1.0, 2.0, 5.0):
            run_psiclass_baseline(
                rna_bams, ds_out / "psiclass_sweep" / f"vd_{vd}", args.threads, cohort_strand_mode,
                vd=vd, dry_run=args.dry_run,
            )

    # 6. Nascent-only baselines (HOMER & groHMM)
    if (run_all or "homer" in tools) and nascent_bams:
        run_homer_baseline(nascent_bams, ds_out / "homer", flip_strand=nasc_flip, dry_run=args.dry_run)
    if (run_all or "grohmm" in tools) and nascent_bams:
        run_grohmm_baseline(nascent_bams, ds_out / "grohmm", args.threads, chrs, flip_strand=nasc_flip, dry_run=args.dry_run)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
