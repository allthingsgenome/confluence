#!/usr/bin/env python3
"""
bench/eval_suite.py — Publication-grade benchmark evaluator & figure generator for confluence vs SOTA baselines.

Metrics implemented:
  1. gffcompare 0.12.10 transcript-level & intron-chain Sensitivity, Precision, F1 (vs GENCODE & PacBio)
  2. Fair full-recall AUC-PR (confluence --write-candidates vs Aletsch/StringTie/Scallop2/PsiCLASS sweeps)
  3. TSS precision (% within +/-50 bp & median distance to CAGE/PRO-cap peaks)
  4. Cleavage TES precision (% within +/-50 bp of PolyASite 2.0 / PacBio 3' ends + zero readthrough drag > +200 bp)
  5. Chimeric gene-fusion rate (% multi-exon assemblies spanning >=2 disjoint same-strand ref genes)
  6. Nascent TU F1 (N=0 <out>.gtf and N>0 <out>.nascent.gtf vs HOMER & groHMM)
  7. Heterogeneous 1-of-N cell-specific isoform recall
  8. /usr/bin/time -v Runtime & Peak RSS tables + matplotlib figures in bench/reports/
"""

from __future__ import annotations

import argparse
import bisect
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
except ImportError:  # pragma: no cover
    matplotlib = None  # type: ignore[assignment]
    mpatches = None  # type: ignore[assignment]
    plt = None  # type: ignore[assignment]
    mticker = None  # type: ignore[assignment]

import numpy as np

try:
    import pandas as pd
except ImportError:  # pragma: no cover
    pd = None  # type: ignore[assignment]

from sklearn.metrics import auc


ATTR_RE = re.compile(r'([A-Za-z0-9_]+)\s+"([^"]*)"')


@dataclass
class Transcript:
    chrom: str
    strand: str
    gene_id: str
    transcript_id: str
    exons: tuple[tuple[int, int], ...]  # 1-based closed sorted [(start, end), ...]
    score: float = 0.0
    source: str = ""
    gene_type: str = ""
    transcript_type: str = ""
    gene_name: str = ""

    @property
    def start(self) -> int:
        return self.exons[0][0]

    @property
    def end(self) -> int:
        return self.exons[-1][1]

    @property
    def tss(self) -> int:
        return self.exons[0][0] if self.strand != "-" else self.exons[-1][1]

    @property
    def tes(self) -> int:
        return self.exons[-1][1] if self.strand != "-" else self.exons[0][0]

    @property
    def is_multi_exon(self) -> bool:
        return len(self.exons) > 1

    @property
    def intron_chain(self) -> tuple[tuple[int, int], ...]:
        if len(self.exons) <= 1:
            return ()
        return tuple((self.exons[i][1], self.exons[i + 1][0]) for i in range(len(self.exons) - 1))


def open_text(path: Path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt")
    return path.open("r")


def parse_gtf_attrs(attr_str: str) -> dict[str, str]:
    attrs = dict(ATTR_RE.findall(attr_str))
    if not attrs:
        # Handle unquoted GTF/GFF2 key=val or key val
        for part in attr_str.split(";"):
            part = part.strip()
            if not part:
                continue
            if "=" in part:
                k, v = part.split("=", 1)
                attrs[k.strip()] = v.strip().strip('"')
            elif " " in part:
                k, v = part.split(" ", 1)
                attrs[k.strip()] = v.strip().strip('"')
    return attrs


def extract_score(attrs: dict[str, str], col6: str) -> float:
    for key in ("conf", "score", "TPM", "cov", "FPKM", "read_count"):
        if key in attrs:
            try:
                return float(attrs[key])
            except ValueError:
                pass
    if col6 != ".":
        try:
            return float(col6)
        except ValueError:
            pass
    return 0.0


def parse_gtf_transcripts(
    gtf_path: Path,
    chrs: set[str] | None = None,
    min_score: float | None = None,
) -> list[Transcript]:
    """Parse GTF/GTF.GZ into deduplicated Transcript objects with sorted exons."""
    tx_exons: dict[tuple[str, str, str], list[tuple[int, int]]] = defaultdict(list)
    tx_meta: dict[tuple[str, str, str], tuple[str, float, str, bool, str, str, str]] = {}

    with open_text(gtf_path) as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 9:
                continue
            chrom, source, feature, st_s, en_s, col6, strand, _, attr_s = cols
            if chrs is not None and chrom not in chrs:
                continue
            if feature not in ("exon", "transcript"):
                continue
            attrs = parse_gtf_attrs(attr_s)
            tid = attrs.get("transcript_id") or attrs.get("ID")
            gid = attrs.get("gene_id") or attrs.get("Parent") or tid or ""
            if not tid:
                continue
            gt = attrs.get("gene_type") or attrs.get("gene_biotype") or ""
            tt = attrs.get("transcript_type") or attrs.get("transcript_biotype") or ""
            gn = attrs.get("gene_name") or ""
            key = (chrom, strand, tid)
            sc = extract_score(attrs, col6)
            if feature == "transcript":
                prev = tx_meta.get(key)
                # Transcript-level score (conf/score/TPM/cov) always overrides provisional exon-level fallback
                if prev is None:
                    tx_meta[key] = (gid, sc, source, True, gt, tt, gn)
                else:
                    new_sc = sc if (not prev[3] or sc > prev[1]) else prev[1]
                    tx_meta[key] = (
                        gid or prev[0],
                        new_sc,
                        source or prev[2],
                        True,
                        gt or prev[4],
                        tt or prev[5],
                        gn or prev[6],
                    )
            elif feature == "exon":
                st, en = int(st_s), int(en_s)
                if st > en:
                    st, en = en, st
                tx_exons[key].append((st, en))
                prev = tx_meta.get(key)
                if prev is None:
                    tx_meta[key] = (gid, sc, source, False, gt, tt, gn)
                else:
                    new_sc = sc if (not prev[3] and sc > prev[1]) else prev[1]
                    tx_meta[key] = (
                        prev[0] or gid,
                        new_sc,
                        prev[2] or source,
                        prev[3],
                        prev[4] or gt,
                        prev[5] or tt,
                        prev[6] or gn,
                    )

    out: list[Transcript] = []
    for (chrom, strand, tid), exons in tx_exons.items():
        if not exons:
            continue
        exons_sorted = tuple(sorted(set(exons)))
        gid, sc, source, _, gt, tt, gn = tx_meta[(chrom, strand, tid)]
        if min_score is not None and sc < min_score:
            continue
        out.append(Transcript(
            chrom=chrom,
            strand=strand,
            gene_id=gid,
            transcript_id=tid,
            exons=exons_sorted,
            score=sc,
            source=source,
            gene_type=gt,
            transcript_type=tt,
            gene_name=gn,
        ))
    return out


def filter_gtf_to_file(src_gtf: Path, dst_gtf: Path, chrs: set[str] | None) -> Path:
    if chrs is None and not str(src_gtf).endswith(".gz"):
        return src_gtf
    with open_text(src_gtf) as fin, dst_gtf.open("w") as fout:
        for line in fin:
            if line.startswith("#"):
                fout.write(line)
                continue
            chrom = line.split("\t", 1)[0]
            if chrs is None or chrom in chrs:
                fout.write(line)
    return dst_gtf


def parse_gffcompare_stats(stats_path: Path) -> dict[str, Any]:
    """Parse gffcompare .stats output for Sensitivity, Precision, and F1 across levels."""
    levels = {
        "Base level": "base",
        "Exon level": "exon",
        "Intron level": "intron",
        "Intron chain level": "intron_chain",
        "Transcript level": "transcript",
        "Locus level": "locus",
    }
    res: dict[str, Any] = {}
    if not stats_path.exists():
        return res
    text = stats_path.read_text()
    for label, key in levels.items():
        m = re.search(rf"{re.escape(label)}:\s*([0-9.]+)\s*\|\s*([0-9.]+)", text)
        if m:
            sn = float(m.group(1))
            pr = float(m.group(2))
            f1 = (2.0 * sn * pr / (sn + pr)) if (sn + pr) > 0 else 0.0
            res[f"{key}_sn"] = round(sn, 2)
            res[f"{key}_pr"] = round(pr, 2)
            res[f"{key}_f1"] = round(f1, 2)

    m_ic = re.search(r"Matching intron chains:\s*(\d+)", text)
    if m_ic:
        res["matching_intron_chains"] = int(m_ic.group(1))
    m_tx = re.search(r"Total multi-exon transcripts.*?:\s*(\d+)", text)
    if m_tx:
        res["pred_multi_exon"] = int(m_tx.group(1))
    return res


def run_gffcompare(pred_gtf: Path, ref_gtf: Path, chrs: set[str] | None = None) -> dict[str, Any]:
    """Run gffcompare 0.12.10 on pred_gtf vs ref_gtf (optionally restricted to chrs)."""
    if not pred_gtf.exists() or not ref_gtf.exists():
        return {}
    pred_txs = parse_gtf_transcripts(pred_gtf, chrs=chrs)
    if not pred_txs:
        return {
            "base_sn": 0.0, "base_pr": 0.0, "base_f1": 0.0,
            "exon_sn": 0.0, "exon_pr": 0.0, "exon_f1": 0.0,
            "intron_chain_sn": 0.0, "intron_chain_pr": 0.0, "intron_chain_f1": 0.0,
            "transcript_sn": 0.0, "transcript_pr": 0.0, "transcript_f1": 0.0,
            "pred_total": 0,
        }

    with tempfile.TemporaryDirectory(prefix="confluence_gffc_") as tmpdir:
        tmp = Path(tmpdir)
        ref_use = filter_gtf_to_file(ref_gtf, tmp / "ref.gtf", chrs)
        pred_use = filter_gtf_to_file(pred_gtf, tmp / "pred.gtf", chrs)
        prefix = tmp / "gffc"
        subprocess.run(
            ["gffcompare", "-r", str(ref_use), "-o", str(prefix), str(pred_use)],
            check=True,
            capture_output=True,
            text=True,
        )
        stats = parse_gffcompare_stats(Path(f"{prefix}.stats"))
        stats["pred_total"] = len(pred_txs)
        return stats


@dataclass
class SingleExonBucket:
    intervals: list[tuple[int, int]]
    starts: list[int]
    ends: list[int]
    prefix_max_end: list[int]

    def __len__(self) -> int:
        return len(self.intervals)

    def __iter__(self):
        return iter(self.intervals)


def _build_single_exon_bucket(intervals: list[tuple[int, int]]) -> SingleExonBucket:
    sorted_ivs = sorted(intervals)
    starts = [iv[0] for iv in sorted_ivs]
    ends = [iv[1] for iv in sorted_ivs]
    prefix_max_end: list[int] = []
    cur_max = -1
    for en in ends:
        if en > cur_max:
            cur_max = en
        prefix_max_end.append(cur_max)
    return SingleExonBucket(
        intervals=sorted_ivs,
        starts=starts,
        ends=ends,
        prefix_max_end=prefix_max_end,
    )


def _find_single_exon_match(
    pred: Transcript,
    ref_single_map: dict[tuple[str, str], SingleExonBucket] | dict[tuple[str, str], list[tuple[int, int]]],
) -> tuple[str, str, int, int] | None:
    bucket = ref_single_map.get((pred.chrom, pred.strand))
    if not bucket:
        return None
    if not isinstance(bucket, SingleExonBucket):
        bucket = _build_single_exon_bucket(bucket)

    p_st, p_en = pred.start, pred.end
    len_p = p_en - p_st + 1
    if len_p <= 0:
        return None

    starts = bucket.starts
    ends = bucket.ends
    prefix_max_end = bucket.prefix_max_end

    # Reciprocal overlap >= 0.50 implies r_st <= p_en, r_en >= p_st, and r_st >= p_st - len_p
    hi = bisect.bisect_right(starts, p_en)
    if hi == 0:
        return None
    lo_start = bisect.bisect_left(starts, p_st - len_p, 0, hi)
    lo_end = bisect.bisect_left(prefix_max_end, p_st, 0, hi)
    lo = lo_start if lo_start > lo_end else lo_end

    best_match: tuple[str, str, int, int] | None = None
    best_ov = 0
    for i in range(lo, hi):
        st = starts[i]
        en = ends[i]
        if en < p_st:
            continue
        ov = (p_en if p_en < en else en) - (p_st if p_st > st else st) + 1
        if ov <= 0:
            continue
        len_r = en - st + 1
        if ov / (len_p if len_p > len_r else len_r) >= 0.5 and ov > best_ov:
            best_ov = ov
            best_match = (pred.chrom, pred.strand, st, en)
    return best_match


def _single_exon_match(
    pred: Transcript,
    ref_single_map: dict[tuple[str, str], SingleExonBucket] | dict[tuple[str, str], list[tuple[int, int]]],
) -> bool:
    return _find_single_exon_match(pred, ref_single_map) is not None


def build_ref_match_sets(
    ref_txs: list[Transcript],
) -> tuple[set[tuple[str, str, tuple[tuple[int, int], ...]]], set[tuple[str, tuple[tuple[int, int], ...]]], dict[tuple[str, str], SingleExonBucket]]:
    multi_stranded: set[tuple[str, str, tuple[tuple[int, int], ...]]] = set()
    multi_unstranded: set[tuple[str, tuple[tuple[int, int], ...]]] = set()
    single_raw: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)

    for tx in ref_txs:
        if tx.is_multi_exon:
            multi_stranded.add((tx.chrom, tx.strand, tx.intron_chain))
            multi_unstranded.add((tx.chrom, tx.intron_chain))
        else:
            single_raw[(tx.chrom, tx.strand)].append((tx.start, tx.end))

    single_map: dict[tuple[str, str], SingleExonBucket] = {
        k: _build_single_exon_bucket(ivs) for k, ivs in single_raw.items()
    }
    return multi_stranded, multi_unstranded, single_map


def match_transcript(
    tx: Transcript,
    multi_stranded: set[tuple[str, str, tuple[tuple[int, int], ...]]],
    multi_unstranded: set[tuple[str, tuple[tuple[int, int], ...]]],
    single_map: dict[tuple[str, str], SingleExonBucket] | dict[tuple[str, str], list[tuple[int, int]]],
) -> bool:
    if tx.is_multi_exon:
        if tx.strand in ("+", "-"):
            return (tx.chrom, tx.strand, tx.intron_chain) in multi_stranded
        return (tx.chrom, tx.intron_chain) in multi_unstranded
    return _single_exon_match(tx, single_map)


def _attach_sample_gtf_scores(
    cand_gtf: Path,
    cands: list[Transcript],
    chrs: set[str] | None = None,
) -> None:
    """Transfer constituent per-sample cov/score abundances onto stringtie --merge constant-score GTFs."""
    if not cands:
        return
    uniq_scores = {round(t.score, 6) for t in cands}
    if len(uniq_scores) > 1:
        return
    sample_gtfs = sorted(cand_gtf.parent.glob("sample_*.gtf"))
    if not sample_gtfs:
        return
    chain_scores_s: dict[tuple[str, str, tuple[tuple[int, int], ...]], float] = {}
    chain_scores_u: dict[tuple[str, tuple[tuple[int, int], ...]], float] = {}
    single_by_cs: dict[tuple[str, str], list[tuple[int, int, float]]] = defaultdict(list)
    for sg in sample_gtfs:
        for stx in parse_gtf_transcripts(sg, chrs=chrs):
            sc = float(stx.score)
            if stx.is_multi_exon:
                ks = (stx.chrom, stx.strand, stx.intron_chain)
                if sc > chain_scores_s.get(ks, -1.0):
                    chain_scores_s[ks] = sc
                ku = (stx.chrom, stx.intron_chain)
                if sc > chain_scores_u.get(ku, -1.0):
                    chain_scores_u[ku] = sc
            else:
                single_by_cs[(stx.chrom, stx.strand)].append((stx.start, stx.end, sc))
                single_by_cs[(stx.chrom, ".")].append((stx.start, stx.end, sc))
    # Sort single-exon intervals for binary-search overlap lookup
    single_starts: dict[tuple[str, str], list[int]] = {}
    for k, ivs in single_by_cs.items():
        ivs.sort()
        single_starts[k] = [x[0] for x in ivs]

    for tx in cands:
        if tx.is_multi_exon:
            sc = chain_scores_s.get((tx.chrom, tx.strand, tx.intron_chain))
            if sc is None:
                sc = chain_scores_u.get((tx.chrom, tx.intron_chain), 0.0)
            tx.score = sc
        else:
            key = (tx.chrom, tx.strand)
            ivs = single_by_cs.get(key) or single_by_cs.get((tx.chrom, "."), [])
            sts = single_starts.get(key) or single_starts.get((tx.chrom, "."), [])
            best = 0.0
            if ivs:
                idx = bisect.bisect_left(sts, tx.start)
                for j in range(max(0, idx - 8), min(len(ivs), idx + 8)):
                    s0, e0, sc = ivs[j]
                    if s0 <= tx.end and e0 >= tx.start and sc > best:
                        best = sc
            tx.score = best


def compute_pr_curve_from_scored_gtf(
    cand_gtf: Path,
    ref_txs: list[Transcript],
    chrs: set[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Rank unique predicted transcripts by score descending to compute full-recall PR curve & AUC-PR."""
    cands = parse_gtf_transcripts(cand_gtf, chrs=chrs)
    if not cands or not ref_txs:
        return np.array([0.0]), np.array([0.0]), 0.0
    _attach_sample_gtf_scores(cand_gtf, cands, chrs=chrs)

    multi_s, multi_u, single_map = build_ref_match_sets(ref_txs)
    # Total unique reference targets
    n_ref = len(multi_s) + sum(len(v) for v in single_map.values())
    if n_ref == 0:
        return np.array([0.0]), np.array([0.0]), 0.0

    # Deduplicate multi-exon candidates on identical intron chain keeping highest score
    best_by_key: dict[Any, Transcript] = {}
    for tx in cands:
        key = (tx.chrom, tx.strand, tx.intron_chain) if tx.is_multi_exon else (tx.chrom, tx.strand, tx.start, tx.end)
        prev = best_by_key.get(key)
        if prev is None or tx.score > prev.score:
            best_by_key[key] = tx

    ranked = sorted(best_by_key.values(), key=lambda t: t.score, reverse=True)
    tp_cum = 0
    recalls = [0.0]
    precisions = [1.0]
    seen_matched_ref_chains: set[Any] = set()
    seen_single_targets: set[tuple[str, str, int, int]] = set()

    for idx, tx in enumerate(ranked, start=1):
        if tx.is_multi_exon:
            is_tp = match_transcript(tx, multi_s, multi_u, single_map)
            if is_tp:
                rk = (tx.chrom, tx.strand, tx.intron_chain)
                if rk in seen_matched_ref_chains:
                    is_tp = False
                else:
                    seen_matched_ref_chains.add(rk)
        else:
            sk = _find_single_exon_match(tx, single_map)
            if sk is not None and sk not in seen_single_targets:
                seen_single_targets.add(sk)
                is_tp = True
            else:
                is_tp = False
        if is_tp:
            tp_cum += 1
        rec = tp_cum / n_ref
        prec = tp_cum / idx
        recalls.append(rec)
        precisions.append(prec)

    r_arr = np.asarray(recalls, dtype=float)
    p_arr = np.asarray(precisions, dtype=float)
    # Monotonic precision envelope (standard interpolated PR-AUC)
    for i in range(len(p_arr) - 2, -1, -1):
        p_arr[i] = max(p_arr[i], p_arr[i + 1])
    auc_pr = float(auc(r_arr, p_arr))
    return r_arr, p_arr, round(auc_pr, 4)


def compute_pr_curve_from_sweep_dir(
    sweep_dir: Path,
    ref_txs: list[Transcript],
    chrs: set[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Aggregate operating points across threshold-sweep subdirectories (e.g., cov_0.1/assembly.gtf)."""
    gtfs = sorted(sweep_dir.glob("*/assembly.gtf"))
    if not gtfs:
        return np.array([0.0]), np.array([0.0]), 0.0
    multi_s, multi_u, single_map = build_ref_match_sets(ref_txs)
    n_ref = len(multi_s) + sum(len(v) for v in single_map.values())
    if n_ref == 0:
        return np.array([0.0]), np.array([0.0]), 0.0

    pts: list[tuple[float, float]] = []
    for g in gtfs:
        txs = parse_gtf_transcripts(g, chrs=chrs)
        if not txs:
            continue
        # Deduplicate multi-exon transcripts by intron chain (matching compute_pr_curve_from_scored_gtf)
        best_by_key: dict[Any, Transcript] = {}
        for tx in txs:
            key = (tx.chrom, tx.strand, tx.intron_chain) if tx.is_multi_exon else (tx.chrom, tx.strand, tx.start, tx.end)
            prev = best_by_key.get(key)
            if prev is None or tx.score > prev.score:
                best_by_key[key] = tx
        dedup_txs = list(best_by_key.values())
        seen_matched_ref_chains: set[Any] = set()
        seen_single_targets: set[tuple[str, str, int, int]] = set()
        tp = 0
        for tx in dedup_txs:
            if tx.is_multi_exon:
                is_tp = match_transcript(tx, multi_s, multi_u, single_map)
                if is_tp:
                    rk = (tx.chrom, tx.strand, tx.intron_chain)
                    if rk in seen_matched_ref_chains:
                        is_tp = False
                    else:
                        seen_matched_ref_chains.add(rk)
            else:
                sk = _find_single_exon_match(tx, single_map)
                if sk is not None and sk not in seen_single_targets:
                    seen_single_targets.add(sk)
                    is_tp = True
                else:
                    is_tp = False
            if is_tp:
                tp += 1
        pts.append((tp / n_ref, tp / len(dedup_txs)))

    if not pts:
        return np.array([0.0]), np.array([0.0]), 0.0
    pts.sort(key=lambda x: (x[0], -x[1]))
    r_arr = np.asarray([0.0] + [p[0] for p in pts], dtype=float)
    p_arr = np.asarray([1.0] + [p[1] for p in pts], dtype=float)
    for i in range(len(p_arr) - 2, -1, -1):
        p_arr[i] = max(p_arr[i], p_arr[i + 1])
    auc_pr = float(auc(r_arr, p_arr))
    return r_arr, p_arr, round(auc_pr, 4)


def load_peak_intervals(
    bed_path: Path,
    chrs: set[str] | None = None,
    use_polyasite_rep: bool = False,
) -> dict[tuple[str, str], tuple[list[int], list[int]]]:
    """Load BED/BED.GZ/GFF/GTF peak intervals indexed by (chrom, strand) -> sorted (starts, ends)."""
    raw: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    with open_text(bed_path) as fh:
        for line in fh:
            if not line or line.startswith("#") or line.startswith("track"):
                continue
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 3:
                continue
            # Detect GTF/GFF vs BED
            is_gff = len(cols) >= 8 and cols[6] in ("+", "-", ".") and not cols[1].isdigit()
            if is_gff:
                chrom = cols[0]
                st = int(cols[3])
                en = int(cols[4])
                strand = cols[6]
            else:
                chrom = cols[0]
                if chrom == "MT":
                    chrom = "chrM"
                elif not chrom.startswith("chr") and (chrom.isdigit() or chrom in {"X", "Y", "M", "2L", "2R", "3L", "3R", "4"}):
                    chrom = "chr" + chrom
                st = int(cols[1]) + 1
                en = int(cols[2])
                strand = cols[5] if len(cols) >= 6 and cols[5] in ("+", "-") else "."
                if use_polyasite_rep and len(cols) >= 4:
                    # PolyASite 2.0 col 4 is often "<chrom>:<pos>:<strand>" or cluster representative pos
                    parts = cols[3].split(":")
                    if len(parts) >= 2 and parts[1].isdigit():
                        rep = int(parts[1])
                        st, en = rep, rep
            if chrs is not None and chrom not in chrs:
                continue
            if st > en:
                st, en = en, st
            raw[(chrom, strand)].append((st, en))

    indexed: dict[tuple[str, str], tuple[list[int], list[int]]] = {}
    for k, intervals in raw.items():
        intervals.sort()
        indexed[k] = ([x[0] for x in intervals], [x[1] for x in intervals])
    return indexed


def min_dist_to_intervals(pos: int, starts: list[int], ends: list[int]) -> int | None:
    if not starts:
        return None
    idx = bisect.bisect_left(starts, pos)
    best: int | None = None
    for j in range(max(0, idx - 3), min(len(starts), idx + 3)):
        st, en = starts[j], ends[j]
        if st <= pos <= en:
            return 0
        d = min(abs(pos - st), abs(pos - en))
        if best is None or d < best:
            best = d
    return best


def eval_tss_precision(
    pred_txs: list[Transcript],
    tss_peaks: dict[tuple[str, str], tuple[list[int], list[int]]],
) -> dict[str, Any]:
    if not pred_txs or not tss_peaks:
        return {}
    dists: list[int] = []
    for tx in pred_txs:
        key = (tx.chrom, tx.strand)
        starts, ends = tss_peaks.get(key, ([], []))
        if tx.strand == ".":
            # Check +, -, and unstranded "." peaks when transcript is unstranded
            cand_d = [
                d for d in (
                    min_dist_to_intervals(tx.tss, *tss_peaks.get((tx.chrom, "+"), ([], []))),
                    min_dist_to_intervals(tx.tss, *tss_peaks.get((tx.chrom, "-"), ([], []))),
                    min_dist_to_intervals(tx.tss, *tss_peaks.get((tx.chrom, "."), ([], []))),
                )
                if d is not None
            ]
            d = min(cand_d) if cand_d else None
        else:
            # Check both strand-specific peaks and unstranded/bidirectional "." peaks (e.g. ENCODE PRO-cap)
            cand_d = [
                d for d in (
                    min_dist_to_intervals(tx.tss, *tss_peaks.get((tx.chrom, tx.strand), ([], []))),
                    min_dist_to_intervals(tx.tss, *tss_peaks.get((tx.chrom, "."), ([], []))),
                )
                if d is not None
            ]
            d = min(cand_d) if cand_d else None
        if d is not None:
            dists.append(d)

    if not dists:
        return {}
    arr = np.asarray(dists, dtype=float)
    return {
        "tss_n_eval": int(len(arr)),
        "tss_pct_within_50bp": round(float(np.mean(arr <= 50.0) * 100.0), 2),
        "tss_pct_within_100bp": round(float(np.mean(arr <= 100.0) * 100.0), 2),
        "tss_median_dist_bp": round(float(np.median(arr)), 1),
    }


def eval_tes_precision(
    pred_txs: list[Transcript],
    polya_peaks: dict[tuple[str, str], tuple[list[int], list[int]]],
) -> dict[str, Any]:
    """Evaluate mature TES precision within +/-50 bp and check zero post-PAS readthrough dragging."""
    if not pred_txs or not polya_peaks:
        return {}
    dists: list[int] = []
    readthrough_drag_cnt = 0
    near_pas_cnt = 0

    for tx in pred_txs:
        if tx.strand == ".":
            best_d: int | None = None
            best_starts: list[int] = []
            best_ends: list[int] = []
            best_strand = "+"
            for cand_strand in ("+", "-", "."):
                c_starts, c_ends = polya_peaks.get((tx.chrom, cand_strand), ([], []))
                cand_d = min_dist_to_intervals(tx.tes, c_starts, c_ends)
                if cand_d is not None and (best_d is None or cand_d < best_d):
                    best_d = cand_d
                    best_starts = c_starts
                    best_ends = c_ends
                    best_strand = cand_strand
            if best_d is None:
                continue
            d = best_d
            starts, ends = best_starts, best_ends
            match_strand = best_strand
        else:
            starts, ends = polya_peaks.get((tx.chrom, tx.strand), ([], []))
            match_strand = tx.strand
            if not starts:
                starts, ends = polya_peaks.get((tx.chrom, "."), ([], []))
            if not starts:
                continue
            d = min_dist_to_intervals(tx.tes, starts, ends)

        if d is not None:
            dists.append(d)

        # Check downstream readthrough drag relative to nearest PolyASite within [-500, +5000]
        idx = bisect.bisect_left(starts, tx.tes)
        best_signed: int | None = None
        for j in range(max(0, idx - 5), min(len(starts), idx + 5)):
            mid = (starts[j] + ends[j]) // 2
            signed_down = (tx.tes - mid) if match_strand != "-" else (mid - tx.tes)
            if -500 <= signed_down <= 5000:
                if best_signed is None or abs(signed_down) < abs(best_signed):
                    best_signed = signed_down
        if best_signed is not None:
            near_pas_cnt += 1
            if best_signed > 200:
                readthrough_drag_cnt += 1

    if not dists:
        return {}
    arr = np.asarray(dists, dtype=float)
    return {
        "tes_n_eval": int(len(arr)),
        "tes_pct_within_50bp": round(float(np.mean(arr <= 50.0) * 100.0), 2),
        "tes_pct_within_100bp": round(float(np.mean(arr <= 100.0) * 100.0), 2),
        "tes_median_dist_bp": round(float(np.median(arr)), 1),
        "tes_readthrough_drag_pct": round(readthrough_drag_cnt / max(1, near_pas_cnt) * 100.0, 2),
    }


def eval_chimeric_fusion_rate(pred_txs: list[Transcript], ref_txs: list[Transcript]) -> dict[str, Any]:
    """Compute % of multi-exon assembled transcripts overlapping >=2 distinct non-overlapping same-strand ref genes."""
    multi = [tx for tx in pred_txs if tx.is_multi_exon]
    if not multi or not ref_txs:
        return {"multi_exon_total": len(multi), "chimeric_fusion_count": 0, "chimeric_fusion_rate_pct": 0.0}

    # Build disjoint same-strand reference gene clusters
    by_chr_strand: dict[tuple[str, str], list[tuple[int, int, str]]] = defaultdict(list)
    for r in ref_txs:
        if r.strand in ("+", "-"):
            by_chr_strand[(r.chrom, r.strand)].append((r.start, r.end, r.gene_id))

    gene_clusters: dict[tuple[str, str], list[tuple[int, int]]] = {}
    cluster_starts: dict[tuple[str, str], list[int]] = {}
    for k, spans in by_chr_strand.items():
        spans.sort()
        merged: list[tuple[int, int]] = []
        for st, en, _ in spans:
            if not merged or st > merged[-1][1]:
                merged.append((st, en))
            else:
                merged[-1] = (merged[-1][0], max(merged[-1][1], en))
        gene_clusters[k] = merged
        cluster_starts[k] = [x[0] for x in merged]

    fusions = 0
    for tx in multi:
        if tx.strand not in ("+", "-"):
            continue
        k = (tx.chrom, tx.strand)
        clusters = gene_clusters.get(k)
        cstarts = cluster_starts.get(k)
        if not clusters or not cstarts:
            continue
        # Find clusters overlapping any exon of tx by >= 1 bp
        lo = bisect.bisect_left(cstarts, tx.start)
        lo = max(0, lo - 1)
        hit_clusters: set[int] = set()
        for ci in range(lo, len(clusters)):
            cst, cen = clusters[ci]
            if cst > tx.end:
                break
            if cen < tx.start:
                continue
            for est, een in tx.exons:
                if min(een, cen) - max(est, cst) + 1 >= 25:
                    hit_clusters.add(ci)
                    break
            if len(hit_clusters) >= 2:
                fusions += 1
                break

    return {
        "multi_exon_total": len(multi),
        "chimeric_fusion_count": fusions,
        "chimeric_fusion_rate_pct": round(fusions / max(1, len(multi)) * 100.0, 2),
    }


def eval_nascent_tus(
    pred_gtf: Path,
    truth_path: Path,
    chrs: set[str] | None = None,
    min_jaccard: float = 0.1,
) -> dict[str, Any]:
    """Evaluate nascent-only TUs (N=0 or <out>.nascent.gtf) against PRO-cap/CAGE-anchored active TUs."""
    preds = parse_gtf_transcripts(pred_gtf, chrs=chrs)
    if str(truth_path).endswith((".gtf", ".gtf.gz", ".gff", ".gff.gz")):
        truth_txs = parse_gtf_transcripts(truth_path, chrs=chrs)
        truth_by_cs: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
        for t in truth_txs:
            truth_by_cs[(t.chrom, t.strand)].append((t.start, t.end))
    else:
        peaks = load_peak_intervals(truth_path, chrs=chrs)
        truth_by_cs = {k: list(zip(v[0], v[1])) for k, v in peaks.items()}

    n_truth = sum(len(v) for v in truth_by_cs.values())
    if not preds or n_truth == 0:
        return {"nascent_pred": len(preds), "nascent_truth": n_truth, "nascent_sn": 0.0, "nascent_pr": 0.0, "nascent_f1": 0.0}

    for k in truth_by_cs:
        truth_by_cs[k].sort()
    truth_starts = {k: [x[0] for x in v] for k, v in truth_by_cs.items()}

    matched_truth: set[tuple[str, str, int]] = set()
    tp_pred = 0
    for tx in preds:
        keys: list[tuple[str, str]] = []
        if tx.strand in ("+", "-"):
            if (tx.chrom, tx.strand) in truth_by_cs:
                keys.append((tx.chrom, tx.strand))
            if (tx.chrom, ".") in truth_by_cs:
                keys.append((tx.chrom, "."))
        else:
            for st_key in ("+", "-", "."):
                if (tx.chrom, st_key) in truth_by_cs:
                    keys.append((tx.chrom, st_key))
        if not keys:
            continue
        hit = False
        for k in keys:
            tlist = truth_by_cs[k]
            tstarts = truth_starts[k]
            idx = max(0, bisect.bisect_left(tstarts, tx.start - 5000) - 1)
            for ti in range(idx, len(tlist)):
                tst, ten = tlist[ti]
                if tst > tx.end + 500:
                    break
                ov = min(tx.end, ten) - max(tx.start, tst) + 1
                if ov > 0:
                    union = max(tx.end, ten) - min(tx.start, tst) + 1
                    if k[1] == ".":
                        tss_dist = min(abs(tx.tss - tst), abs(tx.tss - ten))
                    else:
                        tss_dist = abs(tx.tss - (tst if tx.strand != "-" else ten))
                    if ov / union >= min_jaccard or tss_dist <= 500:
                        hit = True
                        matched_truth.add((k[0], k[1], ti))
        if hit:
            tp_pred += 1

    sn = len(matched_truth) / n_truth * 100.0
    pr = tp_pred / len(preds) * 100.0
    f1 = (2.0 * sn * pr / (sn + pr)) if (sn + pr) > 0 else 0.0
    return {
        "nascent_pred": len(preds),
        "nascent_truth": n_truth,
        "nascent_sn": round(sn, 2),
        "nascent_pr": round(pr, 2),
        "nascent_f1": round(f1, 2),
    }


def eval_one_of_n_recall(
    pred_txs: list[Transcript],
    one_of_n_txs: list[Transcript],
) -> dict[str, Any]:
    """Compute recall on 1-of-N cell-type-specific reference/PacBio isoforms."""
    if not one_of_n_txs:
        return {}
    multi_p, multi_pu, single_p = build_ref_match_sets(pred_txs)
    hits = sum(1 for tx in one_of_n_txs if match_transcript(tx, multi_p, multi_pu, single_p))
    return {
        "one_of_n_total": len(one_of_n_txs),
        "one_of_n_recalled": hits,
        "one_of_n_recall_pct": round(hits / len(one_of_n_txs) * 100.0, 2),
    }


def derive_one_of_n_truth(sample_gtfs: list[Path], chrs: set[str] | None = None) -> list[Transcript]:
    """Keep multi-exon intron chains appearing in exactly 1 cell line / sample group (true 1-of-N cell-specific isoforms)."""
    # Group replicates belonging to the same cell line when organized as .../<cell_line>/pacbio/<exp>/<file>
    grouped: dict[str, list[Path]] = defaultdict(list)
    for g in sample_gtfs:
        parts = g.parts
        if "pacbio" in parts:
            pb_idx = parts.index("pacbio")
            group_key = parts[pb_idx - 1] if pb_idx > 0 else str(g)
        else:
            group_key = str(g)
        grouped[group_key].append(g)

    chain_counts: dict[tuple[str, str, tuple[tuple[int, int], ...]], int] = defaultdict(int)
    chain_rep: dict[tuple[str, str, tuple[tuple[int, int], ...]], Transcript] = {}
    for _, gtfs in sorted(grouped.items()):
        seen_in_group: set[tuple[str, str, tuple[tuple[int, int], ...]]] = set()
        for g in gtfs:
            txs = parse_gtf_transcripts(g, chrs=chrs)
            for tx in txs:
                if not tx.is_multi_exon:
                    continue
                k = (tx.chrom, tx.strand, tx.intron_chain)
                if k not in seen_in_group:
                    seen_in_group.add(k)
                    chain_counts[k] += 1
                    chain_rep.setdefault(k, tx)
    return [chain_rep[k] for k, cnt in chain_counts.items() if cnt == 1]


_BIOTYPE_PRIORITY: dict[str, int] = {"protein_coding": 3, "lncRNA": 2, "other": 1}
_BIOTYPE_ORDER: tuple[str, ...] = ("protein_coding", "lncRNA", "other")
_LNC_CONTEXTS: tuple[str, ...] = ("intergenic", "divergent", "antisense", "sense", "proximal_other")


def _classify_biotype(tx: Transcript) -> str:
    if tx.gene_type == "lncRNA" or tx.transcript_type == "lncRNA":
        return "lncRNA"
    if tx.gene_type == "protein_coding" or (not tx.gene_type and tx.transcript_type == "protein_coding"):
        return "protein_coding"
    return "other"


def _exon_stratum(tx: Transcript) -> str:
    n = len(tx.exons)
    if n <= 1:
        return "1ex"
    if n == 2:
        return "2ex"
    return "3plus_ex"


def _merge_intervals(spans: list[tuple[int, int]]) -> tuple[list[int], list[int]]:
    if not spans:
        return [], []
    spans_sorted = sorted(spans)
    m_starts: list[int] = [spans_sorted[0][0]]
    m_ends: list[int] = [spans_sorted[0][1]]
    for st, en in spans_sorted[1:]:
        if st <= m_ends[-1]:
            if en > m_ends[-1]:
                m_ends[-1] = en
        else:
            m_starts.append(st)
            m_ends.append(en)
    return m_starts, m_ends


def _interval_overlaps_merged(st: int, en: int, m_starts: list[int], m_ends: list[int]) -> bool:
    if not m_starts or st > en:
        return False
    idx = bisect.bisect_right(m_starts, en) - 1
    return idx >= 0 and m_ends[idx] >= st


@dataclass
class BiotypeRefIndex:
    ref_txs: list[Transcript]
    ref_biotypes: list[str]
    ref_strata: list[str]
    ref_lnc_contexts: list[str | None]
    biotype_available: bool
    n_ref_total: int
    n_ref_1ex: int
    n_ref_lncrna: int
    n_ref_pc: int
    n_ref_other: int
    ref_counts_by_bio_stratum: dict[tuple[str, str], int]
    ref_counts_by_lnc_ctx: dict[str, int]
    ref_multi_stranded_bio: dict[tuple[str, str, tuple[tuple[int, int], ...]], str]
    ref_multi_unstranded_bio: dict[tuple[str, tuple[tuple[int, int], ...]], str]
    ref_single_map: dict[tuple[str, str], SingleExonBucket]
    ref_single_bio: dict[tuple[str, str, int, int], str]
    ref_exons_merged: dict[tuple[str, str, str], tuple[list[int], list[int]]]
    ref_spans_merged: dict[tuple[str, str, str], tuple[list[int], list[int]]]
    ref_all_spans_merged: dict[tuple[str, str], tuple[list[int], list[int]]]


def _classify_lnc_context(
    lnc: Transcript,
    pc_spans_by_cs: dict[tuple[str, str], tuple[list[int], list[int]]],
    pc_tss_by_cs: dict[tuple[str, str], list[int]],
) -> str:
    opp = "-" if lnc.strand == "+" else ("+" if lnc.strand == "-" else "")
    if lnc.strand in ("+", "-"):
        s_starts, s_ends = pc_spans_by_cs.get((lnc.chrom, lnc.strand), ([], []))
        if _interval_overlaps_merged(lnc.start, lnc.end, s_starts, s_ends):
            return "sense"
    if opp:
        o_starts, o_ends = pc_spans_by_cs.get((lnc.chrom, opp), ([], []))
        if _interval_overlaps_merged(lnc.start, lnc.end, o_starts, o_ends):
            return "antisense"
        tss_list = pc_tss_by_cs.get((lnc.chrom, opp), [])
        if tss_list:
            if lnc.strand == "-":
                # pc(+)/lnc(-): 0 <= pc.tss - lnc.tss <= 2000
                lo = bisect.bisect_left(tss_list, lnc.tss)
                if lo < len(tss_list) and tss_list[lo] <= lnc.tss + 2000:
                    return "divergent"
            else:
                # pc(-)/lnc(+): 0 <= lnc.tss - pc.tss <= 2000
                lo = bisect.bisect_left(tss_list, lnc.tss - 2000)
                if lo < len(tss_list) and tss_list[lo] <= lnc.tss:
                    return "divergent"
    for st_k in ("+", "-"):
        p_starts, p_ends = pc_spans_by_cs.get((lnc.chrom, st_k), ([], []))
        if _interval_overlaps_merged(lnc.start - 2000, lnc.end + 2000, p_starts, p_ends):
            return "proximal_other"
    return "intergenic"


def _pick_higher_priority_bio(existing: str | None, candidate: str) -> str:
    if existing is None:
        return candidate
    if _BIOTYPE_PRIORITY.get(candidate, 0) > _BIOTYPE_PRIORITY.get(existing, 0):
        return candidate
    return existing


def build_biotype_ref_index(ref_txs: list[Transcript]) -> BiotypeRefIndex:
    ref_biotypes: list[str] = []
    ref_strata: list[str] = []
    n_ref_1ex = 0
    n_ref_lncrna = 0
    n_ref_pc = 0
    n_ref_other = 0
    counts_bs: dict[tuple[str, str], int] = defaultdict(int)

    multi_s_bio: dict[tuple[str, str, tuple[tuple[int, int], ...]], str] = {}
    multi_u_bio: dict[tuple[str, tuple[tuple[int, int], ...]], str] = {}
    single_raw: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    single_bio: dict[tuple[str, str, int, int], str] = {}

    raw_exons: dict[tuple[str, str, str], list[tuple[int, int]]] = defaultdict(list)
    raw_spans: dict[tuple[str, str, str], list[tuple[int, int]]] = defaultdict(list)
    raw_all_spans: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    pc_tss_raw: dict[tuple[str, str], list[int]] = defaultdict(list)

    for tx in ref_txs:
        bio = _classify_biotype(tx)
        strat = _exon_stratum(tx)
        ref_biotypes.append(bio)
        ref_strata.append(strat)
        counts_bs[(bio, strat)] += 1
        if strat == "1ex":
            n_ref_1ex += 1
        if bio == "lncRNA":
            n_ref_lncrna += 1
        elif bio == "protein_coding":
            n_ref_pc += 1
            if tx.strand in ("+", "-"):
                pc_tss_raw[(tx.chrom, tx.strand)].append(tx.tss)
        else:
            n_ref_other += 1

        if tx.is_multi_exon:
            ks = (tx.chrom, tx.strand, tx.intron_chain)
            multi_s_bio[ks] = _pick_higher_priority_bio(multi_s_bio.get(ks), bio)
            ku = (tx.chrom, tx.intron_chain)
            multi_u_bio[ku] = _pick_higher_priority_bio(multi_u_bio.get(ku), bio)
        else:
            single_raw[(tx.chrom, tx.strand)].append((tx.start, tx.end))
            sk = (tx.chrom, tx.strand, tx.start, tx.end)
            single_bio[sk] = _pick_higher_priority_bio(single_bio.get(sk), bio)

        raw_spans[(tx.chrom, tx.strand, bio)].append((tx.start, tx.end))
        raw_all_spans[(tx.chrom, tx.strand)].append((tx.start, tx.end))
        for est, een in tx.exons:
            raw_exons[(tx.chrom, tx.strand, bio)].append((est, een))

    single_map = {k: _build_single_exon_bucket(ivs) for k, ivs in single_raw.items()}
    exons_merged = {k: _merge_intervals(ivs) for k, ivs in raw_exons.items()}
    spans_merged = {k: _merge_intervals(ivs) for k, ivs in raw_spans.items()}
    all_spans_merged = {k: _merge_intervals(ivs) for k, ivs in raw_all_spans.items()}

    pc_spans_by_cs: dict[tuple[str, str], tuple[list[int], list[int]]] = {
        (chrom, strand): merged
        for (chrom, strand, bio), merged in spans_merged.items()
        if bio == "protein_coding"
    }
    pc_tss_by_cs: dict[tuple[str, str], list[int]] = {k: sorted(v) for k, v in pc_tss_raw.items()}

    biotype_available = (n_ref_lncrna > 0) or (n_ref_pc > 0)
    ref_lnc_contexts: list[str | None] = []
    counts_lnc_ctx: dict[str, int] = {ctx: 0 for ctx in _LNC_CONTEXTS}
    if biotype_available:
        for tx, bio in zip(ref_txs, ref_biotypes):
            if bio == "lncRNA":
                ctx = _classify_lnc_context(tx, pc_spans_by_cs, pc_tss_by_cs)
                ref_lnc_contexts.append(ctx)
                counts_lnc_ctx[ctx] += 1
            else:
                ref_lnc_contexts.append(None)
    else:
        ref_lnc_contexts = [None] * len(ref_txs)

    return BiotypeRefIndex(
        ref_txs=ref_txs,
        ref_biotypes=ref_biotypes,
        ref_strata=ref_strata,
        ref_lnc_contexts=ref_lnc_contexts,
        biotype_available=biotype_available,
        n_ref_total=len(ref_txs),
        n_ref_1ex=n_ref_1ex,
        n_ref_lncrna=n_ref_lncrna,
        n_ref_pc=n_ref_pc,
        n_ref_other=n_ref_other,
        ref_counts_by_bio_stratum=dict(counts_bs),
        ref_counts_by_lnc_ctx=counts_lnc_ctx,
        ref_multi_stranded_bio=multi_s_bio,
        ref_multi_unstranded_bio=multi_u_bio,
        ref_single_map=single_map,
        ref_single_bio=single_bio,
        ref_exons_merged=exons_merged,
        ref_spans_merged=spans_merged,
        ref_all_spans_merged=all_spans_merged,
    )


def _assign_pred_locus_biotype(
    pred: Transcript,
    matched_bio: str | None,
    ref_idx: BiotypeRefIndex,
) -> str:
    if matched_bio is not None:
        return matched_bio
    strands_to_check = (pred.strand,) if pred.strand in ("+", "-") else ("+", "-")
    for bio in _BIOTYPE_ORDER:
        for st_k in strands_to_check:
            ex_starts, ex_ends = ref_idx.ref_exons_merged.get((pred.chrom, st_k, bio), ([], []))
            if ex_starts:
                for est, een in pred.exons:
                    if _interval_overlaps_merged(est, een, ex_starts, ex_ends):
                        return bio
    for bio in _BIOTYPE_ORDER:
        for st_k in strands_to_check:
            sp_starts, sp_ends = ref_idx.ref_spans_merged.get((pred.chrom, st_k, bio), ([], []))
            if _interval_overlaps_merged(pred.start, pred.end, sp_starts, sp_ends):
                return bio
    if pred.strand in ("+", "-"):
        opp = "-" if pred.strand == "+" else "+"
        opp_starts, opp_ends = ref_idx.ref_all_spans_merged.get((pred.chrom, opp), ([], []))
        if _interval_overlaps_merged(pred.start, pred.end, opp_starts, opp_ends):
            return "unannotated_antisense"
    return "intergenic_unannotated"


def _pct(num: int, den: int) -> float | None:
    if den <= 0:
        return None
    return round(num / den * 100.0, 2)


def _pct_zero(num: int, den: int) -> float:
    if den <= 0:
        return 0.0
    return round(num / den * 100.0, 2)


def _f1_pct(sn: float | None, pr: float | None) -> float | None:
    if sn is None or pr is None:
        return None
    if sn + pr <= 0.0:
        return 0.0
    return round(2.0 * sn * pr / (sn + pr), 2)


def eval_biotype_stratified_detailed(
    pred_txs: list[Transcript],
    ref_txs: list[Transcript],
    ref_index: BiotypeRefIndex | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute explicit single-exon metrics and biotype/exon/context stratification metrics."""
    idx = ref_index if ref_index is not None else build_biotype_ref_index(ref_txs)

    # Index predictions for reference recall evaluation
    pred_multi_stranded: set[tuple[str, str, tuple[tuple[int, int], ...]]] = set()
    pred_multi_dot: set[tuple[str, tuple[tuple[int, int], ...]]] = set()
    pred_multi_all_unstranded: set[tuple[str, tuple[tuple[int, int], ...]]] = set()
    pred_single_raw: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    n_pred_1ex = 0

    for p in pred_txs:
        if p.is_multi_exon:
            if p.strand in ("+", "-"):
                pred_multi_stranded.add((p.chrom, p.strand, p.intron_chain))
            else:
                pred_multi_dot.add((p.chrom, p.intron_chain))
            pred_multi_all_unstranded.add((p.chrom, p.intron_chain))
        else:
            n_pred_1ex += 1
            pred_single_raw[(p.chrom, p.strand)].append((p.start, p.end))

    pred_single_map = {k: _build_single_exon_bucket(ivs) for k, ivs in pred_single_raw.items()}

    # 1. Reference-level recall (unique reference transcripts)
    se_ref_matched = 0
    tp_by_bio: dict[str, int] = defaultdict(int)
    tp_by_bio_stratum: dict[tuple[str, str], int] = defaultdict(int)
    tp_by_lnc_ctx: dict[str, int] = defaultdict(int)

    for r, bio, strat, ctx in zip(idx.ref_txs, idx.ref_biotypes, idx.ref_strata, idx.ref_lnc_contexts):
        if r.is_multi_exon:
            if r.strand in ("+", "-"):
                matched = (r.chrom, r.strand, r.intron_chain) in pred_multi_stranded or (
                    (r.chrom, r.intron_chain) in pred_multi_dot
                )
            else:
                matched = (r.chrom, r.intron_chain) in pred_multi_all_unstranded
        else:
            matched = _find_single_exon_match(r, pred_single_map) is not None
            if matched:
                se_ref_matched += 1

        if matched and idx.biotype_available:
            tp_by_bio[bio] += 1
            tp_by_bio_stratum[(bio, strat)] += 1
            if ctx is not None:
                tp_by_lnc_ctx[ctx] += 1

    # 2. Prediction-level precision (SE + Loc_Pr%)
    se_pred_matched = 0
    locus_pred_total: dict[str, int] = defaultdict(int)
    locus_pred_tp: dict[str, int] = defaultdict(int)

    for p in pred_txs:
        matched_bio: str | None = None
        if p.is_multi_exon:
            if p.strand in ("+", "-"):
                matched_bio = idx.ref_multi_stranded_bio.get((p.chrom, p.strand, p.intron_chain))
            else:
                matched_bio = idx.ref_multi_unstranded_bio.get((p.chrom, p.intron_chain))
        else:
            sk = _find_single_exon_match(p, idx.ref_single_map)
            if sk is not None:
                se_pred_matched += 1
                matched_bio = idx.ref_single_bio.get(sk)

        if idx.biotype_available:
            loc = _assign_pred_locus_biotype(p, matched_bio, idx)
            locus_pred_total[loc] += 1
            if matched_bio is not None:
                locus_pred_tp[loc] += 1

    se_sn = _pct_zero(se_ref_matched, idx.n_ref_1ex)
    se_pr = _pct_zero(se_pred_matched, n_pred_1ex)
    se_f1 = round(2.0 * se_sn * se_pr / (se_sn + se_pr), 2) if (se_sn + se_pr) > 0.0 else 0.0

    flat: dict[str, Any] = {
        "pred_total": len(pred_txs),
        "se_n_ref": idx.n_ref_1ex,
        "se_n_pred": n_pred_1ex,
        "se_sn": se_sn,
        "se_pr": se_pr,
        "se_f1": se_f1,
        "biotype_stratification_available": idx.biotype_available,
    }

    if not idx.biotype_available:
        flat.update({
            "unannotated_pred_count": None,
            "lncrna_sn": None,
            "lncrna_1ex_sn": None,
            "lncrna_2ex_sn": None,
            "lncrna_3plus_ex_sn": None,
            "lncrna_pr": None,
            "lncrna_f1": None,
            "pc_sn": None,
            "pc_1ex_sn": None,
            "pc_2ex_sn": None,
            "pc_3plus_ex_sn": None,
            "pc_pr": None,
            "pc_f1": None,
            "lnc_to_pc_recall_ratio": None,
            "lnc_ctx_intergenic_sn": None,
            "lnc_ctx_divergent_sn": None,
            "lnc_ctx_antisense_sn": None,
            "lnc_ctx_sense_sn": None,
            "lnc_ctx_proximal_other_sn": None,
        })
        details = {
            **flat,
            "se_ref_matched": se_ref_matched,
            "se_pred_matched": se_pred_matched,
        }
        return flat, details

    lnc_sn = _pct(tp_by_bio["lncRNA"], idx.n_ref_lncrna)
    lnc_1ex_sn = _pct(tp_by_bio_stratum[("lncRNA", "1ex")], idx.ref_counts_by_bio_stratum.get(("lncRNA", "1ex"), 0))
    lnc_2ex_sn = _pct(tp_by_bio_stratum[("lncRNA", "2ex")], idx.ref_counts_by_bio_stratum.get(("lncRNA", "2ex"), 0))
    lnc_3p_sn = _pct(tp_by_bio_stratum[("lncRNA", "3plus_ex")], idx.ref_counts_by_bio_stratum.get(("lncRNA", "3plus_ex"), 0))

    pc_sn = _pct(tp_by_bio["protein_coding"], idx.n_ref_pc)
    pc_1ex_sn = _pct(tp_by_bio_stratum[("protein_coding", "1ex")], idx.ref_counts_by_bio_stratum.get(("protein_coding", "1ex"), 0))
    pc_2ex_sn = _pct(tp_by_bio_stratum[("protein_coding", "2ex")], idx.ref_counts_by_bio_stratum.get(("protein_coding", "2ex"), 0))
    pc_3p_sn = _pct(tp_by_bio_stratum[("protein_coding", "3plus_ex")], idx.ref_counts_by_bio_stratum.get(("protein_coding", "3plus_ex"), 0))

    lnc_pr = _pct_zero(locus_pred_tp["lncRNA"], locus_pred_total["lncRNA"]) if idx.n_ref_lncrna > 0 else None
    pc_pr = _pct_zero(locus_pred_tp["protein_coding"], locus_pred_total["protein_coding"]) if idx.n_ref_pc > 0 else None

    lnc_f1 = _f1_pct(lnc_sn, lnc_pr)
    pc_f1 = _f1_pct(pc_sn, pc_pr)

    ratio = round(lnc_sn / pc_sn, 4) if (lnc_sn is not None and pc_sn is not None and pc_sn > 0.0) else None
    unann_cnt = locus_pred_total["intergenic_unannotated"] + locus_pred_total["unannotated_antisense"]

    flat.update({
        "unannotated_pred_count": unann_cnt,
        "lncrna_sn": lnc_sn,
        "lncrna_1ex_sn": lnc_1ex_sn,
        "lncrna_2ex_sn": lnc_2ex_sn,
        "lncrna_3plus_ex_sn": lnc_3p_sn,
        "lncrna_pr": lnc_pr,
        "lncrna_f1": lnc_f1,
        "pc_sn": pc_sn,
        "pc_1ex_sn": pc_1ex_sn,
        "pc_2ex_sn": pc_2ex_sn,
        "pc_3plus_ex_sn": pc_3p_sn,
        "pc_pr": pc_pr,
        "pc_f1": pc_f1,
        "lnc_to_pc_recall_ratio": ratio,
        "lnc_ctx_intergenic_sn": _pct(tp_by_lnc_ctx["intergenic"], idx.ref_counts_by_lnc_ctx.get("intergenic", 0)),
        "lnc_ctx_divergent_sn": _pct(tp_by_lnc_ctx["divergent"], idx.ref_counts_by_lnc_ctx.get("divergent", 0)),
        "lnc_ctx_antisense_sn": _pct(tp_by_lnc_ctx["antisense"], idx.ref_counts_by_lnc_ctx.get("antisense", 0)),
        "lnc_ctx_sense_sn": _pct(tp_by_lnc_ctx["sense"], idx.ref_counts_by_lnc_ctx.get("sense", 0)),
        "lnc_ctx_proximal_other_sn": _pct(tp_by_lnc_ctx["proximal_other"], idx.ref_counts_by_lnc_ctx.get("proximal_other", 0)),
    })

    details = {
        **flat,
        "se_ref_matched": se_ref_matched,
        "se_pred_matched": se_pred_matched,
        "locus_pred_distribution": {
            "protein_coding": locus_pred_total["protein_coding"],
            "lncRNA": locus_pred_total["lncRNA"],
            "other": locus_pred_total["other"],
            "intergenic_unannotated": locus_pred_total["intergenic_unannotated"],
            "unannotated_antisense": locus_pred_total["unannotated_antisense"],
        },
        "biotypes": {
            "lncRNA": {
                "ref_tx": idx.n_ref_lncrna,
                "tp_ref_tx": tp_by_bio["lncRNA"],
                "tx_recall_pct": lnc_sn,
                "locus_pred_tx": locus_pred_total["lncRNA"],
                "locus_tp_pred": locus_pred_tp["lncRNA"],
                "locus_precision_pct": lnc_pr,
                "locus_f1_pct": lnc_f1,
                "exon_strat": {
                    "1ex": {"ref_tx": idx.ref_counts_by_bio_stratum.get(("lncRNA", "1ex"), 0), "tp_ref_tx": tp_by_bio_stratum[("lncRNA", "1ex")], "recall_pct": lnc_1ex_sn},
                    "2ex": {"ref_tx": idx.ref_counts_by_bio_stratum.get(("lncRNA", "2ex"), 0), "tp_ref_tx": tp_by_bio_stratum[("lncRNA", "2ex")], "recall_pct": lnc_2ex_sn},
                    "3plus_ex": {"ref_tx": idx.ref_counts_by_bio_stratum.get(("lncRNA", "3plus_ex"), 0), "tp_ref_tx": tp_by_bio_stratum[("lncRNA", "3plus_ex")], "recall_pct": lnc_3p_sn},
                },
            },
            "protein_coding": {
                "ref_tx": idx.n_ref_pc,
                "tp_ref_tx": tp_by_bio["protein_coding"],
                "tx_recall_pct": pc_sn,
                "locus_pred_tx": locus_pred_total["protein_coding"],
                "locus_tp_pred": locus_pred_tp["protein_coding"],
                "locus_precision_pct": pc_pr,
                "locus_f1_pct": pc_f1,
                "exon_strat": {
                    "1ex": {"ref_tx": idx.ref_counts_by_bio_stratum.get(("protein_coding", "1ex"), 0), "tp_ref_tx": tp_by_bio_stratum[("protein_coding", "1ex")], "recall_pct": pc_1ex_sn},
                    "2ex": {"ref_tx": idx.ref_counts_by_bio_stratum.get(("protein_coding", "2ex"), 0), "tp_ref_tx": tp_by_bio_stratum[("protein_coding", "2ex")], "recall_pct": pc_2ex_sn},
                    "3plus_ex": {"ref_tx": idx.ref_counts_by_bio_stratum.get(("protein_coding", "3plus_ex"), 0), "tp_ref_tx": tp_by_bio_stratum[("protein_coding", "3plus_ex")], "recall_pct": pc_3p_sn},
                },
            },
            "other": {
                "ref_tx": idx.n_ref_other,
                "tp_ref_tx": tp_by_bio["other"],
                "tx_recall_pct": _pct(tp_by_bio["other"], idx.n_ref_other),
                "locus_pred_tx": locus_pred_total["other"],
                "locus_tp_pred": locus_pred_tp["other"],
                "locus_precision_pct": _pct_zero(locus_pred_tp["other"], locus_pred_total["other"]) if idx.n_ref_other > 0 else None,
            },
        },
        "lnc_context": {
            ctx: {
                "ref_tx": idx.ref_counts_by_lnc_ctx.get(ctx, 0),
                "tp_ref_tx": tp_by_lnc_ctx[ctx],
                "recall_pct": flat[f"lnc_ctx_{ctx}_sn"],
            }
            for ctx in _LNC_CONTEXTS
        },
    }
    return flat, details


def eval_biotype_stratified(
    pred_txs: list[Transcript],
    ref_txs: list[Transcript],
    ref_index: BiotypeRefIndex | None = None,
) -> dict[str, Any]:
    """Evaluate single-exon and biotype/exon/context stratification metrics."""
    flat, _ = eval_biotype_stratified_detailed(pred_txs, ref_txs, ref_index=ref_index)
    return flat


def load_run_meta(tool_dir: Path) -> dict[str, Any]:
    for cand in (tool_dir / "run_meta.json", tool_dir / "confluence.run_meta.json"):
        if cand.exists():
            with cand.open() as fh:
                return json.load(fh)
    return {}


METHOD_DISPLAY: dict[str, str] = {
    "confluence_joint": "Confluence (Joint)",
    "confluence_rna": "Confluence (RNA)",
    "confluence_joint_nofasta": "Confluence (No-FASTA)",
    "confluence_joint_guided": "Confluence (Joint, −G)",
    "confluence_rna_guided": "Confluence (RNA, −G)",
    "confluence_nascent": "Confluence (Nascent)",
    "stringtie_default": "StringTie3",
    "stringtie_total": "StringTie3 (Total)",
    "stringtie_guided": "StringTie3 (−G)",
    "scallop2": "Scallop2",
    "psiclass": "PsiCLASS",
    "aletsch": "Aletsch",
    "homer": "HOMER",
    "grohmm": "groHMM",
}

# Cool arctic/oceanic palette:
# - Confluence variants form a monochromatic dark->light Cobalt Blue ramp
# - Baseline tools use distinct cool hues (Viridian, Amethyst, Cool Plum, Steel Slate)
# - Barplots contrast Confluence's Cobalt ramp against a uniform Cool Slate baseline family
METHOD_COLOR: dict[str, str] = {
    "confluence_nascent": "#05294E",
    "confluence_joint": "#0D4F8B",
    "confluence_joint_guided": "#1B6CB5",
    "confluence_rna": "#328BD4",
    "confluence_rna_guided": "#63ADE8",
    "confluence_joint_nofasta": "#95CAF5",
    "stringtie_default": "#169873",
    "stringtie_total": "#4CC3A2",
    "stringtie_guided": "#0D684E",
    "scallop2": "#6F52B8",
    "psiclass": "#6E7F91",
    "aletsch": "#A63A79",
    "homer": "#8C4287",
    "grohmm": "#8E9EB0",
}

BASELINE_BAR_DARK = "#64748B"
BASELINE_BAR_MID = "#94A3B8"
BASELINE_BAR_LIGHT = "#C2CEDD"
BASELINE_BAR_SINGLE = "#8E9FB2"
CONFLUENCE_BAR_DARK = "#0D4F8B"
CONFLUENCE_BAR_MID = "#328BD4"
CONFLUENCE_BAR_LIGHT = "#85C2F2"

COHORT_TITLES: dict[str, str] = {
    "hepg2_full": "HepG2 (Full Genome)",
    "gm12878_test_chrs": "GM12878 (chr1, chr10, chrX)",
    "hct116_test_chrs": "HCT116 (chr1, chr10, chrX)",
    "hct116_val_chr12": "HCT116 Validation (chr12)",
    "a549_test_chrs": "A549 (chr1, chr10, chrX)",
    "k562_test_chrs": "K562 (chr1, chr10, chrX)",
    "hetero_panel_n12": "Heterogeneous Human Panel (N = 12, chr1, chr10, chrX)",
    "mouse_mesc_full": "Mouse mESC (GRCm39, Full Genome)",
    "drosophila_s2_full": "Drosophila S2 (dm6, Full Genome)",
}


def _disp_name(method: str) -> str:
    return METHOD_DISPLAY.get(method, method.replace("_", " ").title())


def _is_confluence(method: str) -> bool:
    return method.startswith("confluence")


def _is_guided(method: str) -> bool:
    return method.endswith("_guided")


def _cohort_label(report_dir: Path) -> str:
    name = report_dir.name
    if name in COHORT_TITLES:
        return COHORT_TITLES[name]
    if report_dir.parent.name in COHORT_TITLES:
        return COHORT_TITLES[report_dir.parent.name]
    return name.replace("_", " ")


def _apply_pub_rcparams() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Helvetica Neue", "Nimbus Sans", "Arial", "Liberation Sans", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "semibold",
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#2D3748",
        "axes.linewidth": 0.85,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.8,
        "xtick.color": "#2D3748",
        "ytick.color": "#2D3748",
        "text.color": "#1A202C",
        "legend.fontsize": 8.3,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.12,
        "figure.dpi": 150,
    })


def _style_confluence_yticks(ax: matplotlib.axes.Axes, methods: list[str]) -> None:
    for tick, m in zip(ax.get_yticklabels(), methods):
        if _is_confluence(m):
            tick.set_fontweight("bold")
            tick.set_color("#0D4F8B")


def _highlight_confluence_rows(ax: matplotlib.axes.Axes, y_positions: np.ndarray, methods: list[str], half_h: float = 0.45) -> None:
    for y, m in zip(y_positions, methods):
        if _is_confluence(m):
            ax.axhspan(y - half_h, y + half_h, color="#EDF6FD", alpha=0.80, zorder=0, lw=0)


def _panel_tag(ax: matplotlib.axes.Axes, tag: str, x: float = -0.14, y: float = 1.07) -> None:
    ax.text(
        x, y, tag,
        transform=ax.transAxes,
        fontsize=12.5,
        fontweight="bold",
        color="#1A202C",
        va="bottom",
        ha="left",
    )


def _save_fig(fig: matplotlib.figure.Figure, report_dir: Path, stem: str, written: list[Path]) -> None:
    for ax in fig.get_axes():
        for sp in ax.spines.values():
            sp.set_zorder(10)
    for ext in ("png", "pdf"):
        p = report_dir / f"{stem}.{ext}"
        fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.12)
        written.append(p)
    plt.close(fig)


def _place_non_overlapping_labels(
    ax: matplotlib.axes.Axes,
    xs: np.ndarray,
    ys: np.ndarray,
    labels: list[str],
    is_bold: list[bool],
    colors: list[str],
    use_log_x: bool = False,
    avoid_y_norm: float | None = None,
) -> None:
    """Deterministic bounding-box repulsion for scatter labels with crisp leader lines."""
    n = len(xs)
    if n == 0:
        return
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()

    def to_norm_x(v: float) -> float:
        if use_log_x:
            lo, hi = np.log10(max(xlim[0], 1e-6)), np.log10(max(xlim[1], 1e-5))
            return (np.log10(max(v, 1e-6)) - lo) / max(1e-9, hi - lo)
        return (v - xlim[0]) / max(1e-9, xlim[1] - xlim[0])

    def from_norm_x(u: float) -> float:
        if use_log_x:
            lo, hi = np.log10(max(xlim[0], 1e-6)), np.log10(max(xlim[1], 1e-5))
            return 10.0 ** (lo + u * (hi - lo))
        return xlim[0] + u * (xlim[1] - xlim[0])

    def to_norm_y(v: float) -> float:
        return (v - ylim[0]) / max(1e-9, ylim[1] - ylim[0])

    def from_norm_y(u: float) -> float:
        return ylim[0] + u * (ylim[1] - ylim[0])

    px = np.array([to_norm_x(float(v)) for v in xs], dtype=float)
    py = np.array([to_norm_y(float(v)) for v in ys], dtype=float)

    # Approximate normalized label box width/height for collision repulsion
    bw = np.array([0.0092 * len(lbl) + 0.020 for lbl in labels], dtype=float)
    bh = np.full(n, 0.056, dtype=float)

    # Neighbor-aware left/right preference to eliminate crossing leader lines in tight clusters
    prefer_left = np.zeros(n, dtype=bool)
    for i in range(n):
        if px[i] > 0.68:
            prefer_left[i] = True
            continue
        r_nbrs = 0
        l_nbrs = 0
        for j in range(n):
            if i == j:
                continue
            if abs(px[j] - px[i]) < 0.14 and abs(py[j] - py[i]) < 0.14:
                if px[j] > px[i] + 0.003:
                    r_nbrs += 1
                elif px[j] < px[i] - 0.003:
                    l_nbrs += 1
        if r_nbrs > l_nbrs and (px[i] - bw[i] - 0.03) > 0.04:
            prefer_left[i] = True

    # lx stores left edge of the label box
    lx = np.where(prefer_left, px - bw - 0.024, px + 0.024)
    ly = np.clip(py + 0.012, 0.055, 0.935)

    # Fixed obstacle boxes to keep clear (top-left annotation & optional 4 GB line text)
    obstacles: list[tuple[float, float, float, float]] = [(0.0, 0.36, 0.88, 1.0)]
    if avoid_y_norm is not None:
        obstacles.append((0.76, 1.0, avoid_y_norm - 0.01, avoid_y_norm + 0.07))

    # Iterative deterministic repulsion between label boxes, obstacles, and anchor dots
    for _ in range(260):
        moved = False
        for i in range(n):
            for j in range(i + 1, n):
                cx_i, cy_i = lx[i] + bw[i] * 0.5, ly[i]
                cx_j, cy_j = lx[j] + bw[j] * 0.5, ly[j]
                dx = cx_i - cx_j
                dy = cy_i - cy_j
                ox = (bw[i] + bw[j]) * 0.5 + 0.016 - abs(dx)
                oy = (bh[i] + bh[j]) * 0.5 + 0.018 - abs(dy)
                if ox > 0 and oy > 0:
                    moved = True
                    # Avoid pushing into bottom/top floor clamp where push would be erased
                    if min(ly[i], ly[j]) < 0.11:
                        upper = i if (dy > 1e-5 or (abs(dy) <= 1e-5 and (py[i] > py[j] or (py[i] == py[j] and i > j)))) else j
                        ly[upper] += oy * 1.05
                    elif max(ly[i], ly[j]) > 0.88:
                        lower = j if (dy > 1e-5 or (abs(dy) <= 1e-5 and py[i] >= py[j])) else i
                        ly[lower] -= oy * 1.05
                    else:
                        s_y = 1.0 if (dy > 1e-5 or (abs(dy) <= 1e-5 and py[i] >= py[j])) else -1.0
                        push_y = oy * 0.56
                        ly[i] += s_y * push_y
                        ly[j] -= s_y * push_y
                    if oy > ox * 0.75:
                        s_x = 1.0 if dx >= 0 else -1.0
                        lx[i] += s_x * ox * 0.18
                        lx[j] -= s_x * ox * 0.18
        for i in range(n):
            for j in range(n):
                cx_i = lx[i] + bw[i] * 0.5
                dx = cx_i - px[j]
                dy = ly[i] - py[j]
                ox = bw[i] * 0.5 + 0.034 - abs(dx)
                oy = bh[i] * 0.5 + 0.042 - abs(dy)
                if ox > 0 and oy > 0:
                    moved = True
                    if ly[i] < 0.14:
                        s_y = 1.0
                    elif ly[i] > 0.86:
                        s_y = -1.0
                    else:
                        s_y = 1.0 if dy >= 0 else -1.0
                    ly[i] += s_y * oy * 0.85
            for ox0, ox1, oy0, oy1 in obstacles:
                cx_i = lx[i] + bw[i] * 0.5
                ocx, ocy = (ox0 + ox1) * 0.5, (oy0 + oy1) * 0.5
                ow, oh = ox1 - ox0, oy1 - oy0
                dx = cx_i - ocx
                dy = ly[i] - ocy
                ovx = (bw[i] + ow) * 0.5 + 0.01 - abs(dx)
                ovy = (bh[i] + oh) * 0.5 + 0.01 - abs(dy)
                if ovx > 0 and ovy > 0:
                    moved = True
                    ly[i] += (-1.0 if ocy > 0.7 else 1.0) * ovy * 0.65
            # Keep label box i clear of every other point's leader line segment
            for j in range(n):
                if i == j:
                    continue
                on_left_j = (lx[j] + bw[j] * 0.5) < px[j]
                ax_j = (lx[j] + bw[j] + 0.006) if on_left_j else (lx[j] - 0.006)
                y0_j, y1_j = min(py[j], ly[j]), max(py[j], ly[j])
                if (y0_j - bh[i] * 0.5) <= ly[i] <= (y1_j + bh[i] * 0.5) and abs(ly[j] - py[j]) > 0.02:
                    t_seg = float(np.clip((ly[i] - py[j]) / (ly[j] - py[j]), 0.0, 1.0))
                    x_seg = px[j] + t_seg * (ax_j - px[j])
                    pad_seg = 0.020
                    if (lx[i] - pad_seg) < x_seg < (lx[i] + bw[i] + pad_seg):
                        moved = True
                        cx_i = lx[i] + bw[i] * 0.5
                        if cx_i <= x_seg:
                            lx[i] -= min(0.035, (lx[i] + bw[i] + pad_seg - x_seg) * 0.75)
                            lx[j] += 0.008
                        else:
                            lx[i] += min(0.035, (x_seg - (lx[i] - pad_seg)) * 0.75)
                            lx[j] -= 0.008
        for i in range(n):
            target_x = px[i] - bw[i] - 0.024 if prefer_left[i] else px[i] + 0.024
            lx[i] += 0.040 * (target_x - lx[i])
            ly[i] += 0.020 * (py[i] - ly[i])
            lx[i] = float(np.clip(lx[i], 0.015, max(0.02, 0.985 - bw[i])))
            ly[i] = float(np.clip(ly[i], 0.050, 0.940))
        if not moved:
            break

    for i in range(n):
        on_left = (lx[i] + bw[i] * 0.5) < px[i]
        text_x_norm = lx[i] + bw[i] if on_left else lx[i]
        ha = "right" if on_left else "left"
        line_x_norm = text_x_norm + 0.006 if on_left else text_x_norm - 0.006
        dist = float(np.hypot((text_x_norm - px[i]), (ly[i] - py[i])))
        tx = from_norm_x(text_x_norm)
        ty = from_norm_y(ly[i])
        if dist > 0.030:
            ax.plot(
                [float(xs[i]), from_norm_x(line_x_norm)],
                [float(ys[i]), ty],
                color="#A0AEC0",
                lw=0.8,
                zorder=2,
            )
        ax.text(
            tx,
            ty,
            labels[i],
            fontsize=7.8,
            fontweight="bold" if is_bold[i] else "normal",
            color="#0D4F8B" if is_bold[i] else "#2D3748",
            va="center",
            ha=ha,
            zorder=6,
            bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.68),
        )


def _fmt_hu(v: float, decimals: int = 1) -> str:
    """Standard ROUND_HALF_UP formatter so per-cohort figure labels match manuscript tables."""
    q = Decimal("1") if decimals <= 0 else Decimal(f"1e-{decimals}")
    d = Decimal(str(float(v))).quantize(q, rounding=ROUND_HALF_UP)
    if d == 0:
        d = Decimal("0").quantize(q)
    return f"{d:.{decimals}f}"


def generate_figures(
    df: pd.DataFrame,
    pr_curves: dict[str, tuple[np.ndarray, np.ndarray, float]],
    report_dir: Path,
) -> list[Path]:
    """Generate manuscript-grade matplotlib figures (300 dpi PNG + editable vector PDF)."""
    if plt is None or pd is None:
        return []
    report_dir.mkdir(parents=True, exist_ok=True)
    _apply_pub_rcparams()
    cohort_title = _cohort_label(report_dir)
    written: list[Path] = []

    # ------------------------------------------------------------------
    # Figure 1: Transcript & Intron-Chain F1 (De Novo vs Guided / 1-of-N)
    # ------------------------------------------------------------------
    if {"method", "transcript_f1", "intron_chain_f1"}.issubset(df.columns) and df["transcript_f1"].notna().any():
        sub = df[df["transcript_f1"].notna()].copy()
        sub["intron_chain_f1"] = sub["intron_chain_f1"].fillna(0.0)
        has_pb = "pacbio_intron_chain_f1" in sub.columns and sub["pacbio_intron_chain_f1"].notna().any()
        has_1ofn = "one_of_n_recall_pct" in sub.columns and sub["one_of_n_recall_pct"].notna().any()

        denovo = sub[~sub["method"].map(_is_guided)].sort_values(
            ["intron_chain_f1", "transcript_f1"], ascending=[True, True]
        )
        guided = sub[sub["method"].map(_is_guided)].sort_values(
            ["intron_chain_f1", "transcript_f1"], ascending=[True, True]
        )

        show_guided = len(guided) > 0
        show_panel_b = show_guided or has_1ofn
        n_rows_dn = len(denovo)
        h = max(3.9, 0.62 * max(n_rows_dn, len(guided), 4) + 1.15)
        if show_panel_b:
            fig, (ax1, ax2) = plt.subplots(
                1, 2, figsize=(11.6, h), gridspec_kw={"width_ratios": [1.30, 1.0]}
            )
        else:
            fig, ax1 = plt.subplots(figsize=(7.2, h))
            ax2 = None

        # Tuple: (col, short_label, confluence_color, baseline_color)
        f1_metrics = [
            ("intron_chain_f1", "IC-F1 (GENCODE)", CONFLUENCE_BAR_DARK, BASELINE_BAR_DARK),
            ("transcript_f1", "Tx-F1 (GENCODE)", CONFLUENCE_BAR_MID, BASELINE_BAR_MID),
        ]
        if has_pb:
            f1_metrics.append(("pacbio_intron_chain_f1", "IC-F1 (PacBio)", CONFLUENCE_BAR_LIGHT, BASELINE_BAR_LIGHT))

        def _plot_f1_bars(
            ax: matplotlib.axes.Axes,
            frame: pd.DataFrame,
            title: str,
            title_pad: float = 10.0,
        ) -> None:
            methods = list(frame["method"])
            y = np.arange(len(methods), dtype=float)
            active_metrics = [m for m in f1_metrics if m[0] in frame.columns and frame[m[0]].notna().any()]
            _highlight_confluence_rows(ax, y, methods, half_h=0.44)
            k = len(active_metrics)
            bar_h = 0.74 / k
            offsets = np.linspace((k - 1) * bar_h / 2.0, -(k - 1) * bar_h / 2.0, k)
            max_v = max(
                (float(frame[col].fillna(0.0).max()) for col, _, _, _ in active_metrics if len(frame)),
                default=5.0,
            )
            pad_txt = max(0.35, max_v * 0.016)
            for (col, lbl, pf_hex, base_hex), off in zip(active_metrics, offsets):
                vals = frame[col].fillna(0.0).to_numpy(dtype=float)
                bar_colors = [pf_hex if _is_confluence(m) else base_hex for m in methods]
                bars = ax.barh(
                    y + off,
                    vals,
                    height=bar_h * 0.88,
                    color=bar_colors,
                    zorder=3,
                    edgecolor="none",
                    linewidth=0,
                )
                for bar, val, raw, m in zip(bars, vals, frame[col], methods):
                    if pd.notna(raw) and val > 0.0:
                        ax.text(
                            val + pad_txt,
                            bar.get_y() + bar.get_height() / 2.0,
                            _fmt_hu(val, 1),
                            va="center",
                            ha="left",
                            fontsize=7.4,
                            fontweight="bold" if _is_confluence(m) else "normal",
                            color="#0D4F8B" if _is_confluence(m) else "#4A5568",
                        )
            ax.set_yticks(y)
            ax.set_yticklabels([_disp_name(m) for m in methods])
            _style_confluence_yticks(ax, methods)
            if len(methods) < 4:
                extra = (4 - len(methods)) * 0.42
                ax.set_ylim(-0.6 - extra * 0.45, len(methods) - 0.4 + extra * 0.55)
            else:
                ax.set_ylim(-0.6, len(methods) - 0.4)
            ax.set_xlim(0.0, max(5.0, max_v * 1.19))
            ax.set_xlabel("F1 Score (%)")
            ax.set_title(title, pad=title_pad)
            ax.grid(axis="x", linestyle="--", color="#CBD5E0", linewidth=0.6, alpha=0.8)
            ax.set_axisbelow(True)

        # Build aligned 2-row Confluence vs. Baselines legend handles (filled column-first by matplotlib)
        f1_leg_handles: list[mpatches.Patch] = []
        for _, lbl, pf_hex, base_hex in f1_metrics:
            f1_leg_handles.append(mpatches.Patch(facecolor=pf_hex, edgecolor="none", lw=0, label=f"Confluence: {lbl}"))
            f1_leg_handles.append(mpatches.Patch(facecolor=base_hex, edgecolor="none", lw=0, label=f"Baselines: {lbl}"))

        if show_panel_b and ax2 is not None and not show_guided:
            # 1-of-N layout: shared header legend for Panel a + cool Confluence vs. Slate bars for Panel b
            _plot_f1_bars(ax1, denovo, "De Novo Transcript Assembly", title_pad=34)
            ax1.legend(
                handles=f1_leg_handles,
                frameon=False,
                loc="lower center",
                bbox_to_anchor=(0.48, 1.005),
                ncol=len(f1_metrics),
                fontsize=7.6,
                handlelength=1.15,
                columnspacing=0.9,
                labelspacing=0.25,
            )
            _panel_tag(ax1, "a", x=-0.27, y=1.12)

            s1 = denovo[denovo["one_of_n_recall_pct"].notna()].sort_values("one_of_n_recall_pct", ascending=True)
            ms = list(s1["method"])
            y2 = np.arange(len(ms), dtype=float)
            _highlight_confluence_rows(ax2, y2, ms, half_h=0.40)
            vals = s1["one_of_n_recall_pct"].to_numpy(dtype=float)
            cols = [METHOD_COLOR.get(m, CONFLUENCE_BAR_DARK) if _is_confluence(m) else BASELINE_BAR_SINGLE for m in ms]
            bars = ax2.barh(y2, vals, height=0.56, color=cols, zorder=3, edgecolor="none", linewidth=0)
            mv = float(np.max(vals)) if len(vals) else 1.0
            for bar, val, txf1, m in zip(bars, vals, s1["transcript_f1"], ms):
                ax2.text(
                    val + mv * 0.025,
                    bar.get_y() + bar.get_height() / 2.0,
                    f"{_fmt_hu(val, 2)}% (Tx F1 {_fmt_hu(float(txf1), 1)}%)",
                    va="center",
                    ha="left",
                    fontsize=7.6,
                    fontweight="bold" if _is_confluence(m) else "normal",
                    color="#0D4F8B" if _is_confluence(m) else "#4A5568",
                )
            ax2.set_yticks(y2)
            ax2.set_yticklabels([_disp_name(m) for m in ms])
            _style_confluence_yticks(ax2, ms)
            ax2.set_ylim(-0.6, len(ms) - 0.4)
            ax2.set_xlim(0.0, mv * 1.72)
            ax2.set_xlabel("1-of-N Cell-Specific Isoform Recall (%)")
            ax2.set_title("Cell-Type-Specific (1-of-N) Recall", pad=34)
            ax2.text(
                0.5, 1.04, "5-cell-line PacBio 1-of-N truth",
                transform=ax2.transAxes, ha="center", va="bottom",
                fontsize=8.0, color="#718096", style="italic",
            )
            ax2.grid(axis="x", linestyle="--", color="#CBD5E0", linewidth=0.6, alpha=0.8)
            ax2.set_axisbelow(True)
            _panel_tag(ax2, "b", x=-0.27, y=1.12)
            fig.suptitle(cohort_title, fontsize=11.8, fontweight="bold", y=1.02)
            fig.tight_layout(w_pad=2.8)
        else:
            _plot_f1_bars(ax1, denovo, "De Novo Transcript Assembly", title_pad=10)
            if show_guided and ax2 is not None:
                _panel_tag(ax1, "a", x=-0.28, y=1.05)
                _plot_f1_bars(ax2, guided, "Reference-Guided (−G) Assembly", title_pad=10)
                _panel_tag(ax2, "b", x=-0.28, y=1.05)

            fig.suptitle(cohort_title, fontsize=11.8, fontweight="bold", y=1.0 - 0.06 / h)
            fig.legend(
                handles=f1_leg_handles,
                frameon=False,
                loc="upper center",
                bbox_to_anchor=(0.53, 1.0 - 0.34 / h),
                ncol=len(f1_metrics),
                fontsize=7.9,
                handlelength=1.2,
                columnspacing=1.2,
                labelspacing=0.3,
            )
            if show_guided and "stringtie_guided" in set(guided["method"]):
                fig.text(
                    0.52, -0.02,
                    "Note: StringTie3 (−G) retains all reference transcripts regardless of expression; Confluence (−G) outputs expressed transcripts only.",
                    ha="center", va="top", fontsize=7.6, color="#718096", style="italic",
                )
            fig.tight_layout(rect=[0.0, 0.0, 1.0, max(0.70, 1.0 - 0.96 / h)], w_pad=2.8)

        _save_fig(fig, report_dir, "fig1_transcript_f1", written)

    # ------------------------------------------------------------------
    # Figure 2: De Novo Full-Recall Precision–Recall Curves (Solid Cool Palette)
    # ------------------------------------------------------------------
    if pr_curves:
        dn_curves = {k: v for k, v in pr_curves.items() if not _is_guided(k)}
        plot_curves = dn_curves if dn_curves else pr_curves
        fig, ax = plt.subplots(figsize=(7.0, 4.6))
        ordered = sorted(plot_curves.items(), key=lambda kv: kv[1][2], reverse=True)
        max_r = 0.05
        pf_rank = 0
        for name, (rec, prec, area) in ordered:
            if len(rec) == 0:
                continue
            max_r = max(max_r, float(np.max(rec)))
            color = METHOD_COLOR.get(name, "#6E7F91")
            if _is_confluence(name):
                if pf_rank == 0:
                    # Widest solid curve underneath so co-incident lighter Confluence solid curve remains crisp on top
                    ax.plot(rec, prec, lw=3.2, ls="-", color=color, alpha=0.8, label=f"{_disp_name(name)} ({area:.3f})", zorder=5)
                    ax.fill_between(rec, 0.0, prec, color=color, alpha=0.07, zorder=1)
                elif name == "confluence_joint_nofasta":
                    ax.plot(rec, prec, lw=2.2, ls="-", color=color, alpha=0.8, label=f"{_disp_name(name)} ({area:.3f})", zorder=5)
                else:
                    ax.plot(rec, prec, lw=1.7, ls="-", color=color, alpha=0.8, label=f"{_disp_name(name)} ({area:.3f})", zorder=6)
                pf_rank += 1
            else:
                ax.plot(rec, prec, lw=1.9, ls="-", color=color, alpha=0.8, label=f"{_disp_name(name)} ({area:.3f})", zorder=4)

        x_hi = min(1.0, max_r * 1.18)
        ax.set_xlim(0.0, x_hi)
        ax.set_ylim(0.0, 1.04)
        ax.set_xlabel("Transcript Recall")
        ax.set_ylabel("Transcript Precision")
        ax.set_title(f"{cohort_title} — De Novo Precision–Recall", pad=10)
        ax.grid(True, linestyle="--", color="#CBD5E0", linewidth=0.6, alpha=0.75)
        ax.set_axisbelow(True)
        leg = ax.legend(
            title="Method (AUC-PR)",
            title_fontsize=8.4,
            fontsize=8.0,
            frameon=True,
            facecolor="white",
            edgecolor="#E2E8F0",
            framealpha=0.96,
            loc="upper right",
        )
        leg.get_title().set_fontweight("semibold")
        for text, (name, _) in zip(leg.get_texts(), ordered):
            if _is_confluence(name):
                text.set_fontweight("bold")
                text.set_color("#0D4F8B")

        fig.tight_layout()
        _save_fig(fig, report_dir, "fig2_auc_pr_curves", written)

    # ------------------------------------------------------------------
    # Figure 3: TSS & Cleavage TES ±50 bp Precision + 3' Readthrough Drag
    # ------------------------------------------------------------------
    has_tss = "tss_pct_within_50bp" in df.columns and df["tss_pct_within_50bp"].notna().any()
    has_tes = "tes_pct_within_50bp" in df.columns and df["tes_pct_within_50bp"].notna().any()
    has_drag = "tes_readthrough_drag_pct" in df.columns and df["tes_readthrough_drag_pct"].notna().any()
    if has_tss or has_tes:
        mask = pd.Series(False, index=df.index)
        if has_tss:
            mask |= df["tss_pct_within_50bp"].notna()
        if has_tes:
            mask |= df["tes_pct_within_50bp"].notna()
        sub = df[mask].copy()
        score_col = (
            (sub["tss_pct_within_50bp"].fillna(0.0) + sub["tes_pct_within_50bp"].fillna(0.0)) * 0.5
            if (has_tss and has_tes)
            else (sub["tss_pct_within_50bp"].fillna(0.0) if has_tss else sub["tes_pct_within_50bp"].fillna(0.0))
        )
        sub["_sort"] = score_col
        dn = sub[~sub["method"].map(_is_guided)].sort_values("_sort", ascending=True)
        gd = sub[sub["method"].map(_is_guided)].sort_values("_sort", ascending=True)
        ordered = pd.concat([gd, dn], ignore_index=True)
        methods = list(ordered["method"])
        n_gd = len(gd)
        y = np.arange(len(methods), dtype=float)
        if n_gd > 0 and len(dn) > 0:
            y = np.where(np.arange(len(methods)) >= n_gd, y + 0.65, y)

        fig_h = max(4.2, 0.54 * len(methods) + 1.35)
        if has_drag:
            fig, (ax1, ax2) = plt.subplots(
                1, 2, figsize=(11.2, fig_h), sharey=True, gridspec_kw={"width_ratios": [1.55, 1.0]}
            )
        else:
            fig, ax1 = plt.subplots(figsize=(7.2, fig_h))
            ax2 = None

        _highlight_confluence_rows(ax1, y, methods, half_h=0.43)
        bar_h = 0.37 if (has_tss and has_tes) else 0.58
        max_pct = 0.0
        if has_tss:
            max_pct = max(max_pct, float(ordered["tss_pct_within_50bp"].fillna(0.0).max()))
        if has_tes:
            max_pct = max(max_pct, float(ordered["tes_pct_within_50bp"].fillna(0.0).max()))
        txt_off = max(0.08, max_pct * 0.018)

        fig3_leg: list[mpatches.Patch] = []
        if has_tss:
            vals = ordered["tss_pct_within_50bp"].fillna(0.0).to_numpy(dtype=float)
            off = bar_h / 2.0 if has_tes else 0.0
            tss_cols = [CONFLUENCE_BAR_DARK if _is_confluence(m) else BASELINE_BAR_DARK for m in methods]
            bars = ax1.barh(
                y + off, vals, height=bar_h * 0.88, color=tss_cols,
                zorder=3, edgecolor="none", linewidth=0,
            )
            for bar, v, m in zip(bars, vals, methods):
                if v > 0:
                    ax1.text(
                        v + txt_off, bar.get_y() + bar.get_height() / 2.0, f"{_fmt_hu(v, 1)}%",
                        va="center", ha="left", fontsize=7.4,
                        fontweight="bold" if _is_confluence(m) else "normal",
                        color="#0D4F8B" if _is_confluence(m) else "#4A5568",
                    )
            fig3_leg.append(mpatches.Patch(facecolor=CONFLUENCE_BAR_DARK, edgecolor="none", lw=0, label="Confluence: TSS ±50 bp"))
            fig3_leg.append(mpatches.Patch(facecolor=BASELINE_BAR_DARK, edgecolor="none", lw=0, label="Baselines: TSS ±50 bp"))
        if has_tes:
            vals = ordered["tes_pct_within_50bp"].fillna(0.0).to_numpy(dtype=float)
            off = -bar_h / 2.0 if has_tss else 0.0
            tes_cols = [CONFLUENCE_BAR_MID if _is_confluence(m) else BASELINE_BAR_MID for m in methods]
            bars = ax1.barh(
                y + off, vals, height=bar_h * 0.88, color=tes_cols,
                zorder=3, edgecolor="none", linewidth=0,
            )
            for bar, v, m in zip(bars, vals, methods):
                if v > 0:
                    ax1.text(
                        v + txt_off, bar.get_y() + bar.get_height() / 2.0, f"{_fmt_hu(v, 1)}%",
                        va="center", ha="left", fontsize=7.4,
                        fontweight="bold" if _is_confluence(m) else "normal",
                        color="#0D4F8B" if _is_confluence(m) else "#4A5568",
                    )
            fig3_leg.append(mpatches.Patch(facecolor=CONFLUENCE_BAR_MID, edgecolor="none", lw=0, label="Confluence: TES ±50 bp"))
            fig3_leg.append(mpatches.Patch(facecolor=BASELINE_BAR_MID, edgecolor="none", lw=0, label="Baselines: TES ±50 bp"))

        if n_gd > 0 and len(dn) > 0:
            div_y = n_gd - 0.17
            ax1.axhline(div_y, color="#A0AEC0", ls=":", lw=1.0, zorder=2)
            ax1.text(
                0.985, div_y, "Reference-Guided (−G)",
                transform=ax1.get_yaxis_transform(),
                fontsize=7.4, color="#4A5568", ha="right", va="center", style="italic",
                bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#E2E8F0", lw=0.6),
                zorder=5,
            )

        ax1.set_yticks(y)
        ax1.set_yticklabels([_disp_name(m) for m in methods])
        _style_confluence_yticks(ax1, methods)
        ax1.set_ylim(-0.6, float(np.max(y)) + 0.65)
        ax1.set_xlim(0.0, min(108.0, max(2.0, max_pct * 1.24)))
        ax1.set_xlabel("Transcripts within ±50 bp (%)")
        tpad3 = 34 if (has_tss and has_tes) else 24
        ax1.set_title("5′ TSS & 3′ Cleavage TES Boundary Precision" if (has_tss and has_tes) else ("5′ TSS Boundary Precision" if has_tss else "3′ Cleavage TES Boundary Precision"), pad=tpad3)
        ax1.legend(
            handles=fig3_leg,
            frameon=False,
            loc="lower center",
            bbox_to_anchor=(0.48, 1.005),
            ncol=2,
            fontsize=7.7,
            handlelength=1.2,
            columnspacing=1.1,
            labelspacing=0.25,
        )
        ax1.grid(axis="x", linestyle="--", color="#CBD5E0", linewidth=0.6, alpha=0.8)
        ax1.set_axisbelow(True)

        if has_drag and ax2 is not None:
            _panel_tag(ax1, "a", x=-0.26, y=1.11 if (has_tss and has_tes) else 1.08)
            _highlight_confluence_rows(ax2, y, methods, half_h=0.43)
            dvals = ordered["tes_readthrough_drag_pct"].fillna(0.0).to_numpy(dtype=float)
            max_d = float(np.max(dvals)) if len(dvals) else 10.0
            dcols = [METHOD_COLOR.get(m, CONFLUENCE_BAR_DARK) if _is_confluence(m) else BASELINE_BAR_SINGLE for m in methods]
            bars2 = ax2.barh(y, dvals, height=0.58, color=dcols, edgecolor="none", linewidth=0, zorder=3)
            for bar, v, m in zip(bars2, dvals, methods):
                ax2.text(
                    v + max(0.7, max_d * 0.02), bar.get_y() + bar.get_height() / 2.0, f"{_fmt_hu(v, 1)}%",
                    va="center", ha="left", fontsize=7.5,
                    fontweight="bold" if _is_confluence(m) else "normal",
                    color="#0D4F8B" if _is_confluence(m) else "#4A5568",
                )
            if n_gd > 0 and len(dn) > 0:
                ax2.axhline(n_gd - 0.17, color="#A0AEC0", ls=":", lw=1.0, zorder=2)
            ax2.set_xlim(0.0, min(110.0, max(12.0, max_d * 1.24)))
            ax2.set_xlabel("3′ Readthrough Drag > +200 bp (%)")
            ax2.set_title("3′ Readthrough Drag (Lower is Better)", pad=tpad3)
            drag_handles = [
                mpatches.Patch(facecolor=CONFLUENCE_BAR_DARK, edgecolor="none", lw=0, label="Confluence (variants)"),
                mpatches.Patch(facecolor=BASELINE_BAR_SINGLE, edgecolor="none", lw=0, label="Baselines"),
            ]
            ax2.legend(handles=drag_handles, frameon=False, loc="lower center", bbox_to_anchor=(0.48, 1.015), ncol=2, fontsize=7.8, handlelength=1.2)
            ax2.grid(axis="x", linestyle="--", color="#CBD5E0", linewidth=0.6, alpha=0.8)
            ax2.set_axisbelow(True)
            ax2.tick_params(axis="y", length=0)
            _panel_tag(ax2, "b", x=-0.06, y=1.11 if (has_tss and has_tes) else 1.08)

        fig.suptitle(cohort_title, fontsize=11.8, fontweight="bold", y=1.015)
        fig.tight_layout(w_pad=1.6)
        _save_fig(fig, report_dir, "fig3_tss_tes_precision", written)

    # ------------------------------------------------------------------
    # Figure 4: Chimeric Gene Fusion Rate & Genome-Wide Nascent TU F1
    # ------------------------------------------------------------------
    has_fus = "chimeric_fusion_rate_pct" in df.columns and df["chimeric_fusion_rate_pct"].notna().any()
    nasc_gw = pd.DataFrame()
    if "nascent_f1" in df.columns and df["nascent_f1"].notna().any():
        nasc_gw = df[
            df["nascent_f1"].notna() & ~df["method"].str.endswith("_nascent_tus")
        ].sort_values("nascent_f1", ascending=True)
    has_nasc = len(nasc_gw) > 0

    if has_fus or has_nasc:
        if has_fus:
            sub_f = df[df["chimeric_fusion_rate_pct"].notna()].copy()
            # Exclude degenerate 0-multi-exon assemblies (0/0 fusion rate is undefined, not 0.00% best)
            if "multi_exon_total" in sub_f.columns:
                sub_f = sub_f[sub_f["multi_exon_total"].fillna(0) > 0].copy()
            has_fus = len(sub_f) > 0
        else:
            sub_f = pd.DataFrame()
        ncols = int(has_fus) + int(has_nasc)
        if ncols == 0:
            sub_f = pd.DataFrame()
        n_rows_max = max(len(sub_f), len(nasc_gw), 3)
        fig_h = max(3.8, 0.46 * n_rows_max + 1.15)
        if ncols == 2:
            fig, (ax_f, ax_n) = plt.subplots(1, 2, figsize=(11.4, fig_h), gridspec_kw={"width_ratios": [1.28, 1.0]})
        elif has_fus:
            fig, ax_f = plt.subplots(figsize=(7.0, fig_h))
            ax_n = None
        else:
            fig, ax_n = plt.subplots(figsize=(6.4, fig_h))
            ax_f = None

        if has_fus and ax_f is not None:
            dn_f = sub_f[~sub_f["method"].map(_is_guided)].sort_values("chimeric_fusion_rate_pct", ascending=False)
            gd_f = sub_f[sub_f["method"].map(_is_guided)].sort_values("chimeric_fusion_rate_pct", ascending=False)
            ord_f = pd.concat([gd_f, dn_f], ignore_index=True)
            ms_f = list(ord_f["method"])
            n_gdf = len(gd_f)
            yf = np.arange(len(ms_f), dtype=float)
            if n_gdf > 0 and len(dn_f) > 0:
                yf = np.where(np.arange(len(ms_f)) >= n_gdf, yf + 0.65, yf)
            _highlight_confluence_rows(ax_f, yf, ms_f, half_h=0.42)
            fvals = ord_f["chimeric_fusion_rate_pct"].to_numpy(dtype=float)
            max_f = max(0.5, float(np.max(fvals)) if len(fvals) else 1.0)
            fcols = [METHOD_COLOR.get(m, CONFLUENCE_BAR_DARK) if _is_confluence(m) else BASELINE_BAR_SINGLE for m in ms_f]
            bars = ax_f.barh(yf, fvals, height=0.60, color=fcols, zorder=3, edgecolor="none", linewidth=0)
            for bar, v, m in zip(bars, fvals, ms_f):
                ax_f.text(
                    v + max_f * 0.02, bar.get_y() + bar.get_height() / 2.0, f"{_fmt_hu(v, 2)}%",
                    va="center", ha="left", fontsize=7.6,
                    fontweight="bold" if _is_confluence(m) else "normal",
                    color="#0D4F8B" if _is_confluence(m) else "#4A5568",
                )
            if n_gdf > 0 and len(dn_f) > 0:
                div_yf = n_gdf - 0.17
                ax_f.axhline(div_yf, color="#A0AEC0", ls=":", lw=1.0, zorder=2)
                ax_f.text(
                    0.985, div_yf, "Reference-Guided (−G)",
                    transform=ax_f.get_yaxis_transform(),
                    fontsize=7.3, color="#4A5568", ha="right", va="center", style="italic",
                    bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#E2E8F0", lw=0.6),
                    zorder=5,
                )
            ax_f.set_yticks(yf)
            ax_f.set_yticklabels([_disp_name(m) for m in ms_f])
            _style_confluence_yticks(ax_f, ms_f)
            ax_f.set_ylim(-0.6, float(np.max(yf)) + 0.65)
            ax_f.set_xlim(0.0, max_f * 1.24)
            ax_f.set_xlabel("Chimeric Fusion Rate (%)")
            ax_f.set_title("False Chimeric Gene Fusions (Lower is Better)", pad=24)
            fus_handles = [
                mpatches.Patch(facecolor=CONFLUENCE_BAR_DARK, edgecolor="none", lw=0, label="Confluence (variants)"),
                mpatches.Patch(facecolor=BASELINE_BAR_SINGLE, edgecolor="none", lw=0, label="Baselines"),
            ]
            ax_f.legend(handles=fus_handles, frameon=False, loc="lower center", bbox_to_anchor=(0.48, 1.005), ncol=2, fontsize=8.0, handlelength=1.2)
            ax_f.grid(axis="x", linestyle="--", color="#CBD5E0", linewidth=0.6, alpha=0.8)
            ax_f.set_axisbelow(True)
            if ncols == 2:
                _panel_tag(ax_f, "a", x=-0.28, y=1.08)

        if has_nasc and ax_n is not None:
            ms_n = list(nasc_gw["method"])
            yn = np.arange(len(ms_n), dtype=float)
            _highlight_confluence_rows(ax_n, yn, ms_n, half_h=0.38)
            nvals = nasc_gw["nascent_f1"].to_numpy(dtype=float)
            max_n = max(1.0, float(np.max(nvals)) if len(nvals) else 1.0)
            ncols_bar = [CONFLUENCE_BAR_DARK if _is_confluence(m) else BASELINE_BAR_SINGLE for m in ms_n]
            bars = ax_n.barh(yn, nvals, height=0.50, color=ncols_bar, zorder=3, edgecolor="none", linewidth=0)
            for bar, (_, r), m in zip(bars, nasc_gw.iterrows(), ms_n):
                v = float(r["nascent_f1"])
                sn = r.get("nascent_sn")
                pr = r.get("nascent_pr")
                lbl = f"{_fmt_hu(v, 1)}% (Sn {_fmt_hu(float(sn), 1)}, Pr {_fmt_hu(float(pr), 1)})" if pd.notna(sn) and pd.notna(pr) else f"{_fmt_hu(v, 1)}%"
                ax_n.text(
                    v + max_n * 0.022, bar.get_y() + bar.get_height() / 2.0, lbl,
                    va="center", ha="left", fontsize=7.6,
                    fontweight="bold" if _is_confluence(m) else "normal",
                    color="#0D4F8B" if _is_confluence(m) else "#4A5568",
                )
            ax_n.set_yticks(yn)
            ax_n.set_yticklabels([_disp_name(m) for m in ms_n])
            _style_confluence_yticks(ax_n, ms_n)
            ax_n.set_ylim(-0.7, max(2.3, len(ms_n) - 0.3))
            ax_n.set_xlim(0.0, max_n * 1.72)
            ax_n.set_xlabel("Genome-Wide Nascent TU F1 (%)")
            ax_n.set_title("Nascent Transcription Unit Calling", pad=24)
            ax_n.text(
                0.5, 1.025, "PRO-cap / CAGE-anchored active TUs",
                transform=ax_n.transAxes, ha="center", va="bottom",
                fontsize=8.0, color="#718096", style="italic",
            )
            ax_n.grid(axis="x", linestyle="--", color="#CBD5E0", linewidth=0.6, alpha=0.8)
            ax_n.set_axisbelow(True)
            if ncols == 2:
                _panel_tag(ax_n, "b", x=-0.26, y=1.08)

        fig.suptitle(cohort_title, fontsize=11.8, fontweight="bold", y=1.01)
        fig.tight_layout(w_pad=2.8)
        _save_fig(fig, report_dir, "fig4_fusions_and_nascent_f1", written)

    # ------------------------------------------------------------------
    # Figure 5: Wall-Clock Runtime vs Peak RSS (Collision-Free Scatter)
    # ------------------------------------------------------------------
    if {"wall_sec", "max_rss_mb"}.issubset(df.columns) and df["wall_sec"].notna().any():
        sub = df[df["wall_sec"].notna() & df["max_rss_mb"].notna()].copy()
        if len(sub) > 0:
            fig, ax = plt.subplots(figsize=(7.2, 4.9))
            xs = sub["wall_sec"].to_numpy(dtype=float)
            ys = sub["max_rss_mb"].to_numpy(dtype=float) / 1024.0
            ms = list(sub["method"])

            use_log_x = (float(np.max(xs)) / max(0.5, float(np.min(xs)))) > 18.0
            if use_log_x:
                ax.set_xscale("log")

            for x_v, y_v, m in zip(xs, ys, ms):
                c = METHOD_COLOR.get(m, "#6E7F91")
                sz = 96 if _is_confluence(m) else 82
                ax.scatter(
                    [x_v], [y_v],
                    s=sz,
                    marker="o",
                    color=c,
                    alpha=0.8,
                    edgecolors="none",
                    linewidths=0,
                    zorder=5 if _is_confluence(m) else 4,
                )

            max_y = float(np.max(ys))
            y_hi = max(max_y * 1.20, 1.2)
            ax.set_ylim(0.0, y_hi)
            if use_log_x:
                ax.set_xlim(max(1.0, float(np.min(xs)) * 0.62), float(np.max(xs)) * 2.0)
                ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v):,}" if v >= 1 else f"{v:.1f}"))
                ax.xaxis.set_minor_formatter(mticker.NullFormatter())
            else:
                ax.set_xlim(0.0, float(np.max(xs)) * 1.30)

            _place_non_overlapping_labels(
                ax,
                xs,
                ys,
                [_disp_name(m) for m in ms],
                [_is_confluence(m) for m in ms],
                [METHOD_COLOR.get(m, "#4A5568") for m in ms],
                use_log_x=use_log_x,
                avoid_y_norm=None,
            )

            ax.annotate(
                "",
                xy=(0.018, 0.905),
                xytext=(0.044, 0.942),
                xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", color="#718096", lw=1.1, mutation_scale=10),
                zorder=5,
            )
            ax.text(
                0.052, 0.938, "Faster & lower memory",
                transform=ax.transAxes,
                fontsize=8.0,
                color="#718096",
                style="italic",
                va="center",
                ha="left",
            )
            ax.set_xlabel("Wall-Clock Runtime (s, log scale)" if use_log_x else "Wall-Clock Runtime (s)")
            ax.set_ylabel("Peak Resident Memory (GB)")
            ax.set_title(f"{cohort_title} — Runtime vs. Memory Footprint", pad=10)
            ax.grid(True, which="major", linestyle="--", color="#CBD5E0", linewidth=0.6, alpha=0.75)
            ax.set_axisbelow(True)
            fig.tight_layout()
            _save_fig(fig, report_dir, "fig5_runtime_rss", written)

    return written


def parse_named_paths(items: list[str]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected name=path, got '{item}'")
        name, path_s = item.split("=", 1)
        out[name.strip()] = Path(path_s.strip())
    return out


def discover_results_dir(results_dir: Path) -> tuple[dict[str, Path], dict[str, Path], dict[str, Path], dict[str, dict[str, Any]]]:
    """Auto-discover assembled GTFs, candidate/sweep paths, nascent GTFs, and run_meta.json under results_dir."""
    preds: dict[str, Path] = {}
    cands: dict[str, Path] = {}
    nascent_preds: dict[str, Path] = {}
    metas: dict[str, dict[str, Any]] = {}

    for entry in sorted(results_dir.iterdir()):
        if not entry.is_dir() or entry.name.startswith("_"):
            continue
        name = entry.name
        meta = load_run_meta(entry)
        metas[name] = meta
        if meta and meta.get("exit_code", 0) != 0:
            print(
                f"[eval_suite] Skipping crashed tool {name} (exit_code={meta.get('exit_code')})",
                file=sys.stderr,
            )
            continue
        if name.startswith("confluence"):
            gtf = entry / "confluence.gtf"
            cand = entry / "confluence.candidates.gtf"
            ngtf = entry / "confluence.nascent.gtf"
            if name == "confluence_nascent" and gtf.exists():
                nascent_preds[name] = gtf
            elif gtf.exists():
                preds[name] = gtf
                if cand.exists():
                    cands[name] = cand
                if ngtf.exists():
                    nascent_preds[f"{name}_nascent_tus"] = ngtf
        elif name in ("homer", "grohmm"):
            gtf = entry / "assembly.gtf"
            if gtf.exists():
                nascent_preds[name] = gtf
        elif name.endswith("_sweep"):
            base = "stringtie_default" if name == "stringtie_sweep" else name.removesuffix("_sweep")
            # Prefer per-transcript abundance-ranked assembly.gtf over coarse multi-point sweep dirs
            if base not in cands and not (results_dir / base / "assembly.gtf").exists() and any(entry.glob("*/assembly.gtf")):
                cands[base] = entry
        elif name == "aletsch_unfiltered":
            gtf = entry / "assembly.gtf"
            if gtf.exists():
                cands["aletsch"] = gtf
        else:
            gtf = entry / "assembly.gtf"
            if gtf.exists():
                preds[name] = gtf
                if name in ("stringtie_default", "scallop2", "psiclass", "aletsch") and name not in cands:
                    cands[name] = gtf
    return preds, cands, nascent_preds, metas


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate confluence & SOTA baselines and generate reports/figures.")
    parser.add_argument("--results-dir", type=Path, default=None, help="Directory generated by bench/run_baselines.py")
    parser.add_argument("--pred", nargs="*", default=[], help="Explicit predicted GTFs as name=path.gtf")
    parser.add_argument("--candidates", nargs="*", default=[], help="Explicit candidate GTFs or sweep dirs as name=path")
    parser.add_argument("--nascent-gtf", nargs="*", default=[], help="Explicit nascent TU GTFs as name=path.gtf")
    parser.add_argument("--ref", type=Path, required=True, help="Primary reference GTF (GENCODE v46 / M33 / dm6)")
    parser.add_argument("--pacbio", type=Path, default=None, help="Optional PacBio long-read truth GTF")
    parser.add_argument("--tss-bed", type=Path, default=None, help="CAGE / PRO-cap / GRO-cap peak BED(.gz) or GTF")
    parser.add_argument("--polya-bed", type=Path, default=None, help="PolyASite 2.0 BED(.gz) for cleavage TES evaluation")
    parser.add_argument("--nascent-truth", type=Path, default=None, help="Nascent TU truth BED/GTF (PRO-cap anchored active TUs)")
    parser.add_argument("--one-of-n-gtf", type=Path, default=None, help="1-of-N cell-specific isoform truth GTF")
    parser.add_argument("--per-sample-truth", nargs="*", default=[], help="Per-sample GTFs to derive 1-of-N truth automatically")
    parser.add_argument("--chrs", type=str, default=None, help="Comma-separated chromosomes to evaluate (e.g., chr1,chr10,chrX)")
    parser.add_argument("--report-dir", type=Path, default=Path(__file__).resolve().parent / "reports")
    parser.add_argument("--stratified-json", type=Path, default=None, help="Optional output path for detailed biotype stratification JSON (default: <report-dir>/biotype_stratification.json)")
    args = parser.parse_args()

    if pd is None:
        raise ImportError("pandas is required to run eval_suite.py CLI (use `pixi run -e bench python bench/eval_suite.py`)")

    chrs = {c.strip() for c in args.chrs.split(",") if c.strip()} if args.chrs else None

    preds: dict[str, Path] = {}
    cands: dict[str, Path] = {}
    nascent_preds: dict[str, Path] = {}
    metas: dict[str, dict[str, Any]] = {}

    if args.results_dir:
        p, c, n, m = discover_results_dir(args.results_dir)
        preds.update(p)
        cands.update(c)
        nascent_preds.update(n)
        metas.update(m)

    preds.update(parse_named_paths(args.pred))
    cands.update(parse_named_paths(args.candidates))
    nascent_preds.update(parse_named_paths(args.nascent_gtf))

    ref_txs = parse_gtf_transcripts(args.ref, chrs=chrs)
    ref_bio_index = build_biotype_ref_index(ref_txs)
    pacbio_txs = parse_gtf_transcripts(args.pacbio, chrs=chrs) if args.pacbio else []
    tss_peaks = load_peak_intervals(args.tss_bed, chrs=chrs) if args.tss_bed else {}
    polya_peaks = load_peak_intervals(args.polya_bed, chrs=chrs, use_polyasite_rep=True) if args.polya_bed else {}

    one_of_n_txs: list[Transcript] = []
    if args.one_of_n_gtf:
        one_of_n_txs = parse_gtf_transcripts(args.one_of_n_gtf, chrs=chrs)
    elif args.per_sample_truth:
        one_of_n_txs = derive_one_of_n_truth([Path(p) for p in args.per_sample_truth], chrs=chrs)

    rows: list[dict[str, Any]] = []
    stratified_methods: dict[str, dict[str, Any]] = {}
    pr_curves: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}

    # Compute AUC-PR curves
    for name, cpath in cands.items():
        if cpath.is_dir():
            r, p, area = compute_pr_curve_from_sweep_dir(cpath, ref_txs, chrs=chrs)
        else:
            r, p, area = compute_pr_curve_from_scored_gtf(cpath, ref_txs, chrs=chrs)
        pr_curves[name] = (r, p, area)

    for name, gtf_path in preds.items():
        pred_txs = parse_gtf_transcripts(gtf_path, chrs=chrs)
        row: dict[str, Any] = {"method": name, "gtf": str(gtf_path)}
        row.update(run_gffcompare(gtf_path, args.ref, chrs=chrs))
        if args.pacbio and pacbio_txs:
            pb_stats = run_gffcompare(gtf_path, args.pacbio, chrs=chrs)
            row.update({f"pacbio_{k}": v for k, v in pb_stats.items()})
        if name in pr_curves:
            row["auc_pr"] = pr_curves[name][2]
        if tss_peaks:
            row.update(eval_tss_precision(pred_txs, tss_peaks))
        if polya_peaks:
            row.update(eval_tes_precision(pred_txs, polya_peaks))
        row.update(eval_chimeric_fusion_rate(pred_txs, ref_txs))
        if one_of_n_txs:
            row.update(eval_one_of_n_recall(pred_txs, one_of_n_txs))
        bio_flat, bio_details = eval_biotype_stratified_detailed(pred_txs, ref_txs, ref_index=ref_bio_index)
        row.update(bio_flat)
        stratified_methods[name] = bio_details
        meta = metas.get(name, {})
        if meta:
            row["wall_sec"] = meta.get("wall_sec")
            row["max_rss_mb"] = meta.get("max_rss_mb")
        rows.append(row)

    for name, ngtf in nascent_preds.items():
        row = {"method": name, "gtf": str(ngtf)}
        if args.nascent_truth:
            row.update(eval_nascent_tus(ngtf, args.nascent_truth, chrs=chrs))
        meta = metas.get(name, {})
        if meta:
            row["wall_sec"] = meta.get("wall_sec")
            row["max_rss_mb"] = meta.get("max_rss_mb")
        rows.append(row)

    args.report_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    csv_path = args.report_dir / "summary_metrics.csv"
    json_path = args.report_dir / "summary_metrics.json"
    df.to_csv(csv_path, index=False)
    with json_path.open("w") as fh:
        json.dump(rows, fh, indent=2)

    strat_path = args.stratified_json if args.stratified_json is not None else (args.report_dir / "biotype_stratification.json")
    strat_path.parent.mkdir(parents=True, exist_ok=True)
    strat_payload = {
        "ref_gtf": str(args.ref),
        "chrs": sorted(chrs) if chrs is not None else None,
        "biotype_stratification_available": ref_bio_index.biotype_available,
        "ref_counts": {
            "total": ref_bio_index.n_ref_total,
            "single_exon": ref_bio_index.n_ref_1ex,
            "multi_exon": ref_bio_index.n_ref_total - ref_bio_index.n_ref_1ex,
            "lncRNA": ref_bio_index.n_ref_lncrna,
            "protein_coding": ref_bio_index.n_ref_pc,
            "other": ref_bio_index.n_ref_other,
            "lnc_context": ref_bio_index.ref_counts_by_lnc_ctx if ref_bio_index.biotype_available else None,
        },
        "methods": stratified_methods,
    }
    with strat_path.open("w") as fh:
        json.dump(strat_payload, fh, indent=2)

    figs = generate_figures(df, pr_curves, args.report_dir)
    print(f"[eval_suite] Summary written to {csv_path} ({len(df)} rows)")
    print(f"[eval_suite] Biotype stratification written to {strat_path}")
    if len(df):
        cols = [c for c in ["method", "transcript_f1", "intron_chain_f1", "auc_pr", "tss_pct_within_50bp", "tes_pct_within_50bp", "chimeric_fusion_rate_pct", "nascent_f1", "wall_sec", "max_rss_mb"] if c in df.columns]
        print(df[cols].to_string(index=False))
        bio_cols = [
            c for c in [
                "method", "se_n_pred", "se_sn", "se_pr", "se_f1",
                "lncrna_sn", "lncrna_1ex_sn", "lncrna_2ex_sn", "lncrna_3plus_ex_sn",
                "lncrna_pr", "lncrna_f1", "pc_sn", "pc_pr", "pc_f1", "lnc_to_pc_recall_ratio",
            ]
            if c in df.columns and df[c].notna().any()
        ]
        if len(bio_cols) > 1:
            bio_df = df[df["se_n_pred"].notna()][bio_cols] if "se_n_pred" in df.columns else df[bio_cols]
            if len(bio_df):
                print("[eval_suite] SE & Biotype Stratification:")
                print(bio_df.to_string(index=False))
    print(f"[eval_suite] Generated {len(figs)} figure files in {args.report_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
