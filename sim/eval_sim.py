#!/usr/bin/env python3
"""
Evaluator for `confluence` synthetic multi-sample RNA + Pol II nascent scenarios.

Validates:
  1. GTF2 schema integrity (<out>.gtf, <out>.nascent.gtf, --write-candidates).
  2. <out>.quant.tsv schema completeness, row/ID match against GTF, and TPM conservation (~1e6 per active sample).
  3. --write-candidates invariance (output GTF/TSV/nascent.gtf byte-identical with and without --write-candidates).
  4. Determinism (-t 1 vs -t 4 byte-identical GTF & quant.tsv).
  5. Resource limits (peak RSS <= 4096 MB via `/usr/bin/time -v`).
  6. Structural & quantitative metrics against synthetic truth (intron-chain F1, 1-of-N retention,
     -G reference_id preservation, nascent TU F1, TSS/TES MAE, chimeric fusion count, optional gffcompare/baselines).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import statistics
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ATTR_RE = re.compile(r'([A-Za-z0-9_]+)\s+"([^"]*)"')


@dataclass
class GtfTranscript:
    chrom: str
    source: str
    start: int  # 1-based closed
    end: int
    score: str
    strand: str
    attrs: Dict[str, str]
    exons: List[Tuple[int, int]] = field(default_factory=list)
    exon_attrs: List[Dict[str, str]] = field(default_factory=list)

    @property
    def introns(self) -> Tuple[Tuple[int, int], ...]:
        ex = sorted(self.exons)
        return tuple((ex[i][1], ex[i + 1][0]) for i in range(len(ex) - 1))

    @property
    def spliced_len(self) -> int:
        return sum(e - s + 1 for s, e in self.exons)

    @property
    def tss_1based(self) -> int:
        return self.start if self.strand != "-" else self.end

    @property
    def tes_1based(self) -> int:
        return self.end if self.strand != "-" else self.start


def parse_attrs(attr_str: str) -> Dict[str, str]:
    return {m.group(1): m.group(2) for m in ATTR_RE.finditer(attr_str)}


def parse_gtf(path: Path) -> Tuple[List[GtfTranscript], List[str]]:
    """Parse a GTF file into GtfTranscript objects, returning (transcripts, raw_errors)."""
    errors: List[str] = []
    if not path.exists():
        return [], [f"Missing GTF file: {path}"]

    tx_order: List[str] = []
    tx_map: Dict[str, GtfTranscript] = {}
    orphan_exons: Dict[str, List[Tuple[str, int, int, str, Dict[str, str]]]] = {}

    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        cols = raw.split("\t")
        if len(cols) != 9:
            errors.append(f"{path.name}:{lineno}: expected 9 tab-separated columns, got {len(cols)}")
            continue
        chrom, source, feature, s_str, e_str, score, strand, frame, attr_str = cols
        try:
            start = int(s_str)
            end = int(e_str)
        except ValueError:
            errors.append(f"{path.name}:{lineno}: non-integer coordinates {s_str}..{e_str}")
            continue
        if start < 1 or end < start:
            errors.append(f"{path.name}:{lineno}: invalid 1-based closed interval [{start}, {end}]")
            continue
        if strand not in ("+", "-", "."):
            errors.append(f"{path.name}:{lineno}: invalid strand '{strand}'")
            continue
        if frame != ".":
            errors.append(f"{path.name}:{lineno}: expected frame '.', got '{frame}'")
            continue

        attrs = parse_attrs(attr_str)
        tid = attrs.get("transcript_id")
        if not tid:
            errors.append(f"{path.name}:{lineno}: missing transcript_id attribute")
            continue

        if feature == "transcript":
            if tid in tx_map:
                errors.append(f"{path.name}:{lineno}: duplicate transcript record for '{tid}'")
                continue
            tx = GtfTranscript(chrom=chrom, source=source, start=start, end=end, score=score, strand=strand, attrs=attrs)
            tx_map[tid] = tx
            tx_order.append(tid)
        elif feature == "exon":
            if tid in tx_map:
                tx_map[tid].exons.append((start, end))
                tx_map[tid].exon_attrs.append(attrs)
            else:
                orphan_exons.setdefault(tid, []).append((chrom, start, end, strand, attrs))
        else:
            errors.append(f"{path.name}:{lineno}: unexpected feature '{feature}'")

    for tid, ex_list in orphan_exons.items():
        if tid in tx_map:
            for _, s, e, _, attrs in ex_list:
                tx_map[tid].exons.append((s, e))
                tx_map[tid].exon_attrs.append(attrs)
        else:
            # Synthesize transcript wrapper for truth/external GTFs with exon-only lines
            c0, s0, _, st0, a0 = ex_list[0]
            tx = GtfTranscript(
                chrom=c0,
                source="exon_only",
                start=min(x[1] for x in ex_list),
                end=max(x[2] for x in ex_list),
                score=".",
                strand=st0,
                attrs=a0,
                exons=[(x[1], x[2]) for x in ex_list],
                exon_attrs=[x[4] for x in ex_list],
            )
            tx_map[tid] = tx
            tx_order.append(tid)

    txs = [tx_map[tid] for tid in tx_order]
    for tx in txs:
        tx.exons.sort()
    return txs, errors


def validate_confluence_gtf(
    path: Path,
    kind: str,  # 'mature', 'candidates', or 'nascent'
    has_nascent: bool = False,
    chrom_lengths: Optional[Dict[str, int]] = None,
) -> Tuple[List[GtfTranscript], List[str]]:
    """Strictly validate confluence GTF2 schema."""
    txs, errors = parse_gtf(path)
    if not path.exists():
        return txs, errors

    for tx in txs:
        tid = tx.attrs.get("transcript_id", "<missing>")
        if tx.source != "confluence":
            errors.append(f"{path.name} ({tid}): expected col2='confluence', got '{tx.source}'")
        if chrom_lengths and tx.chrom in chrom_lengths:
            if tx.end > chrom_lengths[tx.chrom]:
                errors.append(f"{path.name} ({tid}): end {tx.end} > chrom_len {chrom_lengths[tx.chrom]}")

        # Score check: integer 0..1000 matching round(conf * 1000)
        try:
            score_i = int(tx.score)
            if not (0 <= score_i <= 1000):
                errors.append(f"{path.name} ({tid}): transcript score {score_i} out of 0..1000")
        except ValueError:
            errors.append(f"{path.name} ({tid}): transcript score '{tx.score}' is not integer")
            score_i = -1

        if "conf" not in tx.attrs:
            errors.append(f"{path.name} ({tid}): missing 'conf' attribute")
        else:
            try:
                conf_v = float(tx.attrs["conf"])
                if not math.isfinite(conf_v) or not (0.0 <= conf_v <= 1.0):
                    errors.append(f"{path.name} ({tid}): invalid conf={conf_v}")
                elif score_i >= 0 and abs(score_i - round(conf_v * 1000.0)) > 1:
                    errors.append(f"{path.name} ({tid}): score {score_i} disagrees with conf {conf_v:.4f}")
                if kind == "mature" and conf_v < 0.15 - 1e-4:
                    errors.append(
                        f"{path.name} ({tid}): emitted mature transcript has conf={conf_v:.4f} < 0.15 (Bayes Expected-F1 lower bound)"
                    )
            except ValueError:
                errors.append(f"{path.name} ({tid}): non-float conf '{tx.attrs['conf']}'")

        if kind in ("mature", "candidates"):
            req = ("gene_id", "transcript_id", "cov", "FPKM", "TPM", "conf", "samples_active")
            if has_nascent:
                req += ("nascent_matched", "nascent_rate", "pause_index", "ttz_end", "tss_support")
        else:
            req = ("gene_id", "transcript_id", "tu_class", "nascent_rate", "pause_index", "conf")

        for k in req:
            if k not in tx.attrs:
                errors.append(f"{path.name} ({tid}): missing required attribute '{k}'")

        if not tx.exons:
            errors.append(f"{path.name} ({tid}): transcript has 0 exon records")
            continue
        if tx.exons[0][0] != tx.start or tx.exons[-1][1] != tx.end:
            errors.append(
                f"{path.name} ({tid}): exon envelope [{tx.exons[0][0]}, {tx.exons[-1][1]}] != transcript [{tx.start}, {tx.end}]"
            )
        for idx, (es, ee) in enumerate(tx.exons, start=1):
            if idx > 1 and es <= tx.exons[idx - 2][1]:
                errors.append(f"{path.name} ({tid}): overlapping/unsorted exons at exon {idx}")
            ex_a = tx.exon_attrs[idx - 1]
            for ek in ("gene_id", "transcript_id", "exon_number"):
                if ek not in ex_a:
                    errors.append(f"{path.name} ({tid}): exon {idx} missing '{ek}'")
            if kind in ("mature", "candidates") and "cov" not in ex_a:
                errors.append(f"{path.name} ({tid}): exon {idx} missing 'cov'")

    return txs, errors


def strip_known_sample_name(path_spec: str, is_nascent: bool = False) -> str:
    """Mirror confluence's `src/io/spec.rs` sample name derivation."""
    if is_nascent and "," in path_spec:
        p1, p2 = [Path(x.strip()) for x in path_spec.split(",", 1)]
        s1 = _strip_track_suffix(p1.name)
        s2 = _strip_track_suffix(p2.name)
        pref = os_common_prefix(s1, s2).rstrip("._-")
        return pref if pref else s1
    name = Path(path_spec).name
    for suf in (".bam", ".cram"):
        if name.lower().endswith(suf):
            return name[: -len(suf)]
    return Path(path_spec).stem


def _strip_track_suffix(name: str) -> str:
    lower = name.lower()
    for suf in (".bedgraph.gz", ".bg.gz", ".bedgraph", ".bigwig", ".bw", ".bg"):
        if lower.endswith(suf):
            return name[: -len(suf)]
    return Path(name).stem


def os_common_prefix(a: str, b: str) -> str:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return a[:i]


def derive_sample_names(specs: Sequence[str], is_nascent: bool = False) -> List[str]:
    raw = [strip_known_sample_name(s, is_nascent=is_nascent) for s in specs]
    counts: Dict[str, int] = {}
    for r in raw:
        counts[r] = counts.get(r, 0) + 1
    seen: Dict[str, int] = {}
    out: List[str] = []
    for r in raw:
        if counts[r] == 1:
            out.append(r)
        else:
            seen[r] = seen.get(r, 0) + 1
            out.append(f"{r}_{seen[r]}")
    return out


def validate_quant_tsv(
    quant_path: Path,
    gtf_txs: Sequence[GtfTranscript],
    sample_names: Sequence[str],
    nascent_only: bool = False,
) -> Tuple[List[str], Dict[str, float]]:
    """Validate <out>.quant.tsv schema, 1-to-1 transcript correspondence, and TPM sums."""
    errors: List[str] = []
    if not quant_path.exists():
        return [f"Missing quant TSV: {quant_path}"], {}

    with quant_path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        rows = list(reader)

    if not rows:
        return [f"Empty quant TSV: {quant_path}"], {}

    header = rows[0]
    if not nascent_only:
        expected_hdr = [
            "transcript_id", "gene_id", "chrom", "strand", "num_exons",
            "length", "cov_mean", "tpm_mean", "conf", "samples_active",
        ]
        for s in sample_names:
            expected_hdr.extend([f"{s}_tpm", f"{s}_prob"])
    else:
        expected_hdr = [
            "transcript_id", "gene_id", "chrom", "strand", "tu_class",
            "length", "nascent_rate_mean", "conf", "samples_active",
        ]
        for m in sample_names:
            expected_hdr.extend([f"{m}_rate", f"{m}_prob"])

    if header != expected_hdr:
        errors.append(f"{quant_path.name}: header mismatch.\n  expected={expected_hdr}\n  got     ={header}")
        return errors, {}

    data_rows = rows[1:]
    if len(data_rows) != len(gtf_txs):
        errors.append(
            f"{quant_path.name}: row count ({len(data_rows)}) != GTF transcript count ({len(gtf_txs)})"
        )

    gtf_by_tid = {tx.attrs.get("transcript_id", ""): tx for tx in gtf_txs}
    seen_tids = set()
    tpm_sums = {s: 0.0 for s in sample_names}

    for r_idx, row in enumerate(data_rows, start=2):
        if len(row) != len(expected_hdr):
            errors.append(f"{quant_path.name}:{r_idx}: expected {len(expected_hdr)} cols, got {len(row)}")
            continue
        tid, gid, chrom, strand = row[0], row[1], row[2], row[3]
        seen_tids.add(tid)
        tx = gtf_by_tid.get(tid)
        if tx is None:
            errors.append(f"{quant_path.name}:{r_idx}: transcript_id '{tid}' missing from GTF")
            continue
        if tx.attrs.get("gene_id") != gid:
            errors.append(f"{quant_path.name}:{r_idx}: gene_id '{gid}' != GTF '{tx.attrs.get('gene_id')}'")
        if tx.chrom != chrom or tx.strand != strand:
            errors.append(f"{quant_path.name}:{r_idx}: chrom/strand ({chrom},{strand}) != GTF ({tx.chrom},{tx.strand})")

        if not nascent_only:
            num_exons, length = int(row[4]), int(row[5])
            if num_exons != len(tx.exons) or length != tx.spliced_len:
                errors.append(
                    f"{quant_path.name}:{r_idx}: num_exons/len ({num_exons},{length}) != GTF ({len(tx.exons)},{tx.spliced_len})"
                )
            for s_i, sname in enumerate(sample_names):
                tpm_val = float(row[10 + 2 * s_i])
                prob_val = float(row[10 + 2 * s_i + 1])
                if not math.isfinite(tpm_val) or tpm_val < 0.0:
                    errors.append(f"{quant_path.name}:{r_idx}: invalid {sname}_tpm={tpm_val}")
                if not math.isfinite(prob_val) or not (0.0 <= prob_val <= 1.0):
                    errors.append(f"{quant_path.name}:{r_idx}: invalid {sname}_prob={prob_val}")
                tpm_sums[sname] += tpm_val
        else:
            length = int(row[5])
            if length != (tx.end - tx.start + 1):
                errors.append(f"{quant_path.name}:{r_idx}: length {length} != GTF {tx.end - tx.start + 1}")
            for m_i, mname in enumerate(sample_names):
                rate_val = float(row[9 + 2 * m_i])
                prob_val = float(row[9 + 2 * m_i + 1])
                if not math.isfinite(rate_val) or rate_val < 0.0:
                    errors.append(f"{quant_path.name}:{r_idx}: invalid {mname}_rate={rate_val}")
                if not math.isfinite(prob_val) or not (0.0 <= prob_val <= 1.0):
                    errors.append(f"{quant_path.name}:{r_idx}: invalid {mname}_prob={prob_val}")

    if seen_tids != set(gtf_by_tid.keys()):
        errors.append(f"{quant_path.name}: transcript_id set mismatch vs GTF")

    if not nascent_only and data_rows:
        for sname, tot in tpm_sums.items():
            # Either ~1e6 (active sample) or 0.0 (zero active flow)
            if abs(tot) > 1e-3 and abs(tot - 1_000_000.0) > max(100.0, 0.05 * len(data_rows)):
                errors.append(f"{quant_path.name}: sample '{sname}' TPM sum={tot:.2f} != 1e6")

    return errors, tpm_sums


def _prf(tp: int, n_pred: int, n_truth: int) -> Tuple[float, float, float]:
    prec = tp / n_pred if n_pred > 0 else 0.0
    rec = tp / n_truth if n_truth > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def _reciprocal_overlap(a_s: int, a_e: int, b_s: int, b_e: int) -> float:
    ov = max(0, min(a_e, b_e) - max(a_s, b_s) + 1)
    if ov <= 0:
        return 0.0
    la = a_e - a_s + 1
    lb = b_e - b_s + 1
    return min(ov / la, ov / lb)


def evaluate_predictions(
    pred_gtf: Path,
    truth_gtf: Path,
    cand_gtf: Optional[Path] = None,
    nascent_gtf: Optional[Path] = None,
    guide_gtf: Optional[Path] = None,
    nascent_only: bool = False,
    run_gffcompare: bool = True,
) -> dict:
    """Compute structural recovery, TSS/TES accuracy, retention, and fusion metrics vs truth."""
    truth_all, _ = parse_gtf(truth_gtf)
    pred_txs, _ = parse_gtf(pred_gtf)
    cand_txs, _ = parse_gtf(cand_gtf) if (cand_gtf and cand_gtf.exists()) else ([], [])
    nasc_txs, _ = parse_gtf(nascent_gtf) if (nascent_gtf and nascent_gtf.exists()) else ([], [])

    if nascent_only:
        return _evaluate_nascent_only(pred_txs, truth_all)

    truth_mature = [t for t in truth_all if "tu_class" not in t.attrs]
    truth_tus = [t for t in truth_all if "tu_class" in t.attrs]

    truth_multi = [t for t in truth_mature if len(t.exons) > 1]
    truth_chains = {(t.chrom, t.strand, t.introns): t for t in truth_multi}

    def eval_chain_set(preds: Sequence[GtfTranscript]) -> dict:
        pred_multi = [p for p in preds if len(p.exons) > 1]
        pred_chains = {(p.chrom, p.strand, p.introns): p for p in pred_multi}
        matched_keys = set(truth_chains.keys()) & set(pred_chains.keys())
        prec, rec, f1 = _prf(len(matched_keys), len(pred_chains), len(truth_chains))

        tss_errs = [abs(pred_chains[k].tss_1based - truth_chains[k].tss_1based) for k in matched_keys]
        tes_errs = [abs(pred_chains[k].tes_1based - truth_chains[k].tes_1based) for k in matched_keys]
        return {
            "n_pred_total": len(preds),
            "n_pred_multi_exon": len(pred_chains),
            "n_truth_multi_exon": len(truth_chains),
            "intron_chain_tp": len(matched_keys),
            "intron_chain_prec": round(prec, 4),
            "intron_chain_rec": round(rec, 4),
            "intron_chain_f1": round(f1, 4),
            "tss_mae_bp": round(statistics.median(tss_errs), 1) if tss_errs else None,
            "tes_mae_bp": round(statistics.median(tes_errs), 1) if tes_errs else None,
        }

    metrics: dict = {
        "emitted": eval_chain_set(pred_txs),
        "candidates": eval_chain_set(cand_txs) if cand_txs else None,
    }

    # Check 1-of-N rare transcript retention (if present in truth)
    rare_truth = [t for t in truth_multi if t.attrs.get("role") == "rare_1_of_N"]
    if rare_truth:
        emitted_chains = {(p.chrom, p.strand, p.introns) for p in pred_txs if len(p.exons) > 1}
        cand_chains = {(p.chrom, p.strand, p.introns) for p in cand_txs if len(p.exons) > 1}
        rk = (rare_truth[0].chrom, rare_truth[0].strand, rare_truth[0].introns)
        metrics["rare_1_of_N_in_emitted"] = rk in emitted_chains
        metrics["rare_1_of_N_in_candidates"] = rk in cand_chains

    # Check -G reference_id preservation & unexpressed guide suppression
    if guide_gtf and guide_gtf.exists():
        guide_txs, _ = parse_gtf(guide_gtf)
        truth_tids = {t.attrs.get("transcript_id") for t in truth_mature}
        unexpr_ids = {g.attrs.get("transcript_id") for g in guide_txs if g.attrs.get("transcript_id") not in truth_tids}
        emitted_ref_ids = [p.attrs["reference_id"] for p in pred_txs if "reference_id" in p.attrs]
        cand_ref_ids = [p.attrs["reference_id"] for p in cand_txs if "reference_id" in p.attrs]
        metrics["guide_emitted_ref_ids"] = len(emitted_ref_ids)
        metrics["guide_candidates_ref_ids"] = len(cand_ref_ids)
        metrics["guide_unexpressed_emitted"] = sum(1 for rid in emitted_ref_ids if rid in unexpr_ids)

    # Chimeric fusion check: count emitted transcripts overlapping >= 2 distinct truth genes on same strand
    tx_by_cs: Dict[Tuple[str, str], List[GtfTranscript]] = {}
    for t in truth_mature:
        tx_by_cs.setdefault((t.chrom, t.strand), []).append(t)
    fusion_count = 0
    for p in pred_txs:
        genes_hit = set()
        for t in tx_by_cs.get((p.chrom, p.strand), []):
            if p.start <= t.end and t.start <= p.end:
                genes_hit.add(t.attrs.get("gene_id"))
        if len(genes_hit) >= 2:
            fusion_count += 1
    metrics["chimeric_fusions_emitted"] = fusion_count

    # Nascent TU evaluation (when M >= 1 and N >= 1)
    if truth_tus:
        metrics["nascent_tus"] = _evaluate_nascent_only(nasc_txs, truth_tus)

    # Optional gffcompare summary
    if run_gffcompare and pred_txs and shutil.which("gffcompare"):
        metrics["gffcompare"] = _run_gffcompare(pred_gtf, truth_gtf)

    return metrics


def _evaluate_nascent_only(pred_tus: Sequence[GtfTranscript], truth_tus: Sequence[GtfTranscript]) -> dict:
    matched_truth = set()
    matched_pred = set()
    tss_errs: List[int] = []
    tes_errs: List[int] = []
    class_correct = 0

    for pi, p in enumerate(pred_tus):
        best_j = None
        best_ov = 0.0
        for ti, t in enumerate(truth_tus):
            if p.chrom != t.chrom or p.strand != t.strand:
                continue
            ov = _reciprocal_overlap(p.start, p.end, t.start, t.end)
            if ov >= 0.35 and ov > best_ov:
                best_ov = ov
                best_j = ti
        if best_j is not None:
            matched_pred.add(pi)
            matched_truth.add(best_j)
            t = truth_tus[best_j]
            tss_errs.append(abs(p.tss_1based - t.tss_1based))
            tes_errs.append(abs(p.tes_1based - t.tes_1based))
            if p.attrs.get("tu_class") == t.attrs.get("tu_class"):
                class_correct += 1

    prec, rec, f1 = _prf(len(matched_truth), len(pred_tus), len(truth_tus))
    return {
        "n_pred": len(pred_tus),
        "n_truth": len(truth_tus),
        "tp": len(matched_truth),
        "prec": round(prec, 4),
        "rec": round(rec, 4),
        "f1": round(f1, 4),
        "tu_class_acc": round(class_correct / len(matched_pred), 4) if matched_pred else 0.0,
        "tss_mae_bp": round(statistics.median(tss_errs), 1) if tss_errs else None,
        "tes_mae_bp": round(statistics.median(tes_errs), 1) if tes_errs else None,
    }


def _run_gffcompare(pred_gtf: Path, truth_gtf: Path) -> Optional[dict]:
    tmp_prefix = pred_gtf.parent / "_gffcmp"
    cmd = ["gffcompare", "-r", str(truth_gtf), "-o", str(tmp_prefix), str(pred_gtf)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    stats_path = Path(str(tmp_prefix) + ".stats")
    if res.returncode != 0 or not stats_path.exists():
        return None
    txt = stats_path.read_text(encoding="utf-8")
    out: dict = {}
    for line in txt.splitlines():
        m = re.match(r"\s*(Base|Exon|Intron|Intron chain|Transcript|Locus)\s+level:\s+([0-9.]+)\s*\|\s*([0-9.]+)\s*\|", line)
        if m:
            lvl = m.group(1).lower().replace(" ", "_")
            sn = float(m.group(2))
            pr = float(m.group(3))
            f1 = (2 * sn * pr / (sn + pr)) if (sn + pr) > 0 else 0.0
            out[lvl] = {"sens": sn, "prec": pr, "f1": round(f1, 2)}
    # Clean up gffcompare artifacts
    for p in pred_gtf.parent.glob("_gffcmp*"):
        p.unlink(missing_ok=True)
    return out


def parse_gnu_time_rss_mb(stderr_text: str) -> Optional[float]:
    m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", stderr_text)
    if m:
        return round(int(m.group(1)) / 1024.0, 2)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate confluence outputs on synthetic scenario.")
    parser.add_argument("--pred-prefix", type=Path, required=True)
    parser.add_argument("--truth-gtf", type=Path, required=True)
    parser.add_argument("--cand-gtf", type=Path, default=None)
    parser.add_argument("--guide-gtf", type=Path, default=None)
    parser.add_argument("--rna", nargs="*", default=[])
    parser.add_argument("--nascent", nargs="*", default=[])
    args = parser.parse_args()

    nascent_only = len(args.rna) == 0
    has_nascent = len(args.nascent) > 0
    pred_gtf = Path(str(args.pred_prefix) + ".gtf")
    quant_tsv = Path(str(args.pred_prefix) + ".quant.tsv")
    nascent_gtf = Path(str(args.pred_prefix) + ".nascent.gtf")

    schema_errors: List[str] = []
    if nascent_only:
        txs, errs = validate_confluence_gtf(pred_gtf, kind="nascent")
        schema_errors.extend(errs)
        snames = derive_sample_names(args.nascent, is_nascent=True)
        q_errs, _ = validate_quant_tsv(quant_tsv, txs, snames, nascent_only=True)
        schema_errors.extend(q_errs)
    else:
        txs, errs = validate_confluence_gtf(pred_gtf, kind="mature", has_nascent=has_nascent)
        schema_errors.extend(errs)
        snames = derive_sample_names(args.rna, is_nascent=False)
        q_errs, _ = validate_quant_tsv(quant_tsv, txs, snames, nascent_only=False)
        schema_errors.extend(q_errs)
        if has_nascent:
            _, n_errs = validate_confluence_gtf(nascent_gtf, kind="nascent")
            schema_errors.extend(n_errs)

    metrics = evaluate_predictions(
        pred_gtf,
        args.truth_gtf,
        cand_gtf=args.cand_gtf,
        nascent_gtf=nascent_gtf if (has_nascent and not nascent_only) else None,
        guide_gtf=args.guide_gtf,
        nascent_only=nascent_only,
    )
    report = {"schema_ok": len(schema_errors) == 0, "schema_errors": schema_errors[:20], "metrics": metrics}
    print(json.dumps(report, indent=2))
    if schema_errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
