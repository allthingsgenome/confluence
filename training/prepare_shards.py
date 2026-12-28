#!/usr/bin/env python3
"""Local shard preparation for BoundaryNet and PathScorerNet.

Strictly enforces anti-leakage chromosome and cell-line splits:
  - Train: chr2..chr7, chr9, chr11, chr13..chr22
  - Val:   chr8, chr12
  - Test:  chr1, chr10, chrX (HARD REFUSAL to write into train/val shards)
  - Excluded cell lines: GM12878, HepG2 (HARD REFUSAL in train/val)

Supports:
  - Real ENCODE BAM / BigWig + GTF + PRO-cap + PolyASite + FASTA + `--write-candidates`
    cohorts (extracting both coarse 10-bp & fine 1-bp boundary windows AND real
    PathScorerNet candidate shards with automatic Pass-1 calibration).
  - Synthetic ground-truth cohorts from `sim/` and built-in cohort augmentation.

Applies cohort and modality augmentations:
  - Modality dropout: 35% RNA-only, 30% matched joint RNA+nascent,
    20% partial-nascent heterogeneous cohorts, 15% nascent-only (boundary)
  - Depth dropout: 0.1x .. 1.0x
  - Cohort size & library mixing: N in {1, 2, 4, 8, 12}, polyA+total RNA, PRO-seq+GRO-seq
Enforces cumulative shard output <= 2 GB.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from training.features import (
    COARSE_BIN_SIZE,
    EXCLUDED_CELL_LINES,
    FINE_HALF_WINDOW,
    FINE_WINDOW_LEN,
    PATH_DEPTH_NORM_DIM,
    PATH_GLOBAL_DIM,
    PATH_TOKEN_DIM,
    TRAIN_CHROMS,
    VAL_CHROMS,
    assert_allowed_cell_line,
    assert_not_test_chrom,
    classify_chrom_split,
    compute_depth_normalized_features,
    extract_boundary_coarse_features,
    extract_boundary_fine_features,
    extract_path_scorer_features,
    normalize_chrom_name,
    populate_locus_relative_features,
)
from training.real_data import (
    DEFAULT_DOWNSAMPLE_SEED,
    DOWNSAMPLE_FRACS,
    FastaProvider,
    HandleCache,
    _sample_calib_loci,
    _validate_cohort_anti_leakage,
    calibrate_nascent_source,
    calibrate_rna_bam,
    expand_boundary_total_rna_groups,
    expand_downsampled_cohorts,
    extract_real_boundary_samples,
    extract_real_scorer_samples,
    parse_bed_sites,
    parse_downsample_fracs,
    parse_gtf_transcripts,
    resolve_calibs_from_rust_json,
)

MAX_TOTAL_SHARD_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB hard cap
COARSE_WINDOW_BINS = 512
COHORT_SIZES = (1, 2, 4, 8, 12)


# ---------------------------------------------------------------------------
# Modality & Depth Dropout Sampling
# ---------------------------------------------------------------------------


def sample_modality_regime(rng: np.random.Generator, allow_nascent_only: bool = True) -> str:
    """Sample training modality regime:
    35% rna_only, 30% matched_joint, 20% partial_nascent, 15% nascent_only.
    """
    u = float(rng.random())
    if allow_nascent_only:
        if u < 0.35:
            return "rna_only"
        if u < 0.65:
            return "matched_joint"
        if u < 0.85:
            return "partial_nascent"
        return "nascent_only"
    if u < 0.35 / 0.85:
        return "rna_only"
    if u < 0.65 / 0.85:
        return "matched_joint"
    return "partial_nascent"


def apply_depth_dropout(arr: np.ndarray, rng: np.random.Generator, factor: float) -> np.ndarray:
    """Thin signal arrays by `factor in [0.1, 1.0]` preserving Poisson-like variance."""
    if factor >= 0.999:
        return arr.astype(np.float32, copy=True)
    pos = np.maximum(0.0, arr.astype(np.float64)) * factor
    sampled = rng.poisson(np.clip(pos, 0.0, 1e6)).astype(np.float32)
    return sampled


# ---------------------------------------------------------------------------
# Built-in Multi-Sample Synthetic Cohort Augmentation (Exact Features)
# ---------------------------------------------------------------------------


def _simulate_locus_boundary_and_paths(
    rng: np.random.Generator,
    chrom: str,
    split: str,
    cohort_size: int,
    regime: str,
) -> Tuple[
    Dict[str, np.ndarray],
    List[Dict[str, np.ndarray]],
    List[Dict[str, Any]],
]:
    """Simulate a realistic multi-transcript locus with exact 16-ch & 12+29 features."""
    assert_not_test_chrom(chrom, f"synthetic_{split}_locus")
    strand = "+" if rng.random() < 0.5 else "-"
    n_bins = COARSE_WINDOW_BINS
    locus_len_bp = n_bins * COARSE_BIN_SIZE

    n_rna = 0 if regime == "nascent_only" else cohort_size
    n_nasc = (
        0
        if regime == "rna_only"
        else max(1, cohort_size // 2)
    )
    is_single_nt = bool(rng.random() < 0.65)
    is_total_rna = np.array([rng.random() < 0.35 for _ in range(max(1, n_rna))])
    depth_factors_rna = rng.uniform(0.1, 1.0, size=max(1, n_rna))
    depth_factors_nasc = rng.uniform(0.1, 1.0, size=max(1, n_nasc))

    n_genes = 2 if rng.random() < 0.35 else 1
    add_sense_prompt = bool(n_nasc > 0 and n_genes == 1 and rng.random() < 0.30)
    genes: List[Dict[str, Any]] = []
    if n_genes == 1:
        if add_sense_prompt:
            if strand == "+":
                g_start = int(rng.integers(2000, 2400))
                g_end = int(rng.integers(3800, 4500))
            else:
                g_start = int(rng.integers(600, 1200))
                g_end = int(rng.integers(2700, 3100))
        else:
            g_start = int(rng.integers(400, 900))
            g_end = int(rng.integers(3200, 4400))
        genes.append(_make_synthetic_gene(rng, g_start, g_end, strand))
    else:
        g1_s = int(rng.integers(300, 600))
        g1_e = int(rng.integers(1900, 2300))
        gap = int(rng.integers(80, 350))
        g2_s = g1_e + gap
        g2_e = int(rng.integers(3800, 4600))
        genes.append(_make_synthetic_gene(rng, g1_s, g1_e, strand))
        genes.append(_make_synthetic_gene(rng, g2_s, g2_e, strand))

    pad_bp = 2000
    ext_bp = locus_len_bp + 2 * pad_bp
    rna_norms = [float(rng.uniform(8.0, 30.0)) for _ in range(n_rna)]
    rna_mu_bgs = [float(rng.uniform(0.03, 0.25)) for _ in range(n_rna)]
    rna_pre_mrna_ratios = [
        float(rng.uniform(0.08, 0.16)) if is_total_rna[s] else float(rng.uniform(0.005, 0.03))
        for s in range(n_rna)
    ]
    nasc_norms = [float(rng.uniform(1.0, 8.0)) for _ in range(n_nasc)]

    rna_sense_1bp = np.zeros((n_rna, locus_len_bp), dtype=np.float32)
    rna_anti_1bp = np.zeros((n_rna, locus_len_bp), dtype=np.float32)
    rna_5p_1bp = np.zeros((n_rna, locus_len_bp), dtype=np.float32)
    rna_3p_1bp = np.zeros((n_rna, locus_len_bp), dtype=np.float32)
    rna_don_1bp = np.zeros((n_rna, locus_len_bp), dtype=np.float32)
    rna_acc_1bp = np.zeros((n_rna, locus_len_bp), dtype=np.float32)

    nasc_sense_ext_1bp = np.zeros((n_nasc, ext_bp), dtype=np.float32)
    nasc_anti_1bp = np.zeros((n_nasc, locus_len_bp), dtype=np.float32)

    lbl_tss_1bp = np.zeros(locus_len_bp, dtype=np.float32)
    lbl_tes_1bp = np.zeros(locus_len_bp, dtype=np.float32)
    lbl_ttz_1bp = np.zeros(locus_len_bp, dtype=np.float32)
    lbl_split_1bp = np.zeros(locus_len_bp, dtype=np.float32)
    lbl_state_10bp = np.zeros(n_bins, dtype=np.int64)

    for s in range(n_rna):
        bg_mu = rna_mu_bgs[s] * depth_factors_rna[s]
        rna_sense_1bp[s] = rng.poisson(bg_mu, size=locus_len_bp).astype(np.float32)
        rna_anti_1bp[s] = rng.poisson(bg_mu * 0.4, size=locus_len_bp).astype(np.float32)

    if n_nasc > 0:
        for m in range(n_nasc):
            nasc_sense_ext_1bp[m] = rng.poisson(0.02 * depth_factors_nasc[m], size=ext_bp).astype(np.float32)
            nasc_anti_1bp[m] = rng.poisson(0.02 * depth_factors_nasc[m], size=locus_len_bp).astype(np.float32)

    for gene in genes:
        tss = gene["tss"]
        tes = gene["tes"]
        ttz = gene["ttz"]
        lbl_tss_1bp[max(0, tss - 2) : min(locus_len_bp, tss + 3)] = 1.0
        lbl_tes_1bp[max(0, tes - 2) : min(locus_len_bp, tes + 3)] = 1.0
        if 0 <= ttz < locus_len_bp:
            lbl_ttz_1bp[max(0, ttz - 15) : min(locus_len_bp, ttz + 15)] = 1.0

        if n_rna > 0:
            if n_rna >= 4 and rng.random() < 0.3:
                k_act = int(rng.integers(1, max(2, n_rna // 2)))
                act_idx = set(rng.choice(n_rna, size=k_act, replace=False).tolist())
            else:
                act_idx = set(range(n_rna))
        else:
            act_idx = set()

        gene["active_rna"] = act_idx
        gene_expr_s = np.zeros(max(1, n_rna), dtype=np.float32)
        for s in act_idx:
            expr = float(rng.uniform(0.6, 5.0)) * rna_norms[s] * depth_factors_rna[s]
            gene_expr_s[s] = expr
            pre_ratio = float(rng.uniform(0.04, 0.14)) if is_total_rna[s] else float(rng.uniform(0.005, 0.03))
            g_lo, g_hi = min(tss, tes), max(tss, tes)
            rna_sense_1bp[s, g_lo:g_hi] += rng.poisson(max(0.05, expr * pre_ratio), size=g_hi - g_lo)
            for ex_s, ex_e in gene["exons"]:
                rna_sense_1bp[s, ex_s:ex_e] += rng.poisson(expr, size=ex_e - ex_s)
            rna_5p_1bp[s, tss] += float(rng.poisson(max(1.0, expr * 0.4)))
            rna_3p_1bp[s, min(locus_len_bp - 1, max(0, tes - (1 if strand == "+" else 0)))] += float(
                rng.poisson(max(1.0, expr * 0.35))
            )
            for ei in range(len(gene["exons"]) - 1):
                d_pos = gene["exons"][ei + 1][0] if strand == "-" else gene["exons"][ei][1]
                a_pos = gene["exons"][ei][1] if strand == "-" else gene["exons"][ei + 1][0]
                jw = float(rng.poisson(max(1.0, expr * 0.6)))
                if 0 <= d_pos < locus_len_bp:
                    rna_don_1bp[s, d_pos] += jw
                if 0 <= a_pos < locus_len_bp:
                    rna_acc_1bp[s, a_pos] += jw

        gene["expr_per_sample"] = gene_expr_s

        if n_nasc > 0:
            active_m = list(range(n_nasc)) if regime != "partial_nascent" else [0]
            for m in active_m:
                n_rate = float(rng.uniform(0.5, 4.0)) * nasc_norms[m] * depth_factors_nasc[m]
                pause_mult = float(rng.uniform(3.0, 9.0)) if is_single_nt else float(rng.uniform(1.6, 4.5))
                pause_amp = n_rate * pause_mult
                if strand == "+":
                    p_s, p_e = pad_bp + tss + 20, pad_bp + min(tes, tss + 120)
                    b_s, b_e = pad_bp + tss + 120, pad_bp + min(locus_len_bp, ttz)
                    if p_e > p_s:
                        nasc_sense_ext_1bp[m, p_s:p_e] += pause_amp
                    if b_e > b_s:
                        nasc_sense_ext_1bp[m, b_s:b_e] += n_rate
                        if not is_single_nt and (b_e - b_s) > 600 and rng.random() < 0.45:
                            dip_s = int(rng.integers(b_s + 150, b_e - 250))
                            dip_e = min(b_e, dip_s + int(rng.integers(120, 350)))
                            nasc_sense_ext_1bp[m, dip_s:dip_e] *= float(rng.uniform(0.15, 0.45))
                    # Antisense divergent PROMPT upstream of this sense gene (remains Background=0 on sense strand)
                    pr_e = max(0, tss - 100)
                    pr_s = max(0, pr_e - 600)
                    if pr_e > pr_s:
                        nasc_anti_1bp[m, pr_s:pr_e] += n_rate * 0.8
                else:
                    p_e, p_s = pad_bp + tss - 20, pad_bp + max(tes, tss - 120)
                    b_e, b_s = pad_bp + tss - 120, pad_bp + max(0, ttz)
                    if p_e > p_s:
                        nasc_sense_ext_1bp[m, p_s:p_e] += pause_amp
                    if b_e > b_s:
                        nasc_sense_ext_1bp[m, b_s:b_e] += n_rate
                        if not is_single_nt and (b_e - b_s) > 600 and rng.random() < 0.45:
                            dip_s = int(rng.integers(b_s + 150, b_e - 250))
                            dip_e = min(b_e, dip_s + int(rng.integers(120, 350)))
                            nasc_sense_ext_1bp[m, dip_s:dip_e] *= float(rng.uniform(0.15, 0.45))
                    # Antisense divergent PROMPT upstream of this sense gene (remains Background=0 on sense strand)
                    pr_s = min(locus_len_bp, tss + 100)
                    pr_e = min(locus_len_bp, pr_s + 600)
                    if pr_e > pr_s:
                        nasc_anti_1bp[m, pr_s:pr_e] += n_rate * 0.8

            tss_b = tss // COARSE_BIN_SIZE
            ttz_b = max(0, min(n_bins - 1, ttz // COARSE_BIN_SIZE))
            if strand == "+":
                p_b0, p_b1 = tss_b, min(n_bins, tss_b + 15)
                lbl_state_10bp[p_b0:p_b1] = 1
                lbl_state_10bp[p_b1 : min(n_bins, max(p_b1, ttz_b))] = 2
            else:
                p_b1, p_b0 = min(n_bins, tss_b + 1), max(0, tss_b - 14)
                lbl_state_10bp[p_b0:p_b1] = 1
                lbl_state_10bp[max(0, min(p_b0, ttz_b)) : p_b0] = 2

    # True sense-strand unstable divergent PROMPT / eRNA (State 3) with real sense nascent signal
    # paired with a diverging opposite-strand gene on nasc_anti_1bp / rna_anti_1bp.
    if add_sense_prompt and n_nasc > 0:
        active_m = list(range(n_nasc)) if regime != "partial_nascent" else [0]
        if strand == "+":
            opp_tss = int(rng.integers(250, 500))
            pr_tss = opp_tss + int(rng.integers(100, 280))
            pr_end = min(genes[0]["start"] - 400, pr_tss + int(rng.integers(350, 750)))
            if pr_end - pr_tss >= 250:
                for m in active_m:
                    u_rate = float(rng.uniform(0.4, 2.5)) * nasc_norms[m] * depth_factors_nasc[m]
                    u_pause = u_rate * (float(rng.uniform(2.5, 6.0)) if is_single_nt else float(rng.uniform(1.5, 3.5)))
                    nasc_sense_ext_1bp[m, pad_bp + pr_tss + 15 : pad_bp + min(pr_end, pr_tss + 110)] += u_pause
                    nasc_sense_ext_1bp[m, pad_bp + min(pr_end, pr_tss + 110) : pad_bp + pr_end] += u_rate
                    nasc_anti_1bp[m, 0:opp_tss] += u_rate * 1.4
                for s in range(n_rna):
                    rna_anti_1bp[s, 0:opp_tss] += rng.poisson(
                        max(0.5, float(rng.uniform(0.5, 2.5)) * rna_norms[s] * depth_factors_rna[s]),
                        size=opp_tss,
                    )
                lbl_tss_1bp[max(0, pr_tss - 2) : min(locus_len_bp, pr_tss + 3)] = 1.0
                lbl_state_10bp[pr_tss // COARSE_BIN_SIZE : (pr_end + COARSE_BIN_SIZE - 1) // COARSE_BIN_SIZE] = 3
        else:
            opp_tss = int(rng.integers(locus_len_bp - 500, locus_len_bp - 250))
            pr_tss = opp_tss - int(rng.integers(100, 280))
            pr_start = max(genes[0]["end"] + 400, pr_tss - int(rng.integers(350, 750)))
            if pr_tss - pr_start >= 250:
                for m in active_m:
                    u_rate = float(rng.uniform(0.4, 2.5)) * nasc_norms[m] * depth_factors_nasc[m]
                    u_pause = u_rate * (float(rng.uniform(2.5, 6.0)) if is_single_nt else float(rng.uniform(1.5, 3.5)))
                    nasc_sense_ext_1bp[m, pad_bp + max(pr_start, pr_tss - 110) : pad_bp + pr_tss - 15] += u_pause
                    nasc_sense_ext_1bp[m, pad_bp + pr_start : pad_bp + max(pr_start, pr_tss - 110)] += u_rate
                    nasc_anti_1bp[m, opp_tss:locus_len_bp] += u_rate * 1.4
                for s in range(n_rna):
                    rna_anti_1bp[s, opp_tss:locus_len_bp] += rng.poisson(
                        max(0.5, float(rng.uniform(0.5, 2.5)) * rna_norms[s] * depth_factors_rna[s]),
                        size=locus_len_bp - opp_tss,
                    )
                lbl_tss_1bp[max(0, pr_tss - 2) : min(locus_len_bp, pr_tss + 3)] = 1.0
                lbl_state_10bp[pr_start // COARSE_BIN_SIZE : (pr_tss + COARSE_BIN_SIZE - 1) // COARSE_BIN_SIZE] = 3

    if len(genes) == 2:
        mid_bp = (genes[0]["end"] + genes[1]["start"]) // 2
        lbl_split_1bp[max(0, mid_bp - 15) : min(locus_len_bp, mid_bp + 15)] = 1.0
        for s in range(n_rna):
            b0, b1 = genes[0]["end"], genes[1]["start"]
            if b1 > b0:
                rna_sense_1bp[s, b0:b1] += rng.poisson(0.25 * rna_norms[s], size=b1 - b0)

    def bin_mean(x: np.ndarray) -> np.ndarray:
        return x.reshape(x.shape[0], n_bins, COARSE_BIN_SIZE).mean(axis=-1)

    def bin_sum(x: np.ndarray) -> np.ndarray:
        return x.reshape(x.shape[0], n_bins, COARSE_BIN_SIZE).sum(axis=-1)

    pad_bins = pad_bp // COARSE_BIN_SIZE
    coarse_x = extract_boundary_coarse_features(
        n_bins=n_bins,
        strand=strand,
        rna_sense_cov_bins=bin_mean(rna_sense_1bp) if n_rna > 0 else None,
        rna_anti_cov_bins=bin_mean(rna_anti_1bp) if n_rna > 0 else None,
        rna_starts_5p_bins=bin_sum(rna_5p_1bp) if n_rna > 0 else None,
        rna_ends_3p_bins=bin_sum(rna_3p_1bp) if n_rna > 0 else None,
        rna_donors_bins=bin_sum(rna_don_1bp) if n_rna > 0 else None,
        rna_acceptors_bins=bin_sum(rna_acc_1bp) if n_rna > 0 else None,
        rna_norms=rna_norms,
        rna_mu_bgs=rna_mu_bgs,
        rna_pre_mrna_ratios=rna_pre_mrna_ratios if n_rna > 0 else None,
        nasc_sense_ext_bins=nasc_sense_ext_1bp.reshape(n_nasc, ext_bp // COARSE_BIN_SIZE, COARSE_BIN_SIZE).mean(axis=-1)
        if n_nasc > 0
        else None,
        nasc_anti_bins=bin_mean(nasc_anti_1bp) if n_nasc > 0 else None,
        nasc_ext_offset=pad_bins,
        nasc_norms=nasc_norms,
        has_nascent=(n_nasc > 0),
        is_single_nt_proseq=is_single_nt,
        canonical_5p_to_3p=True,
    )

    def bin_max_lbl(x: np.ndarray) -> np.ndarray:
        return x.reshape(n_bins, COARSE_BIN_SIZE).max(axis=-1)

    c_tss = bin_max_lbl(lbl_tss_1bp)
    c_tes = bin_max_lbl(lbl_tes_1bp)
    c_ttz = bin_max_lbl(lbl_ttz_1bp)
    c_split = bin_max_lbl(lbl_split_1bp)
    c_state = lbl_state_10bp.copy()
    if strand == "-":
        c_tss = c_tss[::-1].copy()
        c_tes = c_tes[::-1].copy()
        c_ttz = c_ttz[::-1].copy()
        c_split = c_split[::-1].copy()
        c_state = c_state[::-1].copy()

    coarse_sample = {
        "coarse_x": coarse_x.astype(np.float32),
        "coarse_tss": c_tss.astype(np.float32),
        "coarse_tes": c_tes.astype(np.float32),
        "coarse_ttz": c_ttz.astype(np.float32),
        "coarse_split": c_split.astype(np.float32),
        "coarse_state": c_state.astype(np.int64),
        "coarse_has_nascent": np.float32(1.0 if n_nasc > 0 else 0.0),
        "chrom": chrom,
    }

    fine_samples: List[Dict[str, np.ndarray]] = []
    centers: List[int] = [genes[0]["tss"], genes[0]["tes"]]
    if len(genes) == 2:
        centers.append((genes[0]["end"] + genes[1]["start"]) // 2)
    for center in centers:
        ws = center - FINE_HALF_WINDOW
        we = ws + FINE_WINDOW_LEN
        if ws < 0 or we > locus_len_bp:
            continue
        ext_s = pad_bp + ws - 2000
        ext_e = pad_bp + we + 2000
        fx = extract_boundary_fine_features(
            win_len=FINE_WINDOW_LEN,
            strand=strand,
            rna_sense_cov_1bp=rna_sense_1bp[:, ws:we] if n_rna > 0 else None,
            rna_anti_cov_1bp=rna_anti_1bp[:, ws:we] if n_rna > 0 else None,
            rna_starts_5p_1bp=rna_5p_1bp[:, ws:we] if n_rna > 0 else None,
            rna_ends_3p_1bp=rna_3p_1bp[:, ws:we] if n_rna > 0 else None,
            rna_donors_1bp=rna_don_1bp[:, ws:we] if n_rna > 0 else None,
            rna_acceptors_1bp=rna_acc_1bp[:, ws:we] if n_rna > 0 else None,
            rna_norms=rna_norms,
            rna_mu_bgs=rna_mu_bgs,
            rna_pre_mrna_ratios=rna_pre_mrna_ratios if n_rna > 0 else None,
            nasc_sense_ext_1bp=nasc_sense_ext_1bp[:, max(0, ext_s) : min(ext_bp, ext_e)] if n_nasc > 0 else None,
            nasc_anti_1bp=nasc_anti_1bp[:, ws:we] if n_nasc > 0 else None,
            nasc_ext_offset=max(0, (pad_bp + ws) - max(0, ext_s)),
            nasc_norms=nasc_norms,
            has_nascent=(n_nasc > 0),
            is_single_nt_proseq=is_single_nt,
            canonical_5p_to_3p=True,
        )
        ftss = lbl_tss_1bp[ws:we].copy()
        ftes = lbl_tes_1bp[ws:we].copy()
        fsplit = lbl_split_1bp[ws:we].copy()
        if strand == "-":
            ftss = ftss[::-1].copy()
            ftes = ftes[::-1].copy()
            fsplit = fsplit[::-1].copy()
        b_genomic = max(0, min(n_bins - 1, center // COARSE_BIN_SIZE))
        center_bin_canon = (n_bins - 1 - b_genomic) if strand == "-" else b_genomic
        fine_samples.append(
            {
                "fine_x": fx.astype(np.float32),
                "fine_tss": ftss.astype(np.float32),
                "fine_tes": ftes.astype(np.float32),
                "fine_split": fsplit.astype(np.float32),
                "parent_coarse_idx": np.int32(0),
                "center_bin": np.int32(center_bin_canon),
                "chrom": chrom,
            }
        )

    scorer_samples: List[Dict[str, Any]] = []
    if n_rna > 0:
        has_nasc_locus = n_nasc > 0
        for gene_idx, gene in enumerate(genes):
            exons = gene["exons"]
            k = len(exons)
            has_fasta_sim = bool(rng.random() < 0.5)
            # Sample dynamic-range multiplier covering low lncRNA depth (0.02..0.2x norm),
            # moderate (1x), mid-high (3..20x), and ultra-high (20..100x)
            u_dyn = float(rng.random())
            if u_dyn < 0.25:
                target_norm_cov = float(rng.uniform(0.02, 0.20))
                act_ratios = [
                    float(gene["expr_per_sample"][s]) / max(1.0, float(rna_norms[s]))
                    for s in gene["active_rna"]
                ]
                base_mean = max(1e-4, float(np.mean(act_ratios)) if act_ratios else 1.0)
                expr_mult = target_norm_cov / base_mean
            elif u_dyn < 0.55:
                expr_mult = 1.0
            elif u_dyn < 0.82:
                expr_mult = float(rng.uniform(3.0, 20.0))
            else:
                expr_mult = float(rng.uniform(20.0, 100.0))
            scaled_expr = gene["expr_per_sample"] * expr_mult
            gene_recs: List[Dict[str, Any]] = []

            gene_recs.append(
                _build_scorer_record(
                    rng=rng,
                    chrom=chrom,
                    strand=strand,
                    exons=exons,
                    n_rna=n_rna,
                    rna_norms=rna_norms,
                    rna_mu_bgs=rna_mu_bgs,
                    rna_pre_mrna_ratios=rna_pre_mrna_ratios,
                    expr_per_sample=scaled_expr,
                    active_rna=gene["active_rna"],
                    has_nascent_locus=has_nasc_locus,
                    has_fasta=has_fasta_sim,
                    is_positive=True,
                    ttz_end=gene["ttz"],
                )
            )
            # Minor alternative isoform positive (teaches locus attention not to suppress valid lower-TPM isoforms)
            if k >= 3 and rng.random() < 0.45:
                alt_exons = [exons[0]] + list(exons[2:])
                alt_expr = scaled_expr * float(rng.uniform(0.12, 0.55))
                gene_recs.append(
                    _build_scorer_record(
                        rng=rng,
                        chrom=chrom,
                        strand=strand,
                        exons=alt_exons,
                        n_rna=n_rna,
                        rna_norms=rna_norms,
                        rna_mu_bgs=rna_mu_bgs,
                        rna_pre_mrna_ratios=rna_pre_mrna_ratios,
                        expr_per_sample=alt_expr,
                        active_rna=gene["active_rna"],
                        has_nascent_locus=has_nasc_locus,
                        has_fasta=has_fasta_sim,
                        is_positive=True,
                        ttz_end=gene["ttz"],
                    )
                )
            # Truncated partial subchain c/j negative sibling (exercises g[25] + locus competition)
            if k >= 3 and rng.random() < 0.65:
                part_exons = list(exons[:-1]) if rng.random() < 0.5 else list(exons[1:])
                part_expr = scaled_expr * float(rng.uniform(0.10, 0.45))
                gene_recs.append(
                    _build_scorer_record(
                        rng=rng,
                        chrom=chrom,
                        strand=strand,
                        exons=part_exons,
                        n_rna=n_rna,
                        rna_norms=rna_norms,
                        rna_mu_bgs=rna_mu_bgs,
                        rna_pre_mrna_ratios=rna_pre_mrna_ratios,
                        expr_per_sample=part_expr,
                        active_rna=gene["active_rna"],
                        has_nascent_locus=has_nasc_locus,
                        has_fasta=has_fasta_sim,
                        is_positive=False,
                        ttz_end=gene["ttz"],
                    )
                )

            neg_exons = list(exons)
            if k >= 2 and rng.random() < 0.5:
                neg_exons = [(exons[0][0], exons[0][1]), (exons[-1][0], min(locus_len_bp, exons[-1][1] + 500))]
            # 40% high-expression structural/boundary/intron-retention decoys so g[6]>6 is NOT a shortcut
            is_high_expr_decoy = float(rng.random()) < 0.40
            neg_expr = (
                scaled_expr * float(rng.uniform(0.5, 1.0))
                if is_high_expr_decoy
                else gene["expr_per_sample"] * float(rng.uniform(0.05, 0.25))
            )
            gene_recs.append(
                _build_scorer_record(
                    rng=rng,
                    chrom=chrom,
                    strand=strand,
                    exons=neg_exons,
                    n_rna=n_rna,
                    rna_norms=rna_norms,
                    rna_mu_bgs=rna_mu_bgs,
                    rna_pre_mrna_ratios=rna_pre_mrna_ratios,
                    expr_per_sample=neg_expr,
                    active_rna=gene["active_rna"],
                    has_nascent_locus=has_nasc_locus,
                    has_fasta=has_fasta_sim,
                    is_positive=False,
                    ttz_end=gene["ttz"],
                    high_expr_decoy=is_high_expr_decoy,
                )
            )
            for rec in gene_recs:
                rec["locus_id"] = int(gene_idx)
            populate_locus_relative_features(gene_recs)
            scorer_samples.extend(gene_recs)

    return coarse_sample, fine_samples, scorer_samples


def _make_synthetic_gene(rng: np.random.Generator, g_start: int, g_end: int, strand: str) -> Dict[str, Any]:
    n_exons = int(rng.integers(1, 7))
    exons: List[Tuple[int, int]] = []
    if n_exons == 1:
        exons.append((g_start, min(g_end, g_start + int(rng.integers(250, 900)))))
    else:
        cursor = g_start
        step = max(220, (g_end - g_start) // n_exons)
        for _ in range(n_exons):
            ex_len = int(rng.integers(90, min(260, max(95, step - 80))))
            es = cursor
            ee = min(g_end, es + ex_len)
            if ee <= es + 20:
                break
            exons.append((es, ee))
            cursor = ee + int(rng.integers(80, max(90, step - ex_len + 40)))
            if cursor >= g_end - 60:
                break
        if not exons:
            exons = [(g_start, g_start + 250)]

    start, end = exons[0][0], exons[-1][1]
    if strand == "+":
        tss, tes = start, end
        ttz = min(COARSE_WINDOW_BINS * COARSE_BIN_SIZE - 10, tes + int(rng.integers(150, 600)))
    else:
        tss, tes = end, start
        ttz = max(10, tes - int(rng.integers(150, 600)))
    return {
        "start": start,
        "end": end,
        "tss": tss,
        "tes": tes,
        "ttz": ttz,
        "exons": exons,
    }


def _build_scorer_record(
    *,
    rng: np.random.Generator,
    chrom: str,
    strand: str,
    exons: Sequence[Tuple[int, int]],
    n_rna: int,
    rna_norms: Sequence[float],
    rna_mu_bgs: Sequence[float],
    expr_per_sample: np.ndarray,
    active_rna: set[int],
    has_nascent_locus: bool,
    has_fasta: bool,
    is_positive: bool,
    ttz_end: int,
    high_expr_decoy: bool = False,
    rna_pre_mrna_ratios: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    k = len(exons)
    exon_cov = np.zeros((k, n_rna), dtype=np.float32)
    exon_cov_cv = np.zeros((k, n_rna), dtype=np.float32)
    exon_adj_intron = np.zeros((k, n_rna), dtype=np.float32)
    weights = np.zeros(n_rna, dtype=np.float32)
    probs = np.zeros(n_rna, dtype=np.float32)

    for s in range(n_rna):
        if s in active_rna:
            base = float(expr_per_sample[s])
            if is_positive or high_expr_decoy:
                weights[s] = base
                probs[s] = float(rng.uniform(0.75, 0.995))
            else:
                weights[s] = base * float(rng.uniform(0.15, 0.5))
                probs[s] = float(rng.uniform(0.1, 0.55))
            for ei in range(k):
                exon_cov[ei, s] = weights[s] * float(rng.uniform(0.8, 1.2) if is_positive else rng.uniform(0.15, 2.2))
                exon_cov_cv[ei, s] = float(rng.uniform(0.08, 0.4) if is_positive else rng.uniform(0.55, 1.9))
                exon_adj_intron[ei, s] = weights[s] * float(rng.uniform(0.005, 0.08) if is_positive else rng.uniform(0.35, 0.95))
        else:
            probs[s] = float(rng.uniform(0.0, 0.1))
            exon_adj_intron[:, s] = rna_mu_bgs[s]

    j_sup = [float(np.sum(weights) * rng.uniform(0.4, 0.9)) if is_positive else float(rng.uniform(0.0, 3.0)) for _ in range(max(0, k - 1))]
    j_ent = [float(rng.uniform(0.35, 0.95)) if is_positive else float(rng.uniform(0.0, 0.55)) for _ in range(max(0, k - 1))]
    j_phase = [float(rng.uniform(0.4, 1.0)) if is_positive else float(rng.uniform(0.0, 0.2)) for _ in range(max(0, k - 1))]
    act_frac = len(active_rna) / max(1, n_rna)
    j_act = [act_frac for _ in range(max(0, k - 1))]
    j_canon = (
        [2.5 if is_positive else float(rng.choice([-3.5, -3.5, 0.0, 2.5])) for _ in range(max(0, k - 1))]
        if has_fasta
        else [0.0 for _ in range(max(0, k - 1))]
    )

    # Eliminate polya_lo shortcut: 40% of has_fasta positives are non-polyA (polya_lo = 0.0)
    if has_fasta and is_positive:
        polya_lo = 0.0 if float(rng.random()) < 0.40 else float(rng.choice([1.6, 2.2]))
    else:
        polya_lo = 0.0
    has_tot_rna = bool(rna_pre_mrna_ratios and any(float(r) >= 0.08 for r in rna_pre_mrna_ratios))
    if not has_fasta:
        atract_pen = 0.0
    elif is_positive:
        atract_pen = 0.0
    elif has_tot_rna:
        atract_pen = 0.0 if float(rng.random()) < 0.70 else float(rng.choice([-4.0, 0.0]))
    else:
        atract_pen = float(rng.choice([-4.0, -4.0, 0.0]))

    # Simulate both full-genome TPM scale (70%) and small-genome/single-locus sim/ TPM scale (30%)
    if rng.random() < 0.70:
        tpm_scale = float(rng.uniform(5.0, 200.0))
        tpm_sim = [
            (max(0.0, float(weights[s])) / max(1.0, float(rna_norms[s]))) * tpm_scale
            for s in range(n_rna)
        ]
    else:
        locus_sum_w = max(1e-3, float(np.sum(np.maximum(0.0, weights))) * float(rng.uniform(1.0, 6.0)))
        tpm_sim = [
            (max(0.0, float(weights[s])) / locus_sum_w) * 1_000_000.0
            for s in range(n_rna)
        ]

    # Realistic sum(exon_len)/200 * expr * contrast delta_mdl spanning up to ~2,000,000 (g[6] up to ~14)
    exon_len_sum = float(sum(max(1, ee - es) for es, ee in exons))
    # Scale effective transcript length up for high-expression multi-exon realism (up to ~6 kb)
    len_scale = (exon_len_sum / 200.0) * (float(rng.uniform(1.0, 5.0)) if is_positive or high_expr_decoy else 1.0)
    w_sum = float(np.sum(np.maximum(0.0, weights)))
    if is_positive:
        contrast_m = float(rng.uniform(0.8, 3.0))
        delta_mdl_sim = -max(5.0, min(2_200_000.0, w_sum * len_scale * contrast_m))
        if rng.random() < 0.15:
            # Explicit ultra-high-expression multi-exon regime matching chr12 cov=1700..6500 (g[6] in [9, 14])
            delta_mdl_sim = -float(np.exp(rng.uniform(math.log(50_000.0), math.log(2_200_000.0))))
    elif high_expr_decoy:
        # High-expression negative decoy (high |delta_mdl| & high cov, but bad contrast/boundaries/A-tract)
        contrast_m = float(rng.uniform(0.3, 1.5))
        delta_mdl_sim = -max(500.0, min(1_800_000.0, w_sum * len_scale * contrast_m))
    else:
        # Exercise both slightly negative and positive delta_mdl_on_removal (signed asinh g[6])
        delta_mdl_sim = float(rng.uniform(-12.0, 12.0))

    has_lr_sim = bool(rng.random() < 0.25)
    lr_sup_sim = (
        float(rng.uniform(1.0, 40.0))
        if (has_lr_sim and is_positive and rng.random() < 0.75)
        else (float(rng.uniform(0.0, 2.0)) if (has_lr_sim and not is_positive and rng.random() < 0.15) else 0.0)
    )
    if k >= 3 and rng.random() < 0.35:
        total_bub = int(rng.integers(1, 4))
        phased_bub = total_bub if (is_positive and rng.random() < 0.75) else int(rng.integers(0, total_bub + 1))
        ident_score = float(rng.uniform(0.65, 1.0)) if is_positive else float(rng.uniform(0.15, 0.85))
        safe_frac = float(rng.uniform(0.60, 1.0)) if is_positive else float(rng.uniform(0.20, 0.85))
    else:
        total_bub = 0
        phased_bub = 0
        ident_score = 1.0
        safe_frac = 1.0
    cotx_sim = (
        (float(rng.uniform(0.45, 0.98)) if is_positive else float(rng.uniform(0.05, 0.55)))
        if has_nascent_locus
        else None
    )
    hl_sim = (
        (float(rng.uniform(0.5, 10.0)) if is_positive else float(rng.uniform(0.05, 2.0)))
        if has_nascent_locus
        else None
    )

    tokens, global_feats = extract_path_scorer_features(
        chrom=chrom,
        strand=strand,
        exons=exons,
        exon_cov=exon_cov,
        exon_cov_cv=exon_cov_cv,
        exon_adj_intron_cov=exon_adj_intron,
        junc_supports=j_sup,
        junc_overhang_entropies=j_ent,
        junc_phasing_ratios=j_phase,
        junc_active_sample_fracs=j_act,
        weights_per_sample=weights,
        present_prob_per_sample=probs,
        tpm_per_sample=tpm_sim,
        rna_norms=rna_norms,
        locus_bg_per_sample=rna_mu_bgs,
        delta_mdl_on_removal=delta_mdl_sim,
        p_tss=float(rng.uniform(0.15, 0.90)) if is_positive else float(rng.uniform(0.02, 0.35)),
        p_tes=float(rng.uniform(0.15, 0.90)) if is_positive else float(rng.uniform(0.02, 0.35)),
        has_nascent_locus=has_nascent_locus,
        nascent_rate=float(rng.uniform(0.8, 5.0)) if (has_nascent_locus and is_positive) else 0.1,
        pause_index=float(rng.uniform(2.0, 8.0)) if (has_nascent_locus and is_positive) else 0.5,
        ttz_end=ttz_end if (has_nascent_locus and is_positive) else None,
        locus_start=0,
        locus_end=COARSE_WINDOW_BINS * COARSE_BIN_SIZE,
        tss_pause_dist=float(rng.uniform(25.0, 90.0)) if (has_nascent_locus and is_positive) else None,
        is_guide_seeded=False,
        seq_provider=None,
        junc_canonical_logodds_override=j_canon,
        polya_logodds_override=polya_lo,
        atract_penalty_override=atract_pen,
        has_fasta_override=has_fasta,
        rna_pre_mrna_ratios=rna_pre_mrna_ratios,
        rna_mu_bgs=rna_mu_bgs,
        identifiability_score=ident_score,
        safe_core_frac=safe_frac,
        phased_bubbles=phased_bub,
        total_bubbles=total_bub,
        long_read_support=lr_sup_sim,
        has_long_read_cohort=has_lr_sim,
        cotx_splicing_eff=cotx_sim,
        relative_half_life=hl_sim,
    )

    ex_tuples = [(int(s), int(e)) for s, e in exons]
    depth_norm_feats = compute_depth_normalized_features(
        num_exons=k,
        junc_supports=j_sup,
        weights_per_sample=weights,
        present_prob_per_sample=probs,
        rna_norms=rna_norms,
        locus_bg_per_sample=rna_mu_bgs,
        rna_mu_bgs=rna_mu_bgs,
    )
    return {
        "tokens": tokens,
        "global_feats": global_feats,
        "depth_norm_feats": depth_norm_feats,
        "locus_bg_ratio": np.float32(1.0 if is_positive else rng.uniform(1.0, 3.0)),
        "label": np.float32(1.0 if is_positive else 0.0),
        "sample_weight": np.float32(1.0),
        "chrom": chrom,
        "exons": ex_tuples,
        "exon_coords": np.asarray(ex_tuples, dtype=np.int32).reshape(len(ex_tuples), 2)
        if ex_tuples
        else np.zeros((0, 2), dtype=np.int32),
        "introns": [(int(exons[i][1]), int(exons[i + 1][0])) for i in range(max(0, len(exons) - 1))],
    }


# ---------------------------------------------------------------------------
# sim/ Cohort Ingestion
# ---------------------------------------------------------------------------


def ingest_sim_directory(
    sim_dir: Path,
    rng: np.random.Generator,
) -> Tuple[List[Dict[str, np.ndarray]], List[Dict[str, np.ndarray]], List[Dict[str, Any]]]:
    coarse_all: List[Dict[str, np.ndarray]] = []
    fine_all: List[Dict[str, np.ndarray]] = []
    scorer_all: List[Dict[str, Any]] = []

    if not sim_dir.exists():
        return coarse_all, fine_all, scorer_all

    train_list = sorted(TRAIN_CHROMS)
    val_list = sorted(VAL_CHROMS)
    for json_path in sorted(sim_dir.rglob("*.json")):
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict) or "transcripts" not in data:
            continue
        for idx, tx in enumerate(data.get("transcripts", [])):
            raw_chrom = str(tx.get("chrom", train_list[idx % len(train_list)]))
            norm = normalize_chrom_name(raw_chrom)
            if norm not in TRAIN_CHROMS and norm not in VAL_CHROMS:
                norm = val_list[idx % len(val_list)] if (idx % 10 == 0) else train_list[idx % len(train_list)]
            split = classify_chrom_split(norm)
            if split is None:
                continue
            cohort_size = int(rng.choice(COHORT_SIZES))
            regime = sample_modality_regime(rng, allow_nascent_only=True)
            c, f_list, s_list = _simulate_locus_boundary_and_paths(rng, norm, split, cohort_size, regime)
            parent_c_idx = len(coarse_all)
            coarse_all.append(c)
            for f_rec in f_list:
                f_rec["parent_coarse_idx"] = np.int32(parent_c_idx)
            fine_all.extend(f_list)
            base_lid = len(scorer_all) + idx * 16
            for rec in s_list:
                rec["locus_id"] = int(rec.get("locus_id", 0)) + base_lid
            scorer_all.extend(s_list)

    return coarse_all, fine_all, scorer_all


# ---------------------------------------------------------------------------
# Real Manifest Cohort Processing (Boundary + Scorer)
# ---------------------------------------------------------------------------


def _build_nasc_sources(cohort: Dict[str, Any]) -> List[Dict[str, Any]]:
    sources: List[Dict[str, Any]] = []
    for item in cohort.get("nascent_bams", []):
        if isinstance(item, str):
            sources.append({"kind": "bam", "path": item, "polarity": "auto", "resolution": "auto"})
        else:
            sources.append(
                {
                    "kind": "bam",
                    "path": str(item["path"]),
                    "polarity": item.get("polarity", "auto"),
                    "resolution": item.get("resolution", "auto"),
                }
            )
    for item in cohort.get("nascent_tracks", []):
        sources.append(
            {
                "kind": "bw",
                "plus": str(item["plus"]),
                "minus": str(item["minus"]),
                "polarity": "paired_track",
                "resolution": item.get("resolution", "fragment_body"),
            }
        )
    return sources


def _gtf_has_feat_comments(gtf_path: Path, max_lines: int = 256) -> bool:
    from training.real_data import _open_text_auto

    try:
        with _open_text_auto(gtf_path) as fh:
            for idx, line in enumerate(fh):
                if line.startswith("#!feat\t"):
                    return True
                if idx >= max_lines:
                    break
    except OSError:
        return False
    return False


def process_real_cohorts(
    cohorts: Sequence[Dict[str, Any]],
    rng: np.random.Generator,
    *,
    auto_calibrate: bool = True,
    max_loci: Optional[int] = None,
    max_candidates: Optional[int] = None,
    augment_hard_negatives: bool = True,
    downsample_fracs: Optional[Sequence[float] | str] = None,
    downsample_seed: int = DEFAULT_DOWNSAMPLE_SEED,
    downsample_cache_dir: Optional[Path | str] = None,
    confluence_bin: Optional[Path | str] = None,
    threads: int = 4,
) -> Tuple[
    Dict[str, List[Dict[str, np.ndarray]]],
    Dict[str, List[Dict[str, np.ndarray]]],
    Dict[str, List[Dict[str, Any]]],
]:
    coarse_by_split: Dict[str, List[Dict[str, np.ndarray]]] = {"train": [], "val": []}
    fine_by_split: Dict[str, List[Dict[str, np.ndarray]]] = {"train": [], "val": []}
    scorer_by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": []}
    locus_offset = 0

    cohorts_with_ds = expand_downsampled_cohorts(
        cohorts,
        downsample_fracs=downsample_fracs,
        downsample_seed=downsample_seed,
        downsample_cache_dir=downsample_cache_dir,
        confluence_bin=confluence_bin,
        threads=threads,
    )

    expanded_cohorts: List[Dict[str, Any]] = []
    for raw_cohort in cohorts_with_ds:
        _validate_cohort_anti_leakage(raw_cohort, context="prepare_shards cohort")
        c_work = dict(raw_cohort)
        if c_work.get("rust_calib_json") and not c_work.get("rna_calibs") and c_work.get("rna_bams"):
            try:
                r_cals, _ = resolve_calibs_from_rust_json(
                    c_work["rust_calib_json"],
                    [Path(p) for p in c_work.get("rna_bams", [])],
                    [],
                )
                c_work["rna_calibs"] = r_cals
            except Exception:
                pass
        if (
            max_loci != 0
            and not c_work.get("pure_total_rna")
            and c_work.get("expand_total_rna", True)
        ):
            grp_list = expand_boundary_total_rna_groups([c_work])
            for gi, grp_c in enumerate(grp_list):
                if gi > 0 and grp_c.get("pure_total_rna"):
                    grp_c["candidates_gtf"] = c_work.get("pure_total_rna_candidates_gtf")
                expanded_cohorts.append(grp_c)
        else:
            expanded_cohorts.append(c_work)

    for cohort in expanded_cohorts:
        _validate_cohort_anti_leakage(cohort, context="prepare_shards cohort")
        truth_gtf = Path(cohort["truth_gtf"])
        allowed_all = TRAIN_CHROMS | VAL_CHROMS
        tx_by_chrom = parse_gtf_transcripts(truth_gtf, allowed_chroms=allowed_all)
        cands_gtf = Path(cohort["candidates_gtf"]) if cohort.get("candidates_gtf") else None
        pacbio_gtfs = cohort.get("pacbio_gtfs") or cohort.get("pacbio_gtf")
        rust_calib_json = cohort.get("rust_calib_json")
        ds_frac = float(cohort.get("downsample_frac", 1.0))
        already_ds_bams = bool(cohort.get("already_downsampled_bams", False))
        needs_in_memory_ds = ds_frac < 1.0 and not already_ds_bams
        skip_boundary_and_calib = (
            max_loci == 0
            and not needs_in_memory_ds
            and cands_gtf is not None
            and _gtf_has_feat_comments(cands_gtf)
        )

        if skip_boundary_and_calib:
            rs = extract_real_scorer_samples(
                cohort=cohort,
                candidates_gtf=cands_gtf,
                truth_by_chrom=tx_by_chrom,
                rna_bams=[Path(p) for p in cohort.get("rna_bams", [])],
                rna_calibs=list(cohort.get("rna_calibs") or []),
                nasc_sources=[],
                fasta_provider=None,
                rng=rng,
                sample_regime_fn=sample_modality_regime,
                max_candidates=max_candidates,
                augment_hard_negatives=False,
                cache=None,
                rust_calib_json=rust_calib_json,
                pacbio_gtfs=pacbio_gtfs,
            )
            max_lid = locus_offset - 1
            for sp in ("train", "val"):
                for rec in rs[sp]:
                    lid = int(rec.get("locus_id", 0)) + locus_offset
                    rec["locus_id"] = lid
                    if lid > max_lid:
                        max_lid = lid
                scorer_by_split[sp].extend(rs[sp])
            locus_offset = max_lid + 1
            continue

        calib_loci = _sample_calib_loci(tx_by_chrom, max_loci=80)

        rna_bams = [Path(p) for p in cohort.get("rna_bams", [])]
        explicit_modes = cohort.get("rna_strand_modes")
        explicit_norms = cohort.get("rna_norms")
        explicit_bgs = cohort.get("rna_mu_bgs")
        raw_nasc = _build_nasc_sources(cohort)

        with HandleCache() as handle_cache:
            if rust_calib_json:
                rna_calibs, nasc_sources = resolve_calibs_from_rust_json(
                    rust_calib_json, rna_bams, raw_nasc
                )
            else:
                pre_calibs = list(cohort.get("rna_calibs") or [])
                rna_calibs = []
                for i, bpath in enumerate(rna_bams):
                    if i < len(pre_calibs):
                        cal = dict(pre_calibs[i])
                    else:
                        need_auto = (
                            auto_calibrate
                            and (
                                not explicit_norms
                                or explicit_norms == "auto"
                                or not explicit_bgs
                                or explicit_bgs == "auto"
                                or not explicit_modes
                                or explicit_modes == "auto"
                            )
                        )
                        cal = calibrate_rna_bam(bpath, calib_loci, cache=handle_cache) if need_auto else {
                            "strand_mode": "rf",
                            "norm_factor": 10.0,
                            "mu_bg": 0.05,
                            "pre_mrna_ratio": 0.02,
                        }
                    rna_calibs.append(cal)

                nasc_sources = []
                for m, src in enumerate(raw_nasc):
                    cal_n = calibrate_nascent_source(src, calib_loci, cache=handle_cache) if auto_calibrate else dict(
                        src, active_uq_norm=1.0, noise_floor=0.01
                    )
                    nasc_sources.append(cal_n)

            for i, bpath in enumerate(rna_bams):
                cal = rna_calibs[i]
                if isinstance(explicit_modes, list) and i < len(explicit_modes) and explicit_modes[i] != "auto":
                    cal["strand_mode"] = explicit_modes[i]
                if isinstance(explicit_norms, list) and i < len(explicit_norms) and explicit_norms[i] != "auto":
                    cal["norm_factor"] = float(explicit_norms[i])
                if isinstance(explicit_bgs, list) and i < len(explicit_bgs) and explicit_bgs[i] != "auto":
                    cal["mu_bg"] = float(explicit_bgs[i])
                print(
                    f"[prepare_shards] RNA calib {bpath.name}: mode={cal['strand_mode']} "
                    f"norm={cal['norm_factor']:.2f} mu_bg={cal['mu_bg']:.4f}",
                    flush=True,
                )

            explicit_nnorms = cohort.get("nascent_norms")
            explicit_nnoise = cohort.get("nascent_noise_floors")
            for m, src in enumerate(raw_nasc):
                cal_n = nasc_sources[m]
                if isinstance(explicit_nnorms, list) and m < len(explicit_nnorms) and explicit_nnorms[m] != "auto":
                    cal_n["active_uq_norm"] = float(explicit_nnorms[m])
                if isinstance(explicit_nnoise, list) and m < len(explicit_nnoise) and explicit_nnoise[m] != "auto":
                    cal_n["noise_floor"] = float(explicit_nnoise[m])
                if "is_single_nt_proseq" in cohort and src.get("resolution") == "auto":
                    cal_n["resolution"] = "single_nt" if cohort["is_single_nt_proseq"] else "fragment_body"
                print(
                    f"[prepare_shards] Nascent calib [{cal_n['kind']}]: pol={cal_n['polarity']} "
                    f"res={cal_n['resolution']} norm={cal_n['active_uq_norm']:.3f} noise={cal_n['noise_floor']:.4f}",
                    flush=True,
                )

            if max_loci != 0:
                procap = parse_bed_sites(Path(cohort["procap_bed"])) if cohort.get("procap_bed") else {}
                polyasite = parse_bed_sites(Path(cohort["polyasite_bed"])) if cohort.get("polyasite_bed") else {}

                rc, rf = extract_real_boundary_samples(
                    cohort=cohort,
                    tx_by_chrom=tx_by_chrom,
                    rna_bams=rna_bams,
                    rna_calibs=rna_calibs,
                    nasc_sources=nasc_sources,
                    procap=procap,
                    polyasite=polyasite,
                    rng=rng,
                    sample_regime_fn=sample_modality_regime,
                    depth_dropout_fn=apply_depth_dropout,
                    coarse_window_bins=COARSE_WINDOW_BINS,
                    max_loci=max_loci,
                    cache=handle_cache,
                    rust_calib_json=Path(rust_calib_json) if rust_calib_json else None,
                )
                for sp in ("train", "val"):
                    base_c = len(coarse_by_split[sp])
                    coarse_by_split[sp].extend(rc[sp])
                    for f_rec in rf[sp]:
                        pidx = int(f_rec.get("parent_coarse_idx", -1))
                        if pidx >= 0:
                            f_rec["parent_coarse_idx"] = np.int32(pidx + base_c)
                    fine_by_split[sp].extend(rf[sp])

            if cands_gtf is not None:
                fasta_prov = FastaProvider(Path(cohort["fasta"])) if cohort.get("fasta") else None
                try:
                    rs = extract_real_scorer_samples(
                        cohort=cohort,
                        candidates_gtf=cands_gtf,
                        truth_by_chrom=tx_by_chrom,
                        rna_bams=rna_bams,
                        rna_calibs=rna_calibs,
                        nasc_sources=nasc_sources,
                        fasta_provider=fasta_prov,
                        rng=rng,
                        sample_regime_fn=sample_modality_regime,
                        max_candidates=max_candidates,
                        augment_hard_negatives=augment_hard_negatives,
                        cache=handle_cache,
                        rust_calib_json=rust_calib_json,
                        pacbio_gtfs=pacbio_gtfs,
                    )
                    max_lid = locus_offset - 1
                    for sp in ("train", "val"):
                        for rec in rs[sp]:
                            lid = int(rec.get("locus_id", 0)) + locus_offset
                            rec["locus_id"] = lid
                            if lid > max_lid:
                                max_lid = lid
                        scorer_by_split[sp].extend(rs[sp])
                    locus_offset = max_lid + 1
                finally:
                    if fasta_prov is not None:
                        fasta_prov.close()

    return coarse_by_split, fine_by_split, scorer_by_split


# ---------------------------------------------------------------------------
# Shard Writing & 2 GB Enforcement
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_boundary_shards(
    out_dir: Path,
    split: str,
    coarse_records: List[Dict[str, np.ndarray]],
    fine_records: List[Dict[str, np.ndarray]],
    shard_max_records: int = 2048,
) -> List[Dict[str, Any]]:
    allowed = TRAIN_CHROMS if split == "train" else VAL_CHROMS
    metas: List[Dict[str, Any]] = []
    if not coarse_records and not fine_records:
        return metas

    # Bucket fine records by their parent_coarse_idx so every fine window lives in the
    # same shard as its parent coarse window (remapping parent indices to shard-local [0, len(c_slice))).
    n_coarse = len(coarse_records)
    fine_by_parent: Dict[int, List[Dict[str, np.ndarray]]] = {}
    orphan_fines: List[Dict[str, np.ndarray]] = []
    for f_rec in fine_records:
        pidx = int(f_rec.get("parent_coarse_idx", -1))
        if 0 <= pidx < n_coarse:
            fine_by_parent.setdefault(pidx, []).append(f_rec)
        else:
            orphan_fines.append(f_rec)

    shard_pairs: List[Tuple[List[Dict[str, np.ndarray]], List[Tuple[Dict[str, np.ndarray], int]]]] = []
    if n_coarse > 0:
        n_c_shards = (n_coarse + shard_max_records - 1) // shard_max_records
        for si in range(n_c_shards):
            c_start = si * shard_max_records
            c_end = min(n_coarse, (si + 1) * shard_max_records)
            c_slice = coarse_records[c_start:c_end]
            f_entries: List[Tuple[Dict[str, np.ndarray], int]] = []
            for global_c_idx in range(c_start, c_end):
                local_c_idx = global_c_idx - c_start
                for f_rec in fine_by_parent.get(global_c_idx, ()):
                    f_entries.append((f_rec, local_c_idx))
            shard_pairs.append((c_slice, f_entries))
        if orphan_fines:
            for f_rec in orphan_fines:
                shard_pairs[-1][1].append((f_rec, -1))
    else:
        n_f_shards = (len(orphan_fines) + shard_max_records - 1) // shard_max_records
        for si in range(n_f_shards):
            f_sub = orphan_fines[si * shard_max_records : (si + 1) * shard_max_records]
            shard_pairs.append(([], [(f_rec, -1) for f_rec in f_sub]))

    for si, (c_slice, f_entries) in enumerate(shard_pairs):
        if not c_slice and not f_entries:
            continue

        for rec in c_slice:
            ch = assert_not_test_chrom(str(rec["chrom"]), f"boundary_{split}")
            if ch not in allowed:
                raise AssertionError(f"Chrom {ch} does not belong to split '{split}'")
        for rec, _local_pidx in f_entries:
            ch = assert_not_test_chrom(str(rec["chrom"]), f"boundary_{split}")
            if ch not in allowed:
                raise AssertionError(f"Chrom {ch} does not belong to split '{split}'")

        payload: Dict[str, np.ndarray] = {}
        if c_slice:
            payload["coarse_x"] = np.stack([r["coarse_x"] for r in c_slice], axis=0)
            payload["coarse_tss"] = np.stack([r["coarse_tss"] for r in c_slice], axis=0)
            payload["coarse_tes"] = np.stack([r["coarse_tes"] for r in c_slice], axis=0)
            payload["coarse_ttz"] = np.stack([r["coarse_ttz"] for r in c_slice], axis=0)
            payload["coarse_split"] = np.stack([r["coarse_split"] for r in c_slice], axis=0)
            payload["coarse_state"] = np.stack([r["coarse_state"] for r in c_slice], axis=0)
            payload["coarse_state_mask"] = np.stack(
                [
                    r.get("coarse_state_mask", np.ones_like(r["coarse_state"], dtype=np.float32))
                    for r in c_slice
                ],
                axis=0,
            ).astype(np.float32)
            payload["coarse_has_nascent"] = np.asarray([r["coarse_has_nascent"] for r in c_slice], dtype=np.float32)
            payload["coarse_chroms"] = np.asarray([str(r["chrom"]) for r in c_slice])
        if f_entries:
            f_slice = [r for r, _ in f_entries]
            payload["fine_x"] = np.stack([r["fine_x"] for r in f_slice], axis=0)
            payload["fine_tss"] = np.stack([r["fine_tss"] for r in f_slice], axis=0)
            payload["fine_tes"] = np.stack([r["fine_tes"] for r in f_slice], axis=0)
            payload["fine_split"] = np.stack([r["fine_split"] for r in f_slice], axis=0)
            payload["fine_parent_coarse_idx"] = np.asarray(
                [local_pidx for _, local_pidx in f_entries], dtype=np.int32
            )
            payload["fine_center_bin"] = np.asarray(
                [int(r.get("center_bin", 0)) for r in f_slice], dtype=np.int32
            )
            payload["fine_chroms"] = np.asarray([str(r["chrom"]) for r in f_slice])

        spath = out_dir / f"boundary_{split}_{si:03d}.npz"
        np.savez_compressed(spath, **payload)
        metas.append(
            {
                "task": "boundary",
                "split": split,
                "path": spath.name,
                "bytes": spath.stat().st_size,
                "sha256": _sha256_file(spath),
                "num_coarse": len(c_slice),
                "num_fine": len(f_entries),
                "chroms": sorted(
                    {str(r["chrom"]) for r in c_slice}
                    | {str(r["chrom"]) for r, _ in f_entries}
                ),
            }
        )
    return metas


def write_scorer_shards(
    out_dir: Path,
    split: str,
    records: List[Dict[str, Any]],
    shard_max_records: int = 8192,
) -> List[Dict[str, Any]]:
    allowed = TRAIN_CHROMS if split == "train" else VAL_CHROMS
    metas: List[Dict[str, Any]] = []
    if not records:
        return metas

    # Group records by locus_id so whole loci are NEVER split across shard boundaries
    locus_buckets: Dict[int, List[Dict[str, Any]]] = {}
    for i, rec in enumerate(records):
        lid = int(rec.get("locus_id", -(i + 1)))
        locus_buckets.setdefault(lid, []).append(rec)

    ordered_groups = list(locus_buckets.values())
    shard_slices: List[List[Dict[str, Any]]] = []
    cur_slice: List[Dict[str, Any]] = []
    for grp in ordered_groups:
        if cur_slice and (len(cur_slice) + len(grp) > shard_max_records):
            shard_slices.append(cur_slice)
            cur_slice = []
        cur_slice.extend(grp)
    if cur_slice:
        shard_slices.append(cur_slice)

    for si, sl in enumerate(shard_slices):
        if not sl:
            continue
        for rec in sl:
            ch = assert_not_test_chrom(str(rec["chrom"]), f"scorer_{split}")
            if ch not in allowed:
                raise AssertionError(f"Chrom {ch} does not belong to split '{split}'")

        max_k = max(int(r["tokens"].shape[0]) for r in sl)
        n = len(sl)
        tokens = np.zeros((n, max_k, PATH_TOKEN_DIM), dtype=np.float32)
        mask = np.zeros((n, max_k), dtype=bool)
        exon_coords = np.zeros((n, max_k, 2), dtype=np.int32)
        for i, r in enumerate(sl):
            k = int(r["tokens"].shape[0])
            if k > 0:
                tokens[i, :k, :] = r["tokens"]
                mask[i, :k] = True
                ec = r.get("exon_coords")
                if ec is not None:
                    ec_arr = np.asarray(ec, dtype=np.int32).reshape(-1, 2)
                    kc = min(k, int(ec_arr.shape[0]))
                    if kc > 0:
                        exon_coords[i, :kc, :] = ec_arr[:kc, :]
                elif r.get("exons"):
                    ex_list = r["exons"]
                    kc = min(k, len(ex_list))
                    if kc > 0:
                        exon_coords[i, :kc, :] = np.asarray(ex_list[:kc], dtype=np.int32)

        max_gdim = max(int(np.asarray(r["global_feats"]).shape[0]) for r in sl)
        padded_gf: List[np.ndarray] = []
        for r in sl:
            gf_r = np.asarray(r["global_feats"], dtype=np.float32)
            if gf_r.shape[0] == max_gdim:
                padded_gf.append(gf_r)
            else:
                buf = np.zeros(max_gdim, dtype=np.float32)
                buf[: gf_r.shape[0]] = gf_r
                if max_gdim >= 40 and "depth_norm_feats" in r and r["depth_norm_feats"] is not None:
                    dn_r = np.asarray(r["depth_norm_feats"], dtype=np.float32)
                    buf[36:40] = dn_r[:4]
                if max_gdim >= 47:
                    bg_v = float(r.get("locus_bg_ratio", 1.0))
                    bg_c = min(1e9, max(1.0, bg_v)) if math.isfinite(bg_v) else 1.0
                    buf[46] = np.float32(math.log(bg_c))
                padded_gf.append(buf)
        global_feats = np.stack(padded_gf, axis=0).astype(np.float32)
        bg_ratio = np.asarray([r["locus_bg_ratio"] for r in sl], dtype=np.float32)
        labels = np.asarray([r["label"] for r in sl], dtype=np.float32)
        sample_weights = np.asarray([float(r.get("sample_weight", 1.0)) for r in sl], dtype=np.float32)
        chroms = np.asarray([str(r["chrom"]) for r in sl])
        locus_ids = np.asarray([int(r.get("locus_id", i)) for i, r in enumerate(sl)], dtype=np.int32)
        has_dn = any("depth_norm_feats" in r and r["depth_norm_feats"] is not None for r in sl)

        spath = out_dir / f"scorer_{split}_{si:03d}.npz"
        save_kwargs: Dict[str, Any] = dict(
            tokens=tokens,
            token_mask=mask,
            exon_coords=exon_coords,
            global_feats=global_feats,
            locus_bg_ratio=bg_ratio,
            labels=labels,
            sample_weights=sample_weights,
            chroms=chroms,
            locus_ids=locus_ids,
        )
        if has_dn:
            save_kwargs["depth_norm_feats"] = np.stack(
                [
                    np.asarray(r["depth_norm_feats"], dtype=np.float32)
                    if ("depth_norm_feats" in r and r["depth_norm_feats"] is not None)
                    else np.zeros(PATH_DEPTH_NORM_DIM, dtype=np.float32)
                    for r in sl
                ],
                axis=0,
            ).astype(np.float32)
        np.savez_compressed(spath, **save_kwargs)
        metas.append(
            {
                "task": "scorer",
                "split": split,
                "path": spath.name,
                "bytes": spath.stat().st_size,
                "sha256": _sha256_file(spath),
                "num_samples": n,
                "num_loci": int(len(set(locus_ids.tolist()))),
                "max_exons": max_k,
                "global_dim": max_gdim,
                "chroms": sorted({str(r["chrom"]) for r in sl}),
            }
        )
    return metas


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Prepare <=2GB train/val shards locally with strict anti-leakage."
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Output shard directory")
    parser.add_argument("--manifest", type=Path, help="Real BAM/BigWig+GTF cohort manifest JSON")
    parser.add_argument("--truth-gtf", type=Path, help="Direct CLI truth GTF (without manifest JSON)")
    parser.add_argument("--candidates-gtf", type=Path, help="Direct CLI confluence --write-candidates GTF (asserts zero test chroms)")
    parser.add_argument("--fasta", type=Path, help="Optional reference FASTA (with .fai)")
    parser.add_argument("--rna-bams", type=Path, nargs="*", default=None, help="RNA BAM paths (direct CLI mode)")
    parser.add_argument("--nascent-bams", type=Path, nargs="*", default=None, help="PRO-seq/GRO-seq BAM paths (direct CLI mode)")
    parser.add_argument("--procap-bed", type=Path, help="Optional PRO-cap/CAGE BED summits")
    parser.add_argument("--polyasite-bed", type=Path, help="Optional PolyASite 2.0 BED sites")
    parser.add_argument("--cell-line", type=str, default=None, help="Cell line name for anti-leakage check")
    parser.add_argument("--rust-calib-json", type=Path, default=None, help="Optional confluence --dump-calib JSON")
    parser.add_argument("--pacbio-gtfs", type=Path, nargs="*", default=None, help="Optional PacBio Iso-Seq GTF(s) for negative masking")
    parser.add_argument("--max-real-loci", type=int, default=None, help="Optional cap on real boundary loci per cohort")
    parser.add_argument("--max-real-candidates", type=int, default=None, help="Optional cap on real scorer candidates per cohort")
    parser.add_argument("--no-calibration", action="store_true", help="Skip auto Pass-1 BAM calibration")
    parser.add_argument("--no-hard-neg-aug", action="store_true", help="Disable structured hard-negative augmentation on real candidates")
    parser.add_argument(
        "--downsample-fracs",
        type=str,
        default=None,
        help="Optional comma-separated read-downsampling augmentation fractions in (0,1), e.g. '0.01,0.02,0.05,0.10,0.25' (strictly TRAIN_CHROMS/VAL_CHROMS)",
    )
    parser.add_argument(
        "--downsample-seed",
        type=int,
        default=DEFAULT_DOWNSAMPLE_SEED,
        help="Deterministic QNAME-hash seed for paired-end-safe nested read downsampling (default: 42)",
    )
    parser.add_argument(
        "--downsample-cache-dir",
        type=Path,
        default=None,
        help="Optional cache directory for materialized TRAIN/VAL-only downsampled BAMs & candidate GTFs",
    )
    parser.add_argument(
        "--confluence-bin",
        type=Path,
        default=None,
        help="Optional confluence release binary used with --downsample-cache-dir to emit downsampled --write-candidates GTFs & --dump-calib JSONs",
    )
    parser.add_argument("--threads", type=int, default=4, help="Worker threads for on-demand confluence candidate generation")
    parser.add_argument("--sim-dir", type=Path, help="Optional sim/ directory for synthetic cohort augmentation")
    parser.add_argument("--synthetic-loci", type=int, default=0, help="Number of built-in synthetic loci to generate (train+val)")
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--max-bytes", type=int, default=MAX_TOTAL_SHARD_BYTES)
    args = parser.parse_args(argv)

    rng = np.random.default_rng(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    coarse_by_split: Dict[str, List[Dict[str, np.ndarray]]] = {"train": [], "val": []}
    fine_by_split: Dict[str, List[Dict[str, np.ndarray]]] = {"train": [], "val": []}
    scorer_by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": []}

    cohorts: List[Dict[str, Any]] = []
    if args.manifest is not None:
        cfg = json.loads(args.manifest.read_text(encoding="utf-8"))
        cohorts.extend(cfg.get("cohorts", [cfg]) if isinstance(cfg, dict) else cfg)

    if args.truth_gtf is not None:
        cohorts.append(
            {
                "cell_line": args.cell_line,
                "truth_gtf": str(args.truth_gtf),
                "candidates_gtf": str(args.candidates_gtf) if args.candidates_gtf else None,
                "fasta": str(args.fasta) if args.fasta else None,
                "rna_bams": [str(p) for p in (args.rna_bams or [])],
                "nascent_bams": [str(p) for p in (args.nascent_bams or [])],
                "procap_bed": str(args.procap_bed) if args.procap_bed else None,
                "polyasite_bed": str(args.polyasite_bed) if args.polyasite_bed else None,
                "rust_calib_json": str(args.rust_calib_json) if args.rust_calib_json else None,
                "pacbio_gtfs": [str(p) for p in (args.pacbio_gtfs or [])],
            }
        )

    next_locus_offset = 0
    ds_fracs = parse_downsample_fracs(args.downsample_fracs)
    if cohorts:
        rc, rf, rs = process_real_cohorts(
            cohorts,
            rng,
            auto_calibrate=not args.no_calibration,
            max_loci=args.max_real_loci,
            max_candidates=args.max_real_candidates,
            augment_hard_negatives=not args.no_hard_neg_aug,
            downsample_fracs=ds_fracs,
            downsample_seed=args.downsample_seed,
            downsample_cache_dir=args.downsample_cache_dir,
            confluence_bin=args.confluence_bin,
            threads=args.threads,
        )
        for sp in ("train", "val"):
            base_c = len(coarse_by_split[sp])
            coarse_by_split[sp].extend(rc[sp])
            for f_rec in rf[sp]:
                pidx = int(f_rec.get("parent_coarse_idx", -1))
                if pidx >= 0:
                    f_rec["parent_coarse_idx"] = np.int32(pidx + base_c)
            fine_by_split[sp].extend(rf[sp])
            for rec in rs[sp]:
                lid = int(rec.get("locus_id", 0))
                if lid >= next_locus_offset:
                    next_locus_offset = lid + 1
            scorer_by_split[sp].extend(rs[sp])

    if args.sim_dir is not None:
        sc_c, sc_f, sc_s = ingest_sim_directory(args.sim_dir, rng)
        sim_c_remap: Dict[int, Tuple[str, int]] = {}
        for old_idx, item in enumerate(sc_c):
            sp = classify_chrom_split(str(item["chrom"]))
            if sp in ("train", "val"):
                new_idx = len(coarse_by_split[sp])
                coarse_by_split[sp].append(item)
                sim_c_remap[old_idx] = (sp, new_idx)
        for item in sc_f:
            sp = classify_chrom_split(str(item["chrom"]))
            if sp in ("train", "val"):
                old_pidx = int(item.get("parent_coarse_idx", -1))
                mapped = sim_c_remap.get(old_pidx)
                if mapped is not None and mapped[0] == sp:
                    item["parent_coarse_idx"] = np.int32(mapped[1])
                else:
                    item["parent_coarse_idx"] = np.int32(-1)
                fine_by_split[sp].append(item)
        sim_off = next_locus_offset
        for item in sc_s:
            sp = classify_chrom_split(str(item["chrom"]))
            if sp in ("train", "val"):
                lid = int(item.get("locus_id", 0)) + sim_off
                item["locus_id"] = lid
                if lid >= next_locus_offset:
                    next_locus_offset = lid + 1
                scorer_by_split[sp].append(item)

    if args.synthetic_loci > 0:
        train_chroms = sorted(TRAIN_CHROMS)
        val_chroms = sorted(VAL_CHROMS)
        n_val = max(2, args.synthetic_loci // 6)
        n_train = max(2, args.synthetic_loci - n_val)
        for i in range(n_train):
            ch = train_chroms[i % len(train_chroms)]
            cs = int(rng.choice(COHORT_SIZES))
            reg = sample_modality_regime(rng, allow_nascent_only=True)
            c, fl, sl = _simulate_locus_boundary_and_paths(rng, ch, "train", cs, reg)
            p_idx = len(coarse_by_split["train"])
            coarse_by_split["train"].append(c)
            for f_rec in fl:
                f_rec["parent_coarse_idx"] = np.int32(p_idx)
            fine_by_split["train"].extend(fl)
            base_off = next_locus_offset
            for rec in sl:
                lid = int(rec.get("locus_id", 0)) + base_off
                rec["locus_id"] = lid
                if lid >= next_locus_offset:
                    next_locus_offset = lid + 1
            scorer_by_split["train"].extend(sl)
        for i in range(n_val):
            ch = val_chroms[i % len(val_chroms)]
            cs = int(rng.choice(COHORT_SIZES))
            reg = sample_modality_regime(rng, allow_nascent_only=True)
            c, fl, sl = _simulate_locus_boundary_and_paths(rng, ch, "val", cs, reg)
            p_idx = len(coarse_by_split["val"])
            coarse_by_split["val"].append(c)
            for f_rec in fl:
                f_rec["parent_coarse_idx"] = np.int32(p_idx)
            fine_by_split["val"].extend(fl)
            base_off = next_locus_offset
            for rec in sl:
                lid = int(rec.get("locus_id", 0)) + base_off
                rec["locus_id"] = lid
                if lid >= next_locus_offset:
                    next_locus_offset = lid + 1
            scorer_by_split["val"].extend(sl)

    shard_metas: List[Dict[str, Any]] = []
    for sp in ("train", "val"):
        shard_metas.extend(write_boundary_shards(args.out_dir, sp, coarse_by_split[sp], fine_by_split[sp]))
        shard_metas.extend(write_scorer_shards(args.out_dir, sp, scorer_by_split[sp]))

    total_bytes = sum(int(m["bytes"]) for m in shard_metas)
    if total_bytes > args.max_bytes:
        raise RuntimeError(f"Total shard size {total_bytes} bytes exceeds limit {args.max_bytes} bytes")

    scorer_gdims = [int(m["global_dim"]) for m in shard_metas if m.get("task") == "scorer" and "global_dim" in m]
    manifest = {
        "anti_leakage": {
            "train_chroms": sorted(TRAIN_CHROMS),
            "val_chroms": sorted(VAL_CHROMS),
            "test_chroms_excluded": ["chr1", "chr10", "chrX"],
            "excluded_cell_lines": sorted(EXCLUDED_CELL_LINES),
        },
        "global_dim": max(scorer_gdims) if scorer_gdims else PATH_GLOBAL_DIM,
        "depth_norm_dim": PATH_DEPTH_NORM_DIM,
        "downsample_fracs": ds_fracs,
        "downsample_seed": int(args.downsample_seed),
        "total_bytes": total_bytes,
        "max_bytes": args.max_bytes,
        "shards": shard_metas,
    }
    manifest_out = args.out_dir / "manifest.json"
    manifest_out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"Prepared {len(shard_metas)} shards ({total_bytes / (1024 * 1024):.2f} MiB) -> {manifest_out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
