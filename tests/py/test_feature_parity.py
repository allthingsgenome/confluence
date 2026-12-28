#!/usr/bin/env python3
"""Feature-extraction parity tests between training/features.py and Rust
src/boundary/features.rs + src/score/features.rs (< 1e-4 max abs diff).

Run `python3 tests/py/test_feature_parity.py --write` to regenerate
tests/fixtures/feature_parity_golden.txt, or run via `pytest tests/py`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "training"))

from features import (  # noqa: E402
    COARSE_BIN_SIZE,
    FINE_HALF_WINDOW,
    FINE_WINDOW_LEN,
    PATH_GLOBAL_DIM,
    TOP_POLYA_VARIANTS,
    compute_locus_pair_relations,
    compute_se_host_intron_readthrough_frac,
    compute_se_specificity_features,
    extract_boundary_coarse_features,
    extract_boundary_fine_features,
    extract_path_scorer_features,
    fasta_pas_vs_atract_contrast,
    populate_locus_relative_features,
)


def build_synthetic_fasta_seq() -> str:
    # 12,000 bp genome on chr1
    seq = ["C"] * 12_000
    # Plus-strand multi-exon gene: exons (1000, 1300), (2000, 2300), (3500, 4000)
    # Intron 1 [1300, 2000): GT-AG
    seq[1300:1302] = list("GT")
    seq[1998:2000] = list("AG")
    # Intron 2 [2300, 3500): GC-AG
    seq[2300:2302] = list("GC")
    seq[3498:3500] = list("AG")
    # Plus-strand polyA AATAAA in [-40, -10] before 4000 => [3960, 3990)
    seq[3970:3976] = list("AATAAA")
    # Downstream A-tract [4000, 4025) (must be ignored because polyA exists)
    seq[4002:4010] = list("AAAAAAAA")

    # Minus-strand multi-exon gene: exons (5000, 5300), (6000, 6300), (7500, 8000)
    # Intron 1 [5300, 6000): minus GT-AG => forward CT-AC
    seq[5300:5302] = list("CT")
    seq[5998:6000] = list("AC")
    # Intron 2 [6300, 7500): minus AT-AC => forward GT-AT
    seq[6300:6302] = list("GT")
    seq[7498:7500] = list("AT")
    # Minus-strand polyA ATTAAA in revcomp([5010, 5040)) => forward TTTAAT at 5020..5026
    seq[5020:5026] = list("TTTAAT")

    # Minus-strand single-exon gene [9000, 9500) with NO polyA and downstream A-tract on minus
    # Minus downstream [8975, 9000): revcomp has >=6 A in 8bp => forward TTTTTTTT at 8985..8993
    seq[8985:8993] = list("TTTTTTTT")
    return "".join(seq)


def make_seq_provider(seq_map: Dict[str, str]):
    def get_seq(chrom: str, start: int, end: int) -> str:
        s = seq_map.get(chrom)
        if s is None or start >= end or start >= len(s):
            return ""
        return s[max(0, start) : min(len(s), end)]

    return get_seq


def build_boundary_arrays():
    """Construct identical 1-bp base arrays on [0, 12000) for N=2 RNA and M=2 Nascent."""
    L = 12_000
    # RNA: [N=2, L]
    rna_plus_cov = np.zeros((2, L), dtype=np.float64)
    rna_minus_cov = np.zeros((2, L), dtype=np.float64)
    rna_plus_5p = np.zeros((2, L), dtype=np.float64)
    rna_plus_3p = np.zeros((2, L), dtype=np.float64)
    rna_minus_5p = np.zeros((2, L), dtype=np.float64)
    rna_minus_3p = np.zeros((2, L), dtype=np.float64)
    rna_plus_don = np.zeros((2, L), dtype=np.float64)
    rna_plus_acc = np.zeros((2, L), dtype=np.float64)
    rna_minus_don = np.zeros((2, L), dtype=np.float64)
    rna_minus_acc = np.zeros((2, L), dtype=np.float64)

    # Sample 0 (Rf, norm=10.0, mu_bg=0.2)
    # Plus coverage intervals: [4800, 5187) depth 12.0, [5203, 5500) depth 20.0
    rna_plus_cov[0, 4800:5187] += 12.0
    rna_plus_cov[0, 5203:5500] += 20.0
    rna_plus_5p[0, 4800] += 6.0
    rna_plus_5p[0, 5203] += 4.0
    rna_plus_3p[0, 5186] += 5.0
    rna_plus_3p[0, 5499] += 8.0
    rna_plus_don[0, 5187] += 9.0
    rna_plus_acc[0, 5203] += 9.0

    # Minus coverage intervals: [4900, 5350) depth 8.0
    rna_minus_cov[0, 4900:5350] += 8.0
    rna_minus_5p[0, 5349] += 7.0
    rna_minus_3p[0, 4900] += 3.0
    rna_minus_don[0, 5150] += 4.0
    rna_minus_acc[0, 5050] += 4.0

    # Sample 1 (Fr, norm=20.0, mu_bg=0.5)
    rna_plus_cov[1, 4950:5420] += 30.0
    rna_plus_5p[1, 4950] += 10.0
    rna_plus_3p[1, 5419] += 11.0
    rna_plus_don[1, 5187] += 14.0
    rna_plus_acc[1, 5203] += 14.0

    rna_minus_cov[1, 5000:5600] += 25.0
    rna_minus_5p[1, 5599] += 6.0
    rna_minus_3p[1, 5000] += 5.0
    rna_minus_don[1, 5150] += 12.0
    rna_minus_acc[1, 5050] += 12.0

    # Nascent: [M=2, L]
    # m=0: PairedTrack, SingleNt3Prime, norm=4.0
    # m=1: Sense, FragmentBody, norm=2.0
    nasc_plus_1bp = np.zeros((2, L), dtype=np.float64)
    nasc_minus_1bp = np.zeros((2, L), dtype=np.float64)
    nasc_plus_10bp = np.zeros((2, L // 10), dtype=np.float64)
    nasc_minus_10bp = np.zeros((2, L // 10), dtype=np.float64)

    # m=0 single-nt 3' points -> 10-bp bin mean is sum/10
    p0_pts = [(3500, 8.0), (4805, 16.0), (5200, 12.0), (5203, 6.0), (6200, 4.0)]
    for pos, val in p0_pts:
        nasc_plus_1bp[0, pos] += val
        nasc_plus_10bp[0, pos // 10] += val / 10.0
    m0_pts = [(3600, 4.0), (5345, 10.0), (5348, 5.0), (5055, 7.0), (7500, 3.0)]
    for pos, val in m0_pts:
        nasc_minus_1bp[0, pos] += val
        nasc_minus_10bp[0, pos // 10] += val / 10.0

    # m=1 FragmentBody intervals [3200, 3400)=2.0, [4800, 5600)=3.5, [6000, 6800)=1.5 on plus
    for s, e, v in [(3200, 3400, 2.0), (4800, 5600, 3.5), (6000, 6800, 1.5)]:
        nasc_plus_1bp[1, s:e] += v
        for b in range(s // 10, (e - 1) // 10 + 1):
            ov = min(e, (b + 1) * 10) - max(s, b * 10)
            nasc_plus_10bp[1, b] += (ov * v) / 10.0
    # Minus body intervals [3000, 3300)=1.0, [4700, 5400)=2.5, [6500, 7200)=1.2
    for s, e, v in [(3000, 3300, 1.0), (4700, 5400, 2.5), (6500, 7200, 1.2)]:
        nasc_minus_1bp[1, s:e] += v
        for b in range(s // 10, (e - 1) // 10 + 1):
            ov = min(e, (b + 1) * 10) - max(s, b * 10)
            nasc_minus_10bp[1, b] += (ov * v) / 10.0

    return {
        "rna_plus_cov": rna_plus_cov,
        "rna_minus_cov": rna_minus_cov,
        "rna_plus_5p": rna_plus_5p,
        "rna_plus_3p": rna_plus_3p,
        "rna_minus_5p": rna_minus_5p,
        "rna_minus_3p": rna_minus_3p,
        "rna_plus_don": rna_plus_don,
        "rna_plus_acc": rna_plus_acc,
        "rna_minus_don": rna_minus_don,
        "rna_minus_acc": rna_minus_acc,
        "nasc_plus_1bp": nasc_plus_1bp,
        "nasc_minus_1bp": nasc_minus_1bp,
        "nasc_plus_10bp": nasc_plus_10bp,
        "nasc_minus_10bp": nasc_minus_10bp,
    }


def bin10_mean(arr: np.ndarray, start_bp: int, end_bp: int) -> np.ndarray:
    n_bins = (end_bp - start_bp) // 10
    return arr[:, start_bp:end_bp].reshape(arr.shape[0], n_bins, 10).mean(axis=2)


def bin10_sum(arr: np.ndarray, start_bp: int, end_bp: int) -> np.ndarray:
    n_bins = (end_bp - start_bp) // 10
    return arr[:, start_bp:end_bp].reshape(arr.shape[0], n_bins, 10).sum(axis=2)


def generate_golden_lines() -> List[str]:
    arrays = build_boundary_arrays()
    seq_str = build_synthetic_fasta_seq()
    seq_prov = make_seq_provider({"chr1": seq_str})

    rna_norms = [10.0, 20.0]
    rna_mu_bgs = [0.2, 0.5]
    nasc_norms = [4.0, 2.0]

    lines: List[str] = ["# confluence feature parity golden fixture (Python training/features.py)"]

    # Coarse: reg_start = 4000, reg_end = 7000 (300 bins); ext = [2000, 9000) (700 bins, offset=200)
    rs, re_ = 4000, 7000
    n_bins = (re_ - rs) // COARSE_BIN_SIZE
    ext_s, ext_e = 2000, 9000
    ext_off_bins = (rs - ext_s) // COARSE_BIN_SIZE

    coarse_cases = [
        ("coarse_plus_joint", "+", True, True),
        ("coarse_minus_joint", "-", True, True),
        ("coarse_plus_no_nascent", "+", False, True),
        ("coarse_plus_nascent_only", "+", True, False),
    ]
    for name, strand, has_nasc, has_rna in coarse_cases:
        is_plus = strand == "+"
        sense_cov = arrays["rna_plus_cov"] if is_plus else arrays["rna_minus_cov"]
        anti_cov = arrays["rna_minus_cov"] if is_plus else arrays["rna_plus_cov"]
        s5p = arrays["rna_plus_5p"] if is_plus else arrays["rna_minus_5p"]
        e3p = arrays["rna_plus_3p"] if is_plus else arrays["rna_minus_3p"]
        don = arrays["rna_plus_don"] if is_plus else arrays["rna_minus_don"]
        acc = arrays["rna_plus_acc"] if is_plus else arrays["rna_minus_acc"]
        ns_10 = arrays["nasc_plus_10bp"] if is_plus else arrays["nasc_minus_10bp"]
        na_10 = arrays["nasc_minus_10bp"] if is_plus else arrays["nasc_plus_10bp"]

        feats = extract_boundary_coarse_features(
            n_bins=n_bins,
            strand=strand,
            rna_sense_cov_bins=bin10_mean(sense_cov, rs, re_) if has_rna else None,
            rna_anti_cov_bins=bin10_mean(anti_cov, rs, re_) if has_rna else None,
            rna_starts_5p_bins=bin10_sum(s5p, rs, re_) if has_rna else None,
            rna_ends_3p_bins=bin10_sum(e3p, rs, re_) if has_rna else None,
            rna_donors_bins=bin10_sum(don, rs, re_) if has_rna else None,
            rna_acceptors_bins=bin10_sum(acc, rs, re_) if has_rna else None,
            rna_norms=rna_norms if has_rna else None,
            rna_mu_bgs=rna_mu_bgs if has_rna else None,
            nasc_sense_ext_bins=ns_10[:, ext_s // 10 : ext_e // 10] if has_nasc else None,
            nasc_anti_bins=na_10[:, rs // 10 : re_ // 10] if has_nasc else None,
            nasc_ext_offset=ext_off_bins,
            nasc_norms=nasc_norms if has_nasc else None,
            has_nascent=has_nasc,
            is_single_nt_proseq=has_nasc,
            canonical_5p_to_3p=(not is_plus),
        )
        lines.append(f"COARSE {name} {n_bins}")
        lines.append("FEATS " + " ".join(f"{float(v):.9g}" for v in feats.reshape(-1)))

    # Fine: center_pos = 5200 -> [4944, 5457) (513 bp); ext = [2944, 7457) (4513 bp, offset=2000)
    center = 5200
    ws = center - FINE_HALF_WINDOW
    we = ws + FINE_WINDOW_LEN
    f_ext_s = ws - 2000
    f_ext_e = we + 2000
    f_ext_off = 2000

    fine_cases = [
        ("fine_plus_joint", "+", True),
        ("fine_minus_joint", "-", True),
        ("fine_plus_no_nascent", "+", False),
    ]
    for name, strand, has_nasc in fine_cases:
        is_plus = strand == "+"
        sense_cov = arrays["rna_plus_cov"] if is_plus else arrays["rna_minus_cov"]
        anti_cov = arrays["rna_minus_cov"] if is_plus else arrays["rna_plus_cov"]
        s5p = arrays["rna_plus_5p"] if is_plus else arrays["rna_minus_5p"]
        e3p = arrays["rna_plus_3p"] if is_plus else arrays["rna_minus_3p"]
        don = arrays["rna_plus_don"] if is_plus else arrays["rna_minus_don"]
        acc = arrays["rna_plus_acc"] if is_plus else arrays["rna_minus_acc"]
        ns_1 = arrays["nasc_plus_1bp"] if is_plus else arrays["nasc_minus_1bp"]
        na_1 = arrays["nasc_minus_1bp"] if is_plus else arrays["nasc_plus_1bp"]

        feats = extract_boundary_fine_features(
            win_len=FINE_WINDOW_LEN,
            strand=strand,
            rna_sense_cov_1bp=sense_cov[:, ws:we],
            rna_anti_cov_1bp=anti_cov[:, ws:we],
            rna_starts_5p_1bp=s5p[:, ws:we],
            rna_ends_3p_1bp=e3p[:, ws:we],
            rna_donors_1bp=don[:, ws:we],
            rna_acceptors_1bp=acc[:, ws:we],
            rna_norms=rna_norms,
            rna_mu_bgs=rna_mu_bgs,
            nasc_sense_ext_1bp=ns_1[:, f_ext_s:f_ext_e] if has_nasc else None,
            nasc_anti_1bp=na_1[:, ws:we] if has_nasc else None,
            nasc_ext_offset=f_ext_off,
            nasc_norms=nasc_norms if has_nasc else None,
            has_nascent=has_nasc,
            is_single_nt_proseq=has_nasc,
            canonical_5p_to_3p=(not is_plus),
        )
        lines.append(f"FINE {name} {FINE_WINDOW_LEN}")
        lines.append("FEATS " + " ".join(f"{float(v):.9g}" for v in feats.reshape(-1)))

    # PathScorerNet feature cases
    path_cases = [
        (
            "path_plus_multi_fasta_nascent",
            "+",
            [(1000, 1300), (2000, 2300), (3500, 4000)],
            np.array([[45.0, 90.0], [60.0, 110.0], [50.0, 100.0]], dtype=np.float32),
            np.array([[0.25, 0.15], [0.20, 0.10], [0.30, 0.20]], dtype=np.float32),
            np.array([[2.0, 4.0], [1.5, 3.0], [2.5, 5.0]], dtype=np.float32),
            [32.0, 28.0],
            [0.77, 0.67],
            [0.75, 0.0],
            [1.0, 0.5],
            [40.0, 80.0],
            [0.95, 0.90],
            [350000.0, 420000.0],
            [10.0, 20.0],
            [0.3, 0.8],
            -18.0,
            0.88,
            0.81,
            True,
            3.2,
            6.4,
            4500,
            1000,
            4000,
            45.0,
            True,
            True,
            [0.02, 0.02],
        ),
        (
            "path_minus_multi_fasta_nascent",
            "-",
            [(5000, 5300), (6000, 6300), (7500, 8000)],
            np.array([[30.0, 15.0], [55.0, 20.0], [70.0, 35.0]], dtype=np.float32),
            np.array([[0.3, 0.4], [0.1, 0.2], [0.15, 0.25]], dtype=np.float32),
            np.array([[1.0, 0.5], [2.0, 1.0], [1.5, 1.0]], dtype=np.float32),
            [22.0, 19.0],
            [0.58, 0.86],
            [0.5, 0.8],
            [1.0, 1.0],
            [35.0, 10.0],
            [0.92, 0.40],
            [500000.0, 120000.0],
            [10.0, 20.0],
            [0.3, 0.8],
            -12.6,
            0.91,
            0.74,
            True,
            2.1,
            4.5,
            4600,
            5000,
            8000,
            60.0,
            False,
            True,
            [0.02, 0.02],
        ),
        (
            "path_plus_multi_nofasta_nonascent",
            "+",
            [(1000, 1300), (2000, 2300), (3500, 4000)],
            np.array([[45.0, 90.0], [60.0, 110.0], [50.0, 100.0]], dtype=np.float32),
            np.array([[0.25, 0.15], [0.20, 0.10], [0.30, 0.20]], dtype=np.float32),
            np.array([[2.0, 4.0], [1.5, 3.0], [2.5, 5.0]], dtype=np.float32),
            [32.0, 28.0],
            [0.77, 0.67],
            [0.75, 0.0],
            [1.0, 0.5],
            [40.0, 80.0],
            [0.95, 0.90],
            [350000.0, 420000.0],
            [10.0, 20.0],
            [0.3, 0.8],
            -18.0,
            0.88,
            0.81,
            False,
            0.0,
            0.0,
            None,
            1000,
            4000,
            None,
            False,
            False,
            [0.02, 0.02],
        ),
        (
            "path_minus_single_exon_atract",
            "-",
            [(9000, 9500)],
            np.array([[25.0]], dtype=np.float32),
            np.array([[0.22]], dtype=np.float32),
            np.array([[0.5]], dtype=np.float32),
            [],
            [],
            [],
            [],
            [25.0],
            [0.85],
            [1000000.0],
            [10.0],
            [0.4],
            -6.5,
            0.70,
            0.65,
            True,
            1.8,
            3.0,
            None,
            9000,
            9500,
            30.0,
            True,
            True,
            [0.02],
        ),
        (
            "path_minus_single_exon_atract_ttz",
            "-",
            [(9000, 9500)],
            np.array([[25.0]], dtype=np.float32),
            np.array([[0.22]], dtype=np.float32),
            np.array([[0.5]], dtype=np.float32),
            [],
            [],
            [],
            [],
            [25.0],
            [0.85],
            [1000000.0],
            [10.0],
            [0.4],
            -6.5,
            0.70,
            0.65,
            True,
            1.8,
            3.0,
            8700,
            9000,
            9500,
            30.0,
            True,
            True,
            [0.02],
        ),
        (
            "path_minus_single_exon_atract_total_rna",
            "-",
            [(9000, 9500)],
            np.array([[25.0]], dtype=np.float32),
            np.array([[0.22]], dtype=np.float32),
            np.array([[0.5]], dtype=np.float32),
            [],
            [],
            [],
            [],
            [25.0],
            [0.85],
            [1000000.0],
            [10.0],
            [0.4],
            -6.5,
            0.70,
            0.65,
            True,
            1.8,
            3.0,
            None,
            9000,
            9500,
            30.0,
            True,
            True,
            [0.25],
        ),
        (
            "path_plus_low_bg_decoupled_eps",
            "+",
            [(1000, 1300)],
            np.array([[10.0]], dtype=np.float32),
            np.array([[0.15]], dtype=np.float32),
            np.array([[0.0]], dtype=np.float32),
            [],
            [],
            [],
            [],
            [10.0],
            [0.9],
            [100000.0],
            [100.0],
            [0.05],
            -5.0,
            0.80,
            0.75,
            False,
            0.0,
            0.0,
            None,
            1000,
            1300,
            None,
            False,
            False,
            [0.02],
        ),
    ]

    for (
        name,
        strand,
        exons,
        ex_cov,
        ex_cv,
        ex_adj,
        j_sup,
        j_ent,
        j_ph,
        j_act,
        w_s,
        p_s,
        tpm_s,
        norms,
        loc_bg,
        dmdl,
        ptss,
        ptes,
        has_nasc,
        n_rate,
        p_idx,
        ttz,
        ls,
        le,
        pause_d,
        guided,
        use_fasta,
        pre_mrna_ratios,
    ) in path_cases:
        toks, glob = extract_path_scorer_features(
            chrom="chr1",
            strand=strand,
            exons=exons,
            exon_cov=ex_cov,
            exon_cov_cv=ex_cv,
            exon_adj_intron_cov=ex_adj,
            junc_supports=j_sup,
            junc_overhang_entropies=j_ent,
            junc_phasing_ratios=j_ph,
            junc_active_sample_fracs=j_act,
            weights_per_sample=w_s,
            present_prob_per_sample=p_s,
            tpm_per_sample=tpm_s,
            rna_norms=norms,
            locus_bg_per_sample=loc_bg,
            delta_mdl_on_removal=dmdl,
            p_tss=ptss,
            p_tes=ptes,
            has_nascent_locus=has_nasc,
            nascent_rate=n_rate,
            pause_index=p_idx,
            ttz_end=ttz,
            locus_start=ls,
            locus_end=le,
            tss_pause_dist=pause_d,
            is_guide_seeded=guided,
            seq_provider=seq_prov if use_fasta else None,
            rna_pre_mrna_ratios=pre_mrna_ratios,
            rna_mu_bgs=loc_bg,
        )
        lines.append(f"PATH {name} {len(exons)}")
        lines.append("TOKENS " + " ".join(f"{float(v):.9g}" for v in toks.reshape(-1)))
        lines.append("GLOBAL " + " ".join(f"{float(v):.9g}" for v in glob.reshape(-1)))

    # Track C & signed positive delta_mdl parity case (g[6] < 0, g[29..36] populated)
    toks_tc, glob_tc = extract_path_scorer_features(
        chrom="chr1",
        strand="+",
        exons=[(1000, 1300), (2000, 2300)],
        exon_cov=np.array([[45.0, 90.0], [60.0, 110.0]], dtype=np.float32),
        exon_cov_cv=np.array([[0.25, 0.15], [0.20, 0.10]], dtype=np.float32),
        exon_adj_intron_cov=np.array([[2.0, 4.0], [1.5, 3.0]], dtype=np.float32),
        junc_supports=[32.0],
        junc_overhang_entropies=[0.82],
        junc_phasing_ratios=[0.75],
        junc_active_sample_fracs=[1.0],
        weights_per_sample=[40.0, 80.0],
        present_prob_per_sample=[0.95, 0.90],
        tpm_per_sample=[350000.0, 420000.0],
        rna_norms=[10.0, 20.0],
        locus_bg_per_sample=[0.3, 0.8],
        delta_mdl_on_removal=14.0,  # positive delta_mdl -> negative signed asinh g[6]
        p_tss=0.88,
        p_tes=0.81,
        has_nascent_locus=True,
        nascent_rate=3.2,
        pause_index=6.4,
        ttz_end=2600,
        locus_start=1000,
        locus_end=2300,
        tss_pause_dist=45.0,
        is_guide_seeded=False,
        seq_provider=seq_prov,
        rna_pre_mrna_ratios=[0.02, 0.02],
        rna_mu_bgs=[0.3, 0.8],
        identifiability_score=0.73,
        safe_core_frac=0.84,
        phased_bubbles=2,
        total_bubbles=3,
        long_read_support=19.5,
        has_long_read_cohort=True,
        cotx_splicing_eff=0.78,
        relative_half_life=5.2,
    )
    lines.append("PATH path_track_c_signed_mdl 2")
    lines.append("TOKENS " + " ".join(f"{float(v):.9g}" for v in toks_tc.reshape(-1)))
    lines.append("GLOBAL " + " ".join(f"{float(v):.9g}" for v in glob_tc.reshape(-1)))

    # Multi-candidate M=3 locus-relative parity case (g[22..29])
    shared_exons = [(500, 800), (1000, 1300), (2000, 2300), (3500, 4000)]
    shared_ex_cov = np.array(
        [[20.0, 40.0], [90.0, 180.0], [120.0, 220.0], [100.0, 200.0]],
        dtype=np.float32,
    )
    shared_ex_cv = np.array(
        [[0.18, 0.22], [0.25, 0.15], [0.20, 0.10], [0.30, 0.20]],
        dtype=np.float32,
    )
    shared_ex_adj = np.array(
        [[1.0, 2.0], [2.0, 4.0], [1.5, 3.0], [2.5, 5.0]],
        dtype=np.float32,
    )
    shared_j_sup = [12.0, 32.0, 28.0]
    shared_j_ent = [0.53, 0.77, 0.67]
    shared_j_ph = [0.25, 0.75, 0.0]
    shared_j_act = [0.5, 1.0, 0.5]
    locus_specs = [
        ("c0_main_3ex", 1, [120.0, 240.0], [0.95, 0.90], [600000.0, 720000.0], -24.0, 0.88, 0.81, True),
        ("c1_sub_2ex", 2, [30.0, 60.0], [0.80, 0.75], [150000.0, 180000.0], -8.0, 0.62, 0.78, False),
        ("c2_sup_4ex", 0, [20.0, 40.0], [0.70, 0.60], [100000.0, 120000.0], -4.0, 0.55, 0.75, False),
    ]
    locus_items = []
    locus_toks = []
    for cname, s_idx, w_s, p_s, tpm_s, dmdl, ptss, ptes, guided in locus_specs:
        exs = shared_exons[s_idx:]
        toks, glob = extract_path_scorer_features(
            chrom="chr1",
            strand="+",
            exons=exs,
            exon_cov=shared_ex_cov[s_idx:],
            exon_cov_cv=shared_ex_cv[s_idx:],
            exon_adj_intron_cov=shared_ex_adj[s_idx:],
            junc_supports=shared_j_sup[s_idx:],
            junc_overhang_entropies=shared_j_ent[s_idx:],
            junc_phasing_ratios=shared_j_ph[s_idx:],
            junc_active_sample_fracs=shared_j_act[s_idx:],
            weights_per_sample=w_s,
            present_prob_per_sample=p_s,
            tpm_per_sample=tpm_s,
            rna_norms=[10.0, 20.0],
            locus_bg_per_sample=[0.3, 0.8],
            delta_mdl_on_removal=dmdl,
            p_tss=ptss,
            p_tes=ptes,
            has_nascent_locus=True,
            nascent_rate=3.2,
            pause_index=6.4,
            ttz_end=4500,
            locus_start=500,
            locus_end=4000,
            tss_pause_dist=45.0,
            is_guide_seeded=guided,
            seq_provider=seq_prov,
            rna_mu_bgs=[0.3, 0.8],
        )
        locus_toks.append((cname, exs, toks))
        locus_items.append({"global_feats": glob, "exons": exs})

    populate_locus_relative_features(locus_items)
    lines.append(f"LOCUS_PATH locus_m3_relative {len(locus_items)}")
    for (cname, exs, toks), item in zip(locus_toks, locus_items):
        lines.append(f"CAND {cname} {len(exs)}")
        lines.append("TOKENS " + " ".join(f"{float(v):.9g}" for v in toks.reshape(-1)))
        lines.append(
            "GLOBAL "
            + " ".join(f"{float(v):.9g}" for v in item["global_feats"].reshape(-1))
        )

    # Pairwise structural relation parity case (M=4 mixed ME+SE)
    pr_exons = [
        [(500, 800), (1000, 1300), (2000, 2300), (3500, 4000)],
        [(1000, 1300), (2000, 2300), (3500, 4000)],
        [(1050, 1280)],
        [(1150, 1450)],
    ]
    pr_g4 = [4.5, 2.2, 1.1, 0.4]
    pr_mat = compute_locus_pair_relations(pr_exons, pr_g4)
    lines.append(f"PAIR_REL pair_rel_m4_mixed {len(pr_exons)}")
    lines.append("REL " + " ".join(f"{float(v):.9g}" for v in pr_mat.reshape(-1)))

    return lines


def test_feature_parity_golden_matches_training_features():
    fixture_path = REPO_ROOT / "tests" / "fixtures" / "feature_parity_golden.txt"
    expected = "\n".join(generate_golden_lines()) + "\n"
    assert fixture_path.read_text() == expected


def test_polya_variant_11_hexamers_and_atract_gating():
    assert len(TOP_POLYA_VARIANTS) == 11
    assert "AATAGA" in TOP_POLYA_VARIANTS
    assert "TTTAAA" in TOP_POLYA_VARIANTS

    seq = ["C"] * 2000
    # Plus TES=1000 with AATAGA at [975, 981) and downstream A-tract at [1002, 1010)
    seq[975:981] = list("AATAGA")
    seq[1002:1010] = list("AAAAAAAA")
    # Minus TES=1500 with TTTAAA at [1520, 1526) and downstream T-tract at [1485, 1493)
    seq[1485:1493] = list("TTTTTTTT")
    seq[1520:1526] = list("TTTAAA")
    # Plus TES=1800 with downstream A-tract only (no hexamer)
    seq[1802:1810] = list("AAAAAAAA")
    prov = make_seq_provider({"chr1": "".join(seq)})

    for strand, exons in [("+", [(500, 1000)]), ("-", [(1500, 1800)])]:
        _, glob = extract_path_scorer_features(
            chrom="chr1",
            strand=strand,
            exons=exons,
            exon_cov=np.array([[20.0]], dtype=np.float32),
            exon_cov_cv=np.array([[0.1]], dtype=np.float32),
            exon_adj_intron_cov=np.array([[0.1]], dtype=np.float32),
            junc_supports=[],
            junc_overhang_entropies=[],
            junc_phasing_ratios=[],
            junc_active_sample_fracs=[],
            weights_per_sample=[20.0],
            present_prob_per_sample=[0.9],
            tpm_per_sample=[10.0],
            rna_norms=[10.0],
            locus_bg_per_sample=[0.1],
            delta_mdl_on_removal=-10.0,
            p_tss=0.8,
            p_tes=0.8,
            has_nascent_locus=False,
            seq_provider=prov,
            rna_pre_mrna_ratios=[0.02],
        )
        assert abs(float(glob[11]) - 0.8) < 1e-6
        assert float(glob[12]) == 0.0

    # A-tract with polyA vs total-RNA vs downstream TTZ
    base_kw = dict(
        chrom="chr1",
        strand="+",
        exons=[(1600, 1800)],
        exon_cov=np.array([[20.0]], dtype=np.float32),
        exon_cov_cv=np.array([[0.1]], dtype=np.float32),
        exon_adj_intron_cov=np.array([[0.1]], dtype=np.float32),
        junc_supports=[],
        junc_overhang_entropies=[],
        junc_phasing_ratios=[],
        junc_active_sample_fracs=[],
        weights_per_sample=[20.0],
        present_prob_per_sample=[0.9],
        tpm_per_sample=[10.0],
        rna_norms=[10.0],
        locus_bg_per_sample=[0.1],
        delta_mdl_on_removal=-10.0,
        p_tss=0.8,
        p_tes=0.8,
        seq_provider=prov,
    )
    _, g_pen = extract_path_scorer_features(has_nascent_locus=False, rna_pre_mrna_ratios=[0.02], **base_kw)
    _, g_tot = extract_path_scorer_features(has_nascent_locus=False, rna_pre_mrna_ratios=[0.08], **base_kw)
    _, g_ttz = extract_path_scorer_features(
        has_nascent_locus=False, nascent_matched=True, ttz_end=1950, rna_pre_mrna_ratios=[0.02], **base_kw
    )
    assert float(g_pen[12]) == -4.0
    assert float(g_tot[12]) == 0.0
    assert float(g_ttz[12]) == 0.0

    # Mixed cohort: polyA-dominated keeps -4.0, total-RNA-dominated suppresses to 0.0
    mixed_kw = dict(base_kw)
    mixed_kw["exon_cov"] = np.array([[20.0, 5.0]], dtype=np.float32)
    mixed_kw["exon_cov_cv"] = np.array([[0.1, 0.1]], dtype=np.float32)
    mixed_kw["exon_adj_intron_cov"] = np.array([[0.1, 0.1]], dtype=np.float32)
    mixed_kw["tpm_per_sample"] = [10.0, 10.0]
    mixed_kw["rna_norms"] = [10.0, 10.0]
    mixed_kw["locus_bg_per_sample"] = [0.1, 0.1]
    mixed_kw["present_prob_per_sample"] = [0.9, 0.9]
    mixed_kw["rna_pre_mrna_ratios"] = [0.02, 0.15]
    mixed_kw["weights_per_sample"] = [20.0, 5.0]
    _, g_mix_polya = extract_path_scorer_features(has_nascent_locus=False, **mixed_kw)
    mixed_kw["weights_per_sample"] = [5.0, 20.0]
    _, g_mix_total = extract_path_scorer_features(has_nascent_locus=False, **mixed_kw)
    assert float(g_mix_polya[12]) == -4.0
    assert float(g_mix_total[12]) == 0.0


def test_g25_distinct_endpoint_single_exon_not_marked_subchain():
    def mk_gf(cov: float, p_tss: float, p_tes: float) -> np.ndarray:
        gf = np.zeros((PATH_GLOBAL_DIM,), dtype=np.float32)
        gf[0] = np.log1p(cov)
        gf[4] = np.log1p(cov)
        gf[9] = p_tss
        gf[10] = p_tes
        return gf

    items = [
        {"exons": [(1000, 1200), (2000, 2300)], "global_feats": mk_gf(100.0, 0.9, 0.9)},
        {"exons": [(1400, 1800)], "global_feats": mk_gf(10.0, 0.10, 0.10)},
        {"exons": [(900, 1300)], "global_feats": mk_gf(10.0, 0.65, 0.70)},
        {"exons": [(900, 1300)], "global_feats": mk_gf(10.0, 0.20, 0.70)},
        {"exons": [(1050, 1180)], "global_feats": mk_gf(10.0, 0.85, 0.85)},
    ]
    populate_locus_relative_features(items)
    assert float(items[1]["global_feats"][25]) == 0.0
    assert float(items[2]["global_feats"][25]) == 0.0
    assert float(items[3]["global_feats"][25]) == 1.0
    assert float(items[4]["global_feats"][25]) == 1.0


def test_ch7_and_tok3_decoupled_floors():
    # ch[7] activates at cov = 1.5 when norm_s = 100.0, mu_bg = 0.05 (max(2*0.05, 0.5) = 0.5)
    cov_10bp = np.array([[1.5, 0.3]], dtype=np.float64)
    coarse = extract_boundary_coarse_features(
        n_bins=2,
        strand="+",
        rna_sense_cov_bins=cov_10bp,
        rna_norms=[100.0],
        rna_mu_bgs=[0.05],
    )
    assert abs(float(coarse[7, 0]) - 1.0) < 1e-6
    assert abs(float(coarse[7, 1]) - 0.0) < 1e-6

    cov_1bp = np.zeros((1, FINE_WINDOW_LEN), dtype=np.float64)
    cov_1bp[0, 256] = 1.5
    cov_1bp[0, 257] = 0.3
    fine = extract_boundary_fine_features(
        win_len=FINE_WINDOW_LEN,
        strand="+",
        rna_sense_cov_1bp=cov_1bp,
        rna_norms=[100.0],
        rna_mu_bgs=[0.05],
    )
    assert abs(float(fine[7, 256]) - 1.0) < 1e-6
    assert abs(float(fine[7, 257]) - 0.0) < 1e-6

    # tok[3] uses eps = clamp(2.0 * mu_bg / max(1.0, norm_s), 0.005, 0.05) = 0.005
    toks, _ = extract_path_scorer_features(
        chrom="chr1",
        strand="+",
        exons=[(100, 300)],
        exon_cov=np.array([[10.0]], dtype=np.float32),
        exon_cov_cv=np.array([[0.1]], dtype=np.float32),
        exon_adj_intron_cov=np.array([[0.0]], dtype=np.float32),
        junc_supports=[],
        junc_overhang_entropies=[],
        junc_phasing_ratios=[],
        junc_active_sample_fracs=[],
        weights_per_sample=[10.0],
        present_prob_per_sample=[0.9],
        tpm_per_sample=[10.0],
        rna_norms=[100.0],
        rna_mu_bgs=[0.05],
        locus_bg_per_sample=[0.0],
        delta_mdl_on_removal=-5.0,
        p_tss=0.8,
        p_tes=0.8,
        has_nascent_locus=False,
    )
    expected_tok3 = np.log1p((10.0 / 100.0) / 0.005)
    assert abs(float(toks[0, 3]) - expected_tok3) < 1e-5


def test_g7_two_exon_is_0_5():
    base_kw = dict(
        chrom="chr1",
        strand="+",
        junc_overhang_entropies=[1.2],
        junc_phasing_ratios=[0.0],
        junc_active_sample_fracs=[1.0],
        weights_per_sample=[20.0],
        present_prob_per_sample=[0.9],
        tpm_per_sample=[10.0],
        rna_norms=[10.0],
        locus_bg_per_sample=[0.5],
        delta_mdl_on_removal=-10.0,
        p_tss=0.8,
        p_tes=0.8,
        has_nascent_locus=False,
    )
    _, g1 = extract_path_scorer_features(
        exons=[(100, 300)],
        exon_cov=np.array([[20.0]], dtype=np.float32),
        exon_cov_cv=np.array([[0.1]], dtype=np.float32),
        exon_adj_intron_cov=np.array([[0.5]], dtype=np.float32),
        junc_supports=[],
        junc_overhang_entropies=[],
        junc_phasing_ratios=[],
        junc_active_sample_fracs=[],
        **{k: v for k, v in base_kw.items() if not k.startswith("junc_")},
    )
    _, g2 = extract_path_scorer_features(
        exons=[(100, 200), (400, 500)],
        exon_cov=np.array([[20.0], [20.0]], dtype=np.float32),
        exon_cov_cv=np.array([[0.1], [0.1]], dtype=np.float32),
        exon_adj_intron_cov=np.array([[0.5], [0.5]], dtype=np.float32),
        junc_supports=[10.0],
        **base_kw,
    )
    _, g3 = extract_path_scorer_features(
        exons=[(100, 200), (300, 400), (500, 600)],
        exon_cov=np.array([[20.0], [20.0], [20.0]], dtype=np.float32),
        exon_cov_cv=np.array([[0.1], [0.1], [0.1]], dtype=np.float32),
        exon_adj_intron_cov=np.array([[0.5], [0.5], [0.5]], dtype=np.float32),
        junc_supports=[10.0, 10.0],
        junc_overhang_entropies=[1.2, 1.2],
        junc_phasing_ratios=[0.5, 0.0],
        junc_active_sample_fracs=[1.0, 1.0],
        **{k: v for k, v in base_kw.items() if not k.startswith("junc_")},
    )
    assert abs(float(g1[7]) - 1.0) < 1e-6
    assert abs(float(g2[7]) - 0.5) < 1e-6
    assert abs(float(g3[7]) - 0.5) < 1e-6


def test_stage2_se_specificity_features_g42_to_g45_rust_parity():
    """Exact <1e-6 parity with Rust `src/score/features.rs::stage2_se_specificity_features_g42_to_g45_exact_values`."""
    seq = ["C"] * 3000
    seq[1470:1476] = list("AATAAA")
    seq[1502] = "A"
    seq[1505] = "A"
    seq[1509] = "A"
    seq[1985:1994] = ["T"] * 9
    full_seq = "".join(seq)

    def seq_prov(_chrom: str, start: int, end: int) -> str:
        return full_seq[max(0, start) : min(len(full_seq), end)]

    c_plus = fasta_pas_vs_atract_contrast(seq_prov, "chr1", 1000, 1500, "+")
    assert abs(c_plus - (2.2 / 2.5 - 3.0 / 12.0)) < 1e-6
    c_minus = fasta_pas_vs_atract_contrast(seq_prov, "chr1", 2000, 2500, "-")
    assert abs(c_minus - (-9.0 / 12.0)) < 1e-6
    assert fasta_pas_vs_atract_contrast(seq_prov, "chr1", 1000, 1500, ".") == 0.0

    g_host = np.zeros(36, dtype=np.float32)
    g_host[4] = np.log1p(100.0)
    g_low = np.zeros(36, dtype=np.float32)
    g_low[4] = np.log1p(2.0)
    g_high = np.zeros(36, dtype=np.float32)
    g_high[4] = np.log1p(500.0)
    items = [
        {"exons": [(500, 800), (1800, 2500)], "strand": "+", "global_feats": g_host},
        {"exons": [(1000, 1500)], "strand": "+", "global_feats": g_low},
        {"exons": [(1000, 1500)], "strand": "+", "global_feats": g_high},
    ]
    h_frac = compute_se_host_intron_readthrough_frac(items)
    assert float(h_frac[0]) == 0.0
    assert abs(float(h_frac[1]) - (100.0 / 102.0)) < 1e-4
    assert abs(float(h_frac[2]) - (100.0 / 600.0)) < 1e-4

    feats = compute_se_specificity_features(
        chrom="chr1",
        start=1000,
        end=1500,
        strand="+",
        num_exons=1,
        weights_per_sample=[2.0, 2.0],
        present_prob_per_sample=[0.9, 0.9],
        rna_norms=[10.0, 20.0],
        polya_clip_3p_per_sample=[6.0, 4.0],
        upstream_5p_cov_per_sample=[1.0, 2.0],
        first100_5p_cov_per_sample=[20.0, 40.0],
        seq_provider=seq_prov,
        host_intron_readthrough_frac=float(h_frac[1]),
    )
    assert abs(float(feats[0]) - np.log1p(10.0 / 4.0)) < 1e-6
    assert abs(float(feats[1]) - c_plus) < 1e-6
    assert abs(float(feats[2]) - np.log((2.0 + 0.05) / (0.1 + 0.05))) < 1e-6
    assert abs(float(feats[3]) - float(h_frac[1])) < 1e-6


def test_v2_48dim_feat_comments_snv_and_shards(tmp_path: Path) -> None:
    from training.features import (
        PATH_GLOBAL_EXTENDED_DIM,
        compute_snv_phasing_features,
    )
    from training.prepare_shards import write_scorer_shards
    from training.real_data import parse_gtf_feat_comments

    snv = compute_snv_phasing_features(
        snv_phased_bubbles=1, total_bubbles=2, snv_haplotype_support=25.0
    )
    assert abs(float(snv[0]) - 0.5) < 1e-6
    assert abs(float(snv[1]) - np.log1p(25.0)) < 1e-6

    g_host = np.zeros(PATH_GLOBAL_EXTENDED_DIM, dtype=np.float32)
    g_host[4] = np.log1p(100.0)
    g_host[40:42] = snv
    g_se = np.zeros(PATH_GLOBAL_EXTENDED_DIM, dtype=np.float32)
    g_se[4] = np.log1p(2.0)
    g_se[42] = np.log1p(2.5)
    g_se[46] = np.log(4.0)
    g_se[47] = np.log1p(2.0)

    items = [
        {"exons": [(500, 800), (1800, 2500)], "strand": "+", "global_feats": g_host},
        {"exons": [(1000, 1500)], "strand": "+", "global_feats": g_se},
    ]
    populate_locus_relative_features(items)
    assert float(g_host[45]) == 0.0
    assert float(g_se[45]) > 0.90

    # Parse 48-dim #!feat directly and mix with a 36-dim record in write_scorer_shards
    gtf = tmp_path / "cands48.gtf"
    g_str = ",".join(f"{float(v):.6f}" for v in g_se)
    t_str = ",".join(["0.5"] * 12)
    gtf.write_text(f"#!feat\tT48\t4.0\t{g_str}\t{t_str}\n")
    parsed = parse_gtf_feat_comments(gtf)
    assert "T48" in parsed
    bgr, g_out, t_out = parsed["T48"]
    assert abs(bgr - 4.0) < 1e-5
    assert g_out.shape == (PATH_GLOBAL_EXTENDED_DIM,)
    assert t_out.shape == (1, 12)
    assert abs(float(g_out[45]) - float(g_se[45])) < 1e-5

    g36 = np.zeros(PATH_GLOBAL_DIM, dtype=np.float32)
    dn36 = np.array([1.2, 0.3, 0.4, 2.5], dtype=np.float32)
    recs = [
        {
            "tokens": np.zeros((1, 12), dtype=np.float32),
            "global_feats": g_out,
            "depth_norm_feats": g_out[36:40],
            "locus_bg_ratio": np.float32(4.0),
            "label": np.float32(1.0),
            "sample_weight": np.float32(1.0),
            "chrom": "chr2",
            "exons": [(1000, 1500)],
            "locus_id": 1,
        },
        {
            "tokens": np.zeros((1, 12), dtype=np.float32),
            "global_feats": g36,
            "depth_norm_feats": dn36,
            "locus_bg_ratio": np.float32(3.0),
            "label": np.float32(0.0),
            "sample_weight": np.float32(1.0),
            "chrom": "chr2",
            "exons": [(2000, 2500)],
            "locus_id": 2,
        },
    ]
    metas = write_scorer_shards(tmp_path, "train", recs)
    assert metas[0]["global_dim"] == PATH_GLOBAL_EXTENDED_DIM
    with np.load(tmp_path / metas[0]["path"]) as d:
        assert d["global_feats"].shape == (2, PATH_GLOBAL_EXTENDED_DIM)
        assert np.allclose(d["global_feats"][1, 36:40], dn36, atol=1e-6)
        assert abs(float(d["global_feats"][1, 46]) - np.log(3.0)) < 1e-6


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    fixture_path = REPO_ROOT / "tests" / "fixtures" / "feature_parity_golden.txt"
    payload = "\n".join(generate_golden_lines()) + "\n"
    if args.write:
        fixture_path.parent.mkdir(parents=True, exist_ok=True)
        fixture_path.write_text(payload)
        print(f"Wrote {fixture_path}")
    else:
        assert fixture_path.read_text() == payload
        print("Verified feature parity golden fixture matches training/features.py.")


if __name__ == "__main__":
    main()
