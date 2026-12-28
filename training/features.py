"""Exact Python mirrors of BoundaryNet 24-ch features, PathScorerNet (12+36) features,
and strict anti-leakage chromosome/cell-line splits matching src/boundary/features.rs and src/score/features.rs.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Anti-Leakage Splits
# ---------------------------------------------------------------------------

TRAIN_CHROMS = frozenset(
    {f"chr{i}" for i in range(2, 8)}
    | {"chr9", "chr11"}
    | {f"chr{i}" for i in range(13, 23)}
)
VAL_CHROMS = frozenset({"chr8", "chr12"})
TEST_CHROMS = frozenset({"chr1", "chr10", "chrX"})
EXCLUDED_SPECIES_CHROMS = frozenset({"chr2L", "chr2R", "chr3L", "chr3R"})
EXCLUDED_CELL_LINES = frozenset(
    {
        "GM12878",
        "HepG2",
        "MCF-7",
        "IMR-90",
        "H1-hESC",
        "SK-N-SH",
        "heart",
        "liver",
        "frontal_cortex",
        "brain_cortex",
    }
)
EXCLUDED_SOURCE_TOKENS = frozenset({"hetero_panel", "mouse", "drosophila"})

ANTI_LEAKAGE_SPLITS = {
    "train_chroms": TRAIN_CHROMS,
    "val_chroms": VAL_CHROMS,
    "test_chroms": TEST_CHROMS,
    "excluded_species_chroms": EXCLUDED_SPECIES_CHROMS,
    "excluded_cell_lines": EXCLUDED_CELL_LINES,
}

# Constants matching src/types.rs & src/boundary/features.rs & src/score/features.rs
NUM_BOUNDARY_CHANNELS = 24
COARSE_BIN_SIZE = 10
FINE_HALF_WINDOW = 256
FINE_WINDOW_LEN = 513
PAUSE_NEAR_BP = 100
PAUSE_FAR_BP = 2000
TERM_HALF_BP = 1000
CONTRAST_EPS = 0.05
RNA_STEP_COARSE_W = 20
RNA_STEP_FINE_W = 200
RNA_STEP_CLAMP = 6.0
SAMPLE_DISSIM_COARSE_W = 50
SAMPLE_DISSIM_FINE_W = 200
SAMPLE_DISSIM_MIN_NORM = 1e-3

PATH_TOKEN_DIM = 12
PATH_GLOBAL_BASE_DIM = 22
PATH_GLOBAL_LOCUS_DIM = 29
PATH_GLOBAL_DIM = 36
PATH_GLOBAL_EXTENDED_DIM = 48
PATH_DEPTH_NORM_DIM = 4
PATH_GLOBAL_DEPTH_SLICE = slice(36, 40)
PAIR_REL_DIM = 4
INTRON_CONTRAST_EPS = 0.05
MAX_TTZ_DOWNSTREAM_DIST = 100_000
MAX_TSS_PAUSE_DIST = 1000.0
TOTAL_RNA_PRE_MRNA_MIN = 0.08
TTZ_CLEAVAGE_SUPPORT_DIST_BP = 500

TOP_POLYA_VARIANTS = (
    "TATAAA",
    "AGTAAA",
    "AAGAAA",
    "AATATA",
    "AATACA",
    "CATAAA",
    "GATAAA",
    "AATGAA",
    "TTTAAA",
    "ACTAAA",
    "AATAGA",
)

_COMPLEMENT = str.maketrans("ACGTacgt", "TGCAtgca")


def normalize_chrom_name(chrom: str) -> str:
    c = chrom.strip()
    if not c.startswith("chr"):
        if c in {str(i) for i in range(1, 23)} | {"X", "Y", "M", "MT", "2L", "2R", "3L", "3R"}:
            return f"chr{c}"
    return c


def assert_not_test_chrom(chrom: str, context: str = "shard") -> str:
    """Hard assertion refusing held-out test chromosomes & excluded species contigs in train/val shards."""
    norm = normalize_chrom_name(chrom)
    if norm in TEST_CHROMS:
        raise AssertionError(
            f"ANTI-LEAKAGE VIOLATION: refused test chromosome '{chrom}' ('{norm}') in {context}"
        )
    if norm in EXCLUDED_SPECIES_CHROMS:
        raise AssertionError(
            f"ANTI-LEAKAGE VIOLATION: refused non-human species chromosome '{chrom}' ('{norm}') in {context}"
        )
    return norm


def classify_chrom_split(chrom: str, *, allow_synthetic_prefix: bool = False) -> Optional[str]:
    """Return 'train', 'val', or raise on TEST_CHROMS / species contigs. Returns None for unmapped contigs."""
    norm = assert_not_test_chrom(chrom, context="classify_chrom_split")
    if norm in TRAIN_CHROMS:
        return "train"
    if norm in VAL_CHROMS:
        return "val"
    if allow_synthetic_prefix and norm.startswith("sim_"):
        # Deterministic split for synthetic contigs if explicitly enabled
        return "val" if norm.endswith("_val") else "train"
    return None


def _compact_token(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def assert_allowed_cell_line(cell_line: Optional[str], context: str = "train/val") -> None:
    if not cell_line:
        return
    key = cell_line.strip().lower()
    compact = _compact_token(cell_line)
    for excl_canon in EXCLUDED_CELL_LINES:
        excl_low = excl_canon.lower()
        excl_compact = _compact_token(excl_canon)
        if excl_low in key or (excl_compact and excl_compact in compact):
            raise AssertionError(
                f"ANTI-LEAKAGE VIOLATION: excluded cell line '{excl_canon}' ('{cell_line}') in {context}"
            )
    for tok in EXCLUDED_SOURCE_TOKENS:
        if tok in key or _compact_token(tok) in compact:
            raise AssertionError(
                f"ANTI-LEAKAGE VIOLATION: excluded benchmark cohort '{tok}' ('{cell_line}') in {context}"
            )


# ---------------------------------------------------------------------------
# BoundaryNet 24-Channel Features (mirrors src/boundary/features.rs)
# ---------------------------------------------------------------------------


def reverse_features_time_axis(feats: np.ndarray) -> np.ndarray:
    """Reverse spatial/time axis of `[24, L]` so Minus strand enters BoundaryNet 5'->3'."""
    if feats.ndim != 2 or feats.shape[0] != NUM_BOUNDARY_CHANNELS:
        raise ValueError(f"Expected shape ({NUM_BOUNDARY_CHANNELS}, L), got {feats.shape}")
    if feats.shape[1] == 0:
        return feats.copy()
    return np.ascontiguousarray(feats[:, ::-1], dtype=np.float32)


def compute_rna_cov_step_contrast(
    max_norm_sense: np.ndarray,
    strand: str,
    w: int,
) -> np.ndarray:
    """Exact mirror of `compute_rna_cov_step_contrast_into` in src/boundary/features.rs (Ch 20)."""
    m = np.asarray(max_norm_sense, dtype=np.float64)
    length = int(m.shape[0])
    if length == 0:
        return np.zeros(0, dtype=np.float32)
    is_minus = strand in ("-", "Minus", "minus")
    ordered = m[::-1] if is_minus else m
    pref = np.empty(length + 1, dtype=np.float64)
    pref[0] = 0.0
    np.cumsum(ordered, out=pref[1:])

    wi = max(1, int(w))
    wf = float(wi)
    idx = np.arange(length, dtype=np.int64)
    x = (length - 1 - idx) if is_minus else idx

    ca_up = np.clip(x - wi, 0, length)
    cb_up = np.clip(x, 0, length)
    up_mean = (pref[cb_up] - pref[ca_up]) / wf

    ca_dn = np.clip(x, 0, length)
    cb_dn = np.clip(x + wi, 0, length)
    dn_mean = (pref[cb_dn] - pref[ca_dn]) / wf

    val = np.log((dn_mean + CONTRAST_EPS) / (up_mean + CONTRAST_EPS))
    return np.clip(val, -RNA_STEP_CLAMP, RNA_STEP_CLAMP).astype(np.float32)


def compute_sample_profile_dissim(
    norm_sense: np.ndarray,
    w: int,
) -> np.ndarray:
    """Exact mirror of `compute_sample_profile_dissim_into` in src/boundary/features.rs (Ch 21)."""
    ns = np.asarray(norm_sense, dtype=np.float64)
    if ns.ndim != 2:
        raise ValueError(f"Expected 2D norm_sense [N, L], got {ns.shape}")
    n_rna, length = int(ns.shape[0]), int(ns.shape[1])
    if n_rna <= 1 or length == 0 or w <= 0:
        return np.zeros(length, dtype=np.float32)

    pref = np.zeros((n_rna, length + 1), dtype=np.float64)
    np.cumsum(ns, axis=1, out=pref[:, 1:])

    t = np.arange(length, dtype=np.int64)
    lo = np.maximum(0, t - int(w))
    hi = np.minimum(length, t + int(w))
    wf = float(w)

    v_left = (pref[:, t] - pref[:, lo]) / wf
    v_right = (pref[:, hi] - pref[:, t]) / wf
    dot = np.sum(v_left * v_right, axis=0)
    n_l = np.sqrt(np.sum(v_left * v_left, axis=0))
    n_r = np.sqrt(np.sum(v_right * v_right, axis=0))

    valid = (n_l >= SAMPLE_DISSIM_MIN_NORM) & (n_r >= SAMPLE_DISSIM_MIN_NORM)
    out = np.zeros(length, dtype=np.float64)
    denom = n_l * n_r
    cos = np.clip(np.divide(dot, denom, out=np.ones_like(dot), where=valid), -1.0, 1.0)
    out[valid] = np.clip(1.0 - cos[valid], 0.0, 1.0)
    return out.astype(np.float32)


def compute_nascent_contrasts(
    ext_mean_norm: np.ndarray,
    offset: int,
    length: int,
    bp_per_step: int,
    strand: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact mirror of `compute_nascent_contrasts` in src/boundary/features.rs."""
    ext = np.asarray(ext_mean_norm, dtype=np.float64)
    ext_len = int(ext.shape[0])
    if length == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

    is_minus = strand in ("-", "Minus", "minus")
    ordered = ext[::-1] if is_minus else ext
    pref = np.empty(ext_len + 1, dtype=np.float64)
    pref[0] = 0.0
    np.cumsum(ordered, out=pref[1:])

    w_100 = max(1, PAUSE_NEAR_BP // bp_per_step)
    w_2000 = max(2, PAUSE_FAR_BP // bp_per_step)
    w_1000 = max(1, TERM_HALF_BP // bp_per_step)

    def mean_win(a: int, b: int) -> float:
        width = float(b - a)
        if width <= 0.0:
            return 0.0
        ca = max(0, min(ext_len, a))
        cb = max(0, min(ext_len, b))
        if cb <= ca:
            return 0.0
        return float(pref[cb] - pref[ca]) / width

    pause_out = np.zeros(length, dtype=np.float32)
    term_out = np.zeros(length, dtype=np.float32)
    for i in range(length):
        x = (ext_len - 1 - (offset + i)) if is_minus else (offset + i)
        near_m = mean_win(x, x + w_100)
        far_m = mean_win(x + w_100, x + w_2000)
        pause_out[i] = np.float32(math.log((near_m + CONTRAST_EPS) / (far_m + CONTRAST_EPS)))

        up_m = mean_win(x - w_1000, x)
        dn_m = mean_win(x, x + w_1000)
        term_out[i] = np.float32(math.log((up_m + CONTRAST_EPS) / (dn_m + CONTRAST_EPS)))

    return pause_out, term_out


def extract_boundary_coarse_features(
    *,
    n_bins: int,
    strand: str,
    rna_sense_cov_bins: Optional[np.ndarray] = None,  # [N, n_bins] bin-mean raw cov
    rna_anti_cov_bins: Optional[np.ndarray] = None,   # [N, n_bins] bin-mean raw cov
    rna_starts_5p_bins: Optional[np.ndarray] = None,  # [N, n_bins] bin-sum raw counts
    rna_ends_3p_bins: Optional[np.ndarray] = None,    # [N, n_bins] bin-sum raw counts
    rna_donors_bins: Optional[np.ndarray] = None,     # [N, n_bins] bin-sum raw weights
    rna_acceptors_bins: Optional[np.ndarray] = None,  # [N, n_bins] bin-sum raw weights
    rna_norms: Optional[Sequence[float]] = None,      # [N]
    rna_mu_bgs: Optional[Sequence[float]] = None,     # [N]
    rna_pre_mrna_ratios: Optional[Sequence[float]] = None,  # [N]
    nasc_sense_ext_bins: Optional[np.ndarray] = None, # [M, ext_bins]
    nasc_anti_bins: Optional[np.ndarray] = None,      # [M, n_bins]
    nasc_ext_offset: int = 0,
    nasc_norms: Optional[Sequence[float]] = None,     # [M]
    has_nascent: bool = False,
    is_single_nt_proseq: bool = False,
    canonical_5p_to_3p: bool = False,
) -> np.ndarray:
    """Compute exact 24-channel coarse 10-bp BoundaryNet features `[24, n_bins]`.

    If `canonical_5p_to_3p=True` and `strand == '-'`, reverses the time axis at the end
    to match the canonical 5'->3' orientation fed into `BoundaryNet`.
    """
    if n_bins == 0:
        return np.zeros((NUM_BOUNDARY_CHANNELS, 0), dtype=np.float32)

    feats = np.zeros((NUM_BOUNDARY_CHANNELS, n_bins), dtype=np.float32)

    # RNA channels 0..7, 13, and 16..23
    n_rna = 0 if rna_sense_cov_bins is None else int(rna_sense_cov_bins.shape[0])
    if n_rna > 0:
        norms = np.asarray(
            [max(1.0, float(v)) for v in (rna_norms if rna_norms is not None else [1.0] * n_rna)],
            dtype=np.float64,
        )[:, None]
        mu_bgs = np.asarray(
            [max(0.0, float(v)) for v in (rna_mu_bgs if rna_mu_bgs is not None else [0.05] * n_rna)],
            dtype=np.float64,
        )[:, None]
        pre_ratios = (
            [float(v) for v in rna_pre_mrna_ratios]
            if rna_pre_mrna_ratios is not None and len(rna_pre_mrna_ratios) >= n_rna
            else [0.02] * n_rna
        )

        sense = np.asarray(rna_sense_cov_bins, dtype=np.float64)
        anti = (
            np.asarray(rna_anti_cov_bins, dtype=np.float64)
            if rna_anti_cov_bins is not None
            else np.zeros_like(sense)
        )
        s5p = (
            np.asarray(rna_starts_5p_bins, dtype=np.float64)
            if rna_starts_5p_bins is not None
            else np.zeros_like(sense)
        )
        e3p = (
            np.asarray(rna_ends_3p_bins, dtype=np.float64)
            if rna_ends_3p_bins is not None
            else np.zeros_like(sense)
        )
        don = (
            np.asarray(rna_donors_bins, dtype=np.float64)
            if rna_donors_bins is not None
            else np.zeros_like(sense)
        )
        acc = (
            np.asarray(rna_acceptors_bins, dtype=np.float64)
            if rna_acceptors_bins is not None
            else np.zeros_like(sense)
        )

        norm_sense = sense / norms
        max_norm_sense = np.max(norm_sense, axis=0)
        norm_s5p = s5p / norms
        norm_e3p = e3p / norms
        norm_don = don / norms
        norm_acc = acc / norms
        active_thresh = np.maximum(2.0 * mu_bgs, 0.5)

        feats[0] = np.log1p(np.mean(norm_sense, axis=0)).astype(np.float32)
        feats[1] = np.log1p(max_norm_sense).astype(np.float32)
        feats[2] = np.log1p(np.mean(anti / norms, axis=0)).astype(np.float32)
        feats[3] = np.log1p(np.mean(norm_s5p, axis=0)).astype(np.float32)
        feats[4] = np.log1p(np.mean(norm_e3p, axis=0)).astype(np.float32)
        feats[5] = np.log1p(np.mean(norm_don, axis=0)).astype(np.float32)
        feats[6] = np.log1p(np.mean(norm_acc, axis=0)).astype(np.float32)
        feats[7] = np.mean(sense > active_thresh, axis=0).astype(np.float32)
        feats[13] = 1.0
        feats[16] = np.log1p(np.max(norm_s5p, axis=0)).astype(np.float32)
        feats[17] = np.log1p(np.max(norm_e3p, axis=0)).astype(np.float32)
        feats[18] = np.log1p(np.max(norm_don, axis=0)).astype(np.float32)
        feats[19] = np.log1p(np.max(norm_acc, axis=0)).astype(np.float32)
        feats[20] = compute_rna_cov_step_contrast(max_norm_sense, strand, RNA_STEP_COARSE_W)
        feats[21] = compute_sample_profile_dissim(norm_sense, SAMPLE_DISSIM_COARSE_W)
        feats[22] = np.float32(min(1.0, max(0.0, float(np.mean(pre_ratios[:n_rna])))))
        feats[23] = np.float32(min(1.5, max(0.0, math.log1p(float(n_rna)) / math.log1p(12.0))))

    # Nascent channels 8..12 + 14..15
    n_nasc = 0 if nasc_sense_ext_bins is None else int(nasc_sense_ext_bins.shape[0])
    if has_nascent and n_nasc > 0:
        nnorms = np.asarray(
            [max(1e-3, float(v)) for v in (nasc_norms if nasc_norms is not None else [1.0] * n_nasc)],
            dtype=np.float64,
        )[:, None]
        nsense_ext = np.asarray(nasc_sense_ext_bins, dtype=np.float64) / nnorms
        mean_sense_ext = np.mean(nsense_ext, axis=0)
        win_sense = nsense_ext[:, nasc_ext_offset : nasc_ext_offset + n_bins]
        nanti = (
            np.asarray(nasc_anti_bins, dtype=np.float64) / nnorms
            if nasc_anti_bins is not None
            else np.zeros((n_nasc, n_bins), dtype=np.float64)
        )

        pause_c, term_c = compute_nascent_contrasts(
            mean_sense_ext, nasc_ext_offset, n_bins, COARSE_BIN_SIZE, strand
        )

        feats[8] = np.log1p(mean_sense_ext[nasc_ext_offset : nasc_ext_offset + n_bins]).astype(np.float32)
        feats[9] = np.log1p(np.max(win_sense, axis=0)).astype(np.float32)
        feats[10] = np.log1p(np.mean(nanti, axis=0)).astype(np.float32)
        feats[11] = pause_c
        feats[12] = term_c
        feats[14] = 1.0
        feats[15] = 1.0 if is_single_nt_proseq else 0.0

    if canonical_5p_to_3p and strand in ("-", "Minus", "minus"):
        return reverse_features_time_axis(feats)
    return feats


def extract_boundary_fine_features(
    *,
    win_len: int = FINE_WINDOW_LEN,
    strand: str,
    rna_sense_cov_1bp: Optional[np.ndarray] = None,  # [N, win_len]
    rna_anti_cov_1bp: Optional[np.ndarray] = None,   # [N, win_len]
    rna_starts_5p_1bp: Optional[np.ndarray] = None,  # [N, win_len]
    rna_ends_3p_1bp: Optional[np.ndarray] = None,    # [N, win_len]
    rna_donors_1bp: Optional[np.ndarray] = None,     # [N, win_len]
    rna_acceptors_1bp: Optional[np.ndarray] = None,  # [N, win_len]
    rna_norms: Optional[Sequence[float]] = None,
    rna_mu_bgs: Optional[Sequence[float]] = None,
    rna_pre_mrna_ratios: Optional[Sequence[float]] = None,
    nasc_sense_ext_1bp: Optional[np.ndarray] = None, # [M, ext_len]
    nasc_anti_1bp: Optional[np.ndarray] = None,      # [M, win_len]
    nasc_ext_offset: int = 0,
    nasc_norms: Optional[Sequence[float]] = None,
    has_nascent: bool = False,
    is_single_nt_proseq: bool = False,
    canonical_5p_to_3p: bool = False,
) -> np.ndarray:
    """Compute exact 24-channel fine 1-bp BoundaryNet features `[24, 513]`."""
    feats = np.zeros((NUM_BOUNDARY_CHANNELS, win_len), dtype=np.float32)

    n_rna = 0 if rna_sense_cov_1bp is None else int(rna_sense_cov_1bp.shape[0])
    if n_rna > 0:
        norms = np.asarray(
            [max(1.0, float(v)) for v in (rna_norms if rna_norms is not None else [1.0] * n_rna)],
            dtype=np.float64,
        )[:, None]
        mu_bgs = np.asarray(
            [max(0.0, float(v)) for v in (rna_mu_bgs if rna_mu_bgs is not None else [0.05] * n_rna)],
            dtype=np.float64,
        )[:, None]
        pre_ratios = (
            [float(v) for v in rna_pre_mrna_ratios]
            if rna_pre_mrna_ratios is not None and len(rna_pre_mrna_ratios) >= n_rna
            else [0.02] * n_rna
        )

        sense = np.asarray(rna_sense_cov_1bp, dtype=np.float64)
        anti = (
            np.asarray(rna_anti_cov_1bp, dtype=np.float64)
            if rna_anti_cov_1bp is not None
            else np.zeros_like(sense)
        )
        s5p = (
            np.asarray(rna_starts_5p_1bp, dtype=np.float64)
            if rna_starts_5p_1bp is not None
            else np.zeros_like(sense)
        )
        e3p = (
            np.asarray(rna_ends_3p_1bp, dtype=np.float64)
            if rna_ends_3p_1bp is not None
            else np.zeros_like(sense)
        )
        don = (
            np.asarray(rna_donors_1bp, dtype=np.float64)
            if rna_donors_1bp is not None
            else np.zeros_like(sense)
        )
        acc = (
            np.asarray(rna_acceptors_1bp, dtype=np.float64)
            if rna_acceptors_1bp is not None
            else np.zeros_like(sense)
        )

        norm_sense = sense / norms
        max_norm_sense = np.max(norm_sense, axis=0)
        norm_s5p = s5p / norms
        norm_e3p = e3p / norms
        norm_don = don / norms
        norm_acc = acc / norms
        active_thresh = np.maximum(2.0 * mu_bgs, 0.5)

        feats[0] = np.log1p(np.mean(norm_sense, axis=0)).astype(np.float32)
        feats[1] = np.log1p(max_norm_sense).astype(np.float32)
        feats[2] = np.log1p(np.mean(anti / norms, axis=0)).astype(np.float32)
        feats[3] = np.log1p(np.mean(norm_s5p, axis=0)).astype(np.float32)
        feats[4] = np.log1p(np.mean(norm_e3p, axis=0)).astype(np.float32)
        feats[5] = np.log1p(np.mean(norm_don, axis=0)).astype(np.float32)
        feats[6] = np.log1p(np.mean(norm_acc, axis=0)).astype(np.float32)
        feats[7] = np.mean(sense > active_thresh, axis=0).astype(np.float32)
        feats[13] = 1.0
        feats[16] = np.log1p(np.max(norm_s5p, axis=0)).astype(np.float32)
        feats[17] = np.log1p(np.max(norm_e3p, axis=0)).astype(np.float32)
        feats[18] = np.log1p(np.max(norm_don, axis=0)).astype(np.float32)
        feats[19] = np.log1p(np.max(norm_acc, axis=0)).astype(np.float32)
        feats[20] = compute_rna_cov_step_contrast(max_norm_sense, strand, RNA_STEP_FINE_W)
        feats[21] = compute_sample_profile_dissim(norm_sense, SAMPLE_DISSIM_FINE_W)
        feats[22] = np.float32(min(1.0, max(0.0, float(np.mean(pre_ratios[:n_rna])))))
        feats[23] = np.float32(min(1.5, max(0.0, math.log1p(float(n_rna)) / math.log1p(12.0))))

    n_nasc = 0 if nasc_sense_ext_1bp is None else int(nasc_sense_ext_1bp.shape[0])
    if has_nascent and n_nasc > 0:
        nnorms = np.asarray(
            [max(1e-3, float(v)) for v in (nasc_norms if nasc_norms is not None else [1.0] * n_nasc)],
            dtype=np.float64,
        )[:, None]
        nsense_ext = np.asarray(nasc_sense_ext_1bp, dtype=np.float64) / nnorms
        mean_sense_ext = np.mean(nsense_ext, axis=0)
        win_sense = nsense_ext[:, nasc_ext_offset : nasc_ext_offset + win_len]
        nanti = (
            np.asarray(nasc_anti_1bp, dtype=np.float64) / nnorms
            if nasc_anti_1bp is not None
            else np.zeros((n_nasc, win_len), dtype=np.float64)
        )

        pause_c, term_c = compute_nascent_contrasts(
            mean_sense_ext, nasc_ext_offset, win_len, 1, strand
        )

        feats[8] = np.log1p(mean_sense_ext[nasc_ext_offset : nasc_ext_offset + win_len]).astype(np.float32)
        feats[9] = np.log1p(np.max(win_sense, axis=0)).astype(np.float32)
        feats[10] = np.log1p(np.mean(nanti, axis=0)).astype(np.float32)
        feats[11] = pause_c
        feats[12] = term_c
        feats[14] = 1.0
        feats[15] = 1.0 if is_single_nt_proseq else 0.0

    if canonical_5p_to_3p and strand in ("-", "Minus", "minus"):
        return reverse_features_time_axis(feats)
    return feats


# ---------------------------------------------------------------------------
# FASTA Priors & PathScorerNet 12 + 29 Features (mirrors src/score/features.rs)
# ---------------------------------------------------------------------------


def _revcomp(seq: str) -> str:
    return seq.translate(_COMPLEMENT)[::-1]


def _score_dinuc_pair(d: str, a: str) -> float:
    pair = (d, a)
    if pair == ("GT", "AG"):
        return 2.5
    if pair == ("GC", "AG"):
        return 1.0
    if pair == ("AT", "AC"):
        return 0.5
    return -3.5


def fasta_splice_dinuc_logodds(
    seq_provider, chrom: str, donor: int, acceptor: int, strand: str
) -> float:
    if seq_provider is None or acceptor < donor + 4:
        return 0.0
    left = seq_provider(chrom, donor, donor + 2)
    right = seq_provider(chrom, acceptor - 2, acceptor)
    if not left or not right or len(left) != 2 or len(right) != 2:
        return 0.0
    left_u = left.upper()
    right_u = right.upper()
    if any(b not in "ACGT" for b in left_u + right_u):
        return 0.0

    if strand in ("+", "Plus", "plus"):
        return _score_dinuc_pair(left_u, right_u)
    if strand in ("-", "Minus", "minus"):
        d = _revcomp(right_u)
        a = _revcomp(left_u)
        return _score_dinuc_pair(d, a)
    p_plus = _score_dinuc_pair(left_u, right_u)
    p_minus = _score_dinuc_pair(_revcomp(right_u), _revcomp(left_u))
    return max(p_plus, p_minus)


def fasta_polya_logodds(
    seq_provider, chrom: str, start: int, end: int, strand: str
) -> float:
    if seq_provider is None:
        return 0.0
    if strand in ("+", "Plus", "plus"):
        ws = max(0, end - 40)
        we = max(0, end - 10)
        if we <= ws + 5:
            return 0.0
        sense = seq_provider(chrom, ws, we)
    elif strand in ("-", "Minus", "minus"):
        ws = start + 10
        we = start + 40
        if we <= ws + 5:
            return 0.0
        raw = seq_provider(chrom, ws, we)
        sense = _revcomp(raw) if raw else ""
    else:
        return 0.0

    if not sense or len(sense) < 6:
        return 0.0
    sense = sense.upper()
    best = 0.0
    for i in range(len(sense) - 5):
        hexamer = sense[i : i + 6]
        if hexamer == "AATAAA":
            return 2.2
        if hexamer == "ATTAAA":
            best = max(best, 1.6)
        elif hexamer in TOP_POLYA_VARIANTS:
            best = max(best, 0.8)
    return best


def fasta_atract_penalty(
    seq_provider,
    chrom: str,
    start: int,
    end: int,
    strand: str,
    polya_logodds: float,
    suppress_atract: bool = False,
) -> float:
    if seq_provider is None or polya_logodds > 0.0 or suppress_atract:
        return 0.0
    if strand in ("+", "Plus", "plus"):
        sense = seq_provider(chrom, end, end + 25)
    elif strand in ("-", "Minus", "minus"):
        ws = max(0, start - 25)
        we = start
        if we <= ws:
            return 0.0
        raw = seq_provider(chrom, ws, we)
        sense = _revcomp(raw) if raw else ""
    else:
        return 0.0

    if not sense:
        return 0.0
    sense = sense.upper()
    for i in range(max(0, len(sense) - 7)):
        if sense[i : i + 8].count("A") >= 6:
            return -4.0
    for i in range(max(0, len(sense) - 17)):
        if sense[i : i + 18].count("A") >= 12:
            return -4.0
    return 0.0


def pearson_corr(a: Sequence[float], b: Sequence[float]) -> float:
    n = len(a)
    if n < 2 or len(b) != n:
        return 1.0
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    da = va - np.mean(va)
    db = vb - np.mean(vb)
    da2 = float(np.sum(da * da))
    db2 = float(np.sum(db * db))
    if da2 <= 1e-12 and db2 <= 1e-12:
        return 1.0
    if da2 <= 1e-12 or db2 <= 1e-12:
        return 0.0
    r = float(np.sum(da * db)) / math.sqrt(da2 * db2)
    return float(max(-1.0, min(1.0, r)))


def gini_coefficient(vals: Sequence[float]) -> float:
    n = len(vals)
    if n <= 1:
        return 0.0
    s = np.sort(np.maximum(0.0, np.asarray(vals, dtype=np.float64)))
    total = float(np.sum(s))
    if total <= 1e-12:
        return 0.0
    idx = np.arange(1, n + 1, dtype=np.float64)
    weighted = float(np.sum((2.0 * idx - float(n) - 1.0) * s))
    return float(max(0.0, min(1.0, weighted / (float(n) * total))))


def _has_total_rna_support(
    n_rna: int,
    weights_per_sample: Sequence[float],
    present_prob_per_sample: Sequence[float],
    rna_norms: Sequence[float],
    rna_pre_mrna_ratios: Optional[Sequence[float]],
) -> bool:
    if n_rna == 0 or rna_pre_mrna_ratios is None or len(rna_pre_mrna_ratios) == 0:
        return False
    has_prob_active = any(
        (float(present_prob_per_sample[s]) if s < len(present_prob_per_sample) else 0.0) >= 0.5
        for s in range(n_rna)
    )
    total_norm = 0.0
    all_norm = 0.0
    for s in range(n_rna):
        w = float(weights_per_sample[s]) if s < len(weights_per_sample) else 0.0
        p = float(present_prob_per_sample[s]) if s < len(present_prob_per_sample) else 0.0
        use_sample = (p >= 0.5) if has_prob_active else (w > 0.0)
        if not use_sample or not np.isfinite(w) or w <= 0.0:
            continue
        norm = max(float(rna_norms[s]) if s < len(rna_norms) else 1.0, 1e-3)
        nw = w / norm
        all_norm += nw
        ratio = float(rna_pre_mrna_ratios[s]) if s < len(rna_pre_mrna_ratios) else 0.0
        if ratio >= TOTAL_RNA_PRE_MRNA_MIN:
            total_norm += nw
    if all_norm > 0.0:
        return total_norm >= 0.5 * all_norm
    return all(
        (float(rna_pre_mrna_ratios[s]) if s < len(rna_pre_mrna_ratios) else 0.0)
        >= TOTAL_RNA_PRE_MRNA_MIN
        for s in range(n_rna)
    )


def _has_ttz_cleavage_support(
    has_nascent_locus: bool,
    nascent_matched: Optional[bool],
    ttz_end: Optional[int],
    tx_start: int,
    tx_end: int,
    strand: str,
) -> bool:
    if not (bool(has_nascent_locus) or bool(nascent_matched)) or ttz_end is None:
        return False
    ttz = int(ttz_end)
    if strand in ("+", "Plus", "plus"):
        return tx_end <= ttz <= tx_end + TTZ_CLEAVAGE_SUPPORT_DIST_BP
    if strand in ("-", "Minus", "minus"):
        return ttz <= tx_start and (tx_start - ttz) <= TTZ_CLEAVAGE_SUPPORT_DIST_BP
    return False


def extract_path_scorer_features(
    *,
    chrom: str,
    strand: str,
    exons: Sequence[Tuple[int, int]],
    exon_cov: np.ndarray,                 # [K, N]
    exon_cov_cv: np.ndarray,              # [K, N]
    exon_adj_intron_cov: np.ndarray,      # [K, N]
    junc_supports: Sequence[float],       # [K-1]
    junc_overhang_entropies: Sequence[float], # [K-1]
    junc_phasing_ratios: Sequence[float], # [K-1]
    junc_active_sample_fracs: Sequence[float], # [K-1]
    weights_per_sample: Sequence[float],  # [N]
    present_prob_per_sample: Sequence[float], # [N]
    tpm_per_sample: Optional[Sequence[float]], # [N]
    rna_norms: Sequence[float],           # [N]
    locus_bg_per_sample: Sequence[float], # [N]
    delta_mdl_on_removal: float,
    p_tss: float,
    p_tes: float,
    has_nascent_locus: bool,
    nascent_rate: float = 0.0,
    pause_index: float = 0.0,
    ttz_end: Optional[int] = None,
    locus_end: Optional[int] = None,
    locus_start: Optional[int] = None,
    tss_pause_dist: Optional[float] = None,
    is_guide_seeded: bool = False,
    seq_provider=None,
    junc_canonical_logodds_override: Optional[Sequence[float]] = None,
    polya_logodds_override: Optional[float] = None,
    atract_penalty_override: Optional[float] = None,
    has_fasta_override: Optional[bool] = None,
    rna_pre_mrna_ratios: Optional[Sequence[float]] = None,
    nascent_matched: Optional[bool] = None,
    rna_mu_bgs: Optional[Sequence[float]] = None,
    identifiability_score: float = 1.0,
    safe_core_frac: float = 1.0,
    phased_bubbles: int = 0,
    total_bubbles: int = 0,
    long_read_support: float = 0.0,
    has_long_read_cohort: bool = False,
    cotx_splicing_eff: Optional[float] = None,
    relative_half_life: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact Python mirror of src/score/features.rs::populate_path_features.

    Returns `(tokens [K, 12], global_feats [36])` as `float32`.
    """
    k = len(exons)
    n_rna = len(rna_norms)
    if k == 0:
        return np.zeros((0, PATH_TOKEN_DIM), dtype=np.float32), np.zeros(
            PATH_GLOBAL_DIM, dtype=np.float32
        )

    tx_start = exons[0][0]
    tx_end = exons[-1][1]
    norms = [max(1.0, float(v)) for v in rna_norms]

    active_samples = [
        s for s in range(n_rna) if (present_prob_per_sample[s] if s < len(present_prob_per_sample) else 0.0) >= 0.5
    ]
    if not active_samples:
        active_samples = [
            s for s in range(n_rna) if (weights_per_sample[s] if s < len(weights_per_sample) else 0.0) > 0.0
        ]

    tokens = np.zeros((k, PATH_TOKEN_DIM), dtype=np.float32)
    mean_active_norm_exon_covs: List[float] = []
    phased_junc_count = 0

    has_fasta = bool(seq_provider is not None) if has_fasta_override is None else bool(has_fasta_override)

    for ei in range(k):
        es, ee = exons[ei]
        exon_len = float(max(0, ee - es))

        if not active_samples or n_rna == 0:
            mean_norm_cov = 0.0
            mean_cv = 0.0
            mean_contrast = 0.0
        else:
            m = float(len(active_samples))
            sum_norm_cov = 0.0
            sum_cv = 0.0
            sum_contrast = 0.0
            for s in active_samples:
                ns = norms[s]
                ncov = max(0.0, float(exon_cov[ei, s])) / ns
                sum_norm_cov += ncov
                sum_cv += max(0.0, float(exon_cov_cv[ei, s])) if exon_len > 1.0 else 0.0
                bg_raw = float(locus_bg_per_sample[s]) if k == 1 else max(0.0, float(exon_adj_intron_cov[ei, s]))
                norm_bg = max(0.0, bg_raw) / ns
                if rna_mu_bgs is not None and s < len(rna_mu_bgs):
                    mu_bg = max(0.0, float(rna_mu_bgs[s]))
                    eps = max(0.005, min(0.05, (2.0 * mu_bg) / max(1.0, ns)))
                else:
                    eps = INTRON_CONTRAST_EPS
                sum_contrast += ncov / (norm_bg + eps)
            mean_norm_cov = sum_norm_cov / m
            mean_cv = sum_cv / m
            mean_contrast = sum_contrast / m

        mean_active_norm_exon_covs.append(mean_norm_cov)

        is_first = 1.0 if ei == 0 else 0.0
        is_last = 1.0 if ei + 1 == k else 0.0
        has_next = 1.0 if ei + 1 < k else 0.0

        if ei + 1 < k:
            donor = exons[ei][1]
            acceptor = exons[ei + 1][0]
            sup = math.log1p(max(0.0, float(junc_supports[ei])))
            raw_ent = float(junc_overhang_entropies[ei])
            ent = max(0.0, min(1.0, raw_ent)) if math.isfinite(raw_ent) else 0.0
            phase = max(0.0, min(1.0, float(junc_phasing_ratios[ei])))
            act_frac = max(0.0, min(1.0, float(junc_active_sample_fracs[ei])))
            if phase > 0.0:
                phased_junc_count += 1
            if junc_canonical_logodds_override is not None:
                canon_lo = float(junc_canonical_logodds_override[ei])
            elif seq_provider is not None:
                canon_lo = fasta_splice_dinuc_logodds(seq_provider, chrom, donor, acceptor, strand)
            else:
                canon_lo = 0.0
        else:
            sup = ent = canon_lo = phase = act_frac = 0.0

        tokens[ei, 0] = math.log1p(exon_len)
        tokens[ei, 1] = math.log1p(max(0.0, mean_norm_cov))
        tokens[ei, 2] = 0.0 if exon_len <= 1.0 else mean_cv
        tokens[ei, 3] = math.log1p(max(0.0, mean_contrast))
        tokens[ei, 4] = is_first
        tokens[ei, 5] = is_last
        tokens[ei, 6] = has_next
        tokens[ei, 7] = sup
        tokens[ei, 8] = ent
        tokens[ei, 9] = canon_lo
        tokens[ei, 10] = phase
        tokens[ei, 11] = act_frac

    g = np.zeros(PATH_GLOBAL_DIM, dtype=np.float32)

    # 0 & 1: max & second_max sample TPM
    if tpm_per_sample is not None and len(tpm_per_sample) > 0:
        tpm_vals = sorted([max(0.0, float(x)) for x in tpm_per_sample if math.isfinite(x)], reverse=True)
    elif len(weights_per_sample) > 0:
        tpm_vals = sorted(
            [(max(0.0, float(weights_per_sample[s])) / norms[s]) * 100.0 for s in range(n_rna)],
            reverse=True,
        )
    else:
        tpm_vals = []

    max_tpm = tpm_vals[0] if len(tpm_vals) >= 1 else 0.0
    second_tpm = tpm_vals[1] if len(tpm_vals) >= 2 else 0.0
    g[0] = math.log1p(max(0.0, max_tpm))
    g[1] = math.log1p(max(0.0, second_tpm)) if n_rna > 1 else 0.0

    # 2: active_sample_frac
    prob_active_cnt = sum(
        1 for s in range(n_rna) if (present_prob_per_sample[s] if s < len(present_prob_per_sample) else 0.0) >= 0.5
    )
    g[2] = (prob_active_cnt / float(n_rna)) if n_rna > 0 else 0.0

    # 3: max_single_sample_evidence
    max_single_ev = 0.0
    for s in range(n_rna):
        w_s = max(0.0, float(weights_per_sample[s])) if s < len(weights_per_sample) else 0.0
        p_s = max(0.0, min(1.0, float(present_prob_per_sample[s]))) if s < len(present_prob_per_sample) else 0.0
        ev = math.log1p(w_s / norms[s]) * p_s
        if ev > max_single_ev:
            max_single_ev = ev
    g[3] = max_single_ev

    # 4: log1p(median_active_cov)
    if active_samples:
        act_covs = [max(0.0, float(weights_per_sample[s])) / norms[s] for s in active_samples]
        med_cov = float(np.median(act_covs))
    else:
        med_cov = 0.0
    g[4] = math.log1p(max(0.0, med_cov))

    # 5: cross_sample_exon_pearson
    if k < 2 or len(active_samples) < 2:
        g[5] = 1.0
    else:
        profiles = [
            [max(0.0, float(exon_cov[ei, s])) / norms[s] for ei in range(k)]
            for s in active_samples
        ]
        sum_r = 0.0
        pairs = 0
        for a in range(len(profiles)):
            for b in range(a + 1, len(profiles)):
                sum_r += pearson_corr(profiles[a], profiles[b])
                pairs += 1
        g[5] = (sum_r / pairs) if pairs > 0 else 1.0

    # 6: signed norm_delta_mdl_per_exon = clamp(asinh(-delta_mdl_on_removal / k), -15, 15)
    g[6] = (
        max(-15.0, min(15.0, math.asinh((-float(delta_mdl_on_removal)) / float(k))))
        if math.isfinite(delta_mdl_on_removal)
        else 0.0
    )

    # 7: phased_junc_frac (1.0 if single-exon, 0.5 neutral for 2-exon)
    if k <= 1:
        g[7] = 1.0
    elif k == 2:
        g[7] = 0.5
    else:
        g[7] = float(phased_junc_count) / float(k - 1)

    # 8: exon_cov_gini
    g[8] = 0.0 if k <= 1 else gini_coefficient(mean_active_norm_exon_covs)

    # 9 & 10: p_tss & p_tes
    g[9] = max(0.0, min(1.0, float(p_tss))) if math.isfinite(p_tss) else 0.0
    g[10] = max(0.0, min(1.0, float(p_tes))) if math.isfinite(p_tes) else 0.0

    # 11 & 12: fasta_polya_logodds & fasta_atract_penalty
    if polya_logodds_override is not None:
        polya_lo = float(polya_logodds_override)
    elif seq_provider is not None:
        polya_lo = fasta_polya_logodds(seq_provider, chrom, tx_start, tx_end, strand)
    else:
        polya_lo = 0.0

    suppress_atract = _has_total_rna_support(
        n_rna, weights_per_sample, present_prob_per_sample, rna_norms, rna_pre_mrna_ratios
    ) or _has_ttz_cleavage_support(
        has_nascent_locus, nascent_matched, ttz_end, tx_start, tx_end, strand
    )

    if atract_penalty_override is not None:
        atract_pen = float(atract_penalty_override)
    elif seq_provider is not None:
        atract_pen = fasta_atract_penalty(
            seq_provider,
            chrom,
            tx_start,
            tx_end,
            strand,
            polya_lo,
            suppress_atract=suppress_atract,
        )
    else:
        atract_pen = 0.0

    g[11] = polya_lo
    g[12] = atract_pen

    # 13..17: nascent locus features
    if has_nascent_locus:
        g[13] = math.log1p(max(0.0, float(nascent_rate)))
        g[14] = math.log1p(max(0.0, float(pause_index)))
        if ttz_end is not None:
            l_start = tx_start if locus_start is None else locus_start
            l_end = tx_end if locus_end is None else locus_end
            if strand in ("+", "Plus", "plus"):
                ttz_ok = tx_end <= ttz_end <= max(l_end, tx_end) + MAX_TTZ_DOWNSTREAM_DIST
            elif strand in ("-", "Minus", "minus"):
                ttz_ok = ttz_end <= tx_start and (tx_start - ttz_end) <= max(0, tx_start - l_start) + MAX_TTZ_DOWNSTREAM_DIST
            else:
                ttz_ok = False
        else:
            ttz_ok = False
        g[15] = 1.0 if ttz_ok else 0.0
        if tss_pause_dist is not None and math.isfinite(tss_pause_dist) and 0.0 <= tss_pause_dist <= MAX_TSS_PAUSE_DIST:
            g[16] = math.log1p(min(MAX_TSS_PAUSE_DIST, float(tss_pause_dist)))
        else:
            g[16] = 0.0
        g[17] = 1.0
    else:
        g[13:18] = 0.0

    # 18..21: modality & metadata indicators
    g[18] = 1.0 if has_fasta else 0.0
    g[19] = 1.0 if k <= 1 else 0.0
    g[20] = 1.0 if n_rna > 1 else 0.0
    g[21] = 1.0 if is_guide_seeded else 0.0

    # 22..28: default singleton (M=1) sibling-relative locus context features
    # (overwritten across multi-candidate loci by `populate_locus_relative_features`)
    cov_proxy = max(0.0, math.expm1(float(g[4])))
    g[22] = 0.0
    g[23] = cov_proxy / max(1e-3, cov_proxy)
    g[24] = 1.0
    g[25] = 0.0
    g[26] = 0.0
    g[27] = 0.0
    g[28] = math.log1p(1.0)

    # 29..35: Identifiability, long-read support, and coupled kinetic features
    g[29] = (
        max(0.0, min(1.0, float(identifiability_score)))
        if math.isfinite(identifiability_score)
        else 1.0
    )
    g[30] = (
        max(0.0, min(1.0, float(safe_core_frac)))
        if math.isfinite(safe_core_frac)
        else 1.0
    )
    g[31] = (
        max(0.0, min(1.0, float(phased_bubbles) / float(total_bubbles)))
        if int(total_bubbles) > 0
        else 1.0
    )
    g[32] = (
        math.log1p(max(0.0, float(long_read_support)))
        if math.isfinite(long_read_support)
        else 0.0
    )
    g[33] = 1.0 if bool(has_long_read_cohort) else 0.0
    is_nasc_matched = bool(has_nascent_locus) and (
        True if nascent_matched is None else bool(nascent_matched)
    )
    if is_nasc_matched:
        if cotx_splicing_eff is not None and math.isfinite(cotx_splicing_eff):
            g[34] = max(0.0, min(1.0, float(cotx_splicing_eff)))
        if relative_half_life is not None and math.isfinite(relative_half_life):
            g[35] = math.log1p(max(0.0, float(relative_half_life)))

    return tokens, g


def compute_depth_normalized_features(
    *,
    num_exons: int,
    junc_supports: Sequence[float],
    weights_per_sample: Sequence[float],
    present_prob_per_sample: Sequence[float],
    rna_norms: Sequence[float],
    locus_bg_per_sample: Sequence[float],
    rna_mu_bgs: Optional[Sequence[float]] = None,
    rna_mapped_bps: Optional[Sequence[float]] = None,
    rna_active_chrom_bps: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Exact Python mirror of `src/score/features.rs::compute_depth_normalized_features`.

    Computes the 4 library-depth-normalized global feature slots (`g[36..40]` in the
    v2.0 48-dim `PathScorerNet` schema) as `float32` shape `(4,)`:
      - `[0]` (`log1p_active_depth`): `ln(1 + active_depth)`
      - `[1]` (`log1p_min_junc_depth_norm`): `ln(1 + min_junc / max(0.10, 10 * active_depth))`
      - `[2]` (`log1p_med_junc_depth_norm`): `ln(1 + med_junc / max(0.10, 10 * active_depth))`
      - `[3]` (`log1p_cov_snr`): `ln(1 + max_{s in active}(w_s / max(locus_bg_s, mu_bg_s, 0.05)))`
    """
    k = int(num_exons)
    n_rna = len(rna_norms)
    out = np.zeros(PATH_DEPTH_NORM_DIM, dtype=np.float32)
    if k <= 0 or n_rna == 0:
        return out

    depth_samples = [
        s
        for s in range(n_rna)
        if (float(present_prob_per_sample[s]) if s < len(present_prob_per_sample) else 0.0) >= 0.5
    ]
    if not depth_samples:
        depth_samples = [
            s
            for s in range(n_rna)
            if (float(weights_per_sample[s]) if s < len(weights_per_sample) else 0.0) > 0.0
        ]
    if not depth_samples and n_rna > 0:
        depth_samples = list(range(n_rna))

    if n_rna == 0:
        active_depth = 0.0
    else:
        sum_d = 0.0
        for s in depth_samples:
            mbp = (
                float(rna_mapped_bps[s])
                if (rna_mapped_bps is not None and s < len(rna_mapped_bps))
                else 0.0
            )
            acbp = (
                float(rna_active_chrom_bps[s])
                if (rna_active_chrom_bps is not None and s < len(rna_active_chrom_bps))
                else 0.0
            )
            if math.isfinite(acbp) and acbp > 0.0 and math.isfinite(mbp) and mbp > 0.0:
                d_s = float(np.float32(mbp / acbp))
            else:
                nf = float(rna_norms[s]) if s < len(rna_norms) else 0.0
                d_s = max(0.05, nf / 10.0) if math.isfinite(nf) else 0.05
            if math.isfinite(d_s) and d_s > 0.0:
                sum_d += float(d_s)
        active_depth = float(np.float32(sum_d))

    junc_scale = max(0.10, float(np.float32(10.0 * active_depth)))
    out[0] = np.float32(0.0 if n_rna == 0 else math.log1p(max(0.0, active_depth)))

    if k >= 2:
        supports: List[float] = []
        for ei in range(k - 1):
            raw_s = float(junc_supports[ei]) if ei < len(junc_supports) else 0.0
            supports.append(max(0.0, raw_s) if math.isfinite(raw_s) else 0.0)
        supports.sort()
        min_sup = supports[0]
        n_sup = len(supports)
        med_sup = (
            supports[n_sup // 2]
            if (n_sup % 2 == 1)
            else 0.5 * (supports[n_sup // 2 - 1] + supports[n_sup // 2])
        )
        out[1] = np.float32(math.log1p(min_sup / junc_scale))
        out[2] = np.float32(math.log1p(med_sup / junc_scale))

    if n_rna > 0:
        max_snr = 0.0
        for s in depth_samples:
            w_raw = float(weights_per_sample[s]) if s < len(weights_per_sample) else 0.0
            w_s = max(0.0, w_raw) if math.isfinite(w_raw) else 0.0
            loc_raw = float(locus_bg_per_sample[s]) if s < len(locus_bg_per_sample) else 0.0
            loc_bg = max(0.0, loc_raw) if math.isfinite(loc_raw) else 0.0
            mu_raw = (
                float(rna_mu_bgs[s])
                if (rna_mu_bgs is not None and s < len(rna_mu_bgs))
                else 0.0
            )
            mu_bg = max(0.0, mu_raw) if math.isfinite(mu_raw) else 0.0
            denom = max(0.05, max(loc_bg, mu_bg))
            snr = w_s / denom
            if snr > max_snr:
                max_snr = snr
        out[3] = np.float32(math.log1p(max(0.0, max_snr)))

    return out


def partition_loci_sweepline(
    candidates: Sequence[Dict[str, Any]],
) -> Tuple[List[int], List[List[int]]]:
    """Deterministically group candidates into connected overlapping `(chrom, strand, [start, end))` loci.

    Returns `(locus_id_per_cand, groups)` where `groups[lid]` lists candidate indices in `candidates`.
    """
    n = len(candidates)
    if n == 0:
        return [], []

    by_cs: Dict[Tuple[str, str], List[int]] = {}
    for idx, c in enumerate(candidates):
        by_cs.setdefault((str(c["chrom"]), str(c["strand"])), []).append(idx)

    raw_groups: List[Tuple[Tuple[str, str, int, int], List[int]]] = []
    for (chrom, strand), idxs in sorted(by_cs.items()):
        idxs_sorted = sorted(
            idxs,
            key=lambda i: (
                int(candidates[i]["start"]),
                int(candidates[i]["end"]),
                tuple(tuple(ex) for ex in candidates[i]["exons"]),
                i,
            ),
        )
        cur_group: List[int] = []
        cur_start = 0
        cur_end = -1
        for i in idxs_sorted:
            cs = int(candidates[i]["start"])
            ce = max(cs + 1, int(candidates[i]["end"]))
            if not cur_group:
                cur_group = [i]
                cur_start = cs
                cur_end = ce
            elif cs < cur_end:
                cur_group.append(i)
                if ce > cur_end:
                    cur_end = ce
            else:
                raw_groups.append(((chrom, strand, cur_start, cur_end), cur_group))
                cur_group = [i]
                cur_start = cs
                cur_end = ce
        if cur_group:
            raw_groups.append(((chrom, strand, cur_start, cur_end), cur_group))

    raw_groups.sort(key=lambda item: item[0])
    locus_ids = [0] * n
    groups: List[List[int]] = []
    for lid, (_key, grp) in enumerate(raw_groups):
        groups.append(grp)
        for idx in grp:
            locus_ids[idx] = lid
    return locus_ids, groups


def is_contiguous_intron_subchain(
    short_introns: Sequence[Tuple[int, int]],
    long_introns: Sequence[Tuple[int, int]],
) -> bool:
    """Return True iff `short_introns` is a strict contiguous slice of `long_introns`."""
    ls = len(short_introns)
    ll = len(long_introns)
    if ls == 0 or ls >= ll:
        return False
    for off in range(ll - ls + 1):
        match = True
        for j in range(ls):
            if (
                int(long_introns[off + j][0]) != int(short_introns[j][0])
                or int(long_introns[off + j][1]) != int(short_introns[j][1])
            ):
                match = False
                break
        if match:
            return True
    return False


def populate_locus_relative_features(
    locus_items: Sequence[Dict[str, Any]],
) -> None:
    """Populate `global_feats[22..28]` in-place for all candidates sharing a locus.

    Pure function of `g[0..21]` and candidate `exons` / `introns` (zero external inputs).
    Each item in `locus_items` must contain `"global_feats"` (len 29) and `"exons"`.
    """
    m = len(locus_items)
    if m == 0:
        return

    exons_list: List[List[Tuple[int, int]]] = []
    introns_list: List[List[Tuple[int, int]]] = []
    tpm_vals: List[float] = []
    cov_vals: List[float] = []
    abs_dmdl_vals: List[float] = []

    for item in locus_items:
        gf = item["global_feats"]
        ex = [(int(s), int(e)) for s, e in item["exons"]]
        exons_list.append(ex)
        intr = item.get("introns")
        if intr is None:
            intr = [(ex[i][1], ex[i + 1][0]) for i in range(max(0, len(ex) - 1))]
        else:
            intr = [(int(s), int(e)) for s, e in intr]
        introns_list.append(intr)

        k_i = max(1, len(ex))
        g0 = max(0.0, float(gf[0])) if math.isfinite(float(gf[0])) else 0.0
        g4 = max(0.0, float(gf[4])) if math.isfinite(float(gf[4])) else 0.0
        g6 = max(0.0, float(gf[6])) if math.isfinite(float(gf[6])) else 0.0
        tpm_vals.append(math.expm1(g0))
        cov_vals.append(math.expm1(g4))
        abs_dmdl_vals.append(math.sinh(g6) * float(k_i))

    # Deterministic descending rank maximizing (max_sample_tpm, cov_proxy, -abs_delta_mdl, -pos)
    order = sorted(
        range(m),
        key=lambda i: (tpm_vals[i], cov_vals[i], -abs_dmdl_vals[i], -i),
        reverse=True,
    )
    rank_of = [0] * m
    for r, idx in enumerate(order):
        rank_of[idx] = r

    top_idx = order[0]
    top_g0 = float(locus_items[top_idx]["global_feats"][0])
    top_introns = introns_list[top_idx]
    top_intron_set = set(top_introns)
    max_cov = max(cov_vals) if cov_vals else 0.0
    cov_denom = max(1e-3, max_cov)
    rank_denom = float(max(1, m - 1))
    log_m = math.log1p(float(m))

    for i in range(m):
        gf = locus_items[i]["global_feats"]
        if gf.shape[0] < PATH_GLOBAL_LOCUS_DIM:
            raise ValueError(f"Expected global_feats dim >= {PATH_GLOBAL_LOCUS_DIM}, got {gf.shape}")
        cov_i = cov_vals[i]
        introns_i = introns_list[i]
        exons_i = exons_list[i]

        # g[22]: relative log1p(TPM) vs top locus candidate
        gf[22] = float(gf[0]) - top_g0
        # g[23]: coverage ratio relative to locus max
        gf[23] = cov_i / cov_denom

        # g[24]: intron Jaccard with top locus candidate
        if len(introns_i) == 0 and len(top_introns) == 0:
            jacc = 1.0
        elif len(introns_i) == 0 or len(top_introns) == 0:
            jacc = 0.0
        else:
            set_i = set(introns_i)
            inter = len(set_i & top_intron_set)
            union = len(set_i | top_intron_set)
            jacc = float(inter) / float(max(1, union))
        gf[24] = jacc

        # g[25]: strict subchain of higher-coverage (>=1.5x) sibling
        # g[26]: strict superchain of higher-coverage (>=1.5x) sibling
        is_sub = 0.0
        is_sup = 0.0
        thresh = 1.5 * cov_i
        has_strong_bounds_i = float(gf[9]) >= 0.40 and float(gf[10]) >= 0.40
        for j in range(m):
            if j == i or cov_vals[j] < thresh or cov_vals[j] <= 0.0:
                continue
            introns_j = introns_list[j]
            if len(introns_i) == 0 and len(introns_j) > 0 and exons_i:
                es0, ee0 = exons_i[0][0], exons_i[-1][1]
                overlapped = [
                    (je_s, je_e)
                    for je_s, je_e in exons_list[j]
                    if je_s < ee0 and es0 < je_e
                ]
                if overlapped:
                    distinct_endpoints_with_bounds = has_strong_bounds_i and all(
                        es0 + 50 <= je_s and ee0 >= je_e + 50
                        for je_s, je_e in overlapped
                    )
                    if not distinct_endpoints_with_bounds:
                        is_sub = 1.0
            elif is_contiguous_intron_subchain(introns_i, introns_j):
                is_sub = 1.0
            if is_contiguous_intron_subchain(introns_j, introns_i):
                is_sup = 1.0
            if is_sub > 0.5 and is_sup > 0.5:
                break
        gf[25] = is_sub
        gf[26] = is_sup

        # g[27]: normalized rank in locus (0.0 = top)
        gf[27] = float(rank_of[i]) / rank_denom
        # g[28]: log1p(num_cands_in_locus)
        gf[28] = log_m

    if any(len(item["global_feats"]) >= 46 for item in locus_items):
        host_rt = compute_se_host_intron_readthrough_frac(locus_items)
        for i, item in enumerate(locus_items):
            gf = item["global_feats"]
            if len(gf) >= 46:
                gf[45] = float(host_rt[i])


def compute_snv_phasing_features(
    *,
    snv_phased_bubbles: int = 0,
    total_bubbles: int = 0,
    snv_haplotype_support: float = 0.0,
) -> np.ndarray:
    """Exact mirror of `src/score/features.rs::compute_snv_phasing_features` (`g[40..42]`)."""
    tb = int(total_bubbles)
    frac = max(0.0, min(1.0, float(snv_phased_bubbles) / float(tb))) if tb > 0 else 0.0
    sup = float(snv_haplotype_support)
    log_sup = math.log1p(max(0.0, sup)) if math.isfinite(sup) else 0.0
    return np.array([frac, log_sup], dtype=np.float32)


def compute_locus_pair_relations(
    exons_list: Sequence[Sequence[Tuple[int, int]]],
    g4_vals: Sequence[float],
) -> np.ndarray:
    """Compute exact `[M, M, 4]` float32 pairwise structural relation tensor matching
    `src/score/features.rs::compute_locus_pair_relations` bit-for-bit.

    Channels for `(i, j)`:
      0: `overlap_jaccard` (1.0 if i==j; intron Jaccard if both ME; bp Jaccard if both SE; else 0.0)
      1: `is_subchain_of_j` (1.0 if i!=j and contiguous intron subchain or SE overlapping any exon of ME j)
      2: `is_superchain_of_j` (1.0 if i!=j and contiguous intron superchain or ME with exon overlapping SE j)
      3: `rel_log_cov_diff` = clamp((g4[i] - g4[j]) / 5.0, -1.0, 1.0) (0.0 if i==j)
    """
    m = len(exons_list)
    if m == 0:
        return np.zeros((0, 0, PAIR_REL_DIM), dtype=np.float32)

    clean_exons: List[List[Tuple[int, int]]] = []
    introns_list: List[List[Tuple[int, int]]] = []
    intron_sets: List[set[Tuple[int, int]]] = []
    g4_clean: List[float] = []

    for i in range(m):
        raw_ex = exons_list[i]
        ex = [(int(s), int(e)) for s, e in raw_ex if int(e) > int(s)]
        clean_exons.append(ex)
        intr = [(ex[t][1], ex[t + 1][0]) for t in range(max(0, len(ex) - 1))]
        introns_list.append(intr)
        intron_sets.append(set(intr))
        v4 = float(g4_vals[i]) if i < len(g4_vals) else 0.0
        g4_clean.append(v4 if math.isfinite(v4) else 0.0)

    out = np.zeros((m, m, PAIR_REL_DIM), dtype=np.float32)
    for i in range(m):
        ex_i = clean_exons[i]
        intr_i = introns_list[i]
        set_i = intron_sets[i]
        g4_i = g4_clean[i]

        for j in range(m):
            if i == j:
                out[i, j, 0] = 1.0
                continue

            ex_j = clean_exons[j]
            intr_j = introns_list[j]
            set_j = intron_sets[j]

            # rel[0]: overlap_jaccard
            if intr_i and intr_j:
                inter = len(set_i & set_j)
                union = max(1, len(set_i | set_j))
                rel0 = float(inter) / float(union)
            elif (not intr_i) and (not intr_j) and ex_i and ex_j:
                si, ei = ex_i[0][0], ex_i[-1][1]
                sj, ej = ex_j[0][0], ex_j[-1][1]
                ov_bp = max(0, min(ei, ej) - max(si, sj))
                if ov_bp == 0:
                    rel0 = 0.0
                else:
                    len_i = max(0, ei - si)
                    len_j = max(0, ej - sj)
                    union_bp = max(1, len_i + len_j - ov_bp)
                    rel0 = max(0.0, min(1.0, float(ov_bp) / float(union_bp)))
            else:
                rel0 = 0.0

            # rel[1]: is_subchain_of_j
            if intr_i and intr_j:
                rel1 = 1.0 if is_contiguous_intron_subchain(intr_i, intr_j) else 0.0
            elif (not intr_i) and intr_j and ex_i:
                es0, ee0 = ex_i[0][0], ex_i[-1][1]
                rel1 = 1.0 if any(js < ee0 and es0 < je for js, je in ex_j) else 0.0
            else:
                rel1 = 0.0

            # rel[2]: is_superchain_of_j
            if intr_j and intr_i:
                rel2 = 1.0 if is_contiguous_intron_subchain(intr_j, intr_i) else 0.0
            elif intr_i and (not intr_j) and ex_j:
                js0, je0 = ex_j[0][0], ex_j[-1][1]
                rel2 = 1.0 if any(is_ < je0 and js0 < ie for is_, ie in ex_i) else 0.0
            else:
                rel2 = 0.0

            # rel[3]: rel_log_cov_diff
            rel3 = max(-1.0, min(1.0, (g4_i - g4_clean[j]) / 5.0))

            out[i, j, 0] = np.float32(rel0)
            out[i, j, 1] = np.float32(rel1)
            out[i, j, 2] = np.float32(rel2)
            out[i, j, 3] = np.float32(rel3)

    return out


# ---------------------------------------------------------------------------
# Track 4 Stage 2 SE-Specificity Features (`g[42..46]` in extended 48-dim schema)
# Exact mirrors of `src/score/features.rs`:
#   - `fasta_pas_vs_atract_contrast`
#   - `compute_se_host_intron_readthrough_frac`
#   - `compute_se_specificity_features`
# ---------------------------------------------------------------------------


def fasta_pas_vs_atract_contrast(
    seq_provider: Optional[Any],
    chrom: str,
    start: int,
    end: int,
    strand: str,
) -> float:
    """Exact mirror of `src/score/features.rs::fasta_pas_vs_atract_contrast` (`g[43]`)."""
    if seq_provider is None or strand not in ("+", "-", "Plus", "Minus"):
        return 0.0
    pas_lo = fasta_polya_logodds(seq_provider, chrom, int(start), int(end), strand)
    pas_norm = max(0.0, min(1.0, float(pas_lo) / 2.5))

    is_plus = strand in ("+", "Plus")
    if is_plus:
        ws = int(end)
        we = int(end) + 25
        raw = seq_provider(chrom, ws, we)
        sense_seq = raw.upper() if raw else ""
    else:
        ws = max(0, int(start) - 25)
        we = int(start)
        if we <= ws:
            sense_seq = ""
        else:
            raw = seq_provider(chrom, ws, we)
            sense_seq = raw.upper().translate(_COMPLEMENT)[::-1] if raw else ""

    if not sense_seq:
        down_a_frac = 0.0
    elif len(sense_seq) < 12:
        down_a_frac = float(sense_seq.count("A")) / float(len(sense_seq))
    else:
        max_a = 0
        for off in range(len(sense_seq) - 11):
            a_cnt = sense_seq[off : off + 12].count("A")
            if a_cnt > max_a:
                max_a = a_cnt
        down_a_frac = float(max_a) / 12.0

    return float(np.float32(max(-1.0, min(1.0, pas_norm - down_a_frac))))


def compute_se_host_intron_readthrough_frac(
    locus_items: Sequence[Dict[str, Any]],
) -> np.ndarray:
    """Exact mirror of `src/score/features.rs::compute_se_host_intron_readthrough_frac` (`g[45]`).

    Each item in `locus_items` must contain `"exons"` and `"global_feats"` (len >= 5),
    and optionally `"introns"` and `"strand"`.
    """
    m = len(locus_items)
    out = np.zeros(m, dtype=np.float32)
    if m == 0:
        return out

    exons_list: List[List[Tuple[int, int]]] = []
    introns_list: List[List[Tuple[int, int]]] = []
    cov_vals: List[float] = []
    strands: List[str] = []

    for item in locus_items:
        ex = [(int(s), int(e)) for s, e in item["exons"]]
        exons_list.append(ex)
        intr = item.get("introns")
        if intr is None or (len(intr) == 0 and len(ex) >= 2):
            intr_clean = [(ex[t][1], ex[t + 1][0]) for t in range(max(0, len(ex) - 1))]
        else:
            intr_clean = [(int(s), int(e)) for s, e in intr]
        introns_list.append(intr_clean)

        g4 = float(item["global_feats"][4])
        g4_clean = max(0.0, g4) if math.isfinite(g4) else 0.0
        cov_vals.append(math.expm1(g4_clean))
        strands.append(str(item.get("strand", "+")))

    for i in range(m):
        if len(exons_list[i]) != 1:
            continue
        cs, ce = exons_list[i][0]
        clen = max(1, ce - cs)
        max_host_cov = 0.0
        for j in range(m):
            if j == i or not introns_list[j]:
                continue
            if strands[j] != strands[i]:
                continue
            covered_80pct = any(
                max(0, min(a, ce) - max(d, cs)) * 5 >= clen * 4
                for d, a in introns_list[j]
            )
            if covered_80pct and cov_vals[j] > max_host_cov:
                max_host_cov = cov_vals[j]
        if max_host_cov > 0.0:
            val = max_host_cov / (max_host_cov + cov_vals[i] + 1e-6)
            out[i] = np.float32(max(0.0, min(1.0, val)))

    return out


def compute_se_specificity_features(
    *,
    chrom: str,
    start: int,
    end: int,
    strand: str,
    num_exons: int,
    weights_per_sample: Sequence[float],
    present_prob_per_sample: Sequence[float],
    rna_norms: Sequence[float],
    polya_clip_3p_per_sample: Optional[Sequence[float]] = None,
    upstream_5p_cov_per_sample: Optional[Sequence[float]] = None,
    first100_5p_cov_per_sample: Optional[Sequence[float]] = None,
    seq_provider: Optional[Any] = None,
    host_intron_readthrough_frac: float = 0.0,
) -> np.ndarray:
    """Exact mirror of `src/score/features.rs::compute_se_specificity_features` (`g[42..46]`).

    Returns float32 `[4]`:
      `[polya_clip_density_3p, pas_vs_atract_contrast, cov_rise_steepness_5p, host_intron_readthrough_frac]`.
    """
    n_rna = len(rna_norms)
    prob_active = [
        s for s in range(n_rna) if s < len(present_prob_per_sample) and float(present_prob_per_sample[s]) >= 0.5
    ]
    if prob_active:
        active = prob_active
    else:
        pos_w = [
            s for s in range(n_rna) if s < len(weights_per_sample) and float(weights_per_sample[s]) > 0.0
        ]
        active = pos_w if pos_w else list(range(n_rna))

    # g[42]: polya_clip_density_3p
    if strand not in ("+", "-", "Plus", "Minus") or not active or polya_clip_3p_per_sample is None:
        g42 = 0.0
    else:
        clip_sum = 0.0
        cov_sum = 0.0
        for s in active:
            if s < len(polya_clip_3p_per_sample):
                cs = float(polya_clip_3p_per_sample[s])
                if math.isfinite(cs) and cs > 0.0:
                    clip_sum += cs
            if s < len(weights_per_sample):
                ws = float(weights_per_sample[s])
                if math.isfinite(ws) and ws > 0.0:
                    cov_sum += ws
        g42 = max(0.0, min(4.0, math.log1p(clip_sum / max(cov_sum, 1.0))))

    # g[43]: pas_vs_atract_contrast
    g43 = fasta_pas_vs_atract_contrast(seq_provider, chrom, start, end, strand)

    # g[44]: cov_rise_steepness_5p
    if not active or upstream_5p_cov_per_sample is None or first100_5p_cov_per_sample is None:
        g44 = 0.0
    else:
        m = float(len(active))
        up_sum = 0.0
        in_sum = 0.0
        for s in active:
            norm_s = max(1.0, float(rna_norms[s]))
            if s < len(upstream_5p_cov_per_sample):
                u = float(upstream_5p_cov_per_sample[s])
                if math.isfinite(u) and u > 0.0:
                    up_sum += u / norm_s
            if s < len(first100_5p_cov_per_sample):
                v = float(first100_5p_cov_per_sample[s])
                if math.isfinite(v) and v > 0.0:
                    in_sum += v / norm_s
        up_cov = up_sum / m
        in_cov = in_sum / m
        g44 = max(-6.0, min(6.0, math.log((in_cov + CONTRAST_EPS) / (up_cov + CONTRAST_EPS))))

    # g[45]: host_intron_readthrough_frac
    if num_exons == 1 and math.isfinite(float(host_intron_readthrough_frac)):
        g45 = max(0.0, min(1.0, float(host_intron_readthrough_frac)))
    else:
        g45 = 0.0

    return np.array([g42, g43, g44, g45], dtype=np.float32)
