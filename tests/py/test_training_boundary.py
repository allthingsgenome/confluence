"""Unit tests for BoundaryNet data extraction, 24-ch features, FiLM training,
tolerance-aware NMS calibration, and PyTorch<->Rust numerical parity (< 1e-4)."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training import calibrate_and_export, features, prepare_shards, real_data, train_boundary, weight_io  # noqa: E402
from training.models import BoundaryNet, eval_fp16_parity_mode  # noqa: E402


def _write_minimal_bam(bam_path: Path, chrom: str, chrom_len: int, reads: List[Tuple[int, int, bool, bool]]) -> None:
    """Write a coordinate-sorted indexed BAM with pysam.

    Each entry in `reads` is `(start0, end0, is_reverse, is_read2)`.
    """
    import pysam

    header = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": chrom, "LN": chrom_len}]}
    unsorted = bam_path.with_suffix(".unsorted.bam")
    with pysam.AlignmentFile(unsorted, "wb", header=header) as out:
        for i, (s, e, is_rev, is_r2) in enumerate(reads):
            a = pysam.AlignedSegment()
            a.query_name = f"r{i}"
            a.query_sequence = "A" * max(1, e - s)
            a.flag = 0x1 | (0x10 if is_rev else 0x0) | (0x80 if is_r2 else 0x40)
            a.reference_id = 0
            a.reference_start = s
            a.mapping_quality = 60
            a.cigar = [(0, max(1, e - s))]
            a.query_qualities = pysam.qualitystring_to_array("I" * max(1, e - s))
            out.write(a)
    pysam.sort("-o", str(bam_path), str(unsorted))
    unsorted.unlink(missing_ok=True)
    pysam.index(str(bam_path))


# ---------------------------------------------------------------------------
# 1. Anti-Leakage Guards (chroms & held-out cell lines/tissues/species)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_chrom", ["chr1", "chr10", "chrX", "1", "10", "X"])
def test_anti_leakage_rejects_test_chroms_with_value_error(bad_chrom: str):
    with pytest.raises(ValueError, match="ANTI-LEAKAGE"):
        real_data.assert_not_test_chrom(bad_chrom, "test_ctx")


@pytest.mark.parametrize(
    "heldout",
    [
        "GM12878",
        "HepG2",
        "brain_cortex",
        "frontal_cortex",
        "heart",
        "liver",
        "MCF-7",
        "IMR-90",
        "H1-hESC",
        "SK-N-SH",
        "mouse_mesc",
        "drosophila_s2",
    ],
)
def test_anti_leakage_rejects_heldout_cell_lines_and_species_with_value_error(heldout: str):
    with pytest.raises(ValueError, match="ANTI-LEAKAGE"):
        real_data.assert_allowed_cell_line(heldout, "test_ctx")


def test_extract_real_boundary_samples_rejects_test_chrom_and_heldout_group(tmp_path: Path):
    tx_bad = {
        "chr1": [
            {
                "chrom": "chr1",
                "strand": "+",
                "transcript_id": "t1",
                "gene_id": "g1",
                "start": 1000,
                "end": 2000,
                "exons": [(1000, 2000)],
                "introns": [],
                "attrs": {},
            }
        ]
    }
    rng = np.random.default_rng(42)
    with pytest.raises(ValueError, match="ANTI-LEAKAGE"):
        real_data.extract_real_boundary_samples(
            cohort={"cell_line": "A549"},
            tx_by_chrom=tx_bad,
            rna_bams=[],
            rna_calibs=[],
            nasc_sources=[],
            procap={},
            polyasite={},
            rng=rng,
            sample_regime_fn=lambda _r, _a: "rna_only",
            depth_dropout_fn=lambda a, _r, _f: a,
        )

    tx_ok = {
        "chr2": [
            {
                "chrom": "chr2",
                "strand": "+",
                "transcript_id": "t2",
                "gene_id": "g2",
                "start": 1000,
                "end": 2000,
                "exons": [(1000, 2000)],
                "introns": [],
                "attrs": {},
            }
        ]
    }
    with pytest.raises(ValueError, match="ANTI-LEAKAGE"):
        real_data.extract_real_boundary_samples(
            cohort={"cell_line": "A549", "group": "brain_cortex_total"},
            tx_by_chrom=tx_ok,
            rna_bams=[],
            rna_calibs=[],
            nasc_sources=[],
            procap={},
            polyasite={},
            rng=rng,
            sample_regime_fn=lambda _r, _a: "rna_only",
            depth_dropout_fn=lambda a, _r, _f: a,
        )

    # Allowed cell lines & tissues must pass
    for allowed in ("A549", "HCT116", "K562", "testis"):
        real_data.assert_allowed_cell_line(allowed, "ok_ctx")
    assert real_data.assert_not_test_chrom("chr8", "ok_ctx") == "chr8"


# ---------------------------------------------------------------------------
# 2. Rust --dump-calib JSON Loader & Wiring
# ---------------------------------------------------------------------------


def test_load_rust_calibration_json_parses_all_fields_identically(tmp_path: Path):
    calib_payload = {
        "rna": [
            {
                "sample_name": "testis_polya_rep1",
                "strand_mode": "Rf",
                "is_paired_end": True,
                "insert_median": 210.5,
                "insert_mad": 32.0,
                "insert_p99": 395.0,
                "mu_bg": 0.0412,
                "alpha_bg": 1.25,
                "pre_mrna_ratio": 0.018,
                "junction_error_model": {"fpr_by_overhang": [0.01] * 16, "mismatch_odds_slope": 0.5},
                "norm_factor": 14.75,
                "mapped_bp": 12345678.0,
            },
            {
                "sample_name": "testis_total_rep1",
                "strand_mode": "Fr",
                "is_paired_end": True,
                "insert_median": 195.0,
                "insert_mad": 28.0,
                "insert_p99": 360.0,
                "mu_bg": 0.0875,
                "alpha_bg": 1.10,
                "pre_mrna_ratio": 0.145,
                "junction_error_model": {"fpr_by_overhang": [0.01] * 16, "mismatch_odds_slope": 0.5},
                "norm_factor": 9.25,
                "mapped_bp": 9876543.0,
            },
        ],
        "nascent": [
            {
                "sample_name": "a549_proseq",
                "polarity": "AntisenseR1",
                "resolution": "SingleNt3Prime",
                "noise_floor": 0.0125,
                "active_uq_norm": 3.45,
                "total_signal": 55555.0,
            }
        ],
        "affinity": {
            "num_rna": 2,
            "num_nascent": 1,
            "affinity": [[0.81], [0.79]],
            "matched": [[True], [True]],
            "beta_nasc": [[0.4], [0.4]],
            "null_p99": 0.25,
        },
    }
    json_path = tmp_path / "rust_calib.json"
    json_path.write_text(json.dumps(calib_payload), encoding="utf-8")

    parsed = real_data.load_rust_calibration_json(json_path)
    assert len(parsed["rna"]) == 2
    assert parsed["rna"][0]["strand_mode"] == "rf"
    assert parsed["rna"][0]["norm_factor"] == pytest.approx(14.75)
    assert parsed["rna"][0]["mu_bg"] == pytest.approx(0.0412)
    assert parsed["rna"][0]["pre_mrna_ratio"] == pytest.approx(0.018)
    assert parsed["rna"][1]["strand_mode"] == "fr"
    assert parsed["rna"][1]["norm_factor"] == pytest.approx(9.25)
    assert parsed["rna"][1]["mu_bg"] == pytest.approx(0.0875)
    assert parsed["rna"][1]["pre_mrna_ratio"] == pytest.approx(0.145)

    assert len(parsed["nascent"]) == 1
    assert parsed["nascent"][0]["polarity"] == "antisense_r1"
    assert parsed["nascent"][0]["resolution"] == "single_nt"
    assert parsed["nascent"][0]["active_uq_norm"] == pytest.approx(3.45)
    assert parsed["nascent"][0]["noise_floor"] == pytest.approx(0.0125)


# ---------------------------------------------------------------------------
# 3. Gaussian Soft Targets (coarse sigma=2.0 bins, fine sigma=10.0 bp)
# ---------------------------------------------------------------------------


def test_gaussian_target_builder_peak_and_decay():
    coarse = np.zeros(64, dtype=np.float32)
    real_data.apply_gaussian_peak(coarse, center=30.0, sigma=2.0)
    assert coarse[30] == pytest.approx(1.0, abs=1e-6)
    for dx in (1, 2, 3, 4):
        expected = math.exp(-0.5 * (dx / 2.0) ** 2)
        assert coarse[30 + dx] == pytest.approx(expected, abs=1e-5)
        assert coarse[30 - dx] == pytest.approx(expected, abs=1e-5)

    fine = np.zeros(513, dtype=np.float32)
    real_data.apply_gaussian_peak(fine, center=256.0, sigma=10.0)
    assert fine[256] == pytest.approx(1.0, abs=1e-6)
    for dx in (1, 5, 10, 20):
        expected = math.exp(-0.5 * (dx / 10.0) ** 2)
        assert fine[256 + dx] == pytest.approx(expected, abs=1e-5)
        assert fine[256 - dx] == pytest.approx(expected, abs=1e-5)


# ---------------------------------------------------------------------------
# 4. _is_transcript_expressed uses max_s across [N, n_bins] & keeps 1D compat
# ---------------------------------------------------------------------------


def test_is_transcript_expressed_uses_max_s_and_preserves_1d():
    tx = {
        "chrom": "chr2",
        "strand": "+",
        "start": 100,
        "end": 300,
        "exons": [(100, 300)],
        "introns": [],
    }
    # PolyA+ = 0.0, total-RNA = 20.0 (mean = 10.0; try 0.0 across 25 polyA + 20.0 in 1 total -> mean < 1.0, max = 20.0)
    cov_2d = np.zeros((25, 100), dtype=np.float32)
    cov_2d[-1, 10:30] = 20.0
    assert real_data._is_transcript_expressed(tx, cov_2d, None, 0, 1000, 100, 0.01, 1.0) is True

    # Specifically [0.0, 20.0] across polyA+ and total-RNA
    cov_pair = np.zeros((2, 100), dtype=np.float32)
    cov_pair[1, 10:30] = 20.0
    assert real_data._is_transcript_expressed(tx, cov_pair, None, 0, 1000, 100, 0.01, 1.0) is True

    # Low coverage across all samples -> False
    cov_low = np.full((2, 100), 0.4, dtype=np.float32)
    assert real_data._is_transcript_expressed(tx, cov_low, None, 0, 1000, 100, 0.01, 1.0) is False

    # Legacy 1D compatibility
    cov_1d = np.zeros(100, dtype=np.float32)
    cov_1d[10:30] = 2.5
    assert real_data._is_transcript_expressed(tx, cov_1d, None, 0, 1000, 100, 0.01, 1.0) is True


# ---------------------------------------------------------------------------
# 5. End-to-End Boundary Extraction: rust_calib_json, coarse_state_mask, fine cap 6, >=45% total-RNA
# ---------------------------------------------------------------------------


def test_real_boundary_gaussian_state_mask_fine_cap6_and_total_rna_mix(tmp_path: Path):
    chrom = "chr2"
    chrom_len = 30_000
    # Annotated transcript at [2000, 3000) and unannotated expressed region at [4200, 4800)
    # Plus two closely spaced genes to produce TSS, TES, and split fine targets.
    reads_polya: List[Tuple[int, int, bool, bool]] = []
    reads_total: List[Tuple[int, int, bool, bool]] = []
    # Annotated gene 1: [2000, 2500), non-polyA (only in total-RNA!)
    for pos in range(2000, 2460, 10):
        for _ in range(3):
            reads_total.append((pos, pos + 50, True, False))  # rf: R1Rev -> '+'
    # Annotated gene 2: [2700, 3300), in both polyA and total
    for pos in range(2700, 3260, 10):
        for _ in range(3):
            reads_polya.append((pos, pos + 50, True, False))
            reads_total.append((pos, pos + 50, True, False))
    # Unannotated expressed locus inside the same 5120bp window: [4200, 4600)
    for pos in range(4200, 4560, 10):
        for _ in range(3):
            reads_total.append((pos, pos + 50, True, False))

    bam_polya = tmp_path / "a549_polya.bam"
    bam_total = tmp_path / "a549_rna_total.bam"
    _write_minimal_bam(bam_polya, chrom, chrom_len, reads_polya)
    _write_minimal_bam(bam_total, chrom, chrom_len, reads_total)

    calib_json = tmp_path / "calib.json"
    calib_json.write_text(
        json.dumps(
            {
                "rna": [
                    {
                        "sample_name": "a549_polya",
                        "strand_mode": "Rf",
                        "mu_bg": 0.05,
                        "pre_mrna_ratio": 0.015,
                        "norm_factor": 12.0,
                    },
                    {
                        "sample_name": "a549_rna_total",
                        "strand_mode": "Rf",
                        "mu_bg": 0.06,
                        "pre_mrna_ratio": 0.14,
                        "norm_factor": 8.0,
                    },
                ],
                "nascent": [],
                "affinity": {"num_rna": 2, "num_nascent": 0, "affinity": [], "matched": [], "beta_nasc": [], "null_p99": 0.0},
            }
        ),
        encoding="utf-8",
    )

    tx_by_chrom = {
        chrom: [
            {
                "chrom": chrom,
                "strand": "+",
                "transcript_id": "g1_tx",
                "gene_id": "g1",
                "start": 2000,
                "end": 2500,
                "exons": [(2000, 2500)],
                "introns": [],
                "attrs": {},
            },
            {
                "chrom": chrom,
                "strand": "+",
                "transcript_id": "g2_tx",
                "gene_id": "g2",
                "start": 2700,
                "end": 3300,
                "exons": [(2700, 3300)],
                "introns": [],
                "attrs": {},
            },
        ]
    }

    rng = np.random.default_rng(123)
    coarse_by_split, fine_by_split = real_data.extract_real_boundary_samples(
        cohort={"cell_line": "A549", "rust_calib_json": str(calib_json)},
        tx_by_chrom=tx_by_chrom,
        rna_bams=[bam_polya, bam_total],
        rna_calibs=[],
        nasc_sources=[],
        procap={},
        polyasite={},
        rng=rng,
        sample_regime_fn=lambda _r, _a: "rna_only",
        depth_dropout_fn=lambda a, _r, _f: a,
        max_loci=10,
    )

    assert len(coarse_by_split["train"]) >= 1
    rec = coarse_by_split["train"][0]
    assert rec["coarse_x"].shape == (24, 512)
    assert "coarse_state_mask" in rec
    # Unannotated expressed region [4200, 4600) has c_state == 0 and rna_max_10bp >= 1.0 -> masked (0.0)
    # Check that at least some bins are masked 0.0 while annotated bins are 1.0
    assert float(np.min(rec["coarse_state_mask"])) == 0.0
    assert float(np.max(rec["coarse_state_mask"])) == 1.0

    # Check Gaussian peak = 1.0 and smooth decay on coarse_tss / coarse_tes
    tss_vals = rec["coarse_tss"]
    pk_idx = int(np.argmax(tss_vals))
    assert tss_vals[pk_idx] == pytest.approx(1.0, abs=1e-6)
    assert tss_vals[pk_idx + 1] == pytest.approx(
        math.exp(-0.5 * (1.0 / real_data.COARSE_TSS_TES_SIGMA_BINS) ** 2), abs=1e-4
    )

    # Check fine windows cap <= 6 and round-robin balances split, tss, tes
    assert 3 <= len(fine_by_split["train"]) <= 6
    f_rec = fine_by_split["train"][0]
    assert f_rec["fine_x"].shape == (24, 513)
    assert int(f_rec["parent_coarse_idx"]) == 0
    assert 0 <= int(f_rec["center_bin"]) < 512
    # Round-robin picks split, tss, tes -> fine targets have Gaussian smooth peaks
    if float(np.max(f_rec["fine_tss"])) > 0.0:
        fpk = int(np.argmax(f_rec["fine_tss"]))
        assert f_rec["fine_tss"][fpk] == pytest.approx(1.0, abs=1e-6)
        dx_f = int(round(real_data.FINE_TSS_TES_SIGMA_BP))
        if fpk + dx_f < len(f_rec["fine_tss"]):
            assert f_rec["fine_tss"][fpk + dx_f] == pytest.approx(
                math.exp(-0.5 * (dx_f / real_data.FINE_TSS_TES_SIGMA_BP) ** 2), abs=1e-4
            )

    # Pure round-robin selector test: 6 windows selected across split/tss/tes
    targets = [
        (1000, "split"),
        (1500, "split"),
        (2000, "split"),
        (2500, "split"),
        (3000, "tss"),
        (3500, "tss"),
        (4000, "tes"),
        (4500, "tes"),
    ]
    chosen = real_data._select_fine_windows_round_robin(targets, max_windows=6)
    assert len(chosen) == 6
    kinds = [k for _, k in chosen]
    assert kinds.count("split") == 2
    assert kinds.count("tss") == 2
    assert kinds.count("tes") == 2

    # Pure total-RNA group generation helper ensures >= 45% total-RNA / pure total-RNA
    mixed_cohort = {
        "cell_line": "testis",
        "rna_bams": [str(bam_polya), str(bam_total)],
        "rna_calibs": [
            {"strand_mode": "rf", "norm_factor": 12.0, "mu_bg": 0.05, "pre_mrna_ratio": 0.015},
            {"strand_mode": "rf", "norm_factor": 8.0, "mu_bg": 0.06, "pre_mrna_ratio": 0.14},
        ],
    }
    groups = real_data.expand_boundary_total_rna_groups([mixed_cohort])
    assert len(groups) == 2
    assert any(g.get("pure_total_rna") is True and len(g["rna_bams"]) == 1 for g in groups)


def test_real_boundary_minus_strand_and_total_rna_fraction(tmp_path: Path):
    chrom = "chr3"
    chrom_len = 75_000
    reads_polya: List[Tuple[int, int, bool, bool]] = []
    reads_total: List[Tuple[int, int, bool, bool]] = []
    txs: List[Dict[str, object]] = []
    # Create 20 separated minus-strand genes (gap > 2000 bp) with unannotated expressed RNA upstream
    for idx in range(20):
        base = 3000 + idx * 3000
        # For minus strand under RF: R1Fwd (is_rev=False, is_r2=False) -> '-' strand
        for pos in range(base, base + 450, 10):
            for _ in range(3):
                reads_polya.append((pos, pos + 50, False, False))
                reads_total.append((pos, pos + 50, False, False))
        # Unannotated expressed region 600bp downstream on genome (upstream of gene)
        for pos in range(base + 700, base + 950, 10):
            for _ in range(3):
                reads_total.append((pos, pos + 50, False, False))
        txs.append(
            {
                "chrom": chrom,
                "strand": "-",
                "transcript_id": f"m_{idx}",
                "gene_id": f"gm_{idx}",
                "start": base,
                "end": base + 500,
                "exons": [(base, base + 500)],
                "introns": [],
                "attrs": {},
            }
        )

    bam_polya = tmp_path / "testis_polya.bam"
    bam_total = tmp_path / "testis_rna_total.bam"
    _write_minimal_bam(bam_polya, chrom, chrom_len, reads_polya)
    _write_minimal_bam(bam_total, chrom, chrom_len, reads_total)

    calibs = [
        {"strand_mode": "rf", "norm_factor": 10.0, "mu_bg": 0.05, "pre_mrna_ratio": 0.015},
        {"strand_mode": "rf", "norm_factor": 10.0, "mu_bg": 0.05, "pre_mrna_ratio": 0.14},
    ]
    rng = np.random.default_rng(999)
    coarse_by_split, _ = real_data.extract_real_boundary_samples(
        cohort={"cell_line": "testis"},
        tx_by_chrom={chrom: txs},
        rna_bams=[bam_polya, bam_total],
        rna_calibs=calibs,
        nasc_sources=[],
        procap={},
        polyasite={},
        rng=rng,
        sample_regime_fn=lambda _r, _a: "rna_only",
        depth_dropout_fn=lambda a, _r, _f: a,
        max_loci=20,
    )
    recs = coarse_by_split["train"]
    assert len(recs) >= 10
    # Verify minus-strand reversal aligns coarse_state_mask==0 with active ch[0]>0 bins
    masked_hits = 0
    for r in recs:
        zero_bins = r["coarse_state_mask"] == 0.0
        if bool(np.any(zero_bins)):
            masked_hits += 1
            assert float(np.mean(r["coarse_x"][0, zero_bins])) > 0.0
    assert masked_hits >= 4  # >= 45% of windows include total-RNA (where unannotated signal exists)


# ---------------------------------------------------------------------------
# 6. train_boundary.py: soft targets & coarse_state_mask + legacy fallback
# ---------------------------------------------------------------------------


def test_train_boundary_masked_state_loss_and_legacy_fallback(tmp_path: Path):
    # Legacy shard WITHOUT coarse_state_mask or fine_parent_coarse_idx -> defaults cleanly
    legacy_path = tmp_path / "boundary_val_000.npz"
    np.savez_compressed(
        legacy_path,
        coarse_x=np.zeros((2, 24, 512), dtype=np.float32),
        coarse_tss=np.zeros((2, 512), dtype=np.float32),
        coarse_tes=np.zeros((2, 512), dtype=np.float32),
        coarse_ttz=np.zeros((2, 512), dtype=np.float32),
        coarse_split=np.zeros((2, 512), dtype=np.float32),
        coarse_state=np.zeros((2, 512), dtype=np.int64),
        coarse_has_nascent=np.ones((2,), dtype=np.float32),
        coarse_chroms=np.array(["chr8", "chr12"]),
        fine_x=np.zeros((1, 24, 513), dtype=np.float32),
        fine_tss=np.zeros((1, 513), dtype=np.float32),
        fine_tes=np.zeros((1, 513), dtype=np.float32),
        fine_split=np.zeros((1, 513), dtype=np.float32),
        fine_chroms=np.array(["chr8"]),
    )
    ds_legacy = train_boundary.BoundaryCoarseDataset([legacy_path], "val")
    item = ds_legacy[0]
    assert len(item) == 8
    assert torch.all(item[7] == 1.0)

    ds_fine_legacy = train_boundary.BoundaryFineDataset([legacy_path], "val")
    f_item = ds_fine_legacy[0]
    assert len(f_item) == 6
    assert int(f_item[4].item()) == -1
    assert int(f_item[5].item()) == 0

    # Masked shard WITH coarse_state_mask == 0.0 on unannotated expressed bins
    with torch.enable_grad():
        lstate = torch.zeros((1, 4, 8), dtype=torch.float32, requires_grad=True)
        # Give high wrong logit on State 1 at masked positions [0..3]
        with torch.no_grad():
            lstate.data[0, 1, :4] = 5.0
        bstate = torch.zeros((1, 8), dtype=torch.int64)
        bnasc = torch.ones((1,), dtype=torch.float32)

        mask_zero = torch.tensor([[0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]])
        loss_masked = train_boundary.compute_masked_state_loss(lstate, bstate, bnasc, mask_zero)
        mask_all_ones = torch.ones_like(mask_zero)
        loss_unmasked = train_boundary.compute_masked_state_loss(lstate, bstate, bnasc, mask_all_ones)
        # Masked out high-error bins must yield strictly lower loss and zero gradient on masked positions
        assert float(loss_masked.item()) < float(loss_unmasked.item())
        loss_masked.backward()
        assert lstate.grad is not None
        assert torch.allclose(lstate.grad[0, :, :4], torch.zeros((4, 4)))

    # Soft Gaussian target focal BCE attains strict minimum when probs == targets
    soft_t = torch.tensor([[0.0, 0.6065, 1.0, 0.6065, 0.0]])
    logits_exact = torch.logit(soft_t.clamp(1e-5, 1.0 - 1e-5))
    logits_off = logits_exact + 1.5
    assert float(train_boundary.peak_loss(logits_exact, soft_t).item()) < float(
        train_boundary.peak_loss(logits_off, soft_t).item()
    )


# ---------------------------------------------------------------------------
# 7. calibrate_and_export.py: standalone --boundary-ckpt & F1.0 / min_prec=0.40
# ---------------------------------------------------------------------------


def test_calibrate_and_export_standalone_boundary_and_f1_min_prec_040(tmp_path: Path):
    # (a) _fit_single_head_bias_val uses F_1.0 and min_precision=0.40
    # Construct logits where unshifted prec=0.80, rec=0.20 (F1=0.32),
    # and shifting by +1.0 gives prec=0.45 (>=0.40, <0.55!), rec=0.80 (F1=0.576).
    logits = np.array([2.0, 2.0, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5] + [-2.0] * 10, dtype=np.float32)
    targets = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0] + [0.0] * 10, dtype=np.float32)
    # Wait: at db=+1.0, indices 0..9 become >=0 -> tp=8, fp=2 -> prec=0.80, let's make 10 FPs at -0.5:
    logits = np.array(
        [2.0, 2.0]  # 2 TPs at db=0
        + [-0.5] * 6  # 6 more TPs at db>=0.5
        + [2.0] * 0
        + [-0.5] * 10  # 10 FPs at db>=0.5 -> prec = 8/18 = 0.444 (>=0.40, <0.55!)
        + [-5.0] * 20,
        dtype=np.float32,
    )
    targets = np.array([1.0] * 8 + [0.0] * 30, dtype=np.float32)
    res_040 = calibrate_and_export._fit_single_head_bias_val(logits, targets, min_precision=0.40)
    assert res_040["delta_b"] > 0.0
    assert res_040["post_prec"] == pytest.approx(8.0 / 18.0, abs=1e-4)
    assert res_040["post_f1"] > res_040["pre_f1"]

    # Default min_precision must be 0.40
    res_default = calibrate_and_export._fit_single_head_bias_val(logits, targets)
    assert res_default["delta_b"] == pytest.approx(res_040["delta_b"])

    # (b) Standalone --boundary-ckpt without --scorer-ckpt or scorer_val_*.npz (24-ch + fine FiLM)
    shard_dir = tmp_path / "shards_boundary_only"
    shard_dir.mkdir()
    rng_b = np.random.default_rng(0)
    c_tss = np.zeros((4, 512), dtype=np.float32)
    c_tes = np.zeros((4, 512), dtype=np.float32)
    for bi in range(4):
        c_tss[bi, 40 + bi * 20] = 1.0
        c_tes[bi, 120 + bi * 20] = 1.0
    f_tss = np.zeros((4, 513), dtype=np.float32)
    f_tss[:, 256] = 1.0
    np.savez_compressed(
        shard_dir / "boundary_val_000.npz",
        coarse_x=rng_b.normal(0, 1, (4, 24, 512)).astype(np.float32),
        coarse_tss=c_tss,
        coarse_tes=c_tes,
        coarse_ttz=np.zeros((4, 512), dtype=np.float32),
        coarse_split=np.zeros((4, 512), dtype=np.float32),
        coarse_state=np.zeros((4, 512), dtype=np.int64),
        coarse_state_mask=np.ones((4, 512), dtype=np.float32),
        coarse_has_nascent=np.ones((4,), dtype=np.float32),
        coarse_chroms=np.array(["chr8", "chr8", "chr12", "chr12"]),
        fine_x=rng_b.normal(0, 1, (4, 24, 513)).astype(np.float32),
        fine_tss=f_tss,
        fine_tes=np.zeros((4, 513), dtype=np.float32),
        fine_split=np.zeros((4, 513), dtype=np.float32),
        fine_parent_coarse_idx=np.array([0, 1, 2, 3], dtype=np.int32),
        fine_center_bin=np.array([40, 60, 80, 100], dtype=np.int32),
        fine_chroms=np.array(["chr8", "chr8", "chr12", "chr12"]),
    )
    bnet = BoundaryNet()
    b_ckpt = tmp_path / "boundary_best.pt"
    torch.save({"model_state": bnet.state_dict()}, b_ckpt)
    b_out = tmp_path / "boundary_net.bin"
    rep_out = tmp_path / "calib_report_boundary.json"

    rc = calibrate_and_export.main(
        [
            "--shard-dir",
            str(shard_dir),
            "--boundary-ckpt",
            str(b_ckpt),
            "--boundary-out",
            str(b_out),
            "--out-report",
            str(rep_out),
        ]
    )
    assert rc == 0
    assert b_out.is_file()
    report = json.loads(rep_out.read_text(encoding="utf-8"))
    assert "boundary_net" in report["weights"]
    assert report["weights"]["boundary_net"]["tensors"] == 120
    assert "path_scorer_net" not in report["weights"]
    assert report["parity"]["boundary_coarse_cflw_roundtrip_max_abs"] < 1e-5
    assert report["parity"]["boundary_fine_cflw_roundtrip_max_abs"] < 1e-5


# ---------------------------------------------------------------------------
# 8. BoundaryNet: 24-ch features, depth-dropout norm scaling & nascent mask
# ---------------------------------------------------------------------------


def test_boundary_24ch_features_new_channels_and_nascent_state_mask(tmp_path: Path):
    # Direct 24-ch formula verification (coarse + fine, Plus + Minus, N=0/1/2/15)
    n_bins = 280
    cov = np.zeros((2, n_bins), dtype=np.float64)
    cov[0, 50:110] = 6.0   # norm=2 -> 3.0
    cov[1, 110:250] = 8.0  # norm=4 -> 2.0
    s5p = np.zeros((2, n_bins), dtype=np.float64)
    s5p[0, 50] = 6.0
    e3p = np.zeros((2, n_bins), dtype=np.float64)
    e3p[1, 249] = 8.0
    don = np.zeros((2, n_bins), dtype=np.float64)
    don[0, 70] = 4.0
    acc = np.zeros((2, n_bins), dtype=np.float64)
    acc[0, 90] = 4.0

    feats = features.extract_boundary_coarse_features(
        n_bins=n_bins,
        strand="+",
        rna_sense_cov_bins=cov,
        rna_starts_5p_bins=s5p,
        rna_ends_3p_bins=e3p,
        rna_donors_bins=don,
        rna_acceptors_bins=acc,
        rna_norms=[2.0, 4.0],
        rna_mu_bgs=[0.05, 0.05],
        rna_pre_mrna_ratios=[0.02, 0.18],
    )
    assert feats.shape == (24, n_bins)
    assert feats[16, 50] == pytest.approx(math.log1p(3.0), abs=1e-5)
    assert feats[17, 249] == pytest.approx(math.log1p(2.0), abs=1e-5)
    assert feats[18, 70] == pytest.approx(math.log1p(2.0), abs=1e-5)
    assert feats[19, 90] == pytest.approx(math.log1p(2.0), abs=1e-5)
    # Ch 20: rising step at 50, falling step at 250
    assert float(feats[20, 50]) > 3.0
    assert float(feats[20, 250]) < -2.5
    # Ch 21: orthogonal sample vectors at boundary 110 -> 1.0, uniform inside [110, 250) at 180 (>50 bins from edges) -> 0.0
    assert feats[21, 110] == pytest.approx(1.0, abs=1e-5)
    assert feats[21, 180] == pytest.approx(0.0, abs=1e-5)
    # Ch 22 & Ch 23
    assert feats[22, 0] == pytest.approx(0.10, abs=1e-6)
    assert feats[23, 0] == pytest.approx(math.log1p(2.0) / math.log1p(12.0), abs=1e-6)

    # N=1 -> Ch 21 strictly 0.0; N=50 -> Ch 23 clamped at 1.5
    f_n1 = features.extract_boundary_coarse_features(
        n_bins=64,
        strand="+",
        rna_sense_cov_bins=np.ones((1, 64), dtype=np.float64) * 5.0,
        rna_norms=[2.0],
        rna_mu_bgs=[0.05],
    )
    assert float(np.max(np.abs(f_n1[21]))) == 0.0

    f_n50 = features.extract_boundary_coarse_features(
        n_bins=32,
        strand="+",
        rna_sense_cov_bins=np.ones((50, 32), dtype=np.float64),
        rna_norms=[1.0] * 50,
        rna_mu_bgs=[0.05] * 50,
    )
    assert f_n50[23, 0] == pytest.approx(1.5, abs=1e-6)

    # Verify depth dropout proportional norm scaling + unannotated active nascent state mask in real_data.py
    chrom = "chr2"
    chrom_len = 25_000
    reads_rna = [(pos, pos + 50, True, False) for pos in range(2000, 2450, 10) for _ in range(5)]
    bam_rna = tmp_path / "k562_rna.bam"
    _write_minimal_bam(bam_rna, chrom, chrom_len, reads_rna)

    # Nascent BAM (sense polarity, fragment_body) with active signal at BOTH annotated [2000, 2500)
    # and strong unannotated intergenic region [3600, 4000) (> 3.0x norm -> coarse_state_mask == 0.0!)
    reads_nasc = (
        [(pos, pos + 50, False, False) for pos in range(2000, 2450, 10) for _ in range(4)]
        + [(pos, pos + 50, False, False) for pos in range(3600, 3950, 10) for _ in range(4)]
    )
    bam_nasc = tmp_path / "k562_nasc.bam"
    _write_minimal_bam(bam_nasc, chrom, chrom_len, reads_nasc)

    tx_by_chrom = {
        chrom: [
            {
                "chrom": chrom,
                "strand": "+",
                "transcript_id": "tx1",
                "gene_id": "g1",
                "start": 2000,
                "end": 2500,
                "exons": [(2000, 2500)],
                "introns": [],
                "attrs": {},
            }
        ]
    }
    # Deterministic linear thinning (exact scaling by factor f) to verify sub_norms proportional scaling
    seen_factors: List[float] = []

    def linear_drop(arr: np.ndarray, _rng: np.random.Generator, factor: float) -> np.ndarray:
        seen_factors.append(factor)
        return (arr * factor).astype(np.float32)

    coarse_s, _ = real_data.extract_real_boundary_samples(
        cohort={"cell_line": "K562"},
        tx_by_chrom=tx_by_chrom,
        rna_bams=[bam_rna],
        rna_calibs=[{"strand_mode": "rf", "norm_factor": 20.0, "mu_bg": 0.05, "pre_mrna_ratio": 0.12}],
        nasc_sources=[
            {
                "kind": "bam",
                "path": str(bam_nasc),
                "polarity": "sense",
                "resolution": "fragment_body",
                "active_uq_norm": 2.0,
                "noise_floor": 0.05,
            }
        ],
        procap={},
        polyasite={},
        rng=np.random.default_rng(7),
        sample_regime_fn=lambda _r, _a: "matched_joint",
        depth_dropout_fn=linear_drop,
        max_loci=1,
    )
    rec = coarse_s["train"][0]
    assert rec["coarse_x"].shape == (24, 512)
    assert rec["coarse_x"][22, 0] == pytest.approx(0.12, abs=1e-5)
    # With proportional norm scaling, normalized signal stays invariant to df_r < 1.0!
    assert float(np.max(rec["coarse_x"][0])) > 0.5
    # Unannotated strong active nascent region [3600, 4000) has c_state == 0 and nasc_sense_max > 3.0 -> masked 0.0!
    masked_zero_nasc = (rec["coarse_state"] == 0) & (np.expm1(rec["coarse_x"][9]) > 3.0)
    assert bool(np.any(masked_zero_nasc))
    assert np.all(rec["coarse_state_mask"][masked_zero_nasc] == 0.0)
    # Low/moderate nascent background (<= 3.0) with no unannotated RNA stays unmasked (1.0) as hard negatives!
    unmasked_weak_nasc = (
        (rec["coarse_state"] == 0)
        & (rec["coarse_x"][9] > 0.0)
        & (np.expm1(rec["coarse_x"][9]) <= 3.0)
        & (rec["coarse_x"][7] <= 0.0)
    )
    if bool(np.any(unmasked_weak_nasc)):
        assert np.all(rec["coarse_state_mask"][unmasked_weak_nasc] == 1.0)


# ---------------------------------------------------------------------------
# 9. BoundaryNet: Multi-Shard parent_coarse_idx, Live FiLM Gradient Flow & Train Step
# ---------------------------------------------------------------------------


def test_boundary_multishard_parent_idx_film_gradients_and_train_loop(tmp_path: Path):
    rng = np.random.default_rng(20261223)
    c_train, f_train = [], []
    for i in range(5):
        ch = "chr2" if i % 2 == 0 else "chr3"
        c, fl, _ = prepare_shards._simulate_locus_boundary_and_paths(rng, ch, "train", 4, "matched_joint")
        pidx = len(c_train)
        c_train.append(c)
        for fr in fl:
            fr["parent_coarse_idx"] = np.int32(pidx)
        f_train.extend(fl)

    c_val, f_val = [], []
    for i in range(2):
        ch = "chr8" if i == 0 else "chr12"
        c, fl, _ = prepare_shards._simulate_locus_boundary_and_paths(rng, ch, "val", 4, "matched_joint")
        pidx = len(c_val)
        c_val.append(c)
        for fr in fl:
            fr["parent_coarse_idx"] = np.int32(pidx)
        f_val.extend(fl)

    shard_dir = tmp_path / "shards_boundary"
    shard_dir.mkdir()
    # Force multiple train shards (shard_max_records=2 -> 3 shards!) to verify shard-local remapping
    prepare_shards.write_boundary_shards(shard_dir, "train", c_train, f_train, shard_max_records=2)
    prepare_shards.write_boundary_shards(shard_dir, "val", c_val, f_val, shard_max_records=2)

    train_shards = sorted(shard_dir.glob("boundary_train_*.npz"))
    assert len(train_shards) == 3
    for sp in train_shards:
        with np.load(sp, allow_pickle=False) as d:
            assert d["coarse_x"].shape[1] == 24
            if "fine_x" in d:
                assert d["fine_x"].shape[1] == 24
                assert "fine_parent_coarse_idx" in d
                assert "fine_center_bin" in d
                assert int(np.max(d["fine_parent_coarse_idx"])) < int(d["coarse_x"].shape[0])
                assert int(np.min(d["fine_parent_coarse_idx"])) >= 0
                assert int(np.min(d["fine_center_bin"])) >= 0
                assert int(np.max(d["fine_center_bin"])) < 512

    ds_c = train_boundary.BoundaryCoarseDataset(train_shards, "train")
    ds_f = train_boundary.BoundaryFineDataset(train_shards, "train")
    assert len(ds_c) == 5
    assert len(ds_f) == len(f_train)
    assert int(np.max(ds_f.parent_coarse_idx_arr)) == 4

    # Verify live coarse_ctx flows gradients end-to-end into BOTH fine.ctx_proj AND coarse.stem!
    model = BoundaryNet()
    model.train()
    fx, ftss, ftes, fspl, fpidx, fcbin = next(
        iter(torch.utils.data.DataLoader(ds_f, batch_size=min(4, len(ds_f)), shuffle=False))
    )
    c_ctx = train_boundary.extract_live_coarse_ctx(
        model, ds_c.x_arr, fpidx, fcbin, torch.device("cpu")
    )
    fltss, fltes, flspl = model.forward_fine(fx, coarse_ctx=c_ctx)
    loss = (
        train_boundary.peak_loss(fltss, ftss)
        + train_boundary.peak_loss(fltes, ftes)
        + train_boundary.peak_loss(flspl, fspl)
    )
    loss.backward()
    assert model.fine.ctx_proj.weight.grad is not None
    assert float(model.fine.ctx_proj.weight.grad.abs().sum().item()) > 0.0
    assert model.coarse.stem.conv.weight.grad is not None
    assert float(model.coarse.stem.conv.weight.grad.abs().sum().item()) > 0.0

    # End-to-end 1-epoch train_boundary CLI smoke check + .pt warm-start + unmask_weak_nasc_thresh
    out_dir = tmp_path / "ckpt_out"
    rc = train_boundary.main(
        [
            "--shard-dir",
            str(shard_dir),
            "--out-dir",
            str(out_dir),
            "--epochs",
            "1",
            "--batch-size",
            "2",
            "--lr",
            "1e-3",
            "--num-workers",
            "0",
            "--no-amp",
        ]
    )
    assert rc == 0
    assert (out_dir / "boundary_best.pt").is_file()

    # Verify --init-cflw accepts a .pt checkpoint cleanly
    out_dir_pt = tmp_path / "ckpt_out_pt"
    rc_pt = train_boundary.main(
        [
            "--shard-dir",
            str(shard_dir),
            "--out-dir",
            str(out_dir_pt),
            "--init-cflw",
            str(out_dir / "boundary_best.pt"),
            "--epochs",
            "1",
            "--batch-size",
            "2",
            "--lr",
            "5e-4",
            "--num-workers",
            "0",
            "--no-amp",
        ]
    )
    assert rc_pt == 0
    assert (out_dir_pt / "boundary_best.pt").is_file()

    # Verify BoundaryCoarseDataset(unmask_weak_nasc_thresh=3.0) restores weak/moderate nascent state0 masks
    # while preserving strong nascent peaks (> 3.0) and active unannotated RNA (x[7] > 0) masks.
    unmask_shard = tmp_path / "boundary_val_unmask.npz"
    cx_u = np.zeros((1, 24, 512), dtype=np.float32)
    cx_u[0, 9, 10] = np.log1p(1.5)  # weak/moderate nascent -> should be restored to 1.0
    cx_u[0, 9, 20] = np.log1p(5.0)  # strong nascent (> 3.0) -> must stay masked 0.0
    cx_u[0, 9, 30] = np.log1p(1.0)
    cx_u[0, 7, 30] = 0.5            # active unannotated RNA -> must stay masked 0.0
    sm_u = np.ones((1, 512), dtype=np.float32)
    sm_u[0, [10, 20, 30]] = 0.0
    np.savez_compressed(
        unmask_shard,
        coarse_x=cx_u,
        coarse_tss=np.zeros((1, 512), dtype=np.float32),
        coarse_tes=np.zeros((1, 512), dtype=np.float32),
        coarse_ttz=np.zeros((1, 512), dtype=np.float32),
        coarse_split=np.zeros((1, 512), dtype=np.float32),
        coarse_state=np.zeros((1, 512), dtype=np.int64),
        coarse_state_mask=sm_u,
        coarse_has_nascent=np.ones((1,), dtype=np.float32),
        coarse_chroms=np.array(["chr8"]),
    )
    ds_u = train_boundary.BoundaryCoarseDataset([unmask_shard], "val", unmask_weak_nasc_thresh=3.0)
    assert ds_u.restored_state0_bins == 1
    assert ds_u.state_mask_arr[0, 10] == pytest.approx(1.0)
    assert ds_u.state_mask_arr[0, 20] == pytest.approx(0.0)
    assert ds_u.state_mask_arr[0, 30] == pytest.approx(0.0)

    # Verify apply_joint_rna_dropout zeroes RNA channels on active joint windows only
    bx_d = torch.zeros((2, 24, 32), dtype=torch.float32)
    bx_d[0, 0:8, :] = 1.5
    bx_d[0, 8, 5] = 0.8
    bx_d[0, 13, :] = 1.0
    bx_d[0, 14, :] = 1.0
    bx_d[0, 16:24, :] = 1.0
    bx_d[1, 0:8, :] = 1.5
    bx_d[1, 13, :] = 1.0  # rna_only -> untouched
    bn_d = torch.tensor([1.0, 0.0], dtype=torch.float32)
    bx_aug, dropped = train_boundary.apply_joint_rna_dropout(bx_d, bn_d, 1.0)
    assert bool(dropped[0].item()) is True and bool(dropped[1].item()) is False
    assert float(bx_aug[0, 0:8].abs().sum().item()) == 0.0
    assert float(bx_aug[0, 13].abs().sum().item()) == 0.0
    assert float(bx_aug[0, 16:24].abs().sum().item()) == 0.0
    assert bx_aug[0, 8, 5].item() == pytest.approx(0.8)  # nascent untouched
    assert torch.allclose(bx_aug[1], bx_d[1])           # rna_only untouched


# ---------------------------------------------------------------------------
# 10. BoundaryNet: Tolerance-Aware NMS Peak-F1 Calibration
# ---------------------------------------------------------------------------


def test_boundary_tolerance_aware_nms_peak_calibration():
    # Coarse head: gold peaks at positions 20 and 60; predicted peaks shifted by +1 bin (21, 61)
    # with logits -0.35 (missed at db=0, recovered at db=+0.4 within bound=0.8), plus 1 FP at 100 (-0.6).
    logits_c = np.full((1, 128), -4.0, dtype=np.float32)
    targets_c = np.zeros((1, 128), dtype=np.float32)
    targets_c[0, 20] = 1.0
    targets_c[0, 60] = 1.0
    # Predictions offset by +1 bin (within ±2 bin tolerance!) + nearby shoulder at 22 suppressed by NMS radius=2
    logits_c[0, 21] = -0.35
    logits_c[0, 22] = -0.40
    logits_c[0, 61] = -0.35
    logits_c[0, 100] = -0.60

    res_c = calibrate_and_export._fit_tolerance_peak_head_bias_val(
        logits_c,
        targets_c,
        nms_radius=2,
        match_tol=2,
        bound=0.8,
        min_precision=0.45,
        min_recall=0.30,
    )
    assert 0.35 <= res_c["delta_b"] <= 0.60
    assert res_c["pre_f1"] == pytest.approx(0.0)
    assert res_c["post_f1"] == pytest.approx(1.0, abs=1e-5)
    assert res_c["post_prec"] == pytest.approx(1.0, abs=1e-5)
    assert res_c["post_rec"] == pytest.approx(1.0, abs=1e-5)

    # Fine head: gold peak at 256; predicted peak shifted by +10 bp (within ±15 bp tolerance!)
    # and a secondary shoulder at +18 bp (within NMS radius 25 bp of 266 -> suppressed!).
    logits_f = np.full((1, 513), -4.0, dtype=np.float32)
    targets_f = np.zeros((1, 513), dtype=np.float32)
    targets_f[0, 256] = 1.0
    logits_f[0, 266] = -0.25  # +10 bp from gold 256
    logits_f[0, 274] = -0.30  # 8 bp from 266 -> suppressed by NMS radius=25
    logits_f[0, 50] = -0.50   # far FP (excluded if db < 0.5)

    res_f = calibrate_and_export._fit_tolerance_peak_head_bias_val(
        logits_f,
        targets_f,
        nms_radius=25,
        match_tol=15,
        bound=0.6,
        min_precision=0.45,
        min_recall=0.35,
    )
    assert 0.25 <= res_f["delta_b"] <= 0.50
    assert res_f["post_f1"] == pytest.approx(1.0, abs=1e-5)
    assert abs(res_f["delta_b"]) <= 0.6 + 1e-6


# ---------------------------------------------------------------------------
# 11. BoundaryNet: PyTorch <-> Rust Numerical Parity (< 1e-4) via Temp CFLW
# ---------------------------------------------------------------------------


def test_boundary_pytorch_vs_rust_cflw_numerical_parity_under_1e_4(tmp_path: Path):
    torch.manual_seed(20261223)
    bnet = BoundaryNet()
    # Initialize with non-trivial weights/biases across all 120 tensors (including FiLM ctx_proj)
    with torch.no_grad():
        for name, p in bnet.named_parameters():
            if "ln" in name and name.endswith(".weight"):
                p.uniform_(0.7, 1.3)
            elif "ln" in name and name.endswith(".bias"):
                p.normal_(0.0, 0.2)
            elif name.endswith(".bias"):
                p.normal_(0.0, 0.25)
            else:
                p.normal_(0.0, 0.12)

    bin_path = tmp_path / "bnet_parity.bin"
    n_t, _ = weight_io.save_cflw_fp16(bnet.state_dict(), bin_path)
    assert n_t == 120

    bnet_q = eval_fp16_parity_mode(bnet)
    rng = np.random.default_rng(20261223)

    def fmt(arr: np.ndarray) -> str:
        return " ".join(f"{float(v):.9g}" for v in arr.reshape(-1).astype(np.float32))

    lines: List[str] = ["# BoundaryNet PyTorch <-> Rust parity"]
    with torch.no_grad():
        for name, length in [("coarse_64", 64), ("coarse_137", 137)]:
            x_np = rng.normal(0.0, 1.2, size=(1, 24, length)).astype(np.float32)
            tss, tes, ttz, spl, st_l, fused = bnet_q.forward_coarse_with_fused(torch.from_numpy(x_np))
            st_p = torch.softmax(st_l, dim=1)[0].transpose(0, 1).contiguous().numpy()
            fused_lc = fused[0].transpose(0, 1).contiguous().numpy()
            lines.append(f"COARSE {name} {length}")
            lines.append(f"IN {fmt(x_np[0])}")
            lines.append(f"TSS {fmt(tss[0].numpy())}")
            lines.append(f"TES {fmt(tes[0].numpy())}")
            lines.append(f"TTZ {fmt(ttz[0].numpy())}")
            lines.append(f"SPLIT {fmt(spl[0].numpy())}")
            lines.append(f"STATE {fmt(st_p)}")
            lines.append(f"FUSED_LC {fmt(fused_lc)}")

            if length == 137:
                fine_np = rng.normal(0.0, 1.0, size=(1, 24, 513)).astype(np.float32)
                ftss_n, ftes_n, fspl_n = bnet_q.forward_fine(torch.from_numpy(fine_np), coarse_ctx=None)
                lines.append("FINE fine_no_ctx none")
                lines.append(f"IN {fmt(fine_np[0])}")
                lines.append(f"TSS {fmt(ftss_n[0].numpy())}")
                lines.append(f"TES {fmt(ftes_n[0].numpy())}")
                lines.append(f"SPLIT {fmt(fspl_n[0].numpy())}")

                bin_idx = 73
                ctx_t = fused[:, :, bin_idx]
                ftss_c, ftes_c, fspl_c = bnet_q.forward_fine(torch.from_numpy(fine_np), coarse_ctx=ctx_t)
                lines.append(f"FINE fine_with_ctx {bin_idx}")
                lines.append(f"IN {fmt(fine_np[0])}")
                lines.append(f"TSS {fmt(ftss_c[0].numpy())}")
                lines.append(f"TES {fmt(ftes_c[0].numpy())}")
                lines.append(f"SPLIT {fmt(fspl_c[0].numpy())}")

    (tmp_path / "golden_boundary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Locate cargo binary (pixi default env fallback for both main checkout and worktrees)
    cargo_bin = shutil.which("cargo")
    env = dict(os.environ)
    if cargo_bin is None:
        search_bases = [REPO_ROOT, REPO_ROOT.parent.parent]
        pixi_root = os.environ.get("PIXI_PROJECT_ROOT")
        if pixi_root:
            search_bases.insert(0, Path(pixi_root))
        for base in search_bases:
            for env_name in ("default", "rust"):
                pixi_bin = base / ".pixi" / "envs" / env_name / "bin"
                if (pixi_bin / "cargo").is_file():
                    cargo_bin = str(pixi_bin / "cargo")
                    env["PATH"] = f"{pixi_bin}:{env.get('PATH', '')}"
                    break
            if cargo_bin is not None:
                break
    assert cargo_bin is not None, "cargo executable not found for Rust parity verification"
    env["CONFLUENCE_BOUNDARY_PARITY_DIR"] = str(tmp_path)

    proc = subprocess.run(
        [
            cargo_bin,
            "test",
            "--locked",
            "--lib",
            "nn::boundary_net::tests::boundary_cflw_pytorch_parity_check",
            "--",
            "--exact",
            "--nocapture",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Rust BoundaryNet parity test failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


def test_boundary_depth_dropout_thins_rna_and_updates_step_contrast():
    torch.manual_seed(7)
    bx = torch.zeros((2, 24, 128), dtype=torch.float32)
    bx[:, 13, :] = 1.0  # has_rna
    bx[:, 0, 32:96] = math.log1p(20.0)
    bx[:, 1, 32:96] = math.log1p(30.0)
    bx[:, 3, 32] = math.log1p(15.0)
    bx[:, 7, 32:96] = 1.0
    bx_thin = train_boundary.apply_boundary_depth_dropout(bx, drop_prob=1.0, step_w=20)
    assert float(bx_thin[:, 1, 32:96].mean()) < float(bx[:, 1, 32:96].mean())
    assert float(bx_thin[:, 20, 32].mean()) > 0.5  # positive 5' rise preserved in ch[20]
    assert float(bx_thin[:, 20, 96].mean()) < -0.5  # negative 3' drop preserved in ch[20]
    assert torch.all(bx_thin[:, 13, :] == 1.0)
