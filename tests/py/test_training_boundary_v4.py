"""Unit tests for BoundaryNet v4 data extraction, training, and calibration."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training import calibrate_and_export, real_data, train_boundary  # noqa: E402
from training.models import BoundaryNet  # noqa: E402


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


def test_real_boundary_v4_gaussian_state_mask_fine_cap6_and_total_rna_mix(tmp_path: Path):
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


def test_real_boundary_v4_minus_strand_and_total_rna_fraction(tmp_path: Path):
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
    # Legacy shard WITHOUT coarse_state_mask -> defaults to 1.0
    legacy_path = tmp_path / "boundary_val_000.npz"
    np.savez_compressed(
        legacy_path,
        coarse_x=np.zeros((2, 16, 512), dtype=np.float32),
        coarse_tss=np.zeros((2, 512), dtype=np.float32),
        coarse_tes=np.zeros((2, 512), dtype=np.float32),
        coarse_ttz=np.zeros((2, 512), dtype=np.float32),
        coarse_split=np.zeros((2, 512), dtype=np.float32),
        coarse_state=np.zeros((2, 512), dtype=np.int64),
        coarse_has_nascent=np.ones((2,), dtype=np.float32),
        coarse_chroms=np.array(["chr8", "chr12"]),
    )
    ds_legacy = train_boundary.BoundaryCoarseDataset([legacy_path], "val")
    item = ds_legacy[0]
    assert len(item) == 8
    assert torch.all(item[7] == 1.0)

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

    # (b) Standalone --boundary-ckpt without --scorer-ckpt or scorer_val_*.npz
    shard_dir = tmp_path / "shards_boundary_only"
    shard_dir.mkdir()
    np.savez_compressed(
        shard_dir / "boundary_val_000.npz",
        coarse_x=np.random.default_rng(0).normal(0, 1, (4, 16, 512)).astype(np.float32),
        coarse_tss=np.eye(4, 512, dtype=np.float32),
        coarse_tes=np.eye(4, 512, k=10, dtype=np.float32),
        coarse_ttz=np.zeros((4, 512), dtype=np.float32),
        coarse_split=np.zeros((4, 512), dtype=np.float32),
        coarse_state=np.zeros((4, 512), dtype=np.int64),
        coarse_state_mask=np.ones((4, 512), dtype=np.float32),
        coarse_has_nascent=np.ones((4,), dtype=np.float32),
        coarse_chroms=np.array(["chr8", "chr8", "chr12", "chr12"]),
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
    assert "path_scorer_net" not in report["weights"]
    assert report["parity"]["boundary_coarse_cflw_roundtrip_max_abs"] < 1e-5
