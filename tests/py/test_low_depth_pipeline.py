"""Unit tests for Track 2: depth-normalized features (g[36..40]), deterministic
paired-end-safe nested read downsampling (1%-25%), strict anti-leakage enforcement,
and BoundaryNet + PathScorerNet downsampled shard generation.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pysam
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training import prepare_shards, real_data  # noqa: E402
from training.features import (  # noqa: E402
    PATH_DEPTH_NORM_DIM,
    PATH_GLOBAL_DIM,
    PATH_TOKEN_DIM,
    compute_depth_normalized_features,
)


def _write_mini_spliced_bam(
    bam_path: Path,
    *,
    chrom_specs: List[Tuple[str, int]],
    n_pairs_per_chrom: int = 120,
) -> Path:
    """Create a coordinate-sorted, indexed paired-end RF spliced BAM on given contigs."""
    header = {
        "HD": {"VN": "1.6", "SO": "coordinate"},
        "SQ": [{"SN": c, "LN": length} for c, length in chrom_specs],
    }
    unsorted = bam_path.with_suffix(".unsorted.bam")
    with pysam.AlignmentFile(str(unsorted), "wb", header=header) as out:
        for ref_id, (chrom, _length) in enumerate(chrom_specs):
            for i in range(n_pairs_per_chrom):
                qname = f"pair_{chrom}_{i:05d}"
                # Exon 1 [2000, 2200), Intron [2200, 2600), Exon 2 [2600, 2800) on '+' strand (RF: R1 rev, R2 fwd)
                r1 = pysam.AlignedSegment(out.header)
                r1.query_name = qname
                r1.reference_id = ref_id
                r1.reference_start = 2150
                r1.cigar = [(0, 50), (3, 400), (0, 50)]
                r1.query_sequence = "A" * 100
                r1.query_qualities = pysam.qualitystring_to_array("I" * 100)
                r1.mapping_quality = 60
                r1.is_paired = True
                r1.is_proper_pair = True
                r1.is_read1 = True
                r1.is_reverse = False
                r1.mate_is_reverse = True
                r1.next_reference_id = ref_id
                r1.next_reference_start = 2650
                r1.template_length = 600
                # RF on '+' strand: R1Rev or R2Fwd -> mark R1 reverse, R2 forward
                r1.is_reverse = True
                r1.mate_is_reverse = False
                r1.set_tag("XS", "+")
                r1.set_tag("NH", 1)
                out.write(r1)

                r2 = pysam.AlignedSegment(out.header)
                r2.query_name = qname
                r2.reference_id = ref_id
                r2.reference_start = 2650
                r2.cigar = [(0, 100)]
                r2.query_sequence = "A" * 100
                r2.query_qualities = pysam.qualitystring_to_array("I" * 100)
                r2.mapping_quality = 60
                r2.is_paired = True
                r2.is_proper_pair = True
                r2.is_read2 = True
                r2.is_reverse = False
                r2.mate_is_reverse = True
                r2.next_reference_id = ref_id
                r2.next_reference_start = 2150
                r2.template_length = -600
                r2.set_tag("XS", "+")
                r2.set_tag("NH", 1)
                out.write(r2)

    pysam.sort("-o", str(bam_path), str(unsorted))
    unsorted.unlink()
    pysam.index(str(bam_path))
    return bam_path


# ---------------------------------------------------------------------------
# 1. Exact Rust <-> Python Parity Vectors for compute_depth_normalized_features
# ---------------------------------------------------------------------------


def test_depth_normalized_features_exact_parity_vectors():
    """Exact golden vectors matching `src/score/features.rs::depth_normalized_features_exact_parity_vectors`."""
    # Case A: Deep 2-sample cohort (d0 = 10.0, d1 = 5.0 -> active_depth = 15.0, junc_scale = 150.0)
    # 3-exon candidate with junc_supports = [30.0, 90.0] -> min=30, med=60
    # weights = [45.0, 20.0], probs = [0.9, 0.8], locus_bg = [0.5, 0.2], mu_bg = [0.1, 0.3]
    # snr0 = 45.0 / 0.5 = 90.0; snr1 = 20.0 / 0.3 = 66.6667 -> max_snr = 90.0
    dn_a = compute_depth_normalized_features(
        num_exons=3,
        junc_supports=[30.0, 90.0],
        weights_per_sample=[45.0, 20.0],
        present_prob_per_sample=[0.9, 0.8],
        rna_norms=[20.0, 10.0],
        locus_bg_per_sample=[0.5, 0.2],
        rna_mu_bgs=[0.1, 0.3],
        rna_mapped_bps=[1_000_000_000.0, 500_000_000.0],
        rna_active_chrom_bps=[100_000_000.0, 100_000_000.0],
    )
    assert dn_a.shape == (PATH_DEPTH_NORM_DIM,)
    assert dn_a.dtype == np.float32
    expected_a = np.array(
        [
            math.log1p(15.0),
            math.log1p(30.0 / 150.0),
            math.log1p(60.0 / 150.0),
            math.log1p(90.0),
        ],
        dtype=np.float32,
    )
    np.testing.assert_allclose(dn_a, expected_a, atol=1e-6)

    # Case B: Exact 2% downsampled version of Case A (50x lower mapped_bp, junc_supports, weights)
    # active_depth = 0.30, junc_scale = 3.0; min_junc = 0.6, med_junc = 1.2 -> ratios 0.20, 0.40 INVARIANT!
    dn_b = compute_depth_normalized_features(
        num_exons=3,
        junc_supports=[0.6, 1.8],
        weights_per_sample=[0.9, 0.4],
        present_prob_per_sample=[0.9, 0.8],
        rna_norms=[1.0, 1.0],
        locus_bg_per_sample=[0.01, 0.004],
        rna_mu_bgs=[0.002, 0.006],
        rna_mapped_bps=[20_000_000.0, 10_000_000.0],
        rna_active_chrom_bps=[100_000_000.0, 100_000_000.0],
    )
    assert dn_b[0] == pytest.approx(math.log1p(0.30), abs=1e-6)
    assert dn_b[1] == pytest.approx(dn_a[1], abs=1e-6), "min_junc depth-norm must be scale-invariant"
    assert dn_b[2] == pytest.approx(dn_a[2], abs=1e-6), "med_junc depth-norm must be scale-invariant"
    assert dn_b[3] == pytest.approx(math.log1p(0.9 / 0.05), abs=1e-6)

    # Case C: Single-exon (k=1) with fallback norm_factor/10 (active_chrom_bp=0) & only sample 1 active
    dn_c = compute_depth_normalized_features(
        num_exons=1,
        junc_supports=[],
        weights_per_sample=[0.0, 12.0],
        present_prob_per_sample=[0.1, 0.85],
        rna_norms=[30.0, 15.0],
        locus_bg_per_sample=[0.1, 0.4],
        rna_mu_bgs=[0.1, 0.2],
        rna_mapped_bps=[0.0, 0.0],
        rna_active_chrom_bps=[0.0, 0.0],
    )
    # active=[1], d1 = max(0.05, 15/10) = 1.5 -> g36 = ln(2.5), g37=g38=0, g39 = ln(1 + 12/0.4) = ln(31)
    np.testing.assert_allclose(
        dn_c,
        np.array([math.log1p(1.5), 0.0, 0.0, math.log1p(30.0)], dtype=np.float32),
        atol=1e-6,
    )

    # Case D: Zero RNA samples -> strictly zeros
    dn_d = compute_depth_normalized_features(
        num_exons=2,
        junc_supports=[5.0],
        weights_per_sample=[],
        present_prob_per_sample=[],
        rna_norms=[],
        locus_bg_per_sample=[],
    )
    assert np.all(dn_d == 0.0)


# ---------------------------------------------------------------------------
# 2. Deterministic Paired-End-Safe Strictly Nested Downsampling + Anti-Leakage
# ---------------------------------------------------------------------------


def test_deterministic_qname_downsampling_is_strictly_nested_and_calibrated():
    qnames = [f"read_{i:06d}" for i in range(20_000)]
    sets = {}
    for frac in real_data.DOWNSAMPLE_FRACS:
        kept_a = {q for q in qnames if real_data.deterministic_keep_qname(q, frac, seed=42)}
        kept_b = {q for q in qnames if real_data.deterministic_keep_qname(q, frac, seed=42)}
        assert kept_a == kept_b, "Downsampling must be deterministic"
        obs_frac = len(kept_a) / float(len(qnames))
        assert abs(obs_frac - frac) < max(0.005, 0.15 * frac), (
            f"Observed fraction {obs_frac:.4f} drifted from target {frac}"
        )
        sets[frac] = kept_a

    # Strict nesting: 1% <= 2% <= 5% <= 10% <= 25%
    fracs = sorted(real_data.DOWNSAMPLE_FRACS)
    for f1, f2 in zip(fracs, fracs[1:]):
        assert sets[f1].issubset(sets[f2]), f"{f1} subset must be nested inside {f2}"


def test_downsample_bam_anti_leakage_paired_safety_and_nesting(tmp_path: Path):
    src_bam = _write_mini_spliced_bam(
        tmp_path / "HCT116_mix.bam",
        chrom_specs=[("chr1", 10_000), ("chr2", 10_000), ("chr8", 10_000), ("chrX", 10_000)],
        n_pairs_per_chrom=200,
    )

    # Anti-leakage: refuse held-out cell line paths, bench/data/depth_downsampling, and TEST_CHROMS
    with pytest.raises(ValueError, match="ANTI-LEAKAGE"):
        real_data.downsample_bam_train_val(
            tmp_path / "GM12878_rna.bam", tmp_path / "out_gm.bam", 0.10
        )
    with pytest.raises(ValueError, match="ANTI-LEAKAGE"):
        real_data.downsample_bam_train_val(
            Path("bench/data/depth_downsampling/foo.bam"), tmp_path / "out_ds.bam", 0.10
        )
    with pytest.raises(ValueError, match="ANTI-LEAKAGE"):
        real_data.downsample_bam_train_val(
            src_bam, tmp_path / "out_chr1.bam", 0.10, allowed_chroms=["chr1", "chr2"]
        )

    # Valid downsampling strips chr1 & chrX, keeps pairs intact, and satisfies 5% <= 25%
    ds05 = real_data.downsample_bam_train_val(src_bam, tmp_path / "ds_5pct.bam", 0.05, seed=42)
    ds25 = real_data.downsample_bam_train_val(src_bam, tmp_path / "ds_25pct.bam", 0.25, seed=42)

    qnames_by_frac = {}
    for frac, bpath in ((0.05, ds05), (0.25, ds25)):
        assert Path(f"{bpath}.bai").exists()
        q_counts = {}
        seen_chroms = set()
        with pysam.AlignmentFile(str(bpath), "rb") as sam:
            for rd in sam.fetch(until_eof=True):
                seen_chroms.add(rd.reference_name)
                q_counts[rd.query_name] = q_counts.get(rd.query_name, 0) + 1
        assert "chr1" not in seen_chroms, "TEST_CHROMS chr1 must be stripped!"
        assert "chrX" not in seen_chroms, "TEST_CHROMS chrX must be stripped!"
        assert seen_chroms.issubset({"chr2", "chr8"})
        assert len(q_counts) > 0
        # Every kept paired-end QNAME must have BOTH R1 and R2!
        assert all(cnt == 2 for cnt in q_counts.values()), "Mate pairs must never be split"
        qnames_by_frac[frac] = set(q_counts.keys())

    assert qnames_by_frac[0.05].issubset(qnames_by_frac[0.25])


# ---------------------------------------------------------------------------
# 3. End-to-End BoundaryNet & PathScorerNet Downsampled Shard Pipeline
# ---------------------------------------------------------------------------


def test_prepare_shards_downsampled_boundary_and_scorer_end_to_end(tmp_path: Path):
    bam_path = _write_mini_spliced_bam(
        tmp_path / "HCT116_trainval.bam",
        chrom_specs=[("chr1", 10_000), ("chr2", 10_000), ("chr8", 10_000)],
        n_pairs_per_chrom=160,
    )
    truth_gtf = tmp_path / "truth.gtf"
    truth_lines = []
    for ch in ("chr1", "chr2", "chr8"):
        truth_lines.extend(
            [
                f'{ch}\tGENCODE\ttranscript\t2001\t2800\t.\t+\t.\tgene_id "G_{ch}"; transcript_id "T_{ch}"; gene_type "protein_coding";',
                f'{ch}\tGENCODE\texon\t2001\t2200\t.\t+\t.\tgene_id "G_{ch}"; transcript_id "T_{ch}";',
                f'{ch}\tGENCODE\texon\t2601\t2800\t.\t+\t.\tgene_id "G_{ch}"; transcript_id "T_{ch}";',
            ]
        )
    truth_gtf.write_text("\n".join(truth_lines) + "\n", encoding="utf-8")

    # Candidates GTF strictly on TRAIN_CHROMS/VAL_CHROMS (chr2, chr8)
    cands_gtf = tmp_path / "cands.gtf"
    cands_lines = []
    for ch in ("chr2", "chr8"):
        cands_lines.extend(
            [
                f'{ch}\tconfluence\ttranscript\t2001\t2800\t.\t+\t.\tgene_id "CG_{ch}"; transcript_id "CT_{ch}"; cov "20.0";',
                f'{ch}\tconfluence\texon\t2001\t2200\t.\t+\t.\tgene_id "CG_{ch}"; transcript_id "CT_{ch}";',
                f'{ch}\tconfluence\texon\t2601\t2800\t.\t+\t.\tgene_id "CG_{ch}"; transcript_id "CT_{ch}";',
            ]
        )
    cands_gtf.write_text("\n".join(cands_lines) + "\n", encoding="utf-8")

    # Anti-leakage: cohort with held-out cell line must fail immediately
    with pytest.raises(ValueError, match="ANTI-LEAKAGE"):
        real_data.expand_downsampled_cohorts(
            [{"cell_line": "HepG2", "rna_bams": [str(bam_path)], "truth_gtf": str(truth_gtf)}],
            downsample_fracs=[0.05, 0.25],
        )

    out_dir = tmp_path / "shards_out"
    rc = prepare_shards.main(
        [
            "--out-dir",
            str(out_dir),
            "--truth-gtf",
            str(truth_gtf),
            "--candidates-gtf",
            str(cands_gtf),
            "--rna-bams",
            str(bam_path),
            "--cell-line",
            "HCT116",
            "--downsample-fracs",
            "0.10,0.25",
            "--downsample-seed",
            "42",
            "--no-hard-neg-aug",
            "--seed",
            "123",
        ]
    )
    assert rc == 0

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["downsample_fracs"] == [0.1, 0.25]
    assert manifest["depth_norm_dim"] == PATH_DEPTH_NORM_DIM

    # Verify BoundaryNet shards for BOTH train (chr2) and val (chr8), zero chr1
    for split, expected_chrom in (("train", "chr2"), ("val", "chr8")):
        b_shard = out_dir / f"boundary_{split}_000.npz"
        assert b_shard.exists(), f"Missing boundary shard for {split}"
        with np.load(b_shard, allow_pickle=False) as d:
            assert set(d["coarse_chroms"].tolist()) == {expected_chrom}
            # 100% + 10% + 25% cohorts -> 3 coarse windows per split
            assert d["coarse_x"].shape[0] == 3
            assert np.all(np.isfinite(d["coarse_x"]))
            assert "fine_x" in d and d["fine_x"].shape[0] >= 3
            assert np.all(np.isfinite(d["fine_x"]))

        s_shard = out_dir / f"scorer_{split}_000.npz"
        assert s_shard.exists(), f"Missing scorer shard for {split}"
        with np.load(s_shard, allow_pickle=False) as d:
            assert set(d["chroms"].tolist()) == {expected_chrom}
            # 100% + 10% + 25% -> 3 scorer samples per split
            assert d["tokens"].shape == (3, 2, PATH_TOKEN_DIM)
            assert d["global_feats"].shape == (3, PATH_GLOBAL_DIM)
            assert "depth_norm_feats" in d
            assert d["depth_norm_feats"].shape == (3, PATH_DEPTH_NORM_DIM)
            assert np.all(np.isfinite(d["tokens"]))
            assert np.all(np.isfinite(d["global_feats"]))
            assert np.all(np.isfinite(d["depth_norm_feats"]))
            # Active depth g[36] must decrease strictly at 25% and 10% vs 100%!
            g36_full, g36_10, g36_25 = d["depth_norm_feats"][:, 0].tolist()
            assert g36_full > g36_25 > g36_10 > 0.0
