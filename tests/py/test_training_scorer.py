"""Unit tests for PathScorerNet data extraction, training, and calibration,
plus prepare_shards.py BoundaryNet shard wiring.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training import calibrate_and_export, prepare_shards, real_data, train_scorer  # noqa: E402
from training.features import (  # noqa: E402
    PAIR_REL_DIM,
    PATH_GLOBAL_DIM,
    PATH_GLOBAL_LOCUS_DIM,
    PATH_TOKEN_DIM,
    compute_locus_pair_relations,
    extract_path_scorer_features,
)
from training.models import PathScorerNet, eval_fp16_parity_mode  # noqa: E402
from training.weight_io import load_cflw_fp16  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Synthetic Scorer Generator: polya_lo=0.0, low-depth tail, p_tss/p_tes, sample_weight
# ---------------------------------------------------------------------------


def test_synthetic_scorer_fixes_polya_shortcut_depth_tail_boundaries_and_weights():
    rng = np.random.default_rng(20261219)
    pos_has_fasta_polya_vals: List[float] = []
    pos_norm_covs: List[float] = []
    pos_p_tss: List[float] = []
    pos_p_tes: List[float] = []
    all_weights: List[float] = []

    for i in range(180):
        chrom = f"chr{(i % 6) + 2}"
        _c, _f, s_list = prepare_shards._simulate_locus_boundary_and_paths(
            rng, chrom=chrom, split="train", cohort_size=4, regime="matched_joint"
        )
        for rec in s_list:
            assert "sample_weight" in rec
            w = float(rec["sample_weight"])
            all_weights.append(w)
            assert w == pytest.approx(1.0)
            if float(rec["label"]) >= 0.5:
                gf = rec["global_feats"]
                pos_p_tss.append(float(gf[9]))
                pos_p_tes.append(float(gf[10]))
                pos_norm_covs.append(math.expm1(float(gf[4])))
                if float(gf[18]) > 0.5:
                    pos_has_fasta_polya_vals.append(float(gf[11]))

    assert len(pos_has_fasta_polya_vals) >= 80
    zero_polya_frac = sum(1 for v in pos_has_fasta_polya_vals if abs(v) < 1e-6) / len(pos_has_fasta_polya_vals)
    assert 0.30 <= zero_polya_frac <= 0.50, f"Expected 30%-50% polya_lo==0.0, got {zero_polya_frac:.3f}"

    # Low-depth positive tail reaching < 0.2x norm
    assert min(pos_norm_covs) < 0.20, f"Expected low-depth positives < 0.2x norm, min={min(pos_norm_covs):.4f}"

    # p_tss / p_tes spanning [0.15, 0.90]
    assert min(pos_p_tss) >= 0.15 - 1e-5 and max(pos_p_tss) <= 0.90 + 1e-5
    assert min(pos_p_tes) >= 0.15 - 1e-5 and max(pos_p_tes) <= 0.90 + 1e-5
    assert min(pos_p_tss) < 0.25 and max(pos_p_tss) > 0.80
    assert min(pos_p_tes) < 0.25 and max(pos_p_tes) > 0.80


def test_write_scorer_shards_emits_sample_weights_and_sim_defaults_to_one(tmp_path: Path):
    rng = np.random.default_rng(7)
    sim_dir = tmp_path / "sim"
    sim_dir.mkdir()
    (sim_dir / "sim_01.json").write_text(
        json.dumps({"transcripts": [{"chrom": "chr2"}] * 8 + [{"chrom": "chr8"}] * 4}),
        encoding="utf-8",
    )
    _c, _f, sim_scorer = prepare_shards.ingest_sim_directory(sim_dir, rng)
    assert len(sim_scorer) >= 2
    assert all(float(r["sample_weight"]) == pytest.approx(1.0) for r in sim_scorer)

    train_recs = [r for r in sim_scorer if r["chrom"] == "chr2"]
    assert len(train_recs) >= 1
    # Also test default 1.0 when a legacy record lacks sample_weight
    train_recs[0].pop("sample_weight", None)
    metas = prepare_shards.write_scorer_shards(tmp_path, "train", train_recs)
    assert len(metas) >= 1
    with np.load(tmp_path / metas[0]["path"], allow_pickle=False) as d:
        assert "sample_weights" in d
        assert d["sample_weights"].shape == d["labels"].shape
        assert np.allclose(d["sample_weights"], 1.0)


# ---------------------------------------------------------------------------
# 2. SE Reciprocal Overlap Labeling (>=0.50 pos, [0.20, 0.50) masked, <0.20 neg)
# ---------------------------------------------------------------------------


def test_label_candidate_vs_truth_se_reciprocal_overlap_and_masking():
    truth_introns: set[Tuple[str, str, Tuple[Tuple[int, int], ...]]] = set()
    # Reference SE: [1000, 2000), len = 1000
    truth_se = {("chr2", "+"): [(1000, 2000)]}

    def make_se(s: int, e: int, strand: str = "+") -> Dict[str, Any]:
        return {"chrom": "chr2", "strand": strand, "exons": [(s, e)], "introns": []}

    # Exact 0.50 reciprocal overlap: [1000, 1500) -> ov=500 / max(500, 1000)=0.50 -> y=1.0, weight>0
    y_50, w_50 = real_data._label_candidate_vs_truth(make_se(1000, 1500), truth_introns, truth_se)
    assert y_50 == pytest.approx(1.0)
    assert w_50 > 0.0

    # Higher overlap 0.85 -> y=1.0, weight>0
    y_85, w_85 = real_data._label_candidate_vs_truth(make_se(1000, 1850), truth_introns, truth_se)
    assert y_85 == pytest.approx(1.0)
    assert w_85 > 0.0

    # Partial overlap 0.49 -> ov=490 / 1000 = 0.49 -> masked weight=0.0
    y_49, w_49 = real_data._label_candidate_vs_truth(make_se(1000, 1490), truth_introns, truth_se)
    assert y_49 == pytest.approx(0.0)
    assert w_49 == pytest.approx(0.0)

    # Partial overlap 0.20 boundary -> ov=200 / 1000 = 0.20 -> masked weight=0.0
    y_20, w_20 = real_data._label_candidate_vs_truth(make_se(1000, 1200), truth_introns, truth_se)
    assert y_20 == pytest.approx(0.0)
    assert w_20 == pytest.approx(0.0)

    # Below 0.20 -> ov=190 / 1000 = 0.19 -> y=0.0, weight>0
    y_19, w_19 = real_data._label_candidate_vs_truth(make_se(1000, 1190), truth_introns, truth_se)
    assert y_19 == pytest.approx(0.0)
    assert w_19 > 0.0

    # Disjoint -> y=0.0, weight>0
    y_0, w_0 = real_data._label_candidate_vs_truth(make_se(3000, 3500), truth_introns, truth_se)
    assert y_0 == pytest.approx(0.0)
    assert w_0 > 0.0


# ---------------------------------------------------------------------------
# 3. PacBio Iso-Seq Negative Masking
# ---------------------------------------------------------------------------


def test_pacbio_masking_masks_novel_isoseq_intron_chain_and_keeps_true_fps():
    truth_introns = {("chr3", "+", ((1100, 1500), (1600, 2000)))}
    pacbio_introns = {("chr3", "+", ((1100, 1500), (1650, 2000)))}
    truth_se: Dict[Tuple[str, str], List[Tuple[int, int]]] = {}

    cand_gencode = {
        "chrom": "chr3",
        "strand": "+",
        "exons": [(1000, 1100), (1500, 1600), (2000, 2100)],
        "introns": [(1100, 1500), (1600, 2000)],
    }
    cand_pacbio_novel = {
        "chrom": "chr3",
        "strand": "+",
        "exons": [(1000, 1100), (1500, 1650), (2000, 2100)],
        "introns": [(1100, 1500), (1650, 2000)],
    }
    cand_true_fp = {
        "chrom": "chr3",
        "strand": "+",
        "exons": [(1000, 1100), (1500, 1700), (2000, 2100)],
        "introns": [(1100, 1500), (1700, 2000)],
    }

    y_gc, w_gc = real_data._label_candidate_vs_truth(
        cand_gencode, truth_introns, truth_se, pacbio_intron_chains=pacbio_introns
    )
    assert y_gc == pytest.approx(1.0)
    assert w_gc > 0.0

    y_pb, w_pb = real_data._label_candidate_vs_truth(
        cand_pacbio_novel, truth_introns, truth_se, pacbio_intron_chains=pacbio_introns
    )
    assert y_pb == pytest.approx(0.0)
    assert w_pb == pytest.approx(0.0)

    y_fp, w_fp = real_data._label_candidate_vs_truth(
        cand_true_fp, truth_introns, truth_se, pacbio_intron_chains=pacbio_introns
    )
    assert y_fp == pytest.approx(0.0)
    assert w_fp > 0.0


# ---------------------------------------------------------------------------
# 4. Biotype & Inverse-Isoform Weighting + Lifting 25% SE Cap + #!feat Fast Path
# ---------------------------------------------------------------------------


def test_gtf_biotype_weighting_inverse_isoform_and_lifted_se_cap(tmp_path: Path):
    truth_gtf = tmp_path / "truth.gtf"
    lines = [
        # 1-isoform lncRNA SE transcript (gene_type) -> weight = 2.0 / sqrt(1) = 2.0
        'chr2\tHAVANA\texon\t1001\t1500\t.\t+\t.\tgene_id "GLNC1"; transcript_id "TLNC1"; gene_type "lncRNA"; transcript_type "lncRNA";',
        # 4-isoform protein_coding gene (gene_biotype fallback) -> weight = 1.0 / sqrt(4) = 0.5
        'chr2\tHAVANA\texon\t5001\t5200\t.\t+\t.\tgene_id "GPC4"; transcript_id "TPC1"; gene_biotype "protein_coding"; transcript_biotype "protein_coding";',
        'chr2\tHAVANA\texon\t5401\t5600\t.\t+\t.\tgene_id "GPC4"; transcript_id "TPC1";',
        'chr2\tHAVANA\texon\t5001\t5200\t.\t+\t.\tgene_id "GPC4"; transcript_id "TPC2"; gene_biotype "protein_coding";',
        'chr2\tHAVANA\texon\t5501\t5600\t.\t+\t.\tgene_id "GPC4"; transcript_id "TPC2";',
        'chr2\tHAVANA\texon\t5001\t5200\t.\t+\t.\tgene_id "GPC4"; transcript_id "TPC3"; gene_biotype "protein_coding";',
        'chr2\tHAVANA\texon\t5451\t5600\t.\t+\t.\tgene_id "GPC4"; transcript_id "TPC3";',
        'chr2\tHAVANA\texon\t5001\t5200\t.\t+\t.\tgene_id "GPC4"; transcript_id "TPC4"; gene_biotype "protein_coding";',
        'chr2\tHAVANA\texon\t5351\t5600\t.\t+\t.\tgene_id "GPC4"; transcript_id "TPC4";',
    ]
    truth_gtf.write_text("\n".join(lines) + "\n", encoding="utf-8")
    truth_by_chrom = real_data.parse_gtf_transcripts(truth_gtf)
    assert truth_by_chrom["chr2"][0]["gene_type"] == "lncRNA"
    assert truth_by_chrom["chr2"][1]["gene_type"] == "protein_coding"

    pacbio_gtf = tmp_path / "pacbio.gtf"
    pacbio_gtf.write_text(
        'chr2\tPB\texon\t8001\t8100\t.\t+\t.\tgene_id "PB1"; transcript_id "PBT1";\n'
        'chr2\tPB\texon\t8301\t8400\t.\t+\t.\tgene_id "PB1"; transcript_id "PBT1";\n',
        encoding="utf-8",
    )

    # Build candidates GTF with #!feat comments (tests fast path + sample_weight propagation)
    cands_gtf = tmp_path / "cands.gtf"
    g_str = ",".join(["0.0"] * PATH_GLOBAL_DIM)
    t1_str = ",".join(["0.0"] * PATH_TOKEN_DIM)
    t2_str = ",".join(["0.0"] * (2 * PATH_TOKEN_DIM))
    c_lines = [
        f"#!feat\tC_LNC_SE\t1.0\t{g_str}\t{t1_str}",
        'chr2\tconfluence\ttranscript\t1001\t1400\t.\t+\t.\tgene_id "G1"; transcript_id "C_LNC_SE"; cov "5.0";',
        'chr2\tconfluence\texon\t1001\t1400\t.\t+\t.\tgene_id "G1"; transcript_id "C_LNC_SE";',
        # Partial SE overlap 0.30 -> masked weight=0.0
        f"#!feat\tC_PART_SE\t1.0\t{g_str}\t{t1_str}",
        'chr2\tconfluence\ttranscript\t1001\t1150\t.\t+\t.\tgene_id "G2"; transcript_id "C_PART_SE"; cov "2.0";',
        'chr2\tconfluence\texon\t1001\t1150\t.\t+\t.\tgene_id "G2"; transcript_id "C_PART_SE";',
        # 4-isoform PC match -> weight = 0.5
        f"#!feat\tC_PC_MULTI\t1.0\t{g_str}\t{t2_str}",
        'chr2\tconfluence\ttranscript\t5001\t5600\t.\t+\t.\tgene_id "G3"; transcript_id "C_PC_MULTI"; cov "10.0";',
        'chr2\tconfluence\texon\t5001\t5200\t.\t+\t.\tgene_id "G3"; transcript_id "C_PC_MULTI";',
        'chr2\tconfluence\texon\t5401\t5600\t.\t+\t.\tgene_id "G3"; transcript_id "C_PC_MULTI";',
        # PacBio-matched novel chain -> weight = 0.0
        f"#!feat\tC_PB_NOVEL\t1.0\t{g_str}\t{t2_str}",
        'chr2\tconfluence\ttranscript\t8001\t8400\t.\t+\t.\tgene_id "G4"; transcript_id "C_PB_NOVEL"; cov "4.0";',
        'chr2\tconfluence\texon\t8001\t8100\t.\t+\t.\tgene_id "G4"; transcript_id "C_PB_NOVEL";',
        'chr2\tconfluence\texon\t8301\t8400\t.\t+\t.\tgene_id "G4"; transcript_id "C_PB_NOVEL";',
        # True multi-exon FP -> weight = 1.0
        f"#!feat\tC_TRUE_FP\t1.0\t{g_str}\t{t2_str}",
        'chr2\tconfluence\ttranscript\t11001\t11400\t.\t+\t.\tgene_id "G5"; transcript_id "C_TRUE_FP"; cov "1.0";',
        'chr2\tconfluence\texon\t11001\t11100\t.\t+\t.\tgene_id "G5"; transcript_id "C_TRUE_FP";',
        'chr2\tconfluence\texon\t11301\t11400\t.\t+\t.\tgene_id "G5"; transcript_id "C_TRUE_FP";',
    ]
    cands_gtf.write_text("\n".join(c_lines) + "\n", encoding="utf-8")

    rs = real_data.extract_real_scorer_samples(
        cohort={"cell_line": "testis", "group": "testis_pure_rna_total", "pacbio_gtfs": [str(pacbio_gtf)]},
        candidates_gtf=cands_gtf,
        truth_by_chrom=truth_by_chrom,
        rna_bams=[],
        rna_calibs=[],
        nasc_sources=[],
        fasta_provider=None,
        rng=np.random.default_rng(11),
        sample_regime_fn=lambda _r, _a: "rna_only",
    )
    recs = rs["train"]
    assert len(recs) == 5
    by_exons = {tuple(r["exons"]): r for r in recs}

    r_lnc = by_exons[((1000, 1400),)]
    assert float(r_lnc["label"]) == pytest.approx(1.0)
    assert float(r_lnc["sample_weight"]) == pytest.approx(1.0)
    assert r_lnc["exon_coords"].dtype == np.int32
    assert r_lnc["exon_coords"].shape == (1, 2)
    assert r_lnc["exon_coords"].tolist() == [[1000, 1400]]

    r_part = by_exons[((1000, 1150),)]
    assert float(r_part["label"]) == pytest.approx(0.0)
    assert float(r_part["sample_weight"]) == pytest.approx(0.0)

    r_pc = by_exons[((5000, 5200), (5400, 5600))]
    assert float(r_pc["label"]) == pytest.approx(1.0)
    # Uniform 1.0 weight (no 1/sqrt(n_iso) high-isoform downweighting)
    assert float(r_pc["sample_weight"]) == pytest.approx(1.0)
    assert r_pc["exon_coords"].tolist() == [[5000, 5200], [5400, 5600]]

    r_pb = by_exons[((8000, 8100), (8300, 8400))]
    assert float(r_pb["label"]) == pytest.approx(0.0)
    assert float(r_pb["sample_weight"]) == pytest.approx(0.0)

    r_fp = by_exons[((11000, 11100), (11300, 11400))]
    assert float(r_fp["label"]) == pytest.approx(0.0)
    assert float(r_fp["sample_weight"]) == pytest.approx(1.0)

    # Verify 25% SE-only locus subsampling cap is lifted when max_candidates is set
    cap_gtf = tmp_path / "cap_cands.gtf"
    cap_lines: List[str] = []
    for i in range(40):
        base = 20_000 + i * 2_000
        tid = f"M_{i}"
        cap_lines.append(f"#!feat\t{tid}\t1.0\t{g_str}\t{t2_str}")
        cap_lines.append(f'chr2\tconfluence\ttranscript\t{base}\t{base+500}\t.\t+\t.\tgene_id "GM{i}"; transcript_id "{tid}"; cov "5.0";')
        cap_lines.append(f'chr2\tconfluence\texon\t{base}\t{base+150}\t.\t+\t.\tgene_id "GM{i}"; transcript_id "{tid}";')
        cap_lines.append(f'chr2\tconfluence\texon\t{base+350}\t{base+500}\t.\t+\t.\tgene_id "GM{i}"; transcript_id "{tid}";')
    for i in range(40):
        base = 200_000 + i * 2_000
        tid = f"S_{i}"
        cap_lines.append(f"#!feat\t{tid}\t1.0\t{g_str}\t{t1_str}")
        cap_lines.append(f'chr2\tconfluence\ttranscript\t{base}\t{base+400}\t.\t+\t.\tgene_id "GS{i}"; transcript_id "{tid}"; cov "5.0";')
        cap_lines.append(f'chr2\tconfluence\texon\t{base}\t{base+400}\t.\t+\t.\tgene_id "GS{i}"; transcript_id "{tid}";')
    cap_gtf.write_text("\n".join(cap_lines) + "\n", encoding="utf-8")

    rs_cap = real_data.extract_real_scorer_samples(
        cohort={"cell_line": "A549"},
        candidates_gtf=cap_gtf,
        truth_by_chrom={},
        rna_bams=[],
        rna_calibs=[],
        nasc_sources=[],
        fasta_provider=None,
        rng=np.random.default_rng(12),
        sample_regime_fn=lambda _r, _a: "rna_only",
        max_candidates=40,
    )
    se_kept = sum(1 for r in rs_cap["train"] if len(r["exons"]) == 1)
    # Previously capped at 25% (=10). With cap lifted, SE share should be >= 40% (>=16 of 40)
    assert se_kept >= 16, f"Expected lifted SE cap (>=16 of 40), got {se_kept}"


# ---------------------------------------------------------------------------
# 5. Anti-Leakage Guard in Scorer Pools & Shards + rna_mu_bgs / pre_mrna_ratio plumbing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_chrom", ["chr1", "chr10", "chrX"])
def test_scorer_anti_leakage_rejects_test_chroms(tmp_path: Path, bad_chrom: str):
    cands_gtf = tmp_path / "bad_cands.gtf"
    cands_gtf.write_text(
        f'{bad_chrom}\tconfluence\texon\t1001\t1400\t.\t+\t.\tgene_id "G1"; transcript_id "T1";\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="ANTI-LEAKAGE"):
        real_data.extract_real_scorer_samples(
            cohort={"cell_line": "A549"},
            candidates_gtf=cands_gtf,
            truth_by_chrom={},
            rna_bams=[],
            rna_calibs=[],
            nasc_sources=[],
            fasta_provider=None,
            rng=np.random.default_rng(1),
            sample_regime_fn=lambda _r, _a: "rna_only",
        )

    bad_rec = {
        "tokens": np.zeros((1, PATH_TOKEN_DIM), dtype=np.float32),
        "global_feats": np.zeros(PATH_GLOBAL_DIM, dtype=np.float32),
        "locus_bg_ratio": np.float32(1.0),
        "label": np.float32(0.0),
        "sample_weight": np.float32(1.0),
        "chrom": bad_chrom,
        "locus_id": 0,
    }
    with pytest.raises((AssertionError, ValueError), match="ANTI-LEAKAGE"):
        prepare_shards.write_scorer_shards(tmp_path, "train", [bad_rec])


@pytest.mark.parametrize("heldout", ["GM12878", "HepG2", "brain_cortex", "heart", "liver"])
def test_scorer_anti_leakage_rejects_heldout_tissues(tmp_path: Path, heldout: str):
    cands_gtf = tmp_path / "ok_cands.gtf"
    cands_gtf.write_text(
        'chr2\tconfluence\texon\t1001\t1400\t.\t+\t.\tgene_id "G1"; transcript_id "T1";\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="ANTI-LEAKAGE"):
        real_data.extract_real_scorer_samples(
            cohort={"cell_line": heldout},
            candidates_gtf=cands_gtf,
            truth_by_chrom={},
            rna_bams=[],
            rna_calibs=[],
            nasc_sources=[],
            fasta_provider=None,
            rng=np.random.default_rng(1),
            sample_regime_fn=lambda _r, _a: "rna_only",
        )


def test_real_scorer_passes_rna_mu_bgs_and_pre_mrna_ratios_from_rust_calib(tmp_path: Path, monkeypatch):
    captured_calls: List[Dict[str, Any]] = []
    orig_extract = real_data.extract_path_scorer_features

    def spy_extract(**kwargs: Any):
        captured_calls.append({"rna_mu_bgs": kwargs.get("rna_mu_bgs"), "rna_pre_mrna_ratios": kwargs.get("rna_pre_mrna_ratios")})
        return orig_extract(**kwargs)

    monkeypatch.setattr(real_data, "extract_path_scorer_features", spy_extract)

    calib_json = tmp_path / "calib.json"
    calib_json.write_text(
        json.dumps(
            {
                "rna": [
                    {"sample_name": "testis_total", "strand_mode": "Rf", "mu_bg": 0.031, "pre_mrna_ratio": 0.14, "norm_factor": 11.0}
                ],
                "nascent": [],
            }
        ),
        encoding="utf-8",
    )
    cands_gtf = tmp_path / "cands_no_feat.gtf"
    cands_gtf.write_text(
        'chr2\tconfluence\ttranscript\t1001\t1500\t.\t+\t.\tgene_id "G1"; transcript_id "T1";\n'
        'chr2\tconfluence\texon\t1001\t1200\t.\t+\t.\tgene_id "G1"; transcript_id "T1";\n'
        'chr2\tconfluence\texon\t1301\t1500\t.\t+\t.\tgene_id "G1"; transcript_id "T1";\n',
        encoding="utf-8",
    )
    truth_gtf = tmp_path / "truth.gtf"
    truth_gtf.write_text(
        'chr2\tHAVANA\texon\t1001\t1200\t.\t+\t.\tgene_id "GT1"; transcript_id "TT1";\n'
        'chr2\tHAVANA\texon\t1301\t1500\t.\t+\t.\tgene_id "GT1"; transcript_id "TT1";\n',
        encoding="utf-8",
    )
    truth_by_chrom = real_data.parse_gtf_transcripts(truth_gtf)

    # Mock _measure_candidate_bam_stats so we test BAM-less fallback plumbing cleanly
    def fake_measure(cand, rna_bams, rna_calibs, cache=None):
        k = len(cand["exons"])
        n = max(1, len(rna_calibs))
        return (
            np.ones((k, n), dtype=np.float32) * 5.0,
            np.ones((k, n), dtype=np.float32) * 0.2,
            np.ones((k, n), dtype=np.float32) * 0.05,
            [10.0] * max(0, k - 1),
            [1.5] * max(0, k - 1),
            [1.0] * max(0, k - 1),
            [1.0] * max(0, k - 1),
            [5.0] * n,
            [0.95] * n,
            np.array([float(c["mu_bg"]) for c in rna_calibs], dtype=np.float32),
            2.0,
            2.0,
        )

    monkeypatch.setattr(real_data, "_measure_candidate_bam_stats", fake_measure)
    rs = real_data.extract_real_scorer_samples(
        cohort={"cell_line": "testis", "rust_calib_json": str(calib_json)},
        candidates_gtf=cands_gtf,
        truth_by_chrom=truth_by_chrom,
        rna_bams=[],
        rna_calibs=[],
        nasc_sources=[],
        fasta_provider=None,
        rng=np.random.default_rng(0),  # ensures augment_hard_negatives triggers or normal runs
        sample_regime_fn=lambda _r, _a: "rna_only",
        augment_hard_negatives=True,
    )
    assert len(rs["train"]) >= 1
    assert len(captured_calls) >= 1
    for call in captured_calls:
        assert call["rna_mu_bgs"] == pytest.approx([0.031])
        assert call["rna_pre_mrna_ratios"] == pytest.approx([0.14])


# ---------------------------------------------------------------------------
# 6. PathScorerNet Dual-Head Training & Masked Loss (sample_weight == 0.0 -> 0 grad)
# ---------------------------------------------------------------------------


def test_train_scorer_dual_head_gradients_masked_loss_and_legacy_fallback(tmp_path: Path):
    # (a) Legacy shard without sample_weights loads weight=1.0
    legacy_path = tmp_path / "scorer_train_000.npz"
    np.savez_compressed(
        legacy_path,
        tokens=np.zeros((2, 3, PATH_TOKEN_DIM), dtype=np.float32),
        token_mask=np.array([[True, True, True], [True, False, False]], dtype=bool),
        global_feats=np.zeros((2, PATH_GLOBAL_DIM), dtype=np.float32),
        locus_bg_ratio=np.ones((2,), dtype=np.float32),
        labels=np.array([1.0, 0.0], dtype=np.float32),
        chroms=np.array(["chr2", "chr2"]),
        locus_ids=np.array([0, 0], dtype=np.int32),
    )
    ds_leg = train_scorer.ScorerShardDataset([legacy_path], "train")
    assert len(ds_leg) == 2
    batch = train_scorer.collate_locus_batch([ds_leg[0], ds_leg[1]])
    assert len(batch) == 8
    assert torch.allclose(batch[6], torch.ones((1, 2), dtype=torch.float32))
    assert batch[7].shape == (1, 2, 2, PAIR_REL_DIM)

    # (b) Dual-head + pair_bias gradients & exact zero gradient for sample_weight == 0.0
    rng = np.random.default_rng(42)
    with torch.enable_grad():
        model = PathScorerNet(use_se_head=True, use_pair_bias=True)
        model.train()

        tok = torch.from_numpy(rng.normal(0.0, 0.5, size=(2, 4, 3, PATH_TOKEN_DIM)).astype(np.float32))
        tmask = torch.zeros((2, 4, 3), dtype=torch.bool)
        gf = torch.from_numpy(rng.uniform(0.0, 1.0, size=(2, 4, PATH_GLOBAL_DIM)).astype(np.float32))
        # Locus 0: cand 0 = K=3 pos, cand 1 = K=3 neg (w=1.0), cand 2 = K=1 pos, cand 3 = K=1 neg (w=1.0)
        # Locus 1: cand 0 = K=1 pos, cand 1 = K=1 neg (w=1.0)
        tmask[0, 0, :3] = True
        tmask[0, 1, :3] = True
        tmask[0, 2, :1] = True
        tmask[0, 3, :1] = True
        tmask[1, 0, :1] = True
        tmask[1, 1, :1] = True
        gf[0, 0, 19] = 0.0
        gf[0, 1, 19] = 0.0
        gf[0, 2, 19] = 1.0
        gf[0, 3, 19] = 1.0
        gf[1, 0, 19] = 1.0
        gf[1, 1, 19] = 1.0

        lmask = torch.tensor([[True, True, True, True], [True, True, False, False]], dtype=torch.bool)
        y = torch.tensor([[1.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
        sw = torch.tensor([[1.0, 1.0, 2.0, 1.0], [2.0, 1.0, 0.0, 0.0]], dtype=torch.float32)
        pr = torch.from_numpy(rng.uniform(-0.5, 1.0, size=(2, 4, 4, PAIR_REL_DIM)).astype(np.float32))

        raw_logit, _ = model(tok, gf, token_mask=tmask, locus_mask=lmask, pair_rel=pr)
        loss, parts = train_scorer.scorer_locus_loss(
            raw_logit, y, lmask, sample_weights=sw, token_mask=tmask, global_feats=gf
        )
        assert math.isfinite(float(loss.item()))
        loss.backward()
        assert model.head.weight.grad is not None and torch.any(model.head.weight.grad != 0)
        assert model.se_head.out.weight.grad is not None and torch.any(model.se_head.out.weight.grad != 0)
        assert (
            model.locus_enc[0].pair_bias.weight.grad is not None
            and torch.any(model.locus_enc[0].pair_bias.weight.grad != 0)
        )
        assert "se_loss" in parts and "multi_loss" in parts

        # Check sample_weight == 0.0 contributes exact zero gradient!
        model.zero_grad()
        adj_probe = torch.tensor([[2.5, -1.5, 3.0, -2.0]], dtype=torch.float32, requires_grad=True)
        y_probe = torch.tensor([[0.0, 0.0, 1.0, 0.0]], dtype=torch.float32)
        lmask_probe = torch.ones((1, 4), dtype=torch.bool)
        tmask_probe = torch.tensor([[[True, True], [True, False], [True, False], [True, False]]], dtype=torch.bool)
        # Candidate 0 (PacBio masked K=2) and Candidate 1 (partial SE masked K=1) both have sw == 0.0
        sw_probe = torch.tensor([[0.0, 0.0, 2.0, 1.0]], dtype=torch.float32)
        gf_probe = torch.zeros((1, 4, PATH_GLOBAL_DIM), dtype=torch.float32)
        gf_probe[0, 1:, 19] = 1.0

        loss_m, _ = train_scorer.scorer_locus_loss(
            adj_probe, y_probe, lmask_probe, sample_weights=sw_probe, token_mask=tmask_probe, global_feats=gf_probe
        )
        loss_m.backward()
        assert adj_probe.grad is not None
        assert adj_probe.grad[0, 0].item() == pytest.approx(0.0, abs=1e-9)
        assert adj_probe.grad[0, 1].item() == pytest.approx(0.0, abs=1e-9)
        assert abs(adj_probe.grad[0, 2].item()) > 0.0 or abs(adj_probe.grad[0, 3].item()) > 0.0


# ---------------------------------------------------------------------------
# 7. calibrate_and_export.py: Standalone --scorer-ckpt, Dual Temps, SE_MIN_TAU Sweep
# ---------------------------------------------------------------------------


def test_calibrate_and_export_dual_head_standalone_and_se_tau_sweep(tmp_path: Path):
    rng = np.random.default_rng(1234)
    n_cands = 48
    max_k = 3
    tokens = rng.normal(0.0, 0.8, size=(n_cands, max_k, PATH_TOKEN_DIM)).astype(np.float32)
    tmask = np.zeros((n_cands, max_k), dtype=bool)
    gfeats = rng.normal(0.0, 0.5, size=(n_cands, PATH_GLOBAL_DIM)).astype(np.float32)
    labels = np.zeros((n_cands,), dtype=np.float32)
    sample_weights = np.ones((n_cands,), dtype=np.float32)
    locus_ids = np.arange(n_cands, dtype=np.int32) // 2

    for i in range(n_cands):
        is_se = i >= 24
        if is_se:
            tmask[i, :1] = True
            gfeats[i, 19] = 1.0
            is_pos = (i % 3) == 0
        else:
            tmask[i, :3] = True
            gfeats[i, 19] = 0.0
            is_pos = (i % 2) == 0
        labels[i] = 1.0 if is_pos else 0.0
        # Give clean signal with a couple ambiguous examples so T* and se_T* have interior optima
        sig = 2.0 if is_pos else -2.0
        if i in (0, 1, 24, 26):
            sig = -sig
        tokens[i, 0, 1] = sig
        gfeats[i, 4] = sig
        if i == 25:
            sample_weights[i] = 0.0
            labels[i] = 0.0

    shard_dir = tmp_path / "scorer_shards"
    shard_dir.mkdir()
    np.savez_compressed(
        shard_dir / "scorer_val_000.npz",
        tokens=tokens,
        token_mask=tmask,
        global_feats=gfeats,
        locus_bg_ratio=np.ones((n_cands,), dtype=np.float32),
        labels=labels,
        sample_weights=sample_weights,
        chroms=np.array(["chr8"] * 24 + ["chr12"] * 24),
        locus_ids=locus_ids,
    )

    pnet = PathScorerNet(use_se_head=True)
    # Align head & se_head cleanly with the encoded embeddings at distinct logit scales so T* != se_T*
    pnet.eval()
    with torch.no_grad():
        h_all = pnet._encode_candidates(torch.from_numpy(tokens), torch.from_numpy(gfeats), token_mask=torch.from_numpy(tmask))
        m_pos = (labels[:24] > 0.5)
        s_pos = (labels[24:] > 0.5) & (sample_weights[24:] > 0.0)
        s_neg = (labels[24:] < 0.5) & (sample_weights[24:] > 0.0)
        d_multi = h_all[:24][m_pos].mean(dim=0) - h_all[:24][~m_pos].mean(dim=0)
        d_multi = d_multi / d_multi.norm().clamp(min=1e-6)
        pnet.head.weight.copy_((d_multi * 8.0).unsqueeze(0))
        pnet.head.bias.zero_()
        # For se_head, orient se_head.fc1[0] along d_se and se_head.out along row 0 with smaller scale
        d_se = h_all[24:][s_pos].mean(dim=0) - h_all[24:][s_neg].mean(dim=0)
        d_se = d_se / d_se.norm().clamp(min=1e-6)
        pnet.se_head.ln.weight.fill_(1.0)
        pnet.se_head.ln.bias.zero_()
        pnet.se_head.fc1.weight.zero_()
        pnet.se_head.fc1.bias.zero_()
        pnet.se_head.fc1.weight[0].copy_(d_se * 0.8)
        pnet.se_head.fc1.bias[0] = 0.5
        pnet.se_head.out.weight.zero_()
        pnet.se_head.out.weight[0, 0] = 0.6
        pnet.se_head.out.bias.zero_()
    ckpt_path = tmp_path / "scorer_best.pt"
    torch.save({"model_state": pnet.state_dict()}, ckpt_path)

    scorer_out = tmp_path / "path_scorer_net.bin"
    rep_out = tmp_path / "calib_report.json"

    rc = calibrate_and_export.main(
        [
            "--shard-dir",
            str(shard_dir),
            "--scorer-ckpt",
            str(ckpt_path),
            "--scorer-out",
            str(scorer_out),
            "--out-report",
            str(rep_out),
        ]
    )
    assert rc == 0
    assert scorer_out.is_file()
    report = json.loads(rep_out.read_text(encoding="utf-8"))
    assert "path_scorer_net" in report["weights"]
    assert "boundary_net" not in report["weights"]
    assert report["weights"]["path_scorer_net"]["tensors"] == 73
    assert "se_temperature" in report["scorer_val_calibrated_fp16"]
    assert "scorer_val_se_calibrated_fp16" in report
    assert "se_min_tau_sweep" in report
    assert "bayes_ef1_alpha_sweep" in report
    alpha_sw = report["bayes_ef1_alpha_sweep"]
    assert 0.50 <= alpha_sw["best_alpha"] <= 1.00
    assert len(alpha_sw["sweep"]) == 11
    assert "best_expected_f1" in alpha_sw
    assert abs(
        report["scorer_val_calibrated_fp16"]["temperature"]
        - report["scorer_val_calibrated_fp16"]["se_temperature"]
    ) > 0.1
    sweep = report["se_min_tau_sweep"]
    assert 0.15 <= sweep["best_se_min_tau"] <= 0.50
    assert "best_se_f1" in sweep and "best_se_pr" in sweep

    # Verify CFLW reload matches eval_fp16_parity_mode within < 1e-3 on BOTH heads + pair_bias
    sd = load_cflw_fp16(scorer_out)
    assert "se_head.out.weight" in sd and "se_temperature" in sd
    assert "locus_enc.0.pair_bias.weight" in sd
    p_loaded = PathScorerNet(use_se_head=True, use_pair_bias=True)
    p_loaded.load_state_dict(sd, strict=True)
    p_ref = eval_fp16_parity_mode(p_loaded)
    with torch.no_grad():
        r_ref, s_ref = p_ref(torch.from_numpy(tokens), torch.from_numpy(gfeats), token_mask=torch.from_numpy(tmask))
        r_lod, s_lod = p_loaded(torch.from_numpy(tokens), torch.from_numpy(gfeats), token_mask=torch.from_numpy(tmask))
    assert float(torch.max(torch.abs(r_ref - r_lod)).item()) < 1e-3
    assert float(torch.max(torch.abs(s_ref - s_lod)).item()) < 1e-3
    assert report["parity"]["scorer_cflw_roundtrip_max_abs"] < 1e-3

    # Verify --fit-se-bias-only preserves folded_delta_b == 0.0 on multi-exon while fitting SE bias
    scorer_se_only = tmp_path / "path_scorer_se_only.bin"
    rep_se_only = tmp_path / "calib_se_only.json"
    rc_se = calibrate_and_export.main(
        [
            "--shard-dir",
            str(shard_dir),
            "--scorer-ckpt",
            str(ckpt_path),
            "--scorer-out",
            str(scorer_se_only),
            "--out-report",
            str(rep_se_only),
            "--fit-se-bias-only",
        ]
    )
    assert rc_se == 0
    rep_se = json.loads(rep_se_only.read_text(encoding="utf-8"))
    assert rep_se["scorer_val_calibrated_fp16"]["folded_delta_b"] == pytest.approx(0.0, abs=1e-9)
    assert abs(rep_se["scorer_val_calibrated_fp16"]["folded_se_delta_b"]) > 1e-4
    assert rep_se["scorer_val_calibrated_fp16"]["se_pooled_align_shift"] == pytest.approx(0.0, abs=1e-9)

    # Verify --align-se-pooled-aucpr runs cleanly and does not degrade Val pooled AUC-PR
    scorer_align = tmp_path / "path_scorer_align.bin"
    rep_align_p = tmp_path / "calib_align.json"
    rc_al = calibrate_and_export.main(
        [
            "--shard-dir",
            str(shard_dir),
            "--scorer-ckpt",
            str(ckpt_path),
            "--scorer-out",
            str(scorer_align),
            "--out-report",
            str(rep_align_p),
            "--fit-se-bias-only",
            "--align-se-pooled-aucpr",
        ]
    )
    assert rc_al == 0
    rep_al = json.loads(rep_align_p.read_text(encoding="utf-8"))
    assert rep_al["scorer_val_calibrated_fp16"]["folded_delta_b"] == pytest.approx(0.0, abs=1e-9)
    assert -0.4001 <= rep_al["scorer_val_calibrated_fp16"]["se_pooled_align_shift"] <= 0.6001
    assert rep_al["scorer_val_calibrated_fp16"]["auc_pr"] >= rep_se["scorer_val_calibrated_fp16"]["auc_pr"] - 1e-3

    # Verify high-expression SE positive upweighting (y_se >= 0.5 and g[6] >= 7.0 -> mult=2.0)
    adj_se_t = torch.tensor([0.5, 0.5, -0.5], dtype=torch.float32)
    y_se_t = torch.tensor([1.0, 1.0, 0.0], dtype=torch.float32)
    gf_se_t = torch.zeros((3, PATH_GLOBAL_DIM), dtype=torch.float32)
    gf_se_t[0, 6] = 7.5
    gf_se_t[1, 6] = 2.0
    m_se = train_scorer._compute_se_hard_neg_multipliers(adj_se_t, y_se_t, None, gf_se_t)
    assert m_se[0].item() == pytest.approx(2.0)
    assert m_se[1].item() == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 8. prepare_shards.py::write_boundary_shards persists coarse_state_mask
# ---------------------------------------------------------------------------


def test_write_boundary_shards_persists_coarse_state_mask(tmp_path: Path):
    mask0 = np.ones(512, dtype=np.float32)
    mask0[100:120] = 0.0
    c_rec = {
        "coarse_x": np.zeros((16, 512), dtype=np.float32),
        "coarse_tss": np.zeros(512, dtype=np.float32),
        "coarse_tes": np.zeros(512, dtype=np.float32),
        "coarse_ttz": np.zeros(512, dtype=np.float32),
        "coarse_split": np.zeros(512, dtype=np.float32),
        "coarse_state": np.zeros(512, dtype=np.int64),
        "coarse_state_mask": mask0,
        "coarse_has_nascent": np.float32(1.0),
        "chrom": "chr8",
    }
    metas = prepare_shards.write_boundary_shards(tmp_path, "val", [c_rec], [])
    assert len(metas) == 1
    with np.load(tmp_path / metas[0]["path"], allow_pickle=False) as d:
        assert "coarse_state_mask" in d
        assert np.allclose(d["coarse_state_mask"][0], mask0)


def test_process_real_cohorts_wires_rust_calib_total_rna_expansion_and_anti_leakage(tmp_path: Path):
    import pysam

    def write_bam(path: Path, chrom: str, reads: List[Tuple[int, int]]) -> None:
        header = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": chrom, "LN": 20000}]}
        unsorted = path.with_suffix(".unsorted.bam")
        with pysam.AlignmentFile(unsorted, "wb", header=header) as out:
            for i, (s, e) in enumerate(reads):
                a = pysam.AlignedSegment()
                a.query_name = f"r{i}"
                a.query_sequence = "A" * (e - s)
                a.flag = 0x1 | 0x10 | 0x40  # RF plus strand
                a.reference_id = 0
                a.reference_start = s
                a.mapping_quality = 60
                a.cigar = [(0, e - s)]
                a.query_qualities = pysam.qualitystring_to_array("I" * (e - s))
                out.write(a)
        pysam.sort("-o", str(path), str(unsorted))
        unsorted.unlink(missing_ok=True)
        pysam.index(str(path))

    bam_polya = tmp_path / "testis_polya.bam"
    bam_total = tmp_path / "testis_rna_total.bam"
    reads = [(pos, pos + 50) for pos in range(2000, 2460, 10) for _ in range(3)]
    write_bam(bam_polya, "chr2", reads)
    write_bam(bam_total, "chr2", reads)

    calib_json = tmp_path / "rust_calib.json"
    calib_json.write_text(
        json.dumps(
            {
                "rna": [
                    {"sample_name": "testis_polya", "strand_mode": "Rf", "mu_bg": 0.04, "pre_mrna_ratio": 0.015, "norm_factor": 12.0},
                    {"sample_name": "testis_rna_total", "strand_mode": "Rf", "mu_bg": 0.05, "pre_mrna_ratio": 0.14, "norm_factor": 9.0},
                ],
                "nascent": [],
            }
        ),
        encoding="utf-8",
    )
    truth_gtf = tmp_path / "truth.gtf"
    truth_gtf.write_text(
        'chr2\tHAVANA\texon\t2001\t2500\t.\t+\t.\tgene_id "G1"; transcript_id "T1"; gene_type "lncRNA";\n',
        encoding="utf-8",
    )
    cands_gtf = tmp_path / "cands.gtf"
    g_str = ",".join(["0.0"] * PATH_GLOBAL_DIM)
    t_str = ",".join(["0.0"] * PATH_TOKEN_DIM)
    cands_gtf.write_text(
        f"#!feat\tC1\t1.0\t{g_str}\t{t_str}\n"
        'chr2\tconfluence\ttranscript\t2001\t2500\t.\t+\t.\tgene_id "G1"; transcript_id "C1"; cov "8.0";\n'
        'chr2\tconfluence\texon\t2001\t2500\t.\t+\t.\tgene_id "G1"; transcript_id "C1";\n',
        encoding="utf-8",
    )

    coarse, _fine, scorer = prepare_shards.process_real_cohorts(
        [
            {
                "cell_line": "testis",
                "truth_gtf": str(truth_gtf),
                "candidates_gtf": str(cands_gtf),
                "rna_bams": [str(bam_polya), str(bam_total)],
                "rust_calib_json": str(calib_json),
            }
        ],
        np.random.default_rng(123),
        max_loci=4,
    )
    # Mixed + pure_total_rna boundary groups both contribute coarse windows with coarse_state_mask
    assert len(coarse["train"]) == 2
    assert all("coarse_state_mask" in rec for rec in coarse["train"])
    assert len(scorer["train"]) == 1
    assert float(scorer["train"][0]["sample_weight"]) == pytest.approx(1.0)

    with pytest.raises(ValueError, match="ANTI-LEAKAGE"):
        prepare_shards.process_real_cohorts(
            [{"cell_line": "brain_cortex", "truth_gtf": str(truth_gtf)}],
            np.random.default_rng(123),
        )


def test_train_scorer_end_to_end_fits_dual_temperatures(tmp_path: Path):
    rng = np.random.default_rng(99)
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    for split, chroms in (("train", ["chr2"] * 8 + ["chr3"] * 8), ("val", ["chr8"] * 8 + ["chr12"] * 8)):
        n = len(chroms)
        toks = rng.normal(0.0, 0.5, size=(n, 2, PATH_TOKEN_DIM)).astype(np.float32)
        tmask = np.zeros((n, 2), dtype=bool)
        gf = rng.normal(0.0, 0.5, size=(n, PATH_GLOBAL_DIM)).astype(np.float32)
        y = np.zeros((n,), dtype=np.float32)
        sw = np.ones((n,), dtype=np.float32)
        for i in range(n):
            is_se = (i % 2) == 0
            tmask[i, : (1 if is_se else 2)] = True
            gf[i, 19] = 1.0 if is_se else 0.0
            y[i] = 1.0 if (i % 4) < 2 else 0.0
            toks[i, 0, 1] = 2.0 if y[i] > 0.5 else -2.0
        np.savez_compressed(
            shard_dir / f"scorer_{split}_000.npz",
            tokens=toks,
            token_mask=tmask,
            global_feats=gf,
            locus_bg_ratio=np.ones((n,), dtype=np.float32),
            labels=y,
            sample_weights=sw,
            chroms=np.asarray(chroms),
            locus_ids=np.arange(n, dtype=np.int32) // 2,
        )

    out_dir = tmp_path / "out"
    rc = train_scorer.main(
        [
            "--shard-dir",
            str(shard_dir),
            "--out-dir",
            str(out_dir),
            "--epochs",
            "2",
            "--num-workers",
            "0",
            "--no-amp",
        ]
    )
    assert rc == 0
    best = torch.load(out_dir / "scorer_best.pt", map_location="cpu", weights_only=True)
    assert "calibrated_temperature" in best
    assert "calibrated_se_temperature" in best
    assert "se_head.out.weight" in best["model_state"]


def test_giant_se_subfragment_masking_and_se_augment_and_monotonicity():
    # 1. >=1kb chunk contained >=80% inside giant >=5kb SE lncRNA is masked (w=0),
    # while small 190bp fragment of a 1kb SE gene stays negative (w>0).
    truth_se = {("chr11", "+"): [(10_000, 100_000)], ("chr2", "+"): [(1000, 2000)]}
    y_giant_chunk, w_giant_chunk = real_data._label_candidate_vs_truth(
        {"chrom": "chr11", "strand": "+", "exons": [(20_000, 25_000)], "introns": []},
        set(),
        truth_se,
    )
    assert y_giant_chunk == pytest.approx(0.0)
    assert w_giant_chunk == pytest.approx(0.0)

    y_small_frag, w_small_frag = real_data._label_candidate_vs_truth(
        {"chrom": "chr2", "strand": "+", "exons": [(1000, 1190)], "introns": []},
        set(),
        truth_se,
    )
    assert y_small_frag == pytest.approx(0.0)
    assert w_small_frag > 0.0

    # 2. SE augmentation drops g[1]/g[2] and g[9]/g[10] on SE only, never touching multi-exon rows.
    torch.manual_seed(7)
    tok = torch.zeros((1, 2, 2, PATH_TOKEN_DIM), dtype=torch.float32)
    tok[0, 0, 0, 0] = math.log1p(2000.0)
    tok[0, 0, 0, 3] = math.log1p(50.0)
    tmask = torch.tensor([[[True, False], [True, True]]], dtype=torch.bool)
    gf = torch.zeros((1, 2, PATH_GLOBAL_DIM), dtype=torch.float32)
    gf[0, :, 0] = 5.0
    gf[0, :, 1] = 4.5
    gf[0, :, 2] = 1.0
    gf[0, :, 9] = 0.8
    gf[0, :, 10] = 0.8
    gf[0, 0, 19] = 1.0
    gf[0, :, 20] = 1.0
    lmask = torch.ones((1, 2), dtype=torch.bool)
    sw = torch.ones((1, 2), dtype=torch.float32)
    gf_aug = train_scorer.augment_se_batch_for_training(
        tok, tmask, gf, lmask, sw, nonpolya_drop_prob=1.0, bound_drop_prob=1.0
    )
    assert float(gf_aug[0, 0, 1].item()) <= 1.25 + 1e-5
    assert float(gf_aug[0, 0, 2].item()) <= 0.5 + 1e-5
    assert min(float(gf_aug[0, 0, 9].item()), float(gf_aug[0, 0, 10].item())) < 0.35
    # Multi-exon row untouched
    assert torch.allclose(gf_aug[0, 1], gf[0, 1])

    # 3. Monotonicity loss is finite, non-negative, and differentiable w.r.t. se_head.
    with torch.enable_grad():
        model = PathScorerNet(use_se_head=True)
        raw_l, _ = model(tok, gf, token_mask=tmask, locus_mask=lmask)
        mloss = train_scorer.se_delta_mdl_monotonicity_loss(model, tok, tmask, gf, lmask, sw, raw_l)
        assert torch.isfinite(mloss) and float(mloss.item()) >= 0.0
        mloss.backward()
        assert model.se_head.out.weight.grad is not None


def test_freeze_backbone_for_se_preserves_me_weights_and_updates_se_head(tmp_path: Path):
    rng = np.random.default_rng(101)
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    for split, chroms in (("train", ["chr2"] * 8 + ["chr3"] * 8), ("val", ["chr8"] * 8 + ["chr12"] * 8)):
        n = len(chroms)
        toks = rng.normal(0.0, 0.5, size=(n, 2, PATH_TOKEN_DIM)).astype(np.float32)
        tmask = np.zeros((n, 2), dtype=bool)
        gf = rng.normal(0.0, 0.5, size=(n, PATH_GLOBAL_DIM)).astype(np.float32)
        y = np.zeros((n,), dtype=np.float32)
        sw = np.ones((n,), dtype=np.float32)
        for i in range(n):
            is_se = (i % 2) == 0
            tmask[i, : (1 if is_se else 2)] = True
            gf[i, 19] = 1.0 if is_se else 0.0
            gf[i, 6] = 3.0 if is_se else 1.0
            y[i] = 1.0 if (i % 4) < 2 else 0.0
            toks[i, 0, 1] = 2.0 if y[i] > 0.5 else -2.0
        np.savez_compressed(
            shard_dir / f"scorer_{split}_000.npz",
            tokens=toks,
            token_mask=tmask,
            global_feats=gf,
            locus_bg_ratio=np.ones((n,), dtype=np.float32),
            labels=y,
            sample_weights=sw,
            chroms=np.asarray(chroms),
            locus_ids=np.arange(n, dtype=np.int32) // 2,
        )

    init_model = PathScorerNet(use_se_head=True)
    init_ckpt = tmp_path / "init.pt"
    torch.save({"model_state": init_model.state_dict()}, init_ckpt)
    orig_head_w = init_model.head.weight.detach().clone()
    orig_tok_w = init_model.tok_proj.weight.detach().clone()

    out_dir = tmp_path / "frozen_out"
    rc = train_scorer.main(
        [
            "--shard-dir",
            str(shard_dir),
            "--out-dir",
            str(out_dir),
            "--init-from",
            str(init_ckpt),
            "--freeze-backbone-for-se",
            "--reinit-se-head",
            "--epochs",
            "2",
            "--lr",
            "1e-2",
            "--num-workers",
            "0",
            "--no-amp",
        ]
    )
    assert rc == 0
    best = torch.load(out_dir / "scorer_best.pt", map_location="cpu", weights_only=True)
    sd = best["model_state"]
    assert torch.equal(sd["head.weight"], orig_head_w)
    assert torch.equal(sd["tok_proj.weight"], orig_tok_w)
    assert "val_se_auc_pr" in best["val_metrics"]


# ---------------------------------------------------------------------------
# 9. PathScorerNet: tok[8] in [0,1], signed asinh g[6], g[29..36],
#    exon_coords shards, pair_rel collation, ME dropout aug, Val alpha sweep
# ---------------------------------------------------------------------------


def test_scorer_tok8_normalized_scale_in_synthetic_and_real_bam(tmp_path: Path):
    # 1. Synthetic generator tok[8] strictly in [0.0, 1.0]
    rng = np.random.default_rng(20261223)
    pos_ent: List[float] = []
    neg_ent: List[float] = []
    for i in range(100):
        _c, _f, s_list = prepare_shards._simulate_locus_boundary_and_paths(
            rng, chrom=f"chr{(i % 6) + 2}", split="train", cohort_size=4, regime="matched_joint"
        )
        for rec in s_list:
            toks = rec["tokens"]
            assert rec["global_feats"].shape == (PATH_GLOBAL_DIM,)
            assert "exon_coords" in rec and rec["exon_coords"].dtype == np.int32
            assert rec["exon_coords"].shape == (toks.shape[0], 2)
            for ei in range(toks.shape[0] - 1):
                ent = float(toks[ei, 8])
                assert 0.0 <= ent <= 1.0, f"Synthetic tok[8] out of [0, 1]: {ent}"
                if float(rec["label"]) >= 0.5:
                    pos_ent.append(ent)
                else:
                    neg_ent.append(ent)
    assert len(pos_ent) >= 30 and len(neg_ent) >= 30
    assert min(pos_ent) >= 0.35 - 1e-6 and max(pos_ent) <= 0.95 + 1e-6
    assert min(neg_ent) >= 0.0 and max(neg_ent) <= 0.55 + 1e-6

    # 2. Real BAM overhang entropy matches Rust H / ln(8) in [0.0, 1.0] across all 8 overhang buckets
    import pysam

    bam_path = tmp_path / "junc.bam"
    unsorted = tmp_path / "junc.unsorted.bam"
    header = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr2", "LN": 10000}]}
    # Create 8 spliced reads spanning intron [1000, 1500) with distinct min-overhangs hitting all 8 buckets
    ovhs = [1, 3, 5, 7, 10, 14, 20, 30]
    with pysam.AlignmentFile(unsorted, "wb", header=header) as out:
        for i, ov in enumerate(ovhs):
            a = pysam.AlignedSegment()
            a.query_name = f"s{i}"
            a.query_sequence = "A" * (2 * ov)
            a.flag = 0x1 | 0x10 | 0x40  # RF plus strand
            a.reference_id = 0
            a.reference_start = 1000 - ov
            a.mapping_quality = 60
            a.cigar = [(0, ov), (3, 500), (0, ov)]
            a.query_qualities = pysam.qualitystring_to_array("I" * (2 * ov))
            out.write(a)
    pysam.sort("-o", str(bam_path), str(unsorted))
    unsorted.unlink(missing_ok=True)
    pysam.index(str(bam_path))

    cand = {"chrom": "chr2", "strand": "+", "exons": [(900, 1000), (1500, 1600)], "introns": [(1000, 1500)]}
    calibs = [{"strand_mode": "rf", "mu_bg": 0.05, "norm_factor": 10.0}]
    res = real_data._measure_candidate_bam_stats(cand, [bam_path], calibs)
    j_ent = res[4]
    assert len(j_ent) == 1
    # Uniform across all 8 buckets -> exact H / ln(8) = 1.0
    assert j_ent[0] == pytest.approx(1.0, abs=1e-5)


def test_scorer_signed_asinh_g6_mechanistic_features_and_legacy_feat_padding(tmp_path: Path):
    toks, gf = extract_path_scorer_features(
        chrom="chr2",
        strand="+",
        exons=[(1000, 1200), (1600, 1800)],
        exon_cov=np.array([[20.0], [20.0]], dtype=np.float32),
        exon_cov_cv=np.array([[0.1], [0.1]], dtype=np.float32),
        exon_adj_intron_cov=np.array([[0.5], [0.5]], dtype=np.float32),
        junc_supports=[15.0],
        junc_overhang_entropies=[1.8],  # >1.0 must clamp to 1.0
        junc_phasing_ratios=[0.5],
        junc_active_sample_fracs=[1.0],
        weights_per_sample=[20.0],
        present_prob_per_sample=[0.95],
        tpm_per_sample=[100.0],
        rna_norms=[10.0],
        locus_bg_per_sample=[0.1],
        delta_mdl_on_removal=12.0,  # positive -> negative asinh(-6.0)
        p_tss=0.8,
        p_tes=0.8,
        has_nascent_locus=True,
        identifiability_score=0.65,
        safe_core_frac=0.75,
        phased_bubbles=1,
        total_bubbles=4,
        long_read_support=9.0,
        has_long_read_cohort=True,
        cotx_splicing_eff=0.82,
        relative_half_life=3.5,
    )
    assert toks[0, 8] == pytest.approx(1.0)
    assert gf.shape == (PATH_GLOBAL_DIM,)
    assert gf[6] == pytest.approx(math.asinh(-6.0), abs=1e-5)
    assert gf[29] == pytest.approx(0.65, abs=1e-6)
    assert gf[30] == pytest.approx(0.75, abs=1e-6)
    assert gf[31] == pytest.approx(0.25, abs=1e-6)
    assert gf[32] == pytest.approx(math.log1p(9.0), abs=1e-6)
    assert gf[33] == pytest.approx(1.0)
    assert gf[34] == pytest.approx(0.82, abs=1e-6)
    assert gf[35] == pytest.approx(math.log1p(3.5), abs=1e-6)

    # Legacy 29-dim #!feat pads mechanistic identifiability defaults (g[29:32]=1.0, g[32:36]=0.0)
    gtf_leg = tmp_path / "leg29.gtf"
    g29 = ",".join(["0.5"] * PATH_GLOBAL_LOCUS_DIM)
    t1 = ",".join(["0.1"] * PATH_TOKEN_DIM)
    gtf_leg.write_text(f"#!feat\tT_LEG\t1.0\t{g29}\t{t1}\n", encoding="utf-8")
    fmap = real_data.parse_gtf_feat_comments(gtf_leg)
    _, g_padded, _ = fmap["T_LEG"]
    assert g_padded.shape == (PATH_GLOBAL_DIM,)
    assert np.allclose(g_padded[:PATH_GLOBAL_LOCUS_DIM], 0.5)
    assert np.allclose(g_padded[29:32], 1.0)
    assert np.allclose(g_padded[32:36], 0.0)


def test_scorer_exon_coords_shard_pair_rel_collation_me_augment_and_val_alpha_sweep(tmp_path: Path):
    # 1. write_scorer_shards persists exon_coords + 36-dim global_feats; collate_locus_batch matches compute_locus_pair_relations
    ex0 = [(1000, 1200), (1500, 1700), (2000, 2200)]
    ex1 = [(1500, 1700), (2000, 2200)]
    ex2 = [(1520, 1680)]
    g0 = np.zeros(PATH_GLOBAL_DIM, dtype=np.float32)
    g1 = np.zeros(PATH_GLOBAL_DIM, dtype=np.float32)
    g2 = np.zeros(PATH_GLOBAL_DIM, dtype=np.float32)
    g0[4], g1[4], g2[4] = 4.0, 2.0, 1.0
    g2[19] = 1.0
    recs = [
        {
            "tokens": np.ones((3, PATH_TOKEN_DIM), dtype=np.float32),
            "global_feats": g0,
            "locus_bg_ratio": np.float32(1.0),
            "label": np.float32(1.0),
            "sample_weight": np.float32(1.0),
            "chrom": "chr8",
            "exon_coords": np.asarray(ex0, dtype=np.int32),
            "locus_id": 0,
        },
        {
            "tokens": np.ones((2, PATH_TOKEN_DIM), dtype=np.float32),
            "global_feats": g1,
            "locus_bg_ratio": np.float32(1.0),
            "label": np.float32(0.0),
            "sample_weight": np.float32(1.0),
            "chrom": "chr8",
            "exon_coords": np.asarray(ex1, dtype=np.int32),
            "locus_id": 0,
        },
        {
            "tokens": np.ones((1, PATH_TOKEN_DIM), dtype=np.float32),
            "global_feats": g2,
            "locus_bg_ratio": np.float32(1.0),
            "label": np.float32(0.0),
            "sample_weight": np.float32(1.0),
            "chrom": "chr8",
            "exon_coords": np.asarray(ex2, dtype=np.int32),
            "locus_id": 0,
        },
    ]
    metas = prepare_shards.write_scorer_shards(tmp_path, "val", recs)
    spath = tmp_path / metas[0]["path"]
    with np.load(spath, allow_pickle=False) as d:
        assert "exon_coords" in d
        assert d["exon_coords"].shape == (3, 3, 2)
        assert d["exon_coords"].dtype == np.int32
        assert d["global_feats"].shape == (3, PATH_GLOBAL_DIM)

    ds = train_scorer.ScorerShardDataset([spath], "val")
    batch = train_scorer.collate_locus_batch([ds[0], ds[1], ds[2]])
    pr_batch = batch[7][0].numpy()
    pr_exp = compute_locus_pair_relations([ex0, ex1, ex2], [4.0, 2.0, 1.0])
    assert np.allclose(pr_batch, pr_exp, atol=1e-6)
    # Verify exact structural entries
    assert pr_batch[1, 0, 0] == pytest.approx(0.5)  # 1 shared intron / 2 union introns
    assert pr_batch[1, 0, 1] == pytest.approx(1.0)  # ex1 is subchain of ex0
    assert pr_batch[0, 1, 2] == pytest.approx(1.0)  # ex0 is superchain of ex1
    assert pr_batch[2, 0, 1] == pytest.approx(1.0)  # SE ex2 overlaps exon of ex0

    # 2. Multi-exon sample-dropout augmentation (hetero 1-of-N and N=1 single-sample)
    torch.manual_seed(17)
    tok_me = torch.zeros((1, 3, 2, PATH_TOKEN_DIM), dtype=torch.float32)
    tok_me[0, :, 0, 6] = 1.0  # has_next on exon 0 for ME
    tok_me[0, 2, 0, 6] = 0.0  # SE has no next
    tok_me[0, :, 0, 11] = 0.9
    tok_me[0, :, 1, 11] = 0.0
    tmask_me = torch.tensor([[[True, True], [True, True], [True, False]]], dtype=torch.bool)
    gf_me = torch.zeros((1, 3, PATH_GLOBAL_DIM), dtype=torch.float32)
    gf_me[0, :, 1] = 3.5
    gf_me[0, :, 2] = 0.9
    gf_me[0, :, 5] = 0.7
    gf_me[0, :, 20] = 1.0  # multi-sample
    gf_me[0, 1, 20] = 0.0  # candidate 1 is already single-sample -> must stay untouched
    lmask_me = torch.ones((1, 3), dtype=torch.bool)
    sw_me = torch.ones((1, 3), dtype=torch.float32)

    tok_h, gf_h = train_scorer.augment_multi_exon_batch(
        tok_me, tmask_me, gf_me, lmask_me, sw_me, hetero_drop_prob=1.0, single_sample_prob=0.0
    )
    assert gf_h[0, 0, 1].item() == pytest.approx(0.0)
    assert 0.08 <= gf_h[0, 0, 2].item() <= 0.25
    assert tok_h[0, 0, 0, 11].item() == pytest.approx(gf_h[0, 0, 2].item())
    assert tok_h[0, 0, 1, 11].item() == pytest.approx(0.0)  # tok[6] == 0 untouched
    assert torch.allclose(gf_h[0, 1], gf_me[0, 1])  # single-sample untouched
    assert torch.allclose(gf_h[0, 2], gf_me[0, 2])  # SE untouched

    tok_s, gf_s = train_scorer.augment_multi_exon_batch(
        tok_me, tmask_me, gf_me, lmask_me, sw_me, hetero_drop_prob=0.0, single_sample_prob=1.0
    )
    assert gf_s[0, 0, 1].item() == pytest.approx(0.0)
    assert gf_s[0, 0, 2].item() == pytest.approx(1.0)
    assert gf_s[0, 0, 5].item() == pytest.approx(1.0)
    assert gf_s[0, 0, 20].item() == pytest.approx(0.0)
    assert tok_s[0, 0, 0, 11].item() == pytest.approx(1.0)
    assert torch.allclose(gf_s[0, 2], gf_me[0, 2])  # SE untouched

    # 2b. Sparse long-read dropout augmentation (whole-locus, per-candidate, and null LR flag)
    gf_lr = torch.zeros((2, 3, PATH_GLOBAL_DIM), dtype=torch.float32)
    gf_lr[0, :, 33] = 1.0  # locus 0: LR cohort
    gf_lr[0, 0, 32] = 2.5
    gf_lr[0, 1, 32] = 1.2
    gf_lr[0, 2, 32] = 0.0
    gf_lr[1, :, 33] = 0.0  # locus 1: non-LR cohort
    gf_lr[1, :, 32] = 0.0
    tok_lr = torch.zeros((2, 3, 2, PATH_TOKEN_DIM), dtype=torch.float32)
    tmask_lr = torch.ones((2, 3, 2), dtype=torch.bool)
    lmask_lr = torch.tensor([[True, True, True], [True, True, False]], dtype=torch.bool)
    sw_lr = torch.ones((2, 3), dtype=torch.float32)

    _, gf_loc_drop = train_scorer.augment_multi_exon_batch(
        tok_lr,
        tmask_lr,
        gf_lr,
        lmask_lr,
        sw_lr,
        hetero_drop_prob=0.0,
        single_sample_prob=0.0,
        lr_sparse_drop_prob=0.0,
        lr_locus_drop_prob=1.0,
        lr_null_flag_prob=0.0,
    )
    assert torch.all(gf_loc_drop[0, :, 32] == 0.0)
    assert torch.all(gf_loc_drop[0, :, 33] == 1.0)
    assert torch.all(gf_loc_drop[1, :, 33] == 0.0)

    _, gf_cand_drop = train_scorer.augment_multi_exon_batch(
        tok_lr,
        tmask_lr,
        gf_lr,
        lmask_lr,
        sw_lr,
        hetero_drop_prob=0.0,
        single_sample_prob=0.0,
        lr_sparse_drop_prob=1.0,
        lr_locus_drop_prob=0.0,
        lr_null_flag_prob=1.0,
    )
    assert torch.all(gf_cand_drop[0, :, 32] == 0.0)
    assert torch.all(gf_cand_drop[0, :, 33] == 1.0)
    assert torch.all(gf_cand_drop[1, :2, 33] == 1.0)
    assert gf_cand_drop[1, 2, 33].item() == pytest.approx(0.0)  # padding untouched
    assert torch.all(gf_cand_drop[1, :, 32] == 0.0)

    # 3. Signed asinh g[6] monotonicity loss works with negative g[6] and pair_rel
    with torch.enable_grad():
        m_pair = PathScorerNet(use_se_head=True, use_pair_bias=True)
        gf_neg = gf_me.clone()
        gf_neg[0, 2, 6] = -4.0
        pr_m = torch.zeros((1, 3, 3, PAIR_REL_DIM), dtype=torch.float32)
        pr_m[0, 0, 0, 0] = pr_m[0, 1, 1, 0] = pr_m[0, 2, 2, 0] = 1.0
        raw_m, _ = m_pair(tok_me, gf_neg, token_mask=tmask_me, locus_mask=lmask_me, pair_rel=pr_m)
        mloss = train_scorer.se_delta_mdl_monotonicity_loss(
            m_pair, tok_me, tmask_me, gf_neg, lmask_me, sw_me, raw_m, pair_rel=pr_m
        )
        assert torch.isfinite(mloss) and float(mloss.item()) >= 0.0
        mloss.backward()
        assert m_pair.se_head.out.weight.grad is not None

    # 4. Val Bayes Expected-F1 alpha sweep across [0.50 .. 1.00]
    probs_v = np.array([0.95, 0.90, 0.85, 0.72, 0.61, 0.42, 0.36, 0.28, 0.18, 0.08, 0.05], dtype=np.float64)
    labels_v = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    sw_res = calibrate_and_export.sweep_bayes_ef1_alpha_val(probs_v, labels_v)
    assert [r["alpha"] for r in sw_res["sweep"]] == [
        0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00
    ]
    assert 0.50 <= sw_res["best_alpha"] <= 1.00
    assert sw_res["best_f1"] >= 0.80
    assert sw_res["best_expected_f1"] > 0.0
    assert sw_res["n_multi_val"] == len(labels_v) and sw_res["n_multi_pos"] == 6


def test_unified_scorer_depth_modality_augmentations_and_e2e_train_calibrate(tmp_path: Path):
    torch.manual_seed(20261227)

    # 1. Depth-dropout, nascent-dropout, and FASTA-dropout augmentations on 48-dim globals
    gdim = 48
    tok = torch.zeros((2, 3, 3, PATH_TOKEN_DIM), dtype=torch.float32)
    tok[:, :, :, 0] = math.log1p(200.0)
    tok[:, :, :, 1] = math.log1p(2.0)
    tok[:, :, 0:2, 6] = 1.0  # internal junctions
    tok[:, :, 0:2, 7] = math.log1p(100.0)  # strong junction support
    tok[:, :, 0:2, 8] = 0.90  # overhang entropy
    tok[:, :, 0:2, 9] = 4.0  # canonical splice logodds
    tok[:, :, 0:2, 10] = 0.80  # phasing ratio
    tmask = torch.ones((2, 3, 3), dtype=torch.bool)
    lmask = torch.tensor([[True, True, True], [True, True, False]], dtype=torch.bool)
    sw = torch.ones((2, 3), dtype=torch.float32)
    gf = torch.zeros((2, 3, gdim), dtype=torch.float32)
    gf[:, :, 0] = 4.5
    gf[:, :, 3] = 2.0
    gf[:, :, 4] = 1.8
    gf[:, :, 6] = math.asinh(50.0)
    gf[:, :, 7] = 0.80
    gf[:, :, 9] = 0.85
    gf[:, :, 10] = 0.80
    gf[:, :, 11] = 3.2  # polya
    gf[:, :, 12] = 0.5  # atract
    gf[:, :, 13:18] = 1.0  # nascent active
    gf[:, :, 18] = 1.0  # has_fasta
    gf[:, :, 34:36] = 0.7  # kinetics
    gf[:, :, 36] = math.log1p(80.0)  # mapped_reads_m

    tok_d, gf_d = train_scorer.augment_depth_and_modality_batch(
        tok, tmask, gf, lmask, sw, depth_drop_prob=1.0, nascent_drop_prob=0.0, fasta_drop_prob=0.0
    )
    # Junction support tok[7], delta_mdl g[6], and mapped_reads_m g[36] must strictly thin
    assert float(tok_d[0, 0, 0, 7]) < float(tok[0, 0, 0, 7])
    assert float(gf_d[0, 0, 6]) < float(gf[0, 0, 6])
    assert float(gf_d[0, 0, 36]) < float(gf[0, 0, 36])
    # TPM g[0] stays invariant under depth thinning
    assert float(gf_d[0, 0, 0]) == pytest.approx(float(gf[0, 0, 0]))

    tok_m, gf_m = train_scorer.augment_depth_and_modality_batch(
        tok, tmask, gf, lmask, sw, depth_drop_prob=0.0, nascent_drop_prob=1.0, fasta_drop_prob=1.0
    )
    assert torch.all(gf_m[0, :, 13:18] == 0.0)
    assert torch.all(gf_m[0, :, 34:36] == 0.0)
    assert torch.all(gf_m[0, :, 11] == 0.0)
    assert torch.all(gf_m[0, :, 12] == 0.0)
    assert torch.all(gf_m[0, :, 18] == 0.0)
    assert torch.all(tok_m[0, :, :, 9] == 0.0)

    # Locus-coherent TPM scale jitter preserves sibling & replicate ratios and zero-entries
    gf_tpm = gf.clone()
    gf_tpm[0, 0, 0] = math.log1p(10.0)
    gf_tpm[0, 0, 1] = math.log1p(4.0)
    gf_tpm[0, 1, 0] = math.log1p(2.5)
    gf_tpm[0, 1, 1] = 0.0
    _, gf_t = train_scorer.augment_depth_and_modality_batch(
        tok, tmask, gf_tpm, lmask, sw, tpm_scale_prob=1.0
    )
    t00 = math.expm1(float(gf_t[0, 0, 0]))
    t01 = math.expm1(float(gf_t[0, 0, 1]))
    t10 = math.expm1(float(gf_t[0, 1, 0]))
    assert t00 / t10 == pytest.approx(10.0 / 2.5, rel=1e-4)
    assert t00 / t01 == pytest.approx(10.0 / 4.0, rel=1e-4)
    assert float(gf_t[0, 1, 1]) == 0.0
    assert torch.allclose(gf_t[:, :, 2:], gf_tpm[:, :, 2:])

    # 2. Mini E2E unified train_scorer.py -> calibrate_and_export.py roundtrip
    shard_dir = tmp_path / "shards"
    out_dir = tmp_path / "out"
    shard_dir.mkdir()
    rng = np.random.default_rng(42)
    train_recs: List[Dict[str, Any]] = []
    val_recs: List[Dict[str, Any]] = []
    for i in range(18):
        _, _, s_tr = prepare_shards._simulate_locus_boundary_and_paths(
            rng, chrom="chr2", split="train", cohort_size=2, regime="matched_joint"
        )
        train_recs.extend(s_tr)
    for i in range(10):
        _, _, s_va = prepare_shards._simulate_locus_boundary_and_paths(
            rng, chrom="chr8", split="val", cohort_size=2, regime="matched_joint"
        )
        val_recs.extend(s_va)
    prepare_shards.write_scorer_shards(shard_dir, "train", train_recs)
    prepare_shards.write_scorer_shards(shard_dir, "val", val_recs)

    rc_train = train_scorer.main(
        [
            "--shard-dir", str(shard_dir),
            "--out-dir", str(out_dir),
            "--epochs", "2",
            "--batch-loci", "8",
            "--num-workers", "0",
            "--unified",
            "--depth-drop", "0.35",
            "--rna-drop", "0.20",
            "--lr-sparse-drop", "0.40",
            "--se-mono-weight", "0.20",
            "--no-amp",
        ]
    )
    assert rc_train == 0
    best_pt = out_dir / "scorer_best.pt"
    assert best_pt.is_file()

    scorer_bin = out_dir / "unified_scorer.bin"
    calib_json = out_dir / "calib_report.json"
    rc_cal = calibrate_and_export.main(
        [
            "--shard-dir", str(shard_dir),
            "--scorer-ckpt", str(best_pt),
            "--scorer-out", str(scorer_bin),
            "--out-report", str(calib_json),
            "--fit-bias",
        ]
    )
    assert rc_cal == 0
    assert scorer_bin.is_file() and calib_json.is_file()
    sd = load_cflw_fp16(scorer_bin)
    assert len(sd) == 106
    reloaded = PathScorerNet.from_state_dict_config(sd)
    assert reloaded.is_unified()
    assert reloaded.has_multiview_pool()
    assert reloaded.num_locus_layers() == 2
    assert reloaded.has_locus_comp()
    rep = json.loads(calib_json.read_text(encoding="utf-8"))
    assert rep["parity"]["scorer_cflw_roundtrip_max_abs"] < 1e-5
