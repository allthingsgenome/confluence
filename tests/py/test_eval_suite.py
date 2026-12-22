#!/usr/bin/env python3
"""Unit tests for bench/eval_suite.py biotype stratification and single-exon matching."""

from __future__ import annotations

import random
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from bench.eval_suite import (  # noqa: E402
    Transcript,
    _find_single_exon_match,
    build_biotype_ref_index,
    build_ref_match_sets,
    compute_pr_curve_from_scored_gtf,
    eval_biotype_stratified,
    eval_biotype_stratified_detailed,
    match_transcript,
    parse_gtf_transcripts,
)


def _write_gtf(path: Path, lines: list[str]) -> Path:
    path.write_text("\n".join(lines) + "\n")
    return path


def _tx(
    tid: str,
    exons: tuple[tuple[int, int], ...],
    strand: str = "+",
    chrom: str = "chr1",
    gene_id: str | None = None,
    gene_type: str = "",
    transcript_type: str = "",
    gene_name: str = "",
    score: float = 0.0,
) -> Transcript:
    return Transcript(
        chrom=chrom,
        strand=strand,
        gene_id=gene_id or f"G_{tid}",
        transcript_id=tid,
        exons=exons,
        score=score,
        gene_type=gene_type,
        transcript_type=transcript_type,
        gene_name=gene_name,
    )


def test_parse_gtf_biotype_and_fallback(tmp_path: Path) -> None:
    gtf = _write_gtf(
        tmp_path / "mixed_biotypes.gtf",
        [
            'chr1\tHAVANA\ttranscript\t1000\t2000\t.\t+\t.\tgene_id "G1"; transcript_id "T1"; gene_type "lncRNA"; transcript_type "lncRNA"; gene_name "MALAT1";',
            'chr1\tHAVANA\texon\t1000\t2000\t.\t+\t.\tgene_id "G1"; transcript_id "T1";',
            'chr1\tENSEMBL\texon\t3000\t3200\t.\t-\t.\tgene_id "G2"; transcript_id "T2"; gene_biotype "protein_coding"; transcript_biotype "protein_coding"; gene_name "TP53";',
            'chr1\tENSEMBL\texon\t3500\t3800\t.\t-\t.\tgene_id "G2"; transcript_id "T2";',
            'chr1\tFLY\texon\t5000\t5400\t.\t+\t.\tgene_id "FBgn1"; transcript_id "FBtr1";',
        ],
    )
    txs = {t.transcript_id: t for t in parse_gtf_transcripts(gtf)}
    assert set(txs) == {"T1", "T2", "FBtr1"}

    assert txs["T1"].gene_type == "lncRNA"
    assert txs["T1"].transcript_type == "lncRNA"
    assert txs["T1"].gene_name == "MALAT1"

    assert txs["T2"].gene_type == "protein_coding"
    assert txs["T2"].transcript_type == "protein_coding"
    assert txs["T2"].gene_name == "TP53"
    assert txs["T2"].exons == ((3000, 3200), (3500, 3800))

    assert txs["FBtr1"].gene_type == ""
    assert txs["FBtr1"].transcript_type == ""
    assert txs["FBtr1"].gene_name == ""


def test_single_exon_reciprocal_overlap_boundary() -> None:
    ref = [_tx("R1", ((1000, 1099),), strand="+")]  # len = 100
    multi_s, multi_u, single_map = build_ref_match_sets(ref)

    # Exact 0.50: pred shorter inside ref (50 / 100 = 0.50) -> PASS
    assert match_transcript(_tx("P_50_in", ((1000, 1049),), strand="+"), multi_s, multi_u, single_map)
    # 0.49: pred shorter inside ref (49 / 100 = 0.49) -> FAIL
    assert not match_transcript(_tx("P_49_in", ((1000, 1048),), strand="+"), multi_s, multi_u, single_map)

    # Exact 0.50: pred longer than ref (100 / 200 = 0.50) -> PASS
    assert match_transcript(_tx("P_50_out", ((1000, 1199),), strand="+"), multi_s, multi_u, single_map)
    # 0.4975: pred longer than ref (100 / 201 < 0.50) -> FAIL
    assert not match_transcript(_tx("P_49_out", ((1000, 1200),), strand="+"), multi_s, multi_u, single_map)

    # Exact 0.50: shifted right (ov = 1099 - 1050 + 1 = 50, max = 100) -> PASS
    assert match_transcript(_tx("P_50_shift", ((1050, 1149),), strand="+"), multi_s, multi_u, single_map)
    # 0.49: shifted right (ov = 1099 - 1051 + 1 = 49, max = 100) -> FAIL
    assert not match_transcript(_tx("P_49_shift", ((1051, 1150),), strand="+"), multi_s, multi_u, single_map)

    # Exact 0.50: shifted left (ov = 1049 - 1000 + 1 = 50, max = 100) -> PASS
    assert match_transcript(_tx("P_50_lshift", ((950, 1049),), strand="+"), multi_s, multi_u, single_map)
    # 0.49: shifted left (ov = 1048 - 1000 + 1 = 49, max = 100) -> FAIL
    assert not match_transcript(_tx("P_49_lshift", ((949, 1048),), strand="+"), multi_s, multi_u, single_map)

    # Opposite strand -> FAIL
    assert not match_transcript(_tx("P_opp", ((1000, 1099),), strand="-"), multi_s, multi_u, single_map)

    # Legacy list-valued dict still supported
    legacy_map = {("chr1", "+"): [(1000, 1099)]}
    assert _find_single_exon_match(_tx("P_50_in", ((1000, 1049),), strand="+"), legacy_map) == ("chr1", "+", 1000, 1099)
    assert _find_single_exon_match(_tx("P_49_in", ((1000, 1048),), strand="+"), legacy_map) is None


def test_bisect_single_exon_index_equivalence_and_speed() -> None:
    rng = random.Random(42)
    ref_txs: list[Transcript] = [
        # Very long single-exon spanning across many shorter ones (tests prefix_max_end + start bound)
        _tx("R_long", ((100, 500_000),), strand="+"),
    ]
    raw_ivs: list[tuple[int, int]] = [(100, 500_000)]
    for i in range(1000):
        st = rng.randint(1, 500_000)
        ln = rng.randint(50, 5_000)
        en = st + ln - 1
        ref_txs.append(_tx(f"R_{i}", ((st, en),), strand="+"))
        raw_ivs.append((st, en))

    _, _, single_map = build_ref_match_sets(ref_txs)

    def naive_find(pred: Transcript) -> tuple[str, str, int, int] | None:
        best_match: tuple[str, str, int, int] | None = None
        best_ov = 0
        len_p = pred.end - pred.start + 1
        for st, en in sorted(raw_ivs):
            ov = min(pred.end, en) - max(pred.start, st) + 1
            if ov <= 0:
                continue
            len_r = en - st + 1
            if ov / max(len_p, len_r) >= 0.5 and ov > best_ov:
                best_ov = ov
                best_match = (pred.chrom, pred.strand, st, en)
        return best_match

    for q in range(300):
        st = rng.randint(1, 505_000)
        ln = rng.randint(40, 6_000)
        pred = _tx(f"Q_{q}", ((st, st + ln - 1),), strand="+")
        assert _find_single_exon_match(pred, single_map) == naive_find(pred)

    # Also match a query against the huge spanning interval itself
    assert _find_single_exon_match(
        _tx("Q_long", ((100, 350_000),), strand="+"), single_map
    ) == ("chr1", "+", 100, 500_000)

    # Scale check: 10,000 refs + 2,000 queries should complete rapidly (< 1.5s)
    big_refs = [_tx(f"B_{i}", ((i * 200, i * 200 + 150),), strand="+") for i in range(10_000)]
    big_preds = [_tx(f"QP_{i}", ((i * 1000, i * 1000 + 140),), strand="+") for i in range(2_000)]
    t0 = time.monotonic()
    _, _, big_map = build_ref_match_sets(big_refs)
    hits = sum(1 for p in big_preds if _find_single_exon_match(p, big_map) is not None)
    elapsed = time.monotonic() - t0
    assert hits > 0
    assert elapsed < 1.5


def test_biotype_exon_strata_and_locus_precision() -> None:
    ref_txs = [
        # lncRNA: 1x 1ex, 2x 2ex, 1x 3+ex (all intergenic relative to distant pc)
        _tx("L1", ((10_000, 10_999),), strand="+", gene_type="lncRNA", transcript_type="lncRNA"),
        _tx("L2a", ((20_000, 20_200), (20_500, 20_700)), strand="+", gene_type="lncRNA", transcript_type="lncRNA"),
        _tx("L2b", ((30_000, 30_200), (30_500, 30_700)), strand="+", gene_type="lncRNA", transcript_type="lncRNA"),
        _tx("L3", ((40_000, 40_100), (40_300, 40_400), (40_600, 40_800)), strand="+", gene_type="lncRNA", transcript_type="lncRNA"),
        # protein_coding: 1x 1ex, 1x 2ex, 2x 3+ex (with exon/intron for locus assignment)
        _tx("P1", ((100_000, 100_999),), strand="+", gene_type="protein_coding", transcript_type="protein_coding"),
        _tx("P2", ((110_000, 110_200), (110_500, 110_800)), strand="+", gene_type="protein_coding", transcript_type="protein_coding"),
        _tx("P3a", ((120_000, 120_200), (121_000, 121_200), (122_000, 122_200)), strand="+", gene_type="protein_coding", transcript_type="protein_coding"),
        _tx("P3b", ((130_000, 130_200), (130_500, 130_700), (131_000, 131_200)), strand="+", gene_type="protein_coding", transcript_type="protein_coding"),
        # lncRNA nested inside intron of P3a on same strand (tests exonic priority over intronic span)
        _tx("L_nested", ((120_400, 120_500), (120_700, 120_800)), strand="+", gene_type="lncRNA", transcript_type="lncRNA"),
    ]

    pred_txs = [
        # Two predictions matching L1 (1ex) -> counts 1 unique ref TP, 2 pred SE TPs & 2 lncRNA locus TPs
        _tx("pred_L1_a", ((10_000, 10_999),), strand="+"),
        _tx("pred_L1_b", ((10_100, 10_900),), strand="+"),
        # Matches L2a (2ex)
        _tx("pred_L2a", ((20_000, 20_200), (20_500, 20_700)), strand="+"),
        # False positive overlapping L3 exon 1 -> assigned to lncRNA locus
        _tx("pred_FP_lnc", ((40_000, 40_150), (40_250, 40_350)), strand="+"),
        # False positive overlapping L_nested exon inside P3a intron -> assigned to lncRNA locus (exon > intron!)
        _tx("pred_FP_lnc_nested", ((120_400, 120_500), (120_600, 120_650)), strand="+"),
        # Matches P1 (1ex) with 0.60 reciprocal overlap (600 / 1000)
        _tx("pred_P1", ((100_000, 100_599),), strand="+"),
        # Matches P3a (3+ex)
        _tx("pred_P3a", ((120_000, 120_200), (121_000, 121_200), (122_000, 122_200)), strand="+"),
        # False positive overlapping P3b exon -> assigned to protein_coding locus
        _tx("pred_FP_pc_ex", ((130_000, 130_200), (130_800, 130_900)), strand="+"),
        # False positive inside P3a intron (no exon overlap) -> assigned to protein_coding locus
        _tx("pred_FP_pc_intron", ((121_400, 121_600),), strand="+"),
        # Unannotated antisense overlapping P3b
        _tx("pred_unann_anti", ((130_050, 130_600),), strand="-"),
        # Unannotated intergenic
        _tx("pred_unann_inter", ((500_000, 500_500),), strand="+"),
    ]

    res, details = eval_biotype_stratified_detailed(pred_txs, ref_txs)

    assert res["biotype_stratification_available"] is True
    assert res["pred_total"] == 11
    assert res["unannotated_pred_count"] == 2
    assert details["locus_pred_distribution"] == {
        "protein_coding": 4,
        "lncRNA": 5,
        "other": 0,
        "intergenic_unannotated": 1,
        "unannotated_antisense": 1,
    }

    # Single-exon: ref = {L1, P1} (2), matched_ref = 2 (100.0%)
    # pred_1ex = {pred_L1_a, pred_L1_b, pred_P1, pred_FP_pc_intron, pred_unann_anti, pred_unann_inter} (6), matched_pred = 3 (50.0%)
    assert res["se_n_ref"] == 2
    assert res["se_n_pred"] == 6
    assert res["se_sn"] == 100.0
    assert res["se_pr"] == 50.0
    assert res["se_f1"] == 66.67

    # lncRNA recall: ref = 5 (L1, L2a, L2b, L3, L_nested); matched = {L1, L2a} = 2 -> 40.0%
    assert res["lncrna_sn"] == 40.0
    assert res["lncrna_1ex_sn"] == 100.0  # L1 / {L1}
    assert res["lncrna_2ex_sn"] == 33.33  # L2a / {L2a, L2b, L_nested}
    assert res["lncrna_3plus_ex_sn"] == 0.0  # 0 / {L3}
    # lncRNA Loc_Pr%: 3 TP preds (pred_L1_a, pred_L1_b, pred_L2a) / 5 preds in lncRNA loci = 60.0%
    assert res["lncrna_pr"] == 60.0
    assert res["lncrna_f1"] == 48.0

    # protein_coding recall: ref = 4 (P1, P2, P3a, P3b); matched = {P1, P3a} = 2 -> 50.0%
    assert res["pc_sn"] == 50.0
    assert res["pc_1ex_sn"] == 100.0  # P1 / {P1}
    assert res["pc_2ex_sn"] == 0.0  # 0 / {P2}
    assert res["pc_3plus_ex_sn"] == 50.0  # P3a / {P3a, P3b}
    # PC Loc_Pr%: 2 TP preds (pred_P1, pred_P3a) / 4 preds in PC loci = 50.0%
    assert res["pc_pr"] == 50.0
    assert res["pc_f1"] == 50.0

    assert res["lnc_to_pc_recall_ratio"] == round(40.0 / 50.0, 4)


def test_lnc_context_priority_and_tss_boundaries() -> None:
    ref_txs = [
        # Protein-coding anchor 1: (+) [10_000, 12_000], tss = 10_000
        _tx("PC_plus", ((10_000, 12_000),), strand="+", gene_type="protein_coding"),
        # Protein-coding anchor 2: (-) [30_000, 32_000], tss = 32_000
        _tx("PC_minus", ((30_000, 32_000),), strand="-", gene_type="protein_coding"),
        # Protein-coding anchor 3 (for priority test): (-) [50_000, 52_000] and (+) [48_500, 49_500]
        _tx("PC_prio_minus", ((50_000, 52_000),), strand="-", gene_type="protein_coding"),
        _tx("PC_prio_plus", ((48_500, 49_500),), strand="+", gene_type="protein_coding"),

        # 1. sense: overlaps PC_plus on (+)
        _tx("L_sense", ((11_500, 12_500),), strand="+", gene_type="lncRNA"),
        # 2. antisense: overlaps PC_plus on (-) even though TSS is also near PC_plus TSS
        _tx("L_antisense", ((9_500, 10_000),), strand="-", gene_type="lncRNA"),
        # 3. priority sense > antisense > divergent:
        #    overlaps PC_prio_plus on (+) AND is within 2000 bp upstream of PC_prio_minus? Wait:
        #    Let's overlap PC_prio_plus on (+) at [48_500, 49_500] AND be within 2000 bp of PC_prio_minus TSS? No, PC_prio_minus TSS is 52_000.
        #    Instead put L_prio on (-) overlapping PC_prio_minus at [50_000, 50_500] AND overlapping PC_prio_plus? No, separate:
        #    [49_000, 50_500] on (-) overlaps PC_prio_minus (same strand -> sense) AND PC_prio_plus (opp strand -> antisense)! Must be sense!
        _tx("L_prio_sense", ((49_000, 50_500),), strand="-", gene_type="lncRNA"),
        # 4. divergent exact boundary 2000 bp: pc(+).tss=10000, lnc(-).tss=8000 -> diff=2000 -> divergent
        _tx("L_div_2000", ((7_000, 8_000),), strand="-", gene_type="lncRNA"),
        # 5. divergent other strand exact boundary 2000 bp: pc(-).tss=32000, lnc(+).tss=34000 -> diff=2000 -> divergent
        _tx("L_div_opp_2000", ((34_000, 35_000),), strand="+", gene_type="lncRNA"),
        # 6. just outside 2000 bp: pc(+).tss=10000, lnc(-).tss=7999 -> diff=2001 -> intergenic
        _tx("L_inter_2001", ((7_000, 7_999),), strand="-", gene_type="lncRNA"),
        # 7. proximal_other (downstream opposite strand within 2000 bp of PC_plus body, not upstream of TSS)
        _tx("L_prox_down", ((13_000, 14_000),), strand="-", gene_type="lncRNA"),
        # 8. proximal_other (upstream same strand within 2000 bp of PC_minus)
        _tx("L_prox_same", ((33_000, 34_000),), strand="-", gene_type="lncRNA"),
        # 9. truly intergenic far away
        _tx("L_inter_far", ((90_000, 91_000),), strand="+", gene_type="lncRNA"),
    ]

    idx = build_biotype_ref_index(ref_txs)
    ctx_by_id = {tx.transcript_id: ctx for tx, ctx in zip(idx.ref_txs, idx.ref_lnc_contexts)}

    assert ctx_by_id["L_sense"] == "sense"
    assert ctx_by_id["L_antisense"] == "antisense"
    assert ctx_by_id["L_prio_sense"] == "sense"
    assert ctx_by_id["L_div_2000"] == "divergent"
    assert ctx_by_id["L_div_opp_2000"] == "divergent"
    assert ctx_by_id["L_inter_2001"] == "intergenic"
    assert ctx_by_id["L_prox_down"] == "proximal_other"
    assert ctx_by_id["L_prox_same"] == "proximal_other"
    assert ctx_by_id["L_inter_far"] == "intergenic"

    # Recall predictions: recall 1 of 2 sense, 1 of 1 antisense, 1 of 2 divergent, 0 of 2 proximal_other, 2 of 2 intergenic
    preds = [
        _tx("P_s", ((11_500, 12_500),), strand="+"),
        _tx("P_a", ((9_500, 10_000),), strand="-"),
        _tx("P_d", ((7_000, 8_000),), strand="-"),
        _tx("P_i1", ((7_000, 7_999),), strand="-"),
        _tx("P_i2", ((90_000, 91_000),), strand="+"),
    ]
    res = eval_biotype_stratified(preds, ref_txs, ref_index=idx)
    assert res["lnc_ctx_sense_sn"] == 50.0
    assert res["lnc_ctx_antisense_sn"] == 100.0
    assert res["lnc_ctx_divergent_sn"] == 50.0
    assert res["lnc_ctx_proximal_other_sn"] == 0.0
    assert res["lnc_ctx_intergenic_sn"] == 100.0


def test_graceful_fallback_without_biotype_annotations(tmp_path: Path) -> None:
    # Simulate dm6.ensGene.gtf (no gene_type / transcript_type)
    ref_gtf = _write_gtf(
        tmp_path / "dm6_like.gtf",
        [
            'chr2L\tensGene\texon\t1000\t1500\t.\t+\t.\tgene_id "CG1"; transcript_id "CG1-RA";',
            'chr2L\tensGene\texon\t3000\t3200\t.\t-\t.\tgene_id "CG2"; transcript_id "CG2-RA";',
            'chr2L\tensGene\texon\t3500\t3800\t.\t-\t.\tgene_id "CG2"; transcript_id "CG2-RA";',
        ],
    )
    ref_txs = parse_gtf_transcripts(ref_gtf)
    pred_txs = [
        _tx("P_se_hit", ((1000, 1400),), strand="+", chrom="chr2L"),  # 401/501 = 0.80 >= 0.50
        _tx("P_se_miss", ((8000, 8400),), strand="+", chrom="chr2L"),
        _tx("P_me_hit", ((3000, 3200), (3500, 3800)), strand="-", chrom="chr2L"),
    ]
    res, details = eval_biotype_stratified_detailed(pred_txs, ref_txs)

    assert res["biotype_stratification_available"] is False
    assert res["pred_total"] == 3
    assert res["se_n_ref"] == 1
    assert res["se_n_pred"] == 2
    assert res["se_sn"] == 100.0
    assert res["se_pr"] == 50.0
    assert res["se_f1"] == 66.67

    for col in (
        "unannotated_pred_count",
        "lncrna_sn",
        "lncrna_1ex_sn",
        "lncrna_2ex_sn",
        "lncrna_3plus_ex_sn",
        "lncrna_pr",
        "lncrna_f1",
        "pc_sn",
        "pc_1ex_sn",
        "pc_2ex_sn",
        "pc_3plus_ex_sn",
        "pc_pr",
        "pc_f1",
        "lnc_to_pc_recall_ratio",
        "lnc_ctx_intergenic_sn",
        "lnc_ctx_divergent_sn",
        "lnc_ctx_antisense_sn",
        "lnc_ctx_sense_sn",
        "lnc_ctx_proximal_other_sn",
    ):
        assert res[col] is None
    assert details["se_ref_matched"] == 1
    assert details["se_pred_matched"] == 1


def test_pr_curve_uses_indexed_single_exon_matching(tmp_path: Path) -> None:
    ref_txs = [
        _tx("R_se", ((1000, 1199),), strand="+"),  # len 200
        _tx("R_me", ((5000, 5200), (5500, 5700)), strand="+"),
    ]
    cand_gtf = _write_gtf(
        tmp_path / "cands.gtf",
        [
            'chr1\tconfluence\ttranscript\t5000\t5700\t.\t+\t.\tgene_id "G1"; transcript_id "C1"; conf "0.95";',
            'chr1\tconfluence\texon\t5000\t5200\t.\t+\t.\tgene_id "G1"; transcript_id "C1";',
            'chr1\tconfluence\texon\t5500\t5700\t.\t+\t.\tgene_id "G1"; transcript_id "C1";',
            'chr1\tconfluence\ttranscript\t1000\t1099\t.\t+\t.\tgene_id "G2"; transcript_id "C2"; conf "0.80";',
            'chr1\tconfluence\texon\t1000\t1099\t.\t+\t.\tgene_id "G2"; transcript_id "C2";',  # 0.50 overlap -> TP
            'chr1\tconfluence\ttranscript\t1000\t1097\t.\t+\t.\tgene_id "G3"; transcript_id "C3"; conf "0.50";',
            'chr1\tconfluence\texon\t1000\t1097\t.\t+\t.\tgene_id "G3"; transcript_id "C3";',  # 0.49 overlap -> FP
        ],
    )
    r_arr, p_arr, auc_val = compute_pr_curve_from_scored_gtf(cand_gtf, ref_txs)
    assert r_arr[-1] == pytest.approx(1.0)
    assert p_arr[1] == pytest.approx(1.0)
    assert p_arr[2] == pytest.approx(1.0)
    assert auc_val == pytest.approx(1.0)
