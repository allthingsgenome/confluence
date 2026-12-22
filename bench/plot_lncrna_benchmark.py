#!/usr/bin/env python3
"""
bench/plot_lncrna_benchmark.py — Generate publication-grade 4-panel lncRNA & single-exon
benchmarking figure (bench/reports/fig_lncrna_benchmark.{png,pdf}) and audited landmark JSON
(bench/reports/lncrna_landmarks.json).

Panels:
  a. De novo lncRNA F1 across all 11 GENCODE-annotated cohorts (10 Human + Mouse mESC)
  b. Single-exon precision vs. sensitivity frontier across all 10 Human cohorts (with F1 iso-contours)
  c. Exon-count stratified lncRNA recall (1-ex, 2-ex, 3+-ex) on the 3 lncRNA-rich tissue / total-RNA cohorts
  d. Canonical lncRNA landmark reconstruction (exonic length recovered, Confluence vs. competing assemblers)
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

try:
    from bench.plot_cross_cohort import (
        COHORT_ORDER,
        PALETTE,
        _apply_pub_rcparams,
        _best_metric,
        _fmt_hu,
        _load_all_reports,
        _panel_tag,
        _plot_dumbbell_panel,
    )
except ImportError:
    from plot_cross_cohort import (
        COHORT_ORDER,
        PALETTE,
        _apply_pub_rcparams,
        _best_metric,
        _fmt_hu,
        _load_all_reports,
        _panel_tag,
        _plot_dumbbell_panel,
    )


LNCRNA_COHORT_ORDER: list[tuple[str, str, str]] = [
    c for c in COHORT_ORDER if c[0] != "drosophila_s2_full"
]

# Unified cool arctic/oceanic palette matching bench/plot_cross_cohort.py
LNC_PALETTE: dict[str, str] = {
    "Confluence": "#0D4F8B",
    "StringTie3 (Best)": "#169873",
    "Scallop2": "#6F52B8",
    "PsiCLASS": "#6E7F91",
    "Aletsch": "#A63A79",
}


def _extract_lncrna_f1_records(
    by_cohort: dict[str, dict[str, dict[str, Any]]],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for cid, clabel, group in LNCRNA_COHORT_ORDER:
        crows = by_cohort.get(cid)
        if not crows:
            continue
        pf_primary = ["confluence_joint"] if "confluence_joint" in crows else ["confluence_rna"]
        pf_val = _best_metric(crows, pf_primary, "lncrna_f1", require_multi_exon=True)
        st_val = _best_metric(crows, ["stringtie_default", "stringtie_total"], "lncrna_f1", require_multi_exon=True)
        sc_val = _best_metric(crows, ["scallop2"], "lncrna_f1", require_multi_exon=True)
        ps_val = _best_metric(crows, ["psiclass"], "lncrna_f1", require_multi_exon=True)
        al_val = _best_metric(crows, ["aletsch"], "lncrna_f1", require_multi_exon=True)
        if pf_val is None:
            continue
        records.append({
            "cid": cid,
            "label": clabel,
            "group": group,
            "Confluence": pf_val,
            "StringTie3 (Best)": st_val,
            "Scallop2": sc_val,
            "PsiCLASS": ps_val,
            "Aletsch": al_val,
        })
    return records


def _plot_se_frontier_panel(
    ax: matplotlib.axes.Axes,
    by_cohort: dict[str, dict[str, dict[str, Any]]],
) -> None:
    """Panel b: Single-exon Sensitivity vs Precision across all 10 Human cohorts with F1 iso-contours."""
    human_cids = [cid for cid, _, grp in LNCRNA_COHORT_ORDER if grp == "Human"]

    # Iso-F1 curves in light cool slate (2%, 4%, 6% for clean vertical separation)
    sn_grid = np.linspace(0.05, 8.85, 300)
    for f1_iso in (2.0, 4.0, 6.0):
        # F1 = 2 * sn * pr / (sn + pr) => pr = (F1 * sn) / (2 * sn - F1)
        denom = 2.0 * sn_grid - f1_iso
        valid = denom > 0.05
        pr_curve = (f1_iso * sn_grid[valid]) / denom[valid]
        keep = pr_curve <= 64.0
        if np.any(keep):
            ax.plot(
                sn_grid[valid][keep],
                pr_curve[keep],
                color="#CBD5E0",
                lw=0.95,
                ls="-",
                alpha=0.8,
                zorder=1,
            )
            # Label each contour cleanly along the upper-left curve where spacing is wide
            pts_x = sn_grid[valid][keep]
            pts_y = pr_curve[keep]
            if f1_iso == 2.0:
                idx = np.argmin(np.abs(pts_x - 8.8))
                ax.text(pts_x[idx] + 0.08, pts_y[idx] + 0.3, "F1=2%", fontsize=7.0, color="#718096", va="center", ha="left", style="italic")
            elif f1_iso == 4.0:
                idx = np.argmin(np.abs(pts_x - 8.8))
                ax.text(pts_x[idx] + 0.08, pts_y[idx] + 0.3, "F1=4%", fontsize=7.0, color="#718096", va="center", ha="left", style="italic")
            else:
                idx = np.argmin(np.abs(pts_x - 8.8))
                ax.text(pts_x[idx] + 0.08, pts_y[idx] + 0.4, "F1=6%", fontsize=7.0, color="#718096", va="center", ha="left", style="italic")

    method_specs = [
        ("Confluence", None, LNC_PALETTE["Confluence"]),
        ("StringTie3 (Best)", ["stringtie_default", "stringtie_total"], LNC_PALETTE["StringTie3 (Best)"]),
        ("Scallop2", ["scallop2"], LNC_PALETTE["Scallop2"]),
        ("Aletsch", ["aletsch"], LNC_PALETTE["Aletsch"]),
    ]

    # Collect per-cohort (se_sn, se_pr) points and compute cohort means
    centroids: dict[str, tuple[float, float, float]] = {}
    for mlabel, mkeys, col in method_specs:
        pts_sn: list[float] = []
        pts_pr: list[float] = []
        pts_f1: list[float] = []
        for cid in human_cids:
            crows = by_cohort.get(cid)
            if not crows:
                continue
            if mlabel == "Confluence":
                cand_keys = ["confluence_joint"] if "confluence_joint" in crows else ["confluence_rna"]
            else:
                cand_keys = mkeys or []
            best_row = None
            best_key = (-1.0, -1.0)
            for k in cand_keys:
                r = crows.get(k)
                if r is None:
                    continue
                if (r.get("multi_exon_total") or 0) <= 0 and (r.get("se_f1") or 0) <= 0:
                    continue
                f1 = r.get("se_f1")
                if f1 is None:
                    continue
                key = (float(f1), float(r.get("se_pr") or 0.0))
                if key > best_key:
                    best_key = key
                    best_row = r
            if best_row is None:
                continue
            sn = float(best_row.get("se_sn") or 0.0)
            pr = float(best_row.get("se_pr") or 0.0)
            f1 = float(best_row.get("se_f1") or 0.0)
            # Clip extremely high Aletsch recall outlier (Hetero Panel 16.8% at 0.25% precision) visually at x=8.6 with annotation
            pts_sn.append(sn)
            pts_pr.append(pr)
            pts_f1.append(f1)

        if not pts_sn:
            continue

        # Plot individual cohort dots (small, alpha=0.8, no borders)
        x_plot = [min(x, 8.65) for x in pts_sn]
        ax.scatter(
            x_plot,
            pts_pr,
            s=36 if mlabel != "Confluence" else 48,
            marker="o",
            color=col,
            alpha=0.8,
            edgecolors="none",
            linewidths=0,
            zorder=5 if mlabel == "Confluence" else 3,
        )

        # Plot larger cohort-mean dot (same color, no border, alpha=0.8, annotated)
        mean_sn = float(np.mean(pts_sn))
        mean_pr = float(np.mean(pts_pr))
        mean_f1 = float(np.mean(pts_f1))
        centroids[mlabel] = (mean_sn, mean_pr, mean_f1)
        ax.scatter(
            [min(mean_sn, 8.65)],
            [mean_pr],
            s=140 if mlabel == "Confluence" else 115,
            marker="o",
            color=col,
            alpha=0.8,
            edgecolors="none",
            linewidths=0,
            zorder=6 if mlabel == "Confluence" else 4,
        )

    # Clean non-overlapping callouts for the 4 cohort means (plus PsiCLASS note in clear upper-right space)
    callout_pos: dict[str, tuple[float, float, str]] = {
        "Confluence": (4.45, 38.5, "left"),
        "StringTie3 (Best)": (4.45, 19.5, "left"),
        "Scallop2": (2.35, 52.5, "left"),
        "Aletsch": (4.85, 8.8, "left"),
    }
    for mlabel, (mx, my, mf1) in centroids.items():
        tx, ty, ha = callout_pos[mlabel]
        col = LNC_PALETTE[mlabel]
        short = "StringTie3" if mlabel.startswith("StringTie3") else mlabel
        ax.annotate(
            f"{short}\nmean F1={_fmt_hu(mf1, 1)}% ({_fmt_hu(my, 1)}% prec.)",
            xy=(min(mx, 8.65), my),
            xytext=(tx, ty),
            ha=ha,
            va="center",
            fontsize=7.6,
            fontweight="bold" if mlabel == "Confluence" else "normal",
            color="#0D4F8B" if mlabel == "Confluence" else "#2D3748",
            bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="none", alpha=0.88),
            arrowprops=dict(arrowstyle="-", color=col, lw=0.95, alpha=0.8),
            zorder=7,
        )

    ax.text(
        9.45,
        61.2,
        "PsiCLASS: 0.0% SE F1 (all 10 cohorts)",
        fontsize=7.3,
        color="#6E7F91",
        style="italic",
        ha="right",
        va="top",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#F7FAFC", edgecolor="#E2E8F0", lw=0.5),
        zorder=6,
    )

    ax.set_xlim(-0.2, 9.65)
    ax.set_ylim(-2.5, 64.0)
    ax.set_xlabel("Single-Exon Sensitivity (%) — GENCODE v46 (10 Human Cohorts)")
    ax.set_ylabel("Single-Exon Precision (%)")
    ax.set_title("Single-Exon Precision–Sensitivity Trade-Off (10 Human Cohorts)", pad=14)
    ax.grid(True, linestyle="--", color="#CBD5E0", linewidth=0.6, alpha=0.75)
    ax.set_axisbelow(True)


def _plot_exon_strata_panel(
    ax: matplotlib.axes.Axes,
    by_cohort: dict[str, dict[str, dict[str, Any]]],
) -> None:
    """Panel c: Exon-count stratified lncRNA recall (1-ex, 2-ex, 3+-ex) on Testis, Pure Total RNA, Brain Cortex."""
    cohorts = [
        ("testis_test_chrs", "Testis"),
        ("pure_total_rna_test_chrs", "Pure Total RNA"),
        ("brain_cortex_test_chrs", "Brain Cortex"),
    ]
    strata = [
        ("lncrna_1ex_sn", "1-exon"),
        ("lncrna_2ex_sn", "2-exon"),
        ("lncrna_3plus_ex_sn", "3+-exon"),
    ]
    methods = [
        ("Confluence", ["confluence_rna"], LNC_PALETTE["Confluence"]),
        ("StringTie3 (Best)", ["stringtie_default", "stringtie_total"], LNC_PALETTE["StringTie3 (Best)"]),
        ("Scallop2", ["scallop2"], LNC_PALETTE["Scallop2"]),
        ("PsiCLASS", ["psiclass"], LNC_PALETTE["PsiCLASS"]),
    ]

    # X layout: 3 cohorts * 3 strata with spacing between cohorts
    xs: list[float] = []
    xtick_labels: list[str] = []
    cohort_centers: list[tuple[float, str]] = []
    pos = 0.0
    for c_idx, (cid, clabel) in enumerate(cohorts):
        start_pos = pos
        for s_idx, (_, slabel) in enumerate(strata):
            xs.append(pos)
            xtick_labels.append(slabel)
            pos += 1.0
        cohort_centers.append(((start_pos + pos - 1.0) / 2.0, clabel))
        if c_idx < len(cohorts) - 1:
            ax.axvline(pos - 0.15, color="#CBD5E0", ls=":", lw=1.0, zorder=2)
            pos += 0.70

    x_arr = np.array(xs, dtype=float)
    n_m = len(methods)
    bar_w = 0.80 / n_m
    offsets = np.linspace(-(n_m - 1) * bar_w / 2.0, (n_m - 1) * bar_w / 2.0, n_m)

    max_v = 0.0
    for (mlabel, mkeys, col), off in zip(methods, offsets):
        vals: list[float] = []
        for cid, _ in cohorts:
            crows = by_cohort.get(cid, {})
            for skey, _ in strata:
                v = _best_metric(crows, mkeys, skey, require_multi_exon=True)
                vals.append(0.0 if v is None else float(v))
        max_v = max(max_v, max(vals) if vals else 0.0)
        bars = ax.bar(
            x_arr + off,
            vals,
            width=bar_w * 0.90,
            color=col,
            edgecolor="none",
            linewidth=0,
            label=mlabel,
            zorder=3,
        )
        if mlabel == "Confluence":
            for bar, v in zip(bars, vals):
                if v > 0.0:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        v + 0.45,
                        _fmt_hu(v, 1),
                        ha="center",
                        va="bottom",
                        fontsize=7.1,
                        fontweight="bold",
                        color="#0D4F8B",
                    )

    ax.set_xticks(x_arr)
    ax.set_xticklabels(xtick_labels, fontsize=8.2)
    ax.set_ylim(0.0, max_v * 1.24)
    ax.set_xlim(-0.65, x_arr[-1] + 0.65)
    ax.set_ylabel("lncRNA Sensitivity (%) — GENCODE v46")
    ax.set_title("Exon-Count Stratified lncRNA Recall (Tissue & Pure Total-RNA Cohorts)", pad=26)

    # Cohort super-headers inside top of plot
    for cx, clabel in cohort_centers:
        ax.text(
            cx,
            max_v * 1.15,
            clabel,
            ha="center",
            va="center",
            fontsize=8.6,
            fontweight="semibold",
            color="#1A202C",
            bbox=dict(boxstyle="round,pad=0.20", facecolor="#F7FAFC", edgecolor="#E2E8F0", lw=0.6),
            zorder=5,
        )

    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=4,
        fontsize=8.0,
        handlelength=1.2,
        columnspacing=1.2,
    )
    ax.grid(axis="y", linestyle="--", color="#CBD5E0", linewidth=0.6, alpha=0.75)
    ax.set_axisbelow(True)


def _measure_max_exonic_len(
    gtf_path: Path,
    chrom: str,
    start: int,
    end: int,
    strand: str,
    single_exon_only: bool = False,
) -> dict[str, Any]:
    if not gtf_path.exists():
        return {"found": False, "n_tx": 0, "max_exonic_bp": 0, "max_span_bp": 0, "exons": 0}
    txs: dict[str, list[tuple[int, int]]] = {}
    with gtf_path.open() as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) < 9 or cols[0] != chrom or cols[2] != "exon" or cols[6] != strand:
                continue
            s, e = int(cols[3]), int(cols[4])
            if e < start or s > end:
                continue
            m = re.search(r'transcript_id "([^"]+)"', cols[8])
            if not m:
                continue
            txs.setdefault(m.group(1), []).append((s, e))
    best_exlen = 0
    best_span = 0
    best_nex = 0
    for exs in txs.values():
        if single_exon_only and len(exs) != 1:
            continue
        exs.sort()
        exlen = sum(b - a + 1 for a, b in exs)
        span = exs[-1][1] - exs[0][0] + 1
        if exlen > best_exlen:
            best_exlen = exlen
            best_span = span
            best_nex = len(exs)
    return {
        "found": best_exlen > 0,
        "n_tx": len(txs),
        "max_exonic_bp": best_exlen,
        "max_span_bp": best_span,
        "exons": best_nex,
    }


def _collect_landmarks(results_root: Path) -> list[dict[str, Any]]:
    """Measure canonical lncRNA landmark exonic recovery directly from assembled GTFs."""
    specs = [
        {
            "id": "MALAT1_hepg2",
            "label": "MALAT1 (1-ex)\nHepG2",
            "cohort": "hepg2_full",
            "chrom": "chr11",
            "start": 65497640,
            "end": 65508073,
            "strand": "+",
            "ref_exonic_bp": 10434,
            "ref_note": "10.4 kb canonical (7.4 kb expressed core)",
            "single_exon_only": True,
            "pf_rel": "confluence_rna/confluence.gtf",
        },
        {
            "id": "NORAD_hepg2",
            "label": "NORAD (1-ex)\nHepG2",
            "cohort": "hepg2_full",
            "chrom": "chr20",
            "start": 36045618,
            "end": 36051018,
            "strand": "-",
            "ref_exonic_bp": 5401,
            "ref_note": "5.4 kb canonical",
            "single_exon_only": True,
            "pf_rel": "confluence_rna/confluence.gtf",
        },
        {
            "id": "NEAT1_hepg2",
            "label": "NEAT1_2 (22.7 kb)\nHepG2",
            "cohort": "hepg2_full",
            "chrom": "chr11",
            "start": 65422798,
            "end": 65445540,
            "strand": "+",
            "ref_exonic_bp": 22743,
            "ref_note": "22.7 kb canonical",
            "single_exon_only": False,
            "pf_rel": "confluence_rna/confluence.gtf",
        },
        {
            "id": "XIST_hetero",
            "label": "XIST (19.2 kb)\nHetero Panel",
            "cohort": "hetero_panel_n12",
            "chrom": "chrX",
            "start": 73820656,
            "end": 73852723,
            "strand": "-",
            "ref_exonic_bp": 19245,
            "ref_note": "19.2 kb spliced canonical (32.1 kb span)",
            "single_exon_only": False,
            "pf_rel": "confluence_joint/confluence.gtf",
            "scallop2_na": True,
        },
        {
            "id": "XIST_pure_total",
            "label": "XIST (19.2 kb)\nPure Total RNA",
            "cohort": "pure_total_rna_test_chrs",
            "chrom": "chrX",
            "start": 73820656,
            "end": 73852723,
            "strand": "-",
            "ref_exonic_bp": 19245,
            "ref_note": "19.2 kb spliced canonical (32.1 kb span)",
            "single_exon_only": False,
            "pf_rel": "confluence_rna/confluence.gtf",
        },
    ]

    out: list[dict[str, Any]] = []
    for sp in specs:
        cdir = results_root / sp["cohort"]
        pf = _measure_max_exonic_len(cdir / sp["pf_rel"], sp["chrom"], sp["start"], sp["end"], sp["strand"], sp["single_exon_only"])
        st_def = _measure_max_exonic_len(cdir / "stringtie_default/assembly.gtf", sp["chrom"], sp["start"], sp["end"], sp["strand"], sp["single_exon_only"])
        st_tot = _measure_max_exonic_len(cdir / "stringtie_total/assembly.gtf", sp["chrom"], sp["start"], sp["end"], sp["strand"], sp["single_exon_only"])
        st_best = st_def if st_def["max_exonic_bp"] >= st_tot["max_exonic_bp"] else st_tot
        sc = (
            None
            if sp.get("scallop2_na")
            else _measure_max_exonic_len(cdir / "scallop2/assembly.gtf", sp["chrom"], sp["start"], sp["end"], sp["strand"], sp["single_exon_only"])
        )
        ps = _measure_max_exonic_len(cdir / "psiclass/assembly.gtf", sp["chrom"], sp["start"], sp["end"], sp["strand"], sp["single_exon_only"])
        al = _measure_max_exonic_len(cdir / "aletsch/assembly.gtf", sp["chrom"], sp["start"], sp["end"], sp["strand"], sp["single_exon_only"])

        ref_bp = sp["ref_exonic_bp"]
        rec = {
            "id": sp["id"],
            "label": sp["label"],
            "cohort": sp["cohort"],
            "ref_exonic_bp": ref_bp,
            "Confluence": pf,
            "StringTie3 (Best)": st_best,
            "StringTie3 (Default)": st_def,
            "StringTie3 (Total)": st_tot,
            "Scallop2": sc,
            "PsiCLASS": ps,
            "Aletsch": al,
            "pct_Confluence": min(100.0, 100.0 * pf["max_exonic_bp"] / ref_bp),
            "pct_StringTie3": min(100.0, 100.0 * st_best["max_exonic_bp"] / ref_bp),
            "pct_Scallop2": (min(100.0, 100.0 * sc["max_exonic_bp"] / ref_bp) if sc is not None else None),
            "pct_PsiCLASS": min(100.0, 100.0 * ps["max_exonic_bp"] / ref_bp),
        }
        out.append(rec)
    return out


def _plot_landmarks_panel(
    ax: matplotlib.axes.Axes,
    landmarks: list[dict[str, Any]],
) -> None:
    """Panel d: Canonical lncRNA landmark exonic length recovery (% of canonical GENCODE exonic length)."""
    recs = list(reversed(landmarks))
    n = len(recs)
    y = np.arange(n, dtype=float)

    bar_methods = [
        ("Confluence", "pct_Confluence", "Confluence", LNC_PALETTE["Confluence"]),
        ("StringTie3 (Best)", "pct_StringTie3", "StringTie3 (Best)", LNC_PALETTE["StringTie3 (Best)"]),
        ("Scallop2", "pct_Scallop2", "Scallop2", LNC_PALETTE["Scallop2"]),
        ("PsiCLASS", "pct_PsiCLASS", "PsiCLASS", LNC_PALETTE["PsiCLASS"]),
    ]
    k = len(bar_methods)
    bar_h = 0.78 / k
    offsets = np.linspace((k - 1) * bar_h / 2.0, -(k - 1) * bar_h / 2.0, k)

    for yi in y:
        ax.axhspan(yi - 0.43, yi + 0.43, color="#F7FAFC", alpha=0.85, zorder=0, lw=0)

    for (mlabel, pct_key, raw_key, col), off in zip(bar_methods, offsets):
        vals = [r[pct_key] if r[pct_key] is not None else np.nan for r in recs]
        plot_vals = [0.0 if np.isnan(v) else v for v in vals]
        bars = ax.barh(
            y + off,
            plot_vals,
            height=bar_h * 0.86,
            color=col,
            edgecolor="none",
            linewidth=0,
            label=mlabel,
            zorder=3,
        )
        is_pf = mlabel == "Confluence"
        for bar, v, r in zip(bars, vals, recs):
            yc = bar.get_y() + bar.get_height() / 2.0
            if np.isnan(v):
                ax.text(1.5, yc, "n/a", va="center", ha="left", fontsize=6.6, color="#A0AEC0", style="italic")
                continue
            raw_bp = r[raw_key]["max_exonic_bp"] if r[raw_key] else 0
            if raw_bp <= 0:
                txt = "0 (missed)"
                ax.text(1.5, yc, txt, va="center", ha="left", fontsize=6.6, color="#8C2D67" if mlabel != "Confluence" else "#0D4F8B", style="italic")
            else:
                kb = raw_bp / 1000.0
                ax.text(
                    v + 1.5,
                    yc,
                    f"{_fmt_hu(kb, 1)} kb",
                    va="center",
                    ha="left",
                    fontsize=7.0,
                    fontweight="bold" if is_pf else "normal",
                    color="#0D4F8B" if is_pf else "#4A5568",
                )

    ax.set_yticks(y)
    ax.set_yticklabels([r["label"] for r in recs], fontsize=8.3)
    ax.set_ylim(-0.62, n - 0.38)
    ax.set_xlim(0.0, 121.0)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Longest Reconstructed Exonic Length (% of Canonical GENCODE)")
    ax.set_title("Canonical lncRNA Landmark Recovery vs. Competing Assemblers", pad=26)
    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=4,
        fontsize=7.6,
        handlelength=1.1,
        columnspacing=0.9,
    )
    ax.grid(axis="x", linestyle="--", color="#CBD5E0", linewidth=0.6, alpha=0.75)
    ax.set_axisbelow(True)


def build_lncrna_figure(
    reports_root: Path,
    results_root: Path,
    out_stem: Path,
) -> list[Path]:
    _apply_pub_rcparams()
    by_cohort, _ = _load_all_reports(reports_root)

    lnc_recs = _extract_lncrna_f1_records(by_cohort)
    landmarks = _collect_landmarks(results_root)

    # Save audited landmark JSON alongside summary reports
    lm_json = reports_root / "lncrna_landmarks.json"
    lm_json.write_text(json.dumps(landmarks, indent=2))

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 10.6), gridspec_kw={"height_ratios": [1.08, 1.0]})
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    # Panel a: lncRNA F1 dumbbell across all 11 annotated cohorts
    _plot_dumbbell_panel(
        ax_a,
        lnc_recs,
        xlabel="De Novo lncRNA F1 (%) — GENCODE v46 / M33",
        title=f"De Novo lncRNA Assembly Accuracy (All {len(lnc_recs)} Annotated Cohorts)",
        lower_is_better=False,
        fmt="{:.1f}",
        delta_fmt="{:+.1f}",
        show_species_divider=True,
    )
    _panel_tag(ax_a, "a", x=-0.30, y=1.06)

    # Panel b: Single-exon precision vs sensitivity across 10 human cohorts
    _plot_se_frontier_panel(ax_b, by_cohort)
    _panel_tag(ax_b, "b", x=-0.16, y=1.06)

    # Panel c: Exon-count stratified lncRNA recall on 3 lncRNA-rich cohorts
    _plot_exon_strata_panel(ax_c, by_cohort)
    _panel_tag(ax_c, "c", x=-0.15, y=1.09)

    # Panel d: Canonical lncRNA landmark recovery
    _plot_landmarks_panel(ax_d, landmarks)
    _panel_tag(ax_d, "d", x=-0.26, y=1.09)

    # Shared figure title & top 5-method legend for Panels a–b
    fig.suptitle(
        "Confluence Long Non-Coding RNA (lncRNA) & Single-Exon Assembly Benchmarks",
        fontsize=12.8,
        fontweight="bold",
        y=0.992,
    )
    legend_handles = [
        mlines.Line2D([], [], color=LNC_PALETTE["Confluence"], marker="o", linestyle="None", markersize=7.8, alpha=0.8, markeredgecolor="none", markeredgewidth=0, label="Confluence (De Novo)"),
        mlines.Line2D([], [], color=LNC_PALETTE["StringTie3 (Best)"], marker="o", linestyle="None", markersize=6.8, alpha=0.8, markeredgecolor="none", markeredgewidth=0, label="StringTie3 (Best)"),
        mlines.Line2D([], [], color=LNC_PALETTE["Scallop2"], marker="o", linestyle="None", markersize=6.8, alpha=0.8, markeredgecolor="none", markeredgewidth=0, label="Scallop2"),
        mlines.Line2D([], [], color=LNC_PALETTE["PsiCLASS"], marker="o", linestyle="None", markersize=6.8, alpha=0.8, markeredgecolor="none", markeredgewidth=0, label="PsiCLASS"),
        mlines.Line2D([], [], color=LNC_PALETTE["Aletsch"], marker="o", linestyle="None", markersize=6.8, alpha=0.8, markeredgecolor="none", markeredgewidth=0, label="Aletsch"),
    ]
    fig.legend(
        handles=legend_handles,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.959),
        ncol=5,
        fontsize=8.8,
        columnspacing=1.5,
        handletextpad=0.45,
    )
    fig.text(
        0.52,
        -0.010,
        "Panel a plots one consistent de novo Confluence run per cohort (Joint if nascent tracks exist, else RNA-only) excluding 0-multi-exon assemblies. Panel b plots per-cohort dots (small) and completed-cohort means (large; n=10 Confluence/StringTie3, n=6 Scallop2/Aletsch); Aletsch's Hetero Panel recall (16.8% at 0.25% prec.) is clipped at right. Panel d excludes Scallop2 on Hetero Panel (merge segfault).",
        ha="center",
        va="top",
        fontsize=7.6,
        color="#718096",
        style="italic",
    )

    # Render spines on top of bars & dots
    for ax in fig.get_axes():
        for sp in ax.spines.values():
            sp.set_zorder(10)

    fig.tight_layout(rect=[0.0, 0.012, 1.0, 0.930], h_pad=2.8, w_pad=3.0)

    written: list[Path] = []
    for ext in ("png", "pdf"):
        out_p = out_stem.with_suffix(f".{ext}")
        fig.savefig(out_p, dpi=300, bbox_inches="tight", pad_inches=0.14)
        written.append(out_p)
    plt.close(fig)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate lncRNA benchmark summary figure.")
    parser.add_argument("--reports-dir", type=Path, default=Path("bench/reports"))
    parser.add_argument("--results-dir", type=Path, default=Path("bench/results"))
    parser.add_argument("--out-stem", type=Path, default=Path("bench/reports/fig_lncrna_benchmark"))
    args = parser.parse_args()
    written = build_lncrna_figure(args.reports_dir, args.results_dir, args.out_stem)
    for p in written:
        print(f"[plot_lncrna_benchmark] Wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
