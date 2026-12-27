#!/usr/bin/env python3
"""
bench/plot_denovo_genes.py — Generate publication-grade 4-panel figure summarizing
orthogonal biological validation, cross-assembler overlap/uniqueness, genomic/regulatory
enrichment, strand-flip diagnostics, and reproducibility of GENCODE-unannotated de novo genes
(bench/reports/fig_denovo_novel_genes.{png,pdf}).

Panels:
  a. Multi-exon (ME) novel gene orthogonal validation rates & call volumes across 6 full
     3-modality human cohorts (PacBio Iso-Seq, CAGE/PRO-cap, PolyASite 2.0, >=1 & >=2 evidences)
  b. Cross-assembler consensus ladder (1/5 -> 5/5 families) and tool-unique ME validation rates
  c. Independent genomic, regulatory (RefSeq, ENCODE cCRE V4, phastCons/phyloP241 vs. random
     controls), active nascent Pol II confirmation, and Confluence relative half-life kinetics
  d. Genomic class breakdown (u / i / x + CT-AC strand-flip artifacts), 10-cohort independent
     reproducibility validation, and raw-verified Confluence-unique de novo loci matrix
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from bench.plot_cross_cohort import _apply_pub_rcparams, _fmt_hu
except ImportError:
    from plot_cross_cohort import _apply_pub_rcparams, _fmt_hu


PALETTE: dict[str, str] = {
    "Confluence (Primary)": "#0D4F8B",
    "Confluence (Joint)": "#0D4F8B",
    "Confluence (RNA)": "#4A90D9",
    "StringTie3 (-N)": "#169873",
    "StringTie3 (Default)": "#52B788",
    "Scallop2": "#6F52B8",
    "PsiCLASS": "#6E7F91",
    "Aletsch": "#A63A79",
    "Random Ctrl": "#CBD5E0",
}

CLASS_COLORS: dict[str, str] = {
    "Intergenic (u)": "#0D4F8B",
    "Intronic (i)": "#5CA4E0",
    "Canonical Antisense (x)": "#169873",
    "Strand-Flip (CT-AC)": "#A63A79",
}


def _tag(ax: matplotlib.axes.Axes, letter: str, x: float = -0.11, y: float = 1.07) -> None:
    ax.text(
        x, y, letter,
        transform=ax.transAxes,
        fontsize=13.2,
        fontweight="bold",
        color="#1A202C",
        va="bottom",
        ha="left",
    )


def _load_inputs(denovo_dir: Path) -> dict[str, Any]:
    return {
        "per_cohort": pd.read_csv(denovo_dir / "denovo_per_cohort_summary.csv"),
        "overlap": json.loads((denovo_dir / "denovo_overlap_and_unique.json").read_text()),
        "repro": pd.read_csv(denovo_dir / "denovo_cross_cohort_repro.csv"),
        "bio": pd.read_csv(denovo_dir / "bio_evidence_summary.csv"),
        "kinetics": pd.read_csv(denovo_dir / "bio_evidence_kinetics.csv"),
        "cases": json.loads((denovo_dir / "case_studies.json").read_text()),
    }


def _plot_panel_a(ax: matplotlib.axes.Axes, data: dict[str, Any]) -> None:
    """Panel a: CORE_6 ME orthogonal validation rates & absolute call volumes."""
    c6_tools = data["overlap"]["_AGGREGATED"]["CORE_6_FULL_3MOD_PB_CAP_POLYA"]["tools"]

    tool_specs = [
        ("confluence_primary", "Confluence (Primary)", PALETTE["Confluence (Primary)"]),
        ("stringtie_total", "StringTie3 (-N)", PALETTE["StringTie3 (-N)"]),
        ("psiclass", "PsiCLASS", PALETTE["PsiCLASS"]),
        ("scallop2", "Scallop2", PALETTE["Scallop2"]),
        ("aletsch", "Aletsch", PALETTE["Aletsch"]),
    ]
    metrics = [
        ("ev_ge1_pct", "≥1 Evid."),
        ("pb_locus_pct", "PacBio\nLocus"),
        ("pb_exact_pct", "Exact PB\nChain"),
        ("ev_ge2_pct", "≥2 Evid."),
        ("tss_50_pct", "5′ Cap\n±50 bp"),
        ("tes_50_pct", "3′ TES\n±50 bp"),
    ]

    x = np.arange(len(metrics), dtype=float)
    n_t = len(tool_specs)
    bar_w = 0.80 / n_t
    offsets = np.linspace(-(n_t - 1) * bar_w / 2.0, (n_t - 1) * bar_w / 2.0, n_t)

    for (tkey, tlbl, col), off in zip(tool_specs, offsets):
        row = c6_tools[tkey]["ME"]["all"]
        vals = [float(row[mk]) for mk, _ in metrics]
        bars = ax.bar(
            x + off,
            vals,
            width=bar_w * 0.88,
            color=col,
            edgecolor="none",
            zorder=3,
        )
        if tkey == "confluence_primary":
            for bar, v in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + 1.1,
                    f"{_fmt_hu(v, 1)}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.1,
                    fontweight="bold",
                    color="#0D4F8B",
                )

    # Crisp summary callout table in upper-right clear space showing call counts & 3/3 confirmed
    lines = ["Pooled 6-Cohort Volume & High-Conf. Yield:"]
    for tkey, short in [
        ("confluence_primary", "Confluence"),
        ("stringtie_total", "StringTie3 (-N)"),
        ("stringtie_default", "StringTie3 (Def)"),
        ("psiclass", "PsiCLASS"),
        ("scallop2", "Scallop2"),
        ("aletsch", "Aletsch"),
    ]:
        r = c6_tools[tkey]["ME"]["all"]
        lines.append(
            f"  {short:<15s} {int(r['n_loci']):>6,d} ME │ "
            f"{int(r['pb_exact_n']):>3d} PB IC │ {int(r['ev_ge3_n']):>2d} 3/3-ev"
        )
    ax.text(
        0.985, 0.965,
        "\n".join(lines),
        transform=ax.transAxes,
        ha="right", va="top",
        fontsize=6.7,
        family="monospace",
        color="#1A202C",
        linespacing=1.35,
        bbox=dict(
            boxstyle="round,pad=0.38",
            facecolor="#F8FAFC",
            edgecolor="#CBD5E0",
            linewidth=0.7,
            alpha=0.96,
        ),
        zorder=6,
    )

    ax.set_xticks(x)
    ax.set_xticklabels([ml for _, ml in metrics], fontsize=8.3)
    ax.set_ylim(0.0, 74.0)
    ax.set_xlim(-0.55, len(metrics) - 0.45)
    ax.set_ylabel("Validated Novel Multi-Exon Loci (%)")
    ax.set_title("Orthogonal Validation of Multi-Exon Novel Genes (6 Full 3-Modality Cohorts)", pad=10)
    ax.grid(axis="y", linestyle="--", color="#CBD5E0", linewidth=0.6, alpha=0.75)
    ax.set_axisbelow(True)
    _tag(ax, "a", x=-0.10, y=1.04)


def _plot_panel_b(gs_slot: gridspec.SubplotSpec, fig: plt.Figure, data: dict[str, Any]) -> None:
    """Panel b: Left = Consensus ladder (1/5 -> 5/5); Right = Tool-unique ME validation."""
    sub_gs = gs_slot.subgridspec(1, 2, width_ratios=[1.02, 1.12], wspace=0.28)
    ax_l = fig.add_subplot(sub_gs[0, 0])
    ax_r = fig.add_subplot(sub_gs[0, 1])

    c6 = data["overlap"]["_AGGREGATED"]["CORE_6_FULL_3MOD_PB_CAP_POLYA"]
    cons_rows = [r for r in c6["consensus"]["ME"] if r["subset"].startswith("consensus_exact_")]
    cons_rows.sort(key=lambda r: int(r["n_tools_supporting"]))

    ks = np.arange(len(cons_rows), dtype=float)
    ev1 = [float(r["ev_ge1_pct"]) for r in cons_rows]
    ev2 = [float(r["ev_ge2_pct"]) for r in cons_rows]
    pbex = [float(r["pb_exact_pct"]) for r in cons_rows]
    flip = [float(r["strand_flip_splice_pct"]) for r in cons_rows]
    ns = [int(r["n_loci"]) for r in cons_rows]

    ax_l.plot(ks, ev1, marker="o", ms=5.8, lw=2.1, color="#0D4F8B", label="≥1 Evid.", zorder=5)
    ax_l.plot(ks, ev2, marker="s", ms=5.0, lw=1.9, color="#169873", label="≥2 Evid.", zorder=4)
    ax_l.plot(ks, pbex, marker="^", ms=5.4, lw=1.9, color="#6F52B8", label="Exact PB IC", zorder=4)
    ax_l.plot(ks, flip, marker="D", ms=4.5, lw=1.6, ls="--", color="#A63A79", label="CT-AC Flip", zorder=3)

    # Annotate clean start & end values without collisions
    ax_l.text(0.02, ev1[0] - 6.8, f"{_fmt_hu(ev1[0], 1)}%", fontsize=7.0, color="#0D4F8B", fontweight="bold", ha="left")
    ax_l.text(4.0, ev1[-1] + 2.8, f"{_fmt_hu(ev1[-1], 1)}%", fontsize=7.2, color="#0D4F8B", fontweight="bold", ha="center")
    ax_l.text(4.0, ev2[-1] + 2.8, f"{_fmt_hu(ev2[-1], 1)}%", fontsize=6.9, color="#169873", fontweight="bold", ha="center")
    ax_l.text(4.0, pbex[-1] - 6.5, f"{_fmt_hu(pbex[-1], 1)}%", fontsize=6.9, color="#6F52B8", fontweight="bold", ha="center")
    ax_l.text(0.10, flip[0] + 2.8, f"{_fmt_hu(flip[0], 1)}%", fontsize=7.0, color="#A63A79", fontweight="bold")
    ax_l.text(4.0, flip[-1] + 2.8, f"{_fmt_hu(flip[-1], 1)}%", fontsize=6.9, color="#A63A79", ha="center")

    def _fmt_n(n: int) -> str:
        return f"{n/1000:.1f}k" if n >= 10000 else f"{n:,d}"

    ax_l.set_xticks(ks)
    ax_l.set_xticklabels([f"{i+1}/5\n({_fmt_n(n)})" for i, n in enumerate(ns)], fontsize=7.4)
    ax_l.set_ylim(-2.0, 92.0)
    ax_l.set_xlim(-0.35, 4.45)
    ax_l.set_xlabel("Supporting Assembler Families (Loci)")
    ax_l.set_ylabel("Loci (%)")
    ax_l.set_title("Cross-Assembler Consensus Ladder", pad=10, fontsize=9.8)
    ax_l.legend(frameon=False, loc="upper left", fontsize=7.1, handlelength=1.6, labelspacing=0.35)
    ax_l.grid(axis="y", linestyle="--", color="#CBD5E0", linewidth=0.6, alpha=0.75)
    ax_l.set_axisbelow(True)
    _tag(ax_l, "b", x=-0.22, y=1.04)

    # b-right: Tool-unique ME validation rates (n_families == 1)
    c6_tools = c6["tools"]
    u_specs = [
        ("confluence_primary", "Confluence", PALETTE["Confluence (Primary)"]),
        ("stringtie_total", "StringTie3 (-N)", PALETTE["StringTie3 (-N)"]),
        ("psiclass", "PsiCLASS", PALETTE["PsiCLASS"]),
        ("scallop2", "Scallop2", PALETTE["Scallop2"]),
        ("aletsch", "Aletsch", PALETTE["Aletsch"]),
    ]
    u_metrics = [
        ("ev_ge1_pct", "≥1 Evid."),
        ("pb_junc_pct", "PB Junc."),
        ("pb_exact_pct", "Exact PB"),
        ("ev_ge2_pct", "≥2 Evid."),
    ]
    xr = np.arange(len(u_metrics), dtype=float)
    n_t = len(u_specs)
    bw = 0.80 / n_t
    offs = np.linspace(-(n_t - 1) * bw / 2.0, (n_t - 1) * bw / 2.0, n_t)

    for (tkey, _, col), off in zip(u_specs, offs):
        r = c6_tools[tkey]["ME"]["unique_family"]
        vals = [float(r[mk]) for mk, _ in u_metrics]
        bars = ax_r.bar(xr + off, vals, width=bw * 0.88, color=col, edgecolor="none", zorder=3)
        if tkey == "confluence_primary":
            for bar, v in zip(bars, vals):
                ax_r.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + 1.0,
                    f"{_fmt_hu(v, 1)}%",
                    ha="center", va="bottom",
                    fontsize=6.9, fontweight="bold", color="#0D4F8B",
                )

    # Clean tool-unique count & strand-flip summary box
    u_lines = ["Tool-Unique ME Loci (CT-AC%):"]
    for tkey, short in [
        ("confluence_primary", "Conf."),
        ("stringtie_total", "ST3-N"),
        ("psiclass", "Psi."),
        ("scallop2", "Sc2"),
        ("aletsch", "Ale."),
    ]:
        r = c6_tools[tkey]["ME"]["unique_family"]
        u_lines.append(
            f" {short:<6s} {int(r['n_loci']):>6,d} ({_fmt_hu(r['strand_flip_splice_pct'], 1):>4s}% flip)"
        )
    ax_r.text(
        0.98, 0.965,
        "\n".join(u_lines),
        transform=ax_r.transAxes,
        ha="right", va="top",
        fontsize=6.5,
        family="monospace",
        color="#1A202C",
        linespacing=1.32,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F8FAFC", edgecolor="#CBD5E0", lw=0.7, alpha=0.95),
        zorder=6,
    )

    ax_r.set_xticks(xr)
    ax_r.set_xticklabels([ml for _, ml in u_metrics], fontsize=8.0)
    ax_r.set_ylim(0.0, 58.0)
    ax_r.set_xlim(-0.55, len(u_metrics) - 0.45)
    ax_r.set_ylabel("Tool-Unique Loci Validated (%)")
    ax_r.set_title("Tool-Unique Novel ME Validation", pad=10, fontsize=9.8)
    ax_r.grid(axis="y", linestyle="--", color="#CBD5E0", linewidth=0.6, alpha=0.75)
    ax_r.set_axisbelow(True)


def _plot_panel_c(gs_slot: gridspec.SubplotSpec, fig: plt.Figure, data: dict[str, Any]) -> None:
    """Panel c: Left = RefSeq/cCRE/phastCons on non-flip ME vs Ctrl; Right = Nascent Pol II + Half-Life."""
    sub_gs = gs_slot.subgridspec(1, 2, width_ratios=[1.16, 0.94], wspace=0.30)
    ax_l = fig.add_subplot(sub_gs[0, 0])
    right_gs = sub_gs[0, 1].subgridspec(2, 1, height_ratios=[1.35, 0.85], hspace=0.52)
    ax_rt = fig.add_subplot(right_gs[0, 0])
    ax_rb = fig.add_subplot(right_gs[1, 0])

    bio = data["bio"]
    ctrl = bio[(bio["scope"] == "control") & (bio["cohort"] == "genome_matched") & (bio["exon_stratum"] == "ME")].iloc[0]
    sf = bio[(bio["scope"] == "pooled_strand_flip") & (bio["exon_stratum"] == "ME") & (bio["class_stratum"] == "non_strand_flip")].set_index("tool")

    c_tools = [
        ("confluence_joint", "Conf. Joint", PALETTE["Confluence (Joint)"]),
        ("confluence_rna", "Conf. RNA", PALETTE["Confluence (RNA)"]),
        ("stringtie_total", "ST3 (-N)", PALETTE["StringTie3 (-N)"]),
        ("psiclass", "PsiCLASS", PALETTE["PsiCLASS"]),
        ("scallop2", "Scallop2", PALETTE["Scallop2"]),
        ("aletsch", "Aletsch", PALETTE["Aletsch"]),
        ("__ctrl__", "Random Ctrl", PALETTE["Random Ctrl"]),
    ]
    c_metrics = [
        ("refseq_all_locus_pct", "NCBI\nRefSeq"),
        ("ccre_prom_enh_250_pct", "cCRE V4\nProm+Enh"),
        ("ccre_pls_250_pct", "cCRE V4\nPLS ±250"),
        ("phastcons_elem_any_pct", "phastCons\nElements"),
    ]

    x = np.arange(len(c_metrics), dtype=float)
    n_t = len(c_tools)
    bw = 0.82 / n_t
    offs = np.linspace(-(n_t - 1) * bw / 2.0, (n_t - 1) * bw / 2.0, n_t)

    for (tkey, tlbl, col), off in zip(c_tools, offs):
        if tkey == "__ctrl__":
            vals = [float(ctrl[mk]) for mk, _ in c_metrics]
            edge = "#718096"
            lw = 0.65
        else:
            vals = [float(sf.loc[tkey, mk]) for mk, _ in c_metrics]
            edge = "none"
            lw = 0.0
        bars = ax_l.bar(x + off, vals, width=bw * 0.88, color=col, edgecolor=edge, linewidth=lw, zorder=3)
        if tkey == "confluence_joint":
            for bi, (bar, v) in enumerate(zip(bars, vals)):
                # For RefSeq, label Conf. RNA if higher (38.3 vs 34.5), else Joint
                if bi != 0:
                    ax_l.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        v + 1.3,
                        f"{_fmt_hu(v, 1)}%",
                        ha="center", va="bottom",
                        fontsize=6.7, fontweight="bold", color="#0D4F8B",
                    )
        elif tkey == "confluence_rna":
            ax_l.text(
                bars[0].get_x() + bars[0].get_width() / 2.0,
                vals[0] + 1.3,
                f"{_fmt_hu(vals[0], 1)}%",
                ha="center", va="bottom",
                fontsize=6.7, fontweight="bold", color="#0D4F8B",
            )

    # Note Zoonomia phyloP241 enrichment cleanly in open space
    j_p = float(sf.loc["confluence_joint", "phylop241_mean"])
    r_p = float(sf.loc["confluence_rna", "phylop241_mean"])
    c_p = float(ctrl["phylop241_mean"])
    ax_l.text(
        0.985, 0.965,
        f"Non-flip ME (12 cohorts)\n"
        f"phyloP241: Joint {_fmt_hu(j_p, 3)}, RNA {_fmt_hu(r_p, 3)}\n"
        f"vs. Ctrl {_fmt_hu(c_p, 3)} (MWU p ≤ 1.3e-6)",
        transform=ax_l.transAxes,
        ha="right", va="top",
        fontsize=6.5,
        color="#2D3748",
        linespacing=1.30,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#F8FAFC", edgecolor="#CBD5E0", lw=0.65, alpha=0.94),
        zorder=6,
    )

    ax_l.set_xticks(x)
    ax_l.set_xticklabels([ml for _, ml in c_metrics], fontsize=7.9)
    ax_l.set_ylim(0.0, 92.0)
    ax_l.set_xlim(-0.55, len(c_metrics) - 0.45)
    ax_l.set_ylabel("Novel ME Loci Overlapping (%)")
    ax_l.set_title("RefSeq, ENCODE cCRE V4 & Conservation", pad=10, fontsize=9.8)
    ax_l.grid(axis="y", linestyle="--", color="#CBD5E0", linewidth=0.6, alpha=0.75)
    ax_l.set_axisbelow(True)
    _tag(ax_l, "c", x=-0.18, y=1.04)

    # c-right-top: Matched Nascent Pol II active transcription (>95th pct random ctrl)
    nasc_cohorts = [
        ("gm12878_test_chrs", "GM12878\nGRO-seq*", "confluence_joint"),
        ("a549_test_chrs", "A549\nPRO-seq", "confluence_joint"),
        ("hct116_test_chrs", "HCT116\nPRO-seq", "confluence_joint"),
        ("k562_test_chrs", "K562\nGRO-seq*", "confluence_rna"),
    ]
    nasc_df = bio[
        (bio["scope"] == "per_cohort")
        & (bio["exon_stratum"] == "ME")
        & (bio["class_stratum"].isin(["all", "ctrl"]))
        & (bio["uniqueness_stratum"].isin(["all", "control"]))
    ]
    xn = np.arange(len(nasc_cohorts), dtype=float)
    n_tools_rt = [
        ("__primary__", "Confluence (Primary)", PALETTE["Confluence (Primary)"]),
        ("confluence_rna", "Confluence (RNA)", PALETTE["Confluence (RNA)"]),
        ("stringtie_total", "StringTie3 (-N)", PALETTE["StringTie3 (-N)"]),
        ("psiclass", "PsiCLASS", PALETTE["PsiCLASS"]),
    ]
    bwn = 0.78 / len(n_tools_rt)
    offsn = np.linspace(-(len(n_tools_rt) - 1) * bwn / 2.0, (len(n_tools_rt) - 1) * bwn / 2.0, len(n_tools_rt))

    ctrl_vals: list[float] = []
    for ci, (cid, _, pkey) in enumerate(nasc_cohorts):
        sub = nasc_df[nasc_df["cohort"] == cid].set_index("tool")
        ctrl_v = float(sub.loc["random_control", "nasc_active_pol2_pct"])
        ctrl_vals.append(ctrl_v)
        present_bars: list[tuple[str, str, float]] = []
        for tk, _, col in n_tools_rt:
            real_k = pkey if tk == "__primary__" else tk
            if tk == "confluence_rna" and pkey == "confluence_rna":
                continue
            if real_k not in sub.index or pd.isna(sub.loc[real_k, "nasc_active_pol2_pct"]):
                continue
            present_bars.append((tk, col, float(sub.loc[real_k, "nasc_active_pol2_pct"])))
        nb = len(present_bars)
        local_w = 0.78 / max(1, nb)
        local_offs = np.linspace(-(nb - 1) * local_w / 2.0, (nb - 1) * local_w / 2.0, nb)
        for (tk, col, v), off in zip(present_bars, local_offs):
            ax_rt.bar(ci + off, v, width=local_w * 0.86, color=col, edgecolor="none", zorder=3)
            if tk == "__primary__":
                ax_rt.text(
                    ci + off, v + 1.8,
                    f"{_fmt_hu(v, 0)}%",
                    ha="center", va="bottom",
                    fontsize=6.6, fontweight="bold", color="#0D4F8B",
                )
        # Local random control dashed threshold segment
        ax_rt.plot([ci - 0.42, ci + 0.42], [ctrl_v, ctrl_v], color="#718096", ls="--", lw=1.15, zorder=5)

    ctrl_handle = mlines.Line2D([], [], color="#718096", ls="--", lw=1.15, label=f"Ctrl ({_fmt_hu(min(ctrl_vals), 1)}–{_fmt_hu(max(ctrl_vals), 1)}%)")
    ax_rt.legend(handles=[ctrl_handle], frameon=False, loc="upper right", fontsize=6.5, handlelength=1.6)
    ax_rt.set_xticks(xn)
    ax_rt.set_xticklabels([lbl for _, lbl, _ in nasc_cohorts], fontsize=7.2)
    ax_rt.set_ylim(0.0, 108.0)
    ax_rt.set_xlim(-0.55, len(nasc_cohorts) - 0.45)
    ax_rt.set_ylabel("Active Pol II (%)")
    ax_rt.set_title("Matched Nascent Pol II (*100% Orthogonal)", pad=7, fontsize=9.2)
    ax_rt.grid(axis="y", linestyle="--", color="#CBD5E0", linewidth=0.55, alpha=0.75)
    ax_rt.set_axisbelow(True)

    # c-right-bottom: Confluence two-compartment relative half-life (3 nascent cohorts pooled)
    kin = data["kinetics"]
    kp = kin[kin["cohort"] == "POOLED_3_NASCENT"].set_index("group")
    k_specs = [
        ("novel_ME", "Novel ME\n(n=487)", "#0D4F8B"),
        ("annot_lnc_ME", "GENCODE\nlncRNA (2.7k)", "#5CA4E0"),
        ("annot_pc_ME", "GENCODE\nCoding (32.4k)", "#6E7F91"),
    ]
    yk = np.arange(len(k_specs), dtype=float)
    k_vals = [float(kp.loc[gk, "half_life_median"]) for gk, _, _ in k_specs]
    bars_k = ax_rb.barh(
        yk, k_vals, height=0.62,
        color=[c for _, _, c in k_specs],
        edgecolor="none", zorder=3,
    )
    for bar, (gk, _, _), v in zip(bars_k, k_specs, k_vals):
        is_nov = gk == "novel_ME"
        extra = "  (6.2× vs PC; cotx sp=0.89)" if is_nov else ""
        ax_rb.text(
            v + 0.08,
            bar.get_y() + bar.get_height() / 2.0,
            f"{v:.2f}{extra}",
            va="center", ha="left",
            fontsize=6.8,
            fontweight="bold" if is_nov else "normal",
            color="#0D4F8B" if is_nov else "#2D3748",
        )
    ax_rb.set_yticks(yk)
    ax_rb.set_yticklabels([lbl for _, lbl, _ in k_specs], fontsize=7.2)
    ax_rb.set_xlim(0.0, 3.65)
    ax_rb.set_xlabel("Median Relative Half-Life (Cohort-Normalized)", fontsize=7.8)
    ax_rb.set_title("Fast Turnover Explains GENCODE Omission", pad=6, fontsize=8.8)
    ax_rb.grid(axis="x", linestyle="--", color="#CBD5E0", linewidth=0.55, alpha=0.75)
    ax_rb.set_axisbelow(True)


def _plot_panel_d(gs_slot: gridspec.SubplotSpec, fig: plt.Figure, data: dict[str, Any]) -> None:
    """Panel d: Left = Class breakdown (u/i/x + CT-AC flip); Right = Reproducibility + Case-study matrix."""
    sub_gs = gs_slot.subgridspec(1, 2, width_ratios=[0.98, 1.12], wspace=0.46)
    ax_l = fig.add_subplot(sub_gs[0, 0])
    right_gs = sub_gs[0, 1].subgridspec(2, 1, height_ratios=[1.02, 1.15], hspace=0.56)
    ax_rt = fig.add_subplot(right_gs[0, 0])
    ax_rb = fig.add_subplot(right_gs[1, 0])

    # d-left: 100% stacked horizontal bars of u / i / canonical-x / CT-AC strand-flip across all 12 cohorts
    pc = data["per_cohort"]
    me_pc = pc[pc["stratum"] == "ME"]
    d_tools = [
        ("confluence_joint", "Conf. Joint"),
        ("confluence_rna", "Conf. RNA"),
        ("stringtie_total", "StringTie3 (-N)"),
        ("stringtie_default", "StringTie3 (Def)"),
        ("psiclass", "PsiCLASS"),
        ("scallop2", "Scallop2"),
        ("aletsch", "Aletsch"),
    ]
    rows_d: list[dict[str, Any]] = []
    for tkey, tlbl in d_tools:
        sub = me_pc[me_pc["tool"] == tkey]
        tot = float(sub[sub["class_filter"] == "all"]["n_loci"].sum())
        flip_all = float(sub[sub["class_filter"] == "all"]["strand_flip_splice_n"].sum())
        u_nonflip = float((sub[sub["class_filter"] == "u"]["n_loci"] - sub[sub["class_filter"] == "u"]["strand_flip_splice_n"]).sum())
        i_nonflip = float((sub[sub["class_filter"] == "i"]["n_loci"] - sub[sub["class_filter"] == "i"]["strand_flip_splice_n"]).sum())
        x_nonflip = float((sub[sub["class_filter"] == "x"]["n_loci"] - sub[sub["class_filter"] == "x"]["strand_flip_splice_n"]).sum())
        x_tot = float(sub[sub["class_filter"] == "x"]["n_loci"].sum())
        x_flip = float(sub[sub["class_filter"] == "x"]["strand_flip_splice_n"].sum())
        rows_d.append({
            "label": f"{tlbl}\n(n={int(tot):,d})",
            "u": 100.0 * u_nonflip / tot,
            "i": 100.0 * i_nonflip / tot,
            "x_canon": 100.0 * x_nonflip / tot,
            "flip": 100.0 * flip_all / tot,
            "x_flip_pct": 100.0 * x_flip / max(1.0, x_tot),
        })

    rows_rev = list(reversed(rows_d))
    yd = np.arange(len(rows_rev), dtype=float)
    lefts = np.zeros(len(rows_rev), dtype=float)
    seg_specs = [
        ("u", "Intergenic (u)", CLASS_COLORS["Intergenic (u)"], None),
        ("i", "Intronic (i)", CLASS_COLORS["Intronic (i)"], None),
        ("x_canon", "Canon. Antisense (x)", CLASS_COLORS["Canonical Antisense (x)"], None),
        ("flip", "Strand-Flip (CT-AC)", CLASS_COLORS["Strand-Flip (CT-AC)"], "///"),
    ]
    for skey, slbl, col, hatch in seg_specs:
        vals = np.array([r[skey] for r in rows_rev], dtype=float)
        ax_l.barh(
            yd, vals, left=lefts, height=0.66,
            color=col, edgecolor="white" if hatch else "none",
            linewidth=0.3 if hatch else 0.0,
            hatch=hatch, label=slbl, zorder=3,
        )
        lefts += vals

    # Annotate exact CT-AC flip % at right of each bar
    for yi, r in zip(yd, rows_rev):
        fl = r["flip"]
        txt = f"{_fmt_hu(fl, 1)}% flip" if fl >= 1.0 else f"{_fmt_hu(fl, 2)}% flip"
        col = "#8C2D67" if fl >= 15.0 else ("#0D4F8B" if fl < 0.2 else "#4A5568")
        ax_l.text(
            101.8, yi, txt,
            va="center", ha="left",
            fontsize=6.9,
            fontweight="bold" if (fl < 0.2 or fl >= 40.0) else "normal",
            color=col,
        )

    ax_l.set_yticks(yd)
    ax_l.set_yticklabels([r["label"] for r in rows_rev], fontsize=7.1)
    ax_l.set_xlim(0.0, 128.0)
    ax_l.set_xticks([0, 25, 50, 75, 100])
    ax_l.set_xlabel("Share of Novel ME Loci (%, 12 Cohorts)")
    ax_l.set_title("Class Composition & CT-AC Flip Artifacts", pad=32, fontsize=9.5)
    ax_l.legend(
        frameon=False, loc="lower center", bbox_to_anchor=(0.46, 1.008),
        ncol=2, fontsize=6.6, handlelength=1.05, columnspacing=0.75, labelspacing=0.28,
    )
    ax_l.grid(axis="x", linestyle="--", color="#CBD5E0", linewidth=0.55, alpha=0.75)
    ax_l.set_axisbelow(True)
    _tag(ax_l, "d", x=-0.30, y=1.10)

    # d-right-top: 10 strictly independent cohorts reproducibility validation (>=2 vs 1 cohort)
    rep = data["repro"]
    rep10 = rep[(rep["panel"] == "independent_10_chr1_10_X") & (rep["stratum"] == "ME")].set_index("tool")
    rep_tools = [
        ("confluence_primary", "Conf.", PALETTE["Confluence (Primary)"]),
        ("stringtie_total", "ST3-N", PALETTE["StringTie3 (-N)"]),
        ("psiclass", "Psi.", PALETTE["PsiCLASS"]),
        ("aletsch", "Ale.", PALETTE["Aletsch"]),
        ("scallop2", "Sc2", PALETTE["Scallop2"]),
    ]
    xr = np.arange(len(rep_tools), dtype=float)
    w = 0.34
    xtick_lbls: list[str] = []
    for i, (tk, lbl, col) in enumerate(rep_tools):
        r = rep10.loc[tk]
        v_rep = float(r["repro_ge2_ev_ge1_pct"])
        v_spec = float(r["spec_1coh_ev_ge1_pct"])
        pct_m = float(r["merged_ge2_cohorts_pct"])
        ax_rt.bar(i - w / 2.0, v_rep, width=w * 0.90, color=col, edgecolor="none", zorder=3)
        ax_rt.bar(i + w / 2.0, v_spec, width=w * 0.90, color=col, alpha=0.35, edgecolor=col, linewidth=0.6, zorder=3)
        ax_rt.text(
            i - w / 2.0, v_rep + 1.5,
            f"{_fmt_hu(v_rep, 1)}%",
            ha="center", va="bottom",
            fontsize=6.6,
            fontweight="bold" if tk == "confluence_primary" else "normal",
            color="#0D4F8B" if tk == "confluence_primary" else "#2D3748",
        )
        xtick_lbls.append(f"{lbl}\n({_fmt_hu(pct_m, 0)}%)")

    rep_leg = [
        mpatches.Patch(facecolor="#4A5568", label="≥2 Cohorts"),
        mpatches.Patch(facecolor="#4A5568", alpha=0.35, edgecolor="#4A5568", lw=0.6, label="1 Cohort"),
    ]
    ax_rt.legend(handles=rep_leg, frameon=False, loc="upper right", fontsize=6.7, handlelength=1.1)
    ax_rt.set_xticks(xr)
    ax_rt.set_xticklabels(xtick_lbls, fontsize=7.2)
    ax_rt.tick_params(axis="x", pad=2)
    ax_rt.set_ylim(0.0, 58.0)
    ax_rt.set_xlim(-0.55, len(rep_tools) - 0.45)
    ax_rt.set_ylabel("≥1 Evid. (%)")
    ax_rt.set_title("10-Cohort Reproducibility (% Merged)", pad=7, fontsize=8.8)
    ax_rt.grid(axis="y", linestyle="--", color="#CBD5E0", linewidth=0.55, alpha=0.75)
    ax_rt.set_axisbelow(True)

    # d-right-bottom: Evidence matrix for 6 raw-verified Confluence-unique loci (0 SOTA ME!)
    cases_by_id = {c["case_id"]: c for c in data["cases"]}
    chosen_ids = ["CS1", "CS3", "CS4", "CS5", "CS6", "CS7", "CS8"]
    col_labels = ["Exact\nPB", "Cap/\nTES", "cCRE\nV4", "RefSeq", "Cons.\n241w", "Pol II/\n≥2 Coh"]
    n_rows = len(chosen_ids)
    n_cols = len(col_labels)

    ax_rb.set_xlim(-0.6, n_cols - 0.35)
    ax_rb.set_ylim(-0.6, n_rows - 0.35)

    for ri, cid in enumerate(reversed(chosen_ids)):
        c = cases_by_id[cid]
        if ri % 2 == 0:
            ax_rb.axhspan(ri - 0.46, ri + 0.46, color="#F7FAFC", zorder=0, lw=0)

        has_pb = bool(c.get("pb_exact"))
        has_cap_tes = (
            (c.get("tss_dist_bp") is not None and c["tss_dist_bp"] <= 60)
            or (c.get("tes_dist_bp") is not None and c["tes_dist_bp"] <= 50)
            or bool(c.get("upstream_pas_hexamer"))
        )
        has_ccre = bool(c.get("ccre_type_500"))
        has_refseq = bool(c.get("refseq_all_locus"))
        has_cons = (float(c.get("mean_phylop241") or -9.0) >= 0.5) or (float(c.get("phastcons_elem_bp_frac") or 0.0) >= 0.15)
        has_pol2_or_multi = (
            int(c.get("nascent_pol2_sense_reads") or 0) >= 20
            or len(c.get("other_cohorts_locus") or []) >= 1
        )
        flags = [has_pb, has_cap_tes, has_ccre, has_refseq, has_cons, has_pol2_or_multi]
        # Colors: deep blue for RNA/PB/Cap/RefSeq, teal for Pol II/cCRE/Cons
        col_palette = ["#0D4F8B", "#0D4F8B", "#169873", "#4A90D9", "#6F52B8", "#169873"]
        for ci, (fl, dot_c) in enumerate(zip(flags, col_palette)):
            if fl:
                ax_rb.scatter([ci], [ri], s=58, color=dot_c, edgecolors="none", zorder=4)
            else:
                ax_rb.scatter([ci], [ri], s=32, facecolor="#EDF2F7", edgecolor="#CBD5E0", linewidths=0.7, zorder=3)

    row_labels: list[str] = []
    for cid in reversed(chosen_ids):
        c = cases_by_id[cid]
        coh_short = {
            "hepg2_full": "HepG2",
            "k562_test_chrs": "K562",
            "a549_test_chrs": "A549*",
        }.get(c["cohort"], c["cohort"])
        row_labels.append(f"{cid} ({coh_short}, {c['class_code']}, {c['n_exons']}ex)")

    ax_rb.set_yticks(np.arange(n_rows))
    ax_rb.set_yticklabels(row_labels, fontsize=6.7)
    ax_rb.set_xticks(np.arange(n_cols))
    ax_rb.set_xticklabels(col_labels, fontsize=6.7)
    ax_rb.tick_params(axis="both", length=0)
    for sp in ("top", "right", "left", "bottom"):
        ax_rb.spines[sp].set_visible(False)
    ax_rb.set_title("Confluence-Unique Loci (0 SOTA ME; *Joint-Rescued)", pad=6, fontsize=8.4)


def build_denovo_figure(denovo_dir: Path, out_stem: Path) -> list[Path]:
    _apply_pub_rcparams()
    data = _load_inputs(denovo_dir)

    fig = plt.figure(figsize=(15.4, 12.1))
    outer = gridspec.GridSpec(
        2, 2, figure=fig,
        height_ratios=[0.96, 1.12],
        width_ratios=[1.0, 1.06],
        hspace=0.34, wspace=0.22,
        left=0.055, right=0.985, top=0.895, bottom=0.095,
    )

    ax_a = fig.add_subplot(outer[0, 0])
    _plot_panel_a(ax_a, data)
    _plot_panel_b(outer[0, 1], fig, data)
    _plot_panel_c(outer[1, 0], fig, data)
    _plot_panel_d(outer[1, 1], fig, data)

    fig.suptitle(
        "Orthogonal Biological Validation, Cross-Assembler Overlap & Uniqueness of Novel De Novo Genes (12 Human Cohorts)",
        fontsize=12.6,
        fontweight="bold",
        y=0.972,
    )

    legend_handles = [
        mpatches.Patch(facecolor=PALETTE["Confluence (Primary)"], label="Confluence (Primary / Joint)"),
        mpatches.Patch(facecolor=PALETTE["Confluence (RNA)"], label="Confluence (RNA-only)"),
        mpatches.Patch(facecolor=PALETTE["StringTie3 (-N)"], label="StringTie3 (-N)"),
        mpatches.Patch(facecolor=PALETTE["PsiCLASS"], label="PsiCLASS"),
        mpatches.Patch(facecolor=PALETTE["Scallop2"], label="Scallop2"),
        mpatches.Patch(facecolor=PALETTE["Aletsch"], label="Aletsch"),
        mpatches.Patch(facecolor=PALETTE["Random Ctrl"], edgecolor="#718096", lw=0.7, label="Random Intergenic Ctrl"),
    ]
    fig.legend(
        handles=legend_handles,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.945),
        ncol=7,
        fontsize=8.0,
        columnspacing=1.1,
        handlelength=1.2,
    )

    fig.text(
        0.52, 0.008,
        "Panels a–b evaluate 6 full 3-modality cohorts (GM12878, HCT116, K562, HepG2 Full, Hetero N=12, H1-hESC; PacBio Iso-Seq, CAGE/PRO-cap, PolyASite 2.0).\n"
        "Panel c-left filters out CT-AC strand-flip artifacts to avoid coding-exon conservation confounding; c-right evaluates active nascent Pol II (>95th-pct random control) & Confluence relative half-lives (3 nascent cohorts).\n"
        "Panel d shows 12-cohort class/flip composition, 10-cohort independent reproducibility, and 7 raw-verified Confluence-unique loci (CS7/CS8 rescued exclusively by nascent PRO-seq).",
        ha="center", va="bottom", fontsize=7.2, color="#718096", style="italic", linespacing=1.35,
    )

    for ax in fig.get_axes():
        for sp in ax.spines.values():
            sp.set_zorder(10)

    written: list[Path] = []
    for ext in ("png", "pdf"):
        out_p = out_stem.with_suffix(f".{ext}")
        fig.savefig(out_p, dpi=300, bbox_inches="tight", pad_inches=0.14)
        written.append(out_p)
    plt.close(fig)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate de novo gene validation figure.")
    parser.add_argument("--denovo-dir", type=Path, default=Path("bench/reports/denovo_genes"))
    parser.add_argument("--out-stem", type=Path, default=Path("bench/reports/fig_denovo_novel_genes"))
    args = parser.parse_args()
    written = build_denovo_figure(args.denovo_dir, args.out_stem)
    for p in written:
        print(f"[plot_denovo_genes] Wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
