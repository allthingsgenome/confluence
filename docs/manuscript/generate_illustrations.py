#!/usr/bin/env python3
"""
docs/manuscript/generate_illustrations.py — Generate publication-grade biological and
methodological/architectural illustrations for the Confluence manuscript.

Outputs (300-dpi PNG + editable vector PDF) in docs/manuscript/figures/:
  - fig_illus1_nascent_biology.{png,pdf}
  - fig_illus2_confluence_architecture.{png,pdf}
  - fig_illus3_algorithmic_innovations.{png,pdf}

Strictly follows the visual style contract in bench/eval_suite.py and bench/plot_cross_cohort.py:
  - Helvetica / Nimbus Sans typography, pdf.fonttype=42
  - Confluence Cobalt Blue ramp (#05294E .. #95CAF5, #EDF6FD)
  - Baseline accents (StringTie3 #169873, Scallop2 #6F52B8, PsiCLASS #6E7F91, Aletsch #A63A79, HOMER #8C4287, groHMM #8E9EB0)
  - Cool Slate neutrals (#64748B, #94A3B8, #C2CEDD, #8E9FB2, #CBD5E0, #E2E8F0, #F7FAFC)
  - Solid data curves (ls="-"), borderless dots (alpha=0.8) & filled data tracks, zorder=10 spines
  - No hardcoded "Figure N" text inside artwork
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, PathPatch
from matplotlib.path import Path as MplPath
import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------------
# Exact Project Palette & Typography Contract
# ---------------------------------------------------------------------------
COBALT_DARKEST = "#05294E"   # confluence_nascent
COBALT_DARK = "#0D4F8B"      # confluence_joint / primary Confluence
COBALT_MID_DARK = "#1B6CB5"  # confluence_joint_guided
COBALT_MID = "#328BD4"       # confluence_rna
COBALT_LIGHT = "#63ADE8"     # confluence_rna_guided
COBALT_PALE = "#95CAF5"      # confluence_joint_nofasta
COBALT_BAR_LIGHT = "#85C2F2"
COBALT_SOFT_BG = "#EDF6FD"

BASELINE_STRINGTIE3 = "#169873"
BASELINE_STRINGTIE3_TOTAL = "#4CC3A2"
BASELINE_STRINGTIE3_G = "#0D684E"
BASELINE_SCALLOP2 = "#6F52B8"
BASELINE_PSICLASS = "#6E7F91"
BASELINE_ALETSCH = "#A63A79"
BASELINE_HOMER = "#8C4287"
BASELINE_GROHMM = "#8E9EB0"

SLATE_DARK = "#64748B"
SLATE_MID = "#94A3B8"
SLATE_LIGHT = "#C2CEDD"
SLATE_SINGLE = "#8E9FB2"

TEXT_PRIMARY = "#1A202C"
TEXT_SECONDARY = "#4A5568"
TEXT_MUTED = "#718096"
SPINE_COLOR = "#2D3748"
GRID_COLOR = "#CBD5E0"
CARD_BORDER = "#E2E8F0"
CARD_BG = "#F7FAFC"


def apply_pub_rcparams() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [
            "Helvetica",
            "Helvetica Neue",
            "Nimbus Sans",
            "Arial",
            "Liberation Sans",
            "DejaVu Sans",
        ],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "font.size": 9.3,
        "axes.titlesize": 10.6,
        "axes.titleweight": "semibold",
        "axes.labelsize": 9.2,
        "axes.edgecolor": SPINE_COLOR,
        "axes.linewidth": 0.85,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": SPINE_COLOR,
        "ytick.color": SPINE_COLOR,
        "text.color": TEXT_PRIMARY,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.14,
        "figure.dpi": 150,
    })


def raise_spines(fig: matplotlib.figure.Figure) -> None:
    for ax in fig.get_axes():
        for sp in ax.spines.values():
            sp.set_zorder(10)


def save_figure(fig: matplotlib.figure.Figure, out_dir: Path, stem: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    raise_spines(fig)
    written: list[Path] = []
    for ext in ("png", "pdf"):
        out_path = out_dir / f"{stem}.{ext}"
        fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.14)
        written.append(out_path)
    plt.close(fig)
    return written


def draw_card(
    ax: matplotlib.axes.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    facecolor: str = CARD_BG,
    edgecolor: str = CARD_BORDER,
    lw: float = 0.95,
    pad: float = 0.0,
    rounding: float = 0.014,
    alpha: float = 1.0,
    zorder: float = 1,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad={pad},rounding_size={rounding}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def draw_arrow(
    ax: matplotlib.axes.Axes,
    xy_from: tuple[float, float],
    xy_to: tuple[float, float],
    *,
    color: str = SLATE_DARK,
    lw: float = 1.35,
    rad: float = 0.0,
    mutation_scale: float = 10.5,
    arrowstyle: str = "-|>",
    zorder: float = 5,
    alpha: float = 0.92,
) -> FancyArrowPatch:
    arr = FancyArrowPatch(
        xy_from,
        xy_to,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle=arrowstyle,
        mutation_scale=mutation_scale,
        color=color,
        linewidth=lw,
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def draw_tss_arrow(
    ax: matplotlib.axes.Axes,
    x0: float,
    y_base: float,
    y_top: float,
    x_tip: float,
    *,
    color: str = COBALT_DARKEST,
    lw: float = 1.35,
    mutation_scale: float = 8.5,
    zorder: float = 6,
) -> None:
    """Clean bent promoter TSS arrow: plain vertical stem + single horizontal arrowhead."""
    ax.plot([x0, x0], [y_base, y_top], color=color, lw=lw, ls="-", zorder=zorder, solid_capstyle="butt")
    draw_arrow(ax, (x0, y_top), (x_tip, y_top), color=color, lw=lw, mutation_scale=mutation_scale, zorder=zorder)


def draw_badge(
    ax: matplotlib.axes.Axes,
    x: float,
    y: float,
    text: str,
    color: str,
    *,
    fontsize: float = 6.3,
    zorder: float = 6,
) -> None:
    ax.text(
        x, y, text,
        fontsize=fontsize, fontweight="bold", color="white",
        ha="right", va="top", zorder=zorder,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=color, edgecolor="none", lw=0),
    )


def draw_polyline_arrow(
    ax: matplotlib.axes.Axes,
    pts: list[tuple[float, float]],
    *,
    color: str = SLATE_DARK,
    lw: float = 1.25,
    mutation_scale: float = 9.5,
    zorder: float = 5,
    alpha: float = 0.90,
) -> None:
    if len(pts) < 2:
        return
    if len(pts) > 2:
        xs = [p[0] for p in pts[:-1]]
        ys = [p[1] for p in pts[:-1]]
        ax.plot(xs, ys, color=color, lw=lw, ls="-", alpha=alpha, zorder=zorder, solid_capstyle="round", solid_joinstyle="round")
    draw_arrow(ax, pts[-2], pts[-1], color=color, lw=lw, mutation_scale=mutation_scale, zorder=zorder, alpha=alpha)


def draw_splice_arc(
    ax: matplotlib.axes.Axes,
    x1: float,
    x2: float,
    y_base: float,
    height: float,
    *,
    color: str = COBALT_MID,
    lw: float = 1.4,
    ls: str = "-",
    zorder: float = 4,
    alpha: float = 0.9,
) -> None:
    xm = 0.5 * (x1 + x2)
    verts = [(x1, y_base), (xm, y_base + height), (x2, y_base)]
    codes = [MplPath.MOVETO, MplPath.CURVE3, MplPath.CURVE3]
    patch = PathPatch(
        MplPath(verts, codes),
        facecolor="none",
        edgecolor=color,
        lw=lw,
        ls=ls,
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_patch(patch)


def _gauss(x: np.ndarray, mu: float, sigma: float, amp: float) -> np.ndarray:
    return amp * np.exp(-0.5 * ((x - mu) / sigma) ** 2)


# ---------------------------------------------------------------------------
# Illustration 1: Biological Signals & Failure Modes Modeled by Confluence
# ---------------------------------------------------------------------------
def build_illus1_nascent_biology(out_dir: Path) -> list[Path]:
    fig = plt.figure(figsize=(13.6, 9.1))
    gs = fig.add_gridspec(
        4,
        1,
        height_ratios=[1.18, 0.96, 1.04, 1.52],
        hspace=0.30,
    )

    ax_locus = fig.add_subplot(gs[0])
    ax_nasc = fig.add_subplot(gs[1], sharex=ax_locus)
    ax_rna = fig.add_subplot(gs[2], sharex=ax_locus)
    ax_out = fig.add_subplot(gs[3], sharex=ax_locus)

    x = np.linspace(0.0, 100.0, 2400)

    # Coordinate landmarks (stylized locus [0, 100] kb)
    # Divergent PROMPT (- strand): [10.5, 18.0], TSS at 18.0
    # Gene A (+ strand): TSS=20.0, exons (20-23), (32-36), (47-53); cleavage TES=53.0 (AATAAA), TTZ tail 53->61.5
    # Narrow valley: 61.5 -> 63.5
    # Tandem Gene B (+ strand): TSS=63.5, exons (63.5-67), (73-78); TES=78.0
    # Distal bidirectional eRNA: [85.6, 95.2]

    # ---- Panel a: Locus Diagram ----
    ax_locus.set_xlim(0.0, 100.0)
    ax_locus.set_ylim(-1.24, 1.52)

    ax_locus.axhline(0.0, color=SPINE_COLOR, lw=1.0, ls="-", zorder=2)
    for xv in (20.0, 53.0, 61.5, 63.5, 78.0):
        ax_locus.axvline(xv, color=GRID_COLOR, lw=0.7, ls="--", alpha=0.75, zorder=1)

    ax_locus.text(0.6, 1.25, "Sense (+)", fontsize=8.4, fontweight="semibold", color=COBALT_DARK)
    ax_locus.text(0.6, -0.34, "Antisense (−)", fontsize=8.4, fontweight="semibold", color=BASELINE_ALETSCH)

    # Gene A (+ strand) exons & introns
    gene_a_exons = [(20.0, 23.0), (32.0, 36.0), (47.0, 53.0)]
    ax_locus.plot([20.0, 53.0], [0.46, 0.46], color=COBALT_DARK, lw=1.35, ls="-", zorder=3)
    for st, en in gene_a_exons:
        rect = mpatches.Rectangle((st, 0.31), en - st, 0.30, facecolor=COBALT_DARK, edgecolor="none", lw=0, zorder=4)
        ax_locus.add_patch(rect)
    ax_locus.text(27.5, 0.58, "Intron 1\n(pre-mRNA)", fontsize=7.3, color=TEXT_SECONDARY, ha="center", va="bottom")
    ax_locus.text(41.5, 0.58, "Intron 2", fontsize=7.3, color=TEXT_SECONDARY, ha="center", va="bottom")

    # Clean single-head bent TSS arrow Gene A
    draw_tss_arrow(ax_locus, 20.0, 0.61, 0.96, 24.4, color=COBALT_DARKEST, lw=1.4, mutation_scale=8.5, zorder=6)
    ax_locus.text(20.0, 1.05, "Gene A TSS\n(Pol II pause)", fontsize=7.8, fontweight="bold", color=COBALT_DARKEST, ha="center", va="bottom")

    # Cleavage TES + TTZ readthrough tail
    ax_locus.scatter([53.0], [0.46], s=48, marker="o", color=COBALT_MID, edgecolors="none", linewidths=0, alpha=0.8, zorder=7)
    ax_locus.text(53.0, 0.82, "Cleavage TES\n(AATAAA)", fontsize=7.6, fontweight="semibold", color=COBALT_DARK, ha="center", va="bottom")
    ttz_rect = mpatches.Rectangle((53.0, 0.37), 8.5, 0.18, facecolor=COBALT_PALE, edgecolor="none", lw=0, alpha=0.78, zorder=3)
    ax_locus.add_patch(ttz_rect)
    ax_locus.text(57.2, 0.59, "TTZ tail", fontsize=7.4, color=COBALT_MID_DARK, ha="center", va="bottom", style="italic")

    ax_locus.text(
        62.5, 0.11, "Valley", fontsize=7.0, color=TEXT_MUTED, ha="center", va="bottom", zorder=6,
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.85),
    )

    # Tandem Gene B (+ strand)
    gene_b_exons = [(63.5, 67.0), (73.0, 78.0)]
    ax_locus.plot([63.5, 78.0], [0.46, 0.46], color=COBALT_MID, lw=1.35, ls="-", zorder=3)
    for st, en in gene_b_exons:
        rect = mpatches.Rectangle((st, 0.31), en - st, 0.30, facecolor=COBALT_MID, edgecolor="none", lw=0, zorder=4)
        ax_locus.add_patch(rect)
    draw_tss_arrow(ax_locus, 63.5, 0.61, 0.96, 67.8, color=COBALT_DARK, lw=1.3, mutation_scale=8.5, zorder=6)
    ax_locus.text(68.4, 1.05, "Tandem Gene B\n(pause TSS → TES)", fontsize=7.8, fontweight="bold", color=COBALT_DARK, ha="left", va="bottom")

    # Divergent PROMPT (- strand) colored consistently in antisense plum
    prompt_rect = mpatches.Rectangle((10.5, -0.58), 7.5, 0.24, facecolor=BASELINE_ALETSCH, edgecolor="none", lw=0, alpha=0.82, zorder=4)
    ax_locus.add_patch(prompt_rect)
    draw_tss_arrow(ax_locus, 18.0, -0.58, -0.84, 13.4, color=BASELINE_ALETSCH, lw=1.25, mutation_scale=8.0, zorder=6)
    ax_locus.text(14.2, -1.18, "Divergent PROMPT (unstable, −)", fontsize=7.4, color=BASELINE_ALETSCH, ha="center", va="bottom", fontweight="semibold")

    # Distal Bidirectional eRNA (+/-)
    erna_p = mpatches.Rectangle((90.6, 0.32), 4.6, 0.24, facecolor=COBALT_DARKEST, edgecolor="none", lw=0, alpha=0.85, zorder=4)
    erna_m = mpatches.Rectangle((85.6, -0.56), 4.6, 0.24, facecolor=BASELINE_ALETSCH, edgecolor="none", lw=0, alpha=0.82, zorder=4)
    ax_locus.add_patch(erna_p)
    ax_locus.add_patch(erna_m)
    ax_locus.text(90.4, 0.72, "Distal Bidirectional\neRNA (+ / −)", fontsize=7.6, fontweight="semibold", color=COBALT_DARKEST, ha="center", va="bottom")

    ax_locus.set_yticks([])
    ax_locus.spines["left"].set_visible(False)
    ax_locus.spines["bottom"].set_visible(False)
    ax_locus.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    ax_locus.set_title("Multi-Gene Genomic Locus: Promoter Pausing, Cleavage vs. Termination, & Unstable Transcription", pad=8)
    ax_locus.text(-0.045, 1.06, "a", transform=ax_locus.transAxes, fontsize=13.0, fontweight="bold", color=TEXT_PRIMARY)

    # ---- Track 1: Active Pol II Nascent (PRO-seq 1-bp 3' ends) ----
    nasc_plus = (
        0.04
        + _gauss(x, 20.4, 0.45, 3.25)
        + np.where((x >= 20.6) & (x <= 53.0), 0.78 + 0.12 * np.sin(0.8 * x), 0.0)
        + np.where((x > 53.0) & (x <= 61.5), 0.78 * np.exp(-(x - 53.0) / 3.1), 0.0)
        + _gauss(x, 63.9, 0.45, 2.55)
        + np.where((x >= 64.1) & (x <= 78.0), 0.65 + 0.08 * np.cos(0.9 * x), 0.0)
        + np.where((x > 78.0) & (x <= 81.5), 0.50 * np.exp(-(x - 78.0) / 1.4), 0.0)
        + _gauss(x, 91.0, 0.50, 1.65)
        + np.where((x >= 91.2) & (x <= 95.2), 0.45 * np.exp(-(x - 91.2) / 2.2), 0.0)
    )
    nasc_minus = -(
        0.04
        + _gauss(x, 17.6, 0.48, 1.85)
        + np.where((x >= 10.5) & (x <= 17.5), 0.48 * np.exp(-(17.5 - x) / 3.6), 0.0)
        + _gauss(x, 89.8, 0.50, 1.55)
        + np.where((x >= 85.6) & (x <= 89.7), 0.42 * np.exp(-(89.7 - x) / 2.1), 0.0)
    )

    for xv in (20.0, 53.0, 61.5, 63.5, 78.0):
        ax_nasc.axvline(xv, color=GRID_COLOR, lw=0.7, ls="--", alpha=0.75, zorder=1)
    ax_nasc.axhline(0.0, color=SPINE_COLOR, lw=0.7, ls="-", zorder=2)

    ax_nasc.fill_between(x, 0.0, nasc_plus, color=COBALT_DARKEST, alpha=0.20, edgecolor="none", linewidth=0, zorder=2)
    ax_nasc.plot(x, nasc_plus, color=COBALT_DARKEST, lw=1.4, ls="-", alpha=0.8, zorder=4, label="PRO-seq (+ strand 3′ ends)")
    ax_nasc.fill_between(x, 0.0, nasc_minus, color=BASELINE_ALETSCH, alpha=0.18, edgecolor="none", linewidth=0, zorder=2)
    ax_nasc.plot(x, nasc_minus, color=BASELINE_ALETSCH, lw=1.3, ls="-", alpha=0.8, zorder=4, label="PRO-seq (− strand 3′ ends)")

    ax_nasc.text(22.0, 2.35, "Pause spike", fontsize=7.4, fontweight="semibold", color=COBALT_DARKEST, va="center")
    ax_nasc.text(57.3, 1.08, "Post-PAS TTZ decay", fontsize=7.3, color=COBALT_MID_DARK, ha="center")
    ax_nasc.text(14.0, -1.78, "PROMPT (−)", fontsize=7.3, color=BASELINE_ALETSCH, ha="center")
    ax_nasc.text(90.4, 2.25, "eRNA (+/−)", fontsize=7.3, color=COBALT_DARKEST, ha="center")

    ax_nasc.set_ylim(-2.35, 3.95)
    ax_nasc.set_ylabel("Active Pol II\n(PRO-seq)")
    ax_nasc.set_yticks([-1.5, 0.0, 1.5, 3.0])
    ax_nasc.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    ax_nasc.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.43, 1.01), fontsize=7.8, ncol=2)
    ax_nasc.grid(axis="y", linestyle="--", color=GRID_COLOR, lw=0.55, alpha=0.7)
    ax_nasc.set_axisbelow(True)

    # ---- Track 2: Steady-State RNA-seq (Total RNA vs PolyA+ RNA) ----
    def exon_plateau(x_arr: np.ndarray, exons: list[tuple[float, float]], amp: float, ramp5: bool = False) -> np.ndarray:
        y_out = np.zeros_like(x_arr)
        for idx, (st, en) in enumerate(exons):
            m = (x_arr >= st) & (x_arr <= en)
            val = np.full_like(x_arr, amp)
            if ramp5 and idx == 0:
                t = np.clip((x_arr - st) / max(0.5, en - st), 0.0, 1.0)
                val = amp * (0.18 + 0.82 * np.sqrt(t))
            y_out = np.where(m, val, y_out)
        return y_out

    polya_cov = (
        0.02
        + exon_plateau(x, gene_a_exons, 2.25, ramp5=True)
        + exon_plateau(x, gene_b_exons, 1.85, ramp5=True)
        + np.where((x > 53.0) & (x <= 56.8), 0.45 * np.exp(-(x - 53.0) / 1.7), 0.0)
    )
    # Slightly elevated on exons (+0.15) so Total RNA visibly spans exons + introns + readthrough
    total_cov = (
        polya_cov
        + exon_plateau(x, gene_a_exons, 0.16, ramp5=False)
        + exon_plateau(x, gene_b_exons, 0.14, ramp5=False)
        + np.where((x > 23.0) & (x < 32.0), 0.62, 0.0)
        + np.where((x > 36.0) & (x < 47.0), 0.52, 0.0)
        + np.where((x > 53.0) & (x <= 63.5), 0.42 * np.exp(-(x - 53.0) / 4.2), 0.0)
        + np.where((x > 67.0) & (x < 73.0), 0.44, 0.0)
    )

    for xv in (20.0, 53.0, 61.5, 63.5, 78.0):
        ax_rna.axvline(xv, color=GRID_COLOR, lw=0.7, ls="--", alpha=0.75, zorder=1)

    ax_rna.fill_between(x, 0.0, total_cov, color=BASELINE_STRINGTIE3_TOTAL, alpha=0.20, edgecolor="none", linewidth=0, zorder=2)
    ax_rna.plot(x, total_cov, color=BASELINE_STRINGTIE3_TOTAL, lw=1.35, ls="-", alpha=0.8, zorder=3, label="Total RNA-seq (pre-mRNA + readthrough)")
    ax_rna.fill_between(x, 0.0, polya_cov, color=COBALT_MID, alpha=0.24, edgecolor="none", linewidth=0, zorder=3)
    ax_rna.plot(x, polya_cov, color=COBALT_MID, lw=1.5, ls="-", alpha=0.8, zorder=4, label="PolyA+ RNA-seq (mature exons)")

    draw_splice_arc(ax_rna, 23.0, 32.0, 2.41, 0.68, color=COBALT_DARK, lw=1.3, zorder=5)
    draw_splice_arc(ax_rna, 36.0, 47.0, 2.41, 0.74, color=COBALT_DARK, lw=1.3, zorder=5)
    draw_splice_arc(ax_rna, 67.0, 73.0, 1.99, 0.64, color=COBALT_DARK, lw=1.3, zorder=5)
    ax_rna.text(27.5, 1.00, "Pre-mRNA intron\nfloor (Total RNA)", fontsize=7.2, color=BASELINE_STRINGTIE3_G, ha="center")
    ax_rna.text(58.6, 0.64, "Readthrough\nbridge", fontsize=7.2, color=BASELINE_STRINGTIE3_G, ha="center")
    ax_rna.text(90.5, 0.40, "Absent in\nsteady-state RNA", fontsize=7.2, color=TEXT_MUTED, ha="center", style="italic")

    ax_rna.set_ylim(0.0, 3.65)
    ax_rna.set_ylabel("Steady-State\nRNA-seq")
    ax_rna.set_yticks([0.0, 1.5, 3.0])
    ax_rna.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    ax_rna.legend(frameon=False, loc="upper left", fontsize=7.7, ncol=2)
    ax_rna.grid(axis="y", linestyle="--", color=GRID_COLOR, lw=0.55, alpha=0.7)
    ax_rna.set_axisbelow(True)

    # ---- Panel b: Conventional RNA-Only vs Confluence Joint Output ----
    ax_out.set_ylim(0.0, 3.30)
    for xv in (20.0, 53.0, 61.5, 63.5, 78.0):
        ax_out.axvline(xv, color=GRID_COLOR, lw=0.7, ls="--", alpha=0.75, zorder=1)

    ax_out.axhspan(1.94, 3.12, color=CARD_BG, alpha=0.95, zorder=0, lw=0)
    ax_out.axhspan(0.10, 1.80, color=COBALT_SOFT_BG, alpha=0.80, zorder=0, lw=0)

    # Conventional RNA-Only Assembly
    ax_out.text(0.8, 2.52, "Conventional\nRNA-Only\nAssembly", fontsize=8.3, fontweight="semibold", color=SLATE_DARK, va="center", linespacing=1.22)
    conv_exons = [(21.5, 36.0), (47.0, 67.0), (73.0, 79.6)]
    ax_out.plot([21.5, 79.6], [2.48, 2.48], color=SLATE_DARK, lw=1.35, ls="-", zorder=3)
    for st, en in conv_exons:
        rect = mpatches.Rectangle((st, 2.36), en - st, 0.24, facecolor=SLATE_MID, edgecolor="none", lw=0, zorder=4)
        ax_out.add_patch(rect)
    ax_out.scatter([21.5, 58.2, 79.6], [2.48, 2.48, 2.48], s=36, marker="o", color=BASELINE_ALETSCH, edgecolors="none", linewidths=0, alpha=0.8, zorder=6)
    ax_out.text(21.5, 2.78, "1) 5′ TSS truncated", fontsize=7.3, color=BASELINE_ALETSCH, fontweight="semibold", ha="center")
    ax_out.text(29.0, 2.08, "2) Spurious intron retention", fontsize=7.3, color=BASELINE_ALETSCH, fontweight="semibold", ha="center")
    ax_out.text(58.5, 2.78, "3) False chimeric Gene A–B fusion", fontsize=7.3, color=BASELINE_ALETSCH, fontweight="semibold", ha="center")
    ax_out.text(79.6, 2.78, "4) 3′ drag", fontsize=7.3, color=BASELINE_ALETSCH, fontweight="semibold", ha="center")
    ax_out.text(90.5, 2.48, "Missed PROMPT & eRNA", fontsize=7.2, color=TEXT_MUTED, ha="center", style="italic")

    # Confluence Joint Output (plain biological labels; joint mode filters mature-overlapping TUs from nascent sidecar)
    ax_out.text(0.8, 1.58, "Confluence Joint Output", fontsize=8.4, fontweight="bold", color=COBALT_DARK, va="center")
    ax_out.text(0.8, 1.16, "Mature\nisoforms", fontsize=7.6, fontweight="semibold", color=COBALT_DARK, va="center")
    ax_out.text(0.8, 0.48, "Unstable\nregulatory TUs", fontsize=7.6, fontweight="semibold", color=COBALT_DARKEST, va="center")

    ax_out.plot([20.0, 53.0], [1.14, 1.14], color=COBALT_DARK, lw=1.45, ls="-", zorder=3)
    for st, en in gene_a_exons:
        rect = mpatches.Rectangle((st, 1.02), en - st, 0.24, facecolor=COBALT_DARK, edgecolor="none", lw=0, zorder=4)
        ax_out.add_patch(rect)
    ax_out.plot([63.5, 78.0], [1.14, 1.14], color=COBALT_MID, lw=1.45, ls="-", zorder=3)
    for st, en in gene_b_exons:
        rect = mpatches.Rectangle((st, 1.02), en - st, 0.24, facecolor=COBALT_MID, edgecolor="none", lw=0, zorder=4)
        ax_out.add_patch(rect)

    ax_out.scatter([20.0, 53.0, 63.5, 78.0], [1.14, 1.14, 1.14, 1.14], s=40, marker="o", color=COBALT_DARKEST, edgecolors="none", linewidths=0, alpha=0.8, zorder=6)
    ax_out.text(31.5, 1.48, "Pre-mRNA intron filtered", fontsize=7.3, color=COBALT_DARK, fontweight="semibold", ha="center")
    ax_out.text(53.0, 1.48, "Exact TES", fontsize=7.3, color=COBALT_MID_DARK, fontweight="semibold", ha="center")
    ax_out.text(62.5, 1.48, "Bridge split", fontsize=7.3, color=COBALT_DARK, fontweight="semibold", ha="center")
    ax_out.text(78.0, 1.48, "Exact TES", fontsize=7.3, color=COBALT_MID_DARK, fontweight="semibold", ha="center")

    # Joint-mode unstable regulatory TUs (mature-overlapping gene-body TUs are suppressed from sidecar & attached as mature attributes)
    rect_p = mpatches.Rectangle((10.5, 0.40), 7.5, 0.22, facecolor=BASELINE_ALETSCH, edgecolor="none", lw=0, alpha=0.85, zorder=4)
    ax_out.add_patch(rect_p)
    ax_out.text(14.25, 0.16, "Divergent PROMPT (−)", fontsize=7.2, color=BASELINE_ALETSCH, ha="center", va="bottom", fontweight="semibold")

    rect_e_as = mpatches.Rectangle((85.5, 0.40), 4.7, 0.22, facecolor=BASELINE_ALETSCH, edgecolor="none", lw=0, alpha=0.85, zorder=4)
    rect_e_s = mpatches.Rectangle((90.7, 0.40), 4.5, 0.22, facecolor=COBALT_DARKEST, edgecolor="none", lw=0, alpha=0.85, zorder=4)
    ax_out.add_patch(rect_e_as)
    ax_out.add_patch(rect_e_s)
    ax_out.text(90.35, 0.16, "Bidirectional eRNA (+ / −)", fontsize=7.2, color=COBALT_DARKEST, ha="center", va="bottom", fontweight="semibold")

    ax_out.text(
        50.0, 0.48,
        "Isoform kinetics (synthesis, relative half-life, co-tx splicing) → .kinetics.tsv;\n5-state NDR regulatory TUs & enhancer–promoter links → .nascent.gtf & .ep_links.tsv",
        fontsize=6.9, color=TEXT_SECONDARY, ha="center", va="center", style="italic", linespacing=1.24,
    )

    ax_out.set_yticks([])
    ax_out.spines["left"].set_visible(False)
    ax_out.set_xlabel("Stylized Genomic Locus Position (kb)")
    ax_out.set_xticks([0, 20, 40, 60, 80, 100])
    ax_out.set_xticklabels(["0", "20 kb", "40 kb", "60 kb", "80 kb", "100 kb"])
    ax_out.set_title("Assembly Resolution: Failure Modes of RNA-Only Methods vs. Confluence Joint Inference", pad=10)
    ax_out.text(-0.045, 1.07, "b", transform=ax_out.transAxes, fontsize=13.0, fontweight="bold", color=TEXT_PRIMARY)

    fig.suptitle(
        "Nascent vs. Steady-State Transcriptional Signals & Assembly Failure Modes Modeled by Confluence",
        fontsize=12.4,
        fontweight="bold",
        y=0.995,
    )
    return save_figure(fig, out_dir, "fig_illus1_nascent_biology")


# ---------------------------------------------------------------------------
# Illustration 2: High-Level Confluence Two-Pass Visual Overview (Fig 1 Style)
# ---------------------------------------------------------------------------
def build_illus2_confluence_architecture(out_dir: Path) -> list[Path]:
    fig, ax = plt.subplots(figsize=(15.4, 9.2))
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 100.0)
    ax.axis("off")

    ax.text(
        50.0, 98.2,
        "Confluence v2.0 Overview: Two-Pass Self-Calibrating Transcriptome Assembly",
        fontsize=12.8, fontweight="bold", color=TEXT_PRIMARY, ha="center", va="top",
    )
    ax.text(
        50.0, 94.8,
        "Tri-modal workflow from short-read RNA-seq, optional long reads, and nascent tracks to SNV-phased isoforms, kinetics, and regulatory links",
        fontsize=8.4, color=TEXT_SECONDARY, ha="center", va="top", style="italic",
    )

    # ==================================================================
    # Panel a: Pass 1 — Streaming Self-Calibration, Tiling & Matching
    # ==================================================================
    ax.text(1.4, 90.6, "a", fontsize=13.0, fontweight="bold", color=TEXT_PRIMARY, ha="left", va="center")
    ax.text(
        3.6, 90.6,
        "Pass 1: Concurrent Streaming, Automatic Calibration & Cross-Modality Matching",
        fontsize=10.0, fontweight="bold", color=COBALT_DARK, ha="left", va="center",
    )
    draw_card(ax, 1.4, 53.2, 97.2, 35.2, facecolor=CARD_BG, edgecolor=CARD_BORDER, lw=1.0, rounding=1.4, zorder=1)

    p1_xs = [3.0, 27.0, 51.0, 75.0]
    p1_w = 21.8
    p1_y, p1_h = 55.2, 31.2
    p1_titles = [
        ("1. Multi-Sample Inputs", COBALT_MID),
        ("2. Automatic Calibration", COBALT_DARK),
        ("3. 2 Mb Genomic Tiles", SLATE_DARK),
        ("4. Cross-Modality Matching", COBALT_MID_DARK),
    ]
    for x0, (ttl, col) in zip(p1_xs, p1_titles):
        draw_card(ax, x0, p1_y, p1_w, p1_h, facecolor="white", edgecolor=CARD_BORDER, lw=0.95, rounding=1.0, zorder=2)
        ax.text(x0 + 0.5 * p1_w, p1_y + p1_h - 1.5, ttl, fontsize=8.4, fontweight="bold", color=col, ha="center", va="top", zorder=4)

    for i in range(3):
        x_l = p1_xs[i] + p1_w + 0.25
        x_r = p1_xs[i + 1] - 0.25
        draw_arrow(ax, (x_l, p1_y + 0.5 * p1_h), (x_r, p1_y + 0.5 * p1_h), color=COBALT_DARK, lw=1.5, mutation_scale=10.5, zorder=5)

    # --- Vignette a1: Multi-Sample Tri-Modal Inputs ---
    x0 = p1_xs[0]
    ax.text(x0 + 1.2, 82.4, "N RNA-seq libraries (--rna)", fontsize=7.1, fontweight="semibold", color=COBALT_DARK, ha="left", va="center", zorder=4)
    rna_rows = [
        (79.6, COBALT_MID, False, "PolyA+"),
        (76.9, BASELINE_STRINGTIE3_TOTAL, True, "Total"),
    ]
    for ry, rcol, has_intron, rlbl in rna_rows:
        if has_intron:
            ax.add_patch(mpatches.Rectangle((x0 + 1.4, ry - 0.42), 14.0, 0.84, facecolor=rcol, alpha=0.22, edgecolor="none", zorder=3))
        ax.plot([x0 + 1.4, x0 + 15.4], [ry, ry], color=rcol, lw=0.9, alpha=0.75, zorder=3)
        for ex_s, ex_w in [(1.4, 2.9), (6.4, 3.3), (11.9, 3.5)]:
            ax.add_patch(mpatches.Rectangle((x0 + ex_s, ry - 0.78), ex_w, 1.56, facecolor=rcol, alpha=0.85, edgecolor="none", zorder=4))
        draw_splice_arc(ax, x0 + 4.3, x0 + 6.4, ry + 0.78, 0.75, color=rcol, lw=0.82, zorder=4)
        draw_splice_arc(ax, x0 + 9.7, x0 + 11.9, ry + 0.78, 0.75, color=rcol, lw=0.82, zorder=4)
        ax.text(x0 + 16.1, ry, rlbl, fontsize=6.3, color=TEXT_MUTED, ha="left", va="center", zorder=4)

    ax.text(x0 + 1.2, 73.7, "L Long reads (--long, opt.)", fontsize=7.1, fontweight="semibold", color=BASELINE_SCALLOP2, ha="left", va="center", zorder=4)
    ly_lr = 70.9
    ax.plot([x0 + 1.4, x0 + 15.4], [ly_lr, ly_lr], color=BASELINE_SCALLOP2, lw=1.15, alpha=0.85, zorder=3)
    for ex_s, ex_w in [(1.4, 2.9), (6.4, 3.3), (11.9, 3.5)]:
        ax.add_patch(mpatches.Rectangle((x0 + ex_s, ly_lr - 0.78), ex_w, 1.56, facecolor=BASELINE_SCALLOP2, alpha=0.88, edgecolor="none", zorder=4))
    ax.text(x0 + 16.1, ly_lr, "HiFi/\nONT", fontsize=6.1, color=TEXT_MUTED, ha="left", va="center", linespacing=1.08, zorder=4)

    ax.text(x0 + 1.2, 67.5, "M Nascent tracks (--nascent)", fontsize=7.1, fontweight="semibold", color=COBALT_DARKEST, ha="left", va="center", zorder=4)
    nx = np.linspace(x0 + 1.4, x0 + 15.4, 120)
    ny_base = 63.8
    n_pos = 2.0 * np.exp(-0.5 * ((nx - (x0 + 4.2)) / 0.42) ** 2) + 0.52 * np.clip((nx - (x0 + 4.2)) / 1.0, 0, 1) * np.exp(-np.maximum(0, nx - (x0 + 13.0)) / 1.2)
    n_neg = 1.3 * np.exp(-0.5 * ((nx - (x0 + 3.0)) / 0.35) ** 2)
    ax.plot([x0 + 1.4, x0 + 15.4], [ny_base, ny_base], color=GRID_COLOR, lw=0.7, zorder=3)
    ax.fill_between(nx, ny_base, ny_base + n_pos, color=COBALT_DARKEST, alpha=0.25, edgecolor="none", zorder=3)
    ax.plot(nx, ny_base + n_pos, color=COBALT_DARKEST, lw=1.1, alpha=0.85, zorder=4)
    ax.fill_between(nx, ny_base, ny_base - n_neg, color=BASELINE_ALETSCH, alpha=0.24, edgecolor="none", zorder=3)
    ax.plot(nx, ny_base - n_neg, color=BASELINE_ALETSCH, lw=1.0, alpha=0.85, zorder=4)
    ax.text(x0 + 16.1, ny_base + 0.2, "PRO/\nGRO", fontsize=6.2, color=TEXT_MUTED, ha="left", va="center", linespacing=1.08, zorder=4)

    draw_card(ax, x0 + 1.2, 56.5, 9.2, 3.8, facecolor=CARD_BG, edgecolor=SLATE_MID, lw=0.8, rounding=0.5, zorder=3)
    ax.text(x0 + 5.8, 58.4, "FASTA (−f, opt.)", fontsize=6.4, fontweight="semibold", color=SLATE_DARK, ha="center", va="center", zorder=4)
    draw_card(ax, x0 + 11.4, 56.5, 9.2, 3.8, facecolor="#F0FAF6", edgecolor=BASELINE_STRINGTIE3, lw=0.8, rounding=0.5, zorder=3)
    ax.text(x0 + 16.0, 58.4, "Guide (−G, opt.)", fontsize=6.4, fontweight="semibold", color=BASELINE_STRINGTIE3_G, ha="center", va="center", zorder=4)

    # --- Vignette a2: Automatic Library Calibration ---
    x0 = p1_xs[1]
    gx = np.linspace(x0 + 2.0, x0 + p1_w - 2.0, 140)
    gy0 = 72.4
    bg_curve = 6.2 * np.exp(-0.5 * ((gx - (x0 + 5.6)) / 1.4) ** 2)
    act_curve = 4.9 * np.exp(-0.5 * ((gx - (x0 + 14.8)) / 2.8) ** 2)
    ax.plot([x0 + 2.0, x0 + p1_w - 2.0], [gy0, gy0], color=SPINE_COLOR, lw=0.8, zorder=4)
    ax.fill_between(gx, gy0, gy0 + bg_curve, color=SLATE_MID, alpha=0.28, edgecolor="none", zorder=3)
    ax.plot(gx, gy0 + bg_curve, color=SLATE_DARK, lw=1.2, alpha=0.85, zorder=4)
    ax.fill_between(gx, gy0, gy0 + act_curve, color=COBALT_MID, alpha=0.26, edgecolor="none", zorder=3)
    ax.plot(gx, gy0 + act_curve, color=COBALT_DARK, lw=1.3, alpha=0.85, zorder=4)
    ax.plot([x0 + 9.4, x0 + 9.4], [gy0, gy0 + 7.2], color=BASELINE_ALETSCH, lw=1.0, ls="--", zorder=5)
    ax.text(x0 + 5.6, gy0 + 7.2, "Noise", fontsize=6.7, color=SLATE_DARK, ha="center", va="bottom", fontweight="semibold", zorder=5)
    ax.text(x0 + 15.2, gy0 + 6.0, "Active signal", fontsize=6.7, color=COBALT_DARK, ha="center", va="bottom", fontweight="semibold", zorder=5)
    ax.text(x0 + 0.5 * p1_w, gy0 - 1.2, "Self-fit background vs. signal", fontsize=6.5, color=TEXT_MUTED, ha="center", va="top", zorder=4)

    by0 = 60.4
    ax.plot([x0 + 2.2, x0 + 19.6], [by0, by0], color=SPINE_COLOR, lw=0.8, zorder=4)
    ax.add_patch(mpatches.Rectangle((x0 + 3.2, by0), 2.0, 6.2, facecolor=COBALT_MID, alpha=0.85, edgecolor="none", zorder=3))
    ax.add_patch(mpatches.Rectangle((x0 + 5.5, by0), 2.0, 0.7, facecolor=SLATE_LIGHT, alpha=0.85, edgecolor="none", zorder=3))
    ax.text(x0 + 5.35, by0 - 0.8, "PolyA+", fontsize=6.5, color=COBALT_DARK, ha="center", va="top", fontweight="semibold", zorder=4)
    ax.add_patch(mpatches.Rectangle((x0 + 10.0, by0), 2.0, 6.2, facecolor=COBALT_MID, alpha=0.85, edgecolor="none", zorder=3))
    ax.add_patch(mpatches.Rectangle((x0 + 12.3, by0), 2.0, 2.7, facecolor=BASELINE_STRINGTIE3_TOTAL, alpha=0.82, edgecolor="none", zorder=3))
    ax.text(x0 + 12.15, by0 - 0.8, "Total RNA", fontsize=6.5, color=BASELINE_STRINGTIE3_G, ha="center", va="top", fontweight="semibold", zorder=4)
    ax.text(x0 + 17.0, by0 + 4.0, "Exon vs.\nintron\nfloor", fontsize=6.2, color=TEXT_MUTED, ha="center", va="center", linespacing=1.15, zorder=4)

    ax.text(x0 + 0.5 * p1_w, 56.3, "Infers strand, active depth, SNVs, LR noise & Pol II", fontsize=6.1, color=TEXT_SECONDARY, ha="center", va="bottom", style="italic", zorder=4)

    # --- Vignette a3: 2 Mb Genomic Tile Sketches ---
    x0 = p1_xs[2]
    ty = 75.5
    tile_cols = [COBALT_DARK, COBALT_MID, COBALT_LIGHT, COBALT_MID, COBALT_DARK, SLATE_MID]
    tw = 2.95
    for idx, tc in enumerate(tile_cols):
        tx = x0 + 1.8 + idx * (tw + 0.12)
        ax.add_patch(FancyBboxPatch((tx, ty), tw, 3.6, boxstyle="round,pad=0.05,rounding_size=0.45", facecolor=tc, alpha=0.82, edgecolor="none", zorder=3))
    bx1, bx2 = x0 + 1.8 + (tw + 0.12), x0 + 1.8 + (tw + 0.12) + tw
    ax.plot([bx1, bx1, bx2, bx2], [ty + 4.2, ty + 5.0, ty + 5.0, ty + 4.2], color=COBALT_DARK, lw=1.0, zorder=4)
    ax.text(0.5 * (bx1 + bx2), ty + 5.4, "2 Mb tile", fontsize=6.8, fontweight="semibold", color=COBALT_DARK, ha="center", va="bottom", zorder=4)

    gy_b = 68.0
    ax.plot([x0 + 1.8 + 2 * (tw + 0.12) - 0.06] * 2, [gy_b - 2.0, ty], color=GRID_COLOR, lw=0.9, ls="--", zorder=2)
    ax.plot([x0 + 4.6, x0 + 13.8], [gy_b, gy_b], color=COBALT_DARKEST, lw=1.2, zorder=3)
    for es, ew in [(4.6, 2.2), (9.8, 2.0), (12.6, 1.4)]:
        ax.add_patch(mpatches.Rectangle((x0 + es, gy_b - 0.9), ew, 1.8, facecolor=COBALT_DARKEST, alpha=0.85, edgecolor="none", zorder=4))
    draw_splice_arc(ax, x0 + 6.8, x0 + 9.8, gy_b + 0.9, 2.1, color=BASELINE_ALETSCH, lw=1.2, zorder=5)
    ax.text(x0 + 14.5, gy_b + 0.2, "Cross-tile\nbridge", fontsize=6.4, color=BASELINE_ALETSCH, fontweight="semibold", ha="left", va="center", linespacing=1.1, zorder=5)

    draw_card(ax, x0 + 2.0, 59.8, 17.8, 3.0, facecolor=CARD_BG, edgecolor=CARD_BORDER, lw=0.8, rounding=0.5, zorder=3)
    ax.add_patch(FancyBboxPatch((x0 + 2.2, 60.0), 11.2, 2.6, boxstyle="round,pad=0.0,rounding_size=0.4", facecolor=COBALT_BAR_LIGHT, alpha=0.9, edgecolor="none", zorder=4))
    ax.text(x0 + 7.8, 61.3, "256 MiB RAM", fontsize=6.3, fontweight="semibold", color=COBALT_DARKEST, ha="center", va="center", zorder=5)
    ax.text(x0 + 16.6, 61.3, "Zstd spill", fontsize=6.2, color=TEXT_MUTED, ha="center", va="center", zorder=5)
    ax.text(x0 + 0.5 * p1_w, 56.3, "Streamed RNA, long-read & nascent sketches", fontsize=6.3, color=TEXT_SECONDARY, ha="center", va="bottom", style="italic", zorder=4)

    # --- Vignette a4: Cross-Modality Sample Affinity Heatmap ---
    x0 = p1_xs[3]
    aff = np.array([
        [0.92, 0.12, 0.08],
        [0.88, 0.15, 0.10],
        [0.10, 0.89, 0.14],
        [0.08, 0.11, 0.12],
        [0.11, 0.10, 0.85],
    ])
    cw_a, ch_a = 3.6, 2.65
    hx0 = x0 + 6.4
    hy0 = 63.4
    for r in range(5):
        ax.text(hx0 - 0.7, hy0 + (4 - r + 0.5) * ch_a, f"RNA {r + 1}", fontsize=6.4, color=TEXT_SECONDARY, ha="right", va="center", zorder=4)
        for c in range(3):
            v = aff[r, c]
            col = COBALT_DARK if v >= 0.85 else (COBALT_MID if v > 0.5 else "#EDF2F7")
            rx_c = hx0 + c * cw_a
            ry_c = hy0 + (4 - r) * ch_a
            ax.add_patch(mpatches.Rectangle((rx_c, ry_c), cw_a - 0.25, ch_a - 0.25, facecolor=col, edgecolor="white", lw=0.7, zorder=3))
            if v > 0.5:
                # Crisp vector checkmark (no missing unicode glyphs)
                cx_m = rx_c + 0.5 * (cw_a - 0.25)
                cy_m = ry_c + 0.5 * (ch_a - 0.25)
                ax.plot([cx_m - 0.62, cx_m - 0.12, cx_m + 0.72], [cy_m - 0.05, cy_m - 0.52, cy_m + 0.52], color="white", lw=1.3, solid_capstyle="round", solid_joinstyle="round", zorder=5)
    for c in range(3):
        ax.text(hx0 + c * cw_a + 0.5 * (cw_a - 0.25), hy0 + 5 * ch_a + 0.9, f"N{c + 1}", fontsize=6.6, color=COBALT_DARKEST, fontweight="semibold", ha="center", va="bottom", zorder=4)
    ax.text(x0 + 0.5 * p1_w, hy0 - 1.4, "RNA 4 stays RNA-only (unmatched)", fontsize=6.3, color=SLATE_DARK, ha="center", va="top", zorder=4)
    ax.text(x0 + 0.5 * p1_w, 56.3, "Gates nascent evidence to matched loci only", fontsize=6.4, color=TEXT_SECONDARY, ha="center", va="bottom", style="italic", zorder=4)

    # ==================================================================
    # Clean Transition Between Pass 1 & Pass 2
    # ==================================================================
    draw_arrow(ax, (50.0, 53.1), (50.0, 46.8), color=COBALT_DARK, lw=1.8, mutation_scale=12.0, zorder=5)
    draw_card(ax, 52.0, 48.2, 46.6, 3.6, facecolor="white", edgecolor=COBALT_BAR_LIGHT, lw=0.85, rounding=0.6, zorder=4)
    ax.text(
        75.3, 50.0,
        "Parallel heaviest-first tile workers → canonical order restored (bit-identical across threads)",
        fontsize=7.0, color=COBALT_DARK, ha="center", va="center", style="italic", zorder=5,
    )

    # ==================================================================
    # Panel b: Pass 2 — Parallel Locus Assembly, Phasing & Outputs
    # ==================================================================
    ax.text(1.4, 48.0, "b", fontsize=13.0, fontweight="bold", color=TEXT_PRIMARY, ha="left", va="center")
    ax.text(
        3.6, 48.0,
        "Pass 2: Multi-Scale Boundaries, Splice-Graph Phasing & Locus-Level Output",
        fontsize=10.0, fontweight="bold", color=COBALT_DARKEST, ha="left", va="center",
    )
    draw_card(ax, 1.4, 3.2, 97.2, 43.0, facecolor=COBALT_SOFT_BG, edgecolor=COBALT_BAR_LIGHT, lw=1.1, rounding=1.4, alpha=0.62, zorder=1)

    p2_xs = [2.8, 22.0, 41.2, 60.4, 79.6]
    p2_w = 17.6
    p2_y, p2_h = 5.4, 38.6
    p2_titles = [
        ("1. BoundaryNet", COBALT_DARK),
        ("2. Split & 5-State NDR", COBALT_DARKEST),
        ("3. Hybrid Splice Graph", COBALT_MID),
        ("4. Safe-NMF & Kinetics", COBALT_MID_DARK),
        ("5. Scorer Gate & Outputs", COBALT_DARK),
    ]
    for x0, (ttl, col) in zip(p2_xs, p2_titles):
        draw_card(ax, x0, p2_y, p2_w, p2_h, facecolor="white", edgecolor=CARD_BORDER, lw=0.95, rounding=1.0, zorder=2)
        ax.text(x0 + 0.5 * p2_w, p2_y + p2_h - 1.5, ttl, fontsize=8.2, fontweight="bold", color=col, ha="center", va="top", zorder=4)

    for i in range(4):
        x_l = p2_xs[i] + p2_w + 0.15
        x_r = p2_xs[i + 1] - 0.15
        draw_arrow(ax, (x_l, p2_y + 0.54 * p2_h), (x_r, p2_y + 0.54 * p2_h), color=COBALT_DARK, lw=1.4, mutation_scale=10.0, zorder=5)

    # --- Vignette b1: Multi-Scale Boundary Detection ---
    x0 = p2_xs[0]
    bx = np.linspace(x0 + 1.2, x0 + p2_w - 1.2, 160)
    by_n = 30.8
    by_r = 19.8
    body_ramp = np.clip((bx - (x0 + 3.6)) / 0.6, 0.0, 1.0)
    body_decay = np.where(bx <= x0 + 10.2, 1.0, np.exp(-(bx - (x0 + 10.2)) / 1.4))
    bn = (
        5.6 * np.exp(-0.5 * ((bx - (x0 + 3.4)) / 0.35) ** 2)
        + 1.6 * body_ramp * body_decay
        + 4.4 * np.exp(-0.5 * ((bx - (x0 + 13.6)) / 0.35) ** 2)
    )
    ax.plot([x0 + 1.2, x0 + p2_w - 1.2], [by_n, by_n], color=SPINE_COLOR, lw=0.7, zorder=3)
    ax.fill_between(bx, by_n, by_n + bn, color=COBALT_DARKEST, alpha=0.22, edgecolor="none", zorder=3)
    ax.plot(bx, by_n + bn, color=COBALT_DARKEST, lw=1.1, alpha=0.85, zorder=4)
    br = np.zeros_like(bx)
    br[(bx >= x0 + 3.4) & (bx <= x0 + 10.2)] = 5.2
    br[(bx > x0 + 10.2) & (bx < x0 + 13.6)] = 0.7 * np.exp(-(bx[(bx > x0 + 10.2) & (bx < x0 + 13.6)] - (x0 + 10.2)) / 1.0)
    br[(bx >= x0 + 13.6) & (bx <= x0 + 16.0)] = 4.4
    ax.plot([x0 + 1.2, x0 + p2_w - 1.2], [by_r, by_r], color=SPINE_COLOR, lw=0.7, zorder=3)
    ax.fill_between(bx, by_r, by_r + br, color=COBALT_MID, alpha=0.24, edgecolor="none", zorder=3)
    ax.plot(bx, by_r + br, color=COBALT_MID, lw=1.2, alpha=0.85, zorder=4)
    for px_m, col_m, lbl_m, lx_m, ly_m in [
        (x0 + 3.4, COBALT_DARKEST, "5′ TSS", x0 + 5.7, 37.3),
        (x0 + 10.2, COBALT_MID, "3′ TES", x0 + 7.9, 27.1),
        (x0 + 12.2, BASELINE_ALETSCH, "Split", x0 + 12.2, 16.8),
    ]:
        if lbl_m == "5′ TSS":
            y_dot = by_n + float(np.interp(px_m, bx, bn))
        elif lbl_m == "3′ TES":
            y_dot = by_r + 5.2
        else:
            y_dot = by_r + float(np.interp(px_m, bx, br))
        ax.plot([px_m, px_m], [18.5, max(36.8, y_dot + 0.5)], color=col_m, lw=0.85, ls="--", alpha=0.75, zorder=3)
        ax.scatter([px_m], [y_dot], s=32, marker="o", color=col_m, edgecolors="none", alpha=0.9, zorder=6)
        ax.text(lx_m, ly_m, lbl_m, fontsize=6.7, fontweight="bold", color=col_m, ha="center", va="center", zorder=6)
    ax.text(x0 + 0.5 * p2_w, 13.8, "24-ch sparse light-cone + AVX-512", fontsize=6.1, color=COBALT_MID_DARK, ha="center", va="center", zorder=4)
    ax.text(x0 + 0.5 * p2_w, 7.0, "10.3 kb coarse → 1-bp TSS,\npoly(A) TES & split valleys", fontsize=6.3, color=TEXT_SECONDARY, ha="center", va="bottom", style="italic", linespacing=1.2, zorder=4)

    # --- Vignette b2: Fusion Splitting & Nascent TUs ---
    x0 = p2_xs[1]
    ax.text(x0 + 1.2, 37.8, "Tandem genes split cleanly", fontsize=6.9, fontweight="semibold", color=COBALT_DARK, ha="left", va="center", zorder=4)
    y_sp = 32.8
    ax.plot([x0 + 1.4, x0 + 9.2], [y_sp, y_sp], color=COBALT_DARK, lw=1.3, zorder=3)
    for es, ew in [(1.4, 2.2), (5.0, 2.0), (8.0, 1.2)]:
        ax.add_patch(mpatches.Rectangle((x0 + es, y_sp - 1.1), ew, 2.2, facecolor=COBALT_DARK, alpha=0.85, edgecolor="none", zorder=4))
    ax.plot([x0 + 11.4, x0 + 16.2], [y_sp, y_sp], color=COBALT_MID, lw=1.3, zorder=3)
    for es, ew in [(11.4, 1.8), (14.2, 2.0)]:
        ax.add_patch(mpatches.Rectangle((x0 + es, y_sp - 1.1), ew, 2.2, facecolor=COBALT_MID, alpha=0.85, edgecolor="none", zorder=4))
    ax.plot([x0 + 10.3, x0 + 10.3], [y_sp - 2.6, y_sp + 2.6], color=BASELINE_ALETSCH, lw=1.3, ls="--", zorder=5)
    ax.text(x0 + 5.3, y_sp - 2.3, "Gene A", fontsize=6.6, fontweight="bold", color=COBALT_DARK, ha="center", va="top", zorder=4)
    ax.text(x0 + 13.8, y_sp - 2.3, "Gene B", fontsize=6.6, fontweight="bold", color=COBALT_MID, ha="center", va="top", zorder=4)

    ax.text(x0 + 1.2, 25.5, "2-strand 5-state NDR HSMM", fontsize=6.7, fontweight="semibold", color=COBALT_DARKEST, ha="left", va="center", zorder=4)
    y_st = 19.0
    ax.plot([x0 + 1.2, x0 + p2_w - 1.2], [y_st, y_st], color=SPINE_COLOR, lw=0.7, zorder=3)
    ax.add_patch(mpatches.Rectangle((x0 + 4.4, y_st + 0.5), 1.6, 2.0, facecolor=COBALT_DARKEST, alpha=0.92, edgecolor="none", zorder=4))
    ax.add_patch(mpatches.Rectangle((x0 + 6.0, y_st + 0.5), 4.0, 2.0, facecolor=COBALT_MID, alpha=0.75, edgecolor="none", zorder=4))
    ax.add_patch(mpatches.Rectangle((x0 + 10.0, y_st + 0.5), 1.4, 2.0, facecolor=COBALT_PALE, alpha=0.90, edgecolor="none", zorder=4))
    ax.text(x0 + 7.9, y_st + 2.9, "Pause → Body → TTZ", fontsize=6.1, color=COBALT_DARKEST, fontweight="semibold", ha="center", va="bottom", zorder=4)
    ax.add_patch(mpatches.Rectangle((x0 + 1.5, y_st - 2.5), 2.5, 2.0, facecolor=BASELINE_ALETSCH, alpha=0.85, edgecolor="none", zorder=4))
    ax.text(x0 + 2.75, y_st - 3.0, "PROMPT", fontsize=6.1, color=BASELINE_ALETSCH, fontweight="semibold", ha="center", va="top", zorder=4)
    ax.add_patch(mpatches.Rectangle((x0 + 12.6, y_st - 2.5), 1.8, 2.0, facecolor=BASELINE_ALETSCH, alpha=0.85, edgecolor="none", zorder=4))
    ax.add_patch(mpatches.Rectangle((x0 + 14.7, y_st + 0.5), 1.8, 2.0, facecolor=COBALT_DARKEST, alpha=0.85, edgecolor="none", zorder=4))
    ax.text(x0 + 14.55, y_st - 3.0, "NDR eRNA", fontsize=6.1, color=COBALT_DARKEST, fontweight="semibold", ha="center", va="top", zorder=4)
    ax.text(x0 + 0.5 * p2_w, 7.0, "Prevents gene fusions &\ncouples NDR regulatory TUs", fontsize=6.3, color=TEXT_SECONDARY, ha="center", va="bottom", style="italic", linespacing=1.2, zorder=4)

    # --- Vignette b3: Nascent-Calibrated Splice Graph ---
    x0 = p2_xs[2]
    y_sg = 27.6
    for es, ew in [(1.4, 2.8), (6.8, 3.2), (12.8, 3.4)]:
        ax.add_patch(mpatches.Rectangle((x0 + es, y_sg - 1.5), ew, 3.0, facecolor=COBALT_DARK, alpha=0.88, edgecolor="none", zorder=4))
    draw_splice_arc(ax, x0 + 4.2, x0 + 6.8, y_sg + 1.5, 4.2, color=COBALT_MID, lw=1.7, zorder=5)
    draw_splice_arc(ax, x0 + 10.0, x0 + 12.8, y_sg + 1.5, 4.2, color=COBALT_MID, lw=1.7, zorder=5)
    draw_splice_arc(ax, x0 + 4.2, x0 + 12.8, y_sg + 1.5, 7.6, color=BASELINE_SCALLOP2, lw=1.4, zorder=5)
    ax.text(x0 + 8.8, y_sg + 9.4, "SR + snapped LR anchors", fontsize=6.4, fontweight="semibold", color=COBALT_DARK, ha="center", va="bottom", zorder=5)

    draw_splice_arc(ax, x0 + 3.0, x0 + 13.8, y_sg - 1.5, -4.6, color=SLATE_LIGHT, lw=1.0, ls="--", zorder=3)
    ax.text(x0 + 8.4, y_sg - 6.6, "× Noise / 5′-trunc pruned", fontsize=6.2, color=BASELINE_ALETSCH, fontweight="semibold", ha="center", va="top", zorder=5)

    ax.plot([x0 + 2.0, x0 + 15.6], [14.8, 14.8], color=SPINE_COLOR, lw=0.75, zorder=4)
    ax.add_patch(mpatches.Rectangle((x0 + 2.8, 14.8), 3.4, 2.0, facecolor=BASELINE_STRINGTIE3_TOTAL, alpha=0.32, edgecolor="none", zorder=3))
    ax.plot([x0 + 2.0, x0 + 15.6], [17.6, 17.6], color=BASELINE_STRINGTIE3_G, lw=1.0, ls="--", zorder=4)
    ax.text(x0 + 11.4, 16.1, "Pre-mRNA floor", fontsize=6.3, color=BASELINE_STRINGTIE3_G, fontweight="semibold", ha="center", va="center", zorder=4)
    ax.text(x0 + 0.5 * p2_w, 7.0, "ONT consensus, depth floor,\n& unspliced lncRNA guards", fontsize=6.3, color=TEXT_SECONDARY, ha="center", va="bottom", style="italic", linespacing=1.2, zorder=4)

    # --- Vignette b4: Multi-Sample Covariation NMF-Flow ---
    x0 = p2_xs[3]
    ax.text(x0 + 1.2, 37.8, "Phased multi-sample paths", fontsize=6.8, fontweight="semibold", color=COBALT_MID_DARK, ha="left", va="center", zorder=4)
    for py_i, pcol, exs_i in [
        (33.8, COBALT_DARK, [(1.6, 2.2), (5.2, 2.4), (9.2, 2.6), (13.4, 2.6)]),
        (30.2, SLATE_DARK, [(1.6, 2.2), (6.0, 2.4), (10.4, 2.2), (13.4, 2.6)]),
        (26.6, BASELINE_ALETSCH, [(1.6, 2.2), (5.2, 2.4), (10.4, 2.2), (13.4, 2.6)]),
    ]:
        ax.plot([x0 + 1.6, x0 + 16.0], [py_i, py_i], color=pcol, lw=1.0, zorder=3)
        for es, ew in exs_i:
            ax.add_patch(mpatches.Rectangle((x0 + es, py_i - 0.7), ew, 1.4, facecolor=pcol, alpha=0.88, edgecolor="none", zorder=4))

    by_f = 15.0
    ax.plot([x0 + 1.4, x0 + p2_w - 1.4], [by_f, by_f], color=SPINE_COLOR, lw=0.75, zorder=4)
    samp_bars = [
        (2.8,  [(COBALT_DARK, 7.2), (SLATE_DARK, 0.8)]),
        (5.8,  [(COBALT_DARK, 5.8), (SLATE_DARK, 1.4)]),
        (8.8,  [(COBALT_DARK, 1.0), (SLATE_DARK, 6.8)]),
        (11.8, [(COBALT_DARK, 0.8), (SLATE_DARK, 5.4)]),
        (14.8, [(BASELINE_ALETSCH, 6.6)]),
    ]
    bw = 0.62
    bgap = 0.08
    for s_idx, (sx, bvals) in enumerate(samp_bars):
        n_b = len(bvals)
        tot_w = n_b * bw + (n_b - 1) * bgap
        for bi, (bc, bh) in enumerate(bvals):
            bx_c = x0 + sx - 0.5 * tot_w + bi * (bw + bgap)
            ax.add_patch(mpatches.Rectangle((bx_c, by_f), bw, bh, facecolor=bc, alpha=0.85, edgecolor="none", zorder=3))
        ax.text(x0 + sx, by_f - 0.9, f"S{s_idx + 1}", fontsize=6.3, color=BASELINE_ALETSCH if s_idx == 4 else TEXT_MUTED, fontweight="bold" if s_idx == 4 else "normal", ha="center", va="top", zorder=4)
    ax.text(x0 + 14.8, by_f + 7.2, "1-of-N", fontsize=6.3, fontweight="bold", color=BASELINE_ALETSCH, ha="center", va="bottom", zorder=5)
    ax.text(x0 + 0.5 * p2_w, 7.0, "SNV phasing, exact FDSC,\nsafe certs & kinetics", fontsize=6.3, color=TEXT_SECONDARY, ha="center", va="bottom", style="italic", linespacing=1.2, zorder=4)

    # --- Vignette b5: Locus Gate & Final Outputs ---
    x0 = p2_xs[4]
    ax.text(x0 + 1.2, 37.8, "Unified 48-dim PathScorerNet", fontsize=6.4, fontweight="semibold", color=COBALT_DARK, ha="left", va="center", zorder=4)
    bar_x0 = x0 + 2.0
    bar_max = 12.6
    gate_x = bar_x0 + 0.45 * bar_max
    ax.plot([gate_x, gate_x], [27.0, 36.2], color=BASELINE_ALETSCH, lw=1.0, ls="--", zorder=5)
    for by_c, val, col_c in [
        (34.2, 0.94, COBALT_DARK),
        (31.4, 0.81, COBALT_MID),
        (28.6, 0.11, SLATE_LIGHT),
    ]:
        ax.add_patch(mpatches.Rectangle((bar_x0, by_c - 0.85), val * bar_max, 1.7, facecolor=col_c, alpha=0.88, edgecolor="none", zorder=4))
        ax.text(bar_x0 + val * bar_max + 0.5, by_c, f"{val:.2f}", fontsize=6.3, color=col_c if val > 0.45 else TEXT_MUTED, fontweight="semibold", ha="left", va="center", zorder=5)
    ax.text(gate_x, 26.2, "Expected-F1 τ*", fontsize=6.4, color=BASELINE_ALETSCH, fontweight="semibold", ha="center", va="top", zorder=5)

    outs = [
        (18.8, COBALT_DARK, "Isoforms (.gtf)", "Phased + safe certs + kinetics"),
        (12.8, COBALT_MID, "Quant & Kinetics (.tsv)", ".quant.tsv & .kinetics.tsv"),
        (6.8, BASELINE_ALETSCH, "NDR TUs & E–P Links", ".nascent.gtf & .ep_links.tsv"),
    ]
    for oy, ocol, otitle, osub in outs:
        draw_card(ax, x0 + 0.9, oy, p2_w - 1.8, 5.0, facecolor=CARD_BG, edgecolor=ocol, lw=0.9, rounding=0.6, zorder=3)
        ax.text(x0 + 1.6, oy + 3.4, otitle, fontsize=6.45, fontweight="bold", color=ocol, ha="left", va="center", zorder=4)
        ax.text(x0 + 1.6, oy + 1.4, osub, fontsize=6.2, color=TEXT_SECONDARY, ha="left", va="center", zorder=4)

    return save_figure(fig, out_dir, "fig_illus2_confluence_architecture")


# ---------------------------------------------------------------------------
# Illustration 3: High-Level Visual Guide to NMF-Flow & Neural Scoring
# ---------------------------------------------------------------------------
def build_illus3_algorithmic_innovations(out_dir: Path) -> list[Path]:
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(15.4, 8.2), gridspec_kw={"width_ratios": [1.0, 1.02], "wspace": 0.08}
    )

    # ==================================================================
    # Panel a: Long-Range Phasing via Multi-Sample Covariation (NMF-Flow)
    # ==================================================================
    ax_a.set_xlim(0.0, 100.0)
    ax_a.set_ylim(0.0, 100.0)
    ax_a.axis("off")

    ax_a.text(-0.02, 1.015, "a", transform=ax_a.transAxes, fontsize=13.0, fontweight="bold", color=TEXT_PRIMARY)
    ax_a.text(
        50.0, 99.0,
        "Safe-NMF-Flow: Exact Phasing, Identifiability & Kinetics",
        fontsize=10.2, fontweight="bold", color=TEXT_PRIMARY, ha="center", va="top",
    )

    # ---- Step 1: The Short-Read Phasing Ambiguity ----
    draw_card(ax_a, 1.2, 65.8, 97.6, 29.8, facecolor=CARD_BG, edgecolor=CARD_BORDER, lw=0.95, rounding=1.3, zorder=1)
    ax_a.text(3.6, 93.4, "1. Ambiguity: Short Reads Cannot Span Distant Alternative Exons", fontsize=8.3, fontweight="bold", color=COBALT_DARK, ha="left", va="top", zorder=4)

    exons_sg = [
        (5.0, 79.8, 10.0, 4.4, COBALT_DARKEST, "Ex1"),
        (23.0, 84.8, 10.0, 4.2, COBALT_MID, "Ex2a"),
        (23.0, 74.8, 10.0, 4.2, SLATE_DARK, "Ex2b"),
        (42.0, 79.8, 16.0, 4.4, COBALT_DARKEST, "Ex3 (>300 bp)"),
        (67.0, 84.8, 10.0, 4.2, COBALT_MID, "Ex4a"),
        (67.0, 74.8, 10.0, 4.2, SLATE_DARK, "Ex4b"),
        (85.0, 79.8, 10.0, 4.4, COBALT_DARKEST, "Ex5"),
    ]
    for ex, ey, ew, eh, col, lbl in exons_sg:
        draw_card(ax_a, ex, ey, ew, eh, facecolor=col, edgecolor="none", lw=0, rounding=0.55, zorder=4)
        ax_a.text(ex + 0.5 * ew, ey + 0.5 * eh, lbl, fontsize=7.2, fontweight="bold", color="white", ha="center", va="center", zorder=5)

    for (x1, y1), (x2, y2), col in [
        ((15.0, 82.8), (22.9, 86.9), COBALT_MID),
        ((33.0, 86.9), (41.9, 82.8), COBALT_MID),
        ((58.0, 82.8), (66.9, 86.9), COBALT_MID),
        ((77.0, 86.9), (84.9, 82.8), COBALT_MID),
        ((15.0, 81.2), (22.9, 76.9), SLATE_DARK),
        ((33.0, 76.9), (41.9, 81.2), SLATE_DARK),
        ((58.0, 81.2), (66.9, 76.9), SLATE_DARK),
        ((77.0, 76.9), (84.9, 81.2), SLATE_DARK),
    ]:
        draw_arrow(ax_a, (x1, y1), (x2, y2), color=col, lw=1.35, mutation_scale=8.0, zorder=3)

    for rx1, rx2, ry_r, rcol in [
        (25.8, 46.6, 71.8, COBALT_MID),
        (53.4, 74.2, 71.8, COBALT_MID),
        (26.8, 47.4, 69.8, SLATE_DARK),
        (52.6, 73.2, 69.8, SLATE_DARK),
    ]:
        ax_a.plot([rx1, rx2], [ry_r, ry_r], color=rcol, lw=0.85, ls="--", alpha=0.65, zorder=3)
        ax_a.add_patch(mpatches.Rectangle((rx1, ry_r - 0.55), 4.2, 1.1, facecolor=rcol, alpha=0.82, edgecolor="none", zorder=4))
        ax_a.add_patch(mpatches.Rectangle((rx2 - 4.2, ry_r - 0.55), 4.2, 1.1, facecolor=rcol, alpha=0.82, edgecolor="none", zorder=4))
    ax_a.text(50.0, 66.9, "Short reads cannot bridge Ex3; het-SNVs (−f), cohort covariation, or optional --long anchors resolve distant bubbles", fontsize=6.6, color=TEXT_MUTED, ha="center", va="bottom", style="italic", zorder=5)

    # ---- Step 2: Cohort Expression Covariation & Single-Sample Residual ----
    draw_card(ax_a, 1.2, 29.8, 97.6, 33.4, facecolor="white", edgecolor=CARD_BORDER, lw=0.95, rounding=1.3, zorder=1)
    ax_a.text(3.6, 61.1, "2. Cohort Covariation Links Distant Exons — Residuals Protect 1-of-N", fontsize=8.3, fontweight="bold", color=COBALT_DARK, ha="left", va="top", zorder=4)

    draw_card(ax_a, 3.6, 36.2, 35.6, 20.6, facecolor=COBALT_SOFT_BG, edgecolor=COBALT_BAR_LIGHT, lw=0.85, rounding=0.9, zorder=2)
    ax_a.text(21.4, 55.6, "S1–S2: Ex2a & Ex4a covary", fontsize=7.1, fontweight="bold", color=COBALT_DARK, ha="center", va="top", zorder=4)

    draw_card(ax_a, 41.2, 36.2, 35.6, 20.6, facecolor=CARD_BG, edgecolor=CARD_BORDER, lw=0.85, rounding=0.9, zorder=2)
    ax_a.text(59.0, 55.6, "S3–S4: Ex2b & Ex4b covary", fontsize=7.1, fontweight="bold", color=SLATE_DARK, ha="center", va="top", zorder=4)

    draw_card(ax_a, 78.8, 36.2, 17.6, 20.6, facecolor="#FDF2F8", edgecolor="#E6B8D3", lw=0.85, rounding=0.9, zorder=2)
    ax_a.text(87.6, 55.6, "S5: Rare 1-of-N", fontsize=7.1, fontweight="bold", color=BASELINE_ALETSCH, ha="center", va="top", zorder=4)

    ex_profiles = [
        (6.4,  "Sample 1", [8.8, 8.6, 1.4, 1.5]),
        (23.0, "Sample 2", [7.0, 6.9, 2.9, 2.8]),
        (44.0, "Sample 3", [1.5, 1.6, 8.8, 8.7]),
        (60.6, "Sample 4", [2.4, 2.3, 7.0, 6.8]),
        (81.4, "Sample 5", [7.8, 0.8, 0.9, 7.7]),
    ]
    ex_cols = [COBALT_DARK, COBALT_MID, SLATE_DARK, SLATE_MID]
    ex_names = ["2a", "4a", "2b", "4b"]
    y_bar0 = 41.3
    for sx, slbl, heights in ex_profiles:
        ax_a.plot([sx - 0.6, sx + 12.8], [y_bar0, y_bar0], color=SPINE_COLOR, lw=0.75, zorder=3)
        for bi, (h, col, en) in enumerate(zip(heights, ex_cols, ex_names)):
            bx = sx + bi * 3.1
            bcol = BASELINE_ALETSCH if (slbl == "Sample 5" and bi in (0, 3)) else col
            ax_a.add_patch(mpatches.Rectangle((bx, y_bar0), 2.3, h, facecolor=bcol, alpha=0.86, edgecolor="none", zorder=4))
            ax_a.text(bx + 1.15, y_bar0 - 0.65, en, fontsize=6.0, color=TEXT_MUTED, ha="center", va="top", zorder=4)
        ax_a.text(sx + 6.1, 36.8, slbl, fontsize=6.8, fontweight="semibold", color=BASELINE_ALETSCH if slbl == "Sample 5" else TEXT_PRIMARY, ha="center", va="bottom", zorder=4)

    ax_a.text(
        50.0, 31.4,
        "Diploid SNV haplotypes + SVD covariation phase shared isoforms (S1–S4); per-sample seeds protect 1-of-N (S5)",
        fontsize=6.6, color=TEXT_SECONDARY, ha="center", va="bottom", style="italic", zorder=4,
    )

    # ---- Step 3: Resolved Full-Length Isoform Catalog ----
    draw_card(ax_a, 1.2, 1.8, 97.6, 25.4, facecolor=COBALT_SOFT_BG, edgecolor=COBALT_MID, lw=1.05, rounding=1.3, alpha=0.72, zorder=1)
    ax_a.text(3.6, 25.3, "3. Exact FDSC, Identifiability Certificates & Two-Compartment Kinetics", fontsize=8.1, fontweight="bold", color=COBALT_DARKEST, ha="left", va="top", zorder=4)

    iso_rows = [
        (19.2, "Isoform 1 (2a + 4a)", "S1–S2 · safe cert", COBALT_DARK, [(26.0, 6.4, COBALT_DARKEST), (36.4, 6.4, COBALT_MID), (47.0, 9.6, COBALT_DARKEST), (60.6, 6.4, COBALT_MID), (71.0, 6.4, COBALT_DARKEST)]),
        (13.2, "Isoform 2 (2b + 4b)", "S3–S4 · safe cert", SLATE_DARK, [(26.0, 6.4, COBALT_DARKEST), (36.4, 6.4, SLATE_DARK), (47.0, 9.6, COBALT_DARKEST), (60.6, 6.4, SLATE_DARK), (71.0, 6.4, COBALT_DARKEST)]),
        (7.2,  "Isoform 3 (2a + 4b)", "S5 (1-of-N) · safe", BASELINE_ALETSCH, [(26.0, 6.4, COBALT_DARKEST), (36.4, 6.4, COBALT_MID), (47.0, 9.6, COBALT_DARKEST), (60.6, 6.4, SLATE_DARK), (71.0, 6.4, COBALT_DARKEST)]),
    ]
    for iy, ilbl, itag, icol, iexs in iso_rows:
        ax_a.text(3.8, iy, ilbl, fontsize=7.2, fontweight="bold", color=icol, ha="left", va="center", zorder=4)
        ax_a.plot([26.0, 77.4], [iy, iy], color=icol, lw=1.45 if icol == BASELINE_ALETSCH else 1.25, alpha=0.85, zorder=3)
        for es, ew, ecol in iexs:
            ax_a.add_patch(mpatches.Rectangle((es, iy - 1.15), ew, 2.3, facecolor=ecol, alpha=0.88, edgecolor="none", zorder=4))
        ax_a.text(79.0, iy, itag, fontsize=6.7, fontweight="semibold", color=icol, ha="left", va="center", zorder=4)
    ax_a.text(
        50.0, 2.9,
        "Exact FDSC (|V| ≤ 24) + bubble safety rank certify phasing; coupled nascent flow deconvolves synthesis & relative half-life",
        fontsize=6.5, color=TEXT_SECONDARY, ha="center", va="bottom", style="italic", zorder=4,
    )

    draw_arrow(ax_a, (50.0, 65.7), (50.0, 63.3), color=COBALT_DARK, lw=1.4, mutation_scale=9.5, zorder=5)
    draw_arrow(ax_a, (50.0, 29.7), (50.0, 27.3), color=COBALT_DARK, lw=1.4, mutation_scale=9.5, zorder=5)

    # ==================================================================
    # Panel b: Multi-Scale Boundary Sharpening & Locus-Level Competition
    # ==================================================================
    ax_b.set_xlim(0.0, 100.0)
    ax_b.set_ylim(0.0, 100.0)
    ax_b.axis("off")

    ax_b.text(-0.02, 1.015, "b", transform=ax_b.transAxes, fontsize=13.0, fontweight="bold", color=TEXT_PRIMARY)
    ax_b.text(
        50.0, 99.0,
        "Sparse BoundaryNet & Unified 48-dim PathScorerNet",
        fontsize=10.2, fontweight="bold", color=TEXT_PRIMARY, ha="center", va="top",
    )

    # ---- Top Card: Coarse-to-Fine Zoom Loupe (BoundaryNet) ----
    draw_card(ax_b, 1.2, 51.2, 97.6, 44.4, facecolor="white", edgecolor=COBALT_BAR_LIGHT, lw=1.1, rounding=1.3, zorder=1)
    ax_b.text(3.6, 93.5, "1. Coarse-to-Fine FiLM Boundary Localization (BoundaryNet)", fontsize=8.2, fontweight="bold", color=COBALT_DARK, ha="left", va="top", zorder=4)

    draw_card(ax_b, 3.6, 58.2, 40.8, 31.2, facecolor=CARD_BG, edgecolor=CARD_BORDER, lw=0.85, rounding=0.9, zorder=2)
    ax_b.text(24.0, 88.2, "Coarse 10-bp Scan (24-ch LN, 10.3 kb RF)", fontsize=7.1, fontweight="bold", color=COBALT_DARK, ha="center", va="top", zorder=4)

    cx = np.linspace(5.6, 42.4, 150)
    cy_sig = 71.0
    cy_prb = 60.4
    c_rna = np.where((cx >= 10.5) & (cx <= 31.0), 8.2, 0.0) + np.where(cx > 31.0, 2.0 * np.exp(-(cx - 31.0) / 3.5), 0.0)
    c_nasc = 7.6 * np.exp(-0.5 * ((cx - 10.5) / 0.8) ** 2) + np.where(cx >= 10.5, 2.2 * np.exp(-np.maximum(0, cx - 31.0) / 5.5), 0.0)
    ax_b.plot([5.6, 42.4], [cy_sig, cy_sig], color=SPINE_COLOR, lw=0.75, zorder=3)
    ax_b.fill_between(cx, cy_sig, cy_sig + c_rna, color=COBALT_MID, alpha=0.22, edgecolor="none", zorder=3)
    ax_b.plot(cx, cy_sig + c_rna, color=COBALT_MID, lw=1.25, alpha=0.85, zorder=4)
    ax_b.plot(cx, cy_sig + c_nasc, color=COBALT_DARKEST, lw=1.15, alpha=0.85, zorder=4)
    ax_b.text(10.5, cy_sig + 10.4, "TSS", fontsize=6.6, fontweight="bold", color=COBALT_DARKEST, ha="center", va="bottom", zorder=5)
    ax_b.text(31.4, 83.4, "TES candidate", fontsize=6.6, fontweight="bold", color=COBALT_MID, ha="center", va="bottom", zorder=6)

    c_prob = 5.5 * np.exp(-0.5 * ((cx - 10.5) / 1.5) ** 2) + 5.8 * np.exp(-0.5 * ((cx - 31.4) / 2.2) ** 2)
    ax_b.plot([5.6, 42.4], [cy_prb, cy_prb], color=SPINE_COLOR, lw=0.75, zorder=3)
    ax_b.fill_between(cx, cy_prb, cy_prb + c_prob, color=COBALT_LIGHT, alpha=0.45, edgecolor="none", zorder=3)
    ax_b.plot(cx, cy_prb + c_prob, color=COBALT_MID_DARK, lw=1.2, ls="-", zorder=4)
    ax_b.text(20.6, cy_prb + 6.4, "Broad coarse peaks", fontsize=6.3, color=TEXT_MUTED, ha="center", va="bottom", zorder=4)

    ax_b.add_patch(mpatches.Rectangle((27.8, 59.8), 7.2, 22.8, facecolor=COBALT_SOFT_BG, alpha=0.42, edgecolor=COBALT_DARK, lw=1.0, ls="--", zorder=5))

    zoom_poly = mpatches.Polygon([(35.0, 82.6), (52.4, 89.4), (52.4, 58.2), (35.0, 59.8)], facecolor=COBALT_SOFT_BG, alpha=0.45, edgecolor="none", zorder=2)
    ax_b.add_patch(zoom_poly)
    ax_b.plot([35.0, 52.4], [82.6, 89.4], color=COBALT_BAR_LIGHT, lw=0.95, ls="--", zorder=3)
    ax_b.plot([35.0, 52.4], [59.8, 58.2], color=COBALT_BAR_LIGHT, lw=0.95, ls="--", zorder=3)
    ax_b.text(48.2, 74.0, "FiLM ctx\n±256 bp", fontsize=6.4, fontweight="bold", color=COBALT_DARK, ha="center", va="center", zorder=5)

    draw_card(ax_b, 52.4, 58.2, 43.8, 31.2, facecolor=COBALT_SOFT_BG, edgecolor=COBALT_MID, lw=1.0, rounding=0.9, alpha=0.72, zorder=3)
    ax_b.text(74.3, 88.2, "Fine 1-bp FiLM Refiner (257 bp RF) + Priors", fontsize=7.0, fontweight="bold", color=COBALT_DARKEST, ha="center", va="top", zorder=5)

    fx = np.linspace(55.0, 93.6, 180)
    fy0 = 65.2
    f_coarse = 8.0 * np.exp(-0.5 * ((fx - 71.0) / 5.2) ** 2)
    f_fine = 15.2 * np.exp(-0.5 * ((fx - 68.5) / 0.85) ** 2)
    f_false = 5.8 * np.exp(-0.5 * ((fx - 83.8) / 1.1) ** 2)
    ax_b.plot([55.0, 93.6], [fy0, fy0], color=SPINE_COLOR, lw=0.8, zorder=4)
    ax_b.fill_between(fx, fy0, fy0 + f_coarse, color=SLATE_LIGHT, alpha=0.35, edgecolor="none", zorder=4)
    ax_b.plot(fx, fy0 + f_coarse, color=SLATE_DARK, lw=1.0, ls="--", alpha=0.8, zorder=5)
    ax_b.text(60.2, fy0 + 4.3, "Coarse\n10-bp", fontsize=6.1, color=SLATE_DARK, ha="center", va="bottom", linespacing=1.1, zorder=6)
    ax_b.fill_between(fx, fy0, fy0 + f_fine, color=COBALT_MID, alpha=0.30, edgecolor="none", zorder=5)
    ax_b.plot(fx, fy0 + f_fine, color=COBALT_DARK, lw=1.6, zorder=6)
    ax_b.scatter([68.5], [fy0 + 15.2], s=38, marker="o", color=COBALT_DARKEST, edgecolors="none", alpha=0.9, zorder=7)
    ax_b.text(68.5, fy0 + 16.5, "Exact 1-bp TES", fontsize=7.0, fontweight="bold", color=COBALT_DARKEST, ha="center", va="bottom", zorder=7)

    draw_card(ax_b, 54.0, 59.2, 14.0, 3.3, facecolor="white", edgecolor=COBALT_MID, lw=0.85, rounding=0.45, zorder=6)
    ax_b.text(61.0, 60.85, "AATAAA (+prior)", fontsize=6.1, fontweight="bold", color=COBALT_DARK, ha="center", va="center", zorder=7)
    draw_arrow(ax_b, (65.4, 62.6), (68.3, 65.0), color=COBALT_MID, lw=0.95, mutation_scale=6.5, zorder=7)

    ax_b.fill_between(fx, fy0, fy0 + f_false, color=BASELINE_ALETSCH, alpha=0.18, edgecolor="none", zorder=4)
    ax_b.plot(fx, fy0 + f_false, color=BASELINE_ALETSCH, lw=1.0, ls=":", alpha=0.85, zorder=5)
    ax_b.text(83.8, fy0 + 6.7, "× Internal priming\nsuppressed", fontsize=6.4, fontweight="semibold", color=BASELINE_ALETSCH, ha="center", va="bottom", linespacing=1.12, zorder=6)
    draw_card(ax_b, 75.8, 59.2, 16.6, 3.3, facecolor="white", edgecolor=BASELINE_ALETSCH, lw=0.85, rounding=0.45, zorder=6)
    ax_b.text(84.1, 60.85, "AAAAAA (−penalty)", fontsize=6.1, fontweight="bold", color=BASELINE_ALETSCH, ha="center", va="center", zorder=7)
    draw_arrow(ax_b, (83.8, 62.6), (83.8, 65.0), color=BASELINE_ALETSCH, lw=0.95, mutation_scale=6.5, zorder=7)

    ax_b.text(
        50.0, 52.8,
        "24-ch sparse light-cone FiLM + AVX-512 (zero raw DNA in weights) sharpens TSS, TES & split peaks to 1 bp",
        fontsize=6.7, color=TEXT_SECONDARY, ha="center", va="bottom", style="italic", zorder=4,
    )

    # ---- Bottom Card: Sibling Competition Inside Each Locus (PathScorerNet) ----
    draw_card(ax_b, 1.2, 1.8, 97.6, 46.6, facecolor=COBALT_SOFT_BG, edgecolor=COBALT_MID, lw=1.1, rounding=1.3, alpha=0.72, zorder=1)
    ax_b.text(3.6, 46.4, "2. MultiViewPool + 2-Layer Locus Competition (Unified PathScorerNet)", fontsize=8.0, fontweight="bold", color=COBALT_DARKEST, ha="left", va="top", zorder=4)

    draw_card(ax_b, 3.6, 9.2, 50.6, 33.4, facecolor="white", edgecolor=CARD_BORDER, lw=0.9, rounding=0.9, zorder=2)
    ax_b.text(28.9, 41.3, "Competing Candidate Transcripts in One Locus", fontsize=7.4, fontweight="bold", color=COBALT_DARK, ha="center", va="top", zorder=4)

    cands = [
        (34.6, "Isoform 1 (major, 5/5)", COBALT_DARK, [(5.6, 5.0), (15.0, 5.8), (25.6, 6.0), (37.4, 6.2)], 0.95, True),
        (26.8, "Isoform 2 (alt exon, 3/5)", COBALT_MID, [(5.6, 5.0), (17.0, 5.4), (25.6, 6.0), (37.4, 6.2)], 0.84, True),
        (19.0, "Isoform 3 (1-of-N, 1/5)", COBALT_MID_DARK, [(5.6, 5.0), (15.0, 5.8), (37.4, 6.2)], 0.71, True),
        (11.6, "Noisy / pre-mRNA fragment", SLATE_MID, [(11.4, 12.2), (29.2, 8.8)], 0.09, False),
    ]
    for cy_c, clbl, ccol, cexs, _prob, is_kept in cands:
        x_start = cexs[0][0]
        x_end = cexs[-1][0] + cexs[-1][1]
        ax_b.plot([x_start, x_end], [cy_c, cy_c], color=ccol, lw=1.2, alpha=0.85, zorder=3)
        for es, ew in cexs:
            ax_b.add_patch(mpatches.Rectangle((es, cy_c - 1.1), ew, 2.2, facecolor=ccol, alpha=0.88 if is_kept else 0.55, edgecolor="none", zorder=4))
        ax_b.text(5.6, cy_c + 1.85, clbl, fontsize=6.6, fontweight="bold" if is_kept else "normal", color=ccol if is_kept else TEXT_MUTED, ha="left", va="bottom", zorder=5)

    for i in range(4):
        for j in range(i + 1, 4):
            span = j - i
            x_arc = 45.2 + 0.7 * (span - 1)
            rad = -(0.38 if span == 1 else (0.31 if span == 2 else 0.27))
            draw_arrow(
                ax_b, (x_arc, cands[i][0]), (x_arc, cands[j][0]),
                color=COBALT_MID, lw=0.85, rad=rad, mutation_scale=5.6, arrowstyle="<->", zorder=5,
            )
    ax_b.text(59.4, 28.8, "2-layer\npair-bias", fontsize=6.5, fontweight="bold", color=COBALT_DARK, ha="center", va="center", linespacing=1.14, zorder=5)
    draw_arrow(ax_b, (54.4, 23.0), (64.4, 23.0), color=COBALT_DARKEST, lw=1.4, mutation_scale=9.5, zorder=5)

    draw_card(ax_b, 64.6, 9.2, 31.6, 33.4, facecolor="white", edgecolor=COBALT_DARKEST, lw=0.95, rounding=0.9, zorder=2)
    ax_b.text(80.4, 41.5, "LocusCompHead & EF1", fontsize=6.8, fontweight="bold", color=COBALT_DARKEST, ha="center", va="top", zorder=4)

    px0 = 66.0
    pmax = 19.6
    tau_x = px0 + 0.45 * pmax
    ax_b.plot([px0, px0], [10.4, 37.0], color=SPINE_COLOR, lw=0.8, zorder=4)
    ax_b.plot([tau_x, tau_x], [10.4, 37.0], color=BASELINE_ALETSCH, lw=1.2, ls="--", zorder=6)
    ax_b.text(tau_x, 37.4, "Gate τ*", fontsize=6.4, fontweight="bold", color=BASELINE_ALETSCH, ha="center", va="bottom", zorder=6)

    for cy_c, _clbl, ccol, _cexs, prob, is_kept in cands:
        ax_b.add_patch(mpatches.Rectangle((px0, cy_c - 1.3), prob * pmax, 2.6, facecolor=ccol if is_kept else SLATE_LIGHT, alpha=0.86, edgecolor="none", zorder=4))
        if is_kept:
            ax_b.text(
                px0 + prob * pmax + 0.55, cy_c, f"{prob:.2f} (kept)",
                fontsize=6.25, fontweight="bold",
                color=ccol, ha="left", va="center", zorder=7,
            )
        else:
            ax_b.text(
                px0 + prob * pmax + 0.45, cy_c, f"{prob:.2f}\n(filtered)",
                fontsize=5.85, fontweight="semibold", linespacing=1.08,
                color=BASELINE_ALETSCH, ha="left", va="center", zorder=7,
            )

    ax_b.text(
        50.0, 3.6,
        "48-dim features + min-junction MultiViewPool + 2-layer Set-Transformer & end-to-end LocusCompHead (zero post-hoc MLPs)",
        fontsize=6.5, color=TEXT_SECONDARY, ha="center", va="bottom", style="italic", zorder=4,
    )

    fig.suptitle(
        "Core Algorithmic Innovations in Confluence v2.0: SNV-Phased Safe-NMF-Flow, BoundaryNet & Unified PathScorerNet",
        fontsize=11.6,
        fontweight="bold",
        y=1.01,
    )
    return save_figure(fig, out_dir, "fig_illus3_algorithmic_innovations")


def main() -> int:
    apply_pub_rcparams()
    out_dir = Path(__file__).resolve().parent / "figures"
    written: list[Path] = []
    written.extend(build_illus1_nascent_biology(out_dir))
    written.extend(build_illus2_confluence_architecture(out_dir))
    written.extend(build_illus3_algorithmic_innovations(out_dir))
    for p in written:
        print(f"[generate_illustrations] Wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
