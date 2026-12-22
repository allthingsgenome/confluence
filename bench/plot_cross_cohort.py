#!/usr/bin/env python3
"""
bench/plot_cross_cohort.py — Generate manuscript-grade 6-panel cross-cohort summary figure
and consolidated metrics CSV from bench/reports/*/summary_metrics.json.
"""

from __future__ import annotations

import argparse
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


COHORT_ORDER: list[tuple[str, str, str]] = [
    ("hepg2_full", "HepG2 (Full)", "Human"),
    ("gm12878_test_chrs", "GM12878", "Human"),
    ("hct116_test_chrs", "HCT116", "Human"),
    ("hct116_val_chr12", "HCT116 Val (chr12)", "Human"),
    ("a549_test_chrs", "A549", "Human"),
    ("k562_test_chrs", "K562", "Human"),
    ("hetero_panel_n12", "Hetero Panel (N=12)", "Human"),
    ("brain_cortex_test_chrs", "Brain Cortex", "Human"),
    ("pure_total_rna_test_chrs", "Pure Total RNA", "Human"),
    ("testis_test_chrs", "Testis", "Human"),
    ("mouse_mesc_full", "Mouse mESC (Full)", "Cross-species"),
    ("drosophila_s2_full", "Drosophila S2 (Full)", "Cross-species"),
]

# Unified cool arctic/oceanic palette matching bench/eval_suite.py
PALETTE: dict[str, str] = {
    "Confluence": "#0D4F8B",
    "Confluence (Nascent)": "#0D4F8B",
    "StringTie3 (Best)": "#169873",
    "Scallop2": "#6F52B8",
    "PsiCLASS": "#6E7F91",
    "Aletsch": "#A63A79",
    "HOMER": "#7D8FA3",
    "groHMM": "#B8C6D6",
}


def _apply_pub_rcparams() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Helvetica Neue", "Nimbus Sans", "Arial", "Liberation Sans", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "semibold",
        "axes.labelsize": 9.3,
        "axes.edgecolor": "#2D3748",
        "axes.linewidth": 0.85,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.7,
        "xtick.color": "#2D3748",
        "ytick.color": "#2D3748",
        "text.color": "#1A202C",
        "legend.fontsize": 8.4,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.14,
        "figure.dpi": 150,
    })


def _fmt_hu(v: float, decimals: int = 1, signed: bool = False) -> str:
    """Format float using standard ROUND_HALF_UP so figures match manuscript tables."""
    q = Decimal("1") if decimals <= 0 else Decimal(f"1e-{decimals}")
    d = Decimal(str(float(v))).quantize(q, rounding=ROUND_HALF_UP)
    if d == 0:
        d = Decimal("0").quantize(q)
    s = f"{d:.{decimals}f}"
    if signed and not s.startswith("-"):
        return f"+{s}"
    return s


def _panel_tag(ax: matplotlib.axes.Axes, tag: str, x: float = -0.26, y: float = 1.06) -> None:
    ax.text(
        x, y, tag,
        transform=ax.transAxes,
        fontsize=13.0,
        fontweight="bold",
        color="#1A202C",
        va="bottom",
        ha="left",
    )


def _load_all_reports(reports_root: Path) -> tuple[dict[str, dict[str, dict[str, Any]]], pd.DataFrame]:
    by_cohort: dict[str, dict[str, dict[str, Any]]] = {}
    all_rows: list[dict[str, Any]] = []
    for cid, clabel, group in COHORT_ORDER:
        jp = reports_root / cid / "summary_metrics.json"
        if not jp.exists():
            continue
        rows = json.loads(jp.read_text())
        by_cohort[cid] = {r["method"]: r for r in rows}
        for r in rows:
            rec = {"cohort": cid, "cohort_label": clabel, "cohort_group": group}
            rec.update(r)
            all_rows.append(rec)
    return by_cohort, pd.DataFrame(all_rows)


def _best_metric(
    cohort_rows: dict[str, dict[str, Any]],
    methods: list[str],
    col: str,
    lower_is_better: bool = False,
    require_multi_exon: bool = False,
) -> float | None:
    vals: list[float] = []
    for m in methods:
        r = cohort_rows.get(m)
        if r is None or r.get(col) is None or pd.isna(r[col]):
            continue
        if require_multi_exon and (r.get("multi_exon_total") or 0) <= 0:
            continue
        vals.append(float(r[col]))
    if not vals:
        return None
    return min(vals) if lower_is_better else max(vals)


def _extract_5method_table(
    by_cohort: dict[str, dict[str, dict[str, Any]]],
    col: str,
    lower_is_better: bool = False,
    require_multi_exon: bool = False,
    groups_allowed: set[str] | None = None,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for cid, clabel, group in COHORT_ORDER:
        if groups_allowed is not None and group not in groups_allowed:
            continue
        crows = by_cohort.get(cid)
        if not crows:
            continue
        # Single consistent primary de novo Confluence run per cohort:
        # confluence_joint whenever nascent tracks are provided, else confluence_rna
        pf_primary = ["confluence_joint"] if "confluence_joint" in crows else ["confluence_rna"]
        pf_val = _best_metric(crows, pf_primary, col, lower_is_better=lower_is_better, require_multi_exon=require_multi_exon)
        st_val = _best_metric(crows, ["stringtie_default", "stringtie_total"], col, lower_is_better=lower_is_better, require_multi_exon=require_multi_exon)
        sc_val = _best_metric(crows, ["scallop2"], col, lower_is_better=lower_is_better, require_multi_exon=require_multi_exon)
        ps_val = _best_metric(crows, ["psiclass"], col, lower_is_better=lower_is_better, require_multi_exon=require_multi_exon)
        al_val = _best_metric(crows, ["aletsch"], col, lower_is_better=lower_is_better, require_multi_exon=require_multi_exon)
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


def _plot_dumbbell_panel(
    ax: matplotlib.axes.Axes,
    records: list[dict[str, Any]],
    xlabel: str,
    title: str,
    lower_is_better: bool = False,
    fmt: str = "{:.1f}",
    delta_fmt: str = "{:+.1f}",
    show_species_divider: bool = True,
) -> None:
    """Horizontal 5-method Cleveland dot/dumbbell strip with right-hand Confluence & Δ vs best baseline."""
    # Reverse so first cohort appears at top of y-axis
    recs = list(reversed(records))
    n = len(recs)
    y = np.arange(n, dtype=float)

    # Optional visual gap between Human and Cross-Species cohorts
    split_idx: int | None = None
    if show_species_divider:
        groups = [r["group"] for r in recs]
        for idx in range(1, n):
            if groups[idx] != groups[idx - 1]:
                split_idx = idx
                break
        if split_idx is not None:
            y = np.where(np.arange(n) >= split_idx, y + 0.55, y)

    method_keys = ["StringTie3 (Best)", "Scallop2", "PsiCLASS", "Aletsch", "Confluence"]
    all_vals = [
        r[m] for r in recs for m in method_keys if r.get(m) is not None
    ]
    max_v = max(all_vals) if all_vals else 10.0

    # Subtle alternating row shading
    for yi in y:
        ax.axhspan(yi - 0.38, yi + 0.38, color="#F7FAFC", alpha=0.85, zorder=0, lw=0)

    for yi, r in zip(y, recs):
        bvals = [r[m] for m in method_keys[:-1] if r.get(m) is not None]
        pf = r["Confluence"]
        if bvals:
            lo = min(min(bvals), pf)
            hi = max(max(bvals), pf)
            ax.plot([lo, hi], [yi, yi], color="#CBD5E0", lw=1.8, alpha=0.8, zorder=2, solid_capstyle="round")
            best_b = min(bvals) if lower_is_better else max(bvals)
            # Highlight the Confluence-vs-best-baseline margin span in cool blue vs cool plum
            win = (pf <= best_b) if lower_is_better else (pf >= best_b)
            span_col = "#328BD4" if win else "#A63A79"
            ax.plot([best_b, pf], [yi, yi], color=span_col, lw=2.8, alpha=0.8, zorder=3, solid_capstyle="round")

        for m in method_keys[:-1]:
            v = r.get(m)
            if v is None:
                continue
            ax.scatter(
                [v], [yi],
                s=52,
                marker="o",
                color=PALETTE[m],
                alpha=0.8,
                edgecolors="none",
                linewidths=0,
                zorder=4,
            )

        ax.scatter(
            [pf], [yi],
            s=76,
            marker="o",
            color=PALETTE["Confluence"],
            alpha=0.8,
            edgecolors="none",
            linewidths=0,
            zorder=6,
        )

    x_data_hi = max_v * 1.10
    x_hi = max_v * 1.46
    ax.set_xlim(-max_v * 0.032, x_hi)
    ax.set_ylim(-0.65, float(np.max(y)) + 0.65)

    # Subtle column header for the right-hand Confluence (Δ) margin column
    ax.text(
        0.99, 1.008, "Confluence (Δ)",
        transform=ax.transAxes,
        va="bottom", ha="right",
        fontsize=7.5, color="#718096", style="italic",
    )

    # Right-hand callout column: Confluence value and Δ vs best SOTA baseline
    dec = 2 if ".2f" in fmt else 1
    d_dec = 2 if ".2f" in delta_fmt else 1
    for yi, r in zip(y, recs):
        bvals = [r[m] for m in method_keys[:-1] if r.get(m) is not None]
        pf = r["Confluence"]
        if bvals:
            best_b = min(bvals) if lower_is_better else max(bvals)
            diff = pf - best_b
            win = (diff <= 0.0) if lower_is_better else (diff >= 0.0)
            col = "#0D4F8B" if win else "#8C2D67"
            txt = f"{_fmt_hu(pf, dec)}% ({_fmt_hu(diff, d_dec, signed=True)})"
        else:
            col = "#0D4F8B"
            txt = f"{_fmt_hu(pf, dec)}%"
        ax.text(
            x_hi * 0.99, yi, txt,
            va="center", ha="right",
            fontsize=7.6, fontweight="bold", color=col,
            zorder=6,
        )

    if split_idx is not None:
        div_y = split_idx - 0.22
        ax.axhline(div_y, color="#A0AEC0", ls=":", lw=1.0, zorder=2)
        ax.text(
            0.015, div_y, "Cross-species (zero-shot)",
            transform=ax.get_yaxis_transform(),
            fontsize=7.2, color="#4A5568", style="italic",
            va="center", ha="left",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#E2E8F0", lw=0.5),
            zorder=5,
        )

    # Clean x-ticks strictly inside data region so callout column stays uncluttered
    ax.set_yticks(y)
    ax.set_yticklabels([r["label"] for r in recs])
    ax.set_xlabel(xlabel)
    ax.set_title(title, pad=16)
    ax.grid(axis="x", linestyle="--", color="#CBD5E0", linewidth=0.6, alpha=0.75)
    ax.set_axisbelow(True)
    ticks = [t for t in ax.get_xticks() if 0.0 <= t <= x_data_hi * 1.02]
    ax.set_xticks(ticks)


def _plot_grouped_bars_panel(
    ax: matplotlib.axes.Axes,
    records: list[dict[str, Any]],
    methods: list[str],
    xlabel: str,
    title: str,
    show_legend: bool = True,
    val_fmt: str = "{:.1f}",
    show_species_divider: bool = False,
) -> None:
    recs = list(reversed(records))
    n = len(recs)
    y = np.arange(n, dtype=float)

    split_idx: int | None = None
    if show_species_divider:
        groups = [r["group"] for r in recs]
        for idx in range(1, n):
            if groups[idx] != groups[idx - 1]:
                split_idx = idx
                break
        if split_idx is not None:
            y = np.where(np.arange(n) >= split_idx, y + 0.55, y)

    k = len(methods)
    bar_h = 0.74 / k
    offsets = np.linspace((k - 1) * bar_h / 2.0, -(k - 1) * bar_h / 2.0, k)
    all_v = [r[m] for r in recs for m in methods if r.get(m) is not None]
    max_v = max(all_v) if all_v else 10.0
    pad_txt = max(0.5, max_v * 0.016)

    for yi in y:
        ax.axhspan(yi - 0.42, yi + 0.42, color="#F7FAFC", alpha=0.85, zorder=0, lw=0)

    for m, off in zip(methods, offsets):
        vals = np.array([r[m] if r.get(m) is not None else np.nan for r in recs], dtype=float)
        bars = ax.barh(
            y + off,
            np.nan_to_num(vals, nan=0.0),
            height=bar_h * 0.88,
            color=PALETTE[m],
            label=m,
            zorder=3,
            edgecolor="none",
            linewidth=0,
        )
        is_pf = m.startswith("Confluence")
        vdec = 2 if ".2f" in val_fmt else 1
        for bar, v in zip(bars, vals):
            if np.isfinite(v) and v > 0.0:
                ax.text(
                    v + pad_txt,
                    bar.get_y() + bar.get_height() / 2.0,
                    _fmt_hu(float(v), vdec),
                    va="center",
                    ha="left",
                    fontsize=7.3,
                    fontweight="bold" if is_pf else "normal",
                    color="#0D4F8B" if is_pf else "#4A5568",
                )

    if split_idx is not None:
        div_y = split_idx - 0.22
        ax.axhline(div_y, color="#A0AEC0", ls=":", lw=1.0, zorder=2)

    ax.set_yticks(y)
    ax.set_yticklabels([r["label"] for r in recs])
    ax.set_ylim(-0.65, float(np.max(y)) + 0.65)
    ax.set_xlim(0.0, max_v * 1.18)
    ax.set_xlabel(xlabel)
    if show_legend:
        ax.set_title(title, pad=24)
        ax.legend(
            frameon=False,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.005),
            ncol=len(methods),
            fontsize=8.0,
            handlelength=1.25,
            columnspacing=1.2,
        )
    else:
        ax.set_title(title, pad=16)
    ax.grid(axis="x", linestyle="--", color="#CBD5E0", linewidth=0.6, alpha=0.75)
    ax.set_axisbelow(True)


def build_cross_cohort_figure(reports_root: Path, out_stem: Path) -> list[Path]:
    _apply_pub_rcparams()
    by_cohort, all_df = _load_all_reports(reports_root)

    # Save consolidated CSV across all 12 cohorts
    csv_out = reports_root / "summary_all_cohorts.csv"
    all_df.to_csv(csv_out, index=False)

    # Extract panel datasets
    ic_recs = _extract_5method_table(by_cohort, "intron_chain_f1", lower_is_better=False)
    pb_recs = _extract_5method_table(by_cohort, "pacbio_intron_chain_f1", lower_is_better=False)
    tss_recs = _extract_5method_table(by_cohort, "tss_pct_within_50bp", lower_is_better=False, groups_allowed={"Human"})
    tes_recs = _extract_5method_table(by_cohort, "tes_pct_within_50bp", lower_is_better=False, groups_allowed={"Human"})
    fus_recs = _extract_5method_table(by_cohort, "chimeric_fusion_rate_pct", lower_is_better=True, require_multi_exon=True)

    # Nascent TU calling across cohorts with PRO-cap/CAGE truth
    nasc_recs: list[dict[str, Any]] = []
    for cid, clabel, group in COHORT_ORDER:
        crows = by_cohort.get(cid)
        if not crows:
            continue
        pf = _best_metric(crows, ["confluence_nascent"], "nascent_f1")
        ho = _best_metric(crows, ["homer"], "nascent_f1")
        gr = _best_metric(crows, ["grohmm"], "nascent_f1")
        if pf is None and ho is None and gr is None:
            continue
        nasc_recs.append({
            "cid": cid,
            "label": clabel,
            "group": group,
            "Confluence (Nascent)": pf,
            "HOMER": ho,
            "groHMM": gr,
        })

    fig, axes = plt.subplots(3, 2, figsize=(14.0, 14.2), gridspec_kw={"height_ratios": [1.22, 1.08, 1.18]})
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]
    ax_e, ax_f = axes[2]

    # Panel a: De Novo Intron-Chain F1 (all 12 cohorts)
    _plot_dumbbell_panel(
        ax_a, ic_recs,
        xlabel="De Novo Intron-Chain F1 (%) — GENCODE / Ensembl",
        title=f"De Novo Isoform Assembly Accuracy (All {len(ic_recs)} Cohorts)",
        lower_is_better=False,
        fmt="{:.1f}",
        delta_fmt="{:+.1f}",
        show_species_divider=True,
    )
    _panel_tag(ax_a, "a", x=-0.30, y=1.06)

    # Panel b: PacBio Long-Read Intron-Chain F1 (6 matched cohorts)
    _plot_dumbbell_panel(
        ax_b, pb_recs,
        xlabel="De Novo Intron-Chain F1 (%) — Matched PacBio Iso-Seq",
        title=f"Long-Read Validation Accuracy ({len(pb_recs)} PacBio Cohorts)",
        lower_is_better=False,
        fmt="{:.1f}",
        delta_fmt="{:+.1f}",
        show_species_divider=False,
    )
    _panel_tag(ax_b, "b", x=-0.26, y=1.06)

    # Panel c: 5' TSS ±50 bp Precision (8 human CAGE/PRO-cap cohorts)
    _plot_dumbbell_panel(
        ax_c, tss_recs,
        xlabel="Transcripts with TSS within ±50 bp (%)",
        title=f"5′ TSS Precision ({len(tss_recs)} CAGE / PRO-cap Cohorts)",
        lower_is_better=False,
        fmt="{:.1f}",
        delta_fmt="{:+.1f}",
        show_species_divider=False,
    )
    _panel_tag(ax_c, "c", x=-0.30, y=1.06)

    # Panel d: 3' Cleavage TES ±50 bp Precision (10 coordinate-matched GRCh38 human cohorts)
    _plot_dumbbell_panel(
        ax_d, tes_recs,
        xlabel="Transcripts with Cleavage TES within ±50 bp (%)",
        title=f"3′ Cleavage TES Precision ({len(tes_recs)} PolyASite 2.0 Cohorts)",
        lower_is_better=False,
        fmt="{:.1f}",
        delta_fmt="{:+.1f}",
        show_species_divider=False,
    )
    _panel_tag(ax_d, "d", x=-0.26, y=1.06)

    # Panel e: False Chimeric Gene Fusions (all 12 cohorts, lower is better)
    _plot_dumbbell_panel(
        ax_e, fus_recs,
        xlabel="Chimeric Gene-Fusion Rate (%) — Lower is Better",
        title=f"False Chimeric Gene Fusions (All {len(fus_recs)} Cohorts)",
        lower_is_better=True,
        fmt="{:.2f}",
        delta_fmt="{:+.2f}",
        show_species_divider=True,
    )
    _panel_tag(ax_e, "e", x=-0.30, y=1.06)

    # Panel f: Genome-Wide Nascent TU F1 (4 PRO-cap / CAGE cohorts)
    _plot_grouped_bars_panel(
        ax_f, nasc_recs,
        methods=["Confluence (Nascent)", "HOMER", "groHMM"],
        xlabel="Genome-Wide Nascent TU F1 (%)",
        title=f"Nascent Transcription Unit Calling ({len(nasc_recs)} Nascent Cohorts)",
        show_legend=True,
        show_species_divider=False,
    )
    _panel_tag(ax_f, "f", x=-0.26, y=1.06)

    # Shared figure title and unified 5-method dumbbell legend at top
    fig.suptitle(
        "Confluence Cross-Cohort Benchmark Summary vs. State-of-the-Art Assemblers & Nascent Callers",
        fontsize=12.8,
        fontweight="bold",
        y=0.992,
    )
    legend_handles = [
        mlines.Line2D([], [], color=PALETTE["Confluence"], marker="o", linestyle="None", markersize=7.8, alpha=0.8, markeredgecolor="none", markeredgewidth=0, label="Confluence (De Novo)"),
        mlines.Line2D([], [], color=PALETTE["StringTie3 (Best)"], marker="o", linestyle="None", markersize=6.8, alpha=0.8, markeredgecolor="none", markeredgewidth=0, label="StringTie3 (Best)"),
        mlines.Line2D([], [], color=PALETTE["Scallop2"], marker="o", linestyle="None", markersize=6.8, alpha=0.8, markeredgecolor="none", markeredgewidth=0, label="Scallop2"),
        mlines.Line2D([], [], color=PALETTE["PsiCLASS"], marker="o", linestyle="None", markersize=6.8, alpha=0.8, markeredgecolor="none", markeredgewidth=0, label="PsiCLASS"),
        mlines.Line2D([], [], color=PALETTE["Aletsch"], marker="o", linestyle="None", markersize=6.8, alpha=0.8, markeredgecolor="none", markeredgewidth=0, label="Aletsch"),
    ]
    fig.legend(
        handles=legend_handles,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.964),
        ncol=5,
        fontsize=8.8,
        columnspacing=1.5,
        handletextpad=0.45,
    )
    fig.text(
        0.52, -0.008,
        "Panels a–e plot one consistent Confluence run per cohort (Joint when nascent tracks exist, else RNA-only) with margin (Δ) vs. strongest competing baseline (StringTie3 Best = stronger of default/total-RNA; Panel e excludes 0-multi-exon assemblies).",
        ha="center", va="top", fontsize=7.8, color="#718096", style="italic",
    )

    for ax in fig.get_axes():
        for sp in ax.spines.values():
            sp.set_zorder(10)

    fig.tight_layout(rect=[0.0, 0.005, 1.0, 0.935], h_pad=2.4, w_pad=3.2)

    written: list[Path] = []
    for ext in ("png", "pdf"):
        out_p = out_stem.with_suffix(f".{ext}")
        fig.savefig(out_p, dpi=300, bbox_inches="tight", pad_inches=0.14)
        written.append(out_p)
    plt.close(fig)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate cross-cohort summary figure from bench/reports.")
    parser.add_argument("--reports-dir", type=Path, default=Path("bench/reports"))
    parser.add_argument("--out-stem", type=Path, default=Path("bench/reports/fig_summary_cross_cohort"))
    args = parser.parse_args()
    written = build_cross_cohort_figure(args.reports_dir, args.out_stem)
    for p in written:
        print(f"[plot_cross_cohort] Wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
