#!/usr/bin/env python3
"""
bench/plot_trimodal_benchmark.py — Generate publication-grade 4-panel Tri-Modal / Hybrid Long-Read
Benchmark figure (bench/reports/fig_trimodal_benchmark.{png,pdf}) matching bench/plot_cross_cohort.py styling.

Panels:
  a. De novo GENCODE v46 Intron-Chain F1 across all 5 held-out (chr1,chr10,chrX) cohorts
     (Confluence Hybrid/Tri-Modal vs Confluence Short vs StringTie3 --mix vs StringTie3 -L)
  b. Non-circular cross-replicate PacBio Iso-Seq Intron-Chain F1 on 3 cohorts with independent held-out replicates
     (GM12878 Rep 2->Reps 1+3, K562 Rep 1->Rep 2, HepG2 Rep 2->Rep 1)
  c. Full-recall AUC-PR across all 5 cohorts (Confluence Hybrid/Tri-Modal vs Short vs StringTie3 --mix vs -L)
  d. False chimeric gene-fusion rate (%) across all 5 cohorts (lower is better)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from bench.plot_cross_cohort import (
        _apply_pub_rcparams,
        _fmt_hu,
        _panel_tag,
    )
except ImportError:
    from plot_cross_cohort import (
        _apply_pub_rcparams,
        _fmt_hu,
        _panel_tag,
    )


COHORT_ORDER: list[tuple[str, str, bool]] = [
    ("gm12878", "GM12878\n(Tri-Modal, PacBio)", True),
    ("hct116", "HCT116\n(Tri-Modal, PacBio)", True),
    ("k562", "K562\n(Bimodal, PacBio)", False),
    ("hepg2", "HepG2\n(Bimodal, PacBio)", False),
    ("brain_cortex", "Brain Cortex\n(Bimodal, ONT)", False),
]

PALETTE: dict[str, str] = {
    "Confluence (Hybrid / Tri-Modal)": "#0D4F8B",
    "Confluence (Short-Read)": "#5CA4E0",
    "StringTie3 (--mix)": "#169873",
    "StringTie3 (-L Long Only)": "#6F52B8",
    "Confluence (--long Only)": "#95CAF5",
}


def _pick_row(sub: pd.DataFrame, method: str) -> pd.Series | None:
    hit = sub[sub["method"] == method]
    if len(hit) == 0:
        return None
    return hit.iloc[0]


def _extract_records(df: pd.DataFrame, col: str, cohorts: list[tuple[str, str, bool]]) -> list[dict[str, Any]]:
    recs: list[dict[str, Any]] = []
    for cid, clabel, is_tri in cohorts:
        sub = df[df["cohort"] == cid]
        if len(sub) == 0:
            continue
        hybrid_key = "confluence_trimodal" if is_tri else "confluence_rna_long"
        short_key = "confluence_joint" if is_tri else "confluence_rna"
        r_hyb = _pick_row(sub, hybrid_key)
        r_sh = _pick_row(sub, short_key)
        r_mix = _pick_row(sub, "stringtie_mix")
        r_stl = _pick_row(sub, "stringtie_long")
        r_cfl = _pick_row(sub, "confluence_long_only")
        if r_hyb is None or pd.isna(r_hyb.get(col)):
            continue
        recs.append({
            "cid": cid,
            "label": clabel,
            "is_tri": is_tri,
            "Confluence (Hybrid / Tri-Modal)": float(r_hyb[col]),
            "Confluence (Short-Read)": float(r_sh[col]) if (r_sh is not None and pd.notna(r_sh.get(col))) else None,
            "StringTie3 (--mix)": float(r_mix[col]) if (r_mix is not None and pd.notna(r_mix.get(col))) else None,
            "StringTie3 (-L Long Only)": float(r_stl[col]) if (r_stl is not None and pd.notna(r_stl.get(col))) else None,
            "Confluence (--long Only)": float(r_cfl[col]) if (r_cfl is not None and pd.notna(r_cfl.get(col))) else None,
        })
    return recs


def _plot_grouped_hbar(
    ax: matplotlib.axes.Axes,
    records: list[dict[str, Any]],
    methods: list[str],
    xlabel: str,
    title: str,
    decimals: int = 1,
    suffix: str = "%",
    lower_is_better: bool = False,
    show_delta_vs_mix: bool = True,
) -> None:
    recs = list(reversed(records))
    n = len(recs)
    y = np.arange(n, dtype=float)
    k = len(methods)
    bar_h = 0.78 / k
    offsets = np.linspace((k - 1) * bar_h / 2.0, -(k - 1) * bar_h / 2.0, k)

    all_v = [r[m] for r in recs for m in methods if r.get(m) is not None]
    max_v = max(all_v) if all_v else 1.0
    pad_txt = max_v * 0.018

    for yi in y:
        ax.axhspan(yi - 0.43, yi + 0.43, color="#F7FAFC", alpha=0.85, zorder=0, lw=0)

    for m, off in zip(methods, offsets):
        vals = np.array([r[m] if r.get(m) is not None else np.nan for r in recs], dtype=float)
        bars = ax.barh(
            y + off,
            np.nan_to_num(vals, nan=0.0),
            height=bar_h * 0.86,
            color=PALETTE[m],
            edgecolor="none",
            linewidth=0,
            label=m,
            zorder=3,
        )
        is_main = m == "Confluence (Hybrid / Tri-Modal)"
        for bar, v, r in zip(bars, vals, recs):
            if not np.isfinite(v):
                continue
            txt = f"{_fmt_hu(float(v), decimals)}{suffix}"
            if is_main and show_delta_vs_mix and r.get("StringTie3 (--mix)") is not None:
                diff = float(v) - float(r["StringTie3 (--mix)"])
                txt = f"{txt} ({_fmt_hu(diff, decimals, signed=True)})"
            ax.text(
                v + pad_txt,
                bar.get_y() + bar.get_height() / 2.0,
                txt,
                va="center",
                ha="left",
                fontsize=7.3 if is_main else 7.0,
                fontweight="bold" if is_main else "normal",
                color="#0D4F8B" if is_main else "#4A5568",
            )

    ax.set_yticks(y)
    ax.set_yticklabels([r["label"] for r in recs], fontsize=8.5)
    ax.set_ylim(-0.60, n - 0.40)
    x_mult = 1.44 if show_delta_vs_mix else 1.24
    ax.set_xlim(0.0, max_v * x_mult)
    ax.set_xlabel(xlabel)
    ax.set_title(title, pad=14)
    ax.grid(axis="x", linestyle="--", color="#CBD5E0", linewidth=0.6, alpha=0.75)
    ax.set_axisbelow(True)


def build_trimodal_figure(csv_path: Path, out_stem: Path) -> list[Path]:
    _apply_pub_rcparams()
    df = pd.read_csv(csv_path)

    methods_4 = [
        "Confluence (Hybrid / Tri-Modal)",
        "Confluence (Short-Read)",
        "StringTie3 (--mix)",
        "StringTie3 (-L Long Only)",
    ]
    methods_pb = [
        "Confluence (Hybrid / Tri-Modal)",
        "Confluence (Short-Read)",
        "Confluence (--long Only)",
        "StringTie3 (--mix)",
        "StringTie3 (-L Long Only)",
    ]

    pb_cohorts = [
        ("gm12878", "GM12878\n(Rep 2 → Reps 1+3)", True),
        ("k562", "K562\n(Rep 1 → Rep 2)", False),
        ("hepg2", "HepG2\n(Rep 2 → Rep 1)", False),
    ]

    ic_recs = _extract_records(df, "intron_chain_f1", COHORT_ORDER)
    pb_recs = _extract_records(df, "heldout_pb_intron_chain_f1", pb_cohorts)
    auc_recs = _extract_records(df, "auc_pr", COHORT_ORDER)
    fus_recs = _extract_records(df, "chimeric_fusion_rate_pct", COHORT_ORDER)

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 10.6), gridspec_kw={"height_ratios": [1.05, 1.0]})
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    # Panel a: GENCODE v46 Intron-Chain F1 (all 5 cohorts)
    _plot_grouped_hbar(
        ax_a,
        ic_recs,
        methods=methods_4,
        xlabel="De Novo Intron-Chain F1 (%) — GENCODE v46",
        title="Hybrid & Tri-Modal Isoform Accuracy (5 Held-Out Cohorts)",
        decimals=1,
        suffix="%",
        lower_is_better=False,
        show_delta_vs_mix=True,
    )
    _panel_tag(ax_a, "a", x=-0.24, y=1.05)

    # Panel b: Non-circular independent Bio-Rep PacBio Intron-Chain F1 (3 cohorts)
    _plot_grouped_hbar(
        ax_b,
        pb_recs,
        methods=methods_pb,
        xlabel="Intron-Chain F1 (%) — Held-Out PacBio Bio-Replicate",
        title="Zero-Circularity Cross-Replicate PacBio Validation (3 Cohorts)",
        decimals=1,
        suffix="%",
        lower_is_better=False,
        show_delta_vs_mix=True,
    )
    _panel_tag(ax_b, "b", x=-0.28, y=1.05)

    # Panel c: Full-Recall AUC-PR (all 5 cohorts)
    _plot_grouped_hbar(
        ax_c,
        auc_recs,
        methods=methods_4,
        xlabel="Full-Recall Precision–Recall AUC (AUC-PR)",
        title="Full-Recall Precision–Recall Ranking (5 Held-Out Cohorts)",
        decimals=4,
        suffix="",
        lower_is_better=False,
        show_delta_vs_mix=True,
    )
    _panel_tag(ax_c, "c", x=-0.24, y=1.05)

    # Panel d: False Chimeric Gene-Fusion Rate (lower is better, all 5 cohorts)
    _plot_grouped_hbar(
        ax_d,
        fus_recs,
        methods=methods_4,
        xlabel="Chimeric Gene-Fusion Rate (%) — Lower is Better",
        title="False Chimeric Gene Fusions (5 Held-Out Cohorts)",
        decimals=2,
        suffix="%",
        lower_is_better=True,
        show_delta_vs_mix=True,
    )
    _panel_tag(ax_d, "d", x=-0.24, y=1.05)

    fig.suptitle(
        "Confluence Tri-Modal & Hybrid Long-Read Assembly (--long) vs. StringTie 3.0.3 (--mix / -L)",
        fontsize=12.8,
        fontweight="bold",
        y=0.992,
    )

    legend_handles = [
        mpatches.Patch(facecolor=PALETTE["Confluence (Hybrid / Tri-Modal)"], label="Confluence (Tri-Modal / RNA+--long)"),
        mpatches.Patch(facecolor=PALETTE["Confluence (Short-Read)"], label="Confluence (Short-Read)"),
        mpatches.Patch(facecolor=PALETTE["Confluence (--long Only)"], label="Confluence (--long Only, Panel b)"),
        mpatches.Patch(facecolor=PALETTE["StringTie3 (--mix)"], label="StringTie3 (--mix)"),
        mpatches.Patch(facecolor=PALETTE["StringTie3 (-L Long Only)"], label="StringTie3 (-L Long Only)"),
    ]
    fig.legend(
        handles=legend_handles,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.51, 0.960),
        ncol=5,
        fontsize=8.2,
        columnspacing=1.2,
        handlelength=1.25,
    )
    fig.text(
        0.51,
        -0.012,
        "All 5 cohorts evaluated on held-out chromosomes (chr1, chr10, chrX): 4 PacBio Iso-Seq cohorts + 1 Oxford Nanopore PromethION primary tissue (Brain Cortex).\n"
        "Bold blue parentheticals show Δ vs. StringTie3 (--mix). Panel b uses independent held-out PacBio biological replicates (zero circularity); HCT116 & Brain Cortex use GENCODE/cap-TSS/PolyASite only.",
        ha="center",
        va="top",
        fontsize=7.6,
        color="#718096",
        style="italic",
    )

    for ax in fig.get_axes():
        for sp in ax.spines.values():
            sp.set_zorder(10)

    fig.tight_layout(rect=[0.0, 0.014, 1.0, 0.930], h_pad=2.6, w_pad=3.2)

    written: list[Path] = []
    for ext in ("png", "pdf"):
        out_p = out_stem.with_suffix(f".{ext}")
        fig.savefig(out_p, dpi=300, bbox_inches="tight", pad_inches=0.14)
        written.append(out_p)
    plt.close(fig)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Tri-Modal / Hybrid Long-Read Benchmark figure.")
    parser.add_argument("--csv", type=Path, default=Path("bench/reports/trimodal_hybrid/trimodal_summary.csv"))
    parser.add_argument("--out-stem", type=Path, default=Path("bench/reports/fig_trimodal_benchmark"))
    args = parser.parse_args()
    written = build_trimodal_figure(args.csv, args.out_stem)
    for p in written:
        print(f"[plot_trimodal_benchmark] Wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
