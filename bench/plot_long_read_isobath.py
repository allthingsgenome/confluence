#!/usr/bin/env python3
"""
bench/plot_long_read_isobath.py — Generate publication-grade 4-panel bidirectional standalone
long-read benchmark figure (bench/reports/fig_long_read_isobath.{png,pdf}) comparing
Confluence v2.1.0, Confluence v2.0.0, isobath v0.3.0, and StringTie 3.0.3 across both
Confluence's ENCODE suites (42 runs) and isobath's own benchmark suites (66 runs).

Panels:
  a. ENCODE held-out long-read suites (De Novo & Guided -G GENCODE v46 Intron-Chain F1 %)
  b. isobath simulation & SG-NEx spike-in suites (Full-50 F1 %, De Novo & Guided)
  c. Real full-genome human UHRR & SG-NEx whole-library HEYA8 (GENCODE gc IC-F1 %, De Novo & Guided)
  d. Full-genome & multi-sample wall-clock runtime (s, log scale) with speedup vs. isobath & peak RSS
"""

from __future__ import annotations

import argparse
from decimal import Decimal
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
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


METHOD_ORDER = [
    "Confluence v2.1 (--long)",
    "isobath v0.3.0",
    "StringTie 3.0.3 (-L)",
    "Confluence v2.0 (--long)",
]

PALETTE: dict[str, str] = {
    "Confluence v2.1 (--long)": "#0D4F8B",
    "isobath v0.3.0": "#D97706",
    "StringTie 3.0.3 (-L)": "#169873",
    "Confluence v2.0 (--long)": "#95CAF5",
}


def _val_enc(df: pd.DataFrame, suite: str, dataset: str | None, method: str, col: str) -> float | None:
    sub = df[(df["suite"] == suite) & (df["method"] == method)]
    if dataset is not None:
        sub = sub[sub["dataset"] == dataset]
    if len(sub) == 0:
        return None
    vals = pd.to_numeric(sub[col], errors="coerce").dropna()
    if len(vals) == 0:
        return None
    return float(vals.mean())


def _val_iso(
    df: pd.DataFrame,
    suite: str,
    dataset: str | None,
    regime: str,
    tool: str,
    col: str,
    scale: float = 1.0,
) -> float | None:
    sub = df[(df["suite"] == suite) & (df["regime"] == regime) & (df["tool"] == tool)]
    if dataset is not None:
        sub = sub[sub["dataset"] == dataset]
    if len(sub) == 0:
        return None
    vals = pd.to_numeric(sub[col], errors="coerce").dropna()
    if len(vals) == 0:
        return None
    return float(vals.mean()) * scale


def _plot_hbar_panel(
    ax: matplotlib.axes.Axes,
    records: list[dict[str, Any]],
    xlabel: str,
    title: str,
    panel_letter: str,
    decimals: int = 1,
    suffix: str = "%",
    split_after_idx: int | None = None,
    split_labels: tuple[str, str] = ("De Novo", "Guided (-G)"),
    x_mult: float = 1.38,
    log_x: bool = False,
) -> None:
    # Reverse so records[0] appears at top
    recs = list(reversed(records))
    n = len(recs)
    # Optional visual gap between De Novo and Guided blocks
    y_pos: list[float] = []
    cur = 0.0
    gap_y: float | None = None
    # In reversed order, the boundary between top block (orig 0..split_after_idx) and bottom block
    # occurs just after index (n - 1 - split_after_idx - 1)
    rev_split = (n - 2 - split_after_idx) if split_after_idx is not None else None
    for idx in range(n):
        y_pos.append(cur)
        if rev_split is not None and idx == rev_split:
            gap_y = cur + 0.62
            cur += 1.28
        else:
            cur += 1.0
    y = np.array(y_pos, dtype=float)

    k = len(METHOD_ORDER)
    bar_h = 0.80 / k
    offsets = np.linspace((k - 1) * bar_h / 2.0, -(k - 1) * bar_h / 2.0, k)

    all_v = [r[m] for r in recs for m in METHOD_ORDER if r.get(m) is not None and np.isfinite(r[m])]
    max_v = max(all_v) if all_v else 1.0
    min_v = min(all_v) if all_v else 1.0

    for yi in y:
        ax.axhspan(yi - 0.44, yi + 0.44, color="#F7FAFC", alpha=0.88, zorder=0, lw=0)

    if gap_y is not None:
        ax.axhline(gap_y, color="#CBD5E0", linestyle=":", linewidth=1.0, zorder=2)

    for m, off in zip(METHOD_ORDER, offsets):
        is_main = m == "Confluence v2.1 (--long)"
        for yi, r in zip(y, recs):
            v = r.get(m)
            if v is None or not np.isfinite(v):
                continue
            ax.barh(
                yi + off,
                v,
                height=bar_h * 0.84,
                color=PALETTE[m],
                edgecolor="none",
                linewidth=0,
                zorder=3,
            )
            if log_x:
                x_txt = v * 1.12
                if is_main:
                    iso_v = r.get("isobath v0.3.0")
                    rss_v = r.get("v21_rss")
                    sp = f" ({iso_v / v:.1f}×)" if (iso_v and v > 0) else ""
                    rss_s = f" · {int(round(rss_v))} MB" if rss_v else ""
                    txt = f"{_fmt_hu(v, 1)}s{sp}{rss_s}"
                else:
                    txt = f"{int(round(v))}s" if v >= 100 else f"{_fmt_hu(v, 1)}s"
            else:
                x_txt = v + max_v * 0.014
                txt = f"{_fmt_hu(v, decimals)}{suffix}"
                if is_main and r.get("isobath v0.3.0") is not None:
                    diff = float(Decimal(f"{v:.4f}") - Decimal(f"{float(r['isobath v0.3.0']):.4f}"))
                    txt = f"{txt} ({_fmt_hu(diff, decimals, signed=True)})"

            if is_main:
                col = "#0D4F8B"
                if (not log_x) and r.get("isobath v0.3.0") is not None and (v - float(r["isobath v0.3.0"])) < -0.05:
                    col = "#1D4ED8"
                ax.text(
                    x_txt,
                    yi + off,
                    txt,
                    va="center",
                    ha="left",
                    fontsize=7.1,
                    fontweight="bold",
                    color=col,
                    zorder=5,
                )
            else:
                ax.text(
                    x_txt,
                    yi + off,
                    txt,
                    va="center",
                    ha="left",
                    fontsize=6.5,
                    fontweight="normal",
                    color="#4A5568",
                    zorder=5,
                )

    ax.set_yticks(y)
    ax.set_yticklabels([r["label"] for r in recs], fontsize=8.3)
    ax.set_ylim(float(np.min(y)) - 0.58, float(np.max(y)) + 0.58)

    if log_x:
        ax.set_xscale("log")
        ax.set_xlim(max(1.0, min_v * 0.55), max_v * 4.4)
        ax.grid(axis="x", which="major", linestyle="--", color="#CBD5E0", linewidth=0.6, alpha=0.8)
    else:
        ax.set_xlim(0.0, max_v * x_mult)
        ax.grid(axis="x", linestyle="--", color="#CBD5E0", linewidth=0.6, alpha=0.8)

    if gap_y is not None:
        x_right = ax.get_xlim()[1] * (0.92 if log_x else 0.985)
        ax.text(
            x_right, gap_y + 0.12, f"↑ {split_labels[0]}",
            ha="right", va="bottom", fontsize=7.0, fontweight="semibold", color="#718096",
        )
        ax.text(
            x_right, gap_y - 0.12, f"↓ {split_labels[1]}",
            ha="right", va="top", fontsize=7.0, fontweight="semibold", color="#718096",
        )

    ax.set_xlabel(xlabel)
    ax.set_title(title, pad=12)
    ax.set_axisbelow(True)
    _panel_tag(ax, panel_letter, x=-0.27, y=1.04)


def build_figure(enc_csv: Path, iso_csv: Path, out_stem: Path) -> list[Path]:
    _apply_pub_rcparams()
    df_enc = pd.read_csv(enc_csv)
    df_iso = pd.read_csv(iso_csv)

    # ------------------------------------------------------------------
    # Panel a: ENCODE Held-Out Long-Read Suites (GENCODE v46 IC-F1 %)
    # ------------------------------------------------------------------
    enc_records = [
        {
            "label": "ENCODE 9-Cohort Mean\n(De Novo, chr1/10/X)",
            "Confluence v2.1 (--long)": _val_enc(df_enc, "suite1_single_lr", None, "confluence_v21_long_denovo", "intron_chain_f1"),
            "isobath v0.3.0": _val_enc(df_enc, "suite1_single_lr", None, "isobath_denovo", "intron_chain_f1"),
            "StringTie 3.0.3 (-L)": _val_enc(df_enc, "suite1_single_lr", None, "stringtie3_long_denovo", "intron_chain_f1"),
            "Confluence v2.0 (--long)": _val_enc(df_enc, "suite1_single_lr", None, "confluence_v2_long_denovo", "intron_chain_f1"),
        },
        {
            "label": "Hetero Cross-Plat N=9\n(De Novo, 7 PB + 2 ONT)",
            "Confluence v2.1 (--long)": _val_enc(df_enc, "suite2_cohorts", "hetero_lr_panel_n9", "confluence_v21_cohort_denovo", "intron_chain_f1"),
            "isobath v0.3.0": _val_enc(df_enc, "suite2_cohorts", "hetero_lr_panel_n9", "isobath_cohort_denovo", "intron_chain_f1"),
            "StringTie 3.0.3 (-L)": _val_enc(df_enc, "suite2_cohorts", "hetero_lr_panel_n9", "stringtie3_cohort_denovo", "intron_chain_f1"),
            "Confluence v2.0 (--long)": _val_enc(df_enc, "suite2_cohorts", "hetero_lr_panel_n9", "confluence_v2_cohort_denovo", "intron_chain_f1"),
        },
        {
            "label": "HepG2 Full PacBio\n(De Novo, 406 MB)",
            "Confluence v2.1 (--long)": _val_enc(df_enc, "suite3_full_genome", "hepg2_pb_full", "confluence_v21_long_denovo", "intron_chain_f1"),
            "isobath v0.3.0": _val_enc(df_enc, "suite3_full_genome", "hepg2_pb_full", "isobath_denovo", "intron_chain_f1"),
            "StringTie 3.0.3 (-L)": _val_enc(df_enc, "suite3_full_genome", "hepg2_pb_full", "stringtie3_long_denovo", "intron_chain_f1"),
            "Confluence v2.0 (--long)": _val_enc(df_enc, "suite3_full_genome", "hepg2_pb_full", "confluence_v2_long_denovo", "intron_chain_f1"),
        },
        {
            "label": "Brain Full ONT\n(De Novo, 987 MB)",
            "Confluence v2.1 (--long)": _val_enc(df_enc, "suite3_full_genome", "brain_ont_full", "confluence_v21_long_denovo", "intron_chain_f1"),
            "isobath v0.3.0": _val_enc(df_enc, "suite3_full_genome", "brain_ont_full", "isobath_denovo", "intron_chain_f1"),
            "StringTie 3.0.3 (-L)": _val_enc(df_enc, "suite3_full_genome", "brain_ont_full", "stringtie3_long_denovo", "intron_chain_f1"),
            "Confluence v2.0 (--long)": _val_enc(df_enc, "suite3_full_genome", "brain_ont_full", "confluence_v2_long_denovo", "intron_chain_f1"),
        },
        {
            "label": "ENCODE 9-Cohort Mean\n(Guided -G, chr1/10/X)",
            "Confluence v2.1 (--long)": _val_enc(df_enc, "suite1_single_lr", None, "confluence_v21_long_guided", "intron_chain_f1"),
            "isobath v0.3.0": _val_enc(df_enc, "suite1_single_lr", None, "isobath_guided", "intron_chain_f1"),
            "StringTie 3.0.3 (-L)": _val_enc(df_enc, "suite1_single_lr", None, "stringtie3_long_guided", "intron_chain_f1"),
            "Confluence v2.0 (--long)": _val_enc(df_enc, "suite1_single_lr", None, "confluence_v2_long_guided", "intron_chain_f1"),
        },
        {
            "label": "Hetero Cross-Plat N=9\n(Guided -G, 7 PB + 2 ONT)",
            "Confluence v2.1 (--long)": _val_enc(df_enc, "suite2_cohorts", "hetero_lr_panel_n9", "confluence_v21_cohort_guided", "intron_chain_f1"),
            "isobath v0.3.0": _val_enc(df_enc, "suite2_cohorts", "hetero_lr_panel_n9", "isobath_cohort_guided", "intron_chain_f1"),
            "StringTie 3.0.3 (-L)": _val_enc(df_enc, "suite2_cohorts", "hetero_lr_panel_n9", "stringtie3_cohort_guided", "intron_chain_f1"),
            "Confluence v2.0 (--long)": _val_enc(df_enc, "suite2_cohorts", "hetero_lr_panel_n9", "confluence_v2_cohort_guided", "intron_chain_f1"),
        },
        {
            "label": "Brain Full ONT\n(Guided -G, 987 MB)",
            "Confluence v2.1 (--long)": _val_enc(df_enc, "suite3_full_genome", "brain_ont_full", "confluence_v21_long_guided", "intron_chain_f1"),
            "isobath v0.3.0": _val_enc(df_enc, "suite3_full_genome", "brain_ont_full", "isobath_guided", "intron_chain_f1"),
            "StringTie 3.0.3 (-L)": _val_enc(df_enc, "suite3_full_genome", "brain_ont_full", "stringtie3_long_guided", "intron_chain_f1"),
            "Confluence v2.0 (--long)": _val_enc(df_enc, "suite3_full_genome", "brain_ont_full", "confluence_v2_long_guided", "intron_chain_f1"),
        },
    ]

    # ------------------------------------------------------------------
    # Panel b: isobath Simulation & SG-NEx Spike-In Suites (Full-50 F1 %)
    # ------------------------------------------------------------------
    def _sim180_mean(prefix: str, regime: str, tool: str) -> float | None:
        sub = df_iso[
            (df_iso["suite"] == "SIM180_revision_simulate")
            & (df_iso["dataset"].str.startswith(prefix))
            & (df_iso["regime"] == regime)
            & (df_iso["tool"] == tool)
        ]
        vals = pd.to_numeric(sub["primary_isobath_val"], errors="coerce").dropna()
        return float(vals.mean()) * 100.0 if len(vals) else None

    sim_records = [
        {
            "label": "LRGASP PacBio\n(De Novo, chr10+X)",
            "Confluence v2.1 (--long)": _val_iso(df_iso, "LRGASP_PacBio_chr10_chrX", "PacBio", "denovo", "confluence_v21_fa", "primary_isobath_val", 100.0),
            "isobath v0.3.0": _val_iso(df_iso, "LRGASP_PacBio_chr10_chrX", "PacBio", "denovo", "isobath_v0.3", "primary_isobath_val", 100.0),
            "StringTie 3.0.3 (-L)": _val_iso(df_iso, "LRGASP_PacBio_chr10_chrX", "PacBio", "denovo", "stringtie3", "primary_isobath_val", 100.0),
            "Confluence v2.0 (--long)": _val_iso(df_iso, "LRGASP_PacBio_chr10_chrX", "PacBio", "denovo", "confluence_v2_fa", "primary_isobath_val", 100.0),
        },
        {
            "label": "LRGASP TruncONT\n(De Novo, chr10+X)",
            "Confluence v2.1 (--long)": _val_iso(df_iso, "LRGASP_TruncONT_chr10_chrX", "TruncONT", "denovo", "confluence_v21_fa", "primary_isobath_val", 100.0),
            "isobath v0.3.0": _val_iso(df_iso, "LRGASP_TruncONT_chr10_chrX", "TruncONT", "denovo", "isobath_v0.3", "primary_isobath_val", 100.0),
            "StringTie 3.0.3 (-L)": _val_iso(df_iso, "LRGASP_TruncONT_chr10_chrX", "TruncONT", "denovo", "stringtie3", "primary_isobath_val", 100.0),
            "Confluence v2.0 (--long)": _val_iso(df_iso, "LRGASP_TruncONT_chr10_chrX", "TruncONT", "denovo", "confluence_v2_fa", "primary_isobath_val", 100.0),
        },
        {
            "label": "180-Gene HQ Sim\n(De Novo, 2-rep mean)",
            "Confluence v2.1 (--long)": _sim180_mean("sim180_hq", "denovo", "confluence_v21_fa"),
            "isobath v0.3.0": _sim180_mean("sim180_hq", "denovo", "isobath_v0.3"),
            "StringTie 3.0.3 (-L)": _sim180_mean("sim180_hq", "denovo", "stringtie3"),
            "Confluence v2.0 (--long)": _sim180_mean("sim180_hq", "denovo", "confluence_v2_fa"),
        },
        {
            "label": "SG-NEx Spike-Ins\n(De Novo, 6-lib mean)",
            "Confluence v2.1 (--long)": _val_iso(df_iso, "SGNEX_standalone_spikein", None, "denovo", "confluence_v21_fa", "primary_isobath_val", 100.0),
            "isobath v0.3.0": _val_iso(df_iso, "SGNEX_standalone_spikein", None, "denovo", "isobath_v0.3", "primary_isobath_val", 100.0),
            "StringTie 3.0.3 (-L)": _val_iso(df_iso, "SGNEX_standalone_spikein", None, "denovo", "stringtie3", "primary_isobath_val", 100.0),
            "Confluence v2.0 (--long)": _val_iso(df_iso, "SGNEX_standalone_spikein", None, "denovo", "confluence_v2_fa", "primary_isobath_val", 100.0),
        },
        {
            "label": "LRGASP PB w00_jemp\n(Guided, empirical jitter)",
            "Confluence v2.1 (--long)": _val_iso(df_iso, "LRGASP_PacBio_chr10_chrX", "PacBio", "w00_jemp", "confluence_v21_fa", "primary_isobath_val", 100.0),
            "isobath v0.3.0": _val_iso(df_iso, "LRGASP_PacBio_chr10_chrX", "PacBio", "w00_jemp", "isobath_v0.3", "primary_isobath_val", 100.0),
            "StringTie 3.0.3 (-L)": _val_iso(df_iso, "LRGASP_PacBio_chr10_chrX", "PacBio", "w00_jemp", "stringtie3", "primary_isobath_val", 100.0),
            "Confluence v2.0 (--long)": _val_iso(df_iso, "LRGASP_PacBio_chr10_chrX", "PacBio", "w00_jemp", "confluence_v2_fa", "primary_isobath_val", 100.0),
        },
        {
            "label": "LRGASP TruncONT jemp\n(Guided w25_jemp)",
            "Confluence v2.1 (--long)": _val_iso(df_iso, "LRGASP_TruncONT_chr10_chrX", "TruncONT", "w25_jemp", "confluence_v21_fa", "primary_isobath_val", 100.0),
            "isobath v0.3.0": _val_iso(df_iso, "LRGASP_TruncONT_chr10_chrX", "TruncONT", "w25_jemp", "isobath_v0.3", "primary_isobath_val", 100.0),
            "StringTie 3.0.3 (-L)": _val_iso(df_iso, "LRGASP_TruncONT_chr10_chrX", "TruncONT", "w25_jemp", "stringtie3", "primary_isobath_val", 100.0),
            "Confluence v2.0 (--long)": _val_iso(df_iso, "LRGASP_TruncONT_chr10_chrX", "TruncONT", "w25_jemp", "confluence_v2_fa", "primary_isobath_val", 100.0),
        },
        {
            "label": "LRGASP PB w00_j0\n(Guided, exact ends)",
            "Confluence v2.1 (--long)": _val_iso(df_iso, "LRGASP_PacBio_chr10_chrX", "PacBio", "w00_j0", "confluence_v21_fa", "primary_isobath_val", 100.0),
            "isobath v0.3.0": _val_iso(df_iso, "LRGASP_PacBio_chr10_chrX", "PacBio", "w00_j0", "isobath_v0.3", "primary_isobath_val", 100.0),
            "StringTie 3.0.3 (-L)": _val_iso(df_iso, "LRGASP_PacBio_chr10_chrX", "PacBio", "w00_j0", "stringtie3", "primary_isobath_val", 100.0),
            "Confluence v2.0 (--long)": _val_iso(df_iso, "LRGASP_PacBio_chr10_chrX", "PacBio", "w00_j0", "confluence_v2_fa", "primary_isobath_val", 100.0),
        },
        {
            "label": "SG-NEx Spike-Ins\n(Complete -G, 6-lib)",
            "Confluence v2.1 (--long)": _val_iso(df_iso, "SGNEX_standalone_spikein", None, "complete", "confluence_v21_fa", "primary_isobath_val", 100.0),
            "isobath v0.3.0": _val_iso(df_iso, "SGNEX_standalone_spikein", None, "complete", "isobath_v0.3", "primary_isobath_val", 100.0),
            "StringTie 3.0.3 (-L)": _val_iso(df_iso, "SGNEX_standalone_spikein", None, "complete", "stringtie3", "primary_isobath_val", 100.0),
            "Confluence v2.0 (--long)": _val_iso(df_iso, "SGNEX_standalone_spikein", None, "complete", "confluence_v2_fa", "primary_isobath_val", 100.0),
        },
    ]

    # ------------------------------------------------------------------
    # Panel c: Real Full-Genome Human UHRR & SG-NEx HEYA8 (gc IC-F1 %)
    # ------------------------------------------------------------------
    uhrr_records = [
        {
            "label": "UHRR ONT R10 cDNA\n(De Novo, 3.6 GB)",
            "Confluence v2.1 (--long)": _val_iso(df_iso, "UHRR_TUSCO", "ont_r10_cdna", "pure_denovo", "confluence_v21_fa", "conf_gc_ic_f1"),
            "isobath v0.3.0": _val_iso(df_iso, "UHRR_TUSCO", "ont_r10_cdna", "pure_denovo", "isobath_v0.3", "conf_gc_ic_f1"),
            "StringTie 3.0.3 (-L)": _val_iso(df_iso, "UHRR_TUSCO", "ont_r10_cdna", "pure_denovo", "stringtie3", "conf_gc_ic_f1"),
            "Confluence v2.0 (--long)": _val_iso(df_iso, "UHRR_TUSCO", "ont_r10_cdna", "pure_denovo", "confluence_v2_fa", "conf_gc_ic_f1"),
        },
        {
            "label": "UHRR ONT RNA004 dRNA\n(De Novo, 8.9 GB)",
            "Confluence v2.1 (--long)": _val_iso(df_iso, "UHRR_TUSCO", "ont_rna004_drna", "pure_denovo", "confluence_v21_fa", "conf_gc_ic_f1"),
            "isobath v0.3.0": _val_iso(df_iso, "UHRR_TUSCO", "ont_rna004_drna", "pure_denovo", "isobath_v0.3", "conf_gc_ic_f1"),
            "StringTie 3.0.3 (-L)": _val_iso(df_iso, "UHRR_TUSCO", "ont_rna004_drna", "pure_denovo", "stringtie3", "conf_gc_ic_f1"),
            "Confluence v2.0 (--long)": _val_iso(df_iso, "UHRR_TUSCO", "ont_rna004_drna", "pure_denovo", "confluence_v2_fa", "conf_gc_ic_f1"),
        },
        {
            "label": "UHRR 3-Plat Cohort\n(De Novo, R10+dRNA+PB)",
            "Confluence v2.1 (--long)": _val_iso(df_iso, "UHRR_TUSCO", "cohort_3plat", "pure_denovo", "confluence_v21_cohort_fa", "conf_gc_ic_f1"),
            "isobath v0.3.0": _val_iso(df_iso, "UHRR_TUSCO", "cohort_3plat", "pure_denovo", "isobath_v0.3_cohort", "conf_gc_ic_f1"),
            "StringTie 3.0.3 (-L)": None,
            "Confluence v2.0 (--long)": _val_iso(df_iso, "UHRR_TUSCO", "cohort_3plat", "pure_denovo", "confluence_v2_cohort_fa", "conf_gc_ic_f1"),
        },
        {
            "label": "HEYA8 PacBio Corrupted\n(De Novo, 97.2% canon)",
            "Confluence v2.1 (--long)": _val_iso(df_iso, "SGNEX_whole_library", "HEYA8_PacBio", "denovo", "confluence_v21_fa", "conf_gc_ic_f1"),
            "isobath v0.3.0": _val_iso(df_iso, "SGNEX_whole_library", "HEYA8_PacBio", "denovo", "isobath_v0.3", "conf_gc_ic_f1"),
            "StringTie 3.0.3 (-L)": _val_iso(df_iso, "SGNEX_whole_library", "HEYA8_PacBio", "denovo", "stringtie3", "conf_gc_ic_f1"),
            "Confluence v2.0 (--long)": _val_iso(df_iso, "SGNEX_whole_library", "HEYA8_PacBio", "denovo", "confluence_v2_fa", "conf_gc_ic_f1"),
        },
        {
            "label": "UHRR ONT R10 cDNA\n(Guided -G, GENCODE38)",
            "Confluence v2.1 (--long)": _val_iso(df_iso, "UHRR_TUSCO", "ont_r10_cdna", "guided", "confluence_v21_fa", "conf_gc_ic_f1"),
            "isobath v0.3.0": _val_iso(df_iso, "UHRR_TUSCO", "ont_r10_cdna", "guided", "isobath_v0.3", "conf_gc_ic_f1"),
            "StringTie 3.0.3 (-L)": _val_iso(df_iso, "UHRR_TUSCO", "ont_r10_cdna", "guided", "stringtie3", "conf_gc_ic_f1"),
            "Confluence v2.0 (--long)": _val_iso(df_iso, "UHRR_TUSCO", "ont_r10_cdna", "guided", "confluence_v2_fa", "conf_gc_ic_f1"),
        },
        {
            "label": "UHRR ONT RNA004 dRNA\n(Guided -G, GENCODE38)",
            "Confluence v2.1 (--long)": _val_iso(df_iso, "UHRR_TUSCO", "ont_rna004_drna", "guided", "confluence_v21_fa", "conf_gc_ic_f1"),
            "isobath v0.3.0": _val_iso(df_iso, "UHRR_TUSCO", "ont_rna004_drna", "guided", "isobath_v0.3", "conf_gc_ic_f1"),
            "StringTie 3.0.3 (-L)": _val_iso(df_iso, "UHRR_TUSCO", "ont_rna004_drna", "guided", "stringtie3", "conf_gc_ic_f1"),
            "Confluence v2.0 (--long)": _val_iso(df_iso, "UHRR_TUSCO", "ont_rna004_drna", "guided", "confluence_v2_fa", "conf_gc_ic_f1"),
        },
        {
            "label": "UHRR 3-Plat Cohort\n(Guided -G, R10+dRNA+PB)",
            "Confluence v2.1 (--long)": _val_iso(df_iso, "UHRR_TUSCO", "cohort_3plat", "guided", "confluence_v21_cohort_fa", "conf_gc_ic_f1"),
            "isobath v0.3.0": _val_iso(df_iso, "UHRR_TUSCO", "cohort_3plat", "guided", "isobath_v0.3_cohort", "conf_gc_ic_f1"),
            "StringTie 3.0.3 (-L)": None,
            "Confluence v2.0 (--long)": _val_iso(df_iso, "UHRR_TUSCO", "cohort_3plat", "guided", "confluence_v2_cohort_fa", "conf_gc_ic_f1"),
        },
    ]

    # ------------------------------------------------------------------
    # Panel d: Full-Genome & Cohort Wall-Clock Runtime (s, log scale)
    # ------------------------------------------------------------------
    perf_records = [
        {
            "label": "UHRR 3-Plat Cohort\n(De Novo, solve-only*)",
            "Confluence v2.1 (--long)": _val_iso(df_iso, "UHRR_TUSCO", "cohort_3plat", "pure_denovo", "confluence_v21_cohort_fa", "wall_sec"),
            "isobath v0.3.0": _val_iso(df_iso, "UHRR_TUSCO", "cohort_3plat", "pure_denovo", "isobath_v0.3_cohort", "wall_sec"),
            "StringTie 3.0.3 (-L)": None,
            "Confluence v2.0 (--long)": _val_iso(df_iso, "UHRR_TUSCO", "cohort_3plat", "pure_denovo", "confluence_v2_cohort_fa", "wall_sec"),
            "v21_rss": _val_iso(df_iso, "UHRR_TUSCO", "cohort_3plat", "pure_denovo", "confluence_v21_cohort_fa", "max_rss_mb"),
        },
        {
            "label": "Brain Full ONT (-G)\n(987 MB, 4.7M reads)",
            "Confluence v2.1 (--long)": _val_enc(df_enc, "suite3_full_genome", "brain_ont_full", "confluence_v21_long_guided", "wall_sec"),
            "isobath v0.3.0": _val_enc(df_enc, "suite3_full_genome", "brain_ont_full", "isobath_guided", "wall_sec"),
            "StringTie 3.0.3 (-L)": _val_enc(df_enc, "suite3_full_genome", "brain_ont_full", "stringtie3_long_guided", "wall_sec"),
            "Confluence v2.0 (--long)": _val_enc(df_enc, "suite3_full_genome", "brain_ont_full", "confluence_v2_long_guided", "wall_sec"),
            "v21_rss": _val_enc(df_enc, "suite3_full_genome", "brain_ont_full", "confluence_v21_long_guided", "max_rss_mb"),
        },
        {
            "label": "HEYA8 directcDNA (-G)\n(13.2 GB full genome)",
            "Confluence v2.1 (--long)": _val_iso(df_iso, "SGNEX_whole_library", "HEYA8_directcDNA", "complete", "confluence_v21_fa", "wall_sec"),
            "isobath v0.3.0": _val_iso(df_iso, "SGNEX_whole_library", "HEYA8_directcDNA", "complete", "isobath_v0.3", "wall_sec"),
            "StringTie 3.0.3 (-L)": _val_iso(df_iso, "SGNEX_whole_library", "HEYA8_directcDNA", "complete", "stringtie3", "wall_sec"),
            "Confluence v2.0 (--long)": _val_iso(df_iso, "SGNEX_whole_library", "HEYA8_directcDNA", "complete", "confluence_v2_fa", "wall_sec"),
            "v21_rss": _val_iso(df_iso, "SGNEX_whole_library", "HEYA8_directcDNA", "complete", "confluence_v21_fa", "max_rss_mb"),
        },
        {
            "label": "HEYA8 PacBio (DN)\n(4.3 GB, corrupted)",
            "Confluence v2.1 (--long)": _val_iso(df_iso, "SGNEX_whole_library", "HEYA8_PacBio", "denovo", "confluence_v21_fa", "wall_sec"),
            "isobath v0.3.0": _val_iso(df_iso, "SGNEX_whole_library", "HEYA8_PacBio", "denovo", "isobath_v0.3", "wall_sec"),
            "StringTie 3.0.3 (-L)": _val_iso(df_iso, "SGNEX_whole_library", "HEYA8_PacBio", "denovo", "stringtie3", "wall_sec"),
            "Confluence v2.0 (--long)": _val_iso(df_iso, "SGNEX_whole_library", "HEYA8_PacBio", "denovo", "confluence_v2_fa", "wall_sec"),
            "v21_rss": _val_iso(df_iso, "SGNEX_whole_library", "HEYA8_PacBio", "denovo", "confluence_v21_fa", "max_rss_mb"),
        },
        {
            "label": "UHRR RNA004 dRNA\n(De Novo, 8.9 GB)",
            "Confluence v2.1 (--long)": _val_iso(df_iso, "UHRR_TUSCO", "ont_rna004_drna", "pure_denovo", "confluence_v21_fa", "wall_sec"),
            "isobath v0.3.0": _val_iso(df_iso, "UHRR_TUSCO", "ont_rna004_drna", "pure_denovo", "isobath_v0.3", "wall_sec"),
            "StringTie 3.0.3 (-L)": _val_iso(df_iso, "UHRR_TUSCO", "ont_rna004_drna", "pure_denovo", "stringtie3", "wall_sec"),
            "Confluence v2.0 (--long)": _val_iso(df_iso, "UHRR_TUSCO", "ont_rna004_drna", "pure_denovo", "confluence_v2_fa", "wall_sec"),
            "v21_rss": _val_iso(df_iso, "UHRR_TUSCO", "ont_rna004_drna", "pure_denovo", "confluence_v21_fa", "max_rss_mb"),
        },
        {
            "label": "HepG2 Full PacBio\n(De Novo, 406 MB)",
            "Confluence v2.1 (--long)": _val_enc(df_enc, "suite3_full_genome", "hepg2_pb_full", "confluence_v21_long_denovo", "wall_sec"),
            "isobath v0.3.0": _val_enc(df_enc, "suite3_full_genome", "hepg2_pb_full", "isobath_denovo", "wall_sec"),
            "StringTie 3.0.3 (-L)": _val_enc(df_enc, "suite3_full_genome", "hepg2_pb_full", "stringtie3_long_denovo", "wall_sec"),
            "Confluence v2.0 (--long)": _val_enc(df_enc, "suite3_full_genome", "hepg2_pb_full", "confluence_v2_long_denovo", "wall_sec"),
            "v21_rss": _val_enc(df_enc, "suite3_full_genome", "hepg2_pb_full", "confluence_v21_long_denovo", "max_rss_mb"),
        },
        {
            "label": "Hetero Panel N=9 (-G)\n(7 PB + 2 ONT, E2E)",
            "Confluence v2.1 (--long)": _val_enc(df_enc, "suite2_cohorts", "hetero_lr_panel_n9", "confluence_v21_cohort_guided", "wall_sec"),
            "isobath v0.3.0": _val_enc(df_enc, "suite2_cohorts", "hetero_lr_panel_n9", "isobath_cohort_guided", "wall_sec"),
            "StringTie 3.0.3 (-L)": _val_enc(df_enc, "suite2_cohorts", "hetero_lr_panel_n9", "stringtie3_cohort_guided", "wall_sec"),
            "Confluence v2.0 (--long)": _val_enc(df_enc, "suite2_cohorts", "hetero_lr_panel_n9", "confluence_v2_cohort_guided", "wall_sec"),
            "v21_rss": _val_enc(df_enc, "suite2_cohorts", "hetero_lr_panel_n9", "confluence_v21_cohort_guided", "max_rss_mb"),
        },
    ]

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 12.2))
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    _plot_hbar_panel(
        ax_a, enc_records,
        xlabel="GENCODE v46 Intron-Chain F1 (%)",
        title="ENCODE Long-Read Suites (42 Runs: De Novo & Guided -G)",
        panel_letter="a",
        decimals=1, suffix="%",
        split_after_idx=3,
        x_mult=1.34,
    )
    _plot_hbar_panel(
        ax_b, sim_records,
        xlabel="Full-50 Transcript F1 (%)",
        title="isobath Simulation & SG-NEx Spike-In Suites (De Novo & Guided)",
        panel_letter="b",
        decimals=1, suffix="%",
        split_after_idx=3,
        x_mult=1.30,
    )
    ax_b.set_xticks([0, 20, 40, 60, 80, 100])
    _plot_hbar_panel(
        ax_c, uhrr_records,
        xlabel="GENCODE v38 Intron-Chain F1 (%)",
        title="Real Full-Genome UHRR & HEYA8 Whole-Library Suites",
        panel_letter="c",
        decimals=1, suffix="%",
        split_after_idx=3,
        x_mult=1.34,
    )
    _plot_hbar_panel(
        ax_d, perf_records,
        xlabel="Wall-Clock Runtime (s, log scale; 16 threads, lower is better)",
        title="Full-Genome & Multi-Sample Runtime (Speedup vs. isobath & Peak RSS)",
        panel_letter="d",
        decimals=1, suffix="s",
        split_after_idx=None,
        log_x=True,
    )

    fig.suptitle(
        "Bidirectional Standalone Long-Read Comparison: Confluence v2.1.0 vs. isobath v0.3.0 & StringTie 3.0.3 (108 Runs)",
        fontsize=12.8,
        fontweight="bold",
        y=0.992,
    )
    legend_handles = [
        mpatches.Patch(facecolor=PALETTE[m], label=m) for m in METHOD_ORDER
    ]
    fig.legend(
        handles=legend_handles,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.51, 0.964),
        ncol=4,
        fontsize=8.6,
        columnspacing=1.6,
        handlelength=1.3,
    )
    u3_v21_wall = _val_iso(df_iso, "UHRR_TUSCO", "cohort_3plat", "pure_denovo", "confluence_v21_cohort_fa", "wall_sec") or 30.24
    u3_e2e_speedup = 747.3 / u3_v21_wall
    fig.text(
        0.51,
        -0.010,
        "Panels a–c bold blue parentheticals report Δ (percentage points) for Confluence v2.1.0 vs. isobath v0.3.0; Panel d reports speedup vs. isobath and Confluence v2.1 peak RSS.\n"
        "ENCODE BAMs (Panel a) were losslessly ts:Z→ts:A normalized for isobath v0.3.0 (raw ENCODE ts:Z tags yield 0 calls on ONT); Confluence & StringTie3 ran on raw BAMs. "
        f"*UHRR 3-Plat isobath bar shows solve-cohort only (420 s; 747 s end-to-end incl. 3 build-loci runs = {u3_e2e_speedup:.1f}× Confluence v2.1).",
        ha="center",
        va="top",
        fontsize=7.5,
        color="#718096",
        style="italic",
    )

    for ax in fig.get_axes():
        for sp in ax.spines.values():
            sp.set_zorder(10)

    fig.tight_layout(rect=[0.0, 0.014, 1.0, 0.938], h_pad=2.5, w_pad=3.8)

    written: list[Path] = []
    for ext in ("png", "pdf"):
        out_p = out_stem.with_suffix(f".{ext}")
        fig.savefig(out_p, dpi=300, bbox_inches="tight", pad_inches=0.14)
        written.append(out_p)
    plt.close(fig)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot bidirectional Confluence v2.1 vs. isobath v0.3.0 figure.")
    parser.add_argument(
        "--enc-csv", type=Path, default=Path("bench/reports/long_read_isobath/encode_long_read_summary.csv")
    )
    parser.add_argument(
        "--iso-csv", type=Path, default=Path("bench/reports/long_read_isobath/isobath_suites_summary.csv")
    )
    parser.add_argument(
        "--out-stem", type=Path, default=Path("bench/reports/fig_long_read_isobath")
    )
    args = parser.parse_args()
    written = build_figure(args.enc_csv, args.iso_csv, args.out_stem)
    for p in written:
        print(f"[plot_long_read_isobath] Wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
