#!/usr/bin/env python3
"""Calibrate PathScorerNet (T*, delta_b) and BoundaryNet per-head logit biases strictly on
Val (chr8, chr12), export CFLW v1 fp16 weights, verify fp16 parity, and emit calib_report.json.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from training.features import (
    FINE_WINDOW_LEN,
    NUM_BOUNDARY_CHANNELS,
    PAIR_REL_DIM,
    PATH_GLOBAL_DIM,
    VAL_CHROMS,
)
from training.models import (
    BoundaryNet,
    MIN_TEMPERATURE,
    PathScorerNet,
    SCORER_D_MODEL,
    eval_fp16_parity_mode,
)
from training.train_boundary import (
    BoundaryCoarseDataset,
    BoundaryFineDataset,
    evaluate_boundary,
    extract_live_coarse_ctx,
    extract_nms_peaks_1d,
    match_peaks_1to1,
)
from training.train_scorer import (
    LocusBatchSampler,
    ScorerShardDataset,
    collate_locus_batch,
    collect_val_logits,
    fit_temperature_val,
)
from training.weight_io import load_cflw_fp16, save_cflw_fp16, verify_cflw_fp16


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error over uniform confidence bins in [0, 1]."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(probs))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        conf = float(np.mean(probs[mask]))
        acc = float(np.mean(labels[mask]))
        ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def scorer_val_metrics(
    raw_logits: np.ndarray,
    bg_ratios: np.ndarray,
    labels: np.ndarray,
    temperature: float | np.ndarray,
    delta_b: float = 0.0,
) -> Dict[str, float]:
    if raw_logits.size == 0:
        t_scalar = float(temperature) if np.ndim(temperature) == 0 else 1.0
        return {
            "temperature": max(MIN_TEMPERATURE, t_scalar),
            "delta_b": float(delta_b),
            "nll": 0.0,
            "brier": 0.0,
            "ece_10": 0.0,
            "ece_15": 0.0,
            "auc_pr": 0.0,
            "val_f1_at_0_5": 0.0,
            "val_precision_at_0_5": 0.0,
            "val_recall_at_0_5": 0.0,
            "val_acc_at_0_5": 0.0,
            "n_val": 0,
        }
    if np.ndim(temperature) == 0:
        t_eff: Any = max(MIN_TEMPERATURE, float(temperature))
        t_report = float(t_eff)
    else:
        t_eff = np.maximum(MIN_TEMPERATURE, np.asarray(temperature, dtype=np.float64))
        t_report = float(np.median(t_eff))
    adj = (raw_logits + float(delta_b)) / t_eff - np.log(np.maximum(1.0, bg_ratios))
    probs = 1.0 / (1.0 + np.exp(-np.clip(adj, -40.0, 40.0)))
    nll = float(np.mean(np.logaddexp(0.0, adj) - labels * adj))
    brier = float(np.mean((probs - labels) ** 2))
    ece_10 = compute_ece(probs, labels, n_bins=10)
    ece_15 = compute_ece(probs, labels, n_bins=15)

    pred = probs >= 0.5
    gold = labels >= 0.5
    tp = int(np.sum(pred & gold))
    fp = int(np.sum(pred & ~gold))
    fn = int(np.sum(~pred & gold))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
    acc = float(np.mean(pred == gold))
    if len(np.unique(gold)) > 1:
        auc_pr = float(average_precision_score(gold.astype(int), probs))
    else:
        auc_pr = float(np.mean(gold))

    return {
        "temperature": t_report,
        "delta_b": float(delta_b),
        "nll": nll,
        "brier": brier,
        "ece_10": ece_10,
        "ece_15": ece_15,
        "auc_pr": auc_pr,
        "val_f1_at_0_5": f1,
        "val_precision_at_0_5": prec,
        "val_recall_at_0_5": rec,
        "val_acc_at_0_5": acc,
        "n_val": int(len(labels)),
    }


def sweep_se_min_tau_val(
    probs_se: np.ndarray,
    labels_se: np.ndarray,
    *,
    min_se_precision: float = 0.25,
    grid: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Sweep SE_MIN_TAU on Val (chr8, chr12) maximizing se_f1 subject to se_pr non-collapse."""
    if probs_se.size == 0:
        return {
            "best_se_min_tau": 0.25,
            "best_se_f1": 0.0,
            "best_se_pr": 0.0,
            "best_se_sn": 0.0,
            "min_se_precision_floor": float(min_se_precision),
            "n_se_val": 0,
            "n_se_pos": 0,
            "sweep": [],
        }

    tau_grid = (
        [float(t) for t in grid]
        if grid is not None
        else [round(float(t), 4) for t in np.linspace(0.15, 0.50, 36)]
    )
    gold = labels_se >= 0.5
    n_pos = int(np.sum(gold))
    sweep_rows: List[Dict[str, Any]] = []
    for tau in tau_grid:
        pred = probs_se >= tau
        tp = int(np.sum(pred & gold))
        fp = int(np.sum(pred & ~gold))
        fn = int(np.sum(~pred & gold))
        se_pr = tp / max(1, tp + fp)
        se_sn = tp / max(1, tp + fn)
        se_f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
        sweep_rows.append(
            {
                "tau": float(tau),
                "se_f1": float(se_f1),
                "se_pr": float(se_pr),
                "se_sn": float(se_sn),
                "tp": tp,
                "fp": fp,
                "fn": fn,
            }
        )

    feasible = [r for r in sweep_rows if r["se_pr"] >= float(min_se_precision) - 1e-9]
    pool = feasible if feasible else sweep_rows
    best = max(pool, key=lambda r: (round(r["se_f1"], 6), round(r["se_pr"], 6), r["tau"]))
    return {
        "best_se_min_tau": float(best["tau"]),
        "best_se_f1": float(best["se_f1"]),
        "best_se_pr": float(best["se_pr"]),
        "best_se_sn": float(best["se_sn"]),
        "min_se_precision_floor": float(min_se_precision),
        "n_se_val": int(len(labels_se)),
        "n_se_pos": n_pos,
        "sweep": sweep_rows,
    }


def bayes_expected_f1_threshold_with_alpha(
    probs: np.ndarray, alpha: float
) -> Tuple[float, float]:
    """Exact Python mirror of `src/score/scorer.rs::bayes_expected_f1_threshold_with_alpha`.

    Returns `(tau, best_expected_f1)`.
    """
    arr = np.asarray(probs, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.50, 0.0
    clean = np.sort(np.clip(arr, 0.0, 1.0))[::-1]
    sum_p = float(np.sum(clean))
    if sum_p < 1.0:
        return 0.50, 0.0
    alpha_eff = max(0.1, min(2.0, float(alpha))) if math.isfinite(alpha) else 1.0
    adj_sum_p = sum_p / alpha_eff
    cum_p = np.cumsum(clean)
    k = np.arange(1, clean.size + 1, dtype=np.float64)
    ef1 = (2.0 * cum_p) / (k + adj_sum_p)
    best_ef1 = float(np.max(ef1))
    tau = float(max(0.15, min(0.50, best_ef1 * 0.5)))
    return tau, best_ef1


def sweep_bayes_ef1_alpha_val(
    probs: np.ndarray,
    labels: np.ndarray,
    *,
    grid: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Sweep `alpha in [0.50, 0.55, ..., 1.00]` strictly on Val (chr8, chr12) multi-exon
    candidates to select the Val-optimal Bayes Expected-F1 prevalence scale `best_alpha`.
    """
    alpha_grid = (
        [float(a) for a in grid]
        if grid is not None
        else [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00]
    )
    probs_arr = np.asarray(probs, dtype=np.float64)
    labels_arr = np.asarray(labels, dtype=np.float64)
    if probs_arr.size == 0:
        return {
            "best_alpha": 0.75,
            "best_tau": 0.50,
            "best_f1": 0.0,
            "best_expected_f1": 0.0,
            "best_precision": 0.0,
            "best_recall": 0.0,
            "n_multi_val": 0,
            "n_multi_pos": 0,
            "sweep": [],
        }

    gold = labels_arr >= 0.5
    n_pos = int(np.sum(gold))
    sweep_rows: List[Dict[str, Any]] = []
    for alpha in alpha_grid:
        tau, expected_f1 = bayes_expected_f1_threshold_with_alpha(probs_arr, alpha)
        pred = probs_arr >= tau
        tp = int(np.sum(pred & gold))
        fp = int(np.sum(pred & ~gold))
        fn = int(np.sum(~pred & gold))
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
        sweep_rows.append(
            {
                "alpha": float(alpha),
                "tau": float(tau),
                "f1": float(f1),
                "expected_f1": float(expected_f1),
                "precision": float(prec),
                "recall": float(rec),
                "tp": tp,
                "fp": fp,
                "fn": fn,
            }
        )

    best = max(
        sweep_rows,
        key=lambda r: (round(r["f1"], 6), round(r["precision"], 6), -abs(r["alpha"] - 0.75)),
    )
    return {
        "best_alpha": float(best["alpha"]),
        "best_tau": float(best["tau"]),
        "best_f1": float(best["f1"]),
        "best_expected_f1": float(best["expected_f1"]),
        "best_precision": float(best["precision"]),
        "best_recall": float(best["recall"]),
        "n_multi_val": int(labels_arr.size),
        "n_multi_pos": n_pos,
        "sweep": sweep_rows,
    }


def fit_scorer_temp_and_bias_val(
    raw_logits: np.ndarray,
    bg_ratios: np.ndarray,
    labels: np.ndarray,
) -> Tuple[float, float, float]:
    """Jointly optimize (T* > 0, delta_b) on Val (chr8, chr12) minimizing adjusted NLL."""
    bg_shift = np.log(np.maximum(1.0, bg_ratios))
    raw_f = raw_logits.astype(np.float64)
    y_f = labels.astype(np.float64)

    def obj(params: np.ndarray) -> float:
        log_t, db = float(params[0]), float(params[1])
        t = max(MIN_TEMPERATURE, math.exp(log_t))
        adj = (raw_f + db) / t - bg_shift
        nll = float(np.mean(np.logaddexp(0.0, np.clip(adj, -40.0, 40.0)) - y_f * adj))
        # Tiny Tikhonov guard prevents degenerate T*->0 on linearly separable Val subsets
        reg = 1e-4 * (log_t * log_t + db * db)
        return nll + reg

    best_t = 1.0
    best_db = 0.0
    best_nll = float(np.mean(np.logaddexp(0.0, raw_f - bg_shift) - y_f * (raw_f - bg_shift)))

    for init_db in (0.0, -0.5, 0.5):
        res = minimize(
            obj,
            x0=np.array([0.0, init_db], dtype=np.float64),
            method="L-BFGS-B",
            bounds=[(math.log(0.05), math.log(20.0)), (-4.0, 4.0)],
        )
        t_cand = max(MIN_TEMPERATURE, math.exp(float(res.x[0])))
        db_cand = float(res.x[1])
        adj = (raw_f + db_cand) / t_cand - bg_shift
        nll_cand = float(np.mean(np.logaddexp(0.0, np.clip(adj, -40.0, 40.0)) - y_f * adj))
        if nll_cand < best_nll:
            best_t, best_db, best_nll = t_cand, db_cand, nll_cand

    return float(best_t), float(best_db), float(best_nll)


def _fit_single_head_bias_val(
    logits: np.ndarray,
    targets: np.ndarray,
    *,
    min_precision: float = 0.40,
    bound: float = 3.0,
) -> Dict[str, float]:
    """Select scalar bias offset in [-bound, +bound] maximizing Val F1.0 with precision floor."""
    flat_l = logits.reshape(-1).astype(np.float64)
    gold = targets.reshape(-1) >= 0.5
    n_pos = int(np.sum(gold))
    if flat_l.size == 0 or n_pos == 0:
        return {"delta_b": 0.0, "pre_f1": 0.0, "post_f1": 0.0, "pre_prec": 0.0, "post_prec": 0.0}

    def eval_offset(db: float) -> Tuple[float, float, float, float]:
        shifted = flat_l + db
        pred = shifted >= 0.0
        tp = int(np.sum(pred & gold))
        fp = int(np.sum(pred & ~gold))
        fn = int(np.sum(~pred & gold))
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
        nll = float(np.mean(np.logaddexp(0.0, np.clip(shifted, -40.0, 40.0)) - gold * shifted))
        return prec, rec, f1, nll

    pre_prec, pre_rec, pre_f1, pre_nll = eval_offset(0.0)

    grid = np.unique(np.concatenate([np.linspace(-bound, bound, 241), np.array([0.0])]))
    records = [(float(db), *eval_offset(float(db))) for db in grid]

    # Accept a non-zero bias shift ONLY if it achieves >= min_precision
    # (never flooding SpliceGraph with low-precision false spikes)
    # and does not degrade Val F1.0. When pre_prec > 0 is below min_precision, also
    # allow negative-only shifts that strictly improve both precision and F1.0.
    prec_floor = float(min_precision)
    valid = [
        r for r in records
        if r[3] >= pre_f1 - 1e-9 and r[1] >= prec_floor - 1e-9
    ]
    if not valid:
        valid = [r for r in records if r[1] >= prec_floor - 1e-9]
    if not valid and pre_prec > 0.0:
        valid = [
            r for r in records
            if r[0] <= 0.0 and r[3] >= pre_f1 - 1e-9 and r[1] >= pre_prec - 1e-9
        ]
    if not valid:
        valid = [(0.0, pre_prec, pre_rec, pre_f1, pre_nll)]

    def f10(r: Tuple[float, float, float, float, float]) -> float:
        p, rec = r[1], r[2]
        return (2.0 * p * rec) / max(1e-12, p + rec)

    chosen = max(
        valid,
        key=lambda r: (round(r[3], 6), round(f10(r), 6), round(r[1], 6), -abs(r[0]), -r[4]),
    )

    return {
        "delta_b": float(chosen[0]),
        "pre_f1": float(pre_f1),
        "post_f1": float(chosen[3]),
        "pre_prec": float(pre_prec),
        "post_prec": float(chosen[1]),
        "post_rec": float(chosen[2]),
    }


def _fit_tolerance_peak_head_bias_val(
    logits: np.ndarray,
    targets: np.ndarray,
    *,
    nms_radius: int,
    match_tol: int,
    bound: float,
    min_precision: float = 0.45,
    min_recall: float = 0.30,
) -> Dict[str, float]:
    """Tolerance-aware NMS peak-F1 calibration over scalar bias shifts in `[-bound, +bound]`.

    Uses exact greedy-NMS shift invariance: extracts candidate local maxima >= `-bound`
    once per window, then sweeps bias offsets and evaluates 1-to-1 greedy peak matching
    within `±match_tol` subject to precision and recall floors.
    """
    l_arr = np.asarray(logits, dtype=np.float64)
    t_arr = np.asarray(targets, dtype=np.float64)
    if l_arr.ndim == 1:
        l_arr = l_arr[None, :]
        t_arr = t_arr[None, :]
    n_win = int(l_arr.shape[0])
    if n_win == 0 or int(l_arr.shape[1]) == 0:
        return {
            "delta_b": 0.0,
            "pre_f1": 0.0,
            "post_f1": 0.0,
            "pre_prec": 0.0,
            "post_prec": 0.0,
            "pre_rec": 0.0,
            "post_rec": 0.0,
            "nms_radius": float(nms_radius),
            "match_tol": float(match_tol),
            "bound": float(bound),
        }

    gold_per_win: List[List[int]] = []
    cand_per_win: List[List[Tuple[int, float]]] = []
    total_gold = 0
    for w in range(n_win):
        g_pks = [
            pos
            for pos, _ in extract_nms_peaks_1d(t_arr[w], min_score=0.5, nms_radius=nms_radius)
        ]
        c_pks = extract_nms_peaks_1d(l_arr[w], min_score=-float(bound), nms_radius=nms_radius)
        gold_per_win.append(g_pks)
        cand_per_win.append(c_pks)
        total_gold += len(g_pks)

    if total_gold == 0:
        return {
            "delta_b": 0.0,
            "pre_f1": 0.0,
            "post_f1": 0.0,
            "pre_prec": 0.0,
            "post_prec": 0.0,
            "pre_rec": 0.0,
            "post_rec": 0.0,
            "nms_radius": float(nms_radius),
            "match_tol": float(match_tol),
            "bound": float(bound),
        }

    def eval_offset(db: float) -> Tuple[float, float, float]:
        tp = fp = fn = 0
        thr = -db
        for w in range(n_win):
            cands = cand_per_win[w]
            if cands:
                active = [(pos, sc + db) for pos, sc in cands if sc >= thr]
            else:
                active = []
            a, b_fp, c_fn = match_peaks_1to1(active, gold_per_win[w], match_tol=match_tol)
            tp += a
            fp += b_fp
            fn += c_fn
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
        return prec, rec, f1

    pre_prec, pre_rec, pre_f1 = eval_offset(0.0)
    grid = np.unique(np.concatenate([np.linspace(-bound, bound, 161), np.array([0.0])]))
    records = [(float(db), *eval_offset(float(db))) for db in grid]

    p_floor = float(min_precision) - 1e-9
    r_floor = float(min_recall) - 1e-9

    valid = [r for r in records if r[3] >= pre_f1 - 1e-9 and r[1] >= p_floor and r[2] >= r_floor]
    if not valid:
        valid = [r for r in records if r[1] >= p_floor and r[2] >= r_floor]
    if not valid:
        valid = [r for r in records if r[3] >= pre_f1 - 1e-9 and r[1] >= p_floor]
    if not valid:
        valid = [r for r in records if r[1] >= p_floor and (r[3] > 0.0 or pre_f1 == 0.0)]
    if not valid and pre_prec > 0.0:
        valid = [
            r
            for r in records
            if r[0] <= 0.0 and r[3] >= pre_f1 - 1e-9 and r[1] >= pre_prec - 1e-9
        ]
    if not valid:
        valid = [(0.0, pre_prec, pre_rec, pre_f1)]

    chosen = max(
        valid,
        key=lambda r: (round(r[3], 6), round(r[1], 6), round(r[2], 6), -abs(r[0])),
    )
    return {
        "delta_b": float(chosen[0]),
        "pre_f1": float(pre_f1),
        "post_f1": float(chosen[3]),
        "pre_prec": float(pre_prec),
        "post_prec": float(chosen[1]),
        "pre_rec": float(pre_rec),
        "post_rec": float(chosen[2]),
        "nms_radius": float(nms_radius),
        "match_tol": float(match_tol),
        "bound": float(bound),
    }


def calibrate_boundary_biases_val(
    bnet: BoundaryNet,
    val_c_loader: DataLoader,
    val_f_loader: Optional[DataLoader],
    device: torch.device,
) -> Dict[str, Dict[str, float]]:
    """Fit and fold Val (chr8, chr12) tolerance-aware NMS peak-F1 biases into BoundaryNet heads."""
    bnet.eval()
    c_tss_l, c_tes_l, c_ttz_l, c_spl_l = [], [], [], []
    c_tss_t, c_tes_t, c_ttz_t, c_spl_t = [], [], [], []

    with torch.no_grad():
        for bx, btss, btes, bttz, bspl, _bstate, _bnasc, *_rest in val_c_loader:
            ltss, ltes, lttz, lspl, _ = bnet.forward_coarse_logits(bx.to(device))
            c_tss_l.append(ltss.cpu().numpy())
            c_tes_l.append(ltes.cpu().numpy())
            c_ttz_l.append(lttz.cpu().numpy())
            c_spl_l.append(lspl.cpu().numpy())
            c_tss_t.append(btss.numpy())
            c_tes_t.append(btes.numpy())
            c_ttz_t.append(bttz.numpy())
            c_spl_t.append(bspl.numpy())

    stats: Dict[str, Dict[str, float]] = {}
    if c_tss_l:
        for name, head, ls, ts, min_p, min_r, h_bound in (
            ("coarse.head_tss", bnet.coarse.head_tss, c_tss_l, c_tss_t, 0.45, 0.52, 0.35),
            ("coarse.head_tes", bnet.coarse.head_tes, c_tes_l, c_tes_t, 0.45, 0.30, 0.50),
            ("coarse.head_ttz", bnet.coarse.head_ttz, c_ttz_l, c_ttz_t, 0.45, 0.25, 0.50),
            ("coarse.head_split", bnet.coarse.head_split, c_spl_l, c_spl_t, 0.50, 0.78, 0.35),
        ):
            res = _fit_tolerance_peak_head_bias_val(
                np.concatenate(ls, axis=0),
                np.concatenate(ts, axis=0),
                nms_radius=2,
                match_tol=2,
                bound=h_bound,
                min_precision=min_p,
                min_recall=min_r,
            )
            with torch.no_grad():
                head.bias[0] += float(res["delta_b"])
            stats[name] = res

    if val_f_loader is not None and len(val_f_loader) > 0:
        coarse_x_arr = getattr(val_c_loader.dataset, "x_arr", None)
        f_tss_l, f_tes_l, f_spl_l = [], [], []
        f_tss_t, f_tes_t, f_spl_t = [], [], []
        with torch.no_grad():
            for batch in val_f_loader:
                fx, ftss, ftes, fspl = batch[0], batch[1], batch[2], batch[3]
                if len(batch) >= 6:
                    c_ctx = extract_live_coarse_ctx(
                        bnet, coarse_x_arr, batch[4], batch[5], device
                    )
                else:
                    c_ctx = None
                fltss, fltes, flspl = bnet.forward_fine(fx.to(device), coarse_ctx=c_ctx)
                f_tss_l.append(fltss.cpu().numpy())
                f_tes_l.append(fltes.cpu().numpy())
                f_spl_l.append(flspl.cpu().numpy())
                f_tss_t.append(ftss.numpy())
                f_tes_t.append(ftes.numpy())
                f_spl_t.append(fspl.numpy())
        for idx, (name, ls, ts, min_p, min_r, f_bound) in enumerate(
            (
                ("fine.head[tss]", f_tss_l, f_tss_t, 0.45, 0.35, 0.60),
                ("fine.head[tes]", f_tes_l, f_tes_t, 0.45, 0.35, 0.60),
                ("fine.head[split]", f_spl_l, f_spl_t, 0.50, 0.78, 0.35),
            )
        ):
            res = _fit_tolerance_peak_head_bias_val(
                np.concatenate(ls, axis=0),
                np.concatenate(ts, axis=0),
                nms_radius=25,
                match_tol=15,
                bound=f_bound,
                min_precision=min_p,
                min_recall=min_r,
            )
            with torch.no_grad():
                bnet.fine.head.bias[idx] += float(res["delta_b"])
            stats[name] = res

    return stats


def check_fp16_parity(
    bnet: Optional[BoundaryNet] = None,
    pnet: Optional[PathScorerNet] = None,
    boundary_bin: Optional[Path] = None,
    scorer_bin: Optional[Path] = None,
) -> Dict[str, float]:
    """Verify CFLW fp16 reload matches eval_fp16_parity_mode bit-for-bit (< 1e-5)."""
    rng = np.random.default_rng(20261218)
    cx = torch.from_numpy(
        rng.normal(0.0, 1.0, size=(2, NUM_BOUNDARY_CHANNELS, 128)).astype(np.float32)
    )
    fx = torch.from_numpy(
        rng.normal(0.0, 1.0, size=(2, NUM_BOUNDARY_CHANNELS, FINE_WINDOW_LEN)).astype(np.float32)
    )
    tok = torch.from_numpy(rng.uniform(-0.5, 2.0, size=(2, 5, 12)).astype(np.float32))
    gf = torch.from_numpy(rng.uniform(-0.5, 2.0, size=(2, PATH_GLOBAL_DIM)).astype(np.float32))
    tok_loc = torch.from_numpy(rng.uniform(-0.5, 2.0, size=(2, 4, 5, 12)).astype(np.float32))
    gf_loc = torch.from_numpy(rng.uniform(-0.5, 2.0, size=(2, 4, PATH_GLOBAL_DIM)).astype(np.float32))
    lmask = torch.tensor([[True, True, True, False], [True, True, False, False]], dtype=torch.bool)

    results: Dict[str, float] = {}

    if bnet is not None and boundary_bin is not None:
        b_fp16_ref = eval_fp16_parity_mode(bnet)
        b_loaded = BoundaryNet()
        b_loaded.load_state_dict(load_cflw_fp16(boundary_bin), strict=True)
        b_loaded.eval()
        with torch.no_grad():
            bc_ref = b_fp16_ref.forward_coarse_with_fused(cx)
            bc_cflw = b_loaded.forward_coarse_with_fused(cx)
            max_b_roundtrip = max(
                float(torch.max(torch.abs(a - b)).item()) for a, b in zip(bc_ref, bc_cflw)
            )

            ctx_ref = bc_ref[5][:, :, 64]
            ctx_cflw = bc_cflw[5][:, :, 64]
            bf_none_ref = b_fp16_ref.forward_fine(fx, coarse_ctx=None)
            bf_none_cflw = b_loaded.forward_fine(fx, coarse_ctx=None)
            bf_ctx_ref = b_fp16_ref.forward_fine(fx, coarse_ctx=ctx_ref)
            bf_ctx_cflw = b_loaded.forward_fine(fx, coarse_ctx=ctx_cflw)
            max_bf_roundtrip = max(
                max(float(torch.max(torch.abs(a - b)).item()) for a, b in zip(bf_none_ref, bf_none_cflw)),
                max(float(torch.max(torch.abs(a - b)).item()) for a, b in zip(bf_ctx_ref, bf_ctx_cflw)),
            )

            bnet.eval()
            bc_32 = bnet.forward_coarse(cx)
            bc_cflw_p = b_loaded.forward_coarse(cx)
            max_b_fp32_vs_fp16 = max(
                float(torch.max(torch.abs(a - b)).item()) for a, b in zip(bc_32, bc_cflw_p)
            )

        assert max_b_roundtrip < 1e-5, f"BoundaryNet CFLW roundtrip mismatch: {max_b_roundtrip}"
        assert max_bf_roundtrip < 1e-5, f"BoundaryNet fine CFLW roundtrip mismatch: {max_bf_roundtrip}"
        results["boundary_coarse_cflw_roundtrip_max_abs"] = max_b_roundtrip
        results["boundary_fine_cflw_roundtrip_max_abs"] = max_bf_roundtrip
        results["boundary_fp32_vs_fp16_max_abs"] = max_b_fp32_vs_fp16

    if pnet is not None and scorer_bin is not None:
        p_fp16_ref = eval_fp16_parity_mode(pnet)
        p_sd = load_cflw_fp16(scorer_bin)
        p_loaded = PathScorerNet.from_state_dict_config(p_sd)
        p_loaded.load_state_dict(p_sd, strict=True)
        p_loaded.eval()

        p_gdim = p_loaded.global_dim
        gf = torch.from_numpy(rng.uniform(-0.5, 2.0, size=(2, p_gdim)).astype(np.float32))
        gf_loc = torch.from_numpy(rng.uniform(-0.5, 2.0, size=(2, 4, p_gdim)).astype(np.float32))

        # Mixed K=1 (se_head) + K=5 (head) locus parity check with pairwise structural relations
        tmask_mix = torch.zeros((2, 4, 5), dtype=torch.bool)
        tmask_mix[:, 0:2, :1] = True
        tmask_mix[:, 2:4, :5] = True
        gf_mix = gf_loc.clone()
        gf_mix[:, 0:2, 19] = 1.0
        gf_mix[:, 2:4, 19] = 0.0
        tok_se = tok[:, :1, :].clone()
        gf_se = gf.clone()
        gf_se[:, 19] = 1.0
        pr_np = rng.uniform(-1.0, 1.0, size=(2, 4, 4, PAIR_REL_DIM)).astype(np.float32)
        for bi in range(2):
            for mi in range(4):
                pr_np[bi, mi, mi, :] = [1.0, 0.0, 0.0, 0.0]
        pair_rel_loc = torch.from_numpy(pr_np)

        with torch.no_grad():
            pr_ref, ps_ref = p_fp16_ref(tok, gf)
            pr_cflw, ps_cflw = p_loaded(tok, gf)
            pr_se_ref, ps_se_ref = p_fp16_ref(tok_se, gf_se)
            pr_se_cflw, ps_se_cflw = p_loaded(tok_se, gf_se)
            prl_ref, psl_ref = p_fp16_ref(
                tok_loc, gf_loc, token_mask=tmask_mix, locus_mask=lmask, pair_rel=pair_rel_loc
            )
            prl_cflw, psl_cflw = p_loaded(
                tok_loc, gf_loc, token_mask=tmask_mix, locus_mask=lmask, pair_rel=pair_rel_loc
            )
            prm_ref, psm_ref = p_fp16_ref(
                tok_loc, gf_mix, token_mask=tmask_mix, locus_mask=lmask, pair_rel=pair_rel_loc
            )
            prm_cflw, psm_cflw = p_loaded(
                tok_loc, gf_mix, token_mask=tmask_mix, locus_mask=lmask, pair_rel=pair_rel_loc
            )
            max_p_roundtrip = max(
                float(torch.max(torch.abs(pr_ref - pr_cflw)).item()),
                float(torch.max(torch.abs(ps_ref - ps_cflw)).item()),
                float(torch.max(torch.abs(pr_se_ref - pr_se_cflw)).item()),
                float(torch.max(torch.abs(ps_se_ref - ps_se_cflw)).item()),
                float(torch.max(torch.abs(prl_ref - prl_cflw)).item()),
                float(torch.max(torch.abs(psl_ref - psl_cflw)).item()),
                float(torch.max(torch.abs(prm_ref - prm_cflw)).item()),
                float(torch.max(torch.abs(psm_ref - psm_cflw)).item()),
            )
            pnet.eval()
            pr_32, ps_32 = pnet(
                tok_loc, gf_mix, token_mask=tmask_mix, locus_mask=lmask, pair_rel=pair_rel_loc
            )
            max_p_fp32_vs_fp16 = max(
                float(torch.max(torch.abs(pr_32 - prm_cflw)).item()),
                float(torch.max(torch.abs(ps_32 - psm_cflw)).item()),
            )
        assert max_p_roundtrip < 1e-5, f"PathScorerNet CFLW roundtrip mismatch: {max_p_roundtrip}"
        results["scorer_cflw_roundtrip_max_abs"] = max_p_roundtrip
        results["scorer_fp32_vs_fp16_max_abs"] = max_p_fp32_vs_fp16

    return results


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Calibrate T* & logit biases on Val (chr8, chr12), export CFLW v1 weights, and write calib_report.json.")
    parser.add_argument("--shard-dir", type=Path, required=True)
    parser.add_argument("--boundary-ckpt", type=Path, default=None)
    parser.add_argument("--scorer-ckpt", type=Path, default=None)
    parser.add_argument("--boundary-out", type=Path, default=Path("weights/boundary_net.bin"))
    parser.add_argument("--scorer-out", type=Path, default=Path("weights/path_scorer_net.bin"))
    parser.add_argument("--out-report", type=Path, default=Path("training/calib_report.json"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--fit-bias",
        action="store_true",
        help="Also fit scalar delta_b alongside T* on Val NLL (default: False, optimize pure T* only)",
    )
    parser.add_argument(
        "--fit-se-bias-only",
        action="store_true",
        help="Fit scalar delta_b ONLY on se_head alongside se_T*, keeping multi-exon head delta_b = 0.0",
    )
    parser.add_argument(
        "--align-se-pooled-aucpr",
        action="store_true",
        help="After fitting (se_T*, se_delta_b), search a bounded scaled-logit shift on Val (chr8, chr12) maximizing pooled ME+SE AUC-PR (subject to se_nll +0.0015 guard)",
    )
    parser.add_argument(
        "--fit-me-f1-bias",
        action="store_true",
        help="After fitting multi-exon T* on Val NLL, fold a Val-F1-maximizing scalar delta_b into head.bias subject to --min-me-precision",
    )
    parser.add_argument(
        "--min-me-precision",
        type=float,
        default=0.78,
        help="Minimum multi-exon precision floor during Val F1 bias selection (default: 0.78)",
    )
    parser.add_argument(
        "--min-se-precision",
        type=float,
        default=0.25,
        help="Minimum SE precision floor during Val SE_MIN_TAU sweep (default: 0.25)",
    )
    args = parser.parse_args(argv)

    if args.boundary_ckpt is None and args.scorer_ckpt is None:
        parser.error("At least one of --boundary-ckpt or --scorer-ckpt must be provided")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bnet_cpu: Optional[BoundaryNet] = None
    pnet_cpu: Optional[PathScorerNet] = None
    report_weights: Dict[str, Any] = {}
    report: Dict[str, Any] = {
        "val_chroms": sorted(VAL_CHROMS),
        "weights": report_weights,
    }
    summary_parts: List[str] = []

    if args.scorer_ckpt is not None:
        p_ckpt = torch.load(args.scorer_ckpt, map_location="cpu", weights_only=True)
        p_state = p_ckpt["model_state"] if isinstance(p_ckpt, dict) and "model_state" in p_ckpt else p_ckpt
        pnet = PathScorerNet.from_state_dict_config(p_state)
        pnet.load_state_dict(p_state, strict=True)
        pnet.eval()

        val_s_shards = sorted(args.shard_dir.glob("scorer_val_*.npz"))
        if not val_s_shards:
            raise FileNotFoundError(f"Expected scorer_val_*.npz in {args.shard_dir}")
        val_scorer = ScorerShardDataset(val_s_shards, "val")
        val_s_sampler = LocusBatchSampler(
            val_scorer.locus_groups,
            sample_num_exons=val_scorer.sample_num_exons,
            batch_loci=24,
            shuffle=False,
        )
        val_s_loader = DataLoader(val_scorer, batch_sampler=val_s_sampler, collate_fn=collate_locus_batch)

        # Calibrate temperatures strictly in eval_fp16_parity_mode on chr8, chr12 Val
        pnet_fp16_ref = eval_fp16_parity_mode(pnet).to(device)
        raw_v, bgr_v, y_v, is_se_v, sw_v = collect_val_logits(
            pnet_fp16_ref, val_s_loader, device, return_strata=True
        )
        valid_v = sw_v > 0.0
        multi_v = valid_v & (~is_se_v)
        se_v = valid_v & is_se_v

        uncalib_metrics = scorer_val_metrics(raw_v[valid_v], bgr_v[valid_v], y_v[valid_v], 1.0, 0.0)

        fit_multi_bias = bool(args.fit_bias and not args.fit_se_bias_only)
        fit_se_bias = bool(args.fit_bias or args.fit_se_bias_only)
        delta_b_multi = 0.0
        delta_b_se = 0.0
        fit_mask_multi = multi_v if (np.any(multi_v) and len(np.unique(y_v[multi_v] >= 0.5)) >= 2) else valid_v
        if fit_multi_bias:
            t_star, delta_b_multi, _ = fit_scorer_temp_and_bias_val(
                raw_v[fit_mask_multi], bgr_v[fit_mask_multi], y_v[fit_mask_multi]
            )
            with torch.no_grad():
                if pnet.comp_head is not None:
                    pnet.comp_head.post_bias[0] += float(delta_b_multi)
                else:
                    pnet.head.bias[0] += float(delta_b_multi)
                pnet.temperature.fill_(t_star)
        else:
            t_star, _ = fit_temperature_val(
                raw_v[fit_mask_multi], bgr_v[fit_mask_multi], y_v[fit_mask_multi]
            )
            if args.fit_me_f1_bias:
                scaled_me = (
                    raw_v[fit_mask_multi] / max(MIN_TEMPERATURE, float(t_star))
                    - np.log(np.maximum(1.0, bgr_v[fit_mask_multi]))
                )
                me_bias_info = _fit_single_head_bias_val(
                    scaled_me,
                    y_v[fit_mask_multi],
                    min_precision=float(args.min_me_precision),
                    bound=1.5,
                )
                delta_b_multi = float(me_bias_info["delta_b"]) * float(t_star)
            with torch.no_grad():
                if delta_b_multi != 0.0:
                    if pnet.comp_head is not None:
                        pnet.comp_head.post_bias[0] += float(delta_b_multi)
                    else:
                        pnet.head.bias[0] += float(delta_b_multi)
                pnet.temperature.fill_(t_star)

        se_t_star = t_star
        se_pooled_align_shift = 0.0
        if pnet.use_se_head and pnet.se_head is not None and pnet.se_temperature is not None:
            if np.any(se_v) and len(np.unique(y_v[se_v] >= 0.5)) >= 2:
                if fit_se_bias:
                    se_t_star, delta_b_se, _ = fit_scorer_temp_and_bias_val(
                        raw_v[se_v], bgr_v[se_v], y_v[se_v]
                    )
                else:
                    se_t_star, _ = fit_temperature_val(raw_v[se_v], bgr_v[se_v], y_v[se_v])

                if args.align_se_pooled_aucpr and np.any(multi_v):
                    bg_m = np.log(np.maximum(1.0, bgr_v[multi_v]))
                    bg_s = np.log(np.maximum(1.0, bgr_v[se_v]))
                    adj_m = (raw_v[multi_v] + float(delta_b_multi)) / max(MIN_TEMPERATURE, float(t_star)) - bg_m
                    p_m = 1.0 / (1.0 + np.exp(-np.clip(adj_m, -40.0, 40.0)))
                    adj_s0 = (raw_v[se_v] + float(delta_b_se)) / max(MIN_TEMPERATURE, float(se_t_star)) - bg_s
                    base_se_nll = float(np.mean(np.logaddexp(0.0, np.clip(adj_s0, -40.0, 40.0)) - y_v[se_v] * adj_s0))
                    y_pool = (np.concatenate([y_v[multi_v], y_v[se_v]]) >= 0.5).astype(int)
                    best_d = 0.0
                    best_auc = float(average_precision_score(
                        y_pool, np.concatenate([p_m, 1.0 / (1.0 + np.exp(-np.clip(adj_s0, -40.0, 40.0)))])
                    ))
                    for d_cand in np.linspace(-0.4, 0.6, 41):
                        adj_sd = adj_s0 + float(d_cand)
                        nll_sd = float(np.mean(np.logaddexp(0.0, np.clip(adj_sd, -40.0, 40.0)) - y_v[se_v] * adj_sd))
                        if nll_sd > base_se_nll + 0.0015:
                            continue
                        p_sd = 1.0 / (1.0 + np.exp(-np.clip(adj_sd, -40.0, 40.0)))
                        auc_sd = float(average_precision_score(y_pool, np.concatenate([p_m, p_sd])))
                        if auc_sd > best_auc + 1e-7:
                            best_auc = auc_sd
                            best_d = float(d_cand)
                    se_pooled_align_shift = best_d
                    delta_b_se += se_pooled_align_shift * float(se_t_star)

                with torch.no_grad():
                    if delta_b_se != 0.0:
                        if pnet.se_comp_head is not None:
                            pnet.se_comp_head.post_bias[0] += float(delta_b_se)
                        else:
                            pnet.se_head.out.bias[0] += float(delta_b_se)
                    pnet.se_temperature.fill_(se_t_star)
            else:
                with torch.no_grad():
                    pnet.se_temperature.fill_(se_t_star)

        pnet_cpu = pnet.to("cpu")
        p_cnt, p_bytes = save_cflw_fp16(pnet_cpu.state_dict(), args.scorer_out)
        verify_cflw_fp16(args.scorer_out, {k: tuple(v.shape) for k, v in pnet_cpu.state_dict().items()})

        p_sd = load_cflw_fp16(args.scorer_out)
        p_fp16 = PathScorerNet.from_state_dict_config(p_sd)
        p_fp16.load_state_dict(p_sd, strict=True)
        p_fp16.to(device).eval()

        p_parity_ref = eval_fp16_parity_mode(pnet_cpu).to(device)
        raw_ref_post, _, _, _, _ = collect_val_logits(p_parity_ref, val_s_loader, device, return_strata=True)
        raw_q, bgr_q, y_q, is_se_q, sw_q = collect_val_logits(
            p_fp16, val_s_loader, device, return_strata=True
        )
        val_parity_max_diff = (
            float(np.max(np.abs(raw_ref_post - raw_q))) if raw_q.size > 0 else 0.0
        )
        assert val_parity_max_diff < 1e-3, f"Val fp16 parity mismatch: {val_parity_max_diff}"

        valid_q = sw_q > 0.0
        multi_q = valid_q & (~is_se_q)
        se_q = valid_q & is_se_q
        t_eff = float(p_fp16.temperature.item())
        se_t_eff = (
            float(p_fp16.se_temperature.item())
            if (p_fp16.use_se_head and p_fp16.se_temperature is not None)
            else t_eff
        )
        temps_valid = np.where(is_se_q[valid_q], se_t_eff, t_eff)
        calib_fp16_metrics = scorer_val_metrics(
            raw_q[valid_q], bgr_q[valid_q], y_q[valid_q], temps_valid, 0.0
        )
        calib_fp16_metrics["temperature"] = t_eff
        calib_fp16_metrics["se_temperature"] = se_t_eff
        calib_fp16_metrics["folded_delta_b"] = float(delta_b_multi)
        calib_fp16_metrics["folded_se_delta_b"] = float(delta_b_se)
        calib_fp16_metrics["se_pooled_align_shift"] = float(se_pooled_align_shift)
        calib_fp16_metrics["val_fp16_parity_max_abs"] = val_parity_max_diff

        multi_fp16_metrics = scorer_val_metrics(
            raw_q[multi_q], bgr_q[multi_q], y_q[multi_q], t_eff, 0.0
        )
        se_fp16_metrics = scorer_val_metrics(
            raw_q[se_q], bgr_q[se_q], y_q[se_q], se_t_eff, 0.0
        )
        if np.any(se_q):
            adj_se = raw_q[se_q] / max(MIN_TEMPERATURE, se_t_eff) - np.log(np.maximum(1.0, bgr_q[se_q]))
            probs_se = 1.0 / (1.0 + np.exp(-np.clip(adj_se, -40.0, 40.0)))
            se_tau_sweep = sweep_se_min_tau_val(
                probs_se, y_q[se_q], min_se_precision=args.min_se_precision
            )
        else:
            se_tau_sweep = sweep_se_min_tau_val(
                np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64), min_se_precision=args.min_se_precision
            )

        if np.any(multi_q):
            adj_multi = raw_q[multi_q] / max(MIN_TEMPERATURE, t_eff) - np.log(
                np.maximum(1.0, bgr_q[multi_q])
            )
            probs_multi = 1.0 / (1.0 + np.exp(-np.clip(adj_multi, -40.0, 40.0)))
            bayes_alpha_sweep = sweep_bayes_ef1_alpha_val(probs_multi, y_q[multi_q])
        else:
            bayes_alpha_sweep = sweep_bayes_ef1_alpha_val(
                np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
            )

        report_weights["path_scorer_net"] = {"path": str(args.scorer_out), "tensors": p_cnt, "bytes": p_bytes}
        report["scorer_val_uncalibrated_T1"] = uncalib_metrics
        report["scorer_val_calibrated_fp16"] = calib_fp16_metrics
        report["scorer_val_multi_calibrated_fp16"] = multi_fp16_metrics
        report["scorer_val_se_calibrated_fp16"] = se_fp16_metrics
        report["se_min_tau_sweep"] = se_tau_sweep
        report["bayes_ef1_alpha_sweep"] = bayes_alpha_sweep
        summary_parts.append(
            f"T*={t_eff:.4f} se_T*={se_t_eff:.4f} delta_b={delta_b_multi:+.4f} se_delta_b={delta_b_se:+.4f} "
            f"val_nll={calib_fp16_metrics['nll']:.4f} ece10={calib_fp16_metrics['ece_10']:.4f} "
            f"val_f1={calib_fp16_metrics['val_f1_at_0_5']:.4f} "
            f"alpha*={bayes_alpha_sweep['best_alpha']:.2f}(tau={bayes_alpha_sweep['best_tau']:.3f},me_f1={bayes_alpha_sweep['best_f1']:.4f}) "
            f"SE_MIN_TAU={se_tau_sweep['best_se_min_tau']:.2f}(se_f1={se_tau_sweep['best_se_f1']:.4f},se_pr={se_tau_sweep['best_se_pr']:.4f})"
        )

    if args.boundary_ckpt is not None:
        bnet = BoundaryNet()
        b_ckpt = torch.load(args.boundary_ckpt, map_location="cpu", weights_only=True)
        b_state = b_ckpt["model_state"] if isinstance(b_ckpt, dict) and "model_state" in b_ckpt else b_ckpt
        bnet.load_state_dict(b_state, strict=True)
        bnet.to(device).eval()

        val_b_shards = sorted(args.shard_dir.glob("boundary_val_*.npz"))
        if not val_b_shards:
            raise FileNotFoundError(f"Expected boundary_val_*.npz in {args.shard_dir}")
        val_coarse = BoundaryCoarseDataset(val_b_shards, "val")
        val_fine = BoundaryFineDataset(val_b_shards, "val")
        val_c_loader = DataLoader(val_coarse, batch_size=args.batch_size, shuffle=False)
        val_f_loader = DataLoader(val_fine, batch_size=args.batch_size, shuffle=False) if len(val_fine) > 0 else None

        b_uncalib = evaluate_boundary(bnet, val_c_loader, val_f_loader, device)
        boundary_bias_cal = calibrate_boundary_biases_val(bnet, val_c_loader, val_f_loader, device)

        bnet_cpu = bnet.to("cpu")
        b_cnt, b_bytes = save_cflw_fp16(bnet_cpu.state_dict(), args.boundary_out)
        verify_cflw_fp16(args.boundary_out, {k: tuple(v.shape) for k, v in bnet_cpu.state_dict().items()})

        b_fp16 = BoundaryNet()
        b_fp16.load_state_dict(load_cflw_fp16(args.boundary_out), strict=True)
        b_fp16.to(device).eval()
        b_metrics = evaluate_boundary(b_fp16, val_c_loader, val_f_loader, device)

        report_weights["boundary_net"] = {"path": str(args.boundary_out), "tensors": b_cnt, "bytes": b_bytes}
        report["boundary_val_uncalibrated"] = b_uncalib
        report["boundary_head_bias_calibration"] = boundary_bias_cal
        report["boundary_val_fp16"] = b_metrics
        summary_parts.append(
            f"boundary_f1={b_metrics['val_peak_f1']:.4f} (pre={b_uncalib['val_peak_f1']:.4f})"
        )

    parity = check_fp16_parity(
        bnet=bnet_cpu,
        pnet=pnet_cpu,
        boundary_bin=args.boundary_out if bnet_cpu is not None else None,
        scorer_bin=args.scorer_out if pnet_cpu is not None else None,
    )
    report["parity"] = parity

    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[calibrate_and_export] {' '.join(summary_parts)} -> {args.out_report}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
