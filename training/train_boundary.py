#!/usr/bin/env python3
"""PyTorch training script for BoundaryNet (24-ch coarse 10bp + fine 1bp with FiLM).

Strict anti-leakage: trains strictly on TRAIN_CHROMS and early-stops strictly on VAL_CHROMS (chr8, chr12).
Emits newline-delimited flushed logs (flush=True) after step 1, every 30s, and every epoch.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from training.features import (
    FINE_WINDOW_LEN,
    NUM_BOUNDARY_CHANNELS,
    TRAIN_CHROMS,
    VAL_CHROMS,
    assert_not_test_chrom,
)
from training.models import BoundaryNet
from training.weight_io import load_cflw_fp16


class BoundaryCoarseDataset(Dataset):
    def __init__(
        self,
        shard_paths: Sequence[Path],
        split: str,
        *,
        unmask_weak_nasc_thresh: float = 3.0,
    ) -> None:
        self.x: List[np.ndarray] = []
        self.tss: List[np.ndarray] = []
        self.tes: List[np.ndarray] = []
        self.ttz: List[np.ndarray] = []
        self.split_lbl: List[np.ndarray] = []
        self.state: List[np.ndarray] = []
        self.state_mask: List[np.ndarray] = []
        self.has_nasc: List[np.ndarray] = []
        self.restored_state0_bins: int = 0
        self.total_nasc_state0_bins: int = 0
        self.prev_masked_nasc_state0_bins: int = 0

        allowed = TRAIN_CHROMS if split == "train" else VAL_CHROMS
        rna_x0_thresh = math.log1p(0.5)
        for p in shard_paths:
            with np.load(p, allow_pickle=False) as d:
                if "coarse_x" not in d:
                    continue
                chroms = d["coarse_chroms"]
                for ch in chroms:
                    nc = assert_not_test_chrom(str(ch), f"train_boundary:{split}:{p.name}")
                    if nc not in allowed:
                        raise AssertionError(f"Chrom {nc} not allowed in {split} shard {p.name}")
                cx = d["coarse_x"].astype(np.float32)
                st = d["coarse_state"].astype(np.int64)
                hn = d["coarse_has_nascent"].astype(np.float32)
                if "coarse_state_mask" in d:
                    sm = d["coarse_state_mask"].astype(np.float32)
                else:
                    sm = np.ones_like(st, dtype=np.float32)

                nasc_st0 = (hn[:, None] > 0.5) & (st == 0)
                self.total_nasc_state0_bins += int(nasc_st0.sum())
                self.prev_masked_nasc_state0_bins += int((nasc_st0 & (sm < 0.5)).sum())
                if unmask_weak_nasc_thresh > 0.0 and cx.shape[1] > 9:
                    # Restore State 0 (Background) hard negatives on nascent windows wherever
                    # nascent signal is low/moderate (expm1(x[9]) <= thresh) and there is no
                    # active unannotated RNA (x[0] <= log1p(0.5) and x[7] <= 0.0).
                    restore = (
                        nasc_st0
                        & (sm < 0.5)
                        & (np.expm1(cx[:, 9, :]) <= float(unmask_weak_nasc_thresh))
                        & (cx[:, 0, :] <= rna_x0_thresh)
                        & (cx[:, 7, :] <= 0.0)
                    )
                    n_rest = int(restore.sum())
                    if n_rest > 0:
                        sm[restore] = 1.0
                        self.restored_state0_bins += n_rest

                self.x.append(cx)
                self.tss.append(d["coarse_tss"].astype(np.float32))
                self.tes.append(d["coarse_tes"].astype(np.float32))
                self.ttz.append(d["coarse_ttz"].astype(np.float32))
                self.split_lbl.append(d["coarse_split"].astype(np.float32))
                self.state.append(st)
                self.state_mask.append(sm)
                self.has_nasc.append(hn)

        if self.x:
            self.x_arr = np.concatenate(self.x, axis=0)
            self.tss_arr = np.concatenate(self.tss, axis=0)
            self.tes_arr = np.concatenate(self.tes, axis=0)
            self.ttz_arr = np.concatenate(self.ttz, axis=0)
            self.split_arr = np.concatenate(self.split_lbl, axis=0)
            self.state_arr = np.concatenate(self.state, axis=0)
            self.state_mask_arr = np.concatenate(self.state_mask, axis=0)
            self.has_nasc_arr = np.concatenate(self.has_nasc, axis=0)
        else:
            self.x_arr = np.zeros((0, NUM_BOUNDARY_CHANNELS, 512), dtype=np.float32)
            self.tss_arr = np.zeros((0, 512), dtype=np.float32)
            self.tes_arr = np.zeros((0, 512), dtype=np.float32)
            self.ttz_arr = np.zeros((0, 512), dtype=np.float32)
            self.split_arr = np.zeros((0, 512), dtype=np.float32)
            self.state_arr = np.zeros((0, 512), dtype=np.int64)
            self.state_mask_arr = np.zeros((0, 512), dtype=np.float32)
            self.has_nasc_arr = np.zeros((0,), dtype=np.float32)

    def __len__(self) -> int:
        return int(self.x_arr.shape[0])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, ...]:
        return (
            torch.from_numpy(self.x_arr[idx]),
            torch.from_numpy(self.tss_arr[idx]),
            torch.from_numpy(self.tes_arr[idx]),
            torch.from_numpy(self.ttz_arr[idx]),
            torch.from_numpy(self.split_arr[idx]),
            torch.from_numpy(self.state_arr[idx]),
            torch.tensor(self.has_nasc_arr[idx], dtype=torch.float32),
            torch.from_numpy(self.state_mask_arr[idx]),
        )


class BoundaryFineDataset(Dataset):
    def __init__(self, shard_paths: Sequence[Path], split: str) -> None:
        xs: List[np.ndarray] = []
        tss_l: List[np.ndarray] = []
        tes_l: List[np.ndarray] = []
        spl_l: List[np.ndarray] = []
        pidx_l: List[np.ndarray] = []
        cbin_l: List[np.ndarray] = []

        allowed = TRAIN_CHROMS if split == "train" else VAL_CHROMS
        coarse_offset = 0
        for p in shard_paths:
            with np.load(p, allow_pickle=False) as d:
                n_coarse_in_shard = int(d["coarse_x"].shape[0]) if "coarse_x" in d else 0
                if "fine_x" in d:
                    for ch in d["fine_chroms"]:
                        nc = assert_not_test_chrom(str(ch), f"train_boundary_fine:{split}:{p.name}")
                        if nc not in allowed:
                            raise AssertionError(f"Chrom {nc} not allowed in {split} shard {p.name}")
                    fx = d["fine_x"].astype(np.float32)
                    n_f = int(fx.shape[0])
                    xs.append(fx)
                    tss_l.append(d["fine_tss"].astype(np.float32))
                    tes_l.append(d["fine_tes"].astype(np.float32))
                    spl_l.append(d["fine_split"].astype(np.float32))
                    if "fine_parent_coarse_idx" in d:
                        raw_pidx = d["fine_parent_coarse_idx"].astype(np.int32)
                        shifted = np.where(raw_pidx >= 0, raw_pidx + coarse_offset, -1).astype(np.int32)
                        pidx_l.append(shifted)
                    else:
                        pidx_l.append(np.full((n_f,), -1, dtype=np.int32))
                    if "fine_center_bin" in d:
                        cbin_l.append(d["fine_center_bin"].astype(np.int32))
                    else:
                        cbin_l.append(np.zeros((n_f,), dtype=np.int32))
                coarse_offset += n_coarse_in_shard

        if xs:
            self.x_arr = np.concatenate(xs, axis=0)
            self.tss_arr = np.concatenate(tss_l, axis=0)
            self.tes_arr = np.concatenate(tes_l, axis=0)
            self.split_arr = np.concatenate(spl_l, axis=0)
            self.parent_coarse_idx_arr = np.concatenate(pidx_l, axis=0)
            self.center_bin_arr = np.concatenate(cbin_l, axis=0)
        else:
            self.x_arr = np.zeros((0, NUM_BOUNDARY_CHANNELS, FINE_WINDOW_LEN), dtype=np.float32)
            self.tss_arr = np.zeros((0, FINE_WINDOW_LEN), dtype=np.float32)
            self.tes_arr = np.zeros((0, FINE_WINDOW_LEN), dtype=np.float32)
            self.split_arr = np.zeros((0, FINE_WINDOW_LEN), dtype=np.float32)
            self.parent_coarse_idx_arr = np.zeros((0,), dtype=np.int32)
            self.center_bin_arr = np.zeros((0,), dtype=np.int32)

    def __len__(self) -> int:
        return int(self.x_arr.shape[0])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, ...]:
        return (
            torch.from_numpy(self.x_arr[idx]),
            torch.from_numpy(self.tss_arr[idx]),
            torch.from_numpy(self.tes_arr[idx]),
            torch.from_numpy(self.split_arr[idx]),
            torch.tensor(int(self.parent_coarse_idx_arr[idx]), dtype=torch.int64),
            torch.tensor(int(self.center_bin_arr[idx]), dtype=torch.int64),
        )


def extract_live_coarse_ctx(
    model: BoundaryNet,
    coarse_x_arr: Optional[np.ndarray],
    parent_idx: torch.Tensor,
    center_bin: torch.Tensor,
    device: torch.device,
    *,
    non_blocking: bool = False,
) -> torch.Tensor:
    """Compute live `[B, 64]` coarse FiLM context vectors from parent coarse windows.

    Deduplicates unique parent coarse indices per batch via `torch.unique` and preserves
    end-to-end autograd flow into `model.coarse` and `model.fine.ctx_proj` during training.
    Falls back to zeros for standalone fine windows (`parent_idx < 0`).
    """
    bsz = int(parent_idx.shape[0])
    if coarse_x_arr is None or int(coarse_x_arr.shape[0]) == 0 or bsz == 0:
        return torch.zeros((bsz, 64), dtype=torch.float32, device=device)

    n_coarse = int(coarse_x_arr.shape[0])
    pidx_cpu = parent_idx.detach().cpu()
    cbin_cpu = center_bin.detach().cpu()
    valid_mask_cpu = (pidx_cpu >= 0) & (pidx_cpu < n_coarse)
    if not bool(valid_mask_cpu.any().item()):
        return torch.zeros((bsz, 64), dtype=torch.float32, device=device)

    valid_pidx = pidx_cpu[valid_mask_cpu]
    valid_cbin = cbin_cpu[valid_mask_cpu]
    uniq_pidx, inv_idx = torch.unique(valid_pidx, return_inverse=True)

    parent_cx = torch.from_numpy(coarse_x_arr[uniq_pidx.numpy()]).to(
        device, non_blocking=non_blocking
    )
    _, _, _, _, _, parent_fused = model.forward_coarse_with_fused(parent_cx)

    c_len = int(parent_fused.shape[2])
    inv_dev = inv_idx.to(device, non_blocking=non_blocking)
    cbin_dev = valid_cbin.clamp(0, max(0, c_len - 1)).to(device, non_blocking=non_blocking)
    valid_ctx = parent_fused[inv_dev, :, cbin_dev]

    ctx = parent_fused.new_zeros((bsz, int(parent_fused.shape[1])))
    ctx[valid_mask_cpu.to(device, non_blocking=non_blocking)] = valid_ctx
    return ctx


def focal_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    gamma: float = 1.5,
    pos_weight: float = 6.0,
) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    alpha = 1.0 + (pos_weight - 1.0) * targets
    if gamma > 0.0:
        probs = torch.sigmoid(logits)
        pt = probs * targets + (1.0 - probs) * (1.0 - targets)
        loss = alpha * ((1.0 - pt).clamp(min=1e-6) ** gamma) * bce
    else:
        loss = alpha * bce
    return loss.mean()


def compute_masked_state_loss(
    lstate: torch.Tensor,
    bstate: torch.Tensor,
    bnasc: torch.Tensor,
    bstate_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Cross-entropy over 4 nascent states excluding unannotated expressed bins (mask == 0.0)."""
    ce = F.cross_entropy(lstate, bstate, reduction="none")  # [B, L]
    nasc_w = bnasc[:, None].clamp(min=0.1)
    if bstate_mask is None:
        return (ce * nasc_w).mean()
    mask = bstate_mask.to(dtype=ce.dtype)
    eff_w = nasc_w * mask
    return (ce * eff_w).sum() / mask.sum().clamp(min=1.0)


def soft_dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum(dim=-1)
    denom = probs.sum(dim=-1) + targets.sum(dim=-1)
    dice = (2.0 * inter + eps) / (denom + eps)
    return (1.0 - dice).mean()


def peak_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pos_weight: float = 6.0,
    gamma: float = 1.5,
) -> torch.Tensor:
    return focal_bce_with_logits(
        logits, targets, gamma=gamma, pos_weight=pos_weight
    ) + 0.35 * soft_dice_loss(logits, targets)


def ttz_loss(lttz: torch.Tensor, bttz: torch.Tensor, bnasc: torch.Tensor) -> torch.Tensor:
    base = 0.7 * peak_loss(lttz, bttz, pos_weight=2.0)
    no_nasc = bnasc < 0.5
    if bool(no_nasc.any()):
        # Suppress TTZ false positives on RNA-only windows (no nascent reads) so
        # has_ttz_support_* does not spuriously disable the polyA A-tract penalty.
        l_no = lttz[no_nasc]
        base = (
            base
            + 0.5 * F.binary_cross_entropy_with_logits(l_no, bttz[no_nasc])
            + 0.25 * F.relu(l_no.amax(dim=-1) + 2.0).square().mean()
        )
    return base


def apply_joint_rna_dropout(
    bx: torch.Tensor,
    bnasc: torch.Tensor,
    drop_prob: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Randomly drop RNA channels on active joint (RNA+nascent) coarse windows during training.

    Prevents `BoundaryNet` from over-relying on the 16 RNA channels for nascent `head_state`
    and `head_tss`, restoring strong standalone nascent (`has_rna == 0`) recall and precision.
    Returns `(bx_aug, dropped_mask)` where `dropped_mask` is `[B]` bool.
    """
    bsz = int(bx.shape[0])
    if drop_prob <= 0.0 or bsz == 0 or bx.shape[1] < NUM_BOUNDARY_CHANNELS:
        return bx, torch.zeros((bsz,), dtype=torch.bool, device=bx.device)
    has_rna = bx[:, 13, 0] > 0.5
    has_nasc_sig = (bnasc > 0.5) & (bx[:, 8, :].amax(dim=-1) > 0.2)
    eligible = has_rna & has_nasc_sig
    if not bool(eligible.any().item()):
        return bx, torch.zeros((bsz,), dtype=torch.bool, device=bx.device)
    drop = eligible & (torch.rand((bsz,), device=bx.device) < float(drop_prob))
    if not bool(drop.any().item()):
        return bx, drop
    bx_aug = bx.clone()
    bx_aug[drop, 0:8, :] = 0.0
    bx_aug[drop, 13, :] = 0.0
    bx_aug[drop, 16:24, :] = 0.0
    return bx_aug, drop


def apply_boundary_depth_dropout(
    bx: torch.Tensor,
    drop_prob: float,
    *,
    step_w: int = 20,
) -> torch.Tensor:
    """Physically consistent low-depth thinning augmentation on BoundaryNet 24-ch windows.

    Thins active RNA channels (`0..6`, `16..19`) by log-uniform `f in [0.05, 0.50]` with
    sparse endpoint dropout on weak 5'/3'/splice counts and exact recomputation of
    `ch[20]` (`rna_cov_step_contrast`) in canonical 5'->3' orientation.
    """
    p = max(0.0, float(drop_prob))
    bsz = int(bx.shape[0])
    if p <= 0.0 or bsz == 0 or bx.shape[1] < NUM_BOUNDARY_CHANNELS:
        return bx
    has_rna = bx[:, 13, 0] > 0.5
    drop = has_rna & (torch.rand((bsz,), device=bx.device) < p)
    if not bool(drop.any().item()):
        return bx

    bx_aug = bx.clone()
    sub = bx_aug[drop].float()  # [K, 24, L]
    k_sel, _, length = sub.shape
    log_f = math.log(0.05) + (math.log(0.50) - math.log(0.05)) * torch.rand(
        (k_sel, 1, 1), device=bx.device, dtype=torch.float32
    )
    f = torch.exp(log_f)

    # Coverage channels 0, 1, 2: thin + mild shallow Poisson noise
    cov_raw = torch.expm1(sub[:, 0:3, :].clamp(min=0.0))
    cov_jit = 0.75 + 0.50 * torch.rand_like(cov_raw)
    cov_thin = (cov_raw * f * cov_jit).clamp(min=0.0)
    sub[:, 0:3, :] = torch.log1p(cov_thin)

    # Sparse 5'/3'/donor/acceptor channels (3..6 and 16..19): thin + stochastic zeroing of weak spikes
    for sl in (slice(3, 7), slice(16, 20)):
        ev_raw = torch.expm1(sub[:, sl, :].clamp(min=0.0))
        ev_thin = ev_raw * f
        # Keep probability ramps smoothly with expected count (1 - exp(-2 * ev_thin))
        keep_p = 1.0 - torch.exp(-2.0 * ev_thin.clamp(min=0.0, max=20.0))
        keep = (torch.rand_like(ev_thin) < keep_p).to(torch.float32)
        sub[:, sl, :] = torch.log1p((ev_thin * keep).clamp(min=0.0))

    # Active fraction ch[7] scales softly with coverage survival
    sub[:, 7, :] = (sub[:, 7, :] * (0.40 + 0.60 * f.squeeze(1))).clamp(0.0, 1.0)

    # Exact canonical 5'->3' recomputation of ch[20] (rna_cov_step_contrast)
    max_norm = torch.expm1(sub[:, 1, :].clamp(min=0.0))  # [K, L]
    pref = torch.zeros((k_sel, length + 1), device=bx.device, dtype=torch.float32)
    torch.cumsum(max_norm, dim=1, out=pref[:, 1:])
    idx = torch.arange(length, device=bx.device, dtype=torch.long)
    w = max(1, int(step_w))
    up_lo = (idx - w).clamp(0, length)
    dn_hi = (idx + w).clamp(0, length)
    up_mean = (pref[:, idx] - pref[:, up_lo]) / float(w)
    dn_mean = (pref[:, dn_hi] - pref[:, idx]) / float(w)
    step_val = torch.log((dn_mean + 0.05) / (up_mean + 0.05)).clamp(-6.0, 6.0)
    sub[:, 20, :] = step_val

    bx_aug[drop] = sub.to(dtype=bx.dtype)
    return bx_aug


def logit_bound_reg(*logits: torch.Tensor, bound: float = 9.0, weight: float = 0.02) -> torch.Tensor:
    """Zero penalty inside [-bound, +bound]; smooth quadratic + peak-amax clamp outside to prevent f32 sigmoid saturation."""
    reg = logits[0].new_tensor(0.0)
    for l in logits:
        reg = reg + F.relu(l.abs() - bound).square().mean() + 0.5 * F.relu(l.abs().amax(dim=-1) - bound).square().mean()
    return weight * reg


def extract_nms_peaks_1d(
    scores: np.ndarray,
    *,
    min_score: float,
    nms_radius: int,
) -> List[Tuple[int, float]]:
    """Extract local-maximum (including flat-plateau midpoint) peaks >= `min_score`
    followed by greedy descending-score NMS suppressing `|pos - kp| <= nms_radius`.

    Returns `[(pos, score), ...]` sorted by descending score, then ascending position.
    """
    arr = np.asarray(scores, dtype=np.float64)
    n = int(arr.shape[0])
    if n == 0:
        return []
    cands: List[Tuple[int, float]] = []
    i = 0
    while i < n:
        v = float(arr[i])
        if v < min_score:
            i += 1
            continue
        j = i
        while j + 1 < n and float(arr[j + 1]) == v:
            j += 1
        left_ok = (i == 0) or (float(arr[i - 1]) < v)
        right_ok = (j == n - 1) or (float(arr[j + 1]) < v)
        if left_ok and right_ok and not (i == 0 and j == n - 1 and n > 1):
            cands.append(((i + j) // 2, v))
        i = j + 1
    if not cands:
        return []
    cands.sort(key=lambda item: (-item[1], item[0]))
    kept: List[Tuple[int, float]] = []
    rad = max(0, int(nms_radius))
    for pos, val in cands:
        if all(abs(pos - kp) > rad for kp, _ in kept):
            kept.append((pos, val))
    return kept


def match_peaks_1to1(
    pred_peaks: Sequence[Tuple[int, float]],
    gold_positions: Sequence[int],
    match_tol: int,
) -> Tuple[int, int, int]:
    """1-to-1 greedy peak matching within `|pred - gold| <= match_tol`. Returns `(tp, fp, fn)`."""
    n_pred = len(pred_peaks)
    n_gold = len(gold_positions)
    if n_pred == 0 or n_gold == 0:
        return 0, n_pred, n_gold
    pairs: List[Tuple[int, float, int, int]] = []
    for pi, (p_pos, p_score) in enumerate(pred_peaks):
        for gi, g_pos in enumerate(gold_positions):
            dist = abs(p_pos - g_pos)
            if dist <= match_tol:
                pairs.append((dist, -p_score, pi, gi))
    if not pairs:
        return 0, n_pred, n_gold
    pairs.sort()
    used_p = [False] * n_pred
    used_g = [False] * n_gold
    tp = 0
    for _dist, _neg_s, pi, gi in pairs:
        if not used_p[pi] and not used_g[gi]:
            used_p[pi] = True
            used_g[gi] = True
            tp += 1
    return tp, n_pred - tp, n_gold - tp


def compute_tolerance_peak_counts(
    logits: np.ndarray,
    targets: np.ndarray,
    *,
    nms_radius: int,
    match_tol: int,
    logit_thresh: float = 0.0,
) -> Tuple[int, int, int]:
    """Accumulate tolerance-aware NMS peak `(tp, fp, fn)` over a `[B, L]` batch."""
    tp = fp = fn = 0
    for b in range(int(logits.shape[0])):
        gold_pks = [
            pos
            for pos, _ in extract_nms_peaks_1d(targets[b], min_score=0.5, nms_radius=nms_radius)
        ]
        pred_pks = extract_nms_peaks_1d(logits[b], min_score=logit_thresh, nms_radius=nms_radius)
        a, b_fp, c_fn = match_peaks_1to1(pred_pks, gold_pks, match_tol=match_tol)
        tp += a
        fp += b_fp
        fn += c_fn
    return tp, fp, fn


def compute_binary_f1(logits: torch.Tensor, targets: torch.Tensor, thresh: float = 0.5) -> Tuple[int, int, int]:
    probs = torch.sigmoid(logits)
    pred = probs >= thresh
    gold = targets >= 0.5
    tp = int((pred & gold).sum().item())
    fp = int((pred & ~gold).sum().item())
    fn = int((~pred & gold).sum().item())
    return tp, fp, fn


def evaluate_boundary(
    model: BoundaryNet,
    coarse_loader: DataLoader,
    fine_loader: Optional[DataLoader],
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    n_batches = 0
    tp_c = fp_c = fn_c = 0
    tp_f = fp_f = fn_f = 0
    state_correct = 0
    state_total = 0

    coarse_x_arr = getattr(coarse_loader.dataset, "x_arr", None)

    with torch.no_grad():
        for bx, btss, btes, bttz, bspl, bstate, bnasc, bstate_mask in coarse_loader:
            bx = bx.to(device)
            btss = btss.to(device)
            btes = btes.to(device)
            bttz = bttz.to(device)
            bspl = bspl.to(device)
            bstate = bstate.to(device)
            bnasc = bnasc.to(device)
            bstate_mask = bstate_mask.to(device)

            ltss, ltes, lttz, lspl, lstate = model.forward_coarse_logits(bx)
            loss_c = (
                peak_loss(ltss, btss, pos_weight=6.0)
                + peak_loss(ltes, btes, pos_weight=6.0)
                + ttz_loss(lttz, bttz, bnasc)
                + peak_loss(lspl, bspl, pos_weight=6.0)
            )
            loss_state = compute_masked_state_loss(lstate, bstate, bnasc, bstate_mask)
            total_loss += float((loss_c + 0.5 * loss_state).item())
            n_batches += 1

            for l, t in ((ltss, btss), (ltes, btes), (lspl, bspl)):
                a, b, c = compute_tolerance_peak_counts(
                    l.cpu().numpy(), t.cpu().numpy(), nms_radius=2, match_tol=2
                )
                tp_c += a
                fp_c += b
                fn_c += c

            pred_st = lstate.argmax(dim=1)
            nasc_idx = (bnasc[:, None] > 0.5) & (bstate_mask > 0.5)
            if bool(nasc_idx.any().item()):
                state_correct += int((pred_st[nasc_idx] == bstate[nasc_idx]).sum().item())
                state_total += int(nasc_idx.sum().item())

        fine_loss = 0.0
        n_fine = 0
        if fine_loader is not None and len(fine_loader) > 0:
            for batch in fine_loader:
                fx, ftss, ftes, fspl = batch[0], batch[1], batch[2], batch[3]
                if len(batch) >= 6:
                    fpidx, fcbin = batch[4], batch[5]
                    c_ctx = extract_live_coarse_ctx(
                        model, coarse_x_arr, fpidx, fcbin, device
                    )
                else:
                    c_ctx = None
                fx = fx.to(device)
                ftss = ftss.to(device)
                ftes = ftes.to(device)
                fspl = fspl.to(device)
                fltss, fltes, flspl = model.forward_fine(fx, coarse_ctx=c_ctx)
                fl = (
                    peak_loss(fltss, ftss, pos_weight=6.0)
                    + peak_loss(fltes, ftes, pos_weight=6.0)
                    + peak_loss(flspl, fspl, pos_weight=6.0)
                )
                fine_loss += float(fl.item())
                n_fine += 1

                for l, t in ((fltss, ftss), (fltes, ftes), (flspl, fspl)):
                    a, b, c = compute_tolerance_peak_counts(
                        l.cpu().numpy(), t.cpu().numpy(), nms_radius=25, match_tol=15
                    )
                    tp_f += a
                    fp_f += b
                    fn_f += c

    mean_coarse = total_loss / max(1, n_batches)
    mean_fine = fine_loss / max(1, n_fine)
    coarse_f1 = (2.0 * tp_c) / max(1, 2 * tp_c + fp_c + fn_c)
    fine_f1 = (2.0 * tp_f) / max(1, 2 * tp_f + fp_f + fn_f)
    st_acc = state_correct / max(1, state_total)
    return {
        "val_loss": mean_coarse + 0.5 * mean_fine,
        "val_coarse_loss": mean_coarse,
        "val_fine_loss": mean_fine,
        "val_peak_f1": coarse_f1,
        "val_fine_peak_f1": fine_f1,
        "val_state_acc": st_acc,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Train BoundaryNet on prepared shards (AMP + Val chr8,12 early stopping).")
    parser.add_argument("--shard-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument(
        "--init-cflw",
        type=Path,
        default=None,
        help="Warm-start model weights from an existing CFLW v1 .bin file or PyTorch .pt checkpoint",
    )
    parser.add_argument("--reset-head-biases", action="store_true", help="Reset final event-head biases to -1.0 after --init-cflw warm-start")
    parser.add_argument(
        "--unmask-weak-nasc-thresh",
        type=float,
        default=3.0,
        help="Restore state_mask=1.0 on nascent state==0 bins with expm1(x[9])<=thresh and no active RNA (<=0 disables, default: 3.0)",
    )
    parser.add_argument(
        "--joint-rna-drop-prob",
        type=float,
        default=0.35,
        help="Probability of dropping RNA channels on active joint windows during training to bolster standalone nascent recall (default: 0.35)",
    )
    parser.add_argument(
        "--depth-drop-prob",
        "--depth-drop",
        dest="depth_drop_prob",
        type=float,
        default=0.0,
        help="Probability of low-depth RNA thinning augmentation on coarse/fine windows (default: 0.0)",
    )
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_shards = sorted(args.shard_dir.glob("boundary_train_*.npz"))
    val_shards = sorted(args.shard_dir.glob("boundary_val_*.npz"))
    if not train_shards or not val_shards:
        raise FileNotFoundError(f"Expected boundary_train_*.npz and boundary_val_*.npz in {args.shard_dir}")

    train_coarse = BoundaryCoarseDataset(
        train_shards, "train", unmask_weak_nasc_thresh=args.unmask_weak_nasc_thresh
    )
    val_coarse = BoundaryCoarseDataset(
        val_shards, "val", unmask_weak_nasc_thresh=args.unmask_weak_nasc_thresh
    )
    train_fine = BoundaryFineDataset(train_shards, "train")
    val_fine = BoundaryFineDataset(val_shards, "val")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda") and (not args.no_amp)
    pin = device.type == "cuda"

    train_c_loader = DataLoader(train_coarse, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=pin)
    val_c_loader = DataLoader(val_coarse, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin)
    train_f_loader = DataLoader(train_fine, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=pin) if len(train_fine) > 0 else None
    val_f_loader = DataLoader(val_fine, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin) if len(val_fine) > 0 else None

    model = BoundaryNet().to(device)
    if args.init_cflw is not None and args.init_cflw.exists():
        if args.init_cflw.suffix == ".bin":
            init_sd = load_cflw_fp16(args.init_cflw)
            src_kind = "CFLW"
        else:
            init_ckpt = torch.load(args.init_cflw, map_location=device, weights_only=True)
            init_sd = (
                init_ckpt["model_state"]
                if isinstance(init_ckpt, dict) and "model_state" in init_ckpt
                else init_ckpt
            )
            src_kind = "checkpoint"
        model.load_state_dict(init_sd, strict=True)
        if args.reset_head_biases:
            with torch.no_grad():
                for head in (
                    model.coarse.head_tss,
                    model.coarse.head_tes,
                    model.coarse.head_ttz,
                    model.coarse.head_split,
                    model.fine.head,
                ):
                    head.bias.fill_(-1.0)
        print(
            f"[train_boundary] Warm-started weights from {src_kind} {args.init_cflw}"
            f"{' (reset head biases=-1.0)' if args.reset_head_biases else ''}",
            flush=True,
        )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 1
    best_val_loss = float("inf")
    patience_left = args.patience

    if args.resume is not None and args.resume.exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_loss = float(ckpt.get("best_val_loss", best_val_loss))
        print(f"[train_boundary] Resumed from {args.resume} at epoch {start_epoch}", flush=True)

    print(
        f"[train_boundary] device={device} amp={use_amp} train_coarse={len(train_coarse)} "
        f"val_coarse={len(val_coarse)} train_fine={len(train_fine)} val_fine={len(val_fine)} "
        f"unmask_weak_nasc_thresh={args.unmask_weak_nasc_thresh:.2f} "
        f"joint_rna_drop_prob={args.joint_rna_drop_prob:.2f} "
        f"(restored train={train_coarse.restored_state0_bins}/{train_coarse.prev_masked_nasc_state0_bins}, "
        f"val={val_coarse.restored_state0_bins}/{val_coarse.prev_masked_nasc_state0_bins} nascent st0 masked bins)",
        flush=True,
    )

    t0 = time.monotonic()
    last_log = t0
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        coarse_iter = iter(train_c_loader)
        fine_iter = iter(train_f_loader) if train_f_loader is not None else None
        n_steps = max(len(train_c_loader), len(train_f_loader) if train_f_loader is not None else 0)
        ep_loss = 0.0
        steps = 0

        for step_idx in range(1, n_steps + 1):
            try:
                bx, btss, btes, bttz, bspl, bstate, bnasc, bstate_mask = next(coarse_iter)
            except StopIteration:
                coarse_iter = iter(train_c_loader)
                bx, btss, btes, bttz, bspl, bstate, bnasc, bstate_mask = next(coarse_iter)
            bx = bx.to(device, non_blocking=pin)
            btss = btss.to(device, non_blocking=pin)
            btes = btes.to(device, non_blocking=pin)
            bttz = bttz.to(device, non_blocking=pin)
            bspl = bspl.to(device, non_blocking=pin)
            bstate = bstate.to(device, non_blocking=pin)
            bnasc = bnasc.to(device, non_blocking=pin)
            bstate_mask = bstate_mask.to(device, non_blocking=pin)

            optimizer.zero_grad(set_to_none=True)
            bx_in, rna_dropped = apply_joint_rna_dropout(bx, bnasc, args.joint_rna_drop_prob)
            if args.depth_drop_prob > 0.0:
                bx_in = apply_boundary_depth_dropout(bx_in, args.depth_drop_prob, step_w=20)
            with torch.amp.autocast("cuda", enabled=use_amp):
                ltss, ltes, lttz, lspl, lstate = model.forward_coarse_logits(bx_in)
                keep_tes = ~rna_dropped
                tes_loss_c = (
                    peak_loss(ltes[keep_tes], btes[keep_tes], pos_weight=6.0)
                    if bool(keep_tes.any().item())
                    else ltes.sum() * 0.0
                )
                loss_c = (
                    peak_loss(ltss, btss, pos_weight=6.0)
                    + tes_loss_c
                    + ttz_loss(lttz, bttz, bnasc)
                    + peak_loss(lspl, bspl, pos_weight=6.0)
                )
                loss_state = compute_masked_state_loss(lstate, bstate, bnasc, bstate_mask)
                logit_reg_c = logit_bound_reg(ltss, ltes, lttz, lspl)
                loss = loss_c + 0.5 * loss_state + logit_reg_c

                if fine_iter is not None:
                    try:
                        fx, ftss, ftes, fspl, fpidx, fcbin = next(fine_iter)
                    except StopIteration:
                        fine_iter = iter(train_f_loader)
                        fx, ftss, ftes, fspl, fpidx, fcbin = next(fine_iter)
                    fx = fx.to(device, non_blocking=pin)
                    if args.depth_drop_prob > 0.0:
                        fx = apply_boundary_depth_dropout(fx, args.depth_drop_prob, step_w=200)
                    ftss = ftss.to(device, non_blocking=pin)
                    ftes = ftes.to(device, non_blocking=pin)
                    fspl = fspl.to(device, non_blocking=pin)
                    c_ctx = extract_live_coarse_ctx(
                        model,
                        train_coarse.x_arr,
                        fpidx,
                        fcbin,
                        device,
                        non_blocking=pin,
                    )
                    fltss, fltes, flspl = model.forward_fine(fx, coarse_ctx=c_ctx)
                    loss_f = (
                        peak_loss(fltss, ftss, pos_weight=6.0)
                        + peak_loss(fltes, ftes, pos_weight=6.0)
                        + peak_loss(flspl, fspl, pos_weight=6.0)
                    )
                    logit_reg_f = logit_bound_reg(fltss, fltes, flspl)
                    loss = loss + 0.5 * loss_f + logit_reg_f

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()

            ep_loss += float(loss.item())
            steps += 1
            now = time.monotonic()
            if (epoch == start_epoch and step_idx == 1) or (now - last_log >= 30.0):
                print(
                    f"[train_boundary] epoch={epoch}/{args.epochs} step={step_idx}/{n_steps} "
                    f"loss={ep_loss/steps:.4f} elapsed={now - t0:.1f}s",
                    flush=True,
                )
                last_log = now

        scheduler.step()
        metrics = evaluate_boundary(model, val_c_loader, val_f_loader, device)
        val_loss = metrics["val_loss"]
        now = time.monotonic()
        print(
            f"[train_boundary] epoch={epoch}/{args.epochs} train_loss={ep_loss/max(1,steps):.4f} "
            f"val_loss={val_loss:.4f} val_tol_f1={metrics['val_peak_f1']:.4f} "
            f"val_fine_tol_f1={metrics['val_fine_peak_f1']:.4f} "
            f"val_state_acc={metrics['val_state_acc']:.4f} elapsed={now - t0:.1f}s",
            flush=True,
        )

        last_ckpt = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "best_val_loss": best_val_loss,
            "val_metrics": metrics,
        }
        torch.save(last_ckpt, args.out_dir / "boundary_last.pt")

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            patience_left = args.patience
            last_ckpt["best_val_loss"] = best_val_loss
            torch.save(last_ckpt, args.out_dir / "boundary_best.pt")
            print(f"[train_boundary] saved new best checkpoint (val_loss={best_val_loss:.4f})", flush=True)
        else:
            patience_left -= 1
            if patience_left <= 0:
                print(f"[train_boundary] early stopping triggered at epoch {epoch}", flush=True)
                break

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
