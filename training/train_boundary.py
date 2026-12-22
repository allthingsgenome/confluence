#!/usr/bin/env python3
"""PyTorch training script for BoundaryNet (coarse 10bp + fine 1bp).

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

from training.features import TRAIN_CHROMS, VAL_CHROMS, assert_not_test_chrom
from training.models import BoundaryNet
from training.weight_io import load_cflw_fp16


class BoundaryCoarseDataset(Dataset):
    def __init__(self, shard_paths: Sequence[Path], split: str) -> None:
        self.x: List[np.ndarray] = []
        self.tss: List[np.ndarray] = []
        self.tes: List[np.ndarray] = []
        self.ttz: List[np.ndarray] = []
        self.split_lbl: List[np.ndarray] = []
        self.state: List[np.ndarray] = []
        self.state_mask: List[np.ndarray] = []
        self.has_nasc: List[np.ndarray] = []

        allowed = TRAIN_CHROMS if split == "train" else VAL_CHROMS
        for p in shard_paths:
            with np.load(p, allow_pickle=False) as d:
                if "coarse_x" not in d:
                    continue
                chroms = d["coarse_chroms"]
                for ch in chroms:
                    nc = assert_not_test_chrom(str(ch), f"train_boundary:{split}:{p.name}")
                    if nc not in allowed:
                        raise AssertionError(f"Chrom {nc} not allowed in {split} shard {p.name}")
                self.x.append(d["coarse_x"].astype(np.float32))
                self.tss.append(d["coarse_tss"].astype(np.float32))
                self.tes.append(d["coarse_tes"].astype(np.float32))
                self.ttz.append(d["coarse_ttz"].astype(np.float32))
                self.split_lbl.append(d["coarse_split"].astype(np.float32))
                st = d["coarse_state"].astype(np.int64)
                self.state.append(st)
                if "coarse_state_mask" in d:
                    self.state_mask.append(d["coarse_state_mask"].astype(np.float32))
                else:
                    self.state_mask.append(np.ones_like(st, dtype=np.float32))
                self.has_nasc.append(d["coarse_has_nascent"].astype(np.float32))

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
            self.x_arr = np.zeros((0, 16, 512), dtype=np.float32)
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
        xs, tss_l, tes_l, spl_l = [], [], [], []
        allowed = TRAIN_CHROMS if split == "train" else VAL_CHROMS
        for p in shard_paths:
            with np.load(p, allow_pickle=False) as d:
                if "fine_x" not in d:
                    continue
                for ch in d["fine_chroms"]:
                    nc = assert_not_test_chrom(str(ch), f"train_boundary_fine:{split}:{p.name}")
                    if nc not in allowed:
                        raise AssertionError(f"Chrom {nc} not allowed in {split} shard {p.name}")
                xs.append(d["fine_x"].astype(np.float32))
                tss_l.append(d["fine_tss"].astype(np.float32))
                tes_l.append(d["fine_tes"].astype(np.float32))
                spl_l.append(d["fine_split"].astype(np.float32))

        if xs:
            self.x_arr = np.concatenate(xs, axis=0)
            self.tss_arr = np.concatenate(tss_l, axis=0)
            self.tes_arr = np.concatenate(tes_l, axis=0)
            self.split_arr = np.concatenate(spl_l, axis=0)
        else:
            self.x_arr = np.zeros((0, 16, 513), dtype=np.float32)
            self.tss_arr = np.zeros((0, 513), dtype=np.float32)
            self.tes_arr = np.zeros((0, 513), dtype=np.float32)
            self.split_arr = np.zeros((0, 513), dtype=np.float32)

    def __len__(self) -> int:
        return int(self.x_arr.shape[0])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, ...]:
        return (
            torch.from_numpy(self.x_arr[idx]),
            torch.from_numpy(self.tss_arr[idx]),
            torch.from_numpy(self.tes_arr[idx]),
            torch.from_numpy(self.split_arr[idx]),
        )


def focal_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    gamma: float = 0.0,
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
    # Only penalize windows with positive peaks or high false positive mass
    return (1.0 - dice).mean()


def peak_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pos_weight: float = 6.0,
    gamma: float = 0.0,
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


def logit_bound_reg(*logits: torch.Tensor, bound: float = 9.0, weight: float = 0.02) -> torch.Tensor:
    """Zero penalty inside [-bound, +bound]; smooth quadratic + peak-amax clamp outside to prevent f32 sigmoid saturation."""
    reg = logits[0].new_tensor(0.0)
    for l in logits:
        reg = reg + F.relu(l.abs() - bound).square().mean() + 0.5 * F.relu(l.abs().amax(dim=-1) - bound).square().mean()
    return weight * reg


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
    tp = fp = fn = 0
    state_correct = 0
    state_total = 0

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
                a, b, c = compute_binary_f1(l, t)
                tp += a
                fp += b
                fn += c

            pred_st = lstate.argmax(dim=1)
            nasc_idx = (bnasc[:, None] > 0.5) & (bstate_mask > 0.5)
            if bool(nasc_idx.any().item()):
                state_correct += int((pred_st[nasc_idx] == bstate[nasc_idx]).sum().item())
                state_total += int(nasc_idx.sum().item())

        fine_loss = 0.0
        n_fine = 0
        if fine_loader is not None and len(fine_loader) > 0:
            for fx, ftss, ftes, fspl in fine_loader:
                fx = fx.to(device)
                ftss = ftss.to(device)
                ftes = ftes.to(device)
                fspl = fspl.to(device)
                fltss, fltes, flspl = model.forward_fine(fx)
                fl = (
                    peak_loss(fltss, ftss, pos_weight=6.0)
                    + peak_loss(fltes, ftes, pos_weight=6.0)
                    + peak_loss(flspl, fspl, pos_weight=6.0)
                )
                fine_loss += float(fl.item())
                n_fine += 1

    mean_coarse = total_loss / max(1, n_batches)
    mean_fine = fine_loss / max(1, n_fine)
    f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
    st_acc = state_correct / max(1, state_total)
    return {
        "val_loss": mean_coarse + 0.5 * mean_fine,
        "val_coarse_loss": mean_coarse,
        "val_fine_loss": mean_fine,
        "val_peak_f1": f1,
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
    parser.add_argument("--init-cflw", type=Path, default=None, help="Warm-start model weights from an existing CFLW v1 .bin file")
    parser.add_argument("--reset-head-biases", action="store_true", help="Reset final event-head biases to -1.0 after --init-cflw warm-start")
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_shards = sorted(args.shard_dir.glob("boundary_train_*.npz"))
    val_shards = sorted(args.shard_dir.glob("boundary_val_*.npz"))
    if not train_shards or not val_shards:
        raise FileNotFoundError(f"Expected boundary_train_*.npz and boundary_val_*.npz in {args.shard_dir}")

    train_coarse = BoundaryCoarseDataset(train_shards, "train")
    val_coarse = BoundaryCoarseDataset(val_shards, "val")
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
        model.load_state_dict(load_cflw_fp16(args.init_cflw), strict=True)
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
            f"[train_boundary] Warm-started weights from CFLW {args.init_cflw}"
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
        f"val_coarse={len(val_coarse)} train_fine={len(train_fine)} val_fine={len(val_fine)}",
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
            with torch.amp.autocast("cuda", enabled=use_amp):
                ltss, ltes, lttz, lspl, lstate = model.forward_coarse_logits(bx)
                loss_c = (
                    peak_loss(ltss, btss, pos_weight=6.0)
                    + peak_loss(ltes, btes, pos_weight=6.0)
                    + ttz_loss(lttz, bttz, bnasc)
                    + peak_loss(lspl, bspl, pos_weight=6.0)
                )
                loss_state = compute_masked_state_loss(lstate, bstate, bnasc, bstate_mask)
                logit_reg_c = logit_bound_reg(ltss, ltes, lttz, lspl)
                loss = loss_c + 0.5 * loss_state + logit_reg_c

                if fine_iter is not None:
                    try:
                        fx, ftss, ftes, fspl = next(fine_iter)
                    except StopIteration:
                        fine_iter = iter(train_f_loader)
                        fx, ftss, ftes, fspl = next(fine_iter)
                    fx = fx.to(device, non_blocking=pin)
                    ftss = ftss.to(device, non_blocking=pin)
                    ftes = ftes.to(device, non_blocking=pin)
                    fspl = fspl.to(device, non_blocking=pin)
                    fltss, fltes, flspl = model.forward_fine(fx)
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
            f"val_loss={val_loss:.4f} val_f1={metrics['val_peak_f1']:.4f} "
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
