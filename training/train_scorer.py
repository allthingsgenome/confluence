#!/usr/bin/env python3
"""PyTorch training and validation temperature optimization for PathScorerNet.

Strict anti-leakage: trains on TRAIN_CHROMS, early-stops & calibrates T* strictly on VAL_CHROMS (chr8, chr12).
Emits newline-delimited flushed logs (flush=True) after step 1, every 30s, and every epoch.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    from scipy.optimize import minimize_scalar
except ImportError:  # pragma: no cover - optional on air-gapped GPU VMs
    minimize_scalar = None
from torch.utils.data import DataLoader, Dataset, Sampler

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from training.features import (
    PAIR_REL_DIM,
    PATH_GLOBAL_BASE_DIM,
    PATH_GLOBAL_DIM,
    PATH_GLOBAL_LOCUS_DIM,
    TRAIN_CHROMS,
    VAL_CHROMS,
    assert_not_test_chrom,
    compute_locus_pair_relations,
)
from training.models import (
    MIN_TEMPERATURE,
    PATH_GLOBAL_DIM_BASE,
    PATH_GLOBAL_DIM_EXTENDED,
    PATH_GLOBAL_DIM_FULL,
    PATH_GLOBAL_DIM_LOCUS,
    PathScorerNet,
    SCORER_D_MODEL,
)


class ScorerShardDataset(Dataset):
    def __init__(self, shard_paths: Sequence[Path], split: str) -> None:
        self.samples: List[
            Tuple[np.ndarray, np.ndarray, np.ndarray, float, float, int, float, np.ndarray]
        ] = []
        self.sample_num_exons: List[int] = []
        self.locus_groups: List[List[int]] = []
        self.global_dim: int = PATH_GLOBAL_DIM
        allowed = TRAIN_CHROMS if split == "train" else VAL_CHROMS

        # Determine target global_dim across shards (36 for standard, 48 for extended v2.0 shards)
        max_raw_gdim = PATH_GLOBAL_DIM
        for p in shard_paths:
            with np.load(p, allow_pickle=False) as d:
                raw_dim = int(d["global_feats"].shape[1])
                if raw_dim > max_raw_gdim:
                    max_raw_gdim = raw_dim
        if max_raw_gdim not in (PATH_GLOBAL_DIM_FULL, PATH_GLOBAL_DIM_EXTENDED):
            raise ValueError(
                f"Unsupported max global_feats dim {max_raw_gdim} (expected {PATH_GLOBAL_DIM_FULL} or {PATH_GLOBAL_DIM_EXTENDED})"
            )
        self.global_dim = max_raw_gdim

        uid_map: Dict[Tuple[int, int], int] = {}
        for shard_idx, p in enumerate(shard_paths):
            with np.load(p, allow_pickle=False) as d:
                chroms = d["chroms"]
                for ch in chroms:
                    nc = assert_not_test_chrom(str(ch), f"train_scorer:{split}:{p.name}")
                    if nc not in allowed:
                        raise AssertionError(f"Chrom {nc} not allowed in {split} shard {p.name}")

                tokens = d["tokens"].astype(np.float32)
                masks = d["token_mask"].astype(bool)
                gfeats_raw = d["global_feats"].astype(np.float32)
                if gfeats_raw.shape[1] == self.global_dim:
                    gfeats = gfeats_raw
                elif gfeats_raw.shape[1] in (
                    PATH_GLOBAL_BASE_DIM,
                    PATH_GLOBAL_LOCUS_DIM,
                    PATH_GLOBAL_DIM_FULL,
                ):
                    gfeats = np.zeros((gfeats_raw.shape[0], self.global_dim), dtype=np.float32)
                    gfeats[:, : gfeats_raw.shape[1]] = gfeats_raw
                    if gfeats_raw.shape[1] <= PATH_GLOBAL_LOCUS_DIM:
                        gfeats[:, PATH_GLOBAL_LOCUS_DIM : PATH_GLOBAL_LOCUS_DIM + 3] = 1.0
                else:
                    raise ValueError(
                        f"Unexpected global_feats dim {gfeats_raw.shape[1]} in {p.name} (expected {self.global_dim})"
                    )
                exon_coords = (
                    d["exon_coords"].astype(np.int32)
                    if "exon_coords" in d
                    else np.zeros((tokens.shape[0], tokens.shape[1], 2), dtype=np.int32)
                )
                bgr = d["locus_bg_ratio"].astype(np.float32)
                labels = d["labels"].astype(np.float32)
                sample_weights = (
                    d["sample_weights"].astype(np.float32)
                    if "sample_weights" in d
                    else np.ones_like(labels, dtype=np.float32)
                )
                raw_lids = d["locus_ids"].astype(np.int64) if "locus_ids" in d else np.arange(tokens.shape[0], dtype=np.int64)

                for i in range(tokens.shape[0]):
                    k = max(1, int(masks[i].sum()))
                    key = (shard_idx, int(raw_lids[i]))
                    uid = uid_map.get(key)
                    if uid is None:
                        uid = len(self.locus_groups)
                        uid_map[key] = uid
                        self.locus_groups.append([])
                    sample_idx = len(self.samples)
                    self.locus_groups[uid].append(sample_idx)
                    self.sample_num_exons.append(k)
                    self.samples.append(
                        (
                            tokens[i, :k, :].copy(),
                            masks[i, :k].copy(),
                            gfeats[i].copy(),
                            float(max(1.0, bgr[i])),
                            float(labels[i]),
                            uid,
                            float(max(0.0, sample_weights[i])),
                            exon_coords[i, :k, :].copy(),
                        )
                    )

        self.locus_pair_rel: Dict[int, np.ndarray] = {}
        for uid, grp in enumerate(self.locus_groups):
            m_grp = len(grp)
            if 2 <= m_grp <= 128:
                exons_list: List[List[Tuple[int, int]]] = []
                g4_vals: List[float] = []
                for sidx in grp:
                    item = self.samples[sidx]
                    k = item[0].shape[0]
                    ec = np.asarray(item[7], dtype=np.int32).reshape(-1, 2)
                    exons_list.append([(int(s), int(e)) for s, e in ec[:k] if int(e) > int(s)])
                    g = item[2]
                    g4_vals.append(float(g[4]) if len(g) > 4 else 0.0)
                self.locus_pair_rel[uid] = compute_locus_pair_relations(exons_list, g4_vals)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(
        self, idx: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float, int, float, np.ndarray]:
        return self.samples[idx]


class LocusBatchSampler(Sampler[List[int]]):
    """Length-bucketed locus batch sampler bounding padded `[B, M_max, T_max]` tensor size."""

    def __init__(
        self,
        locus_groups: Sequence[Sequence[int]],
        *,
        sample_num_exons: Optional[Sequence[int]] = None,
        batch_loci: int = 24,
        max_locus_cands: int = 128,
        max_batch_cands: int = 384,
        shuffle: bool = True,
        seed: int = 20261217,
    ) -> None:
        super().__init__()
        self.batch_loci = max(1, int(batch_loci))
        self.max_locus_cands = max(1, int(max_locus_cands))
        self.max_batch_cands = max(self.max_locus_cands, int(max_batch_cands))
        self.max_batch_tokens = self.max_batch_cands * 16
        self.shuffle = bool(shuffle)
        self._rng = np.random.default_rng(seed)

        self.chunks: List[List[int]] = []
        self.chunk_meta: List[Tuple[int, int]] = []  # (num_cands, max_exons)
        for grp in locus_groups:
            if not grp:
                continue
            if len(grp) <= self.max_locus_cands:
                chunk = list(grp)
                t_max = max((int(sample_num_exons[i]) for i in chunk), default=16) if sample_num_exons is not None else 16
                self.chunks.append(chunk)
                self.chunk_meta.append((len(chunk), max(1, t_max)))
            else:
                for off in range(0, len(grp), self.max_locus_cands):
                    chunk = list(grp[off : off + self.max_locus_cands])
                    t_max = max((int(sample_num_exons[i]) for i in chunk), default=16) if sample_num_exons is not None else 16
                    self.chunks.append(chunk)
                    self.chunk_meta.append((len(chunk), max(1, t_max)))

        self._cached_len = len(self._plan_batches(shuffle=False))

    def _plan_batches(self, *, shuffle: bool) -> List[List[int]]:
        n_chunks = len(self.chunks)
        if n_chunks == 0:
            return []

        if shuffle:
            noise_m = self._rng.integers(0, 3, size=n_chunks)
            noise_t = self._rng.integers(0, 4, size=n_chunks)
            tie = self._rng.random(size=n_chunks)
            order = sorted(
                range(n_chunks),
                key=lambda i: (
                    self.chunk_meta[i][0] + int(noise_m[i]),
                    self.chunk_meta[i][1] + int(noise_t[i]),
                    float(tie[i]),
                ),
            )
        else:
            order = sorted(range(n_chunks), key=lambda i: self.chunk_meta[i])

        batches: List[List[int]] = []
        cur_indices: List[int] = []
        cur_loci = 0
        cur_m_max = 0
        cur_t_max = 0

        for cidx in order:
            grp = self.chunks[cidx]
            m_i, t_i = self.chunk_meta[cidx]
            next_loci = cur_loci + 1
            next_m_max = m_i if cur_m_max < m_i else cur_m_max
            next_t_max = t_i if cur_t_max < t_i else cur_t_max
            padded_cands = next_loci * next_m_max
            padded_tokens = padded_cands * next_t_max

            if cur_indices and (
                next_loci > self.batch_loci
                or padded_cands > self.max_batch_cands
                or padded_tokens > self.max_batch_tokens
            ):
                batches.append(cur_indices)
                cur_indices = list(grp)
                cur_loci = 1
                cur_m_max = m_i
                cur_t_max = t_i
            else:
                cur_indices.extend(grp)
                cur_loci = next_loci
                cur_m_max = next_m_max
                cur_t_max = next_t_max

        if cur_indices:
            batches.append(cur_indices)

        if shuffle and len(batches) > 1:
            b_order = self._rng.permutation(len(batches))
            batches = [batches[int(bi)] for bi in b_order]

        return batches

    def __iter__(self) -> Iterator[List[int]]:
        batches = self._plan_batches(shuffle=self.shuffle)
        self._cached_len = len(batches)
        return iter(batches)

    def __len__(self) -> int:
        return self._cached_len


def collate_locus_batch(
    batch: Sequence[Tuple[Any, ...]],
    pair_rel_cache: Optional[Dict[int, np.ndarray]] = None,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Pack variable-sized loci into `[B_loci, M_max, K_max, 12]`, `[B_loci, M_max]` masks/weights,
    and exact pairwise structural relations `pair_rel: [B_loci, M_max, M_max, 4]`.
    """
    groups: List[List[Tuple[Any, ...]]] = []
    group_uids: List[int] = []
    uid_pos: Dict[int, int] = {}
    for item in batch:
        uid = int(item[5])
        pos = uid_pos.get(uid)
        if pos is None:
            pos = len(groups)
            uid_pos[uid] = pos
            groups.append([])
            group_uids.append(uid)
        groups[pos].append(item)

    b_loci = len(groups)
    m_max = max(len(g) for g in groups)
    k_max = max(item[0].shape[0] for item in batch)
    tok_dim = batch[0][0].shape[1]
    glob_dim = batch[0][2].shape[0]

    tokens = torch.zeros((b_loci, m_max, k_max, tok_dim), dtype=torch.float32)
    tmask = torch.zeros((b_loci, m_max, k_max), dtype=torch.bool)
    gfeats = torch.zeros((b_loci, m_max, glob_dim), dtype=torch.float32)
    bg_ratio = torch.ones((b_loci, m_max), dtype=torch.float32)
    labels = torch.zeros((b_loci, m_max), dtype=torch.float32)
    lmask = torch.zeros((b_loci, m_max), dtype=torch.bool)
    sweights = torch.zeros((b_loci, m_max), dtype=torch.float32)
    pair_rel = torch.zeros((b_loci, m_max, m_max, PAIR_REL_DIM), dtype=torch.float32)

    for bi, grp in enumerate(groups):
        m_grp = len(grp)
        uid = group_uids[bi]
        cached_pr = pair_rel_cache.get(uid) if (pair_rel_cache is not None and m_grp > 1) else None
        need_compute_pr = (m_grp > 1) and (cached_pr is None or cached_pr.shape[0] != m_grp)
        exons_list: List[List[Tuple[int, int]]] = []
        g4_vals: List[float] = []
        for mi, item in enumerate(grp):
            t, m, g, b, y, _uid = item[:6]
            sw = float(item[6]) if len(item) >= 7 else 1.0
            k = t.shape[0]
            tokens[bi, mi, :k, :] = torch.from_numpy(t)
            tmask[bi, mi, :k] = torch.from_numpy(m)
            gfeats[bi, mi] = torch.from_numpy(g)
            bg_ratio[bi, mi] = float(b)
            labels[bi, mi] = float(y)
            lmask[bi, mi] = True
            sweights[bi, mi] = sw

            if need_compute_pr:
                if len(item) >= 8 and item[7] is not None:
                    ec = np.asarray(item[7], dtype=np.int32).reshape(-1, 2)
                    ex_mi = [(int(s), int(e)) for s, e in ec[:k] if int(e) > int(s)]
                else:
                    ex_mi = []
                exons_list.append(ex_mi)
                g4_vals.append(float(g[4]) if len(g) > 4 else 0.0)

        if m_grp == 1:
            pair_rel[bi, 0, 0, 0] = 1.0
        elif cached_pr is not None and cached_pr.shape[0] == m_grp:
            pair_rel[bi, :m_grp, :m_grp, :] = torch.from_numpy(cached_pr)
        elif m_grp > 1:
            pr_np = compute_locus_pair_relations(exons_list, g4_vals)
            pair_rel[bi, :m_grp, :m_grp, :] = torch.from_numpy(pr_np)

    return tokens, tmask, gfeats, bg_ratio, labels, lmask, sweights, pair_rel


class _CachedLocusCollate:
    def __init__(self, cache: Dict[int, np.ndarray]) -> None:
        self.cache = cache

    def __call__(self, batch: Sequence[Tuple[Any, ...]]):
        return collate_locus_batch(batch, pair_rel_cache=self.cache)


def class_balanced_focal_bce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    weights: Optional[torch.Tensor] = None,
    gamma: float = 2.0,
    pos_weight: float = 2.5,
) -> torch.Tensor:
    if logits.numel() == 0:
        return logits.sum().float() * 0.0
    logits_f = logits.float()
    targets_f = targets.float()
    bce = F.binary_cross_entropy_with_logits(logits_f, targets_f, reduction="none")
    probs = torch.sigmoid(logits_f)
    pt = probs * targets_f + (1.0 - probs) * (1.0 - targets_f)
    alpha = 1.0 + (pos_weight - 1.0) * targets_f
    focal = alpha * ((1.0 - pt).clamp(min=1e-6) ** gamma) * bce
    if weights is None:
        return focal.mean()
    w = weights.to(dtype=torch.float32)
    return (focal * w).sum() / w.sum().clamp(min=1e-6)


def _compute_se_hard_neg_multipliers(
    adj_se: torch.Tensor,
    y_se: torch.Tensor,
    tokens_se: Optional[torch.Tensor],
    gfeats_se: Optional[torch.Tensor],
) -> torch.Tensor:
    """Hard-negative mining for SE head: keep all positives + top-K loss & intronic/antisense fragments."""
    with torch.no_grad():
        mult = torch.ones_like(y_se)
        if gfeats_se is not None and gfeats_se.shape[-1] > 6:
            hi_pos_mask = (y_se >= 0.5) & (gfeats_se[:, 6] >= 7.0)
            if hi_pos_mask.any():
                mult[hi_pos_mask] = 2.0
        neg_mask = y_se < 0.5
        n_neg = int(neg_mask.sum().item())
        if n_neg == 0:
            return mult

        n_pos = int((y_se >= 0.5).sum().item())
        # Baseline downweight on trivial easy negatives
        neg_mult = torch.full((n_neg,), 0.40, dtype=adj_se.dtype, device=adj_se.device)

        # Online hard example mining by BCE loss on negatives
        neg_bce = F.binary_cross_entropy_with_logits(
            adj_se[neg_mask], torch.zeros((n_neg,), dtype=adj_se.dtype, device=adj_se.device), reduction="none"
        )
        k_hard = min(n_neg, max(16, 16 * max(1, n_pos), int(math.ceil(0.25 * n_neg))))
        if k_hard > 0:
            _, top_idx = torch.topk(neg_bce, k=k_hard, largest=True)
            neg_mult[top_idx] = 1.25

        # Structural intronic/antisense fragment hard negatives from global_feats & tokens
        frag_hard = torch.zeros((n_neg,), dtype=torch.bool, device=adj_se.device)
        if gfeats_se is not None and gfeats_se.shape[-1] >= 27:
            gf_n = gfeats_se[neg_mask]
            frag_hard = frag_hard | (gf_n[:, 25] >= 0.5) | (gf_n[:, 26] >= 0.5) | (gf_n[:, 24] < 0.35)
        if tokens_se is not None and tokens_se.shape[-1] >= 4:
            tok_n = tokens_se[neg_mask]
            # First token exon_intron_contrast log1p(contrast) < log1p(2.0) -> intronic pre-mRNA fragment
            frag_hard = frag_hard | (tok_n[:, 0, 3] < math.log1p(2.0))
        if frag_hard.any():
            neg_mult = torch.where(frag_hard, torch.clamp(neg_mult, min=1.0), neg_mult)

        mult[neg_mask] = neg_mult
        return mult


def augment_se_batch_for_training(
    tok: torch.Tensor,
    tmask: torch.Tensor,
    gf: torch.Tensor,
    lmask: torch.Tensor,
    sw: torch.Tensor,
    *,
    nonpolya_drop_prob: float = 0.25,
    bound_drop_prob: float = 0.20,
) -> torch.Tensor:
    """Label-free training augmentation for single-exon candidates:

    1. Non-polyA N=2 cohort dropout (`nonpolya_drop_prob`): on multi-sample SE candidates
       with expressed `g[0] >= 0.5`, randomly scale `g[1]` (`2nd_max_tpm`) into `[0, 0.25 * g[0]]`
       and cap `g[2]` (`active_sample_frac`) at `0.5`, matching 1-polyA + 1-total-RNA cohorts.
    2. High-contrast BoundaryNet peak dropout (`bound_drop_prob`): on long (`>= 400 bp`),
       high-contrast (`>= 10x`) SE candidates, randomly attenuate `g[9]` (`p_tss`) and/or `g[10]`
       (`p_tes`) by `Uniform(0.02, 0.35)` so `se_head` does not collapse when BoundaryNet misses a peak.
    """
    if nonpolya_drop_prob <= 0.0 and bound_drop_prob <= 0.0:
        return gf
    is_se = lmask & (tmask.sum(dim=-1) <= 1) & (sw > 0.0)
    if not is_se.any():
        return gf

    gf_aug = gf.clone()
    device = gf.device
    dtype = gf.dtype
    shape = is_se.shape

    if nonpolya_drop_prob > 0.0 and gf_aug.shape[-1] > 20:
        eligible_np = is_se & (gf_aug[..., 20] >= 0.5) & (gf_aug[..., 0] >= 0.5)
        if eligible_np.any():
            drop_np = eligible_np & (torch.rand(shape, device=device) < float(nonpolya_drop_prob))
            if drop_np.any():
                scale_g1 = torch.rand(shape, device=device, dtype=dtype) * 0.25
                new_g1 = torch.minimum(gf_aug[..., 1], gf_aug[..., 0] * scale_g1)
                gf_aug[..., 1] = torch.where(drop_np, new_g1, gf_aug[..., 1])
                gf_aug[..., 2] = torch.where(
                    drop_np, torch.clamp(gf_aug[..., 2], max=0.5), gf_aug[..., 2]
                )

    if bound_drop_prob > 0.0 and gf_aug.shape[-1] > 10 and tok.shape[-1] >= 4:
        t0 = tok[..., 0, :]
        eligible_b = (
            is_se
            & (t0[..., 0] >= math.log1p(400.0))
            & (t0[..., 3] >= math.log1p(10.0))
        )
        if eligible_b.any():
            drop_b = eligible_b & (torch.rand(shape, device=device) < float(bound_drop_prob))
            if drop_b.any():
                mode = torch.rand(shape, device=device)
                drop_tss = drop_b & (mode < 0.75)
                drop_tes = drop_b & (mode >= 0.25)
                s_tss = 0.002 + 0.30 * torch.rand(shape, device=device, dtype=dtype)
                s_tes = 0.002 + 0.30 * torch.rand(shape, device=device, dtype=dtype)
                gf_aug[..., 9] = torch.where(drop_tss, gf_aug[..., 9] * s_tss, gf_aug[..., 9])
                gf_aug[..., 10] = torch.where(drop_tes, gf_aug[..., 10] * s_tes, gf_aug[..., 10])

    return gf_aug


def augment_multi_exon_batch(
    tok: torch.Tensor,
    tmask: torch.Tensor,
    gf: torch.Tensor,
    lmask: torch.Tensor,
    sw: torch.Tensor,
    *,
    hetero_drop_prob: float = 0.20,
    single_sample_prob: float = 0.15,
    lr_sparse_drop_prob: float = 0.50,
    lr_locus_drop_prob: float = 0.25,
    lr_null_flag_prob: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Multi-exon sample-dropout & sparse long-read dropout augmentation (Spec §3.4):

    1. 1-of-N heterogeneous tissue dropout (`hetero_drop_prob`, default 20%) on multi-sample ME (`g[20] >= 0.5`, `k >= 2`):
       `g[1] = 0.0`, `g[2] = U(0.08, 0.25)`, `tok[11] = U(0.08, 0.25)` where `tok[6] > 0.5`.
    2. N=1 single-sample simulation (`single_sample_prob`, default 15%) on multi-sample ME:
       `g[1] = 0.0`, `g[2] = 1.0`, `g[5] = 1.0`, `g[20] = 0.0`, `tok[11] = 1.0` where `tok[6] > 0.5`.
    3. Sparse long-read dropout on LR cohorts (`g[33] >= 0.5`):
       - With prob `lr_locus_drop_prob` (default 25%) per locus: zero `g[32]` across all valid candidates in the locus, keeping `g[33] = 1.0`.
       - With prob `lr_sparse_drop_prob` (default 50%) per remaining candidate with `g[32] > 0`: zero `g[32]`, keeping `g[33] = 1.0`.
    4. Optional null long-read flag on non-LR loci (`lr_null_flag_prob`):
       - With prob `lr_null_flag_prob` per non-LR locus (where `g[32] == 0`): set `g[33] = 1.0` across all valid candidates in the locus,
         preventing any shortcut penalty for `(has_long_reads=1, lr_support=0)`.
    """
    tok_aug = tok
    gf_aug = gf
    device = gf.device
    dtype = gf.dtype

    # Parts 1 & 2: Multi-exon sample dropout (1-of-N hetero and N=1 single-sample)
    if (hetero_drop_prob > 0.0 or single_sample_prob > 0.0) and gf.shape[-1] > 20 and tok.shape[-1] > 11:
        eligible = lmask & (tmask.sum(dim=-1) >= 2) & (sw > 0.0) & (gf[..., 20] >= 0.5)
        if eligible.any():
            shape = eligible.shape
            u = torch.rand(shape, device=device)
            p_het = max(0.0, float(hetero_drop_prob))
            p_one = max(0.0, float(single_sample_prob))

            drop_hetero = eligible & (u < p_het)
            drop_single = eligible & (u >= p_het) & (u < p_het + p_one)
            if drop_hetero.any() or drop_single.any():
                tok_aug = tok.clone()
                gf_aug = gf.clone()
                has_next = tmask & (tok_aug[..., 6] > 0.5)

                if drop_hetero.any():
                    frac = 0.08 + 0.17 * torch.rand(shape, device=device, dtype=dtype)
                    gf_aug[..., 1] = torch.where(
                        drop_hetero, torch.zeros_like(gf_aug[..., 1]), gf_aug[..., 1]
                    )
                    gf_aug[..., 2] = torch.where(drop_hetero, frac, gf_aug[..., 2])
                    j_mask_h = drop_hetero.unsqueeze(-1) & has_next
                    tok_aug[..., 11] = torch.where(
                        j_mask_h, frac.unsqueeze(-1).expand_as(tok_aug[..., 11]), tok_aug[..., 11]
                    )

                if drop_single.any():
                    zeros = torch.zeros_like(gf_aug[..., 1])
                    ones = torch.ones_like(gf_aug[..., 2])
                    gf_aug[..., 1] = torch.where(drop_single, zeros, gf_aug[..., 1])
                    gf_aug[..., 2] = torch.where(drop_single, ones, gf_aug[..., 2])
                    gf_aug[..., 5] = torch.where(drop_single, ones, gf_aug[..., 5])
                    gf_aug[..., 20] = torch.where(drop_single, zeros, gf_aug[..., 20])
                    if gf_aug.shape[-1] > 47:
                        n1_val = torch.full_like(gf_aug[..., 47], math.log1p(1.0))
                        gf_aug[..., 47] = torch.where(drop_single, n1_val, gf_aug[..., 47])
                    j_mask_s = drop_single.unsqueeze(-1) & has_next
                    tok_aug[..., 11] = torch.where(
                        j_mask_s, torch.ones_like(tok_aug[..., 11]), tok_aug[..., 11]
                    )

    # Parts 3 & 4: Sparse long-read dropout & null LR flag augmentation
    p_lr_loc = max(0.0, float(lr_locus_drop_prob))
    p_lr_cand = max(0.0, float(lr_sparse_drop_prob))
    p_lr_null = max(0.0, float(lr_null_flag_prob))
    if gf_aug.shape[-1] > 33 and (p_lr_loc > 0.0 or p_lr_cand > 0.0 or p_lr_null > 0.0):
        has_lr_cand = lmask & (gf_aug[..., 33] >= 0.5)
        has_lr_locus = has_lr_cand.any(dim=-1, keepdim=True)
        b_shape = gf_aug.shape[:-2] + (1,)

        if p_lr_loc > 0.0 and has_lr_cand.any():
            drop_lr_locus = has_lr_cand & (torch.rand(b_shape, device=device) < p_lr_loc)
        else:
            drop_lr_locus = torch.zeros_like(lmask)

        if p_lr_cand > 0.0 and has_lr_cand.any():
            drop_lr_cand = (
                has_lr_cand
                & (~drop_lr_locus)
                & (gf_aug[..., 32] > 0.0)
                & (torch.rand(lmask.shape, device=device) < p_lr_cand)
            )
        else:
            drop_lr_cand = torch.zeros_like(lmask)

        drop_lr = drop_lr_locus | drop_lr_cand

        if p_lr_null > 0.0:
            set_null_lr = (
                lmask
                & (~has_lr_locus)
                & (gf_aug[..., 32] <= 0.0)
                & (torch.rand(b_shape, device=device) < p_lr_null)
            )
        else:
            set_null_lr = torch.zeros_like(lmask)

        if drop_lr.any() or set_null_lr.any():
            if gf_aug is gf:
                gf_aug = gf.clone()
            if drop_lr.any():
                gf_aug[..., 32] = torch.where(
                    drop_lr, torch.zeros_like(gf_aug[..., 32]), gf_aug[..., 32]
                )
            if set_null_lr.any():
                gf_aug[..., 33] = torch.where(
                    set_null_lr, torch.ones_like(gf_aug[..., 33]), gf_aug[..., 33]
                )

    return tok_aug, gf_aug


def augment_depth_and_modality_batch(
    tok: torch.Tensor,
    tmask: torch.Tensor,
    gf: torch.Tensor,
    lmask: torch.Tensor,
    sw: torch.Tensor,
    *,
    depth_drop_prob: float = 0.0,
    nascent_drop_prob: float = 0.0,
    fasta_drop_prob: float = 0.0,
    tpm_scale_prob: float = 0.0,
    tpm_scale_lo: float = 0.20,
    tpm_scale_hi: float = 30.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Locus-coherent depth-dropout, modality-dropout, and TPM-scale augmentations for unified PathScorerNet.

    1. Depth-dropout (`depth_drop_prob`): thins a whole locus by a log-uniform factor
       `f in [0.02, 0.50]` while keeping library-size-normalized TPM ratios coherent:
       - Thins raw internal junction read counts `tok[7] = log1p(max(1, expm1(tok[7]) * f))`
       - Attenuates overhang entropy `tok[8]` when thinned junction counts fall below 5 reads
       - Mildly attenuates phasing `tok[10]` & `g[7]` when `f < 0.15`
       - Scales MDL removal gain `g[6]` via `asinh(sinh(g[6]) * f).clamp(-15, 15)`
       - Adds mild shallow-depth coverage noise on `tok[1]`, `g[3]`, `g[4]` and mild boundary
         attenuation on `g[9], g[10]` when `f < 0.10`
       - Scales extended `g[36]` (`log1p_active_depth`) by `f` when present (`global_dim >= 37`).
    2. Nascent modality dropout (`nascent_drop_prob`): zeroes `g[13..18]` and `g[34..36]`
       on nascent-enabled loci (`g[17] >= 0.5`).
    3. FASTA modality dropout (`fasta_drop_prob`): zeroes `g[11], g[12], g[18]` and `tok[9]`
       (`junc_canonical_logodds`) on FASTA-enabled loci (`g[18] >= 0.5`).
    4. Locus-coherent TPM scale jitter (`tpm_scale_prob`): multiplies `expm1(g[0])` and
       `expm1(g[1])` by a shared per-locus log-uniform factor `s in [0.20, 30.0]`, preserving
       within-locus sibling and replicate TPM ratios while making PathScorerNet invariant to
       genome size (human vs fly/worm), chromosome-subset slicing, and low-complexity TPM inflation.
    """
    p_depth = max(0.0, float(depth_drop_prob))
    p_nasc = max(0.0, float(nascent_drop_prob))
    p_fasta = max(0.0, float(fasta_drop_prob))
    p_tpm = max(0.0, float(tpm_scale_prob))
    if p_depth <= 0.0 and p_nasc <= 0.0 and p_fasta <= 0.0 and p_tpm <= 0.0:
        return tok, gf

    tok_aug = tok
    gf_aug = gf
    device = gf.device
    dtype = gf.dtype
    b_shape = gf.shape[:-2] + (1,)

    # 1. Locus-coherent depth dropout (2%..50% thinning)
    if p_depth > 0.0 and gf.shape[-1] >= 11 and tok.shape[-1] >= 11:
        active_cand = lmask & (sw > 0.0)
        drop_loc = (torch.rand(b_shape, device=device) < p_depth) & active_cand.any(
            dim=-1, keepdim=True
        )
        if drop_loc.any():
            tok_aug = tok_aug.clone()
            gf_aug = gf_aug.clone()
            # Log-uniform thinning factor f in [0.02, 0.50] per locus
            log_f = math.log(0.02) + (math.log(0.50) - math.log(0.02)) * torch.rand(
                b_shape, device=device, dtype=torch.float32
            )
            f_loc = torch.exp(log_f)  # [B, 1]
            cand_mask = drop_loc & lmask  # [B, M]

            # Thin internal junction support tok[7] and overhang entropy tok[8]
            has_junc = cand_mask.unsqueeze(-1) & tmask & (tok_aug[..., 6] > 0.5) & (tok_aug[..., 7] > 0.0)
            if has_junc.any():
                j_raw = torch.expm1(tok_aug[..., 7].float().clamp(min=0.0))
                f_tok = f_loc.unsqueeze(-1).expand_as(j_raw)
                # Mild multiplicative Poisson jitter around f * j_raw
                jitter = 0.80 + 0.40 * torch.rand_like(j_raw)
                j_new = torch.clamp(j_raw * f_tok * jitter, min=1.0)
                tok_aug[..., 7] = torch.where(
                    has_junc, torch.log1p(j_new).to(dtype), tok_aug[..., 7]
                )
                ent_scale = torch.where(
                    j_new < 5.0,
                    torch.clamp((j_new / j_raw.clamp(min=1.0)).pow(0.25), min=0.25, max=1.0),
                    torch.ones_like(j_new),
                )
                tok_aug[..., 8] = torch.where(
                    has_junc, (tok_aug[..., 8].float() * ent_scale).to(dtype), tok_aug[..., 8]
                )

            # Mildly thin paired-end phasing at very shallow depth (f < 0.15)
            shallow_loc = drop_loc & (f_loc < 0.15)
            if shallow_loc.any():
                sh_junc = (shallow_loc & lmask).unsqueeze(-1) & tmask & (tok_aug[..., 6] > 0.5)
                p_scale = 0.50 + 0.50 * torch.rand(cand_mask.shape, device=device, dtype=torch.float32)
                tok_aug[..., 10] = torch.where(
                    sh_junc,
                    (tok_aug[..., 10].float() * p_scale.unsqueeze(-1)).to(dtype),
                    tok_aug[..., 10],
                )
                sh_me = shallow_loc & lmask & (tmask.sum(dim=-1) >= 3)
                gf_aug[..., 7] = torch.where(
                    sh_me, (gf_aug[..., 7].float() * p_scale).to(dtype), gf_aug[..., 7]
                )

            # Scale signed delta_mdl g[6] linearly with depth factor f
            raw_mdl = torch.sinh(gf_aug[..., 6].float().clamp(-14.0, 14.0))
            new_g6 = torch.asinh(raw_mdl * f_loc).clamp(-15.0, 15.0)
            gf_aug[..., 6] = torch.where(cand_mask, new_g6.to(dtype), gf_aug[..., 6])

            # Mild shallow-depth coverage noise on normalized coverage features
            cov_jit = (0.80 + 0.40 * torch.rand(cand_mask.shape, device=device, dtype=torch.float32))
            for gi in (3, 4):
                c_val = torch.expm1(gf_aug[..., gi].float().clamp(min=0.0))
                gf_aug[..., gi] = torch.where(
                    cand_mask, torch.log1p((c_val * cov_jit).clamp(min=0.0)).to(dtype), gf_aug[..., gi]
                )
            tok_cov_mask = cand_mask.unsqueeze(-1) & tmask
            t_cov = torch.expm1(tok_aug[..., 1].float().clamp(min=0.0))
            t_jit = 0.80 + 0.40 * torch.rand_like(t_cov)
            tok_aug[..., 1] = torch.where(
                tok_cov_mask,
                torch.log1p((t_cov * t_jit).clamp(min=0.0)).to(dtype),
                tok_aug[..., 1],
            )

            # Ultra-low depth boundary peak attenuation (f < 0.10)
            ultra_loc = drop_loc & (f_loc < 0.10)
            if ultra_loc.any():
                u_cand = ultra_loc & lmask
                b_scale = 0.70 + 0.30 * torch.rand(cand_mask.shape, device=device, dtype=torch.float32)
                gf_aug[..., 9] = torch.where(
                    u_cand, (gf_aug[..., 9].float() * b_scale).to(dtype), gf_aug[..., 9]
                )
                gf_aug[..., 10] = torch.where(
                    u_cand, (gf_aug[..., 10].float() * b_scale).to(dtype), gf_aug[..., 10]
                )

            # Extended active_depth (slot 36) & SNV haplotype support (slot 41) scale with depth factor f
            if gf_aug.shape[-1] > 36:
                reads_m = torch.expm1(gf_aug[..., 36].float().clamp(min=0.0))
                gf_aug[..., 36] = torch.where(
                    cand_mask,
                    torch.log1p((reads_m * f_loc).clamp(min=0.0)).to(dtype),
                    gf_aug[..., 36],
                )
            if gf_aug.shape[-1] > 41:
                snv_sup = torch.expm1(gf_aug[..., 41].float().clamp(min=0.0))
                gf_aug[..., 41] = torch.where(
                    cand_mask,
                    torch.log1p((snv_sup * f_loc).clamp(min=0.0)).to(dtype),
                    gf_aug[..., 41],
                )

    # 2. Nascent modality dropout
    if p_nasc > 0.0 and gf_aug.shape[-1] > 17:
        has_nasc_cand = lmask & (gf_aug[..., 17] >= 0.5)
        drop_nasc = has_nasc_cand & (torch.rand(b_shape, device=device) < p_nasc)
        if drop_nasc.any():
            if gf_aug is gf:
                gf_aug = gf.clone()
            zeros = torch.zeros_like(gf_aug[..., 17])
            for gi in (13, 14, 15, 16, 17):
                gf_aug[..., gi] = torch.where(drop_nasc, zeros, gf_aug[..., gi])
            if gf_aug.shape[-1] > 35:
                gf_aug[..., 34] = torch.where(drop_nasc, zeros, gf_aug[..., 34])
                gf_aug[..., 35] = torch.where(drop_nasc, zeros, gf_aug[..., 35])

    # 3. FASTA modality dropout
    if p_fasta > 0.0 and gf_aug.shape[-1] > 18 and tok_aug.shape[-1] > 9:
        has_fa_cand = lmask & (gf_aug[..., 18] >= 0.5)
        drop_fa = has_fa_cand & (torch.rand(b_shape, device=device) < p_fasta)
        if drop_fa.any():
            if gf_aug is gf:
                gf_aug = gf.clone()
            if tok_aug is tok:
                tok_aug = tok.clone()
            zeros = torch.zeros_like(gf_aug[..., 18])
            for gi in (11, 12, 18):
                gf_aug[..., gi] = torch.where(drop_fa, zeros, gf_aug[..., gi])
            if gf_aug.shape[-1] > 43:
                for gi in (40, 41, 43):
                    gf_aug[..., gi] = torch.where(drop_fa, zeros, gf_aug[..., gi])
            fa_tok_mask = drop_fa.unsqueeze(-1) & tmask
            tok_aug[..., 9] = torch.where(
                fa_tok_mask, torch.zeros_like(tok_aug[..., 9]), tok_aug[..., 9]
            )

    # 4. Locus-coherent TPM scale jitter (invariant to genome size / contig subset / complexity)
    if p_tpm > 0.0 and gf_aug.shape[-1] >= 2:
        active_cand = lmask & (sw > 0.0)
        scale_loc = (torch.rand(b_shape, device=device) < p_tpm) & active_cand.any(
            dim=-1, keepdim=True
        )
        if scale_loc.any():
            if gf_aug is gf:
                gf_aug = gf.clone()
            lo_s = max(1e-3, float(tpm_scale_lo))
            hi_s = max(lo_s * 1.01, float(tpm_scale_hi))
            log_s = math.log(lo_s) + (math.log(hi_s) - math.log(lo_s)) * torch.rand(
                b_shape, device=device, dtype=torch.float32
            )
            s_loc = torch.exp(log_s)  # [B, 1]
            cand_mask = scale_loc & lmask
            for gi in (0, 1):
                tpm_raw = torch.expm1(gf_aug[..., gi].float().clamp(min=0.0))
                scaled = torch.log1p((tpm_raw * s_loc).clamp(min=0.0))
                gf_aug[..., gi] = torch.where(
                    cand_mask & (gf_aug[..., gi] > 0.0), scaled.to(dtype), gf_aug[..., gi]
                )

    return tok_aug, gf_aug


def se_delta_mdl_monotonicity_loss(
    model: PathScorerNet,
    tok: torch.Tensor,
    tmask: torch.Tensor,
    gf: torch.Tensor,
    lmask: torch.Tensor,
    sw: torch.Tensor,
    raw_logit: torch.Tensor,
    *,
    pair_rel: Optional[torch.Tensor] = None,
    delta_lo: float = 1.0,
    delta_hi: float = 5.0,
    min_g6: float = 1.5,
    freeze_backbone: bool = False,
) -> torch.Tensor:
    """Pairwise monotonicity hinge enforcing non-decreasing `se_head` logit w.r.t. signed `asinh` `g[6]`.

    Focuses strictly on expressed SE candidates (`g[6] >= min_g6`, falling back to all active SE)
    and clamps shifted `g[6]` to the signed `asinh` domain `[-15.0, 15.0]`.
    """
    is_se = lmask & (tmask.sum(dim=-1) <= 1) & (sw > 0.0)
    if gf.shape[-1] <= 6:
        return raw_logit.sum() * 0.0
    expr_se = is_se & (gf[..., 6] >= float(min_g6))
    if not expr_se.any():
        expr_se = is_se
    if not expr_se.any():
        return raw_logit.sum() * 0.0
    # Slice strictly to loci containing at least one active SE candidate and trim M/K padding
    locus_has_se = expr_se.any(dim=-1)
    lmask_sub = lmask[locus_has_se]
    m_sub = max(1, int(lmask_sub.any(dim=0).nonzero(as_tuple=False)[-1].item()) + 1)
    lmask_sub = lmask_sub[:, :m_sub]
    tmask_sub = tmask[locus_has_se, :m_sub]
    k_nonzero = tmask_sub.any(dim=(0, 1)).nonzero(as_tuple=False)
    k_sub = max(1, int(k_nonzero[-1].item()) + 1) if k_nonzero.numel() > 0 else 1
    tok_sub = tok[locus_has_se, :m_sub, :k_sub]
    tmask_sub = tmask_sub[:, :, :k_sub]
    gf_sub = gf[locus_has_se, :m_sub].clone()
    expr_se_sub = expr_se[locus_has_se, :m_sub]
    raw_base_sub = raw_logit[locus_has_se, :m_sub]
    pair_rel_sub = pair_rel[locus_has_se, :m_sub, :m_sub] if pair_rel is not None else None

    step = float(delta_lo) + (float(delta_hi) - float(delta_lo)) * torch.rand(
        expr_se_sub.shape, device=gf.device, dtype=gf.dtype
    )
    gf_sub[..., 6] = torch.where(
        expr_se_sub,
        torch.clamp(gf_sub[..., 6] + step, min=-15.0, max=15.0),
        gf_sub[..., 6],
    )
    if freeze_backbone:
        with torch.no_grad():
            h_hi = model.encode_locus_hidden(
                tok_sub,
                gf_sub,
                token_mask=tmask_sub,
                locus_mask=lmask_sub,
                pair_rel=pair_rel_sub,
            )
        raw_hi_sub, _ = model._apply_heads(h_hi, expr_se_sub, locus_mask=lmask_sub)
    else:
        raw_hi_sub, _ = model(
            tok_sub,
            gf_sub,
            token_mask=tmask_sub,
            locus_mask=lmask_sub,
            pair_rel=pair_rel_sub,
        )
    return F.relu(raw_base_sub[expr_se_sub].float() - raw_hi_sub[expr_se_sub].float()).mean()


def _weighted_soft_f1_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    if logits.numel() == 0:
        return logits.sum().float() * 0.0
    w = weights.to(dtype=torch.float32)
    t = targets.to(dtype=torch.float32)
    pos_sum = (w * t).sum()
    probs = torch.sigmoid(logits.float())
    tp_soft = (w * probs * t).sum()
    denom = (w * probs).sum() + pos_sum + 1e-4
    has_pos = pos_sum > 0.0
    safe_denom = torch.where(has_pos, denom, torch.ones_like(denom))
    soft_f1 = 1.0 - ((2.0 * tp_soft + 1e-4) / safe_denom)
    return torch.where(has_pos, soft_f1, logits.new_zeros((), dtype=torch.float32))


def scorer_locus_loss(
    adj_logits: torch.Tensor,
    targets: torch.Tensor,
    locus_mask: torch.Tensor,
    *,
    sample_weights: Optional[torch.Tensor] = None,
    token_mask: Optional[torch.Tensor] = None,
    global_feats: Optional[torch.Tensor] = None,
    tokens: Optional[torch.Tensor] = None,
    gamma: float = 1.5,
    pos_weight: float = 1.5,
    se_pos_weight: float = 5.0,
    se_loss_weight: float = 0.35,
    soft_f1_weight: float = 0.5,
    rank_weight: float = 0.4,
    rank_margin: float = 1.5,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Dual-head masked Focal BCE + Soft-F1 + Intra-Locus Margin Ranking.

    Candidates with `sample_weight == 0.0` (PacBio novel chains & partial SE overlaps)
    are masked out completely and contribute exact zero gradient.
    """
    eff_w = (
        torch.ones_like(targets)
        if sample_weights is None
        else torch.clamp(sample_weights.to(dtype=targets.dtype), min=0.0)
    )
    active_mask = locus_mask & (eff_w > 0.0)

    if token_mask is not None:
        is_se = token_mask.sum(dim=-1) <= 1
    elif global_feats is not None:
        is_se = global_feats[..., 19] >= 0.5
    else:
        is_se = torch.zeros_like(locus_mask)

    multi_mask = active_mask & (~is_se)
    se_mask = active_mask & is_se

    loss_multi = adj_logits.new_zeros(())
    loss_focal_m = adj_logits.new_zeros(())
    loss_f1_m = adj_logits.new_zeros(())
    if multi_mask.any():
        adj_m = adj_logits[multi_mask]
        y_m = targets[multi_mask]
        w_m = eff_w[multi_mask]
        loss_focal_m = class_balanced_focal_bce(
            adj_m, y_m, weights=w_m, gamma=gamma, pos_weight=pos_weight
        )
        loss_f1_m = _weighted_soft_f1_loss(adj_m, y_m, w_m)
        loss_multi = loss_focal_m + soft_f1_weight * loss_f1_m

    loss_se = adj_logits.new_zeros(())
    loss_focal_se = adj_logits.new_zeros(())
    loss_f1_se = adj_logits.new_zeros(())
    if se_mask.any():
        adj_se = adj_logits[se_mask]
        y_se = targets[se_mask]
        w_se_base = eff_w[se_mask]
        n_se_pos = float((y_se >= 0.5).sum().item())
        n_se_neg = float((y_se < 0.5).sum().item())
        eff_se_pw = (
            max(float(se_pos_weight), min(8.0, n_se_neg / max(1.0, n_se_pos)))
            if n_se_pos > 0.0
            else float(se_pos_weight)
        )
        tok_se = tokens[se_mask] if tokens is not None else None
        gf_se = global_feats[se_mask] if global_feats is not None else None
        mine_mult = _compute_se_hard_neg_multipliers(adj_se, y_se, tok_se, gf_se)
        w_se = w_se_base * mine_mult
        loss_focal_se = class_balanced_focal_bce(
            adj_se, y_se, weights=w_se, gamma=gamma, pos_weight=eff_se_pw
        )
        loss_f1_se = _weighted_soft_f1_loss(adj_se, y_se, w_se_base)
        loss_se = loss_focal_se + soft_f1_weight * loss_f1_se

    loss_rank = adj_logits.new_zeros(())
    if rank_weight > 0.0 and adj_logits.ndim == 2:
        pos_mask = active_mask & (targets >= 0.5)
        neg_mask = active_mask & (targets < 0.5)
        has_both = pos_mask.any(dim=1) & neg_mask.any(dim=1)
        if has_both.any():
            adj_hb = adj_logits[has_both]
            pm_hb = pos_mask[has_both]
            nm_hb = neg_mask[has_both]
            pair_mask = pm_hb.unsqueeze(2) & nm_hb.unsqueeze(1)
            diff = adj_hb.unsqueeze(2) - adj_hb.unsqueeze(1)
            pair_loss = F.softplus(rank_margin - diff) * pair_mask.to(dtype=adj_hb.dtype)
            pair_counts = pair_mask.sum(dim=(1, 2)).to(dtype=adj_hb.dtype).clamp(min=1.0)
            loss_rank = (pair_loss.sum(dim=(1, 2)) / pair_counts).mean()

    total = loss_multi + float(se_loss_weight) * loss_se + float(rank_weight) * loss_rank
    parts = {
        "focal": float((loss_focal_m + loss_focal_se).item()),
        "soft_f1": float((loss_f1_m + loss_f1_se).item()),
        "rank": float(loss_rank.item()),
        "multi_loss": float(loss_multi.item()),
        "se_loss": float(loss_se.item()),
    }
    return total, parts


def collect_val_logits(
    model: PathScorerNet,
    val_loader: DataLoader,
    device: torch.device,
    *,
    return_strata: bool = False,
):
    model.eval()
    raw_l, bg_l, y_l, se_l, w_l = [], [], [], [], []
    with torch.no_grad():
        for batch in val_loader:
            if len(batch) >= 6:
                tok, tmask, gf, bgr, y, lmask = batch[:6]
                sw = batch[6] if len(batch) >= 7 else torch.ones_like(y)
                pr = batch[7].to(device) if len(batch) >= 8 else None
                raw, _ = model(
                    tok.to(device),
                    gf.to(device),
                    token_mask=tmask.to(device),
                    locus_mask=lmask.to(device),
                    pair_rel=pr,
                )
                valid_np = lmask.numpy()
                is_se_t = tmask.sum(dim=-1) <= 1
                raw_l.append(raw.cpu().numpy()[valid_np])
                bg_l.append(bgr.numpy()[valid_np])
                y_l.append(y.numpy()[valid_np])
                se_l.append(is_se_t.numpy()[valid_np])
                w_l.append(sw.numpy()[valid_np])
            else:
                tok, mask, gf, bgr, y = batch
                raw, _ = model(tok.to(device), gf.to(device), token_mask=mask.to(device))
                is_se_t = mask.sum(dim=-1) <= 1
                raw_l.append(raw.cpu().numpy())
                bg_l.append(bgr.numpy())
                y_l.append(y.numpy())
                se_l.append(is_se_t.numpy())
                w_l.append(np.ones_like(y.numpy()))
    raw_arr = np.concatenate(raw_l, axis=0).astype(np.float64)
    bg_arr = np.concatenate(bg_l, axis=0).astype(np.float64)
    y_arr = np.concatenate(y_l, axis=0).astype(np.float64)
    if not return_strata:
        return raw_arr, bg_arr, y_arr
    se_arr = np.concatenate(se_l, axis=0).astype(bool)
    w_arr = np.concatenate(w_l, axis=0).astype(np.float64)
    return raw_arr, bg_arr, y_arr, se_arr, w_arr


def fit_temperature_val(
    raw_logits: np.ndarray,
    bg_ratios: np.ndarray,
    labels: np.ndarray,
    sample_weights: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    """Optimize scalar T* strictly on Val (chr8, chr12) minimizing adjusted NLL."""
    if sample_weights is not None:
        valid = np.asarray(sample_weights) > 0.0
        raw_logits = raw_logits[valid]
        bg_ratios = bg_ratios[valid]
        labels = labels[valid]
    if raw_logits.size == 0:
        return 1.0, 0.0

    bg_shift = np.log(np.maximum(1.0, bg_ratios))

    def nll_fn(log_t: float) -> float:
        t = max(MIN_TEMPERATURE, math.exp(log_t))
        adj = raw_logits / t - bg_shift
        # Numerically stable softplus NLL: softplus(adj) - y * adj
        loss = np.logaddexp(0.0, adj) - labels * adj
        return float(np.mean(loss))

    # L-BFGS refinement in PyTorch + Brent bracketed verification
    with torch.enable_grad():
        raw_t = torch.tensor(raw_logits, dtype=torch.float64)
        shift_t = torch.tensor(bg_shift, dtype=torch.float64)
        y_t = torch.tensor(labels, dtype=torch.float64)
        log_temp = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))
        lbfgs = torch.optim.LBFGS([log_temp], lr=0.25, max_iter=60, line_search_fn="strong_wolfe")

        def closure() -> torch.Tensor:
            lbfgs.zero_grad()
            temp = torch.clamp(torch.exp(log_temp), min=MIN_TEMPERATURE, max=50.0)
            adj = raw_t / temp - shift_t
            nll = F.binary_cross_entropy_with_logits(adj, y_t)
            nll.backward()
            return nll

        lbfgs.step(closure)
        t_lbfgs = float(torch.clamp(torch.exp(log_temp), min=MIN_TEMPERATURE, max=50.0).item())
    nll_lbfgs = nll_fn(math.log(t_lbfgs))

    if minimize_scalar is not None:
        res = minimize_scalar(nll_fn, bounds=(math.log(0.05), math.log(20.0)), method="bounded")
        t_brent = float(max(MIN_TEMPERATURE, math.exp(float(res.x))))
        nll_brent = float(res.fun)
    else:
        # Pure-Python golden-section search on strictly convex 1D NLL bracket
        a, b = math.log(0.05), math.log(20.0)
        inv_phi = (math.sqrt(5.0) - 1.0) * 0.5
        c = b - inv_phi * (b - a)
        d = a + inv_phi * (b - a)
        fc, fd = nll_fn(c), nll_fn(d)
        for _ in range(64):
            if fc < fd:
                b, d, fd = d, c, fc
                c = b - inv_phi * (b - a)
                fc = nll_fn(c)
            else:
                a, c, fc = c, d, fd
                d = a + inv_phi * (b - a)
                fd = nll_fn(d)
        x_best = 0.5 * (a + b)
        t_brent = float(max(MIN_TEMPERATURE, math.exp(x_best)))
        nll_brent = nll_fn(x_best)

    if nll_brent <= nll_lbfgs:
        return t_brent, nll_brent
    return t_lbfgs, nll_lbfgs


def evaluate_scorer(
    model: PathScorerNet,
    val_loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    raw, bgr, y, is_se, sw = collect_val_logits(model, val_loader, device, return_strata=True)
    valid = sw > 0.0
    raw = raw[valid]
    bgr = bgr[valid]
    y = y[valid]
    is_se = is_se[valid]

    temp = float(max(MIN_TEMPERATURE, float(model.temperature.item())))
    se_temp = (
        float(max(MIN_TEMPERATURE, float(model.se_temperature.item())))
        if (model.use_se_head and model.se_temperature is not None)
        else temp
    )
    temps = np.where(is_se, se_temp, temp)
    adj = raw / temps - np.log(np.maximum(1.0, bgr))
    probs = 1.0 / (1.0 + np.exp(-np.clip(adj, -40.0, 40.0)))
    nll = float(np.mean(np.logaddexp(0.0, adj) - y * adj)) if raw.size > 0 else 0.0

    def _f1_subset(mask: np.ndarray) -> float:
        if not np.any(mask):
            return 0.0
        p_s = probs[mask] >= 0.5
        g_s = y[mask] >= 0.5
        tp = int(np.sum(p_s & g_s))
        fp = int(np.sum(p_s & ~g_s))
        fn = int(np.sum(~p_s & g_s))
        return (2.0 * tp) / max(1, 2 * tp + fp + fn)

    def _auc_pr_subset(mask: np.ndarray) -> float:
        if not np.any(mask):
            return 0.0
        g_s = y[mask] >= 0.5
        n_pos = int(np.sum(g_s))
        if n_pos == 0:
            return 0.0
        order = np.argsort(-probs[mask], kind="mergesort")
        tp_cum = np.cumsum(g_s[order]).astype(np.float64)
        ranks = np.arange(1, len(order) + 1, dtype=np.float64)
        prec = tp_cum / ranks
        return float(np.sum(prec[g_s[order]]) / float(n_pos))

    pred = probs >= 0.5
    gold = y >= 0.5
    all_mask = np.ones_like(y, dtype=bool)
    f1 = _f1_subset(all_mask)
    acc = float(np.mean(pred == gold)) if raw.size > 0 else 0.0
    return {
        "val_nll": nll,
        "val_auc_pr": _auc_pr_subset(all_mask),
        "val_multi_auc_pr": _auc_pr_subset(~is_se),
        "val_f1": f1,
        "val_multi_f1": _f1_subset(~is_se),
        "val_se_f1": _f1_subset(is_se),
        "val_se_auc_pr": _auc_pr_subset(is_se),
        "val_acc": acc,
        "temperature": temp,
        "se_temperature": se_temp,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Train PathScorerNet (36-dim Dual-Head Pair-Biased Locus Set-Transformer) + optimize T*/se_T* on Val (chr8, chr12).")
    parser.add_argument("--shard-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-loci", type=int, default=24, help="Target loci per batch (default: 24)")
    parser.add_argument("--max-batch-cands", type=int, default=384, help="Max candidates per batch (default: 384)")
    parser.add_argument("--max-locus-cands", type=int, default=128, help="Max candidates per locus chunk (default: 128)")
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--pos-weight", type=float, default=1.5, help="Positive class weight in focal BCE (default: 1.5)")
    parser.add_argument("--se-pos-weight", type=float, default=5.0, help="Min positive class weight for SE head (default: 5.0)")
    parser.add_argument("--se-loss-weight", type=float, default=0.35, help="Loss weight for decoupled SE head (default: 0.35)")
    parser.add_argument("--se-mono-weight", type=float, default=0.25, help="Monotonicity hinge weight on SE g[6] delta_mdl (default: 0.25)")
    parser.add_argument("--se-nonpolya-drop-prob", type=float, default=0.25, help="SE N=2 non-polyA g[1] dropout prob (default: 0.25)")
    parser.add_argument("--se-bound-drop-prob", type=float, default=0.20, help="SE high-contrast p_tss/p_tes dropout prob (default: 0.20)")
    parser.add_argument("--me-hetero-drop-prob", type=float, default=0.20, help="ME 1-of-N heterogeneous tissue dropout prob (default: 0.20)")
    parser.add_argument("--me-single-sample-prob", type=float, default=0.15, help="ME N=1 single-sample simulation prob (default: 0.15)")
    parser.add_argument("--lr-sparse-drop-prob", "--lr-sparse-drop", dest="lr_sparse_drop_prob", type=float, default=0.50, help="Per-candidate sparse long-read g[32] dropout prob on LR cohorts (default: 0.50)")
    parser.add_argument("--lr-locus-drop-prob", type=float, default=0.25, help="Per-locus whole-locus long-read g[32] dropout prob on LR cohorts (default: 0.25)")
    parser.add_argument("--lr-null-flag-prob", type=float, default=0.50, help="Per-locus prob to set g[33]=1 with g[32]=0 on non-LR cohorts (default: 0.50)")
    parser.add_argument("--depth-drop-prob", "--depth-drop", dest="depth_drop_prob", type=float, default=0.0, help="Locus-coherent depth-dropout (2%%..50%% thinning) prob (default: 0.0)")
    parser.add_argument("--rna-drop-prob", "--rna-drop", dest="rna_drop_prob", type=float, default=None, help="Unified RNA sample/modality dropout knob (sets hetero/single-sample + nascent/FASTA dropout)")
    parser.add_argument("--nascent-drop-prob", type=float, default=0.0, help="Per-locus nascent modality dropout prob (default: 0.0)")
    parser.add_argument("--fasta-drop-prob", type=float, default=0.0, help="Per-locus FASTA modality dropout prob (default: 0.0)")
    parser.add_argument("--tpm-scale-prob", type=float, default=0.0, help="Per-locus TPM scale jitter prob for genome-size/contig-subset invariance (default: 0.0)")
    parser.add_argument("--tpm-scale-lo", type=float, default=0.20, help="Lower multiplicative bound for --tpm-scale-prob (default: 0.20)")
    parser.add_argument("--tpm-scale-hi", type=float, default=30.0, help="Upper multiplicative bound for --tpm-scale-prob (default: 30.0)")
    parser.add_argument("--full-depth-weight", type=float, default=1.0, help="Extra loss weight multiplier for full-depth (g[36] >= 1.4) candidates (default: 1.0)")
    parser.add_argument("--two-exon-full-weight", type=float, default=1.0, help="Extra loss weight multiplier for full-depth 2-exon candidates (default: 1.0)")
    parser.add_argument("--reset-lr-flag-weight", action="store_true", help="Zero mlp_in column for g[33] (has_long_reads) after --init-from warm-start")
    parser.add_argument("--focal-gamma", type=float, default=1.5, help="Focal gamma (default: 1.5)")
    parser.add_argument("--soft-f1-weight", type=float, default=0.5, help="Differentiable Soft-F1 loss weight (default: 0.5)")
    parser.add_argument("--rank-weight", type=float, default=0.4, help="Intra-locus ranking margin loss weight (default: 0.4)")
    parser.add_argument("--rank-margin", type=float, default=1.5, help="Intra-locus ranking logit margin (default: 1.5)")
    parser.add_argument("--base-aux-weight", type=float, default=0.20, help="Auxiliary loss weight on base_logit when --locus-comp is enabled (default: 0.20)")
    parser.add_argument("--unified", action="store_true", help="Enable unified v2.0 PathScorerNet (--multiview-pool --locus-layers 2 --locus-comp)")
    parser.add_argument("--multiview-pool", action="store_true", help="Enable multi-view exon/junction pooling (attn + masked internal-junction min + first/last exon)")
    parser.add_argument("--locus-layers", type=int, default=1, help="Number of stacked pairwise-biased locus Set-Transformer layers (default: 1, unified: 2)")
    parser.add_argument("--locus-comp", action="store_true", help="Enable end-to-end residual locus-relative competition head")
    parser.add_argument("--no-se-head", action="store_true", help="Disable dedicated SE head (single-head compatibility mode)")
    parser.add_argument("--no-pair-bias", action="store_true", help="Disable pairwise structural attention bias in locus_enc (ablation/compat)")
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261217)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--init-from", type=Path, default=None, help="Warm-start weights from a .pt checkpoint or .bin CFLW file with fresh optimizer")
    parser.add_argument("--freeze-backbone-for-se", action="store_true", help="Freeze shared encoder and multi-exon head; train only se_head parameters")
    parser.add_argument("--reinit-se-head", action="store_true", help="Re-initialize se_head layers after --init-from (used with --freeze-backbone-for-se)")
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args(argv)

    if args.unified:
        args.multiview_pool = True
        if args.locus_layers < 2:
            args.locus_layers = 2
        args.locus_comp = True
    if args.rna_drop_prob is not None:
        r = max(0.0, min(1.0, float(args.rna_drop_prob)))
        args.me_hetero_drop_prob = r
        args.me_single_sample_prob = min(0.5, 0.75 * r)
        args.nascent_drop_prob = max(float(args.nascent_drop_prob), r)
        args.fasta_drop_prob = max(float(args.fasta_drop_prob), 0.5 * r)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_shards = sorted(args.shard_dir.glob("scorer_train_*.npz"))
    val_shards = sorted(args.shard_dir.glob("scorer_val_*.npz"))
    if not train_shards or not val_shards:
        raise FileNotFoundError(f"Expected scorer_train_*.npz and scorer_val_*.npz in {args.shard_dir}")

    train_ds = ScorerShardDataset(train_shards, "train")
    val_ds = ScorerShardDataset(val_shards, "val")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    use_amp = (device.type == "cuda") and (not args.no_amp)
    amp_dtype = (
        torch.bfloat16
        if (use_amp and torch.cuda.is_bf16_supported())
        else torch.float16
    )
    use_grad_scaler = use_amp and (amp_dtype == torch.float16)
    pin = device.type == "cuda"

    train_sampler = LocusBatchSampler(
        train_ds.locus_groups,
        sample_num_exons=train_ds.sample_num_exons,
        batch_loci=args.batch_loci,
        max_locus_cands=args.max_locus_cands,
        max_batch_cands=args.max_batch_cands,
        shuffle=True,
        seed=args.seed,
    )
    val_sampler = LocusBatchSampler(
        val_ds.locus_groups,
        sample_num_exons=val_ds.sample_num_exons,
        batch_loci=args.batch_loci,
        max_locus_cands=args.max_locus_cands,
        max_batch_cands=args.max_batch_cands,
        shuffle=False,
        seed=args.seed,
    )

    train_loader = DataLoader(
        train_ds,
        batch_sampler=train_sampler,
        collate_fn=_CachedLocusCollate(train_ds.locus_pair_rel),
        num_workers=args.num_workers,
        pin_memory=pin,
        persistent_workers=(args.num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_sampler=val_sampler,
        collate_fn=_CachedLocusCollate(val_ds.locus_pair_rel),
        num_workers=args.num_workers,
        pin_memory=pin,
        persistent_workers=(args.num_workers > 0),
    )

    model = PathScorerNet(
        use_se_head=not args.no_se_head,
        use_pair_bias=not args.no_pair_bias,
        global_dim=train_ds.global_dim,
        use_multiview_pool=bool(args.multiview_pool),
        num_locus_layers=int(args.locus_layers),
        use_locus_comp=bool(args.locus_comp),
    ).to(device)
    if args.init_from is not None and args.init_from.exists() and args.resume is None:
        if args.init_from.suffix == ".bin":
            from training.weight_io import load_cflw_fp16

            init_sd = {k: v.float() for k, v in load_cflw_fp16(args.init_from).items()}
            # Reset folded calibration temperatures to 1.0 before fine-tuning
            if "temperature" in init_sd and not args.freeze_backbone_for_se:
                init_sd["temperature"] = torch.ones_like(init_sd["temperature"])
            if "se_temperature" in init_sd:
                init_sd["se_temperature"] = torch.ones_like(init_sd["se_temperature"])
        else:
            init_ckpt = torch.load(args.init_from, map_location=device, weights_only=True)
            init_sd = init_ckpt["model_state"] if isinstance(init_ckpt, dict) and "model_state" in init_ckpt else init_ckpt
        # Filter out shape-mismatched tensors (e.g. mlp_in.weight when upgrading single-view -> multi-view or 36 -> 48)
        cur_sd = model.state_dict()
        compat_sd = {
            k: v for k, v in init_sd.items() if k in cur_sd and tuple(v.shape) == tuple(cur_sd[k].shape)
        }
        model.load_state_dict(compat_sd, strict=False)
        print(
            f"[train_scorer] Warm-started {len(compat_sd)}/{len(cur_sd)} matching tensors from {args.init_from}",
            flush=True,
        )
        if args.reinit_se_head and model.se_head is not None:
            model.se_head.ln.reset_parameters()
            model.se_head.fc1.reset_parameters()
            model.se_head.out.reset_parameters()
            print("[train_scorer] Re-initialized se_head parameters", flush=True)
        if args.reset_lr_flag_weight and model.global_dim > 33:
            with torch.no_grad():
                model.mlp_in.weight[:, model.pool_dim + 33].zero_()
            print("[train_scorer] Reset mlp_in g[33] (has_long_reads) column to 0.0", flush=True)

    if args.freeze_backbone_for_se:
        if model.se_head is None:
            raise ValueError("--freeze-backbone-for-se requires use_se_head=True")
        for name, param in model.named_parameters():
            param.requires_grad_(name.startswith("se_head.") or name.startswith("se_comp_head."))
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        print(
            f"[train_scorer] Frozen backbone/ME head; training {sum(p.numel() for p in trainable_params)} se_head params only",
            flush=True,
        )
    else:
        trainable_params = list(model.parameters())

    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)

    start_epoch = 1
    best_val_score = float("inf")
    patience_left = args.patience

    if args.resume is not None and args.resume.exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_score = float(ckpt.get("best_val_nll", best_val_score))
        print(f"[train_scorer] Resumed from {args.resume} at epoch {start_epoch}", flush=True)

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[train_scorer] use_se_head={model.use_se_head} use_pair_bias={model.use_pair_bias} "
        f"multiview={model.use_multiview_pool} locus_layers={model.num_locus_layers()} "
        f"locus_comp={model.has_locus_comp()} global_dim={model.global_dim} "
        f"device={device} amp={use_amp}({amp_dtype if use_amp else 'fp32'}) params={n_params} "
        f"pos_weight={args.pos_weight} se_pos_weight={args.se_pos_weight} se_loss_w={args.se_loss_weight} "
        f"gamma={args.focal_gamma} soft_f1_w={args.soft_f1_weight} rank_w={args.rank_weight} "
        f"depth_drop={args.depth_drop_prob:.2f} nasc_drop={args.nascent_drop_prob:.2f} fa_drop={args.fasta_drop_prob:.2f} tpm_scale={args.tpm_scale_prob:.2f}[{args.tpm_scale_lo:.2f},{args.tpm_scale_hi:.1f}] full_w={args.full_depth_weight:.2f} two_ex_w={args.two_exon_full_weight:.2f} "
        f"lr_drop=(loc={args.lr_locus_drop_prob:.2f},cand={args.lr_sparse_drop_prob:.2f},null={args.lr_null_flag_prob:.2f}) "
        f"train_cands={len(train_ds)} ({len(train_ds.locus_groups)} loci) "
        f"val_cands={len(val_ds)} ({len(val_ds.locus_groups)} loci)",
        flush=True,
    )

    t0 = time.monotonic()
    last_log = t0
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        ep_loss = 0.0
        steps = 0

        for step_idx, (tok, tmask, gf, bgr, y, lmask, sw, pair_rel) in enumerate(train_loader, start=1):
            tok = tok.to(device, non_blocking=pin)
            tmask = tmask.to(device, non_blocking=pin)
            gf = gf.to(device, non_blocking=pin)
            bgr = bgr.to(device, non_blocking=pin)
            y = y.to(device, non_blocking=pin)
            lmask = lmask.to(device, non_blocking=pin)
            sw = sw.to(device, non_blocking=pin)
            pair_rel = pair_rel.to(device, non_blocking=pin)

            if args.freeze_backbone_for_se:
                is_se_b = lmask & (tmask.sum(dim=-1) <= 1) & (sw > 0.0)
                if not is_se_b.any():
                    continue
                locus_has_se = is_se_b.any(dim=-1)
                lmask = lmask[locus_has_se]
                m_sub = max(1, int(lmask.any(dim=0).nonzero(as_tuple=False)[-1].item()) + 1)
                lmask = lmask[:, :m_sub]
                tmask = tmask[locus_has_se, :m_sub]
                k_nz = tmask.any(dim=(0, 1)).nonzero(as_tuple=False)
                k_sub = max(1, int(k_nz[-1].item()) + 1) if k_nz.numel() > 0 else 1
                tok = tok[locus_has_se, :m_sub, :k_sub]
                tmask = tmask[:, :, :k_sub]
                gf = gf[locus_has_se, :m_sub]
                bgr = bgr[locus_has_se, :m_sub]
                y = y[locus_has_se, :m_sub]
                sw = sw[locus_has_se, :m_sub]
                pair_rel = pair_rel[locus_has_se, :m_sub, :m_sub]

            optimizer.zero_grad(set_to_none=True)
            gf_in = augment_se_batch_for_training(
                tok,
                tmask,
                gf,
                lmask,
                sw,
                nonpolya_drop_prob=args.se_nonpolya_drop_prob,
                bound_drop_prob=args.se_bound_drop_prob,
            )
            if not args.freeze_backbone_for_se:
                tok_in, gf_in = augment_multi_exon_batch(
                    tok,
                    tmask,
                    gf_in,
                    lmask,
                    sw,
                    hetero_drop_prob=args.me_hetero_drop_prob,
                    single_sample_prob=args.me_single_sample_prob,
                    lr_sparse_drop_prob=args.lr_sparse_drop_prob,
                    lr_locus_drop_prob=args.lr_locus_drop_prob,
                    lr_null_flag_prob=args.lr_null_flag_prob,
                )
                tok_in, gf_in = augment_depth_and_modality_batch(
                    tok_in,
                    tmask,
                    gf_in,
                    lmask,
                    sw,
                    depth_drop_prob=args.depth_drop_prob,
                    nascent_drop_prob=args.nascent_drop_prob,
                    fasta_drop_prob=args.fasta_drop_prob,
                    tpm_scale_prob=args.tpm_scale_prob,
                    tpm_scale_lo=args.tpm_scale_lo,
                    tpm_scale_hi=args.tpm_scale_hi,
                )
            else:
                tok_in = tok

            with torch.enable_grad():
                base_logit: Optional[torch.Tensor] = None
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    if args.freeze_backbone_for_se:
                        is_se_cur = lmask & (tmask.sum(dim=-1) <= 1)
                        with torch.no_grad():
                            h_loc = model.encode_locus_hidden(
                                tok_in,
                                gf_in,
                                token_mask=tmask,
                                locus_mask=lmask,
                                pair_rel=pair_rel,
                            )
                        raw_logit, _ = model._apply_heads(h_loc, is_se_cur, locus_mask=lmask)
                        raw_logit = raw_logit.float() * lmask.to(torch.float32)
                    elif model.has_locus_comp() and args.base_aux_weight > 0.0:
                        raw_logit, _, base_logit = model.forward_with_base(
                            tok_in,
                            gf_in,
                            token_mask=tmask,
                            locus_mask=lmask,
                            pair_rel=pair_rel,
                        )
                        raw_logit = raw_logit.float()
                        base_logit = base_logit.float()
                    else:
                        raw_logit, _ = model(
                            tok_in,
                            gf_in,
                            token_mask=tmask,
                            locus_mask=lmask,
                            pair_rel=pair_rel,
                        )
                        raw_logit = raw_logit.float()

                bg_log = torch.log(torch.clamp(bgr.float(), min=1.0))
                adj_logit = raw_logit - bg_log
                if args.freeze_backbone_for_se:
                    # Only optimize decoupled SE head loss + monotonicity hinge
                    sw_se_only = torch.where(is_se_cur, sw, torch.zeros_like(sw))
                    loss, loss_parts = scorer_locus_loss(
                        adj_logit,
                        y,
                        lmask,
                        sample_weights=sw_se_only,
                        token_mask=tmask,
                        global_feats=gf_in,
                        tokens=tok_in,
                        gamma=args.focal_gamma,
                        pos_weight=args.pos_weight,
                        se_pos_weight=args.se_pos_weight,
                        se_loss_weight=1.0,
                        soft_f1_weight=args.soft_f1_weight,
                        rank_weight=0.0,
                        rank_margin=args.rank_margin,
                    )
                else:
                    sw_eff = sw
                    if (
                        args.full_depth_weight != 1.0 or args.two_exon_full_weight != 1.0
                    ) and gf.shape[-1] > 36:
                        is_full_depth = gf[..., 36] >= 1.4
                        mult = torch.ones_like(sw_eff)
                        if args.full_depth_weight != 1.0:
                            mult = torch.where(
                                is_full_depth, mult * float(args.full_depth_weight), mult
                            )
                        if args.two_exon_full_weight != 1.0:
                            is_two_ex = tmask.sum(dim=-1) == 2
                            mult = torch.where(
                                is_full_depth & is_two_ex,
                                mult * float(args.two_exon_full_weight),
                                mult,
                            )
                        sw_eff = sw_eff * mult
                    loss, loss_parts = scorer_locus_loss(
                        adj_logit,
                        y,
                        lmask,
                        sample_weights=sw_eff,
                        token_mask=tmask,
                        global_feats=gf_in,
                        tokens=tok_in,
                        gamma=args.focal_gamma,
                        pos_weight=args.pos_weight,
                        se_pos_weight=args.se_pos_weight,
                        se_loss_weight=args.se_loss_weight,
                        soft_f1_weight=args.soft_f1_weight,
                        rank_weight=args.rank_weight,
                        rank_margin=args.rank_margin,
                    )
                    if base_logit is not None and args.base_aux_weight > 0.0:
                        base_adj = base_logit - bg_log
                        base_loss, _ = scorer_locus_loss(
                            base_adj,
                            y,
                            lmask,
                            sample_weights=sw_eff,
                            token_mask=tmask,
                            global_feats=gf_in,
                            tokens=tok_in,
                            gamma=args.focal_gamma,
                            pos_weight=args.pos_weight,
                            se_pos_weight=args.se_pos_weight,
                            se_loss_weight=args.se_loss_weight,
                            soft_f1_weight=args.soft_f1_weight,
                            rank_weight=0.0,
                            rank_margin=args.rank_margin,
                        )
                        loss = loss + float(args.base_aux_weight) * base_loss
                        loss_parts["base_aux"] = float(base_loss.detach().item())
                if args.se_mono_weight > 0.0 and model.use_se_head and (step_idx % 2 == 1 or args.freeze_backbone_for_se):
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        mono_loss = se_delta_mdl_monotonicity_loss(
                            model,
                            tok_in,
                            tmask,
                            gf_in,
                            lmask,
                            sw,
                            raw_logit,
                            pair_rel=pair_rel,
                            freeze_backbone=args.freeze_backbone_for_se,
                        )
                    loss = loss + float(args.se_mono_weight) * mono_loss.float()
                    loss_parts["se_mono"] = float(mono_loss.detach().item())

                scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(trainable_params, 2.0)
            scaler.step(optimizer)
            scaler.update()

            ep_loss += float(loss.item())
            steps += 1
            now = time.monotonic()
            if (epoch == start_epoch and step_idx == 1) or (now - last_log >= 30.0):
                print(
                    f"[train_scorer] epoch={epoch}/{args.epochs} step={step_idx}/{len(train_loader)} "
                    f"loss={ep_loss/steps:.4f} (multi={loss_parts['multi_loss']:.4f} "
                    f"se={loss_parts['se_loss']:.4f} rank={loss_parts['rank']:.4f}) elapsed={now - t0:.1f}s",
                    flush=True,
                )
                last_log = now

        scheduler.step()
        metrics = evaluate_scorer(model, val_loader, device)
        val_nll = metrics["val_nll"]
        val_f1 = metrics["val_f1"]
        # Composite early-stop metric: maximize threshold- and temperature-invariant Val AUC-PR
        # (pooled + ME + SE) since exact (T*, delta_b) / (se_T*, se_delta_b) calibration runs post-training.
        if args.freeze_backbone_for_se:
            val_obj = -float(metrics.get("val_se_auc_pr", 0.0))
        else:
            val_obj = -(
                0.50 * float(metrics.get("val_auc_pr", 0.0))
                + 0.30 * float(metrics.get("val_multi_auc_pr", 0.0))
                + 0.20 * float(metrics.get("val_se_auc_pr", 0.0))
            )
        now = time.monotonic()
        print(
            f"[train_scorer] epoch={epoch}/{args.epochs} train_loss={ep_loss/max(1,steps):.4f} "
            f"val_nll={val_nll:.4f} val_auc_pr={metrics.get('val_auc_pr', 0.0):.4f} "
            f"val_me_auc_pr={metrics.get('val_multi_auc_pr', 0.0):.4f} "
            f"val_se_auc_pr={metrics.get('val_se_auc_pr', 0.0):.4f} "
            f"val_f1={val_f1:.4f} val_multi_f1={metrics['val_multi_f1']:.4f} "
            f"val_se_f1={metrics['val_se_f1']:.4f} val_acc={metrics['val_acc']:.4f} elapsed={now - t0:.1f}s",
            flush=True,
        )

        ckpt = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "best_val_nll": best_val_score,
            "val_metrics": metrics,
        }
        torch.save(ckpt, args.out_dir / "scorer_last.pt")

        if val_obj < best_val_score - 1e-5:
            best_val_score = val_obj
            patience_left = args.patience
            ckpt["best_val_nll"] = best_val_score
            torch.save(ckpt, args.out_dir / "scorer_best.pt")
            print(
                f"[train_scorer] saved new best checkpoint (val_nll={val_nll:.4f} val_f1={val_f1:.4f} val_se_f1={metrics['val_se_f1']:.4f})",
                flush=True,
            )
        else:
            patience_left -= 1
            if patience_left <= 0:
                print(f"[train_scorer] early stopping triggered at epoch {epoch}", flush=True)
                break

    # Optimize separate T* (K>=2) and se_T* (K<=1) strictly on Val (chr8, chr12) on the best checkpoint
    best_path = args.out_dir / "scorer_best.pt"
    if best_path.exists():
        best_ckpt = torch.load(best_path, map_location=device, weights_only=True)
        model.load_state_dict(best_ckpt["model_state"])
        raw_v, bgr_v, y_v, is_se_v, sw_v = collect_val_logits(
            model, val_loader, device, return_strata=True
        )
        valid_v = sw_v > 0.0
        multi_v = valid_v & (~is_se_v)
        se_v = valid_v & is_se_v

        if np.any(multi_v) and len(np.unique(y_v[multi_v] >= 0.5)) >= 2:
            t_star, opt_nll = fit_temperature_val(raw_v[multi_v], bgr_v[multi_v], y_v[multi_v])
        else:
            t_star, opt_nll = fit_temperature_val(raw_v[valid_v], bgr_v[valid_v], y_v[valid_v])

        with torch.no_grad():
            model.temperature.fill_(t_star)

        se_t_star = t_star
        se_opt_nll = opt_nll
        if model.use_se_head and model.se_temperature is not None:
            if np.any(se_v) and len(np.unique(y_v[se_v] >= 0.5)) >= 2:
                se_t_star, se_opt_nll = fit_temperature_val(raw_v[se_v], bgr_v[se_v], y_v[se_v])
            with torch.no_grad():
                model.se_temperature.fill_(se_t_star)

        best_ckpt["model_state"] = model.state_dict()
        best_ckpt["calibrated_temperature"] = t_star
        best_ckpt["calibrated_se_temperature"] = se_t_star
        best_ckpt["calibrated_val_nll"] = opt_nll
        best_ckpt["calibrated_se_val_nll"] = se_opt_nll
        torch.save(best_ckpt, best_path)
        print(
            f"[train_scorer] calibrated T*={t_star:.4f} (nll={opt_nll:.4f}) "
            f"se_T*={se_t_star:.4f} (se_nll={se_opt_nll:.4f}) on Val (chr8, chr12)",
            flush=True,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
