"""Exact PyTorch BoundaryNet and PathScorerNet matching src/nn/*.rs."""

from __future__ import annotations

import copy
import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_BOUNDARY_CHANNELS = 24
FINE_WINDOW_LEN = 513
PATH_TOKEN_DIM = 12
PATH_GLOBAL_DIM_BASE = 22
PATH_GLOBAL_DIM_LOCUS = 29
PATH_GLOBAL_DIM_FULL = 36
PATH_GLOBAL_DIM_EXTENDED = 48
PATH_GLOBAL_DIM = PATH_GLOBAL_DIM_FULL
PAIR_REL_DIM = 4
SCORER_D_MODEL = 64
SCORER_N_HEADS = 4
SCORER_D_HEAD = 16
SCORER_D_FF = 128
SCORER_MLP_DIM = 128
SCORER_SE_HEAD_HIDDEN = 64
SCORER_MV_PROJ_DIM = 32
SCORER_MULTIVIEW_POOL_DIM = (
    SCORER_D_MODEL + 3 * SCORER_MV_PROJ_DIM + 5 + 5 + 4 + 4 + 2
)  # 180
LOCUS_N_HEADS = 4
LOCUS_D_FF = 256
LOCUS_COMP_FEAT_DIM = 6
LOCUS_COMP_IN_DIM = SCORER_MLP_DIM + LOCUS_COMP_FEAT_DIM  # 134
LOCUS_COMP_ME_HIDDEN = 64
LOCUS_COMP_SE_HIDDEN = 32
LOCUS_COMP_BOUND = 4.0
SCORER_PE_BASE = 10000.0
MIN_TEMPERATURE = 1e-3


class DilatedDWResBlock(nn.Module):
    """Exact mirror of src/nn/layers.rs::DilatedDWResBlock."""

    def __init__(self, channels: int, dilation: int, groups: int) -> None:
        super().__init__()
        self.dw = nn.Conv1d(
            channels,
            channels,
            kernel_size=5,
            padding=2 * dilation,
            dilation=dilation,
            groups=channels,
            bias=False,
        )
        self.gn1 = nn.GroupNorm(groups, channels, eps=1e-5)
        self.pw = nn.Conv1d(channels, channels, kernel_size=1, bias=True)
        self.gn2 = nn.GroupNorm(groups, channels, eps=1e-5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.silu(self.gn1(self.dw(x)))
        y = self.gn2(self.pw(y))
        return F.silu(x + y)


class ChannelLayerNorm1d(nn.Module):
    """Pointwise LayerNorm over channel axis C for [B, C, L] tensors.

    Stores `.weight` and `.bias` of shape `[C]` directly so state_dict keys
    match `*.ln.weight` / `*.ln.bias` (`*.ln1.*`, `*.ln2.*`) in CFLW v1.
    """

    def __init__(self, channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.channels = channels
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_lc = x.transpose(1, 2)
        y_lc = F.layer_norm(x_lc, (self.channels,), self.weight, self.bias, self.eps)
        return y_lc.transpose(1, 2)


class DilatedDWResBlockLN(nn.Module):
    """Exact mirror of src/nn/boundary_net.rs::PackedDWResBlockLN (pointwise LayerNorm)."""

    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        self.dw = nn.Conv1d(
            channels,
            channels,
            kernel_size=5,
            padding=2 * dilation,
            dilation=dilation,
            groups=channels,
            bias=False,
        )
        self.ln1 = ChannelLayerNorm1d(channels, eps=1e-5)
        self.pw = nn.Conv1d(channels, channels, kernel_size=1, bias=True)
        self.ln2 = ChannelLayerNorm1d(channels, eps=1e-5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.silu(self.ln1(self.dw(x)))
        y = self.ln2(self.pw(y))
        return F.silu(x + y)


class BoundaryNet(nn.Module):
    """BoundaryNet: 24-ch coarse (10 bp) + fine (1 bp) predictor with pointwise LayerNorm
    and coarse-to-fine FiLM conditioning.
    """

    def __init__(self) -> None:
        super().__init__()
        # Coarse encoder (10 bp, C = 64, RF = 10.27 kb)
        self.coarse = nn.Module()
        self.coarse.stem = nn.Module()
        self.coarse.stem.conv = nn.Conv1d(
            NUM_BOUNDARY_CHANNELS, 64, kernel_size=7, padding=3, bias=False
        )
        self.coarse.stem.ln = ChannelLayerNorm1d(64, eps=1e-5)
        self.coarse.blocks = nn.ModuleList(
            [DilatedDWResBlockLN(64, d) for d in [1, 2, 4, 8, 16, 32, 64, 128]]
        )
        self.coarse.fuse = nn.Conv1d(64, 64, kernel_size=1, bias=True)
        self.coarse.head_tss = nn.Conv1d(64, 1, kernel_size=1, bias=True)
        self.coarse.head_tes = nn.Conv1d(64, 1, kernel_size=1, bias=True)
        self.coarse.head_ttz = nn.Conv1d(64, 1, kernel_size=1, bias=True)
        self.coarse.head_split = nn.Conv1d(64, 1, kernel_size=1, bias=True)
        self.coarse.head_state = nn.Conv1d(64, 4, kernel_size=1, bias=True)

        # Fine refiner (1 bp, C = 32, RF = 257 bp) with coarse-to-fine FiLM conditioning
        self.fine = nn.Module()
        self.fine.stem = nn.Module()
        self.fine.stem.conv = nn.Conv1d(
            NUM_BOUNDARY_CHANNELS, 32, kernel_size=5, padding=2, bias=False
        )
        self.fine.stem.ln = ChannelLayerNorm1d(32, eps=1e-5)
        self.fine.ctx_proj = nn.Linear(64, 64, bias=True)
        self.fine.blocks = nn.ModuleList(
            [DilatedDWResBlockLN(32, d) for d in [1, 2, 4, 8, 16, 32]]
        )
        self.fine.head = nn.Conv1d(32, 3, kernel_size=1, bias=True)

    def forward_coarse_with_fused(
        self, x: torch.Tensor
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Returns `(tss_logits, tes_logits, ttz_logits, split_logits, state_logits [B,4,L], fused [B,64,L])`."""
        h = F.silu(self.coarse.stem.ln(self.coarse.stem.conv(x)))
        skip = torch.zeros_like(h)
        for i, block in enumerate(self.coarse.blocks):
            h = block(h)
            if i in (1, 3, 5, 7):
                skip = skip + h
        fused = F.silu(self.coarse.fuse(skip))
        tss_logits = self.coarse.head_tss(fused).squeeze(1)
        tes_logits = self.coarse.head_tes(fused).squeeze(1)
        ttz_logits = self.coarse.head_ttz(fused).squeeze(1)
        split_logits = self.coarse.head_split(fused).squeeze(1)
        state_logits = self.coarse.head_state(fused)
        return tss_logits, tes_logits, ttz_logits, split_logits, state_logits, fused

    def forward_coarse_logits(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns `(tss_logits, tes_logits, ttz_logits, split_logits, state_logits [B,4,L])`."""
        tss_l, tes_l, ttz_l, split_l, state_l, _ = self.forward_coarse_with_fused(x)
        return tss_l, tes_l, ttz_l, split_l, state_l

    def forward_coarse(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Inference signature matching tests/py/gen_nn_parity.py."""
        tss_l, tes_l, ttz_l, split_l, state_l = self.forward_coarse_logits(x)
        state_probs = F.softmax(state_l, dim=1)
        return tss_l, tes_l, ttz_l, split_l, state_probs

    def forward_fine(
        self,
        x: torch.Tensor,
        coarse_ctx: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns `(tss_logits, tes_logits, split_logits)` of shape `[B, L]`."""
        h = F.silu(self.fine.stem.ln(self.fine.stem.conv(x)))
        if coarse_ctx is None:
            c_ctx = x.new_zeros((x.shape[0], 64))
        else:
            c_ctx = coarse_ctx.to(dtype=h.dtype, device=h.device)
        gb = self.fine.ctx_proj(c_ctx)
        gamma = torch.tanh(gb[:, :32]).unsqueeze(-1)
        beta = gb[:, 32:].unsqueeze(-1)
        h = h * (1.0 + gamma) + beta
        for block in self.fine.blocks:
            h = block(h)
        out = self.fine.head(h)
        return out[:, 0, :], out[:, 1, :], out[:, 2, :]

    def forward(
        self,
        coarse_x: torch.Tensor,
        fine_x: Optional[torch.Tensor] = None,
        coarse_ctx: Optional[torch.Tensor] = None,
    ) -> Dict[str, Tuple[torch.Tensor, ...]]:
        out: Dict[str, Tuple[torch.Tensor, ...]] = {
            "coarse": self.forward_coarse_logits(coarse_x),
        }
        if fine_x is not None:
            out["fine"] = self.forward_fine(fine_x, coarse_ctx=coarse_ctx)
        return out


class TransformerEncoderLayer(nn.Module):
    """Pre-LN Transformer Encoder Layer matching src/nn/path_scorer_net.rs."""

    def __init__(
        self,
        d_model: int = SCORER_D_MODEL,
        n_heads: int = SCORER_N_HEADS,
        d_ff: int = SCORER_D_FF,
        use_pair_bias: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model, eps=1e-5)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=True)
        self.pair_bias = (
            nn.Linear(PAIR_REL_DIM, n_heads, bias=False) if use_pair_bias else None
        )
        self.out_proj = nn.Linear(d_model, d_model, bias=True)
        self.ln2 = nn.LayerNorm(d_model, eps=1e-5)
        self.ff1 = nn.Linear(d_model, d_ff, bias=True)
        self.ff2 = nn.Linear(d_ff, d_model, bias=True)

    def forward(
        self,
        x: torch.Tensor,
        token_mask: Optional[torch.Tensor] = None,
        pair_rel: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.n_heads, self.d_head)
        q = qkv[:, :, 0].transpose(1, 2)  # [B, H, T, D]
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        if self.pair_bias is not None and pair_rel is not None:
            pr = pair_rel.unsqueeze(0) if pair_rel.ndim == 3 else pair_rel
            bias = self.pair_bias(pr.to(dtype=scores.dtype)).permute(0, 3, 1, 2)
            scores = scores + bias
        if token_mask is not None:
            # token_mask: [B, T] bool (True = valid token, False = padding)
            key_mask = token_mask[:, None, None, :]
            mask_val = -1e4 if scores.dtype == torch.float16 else -1e9
            scores = scores.masked_fill(~key_mask, mask_val)
        attn = F.softmax(scores, dim=-1)
        if token_mask is not None:
            attn = attn * token_mask[:, None, :, None].to(attn.dtype)
        ctx = (
            torch.matmul(attn, v)
            .transpose(1, 2)
            .contiguous()
            .view(bsz, seq_len, self.d_model)
        )
        x = x + self.out_proj(ctx)
        x = x + self.ff2(F.silu(self.ff1(self.ln2(x))))
        if token_mask is not None:
            x = x * token_mask.unsqueeze(-1).to(x.dtype)
        return x


class ResMlpBlock(nn.Module):
    """Exact mirror of src/nn/path_scorer_net.rs::ResMlpBlock."""

    def __init__(self, dim: int = SCORER_MLP_DIM) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(dim, eps=1e-5)
        self.fc1 = nn.Linear(dim, dim, bias=True)
        self.ln2 = nn.LayerNorm(dim, eps=1e-5)
        self.fc2 = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.ln1(x))
        h = F.silu(self.ln2(self.fc1(h)))
        return x + self.fc2(h)


class LocusCompHead(nn.Module):
    """End-to-end residual locus-relative competition head matching src/nn/path_scorer_net.rs.

    Takes `[h_locus (128), c_locus (6)]` (134 dims) and computes a bounded residual
    logit refinement `4.0 * tanh(out(silu(fc1(ln(x)))) / 4.0) + post_bias`, where
    `post_bias` (`[1]`) allows exact linear calibration bias folding on Val without
    perturbing the preliminary competition score `base_logit`.
    """

    def __init__(self, hidden_dim: int = LOCUS_COMP_ME_HIDDEN) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.ln = nn.LayerNorm(LOCUS_COMP_IN_DIM, eps=1e-5)
        self.fc1 = nn.Linear(LOCUS_COMP_IN_DIM, self.hidden_dim, bias=True)
        self.out = nn.Linear(self.hidden_dim, 1, bias=True)
        self.register_buffer("post_bias", torch.zeros(1, dtype=torch.float32))
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, comp_in: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(self.ln(comp_in)))
        raw_delta = self.out(h).squeeze(-1)
        delta = LOCUS_COMP_BOUND * torch.tanh(raw_delta / LOCUS_COMP_BOUND)
        return delta + self.post_bias.to(delta.dtype)


class PathScorerNet(nn.Module):
    """Calibrated exon-chain & locus-level cross-candidate transcript scorer.

    Supports both v1.0 single-view 1-layer checkpoints (65/72/73 tensors, 22/29/36-dim)
    and unified end-to-end v2.0 architecture:
      - Multi-view exon/junction pooling (`use_multiview_pool=True`, 180-dim path embedding:
        64 attention-pooled + 32 masked internal-junction min-pool + 32 first-exon + 32 last-exon
        + 5 raw internal-junction min + 5 raw internal-junction mean + 4 raw exon min
        + 4 raw exon max + 2 chain shape `[ln(K), is_2ex]`)
      - Stacked 2-layer pairwise-biased locus Set-Transformer (`num_locus_layers=2`)
      - End-to-end residual locus-relative competition (`use_locus_comp=True`)
      - Backward-compatible global feature dims (`22 | 29 | 36 | 48`)
    """

    def __init__(
        self,
        use_se_head: bool = True,
        use_pair_bias: bool = True,
        global_dim: int = PATH_GLOBAL_DIM,
        use_multiview_pool: bool = False,
        num_locus_layers: int = 1,
        use_locus_comp: bool = False,
    ) -> None:
        super().__init__()
        self.use_se_head = bool(use_se_head)
        self.use_pair_bias = bool(use_pair_bias)
        self.global_dim = int(global_dim)
        self.use_multiview_pool = bool(use_multiview_pool)
        self.num_locus_layers_cfg = int(num_locus_layers)
        self.use_locus_comp = bool(use_locus_comp)

        self.tok_proj = nn.Linear(PATH_TOKEN_DIM, SCORER_D_MODEL, bias=True)
        self.tok_ln = nn.LayerNorm(SCORER_D_MODEL, eps=1e-5)
        self.enc = nn.ModuleList(
            [
                TransformerEncoderLayer(SCORER_D_MODEL, SCORER_N_HEADS, SCORER_D_FF)
                for _ in range(2)
            ]
        )
        self.pool = nn.Module()
        self.pool.attn = nn.Linear(SCORER_D_MODEL, 1, bias=True)
        if self.use_multiview_pool:
            self.pool.junc_proj = nn.Linear(SCORER_D_MODEL, SCORER_MV_PROJ_DIM, bias=True)
            self.pool.first_proj = nn.Linear(SCORER_D_MODEL, SCORER_MV_PROJ_DIM, bias=True)
            self.pool.last_proj = nn.Linear(SCORER_D_MODEL, SCORER_MV_PROJ_DIM, bias=True)
            pool_dim = SCORER_MULTIVIEW_POOL_DIM
        else:
            pool_dim = SCORER_D_MODEL
        self.pool_dim = pool_dim

        self.mlp_in = nn.Linear(
            pool_dim + self.global_dim, SCORER_MLP_DIM, bias=True
        )
        self.mlp_in_ln = nn.LayerNorm(SCORER_MLP_DIM, eps=1e-5)
        self.res = nn.ModuleList([ResMlpBlock(SCORER_MLP_DIM) for _ in range(2)])
        self.locus_enc = nn.ModuleList(
            [
                TransformerEncoderLayer(
                    SCORER_MLP_DIM,
                    LOCUS_N_HEADS,
                    LOCUS_D_FF,
                    use_pair_bias=self.use_pair_bias,
                )
                for _ in range(self.num_locus_layers_cfg)
            ]
        )
        self.head = nn.Linear(SCORER_MLP_DIM, 1, bias=True)
        self.register_buffer("temperature", torch.ones(1, dtype=torch.float32))
        if self.use_se_head:
            self.se_head = nn.Module()
            self.se_head.ln = nn.LayerNorm(SCORER_MLP_DIM, eps=1e-5)
            self.se_head.fc1 = nn.Linear(SCORER_MLP_DIM, SCORER_SE_HEAD_HIDDEN, bias=True)
            self.se_head.out = nn.Linear(SCORER_SE_HEAD_HIDDEN, 1, bias=True)
            self.register_buffer("se_temperature", torch.ones(1, dtype=torch.float32))
        else:
            self.se_head = None
            self.se_temperature = None

        if self.use_locus_comp:
            self.comp_head = LocusCompHead(LOCUS_COMP_ME_HIDDEN)
            self.se_comp_head = (
                LocusCompHead(LOCUS_COMP_SE_HIDDEN) if self.use_se_head else None
            )
        else:
            self.comp_head = None
            self.se_comp_head = None

    def has_multiview_pool(self) -> bool:
        return self.use_multiview_pool

    def num_locus_layers(self) -> int:
        return len(self.locus_enc)

    def has_locus_comp(self) -> bool:
        return self.comp_head is not None

    def is_unified(self) -> bool:
        return self.use_multiview_pool or len(self.locus_enc) >= 2 or self.comp_head is not None

    @classmethod
    def infer_config_from_state_dict(cls, state_dict: Dict[str, torch.Tensor]) -> Dict[str, object]:
        use_multiview_pool = "pool.junc_proj.weight" in state_dict
        pool_dim = SCORER_MULTIVIEW_POOL_DIM if use_multiview_pool else SCORER_D_MODEL
        global_dim = int(state_dict["mlp_in.weight"].shape[1]) - pool_dim
        num_locus_layers = 0
        while f"locus_enc.{num_locus_layers}.ln1.weight" in state_dict:
            num_locus_layers += 1
        use_pair_bias = any(
            f"locus_enc.{i}.pair_bias.weight" in state_dict for i in range(num_locus_layers)
        )
        use_se_head = "se_head.out.weight" in state_dict
        use_locus_comp = "comp_head.out.weight" in state_dict
        return {
            "use_se_head": use_se_head,
            "use_pair_bias": use_pair_bias,
            "global_dim": global_dim,
            "use_multiview_pool": use_multiview_pool,
            "num_locus_layers": num_locus_layers,
            "use_locus_comp": use_locus_comp,
        }

    @classmethod
    def from_state_dict_config(cls, state_dict: Dict[str, torch.Tensor]) -> "PathScorerNet":
        cfg = cls.infer_config_from_state_dict(state_dict)
        return cls(**cfg)

    @staticmethod
    def _compute_is_se(
        tokens: torch.Tensor,
        global_feats: torch.Tensor,
        token_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if token_mask is not None:
            return token_mask.sum(dim=-1) <= 1
        seq_len = tokens.shape[-2]
        if seq_len > 1:
            return global_feats[..., 19] >= 0.5
        return torch.ones(tokens.shape[:-2], dtype=torch.bool, device=tokens.device)

    def _compute_base_logits(
        self,
        h_out: torch.Tensor,
        is_se: torch.Tensor,
    ) -> torch.Tensor:
        base_main = self.head(h_out).squeeze(-1)
        if not self.use_se_head or self.se_head is None:
            return base_main
        se_h = F.silu(self.se_head.fc1(self.se_head.ln(h_out)))
        base_se = self.se_head.out(se_h).squeeze(-1)
        return torch.where(is_se, base_se, base_main)

    @staticmethod
    def _compute_locus_comp_features(
        base_logit: torch.Tensor,
        locus_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute 6 permutation-equivariant locus-relative competition features `[B, M, 6]`.

        Channels:
          0: `base_logit.clamp(-15, 15)`
          1: `(base_logit - max1).clamp(-10, 10)`
          2: `2.0` if `M_valid <= 1` else `(base_logit - max_other).clamp(-10, 10)`
          3: `softmax(base_logit)_i` over valid locus candidates
          4: `(base_logit - mean_base).clamp(-10, 10)`
          5: `ln(max(1, M_valid))`
        """
        bsz, m_max = base_logit.shape
        s = base_logit.float()
        if locus_mask is None:
            lmask = torch.ones((bsz, m_max), dtype=torch.bool, device=s.device)
        else:
            lmask = locus_mask.to(dtype=torch.bool, device=s.device)
        lmask_f = lmask.to(torch.float32)
        n_valid = lmask_f.sum(dim=1, keepdim=True).clamp(min=1.0)

        s_neg = torch.where(lmask, s, s.new_full((), -1e9))
        max1 = s_neg.max(dim=1, keepdim=True).values
        has_any = lmask.any(dim=1, keepdim=True)
        max1 = torch.where(has_any, max1, torch.zeros_like(max1))

        if m_max <= 1:
            margin_other = torch.full_like(s, 2.0)
        else:
            eye = torch.eye(m_max, dtype=torch.bool, device=s.device).unsqueeze(0)
            s_grid = s_neg.unsqueeze(1).expand(bsz, m_max, m_max)
            max_other = s_grid.masked_fill(eye, -1e9).max(dim=-1).values
            margin_other = torch.where(
                n_valid <= 1.0,
                torch.full_like(s, 2.0),
                (s - max_other).clamp(-10.0, 10.0),
            )

        diff_max1 = (s - max1).clamp(-10.0, 10.0)
        ex = torch.exp((s - max1).clamp(-30.0, 0.0)) * lmask_f
        sm_prob = ex / ex.sum(dim=1, keepdim=True).clamp(min=1e-12)
        mean_s = (s * lmask_f).sum(dim=1, keepdim=True) / n_valid
        diff_mean = (s - mean_s).clamp(-10.0, 10.0)
        ln_m = torch.log(n_valid).expand(bsz, m_max)

        c0 = s.clamp(-15.0, 15.0)
        feats = torch.stack([c0, diff_max1, margin_other, sm_prob, diff_mean, ln_m], dim=-1)
        feats = feats * lmask_f.unsqueeze(-1)
        return feats.to(dtype=base_logit.dtype)

    def _apply_heads(
        self,
        h_out: torch.Tensor,
        is_se: torch.Tensor,
        locus_mask: Optional[torch.Tensor] = None,
        return_base: bool = False,
    ) -> Tuple[torch.Tensor, ...]:
        base_logit = self._compute_base_logits(h_out, is_se)
        if self.comp_head is not None:
            # Normalize to [B_loc, M_loc, D] for locus-relative competition
            squeezed = False
            if h_out.ndim == 2:
                h_3d = h_out.unsqueeze(1)
                b_2d = base_logit.unsqueeze(1)
                lm_2d = None
                is_se_2d = is_se.unsqueeze(1)
                squeezed = True
            else:
                h_3d = h_out
                b_2d = base_logit
                lm_2d = locus_mask
                is_se_2d = is_se
            comp_feats = self._compute_locus_comp_features(b_2d, locus_mask=lm_2d)
            comp_in = torch.cat([h_3d, comp_feats.to(h_3d.dtype)], dim=-1)
            delta_main = self.comp_head(comp_in)
            if self.use_se_head and self.se_comp_head is not None:
                delta_se = self.se_comp_head(comp_in)
                delta = torch.where(is_se_2d, delta_se, delta_main)
            else:
                delta = delta_main
            raw_2d = b_2d + delta
            raw_logit = raw_2d.squeeze(1) if squeezed else raw_2d
        else:
            raw_logit = base_logit

        temp_main = torch.clamp(self.temperature.to(raw_logit.dtype), min=MIN_TEMPERATURE)
        scaled_main = raw_logit / temp_main
        if self.use_se_head and self.se_head is not None and self.se_temperature is not None:
            se_temp = torch.clamp(self.se_temperature.to(raw_logit.dtype), min=MIN_TEMPERATURE)
            scaled_se = raw_logit / se_temp
            scaled_logit = torch.where(is_se, scaled_se, scaled_main)
        else:
            scaled_logit = scaled_main

        if return_base:
            return raw_logit, scaled_logit, base_logit
        return raw_logit, scaled_logit

    @staticmethod
    def sinusoidal_pe(
        seq_len: int,
        d_model: int = SCORER_D_MODEL,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        pe = torch.zeros(seq_len, d_model, dtype=torch.float64, device=device)
        pos = torch.arange(seq_len, dtype=torch.float64, device=device).unsqueeze(1)
        idx = torch.arange(0, d_model // 2, dtype=torch.float64, device=device)
        div_term = torch.pow(SCORER_PE_BASE, (2.0 * idx) / float(d_model))
        angles = pos / div_term.unsqueeze(0)
        pe[:, 0::2] = torch.sin(angles)
        pe[:, 1::2] = torch.cos(angles)
        return pe.float()

    def _encode_candidates(
        self,
        tokens: torch.Tensor,
        global_feats: torch.Tensor,
        token_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode `[N, T, 12]` + `[N, G]` into pre-locus embeddings `[N, 128]`."""
        bsz, seq_len, _ = tokens.shape
        if seq_len == 0:
            path_embed = tokens.new_zeros((bsz, self.pool_dim))
        else:
            h = F.silu(self.tok_ln(self.tok_proj(tokens)))
            pe = self.sinusoidal_pe(seq_len, SCORER_D_MODEL, device=tokens.device).unsqueeze(0)
            h = h + pe.to(h.dtype)
            if token_mask is not None:
                h = h * token_mask.unsqueeze(-1).to(h.dtype)
            for layer in self.enc:
                h = layer(h, token_mask=token_mask)

            pool_logits = self.pool.attn(h).squeeze(-1)  # [N, T]
            if token_mask is not None:
                mask_val = -1e4 if pool_logits.dtype == torch.float16 else -1e9
                pool_logits = pool_logits.masked_fill(~token_mask, mask_val)
            attn_w = F.softmax(pool_logits, dim=-1)
            if token_mask is not None:
                has_any = token_mask.any(dim=-1, keepdim=True).to(attn_w.dtype)
                attn_w = attn_w * token_mask.to(attn_w.dtype) * has_any
            attn_pool = (attn_w.unsqueeze(-1) * h).sum(dim=1)

            if self.use_multiview_pool:
                if token_mask is not None:
                    tmask_b = token_mask.to(dtype=torch.bool, device=tokens.device)
                    seq_lens = tmask_b.sum(dim=-1)
                else:
                    tmask_b = torch.ones((bsz, seq_len), dtype=torch.bool, device=tokens.device)
                    seq_lens = torch.full((bsz,), seq_len, dtype=torch.long, device=tokens.device)

                has_any_tok = seq_lens > 0
                has_introns = seq_lens >= 2
                pos_idx = torch.arange(seq_len, device=tokens.device).unsqueeze(0)
                internal_mask = tmask_b & (pos_idx < (seq_lens - 1).unsqueeze(-1))

                # Masked internal-junction min-pool over pool.junc_proj(h) [N, 32]
                j_proj = self.pool.junc_proj(h).float()
                j_proj_masked = torch.where(
                    internal_mask.unsqueeze(-1), j_proj, j_proj.new_full((), 1e9)
                )
                junc_min_h = j_proj_masked.min(dim=1).values * has_introns.unsqueeze(-1).to(
                    torch.float32
                )

                # First-exon and last-exon terminal representations [N, 32] each
                first_tok_h = h[:, 0, :]
                last_idx = (seq_lens - 1).clamp(min=0)
                batch_idx = torch.arange(bsz, device=tokens.device)
                last_tok_h = h[batch_idx, last_idx, :]
                has_any_f = has_any_tok.unsqueeze(-1).to(h.dtype)
                first_h = self.pool.first_proj(first_tok_h) * has_any_f
                last_h = self.pool.last_proj(last_tok_h) * has_any_f

                # Direct raw internal-junction min & mean (tok[7..12]) [N, 5] + [N, 5]
                tok_j = tokens[..., 7:12].float()
                tok_j_masked = torch.where(
                    internal_mask.unsqueeze(-1), tok_j, tok_j.new_full((), 1e9)
                )
                junc_min_raw = tok_j_masked.min(dim=1).values * has_introns.unsqueeze(-1).to(
                    torch.float32
                )
                int_f = internal_mask.unsqueeze(-1).to(torch.float32)
                n_int = (seq_lens - 1).clamp(min=1).unsqueeze(-1).to(torch.float32)
                junc_mean_raw = (
                    (tok_j * int_f).sum(dim=1) / n_int
                ) * has_introns.unsqueeze(-1).to(torch.float32)

                # Direct raw exon min & max (tok[0..4]) [N, 4] + [N, 4]
                tok_e = tokens[..., 0:4].float()
                has_any_f32 = has_any_tok.unsqueeze(-1).to(torch.float32)
                exon_min_raw = (
                    torch.where(tmask_b.unsqueeze(-1), tok_e, tok_e.new_full((), 1e9))
                    .min(dim=1)
                    .values
                    * has_any_f32
                )
                exon_max_raw = (
                    torch.where(tmask_b.unsqueeze(-1), tok_e, tok_e.new_full((), -1e9))
                    .max(dim=1)
                    .values
                    * has_any_f32
                )

                # Chain shape [ln(max(1, K)), is_2ex] [N, 2]
                ln_k = torch.log(seq_lens.clamp(min=1).to(torch.float32)) * has_any_tok.to(
                    torch.float32
                )
                is_2ex = (seq_lens == 2).to(torch.float32)
                chain_shape = torch.stack([ln_k, is_2ex], dim=-1)

                path_embed = torch.cat(
                    [
                        attn_pool,
                        junc_min_h.to(attn_pool.dtype),
                        first_h.to(attn_pool.dtype),
                        last_h.to(attn_pool.dtype),
                        junc_min_raw.to(attn_pool.dtype),
                        junc_mean_raw.to(attn_pool.dtype),
                        exon_min_raw.to(attn_pool.dtype),
                        exon_max_raw.to(attn_pool.dtype),
                        chain_shape.to(attn_pool.dtype),
                    ],
                    dim=-1,
                )
            else:
                path_embed = attn_pool

        gf_in = (
            global_feats[..., : self.global_dim]
            if global_feats.shape[-1] > self.global_dim
            else global_feats
        )
        fused = torch.cat([path_embed, gf_in], dim=-1)
        mlp_h = F.silu(self.mlp_in_ln(self.mlp_in(fused)))
        for blk in self.res:
            mlp_h = blk(mlp_h)
        return mlp_h

    def encode_locus_hidden(
        self,
        tokens: torch.Tensor,
        global_feats: torch.Tensor,
        token_mask: Optional[torch.Tensor] = None,
        locus_mask: Optional[torch.Tensor] = None,
        pair_rel: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode locus-batched `[B_loci, M, T, 12]` + `[B_loci, M, G]` into post-locus hidden `[B_loci, M, 128]`."""
        b_loci, m_max, seq_len, tok_d = tokens.shape
        flat_tok = tokens.reshape(b_loci * m_max, seq_len, tok_d)
        flat_gf = global_feats.reshape(b_loci * m_max, -1)
        flat_tmask = token_mask.reshape(b_loci * m_max, seq_len) if token_mask is not None else None
        h_cand = self._encode_candidates(flat_tok, flat_gf, token_mask=flat_tmask)
        h_locus = h_cand.view(b_loci, m_max, SCORER_MLP_DIM)
        if locus_mask is not None:
            h_locus = h_locus * locus_mask.unsqueeze(-1).to(h_locus.dtype)
        for layer in self.locus_enc:
            h_locus = layer(h_locus, token_mask=locus_mask, pair_rel=pair_rel)
        return h_locus

    def forward_with_base(
        self,
        tokens: torch.Tensor,
        global_feats: torch.Tensor,
        token_mask: Optional[torch.Tensor] = None,
        locus_mask: Optional[torch.Tensor] = None,
        joint_locus: bool = False,
        pair_rel: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass returning `(raw_logit, scaled_logit, base_logit)`."""
        if tokens.ndim == 4:
            is_se = self._compute_is_se(tokens, global_feats, token_mask=token_mask)
            h_locus = self.encode_locus_hidden(
                tokens,
                global_feats,
                token_mask=token_mask,
                locus_mask=locus_mask,
                pair_rel=pair_rel,
            )
            raw_logit, scaled_logit, base_logit = self._apply_heads(
                h_locus, is_se, locus_mask=locus_mask, return_base=True
            )
            if locus_mask is not None:
                mask_f = locus_mask.to(raw_logit.dtype)
                raw_logit = raw_logit * mask_f
                scaled_logit = scaled_logit * mask_f
                base_logit = base_logit * mask_f
            return raw_logit, scaled_logit, base_logit

        is_se = self._compute_is_se(tokens, global_feats, token_mask=token_mask)
        h_cand = self._encode_candidates(tokens, global_feats, token_mask=token_mask)
        if joint_locus:
            h_locus = h_cand.unsqueeze(0)  # [1, M, 128]
            lmask = (
                locus_mask.unsqueeze(0)
                if (locus_mask is not None and locus_mask.ndim == 1)
                else locus_mask
            )
            pr = pair_rel.unsqueeze(0) if (pair_rel is not None and pair_rel.ndim == 3) else pair_rel
            for layer in self.locus_enc:
                h_locus = layer(h_locus, token_mask=lmask, pair_rel=pr)
            raw_2d, scaled_2d, base_2d = self._apply_heads(
                h_locus, is_se.unsqueeze(0), locus_mask=lmask, return_base=True
            )
            return raw_2d.squeeze(0), scaled_2d.squeeze(0), base_2d.squeeze(0)

        h_locus = h_cand.unsqueeze(1)  # [B, 1, 128]
        for layer in self.locus_enc:
            h_locus = layer(h_locus, token_mask=None, pair_rel=None)
        raw_2d, scaled_2d, base_2d = self._apply_heads(
            h_locus, is_se.unsqueeze(1), locus_mask=None, return_base=True
        )
        return raw_2d.squeeze(1), scaled_2d.squeeze(1), base_2d.squeeze(1)

    def forward(
        self,
        tokens: torch.Tensor,
        global_feats: torch.Tensor,
        token_mask: Optional[torch.Tensor] = None,
        locus_mask: Optional[torch.Tensor] = None,
        joint_locus: bool = False,
        pair_rel: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning `(raw_logit, scaled_logit)`."""
        raw_logit, scaled_logit, _ = self.forward_with_base(
            tokens,
            global_feats,
            token_mask=token_mask,
            locus_mask=locus_mask,
            joint_locus=joint_locus,
            pair_rel=pair_rel,
        )
        return raw_logit, scaled_logit


def eval_fp16_parity_mode(module: nn.Module) -> nn.Module:
    """Return an eval()-mode copy whose weights match CFLW v1 `f16 -> f32` quantization.

    Simulates the exact Rust `f16::to_f32()` weight representation so PyTorch
    evaluation and calibration match the Rust binary within `< 1e-3`.
    """
    cloned = copy.deepcopy(module)
    cloned.eval()
    with torch.no_grad():
        for param in cloned.parameters():
            param.copy_(param.detach().to(torch.float16).to(torch.float32))
        for buf in cloned.buffers():
            if buf.is_floating_point():
                buf.copy_(buf.detach().to(torch.float16).to(torch.float32))
    return cloned
