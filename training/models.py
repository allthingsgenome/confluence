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
PATH_GLOBAL_DIM = 36
PAIR_REL_DIM = 4
SCORER_D_MODEL = 64
SCORER_N_HEADS = 4
SCORER_D_HEAD = 16
SCORER_D_FF = 128
SCORER_MLP_DIM = 128
SCORER_SE_HEAD_HIDDEN = 64
LOCUS_N_HEADS = 4
LOCUS_D_FF = 256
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
    """BoundaryNet v5: 24-ch coarse (10 bp) + fine (1 bp) predictor with pointwise LayerNorm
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


class PathScorerNet(nn.Module):
    """Calibrated exon-chain & locus-level cross-candidate transcript scorer (v7, v8, v9)."""

    def __init__(
        self,
        use_se_head: bool = True,
        use_pair_bias: bool = True,
        global_dim: int = PATH_GLOBAL_DIM,
    ) -> None:
        super().__init__()
        self.use_se_head = use_se_head
        self.use_pair_bias = use_pair_bias
        self.global_dim = int(global_dim)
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
        self.mlp_in = nn.Linear(
            SCORER_D_MODEL + self.global_dim, SCORER_MLP_DIM, bias=True
        )
        self.mlp_in_ln = nn.LayerNorm(SCORER_MLP_DIM, eps=1e-5)
        self.res = nn.ModuleList([ResMlpBlock(SCORER_MLP_DIM) for _ in range(2)])
        self.locus_enc = nn.ModuleList(
            [
                TransformerEncoderLayer(
                    SCORER_MLP_DIM,
                    LOCUS_N_HEADS,
                    LOCUS_D_FF,
                    use_pair_bias=use_pair_bias,
                )
            ]
        )
        self.head = nn.Linear(SCORER_MLP_DIM, 1, bias=True)
        self.register_buffer("temperature", torch.ones(1, dtype=torch.float32))
        if use_se_head:
            self.se_head = nn.Module()
            self.se_head.ln = nn.LayerNorm(SCORER_MLP_DIM, eps=1e-5)
            self.se_head.fc1 = nn.Linear(SCORER_MLP_DIM, SCORER_SE_HEAD_HIDDEN, bias=True)
            self.se_head.out = nn.Linear(SCORER_SE_HEAD_HIDDEN, 1, bias=True)
            self.register_buffer("se_temperature", torch.ones(1, dtype=torch.float32))
        else:
            self.se_head = None
            self.se_temperature = None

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

    def _apply_heads(
        self,
        h_out: torch.Tensor,
        is_se: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        raw_main = self.head(h_out).squeeze(-1)
        temp_main = torch.clamp(self.temperature.to(raw_main.dtype), min=MIN_TEMPERATURE)
        scaled_main = raw_main / temp_main
        if not self.use_se_head or self.se_head is None or self.se_temperature is None:
            return raw_main, scaled_main

        se_h = F.silu(self.se_head.fc1(self.se_head.ln(h_out)))
        raw_se = self.se_head.out(se_h).squeeze(-1)
        se_temp = torch.clamp(self.se_temperature.to(raw_se.dtype), min=MIN_TEMPERATURE)
        scaled_se = raw_se / se_temp

        raw_logit = torch.where(is_se, raw_se, raw_main)
        scaled_logit = torch.where(is_se, scaled_se, scaled_main)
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
        """Encode `[N, T, 12]` + `[N, 29]` into pre-locus embeddings `[N, 128]`."""
        bsz, seq_len, _ = tokens.shape
        if seq_len == 0:
            path_embed = tokens.new_zeros((bsz, SCORER_D_MODEL))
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
            path_embed = (attn_w.unsqueeze(-1) * h).sum(dim=1)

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

    def forward(
        self,
        tokens: torch.Tensor,
        global_feats: torch.Tensor,
        token_mask: Optional[torch.Tensor] = None,
        locus_mask: Optional[torch.Tensor] = None,
        joint_locus: bool = False,
        pair_rel: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning `(raw_logit, scaled_logit)`.

        Supports two input layouts:
          1. Locus-batched (`tokens.ndim == 4`):
             `tokens: [B_loci, M, T, 12]`, `global_feats: [B_loci, M, G]`,
             `token_mask: [B_loci, M, T]`, `locus_mask: [B_loci, M]`,
             `pair_rel: Optional[[B_loci, M, M, 4]]`
             -> returns `([B_loci, M], [B_loci, M])`.
          2. Candidate-batched (`tokens.ndim == 3`):
             `tokens: [B, T, 12]`, `global_feats: [B, G]`, `token_mask: [B, T]`.
             If `joint_locus=False` (default), scores each item as an `M=1` singleton locus;
             if `joint_locus=True`, treats all `B` items as siblings of one locus `[1, B, 128]`
             with optional `pair_rel: [B, B, 4]` or `[1, B, B, 4]`.
        """
        if tokens.ndim == 4:
            is_se = self._compute_is_se(tokens, global_feats, token_mask=token_mask)
            h_locus = self.encode_locus_hidden(
                tokens,
                global_feats,
                token_mask=token_mask,
                locus_mask=locus_mask,
                pair_rel=pair_rel,
            )
            raw_logit, scaled_logit = self._apply_heads(h_locus, is_se)
            if locus_mask is not None:
                mask_f = locus_mask.to(raw_logit.dtype)
                raw_logit = raw_logit * mask_f
                scaled_logit = scaled_logit * mask_f
            return raw_logit, scaled_logit

        is_se = self._compute_is_se(tokens, global_feats, token_mask=token_mask)
        h_cand = self._encode_candidates(tokens, global_feats, token_mask=token_mask)
        if joint_locus:
            h_locus = h_cand.unsqueeze(0)  # [1, M, 128]
            lmask = locus_mask.unsqueeze(0) if (locus_mask is not None and locus_mask.ndim == 1) else locus_mask
            pr = pair_rel.unsqueeze(0) if (pair_rel is not None and pair_rel.ndim == 3) else pair_rel
            for layer in self.locus_enc:
                h_locus = layer(h_locus, token_mask=lmask, pair_rel=pr)
            h_out = h_locus.squeeze(0)
        else:
            h_locus = h_cand.unsqueeze(1)  # [B, 1, 128]
            for layer in self.locus_enc:
                h_locus = layer(h_locus, token_mask=None, pair_rel=None)
            h_out = h_locus.squeeze(1)

        return self._apply_heads(h_out, is_se)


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
