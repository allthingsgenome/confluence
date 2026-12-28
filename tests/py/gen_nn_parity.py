#!/usr/bin/env python3
"""
PyTorch reference implementation of BoundaryNet and PathScorerNet (matching src/nn/*.rs).
Loads CFLW v1 weights from weights/boundary_net.bin and weights/path_scorer_net.bin
as fp16 -> fp32 (`half().float()`), evaluates structured + seeded random inputs, and
writes/checks tests/fixtures/nn_parity_golden.txt for Rust-vs-PyTorch parity (< 1e-3).
"""

from __future__ import annotations

import argparse
import math
import struct
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.models import (  # noqa: E402
    BoundaryNet,
    LOCUS_COMP_IN_DIM,
    LOCUS_COMP_ME_HIDDEN,
    LOCUS_COMP_SE_HIDDEN,
    LOCUS_N_HEADS,
    NUM_BOUNDARY_CHANNELS,
    PAIR_REL_DIM,
    PATH_GLOBAL_DIM,
    PATH_GLOBAL_DIM_EXTENDED,
    PathScorerNet,
    SCORER_D_MODEL,
    SCORER_MULTIVIEW_POOL_DIM,
    SCORER_MV_PROJ_DIM,
    eval_fp16_parity_mode,
)

CFLW_MAGIC = b"CFLW"
CFLW_VERSION = 1
CFLW_DTYPE_F16 = 1


def load_cflw_v1(path: Path) -> Dict[str, torch.Tensor]:
    raw = path.read_bytes()
    magic, version, num_tensors = struct.unpack_from("<4sHI", raw, 0)
    if magic != CFLW_MAGIC or version != CFLW_VERSION:
        raise ValueError(f"Invalid CFLW header in {path}: magic={magic!r}, version={version}")
    offset = 10
    tensors: Dict[str, torch.Tensor] = {}
    for _ in range(num_tensors):
        (name_len,) = struct.unpack_from("<H", raw, offset)
        offset += 2
        name = raw[offset : offset + name_len].decode("utf-8")
        offset += name_len
        (ndims,) = struct.unpack_from("<B", raw, offset)
        offset += 1
        shape = struct.unpack_from(f"<{ndims}I", raw, offset)
        offset += 4 * ndims
        (dtype,) = struct.unpack_from("<B", raw, offset)
        offset += 1
        if dtype != CFLW_DTYPE_F16:
            raise ValueError(f"Unsupported dtype {dtype} for {name}")
        numel = 1
        for d in shape:
            numel *= d
        arr = np.frombuffer(raw, dtype="<f2", count=numel, offset=offset).copy()
        offset += 2 * numel
        # Match Rust: f16 -> f32
        t = torch.from_numpy(arr).reshape(shape).half().float()
        tensors[name] = t
    if offset != len(raw):
        raise ValueError(f"Trailing bytes in {path}: offset={offset}, len={len(raw)}")
    return tensors


def load_into_module(module: nn.Module, state: Dict[str, torch.Tensor]) -> None:
    missing, unexpected = module.load_state_dict(state, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"State dict mismatch: missing={missing}, unexpected={unexpected}")


def fmt_floats(arr: np.ndarray) -> str:
    flat = arr.reshape(-1).astype(np.float32)
    return " ".join(f"{float(v):.9g}" for v in flat)


def _lcg_exact_f16_tensor(shape: tuple[int, ...], seed: int, center: float = 0.0) -> torch.Tensor:
    """Exact power-of-2 binary fractions representable with 0 ULP error in both f16 and f32."""
    n = 1
    for d in shape:
        n *= d
    s = seed & 0xFFFFFFFF
    vals = np.empty(n, dtype=np.float32)
    for idx in range(n):
        s = (s * 1664525 + 1013904223) & 0xFFFFFFFF
        k = (s >> 23) - 256
        vals[idx] = center + (k / 1024.0)
    return torch.from_numpy(vals.reshape(shape)).half().float()


def build_deterministic_unified_state_dict(
    *,
    global_dim: int = PATH_GLOBAL_DIM_EXTENDED,
    temp: float = 1.25,
    se_temp: float = 0.625,
    me_post_bias: float = 0.125,
    se_post_bias: float = -0.1875,
) -> Dict[str, torch.Tensor]:
    """Deterministic zero-ULP exact-f16 state_dict matching Rust's parity builder."""
    seed = 2026
    state: Dict[str, torch.Tensor] = {}

    def next_w(shape: tuple[int, ...]) -> torch.Tensor:
        nonlocal seed
        seed = (seed + 31) & 0xFFFFFFFF
        return _lcg_exact_f16_tensor(shape, seed, 0.0)

    def next_ln(shape: tuple[int, ...]) -> torch.Tensor:
        nonlocal seed
        seed = (seed + 31) & 0xFFFFFFFF
        return _lcg_exact_f16_tensor(shape, seed, 1.0)

    state["tok_proj.weight"] = next_w((64, 12))
    state["tok_proj.bias"] = next_w((64,))
    state["tok_ln.weight"] = next_ln((64,))
    state["tok_ln.bias"] = next_w((64,))

    for i in range(2):
        p = f"enc.{i}"
        state[f"{p}.ln1.weight"] = next_ln((64,))
        state[f"{p}.ln1.bias"] = next_w((64,))
        state[f"{p}.qkv.weight"] = next_w((192, 64))
        state[f"{p}.qkv.bias"] = next_w((192,))
        state[f"{p}.out_proj.weight"] = next_w((64, 64))
        state[f"{p}.out_proj.bias"] = next_w((64,))
        state[f"{p}.ln2.weight"] = next_ln((64,))
        state[f"{p}.ln2.bias"] = next_w((64,))
        state[f"{p}.ff1.weight"] = next_w((128, 64))
        state[f"{p}.ff1.bias"] = next_w((128,))
        state[f"{p}.ff2.weight"] = next_w((64, 128))
        state[f"{p}.ff2.bias"] = next_w((64,))

    state["pool.attn.weight"] = next_w((1, 64))
    state["pool.attn.bias"] = next_w((1,))
    state["pool.junc_proj.weight"] = next_w((SCORER_MV_PROJ_DIM, 64))
    state["pool.junc_proj.bias"] = next_w((SCORER_MV_PROJ_DIM,))
    state["pool.first_proj.weight"] = next_w((SCORER_MV_PROJ_DIM, 64))
    state["pool.first_proj.bias"] = next_w((SCORER_MV_PROJ_DIM,))
    state["pool.last_proj.weight"] = next_w((SCORER_MV_PROJ_DIM, 64))
    state["pool.last_proj.bias"] = next_w((SCORER_MV_PROJ_DIM,))

    fusion_in = SCORER_MULTIVIEW_POOL_DIM + global_dim
    state["mlp_in.weight"] = next_w((128, fusion_in))
    state["mlp_in.bias"] = next_w((128,))
    state["mlp_in_ln.weight"] = next_ln((128,))
    state["mlp_in_ln.bias"] = next_w((128,))

    for i in range(2):
        p = f"res.{i}"
        state[f"{p}.ln1.weight"] = next_ln((128,))
        state[f"{p}.ln1.bias"] = next_w((128,))
        state[f"{p}.fc1.weight"] = next_w((128, 128))
        state[f"{p}.fc1.bias"] = next_w((128,))
        state[f"{p}.ln2.weight"] = next_ln((128,))
        state[f"{p}.ln2.bias"] = next_w((128,))
        state[f"{p}.fc2.weight"] = next_w((128, 128))
        state[f"{p}.fc2.bias"] = next_w((128,))

    for li in range(2):
        lp = f"locus_enc.{li}"
        state[f"{lp}.ln1.weight"] = next_ln((128,))
        state[f"{lp}.ln1.bias"] = next_w((128,))
        state[f"{lp}.qkv.weight"] = next_w((384, 128))
        state[f"{lp}.qkv.bias"] = next_w((384,))
        state[f"{lp}.pair_bias.weight"] = next_w((LOCUS_N_HEADS, PAIR_REL_DIM))
        state[f"{lp}.out_proj.weight"] = next_w((128, 128))
        state[f"{lp}.out_proj.bias"] = next_w((128,))
        state[f"{lp}.ln2.weight"] = next_ln((128,))
        state[f"{lp}.ln2.bias"] = next_w((128,))
        state[f"{lp}.ff1.weight"] = next_w((256, 128))
        state[f"{lp}.ff1.bias"] = next_w((256,))
        state[f"{lp}.ff2.weight"] = next_w((128, 256))
        state[f"{lp}.ff2.bias"] = next_w((128,))

    state["head.weight"] = next_w((1, 128))
    state["head.bias"] = next_w((1,))
    state["temperature"] = torch.tensor([temp], dtype=torch.float32).half().float()

    state["se_head.ln.weight"] = next_ln((128,))
    state["se_head.ln.bias"] = next_w((128,))
    state["se_head.fc1.weight"] = next_w((64, 128))
    state["se_head.fc1.bias"] = next_w((64,))
    state["se_head.out.weight"] = next_w((1, 64))
    state["se_head.out.bias"] = next_w((1,))
    state["se_temperature"] = torch.tensor([se_temp], dtype=torch.float32).half().float()

    state["comp_head.ln.weight"] = next_ln((LOCUS_COMP_IN_DIM,))
    state["comp_head.ln.bias"] = next_w((LOCUS_COMP_IN_DIM,))
    state["comp_head.fc1.weight"] = next_w((LOCUS_COMP_ME_HIDDEN, LOCUS_COMP_IN_DIM))
    state["comp_head.fc1.bias"] = next_w((LOCUS_COMP_ME_HIDDEN,))
    state["comp_head.out.weight"] = next_w((1, LOCUS_COMP_ME_HIDDEN))
    state["comp_head.out.bias"] = next_w((1,))
    state["comp_head.post_bias"] = torch.tensor([me_post_bias], dtype=torch.float32).half().float()

    state["se_comp_head.ln.weight"] = next_ln((LOCUS_COMP_IN_DIM,))
    state["se_comp_head.ln.bias"] = next_w((LOCUS_COMP_IN_DIM,))
    state["se_comp_head.fc1.weight"] = next_w((LOCUS_COMP_SE_HIDDEN, LOCUS_COMP_IN_DIM))
    state["se_comp_head.fc1.bias"] = next_w((LOCUS_COMP_SE_HIDDEN,))
    state["se_comp_head.out.weight"] = next_w((1, LOCUS_COMP_SE_HIDDEN))
    state["se_comp_head.out.bias"] = next_w((1,))
    state["se_comp_head.post_bias"] = torch.tensor([se_post_bias], dtype=torch.float32).half().float()
    return state


@torch.no_grad()
def generate_golden_lines(repo_root: Path) -> List[str]:
    bnet = BoundaryNet()
    load_into_module(bnet, load_cflw_v1(repo_root / "weights" / "boundary_net.bin"))
    bnet.eval()

    p_tensors = load_cflw_v1(repo_root / "weights" / "path_scorer_net.bin")
    pnet = PathScorerNet.from_state_dict_config(p_tensors)
    p_gdim = pnet.global_dim
    load_into_module(pnet, p_tensors)
    pnet.eval()

    rng = np.random.default_rng(20261216)
    lines: List[str] = ["# confluence NN PyTorch (half().float()) parity golden fixture"]

    # BoundaryNet coarse cases
    for name, length in [("coarse_structured_64", 64), ("coarse_random_137", 137)]:
        if "structured" in name:
            x_np = np.zeros((1, NUM_BOUNDARY_CHANNELS, length), dtype=np.float32)
            for c in range(NUM_BOUNDARY_CHANNELS):
                for t in range(length):
                    x_np[0, c, t] = math.sin(0.15 * c + 0.08 * t) + 0.3 * math.cos(0.2 * t)
            x_np[0, 13, :] = 1.0  # has_rna
            x_np[0, 14, :] = 1.0  # has_nascent
        else:
            x_np = rng.normal(0.0, 1.5, size=(1, NUM_BOUNDARY_CHANNELS, length)).astype(np.float32)

        x_t = torch.from_numpy(x_np)
        tss, tes, ttz, split, state_p = bnet.forward_coarse(x_t)
        # state_p is [1, 4, L] -> transpose to [L, 4] matching Rust Vec<[f32; 4]>
        state_l4 = state_p[0].transpose(0, 1).contiguous().numpy()

        lines.append(f"BOUNDARY_COARSE {name} {length}")
        lines.append(f"IN {fmt_floats(x_np[0])}")
        lines.append(f"OUT_TSS_LOGITS {fmt_floats(tss[0].numpy())}")
        lines.append(f"OUT_TES_LOGITS {fmt_floats(tes[0].numpy())}")
        lines.append(f"OUT_TTZ_LOGITS {fmt_floats(ttz[0].numpy())}")
        lines.append(f"OUT_SPLIT_LOGITS {fmt_floats(split[0].numpy())}")
        lines.append(f"OUT_STATE_PROBS {fmt_floats(state_l4)}")

    # BoundaryNet fine case (513 bp)
    fine_np = np.zeros((1, NUM_BOUNDARY_CHANNELS, 513), dtype=np.float32)
    for c in range(NUM_BOUNDARY_CHANNELS):
        for t in range(513):
            fine_np[0, c, t] = math.cos(0.11 * c - 0.04 * t) + 0.2 * rng.normal()
    ftss, ftes, fsplit = bnet.forward_fine(torch.from_numpy(fine_np))
    lines.append("BOUNDARY_FINE fine_513 513")
    lines.append(f"IN {fmt_floats(fine_np[0])}")
    lines.append(f"OUT_TSS_LOGITS {fmt_floats(ftss[0].numpy())}")
    lines.append(f"OUT_TES_LOGITS {fmt_floats(ftes[0].numpy())}")
    lines.append(f"OUT_SPLIT_LOGITS {fmt_floats(fsplit[0].numpy())}")

    # PathScorerNet M=1 cases (single-exon + multi-exon, matching embedded global_dim)
    for name, seq_len in [
        ("single_exon_1", 1),
        ("multi_exon_3", 3),
        ("multi_exon_7", 7),
        ("long_chain_15", 15),
    ]:
        tok_np = rng.uniform(-1.0, 3.0, size=(1, seq_len, 12)).astype(np.float32)
        glob_np = rng.uniform(-0.5, 2.5, size=(1, p_gdim)).astype(np.float32)
        glob_np[:, 19] = 1.0 if seq_len <= 1 else 0.0
        raw, scaled = pnet(torch.from_numpy(tok_np), torch.from_numpy(glob_np))
        lines.append(f"PATH_SCORER {name} {seq_len}")
        lines.append(f"TOKENS {fmt_floats(tok_np[0])}")
        lines.append(f"GLOBAL {fmt_floats(glob_np[0])}")
        lines.append(f"OUT {float(raw[0]):.9g} {float(scaled[0]):.9g}")

    # PathScorerNet M=3 Set-Transformer locus-batch case (joint_locus=True)
    locus_lens = [3, 2, 4]
    max_t = max(locus_lens)
    batch_tok = np.zeros((len(locus_lens), max_t, 12), dtype=np.float32)
    batch_mask = np.zeros((len(locus_lens), max_t), dtype=bool)
    batch_glob = rng.uniform(-0.5, 2.5, size=(len(locus_lens), p_gdim)).astype(np.float32)
    cand_toks = []
    for ci, k_ex in enumerate(locus_lens):
        t_ci = rng.uniform(-1.0, 3.0, size=(k_ex, 12)).astype(np.float32)
        cand_toks.append(t_ci)
        batch_tok[ci, :k_ex, :] = t_ci
        batch_mask[ci, :k_ex] = True
        batch_glob[ci, 19] = 1.0 if k_ex <= 1 else 0.0

    raw_loc, scaled_loc = pnet(
        torch.from_numpy(batch_tok),
        torch.from_numpy(batch_glob),
        token_mask=torch.from_numpy(batch_mask),
        joint_locus=True,
    )
    lines.append(f"PATH_LOCUS locus_m3_batch {len(locus_lens)}")
    for ci, k_ex in enumerate(locus_lens):
        lines.append(f"CAND {k_ex}")
        lines.append(f"TOKENS {fmt_floats(cand_toks[ci])}")
        lines.append(f"GLOBAL {fmt_floats(batch_glob[ci])}")
        lines.append(f"OUT {float(raw_loc[ci]):.9g} {float(scaled_loc[ci]):.9g}")

    # Explicit PathScorerNet legacy dual-head parity case (joint K=1 and K>=2 candidates with distinct temperatures)
    dual_gdim = PATH_GLOBAL_DIM
    pnet_dual = PathScorerNet(use_se_head=True, use_pair_bias=False, global_dim=dual_gdim)
    p_pool_dim = SCORER_MULTIVIEW_POOL_DIM if pnet.use_multiview_pool else SCORER_D_MODEL
    base_state = {}
    for k, v in p_tensors.items():
        if (
            k.startswith("se_head.")
            or k == "se_temperature"
            or k == "locus_enc.0.pair_bias.weight"
            or k.startswith("locus_enc.1.")
            or k.startswith("comp_head.")
            or k.startswith("se_comp_head.")
            or k.startswith("pool.junc_proj.")
            or k.startswith("pool.first_proj.")
            or k.startswith("pool.last_proj.")
        ):
            continue
        if k == "mlp_in.weight" and (p_pool_dim != SCORER_D_MODEL or p_gdim != dual_gdim):
            base_state[k] = torch.cat(
                [v[:, :SCORER_D_MODEL], v[:, p_pool_dim : p_pool_dim + dual_gdim]], dim=1
            ).clone()
        else:
            base_state[k] = v.clone()
    se_rng = np.random.default_rng(20261219)
    dual_temp = 1.35
    dual_se_temp = 0.45
    se_tensors = {
        "se_head.ln.weight": torch.from_numpy(
            se_rng.uniform(0.7, 1.3, size=(128,)).astype(np.float32)
        ),
        "se_head.ln.bias": torch.from_numpy(
            se_rng.normal(0.0, 0.2, size=(128,)).astype(np.float32)
        ),
        "se_head.fc1.weight": torch.from_numpy(
            se_rng.normal(0.0, 0.15, size=(64, 128)).astype(np.float32)
        ),
        "se_head.fc1.bias": torch.from_numpy(
            se_rng.normal(0.0, 0.2, size=(64,)).astype(np.float32)
        ),
        "se_head.out.weight": torch.from_numpy(
            se_rng.normal(0.0, 0.2, size=(1, 64)).astype(np.float32)
        ),
        "se_head.out.bias": torch.tensor([0.35], dtype=torch.float32),
        "se_temperature": torch.tensor([dual_se_temp], dtype=torch.float32),
    }
    base_state["temperature"] = torch.tensor([dual_temp], dtype=torch.float32)
    base_state.update(se_tensors)
    load_into_module(pnet_dual, base_state)
    pnet_dual = eval_fp16_parity_mode(pnet_dual)

    lines.append(
        f"SE_HEAD_PATCH {float(pnet_dual.temperature.item()):.9g} {float(pnet_dual.se_temperature.item()):.9g}"
    )
    for tname in [
        "se_head.ln.weight",
        "se_head.ln.bias",
        "se_head.fc1.weight",
        "se_head.fc1.bias",
        "se_head.out.weight",
        "se_head.out.bias",
    ]:
        tval = pnet_dual.state_dict()[tname].cpu().numpy()
        lines.append(f"SE_HEAD_TENSOR {tname} {fmt_floats(tval)}")

    dual_lens = [1, 3, 1, 2]
    dual_max_t = max(dual_lens)
    dual_tok = np.zeros((len(dual_lens), dual_max_t, 12), dtype=np.float32)
    dual_mask = np.zeros((len(dual_lens), dual_max_t), dtype=bool)
    dual_glob = se_rng.uniform(-0.5, 2.5, size=(len(dual_lens), dual_gdim)).astype(np.float32)
    dual_cand_toks = []
    for ci, k_ex in enumerate(dual_lens):
        t_ci = se_rng.uniform(-1.0, 3.0, size=(k_ex, 12)).astype(np.float32)
        dual_cand_toks.append(t_ci)
        dual_tok[ci, :k_ex, :] = t_ci
        dual_mask[ci, :k_ex] = True
        dual_glob[ci, 19] = 1.0 if k_ex <= 1 else 0.0

    dual_raw, dual_scaled = pnet_dual(
        torch.from_numpy(dual_tok),
        torch.from_numpy(dual_glob),
        token_mask=torch.from_numpy(dual_mask),
        joint_locus=True,
    )
    lines.append(f"PATH_LOCUS_DUAL_HEAD locus_dual_head {len(dual_lens)}")
    for ci, k_ex in enumerate(dual_lens):
        lines.append(f"CAND {k_ex}")
        lines.append(f"TOKENS {fmt_floats(dual_cand_toks[ci])}")
        lines.append(f"GLOBAL {fmt_floats(dual_glob[ci])}")
        lines.append(f"OUT {float(dual_raw[ci]):.9g} {float(dual_scaled[ci]):.9g}")

    # Explicit PathScorerNet pair-bias parity case (36-dim global + dual head + locus_enc.0.pair_bias + pair_rel)
    pnet_pair = PathScorerNet(use_se_head=True, use_pair_bias=True, global_dim=PATH_GLOBAL_DIM)
    pair_rng = np.random.default_rng(20261223)
    pair_state = {k: v.clone() for k, v in pnet_dual.state_dict().items()}
    old_mlp_w = pair_state["mlp_in.weight"]  # [128, 64 + p_gdim]
    if old_mlp_w.shape[1] == SCORER_D_MODEL + PATH_GLOBAL_DIM:
        pair_mlp_w = old_mlp_w.clone()
    else:
        extra_cols = SCORER_D_MODEL + PATH_GLOBAL_DIM - old_mlp_w.shape[1]
        pair_extra_w = torch.from_numpy(
            pair_rng.normal(0.0, 0.12, size=(128, extra_cols)).astype(np.float32)
        )
        pair_mlp_w = torch.cat([old_mlp_w, pair_extra_w], dim=1)
    pair_bias_w = torch.from_numpy(
        pair_rng.normal(0.0, 0.45, size=(4, PAIR_REL_DIM)).astype(np.float32)
    )
    pair_state["mlp_in.weight"] = pair_mlp_w
    pair_state["locus_enc.0.pair_bias.weight"] = pair_bias_w
    load_into_module(pnet_pair, pair_state)
    pnet_pair = eval_fp16_parity_mode(pnet_pair)

    pair_sd = pnet_pair.state_dict()
    lines.append(f"PAIR_BIAS_PATCH {PATH_GLOBAL_DIM}")
    lines.append(f"PAIR_BIAS_TENSOR mlp_in.weight {fmt_floats(pair_sd['mlp_in.weight'].cpu().numpy())}")
    lines.append(
        f"PAIR_BIAS_TENSOR locus_enc.0.pair_bias.weight "
        f"{fmt_floats(pair_sd['locus_enc.0.pair_bias.weight'].cpu().numpy())}"
    )

    pair_lens = [3, 2, 1, 4]
    pair_m = len(pair_lens)
    pair_max_t = max(pair_lens)
    pair_tok = np.zeros((pair_m, pair_max_t, 12), dtype=np.float32)
    pair_mask = np.zeros((pair_m, pair_max_t), dtype=bool)
    pair_glob = pair_rng.uniform(-0.5, 2.5, size=(pair_m, PATH_GLOBAL_DIM)).astype(np.float32)
    pair_cand_toks = []
    for ci, k_ex in enumerate(pair_lens):
        t_ci = pair_rng.uniform(-1.0, 3.0, size=(k_ex, 12)).astype(np.float32)
        pair_cand_toks.append(t_ci)
        pair_tok[ci, :k_ex, :] = t_ci
        pair_mask[ci, :k_ex] = True
        pair_glob[ci, 19] = 1.0 if k_ex <= 1 else 0.0
    pair_rel = np.zeros((pair_m, pair_m, PAIR_REL_DIM), dtype=np.float32)
    for ii in range(pair_m):
        for jj in range(pair_m):
            if ii == jj:
                pair_rel[ii, jj] = [1.0, 0.0, 0.0, 0.0]
            else:
                pair_rel[ii, jj] = [
                    float(pair_rng.uniform(0.0, 1.0)),
                    1.0 if (ii == 1 and jj == 0) or (ii == 2 and jj in (0, 1)) else 0.0,
                    1.0 if (ii == 0 and jj == 1) or (ii in (0, 1) and jj == 2) else 0.0,
                    float(np.clip((pair_glob[ii, 4] - pair_glob[jj, 4]) / 5.0, -1.0, 1.0)),
                ]

    pair_raw, pair_scaled = pnet_pair(
        torch.from_numpy(pair_tok),
        torch.from_numpy(pair_glob),
        token_mask=torch.from_numpy(pair_mask),
        joint_locus=True,
        pair_rel=torch.from_numpy(pair_rel),
    )
    lines.append(f"PATH_LOCUS_PAIR_BIAS locus_pair_bias {pair_m}")
    lines.append(f"PAIR_REL {fmt_floats(pair_rel)}")
    for ci, k_ex in enumerate(pair_lens):
        lines.append(f"CAND {k_ex}")
        lines.append(f"TOKENS {fmt_floats(pair_cand_toks[ci])}")
        lines.append(f"GLOBAL {fmt_floats(pair_glob[ci])}")
        lines.append(f"OUT {float(pair_raw[ci]):.9g} {float(pair_scaled[ci]):.9g}")

    # Explicit Unified PathScorerNet parity case:
    # multi-view pooling (180) + 48-dim globals + 2-layer pair-biased locus encoder
    # + dual ME/SE heads + residual locus-relative competition (comp_head + se_comp_head)
    uni_sd = build_deterministic_unified_state_dict(
        global_dim=PATH_GLOBAL_DIM_EXTENDED,
        temp=1.25,
        se_temp=0.625,
        me_post_bias=0.125,
        se_post_bias=-0.1875,
    )
    pnet_uni = PathScorerNet.from_state_dict_config(uni_sd)
    load_into_module(pnet_uni, uni_sd)
    pnet_uni.eval()

    uni_rng = np.random.default_rng(20261227)
    uni_lens = [1, 2, 5, 1, 3]
    uni_m = len(uni_lens)
    uni_max_t = max(uni_lens)
    uni_tok = np.zeros((uni_m, uni_max_t, 12), dtype=np.float32)
    uni_mask = np.zeros((uni_m, uni_max_t), dtype=bool)
    uni_glob = uni_rng.uniform(-0.5, 2.5, size=(uni_m, PATH_GLOBAL_DIM_EXTENDED)).astype(np.float32)
    uni_cand_toks = []
    for ci, k_ex in enumerate(uni_lens):
        t_ci = uni_rng.uniform(-1.0, 3.0, size=(k_ex, 12)).astype(np.float32)
        uni_cand_toks.append(t_ci)
        uni_tok[ci, :k_ex, :] = t_ci
        uni_mask[ci, :k_ex] = True
        uni_glob[ci, 19] = 1.0 if k_ex <= 1 else 0.0
    uni_pr = np.zeros((uni_m, uni_m, PAIR_REL_DIM), dtype=np.float32)
    for ii in range(uni_m):
        for jj in range(uni_m):
            if ii == jj:
                uni_pr[ii, jj] = [1.0, 0.0, 0.0, 0.0]
            else:
                uni_pr[ii, jj] = [
                    float(uni_rng.uniform(0.0, 1.0)),
                    1.0 if (ii == 1 and jj == 2) or (ii == 0 and jj == 2) else 0.0,
                    1.0 if (ii == 2 and jj in (0, 1)) else 0.0,
                    float(np.clip((uni_glob[ii, 4] - uni_glob[jj, 4]) / 5.0, -1.0, 1.0)),
                ]

    uni_raw, uni_scaled = pnet_uni(
        torch.from_numpy(uni_tok),
        torch.from_numpy(uni_glob),
        token_mask=torch.from_numpy(uni_mask),
        joint_locus=True,
        pair_rel=torch.from_numpy(uni_pr),
    )
    # Also evaluate candidate 2 as an M=1 singleton to verify M=1 multi-view + comp_head parity
    uni_s1_raw, uni_s1_scaled = pnet_uni(
        torch.from_numpy(uni_cand_toks[2][None, :, :]),
        torch.from_numpy(uni_glob[2:3]),
    )
    lines.append(
        f"PATH_LOCUS_UNIFIED locus_unified_48dim {PATH_GLOBAL_DIM_EXTENDED} {uni_m}"
    )
    lines.append(f"PAIR_REL {fmt_floats(uni_pr)}")
    for ci, k_ex in enumerate(uni_lens):
        lines.append(f"CAND {k_ex}")
        lines.append(f"TOKENS {fmt_floats(uni_cand_toks[ci])}")
        lines.append(f"GLOBAL {fmt_floats(uni_glob[ci])}")
        lines.append(f"OUT {float(uni_raw[ci]):.9g} {float(uni_scaled[ci]):.9g}")
    lines.append(f"OUT_SINGLETON2 {float(uni_s1_raw[0]):.9g} {float(uni_s1_scaled[0]):.9g}")

    return lines


def assert_golden_lines_match(
    existing_lines: List[str],
    expected_lines: List[str],
    *,
    atol: float = 1e-4,
) -> float:
    """Compare golden parity fixture lines with exact structural/input matching and numeric float tolerance.

    PyTorch CPU BLAS/SIMD backends (e.g. AVX-512 vs AVX2/NEON) can differ by ~1e-6 on fp32 reductions,
    so `OUT*` numeric payloads are compared with `atol` while all headers, shapes, and inputs must match exactly.
    """
    assert len(existing_lines) == len(expected_lines), (
        f"Golden fixture line count mismatch: {len(existing_lines)} != {len(expected_lines)}"
    )
    max_diff = 0.0
    for idx, (got_line, exp_line) in enumerate(zip(existing_lines, expected_lines), start=1):
        if got_line == exp_line:
            continue
        got_parts = got_line.split()
        exp_parts = exp_line.split()
        assert got_parts and exp_parts and got_parts[0] == exp_parts[0], (
            f"Golden fixture mismatch at line {idx}: {got_line[:80]!r} != {exp_line[:80]!r}"
        )
        tag = got_parts[0]
        if tag.startswith("OUT"):
            assert len(got_parts) == len(exp_parts), (
                f"Golden fixture value count mismatch at line {idx} ({tag}): "
                f"{len(got_parts) - 1} != {len(exp_parts) - 1}"
            )
            got_arr = np.asarray([float(x) for x in got_parts[1:]], dtype=np.float64)
            exp_arr = np.asarray([float(x) for x in exp_parts[1:]], dtype=np.float64)
            diff = float(np.max(np.abs(got_arr - exp_arr))) if got_arr.size else 0.0
            max_diff = max(max_diff, diff)
            assert diff <= atol, (
                f"Golden fixture numeric drift at line {idx} ({tag}): max_abs={diff:.3e} > {atol:.1e}"
            )
        else:
            raise AssertionError(
                f"Golden fixture structural/input mismatch at line {idx}: {got_line[:120]!r} != {exp_line[:120]!r}"
            )
    return max_diff


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="Verify existing fixture matches PyTorch output")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent.parent
    fixture_path = repo_root / "tests" / "fixtures" / "nn_parity_golden.txt"
    lines = generate_golden_lines(repo_root)
    payload = "\n".join(lines) + "\n"

    if args.check:
        existing_lines = fixture_path.read_text().splitlines()
        max_diff = assert_golden_lines_match(existing_lines, lines, atol=1e-4)
        print(
            f"Verified {fixture_path} matches PyTorch half().float() outputs "
            f"(max_abs_diff={max_diff:.3e} <= 1e-4)."
        )
    else:
        fixture_path.parent.mkdir(parents=True, exist_ok=True)
        fixture_path.write_text(payload)
        print(f"Wrote {fixture_path} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
