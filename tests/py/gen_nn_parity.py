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
    NUM_BOUNDARY_CHANNELS,
    PAIR_REL_DIM,
    PATH_GLOBAL_DIM,
    PathScorerNet,
    SCORER_D_MODEL,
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


@torch.no_grad()
def generate_golden_lines(repo_root: Path) -> List[str]:
    bnet = BoundaryNet()
    load_into_module(bnet, load_cflw_v1(repo_root / "weights" / "boundary_net.bin"))
    bnet.eval()

    p_tensors = load_cflw_v1(repo_root / "weights" / "path_scorer_net.bin")
    has_se = any(k.startswith("se_head.") for k in p_tensors)
    has_pair_bias = "locus_enc.0.pair_bias.weight" in p_tensors
    p_gdim = int(p_tensors["mlp_in.weight"].shape[1]) - SCORER_D_MODEL
    pnet = PathScorerNet(
        use_se_head=has_se,
        use_pair_bias=has_pair_bias,
        global_dim=p_gdim,
    )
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

    # Explicit PathScorerNet v8 dual-head parity case (joint K=1 and K>=2 candidates with distinct temperatures)
    pnet_v8 = PathScorerNet(use_se_head=True, use_pair_bias=False, global_dim=p_gdim)
    base_state = {
        k: v.clone()
        for k, v in p_tensors.items()
        if not k.startswith("se_head.")
        and k != "se_temperature"
        and k != "locus_enc.0.pair_bias.weight"
    }
    se_rng = np.random.default_rng(20261219)
    v8_temp = 1.35
    v8_se_temp = 0.45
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
        "se_temperature": torch.tensor([v8_se_temp], dtype=torch.float32),
    }
    base_state["temperature"] = torch.tensor([v8_temp], dtype=torch.float32)
    base_state.update(se_tensors)
    load_into_module(pnet_v8, base_state)
    pnet_v8 = eval_fp16_parity_mode(pnet_v8)

    lines.append(
        f"V8_SE_PATCH {float(pnet_v8.temperature.item()):.9g} {float(pnet_v8.se_temperature.item()):.9g}"
    )
    for tname in [
        "se_head.ln.weight",
        "se_head.ln.bias",
        "se_head.fc1.weight",
        "se_head.fc1.bias",
        "se_head.out.weight",
        "se_head.out.bias",
    ]:
        tval = pnet_v8.state_dict()[tname].cpu().numpy()
        lines.append(f"V8_SE_TENSOR {tname} {fmt_floats(tval)}")

    v8_lens = [1, 3, 1, 2]
    v8_max_t = max(v8_lens)
    v8_tok = np.zeros((len(v8_lens), v8_max_t, 12), dtype=np.float32)
    v8_mask = np.zeros((len(v8_lens), v8_max_t), dtype=bool)
    v8_glob = se_rng.uniform(-0.5, 2.5, size=(len(v8_lens), p_gdim)).astype(np.float32)
    v8_cand_toks = []
    for ci, k_ex in enumerate(v8_lens):
        t_ci = se_rng.uniform(-1.0, 3.0, size=(k_ex, 12)).astype(np.float32)
        v8_cand_toks.append(t_ci)
        v8_tok[ci, :k_ex, :] = t_ci
        v8_mask[ci, :k_ex] = True
        v8_glob[ci, 19] = 1.0 if k_ex <= 1 else 0.0

    v8_raw, v8_scaled = pnet_v8(
        torch.from_numpy(v8_tok),
        torch.from_numpy(v8_glob),
        token_mask=torch.from_numpy(v8_mask),
        joint_locus=True,
    )
    lines.append(f"PATH_LOCUS_V8 locus_v8_dual_head {len(v8_lens)}")
    for ci, k_ex in enumerate(v8_lens):
        lines.append(f"CAND {k_ex}")
        lines.append(f"TOKENS {fmt_floats(v8_cand_toks[ci])}")
        lines.append(f"GLOBAL {fmt_floats(v8_glob[ci])}")
        lines.append(f"OUT {float(v8_raw[ci]):.9g} {float(v8_scaled[ci]):.9g}")

    # Explicit PathScorerNet v9 parity case (36-dim global + dual head + locus_enc.0.pair_bias + pair_rel)
    pnet_v9 = PathScorerNet(use_se_head=True, use_pair_bias=True, global_dim=PATH_GLOBAL_DIM)
    v9_rng = np.random.default_rng(20261223)
    v9_state = {k: v.clone() for k, v in pnet_v8.state_dict().items()}
    old_mlp_w = v9_state["mlp_in.weight"]  # [128, 64 + p_gdim]
    if old_mlp_w.shape[1] == SCORER_D_MODEL + PATH_GLOBAL_DIM:
        v9_mlp_w = old_mlp_w.clone()
    else:
        extra_cols = SCORER_D_MODEL + PATH_GLOBAL_DIM - old_mlp_w.shape[1]
        v9_extra_w = torch.from_numpy(
            v9_rng.normal(0.0, 0.12, size=(128, extra_cols)).astype(np.float32)
        )
        v9_mlp_w = torch.cat([old_mlp_w, v9_extra_w], dim=1)
    v9_pair_bias_w = torch.from_numpy(
        v9_rng.normal(0.0, 0.45, size=(4, PAIR_REL_DIM)).astype(np.float32)
    )
    v9_state["mlp_in.weight"] = v9_mlp_w
    v9_state["locus_enc.0.pair_bias.weight"] = v9_pair_bias_w
    load_into_module(pnet_v9, v9_state)
    pnet_v9 = eval_fp16_parity_mode(pnet_v9)

    v9_sd = pnet_v9.state_dict()
    lines.append(f"V9_PAIR_PATCH {PATH_GLOBAL_DIM}")
    lines.append(f"V9_TENSOR mlp_in.weight {fmt_floats(v9_sd['mlp_in.weight'].cpu().numpy())}")
    lines.append(
        f"V9_TENSOR locus_enc.0.pair_bias.weight "
        f"{fmt_floats(v9_sd['locus_enc.0.pair_bias.weight'].cpu().numpy())}"
    )

    v9_lens = [3, 2, 1, 4]
    v9_m = len(v9_lens)
    v9_max_t = max(v9_lens)
    v9_tok = np.zeros((v9_m, v9_max_t, 12), dtype=np.float32)
    v9_mask = np.zeros((v9_m, v9_max_t), dtype=bool)
    v9_glob = v9_rng.uniform(-0.5, 2.5, size=(v9_m, PATH_GLOBAL_DIM)).astype(np.float32)
    v9_cand_toks = []
    for ci, k_ex in enumerate(v9_lens):
        t_ci = v9_rng.uniform(-1.0, 3.0, size=(k_ex, 12)).astype(np.float32)
        v9_cand_toks.append(t_ci)
        v9_tok[ci, :k_ex, :] = t_ci
        v9_mask[ci, :k_ex] = True
        v9_glob[ci, 19] = 1.0 if k_ex <= 1 else 0.0
    v9_pair_rel = np.zeros((v9_m, v9_m, PAIR_REL_DIM), dtype=np.float32)
    for ii in range(v9_m):
        for jj in range(v9_m):
            if ii == jj:
                v9_pair_rel[ii, jj] = [1.0, 0.0, 0.0, 0.0]
            else:
                v9_pair_rel[ii, jj] = [
                    float(v9_rng.uniform(0.0, 1.0)),
                    1.0 if (ii == 1 and jj == 0) or (ii == 2 and jj in (0, 1)) else 0.0,
                    1.0 if (ii == 0 and jj == 1) or (ii in (0, 1) and jj == 2) else 0.0,
                    float(np.clip((v9_glob[ii, 4] - v9_glob[jj, 4]) / 5.0, -1.0, 1.0)),
                ]

    v9_raw, v9_scaled = pnet_v9(
        torch.from_numpy(v9_tok),
        torch.from_numpy(v9_glob),
        token_mask=torch.from_numpy(v9_mask),
        joint_locus=True,
        pair_rel=torch.from_numpy(v9_pair_rel),
    )
    lines.append(f"PATH_LOCUS_V9 locus_v9_pair_bias {v9_m}")
    lines.append(f"PAIR_REL {fmt_floats(v9_pair_rel)}")
    for ci, k_ex in enumerate(v9_lens):
        lines.append(f"CAND {k_ex}")
        lines.append(f"TOKENS {fmt_floats(v9_cand_toks[ci])}")
        lines.append(f"GLOBAL {fmt_floats(v9_glob[ci])}")
        lines.append(f"OUT {float(v9_raw[ci]):.9g} {float(v9_scaled[ci]):.9g}")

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
