"""CFLW v1 little-endian fp16 weight I/O matching src/nn/cflw.rs and weights/README.md."""

from __future__ import annotations

import os
import struct
import tempfile
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

CFLW_MAGIC = b"CFLW"
CFLW_VERSION = 1
CFLW_DTYPE_F16 = 1

# Maximum finite IEEE 754 binary16 magnitude (65504.0).
F16_MAX = float(np.finfo(np.float16).max)


def _to_numpy_f16(tensor: torch.Tensor | np.ndarray, name: str) -> np.ndarray:
    if isinstance(tensor, torch.Tensor):
        arr = tensor.detach().cpu().to(torch.float32).numpy()
    else:
        arr = np.asarray(tensor, dtype=np.float32)

    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Tensor '{name}' contains NaN or Inf prior to CFLW f16 export")

    max_abs = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
    if max_abs > F16_MAX:
        # Clamp safely to fp16 finite range so weights never serialize as +/-inf.
        arr = np.clip(arr, -F16_MAX, F16_MAX)

    f16 = arr.astype("<f2")
    if not np.all(np.isfinite(f16.astype(np.float32))):
        raise ValueError(f"Tensor '{name}' overflowed IEEE 754 binary16")
    return f16


def save_cflw_fp16(
    state_dict: Mapping[str, torch.Tensor | np.ndarray],
    path: str | Path,
    *,
    tensor_order: Optional[Sequence[str]] = None,
) -> Tuple[int, int]:
    """Serialize a PyTorch state_dict or mapping of arrays into CFLW v1 fp16 format.

    Returns `(num_tensors, file_size_bytes)`.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if tensor_order is not None:
        order = list(tensor_order)
        missing = [k for k in order if k not in state_dict]
        extra = [k for k in state_dict.keys() if k not in set(order)]
        if missing or extra:
            raise ValueError(f"Tensor order mismatch: missing={missing}, extra={extra}")
    else:
        order = list(state_dict.keys())

    fd, tmp_name = tempfile.mkstemp(dir=str(out_path.parent), prefix=f".{out_path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(struct.pack("<4sHI", CFLW_MAGIC, CFLW_VERSION, len(order)))
            for name in order:
                f16 = _to_numpy_f16(state_dict[name], name)
                name_bytes = name.encode("utf-8")
                shape = f16.shape
                if len(name_bytes) > 65535:
                    raise ValueError(f"Tensor name too long: {name}")
                if len(shape) > 255:
                    raise ValueError(f"Tensor '{name}' has >255 dims: {shape}")

                fh.write(struct.pack("<H", len(name_bytes)))
                fh.write(name_bytes)
                fh.write(struct.pack("<B", len(shape)))
                if len(shape) > 0:
                    fh.write(struct.pack(f"<{len(shape)}I", *shape))
                fh.write(struct.pack("<B", CFLW_DTYPE_F16))
                fh.write(np.ascontiguousarray(f16, dtype="<f2").tobytes(order="C"))
        tmp_path.replace(out_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    return len(order), out_path.stat().st_size


def load_cflw_fp16(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
    as_f32: bool = True,
) -> Dict[str, torch.Tensor]:
    """Load a CFLW v1 little-endian f16 weight file into a PyTorch state_dict.

    When `as_f32=True` (default), returns `float32` tensors quantized through
    IEEE 754 `f16` (`half().float()`), matching Rust `f16::to_f32()`.
    """
    in_path = Path(path)
    raw = in_path.read_bytes()
    if len(raw) < 10:
        raise ValueError(f"CFLW file {in_path} is truncated ({len(raw)} bytes)")

    magic, version, num_tensors = struct.unpack_from("<4sHI", raw, 0)
    if magic != CFLW_MAGIC:
        raise ValueError(f"Invalid CFLW magic in {in_path}: {magic!r}")
    if version != CFLW_VERSION:
        raise ValueError(f"Unsupported CFLW version in {in_path}: {version}")

    offset = 10
    tensors: Dict[str, torch.Tensor] = {}
    for _ in range(num_tensors):
        if offset + 2 > len(raw):
            raise ValueError(f"Truncated tensor name length in {in_path}")
        (name_len,) = struct.unpack_from("<H", raw, offset)
        offset += 2

        if offset + name_len + 1 > len(raw):
            raise ValueError(f"Truncated tensor header in {in_path}")
        name = raw[offset : offset + name_len].decode("utf-8")
        offset += name_len

        (ndims,) = struct.unpack_from("<B", raw, offset)
        offset += 1

        if offset + 4 * ndims + 1 > len(raw):
            raise ValueError(f"Truncated shape/dtype for '{name}' in {in_path}")
        shape = struct.unpack_from(f"<{ndims}I", raw, offset) if ndims > 0 else ()
        offset += 4 * ndims

        (dtype,) = struct.unpack_from("<B", raw, offset)
        offset += 1
        if dtype != CFLW_DTYPE_F16:
            raise ValueError(f"Unsupported dtype {dtype} for '{name}' in {in_path}")

        numel = 1
        for d in shape:
            numel *= d
        byte_len = 2 * numel
        if offset + byte_len > len(raw):
            raise ValueError(f"Truncated data for '{name}' in {in_path}")

        arr = np.frombuffer(raw, dtype="<f2", count=numel, offset=offset).copy()
        offset += byte_len
        t = torch.from_numpy(arr).reshape(shape)
        if as_f32:
            t = t.half().float()
        if device is not None and str(device) != "cpu":
            t = t.to(device=device)
        tensors[name] = t

    if offset != len(raw):
        raise ValueError(f"Trailing bytes in {in_path}: offset={offset}, len={len(raw)}")

    return tensors


def verify_cflw_fp16(
    path: str | Path,
    expected_shapes: Optional[Mapping[str, Tuple[int, ...]]] = None,
) -> Tuple[int, int]:
    """Validate CFLW v1 file integrity, finiteness, and optional expected tensor shapes."""
    in_path = Path(path)
    tensors = load_cflw_fp16(in_path, as_f32=True)
    for name, t in tensors.items():
        if not bool(torch.isfinite(t).all().item()):
            raise ValueError(f"Non-finite weights in {in_path}:{name}")
    if expected_shapes is not None:
        missing = [k for k in expected_shapes if k not in tensors]
        extra = [k for k in tensors if k not in expected_shapes]
        if missing or extra:
            raise ValueError(f"Schema mismatch in {in_path}: missing={missing}, extra={extra}")
        for name, shape in expected_shapes.items():
            if tuple(tensors[name].shape) != tuple(shape):
                raise ValueError(
                    f"Shape mismatch for {in_path}:{name}: got {tuple(tensors[name].shape)}, expected {tuple(shape)}"
                )
    return len(tensors), in_path.stat().st_size
