# Confluence Embedded Neural Weights (`CFLW` v1)

This directory contains the compile-time embedded fp16 weight archives compiled into the `confluence` binary:

- `boundary_net.bin` — `BoundaryNet v5` (120 fp16 tensors, 143,398 bytes): 24-channel pointwise-LayerNorm 1D multi-scale dilated depthwise-separable ResNet with a 10.27 kb coarse 10-bp encoder (`d in [1..128]`) and coarse-to-fine FiLM 1-bp refiner (`d in [1..32]`). Mode-specific fp16 calibration patches are applied at load time via `src/nn/calib_patch.rs`.
- `path_scorer_net.bin` — `PathScorerNet v9` (73 fp16 tensors, 580,735 bytes): Pre-LN Transformer exon-chain encoder, attention pooling, 36-dim mechanistic global features, residual MLP, locus-level Set-Transformer with 4-dim pairwise structural relation attention bias, dual multi-exon / single-exon heads, and calibrated temperature scalars (`temperature`, `se_temperature`). Weight-souped fp16 calibration patches are applied at load time via `src/nn/calib_patch.rs`, followed by the bounded residual calibration MLP ensemble in `src/score/residual_cal.rs`.

## Binary Format (`CFLW` v1, Little-Endian)

Header (10 bytes):
- `magic`: `[u8; 4]` = `b"CFLW"`
- `version`: `u16` = `1`
- `num_tensors`: `u32`

Followed by `num_tensors` records:
- `name_len`: `u16`
- `name`: `[u8; name_len]` (UTF-8)
- `ndims`: `u8`
- `shape`: `[u32; ndims]`
- `dtype`: `u8` (`1` = IEEE 754 `f16`)
- `data`: `[u8; 2 * prod(shape)]` (row-major little-endian `f16` values)

## Training & Re-Export

Trained checkpoints are calibrated on held-out validation chromosomes (`chr8`, `chr12`) and exported to `CFLW` v1 fp16 archives using [`training/calibrate_and_export.py`](../training/calibrate_and_export.py), with fp16-parity calibration reports saved in [`training/calib_report_boundary.json`](../training/calib_report_boundary.json) and [`training/calib_report.json`](../training/calib_report.json).
