# Confluence Embedded Neural Weights (`CFLW` v1)

This directory contains the compile-time embedded fp16 weight archives compiled into the `confluence` binary:

- `boundary_net.bin` — `BoundaryNet v4` (83 fp16 tensors, 97,101 bytes): 1D multi-scale dilated depthwise-separable ResNet with a coarse 10-bp encoder and fine 1-bp refiner.
- `path_scorer_net.bin` — `PathScorerNet v8` (72 fp16 tensors, 578,871 bytes): Pre-LN Transformer exon-chain encoder, attention pooling, residual MLP, locus-level Set-Transformer, dual multi-exon / single-exon heads, and calibrated temperature scalars (`temperature`, `se_temperature`).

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
