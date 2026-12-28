# Confluence Embedded Neural Weights (`CFLW` v1 & `CFRC` v1)

This directory contains all compile-time embedded binary weight archives included into the `confluence` crate via `include_bytes!`:

| Archive | Format | Contents | Parameters | Size (bytes) |
| --- | --- | --- | --- | ---: |
| `boundary_net.bin` | `CFLW` v1 (`f16`) | `BoundaryNet` base checkpoint (10.27 kb coarse 10-bp encoder + coarse-to-fine FiLM 1-bp refiner) | 120 tensors / 69,675 `f16` | 143,398 |
| `boundary_patch_main.bin` | `CFLW` v1 (`f16`) | `BoundaryNet` RNA/Joint weight-souped calibration patch | 120 tensors / 69,675 `f16` | 143,398 |
| `boundary_patch_nasc.bin` | `CFLW` v1 (`f16`) | `BoundaryNet` nascent-mode calibration patch | 120 tensors / 69,675 `f16` | 143,398 |
| `boundary_patch_nasc_frag.bin` | `CFLW` v1 (`f16`) | `BoundaryNet` nascent-fragment-mode calibration patch | 120 tensors / 69,675 `f16` | 143,398 |
| `path_scorer_net.bin` | `CFLW` v1 (`f16`) | Unified 48-dim `PathScorerNet` checkpoint (Pre-LN Transformer exon-chain encoder, `MultiViewPool` with masked internal-junction min-pool, 2-layer pairwise-biased Locus Set-Transformer, end-to-end ME/SE `LocusCompHead` & calibrated temperatures) | 106 tensors / 458,145 `f16` | 919,174 |
| `scorer_patch.bin` | `CFLW` v1 (`f16`) | Empty (0 B) — unified `path_scorer_net.bin` is calibrated end-to-end without a separate delta patch | 0 tensors | 0 |
| `residual_cal.bin` | `CFRC` v1 (`f32`) | Legacy residual calibration MLP ensemble (bypassed at runtime for unified 106-tensor checkpoints; retained only for legacy 36-dim checkpoint compatibility) | 15 MLPs / 364,775 `f32` | 1,459,112 |

Base checkpoints (`boundary_net.bin`, `path_scorer_net.bin`) are loaded directly by `load_embedded_*()` and validated against PyTorch parity fixtures. Mode-specific calibration patches (`*_patch*.bin`, when non-empty) are loaded in `src/nn/calib_patch.rs` and applied via `apply_cflw_patch()` in `src/nn/mod.rs`. The legacy residual calibration MLP ensemble (`residual_cal.bin`) is skipped at runtime whenever `PathScorerNet::is_unified()` is true.

## Binary Format: `CFLW` v1 (Little-Endian `f16`)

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

## Binary Format: `CFRC` v1 (Little-Endian `f32`)

Header (12 bytes):
- `magic`: `[u8; 4]` = `b"CFRC"`
- `version`: `u16` = `1`
- `reserved`: `u16` = `0`
- `num_f32`: `u32` = `364775`

Followed by `num_f32` IEEE 754 little-endian `f32` values (`4 * 364,775 = 1,459,100` bytes) stored contiguously across the four ensembles in canonical order:
1. `me_99` (`D=99, H=128, N=4`, `bound=4.5`, `residual=true`): `mu[99]`, `inv_sd[99]`, then 4 members of `(w1[128*99], b1[128], w2[128*128], b2[128], w3[128], b3[1])` = 117,962 `f32`s
2. `se_99` (`D=99, H=64, N=3`, `bound=3.5`, `residual=false`): `mu[99]`, `inv_sd[99]`, then 3 members of `(w1[64*99], b1[64], w2[64*64], b2[64], w3[64], b3[1])` = 32,073 `f32`s
3. `me_115` (`D=115, H=144, N=4`, `bound=4.5`, `residual=true`): `mu[115]`, `inv_sd[115]`, then 4 members of `(w1[144*115], b1[144], w2[144*144], b2[144], w3[144], b3[1])` = 151,146 `f32`s
4. `se_115` (`D=115, H=80, N=4`, `bound=3.5`, `residual=false`): `mu[115]`, `inv_sd[115]`, then 4 members of `(w1[80*115], b1[80], w2[80*80], b2[80], w3[80], b3[1])` = 63,594 `f32`s

## Training & Re-Export

Trained checkpoints are calibrated on held-out validation chromosomes (`chr8`, `chr12`) and exported to `CFLW` v1 fp16 archives using [`training/calibrate_and_export.py`](../training/calibrate_and_export.py), with fp16-parity calibration reports saved in [`training/calib_report_boundary.json`](../training/calib_report_boundary.json) and [`training/calib_report.json`](../training/calib_report.json).
