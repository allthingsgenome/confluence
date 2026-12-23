# Confluence Track B (Neural v5 / v9) Shared Architecture & Parity Specification

**Date:** 2026-12-23  
**Base Branch:** `feat/track-c-v1` (commit `ed4b8b9`, worktree `/home/carlos/dev/transcriptome_assembly/.worktrees/track-c-v1`)  
**Goal:** Upgrade and retrain `BoundaryNet` (v4 → v5) and `PathScorerNet` (v8 → v9) on top of Track C's 4 pillars, eliminating all architectural, feature-parity, and calibration bottlenecks while preserving 100% pure-Rust bit-deterministic inference, `< 1e-3` PyTorch↔Rust fp16 parity, and strict anti-leakage hygiene.

---

## 1. Strict Anti-Leakage Contract (Non-Negotiable)

- **TRAIN_CHROMS:** `chr2, chr3, chr4, chr5, chr6, chr7, chr9, chr11, chr13, chr14, chr15, chr16, chr17, chr18, chr19, chr20, chr21, chr22`
- **VAL_CHROMS (early stopping, temperature/bias/alpha calibration ONLY):** `chr8, chr12`
- **HARD-EXCLUDED TEST_CHROMS:** `chr1, chr10, chrX` (MUST NEVER appear in any training or validation shard, BAM slice, candidate GTF, or PacBio GTF)
- **HARD-EXCLUDED CELL LINES / TISSUES / SPECIES:** `GM12878, HepG2, MCF-7, IMR-90, H1-hESC, SK-N-SH, heart, liver, frontal_cortex, brain_cortex, hetero_panel, mouse, drosophila`
- **ALLOWED TRAIN/VAL COHORTS:** `A549`, `HCT116`, `K562`, `testis` (strictly on `TRAIN_CHROMS` + `VAL_CHROMS`), plus synthetic cohorts on allowed chrom names.

---

## 2. `BoundaryNet v5` Architecture & Feature Contract

### 2.1 24-Channel Input Representation (`NUM_BOUNDARY_CHANNELS = 24`)

Both coarse (`10 bp` bins, `COARSE_BIN_SIZE = 10`) and fine (`1 bp`, `FINE_WINDOW_LEN = 513`, `FINE_HALF_WINDOW = 256`) inputs have shape `[24, L]` in genomic order before canonical strand reversal (`reverse_features_time_axis` for `Strand::Minus` so the network ALWAYS sees 5'→3' orientation):

| Ch | Name | Formula (exact Rust & Python parity) |
|---|---|---|
| `0` | `rna_sense_mean` | `log1p(mean_s(sense_cov_s / norm_s))` (0 if `N == 0`) |
| `1` | `rna_sense_max` | `log1p(max_s(sense_cov_s / norm_s))` |
| `2` | `rna_anti_mean` | `log1p(mean_s(anti_cov_s / norm_s))` |
| `3` | `rna_5p_mean` | `log1p(mean_s(starts_5p_s / norm_s))` |
| `4` | `rna_3p_mean` | `log1p(mean_s(ends_3p_s / norm_s))` |
| `5` | `rna_donor_mean` | `log1p(mean_s(donors_s / norm_s))` |
| `6` | `rna_acceptor_mean` | `log1p(mean_s(acceptors_s / norm_s))` |
| `7` | `rna_active_frac` | `(# samples with raw sense_cov_s > max(2*mu_bg_s, 0.5)) / N` |
| `8` | `nasc_sense_mean` | `log1p(mean_m(nasc_sense_m / norm_m))` (0 if `!has_nascent`) |
| `9` | `nasc_sense_max` | `log1p(max_m(nasc_sense_m / norm_m))` |
| `10` | `nasc_anti_mean` | `log1p(mean_m(nasc_anti_m / norm_m))` |
| `11` | `nasc_pause_contrast` | `log((near_100 + 0.05) / (far_2000 + 0.05))` in 5'→3' order |
| `12` | `nasc_term_contrast` | `log((up_1000 + 0.05) / (dn_1000 + 0.05))` in 5'→3' order |
| `13` | `has_rna` | `1.0` if `N > 0` else `0.0` |
| `14` | `has_nascent` | `1.0` if `has_nascent && M_matched > 0` else `0.0` |
| `15` | `is_single_nt_proseq` | `1.0` if any matched nascent track is `SingleNt3Prime` else `0.0` |
| **`16`** | **`rna_5p_max`** | `log1p(max_s(starts_5p_s / norm_s))` (eliminates $N$-fold dilution) |
| **`17`** | **`rna_3p_max`** | `log1p(max_s(ends_3p_s / norm_s))` (eliminates $N$-fold dilution) |
| **`18`** | **`rna_donor_max`** | `log1p(max_s(donors_s / norm_s))` (eliminates $N$-fold dilution) |
| **`19`** | **`rna_acceptor_max`** | `log1p(max_s(acceptors_s / norm_s))` (eliminates $N$-fold dilution) |
| **`20`** | **`rna_cov_step_contrast`** | `clamp(log((dn_mean + 0.05) / (up_mean + 0.05)), -6.0, 6.0)` on `max_s(sense_cov_s / norm_s)` in 5'→3' order over `w = 200 bp` (`20` coarse bins / `200` fine bp; 0 if `N == 0`). Positive = 5'→3' rise (TSS/exon start); negative = 5'→3' drop (TES/exon end). |
| **`21`** | **`sample_profile_dissim`** | Cross-sample cosine dissimilarity `1.0 - cos(v_left, v_right)` clamped to `[0.0, 1.0]` between per-sample normalized sense-coverage mean vectors `v_left` over `[t - w, t)` and `v_right` over `[t, t + w)` (`w = 50` coarse bins = `500 bp`; `w = 200` fine bp). Equal to `0.0` if `N <= 1` or `||v_left||_2 < 1e-3` or `||v_right||_2 < 1e-3`. |
| **`22`** | **`mean_pre_mrna_ratio`** | `clamp(mean_s(pre_mrna_ratio_s), 0.0, 1.0)` if `N > 0` else `0.0` (polyA+ vs total-RNA cue). |
| **`23`** | **`n_rna_log_scale`** | `clamp(ln_1p(N) / ln_1p(12.0), 0.0, 1.5)` if `N > 0` else `0.0`. |

**Exact Window Definitions for `Ch 20` and `Ch 21` (Zero Padding / Self-Contained):**
- In `Ch 20`: Let `m[0..L]` be `max_s(sense_cov_s / norm_s)`. Reverse `m` when `strand == Minus` into `ord[0..L]`, build prefix sum `pref[0..L+1]`. For genomic index `i` (mapping to `x = L - 1 - i` on Minus, `x = i` on Plus), `up_mean = mean_win(x - w, x)` and `dn_mean = mean_win(x, x + w)` where `mean_win(a, b)` divides `pref[clamp(b)] - pref[clamp(a)]` by `float(b - a)` (exact mirror of `compute_nascent_contrasts`!). `w = 20` for coarse, `w = 200` for fine.
- In `Ch 21`: For each RNA sample `s in 0..N`, build prefix sum `pref_s[0..L+1]` of `norm_sense[s, 0..L]`. For genomic index `t`, `v_left[s] = (pref_s[t] - pref_s[max(0, t - w)]) / w`, `v_right[s] = (pref_s[min(L, t + w)] - pref_s[t]) / w` (symmetric in genomic order, so `reverse_features_time_axis` preserves it cleanly!). Compute `dot = sum_s v_left[s] * v_right[s]`, `n_l = sqrt(sum_s v_left[s]^2)`, `n_r = sqrt(sum_s v_right[s]^2)`. If `n_l < 1e-3 || n_r < 1e-3`, output `0.0`; else `(1.0 - (dot / (n_l * n_r)).clamp(-1.0, 1.0)).clamp(0.0, 1.0)`. `w = 50` for coarse, `w = 200` for fine.

### 2.2 `BoundaryNet v5` Network Topology & `CFLW` Tensor Names

All normalization layers use **pointwise `LayerNorm(C, eps=1e-5)`** over channel axis `C` at each position `t` independently (100% length-invariant across human/mouse/Drosophila and zero chunk-seam drift!).

- **Coarse Encoder (`10 bp`, `C = 64`):**
  - Stem:
    - `coarse.stem.conv.weight`: `[64, 24, 7]` (`Conv1d(24 -> 64, k=7, pad=3, bias=False)`)
    - `coarse.stem.ln.weight`, `coarse.stem.ln.bias`: `[64]` (Pointwise `LayerNorm(64)` → `SiLU`)
  - Blocks `coarse.blocks.{0..7}` with `dilations = [1, 2, 4, 8, 16, 32, 64, 128]` (RF = `1,027 bins = 10.27 kb`):
    - Each `DilatedDWResBlockLN(C, dilation)`:
      - `dw.weight`: `[C, 1, 5]` (`k=5, pad=2*d, dilation=d, groups=C, bias=False`)
      - `ln1.weight`, `ln1.bias`: `[C]` → `SiLU`
      - `pw.weight`: `[C, C, 1]`, `pw.bias`: `[C]`
      - `ln2.weight`, `ln2.bias`: `[C]` → residual add `x + y` → `SiLU`
  - Multi-scale skip fusion: `skip = blocks[1] + blocks[3] + blocks[5] + blocks[7]`
    - `coarse.fuse.weight`: `[64, 64, 1]`, `coarse.fuse.bias`: `[64]` → `SiLU` → `coarse_fused [B, 64, L]`
  - Heads (`Conv1d(64 -> out, k=1, bias=True)`):
    - `coarse.head_tss.{weight [1,64,1], bias [1]}`
    - `coarse.head_tes.{weight [1,64,1], bias [1]}`
    - `coarse.head_ttz.{weight [1,64,1], bias [1]}`
    - `coarse.head_split.{weight [1,64,1], bias [1]}`
    - `coarse.head_state.{weight [4,64,1], bias [4]}`
- **Fine Refiner (`1 bp`, `513 bp`, `C = 32`) with Coarse-to-Fine FiLM Conditioning:**
  - Stem:
    - `fine.stem.conv.weight`: `[32, 24, 5]` (`Conv1d(24 -> 32, k=5, pad=2, bias=False)`)
    - `fine.stem.ln.weight`, `fine.stem.ln.bias`: `[32]` → `SiLU`
  - Coarse-to-Fine FiLM conditioning (applied immediately after fine stem):
    - `fine.ctx_proj.weight`: `[64, 64]`, `fine.ctx_proj.bias`: `[64]` (`Linear(64 -> 64, bias=True)`)
    - Given center coarse fused vector `c_ctx: [B, 64]` (all zeros if `None`):
      - `gb = fine.ctx_proj(c_ctx)` → `gamma = tanh(gb[:, :32])`, `beta = gb[:, 32:]`
      - `h = h * (1.0 + gamma.unsqueeze(-1)) + beta.unsqueeze(-1)`
  - Blocks `fine.blocks.{0..5}` with `dilations = [1, 2, 4, 8, 16, 32]` (RF = `257 bp = ±128 bp`):
    - Same `DilatedDWResBlockLN(32, dilation)`
  - Head:
    - `fine.head.weight`: `[3, 32, 1]`, `fine.head.bias`: `[3]` → `[tss, tes, split]`
- **Inference Chunking (`src/boundary/infer.rs`):**
  - `COARSE_CHUNK_BINS = 1024`, `COARSE_CHUNK_OVERLAP = 256`.
  - `CoarseBoundaryOut` carries `fused_lc: Vec<f32>` (`len * 64` floats in **canonical 5'→3' order**, matching the orientation fed to `forward_fine`).
  - For a fine window centered at `center_pos`, its canonical coarse bin index is:
    - `b_genomic = ((center_pos.saturating_sub(chunk_s)) / COARSE_BIN_SIZE) as usize` clamped to `0..chunk_len-1`
    - `b_canon = if strand == Strand::Minus { chunk_len - 1 - b_genomic } else { b_genomic }`
    - Pass `&coarse_out.fused_lc[b_canon * 64 .. (b_canon + 1) * 64]` to `net.forward_fine(&fine_feats, Some(ctx))`.

### 2.3 `BoundaryNet v5` Training & Tolerance-Aware Calibration
- **Training (`training/train_boundary.py`):**
  - Focal weighting enabled: `peak_loss(..., pos_weight=6.0, gamma=1.5)` + `0.35 * soft_dice_loss`.
  - Masked state loss (`coarse_state_mask`): mask unannotated bins with high normalized nascent signal (`nasc_sense_max > 0.5` where `state == 0`) to `0.0` in `training/real_data.py`.
  - Depth dropout scaling fix in `training/real_data.py`: when depth dropout multiplies raw signal by `df`, scale `sub_norms` by `max(0.1, df)` so `signal / norm` stays calibrated.
  - Fine windows in shards carry `fine_parent_coarse_idx` (`int32`) and `fine_center_bin` (`int32`, in canonical 5'→3' bin coordinates `[0, COARSE_WINDOW_BINS)`). During training, `train_boundary.py` evaluates `coarse` on each fine batch's parent coarse window (or shared batch) to extract live `coarse_ctx` with end-to-end gradient flow into `coarse` and `fine.ctx_proj`!
- **Calibration (`training/calibrate_and_export.py`):**
  - Replace exact-1-bp precision-floor bias shifting with **tolerance-aware NMS peak-F1 calibration**:
    - Coarse heads (`tss`, `tes`, `ttz`, `split`): NMS radius `2` bins (`±20 bp`), match tolerance `±2` bins (`±20 bp`), 1-to-1 greedy matching, bias search `[-0.8, +0.8]`, precision floor `0.45` (`0.50` for split), recall floor `0.30`.
    - Fine heads (`tss`, `tes`, `split`): NMS radius `25 bp`, match tolerance `±15 bp`, 1-to-1 greedy matching, bias search `[-0.6, +0.6]`, precision floor `0.45` (`0.50` for split), recall floor `0.35`.

---

## 3. `PathScorerNet v9` Architecture & Feature Contract

### 3.1 Token Features (`PATH_TOKEN_DIM = 12`)
Unchanged layout `tok[0..12]`, with **`tok[8]` (`junc_overhang_entropy`) strictly normalized to `[0.0, 1.0]`** (`H / ln(8)`) across Rust, `training/features.py`, `training/real_data.py`, and `training/prepare_shards.py`.

### 3.2 Global Features (`PATH_GLOBAL_DIM = 36`, backward-compatible with `v6=22`, `v7/v8=29`, `v9=36`)

- `g[0..29]`: Identical slots to v7/v8 EXCEPT:
  - **`g[6]` (upgraded signed MDL):** `asinh(-delta_mdl_on_removal / num_exons)` (clamped to `[-15.0, 15.0]`, `0.0` if non-finite). Preserves negative values when `delta_mdl_on_removal > 0` instead of clipping to `0.0`!
  - In `populate_locus_relative_features_group`, `abs_dmdl_vals[i] = g6.max(0.0).sinh() * k_i`.
- **New Track C & Modality Features `g[29..36]`:**
  - `g[29]`: `identifiability_score` (`candidate.identifiability.identifiability_score.clamp(0.0, 1.0)`, default `1.0`)
  - `g[30]`: `safe_core_frac` (`candidate.identifiability.safe_core_frac.clamp(0.0, 1.0)`, default `1.0`)
  - `g[31]`: `phased_bubble_frac` (`if total_bubbles > 0 { (phased_bubbles as f32 / total_bubbles as f32).clamp(0.0, 1.0) } else { 1.0 }`)
  - `g[32]`: `log1p_long_read_support` (`candidate.long_read_support.max(0.0).ln_1p()`)
  - `g[33]`: `has_long_read_cohort` (`1.0` if `calib.num_long_reads() > 0` else `0.0`)
  - `g[34]`: `cotx_splicing_eff` (`kin.cotx_splicing_eff.clamp(0.0, 1.0)` if `graph.has_nascent_locus && candidate.nascent_matched` and `kinetics.is_some()` else `0.0`)
  - `g[35]`: `log1p_relative_half_life` (`kin.relative_half_life.max(0.0).ln_1p()` if `graph.has_nascent_locus && candidate.nascent_matched` and `kinetics.is_some()` else `0.0`)

### 3.3 Pairwise Structural Relation Attention Bias in `locus_enc.0` (`PAIR_REL_DIM = 4`)

For every locus group of `M` candidates, define the `M × M × 4` pairwise structural relation tensor `pair_rel[i, j, 0..4]` purely from `(exons_i, g_i[4])` and `(exons_j, g_j[4])`:

1. `rel[0]` (`overlap_jaccard`):
   - If `i == j`: `1.0`
   - Else if both have introns (`!introns_i.is_empty() && !introns_j.is_empty()`): `|introns_i ∩ introns_j| / |introns_i ∪ introns_j|`
   - Else if both are single-exon (`introns_i.is_empty() && introns_j.is_empty()`): bp overlap Jaccard `overlap_bp / union_bp` (clamped `[0, 1]`)
   - Else (one SE, one ME): `0.0`
2. `rel[1]` (`is_subchain_of_j`):
   - `1.0` if `i != j` AND (`is_contiguous_intron_subchain(introns_i, introns_j)` OR (`introns_i.is_empty() && !introns_j.is_empty()` and `exons_i` overlaps any exon of `exons_j`)), else `0.0`
3. `rel[2]` (`is_superchain_of_j`):
   - `1.0` if `i != j` AND (`is_contiguous_intron_subchain(introns_j, introns_i)` OR (`!introns_i.is_empty() && introns_j.is_empty()` and any exon of `exons_i` overlaps `exons_j`)), else `0.0`
4. `rel[3]` (`rel_log_cov_diff`):
   - `((g_i[4] - g_j[4]) / 5.0).clamp(-1.0, 1.0)` (zero when `i == j`)

**Tensor in `CFLW` (`locus_enc.0`):**
- `locus_enc.0.pair_bias.weight`: `[LOCUS_N_HEADS, 4]` (`[4, 4]`, `nn.Linear(4, 4, bias=False)`).
- Attention score for head `h`, query `i`, key `j`:
  `scores[h, i, j] = dot(q[i, h], k[j, h]) / sqrt(d_head) + dot(pair_bias.weight[h], pair_rel[i, j])`
- **Backward compatibility in `PathScorerNet::from_cflw`:**
  - `mlp_in.weight` accepts `d + 22` (`v6`), `d + 29` (`v7/v8`), OR `d + 36` (`v9`).
  - `locus_enc.0.pair_bias.weight` is optional (`Option<Linear>`): if present, `pair_bias` is added when `pair_rel` is provided (zero bias if `pair_rel` is `None`); if absent (legacy v7/v8 weights), ignored cleanly.

### 3.4 `PathScorerNet v9` Training, Augmentation & Thresholding
- **Remove `1/sqrt(n_iso)` high-isoform downweighting** in `training/real_data.py` (keep uniform `1.0` weights for valid TPs and FPs, preserving `0.0` masking for PacBio-supported novel chains & partial SE overlaps).
- **Shard Schema (`scorer_*.npz`):** Add `exon_coords: int32 [N, max_k, 2]` (0-based half-open `(start, end)` per exon token, `(0, 0)` for padded slots) so `collate_locus_batch` computes exact `pair_rel: float32 [B_loci, M_max, M_max, 4]` matching Rust bit-for-bit!
- **Multi-Exon Sample-Dropout Augmentation (`training/train_scorer.py`):**
  - On multi-sample multi-exon candidates (`g[20] >= 0.5`, `k >= 2`), apply:
    - `20%` chance **1-of-$N$ heterogeneous tissue dropout**: `g[1] = 0.0`, `g[2] = U(0.08, 0.25)`, `tok[11] = U(0.08, 0.25)` (where `tok[6] > 0.5`).
    - `15%` chance **`N=1` single-sample simulation**: `g[1] = 0.0`, `g[2] = 1.0`, `g[5] = 1.0`, `g[20] = 0.0`, `tok[11] = 1.0` (where `tok[6] > 0.5`).
  - Keep existing SE augmentations + `g[6]` monotonicity hinge (adapted for signed `asinh`).
- **Prevalence-Aware Bayes Expected-F1 Cutoff (`src/score/scorer.rs` & `training/calibrate_and_export.py`):**
  - Replace hardcoded `alpha = 0.5 + 0.5 / (1 + (sum_p/128)^2)` with Val-calibrated `BAYES_EF1_ALPHA` (swept over `[0.50, 1.00]` strictly on `VAL_CHROMS` `chr8, chr12` maximizing multi-exon F1 with calibrated probabilities) and Val-swept `SE_MIN_TAU` / `TWO_EXON` guards.

---

## 4. Verification & Acceptance Gates

1. `cargo clippy --tests --locked -- -D warnings` → **0 warnings**
2. `cargo test --locked` → **all pass** (including updated `tests/nn_pytorch_parity_test.rs` `< 1e-3`, `tests/feature_parity_test.rs` `< 1e-4`, `tests/track_c_v1_integration_test.rs`, `-t 1 == -t 4` byte-identical determinism)
3. `python tests/py/gen_nn_parity.py --check` & `pytest tests/py` → **100% pass**
4. `sim/run_sim_suite.py` → **6/6 structural/determinism gates PASS**
5. **Held-out ENCODE real benchmarks (`gm12878_test_chrs`, `hct116_test_chrs`, `hetero_panel_n12`, `mouse_mesc_full`):**
   - `gm12878_test_chrs` Joint and Tri-Modal **beat RNA-only** AND surpass Track C (`ed4b8b9`) & v0.1.0 (`c303513`)!
   - `hct116_test_chrs` Joint **beats RNA-only** AND surpasses Track C (`ed4b8b9`) & v0.1.0 (`c303513`)!
   - `hetero_panel_n12` & `mouse_mesc_full` improve or maintain SOTA across IC-F1, PacBio IC-F1, AUC-PR, TSS/TES ±50 bp, and Nascent TU F1!
