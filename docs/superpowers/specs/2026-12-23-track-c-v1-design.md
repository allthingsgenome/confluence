# Confluence v1.0 (Track C) Architecture & Interface Contract

**Branch:** `feat/track-c-v1` (worktree `.worktrees/track-c-v1`)
**Goal:** Deliver four category-defining algorithmic breakthroughs over 2026 SOTA assemblers (StringTie3, Aletsch, Beaver, IsoQuant/Bambu, SafeMFD, DENR, HOMER/groHMM) while fixing the underlying foundational bugs that limit Joint mode, phasing, 1-of-$N$ recall, and nascent TU calling—preserving zero-parameter self-calibration, pure-Rust `--locked` builds, embedded `CFLW` v1 weight compatibility, and thread-count bit-determinism (`-t 1` == `-t N`).

---

## Global Invariants (Every Worker Must Enforce)

1. **Zero `CFLW` v1 Breaking Changes:** `PATH_TOKEN_DIM = 12`, `PATH_GLOBAL_DIM = 29`, and `NUM_BOUNDARY_CHANNELS = 16` remain unchanged so embedded `weights/boundary_net.bin` and `weights/path_scorer_net.bin` and all PyTorch/Rust golden parity tests pass without retraining.
2. **Thread-Count Bit-Determinism:** All outputs (`<out>.gtf`, `<out>.quant.tsv`, `<out>.nascent.gtf`, `<out>.kinetics.tsv`, `<out>.ep_links.tsv`, `--write-candidates`) MUST be bit-identical between `-t 1` and `-t N`. Never reduce floats in `HashMap` iteration order.
3. **Pure Rust, Zero New Crates:** No edits to `Cargo.toml` / `Cargo.lock` required; all algorithms run in pure Rust using existing crates (`noodles`, `rayon`, `smallvec`, `serde`, `zstd`, `clap`).
4. **Backwards-Compatible Core Schemas:** `<out>.quant.tsv` keeps its exact column header (required by `sim/eval_sim.py` and `src/output/mod.rs`). New per-isoform kinetic & identifiability fields appear as additive GTF attributes and in dedicated companion TSVs (`<out>.kinetics.tsv`, `<out>.ep_links.tsv`).
5. **TDD & Clean Isolation:** Every pillar lives in its own worktree branched from the Wave-0 contract commit on `feat/track-c-v1`, implements comprehensive unit + property + determinism tests, and passes `cargo test --locked` before signaling `@coordinator`.

---

## Pillar 1: Coupled Two-Compartment Nascent–Mature Kinetic Flow (`kinetics`)

**Worktree:** `.worktrees/tc-kinetics` (branch `feat/tc-kinetics`)
**Owned Files:**
- Create: `src/flow/kinetics.rs`, `src/output/kinetics.rs`
- Modify: `src/calibrate/nascent.rs`, `src/calibrate/affinity.rs`, `src/graph/filters.rs`, `src/graph/builder.rs` (Joint internal-TES guard & isoform-level nascent node stats ONLY), `src/score/scorer.rs` (post-cutoff refit hook)

**Foundational Bugs Fixed:**
- **B1 (Pass-1 vs Pass-2 Nascent BAM 10×–75× scale mismatch):** Track 1-nt 5′/3′ endpoint 10-bp histograms alongside body coverage in `NascentCalibAccumulator::observe_read` (`src/calibrate/nascent.rs`), and compute `active_uq_norm`, `noise_floor`, and `beta_nasc` on the **resolved** resolution's 10-bp bins (`SingleNt3Prime` => endpoint/10, `FragmentBody` => body).
- **B2 (Joint-mode internal-TES fragmentation):** Do NOT blindly disable `suppress_internal_tes` (`builder.rs:1054`) and `should_keep_internal_boundary_cut` (`builder.rs:3453`) whenever `has_nascent_locus == true`. Instead, keep the downstream continuation guard active unless *local* downstream nascent termination drop (TTZ) or poly(A) cleavage evidence specifically supports cleavage at that position. Also restore `filters.rs:594` `min_frac` stability and fallback to `max(beta_nasc * r_nasc, 0.5 * pre_mrna_ratio * flank_mean)` when nascent intron coverage is sparse/zero.
- **B3 (Isoform-specific nascent metrics):** Populate `SpliceGraph::nascent_tss_pause_per_node`, `nascent_ttz_drop_per_node`, and `nascent_intron_rate_per_edge` so each candidate isoform's TSS pause, TTZ consistency, and kinetic rates reflect *its own* TSS/TES/introns rather than a locus constant, and align `tss_pause_dist` search window to `[tss, tss + 150]` matching training parity.

**Core Novelty (`src/flow/kinetics.rs`):**
- Given resolved mature candidate weights $w^{\text{mat}}_{k,s}$ and per-edge nascent signals $y^{\text{nasc}}_{r,m}$ (on matched samples via `SampleAffinityMatrix`), solve the coupled two-compartment pre-mRNA / mature-mRNA kinetic model per locus:
  1. Deconvolve promoter/isoform synthesis rates $s_{k,m} \ge 0$ minimizing NB/weighted-LS loss on $y^{\text{nasc}}_{r,m} \approx \sum_k A^{\text{pre}}_{r,k} s_{k,m}$ (where $A^{\text{pre}}$ covers the full transcribed span from isoform TSS to TES/TTZ, including introns!).
  2. Estimate intron-level co-transcriptional splicing efficiency $\text{cotx\_splicing\_eff}_k \in [0, 1]$ by comparing observed intronic RNA retention against predicted unspliced pre-RNA load $\hat{\beta}_{\text{nasc}} s_k$ across the isoform's introns.
  3. Estimate mature-to-nascent **relative RNA half-life** $h_{k,s} = \frac{w^{\text{mat}}_{k,s}}{s_{k,s} + \epsilon}$, cohort-median-normalized across expressed nascent-matched transcripts so $h = 1.0$ represents typical mRNA stability ($> 1$ stabilized, $< 1$ fast turnover/NMD).
  4. Compute **pause-release ratio** (`elongating_body_rate / (promoter_pause_rate + eps)`).
  5. **Post-cutoff quantification refit:** After `PathScorerNet` selects `passed_cutoff == true` transcripts, re-solve a fast converged NNLS/EM weight refit with effective-length normalization $L_{\text{eff}} = \max(1, L - \bar{F}_s + 1)$ strictly over surviving transcripts per locus so rejected decoys never steal coverage/TPM!
- Write companion `<out>.kinetics.tsv` (`src/output/kinetics.rs`) and emit additive GTF attributes (`synthesis_rate`, `relative_half_life`, `cotx_splicing_eff`, `pause_release_ratio`) when `has_nascent`.

---

## Pillar 2: Provably Safe, Identifiability-Aware Multi-Sample Flow Decomposition (`safeflow`)

**Worktree:** `.worktrees/tc-safeflow` (branch `feat/tc-safeflow`)
**Owned Files:**
- Create: `src/flow/safe_fdsc.rs`
- Modify: `src/calibrate/affinity.rs` (populate `rna_rna_corr` only—coordinate cleanly with `kinetics`), `src/flow/irls.rs`, `src/flow/pricing.rs`, `src/flow/collapse.rs`, `src/flow/mod.rs`

**Foundational Bugs Fixed:**
- **B5 (Broken non-adjacent phasing & unpenalized violations):**
  - Support gapped paired-end subpaths (`PhasedSubpath.is_gapped == true`): match ordered subsequence `seq[0] ... seq[m-1]` within valid intervening exonic length (`<= max_insert_gap`) instead of strict contiguous `contains_subslice`/`ends_with`.
  - Add explicit **phasing contradiction penalties** in DAG beam DP (`pricing.rs`) whenever a path takes an edge that splits/contradicts a strongly supported `PhasedSubpath` sharing the same anchor edge.
  - Calibrate the design matrix incidence $A_{r,k}$ for phased subpath rows using expected fragment-spanning probability $f_q(L_{\text{span}}, \bar{F}_s) \in [0.05, 1.0]$ (for short reads) or `1.0` (for `is_long_read`), instead of binary `1.0`!
- **B6 (1-of-$N$ bottleneck starvation & superchain hoarding):**
  - Give **every sample $s \in 0..N$** guaranteed per-sample bottleneck seeds (scaling total budget with $N$ rather than capping at 24 and starving $s \ge 3$!) and remove the `sample_energy.take(12)` cap.
  - Replace cohort-summed internal-boundary penalties in `pricing.rs` with max-over-sample / active-sample-cluster flow surplus so 1-of-$N$ shorter isoforms are not buried in superchains.
  - Include a mild signed over-prediction penalty in pricing residuals so DP stops hoarding already-saturated exons into superchains.

**Core Novelty (`src/flow/safe_fdsc.rs`):**
1. **Exact Small/Medium-Locus FDSC Solver (`|V| <= 40` and bounded path space):**
   - For loci with moderate DAG complexity (covering >90% of real genes), enumerate/branch-and-bound candidate source-to-sink paths respecting **hard long-read & high-confidence subpath constraints** (`PhasedSubpath` with `is_long_read` or high support), using safe pruning bounds on the NB+MDL objective + exact subset selection to escape greedy column-generation local optima.
   - Seamlessly falls back to improved multi-sample column generation on mega-loci.
2. **Cross-Sample Covariation Rank & Bubble Safety Certification (`compute_identifiability_certs`):**
   - Detect all alternative-splicing bubbles (split/merge DAG dominator pairs) traversed by each surviving path.
   - For each pair of consecutive bubbles $(B_1, B_2)$ on a path, check whether phasing is **uniquely identifiable** via either: (i) direct spanning `PhasedSubpath` / long-read anchor, OR (ii) **cross-sample covariation rank** (testing whether the per-sample weight matrix $W$ across samples distinguishes the pairing with positive margin over crossover swap $\Delta\mathcal{J}_{\text{swap}} > 0$ — i.e., non-degenerate rank!).
   - Compute `IdentifiabilityCert { identifiability_score, safe_core_frac, phased_bubbles, total_bubbles, solver_exact }` for every `CandidateTranscript` (and emit `identifiability`, `safe_core_frac`, `phased_bubbles` GTF attributes).
3. **Affinity Graph-Laplacian Cross-Sample Regularizer:**
   - Using `SampleAffinityMatrix::rna_rna_corr`, add a lightweight quadratic similarity prior $\lambda \sum_{s < s'} \max(0, r_{s,s'} - 0.85) \|w_s - w_{s'}\|^2$ (weakly coupling biological replicates while imposing **zero penalty** between distinct cell types with $r_{s,s'} < 0.85$, preserving 1-of-$N$ rare isoforms!).

---

## Pillar 3: Unified Tri-Modal Hybrid Assembly (`--rna` + `--long` + `--nascent`) (`hybrid`)

**Worktree:** `.worktrees/tc-hybrid` (branch `feat/tc-hybrid`)
**Owned Files:**
- Create: `src/sketch/long_read.rs`
- Modify: `src/io/align.rs` (`qname_hash`, `polya_softclip_3p/5p`, `LongReadStream`), `src/io/spec.rs` (`parse_long_specs`), `src/sketch/rna.rs` (QNAME-hashed mate pairing + unspliced-mate exon phasing + micro-exon total anchor overhang), `src/sketch/store.rs` (store/materialize `LongReadTileSketch`), `src/graph/builder.rs` (fuse long-read chains + nascent TSS/TTZ filtering into `SpliceGraph`)

**Foundational Bugs Fixed:**
- **B5a (QNAME mate pairing & unspliced-mate phasing):** Hash `QNAME` to `u64` in `src/io/align.rs` and key `pending_mates` in `src/sketch/rna.rs` on `(chrom_id, qname_hash)` so high-depth alternative isoforms at identical start/end pileups never cross-pair into chimeric subpaths. Also retain exon-to-junction mate phasing and stop dropping long-intron mates solely on `is_proper_pair`.
- **B9a (Micro-exon overhang & Poly(A) soft-clip extraction):** Compute junction overhang using total read anchor (not just immediately adjacent micro-exon block) so 3–15 bp micro-exons survive filtering; extract non-genomic trailing `A_n` / leading `T_n` soft-clips (`>= 6 bp`, `>= 80% A/T`) on both short and long reads as direct single-nucleotide cleavage signals!

**Core Novelty (`src/sketch/long_read.rs` + Tri-Modal Fusion):**
1. **Native `--long <SPEC>...` Streaming (PacBio HiFi / Iso-Seq, ONT R10.4 cDNA & Direct RNA):**
   - Coordinate-sorted BAM/CRAM streaming via `noodles` (repeatable, comma-separated, or `@filelist.txt`), zero index required, with automatic Pass-1 `LongReadCalibration` (read length distribution, spliced fraction, poly(A) tail fraction, direct-RNA vs cDNA detection).
2. **Short-Read & Motif-Guided ONT Splice-Junction Snapping:**
   - Collapse raw long-read intron chains per tile; snap noisy long-read intron boundaries within `±12 bp` to high-confidence short-read junctions (or canonical `GT-AG`/`GC-AG` FASTA dinucleotides when `-f` is present) so ONT indel jitter produces exact base-accurate splice sites.
3. **Nascent-Physics Filtering of Long-Read Artifacts (Unique to Confluence!):**
   - **5′ Truncation Detection:** Score every long-read chain's 5′ start against nearby nascent Pol II TSS pause signal / BoundaryNet TSS peak / full-length sibling chains; downweight 5′-truncated cDNA fragments so they refine internal intron phasing without creating false truncated TSS isoforms!
   - **Internal Poly(A)-Priming Rejection:** Flag chains whose 3′ end sits upstream of a genomic A-tract (`>= 6 A in 8 bp`) lacking upstream PAS hexamer AND lacking downstream nascent TTZ deceleration (or short-read coverage drop), preventing internal-priming artifacts far more accurately than sequence-only rules.
4. **Partial Long-Read Cohort Integration:**
   - Surviving snapped long-read chains enter `SpliceGraph` as **high-confidence `PhasedSubpath` anchors (`is_long_read = true`)**, seed exact initial paths in `build_initial_paths` (without forcing unexpressed paths), and record `long_read_support` on matching `CandidateTranscript`s—allowing even 1 PacBio/ONT sample to phase distant bubbles across an $N$-sample short-read cohort!

---

## Pillar 4: Joint Two-Strand NDR-Aware 5-State Nascent HSMM & E–P Linking (`nascent-hsmm`)

**Worktree:** `.worktrees/tc-nascent` (branch `feat/tc-nascent`)
**Owned Files:**
- Create: `src/boundary/hsmm_joint.rs`, `src/output/ep_links.rs`
- Modify: `src/boundary/hsmm.rs`, `src/boundary/mod.rs`, `src/score/scorer.rs` (`score_nascent_tus` dedup/classification & `O((T+M) log M)` sweep-line)

**Foundational Bugs Fixed:**
- **B8a (`SingleNt3Prime` gap shattering & single-bin `tss_p`):** Enable adaptive post-Viterbi gap coalescing for `SingleNt3Prime` (PRO-seq) up to `1,500 bp` across zero-signal mappability/repeat gaps (strictly vetoed by tandem TTZ+TSS or opposite-strand TSS), and pool `p_tss` over a `±50 bp` window instead of a single 10-bp bin.
- **B8b (`N = 0` `NascentTu` 100% overwrite bug):** Fix `score_nascent_tus` (`src/score/scorer.rs:495-504`) so long productive elongating TUs (length `>= 3 kb` or strong sustained elongation body) stay `TuClass::NascentTu` in standalone `N=0` mode instead of turning 100 kb coding genes into `BidirectionalErna`!
- **B8c (Joint-mode mature-gene deduplication & quadratic scan):** Replace `exonic_ov / tu_len >= 0.50` (`scorer.rs:417`) with **genomic span overlap** (`span_ov / tu_len >= 0.50` or `span_ov / gene_span >= 0.50`) so full-length multi-exon gene-body nascent TUs (~5% exonic, ~95% intronic!) are properly suppressed from `<out>.nascent.gtf` (fixing the `0.0%` synthetic Joint `nascent_tus` F1 in `sim/out/summary.json`!), and replace the `O(T × M)` linear scan with a sorted sweep-line (`O((T+M) log M)`).

**Core Novelty (`src/boundary/hsmm_joint.rs` & `src/output/ep_links.rs`):**
1. **True Coupled Two-Strand 5-State Semi-Markov Decoder (`decode_joint_two_strand_hsmm`):**
   - Decodes Plus and Minus nascent tracks **simultaneously** across 5 biological states per strand plus a coupled **central Nucleosome-Depleted Region (NDR)** divergent-initiation motif (`[-250, +250]` opposite-strand initiation pair):
     - `Background`, `PausedOnly` (sharp initiation peak without productive elongation past +500 bp), `ElongatingBody`, `TtzDeceleration` (3′ post-PAS termination zone), `DivergentRegulatory` (PROMPT / eRNA).
   - Joint two-strand scoring rescues **asymmetric bidirectional enhancers** where one arm has strong Pol II signal and the opposite arm is moderate (boosted by central NDR coupling rather than killed independently by a rigid single-strand threshold), while distinguishing true bidirectional enhancers from convergent overlapping gene tails!
   - Populates `NascentTu::ndr_meta` (`ndr_center`, `ndr_width`, `is_paused_only`, `ttz_start`, `paired_arm_id`, `symmetry_score`).
2. **Enhancer–Promoter Nascent Co-Variation Linking (`src/output/ep_links.rs`):**
   - Links non-mature regulatory TUs (`BidirectionalErna`, `UnidirectionalErna`, `DivergentPrompt`) to candidate target mature genes within `±500 kb` on the same chromosome.
   - When $M \ge 2$ nascent samples exist, scores each `(eRNA, target_gene)` pair by **cross-sample nascent rate Pearson correlation** combined with genomic distance decay $\exp(-d / 100\text{ kb})$ and geometric mean activity; when $M = 1$, scores by distance-decayed activity + bidirectional NDR score.
   - Emits deterministic `<out>.ep_links.tsv` sorted by `(chrom, tu_start, -activity_score, target_gene_id)`.

---

## Integration & Verification Plan (`verifier` + Coordinator)

1. Coordinator commits this spec + shared `src/types.rs` contract on `feat/track-c-v1` (passing all 145 baseline tests).
2. Coordinator creates the 4 isolated sub-worktrees from that commit and spawns the 4 pillar workers (`kinetics`, `safeflow`, `hybrid`, `nascent-hsmm`) + `verifier` in parallel.
3. Each pillar worker implements its module + comprehensive TDD tests + determinism tests in its own branch and reports completion on the swarm board.
4. Coordinator merges all 4 branches cleanly into `feat/track-c-v1`, wires `src/main.rs` (`--long`, `<out>.kinetics.tsv`, `<out>.ep_links.tsv`, coupled pipeline call order) and `src/output/gtf.rs` (additive GTF attributes), and hands off to `verifier` for:
   - Full `cargo test --locked` (existing 145 + new Track C tests)
   - `sim/run_sim_suite.py` (verifying Joint `nascent_tus` F1 jumps from `0.0%` and all structural/determinism gates pass)
   - Real ENCODE GM12878 benchmark (`RNA-only` vs. `Joint` vs. **Tri-Modal `--rna + --long ENCFF565CMC.bam + --nascent`**) and HCT116 (`RNA-only` vs. `Joint`) to empirically prove Joint > RNA-only and Tri-Modal > Joint!
