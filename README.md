<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.png" />
    <source media="(prefers-color-scheme: light)" srcset="assets/logo.png" />
    <img src="assets/logo.png" alt="Confluence" width="540" />
  </picture>
</p>

<p align="center">
  <strong>A parameter-free, multi-sample, tri-modal transcriptome assembler in pure Rust<br />that unifies short-read RNA-seq, optional long reads, and active RNA polymerase transcription into certified isoforms, kinetics, and regulatory links.</strong>
</p>

<p align="center">
  <a href="#why-confluence">Why Confluence?</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#output-formats">Output Formats</a> ·
  <a href="#cli-reference">CLI Reference</a> ·
  <a href="docs/manuscript/confluence_manuscript.pdf">Preprint PDF</a> ·
  <a href="#manuscript-and-reproducibility">Manuscript &amp; Reproducibility</a>
</p>

---

## Why Confluence?

Short-read transcriptome assemblers typically force an awkward trade-off. Single-sample tools miss shared splice junctions and transcript ends across replicates, while naive multi-sample pooling washes out cell-type-specific isoforms and merges adjacent genes through 3′ transcriptional readthrough. Worse, almost every assembler relies on hand-tuned coverage and intron thresholds calibrated to deep poly(A)-selected mRNA—degrading sharply on shallow sequencing, total RNA, long non-coding RNAs (lncRNAs), noisy Oxford Nanopore long reads, nascent transcription assays, or non-human genomes.

**Confluence** resolves these tensions in a single self-calibrating pure-Rust binary with zero tuning knobs. Before assembling a single locus, Pass 1 streams the cohort to infer library strandedness, fragment geometry, active sequencing depth, intronic pre-mRNA background, per-sample heterozygous SNV phasing sites, long-read error/jitter/poly(A) characteristics, and resolution-matched nascent RNA polymerase II dynamics directly from the data. Pass 2 combines sparse light-cone `BoundaryNet` detection with fused AVX-512F/AVX2 kernels, coupled two-strand 5-state NDR nascent segmentation, pre-graph ONT consensus junction clustering and standalone `--long` calibration (jitter-resistant `-G` guidance with empirical end-shift protection, PAS/poly(A)-anchored co-existing multi-UTR APA calling, and a locus-local Bayesian novel-isoform prior, `GC-AG`/`AT-AC` snap preservation, Pass-1 non-canonical/flanking-depth guards, 2D truncation-aware TSS/TES & poly(A)/PAS SE calling, molecule-proportional TPM, and deduplicated phasing-beam acceleration) alongside hybrid poly(A) 3′ TES priors, unspliced-domain lncRNA integrity guards, diploid heterozygous SNV haplotype phasing inside expanded `Safe-NMF-Flow` (`|V| <= 40`) with mathematical identifiability certificates and two-compartment kinetics, and a single end-to-end **unified 48-dim `PathScorerNet`** (`MultiViewPool` + 2-layer pairwise-biased Locus Set-Transformer + `LocusCompHead`, retiring post-hoc residual MLPs completely)—shipping all compact fp16 weights directly inside the executable:

| Conventional Assemblers | Confluence |
| :--- | :--- |
| Fixed coverage and junction thresholds tuned to deep poly(A) mRNA | Self-calibrating Pass-1 cohort profiling (strandedness, fragment geometry, adaptive active depth, intronic noise, het-SNV pileups, long-read error/polarity, nascent scales) |
| Per-sample assembly or naive pooled merging | Expanded `Safe-NMF-Flow` (`|V| <= 40`) + diploid het-SNV haplotype phasing + bubble-identifiability certificates (`identifiability`, `safe_core_frac`) preserving rare 1-of-*N* isoforms |
| Steady-state RNA-seq only (or brittle noisy ONT handling) | Tri-modal (`--rna` + `--long` + `--nascent`) and calibrated standalone `--long` (de novo & `-G` guided) with ONT consensus clustering, 2D truncation-aware ends, hybrid poly(A) TES priors, isoform kinetics (`.kinetics.tsv`), and 5-state NDR TUs & E–P links (`.ep_links.tsv`) |
| Aggressive single-exon and low-depth cutoffs that fragment lncRNAs or collapse <10M reads | Adaptive low-depth splice calibration sweeping **21/21** depth runs (`100% → 1%`), plus unspliced-domain guards recovering full-length *MALAT1* (`8.2 kb`), *NORAD* (`5.3 kb`), *NEAT1_2* (`20.1 kb`), and *XIST* (`18.9 kb`) |
| Multi-tool C++/Python/R/ONNX stacks with multi-GB RAM spikes | Single pure-Rust binary with embedded fp16 `CFLW` weights, bit-deterministic across thread counts, eager tile release & 256 MiB Zstd spill keeping peak RSS **`≤ 1.86 GiB`** across all 12 core cohorts |

---

## Architecture

<p align="center">
  <img src="docs/manuscript/figures/fig_illus2_confluence_architecture.png" alt="Confluence End-to-End Architecture" width="100%" />
</p>

Confluence integrates five deterministic pure-Rust subsystems with zero Python, C++, or ONNX runtime dependencies at inference:

- **Cohort Self-Calibration & Diploid SNV Sketching (`src/calibrate`, `src/io`, `src/sketch`)** — Streaming Pass-1 profiling over short-read RNA-seq (`--rna` `BAM`/`CRAM`), optional long reads (`--long` PacBio HiFi/Iso-Seq or ONT cDNA/Direct RNA), and nascent tracks (`--nascent` `BAM`/`CRAM` or `<plus>,<minus>` BigWig/bedGraph) automatically infers strandedness, fragment geometry, active sequencing depth (`mapped_bp / active_chrom_bp`), splice-junction noise floors, per-sample intronic pre-mRNA ratios, replicate similarity, long-read indel/jitter/polarity noise profiles, and resolution-matched nascent Pol II scales. When `-f` FASTA is supplied, Pass 1 simultaneously sketches per-sample heterozygous SNV pileups, SNV–junction links, and SNV–SNV read pairs into 2 Mb genomic tiles (256 MiB RAM budget with Zstd disk spill and eager post-locus tile release).

- **Sparse Light-Cone `BoundaryNet` & 5-State NDR HSMM (`src/boundary`, `src/nn/boundary_net.rs`, `src/nn/boundary_simd.rs`)** — `BoundaryNet` (24 raw-sequence-free channels, pointwise LayerNorm, 10.27 kb coarse RF, coarse-to-fine FiLM 1-bp refiner; 120 fp16 tensors, 143.4 KiB embedded + mode-specific calibration patches) uses sparse active-region light-cone fast-skipping and fused AVX-512F/AVX2 channels-last kernels to localize 5′ TSS, 3′ TES, TTZ, and tandem-gene splits, while a coupled two-strand **5-state NDR-aware HSMM** (`src/boundary/hsmm_joint.rs`) jointly decodes bidirectional regulatory TUs (`divergent_prompt`, `bidirectional_erna`, `unidirectional_erna`, `antisense_tu`, `intergenic_tu`, `nascent_tu`) and infers enhancer–promoter co-variation links (`<PREFIX>.ep_links.tsv`). When `-f` FASTA is supplied, zero-parameter post-neural Bayes log-odds priors refine 3′ poly(A) cleavage sites and canonical splice dinucleotides.

- **Hybrid Splice Graphs, ONT Consensus & Calibrated Standalone `--long` (`src/graph`, `src/sketch/long_read.rs`)** — Adaptive low-depth splice-site denoising, unspliced-domain `constitutive_exitrons` and trace (`<2.4%` PSI) cryptic-exitron suppression protecting ultra-long single-exon lncRNAs, paired-end fragment-span and continuous-coverage split vetoes, plus Pass-1-guided pre-graph **ONT consensus junction clustering** ($\pm 15\text{ bp}$), `GC-AG`/`AT-AC`-preserving $\pm 12\text{ bp}$ junction snapping, Pass-1 non-canonical/`CT-AC` & `1.5%` flanking-depth noise guards, nascent-physics 5′-truncation/internal-priming rejection, verified hybrid poly(A) 3′ TES priors, and standalone `--long` native `-G` guided admission (with locus-local Bayesian novel-isoform prior), 2D truncation-aware TSS/TES clustering, poly(A)/PAS single-exon calling, Michaelis-Menten locus-depth calibration, and molecule-proportional TPM.

- **Diploid SNV Phasing, Expanded `Safe-NMF-Flow` & Coupled Kinetics (`src/flow`)** — Per-sample diploid heterozygous SNV haplotype phasing (`src/flow/haplotype.rs`: exact binomial/Fisher tests + parity Union-Find producing donor-invariant cis `PhasedSubpath`s and trans `SnvTransConflict`s without pooling genotypes across donors), expanded exact small/medium-locus FDSC solving (`|V| <= 40`, `src/flow/safe_fdsc.rs`) with mathematical bubble-identifiability certificates, affinity Graph-Laplacian replicate regularization, and coupled two-compartment nascent–mature kinetic deconvolution (`src/flow/kinetics.rs`, `<PREFIX>.kinetics.tsv`) with post-cutoff effective-length quantification refitting.

- **Unified 48-Dim End-to-End `PathScorerNet` (`src/score`, `src/nn/path_scorer_net.rs`)** — A single unified fp16 neural scorer (106 tensors, 458,145 fp16 parameters, 919.2 KiB embedded; zero post-hoc `residual_cal.bin` at runtime) encodes 12-dim exon tokens via a 2-layer Pre-LN Transformer + `MultiViewPool` (attention + max + mean + masked internal-junction min-pool), concatenates **48 global features** (22 base + 7 locus-relative + 7 identifiability/long-read/kinetics + 4 depth-normalized `g[36..40]` + 2 SNV haplotype phasing `g[40..42]` + 4 SE biological specificity `g[42..46]` + 2 locus background & cohort scale `g[46..48]`), runs a **2-layer Locus Set-Transformer with 4-dim pairwise structural relation attention bias**, and scores sibling competition end-to-end through separate ME/SE `LocusCompHead`s (`T* = 1.1533`, `se_T* = 1.1748`) and stratum-decoupled Bayes Expected-F1 gating.

---

## Benchmarks

Evaluated across **12 core cohorts** (10 human cell lines/tissues including full-genome HepG2 and a 12-sample heterogeneous panel, plus zero-shot full-genome Mouse mESC and *Drosophila* S2), **5+2 tri-modal/hybrid cohorts**, **108 bidirectional standalone long-read runs** against `isobath v0.3.0` and `StringTie 3.0.3` across 8 ENCODE, LRGASP, UHRR-TUSCO, 180-gene, and SG-NEx suites, **140 sequencing-depth runs (`100% → 1%`)**, **14 diverse RNA-seq library chemistries**, **3 unseen primary tissues/stem cells** (Heart, Liver, H1-hESC), and a **4th zero-shot animal phylum (*C. elegans* N2)**—with **zero** per-cohort retraining or parameter tuning—Confluence leads state-of-the-art baselines (`StringTie3 3.0.3`, `isobath 0.3.0`, `Scallop2 1.1.2`, `PsiCLASS 1.0.3`, `Aletsch 1.1.3`, `HOMER 5.1`, `groHMM 1.44.0`) across every benchmark axis:

| Benchmark Axis | Scope | Confluence Result (Primary; Joint when paired) | Comparison vs. Baselines |
| :--- | :--- | :--- | :--- |
| **De novo Intron-Chain F1 & AUC-PR** | **12 / 12** core cohorts won | `15.4%–22.4%` human, `20.5%` mouse (`20.8%` RNA), `2.2%` *Drosophila* | Beats all baselines on **12 / 12** cohorts; `1.51×–2.26×` higher AUC-PR than `StringTie3` across all 11 human & mouse cohorts (`3.80×` *Drosophila*) |
| **PacBio Iso-Seq Validation** | **6 / 6** core cohorts won | `12.4%–20.7%` long-read IC-F1 | `+3.0` to `+8.1` pp over strongest baseline on every cohort |
| **Standalone `--long` & Tri-Modal Hybrid** | **5 / 5** `--long` & **7 / 7** hybrid/tri-modal won | Brain ONT `--long`: **`14.73%`** (`40.6%` pr., `0.0672` AUC, `73.6%` TES, `0.65%` fus., `4.6 s`); Hybrid/Tri: `16.3%–19.4%` IC-F1 | Sweeps **5 / 5** standalone `--long` over `StringTie3 -L` & **7 / 7** hybrid/tri-modal over `StringTie3 --mix` (`+2.0` to `+5.2` pp GENCODE, **`+4.4` to `+8.1` pp** cross-rep PacBio) |
| **Bidirectional `--long` vs. `isobath v0.3.0`** | **108 runs** (42 ENCODE + 66 `isobath` suites) | ENCODE DN **21/21** sweep (`11.7%` S1, `20.3%` N=9); LRGASP `jemp` **3/3** (`94.1%`/`91.6%`/`83.4%`); 180-Gene HQ DN **`88.6%`** (`#1`); SG-NEx 6-lib DN **`41.3%`** (`#1`); HEYA8 human TUSCO **6/6**; UHRR APA **`95.2%`** PolyASite | Beats `isobath` on **21/21** ENCODE DN, **4/4** UHRR guided/DN AUC-PR & **3/4** guided `-D` `gc IC-F1`, **106/106** runtimes (`1.4×–24.7×` faster) & **96/106** peak RSS (`isobath` keeps 2–6 pp edges on exact-end sims & fixed-isoform TUSCO) |
| **5′ TSS, 3′ TES & Chimeric Fusions** | CAGE/PRO-cap & PolyASite 2.0 | Up to `71.4%` TSS, `69.3%` TES; `0.50%–1.38%` human fusions | 7/8 TSS wins (`+8.9` to `+21.3` pp), 9/10 TES & 3′ drag wins (`+5.8` to `+24.7` pp; HepG2 `-1.1` pp vs. ST3), 9/12 lowest fusions (beats ST3 11/12) |
| **Rare 1-of-5 Cell-Type Isoforms** | 12-sample heterogeneous panel (63,296 chains) | `2,560` Joint (`4.04%`) / `2,507` RNA (`3.96%`) recalled | `1.83×–1.87×` higher recall than `StringTie3` (`1,366–1,398`) at `20.4%` Tx-F1 |
| **De novo lncRNA & Ultra-Long Landmarks** | **11 / 11** GENCODE cohorts won | `10.13%` mean human lncRNA F1; **`6.09%` SE F1** (`16.3%` pr.); *MALAT1* `8.2 kb`, *NORAD* `5.3 kb`, *NEAT1_2* `20.1 kb`, *XIST* `18.9 kb` | `1.75×` lncRNA F1 & `1.40×` SE precision vs. `StringTie3` (`5.79%`, `3.47%` SE F1); sweeps **9/9** tissue exon-stratified lncRNA bars; beats `StringTie3` on *MALAT1* (`8.2` vs. `6.9 kb`) |
| **Mechanistic & Regulatory Outputs** | Certificates, `.kinetics.tsv`, 5-state NDR & `.ep_links.tsv` | `37.3% → 73.3%` certified multi-bubble (`N=2→12`); `3.6×–6.1×` PC vs. lncRNA half-life | `2.7×–7.1×` candidate precision enrichment (`+3.9` to `+13.6` pp across 9/9 emitted strata); top E–P `r = +0.77–0.79` (`96%–98% > 0`); **4/4** nascent TU F1 wins (`46.9%–71.5%`) |
| **Sequencing Depth (`100% → 1%`)** | **21 / 21** cells swept across 3 cohorts (140 runs) | **4× read efficiency** (`25%` Confluence `14.0%` > `100%` ST3 `12.8%`); beats all baselines down to `1%` (`4.77%` GM / `5.05%` Total / `4.11%` N=1) | Zero ultra-low-depth crossover: **21/21** IC-F1, PacBio F1, and AUC-PR wins over `StringTie3`; fixed GRO-cap rescues ME 5′ TSS by `+3.7` to `+7.7` pp down to `1%` (`2.8M` reads) |
| **14 Library Chemistries & 4th Phylum** | PolyA+/Total, RF/FR/Unstr., PE/SE, 10 pg SMART-seq, Heart/Liver/H1-hESC, *C. elegans* | **100% (21/21)** zero-flag Pass-1 calibration; `14/14` library AUC-PR wins; `12/14` IC-F1 wins; *C. elegans* `#1` AUC-PR (`0.1849`), **`1.12%`** fusions | Sweeps **13/13** library protocols vs. `StringTie3` & **3/3** unseen tissues (`+1.5` to `+5.6` pp); *C. elegans* `2.6×–20.6×` faster (`27.2 s`) & lower RAM (`1.56 GB`) than every baseline (IC-F1 `43.9%` vs. `45.4%` PsiCLASS) |
| **Novel De Novo Gene Validation** | 12 human cohorts (`GENCODE v46`-unannotated ME & SE) | ME: **`56.7%`** `≥1` ev (`741` loci, `43` 3/3-ev, `235` exact PB IC, **`0.00%`** `CT-AC` flips across 3,965 loci); SE: **`45.0%`** `≥1` ev (`3,338` loci) | **`35.1%–37.4%`** RefSeq, **`63.2%–73.8%`** cCRE V4 (`12.1%` `PLS`), **`6.02×`** faster turnover; SE validation jumped `+3.4` pp at `+48%` yield (ME rate `63.3%→56.7%` via `+38.7%` deeper recovery, still `+8.3` pp over `ST3 -N`) |
| **Runtime, Memory & Determinism** | 16 threads, sparse `BoundaryNet`, 256 MiB spill | `25.8–168.0 s` (chr/panel), `27.2–207.7 s` (full genome); **`≤ 1.86 GiB` max RSS** (`1.04 GiB` mean) | **`2.62×`** lower peak RSS than v1.0 (`4.88→1.86 GiB`); `4.89×` scaling (`-t 1` `159.7 s / 0.32 GB` vs. `-t 16` `32.7 s / 0.58 GB`) with **100% SHA-256 bit-identical** `.gtf` & `.quant.tsv` |

<p align="center">
  <img src="bench/reports/fig_summary_cross_cohort.png" alt="Confluence Cross-Cohort Benchmark Summary" width="100%" />
</p>

<details>
<summary><strong>Tri-Modal &amp; Hybrid Long-Read Benchmark (5 Cohorts: PacBio Iso-Seq &amp; ONT PromethION)</strong></summary>

<br />

Confluence `--long` sweeps **5 of 5** standalone long-read benchmarks over `StringTie 3.0.3 -L` (lifting HCT116 to `15.10%`, HepG2 to `12.42%`, K562 to `11.91%`, and Brain Cortex ONT PromethION to `14.73%` at `40.6%` precision, `0.0672` AUC-PR, `73.6%` TES, and `0.65%` fusions in `4.6 s`) and **7 of 7** hybrid/tri-modal benchmarks (5 core + unseen Heart & H1-hESC) over `StringTie 3.0.3 --mix` with zero circularity (`+2.00` to `+5.20 pp` GENCODE IC-F1, **`+4.43` to `+8.10 pp`** cross-replicate PacBio F1, `1.31×–1.70×` AUC-PR, `1.3×–2.9×` lower fusions):

<p align="center">
  <img src="bench/reports/fig_trimodal_benchmark.png" alt="Confluence Tri-Modal and Hybrid Long-Read Benchmark" width="100%" />
</p>

</details>

<details>
<summary><strong>Bidirectional Standalone Long-Read Benchmark vs. <code>isobath v0.3.0</code> &amp; <code>StringTie 3.0.3</code> (108 Runs Across 8 Suites)</strong></summary>

<br />

Head-to-head standalone `--long` evaluation across both Confluence's 4 ENCODE suites (42 runs: 9 single-sample held-out PacBio/ONT cohorts, N=2/N=9 cohorts, full-genome HepG2 PacBio & Brain ONT, and 100%→1% depth ladders; ENCODE `ts:Z` tags losslessly normalized to `ts:A` for `isobath`) and `isobath`'s 4 own benchmark suites (66 runs: LRGASP `chr10+X` PacBio/TruncONT, full-genome 3-platform human UHRR + TUSCO, 180-gene simulations, and SG-NEx 6-library spike-ins + 3 whole-library HEYA8 BAMs). Confluence sweeps **21/21** ENCODE de novo cohorts, **3/3** LRGASP empirical-jitter (`jemp`) regimes (`94.1%` / `91.6%` / `83.4%`), **#1** 180-Gene HQ de novo (`88.6%`), **#1** SG-NEx 6-library de novo (`41.3%`), **6/6** whole-library HEYA8 human TUSCO & AUC-PR (slashing corrupted `HEYA8_PacBio` runtime `54×` from `1,317 s` to `24.2 s` at `97.2%` vs. `37.9%` splice canonicality), **4/4** UHRR guided & de novo AUC-PR (`3/4` guided `-D` `gc IC-F1` and `95.2%` PolyASite 2.0 validation across `1,586` novel-TES multi-UTR APA siblings on UHRR ONT R10 cDNA, plus `84.1%` ENCODE guided TES ±50 bp and `76.2%` K562 APA reproducibility), **106/106** wall-clock runtimes (`1.4×–24.7×` faster end-to-end), and **96/106** peak RSS—while `isobath v0.3.0` retains 2–6 pp leads on exact-boundary simulations (`w00_j0`, `TruncONT` de novo) and fixed-isoform TUSCO precision, and `StringTie3 -L -G` leads single-sample guided GENCODE F1 at lower TES/TSS precision:

<p align="center">
  <img src="bench/reports/fig_long_read_isobath.png" alt="Confluence Bidirectional Standalone Long-Read Benchmark vs isobath v0.3.0" width="100%" />
</p>

</details>

<details>
<summary><strong>Mechanistic &amp; Engineering Validation (Identifiability Certificates, Kinetics, 5-State NDR &amp; Determinism)</strong></summary>

<br />

Empirical validation of expanded `Safe-NMF-Flow` + SNV haplotype phasing identifiability certificates (`2.7×–7.1×` candidate precision enrichment; `+3.9` to `+13.6 pp` PacBio precision gain across 9/9 emitted exon-count strata), two-compartment mRNA half-life (`3.63×–6.12×` longer in protein-coding vs. lncRNAs), 5-state NDR widths & E–P co-variation (`r = +0.77–0.79`, `96%–98% > 0`), and SHA-256 thread-count bit-determinism (`4.89×` speedup at `0.58 GiB` RSS):

<p align="center">
  <img src="bench/reports/fig_track_c_mechanistic.png" alt="Confluence Mechanistic and Engineering Validation" width="100%" />
</p>

</details>

<details>
<summary><strong>Sequencing Depth Downsampling (100% → 1%, 140 Runs) &amp; Nascent Boundary Rescue</strong></summary>

<br />

Adaptive depth calibration eliminates the ultra-low-depth sensitivity crossover completely: Confluence sweeps **21/21** `(cohort, depth)` cells over `StringTie3` on GENCODE IC-F1, PacBio F1, and AUC-PR all the way down to `1%` depth (`2.3M–4.0M` genome-equivalent reads), delivers **4× effective read efficiency** (`25%` Confluence `14.04%` > `100%` StringTie3 `12.84%`), and uses fixed GRO-cap anchoring to rescue multi-exon 5′ TSS precision by `+3.7` to `+7.7 pp` across all 7 depths:

<p align="center">
  <img src="bench/reports/fig_depth_downsampling.png" alt="Confluence Sequencing Depth Downsampling Benchmark" width="100%" />
</p>

</details>

<details>
<summary><strong>Diverse Library Chemistries (14 Protocols), Unseen Primary Tissues &amp; 4th Phylum (<em>C. elegans</em>)</strong></summary>

<br />

Zero-flag Pass-1 calibration achieves **100% (21/21)** exact layout/strand detection across PolyA+/Total, RF/FR/Unstranded, PE/SE (36–101 bp), Nuclear/Cytosolic, and 10 pg SMART-seq libraries—winning **14/14** AUC-PR, **13/13** vs. `StringTie3`, and **12/14** overall IC-F1 (flipping HepG2 Nuclear Total & Dendritic Cell PE FR to #1)—sweeps unseen human Heart, Liver, and H1-hESC (`+1.5` to `+5.6 pp`), and transfers zero-shot to *C. elegans* (`#1` AUC-PR `0.1849`, lowest fusions `1.12%`, `2.6×–20.6×` faster and lower RAM than every baseline):

<p align="center">
  <img src="bench/reports/fig_library_benchmark.png" alt="Confluence Diverse Library Chemistry Benchmark" width="100%" />
</p>

<p align="center">
  <img src="bench/reports/fig_new_datasets.png" alt="Confluence Unseen Tissues and C. elegans Zero-Shot Benchmark" width="100%" />
</p>

</details>

<details>
<summary><strong>lncRNA Assembly Benchmark (11 GENCODE cohorts + canonical landmark transcripts)</strong></summary>

<br />

Confluence leads de novo lncRNA F1 on **11 of 11** annotated human and mouse cohorts (`10.13%` human mean, `1.75×` StringTie3), lifts mean human single-exon F1 to **`6.09%`** (`16.3%` precision, `1.40×` StringTie3), sweeps **9/9** exon-stratified tissue bars, and reconstructs full-length unspliced & spliced landmarks: *MALAT1* (`8.2 kb`, beating StringTie3 `6.9 kb`), *NORAD* (`5.3 kb`, `98.6%`), *NEAT1_2* (`20.1 kb`, `88.3%`), and *XIST* (`18.9 kb`, `98.4%`):

<p align="center">
  <img src="bench/reports/fig_lncrna_benchmark.png" alt="Confluence lncRNA Assembly Benchmark" width="100%" />
</p>

</details>

<details>
<summary><strong>Orthogonal Validation &amp; Cross-Assembler Overlap of Novel De Novo Genes (12 Human Cohorts)</strong></summary>

<br />

Across 12 human cohorts (6 full 3-modality cohorts with PacBio Iso-Seq, CAGE/PRO-cap, and PolyASite 2.0), Confluence's GENCODE-unannotated multi-exon de novo genes achieve **`0.00%`** reverse-complement `CT-AC` strand-flip artifacts across all `3,965` Joint/RNA loci (`99.76%–99.90%` canonical; vs. `42.5%` Scallop2 and `58.3%` Aletsch), **`56.7%`** `≥1`-modality validation (`741` validated loci, **`43`** 3-of-3 confirmed loci, **`235`** exact PacBio chains—all #1), **`35.1%–37.4%`** NCBI RefSeq overlap, **`63.2%–73.8%`** ENCODE cCRE V4 promoter/enhancer enrichment (`12.1%` `PLS`), **`6.02×`** faster mRNA turnover explaining GENCODE omission, and **`36.6%`** validation among strictly Confluence-unique ME loci missed by all four competing assemblers—while single-exon de novo recovery simultaneously jumped `+48%` in volume (`3,338` loci) and `+3.4 pp` in validation (`45.0%` `≥1` ev, `11.6%` `≥2` ev, `11.3%` `PLS`):

<p align="center">
  <img src="bench/reports/fig_denovo_novel_genes.png" alt="Confluence Orthogonal Validation of Novel De Novo Genes" width="100%" />
</p>

</details>

---

## Installation

### Pure Cargo (Linux, macOS, x86_64 & ARM64)

Confluence requires **Rust `>= 1.99`** and builds with zero external runtime dependencies (runtime AVX-512F/AVX2 acceleration on `x86_64` with automatic scalar fallback on ARM64 / Apple Silicon):

```bash
git clone https://github.com/allthingsgenome/confluence.git
cd confluence
cargo build --release --locked
./target/release/confluence --version
```

### Pixi (`linux-64` Reproducible Build, Training & Benchmark Environments)

On `linux-64`, **[Pixi](https://pixi.sh)** also manages locked `rust`, `train` (PyTorch/pytest), and `bench` (baseline assemblers/plotting) environments:

```bash
git clone https://github.com/allthingsgenome/confluence.git
cd confluence
pixi install
pixi run cargo build --release --locked
./target/release/confluence --version
```

> Both neural models (`weights/boundary_net.bin` and unified 48-dim `weights/path_scorer_net.bin`) are compiled into the release binary. Runtime inference requires no Python, PyTorch, C++, or ONNX libraries.

---

## Quickstart

> **Input requirements & resource notes:**
> - **Alignments (`--rna`, `--long`, `--nascent`):** BAM/CRAM inputs must be **coordinate-sorted** (Confluence fails fast otherwise); `.bai`/`.crai` index files are **not** required. CRAM files using external references require `-f genome.fa`.
> - **Reference FASTA (`-f`):** Must be an **uncompressed** FASTA paired with `<FILE>.fai` (`samtools faidx`). Recommended for Pass-1 diploid heterozygous SNV phasing, 3′ poly(A)/A-tract cleavage priors, canonical splice-dinucleotide priors, ONT/long-read motif snapping, and automatic strand recovery on STAR BAMs lacking `XS` tags.
> - **Guides (`-G`) & nascent tracks:** `-G` accepts `.gtf` or `.gtf.gz`; `--nascent` accepts BAM/CRAM (repeatable, comma-separated, or `@filelist.txt`) or `<plus>,<minus>` BigWig (`.bw`/`.bigwig`) and bedGraph (`.bedgraph`/`.bg`/`.bedgraph.gz`/`.bg.gz`) pairs.
> - **Memory & temp disk:** Tile sketches exceeding **256 MiB** automatically spill Zstd-compressed payloads to `$TMPDIR` and are eagerly released after each locus group, keeping peak RSS compact (`≤ 1.86 GiB` across all 12 core cohorts). Set `CONFLUENCE_PROFILE=1` for detailed per-phase timing on `stderr`.

### 1. Multi-Sample RNA-seq Assembly

Pass one or more coordinate-sorted `BAM`/`CRAM` files via repeatable `--rna` flags, comma-separated lists, or `@filelist.txt` manifests (one path per line):

```bash
./target/release/confluence \
  --rna rep1.bam rep2.bam rep3.bam \
  -f genome.fa \
  -o results/cohort_rna \
  -t 16
```

> Input manifests work cleanly for large cohorts: `--rna @rna_bams.txt`.

### 2. Joint RNA-seq + Nascent Transcription Assembly

Pair RNA-seq with GRO-seq or PRO-seq (`BAM`/`CRAM`, or strand-paired `<plus>,<minus>` BigWig/bedGraph) to sharpen 5′ TSS / 3′ TES boundaries, separate mature poly(A) cleavage sites from downstream termination zones, and simultaneously call non-mature active nascent transcription units:

```bash
./target/release/confluence \
  --rna @rna_bams.txt \
  --nascent proseq_rep1.bam proseq_rep2.bam \
  -f genome.fa \
  -o results/cohort_joint \
  -t 16
```

Strand-paired BigWig or bedGraph tracks are passed as `<plus>,<minus>` pairs:

```bash
./target/release/confluence \
  --rna sample.bam \
  --nascent proseq.plus.bw,proseq.minus.bw \
  -f genome.fa \
  -o results/sample_joint \
  -t 16
```

### 3. Tri-Modal Long-Read Hybrid Assembly (`--rna` + `--long` + `--nascent`)

Add PacBio HiFi/Iso-Seq or Oxford Nanopore cDNA/Direct RNA alignments via `--long` (with `--rna`, with `--rna` + `--nascent`, or standalone `--long` with automatic ONT consensus junction clustering) to snap long-read splice junctions, filter 5′-truncated and internally primed fragments using nascent physics, refine hybrid 3′ poly(A) TESs, and phase distant bubbles across the entire short-read cohort:

```bash
./target/release/confluence \
  --rna @rna_bams.txt \
  --long pacbio_isoseq.bam \
  --nascent proseq_rep1.bam proseq_rep2.bam \
  -f genome.fa \
  -o results/cohort_trimodal \
  -t 16
```

### 4. Standalone Nascent TU Calling

Omit `--rna` and `--long` to run Confluence as a standalone, self-calibrating genome-wide nascent transcription unit caller on GRO-seq or PRO-seq cohorts:

```bash
./target/release/confluence \
  --nascent proseq_rep1.bam proseq_rep2.bam \
  -f genome.fa \
  -o results/nascent_tus \
  -t 16
```

### 5. Reference-Guided Assembly (`-G`, Short-Read or Standalone Long-Read)

Supply a reference annotation GTF (`.gtf` or `.gtf.gz`) with `--rna` and/or `--long` to seed known intron chains and exon boundaries (with jitter-resistant guide admission and a locus-local Bayesian novel-isoform prior in standalone `--long` mode) while continuing to assemble novel isoforms and suppress unexpressed reference transcripts:

```bash
# Short-read reference-guided cohort assembly
./target/release/confluence \
  --rna @rna_bams.txt \
  -f genome.fa \
  -G gencode.gtf.gz \
  -o results/cohort_guided \
  -t 16

# Standalone long-read (PacBio / ONT) reference-guided assembly
./target/release/confluence \
  --long ont_or_pacbio.bam \
  -f genome.fa \
  -G gencode.gtf.gz \
  -o results/long_guided \
  -t 16
```

### 6. Diagnostics & Pass-1 Calibration Inspection

Inspect the self-calibrated cohort model without running assembly (`--dump-calib`), or export all pre-cutoff scored candidates alongside their feature vectors (`--write-candidates`, strictly diagnostic and guaranteed never to alter `<PREFIX>.gtf`):

```bash
# Write inferred CohortCalibration JSON and exit 0
./target/release/confluence --rna @rna_bams.txt -f genome.fa --dump-calib results/calib.json

# Run assembly and also save all pre-cutoff candidates for PR/AUC analysis
./target/release/confluence --rna @rna_bams.txt -f genome.fa -o results/out \
  --write-candidates results/candidates.gtf -t 16
```

---

## Output Formats

All coordinate outputs are sorted deterministically and formatted as standard 1-based closed GTF2 (`source = confluence`, `score = round(conf * 1000)`):

| Output File | Mode | Contents & Key Fields |
| :--- | :--- | :--- |
| `<PREFIX>.gtf` | RNA / Hybrid / Joint | Post-cutoff assembled mature transcripts and exons (`gene_id` `CONF.G*`, `transcript_id` `CONF.G*.*`, `cov`, `FPKM`, `TPM`, `conf`, `samples_active`, Safe-NMF-Flow & SNV certificates `identifiability`, `safe_core_frac`, `phased_bubbles`, optional `long_read_support`, `alt_tss` / `alt_tes`, guide `reference_id` / `ref_gene_name` / `nascent_tss`, and joint nascent/kinetic fields `nascent_matched`, `nascent_rate`, `pause_index`, `ttz_end`, `tss_support`, `synthesis_rate`, `relative_half_life`, `cotx_splicing_eff`, `pause_release_ratio`) |
| `<PREFIX>.gtf` | Nascent-only | Genome-wide decoded 5-state NDR active nascent transcription units (`gene_id` `CONF.NG*`, `transcript_id` `CONF.NG*.*`, `tu_class`, `nascent_rate`, `pause_index`, `conf`, optional `paired_gene_id`, `paused_only`, `ndr_center`, `symmetry_score`) |
| `<PREFIX>.quant.tsv` | RNA / Hybrid / Joint | Post-cutoff effective-length refit quantification (`transcript_id`, `gene_id`, `chrom`, `strand`, `num_exons`, `length`, `cov_mean`, `tpm_mean`, `conf`, `samples_active`, followed by `{sample}_tpm` and `{sample}_prob` for every RNA-seq sample) |
| `<PREFIX>.quant.tsv` | Nascent-only | Columns: `transcript_id`, `gene_id`, `chrom`, `strand`, `tu_class`, `length`, `nascent_rate_mean`, `conf`, `samples_active`, followed by `{sample}_rate` and `{sample}_prob` for every nascent input |
| `<PREFIX>.kinetics.tsv` | Joint / Tri-Modal | Isoform-resolved two-compartment kinetics (`transcript_id`, `gene_id`, `chrom`, `strand`, `num_exons`, `length`, `nascent_matched`, `synthesis_rate`, `relative_half_life`, `cotx_splicing_eff`, `pause_release_ratio`, plus per-sample `{nasc}_synthesis` and `{rna}_half_life`) |
| `<PREFIX>.nascent.gtf` | Joint / Tri-Modal | Non-mature 5-state NDR active nascent transcription units (`CONF.NG*`; `tu_class` in `divergent_prompt`, `bidirectional_erna`, `unidirectional_erna`, `antisense_tu`, `intergenic_tu`, `nascent_tu`, plus `paused_only`, `ndr_center`, `symmetry_score`) with ≥50% genomic-span mature-gene overlaps filtered out |
| `<PREFIX>.ep_links.tsv` | Joint / Tri-Modal | Enhancer–promoter regulatory links within ±500 kb (`tu_gene_id`, `tu_transcript_id`, `tu_class`, `target_gene_id`, `target_transcript_id`, `chrom`, `tu_tss`, `target_tss`, `distance_bp`, `corr`, `activity_score`, `n_samples`) |
| `--write-candidates <FILE>` | Optional | All pre-cutoff candidate transcripts in identical GTF2 format plus `delta_mdl` and `#!feat` 48-dim global + 12-dim exon token feature records |

---

## CLI Reference

| Flag | Arguments | Description |
| :--- | :--- | :--- |
| `--rna` | `<SPEC>...` | Short-read RNA-seq `BAM`/`CRAM` path(s); repeatable, comma-separated, or `@filelist.txt` |
| `--long` | `<SPEC>...` | Long-read RNA-seq (PacBio HiFi/Iso-Seq, ONT cDNA/Direct RNA) `BAM`/`CRAM` path(s); repeatable, comma-separated, or `@filelist.txt` |
| `--nascent` | `<SPEC>...` | Nascent GRO/PRO-seq `BAM`/`CRAM` path(s), or `<plus>,<minus>` BigWig/bedGraph; repeatable, comma-separated, or `@filelist.txt` |
| `-o, --out` | `<PREFIX>` | Output path prefix (parent directories are created automatically; optional when `--dump-calib` is set) |
| `-f, --fasta` | `<FILE>` | Uncompressed reference genome FASTA (requires `<FILE>.fai`); enables diploid het-SNV phasing, 3′ poly(A)/A-tract & splice-motif priors, `XS`-less strand recovery, and CRAM decoding |
| `-G, --guide` | `<FILE>` | Reference annotation GTF (`.gtf` or `.gtf.gz`) for annotation-guided short-read (`--rna`) and/or standalone long-read (`--long`) assembly |
| `-t, --threads` | `<N>` | Worker threads (default: available CPU cores; output is bit-deterministic across thread counts) |
| `--write-candidates` | `<FILE>` | Export all pre-cutoff candidate transcripts as GTF (strictly diagnostic; does not alter `<PREFIX>.gtf`) |
| `--dump-calib` | `<FILE>` | Run Pass-1 cohort calibration only, write `CohortCalibration` JSON to `<FILE>`, and exit `0` |
| `-h, --help` | — | Print CLI help |
| `-V, --version` | — | Print version |

---

## Manuscript and Reproducibility

- **Manuscript:** Full methodology, ablation analyses, cross-species evaluation, and lncRNA benchmarks are available as a typeset [**Preprint PDF**](docs/manuscript/confluence_manuscript.pdf) and Markdown source ([`docs/manuscript/confluence_manuscript.md`](docs/manuscript/confluence_manuscript.md); rebuilt via [`docs/manuscript/build_pdf.py`](docs/manuscript/build_pdf.py)), with publication figures in [`docs/manuscript/figures/`](docs/manuscript/figures/) and [`bench/reports/`](bench/reports/).
- **Repository Layout:**
  - [`src/`](src/) — Pure-Rust assembler core (`io`, `calibrate`, `sketch`, `boundary`, `graph`, `flow`, `nn`, `score`, `output`)
  - [`weights/`](weights/) — Embedded fp16 `CFLW` v1 weight archives (`boundary_net.bin`, unified 48-dim `path_scorer_net.bin`) and binary format docs
  - [`tests/`](tests/) — Rust integration tests (`tests/*.rs`), golden parity fixtures, and Python unit tests (`tests/py/`)
  - [`sim/`](sim/) — 6-scenario synthetic validation & determinism gate
  - [`training/`](training/) — PyTorch training, held-out calibration, and `CFLW` v1 export scripts
  - [`bench/`](bench/) — ENCODE/GEO data fetchers, baseline runners, evaluation suite, and archived per-cohort reports

Verify the Rust core, Python training/parity suites, and 6-scenario synthetic validation gate locally:

```bash
pixi run cargo test --locked
pixi run cargo build --release --locked
pixi run -e train pytest tests/py
pixi run -e train python tests/py/gen_nn_parity.py --check
pixi run -e bench python sim/run_sim_suite.py --bin target/release/confluence
```

---

## License & Citation

Confluence is released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for citation metadata.
