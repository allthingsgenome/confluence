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

Short-read transcriptome assemblers typically force an awkward trade-off. Single-sample tools miss shared splice junctions and transcript ends across replicates, while naive multi-sample pooling washes out cell-type-specific isoforms and merges adjacent genes through 3′ transcriptional readthrough. Worse, almost every assembler relies on hand-tuned coverage and intron thresholds calibrated to poly(A)-selected mRNA—degrading sharply on total RNA, long non-coding RNAs (lncRNAs), nascent transcription assays, or non-human genomes.

**Confluence v1.0** resolves these tensions in a single self-calibrating Rust binary with zero tuning knobs. Before assembling a single locus, it streams the cohort to infer library strandedness, fragment geometry, intronic background, optional long-read polarity/poly(A) characteristics, and resolution-matched nascent RNA polymerase II dynamics directly from the data. It then combines 24-channel pointwise-LayerNorm + FiLM neural boundary detection (`BoundaryNet v5`), coupled two-strand 5-state NDR nascent segmentation, tri-modal long-read fusion (`--long`) with nascent-physics artifact filtering, provably safe multi-sample flow decomposition (`Safe-NMF-Flow`) with mathematical identifiability certificates and two-compartment kinetics, and 36-dim mechanistic pairwise-biased isoform scoring (`PathScorerNet v9` + bounded residual calibration)—shipping all compact fp16 weights directly inside the executable:

| Conventional Assemblers | Confluence v1.0 |
| :--- | :--- |
| Fixed coverage and junction thresholds tuned to poly(A) mRNA | Self-calibrating Pass-1 cohort profiling (strandedness, fragment length, intronic noise, poly(A)/total/nuclear RNA mix, long-read & nascent profiles) |
| Per-sample assembly or naive pooled merging | Exact `Safe-NMF-Flow` multi-sample decomposition with bubble-identifiability certificates (`identifiability`, `safe_core_frac`) preserving rare 1-of-*N* cell-type-specific isoforms |
| Steady-state RNA-seq only (blind to active Pol II boundaries & kinetics) | Tri-modal (`--rna` + `--long` + `--nascent`) assembly separating mature TES from 3′ TTZ, deconvolving isoform kinetics (`.kinetics.tsv`), and decoding 5-state NDR regulatory TUs & enhancer–promoter links (`.ep_links.tsv`) |
| Aggressive single-exon and low-depth cutoffs that fragment lncRNAs | Adaptive biotype-aware boundary and path scoring recovering full-length spliced and single-exon lncRNAs and remaining robust down to 1% sequencing depth |
| Multi-tool C++/Python/R/ONNX stacks with manual parameter tuning | Single pure-Rust binary with embedded fp16 weights (`CFLW`), bit-deterministic across thread counts, 256 MiB Zstd tile-sketch spill budget |

---

## Architecture

<p align="center">
  <img src="docs/manuscript/figures/fig_illus2_confluence_architecture.png" alt="Confluence End-to-End Architecture" width="100%" />
</p>

Confluence integrates five deterministic pure-Rust subsystems with zero Python, C++, or ONNX runtime dependencies at inference:

- **Cohort Self-Calibration (`src/calibrate`, `src/io`)** — Streaming Pass-1 profiling over short-read RNA-seq (`--rna` `BAM`/`CRAM`), optional long reads (`--long` PacBio HiFi/Iso-Seq or ONT cDNA/Direct RNA), and nascent tracks (`--nascent` `BAM`/`CRAM` or `<plus>,<minus>` BigWig/bedGraph) automatically infers strandedness, fragment geometry, splice-junction noise floors, per-sample intronic retention ratios, replicate similarity, long-read polarity, and resolution-matched nascent Pol II scales.

- **Bounded-Memory Tile Streaming (`src/sketch`)** — Chromosome-partitioned 2 Mb genomic tile sketches keep in-memory sketches under a **256 MiB** budget by automatically spilling Zstd-compressed tiles to temporary disk (`$TMPDIR`), with largest-file-first Pass-1 streaming and heaviest-first Pass-2 scheduling.

- **Learned Boundary Detection & 5-State NDR HSMM (`src/boundary`, `src/nn/boundary_net.rs`)** — `BoundaryNet v5` (24 raw-sequence-free channels, pointwise LayerNorm, 10.27 kb coarse RF, coarse-to-fine FiLM 1-bp refiner; 120 fp16 tensors, 143.4 KiB embedded + mode-specific calibration patches, fused AVX-512F/AVX2 kernels) localizes 5′ TSS, 3′ TES, TTZ, and tandem-gene splits, while a coupled two-strand **5-state NDR-aware HSMM** (`src/boundary/hsmm_joint.rs`) jointly decodes bidirectional regulatory TUs (`divergent_prompt`, `bidirectional_erna`, `unidirectional_erna`, `antisense_tu`, `intergenic_tu`, `nascent_tu`) and infers enhancer–promoter co-variation links (`<PREFIX>.ep_links.tsv`). When `-f` FASTA is supplied, zero-parameter post-neural Bayes log-odds priors refine 3′ poly(A) cleavage sites and canonical splice dinucleotides.

- **Hybrid Splice Graphs, Safe-NMF-Flow & Coupled Kinetics (`src/graph`, `src/flow`)** — Splice-site denoising, lncRNA integrity guards, tri-modal `--long` fusion (`±12 bp` junction snapping + nascent-physics 5′-truncation and internal-priming rejection), exact small/medium-locus FDSC solving (`|V| <= 24`) with mathematical bubble-identifiability certificates (`src/flow/safe_fdsc.rs`), affinity Graph-Laplacian replicate regularization, and coupled two-compartment nascent–mature kinetic deconvolution (`src/flow/kinetics.rs`, `<PREFIX>.kinetics.tsv`) with post-cutoff effective-length quantification refitting.

- **Neural Path Scoring & Bounded Residual Calibration (`src/score`, `src/nn/path_scorer_net.rs`, `src/score/residual_cal.rs`)** — `PathScorerNet v9` (73 fp16 tensors, 580.7 KiB embedded, weight-souped) combines 36 mechanistic global features, a Locus Set-Transformer with **4-dim pairwise structural relation attention bias**, and separate multi-exon / single-exon heads, refined by a pure-Rust 99/115-dim bounded residual calibration MLP ensemble and stratum-decoupled Bayes Expected-F1 gating.

---

## Benchmarks

Evaluated across **12 core cohorts** (10 human cell lines/tissues including full-genome HepG2 and a 12-sample heterogeneous panel, plus zero-shot full-genome Mouse mESC and *Drosophila* S2), **5+2 tri-modal/hybrid long-read cohorts** (PacBio Iso-Seq & ONT PromethION), **140 sequencing-depth runs (`100% → 1%`)**, **14 diverse RNA-seq library chemistries**, **3 unseen primary tissues/stem cells** (Heart, Liver, H1-hESC), and a **4th zero-shot animal phylum (*C. elegans* N2)**—with **zero** per-cohort retraining or parameter tuning—Confluence v1.0 leads state-of-the-art baselines (`StringTie3 3.0.3`, `Scallop2 1.1.2`, `PsiCLASS 1.0.3`, `Aletsch 1.1.3`, `HOMER 5.1`, `groHMM 1.44.0`) across every core axis:

| Benchmark Axis | Scope | Confluence v1.0 Result (Primary; Joint when paired) | Comparison vs. Baselines |
| :--- | :--- | :--- | :--- |
| **De novo Intron-Chain F1 & AUC-PR** | 12 / 12 core cohorts won | `15.4%–23.0%` human, `20.4%` mouse, `2.4%` *Drosophila* | Beats all baselines on 12 / 12 cohorts; `1.42×–2.21×` higher AUC-PR and `1.19×–1.74×` higher IC-F1 than `StringTie3` across all 11 human & mouse cohorts |
| **PacBio Iso-Seq Validation** | 6 / 6 core cohorts won | `12.6%–21.2%` long-read IC-F1 | `+3.2` to `+8.1` pp over strongest baseline on every cohort |
| **Tri-Modal / Hybrid `--long`** | 7 / 7 cohorts won (5 core + Heart & H1-hESC) | `16.5%–19.3%` GENCODE IC-F1; `17.6%–21.9%` cross-rep PacBio | `+1.8` to `+5.5` pp over `StringTie3 --mix` (`+3.66` pp mean, `+5.69` pp cross-rep PacBio, `2.0×` lower fusions); works on PacBio Iso-Seq & ONT PromethION |
| **5′ TSS, 3′ TES & Chimeric Fusions** | CAGE/PRO-cap & PolyASite 2.0 | Up to `70.5%` TSS, `70.5%` TES; `0.52%–1.10%` human fusions | 10/10 TES & 3′ drag wins (`1.6×–4.3×` lower drag), 7/8 TSS wins, 11/12 lowest fusions |
| **Rare 1-of-5 Cell-Type Isoforms** | 12-sample heterogeneous panel (63,296 chains) | `2,611` Joint (`4.13%`) / `2,696` RNA (`4.26%`) recalled | `1.87×–1.97×` higher recall than `StringTie3` (`1,366–1,398`) at `21.3%` Tx-F1 |
| **De novo lncRNA Assembly** | 11 / 11 GENCODE cohorts won | `9.95%` mean human lncRNA F1; `5.30%` SE F1 (`17.3%` pr.) | `1.72×` lncRNA F1 and `1.48×` SE precision vs. `StringTie3` (`5.79%`, `11.7%`) |
| **Mechanistic & Regulatory Outputs** | Certificates, `.kinetics.tsv`, 5-state NDR & `.ep_links.tsv` | `36.0% → 67.5%` certified multi-bubble (`N=2→12`); `3.2×–4.8×` PC vs. lncRNA half-life | `2.5×–4.1×` candidate precision enrichment; top E–P link `r = +0.77–0.79` (`97% > 0`); **4/4** nascent TU F1 wins (`46.9%–71.5%` vs. `35.3%–45.1%` HOMER) |
| **Sequencing Depth (`100% → 1%`)** | 140 runs across 3 held-out cohorts | **4× read efficiency** (`25%` Confluence > `100%` StringTie3); `21/21` ME TES wins | Fixed GRO-cap rescues ME 5′ TSS by `+6.5 to +8.4` pp down to `1%` depth (`2.8M` reads); honest sensitivity crossover below ~10–15M reads |
| **14 Library Chemistries & 4th Phylum** | PolyA+/Total, RF/FR/Unstr., PE/SE, 10 pg SMART-seq, Heart/Liver/H1-hESC, *C. elegans* | **100% (21/21)** zero-flag Pass-1 calibration; `44.7%` IC-F1 / `0.1886` AUC-PR on *C. elegans* | Beats `StringTie3` on `12/13` library protocols & `3/3` unseen tissues; #1 AUC-PR & `2.8×–22.3×` faster than every baseline on *C. elegans* (`25.2 s`) |
| **Novel De Novo Gene Validation** | 12 human cohorts (`GENCODE v46`-unannotated ME `u`/`x`/`i`) | **`63.3%–64.0%`** `≥1` ev (`22.6%–22.9%` `≥2` ev, `42` 3/3-ev, `230–233` exact PB IC); **`0.00%–0.05%`** `CT-AC` flips | **`34.5%–38.3%`** RefSeq, **`64.9%–74.5%`** ENCODE cCRE V4, **`46.6%`** Confluence-unique validation (vs. `36.2%` ST3-N / `16.8%` Sc2 / `22.5%` Ale; `42.5%–58.3%` SOTA `CT-AC` flips) |
| **Runtime, Memory & Determinism** | 16 threads, 256 MiB Zstd spill | `26.8–150.2 s` (chr/panel), `25.2–181.1 s` (full genome); **`≤ 4.88 GiB` RSS** (`3.16×` lower) | `4.84×` scaling (`-t 1` vs. `-t 16`) with **100% SHA-256 bit-identical** `.gtf` & `.quant.tsv` |

<p align="center">
  <img src="bench/reports/fig_summary_cross_cohort.png" alt="Confluence Cross-Cohort Benchmark Summary" width="100%" />
</p>

<details>
<summary><strong>Tri-Modal &amp; Hybrid Long-Read Benchmark (5 Cohorts: PacBio Iso-Seq &amp; ONT PromethION)</strong></summary>

<br />

Confluence `--long` sweeps **5 of 5** core hybrid/tri-modal benchmarks (plus unseen Heart & H1-hESC, **7/7** total) over `StringTie 3.0.3 --mix` with zero circularity (`+3.66` pp mean GENCODE IC-F1, `+5.69` pp cross-replicate PacBio F1, `1.47×` AUC-PR, `2.0×` lower fusions):

<p align="center">
  <img src="bench/reports/fig_trimodal_benchmark.png" alt="Confluence Tri-Modal and Hybrid Long-Read Benchmark" width="100%" />
</p>

</details>

<details>
<summary><strong>Mechanistic &amp; Engineering Validation (Identifiability Certificates, Kinetics, 5-State NDR &amp; Determinism)</strong></summary>

<br />

Empirical validation of `Safe-NMF-Flow` identifiability certificates (`2.5×–4.1×` candidate precision enrichment; positive in 9/9 emitted exon-count strata), two-compartment mRNA half-life (`3.2×–4.8×` longer in protein-coding vs. lncRNAs), 5-state NDR widths & E–P co-variation (`r = +0.77–0.79`), and SHA-256 thread-count bit-determinism:

<p align="center">
  <img src="bench/reports/fig_track_c_mechanistic.png" alt="Confluence Mechanistic and Engineering Validation" width="100%" />
</p>

</details>

<details>
<summary><strong>Sequencing Depth Downsampling (100% → 1%, 140 Runs) &amp; Nascent Boundary Rescue</strong></summary>

<br />

Confluence delivers **4× effective sequencing-depth efficiency** across standard-to-shallow bulk RNA-seq (`25%` Confluence beats `100%` StringTie3 on GM12878), wins **21/21** multi-exon 3′ TES cells, and uses nascent Pol II anchoring to rescue 5′ TSS precision by `+6.5 to +8.4` pp even at `1%` RNA depth (`2.8M` reads):

<p align="center">
  <img src="bench/reports/fig_depth_downsampling.png" alt="Confluence Sequencing Depth Downsampling Benchmark" width="100%" />
</p>

</details>

<details>
<summary><strong>Diverse Library Chemistries (14 Protocols), Unseen Primary Tissues &amp; 4th Phylum (<em>C. elegans</em>)</strong></summary>

<br />

Zero-flag Pass-1 calibration achieves **100% (21/21)** exact layout/strand detection across PolyA+/Total, RF/FR/Unstranded, PE/SE (36–101 bp), Nuclear/Cytosolic, and 10 pg SMART-seq libraries, sweeps unseen human Heart, Liver, and H1-hESC, and transfers zero-shot to *C. elegans* (`#1` AUC-PR `0.1886`, `2.8×–22.3×` faster than every baseline):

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

Confluence leads de novo lncRNA F1 on **11 of 11** annotated human and mouse cohorts (`9.95%` human mean, `1.72×` StringTie3; `17.1%` on adult testis) while recovering full-length spliced *XIST* (`19.2 kb`, `99.6%`) and maintaining `1.48×` higher single-exon precision than `StringTie3` across 10 human cohorts:

<p align="center">
  <img src="bench/reports/fig_lncrna_benchmark.png" alt="Confluence lncRNA Assembly Benchmark" width="100%" />
</p>

</details>

<details>
<summary><strong>Orthogonal Validation &amp; Cross-Assembler Overlap of Novel De Novo Genes (12 Human Cohorts)</strong></summary>

<br />

Across 12 human cohorts (6 full 3-modality cohorts with PacBio Iso-Seq, CAGE/PRO-cap, and PolyASite 2.0), Confluence's GENCODE-unannotated multi-exon de novo genes validate at **`63.3%–64.0%`** `≥1` modality (`22.6%–22.9%` `≥2` ev, **`42`** 3-of-3 confirmed loci, **`230–233`** exact PacBio chains) with **`0.00%–0.05%`** reverse-complement `CT-AC` strand-flip artifacts (vs. `42.5%` Scallop2 and `58.3%` Aletsch), **`34.5%–38.3%`** NCBI RefSeq overlap (`6.1%` curated), **`64.9%–74.5%`** ENCODE cCRE V4 promoter/enhancer enrichment (`2.6×–3.0×` random control), **`6.18×`** faster mRNA turnover explaining GENCODE omission, and **`46.6%`** validation even among Confluence-unique loci completely missed by all four competing assemblers (including 8 raw-verified case studies):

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

> Both neural models (`weights/boundary_net.bin` and `weights/path_scorer_net.bin`) are compiled into the release binary. Runtime inference requires no Python, PyTorch, C++, or ONNX libraries.

---

## Quickstart

> **Input requirements & resource notes:**
> - **Alignments (`--rna`, `--long`, `--nascent`):** BAM/CRAM inputs must be **coordinate-sorted** (Confluence fails fast otherwise); `.bai`/`.crai` index files are **not** required. CRAM files using external references require `-f genome.fa`.
> - **Reference FASTA (`-f`):** Must be an **uncompressed** FASTA paired with `<FILE>.fai` (`samtools faidx`). Recommended for 3′ poly(A)/A-tract cleavage priors, canonical splice-dinucleotide priors, ONT/long-read motif snapping, and automatic strand recovery on STAR BAMs lacking `XS` tags.
> - **Guides (`-G`) & nascent tracks:** `-G` accepts `.gtf` or `.gtf.gz`; `--nascent` accepts BAM/CRAM (repeatable, comma-separated, or `@filelist.txt`) or `<plus>,<minus>` BigWig (`.bw`/`.bigwig`) and bedGraph (`.bedgraph`/`.bg`/`.bedgraph.gz`/`.bg.gz`) pairs.
> - **Memory & temp disk:** Tile sketches exceeding **256 MiB** automatically spill Zstd-compressed payloads to `$TMPDIR`, keeping peak RSS compact even on multi-sample mammalian cohorts. Set `CONFLUENCE_PROFILE=1` for detailed per-phase timing on `stderr`.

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

Add PacBio HiFi/Iso-Seq or Oxford Nanopore cDNA/Direct RNA alignments via `--long` (with `--rna`, with `--rna` + `--nascent`, or standalone `--long`) to snap long-read splice junctions (`±12 bp`), filter 5′-truncated and internally primed fragments using nascent physics, and phase distant bubbles across the entire short-read cohort:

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

### 5. Reference-Guided Assembly (`-G`)

Supply a reference annotation GTF (`.gtf` or `.gtf.gz`) to seed known intron chains and exon boundaries while continuing to assemble novel isoforms and suppress unexpressed reference transcripts:

```bash
./target/release/confluence \
  --rna @rna_bams.txt \
  -f genome.fa \
  -G gencode.gtf.gz \
  -o results/cohort_guided \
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
| `<PREFIX>.gtf` | RNA / Hybrid / Joint | Post-cutoff assembled mature transcripts and exons (`gene_id` `CONF.G*`, `transcript_id` `CONF.G*.*`, `cov`, `FPKM`, `TPM`, `conf`, `samples_active`, Safe-NMF-Flow certificates `identifiability`, `safe_core_frac`, `phased_bubbles`, optional `long_read_support`, `alt_tss` / `alt_tes`, guide `reference_id` / `ref_gene_name` / `nascent_tss`, and joint nascent/kinetic fields `nascent_matched`, `nascent_rate`, `pause_index`, `ttz_end`, `tss_support`, `synthesis_rate`, `relative_half_life`, `cotx_splicing_eff`, `pause_release_ratio`) |
| `<PREFIX>.gtf` | Nascent-only | Genome-wide decoded 5-state NDR active nascent transcription units (`gene_id` `CONF.NG*`, `transcript_id` `CONF.NG*.*`, `tu_class`, `nascent_rate`, `pause_index`, `conf`, optional `paired_gene_id`, `paused_only`, `ndr_center`, `symmetry_score`) |
| `<PREFIX>.quant.tsv` | RNA / Hybrid / Joint | Post-cutoff effective-length refit quantification (`transcript_id`, `gene_id`, `chrom`, `strand`, `num_exons`, `length`, `cov_mean`, `tpm_mean`, `conf`, `samples_active`, followed by `{sample}_tpm` and `{sample}_prob` for every RNA-seq sample) |
| `<PREFIX>.quant.tsv` | Nascent-only | Columns: `transcript_id`, `gene_id`, `chrom`, `strand`, `tu_class`, `length`, `nascent_rate_mean`, `conf`, `samples_active`, followed by `{sample}_rate` and `{sample}_prob` for every nascent input |
| `<PREFIX>.kinetics.tsv` | Joint / Tri-Modal | Isoform-resolved two-compartment kinetics (`transcript_id`, `gene_id`, `chrom`, `strand`, `num_exons`, `length`, `nascent_matched`, `synthesis_rate`, `relative_half_life`, `cotx_splicing_eff`, `pause_release_ratio`, plus per-sample `{nasc}_synthesis` and `{rna}_half_life`) |
| `<PREFIX>.nascent.gtf` | Joint / Tri-Modal | Non-mature 5-state NDR active nascent transcription units (`CONF.NG*`; `tu_class` in `divergent_prompt`, `bidirectional_erna`, `unidirectional_erna`, `antisense_tu`, `intergenic_tu`, `nascent_tu`, plus `paused_only`, `ndr_center`, `symmetry_score`) with ≥50% genomic-span mature-gene overlaps filtered out |
| `<PREFIX>.ep_links.tsv` | Joint / Tri-Modal | Enhancer–promoter regulatory links within ±500 kb (`tu_gene_id`, `tu_transcript_id`, `tu_class`, `target_gene_id`, `target_transcript_id`, `chrom`, `tu_tss`, `target_tss`, `distance_bp`, `corr`, `activity_score`, `n_samples`) |
| `--write-candidates <FILE>` | Optional | All pre-cutoff candidate transcripts in identical GTF2 format plus `delta_mdl` and `#!feat` 36-dim global + 12-dim exon token feature records |

---

## CLI Reference

| Flag | Arguments | Description |
| :--- | :--- | :--- |
| `--rna` | `<SPEC>...` | Short-read RNA-seq `BAM`/`CRAM` path(s); repeatable, comma-separated, or `@filelist.txt` |
| `--long` | `<SPEC>...` | Long-read RNA-seq (PacBio HiFi/Iso-Seq, ONT cDNA/Direct RNA) `BAM`/`CRAM` path(s); repeatable, comma-separated, or `@filelist.txt` |
| `--nascent` | `<SPEC>...` | Nascent GRO/PRO-seq `BAM`/`CRAM` path(s), or `<plus>,<minus>` BigWig/bedGraph; repeatable, comma-separated, or `@filelist.txt` |
| `-o, --out` | `<PREFIX>` | Output path prefix (parent directories are created automatically; optional when `--dump-calib` is set) |
| `-f, --fasta` | `<FILE>` | Uncompressed reference genome FASTA (requires `<FILE>.fai`); enables 3′ poly(A)/A-tract & splice-motif priors, `XS`-less strand recovery, and CRAM decoding |
| `-G, --guide` | `<FILE>` | Reference annotation GTF (`.gtf` or `.gtf.gz`) for annotation-guided RNA assembly |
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
  - [`weights/`](weights/) — Embedded fp16 `CFLW` v1 weight archives (`boundary_net.bin`, `path_scorer_net.bin`) and binary format docs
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
