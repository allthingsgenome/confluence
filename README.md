<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.png" />
    <source media="(prefers-color-scheme: light)" srcset="assets/logo.png" />
    <img src="assets/logo.png" alt="Confluence" width="540" />
  </picture>
</p>

<p align="center">
  <strong>A parameter-free, multi-sample, nascent-native transcriptome assembler in pure Rust<br />that unifies spliced RNA-seq and active RNA polymerase transcription into coherent isoforms.</strong>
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

**Confluence** resolves these tensions in a single self-calibrating Rust binary with zero tuning knobs. Before assembling a single locus, it streams the cohort to infer library strandedness, fragment geometry, intronic background, and optional nascent RNA polymerase II dynamics directly from the data. It then combines learned neural boundary detection (`BoundaryNet`), joint multi-sample non-negative matrix factorization (NMF) flow decomposition, and neural isoform scoring (`PathScorerNet`)—shipping all compact fp16 weights directly inside the executable:

| Conventional Assemblers | Confluence |
| :--- | :--- |
| Fixed coverage and junction thresholds tuned to poly(A) mRNA | Self-calibrating Pass-1 cohort profiling (strandedness, fragment length, intronic noise, poly(A)/total-RNA mix, nascent profiles) |
| Per-sample assembly or naive pooled merging | Joint multi-sample NMF-flow decomposition preserving rare 1-of-*N* cell-type-specific isoforms |
| Steady-state RNA-seq only (blind to active Pol II boundaries) | Nascent-native joint assembly and standalone TU calling (`PRO-seq`, `GRO-seq`, BigWig/bedGraph) separating mature TES from 3′ termination zones |
| Aggressive single-exon and low-depth cutoffs that fragment lncRNAs | Adaptive biotype-aware boundary and path scoring recovering full-length spliced and single-exon lncRNAs |
| Multi-tool C++/Python/R/ONNX stacks with manual parameter tuning | Single pure-Rust binary with embedded fp16 weights (`CFLW`), bit-deterministic across thread counts, 16 GiB Zstd tile-sketch spill threshold |

---

## Architecture

<p align="center">
  <img src="docs/manuscript/figures/fig_illus2_confluence_architecture.png" alt="Confluence End-to-End Architecture" width="100%" />
</p>

Confluence integrates five deterministic pure-Rust subsystems with zero Python, C++, or ONNX runtime dependencies at inference:

- **Cohort Self-Calibration (`src/calibrate`, `src/io`)** — Streaming Pass-1 profiling over RNA-seq (`BAM`/`CRAM`) and nascent (`BAM`/`CRAM` or `<plus>,<minus>` BigWig/bedGraph) inputs automatically infers strandedness, fragment-length distributions, splice-junction noise floors, per-sample intronic retention ratios, and nascent pause/readthrough kinetics.

- **Bounded-Memory Tile Streaming (`src/sketch`)** — Chromosome-partitioned genomic tile sketches keep in-memory sketches under a 16 GiB threshold by automatically spilling Zstd-compressed tiles to temporary disk (`$TMPDIR`), scaling cleanly from single replicates to heterogeneous full-genome cohorts (typically 6–16 GiB peak RSS on full mammalian genomes).

- **Learned Boundary Detection (`src/boundary`, `src/nn/boundary_net.rs`)** — `BoundaryNet v4` (83 fp16 tensors, 95 KiB embedded) fuses multi-sample RNA-seq coverage profiles and nascent Pol II pause/termination tracks to localize 5′ TSS, 3′ TES, and downstream transcription termination zones (TTZ)—consuming zero raw DNA sequences inside the neural weights. When `-f` FASTA is supplied, zero-parameter post-neural Bayes log-odds priors refine 3′ poly(A) cleavage sites (13 poly(A) hexamers plus TTZ-gated internal-priming A-tract suppression) and canonical splice dinucleotides.

- **Splice Graph & Joint Multi-Sample NMF-Flow (`src/graph`, `src/flow`)** — Splice-site denoising, coverage-aware exon segmentation, optional reference-guide seeding (`-G`), paired-end fragment phasing, and joint multi-sample NMF flow decomposition with MDL parsimony disentangle complex loci while preserving sample-specific isoforms.

- **Neural Path Scoring & Nascent TU Calling (`src/score`, `src/nn/path_scorer_net.rs`, `src/output`)** — `PathScorerNet v8` (72 fp16 tensors, 565 KiB embedded) scores candidate transcripts via set-attention, global locus context, and separate multi-exon / single-exon calibrated heads, alongside dedicated nascent transcription unit (TU) decoding (`divergent_prompt`, `bidirectional_erna`, `unidirectional_erna`, `antisense_tu`, `intergenic_tu`, `nascent_tu`).

---

## Benchmarks

Evaluated across **12 cohorts** spanning 10 human cell lines and tissues (including a 12-sample heterogeneous panel across 7 cell types/tissues and full-genome HepG2) plus zero-shot full-genome cross-species transfer to Mouse mESC and *Drosophila* S2—with zero per-cohort retraining or parameter tuning—Confluence leads every tested baseline (`StringTie3`, `Scallop2`, `PsiCLASS`, `Aletsch`, `HOMER`, `groHMM`) across all core axes:

| Benchmark Axis | Scope | Confluence Result (Primary; Joint when paired) | Comparison vs. Baselines |
| :--- | :--- | :--- | :--- |
| **De novo Intron-Chain F1 & AUC-PR** | 12 / 12 cohorts won | `14.0%–20.3%` human (up to `20.4%` RNA-only), `20.0%` (`20.1%` RNA-only) mouse, `2.65%` *Drosophila* | Beats all baselines on 12 / 12 cohorts; `1.40×–1.92×` higher AUC-PR and `1.18×–1.58×` higher IC-F1 (`1.17×–1.59×` RNA-only) than `StringTie3` across all 11 human & mouse cohorts |
| **PacBio Iso-Seq Validation** | 6 / 6 cohorts won | `10.3%–17.8%` long-read IC-F1 (up to `18.4%` RNA-only) | `+0.9` to `+5.8` pp over best baseline on every cohort |
| **5′ TSS & 3′ TES Precision (±50 bp)** | ENCODE CAGE/PRO-cap & PolyASite 2.0 | Up to `69.2%` TSS, `69.1%` TES | `1.6×–4.3×` lower mean 3′ readthrough drag across baselines (`15.0%` vs. `24.4%–64.7%` across 10 human cohorts) |
| **Rare 1-of-5 Cell-Type Isoforms** | 12-sample heterogeneous panel (5 PacBio-matched lines) | `2,467` Joint / `2,547` RNA-only PacBio isoforms recalled | `+76%–86%` higher recall than `StringTie3` (`1,366–1,398`) |
| **De novo lncRNA Assembly** | 11 / 11 GENCODE cohorts won | `9.67%` mean human lncRNA F1; `29.3%` single-exon precision | `1.67×` lncRNA F1 and `2.52×` single-exon precision vs. `StringTie3` (`5.79%`, `11.7%`) |
| **Genome-Wide Nascent TUs** | 4 / 4 cohorts won | `70.0%` (HCT116), `67.9%` (Val), `62.2%` (A549), `43.9%` (GM12878) F1 | Outperforms `HOMER` (`35.3%–45.1%`) and `groHMM` (`0.6%–8.9%`) on all 4 |
| **Runtime & Determinism** | 16 threads | `30–158 s` (chr-subset / 12-sample panel); `51–259 s` (full genome) | Bit-identical GTF and TSV outputs across `-t 1` and `-t N` |

<p align="center">
  <img src="bench/reports/fig_summary_cross_cohort.png" alt="Confluence Cross-Cohort Benchmark Summary" width="100%" />
</p>

<details>
<summary><strong>lncRNA Assembly Benchmark (11 GENCODE cohorts + canonical landmark transcripts)</strong></summary>

<br />

Confluence recovers full-length spliced and single-exon lncRNAs—including *MALAT1* (7.4 kb), *NORAD* (5.3 kb), *NEAT1_2* (22.3 kb exonic), and *XIST* (17.2–19.0 kb exonic)—while maintaining `2.52×` higher single-exon precision than `StringTie3` across 10 human cohorts:

<p align="center">
  <img src="bench/reports/fig_lncrna_benchmark.png" alt="Confluence lncRNA Assembly Benchmark" width="100%" />
</p>

</details>

---

## Installation

### Pure Cargo (Linux, macOS, x86_64 & ARM64)

Confluence requires **Rust `>= 1.91`** and builds with zero external runtime dependencies (runtime AVX-512F/AVX2 acceleration on `x86_64` with automatic scalar fallback on ARM64 / Apple Silicon):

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
> - **Alignments (`--rna`, `--nascent`):** BAM/CRAM inputs must be **coordinate-sorted** (Confluence fails fast otherwise); `.bai`/`.crai` index files are **not** required. CRAM files using external references require `-f genome.fa`.
> - **Reference FASTA (`-f`):** Must be an **uncompressed** FASTA paired with `<FILE>.fai` (`samtools faidx`). Recommended for 3′ poly(A)/A-tract cleavage priors, canonical splice-dinucleotide priors, and automatic strand recovery on STAR BAMs lacking `XS` tags.
> - **Guides (`-G`) & nascent tracks:** `-G` accepts `.gtf` or `.gtf.gz`; `--nascent` accepts BAM/CRAM (repeatable, comma-separated, or `@filelist.txt`) or `<plus>,<minus>` BigWig (`.bw`/`.bigwig`) and bedGraph (`.bedgraph`/`.bg`/`.bedgraph.gz`/`.bg.gz`) pairs.
> - **Memory & temp disk:** Full mammalian genomes typically use 6–16 GiB peak RSS; tile sketches exceeding 16 GiB spill Zstd-compressed payloads to `$TMPDIR`. Set `CONFLUENCE_PROFILE=1` for detailed per-phase timing on `stderr`.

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

### 3. Standalone Nascent TU Calling

Omit `--rna` to run Confluence as a standalone, self-calibrating genome-wide nascent transcription unit caller on GRO-seq or PRO-seq cohorts:

```bash
./target/release/confluence \
  --nascent proseq_rep1.bam proseq_rep2.bam \
  -f genome.fa \
  -o results/nascent_tus \
  -t 16
```

### 4. Reference-Guided Assembly (`-G`)

Supply a reference annotation GTF (`.gtf` or `.gtf.gz`) to seed known intron chains and exon boundaries while continuing to assemble novel isoforms and suppress unexpressed reference transcripts:

```bash
./target/release/confluence \
  --rna @rna_bams.txt \
  -f genome.fa \
  -G gencode.gtf.gz \
  -o results/cohort_guided \
  -t 16
```

### 5. Diagnostics & Pass-1 Calibration Inspection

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
| `<PREFIX>.gtf` | RNA / Joint | Post-cutoff assembled mature transcripts and exons (`gene_id` `CONF.G*`, `transcript_id` `CONF.G*.*`, `cov`, `FPKM`, `TPM`, `conf`, `samples_active`, optional `alt_tss` / `alt_tes`, guide `reference_id` / `ref_gene_name` / `nascent_tss`, and joint nascent fields `nascent_matched`, `nascent_rate`, `pause_index`, `ttz_end`, `tss_support`) |
| `<PREFIX>.gtf` | Nascent-only | Genome-wide decoded active nascent transcription units (`gene_id` `CONF.NG*`, `transcript_id` `CONF.NG*.*`, `tu_class`, `nascent_rate`, `pause_index`, `conf`, optional `paired_gene_id`) |
| `<PREFIX>.quant.tsv` | RNA / Joint | Columns: `transcript_id`, `gene_id`, `chrom`, `strand`, `num_exons`, `length`, `cov_mean`, `tpm_mean`, `conf`, `samples_active`, followed by `{sample}_tpm` and `{sample}_prob` for every RNA-seq sample |
| `<PREFIX>.quant.tsv` | Nascent-only | Columns: `transcript_id`, `gene_id`, `chrom`, `strand`, `tu_class`, `length`, `nascent_rate_mean`, `conf`, `samples_active`, followed by `{sample}_rate` and `{sample}_prob` for every nascent input |
| `<PREFIX>.nascent.gtf` | Joint | Non-mature active nascent transcription units (`CONF.NG*`; `tu_class` in `divergent_prompt`, `bidirectional_erna`, `unidirectional_erna`, `antisense_tu`, `intergenic_tu`, `nascent_tu`) with ≥50% same-strand mature-gene overlaps filtered out (those are annotated directly on `<PREFIX>.gtf`) |
| `--write-candidates <FILE>` | Optional | All pre-cutoff candidate transcripts in identical GTF2 format plus `delta_mdl` and `#!feat` model feature records |

---

## CLI Reference

| Flag | Arguments | Description |
| :--- | :--- | :--- |
| `--rna` | `<SPEC>...` | RNA-seq `BAM`/`CRAM` path(s); repeatable, comma-separated, or `@filelist.txt` |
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
