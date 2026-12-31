use anyhow::{bail, Context, Result};
use clap::Parser;
use confluence::boundary::{
    apply_long_read_tes_bayes_prior_to_output, decode_nascent_tus, decode_nascent_tus_with_loci,
    partition_and_split_loci_mut, predict_strand_boundaries_with_fine,
};
use confluence::calibrate::{
    build_merged_rna_targets_arc, finalize_cohort_calibration, NascentCalibAccumulator,
    NascentCalibSummary, RnaCalibAccumulator, RnaCalibSummary,
};
use confluence::flow::{
    normalize_cohort_half_lives, refit_post_cutoff_quantification, solve_locus_kinetics,
    solve_nmf_flow,
};
use confluence::graph::{
    build_long_read_splice_graphs, build_tile_group_splice_graphs, fuse_long_reads_into_graphs,
};
use confluence::io::spec::is_bigwig_path;
use confluence::io::{
    build_chrom_registry_with_long, load_guide_gtf, parse_long_specs, parse_nascent_specs,
    parse_rna_specs, AlignmentStream, FastaStore, NascentTrackReader,
};
use confluence::nn::{
    load_calibrated_boundary_net, load_calibrated_boundary_net_for_nascent,
    load_calibrated_boundary_net_for_nascent_frag, load_calibrated_path_scorer_net,
};
use confluence::output::{
    infer_ep_regulatory_links, write_candidates_gtf, write_ep_links_tsv, write_kinetics_tsv,
    write_mature_gtf, write_nascent_gtf, write_nascent_quant_tsv, write_quant_tsv,
    DEFAULT_EP_MAX_DIST_BP,
};
use confluence::score::{populate_locus_path_features, score_candidates, score_nascent_tus};
use confluence::sketch::{
    LongReadCalibAccumulator, LongReadTileBuilder, NascentTileBuilder, RnaTileBuilder, SketchStore,
};
use confluence::types::{
    CandidateTranscript, ChromRegistry, CohortCalibration, EdgeKind, GuideTranscript,
    LongReadCalibration, LongReadInputSpec, LongReadTileSketch, NascentCalibration,
    NascentInputKind, NascentInputSpec, NascentPolarity, NascentResolution, NascentTu,
    RnaCalibration, RnaInputSpec, SpliceGraph, Strand, StrandMode, TILE_SIZE,
};
use rayon::prelude::*;
use smallvec::SmallVec;
use std::collections::HashMap;
use std::ffi::OsString;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Parameter-free, scalable, multi-sample & nascent-native transcriptome assembler.
#[derive(Parser, Debug)]
#[command(
    name = "confluence",
    version,
    arg_required_else_help = true,
    about = "Parameter-free, scalable, multi-sample & nascent-native transcriptome assembler"
)]
struct Cli {
    /// RNA-seq BAM/CRAM path(s); repeatable, comma-separated, or @filelist.txt
    #[arg(long = "rna", value_name = "SPEC", num_args = 1..)]
    rna: Vec<String>,

    /// Long-read RNA-seq (PacBio HiFi/Iso-Seq, ONT cDNA/dRNA) BAM/CRAM path(s); repeatable, comma-separated, or @filelist.txt
    #[arg(long = "long", value_name = "SPEC", num_args = 1..)]
    long_reads: Vec<String>,

    /// Nascent GRO/PRO-seq BAM/CRAM path(s), or <plus>,<minus> BigWig/bedGraph; repeatable or @filelist.txt
    #[arg(long = "nascent", value_name = "SPEC", num_args = 1..)]
    nascent: Vec<String>,

    /// Output prefix (creates parent directories if needed)
    #[arg(
        short = 'o',
        long = "out",
        value_name = "PREFIX",
        required_unless_present = "dump_calib"
    )]
    out: Option<OsString>,

    /// Reference genome FASTA (requires <FILE>.fai)
    #[arg(short = 'f', long = "fasta", value_name = "FILE")]
    fasta: Option<PathBuf>,

    /// Reference annotation GTF (annotation-guided mode)
    #[arg(short = 'G', long = "guide", value_name = "FILE")]
    guide: Option<PathBuf>,

    /// Worker threads (default: available CPU cores)
    #[arg(short = 't', long = "threads", value_name = "N")]
    threads: Option<usize>,

    /// Export all pre-cutoff candidate transcripts as GTF (strictly diagnostic)
    #[arg(long = "write-candidates", value_name = "FILE")]
    write_candidates: Option<PathBuf>,

    /// Run Pass-1 calibration only, write CohortCalibration JSON to <FILE>, and exit 0
    #[arg(long = "dump-calib", value_name = "FILE")]
    dump_calib: Option<PathBuf>,
}

fn main() -> ExitCode {
    configure_allocator_for_low_rss();
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err:#}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn configure_allocator_for_low_rss() {
    extern "C" {
        fn mallopt(param: std::ffi::c_int, value: std::ffi::c_int) -> std::ffi::c_int;
    }
    const M_TRIM_THRESHOLD: std::ffi::c_int = -1;
    const M_MMAP_THRESHOLD: std::ffi::c_int = -3;
    const M_ARENA_MAX: std::ffi::c_int = -8;
    // SAFETY: Standard glibc mallopt calls invoked once at process startup before spawning threads.
    unsafe {
        let _ = mallopt(M_ARENA_MAX, 4);
        // Only direct large >=4 MiB allocations (TileGroups, BoundaryStrandPreds) straight to
        // mmap/munmap so Pass-1/Pass-2 small/medium Vecs stay fast without mmap page-fault churn.
        let _ = mallopt(M_MMAP_THRESHOLD, 4 * 1024 * 1024);
        let _ = mallopt(M_TRIM_THRESHOLD, 1024 * 1024);
    }
}

#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
fn configure_allocator_for_low_rss() {}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
#[inline]
fn trim_allocator_heap() {
    extern "C" {
        fn malloc_trim(pad: usize) -> std::ffi::c_int;
    }
    // SAFETY: Standard thread-safe glibc malloc_trim returning freed arena pages to the OS.
    unsafe {
        let _ = malloc_trim(0);
    }
}

#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
#[inline]
fn trim_allocator_heap() {}

#[derive(Default)]
struct PipelineProfile {
    p1_rna_decomp_ns: AtomicU64,
    p1_rna_calib_ns: AtomicU64,
    p1_rna_sketch_ns: AtomicU64,
    p1_nasc_decomp_ns: AtomicU64,
    p1_nasc_calib_ns: AtomicU64,
    p1_nasc_sketch_ns: AtomicU64,
    p2_load_sketch_ns: AtomicU64,
    p2_boundary_net_ns: AtomicU64,
    p2_gene_split_ns: AtomicU64,
    p2_hsmm_ns: AtomicU64,
    p2_graph_build_ns: AtomicU64,
    p2_flow_solve_ns: AtomicU64,
    p2_scorer_features_ns: AtomicU64,
    p2_n_graphs: AtomicU64,
    p2_n_cands: AtomicU64,
    p2_n_tus: AtomicU64,
}

#[derive(Clone)]
struct TileGroupProfile {
    chrom_id: usize,
    start: u32,
    end: u32,
    n_tiles: usize,
    total_ns: u64,
    sketch_ns: u64,
    boundary_ns: u64,
    graph_ns: u64,
    flow_ns: u64,
    scorer_ns: u64,
    n_loci: usize,
    n_cands: usize,
}

struct GroupOutput {
    orig_tg_idx: usize,
    cands: Vec<CandidateTranscript>,
    tus: Vec<NascentTu>,
    tg_prof: TileGroupProfile,
    top_loci: Vec<LocusProfile>,
}

struct LocusResult {
    orig_idx: usize,
    cands: Vec<CandidateTranscript>,
    prof: LocusProfile,
    flow_ns: u64,
    scorer_ns: u64,
}

#[derive(Clone)]
struct LocusProfile {
    chrom_id: usize,
    start: u32,
    end: u32,
    strand: Strand,
    total_ns: u64,
    sketch_ns: u64,
    boundary_ns: u64,
    graph_ns: u64,
    flow_ns: u64,
    scorer_ns: u64,
    n_nodes: usize,
    n_juncs: usize,
}

fn push_top_k<T>(vec: &mut Vec<T>, item: T, k: usize, key: impl Fn(&T) -> u64) {
    vec.push(item);
    vec.sort_by_key(|x| std::cmp::Reverse(key(x)));
    if vec.len() > k {
        vec.truncate(k);
    }
}

#[inline]
fn ns_to_ms(ns: u64) -> f64 {
    ns as f64 / 1_000_000.0
}

fn scale_sampled_ns(sampled_ns: u64, total_items: u64, sampled_items: u64) -> u64 {
    if total_items == 0 || sampled_items == 0 {
        return 0;
    }
    ((sampled_ns as u128 * total_items as u128) / sampled_items as u128) as u64
}

fn run() -> Result<()> {
    let t_pipeline_start = Instant::now();
    let cli = Cli::parse();

    if cli.dump_calib.is_none() {
        let out = cli
            .out
            .as_ref()
            .context("--out prefix is required unless --dump-calib is set")?;
        if out.is_empty() {
            bail!("--out prefix must not be empty");
        }
    } else if let Some(ref dump_path) = cli.dump_calib {
        if dump_path.as_os_str().is_empty() {
            bail!("--dump-calib path must not be empty");
        }
    }

    let effective_threads = match cli.threads {
        Some(n_threads) => {
            if n_threads == 0 {
                bail!("--threads must be >= 1");
            }
            rayon::ThreadPoolBuilder::new()
                .num_threads(n_threads)
                .build_global()
                .context("Failed to initialize worker thread pool")?;
            n_threads
        }
        None => rayon::current_num_threads(),
    };

    let rna_specs = parse_rna_specs(&cli.rna)?;
    let long_specs = parse_long_specs(&cli.long_reads)?;
    let nascent_specs = parse_nascent_specs(&cli.nascent)?;
    if rna_specs.is_empty() && long_specs.is_empty() && nascent_specs.is_empty() {
        bail!("At least one of --rna, --long, or --nascent must be provided");
    }

    let n_rna = rna_specs.len();
    let n_long = long_specs.len();
    let n_nascent = nascent_specs.len();
    let has_transcript_inputs = n_rna > 0 || n_long > 0;

    if let Some(ref guide_path) = cli.guide {
        if !guide_path.exists() {
            bail!("Guide GTF file does not exist: '{}'", guide_path.display());
        }
        if !has_transcript_inputs {
            eprintln!("warning: -G/--guide is ignored in nascent-only mode");
        }
    }
    if cli.dump_calib.is_some() && (cli.out.is_some() || cli.write_candidates.is_some()) {
        eprintln!(
            "warning: --dump-calib exits after Pass-1 calibration; -o/--out and --write-candidates are not written"
        );
    }

    let fasta: Option<Arc<FastaStore>> = match cli.fasta {
        Some(ref fa_path) => Some(Arc::new(FastaStore::open(fa_path)?)),
        None => None,
    };

    let mut chrom_reg =
        build_chrom_registry_with_long(&rna_specs, &long_specs, &nascent_specs, fasta.as_deref())?;
    if let Some(ref fa) = fasta {
        fa.bind_registry(&chrom_reg);
    }

    // Fail fast on malformed guide GTF when transcript assembly mode is active.
    let guides: Vec<GuideTranscript> = match cli.guide {
        Some(ref guide_path) if has_transcript_inputs => load_guide_gtf(guide_path, &chrom_reg)?,
        _ => Vec::new(),
    };

    let init_ns = t_pipeline_start.elapsed().as_nanos() as u64;
    let prof = PipelineProfile::default();

    // -----------------------------------------------------------------------
    // Pass 1: Single-Pass Streaming Calibration + Orientation-Raw Fixed Tiles
    // -----------------------------------------------------------------------
    let t_p1_start = Instant::now();
    let store = Arc::new(
        SketchStore::with_spill_limit(n_rna, n_nascent, 128 * 1024 * 1024)?.with_long_reads(n_long),
    );
    store.register_chrom_lengths(&chrom_reg);

    // Partition nascent specs into bedGraph tracks (which may infer new contigs/lengths
    // when N == 0 and no -f) vs alignment/BigWig inputs (read-only ChromRegistry).
    let mut bedgraph_indices: Vec<usize> = Vec::new();
    let mut parallel_nasc_indices: Vec<usize> = Vec::new();
    for (m, spec) in nascent_specs.iter().enumerate() {
        if is_bedgraph_nascent(&spec.kind) {
            bedgraph_indices.push(m);
        } else {
            parallel_nasc_indices.push(m);
        }
    }

    let defer_nasc_targets = n_rna > 0;
    let mut nasc_accums: Vec<Option<NascentCalibAccumulator>> =
        (0..n_nascent).map(|_| None).collect();

    // Stream bedGraph tracks sequentially first so ChromRegistry updates
    // (contig IDs and max(end) lengths) are 100% deterministic.
    let empty_rna_summaries: Vec<RnaCalibSummary> = Vec::new();
    let t_p1_nasc_bg_start = Instant::now();
    for m in bedgraph_indices {
        let accum = stream_nascent_sample_mut(
            m,
            &nascent_specs[m],
            &mut chrom_reg,
            fasta.as_deref(),
            &store,
            &empty_rna_summaries,
            defer_nasc_targets,
            1,
            &prof,
        )?;
        nasc_accums[m] = Some(accum);
    }
    let bedgraph_wall_ns = t_p1_nasc_bg_start.elapsed().as_nanos() as u64;

    #[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd)]
    enum Pass1TaskKind {
        Rna = 0,
        LongRead = 1,
        Nascent = 2,
    }

    struct Pass1Task {
        kind: Pass1TaskKind,
        idx: usize,
        file_bytes: u64,
    }

    let mut par_tasks: Vec<Pass1Task> =
        Vec::with_capacity(n_rna + n_long + parallel_nasc_indices.len());
    for (s, spec) in rna_specs.iter().enumerate() {
        let file_bytes = std::fs::metadata(&spec.path).map(|m| m.len()).unwrap_or(0);
        par_tasks.push(Pass1Task {
            kind: Pass1TaskKind::Rna,
            idx: s,
            file_bytes,
        });
    }
    for (l_idx, spec) in long_specs.iter().enumerate() {
        let file_bytes = std::fs::metadata(&spec.path).map(|m| m.len()).unwrap_or(0);
        par_tasks.push(Pass1Task {
            kind: Pass1TaskKind::LongRead,
            idx: l_idx,
            file_bytes,
        });
    }
    for &m in &parallel_nasc_indices {
        let file_bytes = match &nascent_specs[m].kind {
            NascentInputKind::Bam(p) | NascentInputKind::Cram(p) => {
                std::fs::metadata(p).map(|md| md.len()).unwrap_or(0)
            }
            NascentInputKind::PairedTracks { plus, minus } => {
                std::fs::metadata(plus).map(|md| md.len()).unwrap_or(0)
                    + std::fs::metadata(minus).map(|md| md.len()).unwrap_or(0)
            }
        };
        par_tasks.push(Pass1Task {
            kind: Pass1TaskKind::Nascent,
            idx: m,
            file_bytes,
        });
    }

    // Largest-file-first ordering eliminates tail stragglers on heterogeneous multi-BAM cohorts.
    par_tasks.sort_unstable_by(|a, b| {
        b.file_bytes
            .cmp(&a.file_bytes)
            .then_with(|| a.kind.cmp(&b.kind))
            .then_with(|| a.idx.cmp(&b.idx))
    });

    let total_p1_bytes: u64 = par_tasks.iter().map(|t| t.file_bytes.max(1)).sum();
    let n_par_tasks = par_tasks.len();
    let rna_slots: Vec<Mutex<Option<RnaCalibSummary>>> =
        (0..n_rna).map(|_| Mutex::new(None)).collect();
    let long_slots: Vec<Mutex<Option<LongReadCalibration>>> =
        (0..n_long).map(|_| Mutex::new(None)).collect();
    let nasc_slots: Vec<Mutex<Option<NascentCalibAccumulator>>> =
        (0..n_nascent).map(|_| Mutex::new(None)).collect();

    let t_p1_par_start = Instant::now();
    let next_task = std::sync::atomic::AtomicUsize::new(0);
    // Bound simultaneous open BAM streams and total BGZF OS threads to <= effective_threads
    // so multi-sample cohorts (e.g. N=12) avoid allocator/buffer bloat and core oversubscription.
    let max_workers = n_par_tasks.min(6).min(effective_threads.max(1));
    if max_workers > 0 {
        let fasta_ref = fasta.as_deref();
        let spare_threads = effective_threads.saturating_sub(max_workers);
        let par_worker_res: Vec<Result<()>> = (0..max_workers)
            .into_par_iter()
            .map(|_| {
                loop {
                    let tid = next_task.fetch_add(1, Ordering::Relaxed);
                    if tid >= n_par_tasks {
                        break;
                    }
                    let task = &par_tasks[tid];
                    let bgzf_workers = if effective_threads <= 1 {
                        1
                    } else if n_par_tasks == 1 {
                        (effective_threads - 1).clamp(1, 8)
                    } else if n_par_tasks == 2 {
                        let share = (task.file_bytes as f64) / (total_p1_bytes.max(1) as f64);
                        ((effective_threads as f64 * share).round() as usize)
                            .saturating_sub(1)
                            .clamp(1, 8)
                    } else if task.file_bytes >= 8 * 1024 * 1024 {
                        let share = (task.file_bytes as f64) / (total_p1_bytes.max(1) as f64);
                        let prop =
                            ((effective_threads as f64 * share).round() as usize).saturating_sub(1);
                        let base = spare_threads / max_workers.max(1);
                        let rem = spare_threads % max_workers.max(1);
                        let extra = if tid < rem { 1 } else { 0 };
                        prop.max(base + extra).clamp(1, 8)
                    } else {
                        1
                    };

                    match task.kind {
                        Pass1TaskKind::Rna => {
                            let s = task.idx;
                            let offload_tiles = false;
                            let summary = stream_rna_sample(
                                s,
                                &rna_specs[s],
                                &chrom_reg,
                                fasta.as_ref(),
                                &store,
                                bgzf_workers,
                                offload_tiles,
                                &prof,
                            )?;
                            *rna_slots[s].lock().unwrap() = Some(summary);
                        }
                        Pass1TaskKind::LongRead => {
                            let l_idx = task.idx;
                            let lc = stream_long_read_sample(
                                l_idx,
                                &long_specs[l_idx],
                                &chrom_reg,
                                fasta_ref,
                                &store,
                                bgzf_workers,
                            )?;
                            *long_slots[l_idx].lock().unwrap() = Some(lc);
                        }
                        Pass1TaskKind::Nascent => {
                            let m = task.idx;
                            let accum = stream_nascent_sample_ro(
                                m,
                                &nascent_specs[m],
                                &chrom_reg,
                                fasta_ref,
                                &store,
                                &empty_rna_summaries,
                                defer_nasc_targets,
                                bgzf_workers,
                                &prof,
                            )?;
                            *nasc_slots[m].lock().unwrap() = Some(accum);
                        }
                    }
                }
                Ok(())
            })
            .collect();
        for r in par_worker_res {
            r?;
        }
    }
    let par_wall_ns = t_p1_par_start.elapsed().as_nanos() as u64;
    let p1_rna_wall_ns = if n_rna > 0 || n_long > 0 {
        par_wall_ns
    } else {
        0
    };
    let p1_nasc_stream_wall_ns = if n_rna == 0 && n_long == 0 {
        par_wall_ns + bedgraph_wall_ns
    } else {
        bedgraph_wall_ns
    };

    let mut rna_summaries: Vec<RnaCalibSummary> = rna_slots
        .into_iter()
        .enumerate()
        .map(|(s, mtx)| {
            mtx.into_inner()
                .unwrap()
                .with_context(|| format!("Missing RNA calibration summary for sample {s}"))
        })
        .collect::<Result<Vec<_>>>()?;
    let long_calibs: Vec<LongReadCalibration> = long_slots
        .into_iter()
        .enumerate()
        .map(|(l_idx, mtx)| {
            mtx.into_inner()
                .unwrap()
                .with_context(|| format!("Missing long-read calibration for sample {l_idx}"))
        })
        .collect::<Result<Vec<_>>>()?;
    for (m, mtx) in nasc_slots.into_iter().enumerate() {
        if let Some(accum) = mtx.into_inner().unwrap() {
            nasc_accums[m] = Some(accum);
        }
    }

    if let Some(ref fa) = fasta {
        fa.bind_registry(&chrom_reg);
    }

    let t_p1_calib_start = Instant::now();
    if defer_nasc_targets && n_nascent > 0 {
        let rna_targets_arc = build_merged_rna_targets_arc(&rna_summaries);
        let targets_slice = rna_targets_arc.as_deref().map(Vec::as_slice);
        nasc_accums
            .par_iter_mut()
            .enumerate()
            .try_for_each(|(m, opt)| -> Result<()> {
                let Some(accum) = opt.as_mut() else {
                    return Ok(());
                };
                accum.set_rna_targets(rna_targets_arc.clone());
                store.for_each_nascent_tile_in_targets(m, targets_slice, |cid, sketch| {
                    accum.observe_finalized_tile_targets_only(cid, sketch, targets_slice);
                })?;
                Ok(())
            })?;
    }

    let mut store = Arc::try_unwrap(store)
        .map_err(|_| anyhow::anyhow!("SketchStore still referenced after Pass 1"))?;
    let mut nasc_summaries: Vec<NascentCalibSummary> = if n_nascent > 0 {
        let accums: Vec<NascentCalibAccumulator> = nasc_accums
            .into_iter()
            .enumerate()
            .map(|(m, opt)| {
                opt.with_context(|| format!("Missing nascent accumulator for sample {m}"))
            })
            .collect::<Result<Vec<_>>>()?;
        accums
            .into_par_iter()
            .map(|accum| {
                let t = Instant::now();
                let res = accum.finalize(&rna_summaries, &chrom_reg);
                prof.p1_nasc_calib_ns
                    .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                res
            })
            .collect()
    } else {
        Vec::new()
    };

    let mut calib =
        finalize_cohort_calibration(&mut rna_summaries, &mut nasc_summaries, &chrom_reg);
    calib.long_reads = long_calibs;
    drop(rna_summaries);
    drop(nasc_summaries);

    if let Some(ref dump_path) = cli.dump_calib {
        if let Some(parent) = dump_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).with_context(|| {
                    format!(
                        "Failed to create parent directory for '{}'",
                        dump_path.display()
                    )
                })?;
            }
        }
        let json = cohort_calibration_to_pretty_json(&calib)?;
        std::fs::write(dump_path, json).with_context(|| {
            format!(
                "Failed to write calibration JSON to '{}'",
                dump_path.display()
            )
        })?;
        return Ok(());
    }

    // For pure long-read mode (`--long` without `--rna`), attach a synthetic pooled sample
    // calibration entry so NMF-Flow, PathScorerNet, and quant writers operate seamlessly.
    if n_rna == 0 && n_long > 0 {
        calib.is_pure_long_read = true;
        let total_lr_bp: f64 = calib
            .long_reads
            .iter()
            .map(|lc| (lc.read_count as f64) * (lc.median_read_len.max(1.0) as f64))
            .sum::<f64>()
            .max(1.0);
        let pooled_name = if n_long == 1 {
            long_specs[0].sample_name.clone()
        } else {
            "long_reads_pooled".to_string()
        };
        calib.rna.push(RnaCalibration {
            sample_name: pooled_name,
            strand_mode: StrandMode::Rf,
            is_paired_end: false,
            insert_median: 200.0,
            insert_mad: 50.0,
            insert_p99: 400.0,
            mu_bg: 0.01,
            alpha_bg: 0.25,
            pre_mrna_ratio: 0.02,
            norm_factor: 1.0,
            mapped_bp: total_lr_bp,
            ..Default::default()
        });
        if n_nascent > 0 {
            let mut aff = confluence::types::SampleAffinityMatrix::new(1, n_nascent);
            for m in 0..n_nascent {
                aff.matched[0][m] = true;
                aff.affinity[0][m] = 1.0;
                aff.beta_nasc[0][m] = 0.05;
            }
            calib.affinity = aff;
        }
    }

    let p1_calib_wall_ns = t_p1_calib_start.elapsed().as_nanos() as u64;
    prof.p1_nasc_calib_ns
        .fetch_add(p1_calib_wall_ns, Ordering::Relaxed);

    // -----------------------------------------------------------------------
    // Pass 2: Parallel BoundaryNet, SpliceGraph, NMF-Flow & Path Feature Extraction
    // -----------------------------------------------------------------------
    let t_p1_merge_start = Instant::now();
    store.register_chrom_lengths(&chrom_reg);
    let boundary_net = if has_transcript_inputs {
        load_calibrated_boundary_net().context("Failed to load calibrated BoundaryNet weights")?
    } else if calib.nascent.len() >= 2 {
        load_calibrated_boundary_net_for_nascent()
            .context("Failed to load calibrated nascent BoundaryNet weights")?
    } else {
        load_calibrated_boundary_net_for_nascent_frag()
            .context("Failed to load calibrated N=1 nascent BoundaryNet weights")?
    };
    let path_scorer_net = if has_transcript_inputs {
        Some(
            load_calibrated_path_scorer_net()
                .context("Failed to load calibrated PathScorerNet weights")?,
        )
    } else {
        None
    };

    let mut guides_by_chrom: HashMap<usize, Vec<GuideTranscript>> = HashMap::new();
    for g in guides {
        guides_by_chrom.entry(g.chrom_id).or_default().push(g);
    }

    let tile_groups = store.build_tile_groups(&chrom_reg);
    let mem_p1_pre_spill = read_proc_mem_kb();
    const PASS1_SPILL_BUDGET_BYTES: usize = 64 * 1024 * 1024;
    store.flush_spill_to_budget(PASS1_SPILL_BUDGET_BYTES)?;
    trim_allocator_heap();
    let mem_p1_post_spill = read_proc_mem_kb();
    let p1_merge_spill_wall_ns = t_p1_merge_start.elapsed().as_nanos() as u64;
    let p1_wall_ns = t_p1_start.elapsed().as_nanos() as u64;

    let n_tile_groups = tile_groups.len();
    let mut scheduled_groups: Vec<(usize, usize, Vec<u32>, u32, usize)> = tile_groups
        .into_iter()
        .enumerate()
        .map(|(orig_tg_idx, (chrom_id, tile_indices))| {
            let span = tile_group_span(&chrom_reg, chrom_id, &tile_indices);
            let work = store.tile_group_work_weight(chrom_id, &tile_indices);
            (orig_tg_idx, chrom_id, tile_indices, span, work)
        })
        .collect();
    // Heaviest-first scheduling prevents tail-latency stragglers on dense mega tile groups.
    scheduled_groups.sort_by(|a, b| {
        b.4.cmp(&a.4)
            .then_with(|| b.3.cmp(&a.3))
            .then_with(|| b.2.len().cmp(&a.2.len()))
            .then_with(|| a.0.cmp(&b.0))
    });

    let pass2_threads = effective_threads.max(1);
    let pass2_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(pass2_threads)
        .build()
        .context("Failed to initialize Pass-2 worker thread pool")?;

    let n_sched = scheduled_groups.len();
    let max_active_tgs = if pass2_threads <= 1 || n_sched == 0 {
        n_sched
    } else if !has_transcript_inputs {
        // Nascent-only TileGroups are compact (~20-30 MB); allow 8 concurrent groups so HSMM
        // and coarse BoundaryNet saturate all worker threads while staying >2x below v1 RSS.
        8.min(n_sched).min(pass2_threads)
    } else if n_rna + n_nascent >= 8 {
        3.min(n_sched).min(pass2_threads)
    } else {
        4.min(n_sched).min(pass2_threads)
    };
    // Decouple outer flow-solving concurrency from active materialized TileGroup RAM:
    // workers release their TileGroup permit immediately after `drop(tg)` so straggler
    // `solve_nmf_flow` loci never block the remaining CPU threads from starting the next group.
    // Waiting workers call `rayon::yield_now()` to steal work globally from active groups.
    let outer_tg_workers = if pass2_threads <= 1 || n_sched == 0 || !has_transcript_inputs {
        max_active_tgs
    } else {
        (max_active_tgs * 2).min(8).min(n_sched).min(pass2_threads)
    };

    struct TgPermit<'a>(&'a std::sync::atomic::AtomicUsize);
    impl Drop for TgPermit<'_> {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::Release);
        }
    }

    let t_p2_start = Instant::now();
    let next_tg = std::sync::atomic::AtomicUsize::new(0);
    let active_tgs = std::sync::atomic::AtomicUsize::new(0);
    let mut group_outputs: Vec<GroupOutput> = if outer_tg_workers == 0 {
        Vec::new()
    } else {
        let nested_res: Vec<Vec<GroupOutput>> = pass2_pool.install(|| {
            (0..outer_tg_workers)
                .into_par_iter()
                .map(|_| -> Result<Vec<GroupOutput>> {
                    let mut local_out = Vec::new();
                    loop {
                        let s_idx = next_tg.fetch_add(1, Ordering::Relaxed);
                        if s_idx >= n_sched {
                            break;
                        }
                        let tg_permit = loop {
                            let cur = active_tgs.load(Ordering::Acquire);
                            if cur < max_active_tgs {
                                if active_tgs
                                    .compare_exchange_weak(
                                        cur,
                                        cur + 1,
                                        Ordering::AcqRel,
                                        Ordering::Relaxed,
                                    )
                                    .is_ok()
                                {
                                    break TgPermit(&active_tgs);
                                }
                            } else if rayon::yield_now() != Some(rayon::Yield::Executed) {
                                std::thread::sleep(std::time::Duration::from_micros(50));
                            }
                        };
                        let (orig_tg_idx, chrom_id, tile_indices, _span, _work) =
                            &scheduled_groups[s_idx];
                        let t_mat = Instant::now();
                        let tg = store.take_and_materialize_tile_group(
                            *chrom_id,
                            tile_indices,
                            &calib,
                        )?;
                        let tg_sketch_ns = t_mat.elapsed().as_nanos() as u64;
                        prof.p2_load_sketch_ns
                            .fetch_add(tg_sketch_ns, Ordering::Relaxed);

                        let tg_start = tg.start;
                        let tg_end = tg.end;
                        let n_tiles = tile_indices.len();

                        let ((plus, plus_ns), (minus, minus_ns)) = rayon::join(
                            || {
                                let t = Instant::now();
                                let res = predict_strand_boundaries_with_fine(
                                    &tg,
                                    Strand::Plus,
                                    &calib,
                                    &boundary_net,
                                    fasta.as_deref(),
                                    has_transcript_inputs,
                                );
                                (res, t.elapsed().as_nanos() as u64)
                            },
                            || {
                                let t = Instant::now();
                                let res = predict_strand_boundaries_with_fine(
                                    &tg,
                                    Strand::Minus,
                                    &calib,
                                    &boundary_net,
                                    fasta.as_deref(),
                                    has_transcript_inputs,
                                );
                                (res, t.elapsed().as_nanos() as u64)
                            },
                        );
                        let mut boundary_out = confluence::types::BoundaryOutput {
                            plus,
                            minus,
                            nascent_tus: Vec::new(),
                            split_points_plus: Vec::new(),
                            split_points_minus: Vec::new(),
                        };
                        let tg_bnet_ns = plus_ns + minus_ns;
                        prof.p2_boundary_net_ns
                            .fetch_add(tg_bnet_ns, Ordering::Relaxed);

                        if has_transcript_inputs {
                            let (tg_split_ns, tg_hsmm_ns, graphs) = if n_rna > 0 {
                                let t_split = Instant::now();
                                let loci =
                                    partition_and_split_loci_mut(&tg, &calib, &mut boundary_out);
                                let split_ns = t_split.elapsed().as_nanos() as u64;
                                prof.p2_gene_split_ns.fetch_add(split_ns, Ordering::Relaxed);

                                let hsmm_ns = if n_nascent > 0 {
                                    let t_h = Instant::now();
                                    boundary_out.nascent_tus = decode_nascent_tus_with_loci(
                                        &tg,
                                        &calib,
                                        &boundary_out,
                                        &loci,
                                    );
                                    let ns = t_h.elapsed().as_nanos() as u64;
                                    prof.p2_hsmm_ns.fetch_add(ns, Ordering::Relaxed);
                                    ns
                                } else {
                                    0
                                };
                                drop(loci);

                                if n_long > 0 {
                                    apply_long_read_tes_bayes_prior_to_output(
                                        &tg,
                                        &calib,
                                        fasta.as_deref(),
                                        &mut boundary_out,
                                    );
                                }

                                let local_guides = guides_by_chrom
                                    .get(chrom_id)
                                    .map(|v| v.as_slice())
                                    .unwrap_or(&[]);

                                let t_gr = Instant::now();
                                let mut g_list = build_tile_group_splice_graphs(
                                    &tg,
                                    &boundary_out,
                                    local_guides,
                                    &calib,
                                    fasta.as_deref(),
                                );
                                if n_long > 0 {
                                    fuse_long_reads_into_graphs(
                                        &mut g_list,
                                        &tg,
                                        &calib,
                                        fasta.as_deref(),
                                        *chrom_id,
                                    );
                                    g_list.retain(|g| !g.edges.is_empty());
                                }
                                let gr_ns = t_gr.elapsed().as_nanos() as u64;
                                prof.p2_graph_build_ns.fetch_add(gr_ns, Ordering::Relaxed);
                                (split_ns, hsmm_ns, (g_list, gr_ns))
                            } else {
                                let hsmm_ns = if n_nascent > 0 {
                                    let t_h = Instant::now();
                                    boundary_out.nascent_tus =
                                        decode_nascent_tus(&tg, &calib, &boundary_out);
                                    let ns = t_h.elapsed().as_nanos() as u64;
                                    prof.p2_hsmm_ns.fetch_add(ns, Ordering::Relaxed);
                                    ns
                                } else {
                                    0
                                };
                                let local_guides = guides_by_chrom
                                    .get(chrom_id)
                                    .map(|v| v.as_slice())
                                    .unwrap_or(&[]);
                                let t_gr = Instant::now();
                                let g_list = build_long_read_splice_graphs(
                                    &tg,
                                    local_guides,
                                    &calib,
                                    fasta.as_deref(),
                                );
                                let gr_ns = t_gr.elapsed().as_nanos() as u64;
                                prof.p2_graph_build_ns.fetch_add(gr_ns, Ordering::Relaxed);
                                (0u64, hsmm_ns, (g_list, gr_ns))
                            };
                            let (graphs, tg_graph_ns) = graphs;

                            // For multi-sample standalone `--long` (`n_rna == 0 && n_long > 1`),
                            // capture compact per-sample long-read chain support per locus before
                            // releasing `tg` so locus-depth calibration preserves 1-of-N isoforms.
                            let per_graph_lr_chains: Vec<Vec<PureLrSampleChain>> =
                                if n_rna == 0 && n_long > 1 && !graphs.is_empty() {
                                    extract_pure_lr_sample_chains(&graphs, &tg.long_read_samples)
                                } else {
                                    Vec::new()
                                };

                            let nascent_tus = std::mem::take(&mut boundary_out.nascent_tus);
                            drop(boundary_out);
                            drop(tg);
                            if n_tiles >= 2 {
                                trim_allocator_heap();
                            }
                            drop(tg_permit);

                            let n_loci = graphs.len();
                            let sum_loci_bp: u64 = graphs
                                .iter()
                                .map(|g| g.end.saturating_sub(g.start).max(1) as u64)
                                .sum::<u64>()
                                .max(1);

                            let mut cands = Vec::new();
                            let mut tg_flow_ns: u64 = 0;
                            let mut tg_scorer_ns: u64 = 0;
                            let mut top_loci: Vec<LocusProfile> = Vec::with_capacity(11);

                            let solve_one = |orig_idx: usize,
                                             graph: confluence::types::SpliceGraph,
                                             sample_chains: Vec<PureLrSampleChain>|
                             -> LocusResult {
                                let g_start = graph.start;
                                let g_end = graph.end;
                                let g_strand = graph.strand;
                                let g_nodes = graph.exons.len();
                                let g_juncs = graph
                                    .edges
                                    .iter()
                                    .filter(|e| e.kind == EdgeKind::Splice)
                                    .count();

                                let t_fl = Instant::now();
                                let mut locus_cands = solve_nmf_flow(&graph, &calib);
                                if n_rna == 0
                                    && n_long > 1
                                    && !locus_cands.is_empty()
                                    && !sample_chains.is_empty()
                                {
                                    populate_pure_lr_support_per_sample(
                                        &mut locus_cands,
                                        &sample_chains,
                                        n_long,
                                    );
                                }
                                drop(sample_chains);
                                if n_nascent > 0 && !locus_cands.is_empty() {
                                    solve_locus_kinetics(&graph, &calib, &mut locus_cands);
                                }
                                let fl_ns = t_fl.elapsed().as_nanos() as u64;

                                let sc_ns = if !locus_cands.is_empty() {
                                    let t_sc = Instant::now();
                                    populate_locus_path_features(
                                        &graph,
                                        &mut locus_cands,
                                        &calib,
                                        fasta.as_deref(),
                                    );
                                    t_sc.elapsed().as_nanos() as u64
                                } else {
                                    0
                                };
                                drop(graph);

                                let loc_bp = g_end.saturating_sub(g_start).max(1) as u128;
                                let denom = sum_loci_bp as u128;
                                let sk_share = ((tg_sketch_ns as u128 * loc_bp) / denom) as u64;
                                let bd_share = (((tg_bnet_ns + tg_split_ns + tg_hsmm_ns) as u128
                                    * loc_bp)
                                    / denom) as u64;
                                let gr_share = ((tg_graph_ns as u128 * loc_bp) / denom) as u64;
                                let tot_loc_ns = sk_share + bd_share + gr_share + fl_ns + sc_ns;
                                let loc_prof = LocusProfile {
                                    chrom_id: *chrom_id,
                                    start: g_start,
                                    end: g_end,
                                    strand: g_strand,
                                    total_ns: tot_loc_ns,
                                    sketch_ns: sk_share,
                                    boundary_ns: bd_share,
                                    graph_ns: gr_share,
                                    flow_ns: fl_ns,
                                    scorer_ns: sc_ns,
                                    n_nodes: g_nodes,
                                    n_juncs: g_juncs,
                                };
                                LocusResult {
                                    orig_idx,
                                    cands: locus_cands,
                                    prof: loc_prof,
                                    flow_ns: fl_ns,
                                    scorer_ns: sc_ns,
                                }
                            };

                            let mut per_graph_lr_chains = per_graph_lr_chains;
                            if per_graph_lr_chains.len() < n_loci {
                                per_graph_lr_chains.resize_with(n_loci, Vec::new);
                            }

                            if n_loci > 1 {
                                let mut indexed_graphs: Vec<(
                                    usize,
                                    confluence::types::SpliceGraph,
                                    Vec<PureLrSampleChain>,
                                )> = graphs
                                    .into_iter()
                                    .zip(per_graph_lr_chains)
                                    .enumerate()
                                    .map(|(orig_idx, (g, sc))| (orig_idx, g, sc))
                                    .collect();
                                // Complex multi-junction loci first for nested work-stealing across pass2_pool.
                                indexed_graphs.sort_by(|a, b| {
                                    let ca = a.1.exons.len() + 2 * a.1.edges.len();
                                    let cb = b.1.exons.len() + 2 * b.1.edges.len();
                                    let la = a.1.end.saturating_sub(a.1.start);
                                    let lb = b.1.end.saturating_sub(b.1.start);
                                    cb.cmp(&ca)
                                        .then_with(|| lb.cmp(&la))
                                        .then_with(|| a.0.cmp(&b.0))
                                });

                                let mut locus_results: Vec<LocusResult> = indexed_graphs
                                    .into_par_iter()
                                    .map(|(orig_idx, graph, sc)| solve_one(orig_idx, graph, sc))
                                    .collect();

                                // Restore exact canonical locus order for bit-for-bit determinism.
                                locus_results.sort_unstable_by_key(|r| r.orig_idx);
                                for r in locus_results {
                                    tg_flow_ns += r.flow_ns;
                                    tg_scorer_ns += r.scorer_ns;
                                    if !r.cands.is_empty() {
                                        cands.extend(r.cands);
                                    }
                                    push_top_k(&mut top_loci, r.prof, 10, |l| l.total_ns);
                                }
                            } else {
                                for (orig_idx, (graph, sc)) in
                                    graphs.into_iter().zip(per_graph_lr_chains).enumerate()
                                {
                                    let r = solve_one(orig_idx, graph, sc);
                                    tg_flow_ns += r.flow_ns;
                                    tg_scorer_ns += r.scorer_ns;
                                    if !r.cands.is_empty() {
                                        cands.extend(r.cands);
                                    }
                                    push_top_k(&mut top_loci, r.prof, 10, |l| l.total_ns);
                                }
                            }

                            prof.p2_flow_solve_ns
                                .fetch_add(tg_flow_ns, Ordering::Relaxed);
                            prof.p2_scorer_features_ns
                                .fetch_add(tg_scorer_ns, Ordering::Relaxed);
                            prof.p2_n_graphs.fetch_add(n_loci as u64, Ordering::Relaxed);
                            prof.p2_n_cands
                                .fetch_add(cands.len() as u64, Ordering::Relaxed);
                            prof.p2_n_tus
                                .fetch_add(nascent_tus.len() as u64, Ordering::Relaxed);

                            let tg_boundary_ns = tg_bnet_ns + tg_split_ns + tg_hsmm_ns;
                            let tg_prof = TileGroupProfile {
                                chrom_id: *chrom_id,
                                start: tg_start,
                                end: tg_end,
                                n_tiles,
                                total_ns: tg_sketch_ns
                                    + tg_boundary_ns
                                    + tg_graph_ns
                                    + tg_flow_ns
                                    + tg_scorer_ns,
                                sketch_ns: tg_sketch_ns,
                                boundary_ns: tg_boundary_ns,
                                graph_ns: tg_graph_ns,
                                flow_ns: tg_flow_ns,
                                scorer_ns: tg_scorer_ns,
                                n_loci,
                                n_cands: cands.len(),
                            };

                            local_out.push(GroupOutput {
                                orig_tg_idx: *orig_tg_idx,
                                cands,
                                tus: nascent_tus,
                                tg_prof,
                                top_loci,
                            });
                        } else {
                            let t_h = Instant::now();
                            let tus = decode_nascent_tus(&tg, &calib, &boundary_out);
                            let tg_hsmm_ns = t_h.elapsed().as_nanos() as u64;
                            prof.p2_hsmm_ns.fetch_add(tg_hsmm_ns, Ordering::Relaxed);
                            prof.p2_n_tus.fetch_add(tus.len() as u64, Ordering::Relaxed);
                            drop(boundary_out);
                            drop(tg);
                            if n_tiles >= 2 {
                                trim_allocator_heap();
                            }
                            drop(tg_permit);

                            let tg_boundary_ns = tg_bnet_ns + tg_hsmm_ns;
                            let tg_prof = TileGroupProfile {
                                chrom_id: *chrom_id,
                                start: tg_start,
                                end: tg_end,
                                n_tiles,
                                total_ns: tg_sketch_ns + tg_boundary_ns,
                                sketch_ns: tg_sketch_ns,
                                boundary_ns: tg_boundary_ns,
                                graph_ns: 0,
                                flow_ns: 0,
                                scorer_ns: 0,
                                n_loci: 0,
                                n_cands: 0,
                            };
                            local_out.push(GroupOutput {
                                orig_tg_idx: *orig_tg_idx,
                                cands: Vec::new(),
                                tus,
                                tg_prof,
                                top_loci: Vec::new(),
                            });
                        }
                    }
                    Ok(local_out)
                })
                .collect::<Result<Vec<_>>>()
        })?;
        nested_res.into_iter().flatten().collect()
    };
    let p2_wall_ns = t_p2_start.elapsed().as_nanos() as u64;
    let mem_p2_done = read_proc_mem_kb();

    drop(pass2_pool);
    drop(scheduled_groups);
    drop(store);
    drop(guides_by_chrom);
    drop(boundary_net);
    drop(fasta);

    // Restore deterministic TileGroup order before merging into global vectors so
    // cohort TPM sums and scoring are bit-for-bit identical across -t 1 and -t 16.
    group_outputs.sort_unstable_by_key(|g| g.orig_tg_idx);

    let mut all_candidates: Vec<CandidateTranscript> = Vec::new();
    let mut all_nascent_tus: Vec<NascentTu> = Vec::new();
    let mut top_tile_groups: Vec<TileGroupProfile> = Vec::with_capacity(11);
    let mut top_loci: Vec<LocusProfile> = Vec::with_capacity(11);
    for g in group_outputs {
        all_candidates.extend(g.cands);
        all_nascent_tus.extend(g.tus);
        push_top_k(&mut top_tile_groups, g.tg_prof, 10, |p| p.total_ns);
        for lp in g.top_loci {
            push_top_k(&mut top_loci, lp, 10, |l| l.total_ns);
        }
    }

    // -----------------------------------------------------------------------
    // Global Cohort Scoring & Deterministic Output Emission
    // -----------------------------------------------------------------------
    let t_p3_start = Instant::now();
    let out_prefix = cli
        .out
        .as_ref()
        .context("--out prefix is required unless --dump-calib is set")?;
    let out_gtf = append_prefix_suffix(out_prefix, ".gtf");
    let out_quant = append_prefix_suffix(out_prefix, ".quant.tsv");
    let out_nascent_gtf = append_prefix_suffix(out_prefix, ".nascent.gtf");
    let out_kinetics_tsv = append_prefix_suffix(out_prefix, ".kinetics.tsv");
    let out_ep_links_tsv = append_prefix_suffix(out_prefix, ".ep_links.tsv");

    let (p3_scorer_wall_ns, p3_output_wall_ns) = if has_transcript_inputs {
        let t_sc = Instant::now();
        let has_nascent = n_nascent > 0;
        if has_nascent {
            confluence::flow::normalize_candidate_half_lives(&mut all_candidates);
        }
        let scorer_net = path_scorer_net.as_ref().unwrap();
        let mut scored = score_candidates(all_candidates, scorer_net, &calib);
        drop(path_scorer_net);
        refit_post_cutoff_quantification(&mut scored, &calib);
        if has_nascent {
            normalize_cohort_half_lives(&mut scored);
        }
        drop(calib);
        let scored_tus = if has_nascent {
            Some(score_nascent_tus(all_nascent_tus, &scored))
        } else {
            None
        };
        let ep_links = scored_tus
            .as_ref()
            .map(|stus| infer_ep_regulatory_links(stus, &scored, DEFAULT_EP_MAX_DIST_BP));
        let sc_ns = t_sc.elapsed().as_nanos() as u64;

        let t_wr = Instant::now();
        let sample_names: Vec<String> = if n_rna > 0 {
            rna_specs.iter().map(|s| s.sample_name.clone()).collect()
        } else if n_long == 1 {
            vec![long_specs[0].sample_name.clone()]
        } else {
            vec!["long_reads_pooled".to_string()]
        };
        let cand_path_opt = cli.write_candidates.as_deref();
        let nascent_names: Vec<String> = if scored_tus.is_some() {
            nascent_specs
                .iter()
                .map(|s| s.sample_name.clone())
                .collect()
        } else {
            Vec::new()
        };
        let ((r_gtf, r_quant, r_cand), (r_nascent, r_kin, r_ep)) = rayon::join(
            || {
                let (rg, (rq, rc)) = rayon::join(
                    || write_mature_gtf(&out_gtf, &scored, &chrom_reg, has_nascent),
                    || {
                        rayon::join(
                            || write_quant_tsv(&out_quant, &scored, &chrom_reg, &sample_names),
                            || match cand_path_opt {
                                Some(cand_path) => write_candidates_gtf(
                                    cand_path,
                                    &scored,
                                    &chrom_reg,
                                    has_nascent,
                                ),
                                None => Ok(()),
                            },
                        )
                    },
                );
                (rg, rq, rc)
            },
            || match (&scored_tus, &ep_links) {
                (Some(stus), links_opt) => {
                    let (rn, (rk, re)) = rayon::join(
                        || write_nascent_gtf(&out_nascent_gtf, stus, &chrom_reg),
                        || {
                            rayon::join(
                                || {
                                    write_kinetics_tsv(
                                        &out_kinetics_tsv,
                                        &scored,
                                        &chrom_reg,
                                        &sample_names,
                                        &nascent_names,
                                    )
                                },
                                || match links_opt {
                                    Some(links) => {
                                        write_ep_links_tsv(&out_ep_links_tsv, links, &chrom_reg)
                                    }
                                    None => Ok(()),
                                },
                            )
                        },
                    );
                    (rn, rk, re)
                }
                (None, _) => (Ok(()), Ok(()), Ok(())),
            },
        );
        r_gtf?;
        r_quant?;
        r_cand?;
        r_nascent?;
        r_kin?;
        r_ep?;
        let wr_ns = t_wr.elapsed().as_nanos() as u64;
        (sc_ns, wr_ns)
    } else {
        let t_sc = Instant::now();
        let scored_tus = score_nascent_tus(all_nascent_tus, &[]);
        let sc_ns = t_sc.elapsed().as_nanos() as u64;

        let t_wr = Instant::now();
        let nascent_names: Vec<String> = nascent_specs
            .iter()
            .map(|s| s.sample_name.clone())
            .collect();
        let cand_path_opt = cli.write_candidates.as_deref();
        let (r_gtf, (r_quant, r_cand)) = rayon::join(
            || write_nascent_gtf(&out_gtf, &scored_tus, &chrom_reg),
            || {
                rayon::join(
                    || write_nascent_quant_tsv(&out_quant, &scored_tus, &chrom_reg, &nascent_names),
                    || match cand_path_opt {
                        Some(cand_path) => write_candidates_gtf(cand_path, &[], &chrom_reg, true),
                        None => Ok(()),
                    },
                )
            },
        );
        r_gtf?;
        r_quant?;
        r_cand?;
        let wr_ns = t_wr.elapsed().as_nanos() as u64;
        (sc_ns, wr_ns)
    };
    let p3_wall_ns = t_p3_start.elapsed().as_nanos() as u64;
    let total_wall_ns = t_pipeline_start.elapsed().as_nanos() as u64;
    let mem_p3_done = read_proc_mem_kb();

    print_pipeline_profile(
        effective_threads,
        pass2_threads,
        n_rna,
        n_nascent,
        n_tile_groups,
        &chrom_reg,
        &prof,
        init_ns,
        p1_wall_ns,
        p1_rna_wall_ns,
        p1_nasc_stream_wall_ns,
        p1_calib_wall_ns,
        p1_merge_spill_wall_ns,
        p2_wall_ns,
        p3_wall_ns,
        p3_scorer_wall_ns,
        p3_output_wall_ns,
        total_wall_ns,
        [
            mem_p1_pre_spill,
            mem_p1_post_spill,
            mem_p2_done,
            mem_p3_done,
        ],
        &top_tile_groups,
        &top_loci,
    );

    Ok(())
}

const PURE_LR_SAMPLE_CHAIN_SNAP_TOL_BP: u32 = 15;

struct PureLrSampleChain {
    sample_idx: usize,
    start: u32,
    end: u32,
    strand: Strand,
    introns: SmallVec<[(u32, u32); 6]>,
    support: f32,
}

fn extract_pure_lr_sample_chains(
    graphs: &[SpliceGraph],
    lr_samples: &[LongReadTileSketch],
) -> Vec<Vec<PureLrSampleChain>> {
    let n_graphs = graphs.len();
    let mut per_graph: Vec<Vec<PureLrSampleChain>> = (0..n_graphs).map(|_| Vec::new()).collect();
    if n_graphs == 0 || lr_samples.is_empty() {
        return per_graph;
    }

    // Order graph spans by start coordinate with running prefix max_end for O(log G) lookup.
    let mut order: Vec<usize> = (0..n_graphs).collect();
    order.sort_unstable_by_key(|&gi| (graphs[gi].start, graphs[gi].end, gi));
    let mut prefix_max_end: Vec<u32> = Vec::with_capacity(n_graphs);
    let mut cur_max = 0u32;
    for &gi in &order {
        cur_max = cur_max.max(graphs[gi].end);
        prefix_max_end.push(cur_max);
    }

    for (s_idx, sample) in lr_samples.iter().enumerate() {
        for ch in &sample.chains {
            if ch.is_internal_priming_suspect
                || !ch.support.is_finite()
                || ch.support <= 0.0
                || ch.start >= ch.end
            {
                continue;
            }
            // All graphs overlapping [ch.start, ch.end) must have g.start < ch.end.
            let hi = order.partition_point(|&gi| graphs[gi].start < ch.end);
            let mut pos = hi;
            while pos > 0 {
                pos -= 1;
                if prefix_max_end[pos] <= ch.start {
                    break;
                }
                let gi = order[pos];
                let g = &graphs[gi];
                if g.end <= ch.start {
                    continue;
                }
                if g.strand != Strand::Unstranded
                    && ch.strand != Strand::Unstranded
                    && ch.strand != g.strand
                {
                    continue;
                }
                per_graph[gi].push(PureLrSampleChain {
                    sample_idx: s_idx,
                    start: ch.start,
                    end: ch.end,
                    strand: ch.strand,
                    introns: ch.introns.clone(),
                    support: ch.support,
                });
            }
        }
    }

    per_graph
}

fn populate_pure_lr_support_per_sample(
    locus_cands: &mut [CandidateTranscript],
    sample_chains: &[PureLrSampleChain],
    n_long: usize,
) {
    if locus_cands.is_empty() || sample_chains.is_empty() || n_long <= 1 {
        return;
    }
    let mut locus_depth = vec![0.0_f32; n_long];
    for ch in sample_chains {
        if ch.sample_idx < n_long && ch.support.is_finite() && ch.support > 0.0 {
            locus_depth[ch.sample_idx] += ch.support;
        }
    }
    for cand in locus_cands.iter_mut() {
        cand.lr_support_per_sample = vec![0.0_f32; n_long];
        cand.lr_locus_depth_per_sample = locus_depth.clone();
    }

    // Best-match assignment per raw sample chain so exact intron matches beat ±15 bp
    // neighbors (e.g. NAGNAG alt-3'SS) without double-counting molecules across siblings.
    for ch in sample_chains {
        if ch.sample_idx >= n_long {
            continue;
        }
        if !ch.introns.is_empty() {
            let mut best: Option<(u64, u64, usize)> = None;
            for (ci, cand) in locus_cands.iter().enumerate() {
                if cand.introns.len() != ch.introns.len() {
                    continue;
                }
                if cand.strand != Strand::Unstranded
                    && ch.strand != Strand::Unstranded
                    && cand.strand != ch.strand
                {
                    continue;
                }
                let mut total_diff = 0u64;
                let mut ok = true;
                for (&(cd, ca), &(td, ta)) in ch.introns.iter().zip(cand.introns.iter()) {
                    let dd = cd.abs_diff(td);
                    let da = ca.abs_diff(ta);
                    if dd > PURE_LR_SAMPLE_CHAIN_SNAP_TOL_BP
                        || da > PURE_LR_SAMPLE_CHAIN_SNAP_TOL_BP
                    {
                        ok = false;
                        break;
                    }
                    total_diff += (dd as u64) + (da as u64);
                }
                if ok {
                    let end_dist =
                        (cand.start.abs_diff(ch.start) as u64) + (cand.end.abs_diff(ch.end) as u64);
                    if best.is_none_or(|(bd, be, bi)| (total_diff, end_dist, ci) < (bd, be, bi)) {
                        best = Some((total_diff, end_dist, ci));
                    }
                }
            }
            if let Some((_, _, ci)) = best {
                locus_cands[ci].lr_support_per_sample[ch.sample_idx] += ch.support;
            }
        } else {
            let ch_len = ch.end.saturating_sub(ch.start).max(1) as f32;
            let mut best: Option<(u32, usize)> = None;
            for (ci, cand) in locus_cands.iter().enumerate() {
                if !cand.introns.is_empty() {
                    continue;
                }
                if cand.strand != Strand::Unstranded
                    && ch.strand != Strand::Unstranded
                    && cand.strand != ch.strand
                {
                    continue;
                }
                let ov = cand
                    .end
                    .min(ch.end)
                    .saturating_sub(cand.start.max(ch.start));
                let tx_len = cand.end.saturating_sub(cand.start).max(1) as f32;
                if (ov as f32) / tx_len >= 0.5 && (ov as f32) / ch_len >= 0.5 {
                    let dist = cand.start.abs_diff(ch.start) + cand.end.abs_diff(ch.end);
                    if best.is_none_or(|(bd, bi)| (dist, ci) < (bd, bi)) {
                        best = Some((dist, ci));
                    }
                }
            }
            if let Some((_, ci)) = best {
                locus_cands[ci].lr_support_per_sample[ch.sample_idx] += ch.support;
            }
        }
    }
}

#[inline]
fn read_proc_mem_kb() -> (u64, u64) {
    #[cfg(target_os = "linux")]
    {
        if let Ok(text) = std::fs::read_to_string("/proc/self/status") {
            let mut rss = 0u64;
            let mut hwm = 0u64;
            for line in text.lines() {
                if let Some(rest) = line.strip_prefix("VmRSS:") {
                    rss = rest
                        .split_whitespace()
                        .next()
                        .and_then(|v| v.parse::<u64>().ok())
                        .unwrap_or(0);
                } else if let Some(rest) = line.strip_prefix("VmHWM:") {
                    hwm = rest
                        .split_whitespace()
                        .next()
                        .and_then(|v| v.parse::<u64>().ok())
                        .unwrap_or(0);
                }
            }
            return (rss, hwm);
        }
    }
    (0, 0)
}

#[allow(clippy::too_many_arguments)]
fn print_pipeline_profile(
    effective_threads: usize,
    pass2_threads: usize,
    n_rna: usize,
    n_nascent: usize,
    n_tile_groups: usize,
    chrom_reg: &ChromRegistry,
    prof: &PipelineProfile,
    init_ns: u64,
    p1_wall_ns: u64,
    p1_rna_wall_ns: u64,
    p1_nasc_stream_wall_ns: u64,
    p1_calib_wall_ns: u64,
    p1_merge_spill_wall_ns: u64,
    p2_wall_ns: u64,
    p3_wall_ns: u64,
    p3_scorer_wall_ns: u64,
    p3_output_wall_ns: u64,
    total_wall_ns: u64,
    mem_phases_kb: [(u64, u64); 4],
    top_tile_groups: &[TileGroupProfile],
    top_loci: &[LocusProfile],
) {
    let p1_rna_decomp = prof.p1_rna_decomp_ns.load(Ordering::Relaxed);
    let p1_rna_calib = prof.p1_rna_calib_ns.load(Ordering::Relaxed);
    let p1_rna_sketch = prof.p1_rna_sketch_ns.load(Ordering::Relaxed);
    let p1_nasc_decomp = prof.p1_nasc_decomp_ns.load(Ordering::Relaxed);
    let p1_nasc_calib = prof.p1_nasc_calib_ns.load(Ordering::Relaxed);
    let p1_nasc_sketch = prof.p1_nasc_sketch_ns.load(Ordering::Relaxed);

    let p2_load = prof.p2_load_sketch_ns.load(Ordering::Relaxed);
    let p2_bnet = prof.p2_boundary_net_ns.load(Ordering::Relaxed);
    let p2_split = prof.p2_gene_split_ns.load(Ordering::Relaxed);
    let p2_hsmm = prof.p2_hsmm_ns.load(Ordering::Relaxed);
    let p2_graph = prof.p2_graph_build_ns.load(Ordering::Relaxed);
    let p2_flow = prof.p2_flow_solve_ns.load(Ordering::Relaxed);
    let p2_sc_feat = prof.p2_scorer_features_ns.load(Ordering::Relaxed);

    let n_graphs = prof.p2_n_graphs.load(Ordering::Relaxed);
    let n_cands = prof.p2_n_cands.load(Ordering::Relaxed);
    let n_tus = prof.p2_n_tus.load(Ordering::Relaxed);

    let p2_boundary_tot = p2_bnet + p2_split + p2_hsmm;
    let p2_cpu_sum = p2_load + p2_boundary_tot + p2_graph + p2_flow + p2_sc_feat;

    let verbose_profile =
        std::env::var_os("CONFLUENCE_PROFILE").is_some_and(|v| !v.is_empty() && v != "0");

    eprintln!(
        "[confluence] done in {:.2}s (threads={effective_threads}, inputs=rna:{n_rna},nascent:{n_nascent}, graphs={n_graphs}, cands={n_cands}, nascent_tus={n_tus})",
        ns_to_ms(total_wall_ns) / 1000.0,
    );

    if !verbose_profile {
        return;
    }

    eprintln!(
        "[confluence::profile] threads={effective_threads} pass2_threads={pass2_threads} inputs=rna:{n_rna},nascent:{n_nascent} tile_groups={n_tile_groups} graphs={n_graphs} cands={n_cands} nascent_tus={n_tus}"
    );
    eprintln!(
        "[confluence::profile] wall_ms: total={:.1} init={:.1} pass1={:.1} pass2={:.1} pass3={:.1}",
        ns_to_ms(total_wall_ns),
        ns_to_ms(init_ns),
        ns_to_ms(p1_wall_ns),
        ns_to_ms(p2_wall_ns),
        ns_to_ms(p3_wall_ns),
    );
    eprintln!(
        "[confluence::profile] pass1_wall_ms: rna_stream={:.1} nascent_stream={:.1} cohort_calib={:.1} merge_spill={:.1}",
        ns_to_ms(p1_rna_wall_ns),
        ns_to_ms(p1_nasc_stream_wall_ns),
        ns_to_ms(p1_calib_wall_ns),
        ns_to_ms(p1_merge_spill_wall_ns),
    );
    eprintln!(
        "[confluence::profile] pass1_cpu_sum_ms: decomp={:.1} (rna={:.1}, nasc={:.1}) sketch={:.1} (rna={:.1}, nasc={:.1}) calib={:.1} (rna={:.1}, nasc={:.1})",
        ns_to_ms(p1_rna_decomp + p1_nasc_decomp),
        ns_to_ms(p1_rna_decomp),
        ns_to_ms(p1_nasc_decomp),
        ns_to_ms(p1_rna_sketch + p1_nasc_sketch),
        ns_to_ms(p1_rna_sketch),
        ns_to_ms(p1_nasc_sketch),
        ns_to_ms(p1_rna_calib + p1_nasc_calib),
        ns_to_ms(p1_rna_calib),
        ns_to_ms(p1_nasc_calib),
    );
    eprintln!(
        "[confluence::profile] pass2_cpu_sum_ms: total_cpu={:.1} load_sketch={:.1} boundary_total={:.1} (boundary_net={:.1}, gene_split={:.1}, hsmm={:.1}) graph_build={:.1} flow_solve={:.1} scorer_features={:.1}",
        ns_to_ms(p2_cpu_sum),
        ns_to_ms(p2_load),
        ns_to_ms(p2_boundary_tot),
        ns_to_ms(p2_bnet),
        ns_to_ms(p2_split),
        ns_to_ms(p2_hsmm),
        ns_to_ms(p2_graph),
        ns_to_ms(p2_flow),
        ns_to_ms(p2_sc_feat),
    );
    eprintln!(
        "[confluence::profile] mem_mb (rss/hwm): p1_stream={:.1}/{:.1} p1_spill={:.1}/{:.1} p2_done={:.1}/{:.1} p3_done={:.1}/{:.1}",
        (mem_phases_kb[0].0 as f64) / 1024.0,
        (mem_phases_kb[0].1 as f64) / 1024.0,
        (mem_phases_kb[1].0 as f64) / 1024.0,
        (mem_phases_kb[1].1 as f64) / 1024.0,
        (mem_phases_kb[2].0 as f64) / 1024.0,
        (mem_phases_kb[2].1 as f64) / 1024.0,
        (mem_phases_kb[3].0 as f64) / 1024.0,
        (mem_phases_kb[3].1 as f64) / 1024.0,
    );
    eprintln!(
        "[confluence::profile] pass3_wall_ms: path_scorer_net={:.1} output_write={:.1}",
        ns_to_ms(p3_scorer_wall_ns),
        ns_to_ms(p3_output_wall_ns),
    );

    eprintln!(
        "[confluence::profile] boundary_sub_ms: extractor_new={:.1} active_reg={:.1} ext_coarse={:.1} fwd_coarse={:.1} prep_fine={:.1} ext_fine={:.1} fwd_fine={:.1} post_fine={:.1} (chunks={}, bins={}, clusters={}, fine_wins={})",
        ns_to_ms(confluence::boundary::infer::BOUNDARY_INFER_PROFILE.extractor_new_ns.load(Ordering::Relaxed)),
        ns_to_ms(confluence::boundary::infer::BOUNDARY_INFER_PROFILE.active_regions_ns.load(Ordering::Relaxed)),
        ns_to_ms(confluence::boundary::infer::BOUNDARY_INFER_PROFILE.extract_coarse_ns.load(Ordering::Relaxed)),
        ns_to_ms(confluence::boundary::infer::BOUNDARY_INFER_PROFILE.forward_coarse_ns.load(Ordering::Relaxed)),
        ns_to_ms(confluence::boundary::infer::BOUNDARY_INFER_PROFILE.prep_fine_cache_ns.load(Ordering::Relaxed)),
        ns_to_ms(confluence::boundary::infer::BOUNDARY_INFER_PROFILE.extract_fine_win_ns.load(Ordering::Relaxed)),
        ns_to_ms(confluence::boundary::infer::BOUNDARY_INFER_PROFILE.forward_fine_ns.load(Ordering::Relaxed)),
        ns_to_ms(confluence::boundary::infer::BOUNDARY_INFER_PROFILE.post_fine_ns.load(Ordering::Relaxed)),
        confluence::boundary::infer::BOUNDARY_INFER_PROFILE.n_coarse_chunks.load(Ordering::Relaxed),
        confluence::boundary::infer::BOUNDARY_INFER_PROFILE.n_coarse_bins.load(Ordering::Relaxed),
        confluence::boundary::infer::BOUNDARY_INFER_PROFILE.n_fine_clusters.load(Ordering::Relaxed),
        confluence::boundary::infer::BOUNDARY_INFER_PROFILE.n_fine_windows.load(Ordering::Relaxed),
    );
    eprintln!(
        "[confluence::profile] flow_sub_ms: exact_fdsc={:.1} round0={:.1} price={:.1} insert={:.1} swap1={:.1} swap2={:.1} rescue={:.1} prune={:.1} (exact={}, colgen_loci={}, colgen_iters={}, irls_calls={})",
        ns_to_ms(confluence::flow::FLOW_SOLVE_PROFILE.exact_fdsc_ns.load(Ordering::Relaxed)),
        ns_to_ms(confluence::flow::FLOW_SOLVE_PROFILE.round0_ns.load(Ordering::Relaxed)),
        ns_to_ms(confluence::flow::FLOW_SOLVE_PROFILE.colgen_price_ns.load(Ordering::Relaxed)),
        ns_to_ms(confluence::flow::FLOW_SOLVE_PROFILE.colgen_insert_ns.load(Ordering::Relaxed)),
        ns_to_ms(confluence::flow::FLOW_SOLVE_PROFILE.colgen_swap1_ns.load(Ordering::Relaxed)),
        ns_to_ms(confluence::flow::FLOW_SOLVE_PROFILE.colgen_swap2_ns.load(Ordering::Relaxed)),
        ns_to_ms(confluence::flow::FLOW_SOLVE_PROFILE.rescue_ns.load(Ordering::Relaxed)),
        ns_to_ms(confluence::flow::FLOW_SOLVE_PROFILE.prune_ns.load(Ordering::Relaxed)),
        confluence::flow::FLOW_SOLVE_PROFILE.n_exact.load(Ordering::Relaxed),
        confluence::flow::FLOW_SOLVE_PROFILE.n_colgen_loci.load(Ordering::Relaxed),
        confluence::flow::FLOW_SOLVE_PROFILE.n_colgen_iters.load(Ordering::Relaxed),
        confluence::flow::FLOW_SOLVE_PROFILE.n_irls_calls.load(Ordering::Relaxed),
    );
    eprintln!(
        "[confluence::profile] prune_sub_ms: loo_loop={:.1} (calls={}) prot_loo={:.1} (calls={}) chimeras={:.1} expand={:.1} certs={:.1} (cert_irls={}) collapse={:.1}",
        ns_to_ms(confluence::flow::FLOW_SOLVE_PROFILE.prune_loo_ns.load(Ordering::Relaxed)),
        confluence::flow::FLOW_SOLVE_PROFILE.n_prune_loo_calls.load(Ordering::Relaxed),
        ns_to_ms(confluence::flow::FLOW_SOLVE_PROFILE.prune_prot_ns.load(Ordering::Relaxed)),
        confluence::flow::FLOW_SOLVE_PROFILE.n_prune_prot_calls.load(Ordering::Relaxed),
        ns_to_ms(confluence::flow::FLOW_SOLVE_PROFILE.prune_chimera_ns.load(Ordering::Relaxed)),
        ns_to_ms(confluence::flow::FLOW_SOLVE_PROFILE.prune_expand_ns.load(Ordering::Relaxed)),
        ns_to_ms(confluence::flow::FLOW_SOLVE_PROFILE.prune_cert_ns.load(Ordering::Relaxed)),
        confluence::flow::FLOW_SOLVE_PROFILE.n_cert_irls_calls.load(Ordering::Relaxed),
        ns_to_ms(confluence::flow::FLOW_SOLVE_PROFILE.prune_collapse_ns.load(Ordering::Relaxed)),
    );
    eprintln!(
        "[confluence::profile] snv_phasing: loci={} sites={} cis_subpaths={} trans_conflicts={} cert_paths={} cert_bubbles={}",
        confluence::flow::FLOW_SOLVE_PROFILE.n_snv_loci.load(Ordering::Relaxed),
        confluence::flow::FLOW_SOLVE_PROFILE.n_snv_sites_used.load(Ordering::Relaxed),
        confluence::flow::FLOW_SOLVE_PROFILE.n_snv_cis_emitted.load(Ordering::Relaxed),
        confluence::flow::FLOW_SOLVE_PROFILE.n_snv_trans_emitted.load(Ordering::Relaxed),
        confluence::flow::FLOW_SOLVE_PROFILE.n_snv_cert_paths.load(Ordering::Relaxed),
        confluence::flow::FLOW_SOLVE_PROFILE.n_snv_cert_bubbles.load(Ordering::Relaxed),
    );

    if !top_tile_groups.is_empty() {
        eprintln!("[confluence::profile] top10_slowest_tile_groups:");
        for (i, g) in top_tile_groups.iter().enumerate() {
            let cname = chrom_reg.name(g.chrom_id).unwrap_or("?");
            let len_bp = g.end.saturating_sub(g.start);
            eprintln!(
                "  #{:<2} ({cname}:{}-{}, tiles={}, len_bp={len_bp}, total_ms={:.1}, sketch_ms={:.1}, boundary_ms={:.1}, graph_ms={:.1}, flow_ms={:.1}, scorer_ms={:.1}, loci={}, cands={})",
                i + 1,
                g.start,
                g.end,
                g.n_tiles,
                ns_to_ms(g.total_ns),
                ns_to_ms(g.sketch_ns),
                ns_to_ms(g.boundary_ns),
                ns_to_ms(g.graph_ns),
                ns_to_ms(g.flow_ns),
                ns_to_ms(g.scorer_ns),
                g.n_loci,
                g.n_cands,
            );
        }
    }

    if !top_loci.is_empty() {
        eprintln!("[confluence::profile] top10_slowest_loci:");
        for (i, l) in top_loci.iter().enumerate() {
            let cname = chrom_reg.name(l.chrom_id).unwrap_or("?");
            let len_bp = l.end.saturating_sub(l.start);
            eprintln!(
                "  #{:<2} ({cname}:{}-{}, {}, total_ms={:.1}, sketch_ms={:.1}, boundary_ms={:.1}, graph_ms={:.1}, flow_ms={:.1}, scorer_ms={:.1}, len_bp={len_bp}, nodes={}, juncs={})",
                i + 1,
                l.start,
                l.end,
                l.strand.to_gtf_char(),
                ns_to_ms(l.total_ns),
                ns_to_ms(l.sketch_ns),
                ns_to_ms(l.boundary_ns),
                ns_to_ms(l.graph_ns),
                ns_to_ms(l.flow_ns),
                ns_to_ms(l.scorer_ns),
                l.n_nodes,
                l.n_juncs,
            );
        }
    }
}

fn stream_long_read_sample(
    sample_idx: usize,
    spec: &LongReadInputSpec,
    chrom_reg: &ChromRegistry,
    fasta: Option<&FastaStore>,
    store: &Arc<SketchStore>,
    bgzf_workers: usize,
) -> Result<LongReadCalibration> {
    let mut stream = AlignmentStream::open_long_read_readonly_workers(
        &spec.path,
        chrom_reg,
        fasta,
        bgzf_workers,
    )?;
    let mut cal = LongReadCalibAccumulator::new(&spec.sample_name);
    let mut builder = LongReadTileBuilder::new(sample_idx);
    let mut prev_tile: Option<(usize, u32)> = None;

    let mut read = confluence::types::AlignedRead::default();
    while stream.next_read_into(&mut read)? {
        cal.observe_read(&read);
        let tile_idx = read.start / TILE_SIZE;
        if let Some((pc, pt)) = prev_tile {
            if (read.chrom_id, tile_idx) > (pc, pt) {
                builder.flush_before_concurrent(read.chrom_id, tile_idx, store)?;
            }
        }
        prev_tile = Some((read.chrom_id, tile_idx));
        builder.ingest_read(&read);
    }

    builder.finish_into_store_concurrent(store)?;

    Ok(cal.finalize_with_fasta(fasta))
}

#[allow(clippy::too_many_arguments)]
fn stream_rna_sample(
    sample_idx: usize,
    spec: &RnaInputSpec,
    chrom_reg: &ChromRegistry,
    fasta: Option<&Arc<FastaStore>>,
    store: &Arc<SketchStore>,
    bgzf_workers: usize,
    offload_tiles: bool,
    prof: &PipelineProfile,
) -> Result<RnaCalibSummary> {
    let t_open = Instant::now();
    let mut stream = AlignmentStream::open_readonly_with_multimap_workers(
        &spec.path,
        chrom_reg,
        fasta.map(Arc::as_ref),
        true,
        bgzf_workers,
    )?
    .with_rna_fast_mode(true)
    .with_snv_fasta(fasta.cloned());
    let mut decomp_direct_ns = t_open.elapsed().as_nanos() as u64;

    let mut cal = RnaCalibAccumulator::new(&spec.sample_name);
    let mut builder = RnaTileBuilder::new(sample_idx).with_snv_phasing(fasta.is_some());
    let mut prev_tile: Option<(usize, u32)> = None;

    let mut read_idx: u64 = 0;
    let mut sampled_reads: u64 = 0;
    let mut decomp_sampled_ns: u64 = 0;
    let mut calib_sampled_ns: u64 = 0;
    let mut sketch_sampled_ns: u64 = 0;
    let mut flush_ns: u64 = 0;

    let inflight = std::sync::atomic::AtomicUsize::new(0);
    let tile_err: Mutex<Option<anyhow::Error>> = Mutex::new(None);
    let store_ref = store.as_ref();

    let (read_res, summary_opt, fin_store_ns, cal_fin_ns) = if bgzf_workers >= 2 {
        const BATCH_CAP: usize = 512;
        const NUM_BATCHES: usize = 4;
        struct RecycledBatch {
            reads: Vec<confluence::types::AlignedRead>,
            len: usize,
            tx_rec: std::sync::mpsc::Sender<Vec<confluence::types::AlignedRead>>,
        }
        impl Drop for RecycledBatch {
            fn drop(&mut self) {
                let v = std::mem::take(&mut self.reads);
                let _ = self.tx_rec.send(v);
            }
        }

        let (tx_cal, rx_cal) = std::sync::mpsc::channel::<Arc<RecycledBatch>>();
        let (tx_sk, rx_sk) = std::sync::mpsc::channel::<Arc<RecycledBatch>>();
        let (tx_rec, rx_rec) = std::sync::mpsc::channel::<Vec<confluence::types::AlignedRead>>();
        for _ in 0..NUM_BATCHES {
            let mut v = Vec::with_capacity(BATCH_CAP);
            v.resize_with(BATCH_CAP, confluence::types::AlignedRead::default);
            let _ = tx_rec.send(v);
        }

        std::thread::scope(|p_scope| {
            let cal_handle = p_scope.spawn(move || -> (Option<RnaCalibSummary>, u64, u64) {
                let mut c_ns: u64 = 0;
                let mut local_idx: u64 = 0;
                while let Ok(batch) = rx_cal.recv() {
                    for read in &batch.reads[..batch.len] {
                        let sample_this = (local_idx & 255) == 0;
                        let t1 = if sample_this {
                            Some(Instant::now())
                        } else {
                            None
                        };
                        cal.observe_read(read);
                        if let Some(t) = t1 {
                            c_ns += t.elapsed().as_nanos() as u64;
                        }
                        local_idx += 1;
                    }
                }
                let t_cal_fin = Instant::now();
                let summary = cal.finalize_with_fasta(chrom_reg, fasta.map(Arc::as_ref));
                let cf_ns = t_cal_fin.elapsed().as_nanos() as u64;
                (Some(summary), c_ns, cf_ns)
            });

            let tile_err_ref = &tile_err;
            let (tx_fin, rx_fin) =
                std::sync::mpsc::sync_channel::<confluence::sketch::rna::RawRnaTile>(1);
            let fin_handle = p_scope.spawn(move || -> u64 {
                let mut f_ns: u64 = 0;
                while let Ok(raw_tile) = rx_fin.recv() {
                    let tf = Instant::now();
                    if let Err(e) = raw_tile.finalize_into_concurrent(sample_idx, store_ref) {
                        let mut guard = tile_err_ref.lock().unwrap();
                        if guard.is_none() {
                            *guard = Some(e);
                        }
                    }
                    f_ns += tf.elapsed().as_nanos() as u64;
                }
                f_ns
            });

            let sk_handle = p_scope.spawn(move || -> (u64, u64, u64) {
                let mut s_ns: u64 = 0;
                let mut f_ns: u64 = 0;
                let mut local_idx: u64 = 0;
                while let Ok(batch) = rx_sk.recv() {
                    for read in &batch.reads[..batch.len] {
                        let tile_idx = read.start / TILE_SIZE;
                        if let Some((pc, pt)) = prev_tile {
                            if (read.chrom_id, tile_idx) > (pc, pt) {
                                let tf = Instant::now();
                                let mut raw =
                                    builder.take_raw_flush_before(read.chrom_id, tile_idx);
                                if !raw.is_empty() {
                                    raw.insert_metadata_concurrent(store_ref);
                                    for raw_tile in raw.tiles {
                                        let _ = tx_fin.send(raw_tile);
                                    }
                                }
                                f_ns += tf.elapsed().as_nanos() as u64;
                            }
                        }
                        prev_tile = Some((read.chrom_id, tile_idx));

                        let sample_this = (local_idx & 255) == 0;
                        let t2 = if sample_this {
                            Some(Instant::now())
                        } else {
                            None
                        };
                        builder.ingest_read(read);
                        if let Some(t) = t2 {
                            s_ns += t.elapsed().as_nanos() as u64;
                        }
                        local_idx += 1;
                    }
                }
                let t_fin_store = Instant::now();
                {
                    let mut raw = builder.take_raw_finish();
                    if !raw.is_empty() {
                        raw.insert_metadata_concurrent(store_ref);
                        for raw_tile in raw.tiles {
                            let _ = tx_fin.send(raw_tile);
                        }
                    }
                }
                drop(tx_fin);
                let fs_ns = t_fin_store.elapsed().as_nanos() as u64;
                (s_ns, f_ns, fs_ns)
            });

            let mut loop_res: Result<()> = Ok(());
            loop {
                let mut cur_reads = rx_rec.recv().unwrap_or_else(|_| {
                    let mut v = Vec::with_capacity(BATCH_CAP);
                    v.resize_with(BATCH_CAP, confluence::types::AlignedRead::default);
                    v
                });
                let mut cur_len = 0usize;
                let mut eof = false;
                while cur_len < BATCH_CAP {
                    let sample_this = (read_idx & 255) == 0;
                    let t0 = if sample_this {
                        sampled_reads += 1;
                        Some(Instant::now())
                    } else {
                        None
                    };
                    match stream.next_read_into(&mut cur_reads[cur_len]) {
                        Ok(true) => {
                            if let Some(t) = t0 {
                                decomp_sampled_ns += t.elapsed().as_nanos() as u64;
                            }
                            cur_len += 1;
                            read_idx += 1;
                        }
                        Ok(false) => {
                            if let Some(t) = t0 {
                                decomp_sampled_ns += t.elapsed().as_nanos() as u64;
                            }
                            eof = true;
                            break;
                        }
                        Err(e) => {
                            loop_res = Err(e);
                            eof = true;
                            break;
                        }
                    }
                }
                if cur_len > 0 && loop_res.is_ok() {
                    let b = Arc::new(RecycledBatch {
                        reads: cur_reads,
                        len: cur_len,
                        tx_rec: tx_rec.clone(),
                    });
                    let _ = tx_cal.send(Arc::clone(&b));
                    let _ = tx_sk.send(b);
                }
                if eof {
                    break;
                }
            }
            drop(tx_cal);
            drop(tx_sk);
            drop(tx_rec);

            let (sum_opt, c_ns, cf_ns) = cal_handle.join().unwrap();
            let (s_ns, f_ns, fs_ns) = sk_handle.join().unwrap();
            let fin_async_ns = fin_handle.join().unwrap();
            calib_sampled_ns = c_ns;
            sketch_sampled_ns = s_ns;
            flush_ns = f_ns;
            let sum_opt = if loop_res.is_ok() { sum_opt } else { None };
            (loop_res, sum_opt, fs_ns + fin_async_ns, cf_ns)
        })
    } else {
        rayon::scope(|tile_scope| {
            let spawn_or_inline = |raw_tile: confluence::sketch::rna::RawRnaTile| {
                if offload_tiles && inflight.load(Ordering::Relaxed) < 4 {
                    inflight.fetch_add(1, Ordering::Relaxed);
                    let inf_ref = &inflight;
                    let err_ref = &tile_err;
                    let prof_ref = prof;
                    tile_scope.spawn(move |_| {
                        let tf = Instant::now();
                        if let Err(e) = raw_tile.finalize_into_concurrent(sample_idx, store_ref) {
                            let mut guard = err_ref.lock().unwrap();
                            if guard.is_none() {
                                *guard = Some(e);
                            }
                        }
                        prof_ref
                            .p1_rna_sketch_ns
                            .fetch_add(tf.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        inf_ref.fetch_sub(1, Ordering::Relaxed);
                    });
                } else {
                    let tf = Instant::now();
                    if let Err(e) = raw_tile.finalize_into_concurrent(sample_idx, store_ref) {
                        let mut guard = tile_err.lock().unwrap();
                        if guard.is_none() {
                            *guard = Some(e);
                        }
                    }
                    prof.p1_rna_sketch_ns
                        .fetch_add(tf.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
            };

            let mut read = confluence::types::AlignedRead::default();
            let mut loop_res: Result<()> = Ok(());
            loop {
                let sample_this = (read_idx & 255) == 0;
                let t0 = if sample_this {
                    sampled_reads += 1;
                    Some(Instant::now())
                } else {
                    None
                };
                match stream.next_read_into(&mut read) {
                    Ok(true) => {}
                    Ok(false) => {
                        if let Some(t) = t0 {
                            decomp_sampled_ns += t.elapsed().as_nanos() as u64;
                        }
                        break;
                    }
                    Err(e) => {
                        loop_res = Err(e);
                        break;
                    }
                }
                if let Some(t) = t0 {
                    decomp_sampled_ns += t.elapsed().as_nanos() as u64;
                }

                let t1 = if sample_this {
                    Some(Instant::now())
                } else {
                    None
                };
                cal.observe_read(&read);
                if let Some(t) = t1 {
                    calib_sampled_ns += t.elapsed().as_nanos() as u64;
                }

                let tile_idx = read.start / TILE_SIZE;
                if let Some((pc, pt)) = prev_tile {
                    if (read.chrom_id, tile_idx) > (pc, pt) {
                        let tf = Instant::now();
                        let mut raw = builder.take_raw_flush_before(read.chrom_id, tile_idx);
                        if !raw.is_empty() {
                            raw.insert_metadata_concurrent(store_ref);
                            for raw_tile in raw.tiles {
                                spawn_or_inline(raw_tile);
                            }
                        }
                        flush_ns += tf.elapsed().as_nanos() as u64;
                    }
                }
                prev_tile = Some((read.chrom_id, tile_idx));

                let t2 = if sample_this {
                    Some(Instant::now())
                } else {
                    None
                };
                builder.ingest_read(&read);
                if let Some(t) = t2 {
                    sketch_sampled_ns += t.elapsed().as_nanos() as u64;
                }
                read_idx += 1;
            }

            if loop_res.is_err() {
                return (loop_res, None, 0, 0);
            }

            let t_fin_store = Instant::now();
            {
                let mut raw = builder.take_raw_finish();
                if !raw.is_empty() {
                    raw.insert_metadata_concurrent(store_ref);
                    for raw_tile in raw.tiles {
                        spawn_or_inline(raw_tile);
                    }
                }
            }
            let fin_store_ns = t_fin_store.elapsed().as_nanos() as u64;

            // Overlap calibration finalization with any remaining spawned tile finalizations.
            let t_cal_fin = Instant::now();
            let summary = cal.finalize_with_fasta(chrom_reg, fasta.map(Arc::as_ref));
            let cal_fin_ns = t_cal_fin.elapsed().as_nanos() as u64;
            (Ok(()), Some(summary), fin_store_ns, cal_fin_ns)
        })
    };

    read_res?;
    if let Some(err) = tile_err.into_inner().unwrap() {
        return Err(err);
    }
    let summary = summary_opt.expect("summary missing on Ok path");

    decomp_direct_ns += scale_sampled_ns(decomp_sampled_ns, read_idx, sampled_reads);
    let calib_total_ns = scale_sampled_ns(calib_sampled_ns, read_idx, sampled_reads) + cal_fin_ns;
    let sketch_total_ns =
        scale_sampled_ns(sketch_sampled_ns, read_idx, sampled_reads) + flush_ns + fin_store_ns;

    prof.p1_rna_decomp_ns
        .fetch_add(decomp_direct_ns, Ordering::Relaxed);
    prof.p1_rna_calib_ns
        .fetch_add(calib_total_ns, Ordering::Relaxed);
    prof.p1_rna_sketch_ns
        .fetch_add(sketch_total_ns, Ordering::Relaxed);

    Ok(summary)
}

#[allow(clippy::too_many_arguments)]
fn stream_nascent_sample_ro(
    sample_idx: usize,
    spec: &NascentInputSpec,
    chrom_reg: &ChromRegistry,
    fasta: Option<&FastaStore>,
    store: &Arc<SketchStore>,
    rna_summaries: &[RnaCalibSummary],
    defer_targets: bool,
    bgzf_workers: usize,
    prof: &PipelineProfile,
) -> Result<NascentCalibAccumulator> {
    let mut local_reg = chrom_reg.clone();
    stream_nascent_sample_mut(
        sample_idx,
        spec,
        &mut local_reg,
        fasta,
        store,
        rna_summaries,
        defer_targets,
        bgzf_workers,
        prof,
    )
}

#[allow(clippy::too_many_arguments)]
fn stream_nascent_sample_mut(
    sample_idx: usize,
    spec: &NascentInputSpec,
    chrom_reg: &mut ChromRegistry,
    fasta: Option<&FastaStore>,
    store: &Arc<SketchStore>,
    rna_summaries: &[RnaCalibSummary],
    defer_targets: bool,
    bgzf_workers: usize,
    prof: &PipelineProfile,
) -> Result<NascentCalibAccumulator> {
    let t_open = Instant::now();
    let reader = NascentTrackReader::open_with_workers(&spec.kind, chrom_reg, fasta, bgzf_workers)?;
    let open_ns = t_open.elapsed().as_nanos() as u64;

    let is_paired_tracks = reader.is_paired_tracks();
    let mut cal = if defer_targets {
        NascentCalibAccumulator::new_deferred_rna_targets(&spec.sample_name, is_paired_tracks)
    } else if rna_summaries.is_empty() {
        NascentCalibAccumulator::new(&spec.sample_name, is_paired_tracks)
    } else {
        NascentCalibAccumulator::new_with_rna_targets(
            &spec.sample_name,
            is_paired_tracks,
            rna_summaries,
        )
    };
    let mut builder = NascentTileBuilder::new(sample_idx);
    let mut prev_tile: Option<(usize, u32)> = None;

    let mut decomp_ns = open_ns;
    let mut calib_ns: u64 = 0;
    let mut sketch_ns: u64 = 0;

    match reader {
        NascentTrackReader::Align(mut stream) => {
            let mut read_idx: u64 = 0;
            let mut sampled_reads: u64 = 0;
            let mut decomp_sampled_ns: u64 = 0;
            let mut calib_sampled_ns: u64 = 0;
            let mut sketch_sampled_ns: u64 = 0;
            let mut flush_ns: u64 = 0;

            let mut read = confluence::types::AlignedRead::default();
            loop {
                let sample_this = (read_idx & 255) == 0;
                let t0 = if sample_this {
                    sampled_reads += 1;
                    Some(Instant::now())
                } else {
                    None
                };
                if !stream.next_read_into(&mut read)? {
                    if let Some(t) = t0 {
                        decomp_sampled_ns += t.elapsed().as_nanos() as u64;
                    }
                    break;
                }
                if let Some(t) = t0 {
                    decomp_sampled_ns += t.elapsed().as_nanos() as u64;
                }

                let t1 = if sample_this {
                    Some(Instant::now())
                } else {
                    None
                };
                cal.observe_read_stats_only(&read);
                if let Some(t) = t1 {
                    calib_sampled_ns += t.elapsed().as_nanos() as u64;
                }

                let tile_idx = read.start / TILE_SIZE;
                if let Some((pc, pt)) = prev_tile {
                    if (read.chrom_id, tile_idx) > (pc, pt) {
                        let tf = Instant::now();
                        let prepared = builder.take_flush_before(read.chrom_id, tile_idx);
                        if !prepared.is_empty() {
                            let tc = Instant::now();
                            for (cid, _tidx, sketch) in &prepared.tiles {
                                if defer_targets {
                                    cal.observe_finalized_tile_bg_only(*cid, sketch);
                                } else {
                                    cal.observe_finalized_tile(*cid, sketch);
                                }
                            }
                            calib_ns += tc.elapsed().as_nanos() as u64;
                            prepared.insert_into_concurrent(store)?;
                        }
                        flush_ns += tf.elapsed().as_nanos() as u64;
                    }
                }
                prev_tile = Some((read.chrom_id, tile_idx));

                let t2 = if sample_this {
                    Some(Instant::now())
                } else {
                    None
                };
                builder.ingest_nascent_bam_read(&read);
                if let Some(t) = t2 {
                    sketch_sampled_ns += t.elapsed().as_nanos() as u64;
                }
                read_idx += 1;
            }

            decomp_ns += scale_sampled_ns(decomp_sampled_ns, read_idx, sampled_reads);
            calib_ns += scale_sampled_ns(calib_sampled_ns, read_idx, sampled_reads);
            sketch_ns += scale_sampled_ns(sketch_sampled_ns, read_idx, sampled_reads) + flush_ns;
        }
        mut tracks @ NascentTrackReader::PairedTracks { .. } => {
            let mut iv_idx: u64 = 0;
            let mut sampled_ivs: u64 = 0;
            let mut calib_sampled_ns: u64 = 0;
            let mut sketch_sampled_ns: u64 = 0;

            let t_tracks = Instant::now();
            tracks.stream_all(
                chrom_reg,
                |_| Ok(()),
                |iv| {
                    let sample_this = (iv_idx & 255) == 0;
                    let t1 = if sample_this {
                        sampled_ivs += 1;
                        Some(Instant::now())
                    } else {
                        None
                    };
                    cal.observe_track_interval(&iv);
                    if let Some(t) = t1 {
                        calib_sampled_ns += t.elapsed().as_nanos() as u64;
                    }

                    let t2 = if sample_this {
                        Some(Instant::now())
                    } else {
                        None
                    };
                    builder.ingest_nascent_track_interval(
                        iv.chrom_id,
                        iv.strand,
                        iv.start,
                        iv.end,
                        iv.value,
                    );
                    if let Some(t) = t2 {
                        sketch_sampled_ns += t.elapsed().as_nanos() as u64;
                    }
                    iv_idx += 1;
                    Ok(())
                },
            )?;
            let tracks_wall_ns = t_tracks.elapsed().as_nanos() as u64;
            let c_est = scale_sampled_ns(calib_sampled_ns, iv_idx, sampled_ivs);
            let s_est = scale_sampled_ns(sketch_sampled_ns, iv_idx, sampled_ivs);
            calib_ns += c_est;
            sketch_ns += s_est;
            decomp_ns += tracks_wall_ns.saturating_sub(c_est + s_est);
        }
    }

    let t_fin_store = Instant::now();
    {
        let prepared = builder.take_finish();
        if !prepared.is_empty() {
            if !is_paired_tracks {
                let tc = Instant::now();
                for (cid, _tidx, sketch) in &prepared.tiles {
                    if defer_targets {
                        cal.observe_finalized_tile_bg_only(*cid, sketch);
                    } else {
                        cal.observe_finalized_tile(*cid, sketch);
                    }
                }
                calib_ns += tc.elapsed().as_nanos() as u64;
            }
            prepared.insert_into_concurrent(store)?;
        }
    }
    sketch_ns += t_fin_store.elapsed().as_nanos() as u64;

    prof.p1_nasc_decomp_ns
        .fetch_add(decomp_ns, Ordering::Relaxed);
    prof.p1_nasc_calib_ns.fetch_add(calib_ns, Ordering::Relaxed);
    prof.p1_nasc_sketch_ns
        .fetch_add(sketch_ns, Ordering::Relaxed);

    Ok(cal)
}

#[inline]
fn is_bedgraph_nascent(kind: &NascentInputKind) -> bool {
    match kind {
        NascentInputKind::PairedTracks { plus, minus } => {
            !is_bigwig_path(plus) || !is_bigwig_path(minus)
        }
        NascentInputKind::Bam(_) | NascentInputKind::Cram(_) => false,
    }
}

fn tile_group_span(chrom_reg: &ChromRegistry, chrom_id: usize, tile_indices: &[u32]) -> u32 {
    let (Some(&first), Some(&last)) = (tile_indices.first(), tile_indices.last()) else {
        return 0;
    };
    let start = first.saturating_mul(TILE_SIZE);
    let raw_end = last.saturating_add(1).saturating_mul(TILE_SIZE);
    let end = chrom_reg
        .len_of(chrom_id)
        .filter(|&l| l > 0)
        .map(|l| raw_end.min(l))
        .unwrap_or(raw_end);
    end.saturating_sub(start)
}

fn append_prefix_suffix(prefix: &OsString, suffix: &str) -> PathBuf {
    let mut out = prefix.clone();
    out.push(suffix);
    PathBuf::from(out)
}

fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn fmt_json_f32(v: f32) -> String {
    if v.is_finite() {
        if v.fract() == 0.0 && v.abs() < 1e15 {
            format!("{v:.1}")
        } else {
            format!("{v}")
        }
    } else {
        "0.0".to_string()
    }
}

fn fmt_json_f64(v: f64) -> String {
    if v.is_finite() {
        if v.fract() == 0.0 && v.abs() < 1e15 {
            format!("{v:.1}")
        } else {
            format!("{v}")
        }
    } else {
        "0.0".to_string()
    }
}

fn write_rna_calib_json(out: &mut String, rc: &RnaCalibration, indent: &str) {
    use std::fmt::Write;
    let strand_str = match rc.strand_mode {
        StrandMode::Rf => "Rf",
        StrandMode::Fr => "Fr",
        StrandMode::Unstranded => "Unstranded",
    };
    let _ = writeln!(out, "{indent}{{");
    let _ = write!(out, "{indent}  \"sample_name\": ");
    push_json_str(out, &rc.sample_name);
    let _ = writeln!(out, ",");
    let _ = writeln!(out, "{indent}  \"strand_mode\": \"{strand_str}\",");
    let _ = writeln!(out, "{indent}  \"is_paired_end\": {},", rc.is_paired_end);
    let _ = writeln!(
        out,
        "{indent}  \"insert_median\": {},",
        fmt_json_f32(rc.insert_median)
    );
    let _ = writeln!(
        out,
        "{indent}  \"insert_mad\": {},",
        fmt_json_f32(rc.insert_mad)
    );
    let _ = writeln!(
        out,
        "{indent}  \"insert_p99\": {},",
        fmt_json_f32(rc.insert_p99)
    );
    let _ = writeln!(out, "{indent}  \"mu_bg\": {},", fmt_json_f32(rc.mu_bg));
    let _ = writeln!(
        out,
        "{indent}  \"alpha_bg\": {},",
        fmt_json_f32(rc.alpha_bg)
    );
    let _ = writeln!(
        out,
        "{indent}  \"pre_mrna_ratio\": {},",
        fmt_json_f32(rc.pre_mrna_ratio)
    );
    let _ = writeln!(out, "{indent}  \"junction_error_model\": {{");
    let _ = writeln!(out, "{indent}    \"fpr_by_overhang\": [");
    for (i, &val) in rc.junction_error_model.fpr_by_overhang.iter().enumerate() {
        let comma = if i + 1 < rc.junction_error_model.fpr_by_overhang.len() {
            ","
        } else {
            ""
        };
        let _ = writeln!(out, "{indent}      {}{comma}", fmt_json_f32(val));
    }
    let _ = writeln!(out, "{indent}    ],");
    let _ = writeln!(
        out,
        "{indent}    \"mismatch_odds_slope\": {}",
        fmt_json_f32(rc.junction_error_model.mismatch_odds_slope)
    );
    let _ = writeln!(out, "{indent}  }},");
    let _ = writeln!(
        out,
        "{indent}  \"norm_factor\": {},",
        fmt_json_f32(rc.norm_factor)
    );
    let _ = writeln!(
        out,
        "{indent}  \"mapped_bp\": {},",
        fmt_json_f64(rc.mapped_bp)
    );
    let _ = writeln!(
        out,
        "{indent}  \"active_chrom_bp\": {}",
        fmt_json_f64(rc.active_chrom_bp)
    );
    let _ = write!(out, "{indent}}}");
}

fn write_nasc_calib_json(out: &mut String, nc: &NascentCalibration, indent: &str) {
    use std::fmt::Write;
    let pol_str = match nc.polarity {
        NascentPolarity::Sense => "Sense",
        NascentPolarity::AntisenseR1 => "AntisenseR1",
        NascentPolarity::PairedTrack => "PairedTrack",
    };
    let res_str = match nc.resolution {
        NascentResolution::SingleNt3Prime => "SingleNt3Prime",
        NascentResolution::FragmentBody => "FragmentBody",
    };
    let _ = writeln!(out, "{indent}{{");
    let _ = write!(out, "{indent}  \"sample_name\": ");
    push_json_str(out, &nc.sample_name);
    let _ = writeln!(out, ",");
    let _ = writeln!(out, "{indent}  \"polarity\": \"{pol_str}\",");
    let _ = writeln!(out, "{indent}  \"resolution\": \"{res_str}\",");
    let _ = writeln!(
        out,
        "{indent}  \"noise_floor\": {},",
        fmt_json_f32(nc.noise_floor)
    );
    let _ = writeln!(
        out,
        "{indent}  \"active_uq_norm\": {},",
        fmt_json_f32(nc.active_uq_norm)
    );
    let _ = writeln!(
        out,
        "{indent}  \"total_signal\": {}",
        fmt_json_f64(nc.total_signal)
    );
    let _ = write!(out, "{indent}}}");
}

fn write_f32_matrix_json(out: &mut String, name: &str, mat: &[Vec<f32>], indent: &str) {
    use std::fmt::Write;
    if mat.is_empty() {
        let _ = writeln!(out, "{indent}\"{name}\": [],");
        return;
    }
    let _ = writeln!(out, "{indent}\"{name}\": [");
    for (r, row) in mat.iter().enumerate() {
        let rcomma = if r + 1 < mat.len() { "," } else { "" };
        if row.is_empty() {
            let _ = writeln!(out, "{indent}  []{rcomma}");
        } else {
            let _ = writeln!(out, "{indent}  [");
            for (c, &val) in row.iter().enumerate() {
                let ccomma = if c + 1 < row.len() { "," } else { "" };
                let _ = writeln!(out, "{indent}    {}{ccomma}", fmt_json_f32(val));
            }
            let _ = writeln!(out, "{indent}  ]{rcomma}");
        }
    }
    let _ = writeln!(out, "{indent}],");
}

fn write_bool_matrix_json(out: &mut String, name: &str, mat: &[Vec<bool>], indent: &str) {
    use std::fmt::Write;
    if mat.is_empty() {
        let _ = writeln!(out, "{indent}\"{name}\": [],");
        return;
    }
    let _ = writeln!(out, "{indent}\"{name}\": [");
    for (r, row) in mat.iter().enumerate() {
        let rcomma = if r + 1 < mat.len() { "," } else { "" };
        if row.is_empty() {
            let _ = writeln!(out, "{indent}  []{rcomma}");
        } else {
            let _ = writeln!(out, "{indent}  [");
            for (c, &val) in row.iter().enumerate() {
                let ccomma = if c + 1 < row.len() { "," } else { "" };
                let _ = writeln!(out, "{indent}    {val}{ccomma}");
            }
            let _ = writeln!(out, "{indent}  ]{rcomma}");
        }
    }
    let _ = writeln!(out, "{indent}],");
}

fn cohort_calibration_to_pretty_json(calib: &CohortCalibration) -> Result<String> {
    use std::fmt::Write;
    let mut out = String::with_capacity(4096);
    writeln!(out, "{{")?;
    if calib.rna.is_empty() {
        writeln!(out, "  \"rna\": [],")?;
    } else {
        writeln!(out, "  \"rna\": [")?;
        for (i, rc) in calib.rna.iter().enumerate() {
            write_rna_calib_json(&mut out, rc, "    ");
            if i + 1 < calib.rna.len() {
                writeln!(out, ",")?;
            } else {
                writeln!(out)?;
            }
        }
        writeln!(out, "  ],")?;
    }
    if calib.nascent.is_empty() {
        writeln!(out, "  \"nascent\": [],")?;
    } else {
        writeln!(out, "  \"nascent\": [")?;
        for (i, nc) in calib.nascent.iter().enumerate() {
            write_nasc_calib_json(&mut out, nc, "    ");
            if i + 1 < calib.nascent.len() {
                writeln!(out, ",")?;
            } else {
                writeln!(out)?;
            }
        }
        writeln!(out, "  ],")?;
    }
    writeln!(out, "  \"affinity\": {{")?;
    writeln!(out, "    \"num_rna\": {},", calib.affinity.num_rna)?;
    writeln!(out, "    \"num_nascent\": {},", calib.affinity.num_nascent)?;
    write_f32_matrix_json(&mut out, "affinity", &calib.affinity.affinity, "    ");
    write_bool_matrix_json(&mut out, "matched", &calib.affinity.matched, "    ");
    write_f32_matrix_json(&mut out, "beta_nasc", &calib.affinity.beta_nasc, "    ");
    write_f32_matrix_json(
        &mut out,
        "rna_rna_corr",
        &calib.affinity.rna_rna_corr,
        "    ",
    );
    writeln!(
        out,
        "    \"null_p99\": {}",
        fmt_json_f32(calib.affinity.null_p99)
    )?;
    writeln!(out, "  }},")?;
    if calib.long_reads.is_empty() {
        writeln!(out, "  \"long_reads\": []")?;
    } else {
        writeln!(out, "  \"long_reads\": [")?;
        for (i, lc) in calib.long_reads.iter().enumerate() {
            let comma = if i + 1 < calib.long_reads.len() {
                ","
            } else {
                ""
            };
            writeln!(out, "    {{")?;
            write!(out, "      \"sample_name\": ")?;
            push_json_str(&mut out, &lc.sample_name);
            writeln!(out, ",")?;
            writeln!(out, "      \"read_count\": {},", lc.read_count)?;
            writeln!(
                out,
                "      \"median_read_len\": {},",
                fmt_json_f32(lc.median_read_len)
            )?;
            writeln!(
                out,
                "      \"spliced_frac\": {},",
                fmt_json_f32(lc.spliced_frac)
            )?;
            writeln!(
                out,
                "      \"polya_frac\": {},",
                fmt_json_f32(lc.polya_frac)
            )?;
            writeln!(out, "      \"is_direct_rna\": {},", lc.is_direct_rna)?;
            writeln!(
                out,
                "      \"mean_error_rate\": {},",
                fmt_json_f32(lc.mean_error_rate)
            )?;
            writeln!(
                out,
                "      \"mean_indel_rate\": {},",
                fmt_json_f32(lc.mean_indel_rate)
            )?;
            writeln!(
                out,
                "      \"unstranded_frac\": {},",
                fmt_json_f32(lc.unstranded_frac)
            )?;
            writeln!(
                out,
                "      \"junc_singleton_frac\": {},",
                fmt_json_f32(lc.junc_singleton_frac)
            )?;
            writeln!(
                out,
                "      \"junc_jitter_frac\": {},",
                fmt_json_f32(lc.junc_jitter_frac)
            )?;
            writeln!(
                out,
                "      \"noncanon_junc_frac\": {},",
                fmt_json_f32(lc.noncanon_junc_frac)
            )?;
            writeln!(
                out,
                "      \"antisense_flip_junc_frac\": {}",
                fmt_json_f32(lc.antisense_flip_junc_frac)
            )?;
            writeln!(out, "    }}{comma}")?;
        }
        writeln!(out, "  ]")?;
    }
    writeln!(out, "}}")?;
    Ok(out)
}

#[cfg(test)]
mod pure_lr_support_tests {
    use super::*;

    #[test]
    fn pure_lr_support_per_sample_tiebreaks_same_ic_by_endpoint_distance() {
        let mk_cand = |start: u32, end: u32, rid: &str| CandidateTranscript {
            chrom_id: 0,
            start,
            end,
            strand: Strand::Plus,
            exons: vec![(start, 200), (400, end)],
            introns: vec![(200, 400)],
            weights_per_sample: vec![10.0, 10.0],
            cov_mean: 10.0,
            tpm_per_sample: vec![10.0, 10.0],
            tpm_mean: 10.0,
            is_guide_seeded: true,
            reference_id: Some(rid.into()),
            ref_gene_name: Some("GENE1".into()),
            long_read_support: 10.0,
            ..Default::default()
        };
        let mut cands = vec![mk_cand(100, 600, "G_PROX"), mk_cand(100, 900, "G_DIST")];
        let sample_chains = vec![
            PureLrSampleChain {
                sample_idx: 0,
                start: 100,
                end: 605,
                strand: Strand::Plus,
                introns: smallvec::smallvec![(200, 400)],
                support: 15.0,
            },
            PureLrSampleChain {
                sample_idx: 0,
                start: 100,
                end: 895,
                strand: Strand::Plus,
                introns: smallvec::smallvec![(200, 400)],
                support: 5.0,
            },
            PureLrSampleChain {
                sample_idx: 1,
                start: 100,
                end: 598,
                strand: Strand::Plus,
                introns: smallvec::smallvec![(200, 400)],
                support: 4.0,
            },
            PureLrSampleChain {
                sample_idx: 1,
                start: 100,
                end: 902,
                strand: Strand::Plus,
                introns: smallvec::smallvec![(200, 400)],
                support: 12.0,
            },
        ];

        populate_pure_lr_support_per_sample(&mut cands, &sample_chains, 2);
        assert_eq!(cands[0].lr_support_per_sample, vec![15.0, 4.0]);
        assert_eq!(cands[1].lr_support_per_sample, vec![5.0, 12.0]);
    }
}
