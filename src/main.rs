use anyhow::{bail, Context, Result};
use clap::Parser;
use confluence::boundary::{
    decode_nascent_tus, decode_nascent_tus_with_loci, partition_and_split_loci_mut,
    predict_strand_boundaries,
};
use confluence::calibrate::{
    finalize_cohort_calibration, NascentCalibAccumulator, NascentCalibSummary, RnaCalibAccumulator,
    RnaCalibSummary,
};
use confluence::flow::solve_nmf_flow;
use confluence::graph::build_tile_group_splice_graphs;
use confluence::io::spec::is_bigwig_path;
use confluence::io::{
    build_chrom_registry, load_guide_gtf, parse_nascent_specs, parse_rna_specs, AlignmentStream,
    FastaStore, NascentTrackReader,
};
use confluence::nn::{load_embedded_boundary_net, load_embedded_path_scorer_net};
use confluence::output::{
    write_candidates_gtf, write_mature_gtf, write_nascent_gtf, write_nascent_quant_tsv,
    write_quant_tsv,
};
use confluence::score::{populate_locus_path_features, score_candidates, score_nascent_tus};
use confluence::sketch::{NascentTileBuilder, RnaTileBuilder, SketchStore};
use confluence::types::{
    CandidateTranscript, ChromRegistry, CohortCalibration, EdgeKind, GuideTranscript,
    NascentCalibration, NascentInputKind, NascentInputSpec, NascentPolarity, NascentResolution,
    NascentTu, RnaCalibration, RnaInputSpec, Strand, StrandMode, TILE_SIZE,
};
use rayon::prelude::*;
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
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err:#}");
            ExitCode::FAILURE
        }
    }
}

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
    let nascent_specs = parse_nascent_specs(&cli.nascent)?;
    if rna_specs.is_empty() && nascent_specs.is_empty() {
        bail!("At least one of --rna or --nascent must be provided");
    }

    if let Some(ref guide_path) = cli.guide {
        if !guide_path.exists() {
            bail!("Guide GTF file does not exist: '{}'", guide_path.display());
        }
        if rna_specs.is_empty() {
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

    let mut chrom_reg = build_chrom_registry(&rna_specs, &nascent_specs, fasta.as_deref())?;
    if let Some(ref fa) = fasta {
        fa.bind_registry(&chrom_reg);
    }

    let n_rna = rna_specs.len();
    let n_nascent = nascent_specs.len();

    // Fail fast on malformed guide GTF when RNA mode is active and contigs are already registered.
    let guides: Vec<GuideTranscript> = match cli.guide {
        Some(ref guide_path) if n_rna > 0 => load_guide_gtf(guide_path, &chrom_reg)?,
        _ => Vec::new(),
    };

    let init_ns = t_pipeline_start.elapsed().as_nanos() as u64;
    let prof = PipelineProfile::default();

    // -----------------------------------------------------------------------
    // Pass 1: Single-Pass Streaming Calibration + Orientation-Raw Fixed Tiles
    // -----------------------------------------------------------------------
    let t_p1_start = Instant::now();
    let store_mtx = Arc::new(Mutex::new(SketchStore::new(n_rna, n_nascent)?));
    {
        let mut guard = store_mtx
            .lock()
            .map_err(|_| anyhow::anyhow!("SketchStore mutex poisoned"))?;
        guard.register_chrom_lengths(&chrom_reg);
    }

    let t_p1_rna_start = Instant::now();
    let mut rna_summaries: Vec<RnaCalibSummary> = if n_rna > 0 {
        let fasta_ref = fasta.as_deref();
        rna_specs
            .par_iter()
            .enumerate()
            .map(|(s, spec)| stream_rna_sample(s, spec, &chrom_reg, fasta_ref, &store_mtx, &prof))
            .collect::<Result<Vec<_>>>()?
    } else {
        Vec::new()
    };
    let p1_rna_wall_ns = t_p1_rna_start.elapsed().as_nanos() as u64;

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

    let mut nasc_accums: Vec<Option<NascentCalibAccumulator>> =
        (0..n_nascent).map(|_| None).collect();

    let t_p1_nasc_start = Instant::now();
    // Stream bedGraph tracks sequentially in deterministic order so ChromRegistry updates
    // (contig IDs and max(end) lengths) are 100% deterministic.
    for m in bedgraph_indices {
        let accum = stream_nascent_sample_mut(
            m,
            &nascent_specs[m],
            &mut chrom_reg,
            fasta.as_deref(),
            &store_mtx,
            &rna_summaries,
            &prof,
        )?;
        nasc_accums[m] = Some(accum);
    }

    // Stream all nascent BAM/CRAM/BigWig inputs in parallel.
    if !parallel_nasc_indices.is_empty() {
        let fasta_ref = fasta.as_deref();
        let par_res: Vec<(usize, NascentCalibAccumulator)> = parallel_nasc_indices
            .par_iter()
            .map(|&m| {
                let accum = stream_nascent_sample_ro(
                    m,
                    &nascent_specs[m],
                    &chrom_reg,
                    fasta_ref,
                    &store_mtx,
                    &rna_summaries,
                    &prof,
                )?;
                Ok((m, accum))
            })
            .collect::<Result<Vec<_>>>()?;
        for (m, accum) in par_res {
            nasc_accums[m] = Some(accum);
        }
    }
    let p1_nasc_stream_wall_ns = t_p1_nasc_start.elapsed().as_nanos() as u64;

    if let Some(ref fa) = fasta {
        fa.bind_registry(&chrom_reg);
    }

    let mut store = Arc::try_unwrap(store_mtx)
        .map_err(|_| anyhow::anyhow!("SketchStore still referenced after Pass 1"))?
        .into_inner()
        .map_err(|_| anyhow::anyhow!("SketchStore mutex poisoned"))?;

    let t_p1_calib_start = Instant::now();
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

    let calib = finalize_cohort_calibration(&mut rna_summaries, &mut nasc_summaries, &chrom_reg);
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

    let p1_calib_wall_ns = t_p1_calib_start.elapsed().as_nanos() as u64;
    prof.p1_nasc_calib_ns
        .fetch_add(p1_calib_wall_ns, Ordering::Relaxed);

    // -----------------------------------------------------------------------
    // Pass 2: Parallel BoundaryNet, SpliceGraph, NMF-Flow & Path Feature Extraction
    // -----------------------------------------------------------------------
    let t_p1_merge_start = Instant::now();
    store.register_chrom_lengths(&chrom_reg);
    let boundary_net =
        load_embedded_boundary_net().context("Failed to load embedded BoundaryNet weights")?;
    let path_scorer_net = if n_rna > 0 {
        Some(
            load_embedded_path_scorer_net()
                .context("Failed to load embedded PathScorerNet weights")?,
        )
    } else {
        None
    };

    let mut guides_by_chrom: HashMap<usize, Vec<GuideTranscript>> = HashMap::new();
    for g in guides {
        guides_by_chrom.entry(g.chrom_id).or_default().push(g);
    }

    let tile_groups = store.build_tile_groups(&chrom_reg);
    store.flush_spill_to_budget(16 * 1024 * 1024 * 1024)?;
    let p1_merge_spill_wall_ns = t_p1_merge_start.elapsed().as_nanos() as u64;
    let p1_wall_ns = t_p1_start.elapsed().as_nanos() as u64;

    let n_tile_groups = tile_groups.len();
    let mut scheduled_groups: Vec<(usize, usize, Vec<u32>, u32)> = tile_groups
        .into_iter()
        .enumerate()
        .map(|(orig_tg_idx, (chrom_id, tile_indices))| {
            let span = tile_group_span(&chrom_reg, chrom_id, &tile_indices);
            (orig_tg_idx, chrom_id, tile_indices, span)
        })
        .collect();
    // Longest-first scheduling prevents tail-latency stragglers on mega tile groups.
    scheduled_groups.sort_by(|a, b| {
        b.3.cmp(&a.3)
            .then_with(|| b.2.len().cmp(&a.2.len()))
            .then_with(|| a.0.cmp(&b.0))
    });

    let pass2_threads = effective_threads.max(1);
    let pass2_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(pass2_threads)
        .build()
        .context("Failed to initialize Pass-2 worker thread pool")?;

    let t_p2_start = Instant::now();
    let mut group_outputs: Vec<GroupOutput> = pass2_pool.install(|| {
        scheduled_groups
            .par_iter()
            .map(|(orig_tg_idx, chrom_id, tile_indices, _span)| {
                let t_mat = Instant::now();
                let tg = store.materialize_tile_group(*chrom_id, tile_indices, &calib)?;
                let tg_sketch_ns = t_mat.elapsed().as_nanos() as u64;
                prof.p2_load_sketch_ns
                    .fetch_add(tg_sketch_ns, Ordering::Relaxed);

                let tg_start = tg.start;
                let tg_end = tg.end;
                let n_tiles = tile_indices.len();

                let ((plus, plus_ns), (minus, minus_ns)) = rayon::join(
                    || {
                        let t = Instant::now();
                        let res = predict_strand_boundaries(
                            &tg,
                            Strand::Plus,
                            &calib,
                            &boundary_net,
                            fasta.as_deref(),
                        );
                        (res, t.elapsed().as_nanos() as u64)
                    },
                    || {
                        let t = Instant::now();
                        let res = predict_strand_boundaries(
                            &tg,
                            Strand::Minus,
                            &calib,
                            &boundary_net,
                            fasta.as_deref(),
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

                if n_rna > 0 {
                    let t_split = Instant::now();
                    let loci = partition_and_split_loci_mut(&tg, &calib, &mut boundary_out);
                    let tg_split_ns = t_split.elapsed().as_nanos() as u64;
                    prof.p2_gene_split_ns
                        .fetch_add(tg_split_ns, Ordering::Relaxed);

                    let tg_hsmm_ns = if n_nascent > 0 {
                        let t_h = Instant::now();
                        boundary_out.nascent_tus =
                            decode_nascent_tus_with_loci(&tg, &calib, &boundary_out, &loci);
                        let ns = t_h.elapsed().as_nanos() as u64;
                        prof.p2_hsmm_ns.fetch_add(ns, Ordering::Relaxed);
                        ns
                    } else {
                        0
                    };
                    drop(loci);

                    let local_guides = guides_by_chrom
                        .get(chrom_id)
                        .map(|v| v.as_slice())
                        .unwrap_or(&[]);

                    let t_gr = Instant::now();
                    let graphs = build_tile_group_splice_graphs(
                        &tg,
                        &boundary_out,
                        local_guides,
                        &calib,
                        fasta.as_deref(),
                    );
                    let tg_graph_ns = t_gr.elapsed().as_nanos() as u64;
                    prof.p2_graph_build_ns
                        .fetch_add(tg_graph_ns, Ordering::Relaxed);

                    let nascent_tus = std::mem::take(&mut boundary_out.nascent_tus);
                    drop(boundary_out);
                    drop(tg);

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
                                     graph: confluence::types::SpliceGraph|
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
                        let bd_share = (((tg_bnet_ns + tg_split_ns + tg_hsmm_ns) as u128 * loc_bp)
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

                    if n_loci > 1 {
                        let mut indexed_graphs: Vec<(usize, confluence::types::SpliceGraph)> =
                            graphs.into_iter().enumerate().collect();
                        // Largest mega-loci first for nested work-stealing across pass2_pool.
                        indexed_graphs.sort_by(|a, b| {
                            let la = a.1.end.saturating_sub(a.1.start);
                            let lb = b.1.end.saturating_sub(b.1.start);
                            lb.cmp(&la).then_with(|| a.0.cmp(&b.0))
                        });

                        let mut locus_results: Vec<LocusResult> = indexed_graphs
                            .into_par_iter()
                            .map(|(orig_idx, graph)| solve_one(orig_idx, graph))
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
                        for (orig_idx, graph) in graphs.into_iter().enumerate() {
                            let r = solve_one(orig_idx, graph);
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

                    Ok(GroupOutput {
                        orig_tg_idx: *orig_tg_idx,
                        cands,
                        tus: nascent_tus,
                        tg_prof,
                        top_loci,
                    })
                } else {
                    let t_h = Instant::now();
                    let tus = decode_nascent_tus(&tg, &calib, &boundary_out);
                    let tg_hsmm_ns = t_h.elapsed().as_nanos() as u64;
                    prof.p2_hsmm_ns.fetch_add(tg_hsmm_ns, Ordering::Relaxed);
                    prof.p2_n_tus.fetch_add(tus.len() as u64, Ordering::Relaxed);
                    drop(boundary_out);
                    drop(tg);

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
                    Ok(GroupOutput {
                        orig_tg_idx: *orig_tg_idx,
                        cands: Vec::new(),
                        tus,
                        tg_prof,
                        top_loci: Vec::new(),
                    })
                }
            })
            .collect::<Result<Vec<_>>>()
    })?;
    let p2_wall_ns = t_p2_start.elapsed().as_nanos() as u64;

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

    let (p3_scorer_wall_ns, p3_output_wall_ns) = if n_rna > 0 {
        let t_sc = Instant::now();
        let scorer_net = path_scorer_net.as_ref().unwrap();
        let scored = score_candidates(all_candidates, scorer_net, &calib);
        drop(path_scorer_net);
        drop(calib);
        let has_nascent = n_nascent > 0;
        let scored_tus = if has_nascent {
            Some(score_nascent_tus(all_nascent_tus, &scored))
        } else {
            None
        };
        let sc_ns = t_sc.elapsed().as_nanos() as u64;

        let t_wr = Instant::now();
        let rna_names: Vec<String> = rna_specs.iter().map(|s| s.sample_name.clone()).collect();
        write_mature_gtf(&out_gtf, &scored, &chrom_reg, has_nascent)?;
        write_quant_tsv(&out_quant, &scored, &chrom_reg, &rna_names)?;

        if let Some(ref cand_path) = cli.write_candidates {
            write_candidates_gtf(cand_path, &scored, &chrom_reg, has_nascent)?;
        }

        if let Some(ref stus) = scored_tus {
            write_nascent_gtf(&out_nascent_gtf, stus, &chrom_reg)?;
        }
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
        write_nascent_gtf(&out_gtf, &scored_tus, &chrom_reg)?;
        write_nascent_quant_tsv(&out_quant, &scored_tus, &chrom_reg, &nascent_names)?;

        if let Some(ref cand_path) = cli.write_candidates {
            write_candidates_gtf(cand_path, &[], &chrom_reg, true)?;
        }
        let wr_ns = t_wr.elapsed().as_nanos() as u64;
        (sc_ns, wr_ns)
    };
    let p3_wall_ns = t_p3_start.elapsed().as_nanos() as u64;
    let total_wall_ns = t_pipeline_start.elapsed().as_nanos() as u64;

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
        &top_tile_groups,
        &top_loci,
    );

    Ok(())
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
        "[confluence::profile] pass3_wall_ms: path_scorer_net={:.1} output_write={:.1}",
        ns_to_ms(p3_scorer_wall_ns),
        ns_to_ms(p3_output_wall_ns),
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

fn stream_rna_sample(
    sample_idx: usize,
    spec: &RnaInputSpec,
    chrom_reg: &ChromRegistry,
    fasta: Option<&FastaStore>,
    store_mtx: &Arc<Mutex<SketchStore>>,
    prof: &PipelineProfile,
) -> Result<RnaCalibSummary> {
    let t_open = Instant::now();
    let mut stream =
        AlignmentStream::open_readonly_with_multimap(&spec.path, chrom_reg, fasta, true)?;
    let mut decomp_direct_ns = t_open.elapsed().as_nanos() as u64;

    let mut cal = RnaCalibAccumulator::new(&spec.sample_name);
    let mut builder = RnaTileBuilder::new(sample_idx);
    let mut prev_tile: Option<(usize, u32)> = None;

    let mut read_idx: u64 = 0;
    let mut sampled_reads: u64 = 0;
    let mut decomp_sampled_ns: u64 = 0;
    let mut calib_sampled_ns: u64 = 0;
    let mut sketch_sampled_ns: u64 = 0;
    let mut flush_ns: u64 = 0;

    loop {
        let sample_this = (read_idx & 255) == 0;
        let t0 = if sample_this {
            sampled_reads += 1;
            Some(Instant::now())
        } else {
            None
        };
        let Some(read) = stream.next_read()? else {
            if let Some(t) = t0 {
                decomp_sampled_ns += t.elapsed().as_nanos() as u64;
            }
            break;
        };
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
                let mut guard = store_mtx
                    .lock()
                    .map_err(|_| anyhow::anyhow!("SketchStore mutex poisoned"))?;
                builder.flush_before(read.chrom_id, tile_idx, &mut guard)?;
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

    let t_fin_store = Instant::now();
    {
        let mut guard = store_mtx
            .lock()
            .map_err(|_| anyhow::anyhow!("SketchStore mutex poisoned"))?;
        builder.finish_into_store(&mut guard)?;
    }
    let fin_store_ns = t_fin_store.elapsed().as_nanos() as u64;

    let t_cal_fin = Instant::now();
    let summary = cal.finalize_with_fasta(chrom_reg, fasta);
    let cal_fin_ns = t_cal_fin.elapsed().as_nanos() as u64;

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

fn stream_nascent_sample_ro(
    sample_idx: usize,
    spec: &NascentInputSpec,
    chrom_reg: &ChromRegistry,
    fasta: Option<&FastaStore>,
    store_mtx: &Arc<Mutex<SketchStore>>,
    rna_summaries: &[RnaCalibSummary],
    prof: &PipelineProfile,
) -> Result<NascentCalibAccumulator> {
    let mut local_reg = chrom_reg.clone();
    stream_nascent_sample_mut(
        sample_idx,
        spec,
        &mut local_reg,
        fasta,
        store_mtx,
        rna_summaries,
        prof,
    )
}

fn stream_nascent_sample_mut(
    sample_idx: usize,
    spec: &NascentInputSpec,
    chrom_reg: &mut ChromRegistry,
    fasta: Option<&FastaStore>,
    store_mtx: &Arc<Mutex<SketchStore>>,
    rna_summaries: &[RnaCalibSummary],
    prof: &PipelineProfile,
) -> Result<NascentCalibAccumulator> {
    let t_open = Instant::now();
    let reader = NascentTrackReader::open(&spec.kind, chrom_reg, fasta)?;
    let open_ns = t_open.elapsed().as_nanos() as u64;

    let is_paired_tracks = reader.is_paired_tracks();
    let mut cal = if rna_summaries.is_empty() {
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

            loop {
                let sample_this = (read_idx & 255) == 0;
                let t0 = if sample_this {
                    sampled_reads += 1;
                    Some(Instant::now())
                } else {
                    None
                };
                let Some(read) = stream.next_read()? else {
                    if let Some(t) = t0 {
                        decomp_sampled_ns += t.elapsed().as_nanos() as u64;
                    }
                    break;
                };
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
                        let mut guard = store_mtx
                            .lock()
                            .map_err(|_| anyhow::anyhow!("SketchStore mutex poisoned"))?;
                        builder.flush_before(read.chrom_id, tile_idx, &mut guard)?;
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
        let mut guard = store_mtx
            .lock()
            .map_err(|_| anyhow::anyhow!("SketchStore mutex poisoned"))?;
        builder.finish_into_store(&mut guard)?;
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
        "{indent}  \"mapped_bp\": {}",
        fmt_json_f64(rc.mapped_bp)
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
    writeln!(
        out,
        "    \"null_p99\": {}",
        fmt_json_f32(calib.affinity.null_p99)
    )?;
    writeln!(out, "  }}")?;
    writeln!(out, "}}")?;
    Ok(out)
}
